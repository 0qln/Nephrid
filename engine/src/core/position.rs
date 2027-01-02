use crate::core::{
    bitboard::BitboardIteratorExt,
    eval::GameResult,
    move_iter::{
        NoCheck, Options, SingleCheck, captures_targets, fold_all_moves_for, fold_moves, fold_moves_for,
        king::{self, King, check_mask_qs, tabu_mask_ks},
        opt::{AllLegal, Checks},
        pin_mask,
        queen::Queen,
        quiets_targets,
    },
    piece::IPieceType,
};
use core::fmt;
use std::{
    str::FromStr,
    fmt::Write,
    hint::{self},
    ops::ControlFlow,
    ptr::NonNull,
};

use thiserror::Error;

use crate::{
    core::{
        bitboard::Bitboard,
        castling::{CastlingRights, CastlingSideTokenizationError},
        color::{Color, ColorTokenizationError, Perspective, colors, perspectives},
        coordinates::{
            EpTargetSquareTokenizationError, File, Rank, RankParseError, Square, castling::castling_rank, files, pawn_utils, ranks, squares,
        },
        depth::Depth,
        r#move::{Move, SAN, SanParseError, move_flags},
        move_iter::{
            bishop::{self, Bishop},
            fold_pseudo_legal_moves_for,
            knight::{self},
            pawn,
            rook::{self, Rook},
            sliding_piece::SlidingAttacks,
        },
        piece::{Piece, PieceParseError, PieceType, PromoPieceType, piece_type},
        ply::{FullMoveCountParseError, FullMoveCountTokenizationError, PlyTokenizationError},
        turn::Turn,
        zobrist,
    },
    misc::ValueOutOfSetError,
    uci::tokens::Tokenizer,
};

use super::{
    coordinates::{EpCaptureSquare, EpTargetSquare},
    ply::{FullMoveCount, Ply},
};

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum CheckState {
    #[default]
    None,
    Single,
    Double,
}

#[cfg(test)] mod test;

#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub struct StateInfo {
    // Memoized state
    pub checkers: Bitboard,
    pub blockers: Bitboard,
    pub check_state: CheckState,

    // Game history
    pub plys50: Ply,
    pub ply: Ply,
    pub turn: Turn,
    pub ep_capture_square: EpCaptureSquare,
    pub castling: CastlingRights,
    pub captured_piece: Piece,
    pub key: zobrist::Hash,
}

impl StateInfo {
    // todo:
    // these are really only needed when generating more moves from the
    // position that we are currently in. maybe make this lazy or something? (only
    // call really for initis in the make_move function, but reads mostly happen
    // when we generate moves from the position that is beeing moved into...)
    //
    /// Initiate checkers, blockers, nstm_attacks, check_state
    pub fn init(&mut self, pieces: &PieceInfo) {
        let stm = self.turn;
        let nstm = !stm;
        let occupancy = pieces.get_occupancy();
        let enemies = pieces.get_color_bb(nstm);
        let allies = pieces.get_color_bb(stm);
        let kings = pieces.get_piece_bb(piece_type::KING);
        let queens = pieces.get_piece_bb(piece_type::QUEEN);
        let r_n_q = pieces.get_piece_bb(piece_type::ROOK) | queens;
        let b_n_q = pieces.get_piece_bb(piece_type::BISHOP) | queens;

        if let Some(king_sq) = (allies & kings).lsb() {
            // Normal checkers
            self.checkers = pieces.attackers_to(king_sq, nstm, occupancy);

            // The X-Ray checkers for the given king. X-Ray checkers are pieces which attack
            // a king through zero or more pieces.
            let x_ray_checkers = (rook::lookup_attacks_0_occ(king_sq) & r_n_q) | bishop::lookup_attacks_0_occ(king_sq) & b_n_q;

            self.blockers = (x_ray_checkers & enemies)
                .filter_map(|x_ray_checker| {
                    let between_squares = Bitboard::between(x_ray_checker, king_sq);
                    let between_occupancy = occupancy & between_squares;
                    between_occupancy.pop_cnt_eq_1().then_some(between_squares)
                })
                .aggregate();
        }
        else {
            // there is almost always a king on the board... might aswell make this
            // unreachable_unchecked and do validation when setting up positions given by
            // the user. (todo)
            hint::cold_path();
        }

        self.check_state = match self.checkers.pop_cnt() {
            1 => CheckState::Single,
            2 => CheckState::Double,
            _ => CheckState::None,
        };
    }
}

#[derive(Debug, Eq)]
pub struct StateStack {
    states: Vec<StateInfo>,
    current: usize,
}

impl Clone for StateStack {
    fn clone(&self) -> Self {
        let mut states = self.states.clone();
        states.reserve(self.states.capacity() - self.states.len());
        Self { states, current: self.current }
    }
}

impl PartialEq for StateStack {
    fn eq(&self, other: &Self) -> bool { self.states[..self.current] == other.states[..other.current] }
}

impl Default for StateStack {
    fn default() -> Self { Self::new(StateInfo::default()) }
}

impl StateStack {
    pub fn new(initial_state: StateInfo) -> Self {
        let mut vec = Vec::with_capacity(16);
        vec.push(initial_state);
        Self { states: vec, current: 0 }
    }

    /// Returns a reference to the current state.
    #[inline]
    pub const fn get_current(&self) -> &StateInfo {
        // Safety: The current index is always in range
        unsafe { self.states.get_unchecked(self.current) }
    }

    pub fn get_prev(&self, go_back: usize) -> Option<&StateInfo> {
        if go_back > self.current {
            return None;
        }
        // Safety: We checked above
        unsafe { Some(self.states.get_unchecked(self.current - go_back)) }
    }

    /// Returns a mutable reference to the current state.
    #[inline]
    pub fn get_current_mut(&mut self) -> &mut StateInfo {
        // Safety: The current index is always in range
        unsafe { self.states.get_unchecked_mut(self.current) }
    }

    /// Returns the pushed state.
    #[inline]
    pub fn get_next(&mut self, new: fn(&StateInfo) -> StateInfo) -> NonNull<StateInfo> {
        let next = self.current + 1;

        // self.current can only ever be one greater than the length of the vector.
        debug_assert!(self.states.len() >= next);

        if self.states.len() == next {
            // Safety: self.states.len() >= 1 => self.states.len() > self.current - 1 >= 0
            let prev = unsafe { self.states.get_unchecked(self.current) };
            self.states.push(new(prev));
        }

        // Safety: The current index is always in range.
        NonNull::from_ref(unsafe { self.states.get_unchecked(next) })
    }

    /// Increment the current index.
    #[inline]
    pub fn incr(&mut self) { self.current += 1; }

    /// Returns the popped state.
    #[inline]
    pub fn pop_current(&mut self) -> NonNull<StateInfo> {
        // Safety: The current index is always in range
        let ret = NonNull::from_ref(unsafe { self.states.get_unchecked(self.current) });
        self.current = self.current.saturating_sub(1);
        ret
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PieceInfo {
    c_bitboards: [Bitboard; 2],
    t_bitboards: [Bitboard; 7],
    pieces: [Piece; 64],
    piece_counts: [i8; 14],
}

impl Default for PieceInfo {
    /// Returns an empty position.
    fn default() -> Self {
        Self {
            c_bitboards: Default::default(),
            t_bitboards: Default::default(),
            pieces: [Piece::default(); 64],
            piece_counts: Default::default(),
        }
    }
}

impl PieceInfo {
    #[inline]
    pub const fn get_bitboard(&self, piece_type: PieceType, color: Color) -> Bitboard { self.get_color_bb(color) & self.get_piece_bb(piece_type) }

    #[inline]
    pub const fn get_color_bb(&self, color: Color) -> Bitboard {
        // Safety:
        // It's not possible to safely create an instance of Color,
        // without checking that the value is in range.
        unsafe { *self.c_bitboards.get_unchecked(color.v() as usize) }
    }

    #[inline]
    fn get_color_bb_mut(&mut self, color: Color) -> &mut Bitboard {
        // Safety:
        // It's not possible to safely create an instance of Color,
        // without checking that the value is in range.
        unsafe { self.c_bitboards.get_unchecked_mut(color.v() as usize) }
    }

    // todo: these get_unchecked's are not neccesary anymore.

    #[inline]
    pub const fn get_piece_bb(&self, piece_type: PieceType) -> Bitboard { self.t_bitboards[piece_type.v() as usize] }

    #[inline]
    fn get_piece_bb_mut(&mut self, piece_type: PieceType) -> &mut Bitboard {
        // Safety:
        // It's not possible to safely create an instance of PieceType,
        // without checking that the value is in range.
        unsafe { self.t_bitboards.get_unchecked_mut(piece_type.v() as usize) }
    }

    #[inline]
    pub const fn get_occupancy(&self) -> Bitboard { self.get_color_bb(colors::WHITE) | self.get_color_bb(colors::BLACK) }

    #[inline]
    pub fn get_piece(&self, sq: Square) -> Piece {
        // Safety: sq is in range 0..64
        unsafe { *self.pieces.get_unchecked(sq.v() as usize) }
    }

    #[inline]
    fn get_piece_mut(&mut self, sq: Square) -> &mut Piece {
        // Safety: sq is in range 0..64
        unsafe { self.pieces.get_unchecked_mut(sq.v() as usize) }
    }

    #[inline]
    pub fn get_pieces(&self) -> &[Piece; 64] { &self.pieces }

    #[inline]
    pub fn get_piece_count(&self, piece: Piece) -> i8 {
        // Safety:
        // It's not possible to safely create an instance of Piece,
        // without checking that the value is in range.
        unsafe { *self.piece_counts.get_unchecked(piece.v() as usize) }
    }

    #[inline]
    fn get_piece_count_mut(&mut self, piece: Piece) -> &mut i8 {
        // Safety:
        // It's not possible to safely create an instance of Piece,
        // without checking that the value is in range.
        unsafe { self.piece_counts.get_unchecked_mut(piece.v() as usize) }
    }

    pub fn remove_piece(&mut self, sq: Square, obsv: &mut impl PieceInfoObserver) -> Piece {
        let target = Bitboard::from(sq);
        let piece = self.get_piece(sq);
        debug_assert_ne!(piece, Piece::default(), "No piece at {sq}");
        *self.get_piece_bb_mut(piece.piece_type()) ^= target;
        *self.get_color_bb_mut(piece.color()) ^= target;
        *self.get_piece_mut(sq) = Piece::default();
        *self.get_piece_count_mut(piece) -= 1;

        obsv.on_piece_removed(sq, piece);

        piece
    }

    pub fn put_piece(&mut self, sq: Square, piece: Piece, obsv: &mut impl PieceInfoObserver) {
        let target = Bitboard::from(sq);
        debug_assert_eq!(self.get_piece(sq), Piece::default(), "Piece already at {sq}: {}", self.get_piece(sq));
        *self.get_piece_bb_mut(piece.piece_type()) |= target;
        *self.get_color_bb_mut(piece.color()) |= target;
        *self.get_piece_mut(sq) = piece;
        *self.get_piece_count_mut(piece) += 1;

        obsv.on_piece_put(sq, piece);
    }

    pub fn move_piece(&mut self, from: Square, to: Square, obsv: &mut impl PieceInfoObserver) {
        debug_assert!(self.get_piece(from) != Piece::default(), "No piece at {from}");
        debug_assert!(self.get_piece(to) == Piece::default(), "Piece already at {to}: {}", self.get_piece(to));
        let piece = self.get_piece(from);
        let from_to = Bitboard::from(from) | Bitboard::from(to);
        *self.get_color_bb_mut(piece.color()) ^= from_to;
        *self.get_piece_bb_mut(piece.piece_type()) ^= from_to;
        *self.get_piece_mut(from) = Piece::default();
        *self.get_piece_mut(to) = piece;

        obsv.on_piece_moved(from, to, piece);
    }

    /// Whether the move is a checking move
    pub fn does_check(&self, stm: Turn, mov: Move) -> CheckState {
        let (from, to, flag) = mov.into();
        let from_bb = Bitboard::from(from);
        let to_bb = Bitboard::from(to);

        let moving_pt = self.get_piece(from).piece_type();

        // for promotions, the landing piece type differs from the moving piece type.
        let landing_pt = if flag.is_promo() {
            // Safety: we check above
            PieceType::from(unsafe { PromoPieceType::try_from(flag).unwrap_unchecked() })
        }
        else {
            moving_pt
        };

        // rook castling squares, if this is a castling move.
        let castling_rook = Move::rook_castling(flag, castling_rank(stm));

        // occupancy after the move, accounting for captures and castling rook movement.
        let occ_after = {
            let mut occ = self.get_occupancy();
            if let Some(sq) = mov.get_capture_sq() {
                occ &= !Bitboard::from(sq);
            }
            occ ^= from_bb | to_bb;
            if let Some((r_from, r_to)) = castling_rook {
                occ ^= Bitboard::from(r_from) | Bitboard::from(r_to);
            }
            occ
        };

        let nstm = !stm;

        // find the opponent's king square. their king was not touched by this move.
        let king_sq = match (self.get_color_bb(nstm) & self.get_piece_bb(piece_type::KING)).lsb() {
            Some(sq) => sq,
            None => return CheckState::None,
        };

        let attacker_color = self.get_color_bb(stm);
        let attacker_pt_bb = |pt: PieceType| -> Bitboard {
            let mut bb = self.get_piece_bb(pt) & attacker_color;
            if moving_pt == pt {
                bb &= !from_bb;
            }
            if landing_pt == pt {
                bb |= to_bb;
            }
            if let Some((r_from, r_to)) = castling_rook
                && pt == piece_type::ROOK
            {
                bb ^= Bitboard::from(r_from) | Bitboard::from(r_to);
            }
            bb
        };

        let queens = attacker_pt_bb(piece_type::QUEEN);
        let r_n_q = attacker_pt_bb(piece_type::ROOK) | queens;
        let b_n_q = attacker_pt_bb(piece_type::BISHOP) | queens;

        let checkers = Bitboard::empty()
            | (pawn::lookup_attacks(king_sq, nstm) & attacker_pt_bb(piece_type::PAWN))
            | (knight::lookup_attacks(king_sq) & attacker_pt_bb(piece_type::KNIGHT))
            | (Bishop::lookup_attacks(king_sq, occ_after) & b_n_q)
            | (Rook::lookup_attacks(king_sq, occ_after) & r_n_q);

        match checkers.pop_cnt() {
            1 => CheckState::Single,
            2 => CheckState::Double,
            _ => CheckState::None,
        }
    }

    /// Returns the bb of smallest piece type that attack `to` with given
    /// occupancy `occ`.
    pub fn smallest_attackers(&self, to: Square, us: Color, occ: Bitboard) -> Option<Bitboard> {
        let pawns = self.get_bitboard(piece_type::PAWN, us);
        let attacking_pawns = pawn::lookup_attacks(to, !us) & pawns & occ;
        if !attacking_pawns.is_empty() {
            return Some(attacking_pawns);
        }

        let knights = self.get_bitboard(piece_type::KNIGHT, us);
        let attacking_knights = knight::lookup_attacks(to) & knights & occ;
        if !attacking_knights.is_empty() {
            return Some(attacking_knights);
        }

        let bishops = self.get_bitboard(piece_type::BISHOP, us);
        let attacking_bishops = Bishop::lookup_attacks(to, occ) & bishops & occ;
        if !attacking_bishops.is_empty() {
            return Some(attacking_bishops);
        }

        let rooks = self.get_bitboard(piece_type::ROOK, us);
        let attacking_rooks = Rook::lookup_attacks(to, occ) & rooks & occ;
        if !attacking_rooks.is_empty() {
            return Some(attacking_rooks);
        }

        let queens = self.get_bitboard(piece_type::QUEEN, us);
        let attacking_queens = Queen::lookup_attacks(to, occ) & queens & occ;
        if !attacking_queens.is_empty() {
            return Some(attacking_queens);
        }

        let kings = self.get_bitboard(piece_type::KING, us);
        let attacking_kings = king::lookup_attacks(to) & kings & occ;
        if !attacking_kings.is_empty() {
            return Some(attacking_kings);
        }

        None
    }

    /// Returns the bb of all pieces of color `color` that attack `to`.
    pub fn attackers_to(&self, to: Square, color: Color, occ: Bitboard) -> Bitboard {
        let pieces = self.get_color_bb(color);
        let pawns = self.get_piece_bb(piece_type::PAWN) & pieces;
        let knights = self.get_piece_bb(piece_type::KNIGHT) & pieces;
        let queens = self.get_piece_bb(piece_type::QUEEN);
        let r_n_q = (self.get_piece_bb(piece_type::ROOK) | queens) & pieces;
        let b_n_q = (self.get_piece_bb(piece_type::BISHOP) | queens) & pieces;
        let kings = self.get_piece_bb(piece_type::KING) & pieces;

        Bitboard::empty()
            | (pawn::lookup_attacks(to, !color) & pawns)
            | (knight::lookup_attacks(to) & knights)
            | (Bishop::lookup_attacks(to, occ) & b_n_q)
            | (Rook::lookup_attacks(to, occ) & r_n_q)
            | (king::lookup_attacks(to) & kings)
    }

    pub fn attackers_to_exist(&self, to: Square, color: Color, occ: Bitboard) -> bool { !self.attackers_to(to, color, occ).is_empty() }
}

pub trait PieceInfoObserver {
    fn on_init(&mut self, piece_info: &PieceInfo);
    fn on_piece_put(&mut self, sq: Square, piece: Piece);
    fn on_piece_removed(&mut self, sq: Square, piece: Piece);
    fn on_piece_moved(&mut self, from: Square, to: Square, piece: Piece);
}

impl PieceInfoObserver for () {
    fn on_init(&mut self, _piece_info: &PieceInfo) {}
    fn on_piece_put(&mut self, _sq: Square, _piece: Piece) {}
    fn on_piece_removed(&mut self, _sq: Square, _piece: Piece) {}
    fn on_piece_moved(&mut self, _from: Square, _to: Square, _piece: Piece) {}
}

impl<T: PieceInfoObserver + ?Sized> PieceInfoObserver for &mut T {
    #[inline(always)]
    fn on_init(&mut self, p: &PieceInfo) { (**self).on_init(p); }
    #[inline(always)]
    fn on_piece_put(&mut self, s: Square, p: Piece) { (**self).on_piece_put(s, p); }
    #[inline(always)]
    fn on_piece_removed(&mut self, s: Square, p: Piece) { (**self).on_piece_removed(s, p); }
    #[inline(always)]
    fn on_piece_moved(&mut self, f: Square, t: Square, p: Piece) { (**self).on_piece_moved(f, t, p); }
}

impl<A: PieceInfoObserver, B: PieceInfoObserver> PieceInfoObserver for (A, B) {
    #[inline(always)]
    fn on_init(&mut self, p: &PieceInfo) {
        self.0.on_init(p);
        self.1.on_init(p);
    }
    #[inline(always)]
    fn on_piece_put(&mut self, s: Square, p: Piece) {
        self.0.on_piece_put(s, p);
        self.1.on_piece_put(s, p);
    }
    #[inline(always)]
    fn on_piece_removed(&mut self, s: Square, p: Piece) {
        self.0.on_piece_removed(s, p);
        self.1.on_piece_removed(s, p);
    }
    #[inline(always)]
    fn on_piece_moved(&mut self, f: Square, t: Square, p: Piece) {
        self.0.on_piece_moved(f, t, p);
        self.1.on_piece_moved(f, t, p);
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct Position {
    piece_info: PieceInfo,
    state: StateStack,
}

impl Default for Position {
    /// Returns an empty position.
    fn default() -> Self {
        Self {
            piece_info: Default::default(),
            state: Default::default(),
        }
    }
}

impl Position {
    pub fn init(piece_info: PieceInfo, mut state: StateInfo) -> Self {
        state.init(&piece_info);
        let mut position = Self {
            piece_info,
            state: StateStack::new(state),
        };
        let key = zobrist::Hash::from(&position);
        position.state.get_current_mut().key = key;
        position
    }

    pub fn collect_legals<C: Extend<Move>>(&self, list: C) -> C {
        match self.get_turn() {
            colors::WHITE => self.collect_legals_for::<perspectives::White, _>(list),
            colors::BLACK => self.collect_legals_for::<perspectives::Black, _>(list),
            _ => unreachable!(),
        }
    }

    #[inline(never)]
    pub fn collect_legals_for<P: Perspective, C: Extend<Move>>(&self, x: C) -> C { self.collect_moves_for::<P, AllLegal, C>(x) }

    #[inline(never)]
    pub fn collect_moves_for<P: Perspective, O: Options, C: Extend<Move>>(&self, mut move_list: C) -> C {
        _ = fold_moves_for::<P, O, _, _, _>(self, (), |_, m| {
            move_list.extend_one(m);
            ControlFlow::Continue::<(), _>(())
        });
        move_list
    }

    #[inline(never)]
    pub fn while_not_being_in_check_collect_moves_for<P: Perspective, O: Options, C: Extend<Move>>(&self, mut move_list: C) -> C {
        debug_assert!(self.get_check_state() == CheckState::None);

        _ = fold_all_moves_for::<P, O, NoCheck, _, _, _>(self, (), |_, m| {
            move_list.extend_one(m);
            ControlFlow::Continue::<(), _>(())
        });
        move_list
    }

    #[inline]
    pub const fn get_turn(&self) -> Turn { self.state.get_current().turn }

    #[inline]
    pub fn get_ep_capture_square(&self) -> EpCaptureSquare { self.state.get_current().ep_capture_square }

    #[inline]
    pub fn get_ep_target_square(&self) -> EpTargetSquare {
        // the last ep capture was the last players turn, so we invert the turn...
        EpTargetSquare::from((self.get_ep_capture_square(), !self.get_turn()))
    }

    #[inline]
    pub fn get_ep_capture_bitboard(&self, c: Color) -> Bitboard {
        if let Some(sq) = self.get_ep_capture_square().v()
            && self.get_turn() == c
        {
            Bitboard::from(sq)
        }
        else {
            Default::default()
        }
    }

    #[inline]
    pub fn get_castling(&self) -> CastlingRights { self.state.get_current().castling }

    #[inline]
    pub fn get_key(&self) -> zobrist::Hash { self.state.get_current().key }

    #[inline]
    pub fn get_check_state(&self) -> CheckState { self.state.get_current().check_state }

    #[inline]
    pub const fn get_checkers(&self) -> Bitboard { self.state.get_current().checkers }

    #[inline]
    pub const fn get_blockers(&self) -> Bitboard { self.state.get_current().blockers }

    #[inline]
    pub fn get_indirect_checkers(&self) -> Bitboard {
        let pieces = self.piece_info();
        let stm = self.get_turn();
        let nstm = !stm;
        let occupancy = pieces.get_occupancy();
        let king_sq = self.get_bitboard(piece_type::KING, nstm).lsb();
        if let Some(king) = king_sq {
            pieces.attackers_to(king, stm, occupancy)
        }
        else {
            Bitboard::empty()
        }
    }

    #[inline]
    pub fn compute_indirect_blockers(&self) -> Bitboard {
        let pieces = self.piece_info();
        let stm = self.get_turn();
        let nstm = !stm;
        let king_sq = self.get_bitboard(piece_type::KING, nstm).lsb();
        let queens = pieces.get_piece_bb(piece_type::QUEEN);
        let r_n_q = pieces.get_piece_bb(piece_type::ROOK) | queens;
        let b_n_q = pieces.get_piece_bb(piece_type::BISHOP) | queens;
        let allies = pieces.get_color_bb(stm);
        let occupancy = pieces.get_occupancy();

        if let Some(king_sq) = king_sq {
            // The X-Ray checkers for the given king. X-Ray checkers are pieces which attack
            // a king through zero or more pieces.
            let x_ray_checkers = (rook::lookup_attacks_0_occ(king_sq) & r_n_q) | bishop::lookup_attacks_0_occ(king_sq) & b_n_q;

            (x_ray_checkers & allies)
                .filter_map(|x_ray_checker| {
                    let between_squares = Bitboard::between(x_ray_checker, king_sq);
                    let between_occupancy = occupancy & between_squares;
                    between_occupancy.pop_cnt_eq_1().then_some(between_squares)
                })
                .aggregate()
        }
        else {
            Bitboard::empty()
        }
    }

    #[inline]
    pub fn has_threefold_repetition(&self) -> bool {
        // cannot have the same position 3 times if the same player has only moved
        // 4 times after the last irreversible move.
        let plys50 = self.plys_50().v;
        if plys50 < 8 {
            return false;
        }

        let mut i = 2;
        let current_key = self.get_key();
        let mut repetitions = 0;
        while let Some(state) = self.state.get_prev(i)
            && ((i as u16) <= plys50)
        {
            if state.key == current_key {
                repetitions += 1;
                if repetitions >= 2 {
                    return true;
                }
            }
            // only compare same color, so skip 2
            i += 2;
        }
        false
    }

    #[inline]
    pub fn has_twofold_repetition(&self) -> bool {
        let plys50 = self.plys_50().v;
        if plys50 < 4 {
            return false;
        }

        let mut i = 2;
        let current_key = self.get_key();
        while let Some(state) = self.state.get_prev(i)
            && ((i as u16) <= plys50)
        {
            if state.key == current_key {
                return true;
            }
            // only compare same color, so skip 2
            i += 2;
        }
        false
    }

    #[inline]
    pub fn does_check(&self, mov: Move) -> CheckState { self.piece_info.does_check(self.get_turn(), mov) }

    #[inline]
    pub fn is_insufficient_material(&self) -> bool { self.piece_info.piece_counts.iter().sum::<i8>() <= 2 }

    #[inline]
    pub fn plys_50(&self) -> Ply { self.state.get_current().plys50 }

    #[inline]
    pub fn ply(&self) -> Ply { self.state.get_current().ply }

    pub fn full_move(&self) -> FullMoveCount { self.ply().into() }

    #[inline]
    pub fn fifty_move_rule(&self) -> bool { self.plys_50() >= Ply { v: 100 } }

    /// Returns the game result if the position is in a terminal state, else
    /// None. has_moves: Whether this position has subsequent moves.
    pub fn game_result_with(&self, has_moves: bool) -> Option<GameResult> {
        let stm = self.get_turn();
        let check_state = self.get_check_state();

        // First check if the position is a normal game ending.
        if !has_moves {
            Some(if check_state != CheckState::None {
                // If in check and no moves, it's a loss for the current player
                GameResult::Win { relative_to: !stm }
            }
            else {
                // Stalemate
                GameResult::Draw
            })
        }
        // Then check if the position has reached some of the extra-rule endings.
        else if self.has_threefold_repetition() || self.fifty_move_rule() || self.is_insufficient_material() {
            Some(GameResult::Draw)
        }
        // Otherwise no game result.
        else {
            None
        }
    }

    /// Returns the game result if the position is in a terminal state or looks
    /// to be a terminal state found in search, else None.
    /// has_moves: Whether this position has subsequent moves.
    /// search_depth: The current search depth.
    pub fn search_result_with(&self, has_moves: bool, search_depth: Depth) -> Option<GameResult> {
        let stm = self.get_turn();
        let check_state = self.get_check_state();

        // First check if the position is a normal game ending.
        if !has_moves {
            Some(if check_state != CheckState::None {
                // If in check and no moves, it's a loss for the current player
                GameResult::Win { relative_to: !stm }
            }
            else {
                // Stalemate
                GameResult::Draw
            })
        }
        // Then check if the position has reached some of the extra-rule endings.
        //
        // regarding 2-fold usage:
        //   Apply the 2-fold heuristic deep in the tree.
        //   At the root, fall back to the strict 3-fold rule to catch actual draws.
        else if (search_depth > Depth::ROOT && self.has_twofold_repetition())
            || (search_depth == Depth::ROOT && self.has_threefold_repetition())
            || self.fifty_move_rule()
            || self.is_insufficient_material()
        {
            Some(GameResult::Draw)
        }
        // Otherwise no game result.
        else {
            None
        }
    }

    pub fn game_result(&self) -> Option<GameResult> {
        let has_moves = self.has_legal_moves();
        self.game_result_with(has_moves)
    }

    pub fn search_result(&self, search_depth: Depth) -> Option<GameResult> {
        let has_moves = self.has_legal_moves();
        self.search_result_with(has_moves, search_depth)
    }

    pub fn has_legal_moves(&self) -> bool { fold_moves::<AllLegal, _, _, _>(self, false, |_, _| ControlFlow::Break(true)).into_value() }

    #[inline(never)]
    pub fn while_not_being_in_check_has_legal_check_for<P: Perspective>(&self) -> bool {
        debug_assert!(self.get_check_state() == CheckState::None);

        fold_all_moves_for::<P, Checks, NoCheck, _, _, _>(self, false, |_, _| ControlFlow::Break(true)).into_value()
    }

    /// Tests whether a (potentially corrupt) move is pseudo-legal in the
    /// current position. Used to validate moves coming from the transposition
    /// table or the killer-move heuristic before they are played, since
    /// [`Self::is_legal`] assumes the move is already pseudo-legal. Playing a
    /// move that is geometrically plausible but flag/target inconsistent (e.g.
    /// a `QUIET`-flagged move onto an occupied enemy square) would corrupt the
    /// board representation in `make_move`.
    pub fn is_pseudo_legal(&self, mov: Move) -> bool {
        match self.get_turn() {
            colors::WHITE => self.is_pseudo_legal_for::<perspectives::White>(mov),
            colors::BLACK => self.is_pseudo_legal_for::<perspectives::Black>(mov),
            _ => unreachable!(),
        }
    }

    pub fn is_pseudo_legal_for<P: Perspective>(&self, mov: Move) -> bool {
        if mov == Move::null() {
            return false;
        }

        let (from, to, flag) = mov.into();
        let us = P::COLOR;

        // Use the slower but simpler pseudo-legal generator for uncommon move
        // types (en passant, promotions and castling).
        if !matches!(flag, move_flags::QUIET | move_flags::DOUBLE_PAWN_PUSH | move_flags::CAPTURE) {
            let found = fold_pseudo_legal_moves_for::<P, _, _, _>(self, (), |_, m| {
                if m == mov {
                    ControlFlow::Break(())
                }
                else {
                    ControlFlow::Continue(())
                }
            });
            return found.is_break();
        }

        let pc = self.get_piece(from);

        // The `from` square must hold a piece belonging to the side to move.
        if pc.piece_type() == piece_type::NONE || pc.color() != us {
            return false;
        }

        let nstm = !us;
        let to_bb = Bitboard::from(to);

        // The destination square cannot hold a friendly piece.
        if !(self.get_color_bb(us) & to_bb).is_empty() {
            return false;
        }

        // The capture flag must agree with the contents of the destination
        // square. This is the crucial check: a `QUIET` move onto an enemy
        // square (or a `CAPTURE` onto an empty one) would desync the piece
        // counts in `make_move`.
        let enemy_on_to = !(self.get_color_bb(nstm) & to_bb).is_empty();
        if flag.is_capture() != enemy_on_to {
            return false;
        }

        if pc.piece_type() == piece_type::PAWN {
            // Promotions are handled by the fallback above, so the destination
            // cannot be on the last rank.
            let last_rank = match us {
                colors::WHITE => ranks::_8,
                colors::BLACK => ranks::_1,
                _ => unreachable!(),
            };
            if !(Bitboard::from(last_rank) & to_bb).is_empty() {
                return false;
            }

            let from_bb = Bitboard::from(from);
            match flag {
                move_flags::CAPTURE => {
                    if (pawn::lookup_attacks(from, us) & to_bb).is_empty() {
                        return false;
                    }
                }
                move_flags::QUIET => {
                    // Single push; the destination is already known to be empty.
                    if pawn_utils::forward(from_bb, pawn_utils::single_step(us)) != to_bb {
                        return false;
                    }
                }
                move_flags::DOUBLE_PAWN_PUSH => {
                    let single = pawn_utils::forward(from_bb, pawn_utils::single_step(us));
                    let double = pawn_utils::forward(from_bb, pawn_utils::double_step(us));
                    if double != to_bb
                        || (Bitboard::from(pawn_utils::start_rank(us)) & from_bb).is_empty()
                        || !(self.get_occupancy() & single).is_empty()
                    {
                        return false;
                    }
                }
                _ => unreachable!(),
            }
        }
        else {
            let occ = self.get_occupancy();
            let attacks = match pc.piece_type() {
                piece_type::KNIGHT => knight::lookup_attacks(from),
                piece_type::BISHOP => Bishop::lookup_attacks(from, occ),
                piece_type::ROOK => Rook::lookup_attacks(from, occ),
                piece_type::QUEEN => Queen::lookup_attacks(from, occ),
                piece_type::KING => king::lookup_attacks(from),
                _ => return false,
            };
            if (attacks & to_bb).is_empty() {
                return false;
            }
        }

        true
    }

    pub fn is_legal(&self, mov: Move) -> bool {
        match self.get_turn() {
            colors::WHITE => self.is_legal_for::<perspectives::White>(mov),
            colors::BLACK => self.is_legal_for::<perspectives::Black>(mov),
            _ => unreachable!(),
        }
    }

    pub fn is_legal_for<P: Perspective>(&self, mov: Move) -> bool {
        let (from, to, flag) = mov.into();
        let stm = P::COLOR;
        let nstm = !stm;

        match flag {
            // king castle cannot move through check
            move_flags::KING_CASTLE => {
                let occ = self.piece_info.get_occupancy();
                for sq in tabu_mask_ks::<P>() {
                    if self.piece_info.attackers_to_exist(sq, nstm, occ) {
                        return false;
                    }
                }
                return true;
            }
            // queen castle cannot move through check
            move_flags::QUEEN_CASTLE => {
                let occ = self.piece_info.get_occupancy();
                for sq in check_mask_qs::<P>() {
                    if self.piece_info.attackers_to_exist(sq, nstm, occ) {
                        return false;
                    }
                }
                return true;
            }
            move_flags::EN_PASSANT if let Some(king_sq) = self.get_bitboard(King::ID, P::COLOR).lsb() => {
                let capture_sq = self.get_ep_capture_square();
                let occ = self.piece_info.get_occupancy();
                let from_bb = Bitboard::from(from);
                let to_bb = Bitboard::from(to);

                // Check that the king is not in check after the capture happens.
                let capt_bb = Bitboard::from(capture_sq.v());
                let occupancy_after_capture = (occ ^ from_bb ^ capt_bb) | to_bb;

                let b = || self.get_bitboard(piece_type::BISHOP, P::Opponent::COLOR);
                let r = || self.get_bitboard(piece_type::ROOK, P::Opponent::COLOR);
                let q = self.get_bitboard(piece_type::QUEEN, P::Opponent::COLOR);

                let r_attacks = || Rook::lookup_attacks(king_sq, occupancy_after_capture);
                let b_attacks = || Bishop::lookup_attacks(king_sq, occupancy_after_capture);

                if !r_attacks().and_c(r() | q).is_empty() {
                    return false;
                }

                if !b_attacks().and_c(b() | q).is_empty() {
                    return false;
                }
            }
            _ => (),
        }

        match self.get_piece(from).piece_type() {
            // king cannot move into check
            piece_type::KING => {
                let occ_after_mov = self.piece_info.get_occupancy() ^ from.into();
                !(self.piece_info.attackers_to_exist(to, nstm, occ_after_mov))
            }
            _ => {
                let piece = from;
                let piece_bb = Bitboard::from(piece);
                let blockers = self.get_blockers();
                let our_king = self.get_bitboard(piece_type::KING, stm).lsb();
                let pin_mask = our_king.map(|k| pin_mask(piece, piece_bb, blockers, k)).unwrap_or(Bitboard::full());

                // pinned pieces can only move along the ray of the pin
                if (pin_mask & to.into()).is_empty() {
                    return false;
                }

                // if in check, the move must also resolve the check.
                match self.get_check_state() {
                    CheckState::None => true,
                    CheckState::Double => false, // only a king move can resolve a double check
                    CheckState::Single => {
                        // handle en passant capturing the checker
                        if flag == move_flags::EN_PASSANT {
                            return mov.get_capture_sq() == self.get_checkers().lsb();
                        }

                        let q_mask = quiets_targets::<SingleCheck>(self, P::COLOR);
                        let c_mask = captures_targets::<SingleCheck>(self, P::COLOR);
                        let resolves = q_mask | c_mask;

                        // we either have to capture the checker or block the check
                        !(resolves & to.into()).is_empty()
                    }
                }
            }
        }
    }

    /// # Safety
    /// This is unsafe, because it allows you to modify the internal
    /// representation, without updating the state.
    ///
    /// This pub, because it is used for benchmarking.
    #[inline]
    pub unsafe fn put_piece_unsafe(&mut self, sq: Square, piece: Piece) { self.piece_info.put_piece(sq, piece, &mut ()) }

    /// # Safety
    /// This is unsafe, because it allows you to modify the internal
    /// representation, without updating the state.
    ///
    /// This pub, because it is used for benchmarking.
    #[inline]
    pub unsafe fn remove_piece_unsafe(&mut self, sq: Square) { self.piece_info.remove_piece(sq, &mut ()); }

    /// # Safety
    /// This is unsafe, because it allows you to modify the internal
    /// representation, without updating the state.
    ///
    /// This pub, because it is used for benchmarking.
    #[inline]
    pub unsafe fn move_piece_unsafe(&mut self, from: Square, to: Square) { self.piece_info.move_piece(from, to, &mut ()) }

    pub fn make_null_move(&mut self) {
        // Safety: During the lifetime of this pointer, no other pointer
        // reads or writes to the memory location of the next state.
        let next_state = unsafe {
            self.state
                .get_next(|prev| {
                    StateInfo {
                        // These don't change across leafes on the same depth...
                        ply: prev.ply + 1,
                        turn: !prev.turn,
                        ..Default::default()
                    }
                })
                .as_mut()
        };
        let curr_state = self.state.get_current();
        let next_state = {
            let s = next_state;
            s.castling = curr_state.castling;
            s.plys50 = curr_state.plys50 + 1;
            s.ep_capture_square = EpCaptureSquare::default();
            s.key = curr_state.key;
            s.key.toggle_ep_square(curr_state.ep_capture_square);
            s.key.toggle_turn();
            s.captured_piece = Piece::default();
            s
        };
        // update state stack
        next_state.init(&self.piece_info);
        self.state.incr();
    }

    pub fn unmake_null_move(&mut self) { let _ = self.state.pop_current(); }

    /// Makes a move on the board.
    pub fn make_move(&mut self, m: Move, obsv: &mut impl PieceInfoObserver) {
        if self.get_turn() == colors::WHITE {
            self.make_move_for::<perspectives::White>(m, obsv);
        }
        else {
            self.make_move_for::<perspectives::Black>(m, obsv);
        }
    }

    // todo: just use an observer for the zobrist key updates?
    pub fn make_move_for<P: Perspective>(&mut self, m: Move, obsv: &mut impl PieceInfoObserver) {
        let us = P::COLOR;
        debug_assert_eq!(us, self.get_turn(), "Color parameter C must match the current turn.");

        let (from, to, flag) = m.into();
        let moving_piece = self.get_piece(from);

        // Safety: During the lifetime of this pointer, no other pointer
        // reads or writes to the memory location of the next state.
        let next_state = unsafe {
            self.state
                .get_next(|prev| {
                    StateInfo {
                        // These don't change across leafes on the same depth...
                        ply: prev.ply + 1,
                        turn: !prev.turn,
                        ..Default::default()
                    }
                })
                .as_mut()
        };

        // These might change across leafes on the same depth, so the
        // need to be reinitialized for each leaf.
        let curr_state = self.state.get_current();
        let next_state = {
            let s = next_state;
            s.castling = curr_state.castling;
            s.plys50 = curr_state.plys50 + 1;
            s.ep_capture_square = EpCaptureSquare::default();
            s.key = curr_state.key;
            s.key.toggle_ep_square(curr_state.ep_capture_square);
            s.key.toggle_turn();
            s.captured_piece = Piece::default();

            // castling
            s.castling.apply_mask(CastlingRights::get_mask(from));
            s.castling.apply_mask(CastlingRights::get_mask(to));
            s
        };

        // captures
        if flag.is_capture() {
            let (captured_piece, captured_sq) = match flag {
                move_flags::EN_PASSANT => (
                    Piece::from((!us, piece_type::PAWN)),
                    // Safety: The current move is an en passant so the current state has to have
                    // had a valid en passant square.
                    unsafe { curr_state.ep_capture_square.v().unwrap_unchecked() },
                ),
                _ => (self.get_piece(to), to),
            };

            self.piece_info.remove_piece(captured_sq, obsv);

            next_state.captured_piece = captured_piece;
            next_state.key.toggle_piece_sq(captured_sq, captured_piece);
            next_state.plys50 = Ply { v: 0 };
        }

        match moving_piece.piece_type() {
            // castling
            piece_type::KING => {
                // move king
                self.piece_info.move_piece(from, to, obsv);
                next_state.key.move_piece_sq(from, to, moving_piece);

                // move rook if castle
                let rank = castling_rank(P::COLOR);
                let rook = Piece::from((P::COLOR, piece_type::ROOK));
                if let Some((r_from, r_to)) = Move::rook_castling(flag, rank) {
                    self.piece_info.move_piece(r_from, r_to, obsv);
                    next_state.key.move_piece_sq(r_from, r_to, rook);
                }
            }
            // pawns
            piece_type::PAWN => {
                match flag.v() {
                    move_flags::DOUBLE_PAWN_PUSH_C => {
                        // move the pawn
                        self.piece_info.move_piece(from, to, obsv);
                        next_state.key.move_piece_sq(from, to, moving_piece);

                        // Safety: A double pawn push destination square is the definition of
                        // an en passant square.
                        next_state.ep_capture_square = unsafe { EpCaptureSquare::try_from(to).unwrap_unchecked() };
                        next_state.key.toggle_ep_square(next_state.ep_capture_square);
                    }
                    move_flags::PROMOTION_KNIGHT_C..=move_flags::CAPTURE_PROMOTION_QUEEN_C => {
                        // Safety: We just checked, that the flag is in a valid range.
                        let promo_t = unsafe { PromoPieceType::try_from(flag).unwrap_unchecked() };
                        let promo = Piece::from((P::COLOR, promo_t));
                        self.piece_info.remove_piece(from, obsv);
                        next_state.key.toggle_piece_sq(from, moving_piece);
                        self.piece_info.put_piece(to, promo, obsv);
                        next_state.key.toggle_piece_sq(to, promo);
                    }
                    _ => {
                        // move the pawn
                        self.piece_info.move_piece(from, to, obsv);
                        next_state.key.move_piece_sq(from, to, moving_piece);
                    }
                }

                next_state.plys50 = Ply { v: 0 };
            }
            _ => {
                // move the piece
                self.piece_info.move_piece(from, to, obsv);
                next_state.key.move_piece_sq(from, to, moving_piece);
            }
        }

        // update castling rights in the hash, if they have changed.
        if next_state.castling != curr_state.castling {
            next_state.key.toggle_castling(curr_state.castling);
            next_state.key.toggle_castling(next_state.castling);
        }

        // update state stack
        next_state.init(&self.piece_info);
        self.state.incr();
    }

    pub fn unmake_move(&mut self, m: Move, obsv: &mut impl PieceInfoObserver) {
        if self.get_turn() == colors::BLACK {
            self.unmake_move_for::<perspectives::White>(m, obsv);
        }
        else {
            self.unmake_move_for::<perspectives::Black>(m, obsv);
        }
    }

    pub fn unmake_move_for<P: Perspective>(&mut self, m: Move, obsv: &mut impl PieceInfoObserver) {
        let us = P::COLOR;
        debug_assert_eq!(!us, self.get_turn(), "Color parameter C must be the opposite of the current turn.");

        let (from, to, flag) = m.into();

        // Safety: During the lifetime of this pointer, no other pointer
        // writes to the memory location of the popped state.
        let popped_state = unsafe { self.state.pop_current().as_ref() };
        let curr_state = self.state.get_current();

        match flag.v() {
            // castling
            move_flags::KING_CASTLE_C => {
                let rank = castling_rank(P::COLOR);
                let rook_from = Square::from((files::H, rank));
                let rook_to = Square::from((files::F, rank));
                self.piece_info.move_piece(rook_to, rook_from, obsv);
            }
            move_flags::QUEEN_CASTLE_C => {
                let rank = castling_rank(P::COLOR);
                let rook_from = Square::from((files::A, rank));
                let rook_to = Square::from((files::D, rank));
                self.piece_info.move_piece(rook_to, rook_from, obsv);
            }
            // promotions
            move_flags::PROMOTION_KNIGHT_C..=move_flags::CAPTURE_PROMOTION_QUEEN_C => {
                let pawn = Piece::from((P::COLOR, piece_type::PAWN));
                self.piece_info.remove_piece(to, obsv);
                self.piece_info.put_piece(to, pawn, obsv);
            }
            _ => {}
        }

        // move the piece
        self.piece_info.move_piece(to, from, obsv);

        // captures
        let captured_piece = popped_state.captured_piece;
        if captured_piece != Piece::default() {
            let captured_sq = match flag {
                move_flags::EN_PASSANT => {
                    // Safety: The current move is an en passant so the current state has to have
                    // had a valid en passant square.
                    unsafe { curr_state.ep_capture_square.v().unwrap_unchecked() }
                }
                _ => to,
            };

            self.piece_info.put_piece(captured_sq, captured_piece, obsv);
        }
    }

    pub fn start_position() -> Self {
        // Safety: This FEN string is valid
        let fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let fen = FenImport(&mut Tokenizer::new(fen));
        unsafe { Self::try_from(fen).unwrap_unchecked() }
    }

    // Convenience wrappers

    pub fn from_fen(fen: &str) -> Result<Self, FenParseError> { Self::try_from(FenImport(&mut Tokenizer::new(fen))) }

    pub fn from_pgn(pgn: &str) -> Result<Self, PgnImportError> { Self::try_from(PgnImport(&mut Tokenizer::new(pgn))) }

    #[inline]
    pub const fn get_bitboard(&self, piece_type: PieceType, color: Color) -> Bitboard { self.piece_info.get_bitboard(piece_type, color) }

    #[inline]
    pub fn get_color_bb(&self, color: Color) -> Bitboard { self.piece_info.get_color_bb(color) }

    pub fn get_piece_bb(&self, piece_type: PieceType) -> Bitboard { self.piece_info.get_piece_bb(piece_type) }

    pub const fn get_occupancy(&self) -> Bitboard { self.piece_info.get_occupancy() }

    #[inline]
    pub fn get_piece(&self, sq: Square) -> Piece { self.piece_info.get_piece(sq) }

    #[inline]
    pub fn get_pieces(&self) -> &[Piece; 64] { self.piece_info.get_pieces() }

    pub fn get_piece_count(&self, piece: Piece) -> i8 { self.piece_info.get_piece_count(piece) }

    #[inline]
    pub const fn piece_info(&self) -> &PieceInfo { &self.piece_info }

    pub fn state_info(&self) -> &StateInfo { self.state.get_current() }

    pub const fn has_non_pawn_material<P: Perspective>(&self) -> bool {
        let pieces = self.piece_info();
        !(pieces.get_color_bb(P::COLOR)
            & (pieces.get_piece_bb(piece_type::KNIGHT)
                | pieces.get_piece_bb(piece_type::BISHOP)
                | pieces.get_piece_bb(piece_type::ROOK)
                | pieces.get_piece_bb(piece_type::QUEEN)))
        .is_empty()
    }
}

pub struct PiecePlacementInfo<'a>(pub &'a PieceInfo);

impl<'a> fmt::Display for PiecePlacementInfo<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let pos = &self.0;

        // 1. Piece Placement
        // ranks in big-endian order
        for rank in (ranks::_1_C..=ranks::_8_C).rev() {
            let rank = unsafe { Rank::from_v(rank) };

            // files in little-endian order from A to H
            let mut nones = 0;
            for file in files::A_C..=files::H_C {
                let file = unsafe { File::from_v(file) };
                let square = Square::from((file, rank));
                let piece = pos.get_piece(square);

                if piece.piece_type() == piece_type::NONE {
                    nones += 1;
                    continue;
                }
                if nones != 0 {
                    write!(f, "{nones}")?;
                    nones = 0;
                }
                write!(f, "{piece}")?;
            }
            if nones != 0 {
                write!(f, "{nones}")?;
            }
            if rank != ranks::_1 {
                f.write_char('/')?;
            }
        }

        Ok(())
    }
}

/// Anything that can be written as a FEN string. Implemented by [`Position`]
/// and by external position types (e.g. type-state movegen boards) so they can
/// share [`FenExport`].
pub trait FenSource {
    fn pieces(&self) -> &PieceInfo;
    fn turn(&self) -> Turn;
    fn castling(&self) -> CastlingRights;
    fn ep_target(&self) -> EpTargetSquare;
    /// Sources that don't track the clocks get `0 1`.
    fn plys_50(&self) -> Ply { Ply::default() }
    fn full_move(&self) -> FullMoveCount { FullMoveCount::from(1) }
}

impl FenSource for Position {
    fn pieces(&self) -> &PieceInfo { &self.piece_info }
    fn turn(&self) -> Turn { self.get_turn() }
    fn castling(&self) -> CastlingRights { self.get_castling() }
    fn ep_target(&self) -> EpTargetSquare { self.get_ep_target_square() }
    fn plys_50(&self) -> Ply { Position::plys_50(self) }
    fn full_move(&self) -> FullMoveCount { Position::full_move(self) }
}

pub struct FenExport<'a, S: FenSource + ?Sized = Position>(pub &'a S);

impl<'a, S: FenSource + ?Sized> fmt::Display for FenExport<'a, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = self.0;

        write!(
            f,
            "{} {} {} {} {} {}",
            PiecePlacementInfo(s.pieces()),
            s.turn(),
            s.castling(),
            s.ep_target(),
            s.plys_50(),
            s.full_move()
        )
    }
}

// pgn spec: https://www.thechessdrum.net/PGN_Reference.txt

/// 3.2.4: Reduced export format
///
/// A PGN game represented using export format is said to be in "reduced export
/// format" if all of the following hold: 1) it has no commentary, 2) it has
/// only the standard seven tag roster identification information ("STR", see
/// below), 3) it has no recursive annotation variations ("RAV", see below), and
/// 4) it has no numeric annotation glyphs ("NAG", see below).  Reduced export
/// format is used for bulk storage of unannotated games.  It represents a
/// minimum level of standard conformance for a PGN exporting application.
pub struct ReducedPgn(pub PgnTagPairSection, pub PgnMoveTextSection);

impl ReducedPgn {
    /// 9.7: Alternative starting positions
    ///
    /// There are two tags defined for assistance with describing games that did
    /// not start from the usual initial array.
    ///
    ///
    /// 9.7.1: Tag: SetUp
    ///
    /// This tag takes an integer that denotes the "set-up" status of the game.
    /// A value of "0" indicates that the game has started from the usual
    /// initial array. A value of "1" indicates that the game started from a
    /// set-up position; this position is given in the "FEN" tag pair.  This
    /// tag must appear for a game starting with a set-up position.  If it
    /// appears with a tag value of "1", a FEN tag pair must also appear.
    ///
    ///
    /// 9.7.2: Tag: FEN
    ///
    /// This tag uses a string that gives the Forsyth-Edwards Notation for the
    /// starting position used in the game.  FEN is described in a later
    /// section of this document.  If a SetUp tag appears with a tag value
    /// of "1", the FEN tag pair is also required.
    pub fn start_position(&self) -> Result<Position, FenParseError> {
        let mut has_setup = false;
        let mut fen_string = None;

        for PgnTagPair(key, value) in &self.0.0 {
            match *key {
                "SetUp" if value == "1" => has_setup = true,
                "FEN" => fen_string = Some(value),
                _ => {}
            }
        }

        // Apply the custom FEN if provided
        if has_setup && let Some(fen) = fen_string {
            return Position::from_fen(fen);
        }

        Ok(Position::start_position())
    }

    /// Returns the moves in SAN format, without move numbers or annotations.
    pub fn moves(&self) -> impl Iterator<Item = &str> {
        self.1.0.iter().filter_map(|move_info| {
            if let PgnMoveInfo::Move(san_str) = move_info {
                Some(san_str.as_str())
            }
            else {
                None
            }
        })
    }

    /// From<(Current Position, Subsequent Moves)>
    pub fn from_current_pos(mut pos: Position, moves: &[Move]) -> Self {
        let (move_tokens, game_result) = {
            let mut xs: Vec<PgnMoveInfo> = vec![];

            let game_result = PgnResultValue(pos.game_result());
            xs.insert(0, PgnMoveInfo::GameTerminationMarker(game_result));

            for mov in moves.iter().rev().cloned() {
                pos.unmake_move(mov, &mut ());

                let stm = pos.get_turn();
                let fmc = pos.full_move();

                let san = format!("{}", SAN { context: &pos, mov });
                xs.insert(0, PgnMoveInfo::Move(san));

                if stm == colors::WHITE || xs[0].is_annotation() {
                    xs.insert(0, PgnMoveInfo::MoveNumberIndication(fmc, stm));
                }
            }

            let stm = pos.get_turn();
            let fmc = pos.full_move();
            if stm == colors::BLACK {
                xs.insert(0, PgnMoveInfo::MoveNumberIndication(fmc, stm));
            }

            (xs, game_result)
        };

        let fen = format!("{}", FenExport(&pos));

        let moves_sec = PgnMoveTextSection(move_tokens);
        let tags_sec = PgnTagPairSection(vec![
            PgnTagPair("FEN", fen),
            PgnTagPair("SetUp", "1".to_string()),
            PgnTagPair("Result", game_result.to_string()),
        ]);

        Self(tags_sec, moves_sec)
    }

    /// From<(Initial Position, Subsequent Moves)>
    pub fn from_initial_pos(pos: &mut Position, moves: &[Move]) -> Self {
        let (move_tokens, game_result) = {
            let mut xs: Vec<PgnMoveInfo> = vec![];
            for mov in moves.iter().cloned() {
                let stm = pos.get_turn();
                let fmc = pos.full_move();

                // 8.2.2.2: Export format move number indications
                //
                // [...]
                //
                // All white move elements have a preceding move number indication.  A black
                // move element has a preceding move number indication only in
                // two cases: first, if there is intervening annotation or
                // commentary between the black move and the previous white
                // move; and second, if there is no previous white move in the
                // special case where a game starts from a position where Black is the active
                // player.
                // There are no other cases where move number indications appear in PGN export
                // format.
                if stm == colors::WHITE || xs.is_empty() || xs[xs.len() - 1].is_annotation() {
                    xs.push(PgnMoveInfo::MoveNumberIndication(fmc, stm));
                }

                let san = format!("{}", SAN { context: pos, mov });
                xs.push(PgnMoveInfo::Move(san));

                pos.make_move(mov, &mut ());
            }

            let game_result = PgnResultValue(pos.game_result());
            xs.push(PgnMoveInfo::GameTerminationMarker(game_result));

            (xs, game_result)
        };

        for mov in moves.iter().rev().cloned() {
            pos.unmake_move(mov, &mut ());
        }

        let fen = format!("{}", FenExport(pos));

        let moves_sec = PgnMoveTextSection(move_tokens);
        let tags_sec = PgnTagPairSection(vec![
            PgnTagPair("FEN", fen),
            PgnTagPair("SetUp", "1".to_string()),
            PgnTagPair("Result", game_result.to_string()),
        ]);

        Self(tags_sec, moves_sec)
    }
}

impl fmt::Display for ReducedPgn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)?;
        self.1.fmt(f)
    }
}

#[derive(Debug, Error)]
pub enum PgnParseError {
    #[error("Malformed tag: missing closing bracket or space separator")]
    MalformedTag,

    #[error("Unknown or invalid tag key (Reduced PGN only supports STR and FEN/SetUp)")]
    UnknownTagKey,

    #[error("Invalid PGN move text token: {0}")]
    InvalidMoveTextToken(#[from] PgnMoveInfoParseError),
}

impl TryFrom<&mut Tokenizer<'_>> for ReducedPgn {
    type Error = PgnParseError;

    fn try_from(value: &mut Tokenizer<'_>) -> Result<Self, Self::Error> {
        let mut tags = Vec::new();
        let mut moves = Vec::new();

        loop {
            value.skip_ws();

            // not splitting the tag and moves section by newlines, such that we can also
            // parse a flattened pgn, like in the uci input format.
            match value.peek_next_char() {
                Some('[') => {
                    value.consume_char(); // Consume the '['

                    let inner = value.take_until(']').ok_or(PgnParseError::MalformedTag)?;
                    let (key, val) = inner.trim().split_once(' ').ok_or(PgnParseError::MalformedTag)?;

                    // Strictly enforce the Reduced PGN specification keys.
                    let static_key: &'static str = match key {
                        "Event" => "Event",
                        "Site" => "Site",
                        "Date" => "Date",
                        "Round" => "Round",
                        "White" => "White",
                        "Black" => "Black",
                        "Result" => "Result",
                        "FEN" => "FEN",
                        "SetUp" => "SetUp",
                        _ => return Err(PgnParseError::UnknownTagKey),
                    };

                    let clean_val = val.trim().trim_matches('"').to_string();

                    tags.push(PgnTagPair(static_key, clean_val));
                }
                Some(_) if let Some(token) = value.next_token() => moves.push(token.parse::<PgnMoveInfo>()?),
                // end of stream
                _ => {
                    break;
                }
            }
        }

        Ok(Self(PgnTagPairSection(tags), PgnMoveTextSection(moves)))
    }
}

pub struct PgnImport<'a, 'b>(pub &'a mut Tokenizer<'b>);

#[derive(Debug, Error)]
pub enum PgnImportError {
    #[error("Invalid FEN provided in PGN tags: {0}")]
    FenError(#[from] FenParseError),

    #[error("Error parsing PGN: {0}")]
    PgnParseError(#[from] PgnParseError),

    #[error("Invalid SAN move: {0}")]
    InvalidSanMove(#[from] SanParseError),
}

impl<'a, 'b> TryFrom<PgnImport<'a, 'b>> for Position {
    type Error = PgnImportError;

    fn try_from(pgn: PgnImport<'a, 'b>) -> Result<Self, Self::Error> {
        let pgn = ReducedPgn::try_from(pgn.0)?;

        let mut position = pgn.start_position()?;

        for san in pgn.moves() {
            position.make_move(Move::from_san(san, &position)?, &mut ());
        }

        Ok(position)
    }
}

// For PGN export format, there are no white space characters between the left
// bracket and the tag name, there are no white space characters between the tag
// value and the right bracket, and there is a single space character between
// the tag name and the tag value.
pub struct PgnTagPair<A, B>(pub A, pub B);

impl<A: fmt::Display, B: fmt::Display> fmt::Display for PgnTagPair<A, B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // todo: we could check the length of fmt(self.a) or fmt(self.b), and introduce
        // a linebreak if that would overflow the 255 char limit.
        write!(f, "[{} \"{}\"]", self.0, self.1)
    }
}

// 8.1.1.7: The Result tag
//
// The Result field value is the result of the game.  It is always exactly the
// same as the game termination marker that concludes the associated movetext.
// It is always one of four possible values: "1-0" (White wins), "0-1" (Black
// wins), "1/2-1/2" (drawn game), and "*" (game still in progress, game
// abandoned, or result otherwise unknown).  Note that the digit zero is used in
// both of the first two cases; not the letter "O".
//
// All possible examples:
//
// [Result "0-1"]
// [Result "1-0"]
// [Result "1/2-1/2"]
// [Result "*"]
#[derive(Clone, Copy)]
pub struct PgnResultValue(pub Option<GameResult>);

impl fmt::Display for PgnResultValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self.0 {
            Some(GameResult::Win { relative_to: colors::WHITE }) => "1-0",
            Some(GameResult::Win { relative_to: colors::BLACK }) => "0-1",
            Some(GameResult::Draw) => "1/2-1/2",
            None => "*",
            _ => unreachable!(),
        })
    }
}

#[derive(Debug, Error)]
pub enum PgnResultValueParseError {
    #[error("Invalid game termination marker: {0}")]
    InvalidValue(#[from] ValueOutOfSetError<&'static str>),
}

impl FromStr for PgnResultValue {
    type Err = PgnResultValueParseError;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "1-0" => Ok(Self(Some(GameResult::Win { relative_to: colors::WHITE }))),
            "0-1" => Ok(Self(Some(GameResult::Win { relative_to: colors::BLACK }))),
            "1/2-1/2" => Ok(Self(Some(GameResult::Draw))),
            "*" => Ok(Self(None)),
            _ => Err(ValueOutOfSetError::new("The value", &["1-0", "0-1", "1/2-1/2", "*"]).into()),
        }
    }
}

// Some tag values may be composed of a sequence of items.  For example, a
// consultation game may have more than one player for a given side.  When this
// occurs, the single character ":" (colon) appears between adjacent items.
// Because of this use as an internal separator in strings, the colon should not
// otherwise appear in a string.
pub struct ColonSeparated<T>(pub T);

impl<I> fmt::Display for ColonSeparated<I>
where
    for<'a> &'a I: IntoIterator<Item: fmt::Display>,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut iter = self.0.into_iter();

        if let Some(first) = iter.next() {
            write!(f, "{first}")?;
        }

        for item in iter {
            write!(f, ":{item}")?;
        }

        f.write_char(']')
    }
}

/// 8.1: Tag pair section
///
/// The tag pair section is composed of a series of zero or more tag pairs.
pub struct PgnTagPairSection(pub Vec<PgnTagPair<&'static str, String>>);

impl fmt::Display for PgnTagPairSection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // PGN import format may have multiple tag pairs on the same line and may even
        // have a tag pair spanning more than a single line.  Export format requires
        // each tag pair to appear left justified on a line by itself; a single
        // empty line follows the last tag pair.
        for tag_pair in self.0.iter() {
            writeln!(f, "{tag_pair}")?;
        }
        writeln!(f)
    }
}

/// The move and a optional annotation.
pub enum PgnMoveInfo {
    /// The fullmove number and the current player.
    MoveNumberIndication(FullMoveCount, Color),

    /// The move in standard algebraic notation (SAN).
    Move(String),

    /// An annotation.
    Annotation(String),

    /// The game termination marker.
    GameTerminationMarker(PgnResultValue),
}

impl PgnMoveInfo {
    pub fn is_annotation(&self) -> bool { matches!(self, Self::Annotation(_)) }
}

impl fmt::Display for PgnMoveInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MoveNumberIndication(fmc, stm) => match *stm {
                colors::WHITE => write!(f, "{fmc}."),
                colors::BLACK => write!(f, "{fmc}..."),
                _ => unreachable!(),
            },
            Self::Move(san) => write!(f, "{san}"),
            Self::Annotation(text) => write!(f, "({text})"),
            Self::GameTerminationMarker(result) => write!(f, "{result}"),
        }
    }
}

#[derive(Debug, Error)]
pub enum PgnMoveInfoParseError {
    #[error("Invalid game termination marker: {0}")]
    InvalidGameTerminationMarker(PgnResultValueParseError),

    #[error("Invalid move number indication: {0}")]
    InvalidFmc(#[from] FullMoveCountParseError),

    #[error("Unknown move info token: {0}")]
    UnknownMoveInfoTokenError(String),
}

impl FromStr for PgnMoveInfo {
    type Err = PgnMoveInfoParseError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        if let Some(fmc_str) = value.strip_suffix("...") {
            let fmc = fmc_str.parse::<FullMoveCount>()?;
            Ok(Self::MoveNumberIndication(fmc, colors::BLACK))
        }
        else if let Some(fmc_str) = value.strip_suffix('.') {
            let fmc = fmc_str.parse::<FullMoveCount>()?;
            Ok(Self::MoveNumberIndication(fmc, colors::WHITE))
        }
        else if let Some(annotation) = value.strip_circumfix('(', ')') {
            Ok(Self::Annotation(annotation.trim().to_string()))
        }
        else if let Ok(termination) = value.parse::<PgnResultValue>() {
            Ok(Self::GameTerminationMarker(termination))
        }
        else {
            Ok(PgnMoveInfo::Move(value.to_string()))
        }
    }
}

/// 8.2: Movetext section
///
/// The movetext section is composed of chess moves, move number indications,
/// optional annotations, and a single concluding game termination marker.
pub struct PgnMoveTextSection(pub Vec<PgnMoveInfo>);

impl fmt::Display for PgnMoveTextSection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // In PGN export format, tokens in the movetext are placed left justified on
        // successive text lines each of which has less than 80 printing characters.  As
        // many tokens as possible are placed on a line with the remainder appearing on
        // successive lines.  A single space character appears between any two adjacent
        // symbol tokens on the same line in the movetext.  As with the tag pair
        // section, a single empty line follows the last line of data to
        // conclude the movetext section.
        let mut width = 0;
        let mut iter = self.0.iter();

        if let Some(first) = iter.next() {
            let text = first.to_string();
            f.write_str(&text)?;
            width = text.len();
        }

        for token in iter {
            let text = token.to_string();
            if width + 1 + text.len() >= 80 {
                f.write_char('\n')?;
                f.write_str(&text)?;
                width = text.len();
            }
            else {
                f.write_char(' ')?;
                f.write_str(&text)?;
                width += 1 + text.len();
            }
        }

        writeln!(f)
    }
}

impl fmt::Debug for Position {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&format!("board:\n{}\n", String::from(self)))?;
        f.write_str(&format!("turn: {:?}\n", self.get_turn()))?;
        f.write_str(&format!("ply: {:?}\n", self.ply()))?;
        Ok(())
    }
}

impl fmt::Display for Position {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&String::from(self)) }
}
impl From<&Position> for String {
    fn from(val: &Position) -> Self {
        let mut result = String::new();
        for rank in (0..=7).rev() {
            result.push_str(&(rank + 1).to_string());
            result.push(' ');
            for file in 0..=7 {
                let sq = Square::from((File::try_from(file).unwrap(), Rank::try_from(rank).unwrap()));
                let piece = val.get_piece(sq);
                let c: char = piece.into();
                result.push(c);
                result.push(' ');
            }
            result.push('\n');
        }
        result.push_str("  a b c d e f g h");
        result
    }
}

pub mod fen {
    use super::*;

    pub fn piece_placement(tok: &mut Tokenizer<'_>) -> Result<PieceInfo, FenParseError> {
        let mut piece_info = PieceInfo::default();
        let mut sq = squares::H8.v() as i8;
        for char in tok.skip_ws().chars() {
            match char {
                '/' => continue,
                '1'..='8' => {
                    let rank = Rank::try_from(char).map_err(FenParseError::InvalidRank)?;
                    let rank = i8::from(rank);
                    sq -= rank + 1
                }
                _ => {
                    let piece = Piece::try_from(char).map_err(FenParseError::InvalidPiece)?;
                    let pos_sq = Square::try_from(sq as u8).map_err(|_| FenParseError::InvalidFenSquare)?.flip_h();

                    piece_info.put_piece(pos_sq, piece, &mut ());
                    sq -= 1;
                }
            }
            if sq < squares::A1.v() as i8 {
                break;
            }
        }
        Ok(piece_info)
    }

    pub fn side_to_move(fen: &mut Tokenizer<'_>) -> Result<Turn, FenParseError> { Turn::try_from(fen).map_err(FenParseError::TurnPart) }

    pub fn castling_ability(fen: &mut Tokenizer<'_>) -> Result<CastlingRights, FenParseError> {
        CastlingRights::try_from(fen).map_err(FenParseError::CastlingPart)
    }

    pub fn ep_target_square(fen: &mut Tokenizer<'_>) -> Result<EpTargetSquare, FenParseError> {
        EpTargetSquare::try_from(fen).map_err(FenParseError::EpSquarePart)
    }

    pub fn halfmove_clock(fen: &mut Tokenizer<'_>) -> Result<Ply, FenParseError> { Ply::try_from(fen).map_err(FenParseError::Plys50Part) }

    pub fn fullmove_counter(fen: &mut Tokenizer<'_>) -> Result<FullMoveCount, FenParseError> {
        FullMoveCount::try_from(fen).map_err(FenParseError::FullMoveCountPart)
    }
}

pub struct FenImport<'a, 'b>(pub &'a mut Tokenizer<'b>);

#[derive(Debug, Error)]
pub enum FenParseError {
    #[error("Invalid rank: {0}")]
    InvalidRank(RankParseError<char>),

    #[error("Invalid piece: {0}")]
    InvalidPiece(PieceParseError),

    #[error("Invalid square reached.")]
    InvalidFenSquare,

    #[error("Failed to parse turn part: {0}")]
    TurnPart(ColorTokenizationError),

    #[error("Failed to parse castling availability part: {0}")]
    CastlingPart(CastlingSideTokenizationError),

    #[error("Failed to parse en passant capture square part: {0}")]
    EpSquarePart(EpTargetSquareTokenizationError),

    #[error("Failed to parse half moves to 50 move rule: {0}")]
    Plys50Part(PlyTokenizationError),

    #[error("Failed to parse full move clock part: {0}")]
    FullMoveCountPart(FullMoveCountTokenizationError),
}

/// The six fields of a FEN string, parsed but not yet turned into a `Position`.
pub struct FenParts {
    pub pieces: PieceInfo,
    pub turn: Turn,
    pub castling: CastlingRights,
    pub ep_target: EpTargetSquare,
    pub plys50: Ply,
    pub full_move: FullMoveCount,
}

impl<'a, 'b> FenImport<'a, 'b> {
    pub fn parts(self) -> Result<FenParts, FenParseError> {
        let fen = self.0;

        // std fen format order
        let pieces = fen::piece_placement(fen)?;
        let turn = fen::side_to_move(fen.skip_ws())?;
        let castling = fen::castling_ability(fen.skip_ws())?;
        let ep_target = fen::ep_target_square(fen.skip_ws())?;
        let plys50 = fen::halfmove_clock(fen.skip_ws())?;
        let full_move = fen::fullmove_counter(fen.skip_ws())?;
        // fen order end

        Ok(FenParts { pieces, turn, castling, ep_target, plys50, full_move })
    }
}

impl<'a, 'b> TryFrom<FenImport<'a, 'b>> for Position {
    type Error = FenParseError;

    fn try_from(fen: FenImport<'a, 'b>) -> Result<Self, Self::Error> {
        let FenParts { pieces, turn, castling, ep_target, plys50, full_move } = fen.parts()?;

        let state = StateInfo {
            turn,
            castling,
            ep_capture_square: EpCaptureSquare::from((ep_target, !turn)),
            ply: Ply::from((full_move, turn)),
            plys50,
            ..Default::default()
        };

        Ok(Position::init(pieces, state))
    }
}

pub struct EpdLineImport<'a, 'b>(pub &'a mut Tokenizer<'b>);

#[derive(Debug, Error)]
pub enum EpdLineParseError {
    #[error("Failed to parse FEN part of EPD: {0}")]
    FenError(#[from] FenParseError),

    #[error("Failed to parse EPD operations: {0}")]
    EpdOperationsError(#[from] EpdOpParseError),
}

impl<'a, 'b> TryFrom<EpdLineImport<'a, 'b>> for (Position, Vec<EpdOp>) {
    type Error = EpdLineParseError;

    fn try_from(epd: EpdLineImport<'a, 'b>) -> Result<Self, Self::Error> {
        let epd = epd.0;

        // ref: https://www.chessprogramming.org/Extended_Position_Description#EPD_Syntax

        // -=*=- standard epd position notation parts -=*=-
        //
        let pieces = fen::piece_placement(epd)?;
        let turn = fen::side_to_move(epd.skip_ws())?;
        let castling = fen::castling_ability(epd.skip_ws())?;
        let ep_target_square = fen::ep_target_square(epd.skip_ws())?;

        // -=*=- support for fen-ish epds -=*=-
        //
        // some files have the .epd ending but are actually
        // just <fen+epd-ops> and not proper epds.
        // try to parse the next 2 tokens as ply50 and fmc. if this fails that is ok and
        // we will fall back to the defaults expected by the standard epd
        // format. note that this will never accidantely swallow an opcode,
        // since opcodes are guaranteed to stard with a letter.
        let mut plys50 = {
            type Ply50 = Ommittable<Ply>;
            if let Ok(Ommittable(Some(plys50))) = Ply50::try_from(epd.skip_ws()) {
                plys50
            }
            else {
                Ply::from(0)
            }
        };
        let mut fmc = {
            type Fmc = Ommittable<FullMoveCount>;
            if let Ok(Ommittable(Some(fmc))) = Fmc::try_from(epd.skip_ws()) {
                fmc
            }
            else {
                FullMoveCount::from(1)
            }
        };

        // -=*=- operations -=*=-
        //
        let mut ops = vec![];
        while epd.has_next_char() {
            let op = EpdOp::try_from(&mut *epd)?;
            match op.0.as_str() {
                "hmvc" if let Ok(hmvc) = op.1.parse::<Ply>() => plys50 = hmvc,
                "fmvn" if let Ok(fmvn) = op.1.parse::<FullMoveCount>() => fmc = fmvn,
                // todo: rc repetition count
                _ => {}
            };
            ops.push(op);
            epd.skip_ws();
        }

        let state = StateInfo {
            turn,
            castling,
            ep_capture_square: EpCaptureSquare::from((ep_target_square, !turn)),
            ply: Ply::from((fmc, turn)),
            plys50,
            ..Default::default()
        };

        let pos = Position::init(pieces, state);

        Ok((pos, ops))
    }
}

#[derive(Debug, Clone)]
pub struct EpdOp(pub String, pub String);

#[derive(Debug, Error)]
pub enum EpdOpParseError {
    #[error("EPD operation is missing its code")]
    MissingCode,

    #[error("EPD operation is missing its argument or doesn't end in a semicolon")]
    MissingArgumentOrSemicolon,
}

impl TryFrom<&'_ mut Tokenizer<'_>> for EpdOp {
    type Error = EpdOpParseError;

    fn try_from(tok: &mut Tokenizer) -> Result<Self, Self::Error> {
        let code = tok.next_token().ok_or(Self::Error::MissingCode)?;

        let mut arg = tok.skip_ws().take_until(';').ok_or(Self::Error::MissingArgumentOrSemicolon)?;

        if let Some(stripped_arg) = arg.strip_circumfix('"', '"') {
            arg = stripped_arg;
        }

        Ok(Self(code.to_string(), arg.to_string()))
    }
}

pub struct Ommittable<T>(pub Option<T>);

#[derive(Debug, Error)]
pub enum ParseOmmittableError<E> {
    #[error("Failed to parse inner value: {0}")]
    Inner(#[from] E),
}

impl<'a, 'b, T: for<'c, 'd> TryFrom<&'c mut Tokenizer<'d>, Error: std::error::Error>> TryFrom<&'a mut Tokenizer<'b>> for Ommittable<T> {
    type Error = ParseOmmittableError<<T as TryFrom<&'a mut Tokenizer<'b>>>::Error>;

    fn try_from(tok: &'a mut Tokenizer<'b>) -> Result<Self, Self::Error> {
        if tok.peek_next_char() == Some('-') {
            tok.next_char(); // consume
            return Ok(Self(None));
        }

        match T::try_from(&mut *tok) {
            Ok(t) => Ok(Self(Some(t))),
            Err(e) => Err(e.into()),
        }
    }
}
