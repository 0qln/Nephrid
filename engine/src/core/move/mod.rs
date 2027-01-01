use core::fmt;
use move_flags as f;
use std::{
    fmt::Write,
    iter,
    ops::{self, ControlFlow},
    slice,
};
use thiserror::Error;

use crate::{
    core::{
        bitboard::Bitboard,
        castling::{CastlingSideParseError, castling_sides},
        color::colors,
        coordinates::{EpCaptureSquare, EpTargetSquare, File, Rank, Square, SquareTokenizationError, files, ranks},
        move_iter::{
            bishop::Bishop,
            fold_moves,
            king::{self},
            knight,
            opt::AllLegal,
            rook::Rook,
            sliding_piece::SlidingAttacks,
        },
        piece::{Piece, PieceType, PromoPieceTokenizationError, piece_type},
        position::{CheckState, Position},
    },
    impl_variants,
    misc::{InvalidValueError, List, ValueOutOfRangeError},
    uci::tokens::Tokenizer,
};

use super::{castling::CastlingSide, piece::PromoPieceType};

#[cfg(test)] mod test;

pub struct LongAlgebraicNotation;

pub struct LongAlgebraicUciNotation<'a, 'b, 'c> {
    pub tokens: &'a mut Tokenizer<'c>,
    pub context: &'b Position,
}

impl<'a, 'b, 'c> LongAlgebraicUciNotation<'a, 'b, 'c> {
    pub const fn new(tokenizer: &'a mut Tokenizer<'c>, position: &'b Position) -> Self {
        Self {
            tokens: tokenizer,
            context: position,
        }
    }
}

pub struct StandardAlgebraicNotationParser<'a, 'b> {
    pub san: &'a str,
    pub context: &'b Position,
}

impl<'a, 'b> StandardAlgebraicNotationParser<'a, 'b> {
    pub const fn new(san: &'a str, context: &'b Position) -> Self { Self { san, context } }
}

#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub struct MoveFlag {
    v: TMoveFlag,
}

pub type TMoveFlag = u8;

impl_variants! {
    TMoveFlag as MoveFlag in move_flags {
        QUIET                    = 0b0000,
        DOUBLE_PAWN_PUSH         = 0b0001,
        PROMOTION_KNIGHT         = 0b0010,
        PROMOTION_BISHOP         = 0b0011,
        PROMOTION_ROOK           = 0b0100,
        PROMOTION_QUEEN          = 0b0101,
        CAPTURE_PROMOTION_KNIGHT = 0b0110,
        CAPTURE_PROMOTION_BISHOP = 0b0111,
        CAPTURE_PROMOTION_ROOK   = 0b1000,
        CAPTURE_PROMOTION_QUEEN  = 0b1001,
        KING_CASTLE              = 0b1010,
        QUEEN_CASTLE             = 0b1011,
        CAPTURE                  = 0b1100,
        EN_PASSANT               = 0b1101,
    }
}

pub type PromoPieceConvertError = InvalidValueError<MoveFlag>;

impl TryFrom<MoveFlag> for PromoPieceType {
    type Error = PromoPieceConvertError;

    fn try_from(flag: MoveFlag) -> Result<Self, Self::Error> {
        if !flag.is_promo() {
            Err(Self::Error::new(flag))
        }
        else {
            let v = (flag.v() - 2) % 4 + 2;
            // Safety: promotion flags map to knight..=queen.
            Ok(unsafe { PromoPieceType::from_v(PieceType::from_v(v)) })
        }
    }
}

impl fmt::Debug for MoveFlag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let variant = match *self {
            f::QUIET => "QUIET",
            f::DOUBLE_PAWN_PUSH => "DOUBLE_PAWN_PUSH",
            f::PROMOTION_KNIGHT => "PROMOTION_KNIGHT",
            f::PROMOTION_BISHOP => "PROMOTION_BISHOP",
            f::PROMOTION_ROOK => "PROMOTION_ROOK",
            f::PROMOTION_QUEEN => "PROMOTION_QUEEN",
            f::CAPTURE_PROMOTION_KNIGHT => "CAPTURE_PROMOTION_KNIGHT",
            f::CAPTURE_PROMOTION_BISHOP => "CAPTURE_PROMOTION_BISHOP",
            f::CAPTURE_PROMOTION_ROOK => "CAPTURE_PROMOTION_ROOK",
            f::CAPTURE_PROMOTION_QUEEN => "CAPTURE_PROMOTION_QUEEN",
            f::KING_CASTLE => "KING_CASTLE",
            f::QUEEN_CASTLE => "QUEEN_CASTLE",
            f::CAPTURE => "CAPTURE",
            f::EN_PASSANT => "EN_PASSANT",
            _ => unreachable!(),
        };
        f.debug_struct("MoveFlag").field("v", &variant).finish()
    }
}

impl MoveFlag {
    #[inline]
    pub const fn is_capture(&self) -> bool {
        self.v == f::CAPTURE.v || self.v == f::EN_PASSANT.v || (self.v >= f::CAPTURE_PROMOTION_KNIGHT.v && self.v <= f::CAPTURE_PROMOTION_QUEEN.v)
    }

    #[inline]
    pub const fn is_promo(&self) -> bool { self.v >= f::PROMOTION_KNIGHT.v && self.v <= f::CAPTURE_PROMOTION_QUEEN.v }
}

impl From<(PromoPieceType, bool)> for MoveFlag {
    fn from((piece_type, captures): (PromoPieceType, bool)) -> Self {
        let mut v = piece_type.v().v();
        if captures {
            v += 4;
        }
        Self { v }
    }
}

impl TryFrom<TMoveFlag> for MoveFlag {
    type Error = ValueOutOfRangeError<TMoveFlag>;

    #[inline]
    fn try_from(value: TMoveFlag) -> Result<Self, Self::Error> {
        match value {
            0..=13 => Ok(MoveFlag { v: value }),
            x => Err(ValueOutOfRangeError::new(x, 0..=13)),
        }
    }
}

const impl From<CastlingSide> for MoveFlag {
    fn from(value: CastlingSide) -> Self {
        match value {
            castling_sides::KING_SIDE => f::KING_CASTLE,
            castling_sides::QUEEN_SIDE => f::QUEEN_CASTLE,
            _ => unreachable!(),
        }
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Hash)]
pub struct Move {
    v: u16,
}

const impl Default for Move {
    fn default() -> Self { Self::null() }
}

impl Move {
    pub const SHIFT_FROM: u16 = 0;
    pub const SHIFT_TO: u16 = 6;
    pub const SHIFT_FLAG: u16 = 12;

    pub const MASK_FROM: u16 = 0b111111 << Move::SHIFT_FROM;
    pub const MASK_TO: u16 = 0b111111 << Move::SHIFT_TO;
    pub const MASK_FLAG: u16 = 0b1111 << Move::SHIFT_FLAG;
    pub const MASK_SQ: u16 = Move::MASK_FROM | Move::MASK_TO;

    #[inline]
    pub const fn null() -> Self { Move { v: 0 } }

    #[inline]
    pub const fn v(&self) -> u16 { self.v }

    #[inline]
    pub const fn new(from: Square, to: Square, flag: MoveFlag) -> Self {
        Move {
            v: ((from.v() as u16) << Move::SHIFT_FROM) | ((to.v() as u16) << Move::SHIFT_TO) | ((flag.v as u16) << Move::SHIFT_FLAG),
        }
    }

    #[inline]
    pub const fn get_from(&self) -> Square {
        // Safety: 6 bits can only ever contain a value in range 0..64
        unsafe {
            let val = (self.v & Move::MASK_FROM) >> Move::SHIFT_FROM;
            Square::from_v(val as u8)
        }
    }

    #[inline]
    pub const fn get_to(&self) -> Square {
        // Safety: 6 bits can only ever contain a value in range 0..64
        unsafe {
            let val = (self.v & Move::MASK_TO) >> Move::SHIFT_TO;
            Square::from_v(val as u8)
        }
    }

    /// Returns (from, to) for rook move of castling.
    #[inline]
    pub const fn rook_castling(flag: MoveFlag, rank: Rank) -> Option<(Square, Square)> {
        match flag {
            move_flags::KING_CASTLE => {
                let rook_from = Square::from((files::H, rank));
                let rook_to = Square::from((files::F, rank));
                Some((rook_from, rook_to))
            }
            move_flags::QUEEN_CASTLE => {
                let rook_from = Square::from((files::A, rank));
                let rook_to = Square::from((files::D, rank));
                Some((rook_from, rook_to))
            }
            _ => None,
        }
    }

    /// If this move is a capture, returns the square on which the captured
    /// piece will be removed.
    pub fn get_capture_sq(&self) -> Option<Square> {
        let flag = self.get_flag();
        let to = self.get_to();
        match flag {
            f::EN_PASSANT => {
                let target_sq = EpTargetSquare::try_from(to).ok()?;
                let capture_sq = EpCaptureSquare::from(target_sq);
                capture_sq.v()
            }
            f if f.is_capture() => Some(to),
            _ => None,
        }
    }

    #[inline]
    pub fn get_flag(&self) -> MoveFlag {
        // Safety: The inner move flag bits are only ever set from a MoveFlag
        // struct.
        unsafe {
            let val = (self.v & Move::MASK_FLAG) >> Move::SHIFT_FLAG;
            MoveFlag::try_from(val as u8).unwrap_unchecked()
        }
    }

    /// Convenience wrapper.
    #[inline]
    pub fn from_lan(lan: &str, context: &Position) -> Result<Move, LanParseError> {
        let tok = &mut Tokenizer::new(lan);
        let mov = LongAlgebraicUciNotation::new(tok, context);
        Move::try_from(mov)
    }

    /// Convenience wrapper.
    #[inline]
    pub fn from_san(san: &str, context: &Position) -> Result<Move, SanParseError> {
        let mov = StandardAlgebraicNotationParser::new(san, context);
        Move::try_from(mov)
    }
}

impl From<Move> for (Square, Square, MoveFlag) {
    #[inline]
    fn from(value: Move) -> Self { (value.get_from(), value.get_to(), value.get_flag()) }
}

/// A move as UCI writes it: from, to and the promotion piece. Other move
/// representations (e.g. a separate move generator's) implement it to print
/// their moves the way nephrid does.
pub trait UciMove {
    fn uci_from(&self) -> Square;
    fn uci_to(&self) -> Square;
    fn uci_promotion(&self) -> Option<PromoPieceType>;

    /// The move in UCI notation, e.g. `e2e4`, `e7e8q`, or `e1g1` for castling.
    fn uci(&self) -> Uci<'_, Self> { Uci(self) }
}

/// Displays a [`UciMove`] in UCI notation.
pub struct Uci<'a, M: ?Sized>(&'a M);

impl<M: UciMove + ?Sized> fmt::Display for Uci<'_, M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}{}", self.0.uci_from(), self.0.uci_to())?;
        if let Some(promo) = self.0.uci_promotion() {
            write!(f, "{promo}")?;
        }
        Ok(())
    }
}

impl UciMove for Move {
    fn uci_from(&self) -> Square { self.get_from() }
    fn uci_to(&self) -> Square { self.get_to() }
    fn uci_promotion(&self) -> Option<PromoPieceType> { PromoPieceType::try_from(self.get_flag()).ok() }
}

impl fmt::Display for Move {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.v == 0 {
            write!(f, "0000")
        }
        else {
            fmt::Display::fmt(&self.uci(), f)
        }
    }
}

impl fmt::Debug for Move {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Move")
            .field("from", &self.get_from())
            .field("to", &self.get_to())
            .field("flag", &self.get_flag())
            .finish()
    }
}

pub struct SAN<'a> {
    pub context: &'a Position,
    pub mov: Move,
}

/// # SAN moves formatting
///
/// https://www.thechessdrum.net/PGN_Reference.txt
impl<'a> fmt::Display for SAN<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let flag = self.mov.get_flag();

        match flag {
            move_flags::KING_CASTLE => return write!(f, "O-O"),
            move_flags::QUEEN_CASTLE => return write!(f, "O-O-O"),
            _ => (),
        };

        let from = self.mov.get_from();
        let from_bb = Bitboard::from(from);
        let from_file = File::from(from);
        let from_rank = Rank::from(from);
        let to = self.mov.get_to();
        let piece = self.context.get_piece(from);
        let piece_type = piece.piece_type();
        let stm = self.context.get_turn();

        if piece_type != piece_type::PAWN {
            // Convert to a white piece such that we print as uppercase
            let piece = Piece::from((colors::WHITE, piece_type));
            write!(f, "{piece}")?;
        }

        // 8.2.3.4: Disambiguation
        {
            let occupancy = self.context.get_occupancy();
            let pieces = self.context.get_bitboard(piece_type, stm);
            let froms = match piece_type {
                piece_type::PAWN => Bitboard::empty(), // pawn disambiguation is handled below
                piece_type::KNIGHT => knight::lookup_attacks(to),
                piece_type::BISHOP => Bishop::lookup_attacks(to, occupancy),
                piece_type::ROOK => Rook::lookup_attacks(to, occupancy),
                piece_type::QUEEN => Rook::lookup_attacks(to, occupancy),
                piece_type::KING => king::lookup_attacks(to),
                piece_type::NONE => Bitboard::empty(),
                _ => unreachable!(),
            };
            let candidates = froms & pieces;

            if candidates.pop_cnt_gt_1() {
                // Only investigate legality of the candidates once we found a
                // pseudo legal candidate.
                let legal_mask = fold_moves::<AllLegal, _, _, _>(self.context, Bitboard::empty(), |mut acc, mov| {
                    // Accumilate all from-squares, where there exists a legal
                    // move that has our to-square as destination.
                    if mov.get_to() == to {
                        acc |= Bitboard::from(mov.get_from())
                    }
                    ControlFlow::Continue::<(), _>(acc)
                })
                .continue_value()
                .unwrap();

                let candidates = candidates & legal_mask;

                if candidates.pop_cnt_gt_1() {
                    // First, if the moving pieces can be distinguished by their
                    // originating files, the originating file letter of the
                    // moving piece is inserted immediately after the moving
                    // piece letter.
                    if candidates & Bitboard::from(from_file) == from_bb {
                        write!(f, "{from_file}")?;
                    }
                    // Second (when the first step fails), if the moving pieces can be distinguished
                    // by their originating ranks, the originating rank digit of the moving piece is
                    // inserted immediately after the moving piece letter.
                    else if candidates & Bitboard::from(from_rank) == from_bb {
                        write!(f, "{from_rank}")?;
                    }
                    // Third (when both the first and the second steps fail), the two character
                    // square coordinate of the originating square of the moving
                    // piece is inserted immediately after the moving piece
                    // letter.
                    else {
                        write!(f, "{from}")?;
                    }
                }
            }
        };

        // Captures
        if flag.is_capture() {
            if piece_type == piece_type::PAWN {
                write!(f, "{from_file}")?;
            }
            write!(f, "x")?;
        }

        // Destination Square
        write!(f, "{to}")?;

        // Promotions
        if let Ok(promo) = PromoPieceType::try_from(flag) {
            write!(f, "={}", Piece::from((colors::WHITE, promo)))?;
        }

        // 8.2.3.5: Check and checkmate indication characters
        {
            if self.context.does_check(self.mov) != CheckState::None {
                let mut pos = self.context.clone();
                pos.make_move(self.mov, &mut ());

                // If the move is a checking move, the plus sign "+" is appended
                // as a suffix to the basic SAN move notation; if the move is a
                // checkmating move, the octothorpe sign "#" is appended
                // instead.
                f.write_char(if pos.has_legal_moves() { '+' } else { '#' })?;
            }
        }

        Ok(())
    }
}

#[derive(Error, Debug)]
pub enum SanParseError {
    #[error("SAN string is too short to be valid.")]
    TooShort,

    #[error("Invalid to-square: {0}")]
    InvalidToSquare(SquareTokenizationError),

    #[error("Missing to-square")]
    MissingToSquare,

    #[error("Invalid promotion piece type: {0}")]
    InvalidPromoPieceType(PromoPieceTokenizationError),

    #[error("The SAN string does not contain enough disambiguation information. Candidate moves: {0}")]
    NotEnoughDisambiguation(Box<MoveList>),

    #[error("The SAN string does not correspond to a legal move in the given position.")]
    IllegalMove,
}

impl<'a, 'b> TryFrom<StandardAlgebraicNotationParser<'a, 'b>> for Move {
    type Error = SanParseError;

    fn try_from(parser: StandardAlgebraicNotationParser<'a, 'b>) -> Result<Self, Self::Error> {
        type E = SanParseError;

        let san = parser.san;
        let pos = parser.context;
        let tok = &mut Tokenizer::new(san);
        let us = parser.context.get_turn();
        let rank0 = if us == colors::WHITE { ranks::_1 } else { ranks::_8 };

        // Castling is indicated by the special notations, "O-O" for kingside
        // castling and "O-O-O" for queenside castling. While the FIDE handbook
        // uses the digit zero, the SAN PGN-Standard requires the capital letter
        // 'O' for its export format.
        match san {
            "O-O" | "0-0" => {
                return Ok(Move::new(
                    Square::from((files::E, rank0)),
                    Square::from((files::G, rank0)),
                    MoveFlag::from(castling_sides::KING_SIDE),
                ));
            }
            "O-O-O" | "0-0-0" => {
                return Ok(Move::new(
                    Square::from((files::E, rank0)),
                    Square::from((files::C, rank0)),
                    MoveFlag::from(castling_sides::QUEEN_SIDE),
                ));
            }
            _ => {}
        }

        // Moving piece
        let moving_type = {
            let char = tok.peek_next_char().ok_or(E::TooShort)?;
            if char.is_ascii_uppercase()
                && let Ok(pt) = PieceType::try_from(char.to_ascii_lowercase())
            {
                tok.next_char(); // consume
                pt
            }
            else {
                // If the first character is not uppercase, we assume
                // it's a pawn move and the first character is actually
                // the from-square file.
                piece_type::PAWN
            }
        };

        // First Square information
        let (file_1, rank_1) = {
            (
                File::try_from(tok.peek_next_char().ok_or(E::TooShort)?)
                    .inspect(|_| tok.consume_next_char())
                    .ok(),
                Rank::try_from(tok.peek_next_char().ok_or(E::TooShort)?)
                    .inspect(|_| tok.consume_next_char())
                    .ok(),
            )
        };

        // Captures are denoted by the lower case letter "x" immediately prior
        // to the destination square. Pawn captures with the omitted piece
        // symbol, include the file letter of the originating square of the
        // capturing pawn prior to the "x" character, even if not required for
        // unambiguousness. Some SAN variations in printed media even omit the
        // target rank if unambiguous, like dxe, which might not be accepted as
        // input format.
        let _is_capture = {
            if tok.peek_next_char() == Some('x') {
                tok.next_char(); // consume
                true
            }
            else {
                false
            }
        };

        // Second Square information
        let (file_2, rank_2) = {
            (
                tok.peek_next_char().and_then(|c| {
                    File::try_from(c).ok().inspect(|_| {
                        tok.next_char(); // consume
                    })
                }),
                tok.peek_next_char().and_then(|c| {
                    Rank::try_from(c).ok().inspect(|_| {
                        tok.next_char(); // consume
                    })
                }),
            )
        };

        // Coordinate square data
        let (from_file, from_rank, to) = {
            match (file_1, rank_1, file_2, rank_2) {
                // If the only square information contains both file and rank,
                // it's the to-square
                (Some(f), Some(r), None, None) => (None, None, Square::from((f, r))),

                // If the second square information contains both file and rank,
                // it's the to-square
                (f_1, r_1, Some(f), Some(r)) => (f_1, r_1, Square::from((f, r))),

                // Otherwise, we are missing information for the to-square.
                _ => return Err(E::MissingToSquare),
            }
        };

        // A pawn promotion requires the information about the chosen piece,
        // appended as trailing Piece letter behind the target square. The SAN
        // PGN-Standard requires an equal sign ('=') immediately following the
        // destination square.
        let promo = {
            let token = tok.peek_next_char();
            if token == Some('=') {
                tok.next_char(); // consume
                Some(PromoPieceType::try_from(tok).map_err(E::InvalidPromoPieceType)?)
            }
            else {
                // some poorly formatted SAN data, like the ERET datum
                // `... bm e8N; id "ERET 089 - Underpromotion";`
                // can contain bad data (`e8=N` would've been correct),
                // so we should try to handle those cases aswell.
                PromoPieceType::try_from(tok).ok()
            }
        };

        // Disambiguation
        let mut moves = MoveList::new();
        _ = fold_moves::<AllLegal, _, _, _>(pos, (), |_, m| {
            let m_flag = m.get_flag();
            let m_from = m.get_from();
            let m_piece = pos.get_piece(m.get_from());
            let to_matches = m.get_to() == to;

            let piece_matches = m_piece.piece_type() == moving_type;
            let rank_matches = from_rank.is_none_or(|r| r == Rank::from(m_from));
            let file_matches = from_file.is_none_or(|f| f == File::from(m_from));
            let promo_matches = promo.is_none_or(|p| Ok(p) == PromoPieceType::try_from(m_flag));

            if piece_matches && rank_matches && file_matches && to_matches && promo_matches {
                moves.push(m);
            }

            ControlFlow::Continue::<(), _>(())
        });

        match moves.len() {
            0 => Err(E::IllegalMove),
            1 => Ok(moves.as_slice()[0]),
            2.. => Err(E::NotEnoughDisambiguation(Box::new(moves))),
        }
    }
}

#[derive(Error, Debug)]
pub enum LanParseError {
    #[error("Invalid to-square: {0}")]
    InvalidToSquare(SquareTokenizationError),

    #[error("Invalid from-square: {0}")]
    InvalidFromSquare(SquareTokenizationError),

    #[error("Invalid promotion piece type: {0}")]
    InvalidPromoPieceType(PromoPieceTokenizationError),

    #[error("Expected a legal castling move, but destination file was unexpected: {0}")]
    IllegalCastling(CastlingSideParseError),
}

impl TryFrom<LongAlgebraicUciNotation<'_, '_, '_>> for Move {
    type Error = LanParseError;

    fn try_from(move_notation: LongAlgebraicUciNotation<'_, '_, '_>) -> Result<Self, Self::Error> {
        let from = Square::try_from(&mut *move_notation.tokens).map_err(LanParseError::InvalidFromSquare)?;

        let to = Square::try_from(&mut *move_notation.tokens).map_err(LanParseError::InvalidToSquare)?;

        let moving_p = move_notation.context.get_piece(from);
        let captured_p = move_notation.context.get_piece(to);
        let abs_dist = from.v().abs_diff(to.v());
        let captures = captured_p.piece_type() != piece_type::NONE;
        let mut flag = if captures { f::CAPTURE } else { f::QUIET };

        match moving_p.piece_type() {
            piece_type::PAWN => {
                flag = match abs_dist {
                    16 => f::DOUBLE_PAWN_PUSH,
                    7 | 9 if !captures => f::EN_PASSANT,
                    _ => match PromoPieceType::try_from(move_notation.tokens) {
                        Ok(promo_piece) => MoveFlag::from((promo_piece, captures)),
                        Err(PromoPieceTokenizationError::MissingToken) => flag,
                        Err(error) => return Err(LanParseError::InvalidPromoPieceType(error)),
                    },
                }
            }
            piece_type::KING if abs_dist == 2 => {
                let file = File::from(to);
                let side = CastlingSide::try_from(file).map_err(Self::Error::IllegalCastling)?;
                flag = MoveFlag::from(side);
            }
            _ => {}
        };

        Ok(Move::new(from, to, flag))
    }
}

/// A list of moves in a single position.
/// Since the 218 is the maximum number of moves in a single position,
/// we can use a fixed length array to store the moves and by using a
/// size of 256 we can safely index into the array with a u8.
#[derive(Clone)]
pub struct MoveList {
    inner: List<{ Self::CAPACITY }, Move>,
}

impl Extend<Move> for MoveList {
    fn extend<T: IntoIterator<Item = Move>>(&mut self, iter: T) {
        for mov in iter {
            self.push(mov)
        }
    }

    fn extend_one(&mut self, item: Move) { self.push(item) }
}

impl AsRef<[Move]> for MoveList {
    fn as_ref(&self) -> &[Move] { self.inner.as_ref() }
}

impl fmt::Debug for MoveList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { fmt::Debug::fmt(&self.inner, f) }
}

impl MoveList {
    pub const CAPACITY: usize = 256;

    /// Creates a new, empty move list.
    #[inline]
    pub fn new() -> Self { Self { inner: List::new() } }

    #[inline]
    pub fn len(&self) -> u8 { self.inner.len() as u8 }

    pub fn clear(&mut self) { self.inner.clear(); }

    /// Pushes a move to the list.
    #[inline]
    pub fn push(&mut self, m: Move) { self.inner.push(m); }

    /// Returns a mutable slice of the initialized moves up to `len`.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [Move] { self.inner.as_mut_slice() }

    /// Returns a slice of the initialized moves.
    #[inline]
    pub fn as_slice(&self) -> &[Move] { self.inner.as_slice() }

    /// Returns an iterator over the initialized moves.
    #[inline]
    pub fn iter(&self) -> slice::Iter<'_, Move> { self.inner.iter() }

    #[inline]
    pub fn get(&self, index: MoveIndex) -> Option<Move> { self.inner.get(index.v as usize).copied() }

    #[inline]
    pub fn is_empty(&self) -> bool { self.inner.is_empty() }
}

impl Default for MoveList {
    fn default() -> Self { Self::new() }
}

impl fmt::Display for MoveList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.debug_list().entries(self.as_slice()).finish() }
}

impl<'a> IntoIterator for &'a MoveList {
    type Item = Move;
    type IntoIter = iter::Cloned<slice::Iter<'a, Move>>;

    fn into_iter(self) -> Self::IntoIter { self.iter().cloned() }
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord, Clone, Copy, Default)]
pub struct MoveIndex {
    pub v: u8,
}

impl_op!(+=|a: &mut MoveIndex, b: u8| { a.v += b });
impl_op!(+|a: MoveIndex, b: u8| -> MoveIndex { Self { v: a.v + b } });

impl TryFrom<usize> for MoveIndex {
    type Error = ValueOutOfRangeError<usize>;
    fn try_from(value: usize) -> Result<Self, Self::Error> {
        if value < MoveList::CAPACITY {
            Ok(Self { v: value as u8 })
        }
        else {
            Err(ValueOutOfRangeError::new(value, 0..MoveList::CAPACITY))
        }
    }
}

impl From<u8> for MoveIndex {
    fn from(value: u8) -> Self { Self { v: value } }
}

// https://lichess.org/@/Tobs40/blog/why-a-reachable-position-can-have-at-most-218-playable-moves/a5xdxeqs

/// max number of legal moves in a reachable position.
pub const MAX_LEGAL_MOVES: usize = 218;

/// max number of p-legal moves in an unreachable position.
pub const MAX_UNREACHABLE_MOVES: usize = 271;

/// max number of p-legal moves in an unreachable, illegal position.
pub const MAX_ILLEGAL_MOVES: usize = 288;
