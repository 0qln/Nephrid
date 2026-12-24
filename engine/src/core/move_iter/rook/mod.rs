use crate::core::{
    bitboard::{Bitboard, BitboardIteratorExt},
    coordinates::{File, Rank, Square, compass_rose, files, ranks, squares},
    move_iter::rook,
    piece::{IPieceType, PieceType, piece_type},
};
use const_for::const_for;

use super::sliding_piece::{self, SlidingAttacks, SlidingPieceType, magics::MagicGen};

#[cfg(test)] mod tests;

pub struct Rook;

impl IPieceType for Rook {
    const ID: PieceType = piece_type::ROOK;
}

impl Rook {
    #[inline]
    const fn relevant_file(file: File) -> Bitboard {
        Bitboard::from(file)
            .and_not_c(Bitboard::from(ranks::_1))
            .and_not_c(Bitboard::from(ranks::_8))
    }

    #[inline]
    const fn relevant_rank(rank: Rank) -> Bitboard {
        Bitboard::from(rank)
            .and_not_c(Bitboard::from(files::A))
            .and_not_c(Bitboard::from(files::H))
    }
}

impl MagicGen for Rook {
    fn relevant_occupancy(sq: Square) -> Bitboard {
        relevant_occupancy(sq)
    }

    #[inline]
    fn relevant_occupancy_num_combinations() -> usize {
        // its the same for each corner, but the corners are generally max,
        // because the square itself is not excluded additionally.
        let max = Self::relevant_occupancy(squares::A1);
        (1 << max.pop_cnt()) as usize
    }
}

impl SlidingAttacks for Rook {
    #[inline]
    fn compute_attacks(sq: Square, occupancy: Bitboard) -> Bitboard { rook::compute_attacks(sq, occupancy) }

    #[allow(static_mut_refs)]
    #[inline]
    fn lookup_attacks(sq: Square, occupancy: Bitboard) -> Bitboard {
        // Safety: The caller has to assert, that the table is initialized.
        sliding_piece::magics::rook_magics().get(sq).get(occupancy)
    }
}

impl SlidingPieceType for Rook {}

/// Computes the attacks of the rook on the square `sq`.
#[inline]
pub const fn compute_attacks_0_occ(sq: Square) -> Bitboard {
    let file_bb = Bitboard::from(File::from(sq));
    let rank_bb = Bitboard::from(Rank::from(sq));
    Bitboard {
        v: (file_bb.v | rank_bb.v) ^ Bitboard::from(sq).v,
    }
}

/// The squares whose occupancy can change the attacks of a rook on `sq`.
pub const fn relevant_occupancy(sq: Square) -> Bitboard {
    let relevant = Rook::relevant_file(File::from(sq)).v | Rook::relevant_rank(Rank::from(sq)).v;
    Bitboard { v: !Bitboard::from(sq).v & relevant }
}

/// Lookup the attacks of the rook on the square `sq`.
#[inline]
pub const fn lookup_attacks_0_occ(sq: Square) -> Bitboard {
    const ATTACKS: [Bitboard; 64] = {
        let mut result = [Bitboard::empty(); 64];
        const_for!(sq in squares::A1_C..(squares::H8_C+1) => {
            let sq = unsafe { Square::from_v(sq) };
            result[sq.index()] = compute_attacks_0_occ(sq);
        });
        result
    };
    unsafe { *ATTACKS.get_unchecked(sq.index()) }
}

#[inline]
pub fn lookup_attacks_0_occ_multiple(rooks: Bitboard) -> Bitboard { rooks.map(lookup_attacks_0_occ).aggregate() }

/// Computes the attacks of the rook on the square `sq` with the given
/// `occupancy`.
pub const fn compute_attacks(sq: Square, occupancy: Bitboard) -> Bitboard {
    let file = File::from(sq);
    let rank = Rank::from(sq);
    let file_bb = Bitboard::from(file);
    let rank_bb = Bitboard::from(rank);
    let nort_bb = Bitboard::split_north(sq);
    let sout_bb = Bitboard::split_south(sq);
    let mut result = Bitboard::empty();

    // south
    let ray = file_bb & sout_bb;
    let occupands = occupancy & ray;
    let nearest = occupands.msb();
    let range = nearest.map_or(Bitboard::full(), Bitboard::split_north);
    let moves = range.shift_c::<{ compass_rose::SOUT.v() }>() & ray;
    result.v |= moves.v;

    // north
    let ray = file_bb & nort_bb;
    let occupands = occupancy & ray;
    let nearest = occupands.lsb();
    let range = nearest.map_or(Bitboard::full(), Bitboard::split_south);
    let moves = range.shift_c::<{ compass_rose::NORT.v() }>() & ray;
    result.v |= moves.v;

    // west
    let ray = rank_bb & sout_bb;
    let occupands = occupancy & ray;
    let nearest = occupands.msb();
    let range = nearest.map_or(Bitboard::full(), Bitboard::split_north);
    let moves = range.shift_c::<{ compass_rose::WEST.v() }>() & ray;
    result.v |= moves.v;

    // east
    let ray = rank_bb & nort_bb;
    let occupands = occupancy & ray;
    let nearest = occupands.lsb();
    let range = nearest.map_or(Bitboard::full(), Bitboard::split_south);
    let moves = range.shift_c::<{ compass_rose::EAST.v() }>() & ray;
    result.v |= moves.v;

    result
}
