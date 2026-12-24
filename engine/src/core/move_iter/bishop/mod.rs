use crate::core::{
    bitboard::{Bitboard, BitboardIteratorExt},
    coordinates::{DiagA1H8, DiagA8H1, Square, compass_rose, squares},
    piece::{IPieceType, PieceType, piece_type},
};
use const_for::const_for;

use super::sliding_piece::{self, SlidingAttacks, SlidingPieceType, magics::MagicGen};

#[cfg(test)] mod tests;

pub struct Bishop;

impl IPieceType for Bishop {
    const ID: PieceType = piece_type::BISHOP;
}

impl MagicGen for Bishop {
    fn relevant_occupancy(sq: Square) -> Bitboard { relevant_occupancy(sq) }

    fn relevant_occupancy_num_combinations() -> usize {
        // center is generally max
        let max = Self::relevant_occupancy(squares::E4);
        (1 << max.pop_cnt()) as usize
    }
}

impl SlidingAttacks for Bishop {
    fn compute_attacks(sq: Square, occupancy: Bitboard) -> Bitboard { crate::core::move_iter::bishop::compute_attacks(sq, occupancy) }

    #[allow(static_mut_refs)]
    fn lookup_attacks(sq: Square, occupancy: Bitboard) -> Bitboard {
        // Safety: The caller has to assert, that the table is initialized.
        sliding_piece::magics::bishop_magics().get(sq).get(occupancy)
    }
}

impl SlidingPieceType for Bishop {}

/// Computes the attacks of the bishop on the square `sq`.
pub const fn compute_attacks_0_occ(sq: Square) -> Bitboard {
    let a1h8 = Bitboard::from(DiagA1H8::from(sq));
    let a8h1 = Bitboard::from(DiagA8H1::from(sq));
    Bitboard {
        v: (a1h8.v | a8h1.v) ^ Bitboard::from(sq).v,
    }
}

/// The squares whose occupancy can change the attacks of a bishop on `sq`.
pub const fn relevant_occupancy(sq: Square) -> Bitboard { compute_attacks_0_occ(sq).and_not_c(Bitboard::edges()) }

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
pub fn lookup_attacks_0_occ_multiple(bishops: Bitboard) -> Bitboard { bishops.map(lookup_attacks_0_occ).aggregate() }

/// Computes the attacks of the bishop on the square `sq` with the given
/// `occupancy`.
pub const fn compute_attacks(sq: Square, occupancy: Bitboard) -> Bitboard {
    let a1h8 = Bitboard::from(DiagA1H8::from(sq));
    let a8h1 = Bitboard::from(DiagA8H1::from(sq));
    let nort = Bitboard::split_north(sq);
    let sout = Bitboard::split_south(sq);

    let mut result = Bitboard::empty();

    // south east
    let ray = a8h1 & sout;
    let occupands = occupancy & ray;
    let nearest = occupands.msb();
    let range = nearest.map_or(Bitboard::full(), Bitboard::split_north);
    let moves = range.shift_c::<{ compass_rose::SOEA.v() }>() & ray;
    result.v |= moves.v;

    // south west
    let ray = a1h8 & sout;
    let occupands = occupancy & ray;
    let nearest = occupands.msb();
    let range = nearest.map_or(Bitboard::full(), Bitboard::split_north);
    let moves = range.shift_c::<{ compass_rose::SOWE.v() }>() & ray;
    result.v |= moves.v;

    // north west
    let ray = a8h1 & nort;
    let occupands = occupancy & ray;
    let nearest = occupands.lsb();
    let range = nearest.map_or(Bitboard::full(), Bitboard::split_south);
    let moves = range.shift_c::<{ compass_rose::NOWE.v() }>() & ray;
    result.v |= moves.v;

    // north east
    let ray = a1h8 & nort;
    let occupands = occupancy & ray;
    let nearest = occupands.lsb();
    let range = nearest.map_or(Bitboard::full(), Bitboard::split_south);
    let moves = range.shift_c::<{ compass_rose::NOEA.v() }>() & ray;
    result.v |= moves.v;

    result
}
