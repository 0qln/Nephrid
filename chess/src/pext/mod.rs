//! PEXT-indexed sliding-piece attack tables.
//!
//! The index into a square's slice of the attack table is
//! `pext(occupancy, relevant_occupancy(sq))`, so no magic numbers are needed
//! and every slice is exactly `2^popcount(mask)` entries long.

use crate::{
    bitboard::{Bitboard, map_bits},
    coordinates::{Square, squares},
    magics::MagicGen,
};

#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(target_feature = "bmi2"), allow(dead_code))]
pub struct Pext<'a> {
    ptr: &'a [Bitboard],
    mask: Bitboard,
}

impl Pext<'_> {
    pub const fn new(ptr: &[Bitboard], mask: Bitboard) -> Pext<'_> { Pext { ptr, mask } }

    #[cfg(target_feature = "bmi2")]
    #[inline(always)]
    pub fn key(&self, occupancy: Bitboard) -> usize {
        // Safety: guarded by the `bmi2` target feature.
        unsafe { core::arch::x86_64::_pext_u64(occupancy.v, self.mask.v) as usize }
    }

    #[cfg(target_feature = "bmi2")]
    #[inline(always)]
    pub fn get(&self, occupancy: Bitboard) -> Bitboard {
        // Safety: pext over `mask` yields at most `2^popcount(mask) - 1`, which is the
        // slice length - 1.
        unsafe { *self.ptr.get_unchecked(self.key(occupancy)) }
    }
}

pub struct PextTable<'a>([Pext<'a>; 64]);

impl<'a> PextTable<'a> {
    pub const fn new(entries: [Pext<'a>; 64]) -> Self { Self(entries) }

    #[inline(always)]
    pub fn get<'b>(&'b self, sq: Square) -> &'b Pext<'a> {
        // Safety: A square is in range 0..64
        unsafe { self.0.get_unchecked(sq.v() as usize) }
    }
}

/// Rook (102400) + bishop (5248) entries.
pub const PEXT_ATTACK_TABLE_SIZE: usize = 102400 + 5248;

pub struct PextAttackTable([Bitboard; PEXT_ATTACK_TABLE_SIZE]);

impl PextAttackTable {
    #[allow(clippy::large_unopt_stack_frames, reason = "only called in static initializers (const eval)")]
    pub const fn new(table: [Bitboard; PEXT_ATTACK_TABLE_SIZE]) -> Self { Self(table) }

    pub const fn slice(&self, off: usize, len: usize) -> &[Bitboard] { self.0.split_at(off).1.split_at(len).0 }
}

/// Where one square's attacks live in the attack table.
#[derive(Debug, Clone, Copy)]
pub struct PextInfo {
    pub off: usize,
    pub len: usize,
    pub mask: Bitboard,
}

/// Appends the attacks of `T` for every square and occupancy subset to `table`.
///
/// Entry `x` of a square's slice holds the attacks for occupancy `pdep(x,
/// mask)`, which is what `map_bits` computes, so `pext(occ, mask)` indexes it.
pub fn gen_pext<T: MagicGen>(table: &mut Vec<Bitboard>) -> [PextInfo; 64] {
    let mut result = [PextInfo {
        off: 0,
        len: 0,
        mask: Bitboard::empty(),
    }; 64];
    for sq in squares::A1..=squares::H8 {
        let mask = T::relevant_occupancy(sq);
        let len = 1usize << mask.pop_cnt();
        let off = table.len();
        table.extend((0..len).map(|x| T::compute_attacks(sq, map_bits(x, mask))));
        result[sq.v() as usize] = PextInfo { off, len, mask };
    }
    result
}
