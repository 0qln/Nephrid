use std::{iter::once, mem};

use itertools::Itertools;
use rand::{RngCore, rngs::SmallRng};

use crate::core::{
    bitboard::Bitboard,
    coordinates::{Square, squares},
    move_iter::{bishop, map_bits, rook},
};

use super::SlidingAttacks;

mod numbers;
#[cfg(test)] mod test;

pub use numbers::{BISHOP_MAGIC_NUMBERS, ROOK_MAGIC_NUMBERS};

pub const trait MagicGen {
    fn relevant_occupancy(sq: Square) -> Bitboard;
    fn relevant_occupancy_num_combinations() -> usize;
}

#[derive(Debug, Clone, Copy)]
pub struct Magic<'a> {
    ptr: &'a [Bitboard],
    mask: Bitboard,
    magic: u64,
    shift: u8,
}

impl Magic<'_> {
    pub fn new(ptr: &[Bitboard], mask: Bitboard, magic: u64, shift: u8) -> Magic<'_> { Magic { ptr, mask, magic, shift } }

    #[inline(always)]
    pub fn key(&self, occupancy: Bitboard) -> usize {
        let relevant_occ = occupancy & self.mask;
        let key = relevant_occ.v.wrapping_mul(self.magic) >> self.shift;
        key as usize
    }

    #[inline(always)]
    pub fn get(&self, occupancy: Bitboard) -> Bitboard { unsafe { *self.ptr.get_unchecked(self.key(occupancy)) } }
}

#[derive(Debug, Default, Clone)]
pub struct MagicInfo {
    ptr_off: usize,
    ptr_size: usize,
    mask: Bitboard,
    magic: u64,
    shift: u8,
    init_cost: u32,
}

impl MagicInfo {
    pub fn init(self, table: &AttackTable) -> Magic<'_> {
        let ptr = &table.0[self.ptr_off..self.ptr_off + self.ptr_size];
        Magic::new(ptr, self.mask, self.magic, self.shift)
    }

    pub fn key(&self, occupancy: Bitboard) -> usize {
        let relevant_occ = occupancy & self.mask;
        let key = relevant_occ.v.wrapping_mul(self.magic) >> self.shift;
        key as usize
    }

    pub fn cost(&self) -> u32 { self.init_cost }

    pub fn magic(&self) -> u64 { self.magic }
}

pub struct MagicTable<'a>([Magic<'a>; 64]);

impl<'a> MagicTable<'a> {
    #[inline(always)]
    pub fn get<'b>(&'b self, sq: Square) -> &'b Magic<'a> {
        let index = sq.v() as usize;
        // Safety: A square is in range 0..64
        unsafe { self.0.get_unchecked(index) }
    }

    pub fn init<I: IntoIterator<Item = MagicInfo>>(&mut self, table: &'a AttackTable, magics: I) {
        for (sq, m) in magics.into_iter().enumerate() {
            self.0[sq] = m.init(table);
        }
    }
}

pub const ATTACK_TABLE_SIZE: usize = 0x1A480;

pub struct AttackTable([Bitboard; ATTACK_TABLE_SIZE]);

// The magic numbers are found by `find_magics` (see the `seeds` crate) and
// checked in (`numbers.rs`). The tables are computed by the compiler from them.
//
// Layout: the rook slices (square order), followed by the bishop slices.

const fn relevant(rook: bool, sq: Square) -> Bitboard {
    if rook { rook::relevant_occupancy(sq) } else { bishop::relevant_occupancy(sq) }
}

const fn attacks(rook: bool, sq: Square, occupancy: Bitboard) -> Bitboard {
    if rook { rook::compute_attacks(sq, occupancy) } else { bishop::compute_attacks(sq, occupancy) }
}

/// Size of the attack table slice of the square `sq`.
const fn slice_len(rook: bool, sq: usize) -> usize { 1 << relevant(rook, unsafe { Square::from_v(sq as u8) }).pop_cnt() }

const fn slices_len(rook: bool) -> usize {
    let (mut sq, mut total) = (0, 0);
    while sq < 64 {
        total += slice_len(rook, sq);
        sq += 1;
    }
    total
}

const ROOK_LEN: usize = slices_len(true);
const _: () = assert!(ROOK_LEN + slices_len(false) == ATTACK_TABLE_SIZE);

const fn fill_attack_table(table: &mut [Bitboard; ATTACK_TABLE_SIZE], rook: bool, magics: &[u64; 64], mut off: usize) {
    let mut sq = 0;
    while sq < 64 {
        let square = unsafe { Square::from_v(sq as u8) };
        let mask = relevant(rook, square);
        let shift = 64 - mask.pop_cnt();

        // Traverse all subsets of the mask (carry-rippler).
        let mut occ = 0u64;
        loop {
            let att = attacks(rook, square, Bitboard { v: occ });
            let slot = &mut table[off + (occ.wrapping_mul(magics[sq]) >> shift) as usize];
            // Constructive collisions are fine, destructive ones mean a bad magic.
            assert!(slot.v == 0 || slot.v == att.v, "bad magic number");
            *slot = att;

            occ = occ.wrapping_sub(mask.v) & mask.v;
            if occ == 0 {
                break;
            }
        }
        off += slice_len(rook, sq);
        sq += 1;
    }
}

const fn build_attack_table() -> AttackTable {
    let mut table = [Bitboard::empty(); ATTACK_TABLE_SIZE];
    fill_attack_table(&mut table, true, &ROOK_MAGIC_NUMBERS, 0);
    fill_attack_table(&mut table, false, &BISHOP_MAGIC_NUMBERS, ROOK_LEN);
    AttackTable(table)
}

const fn build_magic_table(table: &'static AttackTable, rook: bool, magics: &[u64; 64], mut off: usize) -> MagicTable<'static> {
    let mut result = [Magic { ptr: &[], mask: Bitboard::empty(), magic: 0, shift: 0 }; 64];
    let mut sq = 0;
    while sq < 64 {
        let mask = relevant(rook, unsafe { Square::from_v(sq as u8) });
        let len = slice_len(rook, sq);
        let ptr = table.0.split_at(off).1.split_at(len).0;
        result[sq] = Magic { ptr, mask, magic: magics[sq], shift: (64 - mask.pop_cnt()) as u8 };
        off += len;
        sq += 1;
    }
    MagicTable(result)
}

// Filling ~107k entries is legitimately slow for the const evaluator.
#[allow(long_running_const_eval)]
static ATTACK_TABLE: AttackTable = build_attack_table();
static ROOK_MAGICS: MagicTable<'static> = build_magic_table(&ATTACK_TABLE, true, &ROOK_MAGIC_NUMBERS, 0);
static BISHOP_MAGICS: MagicTable<'static> = build_magic_table(&ATTACK_TABLE, false, &BISHOP_MAGIC_NUMBERS, ROOK_LEN);

#[inline]
pub fn rook_magics() -> &'static MagicTable<'static> { &ROOK_MAGICS }

#[inline]
pub fn bishop_magics() -> &'static MagicTable<'static> { &BISHOP_MAGICS }

/// No-op: the magic tables are computed at compile time.
/// Kept for compatibility with existing callers.
pub fn init() {}

pub fn find_magics<T: MagicGen + SlidingAttacks>(table: &mut AttackTable, rng: &mut SmallRng, prev: Option<&MagicInfo>) -> [MagicInfo; 64] {
    let mut result: [MagicInfo; 64] = unsafe { mem::zeroed() };
    for sq in squares::A1..=squares::H8 {
        let idx = sq.v() as usize;
        result[idx] = find_magic::<T>(table, sq, rng, idx.checked_sub(1).map_or(prev, |x| Some(&result[x])));
    }
    result
}

fn find_magic<T: MagicGen + SlidingAttacks>(table: &mut AttackTable, sq: Square, rng: &mut SmallRng, prev: Option<&MagicInfo>) -> MagicInfo {
    let max_size = T::relevant_occupancy_num_combinations();
    let full_blockers = T::relevant_occupancy(sq);

    let blockers = (0..max_size)
        .map(|x| map_bits(x, full_blockers))
        .take_while(|&x| x != full_blockers)
        .chain(once(full_blockers))
        .collect_vec();

    let attacks = blockers.iter().map(|&x| T::compute_attacks(sq, x)).collect_vec();

    let mask = T::relevant_occupancy(sq);
    let shift = 64 - mask.pop_cnt() as u8;
    let idx = prev.map_or(0, |x: &MagicInfo| x.ptr_off + x.ptr_size);
    let mut m = MagicInfo {
        mask,
        magic: 0,
        shift,
        ptr_off: idx,
        ptr_size: attacks.len(),
        init_cost: 0,
    };

    let mut verify_magic = |magic: u64, ptr: &mut [Bitboard]| {
        m.magic = magic;
        m.init_cost += 1;

        // check each blocker composition
        for (&occ, &attack) in blockers.iter().zip(attacks.iter()) {
            let key = m.key(occ);

            // that won't work :/
            if key >= ptr.len() {
                return false;
            }

            // free spot?
            if ptr[key] == Bitboard::empty() {
                // use the spot.
                ptr[key] = attack;
                continue;
            }

            // contructive collision?
            if ptr[key] == attack {
                // thats fine, continue.
                continue;
            }

            // bad magic, verification fails.
            return false;
        }

        true
    };

    let ptr = &mut table.0[idx..idx + attacks.len()];
    while !verify_magic(rn(rng), ptr) {
        ptr.fill(Bitboard::empty());
    }

    m
}

fn rn(rng: &mut SmallRng) -> u64 { rng.next_u64() & rng.next_u64() & rng.next_u64() }
