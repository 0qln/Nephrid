use std::{iter::once, mem};

use itertools::Itertools;
use rand::{RngCore, rngs::SmallRng};

use crate::{
    bitboard::{Bitboard, map_bits},
    coordinates::{Square, squares},
};

pub const trait MagicGen {
    fn compute_attacks(sq: Square, occupancy: Bitboard) -> Bitboard;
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
    pub const fn new(ptr: &[Bitboard], mask: Bitboard, magic: u64, shift: u8) -> Magic<'_> { Magic { ptr, mask, magic, shift } }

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

    pub fn ptr_off(&self) -> usize { self.ptr_off }

    pub fn ptr_size(&self) -> usize { self.ptr_size }

    pub fn mask(&self) -> Bitboard { self.mask }

    pub fn magic(&self) -> u64 { self.magic }

    pub fn shift(&self) -> u8 { self.shift }
}

pub struct MagicTable<'a>([Magic<'a>; 64]);

impl<'a> MagicTable<'a> {
    pub const fn new(magics: [Magic<'a>; 64]) -> Self { Self(magics) }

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

impl AttackTable {
    #[allow(clippy::large_unopt_stack_frames, reason = "only called in static initializers (const eval)")]
    pub const fn new(table: [Bitboard; ATTACK_TABLE_SIZE]) -> Self { Self(table) }

    pub const fn slice(&self, off: usize, len: usize) -> &[Bitboard] { self.0.split_at(off).1.split_at(len).0 }

    pub fn as_slice(&self) -> &[Bitboard] { &self.0 }
}

pub fn find_magics<T: MagicGen>(table: &mut AttackTable, rng: &mut SmallRng, prev: Option<&MagicInfo>) -> [MagicInfo; 64] {
    let mut result: [MagicInfo; 64] = unsafe { mem::zeroed() };
    for sq in squares::A1..=squares::H8 {
        let idx = sq.v() as usize;
        result[idx] = find_magic::<T>(table, sq, rng, idx.checked_sub(1).map_or(prev, |x| Some(&result[x])));
    }
    result
}

fn find_magic<T: MagicGen>(table: &mut AttackTable, sq: Square, rng: &mut SmallRng, prev: Option<&MagicInfo>) -> MagicInfo {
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
