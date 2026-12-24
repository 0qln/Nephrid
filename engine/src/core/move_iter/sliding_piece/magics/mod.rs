use crate::core::{
    bitboard::Bitboard,
    coordinates::Square,
    move_iter::{bishop, map_bits, rook},
};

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
    #[inline(always)]
    pub fn key(&self, occupancy: Bitboard) -> usize {
        let relevant_occ = occupancy & self.mask;
        let key = relevant_occ.v.wrapping_mul(self.magic) >> self.shift;
        key as usize
    }

    #[inline(always)]
    pub fn get(&self, occupancy: Bitboard) -> Bitboard { unsafe { *self.ptr.get_unchecked(self.key(occupancy)) } }
}

pub struct MagicTable<'a>([Magic<'a>; 64]);

impl<'a> MagicTable<'a> {
    #[inline(always)]
    pub fn get<'b>(&'b self, sq: Square) -> &'b Magic<'a> {
        let index = sq.v() as usize;
        // Safety: A square is in range 0..64
        unsafe { self.0.get_unchecked(index) }
    }
}

pub const ATTACK_TABLE_SIZE: usize = 0x1A480;

pub struct AttackTable([Bitboard; ATTACK_TABLE_SIZE]);

// The magic numbers are found offline by `seeds` (see `numbers.rs`). The
// tables themselves are computed by the compiler from those numbers.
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
        let len = slice_len(rook, sq);
        let mut x = 0;
        while x < len {
            let occ = map_bits(x, mask);
            let att = attacks(rook, square, occ);
            let slot = &mut table[off + (occ.v.wrapping_mul(magics[sq]) >> shift) as usize];
            // Constructive collisions are fine, destructive ones mean a bad magic.
            assert!(slot.v == 0 || slot.v == att.v, "bad magic number");
            *slot = att;
            x += 1;
        }
        off += len;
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
