use crate::{
    coordinates::{CompassRose, File, Rank, Square, compass_rose::*, files, ranks, squares},
    bishop, rook,
};
use std::{
    fmt::Debug,
    marker::Destruct,
    ops::{self, ControlFlow, FromResidual, Try},
};

use const_for::const_for;

use super::coordinates::{DiagA1H8, DiagA8H1, TCompassRose, squares::*};

#[cfg(test)] pub mod tests;

#[derive(Copy, Clone, Default)]
#[derive_const(PartialEq, Eq)]
pub struct Bitboard {
    pub v: u64,
}

pub type Floats = [[f32; files::N_VARIANTS]; ranks::N_VARIANTS];

const impl Try for Bitboard {
    type Output = Self;
    type Residual = Self;

    #[inline(always)]
    fn from_output(output: Self::Output) -> Self { output }

    #[inline(always)]
    fn branch(self) -> ControlFlow<Self::Residual, Self::Output> {
        if self.is_empty() {
            ControlFlow::Break(self)
        }
        else {
            ControlFlow::Continue(self)
        }
    }
}

const impl FromResidual for Bitboard {
    fn from_residual(residual: <Self as Try>::Residual) -> Self { residual }
}

const impl ops::Residual<Bitboard> for Bitboard {
    type TryType = Self;
}

impl Debug for Bitboard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut result = f.debug_struct("Bitboard");
        for rank in (0..8).rev() {
            result.field_with(
                ['\n', '\t', char::from_digit(rank + 1, 10).unwrap()]
                    .into_iter()
                    .collect::<String>()
                    .as_str(),
                |f| {
                    for file in 0..8 {
                        let file = File::try_from(file as u8).unwrap();
                        let rank = Rank::try_from(rank as u8).unwrap();
                        let sq = Square::from((file, rank));
                        let bit = if self.is_bit_set(sq) { "x " } else { ". " };
                        f.write_str(bit)?;
                    }
                    Ok(())
                },
            );
        }
        result.field_with("\n\t ", |f| f.write_str("a b c d e f g h \n"));
        result.finish()
    }
}

impl_op!(+ |l: Bitboard, r: Bitboard| -> Bitboard { Bitboard { v: l.v + r.v } });
impl_op!(-|l: Bitboard, r: Bitboard| -> Bitboard { Bitboard { v: l.v - r.v } });
impl_op!(-|l: Bitboard, r: u64| -> Bitboard { Bitboard { v: l.v - r } });
impl_op!(^ |l: Bitboard, r: Bitboard| -> Bitboard { Bitboard { v: l.v ^ r.v } } );
const impl ops::BitOr<Bitboard> for Bitboard {
    type Output = Bitboard;
    fn bitor(self, r: Bitboard) -> Self::Output {
        let l = self;
        Bitboard { v: l.v | r.v }
    }
}
impl_op!(| |l: Bitboard, r: usize| -> Bitboard { Bitboard { v: l.v | r as u64 } } );
const impl ops::BitAnd<Bitboard> for Bitboard {
    type Output = Bitboard;
    fn bitand(self, r: Bitboard) -> Self::Output {
        let l = self;
        Bitboard { v: l.v & r.v }
    }
}
impl_op!(^= |l: &mut Bitboard, r: Bitboard| { l.v ^= r.v } );
impl_op!(|= |l: &mut Bitboard, r: Bitboard| { l.v |= r.v } );
impl_op!(&= |l: &mut Bitboard, r: Bitboard| { l.v &= r.v } );

const impl ops::Not for Bitboard {
    type Output = Bitboard;
    fn not(self) -> Self::Output { Bitboard { v: !self.v } }
}

const impl Iterator for Bitboard {
    type Item = Square;

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> { self.pop_lsb() }
}

impl Bitboard {
    #[inline]
    pub const fn empty() -> Self { Self { v: 0 } }

    #[inline]
    pub const fn full() -> Self { Self { v: !0 } }

    /// Most significant bit or None if the bitboard is empty
    #[inline]
    pub const fn msb(&self) -> Option<Square> {
        let result = self.v.leading_zeros() as u8;
        match result {
            64 => None,
            // Safety: the result is now in the range of a
            // valid square (0..64)
            x => unsafe { Some(Square::from_v(63 - x)) },
        }
    }

    /// Least significant bit or None if the bitboard is empty
    #[inline]
    pub const fn lsb(&self) -> Option<Square> {
        let result = self.v.trailing_zeros() as u8;
        match result {
            64 => None,
            // Safety: the result is now in the range of a
            // valid square (0..64)
            x => unsafe { Some(Square::from_v(x)) },
        }
    }

    /// Pop least significant bit and return it.
    #[inline]
    pub const fn pop_lsb(&mut self) -> Option<Square> {
        let lsb = self.lsb();
        self.v &= self.v.wrapping_sub(1);
        lsb
    }

    #[inline]
    pub const fn split_north(sq: Square) -> Self { Self { v: !0u64 << (sq.v() as u32) << 1 } }

    #[inline]
    pub const fn split_south(sq: Square) -> Self {
        Self {
            v: !0u64 >> (63 - sq.v() as u32) >> 1,
        }
    }

    #[inline]
    #[allow(clippy::identity_op)]
    pub const fn fill<const DIR: TCompassRose>(&self) -> Self
    where
        // what the fuck is even going on <]:,)
        [(); { DIR * 1 } as usize]:,
        [(); { DIR * 2 } as usize]:,
        [(); { DIR * 3 } as usize]:,
        [(); { DIR * 4 } as usize]:,
        [(); { DIR * 5 } as usize]:,
        [(); { DIR * 6 } as usize]:,
        [(); { DIR * 7 } as usize]:,
    {
        *self
            | self.shift_c::<{ DIR * 1 }>()
            | self.shift_c::<{ DIR * 2 }>()
            | self.shift_c::<{ DIR * 3 }>()
            | self.shift_c::<{ DIR * 4 }>()
            | self.shift_c::<{ DIR * 5 }>()
            | self.shift_c::<{ DIR * 6 }>()
            | self.shift_c::<{ DIR * 7 }>()
    }

    #[inline]
    #[allow(clippy::identity_op)]
    pub const fn span<const DIR: TCompassRose>(&self) -> Self
    where
        [(); { DIR * 1 } as usize]:,
        [(); { DIR * 2 } as usize]:,
        [(); { DIR * 3 } as usize]:,
        [(); { DIR * 4 } as usize]:,
        [(); { DIR * 5 } as usize]:,
        [(); { DIR * 6 } as usize]:,
        [(); { DIR * 7 } as usize]:,
    {
        self.shift_c::<{ DIR * 1 }>()
            | self.shift_c::<{ DIR * 2 }>()
            | self.shift_c::<{ DIR * 3 }>()
            | self.shift_c::<{ DIR * 4 }>()
            | self.shift_c::<{ DIR * 5 }>()
            | self.shift_c::<{ DIR * 6 }>()
            | self.shift_c::<{ DIR * 7 }>()
    }

    #[inline]
    pub const fn get_bit(&self, sq: Square) -> u64 { (self.v & Self::from(sq).v) >> sq.v() as u32 }

    #[inline]
    pub const fn is_bit_set(&self, sq: Square) -> bool { self.v & Self::from(sq).v != 0 }

    #[inline]
    pub const fn shift(&self, dir: CompassRose) -> Self {
        match dir.v() >= 0 {
            true => Self { v: self.v << dir.v() },
            false => Self { v: self.v >> -dir.v() },
        }
    }

    #[inline]
    pub const fn shift_c<const DIR: TCompassRose>(&self) -> Self {
        match DIR >= 0 {
            true => Self { v: self.v << DIR },
            false => Self { v: self.v >> -DIR },
        }
    }

    #[inline(always)]
    pub const fn contains(&self, other: Self) -> bool { (*self & other) == other }

    #[inline]
    pub const fn is_empty(&self) -> bool { self.v == 0 }

    #[inline]
    pub const fn and_c(&self, other: Self) -> Self { Self { v: self.v & other.v } }

    pub const fn and_not_c(&self, other: Self) -> Self { Self { v: self.v & !other.v } }

    #[inline]
    const fn rays() -> [[Bitboard; 64]; 64] {
        static RAYS: [[Bitboard; 64]; 64] = {
            let mut rays = [[Bitboard::empty(); 64]; 64];
            const_for!(sq1 in A1_C..(H8_C+1) => {
                const_for!(sq2 in A1_C..(H8_C+1) => {
                    // Safety: we are only iterating over valid squares.
                    let sq1 = unsafe { Square::from_v(sq1) };
                    let sq2 = unsafe { Square::from_v(sq2) };

                    if let Some((sq1_bb, sq2_bb)) = {
                        if  Rank::from(sq1).v() == Rank::from(sq2).v() ||
                            File::from(sq1).v() == File::from(sq2).v() {
                            Some((
                                rook::compute_attacks_0_occ(sq1),
                                rook::compute_attacks_0_occ(sq2)
                            ))
                        }
                        else if
                            DiagA1H8::from(sq1).v() == DiagA1H8::from(sq2).v() ||
                            DiagA8H1::from(sq1).v() == DiagA8H1::from(sq2).v() {
                            Some((
                                bishop::compute_attacks_0_occ(sq1),
                                bishop::compute_attacks_0_occ(sq2)
                            ))
                        }
                        else {
                            None
                        }
                    } {
                        rays[sq1.v() as usize][sq2.v() as usize] = Bitboard {
                            v: (
                                Bitboard::from(sq1).v |
                                Bitboard::from(sq2).v |
                                (sq1_bb.v & sq2_bb.v)
                            )
                        };
                    }
                });
            });
            rays
        };
        RAYS
    }

    #[inline]
    pub const fn ray(sq1: Square, sq2: Square) -> Self {
        // Safety: sq1 and sq2 are in range 0..64
        unsafe { *Self::rays().get_unchecked(sq1.v() as usize).get_unchecked(sq2.v() as usize) }
    }

    #[inline]
    pub const fn ray_c(sq1: Square, sq2: Square) -> Self { Self::rays()[sq1.v() as usize][sq2.v() as usize] }

    #[inline]
    pub const fn between(sq1: Square, sq2: Square) -> Self {
        static BETWEEN: [[Bitboard; 64]; 64] = {
            let mut between = [[Bitboard::empty(); 64]; 64];
            const_for!(sq1 in A1_C..(H8_C+1) => {
                const_for!(sq2 in A1_C..(H8_C+1) => {
                    // Safety: we are only iterating over valid squares.
                    let sq1 = unsafe { Square::from_v(sq1) };
                    let sq2 = unsafe { Square::from_v(sq2) };
                    let ray = Bitboard::ray_c(sq1, sq2);
                    let (hi, lo) = if sq1.v() > sq2.v() {
                        (sq1, sq2)
                    } else {
                        (sq2, sq1)
                    };
                    let bb = Bitboard {
                        v: Bitboard::split_north(lo).v & Bitboard::split_south(hi).v & ray.v,
                    };
                    between[sq1.v() as usize][sq2.v() as usize] = bb;
                });
            });
            between
        };
        // Safety: sq1 and sq2 are in range 0..64
        unsafe { *BETWEEN.get_unchecked(sq1.v() as usize).get_unchecked(sq2.v() as usize) }
    }

    #[inline]
    pub const fn pop_cnt(&self) -> u32 { self.v.count_ones() }

    #[inline]
    pub const fn pop_cnt_eq_1(&self) -> bool { !self.is_empty() && !self.pop_cnt_gt_1() }

    #[inline]
    pub const fn pop_cnt_gt_1(&self) -> bool {
        let this = *self;
        let result = !(this & Self { v: (this.v.overflowing_sub(1).0) }).is_empty();
        debug_assert!(result == (self.pop_cnt() > 1));
        result
    }

    pub const fn edges() -> Self { Self { v: !0x007E7E7E7E7E7E00_u64 } }

    pub fn into_floats(self, upside_down: bool) -> Floats {
        let mut data: Floats = Default::default();
        for sq in squares::A1_C..squares::H8_C {
            let sq = unsafe { Square::from_v(sq) };
            let bit = self.get_bit(if upside_down { sq.flip_v() } else { sq });
            let rank = Rank::from(sq).v() as usize;
            let file = File::from(sq).v() as usize;
            data[file][rank] = bit as f32;
        }
        data
    }
}

const impl From<Square> for Bitboard {
    #[inline]
    fn from(sq: Square) -> Self { Self { v: 1u64 << sq.v() } }
}

const impl From<Option<Square>> for Bitboard {
    #[inline]
    fn from(sq: Option<Square>) -> Self {
        match sq {
            Some(sq) => Self::from(sq),
            None => Self::empty(),
        }
    }
}

const impl From<File> for Bitboard {
    #[inline]
    fn from(file: File) -> Self {
        Self {
            v: 0x0101010101010101u64 << file.v(),
        }
    }
}

const impl From<Rank> for Bitboard {
    #[inline]
    fn from(rank: Rank) -> Self { Self { v: 0xFFu64 << (rank.v() * 8) } }
}

const impl From<CompassRose> for Bitboard {
    #[inline]
    fn from(dir: CompassRose) -> Self {
        match dir {
            NORT => Self::full().and_not_c(Self::from(ranks::_1)),
            EAST => Self::full().and_not_c(Self::from(files::A)),
            SOUT => Self::full().and_not_c(Self::from(ranks::_8)),
            WEST => Self::full().and_not_c(Self::from(files::H)),

            NONO => Self::from(NORT).and_not_c(Self::from(ranks::_2)),
            EAEA => Self::from(EAST).and_not_c(Self::from(files::B)),
            SOSO => Self::from(SOUT).and_not_c(Self::from(ranks::_7)),
            WEWE => Self::from(WEST).and_not_c(Self::from(files::G)),

            SOWE => Self::from(SOUT).and_c(Self::from(WEST)),
            NOWE => Self::from(NORT).and_c(Self::from(WEST)),
            SOEA => Self::from(SOUT).and_c(Self::from(EAST)),
            NOEA => Self::from(NORT).and_c(Self::from(EAST)),

            NONOWE => Self::from(NONO).and_c(Self::from(WEST)),
            NONOEA => Self::from(NONO).and_c(Self::from(EAST)),
            NOWEWE => Self::from(NORT).and_c(Self::from(WEWE)),
            NOEAEA => Self::from(NORT).and_c(Self::from(EAEA)),
            SOSOWE => Self::from(SOSO).and_c(Self::from(WEST)),
            SOSOEA => Self::from(SOSO).and_c(Self::from(EAST)),
            SOWEWE => Self::from(SOUT).and_c(Self::from(WEWE)),
            SOEAEA => Self::from(SOUT).and_c(Self::from(EAEA)),

            _ => panic!("Invalid compass rose"),
        }
    }
}

const impl From<DiagA1H8> for Bitboard {
    #[inline]
    fn from(diag: DiagA1H8) -> Self {
        const A1H8: [u64; 15] = [
            0x0100000000000000u64,
            0x0201000000000000u64,
            0x0402010000000000u64,
            0x0804020100000000u64,
            0x1008040201000000u64,
            0x2010080402010000u64,
            0x4020100804020100u64,
            0x8040201008040201u64,
            0x0080402010080402u64,
            0x0000804020100804u64,
            0x0000008040201008u64,
            0x0000000080402010u64,
            0x0000000000804020u64,
            0x0000000000008040u64,
            0x0000000000000080u64,
        ];
        Self { v: A1H8[diag.v() as usize] }
    }
}

const impl From<DiagA8H1> for Bitboard {
    #[inline]
    fn from(diag: DiagA8H1) -> Self {
        const A8H1: [u64; 15] = [
            0x0000000000000001u64,
            0x0000000000000102u64,
            0x0000000000010204u64,
            0x0000000001020408u64,
            0x0000000102040810u64,
            0x0000010204081020u64,
            0x0001020408102040u64,
            0x0102040810204080u64,
            0x0204081020408000u64,
            0x0408102040800000u64,
            0x0810204080000000u64,
            0x1020408000000000u64,
            0x2040800000000000u64,
            0x4080000000000000u64,
            0x8000000000000000u64,
        ];
        Self { v: A8H1[diag.v() as usize] }
    }
}

pub const trait BitboardIteratorExt: [const] Iterator<Item = Bitboard> + Sized + [const] Destruct {
    #[inline(always)]
    fn aggregate(self) -> Bitboard {
        #[inline(always)]
        const fn or(l: Bitboard, r: Bitboard) -> Bitboard { Bitboard { v: l.v | r.v } }
        self.fold(Bitboard::empty(), or)
    }
}

const impl<I: [const] Iterator<Item = Bitboard> + [const] Destruct> BitboardIteratorExt for I {}

/// Maps the specified bits into allowed bits (defined by mask).
/// If the mask does not specify atleast the number of bits in
/// needed for a complete mapping, the remaining bits are cut off.
pub fn map_bits(mut bits: usize, mask: Bitboard) -> Bitboard {
    mask.fold(Bitboard::empty(), |acc, pos| {
        let val = bits & 1;
        bits >>= 1;
        acc | (val << pos)
    })
}
