use crate::{
    impl_variants,
    misc::{ValueOutOfRangeError, ValueOutOfSetError, c_abs},
    tokens::Tokenizer,
};
use const_for::const_for;
use core::{cmp::max, fmt, panic};
use std::{
    any::type_name,
    error::Error,
    fmt::{Debug, Write},
    hint::unreachable_unchecked,
    iter::Step,
    marker::PhantomData,
    ops,
};

use super::color::Color;
use compass_rose::*;
use squares::*;
use thiserror::Error;

#[derive(PartialEq, Copy, Clone, Debug)]
pub struct CompassRose {
    v: TCompassRose,
}

pub type TCompassRose = i8;

impl_variants! {
    TCompassRose as CompassRose in compass_rose {
        NORT = 8,
        EAST = 1,
        SOUT = -8,
        WEST = -1,

        NONO = 2 * NORT.v,
        EAEA = 2 * EAST.v,
        SOSO = 2 * SOUT.v,
        WEWE = 2 * WEST.v,

        SOWE = SOUT.v + WEST.v,
        NOWE = NORT.v + WEST.v,
        SOEA = SOUT.v + EAST.v,
        NOEA = NORT.v + EAST.v,

        NONOWE = NONO.v + WEST.v,
        NONOEA = NONO.v + EAST.v,
        NOWEWE = NORT.v + WEWE.v,
        NOEAEA = NORT.v + EAEA.v,
        SOSOWE = SOSO.v + WEST.v,
        SOSOEA = SOSO.v + EAST.v,
        SOWEWE = SOUT.v + WEWE.v,
        SOEAEA = SOUT.v + EAEA.v,
    }
}

impl CompassRose {
    #[inline]
    pub const fn new(v: TCompassRose) -> Self { CompassRose { v } }

    #[inline]
    pub const fn scale(&self, factor: i8) -> Self { CompassRose { v: self.v * factor } }

    #[inline]
    pub const fn double(&self) -> Self { self.scale(2) }

    #[inline]
    pub const fn neg(&self) -> Self { CompassRose { v: -self.v } }
}

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Square {
    v: TSquare,
}

pub type TSquare = u8;

impl_variants! {
    TSquare as Square in squares {
        A1, B1, C1, D1, E1, F1, G1, H1,
        A2, B2, C2, D2, E2, F2, G2, H2,
        A3, B3, C3, D3, E3, F3, G3, H3,
        A4, B4, C4, D4, E4, F4, G4, H4,
        A5, B5, C5, D5, E5, F5, G5, H5,
        A6, B6, C6, D6, E6, F6, G6, H6,
        A7, B7, C7, D7, E7, F7, G7, H7,
        A8, B8, C8, D8, E8, F8, G8, H8,
    }
}

impl_op!(<< |a: usize, b: Square| -> usize { a << b.v } );
impl_op!(% |a: Square, b: u8| -> Square { Square { v: a.v % b } } );
impl_op!(-|a: Square, b: Square| -> Square { Square { v: a.v - b.v } });

impl Square {
    pub const MAX: Square = H8;
    pub const MIN: Square = A1;

    #[inline]
    pub const fn flip_h(self) -> Self { Self { v: self.v ^ 7 } }

    #[inline]
    pub const fn flip_v(self) -> Self { Self { v: self.v ^ 56 } }

    #[inline]
    pub const fn index(&self) -> usize { self.v as usize }

    pub const fn compute_distance(self, other: Square) -> u8 {
        let file1 = File::from(self);
        let file2 = File::from(other);
        let rank1 = Rank::from(self);
        let rank2 = Rank::from(other);
        let rank_distance = c_abs(rank1.v() as i8 - rank2.v() as i8);
        let file_distance = c_abs(file1.v() as i8 - file2.v() as i8);
        max(rank_distance, file_distance) as u8
    }

    #[inline]
    pub fn distance(self, other: Square) -> u8 {
        const DISTANCES: [[u8; squares::N_VARIANTS]; squares::N_VARIANTS] = {
            let mut result = [[0; squares::N_VARIANTS]; squares::N_VARIANTS];
            const_for!(sq1_v in squares::A1_C..(squares::H8_C+1) => {
                const_for!(sq2_v in squares::A1_C..(squares::H8_C+1) => {
                    let sq1 = unsafe { Square::from_v(sq1_v) };
                    let sq2 = unsafe { Square::from_v(sq2_v) };
                    result[sq1_v as usize][sq2_v as usize] = sq1.compute_distance(sq2);
                });
            });

            result
        };

        unsafe {
            // Safety: sq is in range
            *DISTANCES.get_unchecked(self.v() as usize).get_unchecked(other.v() as usize)
        }
    }
}

impl fmt::Display for Square {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "{}{}", File::from(*self), Rank::from(*self)) }
}

impl fmt::Debug for Square {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "{:?}{:?}", File::from(*self), Rank::from(*self)) }
}

pub type SquareParseError<T> = ValueOutOfRangeError<T>;

impl TryFrom<TSquare> for Square {
    type Error = ValueOutOfRangeError<TSquare>;

    #[inline]
    fn try_from(value: TSquare) -> Result<Self, Self::Error> {
        const MIN: TSquare = Square::MIN.v();
        const MAX: TSquare = Square::MAX.v();
        match value {
            MIN..=MAX => Ok(Square { v: value }),
            x => Err(Self::Error::new(x, MIN..=MAX)),
        }
    }
}

const impl From<(File, Rank)> for Square {
    #[inline]
    fn from(value: (File, Rank)) -> Self { Square { v: value.0.v + value.1.v * 8u8 } }
}

#[derive(Error, Debug)]
pub enum SquareTokenizationError {
    #[error("Failed to parse a square: {0}.")]
    InvalidFile(FileParseError<char>),
    #[error("Failed to parse a square: {0}.")]
    InvalidRank(RankParseError<char>),
    #[error("Failed to parse a square: Missing File.")]
    MissingFile,
    #[error("Failed to parse a square: Missing Rank.")]
    MissingRank,
}

impl TryFrom<&mut Tokenizer<'_>> for Square {
    type Error = SquareTokenizationError;

    #[inline]
    fn try_from(tokens: &mut Tokenizer<'_>) -> Result<Self, Self::Error> {
        let file = match tokens.next_char() {
            Some(c) => File::try_from(c).map_err(Self::Error::InvalidFile)?,
            None => return Err(Self::Error::MissingFile),
        };
        let rank = match tokens.next_char() {
            Some(c) => Rank::try_from(c).map_err(Self::Error::InvalidRank)?,
            None => return Err(Self::Error::MissingRank),
        };
        Ok(Square::from((file, rank)))
    }
}

impl Step for Square {
    fn steps_between(start: &Self, end: &Self) -> (usize, Option<usize>) { Step::steps_between(&start.v, &end.v) }

    fn forward_checked(start: Self, count: usize) -> Option<Self> { Self::try_from(Step::forward_checked(start.v, count)?).ok() }

    fn backward_checked(start: Self, count: usize) -> Option<Self> { Self::try_from(Step::backward_checked(start.v, count)?).ok() }

    fn forward_overflowing(start: Self, count: usize) -> (Self, bool) { Step::forward_checked(start, count).map_or((start, true), |x| (x, false)) }

    fn backward_overflowing(start: Self, count: usize) -> (Self, bool) { Step::backward_checked(start, count).map_or((start, true), |x| (x, false)) }
}

/// En passant target square is the square to which the capturing pawn is beeing
/// moved.
#[derive(Debug, Copy, Clone, PartialEq, Default)]
pub struct EpTargetSquare {
    v: Option<Square>,
}

impl EpTargetSquare {
    pub const fn v(&self) -> Option<Square> { self.v }

    pub const fn none() -> Self { Self { v: None } }
}

pub type EpTargetSquareParseError = ValueOutOfSetError<Rank>;

impl TryFrom<Square> for EpTargetSquare {
    type Error = EpTargetSquareParseError;

    #[inline]
    fn try_from(sq: Square) -> Result<Self, Self::Error> {
        use ranks::*;
        let rank = Rank::from(sq);
        match rank {
            _3 | _6 => Ok(Self { v: Some(sq) }),
            x => Err(Self::Error::new(x, &[_3, _6])),
        }
    }
}

#[derive(Debug, Error)]
pub enum EpTargetSquareTokenizationError {
    #[error("Expected either a '-' (None) or a square. Got nothing.")]
    MissingToken,
    #[error("Invalid square: {0}")]
    InvalidSquare(SquareTokenizationError),
}

impl TryFrom<&mut Tokenizer<'_>> for EpTargetSquare {
    type Error = EpTargetSquareTokenizationError;

    #[inline]
    fn try_from(tokens: &mut Tokenizer<'_>) -> Result<Self, Self::Error> {
        let first = match tokens.peek_next_char() {
            Some(x) => x,
            None => return Err(Self::Error::MissingToken),
        };

        Ok(Self {
            v: match first {
                '-' => {
                    tokens.next_char();
                    None
                }
                _file => {
                    let sq = Square::try_from(&mut *tokens);
                    Some(sq.map_err(Self::Error::InvalidSquare)?)
                }
            },
        })
    }
}

impl fmt::Display for EpTargetSquare {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.v() {
            Some(sq) => write!(f, "{sq}"),
            None => f.write_char('-'),
        }
    }
}

// the color is the color of the pawn being captured
impl From<(EpCaptureSquare, Color)> for EpTargetSquare {
    #[inline]
    fn from((sq, color): (EpCaptureSquare, Color)) -> Self {
        Self {
            v: sq.v.map(|sq| Square {
                v: (sq.v as i8 + (color.v() as i8 * 2 - 1) * 8) as u8,
            }),
        }
    }
}

/// En passant capture square is the square on which the pawn captured is beeing
/// removed.
#[derive(Debug, Copy, PartialEq, Eq)]
#[derive_const(Clone, Default)]
pub struct EpCaptureSquare {
    v: Option<Square>,
}

impl EpCaptureSquare {
    pub const fn v(&self) -> Option<Square> { self.v }

    pub const fn none() -> Self { Self { v: None } }

    /// # Safety
    /// the caller has to make sure that v is a valid ep capture square.
    pub const unsafe fn some(v: Square) -> Self { Self { v: Some(v) } }

    pub const fn is_some(&self) -> bool { self.v.is_some() }
}

pub type EpCaptureSquareParseError = ValueOutOfSetError<Rank>;

impl TryFrom<Square> for EpCaptureSquare {
    type Error = EpCaptureSquareParseError;

    #[inline]
    fn try_from(sq: Square) -> Result<Self, Self::Error> {
        use ranks::*;
        let rank = Rank::from(sq);
        match rank {
            _4 | _5 => Ok(Self { v: Some(sq) }),
            x => Err(Self::Error::new(x, &[_4, _5])),
        }
    }
}

impl From<EpTargetSquare> for EpCaptureSquare {
    #[inline]
    fn from(sq: EpTargetSquare) -> Self {
        Self {
            v: sq.v.map(|sq| {
                let rank = match Rank::from(sq) {
                    ranks::_3 => ranks::_4,
                    ranks::_6 => ranks::_5,
                    // SAFETY: Input is a valid EpTargetSquare.
                    _ => unsafe { unreachable_unchecked() },
                };
                let file = File::from(sq);
                Square::from((file, rank))
            }),
        }
    }
}

// the color is the color of the pawn being captured
impl From<(EpTargetSquare, Color)> for EpCaptureSquare {
    #[inline]
    fn from((sq, color): (EpTargetSquare, Color)) -> Self {
        Self {
            v: sq.v.map(|sq| Square {
                v: (sq.v as i8 - (color.v() as i8 * 2 - 1) * 8) as u8,
            }),
        }
    }
}

#[derive(PartialEq, PartialOrd, Copy, Clone)]
pub struct Rank {
    v: TRank,
}

pub type TRank = u8;

impl_op!(*|a: u8, b: Rank| -> Rank { Rank { v: a * b.v } });
impl_op!(*|a: Color, b: Rank| -> Rank { Rank { v: a.v() * b.v } });
impl_op!(+|a: Rank, b: u8| -> Rank { Rank { v: a.v() + b } });

impl_variants! {
    TRank as Rank in ranks {
        _1, _2, _3, _4, _5, _6, _7, _8
    }
}

impl Step for Rank {
    fn steps_between(start: &Self, end: &Self) -> (usize, Option<usize>) { Step::steps_between(&start.v, &end.v) }

    fn forward_checked(start: Self, count: usize) -> Option<Self> { Self::try_from(Step::forward_checked(start.v, count)?).ok() }

    fn backward_checked(start: Self, count: usize) -> Option<Self> { Self::try_from(Step::backward_checked(start.v, count)?).ok() }

    fn forward_overflowing(start: Self, count: usize) -> (Self, bool) { Step::forward_checked(start, count).map_or((start, true), |x| (x, false)) }

    fn backward_overflowing(start: Self, count: usize) -> (Self, bool) { Step::backward_checked(start, count).map_or((start, true), |x| (x, false)) }
}

impl Rank {
    pub const fn saturating_shift(&self, amount: i8) -> Self {
        let min = ranks::_1.v as i8;
        let max = ranks::_8.v as i8;
        let val = self.v as i8 + amount;
        Self { v: clamp(val, min, max) as u8 }
    }
}

// stdlib is non-const
const fn clamp(input: i8, min: i8, max: i8) -> i8 {
    if input < min {
        min
    }
    else if input > max {
        max
    }
    else {
        input
    }
}

impl Default for Rank {
    fn default() -> Self { ranks::_1 }
}

impl fmt::Display for Rank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "{}", self.v + 1) }
}

impl fmt::Debug for Rank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "{}", self.v + 1) }
}

const impl From<Square> for Rank {
    #[inline]
    fn from(sq: Square) -> Self { Rank { v: sq.v / 8 } }
}

impl From<Rank> for i8 {
    fn from(value: Rank) -> Self { value.v as i8 }
}

pub type RankParseError<T> = ValueOutOfRangeError<T>;

impl TryFrom<TRank> for Rank {
    type Error = RankParseError<TRank>;

    #[inline]
    fn try_from(value: TRank) -> Result<Self, Self::Error> {
        match value {
            0..=7 => Ok(Rank { v: value }),
            x => Err(Self::Error::new(x, 0..=7)),
        }
    }
}

impl TryFrom<char> for Rank {
    type Error = RankParseError<char>;

    #[inline]
    fn try_from(value: char) -> Result<Self, Self::Error> {
        match value {
            '1'..='8' => Ok(Rank { v: value as u8 - b'1' }),
            x => Err(Self::Error::new(x, '1'..='8')),
        }
    }
}

#[derive(PartialEq, PartialOrd, Clone, Copy)]
pub struct File {
    v: TFile,
}

impl Step for File {
    fn steps_between(start: &Self, end: &Self) -> (usize, Option<usize>) { Step::steps_between(&start.v, &end.v) }

    fn forward_checked(start: Self, count: usize) -> Option<Self> { Self::try_from(Step::forward_checked(start.v, count)?).ok() }

    fn backward_checked(start: Self, count: usize) -> Option<Self> { Self::try_from(Step::backward_checked(start.v, count)?).ok() }

    fn forward_overflowing(start: Self, count: usize) -> (Self, bool) { Step::forward_checked(start, count).map_or((start, true), |x| (x, false)) }

    fn backward_overflowing(start: Self, count: usize) -> (Self, bool) { Step::backward_checked(start, count).map_or((start, true), |x| (x, false)) }
}

pub type TFile = u8;

impl_variants! {
    TFile as File in files {
        A, B, C, D, E, F, G, H
    }
}

impl File {
    pub const fn edge<const DIR: TCompassRose>() -> File {
        match CompassRose::new(DIR) {
            WEST => files::A,
            EAST => files::H,
            _ => panic!("The only two edge files are in the west and in the east."),
        }
    }

    pub const fn saturating_shift(&self, amount: i8) -> Self {
        let min = files::A.v as i8;
        let max = files::H.v as i8;
        let val = self.v as i8 + amount;
        Self { v: clamp(val, min, max) as u8 }
    }
}

impl Default for File {
    fn default() -> Self { files::A }
}

impl fmt::Display for File {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "{}", Into::<char>::into(*self)) }
}

impl fmt::Debug for File {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "{}", Into::<char>::into(*self)) }
}

const impl From<Square> for File {
    #[inline]
    fn from(sq: Square) -> Self { File { v: sq.v % 8 } }
}

pub type FileParseError<T> = ValueOutOfRangeError<T>;

impl TryFrom<TFile> for File {
    type Error = FileParseError<TFile>;

    #[inline]
    fn try_from(value: TFile) -> Result<Self, Self::Error> {
        match value {
            0..=7 => Ok(File { v: value }),
            x => Err(Self::Error::new(x, 0..=7)),
        }
    }
}

#[derive(Error, Debug)]
#[error("Cannot parse a {} from a {}: {err}", type_name::<TTo>(), type_name::<TFrom>())]
pub struct ParseError<TFrom, TTo, E: Error> {
    _from: PhantomData<TFrom>,
    _to: PhantomData<TTo>,
    err: E,
}

impl<TFrom, TTo, E: Error> ParseError<TFrom, TTo, E> {
    pub fn new(err: E) -> Self {
        Self {
            err,
            _from: PhantomData,
            _to: PhantomData,
        }
    }
}

impl TryFrom<char> for File {
    type Error = FileParseError<char>;

    #[inline]
    fn try_from(value: char) -> Result<Self, Self::Error> {
        match value {
            'a'..='h' => Ok(File { v: value as u8 - b'a' }),
            x => Err(Self::Error::new(x, 'a'..='h')),
        }
    }
}

impl From<File> for char {
    fn from(val: File) -> Self { (val.v + b'a') as char }
}

#[derive(PartialEq, Debug, Copy, Clone)]
pub struct DiagA1H8 {
    v: u8,
}

impl DiagA1H8 {
    pub const fn v(&self) -> u8 { self.v }
}

const impl From<Square> for DiagA1H8 {
    #[inline]
    fn from(sq: Square) -> Self {
        DiagA1H8 {
            v: 7 - Rank::from(sq).v + File::from(sq).v,
        }
    }
}

#[derive(PartialEq, Debug)]
pub struct DiagA8H1 {
    v: u8,
}

impl DiagA8H1 {
    pub const fn v(&self) -> u8 { self.v }
}

const impl From<Square> for DiagA8H1 {
    #[inline]
    fn from(sq: Square) -> Self {
        DiagA8H1 {
            v: Rank::from(sq).v + File::from(sq).v,
        }
    }
}

pub mod pawn_utils {
    use crate::{bitboard::Bitboard, color::colors};

    use super::*;

    #[inline]
    pub const fn promo_rank(c: Color) -> Rank {
        match c {
            colors::WHITE => ranks::_7,
            colors::BLACK => ranks::_2,
            _ => unreachable!(),
        }
    }

    #[inline]
    pub const fn start_rank(c: Color) -> Rank {
        match c {
            colors::WHITE => ranks::_2,
            colors::BLACK => ranks::_7,
            _ => unreachable!(),
        }
    }

    /// Double pawn push rank
    #[inline]
    pub const fn dpp_rank(c: Color) -> Rank {
        match c {
            colors::WHITE => ranks::_2,
            colors::BLACK => ranks::_6,
            _ => unreachable!(),
        }
    }

    #[inline]
    pub const fn single_step(c: Color) -> CompassRose {
        match c {
            colors::WHITE => compass_rose::NORT,
            colors::BLACK => compass_rose::SOUT,
            _ => unreachable!(),
        }
    }

    #[inline]
    pub const fn back_step(c: Color) -> CompassRose {
        match c {
            colors::WHITE => compass_rose::SOUT,
            colors::BLACK => compass_rose::NORT,
            _ => unreachable!(),
        }
    }

    #[inline]
    pub const fn double_step(c: Color) -> CompassRose { single_step(c).double() }

    #[inline]
    pub const fn forward(bb: Bitboard, dir: CompassRose) -> Bitboard { bb.shift(dir) }

    #[inline]
    pub const fn backward(bb: Bitboard, dir: CompassRose) -> Bitboard { bb.shift(dir.neg()) }

    #[inline]
    pub const fn capture(c: Color, dir: CompassRose) -> CompassRose { CompassRose::new(dir.v() + single_step(c).v()) }
}

pub mod castling {
    use super::*;
    use crate::color::colors;

    #[inline]
    pub const fn castling_rank(c: Color) -> Rank {
        match c {
            colors::WHITE => ranks::_1,
            colors::BLACK => ranks::_8,
            _ => unsafe { unreachable_unchecked() },
        }
    }
}
