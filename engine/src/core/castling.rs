use castling_sides::*;
use core::fmt;

use crate::{
    core::{
        color::{Color, colors::*},
        coordinates::{Square, castling as castling_utils, files, squares},
        piece::piece_type,
    },
    impl_variants,
    misc::ValueOutOfSetError,
    uci::tokens::Tokenizer,
};

use super::coordinates::File;

pub type TCastlingSide = u8;

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CastlingSide {
    v: TCastlingSide,
}

impl_variants! {
    TCastlingSide as CastlingSide in castling_sides {
        KING_SIDE = piece_type::KING.v(),
        QUEEN_SIDE = piece_type::QUEEN.v(),
    }
}

pub type CastlingSideParseError = ValueOutOfSetError<File>;

impl TryFrom<File> for CastlingSide {
    type Error = CastlingSideParseError;

    fn try_from(value: File) -> Result<Self, Self::Error> {
        use castling_sides::*;
        match value {
            files::G => Ok(KING_SIDE),
            files::C => Ok(QUEEN_SIDE),
            x => Err(Self::Error {
                value: x,
                expected: &[files::G, files::C],
            }),
        }
    }
}

#[derive(Copy, PartialEq, Eq, Debug)]
#[derive_const(Clone, Default)]
pub struct CastlingRights {
    v: u8,
}

pub type CastlingSideTokenizationError = ValueOutOfSetError<char>;

impl TryFrom<&mut Tokenizer<'_>> for CastlingRights {
    type Error = CastlingSideTokenizationError;

    fn try_from(value: &mut Tokenizer<'_>) -> Result<Self, Self::Error> {
        let mut result = CastlingRights::empty();
        for c in value.chars() {
            match c {
                'K' => result.set_true(KING_SIDE, WHITE),
                'Q' => result.set_true(QUEEN_SIDE, WHITE),
                'k' => result.set_true(KING_SIDE, BLACK),
                'q' => result.set_true(QUEEN_SIDE, BLACK),
                '-' => return Ok(result),
                x => {
                    return Err(Self::Error {
                        value: x,
                        expected: &['K', 'Q', 'k', 'q', '-'],
                    });
                }
            }
        }
        Ok(result)
    }
}

impl fmt::Display for CastlingRights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            return write!(f, "-");
        }
        write!(
            f,
            "{}{}{}{}",
            if self.is_true(KING_SIDE, WHITE) { "K" } else { "" },
            if self.is_true(QUEEN_SIDE, WHITE) { "Q" } else { "" },
            if self.is_true(KING_SIDE, BLACK) { "k" } else { "" },
            if self.is_true(QUEEN_SIDE, BLACK) { "q" } else { "" },
        )
    }
}

impl CastlingRights {
    /// # Safety
    /// The caller must ensure that `v` is a valid castling rights bitmask.
    #[inline]
    pub const unsafe fn from_v(v: u8) -> Self { Self { v } }

    #[inline]
    pub const fn set_false(&mut self, side: CastlingSide, color: Color) { self.v &= !(Self::pattern(side, color)); }

    #[inline]
    pub const fn set_true(&mut self, side: CastlingSide, color: Color) { self.v |= Self::pattern(side, color); }

    #[inline]
    pub const fn is_true(&self, side: CastlingSide, color: Color) -> bool { self.v & Self::pattern(side, color) != 0 }

    #[inline]
    pub const fn is_empty(&self) -> bool { self.v == 0 }

    #[inline]
    pub const fn v(&self) -> u8 { self.v }

    #[inline]
    pub const fn get_float(&self, side: CastlingSide, color: Color) -> f32 { if self.is_true(side, color) { 1.0 } else { 0.0 } }

    /// applies a castling mask
    #[inline]
    pub const fn apply_mask(&mut self, mask: Self) { self.v &= mask.v; }

    #[inline]
    pub const fn empty() -> Self { Self { v: 0 } }

    #[inline]
    pub const fn full() -> Self { Self { v: 0xF } }

    /// QUEEN: 5 = 0101
    /// KING:  6 = 0110
    ///
    /// WHITE: 0
    /// BLACK: 1
    ///
    /// 0 : index(QUEEN, WHITE) { 00 | 00 } => 0001
    /// 1 : index(QUEEN, BLACK) { 00 | 01 } => 0010
    /// 2 : index(KING,  WHITE) { 10 | 00 } => 0100
    /// 3 : index(KING,  BLACK) { 10 | 01 } => 1000
    #[inline]
    const fn index(side: CastlingSide, color: Color) -> u8 {
        // Note: King and queen side need to have specific
        // values for this indexing scheme to work.
        color.v() | (side.v & 0b0010)
    }

    #[inline]
    pub const fn pattern(side: CastlingSide, color: Color) -> u8 { 1 << Self::index(side, color) }

    pub const PAT_WHITE_QUEEN: u8 = Self::pattern(QUEEN_SIDE, WHITE);
    pub const PAT_BLACK_QUEEN: u8 = Self::pattern(QUEEN_SIDE, BLACK);
    pub const PAT_WHITE_KING: u8 = Self::pattern(KING_SIDE, WHITE);
    pub const PAT_BLACK_KING: u8 = Self::pattern(KING_SIDE, BLACK);
    pub const PAT_WHITE: u8 = Self::PAT_WHITE_KING | Self::PAT_WHITE_QUEEN;
    pub const PAT_BLACK: u8 = Self::PAT_BLACK_KING | Self::PAT_BLACK_QUEEN;

    /// Forfeit the rights lost by a piece of `color` leaving `from`: a king on
    /// E1/E8 loses both, a rook on A1/H1 (A8/H8) loses its side. Compares
    /// against the (at most three) home squares instead of a 64-entry table.
    #[inline]
    pub fn forfeit_on_leave(&mut self, from: Square, color: Color) {
        let rank = castling_utils::castling_rank(color);
        let queen = Self::pattern(QUEEN_SIDE, color);
        let king = Self::pattern(KING_SIDE, color);
        if from == Square::from((files::E, rank)) {
            self.v &= !(queen | king);
        } else if from == Square::from((files::A, rank)) {
            self.v &= !queen;
        } else if from == Square::from((files::H, rank)) {
            self.v &= !king;
        }
    }

    /// Forfeit the rights lost when a rook of `color` is captured on `to`.
    #[inline]
    pub fn forfeit_on_rook_captured(&mut self, to: Square, color: Color) {
        let rank = castling_utils::castling_rank(color);
        if to == Square::from((files::A, rank)) {
            self.v &= !Self::pattern(QUEEN_SIDE, color);
        } else if to == Square::from((files::H, rank)) {
            self.v &= !Self::pattern(KING_SIDE, color);
        }
    }

    #[inline]
    pub fn get_mask(sq: Square) -> Self {
        const MASKS: [CastlingRights; squares::N_VARIANTS] = {
            // Initialize all 64 squares to 0xFF (all bits 1, meaning "keep all rights")
            let mut masks = [CastlingRights::full(); squares::N_VARIANTS];

            // A1 (index 0): clears White Queen-side
            masks[squares::A1.index()].set_false(QUEEN_SIDE, WHITE);

            // H1 (index 7): clears White King-side
            masks[squares::H1.index()].set_false(KING_SIDE, WHITE);

            // E1 (index 4): clears both White King-side and Queen-side
            masks[squares::E1.index()].set_false(QUEEN_SIDE, WHITE);
            masks[squares::E1.index()].set_false(KING_SIDE, WHITE);

            // A8 (index 56): clears Black Queen-side
            masks[squares::A8.index()].set_false(QUEEN_SIDE, BLACK);

            // H8 (index 63): clears Black King-side
            masks[squares::H8.index()].set_false(KING_SIDE, BLACK);

            // E8 (index 60): clears both Black King-side and Queen-side
            masks[squares::E8.index()].set_false(QUEEN_SIDE, BLACK);
            masks[squares::E8.index()].set_false(KING_SIDE, BLACK);

            masks
        };

        // SAFETY: The index is guaranteed to be in bounds since `sq` is a valid square.
        unsafe { *MASKS.get_unchecked(sq.index()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::coordinates::Rank;

    #[test]
    fn pattern_consts_match_layout() {
        assert_eq!(CastlingRights::PAT_WHITE_QUEEN, 0b0001);
        assert_eq!(CastlingRights::PAT_BLACK_QUEEN, 0b0010);
        assert_eq!(CastlingRights::PAT_WHITE_KING, 0b0100);
        assert_eq!(CastlingRights::PAT_BLACK_KING, 0b1000);
        assert_eq!(CastlingRights::PAT_WHITE | CastlingRights::PAT_BLACK, CastlingRights::full().v());
    }

    /// The inline forfeit helpers must agree with the `get_mask` table.
    #[test]
    fn forfeit_helpers_match_masks() {
        for color in [WHITE, BLACK] {
            let home_rank = castling_utils::castling_rank(color);
            for sq in (0..64).map(|i| Square::try_from(i as u8).unwrap()) {
                for bits in 0..=0xFu8 {
                    let rights = unsafe { CastlingRights::from_v(bits) };
                    let masked = bits & CastlingRights::get_mask(sq).v();
                    let on_home_rank = Rank::from(sq) == home_rank;

                    let mut leave = rights;
                    leave.forfeit_on_leave(sq, color);
                    assert_eq!(leave.v(), if on_home_rank { masked } else { bits }, "leave {sq:?} {color:?} {bits:04b}");

                    // A king can't be captured, so the E file is not covered.
                    let mut captured = rights;
                    captured.forfeit_on_rook_captured(sq, color);
                    let expected = if on_home_rank && File::from(sq) != files::E { masked } else { bits };
                    assert_eq!(captured.v(), expected, "capture {sq:?} {color:?} {bits:04b}");
                }
            }
        }
    }
}
