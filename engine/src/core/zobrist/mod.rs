use std::{fmt, mem, ops, sync::Once};

use rand::{RngCore, SeedableRng, rngs::SmallRng};

use crate::core::color::colors;

use super::{
    bitboard::Bitboard,
    castling::CastlingRights,
    coordinates::{EpCaptureSquare, File, Square},
    piece::{Piece, piece_type},
    position::Position,
    turn::Turn,
};

#[cfg(test)] pub mod test;

/// Note: the default hash is equivalent to the hash of the default (empty)
/// position.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[derive_const(Default)]
pub struct Hash {
    v: u64,
}

impl fmt::Display for Hash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "{:X?}", self.v) }
}

#[inline]
#[allow(static_mut_refs)]
fn hasher() -> &'static Hasher {
    debug_assert!(INIT.is_completed(), "Hasher not initialized!");
    unsafe { &HASHER }
}

impl Hash {
    pub const fn v(self) -> u64 { self.v }

    pub const fn index(&self, max_entries: usize) -> usize {
        debug_assert!(max_entries != 0, "Hash::index requires max_entries != 0");
        (self.v as usize) % max_entries
    }

    pub fn from_v(v: u64) -> Self { Self { v } }

    #[inline]
    pub fn set_turn(&mut self, turn: Turn) -> Self {
        (turn == colors::BLACK).then(|| self.toggle_turn());
        *self
    }

    #[inline]
    pub fn toggle_turn(&mut self) -> Self {
        self.v ^= hasher().stm;
        *self
    }

    #[inline]
    pub fn toggle_castling(&mut self, castling: CastlingRights) -> Self {
        self.v ^= hasher().castling[castling.v() as usize];
        *self
    }

    #[inline]
    pub fn toggle_ep_square(&mut self, ep_sq: EpCaptureSquare) -> Self {
        if let Some(sq) = ep_sq.v() {
            self.v ^= hasher().en_passant[File::from(sq).v() as usize];
        }
        *self
    }

    #[inline]
    pub fn toggle_piece_sq(&mut self, sq: Square, piece: Piece) -> Self {
        let sq = sq.v() as usize;
        let piece = piece.v() as usize;
        let x = hasher().piece_sq[sq][piece];
        self.v ^= x;
        *self
    }

    #[inline]
    pub fn move_piece_sq(&mut self, from: Square, to: Square, piece: Piece) -> Self {
        self.toggle_piece_sq(from, piece);
        self.toggle_piece_sq(to, piece);
        *self
    }
}

impl_op!(^ |l: Hash, r: u64| -> Hash { Hash { v: l.v ^ r } });

impl From<&Position> for Hash {
    fn from(pos: &Position) -> Self {
        Bitboard::full()
            .filter(|&sq| pos.get_piece(sq).piece_type() != piece_type::NONE)
            .fold(Hash::default(), |mut acc, sq| acc.toggle_piece_sq(sq, pos.get_piece(sq)))
            .toggle_ep_square(pos.get_ep_capture_square())
            .toggle_castling(pos.get_castling())
            .set_turn(pos.get_turn())
    }
}

static mut HASHER: Hasher = unsafe { mem::zeroed() };

static INIT: Once = Once::new();

/// The seed the engine's zobrist keys are generated from.
pub const SEED: u64 = 9140452822872800724;

#[allow(static_mut_refs)]
pub fn init() { INIT.call_once(|| unsafe { HASHER = Hasher::new(SEED) }); }

#[allow(static_mut_refs)]
pub fn force_init(seed: u64) { unsafe { HASHER = Hasher::new(seed) }; }

pub struct Hasher {
    piece_sq: [[u64; 14]; 64],
    en_passant: [u64; 8],
    castling: [u64; 16],
    stm: u64,
}

impl Hasher {
    pub fn new(seed: u64) -> Self {
        let mut rng = SmallRng::seed_from_u64(seed);
        Self {
            piece_sq: [[0; 14]; 64].map(|pieces| pieces.map(|_| rng.next_u64())),
            en_passant: [0; 8].map(|_| rng.next_u64()),
            castling: [0; 16].map(|_| rng.next_u64()),
            stm: rng.next_u64(),
        }
    }

    /// All keys that can contribute to a hash. Excludes the keys for
    /// `piece_type::NONE`, which are never hashed.
    pub fn keys(&self) -> impl Iterator<Item = u64> {
        let first_piece = Piece::from((colors::WHITE, piece_type::PAWN)).v() as usize;
        self.piece_sq
            .iter()
            .flat_map(move |pieces| pieces[first_piece..].iter().copied())
            .chain(self.en_passant)
            .chain(self.castling)
            .chain([self.stm])
    }
}
