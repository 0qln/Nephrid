//! Chess primitives: bitboards, coordinates, colors, pieces and sliding-piece attack tables.
//!
//! This is a leaf crate: it has no knowledge of positions, moves or search.

// deny
#![deny(unsafe_op_in_unsafe_fn)]
// allow
#![allow(clippy::obfuscated_if_else)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::just_underscores_and_digits)]
#![allow(clippy::almost_complete_range)]
#![allow(clippy::len_without_is_empty)]
// nightly features
#![allow(incomplete_features)]
#![feature(const_clone)]
#![feature(const_cmp)]
#![feature(const_convert)]
#![feature(const_default)]
#![feature(const_destruct)]
#![feature(const_index)]
#![feature(const_iter)]
#![feature(const_ops)]
#![feature(const_option_ops)]
#![feature(const_trait_impl)]
#![feature(const_try)]
#![feature(const_try_residual)]
#![feature(debug_closure_helpers)]
#![feature(derive_const)]
#![feature(generic_const_exprs)]
#![feature(impl_trait_in_bindings)]
#![feature(macro_metavar_expr)]
#![feature(range_into_bounds)]
#![feature(step_trait)]
#![feature(try_trait_v2)]
#![feature(try_trait_v2_residual)]

#[macro_use] extern crate impl_ops;

pub mod bishop;
pub mod bitboard;
pub mod color;
pub mod coordinates;
pub mod magics;
pub mod misc;
pub mod pext;
pub mod piece;
pub mod rook;
pub mod tokens;
