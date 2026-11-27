//! Track 2 Milestone 3: `Keccak-WARP-v1` & Factor-641 Binary FRS Prototype.
//!
//! Zero external dependencies — pure Rust std + x86_64 PCLMULQDQ hardware acceleration.

pub mod field;
pub mod frs;
pub mod keccak384;
pub mod merkle;
pub mod ntt;
pub mod warp;
