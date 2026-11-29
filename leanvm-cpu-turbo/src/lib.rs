//! `leanvm-cpu-turbo`: 100% Byte-Identical Turbo CPU Kernels for Ethereum Foundation's `leanVM`.
//!
//! On `x86_64` targets with AVX-512F + AVX-512BW + GFNI + VPCLMULQDQ (e.g., AMD Zen 4/5, Intel Ice Lake+),
//! `build.rs` enables `#[cfg(turbo_avx512)]` to compile the full AVX-512 + GFNI + VPCLMULQDQ Turbo kernels.
//! On non-AVX-512 targets (`x86-64-v3` AVX2, baseline `x86-64`, `aarch64` / Apple Silicon, etc.),
//! transparently falls back to 100% byte-identical portable kernels while keeping THP buffer helpers and
//! the full public API intact.

#[cfg(turbo_avx512)]
pub mod gkr_products;
#[cfg(turbo_avx512)]
pub mod gkr_skip;
#[cfg(turbo_avx512)]
pub mod gkr_tables;
#[cfg(turbo_avx512)]
pub mod ntt_turbo;

#[cfg(turbo_avx512)]
pub mod gkr_turbo;
#[cfg(not(turbo_avx512))]
#[path = "gkr_portable.rs"]
pub mod gkr_turbo;

pub mod huge;

#[cfg(turbo_avx512)]
pub mod pcs_turbo;
#[cfg(not(turbo_avx512))]
#[path = "pcs_portable.rs"]
pub mod pcs_turbo;

#[cfg(turbo_avx512)]
pub mod witness_turbo;
#[cfg(not(turbo_avx512))]
#[path = "witness_portable.rs"]
pub mod witness_turbo;
