//! `leanvm-cpu-turbo`: 100% Byte-Identical Turbo CPU Kernels for Ethereum Foundation's `leanVM`.
//!
//! On `x86_64` targets with AVX-512F + AVX-512BW + GFNI + VPCLMULQDQ (e.g., AMD Zen 4/5, Intel Ice Lake+),
//! `build.rs` enables `#[cfg(turbo_avx512)]` to compile the full AVX-512 + GFNI + VPCLMULQDQ Turbo kernels.
//! On `aarch64` with AES + SHA3 (`#[cfg(turbo_neon)]`) the PCS/NTT/Merkle kernels run on NEON through `simd512`.
//! On other targets (`x86-64-v3` AVX2, baseline `x86-64`, etc.),
//! transparently falls back to 100% byte-identical portable kernels while keeping THP buffer helpers and
//! the full public API intact.

#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::missing_safety_doc,
    clippy::new_without_default,
    clippy::large_enum_variant,
    clippy::collapsible_if,
    clippy::chunks_exact_to_as_chunks
)]

#[cfg(turbo_avx512)]
pub mod gkr_products;
#[cfg(turbo_avx512)]
pub mod gkr_skip;
#[cfg(turbo_avx512)]
pub mod gkr_tables;
#[cfg(any(turbo_avx512, turbo_neon))]
pub mod ntt_turbo;
#[cfg(any(turbo_avx512, turbo_neon))]
pub mod simd512;

#[cfg(turbo_avx512)]
pub mod gkr_turbo;
#[cfg(all(not(turbo_avx512), target_arch = "aarch64", target_feature = "aes"))]
#[path = "gkr_neon.rs"]
pub mod gkr_turbo;
#[cfg(not(any(turbo_avx512, all(target_arch = "aarch64", target_feature = "aes"))))]
#[path = "gkr_portable.rs"]
pub mod gkr_turbo;

pub mod huge;
pub mod l3;

#[cfg(all(target_arch = "aarch64", target_feature = "sha3", not(turbo_avx512)))]
pub mod keccak_neon;

#[cfg(any(turbo_avx512, turbo_neon))]
pub mod pcs_turbo;
#[cfg(not(any(turbo_avx512, turbo_neon)))]
#[path = "pcs_portable.rs"]
pub mod pcs_turbo;

#[cfg(turbo_avx512)]
pub mod witness_turbo;
#[cfg(not(turbo_avx512))]
#[path = "witness_portable.rs"]
pub mod witness_turbo;
