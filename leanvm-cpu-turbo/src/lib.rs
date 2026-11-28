//! `leanvm-cpu-turbo`: 100% Byte-Identical Turbo CPU Kernels for Ethereum Foundation's `leanVM`.
//!
//! On `x86_64` targets with AVX-512F + AVX-512BW + GFNI + VPCLMULQDQ (e.g., AMD Zen 4/5, Intel Ice Lake+),
//! compiles the full AVX-512 + GFNI + VPCLMULQDQ Turbo kernels. On non-AVX-512 targets (`x86-64-v3` AVX2,
//! baseline `x86-64`, `aarch64`, etc.), transparently falls back to 100% byte-identical portable kernels
//! while keeping THP buffer helpers and the full public API intact.

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
))]
pub mod gkr_products;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
))]
pub mod gkr_skip;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
))]
pub mod gkr_tables;

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
))]
pub mod gkr_turbo;
#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
)))]
#[path = "gkr_portable.rs"]
pub mod gkr_turbo;

pub mod huge;

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
))]
pub mod ntt_turbo;

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
))]
pub mod pcs_turbo;
#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
)))]
#[path = "pcs_portable.rs"]
pub mod pcs_turbo;

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
))]
pub mod witness_turbo;
#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni",
    target_feature = "vpclmulqdq"
)))]
#[path = "witness_portable.rs"]
pub mod witness_turbo;
