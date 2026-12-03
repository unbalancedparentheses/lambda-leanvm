//! `leanvm-cpu-turbo`: 100% Byte-Identical Turbo CPU Kernels for Ethereum Foundation's `leanVM`.
//!
//! On `x86_64` targets with AVX-512F + AVX-512BW + GFNI + VPCLMULQDQ (e.g., AMD Zen 4/5, Intel Ice Lake+),
//! `build.rs` enables `#[cfg(turbo_avx512)]` to compile the full AVX-512 + GFNI + VPCLMULQDQ Turbo kernels.
//! On `aarch64` with AES + SHA3 (`#[cfg(turbo_neon)]`) the PCS/NTT/Merkle kernels run on NEON through `simd512`.
//! On `x86_64` with AVX2 + PCLMULQDQ but no AVX-512 (`#[cfg(turbo_avx2)]`: Haswell and later, Zen 1 and later) the
//! same kernels run on `simd512`'s AVX-512 surface over two YMM registers, the commit on EF's NTT and EF's
//! four-way AVX2 Keccak; with GFNI as well (`#[cfg(turbo_avx2_gfni)]`: Alder Lake and later Intel cores) so do the
//! Keccak GKR kernels and the `K=3` witness.
//! On other targets (`x86-64-v3`, which leaves out carry-less multiply, baseline `x86-64`, etc.),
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

#[cfg(any(turbo_avx512, turbo_avx2_gfni))]
pub mod gkr_products;
#[cfg(any(turbo_avx512, turbo_avx2_gfni))]
pub mod gkr_skip;
#[cfg(any(turbo_avx512, turbo_avx2_gfni))]
pub mod gkr_tables;
#[cfg(any(turbo_avx512, turbo_neon, turbo_avx2))]
pub mod ntt_turbo;
#[cfg(any(turbo_avx512, turbo_neon, turbo_avx2))]
pub mod simd512;

#[cfg(any(turbo_avx512, turbo_avx2_gfni))]
pub mod gkr_turbo;
#[cfg(any(
    all(not(turbo_avx512), target_arch = "aarch64", target_feature = "aes"),
    all(turbo_avx2, not(turbo_avx2_gfni))
))]
#[path = "gkr_neon.rs"]
pub mod gkr_turbo;
#[cfg(not(any(turbo_avx512, turbo_avx2, all(target_arch = "aarch64", target_feature = "aes"))))]
#[path = "gkr_portable.rs"]
pub mod gkr_turbo;

// The layer provers it tests: `gkr_turbo.rs`, or `gkr_neon.rs` (aarch64 and AVX2), not the portable fallback.
#[cfg(all(test, any(turbo_avx512, turbo_avx2, all(target_arch = "aarch64", target_feature = "aes"))))]
mod gkr_zero_check;
pub mod cpu_check;
pub mod huge;
pub mod l3;

/// EF's additive NTT (`experimental_pcs`'s `ntt` module), compiled here from EF's sources unchanged. Its encode hands
/// each finished block of rows to a sink from inside the deep pass, while the rows are in cache, but EF keeps that
/// entry point crate-private; the NEON commit calls it with Turbo's leaf hasher as the sink ([`ntt_turbo`]).
#[cfg(any(turbo_neon, turbo_avx2))]
#[path = "../../repos/leanVM/crates/experimental_prover/pcs/src/ntt"]
#[allow(dead_code, unused_imports, clippy::all)]
pub(crate) mod ntt_ef {
    mod deep;
    mod encode;
    mod gathered;
    mod kernels;
    mod layers;
    mod openings;
    mod plan;
    mod scratch;
    mod source;
    mod stage;
    mod twiddles;
    mod window;

    pub(crate) use encode::{Codeword, Keep};
    pub(crate) use kernels::transpose_butterfly_lanes;
    pub use twiddles::AdditiveNttF64;

    use primitives::field::F64;
    use std::mem::MaybeUninit;

    /// RS-encode the lane-major `msg` (`n_lanes` lanes, each `msg.len() / n_lanes` words) into `data`, rows of
    /// `num_ntts` words, the whole codeword kept, every finished block of rows handed to `on_rows` as the
    /// transform finishes it: EF's `encode_lane_major` with `Keep::Whole`, into a buffer of the caller's.
    pub(crate) fn encode_lane_major_into(
        ntt: &AdditiveNttF64,
        data: &mut [MaybeUninit<F64>],
        msg: &[F64],
        n_lanes: usize,
        num_ntts: usize,
        log_inv_rate: usize,
        on_rows: &(dyn Fn(usize, &[F64]) + Sync),
    ) {
        let msg_rows = msg.len() / n_lanes;
        assert_eq!(msg.len(), n_lanes * msg_rows, "the message is n_lanes lane blocks");
        assert_eq!(data.len(), (msg_rows << log_inv_rate) * num_ntts, "the buffer holds the codeword");
        let src = source::Source::Lanes(source::Lanes { words: msg, n_lanes });
        let mut win = window::Window::uninit(data, num_ntts, 0);
        let (_, deferred) = ntt.transform(&mut win, log_inv_rate, src, Some(on_rows), false);
        assert!(!deferred, "the codeword is kept whole");
    }

    /// RS-encode the row-major message already in `data`'s first `1 / 2^log_inv_rate`, in place, every finished block
    /// of rows handed to `on_rows`: EF's `encode_interleaved_in_place` with the sink its in-place encode lacks.
    pub(crate) fn encode_interleaved_in_place_with(
        ntt: &AdditiveNttF64,
        data: &mut [F64],
        num_ntts: usize,
        log_inv_rate: usize,
        on_rows: &(dyn Fn(usize, &[F64]) + Sync),
    ) {
        let mut win = window::Window::new(data, num_ntts, 0);
        let (_, deferred) = ntt.transform(&mut win, log_inv_rate, source::Source::InPlace, Some(on_rows), false);
        assert!(!deferred, "the codeword is kept whole");
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "sha3", not(turbo_avx512)))]
pub mod keccak_neon;

#[cfg(any(turbo_avx512, turbo_neon, turbo_avx2))]
pub mod pcs_turbo;
#[cfg(not(any(turbo_avx512, turbo_neon, turbo_avx2)))]
#[path = "pcs_portable.rs"]
pub mod pcs_turbo;

#[cfg(any(turbo_avx512, turbo_avx2))]
pub mod witness_turbo;
#[cfg(not(any(turbo_avx512, turbo_avx2)))]
#[path = "witness_portable.rs"]
pub mod witness_turbo;

#[cfg(any(turbo_avx512, turbo_avx2))]
pub(crate) mod fold_inputs;
