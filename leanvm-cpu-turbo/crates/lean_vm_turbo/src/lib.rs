//! 100% Byte-Identical Turbo `leanVM` Prover Crate (`TurboLeanVmProver: isa::Prover`).
//!
//! Includes EF's unmodified `tables`, `transcript`, and `cpu/{execute, hints}` read-only via `#[path]`,
//! with local Turbo CPU engines in `constraints`, `gkr`, `leaf`, `keccak`, `pcs`, `witness`, and
//! `cpu/{layout, segments, trace}`:
//!   1. `witness.rs`: `MADV_HUGEPAGE` THP on the entire VM stacked witness (`alloc_stack`)
//!   2. `keccak.rs`: Checkpointed `TurboWitness::from_committed` (`K=3`, 3.12× lower Keccak RAM,
//!      fused AVX-512 Keccak) + `prove_gkr_turbo` (512-bit L1d-tiled `products`, 22-pt `skip`,
//!      Cyclic-5 `F128` `tables` + `tail`)
//!   3. `pcs.rs`: THP + zero-alloc AVX-512 `LeafHasher::Staged` `ntt_turbo` + zero-alloc AVX-512
//!      `WritePairsScratch` & `_mm512_permutex2var_epi64` `pcs_turbo` + persistent `PcsWorkspace`!

pub mod constraints;
pub mod cpu;
pub mod gkr;
/// EF's Bus GKR, compiled here unchanged, which an AVX2 build runs on EF's own AVX2 kernels under `BUS_GKR=ef`
/// ([`gkr::prove_products`]).
#[cfg(turbo_bus_emulated)]
#[path = "../../../../repos/leanVM/crates/experimental_prover/lean_vm_core/src/gkr.rs"]
#[allow(dead_code, clippy::all)]
pub(crate) mod gkr_ef;
pub mod keccak;
pub mod leaf;
pub mod pcs;
mod prover;
#[path = "../../../../repos/leanVM/crates/experimental_prover/lean_vm_core/src/tables.rs"]
pub mod tables;
#[path = "../../../../repos/leanVM/crates/experimental_prover/lean_vm_core/src/transcript.rs"]
pub mod transcript;
pub mod witness;
pub mod workspace;

pub use cpu::{VmBreakdown, last_vm_breakdown};
pub use prover::TurboLeanVmProver;

pub(crate) const PAR_THRESHOLD: usize = 1 << 11;

pub(crate) fn vm_profile_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("PROFILE").ok().as_deref() == Some("1"))
}

macro_rules! stage {
    ($name:literal, $f:expr) => {{
        if crate::vm_profile_enabled() {
            let _t = std::time::Instant::now();
            let _r = tracing::info_span!($name).in_scope($f);
            println!("    [PROF stage] {} = {:.1} ms", $name, _t.elapsed().as_secs_f64() * 1e3);
            _r
        } else {
            tracing::info_span!($name).in_scope($f)
        }
    }};
}
pub(crate) use stage;

pub(crate) use primitives::{log2_ceil_usize, log2_strict_usize};
