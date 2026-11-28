//! Portable non-AVX-512 fallback for `gkr_turbo`: delegates cleanly to EF's portable `keccak_gkr`.

use keccak_gkr::{Openings, OutputClaim, Shape};
use primitives::field::F64;
use primitives::transcript::ProverState;

use crate::witness_turbo::TurboWitness;

#[derive(Default, Clone, Copy, Debug)]
pub struct GkrBreakdown {
    pub outputs_ms: f64,
    pub product_ms: f64,
    pub skip_ms: f64,
    pub tables_ms: f64,
    pub tail_ms: f64,
    pub local_ms: f64,
    pub openings_ms: f64,
}

pub struct Scratch;

impl Scratch {
    pub fn new(_shape: Shape) -> Self {
        Self
    }
}

pub fn prove_gkr_turbo(
    witness: &TurboWitness,
    ps: &mut ProverState,
    committed: &[F64],
    output: &OutputClaim,
) -> (Openings, GkrBreakdown) {
    let mut scratch = Scratch::new(witness.shape);
    prove_gkr_turbo_with_scratch(witness, ps, committed, output, &mut scratch)
}

pub fn prove_gkr_turbo_with_scratch(
    witness: &TurboWitness,
    ps: &mut ProverState,
    committed: &[F64],
    output: &OutputClaim,
    _scratch: &mut Scratch,
) -> (Openings, GkrBreakdown) {
    let full_len = 1usize << witness.shape.stack_log();
    let openings = if committed.len() == full_len {
        witness.inner.prove(ps, committed, output)
    } else {
        let mut padded = vec![F64::ZERO; full_len];
        padded[..committed.len()].copy_from_slice(committed);
        witness.inner.prove(ps, &padded, output)
    };
    (openings, GkrBreakdown::default())
}
