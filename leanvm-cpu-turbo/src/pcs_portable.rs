//! Portable non-AVX-512 fallback for `pcs_turbo`: delegates cleanly to EF's portable `experimental_pcs`.

use std::mem::MaybeUninit;

use keccak_gkr::{Openings, Shape};
use pcs::ood::ood_sample;
use pcs::stack_open::{RingSwitchOpen, StackClaim, open_batch_mixed_whir_stacked};
use pcs::whir::{ProverConfig, ProverData, commit};
use primitives::field::{F64, F128, F128Unreduced, Weights8, dot_base};
use primitives::multilinear::packed_eq;
use primitives::transcript::ProverState;
use verifier::INITIAL_FOLDING_FACTOR;

/// Portable fallback for `PackedEqTurbo` on non-AVX-512 targets (`x86-64-v3`).
pub struct PackedEqTurbo {
    low: Vec<Weights8>,
}

impl PackedEqTurbo {
    pub fn new(point: &[F128]) -> Self {
        Self { low: packed_eq(point) }
    }

    #[inline]
    pub fn dot_row(&self, row: &[F64]) -> F128 {
        dot_base(&self.low, row).reduce()
    }

    #[inline]
    pub fn eval_rows(&self, col: &[F64], high: &[F128], r0: usize, r1: usize, low_vars: usize) -> F128 {
        let mut acc = F128Unreduced::ZERO;
        for r in r0..r1 {
            let d = dot_base(&self.low, &col[r << low_vars..(r + 1) << low_vars]).reduce();
            acc ^= high[r].mul_unreduced(d);
        }
        acc.reduce()
    }
}

pub struct TurboProverData {
    inner: ProverData,
}

#[derive(Default)]
pub struct PcsWorkspace {
    pub codeword_buf: Option<Vec<MaybeUninit<F64>>>,
    pub l1_codeword_buf: Option<Vec<MaybeUninit<F64>>>,
    pub stack_buf: Option<Vec<MaybeUninit<F64>>>,
    pub pair_f: [Option<Vec<MaybeUninit<F128>>>; 2],
    pub pair_g: [Option<Vec<MaybeUninit<F128>>>; 2],
}

pub fn commit_and_ood_turbo(
    ps: &mut ProverState,
    shape: Shape,
    stack: &[F64],
    log_inv_rate: usize,
) -> (TurboProverData, StackClaim) {
    commit_and_ood_turbo_raw(ps, shape.stack_log(), stack, log_inv_rate, &mut None)
}

pub fn commit_and_ood_turbo_raw(
    ps: &mut ProverState,
    log_n: usize,
    stack: &[F64],
    log_inv_rate: usize,
    _codeword_reuse: &mut Option<Vec<MaybeUninit<F64>>>,
) -> (TurboProverData, StackClaim) {
    let full_len = 1usize << log_n;
    let (commitment, inner, ood) = if stack.len() == full_len {
        let (c, pd) = commit(stack, log_n, INITIAL_FOLDING_FACTOR, log_inv_rate);
        ps.add_root(&c.root);
        let o = ood_sample(ps, stack, log_n);
        (c, pd, o)
    } else {
        let mut padded = vec![F64::ZERO; full_len];
        padded[..stack.len()].copy_from_slice(stack);
        let (c, pd) = commit(&padded, log_n, INITIAL_FOLDING_FACTOR, log_inv_rate);
        ps.add_root(&c.root);
        let o = ood_sample(ps, &padded, log_n);
        (c, pd, o)
    };
    let _ = commitment;
    (TurboProverData { inner }, ood)
}

pub fn open_commitment_turbo(
    ps: &mut ProverState,
    shape: Shape,
    stack: Vec<F64>,
    prover_data: TurboProverData,
    config: &ProverConfig,
    openings: Openings,
    ood: StackClaim,
) {
    let mut ws = PcsWorkspace::default();
    open_commitment_turbo_reusing(ps, shape, stack, prover_data, config, openings, ood, &mut ws);
}

#[allow(clippy::too_many_arguments)]
pub fn open_commitment_turbo_reusing(
    ps: &mut ProverState,
    shape: Shape,
    stack: Vec<F64>,
    prover_data: TurboProverData,
    config: &ProverConfig,
    openings: Openings,
    ood: StackClaim,
    ws: &mut PcsWorkspace,
) {
    let log_n = shape.stack_log();
    let (ring, outputs) = openings.into_pcs_claims(0);
    let mut point_claims = Vec::with_capacity(2);
    point_claims.extend(outputs);
    point_claims.push(ood);
    open_commitment_turbo_raw(ps, log_n, stack, prover_data, config, &point_claims, &ring, ws);
}

#[allow(clippy::too_many_arguments)]
pub fn open_commitment_turbo_raw(
    ps: &mut ProverState,
    log_n: usize,
    mut stack: Vec<F64>,
    prover_data: TurboProverData,
    config: &ProverConfig,
    point_claims: &[StackClaim],
    ring: &RingSwitchOpen,
    _ws: &mut PcsWorkspace,
) {
    let full_len = 1usize << log_n;
    if stack.len() < full_len {
        stack.resize(full_len, F64::ZERO);
    }
    open_batch_mixed_whir_stacked(ps, log_n, stack, prover_data.inner, config, point_claims, ring);
}
