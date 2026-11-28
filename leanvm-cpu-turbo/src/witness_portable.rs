//! Portable non-AVX-512 fallback for `witness_turbo`: 100% byte-identical via EF's `keccak_gkr::Witness`
//! and scalar Keccak-f round stepping.

use std::mem::MaybeUninit;

use keccak_gkr::{OutputClaim, Shape, Witness};
use primitives::field::{F64, F128};
use primitives::hash::{PI, RC, RHO, ROUNDS, STATE_LANES};

use crate::huge::{assume_init_vec, take_or_alloc_huge};

pub const BLOCK: usize = 512;

pub struct TurboWitness {
    pub shape: Shape,
    pub ckpt_k: usize,
    pub(crate) inner: Witness,
    inputs: Vec<[u64; STATE_LANES]>,
}

impl TurboWitness {
    pub fn generate(
        shape: Shape,
        inputs: &[[u64; STATE_LANES]],
        full_stack: bool,
        ckpt_k: usize,
    ) -> (Self, Vec<F64>) {
        Self::generate_reusing(shape, inputs, full_stack, ckpt_k, &mut None, &mut None)
    }

    pub fn generate_reusing(
        shape: Shape,
        inputs: &[[u64; STATE_LANES]],
        full_stack: bool,
        ckpt_k: usize,
        _extent_reuse: &mut Option<Vec<MaybeUninit<u64>>>,
        committed_reuse: &mut Option<Vec<MaybeUninit<F64>>>,
    ) -> (Self, Vec<F64>) {
        let total_words = 1usize << shape.stack_log();
        let mut committed_uninit = take_or_alloc_huge::<F64>(committed_reuse, total_words);
        let inner = Witness::generate(shape, inputs, &mut committed_uninit);
        let mut committed = unsafe { assume_init_vec(committed_uninit) };
        if !full_stack {
            committed.truncate(shape.slots() * shape.n());
        }
        (
            Self {
                shape,
                ckpt_k,
                inner,
                inputs: inputs.to_vec(),
            },
            committed,
        )
    }

    pub fn into_extent_buf(self) -> Vec<MaybeUninit<u64>> {
        Vec::new()
    }

    pub fn from_committed(shape: Shape, instances: usize, committed: &[F64], ckpt_k: usize) -> Self {
        Self::from_committed_reusing(shape, instances, committed, ckpt_k, &mut None)
    }

    pub fn from_committed_reusing(
        shape: Shape,
        instances: usize,
        committed: &[F64],
        ckpt_k: usize,
        _extent_reuse: &mut Option<Vec<MaybeUninit<u64>>>,
    ) -> Self {
        let inner = Witness::from_committed(shape, instances, committed);
        Self {
            shape,
            ckpt_k,
            inner,
            inputs: Vec::new(),
        }
    }

    pub fn output_claim_from_witness(&self, instance: Vec<F128>) -> OutputClaim {
        OutputClaim::of_inputs(self.shape, &self.inputs, instance)
    }
}

#[inline]
fn keccak_round_scalar(s: &mut [u64; STATE_LANES], round: usize) {
    let mut c = [0u64; 5];
    for x in 0..5 {
        c[x] = s[x] ^ s[x + 5] ^ s[x + 10] ^ s[x + 15] ^ s[x + 20];
    }
    let mut d = [0u64; 5];
    for x in 0..5 {
        d[x] = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
    }
    let mut b = [0u64; STATE_LANES];
    for i in 0..STATE_LANES {
        b[PI[i]] = (s[i] ^ d[i % 5]).rotate_left(RHO[i]);
    }
    for y in 0..5 {
        let base = 5 * y;
        for x in 0..5 {
            s[base + x] = b[base + x] ^ (!b[base + (x + 1) % 5] & b[base + (x + 2) % 5]);
        }
    }
    s[0] ^= RC[round];
}

pub fn block_lanes_avx512(depth: usize, inputs: &[[u64; STATE_LANES]]) -> Vec<u64> {
    let (ckpt, _) = block_lanes_and_outputs_avx512(depth, inputs);
    ckpt
}

pub fn block_lanes_and_outputs_avx512(depth: usize, inputs: &[[u64; STATE_LANES]]) -> (Vec<u64>, Vec<u64>) {
    let slots = STATE_LANES * (ROUNDS / depth);
    let mut ckpt_out = vec![0u64; slots * BLOCK];
    let mut final_out = vec![0u64; STATE_LANES * BLOCK];
    emit_block_lanes_and_outputs_avx512(
        depth,
        inputs,
        |s, w, words| {
            ckpt_out[s * BLOCK + 64 * w..][..64].copy_from_slice(words);
        },
        |lane, w, words| {
            final_out[lane * BLOCK + 64 * w..][..64].copy_from_slice(words);
        },
    );
    (ckpt_out, final_out)
}

pub fn emit_block_lanes_avx512(
    depth: usize,
    inputs: &[[u64; STATE_LANES]],
    emit: impl FnMut(usize, usize, &[u64; 64]),
) {
    emit_block_lanes_and_outputs_avx512(depth, inputs, emit, |_, _, _| {});
}

pub fn emit_block_lanes_and_outputs_avx512(
    depth: usize,
    inputs: &[[u64; STATE_LANES]],
    mut emit_ckpt: impl FnMut(usize, usize, &[u64; 64]),
    mut emit_out: impl FnMut(usize, usize, &[u64; 64]),
) {
    assert!(
        depth > 0 && depth <= ROUNDS && ROUNDS.is_multiple_of(depth),
        "depth {depth} must divide ROUNDS={ROUNDS}"
    );
    assert!(inputs.len() <= BLOCK, "at most {BLOCK} inputs per block");
    let n_segs = ROUNDS / depth;
    let mut ckpts = vec![vec![0u64; BLOCK]; STATE_LANES * n_segs];
    let mut finals = vec![vec![0u64; BLOCK]; STATE_LANES];
    let mut pad_ckpts = vec![[0u64; STATE_LANES]; n_segs];
    let pad_final = {
        let mut st = [0u64; STATE_LANES];
        for r in 0..ROUNDS {
            if r % depth == 0 {
                pad_ckpts[r / depth] = st;
            }
            keccak_round_scalar(&mut st, r);
        }
        st
    };
    for i in 0..BLOCK {
        if i < inputs.len() {
            let mut st = inputs[i];
            for r in 0..ROUNDS {
                if r % depth == 0 {
                    let seg = r / depth;
                    for lane in 0..STATE_LANES {
                        ckpts[seg * STATE_LANES + lane][i] = st[lane];
                    }
                }
                keccak_round_scalar(&mut st, r);
            }
            for lane in 0..STATE_LANES {
                finals[lane][i] = st[lane];
            }
        } else {
            for seg in 0..n_segs {
                for lane in 0..STATE_LANES {
                    ckpts[seg * STATE_LANES + lane][i] = pad_ckpts[seg][lane];
                }
            }
            for lane in 0..STATE_LANES {
                finals[lane][i] = pad_final[lane];
            }
        }
    }
    for (s, col) in ckpts.iter().enumerate() {
        for (w, chunk) in col.as_chunks::<64>().0.iter().enumerate() {
            emit_ckpt(s, w, chunk);
        }
    }
    for (lane, col) in finals.iter().enumerate() {
        for (w, chunk) in col.as_chunks::<64>().0.iter().enumerate() {
            emit_out(lane, w, chunk);
        }
    }
}
