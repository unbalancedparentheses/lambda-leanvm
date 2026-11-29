//! Portable non-AVX-512 fallback for `witness_turbo`: 100% byte-identical via EF's `keccak_gkr::Witness`
//! and Keccak-f round stepping: on AArch64 with SHA3 the two-way `XAR` permutation (plus a scalar third state on
//! performance cores, [`crate::keccak_neon`]), elsewhere scalar.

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
    // Slot `s` (a checkpoint's lane, then an output lane) of instance `i` at `s * BLOCK + i`: one buffer per
    // thread, every word of which is written below before it is emitted.
    thread_local! {
        static COLUMNS: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    COLUMNS.with_borrow_mut(|columns| {
        columns.resize((n_segs + 1) * STATE_LANES * BLOCK, 0);
        let (ckpts, finals) = columns.split_at_mut(n_segs * STATE_LANES * BLOCK);
        permute_block(depth, inputs, ckpts, finals);
        for (s, col) in ckpts.as_chunks::<BLOCK>().0.iter().enumerate() {
            for (w, chunk) in col.as_chunks::<64>().0.iter().enumerate() {
                emit_ckpt(s, w, chunk);
            }
        }
        for (lane, col) in finals.as_chunks::<BLOCK>().0.iter().enumerate() {
            for (w, chunk) in col.as_chunks::<64>().0.iter().enumerate() {
                emit_out(lane, w, chunk);
            }
        }
    });
}

/// The states of a block's instances every `depth` rounds into `ckpts` and their outputs into `finals`, slot
/// `s` of instance `i` at `s * BLOCK + i`; the instances past `inputs` are the all-zero input's.
fn permute_block(depth: usize, inputs: &[[u64; STATE_LANES]], ckpts: &mut [u64], finals: &mut [u64]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
    let done = if crate::keccak_neon::scalar_pipes_spare() {
        permute_block_neon::<3>(depth, inputs, ckpts, finals)
    } else {
        permute_block_neon::<2>(depth, inputs, ckpts, finals)
    };
    #[cfg(not(all(target_arch = "aarch64", target_feature = "sha3")))]
    let done = 0;
    for (i, input) in inputs.iter().enumerate().skip(done) {
        permute_one(depth, *input, i, ckpts, finals);
    }
    if inputs.len() < BLOCK {
        // Every padding instance is the all-zero input's: permute it once and copy it along each slot.
        let at = inputs.len();
        permute_one(depth, [0u64; STATE_LANES], at, ckpts, finals);
        for column in ckpts.chunks_exact_mut(BLOCK).chain(finals.chunks_exact_mut(BLOCK)) {
            let pad = column[at];
            column[at + 1..].fill(pad);
        }
    }
}

/// Instance `i` of [`permute_block`] alone.
fn permute_one(depth: usize, mut st: [u64; STATE_LANES], i: usize, ckpts: &mut [u64], finals: &mut [u64]) {
    for r in 0..ROUNDS {
        if r % depth == 0 {
            for lane in 0..STATE_LANES {
                ckpts[((r / depth) * STATE_LANES + lane) * BLOCK + i] = st[lane];
            }
        }
        keccak_round_scalar(&mut st, r);
    }
    for lane in 0..STATE_LANES {
        finals[lane * BLOCK + i] = st[lane];
    }
}

/// [`permute_block`]'s instances on the NEON permutation ([`crate::keccak_neon`]): two at a time in vector
/// registers and, on a performance core, a third in general ones beside them. Returns how many it did, a prefix
/// of `inputs`.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
fn permute_block_neon<const STEP: usize>(
    depth: usize,
    inputs: &[[u64; STATE_LANES]],
    ckpts: &mut [u64],
    finals: &mut [u64],
) -> usize {
    use crate::keccak_neon::{V, load2, round, round_scalar};
    use core::arch::aarch64::{vgetq_lane_u64, vst1q_u64};
    let (three, step) = (STEP == 3, STEP);
    let n = inputs.len() - inputs.len() % step;
    // Slots `slot..slot + STATE_LANES` of instances `i, i + 1` (and `i + 2`).
    let record = |column: &mut [u64], v: &[V; STATE_LANES], s: &[u64; STATE_LANES], i: usize| {
        for lane in 0..STATE_LANES {
            let at = &mut column[lane * BLOCK + i..][..step];
            if three {
                // SAFETY: NEON is baseline.
                unsafe {
                    at[0] = vgetq_lane_u64::<0>(v[lane]);
                    at[1] = vgetq_lane_u64::<1>(v[lane]);
                }
                at[2] = s[lane];
            } else {
                // SAFETY: `at` holds the two words; NEON is baseline.
                unsafe { vst1q_u64(at.as_mut_ptr(), v[lane]) };
            }
        }
    };
    for i in (0..n).step_by(step) {
        let mut v: [V; STATE_LANES] = load2(&inputs[i], &inputs[i + 1]);
        let mut s = if three { inputs[i + 2] } else { [0; STATE_LANES] };
        for (r, &rc) in RC.iter().enumerate() {
            if r % depth == 0 {
                record(&mut ckpts[(r / depth) * STATE_LANES * BLOCK..], &v, &s, i);
            }
            round(&mut v, rc);
            if three {
                round_scalar(&mut s, rc);
            }
        }
        record(finals, &v, &s, i);
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The committed lanes are EF's `block_lanes`, and the outputs `keccak_f` of each input, whole, partial and
    /// empty blocks alike, whichever way the instances are split between the vector and scalar permutations.
    #[test]
    fn block_lanes_and_outputs_match_ef() {
        let depth = 12;
        for n in [0, 1, 2, 3, 4, 5, 7, 100, 511, 512] {
            let inputs: Vec<[u64; STATE_LANES]> = (0..n as u64)
                .map(|i| std::array::from_fn(|l| (i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (l as u64) << 32))
                .collect();
            let want = keccak_gkr::witness::block_lanes(depth, &inputs);
            for threads in [false, true] {
                // A plain thread is the 2-way path; a user-interactive one the 3-way one on Apple silicon.
                let (ckpt, out) = std::thread::scope(|s| {
                    s.spawn(|| {
                        if threads {
                            #[cfg(target_os = "macos")]
                            unsafe {
                                unsafe extern "C" {
                                    fn pthread_set_qos_class_self_np(class: u32, relative: i32) -> i32;
                                }
                                pthread_set_qos_class_self_np(0x21, 0);
                            }
                        }
                        block_lanes_and_outputs_avx512(depth, &inputs)
                    })
                    .join()
                    .unwrap()
                });
                assert_eq!(ckpt, want, "{n} inputs");
                for i in 0..BLOCK {
                    let mut st = inputs.get(i).copied().unwrap_or([0; STATE_LANES]);
                    primitives::hash::keccak_f(&mut st);
                    for lane in 0..STATE_LANES {
                        assert_eq!(out[lane * BLOCK + i], st[lane], "{n} inputs, instance {i}, lane {lane}");
                    }
                }
            }
        }
    }
}
