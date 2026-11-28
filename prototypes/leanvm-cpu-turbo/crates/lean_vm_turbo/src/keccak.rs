//! Turbo Keccak GKR bridge for `lean_vm_turbo`:
//! Uses Checkpointed `TurboWitness::from_committed` (`K=3`, 3.12× less Keccak RAM, fused AVX-512 Keccak)
//! + `prove_gkr_turbo` (512-bit L1d-tiled `products`, 22-pt `skip`, Cyclic-5 `F128` `tables`+`tail`).

use crate::transcript::ProverState;
use keccak_gkr::witness::BLOCK;
use keccak_gkr::{Openings, OutputClaim, Shape};
use leanvm_cpu_turbo::gkr_turbo::{GkrBreakdown, Scratch, prove_gkr_turbo_with_scratch};
use leanvm_cpu_turbo::witness_turbo::{TurboWitness, block_lanes_avx512, emit_block_lanes_avx512};
use primitives::field::{F64, F128};
use primitives::hash::STATE_LANES;
use primitives::stream::Stream;
use std::mem::MaybeUninit;
use std::sync::OnceLock;
use verifier::layout::keccak_cell_lanes;

pub const DEPTH: usize = 12;
const MIN_SHAPE: Shape = shape(0);
pub const SLOT_LOG: usize = MIN_SHAPE.slot_log();
pub const SLOTS: usize = MIN_SHAPE.slots();
pub const MIN_STEPS: usize = MIN_SHAPE.n();

pub(crate) fn n_steps_log(n: usize) -> usize {
    shape(n).n_log()
}

const fn shape(n_steps: usize) -> Shape {
    Shape::new(n_steps, DEPTH)
}

pub use isa::STATE_CELLS;
pub(crate) const ROW_CELLS: usize = 2 * STATE_CELLS;

fn ckpt_k() -> usize {
    static K: OnceLock<usize> = OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("WITNESS_K")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(3)
    })
}

pub(crate) fn state_of_cells(odd: bool, cell: impl Fn(usize) -> F128) -> [u64; STATE_LANES] {
    fn read<const ODD: bool>(cell: impl Fn(usize) -> F128) -> [u64; STATE_LANES] {
        let mut s = [0; STATE_LANES];
        for c in 0..STATE_CELLS {
            let (lo, hi) = const { keccak_cell_lanes(ODD) }[c];
            let w = cell(c);
            if let Some(l) = lo {
                s[l] = w.c0;
            }
            if let Some(h) = hi {
                s[h] = w.c1;
            }
        }
        s
    }
    if odd { read::<true>(cell) } else { read::<false>(cell) }
}

pub(crate) fn cells_of_state(s: &[u64; STATE_LANES], odd: bool) -> [F128; STATE_CELLS] {
    let lanes = keccak_cell_lanes(odd);
    std::array::from_fn(|c| {
        let (lo, hi) = lanes[c];
        F128::new(lo.map_or(0, |l| s[l]), hi.map_or(0, |h| s[h]))
    })
}

pub(crate) struct Reduction {
    shape: Shape,
    steps: usize,
}

impl Reduction {
    /// Rebuild checkpointed THP witness (`K=3`, reusing `VmWorkspace`) from `q_keccak` and prove via `prove_gkr_turbo`!
    pub(crate) fn prove(
        self,
        ps: &mut ProverState,
        q_keccak: &[F64],
        output: &OutputClaim,
    ) -> (Openings, f64, GkrBreakdown) {
        crate::workspace::with_workspace(|ws| {
            let t_w = std::time::Instant::now();
            let witness = tracing::info_span!("Witness").in_scope(|| {
                TurboWitness::from_committed_reusing(self.shape, self.steps, q_keccak, ckpt_k(), &mut ws.keccak_extent)
            });
            let wit_ms = t_w.elapsed().as_secs_f64() * 1e3;
            let n_log = self.shape.n_log();
            let need_new = ws.keccak_scratch.as_ref().is_none_or(|(nl, _)| *nl < n_log);
            if need_new {
                ws.keccak_scratch = Some((n_log, Scratch::new(self.shape)));
            }
            let scratch = &mut ws.keccak_scratch.as_mut().unwrap().1;
            let (openings, bd) = prove_gkr_turbo_with_scratch(&witness, ps, q_keccak, output, scratch);
            ws.keccak_extent = Some(witness.into_extent_buf());
            (openings, wit_ms, bd)
        })
    }
}

pub(crate) struct Blocks {
    inputs: Vec<[u64; STATE_LANES]>,
}

pub(crate) trait Steps {
    fn step(&mut self, lanes: &[u64; STATE_LANES]);
    fn steps(&mut self, runs: &[&[[u64; STATE_LANES]]]) {
        runs.iter().copied().flatten().for_each(|lanes| self.step(lanes));
    }
}

impl<F: FnMut(&[u64; STATE_LANES])> Steps for F {
    fn step(&mut self, lanes: &[u64; STATE_LANES]) {
        self(lanes)
    }
}

struct Sink {
    inputs: Vec<[u64; STATE_LANES]>,
}

impl Steps for Sink {
    #[inline(always)]
    fn step(&mut self, lanes: &[u64; STATE_LANES]) {
        self.inputs.push(*lanes);
    }

    fn steps(&mut self, runs: &[&[[u64; STATE_LANES]]]) {
        let add: usize = runs.iter().map(|r| r.len()).sum();
        if add == 0 {
            return;
        }
        let base = self.inputs.len();
        self.inputs.reserve(add);
        let mut offsets = Vec::with_capacity(runs.len());
        let mut cur = base;
        for &r in runs {
            offsets.push(cur);
            cur += r.len();
        }
        let dst = parallel::SendPtr(self.inputs.as_mut_ptr());
        if add >= 4096 {
            parallel::for_each(runs.len(), |i| {
                let r = runs[i];
                if !r.is_empty() {
                    unsafe {
                        std::ptr::copy_nonoverlapping(r.as_ptr(), dst.add(offsets[i]), r.len());
                    }
                }
            });
        } else {
            for (i, &r) in runs.iter().enumerate() {
                if !r.is_empty() {
                    unsafe {
                        std::ptr::copy_nonoverlapping(r.as_ptr(), dst.add(offsets[i]), r.len());
                    }
                }
            }
        }
        unsafe { self.inputs.set_len(base + add) };
    }
}

/// Zero-intermediate-buffer Keccak collector: stores raw 25-lane inputs (36 MiB vs 75 MiB!)
/// and computes + NT-streams `q_keccak` directly in `Blocks::place`!
pub(crate) fn while_executing<R>(run: impl FnOnce(&mut dyn Steps) -> R) -> (R, Blocks) {
    let mut sink = Sink { inputs: Vec::new() };
    let result = run(&mut sink);
    (result, Blocks { inputs: sink.inputs })
}

fn empty_block_lanes() -> &'static Vec<u64> {
    static PAD: OnceLock<Vec<u64>> = OnceLock::new();
    PAD.get_or_init(|| block_lanes_avx512(DEPTH, &[]))
}

impl Blocks {
    /// Fused AVX-512 12-round Keccak -> direct NT-stream into `q_keccak` (eliminating `75 MiB`
    /// intermediate `self.lanes` write + read + 360 heap alloc/frees!).
    pub(crate) fn place(self, steps: usize, q_keccak: &mut [MaybeUninit<F64>]) -> Reduction {
        assert_eq!(self.inputs.len(), steps, "the blocks are of another run");
        let shape = shape(steps);
        let n = shape.n();
        let slots = shape.slots();
        let n_blocks = shape.n_blocks();
        let written = steps.div_ceil(BLOCK);
        assert_eq!(
            q_keccak.len(),
            slots * n,
            "the committed states are the wrong size"
        );
        let pad = empty_block_lanes();
        let inputs = &self.inputs;
        let q_ptr = parallel::SendPtr(q_keccak.as_mut_ptr().cast::<u64>());
        let use_stream = slots * n * std::mem::size_of::<F64>() > (16 << 20);
        parallel::for_each(n_blocks, |g| {
            let stream = use_stream.then(Stream::new);
            if g < written {
                let slice = &inputs[g * BLOCK..((g + 1) * BLOCK).min(steps)];
                emit_block_lanes_avx512(DEPTH, slice, |s, w, words| unsafe {
                    let dst = q_ptr.add(s * n + g * BLOCK + 64 * w);
                    if let Some(ref st) = stream {
                        st.copy_uninit(dst, words);
                    } else {
                        std::ptr::copy_nonoverlapping(words.as_ptr(), dst, 64);
                    }
                });
            } else {
                for s in 0..slots {
                    let src = &pad[s * BLOCK..s * BLOCK + BLOCK];
                    unsafe {
                        let dst = q_ptr.add(s * n + g * BLOCK);
                        if let Some(ref st) = stream {
                            st.copy_uninit(dst, src);
                        } else {
                            std::ptr::copy_nonoverlapping(src.as_ptr(), dst, BLOCK);
                        }
                    }
                }
            }
        });
        Reduction { shape, steps }
    }
}
