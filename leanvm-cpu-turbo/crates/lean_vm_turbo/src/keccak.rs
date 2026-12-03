//! Turbo Keccak GKR bridge for `lean_vm_turbo`:
//! Uses Checkpointed `TurboWitness::from_committed` (`K=3`, 3.12× less Keccak RAM, fused AVX-512 Keccak)
//! + `prove_gkr_turbo` (512-bit L1d-tiled `products`, 22-pt `skip`, Cyclic-5 `F128` `tables`+`tail`).

use crate::transcript::ProverState;
use keccak_gkr::witness::BLOCK;
use keccak_gkr::{Openings, OutputClaim, Shape};
use leanvm_cpu_turbo::gkr_turbo::{GkrBreakdown, Scratch, prove_gkr_turbo_with_scratch};
use leanvm_cpu_turbo::witness_turbo::{
    TurboWitness, block_lanes_and_outputs_avx512, emit_block_lanes_and_outputs_avx512,
};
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
    chunks: Vec<Vec<[u64; STATE_LANES]>>,
    total: usize,
}

pub(crate) trait Steps {
    fn step(&mut self, lanes: &[u64; STATE_LANES]);
    fn steps(&mut self, runs: &[&[[u64; STATE_LANES]]]) {
        runs.iter().copied().flatten().for_each(|lanes| self.step(lanes));
    }
    /// Zero-copy ownership transfer of per-segment `Vec<Lanes>` chunks (`4 ms -> 0.00 ms`!).
    fn take_steps(&mut self, runs: Vec<Vec<[u64; STATE_LANES]>>) {
        let refs: Vec<&[[u64; STATE_LANES]]> = runs.iter().map(Vec::as_slice).collect();
        self.steps(&refs);
    }
}

impl<F: FnMut(&[u64; STATE_LANES])> Steps for F {
    fn step(&mut self, lanes: &[u64; STATE_LANES]) {
        self(lanes)
    }
}

struct Sink {
    chunks: Vec<Vec<[u64; STATE_LANES]>>,
    tail: Vec<[u64; STATE_LANES]>,
    total: usize,
}

impl Sink {
    fn flush_tail(&mut self) {
        if !self.tail.is_empty() {
            self.chunks.push(std::mem::take(&mut self.tail));
        }
    }
}

impl Steps for Sink {
    #[inline(always)]
    fn step(&mut self, lanes: &[u64; STATE_LANES]) {
        self.tail.push(*lanes);
        self.total += 1;
    }

    fn steps(&mut self, runs: &[&[[u64; STATE_LANES]]]) {
        self.flush_tail();
        for &r in runs {
            if !r.is_empty() {
                self.chunks.push(r.to_vec());
                self.total += r.len();
            }
        }
    }

    fn take_steps(&mut self, runs: Vec<Vec<[u64; STATE_LANES]>>) {
        self.flush_tail();
        for r in runs {
            if !r.is_empty() {
                self.total += r.len();
                self.chunks.push(r);
            }
        }
    }
}

/// Zero-copy Keccak collector: takes ownership of per-segment raw 25-lane input chunks (0 copy,
/// 0 intermediate `36 MiB` alloc!) and computes + NT-streams `q_keccak` directly in `Blocks::place`!
pub(crate) fn while_executing<R>(run: impl FnOnce(&mut dyn Steps) -> R) -> (R, Blocks) {
    let mut sink = Sink {
        chunks: Vec::new(),
        tail: Vec::new(),
        total: 0,
    };
    let result = run(&mut sink);
    sink.flush_tail();
    (
        result,
        Blocks {
            chunks: sink.chunks,
            total: sink.total,
        },
    )
}

fn empty_block_lanes_and_outputs() -> &'static (Vec<u64>, Vec<u64>) {
    static PAD: OnceLock<(Vec<u64>, Vec<u64>)> = OnceLock::new();
    PAD.get_or_init(|| block_lanes_and_outputs_avx512(DEPTH, &[]))
}

impl Blocks {
    /// Fused AVX-512 24-round Keccak -> direct NT-stream into BOTH `q_keccak` (rounds 0 & 12)
    /// AND the 25 virtual output lane columns `virt_outputs` (round 24, including padding rows!).
    /// Eliminates ~180k scalar `keccak_f` calls and 13×180k random memory loads in `KeccakTable::fill`.
    pub(crate) fn place_with_outputs(
        mut self,
        steps: usize,
        q_keccak: &mut [MaybeUninit<F64>],
        virt_outputs: &mut [&mut [MaybeUninit<F64>]],
    ) -> Reduction {
        assert_eq!(self.total, steps, "the blocks are of another run");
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
        assert_eq!(virt_outputs.len(), STATE_LANES, "expected {STATE_LANES} virtual output lanes");
        for (lane, out) in virt_outputs.iter().enumerate() {
            assert_eq!(out.len(), n, "virtual output lane {lane} has wrong length");
        }
        let (pad_slots, pad_out) = empty_block_lanes_and_outputs();
        // Prefix-sum of chunk start offsets (tiny ~34 entries) for O(log C) zero-copy slice lookup.
        let mut starts = Vec::with_capacity(self.chunks.len() + 1);
        let mut acc = 0usize;
        for c in &self.chunks {
            starts.push(acc);
            acc += c.len();
        }
        starts.push(acc);
        let chunks = &self.chunks;
        let q_ptr = parallel::SendPtr(q_keccak.as_mut_ptr().cast::<u64>());
        let out_ptrs: [parallel::SendPtr<u64>; STATE_LANES] =
            std::array::from_fn(|l| parallel::SendPtr(virt_outputs[l].as_mut_ptr().cast::<u64>()));
        let use_stream_q = slots * n * std::mem::size_of::<F64>() > (16 << 20);
        let use_stream_out = STATE_LANES * n * std::mem::size_of::<F64>() > (16 << 20);
        parallel::for_each(n_blocks, |g| {
            // SAFETY: the region is local to this task (or statement) and drops before the memory it writes is read.
            let stream_q = use_stream_q.then(|| unsafe { Stream::new() });
            // SAFETY: the region is local to this task (or statement) and drops before the memory it writes is read.
            let stream_out = use_stream_out.then(|| unsafe { Stream::new() });
            if g < written {
                let lo = g * BLOCK;
                let hi = (lo + BLOCK).min(steps);
                let ci = starts.partition_point(|&s| s <= lo) - 1;
                let emit = |slice: &[[u64; STATE_LANES]]| {
                    emit_block_lanes_and_outputs_avx512(
                        DEPTH,
                        slice,
                        |s, w, words| unsafe {
                            let dst = q_ptr.add(s * n + lo + 64 * w);
                            if let Some(ref st) = stream_q {
                                st.copy_uninit(dst, words);
                            } else {
                                std::ptr::copy_nonoverlapping(words.as_ptr(), dst, 64);
                            }
                        },
                        |lane, w, words| unsafe {
                            let dst = out_ptrs[lane].add(lo + 64 * w);
                            if let Some(ref st) = stream_out {
                                st.copy_uninit(dst, words);
                            } else {
                                std::ptr::copy_nonoverlapping(words.as_ptr(), dst, 64);
                            }
                        },
                    );
                };
                if hi <= starts[ci + 1] {
                    // Fast path (>95% of blocks): entire 512-step block lies inside one segment chunk!
                    emit(&chunks[ci][lo - starts[ci]..hi - starts[ci]]);
                } else {
                    // Rare chunk-boundary block: gather into a 100 KiB stack buffer.
                    let mut tmp = [[0u64; STATE_LANES]; BLOCK];
                    let mut pos = lo;
                    let mut out = 0usize;
                    let mut k = ci;
                    while pos < hi {
                        let c_off = pos - starts[k];
                        let take = (starts[k + 1] - pos).min(hi - pos);
                        tmp[out..out + take].copy_from_slice(&chunks[k][c_off..c_off + take]);
                        pos += take;
                        out += take;
                        k += 1;
                    }
                    emit(&tmp[..out]);
                }
            } else {
                for s in 0..slots {
                    let src = &pad_slots[s * BLOCK..s * BLOCK + BLOCK];
                    unsafe {
                        let dst = q_ptr.add(s * n + g * BLOCK);
                        if let Some(ref st) = stream_q {
                            st.copy_uninit(dst, src);
                        } else {
                            std::ptr::copy_nonoverlapping(src.as_ptr(), dst, BLOCK);
                        }
                    }
                }
                for (lane, out_ptr) in out_ptrs.iter().enumerate() {
                    let src = &pad_out[lane * BLOCK..lane * BLOCK + BLOCK];
                    unsafe {
                        let dst = out_ptr.add(g * BLOCK);
                        if let Some(ref st) = stream_out {
                            st.copy_uninit(dst, src);
                        } else {
                            std::ptr::copy_nonoverlapping(src.as_ptr(), dst, BLOCK);
                        }
                    }
                }
            }
        });
        // Drop the 32 segment Vec<Lanes> chunks cleanly.
        self.chunks.clear();
        Reduction { shape, steps }
    }
}
