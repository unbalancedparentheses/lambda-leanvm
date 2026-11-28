//! Turbo Keccak GKR bridge for `lean_vm_turbo`:
//! Uses Checkpointed `TurboWitness::from_committed` (`K=3`, 3.12× less Keccak RAM, fused AVX-512 Keccak)
//! + `prove_gkr_turbo` (512-bit L1d-tiled `products`, 22-pt `skip`, Cyclic-5 `F128` `tables`+`tail`).

use crate::transcript::ProverState;
use keccak_gkr::witness::BLOCK;
use keccak_gkr::{Openings, OutputClaim, Shape, Witness};
use leanvm_cpu_turbo::gkr_turbo::{GkrBreakdown, Scratch, prove_gkr_turbo_with_scratch};
use leanvm_cpu_turbo::witness_turbo::{TurboWitness, block_lanes_avx512};
use primitives::field::{F64, F128};
use primitives::hash::STATE_LANES;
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
    lanes: Vec<Vec<u64>>,
    steps: usize,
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
    pending: Vec<[u64; STATE_LANES]>,
    queued: Vec<(usize, Vec<[u64; STATE_LANES]>)>,
    inline: Vec<(usize, Vec<u64>)>,
    blocks: usize,
    steps: usize,
}

impl Sink {
    fn flush_pending(&mut self) {
        let block = std::mem::replace(&mut self.pending, Vec::with_capacity(BLOCK));
        self.queued.push((self.blocks, block));
        self.blocks += 1;
    }

    fn flush_queued(&mut self) {
        if self.queued.is_empty() {
            return;
        }
        let queued = std::mem::take(&mut self.queued);
        let done = parallel::map_collect(queued.len(), |i| (queued[i].0, block_lanes_avx512(DEPTH, &queued[i].1)));
        self.inline.extend(done);
    }
}

impl Steps for Sink {
    fn step(&mut self, lanes: &[u64; STATE_LANES]) {
        self.pending.push(*lanes);
        self.steps += 1;
        if self.pending.len() == BLOCK {
            self.flush_pending();
        }
    }

    fn steps(&mut self, runs: &[&[[u64; STATE_LANES]]]) {
        // Fill any partial pending block first.
        let mut run_idx = 0usize;
        let mut elem_idx = 0usize;
        while !self.pending.is_empty() && run_idx < runs.len() {
            let r = runs[run_idx];
            if elem_idx < r.len() {
                let take = (BLOCK - self.pending.len()).min(r.len() - elem_idx);
                self.pending.extend_from_slice(&r[elem_idx..elem_idx + take]);
                self.steps += take;
                elem_idx += take;
                if self.pending.len() == BLOCK {
                    self.flush_pending();
                }
            } else {
                run_idx += 1;
                elem_idx = 0;
            }
        }
        // Compute prefix sums of remaining run lengths for zero-copy parallel block indexing!
        let mut rem_slices: Vec<&[[u64; STATE_LANES]]> = Vec::with_capacity(runs.len());
        let mut offsets: Vec<usize> = Vec::with_capacity(runs.len() + 1);
        let mut total = 0usize;
        offsets.push(0);
        if run_idx < runs.len() {
            if elem_idx < runs[run_idx].len() {
                let s = &runs[run_idx][elem_idx..];
                rem_slices.push(s);
                total += s.len();
                offsets.push(total);
            }
            for &r in &runs[run_idx + 1..] {
                if !r.is_empty() {
                    rem_slices.push(r);
                    total += r.len();
                    offsets.push(total);
                }
            }
        }
        let whole = total / BLOCK;
        if whole > 0 {
            let done = parallel::map_collect(whole, |b| {
                let mut block = [[0u64; STATE_LANES]; BLOCK];
                let mut pos = b * BLOCK;
                let mut filled = 0usize;
                let mut si = offsets.partition_point(|&o| o <= pos) - 1;
                while filled < BLOCK {
                    let s = rem_slices[si];
                    let off = pos - offsets[si];
                    let take = (BLOCK - filled).min(s.len() - off);
                    block[filled..filled + take].copy_from_slice(&s[off..off + take]);
                    filled += take;
                    pos += take;
                    si += 1;
                }
                block_lanes_avx512(DEPTH, &block)
            });
            for lanes in done {
                self.inline.push((self.blocks, lanes));
                self.blocks += 1;
            }
            self.steps += whole * BLOCK;
        }
        // Copy any trailing `< BLOCK` elements into `pending`.
        let mut pos = whole * BLOCK;
        if pos < total {
            let mut si = offsets.partition_point(|&o| o <= pos) - 1;
            while pos < total {
                let s = rem_slices[si];
                let off = pos - offsets[si];
                let take = s.len() - off;
                self.pending.extend_from_slice(&s[off..]);
                self.steps += take;
                pos += take;
                si += 1;
            }
        }
    }
}

/// Zero-thread-spawn AVX-512 Keccak witness collector using the existing rayon pool!
pub(crate) fn while_executing<R>(run: impl FnOnce(&mut dyn Steps) -> R) -> (R, Blocks) {
    let mut sink = Sink {
        pending: Vec::with_capacity(BLOCK),
        queued: Vec::new(),
        inline: Vec::new(),
        blocks: 0,
        steps: 0,
    };
    let result = run(&mut sink);
    if !sink.pending.is_empty() {
        sink.flush_pending();
    }
    sink.flush_queued();
    let Sink { mut inline, steps, .. } = sink;
    inline.sort_unstable_by_key(|&(g, _)| g);
    let lanes = inline.into_iter().map(|(_, lanes)| lanes).collect();
    (result, Blocks { lanes, steps })
}

impl Blocks {
    pub(crate) fn place(self, steps: usize, q_keccak: &mut [MaybeUninit<F64>]) -> Reduction {
        assert_eq!(self.steps, steps, "the blocks are of another run");
        let shape = shape(self.steps);
        assert_eq!(
            q_keccak.len(),
            shape.slots() * shape.n(),
            "the committed states are the wrong size"
        );
        Witness::write_committed(shape, &self.lanes, q_keccak);
        Reduction { shape, steps }
    }
}
