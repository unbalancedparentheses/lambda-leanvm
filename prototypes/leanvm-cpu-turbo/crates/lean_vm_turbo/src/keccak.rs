//! Turbo Keccak GKR bridge for `lean_vm_turbo`:
//! Uses Checkpointed `TurboWitness::from_committed` (`K=3`, 3.12× less Keccak RAM, fused AVX-512 Keccak)
//! + `prove_gkr_turbo` (512-bit L1d-tiled `products`, 22-pt `skip`, Cyclic-5 `F128` `tables`+`tail`).

use crate::transcript::ProverState;
use keccak_gkr::witness::{BLOCK, block_lanes};
use keccak_gkr::{Openings, OutputClaim, Shape, Witness};
use leanvm_cpu_turbo::gkr_turbo::{GkrBreakdown, Scratch, prove_gkr_turbo_with_scratch};
use leanvm_cpu_turbo::witness_turbo::TurboWitness;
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

type Job = (usize, Vec<[u64; STATE_LANES]>);

struct Sink<'a> {
    jobs: Option<&'a std::sync::mpsc::Sender<Job>>,
    pending: Vec<[u64; STATE_LANES]>,
    inline: Vec<(usize, Vec<u64>)>,
    blocks: usize,
    steps: usize,
}

impl Sink<'_> {
    fn dispatch(&mut self) {
        let block = std::mem::replace(&mut self.pending, Vec::with_capacity(BLOCK));
        match self.jobs {
            Some(jobs) => jobs.send((self.blocks, block)).expect("the workers outlive the run"),
            None => self.inline.push((self.blocks, block_lanes(DEPTH, &block))),
        }
        self.blocks += 1;
    }
}

impl Steps for Sink<'_> {
    fn step(&mut self, lanes: &[u64; STATE_LANES]) {
        self.pending.push(*lanes);
        self.steps += 1;
        if self.pending.len() == BLOCK {
            self.dispatch();
        }
    }

    fn steps(&mut self, runs: &[&[[u64; STATE_LANES]]]) {
        let mut all = runs.iter().copied().flatten();
        while !self.pending.is_empty()
            && let Some(lanes) = all.next()
        {
            self.step(lanes);
        }
        let rest: Vec<_> = all.collect();
        let whole = rest.len() / BLOCK;
        let done = parallel::map_collect(whole, |b| {
            let block: Vec<_> = rest[b * BLOCK..(b + 1) * BLOCK].iter().map(|&&lanes| lanes).collect();
            block_lanes(DEPTH, &block)
        });
        for lanes in done {
            self.inline.push((self.blocks, lanes));
            self.blocks += 1;
        }
        self.steps += whole * BLOCK;
        rest[whole * BLOCK..].iter().for_each(|lanes| self.step(lanes));
    }
}

pub(crate) fn while_executing<R>(run: impl FnOnce(&mut dyn Steps) -> R) -> (R, Blocks) {
    let (jobs, queue) = std::sync::mpsc::channel::<Job>();
    let queue = std::sync::Mutex::new(queue);
    let workers = parallel::num_threads() / 2;
    let (result, lanes, steps) = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let job = queue.lock().expect("a worker panicked").recv();
                        let Ok((g, steps)) = job else { break };
                        done.push((g, block_lanes(DEPTH, &steps)));
                    }
                    done
                })
            })
            .collect();
        let mut sink = Sink {
            jobs: (workers > 0).then_some(&jobs),
            pending: Vec::with_capacity(BLOCK),
            inline: Vec::new(),
            blocks: 0,
            steps: 0,
        };
        let result = run(&mut sink);
        sink.jobs = None;
        if !sink.pending.is_empty() {
            sink.dispatch();
        }
        let Sink { inline, steps, .. } = sink;
        drop(jobs);
        let mut lanes = inline;
        for handle in handles {
            lanes.extend(handle.join().expect("a witness worker panicked"));
        }
        lanes.sort_unstable_by_key(|&(g, _)| g);
        let lanes = lanes.into_iter().map(|(_, lanes)| lanes).collect();
        (result, lanes, steps)
    });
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
