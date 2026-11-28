//! THP-backed stacked witness allocation (`MADV_HUGEPAGE` on the entire VM witness stack!).

use leanvm_cpu_turbo::huge::take_or_alloc_huge;
use primitives::field::F64;
use std::mem::MaybeUninit;

#[derive(Clone, Copy, Debug)]
pub struct Placement {
    pub n_vars: usize,
    pub offset: usize,
}

impl Placement {
    pub const VIRTUAL: Placement = Placement {
        n_vars: usize::MAX,
        offset: 0,
    };

    pub(crate) fn is_virtual(&self) -> bool {
        self.n_vars == usize::MAX
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StackShape {
    pub mu: usize,
    pub n_lanes: usize,
}

impl StackShape {
    pub fn committed_len(&self) -> usize {
        assert!(self.mu >= crate::pcs::LOG_BATCH, "a stack is at least one lane block");
        self.n_lanes << (self.mu - crate::pcs::LOG_BATCH)
    }
}

pub fn placements_of(kappas: &[Option<usize>]) -> (Vec<Placement>, StackShape) {
    let committed: Vec<usize> = kappas.iter().flatten().copied().collect();
    let (offsets, placed_log) = verifier::stack_offsets(&committed);
    let mut offsets = offsets.into_iter();
    let placements = kappas
        .iter()
        .map(|k| match *k {
            Some(n_vars) => Placement {
                n_vars,
                offset: offsets.next().unwrap() as usize,
            },
            None => Placement::VIRTUAL,
        })
        .collect();
    let mu = placed_log.max(crate::pcs::MIN_STACKED_LOG);
    let placed: usize = committed.iter().map(|k| 1 << k).sum();
    let n_lanes = placed.div_ceil(1 << (mu - crate::pcs::LOG_BATCH)).max(1);
    (placements, StackShape { mu, n_lanes })
}

const FILL_CHUNK: usize = 1 << 16;

/// Allocate the stacked VM witness reusing pre-faulted THP pages from `VmWorkspace` (zero `mmap`/`munmap`!).
pub fn alloc_stack(shape: StackShape) -> Vec<MaybeUninit<F64>> {
    crate::workspace::with_workspace(|ws| take_or_alloc_huge::<F64>(&mut ws.pcs.stack_buf, shape.committed_len()))
}

pub fn split_stack<'a>(q: &'a mut [MaybeUninit<F64>], placements: &[Placement]) -> Vec<&'a mut [MaybeUninit<F64>]> {
    let mut order: Vec<usize> = (0..placements.len()).filter(|&i| !placements[i].is_virtual()).collect();
    order.sort_unstable_by_key(|&i| placements[i].offset);

    let mut windows: Vec<&mut [MaybeUninit<F64>]> = Vec::with_capacity(placements.len());
    windows.resize_with(placements.len(), || &mut []);
    let mut rest = q;
    let mut placed = 0usize;
    for &i in &order {
        assert_eq!(
            placements[i].offset, placed,
            "the stacked columns must tile from 0 with no gap"
        );
        let (window, tail) = rest.split_at_mut(1 << placements[i].n_vars);
        windows[i] = window;
        rest = tail;
        placed += 1 << placements[i].n_vars;
    }
    parallel::chunks_mut(rest, FILL_CHUNK, |_, pad| pad.fill(MaybeUninit::new(F64::ZERO)));
    windows
}
