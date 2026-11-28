//! Turbo PCS bridge for `lean_vm_turbo`:
//! Uses THP + zero-alloc AVX-512 `LeafHasher::Staged` `ntt_turbo` and zero-alloc AVX-512
//! `WritePairsScratch` + `_mm512_permutex2var_epi64` + `F128x8` `Dense`/OOD `pcs_turbo`!

use crate::transcript::ProverState;
use leanvm_cpu_turbo::pcs_turbo::{TurboProverData, commit_and_ood_turbo_raw, open_commitment_turbo_raw};
use primitives::field::F64;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

pub use ::pcs::stack_open::{RingSwitchOpen, StackClaim};
use ::pcs::whir::{ProverConfig, config_for_rate};

pub(crate) const LOG_BATCH: usize = verifier::INITIAL_FOLDING_FACTOR;
pub use verifier::{MAX_STACKED_LOG, MIN_STACKED_LOG};

fn whir_config(mu: usize, log_inv_rate: usize) -> Arc<ProverConfig> {
    use std::collections::HashMap;
    type Cache = Mutex<HashMap<(usize, usize), Arc<ProverConfig>>>;
    static CACHE: OnceLock<Cache> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = cache.lock().unwrap_or_else(PoisonError::into_inner);
    Arc::clone(map.entry((mu, log_inv_rate)).or_insert_with(|| {
        assert!(mu >= MIN_STACKED_LOG);
        let config = config_for_rate(mu, log_inv_rate)
            .unwrap_or_else(|e| panic!("whir config for mu={mu}, log_inv_rate={log_inv_rate}: {e}"));
        Arc::new(config)
    }))
}

pub struct Committed {
    pub prover_data: TurboProverData,
    pub mu: usize,
    pub log_inv_rate: usize,
    pub ood: StackClaim,
}

pub fn commit(
    ps: &mut ProverState,
    witness: &[F64],
    shape: crate::witness::StackShape,
    log_inv_rate: usize,
) -> Committed {
    let mu = shape.mu;
    assert!(mu >= MIN_STACKED_LOG);
    assert_eq!(witness.len(), shape.committed_len());
    let (prover_data, ood) = crate::workspace::with_workspace(|ws| {
        commit_and_ood_turbo_raw(ps, mu, witness, log_inv_rate, &mut ws.pcs.codeword_buf)
    });
    Committed {
        prover_data,
        mu,
        log_inv_rate,
        ood,
    }
}

pub fn open(ps: &mut ProverState, c: Committed, q: Vec<F64>, points: &[StackClaim], ring: &RingSwitchOpen) {
    let lane_block = 1usize << (c.mu - LOG_BATCH);
    assert_eq!(q.len() % lane_block, 0, "witness must be whole committed lanes");
    assert!(q.len() <= 1usize << c.mu, "witness must fit the announced size");
    let cfg = whir_config(c.mu, c.log_inv_rate);
    let points = [points, &[c.ood]].concat();
    crate::workspace::with_workspace(|ws| {
        open_commitment_turbo_raw(ps, c.mu, q, c.prover_data, &cfg, &points, ring, &mut ws.pcs);
        // Release transient `l1_codeword_buf` and `pair_f/g` back to jemalloc between proofs!
        // `Bus` runs BEFORE `pcs::open` and frees `~994 MiB` of warm dirty extents, which `pair_f/g`
        // (`~450 MiB`) then reuses with 0 faults — and releasing `pair_f/g` after `pcs::open` hands
        // those warm pages RIGHT BACK to the next proof's `Bus`, eliminating Warm-1's `+29 ms` page
        // fault spike AND cutting Rate 1/2 Peak RSS by ~450 MiB!
        ws.pcs.l1_codeword_buf = None;
        ws.pcs.pair_f = [None, None];
        ws.pcs.pair_g = [None, None];
        if c.log_inv_rate >= 2 {
            ws.keccak_extent = None;
        }
    });
}
