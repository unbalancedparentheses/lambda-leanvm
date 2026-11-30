//! Standalone 100% `leanVM`-Compatible Turbo CPU Prover & Verification Harness.
//!
//! Compares Ethereum Foundation's unmodified `experimental_prover` (`keccak_gkr` + `pcs`)
//! side-by-side against our Turbo CPU kernels on the exact same inputs, asserting:
//!   1. `verifier::verify_keccak_batch(...) == Ok(())`
//!   2. `turbo_proof.to_bytes() == ef_proof.to_bytes()` (0 byte differences!)

use std::mem::MaybeUninit;
use std::time::Instant;

use keccak_gkr::{OutputClaim, Shape, Witness};
use pcs::stack_open::{StackClaim, open_batch_mixed_whir_stacked};
use pcs::whir::{ProverConfig, ProverData, commit, config_for_rate};
use primitives::field::F64;
use primitives::test_rng::Rng;
use primitives::transcript::ProverState;
use verifier::{INITIAL_FOLDING_FACTOR, Proof};

#[global_allocator]
static GLOBAL: allocator::Jemalloc = allocator::Jemalloc;

use leanvm_cpu_turbo::gkr_turbo::{GkrBreakdown, Scratch, prove_gkr_turbo_with_scratch};
use leanvm_cpu_turbo::pcs_turbo::{PcsWorkspace, commit_and_ood_turbo_raw, open_commitment_turbo_reusing};
use leanvm_cpu_turbo::witness_turbo::TurboWitness;

/// Persistent THP workspace reused across steady-state validator proofs (zero `mmap`/`munmap`!).
#[derive(Default)]
struct TurboWorkspace {
    extent_buf: Option<Vec<MaybeUninit<u64>>>,
    gkr_scratch: Option<Scratch>,
    pcs: PcsWorkspace,
}

const LABEL: &[u8] = b"keccak-gkr-batch";
const DEPTH: usize = 12;
const LOG_INV_RATE: usize = 1;

#[derive(Default, Clone, Copy, Debug)]
struct StageTimes {
    witness_ms: f64,
    commit_ms: f64,
    output_ms: f64,
    gkr_ms: f64,
    open_ms: f64,
    total_ms: f64,
}

fn batch_transcript(shape: Shape, log_inv_rate: usize) -> ProverState {
    let iv = verifier::Digest(primitives::hash::hash(LABEL)).words();
    let statement = [shape.n_log(), shape.depth(), log_inv_rate, 0].map(|w| w as u64);
    ProverState::new(iv, statement)
}

fn commit_stack(
    ps: &mut ProverState,
    shape: Shape,
    stack: &[F64],
    log_inv_rate: usize,
) -> (ProverData, StackClaim) {
    let (commitment, prover_data) = commit(stack, shape.stack_log(), INITIAL_FOLDING_FACTOR, log_inv_rate);
    ps.add_root(&commitment.root);
    let ood = pcs::ood::ood_sample(ps, stack, shape.stack_log());
    (prover_data, ood)
}

fn batch_instance(ps: &mut ProverState, shape: Shape) -> Vec<primitives::field::F128> {
    ps.grind(fiat_shamir::grinding_bits(shape.n_log() as u128));
    ps.sample_vec(shape.n_log())
}

fn open_commitment(
    ps: &mut ProverState,
    shape: Shape,
    stack: Vec<F64>,
    prover_data: ProverData,
    config: &ProverConfig,
    openings: keccak_gkr::Openings,
    ood: StackClaim,
) {
    let (ring, outputs) = openings.into_pcs_claims(0);
    let mut claims = Vec::with_capacity(2);
    claims.extend(outputs);
    claims.push(ood);
    open_batch_mixed_whir_stacked(ps, shape.stack_log(), stack, prover_data, config, &claims, &ring);
}

fn prove_ef_baseline(
    shape: Shape,
    inputs: &[[u64; 25]],
    config: &ProverConfig,
) -> (Proof, StageTimes) {
    let mu = shape.stack_log();
    let t_total = Instant::now();

    let t = Instant::now();
    let mut committed = primitives::uninit_vec::<F64>(1 << mu);
    let witness = Witness::generate(shape, inputs, &mut committed);
    // SAFETY: `Witness::generate` writes every word of `committed`.
    let committed = unsafe { primitives::assume_init_vec(committed) };
    let witness_ms = t.elapsed().as_secs_f64() * 1e3;

    let mut ps = batch_transcript(shape, LOG_INV_RATE);

    let t = Instant::now();
    let (prover_data, ood) = commit_stack(&mut ps, shape, &committed, LOG_INV_RATE);
    let commit_ms = t.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    let instance = batch_instance(&mut ps, shape);
    let output = OutputClaim::of_inputs(shape, inputs, instance);
    ps.add_scalars(&output.lanes);
    let output_ms = t.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    let openings = witness.prove(&mut ps, &committed, &output);
    let gkr_ms = t.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    open_commitment(&mut ps, shape, committed, prover_data, config, openings, ood);
    let open_ms = t.elapsed().as_secs_f64() * 1e3;

    let total_ms = t_total.elapsed().as_secs_f64() * 1e3;
    (
        ps.into_proof(),
        StageTimes {
            witness_ms,
            commit_ms,
            output_ms,
            gkr_ms,
            open_ms,
            total_ms,
        },
    )
}

fn prove_turbo(
    shape: Shape,
    inputs: &[[u64; 25]],
    config: &ProverConfig,
    ckpt_k: usize,
    ws: &mut TurboWorkspace,
) -> (Proof, StageTimes, GkrBreakdown) {
    let t_total = Instant::now();

    // Truncated 50-lane committed stack (`full_stack = false` -> 50 * n words instead of 64 * n!)
    let t = Instant::now();
    let (witness, committed) = TurboWitness::generate_reusing(
        shape,
        inputs,
        false,
        ckpt_k,
        &mut ws.extent_buf,
        &mut ws.pcs.stack_buf,
    );
    let witness_ms = t.elapsed().as_secs_f64() * 1e3;

    let mut ps = batch_transcript(shape, LOG_INV_RATE);

    let t = Instant::now();
    let (prover_data, ood) = commit_and_ood_turbo_raw(
        &mut ps,
        shape.stack_log(),
        &committed,
        LOG_INV_RATE,
        &mut ws.pcs.codeword_buf,
    );
    let commit_ms = t.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    let instance = batch_instance(&mut ps, shape);
    let output = witness.output_claim_from_witness(instance);
    ps.add_scalars(&output.lanes);
    let output_ms = t.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    let scratch = ws.gkr_scratch.get_or_insert_with(|| Scratch::new(shape));
    let (openings, bd) = prove_gkr_turbo_with_scratch(&witness, &mut ps, &committed, &output, scratch);
    ws.extent_buf = Some(witness.into_extent_buf());
    let gkr_ms = t.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    open_commitment_turbo_reusing(&mut ps, shape, committed, prover_data, config, openings, ood, &mut ws.pcs);
    let open_ms = t.elapsed().as_secs_f64() * 1e3;

    let total_ms = t_total.elapsed().as_secs_f64() * 1e3;
    (
        ps.into_proof(),
        StageTimes {
            witness_ms,
            commit_ms,
            output_ms,
            gkr_ms,
            open_ms,
            total_ms,
        },
        bd,
    )
}

fn verify_and_compare(n_log: usize, ef_proof: &Proof, turbo_proof: &Proof) {
    let iv = primitives::hash::hash(LABEL);
    verifier::verify_keccak_batch(&iv, n_log, DEPTH, LOG_INV_RATE, ef_proof)
        .expect("EF baseline proof must verify");
    verifier::verify_keccak_batch(&iv, n_log, DEPTH, LOG_INV_RATE, turbo_proof)
        .expect("Turbo CPU proof must verify");
    let ef_bytes = ef_proof.to_bytes();
    let turbo_bytes = turbo_proof.to_bytes();
    assert_eq!(
        ef_bytes.len(),
        turbo_bytes.len(),
        "proof length mismatch at N_LOG={n_log}"
    );
    let diff = ef_bytes
        .iter()
        .zip(turbo_bytes.iter())
        .position(|(a, b)| a != b);
    assert!(
        diff.is_none(),
        "proof byte mismatch at N_LOG={n_log} first diff byte {}",
        diff.unwrap()
    );
    println!(
        "  [PASS] N_LOG={n_log}: verified Ok(()), {} bytes, 0 byte differences!",
        turbo_bytes.len()
    );
}

fn peak_rss_gib() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<f64>().ok())
        })
        .map_or(0.0, |kb| kb / (1024.0 * 1024.0))
}

fn main() {
    leanvm_cpu_turbo::cpu_check::require_compiled_features();
    let n_log: usize = std::env::var("KECCAK_N_LOG")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(14);
    let repeat: usize = std::env::var("REPEAT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let ckpt_k: usize = std::env::var("WITNESS_K")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(if n_log >= 20 { 4 } else { 3 });
    let only = std::env::var("ONLY").ok();

    let n = 1usize << n_log;
    let shape = Shape::new(n, DEPTH);
    let mu = shape.stack_log();
    let mut rng = Rng::new(0x9E37_79B9_7F4A_7C15 ^ n as u64);
    let inputs: Vec<[u64; 25]> = (0..n)
        .map(|_| std::array::from_fn(|_| rng.next_u64()))
        .collect();
    let config = config_for_rate(mu, LOG_INV_RATE).expect("WHIR configuration");

    let persist = std::env::var("PERSIST").ok().as_deref() != Some("0");
    let mut ws = TurboWorkspace::default();

    if only.as_deref() == Some("ef") {
        let (ef_proof, ef_t0) = prove_ef_baseline(shape, &inputs, &config);
        let iv = primitives::hash::hash(LABEL);
        verifier::verify_keccak_batch(&iv, n_log, DEPTH, LOG_INV_RATE, &ef_proof).expect("EF verify");
        println!(
            "EF-ONLY cold (N_LOG={n_log}): total={:6.1} ms | witness={:5.1} commit={:5.1} output={:4.1} gkr={:5.1} open={:5.1} | PeakRSS={:.2} GiB",
            ef_t0.total_ms, ef_t0.witness_ms, ef_t0.commit_ms, ef_t0.output_ms, ef_t0.gkr_ms, ef_t0.open_ms, peak_rss_gib()
        );
        if repeat > 1 {
            let mut sum = StageTimes::default();
            let mut last_proof = None;
            for _ in 0..repeat {
                let (p, t) = prove_ef_baseline(shape, &inputs, &config);
                last_proof = Some(p);
                sum.witness_ms += t.witness_ms;
                sum.commit_ms += t.commit_ms;
                sum.output_ms += t.output_ms;
                sum.gkr_ms += t.gkr_ms;
                sum.open_ms += t.open_ms;
                sum.total_ms += t.total_ms;
            }
            verifier::verify_keccak_batch(&iv, n_log, DEPTH, LOG_INV_RATE, last_proof.as_ref().unwrap())
                .expect("EF warm proof verify");
            let r = repeat as f64;
            println!(
                "EF-ONLY warm({repeat}) (N_LOG={n_log}): total={:6.1} ms | witness={:5.1} commit={:5.1} output={:4.1} gkr={:5.1} open={:5.1} | PeakRSS={:.2} GiB",
                sum.total_ms / r, sum.witness_ms / r, sum.commit_ms / r, sum.output_ms / r, sum.gkr_ms / r, sum.open_ms / r, peak_rss_gib()
            );
        }
        return;
    }
    if only.as_deref() == Some("turbo") {
        let (turbo_proof, tb_t0, bd0) = prove_turbo(shape, &inputs, &config, ckpt_k, &mut ws);
        let iv = primitives::hash::hash(LABEL);
        verifier::verify_keccak_batch(&iv, n_log, DEPTH, LOG_INV_RATE, &turbo_proof).expect("TURBO verify");
        println!(
            "TURBO-ONLY cold (N_LOG={n_log}, K={ckpt_k}): total={:6.1} ms | witness={:5.1} commit={:5.1} output={:4.1} gkr={:5.1} open={:5.1} | PeakRSS={:.2} GiB",
            tb_t0.total_ms, tb_t0.witness_ms, tb_t0.commit_ms, tb_t0.output_ms, tb_t0.gkr_ms, tb_t0.open_ms, peak_rss_gib()
        );
        println!(
            "  TURBO GKR breakdown: outputs={:.1} product={:.1} skip={:.1} tables={:.1} tail={:.1} local={:.1} openings={:.1}",
            bd0.outputs_ms, bd0.product_ms, bd0.skip_ms, bd0.tables_ms, bd0.tail_ms, bd0.local_ms, bd0.openings_ms
        );
        if repeat > 1 {
            let mut sum = StageTimes::default();
            let mut bd_sum = GkrBreakdown::default();
            let mut last_proof = None;
            for _ in 0..repeat {
                if !persist {
                    ws = TurboWorkspace::default();
                }
                let (p, t, bd) = prove_turbo(shape, &inputs, &config, ckpt_k, &mut ws);
                last_proof = Some(p);
                sum.witness_ms += t.witness_ms;
                sum.commit_ms += t.commit_ms;
                sum.output_ms += t.output_ms;
                sum.gkr_ms += t.gkr_ms;
                sum.open_ms += t.open_ms;
                sum.total_ms += t.total_ms;
                bd_sum.outputs_ms += bd.outputs_ms;
                bd_sum.product_ms += bd.product_ms;
                bd_sum.skip_ms += bd.skip_ms;
                bd_sum.tables_ms += bd.tables_ms;
                bd_sum.tail_ms += bd.tail_ms;
                bd_sum.local_ms += bd.local_ms;
                bd_sum.openings_ms += bd.openings_ms;
            }
            verifier::verify_keccak_batch(&iv, n_log, DEPTH, LOG_INV_RATE, last_proof.as_ref().unwrap())
                .expect("TURBO warm workspace-reused proof verify");
            let r = repeat as f64;
            println!(
                "TURBO-ONLY warm({repeat}) (N_LOG={n_log}, K={ckpt_k}): total={:6.1} ms | witness={:5.1} commit={:5.1} output={:4.1} gkr={:5.1} open={:5.1} | PeakRSS={:.2} GiB",
                sum.total_ms / r, sum.witness_ms / r, sum.commit_ms / r, sum.output_ms / r, sum.gkr_ms / r, sum.open_ms / r, peak_rss_gib()
            );
            println!(
                "  TURBO GKR breakdown: outputs={:.1} product={:.1} skip={:.1} tables={:.1} tail={:.1} local={:.1} openings={:.1}",
                bd_sum.outputs_ms / r, bd_sum.product_ms / r, bd_sum.skip_ms / r, bd_sum.tables_ms / r, bd_sum.tail_ms / r, bd_sum.local_ms / r, bd_sum.openings_ms / r
            );
        }
        return;
    }

    // Warmup + correctness check
    let (ef_proof, ef_t0) = prove_ef_baseline(shape, &inputs, &config);
    if !persist {
        ws = TurboWorkspace::default();
    }
    let (turbo_proof, tb_t0, bd0) = prove_turbo(shape, &inputs, &config, ckpt_k, &mut ws);
    verify_and_compare(n_log, &ef_proof, &turbo_proof);

    if repeat == 1 {
        println!(
            "EF    (N_LOG={n_log}): total={:6.1} ms | witness={:5.1} commit={:5.1} output={:4.1} gkr={:5.1} open={:5.1}",
            ef_t0.total_ms, ef_t0.witness_ms, ef_t0.commit_ms, ef_t0.output_ms, ef_t0.gkr_ms, ef_t0.open_ms
        );
        println!(
            "TURBO (N_LOG={n_log}, K={ckpt_k}): total={:6.1} ms | witness={:5.1} commit={:5.1} output={:4.1} gkr={:5.1} open={:5.1} ({:.2}x)",
            tb_t0.total_ms, tb_t0.witness_ms, tb_t0.commit_ms, tb_t0.output_ms, tb_t0.gkr_ms, tb_t0.open_ms,
            ef_t0.total_ms / tb_t0.total_ms
        );
        println!(
            "  TURBO GKR breakdown: outputs={:.1} product={:.1} skip={:.1} tables={:.1} tail={:.1} local={:.1} openings={:.1}",
            bd0.outputs_ms, bd0.product_ms, bd0.skip_ms, bd0.tables_ms, bd0.tail_ms, bd0.local_ms, bd0.openings_ms
        );
        return;
    }

    let mut ef_sum = StageTimes::default();
    let mut tb_sum = StageTimes::default();
    let mut bd_sum = GkrBreakdown::default();
    let mut last_ef = None;
    let mut last_tb = None;
    for _ in 0..repeat {
        let (ep, ef_t) = prove_ef_baseline(shape, &inputs, &config);
        last_ef = Some(ep);
        if !persist {
            ws = TurboWorkspace::default();
        }
        let (tp, tb_t, bd) = prove_turbo(shape, &inputs, &config, ckpt_k, &mut ws);
        last_tb = Some(tp);
        ef_sum.witness_ms += ef_t.witness_ms;
        ef_sum.commit_ms += ef_t.commit_ms;
        ef_sum.output_ms += ef_t.output_ms;
        ef_sum.gkr_ms += ef_t.gkr_ms;
        ef_sum.open_ms += ef_t.open_ms;
        ef_sum.total_ms += ef_t.total_ms;

        tb_sum.witness_ms += tb_t.witness_ms;
        tb_sum.commit_ms += tb_t.commit_ms;
        tb_sum.output_ms += tb_t.output_ms;
        tb_sum.gkr_ms += tb_t.gkr_ms;
        tb_sum.open_ms += tb_t.open_ms;
        tb_sum.total_ms += tb_t.total_ms;

        bd_sum.outputs_ms += bd.outputs_ms;
        bd_sum.product_ms += bd.product_ms;
        bd_sum.skip_ms += bd.skip_ms;
        bd_sum.tables_ms += bd.tables_ms;
        bd_sum.tail_ms += bd.tail_ms;
        bd_sum.local_ms += bd.local_ms;
        bd_sum.openings_ms += bd.openings_ms;
    }
    // Verify the final warm workspace-reused proof is ALSO 0-byte-diff & valid!
    verify_and_compare(n_log, last_ef.as_ref().unwrap(), last_tb.as_ref().unwrap());
    let r = repeat as f64;
    println!(
        "\n=== Mean over {repeat} runs (N_LOG={n_log}, n={n}) ===\nEF    : total={:6.1} ms | witness={:5.1} commit={:5.1} output={:4.1} gkr={:5.1} open={:5.1}",
        ef_sum.total_ms / r, ef_sum.witness_ms / r, ef_sum.commit_ms / r, ef_sum.output_ms / r, ef_sum.gkr_ms / r, ef_sum.open_ms / r
    );
    println!(
        "TURBO : total={:6.1} ms | witness={:5.1} commit={:5.1} output={:4.1} gkr={:5.1} open={:5.1} ({:.2}x)",
        tb_sum.total_ms / r, tb_sum.witness_ms / r, tb_sum.commit_ms / r, tb_sum.output_ms / r, tb_sum.gkr_ms / r, tb_sum.open_ms / r,
        ef_sum.total_ms / tb_sum.total_ms
    );
    println!(
        "  TURBO GKR breakdown: outputs={:.1} product={:.1} skip={:.1} tables={:.1} tail={:.1} local={:.1} openings={:.1}",
        bd_sum.outputs_ms / r, bd_sum.product_ms / r, bd_sum.skip_ms / r, bd_sum.tables_ms / r, bd_sum.tail_ms / r, bd_sum.local_ms / r, bd_sum.openings_ms / r
    );
}
