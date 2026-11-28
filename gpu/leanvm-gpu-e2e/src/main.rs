//! End-to-End Byte-Identical Verification & Benchmark Harness for EF `leanVM` Portable GPU Prover!
//!
//! Runs BOTH our resident-VRAM `wgpu` GPU prover (`prove_keccak_batch_gpu`) AND EF `leanVM`'s native CPU prover
//! at `KECCAK_N_LOG=14`, `16`, and `20` (`depth=12, log_inv_rate=1`), and asserts:
//!   1. `verifier::verify_keccak_batch(&iv, n_log, depth, log_inv_rate, &gpu_proof).expect(...)` PASSES!
//!   2. `assert_eq!(gpu_proof.to_bytes(), cpu_proof.to_bytes())` — 100% BYTE-FOR-BYTE IDENTICAL PROOF!

mod gkr_gpu;
mod whir_gpu;

use std::time::Instant;

use gkr_gpu::prove_keccak_batch_gpu;
use keccak_gkr::{OutputClaim, Shape, Witness};
use leanvm_gpu::pipeline::GpuPipeline;
use pcs::whir::{commit, config_for_rate};
use primitives::field::F64;
use primitives::hash::STATE_LANES;
use primitives::transcript::ProverState;
use verifier::{INITIAL_FOLDING_FACTOR, Proof};

const LABEL: &[u8] = b"keccak-gkr-batch";

struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

struct CpuTimings {
    witness_ms: f64,
    commit_ms: f64,
    output_ms: f64,
    gkr_ms: f64,
    open_ms: f64,
    total_ms: f64,
}

/// Exact EF `leanVM` native CPU prover (mirrors `repos/leanVM/.../keccak_gkr/src/batch_bench.rs` line for line).
fn prove_keccak_batch_cpu(
    n_log: usize,
    depth: usize,
    log_inv_rate: usize,
    inputs: &[[u64; STATE_LANES]],
) -> (Proof, CpuTimings) {
    let n = 1usize << n_log;
    let shape = Shape::new(n, depth);
    let mu = shape.stack_log();
    let config = config_for_rate(mu, log_inv_rate).expect("WHIR configuration");

    let t_pass = Instant::now();
    let t = Instant::now();
    let mut committed = primitives::uninit_vec::<F64>(1 << mu);
    let witness = Witness::generate(shape, inputs, &mut committed);
    // SAFETY: `Witness::generate` writes every word of `committed`.
    let committed = unsafe { primitives::assume_init_vec(committed) };
    let witness_ms = t.elapsed().as_secs_f64() * 1e3;

    let iv = verifier::Digest(primitives::hash::hash(LABEL)).words();
    let statement = [shape.n_log(), shape.depth(), log_inv_rate, 0].map(|w| w as u64);
    let mut ps = ProverState::new(iv, statement);

    let t = Instant::now();
    let (commitment, prover_data) = commit(&committed, mu, INITIAL_FOLDING_FACTOR, log_inv_rate);
    ps.add_root(&commitment.root);
    let ood = pcs::ood::ood_sample(&mut ps, &committed, mu);
    let commit_ms = t.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    ps.grind(fiat_shamir::grinding_bits(shape.n_log() as u128));
    let instance = ps.sample_vec(shape.n_log());
    let output = OutputClaim::of_inputs(shape, inputs, instance);
    ps.add_scalars(&output.lanes);
    let output_ms = t.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    let openings = witness.prove(&mut ps, &committed, &output);
    let gkr_ms = t.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    let (ring, outputs) = openings.into_pcs_claims(0);
    let points: Vec<_> = outputs.into_iter().chain([ood]).collect();
    pcs::stack_open::open_batch_mixed_whir_stacked(&mut ps, mu, committed, prover_data, &config, &points, &ring);
    let open_ms = t.elapsed().as_secs_f64() * 1e3;

    let total_ms = t_pass.elapsed().as_secs_f64() * 1e3;
    (
        ps.into_proof(),
        CpuTimings {
            witness_ms,
            commit_ms,
            output_ms,
            gkr_ms,
            open_ms,
            total_ms,
        },
    )
}

fn run_e2e_case(pipe: &GpuPipeline, n_log: usize, depth: usize, log_inv_rate: usize, warmup: bool) {
    let n = 1usize << n_log;
    let mut rng = SplitMix64(0x9E37_79B9_7F4A_7C15 ^ n as u64);
    let inputs: Vec<[u64; STATE_LANES]> = (0..n).map(|_| std::array::from_fn(|_| rng.next_u64())).collect();
    let iv = primitives::hash::hash(LABEL);

    println!("\n==================================================================================================");
    println!("=== END-TO-END VERIFIED PROOF: KECCAK_N_LOG={n_log} ({n} perms, depth={depth}, rate=1/{}) ===", 1 << log_inv_rate);
    println!("==================================================================================================");

    if warmup {
        let _ = prove_keccak_batch_gpu(pipe, LABEL, n_log, depth, log_inv_rate, &inputs);
    }
    let (gpu_proof, gtm) = prove_keccak_batch_gpu(pipe, LABEL, n_log, depth, log_inv_rate, &inputs);

    let t_ver = Instant::now();
    verifier::verify_keccak_batch(&iv, n_log, depth, log_inv_rate, &gpu_proof)
        .expect("GPU proof MUST pass EF leanVM verifier::verify_keccak_batch!");
    let verify_ms = t_ver.elapsed().as_secs_f64() * 1e3;

    if warmup {
        let _ = prove_keccak_batch_cpu(n_log, depth, log_inv_rate, &inputs);
    }
    let (cpu_proof, ctm) = prove_keccak_batch_cpu(n_log, depth, log_inv_rate, &inputs);
    verifier::verify_keccak_batch(&iv, n_log, depth, log_inv_rate, &cpu_proof)
        .expect("CPU reference proof failed verification!");

    let gpu_bytes = gpu_proof.to_bytes();
    let cpu_bytes = cpu_proof.to_bytes();
    assert_eq!(
        gpu_bytes.len(),
        cpu_bytes.len(),
        "Proof byte length mismatch at N_LOG={n_log}: GPU={} vs CPU={}",
        gpu_bytes.len(),
        cpu_bytes.len()
    );
    if gpu_bytes != cpu_bytes {
        let first_diff = gpu_bytes.iter().zip(&cpu_bytes).position(|(a, b)| a != b).unwrap();
        let stream_diff = gpu_proof.stream.iter().zip(&cpu_proof.stream).position(|(a, b)| a != b);
        panic!(
            "Proof byte mismatch at N_LOG={n_log}: first byte diff at {first_diff} (stream diff={stream_diff:?}, stream_len={})",
            gpu_proof.stream.len()
        );
    }

    let proof_kib = gpu_bytes.len() as f64 / 1024.0;
    let merkle_kib = (gpu_bytes.len() - 16 * gpu_proof.stream.len()) as f64 / 1024.0;
    println!("  [PASS] verifier::verify_keccak_batch:  OK ({verify_ms:.2} ms)");
    println!(
        "  [PASS] GPU == CPU BYTE-FOR-BYTE EXACT: {} bytes ({proof_kib:.1} KiB, {} F128 scalars + {merkle_kib:.1} KiB Merkle)",
        gpu_bytes.len(),
        gpu_proof.stream.len()
    );

    let gkr_gpu_total = gtm.gkr_pack_ms + gtm.gkr_skip_ms + gtm.gkr_table_ms + gtm.gkr_quad_ms + gtm.gkr_fold_ms + gtm.gkr_host_local_ms + gtm.gkr_openings_ms;
    let commit_gpu_total = gtm.ntt_gpu_ms + gtm.merkle_gpu_ms + gtm.commit_readback_ood_ms;
    let wit_gpu_total = gtm.witness_upload_ms + gtm.witness_gpu_ms;

    println!("\n  --- Stage-by-Stage Breakdown (GPU Prover vs Native CPU Prover) ---");
    println!("  witness       : GPU {:7.1} ms (up={:.1}, kern={:.1})   | CPU {:7.1} ms", wit_gpu_total, gtm.witness_upload_ms, gtm.witness_gpu_ms, ctm.witness_ms);
    println!("  commit        : GPU {:7.1} ms (ntt={:.1}, merkle={:.1}, rb+ood={:.1}) | CPU {:7.1} ms", commit_gpu_total, gtm.ntt_gpu_ms, gtm.merkle_gpu_ms, gtm.commit_readback_ood_ms, ctm.commit_ms);
    println!("  output claim  : GPU {:7.1} ms                             | CPU {:7.1} ms", gtm.output_claim_ms, ctm.output_ms);
    println!("  12 GKR + open : GPU {:7.1} ms (pack={:.1}, skip={:.1}, tbl={:.1}, quad={:.1}, fold={:.1}, host={:.1}, open={:.1}) | CPU {:7.1} ms",
        gkr_gpu_total, gtm.gkr_pack_ms, gtm.gkr_skip_ms, gtm.gkr_table_ms, gtm.gkr_quad_ms, gtm.gkr_fold_ms, gtm.gkr_host_local_ms, gtm.gkr_openings_ms, ctm.gkr_ms);
    println!("  pcs opening   : GPU {:7.1} ms (L0 GPU cw+tree + WHIR)     | CPU {:7.1} ms", gtm.pcs_open_ms, ctm.open_ms);
    println!("  ------------------------------------------------------------------------------------------------");
    println!("  TOTAL PROVE   : GPU {:7.1} ms ({:>9.0} perms/s)         | CPU {:7.1} ms ({:>9.0} perms/s)",
        gtm.total_ms, (n as f64) / (gtm.total_ms * 1e-3),
        ctm.total_ms, (n as f64) / (ctm.total_ms * 1e-3));
}

fn main() {
    println!("=== EF leanVM Track 1 Milestone 6: End-to-End Verified Byte-Identical GPU Prover ===");
    let pipe = pollster::block_on(GpuPipeline::new());
    println!(
        "[GPU ] Adapter: {} (backend: {}, max LDS: {} KiB, max binding: {:.2} GiB)",
        pipe.adapter_name,
        pipe.backend,
        pipe.max_lds_bytes / 1024,
        pipe.max_storage_binding as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    if std::env::var("BENCH_ONLY_N20").is_ok() {
        let n_log = 20usize;
        let depth = 12usize;
        let log_inv_rate = 1usize;
        let n = 1usize << n_log;
        let mut rng = SplitMix64(0x9E37_79B9_7F4A_7C15 ^ n as u64);
        let inputs: Vec<[u64; STATE_LANES]> = (0..n).map(|_| std::array::from_fn(|_| rng.next_u64())).collect();
        let iv = primitives::hash::hash(LABEL);
        let (_, gtm0) = prove_keccak_batch_gpu(&pipe, LABEL, n_log, depth, log_inv_rate, &inputs);
        let (gpu_proof, gtm) = prove_keccak_batch_gpu(&pipe, LABEL, n_log, depth, log_inv_rate, &inputs);
        verifier::verify_keccak_batch(&iv, n_log, depth, log_inv_rate, &gpu_proof).expect("verify failed");
        for (tag, tm) in [("run1", &gtm0), ("run2", &gtm)] {
            let gkr = tm.gkr_pack_ms + tm.gkr_skip_ms + tm.gkr_table_ms + tm.gkr_quad_ms + tm.gkr_fold_ms + tm.gkr_host_local_ms + tm.gkr_openings_ms;
            let cm = tm.ntt_gpu_ms + tm.merkle_gpu_ms + tm.commit_readback_ood_ms;
            let wit = tm.witness_upload_ms + tm.witness_gpu_ms;
            println!("[N=20 {tag}] wit={wit:.1} (up={:.1},kern={:.1}) | cm={cm:.1} (ntt={:.1},mk={:.1},ood={:.1}) | out={:.1} | gkr={gkr:.1} (pk={:.1},sk={:.1},tb={:.1},qd={:.1},fd={:.1},hs={:.1},op={:.1}) | whir={:.1} => TOTAL={:.1} ms ({:.0} perms/s)",
                tm.witness_upload_ms, tm.witness_gpu_ms, tm.ntt_gpu_ms, tm.merkle_gpu_ms, tm.commit_readback_ood_ms,
                tm.output_claim_ms, tm.gkr_pack_ms, tm.gkr_skip_ms, tm.gkr_table_ms, tm.gkr_quad_ms, tm.gkr_fold_ms, tm.gkr_host_local_ms, tm.gkr_openings_ms,
                tm.pcs_open_ms, tm.total_ms, (n as f64) / (tm.total_ms * 1e-3));
        }
        return;
    }

    run_e2e_case(&pipe, 14, 12, 1, false);
    run_e2e_case(&pipe, 16, 12, 1, false);
    run_e2e_case(&pipe, 20, 12, 1, true);
}
