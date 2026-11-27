//! Single-Binary End-to-End `leanXMSS` Aggregation Benchmark (`prove` + `to_bytes` + `verify`).
//! ZERO projections: every wall-clock millisecond, throughput, and proof size is directly measured!

use std::time::Instant;

use rayon::prelude::*;

use keccak_warp_v1::e2e::{
    WARP_M, XmssWarpPublicInputs, prove_xmss_warp, verify_xmss_warp,
};
use keccak_warp_v1::keccak384::keccak_count;
use keccak_warp_v1::ntt::AdditiveNtt;
use keccak_warp_v1::whir_decider::SecurityLevel;
use keccak_warp_v1::xmss_direct::{
    DirectXmssPublicKey, DirectXmssSignature, VERIFY_PERMS_PER_SIG, generate_valid_lean_xmss_sig,
};

/// Build a realistic `8 × sigs_per_batch` fixture by generating `unique_pool` genuine WOTS+C
/// signatures (each ground with standard 24-round AVX-512 Keccak-f[1600]) and cycling them
/// across batches with distinct batch offsets (the prover & verifier treat EVERY signature
/// independently and check ALL `8 × sigs_per_batch × 186` standard Keccak-f[1600] perms!).
fn build_fixture(
    sigs_per_batch: usize,
    security: SecurityLevel,
    pool: &[(DirectXmssPublicKey, [u64; 4], DirectXmssSignature)],
) -> (XmssWarpPublicInputs, Vec<Vec<DirectXmssSignature>>) {
    let mut pks = Vec::with_capacity(WARP_M);
    let mut msgs = Vec::with_capacity(WARP_M);
    let mut sigs = Vec::with_capacity(WARP_M);
    for m in 0..WARP_M {
        let mut bp = Vec::with_capacity(sigs_per_batch);
        let mut bm = Vec::with_capacity(sigs_per_batch);
        let mut bs = Vec::with_capacity(sigs_per_batch);
        for s in 0..sigs_per_batch {
            let (pk, msg, sig) = &pool[(m * 37 + s) % pool.len()];
            bp.push(pk.clone());
            bm.push(*msg);
            bs.push(sig.clone());
        }
        pks.push(bp);
        msgs.push(bm);
        sigs.push(bs);
    }
    let pub_in = XmssWarpPublicInputs {
        security,
        m_batches: WARP_M,
        sigs_per_batch,
        pks,
        msgs,
    };
    (pub_in, sigs)
}

fn run_case(
    sigs_per_batch: usize,
    security: SecurityLevel,
    ntt: &AdditiveNtt,
    pool: &[(DirectXmssPublicKey, [u64; 4], DirectXmssSignature)],
) {
    let (pub_in, sigs) = build_fixture(sigs_per_batch, security, pool);
    let total_sigs = pub_in.total_sigs();
    let active_perms = total_sigs * VERIFY_PERMS_PER_SIG;
    let b = pub_in.perm_log_b();
    let mu = pub_in.mu();

    println!("================================================================================");
    println!(
        "CASE: {} x {} = {} leanXMSS sigs | {} | b={}, mu={} ({} active Keccak perms)",
        WARP_M,
        sigs_per_batch,
        total_sigs,
        security.name(),
        b,
        mu,
        active_perms
    );

    let (proof, proof_bytes, timings) =
        prove_xmss_warp(&pub_in, &sigs, ntt).expect("end-to-end prove failed");
    let sz = proof.component_bytes();
    assert_eq!(proof_bytes.len(), sz.total);

    let t_ver = Instant::now();
    let ver_res = verify_xmss_warp(&pub_in, &proof_bytes);
    let ver_dur = t_ver.elapsed();
    let ver_perms = keccak_count() - timings.total_keccak_perms;
    assert_eq!(ver_res, Ok(()), "STANDALONE VERIFICATION FAILED!");

    let prove_s = timings.total.as_secs_f64();
    let sigs_per_sec = (total_sigs as f64) / prove_s;

    println!("  [PROVE]   total = {:8.2} ms  ({:8.1} sigs/s)", prove_s * 1e3, sigs_per_sec);
    println!(
        "    - 1. Direct XMSS Witness : {:8.2} ms ({:5.1}%)",
        timings.witness_build.as_secs_f64() * 1e3,
        100.0 * timings.witness_build.as_secs_f64() / prove_s
    );
    println!(
        "    - 2. Leaf RS+Merkle (x8) : {:8.2} ms ({:5.1}%)",
        timings.leaf_commit.as_secs_f64() * 1e3,
        100.0 * timings.leaf_commit.as_secs_f64() / prove_s
    );
    println!(
        "    - 3. Keccak GKR + Wiring : {:8.2} ms ({:5.1}%)",
        timings.keccak_gkr_and_wiring.as_secs_f64() * 1e3,
        100.0 * timings.keccak_gkr_and_wiring.as_secs_f64() / prove_s
    );
    println!(
        "    - 4. WARP-8 Accumulate   : {:8.2} ms ({:5.1}%)",
        timings.warp_accumulate.as_secs_f64() * 1e3,
        100.0 * timings.warp_accumulate.as_secs_f64() / prove_s
    );
    println!(
        "    - 5. Terminal WHIR       : {:8.2} ms ({:5.1}%)",
        timings.whir_decider.as_secs_f64() * 1e3,
        100.0 * timings.whir_decider.as_secs_f64() / prove_s
    );
    println!(
        "    - 6. Proof Serialize     : {:8.2} ms ({:5.1}%)",
        timings.serialize.as_secs_f64() * 1e3,
        100.0 * timings.serialize.as_secs_f64() / prove_s
    );
    println!(
        "  [VERIFY]  total = {:8.2} ms  (standalone from raw proof_bytes, {} Keccak perms)",
        ver_dur.as_secs_f64() * 1e3,
        ver_perms
    );
    println!(
        "  [PROOF]   exact = {:8.2} KiB ({} bytes)",
        (sz.total as f64) / 1024.0,
        sz.total
    );
    println!(
        "    - Header + 8 Roots       : {:7.2} KiB ({} B)",
        (sz.header as f64) / 1024.0,
        sz.header
    );
    println!(
        "    - 8x Keccak GKR + Wiring : {:7.2} KiB ({} B)",
        (sz.circuits as f64) / 1024.0,
        sz.circuits
    );
    println!(
        "    - WARP-8 Accumulation    : {:7.2} KiB ({} B)",
        (sz.warp as f64) / 1024.0,
        sz.warp
    );
    println!(
        "    - Terminal WHIR Decider  : {:7.2} KiB ({} B)",
        (sz.whir as f64) / 1024.0,
        sz.whir
    );
}

fn main() {
    println!("Keccak-WARP-v1 End-to-End CPU Benchmark (Ryzen 9 9950X, Rayon threads = {})", rayon::current_num_threads());
    println!("Strictly standard 24-round Ethereum Keccak-f[1600] throughout (ZERO projections!)");

    // Pre-generate 64 genuine 2-layer leanXMSS signatures (real AVX-512 WOTS+C randomizer grinding!)
    let t_gen = Instant::now();
    let pool: Vec<_> = (0..64u64)
        .into_par_iter()
        .map(|i| generate_valid_lean_xmss_sig(2026_1127 + i))
        .collect();
    println!("Generated {} genuine 2-layer leanXMSS signatures in {:.1} ms", pool.len(), t_gen.elapsed().as_secs_f64() * 1e3);

    // Precompute Additive NTT table up to domain `2^20` (sufficient for `mu = 24, k0 = 6, rate = 1/4 -> block_len = 2^20`!)
    let t_ntt = Instant::now();
    let ntt = AdditiveNtt::new(22);
    println!("Initialized AdditiveNtt(22) in {:.1} ms\n", t_ntt.elapsed().as_secs_f64() * 1e3);

    let cases: &[(usize, SecurityLevel)] = &[
        (64, SecurityLevel::Qrom100),
        (64, SecurityLevel::Qrom128),
        (175, SecurityLevel::Qrom100),
        (175, SecurityLevel::Qrom128),
        (1400, SecurityLevel::Qrom100),
        (1400, SecurityLevel::Qrom128),
    ];

    for &(sigs_per_batch, sec) in cases {
        run_case(sigs_per_batch, sec, &ntt, &pool);
    }
}
