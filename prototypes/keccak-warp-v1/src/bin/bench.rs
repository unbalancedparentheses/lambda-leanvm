//! Benchmark suite for Track 2 Milestone 3:
//! 1. Core primitive throughput: GF(2^64), GF(2^128), GF(2^256), Keccak-384.
//! 2. End-to-end Binary-Field WARP M=8 Accumulation at 100-bit & 128-bit QROM.
//! 3. Factor-641 Binary FRS Good-Thomas PFA Encoder (65K, 163K, and full 42,007,935 = 3*5*17*257*641)
//!    compared head-to-head against leanVM-style Additive NTT.

use std::hint::black_box;
use std::time::Instant;

use keccak_warp_v1::field::{E128, E256, K};
use keccak_warp_v1::frs::{BinaryFrsPfa, horner_eval_k};
use keccak_warp_v1::keccak384::{keccak_count, keccak_f1600, reset_keccak_count};
use keccak_warp_v1::ntt::AdditiveNtt;
use keccak_warp_v1::warp::{
    InputClaim, WarpParams, commit_input, decider_verify, warp_accumulate_prove,
    warp_accumulate_verify,
};

fn rng_u64(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn bench_primitives() {
    println!("==========================================================================================");
    println!("1. CORE PRIMITIVES (Single-Thread CPU, target-cpu=native)");
    println!("==========================================================================================");
    let mut s = 0x2026_1127_cafe_1234u64;
    let iters = 10_000_000usize;

    let mut ak = K(rng_u64(&mut s));
    let bk = K(rng_u64(&mut s));
    let t0 = Instant::now();
    for _ in 0..iters {
        ak = black_box(ak * bk);
    }
    let dt_k = t0.elapsed();
    println!(
        "  K = GF(2^64) mul        : {:6.2} ns/op  ({:7.1} Mops/s) [sink={:x}]",
        dt_k.as_nanos() as f64 / iters as f64,
        iters as f64 / dt_k.as_secs_f64() / 1e6,
        ak.0 & 0xff
    );

    let mut ae128 = E128::new(rng_u64(&mut s), rng_u64(&mut s));
    let be128 = E128::new(rng_u64(&mut s), rng_u64(&mut s));
    let t0 = Instant::now();
    for _ in 0..iters {
        ae128 = black_box(ae128 * be128);
    }
    let dt_128 = t0.elapsed();
    println!(
        "  E128 = GF(2^128) mul    : {:6.2} ns/op  ({:7.1} Mops/s) [sink={:x}]",
        dt_128.as_nanos() as f64 / iters as f64,
        iters as f64 / dt_128.as_secs_f64() / 1e6,
        ae128.c0 & 0xff
    );

    let mut ae256 = E256::from_limbs([rng_u64(&mut s), rng_u64(&mut s), rng_u64(&mut s), rng_u64(&mut s)]);
    let be256 = E256::from_limbs([rng_u64(&mut s), rng_u64(&mut s), rng_u64(&mut s), rng_u64(&mut s)]);
    let t0 = Instant::now();
    for _ in 0..iters {
        ae256 = black_box(ae256 * be256);
    }
    let dt_256 = t0.elapsed();
    println!(
        "  E256 = GF(2^256) mul    : {:6.2} ns/op  ({:7.1} Mops/s) [sink={:x}]",
        dt_256.as_nanos() as f64 / iters as f64,
        iters as f64 / dt_256.as_secs_f64() / 1e6,
        ae256.c0.c0 & 0xff
    );

    let k_iters = 1_000_000usize;
    let mut ks = [0u64; 25];
    ks[0] = 0x1234_5678;
    let t0 = Instant::now();
    for _ in 0..k_iters {
        keccak_f1600(black_box(&mut ks));
    }
    let dt_keccak = t0.elapsed();
    println!(
        "  Keccak-f[1600] (1T)     : {:6.1} ns/perm ({:6.2} Mperms/s) [sink={:x}]",
        dt_keccak.as_nanos() as f64 / k_iters as f64,
        k_iters as f64 / dt_keccak.as_secs_f64() / 1e6,
        ks[0] & 0xff
    );
}

fn bench_warp() {
    println!("\n==========================================================================================");
    println!("2. BINARY-FIELD WARP M=8 ACCUMULATION (GF(2^64) / GF(2^256) / Keccak-384, Multi-Thread)");
    println!("==========================================================================================");

    let configs = [
        (
            "WARP M=8, mu=18 (8x2MiB=16MiB), r=1/4, 100b QROM (t=181, g=20)",
            WarpParams {
                m_instances: 8,
                mu: 18,
                k0: 6, // 64 lanes/leaf = 512 B/leaf (exact leanVM leaf width)
                log_inv_rate: 2,
                num_queries: 181,
                query_grind_bits: 20,
            },
        ),
        (
            "WARP M=8, mu=18 (8x2MiB=16MiB), r=1/4, 128b QROM (t=238, g=20)",
            WarpParams {
                m_instances: 8,
                mu: 18,
                k0: 6,
                log_inv_rate: 2,
                num_queries: 238,
                query_grind_bits: 20,
            },
        ),
        (
            "WARP M=8, mu=20 (8x8MiB=64MiB), r=1/4, 100b QROM (t=181, g=20)",
            WarpParams {
                m_instances: 8,
                mu: 20,
                k0: 6,
                log_inv_rate: 2,
                num_queries: 181,
                query_grind_bits: 20,
            },
        ),
    ];

    let ntt = AdditiveNtt::new(18);
    let mut s = 0x5555_aaaa_2026_1127u64;

    for (label, params) in configs {
        println!("\n--- {label} ---");
        println!(
            "  Geometry: M={}, 2^{} K-elems/inst ({:.1} MiB total), {} L0 leaves/tree, {}B in-leaf / {}B acc-leaf",
            params.m_instances,
            params.mu,
            (params.m_instances * (1 << params.mu) * 8) as f64 / (1024.0 * 1024.0),
            params.block_len(),
            params.input_leaf_bytes(),
            params.acc_leaf_bytes(),
        );

        // Prepare M inputs & measure commit time + Keccak perms
        reset_keccak_count();
        let t_commit = Instant::now();
        let inputs: Vec<_> = (0..params.m_instances)
            .map(|_| {
                let witness: Vec<K> = (0..1 << params.mu).map(|_| K(rng_u64(&mut s))).collect();
                let point: Vec<E256> = (0..params.mu)
                    .map(|_| {
                        E256::from_limbs([
                            rng_u64(&mut s),
                            rng_u64(&mut s),
                            rng_u64(&mut s),
                            rng_u64(&mut s),
                        ])
                    })
                    .collect();
                commit_input(&params, &ntt, witness, point)
            })
            .collect();
        let dt_commit = t_commit.elapsed();
        let commit_perms = keccak_count();
        let claims: Vec<InputClaim> = inputs.iter().map(|i| i.claim.clone()).collect();

        // Measure WARP accumulation prover (sumcheck + ZERO-NTT codeword fold + acc Merkle + grind + openings)
        reset_keccak_count();
        let t_prove = Instant::now();
        let (proof, acc) = warp_accumulate_prove(&params, &inputs);
        let dt_prove = t_prove.elapsed();
        let prove_perms = keccak_count();

        // Measure WARP verifier
        reset_keccak_count();
        let t_verify = Instant::now();
        warp_accumulate_verify(&params, &claims, &proof).expect("WARP verify must pass!");
        let dt_verify = t_verify.elapsed();
        let verify_perms = keccak_count();

        // Verify decider on smaller mu=18 (skip expensive full re-encoding for mu=20 only if slow — actually fast!)
        let t_dec = Instant::now();
        decider_verify(&params, &ntt, &acc).expect("Decider verify must pass!");
        let dt_dec = t_dec.elapsed();

        let in_sib_sum: usize = proof.input_openings.iter().map(|o| o.siblings.len()).sum();
        let acc_sib = proof.acc_opening.siblings.len();
        let uniq_q = proof.acc_opening.leaves.len();

        println!(
            "  Commit (8 trees)  : {:7.2} ms | Keccak-384 perms: {:>10}",
            dt_commit.as_secs_f64() * 1e3,
            commit_perms
        );
        println!(
            "  WARP Accum Prove  : {:7.2} ms | Keccak-384 perms: {:>10} (incl. 2^{} PoW grind)",
            dt_prove.as_secs_f64() * 1e3,
            prove_perms,
            params.query_grind_bits
        );
        println!(
            "  WARP Accum Verify : {:7.2} ms | Keccak-384 perms: {:>10} ({} perms/child+acc)",
            dt_verify.as_secs_f64() * 1e3,
            verify_perms,
            verify_perms / (params.m_instances as u64 + 1)
        );
        println!(
            "  Decider Check     : {:7.2} ms | [PASS: zero-NTT fold matches exact RS(f_acc)]",
            dt_dec.as_secs_f64() * 1e3
        );
        println!(
            "  Accum Proof Size  : {:7.1} KiB ({} bytes) | unique queries={}, sibs={}+{}",
            proof.proof_bytes() as f64 / 1024.0,
            proof.proof_bytes(),
            uniq_q,
            in_sib_sum,
            acc_sib
        );
    }
}

fn bench_frs_pfa() {
    println!("\n==========================================================================================");
    println!("3. FACTOR-641 BINARY FRS GOOD-THOMAS PFA ENCODER (leanVM GF(2^64), Multi-Thread)");
    println!("==========================================================================================");

    let mut s = 0x7777_8888_2026_1127u64;

    // 1. Sub-product N = 65,535 (K = 16,384, rate ~1/4)
    let pfa_65k = BinaryFrsPfa::new(&[257, 5, 17, 3]);
    let msg_16k: Vec<K> = (0..16_384).map(|_| K(rng_u64(&mut s))).collect();
    let t0 = Instant::now();
    let grid_65k = pfa_65k.encode_crt_grid(&msg_16k);
    let dt_65k = t0.elapsed();
    assert_eq!(pfa_65k.eval_at_power(&grid_65k, 12345), horner_eval_k(&msg_16k, pfa_65k.gamma.pow(12345)));
    println!(
        "  PFA-65K  (N=    65,535, K=2^14=128 KiB -> 512 KiB) : {:7.2} ms | {:7.1} MiB/s (msg) | {:7.1} MiB/s (cw)",
        dt_65k.as_secs_f64() * 1e3,
        (16_384.0 * 8.0 / (1024.0 * 1024.0)) / dt_65k.as_secs_f64(),
        (65_535.0 * 8.0 / (1024.0 * 1024.0)) / dt_65k.as_secs_f64(),
    );

    // 2. Sub-product N = 163,455 (K = 32,768, rate ~1/5)
    let pfa_163k = BinaryFrsPfa::new(&[641, 5, 17, 3]);
    let msg_32k: Vec<K> = (0..32_768).map(|_| K(rng_u64(&mut s))).collect();
    let t0 = Instant::now();
    let grid_163k = pfa_163k.encode_crt_grid(&msg_32k);
    let dt_163k = t0.elapsed();
    assert_eq!(pfa_163k.eval_at_power(&grid_163k, 54321), horner_eval_k(&msg_32k, pfa_163k.gamma.pow(54321)));
    println!(
        "  PFA-163K (N=   163,455, K=2^15=256 KiB -> 1.2 MiB) : {:7.2} ms | {:7.1} MiB/s (msg) | {:7.1} MiB/s (cw)",
        dt_163k.as_secs_f64() * 1e3,
        (32_768.0 * 8.0 / (1024.0 * 1024.0)) / dt_163k.as_secs_f64(),
        (163_455.0 * 8.0 / (1024.0 * 1024.0)) / dt_163k.as_secs_f64(),
    );

    // 3. Full Factor-641 Domain N = 42,007,935 = 3*5*17*257*641 (K = 2^23 = 64 MiB -> 320.5 MiB cw!)
    let pfa_42m = BinaryFrsPfa::new(&[641, 257, 5, 17, 3]);
    let msg_8m: Vec<K> = (0..(1 << 23)).map(|_| K(rng_u64(&mut s))).collect();
    let t0 = Instant::now();
    let grid_42m = pfa_42m.encode_crt_grid(&msg_8m);
    let dt_42m = t0.elapsed();
    // Spot-check bit-exact correctness against Horner on a random point!
    let check_j = 31_415_926usize;
    let expected = horner_eval_k(&msg_8m, pfa_42m.gamma.pow(check_j as u64));
    assert_eq!(pfa_42m.eval_at_power(&grid_42m, check_j), expected, "PFA-42M bit-exact check failed!");
    println!(
        "  PFA-42M  (N=42,007,935, K=2^23= 64 MiB -> 320 MiB) : {:7.2} ms | {:7.1} MiB/s (msg) | {:7.1} MiB/s (cw) [Horner OK]",
        dt_42m.as_secs_f64() * 1e3,
        ((1u64 << 23) as f64 * 8.0 / (1024.0 * 1024.0)) / dt_42m.as_secs_f64(),
        (42_007_935.0 * 8.0 / (1024.0 * 1024.0)) / dt_42m.as_secs_f64(),
    );

    // 4. Head-to-head baseline: Additive NTT of same 64 MiB witness (64 lanes x 2^17 -> 2^19, rate 1/4 = 256 MiB)
    let ntt = AdditiveNtt::new(19);
    let t0 = Instant::now();
    let lanes = 64usize;
    let lane_len = 1 << 17;
    let mut out_lanes: Vec<Vec<K>> = vec![Vec::new(); lanes];
    std::thread::scope(|sc| {
        let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(lanes);
        let chunk = lanes.div_ceil(n_threads);
        for (t, dst_chunk) in out_lanes.chunks_mut(chunk).enumerate() {
            let start = t * chunk;
            let msg_ref = &msg_8m;
            let ntt_ref = &ntt;
            sc.spawn(move || {
                for (off, dst) in dst_chunk.iter_mut().enumerate() {
                    let row = &msg_ref[(start + off) * lane_len..(start + off + 1) * lane_len];
                    *dst = ntt_ref.encode_rs_k(row, 2);
                }
            });
        }
    });
    let dt_ntt = t0.elapsed();
    let _ = black_box(out_lanes[0][0]);
    println!(
        "  Add-NTT  (N=33,554,432, K=2^23= 64 MiB -> 256 MiB) : {:7.2} ms | {:7.1} MiB/s (msg) | {:7.1} MiB/s (cw) [ratio: {:.2}x]",
        dt_ntt.as_secs_f64() * 1e3,
        ((1u64 << 23) as f64 * 8.0 / (1024.0 * 1024.0)) / dt_ntt.as_secs_f64(),
        ((1u64 << 25) as f64 * 8.0 / (1024.0 * 1024.0)) / dt_ntt.as_secs_f64(),
        dt_42m.as_secs_f64() / dt_ntt.as_secs_f64(),
    );
}

fn main() {
    bench_primitives();
    bench_warp();
    bench_frs_pfa();
}
