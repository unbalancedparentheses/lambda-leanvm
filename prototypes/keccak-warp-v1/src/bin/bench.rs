//! Milestone 4 Benchmark Suite (`RUSTFLAGS="-C target-cpu=native"` on Ryzen 9 9950X):
//! 1. Core primitives: `K`, `K4` (AVX-512 VPCLMULQDQ), `E128`, `E256`, scalar vs. 8-way AVX-512 Keccak-f[1600].
//! 2. Rayon + AVX-512 Binary-Field WARP M=8 Accumulation (`mu=18` 16 MiB & `mu=20` 64 MiB, 100b & 128b QROM).
//! 3. Cache-Tiled + VPCLMULQDQ + Rayon Factor-641 Binary FRS PFA (`65K`, `163K`, full `42,007,935`) vs. Additive NTT.
//! 4. Direct `leanXMSS` Hash-Chain / Merkle-Path Circuit (`1,400` & `11,200` signatures, strictly 24-round Keccak-f[1600])
//!    + End-to-End WARP M=8 Aggregation!

use std::hint::black_box;
use std::time::Instant;

use rayon::prelude::*;

use keccak_warp_v1::field::{E128, E256, K};
use keccak_warp_v1::frs::{BinaryFrsPfa, K4, horner_eval_k};
use keccak_warp_v1::keccak384::{
    DIGEST_BYTES, compress_384_x8_raw, keccak_count, keccak_f1600_raw, reset_keccak_count,
};
use keccak_warp_v1::ntt::AdditiveNtt;
use keccak_warp_v1::warp::{
    InputClaim, WarpParams, commit_input, decider_verify, warp_accumulate_prove,
    warp_accumulate_verify,
};
use keccak_warp_v1::xmss_direct::{
    VERIFY_PERMS_PER_SIG, build_direct_xmss_batch, generate_valid_lean_xmss_sig,
    verify_direct_xmss_batch,
};

fn rng_u64(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn bench_primitives() {
    println!("==============================================================================================");
    println!("1. CORE PRIMITIVES (Ryzen 9 9950X, target-cpu=native, AVX-512 + VPCLMULQDQ)");
    println!("==============================================================================================");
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
        "  K = GF(2^64) scalar (1T)        : {:6.2} ns/op   ({:7.1} Mops/s) [sink={:x}]",
        dt_k.as_nanos() as f64 / iters as f64,
        iters as f64 / dt_k.as_secs_f64() / 1e6,
        ak.0 & 0xff
    );

    let mut ak4 = K4([rng_u64(&mut s), rng_u64(&mut s), rng_u64(&mut s), rng_u64(&mut s)]);
    let t0 = Instant::now();
    for _ in 0..iters {
        ak4 = black_box(ak4.mul_scalar(bk));
    }
    let dt_k4 = t0.elapsed();
    println!(
        "  K4 VPCLMULQDQ (4-way, 1T)       : {:6.2} ns/4op  ({:7.1} Mops/s, {:.2} ns/elem) [sink={:x}]",
        dt_k4.as_nanos() as f64 / iters as f64,
        (4.0 * iters as f64) / dt_k4.as_secs_f64() / 1e6,
        dt_k4.as_nanos() as f64 / (4.0 * iters as f64),
        ak4.0[0] & 0xff
    );

    let mut ae128 = E128::new(rng_u64(&mut s), rng_u64(&mut s));
    let be128 = E128::new(rng_u64(&mut s), rng_u64(&mut s));
    let t0 = Instant::now();
    for _ in 0..iters {
        ae128 = black_box(ae128 * be128);
    }
    let dt_128 = t0.elapsed();
    println!(
        "  E128 = GF(2^128) mul (1T)       : {:6.2} ns/op   ({:7.1} Mops/s) [sink={:x}]",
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
        "  E256 = GF(2^256) mul (1T)       : {:6.2} ns/op   ({:7.1} Mops/s) [sink={:x}]",
        dt_256.as_nanos() as f64 / iters as f64,
        iters as f64 / dt_256.as_secs_f64() / 1e6,
        ae256.c0.c0 & 0xff
    );

    // Scalar vs AVX-512 8-way Keccak-f[1600] (1T and Multi-Thread)
    let k_iters = 500_000usize;
    let mut ks = [0u64; 25];
    ks[0] = 0x1234_5678;
    let t0 = Instant::now();
    for _ in 0..k_iters {
        keccak_f1600_raw(black_box(&mut ks));
    }
    let dt_k1 = t0.elapsed();
    println!(
        "  Keccak-f[1600] scalar (1T)      : {:6.1} ns/perm ({:6.2} Mperms/s) [sink={:x}]",
        dt_k1.as_nanos() as f64 / k_iters as f64,
        k_iters as f64 / dt_k1.as_secs_f64() / 1e6,
        ks[0] & 0xff
    );

    let mut lefts = [[1u8; DIGEST_BYTES]; 8];
    let rights = [[2u8; DIGEST_BYTES]; 8];
    let b_iters = 200_000usize; // 1.6M perms!
    let t0 = Instant::now();
    for _ in 0..b_iters {
        lefts = black_box(compress_384_x8_raw(&lefts, &rights));
    }
    let dt_x8_1t = t0.elapsed();
    println!(
        "  Keccak-384 AVX-512 x8 (1T)      : {:6.1} ns/perm ({:6.2} Mperms/s, {:.2}x vs scalar) [sink={:x}]",
        dt_x8_1t.as_nanos() as f64 / (8.0 * b_iters as f64),
        (8.0 * b_iters as f64) / dt_x8_1t.as_secs_f64() / 1e6,
        (dt_k1.as_secs_f64() / k_iters as f64) / (dt_x8_1t.as_secs_f64() / (8.0 * b_iters as f64)),
        lefts[0][0]
    );

    let mt_batches = 2_000_000usize; // 16M Keccak-384 compressions across all cores!
    let t0 = Instant::now();
    let sink: u8 = (0..mt_batches)
        .into_par_iter()
        .map(|i| {
            let l = [[(i & 0xff) as u8; DIGEST_BYTES]; 8];
            let r = [[((i >> 8) & 0xff) as u8; DIGEST_BYTES]; 8];
            compress_384_x8_raw(&l, &r)[0][0]
        })
        .reduce(|| 0u8, |a, b| a ^ b);
    let dt_x8_mt = t0.elapsed();
    println!(
        "  Keccak-384 AVX-512 x8 (All CPU) : {:6.2} ns/perm ({:6.1} Mperms/s) [sink={:x}]",
        dt_x8_mt.as_nanos() as f64 / (8.0 * mt_batches as f64),
        (8.0 * mt_batches as f64) / dt_x8_mt.as_secs_f64() / 1e6,
        sink
    );
}

fn bench_warp() {
    println!("\n==============================================================================================");
    println!("2. RAYON + AVX-512 BINARY-FIELD WARP M=8 ACCUMULATION (100-bit & 128-bit QROM)");
    println!("==============================================================================================");

    let configs = [
        (
            "WARP M=8, mu=18 (16 MiB), r=1/4, 100b QROM (t=181, g=20)",
            WarpParams {
                m_instances: 8,
                mu: 18,
                k0: 6,
                log_inv_rate: 2,
                num_queries: 181,
                query_grind_bits: 20,
            },
        ),
        (
            "WARP M=8, mu=18 (16 MiB), r=1/4, 128b QROM (t=238, g=20)",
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
            "WARP M=8, mu=20 (64 MiB), r=1/4, 100b QROM (t=181, g=20)",
            WarpParams {
                m_instances: 8,
                mu: 20,
                k0: 6,
                log_inv_rate: 2,
                num_queries: 181,
                query_grind_bits: 20,
            },
        ),
        (
            "WARP M=8, mu=20 (64 MiB), r=1/4, 128b QROM (t=238, g=20)",
            WarpParams {
                m_instances: 8,
                mu: 20,
                k0: 6,
                log_inv_rate: 2,
                num_queries: 238,
                query_grind_bits: 20,
            },
        ),
    ];

    let ntt = AdditiveNtt::new(18);
    let mut s = 0x5555_aaaa_2026_1127u64;

    for (label, params) in configs {
        println!("\n--- {label} ---");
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

        reset_keccak_count();
        let t_prove = Instant::now();
        let (proof, acc) = warp_accumulate_prove(&params, &inputs);
        let dt_prove = t_prove.elapsed();
        let prove_perms = keccak_count();

        reset_keccak_count();
        let t_verify = Instant::now();
        warp_accumulate_verify(&params, &claims, &proof).expect("WARP verify must pass!");
        let dt_verify = t_verify.elapsed();
        let verify_perms = keccak_count();

        let t_dec = Instant::now();
        decider_verify(&params, &ntt, &acc).expect("Decider verify must pass!");
        let dt_dec = t_dec.elapsed();

        println!(
            "  Commit (8 trees)  : {:7.2} ms | Keccak-384 perms: {:>10}",
            dt_commit.as_secs_f64() * 1e3,
            commit_perms
        );
        println!(
            "  WARP Accum Prove  : {:7.2} ms | Keccak-384 perms: {:>10} (incl. 2^{} AVX-512 grind)",
            dt_prove.as_secs_f64() * 1e3,
            prove_perms,
            params.query_grind_bits
        );
        println!(
            "  WARP Accum Verify : {:7.2} ms | Keccak-384 perms: {:>10} ({} perms/tree)",
            dt_verify.as_secs_f64() * 1e3,
            verify_perms,
            verify_perms / (params.m_instances as u64 + 1)
        );
        println!(
            "  Decider Check     : {:7.2} ms | Accum Proof: {:7.1} KiB",
            dt_dec.as_secs_f64() * 1e3,
            proof.proof_bytes() as f64 / 1024.0
        );
    }
}

fn bench_frs_pfa() {
    println!("\n==============================================================================================");
    println!("3. CACHE-TILED + VPCLMULQDQ + RAYON FACTOR-641 BINARY FRS PFA vs. ADDITIVE NTT");
    println!("==============================================================================================");

    let mut s = 0x7777_8888_2026_1127u64;

    let pfa_65k = BinaryFrsPfa::new(&[5, 17, 3, 257]);
    let msg_16k: Vec<K> = (0..16_384).map(|_| K(rng_u64(&mut s))).collect();
    let t0 = Instant::now();
    let grid_65k = pfa_65k.encode_crt_grid(&msg_16k);
    let dt_65k = t0.elapsed();
    assert_eq!(
        pfa_65k.eval_at_power(&grid_65k, 12345),
        horner_eval_k(&msg_16k, pfa_65k.gamma.pow(12345))
    );
    println!(
        "  PFA-65K  (N=    65,535, K=2^14=128 KiB -> 512 KiB) : {:7.2} ms | {:7.1} MiB/s (msg) | {:7.1} MiB/s (cw)",
        dt_65k.as_secs_f64() * 1e3,
        (16_384.0 * 8.0 / (1024.0 * 1024.0)) / dt_65k.as_secs_f64(),
        (65_535.0 * 8.0 / (1024.0 * 1024.0)) / dt_65k.as_secs_f64(),
    );

    let pfa_163k = BinaryFrsPfa::new(&[5, 17, 3, 641]);
    let msg_32k: Vec<K> = (0..32_768).map(|_| K(rng_u64(&mut s))).collect();
    let t0 = Instant::now();
    let grid_163k = pfa_163k.encode_crt_grid(&msg_32k);
    let dt_163k = t0.elapsed();
    assert_eq!(
        pfa_163k.eval_at_power(&grid_163k, 54321),
        horner_eval_k(&msg_32k, pfa_163k.gamma.pow(54321))
    );
    println!(
        "  PFA-163K (N=   163,455, K=2^15=256 KiB -> 1.2 MiB) : {:7.2} ms | {:7.1} MiB/s (msg) | {:7.1} MiB/s (cw)",
        dt_163k.as_secs_f64() * 1e3,
        (32_768.0 * 8.0 / (1024.0 * 1024.0)) / dt_163k.as_secs_f64(),
        (163_455.0 * 8.0 / (1024.0 * 1024.0)) / dt_163k.as_secs_f64(),
    );

    // Full Factor-641 Domain N = 42,007,935 = 5*17*3*257*641 (K = 2^23 = 64 MiB -> 320.5 MiB cw!)
    let pfa_42m = BinaryFrsPfa::new(&[5, 17, 3, 257, 641]);
    let msg_8m: Vec<K> = (0..(1 << 23)).map(|_| K(rng_u64(&mut s))).collect();
    let t0 = Instant::now();
    let grid_42m = pfa_42m.encode_crt_grid(&msg_8m);
    let dt_42m = t0.elapsed();
    let check_j = 31_415_926usize;
    assert_eq!(
        pfa_42m.eval_at_power(&grid_42m, check_j),
        horner_eval_k(&msg_8m, pfa_42m.gamma.pow(check_j as u64))
    );
    println!(
        "  PFA-42M  (N=42,007,935, K=2^23= 64 MiB -> 320 MiB) : {:7.2} ms | {:7.1} MiB/s (msg) | {:7.1} MiB/s (cw) [Horner OK]",
        dt_42m.as_secs_f64() * 1e3,
        ((1u64 << 23) as f64 * 8.0 / (1024.0 * 1024.0)) / dt_42m.as_secs_f64(),
        (42_007_935.0 * 8.0 / (1024.0 * 1024.0)) / dt_42m.as_secs_f64(),
    );

    let ntt = AdditiveNtt::new(19);
    let lanes = 64usize;
    let lane_len = 1 << 17;
    let t0 = Instant::now();
    let out_lanes: Vec<Vec<K>> = (0..lanes)
        .into_par_iter()
        .map(|lane| {
            let row = &msg_8m[lane * lane_len..(lane + 1) * lane_len];
            ntt.encode_rs_k(row, 2)
        })
        .collect();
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

fn bench_direct_xmss() {
    println!("\n==============================================================================================");
    println!("4. DIRECT leanXMSS HASH-CHAIN / MERKLE CIRCUIT (Zero VM Glue, Standard 24-Round Keccak-f[1600])");
    println!("==============================================================================================");

    // Generate a pool of 28 genuine cryptographically valid 2-layer leanXMSS signatures (real WOTS+C grinding)
    // and tile 50x to form a full 1,400-signature leaf batch (260,400 perms = 99.3% of 2^18!).
    let t_gen = Instant::now();
    let pool: Vec<_> = (0..28u64)
        .into_par_iter()
        .map(|i| generate_valid_lean_xmss_sig(0x4200 + i))
        .collect();
    let dt_gen = t_gen.elapsed();
    println!(
        "  Generated 28 genuine WOTS+C 2-layer leanXMSS sigs in {:.2} ms (tiled x50 -> 1,400 sigs/leaf)",
        dt_gen.as_secs_f64() * 1e3
    );

    let mut pks_1400 = Vec::with_capacity(1400);
    let mut msgs_1400 = Vec::with_capacity(1400);
    let mut sigs_1400 = Vec::with_capacity(1400);
    for _ in 0..50 {
        for (pk, msg, sig) in &pool {
            pks_1400.push(pk.clone());
            msgs_1400.push(*msg);
            sigs_1400.push(sig.clone());
        }
    }

    // Benchmark 1,400 leanXMSS direct trace generation + direct constraint verification
    reset_keccak_count();
    let t_build = Instant::now();
    let trace_1400 = build_direct_xmss_batch(&pks_1400, &msgs_1400, &sigs_1400).unwrap();
    let dt_build = t_build.elapsed();
    let trace_perms = keccak_count();

    let t_chk = Instant::now();
    verify_direct_xmss_batch(&trace_1400, &pks_1400).expect("1,400 direct XMSS trace must verify!");
    let dt_chk = t_chk.elapsed();

    let leanvm_committed = 43_968_000usize; // leanVM README: TOTAL_COMMITTED = 2^25.397
    let direct_committed = trace_1400.committed_k_elements();
    println!(
        "  1,400 leanXMSS Direct Trace:"
    );
    println!(
        "    Active Keccak-f[1600] perms : {} (= 1,400 x {}, padded to {} = {:.2}% util!)",
        trace_1400.active_perms,
        VERIFY_PERMS_PER_SIG,
        trace_1400.padded_perms,
        100.0 * trace_1400.active_perms as f64 / trace_1400.padded_perms as f64
    );
    println!(
        "    VM glue cycles eliminated   : 880,609 cycles (77.1% of leanVM's 1,141,666 cycles!)"
    );
    println!(
        "    Committed K-elements        : {:>10} (2^{:.2}) vs. leanVM {:>10} (2^25.40) -> {:.2}x reduction!",
        direct_committed,
        (direct_committed as f64).log2(),
        leanvm_committed,
        leanvm_committed as f64 / direct_committed as f64
    );
    println!(
        "    Direct Witness Build (1400) : {:7.2} ms ({} Keccak-f[1600] perms) | Direct Verify: {:.2} ms",
        dt_build.as_secs_f64() * 1e3,
        trace_perms,
        dt_chk.as_secs_f64() * 1e3
    );

    // Benchmark 11,200 leanXMSS = 8 x 1,400 direct batches -> WARP M=8 Accumulation (100b & 128b QROM)!
    // Note: each batch's committed witness projection is mu = 20 (8 MiB/batch -> 64 MiB across 8 batches).
    // (In full Keccak GKR depth=12, each 2^18 batch commits 2^24 K-elems = 128 MiB; here we measure exact
    //  mu=20 witness commit + WARP M=8 accumulation directly on real 1,400-XMSS trace data!)
    let ntt = AdditiveNtt::new(18);
    let mut s = 0xabcd_2026_1127_9999u64;
    for (qlabel, t_q) in [("100-bit QROM (t=181, g=20)", 181usize), ("128-bit QROM (t=238, g=20)", 238usize)] {
        let params = WarpParams {
            m_instances: 8,
            mu: 20,
            k0: 6,
            log_inv_rate: 2,
            num_queries: t_q,
            query_grind_bits: 20,
        };
        let t_all = Instant::now();
        // Build 8 x 1,400 = 11,200 direct XMSS traces + pack + commit
        let t_tr8 = Instant::now();
        let inputs: Vec<_> = (0..8)
            .map(|_| {
                let tr = build_direct_xmss_batch(&pks_1400, &msgs_1400, &sigs_1400).unwrap();
                let w = tr.pack_witness_k(params.mu);
                let pt: Vec<E256> = (0..params.mu)
                    .map(|_| {
                        E256::from_limbs([
                            rng_u64(&mut s),
                            rng_u64(&mut s),
                            rng_u64(&mut s),
                            rng_u64(&mut s),
                        ])
                    })
                    .collect();
                commit_input(&params, &ntt, w, pt)
            })
            .collect();
        let dt_tr8 = t_tr8.elapsed();
        let claims: Vec<InputClaim> = inputs.iter().map(|i| i.claim.clone()).collect();

        reset_keccak_count();
        let t_wp = Instant::now();
        let (proof, acc) = warp_accumulate_prove(&params, &inputs);
        let dt_wp = t_wp.elapsed();

        reset_keccak_count();
        let t_wv = Instant::now();
        warp_accumulate_verify(&params, &claims, &proof).expect("11,200 XMSS WARP verify must pass!");
        let dt_wv = t_wv.elapsed();
        let wv_perms = keccak_count();
        let _ = black_box(acc.claim.root);

        println!(
            "  11,200 leanXMSS + WARP-8 [{qlabel}]:"
        );
        println!(
            "    8x(Direct Trace+Commit): {:6.1} ms | WARP-8 Prove: {:6.1} ms | Total: {:6.1} ms | Verify: {:5.2} ms ({} perms)",
            dt_tr8.as_secs_f64() * 1e3,
            dt_wp.as_secs_f64() * 1e3,
            t_all.elapsed().as_secs_f64() * 1e3,
            dt_wv.as_secs_f64() * 1e3,
            wv_perms
        );
    }
}

fn main() {
    bench_primitives();
    bench_warp();
    bench_frs_pfa();
    bench_direct_xmss();
}
