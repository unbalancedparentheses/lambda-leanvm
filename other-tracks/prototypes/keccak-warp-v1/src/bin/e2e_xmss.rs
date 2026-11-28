//! Single-Binary End-to-End `leanXMSS` Aggregation Benchmark (`prove` + `to_bytes` + `verify`)
//! Milestone 7 (PQ-Safe Phase 2) comparing side-by-side:
//!   1. M7 Fast `5a`/`5b` Unwrapped — `Binary-RS (Johnson)`
//!   2. M7 Fast `5a`/`5b` Unwrapped — `Factor-641 Binary-FRS (Capacity)`
//!   3. M7 Fast `5a`/`5b` + **Merkle-Only "WARP-then-Wrap"** (`Factor-641 Binary-FRS` outer +
//!      PQ-safe `E256` + `Keccak-384` `K`-L0 Factor-641 wrap, `+1` union-bound query margin!)
//! across `512`, `1,400`, and `11,200` `leanXMSS` signatures at BOTH 100-bit and 128-bit QROM!
//! ZERO projections: every wall-clock millisecond, throughput, verifier perm count, and exact
//! `.to_bytes().len()` proof size is directly measured with full 20-bit PoW grinding!

use std::hint::black_box;
use std::time::Instant;

use rayon::prelude::*;

use keccak_warp_v1::e2e::{
    WARP_M, XmssDirectPublicInputs, XmssWarpPublicInputs, prove_xmss_direct,
    prove_xmss_direct_wrapped, prove_xmss_warp_with_pfa, prove_xmss_warp_wrapped,
    verify_xmss_direct, verify_xmss_direct_wrapped, verify_xmss_warp, verify_xmss_warp_wrapped,
};
use keccak_warp_v1::field::{E256, E256x4};
use keccak_warp_v1::frs::{BinaryFrsPfa, FrsL0Spec};
use keccak_warp_v1::keccak384::keccak_count;
use keccak_warp_v1::ntt::AdditiveNtt;
use keccak_warp_v1::whir_decider::{L0CodeMode, SecurityLevel};
use keccak_warp_v1::xmss_direct::{
    DirectXmssPublicKey, DirectXmssSignature, VERIFY_PERMS_PER_SIG, generate_valid_lean_xmss_sig,
};

fn bench_e256_simd() {
    let mut s = 0x2026_1127_cafe_5555u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let iters = 5_000_000usize;
    let mut a = E256::from_limbs([next(), next(), next(), next()]);
    let b = E256::from_limbs([next(), next(), next(), next()]);
    let t0 = Instant::now();
    for _ in 0..iters {
        a = black_box(a * b);
    }
    let dt_scalar = t0.elapsed();

    let mut a4 = E256x4::from_array([
        E256::from_limbs([next(), next(), next(), next()]),
        E256::from_limbs([next(), next(), next(), next()]),
        E256::from_limbs([next(), next(), next(), next()]),
        E256::from_limbs([next(), next(), next(), next()]),
    ]);
    let b4 = E256x4::from_array([
        E256::from_limbs([next(), next(), next(), next()]),
        E256::from_limbs([next(), next(), next(), next()]),
        E256::from_limbs([next(), next(), next(), next()]),
        E256::from_limbs([next(), next(), next(), next()]),
    ]);
    let t1 = Instant::now();
    for _ in 0..iters {
        a4 = black_box(a4.mul(b4));
    }
    let dt_simd = t1.elapsed();
    let ns_scalar = dt_scalar.as_nanos() as f64 / iters as f64;
    let ns_simd_per_elem = dt_simd.as_nanos() as f64 / (4.0 * iters as f64);
    println!(
        "Microbench (1T): E256 scalar = {:.2} ns/mul ({:.1} Mops/s) | E256x4 AVX-512 VPCLMULQDQ = {:.2} ns/mul ({:.1} Mops/s, {:.2}x speedup!) [sink={:x}]",
        ns_scalar,
        1e3 / ns_scalar,
        ns_simd_per_elem,
        1e3 / ns_simd_per_elem,
        ns_scalar / ns_simd_per_elem,
        (a.c0.c0 ^ a4.c0[0].c0) & 0xff
    );
}

fn build_fixture(
    sigs_per_batch: usize,
    security: SecurityLevel,
    l0_mode: L0CodeMode,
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
        l0_mode,
        m_batches: WARP_M,
        sigs_per_batch,
        pks,
        msgs,
    };
    (pub_in, sigs)
}

fn run_unwrapped_case(
    sigs_per_batch: usize,
    security: SecurityLevel,
    l0_mode: L0CodeMode,
    ntt: &AdditiveNtt,
    pfa: Option<&BinaryFrsPfa>,
    pool: &[(DirectXmssPublicKey, [u64; 4], DirectXmssSignature)],
) {
    let (pub_in, sigs) = build_fixture(sigs_per_batch, security, l0_mode, pool);
    let total_sigs = pub_in.total_sigs();
    let active_perms = total_sigs * VERIFY_PERMS_PER_SIG;
    let b = pub_in.perm_log_b();
    let mu = pub_in.mu();

    println!("================================================================================");
    println!(
        "UNWRAPPED: {} x {} = {} leanXMSS sigs | {} | {} | b={}, mu={} ({} perms)",
        WARP_M,
        sigs_per_batch,
        total_sigs,
        l0_mode.name(),
        security.name(),
        b,
        mu,
        active_perms
    );
    if l0_mode == L0CodeMode::Factor641BinaryFrsCapacity {
        let frs = FrsL0Spec::for_mu(mu);
        let t_q = frs.capacity_queries(security.rbr_bits(), 20);
        println!(
            "  [FRS L0]  N={}, s={}, blocks={}, k0={}, rho={:.5}, eta={:.5}, t_FRS={} (g=20)",
            frs.n_frs, frs.s, frs.num_blocks, frs.k0, frs.rate, frs.radius, t_q
        );
    }

    let (proof, proof_bytes, timings) =
        prove_xmss_warp_with_pfa(&pub_in, &sigs, ntt, pfa).expect("end-to-end prove failed");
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
        "    - 2. Leaf Encode+Merkle  : {:8.2} ms ({:5.1}%)",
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
        "    - Batched Single GKR+Wire: {:7.2} KiB ({} B)",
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

fn run_wrapped_case(
    sigs_per_batch: usize,
    security: SecurityLevel,
    l0_mode: L0CodeMode,
    ntt: &AdditiveNtt,
    outer_pfa: Option<&BinaryFrsPfa>,
    wrap_pfa: Option<&BinaryFrsPfa>,
    pool: &[(DirectXmssPublicKey, [u64; 4], DirectXmssSignature)],
) {
    let (pub_in, sigs) = build_fixture(sigs_per_batch, security, l0_mode, pool);
    let total_sigs = pub_in.total_sigs();
    let active_perms = total_sigs * VERIFY_PERMS_PER_SIG;
    let b = pub_in.perm_log_b();
    let mu = pub_in.mu();

    println!("================================================================================");
    println!(
        "WRAPPED (+1 Q margin): {} x {} = {} leanXMSS sigs | {} | {} | b={}, mu={} ({} perms)",
        WARP_M,
        sigs_per_batch,
        total_sigs,
        l0_mode.name(),
        security.name(),
        b,
        mu,
        active_perms
    );

    let (proof, proof_bytes, timings) =
        prove_xmss_warp_wrapped(&pub_in, &sigs, ntt, outer_pfa, wrap_pfa)
            .expect("wrapped prove failed");
    let sz = proof.component_bytes();
    assert_eq!(proof_bytes.len(), sz.total);

    let t_ver = Instant::now();
    let ver_res = verify_xmss_warp_wrapped(&pub_in, &proof_bytes);
    let ver_dur = t_ver.elapsed();
    let ver_perms = keccak_count() - timings.total_keccak_perms;
    assert_eq!(ver_res, Ok(()), "STANDALONE WRAPPED VERIFICATION FAILED!");

    let prove_s = timings.total.as_secs_f64();
    let sigs_per_sec = (total_sigs as f64) / prove_s;

    println!(
        "  [WRAP]    replaced {} outer Keccak-384 siblings ({:.2} KiB!) via b_wrap={} (mu_wrap={}, K-L0 FRS +1 Q)",
        timings.outer_siblings_replaced,
        (timings.outer_siblings_replaced * 48) as f64 / 1024.0,
        timings.wrap_b,
        timings.wrap_b + 6
    );
    println!("  [PROVE]   total = {:8.2} ms  ({:8.1} sigs/s)", prove_s * 1e3, sigs_per_sec);
    println!(
        "    - 1. Direct XMSS Witness : {:8.2} ms ({:5.1}%)",
        timings.witness_build.as_secs_f64() * 1e3,
        100.0 * timings.witness_build.as_secs_f64() / prove_s
    );
    println!(
        "    - 2. Leaf Encode+Merkle  : {:8.2} ms ({:5.1}%)",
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
        "    - 5. Outer WHIR          : {:8.2} ms ({:5.1}%)",
        timings.whir_decider.as_secs_f64() * 1e3,
        100.0 * timings.whir_decider.as_secs_f64() / prove_s
    );
    println!(
        "    - 6. PQ Merkle-Wrap      : {:8.2} ms ({:5.1}%)",
        timings.merkle_wrap.as_secs_f64() * 1e3,
        100.0 * timings.merkle_wrap.as_secs_f64() / prove_s
    );
    println!(
        "    - 7. Proof Serialize     : {:8.2} ms ({:5.1}%)",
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
        "    - Batched Single GKR+Wire: {:7.2} KiB ({} B)",
        (sz.circuits as f64) / 1024.0,
        sz.circuits
    );
    println!(
        "    - WARP-8 (leaves+SC only): {:7.2} KiB ({} B)",
        (sz.warp_no_sibs as f64) / 1024.0,
        sz.warp_no_sibs
    );
    println!(
        "    - WHIR   (leaves+SC only): {:7.2} KiB ({} B)",
        (sz.whir_no_sibs as f64) / 1024.0,
        sz.whir_no_sibs
    );
    println!(
        "    - Terminal PQ MerkleWrap : {:7.2} KiB ({} B)",
        (sz.merkle_wrap as f64) / 1024.0,
        sz.merkle_wrap
    );
}

fn build_direct_fixture(
    num_sigs: usize,
    security: SecurityLevel,
    l0_mode: L0CodeMode,
    pool: &[(DirectXmssPublicKey, [u64; 4], DirectXmssSignature)],
) -> (XmssDirectPublicInputs, Vec<DirectXmssSignature>) {
    let mut pks = Vec::with_capacity(num_sigs);
    let mut msgs = Vec::with_capacity(num_sigs);
    let mut sigs = Vec::with_capacity(num_sigs);
    for s in 0..num_sigs {
        let (pk, msg, sig) = &pool[(s * 37 + (s >> 6)) % pool.len()];
        pks.push(pk.clone());
        msgs.push(*msg);
        sigs.push(sig.clone());
    }
    let pub_in = XmssDirectPublicInputs {
        security,
        l0_mode,
        pks,
        msgs,
    };
    (pub_in, sigs)
}

fn run_direct_unwrapped_case(
    num_sigs: usize,
    security: SecurityLevel,
    l0_mode: L0CodeMode,
    ntt: &AdditiveNtt,
    pfa: Option<&BinaryFrsPfa>,
    pool: &[(DirectXmssPublicKey, [u64; 4], DirectXmssSignature)],
) {
    let (pub_in, sigs) = build_direct_fixture(num_sigs, security, l0_mode, pool);
    let active_perms = num_sigs * VERIFY_PERMS_PER_SIG;
    let b = pub_in.perm_log_b();
    let mu = pub_in.mu();

    println!("================================================================================");
    println!(
        "DIRECT UNWRAPPED: {} leanXMSS sigs | {} | {} | b={}, mu={} ({} perms)",
        num_sigs,
        l0_mode.name(),
        security.name(),
        b,
        mu,
        active_perms
    );

    let (proof, proof_bytes, timings) =
        prove_xmss_direct(&pub_in, &sigs, ntt, pfa).expect("direct prove failed");
    let sz = proof.component_bytes();
    assert_eq!(proof_bytes.len(), sz.total);

    let t_ver = Instant::now();
    let ver_res = verify_xmss_direct(&pub_in, &proof_bytes);
    let ver_dur = t_ver.elapsed();
    let ver_perms = keccak_count() - timings.total_keccak_perms;
    assert_eq!(ver_res, Ok(()), "STANDALONE DIRECT VERIFICATION FAILED!");

    let prove_s = timings.total.as_secs_f64();
    let sigs_per_sec = (num_sigs as f64) / prove_s;

    println!("  [PROVE]   total = {:8.2} ms  ({:8.1} sigs/s)", prove_s * 1e3, sigs_per_sec);
    println!(
        "    - 1. Direct XMSS Witness : {:8.2} ms ({:5.1}%)",
        timings.witness_build.as_secs_f64() * 1e3,
        100.0 * timings.witness_build.as_secs_f64() / prove_s
    );
    println!(
        "    - 2. Single Leaf Commit  : {:8.2} ms ({:5.1}%)",
        timings.leaf_commit.as_secs_f64() * 1e3,
        100.0 * timings.leaf_commit.as_secs_f64() / prove_s
    );
    println!(
        "    - 3. Keccak GKR + Wiring : {:8.2} ms ({:5.1}%)",
        timings.keccak_gkr_and_wiring.as_secs_f64() * 1e3,
        100.0 * timings.keccak_gkr_and_wiring.as_secs_f64() / prove_s
    );
    println!(
        "    - 4. Combine Sumcheck    : {:8.2} ms ({:5.1}%)",
        timings.combine_sc.as_secs_f64() * 1e3,
        100.0 * timings.combine_sc.as_secs_f64() / prove_s
    );
    println!(
        "    - 5. K-L0 BEEP WHIR      : {:8.2} ms ({:5.1}%)",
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
        "    - Header + 1 Root        : {:7.2} KiB ({} B)",
        (sz.header as f64) / 1024.0,
        sz.header
    );
    println!(
        "    - Single GKR + Wiring    : {:7.2} KiB ({} B)",
        (sz.circuit as f64) / 1024.0,
        sz.circuit
    );
    println!(
        "    - Combine Sumcheck       : {:7.2} KiB ({} B)",
        (sz.combine_sc as f64) / 1024.0,
        sz.combine_sc
    );
    println!(
        "    - K-L0 BEEP WHIR Decider : {:7.2} KiB ({} B)",
        (sz.whir as f64) / 1024.0,
        sz.whir
    );
}

fn run_direct_wrapped_case(
    num_sigs: usize,
    security: SecurityLevel,
    l0_mode: L0CodeMode,
    ntt: &AdditiveNtt,
    outer_pfa: Option<&BinaryFrsPfa>,
    wrap_pfa: Option<&BinaryFrsPfa>,
    pool: &[(DirectXmssPublicKey, [u64; 4], DirectXmssSignature)],
) {
    let (pub_in, sigs) = build_direct_fixture(num_sigs, security, l0_mode, pool);
    let active_perms = num_sigs * VERIFY_PERMS_PER_SIG;
    let b = pub_in.perm_log_b();
    let mu = pub_in.mu();

    println!("================================================================================");
    println!(
        "DIRECT WRAPPED (+1 Q margin): {} leanXMSS sigs | {} | {} | b={}, mu={} ({} perms)",
        num_sigs,
        l0_mode.name(),
        security.name(),
        b,
        mu,
        active_perms
    );

    let (proof, proof_bytes, timings) =
        prove_xmss_direct_wrapped(&pub_in, &sigs, ntt, outer_pfa, wrap_pfa)
            .expect("direct wrapped prove failed");
    let sz = proof.component_bytes();
    assert_eq!(proof_bytes.len(), sz.total);

    let t_ver = Instant::now();
    let ver_res = verify_xmss_direct_wrapped(&pub_in, &proof_bytes);
    let ver_dur = t_ver.elapsed();
    let ver_perms = keccak_count() - timings.total_keccak_perms;
    assert_eq!(ver_res, Ok(()), "STANDALONE DIRECT WRAPPED VERIFICATION FAILED!");

    let prove_s = timings.total.as_secs_f64();
    let sigs_per_sec = (num_sigs as f64) / prove_s;

    println!(
        "  [WRAP]    replaced {} outer Keccak-384 siblings ({:.2} KiB!) via b_wrap={} (mu_wrap={}, K-L0 FRS +1 Q)",
        timings.outer_siblings_replaced,
        (timings.outer_siblings_replaced * 48) as f64 / 1024.0,
        timings.wrap_b,
        timings.wrap_b + 6
    );
    println!("  [PROVE]   total = {:8.2} ms  ({:8.1} sigs/s)", prove_s * 1e3, sigs_per_sec);
    println!(
        "    - 1. Direct XMSS Witness : {:8.2} ms ({:5.1}%)",
        timings.witness_build.as_secs_f64() * 1e3,
        100.0 * timings.witness_build.as_secs_f64() / prove_s
    );
    println!(
        "    - 2. Single Leaf Commit  : {:8.2} ms ({:5.1}%)",
        timings.leaf_commit.as_secs_f64() * 1e3,
        100.0 * timings.leaf_commit.as_secs_f64() / prove_s
    );
    println!(
        "    - 3. Keccak GKR + Wiring : {:8.2} ms ({:5.1}%)",
        timings.keccak_gkr_and_wiring.as_secs_f64() * 1e3,
        100.0 * timings.keccak_gkr_and_wiring.as_secs_f64() / prove_s
    );
    println!(
        "    - 4. Combine Sumcheck    : {:8.2} ms ({:5.1}%)",
        timings.combine_sc.as_secs_f64() * 1e3,
        100.0 * timings.combine_sc.as_secs_f64() / prove_s
    );
    println!(
        "    - 5. Outer K-L0 WHIR     : {:8.2} ms ({:5.1}%)",
        timings.whir_decider.as_secs_f64() * 1e3,
        100.0 * timings.whir_decider.as_secs_f64() / prove_s
    );
    println!(
        "    - 6. PQ Merkle-Wrap      : {:8.2} ms ({:5.1}%)",
        timings.merkle_wrap.as_secs_f64() * 1e3,
        100.0 * timings.merkle_wrap.as_secs_f64() / prove_s
    );
    println!(
        "    - 7. Proof Serialize     : {:8.2} ms ({:5.1}%)",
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
        "    - Header + 1 Root        : {:7.2} KiB ({} B)",
        (sz.header as f64) / 1024.0,
        sz.header
    );
    println!(
        "    - Single GKR + Wiring    : {:7.2} KiB ({} B)",
        (sz.circuit as f64) / 1024.0,
        sz.circuit
    );
    println!(
        "    - Combine Sumcheck       : {:7.2} KiB ({} B)",
        (sz.combine_sc as f64) / 1024.0,
        sz.combine_sc
    );
    println!(
        "    - Outer WHIR (no sibs)   : {:7.2} KiB ({} B)",
        (sz.whir_no_sibs as f64) / 1024.0,
        sz.whir_no_sibs
    );
    println!(
        "    - Terminal PQ MerkleWrap : {:7.2} KiB ({} B)",
        (sz.merkle_wrap as f64) / 1024.0,
        sz.merkle_wrap
    );
}

fn peak_rss_gib() -> f64 {
    #[cfg(target_os = "linux")]
    if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<f64>().ok()) {
                    return kb / (1024.0 * 1024.0);
                }
            }
        }
    }
    0.0
}

fn main() {
    let _ = rayon::ThreadPoolBuilder::new()
        .stack_size(8 * 1024 * 1024)
        .build_global();
    println!(
        "Keccak-WARP-v1 Milestone 16 End-to-End CPU Benchmark (Ryzen 9 9950X, Rayon threads = {})",
        rayon::current_num_threads()
    );
    println!(
        "M16 Full-128b-QROM E256 Turbo: Eq-Factored Wiring + SplitNovelBasis OOD/rs_wlow + Direct-SoA L0 + ky-Tiled HC2 + AVX-512 GFNI/NTT (ZERO projections!)"
    );
    bench_e256_simd();

    let t_gen = Instant::now();
    let pool: Vec<_> = (0..64u64)
        .into_par_iter()
        .map(|i| generate_valid_lean_xmss_sig(2026_1127 + i))
        .collect();
    println!(
        "Generated {} genuine 2-layer leanXMSS signatures in {:.1} ms",
        pool.len(),
        t_gen.elapsed().as_secs_f64() * 1e3
    );

    if let Ok(mode) = std::env::var("KWARP_MODE") {
        let t_ntt = Instant::now();
        let ntt = AdditiveNtt::new(24);
        let need_2m = mode.contains("wrap");
        let need_42m = mode.contains("frs") || mode.starts_with("dual_wrap");
        let pfa_2m = need_2m.then(|| FrsL0Spec::for_mu(20).build_pfa());
        let pfa_42m = need_42m.then(|| FrsL0Spec::for_mu(24).build_pfa());
        println!(
            "Initialized AdditiveNtt(24) (pfa_2m={}, pfa_42m={}) in {:.1} ms\n",
            need_2m,
            need_42m,
            t_ntt.elapsed().as_secs_f64() * 1e3
        );
        // Isolated single-case runner for exact per-mode Peak RSS (`VmHWM`) & clean Pareto timings!
        match mode.as_str() {
            // Milestone 12 Single-Commit Direct `leanXMSS` modes (`1,400` & `11,200` sigs!)
            "direct_1400_r2_100" => run_direct_unwrapped_case(1400, SecurityLevel::Qrom100, L0CodeMode::BinaryRsHalfJohnson, &ntt, None, &pool),
            "direct_1400_r2_128" => run_direct_unwrapped_case(1400, SecurityLevel::Qrom128, L0CodeMode::BinaryRsHalfJohnson, &ntt, None, &pool),
            "direct_1400_r4_wrap_100" => run_direct_wrapped_case(1400, SecurityLevel::Qrom100, L0CodeMode::BinaryRsJohnson, &ntt, None, pfa_2m.as_ref(), &pool),
            "direct_1400_r4_wrap_128" => run_direct_wrapped_case(1400, SecurityLevel::Qrom128, L0CodeMode::BinaryRsJohnson, &ntt, None, pfa_2m.as_ref(), &pool),
            "direct_1400_frs_wrap_100" => run_direct_wrapped_case(1400, SecurityLevel::Qrom100, L0CodeMode::Factor641BinaryFrsCapacity, &ntt, pfa_42m.as_ref(), pfa_2m.as_ref(), &pool),
            "direct_1400_frs_wrap_128" => run_direct_wrapped_case(1400, SecurityLevel::Qrom128, L0CodeMode::Factor641BinaryFrsCapacity, &ntt, pfa_42m.as_ref(), pfa_2m.as_ref(), &pool),
            "direct_11200_r2_100" => run_direct_unwrapped_case(11200, SecurityLevel::Qrom100, L0CodeMode::BinaryRsHalfJohnson, &ntt, None, &pool),
            "direct_11200_r2_128" => run_direct_unwrapped_case(11200, SecurityLevel::Qrom128, L0CodeMode::BinaryRsHalfJohnson, &ntt, None, &pool),
            "direct_11200_r4_100" => run_direct_unwrapped_case(11200, SecurityLevel::Qrom100, L0CodeMode::BinaryRsJohnson, &ntt, None, &pool),
            "direct_11200_r4_128" => run_direct_unwrapped_case(11200, SecurityLevel::Qrom128, L0CodeMode::BinaryRsJohnson, &ntt, None, &pool),
            "direct_11200_r4_wrap_100" => run_direct_wrapped_case(11200, SecurityLevel::Qrom100, L0CodeMode::BinaryRsJohnson, &ntt, None, pfa_2m.as_ref(), &pool),
            "direct_11200_r4_wrap_128" => run_direct_wrapped_case(11200, SecurityLevel::Qrom128, L0CodeMode::BinaryRsJohnson, &ntt, None, pfa_2m.as_ref(), &pool),
            "direct_11200_r2_wrap_100" => run_direct_wrapped_case(11200, SecurityLevel::Qrom100, L0CodeMode::BinaryRsDualRateCompact, &ntt, None, pfa_2m.as_ref(), &pool),
            "direct_11200_r2_wrap_128" => run_direct_wrapped_case(11200, SecurityLevel::Qrom128, L0CodeMode::BinaryRsDualRateCompact, &ntt, None, pfa_2m.as_ref(), &pool),
            "direct_11200_r2k6_wrap_100" => run_direct_wrapped_case(11200, SecurityLevel::Qrom100, L0CodeMode::BinaryRsHalfJohnson, &ntt, None, pfa_2m.as_ref(), &pool),
            "direct_11200_r2k6_wrap_128" => run_direct_wrapped_case(11200, SecurityLevel::Qrom128, L0CodeMode::BinaryRsHalfJohnson, &ntt, None, pfa_2m.as_ref(), &pool),
            "direct_11200_r4c_wrap_100" => run_direct_wrapped_case(11200, SecurityLevel::Qrom100, L0CodeMode::BinaryRsQuarterCompact, &ntt, None, pfa_2m.as_ref(), &pool),
            "direct_11200_r4c_wrap_128" => run_direct_wrapped_case(11200, SecurityLevel::Qrom128, L0CodeMode::BinaryRsQuarterCompact, &ntt, None, pfa_2m.as_ref(), &pool),
            // Distributed WARP-8 modes (preserved 100% intact!)
            "rs_half_100" => run_unwrapped_case(1400, SecurityLevel::Qrom100, L0CodeMode::BinaryRsHalfJohnson, &ntt, None, &pool),
            "rs_half_128" => run_unwrapped_case(1400, SecurityLevel::Qrom128, L0CodeMode::BinaryRsHalfJohnson, &ntt, None, &pool),
            "rs_q_100" => run_unwrapped_case(1400, SecurityLevel::Qrom100, L0CodeMode::BinaryRsJohnson, &ntt, None, &pool),
            "rs_q_128" => run_unwrapped_case(1400, SecurityLevel::Qrom128, L0CodeMode::BinaryRsJohnson, &ntt, None, &pool),
            "rs_q_wrap_100" => run_wrapped_case(1400, SecurityLevel::Qrom100, L0CodeMode::BinaryRsJohnson, &ntt, None, pfa_2m.as_ref(), &pool),
            "rs_q_wrap_128" => run_wrapped_case(1400, SecurityLevel::Qrom128, L0CodeMode::BinaryRsJohnson, &ntt, None, pfa_2m.as_ref(), &pool),
            "dual_wrap_100" => run_wrapped_case(1400, SecurityLevel::Qrom100, L0CodeMode::BinaryRsDualRateCompact, &ntt, None, pfa_42m.as_ref(), &pool),
            "dual_wrap_128" => run_wrapped_case(1400, SecurityLevel::Qrom128, L0CodeMode::BinaryRsDualRateCompact, &ntt, None, pfa_42m.as_ref(), &pool),
            "frs_wrap_100" => run_wrapped_case(1400, SecurityLevel::Qrom100, L0CodeMode::Factor641BinaryFrsCapacity, &ntt, pfa_42m.as_ref(), pfa_2m.as_ref(), &pool),
            "frs_wrap_128" => run_wrapped_case(1400, SecurityLevel::Qrom128, L0CodeMode::Factor641BinaryFrsCapacity, &ntt, pfa_42m.as_ref(), pfa_2m.as_ref(), &pool),
            _ => panic!("unknown KWARP_MODE={mode}"),
        }
        println!("Peak RSS (VmHWM): {:.2} GiB", peak_rss_gib());
        return;
    }

    let t_ntt = Instant::now();
    let ntt = AdditiveNtt::new(24);
    let pfa_2m = FrsL0Spec::for_mu(20).build_pfa(); // N = 2,471,055 (used for mu=17..=21 & wrap!)
    let pfa_42m = FrsL0Spec::for_mu(24).build_pfa(); // N = 42,007,935 (full Factor-641 for mu=24!)
    println!(
        "Initialized AdditiveNtt(24) + Factor-641 PFA plans (2.47M & 42.0M) in {:.1} ms\n",
        t_ntt.elapsed().as_secs_f64() * 1e3
    );

    if std::env::var_os("KWARP_QUICK").is_some() {
        run_unwrapped_case(
            1400,
            SecurityLevel::Qrom100,
            L0CodeMode::BinaryRsHalfJohnson,
            &ntt,
            None,
            &pool,
        );
        run_unwrapped_case(
            1400,
            SecurityLevel::Qrom100,
            L0CodeMode::BinaryRsJohnson,
            &ntt,
            None,
            &pool,
        );
        run_wrapped_case(
            1400,
            SecurityLevel::Qrom100,
            L0CodeMode::BinaryRsDualRateCompact,
            &ntt,
            None,
            Some(&pfa_42m),
            &pool,
        );
        run_wrapped_case(
            1400,
            SecurityLevel::Qrom100,
            L0CodeMode::BinaryRsJohnson,
            &ntt,
            None,
            Some(&pfa_2m),
            &pool,
        );
        run_wrapped_case(
            1400,
            SecurityLevel::Qrom100,
            L0CodeMode::Factor641BinaryFrsCapacity,
            &ntt,
            Some(&pfa_42m),
            Some(&pfa_2m),
            &pool,
        );
        println!("Peak RSS (VmHWM): {:.2} GiB", peak_rss_gib());
        return;
    }

    // 1. M7 Fast `5a`/`5b` Unwrapped — Binary-RS (Johnson)
    for &(sigs_per_batch, sec) in &[
        (64, SecurityLevel::Qrom100),
        (64, SecurityLevel::Qrom128),
        (175, SecurityLevel::Qrom100),
        (175, SecurityLevel::Qrom128),
        (1400, SecurityLevel::Qrom100),
        (1400, SecurityLevel::Qrom128),
    ] {
        run_unwrapped_case(
            sigs_per_batch,
            sec,
            L0CodeMode::BinaryRsJohnson,
            &ntt,
            None,
            &pool,
        );
    }

    // 2. M7 Fast `5a`/`5b` Unwrapped — Factor-641 Binary-FRS (Capacity)
    for &(sigs_per_batch, sec) in &[
        (64, SecurityLevel::Qrom100),
        (64, SecurityLevel::Qrom128),
        (175, SecurityLevel::Qrom100),
        (175, SecurityLevel::Qrom128),
        (1400, SecurityLevel::Qrom100),
        (1400, SecurityLevel::Qrom128),
    ] {
        let pfa = if sigs_per_batch >= 1400 {
            &pfa_42m
        } else {
            &pfa_2m
        };
        run_unwrapped_case(
            sigs_per_batch,
            sec,
            L0CodeMode::Factor641BinaryFrsCapacity,
            &ntt,
            Some(pfa),
            &pool,
        );
    }

    // 3. M7 Fast `5a`/`5b` + PQ-Safe Merkle-Only "WARP-then-Wrap" (`Factor-641 Binary-FRS` outer + `+1` Q margin)
    for &(sigs_per_batch, sec) in &[
        (64, SecurityLevel::Qrom100),
        (64, SecurityLevel::Qrom128),
        (175, SecurityLevel::Qrom100),
        (175, SecurityLevel::Qrom128),
        (1400, SecurityLevel::Qrom100),
        (1400, SecurityLevel::Qrom128),
    ] {
        let outer_pfa = if sigs_per_batch >= 1400 {
            &pfa_42m
        } else {
            &pfa_2m
        };
        run_wrapped_case(
            sigs_per_batch,
            sec,
            L0CodeMode::Factor641BinaryFrsCapacity,
            &ntt,
            Some(outer_pfa),
            Some(&pfa_2m),
            &pool,
        );
    }
    println!("\nPeak RSS (VmHWM): {:.2} GiB", peak_rss_gib());
}
