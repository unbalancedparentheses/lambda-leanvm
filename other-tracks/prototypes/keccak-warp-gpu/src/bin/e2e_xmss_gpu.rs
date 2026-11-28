//! End-to-End Verified Single-Commit Direct `leanXMSS` GPU Prover (`Keccak-WARP-v1` M3):
//!   - Portable `wgpu` on AMD Radeon RX 9060 XT (16 GB VRAM, Vulkan 1.4 / RADV)
//!   - Full **128-bit Post-Quantum QROM** (`E256 = GF(2^256)`, standard 24-rd `Keccak-384`,
//!     Rate-1/2 `BinaryRsHalfJohnson`, `BEEP m=2` ZERO MCA, full 20-bit PoW grinding!)
//!   - Generates REAL serialized `keccak_warp_v1::e2e::XmssDirectProof` (`KDIR02\0\0`)
//!   - Verified 100% end-to-end by UNMODIFIED `keccak_warp_v1::e2e::verify_xmss_direct(&pub_in, &bytes)`
//!     + 5 negative 1-bit tamper rejection tests (ZERO projections, ZERO mock verification!).

use std::time::Instant;

use rayon::prelude::*;

use keccak_warp_gpu::direct_gpu::{
    DirectGpuWorkspace, ExecMode, prove_xmss_direct_gpu_mode, verify_direct_r2_commit_bit_exact,
};
use keccak_warp_gpu::gpu::KeccakWarpGpu;
use keccak_warp_gpu::hc2_gpu::Hc2GpuEngine;

use keccak_warp_v1::e2e::{XmssDirectProof, XmssDirectPublicInputs, verify_xmss_direct};
use keccak_warp_v1::field::E256;
use keccak_warp_v1::keccak_gkr_hc2::ScratchE256;
use keccak_warp_v1::ntt::AdditiveNtt;
use keccak_warp_v1::whir_decider::{L0CodeMode, SecurityLevel};
use keccak_warp_v1::xmss_direct::{
    DirectXmssPublicKey, DirectXmssSignature, VERIFY_PERMS_PER_SIG, generate_valid_lean_xmss_sig,
};

fn make_xmss_inputs(
    num_sigs: usize,
    security: SecurityLevel,
) -> (XmssDirectPublicInputs, Vec<DirectXmssSignature>) {
    let generated: Vec<(DirectXmssPublicKey, [u64; 4], DirectXmssSignature)> = (0..num_sigs)
        .into_par_iter()
        .map(|i| generate_valid_lean_xmss_sig(0x2026_1128_0000_0001u64.wrapping_add(i as u64 * 17)))
        .collect();
    let mut pks = Vec::with_capacity(num_sigs);
    let mut msgs = Vec::with_capacity(num_sigs);
    let mut sigs = Vec::with_capacity(num_sigs);
    for (pk, msg, sig) in generated {
        pks.push(pk);
        msgs.push(msg);
        sigs.push(sig);
    }
    let pub_in = XmssDirectPublicInputs {
        security,
        l0_mode: L0CodeMode::BinaryRsHalfJohnson,
        pks,
        msgs,
    };
    (pub_in, sigs)
}

fn run_negative_tamper_tests(pub_in: &XmssDirectPublicInputs, proof: &XmssDirectProof) {
    // 1. Flip 1 bit in GKR layer 0 g_poly
    let mut bad1 = proof.clone();
    bad1.circuit.gkr.layers[0].g_poly[0] += E256::ONE;
    assert!(
        verify_xmss_direct(pub_in, &bad1.to_bytes()).is_err(),
        "TAMPER 1 (GKR g_poly) MUST FAIL!"
    );

    // 2. Flip 1 bit in XMSS wiring zerocheck message
    let mut bad2 = proof.clone();
    bad2.circuit.wiring.wire_sc[0].g0 += E256::ONE;
    assert!(
        verify_xmss_direct(pub_in, &bad2.to_bytes()).is_err(),
        "TAMPER 2 (XMSS wiring wire_sc) MUST FAIL!"
    );

    // 3. Flip 1 bit in WHIR L0 fold message
    let mut bad3 = proof.clone();
    bad3.whir_proof.intermediate[0].fold_msgs[0].u0 += E256::ONE;
    assert!(
        verify_xmss_direct(pub_in, &bad3.to_bytes()).is_err(),
        "TAMPER 3 (WHIR L0 fold_msg) MUST FAIL!"
    );

    // 4. Flip 1 bit in WHIR L0 opened K-leaf bytes
    let mut bad4 = proof.clone();
    bad4.whir_proof.intermediate[0].opening.leaves[0].1[0] ^= 0x01;
    assert!(
        verify_xmss_direct(pub_in, &bad4.to_bytes()).is_err(),
        "TAMPER 4 (WHIR L0 opened leaf) MUST FAIL!"
    );

    // 5. Flip 1 bit in WHIR L0 Merkle sibling digest
    let mut bad5 = proof.clone();
    bad5.whir_proof.intermediate[0].opening.siblings[0][0] ^= 0x01;
    assert!(
        verify_xmss_direct(pub_in, &bad5.to_bytes()).is_err(),
        "TAMPER 5 (WHIR L0 Merkle sibling) MUST FAIL!"
    );
}

fn run_direct_case(
    gpu: &KeccakWarpGpu,
    hc2: &Hc2GpuEngine,
    ntt: &AdditiveNtt,
    num_sigs: usize,
    security: SecurityLevel,
) {
    let t_gen = Instant::now();
    let (pub_in, sigs) = make_xmss_inputs(num_sigs, security);
    let b = pub_in.perm_log_b();
    let active_perms = num_sigs * VERIFY_PERMS_PER_SIG;
    let padded_perms = 1usize << b;
    println!(
        "\n================================================================================\n\
         Direct Rate-1/2 GPU E2E: {num_sigs} leanXMSS sigs ({active_perms} active / {padded_perms} padded 24-rd Keccaks, b={b}, mu={})\n\
         Security: {} | Mode: {}\n\
         (Generated {num_sigs} real 2-layer leanXMSS sigs in {:.1} ms)\n\
         ================================================================================",
        pub_in.mu(),
        security.name(),
        pub_in.l0_mode.name(),
        t_gen.elapsed().as_secs_f64() * 1e3,
    );

    let t_ws = Instant::now();
    let ws = DirectGpuWorkspace::new(&gpu.device, b);
    let mut cpu_scratch = ScratchE256::new(ws.hc2_ws.n_blocks);
    let mode_filter = std::env::var("KWARP_GPU_MODE").unwrap_or_else(|_| "both".to_string());
    let modes: Vec<ExecMode> = match mode_filter.as_str() {
        "pure" => vec![ExecMode::PureGpu],
        "hybrid" => vec![ExecMode::HybridCoExec],
        _ => vec![ExecMode::PureGpu, ExecMode::HybridCoExec],
    };
    let mut cpu_bw = if modes.contains(&ExecMode::HybridCoExec) {
        Some(keccak_warp_gpu::hc2_coexec::CpuBlockWitness::alloc(b))
    } else {
        None
    };
    println!("  Persistent VRAM + Scratch workspace allocated in {:.1} ms", t_ws.elapsed().as_secs_f64() * 1e3);

    for mode in modes {
        let mode_label = match mode {
            ExecMode::PureGpu => "PURE-GPU (RX 9060 XT GKR + Commit + VRAM L0 Open)",
            ExecMode::HybridCoExec => "HYBRID GPU+CPU CO-EXEC (RX 9060 XT + 9950X AVX-512 Simultaneous!)",
        };
        let (proof, bytes, tm) = prove_xmss_direct_gpu_mode(
            gpu,
            hc2,
            &ws,
            &pub_in,
            &sigs,
            ntt,
            mode,
            Some(&mut cpu_scratch),
            cpu_bw.as_mut(),
        )
        .expect("GPU prove failed");

        let t_ver = Instant::now();
        verify_xmss_direct(&pub_in, &bytes).expect("UNMODIFIED verify_xmss_direct FAILED!");
        let verify_ms = t_ver.elapsed().as_secs_f64() * 1e3;

        run_negative_tamper_tests(&pub_in, &proof);

        let sz = proof.component_bytes();
        let sigs_per_sec = (num_sigs as f64) / (tm.total_ms * 1e-3);
        let perms_per_sec = (active_perms as f64) / (tm.total_ms * 1e-3);
        let g = &tm.gkr_breakdown;

        println!(
            "\n  --- Mode: {mode_label} ---\n\
             \x20 [PASS] UNMODIFIED keccak_warp_v1::e2e::verify_xmss_direct == Ok(()) in {:.2} ms!\n\
             \x20 [PASS] All 5 negative 1-bit tamper tests REJECTED!\n\
             \x20 Proof size: {} bytes ({:.2} KiB) [header={} B, circuit={:.2} KiB, combine_sc=0 B, whir={:.2} KiB]\n\
             \x20 TOTAL PROVE TIME: {:.1} ms ({:.3} s) -> {:.1} sigs/s | {:.0} active Keccaks/s\n\
             \x20 Stage Breakdown:\n\
             \x20   1. Direct XMSS witness build : {:7.1} ms\n\
             \x20   2. GPU Rate-1/2 Leaf Commit  : {:7.1} ms  (upload={:.1}, ntt={:.1}, merkle={:.1})\n\
             \x20   3. Depth-12 HC2 Keccak GKR   : {:7.1} ms  (init={:.1}, wit={:.1}, pack={:.1}, skip={:.1}, tbl={:.1}, quad={:.1}, fold={:.1}, cpu_tbl={:.1}, tail={:.1}, end={:.1})\n\
             \x20   4. Direct XMSS Wiring + Spec : {:7.1} ms\n\
             \x20   5. Direct-Spec BEEP WHIR     : {:7.1} ms  (L0_fold={:.1}, L1_commit={:.1}, L0_open_vram={:.2}, L0_glue={:.1}, L1+={:.1})\n\
             \x20   6. Proof serialize (KDIR02)  : {:7.1} ms",
            verify_ms,
            bytes.len(),
            bytes.len() as f64 / 1024.0,
            sz.header,
            sz.circuit as f64 / 1024.0,
            sz.whir as f64 / 1024.0,
            tm.total_ms,
            tm.total_ms * 1e-3,
            sigs_per_sec,
            perms_per_sec,
            tm.witness_build_ms,
            tm.leaf_commit_ms(),
            tm.upload_ms,
            tm.ntt_ms,
            tm.merkle_ms,
            tm.gkr_ms,
            g.init_fold_ms,
            g.witness_ms,
            g.pack_prod_ms,
            g.skip_sums_ms,
            g.table_maps_ms,
            g.round_quad_ms,
            g.round_fold_ms,
            g.cpu_tables_ms,
            g.tail_pos_ms,
            g.end_sc_ms,
            tm.wiring_ms,
            tm.whir_total_ms(),
            tm.whir_l0_fold_ms,
            tm.whir_l1_commit_ms,
            tm.whir_l0_open_vram_ms,
            tm.whir_l0_glue_ms,
            tm.whir_rest_ms,
            tm.serialize_ms,
        );
    }
}

fn main() {
    let gpu = pollster::block_on(KeccakWarpGpu::new());
    let hc2 = Hc2GpuEngine::new(&gpu.device);
    println!(
        "=== Track 2 GPU M3: Single-Commit Direct Rate-1/2 leanXMSS E2E Prover ===\n\
         Adapter: {} ({}) | MaxBinding={} MiB | MaxBuffer={} MiB",
        gpu.adapter_name,
        gpu.backend,
        gpu.max_storage_binding >> 20,
        gpu.max_buffer_size >> 20,
    );

    // 0. Bit-exact GPU <-> CPU verification for Rate-1/2 Split-Coset Additive NTT + Keccak-384 Merkle + VRAM PrunedOpening!
    let (up14, ntt14, mk14) = verify_direct_r2_commit_bit_exact(&gpu, 14);
    println!(
        "  [PASS] GPU Rate-1/2 Direct Commit + VRAM PrunedOpening 100% bit-exact at b=14 (up={up14:.1}ms ntt={ntt14:.1}ms mk={mk14:.1}ms)"
    );

    let ntt = AdditiveNtt::new(22);
    let sig_filter = std::env::var("KWARP_SIGS").ok();

    match sig_filter.as_deref() {
        Some("1400") => run_direct_case(&gpu, &hc2, &ntt, 1400, SecurityLevel::Qrom128),
        Some("11200") => run_direct_case(&gpu, &hc2, &ntt, 11200, SecurityLevel::Qrom128),
        _ => {
            run_direct_case(&gpu, &hc2, &ntt, 1400, SecurityLevel::Qrom128);
            run_direct_case(&gpu, &hc2, &ntt, 11200, SecurityLevel::Qrom128);
        }
    }
}
