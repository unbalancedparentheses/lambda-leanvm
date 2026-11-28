//! Bit-exactness verification & profiling harness for GPU Hashcaster-2 `E256` Keccak GKR!

use std::time::Instant;
use wgpu::util::DeviceExt;

use rayon::prelude::*;
use keccak_warp_gpu::gpu::KeccakWarpGpu;
use keccak_warp_gpu::hc2_gpu::{Hc2GpuEngine, Hc2GpuWorkspace};
use keccak_warp_v1::field::K;
use keccak_warp_v1::keccak384::{RC, Transcript};
use keccak_warp_v1::keccak_gkr::{
    SLOT_MID_BASE, SLOT_OUT0, prove_keccak_gkr, verify_keccak_gkr,
};

const PI_DST: [usize; 25] = [
    0, 10, 20, 5, 15, 16, 1, 11, 21, 6, 7, 17, 2, 12, 22, 23, 8, 18, 3, 13, 14, 24, 9, 19, 4,
];
const RHO_ROT: [u32; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

fn keccak_round(s: &mut [u64; 25], rc: u64) {
    let mut c = [0u64; 5];
    for x in 0..5 {
        c[x] = s[x] ^ s[5 + x] ^ s[10 + x] ^ s[15 + x] ^ s[20 + x];
    }
    let mut d = [0u64; 5];
    for x in 0..5 {
        d[x] = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
    }
    let mut b = [0u64; 25];
    for src in 0..25 {
        b[PI_DST[src]] = (s[src] ^ d[src % 5]).rotate_left(RHO_ROT[src] as u32);
    }
    for row in 0..5 {
        let r = row * 5;
        s[r] = b[r] ^ ((!b[r + 1]) & b[r + 2]);
        s[r + 1] = b[r + 1] ^ ((!b[r + 2]) & b[r + 3]);
        s[r + 2] = b[r + 2] ^ ((!b[r + 3]) & b[r + 4]);
        s[r + 3] = b[r + 3] ^ ((!b[r + 4]) & b[r]);
        s[r + 4] = b[r + 4] ^ ((!b[r]) & b[r + 1]);
    }
    s[0] ^= rc;
}

fn make_test_witness_k(n_perms: usize) -> Vec<K> {
    let mut wk = vec![K::ZERO; n_perms * 64];
    wk.par_chunks_mut(64).enumerate().for_each(|(t, row)| {
        let mut s = [0u64; 25];
        for l in 0..25 {
            let x = (t as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ (l as u64).wrapping_mul(0xbf58476d1ce4e5b9);
            s[l] = x.wrapping_mul(0x94d049bb133111eb) ^ (x >> 31);
            row[l] = K(s[l]);
        }
        for r in 0..12 {
            keccak_round(&mut s, RC[r]);
        }
        for l in 0..25 {
            row[SLOT_MID_BASE + l] = K(s[l]);
        }
        for r in 12..24 {
            keccak_round(&mut s, RC[r]);
        }
        row[SLOT_OUT0] = K(s[0]);
        row[SLOT_OUT0 + 1] = K(s[1]);
    });
    wk
}

fn verify_exact(gpu: &KeccakWarpGpu, engine: &Hc2GpuEngine, b: usize) {
    let n_perms = 1usize << b;
    println!("\n=== Bit-Exact Test: b={} ({} standard 24-rd Keccak-f[1600] perms) ===", b, n_perms);
    let witness_k: Vec<K> = make_test_witness_k(n_perms);
    let witness_u64: &[u64] = unsafe {
        core::slice::from_raw_parts(witness_k.as_ptr().cast::<u64>(), witness_k.len())
    };
    let witness_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("witness_k_test"),
        contents: bytemuck::cast_slice(witness_u64),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let ws = Hc2GpuWorkspace::new(&gpu.device, b);

    let mut tr_cpu = Transcript::new(b"HC2_GPU_TEST");
    let t_cpu = Instant::now();
    let (proof_cpu, claims_cpu) = prove_keccak_gkr(&witness_k, b, &mut tr_cpu);
    let dt_cpu = t_cpu.elapsed().as_secs_f64() * 1e3;

    let mut tr_gpu = Transcript::new(b"HC2_GPU_TEST");
    let (proof_gpu, claims_gpu, tm) =
        engine.prove_keccak_gkr_xmss_gpu(&gpu.device, &gpu.queue, &ws, &witness_buf, &witness_k, &mut tr_gpu);

    assert_eq!(proof_gpu.c_mid, proof_cpu.c_mid, "c_mid mismatch!");
    assert_eq!(proof_gpu.c_out, proof_cpu.c_out, "c_out mismatch!");
    assert_eq!(proof_gpu.s_mid, proof_cpu.s_mid, "s_mid mismatch!");
    assert_eq!(proof_gpu.s_out, proof_cpu.s_out, "s_out mismatch!");
    for d in 0..12 {
        assert_eq!(
            proof_gpu.layers[d].g_poly, proof_cpu.layers[d].g_poly,
            "layer {d} g_poly mismatch!"
        );
        assert_eq!(
            proof_gpu.layers[d].pack_msgs.len(),
            proof_cpu.layers[d].pack_msgs.len(),
            "layer {d} pack_msgs len mismatch!"
        );
        for (r, (mg, mc)) in proof_gpu.layers[d]
            .pack_msgs
            .iter()
            .zip(proof_cpu.layers[d].pack_msgs.iter())
            .enumerate()
        {
            assert_eq!(
                (mg.h0, mg.h_inf),
                (mc.h0, mc.h_inf),
                "layer {d} pack_msg round {r} mismatch!"
            );
        }
        assert_eq!(
            proof_gpu.layers[d].evals, proof_cpu.layers[d].evals,
            "layer {d} evals mismatch!"
        );
    }
    assert_eq!(proof_gpu.s_end, proof_cpu.s_end, "s_end mismatch!");
    assert_eq!(claims_gpu.p_end, claims_cpu.p_end, "p_end mismatch!");

    let mut tr_v = Transcript::new(b"HC2_GPU_TEST");
    let v_claims = verify_keccak_gkr(&proof_gpu, b, &mut tr_v).expect("verify_keccak_gkr FAILED!");
    assert_eq!(v_claims.s_end, claims_gpu.s_end);
    println!(
        "  PASS (0 mismatches + verify_keccak_gkr OK!): CPU={:.1}ms  GPU={:.1}ms (init={:.1} wit={:.1} p1={:.1} p2={:.1} tbl={:.1} quad={:.1} fold={:.1} cputbl={:.1} tail={:.1} end={:.1})",
        dt_cpu,
        tm.total_ms,
        tm.init_fold_ms,
        tm.witness_ms,
        tm.pack_prod_ms,
        tm.skip_sums_ms,
        tm.table_maps_ms,
        tm.round_quad_ms,
        tm.round_fold_ms,
        tm.cpu_tables_ms,
        tm.tail_pos_ms,
        tm.end_sc_ms
    );
}

fn bench_gpu_only(gpu: &KeccakWarpGpu, engine: &Hc2GpuEngine, b: usize) {
    let n_perms = 1usize << b;
    println!("\n=== GPU HC2 Benchmark: b={} ({} perms) ===", b, n_perms);
    let witness_k: Vec<K> = make_test_witness_k(n_perms);
    let witness_u64: &[u64] = unsafe {
        core::slice::from_raw_parts(witness_k.as_ptr().cast::<u64>(), witness_k.len())
    };
    let witness_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("witness_k_bench"),
        contents: bytemuck::cast_slice(witness_u64),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let ws = Hc2GpuWorkspace::new(&gpu.device, b);

    // Warmup + 2 timed runs
    for run in 0..2 {
        let mut tr = Transcript::new(b"HC2_GPU_BENCH");
        let (proof, _claims, tm) = engine.prove_keccak_gkr_xmss_gpu(
            &gpu.device,
            &gpu.queue,
            &ws,
            &witness_buf,
            &witness_k,
            &mut tr,
        );
        let mut tr_v = Transcript::new(b"HC2_GPU_BENCH");
        verify_keccak_gkr(&proof, b, &mut tr_v).expect("verify_keccak_gkr FAILED at b=21!");
        println!(
            "  run {}: TOTAL={:.1} ms  [init={:.1} wit={:.1} pack_prod={:.1} skip_sums={:.1} table_maps={:.1} round_quad={:.1} round_fold={:.1} cpu_tbl={:.1} tail+pos={:.1} end_sc={:.1}]  (verify OK!)",
            run,
            tm.total_ms,
            tm.init_fold_ms,
            tm.witness_ms,
            tm.pack_prod_ms,
            tm.skip_sums_ms,
            tm.table_maps_ms,
            tm.round_quad_ms,
            tm.round_fold_ms,
            tm.cpu_tables_ms,
            tm.tail_pos_ms,
            tm.end_sc_ms,
        );
    }
}

fn main() {
    let gpu = pollster::block_on(KeccakWarpGpu::new());
    println!("GPU: {} ({})", gpu.adapter_name, gpu.backend);
    let engine = Hc2GpuEngine::new(&gpu.device);

    verify_exact(&gpu, &engine, 10);
    verify_exact(&gpu, &engine, 14);
    verify_exact(&gpu, &engine, 18);
    if std::env::var_os("BENCH_B21").is_some() {
        bench_gpu_only(&gpu, &engine, 21);
    }
}
