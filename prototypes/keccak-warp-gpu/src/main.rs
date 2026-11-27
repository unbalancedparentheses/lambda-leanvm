mod cpu_ref;
mod gpu;

use std::time::Instant;
use wgpu::util::DeviceExt;

use crate::cpu_ref::{
    AdditiveNtt, E256, K, Transcript, merkle_root_cpu, powers_e256, prove_keccak_gkr_12layers_cpu,
    sha3_384,
};
use crate::gpu::{GkrBreakdownMs, KeccakWarpGpu};

const VERIFY_PERMS_PER_SIG: usize = 186;
const WARP_M: usize = 8;
const WARP_K0: usize = 6;
const WARP_LANES: u32 = 1 << WARP_K0; // 64
const WARP_LOG_INV_RATE: u32 = 2;     // Rate 1/4

// Track 2 M5 CPU baseline (Ryzen 9 9950X, AVX-512 + Rayon, 11,200 sigs = 2,083,200 perms)
const CPU_M5_11200_TOTAL_MS: f64 = 42_326.0;
const CPU_M5_11200_GKR_MS: f64 = 31_660.0;
const CPU_M5_11200_LEAF_COMMIT_MS: f64 = 5_120.0;
const CPU_M5_11200_WARP_MS: f64 = 3_430.0;

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn next_e256(&mut self) -> E256 {
        E256::from_limbs([self.next_u64(), self.next_u64(), self.next_u64(), self.next_u64()])
    }
}

fn verify_all_bit_exact(gpu: &KeccakWarpGpu, ntt: &AdditiveNtt, tw_buf: &wgpu::Buffer) {
    println!("=== 1. BIT-EXACT CORRECTNESS VERIFICATION (0 MISMATCHES REQUIRED) ===");
    let mut rng = Rng(0x2026_1127_cafe_babe);

    // 1. E256 tower arithmetic (10,000 random pairs x 5 ops = 50,000 E256 ops)
    {
        let n = 10_000usize;
        let a: Vec<E256> = (0..n).map(|_| rng.next_e256()).collect();
        let b: Vec<E256> = (0..n).map(|_| rng.next_e256()).collect();
        let k: Vec<K> = (0..n).map(|_| K(rng.next_u64())).collect();
        let (gpu_out, ms) = gpu.run_e256_verify(&a, &b, &k);
        let mut mismatches = 0usize;
        for i in 0..n {
            let exp = [
                a[i] * b[i],
                a[i].square(),
                a[i] * k[i],
                a[i].times_x(),
                a[i].times_x2(),
            ];
            for j in 0..5 {
                if gpu_out[i * 5 + j] != exp[j] {
                    mismatches += 1;
                }
            }
        }
        assert_eq!(mismatches, 0, "E256 WGSL arithmetic mismatch!");
        println!("  [PASS] E256 tower WGSL (10,000 random pairs x 5 ops = 50,000 checks): 0 mismatches ({:.2} ms)", ms);
    }

    // 2. NIST FIPS-202 SHA3-384 (0x06 pad) + Keccak-384 Merkle Trees (0x01 & 0x06 pad, multiple strides)
    {
        for (label, msg) in [("\"\"", b"".as_slice()), ("\"abc\"", b"abc".as_slice())] {
            let gpu_d = gpu.run_sha3_384_single_block(msg, 0x06);
            let cpu_d = sha3_384(msg);
            assert_eq!(gpu_d, cpu_d, "NIST SHA3-384 mismatch for {label}");
        }
        for &(stride, pad_byte) in &[(32u32, 0x01u8), (104, 0x01), (512, 0x01), (2048, 0x01), (512, 0x06)] {
            let n_leaves = 256usize;
            let mut data = vec![0u8; n_leaves * stride as usize];
            for (i, b) in data.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(37) ^ (i >> 5) ^ 0xa5) & 0xff) as u8;
            }
            let cpu_root = merkle_root_cpu(&data, stride as usize, pad_byte);
            let buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("merkle_test_leaves"),
                contents: &data,
                usage: wgpu::BufferUsages::STORAGE,
            });
            let (gpu_root, _) = gpu.build_merkle_384_vram(&[(&buf, n_leaves as u32)], stride, pad_byte);
            assert_eq!(gpu_root, cpu_root, "Keccak-384 Merkle root mismatch at stride={stride}, pad=0x{pad_byte:02x}");
        }
        println!("  [PASS] Standard 24-round Keccak-f[1600], NIST SHA3-384 (0x06) & Keccak-384 Merkle trees (strides 32/104/512/2048B): 0 mismatches");
    }

    // 3. VRAM-resident Additive NTT over K (`encode_rs_k`)
    {
        let msg_len = 256usize; // b = 8, block_len = 1024, lanes = 64
        let lanes = WARP_LANES as usize;
        let witness: Vec<K> = (0..msg_len * lanes).map(|_| K(rng.next_u64())).collect();
        let w_raw: Vec<[u32; 2]> = witness.iter().map(|v| v.to_u32x2()).collect();
        let w_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ntt_test_w"), contents: bytemuck::cast_slice(&w_raw), usage: wgpu::BufferUsages::STORAGE,
        });
        let (cw_buf, ms) = gpu.encode_rs_k_vram(&w_buf, tw_buf, msg_len as u32, WARP_LOG_INV_RATE, WARP_LANES);
        let block_len = msg_len << WARP_LOG_INV_RATE;
        let gpu_bytes = gpu.read_buffer_bytes(&cw_buf, (block_len * lanes * 8) as u64);
        let gpu_raw: &[[u32; 2]] = bytemuck::cast_slice(&gpu_bytes);

        let mut mismatches = 0usize;
        for lane in 0..lanes {
            let cpu_row = ntt.encode_rs_k(&witness[lane * msg_len..(lane + 1) * msg_len], WARP_LOG_INV_RATE as usize);
            for col in 0..block_len {
                let got = K::from_u32x2(gpu_raw[col * lanes + lane]);
                if got != cpu_row[col] {
                    mismatches += 1;
                }
            }
        }
        assert_eq!(mismatches, 0, "Additive NTT WGSL mismatch!");
        println!("  [PASS] VRAM-resident Additive NTT over K (64 lanes x 1024 pts = 65,536 K-elems): 0 mismatches ({:.2} ms)", ms);
    }

    // 4. Fused VRAM-resident WARP M=8 Accumulation + Keccak-384 Merkle Tree
    {
        let block_len = 512usize;
        let lanes = WARP_LANES as usize;
        let n_elems = block_len * lanes;
        let beta = rng.next_e256();
        let beta_pows: [E256; 8] = powers_e256(beta, 8).try_into().unwrap();
        let mut cpu_cws: Vec<Vec<K>> = Vec::with_capacity(8);
        let mut gpu_cws: Vec<wgpu::Buffer> = Vec::with_capacity(8);
        for _ in 0..8 {
            let cw: Vec<K> = (0..n_elems).map(|_| K(rng.next_u64())).collect();
            let raw: Vec<[u32; 2]> = cw.iter().map(|v| v.to_u32x2()).collect();
            gpu_cws.push(gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("warp_test_cw"), contents: bytemuck::cast_slice(&raw), usage: wgpu::BufferUsages::STORAGE,
            }));
            cpu_cws.push(cw);
        }
        let cw_refs: [&wgpu::Buffer; 8] = core::array::from_fn(|i| &gpu_cws[i]);
        let (acc_bufs, gpu_root, acc_ms, mk_ms) =
            gpu.run_warp8_accum_and_merkle(&cw_refs, block_len as u32, WARP_LANES, &beta_pows, 0x01);

        let mut cpu_acc_bytes = vec![0u8; n_elems * 32];
        let gpu_acc_bytes = gpu.read_buffer_bytes(&acc_bufs[0], (n_elems * 32) as u64);
        let gpu_acc_raw: &[[u32; 8]] = bytemuck::cast_slice(&gpu_acc_bytes);
        let mut mismatches = 0usize;
        for idx in 0..n_elems {
            let mut acc = E256::ZERO;
            for m in 0..8 {
                acc += beta_pows[m] * cpu_cws[m][idx];
            }
            if E256::from_u32x8(gpu_acc_raw[idx]) != acc {
                mismatches += 1;
            }
            cpu_acc_bytes[idx * 32..(idx + 1) * 32].copy_from_slice(&acc.to_le_bytes());
        }
        let cpu_root = merkle_root_cpu(&cpu_acc_bytes, lanes * 32, 0x01);
        assert_eq!(mismatches, 0, "WARP M=8 GPU accumulation mismatch!");
        assert_eq!(gpu_root, cpu_root, "WARP M=8 GPU Keccak-384 Merkle root mismatch!");
        println!("  [PASS] Fused VRAM WARP M=8 accumulation + Keccak-384 Merkle (32,768 E256 elems): 0 mismatches (accum {:.2} ms, merkle {:.2} ms)", acc_ms, mk_ms);
    }

    // 5. Full 12-Layer Depth-12 E256 Keccak GKR bit-exactness check vs CPU reference!
    // Test BOTH small `b = 6` (4 packs, hits tail path) AND `b = 12` (256 packs, exercises ALL GPU kernels: g_poly, round0_sc, round1_sc, round01_fold, pack_sc_eval, pack_fold, & Rayon tail!)
    for &b in &[6usize, 12usize] {
        let n_perms = 1usize << b;
        let in_states: Vec<[u64; 25]> = (0..n_perms)
            .map(|_| core::array::from_fn(|_| rng.next_u64()))
            .collect();
        let flat_in: Vec<[u32; 2]> = in_states
            .iter()
            .flat_map(|s| s.iter().map(|&w| [w as u32, (w >> 32) as u32]))
            .collect();
        let in_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gkr_test_in"), contents: bytemuck::cast_slice(&flat_in), usage: wgpu::BufferUsages::STORAGE,
        });

        let mut tr_cpu = Transcript::new(b"keccak-warp-gpu/verify-gkr");
        let (cpu_layers, cpu_r, cpu_claim) = prove_keccak_gkr_12layers_cpu(&in_states, b, &mut tr_cpu);

        let mut tr_gpu = Transcript::new(b"keccak-warp-gpu/verify-gkr");
        let (gpu_layers, gpu_r, gpu_claim, _wk_buf, tm) =
            gpu.prove_keccak_gkr_12layers_gpu(&in_buf, b, &mut tr_gpu, true);

        assert_eq!(gpu_layers.len(), 12);
        for d in 0..12 {
            assert_eq!(gpu_layers[d].g_poly, cpu_layers[d].g_poly, "GKR layer {d} g_poly mismatch (b={b})!");
            assert_eq!(gpu_layers[d].sumcheck_msgs, cpu_layers[d].sumcheck_msgs, "GKR layer {d} sumcheck_msgs mismatch (b={b})!");
            assert_eq!(gpu_layers[d].evals, cpu_layers[d].evals, "GKR layer {d} evals mismatch (b={b})!");
        }
        assert_eq!(gpu_r, cpu_r, "GKR final point r_cur mismatch (b={b})!");
        assert_eq!(gpu_claim, cpu_claim, "GKR final claim mismatch (b={b})!");
        println!(
            "  [PASS] Depth-12 E256 Keccak GKR (b={}, {} perms, all 12 layers x [47 g_poly + {} sumcheck msgs + 3 evals]): 0 mismatches ({:.2} ms)",
            b, n_perms, gpu_layers[0].sumcheck_msgs.len(), tm.total_ms
        );
    }
    println!();
}

fn bench_scale(
    gpu: &KeccakWarpGpu,
    tw_buf: &wgpu::Buffer,
    sigs_per_batch: usize,
) {
    let total_sigs = WARP_M * sigs_per_batch;
    let active_perms_per_batch = sigs_per_batch * VERIFY_PERMS_PER_SIG;
    let total_active_perms = total_sigs * VERIFY_PERMS_PER_SIG;
    let padded_perms = active_perms_per_batch.next_power_of_two().max(16);
    let b = padded_perms.trailing_zeros() as usize;
    let mu = b + 6;
    let msg_len = padded_perms as u32;
    let block_len = msg_len << WARP_LOG_INV_RATE;

    println!("================================================================================");
    println!(
        "BENCHMARK: {} x {} = {} leanXMSS sigs | {} active perms (b={}, mu={}, block_len={})",
        WARP_M, sigs_per_batch, total_sigs, total_active_perms, b, mu, block_len
    );

    // Prepare realistic per-batch input states (`padded_perms * 25 u64`s) in host memory and upload to VRAM
    let mut rng = Rng(0x1337_beef_0000_0000 ^ (total_sigs as u64));
    let sample_states: Vec<[u32; 2]> = (0..padded_perms * 25)
        .map(|i| {
            let v = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xa5a5_5a5a_1234_5678;
            [v as u32, (v >> 32) as u32]
        })
        .collect();
    let in_states_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("batch_in_states"),
        contents: bytemuck::cast_slice(&sample_states),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());

    let t_e2e = Instant::now();

    let mut total_gkr = GkrBreakdownMs::default();
    let mut total_ntt_ms = 0.0;
    let mut total_leaf_merkle_ms = 0.0;
    let mut cw_bufs: Vec<wgpu::Buffer> = Vec::with_capacity(WARP_M);
    let mut batch_roots = Vec::with_capacity(WARP_M);

    // Run ALL M = 8 batches 100% VRAM-resident!
    // Each batch:
    //   1. Depth-12 24-round Keccak witness gen + full 12-layer E256 Keccak GKR (reusing VRAM GKR workspace!)
    //   2. VRAM-resident Additive NTT over K (`witness_k -> cw_m`) + Keccak-384 Merkle tree!
    //   3. Keeps `cw_m` resident in VRAM for zero-copy WARP M=8 accumulation!
    for m in 0..WARP_M {
        let mut tr = Transcript::new(b"keccak-warp-gpu/bench-batch");
        tr.absorb_u64(m as u64);
        let (_layers, _r_cur, _claim, witness_k_buf, gkr_tm) =
            gpu.prove_keccak_gkr_12layers_gpu(&in_states_buf, b, &mut tr, false);

        total_gkr.witness_gen_ms += gkr_tm.witness_gen_ms;
        total_gkr.g_poly_ms += gkr_tm.g_poly_ms;
        total_gkr.round0_sc_ms += gkr_tm.round0_sc_ms;
        total_gkr.round1_sc_ms += gkr_tm.round1_sc_ms;
        total_gkr.round01_fold_ms += gkr_tm.round01_fold_ms;
        total_gkr.pack_sc_ms += gkr_tm.pack_sc_ms;
        total_gkr.pack_fold_ms += gkr_tm.pack_fold_ms;
        total_gkr.host_glue_ms += gkr_tm.host_glue_ms;
        total_gkr.total_ms += gkr_tm.total_ms;

        let (cw_buf, ntt_ms) =
            gpu.encode_rs_k_vram(&witness_k_buf, tw_buf, msg_len, WARP_LOG_INV_RATE, WARP_LANES);
        let (root, mk_ms) = gpu.build_merkle_384_vram(&[(&cw_buf, block_len)], WARP_LANES * 8, 0x01);
        total_ntt_ms += ntt_ms;
        total_leaf_merkle_ms += mk_ms;
        batch_roots.push(root);
        cw_bufs.push(cw_buf);
    }

    // Fused VRAM-resident WARP M=8 Accumulation (`K -> E256`, ZERO NTTs, ZERO host copies) + Keccak-384 Merkle Tree!
    let beta = rng.next_e256();
    let beta_pows: [E256; 8] = powers_e256(beta, 8).try_into().unwrap();
    let cw_refs: [&wgpu::Buffer; 8] = core::array::from_fn(|i| &cw_bufs[i]);
    let (_acc_bufs, acc_root, warp_accum_ms, acc_merkle_ms) =
        gpu.run_warp8_accum_and_merkle(&cw_refs, block_len, WARP_LANES, &beta_pows, 0x01);

    let total_wall_ms = t_e2e.elapsed().as_secs_f64() * 1e3;
    let sigs_per_sec = (total_sigs as f64) / (total_wall_ms * 1e-3);
    let leaf_commit_ms = total_ntt_ms + total_leaf_merkle_ms;
    let warp_total_ms = warp_accum_ms + acc_merkle_ms;
    let gkr_only_ms = total_gkr.total_ms - total_gkr.witness_gen_ms;

    println!("  [GPU PIPELINE TOTAL] {:8.2} ms  ({:8.1} sigs/s)  | acc_root={:02x}{:02x}{:02x}{:02x}..",
        total_wall_ms, sigs_per_sec, acc_root[0], acc_root[1], acc_root[2], acc_root[3]);
    println!("    - 1. 24-Round Keccak Witness Gen (x8) : {:8.2} ms ({:5.1}%)",
        total_gkr.witness_gen_ms, 100.0 * total_gkr.witness_gen_ms / total_wall_ms);
    println!("    - 2. Leaf RS NTT + Keccak-384 MK (x8) : {:8.2} ms ({:5.1}%)  [NTT {:.2} ms + Merkle {:.2} ms]",
        leaf_commit_ms, 100.0 * leaf_commit_ms / total_wall_ms, total_ntt_ms, total_leaf_merkle_ms);
    println!("    - 3. Depth-12 E256 Keccak GKR (x8)    : {:8.2} ms ({:5.1}%)",
        gkr_only_ms, 100.0 * gkr_only_ms / total_wall_ms);
    println!("         * g_poly (butterfly M4RI-8)      : {:8.2} ms", total_gkr.g_poly_ms);
    println!("         * round0_sc (0-mul butterfly)    : {:8.2} ms", total_gkr.round0_sc_ms);
    println!("         * round1_sc (0-mul u16 skip)     : {:8.2} ms", total_gkr.round1_sc_ms);
    println!("         * round01_fold (fused 2-rnd LDS) : {:8.2} ms", total_gkr.round01_fold_ms);
    println!("         * pack_sc_eval (E256 rounds 2+)  : {:8.2} ms", total_gkr.pack_sc_ms);
    println!("         * pack_fold (0-mul M4RI-8 LDS)   : {:8.2} ms", total_gkr.pack_fold_ms);
    println!("         * host glue (pclmul LUTs/j-sc)   : {:8.2} ms", total_gkr.host_glue_ms);
    println!("    - 4. WARP M=8 Accum + Acc Merkle      : {:8.2} ms ({:5.1}%)  [Accum {:.2} ms + Merkle {:.2} ms]",
        warp_total_ms, 100.0 * warp_total_ms / total_wall_ms, warp_accum_ms, acc_merkle_ms);

    if total_sigs == 11_200 {
        println!();
        println!("  [VS TRACK 2 M5 CPU (Ryzen 9 9950X, 42,326 ms / 265 sigs/s)]:");
        println!("    * GPU Core Pipeline Speedup           : {:.2}x ({:.1} ms vs {:.1} ms)",
            CPU_M5_11200_TOTAL_MS / total_wall_ms, total_wall_ms, CPU_M5_11200_TOTAL_MS);
        println!("    * Depth-12 E256 GKR Speedup           : {:.2}x ({:.1} ms vs {:.1} ms)",
            CPU_M5_11200_GKR_MS / gkr_only_ms, gkr_only_ms, CPU_M5_11200_GKR_MS);
        println!("    * Leaf RS + Keccak-384 Merkle Speedup : {:.2}x ({:.1} ms vs {:.1} ms)",
            CPU_M5_11200_LEAF_COMMIT_MS / leaf_commit_ms, leaf_commit_ms, CPU_M5_11200_LEAF_COMMIT_MS);
        println!("    * WARP M=8 Accum + Merkle Speedup     : {:.2}x ({:.1} ms vs {:.1} ms)",
            CPU_M5_11200_WARP_MS / warp_total_ms, warp_total_ms, CPU_M5_11200_WARP_MS);
    }
    println!();
}

fn main() {
    let gpu = pollster::block_on(KeccakWarpGpu::new());
    println!("Keccak-WARP-v1 Portable wgpu GPU Accelerator");
    println!("  Adapter               : {} ({})", gpu.adapter_name, gpu.backend);
    println!("  Max storage binding   : {} MiB", gpu.max_storage_binding / (1024 * 1024));
    println!("  Max buffer size       : {} MiB", gpu.max_buffer_size / (1024 * 1024));
    println!("  Max workgroup storage : {} KiB\n", gpu.max_workgroup_storage / 1024);

    let ntt = AdditiveNtt::new(21);
    let tw_buf = gpu.upload_ntt_tables(&ntt);

    // 1. Run ALL bit-exact correctness checks FIRST (panics on any 1-bit mismatch!)
    verify_all_bit_exact(&gpu, &ntt, &tw_buf);

    // 2. Benchmark all 3 canonical Track 2 scales on real RX 9060 XT hardware!
    println!("=== 2. REAL WALL-CLOCK RX 9060 XT GPU BENCHMARKS (100% VRAM-RESIDENT) ===");
    bench_scale(&gpu, &tw_buf, 64);    // 512 sigs   (95,232 perms)
    bench_scale(&gpu, &tw_buf, 175);   // 1,400 sigs (260,400 perms)
    bench_scale(&gpu, &tw_buf, 1400);  // 11,200 sigs (2,083,200 perms)
}
