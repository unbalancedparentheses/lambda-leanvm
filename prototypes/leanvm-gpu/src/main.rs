mod cpu_ref;
mod field;
mod gpu;
mod rmfe;

use std::time::Instant;

use cpu_ref::{pack_products_buckets, pack_products_oracle};
use field::{F128, TestRng, eq_table, verify_field_vectors};
use gpu::{GpuProver, KernelVariant};
use rmfe::{BITS, BLOCK, BLOCK_LEN, PACKS, PRODUCT_BITS, verify_rmfe};

fn generate_layer_inputs(n_tasks: usize, seed: u64) -> (Vec<u64>, [F128; BITS], Vec<F128>) {
    let mut rng = TestRng::new(seed);
    let mut blocks = vec![0u64; n_tasks * BLOCK_LEN];
    for w in &mut blocks {
        *w = rng.next_u64();
    }
    let claim_weights: [F128; BITS] = std::array::from_fn(|_| rng.next_f128());
    let log_tasks = n_tasks.next_power_of_two().ilog2() as usize;
    let point: Vec<F128> = (0..log_tasks).map(|_| rng.next_f128()).collect();
    let eq = eq_table(&point);
    let task_weights = eq[..n_tasks].to_vec();
    (blocks, claim_weights, task_weights)
}

fn check_equal(
    label: &str,
    got: &[[F128; PRODUCT_BITS]; PACKS],
    expected: &[[F128; PRODUCT_BITS]; PACKS],
) {
    for q in 0..PACKS {
        for c in 0..PRODUCT_BITS {
            assert_eq!(
                got[q][c], expected[q][c],
                "[{label}] MISMATCH at pack={q}, coeff={c}: got {:016x}_{:016x}, expected {:016x}_{:016x}",
                got[q][c].c1, got[q][c].c0, expected[q][c].c1, expected[q][c].c0
            );
        }
    }
}

fn main() {
    println!("=== leanVM Track 1: Portable wgpu GPU `Layer::pack_products` ===\n");

    verify_field_vectors();
    verify_rmfe();
    println!("[PASS] Exact leanVM F128 (K/E) vectors, RMFE, & 6-point GF(2^8) log/exp + CRT");

    let prover = pollster::block_on(GpuProver::new());
    println!(
        "[GPU ] Adapter: {} (backend: {}, max LDS: {} KiB)\n",
        prover.adapter_name,
        prover.backend,
        prover.max_workgroup_storage / 1024
    );

    let variants = [
        KernelVariant::V2DualBlock,
        KernelVariant::V4DualSoa64,
        KernelVariant::V6QuadByteSoa64,
        KernelVariant::V7LdsRmfeSoa64,
    ];

    for &(n_tasks, seed, desc) in &[
        (1usize, 101u64, "1 block (512 perms)"),
        (2usize, 202u64, "2 blocks (1,024 perms)"),
        (7usize, 303u64, "7 blocks (odd, non-power-of-two)"),
        (16usize, 404u64, "16 blocks (8,192 perms)"),
    ] {
        let (blocks, claim_weights, task_weights) = generate_layer_inputs(n_tasks, seed);
        let oracle = pack_products_oracle(&blocks, n_tasks, &claim_weights, &task_weights);
        let buckets = pack_products_buckets(&blocks, n_tasks, &claim_weights, &task_weights);
        check_equal(&format!("buckets vs oracle ({desc})"), &buckets, &oracle);
        for &v in &variants {
            let (gpu_out, _) = prover.pack_products(v, &blocks, n_tasks, &claim_weights, &task_weights, 256, 1);
            check_equal(&format!("{:?} vs oracle ({desc})", v), &gpu_out, &oracle);
        }
        println!("[PASS] 3-way bit-exact verification (Oracle == CPU Buckets == GPU v2/v4/v6): {desc}");
    }

    {
        let n_tasks = 3;
        let blocks = vec![u64::MAX; n_tasks * BLOCK_LEN];
        let claim_weights = [F128::new(u64::MAX, u64::MAX); BITS];
        let task_weights = vec![F128::new(0xdead_beef_cafe_babe, 0x1234_5678_9abc_def0); n_tasks];
        let oracle = pack_products_oracle(&blocks, n_tasks, &claim_weights, &task_weights);
        for &v in &variants {
            let (gpu_out, _) = prover.pack_products(v, &blocks, n_tasks, &claim_weights, &task_weights, 256, 1);
            check_equal(&format!("all-ones {:?}", v), &gpu_out, &oracle);
        }
        println!("[PASS] Corner case (3 blocks all-ones witness & weights) v2/v4/v6 BIT-EXACT\n");
    }

    for &(depth, segments) in &[(24usize, 1usize), (12usize, 2usize)] {
        let n_perms = 1usize << 20;
        let n_blocks_per_seg = n_perms / BLOCK;
        let n_tasks = n_blocks_per_seg * segments;
        let witness_mb = (n_tasks * BLOCK_LEN * 8) as f64 / (1024.0 * 1024.0);
        println!(
            "=== Benchmark: KECCAK_N_LOG=20 (1,048,576 perms, 1 layer, depth={depth}, {segments} seg, {n_tasks} blocks, {witness_mb:.1} MiB) ==="
        );

        let (blocks, claim_weights, task_weights) = generate_layer_inputs(n_tasks, 0x2026_1127 ^ depth as u64);

        let _ = pack_products_buckets(&blocks, n_tasks, &claim_weights, &task_weights);
        let mut best_cpu_ms = f64::INFINITY;
        let mut cpu_out = [[F128::ZERO; PRODUCT_BITS]; PACKS];
        for _ in 0..3 {
            let t0 = Instant::now();
            cpu_out = pack_products_buckets(&blocks, n_tasks, &claim_weights, &task_weights);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if ms < best_cpu_ms {
                best_cpu_ms = ms;
            }
        }
        println!(
            "  CPU (`leanVM` pack_products_buckets, 32T Rayon): {:7.2} ms",
            best_cpu_ms
        );

        let total_bit_macs = 128.0 * 1600.0 * (n_tasks as f64) * 1536.0;
        for &v in &variants {
            let mut best_ms = f64::INFINITY;
            let mut best_wg = 0u32;
            let mut best_t = None;
            for &max_wg in &[256u32, 512u32] {
                let (gpu_out, t) =
                    prover.pack_products(v, &blocks, n_tasks, &claim_weights, &task_weights, max_wg, 6);
                check_equal(&format!("KECCAK_N_LOG=20 depth={depth} {:?} wg={max_wg}", v), &gpu_out, &cpu_out);
                if t.kernel_ms < best_ms {
                    best_ms = t.kernel_ms;
                    best_wg = max_wg;
                    best_t = Some(t);
                }
            }
            let t = best_t.unwrap();
            let tops_bit = total_bit_macs / (t.kernel_ms * 1e-3) / 1e12;
            println!(
                "  GPU {}: best={:6.2} ms (wg={best_wg:>3}, {:5.1} TOPS-bit eff.) | lut={:.2} ms | up={:.1} ms | rb={:.2} ms | vs CPU buckets: {:4.2}x | BIT-EXACT PASS",
                v.label(),
                t.kernel_ms,
                tops_bit,
                t.lut_build_ms,
                t.upload_ms,
                t.readback_ms,
                best_cpu_ms / t.kernel_ms,
            );
        }
        println!();
    }
}
