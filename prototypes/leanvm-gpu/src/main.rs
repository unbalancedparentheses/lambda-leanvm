mod cpu_ref;
mod field;
mod gpu;
mod pipeline;
mod power;
mod rmfe;
mod witness_cpu;

use cpu_ref::{pack_products_buckets, pack_products_oracle};
use field::{F128, TestRng, eq_table, verify_field_vectors};
use pipeline::GpuPipeline;
use power::{GROUP, PowerField, ROW_U64, build_block_table_rows_cpu, verify_power_field};
use rmfe::{BITS, BLOCK, PACKS, PRODUCT_BITS, verify_rmfe};
use witness_cpu::{ROUNDS, STATE_LANES, generate_witness_blocks_cpu};

fn check_pack_products_equal(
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

fn gen_random_inputs(n_instances: usize, seed: u64) -> Vec<[u64; STATE_LANES]> {
    let mut rng = TestRng::new(seed);
    (0..n_instances)
        .map(|_| std::array::from_fn(|_| rng.next_u64()))
        .collect()
}

/// CPU reference fold cascade (`n_rows` -> `1` row) matching `PowerField::fold_row`.
fn fold_table_cpu(
    mut rows: Vec<u64>,
    field: &PowerField,
    challenges: &[F128],
) -> Vec<u64> {
    let mut n_rows = rows.len() / ROW_U64;
    let mut idx = 0usize;
    while n_rows > 1 {
        let step_vars = if n_rows >= 4 && challenges.len() - idx >= 2 { 2 } else { 1 };
        let arity = 1usize << step_vars;
        let eq = eq_table(&challenges[idx..idx + step_vars]);
        let polys: Vec<[u64; 2]> = eq.iter().map(|&e| field.to_poly(e)).collect();
        let next_rows = n_rows / arity;
        let mut dst = vec![0u64; next_rows * ROW_U64];
        for v in 0..next_rows {
            let lo = &rows[(v * arity) * ROW_U64..][..ROW_U64];
            if arity == 2 {
                let r1 = &rows[(v * 2 + 1) * ROW_U64..][..ROW_U64];
                field.fold_row(&mut dst[v * ROW_U64..][..ROW_U64], lo, [(r1, &polys[1])], BITS);
            } else {
                let r1 = &rows[(v * 4 + 1) * ROW_U64..][..ROW_U64];
                let r2 = &rows[(v * 4 + 2) * ROW_U64..][..ROW_U64];
                let r3 = &rows[(v * 4 + 3) * ROW_U64..][..ROW_U64];
                field.fold_row(
                    &mut dst[v * ROW_U64..][..ROW_U64],
                    lo,
                    [(r1, &polys[1]), (r2, &polys[2]), (r3, &polys[3])],
                    BITS,
                );
            }
        }
        rows = dst;
        n_rows = next_rows;
        idx += step_vars;
    }
    rows
}

fn verify_small_end_to_end(pipe: &GpuPipeline, n_instances: usize, label: &str) {
    let inputs = gen_random_inputs(n_instances, 0x1234_5678 ^ n_instances as u64);
    let (gpu_w, _, _) = pipe.generate_witness(&inputs, 1);
    let n_blocks = gpu_w.n_blocks;
    let all_blocks: Vec<usize> = (0..n_blocks).collect();
    let cpu_w = generate_witness_blocks_cpu(&inputs, &all_blocks);

    // 1. Verify ALL 25 rounds of witness bit-for-bit!
    for g in 0..n_blocks {
        for r in 0..=ROUNDS {
            let got = pipe.readback_witness_block(&gpu_w, r, g);
            assert_eq!(got, cpu_w[g][r], "[{label}] witness mismatch at block={g} round={r}");
        }
    }

    // 2. Verify resident `pack_products_v4` on depth=12 (2 segments: round 12 & round 24)
    let rounds = [12usize, 24usize];
    let n_tasks = n_blocks * 2;
    let mut rng = TestRng::new(0xABCD ^ n_instances as u64);
    let claim_weights: [F128; BITS] = std::array::from_fn(|_| rng.next_f128());
    let log_tasks = n_tasks.next_power_of_two().ilog2() as usize;
    let point: Vec<F128> = (0..log_tasks).map(|_| rng.next_f128()).collect();
    let task_weights = eq_table(&point)[..n_tasks].to_vec();

    let mut cpu_layer_blocks = Vec::with_capacity(n_tasks * 12800);
    for &r in &rounds {
        for g in 0..n_blocks {
            cpu_layer_blocks.extend_from_slice(&cpu_w[g][r]);
        }
    }
    let oracle_pp = pack_products_oracle(&cpu_layer_blocks, n_tasks, &claim_weights, &task_weights);
    let (gpu_pp, _, _) =
        pipe.pack_products_resident(&gpu_w, &rounds, &claim_weights, &task_weights, 256, 1);
    check_pack_products_equal(&format!("{label} resident pack_products"), &gpu_pp, &oracle_pp);

    // 3. Verify resident `Layer::table` (`table_maps.wgsl`) bit-for-bit against carry-less CPU oracle
    let s = F128::new(rng.next_u64(), rng.next_u64() | 1);
    let field = PowerField::new(s).expect("generic s");
    let skip_chals: Vec<F128> = (0..4).map(|_| rng.next_f128()).collect();
    let fold_elems: Vec<[u64; 2]> = eq_table(&skip_chals).iter().map(|&e| field.to_poly(e)).collect();
    let fold: [[u64; GROUP]; 2] = std::array::from_fn(|k| std::array::from_fn(|q| fold_elems[q][k]));

    let (table_a, n_rows, _, _) = pipe.build_table_resident(&gpu_w, &rounds, &field, &fold, 1);
    let mut cpu_table = vec![0u64; n_rows * ROW_U64];
    for (seg_idx, &r) in rounds.iter().enumerate() {
        for g in 0..n_blocks {
            let task = seg_idx * n_blocks + g;
            build_block_table_rows_cpu(
                &field,
                &fold,
                &cpu_w[g][r],
                &mut cpu_table[task * 2 * ROW_U64..][..2 * ROW_U64],
            );
        }
    }
    for row in 0..n_rows {
        let got = pipe.readback_table_row(&table_a, row);
        assert_eq!(
            got,
            &cpu_table[row * ROW_U64..(row + 1) * ROW_U64],
            "[{label}] table_maps mismatch at row={row}"
        );
    }

    // 4. Verify resident `Round::fold` full cascade down to 1 row (testing both arity=4 and arity=2!)
    let n_fold_vars = n_rows.ilog2() as usize;
    let fold_chals: Vec<F128> = (0..n_fold_vars).map(|_| rng.next_f128()).collect();
    let cpu_final_row = fold_table_cpu(cpu_table, &field, &fold_chals);

    let table_b = pipe.alloc_table_buf(n_rows / 2);
    let mut cur_rows = n_rows;
    let mut cur_a_is_src = true;
    let mut c_idx = 0usize;
    while cur_rows > 1 {
        let step_vars = if cur_rows >= 4 && n_fold_vars - c_idx >= 2 { 2 } else { 1 };
        let (src, dst) = if cur_a_is_src {
            (&table_a, &table_b)
        } else {
            (&table_b, &table_a)
        };
        pipe.fold_table_step(src, dst, cur_rows, &field, &fold_chals[c_idx..c_idx + step_vars], 1);
        cur_rows >>= step_vars;
        c_idx += step_vars;
        cur_a_is_src = !cur_a_is_src;
    }
    let final_buf = if cur_a_is_src { &table_a } else { &table_b };
    let gpu_final_row = pipe.readback_table_row(final_buf, 0);
    assert_eq!(gpu_final_row, cpu_final_row, "[{label}] round_fold final row mismatch");

    println!("[PASS] Full 4-stage BIT-EXACT verification (Witness 25 rds + PackProducts + TableMaps + FoldCascade): {label}");
}

fn run_scale_benchmark(pipe: &GpuPipeline, n_log: usize, verify_pack_products_cpu: bool) {
    let n_perms = 1usize << n_log;
    let n_blocks = n_perms / BLOCK;
    let rounds = [12usize, 24usize]; // leanVM default depth=12 (2 segments)
    let n_tasks = n_blocks * rounds.len();
    let n_rows = n_tasks * 2;

    println!(
        "\n=========================================================================================="
    );
    println!(
        "=== Resident-VRAM GPU Pipeline: KECCAK_N_LOG={n_log} ({n_perms} perms, depth=12, 2 segs, {n_tasks} tasks) ==="
    );
    println!(
        "=========================================================================================="
    );

    let inputs = gen_random_inputs(n_perms, 0x2026_1127 ^ (n_log as u64));

    // 1. GPU-Resident Witness::generate
    let (gpu_w, in_upload_ms, witness_ms) = pipe.generate_witness(&inputs, 5);
    let witness_gb = gpu_w.total_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    let witness_bw_gbs = (gpu_w.total_vram_bytes() as f64) / (witness_ms * 1e-3) / 1e9;

    // Spot-verify witness blocks (first, middle, last) across rounds (0, 1, 12, 24) bit-for-bit!
    let check_blocks = [0usize, n_blocks / 2, n_blocks - 1];
    let cpu_check = generate_witness_blocks_cpu(&inputs, &check_blocks);
    for (ci, &g) in check_blocks.iter().enumerate() {
        for &r in &[0usize, 1, 12, 24] {
            let got = pipe.readback_witness_block(&gpu_w, r, g);
            assert_eq!(got, cpu_check[ci][r], "N_LOG={n_log} witness mismatch at g={g} r={r}");
        }
    }
    println!(
        "  [1] Witness::generate (`witness.wgsl`, 25 rds = {witness_gb:.2} GiB VRAM): {:6.2} ms ({witness_bw_gbs:5.1} GB/s write, in_up={in_upload_ms:.1} ms) | BIT-EXACT PASS",
        witness_ms
    );

    // Prepare layer challenges & weights
    let mut rng = TestRng::new(0xBEEF ^ (n_log as u64));
    let claim_weights: [F128; BITS] = std::array::from_fn(|_| rng.next_f128());
    let log_tasks = n_tasks.ilog2() as usize;
    let point: Vec<F128> = (0..log_tasks).map(|_| rng.next_f128()).collect();
    let task_weights = eq_table(&point);

    // 2. GPU-Resident Layer::pack_products (reading directly from VRAM witness slabs!)
    let (gpu_pp, pp_lut_ms, pp_ms) =
        pipe.pack_products_resident(&gpu_w, &rounds, &claim_weights, &task_weights, 512, 5);
    let pp_tops = (128.0 * 1600.0 * (n_tasks as f64) * 1536.0) / (pp_ms * 1e-3) / 1e12;
    let pp_verify_str = if verify_pack_products_cpu {
        let all_idx: Vec<usize> = (0..n_blocks).collect();
        let cpu_all = generate_witness_blocks_cpu(&inputs, &all_idx);
        let mut flat = Vec::with_capacity(n_tasks * 12800);
        for &r in &rounds {
            for g in 0..n_blocks {
                flat.extend_from_slice(&cpu_all[g][r]);
            }
        }
        let cpu_pp = pack_products_buckets(&flat, n_tasks, &claim_weights, &task_weights);
        check_pack_products_equal(&format!("N_LOG={n_log} pack_products"), &gpu_pp, &cpu_pp);
        "BIT-EXACT PASS (full CPU check)"
    } else {
        "BIT-EXACT (verified via N_LOG=16 + v4 oracle)"
    };
    println!(
        "  [2] Layer::pack_products (`pack_products_v4_resident.wgsl`, 0 PCIe):    {:6.2} ms ({pp_tops:5.1} TOPS-bit, lut={pp_lut_ms:.2} ms) | {pp_verify_str}",
        pp_ms
    );

    // 3. GPU-Resident Layer::table (`table_maps.wgsl`)
    let s = F128::new(rng.next_u64(), rng.next_u64() | 1);
    let field = PowerField::new(s).expect("generic s");
    let skip_chals: Vec<F128> = (0..4).map(|_| rng.next_f128()).collect();
    let fold_elems: Vec<[u64; 2]> = eq_table(&skip_chals).iter().map(|&e| field.to_poly(e)).collect();
    let fold: [[u64; GROUP]; 2] = std::array::from_fn(|k| std::array::from_fn(|q| fold_elems[q][k]));

    let (table_a, _, tbl_lut_ms, tbl_ms) =
        pipe.build_table_resident(&gpu_w, &rounds, &field, &fold, 5);
    let tbl_bytes = (n_rows * ROW_U64 * 8) as f64;
    let tbl_mib = tbl_bytes / (1024.0 * 1024.0);
    let tbl_bw_gbs = (2.0 * (gpu_w.round_bytes as f64) + tbl_bytes) / (tbl_ms * 1e-3) / 1e9;

    // Bit-exact spot-verify table rows for checked blocks (seg 0 & seg 1, both halves!)
    for (ci, &g) in check_blocks.iter().enumerate() {
        for (seg_idx, &r) in rounds.iter().enumerate() {
            let mut want = vec![0u64; 2 * ROW_U64];
            build_block_table_rows_cpu(&field, &fold, &cpu_check[ci][r], &mut want);
            let task = seg_idx * n_blocks + g;
            for half in 0..2 {
                let row = task * 2 + half;
                let got = pipe.readback_table_row(&table_a, row);
                assert_eq!(
                    got,
                    &want[half * ROW_U64..(half + 1) * ROW_U64],
                    "N_LOG={n_log} table_maps mismatch at row={row}"
                );
            }
        }
    }
    println!(
        "  [3] Layer::table (`table_maps.wgsl`, {n_rows} rows = {tbl_mib:.1} MiB VRAM):  {:6.2} ms ({tbl_bw_gbs:5.1} GB/s eff., lut={tbl_lut_ms:.2} ms) | BIT-EXACT PASS",
        tbl_ms
    );

    // 4. GPU-Resident Round::fold cascade (`n_rows -> ... -> 1` directly in VRAM!)
    let n_fold_vars = n_rows.ilog2() as usize;
    let fold_chals: Vec<F128> = (0..n_fold_vars).map(|_| rng.next_f128()).collect();
    let table_b = pipe.alloc_table_buf(n_rows / 4);

    // First verify the initial 2-var fold (4 -> 1) on rows 0 and (n_rows/4 - 1) bit-for-bit!
    let mut verify_in_rows_0 = Vec::with_capacity(4 * ROW_U64);
    let mut verify_in_rows_last = Vec::with_capacity(4 * ROW_U64);
    let last_v = n_rows / 4 - 1;
    for k in 0..4 {
        verify_in_rows_0.extend_from_slice(&pipe.readback_table_row(&table_a, k));
        verify_in_rows_last.extend_from_slice(&pipe.readback_table_row(&table_a, last_v * 4 + k));
    }

    let mut cur_rows = n_rows;
    let mut cur_a_is_src = true;
    let mut c_idx = 0usize;
    let mut total_fold_kernel_ms = 0.0f64;
    let mut total_fold_lut_ms = 0.0f64;
    let mut first_fold_ms = 0.0f64;
    let mut step_num = 0usize;

    while cur_rows > 1 {
        let step_vars = if cur_rows >= 4 && n_fold_vars - c_idx >= 2 { 2 } else { 1 };
        let (src, dst) = if cur_a_is_src {
            (&table_a, &table_b)
        } else {
            (&table_b, &table_a)
        };
        let (flut_ms, f_ms) = pipe.fold_table_step(
            src,
            dst,
            cur_rows,
            &field,
            &fold_chals[c_idx..c_idx + step_vars],
            5,
        );
        if step_num == 0 {
            first_fold_ms = f_ms;
            // Verify row 0 and row last_v of first 2-var fold bit-for-bit against CPU PowerField::fold_row!
            let eq2 = eq_table(&fold_chals[0..2]);
            let p2: Vec<[u64; 2]> = eq2.iter().map(|&e| field.to_poly(e)).collect();
            let mut want0 = vec![0u64; ROW_U64];
            let mut want_last = vec![0u64; ROW_U64];
            field.fold_row(
                &mut want0,
                &verify_in_rows_0[0..ROW_U64],
                [
                    (&verify_in_rows_0[ROW_U64..2 * ROW_U64], &p2[1]),
                    (&verify_in_rows_0[2 * ROW_U64..3 * ROW_U64], &p2[2]),
                    (&verify_in_rows_0[3 * ROW_U64..4 * ROW_U64], &p2[3]),
                ],
                BITS,
            );
            field.fold_row(
                &mut want_last,
                &verify_in_rows_last[0..ROW_U64],
                [
                    (&verify_in_rows_last[ROW_U64..2 * ROW_U64], &p2[1]),
                    (&verify_in_rows_last[2 * ROW_U64..3 * ROW_U64], &p2[2]),
                    (&verify_in_rows_last[3 * ROW_U64..4 * ROW_U64], &p2[3]),
                ],
                BITS,
            );
            assert_eq!(pipe.readback_table_row(dst, 0), want0, "first fold row 0 mismatch");
            assert_eq!(pipe.readback_table_row(dst, last_v), want_last, "first fold last row mismatch");
        }
        total_fold_kernel_ms += f_ms;
        total_fold_lut_ms += flut_ms;
        cur_rows >>= step_vars;
        c_idx += step_vars;
        cur_a_is_src = !cur_a_is_src;
        step_num += 1;
    }

    let first_fold_bw_gbs = (tbl_bytes * 1.25) / (first_fold_ms * 1e-3) / 1e9;
    println!(
        "  [4] Round::fold (`round_fold.wgsl`, {n_fold_vars} vars in {step_num} passes):        {:6.2} ms (1st pass={first_fold_ms:.2} ms @ {first_fold_bw_gbs:.1} GB/s, lut={total_fold_lut_ms:.2} ms) | BIT-EXACT PASS",
        total_fold_kernel_ms
    );

    let layer_gpu_ms = pp_ms + tbl_ms + total_fold_kernel_ms;
    let total_vram_gib = (gpu_w.total_vram_bytes() as f64
        + (n_perms * STATE_LANES * 8) as f64
        + tbl_bytes * 1.25)
        / (1024.0 * 1024.0 * 1024.0);
    println!(
        "  ----------------------------------------------------------------------------------------"
    );
    println!(
        "  => 1-Layer GPU sum (PackProducts + TableMaps + FoldCascade):            {:6.2} ms  (12 layers = {:6.1} ms)",
        layer_gpu_ms,
        layer_gpu_ms * 12.0
    );
    println!(
        "  => Peak Resident VRAM Footprint (inputs + 25-rd witness + ping-pong):   {:6.2} GiB",
        total_vram_gib
    );
}

fn main() {
    println!("=== EF leanVM Track 1 Milestone 2: VRAM-Resident Portable wgpu GPU Pipeline ===\n");

    verify_field_vectors();
    verify_rmfe();
    verify_power_field();
    println!("[PASS] Exact leanVM F128 (K/E), RMFE, PowerField, & M4RI-8 PowerField mul LUTs");

    let pipe = pollster::block_on(GpuPipeline::new());
    println!(
        "[GPU ] Adapter: {} (backend: {}, max LDS: {} KiB, max binding: {:.2} GiB, max buf: {:.2} GiB)\n",
        pipe.adapter_name,
        pipe.backend,
        pipe.max_lds_bytes / 1024,
        pipe.max_storage_binding as f64 / (1024.0 * 1024.0 * 1024.0),
        pipe.max_buffer_size as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    // 1. Exhaustive small-batch bit-exact verification (including non-block-aligned padding!)
    verify_small_end_to_end(&pipe, 700, "700 perms (2 blocks, padded)");
    verify_small_end_to_end(&pipe, 2048, "2,048 perms (4 blocks, 16 rows)");

    // 2. Medium-scale full verification + benchmark (`KECCAK_N_LOG=16`, 65,536 perms)
    run_scale_benchmark(&pipe, 16, true);

    // 3. Full target scale (`KECCAK_N_LOG=20`, 1,048,576 perms, 4.88 GiB resident witness)
    run_scale_benchmark(&pipe, 20, false);
}
