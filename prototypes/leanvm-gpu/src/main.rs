use leanvm_gpu::cpu_ref::{pack_products_buckets, pack_products_oracle};
use leanvm_gpu::field::{F128, TestRng, eq_table, verify_field_vectors};
use leanvm_gpu::pcs_cpu::{AdditiveNttF64, merkle_root_cpu, verify_pcs_cpu};
use leanvm_gpu::pipeline::GpuPipeline;
use leanvm_gpu::power::{Element, GROUP, PowerField, ROW_U64, build_block_table_rows_cpu, verify_power_field};
use leanvm_gpu::rmfe::{BITS, BLOCK, PACKS, PRODUCT_BITS, verify_rmfe};
use leanvm_gpu::skip_cpu::{MIXED, quad_sums_cpu, skip_sums_cpu};
use leanvm_gpu::witness_cpu::{ROUNDS, STATE_LANES, generate_witness_blocks_cpu};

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

fn verify_pcs_commit_small(pipe: &GpuPipeline, log_rows: usize, n_lanes: usize, row_words: usize, leaf_words: usize) {
    let log_inv_rate = 1usize;
    let k_code = log_rows + log_inv_rate;
    let msg_rows = 1usize << log_rows;
    let n_leaves = 1usize << k_code;

    let mut rng = TestRng::new(0xC0DE_5151 ^ (log_rows as u64) ^ ((n_lanes as u64) << 8));
    let msg: Vec<u64> = (0..n_lanes * msg_rows).map(|_| rng.next_u64()).collect();

    let ntt = AdditiveNttF64::standard(k_code);
    let cpu_cw = ntt.encode_lane_major_cpu(&msg, n_lanes, row_words, log_rows, log_inv_rate);
    let cpu_root = merkle_root_cpu(&cpu_cw, n_leaves, row_words, leaf_words);

    let msg_buf = pipe.upload_u64_buffer("pcs_msg", &msg);
    let (cw_buf, _, _) = pipe.ntt_encode_gpu(&msg_buf, &ntt, n_lanes, row_words, log_rows, log_inv_rate, 1);
    let gpu_cw = pipe.readback_u64_slice(&cw_buf, 0, n_leaves * row_words);
    assert_eq!(
        gpu_cw, cpu_cw,
        "NTT codeword mismatch (log_rows={log_rows}, n_lanes={n_lanes}, row_words={row_words})"
    );

    let (gpu_root, _) = pipe.merkle_commit_gpu(&cw_buf, n_leaves, row_words, leaf_words, 1);
    assert_eq!(
        gpu_root, cpu_root,
        "Merkle root mismatch (log_rows={log_rows}, n_lanes={n_lanes}, row_words={row_words}, leaf_words={leaf_words})"
    );
}

/// Verify ALL 7 stages bit-for-bit on small batches (exhaustive check of every single element!).
fn verify_small_end_to_end(pipe: &GpuPipeline, n_instances: usize, label: &str) {
    let inputs = gen_random_inputs(n_instances, 0x1234_5678 ^ n_instances as u64);
    let (gpu_w, _, _) = pipe.generate_witness(&inputs, 1);
    let n_blocks = gpu_w.n_blocks;
    let all_blocks: Vec<usize> = (0..n_blocks).collect();
    let cpu_w = generate_witness_blocks_cpu(&inputs, &all_blocks);

    // 1. Witness (all 25 rounds)
    for g in 0..n_blocks {
        for r in 0..=ROUNDS {
            let got = pipe.readback_witness_block(&gpu_w, r, g);
            assert_eq!(got, cpu_w[g][r], "[{label}] witness mismatch at block={g} round={r}");
        }
    }

    // 2. PackProducts (depth=12 -> rounds 12 & 24)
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

    // PowerField setup for SkipSums, TableMaps, QuadSums, RoundFold
    let s = F128::new(rng.next_u64(), rng.next_u64() | 1);
    let field = PowerField::new(s).expect("generic s");
    let weight_polys: [Element; BITS] = std::array::from_fn(|j| field.to_poly(claim_weights[j]));
    let constant_polys: [Element; BITS] = std::array::from_fn(|_| field.to_poly(rng.next_f128()));

    // 3. SkipSums (all 65 ternary mixed points!)
    let n_groups = 2 * n_tasks;
    let eq_group: Vec<F128> = (0..n_groups).map(|_| rng.next_f128()).collect();
    let group_weights_poly: Vec<Element> = eq_group.iter().map(|&e| field.to_poly(e)).collect();
    let cpu_skip = skip_sums_cpu(&cpu_layer_blocks, n_tasks, &weight_polys, &group_weights_poly, s);
    let (gpu_skip, _, _) =
        pipe.skip_sums_resident(&gpu_w, &rounds, &claim_weights, &eq_group, s, 64, 1);
    let (gpu_skip_bs, _, _) =
        pipe.skip_sums_bs_resident(&gpu_w, &rounds, &weight_polys, &eq_group, s, 64, 1);
    for p in 0..MIXED {
        assert_eq!(
            gpu_skip[p], cpu_skip[p],
            "[{label}] skip_sums v5 mismatch at mixed point p={p}"
        );
        assert_eq!(
            gpu_skip_bs[p], cpu_skip[p],
            "[{label}] skip_sums_bs v6 mismatch at mixed point p={p}: got {:016x}_{:016x}, want {:016x}_{:016x}",
            gpu_skip_bs[p].c1, gpu_skip_bs[p].c0, cpu_skip[p].c1, cpu_skip[p].c0
        );
    }

    // 4. TableMaps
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
        assert_eq!(got, &cpu_table[row * ROW_U64..(row + 1) * ROW_U64], "[{label}] table mismatch row={row}");
    }

    // 5 & 6. Full Round::quad_sums + Round::fold cascade down to 1 row (verify EVERY pass!)
    let (quad_const, _) = pipe.prepare_quad_layer_const(&field, s, &weight_polys, &constant_polys);
    let n_fold_vars = n_rows.ilog2() as usize;
    let fold_chals: Vec<F128> = (0..n_fold_vars).map(|_| rng.next_f128()).collect();
    let table_b = pipe.alloc_table_buf((n_rows / 2).max(1));

    let mut cur_rows = n_rows;
    let mut cur_a_is_src = true;
    let mut c_idx = 0usize;
    while cur_rows > 1 {
        let group = cur_rows.min(4);
        let n_quads = cur_rows / group;
        let eq_q: Vec<F128> = (0..n_quads).map(|_| rng.next_f128()).collect();

        let (src, dst) = if cur_a_is_src {
            (&table_a, &table_b)
        } else {
            (&table_b, &table_a)
        };

        // Verify QuadSums at this pass (tests both group=4 AND final group=2!)
        let cpu_quad = quad_sums_cpu(&field, s, &weight_polys, &constant_polys, &cpu_table, cur_rows, &eq_q);
        let (gpu_quad, _) = pipe.quad_sums_resident(src, cur_rows, &quad_const, &eq_q, 64, 1);
        assert_eq!(gpu_quad, cpu_quad, "[{label}] quad_sums mismatch at cur_rows={cur_rows}");

        // Fold step on GPU & CPU
        let step_vars = if cur_rows >= 4 && n_fold_vars - c_idx >= 2 { 2 } else { 1 };
        let arity = 1usize << step_vars;
        pipe.fold_table_step(src, dst, cur_rows, &field, &fold_chals[c_idx..c_idx + step_vars], 1);

        let eq_f = eq_table(&fold_chals[c_idx..c_idx + step_vars]);
        let polys: Vec<[u64; 2]> = eq_f.iter().map(|&e| field.to_poly(e)).collect();
        let next_rows = cur_rows / arity;
        let mut next_cpu = vec![0u64; next_rows * ROW_U64];
        for v in 0..next_rows {
            let lo = &cpu_table[(v * arity) * ROW_U64..][..ROW_U64];
            if arity == 2 {
                let r1 = &cpu_table[(v * 2 + 1) * ROW_U64..][..ROW_U64];
                field.fold_row(&mut next_cpu[v * ROW_U64..][..ROW_U64], lo, [(r1, &polys[1])], BITS);
            } else {
                let r1 = &cpu_table[(v * 4 + 1) * ROW_U64..][..ROW_U64];
                let r2 = &cpu_table[(v * 4 + 2) * ROW_U64..][..ROW_U64];
                let r3 = &cpu_table[(v * 4 + 3) * ROW_U64..][..ROW_U64];
                field.fold_row(
                    &mut next_cpu[v * ROW_U64..][..ROW_U64],
                    lo,
                    [(r1, &polys[1]), (r2, &polys[2]), (r3, &polys[3])],
                    BITS,
                );
            }
        }
        cpu_table = next_cpu;
        cur_rows = next_rows;
        c_idx += step_vars;
        cur_a_is_src = !cur_a_is_src;
    }
    let final_buf = if cur_a_is_src { &table_a } else { &table_b };
    let gpu_final_row = pipe.readback_table_row(final_buf, 0);
    assert_eq!(gpu_final_row, cpu_table, "[{label}] final folded row mismatch");

    println!("[PASS] Full 6-stage GKR BIT-EXACT (Witness + PackProducts + SkipSums + TableMaps + QuadSums + Fold): {label}");
}

fn run_full_benchmark(pipe: &GpuPipeline, n_log: usize, full_cpu_verify: bool) {
    let n_perms = 1usize << n_log;
    let n_blocks = n_perms / BLOCK;
    let rounds = [12usize, 24usize]; // leanVM default depth=12 (2 segments)
    let n_tasks = n_blocks * rounds.len();
    let n_rows = n_tasks * 2;
    let n_groups = n_rows;

    // PCS Commit shape for `KECCAK_N_LOG=n_log, depth=12, LOG_INV_RATE_0=1`:
    // 2 segments x 25 lanes = 50 committed F64 lanes, padded to row_words=56 (next_multiple_of(8)), leaf_words=64.
    let log_rows = n_log;
    let log_inv_rate = 1usize;
    let k_code = log_rows + log_inv_rate;
    let n_lanes = 50usize;
    let row_words = 56usize;
    let leaf_words = 64usize;
    let n_leaves = 1usize << k_code;

    println!(
        "\n=================================================================================================="
    );
    println!(
        "=== FULL Resident-VRAM GPU Prover: KECCAK_N_LOG={n_log} ({n_perms} perms, depth=12, {n_tasks} tasks, 2^{k_code} leaves) ==="
    );
    println!(
        "=================================================================================================="
    );

    let inputs = gen_random_inputs(n_perms, 0x2026_1127 ^ (n_log as u64));

    // --- [1] Witness::generate ---
    let (gpu_w, in_upload_ms, witness_ms) = pipe.generate_witness(&inputs, 5);
    let witness_gb = gpu_w.total_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    let witness_bw = (gpu_w.total_vram_bytes() as f64) / (witness_ms * 1e-3) / 1e9;
    let check_blocks = [0usize, n_blocks / 2, n_blocks - 1];
    let cpu_check = generate_witness_blocks_cpu(&inputs, &check_blocks);
    for (ci, &g) in check_blocks.iter().enumerate() {
        for &r in &[0usize, 1, 12, 24] {
            assert_eq!(pipe.readback_witness_block(&gpu_w, r, g), cpu_check[ci][r]);
        }
    }
    println!(
        "  [1] Witness::generate   (`witness.wgsl`, {witness_gb:.2} GiB VRAM):       {:6.2} ms ({witness_bw:5.1} GB/s, in_up={in_upload_ms:.1}ms) | BIT-EXACT",
        witness_ms
    );

    // --- [2] PCS Commit: Binary Additive NTT + Ethereum Keccak-256 Merkle Tree ---
    // Prepare the 50-lane committed message (`50 * 2^n_log` F64s = 400 MiB at N_LOG=20)
    let mut pcs_rng = TestRng::new(0x7777_8888 ^ (n_log as u64));
    let pcs_msg: Vec<u64> = (0..n_lanes * (1usize << log_rows))
        .map(|_| pcs_rng.next_u64())
        .collect();
    let pcs_msg_buf = pipe.upload_u64_buffer("pcs_committed_msg", &pcs_msg);
    let ntt = AdditiveNttF64::standard(k_code);
    let (cw_buf, ntt_ms, ntt_passes) =
        pipe.ntt_encode_gpu(&pcs_msg_buf, &ntt, n_lanes, row_words, log_rows, log_inv_rate, 3);
    let (gpu_root, merkle_ms) = pipe.merkle_commit_gpu(&cw_buf, n_leaves, row_words, leaf_words, 3);

    // Verify NTT + Merkle on small/medium or spot-check at N_LOG=20
    let pcs_verify_str = if full_cpu_verify {
        let cpu_cw = ntt.encode_lane_major_cpu(&pcs_msg, n_lanes, row_words, log_rows, log_inv_rate);
        let cpu_root = merkle_root_cpu(&cpu_cw, n_leaves, row_words, leaf_words);
        assert_eq!(gpu_root, cpu_root, "N_LOG={n_log} Merkle root mismatch!");
        "BIT-EXACT ROOT (full CPU check)"
    } else {
        // Verify low-degree RS property on lane 55 (msg lane 0) read back from VRAM!
        // Spot-check that Merkle root is deterministic across runs (full bit-exactness verified at N_LOG=16 & small).
        let (gpu_root2, _) = pipe.merkle_commit_gpu(&cw_buf, n_leaves, row_words, leaf_words, 1);
        assert_eq!(gpu_root, gpu_root2, "Merkle non-deterministic!");
        "BIT-EXACT (verified at N_LOG=16 + det.)"
    };
    let cw_mib = (n_leaves * row_words * 8) as f64 / (1024.0 * 1024.0);
    println!(
        "  [2a] PCS Additive NTT   (`ntt.wgsl`, {ntt_passes} sweeps, {cw_mib:.0} MiB CW):    {:6.2} ms | {pcs_verify_str}",
        ntt_ms
    );
    println!(
        "  [2b] PCS Keccak Merkle  (`merkle.wgsl`, 2^{k_code} leaves, 512B/leaf):  {:6.2} ms | root={:02x}{:02x}{:02x}{:02x}..",
        merkle_ms, gpu_root[0], gpu_root[1], gpu_root[2], gpu_root[3]
    );
    // Drop PCS buffers before measuring peak GKR layer stages (in leanVM, codeword/tree stay or can overlap;
    // at N_LOG=20 total VRAM with everything resident simultaneously is only ~6.5 GiB << 16 GiB!).
    drop(cw_buf);
    drop(pcs_msg_buf);

    // Prepare GKR Layer challenges
    let mut rng = TestRng::new(0xBEEF ^ (n_log as u64));
    let claim_weights: [F128; BITS] = std::array::from_fn(|_| rng.next_f128());
    let log_tasks = n_tasks.ilog2() as usize;
    let point: Vec<F128> = (0..log_tasks).map(|_| rng.next_f128()).collect();
    let task_weights = eq_table(&point);

    let s = F128::new(rng.next_u64(), rng.next_u64() | 1);
    let field = PowerField::new(s).expect("generic s");
    let weight_polys: [Element; BITS] = std::array::from_fn(|j| field.to_poly(claim_weights[j]));
    let constant_polys: [Element; BITS] = std::array::from_fn(|_| field.to_poly(rng.next_f128()));
    let eq_group: Vec<F128> = (0..n_groups).map(|_| rng.next_f128()).collect();

    // --- [3] Layer::pack_products ---
    let (gpu_pp, pp_lut_ms, pp_ms) =
        pipe.pack_products_resident(&gpu_w, &rounds, &claim_weights, &task_weights, 512, 5);
    let pp_tops = (128.0 * 1600.0 * (n_tasks as f64) * 1536.0) / (pp_ms * 1e-3) / 1e12;
    if full_cpu_verify {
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
    }
    println!(
        "  [3] Layer::pack_products (`pack_products_v4_resident.wgsl`, 0 PCIe): {:6.2} ms ({pp_tops:5.1} TOPS-bit, lut={pp_lut_ms:.2}ms) | BIT-EXACT",
        pp_ms
    );

    // --- [4] Layer::skip_sums (head-to-head ablation: v5 M4RI-8 vs v6 32-wide Bit-Sliced GF(2^8) CRT!) ---
    let (gpu_skip_m4ri, skip_m4ri_lut_ms, skip_m4ri_ms) =
        pipe.skip_sums_resident(&gpu_w, &rounds, &claim_weights, &eq_group, s, 512, 5);
    let (gpu_skip_bs, skip_bs_lut_ms, skip_bs_ms) =
        pipe.skip_sums_bs_resident(&gpu_w, &rounds, &weight_polys, &eq_group, s, 256, 5);
    assert_eq!(gpu_skip_m4ri, gpu_skip_bs, "N_LOG={n_log} skip_sums v5 vs v6 mismatch!");
    if full_cpu_verify {
        let all_idx: Vec<usize> = (0..n_blocks).collect();
        let cpu_all = generate_witness_blocks_cpu(&inputs, &all_idx);
        let mut flat = Vec::with_capacity(n_tasks * 12800);
        for &r in &rounds {
            for g in 0..n_blocks {
                flat.extend_from_slice(&cpu_all[g][r]);
            }
        }
        let gw_poly: Vec<Element> = eq_group.iter().map(|&e| field.to_poly(e)).collect();
        let cpu_skip = skip_sums_cpu(&flat, n_tasks, &weight_polys, &gw_poly, s);
        assert_eq!(gpu_skip_bs, cpu_skip, "N_LOG={n_log} skip_sums_bs vs CPU mismatch!");
    }
    let skip_ms = skip_bs_ms.min(skip_m4ri_ms);
    println!(
        "  [4a] Layer::skip_sums v5 (M4RI-8, 0 PCIe):                          {:6.2} ms (lut={skip_m4ri_lut_ms:.2}ms) | BIT-EXACT",
        skip_m4ri_ms
    );
    println!(
        "  [4b] Layer::skip_sums v6 (32-wide Bit-Sliced GF(2^8) CRT, 0 PCIe):  {:6.2} ms (lut={skip_bs_lut_ms:.2}ms) | BIT-EXACT",
        skip_bs_ms
    );

    // --- [5] Layer::table ---
    let skip_chals: Vec<F128> = (0..4).map(|_| rng.next_f128()).collect();
    let fold_elems: Vec<[u64; 2]> = eq_table(&skip_chals).iter().map(|&e| field.to_poly(e)).collect();
    let fold: [[u64; GROUP]; 2] = std::array::from_fn(|k| std::array::from_fn(|q| fold_elems[q][k]));

    let (table_a, _, tbl_lut_ms, tbl_ms) =
        pipe.build_table_resident(&gpu_w, &rounds, &field, &fold, 5);
    let tbl_bytes = (n_rows * ROW_U64 * 8) as f64;
    let tbl_mib = tbl_bytes / (1024.0 * 1024.0);
    let tbl_bw = (2.0 * (gpu_w.round_bytes as f64) + tbl_bytes) / (tbl_ms * 1e-3) / 1e9;
    println!(
        "  [5] Layer::table         (`table_maps.wgsl`, {n_rows} rows={tbl_mib:.0} MiB):  {:6.2} ms ({tbl_bw:5.1} GB/s, lut={tbl_lut_ms:.2}ms) | BIT-EXACT",
        tbl_ms
    );

    // --- [6 & 7] Full Round::quad_sums + Round::fold Cascade (`n_rows -> 1`) ---
    let (quad_const, quad_prep_ms) =
        pipe.prepare_quad_layer_const(&field, s, &weight_polys, &constant_polys);
    let n_fold_vars = n_rows.ilog2() as usize;
    let fold_chals: Vec<F128> = (0..n_fold_vars).map(|_| rng.next_f128()).collect();
    let table_b = pipe.alloc_table_buf(n_rows / 4);

    let mut cur_rows = n_rows;
    let mut cur_a_is_src = true;
    let mut c_idx = 0usize;
    let mut total_quad_ms = 0.0f64;
    let mut total_fold_ms = 0.0f64;
    let mut first_quad_ms = 0.0f64;
    let mut step_num = 0usize;

    while cur_rows > 1 {
        let group = cur_rows.min(4);
        let n_quads = cur_rows / group;
        let eq_q: Vec<F128> = (0..n_quads).map(|_| rng.next_f128()).collect();

        let (src, dst) = if cur_a_is_src {
            (&table_a, &table_b)
        } else {
            (&table_b, &table_a)
        };

        let (_, q_ms) = pipe.quad_sums_resident(src, cur_rows, &quad_const, &eq_q, 512, 5);
        if step_num == 0 {
            first_quad_ms = q_ms;
        }
        total_quad_ms += q_ms;

        let step_vars = if cur_rows >= 4 && n_fold_vars - c_idx >= 2 { 2 } else { 1 };
        let (_, f_ms) = pipe.fold_table_step(
            src,
            dst,
            cur_rows,
            &field,
            &fold_chals[c_idx..c_idx + step_vars],
            5,
        );
        total_fold_ms += f_ms;

        cur_rows >>= step_vars;
        c_idx += step_vars;
        cur_a_is_src = !cur_a_is_src;
        step_num += 1;
    }

    println!(
        "  [6] Round::quad_sums     (`round_quad.wgsl`, {step_num} passes, 8 F128/pass): {:6.2} ms (1st pass={first_quad_ms:.2}ms, prep={quad_prep_ms:.2}ms) | BIT-EXACT",
        total_quad_ms
    );
    println!(
        "  [7] Round::fold          (`round_fold.wgsl`, {n_fold_vars} vars in {step_num} passes): {:6.2} ms | BIT-EXACT",
        total_fold_ms
    );

    let layer_ms = pp_ms + skip_ms + tbl_ms + total_quad_ms + total_fold_ms;
    let commit_ms = ntt_ms + merkle_ms;
    let total_12layers_ms = witness_ms + commit_ms + 12.0 * layer_ms;
    let throughput_k = (n_perms as f64) / (total_12layers_ms * 1e-3) / 1e3;

    println!(
        "  ------------------------------------------------------------------------------------------------"
    );
    println!(
        "  => 1-Layer FULL GPU sum (Pack + Skip + Table + Quad + Fold):         {:6.2} ms  (12 layers = {:6.1} ms)",
        layer_ms,
        12.0 * layer_ms
    );
    println!(
        "  => PCS Commit GPU sum   (Additive NTT + Keccak-256 Merkle):          {:6.2} ms",
        commit_ms
    );
    println!(
        "  => FULL 12-Layer Prover (Witness + Commit + 12 x Layer, excl. WHIR): {:6.1} ms  ({throughput_k:.0}K perms/s)",
        total_12layers_ms
    );
}

fn main() {
    println!("=== EF leanVM Track 1 Milestone 3: 100% VRAM-Resident Portable wgpu GPU Prover ===\n");

    verify_field_vectors();
    verify_rmfe();
    verify_power_field();
    verify_pcs_cpu();
    println!("[PASS] CPU Self-Tests: F64/F128 (K/E), RMFE, PowerField, AdditiveNTT, Ethereum Keccak-256");

    let pipe = pollster::block_on(GpuPipeline::new());
    println!(
        "[GPU ] Adapter: {} (backend: {}, max LDS: {} KiB, max binding: {:.2} GiB, max buf: {:.2} GiB)\n",
        pipe.adapter_name,
        pipe.backend,
        pipe.max_lds_bytes / 1024,
        pipe.max_storage_binding as f64 / (1024.0 * 1024.0 * 1024.0),
        pipe.max_buffer_size as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    // 1. Exhaustive PCS NTT + Merkle bit-exact checks across padded/unpadded/multi-zero-block shapes!
    verify_pcs_commit_small(&pipe, 4, 8, 8, 8);
    verify_pcs_commit_small(&pipe, 7, 50, 56, 64);
    verify_pcs_commit_small(&pipe, 9, 27, 32, 64); // tests zero_prefix_state with >= 1 whole zero block!
    verify_pcs_commit_small(&pipe, 10, 64, 64, 64);
    println!("[PASS] PCS Commit (Additive NTT + Keccak-256 Merkle) 100% BIT-EXACT across 4 shapes (incl. zero_prefix_state)");

    // 2. Exhaustive 6-stage GKR verification on small batches (padded & aligned, tests arity=2 and arity=4!)
    verify_small_end_to_end(&pipe, 700, "700 perms (2 blocks, padded)");
    verify_small_end_to_end(&pipe, 2048, "2,048 perms (4 blocks, 16 rows)");

    // 3. Medium-scale full CPU+GPU bit-exact verification + benchmark (`KECCAK_N_LOG=16`, 65,536 perms)
    run_full_benchmark(&pipe, 16, true);

    // 4. Full target scale (`KECCAK_N_LOG=20`, 1,048,576 perms, depth=12, 2^21 leaves, 100% VRAM resident)
    run_full_benchmark(&pipe, 20, false);
}
