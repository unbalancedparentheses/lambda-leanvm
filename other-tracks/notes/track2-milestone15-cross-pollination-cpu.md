# Track 2 CPU Milestone 15: Track 1 M5 Cross-Pollination, GFNI `SkipEval`, `SplitEq` Direct-Spec WHIR & Coset-Parallel L1–L3 Commit

- **Date:** 2026-11-28
- **Hardware:** AMD Ryzen 9 9950X (16 physical cores / 32 SMT threads, Zen 5 AVX-512 + `VPCLMULQDQ` + `GFNI`), 100% idle during all A/B measurements
- **Scope:** `prototypes/keccak-warp-v1/` only (`0` changes to other tracks, `repos/`, or `formal/`)
- **Verification Gate:** `32/32` unit & E2E tests PASS (`RUSTFLAGS="-C target-cpu=native" cargo test --release --offline`), `KWARP_FORCE_SFOLD4=1` E2E PASS, `0` compiler warnings

---

## 1. Non-Negotiable PQ / QROM Cryptographic Invariants (100% Preserved)

- **Standard 24-round Ethereum Keccak-$f[1600]$** everywhere (inner GKR + terminal Merkle wrap).
- **Full `E256 = GF(2^256)` + `Keccak-384`** everywhere (outer + wrap; zero `E128` / Keccak-256 shortcuts; full `E256` transcripts and `20-bit` PoW grinding).
- **`BEEP m=2` ZERO MCA** (`Direct-Spec` linear folding, `BCIKS20` Johnson bound for Binary-RS, `CapacityMCA` for Factor-641 Binary-FRS).
- **Lean 4 union-bound wrap margin (`WarpLean/CapacityMCA.lean::warp_then_wrap_shared_ro_qrom`):** `+1` L0 query margin on both outer WHIR and terminal PQ Merkle-wrap proofs.
- **Distributed `WARP-8`** intact and verified by `e2e_xmss_warp_completeness_and_all_soundness_tamper_tests` & `e2e_merkle_only_warp_then_wrap_completeness_and_all_tamper_tests`.

---

## 2. Clean Isolated Fresh-Process Benchmark Matrix (Milestone 14 -> Milestone 15)

Every run is a separate fresh process (`KWARP_PROF=1 KWARP_MODE=... ./target/release/e2e_xmss`) with standalone raw-byte verification and exact `VmHWM` Peak RSS.

| Mode (`128b` QROM unless noted) | M14 Baseline | **M15 Result** | **Delta (Speedup)** | Exact Proof Size | Verify | Peak RSS |
|---|---|---|---|---|---|---|
| `direct_1400_r2_128` (`1,400` sigs) | `529.63 ms` (`2,643.4 sigs/s`) | **`479.80 ms` (`2,917.9 sigs/s`)** | **`-49.8 ms` (`1.10×`)** | `766.83 KiB` | `9.86 ms` | **`0.92 GiB`** |
| `direct_11200_r2_128` (`STORE_CW=1`) | `3,637.31 ms` (`3,079.2 sigs/s`) | **`3,182.21 ms` (`3,519.6 sigs/s`)** | **`-455.1 ms` (`1.14×`)** | `1,001.41 KiB` | `31.88 ms` | `6.19 GiB` |
| `direct_11200_r2_128` (`NOSTORE`) | `3,812.25 ms` (`2,937.9 sigs/s`) | **`3,326.98 ms` (`3,366.4 sigs/s`)** | **`-485.3 ms` (`1.15×`)** | `999.78 KiB` | `32.23 ms` | **`4.18 GiB`** |
| `direct_11200_r2_128` (`NOSTORE` + `K=12`) | `3,877.43 ms` (`2,888.5 sigs/s`) | **`3,405.19 ms` (`3,289.1 sigs/s`)** | **`-472.2 ms` (`1.14×`)** | `999.69 KiB` | `31.68 ms` | **`3.40 GiB`** |
| `direct_11200_r2_100` (`STORE_CW=1`, `100b`) | — | **`3,218.29 ms` (`3,480.1 sigs/s`)** | — | **`787.15 KiB`** | `30.43 ms` | `6.19 GiB` |
| `direct_11200_r2k6_wrap_128` (`< 1 MiB` Wrap) | `4,302.64 ms` (`2,603.1 sigs/s`) | **`3,669.07 ms` (`3,052.5 sigs/s`)** | **`-633.6 ms` (`1.17×`)** | **`974.58 KiB`** | `33.39 ms` | **`4.18 GiB`** |
| `direct_11200_r4_wrap_128` (`738 KiB` Wrap) | `4,967.54 ms` (`2,254.6 sigs/s`) | **`4,294.42 ms` (`2,608.0 sigs/s`)** | **`-673.1 ms` (`1.16×`)** | **`737.94 KiB`** | `31.47 ms` | **`4.56 GiB`** |

### Comparison vs EF's Live `leanVM` on This Exact Ryzen 9 9950X

| Prover (Ryzen 9 9950X, CPU-Only) | QROM Security | `1,400` Sigs | `11,200` Sigs | Peak RSS |
|---|---|---|---|---|
| EF `leanVM` (live `leanvm-bench`) | `62-bit` QROM | `740 ms` (`1,892 sigs/s`) | `6,359 ms` (`1,761.3 sigs/s`) | `3.31 GiB` |
| **M15 `direct_11200_r2_128` (`STORE_CW=1`)** | **Full `128-bit` QROM** | **`479.8 ms` (`1.54×` faster)** | **`3,182.2 ms` (`3,519.6 sigs/s` — `2.00×` faster!)** | `0.92 / 6.19 GiB` |
| **M15 `direct_11200_r2_128` (`NOSTORE`)** | **Full `128-bit` QROM** | `479.8 ms` | **`3,327.0 ms` (`3,366.4 sigs/s` — `1.91×` faster!)** | **`4.18 GiB`** |
| **M15 `direct_11200_r2_128` (`NOSTORE+K=12`)** | **Full `128-bit` QROM** | `479.8 ms` | **`3,405.2 ms` (`3,289.1 sigs/s` — `1.87×` faster!)** | **`3.40 GiB`** |
| **M15 `direct_11200_r2k6_wrap_128` (`974.6 KiB`)** | **Full `128-bit` QROM** | — | **`3,669.1 ms` (`3,052.5 sigs/s` — `1.73×` faster!)** | **`4.18 GiB`** |

---

## 3. Component-Level Breakdown (`direct_11200_r2_128`, Fresh M14 Re-Profile -> M15)

### `STORE_CW=1` (`6.19 GiB` RAM)

| Stage | Fresh M14 Baseline | **M15 Final** | **Delta** |
|---|---:|---:|---:|
| 1. Direct XMSS Witness | `60.4 ms` | `60.5 ms` | `+0.1 ms` |
| 2. Single Leaf Commit | `577.7 ms` | `558.6 ms` | **`-19.1 ms`** (`tree: 35.6 -> 21.3 ms`) |
| 3. Keccak GKR + Wiring | `2,115.2 ms` | `2,034.7 ms` | **`-80.5 ms`** (`12_layers: 1,755.1 -> 1,689.6 ms`) |
| 5. K-L0 BEEP WHIR | `937.5 ms` | `525.5 ms` | **`-412.0 ms` (`1.78×` faster!)** |
| **Total Prove** | **`3,693.6 ms`** (`3,637.3 ms` M14) | **`3,182.2 ms`** | **`-511.4 ms` (`-455.1 ms` vs M14)** |

### `NOSTORE` (`4.18 GiB` RAM)

| Stage | Fresh M14 Baseline | **M15 Final** | **Delta** |
|---|---:|---:|---:|
| 1. Direct XMSS Witness | `60.9 ms` | `57.9 ms` | `-3.0 ms` |
| 2. Single Leaf Commit | `473.0 ms` | `407.2 ms` | **`-65.8 ms`** (`ntt: 314.4 -> 285.1 ms`, `tree: 35.3 -> 20.0 ms`, alloc/drop `-37 ms`) |
| 3. Keccak GKR + Wiring | `2,224.5 ms` | `2,050.9 ms` | **`-173.6 ms`** (`12_layers: 1,755 -> 1,683.1 ms`) |
| 5. K-L0 BEEP WHIR | `1,218.9 ms` | `807.9 ms` | **`-411.0 ms` (`1.51×` faster!)** |
| **Total Prove** | **`3,978.4 ms`** (`3,812.3 ms` M14) | **`3,327.0 ms`** | **`-651.4 ms` (`-485.3 ms` vs M14)** |

---

## 4. Optimizations Implemented & A/B Verification Log

### A. `K-L0 BEEP WHIR` (`937.5 ms -> 525.5 ms`, **`-412 ms` / `1.78×` faster**)
1. **Coset-Parallel WHIR L1/L2/L3 Commit (`src/whir_decider.rs`):**
   - Granular profiling revealed WHIR `L3` (`msg = 512`, `1,024` cosets!) was taking **`80.3 ms`** and `L2` (`128` cosets) **`23.5 ms`** due to launching `3 * num_cosets = 3,072` Rayon parallel barriers on tiny `16 KiB` buffers.
   - Switching to a single coset-parallel Rayon loop (`num_cosets >= 8 && coset_elems <= 1 << 19`) slashed `L3 commit: 80.3 -> 2.5 ms` (`32×` faster!), `L2 commit: 23.5 -> 5.3 ms` (`4.4×` faster!), and also accelerated the PQ Merkle-wrap WHIR decider (`wrap: ~290 -> 215 ms` for `r2k6_wrap`, `143.8 ms` for `r4_wrap`).
2. **Parallel `pub_deltas` + Zero-Spill `r23` & `fold_4to1_and_pquad` (`src/whir_decider.rs`, `src/keccak_gkr.rs`):**
   - Profiling isolated a `~200 ms` single-threaded bottleneck iterating over `11,200 × 78 = 873,600` `pub_deltas` in `stream_linear_r01_from_k` (`120.8 -> 66.4 ms`), `stream_linear_r23_from_k` (`246.3 -> 86.4 ms`), `materialize_linear_after_stream` (`93.1 -> 77.6 ms`), and `build_direct_l0_eval` (`33.3 -> 10.3 ms`).
   - Replaced the `[E256x4Acc; 16]` (`6 KiB`) stack-spilled accumulator array in `stream_linear_r23_from_k` with a single-chunk register-resident fold, and tiled `fold_4to1_and_pquad_linear_e256` via zero-spill `accum_pquad_ee_16`.
3. **L2-Resident `SplitEq` + Paired 2-Row `GFNI` `DirectL0WeightEval` (`src/keccak_gkr.rs`, `src/keccak_gkr_hc2.rs`):**
   - Replaced `4 × 64 MiB = 256 MiB` of full `eq_*_p` tables in `DirectL0WeightEval` with `~480 KiB` L2-hot `SplitEq` tables evaluated 4-at-a-time in one `E256x4::mul` (eliminating `256 MiB` alloc/munmap + 64-way dTLB thrashing).
   - Added paired 2-row `apply_gfni_32x32_64_x2` (`build_dense_row_2x`), halving `vpbroadcastq` & matrix loads across `r01`, `r23`, `r0_only`, and `materialize`.
   - Result: `whir L0-BEEP-LINEAR` dropped from **`558.2 ms -> 287.8 ms` (`-270.4 ms` / `1.94×` faster!)**.

### B. Track 1 M5 Cross-Pollination & GFNI `SkipEval` in `HC2` GKR (`12_layers: 1,755 ms -> 1,683–1,690 ms`)
1. **`vpternlogq` (`0x96`) Fused Unreduced Accumulation (`src/field.rs`):**
   - Added `e128x4_mul_acc_unreduced` fusing `lo_acc ^= p0 ^ p1` and `hi_acc ^= mid ^ p1_shl1` via `_mm512_ternarylogic_epi64::<0x96>` (saves 6 XORs per `E256x4Acc::mul_acc` across both GKR and WHIR; `-29 ms` standalone win in WHIR).
   - Added `E256x4::xor3` using `vpternlogq::<0x96>`.
2. **`11 KiB` L1d-Hot AVX-512 `GFNI` `SkipEvalGfni256` (`src/keccak_gkr_hc2.rs`):**
   - Replaced the `360 KiB` (`2 × 180 KiB`) L2-thrashing `PolyEval256` LUTs in Phase 2 (`skip_mixed_segment` / `skip_mixed_both_segments`) with a fused `44 × 32` (`11.2 KiB`) AVX-512 `GFNI` matrix consuming `reconstruct_half_planes`'s native byte-planes directly into `[E256x4; 16]` (eliminating `18` `transpose_bytes_8x32` calls per block, `360 KiB` per-layer LUT allocs, and L2 eviction of `AdvanceScratch`!).
   - Result: `L1 p2` dropped **`39.4 -> 33.2–34.6 ms`** (`-5 to -6 ms/layer` = **`-65 ms` across 12 layers!**).
3. **Paired 2-Pair Phase 1 `ProductSums256`, Paired `RowMaps256`, Exact 3-Product `F(t)` Identity & 1-Lane Fused `chi+iota+theta_c` (`src/keccak_gkr_hc2.rs`):**
   - Paired `ProductSums256::block_sums_acc` (`L1 p1: 34.8 -> 30.6 ms`, `-4.2 ms/layer`) eliminating `49 KiB` `s.out`.
   - Exact 3-product Cyclic-5 `F(t)` identity reducing `quad_sums` from `30 -> 24` `E256x4` muls (`-20%`).
   - Hoisted `x == 0` Iota, raw-pointer fused `bitsliced_chi_iota_and_theta_c_512` (processed **1 lane at a time** — see A/B lesson below!) + split-run `bitsliced_linear_from_c_512`.

### C. Single Leaf Commit, Bottom-3 AVX-512 NTT & Zero-Copy `MerkleTree` (`src/ntt.rs`, `src/merkle.rs`, `src/warp.rs`, `src/keccak384.rs`)
1. **Zero-Copy `MerkleTree::build_with_leaf_writer` (`src/merkle.rs`):**
   - Allocates `nodes` (`2 * num_leaves`) once and writes leaf digests directly into `&mut nodes[num_leaves..]` inside `commit_witness_only_with_scratch`, `commit_witness_rs_no_store`, and WHIR intermediate commits — eliminating the separate `192 MiB` `leaf_digests` allocation, parallel copy, and `munmap` (`tree: 35.6 -> 20.0–21.3 ms`, plus `-35 ms` alloc/drop elimination!).
2. **Fused Bottom-3-Level (`levels 2, 1, 0`) 16-Wide AVX-512 `VPCLMULQDQ` Additive NTT (`src/ntt.rs`):**
   - Replaces scalar `level 0, 1` loops, `K4` `level 2`, and 2 of 3 L1d passes in `finish_l1_block_k` with a single 16-wide AVX-512 `VPCLMULQDQ` pass, plus explicit AVX-512 `_mm512_xor_si512` fast paths for `tw == K::ZERO` / `K::ONE` (`COMMIT-NOSTORE ntt: 314.4 -> 285.1 ms`).
3. **Fused Single-Read `hash_and_transpose_leaf_384_x8_from_lanes_k` (`src/keccak384.rs`, `src/warp.rs`):**
   - Loads each 64-lane × 8-column tile once into L1d, feeding both 8-way AVX-512 Keccak-384 and an AVX-512 8×8 `u64` transpose.

### D. Important A/B Lessons (Reverted / Tuned Immediately)
1. **5-Lane-Simultaneous `chi+iota+theta_c` 4K-Aliasing Conflict (`+63 ms` regression -> FIXED):** Processing all 5 `y in 0..5` lanes in one inner `z in 0..64` loop created 20 active streams at exact `4,096 B` multiples (exceeding Zen 5's 12-way L1d associativity). Switching to 1 lane at a time (`for x { for y { for z } }`) with L1d-hot `4 KiB` `c[cb..cb+64]` eliminated the conflict while keeping the fused Theta-`c` win.
2. **Splitting `extend8_9_unrolled` in `SkipScratch256` (`+16.5 ms/layer` regression -> REVERTED):** Recomputing the `e`-half ternary XORs twice cost more than the register pressure saved; reverted immediately and instead won `-6 ms/layer` via `SkipEvalGfni256`.
3. **Linux THP (`MADV_HUGEPAGE`) on Burst First-Touch Buffers (`+111 ms` regression -> REVERTED):** Applying `alloc_thp_uninit` to burst first-touch buffers (`enc_coset` `1 GiB`, `codeword_cols` `2 GiB`, `open_rs_k_leaves_streaming` `512 MiB`, `wiring out_cols` `256 MiB`) triggered Linux kernel THP compaction lock contention across 32 threads (`+53 ms` NTT, `+12 ms` hash, `+26 ms` NOSTORE open, `+20 ms` wiring). Reverted all four back to `alloc_huge_uninit` while keeping `alloc_thp_uninit` strictly for long-lived multi-pass GKR buffers (`BlockWitness` & `ScratchE256`).
4. **`KWARP_CKPT_K` Sweep (`K=6` vs `K=4` vs `K=3`):** `K=6` (`2,059 ms` GKR, `6.18 GiB` RSS) is the exact Pareto optimum vs `K=4` (`2,052 ms`, `6.96 GiB`) and `K=3` (`2,113 ms`, `7.74 GiB`); `K=12` remains available via `KWARP_CKPT_K=12` for **`3.40 GiB` Peak RSS at `3,405 ms` (`3,289 sigs/s`)**.
