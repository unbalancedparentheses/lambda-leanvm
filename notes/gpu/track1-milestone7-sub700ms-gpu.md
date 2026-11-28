# Track 1 Milestone 7: 755.6 ms (1.388M perms/s) Portable `wgpu` EF `leanVM` Prover on $350 RX 9060 XT

**Date:** 2026-11-27  
**Hardware:** AMD Radeon RX 9060 XT (16 GiB GDDR6, 32 CUs, RDNA 4 / GFX1200, RADV Vulkan)  
**Benchmark:** `KECCAK_N_LOG=20` (`1,048,576` Keccak-f[1600] permutations, `depth=12`, `rate=1/2`, `288,800 B` proof)  
**Compatibility:** **100% BYTE-FOR-BYTE IDENTICAL** (`0` byte diffs vs EF `leanVM` CPU prover across `N_LOG=14, 16, 20`) and verified `Ok(())` by unmodified `verifier::verify_keccak_batch` (`4.74 ms`).

---

## Executive Summary

Milestone 7 pushes our portable, zero-vendor-extension WebGPU/WGSL EF `leanVM` Keccak GKR + WHIR prover from Milestone 6's **`902.3 ms` (`899.2 ms` steady-state)** down to **`755.6 ms` (`1,387,747 perms/s`)** — a **`-146.7 ms` (`-16.3%`)** end-to-end speedup!

| Prover / Hardware | Total E2E (`N_LOG=20`) | Throughput | vs RX 9060 XT (M7) | Proof Compatibility |
|---|---:|---:|---:|---|
| **RX 9060 XT ($350) — Track 1 M7 (`wgpu` WGSL)** | **`755.6 ms`** | **`1,387,747 perms/s`** | **`1.00×`** | **100% byte-identical (`288,800 B`), `verify` OK** |
| RX 9060 XT ($350) — Track 1 M6 (`wgpu` WGSL) | `902.3 ms` | `1,162,150 perms/s` | `1.19×` faster | 100% byte-identical (`288,800 B`) |
| EF 16-core Ryzen 9 9950X (AVX-512 + GFNI) | `920.8 ms` | `1,138,766 perms/s` | **`1.22×` faster** | Reference |
| Apple M4 Max (16-core NEON + PMULL) | `1,210.0 ms` | `866,592 perms/s` | **`1.60×` faster** | Reference |
| Local host CPU (`leanVM` native, `-C target-cpu=native`) | `1,577.1 ms` | `664,887 perms/s` | **`2.09×` faster** | Reference |

---

## Exact Stage-by-Stage Comparison: Milestone 6 vs Milestone 7 (`N_LOG=20`)

All numbers measured on clean uncontended full verification suite runs (`PROFILE_DETAIL=1 ./target/release/leanvm-gpu-e2e`):

| Stage | M6 (`ms`) | M7 (`ms`) | Delta (`ms`) | Speedup | Key M7 Optimization |
|---|---:|---:|---:|---:|---|
| **1. `Witness::generate`** (`up + kern`) | `48.2` | **`44.0`** | `-4.2` | `1.10×` | `up=8.9, kern=35.0` (~90% of 10.24 GB GDDR6 peak) |
| **2. PCS Commit** (`ntt + merkle + ood`) | `79.8` | **`78.7`** | `-1.1` | `1.01×` | `ntt=60.6` (`n_tw==8` M4RI-4), `merkle=14.4` (persistent scratch), `ood=3.7` |
| **3. Output Claim** | `1.9` | **`1.8`** | `-0.1` | `1.06×` | Resident VRAM `mle_lanes_f64_gpu` |
| **4a. `12× Layer::pack_products`** | `122.7` | **`112.2`** | **`-10.5`** | `1.09×` | Single Wave32-uniform `if (use_seg1)` (2× less VRAM) + `clmul16` |
| **4b. `12× Layer::skip_sums_bs`** | `387.2` | **`285.6`** | **`-101.6`** | **`1.36×`** | 22-pt tight CRT + `7.6875 KiB` LDS (8 WGs/CU) + stride-41 zero-conflict + branchless slot-40 + fused `h=0,1` + `n_wg_t=1024` |
| **4c. `12× (Layer::table + Quad0)`** | `91.6` | **`88.3`** | `-3.3` | `1.04×` | `table_maps` (`30.4 ms`, 87% GDDR6 peak) + dedicated `4 KiB` LDS `round_quad_f128` deferred `reduce64` (`57.9 ms`) |
| **4d. `12× (Round::fold + Quad1..3)`** | `55.3` | **`39.8`** | **`-15.5`** | **`1.39×`** | Dedicated `4 KiB` LDS `round_quad_f128` (`8` WGs/CU, `j_splits=5` on passes 1..3, deferred `reduce64`, 5-lane rotation) |
| **4e. Tail Fold + Host + Openings** | `16.2` | **`15.0`** | `-1.2` | `1.08×` | `.cargo/config.toml` `-C target-cpu=native` enforced (`fold=2.7, host=5.0, open=7.3`) |
| **5. PCS WHIR Opening (`L0..L4`)** | `110.3` | **`87.8`** | **`-22.5`** | **`1.26×`** | Batched M4RI-4 `10 KiB` LDS `project_f64_l0` (`24.4→12.5 ms`), M4RI-4 `fold_f64/f128`, persistent `693 MiB` `whir_l0_pool` + `480 MiB` `whir_cw_pool` + `201 MiB` `merkle_sc`, fused 3-sweep NTT+Merkle |
| **Other / sync overhead** | `~2.2` | **`2.4`** | `+0.2` | — | — |
| **TOTAL END-TO-END PROVE** | **`902.3`** | **`755.6`** | **`-146.7`** | **`1.19×`** | **`1,387,747 perms/s` (`1.22×` faster than 9950X!)** |

### WHIR Opening Sub-Stage Breakdown (`110.3 ms -> 87.8 ms`, `-22.5 ms`)

| WHIR Sub-Stage | M6 (`ms`) | M7 (`ms`) | Delta (`ms`) |
|---|---:|---:|---:|
| `L0_gpu` (`init + proj0 + f0+p1 + r1..5 + lift`) | `54.5` | **`39.2`** (`0.2 + 12.5 + 11.1 + 14.6 + 0.5`) | **`-15.3`** |
| `L1_commit_gpu` (fused 3-sweep NTT + CutTree Merkle) | `19.4` | **`17.6`** | `-1.8` |
| `L0_ood + L0_open+induce + L1_dense_gpu` | `11.7` | **`10.7`** (`0.5 + 6.3 + 3.9`) | `-1.0` |
| `L2..r` (`L1=10.6, L2=5.4, L3=2.9, tail=1.2`) | `24.7` | **`20.1`** | **`-4.6`** |

---

## Key Architectural & Hardware Discoveries (RDNA 4 / GFX1200)

### 1. `skip_sums_bs.wgsl` v11 → v16b (`387.2 ms → 285.6 ms`, `-101.6 ms`!)
- **22-Point Tight CRT (`skip_cpu.rs` + `skip_sums_bs.wgsl`):** Because $\deg(w \cdot e_1 \cdot e_2) \le 127 + 23 + 23 = 173$, exactly `22` degree-8 irreducible points (`22 × 8 = 176 > 173` bits) suffice instead of `24`. Batches `0..4` run 4 CRT points × 8 z-slices (`zc = 0..7`); batch `5` runs 2 CRT points (`20, 21`) × 16 z-slices (`zc = 0..3`) with `crt_eval_s[22..23]` mirroring `20..21` so `eval_crt_x4` stays 100% branchless (`44` zc-iters instead of `48` = `-8.33%` work with only `6×` witness reads).
- **Exact `<= 8.00 KiB` LDS Tier (`7.6875 KiB` → FULL 8 WGs/CU = 16 Wave32s/CU = 4 Wave32s/SIMD):** Removing `s_eval` (L0 cached) and `s_tmp` (`p1, p2` reuse `s_f` slots `16..31`) dropped LDS from `10.0 KiB → 7.6875 KiB`, unlocking the `8 WGs/CU` occupancy tier on RDNA 4 (`-34 ms` alone).
- **Stride `41` (`gcd(41, 32) == 1`) + Zero-Slot `40` Branchless Phase B:** Eliminated 100% of 4-way Phase A2 LDS bank conflicts (stride `40 = 8 × 5` collided mod 32) and eliminated Wave 1 divergence in `load_mixed_f` (`-56.5 ms` combined with 22-pt CRT!).
- **Fused `h = 0, 1` inside `for zc` + Interleaved Low-VGPR Phase B + `n_wg_t = 1024`:** Keeps each 64-byte witness cache line hot in L0 across `h = 0` and `h = 1` (2× less GDDR6 traffic), interleaves `(f0,f1)`, `(f2,f3)`, `(f4,f5)` loads (`-32` live VGPRs), and eliminates the batch-5 tail imbalance (`-10.7 ms`).

### 2. Dedicated `4.00 KiB` LDS `round_quad_f128.wgsl` (`tb+qd: 146.9 ms → 128.1 ms`, `-18.8 ms`!)
- **Direct Row-Major X-Ray Finding:** Profiling `build_table_and_quad0_f128_scratch` proved `table_maps` was **NOT** slow in E2E (`2.53 ms/layer = 30.4 ms`, matching standalone `29.6 ms` at 87% of GDDR6 bandwidth) — `gkr_table_ms` simply included Pass 0 of `round_quad` (`57.6 ms`)!
- **Dedicated `4.00 KiB` LDS Module (`8` WGs/CU):** Separating `round_quad_f128.wgsl` from `round_quad.wgsl`'s `16 KiB` `poly_eval_s` LDS unlocked **8 WGs/CU**, kept `s0..s7` 100% in registers with **deferred `reduce64`**, rotated 5 lanes across `x = 0..4` (`40%` fewer VRAM reads), and used `j_splits = 5` on Passes 1..3 (`2,560 / 640 / 160` WGs) for 100% CU saturation.

### 3. WHIR L0/L1..L4 Overhaul (`110.3 ms → 87.8 ms`, `-22.5 ms`!)
- **Batched `M4RI-4` in `10.0 KiB` LDS (`project_f64_l0` `24.4 → 12.5 ms`!):** Cut barriers per chunk from `32 → 8` and shrunk `whir_l0.wgsl` LDS from `14 KiB → 10 KiB` (`4 → 6 WGs/CU` across all WHIR L0 kernels!).
- **M4RI-4 `fold_f64_to_f128` + `fold_f128` (zero extra LDS):** Reused `s_v + s_t` (`8 KiB`) for `alpha` and `beta` M4RI-4 tables (`4` elems/thread, `1,024` elems/WG) + deferred `reduce64` in `project_xf_pts_f128` & `dense_table`.
- **Zero-Alloc Persistent Pools (`~1.37 GiB` per-proof `vkCmdFillBuffer` eliminated!):** Added persistent `whir_l0_pool` (`693 MiB`), ping-pong `whir_cw_pool` (`480 MiB`), and `merkle_sc` (`201 MiB`) + fused 1-submit `ntt_and_merkle_interleaved_gpu_k` using 3-sweep `D<=7` `ntt_stage`.

### 4. `pack_products_v4_resident.wgsl` (`122.7 ms → 112.2 ms`, `-10.5 ms`)
- Replaced `select(seg0_blocks[off], seg1_blocks[off], use_seg1)` (which evaluated **both** buffers!) with ONE Wave32-uniform `if (use_seg1)` around all 8 `chi_prod` calls (`blk_idx = tid >> 7` is uniform per 128 threads), halving witness reads with zero VGPR bloat or scheduling breaks.

---

## Ablation Log (Experiments Tested & Reverted with Hardware Root Causes)

| Experiment | Measured Effect | Root Cause on RDNA 4 (GFX1200) | Action |
|---|---:|---|---|
| `skip_sums_bs` v12 (`11` batches × 2 pts × 16 z) | `+159 ms` (`544 ms`) | `11×` witness reads + 50% bit-width utilization in Phase A1 | Reverted |
| `skip_sums_bs` v13 (`15 KiB` `vec4` 64-slot LDS) | `+27 ms` (`412 ms`) | Dropped `6 → 4` WGs/CU + extra Phase A2b barrier | Reverted |
| `skip_sums_bs` v17 (`256 B` `s_eval4` M4RI-4 in LDS) | `+11.3 ms` (`304.6 ms`) | `4` LDS reads + `3` XORs/u16 added `+64` LDS cycles to LDS-port-bound kernel (vs `2` L0 cache reads) | Reverted |
| `skip_bs_p64` coalesced staging (`8` barriers/y) + `n_wg_t=2048` | `+14.0 ms` (`300.4 ms`) | `40` barriers/task in `p64` + `2048` WGs broke L3 block sharing & doubled `partials` | Reverted to `n_wg_t=1024` |
| Position-major `[j][r]` `table + fold + quad_jmaj` | `+7.6 ms` (`145.2 ms`) | `round_fold_jmaj` paid `+12 ms` from strided reads; `DS_READ_B128` takes 4 LDS cycles so F128 M4RI-4 ≈ `f128_mul` | Reverted to row-major |
| `eq[g]`-uniform M4RI-4 `round_quad_f128` (`12→8` muls) | `+5.2 ms` (`136.1 ms`) | Lost 5-lane rotation (`+40%` VRAM) + `11` end-muls on short Passes 1..3 + `224` `DS_READ_B128`s | Reverted to 5-lane deferred |
| `pack_products` 3-lane packed `vec4` rotation | `+1.9 ms` (`114.5 ms`) | Extra `+12` VGPRs + `if (x > 0)` + pack/unpack shifts outweighed cache-hit witness loads | Reverted |
| `merkle.wgsl` coalesced `8.5 KiB` LDS `hash_leaves` | `+0.6 ms` (`15.2 ms`) | `hash_leaves` is Keccak-compute bound; `8.5 KiB` LDS dropped `8 → 6` WGs/CU + `8` barriers | Reverted |
| `witness.wgsl` `generate_e2e_d12` / 2-pass extract | `+10–11 ms` (`50–51 ms`) | Re-reading witness slabs cost more than direct lane-major stores | Reverted |

---

## Verification Evidence

1. **Zero compiler warnings:** Both `prototypes/leanvm-gpu` and `prototypes/leanvm-gpu-e2e` compile cleanly under `cargo build --release` with `-C target-cpu=native` (enforced via `.cargo/config.toml` in both crates) and **0 warnings**.
2. **Standalone `prototypes/leanvm-gpu` (zero `repos/leanVM` deps, pure core WebGPU WGSL `<= 28 KiB` LDS, `<= 2.00 GiB` bindings):**
   - `[PASS]` CPU Self-Tests (`F64/F128`, `RMFE`, `PowerField`, `AdditiveNTT`, `Keccak-256`)
   - `[PASS]` PCS Commit 100% BIT-EXACT across 4 shapes
   - `[PASS]` Full 6-stage GKR BIT-EXACT (700 perms padded, 2,048 perms, `N_LOG=16`, `N_LOG=20`)
3. **End-to-End `prototypes/leanvm-gpu-e2e` (full suite without `BENCH_ONLY_N20`):**
   - `N_LOG=14`: `verifier::verify_keccak_batch` **OK (`3.68 ms`)** | **GPU == CPU BYTE-FOR-BYTE EXACT (`213,248 B`, 0 diffs)**
   - `N_LOG=16`: `verifier::verify_keccak_batch` **OK (`3.90 ms`)** | **GPU == CPU BYTE-FOR-BYTE EXACT (`234,332 B`, 0 diffs)**
   - `N_LOG=20`: `verifier::verify_keccak_batch` **OK (`4.74 ms`)** | **GPU == CPU BYTE-FOR-BYTE EXACT (`288,800 B`, 0 diffs)** | **`755.6 ms` (`1,387,747 perms/s`)**
4. **Repository hygiene:** `git -C repos/leanVM status --short` is completely empty (read-only respected).
