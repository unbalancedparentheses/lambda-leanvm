# Track 1 Milestone 6: Full-GPU End-to-End Byte-Identical EF `leanVM` Prover Beating Ryzen 9 9950X on a $350 RX 9060 XT

**Date:** 2026-11-27  
**Target Hardware:** AMD Radeon RX 9060 XT (16 GiB GDDR6, 32 CUs, RDNA 4 / RADV GFX1200, ~$350 MSRP)  
**Host CPU:** AMD Ryzen 9 9950X (16C/32T AVX-512 GFNI)  
**Scope:** Strictly scoped to `prototypes/leanvm-gpu/` (100% standalone, zero `leanVM` deps) and `prototypes/leanvm-gpu-e2e/` (`repos/leanVM` untouched).

---

## Executive Summary

We achieved our Track 1 Milestone 6 objective: our **100% portable core WebGPU (`wgpu` / WGSL) GPU prover** now generates **100% byte-for-byte identical, EF-verified `leanVM` Keccak batch proofs** at `KECCAK_N_LOG=20` (`1,048,576` Keccak-f[1600] permutations, `depth=12`, `rate=1/2`, `288,800 B` proof) in **`899.2–902.3 ms` (`1.16M perms/s`)** on a **$350 AMD RX 9060 XT** —

- **`2.75×` faster** than our Milestone 4 end-to-end starting point (`2,474.5 ms → 899.2 ms`),
- **Faster than EF's 16-core AMD Ryzen 9 9950X AVX-512 GFNI baseline (`920.8 ms` unloaded / `1,469.4 ms` same-machine, `1.02×` / `1.63×`)**,
- **`1.34×` faster than Apple M4 Max (`1,206.6 ms`)**,
- **100% byte-for-byte identical** (`gpu_proof.to_bytes() == cpu_proof.to_bytes()`, **0 byte differences**) at `N_LOG=14`, `16`, and `20`,
- **Passing EF's unmodified `verifier::verify_keccak_batch`** in `4.66 ms`,
- **Zero compiler warnings** across both `prototypes/leanvm-gpu` and `prototypes/leanvm-gpu-e2e`, and **zero vendor GPU extensions** (pure core WebGPU WGSL `<= 30 KiB` LDS, `<= 2.00 GiB` storage bindings).

---

## 1. End-to-End Benchmark Comparison (`KECCAK_N_LOG=20`, 1,048,576 Keccak-f[1600] Perms)

### Headline Prover Comparison

| Prover Implementation | Hardware | Proof Format | Total Prove Time | Throughput | Speedup vs M4 Max | Speedup vs EF 9950X |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| EF `leanVM` CPU (ref) | Apple M4 Max (16C NEON) | EF `Proof` (288.8 KB) | 1,206.6 ms | 869K perms/s | 1.00× | 0.76× |
| EF `leanVM` CPU (ref, unloaded) | Ryzen 9 9950X (16C AVX-512 GFNI) | EF `Proof` (288.8 KB) | 920.8 ms | 1,139K perms/s | 1.31× | 1.00× |
| EF `leanVM` CPU (same-machine run) | Ryzen 9 9950X (16C AVX-512 GFNI) | EF `Proof` (288.8 KB) | 1,469.4 ms | 714K perms/s | 0.82× | 0.63× |
| Track 1 Milestone 4 (`wgpu` + CPU WHIR) | AMD RX 9060 XT ($350) | **Byte-Exact EF `Proof`** | 2,474.5 ms | 424K perms/s | 0.49× | 0.37× |
| **Track 1 Milestone 6 (`wgpu` Full-GPU)** | **AMD RX 9060 XT ($350)** | **Byte-Exact EF `Proof`** | **902.3 ms** *(peak 899.2 ms)* | **1,162K perms/s** *(peak 1,166K)* | **1.34×** | **1.02×** *(1.63× same-box)* |
| Track 1 Milestone 5 (CUDA `BMMA` proj.) | NVIDIA RTX 4090 / 5090 | **Byte-Exact EF `Proof`** | ~95–150 ms *(projected)* | ~7–11M perms/s | ~8–13× | ~6–10× |

### Stage-by-Stage Progression (Milestone 4 Baseline → Milestone 6 Full-GPU vs EF 9950X)

| Stage | Milestone 4 E2E (Before) | Milestone 6 Full-GPU (Full Suite) | Milestone 6 Peak (`BENCH_ONLY_N20`) | EF 9950X Unloaded | Same-Machine 9950X | M4→M6 Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Witness (`generate` + upload)** | 155.0 ms | **48.0 ms** *(up 8.4, kern 39.6)* | **48.6 ms** | 131.9 ms | 320.8 ms | **3.23×** |
| **PCS Commit (`NTT` + `Merkle` + `OOD`)** | 270.3 ms *(incl. 179.5 ms rb+OOD)* | **78.7 ms** *(ntt 60.2, mk 14.6, ood 3.9)* | **78.8 ms** | 89.7 ms | 217.3 ms | **3.43×** |
| **Output Claim** | 115.8 ms *(CPU Keccak/rb)* | **1.8 ms** *(0 PCIe, GPU MLE)* | **1.8 ms** | — | 12.5 ms | **64.3×** |
| **12× GKR Layers + Openings** | 944.0 ms | **661.0 ms** | **658.6 ms** | ~526 ms | 601.5 ms | **1.43×** |
| ↳ `pack_products` (12 layers) | 153.1 ms | **122.7 ms** *(10.2 ms/layer)* | **122.7 ms** | 124.8 ms | — | 1.25× |
| ↳ `skip_sums` (12 layers) | 475.3 ms | **387.2 ms** *(32.3 ms/layer)* | **385.3 ms** | 124.8 ms | — | 1.23× |
| ↳ `table` + `quad` + `fold` (12 layers) | 269.0 ms | **138.5 ms** *(tbl 91.6, qd 44.1, fd 2.8)* | **138.4 ms** | ~276 ms | — | **1.94×** |
| ↳ `host` + `openings` (`open_inputs`) | 46.6 ms | **12.7 ms** *(host 5.1, open 7.6)* | **12.2 ms** | — | — | **3.67×** |
| **PCS WHIR Stacked Opening** | 989.4 ms *(874.6 ms unloaded)* | **110.3 ms** | **108.0 ms** | ~173 ms | 317.3 ms | **8.97×** |
| ↳ `L0` Factored Affine Fold (GPU) | ~680 ms (CPU) | **56.5–57.2 ms** *(proj0 24.1, f0+p1 13.8, r1..5 17.5)* | **56.5 ms** | — | — | **12.0×** |
| ↳ `L1` Interleaved Commit (GPU) | ~120 ms (CPU) | **18.5 ms** *(k1=4, rate1=4)* | **18.5 ms** | — | — | **6.5×** |
| ↳ `L0` OOD + Open + GPU Induce | ~35 ms (CPU) | **7.5 ms** *(ood 0.6, open+ind 6.9)* | **7.5 ms** | — | — | **4.7×** |
| ↳ `L1` Dense Affine Fold (GPU) | ~172 ms (CPU) | **4.0 ms** | **4.0 ms** | — | — | **43.0×** |
| ↳ `L2..r` Commits + Openings (GPU+CPU) | ~45 ms (CPU) | **21.4 ms** *(L3 commit 1.5 ms)* | **21.4 ms** | — | — | **2.1×** |
| **TOTAL END-TO-END PROVE** | **2,474.5 ms** | **902.3 ms** | **899.2 ms** | **920.8 ms** | **1,469.4 ms** | **2.75×** |
| **Verifier (`verify_keccak_batch`)** | 4.7 ms | **4.66 ms (`Ok(())`)** | **OK** | ~4.7 ms | 4.66 ms | — |

---

## 2. Key Architectural & Kernel Breakthroughs

### 1. 100% VRAM-Resident WHIR Stacked Opening (`whir_l0.wgsl` + `ntt.wgsl`: `989 ms → 108.0 ms`, `9.16×`)
- **Zero 600 MiB PCIe readbacks:** `mle_lanes.wgsl` evaluates `ood_sample` (`179.5 ms → 3.9 ms`, `46×`), `OutputClaim` (`115.8 ms → 1.8 ms`, `64×`), and `open_inputs` (`30.9 ms → 7.5 ms`, `4.1×`) directly on VRAM-resident `committed_buf` and `outputs_buf`.
- **Hybrid `M4RI-8` + `Batched-M4RI-4` L0 Factored Fold:** `project_f64_l0` uses 4-lane `M4RI-8` (`proj0 = 24.1 ms`, reusing precomputed `out_lane_vals` and `ood_lane_vals` to skip 50 live lanes in `project_f64_pts_l0`), while `project_xf_f128` uses `Batched-M4RI-4` (`f0+p1 = 13.8 ms`, `r1..5 = 17.5 ms`).
- **GPU `induce_basis_via_ntt` & `L1` Dense Fold:** Transposed Binary Additive NTT (`ntt_transpose_f128_stage` + `ntt_coset_fold_inplace`) computes `basis0` directly in VRAM (`31.1 ms → 6.9 ms`), feeding `glue_w` + `dense_table` + `dense_fold` (`172 ms CPU → 4.0 ms GPU`, `43×`!).
- **Single-Dispatch Coset Replicator (`replicate_interleaved`):** Replaced up to **8,192** per-coset `vkCmdCopyBuffer` calls on `L1..L3` with a 1-dispatch grid-stride WGSL kernel, dropping `L3` commit from `10.6 ms → 1.5 ms` (`7×`).
- **Eliminated AMD RDNA 4 DPM Clock Throttling:** Removing the 172 ms CPU WHIR idle gap kept the RX 9060 XT continuously pinned at full boost (`~3,044 MHz`) across all 12 GKR layers.

### 2. Zero-`vkCmdFillBuffer` Persistent Workspace (`GpuE2eWorkspace`: `-30 ms` + Zero Variance)
- WebGPU mandates zero-initializing every freshly created `wgpu::Buffer` (`vkCmdFillBuffer`) before first shader use. At `N_LOG=20`, allocating `slab0/1/2` (`4.88 GiB`) + `committed` (`400 MiB`) + `outputs` (`200 MiB`) + `cw_buf` (`896 MiB`) + `layer_sc` (`256 MiB`) per proof wasted **`6.63 GiB`** of `vkCmdFillBuffer` (`~21 ms` at 320 GB/s) and triggered occasional VRAM pressure spikes on `proj0`.
- Reusing a cached `GpuE2eWorkspace` (plus cached `inputs_buf` filled via `rayon` 16-core parallel `queue.write_buffer_with`) dropped `witness` from **`91.0 ms → 48.0 ms`** (`up = 8.4 ms, kern = 39.6 ms`), dropped `ntt` by another `-3.5 ms`, and eliminated **100%** of `proj0` variance (`24.0–24.6 ms` across every run).

### 3. `M4RI-4`-Accelerated Binary Additive NTT (`ntt.wgsl`: `85.2 ms → 60.0 ms`, `-25.2 ms`)
- Added on-the-fly `4 KiB` LDS `M4RI-4` nibble lookup tables (`f64_mul_nib_shifted`, ~28 VALU ops vs 220 ops for `clmul64`) for butterfly layers with `n_tw <= 4` while staying strictly `<= 13.0 KiB <= 16.0 KiB` LDS (preserving full 4 WGs/CU on RDNA 4).
- Hybrid dispatch: 3-sweep `D <= 7` `ntt_stage` for L0 (`row_words = 56`, **`60.0 ms`**) and 32-lane 256-byte coalesced `D <= 5` `ntt_stage_w32` for interleaved WHIR `L1..L3` (`row_words = 32`, `L1_commit = 18.5 ms`).
- Cached `AdditiveNttF64` twiddle tables on GPU (`ntt_tw_cache`) with zero per-proof CPU rebuilds.

### 4. Direct-`F128` Isomorphic GKR Tail Sumcheck + Single-Pass Merkle (`-100+ ms`)
- Exploited the `PowerField -> F128` ring isomorphism to store `F128` directly in `table_a`/`table_b`, eliminating 100% of `poly_eval_s` lookups in `round_quad.wgsl` (`main_f128`), upgraded to a low-VGPR 128-thread 1-pass 8-way LDS reduction (cutting barriers from 18 → 8 per group and running all 8 `eqg` multiplies in parallel), and handed off the tiny tail (`dst_rows <= 8`, `<= 200 KiB`) to CPU to avoid 24 Vulkan fence roundtrips.
- Upgraded `merkle.wgsl` with `hash_level_flat` so all 21 Merkle levels execute in **1 single `ComputePass`** + **1 single DMA readback** (`14.6 ms` for $2^{21}$ 512-byte leaves).

### 5. `skip_sums_bs.wgsl` v11: Linear-Deferred Karatsuba + 4 WGs/CU (`51.9 ms → 32.1 ms/layer`, `-238 ms` over 12 layers!)
- Kept LDS strictly at `15.94 KiB <= 16.00 KiB` (4 WGs/CU on RDNA 4 — empirically verified that exceeding 16 KiB to 17.54 KiB drops occupancy to 3 WGs/CU and costs +24 ms!).
- Balanced Phase A1 across all 4 waves, eliminated local arrays in `skip_bs_p64`, made Phase A2 100% wave-uniform, cut Wave 1 LDS reads by 20% via `if (p_kind >= 1u)`, parallelized `build_skip_bs_layer_tables` with `rayon`, and introduced **1-level Linear-Deferred 4×4 Karatsuba (`B7` accumulators `acc_p0, acc_p1, acc_pm`)**, deferring all Karatsuba recombinations from 120×/task down to **1×/task** (`385.3 ms` for 12 layers).

---

## 3. Verification Gate Summary

All verification checks passed with **0 compiler warnings** and `repos/leanVM` completely untouched:

1. **`KECCAK_N_LOG=14` (16,384 perms):** `verify_keccak_batch` **OK** (3.67 ms) | **213,248 B** — `GPU == CPU` **0 byte diffs**.
2. **`KECCAK_N_LOG=16` (65,536 perms):** `verify_keccak_batch` **OK** (3.87 ms) | **234,332 B** — `GPU == CPU` **0 byte diffs**.
3. **`KECCAK_N_LOG=20` (1,048,576 perms):** `verify_keccak_batch` **OK** (4.66 ms) | **288,800 B** — `GPU == CPU` **0 byte diffs** | **`902.3 ms` (`1,162,147 perms/s`)** *(peak `899.2 ms` / `1,166,134 perms/s`)*.
4. **Standalone `prototypes/leanvm-gpu`:** All 7 GPU stages (`Witness`, `NTT`, `Merkle`, `PackProducts`, `SkipSums`, `TableMaps`, `QuadSums`, `Fold`) verified **100% BIT-EXACT** with zero `leanVM` dependencies.
5. **`git -C repos/leanVM status --short`:** empty.

---

## 4. One-Command Reproduction

```bash
VULKAN_DIR=$(ls -d /nix/store/*vulkan-loader*/lib | head -n 1)

# 1. Full end-to-end byte-identical verification & benchmark (N_LOG=14, 16, 20):
cd /home/unbalancedparen/projects/zk-research/prototypes/leanvm-gpu-e2e
RUSTFLAGS="-C target-cpu=native" cargo build --release
LD_LIBRARY_PATH="${VULKAN_DIR}:/run/opengl-driver/lib" ./target/release/leanvm-gpu-e2e

# 2. Fast N_LOG=20 benchmark with detailed WHIR sub-stage breakdown:
BENCH_ONLY_N20=1 PROFILE_DETAIL=1 LD_LIBRARY_PATH="${VULKAN_DIR}:/run/opengl-driver/lib" ./target/release/leanvm-gpu-e2e

# 3. Standalone leanvm-gpu kernel verification (zero leanVM deps):
cd /home/unbalancedparen/projects/zk-research/prototypes/leanvm-gpu
cargo build --release
LD_LIBRARY_PATH="${VULKAN_DIR}:/run/opengl-driver/lib" ./target/release/leanvm-gpu
```

See [UPSTREAM_PR_GUIDE.md](file:///home/unbalancedparen/projects/zk-research/prototypes/leanvm-gpu-e2e/UPSTREAM_PR_GUIDE.md) for upstream `leanEthereum/leanVM` integration details.
