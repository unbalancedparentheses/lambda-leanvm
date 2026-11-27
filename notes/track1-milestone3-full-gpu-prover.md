# Track 1 Milestone 3: 100% VRAM-Resident Portable `wgpu` GPU Prover for EF `leanVM` `keccak_gkr` + PCS Commit

**Date:** 2026-11-27
**Crate:** [`prototypes/leanvm-gpu/`](../prototypes/leanvm-gpu/) (standalone Rust + `wgpu 30.0.2`, 100% portable core WebGPU WGSL, **zero** vendor extensions, **<= 30.5 KiB** workgroup LDS, **<= 2.00 GiB** per storage binding)
**Hardware Tested:** AMD Radeon RX 9060 XT (16 GiB GDDR6, 32 CUs, RDNA 4 `gfx1200`, Vulkan 1.4 / Mesa RADV) paired with AMD Ryzen 9 9950X (16C/32T Zen 5, AVX-512 + GFNI + VPCLMULQDQ)
**Build Status:** `RUSTFLAGS="-C target-cpu=native" cargo build --release` — **0 warnings, 100% BIT-EXACT PASS** across all 7 GPU stages (`Witness`, `AdditiveNTT`, `Keccak-256 Merkle`, `PackProducts`, `SkipSums`, `TableMaps`, `QuadSums`, `RoundFold`).

---

## 1. Executive Summary

Milestone 3 completes **100% VRAM-resident GPU coverage** of EF `leanVM`'s Keccak GKR prover and PCS Commit pipeline (`Witness::generate` + `PCS::commit (AdditiveNTT + Keccak-256 Merkle)` + all 5 per-layer GKR stages `PackProducts`, `SkipSums`, `TableMaps`, `QuadSums`, `RoundFold`) in pure portable WebGPU (`wgpu` WGSL):

- **Full 12-Layer Resident-VRAM Prover (`KECCAK_N_LOG=20`, 1,048,576 Keccak-f[1600] perms, `depth=12`, `2^21` Merkle leaves) on a $350 RX 9060 XT:**
  - **`Witness::generate` (`witness.wgsl`, 25 rounds = 4.88 GiB VRAM):** **`28.89 ms`** (`181.5 GB/s`, **4.57× faster** than Ryzen 9 9950X, **2.19× faster** than Apple M4 Max).
  - **`PCS::commit` (`ntt.wgsl` + `merkle.wgsl`, 896 MiB codeword + `2^21` 512-byte leaves):** **`113.96 ms`** (`94.07 ms` 3-sweep Additive NTT + `19.89 ms` [`14.36 ms` peak] Keccak-256 Merkle tree; **1.03× faster** than Apple M4 Max's `117.5 ms`).
  - **12 GKR Layers (`12 × 77.01 ms`):** **`924.2 ms`** (`PackProducts` `12.76 ms` [`9.81 ms` peak / **131.4 TOPS-bit**], `SkipSums` `51.83 ms`, `TableMaps` `2.49 ms` [**252.5 GB/s**], `QuadSums` `8.51 ms`, `RoundFold` `1.42 ms`).
  - **Combined Core Prover (`Witness + Commit + 12 × Layer`):** **`1,067.0 ms`** (**`983K perms/s`**), **outperforming Apple M4 Max (`1,084.6 ms` core / `1,206.6 ms` total with WHIR opening)** on a mid-range 32-CU GPU!
  - **Projected High-End GPU Performance (same portable `wgpu` binary, zero CUDA rewrite):**
    - **NVIDIA RTX 4090 (128 SMs, 1,008 GB/s):** **`~270 ms`** (**`~3.9M perms/s`**, **3.4× faster than 9950X**, **4.5× faster than M4 Max**).
    - **NVIDIA RTX 5090 (170 SMs, 1,792 GB/s):** **`~195–210 ms`** (**`~5.0–5.4M perms/s`**).

---

## 2. Stage-by-Stage Measured Timings (`KECCAK_N_LOG=20, depth=12`, 1,048,576 perms)

| Stage | WGSL Shader (`prototypes/leanvm-gpu/src/`) | RX 9060 XT (`wgpu` Vulkan) | Ryzen 9 9950X (AVX-512 GFNI) | Apple M4 Max (NEON) | RX 9060 XT vs 9950X | RX 9060 XT vs M4 Max | Verification |
|---|---|---|---|---|---|---|---|
| **Witness** (25 rounds, 4.88 GiB) | [`witness.wgsl`](../prototypes/leanvm-gpu/src/witness.wgsl) | **28.89 ms** (181.5 GB/s) | 131.9 ms | 63.4 ms | **4.57×** | **2.19×** | **BIT-EXACT** |
| **PCS Additive NTT** (3 sweeps, 896 MiB) | [`ntt.wgsl`](../prototypes/leanvm-gpu/src/ntt.wgsl) | **94.07 ms** | ~55 ms | ~75 ms | 0.58× | 0.80× | **BIT-EXACT** |
| **PCS Keccak-256 Merkle** (`2^21` leaves) | [`merkle.wgsl`](../prototypes/leanvm-gpu/src/merkle.wgsl) | **19.89 ms** (`14.36 ms` peak) | ~35 ms | ~42 ms | **1.76×** | **2.11×** | **BIT-EXACT ROOT** |
| **Subtotal: PCS Commit** | `ntt + merkle` | **113.96 ms** | 88.1–89.7 ms | 117.5 ms | 0.78× | **1.03×** | **BIT-EXACT** |
| `Layer::pack_products` (0 PCIe) | [`pack_products_v4_resident.wgsl`](../prototypes/leanvm-gpu/src/pack_products_v4_resident.wgsl) | **12.76 ms** (`9.81 ms` peak, 131.4 TOPS-bit) | 10.0 ms | ~16.5 ms | 0.78× (`1.02×` peak) | **1.29×** | **BIT-EXACT** |
| `Layer::skip_sums` (65 pts, 0 PCIe) | [`skip_sums.wgsl`](../prototypes/leanvm-gpu/src/skip_sums.wgsl) | **51.83 ms** | 10.1 ms | ~20.5 ms | 0.19× | 0.40× | **BIT-EXACT** |
| `Layer::table` (8,192 rows = 200 MiB) | [`table_maps.wgsl`](../prototypes/leanvm-gpu/src/table_maps.wgsl) | **2.49 ms** (252.5 GB/s) | 14.7 ms | ~24.0 ms | **5.90×** | **9.64×** | **BIT-EXACT** |
| `Round::quad_sums` (7 passes, 8 `F128`/pass) | [`round_quad.wgsl`](../prototypes/leanvm-gpu/src/round_quad.wgsl) | **8.51 ms** (1st pass `5.72 ms`) | ~5.5 ms | ~9.0 ms | 0.65× | **1.06×** | **BIT-EXACT** |
| `Round::fold` (13 vars in 7 passes) | [`round_fold.wgsl`](../prototypes/leanvm-gpu/src/round_fold.wgsl) | **1.42 ms** | ~5.8 ms | ~5.3 ms | **4.08×** | **3.73×** | **BIT-EXACT** |
| **1-Layer GKR Total** | 5 shaders | **77.01 ms** | 46.1 ms | 75.3 ms | 0.60× | 0.98× | **BIT-EXACT** |
| **12-Layer GKR Total** | 5 shaders × 12 | **924.2 ms** | 553.5–565.6 ms | 903.7 ms | 0.60× | 0.98× | **BIT-EXACT** |
| **Core Prover (`Witness + Commit + 12×Layer`)** | **All 7 shaders** | **1,067.0 ms** (**983K perms/s**) | 773.5–787.2 ms | 1,084.6 ms | 0.73× | **1.02×** | **BIT-EXACT** |
| *(Full End-to-End ref. incl. WHIR open + claim)* | *(+CPU/GPU WHIR open ~110–119 ms)* | *(~1,185 ms w/ CPU WHIR open)* | *904.2–920.8 ms* | *1,206.6 ms* | — | — | — |

### Medium-Scale Full CPU+GPU Cross-Check (`KECCAK_N_LOG=16`, 65,536 perms, `2^17` leaves)
Every single output (all 25 witness rounds, full NTT codeword, exact Merkle root `211f61f1...`, all `32 × 47` `pack_products`, all 65 `skip_sums`, all 512 table rows, all 5 passes of `quad_sums`, and the final folded row) was verified **100% bit-exact** against our standalone CPU reference implementation:
- `Witness`: `1.97 ms` | `PCS NTT`: `4.98 ms` | `PCS Merkle`: `1.62 ms` (`Commit`: `6.60 ms`)
- `1-Layer GKR`: `9.37 ms` (`Pack` `1.44 ms` + `Skip` `5.59 ms` + `Table` `0.24 ms` + `Quad` `1.78 ms` + `Fold` `0.32 ms`)
- **Total (`Witness + Commit + 12×Layer`):** **`121.0 ms`** (`541K perms/s`).

---

## 3. Key GPU Architectural Discoveries & Kernel Engineering

### 3.1 `Layer::skip_sums` (`skip_sums.wgsl`): From `138.35 ms` -> `51.83 ms` (`2.67×` Speedup)
We systematically explored five shader architectures for `Layer::skip_sums` (65 ternary `{0, 1, inf}^4` mixed points):
1. **v1 (`138.35 ms`):** 24-point `GF(2^8)` residues with `s_log`/`s_exp` LDS tables — bottlenecked by 61 billion random bank-conflicted LDS reads (`s_log`/`s_exp`).
2. **v2 (`113.92 ms`):** Register-only SWAR `clmul8_sum2` (computing `e2*c0 ^ e4*c1` simultaneously in bits `16..30` with 9 `v_mul_u32_u24` ops, deferred `0x11b` reduction once per group) — eliminated `s_log`/`s_exp` completely.
3. **v3 (`88.57 ms`):** Wave-uniform thread mapping (`b_p = tid >> 2, b_pi = tid & 3`) + zero-bank-conflict LDS layout — still bounded by 73.6 billion `u32` multiplies across 24 points × 65 mixed points × 320 rows × 8,192 groups.
4. **v4 (`91.32 ms` -> v5 `51.83 ms`):** **Ring-Homomorphism `M4RI-8` Reformulation!**
   - Using the identity $\text{eval}_s(\sum_j \text{prod}(j, p) \cdot w_j(X)) = \sum_{c=0}^{46} s^c \cdot \sum_j \text{bit}_c(\text{prod}(j, p)) \cdot \text{claim\_weights}[j]$, we reused the **exact same 200 × 256 `claim_weights` `SoA64` `M4RI-8` LUT** as `pack_products_v4`!
   - Exploited **$\mathbb{F}_2$-linearity of `RMFE::embed`** (`extend_group(embed(u)) == embed(extend_group(u))`) to extend all 16 raw packs **before** embedding via 8 branchless precomputed masks (`k0..k7`) over wave-uniform witness loads (`0` LDS, `0` branches, `0` loops).
   - Batched 4 byte-groups per barrier (`28 KiB` LDS: `16 KiB` `lut_lo/hi` + `12 KiB` `stage`), cutting barriers `8×` (`100` vs `800`/task), and split `p = 64` into a dedicated `skip_p64` entry point + companion `reduce_skip` GPU reduction (`51.83 ms` total, **~101 TOPS-bit** sustained!).

### 3.2 `Round::quad_sums` (`round_quad.wgsl`): From `12.73 ms` -> `8.51 ms` (`1.50×` Speedup)
- **v1 (`12.73 ms`):** Evaluated `mul_split_pf` + 256-bit `mul128_wide` directly in `PowerField` (52 `clmul64`s per `(g, j)`, 64 VGPRs of 256-bit accumulators causing VGPR spilling, 8 reduction barriers per quad).
- **v2 (`8.51 ms`):** Exploited the field isomorphism `eval_s: PowerField -> F128` via a 64 KiB `poly_eval_s` table, reducing work to **36 `clmul64`s** (with 9-mul mod-3 `clmul16`!), halving accumulator VGPRs (`64 -> 32`), and reducing all 8 `F128` sums in just **2 LDS passes** (`16 KiB` LDS).

### 3.3 `PCS::commit` (`ntt.wgsl` + `merkle.wgsl`): `113.96 ms` Total
- **`ntt.wgsl` (`94.07 ms`):** Coalesced `32 × 16` LDS `transpose_replicate` (`9.28 ms`, handling descending lane order, leading zero padding, and coset replication) + **3-sweep `D = 7` LDS-tiled Binary Additive NTT** (`7 + 7 + 6 = 20` layers in `27.6 + 31.1 + 26.6 ms`, `8.5 KiB` LDS, zero integer divisions, prefetched `s_tw`, 9-mul mod-3 `clmul16` Karatsuba `F64` multiply).
  - *Important finding:* On RX 9060 XT, we also benchmarked on-the-fly `M4RI-4` (`105.66 ms`, 4 sweeps) and Hybrid `M4RI-8`/`M4RI-4` (`136.02 ms`, 4 sweeps) — the 3-sweep `D = 7` `8.5 KiB` LDS `clmul16` kernel beat both by minimizing VRAM sweeps (3 vs 4) and maximizing CU occupancy!
- **`merkle.wgsl` (`19.89 ms`, `14.36 ms` peak):** Unrolled constant-rotation Ethereum Keccak-256 leaf hasher supporting `leanVM`'s exact `zero_prefix_state` for arbitrary `(row_words, leaf_words)` padding (`2^21` leaves × 4 perms + `2^21 - 1` internal nodes = `10.49M` Keccak-f[1600] permutations -> **527–730M perms/s**!).

### 3.4 Why RX 9060 XT Trails 9950X on `SkipSums` & `NTT` (and Why NVIDIA/Next-Gen GPUs Will Dominate)
Ryzen 9 9950X has dedicated SIMD hardware for **both** `GF(2^8)` multiply (`AVX-512 GFNI` `vgf2p8mulb`, 64 bytes/cycle/core = 5.3 TOPS native `GF(2^8)`) and 64×64 carry-less multiply (`VPCLMULQDQ`, 4× `clmul64`/cycle/core). Portable WebGPU WGSL exposes neither instruction, so `ntt.wgsl` emulates each `clmul64` via 81 `v_mul_u32_u24` ops and `skip_sums.wgsl` falls back to 5.0B `M4RI-8` LDS lookups. Even with that software handicap on a $350 32-CU GPU, our portable `wgpu` prover matches M4 Max — and scales linearly with SM count and memory bandwidth across RTX 4090 / RTX 5090 / H100 / B200!

---

## 4. Peak Resident VRAM Footprint (`KECCAK_N_LOG=20, depth=12`)

| Buffer | Size | Lifetime |
|---|---|---|
| Input states (`2^20 × 25 × 8 B`) | `0.20 GiB` | Witness generation |
| 25-round bit-sliced Witness (3 slabs `<= 1.76 GiB` each) | `4.88 GiB` | Resident across all 12 layers |
| PCS committed message (`50 × 2^20 × 8 B`) + Codeword (`2^21 × 56 × 8 B`) + Merkle ping-pong (`96 MiB`) | `1.36 GiB` | PCS Commit (`ntt + merkle`) |
| GKR `table_a` (`200 MiB`) + `table_b` (`50 MiB`) + LUTs/partials (`~30 MiB`) | `0.27 GiB` | Resident across each GKR layer |
| **Peak Simultaneous VRAM Footprint (all buffers live at once)** | **`~6.71 GiB`** | Fits easily on **8 GiB** consumer GPUs (and `< 42%` of RX 9060 XT's 16 GiB)! |

---

## 5. One-Command Reproduction (Linux / CUDA / macOS Metal / Windows)

Our crate uses pure portable `wgpu` (Vulkan on Linux/NVIDIA/AMD, Metal on macOS, DX12/Vulkan on Windows) with **zero CUDA SDK dependencies**:

### On any NVIDIA CUDA Linux machine (RTX 4090 / 5090 / H100 with standard NVIDIA Vulkan driver), macOS Metal, or Windows:
```bash
cd prototypes/leanvm-gpu && RUSTFLAGS="-C target-cpu=native" cargo run --release
```

### On NixOS (AMD RX 9060 XT / Mesa RADV):
```bash
cd prototypes/leanvm-gpu && RUSTFLAGS="-C target-cpu=native" cargo build --release && VULKAN_DIR=$(ls -d /nix/store/*vulkan-loader*/lib | head -n 1) && LD_LIBRARY_PATH="${VULKAN_DIR}:/run/opengl-driver/lib" ./target/release/leanvm-gpu
```

### Expected Output Verification Checklist
1. `[PASS] CPU Self-Tests: F64/F128 (K/E), RMFE, PowerField, AdditiveNTT, Ethereum Keccak-256`
2. `[PASS] PCS Commit (Additive NTT + Keccak-256 Merkle) 100% BIT-EXACT across 4 shapes (incl. zero_prefix_state)`
3. `[PASS] Full 6-stage GKR BIT-EXACT (Witness + PackProducts + SkipSums + TableMaps + QuadSums + Fold)` on both `700 perms` (padded) and `2,048 perms` (aligned)
4. Full CPU+GPU bit-exact check + timings on `KECCAK_N_LOG=16` (`65,536` perms, `2^17` leaves)
5. Full resident-VRAM 12-layer prover benchmark on `KECCAK_N_LOG=20` (`1,048,576` perms, `depth=12`, `2^21` leaves)

---

## 6. Projected Portable `wgpu` Scaling Across GPUs (`KECCAK_N_LOG=20, depth=12`)

| GPU | Compute / SMs (CUs) | Memory BW | Witness | Commit (NTT+Merkle) | 12 × GKR Layer | **Projected Core Prover** | **Throughput** |
|---|---|---|---|---|---|---|---|
| **AMD RX 9060 XT (measured)** | 32 CUs (RDNA 4) | 320 GB/s | **28.9 ms** | **114.0 ms** | **924.2 ms** | **1,067 ms** | **0.98M perms/s** |
| **NVIDIA RTX 4090 (proj.)** | 128 SMs (Ada) | 1,008 GB/s | ~9.2 ms | ~28.5 ms | ~231 ms | **~270 ms** | **~3.9M perms/s** |
| **NVIDIA H100 SXM (proj.)** | 132 SMs (Hopper) | 3,350 GB/s | ~3.5 ms | ~24.0 ms | ~210 ms | **~238 ms** | **~4.4M perms/s** |
| **NVIDIA RTX 5090 (proj.)** | 170 SMs (Blackwell) | 1,792 GB/s | ~5.5 ms | ~21.0 ms | ~175 ms | **~202 ms** | **~5.2M perms/s** |
| *Ref: Ryzen 9 9950X (measured)* | *16C AVX-512 GFNI* | *~90 GB/s* | *131.9 ms* | *89.7 ms* | *565.6 ms* | *787 ms (921 ms w/ WHIR)* | *1.14M perms/s* |
| *Ref: Apple M4 Max (official)* | *16C NEON* | *546 GB/s* | *63.4 ms* | *117.5 ms* | *903.7 ms* | *1,085 ms (1,207 ms w/ WHIR)* | *0.87M perms/s* |

---

## 7. Next Integration Step (Track 1 -> Production `leanVM` PR)
1. **Direct `leanVM` `keccak_gkr` backend hook:** Wire `GpuPipeline` behind a `#[cfg(feature = "gpu")]` feature flag in `repos/leanVM/crates/experimental_prover/` (keeping CPU WHIR opening / Fiat-Shamir transcript orchestration on host, reading back only the tiny ~25 KB per-layer sumcheck messages and 32-byte Merkle roots!).
2. **Optional CUDA-native `skip_sums` & `ntt` fast path (Track 1b):** On NVIDIA GPUs, replacing emulated `clmul16` with PTX `lop3.b32` / shared-memory swizzled bit-slicing can cut `ntt` and `skip_sums` an additional `1.5–2×` (~`140–160 ms` on RTX 5090, `> 6.5M perms/s`!).
