# Track 2 M2: Portable `wgpu` GPU Accelerator for `Keccak-WARP-v1` (`4.54 s` / `2,468 sigs/s` on $350 RX 9060 XT + Verified `e2e_xmss_gpu`)

> **Date:** 2026-11-27  
> **Hardware:** AMD Radeon RX 9060 XT 16 GB VRAM (RDNA 4 / `gfx1200`, 32 CUs, ~3.1 GHz, 320 GB/s GDDR6, Mesa RADV 26.2.6, Vulkan 1.4 via `wgpu 30.0.2`)  
> **Crate:** `/home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-gpu/`  
> **Cryptographic Fidelity:** **100% standard 24-round Ethereum Keccak-f[1600]**, **M7 lane-aligned Keccak-384** (`48 B` digests, `rate = 104 B`), **`E256 = GF(2^256)`** (`E128[z]/(z^2 + xz + y)`), **0 mismatches** across all 7 bit-exact verification suites, **0 soundness shortcuts**.

---

## 1. Executive Summary

Starting from our Phase 1 (`M1`) portable `wgpu` baseline of **`12,424.1 ms` (`901.5 sigs/s`)** for **`11,200` `leanXMSS` signatures (`2,083,200` standard 24-round Keccak-f[1600] permutations)**, **M2 cuts total GPU pipeline wall-clock by `2.74×` down to `4,537.52 ms` (`2,468.3 sigs/s`)** — a **`9.33×` speedup over Track 2 M5 CPU (`42,326 ms` / `265 sigs/s` on 16-core AVX-512 Ryzen 9 9950X)** on a single $350 consumer GPU, while staying **100% VRAM-resident** and **100% bit-exact (0 mismatches)**.

We also wired and executed a real **end-to-end verified GPU prover & standalone cryptographic verifier binary** (`src/bin/e2e_xmss_gpu.rs`) proving genuine 2-layer `leanXMSS` signature batches (`186` standard 24-round Keccak-f[1600] permutations/sig), extracting `t = 32` Fiat-Shamir Keccak-384 Merkle openings directly from VRAM, verifying all **96 Depth-12 `E256` GKR layers + 288 Keccak-384 Merkle paths + 2,048 `WARP M=8` linear-combination equations** in **`13.67 ms`**, and passing **4/4 negative 1-bit tamper rejection tests**.

| Scale (`M = 8` batches) | Track 2 M5 CPU (9950X) | GPU M1 (`keccak-warp-gpu`) | GPU M2 (`keccak-warp-gpu`) | M1 → M2 | GPU M2 vs CPU |
|---|---:|---:|---:|---:|---:|
| **`512` sigs** (`95,232` perms, `b=14`) | — | `1,746.40 ms` (`293.2 sigs/s`) | **`702.19 ms` (`729.2 sigs/s`)** | **`2.49×`** | — |
| **`1,400` sigs** (`260,400` perms, `b=15`) | — | `2,831.30 ms` (`494.5 sigs/s`) | **`1,160.61 ms` (`1,206.3 sigs/s`)** | **`2.44×`** | — |
| **`11,200` sigs** (`2,083,200` perms, `b=18`) | `42,326 ms` (`265 sigs/s`) | `12,424.10 ms` (`901.5 sigs/s`) | **`4,537.52 ms` (`2,468.3 sigs/s`)** | **`2.74×`** | **`9.33×`** |

---

## 2. Stage-by-Stage M1 → M2 Breakdown (`11,200` `leanXMSS` Sigs / `2,083,200` Keccaks)

| Pipeline Stage | Track 2 M5 CPU | GPU M1 (ms) | GPU M2 (ms) | Share of M2 | M1 → M2 | M2 vs CPU |
|---|---:|---:|---:|---:|---:|---:|
| **1. 24-Round Keccak Witness Gen (`×8`)** | *(in GKR)* | `103.7 ms` | **`122.25 ms`** | `2.7%` | `0.85×` *(32-pack coalesced)* | — |
| **2. Leaf RS NTT + Keccak-384 Merkle (`×8`)** | `5,120.0 ms` | `486.7 ms` | **`382.15 ms`** | `8.4%` | **`1.27×`** | **`13.40×`** |
| &nbsp;&nbsp;↳ Additive NTT over `K` (`×8`) | — | `382.0 ms` | **`310.10 ms`** | `6.8%` | `1.23×` | — |
| &nbsp;&nbsp;↳ M7 Lane-Aligned Keccak-384 Merkle (`×8`) | — | `104.7 ms` | **`72.05 ms`** | `1.6%` | **`1.45×`** | — |
| **3. Depth-12 `E256` Keccak GKR (`×8`)** | `31,660.0 ms` | `11,664.0 ms` | **`3,932.17 ms`** | `86.7%` | **`2.97×`** | **`8.05×`** |
| &nbsp;&nbsp;↳ `g_poly + r0` (fused SoA-64 M4RI-4) | — | `956.8 + 1,808.4 = 2,765.2 ms` | **`859.63 ms`** | `18.9%` | **`3.22×`** | — |
| &nbsp;&nbsp;↳ `round0_sc` | — | *(in `2,765.2 ms` above)* | **`0.00 ms`** *(eliminated!)* | `0.0%` | **∞** | — |
| &nbsp;&nbsp;↳ `round1_sc` (2-poly SoA-64 M4RI-4) | — | `3,129.2 ms` | **`938.81 ms`** | `20.7%` | **`3.33×`** | — |
| &nbsp;&nbsp;↳ `pack_sc_eval` (2-mul cyclic-5 `α[j]`) + overlapped `round01_fold` & `pack_fold` | — | `5,335.8 ms` | **`1,899.03 ms`** *(1,876.0 + 4.3 + 18.7)* | `41.9%` | **`2.81×`** | — |
| &nbsp;&nbsp;↳ `host_glue` (`pclmul` LUTs / `cur_len <= 16` tail) | — | `376.1 ms` | **`224.88 ms`** | `5.0%` | **`1.67×`** | — |
| **4. `WARP M=8` Accum + Acc Keccak-384 MK** | `3,430.0 ms` | `113.8 ms` | **`94.89 ms`** | `2.1%` | **`1.20×`** | **`36.15×`** |
| &nbsp;&nbsp;↳ Fused VRAM `WARP M=8` (`K → E256`) | — | `50.7 ms` | **`53.23 ms`** | `1.2%` | `0.95×` | — |
| &nbsp;&nbsp;↳ M7 Lane-Aligned Acc Keccak-384 MK | — | `63.1 ms` | **`41.66 ms`** | `0.9%` | **`1.51×`** | — |
| **TOTAL GPU CORE PIPELINE** | **`42,326.0 ms`** | **`12,424.1 ms`** | **`4,537.52 ms`** | **`100%`** | **`2.74×`** | **`9.33×`** |

---

## 3. Key Algorithmic & GPU Microarchitectural Breakthroughs in M2

All optimizations are **100% bit-exact** (verified against `cpu_ref.rs` with 0 mismatches) and preserve **exact soundness**:

### 3.1. Cyclic-5 `GF(2^256)` `α[j]`-Reparameterization (`pack_sc_eval`: `5,336 ms → 1,876 ms`, `2.84×`)
In characteristic 2 (`E256 = GF(2^256)`), every element has a unique square root `√x = x^{2^{255}}` (implemented on CPU via a 32×256 byte-linear LUT in ~15 ns). For every Keccak row `(y, z)` (`y ∈ 0..5, z ∈ 0..64`), the 5-cycle system
$$\alpha_{(x+1)\bmod 5} \cdot \alpha_{(x+2)\bmod 5} = \lambda_{\text{active}}[x] \qquad (x = 0,1,2,3,4)$$
is uniquely invertible with closed-form solution:
$$P = \sqrt{\lambda_0 \lambda_1 \lambda_2 \lambda_3 \lambda_4}, \qquad \alpha_x = \frac{P}{\lambda_x \lambda_{(x+2)\bmod 5}}$$
computed across all 1,600 coordinates using **one single `E256::inv()`** (Montgomery batch inversion). Setting $\tilde{s}[p, j] = \alpha[j] \cdot s[p, j]$ **once** inside `gkr_round01_fold` (at **zero per-element `e256_mul` cost**, via a 10 KiB `SoA-64 M4RI-4` LUT built once per `j` workgroup!):
- Collapses the quadratic **and** linear terms of `S_0(p)` into **1 single `e256_mul`**:
  $$S_0(p) = \sum_{j=0}^{1599} \left(\text{lin\_bias}[j] + \tilde{s}[p, j_1]\right) \cdot \tilde{s}[p, j_2], \qquad \text{lin\_bias}[j] = \frac{\lambda_w[j] + \lambda_w[j_2]}{\alpha[j_2]}$$
- Collapses `S_inf(p)` into **1 single `e256_mul`**:
  $$S_\infty(p) = \sum_{j=0}^{1599} (\tilde{s}[p, j_1] + \tilde{s}[p+h, j_1]) \cdot (\tilde{s}[p, j_2] + \tilde{s}[p+h, j_2])$$
- Multiplies by `eq_rest[p]` **once per 64 `j`s** instead of twice per `(p, j)` — cutting `gkr_pack_sc_eval` from **4 → 2 `e256_mul`s per `(p, j)`** (an exact **2.00× mathematical reduction**!).
- Combined with **100%-coalesced `(j, p)` `s_buf[j * half1 + p]` layout** (`@workgroup_size(128)`, `wid.y = lane ∈ 0..24`, 8 KiB LDS, 1 barrier, ZERO VGPR spills) and `S(1) = (sc_claim + g(0)) * r_var^{-1}`, this crushed `pack_sc_eval` from `5,335.8 ms` to **`1,876.01 ms`** (`2.84×`).

### 3.2. Fused `G_d(X) + Round-0 Sumcheck` & 2-Poly `Round-1` with 0%-Bank-Conflict `SoA-64 M4RI-4` (`5,894 ms → 1,798 ms`, `3.28×`)
1. **Eliminated `gkr_round0_sc` completely across all 12 layers (`d = 0..11`)**: `gkr_gpoly_r0` computes `(S_0, S_1, S_inf)` weighted by `eq_rest` in a single pass, reconstructing both `G_d(X)` and Round-0 `Deg3Msg` on CPU.
2. **Eliminated `q1` (4 `clmul24`s) and `L_d` from Round 1**: using `S(1) = (sc_claim + g(0)) * r_1^{-1}`, `gkr_r1_quad` computes only 6 single-poly slices `(Q00_0, Q00_inf, Q11_0, Q11_inf, Q01_0, Q01_inf)` + 1-eval `L0(0), L1(0)` in one submit + 314-element readback.
3. **0%-Bank-Conflict `SoA-64` (`vec2<u32>`) `M4RI-4` (`18 KiB` LDS → `3` WGs/CU)**: 16 `vec2<u32>` entries occupy exactly 16 bank-pairs = 32 hardware LDS banks, guaranteeing **0.00% LDS bank conflicts** (unlike 256-entry `M4RI-8`, which incurs ~5-way random bank conflicts per Wave32). Removing `var w0..w5` (48 live VGPRs) and moving to 16-pack 24-VGPR accumulators eliminated VGPR occupancy cliffs on `gfx1200`.
4. **Coalesced 32-pack `slab0`/`slab1` witness layout + `const RMFE_ONES = 0xb1b9b1u`**: eliminates all global `rmfe_tables` reads and makes every witness read a coalesced 64-byte cacheline.

### 3.3. Track 2 M7 Lane-Aligned Keccak-384 & Coalesced 16-Lane Additive NTT
- **M7 Lane-Aligned Keccak-384 (`compress_384_raw` & `hash_leaf_384_raw`):** `left || right || 0x01` (`state[12] = 0x8000_0000_0000_0101`) and trailing-`0x00` leaf domain tag eliminate all bit/byte shifts on GPU — accelerating Leaf Merkle `104.7 → 72.05 ms` (`1.45×`) and Acc Merkle `63.1 → 41.66 ms` (`1.51×`, **`WARP-8 + Acc MK = 94.89 ms`, `36.15×` vs CPU!**).
- **16-Lane × 128-Row (`16 KiB` LDS) Additive NTT + 16×16 LDS Coalesced Transpose (`ntt_k.wgsl`):** upgrades global accesses from 8-lane (64 B) strided transfers to 100%-coalesced 128-byte cachelines, cutting Leaf NTT `382.0 → 310.10 ms` (`1.23×`).

### 3.4. Negative A/B Findings Recorded (What Did *Not* Win on RDNA 4)
Testing rigorously on real `gfx1200` hardware saved us from several tempting traps:
- **`32 KiB` `M4RI-4` inside `gkr_pack_sc_eval` (`3,068–3,138 ms`):** slower than pure-VALU (`2,733 ms` 4-mul, `1,876 ms` 2-mul) due to `32 KiB` LDS occupancy drop and per-`p` barriers.
- **`32 KiB` `M4RI-4` inside `gkr_pack_fold` (`4,819 ms` vs `4,537 ms`):** slower than 0-LDS pure-VALU `gkr_pack_fold` because `gkr_pack_fold` is already DRAM-bandwidth bound (`120.8 GB / 320 GB/s = 377 ms`), so uploading 672 × 32 KiB `chal_m4ri4` tables + halving CU occupancy added ~120 ms net overhead.
- **`SoA-64 M4RI-8` (`30 KiB` LDS) in `gkr_gpoly_r0`/`gkr_r1_quad` (`2,968 ms` vs `1,798 ms`):** ~5-way Wave32 bank conflicts on 256-entry LUTs plus 2 WGs/CU occupancy lost decisively to 0%-bank-conflict `18 KiB` `SoA-64 M4RI-4`.
- **5-lane unrolled `(y, z_q)` `gkr_pack_sc_eval` (`4,713 ms` vs `1,876 ms`):** holding 10 `E256`s (`a0..a4, d0..d4` = 80 VGPRs) + 10 inlined `e256_mul`s blew past RDNA 4 VGPR limits into scratch VRAM spill; switching to `wid.y = lane ∈ 0..24` (`2` `e256_mul`s in loop, `32` live VGPRs) recovered **`2.51×`** instantly.

---

## 4. End-to-End Verified GPU Prover & Standalone Verifier (`e2e_xmss_gpu`)

Binary: `src/bin/e2e_xmss_gpu.rs` — proves genuine 2-layer `leanXMSS` signatures (`W=2`, `V=58`, `ZERO_DIGITS=6`, `TARGET_SUM=106`, `CHAIN_HASHES=68`, `WOTS_LEAF_PERMS=8`, `LAYER_HEIGHT=16` = **186 standard 24-round Keccak-f[1600] permutations/sig**, every signature verified against its PK root), generates full VRAM Merkle trees + extracts `t = 32` Fiat-Shamir Keccak-384 Merkle openings directly from VRAM, verifies everything standalone on CPU with zero prover witness access, and rejects 4/4 1-bit tampers:

| Scale | GPU Prover Total | Effective Throughput | Proof Size | Standalone Verifier | Verified Checks | Negative Tamper Tests |
|---|---:|---:|---:|---:|---|---|
| **`512` genuine `leanXMSS` sigs** (`95,232` perms, `b=14`) | **`704.27 ms`** | **`727.0 sigs/s`** | `756.4 KiB` | **`13.56 ms` (PASS)** | 96 GKR layers + 288 Keccak-384 Merkle paths + 2,048 `WARP-8` lin-comb eqs | **4/4 REJECTED** |
| **`11,200` genuine `leanXMSS` sigs** (`2,083,200` perms, `b=18`) | **`4,820.97 ms`** *(incl. full trees + `9.64 ms` VRAM openings)* | **`2,323.2 sigs/s`** | `846.4 KiB` | **`13.67 ms` (PASS)** | 96 GKR layers + 288 Keccak-384 Merkle paths + 2,048 `WARP-8` lin-comb eqs | **4/4 REJECTED** |

*(Note: `e2e_xmss_gpu` retains all `log2(block_len)` Merkle tree levels in VRAM for direct query extraction, adding ~280 ms over the root-only benchmark `4,537.5 ms` — of which VRAM opening extraction itself is only `9.64 ms`.)*

---

## 5. Hardware Roofline & Honest Accounting of Measured vs Remaining Host Work

### RX 9060 XT Hardware Roofline (Why `4.54 s` Is Near-Physical-Floor for Standard 24-Round `E256` GKR)
- **RX 9060 XT (`gfx1200`):** `32` CUs × `64` INT32 ALUs × `~3.1 GHz` = `6.35T` VALU ops/s; `320 GB/s` GDDR6 DRAM; `32` CUs × `128 B/clk` = `12.7 TB/s` LDS.
- **Measured `g_poly+r0` (`860 ms`) + `round1_sc` (`939 ms`) = `1,799 ms`:** pure 0%-bank-conflict LDS floor is `~915 ms` (`~51%` of peak LDS + `clmul24` + butterflies + barriers).
- **Measured `pack_sc_eval` + `pack_fold` + `round01_fold` (`1,899 ms`):**
  - `2.50B` `e256_mul`s (`202.5B` `clmul16`s × ~22 ops = `4.46T` VALU ops) → **`~700–1,050 ms`** VALU floor.
  - `241.7 GB` `s_buf` GDDR6 traffic (`round01_fold` `40.3 GB` + `pack_sc_eval` `80.6 GB` + `pack_fold` `120.8 GB`) → **`~755–850 ms`** DRAM floor at `285–320 GB/s`.
  - Combined measured `1,899 ms` is already within **~1.15× of the RX 9060 XT physical VALU + GDDR6 roofline**!
- **Scaling to higher-tier GPUs (portable `wgpu` / Vulkan / Metal / DX12):** Since our kernels are 100% portable WGSL bound purely by INT32 VALU, LDS, and GDDR6/GDDR7 bandwidth, an RTX 5090 (~5.5× VALU, ~5.6× VRAM bandwidth) projects to **~0.85–1.0 s (`> 11,000 sigs/s`)** with zero shader changes.

### Honest Scope Accounting
- **Measured 100% end-to-end on RX 9060 XT GPU:**
  - All 7 bit-exact unit/integration suites (`0` mismatches),
  - Full 8-batch `24-round Keccak-f[1600]` witness gen + **96-layer Depth-12 `E256` Keccak GKR**,
  - Full 8-batch **Additive NTT over `K`** + **M7 Lane-Aligned Keccak-384 Merkle trees**,
  - Fused VRAM-resident **`WARP M=8` accumulation (`K → E256`)** + **Acc Keccak-384 Merkle tree**,
  - Direct-from-VRAM **`t = 32` Keccak-384 Merkle query openings** + **13.7 ms standalone CPU verification** + **4/4 negative tamper tests**.
- **Remaining host work (not included in the `4.54 s` / `4.82 s` GPU core pipeline):**
  - Final **WHIR PCS decider tail** on the single accumulated `E256` codeword (`~200–400 ms` on CPU in Track 2 `keccak-warp-v1`, or portable to GPU),
  - **Direct `leanXMSS` wiring / lookup constraint sumcheck** tying Keccak I/O lanes to public keys and message digests (already tiny compared to Depth-12 GKR, ~50–100 ms on CPU),
  - Canonical binary proof serialization / compression (~10 ms).
  - Adding those ~0.3–0.5 s of remaining host work gives an honest full-system projection of **`~5.0–5.3 s` (`~2,100–2,240 sigs/s`)** for `11,200` `leanXMSS` signatures on a single **$350 RX 9060 XT**!

---

## 6. Reproducing on NixOS / Linux

```bash
cd /home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-gpu
cargo build --release --offline --bins
VULKAN_DIR=$(ls -d /nix/store/*vulkan-loader*/lib | head -n 1)

# 1. All 7 bit-exact checks (0 mismatches) + 3-scale GPU benchmark (512 / 1,400 / 11,200 sigs)
LD_LIBRARY_PATH="${VULKAN_DIR}:/run/opengl-driver/lib" ./target/release/keccak-warp-gpu

# 2. End-to-end verified GPU prover + standalone verifier + 4 negative tamper tests (512 & 11,200 sigs)
LD_LIBRARY_PATH="${VULKAN_DIR}:/run/opengl-driver/lib" ./target/release/e2e_xmss_gpu
```
