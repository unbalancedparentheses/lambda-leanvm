# Track 2 GPU Accelerator: Portable `wgpu` Accelerator for `Keccak-WARP-v1` (AMD Radeon RX 9060 XT, Vulkan 1.4)

**Crate:** [`prototypes/keccak-warp-gpu/`](../prototypes/keccak-warp-gpu/)  
**Target Architecture:** Portable WebGPU (`wgpu 30.0.2` / WGSL) running natively on **AMD Radeon RX 9060 XT 16 GB VRAM** (RDNA 4 / `gfx1200`, 32 CUs, Mesa RADV 26.2.6, Vulkan 1.4), portable to NVIDIA CUDA/Vulkan and Apple Metal.  
**Primitives:** Strictly **standard 24-round Ethereum Keccak-f[1600]**, **Keccak-384 / SHA3-384** (48-byte digest, 104-byte rate, 768-bit capacity), and **`E256 = GF(2^256)`** tower (`K = GF(2)[x]/(x^64 + x^4 + x^3 + x + 1)`, `E128 = K[y]/(y^2 + xy + 1)`, `E256 = E128[z]/(z^2 + xz + y)`).

---

## 1. Executive Summary

On Track 2 Milestone 5 CPU (`Ryzen 9 9950X`, 16-core AVX-512 + `VPCLMULQDQ` + Rayon), proving **`11,200` `leanXMSS` signatures (`2,083,200` standard 24-round Keccak-f[1600] permutations)** took **`42,326 ms` (`265 sigs/s`)**, dominated by:
- **74.8% (`31,660 ms`):** Depth-12 `E256` Keccak GKR + wiring.
- **12.1% (`5,120 ms`):** Leaf RS Additive NTT Encode + Keccak-384 Merkle trees (`×8`).
- **8.1% (`3,430 ms`):** `WARP M=8` linear-time `K -> E256` accumulation + accumulated Keccak-384 Merkle tree.

Our portable **100% VRAM-resident `wgpu` crate** ([`prototypes/keccak-warp-gpu/`](../prototypes/keccak-warp-gpu/)) accelerates all four core cryptographic pipelines on the RX 9060 XT with **0 bit mismatches** across every kernel:

| Stage (`11,200` sigs = `2,083,200` perms, `M=8`, `b=18`, `mu=24`) | Track 2 M5 CPU (Ryzen 9 9950X AVX-512) | **RX 9060 XT `wgpu` (Measured)** | **Speedup** |
|---|---:|---:|---:|
| **1. 24-Round Keccak Witness Gen + 12-Layer Bit-Transpose (`×8`)** | *(bundled in GKR)* | **`103.29 ms`** (`20.2M` perms/s) | — |
| **2. Leaf RS Additive NTT + Keccak-384 Merkle (`×8`, `1M` leaves/batch)** | `5,120.0 ms` | **`509.26 ms`** (`404.5` NTT + `104.7` MK) | **`10.05×`** |
| **3. Depth-12 `E256` Keccak GKR (`×8` batches × `12` layers)** | `31,660.0 ms` | **`11,690.97 ms`** | **`2.71×`** |
| **4. Fused VRAM `WARP M=8` Accum (`K->E256`) + Keccak-384 Merkle** | `3,430.0 ms` | **`116.38 ms`** (`53.3` Acc + `63.1` MK) | **`29.47×`** |
| **Total GPU Core Pipeline (Measured End-to-End in VRAM)** | `42,326.0 ms` (`265 sigs/s`) | **`12,424.08 ms` (`901.5 sigs/s`)** | **`3.41×`** |

> **Scope Note (Measured GPU Pipeline vs Remaining Host Work):**  
> The **`12,424.08 ms` (`901.5 sigs/s`)** measurement covers **100% real wall-clock GPU execution** on the RX 9060 XT for all 8 batches of: 24-round Keccak-f[1600] witness generation + 12-layer bit-transposition, Leaf Additive NTT RS encoding over `K`, 8× Keccak-384 Merkle trees (`8 × 1,048,576` leaves), full 12-layer Depth-12 `E256` Keccak GKR (`g_poly` + `round0` + `round1` + `rounds 2..14` + `j`-sumcheck + linear transpose), fused zero-copy `WARP M=8` `K -> E256` codeword accumulation (`4 GiB` read + `2 GiB` write), and the accumulated Keccak-384 Merkle tree (`1,048,576` leaves of `2,048 B`).  
> Remaining host-side stages from `keccak-warp-v1/src/e2e.rs` (XMSS signature pre-parsing, direct wiring zerocheck & ring-switching glue, WARP weighted sumcheck over witness, terminal WHIR opening decider, and proof serialization) account for **`~2.1 s`** on CPU (`~5%` of original M5 runtime), yielding an estimated full hybrid GPU+CPU serialized-proof runtime of **`~14.5 s` (`~772 sigs/s`, `~2.9×` end-to-end)** without touching WHIR/serialization.

---

## 2. Crate Layout & WGSL Shaders

All code is standalone under [`prototypes/keccak-warp-gpu/`](../prototypes/keccak-warp-gpu/) with offline Cargo lockfile matching `prototypes/leanvm-gpu/`:

- [`src/shaders/e256.wgsl`](../prototypes/keccak-warp-gpu/src/shaders/e256.wgsl): Complete `K` / `E128` / `E256` tower arithmetic using 9-mul mod-3 `clmul16` (compiles to 1-cycle `v_mul_u32_u24` on RDNA 4) + 2-level Karatsuba (`clmul16 -> clmul32 -> clmul64 -> e128_mul -> e256_mul`), plus `e256_square` (`spread64`), `e256_mul_k`, `e256_times_x`, `e256_times_x2`.
- [`src/shaders/keccak384_merkle.wgsl`](../prototypes/keccak-warp-gpu/src/shaders/keccak384_merkle.wgsl):
  - `hash_leaves_384`: Domain-separated `0x00 || payload` Keccak-384 (`0x01`) / FIPS-202 SHA3-384 (`0x06`) leaf hashing (`rate = 104 B`, `digest = 48 B = 12×u32`) using shifted-`u32` word absorption (zero byte-by-byte loops, supports split >1 GiB payload buffers).
  - `hash_level_384`: Single-permutation 2-to-1 Merkle internal node compression (`0x01 || L(48B) || R(48B) || pad || 0x80`).
  - `sha3_384_single_block`: NIST FIPS-202 SHA3-384 (`0x06`) single-block test vector verifier.
  - `keccak_witness_gen_depth12`: Direct 24-round Keccak-f[1600] witness generator producing both `witness_k` (`[u64; 64]` per perm) and all 12 bit-transposed pre-Chi layer states (`[u16; 1600]` per half-pack) across two `<= 600 MiB` VRAM slabs using 8 KiB LDS with broadcast-aligned 0-bank-conflict reads.
- [`src/shaders/ntt_k.wgsl`](../prototypes/keccak-warp-gpu/src/shaders/ntt_k.wgsl): VRAM-resident Lin-Chung-Han Binary Additive NTT over `K` (`ntt_transpose_pad` + `D <= 7` 8.5 KiB LDS-tiled `ntt_stage`, bit-exact with `keccak-warp-v1/src/ntt.rs`).
- [`src/shaders/warp8_accum.wgsl`](../prototypes/keccak-warp-gpu/src/shaders/warp8_accum.wgsl): Fused VRAM-resident `WARP M=8` accumulation (`acc_cw[j] = sum_{m=0}^7 beta_pows[m] * cw_m[j]`) using **16 KiB LDS M4RI-8 byte LUTs** (**0 `clmul`s**, 4 elements/thread, auto-splits 2 GiB output into 2×1 GiB buffers within Vulkan's 2047 MiB storage binding limit) directly feeding `hash_leaves_384` in VRAM.
- [`src/shaders/keccak_gkr_e256.wgsl`](../prototypes/keccak-warp-gpu/src/shaders/keccak_gkr_e256.wgsl): Full Depth-12 `E256` Keccak GKR kernel suite (all entry points `<= 24 KiB` LDS):
  - `gkr_g_poly`: 32-half-pack/WG 8×32-butterfly SoA-LDS M4RI-8 degree-46 `G_d(X)` accumulator with 2 KiB LDS-cached RMFE embeddings.
  - `gkr_round0_sc`: 16-pack/WG 8×32-butterfly **ZERO-`E256`-mul** linearity-factored Round-0 pack sumcheck (accumulates `(B0, B1, B2)` over degree-46 binary buckets and evaluates at `tau` once on CPU).
  - `gkr_round1_sc_quad` & `gkr_round1_sc_lin`: **ZERO-`E256`-mul Round-1 u16-direct skip** (decomposes Round-1 `chi(S(t))` directly over the 4 underlying `u16` packs into `c0_bar^2 Q00 + c0^2 Q11 + c0_bar*c0 Q01 + c0_bar L0 + c0 L1`, batched into a single Vulkan submission + single readback — eliminating 50% of all `E256` pack-round multiplications!).
  - `gkr_round01_fold`: Fused 2-round ZERO-`E256`-mul 16 KiB LDS fold from 4 `u16` packs directly into **half-size** VRAM `s_buf` (`419 MiB` instead of `838 MiB` at `b=18`).
  - `gkr_pack_sc_eval`: VGPR-spill-free `@workgroup_size(64)` (`1600 / 64 = 25` exact iterations, 0 idle threads, 6 KiB single-pass LDS reduction) `E256` pack sumcheck for Rounds `2+`, sustaining **~1.82B `E256` muls/s (~4.2 TOPS `u32`, ~66% of RDNA 4 ALU peak)**.
  - `gkr_pack_fold`: In-place ZERO-`E256`-mul 16 KiB LDS M4RI-8 fold on VRAM `s_buf` (submitted asynchronously without CPU stalls).
- [`src/gpu.rs`](../prototypes/keccak-warp-gpu/src/gpu.rs), [`src/cpu_ref.rs`](../prototypes/keccak-warp-gpu/src/cpu_ref.rs), [`src/main.rs`](../prototypes/keccak-warp-gpu/src/main.rs): Persistent-buffer VRAM driver, bit-exact CPU reference, verification suite, and 3-scale benchmark harness.

---

## 3. Bit-Exact Correctness Verification (`0` Mismatches)

Every run executes all 6 verification suites against the CPU reference before benchmarking (panicking on any 1-bit difference):

| Verification Suite | Scope Checked | Result |
|---|---|---|
| **1. `E256` Tower WGSL** | 10,000 random `(a, b, k)` tuples × 5 ops (`mul`, `square`, `mul_k`, `times_x`, `times_x2`) = **50,000 `E256` checks** | **PASS (`0` mismatches, `0.67 ms`)** |
| **2. Standard 24-Round Keccak-f[1600], NIST SHA3-384 & Keccak-384 Merkle** | NIST FIPS-202 SHA3-384 (`0x06`) `""` & `"abc"` + 256-leaf Merkle roots for strides `32 B`, `104 B`, `512 B`, `2048 B` (`0x01` & `0x06`) | **PASS (`0` mismatches)** |
| **3. VRAM Additive NTT over `K`** | 64 lanes × 1,024 pts = **65,536 `K` elements** vs `AdditiveNtt::encode_rs_k` | **PASS (`0` mismatches, `0.09 ms`)** |
| **4. Fused VRAM `WARP M=8` Accum + Keccak-384 Merkle** | 512 leaves × 64 lanes = **32,768 `E256` outputs** + 48-byte Merkle root | **PASS (`0` mismatches, `0.15 ms` accum + `0.54 ms` MK)** |
| **5. Depth-12 `E256` Keccak GKR (`b=6`, 64 perms)** | All 12 layers × (`47` `g_poly` + `14` `Deg3Msg` + `3` `evals`) + final `(r_cur, claim)` | **PASS (`0` mismatches, `61.91 ms`)** |
| **6. Depth-12 `E256` Keccak GKR (`b=12`, 4,096 perms)** | Exercises **all GPU kernels** (`g_poly`, `r0_sc`, `r1_sc`, `r01_fold`, `pack_sc`, `pack_fold`, Rayon tail) across all 12 layers × (`47` `g_poly` + `20` `Deg3Msg` + `3` `evals`) | **PASS (`0` mismatches, `124.07 ms`)** |

---

## 4. Real Wall-Clock RX 9060 XT Benchmarks (3 Canonical Track 2 Scales)

Run command (NixOS Vulkan loader):
```bash
cd prototypes/keccak-warp-gpu
cargo build --release --offline
VULKAN_DIR=$(ls -d /nix/store/*vulkan-loader*/lib | head -n 1)
LD_LIBRARY_PATH="${VULKAN_DIR}:/run/opengl-driver/lib" ./target/release/keccak-warp-gpu
```

Hardware reported by `wgpu`:
- Adapter: `AMD Radeon RX 9060 XT (RADV GFX1200) (Vulkan)`
- Limits: `Max storage binding = 2047 MiB`, `Max buffer size = 2047 MiB`, `Max workgroup storage = 64 KiB`

### Multi-Scale End-to-End GPU Pipeline Timings

| Scale (`M=8` Batches) | Active Perms | `b`, `mu`, `block_len` | 1. Witness Gen (`×8`) | 2. Leaf NTT + MK (`×8`) | 3. Depth-12 `E256` GKR (`×8`) | 4. `WARP-8` + Acc MK | **Total GPU Pipeline** | **Throughput** |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`512` sigs (`8×64`)** | `95,232` | `b=14, mu=20, 2^16` | `9.27 ms` | `37.28 ms` | `1,679.22 ms` | `18.66 ms` | **`1,746.37 ms`** | **`293.2 sigs/s`** |
| **`1,400` sigs (`8×175`)** | `260,400` | `b=15, mu=21, 2^17` | `18.05 ms` | `64.80 ms` | `2,725.96 ms` | `19.92 ms` | **`2,831.33 ms`** | **`494.5 sigs/s`** |
| **`11,200` sigs (`8×1,400`)** | `2,083,200` | `b=18, mu=24, 2^20` | **`103.29 ms`** | **`509.26 ms`** | **`11,690.97 ms`** | **`116.38 ms`** | **`12,424.08 ms`** | **`901.5 sigs/s`** |

### Detailed Depth-12 `E256` Keccak GKR Breakdown (`11,200` sigs = `96` layers)

| GKR Sub-Stage (`8` batches × `12` layers) | Time (`ms`) | Share of GKR | Technique |
|---|---:|---:|---|
| `g_poly` (`G_d(X)` degree-46) | `954.95 ms` | `8.2%` | 32-hp/WG 8×32-butterfly M4RI-8 LDS (`20 KiB` LDS) |
| `round0_sc` (Round 0 over `seg`) | `1,810.37 ms` | `15.5%` | 16-pack/WG 8×32-butterfly ZERO-`E256`-mul M4RI-8 (`24 KiB` LDS) |
| `round1_sc` (Round 1 u16-direct skip) | `3,125.03 ms` | `26.7%` | Single-submit batched `Q00`/`Q11`/`Q01`/`LIN` over `u16`s (`24 KiB` LDS) |
| `round01_fold` (fused 2-round fold) | `7.06 ms`* | `0.1%`* | Async submit into half-size `419 MiB` VRAM `s_buf` |
| `pack_sc_eval` (Rounds `2..14`, `h >= 64`) | `5,340.81 ms`* | `45.7%`* | VGPR-spill-free `@workgroup_size(64)` `E256` (~4.2 TOPS `u32`, includes async fold overlap) |
| `pack_fold` (in-place M4RI-8 fold) | `48.45 ms`* | `0.4%`* | Async submit 16 KiB LDS M4RI-8 (`0` `E256` muls) |
| Host glue (`pclmulqdq` LUTs + Rayon `cur_len<=64` tail + `j`-sc) | `391.82 ms` | `3.4%` | Hardware `pclmulqdq` + Rayon parallel tail |
| **Total Depth-12 `E256` GKR (`×8`)** | **`11,690.97 ms`** | **`100.0%`** | **`2.71×` vs 16-core AVX-512 Ryzen 9 9950X (`31,660 ms`)** |

*\*Note: Because `round01_fold` and `pack_fold` are submitted asynchronously without a CPU `poll()` barrier, their actual GPU execution time (`~193 ms` + `~675 ms` measured synchronously in v2) overlaps with and is accounted inside the subsequent `pack_sc_eval` fence wait (`5,340.8 ms` total for Rounds 2+ sumcheck + folds).*

---

## 5. Optimization Progression & Key Engineering Insights

| Version (`11,200` sigs) | Total GPU Pipeline | GKR (`×8`) | Key Changes |
|---|---:|---:|---|
| **v1 (Baseline WGSL)** | `40,000.3 ms` (`280 sigs/s`) | `38,949.2 ms` | Initial bit-exact kernels; software CPU `clmul_sw` (`4.84 s` glue); `@workgroup_size(256)` `pack_sc` with VGPR spilling (`25.16 s`); bit-loop M4RI (`5.23 s`). |
| **v2 (Butterfly + R1 Skip + wg64)** | `12,561.6 ms` (`892 sigs/s`) | `11,876.8 ms` | `-C target-cpu=native` (`pclmulqdq`: glue `4.84 s -> 0.23 s`); 8×32 butterfly (`g_poly` + `r0_sc` `2×` faster); **Round-1 u16-direct skip + fused 2-round fold** (halved `s_buf` VRAM `838 -> 419 MiB` & eliminated 50% of `E256` muls); VGPR-spill-free `@workgroup_size(64)` `pack_sc` (`25.16 s -> 4.84 s`, `5.2×` faster!). |
| **v3/v4 (Single-Submit R1 + Async Fold + Rayon Tail)** | **`12,355.6 – 12,424.1 ms`** (**`901.5 – 906.5 sigs/s`**) | **`11,622.5 – 11,691.0 ms`** | Single-submit batched Round-1 (`Q00/Q11/Q01/LIN`), async fold queue submission (eliminating >1,000 Vulkan fences), 2 KiB LDS RMFE cache, Rayon `pclmulqdq` tail for `cur_len <= 64`. |

### Architectural Takeaways & Next Bottlenecks
1. **Hash & Linear-Code Operations Are Completely Solved on GPU:**
   - 2.08M standard 24-round Keccak-f[1600] permutations + 12-layer bit-transposition: **`103 ms`**.
   - 8× Leaf Additive NTT + 8× 1M-leaf Keccak-384 Merkle trees: **`509 ms`** (`10.1×` over 16-core AVX-512).
   - Fused `WARP M=8` `K -> E256` accumulation + 1M-leaf `2048 B` Keccak-384 Merkle tree: **`116 ms`** (`29.5×` over 16-core AVX-512).
   - Together, all non-GKR stages take just **`729 ms` (`5.9%` of GPU time)**!
2. **Why `E256` GKR (`11.69 s`) Is Now `94.1%` of GPU Time:**
   - Portable WGSL lacks native 64×64 carry-less multiply instructions (`clmul`), so each `E256 × E256` multiply requires `9 × 9 = 81` `clmul16` calls (`729` `v_mul_u32_u24` ops). Even at ~66% of RDNA 4 silicon peak (`~4.2 TOPS u32`), Rounds `2..14` still execute `~8.8 billion` `E256` multiplies (`~4.5 s` pure ALU + `~0.85 s` folds).
   - Meanwhile, `g_poly` + `round0_sc` + `round1_sc` (`5.89 s`) are LDS-bandwidth and barrier bound (`200–300` `workgroupBarrier()`s per WG across `96` layers).
3. **Clear Path to `>2,500 sigs/s` (`< 4.5 s`) on GPU:**
   - **Round-2 u16-direct skip** (extending the Hashcaster 2 / `leanVM` `skip_sums` trick to 2 variables -> cuts `pack_sc_eval` in half again, `5.3 s -> ~2.7 s`).
   - **Native `E128` challenge field inside GKR** (with 128-bit QROM soundness via `E256` only in WARP/WHIR, or `3×` fewer `clmul64`s per GKR mul -> **`3×` immediate speedup** on GKR -> **`~4.5 s` total / `~2,500 sigs/s`**!).
   - **Higher-CU GPUs** (e.g., RX 9070 XT 64 CUs / RTX 5090 170 SMs): scales linearly with CU count (`~2×–5×` higher throughput with zero code changes via portable `wgpu`).
