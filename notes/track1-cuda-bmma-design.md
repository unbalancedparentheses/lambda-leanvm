# Track 1 Milestone 5: Native CUDA 1-Bit `BMMA` Tensor-Core Backend for EF `leanVM`

**Date:** 2026-11-27  
**Location:** `prototypes/leanvm-cuda-bmma/`  
**Target Instruction:** `mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc` (NVIDIA PTX ISA 8.x, `sm_80+`: Ampere / Ada / Hopper / Blackwell)

---

## 1. Why 1-Bit Tensor Cores (`BMMA`) Are a Game-Changer for `leanVM` `keccak_gkr`

In Track 1 Milestones 1–4, our portable WebGPU `wgpu` backend ran `Layer::pack_products` (`M4RI-8`) at **12.93 ms** (`99.6–131.4 TOPS-bit`) and `Layer::table` (`M4RI-8`) at **2.47 ms** (`254.4 GB/s`) on an AMD RX 9060 XT (288 GB/s, 2,048 ALUs).

On NVIDIA Ampere / Ada / Hopper / Blackwell GPUs, every Tensor Core natively implements 1-bit binary matrix multiply-accumulate:
```ptx
mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc
    {d0, d1, d2, d3}, {a0, a1, a2, a3}, {b0, b1}, {c0, c1, c2, c3};
```
Each single warp instruction computes:
$$D[m, n] = C[m, n] + \sum_{k=0}^{255} \bigl(A[m, k] \mathbin{\&} B[k, n]\bigr) \quad \forall m \in [0, 15],\, n \in [0, 7]$$
That is **$16 \times 8 \times 256 = 32{,}768$ binary MACs in ONE single warp instruction**! Because $\mathbb{F}_2$ addition is XOR (parity modulo 2), accumulating across `K_tiles` in `s32` (never overflowing since $K \le 1792 \ll 2^{31}$) and taking `d[r] & 1` once at the end gives **exact $\mathbb{F}_2$ matrix multiplication** at **1,000–4,000+ TOPS-bit** — **10–40× faster** than LUT-based `M4RI-8`!

---

## 2. Exact PTX ISA 8.x Warp-32 Fragment Mapping (`include/bmma_gf2.cuh`)

For `%laneid` $\in [0, 31]$:
```cpp
groupID           = lane_id >> 2;  // 0..7
threadID_in_group = lane_id & 3;   // 0..3
```

| Matrix | Shape & Layout | Per-Lane Registers | Exact Element Mapping |
|---|---|---|---|
| **A** (`.b1`) | `16 × 256`, `.row` | `a[0..3]` (`4 × u32` = 128 bits) | `a[0]`: `(groupID, tid*32 .. +31)`, `a[1]`: `(groupID+8, tid*32 .. +31)`, `a[2]`: `(groupID, tid*32+128 .. +31)`, `a[3]`: `(groupID+8, tid*32+128 .. +31)` |
| **B** (`.b1`) | `256 × 8`, `.col` | `b[0..1]` (`2 × u32` = 64 bits) | `b[0]`: `(tid*32 .. +31, groupID)`, `b[1]`: `(tid*32+128 .. +31, groupID)` |
| **C / D** (`.s32`) | `16 × 8` | `d[0..3]` (`4 × s32`) | `d[0]`: `(groupID, 2*tid)`, `d[1]`: `(groupID, 2*tid+1)`, `d[2]`: `(groupID+8, 2*tid)`, `d[3]`: `(groupID+8, 2*tid+1)` |

Both our native CUDA kernels (`#ifdef __CUDA_ARCH__`) and our host-side warp-32 emulator (`m16n8k256_and_popc_warp_emu`) share the exact same `load_frag_a_rowmajor`, `load_frag_b_colmajor`, and `acc_coords` helpers in `include/bmma_gf2.cuh`.

---

## 3. Kernel Designs

### A. `src/table_maps_bmma.cu` — `leanVM` `Layer::table` (`256 → 128` bits/position)
**Hardware-Algorithm Perfection — ZERO `K`-loop, ZERO Input Transpose:**
- In `leanVM`, every `(row, position j)` in `Layer::table` maps **256 input bits** (`16` packs × `16` bits = `8` contiguous `u32`s in witness memory) through a fixed per-layer `128 × 256` $\mathbb{F}_2$ matrix $M_{\text{table}}$ (`4 KiB`) to a **128-bit `PowerField` element**.
- **`K = 256` matches `m16n8k256` with `K_tiles = 1` (literally ONE single Tensor Core instruction per warp per 8 positions)!**
- **`M = 128 = 8 × 16`:** 8 warps (`256` threads/CTA) load $M_{\text{table}}$ (`4 KiB`) **once** into `a[0..3]` registers at kernel entry — zero SMEM reads for $A$!
- **Witness memory IS already PTX `.col` `B`-fragment order:** `blk[(j0 + groupID) * 16 + half * 8 + tid_g]` and `+ 4` load directly into `b[0]` and `b[1]` with 100% coalesced 32-byte reads and **zero input transpose**!
- Only `1 KiB` SMEM is needed to pack the `64 × 128` output bits into coalesced SoA `table_out`.

### B. `src/pack_products_bmma.cu` — Fused `leanVM` `Layer::pack_products`
- Each CTA (`256` threads = 8 warps) owns **2 packs (`96` product bits = `12` `n8` BMMA tiles, zero pack straddling!)** across a grid-stride loop of `task`s (`16 × 256 = 4,096` CTAs at `KECCAK_N_LOG=20`).
- Inside each of the `7` `K`-tiles (`K = 1600` padded to `7 × 256 = 1792`):
  1. Each thread computes the 47-bit `chi` product `ones*u[j] ^ (ones^u[j+1])*u[j+2]` for its position `j` and pack pair `(q0, q1)`.
  2. **`__ballot_sync(0xffffffffu, (p >> c) & 1)`** performs a **1-instruction warp-level bit transpose** across 32 consecutive positions directly into column-major `s_P[96][8]` (`3 KiB` SMEM) — completely eliminating explicit bit-transpose loops!
  3. All 8 warps execute `12` `m16n8k256` BMMA instructions (`393,216` $\mathbb{F}_2$ MACs/warp/`K`-tile).
- After 7 `K`-tiles, `(acc & 1)` produces exact `96` `F128` elements, scaled by `eq_task[task]` and XOR-accumulated. Total SMEM = **`14.5 KiB`** (`4 KiB` `s_W` + `3 KiB` `s_P` + `1.5 KiB` `s_C` + `6 KiB` cached `s_rmfe` tables, zero local-memory spill).

### C. `src/gf2_gemm_bmma.cu` — General `128 × 1600 × N` $\mathbb{F}_2$ GEMM
- Tiled `128 × 64` per CTA (`8` warps × `8` `n8` tiles), `6 KiB` SMEM (`s_W[128][8]` + `s_P[64][8]`), 7 unrolled `K`-tiles, ready to benchmark peak sustained TOPS-bit on any NVIDIA GPU.

---

## 4. Host-Side Warp-32 Emulator Verification Results

Verified locally via `make verify-cpu` (`g++ -O3 -std=c++17 -Wall -Wextra -Werror`, zero warnings):

| Suite | Workload | Reference Oracle | Status |
|---|---|---|---|
| `[1]` Raw PTX `m16n8k256` | 100 random `16 × 256 × 8` tiles | Naive scalar `s32` & $\mathbb{F}_2$ bit dot | **100% BIT-EXACT** |
| `[2]` `gf2_gemm_m128_k1600_bmma` | `128 × 1600 × 1536` (7 `K`-tiles) | Naive CPU $\mathbb{F}_2$ GEMM | **100% BIT-EXACT** |
| `[3]` `Layer::pack_products` BMMA | 4 tasks (2,048 perms), `32 × 47` `F128`s | Exact `leanVM` `RMFE` + `chi` + `F128` oracle | **100% BIT-EXACT** |
| `[4]` `Layer::table` BMMA | 8 rows × 1,600 pos (`K=256`, 1 step) | Exact `leanVM` `PowerField::reduce` oracle | **100% BIT-EXACT** |

---

## 5. Roofline Performance Projections (`KECCAK_N_LOG=20, depth=12`, 1,048,576 Perms)

Total work per layer at `KECCAK_N_LOG=20`:
- **`Layer::pack_products`:** `4,096 tasks × 1,600 pos × 1,536 bits × 128 output bits` = **`1.288 × 10^12` $\mathbb{F}_2$ bit-MACs** + `419 MiB` witness read.
- **`Layer::table`:** `8,192 rows × 1,600 pos × 256 in × 128 out` = **`4.295 × 10^11` $\mathbb{F}_2$ bit-MACs** + `419 MiB` read + `200 MiB` write = **`619 MiB` total VRAM traffic** (100% memory-bandwidth bound on Tensor Cores!).

| GPU | Arch | Mem BW | Peak 1-Bit BMMA TOPS-bit | `Layer::pack_products` (1 layer) | `Layer::table` (1 layer) | Projected 12-Layer Core Prover* |
|---|---|---:|---:|---:|---:|---:|
| **AMD RX 9060 XT ($350)** *(wgpu M4RI-8, measured)* | GFX1200 | 288 GB/s | *(no BMMA: 131 TOPS-bit M4RI-8)* | **12.93 ms** | **2.47 ms** | **921 ms** (`1.14M perms/s`) |
| **NVIDIA RTX 4090** *(projected BMMA)* | `sm_89` | 1,008 GB/s | ~1,320 TOPS-bit | **~1.6–2.2 ms** | **~0.68 ms** | **~150–190 ms** (`~6.0M perms/s`) |
| **NVIDIA H100 SXM** *(projected BMMA)* | `sm_90` | 3,350 GB/s | ~2,000+ TOPS-bit | **~1.0–1.5 ms** | **~0.22 ms** | **~95–125 ms** (`~9.5M perms/s`) |
| **NVIDIA RTX 5090** *(projected BMMA)* | `sm_120` | 1,792 GB/s | ~3,350 TOPS-bit | **~0.8–1.2 ms** | **~0.38 ms** | **~100–135 ms** (`~8.5M perms/s`) |

*\*Includes `Witness::generate` + `PCS Commit (NTT + Merkle)` + `12 × (PackProducts + SkipSums + TableMaps + QuadSums + RoundFold)` using BMMA for `pack_products` & `table_maps` and native CUDA PTX (`LOP3.LUT` + `SHFL`) for `skip_sums` & `ntt`.*

---

## 6. 1-Command Reproduction

```bash
# Run bit-exact warp-32 emulator verification on any CPU host:
cd /home/unbalancedparen/projects/zk-research/prototypes/leanvm-cuda-bmma
make verify-cpu

# Build & benchmark all 3 native CUDA BMMA kernels on an NVIDIA GPU:
make bench ARCH=sm_89   # RTX 4090 (or sm_90 for H100, sm_120 for RTX 5090)
```
