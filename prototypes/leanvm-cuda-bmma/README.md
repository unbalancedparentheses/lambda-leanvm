# `leanvm-cuda-bmma` — Complete Native NVIDIA CUDA Kernel Suite for EF `leanVM`

Native NVIDIA CUDA + PTX ISA 8.x backend for Ethereum Foundation's `leanVM` `keccak_gkr` prover, combining **1-bit Tensor Cores (`mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc`)**, **1-cycle 3-input boolean LUTs (`lop3.b32` `0x96`/`0xD2`/`0x78`)**, **funnel-shift 64-bit rotations (`__funnelshift_l` / `shf.l.wrap.b32`)**, and **0-SMEM warp primitives (`__shfl_xor_sync`, `__ballot_sync`)** targeting Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_120`).

## Contents

### Shared Dual-Target Headers (`include/`)
- `include/bmma_gf2.cuh` — Exact PTX ISA 8.x `mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc` inline assembly wrapper + bit-exact host warp-32 emulator sharing identical fragment loaders.
- `include/cuda_ptx_ops.cuh` — Portable NVIDIA PTX wrappers + bit-exact host emulators for `lop3.b32` (`0x96` XOR3, `0xD2` Keccak $\chi$, `0x78` GF(2) FMA `a ^ (b & c)`), `__funnelshift_l` 64-bit `rotl64`, `__shfl_xor_sync`, and `__ballot_sync`.
- `include/leanvm_math.cuh` — Exact `leanVM` `K = GF(2^64)`, `E = GF(2^128)`, `RMFE`, `chi` products, `PowerField`, and BMMA matrix packers (`pack_weights_bmma`, `build_table_bmma_matrix`).
- `include/skip_sums_core.cuh` — Shared 4-point packed bit-sliced $\mathrm{GF}(2^8)$ CRT core, linear-deferred 4×4 Karatsuba `B7` MAC (`lop3.b32 0x78`), CRT-to-`F128` linear evaluator, and exact 128-thread (4-warp) CTA emulator.
- `include/keccak_core.cuh` — Standard 24-round Ethereum Keccak-$f[1600]$ (`RC[24]`, `RHO[25]`, `PI[25]`, `190` 32-bit PTX ops/round), Ethereum Keccak-256 (`0x01 ... 0x80` padding), exact `leanVM` PCS padded leaf hasher, pair compressor, and 512-thread witness CTA emulator.

### Native NVIDIA CUDA Kernels (`src/`)
- `src/keccak_merkle_cuda.cu` — Standard 24-round Ethereum Keccak-$f[1600]$ 25-round bit-sliced witness generator (`keccak_witness_cuda_kernel`, `2.0 KiB` SMEM, `__ballot_sync` 1-instruction transpose) + exact `leanVM` Keccak-256 Merkle tree (`keccak256_merkle_leaves_kernel`, `keccak256_merkle_level_kernel`, `keccak256_merkle_subtree_cut4_kernel` with `4.0 KiB` SMEM).
- `src/pack_products_bmma.cu` — Fused `leanVM` `Layer::pack_products` (`RMFE` + `clmul24` + `__ballot_sync` warp transpose + 7-tile `m16n8k256` BMMA + `F128` `eq_task` reduction, `14.5 KiB` SMEM).
- `src/skip_sums_cuda.cu` — 4-point packed bit-sliced $\mathrm{GF}(2^8)$ CRT `Layer::skip_sums` (`skip_sums_4pt_bs_cuda_kernel` + `reduce_skip_partials_kernel`, linear-deferred 4×4 Karatsuba `B7` with `lop3.b32 0x78` + `__shfl_xor_sync` 0-SMEM packing/`p64` reduction, **`15.75 KiB <= 16 KiB` SMEM -> 6 WGs/SM** on `sm_89`/`sm_120`).
- `src/table_maps_bmma.cu` — `leanVM` `Layer::table` (`256 → 128` bits/position): **1 single `K = 256` BMMA instruction per 8 positions**, zero `K`-loop, zero input transpose (`1.0 KiB` SMEM).
- `src/gf2_gemm_bmma.cu` — General `128 × 1600 × N` $\mathbb{F}_2$ GEMM microbenchmark (`6.0 KiB` SMEM).
- `src/bench_full_pipeline.cu` — Unified 5-kernel full-pipeline CUDA benchmark (`witness + keccak_merkle + pack_products_bmma + skip_sums_cuda + table_maps_bmma`) at `KECCAK_N_LOG=20, depth=12`.

### Verification Suite (`tests/`)
- `tests/verify_bmma_emu.cpp` — **8 bit-exact host-side warp-32 PTX emulator suites** compiled with `g++ -O3 -std=c++20 -Wall -Wextra -Werror`, proving **100% bit-exactness** against independent naive scalar `leanVM` and Ethereum Keccak-256 reference oracles with zero NVIDIA GPU required.

## Quick Start

### Verify 100% Bit-Exactness on Any CPU Host (No NVIDIA GPU Required)
```bash
make verify-cpu
```

### Build & Benchmark Complete 5-Kernel Suite on NVIDIA RTX 4090 / H100 / RTX 5090
```bash
make bench ARCH=sm_89    # RTX 4090 / L40S
make bench ARCH=sm_90    # H100 / H200
make bench ARCH=sm_120   # RTX 5090 / B200
```

See [notes/track1-cuda-full-pipeline.md](../../notes/track1-cuda-full-pipeline.md) for full PTX instruction counts, SMEM budgets, SM occupancy analysis (`sm_89`/`sm_90`/`sm_120`), and verification results.
