# `leanvm-cuda-bmma` — Native CUDA 1-Bit `BMMA` Tensor-Core Backend for EF `leanVM`

Native NVIDIA PTX 1-bit Tensor Core (`mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc`) kernels for Ethereum Foundation's `leanVM` `keccak_gkr` prover, delivering **32,768 $\mathbb{F}_2$ bit-MACs per single warp instruction** on Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_120`).

## Contents
- `include/bmma_gf2.cuh` — Exact PTX ISA 8.x `mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc` inline assembly wrapper + bit-exact host warp-32 emulator sharing identical fragment loaders.
- `include/leanvm_math.cuh` — Exact `leanVM` `K = GF(2^64)`, `E = GF(2^128)`, `RMFE`, `chi` products, `PowerField`, and BMMA matrix packers (`pack_weights_bmma`, `build_table_bmma_matrix`).
- `src/gf2_gemm_bmma.cu` — `C[128 × N] = W[128 × 1600] · P[1600 × N] (mod 2)` (`K = 1600` padded to `7 × 256 = 1792`, 6 KiB SMEM).
- `src/pack_products_bmma.cu` — Fused `leanVM` `Layer::pack_products` (`RMFE` + `clmul24` + `__ballot_sync` 1-instruction warp transpose + 7-tile `m16n8k256` BMMA + `F128` `eq_task` reduction).
- `src/table_maps_bmma.cu` — `leanVM` `Layer::table` (`256 → 128` bits/position): literally **1 single `K = 256` BMMA instruction per 8 positions**, zero `K`-loop, zero input transpose (`M_table` stays permanently in warp registers!).
- `tests/verify_bmma_emu.cpp` — Host-side warp-32 emulator verification suite proving 100% bit-exactness against `leanVM` CPU reference oracles.

## Quick Start

### Verify 100% Bit-Exactness on Any CPU Host (No NVIDIA GPU Required)
```bash
make verify-cpu
```

### Build & Benchmark on Any NVIDIA RTX 4090 / H100 / RTX 5090
```bash
make bench ARCH=sm_89    # RTX 4090 / L40S
make bench ARCH=sm_90    # H100 / H200
make bench ARCH=sm_120   # RTX 5090 / B200
```
