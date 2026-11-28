// SPDX-License-Identifier: Apache-2.0 OR MIT
// Native CUDA 1-Bit Tensor Core (`BMMA`) `leanVM` `Layer::table` (`256 -> 128` bits/position):
//
// Astonishing hardware-algorithm match:
//   - Input per `(row, position j)`: 16 packs x 16 bits = **EXACTLY K = 256 bits** (8 contiguous u32s in witness!).
//   - Output per `(row, position j)`: 1 `PowerField` `Element` = **EXACTLY M = 128 bits** (`8 x m16` tiles!).
//   - Matrix `M_table` (128 x 256 bits = 4 KiB) is IDENTICAL across all 8,192 rows x 1,600 positions = 13.1M elements!
//   - **ZERO K-LOOP!** Literally ONE SINGLE `mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc`
//     instruction per warp per 8 positions!
//   - **ZERO TRANSPOSE ON INPUT!** Witness memory (`seg_blocks[blk_base + j * 16 + half * 8 + 0..7]`) is
//     ALREADY in exact PTX `m16n8k256` `.col` `B`-fragment layout:
//       `b.r[0] = witness[(j0 + groupID) * 16 + half * 8 + threadID_in_group]`
//       `b.r[1] = witness[(j0 + groupID) * 16 + half * 8 + threadID_in_group + 4]`
//   - `M_table` (4 KiB) stays PERMANENTLY in `a.r[0..3]` registers of the 8 warps for the entire kernel!

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

#include "../include/bmma_gf2.cuh"
#include "../include/leanvm_math.cuh"

#if defined(__CUDACC__)
#include <cuda_runtime.h>

/// Compute `leanVM` `Layer::table` directly from VRAM witness slabs into SoA `table_out[row * 3200 + j / + 1600]`.
/// Grid: `(25, n_rows, 1)` where `blockIdx.x = lane (0..24)` (64 positions = 8 x n8 tiles!), `blockIdx.y = row (0..n_rows-1)`.
/// Block: `256` threads = 8 warps (`warp_id = 0..7` owns output bits `16*warp_id .. 16*warp_id+15`).
__global__ void table_maps_bmma_kernel(
    const uint32_t* __restrict__ seg0_blocks,
    const uint32_t* __restrict__ seg1_blocks,
    const uint32_t* __restrict__ M_table, // [128][8] u32s (4 KiB)
    uint64_t* __restrict__ table_out,     // [n_rows * 3200] u64s (SoA: lo[0..1599], hi[1600..3199])
    uint32_t n_rows,
    uint32_t n_blocks_per_seg
) {
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;   // 0..7 -> output bits 16*warp_id .. 16*warp_id+15
    const uint32_t lane_id = tid & 31u;
    const uint32_t gid     = lane_id >> 2; // 0..7 -> position within 8-position group!
    const uint32_t tid_g   = lane_id & 3u; // 0..3 -> u32 word within half-block!

    const uint32_t lane    = blockIdx.x; // 0..24 (64 positions!)
    const uint32_t row     = blockIdx.y; // 0..n_rows-1
    if (row >= n_rows) return;

    const uint32_t task    = row >> 1;
    const uint32_t half    = row & 1u;
    const bool use_seg1    = task >= n_blocks_per_seg;
    const uint32_t local_g = use_seg1 ? (task - n_blocks_per_seg) : task;
    const uint32_t* blk    = (use_seg1 ? seg1_blocks : seg0_blocks) + local_g * leanvm::BLOCK_U32;

    // 1. Load `M_table` fragment ONCE into registers `a.r[0..3]` (stays resident for all 8 n8 tiles!)
    const bmma::FragA a = bmma::load_frag_a_rowmajor(&M_table[warp_id * 16u * 8u], 8u, lane_id);

    // 2. Tiny 1 KiB SMEM output buffer for 64 positions x 4 u32s (zero-bank-conflict SoA scatter)
    __shared__ uint32_t s_out[64 * 4];
    s_out[tid] = 0u;
    __syncthreads();

    const uint32_t j_lane_base = lane * 64u;
    const uint32_t half_off    = half * 8u;
    const uint32_t row_lo      = warp_id * 16u + gid;
    const uint32_t row_hi      = row_lo + 8u;
    const uint32_t col_off     = tid_g * 2u;
    const uint32_t word_idx    = warp_id >> 1;
    const uint32_t bit_lo      = 1u << (row_lo & 31u);
    const uint32_t bit_hi      = 1u << (row_hi & 31u);

    // 3. Process 8 groups of 8 positions = 64 positions (= 1 full Keccak lane!)
    //    LITERALLY ONE SINGLE `m16n8k256` BMMA INSTRUCTION PER GROUP (K = 256 -> K_tiles = 1)!!
    #pragma unroll
    for (uint32_t grp = 0; grp < 8u; ++grp) {
        const uint32_t j_pos = j_lane_base + grp * 8u + gid;
        // Direct coalesced load into B fragment — witness layout IS PTX `.col` order!
        bmma::FragB b;
        b.r[0] = blk[j_pos * 16u + half_off + (tid_g + 0u)];
        b.r[1] = blk[j_pos * 16u + half_off + (tid_g + 4u)];

        bmma::FragAcc zero_c;
        bmma::acc_zero(zero_c);
        bmma::FragAcc d;
        bmma::m16n8k256_and_popc(d, a, b, zero_c);

        const uint32_t p0 = grp * 8u + col_off + 0u;
        const uint32_t p1 = grp * 8u + col_off + 1u;
        if (d.r[0] & 1) atomicOr(&s_out[p0 * 4u + word_idx], bit_lo);
        if (d.r[1] & 1) atomicOr(&s_out[p1 * 4u + word_idx], bit_lo);
        if (d.r[2] & 1) atomicOr(&s_out[p0 * 4u + word_idx], bit_hi);
        if (d.r[3] & 1) atomicOr(&s_out[p1 * 4u + word_idx], bit_hi);
    }
    __syncthreads();

    // 4. Coalesced SoA store to `table_out[row * 3200 + j]` (lo) and `+ 1600` (hi)
    if (tid < 64u) {
        const uint32_t j = j_lane_base + tid;
        const uint64_t lo = uint64_t(s_out[tid * 4u + 0u]) | (uint64_t(s_out[tid * 4u + 1u]) << 32);
        const uint64_t hi = uint64_t(s_out[tid * 4u + 2u]) | (uint64_t(s_out[tid * 4u + 3u]) << 32);
        table_out[size_t(row) * leanvm::ROW_U64 + j]                = lo;
        table_out[size_t(row) * leanvm::ROW_U64 + leanvm::BITS + j] = hi;
    }
}

#ifdef BENCH_TABLE_MAPS
int main() {
    // KECCAK_N_LOG=20, depth=12 -> 4,096 tasks -> 8,192 table rows (200 MiB output, 400 MiB input!)
    const uint32_t n_bps  = 2048u;
    const uint32_t n_rows = 4u * n_bps; // 8,192 rows

    leanvm::F128 s = {0x123456789ABCDEF1ULL, 0x0FEDCBA987654321ULL};
    leanvm::PowerField pf = leanvm::PowerField::build(s);
    leanvm::Element fold[leanvm::GROUP];
    for (uint32_t q = 0; q < leanvm::GROUP; ++q) {
        fold[q] = pf.to_poly({0x517cc1b727220a95ULL * (q + 1), 0x2545f4914f6cdd1dULL * (q + 2)});
    }
    uint32_t h_M[128 * 8];
    leanvm::build_table_bmma_matrix(pf, fold, h_M);

    uint32_t *d_seg0 = nullptr, *d_seg1 = nullptr, *d_M = nullptr;
    uint64_t *d_out = nullptr;
    const size_t seg_bytes = size_t(n_bps) * leanvm::BLOCK_U32 * sizeof(uint32_t);
    const size_t out_bytes = size_t(n_rows) * leanvm::ROW_U64 * sizeof(uint64_t);
    cudaMalloc(&d_seg0, seg_bytes);
    cudaMalloc(&d_seg1, seg_bytes);
    cudaMemset(d_seg0, 0x5A, seg_bytes);
    cudaMemset(d_seg1, 0xA5, seg_bytes);
    cudaMalloc(&d_M, sizeof(h_M));
    cudaMalloc(&d_out, out_bytes);
    cudaMemcpy(d_M, h_M, sizeof(h_M), cudaMemcpyHostToDevice);

    dim3 grid(25, n_rows, 1);
    table_maps_bmma_kernel<<<grid, 256>>>(d_seg0, d_seg1, d_M, d_out, n_rows, n_bps);
    cudaDeviceSynchronize();

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    const int iters = 20;
    cudaEventRecord(t0);
    for (int i = 0; i < iters; ++i) {
        table_maps_bmma_kernel<<<grid, 256>>>(d_seg0, d_seg1, d_M, d_out, n_rows, n_bps);
    }
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    ms /= iters;

    const double bytes = double(2 * seg_bytes + out_bytes);
    const double gbs = bytes / (ms * 1e-3) / 1e9;
    printf("[BMMA Layer::table] KECCAK_N_LOG=20 (%u rows = %.0f MiB): %.3f ms (%.1f GB/s)\n",
           n_rows, double(out_bytes) / (1024.0 * 1024.0), ms, gbs);

    cudaFree(d_seg0); cudaFree(d_seg1); cudaFree(d_M); cudaFree(d_out);
    return 0;
}
#endif
#endif // __CUDACC__
