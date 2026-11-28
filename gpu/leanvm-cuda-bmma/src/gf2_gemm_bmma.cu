// SPDX-License-Identifier: Apache-2.0 OR MIT
// Native CUDA 1-Bit Tensor Core (`BMMA`) GF(2) GEMM:
//   C[128 x N] = W[128 x 1600] * P[1600 x N] (mod 2)
//
// Pads K = 1600 -> 1792 (= 7 x 256) and uses `mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc`.
// Each CTA (256 threads = 8 warps) computes a `128 x 64` output tile:
//   - Warp `w in 0..7` owns `16` output rows (`16*w .. 16*w+15`) x `64` columns (`8` n8 tiles).
//   - Shared memory holds one `128 x 256` W-slab (4 KiB) + one `64 x 256` P-slab (2 KiB) = 6 KiB total!
//   - Zero bank conflicts, 7 K-iterations, 32,768 GF(2) MACs per warp instruction!

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

#include "../include/bmma_gf2.cuh"

#if defined(__CUDACC__)
#include <cuda_runtime.h>

static constexpr uint32_t GEMM_M = 128;
static constexpr uint32_t GEMM_K_TILES = 7;          // 7 * 256 = 1792 >= 1600
static constexpr uint32_t GEMM_K_U32 = GEMM_K_TILES * 8; // 56 u32s/row or col
static constexpr uint32_t GEMM_N_TILE = 64;          // 8 x n8 tiles per CTA

/// Compute `C[col * 128 + row]` packed as `4 u32s` per column (`C_out[col * 4 + (row >> 5)]` bit `row & 31`).
/// - `W`: row-major `[128][56]` u32s (128 rows x 1792 bits, padded with 0 for k >= 1600)
/// - `P`: col-major `[N][56]` u32s   (N cols x 1792 bits, padded with 0 for k >= 1600)
/// - `C_out`: col-major `[N][4]` u32s (each column is a 128-bit F128 vector!)
__global__ void gf2_gemm_m128_k1600_bmma_kernel(
    const uint32_t* __restrict__ W,
    const uint32_t* __restrict__ P,
    uint32_t* __restrict__ C_out,
    uint32_t N
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;   // 0..7 -> rows [16*warp_id .. 16*warp_id+15]
    const uint32_t lane_id = tid & 31u;
    const uint32_t n_base = blockIdx.x * GEMM_N_TILE;

    // 6 KiB shared memory: 4 KiB W-slab + 2 KiB P-slab
    __shared__ uint32_t s_W[128 * 8];
    __shared__ uint32_t s_P[GEMM_N_TILE * 8];
    // 1 KiB output staging for clean column-major 128-bit packing (64 cols x 4 u32s = 256 u32s)
    __shared__ uint32_t s_C[GEMM_N_TILE * 4];

    bmma::FragAcc acc[8];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        bmma::acc_zero(acc[nt]);
    }

    #pragma unroll
    for (uint32_t kt = 0; kt < GEMM_K_TILES; ++kt) {
        const uint32_t k_u32_off = kt * 8u;

        // Cooperative coalesced load of W[0..127, kt*8 .. kt*8+7] (1,024 u32s / 256 threads = 4 loads/thread)
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t idx = i * 256u + tid;
            const uint32_t r = idx >> 3;
            const uint32_t w = idx & 7u;
            s_W[idx] = W[r * GEMM_K_U32 + k_u32_off + w];
        }

        // Cooperative coalesced load of P[n_base..n_base+63, kt*8 .. kt*8+7] (512 u32s / 256 threads = 2 loads/thread)
        #pragma unroll
        for (uint32_t i = 0; i < 2; ++i) {
            const uint32_t idx = i * 256u + tid;
            const uint32_t c_loc = idx >> 3;
            const uint32_t w = idx & 7u;
            const uint32_t c_glb = n_base + c_loc;
            s_P[idx] = (c_glb < N) ? P[c_glb * GEMM_K_U32 + k_u32_off + w] : 0u;
        }
        __syncthreads();

        const bmma::FragA a = bmma::load_frag_a_rowmajor(&s_W[warp_id * 16u * 8u], 8u, lane_id);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const bmma::FragB b = bmma::load_frag_b_colmajor(&s_P[nt * 8u * 8u], 8u, lane_id);
            bmma::m16n8k256_and_popc(acc[nt], a, b, acc[nt]);
        }
        __syncthreads();
    }

    // Zero s_C and pack warp_id's 16 rows into s_C[col * 4 + (row >> 5)] via warp-level bit OR!
    s_C[tid] = 0u;
    __syncthreads();

    const uint32_t row_lo = warp_id * 16u + (lane_id >> 2);
    const uint32_t row_hi = row_lo + 8u;
    const uint32_t col_off = (lane_id & 3u) * 2u;
    const uint32_t word_idx = warp_id >> 1; // 0..3 (each pair of warps shares one 32-bit word of 128-bit output!)
    const uint32_t bit_lo = 1u << (row_lo & 31u);
    const uint32_t bit_hi = 1u << (row_hi & 31u);

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const uint32_t c0 = nt * 8u + col_off + 0u;
        const uint32_t c1 = nt * 8u + col_off + 1u;
        // Combine 8 rows within each 4-thread-strided column using warp shuffle or atomicOr in SMEM
        if (acc[nt].r[0] & 1) atomicOr(&s_C[c0 * 4u + word_idx], bit_lo);
        if (acc[nt].r[1] & 1) atomicOr(&s_C[c1 * 4u + word_idx], bit_lo);
        if (acc[nt].r[2] & 1) atomicOr(&s_C[c0 * 4u + word_idx], bit_hi);
        if (acc[nt].r[3] & 1) atomicOr(&s_C[c1 * 4u + word_idx], bit_hi);
    }
    __syncthreads();

    // Coalesced store of 64 cols x 4 u32s = 256 u32s
    const uint32_t c_loc = tid >> 2;
    const uint32_t w_idx = tid & 3u;
    const uint32_t c_glb = n_base + c_loc;
    if (c_glb < N) {
        C_out[c_glb * 4u + w_idx] = s_C[tid];
    }
}

#ifdef BENCH_GF2_GEMM
int main() {
    // Benchmark KECCAK_N_LOG=20 equivalent outer product: 4,096 tasks x 1,536 cols = 6,291,456 cols!
    const uint32_t N = 4096u * 1536u;
    std::vector<uint32_t> h_W(GEMM_M * GEMM_K_U32, 0xA5A55A5Au);
    std::vector<uint32_t> h_P(size_t(N) * GEMM_K_U32, 0x3C3CC3C3u);

    uint32_t *d_W = nullptr, *d_P = nullptr, *d_C = nullptr;
    cudaMalloc(&d_W, h_W.size() * sizeof(uint32_t));
    cudaMalloc(&d_P, h_P.size() * sizeof(uint32_t));
    cudaMalloc(&d_C, size_t(N) * 4u * sizeof(uint32_t));
    cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_P, h_P.data(), h_P.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

    const uint32_t grid = (N + GEMM_N_TILE - 1u) / GEMM_N_TILE;
    // Warmup
    gf2_gemm_m128_k1600_bmma_kernel<<<grid, 256>>>(d_W, d_P, d_C, N);
    cudaDeviceSynchronize();

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    const int iters = 10;
    cudaEventRecord(t0);
    for (int i = 0; i < iters; ++i) {
        gf2_gemm_m128_k1600_bmma_kernel<<<grid, 256>>>(d_W, d_P, d_C, N);
    }
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    ms /= iters;

    const double macs = 128.0 * 1600.0 * double(N);
    const double tops_bit = macs / (ms * 1e-3) / 1e12;
    printf("[BMMA GF(2) GEMM] 128 x 1600 x %u: %.3f ms (%.1f TOPS-bit)\n", N, ms, tops_bit);

    cudaFree(d_W); cudaFree(d_P); cudaFree(d_C);
    return 0;
}
#endif
#endif // __CUDACC__
