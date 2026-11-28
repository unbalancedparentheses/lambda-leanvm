// SPDX-License-Identifier: Apache-2.0 OR MIT
// Fused EF `leanVM` `Layer::pack_products` on NVIDIA 1-Bit Tensor Cores (`BMMA`):
//
// Computes `per_pack[32][47]` (`F128`):
//   per_pack[q][c] = sum_{task} eq_task[task] * sum_{j=0}^{1599} W[j] * bit_c(chi_product(task, j, q))
//
// Key Architecture:
//   - Each CTA (`256` threads = 8 warps) processes ONE pack-pair `pp in 0..15` (`2 packs x 48 bits = 96 cols`
//     = EXACTLY 12 `n8` BMMA tiles, ZERO pack straddling!) across a grid-stride loop of `task`s!
//   - Inside the `K = 1600` loop (`7` tiles of `256` positions, `k_tile = 0..6`):
//     1. All 256 threads compute `rmfe_chi_product` for 1 position (`j = k_tile*256 + tid`) x 2 packs
//        and transpose 2 x 48 product bits directly into column-major `s_P[96][8]` (3 KiB SMEM!).
//     2. All 256 threads cooperatively load `W[0..127, k_tile*8 .. k_tile*8+7]` into `s_W[128][8]` (4 KiB SMEM!).
//     3. 8 warps execute `12` `mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc` instructions
//        (12 x 32,768 = 393,216 GF(2) bit-MACs per warp per K-tile!).
//   - After 7 K-tiles, `(acc & 1)` gives exact `128 x 96` F128 outputs (`2 packs x 48 coeffs`),
//     multiplied by `eq_task[task]` in `E = GF(2^128)` and XOR-accumulated per CTA!
//   - Total Shared Memory = 4 KiB (`s_W`) + 3 KiB (`s_P`) + 1.5 KiB (`s_C`) = ONLY 8.5 KiB!

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

#include "../include/bmma_gf2.cuh"
#include "../include/leanvm_math.cuh"

#if defined(__CUDACC__)
#include <cuda_runtime.h>

static constexpr uint32_t PP_K_TILES = 7;
static constexpr uint32_t PP_K_U32   = 56;
static constexpr uint32_t PP_COLS    = 96; // 2 packs x 48 bits = 12 n8 tiles

__device__ __forceinline__ uint16_t load_pack_u16(
    const uint32_t* seg_blocks, uint32_t blk_base, uint32_t j, uint32_t q
) {
    const uint32_t w = seg_blocks[blk_base + j * 16u + (q >> 1)];
    return uint16_t((w >> ((q & 1u) * 16u)) & 0xffffu);
}

/// Fused `Layer::pack_products` BMMA kernel.
/// Grid: `(16, n_wg_t, 1)` where `blockIdx.x = pack_pair (0..15)`, `blockIdx.y = wg_t (0..n_wg_t-1)`.
/// Writes `partials[(wg_t * 32 + q) * 48 + c]` (`F128`), reduced across `wg_t` by `reduce_pack_partials`.
__global__ void pack_products_bmma_kernel(
    const uint32_t* __restrict__ seg0_blocks,
    const uint32_t* __restrict__ seg1_blocks,
    const uint32_t* __restrict__ W_bmma,      // [128][56] u32s (28 KiB, L1/L2 resident)
    const leanvm::F128* __restrict__ eq_task, // [n_tasks]
    const leanvm::RmfeTables* __restrict__ rmfe_tbl,
    leanvm::F128* __restrict__ partials,      // [n_wg_t * 32 * 48]
    uint32_t n_tasks,
    uint32_t n_blocks_per_seg
) {
    const uint32_t tid     = threadIdx.x; // 0..255
    const uint32_t warp_id = tid >> 5;    // 0..7 -> rows [16*warp_id .. 16*warp_id+15]
    const uint32_t lane_id = tid & 31u;
    const uint32_t pp      = blockIdx.x;  // 0..15 -> packs q0 = 2*pp, q1 = 2*pp + 1
    const uint32_t q0      = pp * 2u;
    const uint32_t q1      = q0 + 1u;
    const uint32_t wg_t    = blockIdx.y;
    const uint32_t n_wg_t  = gridDim.y;

    // 14.5 KiB total SMEM: 4 KiB W + 3 KiB P + 1.5 KiB C + 6 KiB RMFE tables (ZERO local-memory spill!)
    __shared__ uint32_t s_W[128 * 8];
    __shared__ uint32_t s_P[PP_COLS * 8]; // 96 cols x 8 u32s (256 positions)
    __shared__ uint32_t s_C[PP_COLS * 4]; // 96 cols x 4 u32s = 96 F128s
    __shared__ leanvm::RmfeTables s_rmfe;

    // Cooperatively load RMFE tables once into SMEM (256 threads = 1 entry per thread!)
    s_rmfe.emb_lo[tid] = rmfe_tbl->emb_lo[tid];
    s_rmfe.emb_hi[tid] = rmfe_tbl->emb_hi[tid];
    s_rmfe.lin_lo[tid] = rmfe_tbl->lin_lo[tid];
    s_rmfe.lin_hi[tid] = rmfe_tbl->lin_hi[tid];
    if (tid == 0u) s_rmfe.ones = rmfe_tbl->ones;
    __syncthreads();

    // Accumulate 96 F128s across tasks (`tid < 96` each owns 1 column `(pack, coeff)`!)
    leanvm::F128 total_col = {0ULL, 0ULL};

    for (uint32_t task = wg_t; task < n_tasks; task += n_wg_t) {
        const bool use_seg1 = task >= n_blocks_per_seg;
        const uint32_t local_g = use_seg1 ? (task - n_blocks_per_seg) : task;
        const uint32_t blk_base = local_g * leanvm::BLOCK_U32;
        const uint32_t* blk = use_seg1 ? seg1_blocks : seg0_blocks;

        bmma::FragAcc acc[12];
        #pragma unroll
        for (int nt = 0; nt < 12; ++nt) {
            bmma::acc_zero(acc[nt]);
        }

        #pragma unroll
        for (uint32_t kt = 0; kt < PP_K_TILES; ++kt) {
            const uint32_t j = kt * 256u + tid;
            const uint32_t kw = tid >> 5;   // 0..7 (which u32 along K=256)
            const uint32_t kb = tid & 31u;  // 0..31 (which bit within u32 = lane_id!)

            // 1. Compute exact 47-bit `chi` product for `q0` and `q1` at position `j`
            uint64_t p0 = 0ULL, p1 = 0ULL;
            if (j < leanvm::BITS) {
                const uint32_t j1 = leanvm::along_pos(j, 1u);
                const uint32_t j2 = leanvm::along_pos(j, 2u);
                p0 = leanvm::rmfe_chi_product(
                    s_rmfe,
                    load_pack_u16(blk, blk_base, j, q0),
                    load_pack_u16(blk, blk_base, j1, q0),
                    load_pack_u16(blk, blk_base, j2, q0)
                );
                p1 = leanvm::rmfe_chi_product(
                    s_rmfe,
                    load_pack_u16(blk, blk_base, j, q1),
                    load_pack_u16(blk, blk_base, j1, q1),
                    load_pack_u16(blk, blk_base, j2, q1)
                );
            }

            // 2. Warp-ballot transpose! Across the 32 lanes of warp `kw`, `__ballot_sync` packs
            //    bit `c` of all 32 positions `kt*256 + kw*32 + 0..31` into ONE u32 in 1 instruction!!
            //    ZERO SMEM bank conflicts, ZERO bit-transpose loops!
            #pragma unroll
            for (uint32_t c = 0; c < 48u; ++c) {
                const uint32_t col0 = __ballot_sync(0xffffffffu, (p0 >> c) & 1ULL);
                const uint32_t col1 = __ballot_sync(0xffffffffu, (p1 >> c) & 1ULL);
                if (kb == 0u) {
                    s_P[(0u  + c) * 8u + kw] = col0;
                    s_P[(48u + c) * 8u + kw] = col1;
                }
            }

            // 3. Cooperative load of W[0..127, kt*8 .. kt*8+7]
            const uint32_t k_u32_off = kt * 8u;
            #pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t idx = i * 256u + tid;
                const uint32_t r = idx >> 3;
                const uint32_t w = idx & 7u;
                s_W[idx] = W_bmma[r * PP_K_U32 + k_u32_off + w];
            }
            __syncthreads();

            // 4. 1-Bit Tensor Core BMMA: 12 x m16n8k256 = 393,216 GF(2) MACs per warp!
            const bmma::FragA a = bmma::load_frag_a_rowmajor(&s_W[warp_id * 16u * 8u], 8u, lane_id);
            #pragma unroll
            for (int nt = 0; nt < 12; ++nt) {
                const bmma::FragB b = bmma::load_frag_b_colmajor(&s_P[nt * 8u * 8u], 8u, lane_id);
                bmma::m16n8k256_and_popc(acc[nt], a, b, acc[nt]);
            }
            __syncthreads();
        }

        // Pack 128 x 96 GF(2) bits into s_C[96][4] (each column is an F128!)
        if (tid < PP_COLS * 4u) s_C[tid] = 0u;
        if (tid + 256u < PP_COLS * 4u) s_C[tid + 256u] = 0u;
        __syncthreads();

        const uint32_t row_lo   = warp_id * 16u + (lane_id >> 2);
        const uint32_t row_hi   = row_lo + 8u;
        const uint32_t col_off  = (lane_id & 3u) * 2u;
        const uint32_t word_idx = warp_id >> 1;
        const uint32_t bit_lo   = 1u << (row_lo & 31u);
        const uint32_t bit_hi   = 1u << (row_hi & 31u);

        #pragma unroll
        for (int nt = 0; nt < 12; ++nt) {
            const uint32_t c0 = nt * 8u + col_off + 0u;
            const uint32_t c1 = nt * 8u + col_off + 1u;
            if (acc[nt].r[0] & 1) atomicOr(&s_C[c0 * 4u + word_idx], bit_lo);
            if (acc[nt].r[1] & 1) atomicOr(&s_C[c1 * 4u + word_idx], bit_lo);
            if (acc[nt].r[2] & 1) atomicOr(&s_C[c0 * 4u + word_idx], bit_hi);
            if (acc[nt].r[3] & 1) atomicOr(&s_C[c1 * 4u + word_idx], bit_hi);
        }
        __syncthreads();

        // Scale each column's F128 by `eq_task[task]` and XOR-accumulate!
        if (tid < PP_COLS) {
            const uint64_t lo = uint64_t(s_C[tid * 4u + 0u]) | (uint64_t(s_C[tid * 4u + 1u]) << 32);
            const uint64_t hi = uint64_t(s_C[tid * 4u + 2u]) | (uint64_t(s_C[tid * 4u + 3u]) << 32);
            total_col ^= leanvm::f128_mul({lo, hi}, eq_task[task]);
        }
        __syncthreads();
    }

    if (tid < PP_COLS) {
        const uint32_t q_out = (tid < 48u) ? q0 : q1;
        const uint32_t c_out = (tid < 48u) ? tid : (tid - 48u);
        partials[(wg_t * leanvm::PACKS + q_out) * 48u + c_out] = total_col;
    }
}

#ifdef BENCH_PACK_PRODUCTS
int main() {
    // KECCAK_N_LOG=20, depth=12 -> 2 segments x 2,048 blocks = 4,096 tasks!
    const uint32_t n_bps   = 2048u;
    const uint32_t n_tasks = 2u * n_bps;
    const uint32_t n_wg_t  = 256u; // 16 * 256 = 4,096 CTAs

    leanvm::RmfeTables h_rmfe = leanvm::build_rmfe_tables();
    std::vector<leanvm::F128> h_weights(leanvm::BITS);
    for (uint32_t j = 0; j < leanvm::BITS; ++j) {
        h_weights[j] = {0x9E3779B97F4A7C15ULL * (j + 1), 0xBF58476D1CE4E5B9ULL * (j + 3)};
    }
    std::vector<uint32_t> h_W(128 * PP_K_U32);
    leanvm::pack_weights_bmma(h_weights.data(), h_W.data());
    std::vector<leanvm::F128> h_eq(n_tasks, {0x123456789ABCDEF0ULL, 0xFEDCBA9876543210ULL});

    uint32_t *d_seg0 = nullptr, *d_seg1 = nullptr, *d_W = nullptr;
    leanvm::F128 *d_eq = nullptr, *d_part = nullptr;
    leanvm::RmfeTables *d_rmfe = nullptr;
    const size_t seg_bytes = size_t(n_bps) * leanvm::BLOCK_U32 * sizeof(uint32_t);
    cudaMalloc(&d_seg0, seg_bytes);
    cudaMalloc(&d_seg1, seg_bytes);
    cudaMemset(d_seg0, 0x5A, seg_bytes);
    cudaMemset(d_seg1, 0xA5, seg_bytes);
    cudaMalloc(&d_W, h_W.size() * sizeof(uint32_t));
    cudaMalloc(&d_eq, h_eq.size() * sizeof(leanvm::F128));
    cudaMalloc(&d_rmfe, sizeof(leanvm::RmfeTables));
    cudaMalloc(&d_part, size_t(n_wg_t) * leanvm::PACKS * 48u * sizeof(leanvm::F128));
    cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_eq, h_eq.data(), h_eq.size() * sizeof(leanvm::F128), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rmfe, &h_rmfe, sizeof(leanvm::RmfeTables), cudaMemcpyHostToDevice);

    dim3 grid(16, n_wg_t, 1);
    pack_products_bmma_kernel<<<grid, 256>>>(d_seg0, d_seg1, d_W, d_eq, d_rmfe, d_part, n_tasks, n_bps);
    cudaDeviceSynchronize();

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    const int iters = 10;
    cudaEventRecord(t0);
    for (int i = 0; i < iters; ++i) {
        pack_products_bmma_kernel<<<grid, 256>>>(d_seg0, d_seg1, d_W, d_eq, d_rmfe, d_part, n_tasks, n_bps);
    }
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    ms /= iters;

    const double macs = 128.0 * 1600.0 * double(n_tasks) * 1536.0;
    const double tops_bit = macs / (ms * 1e-3) / 1e12;
    printf("[BMMA Layer::pack_products] KECCAK_N_LOG=20 (%u tasks): %.3f ms (%.1f TOPS-bit)\n",
           n_tasks, ms, tops_bit);

    cudaFree(d_seg0); cudaFree(d_seg1); cudaFree(d_W); cudaFree(d_eq); cudaFree(d_rmfe); cudaFree(d_part);
    return 0;
}
#endif
#endif // __CUDACC__
