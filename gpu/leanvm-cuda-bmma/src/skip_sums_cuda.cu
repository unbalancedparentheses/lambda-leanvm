// SPDX-License-Identifier: Apache-2.0 OR MIT
// Native NVIDIA CUDA 4-Point Packed Bit-Sliced GF(2^8) CRT `Layer::skip_sums` Kernel
//
// Architecture Highlights:
//   - Packs 4 CRT points x 8 z-slices into ONE `u32` per bit-plane (`B8` = 8 x u32).
//   - Linear-deferred 4x4 Karatsuba (`B7` accumulators `acc_p0, acc_p1, acc_pm`, 21 regs) using
//     1-cycle PTX `lop3.b32` (`0x78`: `acc ^= a & b`, `0x96`: `a ^ b ^ c`), deferring recombination +
//     GF(2^8) reduction from 120x/task to ONCE per task!
//   - 0-SMEM warp shuffle (`__shfl_xor_sync(0xFFFFFFFFu, ...)`) for 4-point bit-slice packing,
//     uniform cofactor combination, and 16-pack `p64` reduction!
//   - Total Shared Memory = 15.75 KiB (16,128 B <= 16 KiB) -> **6 WGs/SM** on Ada (sm_89) & Blackwell (sm_120),
//     and up to 12+ WGs/SM on Hopper (sm_90)!
//   - Grid `(6, n_wg_t, 1)` schedules all 6 CRT batches for the same `task` concurrently for L2 locality!

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <memory>
#include <vector>

#include "../include/bmma_gf2.cuh"
#include "../include/cuda_ptx_ops.cuh"
#include "../include/leanvm_math.cuh"
#include "../include/skip_sums_core.cuh"

#if defined(__CUDACC__)
#include <cuda_runtime.h>

namespace {

union SkipScratchSmem {
    uint32_t raw[2][16][8];        // 1,024 B: Phase A1 coalesced 8-z staging
    uint32_t p64_warp[4][6][8];    //   768 B: Phase A3 warp-reduced p64 factors
    leanvm::F128 half1_totals[64]; // 1,024 B: Epilogue half-1 F128 combine
};

static_assert(sizeof(SkipScratchSmem) == 1024, "SkipScratchSmem must be exactly 1 KiB");

struct SkipCtaSmem {
    uint32_t eval[2][256];               // 2,048 B (2.00 KiB)
    leanvm::skip::B8 w_bs[5][8][5];      // 6,400 B (6.25 KiB)
    uint32_t fac[2][6][8][16];           // 6,144 B (6.00 KiB, zero bank conflicts!)
    leanvm::F128 crt_eval[4][8];         //   512 B (0.50 KiB)
    SkipScratchSmem scratch;             // 1,024 B (1.00 KiB)
};

// Strictly <= 16 KiB -> guarantees 6 WGs/SM on Ada sm_89 (100 KiB SMEM) & Blackwell sm_120 (100 KiB SMEM)!
static_assert(sizeof(SkipCtaSmem) == 16128 && sizeof(SkipCtaSmem) <= 16384,
              "SkipCtaSmem must stay <= 16 KiB for 6 WGs/SM occupancy");

} // namespace

/// Native CUDA 4-Point Packed Bit-Sliced GF(2^8) CRT `Layer::skip_sums` kernel.
/// Grid:  `(6, n_wg_t, 1)` where `blockIdx.x = batch (0..5)`, `blockIdx.y = wg_t (0..n_wg_t-1)`.
/// Block: `128` threads = 4 warps.
/// Writes `partials[(batch * n_wg_t + wg_t) * 65 + slot_i]` (`F128`), reduced across `(batch, wg_t)`
/// by `reduce_skip_partials_kernel`.
__global__ __launch_bounds__(128, 6) void skip_sums_4pt_bs_cuda_kernel(
    const uint32_t* __restrict__ seg0_blocks,
    const uint32_t* __restrict__ seg1_blocks,
    const leanvm::skip::SkipCrtTables* __restrict__ crt_tbl,
    const leanvm::F128* __restrict__ eq_group, // [2 * n_tasks]
    leanvm::F128* __restrict__ partials,       // [6 * n_wg_t * 65]
    uint32_t n_tasks,
    uint32_t n_blocks_per_seg
) {
    using namespace leanvm;
    using namespace leanvm::skip;

    const uint32_t tid     = threadIdx.x; // 0..127
    const uint32_t warp_id = tid >> 5;    // 0..3
    const uint32_t lane_id = tid & 31u;   // 0..31
    const uint32_t batch   = blockIdx.x;  // 0..5 (4 CRT points/batch)
    const uint32_t wg_t    = blockIdx.y;  // 0..n_wg_t-1
    const uint32_t n_wg_t  = gridDim.y;

    // 15.75 KiB SMEM (<= 16 KiB -> 6 WGs/SM!)
    __shared__ SkipCtaSmem smem;

    // Cooperatively load batch-specific CRT tables into SMEM once per CTA
    // 1. s_eval[2][256] (512 u32s = 4 loads/thread)
    #pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t idx = i * 128u + tid;
        smem.eval[idx >> 8][idx & 255u] = crt_tbl->eval_tbl[batch][idx >> 8][idx & 255u];
    }
    // 2. s_w_bs[5][8][5] (1,600 u32s = 12.5 loads/thread)
    const uint32_t* w_src = reinterpret_cast<const uint32_t*>(&crt_tbl->weights_bs[batch][0][0][0]);
    uint32_t* w_dst       = reinterpret_cast<uint32_t*>(&smem.w_bs[0][0][0]);
    for (uint32_t idx = tid; idx < 1600u; idx += 128u) {
        w_dst[idx] = w_src[idx];
    }
    // 3. s_crt_eval[4][8] (32 F128s)
    if (tid < 32u) {
        smem.crt_eval[tid >> 3][tid & 7u] = crt_tbl->crt_eval[batch][tid >> 3][tid & 7u];
    }
    __syncthreads();

    // Thread's permanent Phase B slot assignment (`half = tid >> 6`, `slot_i = tid & 63`)
    const uint32_t my_half = tid >> 6;
    const uint32_t my_slot = tid & 63u;
    const uint16_t my_mask = mixed_slot_pack_mask(my_slot);

    // Phase A2/A3 thread coordinates: 4 lanes `pi = tid & 3` cooperate per `(a_half, a_q)`
    const uint32_t a_half = tid >> 6;
    const uint32_t a_q    = (tid >> 2) & 15u;
    const uint32_t a_pi   = tid & 3u;

    F128 total_slot = {0ULL, 0ULL};
    F128 total_p64  = {0ULL, 0ULL}; // active on tid == 0 (half 0) and tid == 64 (half 1)

    for (uint32_t task = wg_t; task < n_tasks; task += n_wg_t) {
        const bool use_seg1    = task >= n_blocks_per_seg;
        const uint32_t local_g = use_seg1 ? (task - n_blocks_per_seg) : task;
        const uint32_t* blk    = (use_seg1 ? seg1_blocks : seg0_blocks) + local_g * BLOCK_U32;

        // 21-register Linear-Deferred 4x4 Karatsuba B7 accumulators (ZERO reduction inside inner loop!)
        B7 acc_p0 = b7_zero();
        B7 acc_p1 = b7_zero();
        B7 acc_pm = b7_zero();

        B7 p64_p0 = b7_zero();
        B7 p64_p1 = b7_zero();
        B7 p64_pm = b7_zero();

        for (uint32_t r = 0; r < 5u; ++r) {
            for (uint32_t zg = 0; zg < 8u; ++zg) {
                // --- Phase A: 100% coalesced load + 8x8 bit transpose + __shfl_xor_sync 4-pt packing ---
                B8 e_col[5];

                #pragma unroll
                for (uint32_t x = 0; x < 5u; ++x) {
                    // Step A1: 4 warps = 4 dz-pairs; 32 lanes = 32 packs (1 exact 64B cache line per position!)
                    #pragma unroll
                    for (uint32_t dz_sub = 0; dz_sub < 2u; ++dz_sub) {
                        const uint32_t dz = warp_id * 2u + dz_sub;
                        const uint32_t j  = 64u * (x + 5u * r) + (zg * 8u + dz);
                        const uint32_t word = blk[j * 16u + (lane_id >> 1)];
                        const uint16_t u16  = uint16_t((word >> ((lane_id & 1u) * 16u)) & 0xFFFFu);
                        const uint32_t res  = smem.eval[0][u16 & 0xFFu] ^ smem.eval[1][u16 >> 8];
                        smem.scratch.raw[lane_id >> 4][lane_id & 15u][dz] = res;
                    }
                    __syncthreads();

                    // Step A2: Transpose 8x8 bits per CRT point `a_pi` and pack 4 CRT points via 2 `__shfl_xor_sync`s!
                    uint8_t in8[8];
                    #pragma unroll
                    for (uint32_t dz = 0; dz < 8u; ++dz) {
                        in8[dz] = uint8_t((smem.scratch.raw[a_half][a_q][dz] >> (a_pi * 8u)) & 0xFFu);
                    }
                    uint8_t tr8[8];
                    transpose_8x8_bits(in8, tr8);

                    #pragma unroll
                    for (uint32_t b = 0; b < 8u; ++b) {
                        uint32_t v = uint32_t(tr8[b]) << (a_pi * 8u);
                        v |= __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                        v |= __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                        e_col[x].w[b] = v;
                    }
                    __syncthreads();
                }

                // Step A3: Lockstep uniform cofactor multiply across `a_pi in 0..3` + `__shfl_xor_sync(1)` combine!
                const B8 w_sel = smem.w_bs[r][zg][a_pi];
                const B8 e_sel = (a_pi == 0u) ? e_col[1]
                               : (a_pi == 1u) ? e_col[3]
                               : (a_pi == 2u) ? e_col[3]
                                              : e_col[0];
                const B8 prod = gf256_mul_bs(w_sel, e_sel);

                B8 c_comb;
                #pragma unroll
                for (uint32_t b = 0; b < 8u; ++b) {
                    c_comb.w[b] = prod.w[b] ^ __shfl_xor_sync(0xFFFFFFFFu, prod.w[b], 1);
                }

                // Store 6 linear factors to `smem.fac[half][f][b][q]` + 0-SMEM warp reduction (masks 4, 8, 16) for `p64`!
                B8 c2 = b8_zero();
                if (a_pi == 0u) {
                    c2 = gf256_mul_bs(smem.w_bs[r][zg][4], e_col[1]);
                    #pragma unroll
                    for (uint32_t b = 0; b < 8u; ++b) {
                        smem.fac[a_half][0][b][a_q] = e_col[2].w[b];
                        smem.fac[a_half][1][b][a_q] = c_comb.w[b];
                        smem.fac[a_half][4][b][a_q] = e_col[0].w[b];
                        smem.fac[a_half][5][b][a_q] = c2.w[b];
                    }
                } else if (a_pi == 2u) {
                    #pragma unroll
                    for (uint32_t b = 0; b < 8u; ++b) {
                        smem.fac[a_half][2][b][a_q] = e_col[4].w[b];
                        smem.fac[a_half][3][b][a_q] = c_comb.w[b];
                    }
                }

                // 0-SMEM warp shuffle reduction across the 8 packs owned by this warp (lane masks 4, 8, 16)!
                #pragma unroll
                for (uint32_t b = 0; b < 8u; ++b) {
                    uint32_t r0 = e_col[2].w[b];
                    uint32_t r1 = c_comb.w[b];
                    uint32_t r2 = e_col[4].w[b];
                    uint32_t r4 = e_col[0].w[b];
                    uint32_t r5 = c2.w[b];
                    #pragma unroll
                    for (int m = 4; m <= 16; m <<= 1) {
                        r0 ^= __shfl_xor_sync(0xFFFFFFFFu, r0, m);
                        r1 ^= __shfl_xor_sync(0xFFFFFFFFu, r1, m);
                        r2 ^= __shfl_xor_sync(0xFFFFFFFFu, r2, m);
                        r4 ^= __shfl_xor_sync(0xFFFFFFFFu, r4, m);
                        r5 ^= __shfl_xor_sync(0xFFFFFFFFu, r5, m);
                    }
                    if (lane_id == 0u) {
                        smem.scratch.p64_warp[warp_id][0][b] = r0;
                        smem.scratch.p64_warp[warp_id][1][b] = r1;
                        smem.scratch.p64_warp[warp_id][4][b] = r4;
                        smem.scratch.p64_warp[warp_id][5][b] = r5;
                    } else if (lane_id == 2u) {
                        smem.scratch.p64_warp[warp_id][2][b] = r2;
                        smem.scratch.p64_warp[warp_id][3][b] = r1; // lane 2 holds c1 in c_comb!
                    }
                }
                __syncthreads();

                // --- Phase B: 128 threads accumulate 64 slots x 2 halves via Linear-Deferred 4x4 Karatsuba ---
                B8 fval[6];
                #pragma unroll
                for (uint32_t f = 0; f < 6u; ++f) fval[f] = b8_zero();

                uint32_t m_bits = uint32_t(my_mask);
                while (m_bits != 0u) {
                    const uint32_t q = uint32_t(__ffs(int(m_bits)) - 1);
                    m_bits &= (m_bits - 1u);
                    #pragma unroll
                    for (uint32_t f = 0; f < 6u; ++f) {
                        #pragma unroll
                        for (uint32_t b = 0; b < 8u; ++b) {
                            fval[f].w[b] ^= smem.fac[my_half][f][b][q];
                        }
                    }
                }
                karatsuba_b7_mac(acc_p0, acc_p1, acc_pm, fval[0], fval[1]);
                karatsuba_b7_mac(acc_p0, acc_p1, acc_pm, fval[2], fval[3]);
                karatsuba_b7_mac(acc_p0, acc_p1, acc_pm, fval[4], fval[5]);

                // Fused `p64` (slot 64) on tid == 0 (half 0) and tid == 64 (half 1) from warp-reduced scratch!
                if (my_slot == 0u) {
                    const uint32_t w0 = my_half * 2u;
                    const uint32_t w1 = w0 + 1u;
                    B8 pf[6];
                    #pragma unroll
                    for (uint32_t f = 0; f < 6u; ++f) {
                        #pragma unroll
                        for (uint32_t b = 0; b < 8u; ++b) {
                            pf[f].w[b] = smem.scratch.p64_warp[w0][f][b] ^ smem.scratch.p64_warp[w1][f][b];
                        }
                    }
                    karatsuba_b7_mac(p64_p0, p64_p1, p64_pm, pf[0], pf[1]);
                    karatsuba_b7_mac(p64_p0, p64_p1, p64_pm, pf[2], pf[3]);
                    karatsuba_b7_mac(p64_p0, p64_p1, p64_pm, pf[4], pf[5]);
                }
                __syncthreads();
            }
        }

        // ONCE per task: Recombine B7 -> B8 + GF(2^8) reduce + 8-z parity + CRT->F128 + eq_group mul!
        const F128 eq = eq_group[2u * task + my_half];
        {
            const B8 red = karatsuba_b7_finish_reduce(acc_p0, acc_p1, acc_pm);
            const uint32_t bytes4 = b8_reduce_8z_to_4bytes(red);
            total_slot ^= f128_mul(eval_4crt_to_f128(bytes4, smem.crt_eval), eq);
        }
        if (my_slot == 0u) {
            const B8 red = karatsuba_b7_finish_reduce(p64_p0, p64_p1, p64_pm);
            const uint32_t bytes4 = b8_reduce_8z_to_4bytes(red);
            total_p64 ^= f128_mul(eval_4crt_to_f128(bytes4, smem.crt_eval), eq);
        }
    }

    // Epilogue: combine half 0 and half 1 into 65 F128s per CTA!
    if (my_half == 1u) {
        smem.scratch.half1_totals[my_slot] = total_slot;
    }
    __syncthreads();

    const size_t out_base = (size_t(batch) * n_wg_t + wg_t) * MIXED;
    if (my_half == 0u) {
        partials[out_base + my_slot] = total_slot ^ smem.scratch.half1_totals[my_slot];
    }
    __syncthreads();

    if (tid == 64u) {
        smem.scratch.half1_totals[0] = total_p64;
    }
    __syncthreads();
    if (tid == 0u) {
        partials[out_base + 64u] = total_p64 ^ smem.scratch.half1_totals[0];
    }
}

/// Reduce `partials[6 * n_wg_t * 65]` across all 6 CRT batches and `n_wg_t` CTAs into `out_mixed[65]`.
/// Grid: `(65, 1, 1)`, Block: `128` threads, uses 0-SMEM `__shfl_xor_sync` warp reduction!
__global__ void reduce_skip_partials_kernel(
    const leanvm::F128* __restrict__ partials,
    leanvm::F128* __restrict__ out_mixed,
    uint32_t n_partials_total // 6 * n_wg_t
) {
    const uint32_t slot_i  = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;

    uint64_t c0 = 0ULL, c1 = 0ULL;
    for (uint32_t idx = tid; idx < n_partials_total; idx += blockDim.x) {
        const leanvm::F128 v = partials[size_t(idx) * leanvm::skip::MIXED + slot_i];
        c0 ^= v.c0;
        c1 ^= v.c1;
    }

    // 0-SMEM intra-warp XOR reduction via `__shfl_xor_sync(0xFFFFFFFFu, ...)`!
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        c0 ^= __shfl_xor_sync(0xFFFFFFFFu, c0, offset);
        c1 ^= __shfl_xor_sync(0xFFFFFFFFu, c1, offset);
    }

    __shared__ uint64_t s_c0[4];
    __shared__ uint64_t s_c1[4];
    if (lane_id == 0u) {
        s_c0[warp_id] = c0;
        s_c1[warp_id] = c1;
    }
    __syncthreads();

    if (tid == 0u) {
        out_mixed[slot_i] = {
            s_c0[0] ^ s_c0[1] ^ s_c0[2] ^ s_c0[3],
            s_c1[0] ^ s_c1[1] ^ s_c1[2] ^ s_c1[3]
        };
    }
}

#ifdef BENCH_SKIP_SUMS
int main() {
    // KECCAK_N_LOG=20, depth=12 -> 2 segments x 2,048 blocks = 4,096 tasks!
    const uint32_t n_bps   = 2048u;
    const uint32_t n_tasks = 2u * n_bps;
    const uint32_t n_wg_t  = 256u; // 6 * 256 = 1,536 CTAs (6 WGs/SM on 128-SM RTX 4090 = 2 waves!)

    leanvm::F128 s = {0x123456789ABCDEF1ULL, 0x0FEDCBA987654321ULL};
    leanvm::PowerField pf = leanvm::PowerField::build(s);
    std::vector<leanvm::Element> h_w(leanvm::BITS);
    for (uint32_t j = 0; j < leanvm::BITS; ++j) {
        h_w[j] = pf.to_poly({0x9E3779B97F4A7C15ULL * (j + 1), 0xBF58476D1CE4E5B9ULL * (j + 3)});
    }
    auto h_crt = std::make_unique<leanvm::skip::SkipCrtTables>(
        leanvm::skip::build_skip_crt_tables(h_w.data(), s));
    std::vector<leanvm::F128> h_eq(2u * n_tasks, {0xA5A55A5A12345678ULL, 0x5A5AA5A587654321ULL});

    uint32_t *d_seg0 = nullptr, *d_seg1 = nullptr;
    leanvm::skip::SkipCrtTables* d_crt = nullptr;
    leanvm::F128 *d_eq = nullptr, *d_part = nullptr, *d_out = nullptr;
    const size_t seg_bytes = size_t(n_bps) * leanvm::BLOCK_U32 * sizeof(uint32_t);

    cudaMalloc(&d_seg0, seg_bytes);
    cudaMalloc(&d_seg1, seg_bytes);
    cudaMemset(d_seg0, 0x5A, seg_bytes);
    cudaMemset(d_seg1, 0xA5, seg_bytes);
    cudaMalloc(&d_crt, sizeof(leanvm::skip::SkipCrtTables));
    cudaMalloc(&d_eq, h_eq.size() * sizeof(leanvm::F128));
    cudaMalloc(&d_part, size_t(6u) * n_wg_t * leanvm::skip::MIXED * sizeof(leanvm::F128));
    cudaMalloc(&d_out, leanvm::skip::MIXED * sizeof(leanvm::F128));
    cudaMemcpy(d_crt, h_crt.get(), sizeof(leanvm::skip::SkipCrtTables), cudaMemcpyHostToDevice);
    cudaMemcpy(d_eq, h_eq.data(), h_eq.size() * sizeof(leanvm::F128), cudaMemcpyHostToDevice);

    dim3 grid(leanvm::skip::CRT_BATCHES, n_wg_t, 1);
    skip_sums_4pt_bs_cuda_kernel<<<grid, 128>>>(d_seg0, d_seg1, d_crt, d_eq, d_part, n_tasks, n_bps);
    reduce_skip_partials_kernel<<<leanvm::skip::MIXED, 128>>>(d_part, d_out, 6u * n_wg_t);
    cudaDeviceSynchronize();

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    const int iters = 10;
    cudaEventRecord(t0);
    for (int i = 0; i < iters; ++i) {
        skip_sums_4pt_bs_cuda_kernel<<<grid, 128>>>(d_seg0, d_seg1, d_crt, d_eq, d_part, n_tasks, n_bps);
        reduce_skip_partials_kernel<<<leanvm::skip::MIXED, 128>>>(d_part, d_out, 6u * n_wg_t);
    }
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    ms /= iters;

    printf("[CUDA 4-Pt BS CRT Layer::skip_sums] KECCAK_N_LOG=20 (%u tasks, 15.75 KiB SMEM): %.3f ms (12 layers = %.1f ms)\n",
           n_tasks, ms, ms * 12.0f);

    cudaFree(d_seg0); cudaFree(d_seg1); cudaFree(d_crt); cudaFree(d_eq); cudaFree(d_part); cudaFree(d_out);
    return 0;
}
#endif
#endif // __CUDACC__
