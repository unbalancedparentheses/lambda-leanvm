// SPDX-License-Identifier: Apache-2.0 OR MIT
// Portable PTX 1-Bit Tensor Core (`BMMA`) Primitive + Bit-Exact Host Warp-32 Emulator
//
// Exact NVIDIA PTX ISA 8.x Specification (Section 9.7.14.5.12):
//   mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc
//     {d0, d1, d2, d3}, {a0, a1, a2, a3}, {b0, b1}, {c0, c1, c2, c3};
//
// Performs 16 x 8 x 256 = 32,768 binary MACs in ONE single warp-level Tensor Core instruction!
// Taking `(d[r] & 1)` yields EXACT GF(2) matrix multiplication:
//   D_gf2[m, n] = (C[m, n] + sum_{k=0}^{255} (A[m, k] & B[k, n])) mod 2.
//
// Supported NVIDIA architectures:
//   - Ampere  (sm_80, sm_86): RTX 3090 / A100
//   - Ada     (sm_89):        RTX 4090 / L40S
//   - Hopper  (sm_90):        H100 / H200
//   - Blackwell (sm_120):     RTX 5090 / B200

#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define BMMA_HD __host__ __device__ __forceinline__
#define BMMA_D  __device__ __forceinline__
#else
#define BMMA_HD inline
#define BMMA_D  inline
#endif

namespace bmma {

// ============================================================================
// Exact PTX ISA 8.x Warp-32 Fragment Coordinates for m16n8k256 (.b1, row.col)
// ============================================================================
//
// For lane_id in 0..31:
//   groupID           = lane_id >> 2;  // 0..7
//   threadID_in_group = lane_id & 3;   // 0..3
//
// Matrix A (16 x 256, row-major, .b1) -> 4 x uint32_t registers per lane:
//   a[0]: row = groupID,     k = threadID_in_group * 32 + bit (bit in 0..31, k in   0..127)
//   a[1]: row = groupID + 8, k = threadID_in_group * 32 + bit (bit in 0..31, k in   0..127)
//   a[2]: row = groupID,     k = threadID_in_group * 32 + 128 + bit         (k in 128..255)
//   a[3]: row = groupID + 8, k = threadID_in_group * 32 + 128 + bit         (k in 128..255)
//
// Matrix B (256 x 8, col-major, .b1) -> 2 x uint32_t registers per lane:
//   b[0]: col = groupID,     k = threadID_in_group * 32 + bit               (k in   0..127)
//   b[1]: col = groupID,     k = threadID_in_group * 32 + 128 + bit         (k in 128..255)
//
// Matrices C / D (16 x 8, .s32) -> 4 x int32_t registers per lane:
//   d[0]: row = groupID,     col = threadID_in_group * 2 + 0
//   d[1]: row = groupID,     col = threadID_in_group * 2 + 1
//   d[2]: row = groupID + 8, col = threadID_in_group * 2 + 0
//   d[3]: row = groupID + 8, col = threadID_in_group * 2 + 1

struct FragA {
    uint32_t r[4];
};

struct FragB {
    uint32_t r[2];
};

struct FragAcc {
    int32_t r[4];
};

BMMA_HD void acc_zero(FragAcc& c) {
    c.r[0] = 0; c.r[1] = 0; c.r[2] = 0; c.r[3] = 0;
}

/// Load a 16x256 `.row` fragment of A from row-major bit-packed storage (`stride_u32` uint32s/row, >= 8).
/// `a_row_base` points to row 0 of the 16-row tile at the current 256-bit K-offset.
BMMA_HD FragA load_frag_a_rowmajor(const uint32_t* a_row_base, uint32_t stride_u32, uint32_t lane_id) {
    const uint32_t gid = lane_id >> 2;
    const uint32_t tid = lane_id & 3u;
    FragA a;
    a.r[0] = a_row_base[(gid + 0u) * stride_u32 + (tid + 0u)];
    a.r[1] = a_row_base[(gid + 8u) * stride_u32 + (tid + 0u)];
    a.r[2] = a_row_base[(gid + 0u) * stride_u32 + (tid + 4u)];
    a.r[3] = a_row_base[(gid + 8u) * stride_u32 + (tid + 4u)];
    return a;
}

/// Load a 256x8 `.col` fragment of B from column-major bit-packed storage (`stride_u32` uint32s/col, >= 8).
/// `b_col_base` points to column 0 of the 8-col tile at the current 256-bit K-offset.
BMMA_HD FragB load_frag_b_colmajor(const uint32_t* b_col_base, uint32_t stride_u32, uint32_t lane_id) {
    const uint32_t gid = lane_id >> 2;
    const uint32_t tid = lane_id & 3u;
    FragB b;
    b.r[0] = b_col_base[gid * stride_u32 + (tid + 0u)];
    b.r[1] = b_col_base[gid * stride_u32 + (tid + 4u)];
    return b;
}

/// Exact row/col mapping for accumulator element `idx in 0..3` of lane `lane_id`.
BMMA_HD void acc_coords(uint32_t lane_id, uint32_t idx, uint32_t& row, uint32_t& col) {
    const uint32_t gid = lane_id >> 2;
    const uint32_t tid = lane_id & 3u;
    row = gid + ((idx >> 1) * 8u);
    col = (tid * 2u) + (idx & 1u);
}

#if defined(__CUDACC__)
/// Native NVIDIA Ampere / Ada / Hopper / Blackwell 1-bit Tensor Core instruction.
/// Requires sm_80 or newer (`__CUDA_ARCH__ >= 800`) on device; safe stub for `nvcc` host pass.
BMMA_D void m16n8k256_and_popc(FragAcc& d, const FragA& a, const FragB& b, const FragAcc& c) {
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d.r[0]), "=r"(d.r[1]), "=r"(d.r[2]), "=r"(d.r[3])
        : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]),
          "r"(b.r[0]), "r"(b.r[1]),
          "r"(c.r[0]), "r"(c.r[1]), "r"(c.r[2]), "r"(c.r[3])
    );
#else
    #error "BMMA m16n8k256.and.popc requires NVIDIA sm_80+ (Ampere/Ada/Hopper/Blackwell)"
#endif
#else
    (void)d; (void)a; (void)b; (void)c;
#endif
}
#endif

// ============================================================================
// Bit-Exact Host-Side Warp-32 Emulator of PTX mma.sync.aligned.m16n8k256
// ============================================================================
// Takes all 32 warp lanes' register fragments `a[32]`, `b[32]`, `c[32]`, reconstructs the
// logical 16x256 A and 256x8 B bit-matrices strictly from the PTX ISA 8.x equations, executes
// exact `.and.popc` accumulation, and scatters results back to `d[32]` strictly per PTX ISA 8.x!

inline int32_t popc32(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcount(x);
#else
    int32_t cnt = 0;
    while (x) { x &= (x - 1u); ++cnt; }
    return cnt;
#endif
}

inline void m16n8k256_and_popc_warp_emu(
    FragAcc d[32],
    const FragA a[32],
    const FragB b[32],
    const FragAcc c[32]
) {
    // 1. Reconstruct logical A[16][8] (16 rows x 256 bits) from the 32 lanes' a[0..3]
    uint32_t matA[16][8] = {};
    for (uint32_t lane = 0; lane < 32; ++lane) {
        const uint32_t gid = lane >> 2;
        const uint32_t tid = lane & 3u;
        matA[gid + 0u][tid + 0u] = a[lane].r[0];
        matA[gid + 8u][tid + 0u] = a[lane].r[1];
        matA[gid + 0u][tid + 4u] = a[lane].r[2];
        matA[gid + 8u][tid + 4u] = a[lane].r[3];
    }

    // 2. Reconstruct logical B[8][8] (8 cols x 256 bits) from the 32 lanes' b[0..1]
    uint32_t matB[8][8] = {};
    for (uint32_t lane = 0; lane < 32; ++lane) {
        const uint32_t gid = lane >> 2;
        const uint32_t tid = lane & 3u;
        matB[gid][tid + 0u] = b[lane].r[0];
        matB[gid][tid + 4u] = b[lane].r[1];
    }

    // 3. Compute exact 16x8 integer dot products via AND + POPC and scatter to d[lane].r[0..3]
    for (uint32_t lane = 0; lane < 32; ++lane) {
        for (uint32_t idx = 0; idx < 4; ++idx) {
            uint32_t row = 0, col = 0;
            acc_coords(lane, idx, row, col);
            int32_t sum = c[lane].r[idx];
            for (uint32_t w = 0; w < 8; ++w) {
                sum += popc32(matA[row][w] & matB[col][w]);
            }
            d[lane].r[idx] = sum;
        }
    }
}

} // namespace bmma
