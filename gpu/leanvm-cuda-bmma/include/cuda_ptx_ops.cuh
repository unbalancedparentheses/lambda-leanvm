// SPDX-License-Identifier: Apache-2.0 OR MIT
// Portable NVIDIA PTX ISA 8.x Primitives (`lop3.b32`, `__funnelshift_l`, `__shfl_xor_sync`, `__ballot_sync`)
// with Bit-Exact Host C++20 Emulators for Dual-Target CUDA + CPU Verification.
//
// Supported NVIDIA architectures: sm_80, sm_86, sm_89 (RTX 4090), sm_90 (H100), sm_120 (RTX 5090).

#pragma once

#include <cstdint>

#include "bmma_gf2.cuh"

namespace ptx {

// ============================================================================
// 1. PTX `lop3.b32` — 1-Cycle Arbitrary 3-Input Boolean LUT (ImmLut)
// ============================================================================
// Standard NVIDIA truth-table encodings (ta = 0xF0, tb = 0xCC, tc = 0xAA):
//   - LOP3_XOR3  = 0x96 : a ^ b ^ c              (Keccak theta parity, GF(2) Karatsuba sums)
//   - LOP3_CHI   = 0xD2 : a ^ (~b & c)           (Keccak chi non-linear layer in 1 cycle!)
//   - LOP3_GFMAC = 0x78 : a ^ (b & c)            (1-cycle GF(2) bit-sliced MAC: acc ^= x & y!)

static constexpr uint32_t LOP3_XOR3  = 0x96u;
static constexpr uint32_t LOP3_CHI   = 0xD2u;
static constexpr uint32_t LOP3_GFMAC = 0x78u;

/// Host-exact evaluation of any 8-bit `lop3.b32` truth table `IMM` across all 32 bits in parallel.
template <uint32_t IMM>
BMMA_HD uint32_t lop3_emu(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t out = 0u;
    if constexpr ((IMM >> 0) & 1u) out |= (~a & ~b & ~c);
    if constexpr ((IMM >> 1) & 1u) out |= (~a & ~b &  c);
    if constexpr ((IMM >> 2) & 1u) out |= (~a &  b & ~c);
    if constexpr ((IMM >> 3) & 1u) out |= (~a &  b &  c);
    if constexpr ((IMM >> 4) & 1u) out |= ( a & ~b & ~c);
    if constexpr ((IMM >> 5) & 1u) out |= ( a & ~b &  c);
    if constexpr ((IMM >> 6) & 1u) out |= ( a &  b & ~c);
    if constexpr ((IMM >> 7) & 1u) out |= ( a &  b &  c);
    return out;
}

template <uint32_t IMM>
BMMA_HD uint32_t lop3(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, %4;"
        : "=r"(d)
        : "r"(a), "r"(b), "r"(c), "n"(IMM));
    return d;
#else
    // Specialized fast paths on host, verified against generic `lop3_emu<IMM>` in tests!
    if constexpr (IMM == LOP3_XOR3) {
        return a ^ b ^ c;
    } else if constexpr (IMM == LOP3_CHI) {
        return a ^ (~b & c);
    } else if constexpr (IMM == LOP3_GFMAC) {
        return a ^ (b & c);
    } else {
        return lop3_emu<IMM>(a, b, c);
    }
#endif
}

/// 64-bit `lop3` lowered to exactly TWO 1-cycle `lop3.b32` PTX instructions!
template <uint32_t IMM>
BMMA_HD uint64_t lop3_u64(uint64_t a, uint64_t b, uint64_t c) {
    const uint32_t lo = lop3<IMM>(uint32_t(a), uint32_t(b), uint32_t(c));
    const uint32_t hi = lop3<IMM>(uint32_t(a >> 32), uint32_t(b >> 32), uint32_t(c >> 32));
    return uint64_t(lo) | (uint64_t(hi) << 32);
}

// ============================================================================
// 2. PTX `__funnelshift_l` (`shf.l.wrap.b32`) — 2-Instruction 64-Bit Rotation
// ============================================================================

/// Exact CUDA `__funnelshift_l(lo, hi, shift)`:
/// Concatenates `(hi : lo)` as a 64-bit integer, shifts left by `(shift & 31)`, and returns upper 32 bits.
BMMA_HD uint32_t funnelshift_l(uint32_t lo, uint32_t hi, uint32_t shift) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_l(lo, hi, shift);
#else
    const uint32_t s = shift & 31u;
    if (s == 0u) return hi;
    return (hi << s) | (lo >> (32u - s));
#endif
}

/// Exact 64-bit left rotation by compile-time or runtime `r in 0..63` using 2 `shf.l.wrap.b32` (`__funnelshift_l`) ops!
BMMA_HD uint64_t rotl64(uint64_t x, uint32_t r) {
    const uint32_t rot = r & 63u;
    if (rot == 0u) return x;
    const uint32_t lo = uint32_t(x);
    const uint32_t hi = uint32_t(x >> 32);
    uint32_t out_lo, out_hi;
    if (rot < 32u) {
        out_hi = funnelshift_l(lo, hi, rot);
        out_lo = funnelshift_l(hi, lo, rot);
    } else {
        const uint32_t s = rot - 32u;
        out_hi = funnelshift_l(hi, lo, s);
        out_lo = funnelshift_l(lo, hi, s);
    }
    return uint64_t(out_lo) | (uint64_t(out_hi) << 32);
}

// ============================================================================
// 3. Warp-32 Emulation Helpers for `__shfl_xor_sync` and `__ballot_sync`
// ============================================================================

/// Host warp-32 exact model of `__shfl_xor_sync(0xFFFFFFFFu, vals[lane], lane_mask)`.
inline void warp32_shfl_xor_emu(uint32_t out[32], const uint32_t in[32], uint32_t lane_mask) {
    for (uint32_t lane = 0; lane < 32u; ++lane) {
        out[lane] = in[lane ^ lane_mask];
    }
}

/// Host warp-32 exact model of `__ballot_sync(0xFFFFFFFFu, pred[lane])`.
inline uint32_t warp32_ballot_emu(const uint32_t pred[32]) {
    uint32_t mask = 0u;
    for (uint32_t lane = 0; lane < 32u; ++lane) {
        if (pred[lane] != 0u) mask |= (1u << lane);
    }
    return mask;
}

} // namespace ptx
