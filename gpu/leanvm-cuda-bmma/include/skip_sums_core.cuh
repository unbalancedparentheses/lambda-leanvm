// SPDX-License-Identifier: Apache-2.0 OR MIT
// Shared Algorithmic Core for EF `leanVM` `Layer::skip_sums` — 4-Point Packed Bit-Sliced GF(2^8) CRT
// with Linear-Deferred 4x4 Karatsuba (`B7` accumulators) and NVIDIA PTX `lop3.b32` + `__shfl_xor_sync`.
//
// Mathematical Invariant (100% Bit-Exact with `leanVM` `keccak_gkr/src/skip_gfni.rs` & `prover.rs`):
//   - A row's sum `sum_{x=0..4} w[x] * e[x+1] * e[x+2]` has degree <= 127 + 23 + 23 = 173 < 192 = 8 * 24.
//   - Evaluating at 24 distinct GF(2^8) roots (`POWERS[0..23]`, 6 batches of 4 points) uniquely fixes the
//     degree-<192 polynomial via CRT: `P(t) = sum_{p=0..23} CRT_p(r_p)(t)`.
//   - Because `eval_s : GF(2)[t] -> GF(2^128)` is an F_2-linear ring homomorphism and `eq_poly = to_poly(eq_f128)`:
//       `eval_s(sum_{task,half} P_{task,half}(t) * eq_poly_{task,half}(t))`
//         `= sum_{batch=0..5} sum_{task,half} eq_f128[task,half] * sum_{pi=0..3} CRT_EVAL[batch][pi](r_{task,half,4*batch+pi})`
//     Each CTA owns 1 batch of 4 CRT points and accumulates directly in `F128` across tasks with ZERO cross-batch sync!
//   - Inside each task (5 rows x 8 z-groups = 40 iterations), 4 CRT points x 8 z-slices are packed into ONE `u32`
//     per bit-plane (`B8` = 8 x u32). All 120 GF(2^8) multiplications per slot accumulate into 3 linear-deferred
//     4x4 Karatsuba `B7` polynomials (`acc_p0, acc_p1, acc_pm`, 21 regs) using 1-cycle `lop3.b32(0x78)`: `acc ^= x & y`,
//     deferring Karatsuba recombination + GF(2^8) reduction to ONCE per task!

#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "bmma_gf2.cuh"
#include "cuda_ptx_ops.cuh"
#include "leanvm_math.cuh"

namespace leanvm {
namespace skip {

static constexpr uint32_t SKIP_VARS    = 4;
static constexpr uint32_t TERNARY      = 81;  // 3^4
static constexpr uint32_t MIXED        = 65;  // 81 - 16
static constexpr uint32_t CRT_POINTS   = 24;
static constexpr uint32_t CRT_BATCHES  = 6;   // 24 / 4
static constexpr uint32_t CRT_PTS_PER_BATCH = 4;
static constexpr uint32_t CRT_POLY_BITS = 192; // 24 * 8

// ============================================================================
// Exact GF(2^8) Arithmetic mod (x^8 + x^4 + x^3 + x + 1, 0x1B)
// ============================================================================

BMMA_HD uint8_t gf256_mul_scalar(uint8_t a, uint8_t b) {
    uint8_t prod = 0;
    for (int i = 0; i < 8; ++i) {
        if ((b >> i) & 1u) prod ^= a;
        const uint8_t hi = (a >> 7) & 1u;
        a = uint8_t((a << 1) ^ (hi ? 0x1bu : 0x00u));
    }
    return prod;
}

// ============================================================================
// Exact `leanVM` `extend_group` / `mixed_points` Subcube Pack Masks (65 slots)
// ============================================================================
// Matches `repos/leanVM/crates/experimental_prover/keccak_gkr/src/kernels.rs`:
//   HIGH[0..8] = {(0,0),(1,0),(0,1),(1,1), (2,0),(2,1),(0,2),(1,2),(2,2)}
//   LOW_MIXED[0..3] = {(2,0),(2,1),(0,2),(1,2)}
//   i in 0..19:  low=(i%4 & 1, i%4 >> 1), high=HIGH[4 + i/4]
//   i in 20..55: low=LOW_MIXED[(i-20)%4], high=HIGH[(i-20)/4]
//   i in 56..64: low=(2,2),               high=HIGH[i-56]

/// Ternary index `c0 + 3*c1 + 9*c2 + 27*c3` of mixed slot `i in 0..64`.
BMMA_HD uint32_t mixed_point_ternary(uint32_t i) {
    constexpr uint8_t HIGH_C2[9] = {0, 1, 0, 1, 2, 2, 0, 1, 2};
    constexpr uint8_t HIGH_C3[9] = {0, 0, 1, 1, 0, 1, 2, 2, 2};
    constexpr uint8_t LOWM_C0[4] = {2, 2, 0, 1};
    constexpr uint8_t LOWM_C1[4] = {0, 1, 2, 2};
    uint32_t c0, c1, c2, c3;
    if (i < 20u) {
        const uint32_t l = i & 3u;
        const uint32_t h = 4u + (i >> 2);
        c0 = l & 1u;
        c1 = l >> 1;
        c2 = HIGH_C2[h];
        c3 = HIGH_C3[h];
    } else if (i < 56u) {
        const uint32_t idx = i - 20u;
        const uint32_t l = idx & 3u;
        const uint32_t h = idx >> 2;
        c0 = LOWM_C0[l];
        c1 = LOWM_C1[l];
        c2 = HIGH_C2[h];
        c3 = HIGH_C3[h];
    } else {
        const uint32_t h = i - 56u;
        c0 = 2u;
        c1 = 2u;
        c2 = HIGH_C2[h];
        c3 = HIGH_C3[h];
    }
    return c0 + 3u * c1 + 9u * c2 + 27u * c3;
}

/// 16-bit mask of packs `q in 0..15` whose XOR equals mixed slot `i in 0..64`.
BMMA_HD uint16_t mixed_slot_pack_mask(uint32_t i) {
    const uint32_t p = mixed_point_ternary(i);
    const uint32_t d0 = p % 3u;
    const uint32_t d1 = (p / 3u) % 3u;
    const uint32_t d2 = (p / 9u) % 3u;
    const uint32_t d3 = (p / 27u) % 3u;
    uint16_t mask = 0u;
    for (uint32_t q = 0; q < 16u; ++q) {
        const bool ok0 = (d0 == 2u) || (d0 == ((q >> 0) & 1u));
        const bool ok1 = (d1 == 2u) || (d1 == ((q >> 1) & 1u));
        const bool ok2 = (d2 == 2u) || (d2 == ((q >> 2) & 1u));
        const bool ok3 = (d3 == 2u) || (d3 == ((q >> 3) & 1u));
        if (ok0 && ok1 && ok2 && ok3) {
            mask |= uint16_t(1u << q);
        }
    }
    return mask;
}

/// Ternary index of binary assignment `q in 0..15`.
BMMA_HD uint32_t binary_ternary(uint32_t q) {
    return ((q >> 0) & 1u) * 1u + ((q >> 1) & 1u) * 3u +
           ((q >> 2) & 1u) * 9u + ((q >> 3) & 1u) * 27u;
}

// ============================================================================
// Bit-Sliced GF(2^8) Types (`B8`, `B7`) + PTX `lop3.b32` Linear-Deferred Karatsuba
// ============================================================================

struct B8 {
    uint32_t w[8]; // w[b]: bit b across 32 lanes (4 CRT pts x 8 z-slices)
};

struct B7 {
    uint32_t w[7]; // degree-<=6 carryless partial product across 32 lanes
};

BMMA_HD B8 b8_zero() {
    B8 r{};
    for (int i = 0; i < 8; ++i) r.w[i] = 0u;
    return r;
}

BMMA_HD B7 b7_zero() {
    B7 r{};
    for (int i = 0; i < 7; ++i) r.w[i] = 0u;
    return r;
}

BMMA_HD B8 b8_xor(const B8& a, const B8& b) {
    B8 r;
    for (int i = 0; i < 8; ++i) r.w[i] = a.w[i] ^ b.w[i];
    return r;
}

BMMA_HD B8 b8_xor3(const B8& a, const B8& b, const B8& c) {
    B8 r;
    for (int i = 0; i < 8; ++i) r.w[i] = ptx::lop3<ptx::LOP3_XOR3>(a.w[i], b.w[i], c.w[i]);
    return r;
}

/// Accumulate 4-bit x 4-bit bit-sliced carryless product `a[0..3] * b[0..3]` into `acc[0..6]`
/// using 16 single-cycle PTX `lop3.b32` (`0x78`: `acc ^= x & y`) instructions!
BMMA_HD void clmul4_bs_mac(B7& acc, const uint32_t a[4], const uint32_t b[4]) {
    acc.w[0] = ptx::lop3<ptx::LOP3_GFMAC>(acc.w[0], a[0], b[0]);

    acc.w[1] = ptx::lop3<ptx::LOP3_GFMAC>(acc.w[1], a[0], b[1]);
    acc.w[1] = ptx::lop3<ptx::LOP3_GFMAC>(acc.w[1], a[1], b[0]);

    acc.w[2] = ptx::lop3<ptx::LOP3_GFMAC>(acc.w[2], a[0], b[2]);
    acc.w[2] = ptx::lop3<ptx::LOP3_GFMAC>(acc.w[2], a[1], b[1]);
    acc.w[2] = ptx::lop3<ptx::LOP3_GFMAC>(acc.w[2], a[2], b[0]);

    acc.w[3] = ptx::lop3<ptx::LOP3_GFMAC>(acc.w[3], a[0], b[3]);
    acc.w[3] = ptx::lop3<ptx::LOP3_GFMAC>(acc.w[3], a[1], b[2]);
    acc.w[3] = ptx::lop3<ptx::LOP3_GFMAC>(acc.w[3], a[2], b[1]);
    acc.w[3] = ptx::lop3<ptx::LOP3_GFMAC>(acc.w[3], a[3], b[0]);

    acc.w[4] = ptx::lop3<ptx::LOP3_GFMAC>(acc.w[4], a[1], b[3]);
    acc.w[4] = ptx::lop3<ptx::LOP3_GFMAC>(acc.w[4], a[2], b[2]);
    acc.w[4] = ptx::lop3<ptx::LOP3_GFMAC>(acc.w[4], a[3], b[1]);

    acc.w[5] = ptx::lop3<ptx::LOP3_GFMAC>(acc.w[5], a[2], b[3]);
    acc.w[5] = ptx::lop3<ptx::LOP3_GFMAC>(acc.w[5], a[3], b[2]);

    acc.w[6] = ptx::lop3<ptx::LOP3_GFMAC>(acc.w[6], a[3], b[3]);
}

/// Linear-Deferred 4x4 Karatsuba MAC over GF(2)[x] across 32 packed GF(2^8) lanes:
///   acc_p0 += A_lo * B_lo
///   acc_p1 += A_hi * B_hi
///   acc_pm += (A_lo ^ A_hi) * (B_lo ^ B_hi)
/// Exact PTX instruction count: 48 `lop3.b32(0x78)` + 8 `xor.b32` = **56 instructions** per 32-lane GF(2^8) MAC!
/// Recombination + GF(2^8) reduction is deferred until ONCE at the end of all 120 MACs/task!
BMMA_HD void karatsuba_b7_mac(B7& acc_p0, B7& acc_p1, B7& acc_pm, const B8& a, const B8& b) {
    const uint32_t a0[4] = {a.w[0], a.w[1], a.w[2], a.w[3]};
    const uint32_t a1[4] = {a.w[4], a.w[5], a.w[6], a.w[7]};
    const uint32_t b0[4] = {b.w[0], b.w[1], b.w[2], b.w[3]};
    const uint32_t b1[4] = {b.w[4], b.w[5], b.w[6], b.w[7]};
    const uint32_t am[4] = {a0[0] ^ a1[0], a0[1] ^ a1[1], a0[2] ^ a1[2], a0[3] ^ a1[3]};
    const uint32_t bm[4] = {b0[0] ^ b1[0], b0[1] ^ b1[1], b0[2] ^ b1[2], b0[3] ^ b1[3]};

    clmul4_bs_mac(acc_p0, a0, b0);
    clmul4_bs_mac(acc_p1, a1, b1);
    clmul4_bs_mac(acc_pm, am, bm);
}

/// Final Karatsuba recombination `P(x) = P0 + x^4*(Pm ^ P0 ^ P1) + x^8*P1` (degree <= 14)
/// followed by exact reduction modulo `x^8 + x^4 + x^3 + x + 1` (0x1B) using `lop3.b32(0x96)`!
BMMA_HD B8 karatsuba_b7_finish_reduce(const B7& p0, const B7& p1, const B7& pm) {
    // 1. Mid term M = Pm ^ P0 ^ P1 (7 lop3.b32 0x96)
    uint32_t m[7];
    for (int i = 0; i < 7; ++i) {
        m[i] = ptx::lop3<ptx::LOP3_XOR3>(pm.w[i], p0.w[i], p1.w[i]);
    }
    // 2. Recombine into degree-<=14 polynomial c[0..14]
    uint32_t c[15];
    c[0]  = p0.w[0];
    c[1]  = p0.w[1];
    c[2]  = p0.w[2];
    c[3]  = p0.w[3];
    c[4]  = p0.w[4] ^ m[0];
    c[5]  = p0.w[5] ^ m[1];
    c[6]  = p0.w[6] ^ m[2];
    c[7]  = m[3];
    c[8]  = p1.w[0] ^ m[4];
    c[9]  = p1.w[1] ^ m[5];
    c[10] = p1.w[2] ^ m[6];
    c[11] = p1.w[3];
    c[12] = p1.w[4];
    c[13] = p1.w[5];
    c[14] = p1.w[6];

    // 3. Exact reduction mod (x^8 + x^4 + x^3 + x + 1): fold c[14..8] top-down!
    for (int k = 14; k >= 8; --k) {
        const uint32_t hi = c[k];
        c[k - 4] ^= hi;
        c[k - 5] ^= hi;
        c[k - 7] ^= hi;
        c[k - 8] ^= hi;
    }
    B8 out;
    for (int i = 0; i < 8; ++i) out.w[i] = c[i];
    return out;
}

/// Single immediate GF(2^8) bit-sliced multiply (used in Phase A for weight * embedding cofactors).
BMMA_HD B8 gf256_mul_bs(const B8& a, const B8& b) {
    B7 p0 = b7_zero(), p1 = b7_zero(), pm = b7_zero();
    karatsuba_b7_mac(p0, p1, pm, a, b);
    return karatsuba_b7_finish_reduce(p0, p1, pm);
}

/// Exact 8x8 bit matrix transpose in registers:
/// Input: `in[dz]` (`dz in 0..7`) holds 8 bits `b in 0..7` (1 GF(2^8) byte for slice `dz`).
/// Output: `out[b]` (`b in 0..7`) holds bit `b` of slices `dz = 0..7` in bits `0..7`.
BMMA_HD void transpose_8x8_bits(const uint8_t in[8], uint8_t out[8]) {
    // Pack into 64-bit word and run 3-stage bit-swap transpose (SWAR 8x8 transpose: 18 ops, 0 branches!)
    uint64_t x = 0ULL;
    for (int dz = 0; dz < 8; ++dz) {
        x |= uint64_t(in[dz]) << (dz * 8);
    }
    uint64_t t;
    // Stage 1: 2x2 blocks
    t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AAULL;
    x = x ^ t ^ (t << 7);
    // Stage 2: 4x4 blocks
    t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCULL;
    x = x ^ t ^ (t << 14);
    // Stage 3: 8x8 blocks
    t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ULL;
    x = x ^ t ^ (t << 28);
    for (int b = 0; b < 8; ++b) {
        out[b] = uint8_t((x >> (b * 8)) & 0xFFu);
    }
}

/// Reduce 8 z-slices packed inside each byte of `B8` into 4 CRT point bytes (`uint32_t`: byte `pi` = residue at pt `pi`)!
/// Takes 6 ALU ops per bit-plane (`x ^= x>>4; x ^= x>>2; x ^= x>>1`), zero loops over z!
BMMA_HD uint32_t b8_reduce_8z_to_4bytes(const B8& v) {
    uint32_t out = 0u;
    for (uint32_t b = 0; b < 8u; ++b) {
        uint32_t x = v.w[b];
        x ^= (x >> 4);
        x ^= (x >> 2);
        x ^= (x >> 1);
        // Bit (8*pi) of `x` is the XOR parity of all 8 z-slices for point `pi`, bit `b`!
        out |= (x & 0x01010101u) << b;
    }
    return out;
}

// ============================================================================
// Host-Side CRT Precomputation Tables (Identical to `leanVM` `skip_gfni.rs`)
// ============================================================================

struct SkipCrtTables {
    /// 24 least-conjugate roots in GF(2^8) and their powers `powers[p][n] = root_p^n`.
    uint8_t powers[CRT_POINTS][CRT_POLY_BITS];

    /// Packed 4-CRT-point RMFE byte evaluation LUTs per batch:
    /// `eval_tbl[batch][h][byte]` packs 4 bytes (byte `pi` = residue of RMFE byte `h` at `pt = 4*batch + pi`).
    /// Size per batch: `2 * 256 * 4 B = 2.0 KiB`!
    uint32_t eval_tbl[CRT_BATCHES][2][256];

    /// Pre-transposed bit-sliced position weights for each batch:
    /// `weights_bs[batch][row][zg][col]` is a `B8` holding 4 CRT points x 8 z-slices!
    /// Size per batch: `5 * 8 * 5 * 8 * 4 B = 6,400 B = 6.25 KiB`!
    B8 weights_bs[CRT_BATCHES][5][8][5];

    /// Direct linear map from `(batch, point pi in 0..3, bit b in 0..7)` -> `F128 = eval_s(CRT_{4*batch+pi}(1 << b))`!
    /// Size per batch: `4 * 8 * 16 B = 512 B`!
    F128 crt_eval[CRT_BATCHES][CRT_PTS_PER_BATCH][8];

    /// Raw 192-bit CRT inverse basis polynomials `crt_poly[p][b][0..2]` (used for verification/debugging).
    uint64_t crt_poly[CRT_POINTS][8][3];
};

inline SkipCrtTables build_skip_crt_tables(const Element weights[BITS], F128 s) {
    SkipCrtTables tbl{};

    // 1. Exact 24 least-conjugate GF(2^8) roots (`skip_gfni.rs::POWERS`)
    uint32_t found = 0;
    for (uint32_t t = 1; found < CRT_POINTS && t < 256u; ++t) {
        uint8_t conj = uint8_t(t);
        bool least = true;
        for (int k = 1; k < 8; ++k) {
            conj = gf256_mul_scalar(conj, conj);
            if (conj <= uint8_t(t)) least = false;
        }
        if (least) {
            tbl.powers[found][0] = 1u;
            for (uint32_t n = 1; n < CRT_POLY_BITS; ++n) {
                tbl.powers[found][n] = gf256_mul_scalar(tbl.powers[found][n - 1], uint8_t(t));
            }
            ++found;
        }
    }

    // 2. Build `eval_tbl[batch][h][byte]` (2 KiB/batch)
    for (uint32_t batch = 0; batch < CRT_BATCHES; ++batch) {
        for (uint32_t h = 0; h < 2u; ++h) {
            // Bit images for bits 0..7 of byte h
            uint32_t bit_img[8] = {};
            for (uint32_t b = 0; b < 8u; ++b) {
                const uint32_t emb = RMFE_EMBED[8u * h + b];
                uint32_t packed = 0u;
                for (uint32_t pi = 0; pi < 4u; ++pi) {
                    const uint32_t pt = batch * 4u + pi;
                    uint8_t res = 0u;
                    for (uint32_t n = 0; n < EMBED_BITS; ++n) {
                        if ((emb >> n) & 1u) res ^= tbl.powers[pt][n];
                    }
                    packed |= uint32_t(res) << (pi * 8u);
                }
                bit_img[b] = packed;
            }
            for (uint32_t byte = 0; byte < 256u; ++byte) {
                uint32_t acc = 0u;
                for (uint32_t b = 0; b < 8u; ++b) {
                    if ((byte >> b) & 1u) acc ^= bit_img[b];
                }
                tbl.eval_tbl[batch][h][byte] = acc;
            }
        }
    }

    // 3. Build bit-sliced `weights_bs[batch][r][zg][x]` (6.25 KiB/batch)
    for (uint32_t batch = 0; batch < CRT_BATCHES; ++batch) {
        for (uint32_t r = 0; r < 5u; ++r) {
            for (uint32_t zg = 0; zg < 8u; ++zg) {
                for (uint32_t x = 0; x < 5u; ++x) {
                    B8 wb = b8_zero();
                    for (uint32_t pi = 0; pi < 4u; ++pi) {
                        const uint32_t pt = batch * 4u + pi;
                        uint8_t raw8[8];
                        for (uint32_t dz = 0; dz < 8u; ++dz) {
                            const uint32_t j = 64u * (x + 5u * r) + (zg * 8u + dz);
                            uint8_t res = 0u;
                            for (uint32_t n = 0; n < 128u; ++n) {
                                if ((weights[j].w[n >> 6] >> (n & 63u)) & 1ULL) {
                                    res ^= tbl.powers[pt][n];
                                }
                            }
                            raw8[dz] = res;
                        }
                        uint8_t trans8[8];
                        transpose_8x8_bits(raw8, trans8);
                        for (uint32_t b = 0; b < 8u; ++b) {
                            wb.w[b] |= uint32_t(trans8[b]) << (pi * 8u);
                        }
                    }
                    tbl.weights_bs[batch][r][zg][x] = wb;
                }
            }
        }
    }

    // 4. Invert the 192x192 GF(2) evaluation matrix via Gauss-Jordan to obtain CRT inverse polynomials
    uint64_t mat[CRT_POLY_BITS][6] = {};
    for (uint32_t row = 0; row < CRT_POLY_BITS; ++row) {
        const uint32_t pt = row >> 3;
        const uint32_t bit = row & 7u;
        for (uint32_t n = 0; n < CRT_POLY_BITS; ++n) {
            if ((tbl.powers[pt][n] >> bit) & 1u) {
                mat[row][n >> 6] |= (1ULL << (n & 63u));
            }
        }
        mat[row][3u + (row >> 6)] |= (1ULL << (row & 63u));
    }
    for (uint32_t c = 0; c < CRT_POLY_BITS; ++c) {
        uint32_t piv = c;
        while (piv < CRT_POLY_BITS && (((mat[piv][c >> 6] >> (c & 63u)) & 1ULL) == 0ULL)) {
            ++piv;
        }
        if (piv != c) {
            for (int k = 0; k < 6; ++k) std::swap(mat[c][k], mat[piv][k]);
        }
        for (uint32_t r = 0; r < CRT_POLY_BITS; ++r) {
            if (r != c && (((mat[r][c >> 6] >> (c & 63u)) & 1ULL) != 0ULL)) {
                for (int k = 0; k < 6; ++k) mat[r][k] ^= mat[c][k];
            }
        }
    }

    // Column `row = 8*pt + bit` of the inverse is the 192-bit polynomial for residue `(pt, 1<<bit)`
    // Precompute powers of `s` up to `s^191` in `E = GF(2^128)`
    F128 s_pow[CRT_POLY_BITS];
    s_pow[0] = {1ULL, 0ULL};
    for (uint32_t n = 1; n < CRT_POLY_BITS; ++n) {
        s_pow[n] = f128_mul(s_pow[n - 1], s);
    }

    for (uint32_t pt = 0; pt < CRT_POINTS; ++pt) {
        for (uint32_t bit = 0; bit < 8u; ++bit) {
            const uint32_t col = 8u * pt + bit;
            uint64_t poly[3] = {0, 0, 0};
            F128 eval = {0ULL, 0ULL};
            for (uint32_t n = 0; n < CRT_POLY_BITS; ++n) {
                if ((mat[n][3u + (col >> 6)] >> (col & 63u)) & 1ULL) {
                    poly[n >> 6] |= (1ULL << (n & 63u));
                    eval ^= s_pow[n];
                }
            }
            for (int k = 0; k < 3; ++k) tbl.crt_poly[pt][bit][k] = poly[k];
            tbl.crt_eval[pt >> 2][pt & 3u][bit] = eval;
        }
    }
    return tbl;
}

/// Evaluate 4 packed CRT point bytes (`uint32_t`) into `F128` via the 512-byte `s_crt_eval[4][8]` table!
BMMA_HD F128 eval_4crt_to_f128(uint32_t bytes4, const F128 s_crt_eval[4][8]) {
    F128 acc = {0ULL, 0ULL};
    for (uint32_t pi = 0; pi < 4u; ++pi) {
        const uint32_t byte_val = (bytes4 >> (pi * 8u)) & 0xFFu;
        for (uint32_t b = 0; b < 8u; ++b) {
            const uint64_t mask = 0ULL - uint64_t((byte_val >> b) & 1u);
            acc.c0 ^= s_crt_eval[pi][b].c0 & mask;
            acc.c1 ^= s_crt_eval[pi][b].c1 & mask;
        }
    }
    return acc;
}

// ============================================================================
// Exact Host-Side 128-Thread (4-Warp) CTA Emulator of `skip_sums_4pt_bs_cuda_kernel`
// ============================================================================
// Mirrors EVERY shared-memory array (`<= 15.75 KiB`), EVERY `lop3.b32` Karatsuba MAC,
// and EVERY `__shfl_xor_sync(0xFFFFFFFFu, ...)` warp shuffle of the native CUDA kernel!

inline void skip_sums_4pt_bs_cta_emu(
    const uint32_t* seg0_blocks,
    const uint32_t* seg1_blocks,
    const SkipCrtTables& tbl,
    const F128* eq_group, // [2 * n_tasks]
    uint32_t n_tasks,
    uint32_t n_blocks_per_seg,
    F128 out_mixed[MIXED]
) {
    for (uint32_t i = 0; i < MIXED; ++i) out_mixed[i] = {0ULL, 0ULL};

    uint16_t slot_masks[MIXED];
    for (uint32_t i = 0; i < MIXED; ++i) slot_masks[i] = mixed_slot_pack_mask(i);

    for (uint32_t batch = 0; batch < CRT_BATCHES; ++batch) {
        // Simulated CTA SMEM arrays (EXACT byte-for-byte match with CUDA kernel: 15.75 KiB total!)
        uint32_t s_eval[2][256];
        std::memcpy(s_eval, tbl.eval_tbl[batch], sizeof(s_eval));
        B8 s_w_bs[5][8][5];
        std::memcpy(s_w_bs, tbl.weights_bs[batch], sizeof(s_w_bs));
        F128 s_crt_eval[4][8];
        std::memcpy(s_crt_eval, tbl.crt_eval[batch], sizeof(s_crt_eval));

        // 128 threads: tid in 0..127 -> half = tid >> 6, slot_i = tid & 63
        // Plus thread 0 (half 0) and thread 64 (half 1) accumulate slot 64 (p64) via warp-shuffle reduction!
        F128 total_slot[128] = {};
        F128 total_p64[2]    = {};

        for (uint32_t task = 0; task < n_tasks; ++task) {
            const bool use_seg1 = task >= n_blocks_per_seg;
            const uint32_t local_g = use_seg1 ? (task - n_blocks_per_seg) : task;
            const uint32_t* blk = (use_seg1 ? seg1_blocks : seg0_blocks) + local_g * BLOCK_U32;

            B7 acc_p0[128], acc_p1[128], acc_pm[128];
            for (int t = 0; t < 128; ++t) {
                acc_p0[t] = b7_zero(); acc_p1[t] = b7_zero(); acc_pm[t] = b7_zero();
            }
            B7 p64_p0[2] = {b7_zero(), b7_zero()};
            B7 p64_p1[2] = {b7_zero(), b7_zero()};
            B7 p64_pm[2] = {b7_zero(), b7_zero()};

            for (uint32_t r = 0; r < 5u; ++r) {
                for (uint32_t zg = 0; zg < 8u; ++zg) {
                    // --- Phase A: 100% coalesced load + 8x8 transpose + warp-shuffle 4-pt pack ---
                    // s_fac[half][f][b][q] (6.0 KiB exact, zero bank conflicts!)
                    uint32_t s_fac[2][6][8][16] = {};
                    // Temporary per-column packed B8 for each (half, q)
                    B8 e_col[2][16][5];

                    for (uint32_t x = 0; x < 5u; ++x) {
                        // Step A1: 4 warps x 32 lanes (warp = dz_pair, lane = pack 0..31) load 1 cache line/pos!
                        uint32_t s_raw[2][16][8];
                        for (uint32_t w = 0; w < 4u; ++w) {
                            for (uint32_t dz_sub = 0; dz_sub < 2u; ++dz_sub) {
                                const uint32_t dz = w * 2u + dz_sub;
                                const uint32_t j = 64u * (x + 5u * r) + (zg * 8u + dz);
                                for (uint32_t lane = 0; lane < 32u; ++lane) {
                                    const uint32_t half = lane >> 4;
                                    const uint32_t q    = lane & 15u;
                                    const uint32_t word = blk[j * 16u + (lane >> 1)];
                                    const uint16_t u16  = uint16_t((word >> ((lane & 1u) * 16u)) & 0xFFFFu);
                                    s_raw[half][q][dz]  = s_eval[0][u16 & 0xFFu] ^ s_eval[1][u16 >> 8];
                                }
                            }
                        }

                        // Step A2: 4 warps of 32 lanes (`half = tid>>6`, `q = (tid>>2)&15`, `pi = tid&3`)
                        // transpose 8x8 bits and combine 4 CRT points via 2 `__shfl_xor_sync` instructions!
                        for (uint32_t warp = 0; warp < 4u; ++warp) {
                            uint8_t trans_warp[32][8];
                            for (uint32_t lane = 0; lane < 32u; ++lane) {
                                const uint32_t tid  = warp * 32u + lane;
                                const uint32_t half = tid >> 6;
                                const uint32_t q    = (tid >> 2) & 15u;
                                const uint32_t pi   = tid & 3u;
                                uint8_t in8[8];
                                for (uint32_t dz = 0; dz < 8u; ++dz) {
                                    in8[dz] = uint8_t((s_raw[half][q][dz] >> (pi * 8u)) & 0xFFu);
                                }
                                transpose_8x8_bits(in8, trans_warp[lane]);
                            }
                            for (uint32_t b = 0; b < 8u; ++b) {
                                uint32_t v0[32], v1[32], v2[32];
                                for (uint32_t lane = 0; lane < 32u; ++lane) {
                                    const uint32_t pi = lane & 3u;
                                    v0[lane] = uint32_t(trans_warp[lane][b]) << (pi * 8u);
                                }
                                ptx::warp32_shfl_xor_emu(v1, v0, 1u);
                                for (uint32_t lane = 0; lane < 32u; ++lane) v0[lane] |= v1[lane];
                                ptx::warp32_shfl_xor_emu(v2, v0, 2u);
                                for (uint32_t lane = 0; lane < 32u; ++lane) {
                                    const uint32_t packed = v0[lane] | v2[lane];
                                    const uint32_t tid = warp * 32u + lane;
                                    if ((lane & 3u) == 0u) {
                                        e_col[tid >> 6][(tid >> 2) & 15u][x].w[b] = packed;
                                    }
                                }
                            }
                        }
                    }

                    // Step A3: Cofactor multiplication + 0-SMEM warp-shuffle `p64` pre-reduction!
                    // All 4 lanes `pi in 0..3` execute uniform `gf256_mul_bs` in lockstep, then `__shfl_xor_sync(1)`!
                    B8 p64_fac[2][6];
                    for (int h = 0; h < 2; ++h)
                        for (int f = 0; f < 6; ++f) p64_fac[h][f] = b8_zero();

                    for (uint32_t warp = 0; warp < 4u; ++warp) {
                        B8 prod_w[32];
                        for (uint32_t lane = 0; lane < 32u; ++lane) {
                            const uint32_t tid  = warp * 32u + lane;
                            const uint32_t half = tid >> 6;
                            const uint32_t q    = (tid >> 2) & 15u;
                            const uint32_t pi   = tid & 3u;
                            const B8& wsel = s_w_bs[r][zg][pi];
                            const B8& esel = (pi == 0u) ? e_col[half][q][1]
                                           : (pi == 1u) ? e_col[half][q][3]
                                           : (pi == 2u) ? e_col[half][q][3]
                                                        : e_col[half][q][0];
                            prod_w[lane] = gf256_mul_bs(wsel, esel);
                        }
                        // Combine (pi=0 ^ pi=1) -> c0, (pi=2 ^ pi=3) -> c1 via __shfl_xor_sync(1)
                        B8 c_comb[32];
                        for (uint32_t b = 0; b < 8u; ++b) {
                            uint32_t in_w[32], sh_w[32];
                            for (uint32_t lane = 0; lane < 32u; ++lane) in_w[lane] = prod_w[lane].w[b];
                            ptx::warp32_shfl_xor_emu(sh_w, in_w, 1u);
                            for (uint32_t lane = 0; lane < 32u; ++lane) c_comb[lane].w[b] = in_w[lane] ^ sh_w[lane];
                        }
                        // Store all 6 factors to s_fac[half][f][b][q] & reduce 8 packs/warp via __shfl_xor_sync(4,8,16)
                        B8 warp_fac[6][32];
                        for (uint32_t lane = 0; lane < 32u; ++lane) {
                            const uint32_t tid  = warp * 32u + lane;
                            const uint32_t half = tid >> 6;
                            const uint32_t q    = (tid >> 2) & 15u;
                            const uint32_t pi   = tid & 3u;
                            if (pi == 0u) {
                                const B8 c2 = gf256_mul_bs(s_w_bs[r][zg][4], e_col[half][q][1]);
                                for (uint32_t b = 0; b < 8u; ++b) {
                                    s_fac[half][0][b][q] = e_col[half][q][2].w[b];
                                    s_fac[half][1][b][q] = c_comb[lane].w[b];
                                    s_fac[half][4][b][q] = e_col[half][q][0].w[b];
                                    s_fac[half][5][b][q] = c2.w[b];
                                }
                                warp_fac[0][lane] = e_col[half][q][2];
                                warp_fac[1][lane] = c_comb[lane];
                                warp_fac[4][lane] = e_col[half][q][0];
                                warp_fac[5][lane] = c2;
                            } else if (pi == 2u) {
                                for (uint32_t b = 0; b < 8u; ++b) {
                                    s_fac[half][2][b][q] = e_col[half][q][4].w[b];
                                    s_fac[half][3][b][q] = c_comb[lane].w[b];
                                }
                                warp_fac[2][lane] = e_col[half][q][4];
                                warp_fac[3][lane] = c_comb[lane];
                            }
                        }
                        // 0-SMEM warp shuffle reduction over 8 packs (masks 4, 8, 16) for p64!
                        const uint32_t half = warp >> 1;
                        for (uint32_t f = 0; f < 6u; ++f) {
                            const uint32_t src_pi = (f == 2u || f == 3u) ? 2u : 0u;
                            for (uint32_t b = 0; b < 8u; ++b) {
                                uint32_t cur[32], tmp[32];
                                for (uint32_t l = 0; l < 32u; ++l) cur[l] = warp_fac[f][l].w[b];
                                for (uint32_t m : {4u, 8u, 16u}) {
                                    ptx::warp32_shfl_xor_emu(tmp, cur, m);
                                    for (uint32_t l = 0; l < 32u; ++l) cur[l] ^= tmp[l];
                                }
                                p64_fac[half][f].w[b] ^= cur[src_pi];
                            }
                        }
                    }

                    // --- Phase B: 128 threads accumulate 64 slots x 2 halves via Linear-Deferred Karatsuba ---
                    for (uint32_t tid = 0; tid < 128u; ++tid) {
                        const uint32_t half   = tid >> 6;
                        const uint32_t slot_i = tid & 63u;
                        const uint16_t mask   = slot_masks[slot_i];

                        B8 fval[6];
                        for (uint32_t f = 0; f < 6u; ++f) {
                            fval[f] = b8_zero();
                            for (uint32_t q = 0; q < 16u; ++q) {
                                if ((mask >> q) & 1u) {
                                    for (uint32_t b = 0; b < 8u; ++b) {
                                        fval[f].w[b] ^= s_fac[half][f][b][q];
                                    }
                                }
                            }
                        }
                        karatsuba_b7_mac(acc_p0[tid], acc_p1[tid], acc_pm[tid], fval[0], fval[1]);
                        karatsuba_b7_mac(acc_p0[tid], acc_p1[tid], acc_pm[tid], fval[2], fval[3]);
                        karatsuba_b7_mac(acc_p0[tid], acc_p1[tid], acc_pm[tid], fval[4], fval[5]);
                    }
                    // Slot 64 (p64) for both halves
                    for (uint32_t h = 0; h < 2u; ++h) {
                        karatsuba_b7_mac(p64_p0[h], p64_p1[h], p64_pm[h], p64_fac[h][0], p64_fac[h][1]);
                        karatsuba_b7_mac(p64_p0[h], p64_p1[h], p64_pm[h], p64_fac[h][2], p64_fac[h][3]);
                        karatsuba_b7_mac(p64_p0[h], p64_p1[h], p64_pm[h], p64_fac[h][4], p64_fac[h][5]);
                    }
                }
            }

            // ONCE per task: finish Karatsuba + GF(2^8) reduce + 8-z parity + CRT->F128 + eq_group mul!
            for (uint32_t tid = 0; tid < 128u; ++tid) {
                const uint32_t half = tid >> 6;
                const B8 red = karatsuba_b7_finish_reduce(acc_p0[tid], acc_p1[tid], acc_pm[tid]);
                const uint32_t bytes4 = b8_reduce_8z_to_4bytes(red);
                const F128 val = eval_4crt_to_f128(bytes4, s_crt_eval);
                total_slot[tid] ^= f128_mul(val, eq_group[2u * task + half]);
            }
            for (uint32_t h = 0; h < 2u; ++h) {
                const B8 red = karatsuba_b7_finish_reduce(p64_p0[h], p64_p1[h], p64_pm[h]);
                const uint32_t bytes4 = b8_reduce_8z_to_4bytes(red);
                const F128 val = eval_4crt_to_f128(bytes4, s_crt_eval);
                total_p64[h] ^= f128_mul(val, eq_group[2u * task + h]);
            }
        }

        // Combine halves and accumulate this batch's contribution into `out_mixed[0..64]`
        for (uint32_t i = 0; i < 64u; ++i) {
            out_mixed[i] ^= (total_slot[i] ^ total_slot[64u + i]);
        }
        out_mixed[64] ^= (total_p64[0] ^ total_p64[1]);
    }
}

} // namespace skip
} // namespace leanvm
