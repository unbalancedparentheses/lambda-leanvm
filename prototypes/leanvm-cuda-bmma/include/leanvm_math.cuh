// SPDX-License-Identifier: Apache-2.0 OR MIT
// Exact EF `leanVM` Binary Tower Field (K = GF(2^64), E = GF(2^128)), RMFE, PowerField,
// and Keccak-f[1600] Topology — shared __host__ __device__ header for CUDA + CPU Verification!

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "bmma_gf2.cuh"

namespace leanvm {

static constexpr uint32_t PACK         = 16;
static constexpr uint32_t EMBED_BITS   = 24;
static constexpr uint32_t PRODUCT_BITS = 47; // 2 * 24 - 1
static constexpr uint32_t BITS         = 1600;
static constexpr uint32_t BLOCK        = 512;
static constexpr uint32_t BLOCK_WORDS  = 8;  // 8 x u64 = 16 x u32 per position
static constexpr uint32_t BLOCK_U64    = BITS * BLOCK_WORDS; // 12,800 u64s
static constexpr uint32_t BLOCK_U32    = BITS * 16;          // 25,600 u32s
static constexpr uint32_t PACKS        = 32; // BLOCK / PACK
static constexpr uint32_t GROUP        = 16; // Half-block packs (256 instances)
static constexpr uint32_t PAYLOAD_BITS = 48 * PACKS; // 1,536
static constexpr uint32_t ROW_U64      = 2 * BITS;   // 3,200 u64s

/// Exact `verifier::keccak::RMFE_EMBED`
static constexpr uint32_t RMFE_EMBED[PACK] = {
    0x40c50bu, 0x7f79f2u, 0x4b4e0au, 0x72740cu, 0x5357dau, 0x1d1c9eu, 0x04be6eu, 0x785246u,
    0x097cdcu, 0x109e7eu, 0x1f1454u, 0x213cfcu, 0x4cfcc8u, 0x775770u, 0x187386u, 0x818a16u,
};

// ============================================================================
// Exact Carryless Multiplication & Binary Tower Field K = GF(2^64), E = GF(2^128)
// K = GF(2)[x] / (x^64 + x^4 + x^3 + x + 1)
// E = K[y]     / (y^2 + x*y + 1)
// ============================================================================

struct U128 {
    uint64_t lo;
    uint64_t hi;
};

struct F128 {
    uint64_t c0; // constant K-limb
    uint64_t c1; // y K-limb

    BMMA_HD bool operator==(const F128& o) const { return c0 == o.c0 && c1 == o.c1; }
    BMMA_HD bool operator!=(const F128& o) const { return !(*this == o); }
    BMMA_HD F128 operator^(const F128& o) const { return {c0 ^ o.c0, c1 ^ o.c1}; }
    BMMA_HD F128& operator^=(const F128& o) { c0 ^= o.c0; c1 ^= o.c1; return *this; }
};

BMMA_HD uint32_t clmul12(uint32_t x, uint32_t y) {
    const uint32_t x0 = x & 0x249u, x1 = x & 0x492u, x2 = x & 0x924u;
    const uint32_t y0 = y & 0x249u, y1 = y & 0x492u, y2 = y & 0x924u;
    const uint32_t z0 = (x0 * y0) ^ (x1 * y2) ^ (x2 * y1);
    const uint32_t z1 = (x0 * y1) ^ (x1 * y0) ^ (x2 * y2);
    const uint32_t z2 = (x0 * y2) ^ (x1 * y1) ^ (x2 * y0);
    return (z0 & 0x249249u) | (z1 & 0x492492u) | (z2 & 0x924924u);
}

BMMA_HD uint64_t clmul24(uint32_t a, uint32_t b) {
    const uint32_t a0 = a & 0xfffu, a1 = a >> 12;
    const uint32_t b0 = b & 0xfffu, b1 = b >> 12;
    const uint32_t p0 = clmul12(a0, b0);
    const uint32_t p1 = clmul12(a1, b1);
    const uint32_t pm = clmul12(a0 ^ a1, b0 ^ b1) ^ p0 ^ p1;
    return uint64_t(p0) ^ (uint64_t(pm) << 12) ^ (uint64_t(p1) << 24);
}

BMMA_HD uint32_t clmul16(uint32_t x, uint32_t y) {
    const uint32_t x0 = x & 0x9249u, x1 = x & 0x2492u, x2 = x & 0x4924u;
    const uint32_t y0 = y & 0x9249u, y1 = y & 0x2492u, y2 = y & 0x4924u;
    const uint32_t z0 = (x0 * y0) ^ (x1 * y2) ^ (x2 * y1);
    const uint32_t z1 = (x0 * y1) ^ (x1 * y0) ^ (x2 * y2);
    const uint32_t z2 = (x0 * y2) ^ (x1 * y1) ^ (x2 * y0);
    return (z0 & 0x49249249u) | (z1 & 0x92492492u) | (z2 & 0x24924924u);
}

BMMA_HD uint64_t clmul32(uint32_t a, uint32_t b) {
    const uint32_t a0 = a & 0xffffu, a1 = a >> 16;
    const uint32_t b0 = b & 0xffffu, b1 = b >> 16;
    const uint32_t p0 = clmul16(a0, b0);
    const uint32_t p1 = clmul16(a1, b1);
    const uint32_t pm = clmul16(a0 ^ a1, b0 ^ b1) ^ p0 ^ p1;
    return uint64_t(p0) ^ (uint64_t(pm) << 16) ^ (uint64_t(p1) << 32);
}

BMMA_HD U128 clmul64(uint64_t a, uint64_t b) {
    const uint32_t a0 = uint32_t(a), a1 = uint32_t(a >> 32);
    const uint32_t b0 = uint32_t(b), b1 = uint32_t(b >> 32);
    const uint64_t p0 = clmul32(a0, b0);
    const uint64_t p1 = clmul32(a1, b1);
    const uint64_t pm = clmul32(a0 ^ a1, b0 ^ b1) ^ p0 ^ p1;
    return {p0 ^ (pm << 32), p1 ^ (pm >> 32)};
}

BMMA_HD uint64_t reduce64(U128 p) {
    const uint64_t spill = (p.hi >> 63) ^ (p.hi >> 61) ^ (p.hi >> 60);
    const uint64_t v = p.hi ^ spill;
    return p.lo ^ v ^ (v << 1) ^ (v << 3) ^ (v << 4);
}

BMMA_HD F128 f128_mul(F128 a, F128 b) {
    const U128 p0 = clmul64(a.c0, b.c0);
    const U128 p1 = clmul64(a.c1, b.c1);
    const U128 pm = clmul64(a.c0 ^ a.c1, b.c0 ^ b.c1);
    const U128 mid = {pm.lo ^ p0.lo ^ p1.lo, pm.hi ^ p0.hi ^ p1.hi};
    const U128 p1s = {p1.lo << 1, (p1.hi << 1) | (p1.lo >> 63)};
    return {
        reduce64({p0.lo ^ p1.lo, p0.hi ^ p1.hi}),
        reduce64({mid.lo ^ p1s.lo, mid.hi ^ p1s.hi})
    };
}

BMMA_HD uint32_t along_pos(uint32_t j, uint32_t k) {
    const uint32_t lane = j >> 6;
    const uint32_t z = j & 63u;
    const uint32_t row = lane / 5u;
    const uint32_t col = lane - row * 5u;
    const uint32_t ncol = (col + k >= 5u) ? (col + k - 5u) : (col + k);
    return (row * 5u + ncol) * 64u + z;
}

// ============================================================================
// RMFE Tables (host-built, copied to GPU constant / global memory)
// ============================================================================

struct RmfeTables {
    uint32_t emb_lo[256];
    uint32_t emb_hi[256];
    uint32_t ones;
    uint64_t lin_lo[256];
    uint64_t lin_hi[256];
};

inline RmfeTables build_rmfe_tables() {
    RmfeTables t{};
    for (uint32_t byte = 0; byte < 256; ++byte) {
        uint32_t lo = 0, hi = 0;
        for (uint32_t b = 0; b < 8; ++b) {
            if ((byte >> b) & 1u) {
                lo ^= RMFE_EMBED[b];
                hi ^= RMFE_EMBED[8 + b];
            }
        }
        t.emb_lo[byte] = lo;
        t.emb_hi[byte] = hi;
    }
    t.ones = t.emb_lo[255] ^ t.emb_hi[255];
    for (uint32_t byte = 0; byte < 256; ++byte) {
        t.lin_lo[byte] = clmul24(t.ones, t.emb_lo[byte]);
        t.lin_hi[byte] = clmul24(t.ones, t.emb_hi[byte]);
    }
    return t;
}

BMMA_HD uint32_t rmfe_embed(const RmfeTables& t, uint16_t u) {
    return t.emb_lo[u & 0xffu] ^ t.emb_hi[u >> 8];
}

BMMA_HD uint64_t rmfe_linear(const RmfeTables& t, uint16_t u) {
    return t.lin_lo[u & 0xffu] ^ t.lin_hi[u >> 8];
}

/// Exact `chi` RMFE polynomial product at position `j`, pack `q`:
/// `ones * embed(u[j]) ^ (ones ^ embed(u[j+1])) * embed(u[j+2])` (47-bit result in low bits of u64).
BMMA_HD uint64_t rmfe_chi_product(const RmfeTables& t, uint16_t u0, uint16_t u1, uint16_t u2) {
    const uint64_t lin = rmfe_linear(t, u0);
    const uint32_t e1  = rmfe_embed(t, u1) ^ t.ones;
    const uint32_t e2  = rmfe_embed(t, u2);
    return lin ^ clmul24(e1, e2);
}

// ============================================================================
// PowerField (host-side exact port of `leanVM` `PowerField` for `table_maps`)
// ============================================================================

struct Element {
    uint64_t w[2];
};

struct PowerField {
    Element basis_cols[128]; // `to_poly` unit columns
    Element modulus;
    Element barrett;

    static void add_mul_2x2(uint64_t out[4], const Element& a, const Element& b) {
        out[0] = out[1] = out[2] = out[3] = 0;
        for (int i = 0; i < 2; ++i) {
            for (int k = 0; k < 2; ++k) {
                U128 p = clmul64(a.w[i], b.w[k]);
                out[i + k]     ^= p.lo;
                out[i + k + 1] ^= p.hi;
            }
        }
    }

    static PowerField build(F128 s) {
        PowerField pf{};
        // 1. Invert the 128x128 GF(2) Vandermonde matrix `[1, s, ..., s^127]`
        struct Col { uint64_t a[2]; uint64_t inv[2]; };
        Col cols[128] = {};
        F128 p = {1ULL, 0ULL};
        for (int b = 0; b < 128; ++b) {
            cols[b].a[0] = p.c0;
            cols[b].a[1] = p.c1;
            cols[b].inv[b / 64] = 1ULL << (b % 64);
            p = f128_mul(p, s);
        }
        for (int r = 0; r < 128; ++r) {
            int piv = r;
            while (piv < 128 && (((cols[piv].a[r / 64] >> (r % 64)) & 1ULL) == 0ULL)) {
                ++piv;
            }
            std::swap(cols[r], cols[piv]);
            Col pr = cols[r];
            for (int b = 0; b < 128; ++b) {
                if (b != r && (((cols[b].a[r / 64] >> (r % 64)) & 1ULL) == 1ULL)) {
                    cols[b].a[0]   ^= pr.a[0];   cols[b].a[1]   ^= pr.a[1];
                    cols[b].inv[0] ^= pr.inv[0]; cols[b].inv[1] ^= pr.inv[1];
                }
            }
        }
        for (int b = 0; b < 128; ++b) {
            pf.basis_cols[b] = {{cols[b].inv[0], cols[b].inv[1]}};
        }
        // `p` is now `s^128`
        pf.modulus = pf.to_poly(p);

        // 2. Barrett constant for polynomial division of x^256 by `x^128 + modulus`
        uint64_t dividend[5] = {0, 0, 0, 0, 1ULL};
        pf.barrett = {{0, 0}};
        for (int bit = 256; bit >= 128; --bit) {
            if ((dividend[bit / 64] >> (bit % 64)) & 1ULL) {
                int shift = bit - 128;
                if (shift < 128) {
                    pf.barrett.w[shift / 64] |= 1ULL << (shift % 64);
                }
                dividend[bit / 64] ^= 1ULL << (bit % 64);
                int words = shift / 64;
                int bits = shift % 64;
                for (int i = 0; i < 2; ++i) {
                    dividend[words + i] ^= pf.modulus.w[i] << bits;
                    if (bits > 0) {
                        dividend[words + i + 1] ^= pf.modulus.w[i] >> (64 - bits);
                    }
                }
            }
        }
        return pf;
    }

    Element to_poly(F128 a) const {
        Element out = {{0, 0}};
        for (int b = 0; b < 64; ++b) {
            if ((a.c0 >> b) & 1ULL) {
                out.w[0] ^= basis_cols[b].w[0];
                out.w[1] ^= basis_cols[b].w[1];
            }
            if ((a.c1 >> b) & 1ULL) {
                out.w[0] ^= basis_cols[64 + b].w[0];
                out.w[1] ^= basis_cols[64 + b].w[1];
            }
        }
        return out;
    }

    Element reduce(const uint64_t p[4]) const {
        Element high = {{p[2], p[3]}};
        uint64_t t[4];
        add_mul_2x2(t, high, barrett);
        Element q = {{high.w[0] ^ t[2], high.w[1] ^ t[3]}};
        uint64_t r[4];
        add_mul_2x2(r, q, modulus);
        return {{p[0] ^ r[0], p[1] ^ r[1]}};
    }
};

/// Build the EXACT 128 x 256 GF(2) matrix `M_table` (row-major: `128` rows x `8` u32s = 4 KiB!)
/// for `leanVM` `Layer::table`:
///   input bit `k = 16 * q + i` (`q in 0..15`, `i in 0..15`) maps to `reduce(clmul(RMFE_EMBED[i], fold[q]))` (128 bits)!
/// So row `m in 0..127` bit `k in 0..255` of `M_table` is bit `m` of `image(q, i)`!
inline void build_table_bmma_matrix(
    const PowerField& pf,
    const Element fold[GROUP],
    uint32_t out_mat[128 * 8]
) {
    for (int i = 0; i < 128 * 8; ++i) out_mat[i] = 0;
    for (uint32_t q = 0; q < GROUP; ++q) {
        for (uint32_t i = 0; i < PACK; ++i) {
            uint64_t wide[4] = {0, 0, 0, 0};
            for (int k = 0; k < 2; ++k) {
                U128 p = clmul64(uint64_t(RMFE_EMBED[i]), fold[q].w[k]);
                wide[k]     ^= p.lo;
                wide[k + 1] ^= p.hi;
            }
            Element img = pf.reduce(wide);
            const uint32_t col_k = 16u * q + i; // 0..255
            const uint32_t kw = col_k >> 5;
            const uint32_t kb = col_k & 31u;
            for (uint32_t m = 0; m < 128; ++m) {
                uint64_t bit = (img.w[m >> 6] >> (m & 63u)) & 1ULL;
                if (bit) {
                    out_mat[m * 8u + kw] |= (1u << kb);
                }
            }
        }
    }
}

/// Pack `claim_weights[1600]` (`F128`) into row-major `W_bmma[128 x 1792]` (`128 * 56` u32s = 28 KiB!),
/// padded with 192 zero columns (`K = 1600 -> 1792 = 7 * 256`) for `m16n8k256` BMMA!
inline void pack_weights_bmma(const F128 claim_weights[BITS], uint32_t out_w[128 * 56]) {
    for (int i = 0; i < 128 * 56; ++i) out_w[i] = 0;
    for (uint32_t j = 0; j < BITS; ++j) {
        const uint32_t kw = j >> 5;
        const uint32_t kb = j & 31u;
        const uint64_t c0 = claim_weights[j].c0;
        const uint64_t c1 = claim_weights[j].c1;
        for (uint32_t m = 0; m < 64; ++m) {
            if ((c0 >> m) & 1ULL) out_w[m * 56u + kw] |= (1u << kb);
            if ((c1 >> m) & 1ULL) out_w[(64u + m) * 56u + kw] |= (1u << kb);
        }
    }
}

} // namespace leanvm
