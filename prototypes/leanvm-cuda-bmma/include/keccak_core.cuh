// SPDX-License-Identifier: Apache-2.0 OR MIT
// Shared Algorithmic Core for Standard 24-Round Ethereum Keccak-f[1600] Witness Gen & Keccak-256 Merkle Tree
//
// Uses NVIDIA-native PTX instructions:
//   - `lop3.b32` (`0x96`: `a ^ b ^ c`) for 3-input theta column parity (20 ops/round vs 40 XORs!)
//   - `lop3.b32` (`0xD2`: `a ^ (~b & c)`) for 1-cycle chi non-linear layer (50 ops/round vs 150 NOT+AND+XOR!)
//   - `__funnelshift_l` (`shf.l.wrap.b32`) for 2-op 64-bit rho rotations (58 ops/round!)
//   - `__ballot_sync` (`vote.sync.ballot.b32`) for 1-instruction 32-instance bit-slice transpose!
//
// Exact match with EF `leanVM` `crates/keccak256/src/lib.rs`, `keccak_gkr/src/witness.rs`, and `pcs/src/merkle.rs`:
//   - Ethereum Keccak-256 padding: `PAD_FIRST = 0x01`, `PAD_LAST = 0x80`, `RATE = 136 B` (17 u64 lanes), `OUT_LEN = 32 B`.

#pragma once

#include <cstdint>
#include <cstring>

#include "bmma_gf2.cuh"
#include "cuda_ptx_ops.cuh"
#include "leanvm_math.cuh"

namespace leanvm {
namespace keccak {

static constexpr uint32_t STATE_LANES = 25;
static constexpr uint32_t RATE_BYTES  = 136;
static constexpr uint32_t RATE_LANES  = 17;
static constexpr uint32_t OUT_BYTES   = 32;
static constexpr uint32_t OUT_LANES   = 4;
static constexpr uint32_t ROUNDS      = 24;
static constexpr uint8_t  PAD_FIRST   = 0x01u;
static constexpr uint8_t  PAD_LAST    = 0x80u;
static constexpr uint64_t END_BIT     = uint64_t(PAD_LAST) << 56;

/// Exact Ethereum / `leanVM` Keccak-f[1600] iota round constants (`RC[0..23]`).
static constexpr uint64_t RC[ROUNDS] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808AULL, 0x8000000080008000ULL,
    0x000000000000808BULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008AULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000AULL,
    0x000000008000808BULL, 0x800000000000008BULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800AULL, 0x800000008000000AULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL,
};

/// Exact rho left-rotation offsets for lane `x + 5*y`.
static constexpr uint32_t RHO[STATE_LANES] = {
     0,  1, 62, 28, 27,
    36, 44,  6, 55, 20,
     3, 10, 43, 25, 39,
    41, 45, 15, 21,  8,
    18,  2, 61, 56, 14,
};

/// Exact pi destination lane for source lane `x + 5*y`: `y + 5 * ((2*x + 3*y) % 5)`.
static constexpr uint32_t PI[STATE_LANES] = {
     0, 10, 20,  5, 15,
    16,  1, 11, 21,  6,
     7, 17,  2, 12, 22,
    23,  8, 18,  3, 13,
    14, 24,  9, 19,  4,
};

/// Linear half of one Keccak-f[1600] round: `B = pi(rho(theta(A)))` (exact `leanVM` state before `chi`!).
/// PTX instruction breakdown: 20 `lop3.b32(0x96)` + 58 `shf.l.wrap.b32` + 60 `xor.b32`.
BMMA_HD void keccak_linear_ptx(const uint64_t a[STATE_LANES], uint64_t b[STATE_LANES]) {
    uint64_t C[5];
    #if defined(__CUDA_ARCH__)
    #pragma unroll
    #endif
    for (int x = 0; x < 5; ++x) {
        const uint64_t t = ptx::lop3_u64<ptx::LOP3_XOR3>(a[x], a[x + 5], a[x + 10]);
        C[x] = ptx::lop3_u64<ptx::LOP3_XOR3>(t, a[x + 15], a[x + 20]);
    }
    uint64_t D[5];
    #if defined(__CUDA_ARCH__)
    #pragma unroll
    #endif
    for (int x = 0; x < 5; ++x) {
        D[x] = C[(x + 4) % 5] ^ ptx::rotl64(C[(x + 1) % 5], 1u);
    }
    #if defined(__CUDA_ARCH__)
    #pragma unroll
    #endif
    for (int lane = 0; lane < 25; ++lane) {
        b[PI[lane]] = ptx::rotl64(a[lane] ^ D[lane % 5], RHO[lane]);
    }
}

/// Non-linear half of one Keccak-f[1600] round: `A = chi(B) ^ RC[round_idx]`.
/// PTX instruction breakdown: 50 `lop3.b32(0xD2)` + 2 `xor.b32`.
BMMA_HD void keccak_chi_iota_ptx(const uint64_t b[STATE_LANES], uint64_t a[STATE_LANES], uint32_t round_idx) {
    #if defined(__CUDA_ARCH__)
    #pragma unroll
    #endif
    for (int y = 0; y < 5; ++y) {
        const int base = 5 * y;
        const uint64_t b0 = b[base + 0];
        const uint64_t b1 = b[base + 1];
        const uint64_t b2 = b[base + 2];
        const uint64_t b3 = b[base + 3];
        const uint64_t b4 = b[base + 4];
        a[base + 0] = ptx::lop3_u64<ptx::LOP3_CHI>(b0, b1, b2);
        a[base + 1] = ptx::lop3_u64<ptx::LOP3_CHI>(b1, b2, b3);
        a[base + 2] = ptx::lop3_u64<ptx::LOP3_CHI>(b2, b3, b4);
        a[base + 3] = ptx::lop3_u64<ptx::LOP3_CHI>(b3, b4, b0);
        a[base + 4] = ptx::lop3_u64<ptx::LOP3_CHI>(b4, b0, b1);
    }
    a[0] ^= RC[round_idx];
}

/// Full standard 24-round Ethereum Keccak-f[1600] permutation in place (`190` 32-bit PTX ALU ops/round).
BMMA_HD void keccak_f1600_ptx(uint64_t a[STATE_LANES]) {
    uint64_t b[STATE_LANES];
    #if defined(__CUDA_ARCH__)
    #pragma unroll
    #endif
    for (uint32_t r = 0; r < ROUNDS; ++r) {
        keccak_linear_ptx(a, b);
        keccak_chi_iota_ptx(b, a, r);
    }
}

// ============================================================================
// Standard Ethereum Keccak-256 (`0x01 ... 0x80` Domain-Separated Padding)
// ============================================================================

BMMA_HD uint64_t load_le64(const uint8_t* p) {
    return uint64_t(p[0])        | (uint64_t(p[1]) << 8)  | (uint64_t(p[2]) << 16) | (uint64_t(p[3]) << 24) |
          (uint64_t(p[4]) << 32) | (uint64_t(p[5]) << 40) | (uint64_t(p[6]) << 48) | (uint64_t(p[7]) << 56);
}

BMMA_HD void store_le64(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = uint8_t((v >> (8 * i)) & 0xFFu);
}

/// Compute standard Ethereum Keccak-256 digest of an arbitrary-length byte message `data[0..len-1]`.
BMMA_HD void keccak256_hash_bytes(const uint8_t* data, size_t len, uint8_t out[OUT_BYTES]) {
    uint64_t state[STATE_LANES];
    for (uint32_t i = 0; i < STATE_LANES; ++i) state[i] = 0ULL;

    size_t off = 0;
    while (off + RATE_BYTES <= len) {
        for (uint32_t i = 0; i < RATE_LANES; ++i) {
            state[i] ^= load_le64(data + off + 8u * i);
        }
        keccak_f1600_ptx(state);
        off += RATE_BYTES;
    }

    uint8_t tail[RATE_BYTES];
    for (uint32_t i = 0; i < RATE_BYTES; ++i) tail[i] = 0u;
    const size_t rem = len - off;
    for (size_t i = 0; i < rem; ++i) tail[i] = data[off + i];
    tail[rem] ^= PAD_FIRST;
    tail[RATE_BYTES - 1] ^= PAD_LAST;

    for (uint32_t i = 0; i < RATE_LANES; ++i) {
        state[i] ^= load_le64(tail + 8u * i);
    }
    keccak_f1600_ptx(state);

    for (uint32_t i = 0; i < OUT_LANES; ++i) {
        store_le64(out + 8u * i, state[i]);
    }
}

/// Exact `leanVM` `keccak256::hash_pair`: single-permutation Keccak-256 of `left[4] || right[4]` (64 bytes).
BMMA_HD void keccak256_compress_pair(const uint64_t left[4], const uint64_t right[4], uint64_t out[4]) {
    uint64_t state[STATE_LANES];
    state[0] = left[0];  state[1] = left[1];  state[2] = left[2];  state[3] = left[3];
    state[4] = right[0]; state[5] = right[1]; state[6] = right[2]; state[7] = right[3];
    state[8] = uint64_t(PAD_FIRST); // 0x01 at byte 64
    for (uint32_t i = 9; i < 16u; ++i) state[i] = 0ULL;
    state[16] = END_BIT;            // 0x80 at byte 135
    for (uint32_t i = 17; i < STATE_LANES; ++i) state[i] = 0ULL;

    keccak_f1600_ptx(state);
    out[0] = state[0]; out[1] = state[1]; out[2] = state[2]; out[3] = state[3];
}

/// Precompute sponge state after absorbing `n_zero_blocks` full 136-byte all-zero blocks (`leanVM` `zero_prefix_state`).
BMMA_HD void keccak256_zero_prefix_state(uint32_t n_zero_blocks, uint64_t state[STATE_LANES]) {
    for (uint32_t i = 0; i < STATE_LANES; ++i) state[i] = 0ULL;
    for (uint32_t b = 0; b < n_zero_blocks; ++b) {
        keccak_f1600_ptx(state);
    }
}

/// Exact `leanVM` PCS leaf hasher: hashes `zeros(leaf_words - row_words) || row[0..row_words-1]`
/// starting from `prefix_state = zero_prefix_state((8*(leaf_words - row_words)) / 136)`.
BMMA_HD void keccak256_hash_padded_row(
    const uint64_t* row,
    uint32_t row_words,
    uint32_t leaf_words,
    const uint64_t prefix_state[STATE_LANES],
    uint64_t out[4]
) {
    uint64_t state[STATE_LANES];
    for (uint32_t i = 0; i < STATE_LANES; ++i) state[i] = prefix_state[i];

    const uint32_t pad_words = leaf_words - row_words;
    const uint32_t pad_bytes = pad_words * 8u;
    const uint32_t skipped_bytes = (pad_bytes / RATE_BYTES) * RATE_BYTES;
    const uint32_t total_rem_bytes = leaf_words * 8u - skipped_bytes;
    const uint32_t rem_zero_bytes = pad_bytes - skipped_bytes;
    const uint32_t row_bytes = row_words * 8u;

    uint32_t pos = 0u;
    while (pos + RATE_BYTES <= total_rem_bytes) {
        for (uint32_t lane = 0; lane < RATE_LANES; ++lane) {
            uint64_t w = 0ULL;
            const uint32_t b_off = pos + lane * 8u;
            if (b_off + 8u <= rem_zero_bytes) {
                w = 0ULL;
            } else if (b_off >= rem_zero_bytes) {
                const uint32_t rb = b_off - rem_zero_bytes;
                if ((rb & 7u) == 0u) {
                    w = row[rb >> 3];
                } else {
                    const uint32_t wi = rb >> 3;
                    const uint32_t sh = (rb & 7u) * 8u;
                    w = (row[wi] >> sh) | (row[wi + 1u] << (64u - sh));
                }
            } else {
                // Straddles zero-prefix / row boundary (possible when rem_zero_bytes % 8 != 0)
                for (uint32_t k = 0; k < 8u; ++k) {
                    const uint32_t cur = b_off + k;
                    if (cur >= rem_zero_bytes) {
                        const uint32_t rb = cur - rem_zero_bytes;
                        const uint8_t bv = uint8_t((row[rb >> 3] >> ((rb & 7u) * 8u)) & 0xFFu);
                        w |= uint64_t(bv) << (8u * k);
                    }
                }
            }
            state[lane] ^= w;
        }
        keccak_f1600_ptx(state);
        pos += RATE_BYTES;
    }

    // Final block with Ethereum Keccak-256 `0x01 ... 0x80` padding
    uint8_t tail[RATE_BYTES];
    for (uint32_t i = 0; i < RATE_BYTES; ++i) tail[i] = 0u;
    const uint32_t tail_len = total_rem_bytes - pos;
    for (uint32_t i = 0; i < tail_len; ++i) {
        const uint32_t cur = pos + i;
        if (cur >= rem_zero_bytes) {
            const uint32_t rb = cur - rem_zero_bytes;
            if (rb < row_bytes) {
                tail[i] = uint8_t((row[rb >> 3] >> ((rb & 7u) * 8u)) & 0xFFu);
            }
        }
    }
    tail[tail_len] ^= PAD_FIRST;
    tail[RATE_BYTES - 1] ^= PAD_LAST;

    for (uint32_t lane = 0; lane < RATE_LANES; ++lane) {
        state[lane] ^= load_le64(tail + 8u * lane);
    }
    keccak_f1600_ptx(state);

    out[0] = state[0]; out[1] = state[1]; out[2] = state[2]; out[3] = state[3];
}

// ============================================================================
// Exact Host-Side Warp-32 Emulator of `keccak_witness_cuda_kernel`
// ============================================================================
// Mirrors the exact 512-thread (16-warp) CTA layout:
//   - 16 warps x 32 lanes = 512 instances (1 full `leanVM` block)
//   - `keccak_linear_ptx` + `keccak_chi_iota_ptx` (`lop3.b32` + `__funnelshift_l`)
//   - `__ballot_sync` 1-instruction warp transpose -> 2 KiB SMEM coalesced store into `witness_u32`!

inline void keccak_witness_block_cta_emu(
    const uint64_t* inputs,          // [n_valid * 25]
    uint32_t n_valid,
    uint32_t block_g,
    uint32_t n_blocks,
    uint32_t depth,
    uint32_t* witness_rounds_u32,    // [25 * n_blocks * BLOCK_U32]
    uint64_t* committed_lanes,       // [slots * n_instances]
    uint64_t* outputs_lanes          // [25 * n_instances] (may be nullptr)
) {
    const uint32_t n_instances = n_blocks * BLOCK;

    // 16 warps x 32 lanes, each lane holds 25 u64 state registers
    uint64_t a[16][32][STATE_LANES];
    uint64_t b[16][32][STATE_LANES];

    for (uint32_t w = 0; w < 16u; ++w) {
        for (uint32_t l = 0; l < 32u; ++l) {
            const uint32_t inst = block_g * BLOCK + w * 32u + l;
            for (uint32_t lane = 0; lane < STATE_LANES; ++lane) {
                a[w][l][lane] = (inst < n_valid) ? inputs[size_t(inst) * STATE_LANES + lane] : 0ULL;
            }
        }
    }

    auto emit_bitsliced_round = [&](uint32_t round_idx, const uint64_t st[16][32][STATE_LANES]) {
        const size_t round_blk_off = (size_t(round_idx) * n_blocks + block_g) * BLOCK_U32;
        uint32_t s_bs[32][16]; // 2 KiB SMEM staging
        for (uint32_t kl = 0; kl < STATE_LANES; ++kl) {
            for (uint32_t z_half = 0; z_half < 2u; ++z_half) {
                const uint32_t z_base = z_half * 32u;
                for (uint32_t w = 0; w < 16u; ++w) {
                    for (uint32_t dz = 0; dz < 32u; ++dz) {
                        uint32_t pred[32];
                        for (uint32_t l = 0; l < 32u; ++l) {
                            pred[l] = uint32_t((st[w][l][kl] >> (z_base + dz)) & 1ULL);
                        }
                        s_bs[dz][w] = ptx::warp32_ballot_emu(pred);
                    }
                }
                // Coalesced 512-thread writeback: 32 positions x 16 u32s
                for (uint32_t dz = 0; dz < 32u; ++dz) {
                    const uint32_t j = kl * 64u + z_base + dz;
                    for (uint32_t w = 0; w < 16u; ++w) {
                        witness_rounds_u32[round_blk_off + j * 16u + w] = s_bs[dz][w];
                    }
                }
            }
        }
    };

    auto emit_committed = [&](uint32_t seg_idx, const uint64_t st[16][32][STATE_LANES]) {
        if (!committed_lanes) return;
        for (uint32_t kl = 0; kl < STATE_LANES; ++kl) {
            const size_t slot_base = size_t(seg_idx * STATE_LANES + kl) * n_instances + size_t(block_g) * BLOCK;
            for (uint32_t w = 0; w < 16u; ++w) {
                for (uint32_t l = 0; l < 32u; ++l) {
                    committed_lanes[slot_base + w * 32u + l] = st[w][l][kl];
                }
            }
        }
    };

    // Round 0: input state
    emit_bitsliced_round(0u, a);
    emit_committed(0u, a);

    // Rounds 1..24: store `u = linear(state)` BEFORE chi, then apply `chi + iota`!
    for (uint32_t r = 1u; r <= ROUNDS; ++r) {
        for (uint32_t w = 0; w < 16u; ++w) {
            for (uint32_t l = 0; l < 32u; ++l) {
                keccak_linear_ptx(a[w][l], b[w][l]);
            }
        }
        emit_bitsliced_round(r, b);
        for (uint32_t w = 0; w < 16u; ++w) {
            for (uint32_t l = 0; l < 32u; ++l) {
                keccak_chi_iota_ptx(b[w][l], a[w][l], r - 1u);
            }
        }
        if ((r % depth == 0u) && (r < ROUNDS)) {
            emit_committed(r / depth, a);
        }
    }

    if (outputs_lanes) {
        for (uint32_t kl = 0; kl < STATE_LANES; ++kl) {
            const size_t base = size_t(kl) * n_instances + size_t(block_g) * BLOCK;
            for (uint32_t w = 0; w < 16u; ++w) {
                for (uint32_t l = 0; l < 32u; ++l) {
                    outputs_lanes[base + w * 32u + l] = a[w][l][kl];
                }
            }
        }
    }
}

} // namespace keccak
} // namespace leanvm
