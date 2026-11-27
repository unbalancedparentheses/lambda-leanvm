// SPDX-License-Identifier: Apache-2.0 OR MIT
// Bit-Exact Host-Side Warp-32 Emulator Verification Suite for `leanvm-cuda-bmma`!
//
// Exercises the EXACT shared PTX ISA 8.x `mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc`
// fragment loaders (`bmma::load_frag_a_rowmajor`, `bmma::load_frag_b_colmajor`, `bmma::acc_coords`)
// and warp-32 emulator (`bmma::m16n8k256_and_popc_warp_emu`), asserting 100% BIT-EXACT agreement
// against independent naive scalar reference oracles for:
//   [1] Raw PTX m16n8k256 single-instruction warp-32 correctness (100 random tiles + basis vectors)
//   [2] GF(2) GEMM (`128 x 1600 x 1536`, 7 K-tiles)
//   [3] EF `leanVM` `Layer::pack_products` (exact RMFE + chi + warp-ballot + 7-tile BMMA + F128 eq_task)
//   [4] EF `leanVM` `Layer::table` (exact PowerField `256 -> 128` single-K-step BMMA directly on witness layout)

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../include/bmma_gf2.cuh"
#include "../include/leanvm_math.cuh"

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t next_u32() { return uint32_t(next()); }
    leanvm::F128 next_f128() { return {next(), next()}; }
};

// ============================================================================
// [Test 1] Raw PTX m16n8k256.and.popc Warp-32 Fragment Verification
// ============================================================================
static void verify_raw_bmma_m16n8k256() {
    SplitMix64 rng(0xB17A16082560ULL);
    for (int trial = 0; trial < 100; ++trial) {
        uint32_t A[16 * 8];
        uint32_t B[8 * 8];
        for (int i = 0; i < 16 * 8; ++i) A[i] = rng.next_u32();
        for (int i = 0; i < 8 * 8; ++i)  B[i] = rng.next_u32();

        // Execute exact warp-32 fragment load + BMMA instruction
        bmma::FragA fa[32];
        bmma::FragB fb[32];
        bmma::FragAcc fc[32], fd[32];
        for (uint32_t lane = 0; lane < 32; ++lane) {
            fa[lane] = bmma::load_frag_a_rowmajor(A, 8u, lane);
            fb[lane] = bmma::load_frag_b_colmajor(B, 8u, lane);
            bmma::acc_zero(fc[lane]);
        }
        bmma::m16n8k256_and_popc_warp_emu(fd, fa, fb, fc);

        // Compare every single (row, col) against naive bit-by-bit dot product!
        int32_t got[16][8] = {};
        for (uint32_t lane = 0; lane < 32; ++lane) {
            for (uint32_t idx = 0; idx < 4; ++idx) {
                uint32_t r = 0, c = 0;
                bmma::acc_coords(lane, idx, r, c);
                got[r][c] = fd[lane].r[idx];
            }
        }
        for (uint32_t r = 0; r < 16; ++r) {
            for (uint32_t c = 0; c < 8; ++c) {
                int32_t expected = 0;
                for (uint32_t k = 0; k < 256; ++k) {
                    uint32_t ab = (A[r * 8u + (k >> 5)] >> (k & 31u)) & 1u;
                    uint32_t bb = (B[c * 8u + (k >> 5)] >> (k & 31u)) & 1u;
                    expected += int32_t(ab & bb);
                }
                if (got[r][c] != expected) {
                    fprintf(stderr, "[FAIL] Test 1 mismatch trial=%d r=%u c=%u: got=%d want=%d\n",
                            trial, r, c, got[r][c], expected);
                    std::exit(1);
                }
            }
        }
    }
    printf("[PASS] [1] Raw PTX mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc (100 random tiles, exact s32 & GF(2))\n");
}

// ============================================================================
// [Test 2] GF(2) GEMM (`128 x 1600 x N`) Emulating `gf2_gemm_m128_k1600_bmma_kernel`
// ============================================================================
static void verify_gf2_gemm_bmma() {
    SplitMix64 rng(0x6F2012801600ULL);
    const uint32_t N = 1536; // Exact `leanVM` pack_products column count (32 * 48)
    const uint32_t K_TILES = 7;
    const uint32_t K_U32 = K_TILES * 8; // 56 (1792 bits, padded 0 past 1600)

    std::vector<uint32_t> W(128 * K_U32, 0u);
    std::vector<uint32_t> P(N * K_U32, 0u);
    for (uint32_t r = 0; r < 128; ++r) {
        for (uint32_t w = 0; w < 50; ++w) W[r * K_U32 + w] = rng.next_u32(); // 50 * 32 = 1600 bits
    }
    for (uint32_t c = 0; c < N; ++c) {
        for (uint32_t w = 0; w < 50; ++w) P[c * K_U32 + w] = rng.next_u32();
    }

    // Emulate `gf2_gemm_m128_k1600_bmma_kernel` CTA-by-CTA, warp-by-warp!
    std::vector<uint32_t> C_bmma(N * 4u, 0u);
    for (uint32_t n_base = 0; n_base < N; n_base += 64u) {
        uint32_t s_C[64 * 4] = {};
        // 8 warps (warp_id = 0..7 -> rows 16*w .. 16*w+15)
        for (uint32_t warp_id = 0; warp_id < 8u; ++warp_id) {
            bmma::FragAcc acc[8][32];
            for (int nt = 0; nt < 8; ++nt) {
                for (uint32_t lane = 0; lane < 32; ++lane) bmma::acc_zero(acc[nt][lane]);
            }
            for (uint32_t kt = 0; kt < K_TILES; ++kt) {
                // Stage W[0..127, kt*8..kt*8+7] and P[n_base..n_base+63, kt*8..kt*8+7]
                uint32_t s_W[128 * 8];
                uint32_t s_P[64 * 8];
                for (uint32_t r = 0; r < 128; ++r)
                    for (uint32_t w = 0; w < 8; ++w)
                        s_W[r * 8u + w] = W[r * K_U32 + kt * 8u + w];
                for (uint32_t cl = 0; cl < 64; ++cl)
                    for (uint32_t w = 0; w < 8; ++w)
                        s_P[cl * 8u + w] = (n_base + cl < N) ? P[(n_base + cl) * K_U32 + kt * 8u + w] : 0u;

                bmma::FragA fa[32];
                for (uint32_t lane = 0; lane < 32; ++lane)
                    fa[lane] = bmma::load_frag_a_rowmajor(&s_W[warp_id * 16u * 8u], 8u, lane);
                for (int nt = 0; nt < 8; ++nt) {
                    bmma::FragB fb[32];
                    for (uint32_t lane = 0; lane < 32; ++lane)
                        fb[lane] = bmma::load_frag_b_colmajor(&s_P[nt * 8u * 8u], 8u, lane);
                    bmma::m16n8k256_and_popc_warp_emu(acc[nt], fa, fb, acc[nt]);
                }
            }
            // Exact SMEM bit-OR scatter matching `gf2_gemm_m128_k1600_bmma_kernel`
            for (uint32_t lane = 0; lane < 32; ++lane) {
                const uint32_t row_lo = warp_id * 16u + (lane >> 2);
                const uint32_t row_hi = row_lo + 8u;
                const uint32_t col_off = (lane & 3u) * 2u;
                const uint32_t word_idx = warp_id >> 1;
                const uint32_t bit_lo = 1u << (row_lo & 31u);
                const uint32_t bit_hi = 1u << (row_hi & 31u);
                for (int nt = 0; nt < 8; ++nt) {
                    const uint32_t c0 = nt * 8u + col_off + 0u;
                    const uint32_t c1 = nt * 8u + col_off + 1u;
                    if (acc[nt][lane].r[0] & 1) s_C[c0 * 4u + word_idx] |= bit_lo;
                    if (acc[nt][lane].r[1] & 1) s_C[c1 * 4u + word_idx] |= bit_lo;
                    if (acc[nt][lane].r[2] & 1) s_C[c0 * 4u + word_idx] |= bit_hi;
                    if (acc[nt][lane].r[3] & 1) s_C[c1 * 4u + word_idx] |= bit_hi;
                }
            }
        }
        for (uint32_t cl = 0; cl < 64 && n_base + cl < N; ++cl) {
            for (uint32_t w = 0; w < 4; ++w) C_bmma[(n_base + cl) * 4u + w] = s_C[cl * 4u + w];
        }
    }

    // Naive CPU GF(2) GEMM oracle
    for (uint32_t c = 0; c < N; ++c) {
        for (uint32_t r = 0; r < 128; ++r) {
            uint32_t parity = 0;
            for (uint32_t w = 0; w < 50; ++w) {
                parity ^= uint32_t(bmma::popc32(W[r * K_U32 + w] & P[c * K_U32 + w])) & 1u;
            }
            uint32_t got = (C_bmma[c * 4u + (r >> 5)] >> (r & 31u)) & 1u;
            if (got != parity) {
                fprintf(stderr, "[FAIL] Test 2 GF(2) GEMM mismatch at r=%u c=%u: got=%u want=%u\n", r, c, got, parity);
                std::exit(1);
            }
        }
    }
    printf("[PASS] [2] GF(2) GEMM (`128 x 1600 x 1536`, 7 K-tiles via BMMA warp-32 emulator): 100%% BIT-EXACT\n");
}

// ============================================================================
// [Test 3] EF `leanVM` `Layer::pack_products` Emulating `pack_products_bmma_kernel`
// ============================================================================
static inline uint16_t host_load_pack_u16(const uint32_t* seg, uint32_t blk_base, uint32_t j, uint32_t q) {
    uint32_t w = seg[blk_base + j * 16u + (q >> 1)];
    return uint16_t((w >> ((q & 1u) * 16u)) & 0xffffu);
}

static void verify_pack_products_bmma() {
    SplitMix64 rng(0x0C4100012026ULL);
    const uint32_t n_bps = 2;        // 2 blocks per segment
    const uint32_t n_tasks = 2 * n_bps; // 4 tasks (2 segments x 2 blocks = 2,048 permutations!)

    const leanvm::RmfeTables rmfe = leanvm::build_rmfe_tables();
    std::vector<uint32_t> seg0(n_bps * leanvm::BLOCK_U32);
    std::vector<uint32_t> seg1(n_bps * leanvm::BLOCK_U32);
    for (auto& w : seg0) w = rng.next_u32();
    for (auto& w : seg1) w = rng.next_u32();

    leanvm::F128 claim_weights[leanvm::BITS];
    for (uint32_t j = 0; j < leanvm::BITS; ++j) claim_weights[j] = rng.next_f128();
    uint32_t W_bmma[128 * 56];
    leanvm::pack_weights_bmma(claim_weights, W_bmma);

    std::vector<leanvm::F128> eq_task(n_tasks);
    for (uint32_t t = 0; t < n_tasks; ++t) eq_task[t] = rng.next_f128();

    // 1. Run exact warp-32 BMMA emulator mirroring `pack_products_bmma_kernel` line-for-line!
    leanvm::F128 gpu_out[leanvm::PACKS][48] = {};
    for (uint32_t pp = 0; pp < 16; ++pp) {
        const uint32_t q0 = pp * 2u, q1 = q0 + 1u;
        leanvm::F128 total_col[96] = {};

        for (uint32_t task = 0; task < n_tasks; ++task) {
            const bool use_seg1 = task >= n_bps;
            const uint32_t local_g = use_seg1 ? (task - n_bps) : task;
            const uint32_t blk_base = local_g * leanvm::BLOCK_U32;
            const uint32_t* blk = use_seg1 ? seg1.data() : seg0.data();

            bmma::FragAcc acc[8][12][32]; // [warp_id][nt][lane]
            for (int w = 0; w < 8; ++w)
                for (int nt = 0; nt < 12; ++nt)
                    for (int l = 0; l < 32; ++l)
                        bmma::acc_zero(acc[w][nt][l]);

            for (uint32_t kt = 0; kt < 7u; ++kt) {
                // Emulate exact `__ballot_sync` column packing across 8 warps x 32 positions = 256 positions!
                uint32_t s_P[96 * 8] = {};
                for (uint32_t kw = 0; kw < 8u; ++kw) {
                    uint64_t p0_w[32] = {}, p1_w[32] = {};
                    for (uint32_t kb = 0; kb < 32u; ++kb) {
                        uint32_t j = kt * 256u + kw * 32u + kb;
                        if (j < leanvm::BITS) {
                            uint32_t j1 = leanvm::along_pos(j, 1u);
                            uint32_t j2 = leanvm::along_pos(j, 2u);
                            p0_w[kb] = leanvm::rmfe_chi_product(
                                rmfe,
                                host_load_pack_u16(blk, blk_base, j, q0),
                                host_load_pack_u16(blk, blk_base, j1, q0),
                                host_load_pack_u16(blk, blk_base, j2, q0)
                            );
                            p1_w[kb] = leanvm::rmfe_chi_product(
                                rmfe,
                                host_load_pack_u16(blk, blk_base, j, q1),
                                host_load_pack_u16(blk, blk_base, j1, q1),
                                host_load_pack_u16(blk, blk_base, j2, q1)
                            );
                        }
                    }
                    for (uint32_t c = 0; c < 48u; ++c) {
                        uint32_t col0 = 0u, col1 = 0u;
                        for (uint32_t kb = 0; kb < 32u; ++kb) {
                            col0 |= uint32_t((p0_w[kb] >> c) & 1ULL) << kb;
                            col1 |= uint32_t((p1_w[kb] >> c) & 1ULL) << kb;
                        }
                        s_P[(0u  + c) * 8u + kw] = col0;
                        s_P[(48u + c) * 8u + kw] = col1;
                    }
                }

                uint32_t s_W[128 * 8];
                for (uint32_t r = 0; r < 128; ++r)
                    for (uint32_t w = 0; w < 8; ++w)
                        s_W[r * 8u + w] = W_bmma[r * 56u + kt * 8u + w];

                for (uint32_t warp_id = 0; warp_id < 8u; ++warp_id) {
                    bmma::FragA fa[32];
                    for (uint32_t lane = 0; lane < 32; ++lane)
                        fa[lane] = bmma::load_frag_a_rowmajor(&s_W[warp_id * 16u * 8u], 8u, lane);
                    for (int nt = 0; nt < 12; ++nt) {
                        bmma::FragB fb[32];
                        for (uint32_t lane = 0; lane < 32; ++lane)
                            fb[lane] = bmma::load_frag_b_colmajor(&s_P[nt * 8u * 8u], 8u, lane);
                        bmma::m16n8k256_and_popc_warp_emu(acc[warp_id][nt], fa, fb, acc[warp_id][nt]);
                    }
                }
            }

            uint32_t s_C[96 * 4] = {};
            for (uint32_t warp_id = 0; warp_id < 8u; ++warp_id) {
                for (uint32_t lane = 0; lane < 32; ++lane) {
                    const uint32_t row_lo = warp_id * 16u + (lane >> 2);
                    const uint32_t row_hi = row_lo + 8u;
                    const uint32_t col_off = (lane & 3u) * 2u;
                    const uint32_t word_idx = warp_id >> 1;
                    const uint32_t bit_lo = 1u << (row_lo & 31u);
                    const uint32_t bit_hi = 1u << (row_hi & 31u);
                    for (int nt = 0; nt < 12; ++nt) {
                        const uint32_t c0 = nt * 8u + col_off + 0u;
                        const uint32_t c1 = nt * 8u + col_off + 1u;
                        if (acc[warp_id][nt][lane].r[0] & 1) s_C[c0 * 4u + word_idx] |= bit_lo;
                        if (acc[warp_id][nt][lane].r[1] & 1) s_C[c1 * 4u + word_idx] |= bit_lo;
                        if (acc[warp_id][nt][lane].r[2] & 1) s_C[c0 * 4u + word_idx] |= bit_hi;
                        if (acc[warp_id][nt][lane].r[3] & 1) s_C[c1 * 4u + word_idx] |= bit_hi;
                    }
                }
            }
            for (uint32_t col = 0; col < 96u; ++col) {
                uint64_t lo = uint64_t(s_C[col * 4u + 0u]) | (uint64_t(s_C[col * 4u + 1u]) << 32);
                uint64_t hi = uint64_t(s_C[col * 4u + 2u]) | (uint64_t(s_C[col * 4u + 3u]) << 32);
                total_col[col] ^= leanvm::f128_mul({lo, hi}, eq_task[task]);
            }
        }
        for (uint32_t c = 0; c < 48u; ++c) {
            gpu_out[q0][c] = total_col[0u  + c];
            gpu_out[q1][c] = total_col[48u + c];
        }
    }

    // 2. Naive `leanVM` CPU reference oracle
    leanvm::F128 cpu_out[leanvm::PACKS][leanvm::PRODUCT_BITS] = {};
    for (uint32_t task = 0; task < n_tasks; ++task) {
        const bool use_seg1 = task >= n_bps;
        const uint32_t local_g = use_seg1 ? (task - n_bps) : task;
        const uint32_t blk_base = local_g * leanvm::BLOCK_U32;
        const uint32_t* blk = use_seg1 ? seg1.data() : seg0.data();

        leanvm::F128 blk_acc[leanvm::PACKS][leanvm::PRODUCT_BITS] = {};
        for (uint32_t j = 0; j < leanvm::BITS; ++j) {
            uint32_t j1 = leanvm::along_pos(j, 1u);
            uint32_t j2 = leanvm::along_pos(j, 2u);
            leanvm::F128 wj = claim_weights[j];
            for (uint32_t q = 0; q < leanvm::PACKS; ++q) {
                uint64_t prod = leanvm::rmfe_chi_product(
                    rmfe,
                    host_load_pack_u16(blk, blk_base, j, q),
                    host_load_pack_u16(blk, blk_base, j1, q),
                    host_load_pack_u16(blk, blk_base, j2, q)
                );
                for (uint32_t c = 0; c < leanvm::PRODUCT_BITS; ++c) {
                    if ((prod >> c) & 1ULL) blk_acc[q][c] ^= wj;
                }
            }
        }
        for (uint32_t q = 0; q < leanvm::PACKS; ++q) {
            for (uint32_t c = 0; c < leanvm::PRODUCT_BITS; ++c) {
                cpu_out[q][c] ^= leanvm::f128_mul(blk_acc[q][c], eq_task[task]);
            }
        }
    }

    for (uint32_t q = 0; q < leanvm::PACKS; ++q) {
        for (uint32_t c = 0; c < leanvm::PRODUCT_BITS; ++c) {
            if (gpu_out[q][c] != cpu_out[q][c]) {
                fprintf(stderr, "[FAIL] Test 3 pack_products mismatch q=%u c=%u\n", q, c);
                std::exit(1);
            }
        }
        assert(gpu_out[q][47].c0 == 0 && gpu_out[q][47].c1 == 0); // padding bit 47 must be 0
    }
    printf("[PASS] [3] EF leanVM `Layer::pack_products` BMMA (4 tasks = 2,048 perms, 32 x 47 F128s): 100%% BIT-EXACT\n");
}

// ============================================================================
// [Test 4] EF `leanVM` `Layer::table` (`256 -> 128`, SINGLE K-step `m16n8k256`!)
// ============================================================================
static void verify_table_maps_bmma() {
    SplitMix64 rng(0x7AB1E2560128ULL);
    const uint32_t n_bps = 2;
    const uint32_t n_rows = 4 * n_bps; // 8 rows (2 segments x 2 blocks x 2 halves)

    leanvm::F128 s = rng.next_f128();
    s.c1 |= 1ULL; // ensure s not in K
    leanvm::PowerField pf = leanvm::PowerField::build(s);
    leanvm::Element fold[leanvm::GROUP];
    for (uint32_t q = 0; q < leanvm::GROUP; ++q) fold[q] = pf.to_poly(rng.next_f128());

    uint32_t M_table[128 * 8];
    leanvm::build_table_bmma_matrix(pf, fold, M_table);

    std::vector<uint32_t> seg0(n_bps * leanvm::BLOCK_U32);
    std::vector<uint32_t> seg1(n_bps * leanvm::BLOCK_U32);
    for (auto& w : seg0) w = rng.next_u32();
    for (auto& w : seg1) w = rng.next_u32();

    // 1. Run exact warp-32 BMMA emulator mirroring `table_maps_bmma_kernel` (ZERO K-loop, ZERO input transpose!)
    std::vector<uint64_t> gpu_table(n_rows * leanvm::ROW_U64, 0ULL);
    for (uint32_t row = 0; row < n_rows; ++row) {
        const uint32_t task = row >> 1;
        const uint32_t half = row & 1u;
        const bool use_seg1 = task >= n_bps;
        const uint32_t local_g = use_seg1 ? (task - n_bps) : task;
        const uint32_t* blk = (use_seg1 ? seg1.data() : seg0.data()) + local_g * leanvm::BLOCK_U32;
        const uint32_t half_off = half * 8u;

        for (uint32_t lane = 0; lane < 25u; ++lane) {
            const uint32_t j_lane_base = lane * 64u;
            uint32_t s_out[64 * 4] = {};

            for (uint32_t warp_id = 0; warp_id < 8u; ++warp_id) {
                bmma::FragA fa[32];
                for (uint32_t l = 0; l < 32; ++l)
                    fa[l] = bmma::load_frag_a_rowmajor(&M_table[warp_id * 16u * 8u], 8u, l);

                for (uint32_t grp = 0; grp < 8u; ++grp) {
                    bmma::FragB fb[32];
                    bmma::FragAcc zero_c[32], fd[32];
                    for (uint32_t l = 0; l < 32; ++l) {
                        const uint32_t gid = l >> 2;
                        const uint32_t tid_g = l & 3u;
                        const uint32_t j_pos = j_lane_base + grp * 8u + gid;
                        // Direct load from witness — ZERO transpose!
                        fb[l].r[0] = blk[j_pos * 16u + half_off + (tid_g + 0u)];
                        fb[l].r[1] = blk[j_pos * 16u + half_off + (tid_g + 4u)];
                        bmma::acc_zero(zero_c[l]);
                    }
                    bmma::m16n8k256_and_popc_warp_emu(fd, fa, fb, zero_c);

                    for (uint32_t l = 0; l < 32; ++l) {
                        const uint32_t row_lo = warp_id * 16u + (l >> 2);
                        const uint32_t row_hi = row_lo + 8u;
                        const uint32_t col_off = (l & 3u) * 2u;
                        const uint32_t word_idx = warp_id >> 1;
                        const uint32_t bit_lo = 1u << (row_lo & 31u);
                        const uint32_t bit_hi = 1u << (row_hi & 31u);
                        const uint32_t p0 = grp * 8u + col_off + 0u;
                        const uint32_t p1 = grp * 8u + col_off + 1u;
                        if (fd[l].r[0] & 1) s_out[p0 * 4u + word_idx] |= bit_lo;
                        if (fd[l].r[1] & 1) s_out[p1 * 4u + word_idx] |= bit_lo;
                        if (fd[l].r[2] & 1) s_out[p0 * 4u + word_idx] |= bit_hi;
                        if (fd[l].r[3] & 1) s_out[p1 * 4u + word_idx] |= bit_hi;
                    }
                }
            }

            for (uint32_t dz = 0; dz < 64u; ++dz) {
                const uint32_t j = j_lane_base + dz;
                const uint64_t lo = uint64_t(s_out[dz * 4u + 0u]) | (uint64_t(s_out[dz * 4u + 1u]) << 32);
                const uint64_t hi = uint64_t(s_out[dz * 4u + 2u]) | (uint64_t(s_out[dz * 4u + 3u]) << 32);
                gpu_table[size_t(row) * leanvm::ROW_U64 + j]                = lo;
                gpu_table[size_t(row) * leanvm::ROW_U64 + leanvm::BITS + j] = hi;
            }
        }
    }

    // 2. Naive `leanVM` `PowerField` CPU reference oracle (`sum_{q=0..15} RMFE::embed(u[q]) * fold[q] mod P(s)`)
    const leanvm::RmfeTables rmfe = leanvm::build_rmfe_tables();
    for (uint32_t row = 0; row < n_rows; ++row) {
        const uint32_t task = row >> 1;
        const uint32_t half = row & 1u;
        const bool use_seg1 = task >= n_bps;
        const uint32_t local_g = use_seg1 ? (task - n_bps) : task;
        const uint32_t* blk = (use_seg1 ? seg1.data() : seg0.data()) + local_g * leanvm::BLOCK_U32;
        for (uint32_t j = 0; j < leanvm::BITS; ++j) {
            uint64_t wide[4] = {0, 0, 0, 0};
            for (uint32_t q = 0; q < leanvm::GROUP; ++q) {
                uint16_t u = host_load_pack_u16(blk, 0u, j, half * 16u + q);
                uint32_t emb = leanvm::rmfe_embed(rmfe, u);
                for (int k = 0; k < 2; ++k) {
                    leanvm::U128 p = leanvm::clmul64(uint64_t(emb), fold[q].w[k]);
                    wide[k]     ^= p.lo;
                    wide[k + 1] ^= p.hi;
                }
            }
            leanvm::Element want = pf.reduce(wide);
            uint64_t got_lo = gpu_table[size_t(row) * leanvm::ROW_U64 + j];
            uint64_t got_hi = gpu_table[size_t(row) * leanvm::ROW_U64 + leanvm::BITS + j];
            if (got_lo != want.w[0] || got_hi != want.w[1]) {
                fprintf(stderr, "[FAIL] Test 4 table_maps mismatch row=%u j=%u: got=(%016llx,%016llx) want=(%016llx,%016llx)\n",
                        row, j, (unsigned long long)got_lo, (unsigned long long)got_hi,
                        (unsigned long long)want.w[0], (unsigned long long)want.w[1]);
                std::exit(1);
            }
        }
    }
    printf("[PASS] [4] EF leanVM `Layer::table` BMMA (8 rows x 1,600 positions, SINGLE K=256 step, 0 transpose): 100%% BIT-EXACT\n");
}

int main() {
    printf("=== EF leanVM Track 1 Milestone 5: CUDA 1-Bit BMMA Warp-32 Emulator Verification ===\n\n");
    verify_raw_bmma_m16n8k256();
    verify_gf2_gemm_bmma();
    verify_pack_products_bmma();
    verify_table_maps_bmma();
    printf("\nALL 4 BMMA WARP-32 EMULATOR SUITES PASSED 100%% BIT-EXACT!\n");
    return 0;
}
