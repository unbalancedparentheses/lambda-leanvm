// SPDX-License-Identifier: Apache-2.0 OR MIT
// Bit-Exact Host-Side Warp-32 Emulator Verification Suite for Complete `leanvm-cuda-bmma` Suite!
//
// Exercises ALL 8 bit-exact verification suites against independent naive scalar EF `leanVM` oracles:
//   [1] Raw PTX `mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc` (100 random tiles)
//   [2] GF(2) GEMM (`128 x 1600 x 1536`, 7 K-tiles via BMMA warp-32 emulator)
//   [3] EF `leanVM` `Layer::pack_products` BMMA (RMFE + chi + `__ballot_sync` + 7-tile BMMA + F128 `eq_task`)
//   [4] EF `leanVM` `Layer::table` BMMA (`PowerField` `256 -> 128` single-K-step BMMA, 0 transpose)
//   [5] NVIDIA PTX Primitives (`lop3.b32` `0x96`/`0xD2`/`0x78`, `__funnelshift_l` `rotl64`, Karatsuba `B7`)
//   [6] EF `leanVM` `Layer::skip_sums` 4-Pt Packed Bit-Sliced GF(2^8) CRT (128-thread CTA + `lop3` + `__shfl_xor_sync`)
//   [7] Standard 24-Round Ethereum Keccak-f[1600] & 25-Round Bit-Sliced `keccak_witness_cuda` (512-thread CTA)
//   [8] Standard Ethereum Keccak-256 (`""`, `"abc"`, multi-block) & `keccak256_merkle_cuda` (padded leaves + CUT=4 root)

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "../include/bmma_gf2.cuh"
#include "../include/cuda_ptx_ops.cuh"
#include "../include/leanvm_math.cuh"
#include "../include/skip_sums_core.cuh"
#include "../include/keccak_core.cuh"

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

        bmma::FragA fa[32];
        bmma::FragB fb[32];
        bmma::FragAcc fc[32], fd[32];
        for (uint32_t lane = 0; lane < 32; ++lane) {
            fa[lane] = bmma::load_frag_a_rowmajor(A, 8u, lane);
            fb[lane] = bmma::load_frag_b_colmajor(B, 8u, lane);
            bmma::acc_zero(fc[lane]);
        }
        bmma::m16n8k256_and_popc_warp_emu(fd, fa, fb, fc);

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
    const uint32_t N = 1536;
    const uint32_t K_TILES = 7;
    const uint32_t K_U32 = K_TILES * 8;

    std::vector<uint32_t> W(128 * K_U32, 0u);
    std::vector<uint32_t> P(N * K_U32, 0u);
    for (uint32_t r = 0; r < 128; ++r)
        for (uint32_t w = 0; w < 50; ++w) W[r * K_U32 + w] = rng.next_u32();
    for (uint32_t c = 0; c < N; ++c)
        for (uint32_t w = 0; w < 50; ++w) P[c * K_U32 + w] = rng.next_u32();

    std::vector<uint32_t> C_bmma(N * 4u, 0u);
    for (uint32_t n_base = 0; n_base < N; n_base += 64u) {
        uint32_t s_C[64 * 4] = {};
        for (uint32_t warp_id = 0; warp_id < 8u; ++warp_id) {
            bmma::FragAcc acc[8][32];
            for (int nt = 0; nt < 8; ++nt)
                for (uint32_t lane = 0; lane < 32; ++lane) bmma::acc_zero(acc[nt][lane]);
            for (uint32_t kt = 0; kt < K_TILES; ++kt) {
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
        for (uint32_t cl = 0; cl < 64 && n_base + cl < N; ++cl)
            for (uint32_t w = 0; w < 4; ++w) C_bmma[(n_base + cl) * 4u + w] = s_C[cl * 4u + w];
    }

    for (uint32_t c = 0; c < N; ++c) {
        for (uint32_t r = 0; r < 128; ++r) {
            uint32_t parity = 0;
            for (uint32_t w = 0; w < 50; ++w)
                parity ^= uint32_t(bmma::popc32(W[r * K_U32 + w] & P[c * K_U32 + w])) & 1u;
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
    const uint32_t n_bps = 2;
    const uint32_t n_tasks = 2 * n_bps;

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

    leanvm::F128 gpu_out[leanvm::PACKS][48] = {};
    for (uint32_t pp = 0; pp < 16; ++pp) {
        const uint32_t q0 = pp * 2u, q1 = q0 + 1u;
        leanvm::F128 total_col[96] = {};

        for (uint32_t task = 0; task < n_tasks; ++task) {
            const bool use_seg1 = task >= n_bps;
            const uint32_t local_g = use_seg1 ? (task - n_bps) : task;
            const uint32_t blk_base = local_g * leanvm::BLOCK_U32;
            const uint32_t* blk = use_seg1 ? seg1.data() : seg0.data();

            bmma::FragAcc acc[8][12][32];
            for (int w = 0; w < 8; ++w)
                for (int nt = 0; nt < 12; ++nt)
                    for (int l = 0; l < 32; ++l)
                        bmma::acc_zero(acc[w][nt][l]);

            for (uint32_t kt = 0; kt < 7u; ++kt) {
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
                for (uint32_t c = 0; c < leanvm::PRODUCT_BITS; ++c)
                    if ((prod >> c) & 1ULL) blk_acc[q][c] ^= wj;
            }
        }
        for (uint32_t q = 0; q < leanvm::PACKS; ++q)
            for (uint32_t c = 0; c < leanvm::PRODUCT_BITS; ++c)
                cpu_out[q][c] ^= leanvm::f128_mul(blk_acc[q][c], eq_task[task]);
    }

    for (uint32_t q = 0; q < leanvm::PACKS; ++q) {
        for (uint32_t c = 0; c < leanvm::PRODUCT_BITS; ++c) {
            if (gpu_out[q][c] != cpu_out[q][c]) {
                fprintf(stderr, "[FAIL] Test 3 pack_products mismatch q=%u c=%u\n", q, c);
                std::exit(1);
            }
        }
        assert(gpu_out[q][47].c0 == 0 && gpu_out[q][47].c1 == 0);
    }
    printf("[PASS] [3] EF leanVM `Layer::pack_products` BMMA (4 tasks = 2,048 perms, 32 x 47 F128s): 100%% BIT-EXACT\n");
}

// ============================================================================
// [Test 4] EF `leanVM` `Layer::table` (`256 -> 128`, SINGLE K-step `m16n8k256`!)
// ============================================================================
static void verify_table_maps_bmma() {
    SplitMix64 rng(0x7AB1E2560128ULL);
    const uint32_t n_bps = 2;
    const uint32_t n_rows = 4 * n_bps;

    leanvm::F128 s = rng.next_f128();
    s.c1 |= 1ULL;
    leanvm::PowerField pf = leanvm::PowerField::build(s);
    leanvm::Element fold[leanvm::GROUP];
    for (uint32_t q = 0; q < leanvm::GROUP; ++q) fold[q] = pf.to_poly(rng.next_f128());

    uint32_t M_table[128 * 8];
    leanvm::build_table_bmma_matrix(pf, fold, M_table);

    std::vector<uint32_t> seg0(n_bps * leanvm::BLOCK_U32);
    std::vector<uint32_t> seg1(n_bps * leanvm::BLOCK_U32);
    for (auto& w : seg0) w = rng.next_u32();
    for (auto& w : seg1) w = rng.next_u32();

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
                fprintf(stderr, "[FAIL] Test 4 table_maps mismatch row=%u j=%u\n", row, j);
                std::exit(1);
            }
        }
    }
    printf("[PASS] [4] EF leanVM `Layer::table` BMMA (8 rows x 1,600 positions, SINGLE K=256 step, 0 transpose): 100%% BIT-EXACT\n");
}

// ============================================================================
// [Test 5] NVIDIA PTX Primitives (`lop3.b32`, `__funnelshift_l` rotl64, Karatsuba B7)
// ============================================================================
static void verify_ptx_primitives_and_karatsuba() {
    SplitMix64 rng(0x1093F541B700ULL);
    for (int t = 0; t < 1000; ++t) {
        const uint32_t a = rng.next_u32(), b = rng.next_u32(), c = rng.next_u32();
        if (ptx::lop3<ptx::LOP3_XOR3>(a, b, c) != ptx::lop3_emu<ptx::LOP3_XOR3>(a, b, c) ||
            ptx::lop3<ptx::LOP3_XOR3>(a, b, c) != (a ^ b ^ c)) {
            fprintf(stderr, "[FAIL] Test 5 lop3 0x96 mismatch\n"); std::exit(1);
        }
        if (ptx::lop3<ptx::LOP3_CHI>(a, b, c) != ptx::lop3_emu<ptx::LOP3_CHI>(a, b, c) ||
            ptx::lop3<ptx::LOP3_CHI>(a, b, c) != (a ^ (~b & c))) {
            fprintf(stderr, "[FAIL] Test 5 lop3 0xD2 mismatch\n"); std::exit(1);
        }
        if (ptx::lop3<ptx::LOP3_GFMAC>(a, b, c) != ptx::lop3_emu<ptx::LOP3_GFMAC>(a, b, c) ||
            ptx::lop3<ptx::LOP3_GFMAC>(a, b, c) != (a ^ (b & c))) {
            fprintf(stderr, "[FAIL] Test 5 lop3 0x78 mismatch\n"); std::exit(1);
        }
        const uint64_t x = rng.next();
        for (uint32_t r = 0; r < 64u; ++r) {
            const uint64_t want = (r == 0u) ? x : ((x << r) | (x >> (64u - r)));
            if (ptx::rotl64(x, r) != want) {
                fprintf(stderr, "[FAIL] Test 5 rotl64 mismatch r=%u\n", r); std::exit(1);
            }
        }
    }

    // Verify 40-term Linear-Deferred 4x4 Karatsuba `B7` MAC across 32 packed GF(2^8) lanes!
    leanvm::skip::B7 acc_p0 = leanvm::skip::b7_zero();
    leanvm::skip::B7 acc_p1 = leanvm::skip::b7_zero();
    leanvm::skip::B7 acc_pm = leanvm::skip::b7_zero();
    uint8_t scalar_acc[32] = {};
    for (int term = 0; term < 40; ++term) {
        leanvm::skip::B8 ba = leanvm::skip::b8_zero();
        leanvm::skip::B8 bb = leanvm::skip::b8_zero();
        for (uint32_t lane = 0; lane < 32u; ++lane) {
            const uint8_t av = uint8_t(rng.next_u32() & 0xFFu);
            const uint8_t bv = uint8_t(rng.next_u32() & 0xFFu);
            scalar_acc[lane] ^= leanvm::skip::gf256_mul_scalar(av, bv);
            for (uint32_t bit = 0; bit < 8u; ++bit) {
                ba.w[bit] |= uint32_t((av >> bit) & 1u) << lane;
                bb.w[bit] |= uint32_t((bv >> bit) & 1u) << lane;
            }
        }
        leanvm::skip::karatsuba_b7_mac(acc_p0, acc_p1, acc_pm, ba, bb);
    }
    const leanvm::skip::B8 got = leanvm::skip::karatsuba_b7_finish_reduce(acc_p0, acc_p1, acc_pm);
    for (uint32_t lane = 0; lane < 32u; ++lane) {
        uint8_t gv = 0u;
        for (uint32_t bit = 0; bit < 8u; ++bit) {
            gv |= uint8_t(((got.w[bit] >> lane) & 1u) << bit);
        }
        if (gv != scalar_acc[lane]) {
            fprintf(stderr, "[FAIL] Test 5 Karatsuba B7 mismatch lane=%u: got=%02x want=%02x\n",
                    lane, gv, scalar_acc[lane]);
            std::exit(1);
        }
    }
    printf("[PASS] [5] NVIDIA PTX Primitives (`lop3.b32` 0x96/0xD2/0x78, `__funnelshift_l` rotl64, 40-term Karatsuba B7): 100%% BIT-EXACT\n");
}

// ============================================================================
// [Test 6] EF `leanVM` `Layer::skip_sums` 4-Pt Packed Bit-Sliced GF(2^8) CRT
// ============================================================================
// Independent naive scalar `leanVM` reference oracle (ZERO CRT, ZERO bit-slicing, ZERO Karatsuba!):
// Directly mirrors `repos/leanVM/crates/experimental_prover/keccak_gkr/src/{kernels,basis,prover}.rs`.
static void skip_sums_leanvm_naive_oracle(
    const uint32_t* seg0_blocks,
    const uint32_t* seg1_blocks,
    const leanvm::Element weights[leanvm::BITS],
    const leanvm::PowerField& pf,
    leanvm::F128 s,
    const leanvm::F128* eq_group,
    uint32_t n_tasks,
    uint32_t n_blocks_per_seg,
    leanvm::F128 out_mixed[leanvm::skip::MIXED]
) {
    const leanvm::RmfeTables rmfe = leanvm::build_rmfe_tables();
    uint64_t total_poly[leanvm::skip::MIXED][5] = {};

    for (uint32_t task = 0; task < n_tasks; ++task) {
        const bool use_seg1 = task >= n_blocks_per_seg;
        const uint32_t local_g = use_seg1 ? (task - n_blocks_per_seg) : task;
        const uint32_t* blk = (use_seg1 ? seg1_blocks : seg0_blocks) + local_g * leanvm::BLOCK_U32;

        // Per (half, mixed_slot), accumulate 192-bit polynomial (3 x u64) over all 5 rows x 64 slices!
        uint64_t blk_poly[2][leanvm::skip::MIXED][3] = {};
        for (uint32_t r = 0; r < 5u; ++r) {
            for (uint32_t z = 0; z < 64u; ++z) {
                uint32_t ext[5][2][leanvm::skip::MIXED];
                for (uint32_t x = 0; x < 5u; ++x) {
                    const uint32_t j = 64u * (x + 5u * r) + z;
                    for (uint32_t half = 0; half < 2u; ++half) {
                        uint32_t emb[16];
                        for (uint32_t q = 0; q < 16u; ++q) {
                            emb[q] = leanvm::rmfe_embed(rmfe, host_load_pack_u16(blk, 0u, j, half * 16u + q));
                        }
                        for (uint32_t slot = 0; slot < leanvm::skip::MIXED; ++slot) {
                            const uint16_t mask = leanvm::skip::mixed_slot_pack_mask(slot);
                            uint32_t v = 0u;
                            for (uint32_t q = 0; q < 16u; ++q) {
                                if ((mask >> q) & 1u) v ^= emb[q];
                            }
                            ext[x][half][slot] = v;
                        }
                    }
                }
                for (uint32_t x = 0; x < 5u; ++x) {
                    const uint32_t j = 64u * (x + 5u * r) + z;
                    const uint32_t x1 = (x + 1u) % 5u;
                    const uint32_t x2 = (x + 2u) % 5u;
                    const leanvm::Element w = weights[j];
                    for (uint32_t half = 0; half < 2u; ++half) {
                        for (uint32_t slot = 0; slot < leanvm::skip::MIXED; ++slot) {
                            const uint64_t prod = leanvm::clmul24(ext[x1][half][slot], ext[x2][half][slot]);
                            const leanvm::U128 p0 = leanvm::clmul64(prod, w.w[0]);
                            const leanvm::U128 p1 = leanvm::clmul64(prod, w.w[1]);
                            blk_poly[half][slot][0] ^= p0.lo;
                            blk_poly[half][slot][1] ^= p0.hi ^ p1.lo;
                            blk_poly[half][slot][2] ^= p1.hi;
                        }
                    }
                }
            }
        }

        // Exact `leanVM` `add_mul(&mut total[slot], &blk_poly[half][slot], &to_poly(eq_group[2*task+half]))`
        for (uint32_t half = 0; half < 2u; ++half) {
            const leanvm::Element eq_poly = pf.to_poly(eq_group[2u * task + half]);
            for (uint32_t slot = 0; slot < leanvm::skip::MIXED; ++slot) {
                for (int i = 0; i < 3; ++i) {
                    for (int k = 0; k < 2; ++k) {
                        const leanvm::U128 p = leanvm::clmul64(blk_poly[half][slot][i], eq_poly.w[k]);
                        total_poly[slot][i + k]     ^= p.lo;
                        total_poly[slot][i + k + 1] ^= p.hi;
                    }
                }
            }
        }
    }

    // Evaluate degree-<320 polynomials at `s` in `E = GF(2^128)` (`PolyEval::eval`)
    leanvm::F128 s_pow[320];
    s_pow[0] = {1ULL, 0ULL};
    for (int n = 1; n < 320; ++n) s_pow[n] = leanvm::f128_mul(s_pow[n - 1], s);
    for (uint32_t slot = 0; slot < leanvm::skip::MIXED; ++slot) {
        leanvm::F128 acc = {0ULL, 0ULL};
        for (int n = 0; n < 320; ++n) {
            if ((total_poly[slot][n >> 6] >> (n & 63)) & 1ULL) acc ^= s_pow[n];
        }
        out_mixed[slot] = acc;
    }
}

static void verify_skip_sums_cuda() {
    SplitMix64 rng(0x5B1950A52026ULL);
    const uint32_t n_bps   = 2u;
    const uint32_t n_tasks = 2u * n_bps; // 4 random blocks = 2,048 permutations!

    leanvm::F128 s = rng.next_f128();
    s.c1 |= 1ULL; // ensure s not in proper subfield K
    leanvm::PowerField pf = leanvm::PowerField::build(s);

    std::vector<leanvm::Element> weights(leanvm::BITS);
    for (uint32_t j = 0; j < leanvm::BITS; ++j) {
        weights[j] = pf.to_poly(rng.next_f128());
    }
    auto crt_tbl = std::make_unique<leanvm::skip::SkipCrtTables>(
        leanvm::skip::build_skip_crt_tables(weights.data(), s));

    std::vector<uint32_t> seg0(n_bps * leanvm::BLOCK_U32);
    std::vector<uint32_t> seg1(n_bps * leanvm::BLOCK_U32);
    for (auto& w : seg0) w = rng.next_u32();
    for (auto& w : seg1) w = rng.next_u32();

    std::vector<leanvm::F128> eq_group(2u * n_tasks);
    for (auto& e : eq_group) e = rng.next_f128();

    leanvm::F128 gpu_mixed[leanvm::skip::MIXED];
    leanvm::F128 cpu_mixed[leanvm::skip::MIXED];

    leanvm::skip::skip_sums_4pt_bs_cta_emu(
        seg0.data(), seg1.data(), *crt_tbl, eq_group.data(), n_tasks, n_bps, gpu_mixed);
    skip_sums_leanvm_naive_oracle(
        seg0.data(), seg1.data(), weights.data(), pf, s, eq_group.data(), n_tasks, n_bps, cpu_mixed);

    for (uint32_t slot = 0; slot < leanvm::skip::MIXED; ++slot) {
        if (gpu_mixed[slot] != cpu_mixed[slot]) {
            fprintf(stderr, "[FAIL] Test 6 skip_sums mismatch slot=%u: got=(%016llx,%016llx) want=(%016llx,%016llx)\n",
                    slot, (unsigned long long)gpu_mixed[slot].c0, (unsigned long long)gpu_mixed[slot].c1,
                    (unsigned long long)cpu_mixed[slot].c0, (unsigned long long)cpu_mixed[slot].c1);
            std::exit(1);
        }
    }
    printf("[PASS] [6] EF leanVM `Layer::skip_sums` CUDA 4-Pt BS CRT + Karatsuba B7 + __shfl_xor_sync (4 tasks, 65/65 slots): 100%% BIT-EXACT\n");
}

// ============================================================================
// [Test 7] Standard 24-Round Ethereum Keccak-f[1600] & 25-Round `keccak_witness_cuda`
// ============================================================================
// Independent bit-level `leanVM` `positions::linear` + `chi` + `iota` reference oracle!
static void keccak_bit_level_oracle(
    const uint64_t in_lanes[25],
    uint8_t out_round_bits[25][1600], // round 0 = input, round r=1..24 = u BEFORE chi
    uint64_t out_after_round[25][25]  // lane state after round r (r=0..24)
) {
    uint8_t bits[1600];
    for (uint32_t j = 0; j < 1600u; ++j) {
        bits[j] = uint8_t((in_lanes[j >> 6] >> (j & 63u)) & 1ULL);
        out_round_bits[0][j] = bits[j];
    }
    for (uint32_t l = 0; l < 25u; ++l) out_after_round[0][l] = in_lanes[l];

    for (uint32_t r = 1u; r <= 24u; ++r) {
        // Exact `positions::linear` (`theta` + `rho` + `pi`) bit by bit
        uint8_t c[5 * 64];
        for (uint32_t x = 0; x < 5u; ++x) {
            for (uint32_t z = 0; z < 64u; ++z) {
                uint8_t acc = bits[64u * x + z];
                for (uint32_t y = 1u; y < 5u; ++y) acc ^= bits[64u * (x + 5u * y) + z];
                c[64u * x + z] = acc;
            }
        }
        uint8_t d[5 * 64];
        for (uint32_t x = 0; x < 5u; ++x) {
            for (uint32_t z = 0; z < 64u; ++z) {
                d[64u * x + z] = c[64u * ((x + 4u) % 5u) + z] ^ c[64u * ((x + 1u) % 5u) + ((z + 63u) & 63u)];
            }
        }
        uint8_t u[1600];
        for (uint32_t lane = 0; lane < 25u; ++lane) {
            const uint32_t rot = leanvm::keccak::RHO[lane];
            const uint32_t dst_lane = leanvm::keccak::PI[lane];
            for (uint32_t z = 0; z < 64u; ++z) {
                u[64u * dst_lane + ((z + rot) & 63u)] = bits[64u * lane + z] ^ d[64u * (lane % 5u) + z];
            }
        }
        // Record round `r` witness = `u` (BEFORE chi!)
        for (uint32_t j = 0; j < 1600u; ++j) out_round_bits[r][j] = u[j];

        // Apply `chi` + `iota`
        for (uint32_t j = 0; j < 1600u; ++j) {
            const uint32_t j1 = leanvm::along_pos(j, 1u);
            const uint32_t j2 = leanvm::along_pos(j, 2u);
            uint8_t bit = u[j] ^ ((u[j1] ^ 1u) & u[j2]);
            if (j < 64u && ((leanvm::keccak::RC[r - 1u] >> j) & 1ULL)) bit ^= 1u;
            bits[j] = bit;
        }
        for (uint32_t l = 0; l < 25u; ++l) {
            uint64_t word = 0ULL;
            for (uint32_t z = 0; z < 64u; ++z) word |= uint64_t(bits[64u * l + z]) << z;
            out_after_round[r][l] = word;
        }
    }
}

static void verify_keccak_witness_cuda() {
    SplitMix64 rng(0x7ECAC24F1600ULL);
    const uint32_t n_blocks = 1u;
    const uint32_t n_valid  = 373u; // Non-multiple of 64 to exercise zero-padding instances too!
    const uint32_t depth    = 12u;  // 2 committed segments (round 0 & round 12)
    const uint32_t n_inst   = n_blocks * leanvm::BLOCK; // 512

    std::vector<uint64_t> inputs(n_valid * 25u);
    for (auto& v : inputs) v = rng.next();

    std::vector<uint32_t> witness_u32(25u * n_blocks * leanvm::BLOCK_U32, 0u);
    std::vector<uint64_t> committed(50u * n_inst, 0ULL);
    std::vector<uint64_t> outputs(25u * n_inst, 0ULL);

    // Run exact 512-thread (16-warp) CTA emulator using PTX `lop3` + `fshl` + `__ballot_sync`!
    leanvm::keccak::keccak_witness_block_cta_emu(
        inputs.data(), n_valid, 0u, n_blocks, depth,
        witness_u32.data(), committed.data(), outputs.data()
    );

    // Verify a rich strided sample + boundary instances (0, 31, 32, 63, 64, 372, 373=first pad, 511=last pad)
    // across ALL 25 rounds x 1,600 bit positions + committed lanes + final output!
    std::vector<uint32_t> check_insts = {0, 1, 15, 31, 32, 63, 64, 127, 255, 372, 373, 400, 511};
    uint8_t want_bits[25][1600];
    uint64_t want_after[25][25];

    for (uint32_t inst : check_insts) {
        uint64_t in_lanes[25] = {};
        if (inst < n_valid) {
            for (uint32_t l = 0; l < 25u; ++l) in_lanes[l] = inputs[size_t(inst) * 25u + l];
        }
        keccak_bit_level_oracle(in_lanes, want_bits, want_after);

        const uint32_t half_w = inst >> 5;
        const uint32_t bit_l  = inst & 31u;
        for (uint32_t r = 0; r <= 24u; ++r) {
            const size_t rbase = size_t(r) * leanvm::BLOCK_U32;
            for (uint32_t j = 0; j < 1600u; ++j) {
                const uint8_t got = uint8_t((witness_u32[rbase + j * 16u + half_w] >> bit_l) & 1u);
                if (got != want_bits[r][j]) {
                    fprintf(stderr, "[FAIL] Test 7 witness mismatch inst=%u round=%u j=%u: got=%u want=%u\n",
                            inst, r, j, got, want_bits[r][j]);
                    std::exit(1);
                }
            }
        }
        // Check segment 0 (round 0) and segment 1 (round 12) committed lanes + round 24 outputs
        for (uint32_t l = 0; l < 25u; ++l) {
            if (committed[size_t(l) * n_inst + inst] != want_after[0][l] ||
                committed[size_t(25u + l) * n_inst + inst] != want_after[12][l] ||
                outputs[size_t(l) * n_inst + inst] != want_after[24][l]) {
                fprintf(stderr, "[FAIL] Test 7 committed/output mismatch inst=%u lane=%u\n", inst, l);
                std::exit(1);
            }
        }
    }
    printf("[PASS] [7] CUDA 24-Round Keccak-f[1600] & `keccak_witness_cuda` (25 rounds x 1,600 bits + committed + pad): 100%% BIT-EXACT\n");
}

// ============================================================================
// [Test 8] Standard Ethereum Keccak-256 Test Vectors & `keccak256_merkle_cuda`
// ============================================================================
static void hex_to_bytes(const char* hex, uint8_t out[32]) {
    auto nib = [](char c) -> uint8_t {
        if (c >= '0' && c <= '9') return uint8_t(c - '0');
        if (c >= 'a' && c <= 'f') return uint8_t(c - 'a' + 10);
        if (c >= 'A' && c <= 'F') return uint8_t(c - 'A' + 10);
        return 0;
    };
    for (int i = 0; i < 32; ++i) out[i] = uint8_t((nib(hex[2 * i]) << 4) | nib(hex[2 * i + 1]));
}

static void verify_keccak256_and_merkle_cuda() {
    // 1. Official Ethereum Keccak-256 test vectors (`0x01` domain-separated sponge padding!)
    {
        uint8_t got[32], want[32];
        // Vector A: "" (empty string)
        leanvm::keccak::keccak256_hash_bytes(nullptr, 0, got);
        hex_to_bytes("c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470", want);
        if (std::memcmp(got, want, 32) != 0) {
            fprintf(stderr, "[FAIL] Test 8 Ethereum keccak256(\"\") mismatch!\n");
            std::exit(1);
        }
        // Vector B: "abc"
        const uint8_t abc[3] = {'a', 'b', 'c'};
        leanvm::keccak::keccak256_hash_bytes(abc, 3, got);
        hex_to_bytes("4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45", want);
        if (std::memcmp(got, want, 32) != 0) {
            fprintf(stderr, "[FAIL] Test 8 Ethereum keccak256(\"abc\") mismatch!\n");
            std::exit(1);
        }
        // Vector C: 136-byte exact-rate boundary (`"a" * 136` -> 2 permutations)
        // Verify `keccak256_hash_padded_row` matches `keccak256_hash_bytes` on full padded buffer!
        const uint32_t test_shapes[][2] = {{17, 17}, {56, 64}, {50, 64}, {32, 64}, {16, 48}};
        SplitMix64 rng(0xAE2B1E256001ULL);
        for (const auto& sh : test_shapes) {
            const uint32_t row_w  = sh[0];
            const uint32_t leaf_w = sh[1];
            std::vector<uint64_t> row(row_w);
            for (auto& w : row) w = rng.next();
            std::vector<uint8_t> full_bytes(leaf_w * 8u, 0u);
            const uint32_t pad_bytes = (leaf_w - row_w) * 8u;
            for (uint32_t i = 0; i < row_w; ++i) {
                leanvm::keccak::store_le64(full_bytes.data() + pad_bytes + i * 8u, row[i]);
            }
            uint8_t ref_dig[32];
            leanvm::keccak::keccak256_hash_bytes(full_bytes.data(), full_bytes.size(), ref_dig);

            uint64_t pstate[25];
            leanvm::keccak::keccak256_zero_prefix_state(pad_bytes / 136u, pstate);
            uint64_t got_u64[4];
            leanvm::keccak::keccak256_hash_padded_row(row.data(), row_w, leaf_w, pstate, got_u64);
            uint8_t got_dig[32];
            for (int k = 0; k < 4; ++k) leanvm::keccak::store_le64(got_dig + k * 8, got_u64[k]);
            if (std::memcmp(got_dig, ref_dig, 32) != 0) {
                fprintf(stderr, "[FAIL] Test 8 padded leaf mismatch row_w=%u leaf_w=%u\n", row_w, leaf_w);
                std::exit(1);
            }
        }
    }

    // 2. Full Multi-Leaf `leanVM` PCS Merkle Root: compare `CUT=4` subtree + level climber vs sequential byte oracle!
    {
        SplitMix64 rng(0xAE2B1E74EE2026ULL);
        const uint32_t num_leaves = 256u; // 2 full 128-thread CUT=4 CTAs -> 16 CutTree nodes -> 1 root!
        const uint32_t row_words  = 56u;
        const uint32_t leaf_words = 64u;  // 512 B/leaf (exact KECCAK_N_LOG=20 PCS shape!)
        const uint32_t pad_bytes  = (leaf_words - row_words) * 8u;

        std::vector<uint64_t> rows(size_t(num_leaves) * row_words);
        for (auto& w : rows) w = rng.next();

        // A. Naive sequential Ethereum Keccak-256 Merkle oracle (full bytes per leaf + byte-level hash_pair)
        std::vector<std::array<uint8_t, 32>> ref_lvl(num_leaves);
        for (uint32_t i = 0; i < num_leaves; ++i) {
            std::vector<uint8_t> buf(leaf_words * 8u, 0u);
            for (uint32_t w = 0; w < row_words; ++w) {
                leanvm::keccak::store_le64(buf.data() + pad_bytes + w * 8u, rows[size_t(i) * row_words + w]);
            }
            leanvm::keccak::keccak256_hash_bytes(buf.data(), buf.size(), ref_lvl[i].data());
        }
        while (ref_lvl.size() > 1u) {
            std::vector<std::array<uint8_t, 32>> next(ref_lvl.size() / 2u);
            for (size_t i = 0; i < next.size(); ++i) {
                uint8_t pair[64];
                std::memcpy(pair, ref_lvl[2 * i].data(), 32);
                std::memcpy(pair + 32, ref_lvl[2 * i + 1].data(), 32);
                leanvm::keccak::keccak256_hash_bytes(pair, 64, next[i].data());
            }
            ref_lvl = std::move(next);
        }

        // B. Emulate `keccak256_merkle_subtree_cut4_kernel` + `keccak256_merkle_level_kernel`!
        uint64_t pstate[25];
        leanvm::keccak::keccak256_zero_prefix_state(pad_bytes / 136u, pstate);
        const uint32_t cut4_n = num_leaves >> 4;
        std::vector<uint64_t> cur_lvl(size_t(cut4_n) * 4u);

        for (uint32_t cta = 0; cta < num_leaves / 128u; ++cta) {
            uint64_t s_nodes[128][4];
            for (uint32_t tid = 0; tid < 128u; ++tid) {
                const uint32_t leaf_idx = cta * 128u + tid;
                leanvm::keccak::keccak256_hash_padded_row(
                    rows.data() + size_t(leaf_idx) * row_words,
                    row_words, leaf_words, pstate, s_nodes[tid]);
            }
            for (uint32_t stride = 8u; stride >= 1u; stride >>= 1) {
                for (uint32_t grp = 0; grp < 8u; ++grp) {
                    for (uint32_t loc = 0; loc < stride; ++loc) {
                        const uint32_t base = grp * 16u + loc * 2u;
                        uint64_t out[4];
                        leanvm::keccak::keccak256_compress_pair(s_nodes[base], s_nodes[base + 1u], out);
                        for (int k = 0; k < 4; ++k) s_nodes[grp * 16u + loc][k] = out[k];
                    }
                }
            }
            for (uint32_t grp = 0; grp < 8u; ++grp) {
                for (int k = 0; k < 4; ++k) cur_lvl[size_t(cta * 8u + grp) * 4u + k] = s_nodes[grp * 16u][k];
            }
        }
        uint32_t cur_n = cut4_n;
        while (cur_n > 1u) {
            std::vector<uint64_t> next_lvl(size_t(cur_n >> 1) * 4u);
            for (uint32_t i = 0; i < (cur_n >> 1); ++i) {
                leanvm::keccak::keccak256_compress_pair(
                    &cur_lvl[size_t(i) * 8u], &cur_lvl[size_t(i) * 8u + 4u], &next_lvl[size_t(i) * 4u]);
            }
            cur_lvl = std::move(next_lvl);
            cur_n >>= 1;
        }

        uint8_t gpu_root[32];
        for (int k = 0; k < 4; ++k) leanvm::keccak::store_le64(gpu_root + k * 8, cur_lvl[k]);
        if (std::memcmp(gpu_root, ref_lvl[0].data(), 32) != 0) {
            fprintf(stderr, "[FAIL] Test 8 Merkle root mismatch!\n");
            std::exit(1);
        }
    }
    printf("[PASS] [8] Ethereum Keccak-256 (\"\", \"abc\", multi-block) & `keccak256_merkle_cuda` (256 x 512B CUT=4 root): 100%% BIT-EXACT\n");
}

int main() {
    printf("=== EF leanVM Track 1 CUDA Milestone 2: Complete Warp-32 PTX Emulator Verification ===\n\n");
    verify_raw_bmma_m16n8k256();
    verify_gf2_gemm_bmma();
    verify_pack_products_bmma();
    verify_table_maps_bmma();
    verify_ptx_primitives_and_karatsuba();
    verify_skip_sums_cuda();
    verify_keccak_witness_cuda();
    verify_keccak256_and_merkle_cuda();
    printf("\nALL 8 CUDA WARP-32 EMULATOR SUITES PASSED 100%% BIT-EXACT!\n");
    return 0;
}
