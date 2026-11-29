// Real RTL Co-Simulation Testbench (Verilator 5.052) for ALL Sparkle-Emitted
// Track 3 leanVM Prover Accelerator Units (Units 1–4 + Top-Level ProverTile)
//
// Verifies the Sparkle-synthesized SystemVerilog netlists directly against
// repos/leanVM's exact Rust reference vectors at 1 beat/cycle back-to-back:
//   1.  mul_k_pipe.sv          — K = GF(2)[x]/(x^64 + x^4 + x^3 + x + 1) (K_VECTORS + corners)
//   2.  mul_e_pipe.sv          — E = K[y]/(y^2 + x*y + 1) (E_VECTORS + y^2 = x*y + 1)
//   3.  gf2p8_affine.sv        — Programmable GF2P8AFFINEQB (256/256 bytes)
//   4.  gf2p8_affine_eval0.sv  — Constant-matrix EVAL_LO[0] (256/256 bytes)
//   5.  gf2p8_mul.sv           — Exhaustive ALL 65,536 pairs of GF(2^8) mod 0x1B
//   6.  rmfe_pack_product.sv   — 1,000 random 16-bit RMFE packs x 6 GF(2^8) points
//   7.  keccak_f1600_pipe.sv   — 24-stage Keccak-f[1600] (back-to-back Ethereum Keccak-256)
//   8.  ntt_butterfly_pipe.sv  — LCH Additive NTT Butterfly over K (forward + inverse check)
//   9.  fma_e_pipe.sv          — 4-stage E-FMA `(a * b) ^ c` (1 FMA/cycle)
//   10. mac_e_pipe.sv          — 4-stage stateful running E-MAC with clr/en (1 MAC/cycle)
//   11. leanvm_prover_tile.sv  — Top-level streaming Keccak→RMFE→E-MAC + parallel NTT tile!

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "VLeanVMSparkle_FieldTower_synth_mulKPipe.h"
#include "VLeanVMSparkle_FieldTower_synth_mulEPipe.h"
#include "VLeanVMSparkle_AffineGFNI_synth_gf2p8Affine.h"
#include "VLeanVMSparkle_AffineGFNI_synth_gf2p8AffineConstEval0.h"
#include "VLeanVMSparkle_AffineGFNI_synth_gf2p8Mul.h"
#include "VLeanVMSparkle_AffineGFNI_synth_rmfePackProduct.h"
#include "VLeanVMSparkle_KeccakPipe_synth_keccakF1600Pipe.h"
#include "VLeanVMSparkle_AdditiveNTT_synth_nttButterflyPipe.h"
#include "VLeanVMSparkle_AdditiveNTT_synth_fmaEPipe.h"
#include "VLeanVMSparkle_AdditiveNTT_synth_macEPipe.h"
#include "VLeanVMSparkle_ProverTile_synth_leanVMProverTile.h"
#include "VLeanVMSparkle_AxiHbmShell_synth_leanVMAxiShell.h"
#include <vector>

template <typename T>
static void tick(T* dut) {
    dut->clk = 0;
    dut->eval();
    dut->clk = 1;
    dut->eval();
}

// ============================================================================
// Pure C++ Reference Arithmetic (matching repos/leanVM/crates/verifier/src/)
// ============================================================================

static void clmul64_ref(uint64_t a, uint64_t b, uint64_t& lo, uint64_t& hi) {
    lo = 0; hi = 0;
    for (int i = 0; i < 64; i++) {
        if ((a >> i) & 1ULL) {
            lo ^= (b << i);
            if (i > 0) hi ^= (b >> (64 - i));
        }
    }
}

static uint64_t reduce_k_ref(uint64_t lo, uint64_t hi) {
    uint64_t spill = (hi >> 63) ^ (hi >> 61) ^ (hi >> 60);
    uint64_t v = hi ^ spill;
    return lo ^ v ^ (v << 1) ^ (v << 3) ^ (v << 4);
}

static uint64_t mul_k_ref(uint64_t a, uint64_t b) {
    uint64_t lo, hi;
    clmul64_ref(a, b, lo, hi);
    return reduce_k_ref(lo, hi);
}

static void mul_e_ref(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1,
                      uint64_t& c0, uint64_t& c1) {
    uint64_t p0_lo, p0_hi, p1_lo, p1_hi, pm_lo, pm_hi;
    clmul64_ref(a0, b0, p0_lo, p0_hi);
    clmul64_ref(a1, b1, p1_lo, p1_hi);
    clmul64_ref(a0 ^ a1, b0 ^ b1, pm_lo, pm_hi);
    uint64_t mid_lo = pm_lo ^ p0_lo ^ p1_lo;
    uint64_t mid_hi = pm_hi ^ p0_hi ^ p1_hi;
    // p1 << 1 across 128 bits:
    uint64_t p1s_lo = p1_lo << 1;
    uint64_t p1s_hi = (p1_hi << 1) | (p1_lo >> 63);
    c0 = reduce_k_ref(p0_lo ^ p1_lo, p0_hi ^ p1_hi);
    c1 = reduce_k_ref(mid_lo ^ p1s_lo, mid_hi ^ p1s_hi);
}

static uint8_t gf2p8_mul_ref(uint8_t a, uint8_t b) {
    uint8_t prod = 0;
    for (int i = 0; i < 8; i++) {
        if ((b >> i) & 1) prod ^= a;
        a = (uint8_t)((a << 1) ^ ((a & 0x80) ? 0x1B : 0));
    }
    return prod;
}

static uint8_t gf2p8_affine_ref(uint8_t x, uint64_t mat) {
    uint8_t out = 0;
    for (int k = 0; k < 8; k++) {
        uint8_t row = (uint8_t)((mat >> (8 * (7 - k))) & 0xFF);
        uint8_t par = (uint8_t)(__builtin_parity(x & row) & 1);
        out |= (uint8_t)(par << k);
    }
    return out;
}

static uint64_t rmfe_pack_product_ref(uint16_t a, uint16_t b) {
    static const uint64_t EVAL_LO[6] = {
        0xB1C3F4AC1439EE33ULL, 0xEA052F8AF7DE69DFULL, 0x111F8BED769188DBULL,
        0xC5A8B1F066655A70ULL, 0x07FE2264BC5137D5ULL, 0xFFE25AEA03558ADAULL
    };
    static const uint64_t EVAL_HI[6] = {
        0xAE46CBA38012BE5BULL, 0xF87844337AA29216ULL, 0xD9B2E5A30B3B818EULL,
        0xB5C254ADC9A2B7DFULL, 0xEB113FD07267A64CULL, 0x7AB0487A14AD04FBULL
    };
    uint64_t out = 0;
    for (int pt = 0; pt < 6; pt++) {
        uint8_t va = gf2p8_affine_ref(a & 0xFF, EVAL_LO[pt]) ^ gf2p8_affine_ref(a >> 8, EVAL_HI[pt]);
        uint8_t vb = gf2p8_affine_ref(b & 0xFF, EVAL_LO[pt]) ^ gf2p8_affine_ref(b >> 8, EVAL_HI[pt]);
        uint8_t p = gf2p8_mul_ref(va, vb);
        out |= ((uint64_t)p) << (8 * pt);
    }
    return out;
}

static uint64_t rotl64(uint64_t x, int r) {
    return (r == 0) ? x : ((x << r) | (x >> (64 - r)));
}

static void keccak_round0_ref(const uint64_t in[25], uint64_t out[25]) {
    static const int RHO[25] = {
        0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14
    };
    uint64_t c[5], d[5], b[25];
    for (int x = 0; x < 5; x++) c[x] = in[x] ^ in[x+5] ^ in[x+10] ^ in[x+15] ^ in[x+20];
    for (int x = 0; x < 5; x++) d[x] = c[(x+4)%5] ^ rotl64(c[(x+1)%5], 1);
    for (int i = 0; i < 25; i++) {
        int pi = (i / 5) + 5 * ((2 * (i % 5) + 3 * (i / 5)) % 5);
        b[pi] = rotl64(in[i] ^ d[i % 5], RHO[i]);
    }
    for (int y = 0; y < 5; y++)
        for (int x = 0; x < 5; x++)
            out[x + 5*y] = b[x + 5*y] ^ ((~b[(x+1)%5 + 5*y]) & b[(x+2)%5 + 5*y]);
    out[0] ^= 0x0000000000000001ULL;
}

// ============================================================================
// Unit 1–3 Tests (retained from Milestone 2)
// ============================================================================

static void test_mul_k_pipe() {
    auto* dut = new VLeanVMSparkle_FieldTower_synth_mulKPipe;
    dut->rst = 1; dut->_gen_a = 0; dut->_gen_b = 0; tick(dut);
    dut->rst = 0;

    struct VecK { uint64_t a, b, want; };
    const VecK vecs[] = {
        {0x01090913877ED8EDULL, 0x66AB35AC2768468FULL, 0x50C4519DC383744AULL},
        {0xA7715AE18F12A3B5ULL, 0x05743059F43FA4F5ULL, 0xEB64CD9CD9CDA6DFULL},
        {0xBD3EFB4705E79DDDULL, 0x3AFF618604DE4AE0ULL, 0xC3D7A95FA9CB59BBULL},
        {0xFFFFFFFFFFFFFFFFULL, 0x0000000000000001ULL, 0xFFFFFFFFFFFFFFFFULL},
        {0x8000000000000000ULL, 0x0000000000000002ULL, 0x000000000000001BULL},
    };
    const int N = (int)(sizeof(vecs) / sizeof(vecs[0]));
    for (int cyc = 0; cyc < N + 1; cyc++) {
        dut->_gen_a = (cyc < N) ? vecs[cyc].a : 0;
        dut->_gen_b = (cyc < N) ? vecs[cyc].b : 0;
        tick(dut);
        if (cyc >= 1 && dut->out != vecs[cyc - 1].want) {
            std::fprintf(stderr, "[FAIL] mul_k_pipe vec %d\n", cyc - 1);
            std::exit(1);
        }
    }
    delete dut;
    std::printf("[PASS] Verilator RTL: mul_k_pipe.sv (2-stage, 1 K-mul/cycle, %d/5 leanVM vectors)\n", N);
}

static void test_mul_e_pipe() {
    auto* dut = new VLeanVMSparkle_FieldTower_synth_mulEPipe;
    dut->rst = 1; dut->_gen_a0 = dut->_gen_a1 = dut->_gen_b0 = dut->_gen_b1 = 0; tick(dut);
    dut->rst = 0;

    struct VecE { uint64_t a0, a1, b0, b1, c0, c1; };
    const VecE vecs[] = {
        {0x8A1D921CA352A3C3ULL, 0xA10D04B240699A83ULL, 0x936D4747AB0E6D1CULL, 0xE46AB5ADB68F9C7DULL, 0xFBBFFA3000B331C0ULL, 0xBF494D14CE4EADF8ULL},
        {0x4CED30628E0CD071ULL, 0xC694494E11044370ULL, 0x079184601CBC456DULL, 0xC2B90E2D4A7ACB31ULL, 0x1DF92A5BBF394F60ULL, 0x4F9871091371B5D2ULL},
        {0x1F7678795F345FF4ULL, 0xD584A285E92195E8ULL, 0xA4FAB233B7895F8EULL, 0xE8C4546870EFC3E0ULL, 0x39944740FAB79B32ULL, 0x677A979829FC8FEAULL},
        {0xF8A7E4E12A61D563ULL, 0x852495966643D5C8ULL, 0x5B2495D1EB090346ULL, 0x786D6F68D7273A2FULL, 0x6617B862C301FCA8ULL, 0x1EDAE1E051362791ULL},
        {0x0ULL, 0x1ULL, 0x0ULL, 0x1ULL, 0x1ULL, 0x2ULL},
    };
    const int N = (int)(sizeof(vecs) / sizeof(vecs[0]));
    for (int cyc = 0; cyc < N + 2; cyc++) {
        if (cyc < N) {
            dut->_gen_a0 = vecs[cyc].a0; dut->_gen_a1 = vecs[cyc].a1;
            dut->_gen_b0 = vecs[cyc].b0; dut->_gen_b1 = vecs[cyc].b1;
        } else {
            dut->_gen_a0 = dut->_gen_a1 = dut->_gen_b0 = dut->_gen_b1 = 0;
        }
        tick(dut);
        if (cyc >= 2) {
            int idx = cyc - 2;
            uint64_t got_c0 = ((uint64_t)dut->out[1] << 32) | (uint64_t)dut->out[0];
            uint64_t got_c1 = ((uint64_t)dut->out[3] << 32) | (uint64_t)dut->out[2];
            if (got_c0 != vecs[idx].c0 || got_c1 != vecs[idx].c1) {
                std::fprintf(stderr, "[FAIL] mul_e_pipe vec %d\n", idx);
                std::exit(1);
            }
        }
    }
    delete dut;
    std::printf("[PASS] Verilator RTL: mul_e_pipe.sv (3-stage Karatsuba, 1 E-mul/cycle, %d/5 leanVM vectors)\n", N);
}

static void test_unit2_gfni_rmfe() {
    auto* dutM = new VLeanVMSparkle_AffineGFNI_synth_gf2p8Mul;
    dutM->rst = 1; tick(dutM); dutM->rst = 0;
    for (int a = 0; a < 256; a++)
        for (int b = 0; b < 256; b++) {
            dutM->_gen_a = (uint8_t)a; dutM->_gen_b = (uint8_t)b; tick(dutM);
            if (dutM->out != gf2p8_mul_ref((uint8_t)a, (uint8_t)b)) { std::exit(1); }
        }
    delete dutM;
    std::printf("[PASS] Verilator RTL: gf2p8_mul.sv (EXHAUSTIVE 65,536/65,536 GF(2^8) pairs)\n");

    auto* dutA = new VLeanVMSparkle_AffineGFNI_synth_gf2p8Affine;
    auto* dutC = new VLeanVMSparkle_AffineGFNI_synth_gf2p8AffineConstEval0;
    const uint64_t eval0 = 0xB1C3F4AC1439EE33ULL;
    dutA->rst = 1; dutC->rst = 1; tick(dutA); tick(dutC);
    dutA->rst = 0; dutC->rst = 0;
    for (int x = 0; x < 256; x++) {
        dutA->_gen_x = (uint8_t)x; dutA->_gen_mat = eval0; dutC->_gen_x = (uint8_t)x;
        tick(dutA); tick(dutC);
        uint8_t want = gf2p8_affine_ref((uint8_t)x, eval0);
        if (dutA->out != want || dutC->out != want) { std::exit(1); }
    }
    delete dutA; delete dutC;
    std::printf("[PASS] Verilator RTL: gf2p8_affine.sv & gf2p8_affine_eval0.sv (256/256 bytes)\n");

    auto* dutR = new VLeanVMSparkle_AffineGFNI_synth_rmfePackProduct;
    dutR->rst = 1; tick(dutR); dutR->rst = 0;
    uint32_t rng = 0x12345678u;
    for (int i = 0; i < 1000; i++) {
        rng = rng * 1664525u + 1013904223u;
        uint16_t a = (uint16_t)(rng & 0xFFFF), b = (uint16_t)(rng >> 16);
        dutR->_gen_a = a; dutR->_gen_b = b; tick(dutR);
        if (dutR->out != rmfe_pack_product_ref(a, b)) { std::exit(1); }
    }
    delete dutR;
    std::printf("[PASS] Verilator RTL: rmfe_pack_product.sv (1,000 random 16-bit RMFE packs x 6 points)\n");
}

template <typename T>
static void set_25_lanes(T* dut, const uint64_t s[25]) {
    dut->_gen_i0  = s[0];  dut->_gen_i1  = s[1];  dut->_gen_i2  = s[2];  dut->_gen_i3  = s[3];  dut->_gen_i4  = s[4];
    dut->_gen_i5  = s[5];  dut->_gen_i6  = s[6];  dut->_gen_i7  = s[7];  dut->_gen_i8  = s[8];  dut->_gen_i9  = s[9];
    dut->_gen_i10 = s[10]; dut->_gen_i11 = s[11]; dut->_gen_i12 = s[12]; dut->_gen_i13 = s[13]; dut->_gen_i14 = s[14];
    dut->_gen_i15 = s[15]; dut->_gen_i16 = s[16]; dut->_gen_i17 = s[17]; dut->_gen_i18 = s[18]; dut->_gen_i19 = s[19];
    dut->_gen_i20 = s[20]; dut->_gen_i21 = s[21]; dut->_gen_i22 = s[22]; dut->_gen_i23 = s[23]; dut->_gen_i24 = s[24];
}

static void test_keccak_f1600_pipe() {
    auto* dut = new VLeanVMSparkle_KeccakPipe_synth_keccakF1600Pipe;
    uint64_t zero[25] = {0}, eth_empty[25] = {0}, eth_one[25] = {0};
    eth_empty[0] = 0x1ULL; eth_empty[16] = 0x8000000000000000ULL;
    eth_one[0] = 0x100ULL; eth_one[16] = 0x8000000000000000ULL;
    dut->rst = 1; set_25_lanes(dut, zero); tick(dut); dut->rst = 0;

    auto fmt = [](uint64_t l0, uint64_t l1, uint64_t l2, uint64_t l3, char out[65]) {
        uint64_t ls[4] = {l0, l1, l2, l3};
        for (int i = 0; i < 4; i++)
            for (int b = 0; b < 8; b++)
                std::snprintf(out + 2 * (8 * i + b), 3, "%02x", (unsigned)((ls[i] >> (8 * b)) & 0xFF));
        out[64] = '\0';
    };
    for (int cyc = 0; cyc < 26; cyc++) {
        set_25_lanes(dut, cyc == 0 ? eth_empty : (cyc == 1 ? eth_one : zero));
        tick(dut);
        if (cyc == 23) {
            char got[65]; fmt(dut->l0, dut->l1, dut->l2, dut->l3, got);
            if (std::strcmp(got, "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470") != 0) std::exit(1);
        }
        if (cyc == 24) {
            char got[65]; fmt(dut->l0, dut->l1, dut->l2, dut->l3, got);
            if (std::strcmp(got, "bc36789e7a1e281436464229828f817d6612f7b477d66591ff96a9e064bcc98a") != 0) std::exit(1);
        }
    }
    delete dut;
    std::printf("[PASS] Verilator RTL: keccak_f1600_pipe.sv (24-stage, 1 perm/cycle Ethereum Keccak-256(\"\") & [0x00])\n");
}

// ============================================================================
// Milestone 3 Tests: Unit 4 (NTT Butterfly, E-FMA, E-MAC) & Top-Level ProverTile
// ============================================================================

static void test_ntt_butterfly_pipe() {
    auto* dut = new VLeanVMSparkle_AdditiveNTT_synth_nttButterflyPipe;
    dut->rst = 1; dut->_gen_u = dut->_gen_v = dut->_gen_tw = 0; tick(dut);
    dut->rst = 0;

    // 8 back-to-back LCH butterflies (including leanVM K_VECTORS operands!)
    struct VecNtt { uint64_t u, v, tw; };
    const VecNtt vecs[] = {
        {0x123456789ABCDEF0ULL, 0x66AB35AC2768468FULL, 0x01090913877ED8EDULL},
        {0xFEDCBA9876543210ULL, 0x05743059F43FA4F5ULL, 0xA7715AE18F12A3B5ULL},
        {0x0000000000000001ULL, 0x3AFF618604DE4AE0ULL, 0xBD3EFB4705E79DDDULL},
        {0xDEADBEEFCAFEBABEULL, 0x8000000000000000ULL, 0x0000000000000002ULL},
        {0x0ULL,                0xFFFFFFFFFFFFFFFFULL, 0x0000000000000001ULL},
        {0xAAAAAAAAAAAAAAAAULL, 0x5555555555555555ULL, 0x0123456789ABCDEFULL},
    };
    const int N = (int)(sizeof(vecs) / sizeof(vecs[0]));

    // 3-stage pipeline: input at cyc -> output valid after tick(cyc + 2)!
    for (int cyc = 0; cyc < N + 2; cyc++) {
        if (cyc < N) {
            dut->_gen_u = vecs[cyc].u; dut->_gen_v = vecs[cyc].v; dut->_gen_tw = vecs[cyc].tw;
        } else {
            dut->_gen_u = dut->_gen_v = dut->_gen_tw = 0;
        }
        tick(dut);
        if (cyc >= 2) {
            int idx = cyc - 2;
            uint64_t tv = mul_k_ref(vecs[idx].tw, vecs[idx].v);
            uint64_t want_u = vecs[idx].u ^ tv;
            uint64_t want_v = want_u ^ vecs[idx].v;
            if (dut->uOut != want_u || dut->vOut != want_v) {
                std::fprintf(stderr, "[FAIL] ntt_butterfly vec %d: got (%016llx,%016llx) want (%016llx,%016llx)\n",
                             idx, (unsigned long long)dut->uOut, (unsigned long long)dut->vOut,
                             (unsigned long long)want_u, (unsigned long long)want_v);
                std::exit(1);
            }
            // Also verify inverse recovery: v = u'^v', u = u'^tw*v
            uint64_t rec_v = dut->uOut ^ dut->vOut;
            uint64_t rec_u = dut->uOut ^ mul_k_ref(vecs[idx].tw, rec_v);
            if (rec_u != vecs[idx].u || rec_v != vecs[idx].v) std::exit(1);
        }
    }
    delete dut;
    std::printf("[PASS] Verilator RTL: ntt_butterfly_pipe.sv (3-stage LCH NTT, 1 butterfly/cycle, %d/6 vectors + inverse)\n", N);
}

static void test_fma_and_mac_e_pipe() {
    // 1. 4-stage feed-forward E-FMA `(a * b) ^ c`
    {
        auto* dut = new VLeanVMSparkle_AdditiveNTT_synth_fmaEPipe;
        dut->rst = 1; dut->_gen_a0 = dut->_gen_a1 = dut->_gen_b0 = dut->_gen_b1 = dut->_gen_c0 = dut->_gen_c1 = 0;
        tick(dut); dut->rst = 0;

        struct VecF { uint64_t a0, a1, b0, b1, c0, c1; };
        const VecF vecs[] = {
            {0x8A1D921CA352A3C3ULL, 0xA10D04B240699A83ULL, 0x936D4747AB0E6D1CULL, 0xE46AB5ADB68F9C7DULL, 0x1111222233334444ULL, 0x5555666677778888ULL},
            {0x4CED30628E0CD071ULL, 0xC694494E11044370ULL, 0x079184601CBC456DULL, 0xC2B90E2D4A7ACB31ULL, 0xCAFEBABEDEADBEEFULL, 0x0123456789ABCDEFULL},
            {0x1F7678795F345FF4ULL, 0xD584A285E92195E8ULL, 0xA4FAB233B7895F8EULL, 0xE8C4546870EFC3E0ULL, 0xFFFFFFFFFFFFFFFFULL, 0x0000000000000001ULL},
            {0xF8A7E4E12A61D563ULL, 0x852495966643D5C8ULL, 0x5B2495D1EB090346ULL, 0x786D6F68D7273A2FULL, 0x0ULL,                0x0ULL},
        };
        const int N = 4;
        for (int cyc = 0; cyc < N + 3; cyc++) {
            if (cyc < N) {
                dut->_gen_a0 = vecs[cyc].a0; dut->_gen_a1 = vecs[cyc].a1;
                dut->_gen_b0 = vecs[cyc].b0; dut->_gen_b1 = vecs[cyc].b1;
                dut->_gen_c0 = vecs[cyc].c0; dut->_gen_c1 = vecs[cyc].c1;
            } else {
                dut->_gen_a0 = dut->_gen_a1 = dut->_gen_b0 = dut->_gen_b1 = dut->_gen_c0 = dut->_gen_c1 = 0;
            }
            tick(dut);
            if (cyc >= 3) {
                int idx = cyc - 3;
                uint64_t p0, p1;
                mul_e_ref(vecs[idx].a0, vecs[idx].a1, vecs[idx].b0, vecs[idx].b1, p0, p1);
                uint64_t got0 = ((uint64_t)dut->out[1] << 32) | dut->out[0];
                uint64_t got1 = ((uint64_t)dut->out[3] << 32) | dut->out[2];
                if (got0 != (p0 ^ vecs[idx].c0) || got1 != (p1 ^ vecs[idx].c1)) {
                    std::fprintf(stderr, "[FAIL] fma_e_pipe vec %d\n", idx);
                    std::exit(1);
                }
            }
        }
        delete dut;
        std::printf("[PASS] Verilator RTL: fma_e_pipe.sv (4-stage E-FMA, 1 FMA/cycle, 4/4 leanVM E_VECTORS)\n");
    }

    // 2. 4-stage stateful running E-MAC with back-to-back clr/en accumulation!
    {
        auto* dut = new VLeanVMSparkle_AdditiveNTT_synth_macEPipe;
        dut->rst = 1; dut->_gen_clr = 0; dut->_gen_en = 0;
        dut->_gen_a0 = dut->_gen_a1 = dut->_gen_b0 = dut->_gen_b1 = 0;
        tick(dut); dut->rst = 0;

        struct Beat { bool clr, en; uint64_t a0, a1, b0, b1; };
        const Beat beats[] = {
            // Sum #1: 3 beats accumulated (beat 0 starts fresh with clr=1, beats 1,2 accumulate)
            {true,  true,  0x8A1D921CA352A3C3ULL, 0xA10D04B240699A83ULL, 0x936D4747AB0E6D1CULL, 0xE46AB5ADB68F9C7DULL},
            {false, true,  0x4CED30628E0CD071ULL, 0xC694494E11044370ULL, 0x079184601CBC456DULL, 0xC2B90E2D4A7ACB31ULL},
            {false, true,  0x1F7678795F345FF4ULL, 0xD584A285E92195E8ULL, 0xA4FAB233B7895F8EULL, 0xE8C4546870EFC3E0ULL},
            // Hold beat (en=0) — must hold running sum!
            {false, false, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL},
            // Sum #2: immediate clear + accumulate next inner product with ZERO bubble cycles!
            {true,  true,  0xF8A7E4E12A61D563ULL, 0x852495966643D5C8ULL, 0x5B2495D1EB090346ULL, 0x786D6F68D7273A2FULL},
            {false, true,  0x0ULL,                0x1ULL,                0x0ULL,                0x1ULL},
        };
        const int N = (int)(sizeof(beats) / sizeof(beats[0]));
        uint64_t ref0 = 0, ref1 = 0;

        for (int cyc = 0; cyc < N + 3; cyc++) {
            if (cyc < N) {
                dut->_gen_clr = beats[cyc].clr; dut->_gen_en = beats[cyc].en;
                dut->_gen_a0 = beats[cyc].a0;   dut->_gen_a1 = beats[cyc].a1;
                dut->_gen_b0 = beats[cyc].b0;   dut->_gen_b1 = beats[cyc].b1;
            } else {
                dut->_gen_clr = 0; dut->_gen_en = 0;
                dut->_gen_a0 = dut->_gen_a1 = dut->_gen_b0 = dut->_gen_b1 = 0;
            }
            tick(dut);
            if (cyc >= 3 && (cyc - 3) < N) {
                const Beat& b = beats[cyc - 3];
                uint64_t p0, p1;
                mul_e_ref(b.a0, b.a1, b.b0, b.b1, p0, p1);
                if (b.clr) { ref0 = b.en ? p0 : 0; ref1 = b.en ? p1 : 0; }
                else if (b.en) { ref0 ^= p0; ref1 ^= p1; }
                uint64_t got0 = ((uint64_t)dut->out[1] << 32) | dut->out[0];
                uint64_t got1 = ((uint64_t)dut->out[3] << 32) | dut->out[2];
                if (got0 != ref0 || got1 != ref1) {
                    std::fprintf(stderr, "[FAIL] mac_e_pipe beat %d: got (%016llx,%016llx) want (%016llx,%016llx)\n",
                                 cyc - 3, (unsigned long long)got0, (unsigned long long)got1,
                                 (unsigned long long)ref0, (unsigned long long)ref1);
                    std::exit(1);
                }
            }
        }
        delete dut;
        std::printf("[PASS] Verilator RTL: mac_e_pipe.sv (4-stage stateful E-MAC, 1 MAC/cycle, 6/6 back-to-back clr/en/hold beats)\n");
    }
}

static void test_leanvm_prover_tile() {
    auto* dut = new VLeanVMSparkle_ProverTile_synth_leanVMProverTile;
    uint64_t zero[25] = {0};
    dut->rst = 1;
    set_25_lanes(dut, zero);
    dut->_gen_gkrClr = 0; dut->_gen_gkrEn = 0;
    dut->_gen_weight0 = 0; dut->_gen_weight1 = 0;
    dut->_gen_nttU = 0; dut->_gen_nttV = 0; dut->_gen_nttTw = 0;
    tick(dut);
    dut->rst = 0;

    // Stream 5 consecutive beats into BOTH Path A (Keccak -> RMFE -> E-MAC) AND Path B (NTT Butterfly)!
    const int N = 5;
    uint64_t states[N][25];
    uint64_t w0[N], w1[N], nU[N], nV[N], nTw[N];
    bool clr[N] = {true, false, false, true, false};
    bool en[N]  = {true, true,  true,  true, true};

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next64 = [&]() {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng;
    };
    for (int i = 0; i < N; i++) {
        for (int l = 0; l < 25; l++) states[i][l] = next64();
        w0[i] = next64(); w1[i] = next64();
        nU[i] = next64(); nV[i] = next64(); nTw[i] = next64();
    }

    // Precompute exact references for every beat
    uint64_t ref_k0[N], ref_rmfe[N], ref_nttU[N], ref_nttV[N], ref_acc0[N], ref_acc1[N];
    uint64_t acc0 = 0, acc1 = 0;
    for (int i = 0; i < N; i++) {
        uint64_t r[25];
        keccak_round0_ref(states[i], r);
        ref_k0[i] = r[0];
        ref_rmfe[i] = rmfe_pack_product_ref((uint16_t)(r[0] & 0xFFFF), (uint16_t)(r[1] & 0xFFFF));
        uint64_t p0, p1;
        mul_e_ref(ref_rmfe[i], 0ULL, w0[i], w1[i], p0, p1);
        if (clr[i]) { acc0 = en[i] ? p0 : 0; acc1 = en[i] ? p1 : 0; }
        else if (en[i]) { acc0 ^= p0; acc1 ^= p1; }
        ref_acc0[i] = acc0; ref_acc1[i] = acc1;

        uint64_t tv = mul_k_ref(nTw[i], nV[i]);
        ref_nttU[i] = nU[i] ^ tv;
        ref_nttV[i] = ref_nttU[i] ^ nV[i];
    }

    for (int cyc = 0; cyc < N + 6; cyc++) {
        if (cyc < N) {
            set_25_lanes(dut, states[cyc]);
            dut->_gen_gkrClr = clr[cyc]; dut->_gen_gkrEn = en[cyc];
            dut->_gen_weight0 = w0[cyc]; dut->_gen_weight1 = w1[cyc];
            dut->_gen_nttU = nU[cyc];    dut->_gen_nttV = nV[cyc]; dut->_gen_nttTw = nTw[cyc];
        } else {
            set_25_lanes(dut, zero);
            dut->_gen_gkrClr = 0; dut->_gen_gkrEn = 0;
            dut->_gen_weight0 = 0; dut->_gen_weight1 = 0;
            dut->_gen_nttU = 0; dut->_gen_nttV = 0; dut->_gen_nttTw = 0;
        }
        tick(dut);

        // Latency 1: Keccak witness lane 0 tap (available after tick(cyc))
        if (cyc < N && dut->keccakL0 != ref_k0[cyc]) {
            std::fprintf(stderr, "[FAIL] prover_tile keccakL0 beat %d\n", cyc);
            std::exit(1);
        }
        // Latency 2: Keccak->RMFE 6-point product tap (available after tick(cyc + 1))
        if (cyc >= 1 && (cyc - 1) < N && dut->rmfeProd48 != ref_rmfe[cyc - 1]) {
            std::fprintf(stderr, "[FAIL] prover_tile rmfeProd48 beat %d\n", cyc - 1);
            std::exit(1);
        }
        // Latency 3: Parallel LCH Additive NTT lane (available after tick(cyc + 2))
        if (cyc >= 2 && (cyc - 2) < N) {
            int idx = cyc - 2;
            if (dut->nttUOut != ref_nttU[idx] || dut->nttVOut != ref_nttV[idx]) {
                std::fprintf(stderr, "[FAIL] prover_tile NTT beat %d\n", idx);
                std::exit(1);
            }
        }
        // Latency 6: End-to-end Keccak->RMFE->E-MAC accumulator (available after tick(cyc + 5))
        if (cyc >= 5 && (cyc - 5) < N) {
            int idx = cyc - 5;
            uint64_t g0 = ((uint64_t)dut->gkrAcc128[1] << 32) | dut->gkrAcc128[0];
            uint64_t g1 = ((uint64_t)dut->gkrAcc128[3] << 32) | dut->gkrAcc128[2];
            if (g0 != ref_acc0[idx] || g1 != ref_acc1[idx]) {
                std::fprintf(stderr, "[FAIL] prover_tile gkrAcc128 beat %d: got (%016llx,%016llx) want (%016llx,%016llx)\n",
                             idx, (unsigned long long)g0, (unsigned long long)g1,
                             (unsigned long long)ref_acc0[idx], (unsigned long long)ref_acc1[idx]);
                std::exit(1);
            }
        }
    }
    delete dut;
    std::printf("[PASS] Verilator RTL: leanvm_prover_tile.sv (END-TO-END Keccak->RMFE->E-MAC + Parallel NTT, 5/5 beats at 1 beat/cycle!)\n");
}

static void test_axi_hbm_shell_backpressure() {
    auto* dut = new VLeanVMSparkle_AxiHbmShell_synth_leanVMAxiShell;

    auto pack512 = [](uint32_t dst[16],
                      uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1,
                      uint64_t u, uint64_t v, uint64_t tw,
                      bool clr, bool en, uint16_t pA, uint16_t pB, uint16_t tag) {
        auto put64 = [&](int w, uint64_t val) {
            dst[2 * w]     = (uint32_t)(val & 0xFFFFFFFFULL);
            dst[2 * w + 1] = (uint32_t)(val >> 32);
        };
        put64(0, a0); put64(1, a1); put64(2, b0); put64(3, b1);
        put64(4, u);  put64(5, v);  put64(6, tw);
        uint64_t ctrl = (clr ? 1ULL : 0ULL)
                      | (en  ? 2ULL : 0ULL)
                      | ((uint64_t)pA  << 16)
                      | ((uint64_t)pB  << 32)
                      | ((uint64_t)tag << 48);
        put64(7, ctrl);
    };

    auto get64 = [](const uint32_t src[16], int w) -> uint64_t {
        return ((uint64_t)src[2 * w + 1] << 32) | (uint64_t)src[2 * w];
    };

    // Generate 300 rich test beats across 12 multi-beat TLAST packets (25 beats/packet)
    const int N = 300;
    struct InBeat {
        bool tlast, clr, en;
        uint64_t a0, a1, b0, b1, u, v, tw;
        uint16_t pA, pB, tag;
    };
    struct OutBeat {
        bool tlast;
        uint64_t eProd0, eProd1, acc0, acc1, nttU, nttV, rmfe48;
        uint16_t tag;
    };

    std::vector<InBeat> inputs(N);
    std::vector<OutBeat> expected(N);
    uint64_t rng = 0xD1B54A32D192ED03ULL;
    auto next64 = [&]() {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng;
    };

    uint64_t refAcc0 = 0, refAcc1 = 0;
    for (int i = 0; i < N; i++) {
        InBeat b{};
        b.a0 = next64(); b.a1 = next64(); b.b0 = next64(); b.b1 = next64();
        b.u  = next64(); b.v  = next64(); b.tw = next64();
        b.pA = (uint16_t)(next64() & 0xFFFF);
        b.pB = (uint16_t)(next64() & 0xFFFF);
        b.tag = (uint16_t)(0xA000u + i);
        b.clr = (i % 25 == 0);              // clear GKR accumulator at start of every packet
        b.en  = (i % 7 != 3);               // mix enabled & hold beats!
        b.tlast = (i % 25 == 24);           // TLAST on every 25th beat (12 packets total)
        inputs[i] = b;

        uint64_t p0, p1;
        mul_e_ref(b.a0, b.a1, b.b0, b.b1, p0, p1);
        if (b.clr) { refAcc0 = b.en ? p0 : 0; refAcc1 = b.en ? p1 : 0; }
        else if (b.en) { refAcc0 ^= p0; refAcc1 ^= p1; }
        uint64_t tv = mul_k_ref(b.tw, b.v);
        uint64_t nu = b.u ^ tv;
        uint64_t nv = nu ^ b.v;
        uint64_t rmfe = rmfe_pack_product_ref(b.pA, b.pB);
        expected[i] = {b.tlast, p0, p1, refAcc0, refAcc1, nu, nv, rmfe, b.tag};
    }

    // Reset DUT
    dut->rst = 1;
    dut->_gen_s_axis_tvalid = 0;
    dut->_gen_s_axis_tlast  = 0;
    dut->_gen_m_axis_tready = 0;
    std::memset(dut->_gen_s_axis_tdata.data(), 0, 64);
    tick(dut);
    dut->rst = 0;

    int sendIdx = 0;
    int recvIdx = 0;
    int stallCycles = 0;
    int bubbleCycles = 0;
    int totalCycles = 0;
    bool prevStalled = false;
    bool prevOutLast = false;
    uint32_t prevOutData[16] = {0};

    // Stress loop: mix pseudo-random m_axis_tready stalls, 15-cycle burst stalls,
    // and upstream s_axis_tvalid bubbles until all 300 output beats are received!
    while (recvIdx < N && totalCycles < 5000) {
        // Compute downstream m_axis_tready schedule:
        //   - cycles 40..54 & 210..224: hard 15-cycle continuous burst stalls!
        //   - otherwise: pseudo-random ~55% ready
        bool mReady;
        if ((totalCycles >= 40 && totalCycles < 55) || (totalCycles >= 210 && totalCycles < 225)) {
            mReady = false;
        } else {
            mReady = ((next64() % 100) < 55);
        }

        // Upstream s_axis_tvalid: inject ~20% input bubbles between valid beats
        // (once asserted, AXI4-Stream source holds beat valid until accepted!)
        bool wantValid = (sendIdx < N);
        bool injectBubble = (wantValid && !prevStalled && (totalCycles % 5 == 2));
        bool sValid = wantValid && !injectBubble;

        dut->_gen_m_axis_tready = mReady ? 1 : 0;
        dut->_gen_s_axis_tvalid = sValid ? 1 : 0;
        if (sValid) {
            const InBeat& b = inputs[sendIdx];
            dut->_gen_s_axis_tlast = b.tlast ? 1 : 0;
            pack512(dut->_gen_s_axis_tdata.data(), b.a0, b.a1, b.b0, b.b1,
                    b.u, b.v, b.tw, b.clr, b.en, b.pA, b.pB, b.tag);
        } else {
            dut->_gen_s_axis_tlast = 0;
            std::memset(dut->_gen_s_axis_tdata.data(), 0, 64);
            if (wantValid) bubbleCycles++;
        }

        // Evaluate combinational outputs (s_axis_tready, m_axis_tvalid, m_axis_tdata, m_axis_tlast)
        // BEFORE rising clock edge!
        dut->clk = 0;
        dut->eval();

        // Check ARM AXI4-Stream §2.2.1 stability if previous cycle was stalled!
        if (prevStalled) {
            if (!dut->m_axis_tvalid || (bool)dut->m_axis_tlast != prevOutLast ||
                std::memcmp(dut->m_axis_tdata.data(), prevOutData, 64) != 0) {
                std::fprintf(stderr, "[FAIL] AXI4-Stream stability violated at cycle %d!\n", totalCycles);
                std::exit(1);
            }
        }

        bool fireIn  = sValid && (bool)dut->s_axis_tready;
        bool fireOut = (bool)dut->m_axis_tvalid && mReady;
        bool curStalled = (bool)dut->m_axis_tvalid && !mReady;

        if (curStalled) {
            stallCycles++;
            prevOutLast = (bool)dut->m_axis_tlast;
            std::memcpy(prevOutData, dut->m_axis_tdata.data(), 64);
        }

        if (fireOut) {
            if (recvIdx >= N) {
                std::fprintf(stderr, "[FAIL] Duplicate output beat beyond N=%d!\n", N);
                std::exit(1);
            }
            const OutBeat& w = expected[recvIdx];
            uint64_t gE0   = get64(dut->m_axis_tdata.data(), 0);
            uint64_t gE1   = get64(dut->m_axis_tdata.data(), 1);
            uint64_t gAcc0 = get64(dut->m_axis_tdata.data(), 2);
            uint64_t gAcc1 = get64(dut->m_axis_tdata.data(), 3);
            uint64_t gNU   = get64(dut->m_axis_tdata.data(), 4);
            uint64_t gNV   = get64(dut->m_axis_tdata.data(), 5);
            uint64_t gMeta = get64(dut->m_axis_tdata.data(), 6);
            uint64_t gRes  = get64(dut->m_axis_tdata.data(), 7);
            uint64_t gRmfe = gMeta & 0xFFFFFFFFFFFFULL;
            uint16_t gTag  = (uint16_t)(gMeta >> 48);
            bool     gLast = (bool)dut->m_axis_tlast;
            if (gE0 != w.eProd0 || gE1 != w.eProd1 ||
                gAcc0 != w.acc0 || gAcc1 != w.acc1 ||
                gNU != w.nttU   || gNV != w.nttV   ||
                gRmfe != w.rmfe48 || gTag != w.tag ||
                gLast != w.tlast  || gRes != 0ULL) {
                std::fprintf(stderr, "[FAIL] axi_hbm_shell beat %d (cyc %d) mismatch!\n"
                             "  eProd: (%016llx,%016llx) vs (%016llx,%016llx)\n"
                             "  acc:   (%016llx,%016llx) vs (%016llx,%016llx)\n"
                             "  ntt:   (%016llx,%016llx) vs (%016llx,%016llx)\n"
                             "  rmfe:  %012llx vs %012llx | tag: %04x vs %04x | last: %d vs %d\n",
                             recvIdx, totalCycles,
                             (unsigned long long)gE0, (unsigned long long)gE1,
                             (unsigned long long)w.eProd0, (unsigned long long)w.eProd1,
                             (unsigned long long)gAcc0, (unsigned long long)gAcc1,
                             (unsigned long long)w.acc0, (unsigned long long)w.acc1,
                             (unsigned long long)gNU, (unsigned long long)gNV,
                             (unsigned long long)w.nttU, (unsigned long long)w.nttV,
                             (unsigned long long)gRmfe, (unsigned long long)w.rmfe48,
                             gTag, w.tag, (int)gLast, (int)w.tlast);
                std::exit(1);
            }
            recvIdx++;
        }

        // Rising clock edge commits accepted beats
        dut->clk = 1;
        dut->eval();

        if (fireIn) sendIdx++;
        prevStalled = curStalled;
        totalCycles++;
    }

    if (recvIdx != N || sendIdx != N) {
        std::fprintf(stderr, "[FAIL] axi_hbm_shell incomplete: sent=%d recv=%d / %d\n", sendIdx, recvIdx, N);
        std::exit(1);
    }

    delete dut;
    std::printf("[PASS] Verilator RTL: leanvm_u280_shell.sv (AXI4-Stream 512b BACKPRESSURE STRESS: "
                "%d/300 beats, 12 TLAST packets, %d stall cyc, %d bubble cyc, %d total cyc — 0 drops, 0 dups, 100%% ARM AXI §2.2.1 stable!)\n",
                recvIdx, stallCycles, bubbleCycles, totalCycles);
}

int main() {
    test_mul_k_pipe();
    test_mul_e_pipe();
    test_unit2_gfni_rmfe();
    test_keccak_f1600_pipe();
    test_ntt_butterfly_pipe();
    test_fma_and_mac_e_pipe();
    test_leanvm_prover_tile();
    test_axi_hbm_shell_backpressure();
    std::printf("\n=== ALL 12 SPARKLE-EMITTED SYSTEMVERILOG MODULES PASSED VERILATOR CO-SIMULATION ===\n");
    return 0;
}
