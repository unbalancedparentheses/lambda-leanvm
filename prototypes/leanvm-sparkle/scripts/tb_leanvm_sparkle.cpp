// Real RTL Co-Simulation Testbench (Verilator) for Sparkle-Emitted SystemVerilog
//
// Verifies the Sparkle-synthesized SystemVerilog netlists directly against
// repos/leanVM's exact Rust reference vectors:
//   1. mul_k_pipe.sv         — K = GF(2)[x]/(x^64 + x^4 + x^3 + x + 1) (all 3 K_VECTORS + corners)
//   2. mul_e_pipe.sv         — E = K[y]/(y^2 + x*y + 1) (all 4 E_VECTORS + y^2 = x*y + 1)
//   3. gf2p8_affine.sv       — Programmable GF2P8AFFINEQB
//   4. gf2p8_affine_eval0.sv — Constant-matrix EVAL_LO[0]
//   5. gf2p8_mul.sv          — Exhaustive ALL 65,536 pairs of GF(2^8) mod 0x1B!
//   6. rmfe_pack_product.sv  — 6-point RMFE pack evaluation + product
//   7. keccak_f1600_pipe.sv  — Full 24-stage pipelined Keccak-f[1600] (Ethereum keccak256("")!)

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "VLeanVMSparkle_FieldTower_synth_mulKPipe.h"
#include "VLeanVMSparkle_FieldTower_synth_mulEPipe.h"
#include "VLeanVMSparkle_AffineGFNI_synth_gf2p8Affine.h"
#include "VLeanVMSparkle_AffineGFNI_synth_gf2p8AffineConstEval0.h"
#include "VLeanVMSparkle_AffineGFNI_synth_gf2p8Mul.h"
#include "VLeanVMSparkle_AffineGFNI_synth_rmfePackProduct.h"
#include "VLeanVMSparkle_KeccakPipe_synth_keccakF1600Pipe.h"

template <typename T>
static void tick(T* dut) {
    dut->clk = 0;
    dut->eval();
    dut->clk = 1;
    dut->eval();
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
        uint8_t v = x & row;
        uint8_t par = (uint8_t)(__builtin_parity(v) & 1);
        out |= (uint8_t)(par << k);
    }
    return out;
}

static void test_mul_k_pipe() {
    auto* dut = new VLeanVMSparkle_FieldTower_synth_mulKPipe;
    dut->rst = 1;
    dut->_gen_a = 0;
    dut->_gen_b = 0;
    tick(dut);
    dut->rst = 0;

    // Exact K_VECTORS from repos/leanVM/crates/verifier/src/field.rs:266
    struct VecK { uint64_t a, b, want; };
    const VecK vecs[] = {
        {0x01090913877ED8EDULL, 0x66AB35AC2768468FULL, 0x50C4519DC383744AULL},
        {0xA7715AE18F12A3B5ULL, 0x05743059F43FA4F5ULL, 0xEB64CD9CD9CDA6DFULL},
        {0xBD3EFB4705E79DDDULL, 0x3AFF618604DE4AE0ULL, 0xC3D7A95FA9CB59BBULL},
        {0xFFFFFFFFFFFFFFFFULL, 0x0000000000000001ULL, 0xFFFFFFFFFFFFFFFFULL},
        {0x8000000000000000ULL, 0x0000000000000002ULL, 0x000000000000001BULL}, // x^63 * x = x^64 = 0x1B
    };
    const int N = (int)(sizeof(vecs) / sizeof(vecs[0]));

    // Stream back-to-back (1 mul/cycle!) and verify 2-cycle pipeline latency!
    // Rising edge at cyc=0 latches stage 1; rising edge at cyc=1 latches stage 2 (output).
    for (int cyc = 0; cyc < N + 1; cyc++) {
        if (cyc < N) {
            dut->_gen_a = vecs[cyc].a;
            dut->_gen_b = vecs[cyc].b;
        } else {
            dut->_gen_a = 0;
            dut->_gen_b = 0;
        }
        tick(dut);
        if (cyc >= 1) {
            int idx = cyc - 1;
            if (dut->out != vecs[idx].want) {
                std::fprintf(stderr, "[FAIL] mul_k_pipe vec %d: got 0x%016llx want 0x%016llx\n",
                             idx, (unsigned long long)dut->out, (unsigned long long)vecs[idx].want);
                std::exit(1);
            }
        }
    }
    delete dut;
    std::printf("[PASS] Verilator RTL: mul_k_pipe.sv (2-stage, 1 K-mul/cycle, %d/5 leanVM vectors)\n", N);
}

static void test_mul_e_pipe() {
    auto* dut = new VLeanVMSparkle_FieldTower_synth_mulEPipe;
    dut->rst = 1;
    dut->_gen_a0 = dut->_gen_a1 = dut->_gen_b0 = dut->_gen_b1 = 0;
    tick(dut);
    dut->rst = 0;

    // Exact E_VECTORS from repos/leanVM/crates/verifier/src/field.rs:274 + y^2 = x*y + 1
    struct VecE { uint64_t a0, a1, b0, b1, c0, c1; };
    const VecE vecs[] = {
        {0x8A1D921CA352A3C3ULL, 0xA10D04B240699A83ULL,
         0x936D4747AB0E6D1CULL, 0xE46AB5ADB68F9C7DULL,
         0xFBBFFA3000B331C0ULL, 0xBF494D14CE4EADF8ULL},
        {0x4CED30628E0CD071ULL, 0xC694494E11044370ULL,
         0x079184601CBC456DULL, 0xC2B90E2D4A7ACB31ULL,
         0x1DF92A5BBF394F60ULL, 0x4F9871091371B5D2ULL},
        {0x1F7678795F345FF4ULL, 0xD584A285E92195E8ULL,
         0xA4FAB233B7895F8EULL, 0xE8C4546870EFC3E0ULL,
         0x39944740FAB79B32ULL, 0x677A979829FC8FEAULL},
        {0xF8A7E4E12A61D563ULL, 0x852495966643D5C8ULL,
         0x5B2495D1EB090346ULL, 0x786D6F68D7273A2FULL,
         0x6617B862C301FCA8ULL, 0x1EDAE1E051362791ULL},
        {0x0ULL, 0x1ULL, 0x0ULL, 0x1ULL, 0x1ULL, 0x2ULL}, // y * y = 1 + x*y
    };
    const int N = (int)(sizeof(vecs) / sizeof(vecs[0]));

    // Stream back-to-back (1 full 128-bit E-mul/cycle!) and verify 3-cycle pipeline latency!
    // Rising edge at cyc=0 -> stage 1; cyc=1 -> stage 2; cyc=2 -> stage 3 (output).
    for (int cyc = 0; cyc < N + 2; cyc++) {
        if (cyc < N) {
            dut->_gen_a0 = vecs[cyc].a0;
            dut->_gen_a1 = vecs[cyc].a1;
            dut->_gen_b0 = vecs[cyc].b0;
            dut->_gen_b1 = vecs[cyc].b1;
        } else {
            dut->_gen_a0 = dut->_gen_a1 = dut->_gen_b0 = dut->_gen_b1 = 0;
        }
        tick(dut);
        if (cyc >= 2) {
            int idx = cyc - 2;
            uint64_t got_c0 = ((uint64_t)dut->out[1] << 32) | (uint64_t)dut->out[0];
            uint64_t got_c1 = ((uint64_t)dut->out[3] << 32) | (uint64_t)dut->out[2];
            if (got_c0 != vecs[idx].c0 || got_c1 != vecs[idx].c1) {
                std::fprintf(stderr, "[FAIL] mul_e_pipe vec %d: got (%016llx, %016llx) want (%016llx, %016llx)\n",
                             idx, (unsigned long long)got_c0, (unsigned long long)got_c1,
                             (unsigned long long)vecs[idx].c0, (unsigned long long)vecs[idx].c1);
                std::exit(1);
            }
        }
    }
    delete dut;
    std::printf("[PASS] Verilator RTL: mul_e_pipe.sv (3-stage Karatsuba, 1 E-mul/cycle, %d/5 leanVM vectors)\n", N);
}

static void test_unit2_gfni_rmfe() {
    // 1. Exhaustive ALL 65,536 pairs on gf2p8_mul.sv!
    {
        auto* dut = new VLeanVMSparkle_AffineGFNI_synth_gf2p8Mul;
        dut->rst = 1; dut->_gen_a = 0; dut->_gen_b = 0; tick(dut);
        dut->rst = 0;
        for (int a = 0; a < 256; a++) {
            for (int b = 0; b < 256; b++) {
                dut->_gen_a = (uint8_t)a;
                dut->_gen_b = (uint8_t)b;
                tick(dut);
                uint8_t want = gf2p8_mul_ref((uint8_t)a, (uint8_t)b);
                if (dut->out != want) {
                    std::fprintf(stderr, "[FAIL] gf2p8_mul (%d,%d): got %u want %u\n", a, b, dut->out, want);
                    std::exit(1);
                }
            }
        }
        delete dut;
        std::printf("[PASS] Verilator RTL: gf2p8_mul.sv (EXHAUSTIVE 65,536/65,536 GF(2^8) pairs)\n");
    }

    // 2. Programmable gf2p8_affine.sv & constant gf2p8_affine_eval0.sv across all 256 bytes!
    {
        auto* dutA = new VLeanVMSparkle_AffineGFNI_synth_gf2p8Affine;
        auto* dutC = new VLeanVMSparkle_AffineGFNI_synth_gf2p8AffineConstEval0;
        const uint64_t eval0 = 0xB1C3F4AC1439EE33ULL;
        dutA->rst = 1; dutC->rst = 1; tick(dutA); tick(dutC);
        dutA->rst = 0; dutC->rst = 0;
        for (int x = 0; x < 256; x++) {
            dutA->_gen_x = (uint8_t)x;
            dutA->_gen_mat = eval0;
            dutC->_gen_x = (uint8_t)x;
            tick(dutA);
            tick(dutC);
            uint8_t want = gf2p8_affine_ref((uint8_t)x, eval0);
            if (dutA->out != want || dutC->out != want) {
                std::fprintf(stderr, "[FAIL] gf2p8_affine x=%d: A=%u C=%u want=%u\n", x, dutA->out, dutC->out, want);
                std::exit(1);
            }
        }
        delete dutA;
        delete dutC;
        std::printf("[PASS] Verilator RTL: gf2p8_affine.sv & gf2p8_affine_eval0.sv (all 256/256 bytes match)\n");
    }

    // 3. 1-cycle 6-point RMFE product tile rmfe_pack_product.sv!
    {
        static const uint64_t EVAL_LO[6] = {
            0xB1C3F4AC1439EE33ULL, 0xEA052F8AF7DE69DFULL, 0x111F8BED769188DBULL,
            0xC5A8B1F066655A70ULL, 0x07FE2264BC5137D5ULL, 0xFFE25AEA03558ADAULL
        };
        static const uint64_t EVAL_HI[6] = {
            0xAE46CBA38012BE5BULL, 0xF87844337AA29216ULL, 0xD9B2E5A30B3B818EULL,
            0xB5C254ADC9A2B7DFULL, 0xEB113FD07267A64CULL, 0x7AB0487A14AD04FBULL
        };
        auto* dut = new VLeanVMSparkle_AffineGFNI_synth_rmfePackProduct;
        dut->rst = 1; dut->_gen_a = 0; dut->_gen_b = 0; tick(dut);
        dut->rst = 0;
        uint32_t rng = 0x12345678u;
        for (int i = 0; i < 1000; i++) {
            rng = rng * 1664525u + 1013904223u;
            uint16_t a = (uint16_t)(rng & 0xFFFF);
            uint16_t b = (uint16_t)(rng >> 16);
            dut->_gen_a = a;
            dut->_gen_b = b;
            tick(dut);
            uint64_t got = dut->out;
            for (int pt = 0; pt < 6; pt++) {
                uint8_t va = gf2p8_affine_ref(a & 0xFF, EVAL_LO[pt]) ^ gf2p8_affine_ref(a >> 8, EVAL_HI[pt]);
                uint8_t vb = gf2p8_affine_ref(b & 0xFF, EVAL_LO[pt]) ^ gf2p8_affine_ref(b >> 8, EVAL_HI[pt]);
                uint8_t want = gf2p8_mul_ref(va, vb);
                uint8_t got_pt = (uint8_t)((got >> (8 * pt)) & 0xFF);
                if (got_pt != want) {
                    std::fprintf(stderr, "[FAIL] rmfe_pack_product i=%d pt=%d: got %02x want %02x\n", i, pt, got_pt, want);
                    std::exit(1);
                }
            }
        }
        delete dut;
        std::printf("[PASS] Verilator RTL: rmfe_pack_product.sv (1,000 random 16-bit RMFE packs x 6 GF(2^8) points)\n");
    }
}

static void set_keccak_inputs(VLeanVMSparkle_KeccakPipe_synth_keccakF1600Pipe* dut, const uint64_t s[25]) {
    dut->_gen_i0  = s[0];  dut->_gen_i1  = s[1];  dut->_gen_i2  = s[2];  dut->_gen_i3  = s[3];  dut->_gen_i4  = s[4];
    dut->_gen_i5  = s[5];  dut->_gen_i6  = s[6];  dut->_gen_i7  = s[7];  dut->_gen_i8  = s[8];  dut->_gen_i9  = s[9];
    dut->_gen_i10 = s[10]; dut->_gen_i11 = s[11]; dut->_gen_i12 = s[12]; dut->_gen_i13 = s[13]; dut->_gen_i14 = s[14];
    dut->_gen_i15 = s[15]; dut->_gen_i16 = s[16]; dut->_gen_i17 = s[17]; dut->_gen_i18 = s[18]; dut->_gen_i19 = s[19];
    dut->_gen_i20 = s[20]; dut->_gen_i21 = s[21]; dut->_gen_i22 = s[22]; dut->_gen_i23 = s[23]; dut->_gen_i24 = s[24];
}

static void test_keccak_f1600_pipe() {
    auto* dut = new VLeanVMSparkle_KeccakPipe_synth_keccakF1600Pipe;
    uint64_t zero[25] = {0};
    dut->rst = 1;
    set_keccak_inputs(dut, zero);
    tick(dut);
    dut->rst = 0;

    // Input 0: Ethereum Keccak-256("") padded 136-byte block:
    // byte 0 = 0x01, byte 135 = 0x80 -> lane 0 = 0x01, lane 16 = 0x8000000000000000
    // Expected digest: c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470
    uint64_t eth_empty[25] = {0};
    eth_empty[0]  = 0x0000000000000001ULL;
    eth_empty[16] = 0x8000000000000000ULL;

    // Input 1 (back-to-back next cycle!): Ethereum Keccak-256([0x00]) (len=1 vector from hash.rs:136):
    // byte 0 = 0x00, byte 1 = 0x01, byte 135 = 0x80 -> lane 0 = 0x0100, lane 16 = 0x8000000000000000
    // Expected digest: bc36789e7a1e281436464229828f817d6612f7b477d66591ff96a9e064bcc98a
    uint64_t eth_one[25] = {0};
    eth_one[0]  = 0x0000000000000100ULL;
    eth_one[16] = 0x8000000000000000ULL;

    auto format_digest = [](uint64_t l0, uint64_t l1, uint64_t l2, uint64_t l3, char out[65]) {
        uint64_t lanes[4] = {l0, l1, l2, l3};
        for (int i = 0; i < 4; i++) {
            for (int b = 0; b < 8; b++) {
                std::snprintf(out + 2 * (8 * i + b), 3, "%02x", (unsigned)((lanes[i] >> (8 * b)) & 0xFF));
            }
        }
        out[64] = '\0';
    };

    for (int cyc = 0; cyc < 26; cyc++) {
        if (cyc == 0) set_keccak_inputs(dut, eth_empty);
        else if (cyc == 1) set_keccak_inputs(dut, eth_one);
        else set_keccak_inputs(dut, zero);

        tick(dut);

        if (cyc == 23) {
            // After 24 rising edges (cyc 0..23), eth_empty emerges!
            char got[65];
            format_digest(dut->l0, dut->l1, dut->l2, dut->l3, got);
            const char* want = "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470";
            if (std::strcmp(got, want) != 0) {
                std::fprintf(stderr, "[FAIL] keccak_f1600_pipe(\"\"): got %s want %s\n", got, want);
                std::exit(1);
            }
        }
        if (cyc == 24) {
            // One cycle later (1 perm/cycle throughput!), eth_one emerges!
            char got[65];
            format_digest(dut->l0, dut->l1, dut->l2, dut->l3, got);
            const char* want = "bc36789e7a1e281436464229828f817d6612f7b477d66591ff96a9e064bcc98a";
            if (std::strcmp(got, want) != 0) {
                std::fprintf(stderr, "[FAIL] keccak_f1600_pipe([0x00]): got %s want %s\n", got, want);
                std::exit(1);
            }
        }
    }
    delete dut;
    std::printf("[PASS] Verilator RTL: keccak_f1600_pipe.sv (24-stage, 1 perm/cycle back-to-back Ethereum Keccak-256(\"\") & Keccak-256([0x00]))\n");
}

int main() {
    test_mul_k_pipe();
    test_mul_e_pipe();
    test_unit2_gfni_rmfe();
    test_keccak_f1600_pipe();
    std::printf("\n=== ALL VERILATOR RTL CO-SIMULATION TESTS PASSED ===\n");
    return 0;
}
