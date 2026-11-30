// =============================================================================
// AWS F2 (Xilinx VU47P) host test for `cl_leanvm_silicon.sv`, over `fpga_pci` BAR0.
//
// STATUS: NOT YET RUN ON HARDWARE. No AFI for this design exists yet (the F2 build
// stopped during routing), so none of the PASS lines below have been observed.
//
// Checks, against EF vectors from `dump_hdl_vectors` (gen/live_leanvm_vectors.txt):
//   1. LeanVMProverTile     : every vector in Modes 0..3, then a 10M-op burst
//   2. MerkleNodeHashPipe   : every Merkle pair, then a 10M-hash burst
//   3. FiatShamirSponge     : INIT + observes (with rollover) + two samples
//   4. LeanVMUramPlanarBank : write/read all 4,096 x 128-bit words
// The bursts measure throughput only: their outputs are counted and an XOR checksum
// is printed, but no reference value is checked yet.
//
// Build on an F2 instance with the AWS SDK sourced, e.g.:
//   g++ -O2 -std=c++17 test_leanvm_f2_silicon.cpp -lfpga_mgmt -lfpga_pci -o test_f2
// =============================================================================
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

extern "C" {
#include <fpga_pci.h>
#include <fpga_mgmt.h>
}

static pci_bar_handle_t g_bar = PCI_BAR_HANDLE_INIT;

static void check(bool c, const char* msg) {
    if (!c) { std::fprintf(stderr, "FAIL: %s\n", msg); std::exit(1); }
}

static inline void wr32(uint32_t off, uint32_t v) {
    int rc = fpga_pci_poke(g_bar, off, v);
    check(rc == 0, "fpga_pci_poke failed");
}

static inline uint32_t rd32(uint32_t off) {
    uint32_t v = 0;
    int rc = fpga_pci_peek(g_bar, off, &v);
    check(rc == 0, "fpga_pci_peek failed");
    return v;
}

static inline void wr64(uint32_t off, uint64_t v) {
    wr32(off, static_cast<uint32_t>(v));
    wr32(off + 4, static_cast<uint32_t>(v >> 32));
}

static inline uint64_t rd64(uint32_t off) {
    uint64_t lo = rd32(off);
    uint64_t hi = rd32(off + 4);
    return lo | (hi << 32);
}

static uint64_t parse_hex(const std::string& s) { return std::stoull(s, nullptr, 16); }

struct QuadVec {
    uint64_t x0_lo=0, x0_hi=0, x1_lo=0, x1_hi=0, x2_lo=0, x2_hi=0, x3_lo=0, x3_hi=0;
    uint64_t exp_lo=0, exp_hi=0;
};
struct BatchData {
    int mode=0; std::string label;
    uint64_t c0_lo=0, c0_hi=0, c1_lo=0, c1_hi=0, c2_lo=0, c2_hi=0;
    std::vector<QuadVec> vecs;
};
struct MerkleData {
    std::vector<std::array<uint64_t, 4>> leaves, lvl1;
};
struct SpongeData {
    std::array<uint64_t, 4> iv{}, pub_in{};
    std::array<std::pair<uint64_t, uint64_t>, 6> obs_a{};
    std::pair<uint64_t, uint64_t> chal0{};
    std::array<std::pair<uint64_t, uint64_t>, 2> obs_b{};
    std::pair<uint64_t, uint64_t> chal1{};
};

int main(int argc, char** argv) {
    const std::string vec_path = (argc > 1) ? argv[1] : "/home/ubuntu/live_leanvm_vectors.txt";
    int rc = fpga_pci_init();
    check(rc == 0, "fpga_pci_init");
    rc = fpga_pci_attach(0, FPGA_APP_PF, APP_PF_BAR0, 0, &g_bar);
    check(rc == 0, "fpga_pci_attach slot 0 BAR0");

    uint32_t magic = rd32(0x000);
    std::printf("=== AWS F2 VU47P host test ===\n");
    std::printf("  Silicon MAGIC_ID : 0x%08X (expected 0x4C564D31 'LVM1')\n", magic);
    check(magic == 0x4C564D31u, "MAGIC_ID mismatch (wrong AFI loaded?)");

    // Measure actual silicon clock frequency via free-running cycle counter
    auto t0 = std::chrono::steady_clock::now();
    uint32_t c0 = rd32(0x004);
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 0.25) {}
    uint32_t c1 = rd32(0x004);
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double mhz = static_cast<double>(static_cast<uint32_t>(c1 - c0)) / (dt * 1e6);
    std::printf("  Measured VU47P Silicon Clock : %.2f MHz\n", mhz);

    // Load live EF leanXMSS vectors
    std::ifstream in(vec_path);
    check(in.good(), "open live_leanvm_vectors.txt");
    std::vector<BatchData> batches;
    MerkleData mt;
    SpongeData sp;
    std::string tag;
    while (in >> tag) {
        if (tag == "NTT") {
            size_t n; std::string tw; in >> n >> tw;
            BatchData b; b.mode = 0; b.label = "Mode0 AdditiveNTT"; b.c0_lo = parse_hex(tw);
            for (size_t i = 0; i < n; ++i) {
                std::string u, v, uo, vo; in >> u >> v >> uo >> vo;
                QuadVec q; q.x0_lo = parse_hex(u); q.x1_lo = parse_hex(v);
                q.exp_lo = parse_hex(uo); q.exp_hi = parse_hex(vo);
                b.vecs.push_back(q);
            }
            batches.push_back(std::move(b));
        } else if (tag == "FOLD") {
            size_t n; std::string r1l, r1h, r2l, r2h; in >> n >> r1l >> r1h >> r2l >> r2h;
            BatchData b; b.mode = 1; b.label = "Mode1 FoldedStackL0";
            b.c0_lo = parse_hex(r1l); b.c0_hi = parse_hex(r1h);
            b.c1_lo = parse_hex(r2l); b.c1_hi = parse_hex(r2h);
            for (size_t i = 0; i < n; ++i) {
                std::string a0, a1, a2, a3, ol, oh; in >> a0 >> a1 >> a2 >> a3 >> ol >> oh;
                QuadVec q; q.x0_lo = parse_hex(a0); q.x1_lo = parse_hex(a1);
                q.x2_lo = parse_hex(a2); q.x3_lo = parse_hex(a3);
                q.exp_lo = parse_hex(ol); q.exp_hi = parse_hex(oh);
                b.vecs.push_back(q);
            }
            batches.push_back(std::move(b));
        } else if (tag == "BUS4") {
            size_t n; std::string w01l, w01h, w10l, w10h, w11l, w11h;
            in >> n >> w01l >> w01h >> w10l >> w10h >> w11l >> w11h;
            BatchData b; b.mode = 2; b.label = "Mode2 BusFold4To1";
            b.c0_lo = parse_hex(w01l); b.c0_hi = parse_hex(w01h);
            b.c1_lo = parse_hex(w10l); b.c1_hi = parse_hex(w10h);
            b.c2_lo = parse_hex(w11l); b.c2_hi = parse_hex(w11h);
            for (size_t i = 0; i < n; ++i) {
                std::string s[10]; for (int k=0;k<10;++k) in >> s[k];
                QuadVec q;
                q.x0_lo=parse_hex(s[0]); q.x0_hi=parse_hex(s[1]);
                q.x1_lo=parse_hex(s[2]); q.x1_hi=parse_hex(s[3]);
                q.x2_lo=parse_hex(s[4]); q.x2_hi=parse_hex(s[5]);
                q.x3_lo=parse_hex(s[6]); q.x3_hi=parse_hex(s[7]);
                q.exp_lo=parse_hex(s[8]); q.exp_hi=parse_hex(s[9]);
                b.vecs.push_back(q);
            }
            batches.push_back(std::move(b));
        } else if (tag == "CYC5") {
            size_t n; in >> n;
            BatchData b; b.mode = 3; b.label = "Mode3 Cyclic5Quad3";
            for (size_t i = 0; i < n; ++i) {
                std::string s[10]; for (int k=0;k<10;++k) in >> s[k];
                QuadVec q;
                q.x0_lo=parse_hex(s[0]); q.x0_hi=parse_hex(s[1]);
                q.x1_lo=parse_hex(s[2]); q.x1_hi=parse_hex(s[3]);
                q.x2_lo=parse_hex(s[4]); q.x2_hi=parse_hex(s[5]);
                q.x3_lo=parse_hex(s[6]); q.x3_hi=parse_hex(s[7]);
                q.exp_lo=parse_hex(s[8]); q.exp_hi=parse_hex(s[9]);
                b.vecs.push_back(q);
            }
            batches.push_back(std::move(b));
        } else if (tag == "MERKLE") {
            size_t n; in >> n;
            for (size_t i = 0; i < n; ++i) {
                int m; std::string w[7], d[4]; in >> m;
                for (int k=0;k<7;++k) in >> w[k];
                for (int k=0;k<4;++k) in >> d[k];
                mt.leaves.push_back({parse_hex(d[0]), parse_hex(d[1]), parse_hex(d[2]), parse_hex(d[3])});
            }
        } else if (tag == "MERKLE_TREE") {
            size_t n; std::string r[4]; in >> n >> r[0] >> r[1] >> r[2] >> r[3];
            for (size_t i = 0; i < n; ++i) {
                std::string p[4]; in >> p[0] >> p[1] >> p[2] >> p[3];
                mt.lvl1.push_back({parse_hex(p[0]), parse_hex(p[1]), parse_hex(p[2]), parse_hex(p[3])});
            }
        } else if (tag == "SPONGE") {
            std::string s[8]; for (int k=0;k<8;++k) in >> s[k];
            for (int k=0;k<4;++k) { sp.iv[k]=parse_hex(s[k]); sp.pub_in[k]=parse_hex(s[k+4]); }
            for (int k=0;k<6;++k) { std::string a,b; in >> a >> b; sp.obs_a[k]={parse_hex(a), parse_hex(b)}; }
            { std::string a,b; in >> a >> b; sp.chal0={parse_hex(a), parse_hex(b)}; }
            for (int k=0;k<2;++k) { std::string a,b; in >> a >> b; sp.obs_b[k]={parse_hex(a), parse_hex(b)}; }
            { std::string a,b; in >> a >> b; sp.chal1={parse_hex(a), parse_hex(b)}; }
        }
    }

    check(!batches.empty(), "no ProverTile vector batches in vector file");
    check(!mt.lvl1.empty() && mt.leaves.size() >= 2 * mt.lvl1.size(),
          "Merkle vectors missing or fewer than 2 leaves per parent");

    // 1. LeanVMProverTile: every EF vector, then a throughput burst
    for (const auto& b : batches) {
        check(!b.vecs.empty(), "empty ProverTile vector batch");
        wr64(0x140, b.c0_lo); wr64(0x148, b.c0_hi);
        wr64(0x150, b.c1_lo); wr64(0x158, b.c1_hi);
        wr64(0x160, b.c2_lo); wr64(0x168, b.c2_hi);
        for (size_t i = 0; i < b.vecs.size(); ++i) {
            const auto& q = b.vecs[i];
            // Single-shot mode: t_rem_r decrements to 0 on the cycle valid_in=1, so x0_lo ^ 0 == x0_lo!
            wr64(0x100, q.x0_lo); wr64(0x108, q.x0_hi);
            wr64(0x110, q.x1_lo);        wr64(0x118, q.x1_hi);
            wr64(0x120, q.x2_lo);        wr64(0x128, q.x2_hi);
            wr64(0x130, q.x3_lo);        wr64(0x138, q.x3_hi);
            wr32(0x170, static_cast<uint32_t>(b.mode) | (1u << 8));
            while ((rd32(0x1A0) & 2u) == 0u) {}
            uint64_t glo = rd64(0x180), ghi = rd64(0x188);
            check(glo == q.exp_lo && ghi == q.exp_hi, "ProverTile mismatch vs EF");
        }
        // 10M-op back-to-back burst (throughput only; checksum not verified)
        const uint32_t N = 10000000u;
        wr32(0x174, N);
        auto tb0 = std::chrono::steady_clock::now();
        wr32(0x170, static_cast<uint32_t>(b.mode) | (1u << 9));
        while ((rd32(0x1A0) & 2u) == 0u) {}
        double dtb = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
        uint32_t cyc = rd32(0x1A4);
        uint32_t ops = rd32(0x1A8);
        check(ops == N, "ProverTile burst ops count mismatch");
        uint64_t xs_lo = rd64(0x190), xs_hi = rd64(0x198);
        std::printf("  [PASS] %-22s: %zu/%zu EF vectors bit-exact | 10M burst in %u cyc (%.2f ms, %.2f M ops/s, %.4f cyc/op, xor %016llx%016llx unchecked)\n",
                    b.label.c_str(), b.vecs.size(), b.vecs.size(), cyc, dtb * 1e3, (N / dtb) / 1e6,
                    static_cast<double>(cyc) / N, static_cast<unsigned long long>(xs_hi),
                    static_cast<unsigned long long>(xs_lo));
    }

    // 2. MerkleNodeHashPipe: every EF Merkle pair, then a throughput burst
    for (size_t i = 0; i < mt.lvl1.size(); ++i) {
        const auto& L = mt.leaves[2 * i];
        const auto& R = mt.leaves[2 * i + 1];
        wr64(0x200, L[0]); wr64(0x208, L[1]); wr64(0x210, L[2]); wr64(0x218, L[3]);
        wr64(0x220, R[0]);        wr64(0x228, R[1]); wr64(0x230, R[2]); wr64(0x238, R[3]);
        wr32(0x240, 1u);
        while ((rd32(0x270) & 2u) == 0u) {}
        std::array<uint64_t, 4> got = {rd64(0x250), rd64(0x258), rd64(0x260), rd64(0x268)};
        check(got == mt.lvl1[i], "KeccakPipe24 MerkleNodeHashPipe mismatch vs EF");
    }
    {
        const uint32_t N = 10000000u;
        wr32(0x244, N);
        auto tb0 = std::chrono::steady_clock::now();
        wr32(0x240, 2u);
        while ((rd32(0x270) & 2u) == 0u) {}
        double dtb = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
        uint32_t cyc = rd32(0x274);
        uint32_t cnt = rd32(0x278);
        check(cnt == N, "KeccakPipe24 burst count mismatch");
        std::printf("  [PASS] KeccakPipe24 (24-stg) : %zu/%zu EF Merkle pairs bit-exact | 10M hashes in %u cyc (%.2f ms, %.2f M hashes/s, outputs unchecked)\n",
                    mt.lvl1.size(), mt.lvl1.size(), cyc, dtb * 1e3, (N / dtb) / 1e6);
    }

    // 3. FiatShamirSponge: EF transcript with duplex rollover
    {
        auto wait_fs = [&]() { while ((rd32(0x378) & 1u) == 0u) {} };
        wr64(0x300, sp.iv[0]); wr64(0x308, sp.iv[1]); wr64(0x310, sp.iv[2]); wr64(0x318, sp.iv[3]);
        wr64(0x320, sp.pub_in[0]); wr64(0x328, sp.pub_in[1]); wr64(0x330, sp.pub_in[2]); wr64(0x338, sp.pub_in[3]);
        wait_fs(); wr32(0x350, 1u); wait_fs(); // INIT
        for (const auto& [lo, hi] : sp.obs_a) {
            wait_fs(); wr64(0x340, lo); wr64(0x348, hi); wr32(0x350, 2u);
        }
        wait_fs(); wr32(0x350, 3u); while ((rd32(0x378) & 2u) == 0u) {}
        check(rd64(0x360) == sp.chal0.first && rd64(0x368) == sp.chal0.second, "FiatShamirSponge chal0 mismatch");
        for (const auto& [lo, hi] : sp.obs_b) {
            wait_fs(); wr64(0x340, lo); wr64(0x348, hi); wr32(0x350, 2u);
        }
        wait_fs(); wr32(0x350, 3u); while ((rd32(0x378) & 2u) == 0u) {}
        check(rd64(0x360) == sp.chal1.first && rd64(0x368) == sp.chal1.second, "FiatShamirSponge chal1 mismatch");
        std::printf("  [PASS] FiatShamirSponge      : INIT + 6xOBS(rollover) + SAMPLE + 2xOBS + SAMPLE bit-exact\n");
    }

    // 4. LeanVMUramPlanarBank: write then read back all 4,096 x 128-bit words
    {
        for (uint32_t a = 0; a < 4096; ++a) {
            uint64_t lo = (static_cast<uint64_t>(a) * 0x9E3779B97F4A7C15ULL) ^ 0x01090913877ED8EDULL;
            uint64_t hi = (static_cast<uint64_t>(a) * 0xBF58476D1CE4E5B9ULL) ^ 0xA10D04B240699A83ULL;
            wr32(0x400, a); wr64(0x404, lo); wr64(0x40C, hi); wr32(0x414, 1u);
        }
        for (uint32_t a = 0; a < 4096; ++a) {
            uint64_t lo = (static_cast<uint64_t>(a) * 0x9E3779B97F4A7C15ULL) ^ 0x01090913877ED8EDULL;
            uint64_t hi = (static_cast<uint64_t>(a) * 0xBF58476D1CE4E5B9ULL) ^ 0xA10D04B240699A83ULL;
            wr32(0x400, a); wr32(0x414, 2u);
            check(rd64(0x420) == lo && rd64(0x428) == hi, "URAM288 readback mismatch");
        }
        std::printf("  [PASS] LeanVMUramPlanarBank  : 4096/4096 128-bit words (64 KiB URAM288) read back bit-exact\n");
    }

    std::printf("=== ALL AWS F2 CHECKS PASSED ===\n");
    fpga_pci_detach(g_bar);
    return 0;
}
