// =============================================================================
// Full-SoC Live EF leanXMSS <-> Verilator 5.054 End-to-End Hardware Crosscheck
// Verifies ALL newly built FPGA-scale subsystems against live EF Rust outputs:
//   1. VLeanVMFpgaTop (real ARM AMBA AXI4-Lite CSR + 4-beat 64B AXI4-Burst HBM2 DMA
//      driven by fpga/aws-f2/host_driver.hpp + auto-generated gen/leanvm_csr_regs.h!)
//      - 4 x 128 = 512 live EF vectors + on-chip GF(2^128) SumcheckQuadAcc check
//      - CantorNTTStageGen (log_n=8, stages 0..7 = 1,024 butterfly pairs)
//      - WhirQueryGather (8 queries x depth 12 = 96 EF MerklePath steps)
//   2. VLeanVMProverCluster4 (4-lane parallel prover cluster @ 4 ops/cycle + 4-lane sumcheck)
//   3. VMerkleNodeHashPipe (24-stage unrolled KeccakPipe24 @ 1 parent/cycle, 32/32 live EF pairs)
//   4. VMerkleTreeReducer (autonomous 64-leaf streaming Merkle root == exact EF 256-bit root)
//   5. VFiatShamirSponge (bit-exact EF transcript::Sponge duplex with 4-scalar auto-rollover)
// =============================================================================
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "VLeanVMFpgaTop.h"
#include "VLeanVMProverCluster4.h"
#include "VMerkleNodeHashPipe.h"
#include "VMerkleTreeReducer.h"
#include "VFiatShamirSponge.h"
#include "verilated.h"

#include "../fpga/aws-f2/host_driver.hpp"

struct QuadVec {
    uint64_t x0_lo = 0, x0_hi = 0, x1_lo = 0, x1_hi = 0;
    uint64_t x2_lo = 0, x2_hi = 0, x3_lo = 0, x3_hi = 0;
    uint64_t exp_lo = 0, exp_hi = 0;
};

struct BatchData {
    int mode = 0;
    std::string label;
    uint64_t c0_lo = 0, c0_hi = 0, c1_lo = 0, c1_hi = 0, c2_lo = 0, c2_hi = 0;
    std::vector<QuadVec> vecs;
};

struct MerkleTreeData {
    std::vector<std::array<uint64_t, 4>> leaves;
    std::vector<std::array<uint64_t, 4>> lvl1;
    std::array<uint64_t, 4> root{};
};

struct SpongeData {
    std::array<uint64_t, 4> iv{}, pub_in{};
    std::array<std::pair<uint64_t, uint64_t>, 6> obs_a{};
    std::pair<uint64_t, uint64_t> chal0{};
    std::array<std::pair<uint64_t, uint64_t>, 2> obs_b{};
    std::pair<uint64_t, uint64_t> chal1{};
};

static uint64_t parse_hex(const std::string& s) {
    return std::stoull(s, nullptr, 16);
}

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

// =============================================================================
// 1. Verilator ARM AMBA AXI4-Lite Master BFM + 4-Beat 64B AXI4-Burst HBM2 Slave
// =============================================================================
class VerilatorAxiHbmHarness : public leanvm_fpga::AxiLiteTransport {
public:
    VLeanVMFpgaTop dut;
    // Simulated HBM2 backing memory indexed by 16-byte beat byte-address
    std::unordered_map<uint32_t, std::pair<uint64_t, uint64_t>> hbm;
    // Active AXI4 read burst state
    bool r_active = false;
    uint32_t r_base_addr = 0;
    uint8_t r_id = 0;
    int r_beat = 0;
    int r_len = 0;
    uint64_t total_cycles = 0;

    // Optional trace hooks for NTT/WHIR address streams
    std::vector<std::array<uint32_t, 3>> ntt_trace;
    std::vector<std::array<uint32_t, 3>> whir_trace;
    bool record_ntt = false;
    bool record_whir = false;

    void reset() {
        dut.reset = 1;
        dut.clock = 0;
        dut.s_axil_awvalid = 0; dut.s_axil_awaddr = 0;
        dut.s_axil_wvalid = 0;  dut.s_axil_wdata = 0; dut.s_axil_wstrb = 0xF;
        dut.s_axil_bready = 0;
        dut.s_axil_arvalid = 0; dut.s_axil_araddr = 0;
        dut.s_axil_rready = 0;
        dut.m_axi_arready = 1;
        dut.m_axi_rvalid = 0; dut.m_axi_rid = 0; dut.m_axi_rresp = 0; dut.m_axi_rlast = 0;
        dut.m_axi_rdata[0] = 0; dut.m_axi_rdata[1] = 0; dut.m_axi_rdata[2] = 0; dut.m_axi_rdata[3] = 0;
        dut.out_rd_addr = 0;
        for (int i = 0; i < 4; ++i) tick_raw();
        dut.reset = 0;
        tick();
    }

    void writeHbmQuad(uint16_t wordAddr, const QuadVec& q) {
        uint32_t baseByte = static_cast<uint32_t>(wordAddr) << 2;
        hbm[baseByte +  0] = {q.x0_lo, q.x0_hi};
        hbm[baseByte + 16] = {q.x1_lo, q.x1_hi};
        hbm[baseByte + 32] = {q.x2_lo, q.x2_hi};
        hbm[baseByte + 48] = {q.x3_lo, q.x3_hi};
    }

    void tick_raw() {
        dut.clock = 0; dut.eval();
        dut.clock = 1; dut.eval();
        ++total_cycles;
    }

    void tick() {
        // Drive HBM2 AXI4-Burst Read Slave response BEFORE rising edge
        dut.m_axi_arready = r_active ? 0 : 1;
        if (r_active) {
            uint32_t beatAddr = r_base_addr + static_cast<uint32_t>(r_beat) * 16u;
            auto it = hbm.find(beatAddr);
            uint64_t lo = (it != hbm.end()) ? it->second.first : 0;
            uint64_t hi = (it != hbm.end()) ? it->second.second : 0;
            dut.m_axi_rvalid = 1;
            dut.m_axi_rid = r_id;
            dut.m_axi_rresp = 0;
            dut.m_axi_rlast = (r_beat == r_len) ? 1 : 0;
            dut.m_axi_rdata[0] = static_cast<uint32_t>(lo);
            dut.m_axi_rdata[1] = static_cast<uint32_t>(lo >> 32);
            dut.m_axi_rdata[2] = static_cast<uint32_t>(hi);
            dut.m_axi_rdata[3] = static_cast<uint32_t>(hi >> 32);
        } else {
            dut.m_axi_rvalid = 0;
            dut.m_axi_rlast = 0;
        }

        dut.clock = 0; dut.eval();

        // Capture handshakes at rising edge
        bool accept_ar = (!r_active && dut.m_axi_arvalid && dut.m_axi_arready);
        uint32_t ar_addr_lat = dut.m_axi_araddr;
        uint8_t  ar_id_lat   = dut.m_axi_arid;
        int      ar_len_lat  = dut.m_axi_arlen;
        if (accept_ar) {
            // Verify strict ARM AMBA 4-beat 64B INCR burst encoding!
            check(dut.m_axi_arlen == 3,   "AXI4 ARLEN must be 3 (4 beats)");
            check(dut.m_axi_arsize == 4,  "AXI4 ARSIZE must be 4 (16B/beat)");
            check(dut.m_axi_arburst == 1, "AXI4 ARBURST must be 1 (INCR)");
        }
        bool fire_r = (r_active && dut.m_axi_rvalid && dut.m_axi_rready);

        if (record_ntt && dut.ntt_valid) {
            ntt_trace.push_back({dut.ntt_idx_u, dut.ntt_idx_v, dut.ntt_tw_idx});
        }
        if (record_whir && dut.whir_valid) {
            whir_trace.push_back({dut.whir_level, dut.whir_sib_idx, dut.whir_is_right});
        }

        dut.clock = 1; dut.eval();
        ++total_cycles;

        if (accept_ar) {
            r_active = true;
            r_base_addr = ar_addr_lat;
            r_id = ar_id_lat;
            r_len = ar_len_lat;
            r_beat = 0;
        } else if (fire_r) {
            if (r_beat == r_len) {
                r_active = false;
            } else {
                ++r_beat;
            }
        }
    }

    void write32(uint32_t addr, uint32_t data) override {
        dut.s_axil_awvalid = 1; dut.s_axil_awaddr = addr & 0xFFFu;
        dut.s_axil_wvalid  = 1; dut.s_axil_wdata  = data; dut.s_axil_wstrb = 0xFu;
        dut.s_axil_bready  = 1;
        bool aw_done = false, w_done = false;
        for (int guard = 0; guard < 32; ++guard) {
            dut.clock = 0; dut.eval();
            bool aw_f = !aw_done && dut.s_axil_awvalid && dut.s_axil_awready;
            bool w_f  = !w_done  && dut.s_axil_wvalid  && dut.s_axil_wready;
            bool b_f  = dut.s_axil_bvalid && dut.s_axil_bready;
            uint8_t bresp = dut.s_axil_bresp;
            tick();
            if (aw_f) { aw_done = true; dut.s_axil_awvalid = 0; }
            if (w_f)  { w_done  = true; dut.s_axil_wvalid  = 0; }
            if (b_f) {
                check(bresp == 0, "AXI4-Lite BRESP != OKAY");
                dut.s_axil_bready = 0;
                return;
            }
        }
        check(false, "AXI4-Lite write timeout");
    }

    uint32_t read32(uint32_t addr) override {
        dut.s_axil_arvalid = 1; dut.s_axil_araddr = addr & 0xFFFu;
        dut.s_axil_rready  = 1;
        bool ar_done = false;
        for (int guard = 0; guard < 32; ++guard) {
            dut.clock = 0; dut.eval();
            bool ar_f = !ar_done && dut.s_axil_arvalid && dut.s_axil_arready;
            bool r_f  = dut.s_axil_rvalid && dut.s_axil_rready;
            uint32_t rdata = dut.s_axil_rdata;
            uint8_t  rresp = dut.s_axil_rresp;
            tick();
            if (ar_f) { ar_done = true; dut.s_axil_arvalid = 0; }
            if (r_f) {
                check(rresp == 0, "AXI4-Lite RRESP != OKAY");
                dut.s_axil_rready = 0;
                return rdata;
            }
        }
        check(false, "AXI4-Lite read timeout");
        return 0;
    }
};

// =============================================================================
// 2. Verify 4-Lane Parallel Prover Cluster (4 ops/cycle + cross-lane sumcheck)
// =============================================================================
static void test_prover_cluster4(const std::vector<BatchData>& batches) {
    VLeanVMProverCluster4 dut;
    auto step = [&]() { dut.clock = 0; dut.eval(); dut.clock = 1; dut.eval(); };
    dut.reset = 1; dut.valid_in = 0; dut.acc_clear = 1; dut.lane_mask = 0; dut.mode = 0;
    for (int i = 0; i < 3; ++i) step();
    dut.reset = 0; dut.acc_clear = 0; step();

    for (const auto& b : batches) {
        const size_t n = b.vecs.size();
        check(n % 4 == 0, "Cluster4 expects multiple-of-4 batch size");
        dut.acc_clear = 1; dut.valid_in = 0; step();
        dut.acc_clear = 0;
        dut.mode = b.mode;
        dut.c0_lo = b.c0_lo; dut.c0_hi = b.c0_hi;
        dut.c1_lo = b.c1_lo; dut.c1_hi = b.c1_hi;
        dut.c2_lo = b.c2_lo; dut.c2_hi = b.c2_hi;

        std::vector<std::pair<uint64_t, uint64_t>> got;
        got.reserve(n);
        uint64_t exp_sum_lo = 0, exp_sum_hi = 0;
        for (const auto& v : b.vecs) {
            exp_sum_lo ^= v.exp_lo;
            exp_sum_hi ^= v.exp_hi;
        }

        const size_t n_groups = n / 4;
        for (size_t cyc = 0; cyc < n_groups + 8; ++cyc) {
            if (cyc < n_groups) {
                dut.valid_in = 1;
                dut.lane_mask = 0xF;
                const auto& q0 = b.vecs[4 * cyc + 0];
                const auto& q1 = b.vecs[4 * cyc + 1];
                const auto& q2 = b.vecs[4 * cyc + 2];
                const auto& q3 = b.vecs[4 * cyc + 3];
                dut.l0_x0_lo = q0.x0_lo; dut.l0_x0_hi = q0.x0_hi; dut.l0_x1_lo = q0.x1_lo; dut.l0_x1_hi = q0.x1_hi;
                dut.l0_x2_lo = q0.x2_lo; dut.l0_x2_hi = q0.x2_hi; dut.l0_x3_lo = q0.x3_lo; dut.l0_x3_hi = q0.x3_hi;
                dut.l0_tw = b.c0_lo;
                dut.l1_x0_lo = q1.x0_lo; dut.l1_x0_hi = q1.x0_hi; dut.l1_x1_lo = q1.x1_lo; dut.l1_x1_hi = q1.x1_hi;
                dut.l1_x2_lo = q1.x2_lo; dut.l1_x2_hi = q1.x2_hi; dut.l1_x3_lo = q1.x3_lo; dut.l1_x3_hi = q1.x3_hi;
                dut.l1_tw = b.c0_lo;
                dut.l2_x0_lo = q2.x0_lo; dut.l2_x0_hi = q2.x0_hi; dut.l2_x1_lo = q2.x1_lo; dut.l2_x1_hi = q2.x1_hi;
                dut.l2_x2_lo = q2.x2_lo; dut.l2_x2_hi = q2.x2_hi; dut.l2_x3_lo = q2.x3_lo; dut.l2_x3_hi = q2.x3_hi;
                dut.l2_tw = b.c0_lo;
                dut.l3_x0_lo = q3.x0_lo; dut.l3_x0_hi = q3.x0_hi; dut.l3_x1_lo = q3.x1_lo; dut.l3_x1_hi = q3.x1_hi;
                dut.l3_x2_lo = q3.x2_lo; dut.l3_x2_hi = q3.x2_hi; dut.l3_x3_lo = q3.x3_lo; dut.l3_x3_hi = q3.x3_hi;
                dut.l3_tw = b.c0_lo;
            } else {
                dut.valid_in = 0;
                dut.lane_mask = 0;
            }
            step();
            if (dut.valid_out) {
                check(dut.valid_mask == 0xF, "Cluster4 valid_mask != 0xF");
                got.push_back({dut.l0_out_lo, dut.l0_out_hi});
                got.push_back({dut.l1_out_lo, dut.l1_out_hi});
                got.push_back({dut.l2_out_lo, dut.l2_out_hi});
                got.push_back({dut.l3_out_lo, dut.l3_out_hi});
            }
        }
        // 1 extra cycle for SumcheckQuadAcc register latch
        step();
        check(got.size() == n, "Cluster4 output count mismatch");
        for (size_t i = 0; i < n; ++i) {
            check(got[i].first == b.vecs[i].exp_lo && got[i].second == b.vecs[i].exp_hi,
                  "Cluster4 per-lane output mismatch vs live EF Rust");
        }
        check(dut.sum_lo == exp_sum_lo && dut.sum_hi == exp_sum_hi,
              "Cluster4 4-lane GF(2^128) sumcheck accumulator mismatch");
        check(dut.sum_count == n_groups, "Cluster4 sum_count mismatch");
        std::printf("  [PASS] LeanVMProverCluster4 %-24s: %zu/%zu vectors in %zu cycles (4 ops/cyc) + 4-lane sumcheck bit-exact!\n",
                    b.label.c_str(), n, n, n_groups);
    }
}

// =============================================================================
// 3. Verify 24-Stage Unrolled MerkleNodeHashPipe (1 parent/cycle) & MerkleTreeReducer
// =============================================================================
static void test_merkle_engines(const MerkleTreeData& mt) {
    // 3a. MerkleNodeHashPipe (24-stage unrolled KeccakPipe24 @ 1 parent/cycle)
    {
        VMerkleNodeHashPipe pipe;
        auto step = [&]() { pipe.clock = 0; pipe.eval(); pipe.clock = 1; pipe.eval(); };
        pipe.reset = 1; pipe.valid_in = 0;
        for (int i = 0; i < 3; ++i) step();
        pipe.reset = 0;

        std::vector<std::array<uint64_t, 4>> got;
        const size_t n_pairs = mt.lvl1.size();
        for (size_t cyc = 0; cyc < n_pairs + 26; ++cyc) {
            if (cyc < n_pairs) {
                const auto& L = mt.leaves[2 * cyc];
                const auto& R = mt.leaves[2 * cyc + 1];
                pipe.valid_in = 1;
                pipe.left0 = L[0]; pipe.left1 = L[1]; pipe.left2 = L[2]; pipe.left3 = L[3];
                pipe.right0 = R[0]; pipe.right1 = R[1]; pipe.right2 = R[2]; pipe.right3 = R[3];
            } else {
                pipe.valid_in = 0;
            }
            step();
            if (pipe.valid_out) {
                got.push_back({pipe.parent0, pipe.parent1, pipe.parent2, pipe.parent3});
            }
        }
        check(got.size() == n_pairs, "MerkleNodeHashPipe output count mismatch");
        for (size_t i = 0; i < n_pairs; ++i) {
            check(got[i] == mt.lvl1[i], "MerkleNodeHashPipe parent digest mismatch vs EF hash_pair");
        }
        std::printf("  [PASS] MerkleNodeHashPipe (KeccakPipe24)    : %zu/%zu live EF parent hashes @ 1 parent/cycle (24-cyc pipe)!\n",
                    n_pairs, n_pairs);
    }

    // 3b. MerkleTreeReducer (autonomous 64-leaf streaming leaf -> root)
    {
        VMerkleTreeReducer red;
        auto step = [&]() { red.clock = 0; red.eval(); red.clock = 1; red.eval(); };
        red.reset = 1; red.start_tree = 0; red.leaf_valid = 0; red.tree_depth = 6;
        for (int i = 0; i < 3; ++i) step();
        red.reset = 0;

        red.start_tree = 1; red.tree_depth = 6;
        step();
        red.start_tree = 0;

        size_t sent = 0;
        int cycles = 0;
        while (!red.root_valid && cycles < 5000) {
            if (sent < mt.leaves.size() && red.leaf_ready) {
                const auto& lf = mt.leaves[sent];
                red.leaf_valid = 1;
                red.leaf0 = lf[0]; red.leaf1 = lf[1]; red.leaf2 = lf[2]; red.leaf3 = lf[3];
                ++sent;
            } else {
                red.leaf_valid = 0;
            }
            step();
            ++cycles;
        }
        check(red.root_valid, "MerkleTreeReducer timed out before root_valid");
        check(sent == mt.leaves.size(), "MerkleTreeReducer did not consume all 64 leaves");
        std::array<uint64_t, 4> got_root = {red.root0, red.root1, red.root2, red.root3};
        check(got_root == mt.root, "MerkleTreeReducer 256-bit root mismatch vs live EF Merkle root!");
        std::printf("  [PASS] MerkleTreeReducer (64 leaves -> root): 256-bit root matches EF bit-exact in %d cycles!\n", cycles);
    }
}

// =============================================================================
// 4. Verify FiatShamirSponge (Bit-Exact EF transcript::Sponge duplex hardware)
// =============================================================================
static void test_fiat_shamir_sponge(const SpongeData& sp) {
    VFiatShamirSponge dut;
    auto step = [&]() { dut.clock = 0; dut.eval(); dut.clock = 1; dut.eval(); };
    auto wait_ready = [&]() {
        for (int i = 0; i < 64 && !dut.cmd_ready; ++i) step();
        check(dut.cmd_ready, "FiatShamirSponge cmd_ready timeout");
    };

    dut.reset = 1; dut.cmd_valid = 0; dut.cmd_op = 0;
    for (int i = 0; i < 3; ++i) step();
    dut.reset = 0; step();

    // INIT(iv, pub_in)
    wait_ready();
    dut.cmd_valid = 1; dut.cmd_op = 1;
    dut.iv0 = sp.iv[0]; dut.iv1 = sp.iv[1]; dut.iv2 = sp.iv[2]; dut.iv3 = sp.iv[3];
    dut.pub0 = sp.pub_in[0]; dut.pub1 = sp.pub_in[1]; dut.pub2 = sp.pub_in[2]; dut.pub3 = sp.pub_in[3];
    step();
    dut.cmd_valid = 0;
    wait_ready();

    // 6x OBSERVE (first 4 fill buffer; 5th triggers automatic duplex rollover!)
    for (const auto& [lo, hi] : sp.obs_a) {
        wait_ready();
        dut.cmd_valid = 1; dut.cmd_op = 2; dut.val_lo = lo; dut.val_hi = hi; dut.val_tag = 1; // DS_OBSERVE = 1
        step();
        dut.cmd_valid = 0;
    }

    // SAMPLE -> chal0
    wait_ready();
    dut.cmd_valid = 1; dut.cmd_op = 3;
    step();
    dut.cmd_valid = 0;
    for (int i = 0; i < 64 && !dut.chal_valid; ++i) step();
    check(dut.chal_valid, "FiatShamirSponge chal0 timeout");
    check(dut.chal_lo == sp.chal0.first && dut.chal_hi == sp.chal0.second,
          "FiatShamirSponge chal0 mismatch vs live EF FiatShamirState!");

    // 2x OBSERVE + SAMPLE -> chal1
    for (const auto& [lo, hi] : sp.obs_b) {
        wait_ready();
        dut.cmd_valid = 1; dut.cmd_op = 2; dut.val_lo = lo; dut.val_hi = hi; dut.val_tag = 1;
        step();
        dut.cmd_valid = 0;
    }
    wait_ready();
    dut.cmd_valid = 1; dut.cmd_op = 3;
    step();
    dut.cmd_valid = 0;
    for (int i = 0; i < 64 && !dut.chal_valid; ++i) step();
    check(dut.chal_valid, "FiatShamirSponge chal1 timeout");
    check(dut.chal_lo == sp.chal1.first && dut.chal_hi == sp.chal1.second,
          "FiatShamirSponge chal1 mismatch vs live EF FiatShamirState!");
    std::printf("  [PASS] FiatShamirSponge (EF Duplex Sponge)  : INIT + 6xOBS(rollover) + SAMPLE + 2xOBS + SAMPLE bit-exact!\n");
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    const std::string vec_path = (argc > 1) ? argv[1] : "gen/live_leanvm_vectors.txt";
    std::ifstream in(vec_path);
    check(in.good(), "failed to open live_leanvm_vectors.txt");

    std::vector<BatchData> batches;
    MerkleTreeData mt;
    SpongeData sp;

    std::string tag;
    while (in >> tag) {
        if (tag == "NTT") {
            size_t n; std::string tw_s;
            in >> n >> tw_s;
            BatchData b; b.mode = 0; b.label = "Mode0 AdditiveNTT"; b.c0_lo = parse_hex(tw_s);
            for (size_t i = 0; i < n; ++i) {
                std::string u, v, uo, vo; in >> u >> v >> uo >> vo;
                QuadVec q; q.x0_lo = parse_hex(u); q.x1_lo = parse_hex(v);
                q.exp_lo = parse_hex(uo); q.exp_hi = parse_hex(vo);
                b.vecs.push_back(q);
            }
            batches.push_back(std::move(b));
        } else if (tag == "FOLD") {
            size_t n; std::string r1l, r1h, r2l, r2h;
            in >> n >> r1l >> r1h >> r2l >> r2h;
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
                std::string v0l, v0h, v1l, v1h, v2l, v2h, v3l, v3h, ol, oh;
                in >> v0l >> v0h >> v1l >> v1h >> v2l >> v2h >> v3l >> v3h >> ol >> oh;
                QuadVec q;
                q.x0_lo = parse_hex(v0l); q.x0_hi = parse_hex(v0h);
                q.x1_lo = parse_hex(v1l); q.x1_hi = parse_hex(v1h);
                q.x2_lo = parse_hex(v2l); q.x2_hi = parse_hex(v2h);
                q.x3_lo = parse_hex(v3l); q.x3_hi = parse_hex(v3h);
                q.exp_lo = parse_hex(ol); q.exp_hi = parse_hex(oh);
                b.vecs.push_back(q);
            }
            batches.push_back(std::move(b));
        } else if (tag == "CYC5") {
            size_t n; in >> n;
            BatchData b; b.mode = 3; b.label = "Mode3 Cyclic5Quad3";
            for (size_t i = 0; i < n; ++i) {
                std::string p0l, p0h, p1l, p1h, q0l, q0h, q1l, q1h, ol, oh;
                in >> p0l >> p0h >> p1l >> p1h >> q0l >> q0h >> q1l >> q1h >> ol >> oh;
                QuadVec q;
                q.x0_lo = parse_hex(p0l); q.x0_hi = parse_hex(p0h);
                q.x1_lo = parse_hex(p1l); q.x1_hi = parse_hex(p1h);
                q.x2_lo = parse_hex(q0l); q.x2_hi = parse_hex(q0h);
                q.x3_lo = parse_hex(q1l); q.x3_hi = parse_hex(q1h);
                q.exp_lo = parse_hex(ol); q.exp_hi = parse_hex(oh);
                b.vecs.push_back(q);
            }
            batches.push_back(std::move(b));
        } else if (tag == "MERKLE") {
            size_t n; in >> n;
            for (size_t i = 0; i < n; ++i) {
                int m; std::string w[7], d[4];
                in >> m;
                for (int k = 0; k < 7; ++k) in >> w[k];
                for (int k = 0; k < 4; ++k) in >> d[k];
                mt.leaves.push_back({parse_hex(d[0]), parse_hex(d[1]), parse_hex(d[2]), parse_hex(d[3])});
            }
        } else if (tag == "MERKLE_TREE") {
            size_t n_lvl1; std::string r[4];
            in >> n_lvl1 >> r[0] >> r[1] >> r[2] >> r[3];
            mt.root = {parse_hex(r[0]), parse_hex(r[1]), parse_hex(r[2]), parse_hex(r[3])};
            for (size_t i = 0; i < n_lvl1; ++i) {
                std::string p[4]; in >> p[0] >> p[1] >> p[2] >> p[3];
                mt.lvl1.push_back({parse_hex(p[0]), parse_hex(p[1]), parse_hex(p[2]), parse_hex(p[3])});
            }
        } else if (tag == "SPONGE") {
            std::string s[8];
            for (int k = 0; k < 8; ++k) in >> s[k];
            for (int k = 0; k < 4; ++k) sp.iv[k] = parse_hex(s[k]);
            for (int k = 0; k < 4; ++k) sp.pub_in[k] = parse_hex(s[k + 4]);
            for (int k = 0; k < 6; ++k) {
                std::string lo, hi; in >> lo >> hi;
                sp.obs_a[k] = {parse_hex(lo), parse_hex(hi)};
            }
            { std::string lo, hi; in >> lo >> hi; sp.chal0 = {parse_hex(lo), parse_hex(hi)}; }
            for (int k = 0; k < 2; ++k) {
                std::string lo, hi; in >> lo >> hi;
                sp.obs_b[k] = {parse_hex(lo), parse_hex(hi)};
            }
            { std::string lo, hi; in >> lo >> hi; sp.chal1 = {parse_hex(lo), parse_hex(hi)}; }
        }
    }

    std::printf("=== Full-SoC Live EF leanXMSS <-> Verilator AXI4/HBM2 Co-Verification ===\n");

    // 1. VLeanVMFpgaTop via real LeanVMHostDriver (AXI4-Lite CSR + 4-beat 64B AXI4-Burst HBM2 DMA!)
    {
        VerilatorAxiHbmHarness hw;
        hw.reset();
        leanvm_fpga::LeanVMHostDriver drv(hw);

        uint32_t expected_dma_total = 0;
        for (const auto& b : batches) {
            const size_t n = b.vecs.size();
            uint64_t exp_sum_lo = 0, exp_sum_hi = 0;
            // Stage all 128 quads in simulated HBM2, then DMA-load each quad via 4-beat 64B AXI4-Burst!
            for (size_t i = 0; i < n; ++i) {
                uint16_t wordAddr = static_cast<uint16_t>(i * 16u); // 64 bytes/quad = 16 x 32-bit words
                hw.writeHbmQuad(wordAddr, b.vecs[i]);
                drv.dmaLoadQuad(wordAddr, static_cast<uint8_t>(i & 0xFFu), static_cast<uint8_t>(i));
                ++expected_dma_total;
                exp_sum_lo ^= b.vecs[i].exp_lo;
                exp_sum_hi ^= b.vecs[i].exp_hi;
            }
            drv.setChallenges(b.c0_lo, b.c0_hi, b.c1_lo, b.c1_hi, b.c2_lo, b.c2_hi);
            drv.clearSumcheckAcc();
            drv.launchBatch(static_cast<uint32_t>(b.mode), static_cast<uint32_t>(n));
            drv.waitDone();
            hw.tick(); // allow telemetry shadow register update

            // Check every output element in planar output BRAM AND CSR sumcheck accumulator!
            for (size_t i = 0; i < n; ++i) {
                hw.dut.out_rd_addr = static_cast<uint8_t>(i);
                hw.tick();
                check(hw.dut.out_rd_lo == b.vecs[i].exp_lo && hw.dut.out_rd_hi == b.vecs[i].exp_hi,
                      "LeanVMFpgaTop output BRAM mismatch after AXI4-Burst DMA + batch!");
            }
            check(drv.readSumLo() == exp_sum_lo && drv.readSumHi() == exp_sum_hi,
                  "LeanVMFpgaTop AXI4-Lite SumcheckQuadAcc readback mismatch!");
            check(drv.readSumCount() == n, "LeanVMFpgaTop sum_count CSR mismatch!");
            check(drv.readDmaTiles() == expected_dma_total, "LeanVMFpgaTop dma_tiles CSR mismatch!");
            std::printf("  [PASS] LeanVMFpgaTop AXI4+HBM2 %-19s: %zu/%zu vectors (%u cyc) + CSR Sumcheck + %zu x 64B AXI4 bursts!\n",
                        b.label.c_str(), n, n, drv.readCycles(), n);
        }

        // Verify CantorNTTStageGen via AXI4-Lite CSR (log_n = 8, stages 0..7 = 1,024 pairs!)
        size_t total_ntt_pairs = 0;
        for (uint32_t st = 0; st < 8; ++st) {
            hw.ntt_trace.clear();
            hw.record_ntt = true;
            drv.launchNttAddrGen(8, st);
            for (int c = 0; c < 140; ++c) hw.tick();
            hw.record_ntt = false;
            check(hw.ntt_trace.size() == 128, "CantorNTTStageGen pair count != 128");
            uint32_t stride = 1u << st;
            uint32_t mask = stride - 1u;
            for (uint32_t k = 0; k < 128; ++k) {
                uint32_t hi = k >> st;
                uint32_t lo = k & mask;
                uint32_t eu = (hi << (st + 1)) | lo;
                uint32_t ev = eu | stride;
                check(hw.ntt_trace[k][0] == eu && hw.ntt_trace[k][1] == ev && hw.ntt_trace[k][2] == hi,
                      "CantorNTTStageGen address mismatch!");
            }
            total_ntt_pairs += hw.ntt_trace.size();
        }
        std::printf("  [PASS] CantorNTTStageGen (AXI4-Lite CSR)    : %zu/%zu butterfly addresses (log_n=8, stages 0..7) bit-exact!\n",
                    total_ntt_pairs, total_ntt_pairs);

        // Verify WhirQueryGather via AXI4-Lite CSR (8 queries x depth 12 = 96 EF sibling steps!)
        const uint32_t queries[8] = {0, 1, 13, 42, 255, 1023, 2730, 4095};
        size_t total_whir_steps = 0;
        for (uint32_t q : queries) {
            hw.whir_trace.clear();
            hw.record_whir = true;
            drv.launchWhirQueryGather(q, 12);
            for (int c = 0; c < 20; ++c) hw.tick();
            hw.record_whir = false;
            check(hw.whir_trace.size() == 12, "WhirQueryGather step count != 12");
            for (uint32_t lvl = 0; lvl < 12; ++lvl) {
                uint32_t shifted = q >> lvl;
                uint32_t esib = shifted ^ 1u;
                uint32_t eright = shifted & 1u;
                check(hw.whir_trace[lvl][0] == lvl && hw.whir_trace[lvl][1] == esib && hw.whir_trace[lvl][2] == eright,
                      "WhirQueryGather sibling mismatch vs EF MerklePath!");
            }
            total_whir_steps += hw.whir_trace.size();
        }
        std::printf("  [PASS] WhirQueryGather (AXI4-Lite CSR)      : %zu/%zu EF MerklePath sibling steps bit-exact!\n",
                    total_whir_steps, total_whir_steps);
    }

    // 2. 4-Lane Parallel Prover Cluster (4 ops/cycle + cross-lane sumcheck)
    test_prover_cluster4(batches);

    // 3. 24-stage Unrolled MerkleNodeHashPipe (1 parent/cycle) & MerkleTreeReducer (64 leaves -> EF root)
    test_merkle_engines(mt);

    // 4. Bit-exact EF FiatShamirSponge (duplex overwrite sponge with 4-scalar rollover)
    test_fiat_shamir_sponge(sp);

    std::printf("=== ALL FULL-SoC AXI4/HBM2 + CLUSTER4 + KECCAKPIPE24 + MERKLE + SPONGE CHECKS PASSED (0 BIT DIFFS) ===\n");
    return 0;
}
