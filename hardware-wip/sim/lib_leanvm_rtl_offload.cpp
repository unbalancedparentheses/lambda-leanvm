// =============================================================================
// C-ABI Shared Library Bridge for Live Rust Prover <-> Verilator/FPGA RTL Offload
// Exposes our formally verified `lambda-hdl` RTL engines via `extern "C"` so
// `leanvm-cpu-turbo` (`prove_with_rtl`) can offload real proof operations directly
// to `VLeanVMFpgaTop` (AXI4-Lite CSR + 64B AXI4-Burst HBM2 DMA via `host_driver.hpp`),
// `VMerkleNodeHashPipe` (24-stage unrolled KeccakPipe24 @ 1 parent/cycle), and
// `VFiatShamirSponge` (bit-exact EF duplex challenger)!
// =============================================================================
#include <array>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <vector>

#include "VLeanVMFpgaTop.h"
#include "VMerkleNodeHashPipe.h"
#include "VFiatShamirSponge.h"
#include "verilated.h"

#include "../fpga/aws-f2/host_driver.hpp"

namespace {

struct RtlStats {
    uint64_t merkle_pairs_hashed = 0;
    uint64_t merkle_cycles = 0;
    uint64_t fpga_top_ops = 0;
    uint64_t fpga_top_axi_bursts = 0;
    uint64_t fpga_top_cycles = 0;
    uint64_t sponge_ops = 0;
    uint64_t sponge_cycles = 0;
};

static RtlStats g_stats;

class AxiHbmBfm : public leanvm_fpga::AxiLiteTransport {
public:
    VLeanVMFpgaTop dut;
    std::unordered_map<uint32_t, std::pair<uint64_t, uint64_t>> hbm;
    bool r_active = false;
    uint32_t r_base_addr = 0;
    uint8_t r_id = 0;
    int r_beat = 0, r_len = 0;

    void reset() {
        dut.reset = 1; dut.clock = 0;
        dut.s_axil_awvalid = 0; dut.s_axil_awaddr = 0;
        dut.s_axil_wvalid = 0; dut.s_axil_wdata = 0; dut.s_axil_wstrb = 0xF;
        dut.s_axil_bready = 0;
        dut.s_axil_arvalid = 0; dut.s_axil_araddr = 0; dut.s_axil_rready = 0;
        dut.m_axi_arready = 1; dut.m_axi_rvalid = 0; dut.m_axi_rid = 0;
        dut.m_axi_rresp = 0; dut.m_axi_rlast = 0;
        dut.m_axi_rdata[0] = dut.m_axi_rdata[1] = dut.m_axi_rdata[2] = dut.m_axi_rdata[3] = 0;
        dut.out_rd_addr = 0;
        for (int i = 0; i < 4; ++i) { dut.clock = 0; dut.eval(); dut.clock = 1; dut.eval(); }
        dut.reset = 0;
        tick();
    }

    void tick() {
        dut.m_axi_arready = r_active ? 0 : 1;
        if (r_active) {
            uint32_t beatAddr = r_base_addr + static_cast<uint32_t>(r_beat) * 16u;
            auto it = hbm.find(beatAddr);
            uint64_t lo = (it != hbm.end()) ? it->second.first : 0;
            uint64_t hi = (it != hbm.end()) ? it->second.second : 0;
            dut.m_axi_rvalid = 1; dut.m_axi_rid = r_id; dut.m_axi_rresp = 0;
            dut.m_axi_rlast = (r_beat == r_len) ? 1 : 0;
            dut.m_axi_rdata[0] = static_cast<uint32_t>(lo);
            dut.m_axi_rdata[1] = static_cast<uint32_t>(lo >> 32);
            dut.m_axi_rdata[2] = static_cast<uint32_t>(hi);
            dut.m_axi_rdata[3] = static_cast<uint32_t>(hi >> 32);
        } else {
            dut.m_axi_rvalid = 0; dut.m_axi_rlast = 0;
        }
        dut.clock = 0; dut.eval();
        bool accept_ar = (!r_active && dut.m_axi_arvalid && dut.m_axi_arready);
        uint32_t ar_addr_lat = dut.m_axi_araddr;
        uint8_t  ar_id_lat   = dut.m_axi_arid;
        int      ar_len_lat  = dut.m_axi_arlen;
        bool fire_r = (r_active && dut.m_axi_rvalid && dut.m_axi_rready);
        dut.clock = 1; dut.eval();
        if (accept_ar) {
            r_active = true; r_base_addr = ar_addr_lat; r_id = ar_id_lat;
            r_len = ar_len_lat; r_beat = 0;
        } else if (fire_r) {
            if (r_beat == r_len) r_active = false; else ++r_beat;
        }
    }

    void write32(uint32_t addr, uint32_t data) override {
        dut.s_axil_awvalid = 1; dut.s_axil_awaddr = addr & 0xFFFu;
        dut.s_axil_wvalid = 1;  dut.s_axil_wdata = data; dut.s_axil_wstrb = 0xFu;
        dut.s_axil_bready = 1;
        bool aw_done = false, w_done = false;
        for (int g = 0; g < 32; ++g) {
            dut.clock = 0; dut.eval();
            bool aw_f = !aw_done && dut.s_axil_awvalid && dut.s_axil_awready;
            bool w_f  = !w_done  && dut.s_axil_wvalid  && dut.s_axil_wready;
            bool b_f  = dut.s_axil_bvalid && dut.s_axil_bready;
            tick();
            if (aw_f) { aw_done = true; dut.s_axil_awvalid = 0; }
            if (w_f)  { w_done  = true; dut.s_axil_wvalid  = 0; }
            if (b_f)  { dut.s_axil_bready = 0; return; }
        }
    }

    uint32_t read32(uint32_t addr) override {
        dut.s_axil_arvalid = 1; dut.s_axil_araddr = addr & 0xFFFu;
        dut.s_axil_rready = 1;
        bool ar_done = false;
        for (int g = 0; g < 32; ++g) {
            dut.clock = 0; dut.eval();
            bool ar_f = !ar_done && dut.s_axil_arvalid && dut.s_axil_arready;
            bool r_f  = dut.s_axil_rvalid && dut.s_axil_rready;
            uint32_t rdata = dut.s_axil_rdata;
            tick();
            if (ar_f) { ar_done = true; dut.s_axil_arvalid = 0; }
            if (r_f)  { dut.s_axil_rready = 0; return rdata; }
        }
        return 0;
    }
};

static AxiHbmBfm* g_fpga = nullptr;
static VMerkleNodeHashPipe* g_mkpipe = nullptr;
static VFiatShamirSponge* g_sponge = nullptr;

} // namespace

extern "C" {

void leanvm_rtl_init() {
    if (!g_fpga) {
        g_fpga = new AxiHbmBfm();
        g_fpga->reset();
    }
    if (!g_mkpipe) {
        g_mkpipe = new VMerkleNodeHashPipe();
        g_mkpipe->reset = 1; g_mkpipe->valid_in = 0;
        for (int i = 0; i < 3; ++i) { g_mkpipe->clock = 0; g_mkpipe->eval(); g_mkpipe->clock = 1; g_mkpipe->eval(); }
        g_mkpipe->reset = 0;
    }
    if (!g_sponge) {
        g_sponge = new VFiatShamirSponge();
        g_sponge->reset = 1; g_sponge->cmd_valid = 0; g_sponge->cmd_op = 0;
        for (int i = 0; i < 3; ++i) { g_sponge->clock = 0; g_sponge->eval(); g_sponge->clock = 1; g_sponge->eval(); }
        g_sponge->reset = 0;
    }
    g_stats = RtlStats{};
}

/// Hash `count` Merkle sibling pairs `(left[4*i..4*i+3], right[4*i..4*i+3])` -> `out[4*i..4*i+3]`
/// through our 24-stage unrolled `KeccakPipe24` (`MerkleNodeHashPipe`) at 1 parent hash / cycle!
void leanvm_rtl_merkle_hash_pairs(
    uint32_t count,
    const uint64_t* left_words,
    const uint64_t* right_words,
    uint64_t* out_words
) {
    auto step = []() {
        g_mkpipe->clock = 0; g_mkpipe->eval();
        g_mkpipe->clock = 1; g_mkpipe->eval();
        ++g_stats.merkle_cycles;
    };
    uint32_t out_idx = 0;
    for (uint32_t cyc = 0; cyc < count + 26; ++cyc) {
        if (cyc < count) {
            g_mkpipe->valid_in = 1;
            g_mkpipe->left0  = left_words[4 * cyc + 0];  g_mkpipe->left1  = left_words[4 * cyc + 1];
            g_mkpipe->left2  = left_words[4 * cyc + 2];  g_mkpipe->left3  = left_words[4 * cyc + 3];
            g_mkpipe->right0 = right_words[4 * cyc + 0]; g_mkpipe->right1 = right_words[4 * cyc + 1];
            g_mkpipe->right2 = right_words[4 * cyc + 2]; g_mkpipe->right3 = right_words[4 * cyc + 3];
        } else {
            g_mkpipe->valid_in = 0;
        }
        step();
        if (g_mkpipe->valid_out && out_idx < count) {
            out_words[4 * out_idx + 0] = g_mkpipe->parent0;
            out_words[4 * out_idx + 1] = g_mkpipe->parent1;
            out_words[4 * out_idx + 2] = g_mkpipe->parent2;
            out_words[4 * out_idx + 3] = g_mkpipe->parent3;
            ++out_idx;
            ++g_stats.merkle_pairs_hashed;
        }
    }
}

/// Offload a batch (up to 255 elements) of Mode 0..3 operations directly to `LeanVMFpgaTop`
/// over ARM AMBA AXI4-Lite CSRs + 4-beat 64B AXI4-Burst HBM2 DMA!
/// `quads`: `8 * count` u64s = `(x0_lo, x0_hi, x1_lo, x1_hi, x2_lo, x2_hi, x3_lo, x3_hi)` per item.
/// `out_lo_hi`: `2 * count` u64s; `sum_out`: 2 u64s (`sum_lo, sum_hi` read over AXI4-Lite!).
void leanvm_rtl_fpga_run_batch(
    uint32_t mode,
    uint32_t count,
    const uint64_t* challenges6,
    const uint64_t* quads,
    uint64_t* out_lo_hi,
    uint64_t* sum_out
) {
    leanvm_fpga::LeanVMHostDriver drv(*g_fpga);
    for (uint32_t i = 0; i < count; ++i) {
        uint16_t wordAddr = static_cast<uint16_t>(i * 16u);
        uint32_t baseByte = static_cast<uint32_t>(wordAddr) << 2;
        const uint64_t* q = quads + 8 * i;
        g_fpga->hbm[baseByte +  0] = {q[0], q[1]};
        g_fpga->hbm[baseByte + 16] = {q[2], q[3]};
        g_fpga->hbm[baseByte + 32] = {q[4], q[5]};
        g_fpga->hbm[baseByte + 48] = {q[6], q[7]};
        drv.dmaLoadQuad(wordAddr, static_cast<uint8_t>(i & 0xFFu), static_cast<uint8_t>(i));
        ++g_stats.fpga_top_axi_bursts;
    }
    drv.setChallenges(challenges6[0], challenges6[1], challenges6[2],
                      challenges6[3], challenges6[4], challenges6[5]);
    drv.clearSumcheckAcc();
    drv.launchBatch(mode, count);
    drv.waitDone();
    g_fpga->tick();
    for (uint32_t i = 0; i < count; ++i) {
        g_fpga->dut.out_rd_addr = static_cast<uint8_t>(i);
        g_fpga->tick();
        out_lo_hi[2 * i + 0] = g_fpga->dut.out_rd_lo;
        out_lo_hi[2 * i + 1] = g_fpga->dut.out_rd_hi;
    }
    sum_out[0] = drv.readSumLo();
    sum_out[1] = drv.readSumHi();
    g_stats.fpga_top_ops += count;
    g_stats.fpga_top_cycles += drv.readCycles();
}

/// Run an EF `FiatShamirSponge` `INIT -> n_obs x OBSERVE -> SAMPLE` sequence on hardware RTL!
void leanvm_rtl_sponge_run(
    const uint64_t* iv4,
    const uint64_t* pub4,
    uint32_t n_obs,
    const uint64_t* obs_lo_hi,
    uint64_t* chal_out2
) {
    auto step = []() {
        g_sponge->clock = 0; g_sponge->eval();
        g_sponge->clock = 1; g_sponge->eval();
        ++g_stats.sponge_cycles;
    };
    auto wait_ready = [&]() { while (!g_sponge->cmd_ready) step(); };

    wait_ready();
    g_sponge->cmd_valid = 1; g_sponge->cmd_op = 1;
    g_sponge->iv0 = iv4[0]; g_sponge->iv1 = iv4[1]; g_sponge->iv2 = iv4[2]; g_sponge->iv3 = iv4[3];
    g_sponge->pub0 = pub4[0]; g_sponge->pub1 = pub4[1]; g_sponge->pub2 = pub4[2]; g_sponge->pub3 = pub4[3];
    step(); g_sponge->cmd_valid = 0;
    ++g_stats.sponge_ops;
    wait_ready();

    for (uint32_t i = 0; i < n_obs; ++i) {
        wait_ready();
        g_sponge->cmd_valid = 1; g_sponge->cmd_op = 2;
        g_sponge->val_lo = obs_lo_hi[2 * i + 0];
        g_sponge->val_hi = obs_lo_hi[2 * i + 1];
        g_sponge->val_tag = 1; // DS_OBSERVE
        step(); g_sponge->cmd_valid = 0;
        ++g_stats.sponge_ops;
    }

    wait_ready();
    g_sponge->cmd_valid = 1; g_sponge->cmd_op = 3;
    step(); g_sponge->cmd_valid = 0;
    ++g_stats.sponge_ops;
    while (!g_sponge->chal_valid) step();
    chal_out2[0] = g_sponge->chal_lo;
    chal_out2[1] = g_sponge->chal_hi;
}

void leanvm_rtl_get_stats(uint64_t* out7) {
    out7[0] = g_stats.merkle_pairs_hashed;
    out7[1] = g_stats.merkle_cycles;
    out7[2] = g_stats.fpga_top_ops;
    out7[3] = g_stats.fpga_top_axi_bursts;
    out7[4] = g_stats.fpga_top_cycles;
    out7[5] = g_stats.sponge_ops;
    out7[6] = g_stats.sponge_cycles;
}

} // extern "C"
