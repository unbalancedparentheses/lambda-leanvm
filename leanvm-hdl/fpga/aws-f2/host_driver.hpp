// =============================================================================
// LeanVM FPGA Host MMIO Driver (Zero-Drift C++17 Header)
// Consumes auto-generated `gen/leanvm_csr_regs.h` emitted by LambdaHDL.Protocols.AXI4Lite.
// Works identically on:
//   - Verilator AXI4-Lite BFM today (`sim/tb_full_soc_crosscheck.cpp`)
//   - AWS F2 PCIe BAR0 MMIO (`fpga_pci_poke/peek`) on VU47P silicon tomorrow!
// =============================================================================
#pragma once
#include <cstdint>
#include "leanvm_csr_regs.h"

namespace leanvm_fpga {

struct AxiLiteTransport {
    virtual ~AxiLiteTransport() = default;
    virtual void write32(uint32_t addr, uint32_t data) = 0;
    virtual uint32_t read32(uint32_t addr) = 0;
};

class LeanVMHostDriver {
public:
    explicit LeanVMHostDriver(AxiLiteTransport& bus, uint32_t clusterBase = 0)
        : bus_(bus), base_(clusterBase) {}

    void write32(uint32_t off, uint32_t val) { bus_.write32(base_ + off, val); }
    uint32_t read32(uint32_t off) { return bus_.read32(base_ + off); }

    void setChallenges(uint64_t c0_lo, uint64_t c0_hi,
                       uint64_t c1_lo, uint64_t c1_hi,
                       uint64_t c2_lo, uint64_t c2_hi) {
        write32(LEANVM_CSR_C0_LO_L, static_cast<uint32_t>(c0_lo));
        write32(LEANVM_CSR_C0_LO_H, static_cast<uint32_t>(c0_lo >> 32));
        write32(LEANVM_CSR_C0_HI_L, static_cast<uint32_t>(c0_hi));
        write32(LEANVM_CSR_C0_HI_H, static_cast<uint32_t>(c0_hi >> 32));
        write32(LEANVM_CSR_C1_LO_L, static_cast<uint32_t>(c1_lo));
        write32(LEANVM_CSR_C1_LO_H, static_cast<uint32_t>(c1_lo >> 32));
        write32(LEANVM_CSR_C1_HI_L, static_cast<uint32_t>(c1_hi));
        write32(LEANVM_CSR_C1_HI_H, static_cast<uint32_t>(c1_hi >> 32));
        write32(LEANVM_CSR_C2_LO_L, static_cast<uint32_t>(c2_lo));
        write32(LEANVM_CSR_C2_LO_H, static_cast<uint32_t>(c2_lo >> 32));
        write32(LEANVM_CSR_C2_HI_L, static_cast<uint32_t>(c2_hi));
        write32(LEANVM_CSR_C2_HI_H, static_cast<uint32_t>(c2_hi >> 32));
    }

    void dmaLoadQuad(uint16_t hbmWordAddr, uint8_t axiTag, uint8_t dstBramSlot) {
        uint32_t prevTiles = readDmaTiles();
        uint32_t packed = static_cast<uint32_t>(hbmWordAddr)
                        | (static_cast<uint32_t>(axiTag) << 16)
                        | (static_cast<uint32_t>(dstBramSlot) << 24);
        write32(LEANVM_CSR_DMA_ADDR_TAG, packed);
        write32(LEANVM_CSR_CTRL_DMA_GO, 1u);
        while (readDmaTiles() == prevTiles) {}
    }

    void clearSumcheckAcc() { write32(LEANVM_CSR_CTRL_ACC_CLR, 1u); }

    void launchBatch(uint32_t mode, uint32_t batchLen) {
        write32(LEANVM_CSR_MODE_CFG, mode & 3u);
        write32(LEANVM_CSR_BATCH_LEN, batchLen & 0xFFu);
        write32(LEANVM_CSR_CTRL_START, 1u);
    }

    void waitDone() {
        while ((read32(LEANVM_CSR_STATUS) & 0x2u) == 0u) {}
    }

    void launchNttAddrGen(uint32_t logN, uint32_t stage) {
        write32(LEANVM_CSR_NTT_CFG, (logN & 0x1Fu) | ((stage & 0x1Fu) << 8));
        write32(LEANVM_CSR_CTRL_NTT_GO, 1u);
    }

    void launchWhirQueryGather(uint32_t queryIdx, uint32_t treeDepth) {
        write32(LEANVM_CSR_WHIR_CFG, (queryIdx & 0xFFFFFFu) | ((treeDepth & 0x1Fu) << 24));
        write32(LEANVM_CSR_CTRL_WHIR_GO, 1u);
    }

    uint64_t readSumLo() {
        return static_cast<uint64_t>(read32(LEANVM_CSR_SUM_LO_L))
             | (static_cast<uint64_t>(read32(LEANVM_CSR_SUM_LO_H)) << 32);
    }
    uint64_t readSumHi() {
        return static_cast<uint64_t>(read32(LEANVM_CSR_SUM_HI_L))
             | (static_cast<uint64_t>(read32(LEANVM_CSR_SUM_HI_H)) << 32);
    }
    uint32_t readCycles()   { return read32(LEANVM_CSR_PERF_CYCLES); }
    uint32_t readDmaTiles() { return read32(LEANVM_CSR_DMA_TILES); }
    uint32_t readSumCount() { return read32(LEANVM_CSR_SUM_COUNT); }

private:
    AxiLiteTransport& bus_;
    uint32_t base_;
};

} // namespace leanvm_fpga
