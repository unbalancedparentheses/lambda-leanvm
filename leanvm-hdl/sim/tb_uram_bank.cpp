// =============================================================================
// Verilator Co-Simulation of Xilinx UltraScale+ URAM288 Planar Bank
// Tests `LeanVMUramPlanarBank` (2 x URAM288 = 4096 x 128-bit = 64 KiB) linked
// against `lambda-hdl/sim/xilinx/URAM288_stub.v` across all 4096 addresses +
// read-first same-cycle hazard semantics!
// =============================================================================
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "VLeanVMUramPlanarBank.h"
#include "verilated.h"

static void check(bool c, const char* msg) {
    if (!c) { std::fprintf(stderr, "FAIL: %s\n", msg); std::exit(1); }
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    VLeanVMUramPlanarBank dut;
    auto tick = [&]() { dut.clock = 0; dut.eval(); dut.clock = 1; dut.eval(); };

    dut.reset = 1; dut.rd_en = 0; dut.wr_en = 0; dut.rd_addr = 0; dut.wr_addr = 0;
    dut.wr_lo = 0; dut.wr_hi = 0;
    for (int i = 0; i < 4; ++i) tick();
    dut.reset = 0;

    // 1. Write all 4096 GF(2^128) elements into the 2 x URAM288 planar bank (64 KiB)
    std::vector<std::pair<uint64_t, uint64_t>> golden(4096);
    for (uint32_t a = 0; a < 4096; ++a) {
        uint64_t lo = (static_cast<uint64_t>(a) * 0x9E3779B97F4A7C15ULL) ^ 0x01090913877ED8EDULL;
        uint64_t hi = (static_cast<uint64_t>(a) * 0xBF58476D1CE4E5B9ULL) ^ 0xA10D04B240699A83ULL;
        golden[a] = {lo, hi};
        dut.wr_en = 1; dut.wr_addr = a; dut.wr_lo = lo; dut.wr_hi = hi;
        dut.rd_en = 0;
        tick();
    }
    dut.wr_en = 0;

    // 2. Stream-read all 4096 elements back and verify 0 bit diffs!
    for (uint32_t a = 0; a < 4096; ++a) {
        dut.rd_en = 1; dut.rd_addr = a;
        tick();
        check(dut.rd_lo == golden[a].first && dut.rd_hi == golden[a].second,
              "URAM288 planar bank readback mismatch!");
    }

    // 3. Verify UG573 URAM288 read-first semantics (simultaneous read+write same address returns OLD value)
    uint32_t testAddr = 1337;
    uint64_t newLo = 0xDEADBEEFCAFEBABEULL, newHi = 0x123456789ABCDEF0ULL;
    dut.rd_en = 1; dut.rd_addr = testAddr;
    dut.wr_en = 1; dut.wr_addr = testAddr; dut.wr_lo = newLo; dut.wr_hi = newHi;
    tick();
    check(dut.rd_lo == golden[testAddr].first && dut.rd_hi == golden[testAddr].second,
          "URAM288 read-first hazard violated: should return OLD word on same-cycle R/W!");
    dut.wr_en = 0;
    tick();
    check(dut.rd_lo == newLo && dut.rd_hi == newHi,
          "URAM288 read-after-write did not commit NEW word!");

    std::printf("  [PASS] LeanVMUramPlanarBank (2 x Xilinx URAM288 = 4096 x 128b / 64 KiB): 4096/4096 + UG573 read-first bit-exact!\n");
    return 0;
}
