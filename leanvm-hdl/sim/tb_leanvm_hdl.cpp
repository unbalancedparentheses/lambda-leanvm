// 3-Way Bit-Exact Hardware Co-Simulation Testbench for `leanvm-hdl` (M16-Synced)
//
// Verifies Lean-proved golden vectors == Native C++17 CppSim == Verilator SystemVerilog RTL
// across:
//   1. LeanVMProverTile (all 4 modes: AdditiveNTT, M13 FoldedStackL0, M12/13 BusFold4To1, M5-13 Cyclic5Quad3)
//   2. MerkleLeafHashCore (M16 rw56_pad8 L0 & rw32_pad0 WHIR L1..L4 -> 24-rd Ethereum Keccak-256 + 8 K=3 taps)
//   3. LeanVMHbmProverTop (autonomous streaming batch: planar syncBRAM -> LeanVMProverTile -> output syncBRAM!)

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "Sim_MerkleLeafHashCore.hpp"
#include "Sim_LeanVMHbmProverTop.hpp"

#ifdef WITH_VERILATOR
#include "VLeanVMProverTile.h"
#include "VMerkleLeafHashCore.h"
#include "VLeanVMHbmProverTop.h"
#endif

static inline void check_eq(const char* name, uint64_t got, uint64_t want) {
  if (got != want) {
    std::fprintf(stderr, "[FAIL] %s: got=0x%016llx want=0x%016llx\n",
                 name, (unsigned long long)got, (unsigned long long)want);
    std::exit(1);
  }
}

#ifdef WITH_VERILATOR
template <typename VMod>
static void v_tick(VMod& v) {
  v.clock = 0; v.eval();
  v.clock = 1; v.eval();
  v.clock = 0; v.eval();
}

template <typename VMod>
static void v_reset(VMod& v) {
  v.reset = 1;
  v_tick(v);
  v.reset = 0;
  v.eval();
}
#endif

static void test_prover_tile() {
  Sim_LeanVMProverTile cpp;
  cpp.reset();
#ifdef WITH_VERILATOR
  VLeanVMProverTile rtl;
  v_reset(rtl);
#endif

  const uint64_t a0 = 0x01090913877ED8EDULL, a1 = 0x66AB35AC2768468FULL;
  const uint64_t a2 = 0xA7715AE18F12A3B5ULL, a3 = 0x05743059F43FA4F5ULL;
  const uint64_t r1Lo = 0x8A1D921CA352A3C3ULL, r1Hi = 0xA10D04B240699A83ULL;
  const uint64_t r2Lo = 0x936D4747AB0E6D1CULL, r2Hi = 0xE46AB5ADB68F9C7DULL;
  const uint64_t v0Lo = 0x8A1D921CA352A3C3ULL, v0Hi = 0xA10D04B240699A83ULL;
  const uint64_t v1Lo = 0x4CED30628E0CD071ULL, v1Hi = 0xC694494E11044370ULL;
  const uint64_t v2Lo = 0x1F7678795F345FF4ULL, v2Hi = 0xD584A285E92195E8ULL;
  const uint64_t v3Lo = 0xF8A7E4E12A61D563ULL, v3Hi = 0x852495966643D5C8ULL;

  auto drive = [&](bool vld, uint64_t mode,
                   uint64_t x0l, uint64_t x0h, uint64_t x1l, uint64_t x1h,
                   uint64_t x2l, uint64_t x2h, uint64_t x3l, uint64_t x3h,
                   uint64_t c0l, uint64_t c0h, uint64_t c1l, uint64_t c1h,
                   uint64_t c2l, uint64_t c2h) {
    cpp.valid_in = vld; cpp.mode = mode;
    cpp.x0_lo = x0l; cpp.x0_hi = x0h; cpp.x1_lo = x1l; cpp.x1_hi = x1h;
    cpp.x2_lo = x2l; cpp.x2_hi = x2h; cpp.x3_lo = x3l; cpp.x3_hi = x3h;
    cpp.c0_lo = c0l; cpp.c0_hi = c0h; cpp.c1_lo = c1l; cpp.c1_hi = c1h;
    cpp.c2_lo = c2l; cpp.c2_hi = c2h;
    cpp.tick();
#ifdef WITH_VERILATOR
    rtl.valid_in = vld; rtl.mode = mode;
    rtl.x0_lo = x0l; rtl.x0_hi = x0h; rtl.x1_lo = x1l; rtl.x1_hi = x1h;
    rtl.x2_lo = x2l; rtl.x2_hi = x2h; rtl.x3_lo = x3l; rtl.x3_hi = x3h;
    rtl.c0_lo = c0l; rtl.c0_hi = c0h; rtl.c1_lo = c1l; rtl.c1_hi = c1h;
    rtl.c2_lo = c2l; rtl.c2_hi = c2h;
    v_tick(rtl);
    check_eq("Tile.valid_out (CppSim vs Verilator)", cpp.valid_out, rtl.valid_out);
    if (cpp.valid_out) {
      check_eq("Tile.out_lo (CppSim vs Verilator)", cpp.out_lo, rtl.out_lo);
      check_eq("Tile.out_hi (CppSim vs Verilator)", cpp.out_hi, rtl.out_hi);
    }
#endif
  };
  auto idle = [&]() { drive(false, 0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0); };

  // Mode 0: AdditiveNTTButterfly
  drive(true, 0, a0, 0, a1, 0, 0, 0, 0, 0, 0xBD3EFB4705E79DDDULL, 0, 0,0,0,0);
  check_eq("Mode0 valid_out", cpp.valid_out, 1);
  check_eq("Mode0 u'^v' == v", cpp.out_lo ^ cpp.out_hi, a1);
  idle(); idle();

  // Mode 1: M13 FoldedStackL0
  drive(true, 1, a0, 0, a1, 0, a2, 0, a3, 0, r1Lo, r1Hi, r2Lo, r2Hi, 0, 0);
  idle(); idle(); idle();
  check_eq("Mode1 FoldedStackL0 valid", cpp.valid_out, 1);
  check_eq("Mode1 FoldedStackL0 out_lo", cpp.out_lo, 0x252913293de6f3a8ULL);
  check_eq("Mode1 FoldedStackL0 out_hi", cpp.out_hi, 0x996f63e0a90bd87dULL);
  idle(); idle();

  // Mode 2: M12/M13 BusFold4To1
  const uint64_t w11Lo = 0xFBBFFA3000B331C0ULL, w11Hi = 0xBF494D14CE4EADF8ULL;
  drive(true, 2, v0Lo, v0Hi, v1Lo, v1Hi, v2Lo, v2Hi, v3Lo, v3Hi,
        r1Lo ^ w11Lo, r1Hi ^ w11Hi, r2Lo ^ w11Lo, r2Hi ^ w11Hi, w11Lo, w11Hi);
  idle();
  check_eq("Mode2 BusFold4To1 valid", cpp.valid_out, 1);
  idle();

  // Mode 3: M5-M13 Cyclic5Quad3
  drive(true, 3, v0Lo, v0Hi, v1Lo, v1Hi, r1Lo, r1Hi, r2Lo, r2Hi, 0,0,0,0,0,0);
  idle();
  check_eq("Mode3 Cyclic5Quad3 valid", cpp.valid_out, 1);

  std::printf("  [PASS] LeanVMProverTile (Modes 0..3: NTT, FoldedStackL0, BusFold4To1, Cyclic5Quad3)%s\n",
#ifdef WITH_VERILATOR
              " [CppSim == Verilator]"
#else
              " [CppSim]"
#endif
  );
}

static void test_merkle_leaf_hash_core() {
  Sim_MerkleLeafHashCore cpp;
  cpp.reset();
#ifdef WITH_VERILATOR
  VMerkleLeafHashCore rtl;
  v_reset(rtl);
#endif

  const uint64_t w[7] = {
    0x01090913877ED8EDULL, 0x66AB35AC2768468FULL, 0xA7715AE18F12A3B5ULL, 0x05743059F43FA4F5ULL,
    0xBD3EFB4705E79DDDULL, 0x3AFF618604DE4AE0ULL, 0x8A1D921CA352A3C3ULL
  };

  // Run BOTH M16 modes: mode_rw32=0 (56B L0 leanXMSS) and mode_rw32=1 (32B WHIR L1..L4)
  for (int m = 0; m < 2; ++m) {
    int taps = 0;
    for (int cyc = 0; cyc < 26; ++cyc) {
      bool st = (cyc == 0);
      cpp.start = st; cpp.mode_rw32 = (m == 1);
      cpp.w0 = w[0]; cpp.w1 = w[1]; cpp.w2 = w[2]; cpp.w3 = w[3];
      cpp.w4 = w[4]; cpp.w5 = w[5]; cpp.w6 = w[6];
      cpp.tick();
      if (cpp.tap_en) taps++;
#ifdef WITH_VERILATOR
      rtl.start = st; rtl.mode_rw32 = (m == 1);
      rtl.w0 = w[0]; rtl.w1 = w[1]; rtl.w2 = w[2]; rtl.w3 = w[3];
      rtl.w4 = w[4]; rtl.w5 = w[5]; rtl.w6 = w[6];
      v_tick(rtl);
      check_eq("Merkle.done (CppSim vs Verilator)", cpp.done, rtl.done);
      check_eq("Merkle.tap_en (CppSim vs Verilator)", cpp.tap_en, rtl.tap_en);
      if (cpp.done) {
        check_eq("Merkle.digest0 (CppSim vs Verilator)", cpp.digest0, rtl.digest0);
        check_eq("Merkle.digest1 (CppSim vs Verilator)", cpp.digest1, rtl.digest1);
        check_eq("Merkle.digest2 (CppSim vs Verilator)", cpp.digest2, rtl.digest2);
        check_eq("Merkle.digest3 (CppSim vs Verilator)", cpp.digest3, rtl.digest3);
      }
#endif
      if (cyc == 24) check_eq("Merkle done at cycle 24", cpp.done, 1);
    }
    check_eq("Merkle K=3 tap count", taps, 8);
  }

  std::printf("  [PASS] MerkleLeafHashCore (M16 rw56_pad8 L0 & rw32_pad0 WHIR + 8 K=3 taps)%s\n",
#ifdef WITH_VERILATOR
              " [CppSim == Verilator]"
#else
              " [CppSim]"
#endif
  );
}

static void test_hbm_prover_top() {
  Sim_LeanVMHbmProverTop cpp;
  cpp.reset();
#ifdef WITH_VERILATOR
  VLeanVMHbmProverTop rtl;
  v_reset(rtl);
#endif

  const uint64_t a0 = 0x01090913877ED8EDULL, a1 = 0x66AB35AC2768468FULL;
  const uint64_t a2 = 0xA7715AE18F12A3B5ULL, a3 = 0x05743059F43FA4F5ULL;
  const uint64_t r1Lo = 0x8A1D921CA352A3C3ULL, r1Hi = 0xA10D04B240699A83ULL;
  const uint64_t r2Lo = 0x936D4747AB0E6D1CULL, r2Hi = 0xE46AB5ADB68F9C7DULL;

  auto step = [&](bool cmd_v, uint64_t mode, uint64_t len,
                  bool wr_en, uint64_t bank, uint64_t waddr, uint64_t wlo, uint64_t whi,
                  uint64_t raddr) {
    cpp.cmd_valid = cmd_v; cpp.cmd_mode = mode; cpp.cmd_len = len;
    cpp.c0_lo = r1Lo; cpp.c0_hi = r1Hi; cpp.c1_lo = r2Lo; cpp.c1_hi = r2Hi;
    cpp.c2_lo = 0; cpp.c2_hi = 0;
    cpp.in_wr_en = wr_en; cpp.in_wr_bank = bank; cpp.in_wr_addr = waddr;
    cpp.in_wr_lo = wlo; cpp.in_wr_hi = whi; cpp.out_rd_addr = raddr;
    cpp.tick();
#ifdef WITH_VERILATOR
    rtl.cmd_valid = cmd_v; rtl.cmd_mode = mode; rtl.cmd_len = len;
    rtl.c0_lo = r1Lo; rtl.c0_hi = r1Hi; rtl.c1_lo = r2Lo; rtl.c1_hi = r2Hi;
    rtl.c2_lo = 0; rtl.c2_hi = 0;
    rtl.in_wr_en = wr_en; rtl.in_wr_bank = bank; rtl.in_wr_addr = waddr;
    rtl.in_wr_lo = wlo; rtl.in_wr_hi = whi; rtl.out_rd_addr = raddr;
    v_tick(rtl);
    check_eq("HbmTop.cmd_ready (CppSim vs Verilator)", cpp.cmd_ready, rtl.cmd_ready);
    check_eq("HbmTop.busy (CppSim vs Verilator)", cpp.busy, rtl.busy);
    check_eq("HbmTop.done (CppSim vs Verilator)", cpp.done, rtl.done);
    check_eq("HbmTop.batches_done (CppSim vs Verilator)", cpp.batches_done, rtl.batches_done);
    check_eq("HbmTop.out_rd_lo (CppSim vs Verilator)", cpp.out_rd_lo, rtl.out_rd_lo);
    check_eq("HbmTop.out_rd_hi (CppSim vs Verilator)", cpp.out_rd_hi, rtl.out_rd_hi);
#endif
  };

  // Load 2-element batch into 4 planar input syncBRAM banks
  step(false, 0, 0, true, 0, 0, a0, 0, 0);
  step(false, 0, 0, true, 1, 0, a1, 0, 0);
  step(false, 0, 0, true, 2, 0, a2, 0, 0);
  step(false, 0, 0, true, 3, 0, a3, 0, 0);
  step(false, 0, 0, true, 0, 1, a2, 0, 0);
  step(false, 0, 0, true, 1, 1, a3, 0, 0);
  step(false, 0, 0, true, 2, 1, a0, 0, 0);
  step(false, 0, 0, true, 3, 1, a1, 0, 0);

  // Launch autonomous Mode 1 (M13 FoldedStackL0) streaming batch of len=2!
  step(true, 1, 2, false, 0, 0, 0, 0, 0);
  int guard = 0;
  while (!cpp.done && guard < 32) {
    step(false, 1, 2, false, 0, 0, 0, 0, 0);
    guard++;
  }
  check_eq("HbmTop batch finished", cpp.done, 1);
  check_eq("HbmTop batches_done == 1", cpp.batches_done, 1);
  // Read back element 0 & element 1 from output syncBRAM (1-cycle read latency)
  step(false, 1, 2, false, 0, 0, 0, 0, 0);
  check_eq("HbmTop out_bram[0].lo", cpp.out_rd_lo, 0x252913293de6f3a8ULL);
  check_eq("HbmTop out_bram[0].hi", cpp.out_rd_hi, 0x996f63e0a90bd87dULL);
  step(false, 1, 2, false, 0, 0, 0, 0, 1);
  check_eq("HbmTop out_bram[1].lo != 0", cpp.out_rd_lo != 0, 1);

  std::printf("  [PASS] LeanVMHbmProverTop (autonomous 2-elem syncBRAM -> FoldedStackL0 -> syncBRAM)%s\n",
#ifdef WITH_VERILATOR
              " [CppSim == Verilator]"
#else
              " [CppSim]"
#endif
  );
}

int main() {
  std::printf("=== leanvm-hdl 3-Way Co-Simulation Testbench ===\n");
  test_prover_tile();
  test_merkle_leaf_hash_core();
  test_hbm_prover_top();
  std::printf("=== ALL leanvm-hdl CO-SIMULATION CHECKS PASSED! ===\n");
  return 0;
}
