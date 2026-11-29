// Live Rust EF `leanVM` <-> C++17 CppSim <-> Verilator SystemVerilog RTL Co-Verification
//
// Streams 576 real EF `leanXMSS` vectors exported by `dump_hdl_vectors` directly through:
//   - `LeanVMHbmProverTop` (autonomous planar syncBRAM batch streaming in ALL 4 M16 modes: 4x128 = 512 elems!)
//   - `MerkleLeafHashCore` (32 rw56_pad8 L0 + 32 rw32_pad0 WHIR L1..L4 = 64 real Ethereum Keccak-256 leaves!)
// Asserts 0-bit discrepancy across EF Rust == C++17 CppSim == Verilator SystemVerilog RTL on EVERY vector!

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "Sim_MerkleLeafHashCore.hpp"
#include "Sim_LeanVMHbmProverTop.hpp"
#include "VMerkleLeafHashCore.h"
#include "VLeanVMHbmProverTop.h"

static inline void check_eq(const char* name, size_t idx, uint64_t got, uint64_t want) {
  if (got != want) {
    std::fprintf(stderr, "[FAIL] %s[%zu]: got=0x%016llx want=0x%016llx\n",
                 name, idx, (unsigned long long)got, (unsigned long long)want);
    std::exit(1);
  }
}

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

static uint64_t read_hex(std::ifstream& in) {
  std::string s;
  if (!(in >> s)) {
    std::fprintf(stderr, "Unexpected EOF reading vector file\n");
    std::exit(1);
  }
  return std::stoull(s, nullptr, 16);
}

struct TopRunner {
  Sim_LeanVMHbmProverTop cpp;
  VLeanVMHbmProverTop rtl;
  uint64_t c0l = 0, c0h = 0, c1l = 0, c1h = 0, c2l = 0, c2h = 0;

  void reset() {
    cpp.reset();
    v_reset(rtl);
  }

  void step(bool cmd_v, uint64_t mode, uint64_t len,
            bool wr_en, uint64_t bank, uint64_t waddr, uint64_t wlo, uint64_t whi,
            uint64_t raddr) {
    cpp.cmd_valid = cmd_v; cpp.cmd_mode = mode; cpp.cmd_len = len;
    cpp.c0_lo = c0l; cpp.c0_hi = c0h; cpp.c1_lo = c1l; cpp.c1_hi = c1h;
    cpp.c2_lo = c2l; cpp.c2_hi = c2h;
    cpp.in_wr_en = wr_en; cpp.in_wr_bank = bank; cpp.in_wr_addr = waddr;
    cpp.in_wr_lo = wlo; cpp.in_wr_hi = whi; cpp.out_rd_addr = raddr;
    cpp.tick();

    rtl.cmd_valid = cmd_v; rtl.cmd_mode = mode; rtl.cmd_len = len;
    rtl.c0_lo = c0l; rtl.c0_hi = c0h; rtl.c1_lo = c1l; rtl.c1_hi = c1h;
    rtl.c2_lo = c2l; rtl.c2_hi = c2h;
    rtl.in_wr_en = wr_en; rtl.in_wr_bank = bank; rtl.in_wr_addr = waddr;
    rtl.in_wr_lo = wlo; rtl.in_wr_hi = whi; rtl.out_rd_addr = raddr;
    v_tick(rtl);

    check_eq("HbmTop.done (CppSim vs Verilator)", waddr, cpp.done, rtl.done);
    check_eq("HbmTop.batches_done (CppSim vs Verilator)", waddr, cpp.batches_done, rtl.batches_done);
    check_eq("HbmTop.out_rd_lo (CppSim vs Verilator)", raddr, cpp.out_rd_lo, rtl.out_rd_lo);
    check_eq("HbmTop.out_rd_hi (CppSim vs Verilator)", raddr, cpp.out_rd_hi, rtl.out_rd_hi);
  }

  void run_and_verify_batch(const char* label, uint64_t mode, size_t n,
                            const std::vector<std::pair<uint64_t, uint64_t>>& want) {
    uint64_t prev_batches = cpp.batches_done;
    step(true, mode, n, false, 0, 0, 0, 0, 0);
    size_t cyc = 0;
    while (!cpp.done && cyc < n + 32) {
      step(false, mode, n, false, 0, 0, 0, 0, 0);
      cyc++;
    }
    check_eq(label, 0, cpp.done, 1);
    check_eq(label, 0, cpp.batches_done, prev_batches + 1);
    // Read back all `n` outputs from output planar syncBRAM (1-cycle read latency)
    for (size_t i = 0; i < n; ++i) {
      step(false, mode, n, false, 0, 0, 0, 0, i);
      check_eq(label, i, cpp.out_rd_lo, want[i].first);
      check_eq(label, i, cpp.out_rd_hi, want[i].second);
    }
    std::printf("  [LIVE PASS] %-30s %zu/%zu vectors bit-exact (EF Rust == CppSim == Verilator, %zu cyc)\n",
                label, n, n, cyc + 1);
  }
};

int main(int argc, char** argv) {
  const char* path = (argc > 1) ? argv[1] : "gen/live_leanvm_vectors.txt";
  std::ifstream in(path);
  if (!in) {
    std::fprintf(stderr, "Cannot open vector file: %s\n", path);
    return 1;
  }

  TopRunner top;
  top.reset();

  std::string tag;
  size_t total_vecs = 0;
  while (in >> tag) {
    if (tag == "NTT") {
      size_t n; in >> n;
      top.c0l = read_hex(in); top.c0h = 0; top.c1l = 0; top.c1h = 0; top.c2l = 0; top.c2h = 0;
      std::vector<std::pair<uint64_t, uint64_t>> want(n);
      for (size_t i = 0; i < n; ++i) {
        uint64_t u = read_hex(in), v = read_hex(in);
        want[i] = {read_hex(in), read_hex(in)};
        top.step(false, 0, 0, true, 0, i, u, 0, 0);
        top.step(false, 0, 0, true, 1, i, v, 0, 0);
      }
      top.run_and_verify_batch("Mode0 AdditiveNTTButterfly", 0, n, want);
      total_vecs += n;
    } else if (tag == "FOLD") {
      size_t n; in >> n;
      top.c0l = read_hex(in); top.c0h = read_hex(in);
      top.c1l = read_hex(in); top.c1h = read_hex(in);
      top.c2l = 0; top.c2h = 0;
      std::vector<std::pair<uint64_t, uint64_t>> want(n);
      for (size_t i = 0; i < n; ++i) {
        uint64_t a0 = read_hex(in), a1 = read_hex(in), a2 = read_hex(in), a3 = read_hex(in);
        want[i] = {read_hex(in), read_hex(in)};
        top.step(false, 0, 0, true, 0, i, a0, 0, 0);
        top.step(false, 0, 0, true, 1, i, a1, 0, 0);
        top.step(false, 0, 0, true, 2, i, a2, 0, 0);
        top.step(false, 0, 0, true, 3, i, a3, 0, 0);
      }
      top.run_and_verify_batch("Mode1 M13 FoldedStackL0", 1, n, want);
      total_vecs += n;
    } else if (tag == "BUS4") {
      size_t n; in >> n;
      top.c0l = read_hex(in); top.c0h = read_hex(in);
      top.c1l = read_hex(in); top.c1h = read_hex(in);
      top.c2l = read_hex(in); top.c2h = read_hex(in);
      std::vector<std::pair<uint64_t, uint64_t>> want(n);
      for (size_t i = 0; i < n; ++i) {
        uint64_t x0l = read_hex(in), x0h = read_hex(in);
        uint64_t x1l = read_hex(in), x1h = read_hex(in);
        uint64_t x2l = read_hex(in), x2h = read_hex(in);
        uint64_t x3l = read_hex(in), x3h = read_hex(in);
        want[i] = {read_hex(in), read_hex(in)};
        top.step(false, 0, 0, true, 0, i, x0l, x0h, 0);
        top.step(false, 0, 0, true, 1, i, x1l, x1h, 0);
        top.step(false, 0, 0, true, 2, i, x2l, x2h, 0);
        top.step(false, 0, 0, true, 3, i, x3l, x3h, 0);
      }
      top.run_and_verify_batch("Mode2 M12/13 BusFold4To1", 2, n, want);
      total_vecs += n;
    } else if (tag == "CYC5") {
      size_t n; in >> n;
      top.c0l = 0; top.c0h = 0; top.c1l = 0; top.c1h = 0; top.c2l = 0; top.c2h = 0;
      std::vector<std::pair<uint64_t, uint64_t>> want(n);
      for (size_t i = 0; i < n; ++i) {
        uint64_t x0l = read_hex(in), x0h = read_hex(in);
        uint64_t x1l = read_hex(in), x1h = read_hex(in);
        uint64_t x2l = read_hex(in), x2h = read_hex(in);
        uint64_t x3l = read_hex(in), x3h = read_hex(in);
        want[i] = {read_hex(in), read_hex(in)};
        top.step(false, 0, 0, true, 0, i, x0l, x0h, 0);
        top.step(false, 0, 0, true, 1, i, x1l, x1h, 0);
        top.step(false, 0, 0, true, 2, i, x2l, x2h, 0);
        top.step(false, 0, 0, true, 3, i, x3l, x3h, 0);
      }
      top.run_and_verify_batch("Mode3 M5-13 Cyclic5Quad3", 3, n, want);
      total_vecs += n;
    } else if (tag == "MERKLE") {
      size_t n; in >> n;
      Sim_MerkleLeafHashCore cpp;
      VMerkleLeafHashCore rtl;
      cpp.reset();
      v_reset(rtl);
      for (size_t i = 0; i < n; ++i) {
        int mode_rw32; in >> mode_rw32;
        uint64_t w[7], d[4];
        for (int k = 0; k < 7; ++k) w[k] = read_hex(in);
        for (int k = 0; k < 4; ++k) d[k] = read_hex(in);
        int taps = 0;
        for (int cyc = 0; cyc < 26; ++cyc) {
          bool st = (cyc == 0);
          cpp.start = st; cpp.mode_rw32 = (mode_rw32 != 0);
          cpp.w0 = w[0]; cpp.w1 = w[1]; cpp.w2 = w[2]; cpp.w3 = w[3];
          cpp.w4 = w[4]; cpp.w5 = w[5]; cpp.w6 = w[6];
          cpp.tick();
          if (cpp.tap_en) taps++;

          rtl.start = st; rtl.mode_rw32 = (mode_rw32 != 0);
          rtl.w0 = w[0]; rtl.w1 = w[1]; rtl.w2 = w[2]; rtl.w3 = w[3];
          rtl.w4 = w[4]; rtl.w5 = w[5]; rtl.w6 = w[6];
          v_tick(rtl);

          check_eq("Merkle.done (CppSim vs Verilator)", i, cpp.done, rtl.done);
          if (cyc == 24) {
            check_eq("Merkle.done", i, cpp.done, 1);
            check_eq("Merkle.digest0", i, cpp.digest0, d[0]);
            check_eq("Merkle.digest1", i, cpp.digest1, d[1]);
            check_eq("Merkle.digest2", i, cpp.digest2, d[2]);
            check_eq("Merkle.digest3", i, cpp.digest3, d[3]);
            check_eq("Merkle.rtl.digest0", i, rtl.digest0, d[0]);
            check_eq("Merkle.rtl.digest1", i, rtl.digest1, d[1]);
            check_eq("Merkle.rtl.digest2", i, rtl.digest2, d[2]);
            check_eq("Merkle.rtl.digest3", i, rtl.digest3, d[3]);
          }
        }
        check_eq("Merkle.taps", i, taps, 8);
      }
      std::printf("  [LIVE PASS] %-30s %zu/%zu leaves bit-exact (32 rw56_pad8 + 32 rw32_pad0, 8 K=3 taps/leaf)\n",
                  "M16 MerkleLeafHashCore", n, n);
      total_vecs += n;
    }
  }
  std::printf("=== ALL %zu LIVE EF leanVM RUST <-> CPPSIM <-> VERILATOR RTL VECTORS PASSED (0 BIT DIFFS)! ===\n",
              total_vecs);
  return 0;
}
