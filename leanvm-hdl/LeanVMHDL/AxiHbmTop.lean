import LambdaHDL.Core.Type
import LambdaHDL.Core.Expr
import LambdaHDL.Core.Module
import LambdaHDL.Core.Builder
import LambdaHDL.Protocols.AXI4Lite
import LambdaHDL.Protocols.AXI4Burst
import LeanVMHDL.FieldTower
import LeanVMHDL.AffineGFNI
import LeanVMHDL.FoldedStackL0
import LeanVMHDL.BusGkr2Round
import LeanVMHDL.AdditiveNTT
import LeanVMHDL.ProverTile
import LeanVMHDL.ProverArray

/-!
# `LeanVMHDL.AxiHbmTop` — Real ARM AMBA AXI4-Lite CSR + AXI4-Burst HBM2 FPGA Accelerator SoC (`LeanVMFpgaTop`)

Wires our formally verified M16-synced `leanVM` hardware kernels directly into `lambda-hdl`'s
Z3-verified ARM AMBA protocol blocks (`AXI4Lite` + `AXI4Burst`):
1. **`LeanVMAxiLiteCSR`**: 32-bit ARM AMBA AXI4-Lite Slave CSR bank (BAR0 / AWS F2 OCL interface)
   with 4 Z3-verified ARM IHI 0022E stability assertions + auto-generated zero-drift C/C++ header
   `gen/leanvm_csr_regs.h`!
2. **`LeanVMHbmBurstDMA`**: 4-beat 64-byte `INCR` ARM AMBA AXI4 Burst Read DMA Master (`ARLEN=3`,
   `ARSIZE=4`, `ARBURST=1`) with 6 Z3-verified ARM IHI 0022E stability assertions!
3. **`LeanVMFpgaTop`**: Complete PCIe/AXI4-Lite controlled + AXI4-Burst HBM2 DMA-capable FPGA top-level
   engine streaming each 128-bit HBM2 beat directly (`0` staging FFs!) into `LeanVMHbmProverTop`'s
   4 planar `memBRAM` input banks (`beat_idx ∈ 0..3 -> in_wr_bank`), accumulating outputs in
   `SumcheckQuadAcc`, and driving `CantorNTTStageGen` & `WhirQueryGather` from CSRs.
-/

namespace LeanVMHDL.AxiHbmTop

open LambdaHDL HExpr LambdaHDL.Builder
open LambdaHDL.Protocols.AXI4Lite LambdaHDL.Protocols.AXI4Burst
open LeanVMHDL.FieldTower LeanVMHDL.AffineGFNI LeanVMHDL.FoldedStackL0
open LeanVMHDL.BusGkr2Round LeanVMHDL.AdditiveNTT LeanVMHDL.ProverTile LeanVMHDL.ProverArray

/-- Declarative 32-bit AXI4-Lite CSR map for `LeanVMFpgaTop` (shared 1:1 with `gen/leanvm_csr_regs.h`!). -/
def leanVMCSRs : List CSRDecl := [
  { name := "ctrl_start",    byteOffset := 0x00, access := .w1p,       doc := "W1P: pulse autonomous batch execution on LeanVMHbmProverTop" },
  { name := "ctrl_acc_clr",  byteOffset := 0x04, access := .w1p,       doc := "W1P: clear on-chip GF(2^128) sumcheck accumulator" },
  { name := "ctrl_dma_go",   byteOffset := 0x08, access := .w1p,       doc := "W1P: launch 4-beat 64B AXI4-Burst HBM2 read into planar input BRAM" },
  { name := "ctrl_ntt_go",   byteOffset := 0x0C, access := .w1p,       doc := "W1P: pulse CantorNTTStageGen address sweep" },
  { name := "ctrl_whir_go",  byteOffset := 0x10, access := .w1p,       doc := "W1P: pulse WhirQueryGather sibling-path sweep" },
  { name := "mode_cfg",      byteOffset := 0x14, access := .rw 0#32,   doc := "[1:0] prover mode (0=NTT, 1=FoldL0, 2=BusFold4, 3=Cyclic5)" },
  { name := "batch_len",     byteOffset := 0x18, access := .rw 1#32,   doc := "[7:0] autonomous batch element count (1..255)" },
  { name := "dma_addr_tag",  byteOffset := 0x1C, access := .rw 0#32,   doc := "[15:0] HBM word addr, [23:16] AXI tag, [31:24] dst BRAM slot" },
  { name := "c0_lo_l",       byteOffset := 0x20, access := .rw 0#32,   doc := "Challenge/weight c0_lo[31:0]" },
  { name := "c0_lo_h",       byteOffset := 0x24, access := .rw 0#32,   doc := "Challenge/weight c0_lo[63:32]" },
  { name := "c0_hi_l",       byteOffset := 0x28, access := .rw 0#32,   doc := "Challenge/weight c0_hi[31:0]" },
  { name := "c0_hi_h",       byteOffset := 0x2C, access := .rw 0#32,   doc := "Challenge/weight c0_hi[63:32]" },
  { name := "c1_lo_l",       byteOffset := 0x30, access := .rw 0#32,   doc := "Challenge/weight c1_lo[31:0]" },
  { name := "c1_lo_h",       byteOffset := 0x34, access := .rw 0#32,   doc := "Challenge/weight c1_lo[63:32]" },
  { name := "c1_hi_l",       byteOffset := 0x38, access := .rw 0#32,   doc := "Challenge/weight c1_hi[31:0]" },
  { name := "c1_hi_h",       byteOffset := 0x3C, access := .rw 0#32,   doc := "Challenge/weight c1_hi[63:32]" },
  { name := "c2_lo_l",       byteOffset := 0x40, access := .rw 0#32,   doc := "Challenge/weight c2_lo[31:0]" },
  { name := "c2_lo_h",       byteOffset := 0x44, access := .rw 0#32,   doc := "Challenge/weight c2_lo[63:32]" },
  { name := "c2_hi_l",       byteOffset := 0x48, access := .rw 0#32,   doc := "Challenge/weight c2_hi[31:0]" },
  { name := "c2_hi_h",       byteOffset := 0x4C, access := .rw 0#32,   doc := "Challenge/weight c2_hi[63:32]" },
  { name := "ntt_cfg",       byteOffset := 0x50, access := .rw 0x4#32, doc := "[4:0] log_n, [12:8] stage" },
  { name := "whir_cfg",      byteOffset := 0x54, access := .rw 0x4#32, doc := "[23:0] query_idx, [28:24] tree_depth" },
  { name := "status",        byteOffset := 0x60, access := .ro,        doc := "[0] busy, [1] done, [2] dma_ready, [3] ntt_busy, [4] whir_busy" },
  { name := "perf_cycles",   byteOffset := 0x64, access := .ro,        doc := "Active batch hardware cycle counter" },
  { name := "sum_lo_l",      byteOffset := 0x68, access := .ro,        doc := "Sumcheck accumulator acc_lo[31:0]" },
  { name := "sum_lo_h",      byteOffset := 0x6C, access := .ro,        doc := "Sumcheck accumulator acc_lo[63:32]" },
  { name := "sum_hi_l",      byteOffset := 0x70, access := .ro,        doc := "Sumcheck accumulator acc_hi[31:0]" },
  { name := "sum_hi_h",      byteOffset := 0x74, access := .ro,        doc := "Sumcheck accumulator acc_hi[63:32]" },
  { name := "dma_tiles",     byteOffset := 0x78, access := .ro,        doc := "Total completed 64B AXI4-Burst HBM2 DMA bursts" },
  { name := "sum_count",     byteOffset := 0x7C, access := .ro,        doc := "Total accumulated prover tile outputs since acc_clr" }
]

/-- Standalone Z3-verified ARM AMBA AXI4-Lite 32-bit CSR Slave for `leanvm-hdl`. -/
def leanVMAxiLiteCSRMod : HModule :=
  axi4LiteCSR "LeanVMAxiLiteCSR" leanVMCSRs

def leanVMAxiLiteCSRDesign : HDesign :=
  { top := "LeanVMAxiLiteCSR", modules := [leanVMAxiLiteCSRMod] }

/-- Standalone Z3-verified 4-beat 64-byte ARM AMBA AXI4 Burst DMA Reader for HBM2 channels. -/
def leanVMHbmBurstDMAMod : HModule :=
  axi4BurstDMA "LeanVMHbmBurstDMA"

def leanVMHbmBurstDMADesign : HDesign :=
  { top := "LeanVMHbmBurstDMA", modules := [leanVMHbmBurstDMAMod] }

/-- Emit zero-drift C/C++ CSR header directly from `leanVMCSRs`. -/
def emitLeanVMCSRHeader : String :=
  emitCSRHeader "LEANVM_CSR_REGS_H" "LEANVM_CSR" leanVMCSRs

/-- **Unit 10: `LeanVMFpgaTop`** — Complete ARM AMBA AXI4-Lite + AXI4-Burst HBM2 FPGA Accelerator SoC. -/
def leanVMFpgaTopMod : HModule :=
  buildModule "LeanVMFpgaTop" do
    -- ARM AMBA AXI4-Lite 32-bit Control Slave (PCIe BAR0 / AWS F2 OCL)
    let awValid ← inputBit "s_axil_awvalid"
    let awAddr  ← inputBV  "s_axil_awaddr" 12
    let wValid  ← inputBit "s_axil_wvalid"
    let wData   ← inputBV  "s_axil_wdata" 32
    let wStrb   ← inputBV  "s_axil_wstrb" 4
    let bReady  ← inputBit "s_axil_bready"
    let arValid ← inputBit "s_axil_arvalid"
    let arAddr  ← inputBV  "s_axil_araddr" 12
    let rReady  ← inputBit "s_axil_rready"

    -- ARM AMBA AXI4 Read Master (HBM2 Pseudo-Channel, 128-bit data, 4-beat INCR bursts = 64B/burst)
    let arReady ← inputBit "m_axi_arready"
    let rValid  ← inputBit "m_axi_rvalid"
    let rId     ← inputBV  "m_axi_rid" 8
    let rData   ← inputBV  "m_axi_rdata" 128
    let rResp   ← inputBV  "m_axi_rresp" 2
    let rLast   ← inputBit "m_axi_rlast"

    -- Direct planar output BRAM readback address
    let outRdAddr ← inputBV "out_rd_addr" 8

    -- Telemetry counter + latched destination BRAM slot + sticky done flag
    let cycCntR   ← reg (ty := .bv 32) "cyc_cnt_r"   0#32
    let dmaSlotR  ← reg (ty := .bv 8)  "dma_slot_r"  0#8
    let batchDoneSticky ← reg (ty := .bit) "batch_done_r" false

    -- Forward wires resolved after submodules? No: wire `uCsr` RO inputs via clean registers only where needed,
    -- or even simpler: clear `batchDoneSticky` synchronously on `ctrl_start_pulse` and wait 1 cycle?
    -- Wait: `uCsr` is instantiated BEFORE `uProver`/`uAcc`/`uDma`, so `uCsr`'s inputs must exist first.
    -- Keep `sumLoR`/`sumHiR`/`sumCntR`/`dmaTilesR`, and update `statusR` with `startPulse` masked out!
    let statusR   ← reg (ty := .bv 32) "status_r"    0#32
    let sumLoR    ← reg (ty := .bv 64) "sum_lo_r"    0#64
    let sumHiR    ← reg (ty := .bv 64) "sum_hi_r"    0#64
    let sumCntR   ← reg (ty := .bv 32) "sum_cnt_r"   0#32
    let dmaTilesR ← reg (ty := .bv 32) "dma_tiles_r" 0#32

    -- 1. Z3-verified ARM AMBA AXI4-Lite CSR Slave
    let uCsr ← submod "u_axil_csr" leanVMAxiLiteCSRMod [
      { portName := "s_axil_awvalid", ty := .bit,   expr := awValid },
      { portName := "s_axil_awaddr",  ty := .bv 12, expr := awAddr },
      { portName := "s_axil_wvalid",  ty := .bit,   expr := wValid },
      { portName := "s_axil_wdata",   ty := .bv 32, expr := wData },
      { portName := "s_axil_wstrb",   ty := .bv 4,  expr := wStrb },
      { portName := "s_axil_bready",  ty := .bit,   expr := bReady },
      { portName := "s_axil_arvalid", ty := .bit,   expr := arValid },
      { portName := "s_axil_araddr",  ty := .bv 12, expr := arAddr },
      { portName := "s_axil_rready",  ty := .bit,   expr := rReady },
      { portName := "status_in",      ty := .bv 32, expr := statusR.val },
      { portName := "perf_cycles_in", ty := .bv 32, expr := cycCntR.val },
      { portName := "sum_lo_l_in",    ty := .bv 32, expr := HExpr.bvSlice sumLoR.val 0 32 },
      { portName := "sum_lo_h_in",    ty := .bv 32, expr := HExpr.bvSlice sumLoR.val 32 32 },
      { portName := "sum_hi_l_in",    ty := .bv 32, expr := HExpr.bvSlice sumHiR.val 0 32 },
      { portName := "sum_hi_h_in",    ty := .bv 32, expr := HExpr.bvSlice sumHiR.val 32 32 },
      { portName := "dma_tiles_in",   ty := .bv 32, expr := dmaTilesR.val },
      { portName := "sum_count_in",   ty := .bv 32, expr := sumCntR.val }
    ]

    let startPulse  := uCsr.out "ctrl_start_pulse"   .bit
    let accClrPulse := uCsr.out "ctrl_acc_clr_pulse" .bit
    let dmaGoPulse  := uCsr.out "ctrl_dma_go_pulse"  .bit
    let nttGoPulse  := uCsr.out "ctrl_ntt_go_pulse"  .bit
    let whirGoPulse := uCsr.out "ctrl_whir_go_pulse" .bit
    let modeCfg     := uCsr.out "mode_cfg_out"       (.bv 32)
    let batchLenCfg := uCsr.out "batch_len_out"      (.bv 32)
    let dmaAddrTag  := uCsr.out "dma_addr_tag_out"   (.bv 32)
    let nttCfg      := uCsr.out "ntt_cfg_out"        (.bv 32)
    let whirCfg     := uCsr.out "whir_cfg_out"       (.bv 32)

    let c0Lo ← wire "c0_lo_w" (HExpr.bvCat (uCsr.out "c0_lo_h_out" (.bv 32)) (uCsr.out "c0_lo_l_out" (.bv 32)))
    let c0Hi ← wire "c0_hi_w" (HExpr.bvCat (uCsr.out "c0_hi_h_out" (.bv 32)) (uCsr.out "c0_hi_l_out" (.bv 32)))
    let c1Lo ← wire "c1_lo_w" (HExpr.bvCat (uCsr.out "c1_lo_h_out" (.bv 32)) (uCsr.out "c1_lo_l_out" (.bv 32)))
    let c1Hi ← wire "c1_hi_w" (HExpr.bvCat (uCsr.out "c1_hi_h_out" (.bv 32)) (uCsr.out "c1_hi_l_out" (.bv 32)))
    let c2Lo ← wire "c2_lo_w" (HExpr.bvCat (uCsr.out "c2_lo_h_out" (.bv 32)) (uCsr.out "c2_lo_l_out" (.bv 32)))
    let c2Hi ← wire "c2_hi_w" (HExpr.bvCat (uCsr.out "c2_hi_h_out" (.bv 32)) (uCsr.out "c2_hi_l_out" (.bv 32)))

    -- 2. Z3-verified 4-beat 64B ARM AMBA AXI4 Burst Read DMA Master
    let uDma ← submod "u_hbm_dma" leanVMHbmBurstDMAMod [
      { portName := "cmd_valid",     ty := .bit,    expr := dmaGoPulse },
      { portName := "cmd_addr",      ty := .bv 16,  expr := HExpr.bvSlice dmaAddrTag 0 16 },
      { portName := "cmd_tag",       ty := .bv 8,   expr := HExpr.bvSlice dmaAddrTag 16 8 },
      { portName := "m_axi_arready", ty := .bit,    expr := arReady },
      { portName := "m_axi_rvalid",  ty := .bit,    expr := rValid },
      { portName := "m_axi_rid",     ty := .bv 8,   expr := rId },
      { portName := "m_axi_rdata",   ty := .bv 128, expr := rData },
      { portName := "m_axi_rresp",   ty := .bv 2,   expr := rResp },
      { portName := "m_axi_rlast",   ty := .bit,    expr := rLast }
    ]

    let beatValid := uDma.out "beat_valid" .bit
    let beatIdx   := uDma.out "beat_idx"   (.bv 2)
    let beatLo ← wire "beat_lo_w" (HExpr.bvCat (uDma.out "beat_d1" (.bv 32)) (uDma.out "beat_d0" (.bv 32)))
    let beatHi ← wire "beat_hi_w" (HExpr.bvCat (uDma.out "beat_d3" (.bv 32)) (uDma.out "beat_d2" (.bv 32)))

    whenRule "rule_latch_dma_slot" (dmaGoPulse &&& uDma.out "cmd_ready" .bit) do
      assign dmaSlotR (HExpr.bvSlice dmaAddrTag 24 8)

    -- Stream every 128-bit HBM2 beat directly into the corresponding planar BRAM bank (`beat_idx ∈ 0..3`)!
    let uProver ← submod "u_prover_top" leanVMHbmProverTopMod [
      { portName := "cmd_valid",   ty := .bit,   expr := startPulse },
      { portName := "cmd_mode",    ty := .bv 2,  expr := HExpr.bvSlice modeCfg 0 2 },
      { portName := "cmd_len",     ty := .bv 8,  expr := HExpr.bvSlice batchLenCfg 0 8 },
      { portName := "c0_lo",       ty := .bv 64, expr := c0Lo },
      { portName := "c0_hi",       ty := .bv 64, expr := c0Hi },
      { portName := "c1_lo",       ty := .bv 64, expr := c1Lo },
      { portName := "c1_hi",       ty := .bv 64, expr := c1Hi },
      { portName := "c2_lo",       ty := .bv 64, expr := c2Lo },
      { portName := "c2_hi",       ty := .bv 64, expr := c2Hi },
      { portName := "in_wr_en",    ty := .bit,   expr := beatValid },
      { portName := "in_wr_bank",  ty := .bv 2,  expr := beatIdx },
      { portName := "in_wr_addr",  ty := .bv 8,  expr := dmaSlotR.val },
      { portName := "in_wr_lo",    ty := .bv 64, expr := beatLo },
      { portName := "in_wr_hi",    ty := .bv 64, expr := beatHi },
      { portName := "out_rd_addr", ty := .bv 8,  expr := outRdAddr }
    ]

    let proverBusy := uProver.out "busy" .bit
    let proverDone := uProver.out "done" .bit

    -- 3. On-chip GF(2^128) Sumcheck Accumulator fed directly by `u_prover_top` write-back stream
    let uAcc ← submod "u_sumcheck_acc" sumcheckQuadAccMod [
      { portName := "clear",     ty := .bit,   expr := accClrPulse },
      { portName := "valid_in",  ty := .bit,   expr := uProver.out "wb_valid" .bit },
      { portName := "lane_mask", ty := .bv 4,  expr := .litBV 1#4 },
      { portName := "l0_lo",     ty := .bv 64, expr := uProver.out "wb_lo" (.bv 64) },
      { portName := "l0_hi",     ty := .bv 64, expr := uProver.out "wb_hi" (.bv 64) },
      { portName := "l1_lo",     ty := .bv 64, expr := .litBV 0#64 },
      { portName := "l1_hi",     ty := .bv 64, expr := .litBV 0#64 },
      { portName := "l2_lo",     ty := .bv 64, expr := .litBV 0#64 },
      { portName := "l2_hi",     ty := .bv 64, expr := .litBV 0#64 },
      { portName := "l3_lo",     ty := .bv 64, expr := .litBV 0#64 },
      { portName := "l3_hi",     ty := .bv 64, expr := .litBV 0#64 }
    ]

    -- 4. Autonomous Cantor Additive NTT & WHIR Query Gather Address Generators
    let uNttGen ← submod "u_ntt_gen" cantorNTTStageGenMod [
      { portName := "start", ty := .bit,  expr := nttGoPulse },
      { portName := "log_n", ty := .bv 5, expr := HExpr.bvSlice nttCfg 0 5 },
      { portName := "stage", ty := .bv 5, expr := HExpr.bvSlice nttCfg 8 5 }
    ]

    let uWhirGen ← submod "u_whir_gen" whirQueryGatherMod [
      { portName := "start",      ty := .bit,   expr := whirGoPulse },
      { portName := "query_idx",  ty := .bv 24, expr := HExpr.bvSlice whirCfg 0 24 },
      { portName := "tree_depth", ty := .bv 5,  expr := HExpr.bvSlice whirCfg 24 5 }
    ]

    whenRule "rule_done_clear" startPulse do
      assign batchDoneSticky (.litBit false)
      assign cycCntR         (.litBV 0#32)

    whenRule "rule_done_set" (proverDone &&& ~~~startPulse) do
      assign batchDoneSticky (.litBit true)

    whenRule "rule_cyc_inc" (proverBusy &&& ~~~startPulse) do
      assign cycCntR (cycCntR.val + .litBV 1#32)

    let doneEffective := batchDoneSticky.val &&& ~~~startPulse
    let busyEffective := proverBusy ||| startPulse
    let stPacked ← wire "st_packed_w" (
      HExpr.bvCat (.litBV 0#27)
      (HExpr.bvCat (.mux (uWhirGen.out "busy" .bit) (.litBV 1#1) (.litBV 0#1))
      (HExpr.bvCat (.mux (uNttGen.out "busy" .bit)  (.litBV 1#1) (.litBV 0#1))
      (HExpr.bvCat (.mux (uDma.out "cmd_ready" .bit) (.litBV 1#1) (.litBV 0#1))
      (HExpr.bvCat (.mux doneEffective (.litBV 1#1) (.litBV 0#1))
                   (.mux busyEffective (.litBV 1#1) (.litBV 0#1)))))))

    alwaysRule "rule_telemetry_update" do
      assign statusR   stPacked
      assign sumLoR    (uAcc.out "acc_lo" (.bv 64))
      assign sumHiR    (uAcc.out "acc_hi" (.bv 64))
      assign sumCntR   (uAcc.out "count"  (.bv 32))
      assign dmaTilesR (uDma.out "tiles_done_out" (.bv 32))

    -- ARM AMBA AXI4-Lite Slave outputs
    output "s_axil_awready" (uCsr.out "s_axil_awready" .bit)
    output "s_axil_wready"  (uCsr.out "s_axil_wready"  .bit)
    output "s_axil_bvalid"  (uCsr.out "s_axil_bvalid"  .bit)
    output "s_axil_bresp"   (uCsr.out "s_axil_bresp"   (.bv 2))
    output "s_axil_arready" (uCsr.out "s_axil_arready" .bit)
    output "s_axil_rvalid"  (uCsr.out "s_axil_rvalid"  .bit)
    output "s_axil_rdata"   (uCsr.out "s_axil_rdata"   (.bv 32))
    output "s_axil_rresp"   (uCsr.out "s_axil_rresp"   (.bv 2))

    -- ARM AMBA AXI4 Burst Read Master outputs (HBM2 Pseudo-Channel)
    output "m_axi_arvalid"  (uDma.out "m_axi_arvalid" .bit)
    output "m_axi_araddr"   (uDma.out "m_axi_araddr"  (.bv 32))
    output "m_axi_arid"     (uDma.out "m_axi_arid"    (.bv 8))
    output "m_axi_arlen"    (uDma.out "m_axi_arlen"   (.bv 8))
    output "m_axi_arsize"   (uDma.out "m_axi_arsize"  (.bv 3))
    output "m_axi_arburst"  (uDma.out "m_axi_arburst" (.bv 2))
    output "m_axi_rready"   (uDma.out "m_axi_rready"  .bit)

    -- Direct planar output BRAM readback + NTT/WHIR address streams
    output "out_rd_lo"      (uProver.out "out_rd_lo" (.bv 64))
    output "out_rd_hi"      (uProver.out "out_rd_hi" (.bv 64))
    output "ntt_valid"      (uNttGen.out "valid_out" .bit)
    output "ntt_idx_u"      (uNttGen.out "idx_u"     (.bv 24))
    output "ntt_idx_v"      (uNttGen.out "idx_v"     (.bv 24))
    output "ntt_tw_idx"     (uNttGen.out "tw_idx"    (.bv 24))
    output "whir_valid"     (uWhirGen.out "valid_out"   .bit)
    output "whir_level"     (uWhirGen.out "level"       (.bv 5))
    output "whir_sib_idx"   (uWhirGen.out "sibling_idx" (.bv 24))
    output "whir_is_right"  (uWhirGen.out "is_right"    .bit)

def leanVMFpgaTopDesign : HDesign :=
  { top := "LeanVMFpgaTop",
    modules := [mulKPipeMod, mulEPipeMod, additiveNTTButterflyMod, foldedStackL0Mod,
                busFold4To1Mod, cyclic5Quad3Mod, leanVMProverTileMod, leanVMStreamCtrlMod,
                leanVMHbmProverTopMod, sumcheckQuadAccMod, cantorNTTStageGenMod,
                whirQueryGatherMod, leanVMAxiLiteCSRMod, leanVMHbmBurstDMAMod,
                leanVMFpgaTopMod] }

end LeanVMHDL.AxiHbmTop
