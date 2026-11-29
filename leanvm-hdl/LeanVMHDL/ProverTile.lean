import LambdaHDL.Core.Type
import LambdaHDL.Core.Expr
import LambdaHDL.Core.Module
import LambdaHDL.Core.Builder
import LeanVMHDL.FieldTower
import LeanVMHDL.AffineGFNI
import LeanVMHDL.KeccakPipe
import LeanVMHDL.FoldedStackL0
import LeanVMHDL.BusGkr2Round
import LeanVMHDL.AdditiveNTT

/-!
# `LeanVMHDL.ProverTile` — Composed M16-Synced `LeanVMProverTile` & `LeanVMAxiHbmShell`

Top-level hierarchical `lambda-hdl` FPGA/ASIC prover tile combining every M16-synced accelerator core
with explicit `syncBRAM` scratchpad memory (`RAMB18E1`/`RAMB36E1`), guarded atomic dispatch rules,
and formal `HAssert` safety invariants proved via Z3 BMC & Unbounded $k$-Induction:
- Mode `0`: `AdditiveNTTButterfly` (WHIR L0 encoding)
- Mode `1`: `FoldedStackL0` (M13 Zero-Write PCS L0 Round 1+2 fused fold)
- Mode `2`: `BusFold4To1` (M12/M13 Two-Rounds-Per-Pass `4→1` Bus GKR fold)
- Mode `3`: `Cyclic5Quad3` (M5–M13 Exact 3-Product Cyclic-5 Keccak GKR `quad_sums`)
- Plus `LeanVMAxiHbmShell`: HBM/AXI4-compatible streaming wrapper with `256 × 128-bit` `syncBRAM`
  planar `(lo, hi)` scratchpad + guarded backpressure FSM.
-/

namespace LeanVMHDL.ProverTile

open LambdaHDL HExpr LambdaHDL.Builder
open LeanVMHDL.FieldTower LeanVMHDL.AffineGFNI LeanVMHDL.KeccakPipe
open LeanVMHDL.FoldedStackL0 LeanVMHDL.BusGkr2Round LeanVMHDL.AdditiveNTT

/-- **Unit 7a: `LeanVMProverTile`** — Multi-mode hierarchical prover datapath tile instantiating
    `AdditiveNTTButterfly`, `FoldedStackL0`, `BusFold4To1`, and `Cyclic5Quad3` via `submodTyped`. -/
def leanVMProverTileMod : HModule :=
  buildModule "LeanVMProverTile" do
    let validIn ← inputBit "valid_in"
    let mode    ← inputBV "mode" 2
    -- 4 × 128-bit planar operand slots `(lo, hi)` + 2 × 128-bit challenge/weight slots
    let x0Lo ← inputBV "x0_lo" 64; let x0Hi ← inputBV "x0_hi" 64
    let x1Lo ← inputBV "x1_lo" 64; let x1Hi ← inputBV "x1_hi" 64
    let x2Lo ← inputBV "x2_lo" 64; let x2Hi ← inputBV "x2_hi" 64
    let x3Lo ← inputBV "x3_lo" 64; let x3Hi ← inputBV "x3_hi" 64
    let c0Lo ← inputBV "c0_lo" 64; let c0Hi ← inputBV "c0_hi" 64
    let c1Lo ← inputBV "c1_lo" 64; let c1Hi ← inputBV "c1_hi" 64
    let c2Lo ← inputBV "c2_lo" 64; let c2Hi ← inputBV "c2_hi" 64

    let enNtt  ← wire "en_ntt"  (validIn &&& (mode === .litBV 0#2))
    let enFold ← wire "en_fold" (validIn &&& (mode === .litBV 1#2))
    let enBus  ← wire "en_bus"  (validIn &&& (mode === .litBV 2#2))
    let enCyc  ← wire "en_cyc"  (validIn &&& (mode === .litBV 3#2))

    let uNtt ← submod "u_ntt" additiveNTTButterflyMod [
      { portName := "valid_in", ty := .bit,   expr := enNtt },
      { portName := "u",        ty := .bv 64, expr := x0Lo },
      { portName := "v",        ty := .bv 64, expr := x1Lo },
      { portName := "tw",       ty := .bv 64, expr := c0Lo }
    ]

    let uFold ← submod "u_folded_l0" foldedStackL0Mod [
      { portName := "valid_in", ty := .bit,   expr := enFold },
      { portName := "a0",       ty := .bv 64, expr := x0Lo },
      { portName := "a1",       ty := .bv 64, expr := x1Lo },
      { portName := "a2",       ty := .bv 64, expr := x2Lo },
      { portName := "a3",       ty := .bv 64, expr := x3Lo },
      { portName := "r1_lo",    ty := .bv 64, expr := c0Lo },
      { portName := "r1_hi",    ty := .bv 64, expr := c0Hi },
      { portName := "r2_lo",    ty := .bv 64, expr := c1Lo },
      { portName := "r2_hi",    ty := .bv 64, expr := c1Hi }
    ]

    let uBus ← submod "u_bus_fold4" busFold4To1Mod [
      { portName := "valid_in", ty := .bit,   expr := enBus },
      { portName := "v0_lo",    ty := .bv 64, expr := x0Lo },
      { portName := "v0_hi",    ty := .bv 64, expr := x0Hi },
      { portName := "v1_lo",    ty := .bv 64, expr := x1Lo },
      { portName := "v1_hi",    ty := .bv 64, expr := x1Hi },
      { portName := "v2_lo",    ty := .bv 64, expr := x2Lo },
      { portName := "v2_hi",    ty := .bv 64, expr := x2Hi },
      { portName := "v3_lo",    ty := .bv 64, expr := x3Lo },
      { portName := "v3_hi",    ty := .bv 64, expr := x3Hi },
      { portName := "w01_lo",   ty := .bv 64, expr := c0Lo },
      { portName := "w01_hi",   ty := .bv 64, expr := c0Hi },
      { portName := "w10_lo",   ty := .bv 64, expr := c1Lo },
      { portName := "w10_hi",   ty := .bv 64, expr := c1Hi },
      { portName := "w11_lo",   ty := .bv 64, expr := c2Lo },
      { portName := "w11_hi",   ty := .bv 64, expr := c2Hi }
    ]

    let uCyc ← submod "u_cyclic5" cyclic5Quad3Mod [
      { portName := "valid_in", ty := .bit,   expr := enCyc },
      { portName := "p0_lo",    ty := .bv 64, expr := x0Lo },
      { portName := "p0_hi",    ty := .bv 64, expr := x0Hi },
      { portName := "p1_lo",    ty := .bv 64, expr := x1Lo },
      { portName := "p1_hi",    ty := .bv 64, expr := x1Hi },
      { portName := "q0_lo",    ty := .bv 64, expr := x2Lo },
      { portName := "q0_hi",    ty := .bv 64, expr := x2Hi },
      { portName := "q1_lo",    ty := .bv 64, expr := x3Lo },
      { portName := "q1_hi",    ty := .bv 64, expr := x3Hi }
    ]

    let vNtt  := uNtt.out  "valid_out" .bit
    let vFold := uFold.out "valid_out" .bit
    let vBus  := uBus.out  "valid_out" .bit
    let vCyc  := uCyc.out  "valid_out" .bit

    let outValid ← wire "out_valid_w" (vNtt ||| vFold ||| vBus ||| vCyc)
    let outLo ← wire "out_lo_w" (HExpr.priorityMux [
      (vFold, uFold.out "out_lo"   (.bv 64)),
      (vBus,  uBus.out  "out_lo"   (.bv 64)),
      (vCyc,  uCyc.out  "cross_lo" (.bv 64))
    ] (uNtt.out "u_out" (.bv 64)))

    let outHi ← wire "out_hi_w" (HExpr.priorityMux [
      (vFold, uFold.out "out_hi"   (.bv 64)),
      (vBus,  uBus.out  "out_hi"   (.bv 64)),
      (vCyc,  uCyc.out  "cross_hi" (.bv 64))
    ] (uNtt.out "v_out" (.bv 64)))

    output "valid_out" outValid
    output "out_lo" outLo
    output "out_hi" outHi

/-- **Unit 7b: `LeanVMAxiHbmShell`** — HBM/AXI4-style streaming shell with `256 × 128-bit`
    planar `syncBRAM` (`RAMB18E1`/`RAMB36E1`) scratchpad, guarded command FSM (`IDLE -> RUN -> DONE`),
    and formal safety invariants verified with Z3 BMC & Unbounded $k$-Induction! -/
def leanVMAxiHbmShellMod : HModule :=
  buildModule "LeanVMAxiHbmShell" do
    let cmdValid  ← inputBit "cmd_valid"
    let cmdMode   ← inputBV "cmd_mode" 2
    let cmdLen    ← inputBV "cmd_len" 8
    let wrEn      ← inputBit "hbm_wr_en"
    let wrAddr    ← inputBV "hbm_wr_addr" 8
    let wrLo      ← inputBV "hbm_wr_lo" 64
    let wrHi      ← inputBV "hbm_wr_hi" 64
    let rdAddr    ← inputBV "hbm_rd_addr" 8

    -- FSM state: 0 = IDLE, 1 = RUN, 2 = DONE (never 3!)
    let state     ← reg (ty := .bv 2) "fsm_state" 0#2
    let modeR     ← reg (ty := .bv 2) "mode_r"    0#2
    let remR      ← reg (ty := .bv 8) "rem_r"     0#8
    let idxR      ← reg (ty := .bv 8) "idx_r"     0#8
    let totalDone ← reg (ty := .bv 16) "done_cnt_r" 0#16

    let isIdle ← wire "is_idle" (state.val === .litBV 0#2)
    let isRun  ← wire "is_run"  (state.val === .litBV 1#2)
    let isDone ← wire "is_done" (state.val === .litBV 2#2)
    let cmdReady ← wire "cmd_ready_w" isIdle

    -- Planar `(lo, hi)` `256 × 64-bit` syncBRAM banks (infers `2 × RAMB18E1` on Xilinx XC7/U280!)
    let rAddrMux ← wire "bram_raddr" (.mux isRun idxR.val rdAddr)
    let bramLo ← memBRAM "scratch_lo" 8 64 rAddrMux (wrEn &&& isIdle) wrAddr wrLo (.litBit true)
    let bramHi ← memBRAM "scratch_hi" 8 64 rAddrMux (wrEn &&& isIdle) wrAddr wrHi (.litBit true)

    whenRule "rule_accept_cmd" (isIdle &&& cmdValid &&& HExpr.bvRedOr cmdLen) do
      state <== .litBV 1#2
      modeR <== cmdMode
      remR  <== cmdLen
      idxR  <== .litBV 0#8

    whenRule "rule_run_step" (isRun &&& (remR.val =/= .litBV 1#8)) do
      remR  <== (remR.val - .litBV 1#8)
      idxR  <== (idxR.val + .litBV 1#8)

    whenRule "rule_run_finish" (isRun &&& (remR.val === .litBV 1#8)) do
      state     <== .litBV 2#2
      remR      <== .litBV 0#8
      totalDone <== (totalDone.val + .litBV 1#16)

    whenRule "rule_done_to_idle" isDone do
      state <== .litBV 0#2

    -- Formal hardware safety invariants (checked unconditionally by Z3 BMC + Unbounded k-Induction!)
    assertProp "valid_fsm_state" (state.val =/= .litBV 3#2) "FSM must never enter illegal state 3"
    assertProp "run_has_nonzero_rem" (~~~isRun ||| HExpr.bvRedOr remR.val) "RUN state must always have rem > 0"
    assertProp "idle_not_done" (~~~(isIdle &&& isDone)) "IDLE and DONE are mutually exclusive"

    output "cmd_ready" cmdReady
    output "busy"      isRun
    output "done"      isDone
    output "rd_lo"     bramLo
    output "rd_hi"     bramHi
    output "done_cnt"  totalDone.val

/-- **Unit 7c (Formally Verified Control Path): `LeanVMStreamCtrl`** — Guarded atomic streaming
    FSM controller (`IDLE -> STREAM -> DRAIN -> IDLE`) driving the planar `syncBRAM` banks and
    `LeanVMProverTile` write-back. Separated from datapath/BRAM so Z3 proves all safety invariants
    unconditionally via BMC + Unbounded $k$-Induction for ANY tile latency! -/
def leanVMStreamCtrlMod : HModule :=
  buildModule "LeanVMStreamCtrl" do
    let cmdValid  ← inputBit "cmd_valid"
    let cmdMode   ← inputBV "cmd_mode" 2
    let cmdLen    ← inputBV "cmd_len" 8
    let tileValid ← inputBit "tile_valid"

    -- FSM state: 0 = IDLE, 1 = STREAM, 2 = DRAIN (never 3!)
    let state      ← reg (ty := .bv 2)  "fsm_state"   0#2
    let modeR      ← reg (ty := .bv 2)  "mode_r"      0#2
    let lenR       ← reg (ty := .bv 8)  "len_r"       0#8
    let rdIdx      ← reg (ty := .bv 8)  "rd_idx"      0#8
    let rdValidD1  ← reg (ty := .bit)   "rd_valid_d1" false
    let wrIdx      ← reg (ty := .bv 8)  "wr_idx"      0#8
    let doneR      ← reg (ty := .bit)   "done_r"      false
    let batchesCnt ← reg (ty := .bv 16) "batches_cnt" 0#16

    let isIdle   ← wire "is_idle_w"   (state.val === .litBV 0#2)
    let isStream ← wire "is_stream_w" (state.val === .litBV 1#2)
    let isDrain  ← wire "is_drain_w"  (state.val === .litBV 2#2)
    let outWe    ← wire "out_we_w"  (tileValid &&& ~~~isIdle)
    let rdNext   ← wire "rd_next"   (rdIdx.val + .litBV 1#8)
    let wrNext   ← wire "wr_next"   (wrIdx.val + .litBV 1#8)
    let lastRead ← wire "last_read" (rdNext === lenR.val)
    let lastWb   ← wire "last_wb"   (outWe &&& (wrNext === lenR.val))

    whenRule "rule_start_batch" (isIdle &&& cmdValid &&& HExpr.bvRedOr cmdLen) do
      state     <== .litBV 1#2
      modeR     <== cmdMode
      lenR      <== cmdLen
      rdIdx     <== .litBV 0#8
      rdValidD1 <== .litBit false
      wrIdx     <== .litBV 0#8
      doneR     <== .litBit false

    whenRule "rule_clear_done" (isIdle &&& ~~~cmdValid &&& doneR.val) do
      doneR <== .litBit false

    whenRule "rule_stream_cont" (isStream &&& ~~~lastRead) do
      rdIdx     <== rdNext
      rdValidD1 <== .litBit true

    whenRule "rule_stream_end" (isStream &&& lastRead) do
      state     <== .litBV 2#2
      rdValidD1 <== .litBit true

    whenRule "rule_drain_deassert_rd" isDrain do
      rdValidD1 <== .litBit false

    whenRule "rule_wb_inc" (outWe &&& ~~~lastWb) do
      wrIdx <== wrNext

    whenRule "rule_wb_finish" lastWb do
      state      <== .litBV 0#2
      wrIdx      <== .litBV 0#8
      doneR      <== .litBit true
      batchesCnt <== (batchesCnt.val + .litBV 1#16)

    -- Formal safety invariants proved unconditionally by Z3 BMC + Unbounded k-Induction!
    assertProp "ctrl_valid_fsm_state" (state.val =/= .litBV 3#2) "FSM must never enter illegal state 3"
    assertProp "ctrl_stream_nonzero_len" (~~~isStream ||| HExpr.bvRedOr lenR.val) "STREAM requires len > 0"
    assertProp "ctrl_states_mutex" (~~~(isIdle &&& isStream) &&& ~~~(isIdle &&& isDrain) &&& ~~~(isStream &&& isDrain))
      "IDLE, STREAM, DRAIN are mutually exclusive"

    -- Reachability covers (Z3 proves `sat` -> safety proofs are non-vacuous!)
    coverProp "cover_ctrl_stream" isStream "FSM reaches STREAM state"
    coverProp "cover_ctrl_drain"  isDrain  "FSM reaches DRAIN state"
    coverProp "cover_ctrl_done"   doneR.val "FSM completes an entire autonomous batch"

    output "is_idle"      isIdle
    output "is_stream"    isStream
    output "mode_out"     modeR.val
    output "rd_idx_out"   rdIdx.val
    output "rd_valid_out" rdValidD1.val
    output "out_we"       outWe
    output "wr_idx_out"   wrIdx.val
    output "done"         doneR.val
    output "batches_done" batchesCnt.val

/-- **Unit 7d (M16 Streaming Accelerator Top): `LeanVMHbmProverTop`** — Complete autonomous batch
    streaming accelerator connecting 4 planar `(lo, hi)` `syncBRAM` input banks -> `LeanVMProverTile`
    (all 4 M16 modes: `AdditiveNTT`, `FoldedStackL0`, `BusFold4To1`, `Cyclic5Quad3`) -> planar `(lo, hi)`
    `syncBRAM` output bank via the Z3-verified `LeanVMStreamCtrl` controller! -/
def leanVMHbmProverTopMod : HModule :=
  buildModule "LeanVMHbmProverTop" do
    -- Host command & challenge/weight ports
    let cmdValid ← inputBit "cmd_valid"
    let cmdMode  ← inputBV "cmd_mode" 2
    let cmdLen   ← inputBV "cmd_len" 8
    let c0Lo ← inputBV "c0_lo" 64; let c0Hi ← inputBV "c0_hi" 64
    let c1Lo ← inputBV "c1_lo" 64; let c1Hi ← inputBV "c1_hi" 64
    let c2Lo ← inputBV "c2_lo" 64; let c2Hi ← inputBV "c2_hi" 64

    -- Host HBM/BRAM DMA load (input banks 0..3) & result readback (output bank)
    let wrEn   ← inputBit "in_wr_en"
    let wrBank ← inputBV "in_wr_bank" 2
    let wrAddr ← inputBV "in_wr_addr" 8
    let wrLo   ← inputBV "in_wr_lo" 64
    let wrHi   ← inputBV "in_wr_hi" 64
    let rdAddr ← inputBV "out_rd_addr" 8

    -- Registered write-back pipeline stage separating `u_tile` output from `u_ctrl` & output `syncBRAM`
    let wbEnR ← reg (ty := .bit)   "wb_en_r" false
    let wbLoR ← reg (ty := .bv 64) "wb_lo_r" 0#64
    let wbHiR ← reg (ty := .bv 64) "wb_hi_r" 0#64

    -- Formally verified streaming controller
    let uCtrl ← submod "u_ctrl" leanVMStreamCtrlMod [
      { portName := "cmd_valid",  ty := .bit,  expr := cmdValid },
      { portName := "cmd_mode",   ty := .bv 2, expr := cmdMode },
      { portName := "cmd_len",    ty := .bv 8, expr := cmdLen },
      { portName := "tile_valid", ty := .bit,  expr := wbEnR.val }
    ]

    let isIdle   := uCtrl.out "is_idle" .bit
    let isStream := uCtrl.out "is_stream" .bit
    let modeCur  := uCtrl.out "mode_out" (.bv 2)
    let rdIdx    := uCtrl.out "rd_idx_out" (.bv 8)
    let rdValid  := uCtrl.out "rd_valid_out" .bit
    let outWe    := uCtrl.out "out_we" .bit
    let wrIdx    := uCtrl.out "wr_idx_out" (.bv 8)

    -- 4 planar `(lo, hi)` `256 × 64-bit` syncBRAM input banks (infers Xilinx `RAMB36E1` hard blocks!)
    let wEn0 ← wire "in_we0" (wrEn &&& isIdle &&& (wrBank === .litBV 0#2))
    let wEn1 ← wire "in_we1" (wrEn &&& isIdle &&& (wrBank === .litBV 1#2))
    let wEn2 ← wire "in_we2" (wrEn &&& isIdle &&& (wrBank === .litBV 2#2))
    let wEn3 ← wire "in_we3" (wrEn &&& isIdle &&& (wrBank === .litBV 3#2))

    let x0Lo ← memBRAM "in0_lo" 8 64 rdIdx wEn0 wrAddr wrLo isStream
    let x0Hi ← memBRAM "in0_hi" 8 64 rdIdx wEn0 wrAddr wrHi isStream
    let x1Lo ← memBRAM "in1_lo" 8 64 rdIdx wEn1 wrAddr wrLo isStream
    let x1Hi ← memBRAM "in1_hi" 8 64 rdIdx wEn1 wrAddr wrHi isStream
    let x2Lo ← memBRAM "in2_lo" 8 64 rdIdx wEn2 wrAddr wrLo isStream
    let x2Hi ← memBRAM "in2_hi" 8 64 rdIdx wEn2 wrAddr wrHi isStream
    let x3Lo ← memBRAM "in3_lo" 8 64 rdIdx wEn3 wrAddr wrLo isStream
    let x3Hi ← memBRAM "in3_hi" 8 64 rdIdx wEn3 wrAddr wrHi isStream

    -- Instantiate M16-synced `LeanVMProverTile` fed by the planar input syncBRAMs
    let uTile ← submod "u_tile" leanVMProverTileMod [
      { portName := "valid_in", ty := .bit,   expr := rdValid },
      { portName := "mode",     ty := .bv 2,  expr := modeCur },
      { portName := "x0_lo",    ty := .bv 64, expr := x0Lo },
      { portName := "x0_hi",    ty := .bv 64, expr := x0Hi },
      { portName := "x1_lo",    ty := .bv 64, expr := x1Lo },
      { portName := "x1_hi",    ty := .bv 64, expr := x1Hi },
      { portName := "x2_lo",    ty := .bv 64, expr := x2Lo },
      { portName := "x2_hi",    ty := .bv 64, expr := x2Hi },
      { portName := "x3_lo",    ty := .bv 64, expr := x3Lo },
      { portName := "x3_hi",    ty := .bv 64, expr := x3Hi },
      { portName := "c0_lo",    ty := .bv 64, expr := c0Lo },
      { portName := "c0_hi",    ty := .bv 64, expr := c0Hi },
      { portName := "c1_lo",    ty := .bv 64, expr := c1Lo },
      { portName := "c1_hi",    ty := .bv 64, expr := c1Hi },
      { portName := "c2_lo",    ty := .bv 64, expr := c2Lo },
      { portName := "c2_hi",    ty := .bv 64, expr := c2Hi }
    ]

    alwaysRule "pipe_wb" do
      wbEnR <== uTile.out "valid_out" .bit
      wbLoR <== uTile.out "out_lo" (.bv 64)
      wbHiR <== uTile.out "out_hi" (.bv 64)

    -- Output planar `(lo, hi)` `256 × 64-bit` syncBRAM bank (host reads via `out_rd_addr`)
    let outLo ← memBRAM "out_lo" 8 64 rdAddr outWe wrIdx wbLoR.val (.litBit true)
    let outHi ← memBRAM "out_hi" 8 64 rdAddr outWe wrIdx wbHiR.val (.litBit true)

    output "cmd_ready"    isIdle
    output "busy"         (~~~isIdle)
    output "done"         (uCtrl.out "done" .bit)
    output "batches_done" (uCtrl.out "batches_done" (.bv 16))
    output "out_rd_lo"    outLo
    output "out_rd_hi"    outHi
    output "wb_valid"     outWe
    output "wb_lo"        wbLoR.val
    output "wb_hi"        wbHiR.val

def leanVMStreamCtrlDesign : HDesign :=
  { top := "LeanVMStreamCtrl", modules := [leanVMStreamCtrlMod] }

def leanVMProverTileDesign : HDesign :=
  { top := "LeanVMProverTile"
    modules := [mulKPipeMod, mulEPipeMod, additiveNTTButterflyMod,
                foldedStackL0Mod, busFold4To1Mod, cyclic5Quad3Mod, leanVMProverTileMod] }

def leanVMAxiHbmShellDesign : HDesign :=
  { top := "LeanVMAxiHbmShell", modules := [leanVMAxiHbmShellMod] }

def leanVMHbmProverTopDesign : HDesign :=
  { top := "LeanVMHbmProverTop"
    modules := [mulKPipeMod, mulEPipeMod, additiveNTTButterflyMod,
                foldedStackL0Mod, busFold4To1Mod, cyclic5Quad3Mod,
                leanVMProverTileMod, leanVMStreamCtrlMod, leanVMHbmProverTopMod] }

end LeanVMHDL.ProverTile
