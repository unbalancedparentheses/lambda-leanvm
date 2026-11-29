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

def leanVMProverTileDesign : HDesign :=
  { top := "LeanVMProverTile"
    modules := [mulKPipeMod, mulEPipeMod, additiveNTTButterflyMod,
                foldedStackL0Mod, busFold4To1Mod, cyclic5Quad3Mod, leanVMProverTileMod] }

def leanVMAxiHbmShellDesign : HDesign :=
  { top := "LeanVMAxiHbmShell", modules := [leanVMAxiHbmShellMod] }

end LeanVMHDL.ProverTile
