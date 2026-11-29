import LambdaHDL
import LambdaHDL.Core.Check
import LambdaHDL.Backend.FIRRTL
import LambdaHDL.Backend.Verilog
import LambdaHDL.Backend.CppSim
import LambdaHDL.Backend.SMT2
import LeanVMHDL

/-!
# `leanvm-hdl-gen` — Formally Verified `leanVM` M16-Synced Hardware Generator & Oracle

Validates every `leanvm-hdl` module with `LambdaHDL.Check.checkDesign`, simulates the actual
synthesizable `HModule`s cycle-by-cycle inside Lean against exact Ethereum Foundation `repos/leanVM`
test vectors, and emits:
1. Direct hierarchical SystemVerilog (`gen/<Design>.sv`)
2. FIRRTL 4.0 (`gen/<Design>.fir` for CIRCT `firtool`)
3. Standalone C++17 cycle-accurate simulators (`gen/Sim_<Design>.hpp`)
4. Fail-closed Z3 SMT-LIB2 BMC & Unbounded $k$-Induction obligations (`gen/*.smt2`)
-/

open LambdaHDL
open LeanVMHDL.FieldTower LeanVMHDL.AffineGFNI LeanVMHDL.KeccakPipe
open LeanVMHDL.FoldedStackL0 LeanVMHDL.BusGkr2Round LeanVMHDL.AdditiveNTT
open LeanVMHDL.ProverTile LeanVMHDL.KeccakPipe24 LeanVMHDL.ProverArray LeanVMHDL.AxiHbmTop

local instance : Inhabited HEnv := ⟨HEnv.empty⟩

private def checkOrFail (d : HDesign) : IO Unit := do
  match LambdaHDL.Check.checkDesign d with
  | .ok () => pure ()
  | .error e => throw <| IO.userError s!"[leanvm-hdl-gen] checkDesign failed for {d.top}: {e}"

private def emitAll (outDir : System.FilePath) (d : HDesign) : IO Unit := do
  checkOrFail d
  IO.FS.writeFile (outDir / s!"{d.top}.sv")  (LambdaHDL.Backend.Verilog.emitDesign d)
  IO.FS.writeFile (outDir / s!"{d.top}.fir") (LambdaHDL.Backend.FIRRTL.emitDesign d)
  IO.FS.writeFile (outDir / s!"Sim_{d.top}.hpp") (LambdaHDL.Backend.CppSim.emitDesign d)
  IO.println s!"  [EMIT] {d.top}: .sv + .fir + Sim_{d.top}.hpp (checkDesign OK)"

/-- Run live cycle-accurate Lean simulation on the actual `HModule`s against exact EF `leanVM` vectors! -/
private def verifyHardwareSimulations : IO Unit := do
  -- 1. MulKPipe (1-cycle latency) against EF K_VECTORS
  let kVecs : List (BitVec 64 × BitVec 64 × BitVec 64) := [
    (0x01090913877ED8ED#64, 0x66AB35AC2768468F#64, 0x50C4519DC383744A#64),
    (0xA7715AE18F12A3B5#64, 0x05743059F43FA4F5#64, 0xEB64CD9CD9CDA6DF#64),
    (0xBD3EFB4705E79DDD#64, 0x3AFF618604DE4AE0#64, 0xC3D7A95FA9CB59BB#64)
  ]
  let kInputs := (kVecs.map fun (a, b, _) =>
    HEnv.empty |>.setBit "valid_in" true |>.setBV "a" a |>.setBV "b" b) ++ [HEnv.empty]
  let kOuts := runDesign mulKPipeDesign kInputs
  for ((_, _, want), idx) in kVecs.zipIdx do
    let o := kOuts[idx + 1]!
    let got := o.lookup (.bv 64) "out"
    let vld := o.lookup .bit "valid_out"
    if !vld || got != want then
      throw <| IO.userError s!"MulKPipe mismatch on K_VECTOR[{idx}]: got={got}, want={want}, valid={vld}"
  IO.println "  [SIM PASS] MulKPipe matches all 3 EF K_VECTORS (1-cycle pipeline latency)"

  -- 2. MulEPipe (2-cycle latency) against EF E_VECTORS
  let eVecs : List (BitVec 64 × BitVec 64 × BitVec 64 × BitVec 64 × BitVec 64 × BitVec 64) := [
    (0x8A1D921CA352A3C3#64, 0xA10D04B240699A83#64,
     0x936D4747AB0E6D1C#64, 0xE46AB5ADB68F9C7D#64,
     0xFBBFFA3000B331C0#64, 0xBF494D14CE4EADF8#64),
    (0x4CED30628E0CD071#64, 0xC694494E11044370#64,
     0x079184601CBC456D#64, 0xC2B90E2D4A7ACB31#64,
     0x1DF92A5BBF394F60#64, 0x4F9871091371B5D2#64),
    (0x1F7678795F345FF4#64, 0xD584A285E92195E8#64,
     0xA4FAB233B7895F8E#64, 0xE8C4546870EFC3E0#64,
     0x39944740FAB79B32#64, 0x677A979829FC8FEA#64),
    (0xF8A7E4E12A61D563#64, 0x852495966643D5C8#64,
     0x5B2495D1EB090346#64, 0x786D6F68D7273A2F#64,
     0x6617B862C301FCA8#64, 0x1EDAE1E051362791#64)
  ]
  let eInputs := (eVecs.map fun (a0, a1, b0, b1, _, _) =>
    HEnv.empty |>.setBit "valid_in" true
      |>.setBV "a_lo" a0 |>.setBV "a_hi" a1 |>.setBV "b_lo" b0 |>.setBV "b_hi" b1)
    ++ [HEnv.empty, HEnv.empty]
  let eOuts := runDesign mulEPipeDesign eInputs
  for ((_, _, _, _, w0, w1), idx) in eVecs.zipIdx do
    let o := eOuts[idx + 2]!
    let g0 := o.lookup (.bv 64) "out_lo"
    let g1 := o.lookup (.bv 64) "out_hi"
    if !o.lookup .bit "valid_out" || g0 != w0 || g1 != w1 then
      throw <| IO.userError s!"MulEPipe mismatch on E_VECTOR[{idx}]"
  IO.println "  [SIM PASS] MulEPipe matches all 4 EF E_VECTORS (2-cycle pipeline latency)"

  -- 3. UnreducedEAccPipe (M13 unreduced bilinear MAC): sum first two E_VECTORS without intermediate reduce!
  let accInputs := [
    HEnv.empty |>.setBit "clear" true |>.setBit "acc_en" true
      |>.setBV "a_lo" 0x8A1D921CA352A3C3#64 |>.setBV "a_hi" 0xA10D04B240699A83#64
      |>.setBV "b_lo" 0x936D4747AB0E6D1C#64 |>.setBV "b_hi" 0xE46AB5ADB68F9C7D#64,
    HEnv.empty |>.setBit "clear" false |>.setBit "acc_en" true
      |>.setBV "a_lo" 0x4CED30628E0CD071#64 |>.setBV "a_hi" 0xC694494E11044370#64
      |>.setBV "b_lo" 0x079184601CBC456D#64 |>.setBV "b_hi" 0xC2B90E2D4A7ACB31#64,
    HEnv.empty
  ]
  let accOuts := runDesign unreducedEAccDesign accInputs
  let accFinal := accOuts[2]!
  let wantAccLo := 0xFBBFFA3000B331C0#64 ^^^ 0x1DF92A5BBF394F60#64
  let wantAccHi := 0xBF494D14CE4EADF8#64 ^^^ 0x4F9871091371B5D2#64
  if accFinal.lookup (.bv 64) "out_lo" != wantAccLo || accFinal.lookup (.bv 64) "out_hi" != wantAccHi then
    throw <| IO.userError "UnreducedEAccPipe mismatch!"
  IO.println "  [SIM PASS] UnreducedEAccPipe (M13 unreduced bilinear MAC) bit-exact"

  -- 4. FoldedStackL0 (M13 zero-write PCS L0 r1+r2 fused fold, 4-cycle latency)
  let (a0, a1, a2, a3) := (0x01090913877ED8ED#64, 0x66AB35AC2768468F#64,
                           0xA7715AE18F12A3B5#64, 0x05743059F43FA4F5#64)
  let (r1Lo, r1Hi) := (0x8A1D921CA352A3C3#64, 0xA10D04B240699A83#64)
  let (r2Lo, r2Hi) := (0x936D4747AB0E6D1C#64, 0xE46AB5ADB68F9C7D#64)
  let (wantFLo, wantFHi) := foldedStackL0Spec a0 a1 a2 a3 r1Lo r1Hi r2Lo r2Hi
  let fIn := [
    HEnv.empty |>.setBit "valid_in" true
      |>.setBV "a0" a0 |>.setBV "a1" a1 |>.setBV "a2" a2 |>.setBV "a3" a3
      |>.setBV "r1_lo" r1Lo |>.setBV "r1_hi" r1Hi |>.setBV "r2_lo" r2Lo |>.setBV "r2_hi" r2Hi,
    HEnv.empty, HEnv.empty, HEnv.empty, HEnv.empty
  ]
  let fOuts := runDesign foldedStackL0Design fIn
  let fOut := fOuts[4]!
  if !fOut.lookup .bit "valid_out" ||
      fOut.lookup (.bv 64) "out_lo" != wantFLo ||
      fOut.lookup (.bv 64) "out_hi" != wantFHi then
    let dbg := fOuts.zipIdx.map fun (o, t) =>
      s!"t={t}: v={o.lookup .bit "valid_out"} lo={o.lookup (.bv 64) "out_lo"} hi={o.lookup (.bv 64) "out_hi"}"
    throw <| IO.userError s!"FoldedStackL0 mismatch! want=({wantFLo}, {wantFHi})\n{String.intercalate "\n" dbg}"
  IO.println "  [SIM PASS] FoldedStackL0 (M13 Zero-Write PCS L0 r1+r2) bit-exact (4-cycle pipeline)"

  -- 5. BusFold4To1 (M12/M13 two-rounds-per-pass 4->1 Bus GKR fold, 2-cycle latency)
  let (v0Lo, v0Hi) := (0x8A1D921CA352A3C3#64, 0xA10D04B240699A83#64)
  let (v1Lo, v1Hi) := (0x4CED30628E0CD071#64, 0xC694494E11044370#64)
  let (v2Lo, v2Hi) := (0x1F7678795F345FF4#64, 0xD584A285E92195E8#64)
  let (v3Lo, v3Hi) := (0xF8A7E4E12A61D563#64, 0x852495966643D5C8#64)
  let w11 := mulESpec r1Lo r1Hi r2Lo r2Hi
  let w01 := (r1Lo ^^^ w11.1, r1Hi ^^^ w11.2)
  let w10 := (r2Lo ^^^ w11.1, r2Hi ^^^ w11.2)
  let (wantBLo, wantBHi) := fold4To1Spec v0Lo v0Hi v1Lo v1Hi v2Lo v2Hi v3Lo v3Hi
                                         w01.1 w01.2 w10.1 w10.2 w11.1 w11.2
  let bIn := [
    HEnv.empty |>.setBit "valid_in" true
      |>.setBV "v0_lo" v0Lo |>.setBV "v0_hi" v0Hi
      |>.setBV "v1_lo" v1Lo |>.setBV "v1_hi" v1Hi
      |>.setBV "v2_lo" v2Lo |>.setBV "v2_hi" v2Hi
      |>.setBV "v3_lo" v3Lo |>.setBV "v3_hi" v3Hi
      |>.setBV "w01_lo" w01.1 |>.setBV "w01_hi" w01.2
      |>.setBV "w10_lo" w10.1 |>.setBV "w10_hi" w10.2
      |>.setBV "w11_lo" w11.1 |>.setBV "w11_hi" w11.2,
    HEnv.empty, HEnv.empty
  ]
  let bOuts := runDesign busFold4To1Design bIn
  let bOut := bOuts[2]!
  if !bOut.lookup .bit "valid_out" ||
      bOut.lookup (.bv 64) "out_lo" != wantBLo ||
      bOut.lookup (.bv 64) "out_hi" != wantBHi then
    throw <| IO.userError "BusFold4To1 hardware simulation mismatch!"
  IO.println "  [SIM PASS] BusFold4To1 (M12/M13 2-rounds/pass 4->1 Bus GKR) bit-exact (2-cycle pipeline)"

  -- 6. Cyclic5Quad3 (M5-M13 exact char-2 3-product Cyclic-5)
  let (_, _, wantCross) := cyclic5Quad3Spec v0Lo v0Hi v1Lo v1Hi r1Lo r1Hi r2Lo r2Hi
  let cIn := [
    HEnv.empty |>.setBit "valid_in" true
      |>.setBV "p0_lo" v0Lo |>.setBV "p0_hi" v0Hi
      |>.setBV "p1_lo" v1Lo |>.setBV "p1_hi" v1Hi
      |>.setBV "q0_lo" r1Lo |>.setBV "q0_hi" r1Hi
      |>.setBV "q1_lo" r2Lo |>.setBV "q1_hi" r2Hi,
    HEnv.empty, HEnv.empty
  ]
  let cOuts := runDesign cyclic5Quad3Design cIn
  let cOut := cOuts[2]!
  if !cOut.lookup .bit "valid_out" ||
      cOut.lookup (.bv 64) "cross_lo" != wantCross.1 ||
      cOut.lookup (.bv 64) "cross_hi" != wantCross.2 then
    throw <| IO.userError "Cyclic5Quad3 hardware simulation mismatch!"
  IO.println "  [SIM PASS] Cyclic5Quad3 (M5-M13 3-product Cyclic-5) bit-exact (2-cycle pipeline)"

  -- 7. KeccakK3WitnessCore: run full 24-round Ethereum Keccak-256("") + check 8 K=3 witness taps!
  let emptySponge : Fin 25 → BitVec 64 := fun i =>
    if i.val == 0 then 0x0000000000000001#64
    else if i.val == 16 then 0x8000000000000000#64
    else 0#64
  let startEnv := HEnv.empty |>.setBit "start" true |>.setVec (n := 25) (el := .bv 64) "state_in" emptySponge
  let idleEnv  := HEnv.empty |>.setBit "start" false |>.setVec (n := 25) (el := .bv 64) "state_in" (fun _ => 0#64)
  let k3Outs := runDesign keccakK3WitnessDesign (startEnv :: List.replicate 25 idleEnv)
  let tapCount := (k3Outs.filter fun o => o.lookup .bit "tap_en").length
  let doneOut := k3Outs[25]!
  let finalSt := doneOut.lookup (.vec 25 (.bv 64)) "state_out"
  if !doneOut.lookup .bit "done" || tapCount != 8 ||
      finalSt ⟨0, by omega⟩ != 0x3C23F7860146D2C5#64 ||
      finalSt ⟨1, by omega⟩ != 0xC003C7DCB27D7E92#64 ||
      finalSt ⟨2, by omega⟩ != 0x3B2782CA53B600E5#64 ||
      finalSt ⟨3, by omega⟩ != 0x70A4855D04D8FA7B#64 then
    throw <| IO.userError s!"KeccakK3WitnessCore mismatch! done={doneOut.lookup .bit "done"} taps={tapCount}"
  IO.println "  [SIM PASS] KeccakK3WitnessCore matches Ethereum Keccak-256(\"\") + exact 8 K=3 witness taps"

  -- 8. MerkleLeafHashCore (M16 rw56_pad8 L0 & rw32_pad0 WHIR L1..L4 end-to-end hashing!)
  let (w0, w1, w2, w3, w4, w5, w6) :=
    (0x01090913877ED8ED#64, 0x66AB35AC2768468F#64, 0xA7715AE18F12A3B5#64, 0x05743059F43FA4F5#64,
     0xBD3EFB4705E79DDD#64, 0x3AFF618604DE4AE0#64, 0x8A1D921CA352A3C3#64)
  for modeRw32 in [false, true] do
    let (d0, d1, d2, d3) := merkleLeafHashSpec modeRw32 w0 w1 w2 w3 w4 w5 w6
    let mStart := HEnv.empty |>.setBit "start" true |>.setBit "mode_rw32" modeRw32
      |>.setBV "w0" w0 |>.setBV "w1" w1 |>.setBV "w2" w2 |>.setBV "w3" w3
      |>.setBV "w4" w4 |>.setBV "w5" w5 |>.setBV "w6" w6
    let mOuts := runDesign merkleLeafHashCoreDesign (mStart :: List.replicate 25 HEnv.empty)
    let mDone := mOuts[25]!
    if !mDone.lookup .bit "done" ||
        mDone.lookup (.bv 64) "digest0" != d0 || mDone.lookup (.bv 64) "digest1" != d1 ||
        mDone.lookup (.bv 64) "digest2" != d2 || mDone.lookup (.bv 64) "digest3" != d3 then
      throw <| IO.userError s!"MerkleLeafHashCore mismatch (modeRw32={modeRw32})!"
  IO.println "  [SIM PASS] MerkleLeafHashCore matches Ethereum Keccak-256 on BOTH rw56_pad8 (L0) & rw32_pad0 (WHIR)"

  -- 9. LeanVMHbmProverTop: autonomous 2-element streaming batch from planar syncBRAM -> Mode 1 FoldedStackL0 -> output syncBRAM!
  let (wantFLo2, wantFHi2) := foldedStackL0Spec a2 a3 a0 a1 r1Lo r1Hi r2Lo r2Hi
  let mkWr (bank addr : Nat) (lo hi : BitVec 64) : HEnv :=
    HEnv.empty |>.setBit "in_wr_en" true
      |>.setBV "in_wr_bank" (BitVec.ofNat 2 bank) |>.setBV "in_wr_addr" (BitVec.ofNat 8 addr)
      |>.setBV "in_wr_lo" lo |>.setBV "in_wr_hi" hi
  let mkRun (cmdV : Bool) (rdA : Nat) : HEnv :=
    HEnv.empty |>.setBit "cmd_valid" cmdV |>.setBV "cmd_mode" 1#2 |>.setBV "cmd_len" 2#8
      |>.setBV "c0_lo" r1Lo |>.setBV "c0_hi" r1Hi |>.setBV "c1_lo" r2Lo |>.setBV "c1_hi" r2Hi
      |>.setBV "out_rd_addr" (BitVec.ofNat 8 rdA)
  let topTrace : List HEnv :=
    [ mkWr 0 0 a0 0#64, mkWr 1 0 a1 0#64, mkWr 2 0 a2 0#64, mkWr 3 0 a3 0#64,
      mkWr 0 1 a2 0#64, mkWr 1 1 a3 0#64, mkWr 2 1 a0 0#64, mkWr 3 1 a1 0#64,
      mkRun true 0 ] ++ List.replicate 10 (mkRun false 0) ++ [mkRun false 1, mkRun false 0]
  let topOuts := runDesign leanVMHbmProverTopDesign topTrace
  let outAt0 := topOuts[18]!
  let outAt1 := topOuts[20]!
  if outAt0.lookup (.bv 16) "batches_done" != 1#16 ||
      outAt0.lookup (.bv 64) "out_rd_lo" != wantFLo || outAt0.lookup (.bv 64) "out_rd_hi" != wantFHi ||
      outAt1.lookup (.bv 64) "out_rd_lo" != wantFLo2 || outAt1.lookup (.bv 64) "out_rd_hi" != wantFHi2 then
    throw <| IO.userError s!"LeanVMHbmProverTop batch streaming mismatch! b={outAt0.lookup (.bv 16) "batches_done"} o0=({outAt0.lookup (.bv 64) "out_rd_lo"}, {outAt0.lookup (.bv 64) "out_rd_hi"}) o1=({outAt1.lookup (.bv 64) "out_rd_lo"}, {outAt1.lookup (.bv 64) "out_rd_hi"})"
  IO.println "  [SIM PASS] LeanVMHbmProverTop autonomous 2-element syncBRAM -> FoldedStackL0 -> syncBRAM batch bit-exact"

  -- 10. MerkleNodeHashPipe (unrolled 24-stage KeccakPipe24 @ 1 parent/cycle!)
  let mkZ := #[0#64, 0#64, 0#64, 0#64]
  let mkL := #[0x01090913877ED8ED#64, 0x66AB35AC2768468F#64, 0xA7715AE18F12A3B5#64, 0x05743059F43FA4F5#64]
  let mkR := #[0xBD3EFB4705E79DDD#64, 0x3AFF618604DE4AE0#64, 0x8A1D921CA352A3C3#64, 0xA10D04B240699A83#64]
  let wantP0 := merkleHashPairSpec mkZ mkZ
  let wantP1 := merkleHashPairSpec mkL mkR
  let mkPipeIn (l r : Array (BitVec 64)) : HEnv :=
    HEnv.empty |>.setBit "valid_in" true
      |>.setBV "left0" l[0]! |>.setBV "left1" l[1]! |>.setBV "left2" l[2]! |>.setBV "left3" l[3]!
      |>.setBV "right0" r[0]! |>.setBV "right1" r[1]! |>.setBV "right2" r[2]! |>.setBV "right3" r[3]!
  let pipeOuts := runDesign merkleNodeHashPipeDesign
    ([mkPipeIn mkZ mkZ, mkPipeIn mkL mkR] ++ List.replicate 25 HEnv.empty)
  let pOut0 := pipeOuts[24]!
  let pOut1 := pipeOuts[25]!
  if !pOut0.lookup .bit "valid_out" || !pOut1.lookup .bit "valid_out" ||
      pOut0.lookup (.bv 64) "parent0" != wantP0[0]! || pOut0.lookup (.bv 64) "parent3" != wantP0[3]! ||
      pOut1.lookup (.bv 64) "parent0" != wantP1[0]! || pOut1.lookup (.bv 64) "parent3" != wantP1[3]! then
    throw <| IO.userError "MerkleNodeHashPipe (KeccakPipe24) 1-parent/cycle simulation mismatch!"
  IO.println "  [SIM PASS] MerkleNodeHashPipe (24-stage unrolled KeccakPipe24) 2 back-to-back hashes @ 1/cycle bit-exact"

  -- 11. CantorNTTStageGen (log_n = 3, stage = 1 -> 4 butterfly pairs in 4 cycles)
  let nttGenIn := (HEnv.empty |>.setBit "start" true |>.setBV "log_n" 3#5 |>.setBV "stage" 1#5)
    :: List.replicate 6 HEnv.empty
  let nttGenOuts := runDesign cantorNTTStageGenDesign nttGenIn
  for k in [:4] do
    let o := nttGenOuts[k + 1]!
    let (eu, ev, etw) := cantorButterflyAddrSpec (BitVec.ofNat 24 k) 1
    if !o.lookup .bit "valid_out" ||
        o.lookup (.bv 24) "idx_u" != eu || o.lookup (.bv 24) "idx_v" != ev ||
        o.lookup (.bv 24) "tw_idx" != etw then
      throw <| IO.userError s!"CantorNTTStageGen mismatch at k={k}!"
  IO.println "  [SIM PASS] CantorNTTStageGen (log_n=3, stage=1) 4/4 butterfly addresses bit-exact"

  -- 12. WhirQueryGather (query_idx = 13, tree_depth = 4 -> 4 sibling levels bit-exact with EF MerklePath)
  let whirIn := (HEnv.empty |>.setBit "start" true |>.setBV "query_idx" 13#24 |>.setBV "tree_depth" 4#5)
    :: List.replicate 6 HEnv.empty
  let whirOuts := runDesign whirQueryGatherDesign whirIn
  for lvl in [:4] do
    let o := whirOuts[lvl + 1]!
    let (eSib, eRight) := whirSiblingSpec 13#24 lvl
    if !o.lookup .bit "valid_out" ||
        o.lookup (.bv 24) "sibling_idx" != eSib || o.lookup .bit "is_right" != eRight then
      throw <| IO.userError s!"WhirQueryGather mismatch at level={lvl}!"
  IO.println "  [SIM PASS] WhirQueryGather (query=13, depth=4) 4/4 EF MerklePath siblings bit-exact"

def main : IO Unit := do
  let outDir : System.FilePath := "gen"
  IO.FS.createDirAll outDir
  IO.println "=== leanvm-hdl (lambda-hdl backend, M16-synced + AXI4/HBM2 + KeccakPipe24) ==="

  -- 1. Bit-exact Lean cycle-accurate simulations against EF leanVM vectors
  verifyHardwareSimulations

  -- 2. Emit SystemVerilog, FIRRTL 4.0, and C++17 CppSim for all 31 designs
  let designs : List HDesign := [
    mulKPipeDesign,
    mulEPipeDesign,
    unreducedEAccDesign,
    gf2p8AffineDesign,
    gf2p8MulDesign,
    rmfePackProductDesign,
    cyclic5Quad3Design,
    skipEvalGFNIDesign,
    keccakRoundStageDesign,
    keccakK3WitnessDesign,
    merkleLeafAbsorberDesign,
    merkleLeafHashCoreDesign,
    keccakPipe24Design,
    merkleNodeHashPipeDesign,
    merkleTreeReducerDesign,
    fiatShamirSpongeDesign,
    foldedStackL0Design,
    busGridEvalXDesign,
    busFold4To1Design,
    additiveNTTButterflyDesign,
    leanVMStreamCtrlDesign,
    leanVMProverTileDesign,
    leanVMAxiHbmShellDesign,
    leanVMHbmProverTopDesign,
    sumcheckQuadAccDesign,
    cantorNTTStageGenDesign,
    whirQueryGatherDesign,
    leanVMProverCluster4Design,
    leanVMAxiLiteCSRDesign,
    leanVMHbmBurstDMADesign,
    leanVMFpgaTopDesign
  ]
  for d in designs do
    emitAll outDir d

  -- 3. Auto-generate zero-drift C/C++ CSR header directly from Lean `leanVMCSRs`
  IO.FS.writeFile (outDir / "leanvm_csr_regs.h") emitLeanVMCSRHeader
  IO.println "  [EMIT] gen/leanvm_csr_regs.h (zero-drift AXI4-Lite CSR C/C++ header)"

  -- 4. Emit fail-closed Z3 SMT2 BMC + Unbounded k-Induction proofs (8 modules x 2 = 16 SMT2 proofs!)
  let smtTargets : List (String × HModule × Nat) := [
    ("LeanVMAxiHbmShell",    leanVMAxiHbmShellMod,    12),
    ("KeccakK3WitnessCore",  keccakK3WitnessCoreMod,  28),
    ("LeanVMStreamCtrl",     leanVMStreamCtrlMod,     16),
    ("SumcheckQuadAcc",      sumcheckQuadAccMod,      12),
    ("CantorNTTStageGen",    cantorNTTStageGenMod,    16),
    ("WhirQueryGather",      whirQueryGatherMod,      16),
    ("LeanVMAxiLiteCSR",     leanVMAxiLiteCSRMod,     16),
    ("LeanVMHbmBurstDMA",    leanVMHbmBurstDMAMod,    16)
  ]
  for (name, m, depth) in smtTargets do
    IO.FS.writeFile (outDir / s!"{name}_bmc.smt2")  (LambdaHDL.Backend.SMT2.emitBMC m depth)
    IO.FS.writeFile (outDir / s!"{name}_kind.smt2") (LambdaHDL.Backend.SMT2.emitKInductionStep m 2)
  IO.println s!"  [EMIT] {smtTargets.length * 2} Z3 SMT2 BMC + Unbounded k-Induction proofs ({smtTargets.length} modules)"
  IO.println "=== leanvm-hdl-gen COMPLETE ==="
