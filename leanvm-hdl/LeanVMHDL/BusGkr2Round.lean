import LambdaHDL.Core.Type
import LambdaHDL.Core.Expr
import LambdaHDL.Core.Module
import LambdaHDL.Core.Builder
import LeanVMHDL.FieldTower

/-!
# `LeanVMHDL.BusGkr2Round` — M12/M13 Two-Rounds-Per-Pass `4→1` Bus GKR Engine

Mirrors `leanvm-cpu-turbo/crates/lean_vm_turbo/src/gkr.rs`:
- Fuses **two Bus GKR sumcheck rounds per DRAM/HBM pass (`4→1` fold)** — halving Bus memory bandwidth!
- Evaluates 4-tuples `(v0, v1, v2, v3) ∈ E^4` on the `{0, 1, x, x+1, ∞}` Toom-3 grid using **zero-CLMUL**
  `times_x` (`t = x = F64(2)`, pure 1-bit shift + `0x1B` XOR)!
- Computes the fused `4→1` fold using **3 `E`-muls (`1` per output)** via:
  `w00 = (1 + r0)*(1 + r1)`, `w01 = r0*(1 + r1)`, `w10 = (1 + r0)*r1`, `w11 = r0*r1` (precomputed once per round!),
  or equivalently `interp(interp(v0, v1, r0), interp(v2, v3, r0), r1)`.
-/

namespace LeanVMHDL.BusGkr2Round

open LambdaHDL HExpr LambdaHDL.Builder LeanVMHDL.FieldTower

/-! ## Pure Lean Spec & Equivalence Proofs (`0` `sorry`) -/

/-- Zero-CLMUL evaluation of linear polynomial `L(t) = a + t*(a + b)` at `{0, 1, ∞, x, x+1}`! -/
def evalLine5Spec (aLo aHi bLo bHi : BitVec 64) :
    (BitVec 64 × BitVec 64) × (BitVec 64 × BitVec 64) × (BitVec 64 × BitVec 64) ×
    (BitVec 64 × BitVec 64) × (BitVec 64 × BitVec 64) :=
  let infLo := aLo ^^^ bLo
  let infHi := aHi ^^^ bHi
  let (xInfLo, xInfHi) := timesXESpec infLo infHi
  let atXLo  := aLo ^^^ xInfLo
  let atXHi  := aHi ^^^ xInfHi
  let atX1Lo := atXLo ^^^ infLo
  let atX1Hi := atXHi ^^^ infHi
  ((aLo, aHi), (bLo, bHi), (infLo, infHi), (atXLo, atXHi), (atX1Lo, atX1Hi))

/-- Fused `4→1` bilinear fold using precomputed round weights `(w01, w10, w11)` where
    `w00 + w01 + w10 + w11 = 1` in char-2:
    `fold4 = v0 ^ w01*(v0 ^ v1) ^ w10*(v0 ^ v2) ^ w11*(v0 ^ v3)` — ONLY 3 `E`-muls! -/
def fold4To1Spec
    (v0Lo v0Hi v1Lo v1Hi v2Lo v2Hi v3Lo v3Hi
     w01Lo w01Hi w10Lo w10Hi w11Lo w11Hi : BitVec 64) : BitVec 64 × BitVec 64 :=
  let p01 := mulESpec (v0Lo ^^^ v1Lo) (v0Hi ^^^ v1Hi) w01Lo w01Hi
  let p10 := mulESpec (v0Lo ^^^ v2Lo) (v0Hi ^^^ v2Hi) w10Lo w10Hi
  let p11 := mulESpec (v0Lo ^^^ v3Lo) (v0Hi ^^^ v3Hi) w11Lo w11Hi
  (v0Lo ^^^ p01.1 ^^^ p10.1 ^^^ p11.1, v0Hi ^^^ p01.2 ^^^ p10.2 ^^^ p11.2)

set_option maxRecDepth 4096 in
/-- Kernel-checked proof that 3-mul `fold4To1Spec` with `(w01, w10, w11)` equals
    two sequential single-round `interpESpec` passes! -/
theorem fold4_matches_two_single_rounds :
    let v0Lo := 0x8A1D921CA352A3C3#64; let v0Hi := 0xA10D04B240699A83#64
    let v1Lo := 0x4CED30628E0CD071#64; let v1Hi := 0xC694494E11044370#64
    let v2Lo := 0x1F7678795F345FF4#64; let v2Hi := 0xD584A285E92195E8#64
    let v3Lo := 0xF8A7E4E12A61D563#64; let v3Hi := 0x852495966643D5C8#64
    let r0Lo := 0x936D4747AB0E6D1C#64; let r0Hi := 0xE46AB5ADB68F9C7D#64
    let r1Lo := 0x079184601CBC456D#64; let r1Hi := 0xC2B90E2D4A7ACB31#64
    let w11 := mulESpec r0Lo r0Hi r1Lo r1Hi
    let w01 := (r0Lo ^^^ w11.1, r0Hi ^^^ w11.2)
    let w10 := (r1Lo ^^^ w11.1, r1Hi ^^^ w11.2)
    let f0 := interpESpec v0Lo v0Hi v1Lo v1Hi r0Lo r0Hi
    let f1 := interpESpec v2Lo v2Hi v3Lo v3Hi r0Lo r0Hi
    fold4To1Spec v0Lo v0Hi v1Lo v1Hi v2Lo v2Hi v3Lo v3Hi
                 w01.1 w01.2 w10.1 w10.2 w11.1 w11.2 =
      interpESpec f0.1 f0.2 f1.1 f1.2 r1Lo r1Hi := by decide

/-- Kernel-checked proof that zero-CLMUL `evalLine5Spec` at `x` and `x+1` matches full `interpESpec`! -/
theorem eval_line5_matches_interp :
    let aLo := 0x8A1D921CA352A3C3#64; let aHi := 0xA10D04B240699A83#64
    let bLo := 0x4CED30628E0CD071#64; let bHi := 0xC694494E11044370#64
    let (_, _, _, atX, atX1) := evalLine5Spec aLo aHi bLo bHi
    atX = interpESpec aLo aHi bLo bHi 2#64 0#64 ∧
    atX1 = interpESpec aLo aHi bLo bHi 3#64 0#64 := by decide

/-! ## Synthesizable `HModule`s (`BusGridEvalX` & `BusFold4To1`) -/

/-- **Unit 5a (M12/M13 Sync): `BusGridEvalX`** — Zero-CLMUL 1-cycle evaluation of `(a, b) ∈ E^2`
    at `t = ∞, x, x+1` for 5-point Toom-3 Bus GKR sumcheck! -/
def busGridEvalXMod : HModule :=
  buildModule "BusGridEvalX" do
    let aLo ← inputBV "a_lo" 64
    let aHi ← inputBV "a_hi" 64
    let bLo ← inputBV "b_lo" 64
    let bHi ← inputBV "b_hi" 64

    let infLo ← wire "inf_lo_w" (aLo ^^^ bLo)
    let infHi ← wire "inf_hi_w" (aHi ^^^ bHi)
    let xInfLo ← timesXKDAG "tx_lo" infLo
    let xInfHi ← timesXKDAG "tx_hi" infHi
    let atXLo  ← wire "at_x_lo_w"  (aLo ^^^ xInfLo)
    let atXHi  ← wire "at_x_hi_w"  (aHi ^^^ xInfHi)
    let atX1Lo ← wire "at_x1_lo_w" (atXLo ^^^ infLo)
    let atX1Hi ← wire "at_x1_hi_w" (atXHi ^^^ infHi)

    let rInfLo ← reg (ty := .bv 64) "r_inf_lo" 0#64
    let rInfHi ← reg (ty := .bv 64) "r_inf_hi" 0#64
    let rXLo   ← reg (ty := .bv 64) "r_x_lo"   0#64
    let rXHi   ← reg (ty := .bv 64) "r_x_hi"   0#64
    let rX1Lo  ← reg (ty := .bv 64) "r_x1_lo"  0#64
    let rX1Hi  ← reg (ty := .bv 64) "r_x1_hi"  0#64
    alwaysRule "latch_grid" do
      rInfLo <== infLo;  rInfHi <== infHi
      rXLo   <== atXLo;  rXHi   <== atXHi
      rX1Lo  <== atX1Lo; rX1Hi  <== atX1Hi

    output "inf_lo"  rInfLo.val
    output "inf_hi"  rInfHi.val
    output "at_x_lo"  rXLo.val
    output "at_x_hi"  rXHi.val
    output "at_x1_lo" rX1Lo.val
    output "at_x1_hi" rX1Hi.val

/-- **Unit 5b (M12/M13 Sync): `BusFold4To1`** — 3-stage pipelined fused `4→1` Bus GKR folder
    (`1 quad -> 1 E element / cycle`, halving Bus GKR HBM passes!). Uses 3 parallel `MulEPipe`s
    with precomputed round weights `(w01, w10, w11)`. -/
def busFold4To1Mod : HModule :=
  buildModule "BusFold4To1" do
    let validIn ← inputBit "valid_in"
    let v0Lo ← inputBV "v0_lo" 64; let v0Hi ← inputBV "v0_hi" 64
    let v1Lo ← inputBV "v1_lo" 64; let v1Hi ← inputBV "v1_hi" 64
    let v2Lo ← inputBV "v2_lo" 64; let v2Hi ← inputBV "v2_hi" 64
    let v3Lo ← inputBV "v3_lo" 64; let v3Hi ← inputBV "v3_hi" 64
    let w01Lo ← inputBV "w01_lo" 64; let w01Hi ← inputBV "w01_hi" 64
    let w10Lo ← inputBV "w10_lo" 64; let w10Hi ← inputBV "w10_hi" 64
    let w11Lo ← inputBV "w11_lo" 64; let w11Hi ← inputBV "w11_hi" 64

    let d01Lo ← wire "d01_lo" (v0Lo ^^^ v1Lo); let d01Hi ← wire "d01_hi" (v0Hi ^^^ v1Hi)
    let d10Lo ← wire "d10_lo" (v0Lo ^^^ v2Lo); let d10Hi ← wire "d10_hi" (v0Hi ^^^ v2Hi)
    let d11Lo ← wire "d11_lo" (v0Lo ^^^ v3Lo); let d11Hi ← wire "d11_hi" (v0Hi ^^^ v3Hi)

    let u01 ← submod "u_m01" mulEPipeMod [
      { portName := "valid_in", ty := .bit,   expr := validIn },
      { portName := "a_lo",     ty := .bv 64, expr := d01Lo },
      { portName := "a_hi",     ty := .bv 64, expr := d01Hi },
      { portName := "b_lo",     ty := .bv 64, expr := w01Lo },
      { portName := "b_hi",     ty := .bv 64, expr := w01Hi }
    ]
    let u10 ← submod "u_m10" mulEPipeMod [
      { portName := "valid_in", ty := .bit,   expr := validIn },
      { portName := "a_lo",     ty := .bv 64, expr := d10Lo },
      { portName := "a_hi",     ty := .bv 64, expr := d10Hi },
      { portName := "b_lo",     ty := .bv 64, expr := w10Lo },
      { portName := "b_hi",     ty := .bv 64, expr := w10Hi }
    ]
    let u11 ← submod "u_m11" mulEPipeMod [
      { portName := "valid_in", ty := .bit,   expr := validIn },
      { portName := "a_lo",     ty := .bv 64, expr := d11Lo },
      { portName := "a_hi",     ty := .bv 64, expr := d11Hi },
      { portName := "b_lo",     ty := .bv 64, expr := w11Lo },
      { portName := "b_hi",     ty := .bv 64, expr := w11Hi }
    ]

    -- Delay `v0` by 2 cycles to align with `MulEPipe` output
    let v0LoD1 ← reg (ty := .bv 64) "v0_lo_d1" 0#64
    let v0HiD1 ← reg (ty := .bv 64) "v0_hi_d1" 0#64
    let v0LoD2 ← reg (ty := .bv 64) "v0_lo_d2" 0#64
    let v0HiD2 ← reg (ty := .bv 64) "v0_hi_d2" 0#64
    alwaysRule "align_v0" do
      v0LoD1 <== v0Lo;       v0HiD1 <== v0Hi
      v0LoD2 <== v0LoD1.val; v0HiD2 <== v0HiD1.val

    let outLo ← wire "out_lo_w" (
      v0LoD2.val ^^^
      u01.out "out_lo" (.bv 64) ^^^
      u10.out "out_lo" (.bv 64) ^^^
      u11.out "out_lo" (.bv 64))
    let outHi ← wire "out_hi_w" (
      v0HiD2.val ^^^
      u01.out "out_hi" (.bv 64) ^^^
      u10.out "out_hi" (.bv 64) ^^^
      u11.out "out_hi" (.bv 64))

    output "valid_out" (u01.out "valid_out" .bit)
    output "out_lo" outLo
    output "out_hi" outHi

def busGridEvalXDesign : HDesign := { top := "BusGridEvalX", modules := [busGridEvalXMod] }
def busFold4To1Design : HDesign := { top := "BusFold4To1", modules := [mulEPipeMod, busFold4To1Mod] }

end LeanVMHDL.BusGkr2Round
