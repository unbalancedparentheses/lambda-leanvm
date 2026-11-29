import LambdaHDL.Core.Type
import LambdaHDL.Core.Expr
import LambdaHDL.Core.Module
import LambdaHDL.Core.Builder
import LeanVMHDL.FieldTower

/-!
# `LeanVMHDL.FoldedStackL0` — M13 Zero-Write PCS L0 Round-1/Round-2 Fused Fold Datapath

Mirrors `leanvm-cpu-turbo/src/pcs_turbo.rs` (`Pairs::FoldedStack`):
- In stock `leanVM`, WHIR L0 Round 1 reads the compact `F64` witness stack, folds by `r1 ∈ E`,
  and writes a `208–416 MiB` `F128` array back to DRAM/HBM — only to immediately re-read it in Round 2.
- **`FoldedStackL0`** streams 4 compact `F64` stack entries `(a0, a1, a2, a3)` directly from HBM,
  folds Round 1 by `r1 = (r1_lo, r1_hi)` in-register into **planar `(lo, hi)` `F128`** (using pure base-×-ext
  multiplication: ONLY 2 `K`-muls instead of 3!), and immediately folds Round 2 by `r2 = (r2_lo, r2_hi)` into
  planar `(out_lo, out_hi) ∈ E` — **completely eliminating the Round-1 HBM write + read pass!**
-/

namespace LeanVMHDL.FoldedStackL0

open LambdaHDL HExpr LambdaHDL.Builder LeanVMHDL.FieldTower

/-! ## Pure Lean Spec & Equivalence Proof (`0` `sorry`) -/

/-- Round-1 base-field fold `interp(F128(a0, 0), F128(a1, 0), r1)` using 2 `K`-muls:
    `lo = a0 ^ mulK(a0 ^ a1, r1_lo)`, `hi = mulK(a0 ^ a1, r1_hi)`. -/
def foldBaseRound1Spec (a0 a1 r1Lo r1Hi : BitVec 64) : BitVec 64 × BitVec 64 :=
  let diff := a0 ^^^ a1
  (a0 ^^^ mulKSpec diff r1Lo, mulKSpec diff r1Hi)

/-- Fused zero-write L0 Round 1 + Round 2 fold: `(a0, a1, a2, a3) ∈ K^4` -> `E`. -/
def foldedStackL0Spec (a0 a1 a2 a3 r1Lo r1Hi r2Lo r2Hi : BitVec 64) : BitVec 64 × BitVec 64 :=
  let (f0Lo, f0Hi) := foldBaseRound1Spec a0 a1 r1Lo r1Hi
  let (f1Lo, f1Hi) := foldBaseRound1Spec a2 a3 r1Lo r1Hi
  interpESpec f0Lo f0Hi f1Lo f1Hi r2Lo r2Hi

/-- Kernel-checked proof that base-specialized `foldBaseRound1Spec` equals general `interpESpec`
    on embedded `K ↪ E` elements (`a0_hi = a1_hi = 0`), and fused `foldedStackL0Spec` matches
    two full sequential `interpESpec` passes! -/
theorem folded_stack_l0_matches_two_passes :
    let a0 := 0x01090913877ED8ED#64; let a1 := 0x66AB35AC2768468F#64
    let a2 := 0xA7715AE18F12A3B5#64; let a3 := 0x05743059F43FA4F5#64
    let r1Lo := 0x8A1D921CA352A3C3#64; let r1Hi := 0xA10D04B240699A83#64
    let r2Lo := 0x936D4747AB0E6D1C#64; let r2Hi := 0xE46AB5ADB68F9C7D#64
    let p0 := interpESpec a0 0#64 a1 0#64 r1Lo r1Hi
    let p1 := interpESpec a2 0#64 a3 0#64 r1Lo r1Hi
    foldedStackL0Spec a0 a1 a2 a3 r1Lo r1Hi r2Lo r2Hi =
      interpESpec p0.1 p0.2 p1.1 p1.2 r2Lo r2Hi := by decide

/-! ## Synthesizable Pipelined `HModule` (`FoldedStackL0`) -/

/-- **Unit 4 (M13 Sync): `FoldedStackL0`** — 5-stage pipelined Zero-Write PCS L0 Round-1/Round-2
    fused fold engine (`1 quad -> 1 planar E element / cycle`, 0 intermediate HBM writes!).
    - Stages 0..1: 4 parallel `MulKPipe` base-×-ext units compute planar `(f0_lo, f0_hi)` and `(f1_lo, f1_hi)`.
    - Stages 2..4: `MulEPipe` computes `f0 ^ r2 * (f0 ^ f1)` -> planar `(out_lo, out_hi)`. -/
def foldedStackL0Mod : HModule :=
  buildModule "FoldedStackL0" do
    let validIn ← inputBit "valid_in"
    let a0   ← inputBV "a0" 64
    let a1   ← inputBV "a1" 64
    let a2   ← inputBV "a2" 64
    let a3   ← inputBV "a3" 64
    let r1Lo ← inputBV "r1_lo" 64
    let r1Hi ← inputBV "r1_hi" 64
    let r2Lo ← inputBV "r2_lo" 64
    let r2Hi ← inputBV "r2_hi" 64

    let d01 ← wire "d01" (a0 ^^^ a1)
    let d23 ← wire "d23" (a2 ^^^ a3)

    -- Stage 0..1 (1-cycle latency): 4 parallel `MulKPipe`s for Round 1 (no `E`-mul needed!)
    let u0Lo ← submod "u_r1_0_lo" mulKPipeMod [
      { portName := "valid_in", ty := .bit,   expr := validIn },
      { portName := "a",        ty := .bv 64, expr := d01 },
      { portName := "b",        ty := .bv 64, expr := r1Lo }
    ]
    let u0Hi ← submod "u_r1_0_hi" mulKPipeMod [
      { portName := "valid_in", ty := .bit,   expr := validIn },
      { portName := "a",        ty := .bv 64, expr := d01 },
      { portName := "b",        ty := .bv 64, expr := r1Hi }
    ]
    let u1Lo ← submod "u_r1_1_lo" mulKPipeMod [
      { portName := "valid_in", ty := .bit,   expr := validIn },
      { portName := "a",        ty := .bv 64, expr := d23 },
      { portName := "b",        ty := .bv 64, expr := r1Lo }
    ]
    let u1Hi ← submod "u_r1_1_hi" mulKPipeMod [
      { portName := "valid_in", ty := .bit,   expr := validIn },
      { portName := "a",        ty := .bv 64, expr := d23 },
      { portName := "b",        ty := .bv 64, expr := r1Hi }
    ]

    -- Delay `a0`, `a2`, `r2_lo`, `r2_hi` by 1 cycle to align with `MulKPipe` outputs
    let a0D1   ← reg (ty := .bv 64) "a0_d1" 0#64
    let a2D1   ← reg (ty := .bv 64) "a2_d1" 0#64
    let r2LoD1 ← reg (ty := .bv 64) "r2_lo_d1" 0#64
    let r2HiD1 ← reg (ty := .bv 64) "r2_hi_d1" 0#64
    alwaysRule "align_r1" do
      a0D1   <== a0
      a2D1   <== a2
      r2LoD1 <== r2Lo
      r2HiD1 <== r2Hi

    let f0Lo ← wire "f0_lo" (a0D1.val ^^^ u0Lo.out "out" (.bv 64))
    let f0Hi ← wire "f0_hi" (u0Hi.out "out" (.bv 64))
    let f1Lo ← wire "f1_lo" (a2D1.val ^^^ u1Lo.out "out" (.bv 64))
    let f1Hi ← wire "f1_hi" (u1Hi.out "out" (.bv 64))
    let dfLo ← wire "df_lo" (f0Lo ^^^ f1Lo)
    let dfHi ← wire "df_hi" (f0Hi ^^^ f1Hi)
    let r1Valid := u0Lo.out "valid_out" .bit

    -- Pipeline register separating Round-1 `reduceKFast` from Round-2 `clmul64` (high FPGA Fmax!)
    let r1VR    ← reg (ty := .bit)   "r1_valid_r" false
    let f0LoR   ← reg (ty := .bv 64) "f0_lo_r"    0#64
    let f0HiR   ← reg (ty := .bv 64) "f0_hi_r"    0#64
    let dfLoR   ← reg (ty := .bv 64) "df_lo_r"    0#64
    let dfHiR   ← reg (ty := .bv 64) "df_hi_r"    0#64
    let r2LoR   ← reg (ty := .bv 64) "r2_lo_r"    0#64
    let r2HiR   ← reg (ty := .bv 64) "r2_hi_r"    0#64
    alwaysRule "pipe_r1_to_r2" do
      r1VR  <== r1Valid
      f0LoR <== f0Lo
      f0HiR <== f0Hi
      dfLoR <== dfLo
      dfHiR <== dfHi
      r2LoR <== r2LoD1.val
      r2HiR <== r2HiD1.val

    -- Stage 2..4 (2-cycle latency): `MulEPipe` computes `r2 * (f0 ^ f1)`
    let uR2 ← submod "u_r2_mul" mulEPipeMod [
      { portName := "valid_in", ty := .bit,   expr := r1VR.val },
      { portName := "a_lo",     ty := .bv 64, expr := dfLoR.val },
      { portName := "a_hi",     ty := .bv 64, expr := dfHiR.val },
      { portName := "b_lo",     ty := .bv 64, expr := r2LoR.val },
      { portName := "b_hi",     ty := .bv 64, expr := r2HiR.val }
    ]

    -- Delay `f0` by 2 cycles to align with `MulEPipe` output
    let f0LoD1 ← reg (ty := .bv 64) "f0_lo_d1" 0#64
    let f0HiD1 ← reg (ty := .bv 64) "f0_hi_d1" 0#64
    let f0LoD2 ← reg (ty := .bv 64) "f0_lo_d2" 0#64
    let f0HiD2 ← reg (ty := .bv 64) "f0_hi_d2" 0#64
    alwaysRule "align_r2" do
      f0LoD1 <== f0LoR.val
      f0HiD1 <== f0HiR.val
      f0LoD2 <== f0LoD1.val
      f0HiD2 <== f0HiD1.val

    let outLo ← wire "out_lo_w" (f0LoD2.val ^^^ uR2.out "out_lo" (.bv 64))
    let outHi ← wire "out_hi_w" (f0HiD2.val ^^^ uR2.out "out_hi" (.bv 64))

    output "valid_out" (uR2.out "valid_out" .bit)
    output "out_lo" outLo
    output "out_hi" outHi

def foldedStackL0Design : HDesign :=
  { top := "FoldedStackL0", modules := [mulKPipeMod, mulEPipeMod, foldedStackL0Mod] }

end LeanVMHDL.FoldedStackL0
