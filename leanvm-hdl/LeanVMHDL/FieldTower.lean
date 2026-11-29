import LambdaHDL.Core.Type
import LambdaHDL.Core.Expr
import LambdaHDL.Core.Module
import LambdaHDL.Core.Builder

/-!
# `LeanVMHDL.FieldTower` — `GF(2^64)` & `GF(2^128)` Tower Arithmetic + M13 Unreduced Bilinear MAC

Clean-sheet deeply-embedded `lambda-hdl` hardware modules for Ethereum Foundation's `leanVM`
binary tower fields (`repos/leanVM/crates/verifier/src/field.rs`):
- `K = GF(2)[x] / (x^64 + x^4 + x^3 + x + 1)` (`0x1B` reduction)
- `E = K[y] / (y^2 + x*y + 1)` (Karatsuba 3-mul in `K`, planar `(c0, c1)` representation)

Synced with `leanvm-cpu-turbo` M13:
- **`MulKPipe`**: 2-stage pipelined `K` multiplier (`1 mul/cycle`, recursive Karatsuba DAG).
- **`MulEPipe`**: 3-stage pipelined `E` multiplier (`1 mul/cycle`, planar `(c0, c1)`).
- **`UnreducedEAccPipe`**: M13 streaming unreduced bilinear accumulator (`-67%` field reductions:
  accumulates `(p0, p1, p01)` in unreduced 128-bit registers and executes `reduceKFast` once on `flush`).
-/

namespace LeanVMHDL.FieldTower

open LambdaHDL HExpr LambdaHDL.Builder

/-! ## Pure Lean BitVec Reference Specs (for Formal Proofs & Oracle Checks) -/

/-- Pure schoolbook carry-less product over `n` bits (produces `2n`-bit result). -/
def clmulSpec (n : Nat) (a b : BitVec n) : BitVec (2 * n) :=
  (List.range n).foldl (fun acc i =>
    if a.getLsbD i then acc ^^^ (BitVec.zeroExtend (2 * n) b <<< i) else acc) 0

/-- Exact two-fold carry-free reduction mod `x^64 + x^4 + x^3 + x + 1` (`0x1B`).
    Matches `repos/leanVM/crates/verifier/src/field.rs:reduce`. -/
def reduceKFastSpec (p : BitVec 128) : BitVec 64 :=
  let lo : BitVec 64 := BitVec.extractLsb' 0 64 p
  let hi : BitVec 64 := BitVec.extractLsb' 64 64 p
  let spill : BitVec 64 := (hi >>> 63) ^^^ (hi >>> 61) ^^^ (hi >>> 60)
  let v : BitVec 64 := hi ^^^ spill
  lo ^^^ v ^^^ (v <<< 1) ^^^ (v <<< 3) ^^^ (v <<< 4)

/-- Pure `K = GF(2^64)` multiplication spec. -/
def mulKSpec (a b : BitVec 64) : BitVec 64 :=
  reduceKFastSpec (clmulSpec 64 a b)

/-- Pure `K`-multiplication by `x = F64(2)` (zero-CLMUL shift-xor, used in M12/M13 Bus GKR!). -/
def timesXKSpec (a : BitVec 64) : BitVec 64 :=
  let top := a.getLsbD 63
  let sh := a <<< 1
  if top then sh ^^^ (0x1B#64) else sh

/-- Pure `E = K[y]/(y^2 + x*y + 1)` Karatsuba multiplication spec. -/
def mulESpec (a0 a1 b0 b1 : BitVec 64) : BitVec 64 × BitVec 64 :=
  let p0 := clmulSpec 64 a0 b0
  let p1 := clmulSpec 64 a1 b1
  let pm := clmulSpec 64 (a0 ^^^ a1) (b0 ^^^ b1)
  let mid := pm ^^^ p0 ^^^ p1
  let c0 := reduceKFastSpec (p0 ^^^ p1)
  let c1 := reduceKFastSpec (mid ^^^ (p1 <<< 1))
  (c0, c1)

/-- Pure `E` multiplication by `x = (F64(2), 0)` (zero-CLMUL, matches M12/M13 `times_x`). -/
def timesXESpec (a0 a1 : BitVec 64) : BitVec 64 × BitVec 64 :=
  (timesXKSpec a0, timesXKSpec a1)

/-- Pure linear interpolation in `E`: `interp(a, b, r) = a + r * (a + b)` in char-2. -/
def interpESpec (a0 a1 b0 b1 r0 r1 : BitVec 64) : BitVec 64 × BitVec 64 :=
  let (d0, d1) := mulESpec (a0 ^^^ b0) (a1 ^^^ b1) r0 r1
  (a0 ^^^ d0, a1 ^^^ d1)

/-! ## Deeply-Embedded `lambda-hdl` Wire-DAG Builders (`ModuleM`) -/

/-- 8×8 carry-less multiplier emitted as a shallow balanced XOR wire DAG (`16`-bit output). -/
def clmul8DAG (pfx : String) (a b : HExpr (.bv 8)) : ModuleM (HExpr (.bv 16)) := do
  let b16 ← wire s!"{pfx}_b16" (HExpr.bvZext b 16)
  let term (i : Nat) : HExpr (.bv 16) :=
    let sh := if i == 0 then b16 else HExpr.bvShl b16 (.litBV (BitVec.ofNat 4 i))
    .mux (HExpr.bvBit a i) sh (.litBV 0#16)
  let t01 ← wire s!"{pfx}_01" (term 0 ^^^ term 1)
  let t23 ← wire s!"{pfx}_23" (term 2 ^^^ term 3)
  let t45 ← wire s!"{pfx}_45" (term 4 ^^^ term 5)
  let t67 ← wire s!"{pfx}_67" (term 6 ^^^ term 7)
  let t03 ← wire s!"{pfx}_03" (t01 ^^^ t23)
  let t47 ← wire s!"{pfx}_47" (t45 ^^^ t67)
  wire s!"{pfx}_out" (t03 ^^^ t47)

/-- 16×16 Karatsuba carry-less multiplier (`32`-bit output, 3 × `clmul8DAG`). -/
def clmul16DAG (pfx : String) (a b : HExpr (.bv 16)) : ModuleM (HExpr (.bv 32)) := do
  let a0 ← wire s!"{pfx}_a0" (HExpr.bvSlice a 0 8)
  let a1 ← wire s!"{pfx}_a1" (HExpr.bvSlice a 8 8)
  let b0 ← wire s!"{pfx}_b0" (HExpr.bvSlice b 0 8)
  let b1 ← wire s!"{pfx}_b1" (HExpr.bvSlice b 8 8)
  let as ← wire s!"{pfx}_as" (a0 ^^^ a1)
  let bs ← wire s!"{pfx}_bs" (b0 ^^^ b1)
  let p0 ← clmul8DAG s!"{pfx}_p0" a0 b0
  let p1 ← clmul8DAG s!"{pfx}_p1" a1 b1
  let pm ← clmul8DAG s!"{pfx}_pm" as bs
  let mid ← wire s!"{pfx}_mid" (pm ^^^ p0 ^^^ p1)
  let p0e ← wire s!"{pfx}_p0e" (HExpr.bvZext p0 32)
  let p1s ← wire s!"{pfx}_p1s" (HExpr.bvShl (HExpr.bvZext p1 32) (.litBV 16#6))
  let ms  ← wire s!"{pfx}_ms"  (HExpr.bvShl (HExpr.bvZext mid 32) (.litBV 8#6))
  wire s!"{pfx}_out" (p0e ^^^ ms ^^^ p1s)

/-- 32×32 Karatsuba carry-less multiplier (`64`-bit output, 3 × `clmul16DAG`). -/
def clmul32DAG (pfx : String) (a b : HExpr (.bv 32)) : ModuleM (HExpr (.bv 64)) := do
  let a0 ← wire s!"{pfx}_a0" (HExpr.bvSlice a 0 16)
  let a1 ← wire s!"{pfx}_a1" (HExpr.bvSlice a 16 16)
  let b0 ← wire s!"{pfx}_b0" (HExpr.bvSlice b 0 16)
  let b1 ← wire s!"{pfx}_b1" (HExpr.bvSlice b 16 16)
  let as ← wire s!"{pfx}_as" (a0 ^^^ a1)
  let bs ← wire s!"{pfx}_bs" (b0 ^^^ b1)
  let p0 ← clmul16DAG s!"{pfx}_p0" a0 b0
  let p1 ← clmul16DAG s!"{pfx}_p1" a1 b1
  let pm ← clmul16DAG s!"{pfx}_pm" as bs
  let mid ← wire s!"{pfx}_mid" (pm ^^^ p0 ^^^ p1)
  let p0e ← wire s!"{pfx}_p0e" (HExpr.bvZext p0 64)
  let p1s ← wire s!"{pfx}_p1s" (HExpr.bvShl (HExpr.bvZext p1 64) (.litBV 32#7))
  let ms  ← wire s!"{pfx}_ms"  (HExpr.bvShl (HExpr.bvZext mid 64) (.litBV 16#7))
  wire s!"{pfx}_out" (p0e ^^^ ms ^^^ p1s)

/-- 64×64 Karatsuba carry-less multiplier (`128`-bit output, 3 × `clmul32DAG` = 27 `8×8` blocks). -/
def clmul64DAG (pfx : String) (a b : HExpr (.bv 64)) : ModuleM (HExpr (.bv 128)) := do
  let a0 ← wire s!"{pfx}_a0" (HExpr.bvSlice a 0 32)
  let a1 ← wire s!"{pfx}_a1" (HExpr.bvSlice a 32 32)
  let b0 ← wire s!"{pfx}_b0" (HExpr.bvSlice b 0 32)
  let b1 ← wire s!"{pfx}_b1" (HExpr.bvSlice b 32 32)
  let as ← wire s!"{pfx}_as" (a0 ^^^ a1)
  let bs ← wire s!"{pfx}_bs" (b0 ^^^ b1)
  let p0 ← clmul32DAG s!"{pfx}_p0" a0 b0
  let p1 ← clmul32DAG s!"{pfx}_p1" a1 b1
  let pm ← clmul32DAG s!"{pfx}_pm" as bs
  let mid ← wire s!"{pfx}_mid" (pm ^^^ p0 ^^^ p1)
  let p0e ← wire s!"{pfx}_p0e" (HExpr.bvZext p0 128)
  let p1s ← wire s!"{pfx}_p1s" (HExpr.bvShl (HExpr.bvZext p1 128) (.litBV 64#8))
  let ms  ← wire s!"{pfx}_ms"  (HExpr.bvShl (HExpr.bvZext mid 128) (.litBV 32#8))
  wire s!"{pfx}_out" (p0e ^^^ ms ^^^ p1s)

/-- Two-fold carry-free reduction mod `x^64 + x^4 + x^3 + x + 1` in `HExpr` wire DAG. -/
def reduceKFastDAG (pfx : String) (p : HExpr (.bv 128)) : ModuleM (HExpr (.bv 64)) := do
  let lo    ← wire s!"{pfx}_lo"    (HExpr.bvSlice p 0 64)
  let hi    ← wire s!"{pfx}_hi"    (HExpr.bvSlice p 64 64)
  let spill ← wire s!"{pfx}_spill"
    (HExpr.bvShr hi (litBV 63#6) ^^^ HExpr.bvShr hi (litBV 61#6) ^^^ HExpr.bvShr hi (litBV 60#6))
  let v     ← wire s!"{pfx}_v"     (hi ^^^ spill)
  let v1    ← wire s!"{pfx}_v1"    (HExpr.bvShl v (litBV 1#6))
  let v3    ← wire s!"{pfx}_v3"    (HExpr.bvShl v (litBV 3#6))
  let v4    ← wire s!"{pfx}_v4"    (HExpr.bvShl v (litBV 4#6))
  wire s!"{pfx}_red" (lo ^^^ v ^^^ v1 ^^^ v3 ^^^ v4)

/-- Zero-CLMUL multiplication by `x = F64(2)` in `K = GF(2^64)`. -/
def timesXKDAG (pfx : String) (a : HExpr (.bv 64)) : ModuleM (HExpr (.bv 64)) := do
  let top ← wire s!"{pfx}_top" (HExpr.bvBit a 63)
  let sh  ← wire s!"{pfx}_sh"  (HExpr.bvShl a (litBV 1#6))
  wire s!"{pfx}_out" (.mux top (sh ^^^ litBV 0x1B#64) sh)

/-- Combinational Karatsuba `E = K[y]/(y^2 + x*y + 1)` multiplication in `ModuleM`. -/
def mulEDAG (pfx : String) (a0 a1 b0 b1 : HExpr (.bv 64)) :
    ModuleM (HExpr (.bv 64) × HExpr (.bv 64)) := do
  let as ← wire s!"{pfx}_as" (a0 ^^^ a1)
  let bs ← wire s!"{pfx}_bs" (b0 ^^^ b1)
  let p0 ← clmul64DAG s!"{pfx}_p0" a0 b0
  let p1 ← clmul64DAG s!"{pfx}_p1" a1 b1
  let pm ← clmul64DAG s!"{pfx}_pm" as bs
  let mid ← wire s!"{pfx}_mid" (pm ^^^ p0 ^^^ p1)
  let raw0 ← wire s!"{pfx}_raw0" (p0 ^^^ p1)
  let raw1 ← wire s!"{pfx}_raw1" (mid ^^^ HExpr.bvShl p1 (litBV 1#8))
  let c0 ← reduceKFastDAG s!"{pfx}_c0" raw0
  let c1 ← reduceKFastDAG s!"{pfx}_c1" raw1
  return (c0, c1)

/-! ## Synthesizable `HModule`s -/

/-- **Unit 1a: `MulKPipe`** — 2-stage pipelined `GF(2^64)` multiplier (`1 mul/cycle`, 1-cycle latency).
    Stage 0: 64×64 Karatsuba `clmul64` -> 128-bit pipeline register.
    Stage 1: Two-fold fast reduction mod `x^64 + x^4 + x^3 + x + 1`. -/
def mulKPipeMod : HModule :=
  buildModule "MulKPipe" do
    let validIn ← inputBit "valid_in"
    let a ← inputBV "a" 64
    let b ← inputBV "b" 64
    let prod ← clmul64DAG "k" a b
    let s1Valid ← reg (ty := .bit) "s1_valid" false
    let s1Prod  ← reg (ty := .bv 128) "s1_prod" 0#128
    alwaysRule "stage0_latch" do
      s1Valid <== validIn
      s1Prod  <== prod
    let red ← reduceKFastDAG "red" s1Prod.val
    output "valid_out" s1Valid.val
    output "out" red

/-- **Unit 1b: `MulEPipe`** — 3-stage pipelined `GF(2^128)` Karatsuba multiplier (`1 mul/cycle`, 2-cycle latency).
    Stage 0: 3× parallel `clmul64` (`p0`, `p1`, `pm`) -> registered.
    Stage 1: Combine `(raw0, raw1)` -> registered.
    Stage 2: 2× parallel `reduceKFast` -> planar `(out_lo, out_hi)`. -/
def mulEPipeMod : HModule :=
  buildModule "MulEPipe" do
    let validIn ← inputBit "valid_in"
    let a0 ← inputBV "a_lo" 64
    let a1 ← inputBV "a_hi" 64
    let b0 ← inputBV "b_lo" 64
    let b1 ← inputBV "b_hi" 64
    let as ← wire "a_sum" (a0 ^^^ a1)
    let bs ← wire "b_sum" (b0 ^^^ b1)
    let p0 ← clmul64DAG "p0" a0 b0
    let p1 ← clmul64DAG "p1" a1 b1
    let pm ← clmul64DAG "pm" as bs

    let s1V  ← reg (ty := .bit) "s1_valid" false
    let s1P0 ← reg (ty := .bv 128) "s1_p0" 0#128
    let s1P1 ← reg (ty := .bv 128) "s1_p1" 0#128
    let s1Pm ← reg (ty := .bv 128) "s1_pm" 0#128
    alwaysRule "stage0_clmul" do
      s1V  <== validIn
      s1P0 <== p0
      s1P1 <== p1
      s1Pm <== pm

    let mid  ← wire "mid"  (s1Pm.val ^^^ s1P0.val ^^^ s1P1.val)
    let raw0 ← wire "raw0" (s1P0.val ^^^ s1P1.val)
    let raw1 ← wire "raw1" (mid ^^^ HExpr.bvShl s1P1.val (litBV 1#8))

    let s2V  ← reg (ty := .bit) "s2_valid" false
    let s2R0 ← reg (ty := .bv 128) "s2_raw0" 0#128
    let s2R1 ← reg (ty := .bv 128) "s2_raw1" 0#128
    alwaysRule "stage1_combine" do
      s2V  <== s1V.val
      s2R0 <== raw0
      s2R1 <== raw1

    let c0 ← reduceKFastDAG "c0" s2R0.val
    let c1 ← reduceKFastDAG "c1" s2R1.val
    output "valid_out" s2V.val
    output "out_lo" c0
    output "out_hi" c1

/-- **Unit 1c (M13 Sync): `UnreducedEAccPipe`** — Streaming Unreduced Bilinear `E` MAC (`-67%` reductions!).
    Mirrors `leanvm-cpu-turbo` M13 `F128Unreduced` bilinear accumulation in Bus GKR & Keccak GKR:
    accumulates `(acc_p0, acc_p1, acc_pm)` in 128-bit unreduced registers across arbitrarily many cycles,
    performing the `reduceKFast` fold only when reading out (zero per-term reductions in the inner loop!). -/
def unreducedEAccPipeMod : HModule :=
  buildModule "UnreducedEAccPipe" do
    let clear  ← inputBit "clear"
    let accEn  ← inputBit "acc_en"
    let a0 ← inputBV "a_lo" 64
    let a1 ← inputBV "a_hi" 64
    let b0 ← inputBV "b_lo" 64
    let b1 ← inputBV "b_hi" 64

    let as ← wire "a_sum" (a0 ^^^ a1)
    let bs ← wire "b_sum" (b0 ^^^ b1)
    let p0 ← clmul64DAG "acc_p0" a0 b0
    let p1 ← clmul64DAG "acc_p1" a1 b1
    let pm ← clmul64DAG "acc_pm" as bs

    let acc0 ← reg (ty := .bv 128) "acc0" 0#128
    let acc1 ← reg (ty := .bv 128) "acc1" 0#128
    let accM ← reg (ty := .bv 128) "accM" 0#128

    whenRule "rule_clear_and_acc" (clear &&& accEn) do
      acc0 <== p0
      acc1 <== p1
      accM <== pm
    whenRule "rule_clear_only" (clear &&& ~~~accEn) do
      acc0 <== .litBV 0#128
      acc1 <== .litBV 0#128
      accM <== .litBV 0#128
    whenRule "rule_acc_only" (~~~clear &&& accEn) do
      acc0 <== (acc0.val ^^^ p0)
      acc1 <== (acc1.val ^^^ p1)
      accM <== (accM.val ^^^ pm)

    let mid  ← wire "flush_mid"  (accM.val ^^^ acc0.val ^^^ acc1.val)
    let raw0 ← wire "flush_raw0" (acc0.val ^^^ acc1.val)
    let raw1 ← wire "flush_raw1" (mid ^^^ HExpr.bvShl acc1.val (litBV 1#8))
    let out0 ← reduceKFastDAG "flush_c0" raw0
    let out1 ← reduceKFastDAG "flush_c1" raw1
    output "out_lo" out0
    output "out_hi" out1

def mulKPipeDesign : HDesign := { top := "MulKPipe", modules := [mulKPipeMod] }
def mulEPipeDesign : HDesign := { top := "MulEPipe", modules := [mulEPipeMod] }
def unreducedEAccDesign : HDesign := { top := "UnreducedEAccPipe", modules := [unreducedEAccPipeMod] }

/-! ## Pure Lean Kernel-Checked Theorems Against Exact EF `repos/leanVM` Test Vectors (`0` `sorry`) -/

/-- Exact `K_VECTORS` from `repos/leanVM/crates/verifier/src/field.rs:266`. -/
theorem ef_k_vector_0 :
    mulKSpec 0x01090913877ED8ED#64 0x66AB35AC2768468F#64 = 0x50C4519DC383744A#64 := by decide

theorem ef_k_vector_1 :
    mulKSpec 0xA7715AE18F12A3B5#64 0x05743059F43FA4F5#64 = 0xEB64CD9CD9CDA6DF#64 := by decide

theorem ef_k_vector_2 :
    mulKSpec 0xBD3EFB4705E79DDD#64 0x3AFF618604DE4AE0#64 = 0xC3D7A95FA9CB59BB#64 := by decide

/-- Exact `E_VECTORS` from `repos/leanVM/crates/verifier/src/field.rs:274`. -/
theorem ef_e_vector_0 :
    mulESpec 0x8A1D921CA352A3C3#64 0xA10D04B240699A83#64
             0x936D4747AB0E6D1C#64 0xE46AB5ADB68F9C7D#64
      = (0xFBBFFA3000B331C0#64, 0xBF494D14CE4EADF8#64) := by decide

theorem ef_e_vector_1 :
    mulESpec 0x4CED30628E0CD071#64 0xC694494E11044370#64
             0x079184601CBC456D#64 0xC2B90E2D4A7ACB31#64
      = (0x1DF92A5BBF394F60#64, 0x4F9871091371B5D2#64) := by decide

theorem ef_e_vector_2 :
    mulESpec 0x1F7678795F345FF4#64 0xD584A285E92195E8#64
             0xA4FAB233B7895F8E#64 0xE8C4546870EFC3E0#64
      = (0x39944740FAB79B32#64, 0x677A979829FC8FEA#64) := by decide

theorem ef_e_vector_3 :
    mulESpec 0xF8A7E4E12A61D563#64 0x852495966643D5C8#64
             0x5B2495D1EB090346#64 0x786D6F68D7273A2F#64
      = (0x6617B862C301FCA8#64, 0x1EDAE1E051362791#64) := by decide

/-- Tower defining relation `y^2 = x*y + 1` in `E`. -/
theorem e_tower_relation :
    mulESpec 0#64 1#64 0#64 1#64 = (1#64, 2#64) := by decide

/-- Zero-CLMUL `timesXKSpec` equals multiplication by `x = 2#64` on corner/high-bit inputs. -/
theorem times_x_matches_mul_corners :
    timesXKSpec 0x8000000000000000#64 = mulKSpec 0x8000000000000000#64 2#64 ∧
    timesXKSpec 0xFFFFFFFFFFFFFFFF#64 = mulKSpec 0xFFFFFFFFFFFFFFFF#64 2#64 ∧
    timesXKSpec 0xBD3EFB4705E79DDD#64 = mulKSpec 0xBD3EFB4705E79DDD#64 2#64 := by decide

end LeanVMHDL.FieldTower
