/-
  Unit 4: LeanVMSparkle.AdditiveNTT

  Lin–Chung–Han (LCH) Binary Additive NTT Butterfly over `K = GF(2^64)` and
  Fused Multiply-Accumulate (`E`-FMA / `E`-MAC) over `E = K[y]/(y^2 + x·y + 1)`.

  Matches `repos/leanVM/formal/Statement/Prover/Ntt.lean:63-65`:
    `(u, v) ↦ (u ⊕ t·v, u ⊕ t·v ⊕ v)`  where `t = tw[b] ∈ K`
  and `repos/leanVM` WHIR folding & Keccak GKR sumcheck accumulation over `E`.

  Hardware summary (0 DSPs, 0 CARRY8s):
    * `nttButterflyPipeHW` : 3-stage pipeline reusing `mulKPipeHW`, 1 LCH butterfly/cycle
    * `fmaEPipeHW`         : 4-stage feed-forward `(a * b) ⊕ c` in `E`, 1 `E`-FMA/cycle
    * `macEPipeHW`         : 4-stage stateful running `E` accumulator (`clr`/`en`), 1 `E`-MAC/cycle
-/

import Sparkle
import Std.Tactic.BVDecide
import LeanVMSparkle.FieldTower

namespace LeanVMSparkle.AdditiveNTT

open Sparkle.Core.Domain
open Sparkle.Core.Signal
open LeanVMSparkle.FieldTower

/-! ## 1. Pure Specifications -/

/-- Exact leanVM Lin–Chung–Han Additive NTT forward butterfly over `K = GF(2^64)`
    (`repos/leanVM/formal/Statement/Prover/Ntt.lean:65`). -/
def nttButterflySpec (u v tw : BitVec 64) : BitVec 64 × BitVec 64 :=
  let tv := mulKSpec tw v
  let u' := u ^^^ tv
  let v' := u' ^^^ v
  (u', v')

/-- Exact LCH Additive NTT inverse butterfly over `K = GF(2^64)`. -/
def nttButterflyInvSpec (u' v' tw : BitVec 64) : BitVec 64 × BitVec 64 :=
  let v := u' ^^^ v'
  let u := u' ^^^ mulKSpec tw v
  (u, v)

/-- Pure `E = K[y]/(y^2 + x·y + 1)` fused multiply-add: `(a * b) ⊕ c`. -/
def fmaESpec (a0 a1 b0 b1 c0 c1 : BitVec 64) : BitVec 64 × BitVec 64 :=
  let (p0, p1) := mulEKaratsuba a0 a1 b0 b1
  (p0 ^^^ c0, p1 ^^^ c1)

/-- Single-step state transition of the 128-bit running `E`-MAC accumulator
    (packed as `c1 ++ c0 : BitVec 128`). -/
@[inline] def macEAccStep (acc : BitVec 128) (clr en : Bool) (prod : BitVec 128) : BitVec 128 :=
  if clr then
    if en then prod else 0#128
  else
    if en then acc ^^^ prod else acc

/-- Pure 128-bit packed `E` Karatsuba product (`c1 ++ c0`). -/
def mulEKaratsubaPacked (a0 a1 b0 b1 : BitVec 64) : BitVec 128 :=
  let (c0, c1) := mulEKaratsuba a0 a1 b0 b1
  c1 ++ c0

/-! ## 2. Synthesizable Sparkle Hardware (Signal DSL) -/

/-- Named output bundle for the 3-stage LCH Additive NTT Butterfly. -/
structure NttButterflyOut (dom : DomainConfig) where
  uOut : Signal dom (BitVec 64)
  vOut : Signal dom (BitVec 64)

instance {dom : DomainConfig} : Sparkle.Core.HasDomain (NttButterflyOut dom) dom := ⟨⟩

/-- **Unit 4A: 3-Stage Pipelined LCH Additive NTT Butterfly over `K = GF(2^64)`.**
    * Stages 1–2: `mulKPipeHW tw v` computes `tw * v` in `K` (2 cycles), while `u`
      and `v` travel through matched 2-stage pipeline registers (`u2`, `v2`).
    * Stage 3: Computes `u' = u2 ⊕ tv` and `v' = u' ⊕ v2` into output registers.
    * Throughput: **1 full LCH butterfly / clock cycle**. Latency: **3 cycles**. -/
def nttButterflyPipeHW {dom : DomainConfig}
    (u v tw : Signal dom (BitVec 64)) : NttButterflyOut dom :=
  let tv := mulKPipeHW tw v
  let u1 := Signal.register 0#64 u
  let u2 := Signal.register 0#64 u1
  let v1 := Signal.register 0#64 v
  let v2 := Signal.register 0#64 v1
  let uNext := u2 ^^^ tv
  let vNext := uNext ^^^ v2
  { uOut := Signal.register 0#64 uNext
    vOut := Signal.register 0#64 vNext }

/-- Single-port 128-bit packed butterfly output (`vOut ++ uOut`) for clean synthesis. -/
def nttButterflyPackedHW {dom : DomainConfig}
    (u v tw : Signal dom (BitVec 64)) : Signal dom (BitVec 128) :=
  let tv := mulKPipeHW tw v
  let u2 := Signal.register 0#64 (Signal.register 0#64 u)
  let v2 := Signal.register 0#64 (Signal.register 0#64 v)
  let uNext := u2 ^^^ tv
  let vNext := uNext ^^^ v2
  let uOut := Signal.register 0#64 uNext
  let vOut := Signal.register 0#64 vNext
  vOut ++ uOut

/-- **Unit 4B: 4-Stage Pipelined Feed-Forward `E = GF(2^128)` FMA (`(a * b) ⊕ c`).**
    Used for WHIR folding and linear combination sweeps (`left ⊕ challenge * right`).
    Throughput: **1 full 128-bit `E`-FMA / cycle**. Latency: **4 cycles**. -/
def fmaEPipeHW {dom : DomainConfig}
    (a0 a1 b0 b1 c0 c1 : Signal dom (BitVec 64)) : Signal dom (BitVec 128) :=
  let prod := mulEPipePackedHW a0 a1 b0 b1
  let c0_3 := Signal.register 0#64 (Signal.register 0#64 (Signal.register 0#64 c0))
  let c1_3 := Signal.register 0#64 (Signal.register 0#64 (Signal.register 0#64 c1))
  let c128 := c1_3 ++ c0_3
  Signal.register 0#128 (prod ^^^ c128)

/-- 1-cycle registered feedback accumulator (`acc ← macEAccStep acc clr en prod`)
    expressed via `Signal.loop` + `Signal.register` for clean Sparkle synthesis
    AND transparent cycle-by-cycle Lean proofs. -/
def acc128LoopHW {dom : DomainConfig}
    (clr en : Signal dom Bool)
    (prod : Signal dom (BitVec 128)) : Signal dom (BitVec 128) :=
  Signal.loop fun acc =>
    let p0 : Signal dom (BitVec 128) := Signal.pure (dom := dom) 0#128
    let onClr := Signal.mux en prod p0
    let onAcc := Signal.mux en (acc ^^^ prod) acc
    let next  := Signal.mux clr onClr onAcc
    Signal.register 0#128 next

/-- **Unit 4C: 4-Stage Pipelined Running `E = GF(2^128)` MAC Accumulator.**
    * Stages 1–3: `mulEPipePackedHW a0 a1 b0 b1` computes `a * b ∈ E` (3-cycle latency),
      while `clr` and `en` travel through matched 3-stage delay lines (`clr3`, `en3`).
    * Stage 4: `acc128LoopHW` accumulates `acc ← (clr ? 0 : acc) ⊕ (en ? a*b : 0)`.
    * Throughput: **1 full 128-bit `E`-MAC / cycle**. Latency: **4 cycles**. -/
def macEPipeHW {dom : DomainConfig}
    (clr en : Signal dom Bool)
    (a0 a1 b0 b1 : Signal dom (BitVec 64)) : Signal dom (BitVec 128) :=
  let prod := mulEPipePackedHW a0 a1 b0 b1
  let clr3 := Signal.register false (Signal.register false (Signal.register false clr))
  let en3  := Signal.register false (Signal.register false (Signal.register false en))
  acc128LoopHW clr3 en3 prod

/-! ## 3. Formal Correctness Theorems (Lean 4 — 100% Kernel-Checked, Zero `sorry`) -/

/-- **Theorem 4.1 (Exact Invertibility of the LCH Additive NTT Butterfly):**
    For all `u, v, tw ∈ K = GF(2^64)`, applying the inverse butterfly recovers `(u, v)`. -/
theorem nttButterfly_inv_left (u v tw : BitVec 64) :
    let (u', v') := nttButterflySpec u v tw
    nttButterflyInvSpec u' v' tw = (u, v) := by
  dsimp only [nttButterflySpec, nttButterflyInvSpec]
  have h1 : (u ^^^ mulKSpec tw v) ^^^ ((u ^^^ mulKSpec tw v) ^^^ v) = v := by
    generalize mulKSpec tw v = tv
    bv_decide
  have h2 : (u ^^^ mulKSpec tw v) ^^^ mulKSpec tw v = u := by
    generalize mulKSpec tw v = tv
    bv_decide
  rw [h1, h2]

/-- **Theorem 4.2 (Cycle-Exact 3-Stage LCH Additive NTT Butterfly Correctness):**
    For EVERY input stream `(u, v, tw)` and EVERY clock cycle `t`, `nttButterflyPipeHW`
    emits `nttButterflySpec (u.val t) (v.val t) (tw.val t)` at cycle `t + 3`. -/
theorem nttButterflyPipeHW_correct {dom : DomainConfig}
    (u v tw : Signal dom (BitVec 64)) (t : Nat)
    (h_clmul : ∀ k, (clmul64KaratsubaSig tw v).val k = clmulSpec (tw.val k) (v.val k)) :
    ((nttButterflyPipeHW u v tw).uOut.val (t + 3),
     (nttButterflyPipeHW u v tw).vOut.val (t + 3)) =
    nttButterflySpec (u.val t) (v.val t) (tw.val t) := by
  have hmul : (mulKPipeHW tw v).val (t + 2) = mulKSpec (tw.val t) (v.val t) :=
    mulKPipeHW_correct tw v t h_clmul
  change ((Signal.register 0#64 (Signal.register 0#64 u)).val (t + 2) ^^^ (mulKPipeHW tw v).val (t + 2),
          ((Signal.register 0#64 (Signal.register 0#64 u)).val (t + 2) ^^^ (mulKPipeHW tw v).val (t + 2)) ^^^
            (Signal.register 0#64 (Signal.register 0#64 v)).val (t + 2)) =
         nttButterflySpec (u.val t) (v.val t) (tw.val t)
  simp only [Signal.register, hmul, nttButterflySpec]

/-- **Theorem 4.3 (Cycle-Exact 3-Stage `mulEPipePackedHW` Correctness):** -/
theorem mulEPipePackedHW_correct {dom : DomainConfig}
    (a0 a1 b0 b1 : Signal dom (BitVec 64)) (t : Nat)
    (h_clmul : ∀ (x y : Signal dom (BitVec 64)) k,
      (clmul64KaratsubaSig x y).val k = clmulSpec (x.val k) (y.val k)) :
    (mulEPipePackedHW a0 a1 b0 b1).val (t + 3) =
    mulEKaratsubaPacked (a0.val t) (a1.val t) (b0.val t) (b1.val t) := by
  have h := mulEPipeHW_correct a0 a1 b0 b1 t h_clmul
  have hc0 : (mulEPipeHW a0 a1 b0 b1).c0.val (t + 3) =
             (mulEKaratsuba (a0.val t) (a1.val t) (b0.val t) (b1.val t)).1 :=
    congrArg Prod.fst h
  have hc1 : (mulEPipeHW a0 a1 b0 b1).c1.val (t + 3) =
             (mulEKaratsuba (a0.val t) (a1.val t) (b0.val t) (b1.val t)).2 :=
    congrArg Prod.snd h
  change (mulEPipeHW a0 a1 b0 b1).c1.val (t + 3) ++ (mulEPipeHW a0 a1 b0 b1).c0.val (t + 3) =
         (mulEKaratsuba (a0.val t) (a1.val t) (b0.val t) (b1.val t)).2 ++
         (mulEKaratsuba (a0.val t) (a1.val t) (b0.val t) (b1.val t)).1
  rw [hc0, hc1]

/-- **Theorem 4.4 (Cycle-Exact 4-Stage `E`-FMA Pipeline Correctness):** -/
theorem fmaEPipeHW_correct {dom : DomainConfig}
    (a0 a1 b0 b1 c0 c1 : Signal dom (BitVec 64)) (t : Nat)
    (h_clmul : ∀ (x y : Signal dom (BitVec 64)) k,
      (clmul64KaratsubaSig x y).val k = clmulSpec (x.val k) (y.val k)) :
    (fmaEPipeHW a0 a1 b0 b1 c0 c1).val (t + 4) =
    let (r0, r1) := fmaESpec (a0.val t) (a1.val t) (b0.val t) (b1.val t) (c0.val t) (c1.val t)
    r1 ++ r0 := by
  have hp := mulEPipePackedHW_correct a0 a1 b0 b1 t h_clmul
  change (mulEPipePackedHW a0 a1 b0 b1).val (t + 3) ^^^ (c1.val t ++ c0.val t) = _
  rw [hp]
  dsimp only [mulEKaratsubaPacked, fmaESpec]
  generalize (mulEKaratsuba (a0.val t) (a1.val t) (b0.val t) (b1.val t)).1 = p0
  generalize (mulEKaratsuba (a0.val t) (a1.val t) (b0.val t) (b1.val t)).2 = p1
  generalize c0.val t = cv0
  generalize c1.val t = cv1
  clear dom a0 a1 b0 b1 c0 c1 t h_clmul hp
  bv_decide

/-- **Theorem 4.5 (Cycle-Exact Recurrence of `acc128LoopHW`):**
    At cycle `0`, the accumulator starts at `0#128`; at every cycle `k + 1`,
    it equals `macEAccStep (acc.val k) (clr.val k) (en.val k) (prod.val k)`. -/
theorem acc128LoopHW_zero {dom : DomainConfig}
    (clr en : Signal dom Bool) (prod : Signal dom (BitVec 128)) :
    (acc128LoopHW clr en prod).val 0 = 0#128 := by
  unfold acc128LoopHW Signal.loop
  dsimp only
  rw [Signal.loopGo_eq]
  rfl

theorem acc128LoopHW_succ {dom : DomainConfig}
    (clr en : Signal dom Bool) (prod : Signal dom (BitVec 128)) (k : Nat) :
    (acc128LoopHW clr en prod).val (k + 1) =
    macEAccStep ((acc128LoopHW clr en prod).val k) (clr.val k) (en.val k) (prod.val k) := by
  unfold acc128LoopHW Signal.loop
  dsimp only
  rw [Signal.loopGo_eq]
  change (if clr.val k then
            if en.val k then prod.val k else 0#128
          else
            if en.val k then (if k < k + 1 then Signal.loopGo _ k else default) ^^^ prod.val k
            else (if k < k + 1 then Signal.loopGo _ k else default)) = _
  simp only [Nat.lt_succ_self, ↓reduceIte, macEAccStep]

/-- **Theorem 4.6 (Cycle-Exact 4-Stage Running `E`-MAC Correctness):**
    At cycle `t + 4`, `macEPipeHW` folds the exact Karatsuba `E`-product of
    cycle `t`'s operands `(a0, a1) * (b0, b1)` into the running 128-bit accumulator
    under cycle `t`'s `(clr, en)` control flags! -/
theorem macEPipeHW_correct {dom : DomainConfig}
    (clr en : Signal dom Bool)
    (a0 a1 b0 b1 : Signal dom (BitVec 64)) (t : Nat)
    (h_clmul : ∀ (x y : Signal dom (BitVec 64)) k,
      (clmul64KaratsubaSig x y).val k = clmulSpec (x.val k) (y.val k)) :
    (macEPipeHW clr en a0 a1 b0 b1).val (t + 4) =
    macEAccStep ((macEPipeHW clr en a0 a1 b0 b1).val (t + 3))
      (clr.val t) (en.val t)
      (mulEKaratsubaPacked (a0.val t) (a1.val t) (b0.val t) (b1.val t)) := by
  have hstep := acc128LoopHW_succ
    (Signal.register false (Signal.register false (Signal.register false clr)))
    (Signal.register false (Signal.register false (Signal.register false en)))
    (mulEPipePackedHW a0 a1 b0 b1) (t + 3)
  have hp := mulEPipePackedHW_correct a0 a1 b0 b1 t h_clmul
  change (acc128LoopHW
    (Signal.register false (Signal.register false (Signal.register false clr)))
    (Signal.register false (Signal.register false (Signal.register false en)))
    (mulEPipePackedHW a0 a1 b0 b1)).val ((t + 3) + 1) = _
  rw [hstep, hp]
  rfl

/-! ## 4. Synthesis Entry Wrappers (`defaultDomain`) -/

def synth_nttButterflyPipe
    (u v tw : Signal defaultDomain (BitVec 64)) : NttButterflyOut defaultDomain :=
  nttButterflyPipeHW u v tw

def synth_fmaEPipe
    (a0 a1 b0 b1 c0 c1 : Signal defaultDomain (BitVec 64)) : Signal defaultDomain (BitVec 128) :=
  fmaEPipeHW a0 a1 b0 b1 c0 c1

def synth_macEPipe
    (clr en : Signal defaultDomain Bool)
    (a0 a1 b0 b1 : Signal defaultDomain (BitVec 64)) : Signal defaultDomain (BitVec 128) :=
  macEPipeHW clr en a0 a1 b0 b1

end LeanVMSparkle.AdditiveNTT
