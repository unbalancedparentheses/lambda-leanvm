import WarpLean.FiatShamirBCS

/-!
# Executable, Formally Verified `Keccak-WARP-v1` Step Verifier

Pure Lean 4 core executable verifier (`verifyWarpStep`) closing the formal verification loop
between executable transcript checks and the mathematical soundness theorems of
`StraightlineExtractor.lean`, `SpotCheck.lean`, and `SumcheckSoundness.lean`:

1. **Executable Verifier (`verifyWarpStep`):**
   Computably checks all four verification gates of a WARP `M`-to-1 accumulation step
   (matching `warp_accumulate_verify` in `prototypes/keccak-warp-v1/src/warp.rs`):
   - `checkParamsWellFormed`: domain/distance/unique-decoding/erasure-budget well-formedness,
   - `checkSpotQueries`: `w_acc[q_i] == ∑ r_j * w_j[q_i]` for all `i : Fin t`,
   - `checkSumcheck`: round polynomial degree `≤ d_sc`, boundary `s_k(0) + s_k(1) == claim_k`,
     and terminal evaluation check,
   - `checkClaimAndPow`: linear claim consistency `v_acc == ∑ r_j * u_j` and PoW grinding
     threshold `powHashValue * 2^g ≤ powHashBound`.
2. **Completeness (`verifyWarpStep_complete`):**
   Every honest transcript causes `verifyWarpStep p tr = true`.
3. **Soundness Bridge (`verifyWarpStep_sound`):**
   Whenever `verifyWarpStep p tr = true`:
   - All parameters satisfy the hypotheses of `warp_erasure_extraction_sound` &
     `warp_soundness_dichotomy` (`2 * e < d`, `e + k ≤ d`),
   - The opened query tuple satisfies `passesSpotCheck`, yielding the exact dichotomy between
     unique erasure extraction and `(n - k)^t` spot-check rejection,
   - The sumcheck transcript induces a valid `SumcheckProver` strategy satisfying
     `sumcheckAccepts` (connecting directly to `sumcheck_union_bound`),
   - Linear claim consistency `v_acc = ∑ r_j * u_j` and PoW grinding threshold hold.
4. **Kernel-Checked Executable Smoke Tests (Zero Axioms):**
   Concrete binary-field (`GF2`) WARP step transcripts verifying:
   - `smoke_test_valid_passes`: valid transcript returns `true`,
   - `smoke_test_tampered_spot_fails`: tampered spot-check leaf returns `false`,
   - `smoke_test_tampered_sumcheck_fails`: tampered sumcheck polynomial returns `false`,
   - `smoke_test_tampered_claim_fails`: tampered folded claim `v_acc` returns `false`,
   - `smoke_test_tampered_pow_fails`: tampered PoW nonce hash returns `false`.
-/

namespace WarpLean

/-! ## 1. Executable Boolean Quantifier over `Fin m` -/

/-- Executable universal quantifier over `Fin m`. -/
def allFin : (m : Nat) → (Fin m → Bool) → Bool
  | 0, _ => true
  | m + 1, f => allFin m (fun i => f i.castSucc) && f (Fin.last m)

theorem allFin_eq_true_iff {m : Nat} (f : Fin m → Bool) :
    allFin m f = true ↔ ∀ i : Fin m, f i = true := by
  induction m with
  | zero =>
    constructor
    · intro _ i; exact Fin.elim0 i
    · intro _; rfl
  | succ m ih =>
    simp only [allFin, Bool.and_eq_true, ih]
    constructor
    · intro ⟨hpre, hlast⟩ i
      by_cases hlt : i.val < m
      · have heq : i = Fin.castSucc ⟨i.val, hlt⟩ := Fin.ext rfl
        rw [heq]; exact hpre ⟨i.val, hlt⟩
      · have heq : i = Fin.last m := Fin.ext (by have := i.isLt; simp [Fin.last]; omega)
        rw [heq]; exact hlast
    · intro h
      exact ⟨fun i => h i.castSucc, h (Fin.last m)⟩

/-! ## 2. Executable WARP Step Parameters & Transcript -/

/-- Concrete parameters for one `M`-to-1 WARP accumulation step. -/
structure WarpStepParams where
  blockLen : Nat
  minDist : Nat
  deciderErr : Nat
  spotThresh : Nat
  numChildren : Nat
  numQueries : Nat
  sumcheckRounds : Nat
  sumcheckDeg : Nat
  grindBits : Nat

/-- Complete verifier-visible transcript for one WARP `M`-to-1 step. -/
structure WarpStepTranscript (F : Type u) (p : WarpStepParams) where
  childWords : Fin p.numChildren → Vec F p.blockLen
  foldChallenges : Fin p.numChildren → F
  accWord : Vec F p.blockLen
  childEvals : Fin p.numChildren → F
  accEval : F
  queries : Fin p.numQueries → Fin p.blockLen
  sumcheckInitClaim : F
  sumcheckPolys : Fin p.sumcheckRounds → Poly F
  sumcheckChallenges : Fin p.sumcheckRounds → F
  sumcheckTerminalEval : F
  powHashValue : Nat
  powHashBound : Nat

/-! ## 3. Executable Four-Gate Step Verifier -/

/-- Gate 1: Parameter & domain well-formedness (`n_0 > 0`, `d > 0`, `2e < d`, `e + k ≤ d`,
    `k ≤ n_0`, `M > 0`, `t > 0`). -/
def checkParamsWellFormed (p : WarpStepParams) : Bool :=
  decide (0 < p.blockLen) &&
  decide (0 < p.minDist) &&
  decide (2 * p.deciderErr < p.minDist) &&
  decide (p.deciderErr + p.spotThresh ≤ p.minDist) &&
  decide (p.spotThresh ≤ p.blockLen) &&
  decide (0 < p.numChildren) &&
  decide (0 < p.numQueries)

/-- Gate 2: L0 folding spot-check `w_acc[q_s] == ∑ r_j * w_j[q_s]` for all `s : Fin t`. -/
def checkSpotQueries {F : Type u} [CommRing F] [DecidableEq F] {p : WarpStepParams}
    (tr : WarpStepTranscript F p) : Bool :=
  allFin p.numQueries (fun s =>
    decide (tr.accWord (tr.queries s) = vLinComb tr.foldChallenges tr.childWords (tr.queries s)))

/-- Executable recursive sumcheck transcript checker over `μ` rounds of degree `≤ d`. -/
def checkSumcheckRounds {F : Type u} [CommRing F] [DecidableEq F] (d : Nat) :
    {μ : Nat} → (Fin μ → Poly F) → (Fin μ → F) → F → F → Bool
  | 0, _, _, claim, termEval => decide (claim = termEval)
  | _ + 1, polys, chals, claim, termEval =>
    let s := polys ⟨0, Nat.zero_lt_succ _⟩
    let r0 := chals ⟨0, Nat.zero_lt_succ _⟩
    decide (s.length ≤ d + 1) &&
    decide (CommRing.add (evalPoly s CommRing.zero) (evalPoly s CommRing.one) = claim) &&
    checkSumcheckRounds d (tailFin polys) (tailFin chals) (evalPoly s r0) termEval

/-- Gate 3: Sumcheck round degree, boundary `s_k(0) + s_k(1) = claim_k`, and terminal check. -/
def checkSumcheck {F : Type u} [CommRing F] [DecidableEq F] {p : WarpStepParams}
    (tr : WarpStepTranscript F p) : Bool :=
  checkSumcheckRounds p.sumcheckDeg tr.sumcheckPolys tr.sumcheckChallenges
    tr.sumcheckInitClaim tr.sumcheckTerminalEval

/-- Gate 4: Linear claim consistency `v_acc == ∑ r_j * u_j` and PoW grinding threshold. -/
def checkClaimAndPow {F : Type u} [CommRing F] [DecidableEq F] {p : WarpStepParams}
    (tr : WarpStepTranscript F p) : Bool :=
  decide (tr.accEval = finSum (fun j => CommRing.mul (tr.foldChallenges j) (tr.childEvals j))) &&
  decide (tr.powHashValue * 2 ^ p.grindBits ≤ tr.powHashBound)

/-- **Executable `Keccak-WARP-v1` Step Verifier (`verifyWarpStep`):**
    Returns `true` iff all four gates (parameters, L0 spot-checks, sumcheck, linear claim & PoW)
    succeed. 100% computable and kernel-checkable. -/
def verifyWarpStep {F : Type u} [CommRing F] [DecidableEq F]
    (p : WarpStepParams) (tr : WarpStepTranscript F p) : Bool :=
  checkParamsWellFormed p &&
  checkSpotQueries tr &&
  checkSumcheck tr &&
  checkClaimAndPow tr

/-! ## 4. Sumcheck Transcript ↔ `SumcheckInstance` / `SumcheckProver` Bridge -/

/-- Terminal evaluation of a `SumcheckInstance` along a challenge vector `r : Fin μ → F`. -/
def SumcheckInstance.terminalVal {F : Type u} {d : Nat} :
    {μ : Nat} → SumcheckInstance F d μ → (Fin μ → F) → F
  | 0, .base v, _ => v
  | _ + 1, .step _ _ next, r => (next (r ⟨0, Nat.zero_lt_succ _⟩)).terminalVal (tailFin r)

/-- Extract the honest round polynomials along a challenge vector `r : Fin μ → F`. -/
def honestRoundPolys {F : Type u} {d : Nat} :
    {μ : Nat} → SumcheckInstance F d μ → (Fin μ → F) → Fin μ → Poly F
  | 0, .base _, _ => fun i => Fin.elim0 i
  | _ + 1, .step p _ next, r =>
    consFin p (honestRoundPolys (next (r ⟨0, Nat.zero_lt_succ _⟩)) (tailFin r))

/-- Completeness of `checkSumcheckRounds` on honest sumcheck transcripts. -/
theorem checkSumcheckRounds_honest {F : Type u} [CommRing F] [DecidableEq F] {d : Nat} :
    {μ : Nat} → (inst : SumcheckInstance F d μ) → inst.Valid → (r : Fin μ → F) →
    checkSumcheckRounds d (honestRoundPolys inst r) r inst.trueSum (inst.terminalVal r) = true
  | 0, .base _, _, _ => by
    simp [checkSumcheckRounds, SumcheckInstance.trueSum, SumcheckInstance.terminalVal]
  | _ + 1, .step p hp next, hv, r => by
    obtain ⟨hcons, hvalid⟩ := hv
    simp only [checkSumcheckRounds, honestRoundPolys, consFin_zero, tailFin_consFin,
      SumcheckInstance.trueSum, SumcheckInstance.terminalVal, Bool.and_eq_true, decide_eq_true_eq]
    refine ⟨⟨hp, trivial⟩, ?_⟩
    rw [hcons (r ⟨0, Nat.zero_lt_succ _⟩)]
    exact checkSumcheckRounds_honest (next (r ⟨0, Nat.zero_lt_succ _⟩))
      (hvalid (r ⟨0, Nat.zero_lt_succ _⟩)) (tailFin r)

/-- Lift a verified transcript's round polynomials (of degree `≤ d`) into a `SumcheckProver`. -/
def transcriptProver {F : Type u} {d : Nat} :
    {μ : Nat} → (polys : Fin μ → Poly F) → (∀ k : Fin μ, (polys k).length ≤ d + 1) →
    SumcheckProver F d μ
  | 0, _, _ => .base
  | _ + 1, polys, hdeg =>
    .step (polys ⟨0, Nat.zero_lt_succ _⟩) (hdeg ⟨0, Nat.zero_lt_succ _⟩)
      (fun _ => transcriptProver (tailFin polys) (fun k => hdeg ⟨k.val + 1, Nat.succ_lt_succ k.isLt⟩))

/-- Every transcript passing `checkSumcheckRounds` satisfies all degree bounds `s_k.length ≤ d + 1`. -/
theorem checkSumcheckRounds_deg {F : Type u} [CommRing F] [DecidableEq F] {d : Nat} :
    {μ : Nat} → (polys : Fin μ → Poly F) → (chals : Fin μ → F) → (claim termEval : F) →
    checkSumcheckRounds d polys chals claim termEval = true →
    ∀ k : Fin μ, (polys k).length ≤ d + 1
  | 0, _, _, _, _, _, k => Fin.elim0 k
  | _ + 1, polys, chals, claim, termEval, hok, k => by
    simp only [checkSumcheckRounds, Bool.and_eq_true, decide_eq_true_eq] at hok
    match k with
    | ⟨0, _⟩ => exact hok.1.1
    | ⟨m + 1, hm⟩ =>
      exact checkSumcheckRounds_deg (tailFin polys) (tailFin chals) _ termEval hok.2
        ⟨m, Nat.lt_of_succ_lt_succ hm⟩

/-- Soundness bridge for `checkSumcheckRounds`: if `checkSumcheckRounds` returns `true` and
    `termEval = inst.terminalVal chals`, then `sumcheckAccepts` holds for `transcriptProver`. -/
theorem checkSumcheckRounds_accepts {F : Type u} [CommRing F] [DecidableEq F] {d : Nat} :
    {μ : Nat} → (inst : SumcheckInstance F d μ) →
    (polys : Fin μ → Poly F) → (hdeg : ∀ k : Fin μ, (polys k).length ≤ d + 1) →
    (chals : Fin μ → F) → (claim : F) →
    checkSumcheckRounds d polys chals claim (inst.terminalVal chals) = true →
    sumcheckAccepts inst (transcriptProver polys hdeg) claim chals
  | 0, .base _, _, _, _, _, hok => by
    simp only [checkSumcheckRounds, SumcheckInstance.terminalVal, decide_eq_true_eq] at hok
    exact hok
  | _ + 1, .step _ _ next, polys, hdeg, chals, claim, hok => by
    simp only [checkSumcheckRounds, SumcheckInstance.terminalVal,
      Bool.and_eq_true, decide_eq_true_eq] at hok
    refine ⟨hok.1.2, ?_⟩
    exact checkSumcheckRounds_accepts (next (chals ⟨0, Nat.zero_lt_succ _⟩))
      (tailFin polys) _ (tailFin chals) _ hok.2

/-! ## 5. Main Theorems: `verifyWarpStep_complete` and `verifyWarpStep_sound` -/

/-- **Theorem (`verifyWarpStep_complete`):**
    An honest `Keccak-WARP-v1` accumulation transcript ALWAYS passes `verifyWarpStep = true`. -/
theorem verifyWarpStep_complete {F : Type u} [CommRing F] [DecidableEq F]
    (p : WarpStepParams) (tr : WarpStepTranscript F p)
    (hblock : 0 < p.blockLen) (hdist : 0 < p.minDist)
    (hud : 2 * p.deciderErr < p.minDist)
    (hbud : p.deciderErr + p.spotThresh ≤ p.minDist)
    (hk_le : p.spotThresh ≤ p.blockLen)
    (hM : 0 < p.numChildren) (ht : 0 < p.numQueries)
    (hfold : tr.accWord = vLinComb tr.foldChallenges tr.childWords)
    (inst : SumcheckInstance F p.sumcheckDeg p.sumcheckRounds)
    (hvalid : inst.Valid)
    (hsc_claim : tr.sumcheckInitClaim = inst.trueSum)
    (hsc_polys : tr.sumcheckPolys = honestRoundPolys inst tr.sumcheckChallenges)
    (hsc_term : tr.sumcheckTerminalEval = inst.terminalVal tr.sumcheckChallenges)
    (heval : tr.accEval = finSum (fun j => CommRing.mul (tr.foldChallenges j) (tr.childEvals j)))
    (hpow : tr.powHashValue * 2 ^ p.grindBits ≤ tr.powHashBound) :
    verifyWarpStep p tr = true := by
  unfold verifyWarpStep
  simp only [Bool.and_eq_true]
  refine ⟨⟨⟨?_, ?_⟩, ?_⟩, ?_⟩
  · -- Gate 1: parameters
    unfold checkParamsWellFormed
    simp [hblock, hdist, hud, hbud, hk_le, hM, ht]
  · -- Gate 2: L0 spot-checks
    unfold checkSpotQueries
    rw [allFin_eq_true_iff]
    intro s
    simp [hfold]
  · -- Gate 3: sumcheck
    unfold checkSumcheck
    rw [hsc_claim, hsc_polys, hsc_term]
    exact checkSumcheckRounds_honest inst hvalid tr.sumcheckChallenges
  · -- Gate 4: linear claim & PoW
    unfold checkClaimAndPow
    simp [heval, hpow]

/-- **Theorem (`verifyWarpStep_sound`):**
    Whenever the executable verifier `verifyWarpStep p tr = true` accepts, ALL mathematical
    hypotheses and soundness consequences of `warp_erasure_extraction_sound`,
    `warp_soundness_dichotomy`, and `sumcheck_union_bound` hold:
    1. Parameter & erasure-budget invariants (`2 * e < d`, `e + k ≤ d`, `k ≤ n_0`);
    2. `passesSpotCheck tr.childWords tr.foldChallenges tr.accWord tr.queries`;
    3. For any linear code `C : LinearCode F p.blockLen` with `p.minDist ≤ C.minDist` and
       any `cAcc ∈ C` within distance `p.deciderErr` of `tr.accWord`, EITHER `∑ r_j w_j`
       uniquely erasure-recovers `cAcc` outside `< d` erasures (and equals `cAcc` if all
       children are codewords), OR at most `(n_0 - k)^t` out of `n_0^t` query tuples pass;
    4. For any valid `SumcheckInstance` matching `tr.sumcheckTerminalEval`, there exists a
       `SumcheckProver` strategy `P` with `sumcheckAccepts inst P tr.sumcheckInitClaim tr.sumcheckChallenges`
       (so if `tr.sumcheckInitClaim ≠ inst.trueSum`, `sumcheck_union_bound` bounds its accepting
       challenge count by `μ * d_sc * q^(μ - 1)` over any finite field `dom : Fin q → F`);
    5. Linear evaluation consistency `tr.accEval = ∑ r_j * u_j` and PoW threshold hold. -/
theorem verifyWarpStep_sound {F : Type u} [CommRing F] [DecidableEq F]
    (p : WarpStepParams) (tr : WarpStepTranscript F p)
    (hok : verifyWarpStep p tr = true) :
    (2 * p.deciderErr < p.minDist ∧
      p.deciderErr + p.spotThresh ≤ p.minDist ∧
      p.spotThresh ≤ p.blockLen) ∧
    passesSpotCheck tr.childWords tr.foldChallenges tr.accWord tr.queries ∧
    (∀ (C : LinearCode F p.blockLen), p.minDist ≤ C.minDist →
      ∀ (cAcc : Vec F p.blockLen), C.mem cAcc → hammingDist tr.accWord cAcc ≤ p.deciderErr →
        (ErasureRecoverable C (combinedErasureMask tr.childWords tr.foldChallenges tr.accWord cAcc)
            (vLinComb tr.foldChallenges tr.childWords) cAcc ∧
          (∀ c', C.mem c' →
            agreeOutside (combinedErasureMask tr.childWords tr.foldChallenges tr.accWord cAcc)
              (vLinComb tr.foldChallenges tr.childWords) c' → c' = cAcc)) ∨
        (passingCount tr.childWords tr.foldChallenges tr.accWord p.numQueries ≤
            (p.blockLen - p.spotThresh) ^ p.numQueries ∧
          passingCount tr.childWords tr.foldChallenges tr.accWord p.numQueries *
              p.blockLen ^ p.numQueries ≤
            (p.blockLen - p.spotThresh) ^ p.numQueries *
              totalTuples p.blockLen p.numQueries)) ∧
    (∀ (inst : SumcheckInstance F p.sumcheckDeg p.sumcheckRounds),
      tr.sumcheckTerminalEval = inst.terminalVal tr.sumcheckChallenges →
      ∃ P : SumcheckProver F p.sumcheckDeg p.sumcheckRounds,
        sumcheckAccepts inst P tr.sumcheckInitClaim tr.sumcheckChallenges) ∧
    (tr.accEval = finSum (fun j => CommRing.mul (tr.foldChallenges j) (tr.childEvals j)) ∧
      tr.powHashValue * 2 ^ p.grindBits ≤ tr.powHashBound) := by
  unfold verifyWarpStep at hok
  simp only [Bool.and_eq_true] at hok
  obtain ⟨⟨⟨hparams, hspot⟩, hsc⟩, hcp⟩ := hok
  unfold checkParamsWellFormed at hparams
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hparams
  obtain ⟨⟨⟨⟨⟨⟨_, _⟩, hud⟩, hbud⟩, hk_le⟩, _⟩, _⟩ := hparams
  unfold checkSpotQueries at hspot
  rw [allFin_eq_true_iff] at hspot
  unfold checkClaimAndPow at hcp
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcp
  refine ⟨⟨hud, hbud, hk_le⟩, ?_, ?_, ?_, hcp⟩
  · -- Spot-check pass witness
    intro s
    have hs := hspot s
    simp only [decide_eq_true_eq] at hs
    exact hs
  · -- Direct bridge to `warp_soundness_dichotomy`
    intro C hdist cAcc hcAcc herr
    have hdec : WithinUniqueDecoding C p.deciderErr tr.accWord cAcc :=
      ⟨hcAcc, herr, by omega⟩
    have hbudC : p.deciderErr + p.spotThresh ≤ C.minDist := by omega
    exact warp_soundness_dichotomy C tr.childWords tr.foldChallenges tr.accWord cAcc
      p.deciderErr p.spotThresh p.numQueries hdec hbudC
  · -- Direct bridge to `sumcheckAccepts` (and hence `sumcheck_union_bound`)
    intro inst hterm
    unfold checkSumcheck at hsc
    rw [hterm] at hsc
    have hdeg := checkSumcheckRounds_deg tr.sumcheckPolys tr.sumcheckChallenges
      tr.sumcheckInitClaim (inst.terminalVal tr.sumcheckChallenges) hsc
    refine ⟨transcriptProver tr.sumcheckPolys hdeg, ?_⟩
    exact checkSumcheckRounds_accepts inst tr.sumcheckPolys hdeg tr.sumcheckChallenges
      tr.sumcheckInitClaim hsc

/-- **Field-Level Sumcheck Soundness Corollary of `verifyWarpStep_sound`:**
    Over any finite field `F` enumerated by `dom : Fin q → F`, if `verifyWarpStep` accepts
    with a FALSE initial sumcheck claim `tr.sumcheckInitClaim ≠ inst.trueSum` (and valid
    terminal oracle evaluation), the induced accepting prover strategy can fool the verifier
    on at most `p.sumcheckRounds * p.sumcheckDeg * q ^ (p.sumcheckRounds - 1)` challenge tuples. -/
theorem verifyWarpStep_sumcheck_rbr_bound {F : Type u} [Field F] [DecidableEq F] {q : Nat}
    (dom : Fin q → F) (hinj : ∀ i j, dom i = dom j → i = j)
    (p : WarpStepParams) (tr : WarpStepTranscript F p)
    (hok : verifyWarpStep p tr = true)
    (inst : SumcheckInstance F p.sumcheckDeg p.sumcheckRounds)
    (hvalid : inst.Valid)
    (hterm : tr.sumcheckTerminalEval = inst.terminalVal tr.sumcheckChallenges)
    (hfalse : tr.sumcheckInitClaim ≠ inst.trueSum) :
    ∃ P : SumcheckProver F p.sumcheckDeg p.sumcheckRounds,
      sumcheckAccepts inst P tr.sumcheckInitClaim tr.sumcheckChallenges ∧
      countChallenges q p.sumcheckRounds
        (fun Q => sumcheckAccepts inst P tr.sumcheckInitClaim (fun s => dom (Q s))) ≤
        p.sumcheckRounds * p.sumcheckDeg * q ^ (p.sumcheckRounds - 1) := by
  have hsc := (verifyWarpStep_sound p tr hok).2.2.2.1 inst hterm
  obtain ⟨P, hacc⟩ := hsc
  exact ⟨P, hacc, sumcheck_union_bound dom hinj inst hvalid P tr.sumcheckInitClaim hfalse⟩

/-! ## 6. Concrete Executable Smoke Tests over `GF2` (Kernel-Checked, Zero Axioms) -/

namespace SmokeTests

/-- Small concrete binary-field WARP step parameters (`n = 8, d = 4, e = 1, k = 3, M = 2, t = 3, μ = 2, d_sc = 2, g = 2`). -/
def sampleParams : WarpStepParams where
  blockLen := 8
  minDist := 4
  deciderErr := 1
  spotThresh := 3
  numChildren := 2
  numQueries := 3
  sumcheckRounds := 2
  sumcheckDeg := 2
  grindBits := 2

def sampleChildWords : Fin 2 → Vec GF2 8
  | ⟨0, _⟩ => fun i => decide (i.val % 2 = 0)
  | ⟨1, _⟩ => fun i => decide (i.val < 4)

def sampleFoldChallenges : Fin 2 → GF2
  | ⟨0, _⟩ => true
  | ⟨1, _⟩ => true

def sampleAccWord : Vec GF2 8 :=
  vLinComb sampleFoldChallenges sampleChildWords

def sampleQueries : Fin 3 → Fin 8
  | ⟨0, _⟩ => ⟨0, by decide⟩
  | ⟨1, _⟩ => ⟨3, by decide⟩
  | ⟨2, _⟩ => ⟨6, by decide⟩

/-- Honest 2-round degree-2 sumcheck transcript over `GF2`:
    - Round 0 poly `s_0(X) = 1 + X + X^2`: `s_0(0) = 1`, `s_0(1) = 1 ⊕ 1 ⊕ 1 = 1`, so `s_0(0) + s_0(1) = 0`.
      Challenge `r_0 = 1` ⇒ next claim `s_0(1) = 1`.
    - Round 1 poly `s_1(X) = 1 + 0*X + X^2`: `s_1(0) = 1`, `s_1(1) = 0`, so `s_1(0) + s_1(1) = 1`.
      Challenge `r_1 = 0` ⇒ terminal eval `s_1(0) = 1`. -/
def sampleSumcheckPolys : Fin 2 → Poly GF2
  | ⟨0, _⟩ => [true, true, true]
  | ⟨1, _⟩ => [true, false, true]

def sampleSumcheckChallenges : Fin 2 → GF2
  | ⟨0, _⟩ => true
  | ⟨1, _⟩ => false

def sampleChildEvals : Fin 2 → GF2
  | ⟨0, _⟩ => true
  | ⟨1, _⟩ => false

/-- Valid binary-field WARP transcript (`accEval = 1*1 ⊕ 1*0 = 1`, PoW `3 * 2^2 = 12 ≤ 16`). -/
def sampleValidTranscript : WarpStepTranscript GF2 sampleParams where
  childWords := sampleChildWords
  foldChallenges := sampleFoldChallenges
  accWord := sampleAccWord
  childEvals := sampleChildEvals
  accEval := true
  queries := sampleQueries
  sumcheckInitClaim := false
  sumcheckPolys := sampleSumcheckPolys
  sumcheckChallenges := sampleSumcheckChallenges
  sumcheckTerminalEval := true
  powHashValue := 3
  powHashBound := 16

/-- Tampered #1: flip `accWord` at queried index `3`. -/
def sampleTamperedSpot : WarpStepTranscript GF2 sampleParams :=
  { sampleValidTranscript with
    accWord := fun i => if i.val = 3 then !sampleAccWord i else sampleAccWord i }

/-- Tampered #2: corrupt round-0 sumcheck polynomial constant term. -/
def sampleTamperedSumcheck : WarpStepTranscript GF2 sampleParams :=
  { sampleValidTranscript with
    sumcheckPolys := fun k =>
      if k.val = 0 then [false, true, true] else sampleSumcheckPolys k }

/-- Tampered #3: flip claimed accumulated evaluation `accEval`. -/
def sampleTamperedClaim : WarpStepTranscript GF2 sampleParams :=
  { sampleValidTranscript with accEval := false }

/-- Tampered #4: fail PoW grinding threshold (`5 * 2^2 = 20 > 16`). -/
def sampleTamperedPow : WarpStepTranscript GF2 sampleParams :=
  { sampleValidTranscript with powHashValue := 5 }

/-- Kernel-checked smoke test: valid `GF2` WARP transcript passes `verifyWarpStep`. -/
theorem smoke_test_valid_passes :
    verifyWarpStep sampleParams sampleValidTranscript = true := by decide

/-- Kernel-checked negative test 1: tampered L0 spot-check leaf is rejected. -/
theorem smoke_test_tampered_spot_fails :
    verifyWarpStep sampleParams sampleTamperedSpot = false := by decide

/-- Kernel-checked negative test 2: tampered sumcheck polynomial is rejected. -/
theorem smoke_test_tampered_sumcheck_fails :
    verifyWarpStep sampleParams sampleTamperedSumcheck = false := by decide

/-- Kernel-checked negative test 3: tampered linear claim `v_acc` is rejected. -/
theorem smoke_test_tampered_claim_fails :
    verifyWarpStep sampleParams sampleTamperedClaim = false := by decide

/-- Kernel-checked negative test 4: invalid PoW grinding nonce is rejected. -/
theorem smoke_test_tampered_pow_fails :
    verifyWarpStep sampleParams sampleTamperedPow = false := by decide

end SmokeTests

end WarpLean
