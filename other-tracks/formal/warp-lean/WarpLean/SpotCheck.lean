import WarpLean.LinearCode

/-!
# WARP Random Spot-Check Soundness (`ePrint 2025/753`)

Exact integer/rational counting over `(Fin n)^t` for WARP's `t`-query random spot-check:
given `M` committed words `w_1, ..., w_M`, folding challenges `r_1, ..., r_M`, and
claimed folded word `w_acc`, define the agreement set
  `A = { i ∈ [n] | w_acc[i] = ∑_j r_j w_j[i] }`.

Main theorems (100% exact integer arithmetic, zero floating-point rounding):
- `passingCount_eq_pow`: exact count of query tuples in `[n]^t` passing all `t` checks is `|A|^t`.
- `totalTuples_eq_pow`: total number of query tuples in `[n]^t` is `n^t`.
- `spot_check_soundness_count`: if `|A| ≤ n - k` (i.e. `Δ(w_acc, ∑ r_j w_j) ≥ k`), then
    `passingCount ≤ (n - k)^t` and
    `passingCount * n^t ≤ (n - k)^t * totalTuples n t`.
- `spot_check_contrapositive`: if `passingCount > (n - k)^t`, then `Δ(w_acc, ∑ r_j w_j) < k`.
- `spot_check_rbr_bound`: lifts the integer inequality `(n - k)^t * 2^(λ - g) ≤ n^t`
  directly to `passingCount * 2^(λ - g) ≤ totalTuples n t`.
-/

namespace WarpLean

/-! ## 1. Exact Tuple Counting over `(Fin n)^t` -/

/-- Append one coordinate `x : Fin n` to a `t`-tuple `Q : Fin t → Fin n`. -/
def snocFin {n t : Nat} (Q : Fin t → Fin n) (x : Fin n) : Fin (t + 1) → Fin n :=
  fun i => if h : i.val < t then Q ⟨i.val, h⟩ else x

theorem snocFin_castSucc {n t : Nat} (Q : Fin t → Fin n) (x : Fin n) (i : Fin t) :
    snocFin Q x i.castSucc = Q i := by
  simp [snocFin, i.isLt]

theorem snocFin_last {n t : Nat} (Q : Fin t → Fin n) (x : Fin n) :
    snocFin Q x (Fin.last t) = x := by
  simp [snocFin, Fin.last]

/-- Exact count of `t`-tuples `Q : Fin t → Fin n` satisfying a decidable predicate `P`. -/
def countTuples (n : Nat) : (t : Nat) → (P : (Fin t → Fin n) → Prop) → [DecidablePred P] → Nat
  | 0, P, _ => if P (fun i => Fin.elim0 i) then 1 else 0
  | t + 1, P, _ =>
    sumFin n (fun x : Fin n =>
      countTuples n t (fun Q : Fin t → Fin n => P (snocFin Q x)))

theorem countTuples_congr {n t : Nat} {P Q : (Fin t → Fin n) → Prop}
    [DecidablePred P] [DecidablePred Q] (h : ∀ q, P q ↔ Q q) :
    countTuples n t P = countTuples n t Q := by
  induction t with
  | zero =>
    simp only [countTuples]
    by_cases hp : P (fun i => Fin.elim0 i)
    · rw [if_pos hp, if_pos ((h _).mp hp)]
    · rw [if_neg hp, if_neg (fun hq => hp ((h _).mpr hq))]
  | succ t ih =>
    simp only [countTuples]
    apply sumFin_congr
    intro x
    exact ih (fun q => h (snocFin q x))

theorem countTuples_false (n t : Nat) :
    countTuples n t (fun _ => False) = 0 := by
  induction t with
  | zero => rfl
  | succ t ih =>
    simp only [countTuples]
    have h : sumFin n (fun _ : Fin n => countTuples n t (fun _ => False)) =
        sumFin n (fun _ : Fin n => 0) :=
      sumFin_congr (fun _ => ih)
    rw [h, sumFin_const, Nat.mul_zero]

/-- Predicate that every query index `Q s` (`s : Fin t`) falls in a set `A : Fin n → Prop`. -/
def allInSet {n t : Nat} (A : Fin n → Prop) (Q : Fin t → Fin n) : Prop :=
  ∀ s : Fin t, A (Q s)

instance instDecidableAllInSet {n t : Nat} (A : Fin n → Prop) [DecidablePred A] :
    DecidablePred (allInSet (t := t) A) :=
  fun Q => inferInstanceAs (Decidable (∀ s : Fin t, A (Q s)))

theorem allInSet_snoc_iff {n t : Nat} (A : Fin n → Prop) (Q : Fin t → Fin n) (x : Fin n) :
    allInSet A (snocFin Q x) ↔ allInSet A Q ∧ A x := by
  constructor
  · intro h
    refine ⟨fun s => ?_, ?_⟩
    · have hs := h s.castSucc
      rwa [snocFin_castSucc] at hs
    · have hl := h (Fin.last t)
      rwa [snocFin_last] at hl
  · intro ⟨hQ, hx⟩ s
    by_cases hlt : s.val < t
    · have heq : s = Fin.castSucc ⟨s.val, hlt⟩ := Fin.ext rfl
      rw [heq, snocFin_castSucc]
      exact hQ ⟨s.val, hlt⟩
    · have heq : s = Fin.last t := Fin.ext (by have := s.isLt; simp [Fin.last]; omega)
      rw [heq, snocFin_last]
      exact hx

/-- Exact combinatorial identity: the number of `t`-tuples in `(Fin n)^t`
    whose coordinates all lie in `A` is `(|A|)^t`. -/
theorem countTuples_allInSet {n t : Nat} (A : Fin n → Prop) [DecidablePred A] :
    countTuples n t (allInSet A) = (countFin A) ^ t := by
  induction t with
  | zero =>
    have h0 : allInSet A (fun i : Fin 0 => Fin.elim0 i) := fun s => Fin.elim0 s
    simp [countTuples, h0]
  | succ t ih =>
    simp only [countTuples]
    have hstep : sumFin n (fun x : Fin n =>
          countTuples n t (fun Q => allInSet A (snocFin Q x))) =
        sumFin n (fun x : Fin n => if A x then (countFin A) ^ t else 0) := by
      apply sumFin_congr
      intro x
      by_cases hx : A x
      · rw [if_pos hx, ← ih]
        apply countTuples_congr
        intro Q
        rw [allInSet_snoc_iff]
        exact ⟨fun h => h.1, fun h => ⟨h, hx⟩⟩
      · rw [if_neg hx]
        rw [countTuples_congr (Q := fun _ => False) (fun Q => by
          rw [allInSet_snoc_iff]
          exact ⟨fun h => hx h.2, fun h => False.elim h⟩)]
        exact countTuples_false n t
    rw [hstep, sumFin_indicator_mul, Nat.pow_succ, Nat.mul_comm]

/-- Total number of `t`-query tuples in `(Fin n)^t`. -/
def totalTuples (n t : Nat) : Nat :=
  countTuples n t (fun _ => True)

theorem totalTuples_eq_pow (n t : Nat) : totalTuples n t = n ^ t := by
  unfold totalTuples
  rw [countTuples_congr (Q := allInSet (fun _ : Fin n => True))
        (fun _ => ⟨fun _ _ => trivial, fun _ => trivial⟩),
      countTuples_allInSet, countFin_true]

/-! ## 2. WARP `t`-Query Linear-Folding Spot-Check -/

section WarpSpotCheck
variable {F : Type u} [CommRing F] [DecidableEq F] {n M : Nat}

/-- Coordinate-wise agreement predicate `w_acc[i] = ∑_j r_j w_j[i]`. -/
def agreesAt (w : Fin M → Vec F n) (r : Fin M → F) (wAcc : Vec F n) (i : Fin n) : Prop :=
  wAcc i = vLinComb r w i

instance instDecidableAgreesAt (w : Fin M → Vec F n) (r : Fin M → F) (wAcc : Vec F n) :
    DecidablePred (agreesAt w r wAcc) :=
  fun i => inferInstanceAs (Decidable (wAcc i = vLinComb r w i))

/-- Size of the agreement set `A = {i ∈ [n] | w_acc[i] = ∑_j r_j w_j[i]}`. -/
def agreementSize (w : Fin M → Vec F n) (r : Fin M → F) (wAcc : Vec F n) : Nat :=
  countFin (agreesAt w r wAcc)

/-- Number of coordinates where `w_acc` disagrees with `∑_j r_j w_j`. -/
def disagreementSize (w : Fin M → Vec F n) (r : Fin M → F) (wAcc : Vec F n) : Nat :=
  hammingDist wAcc (vLinComb r w)

theorem agreementSize_add_disagreementSize
    (w : Fin M → Vec F n) (r : Fin M → F) (wAcc : Vec F n) :
    agreementSize w r wAcc + disagreementSize w r wAcc = n := by
  have h := hammingDist_add_agreeCount wAcc (vLinComb r w)
  have hcongr : agreementSize w r wAcc = agreeCount wAcc (vLinComb r w) :=
    countFin_congr (fun _ => Iff.rfl)
  unfold disagreementSize
  omega

theorem agreementSize_le_of_disagreement_ge
    (w : Fin M → Vec F n) (r : Fin M → F) (wAcc : Vec F n) {k : Nat}
    (hk : k ≤ disagreementSize w r wAcc) :
    agreementSize w r wAcc ≤ n - k := by
  have h := agreementSize_add_disagreementSize w r wAcc
  omega

theorem disagreement_ge_of_agreementSize_le
    (w : Fin M → Vec F n) (r : Fin M → F) (wAcc : Vec F n) {k : Nat}
    (hk : k ≤ n) (hA : agreementSize w r wAcc ≤ n - k) :
    k ≤ disagreementSize w r wAcc := by
  have h := agreementSize_add_disagreementSize w r wAcc
  omega

/-- Predicate that a `t`-query tuple `Q : Fin t → Fin n` passes all `t` WARP spot-checks. -/
def passesSpotCheck (w : Fin M → Vec F n) (r : Fin M → F) (wAcc : Vec F n)
    {t : Nat} (Q : Fin t → Fin n) : Prop :=
  allInSet (agreesAt w r wAcc) Q

instance instDecidablePassesSpotCheck (w : Fin M → Vec F n) (r : Fin M → F)
    (wAcc : Vec F n) (t : Nat) :
    DecidablePred (passesSpotCheck w r wAcc (t := t)) :=
  instDecidableAllInSet (agreesAt w r wAcc)

/-- Exact number of query tuples `Q ∈ [n]^t` passing all `t` spot-checks. -/
def passingCount (w : Fin M → Vec F n) (r : Fin M → F) (wAcc : Vec F n) (t : Nat) : Nat :=
  countTuples n t (passesSpotCheck w r wAcc)

/-- Exact formula: `passingCount = |A|^t`. -/
theorem passingCount_eq_pow (w : Fin M → Vec F n) (r : Fin M → F) (wAcc : Vec F n) (t : Nat) :
    passingCount w r wAcc t = (agreementSize w r wAcc) ^ t :=
  countTuples_allInSet (agreesAt w r wAcc)

/-- **WARP Spot-Check Soundness Counting Theorem (`spot_check_soundness_count`):**
    If `|A| ≤ n - k` (equivalently `w_acc` disagrees with `∑ r_j w_j` on at least `k` positions),
    then the exact number of `t`-query tuples passing all `t` spot-checks satisfies:
    1. `passingCount w r wAcc t ≤ (n - k) ^ t`, and
    2. `passingCount w r wAcc t * n ^ t ≤ (n - k) ^ t * totalTuples n t`. -/
theorem spot_check_soundness_count
    (w : Fin M → Vec F n) (r : Fin M → F) (wAcc : Vec F n) (t k : Nat)
    (hA : agreementSize w r wAcc ≤ n - k) :
    passingCount w r wAcc t ≤ (n - k) ^ t ∧
    passingCount w r wAcc t * n ^ t ≤ (n - k) ^ t * totalTuples n t := by
  have hle : passingCount w r wAcc t ≤ (n - k) ^ t := by
    rw [passingCount_eq_pow]
    exact Nat.pow_le_pow_left hA t
  refine ⟨hle, ?_⟩
  rw [totalTuples_eq_pow]
  exact Nat.mul_le_mul_right (n ^ t) hle

/-- Corollary directly in terms of `k ≤ disagreementSize w r wAcc`. -/
theorem spot_check_soundness_of_disagreement
    (w : Fin M → Vec F n) (r : Fin M → F) (wAcc : Vec F n) (t k : Nat)
    (hk : k ≤ disagreementSize w r wAcc) :
    passingCount w r wAcc t ≤ (n - k) ^ t ∧
    passingCount w r wAcc t * n ^ t ≤ (n - k) ^ t * totalTuples n t :=
  spot_check_soundness_count w r wAcc t k
    (agreementSize_le_of_disagreement_ge w r wAcc hk)

/-- Contrapositive form: if strictly more than `(n - k)^t` query tuples pass all `t` checks,
    then `w_acc` disagrees with `∑ r_j w_j` on strictly fewer than `k` coordinates. -/
theorem spot_check_contrapositive
    (w : Fin M → Vec F n) (r : Fin M → F) (wAcc : Vec F n) (t k : Nat)
    (hpass : (n - k) ^ t < passingCount w r wAcc t) :
    disagreementSize w r wAcc < k := by
  by_cases hlt : disagreementSize w r wAcc < k
  · exact hlt
  · have hge : k ≤ disagreementSize w r wAcc := by omega
    have hbound := (spot_check_soundness_of_disagreement w r wAcc t k hge).1
    omega

/-- Lifting a concrete parameter inequality `(n - k)^t * target ≤ n^t` to an exact
    RBR soundness bound `passingCount * target ≤ totalTuples n t` whenever `Δ ≥ k`. -/
theorem spot_check_rbr_bound
    (w : Fin M → Vec F n) (r : Fin M → F) (wAcc : Vec F n) (t k target : Nat)
    (hk : k ≤ disagreementSize w r wAcc)
    (hparam : (n - k) ^ t * target ≤ n ^ t) :
    passingCount w r wAcc t * target ≤ totalTuples n t := by
  have hle : passingCount w r wAcc t ≤ (n - k) ^ t :=
    (spot_check_soundness_of_disagreement w r wAcc t k hk).1
  rw [totalTuples_eq_pow]
  exact Nat.le_trans (Nat.mul_le_mul_right target hle) hparam

end WarpSpotCheck

end WarpLean
