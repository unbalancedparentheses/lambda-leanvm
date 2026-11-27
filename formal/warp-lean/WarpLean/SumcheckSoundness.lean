import WarpLean.SpotCheck

/-!
# Univariate Root Counting & Exact Round-by-Round Multilinear Sumcheck Soundness

Pure Lean 4 core formalization (zero Mathlib / zero external dependencies) of:
1. Univariate polynomials `Poly F := List F` over an abstract `Field F` with Horner
   evaluation `evalPoly`, polynomial subtraction `polySub`, and Ruffini synthetic
   division `divLinear`.
2. **Exact Remainder Theorem (`evalPoly_divLinear`)** and **Root Counting Theorem
   (`poly_root_count_le`):** any nonzero polynomial of degree `≤ d` has at most `d` roots
   in any finite subset of `F` (enumerated by an injection `dom : Fin q → F`).
3. **Polynomial Agreement Bound (`poly_agree_count_le`):** two distinct polynomials of
   degree `≤ d` agree on at most `d` points in any finite subset of `F`.
4. **General Interactive Sumcheck Model (`SumcheckInstance`, `SumcheckProver`,
   `sumcheckAccepts`, `honestProver`)** covering degree-`≤ d` per-variable sumcheck
   over `μ` rounds (including `Keccak-WARP-v1`'s degree-2 shared-point sumcheck over `GF(2^256)`).
5. **Main Soundness Theorems:**
   - `sumcheck_completeness`: the honest prover always convinces the verifier.
   - `sumcheck_rbr_round_count`: at any round with a false claim `claim ≠ inst.trueSum`
     passing `s(0) + s(1) = claim`, at most `d` out of `q` challenges turn the false
     claim into a true claim in the next round.
   - `sumcheck_union_bound`: over `μ` rounds of degree `≤ d`, if `claim ≠ inst.trueSum`,
     at most `μ * d * q^(μ - 1)` challenge tuples in `F^μ` can fool the verifier.
   - `sumcheck_union_bound_mul`: division-free rational form
     `countChallenges * q ≤ μ * d * totalChallenges q μ`.
-/

namespace WarpLean

/-! ## 1. Auxiliary Ring & Field Lemmas -/

section FieldHelpers
variable {F : Type u} [CommRing F]

theorem neg_add (a b : F) :
    CommRing.neg (CommRing.add a b) = CommRing.add (CommRing.neg a) (CommRing.neg b) := by
  apply neg_eq_of_add_eq_zero
  rw [CommRing.add_assoc, ← CommRing.add_assoc b (CommRing.neg a) (CommRing.neg b),
      CommRing.add_comm b (CommRing.neg a), CommRing.add_assoc (CommRing.neg a) b (CommRing.neg b),
      add_right_neg, add_zero, add_right_neg]

theorem zero_sub (a : F) : CommRing.sub CommRing.zero a = CommRing.neg a := by
  rw [CommRing.sub_eq_add_neg, CommRing.zero_add]

theorem sub_zero (a : F) : CommRing.sub a CommRing.zero = a := by
  rw [CommRing.sub_eq_add_neg, neg_zero, add_zero]

theorem add_sub_cancel_left (r x : F) :
    CommRing.add r (CommRing.sub x r) = x := by
  rw [CommRing.sub_eq_add_neg, CommRing.add_comm x (CommRing.neg r),
      ← CommRing.add_assoc, add_right_neg, CommRing.zero_add]

theorem sub_add_sub (a b c d : F) :
    CommRing.add (CommRing.sub a b) (CommRing.sub c d) =
      CommRing.sub (CommRing.add a c) (CommRing.add b d) := by
  rw [CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg, neg_add]
  rw [CommRing.add_assoc, ← CommRing.add_assoc (CommRing.neg b) c,
      CommRing.add_comm (CommRing.neg b) c, CommRing.add_assoc c, ← CommRing.add_assoc]

theorem mul_sub (a b c : F) :
    CommRing.mul a (CommRing.sub b c) = CommRing.sub (CommRing.mul a b) (CommRing.mul a c) := by
  rw [CommRing.sub_eq_add_neg, CommRing.left_distrib, mul_neg, ← CommRing.sub_eq_add_neg]

theorem field_mul_ne_zero {K : Type u} [Field K] {a b : K}
    (ha : a ≠ CommRing.zero) (hb : b ≠ CommRing.zero) :
    CommRing.mul a b ≠ CommRing.zero := by
  intro h
  have h1 : CommRing.mul (Field.inv a) (CommRing.mul a b) =
      CommRing.mul (Field.inv a) CommRing.zero := congrArg _ h
  rw [← CommRing.mul_assoc, CommRing.mul_comm (Field.inv a) a,
      Field.mul_inv_cancel a ha, CommRing.one_mul, mul_zero] at h1
  exact hb h1

end FieldHelpers

/-! ## 2. Univariate Polynomials, Synthetic Division, and Root Counting -/

/-- Little-endian coefficient list representing `a_0 + a_1 X + ... + a_d X^d`. -/
abbrev Poly (F : Type u) := List F

section PolyAlgebra
variable {F : Type u} [CommRing F]

/-- Horner evaluation of a univariate polynomial `p` at `x`. -/
def evalPoly : Poly F → F → F
  | [], _ => CommRing.zero
  | a :: p, x => CommRing.add a (CommRing.mul x (evalPoly p x))

/-- All coefficients of `p` are zero (the zero polynomial). -/
def allZero : Poly F → Prop
  | [] => True
  | a :: p => a = CommRing.zero ∧ allZero p

theorem evalPoly_of_allZero {p : Poly F} (hz : allZero p) (x : F) :
    evalPoly p x = CommRing.zero := by
  induction p with
  | nil => rfl
  | cons a q ih =>
    simp only [evalPoly, hz.1, ih hz.2, mul_zero, CommRing.zero_add]

/-- Coefficient-wise polynomial subtraction `p - q`. -/
def polySub : Poly F → Poly F → Poly F
  | [], [] => []
  | a :: p, [] => a :: p
  | [], b :: q => CommRing.neg b :: polySub [] q
  | a :: p, b :: q => CommRing.sub a b :: polySub p q

theorem polySub_length (p q : Poly F) :
    (polySub p q).length = max p.length q.length := by
  induction p generalizing q with
  | nil =>
    induction q with
    | nil => rfl
    | cons b q ihq => simp [polySub, ihq]
  | cons a p ihp =>
    cases q with
    | nil => simp [polySub]
    | cons b q =>
      simp only [polySub, List.length_cons, ihp q]
      omega

theorem evalPoly_polySub (p q : Poly F) (x : F) :
    evalPoly (polySub p q) x = CommRing.sub (evalPoly p x) (evalPoly q x) := by
  induction p generalizing q with
  | nil =>
    induction q with
    | nil => simp [polySub, evalPoly, sub_self]
    | cons b q ihq =>
      simp only [polySub, evalPoly] at ihq ⊢
      rw [ihq, zero_sub, zero_sub, mul_neg, ← neg_add]
  | cons a p ihp =>
    cases q with
    | nil => simp [polySub, evalPoly, sub_zero]
    | cons b q =>
      simp only [polySub, evalPoly]
      rw [ihp q, mul_sub, sub_add_sub]

/-- Ruffini synthetic division of `p(X)` by `(X - r)`, satisfying
    `p(x) = p(r) + (x - r) * (divLinear p r)(x)` and `(divLinear p r).length = p.length - 1`. -/
def divLinear : Poly F → F → Poly F
  | [], _ => []
  | [_], _ => []
  | _ :: b :: q, r => evalPoly (b :: q) r :: divLinear (b :: q) r

theorem divLinear_length (p : Poly F) (r : F) :
    (divLinear p r).length = p.length - 1 := by
  match p with
  | [] => rfl
  | [_] => rfl
  | _ :: b :: q =>
    simp only [divLinear, List.length_cons]
    have ih := divLinear_length (b :: q) r
    simp only [List.length_cons] at ih
    omega

/-- **Exact Remainder Theorem (Ruffini's Rule):**
    `p(x) = p(r) + (x - r) * (divLinear p r)(x)` for all `x, r ∈ F`. -/
theorem evalPoly_divLinear (p : Poly F) (r x : F) :
    evalPoly p x =
      CommRing.add (evalPoly p r) (CommRing.mul (CommRing.sub x r) (evalPoly (divLinear p r) x)) := by
  match p with
  | [] => simp [evalPoly, divLinear, mul_zero, add_zero]
  | [a] => simp [evalPoly, divLinear, mul_zero, add_zero]
  | a :: b :: q =>
    have ih := evalPoly_divLinear (b :: q) r x
    let Qx := evalPoly (b :: q) x
    let Qr := evalPoly (b :: q) r
    let D := evalPoly (divLinear (b :: q) r) x
    change CommRing.add a (CommRing.mul x Qx) =
      CommRing.add (CommRing.add a (CommRing.mul r Qr))
        (CommRing.mul (CommRing.sub x r) (CommRing.add Qr (CommRing.mul x D)))
    rw [CommRing.left_distrib (CommRing.sub x r) Qr (CommRing.mul x D),
        ← CommRing.add_assoc (CommRing.add a (CommRing.mul r Qr)),
        CommRing.add_assoc a (CommRing.mul r Qr),
        ← right_distrib r (CommRing.sub x r) Qr,
        add_sub_cancel_left r x,
        CommRing.add_assoc a]
    congr 1
    have hswap : CommRing.mul (CommRing.sub x r) (CommRing.mul x D) =
        CommRing.mul x (CommRing.mul (CommRing.sub x r) D) := by
      rw [← CommRing.mul_assoc, CommRing.mul_comm (CommRing.sub x r) x, CommRing.mul_assoc]
    rw [hswap, ← CommRing.left_distrib x Qr]
    exact congrArg (CommRing.mul x) ih

/-- If `p(r) = 0` and `divLinear p r` is identically zero, then `p` is identically zero.
    Contrapositively, dividing a nonzero polynomial by `(X - r)` at a root preserves nonzeroness. -/
theorem allZero_of_divLinear_allZero (p : Poly F) (r : F)
    (hdiv : allZero (divLinear p r)) (hroot : evalPoly p r = CommRing.zero) :
    allZero p := by
  match p with
  | [] => trivial
  | [a] =>
    simp only [evalPoly, mul_zero, add_zero] at hroot
    exact ⟨hroot, trivial⟩
  | a :: b :: q =>
    simp only [divLinear, allZero] at hdiv
    have hbq : allZero (b :: q) := allZero_of_divLinear_allZero (b :: q) r hdiv.2 hdiv.1
    change CommRing.add a (CommRing.mul r (evalPoly (b :: q) r)) = CommRing.zero at hroot
    rw [hdiv.1, mul_zero, add_zero] at hroot
    exact ⟨hroot, hbq⟩

end PolyAlgebra

/-! ## 3. Root Counting over Finite Subsets of a Field -/

/-- Exact count of a singleton predicate `fun i => i = i₀` on `Fin q` is `1`. -/
theorem countFin_eq_singleton {q : Nat} (i₀ : Fin q) :
    countFin (fun i : Fin q => i = i₀) = 1 := by
  induction q with
  | zero => exact Fin.elim0 i₀
  | succ q ih =>
    simp only [countFin]
    by_cases hlt : i₀.val < q
    · let j₀ : Fin q := ⟨i₀.val, hlt⟩
      have hcast : j₀.castSucc = i₀ := Fin.ext rfl
      have hne : Fin.last q ≠ i₀ := by
        intro h
        have hv := congrArg Fin.val h
        simp [Fin.last] at hv
        omega
      have hpre : countFin (fun i : Fin q => i.castSucc = i₀) =
          countFin (fun i : Fin q => i = j₀) := by
        apply countFin_congr
        intro i
        constructor
        · intro hi
          have hv : i.castSucc.val = i₀.val := congrArg (fun k : Fin (q + 1) => k.val) hi
          exact Fin.ext hv
        · intro hi; subst hi; exact hcast
      rw [hpre, ih j₀, if_neg hne]
    · have hlast : Fin.last q = i₀ := Fin.ext (by have := i₀.isLt; simp [Fin.last]; omega)
      have hzero : countFin (fun i : Fin q => i.castSucc = i₀) = 0 := by
        rw [countFin_eq_zero_iff]
        intro i hi
        have hv := congrArg Fin.val hi
        simp [Fin.castSucc] at hv
        have := i.isLt
        omega
      rw [hzero, if_pos hlast]

/-- **Root Counting Theorem (`poly_root_count_le`):**
    Any nonzero polynomial `p` over a field `F` of degree `≤ d` (`p.length ≤ d + 1`)
    has at most `d` roots in any finite subset of `F` enumerated by an injection `dom : Fin q → F`. -/
theorem poly_root_count_le {F : Type u} [Field F] [DecidableEq F] {q : Nat}
    (dom : Fin q → F) (hinj : ∀ i j, dom i = dom j → i = j) :
    ∀ (d : Nat) (p : Poly F), p.length ≤ d + 1 → ¬ allZero p →
      countFin (fun i : Fin q => evalPoly p (dom i) = CommRing.zero) ≤ d
  | 0, p, hlen, hnz => by
    match p with
    | [] => exact False.elim (hnz trivial)
    | [a] =>
      have ha : a ≠ CommRing.zero := fun h => hnz ⟨h, trivial⟩
      have h0 : countFin (fun i : Fin q => evalPoly [a] (dom i) = CommRing.zero) = 0 := by
        rw [countFin_eq_zero_iff]
        intro i hi
        simp only [evalPoly, mul_zero, add_zero] at hi
        exact ha hi
      omega
    | _ :: _ :: _ =>
      simp only [List.length_cons] at hlen
      omega
  | d + 1, p, hlen, hnz => by
    by_cases hex : ∃ i₀ : Fin q, evalPoly p (dom i₀) = CommRing.zero
    · obtain ⟨i₀, hi₀⟩ := hex
      let r := dom i₀
      let p' := divLinear p r
      have hlen' : p'.length ≤ d + 1 := by
        simp only [p', divLinear_length]
        omega
      have hnz' : ¬ allZero p' := fun hz => hnz (allZero_of_divLinear_allZero p r hz hi₀)
      have hih : countFin (fun i : Fin q => evalPoly p' (dom i) = CommRing.zero) ≤ d :=
        poly_root_count_le dom hinj d p' hlen' hnz'
      have hmono :
          countFin (fun i : Fin q => evalPoly p (dom i) = CommRing.zero) ≤
          countFin (fun i : Fin q => i = i₀ ∨ evalPoly p' (dom i) = CommRing.zero) := by
        apply countFin_mono
        intro i hi
        by_cases heq : i = i₀
        · exact Or.inl heq
        · right
          have hdom_ne : dom i ≠ r := fun h => heq (hinj i i₀ h)
          have hsub_ne : CommRing.sub (dom i) r ≠ CommRing.zero :=
            (sub_ne_zero_iff (dom i) r).mpr hdom_ne
          have hrem := evalPoly_divLinear p r (dom i)
          rw [hi, hi₀, CommRing.zero_add] at hrem
          by_cases hzero : evalPoly p' (dom i) = CommRing.zero
          · exact hzero
          · exact False.elim (field_mul_ne_zero hsub_ne hzero hrem.symm)
      have hunion := countFin_union_le
        (fun i : Fin q => i = i₀)
        (fun i : Fin q => evalPoly p' (dom i) = CommRing.zero)
      have hsing := countFin_eq_singleton i₀
      omega
    · have h0 : countFin (fun i : Fin q => evalPoly p (dom i) = CommRing.zero) = 0 := by
        rw [countFin_eq_zero_iff]
        intro i hi
        exact hex ⟨i, hi⟩
      omega

/-- **Polynomial Agreement Bound (`poly_agree_count_le`):**
    If two polynomials `p, g` of degree `≤ d` differ at some point `x₀ ∈ F`
    (equivalently `¬ allZero (polySub p g)`), they agree on at most `d` points of `dom`. -/
theorem poly_agree_count_le {F : Type u} [Field F] [DecidableEq F] {q d : Nat}
    (dom : Fin q → F) (hinj : ∀ i j, dom i = dom j → i = j)
    (p g : Poly F) (hp : p.length ≤ d + 1) (hg : g.length ≤ d + 1)
    (hne : ∃ x₀ : F, evalPoly p x₀ ≠ evalPoly g x₀) :
    countFin (fun i : Fin q => evalPoly p (dom i) = evalPoly g (dom i)) ≤ d := by
  let diff := polySub p g
  have hlen : diff.length ≤ d + 1 := by
    simp only [diff, polySub_length]
    omega
  have hnz : ¬ allZero diff := by
    intro hz
    obtain ⟨x₀, hx₀⟩ := hne
    have hev := evalPoly_of_allZero hz x₀
    rw [evalPoly_polySub] at hev
    exact hx₀ ((sub_eq_zero_iff (evalPoly p x₀) (evalPoly g x₀)).mp hev)
  have hcongr :
      countFin (fun i : Fin q => evalPoly p (dom i) = evalPoly g (dom i)) =
      countFin (fun i : Fin q => evalPoly diff (dom i) = CommRing.zero) := by
    apply countFin_congr
    intro i
    rw [evalPoly_polySub, sub_eq_zero_iff]
  rw [hcongr]
  exact poly_root_count_le dom hinj d diff hlen hnz

/-! ## 4. Challenge Tuple Counting (MSB-First / Round-Order) -/

/-- Prepend a head element `a` to a `μ`-tuple `f : Fin μ → α`. -/
def consFin {α : Type u} {μ : Nat} (a : α) (f : Fin μ → α) : Fin (μ + 1) → α
  | ⟨0, _⟩ => a
  | ⟨k + 1, hk⟩ => f ⟨k, Nat.lt_of_succ_lt_succ hk⟩

/-- Drop the head element of a `(μ + 1)`-tuple. -/
def tailFin {α : Type u} {μ : Nat} (f : Fin (μ + 1) → α) : Fin μ → α :=
  fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩

theorem consFin_zero {α : Type u} {μ : Nat} (a : α) (f : Fin μ → α) :
    consFin a f ⟨0, Nat.zero_lt_succ μ⟩ = a := rfl

theorem tailFin_consFin {α : Type u} {μ : Nat} (a : α) (f : Fin μ → α) :
    tailFin (consFin a f) = f := by
  funext i; rfl

/-- Exact count of `μ`-round challenge tuples `Q : Fin μ → Fin q` satisfying `P`,
    peeling round-by-round from round `0` to round `μ - 1`. -/
def countChallenges (q : Nat) : (μ : Nat) → (P : (Fin μ → Fin q) → Prop) → [DecidablePred P] → Nat
  | 0, P, _ => if P (fun i => Fin.elim0 i) then 1 else 0
  | μ + 1, P, _ =>
    sumFin q (fun x : Fin q =>
      countChallenges q μ (fun rest : Fin μ → Fin q => P (consFin x rest)))

/-- Total number of `μ`-round challenge tuples in `(Fin q)^μ`. -/
def totalChallenges (q μ : Nat) : Nat :=
  countChallenges q μ (fun _ => True)

theorem countChallenges_congr {q μ : Nat} {P Q : (Fin μ → Fin q) → Prop}
    [DecidablePred P] [DecidablePred Q] (h : ∀ r, P r ↔ Q r) :
    countChallenges q μ P = countChallenges q μ Q := by
  induction μ with
  | zero =>
    simp only [countChallenges]
    by_cases hp : P (fun i => Fin.elim0 i)
    · rw [if_pos hp, if_pos ((h _).mp hp)]
    · rw [if_neg hp, if_neg (fun hq => hp ((h _).mpr hq))]
  | succ μ ih =>
    simp only [countChallenges]
    apply sumFin_congr
    intro x
    exact ih (fun rest => h (consFin x rest))

theorem countChallenges_false (q μ : Nat) :
    countChallenges q μ (fun _ => False) = 0 := by
  induction μ with
  | zero => rfl
  | succ μ ih =>
    simp only [countChallenges]
    have h : sumFin q (fun _ : Fin q => countChallenges q μ (fun _ => False)) =
        sumFin q (fun _ : Fin q => 0) := sumFin_congr (fun _ => ih)
    rw [h, sumFin_const, Nat.mul_zero]

theorem totalChallenges_eq_pow (q μ : Nat) : totalChallenges q μ = q ^ μ := by
  unfold totalChallenges
  induction μ with
  | zero => rfl
  | succ μ ih =>
    simp only [countChallenges]
    have h : sumFin q (fun _ : Fin q => countChallenges q μ (fun _ => True)) =
        sumFin q (fun _ : Fin q => q ^ μ) := sumFin_congr (fun _ => ih)
    rw [h, sumFin_const, Nat.pow_succ, Nat.mul_comm]

theorem countChallenges_le_pow {q μ : Nat} (P : (Fin μ → Fin q) → Prop) [DecidablePred P] :
    countChallenges q μ P ≤ q ^ μ := by
  induction μ with
  | zero =>
    simp only [countChallenges, Nat.pow_zero]
    split <;> omega
  | succ μ ih =>
    simp only [countChallenges]
    have hle : sumFin q (fun x : Fin q => countChallenges q μ (fun rest => P (consFin x rest))) ≤
        sumFin q (fun _ : Fin q => q ^ μ) :=
      sumFin_le_sumFin (fun x => ih (fun rest => P (consFin x rest)))
    rw [sumFin_const, Nat.mul_comm, ← Nat.pow_succ] at hle
    exact hle

/-! ## 5. Exact Round-by-Round Multilinear Sumcheck Soundness -/

/-- A `μ`-round low-degree sumcheck instance over `F` with per-variable degree bound `d`.
    At round `0`, `trueRoundPoly` is `h_1(X) = ∑_{b ∈ {0,1}^{μ-1}} g(X, b)` (length `≤ d + 1`),
    and `next x` is the `(μ - 1)`-variable instance `g(x, X_2, ..., X_μ)`. -/
inductive SumcheckInstance (F : Type u) (d : Nat) : Nat → Type u where
  | base (trueVal : F) : SumcheckInstance F d 0
  | step {μ : Nat}
      (trueRoundPoly : Poly F)
      (deg_le : trueRoundPoly.length ≤ d + 1)
      (next : F → SumcheckInstance F d μ) :
      SumcheckInstance F d (μ + 1)

/-- True hypercube sum `∑_{b ∈ {0,1}^μ} g(b)` of a `SumcheckInstance`. -/
def SumcheckInstance.trueSum {F : Type u} [CommRing F] {d : Nat} :
    {μ : Nat} → SumcheckInstance F d μ → F
  | 0, .base v => v
  | _ + 1, .step p _ _ => CommRing.add (evalPoly p CommRing.zero) (evalPoly p CommRing.one)

/-- Sumcheck consistency invariant: at every round and every challenge `x : F`,
    `evalPoly trueRoundPoly x = (next x).trueSum`. -/
def SumcheckInstance.Valid {F : Type u} [CommRing F] {d : Nat} :
    {μ : Nat} → SumcheckInstance F d μ → Prop
  | 0, .base _ => True
  | _ + 1, .step p _ next =>
    (∀ x : F, evalPoly p x = (next x).trueSum) ∧ ∀ x : F, (next x).Valid

/-- An adaptive (potentially malicious) `μ`-round sumcheck prover strategy sending
    degree-`≤ d` univariate polynomials at each round. -/
inductive SumcheckProver (F : Type u) (d : Nat) : Nat → Type u where
  | base : SumcheckProver F d 0
  | step {μ : Nat}
      (msg : Poly F)
      (msg_deg_le : msg.length ≤ d + 1)
      (nextProver : F → SumcheckProver F d μ) :
      SumcheckProver F d (μ + 1)

/-- The honest sumcheck prover sending `trueRoundPoly` at every round. -/
def honestProver {F : Type u} {d : Nat} :
    {μ : Nat} → SumcheckInstance F d μ → SumcheckProver F d μ
  | 0, .base _ => .base
  | _ + 1, .step p hdeg next => .step p hdeg (fun x => honestProver (next x))

/-- Verifier acceptance predicate for a `μ`-round sumcheck transcript with challenges `r : Fin μ → F`. -/
def sumcheckAccepts {F : Type u} [CommRing F] {d : Nat} :
    {μ : Nat} → SumcheckInstance F d μ → SumcheckProver F d μ → F → (Fin μ → F) → Prop
  | 0, .base v, .base, claim, _ => claim = v
  | _ + 1, .step _ _ next, .step s _ nextP, claim, r =>
    CommRing.add (evalPoly s CommRing.zero) (evalPoly s CommRing.one) = claim ∧
    sumcheckAccepts (next (r ⟨0, Nat.zero_lt_succ _⟩))
      (nextP (r ⟨0, Nat.zero_lt_succ _⟩))
      (evalPoly s (r ⟨0, Nat.zero_lt_succ _⟩))
      (tailFin r)

instance instDecidableSumcheckAccepts {F : Type u} [CommRing F] [DecidableEq F] {d : Nat} :
    {μ : Nat} → (inst : SumcheckInstance F d μ) → (P : SumcheckProver F d μ) →
    (claim : F) → (r : Fin μ → F) → Decidable (sumcheckAccepts inst P claim r)
  | 0, .base v, .base, claim, _ => inferInstanceAs (Decidable (claim = v))
  | _ + 1, .step _ _ next, .step s _ nextP, claim, r =>
    letI := instDecidableSumcheckAccepts
      (next (r ⟨0, Nat.zero_lt_succ _⟩))
      (nextP (r ⟨0, Nat.zero_lt_succ _⟩))
      (evalPoly s (r ⟨0, Nat.zero_lt_succ _⟩))
      (tailFin r)
    inferInstanceAs (Decidable (
      CommRing.add (evalPoly s CommRing.zero) (evalPoly s CommRing.one) = claim ∧
      sumcheckAccepts (next (r ⟨0, Nat.zero_lt_succ _⟩))
        (nextP (r ⟨0, Nat.zero_lt_succ _⟩))
        (evalPoly s (r ⟨0, Nat.zero_lt_succ _⟩))
        (tailFin r)))

/-- **Sumcheck Completeness:** the honest prover convinces the verifier on every challenge tuple. -/
theorem sumcheck_completeness {F : Type u} [CommRing F] {d : Nat} :
    {μ : Nat} → (inst : SumcheckInstance F d μ) → inst.Valid → (r : Fin μ → F) →
    sumcheckAccepts inst (honestProver inst) inst.trueSum r
  | 0, .base _, _, _ => rfl
  | _ + 1, .step _ _ next, hv, r => by
    obtain ⟨hcons, hvalid⟩ := hv
    refine ⟨rfl, ?_⟩
    rw [hcons (r ⟨0, Nat.zero_lt_succ _⟩)]
    exact sumcheck_completeness (next (r ⟨0, Nat.zero_lt_succ _⟩))
      (hvalid (r ⟨0, Nat.zero_lt_succ _⟩)) (tailFin r)

/-- **Round-by-Round Sumcheck Soundness (`sumcheck_rbr_round_count`):**
    If `claim ≠ inst.trueSum` and the prover sends a degree-`≤ d` polynomial `s` passing
    `s(0) + s(1) = claim`, then the number of challenges `x ∈ dom` where `s(x)` accidentally
    equals the true next-round sum `(next x).trueSum` is at most `d`. -/
theorem sumcheck_rbr_round_count {F : Type u} [Field F] [DecidableEq F] {q d μ : Nat}
    (dom : Fin q → F) (hinj : ∀ i j, dom i = dom j → i = j)
    (p : Poly F) (hp : p.length ≤ d + 1)
    (next : F → SumcheckInstance F d μ)
    (hcons : ∀ x : F, evalPoly p x = (next x).trueSum)
    (s : Poly F) (hs : s.length ≤ d + 1)
    (claim : F)
    (hfalse : claim ≠ CommRing.add (evalPoly p CommRing.zero) (evalPoly p CommRing.one))
    (hcheck : CommRing.add (evalPoly s CommRing.zero) (evalPoly s CommRing.one) = claim) :
    countFin (fun i : Fin q => evalPoly s (dom i) = (next (dom i)).trueSum) ≤ d := by
  have hne : ∃ x₀ : F, evalPoly s x₀ ≠ evalPoly p x₀ := by
    by_cases h0 : evalPoly s CommRing.zero = evalPoly p CommRing.zero
    · refine ⟨CommRing.one, ?_⟩
      intro h1
      apply hfalse
      rw [← hcheck, h0, h1]
    · exact ⟨CommRing.zero, h0⟩
  have hcongr :
      countFin (fun i : Fin q => evalPoly s (dom i) = (next (dom i)).trueSum) =
      countFin (fun i : Fin q => evalPoly s (dom i) = evalPoly p (dom i)) :=
    countFin_congr (fun i => by rw [hcons (dom i)])
  rw [hcongr]
  exact poly_agree_count_le dom hinj s p hs hp hne

/-- Helper bound for splitting `sumFin q f` along a decidable bad set `Bad : Fin q → Prop`. -/
theorem sumFin_split_bound {q : Nat} (Bad : Fin q → Prop) [DecidablePred Bad]
    (f : Fin q → Nat) (hi lo : Nat)
    (hBad : ∀ i, Bad i → f i ≤ hi)
    (hGood : ∀ i, ¬ Bad i → f i ≤ lo) :
    sumFin q f ≤ countFin Bad * hi + q * lo := by
  have hle : sumFin q f ≤ sumFin q (fun i => (if Bad i then hi else 0) + lo) := by
    apply sumFin_le_sumFin
    intro i
    by_cases hb : Bad i
    · rw [if_pos hb]; have := hBad i hb; omega
    · rw [if_neg hb]; have := hGood i hb; omega
  have hsplit : ∀ (m : Nat) (g₁ g₂ : Fin m → Nat),
      sumFin m (fun i => g₁ i + g₂ i) = sumFin m g₁ + sumFin m g₂ := by
    intro m g₁ g₂
    induction m with
    | zero => rfl
    | succ m ih =>
      simp only [sumFin, ih]
      omega
  rw [hsplit, sumFin_indicator_mul, sumFin_const] at hle
  exact hle

/-- **Exact `μ`-Round Sumcheck Union Bound (`sumcheck_union_bound`):**
    If `claim ≠ inst.trueSum`, then for ANY adaptive prover strategy `P` sending degree-`≤ d`
    polynomials, the exact number of challenge tuples `(r_1, ..., r_μ) ∈ dom^μ` that fool
    the verifier is at most `μ * d * q^(μ - 1)`. -/
theorem sumcheck_union_bound {F : Type u} [Field F] [DecidableEq F] {q d : Nat}
    (dom : Fin q → F) (hinj : ∀ i j, dom i = dom j → i = j) :
    {μ : Nat} → (inst : SumcheckInstance F d μ) → inst.Valid → (P : SumcheckProver F d μ) →
    (claim : F) → (hfalse : claim ≠ inst.trueSum) →
    countChallenges q μ (fun Q => sumcheckAccepts inst P claim (fun s => dom (Q s))) ≤
      μ * d * q ^ (μ - 1)
  | 0, .base v, _, .base, claim, hfalse => by
    simp only [countChallenges, sumcheckAccepts, SumcheckInstance.trueSum] at hfalse ⊢
    simp [hfalse]
  | μ + 1, .step p hp next, hv, .step s hs nextP, claim, hfalse => by
    obtain ⟨hcons, hvalid⟩ := hv
    by_cases hcheck : CommRing.add (evalPoly s CommRing.zero) (evalPoly s CommRing.one) = claim
    · simp only [countChallenges]
      have hrew :
          sumFin q (fun x : Fin q =>
            countChallenges q μ (fun rest =>
              sumcheckAccepts (.step p hp next) (.step s hs nextP) claim
                (fun i => dom (consFin x rest i)))) =
          sumFin q (fun x : Fin q =>
            countChallenges q μ (fun rest =>
              sumcheckAccepts (next (dom x)) (nextP (dom x)) (evalPoly s (dom x))
                (fun i => dom (rest i)))) := by
        apply sumFin_congr
        intro x
        apply countChallenges_congr
        intro rest
        simp only [sumcheckAccepts, consFin_zero]
        have htail : tailFin (fun i : Fin (μ + 1) => dom (consFin x rest i)) =
            (fun i : Fin μ => dom (rest i)) := rfl
        rw [htail]
        exact ⟨fun h => h.2, fun h => ⟨hcheck, h⟩⟩
      rw [hrew]
      let Bad : Fin q → Prop := fun x => evalPoly s (dom x) = (next (dom x)).trueSum
      have hBadCount : countFin Bad ≤ d :=
        sumcheck_rbr_round_count dom hinj p hp next hcons s hs claim hfalse hcheck
      cases μ with
      | zero =>
        have hsplit := sumFin_split_bound Bad
          (fun x => countChallenges q 0 (fun rest =>
            sumcheckAccepts (next (dom x)) (nextP (dom x)) (evalPoly s (dom x))
              (fun i => dom (rest i))))
          1 0
          (fun x _ => by simpa [Nat.pow_zero] using countChallenges_le_pow (q := q) (μ := 0) _)
          (fun x hnb => by
            have hih := sumcheck_union_bound dom hinj (next (dom x)) (hvalid (dom x))
              (nextP (dom x)) (evalPoly s (dom x)) hnb
            simpa using hih)
        simp only [Nat.mul_one, Nat.mul_zero, Nat.add_zero, Nat.sub_self, Nat.pow_zero] at hsplit ⊢
        rw [Nat.one_mul]
        exact Nat.le_trans hsplit hBadCount
      | succ m =>
        have hsplit := sumFin_split_bound Bad
          (fun x => countChallenges q (m + 1) (fun rest =>
            sumcheckAccepts (next (dom x)) (nextP (dom x)) (evalPoly s (dom x))
              (fun i => dom (rest i))))
          (q ^ (m + 1)) ((m + 1) * d * q ^ m)
          (fun x _ => countChallenges_le_pow _)
          (fun x hnb => by
            have hih := sumcheck_union_bound dom hinj (next (dom x)) (hvalid (dom x))
              (nextP (dom x)) (evalPoly s (dom x)) hnb
            simpa using hih)
        have h1 : countFin Bad * q ^ (m + 1) ≤ d * q ^ (m + 1) :=
          Nat.mul_le_mul_right _ hBadCount
        have h2 : q * ((m + 1) * d * q ^ m) = (m + 1) * d * q ^ (m + 1) := by
          rw [Nat.pow_succ, Nat.mul_comm (q ^ m) q, ← Nat.mul_assoc,
              Nat.mul_comm q ((m + 1) * d), Nat.mul_assoc]
        have h3 : d * q ^ (m + 1) + (m + 1) * d * q ^ (m + 1) = (m + 2) * d * q ^ (m + 1) := by
          rw [← Nat.add_mul, Nat.add_comm d ((m + 1) * d), ← Nat.succ_mul]
        have hsub : (m + 1 + 1) - 1 = m + 1 := rfl
        rw [hsub]
        calc
          _ ≤ countFin Bad * q ^ (m + 1) + q * ((m + 1) * d * q ^ m) := hsplit
          _ ≤ d * q ^ (m + 1) + (m + 1) * d * q ^ (m + 1) := by rw [h2]; exact Nat.add_le_add_right h1 _
          _ = (m + 2) * d * q ^ (m + 1) := h3
    · have hzero : countChallenges q (μ + 1)
          (fun Q => sumcheckAccepts (.step p hp next) (.step s hs nextP) claim
            (fun i => dom (Q i))) = 0 := by
        rw [countChallenges_congr (Q := fun _ => False) (fun Q => by
          simp only [sumcheckAccepts]
          exact ⟨fun h => hcheck h.1, fun h => False.elim h⟩)]
        exact countChallenges_false q (μ + 1)
      rw [hzero]
      exact Nat.zero_le _

/-- **Division-Free Rational Sumcheck RBR Soundness Bound (`sumcheck_union_bound_mul`):**
    For all `μ ≥ 0`, `countChallenges * q ≤ μ * d * totalChallenges q μ`
    (i.e. soundness error `≤ μ * d / q`). -/
theorem sumcheck_union_bound_mul {F : Type u} [Field F] [DecidableEq F] {q d μ : Nat}
    (dom : Fin q → F) (hinj : ∀ i j, dom i = dom j → i = j)
    (inst : SumcheckInstance F d μ) (hvalid : inst.Valid) (P : SumcheckProver F d μ)
    (claim : F) (hfalse : claim ≠ inst.trueSum) :
    countChallenges q μ (fun Q => sumcheckAccepts inst P claim (fun s => dom (Q s))) * q ≤
      μ * d * totalChallenges q μ := by
  have h := sumcheck_union_bound dom hinj inst hvalid P claim hfalse
  rw [totalChallenges_eq_pow]
  cases μ with
  | zero =>
    simp only [Nat.zero_mul, Nat.le_zero] at h ⊢
    rw [h, Nat.zero_mul]
  | succ m =>
    have hmul := Nat.mul_le_mul_right q h
    simpa [Nat.pow_succ, Nat.mul_assoc] using hmul

end WarpLean
