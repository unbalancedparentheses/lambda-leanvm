/-!
# Linear Codes, Hamming Geometry, and Erasure Recovery for WARP (`ePrint 2025/753`)

Pure Lean 4 core formalization (zero external dependencies) of:
1. Abstract `CommRing`, `Field`, and `CharTwo` typeclasses (with concrete `GF2` instance).
2. Finite-domain counting (`countFin`, `sumFin`) over `Fin n`.
3. Vector spaces `Vec F n`, finite linear combinations `vLinComb`, Hamming weight/distance,
   agreement count, and erasure masks `ErasureMask n`.
4. Linear codes `LinearCode F n` with minimum Hamming distance `d`.
5. Core theorems:
   - `linear_combination_mem`: linear combinations of codewords are codewords.
   - `unique_erasure_recovery`: two codewords agreeing outside `< d` erasures are equal.
   - `unique_decoding_radius`: at most one codeword lies within Hamming distance `< d / 2`.
   - `hamming_triangle_ineq`: triangle inequality for Hamming distance.
   - `disagreement_lower_bound` (and relative/subset variants): exact distance and agreement
     bounds for vectors far from a linear code.
-/

namespace WarpLean

/-! ## 1. Abstract Algebraic Structures (`CommRing`, `Field`, `CharTwo`) -/

/-- Commutative ring with unity, self-contained in Lean 4 core. -/
class CommRing (F : Type u) where
  zero : F
  one : F
  add : F → F → F
  neg : F → F
  mul : F → F → F
  sub : F → F → F := fun a b => add a (neg b)
  add_assoc : ∀ a b c : F, add (add a b) c = add a (add b c)
  add_comm : ∀ a b : F, add a b = add b a
  zero_add : ∀ a : F, add zero a = a
  add_left_neg : ∀ a : F, add (neg a) a = zero
  mul_assoc : ∀ a b c : F, mul (mul a b) c = mul a (mul b c)
  mul_comm : ∀ a b : F, mul a b = mul b a
  one_mul : ∀ a : F, mul one a = a
  left_distrib : ∀ a b c : F, mul a (add b c) = add (mul a b) (mul a c)
  sub_eq_add_neg : ∀ a b : F, sub a b = add a (neg b) := by intros; rfl

/-- Field extending `CommRing` with multiplicative inverses for nonzero elements. -/
class Field (F : Type u) extends CommRing F where
  inv : F → F
  one_ne_zero : one ≠ zero
  mul_inv_cancel : ∀ a : F, a ≠ zero → mul a (inv a) = one

/-- Characteristic-2 commutative ring (`a + a = 0`), capturing binary fields
    such as `Keccak-WARP-v1`'s `GF(2^64) ⊂ GF(2^256)` tower. -/
class CharTwo (F : Type u) [CommRing F] : Prop where
  add_self : ∀ a : F, CommRing.add a a = CommRing.zero

section RingLemmas
variable {F : Type u} [CommRing F]

theorem add_zero (a : F) : CommRing.add a CommRing.zero = a := by
  rw [CommRing.add_comm, CommRing.zero_add]

theorem add_right_neg (a : F) : CommRing.add a (CommRing.neg a) = CommRing.zero := by
  rw [CommRing.add_comm, CommRing.add_left_neg]

theorem mul_one (a : F) : CommRing.mul a CommRing.one = a := by
  rw [CommRing.mul_comm, CommRing.one_mul]

theorem right_distrib (a b c : F) :
    CommRing.mul (CommRing.add a b) c = CommRing.add (CommRing.mul a c) (CommRing.mul b c) := by
  rw [CommRing.mul_comm, CommRing.left_distrib, CommRing.mul_comm c a, CommRing.mul_comm c b]

theorem add_left_cancel {a b c : F} (h : CommRing.add a b = CommRing.add a c) : b = c := by
  have h1 : CommRing.add (CommRing.neg a) (CommRing.add a b) =
      CommRing.add (CommRing.neg a) (CommRing.add a c) := congrArg _ h
  rw [← CommRing.add_assoc, ← CommRing.add_assoc, CommRing.add_left_neg,
      CommRing.zero_add, CommRing.zero_add] at h1
  exact h1

theorem mul_zero (a : F) : CommRing.mul a CommRing.zero = CommRing.zero := by
  have h : CommRing.add (CommRing.mul a CommRing.zero) (CommRing.mul a CommRing.zero) =
      CommRing.add (CommRing.mul a CommRing.zero) CommRing.zero := by
    rw [← CommRing.left_distrib, add_zero, add_zero]
  exact add_left_cancel h

theorem zero_mul (a : F) : CommRing.mul CommRing.zero a = CommRing.zero := by
  rw [CommRing.mul_comm, mul_zero]

theorem neg_eq_of_add_eq_zero {a b : F} (h : CommRing.add a b = CommRing.zero) :
    CommRing.neg a = b := by
  apply add_left_cancel (a := a)
  rw [add_right_neg, h]

theorem neg_zero : CommRing.neg (CommRing.zero : F) = CommRing.zero :=
  neg_eq_of_add_eq_zero (CommRing.zero_add _)

theorem neg_neg (a : F) : CommRing.neg (CommRing.neg a) = a :=
  neg_eq_of_add_eq_zero (CommRing.add_left_neg a)

theorem mul_neg (a b : F) : CommRing.mul a (CommRing.neg b) = CommRing.neg (CommRing.mul a b) := by
  symm
  apply neg_eq_of_add_eq_zero
  rw [← CommRing.left_distrib, add_right_neg, mul_zero]

theorem neg_mul (a b : F) : CommRing.mul (CommRing.neg a) b = CommRing.neg (CommRing.mul a b) := by
  rw [CommRing.mul_comm, mul_neg, CommRing.mul_comm]

theorem neg_one_mul (a : F) : CommRing.mul (CommRing.neg CommRing.one) a = CommRing.neg a := by
  rw [neg_mul, CommRing.one_mul]

theorem sub_self (a : F) : CommRing.sub a a = CommRing.zero := by
  rw [CommRing.sub_eq_add_neg, add_right_neg]

theorem sub_eq_zero_iff (a b : F) : CommRing.sub a b = CommRing.zero ↔ a = b := by
  constructor
  · intro h
    rw [CommRing.sub_eq_add_neg] at h
    have h1 : CommRing.add (CommRing.add a (CommRing.neg b)) b =
        CommRing.add CommRing.zero b := congrArg (fun x => CommRing.add x b) h
    rw [CommRing.add_assoc, CommRing.add_left_neg, add_zero, CommRing.zero_add] at h1
    exact h1
  · intro h
    subst h
    exact sub_self a

theorem sub_ne_zero_iff (a b : F) : CommRing.sub a b ≠ CommRing.zero ↔ a ≠ b :=
  not_congr (sub_eq_zero_iff a b)

theorem charTwo_neg_eq_self [CharTwo F] (a : F) : CommRing.neg a = a :=
  neg_eq_of_add_eq_zero (CharTwo.add_self a)

theorem charTwo_sub_eq_add [CharTwo F] (a b : F) :
    CommRing.sub a b = CommRing.add a b := by
  rw [CommRing.sub_eq_add_neg, charTwo_neg_eq_self]

end RingLemmas

/-- Concrete finite field `GF(2)` witnessing consistency of `Field` and `CharTwo`. -/
abbrev GF2 := Bool

instance : CommRing GF2 where
  zero := false
  one := true
  add := xor
  neg := id
  mul := and
  sub := xor
  add_assoc := by decide
  add_comm := by decide
  zero_add := by decide
  add_left_neg := by decide
  mul_assoc := by decide
  mul_comm := by decide
  one_mul := by decide
  left_distrib := by decide
  sub_eq_add_neg := by decide

instance : Field GF2 where
  inv := id
  one_ne_zero := by decide
  mul_inv_cancel := by decide

instance : CharTwo GF2 where
  add_self := by decide

/-! ## 2. Finite Counting & Summation over `Fin n` -/

/-- Exact natural-number sum over `Fin n`. -/
def sumFin : (n : Nat) → (Fin n → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => sumFin n (fun i => f i.castSucc) + f (Fin.last n)

/-- Exact count of indices `i : Fin n` satisfying a decidable predicate `P`. -/
def countFin : {n : Nat} → (P : Fin n → Prop) → [DecidablePred P] → Nat
  | 0, _, _ => 0
  | n + 1, P, _ =>
    countFin (fun i : Fin n => P i.castSucc) + (if P (Fin.last n) then 1 else 0)

theorem sumFin_congr {n : Nat} {f g : Fin n → Nat} (h : ∀ i, f i = g i) :
    sumFin n f = sumFin n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFin]
    rw [ih (fun i => h i.castSucc), h (Fin.last n)]

theorem sumFin_const (n c : Nat) : sumFin n (fun _ => c) = n * c := by
  induction n with
  | zero => simp [sumFin]
  | succ n ih =>
    simp only [sumFin, ih, Nat.succ_mul]

theorem sumFin_le_sumFin {n : Nat} {f g : Fin n → Nat} (h : ∀ i, f i ≤ g i) :
    sumFin n f ≤ sumFin n g := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    simp only [sumFin]
    exact Nat.add_le_add (ih (fun i => h i.castSucc)) (h (Fin.last n))

theorem sumFin_indicator_mul {n : Nat} (P : Fin n → Prop) [DecidablePred P] (c : Nat) :
    sumFin n (fun i => if P i then c else 0) = countFin P * c := by
  induction n with
  | zero => simp [sumFin, countFin]
  | succ n ih =>
    simp only [sumFin, countFin, ih, Nat.add_mul]
    split <;> simp

theorem countFin_le {n : Nat} (P : Fin n → Prop) [DecidablePred P] :
    countFin P ≤ n := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    simp only [countFin]
    have h1 := ih (fun i => P i.castSucc)
    split <;> omega

theorem countFin_congr {n : Nat} {P Q : Fin n → Prop} [DecidablePred P] [DecidablePred Q]
    (h : ∀ i, P i ↔ Q i) : countFin P = countFin Q := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [countFin]
    have h1 := ih (fun i => h i.castSucc)
    have h2 : (if P (Fin.last n) then 1 else 0) = (if Q (Fin.last n) then 1 else 0) := by
      by_cases hp : P (Fin.last n)
      · rw [if_pos hp, if_pos ((h (Fin.last n)).mp hp)]
      · rw [if_neg hp, if_neg (fun hq => hp ((h (Fin.last n)).mpr hq))]
    omega

theorem countFin_mono {n : Nat} {P Q : Fin n → Prop} [DecidablePred P] [DecidablePred Q]
    (h : ∀ i, P i → Q i) : countFin P ≤ countFin Q := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    simp only [countFin]
    have h1 := ih (fun i => h i.castSucc)
    have h2 : (if P (Fin.last n) then 1 else 0) ≤ (if Q (Fin.last n) then 1 else 0) := by
      by_cases hp : P (Fin.last n)
      · rw [if_pos hp, if_pos (h (Fin.last n) hp)]
        exact Nat.le_refl 1
      · rw [if_neg hp]
        exact Nat.zero_le _
    omega

theorem countFin_union_le {n : Nat} (P Q : Fin n → Prop) [DecidablePred P] [DecidablePred Q] :
    countFin (fun i => P i ∨ Q i) ≤ countFin P + countFin Q := by
  induction n with
  | zero => simp [countFin]
  | succ n ih =>
    simp only [countFin]
    have h1 := ih (fun i => P i.castSucc) (fun i => Q i.castSucc)
    by_cases hp : P (Fin.last n) <;> by_cases hq : Q (Fin.last n) <;> simp [hp, hq] <;> omega

theorem countFin_compl {n : Nat} (P : Fin n → Prop) [DecidablePred P] :
    countFin P + countFin (fun i => ¬ P i) = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [countFin]
    have h1 := ih (fun i => P i.castSucc)
    by_cases hp : P (Fin.last n) <;> simp [hp] <;> omega

theorem countFin_true (n : Nat) : countFin (fun _ : Fin n => True) = n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [countFin, ih]

theorem countFin_false (n : Nat) : countFin (fun _ : Fin n => False) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [countFin, ih]

theorem countFin_eq_zero_iff {n : Nat} (P : Fin n → Prop) [DecidablePred P] :
    countFin P = 0 ↔ ∀ i, ¬ P i := by
  induction n with
  | zero =>
    constructor
    · intro _ i; exact Fin.elim0 i
    · intro _; rfl
  | succ n ih =>
    simp only [countFin]
    constructor
    · intro h i
      have h0 : countFin (fun j : Fin n => P j.castSucc) = 0 := by omega
      have hlast : (if P (Fin.last n) then 1 else 0) = 0 := by omega
      have hpre := (ih (fun j => P j.castSucc)).mp h0
      by_cases hlt : i.val < n
      · have heq : i = Fin.castSucc ⟨i.val, hlt⟩ := Fin.ext rfl
        rw [heq]
        exact hpre ⟨i.val, hlt⟩
      · have heq : i = Fin.last n := Fin.ext (by have := i.isLt; simp [Fin.last]; omega)
        rw [heq]
        intro hp
        rw [if_pos hp] at hlast
        omega
    · intro h
      have h0 : countFin (fun j : Fin n => P j.castSucc) = 0 :=
        (ih (fun j => P j.castSucc)).mpr (fun j => h j.castSucc)
      have hlast : ¬ P (Fin.last n) := h (Fin.last n)
      simp [h0, hlast]

/-! ## 3. Vectors, Ring Sums, and Linear Combinations -/

/-- Length-`n` vector over `F`. -/
abbrev Vec (F : Type u) (n : Nat) := Fin n → F

/-- Finite sum in a commutative ring `F` indexed by `Fin m`. -/
def finSum {F : Type u} [CommRing F] : {m : Nat} → (Fin m → F) → F
  | 0, _ => CommRing.zero
  | m + 1, f => CommRing.add (finSum (fun i : Fin m => f i.castSucc)) (f (Fin.last m))

theorem finSum_congr {F : Type u} [CommRing F] {m : Nat} {f g : Fin m → F}
    (h : ∀ i, f i = g i) : finSum f = finSum g := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [finSum]
    rw [ih (fun i => h i.castSucc), h (Fin.last m)]

theorem finSum_zero {F : Type u} [CommRing F] (m : Nat) :
    finSum (fun _ : Fin m => (CommRing.zero : F)) = CommRing.zero := by
  induction m with
  | zero => rfl
  | succ m ih => simp [finSum, ih, add_zero]

theorem finSum_add {F : Type u} [CommRing F] {m : Nat} (f g : Fin m → F) :
    finSum (fun i => CommRing.add (f i) (g i)) = CommRing.add (finSum f) (finSum g) := by
  induction m with
  | zero => simp [finSum, add_zero]
  | succ m ih =>
    simp only [finSum, ih]
    rw [CommRing.add_assoc, ← CommRing.add_assoc (finSum (fun i : Fin m => g i.castSucc)),
        CommRing.add_comm (finSum (fun i : Fin m => g i.castSucc)) (f (Fin.last m)),
        CommRing.add_assoc (f (Fin.last m)), ← CommRing.add_assoc]

theorem finSum_smul {F : Type u} [CommRing F] {m : Nat} (c : F) (f : Fin m → F) :
    CommRing.mul c (finSum f) = finSum (fun i => CommRing.mul c (f i)) := by
  induction m with
  | zero => simp [finSum, mul_zero]
  | succ m ih =>
    simp only [finSum, CommRing.left_distrib, ih]

section VectorOps
variable {F : Type u} [CommRing F] {n : Nat}

def vZero : Vec F n := fun _ => CommRing.zero
def vAdd (u v : Vec F n) : Vec F n := fun i => CommRing.add (u i) (v i)
def vNeg (u : Vec F n) : Vec F n := fun i => CommRing.neg (u i)
def vSub (u v : Vec F n) : Vec F n := fun i => CommRing.sub (u i) (v i)
def vSmul (r : F) (u : Vec F n) : Vec F n := fun i => CommRing.mul r (u i)

/-- Pointwise linear combination `∑_{j : Fin M} r j • w j` of `M` vectors in `F^n`. -/
def vLinComb {M : Nat} (r : Fin M → F) (w : Fin M → Vec F n) : Vec F n :=
  fun i => finSum (fun j => CommRing.mul (r j) (w j i))

theorem vLinComb_zero (r : Fin 0 → F) (w : Fin 0 → Vec F n) :
    vLinComb r w = vZero := by
  funext i; rfl

theorem vLinComb_succ {M : Nat} (r : Fin (M + 1) → F) (w : Fin (M + 1) → Vec F n) :
    vLinComb r w =
      vAdd (vLinComb (fun j : Fin M => r j.castSucc) (fun j : Fin M => w j.castSucc))
           (vSmul (r (Fin.last M)) (w (Fin.last M))) := by
  funext i; rfl

end VectorOps

/-! ## 4. Hamming Weight, Distance, Agreement, and Erasure Masks -/

/-- Decidable erasure mask over coordinate domain `Fin n` (`true` = erased coordinate). -/
abbrev ErasureMask (n : Nat) := Fin n → Bool

def erasureSize {n : Nat} (E : ErasureMask n) : Nat :=
  countFin (fun i => E i = true)

def maskUnion {n : Nat} (E₁ E₂ : ErasureMask n) : ErasureMask n :=
  fun i => E₁ i || E₂ i

def agreeOutside {F : Type u} {n : Nat} (E : ErasureMask n) (u v : Vec F n) : Prop :=
  ∀ i : Fin n, E i = false → u i = v i

theorem erasureSize_union_le {n : Nat} (E₁ E₂ : ErasureMask n) :
    erasureSize (maskUnion E₁ E₂) ≤ erasureSize E₁ + erasureSize E₂ := by
  unfold erasureSize maskUnion
  have hcongr : countFin (fun i => (E₁ i || E₂ i) = true) =
      countFin (fun i => E₁ i = true ∨ E₂ i = true) :=
    countFin_congr (fun i => by cases E₁ i <;> cases E₂ i <;> simp)
  rw [hcongr]
  exact countFin_union_le (fun i => E₁ i = true) (fun i => E₂ i = true)

theorem agreeOutside_trans {F : Type u} {n : Nat} {E₁ E₂ : ErasureMask n}
    {u v w : Vec F n} (h₁ : agreeOutside E₁ u v) (h₂ : agreeOutside E₂ v w) :
    agreeOutside (maskUnion E₁ E₂) u w := by
  intro i hi
  simp only [maskUnion, Bool.or_eq_false_iff] at hi
  exact (h₁ i hi.1).trans (h₂ i hi.2)

theorem agreeOutside_symm {F : Type u} {n : Nat} {E : ErasureMask n} {u v : Vec F n}
    (h : agreeOutside E u v) : agreeOutside E v u :=
  fun i hi => (h i hi).symm

section Hamming
variable {F : Type u} [DecidableEq F] {n : Nat}

/-- Hamming distance `Δ(u, v) = |{i | u i ≠ v i}|`. -/
def hammingDist (u v : Vec F n) : Nat :=
  countFin (fun i => u i ≠ v i)

/-- Coordinate agreement count `|{i | u i = v i}|`. -/
def agreeCount (u v : Vec F n) : Nat :=
  countFin (fun i => u i = v i)

theorem hammingDist_self (u : Vec F n) : hammingDist u u = 0 := by
  unfold hammingDist
  rw [countFin_eq_zero_iff]
  intro i h
  exact h rfl

theorem hammingDist_comm (u v : Vec F n) : hammingDist u v = hammingDist v u := by
  unfold hammingDist
  exact countFin_congr (fun _ => ne_comm)

theorem hammingDist_le (u v : Vec F n) : hammingDist u v ≤ n :=
  countFin_le _

theorem hammingDist_eq_zero_iff (u v : Vec F n) : hammingDist u v = 0 ↔ u = v := by
  unfold hammingDist
  rw [countFin_eq_zero_iff]
  constructor
  · intro h
    funext i
    by_cases heq : u i = v i
    · exact heq
    · exact False.elim (h i heq)
  · intro h i hne
    exact hne (congrFun h i)

theorem hammingDist_add_agreeCount (u v : Vec F n) :
    hammingDist u v + agreeCount u v = n := by
  unfold hammingDist agreeCount
  have h := countFin_compl (fun i : Fin n => u i = v i)
  have hcongr : countFin (fun i : Fin n => u i ≠ v i) =
      countFin (fun i : Fin n => ¬ (u i = v i)) :=
    countFin_congr (fun _ => Iff.rfl)
  omega

/-- Triangle inequality for Hamming distance. -/
theorem hamming_triangle_ineq (u v w : Vec F n) :
    hammingDist u w ≤ hammingDist u v + hammingDist v w := by
  unfold hammingDist
  have hsub : countFin (fun i => u i ≠ w i) ≤ countFin (fun i => u i ≠ v i ∨ v i ≠ w i) := by
    apply countFin_mono
    intro i huw
    by_cases huv : u i = v i
    · right; rw [← huv]; exact huw
    · left; exact huv
  exact Nat.le_trans hsub (countFin_union_le _ _)

/-- If `u` and `v` agree outside an erasure mask `E`, then `Δ(u, v) ≤ |E|`. -/
theorem hammingDist_le_erasureSize {E : ErasureMask n} {u v : Vec F n}
    (h : agreeOutside E u v) : hammingDist u v ≤ erasureSize E := by
  unfold hammingDist erasureSize
  apply countFin_mono
  intro i hne
  cases hE : E i with
  | true => rfl
  | false => exact False.elim (hne (h i hE))

/-- Exact mask of coordinates where `u` and `v` disagree. -/
def diffMask (u v : Vec F n) : ErasureMask n :=
  fun i => decide (u i ≠ v i)

theorem erasureSize_diffMask (u v : Vec F n) :
    erasureSize (diffMask u v) = hammingDist u v := by
  unfold erasureSize diffMask hammingDist
  exact countFin_congr (fun i => by simp)

theorem agreeOutside_diffMask (u v : Vec F n) :
    agreeOutside (diffMask u v) u v := by
  intro i hi
  simp only [diffMask, decide_eq_false_iff_not, Classical.not_not] at hi
  exact hi

/-- Hamming weight `wt(v) = |{i | v i ≠ 0}|`. -/
def hammingWeight [CommRing F] (v : Vec F n) : Nat :=
  countFin (fun i => v i ≠ CommRing.zero)

theorem hammingDist_eq_weight_sub [CommRing F] (u v : Vec F n) :
    hammingDist u v = hammingWeight (vSub u v) := by
  unfold hammingDist hammingWeight vSub
  exact countFin_congr (fun i => (sub_ne_zero_iff (u i) (v i)).symm)

end Hamming

/-! ## 5. Linear Codes and Fundamental Soundness Theorems -/

/-- A linear code `C ⊆ F^n` with positive minimum Hamming distance `minDist`. -/
structure LinearCode (F : Type u) [CommRing F] [DecidableEq F] (n : Nat) where
  mem : Vec F n → Prop
  zero_mem : mem vZero
  add_mem : ∀ {u v}, mem u → mem v → mem (vAdd u v)
  smul_mem : ∀ (r : F) {v}, mem v → mem (vSmul r v)
  minDist : Nat
  minDist_pos : 0 < minDist
  dist_ge : ∀ {c₁ c₂}, mem c₁ → mem c₂ → c₁ ≠ c₂ → minDist ≤ hammingDist c₁ c₂

section LinearCodeTheorems
variable {F : Type u} [CommRing F] [DecidableEq F] {n : Nat}

theorem LinearCode.neg_mem (C : LinearCode F n) {c : Vec F n} (hc : C.mem c) :
    C.mem (vNeg c) := by
  have h : vNeg c = vSmul (CommRing.neg CommRing.one) c := by
    funext i; exact (neg_one_mul (c i)).symm
  rw [h]
  exact C.smul_mem _ hc

theorem LinearCode.sub_mem (C : LinearCode F n) {c₁ c₂ : Vec F n}
    (h₁ : C.mem c₁) (h₂ : C.mem c₂) : C.mem (vSub c₁ c₂) := by
  have h : vSub c₁ c₂ = vAdd c₁ (vNeg c₂) := by
    funext i; exact CommRing.sub_eq_add_neg (c₁ i) (c₂ i)
  rw [h]
  exact C.add_mem h₁ (C.neg_mem h₂)

/-- **Theorem 1 (`linear_combination_mem`):**
    Any linear combination `∑ r_j w_j` of valid codewords is a valid codeword.
    This guarantees that WARP's zero-NTT folding `W_acc = ∑ β^j W_j` preserves code membership. -/
theorem linear_combination_mem (C : LinearCode F n) {M : Nat}
    (r : Fin M → F) (w : Fin M → Vec F n) (hw : ∀ j, C.mem (w j)) :
    C.mem (vLinComb r w) := by
  induction M with
  | zero =>
    rw [vLinComb_zero]
    exact C.zero_mem
  | succ M ih =>
    rw [vLinComb_succ]
    exact C.add_mem
      (ih (fun j => r j.castSucc) (fun j => w j.castSucc) (fun j => hw j.castSucc))
      (C.smul_mem (r (Fin.last M)) (hw (Fin.last M)))

/-- **Theorem 2 (`unique_erasure_recovery`):**
    Core algebraic engine of WARP's straightline erasure extractor:
    if two codewords `c₁, c₂ ∈ C` agree outside an erasure set `E` of size `|E| < d`,
    then `c₁ = c₂`. -/
theorem unique_erasure_recovery (C : LinearCode F n) {E : ErasureMask n}
    {c₁ c₂ : Vec F n} (h₁ : C.mem c₁) (h₂ : C.mem c₂)
    (hagree : agreeOutside E c₁ c₂) (hE : erasureSize E < C.minDist) :
    c₁ = c₂ := by
  by_cases heq : c₁ = c₂
  · exact heq
  · have hd : C.minDist ≤ hammingDist c₁ c₂ := C.dist_ge h₁ h₂ heq
    have hle : hammingDist c₁ c₂ ≤ erasureSize E := hammingDist_le_erasureSize hagree
    omega

/-- **Unique Decoding Radius:**
    At most one codeword in `C` lies within Hamming distance `< d / 2` of any vector `u`. -/
theorem unique_decoding_radius (C : LinearCode F n) {u c₁ c₂ : Vec F n}
    (h₁ : C.mem c₁) (h₂ : C.mem c₂)
    (hd₁ : 2 * hammingDist u c₁ < C.minDist) (hd₂ : 2 * hammingDist u c₂ < C.minDist) :
    c₁ = c₂ := by
  by_cases heq : c₁ = c₂
  · exact heq
  · have hdist : C.minDist ≤ hammingDist c₁ c₂ := C.dist_ge h₁ h₂ heq
    have htri : hammingDist c₁ c₂ ≤ hammingDist c₁ u + hammingDist u c₂ :=
      hamming_triangle_ineq c₁ u c₂
    rw [hammingDist_comm c₁ u] at htri
    omega

/-- `u` has Hamming distance at least `δ` from every codeword of `C`. -/
def farFromCode (C : LinearCode F n) (u : Vec F n) (δ : Nat) : Prop :=
  ∀ c : Vec F n, C.mem c → δ ≤ hammingDist u c

/-- **Theorem 3 (`disagreement_lower_bound`):**
    If `u` has distance `≥ δ` from `C`, then for any vector `u'` and any codeword `c ∈ C`:
    1. `δ ≤ Δ(u', c) + Δ(u, u')` (distance lower bound on `u'`),
    2. `agreeCount u' c + δ ≤ n + Δ(u, u')`. -/
theorem disagreement_lower_bound (C : LinearCode F n) {u u' c : Vec F n} {δ : Nat}
    (hfar : farFromCode C u δ) (hc : C.mem c) :
    δ ≤ hammingDist u' c + hammingDist u u' ∧
    agreeCount u' c + δ ≤ n + hammingDist u u' := by
  have hu : δ ≤ hammingDist u c := hfar c hc
  have htri : hammingDist u c ≤ hammingDist u u' + hammingDist u' c :=
    hamming_triangle_ineq u u' c
  have hcomp : hammingDist u' c + agreeCount u' c = n :=
    hammingDist_add_agreeCount u' c
  constructor <;> omega

/-- If `u` is at distance `≥ δ` from `C` and `u'` agrees with `u` on `> n - δ` positions,
    then `u'` cannot be a codeword of `C`. -/
theorem not_mem_of_high_agreement (C : LinearCode F n) {u u' : Vec F n} {δ : Nat}
    (hfar : farFromCode C u δ) (hagree : n < agreeCount u u' + δ) :
    ¬ C.mem u' := by
  intro hc
  have hcomp : hammingDist u u' + agreeCount u u' = n := hammingDist_add_agreeCount u u'
  have hdist : δ ≤ hammingDist u u' := hfar u' hc
  omega

/-- Subset version of `disagreement_lower_bound`: if `u` is at distance `≥ δ` from `C`
    and `u'` agrees with `u` on a subset `S : Fin n → Bool` (so disagrees only where `S i = false`),
    then every codeword `c ∈ C` disagrees with `u'` on at least `δ - |{i | S i = false}|` positions. -/
theorem disagreement_lower_bound_subset (C : LinearCode F n) {u u' c : Vec F n}
    {δ : Nat} (S : Fin n → Bool)
    (hfar : farFromCode C u δ) (hc : C.mem c)
    (hS : ∀ i : Fin n, S i = true → u i = u' i) :
    δ ≤ hammingDist u' c + countFin (fun i => S i = false) := by
  have hle : hammingDist u u' ≤ countFin (fun i => S i = false) := by
    have hmask : agreeOutside (fun i => !S i) u u' := by
      intro i hi
      apply hS i
      cases h : S i <;> simp_all
    have h1 := hammingDist_le_erasureSize hmask
    have h2 : erasureSize (fun i => !S i) = countFin (fun i => S i = false) := by
      unfold erasureSize
      exact countFin_congr (fun i => by dsimp only; cases S i <;> simp)
    omega
  have hlb := (disagreement_lower_bound C (u' := u') hfar hc).1
  omega

end LinearCodeTheorems

end WarpLean
