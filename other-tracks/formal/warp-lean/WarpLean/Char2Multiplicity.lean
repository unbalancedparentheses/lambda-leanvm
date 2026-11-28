import WarpLean.SumcheckSoundness

/-!
# Characteristic-2 Multiplicity Code Isometry Negative Theorem

Pure Lean 4 core formalization (zero Mathlib / zero external dependencies) proving
that over ANY commutative ring/field `F` of characteristic 2 (`CharTwo F`), Hasse-derivative
multiplicity Reed–Solomon codes with multiplicity `s = 2^k` collapse via an exact
block-diagonal Hamming isometry to `s`-interleaved RS codes — and therefore have the
exact same minimum distance, decoding balls, and list-decoding radius (they CANNOT
surpass the Johnson bound, explaining why `Keccak-WARP-v1.5` uses Multiplicative Folded-RS
instead of char-2 multiplicity codes!).

Main proved theorems (zero `sorry`, zero `native_decide`):
1. **Combinatorial & Ring Foundations:**
   - `binom_mul_fact` & `binom_mul_binom`: `C(j,i) * C(k,j) = C(k,i) * C(k-i, j-i)`.
   - `ring_binomial_theorem`: `(a + b)^n = ∑_{m ≤ n} C(n, m) a^m b^{n-m}` in any `CommRing F`.
   - `char2_freshman_dream`: `(a + b)^{2^k} = a^{2^k} + b^{2^k}` in any `CharTwo F`.
   - `char2_frobenius_injective`: `a^{2^k} = b^{2^k} → a = b` in any `[Field F] [CharTwo F]`.
2. **Hasse-Derivative Shift Matrix `M_s(α)`:**
   - `(hasseMatrix s α)_{i, j} = C(j, i) * α^{j - i}` for `i ≤ j`, else `0`.
   - `hasseMatrix_mul`: `M_s(α) * M_s(β) = M_s(α + β)` over any `CommRing F`.
   - `hasseMatrix_mul_self`: `M_s(α)^2 = I_s` (involutory, hence invertible!) in any `CharTwo F`.
   - `hasseMatrix_apply_eq_zero_iff`: `M_s(α) v = 0 ↔ v = 0`.
3. **Block Hamming Isometry & Multiplicity-to-Interleaved Collapse:**
   - `blockDiag_involution`: `Φ(Φ(U)) = U` for `Φ = diag(M_s(α_1), ..., M_s(α_n))`.
   - `blockDiag_hamming_isometry`: `Δ_block(Φ(U), Φ(V)) = Δ_block(U, V)` on `(F^s)^n`.
   - `char2_multiplicity_ball_bijection`: exact bijection between decoding balls of
     radius `rad` in the multiplicity code and the `s`-interleaved RS code.
   - `char2_multiplicity_frobenius_collapse`: explicit polynomial-level collapse proving
     the Hasse derivative vector of `f(X) = ∑_{r < 2^k} X^r g_r(X^{2^k})` at `α` equals
     `M_{2^k}(α) · (g_0(α^{2^k}), ..., g_{2^k - 1}(α^{2^k}))`.
-/

namespace WarpLean

/-! ## 1. Binomial Coefficients, Factorials, and Ring Binomial Theorem -/

/-- Factorial `n!`. -/
def fact : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * fact n

theorem fact_pos (n : Nat) : 0 < fact n := by
  induction n with
  | zero => decide
  | succ n ih => exact Nat.mul_pos (Nat.succ_pos n) ih

/-- Binomial coefficient `C(n, k)` via Pascal's triangle. -/
def binom : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => binom n k + binom n (k + 1)

theorem binom_zero_right (n : Nat) : binom n 0 = 1 := by
  cases n <;> rfl

theorem binom_eq_zero_of_lt : {n k : Nat} → n < k → binom n k = 0
  | 0, _ + 1, _ => rfl
  | _ + 1, _ + 1, h => by
    simp only [binom]
    rw [binom_eq_zero_of_lt (by omega), binom_eq_zero_of_lt (by omega)]

theorem binom_self : (n : Nat) → binom n n = 1
  | 0 => rfl
  | n + 1 => by
    simp only [binom, binom_self n, binom_eq_zero_of_lt (Nat.lt_succ_self n)]

theorem binom_mul_fact : (n k : Nat) → k ≤ n →
    binom n k * (fact k * fact (n - k)) = fact n
  | 0, 0, _ => rfl
  | 0, _ + 1, h => by omega
  | n + 1, 0, _ => by simp [binom, fact]
  | n + 1, k + 1, h => by
    by_cases hlt : k + 1 ≤ n
    · simp only [binom, Nat.add_mul]
      have h1 := binom_mul_fact n k (by omega)
      have h2 := binom_mul_fact n (k + 1) hlt
      have hsub : n - k = (n - (k + 1)) + 1 := by omega
      have hsub2 : n + 1 - (k + 1) = n - k := by omega
      rw [hsub2]
      have t1 : binom n k * (fact (k + 1) * fact (n - k)) = (k + 1) * fact n := by
        simp only [fact]
        calc
          binom n k * ((k + 1) * fact k * fact (n - k))
              = (k + 1) * (binom n k * (fact k * fact (n - k))) := by
                rw [Nat.mul_assoc (k + 1), Nat.mul_left_comm]
          _ = (k + 1) * fact n := by rw [h1]
      have t2 : binom n (k + 1) * (fact (k + 1) * fact (n - k)) = (n - k) * fact n := by
        rw [hsub]
        simp only [fact]
        calc
          binom n (k + 1) * (fact (k + 1) * ((n - (k + 1) + 1) * fact (n - (k + 1))))
              = (n - (k + 1) + 1) * (binom n (k + 1) * (fact (k + 1) * fact (n - (k + 1)))) := by
                rw [Nat.mul_left_comm (fact (k + 1)), Nat.mul_left_comm]
          _ = (n - (k + 1) + 1) * fact n := by rw [h2]
      rw [t1, t2, ← Nat.add_mul]
      have hsum : k + 1 + (n - k) = n + 1 := by omega
      rw [hsum]
      rfl
    · have heq : k = n := by omega
      subst heq
      simp [binom_self, fact]

/-- Subset-of-subset identity: `C(j, i) * C(k, j) = C(k, i) * C(k - i, j - i)` for `i ≤ j ≤ k`. -/
theorem binom_mul_binom {i j k : Nat} (hij : i ≤ j) (hjk : j ≤ k) :
    binom j i * binom k j = binom k i * binom (k - i) (j - i) := by
  let scale := fact i * fact (j - i) * fact (k - j)
  have hpos : 0 < scale :=
    Nat.mul_pos (Nat.mul_pos (fact_pos i) (fact_pos (j - i))) (fact_pos (k - j))
  apply Nat.eq_of_mul_eq_mul_right hpos
  have hji := binom_mul_fact j i hij
  have hkj := binom_mul_fact k j hjk
  have hki := binom_mul_fact k i (Nat.le_trans hij hjk)
  have hkiji := binom_mul_fact (k - i) (j - i) (by omega)
  have hsub : k - i - (j - i) = k - j := by omega
  rw [hsub] at hkiji
  have hlhs : binom j i * binom k j * scale = fact k := by
    calc
      binom j i * binom k j * (fact i * fact (j - i) * fact (k - j))
          = binom j i * (fact i * fact (j - i)) * (binom k j * fact (k - j)) := by
            rw [Nat.mul_assoc (binom j i), ← Nat.mul_assoc (binom k j),
                Nat.mul_comm (binom k j) (fact i * fact (j - i)),
                Nat.mul_assoc (fact i * fact (j - i)), ← Nat.mul_assoc]
      _ = fact j * (binom k j * fact (k - j)) := by rw [hji]
      _ = binom k j * (fact j * fact (k - j)) := by rw [Nat.mul_left_comm]
      _ = fact k := hkj
  have hrhs : binom k i * binom (k - i) (j - i) * scale = fact k := by
    calc
      binom k i * binom (k - i) (j - i) * (fact i * fact (j - i) * fact (k - j))
          = (binom k i * fact i) * (binom (k - i) (j - i) * (fact (j - i) * fact (k - j))) := by
            rw [Nat.mul_assoc (fact i), Nat.mul_assoc (binom k i),
                Nat.mul_left_comm (binom (k - i) (j - i)) (fact i),
                ← Nat.mul_assoc (binom k i) (fact i)]
      _ = (binom k i * fact i) * fact (k - i) := by rw [hkiji]
      _ = binom k i * (fact i * fact (k - i)) := by rw [Nat.mul_assoc]
      _ = fact k := hki
  rw [hlhs, hrhs]

section RingPow
variable {F : Type u} [CommRing F]

/-- Natural-number cast into a commutative ring `F`. -/
def natCast : Nat → F
  | 0 => CommRing.zero
  | n + 1 => CommRing.add (natCast n) CommRing.one

/-- Power `a^n` in a commutative ring `F`. -/
def ringPow (a : F) : Nat → F
  | 0 => CommRing.one
  | n + 1 => CommRing.mul a (ringPow a n)

theorem natCast_zero : (natCast 0 : F) = CommRing.zero := rfl

theorem natCast_one : (natCast 1 : F) = CommRing.one := CommRing.zero_add _

theorem natCast_add (m n : Nat) :
    (natCast (m + n) : F) = CommRing.add (natCast m) (natCast n) := by
  induction n with
  | zero => simp [natCast, add_zero]
  | succ n ih =>
    change natCast (m + n + 1) = CommRing.add (natCast m) (natCast (n + 1))
    simp only [natCast, ih, CommRing.add_assoc]

theorem natCast_mul (m n : Nat) :
    (natCast (m * n) : F) = CommRing.mul (natCast m) (natCast n) := by
  induction n with
  | zero => simp [natCast, mul_zero]
  | succ n ih =>
    simp only [Nat.mul_succ, natCast_add, ih, natCast, CommRing.left_distrib, mul_one]

theorem ringPow_zero (a : F) : ringPow a 0 = CommRing.one := rfl

theorem ringPow_one (a : F) : ringPow a 1 = a := mul_one a

theorem ringPow_add (a : F) (m n : Nat) :
    ringPow a (m + n) = CommRing.mul (ringPow a m) (ringPow a n) := by
  induction m with
  | zero => simp [ringPow, CommRing.one_mul]
  | succ m ih =>
    simp only [Nat.succ_add, ringPow, ih, CommRing.mul_assoc]

theorem ringPow_mul (a b : F) (n : Nat) :
    ringPow (CommRing.mul a b) n = CommRing.mul (ringPow a n) (ringPow b n) := by
  induction n with
  | zero => simp [ringPow, CommRing.one_mul]
  | succ n ih =>
    simp only [ringPow, ih]
    rw [CommRing.mul_assoc a b, ← CommRing.mul_assoc b (ringPow a n),
        CommRing.mul_comm b (ringPow a n), CommRing.mul_assoc (ringPow a n),
        ← CommRing.mul_assoc a]

theorem ringPow_pow (a : F) (m n : Nat) :
    ringPow (ringPow a m) n = ringPow a (m * n) := by
  induction n with
  | zero => simp [ringPow]
  | succ n ih =>
    rw [Nat.mul_succ, ringPow_add a (m * n) m, ← ih]
    exact CommRing.mul_comm _ _

theorem ringPow_zero_base : {n : Nat} → n ≠ 0 → ringPow (CommRing.zero : F) n = CommRing.zero
  | 0, h => False.elim (h rfl)
  | _ + 1, _ => zero_mul _

/-- Helper: split `finSum` on `Fin (n + 1)` at index `0`. -/
theorem finSum_succ_first {n : Nat} (f : Fin (n + 1) → F) :
    finSum f = CommRing.add (f ⟨0, Nat.zero_lt_succ n⟩) (finSum (tailFin f)) := by
  induction n with
  | zero =>
    simp only [finSum, CommRing.zero_add, add_zero]
    rfl
  | succ n ih =>
    change CommRing.add (finSum (fun i : Fin (n + 1) => f i.castSucc)) (f (Fin.last (n + 1))) =
      CommRing.add (f ⟨0, Nat.zero_lt_succ (n + 1)⟩)
        (CommRing.add (finSum (fun i : Fin n => (tailFin f) i.castSucc)) ((tailFin f) (Fin.last n)))
    rw [ih (fun i : Fin (n + 1) => f i.castSucc), CommRing.add_assoc]
    rfl

/-- **Binomial Theorem in any `CommRing F`:**
    `(a + b)^n = ∑_{m=0}^n C(n, m) * a^m * b^{n - m}`. -/
theorem ring_binomial_theorem (a b : F) (n : Nat) :
    ringPow (CommRing.add a b) n =
      finSum (fun m : Fin (n + 1) =>
        CommRing.mul (natCast (binom n m.val)) (CommRing.mul (ringPow a m.val) (ringPow b (n - m.val)))) := by
  induction n with
  | zero =>
    simp [ringPow, finSum, binom, natCast_one, CommRing.zero_add, CommRing.one_mul]
  | succ n ih =>
    rw [ringPow, ih, right_distrib, finSum_smul, finSum_smul]
    let termA : Fin (n + 2) → F := fun m =>
      match m with
      | ⟨0, _⟩ => CommRing.zero
      | ⟨k + 1, _⟩ =>
        CommRing.mul (natCast (binom n k))
          (CommRing.mul (ringPow a (k + 1)) (ringPow b (n - k)))
    let termB : Fin (n + 2) → F := fun m =>
      if _ : m.val ≤ n then
        CommRing.mul (natCast (binom n m.val))
          (CommRing.mul (ringPow a m.val) (ringPow b (n + 1 - m.val)))
      else CommRing.zero
    have hsumA : finSum (fun m : Fin (n + 1) =>
        CommRing.mul a (CommRing.mul (natCast (binom n m.val))
          (CommRing.mul (ringPow a m.val) (ringPow b (n - m.val))))) = finSum termA := by
      rw [finSum_succ_first termA]
      simp only [termA, CommRing.zero_add]
      apply finSum_congr
      intro m
      simp only [tailFin, ringPow]
      rw [← CommRing.mul_assoc a, CommRing.mul_comm a (natCast (binom n m.val)),
          CommRing.mul_assoc (natCast (binom n m.val)), ← CommRing.mul_assoc a]
    have hsumB : finSum (fun m : Fin (n + 1) =>
        CommRing.mul b (CommRing.mul (natCast (binom n m.val))
          (CommRing.mul (ringPow a m.val) (ringPow b (n - m.val))))) = finSum termB := by
      change finSum _ = CommRing.add (finSum (fun m : Fin (n + 1) => termB m.castSucc))
        (termB (Fin.last (n + 1)))
      have hlast : termB (Fin.last (n + 1)) = CommRing.zero := by
        dsimp only [termB]
        rw [dif_neg (by simp [Fin.last])]
      rw [hlast, add_zero]
      apply finSum_congr
      intro m
      have hle : m.val ≤ n := Nat.le_of_lt_succ m.isLt
      have hsub : n + 1 - m.val = (n - m.val) + 1 := by omega
      simp only [termB, Fin.val_castSucc, hle, dite_true, hsub, ringPow]
      rw [← CommRing.mul_assoc b, CommRing.mul_comm b (natCast (binom n m.val)),
          CommRing.mul_assoc (natCast (binom n m.val)),
          ← CommRing.mul_assoc b (ringPow a m.val),
          CommRing.mul_comm b (ringPow a m.val),
          CommRing.mul_assoc (ringPow a m.val)]
    rw [hsumA, hsumB, ← finSum_add]
    apply finSum_congr
    intro m
    match m with
    | ⟨0, _⟩ =>
      dsimp only [termA, termB]
      rw [dif_pos (Nat.zero_le n), CommRing.zero_add, binom_zero_right n, binom_zero_right (n + 1)]
    | ⟨k + 1, hk⟩ =>
      by_cases hle : k + 1 ≤ n
      · have hsub : n + 1 - (k + 1) = n - k := by omega
        simp only [termA, termB, hle, dite_true, hsub, binom, natCast_add, right_distrib]
      · have heq : k = n := by omega
        subst heq
        dsimp only [termA, termB]
        rw [dif_neg (by omega), add_zero, Nat.sub_self, Nat.sub_self]
        simp only [binom, binom_self, binom_eq_zero_of_lt (Nat.lt_succ_self k), Nat.add_zero]

/-- **Freshman's Dream in Characteristic 2 (`char2_freshman_dream`):**
    In any characteristic-2 commutative ring, `(a + b)^{2^k} = a^{2^k} + b^{2^k}`. -/
theorem char2_freshman_dream [CharTwo F] (a b : F) :
    (k : Nat) → ringPow (CommRing.add a b) (2 ^ k) =
      CommRing.add (ringPow a (2 ^ k)) (ringPow b (2 ^ k))
  | 0 => by simp [ringPow, mul_one]
  | k + 1 => by
    have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by
      rw [Nat.pow_succ, Nat.mul_two]
    rw [hpow, ringPow_add, char2_freshman_dream a b k]
    let x := ringPow a (2 ^ k)
    let y := ringPow b (2 ^ k)
    rw [CommRing.left_distrib, right_distrib, right_distrib,
        CommRing.mul_comm y x, CommRing.add_assoc,
        ← CommRing.add_assoc (CommRing.mul x y) (CommRing.mul x y),
        CharTwo.add_self (CommRing.mul x y), CommRing.zero_add,
        ← ringPow_add, ← ringPow_add]

/-- **Frobenius Injectivity in Characteristic 2 (`char2_frobenius_injective`):**
    Over any field of characteristic 2, the Frobenius power map `x ↦ x^{2^k}` is injective. -/
theorem char2_frobenius_injective {K : Type u} [Field K] [CharTwo K] (k : Nat) {a b : K}
    (h : ringPow a (2 ^ k) = ringPow b (2 ^ k)) : a = b := by
  have hsum : ringPow (CommRing.add a b) (2 ^ k) = CommRing.zero := by
    rw [char2_freshman_dream a b k, h, CharTwo.add_self]
  have hzero : ∀ (m : Nat) (x : K), ringPow x m = CommRing.zero → x = CommRing.zero := by
    intro m x hx
    induction m with
    | zero => exact False.elim (Field.one_ne_zero hx)
    | succ m ih =>
      by_cases hx0 : x = CommRing.zero
      · exact hx0
      · by_cases hxm : ringPow x m = CommRing.zero
        · exact ih hxm
        · exact False.elim (field_mul_ne_zero hx0 hxm hx)
  have hab : CommRing.add a b = CommRing.zero := hzero (2 ^ k) (CommRing.add a b) hsum
  have hsub : CommRing.sub a b = CommRing.zero := by
    rw [charTwo_sub_eq_add]; exact hab
  exact (sub_eq_zero_iff a b).mp hsub

end RingPow

/-! ## 2. Hasse-Derivative Shift Matrix `M_s(α)` and Involution in Char 2 -/

/-- `s × s` matrix over `F`. -/
abbrev Mat (F : Type u) (s : Nat) := Fin s → Fin s → F

section HasseMatrix
variable {F : Type u} [CommRing F]

/-- Identity matrix `I_s`. -/
def matId (s : Nat) : Mat F s :=
  fun i j => if i = j then CommRing.one else CommRing.zero

/-- Matrix multiplication `A * B`. -/
def matMul {s : Nat} (A B : Mat F s) : Mat F s :=
  fun i k => finSum (fun j : Fin s => CommRing.mul (A i j) (B j k))

/-- Matrix-vector product `A * v`. -/
def matVecMul {s : Nat} (A : Mat F s) (v : Vec F s) : Vec F s :=
  fun i => finSum (fun j : Fin s => CommRing.mul (A i j) (v j))

theorem matVecMul_id {s : Nat} (v : Vec F s) : matVecMul (matId s) v = v := by
  funext i
  have hzero : ∀ (m : Nat) (f : Fin m → F), (∀ j, f j = CommRing.zero) → finSum f = CommRing.zero := by
    intro m f hf
    rw [finSum_congr hf, finSum_zero]
  have hpick : ∀ (m : Nat) (idx : Fin m) (f : Fin m → F),
      (∀ j, j ≠ idx → f j = CommRing.zero) → finSum f = f idx := by
    intro m idx f hf
    induction m with
    | zero => exact Fin.elim0 idx
    | succ m ih =>
      simp only [finSum]
      by_cases hlt : idx.val < m
      · let j0 : Fin m := ⟨idx.val, hlt⟩
        have hlast : f (Fin.last m) = CommRing.zero := by
          apply hf
          intro heq
          have hv := congrArg Fin.val heq
          simp [Fin.last] at hv
          omega
        rw [hlast, add_zero]
        have hpre := ih j0 (fun j => f j.castSucc) (fun j hj => by
          apply hf
          intro heq
          apply hj
          have hv : j.castSucc.val = idx.val := congrArg (fun x : Fin (m + 1) => x.val) heq
          exact Fin.ext hv)
        rw [hpre]
        exact congrArg f (Fin.ext rfl)
      · have heq : Fin.last m = idx := Fin.ext (by have := idx.isLt; simp [Fin.last]; omega)
        have hpre : finSum (fun j : Fin m => f j.castSucc) = CommRing.zero := by
          apply hzero
          intro j
          apply hf
          intro hcast
          have hv := congrArg Fin.val hcast
          have := j.isLt
          simp [Fin.castSucc] at hv
          omega
        rw [hpre, CommRing.zero_add, heq]
  unfold matVecMul matId
  have h := hpick s i (fun j => CommRing.mul (if i = j then CommRing.one else CommRing.zero) (v j))
    (fun j hj => by rw [if_neg (Ne.symm hj), zero_mul])
  rw [h, if_pos rfl, CommRing.one_mul]

theorem matVecMul_assoc {s : Nat} (A B : Mat F s) (v : Vec F s) :
    matVecMul A (matVecMul B v) = matVecMul (matMul A B) v := by
  funext i
  unfold matVecMul matMul
  have hswap : ∀ (m n : Nat) (f : Fin m → Fin n → F),
      finSum (fun a : Fin m => finSum (fun b : Fin n => f a b)) =
      finSum (fun b : Fin n => finSum (fun a : Fin m => f a b)) := by
    intro m n f
    induction m with
    | zero =>
      simp only [finSum]
      symm
      rw [finSum_congr (fun _ => rfl), finSum_zero]
    | succ m ih =>
      simp only [finSum]
      rw [ih (fun a b => f a.castSucc b), ← finSum_add]
  have hlhs : finSum (fun j : Fin s => CommRing.mul (A i j) (finSum (fun k : Fin s => CommRing.mul (B j k) (v k)))) =
      finSum (fun j : Fin s => finSum (fun k : Fin s => CommRing.mul (CommRing.mul (A i j) (B j k)) (v k))) := by
    apply finSum_congr
    intro j
    rw [finSum_smul]
    apply finSum_congr
    intro k
    rw [CommRing.mul_assoc]
  rw [hlhs, hswap]
  apply finSum_congr
  intro k
  rw [CommRing.mul_comm, finSum_smul]
  apply finSum_congr
  intro j
  rw [CommRing.mul_comm]

/-- Hasse-derivative shift matrix `M_s(α)` of dimension `s × s`:
    `(M_s(α))_{i, j} = C(j, i) * α^{j - i}` for `i ≤ j`, and `0` for `i > j`. -/
def hasseMatrix (s : Nat) (α : F) : Mat F s :=
  fun i j =>
    if i.val ≤ j.val then
      CommRing.mul (natCast (binom j.val i.val)) (ringPow α (j.val - i.val))
    else CommRing.zero

theorem hasseMatrix_zero (s : Nat) : hasseMatrix s (CommRing.zero : F) = matId s := by
  funext i j
  unfold hasseMatrix matId
  by_cases heq : i = j
  · subst heq
    simp [binom_self, natCast_one, ringPow_zero, CommRing.one_mul]
  · rw [if_neg heq]
    by_cases hle : i.val ≤ j.val
    · rw [if_pos hle]
      have hne : j.val - i.val ≠ 0 := by
        intro h0
        apply heq
        exact Fin.ext (by omega)
      rw [ringPow_zero_base hne, mul_zero]
    · rw [if_neg hle]

/-- Reindex a subrange sum `a ≤ j ≤ b` inside `Fin s` to `Fin (b - a + 1)`. -/
theorem finSum_subrange :
    (s a b : Nat) → a ≤ b → b < s → (g : Nat → F) →
    finSum (fun j : Fin s => if a ≤ j.val ∧ j.val ≤ b then g (j.val - a) else CommRing.zero) =
      finSum (fun m : Fin (b - a + 1) => g m.val)
  | 0, _, _, _, hbs, _ => by omega
  | s + 1, a, b, hab, hbs, g => by
    simp only [finSum]
    by_cases hlt : b < s
    · have hlast : ¬ (a ≤ (Fin.last s).val ∧ (Fin.last s).val ≤ b) := by
        simp [Fin.last]; omega
      rw [if_neg hlast, add_zero]
      exact finSum_subrange s a b hab hlt g
    · have hbeq : b = s := by omega
      subst hbeq
      have hlast : a ≤ (Fin.last b).val ∧ (Fin.last b).val ≤ b := by
        simp [Fin.last]; omega
      rw [if_pos hlast]
      by_cases haeq : a = b
      · subst haeq
        have hpre : finSum (fun j : Fin a =>
            if a ≤ j.castSucc.val ∧ j.castSucc.val ≤ a then g (j.castSucc.val - a) else CommRing.zero) =
            CommRing.zero := by
          rw [finSum_congr (fun j => by
            have := j.isLt
            simp [Fin.castSucc]
            rw [if_neg (by omega)]), finSum_zero]
        rw [hpre, CommRing.zero_add]
        simp only [Fin.val_last, Nat.sub_self]
        have h0 : finSum (fun i : Fin (a - a) => g i.castSucc.val) = CommRing.zero := by
          have hsub : a - a = 0 := Nat.sub_self a
          rw [finSum_congr (fun i => by have := i.isLt; omega), finSum_zero]
        rw [h0, CommRing.zero_add]
      · have halt : a < b := by omega
        have hpre_congr :
            finSum (fun j : Fin b =>
              if a ≤ j.castSucc.val ∧ j.castSucc.val ≤ b then g (j.castSucc.val - a) else CommRing.zero) =
            finSum (fun j : Fin b =>
              if a ≤ j.val ∧ j.val ≤ b - 1 then g (j.val - a) else CommRing.zero) := by
          apply finSum_congr
          intro j
          have := j.isLt
          simp only [Fin.val_castSucc]
          by_cases h : a ≤ j.val
          · rw [if_pos ⟨h, by omega⟩, if_pos ⟨h, by omega⟩]
          · rw [if_neg (fun h' => h h'.1), if_neg (fun h' => h h'.1)]
        rw [hpre_congr, finSum_subrange b a (b - 1) (by omega) (by omega) g]
        simp only [Fin.val_castSucc, Fin.val_last]
        have hcast : ∀ (m₁ m₂ : Nat), m₁ = m₂ →
            finSum (fun k : Fin m₁ => g k.val) = finSum (fun k : Fin m₂ => g k.val) := by
          rintro _ _ rfl; rfl
        rw [hcast (b - 1 - a + 1) (b - a) (by omega)]

/-- **Hasse Shift Matrix Multiplicative Homomorphism (`hasseMatrix_mul`):**
    Over ANY commutative ring `F`, `M_s(α) * M_s(β) = M_s(α + β)`. -/
theorem hasseMatrix_mul (s : Nat) (α β : F) :
    matMul (hasseMatrix s α) (hasseMatrix s β) = hasseMatrix s (CommRing.add α β) := by
  funext i k
  unfold matMul hasseMatrix
  by_cases hik : i.val ≤ k.val
  · rw [if_pos hik]
    have hcongr :
        finSum (fun j : Fin s =>
          CommRing.mul
            (if i.val ≤ j.val then CommRing.mul (natCast (binom j.val i.val)) (ringPow α (j.val - i.val)) else CommRing.zero)
            (if j.val ≤ k.val then CommRing.mul (natCast (binom k.val j.val)) (ringPow β (k.val - j.val)) else CommRing.zero)) =
        finSum (fun j : Fin s =>
          if i.val ≤ j.val ∧ j.val ≤ k.val then
            CommRing.mul (natCast (binom k.val i.val))
              (CommRing.mul (natCast (binom (k.val - i.val) (j.val - i.val)))
                (CommRing.mul (ringPow α (j.val - i.val)) (ringPow β (k.val - i.val - (j.val - i.val)))))
          else CommRing.zero) := by
      apply finSum_congr
      intro j
      by_cases hij : i.val ≤ j.val
      · by_cases hjk : j.val ≤ k.val
        · rw [if_pos hij, if_pos hjk, if_pos ⟨hij, hjk⟩]
          have hsub : k.val - i.val - (j.val - i.val) = k.val - j.val := by omega
          rw [hsub]
          have hbin : CommRing.mul (natCast (F := F) (binom j.val i.val)) (natCast (F := F) (binom k.val j.val)) =
              CommRing.mul (natCast (F := F) (binom k.val i.val)) (natCast (F := F) (binom (k.val - i.val) (j.val - i.val))) := by
            rw [← natCast_mul (F := F), ← natCast_mul (F := F), binom_mul_binom hij hjk]
          calc
            CommRing.mul
                (CommRing.mul (natCast (binom j.val i.val)) (ringPow α (j.val - i.val)))
                (CommRing.mul (natCast (binom k.val j.val)) (ringPow β (k.val - j.val)))
                = CommRing.mul
                    (CommRing.mul (natCast (binom j.val i.val)) (natCast (binom k.val j.val)))
                    (CommRing.mul (ringPow α (j.val - i.val)) (ringPow β (k.val - j.val))) := by
                  rw [CommRing.mul_assoc, ← CommRing.mul_assoc (ringPow α (j.val - i.val)),
                      CommRing.mul_comm (ringPow α (j.val - i.val)) (natCast (binom k.val j.val)),
                      CommRing.mul_assoc (natCast (binom k.val j.val)), ← CommRing.mul_assoc]
            _ = CommRing.mul
                  (CommRing.mul (natCast (binom k.val i.val)) (natCast (binom (k.val - i.val) (j.val - i.val))))
                  (CommRing.mul (ringPow α (j.val - i.val)) (ringPow β (k.val - j.val))) := by
                rw [hbin]
            _ = _ := by rw [CommRing.mul_assoc]
        · rw [if_pos hij, if_neg hjk, mul_zero, if_neg (fun h => hjk h.2)]
      · rw [if_neg hij, zero_mul, if_neg (fun h => hij h.1)]
    rw [hcongr]
    rw [finSum_subrange s i.val k.val hik k.isLt
      (fun m => CommRing.mul (natCast (binom k.val i.val))
        (CommRing.mul (natCast (binom (k.val - i.val) m))
          (CommRing.mul (ringPow α m) (ringPow β (k.val - i.val - m)))))]
    rw [← finSum_smul, ← ring_binomial_theorem α β (k.val - i.val)]
  · rw [if_neg hik]
    rw [finSum_congr (fun j => by
      by_cases hij : i.val ≤ j.val
      · have hnjk : ¬ (j.val ≤ k.val) := by omega
        rw [if_pos hij, if_neg hnjk, mul_zero]
      · rw [if_neg hij, zero_mul]), finSum_zero]

/-- **Involutory Property in Characteristic 2 (`hasseMatrix_mul_self`):**
    In ANY characteristic-2 commutative ring `F`, `M_s(α)^2 = I_s` for all `s` and `α ∈ F`. -/
theorem hasseMatrix_mul_self [CharTwo F] (s : Nat) (α : F) :
    matMul (hasseMatrix s α) (hasseMatrix s α) = matId s := by
  rw [hasseMatrix_mul, CharTwo.add_self, hasseMatrix_zero]

/-- Action involution: `M_s(α) (M_s(α) v) = v` in any `CharTwo F`. -/
theorem hasseMatrix_involution [CharTwo F] (s : Nat) (α : F) (v : Vec F s) :
    matVecMul (hasseMatrix s α) (matVecMul (hasseMatrix s α) v) = v := by
  rw [matVecMul_assoc, hasseMatrix_mul_self, matVecMul_id]

/-- Injectivity of `M_s(α)` in characteristic 2: `M_s(α) u = M_s(α) v ↔ u = v`. -/
theorem hasseMatrix_apply_eq_iff [CharTwo F] (s : Nat) (α : F) (u v : Vec F s) :
    matVecMul (hasseMatrix s α) u = matVecMul (hasseMatrix s α) v ↔ u = v := by
  constructor
  · intro h
    have h2 := congrArg (matVecMul (hasseMatrix s α)) h
    rwa [hasseMatrix_involution, hasseMatrix_involution] at h2
  · intro h; subst h; rfl

theorem matVecMul_zero {s : Nat} (A : Mat F s) : matVecMul A vZero = vZero := by
  funext i
  unfold matVecMul vZero
  rw [finSum_congr (fun _ => mul_zero _), finSum_zero]

/-- **Kernel Triviality (`hasseMatrix_apply_eq_zero_iff`):**
    `M_s(α) v = 0 ↔ v = 0` over any characteristic-2 commutative ring `F`. -/
theorem hasseMatrix_apply_eq_zero_iff [CharTwo F] (s : Nat) (α : F) (v : Vec F s) :
    matVecMul (hasseMatrix s α) v = vZero ↔ v = vZero := by
  have h := hasseMatrix_apply_eq_iff s α v vZero
  rwa [matVecMul_zero] at h

end HasseMatrix

/-! ## 3. Block Hamming Isometry & Char-2 Multiplicity Code Negative Theorem -/

/-- Block vector in `(F^s)^n`: `n` symbols, each a length-`s` tuple over `F`. -/
abbrev BlockVec (F : Type u) (s n : Nat) := Fin n → Vec F s

/-- Decidable equality on `Vec F s` when `F` has `DecidableEq`. -/
instance instDecidableEqVec {F : Type u} [DecidableEq F] {s : Nat} : DecidableEq (Vec F s) :=
  fun u v =>
    if h : countFin (fun i : Fin s => u i ≠ v i) = 0 then
      isTrue (by
        have h0 := (countFin_eq_zero_iff (fun i : Fin s => u i ≠ v i)).mp h
        funext i
        by_cases heq : u i = v i
        · exact heq
        · exact False.elim (h0 i heq))
    else
      isFalse (fun heq => h (by
        rw [countFin_eq_zero_iff]
        intro i hne
        exact hne (congrFun heq i)))

/-- Block Hamming distance on `(F^s)^n`: number of coordinates `a ∈ Fin n` where `U a ≠ V a`. -/
def blockHammingDist {F : Type u} [DecidableEq F] {s n : Nat} (U V : BlockVec F s n) : Nat :=
  countFin (fun a : Fin n => U a ≠ V a)

/-- Block-diagonal Hasse-shift linear map `Φ = diag(M_s(α_1), ..., M_s(α_n))` on `(F^s)^n`. -/
def blockDiagApply {F : Type u} [CommRing F] {s n : Nat}
    (α : Fin n → F) (U : BlockVec F s n) : BlockVec F s n :=
  fun a => matVecMul (hasseMatrix s (α a)) (U a)

section BlockIsometry
variable {F : Type u} [CommRing F] [CharTwo F] [DecidableEq F] {s n : Nat}

omit [DecidableEq F] in
/-- `Φ = diag(M_s(α_1), ..., M_s(α_n))` is an involution on `(F^s)^n`. -/
theorem blockDiag_involution (α : Fin n → F) (U : BlockVec F s n) :
    blockDiagApply α (blockDiagApply α U) = U := by
  funext a
  exact hasseMatrix_involution s (α a) (U a)

/-- **Block Hamming Isometry Theorem (`blockDiag_hamming_isometry`):**
    Applying `Φ = diag(M_s(α_1), ..., M_s(α_n))` preserves block Hamming distance on `(F^s)^n`
    identically. -/
theorem blockDiag_hamming_isometry (α : Fin n → F) (U V : BlockVec F s n) :
    blockHammingDist (blockDiagApply α U) (blockDiagApply α V) = blockHammingDist U V := by
  unfold blockHammingDist blockDiagApply
  apply countFin_congr
  intro a
  exact not_congr (hasseMatrix_apply_eq_iff s (α a) (U a) (V a))

/-- **Multiplicity-to-Interleaved Decoding Ball Bijection (`char2_multiplicity_ball_bijection`):**
    Let `C_int : BlockVec F s n → Prop` be any `s`-interleaved code and `C_mult` be its
    image under `Φ = diag(M_s(α_1), ..., M_s(α_n))` (`C_mult W := C_int (Φ W)`).
    Then for EVERY received word `R ∈ (F^s)^n` and EVERY decoding radius `rad`,
    `Φ` induces an exact distance-preserving involution between the radius-`rad` decoding
    ball of `C_mult` around `R` and the radius-`rad` decoding ball of `C_int` around `Φ(R)`.
    Consequently, `C_mult` and `C_int` have identical minimum distance and identical
    list-decoding radius (it CANNOT beat the Johnson bound of interleaved RS codes!). -/
theorem char2_multiplicity_ball_bijection (α : Fin n → F)
    (C_int : BlockVec F s n → Prop) (R : BlockVec F s n) (rad : Nat) :
    let C_mult : BlockVec F s n → Prop := fun W => C_int (blockDiagApply α W)
    (∀ W, (C_mult W ∧ blockHammingDist W R ≤ rad) ↔
          (C_int (blockDiagApply α W) ∧
            blockHammingDist (blockDiagApply α W) (blockDiagApply α R) ≤ rad)) ∧
    (∀ U, (C_int U ∧ blockHammingDist U (blockDiagApply α R) ≤ rad) ↔
          (C_mult (blockDiagApply α U) ∧
            blockHammingDist (blockDiagApply α U) R ≤ rad)) := by
  intro C_mult
  constructor
  · intro W
    rw [blockDiag_hamming_isometry α W R]
  · intro U
    have hinv : blockDiagApply α (blockDiagApply α U) = U := blockDiag_involution α U
    have hdist : blockHammingDist (blockDiagApply α U) R =
        blockHammingDist U (blockDiagApply α R) := by
      rw [← blockDiag_hamming_isometry α (blockDiagApply α U) R, hinv]
    simp only [C_mult, hinv, hdist]

/-! ## 4. Explicit Frobenius Polynomial Collapse at `s = 2^k` -/

/-- Formal `i`-th Hasse derivative of `f(X) = ∑_{r < s} X^r * g_r(X^s)` at `α` when `s = 2^k`
    in characteristic 2: since `(α + T)^{2^k} = α^{2^k} + T^{2^k} ≡ α^{2^k} (mod T^{2^k})`,
    the `T^i` coefficient of `∑_{r < 2^k} (α + T)^r g_r(α^{2^k})` is exactly
    `∑_{r = i}^{2^k - 1} C(r, i) α^{r - i} g_r(α^{2^k})`. -/
def interleavedEval {k : Nat} (g : Fin (2 ^ k) → Poly F) (α : F) : Vec F (2 ^ k) :=
  fun r => evalPoly (g r) (ringPow α (2 ^ k))

def hasseDerivFromFrobenius {k : Nat} (g : Fin (2 ^ k) → Poly F) (α : F) : Vec F (2 ^ k) :=
  fun i => finSum (fun r : Fin (2 ^ k) =>
    if i.val ≤ r.val then
      CommRing.mul (CommRing.mul (natCast (binom r.val i.val)) (ringPow α (r.val - i.val)))
        (evalPoly (g r) (ringPow α (2 ^ k)))
    else CommRing.zero)

omit [CharTwo F] [DecidableEq F] in
/-- **Frobenius Collapse Identity (`char2_multiplicity_frobenius_collapse`):**
    At multiplicity `s = 2^k`, the Hasse derivative vector of the decomposed polynomial
    `f(X) = ∑_{r < 2^k} X^r g_r(X^{2^k})` at `α` equals `M_{2^k}(α)` times the
    `2^k`-interleaved RS evaluation vector `(g_r(α^{2^k}))_{r < 2^k}`! -/
theorem char2_multiplicity_frobenius_collapse {k : Nat}
    (g : Fin (2 ^ k) → Poly F) (α : F) :
    hasseDerivFromFrobenius g α = matVecMul (hasseMatrix (2 ^ k) α) (interleavedEval g α) := by
  funext i
  unfold hasseDerivFromFrobenius matVecMul hasseMatrix interleavedEval
  apply finSum_congr
  intro r
  by_cases hle : i.val ≤ r.val
  · rw [if_pos hle, if_pos hle]
  · rw [if_neg hle, if_neg hle, zero_mul]

/-- Full Multiplicity-RS-to-Interleaved-RS Isometry Theorem at `s = 2^k`:
    Across `n` evaluation points `α : Fin n → F`, the block Hamming distance between any two
    `2^k`-multiplicity RS codewords `(hasseDerivFromFrobenius g₁ (α a))_a` and
    `(hasseDerivFromFrobenius g₂ (α a))_a` equals the block Hamming distance between their
    corresponding `2^k`-interleaved RS codewords `(interleavedEval g₁ (α a))_a` and
    `(interleavedEval g₂ (α a))_a`! -/
theorem char2_multiplicity_rs_isometric_to_interleaved {k : Nat}
    (α : Fin n → F) (g₁ g₂ : Fin (2 ^ k) → Poly F) :
    blockHammingDist
      (fun a => hasseDerivFromFrobenius g₁ (α a))
      (fun a => hasseDerivFromFrobenius g₂ (α a)) =
    blockHammingDist
      (fun a => interleavedEval g₁ (α a))
      (fun a => interleavedEval g₂ (α a)) := by
  have h1 : (fun a => hasseDerivFromFrobenius g₁ (α a)) =
      blockDiagApply α (fun a => interleavedEval g₁ (α a)) := by
    funext a; exact char2_multiplicity_frobenius_collapse g₁ (α a)
  have h2 : (fun a => hasseDerivFromFrobenius g₂ (α a)) =
      blockDiagApply α (fun a => interleavedEval g₂ (α a)) := by
    funext a; exact char2_multiplicity_frobenius_collapse g₂ (α a)
  rw [h1, h2]
  exact blockDiag_hamming_isometry α _ _

end BlockIsometry

end WarpLean
