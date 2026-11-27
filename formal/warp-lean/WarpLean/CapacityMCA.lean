import WarpLean.Factor641FRS
import WarpLean.FiatShamirBCS

/-!
# Concrete Finite-`s` Capacity MCA Witness Checker & WARP-then-Wrap Composition

Pure Lean 4 core formalization (zero Mathlib, zero `native_decide`, zero `sorry`,
zero big-`O` asymptotics!) providing the capacity-bound analogue of `CWYZ26`'s integer
`(m, D, B)` witness checker for Folded Reed–Solomon (FRS) list-decoding
(`Guruswami–Rudra` / `Kopparty–Ron-Zewi–Saraf–Wootters` / `Chen–Zhang 2408.15925` /
`Goyal–Guruswami 2025/2054` / `CRT-FRS 2026/2133`):

1. **Exact Finite-`s` Linear-Algebraic FRS Radius & Optimality (Zero Rounding Error):**
   - Exact cross-multiplied integer representation of
       `η(s, r, ρ) = (r / (r + 1)) * (1 - (s / (s - r + 1)) * ρ)`
     and agreement threshold `δ_agree = 1 - η(s, r, ρ)`.
   - `frsAgreeNum_eq`: proves `frsRadiusDen - frsRadiusNum = (s - r + 1) * ρ_den + r * s * ρ_num`.
   - `ValidFRSCert`: machine-checkable finite-`s` certificate predicate checking:
     - `1 ≤ r ≤ s`, positive distance `s * ρ_num < (s - r + 1) * ρ_den`,
     - strict Johnson beating `δ_agree^2 < ρ` (`frsAgreeNum^2 * ρ_den < ρ_num * frsRadiusDen^2`),
     - explicit non-asymptotic MCA error over `2^(fieldBits + mcaGrindBits)` (both Table-1
       `s^2 * N_f = s * N` and ultra-conservative polynomial-method `(r + 1)^2 * s^2 * N_f`),
     - exact integer query-soundness inequality `frsAgreeNum^t * 2^(λ_rbr - g_q) ≤ frsRadiusDen^t`.
2. **Concrete Factor-641 Binary FRS Instantiations (`s = 51`, `N_f = 823,685`) & `s = 64` Comparison:**
   - Proves exact global optimality over ALL `r ∈ {1, ..., 51}`:
     - `s = 51, ρ = 1/4`: optimal **`r* = 9`**, `η = 1089/1720` (`δ_agree = 631/1720 < 1/2`),
       exact tight queries **`t_100 = 125`** (saves 55 vs Johnson), **`t_128 = 164`** (saves 72).
     - `s = 51, ρ = 1/5` (**Factor-641 Binary FRS**): optimal **`r* = 11`**, `η = 847/1230`
       (`δ_agree = 383/1230 < √(1/5)`), exact tight queries **`t_100 = 107`** (saves 49),
       **`t_128 = 141`** (saves 63) — matching Table 1 of `design/track2-keccak-protocol-v1.md`
       to the exact integer!
     - `s = 64, ρ = 1/4` (`r* = 11`, `t_100 = 121`, `t_128 = 158`) and `s = 64, ρ = 1/5`
       (`r* = 12`, `t_100 = 104`, `t_128 = 136`) for direct comparison.
   - Exact non-asymptotic `E256` & `E384` MCA error + tight grinding certificates (`g_mca = 0`
     at 100b QROM over `E256` even under `(r+1)^2 * s * N`; exact `g_mca = 31` / `39` over
     `E256` at 128b QROM, or `g_mca = 0` over `E384`).
3. **Strict Union-Bound Composition for Merkle-Only "WARP-then-Wrap":**
   - `warp_then_wrap_qrom_composition`: `+1` bit of security on inner and wrap layers
     (`ε_in ≤ 2^{-(λ+1)}`, `ε_wrap ≤ 2^{-(λ+1)}`) gives combined QROM error `≤ 2^{-λ}`!
   - `warp_then_wrap_shared_ro_qrom`: shared-Keccak-384 `CDHZ25` composition paying the
     BHT collision term `T^3 / 2^h` ONCE across inner WARP + terminal wrap!
   - Concrete instantiations at **100-bit QROM** and **128-bit QROM**, plus `+1`-query
     certificates (`t = 108` / `t = 142` for Factor-641 FRS) giving the extra `+1` bit of margin!
-/

namespace WarpLean.CapacityMCA

open KeccakWarpParams
open Factor641FRS

/-! ## 1. Exact Finite-`s` Linear-Algebraic FRS Parameter Formulas (Zero Rounding) -/

/-- Exact denominator of `η(s, r, ρ) = (r / (r + 1)) * (1 - (s / (s - r + 1)) * (ρ_num / ρ_den))`. -/
def frsRadiusDen (s r rhoDen : Nat) : Nat :=
  (r + 1) * (s - r + 1) * rhoDen

/-- Exact numerator of `η(s, r, ρ)` (valid whenever `1 ≤ r ≤ s` and `s * ρ_num ≤ (s - r + 1) * ρ_den`). -/
def frsRadiusNum (s r rhoNum rhoDen : Nat) : Nat :=
  r * ((s - r + 1) * rhoDen - s * rhoNum)

/-- Exact numerator of the agreement threshold `δ_agree(s, r, ρ) = 1 - η(s, r, ρ)` over `frsRadiusDen`. -/
def frsAgreeNum (s r rhoNum rhoDen : Nat) : Nat :=
  frsRadiusDen s r rhoDen - frsRadiusNum s r rhoNum rhoDen

/-- Closed-form algebraic identity: `1 - η(s, r, ρ) = ((s - r + 1) * ρ_den + r * s * ρ_num) / frsRadiusDen`. -/
theorem frsAgreeNum_eq (s r rhoNum rhoDen : Nat)
    (hvalid : s * rhoNum ≤ (s - r + 1) * rhoDen) :
    frsAgreeNum s r rhoNum rhoDen = (s - r + 1) * rhoDen + r * (s * rhoNum) := by
  unfold frsAgreeNum frsRadiusDen frsRadiusNum
  have h1 : (r + 1) * (s - r + 1) * rhoDen =
      r * ((s - r + 1) * rhoDen) + (s - r + 1) * rhoDen := by
    rw [Nat.add_mul, Nat.one_mul, Nat.add_mul, Nat.mul_assoc r]
  have h2 : r * ((s - r + 1) * rhoDen - s * rhoNum) + r * (s * rhoNum) =
      r * ((s - r + 1) * rhoDen) := by
    rw [← Nat.mul_add, Nat.sub_add_cancel hvalid]
  omega

/-- Linear-algebraic FRS solution subspace dimension upper bound `dim ≤ r - 1`. -/
def frsSubspaceDim (r : Nat) : Nat := r - 1

/-- Explicit non-asymptotic MCA error numerator (Model A: Table-1 `s * N = s^2 * N_f`). -/
def mcaErrNumLinear (Nf s : Nat) : Nat := s * s * Nf

/-- Explicit non-asymptotic MCA error numerator (Model B: ultra-conservative polynomial-method
    `(r + 1)^2 * s * N = (r + 1)^2 * s^2 * N_f`, zero big-`O`!). -/
def mcaErrNumPoly (Nf s r : Nat) : Nat := (r + 1) * (r + 1) * s * s * Nf

theorem mcaErrNumLinear_le_poly (Nf s r : Nat) :
    mcaErrNumLinear Nf s ≤ mcaErrNumPoly Nf s r := by
  unfold mcaErrNumLinear mcaErrNumPoly
  have h1 : 1 ≤ (r + 1) * (r + 1) := Nat.mul_pos (Nat.succ_pos r) (Nat.succ_pos r)
  have h3 : (r + 1) * (r + 1) * s * s * Nf = ((r + 1) * (r + 1)) * (s * s * Nf) := by
    rw [Nat.mul_assoc ((r + 1) * (r + 1)), Nat.mul_assoc ((r + 1) * (r + 1))]
  rw [h3]
  exact Nat.le_trans (by omega : s * s * Nf ≤ 1 * (s * s * Nf)) (Nat.mul_le_mul_right _ h1)

/-! ## 2. Machine-Checkable Finite-`s` Capacity MCA Certificate -/

/-- Explicit finite-`s` capacity MCA certificate parameters (zero big-`O`, zero floats). -/
structure FRSCapacityParams where
  s : Nat
  r : Nat
  rhoNum : Nat
  rhoDen : Nat
  Nf : Nat
  fieldBits : Nat
  mcaGrindBits : Nat
  queryGrindBits : Nat
  numQueries : Nat
  rbrTargetBits : Nat

/-- Complete finite-`s` capacity MCA soundness certificate predicate:
    1. Valid folding & interpolation range (`1 ≤ r ≤ s`, `0 < ρ_num < ρ_den`, `s * ρ_num < (s - r + 1) * ρ_den`),
    2. **Strictly beats the Johnson bound** `δ_agree < √ρ` (exact integer form `δ_agree^2 * ρ_den < ρ_num * den^2`),
    3. **Non-asymptotic polynomial-method MCA error** clears `2^rbrTargetBits` over `2^(fieldBits + mcaGrindBits)`,
    4. **Exact integer query soundness** `frsAgreeNum^t * 2^(rbrTargetBits - queryGrindBits) ≤ frsRadiusDen^t`. -/
structure ValidFRSCert (p : FRSCapacityParams) : Prop where
  r_pos : 1 ≤ p.r
  r_le_s : p.r ≤ p.s
  rho_pos : 0 < p.rhoNum
  rho_lt_one : p.rhoNum < p.rhoDen
  radius_pos : p.s * p.rhoNum < (p.s - p.r + 1) * p.rhoDen
  beats_johnson :
    frsAgreeNum p.s p.r p.rhoNum p.rhoDen ^ 2 * p.rhoDen <
      p.rhoNum * frsRadiusDen p.s p.r p.rhoDen ^ 2
  mca_poly_clears :
    mcaErrNumPoly p.Nf p.s p.r * 2 ^ p.rbrTargetBits ≤ 2 ^ (p.fieldBits + p.mcaGrindBits)
  query_clears :
    frsAgreeNum p.s p.r p.rhoNum p.rhoDen ^ p.numQueries *
      2 ^ (p.rbrTargetBits - p.queryGrindBits) ≤
      frsRadiusDen p.s p.r p.rhoDen ^ p.numQueries

/-- Any `ValidFRSCert` automatically clears the Table-1 `s * N` MCA bound as well, and
    scales its query soundness to ANY block length `n` and disagreement threshold `k`
    satisfying `(n - k) * frsRadiusDen ≤ frsAgreeNum * n`! -/
theorem ValidFRSCert.implies_linear_mca_and_spot {p : FRSCapacityParams} (h : ValidFRSCert p) :
    mcaErrNumLinear p.Nf p.s * 2 ^ p.rbrTargetBits ≤ 2 ^ (p.fieldBits + p.mcaGrindBits) ∧
    (∀ n k : Nat,
      (n - k) * frsRadiusDen p.s p.r p.rhoDen ≤ frsAgreeNum p.s p.r p.rhoNum p.rhoDen * n →
      (n - k) ^ p.numQueries * 2 ^ (p.rbrTargetBits - p.queryGrindBits) ≤ n ^ p.numQueries) := by
  constructor
  · exact Nat.le_trans
      (Nat.mul_le_mul_right _ (mcaErrNumLinear_le_poly p.Nf p.s p.r))
      h.mca_poly_clears
  · intro n k hratio
    have hden_pos : 0 < frsRadiusDen p.s p.r p.rhoDen := by
      unfold frsRadiusDen
      have h1 : 0 < p.r + 1 := Nat.succ_pos _
      have h2 : 0 < p.s - p.r + 1 := Nat.succ_pos _
      have h3 : 0 < p.rhoDen := Nat.lt_trans h.rho_pos h.rho_lt_one
      exact Nat.mul_pos (Nat.mul_pos h1 h2) h3
    exact spot_check_scale_mono hden_pos hratio h.query_clears

/-! ## 3. Exact Global Optimality of `r*` for `s = 51` and `s = 64` -/

/-- Exact rational comparison `η(s, r₁, ρ) ≤ η(s, r₂, ρ)` via cross-multiplication. -/
def etaLe (s r₁ r₂ rhoNum rhoDen : Nat) : Bool :=
  decide (frsRadiusNum s r₁ rhoNum rhoDen * frsRadiusDen s r₂ rhoDen ≤
    frsRadiusNum s r₂ rhoNum rhoDen * frsRadiusDen s r₁ rhoDen)

/-- **Global Optimality for `s = 51, ρ = 1/4`:** `r* = 9` maximizes `η(51, r, 1/4)` over ALL
    `r ∈ {1, ..., 51}`, achieving exact `η = 1089 / 1720` (`δ_agree = 631 / 1720 < 1/2`)! -/
theorem optimal_r_s51_r14 :
    (∀ r : Fin 51, etaLe 51 (r.val + 1) 9 1 4 = true) ∧
    frsRadiusNum 51 9 1 4 * 1720 = 1089 * frsRadiusDen 51 9 4 ∧
    frsAgreeNum 51 9 1 4 * 1720 = 631 * frsRadiusDen 51 9 4 ∧
    frsAgreeNum 51 9 1 4 ^ 2 * 4 < 1 * frsRadiusDen 51 9 4 ^ 2 := by
  decide

/-- **Global Optimality for Factor-641 `s = 51, ρ = 1/5`:** `r* = 11` maximizes `η(51, r, 1/5)`
    over ALL `r ∈ {1, ..., 51}`, achieving exact `η = 847 / 1230` (`δ_agree = 383 / 1230 < √(1/5)`)! -/
theorem optimal_r_s51_r15 :
    (∀ r : Fin 51, etaLe 51 (r.val + 1) 11 1 5 = true) ∧
    frsRadiusNum 51 11 1 5 * 1230 = 847 * frsRadiusDen 51 11 5 ∧
    frsAgreeNum 51 11 1 5 * 1230 = 383 * frsRadiusDen 51 11 5 ∧
    frsAgreeNum 51 11 1 5 ^ 2 * 5 < 1 * frsRadiusDen 51 11 5 ^ 2 := by
  decide

/-- **Global Optimality for `s = 64` (Comparison):**
    - `ρ = 1/4`: `r* = 11`, exact `η = 209 / 324` (`δ_agree = 115 / 324 < 1/2`),
    - `ρ = 1/5`: `r* = 12`, exact `η = 2412 / 3445` (`δ_agree = 1033 / 3445 < √(1/5)`). -/
theorem optimal_r_s64 :
    (∀ r : Fin 64, etaLe 64 (r.val + 1) 11 1 4 = true) ∧
    frsRadiusNum 64 11 1 4 * 324 = 209 * frsRadiusDen 64 11 4 ∧
    frsAgreeNum 64 11 1 4 * 324 = 115 * frsRadiusDen 64 11 4 ∧
    (∀ r : Fin 64, etaLe 64 (r.val + 1) 12 1 5 = true) ∧
    frsRadiusNum 64 12 1 5 * 3445 = 2412 * frsRadiusDen 64 12 5 ∧
    frsAgreeNum 64 12 1 5 * 3445 = 1033 * frsRadiusDen 64 12 5 := by
  decide

/-! ## 4. Concrete Factor-641 (`s = 51, N_f = 823,685`) Certificates (100b & 128b QROM) -/

/-- Helper: scale reduced fraction `a / b` query bound to unreduced `frsAgreeNum / frsRadiusDen`. -/
theorem query_bound_from_reduced {a b num den t target : Nat}
    (hb : 0 < b)
    (heq : num * b = a * den)
    (hbase : a ^ t * target ≤ b ^ t) :
    num ^ t * target ≤ den ^ t := by
  have hpow : (num * b) ^ t = (a * den) ^ t := congrArg (· ^ t) heq
  rw [Nat.mul_pow, Nat.mul_pow] at hpow
  have h1 : num ^ t * target * b ^ t ≤ den ^ t * b ^ t := by
    calc
      num ^ t * target * b ^ t
          = num ^ t * b ^ t * target := by rw [Nat.mul_right_comm]
      _ = a ^ t * den ^ t * target := by rw [hpow]
      _ = (a ^ t * target) * den ^ t := by rw [Nat.mul_right_comm]
      _ ≤ b ^ t * den ^ t := Nat.mul_le_mul_right (den ^ t) hbase
      _ = den ^ t * b ^ t := Nat.mul_comm _ _
  exact Nat.le_of_mul_le_mul_right h1 (Nat.pow_pos hb)

/-- Concrete Factor-641 `s = 51, r* = 11, ρ = 1/5`, **100-bit QROM** (`E256`, **0 MCA grind**, `t = 107`). -/
def certFactor641_r15_100b : FRSCapacityParams where
  s := 51
  r := 11
  rhoNum := 1
  rhoDen := 5
  Nf := 823685
  fieldBits := 256
  mcaGrindBits := 0
  queryGrindBits := 20
  numQueries := 107
  rbrTargetBits := 200

/-- Concrete Factor-641 `s = 51, r* = 11, ρ = 1/5`, **128-bit QROM** over **`E384`** (**0 MCA grind**, `t = 141`). -/
def certFactor641_r15_128b_E384 : FRSCapacityParams where
  s := 51
  r := 11
  rhoNum := 1
  rhoDen := 5
  Nf := 823685
  fieldBits := 384
  mcaGrindBits := 0
  queryGrindBits := 20
  numQueries := 141
  rbrTargetBits := 256

/-- Concrete Factor-641 `s = 51, r* = 11, ρ = 1/5`, **128-bit QROM** over **`E256`** with
    exact non-asymptotic MCA grinding **`g_mca = 39`** bits (`t = 141`). -/
def certFactor641_r15_128b_E256 : FRSCapacityParams where
  s := 51
  r := 11
  rhoNum := 1
  rhoDen := 5
  Nf := 823685
  fieldBits := 256
  mcaGrindBits := 39
  queryGrindBits := 20
  numQueries := 141
  rbrTargetBits := 256

/-- Concrete `s = 51, r* = 9, ρ = 1/4`, **100-bit QROM** (`E256`, **0 MCA grind**, `t = 125`). -/
def certS51_r14_100b : FRSCapacityParams where
  s := 51
  r := 9
  rhoNum := 1
  rhoDen := 4
  Nf := 823685
  fieldBits := 256
  mcaGrindBits := 0
  queryGrindBits := 20
  numQueries := 125
  rbrTargetBits := 200

/-- Concrete `s = 51, r* = 9, ρ = 1/4`, **128-bit QROM** (`E384`, **0 MCA grind**, `t = 164`). -/
def certS51_r14_128b_E384 : FRSCapacityParams where
  s := 51
  r := 9
  rhoNum := 1
  rhoDen := 4
  Nf := 823685
  fieldBits := 384
  mcaGrindBits := 0
  queryGrindBits := 20
  numQueries := 164
  rbrTargetBits := 256

/-- Pure algebraic power bound `c * 2^a ≤ 2^b` via `c ≤ 2^k` and `k + a ≤ b`. -/
theorem mca_pow_bound {c k a b : Nat} (hc : c ≤ 2 ^ k) (hsum : k + a ≤ b) :
    c * 2 ^ a ≤ 2 ^ b :=
  Nat.le_trans (Nat.mul_le_mul_right (2 ^ a) hc) (KeccakWarpTreeParams.two_pow_mul_le hsum)

/-- Pure algebraic helper factoring `2^k` out of `(b * 2^k)^t` without expanding `2^(k * t)`. -/
theorem pow_factor_two_le {a b k t p q : Nat} (hpq : p + q = k * t)
    (hred : a ^ t ≤ b ^ t * 2 ^ p) :
    a ^ t * 2 ^ q ≤ (b * 2 ^ k) ^ t := by
  rw [Nat.mul_pow, ← Nat.pow_mul, ← hpq, Nat.pow_add, ← Nat.mul_assoc]
  exact Nat.mul_le_mul_right (2 ^ q) hred

/-- Dual strict helper proving `¬ (a^t * 2^q ≤ (b * 2^k)^t)` without expanding `2^(k * t)`. -/
theorem pow_factor_two_not_le {a b k t p q : Nat} (hpq : p + q = k * t)
    (hgt : b ^ t * 2 ^ p < a ^ t) :
    ¬ (a ^ t * 2 ^ q ≤ (b * 2 ^ k) ^ t) := by
  rw [Nat.mul_pow, ← Nat.pow_mul, ← hpq, Nat.pow_add, ← Nat.mul_assoc]
  intro hle
  have hle' := Nat.le_of_mul_le_mul_right hle (Nat.pow_pos (by decide))
  omega

/-- Exact query-count tightness for Factor-641 `s = 51, r* = 11, ρ = 1/5`:
    - 100b QROM (`2^180`): **`t = 107`** clears, **`t = 106`** fails!
    - 128b QROM (`2^236`): **`t = 141`** clears, **`t = 140`** fails! -/
theorem factor641_r15_query_tight :
    383 ^ 107 * 2 ^ 180 ≤ 1230 ^ 107 ∧
    ¬ (383 ^ 106 * 2 ^ 180 ≤ 1230 ^ 106) ∧
    383 ^ 141 * 2 ^ 236 ≤ 1230 ^ 141 ∧
    ¬ (383 ^ 140 * 2 ^ 236 ≤ 1230 ^ 140) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · -- `383^107 * 2^180 ≤ 1230^107 = 615^107 * 2^107` ⟺ `383^107 * 2^73 ≤ 615^107`
    have hred : 383 ^ 107 * 2 ^ 73 ≤ 615 ^ 107 := by decide
    have h1230 : (1230 : Nat) ^ 107 = 615 ^ 107 * 2 ^ 107 := by
      change (615 * 2) ^ 107 = _; exact Nat.mul_pow 615 2 107
    have h180 : (2 : Nat) ^ 180 = 2 ^ 73 * 2 ^ 107 := by rw [← Nat.pow_add]
    rw [h1230, h180, ← Nat.mul_assoc]
    exact Nat.mul_le_mul_right (2 ^ 107) hred
  · have hgt : 615 ^ 106 < 383 ^ 106 * 2 ^ 74 := by decide
    have h1230 : (1230 : Nat) ^ 106 = 615 ^ 106 * 2 ^ 106 := by
      change (615 * 2) ^ 106 = _; exact Nat.mul_pow 615 2 106
    have h180 : (2 : Nat) ^ 180 = 2 ^ 74 * 2 ^ 106 := by rw [← Nat.pow_add]
    rw [h1230, h180, ← Nat.mul_assoc]
    intro hle
    have hle' := Nat.le_of_mul_le_mul_right hle (Nat.pow_pos (by decide))
    omega
  · have hred : 383 ^ 141 * 2 ^ 95 ≤ 615 ^ 141 := by decide
    have h1230 : (1230 : Nat) ^ 141 = 615 ^ 141 * 2 ^ 141 := by
      change (615 * 2) ^ 141 = _; exact Nat.mul_pow 615 2 141
    have h236 : (2 : Nat) ^ 236 = 2 ^ 95 * 2 ^ 141 := by rw [← Nat.pow_add]
    rw [h1230, h236, ← Nat.mul_assoc]
    exact Nat.mul_le_mul_right (2 ^ 141) hred
  · have hgt : 615 ^ 140 < 383 ^ 140 * 2 ^ 96 := by decide
    have h1230 : (1230 : Nat) ^ 140 = 615 ^ 140 * 2 ^ 140 := by
      change (615 * 2) ^ 140 = _; exact Nat.mul_pow 615 2 140
    have h236 : (2 : Nat) ^ 236 = 2 ^ 96 * 2 ^ 140 := by rw [← Nat.pow_add]
    rw [h1230, h236, ← Nat.mul_assoc]
    intro hle
    have hle' := Nat.le_of_mul_le_mul_right hle (Nat.pow_pos (by decide))
    omega

/-- Exact query-count tightness for `s = 51, r* = 9, ρ = 1/4`:
    - 100b QROM (`2^180`): **`t = 125`** clears, **`t = 124`** fails!
    - 128b QROM (`2^236`): **`t = 164`** clears, **`t = 163`** fails! -/
theorem s51_r14_query_tight :
    631 ^ 125 * 2 ^ 180 ≤ 1720 ^ 125 ∧
    ¬ (631 ^ 124 * 2 ^ 180 ≤ 1720 ^ 124) ∧
    631 ^ 164 * 2 ^ 236 ≤ 1720 ^ 164 ∧
    ¬ (631 ^ 163 * 2 ^ 236 ≤ 1720 ^ 163) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact pow_factor_two_le (b := 215) (k := 3) (p := 195) (by decide) (by decide)
  · exact pow_factor_two_not_le (b := 215) (k := 3) (p := 192) (by decide) (by decide)
  · exact pow_factor_two_le (b := 215) (k := 3) (p := 256) (by decide) (by decide)
  · exact pow_factor_two_not_le (b := 215) (k := 3) (p := 253) (by decide) (by decide)

/-- Exact query comparison for `s = 64` (`r* = 11, ρ = 1/4 → t_100 = 121, t_128 = 158`;
    `r* = 12, ρ = 1/5 → t_100 = 104, t_128 = 136`). -/
theorem s64_query_bounds :
    115 ^ 121 * 2 ^ 180 ≤ 324 ^ 121 ∧
    115 ^ 158 * 2 ^ 236 ≤ 324 ^ 158 ∧
    1033 ^ 104 * 2 ^ 180 ≤ 3445 ^ 104 ∧
    1033 ^ 136 * 2 ^ 236 ≤ 3445 ^ 136 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact pow_factor_two_le (b := 81) (k := 2) (p := 62) (by decide) (by decide)
  · exact pow_factor_two_le (b := 81) (k := 2) (p := 80) (by decide) (by decide)
  · decide
  · decide

/-- **Kernel-Verified Certificate 1:** Factor-641 Binary FRS (`s = 51, r* = 11, ρ = 1/5`),
    **100-bit QROM** over `E256 = GF(2^256)` with **ZERO MCA grinding** and **`t = 107`** queries! -/
theorem valid_cert_factor641_r15_100b : ValidFRSCert certFactor641_r15_100b where
  r_pos := by decide
  r_le_s := by decide
  rho_pos := by decide
  rho_lt_one := by decide
  radius_pos := by decide
  beats_johnson := by decide
  mca_poly_clears := mca_pow_bound (k := 39) (by decide) (by decide)
  query_clears :=
    query_bound_from_reduced (a := 383) (b := 1230) (by decide) (by decide)
      factor641_r15_query_tight.1

/-- **Kernel-Verified Certificate 2:** Factor-641 Binary FRS (`s = 51, r* = 11, ρ = 1/5`),
    **128-bit QROM** over `E384 = GF(2^384)` with **ZERO MCA grinding** and **`t = 141`** queries! -/
theorem valid_cert_factor641_r15_128b_E384 : ValidFRSCert certFactor641_r15_128b_E384 where
  r_pos := by decide
  r_le_s := by decide
  rho_pos := by decide
  rho_lt_one := by decide
  radius_pos := by decide
  beats_johnson := by decide
  mca_poly_clears := mca_pow_bound (k := 39) (by decide) (by decide)
  query_clears :=
    query_bound_from_reduced (a := 383) (b := 1230) (by decide) (by decide)
      factor641_r15_query_tight.2.2.1

/-- **Kernel-Verified Certificate 3:** Factor-641 Binary FRS (`s = 51, r* = 11, ρ = 1/5`),
    **128-bit QROM** over **`E256 = GF(2^256)`** with exact non-asymptotic **`g_mca = 39`** bits! -/
theorem valid_cert_factor641_r15_128b_E256 : ValidFRSCert certFactor641_r15_128b_E256 where
  r_pos := by decide
  r_le_s := by decide
  rho_pos := by decide
  rho_lt_one := by decide
  radius_pos := by decide
  beats_johnson := by decide
  mca_poly_clears := mca_pow_bound (k := 39) (by decide) (by decide)
  query_clears :=
    query_bound_from_reduced (a := 383) (b := 1230) (by decide) (by decide)
      factor641_r15_query_tight.2.2.1

/-- **Tightness of `E256` 128-bit QROM MCA Grinding Bits (Zero Big-`O`!):**
    At `s = 51, r* = 11, N_f = 823,685` over `E256` (`2^256`) targeting 256-bit RBR:
    - Table-1 linear MCA (`s^2 * N_f`): exact minimum grind is **`31` bits** (`30` fails!),
    - Polynomial-method MCA (`(r+1)^2 * s^2 * N_f`): exact minimum grind is **`39` bits** (`38` fails!). -/
theorem e256_128b_mca_grind_tight :
    mcaErrNumLinear 823685 51 ≤ 2 ^ 31 ∧
    2 ^ 30 < mcaErrNumLinear 823685 51 ∧
    mcaErrNumPoly 823685 51 11 ≤ 2 ^ 39 ∧
    2 ^ 38 < mcaErrNumPoly 823685 51 11 := by
  decide

/-- **Kernel-Verified Certificate 4:** `s = 51, r* = 9, ρ = 1/4`, **100-bit QROM** (`E256`,
    **0 MCA grind**, **`t = 125`** queries — saves 55 vs Johnson!). -/
theorem valid_cert_s51_r14_100b : ValidFRSCert certS51_r14_100b where
  r_pos := by decide
  r_le_s := by decide
  rho_pos := by decide
  rho_lt_one := by decide
  radius_pos := by decide
  beats_johnson := by decide
  mca_poly_clears := mca_pow_bound (k := 38) (by decide) (by decide)
  query_clears :=
    query_bound_from_reduced (a := 631) (b := 1720) (by decide) (by decide)
      s51_r14_query_tight.1

/-- **Kernel-Verified Certificate 5:** `s = 51, r* = 9, ρ = 1/4`, **128-bit QROM** (`E384`,
    **0 MCA grind**, **`t = 164`** queries — saves 72 vs Johnson!). -/
theorem valid_cert_s51_r14_128b_E384 : ValidFRSCert certS51_r14_128b_E384 where
  r_pos := by decide
  r_le_s := by decide
  rho_pos := by decide
  rho_lt_one := by decide
  radius_pos := by decide
  beats_johnson := by decide
  mca_poly_clears := mca_pow_bound (k := 38) (by decide) (by decide)
  query_clears :=
    query_bound_from_reduced (a := 631) (b := 1720) (by decide) (by decide)
      s51_r14_query_tight.2.2.1

/-! ## 5. Strict Union-Bound Composition for Merkle-Only "WARP-then-Wrap" -/

/-- **Theorem (`warp_then_wrap_qrom_composition`):**
    Exact integer union-bound composition for Merkle-only "WARP-then-Wrap":
    if the inner proof has QROM soundness error `num_in / den_in ≤ 2^{-(λ + 1)}`
    and the terminal wrap proof (over the same `E256` + Keccak-384) has QROM soundness
    error `num_wr / den_wr ≤ 2^{-(λ + 1)}`, then the combined union-bound QROM soundness
    error `(num_in * den_wr + num_wr * den_in) / (den_in * den_wr)` is strictly `≤ 2^{-λ}`!
    Adding just **+1 bit** to each layer preserves full `λ`-bit PQ QROM security with
    ZERO degradation! -/
theorem warp_then_wrap_qrom_composition {num_in den_in num_wr den_wr lam : Nat}
    (hin : num_in * 2 ^ (lam + 1) ≤ den_in)
    (hwr : num_wr * 2 ^ (lam + 1) ≤ den_wr) :
    (num_in * den_wr + num_wr * den_in) * 2 ^ lam ≤ den_in * den_wr := by
  have hpow : 2 ^ (lam + 1) = 2 ^ lam * 2 := Nat.pow_succ 2 lam
  rw [hpow, ← Nat.mul_assoc] at hin hwr
  have h1 : (num_in * 2 ^ lam * den_wr) * 2 ≤ den_in * den_wr := by
    rw [Nat.mul_right_comm (num_in * 2 ^ lam) den_wr 2]
    exact Nat.mul_le_mul_right den_wr hin
  have h2 : (num_wr * 2 ^ lam * den_in) * 2 ≤ den_in * den_wr := by
    rw [Nat.mul_right_comm (num_wr * 2 ^ lam) den_in 2, Nat.mul_comm den_in den_wr]
    exact Nat.mul_le_mul_right den_in hwr
  have hsum : ((num_in * den_wr + num_wr * den_in) * 2 ^ lam) * 2 ≤ (den_in * den_wr) * 2 := by
    have hlhs : ((num_in * den_wr + num_wr * den_in) * 2 ^ lam) * 2 =
        (num_in * 2 ^ lam * den_wr) * 2 + (num_wr * 2 ^ lam * den_in) * 2 := by
      rw [Nat.add_mul, Nat.add_mul, Nat.mul_right_comm num_in den_wr (2 ^ lam),
          Nat.mul_right_comm num_wr den_in (2 ^ lam)]
    have hrhs : (den_in * den_wr) * 2 = den_in * den_wr + den_in * den_wr := by omega
    rw [hlhs, hrhs]
    exact Nat.add_le_add h1 h2
  omega

/-- **Shared-RO `CDHZ25` Composition (`warp_then_wrap_shared_ro_qrom`):**
    When inner WARP and terminal Wrap share the SAME Keccak-384 random oracle (`h = 384`),
    the BHT collision term `T^3 / 2^h` is paid **ONCE** across the entire composed protocol!
    If `4 * T^2 * ε_in ≤ 1`, `4 * T^2 * ε_wr ≤ 1`, and `2 * T^3 ≤ 2^h`, then:
      `T^2 * (ε_in + ε_wr) + T^3 / 2^h ≤ 1` (exact integer form!). -/
theorem warp_then_wrap_shared_ro_qrom {T h num_in den_in num_wr den_wr : Nat}
    (hin : 4 * (T ^ 2 * num_in) ≤ den_in)
    (hwr : 4 * (T ^ 2 * num_wr) ≤ den_wr)
    (hbht : 2 * T ^ 3 ≤ 2 ^ h) :
    T ^ 2 * (num_in * den_wr + num_wr * den_in) * 2 ^ h + T ^ 3 * (den_in * den_wr) ≤
      (den_in * den_wr) * 2 ^ h := by
  have h1 : 4 * (T ^ 2 * (num_in * den_wr)) ≤ den_in * den_wr := by
    have : 4 * (T ^ 2 * (num_in * den_wr)) = (4 * (T ^ 2 * num_in)) * den_wr := by
      rw [Nat.mul_assoc, Nat.mul_assoc]
    rw [this]
    exact Nat.mul_le_mul_right den_wr hin
  have h2 : 4 * (T ^ 2 * (num_wr * den_in)) ≤ den_in * den_wr := by
    have : 4 * (T ^ 2 * (num_wr * den_in)) = (4 * (T ^ 2 * num_wr)) * den_in := by
      rw [Nat.mul_assoc, Nat.mul_assoc]
    rw [this, Nat.mul_comm den_in den_wr]
    exact Nat.mul_le_mul_right den_in hwr
  have hrbr : 2 * (T ^ 2 * (num_in * den_wr + num_wr * den_in)) ≤ den_in * den_wr := by
    have h4 : 4 * (T ^ 2 * (num_in * den_wr + num_wr * den_in)) ≤ 2 * (den_in * den_wr) := by
      rw [Nat.mul_add, Nat.mul_add]
      have h2x : 2 * (den_in * den_wr) = den_in * den_wr + den_in * den_wr := by omega
      rw [h2x]
      exact Nat.add_le_add h1 h2
    omega
  have hterm1 : 2 * (T ^ 2 * (num_in * den_wr + num_wr * den_in) * 2 ^ h) ≤
      (den_in * den_wr) * 2 ^ h := by
    rw [← Nat.mul_assoc]
    exact Nat.mul_le_mul_right (2 ^ h) hrbr
  have hterm2 : 2 * (T ^ 3 * (den_in * den_wr)) ≤ (den_in * den_wr) * 2 ^ h := by
    rw [← Nat.mul_assoc, Nat.mul_comm (2 * T ^ 3) (den_in * den_wr)]
    exact Nat.mul_le_mul_left (den_in * den_wr) hbht
  have hsum : 2 * (T ^ 2 * (num_in * den_wr + num_wr * den_in) * 2 ^ h +
      T ^ 3 * (den_in * den_wr)) ≤ 2 * ((den_in * den_wr) * 2 ^ h) := by
    rw [Nat.mul_add]
    have h2x : 2 * ((den_in * den_wr) * 2 ^ h) =
        (den_in * den_wr) * 2 ^ h + (den_in * den_wr) * 2 ^ h := by omega
    rw [h2x]
    exact Nat.add_le_add hterm1 hterm2
  omega

/-- **Concrete +1-Bit Wrap Margin for Factor-641 Binary FRS (`s = 51, r* = 11, ρ = 1/5`):**
    Adding just **+1 L0 query** (`107 → 108` for 100b QROM, `141 → 142` for 128b QROM)
    clears the extra +1 bit required by `warp_then_wrap_qrom_composition` (`2^181` / `2^237`)! -/
theorem factor641_r15_wrap_plus1bit_queries :
    383 ^ 108 * 2 ^ (201 - 20) ≤ 1230 ^ 108 ∧
    383 ^ 142 * 2 ^ (257 - 20) ≤ 1230 ^ 142 := by
  constructor
  · have hred : 383 ^ 108 * 2 ^ 73 ≤ 615 ^ 108 := by decide
    have h1230 : (1230 : Nat) ^ 108 = 615 ^ 108 * 2 ^ 108 := by
      change (615 * 2) ^ 108 = _; exact Nat.mul_pow 615 2 108
    have h181 : (2 : Nat) ^ (201 - 20) = 2 ^ 73 * 2 ^ 108 := by rw [← Nat.pow_add]
    rw [h1230, h181, ← Nat.mul_assoc]
    exact Nat.mul_le_mul_right (2 ^ 108) hred
  · have hred : 383 ^ 142 * 2 ^ 95 ≤ 615 ^ 142 := by decide
    have h1230 : (1230 : Nat) ^ 142 = 615 ^ 142 * 2 ^ 142 := by
      change (615 * 2) ^ 142 = _; exact Nat.mul_pow 615 2 142
    have h237 : (2 : Nat) ^ (257 - 20) = 2 ^ 95 * 2 ^ 142 := by rw [← Nat.pow_add]
    rw [h1230, h237, ← Nat.mul_assoc]
    exact Nat.mul_le_mul_right (2 ^ 142) hred

/-- **Concrete 100-bit & 128-bit PQ QROM Instantiations of WARP-then-Wrap Composition:**
    Preserves full 100-bit and 128-bit QROM security across inner WARP + terminal wrap
    with only +1 bit of margin per layer! -/
theorem warp_then_wrap_100b_qrom {num_in den_in num_wr den_wr : Nat}
    (hin : num_in * 2 ^ 101 ≤ den_in) (hwr : num_wr * 2 ^ 101 ≤ den_wr) :
    (num_in * den_wr + num_wr * den_in) * 2 ^ 100 ≤ den_in * den_wr :=
  warp_then_wrap_qrom_composition hin hwr

theorem warp_then_wrap_128b_qrom {num_in den_in num_wr den_wr : Nat}
    (hin : num_in * 2 ^ 129 ≤ den_in) (hwr : num_wr * 2 ^ 129 ≤ den_wr) :
    (num_in * den_wr + num_wr * den_in) * 2 ^ 128 ≤ den_in * den_wr :=
  warp_then_wrap_qrom_composition hin hwr

end WarpLean.CapacityMCA
