import WarpLean.Char2Multiplicity
import WarpLean.CapacityMCA

/-!
# Batched Single-GKR Random Linear Combination Soundness (`Keccak-WARP-v1`)

Pure Lean 4 core formalization (zero Mathlib, zero `native_decide`, zero `sorry`)
proving the soundness of collapsing `M` separate Depth-12 Keccak GKR transcripts into
ONE Batched Single-GKR transcript via Vandermonde random linear combination
  `∑_{m=0}^{M-1} γ^m * P_m`
with random challenge `γ ∈ E256 = GF(2^256)`:

1. **Vandermonde RLC Polynomial Equivalence:**
   - `vandermondeCombine γ vals := ∑_{m : Fin M} γ^m * vals m`
   - `vecToPoly vals`: little-endian polynomial of length `M` (degree `≤ M - 1`)
   - `evalPoly_vecToPoly`: `evalPoly (vecToPoly vals) γ = vandermondeCombine γ vals`.
2. **RLC Root-Counting Soundness (`batched_gkr_rlc_root_bound`):**
   - If two claim vectors `a, b : Fin M → F` differ at ANY coordinate `m : Fin M`, then
     `Q(γ) = ∑_m γ^m (a_m - b_m)` is a nonzero polynomial of degree `≤ M - 1`, hence by
     our Ruffini root-counting theorem (`poly_root_count_le`), `vandermondeCombine γ a = vandermondeCombine γ b`
     for **at most `M - 1`** challenges `γ` in any finite field subset `dom : Fin q → F`!
3. **Batched GKR + Sumcheck Union-Bound Composition (`batched_gkr_total_rbr_bound`):**
   - Composing `M`-batch RLC (error `(M - 1) / q`) with adaptive `μ`-round degree-`≤ d`
     sumcheck (error `μ * d / q`) yields exact total accepting `(γ, r_1, ..., r_μ)` count:
       `totalAccepting * q ≤ (M - 1 + μ * d) * totalChallenges q (μ + 1)`
     (exact rational RBR error `≤ (M - 1 + μ * d) / q` for ALL `μ ≥ 0`!).
   - `batched_gkr_multilayer_rbr`: generalizes cleanly to `L` GKR layers + wiring sumcheck.
4. **Concrete `Keccak-WARP-v1` Instantiation (`M = 8`, `E256 = GF(2^256)`):**
   - `keccak_warp_m8_batched_gkr_100b_128b`:
     - Pure RLC error for `M = 8`: `7 / 2^256 < 2^{-253}` (`7 * 2^253 ≤ 2^256`).
     - Combined `M = 8` RLC + 12 layers of Keccak GKR (`12 * 20 * 3 = 720`) + wiring sumcheck
       (`24 * 2 = 48`) = `775 / 2^256 < 1024 / 2^256 = 2^{-246}`:
       - Clears **100-bit QROM (`200`-bit RBR) with 46 bits of headroom (`0` grinding!)**,
       - Clears **128-bit QROM (`256`-bit RBR) with exact minimum `10` bits of PoW grinding**
         (`9` bits fails; matching `Keccak-WARP-v1`'s 10-bit fold grind!),
       - Pure RLC challenge clears `256`-bit RBR with exact minimum `3` bits of grinding (`2` fails!).
-/

namespace WarpLean

/-! ## 1. Vandermonde RLC and Polynomial Equivalence -/

section VandermondeRLC
variable {F : Type u} [CommRing F]

/-- Vandermonde random linear combination `∑_{m : Fin M} γ^m * vals m`. -/
def vandermondeCombine {M : Nat} (γ : F) (vals : Fin M → F) : F :=
  finSum (fun m : Fin M => CommRing.mul (ringPow γ m.val) (vals m))

/-- Little-endian polynomial with coefficient list `[vals 0, vals 1, ..., vals (M - 1)]`. -/
def vecToPoly : {M : Nat} → (Fin M → F) → Poly F
  | 0, _ => []
  | _ + 1, v => v ⟨0, Nat.zero_lt_succ _⟩ :: vecToPoly (tailFin v)

omit [CommRing F] in
theorem vecToPoly_length : {M : Nat} → (v : Fin M → F) → (vecToPoly v).length = M
  | 0, _ => rfl
  | _ + 1, v => by
    simp only [vecToPoly, List.length_cons, vecToPoly_length (tailFin v)]

theorem allZero_vecToPoly_iff :
    {M : Nat} → (v : Fin M → F) → (allZero (vecToPoly v) ↔ ∀ m : Fin M, v m = CommRing.zero)
  | 0, _ =>
    ⟨fun _ m => Fin.elim0 m, fun _ => trivial⟩
  | _ + 1, v => by
    simp only [vecToPoly, allZero, allZero_vecToPoly_iff (tailFin v)]
    constructor
    · intro ⟨h0, htail⟩ m
      match m with
      | ⟨0, _⟩ => exact h0
      | ⟨k + 1, hk⟩ => exact htail ⟨k, Nat.lt_of_succ_lt_succ hk⟩
    · intro hall
      exact ⟨hall ⟨0, Nat.zero_lt_succ _⟩, fun k => hall ⟨k.val + 1, Nat.succ_lt_succ k.isLt⟩⟩

/-- **Exact Polynomial Identity (`evalPoly_vecToPoly`):**
    Evaluating `vecToPoly v` at `γ` equals `vandermondeCombine γ v`. -/
theorem evalPoly_vecToPoly :
    {M : Nat} → (γ : F) → (v : Fin M → F) →
    evalPoly (vecToPoly v) γ = vandermondeCombine γ v
  | 0, _, _ => rfl
  | _ + 1, γ, v => by
    simp only [vecToPoly, evalPoly, evalPoly_vecToPoly γ (tailFin v)]
    unfold vandermondeCombine
    rw [finSum_succ_first]
    simp only [ringPow_zero, CommRing.one_mul, tailFin]
    congr 1
    rw [finSum_smul]
    apply finSum_congr
    intro k
    rw [← CommRing.mul_assoc]
    rfl

/-- Linearity of `vandermondeCombine` under coordinate-wise subtraction. -/
theorem vandermondeCombine_sub {M : Nat} (γ : F) (a b : Fin M → F) :
    CommRing.sub (vandermondeCombine γ a) (vandermondeCombine γ b) =
      vandermondeCombine γ (fun m => CommRing.sub (a m) (b m)) := by
  unfold vandermondeCombine
  induction M with
  | zero => simp [finSum, sub_self]
  | succ M ih =>
    simp only [finSum, Fin.val_castSucc]
    rw [← ih (fun m => a m.castSucc) (fun m => b m.castSucc), mul_sub, sub_add_sub]

end VandermondeRLC

/-! ## 2. Batched GKR RLC Root-Counting Soundness -/

/-- **RLC Soundness Theorem (`batched_gkr_rlc_root_bound`):**
    If two claim vectors `a, b : Fin M → F` over a field `F` differ at ANY coordinate `m`,
    then `Q(γ) = ∑_m γ^m (a_m - b_m)` is a nonzero polynomial of degree `≤ M - 1`, so
    `vandermondeCombine γ a = vandermondeCombine γ b` holds for **at most `M - 1`**
    challenges `γ` in any finite subset `dom : Fin q → F`. -/
theorem batched_gkr_rlc_root_bound {F : Type u} [Field F] [DecidableEq F] {q M : Nat}
    (dom : Fin q → F) (hinj : ∀ i j, dom i = dom j → i = j)
    (a b : Fin M → F) (hdiff : ∃ m : Fin M, a m ≠ b m) :
    countFin (fun i : Fin q => vandermondeCombine (dom i) a = vandermondeCombine (dom i) b) ≤
      M - 1 := by
  obtain ⟨m₀, hm₀⟩ := hdiff
  have hMpos : 0 < M := Nat.lt_of_le_of_lt (Nat.zero_le m₀.val) m₀.isLt
  let dvec : Fin M → F := fun m => CommRing.sub (a m) (b m)
  let Q : Poly F := vecToPoly dvec
  have hlen : Q.length ≤ (M - 1) + 1 := by
    have hl : Q.length = M := vecToPoly_length dvec
    omega
  have hnz : ¬ allZero Q := by
    intro hz
    have hall := (allZero_vecToPoly_iff dvec).mp hz
    have hsub0 : CommRing.sub (a m₀) (b m₀) = CommRing.zero := hall m₀
    exact hm₀ ((sub_eq_zero_iff (a m₀) (b m₀)).mp hsub0)
  have hcongr :
      countFin (fun i : Fin q => vandermondeCombine (dom i) a = vandermondeCombine (dom i) b) =
      countFin (fun i : Fin q => evalPoly Q (dom i) = CommRing.zero) := by
    apply countFin_congr
    intro i
    rw [evalPoly_vecToPoly (dom i) dvec, ← vandermondeCombine_sub, sub_eq_zero_iff]
  rw [hcongr]
  exact poly_root_count_le dom hinj (M - 1) Q hlen hnz

/-! ## 3. Batched Single-GKR + Sumcheck Union-Bound Composition -/

/-- Predicate that a combined `(γ, r_1, ..., r_μ)` challenge tuple (`Fin (μ + 1) → Fin q`,
    where index `0` is the RLC challenge `γ` and `tailFin` is the `μ`-round sumcheck vector)
    causes the batched GKR sumcheck verifier to accept. -/
def batchedGKRAccepts {F : Type u} [CommRing F] {q M d μ : Nat}
    (dom : Fin q → F)
    (claimedVals : Fin M → F)
    (inst : F → SumcheckInstance F d μ)
    (P : F → SumcheckProver F d μ)
    (Q : Fin (μ + 1) → Fin q) : Prop :=
  let γ := dom (Q ⟨0, Nat.zero_lt_succ μ⟩)
  sumcheckAccepts (inst γ) (P γ) (vandermondeCombine γ claimedVals)
    (fun s => dom (tailFin Q s))

instance instDecidableBatchedGKRAccepts {F : Type u} [CommRing F] [DecidableEq F] {q M d μ : Nat}
    (dom : Fin q → F) (claimedVals : Fin M → F)
    (inst : F → SumcheckInstance F d μ) (P : F → SumcheckProver F d μ) :
    DecidablePred (batchedGKRAccepts dom claimedVals inst P) :=
  fun Q =>
    instDecidableSumcheckAccepts
      (inst (dom (Q ⟨0, Nat.zero_lt_succ μ⟩)))
      (P (dom (Q ⟨0, Nat.zero_lt_succ μ⟩)))
      (vandermondeCombine (dom (Q ⟨0, Nat.zero_lt_succ μ⟩)) claimedVals)
      (fun s => dom (tailFin Q s))

/-- **Batched Single-GKR + Sumcheck Exact Union-Bound Composition (`batched_gkr_total_rbr_bound`):**
    Suppose:
    1. The true per-batch claims are `trueVals : Fin M → F`, and the prover's claimed batch
       vector `claimedVals : Fin M → F` differs from `trueVals` at ANY batch `m : Fin M`;
    2. For every RLC challenge `γ : F`, the batched GKR sumcheck instance `inst γ` is valid
       and has true hypercube sum `(inst γ).trueSum = vandermondeCombine γ trueVals`.

    Then for ANY adaptive prover strategy `P : F → SumcheckProver F d μ`, the exact number
    of joint challenge tuples `(γ, r_1, ..., r_μ) ∈ dom^(μ + 1)` that fool the verifier
    satisfies:
      `countChallenges q (μ + 1) (batchedGKRAccepts ...) * q ≤ (M - 1 + μ * d) * totalChallenges q (μ + 1)`
    (exact rational RBR error `≤ (M - 1 + μ * d) / q` for ALL `μ ≥ 0`!). -/
theorem batched_gkr_total_rbr_bound {F : Type u} [Field F] [DecidableEq F] {q M d μ : Nat}
    (dom : Fin q → F) (hinj : ∀ i j, dom i = dom j → i = j)
    (claimedVals trueVals : Fin M → F)
    (hdiff : ∃ m : Fin M, claimedVals m ≠ trueVals m)
    (inst : F → SumcheckInstance F d μ)
    (hvalid : ∀ γ : F, (inst γ).Valid)
    (htrue : ∀ γ : F, (inst γ).trueSum = vandermondeCombine γ trueVals)
    (P : F → SumcheckProver F d μ) :
    countChallenges q (μ + 1) (batchedGKRAccepts dom claimedVals inst P) * q ≤
      (M - 1 + μ * d) * totalChallenges q (μ + 1) := by
  simp only [countChallenges]
  have hrew :
      sumFin q (fun x : Fin q =>
        countChallenges q μ (fun rest =>
          batchedGKRAccepts dom claimedVals inst P (consFin x rest))) =
      sumFin q (fun x : Fin q =>
        countChallenges q μ (fun rest =>
          sumcheckAccepts (inst (dom x)) (P (dom x)) (vandermondeCombine (dom x) claimedVals)
            (fun s => dom (rest s)))) := by
    apply sumFin_congr
    intro x
    apply countChallenges_congr
    intro rest
    simp only [batchedGKRAccepts, consFin_zero, tailFin_consFin]
  rw [hrew, totalChallenges_eq_pow]
  let Bad : Fin q → Prop := fun x =>
    vandermondeCombine (dom x) claimedVals = vandermondeCombine (dom x) trueVals
  have hBadCount : countFin Bad ≤ M - 1 :=
    batched_gkr_rlc_root_bound dom hinj claimedVals trueVals hdiff
  cases μ with
  | zero =>
    have hsplit := sumFin_split_bound Bad
      (fun x => countChallenges q 0 (fun rest =>
        sumcheckAccepts (inst (dom x)) (P (dom x)) (vandermondeCombine (dom x) claimedVals)
          (fun s => dom (rest s))))
      1 0
      (fun x _ => by simpa [Nat.pow_zero] using countChallenges_le_pow (q := q) (μ := 0) _)
      (fun x hnb => by
        have hfalse : vandermondeCombine (dom x) claimedVals ≠ (inst (dom x)).trueSum := by
          rw [htrue (dom x)]; exact hnb
        have hsc := sumcheck_union_bound dom hinj (inst (dom x)) (hvalid (dom x))
          (P (dom x)) (vandermondeCombine (dom x) claimedVals) hfalse
        simpa using hsc)
    simp only [Nat.mul_one, Nat.mul_zero, Nat.zero_mul, Nat.add_zero, Nat.zero_add, Nat.pow_one] at hsplit ⊢
    exact Nat.mul_le_mul_right q (Nat.le_trans hsplit hBadCount)
  | succ m =>
    have hsplit := sumFin_split_bound Bad
      (fun x => countChallenges q (m + 1) (fun rest =>
        sumcheckAccepts (inst (dom x)) (P (dom x)) (vandermondeCombine (dom x) claimedVals)
          (fun s => dom (rest s))))
      (q ^ (m + 1)) ((m + 1) * d * q ^ m)
      (fun x _ => countChallenges_le_pow _)
      (fun x hnb => by
        have hfalse : vandermondeCombine (dom x) claimedVals ≠ (inst (dom x)).trueSum := by
          rw [htrue (dom x)]; exact hnb
        have hsc := sumcheck_union_bound dom hinj (inst (dom x)) (hvalid (dom x))
          (P (dom x)) (vandermondeCombine (dom x) claimedVals) hfalse
        simpa using hsc)
    have h1 : countFin Bad * q ^ (m + 1) ≤ (M - 1) * q ^ (m + 1) :=
      Nat.mul_le_mul_right _ hBadCount
    have h2 : q * ((m + 1) * d * q ^ m) = (m + 1) * d * q ^ (m + 1) := by
      rw [Nat.pow_succ, Nat.mul_comm (q ^ m) q, ← Nat.mul_assoc,
          Nat.mul_comm q ((m + 1) * d), Nat.mul_assoc]
    have htotal : sumFin q (fun x : Fin q =>
        countChallenges q (m + 1) (fun rest =>
          sumcheckAccepts (inst (dom x)) (P (dom x)) (vandermondeCombine (dom x) claimedVals)
            (fun s => dom (rest s)))) ≤ (M - 1 + (m + 1) * d) * q ^ (m + 1) := by
      calc
        _ ≤ countFin Bad * q ^ (m + 1) + q * ((m + 1) * d * q ^ m) := hsplit
        _ ≤ (M - 1) * q ^ (m + 1) + (m + 1) * d * q ^ (m + 1) := by
          rw [h2]; exact Nat.add_le_add_right h1 _
        _ = (M - 1 + (m + 1) * d) * q ^ (m + 1) := by rw [← Nat.add_mul]
    have hmul := Nat.mul_le_mul_right q htotal
    simpa [Nat.pow_succ, Nat.mul_assoc] using hmul

/-- Multi-layer Batched GKR union-bound error numerator over field size `q`:
    `M - 1` (batch RLC) + `L * (μ_layer * d_layer)` (`L` GKR layers) + `μ_wire * d_wire` (wiring). -/
def batchedGKRMultiLayerErrNum (M L muLayer dLayer muWire dWire : Nat) : Nat :=
  (M - 1) + L * (muLayer * dLayer) + muWire * dWire

/-- Additive composition: if RLC error `≤ (M - 1)/q`, each of `L` GKR layers has error
    `≤ (μ_layer * d_layer)/q`, and wiring sumcheck has error `≤ (μ_wire * d_wire)/q`,
    then the combined numerator over `q` is at most `batchedGKRMultiLayerErrNum`. -/
theorem batched_gkr_multilayer_rbr {M L muLayer dLayer muWire dWire eRLC eWire : Nat}
    (eLayer : Fin L → Nat)
    (hRLC : eRLC ≤ M - 1)
    (hLayers : ∀ l : Fin L, eLayer l ≤ muLayer * dLayer)
    (hWire : eWire ≤ muWire * dWire) :
    eRLC + sumFin L eLayer + eWire ≤
      batchedGKRMultiLayerErrNum M L muLayer dLayer muWire dWire := by
  unfold batchedGKRMultiLayerErrNum
  have hsum : sumFin L eLayer ≤ L * (muLayer * dLayer) := by
    have hle := sumFin_le_sumFin hLayers
    rwa [sumFin_const] at hle
  omega

/-! ## 4. Concrete `Keccak-WARP-v1` `M = 8` Batched Single-GKR Instantiation (`E256`) -/

namespace KeccakWarpBatchedGKR

open KeccakWarpParams
open CapacityMCA

/-- `Keccak-WARP-v1` Batched Single-GKR parameters:
    - `M = 8` collapsed batches (`455.75 KiB → 60.62 KiB`, `-395.1 KiB`),
    - `L = 12` Depth-12 Keccak GKR layers (`μ_layer = 20`, degree `d_layer = 3`),
    - Wiring / shared-point sumcheck (`μ_wire = 24`, degree `d_wire = 2`),
    - Challenge field `E256 = GF(2^256)` (`q = 2^256`). -/
def batchedM : Nat := 8
def gkrLayers : Nat := 12
def gkrLayerVars : Nat := 20
def gkrLayerDeg : Nat := 3
def gkrWireVars : Nat := 24
def gkrWireDeg : Nat := 2

/-- Total combined `M = 8` Batched Single-GKR RBR numerator over `2^256`:
    `7 + 12 * (20 * 3) + 24 * 2 = 775 ≤ 1024 = 2^10`. -/
def keccakM8BatchedGKRErrNum : Nat :=
  batchedGKRMultiLayerErrNum batchedM gkrLayers gkrLayerVars gkrLayerDeg gkrWireVars gkrWireDeg

/-- **Concrete `Keccak-WARP-v1` `M = 8` Batched Single-GKR Soundness (`keccak_warp_m8_batched_gkr_100b_128b`):**
    1. Pure `M = 8` RLC error over `E256`: `7 / 2^256 < 2^{-253}` (`7 * 2^253 ≤ 2^256`);
    2. Exact combined Depth-12 Batched GKR numerator: `keccakM8BatchedGKRErrNum = 775 ≤ 1024 = 2^10`;
    3. **100-bit QROM (`200`-bit RBR, ZERO grinding):** clears `200`-bit RBR with **46 bits of headroom**
       (`775 * 2^246 ≤ 2^256` and `775 * 2^200 ≤ 2^256`);
    4. **128-bit QROM (`256`-bit RBR):**
       - Full Depth-12 Batched GKR clears `256`-bit RBR with exact minimum **`10` bits** of PoW grinding
         (`775 * 2^256 ≤ 2^(256 + 10)` and `2^9 < 775`, matching `Keccak-WARP-v1`'s 10-bit fold grind!),
       - Pure RLC challenge clears `256`-bit RBR with exact minimum **`3` bits** of PoW grinding
         (`7 * 2^256 ≤ 2^(256 + 3)` and `2^2 < 7`). -/
theorem keccak_warp_m8_batched_gkr_100b_128b :
    (batchedM - 1) * 2 ^ 253 ≤ 2 ^ gf256Bits ∧
    keccakM8BatchedGKRErrNum = 775 ∧
    keccakM8BatchedGKRErrNum ≤ 1024 ∧
    keccakM8BatchedGKRErrNum * 2 ^ rbrBits100 ≤ 2 ^ gf256Bits ∧
    keccakM8BatchedGKRErrNum * 2 ^ 246 ≤ 2 ^ gf256Bits ∧
    keccakM8BatchedGKRErrNum * 2 ^ rbrBits128 ≤ 2 ^ (gf256Bits + 10) ∧
    2 ^ 9 < keccakM8BatchedGKRErrNum ∧
    (batchedM - 1) * 2 ^ rbrBits128 ≤ 2 ^ (gf256Bits + 3) ∧
    2 ^ 2 < batchedM - 1 := by
  refine ⟨?_, by decide, by decide, ?_, ?_, ?_, by decide, ?_, by decide⟩
  · exact mca_pow_bound (k := 3) (by decide) (by decide)
  · exact mca_pow_bound (k := 10) (by decide) (by decide)
  · exact mca_pow_bound (k := 10) (by decide) (by decide)
  · exact mca_pow_bound (k := 10) (by decide) (by decide)
  · exact mca_pow_bound (k := 3) (by decide) (by decide)

end KeccakWarpBatchedGKR

end WarpLean
