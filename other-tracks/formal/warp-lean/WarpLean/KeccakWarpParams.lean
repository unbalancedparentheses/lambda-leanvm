import WarpLean.StraightlineExtractor

/-!
# Concrete `Keccak-WARP-v1` 100-bit & 128-bit QROM Soundness Parameter Proofs

Kernel-checked exact `Nat` arithmetic proofs (zero `native_decide`, zero `sorry`,
zero external dependencies) verifying the concrete soundness inequalities for
`Keccak-WARP-v1` (`design/track2-keccak-protocol-v1.md` & `prototypes/keccak-warp-v1/src/warp.rs`):

1. **L0 Rate-1/4 Code & Query Grinding Parameters:**
   - `n_L0 = 2^20 = 1,048,576` leaves (`k0 = 6` lanes = 512 B/leaf),
   - `K_L0 = 2^18 = 262,144` message elements/lane, RS distance `d_L0 = 786,433` (`3n/4 + 1`),
   - `g_query = 20` bits of PoW grinding,
   - `t_100 = 181` queries for **100-bit QROM** (`λ_rbr = 200` via CDHZ25 `2025/2166`),
   - `t_128 = 238` queries for **128-bit QROM** (`λ_rbr = 256` via CDHZ25 `2025/2166`).
2. **Exact Spot-Check Integer Inequalities `(n - k)^t * 2^(λ_rbr - g) ≤ n^t`:**
   - Proved at exact half-distance (`k = n / 2`), at Johnson proximity slack `ε = 1/1000`
     (`n = 1000, k = 499`, so `1 - δ = 501/1000 = √(1/4) + 0.001`), and scaled to `n_L0 = 2^20`
     via `spot_check_scale_mono`.
   - Tightness proof: `t = 180` fails under Johnson slack `ε = 1/1000`, explaining `t = 181`.
3. **End-to-End Instantiation of `warp_soundness_rbr_dichotomy`:**
   - `keccak_warp_v1_100b_soundness` and `keccak_warp_v1_128b_soundness` directly instantiate
     our abstract WARP straightline extractor theorem at `n_L0 = 2^20`, `d_L0 = 786,433`.
4. **Keccak-384 BHT Collision Security & Single-Perm Merkle Compression:**
   - `3 * 128 ≤ 384` (BHT quantum collision bound) and `1 + 2 * 48 ≤ 104` (2-to-1 single-perm).
5. **`GF(2^256)` Challenge Space Bounds (Sumcheck, Batching, & Factor-641 Binary FRS MCA):**
   - Sumcheck & `M`-to-1 batching RBR error clears 200-bit RBR with 50 bits of headroom,
     and clears 256-bit RBR with `Keccak-WARP-v1`'s `10/17` fold/batch grinding.
   - Factor-641 Binary FRS (`N_pts = 42,007,935`, `s = 51`) clears 200-bit RBR over `GF(2^256)`
     and 256-bit RBR over `GF(2^384)`.
-/

namespace WarpLean.KeccakWarpParams

/-! ## 1. Concrete `Keccak-WARP-v1` Protocol Constants -/

/-- Inverse code rate `1/r = 4` (`log_inv_rate = 2`). -/
def invRate : Nat := 4

/-- L0 block length `n_0 = 2^20 = 1,048,576` Merkle leaves (512 B input leaf at `k0 = 6`). -/
def nL0 : Nat := 1048576

/-- Per-lane message length `K_0 = 2^18 = 262,144` (rate `1/4`). -/
def msgLenL0 : Nat := 262144

/-- Reed-Solomon minimum Hamming distance `d_0 = n_0 - K_0 + 1 = 786,433`. -/
def minDistL0 : Nat := 786433

/-- Decider proximity error budget `e_0 = n_0 / 4 = 262,144` (strictly inside unique decoding `< d_0 / 2`). -/
def deciderErrL0 : Nat := 262144

/-- Spot-check disagreement threshold at half-block (`k = n_0 / 2 = 524,288`). -/
def spotThreshHalfL0 : Nat := 524288

/-- Spot-check disagreement threshold with Johnson slack `ε ≈ 0.001` (`k = 523,240`, `(n - k)/n < 0.501`). -/
def spotThreshSlackL0 : Nat := 523240

/-- Query grinding PoW bits `g_query = 20`. -/
def queryGrindBits : Nat := 20

/-- 100-bit QROM parameters (`CDHZ25` 200-bit RBR, `t = 181` L0 queries). -/
def qromBits100 : Nat := 100
def rbrBits100 : Nat := 200
def queries100 : Nat := 181

/-- 128-bit QROM parameters (`CDHZ25` 256-bit RBR, `t = 238` L0 queries). -/
def qromBits128 : Nat := 128
def rbrBits128 : Nat := 256
def queries128 : Nat := 238

/-- Keccak-384 digest and sponge parameters. -/
def keccak384DigestBits : Nat := 384
def keccak384DigestBytes : Nat := 48
def keccak384RateBytes : Nat := 104

/-- Challenge field bit-widths (`GF(2^256)` for v1.0 & 100b v1.5; `GF(2^384)` for 128b v1.5). -/
def gf256Bits : Nat := 256
def gf384Bits : Nat := 384

/-- Factor-641 `GF(2^64)` Binary FRS parameters (`v1.5` capacity upgrade). -/
def frsOrder : Nat := 42007935
def frsFoldParam : Nat := 51
def frsLeaves : Nat := 823685

/-! ## 2. Exact Rational-Scaling Helper Lemma -/

/-- Exact integer scaling monotonicity: if `(n - k) / n ≤ num / denom` (as cross-multiplied
    integers `(n - k) * denom ≤ num * n` with `denom > 0`) and `num^t * target ≤ denom^t`,
    then `(n - k)^t * target ≤ n^t`. -/
theorem spot_check_scale_mono {n k num denom t target : Nat}
    (hdenom : 0 < denom)
    (hratio : (n - k) * denom ≤ num * n)
    (hbase : num ^ t * target ≤ denom ^ t) :
    (n - k) ^ t * target ≤ n ^ t := by
  have hpow : ((n - k) * denom) ^ t ≤ (num * n) ^ t := Nat.pow_le_pow_left hratio t
  rw [Nat.mul_pow, Nat.mul_pow] at hpow
  have h1 : (n - k) ^ t * target * denom ^ t ≤ denom ^ t * n ^ t := by
    calc
      (n - k) ^ t * target * denom ^ t
          = (n - k) ^ t * denom ^ t * target := by rw [Nat.mul_right_comm]
      _ ≤ num ^ t * n ^ t * target := Nat.mul_le_mul_right target hpow
      _ = (num ^ t * target) * n ^ t := by rw [Nat.mul_right_comm]
      _ ≤ denom ^ t * n ^ t := Nat.mul_le_mul_right (n ^ t) hbase
  have h2 : (n - k) ^ t * target * denom ^ t ≤ n ^ t * denom ^ t := by
    rwa [Nat.mul_comm (denom ^ t) (n ^ t)] at h1
  exact Nat.le_of_mul_le_mul_right h2 (Nat.pow_pos hdenom)

/-- Exact half-domain bound: whenever `2 * (n - k) ≤ n` and `target ≤ 2^t`,
    `(n - k)^t * target ≤ n^t`. -/
theorem spot_check_half_bound {n k t target : Nat}
    (hhalf : 2 * (n - k) ≤ n)
    (htarget : target ≤ 2 ^ t) :
    (n - k) ^ t * target ≤ n ^ t := by
  apply spot_check_scale_mono (num := 1) (denom := 2) (by decide)
  · omega
  · simpa [Nat.one_pow, Nat.one_mul] using htarget

/-! ## 3. QROM ↔ RBR Reduction & Erasure Budget Checks -/

/-- `CDHZ25` (`ePrint 2025/2166`) quadratic QROM reduction: 200-bit RBR yields 100-bit QROM. -/
theorem qrom_to_rbr_100 : 2 * qromBits100 = rbrBits100 := by decide

/-- `CDHZ25` (`ePrint 2025/2166`) quadratic QROM reduction: 256-bit RBR yields 128-bit QROM. -/
theorem qrom_to_rbr_128 : 2 * qromBits128 = rbrBits128 := by decide

/-- Rate-1/4 L0 RS code distance & unique-decoding erasure budget checks. -/
theorem L0_code_geometry :
    nL0 = invRate * msgLenL0 ∧
    minDistL0 = nL0 - msgLenL0 + 1 ∧
    2 * deciderErrL0 < minDistL0 ∧
    deciderErrL0 + spotThreshHalfL0 ≤ minDistL0 ∧
    deciderErrL0 + spotThreshSlackL0 < minDistL0 := by
  decide

/-! ## 4. Exact Spot-Check Soundness Inequalities (100-bit & 128-bit QROM) -/

/-- **100-bit QROM (`t = 181`, `g = 20`, `λ_rbr = 200`), exact half-domain `k = n / 2`:**
    `(n_0 - n_0 / 2)^181 * 2^(200 - 20) ≤ n_0^181`. -/
theorem spot_check_100b_exact_half :
    (nL0 - spotThreshHalfL0) ^ queries100 * 2 ^ (rbrBits100 - queryGrindBits) ≤
      nL0 ^ queries100 := by
  apply spot_check_half_bound
  · decide
  · exact Nat.pow_le_pow_right (by decide) (by decide)

/-- **100-bit QROM (`t = 181`, `g = 20`, `λ_rbr = 200`), Johnson slack `ε = 1/1000`:**
    `(1000 - 499)^181 * 2^(200 - 20) ≤ 1000^181`. -/
theorem spot_check_100b_johnson_slack :
    (1000 - 499) ^ queries100 * 2 ^ (rbrBits100 - queryGrindBits) ≤ 1000 ^ queries100 := by
  have hred : 501 ^ 181 ≤ 2 * 500 ^ 181 := by decide
  have h1000 : (1000 : Nat) ^ 181 = (2 * 500 ^ 181) * 2 ^ 180 := by
    calc
      (1000 : Nat) ^ 181 = (500 * 2) ^ 181 := rfl
      _ = 500 ^ 181 * 2 ^ 181 := Nat.mul_pow 500 2 181
      _ = 500 ^ 181 * (2 ^ 180 * 2) := by rw [Nat.pow_succ]
      _ = (2 * 500 ^ 181) * 2 ^ 180 := by
        rw [Nat.mul_comm (2 ^ 180) 2, ← Nat.mul_assoc, Nat.mul_comm (500 ^ 181) 2]
  change 501 ^ 181 * 2 ^ 180 ≤ 1000 ^ 181
  rw [h1000]
  exact Nat.mul_le_mul_right (2 ^ 180) hred

/-- **Tightness witness for `t = 181`:** `t = 180` is NOT sufficient under Johnson slack `ε = 1/1000`
    (`501^180 * 2^180 > 1000^180`). -/
theorem spot_check_100b_slack_tight :
    ¬ ((1000 - 499) ^ 180 * 2 ^ (rbrBits100 - queryGrindBits) ≤ 1000 ^ 180) := by
  have hgt : 500 ^ 180 < 501 ^ 180 := Nat.pow_lt_pow_left (by decide) (by decide)
  have h1000 : (1000 : Nat) ^ 180 = 500 ^ 180 * 2 ^ 180 := by
    calc
      (1000 : Nat) ^ 180 = (500 * 2) ^ 180 := rfl
      _ = 500 ^ 180 * 2 ^ 180 := Nat.mul_pow 500 2 180
  change ¬ (501 ^ 180 * 2 ^ 180 ≤ 1000 ^ 180)
  rw [h1000]
  intro hle
  have hle' : 501 ^ 180 ≤ 500 ^ 180 :=
    Nat.le_of_mul_le_mul_right hle (Nat.pow_pos (by decide))
  omega

/-- **100-bit QROM at concrete `n_0 = 2^20` with Johnson slack (`k = 523,240 < n_0 / 2`):**
    `(n_0 - 523,240)^181 * 2^(200 - 20) ≤ n_0^181`. -/
theorem spot_check_100b_L0_slack :
    (nL0 - spotThreshSlackL0) ^ queries100 * 2 ^ (rbrBits100 - queryGrindBits) ≤
      nL0 ^ queries100 :=
  spot_check_scale_mono (num := 501) (denom := 1000) (by decide) (by decide)
    spot_check_100b_johnson_slack

/-- **128-bit QROM (`t = 238`, `g = 20`, `λ_rbr = 256`), exact half-domain `k = n / 2`:**
    `(n_0 - n_0 / 2)^238 * 2^(256 - 20) ≤ n_0^238`. -/
theorem spot_check_128b_exact_half :
    (nL0 - spotThreshHalfL0) ^ queries128 * 2 ^ (rbrBits128 - queryGrindBits) ≤
      nL0 ^ queries128 := by
  apply spot_check_half_bound
  · decide
  · exact Nat.pow_le_pow_right (by decide) (by decide)

/-- **128-bit QROM (`t = 238`, `g = 20`, `λ_rbr = 256`), Johnson slack `ε = 1/1000`:**
    `(1000 - 499)^238 * 2^(256 - 20) ≤ 1000^238`. -/
theorem spot_check_128b_johnson_slack :
    (1000 - 499) ^ queries128 * 2 ^ (rbrBits128 - queryGrindBits) ≤ 1000 ^ queries128 := by
  have hred : 501 ^ 238 ≤ 4 * 500 ^ 238 := by decide
  have h1000 : (1000 : Nat) ^ 238 = (4 * 500 ^ 238) * 2 ^ 236 := by
    calc
      (1000 : Nat) ^ 238 = (500 * 2) ^ 238 := rfl
      _ = 500 ^ 238 * 2 ^ 238 := Nat.mul_pow 500 2 238
      _ = 500 ^ 238 * (2 ^ 236 * 2 ^ 2) := by rw [← Nat.pow_add]
      _ = (4 * 500 ^ 238) * 2 ^ 236 := by
        change 500 ^ 238 * (2 ^ 236 * 4) = (4 * 500 ^ 238) * 2 ^ 236
        rw [Nat.mul_comm (2 ^ 236) 4, ← Nat.mul_assoc, Nat.mul_comm (500 ^ 238) 4]
  change 501 ^ 238 * 2 ^ 236 ≤ 1000 ^ 238
  rw [h1000]
  exact Nat.mul_le_mul_right (2 ^ 236) hred

/-- **128-bit QROM at concrete `n_0 = 2^20` with Johnson slack (`k = 523,240`):**
    `(n_0 - 523,240)^238 * 2^(256 - 20) ≤ n_0^238`. -/
theorem spot_check_128b_L0_slack :
    (nL0 - spotThreshSlackL0) ^ queries128 * 2 ^ (rbrBits128 - queryGrindBits) ≤
      nL0 ^ queries128 :=
  spot_check_scale_mono (num := 501) (denom := 1000) (by decide) (by decide)
    spot_check_128b_johnson_slack

/-! ## 5. End-to-End Instantiation of WARP Soundness for `Keccak-WARP-v1` -/

/-- **End-to-End `Keccak-WARP-v1` 100-bit QROM Soundness Instantiation:**
    Over any commutative ring `F` (including `GF(2^256)`) and any length-`n_0` linear code `C`
    with minimum distance `d ≥ 786,433` (rate `1/4` RS), if `w_acc` is within distance `e_0 = 262,144`
    of `c_acc ∈ C`, then EITHER `∑ r_j w_j` uniquely erasure-recovers `c_acc`, OR the fraction of
    passing `181`-query tuples is at most `2^{-(200 - 20)} = 2^{-180}` (combining with 20-bit PoW
    grinding for 200-bit RBR / 100-bit QROM). -/
theorem keccak_warp_v1_100b_soundness {F : Type u} [CommRing F] [DecidableEq F] {M : Nat}
    (C : LinearCode F nL0) (hdist : minDistL0 ≤ C.minDist)
    (w : Fin M → Vec F nL0) (r : Fin M → F) (wAcc cAcc : Vec F nL0)
    (hcAcc : C.mem cAcc) (herr : hammingDist wAcc cAcc ≤ deciderErrL0) :
    (ErasureRecoverable C (combinedErasureMask w r wAcc cAcc) (vLinComb r w) cAcc ∧
      (∀ c', C.mem c' →
        agreeOutside (combinedErasureMask w r wAcc cAcc) (vLinComb r w) c' → c' = cAcc)) ∨
    (passingCount w r wAcc queries100 * 2 ^ (rbrBits100 - queryGrindBits) ≤
      totalTuples nL0 queries100) := by
  have hdec : WithinUniqueDecoding C deciderErrL0 wAcc cAcc :=
    ⟨hcAcc, herr, by unfold deciderErrL0 minDistL0 at *; omega⟩
  have hbud : deciderErrL0 + spotThreshSlackL0 ≤ C.minDist := by
    unfold deciderErrL0 spotThreshSlackL0 minDistL0 at *; omega
  exact warp_soundness_rbr_dichotomy C w r wAcc cAcc
    deciderErrL0 spotThreshSlackL0 queries100 (2 ^ (rbrBits100 - queryGrindBits))
    hdec hbud spot_check_100b_L0_slack

/-- **End-to-End `Keccak-WARP-v1` 128-bit QROM Soundness Instantiation:**
    Same guarantee at `t = 238` queries, yielding `passingCount * 2^(256 - 20) ≤ totalTuples n_0 238`
    (combining with 20-bit PoW grinding for 256-bit RBR / 128-bit QROM). -/
theorem keccak_warp_v1_128b_soundness {F : Type u} [CommRing F] [DecidableEq F] {M : Nat}
    (C : LinearCode F nL0) (hdist : minDistL0 ≤ C.minDist)
    (w : Fin M → Vec F nL0) (r : Fin M → F) (wAcc cAcc : Vec F nL0)
    (hcAcc : C.mem cAcc) (herr : hammingDist wAcc cAcc ≤ deciderErrL0) :
    (ErasureRecoverable C (combinedErasureMask w r wAcc cAcc) (vLinComb r w) cAcc ∧
      (∀ c', C.mem c' →
        agreeOutside (combinedErasureMask w r wAcc cAcc) (vLinComb r w) c' → c' = cAcc)) ∨
    (passingCount w r wAcc queries128 * 2 ^ (rbrBits128 - queryGrindBits) ≤
      totalTuples nL0 queries128) := by
  have hdec : WithinUniqueDecoding C deciderErrL0 wAcc cAcc :=
    ⟨hcAcc, herr, by unfold deciderErrL0 minDistL0 at *; omega⟩
  have hbud : deciderErrL0 + spotThreshSlackL0 ≤ C.minDist := by
    unfold deciderErrL0 spotThreshSlackL0 minDistL0 at *; omega
  exact warp_soundness_rbr_dichotomy C w r wAcc cAcc
    deciderErrL0 spotThreshSlackL0 queries128 (2 ^ (rbrBits128 - queryGrindBits))
    hdec hbud spot_check_128b_L0_slack

/-! ## 6. Keccak-384 BHT Collision Security & `GF(2^256)` Challenge Space Bounds -/

/-- **Keccak-384 BHT Quantum Collision Bound (100-bit & 128-bit QROM):**
    BHT collision finding on a `b`-bit hash costs `Ω(2^{b/3})` quantum queries,
    so `3 * λ_qrom ≤ 384` holds for both 100-bit and 128-bit QROM. -/
theorem keccak384_bht_bounds :
    3 * qromBits100 ≤ keccak384DigestBits ∧
    3 * qromBits128 ≤ keccak384DigestBits := by
  decide

/-- **Single-Permutation 2-to-1 Keccak-384 Merkle Node Compression:**
    Domain byte `0x01` + two 48-byte child digests = 97 bytes ≤ 104-byte Keccak-384 rate. -/
theorem keccak384_single_perm_merkle :
    1 + 2 * keccak384DigestBytes ≤ keccak384RateBytes := by
  decide

/-- **`GF(2^256)` Sumcheck RBR Error Clears 200-bit RBR (100-bit QROM, Zero Grinding):**
    For degree-2 shared-point sumcheck across up to `μ = 32` variables (up to `2^32` witness
    elements), union-bound error `2 * μ / 2^256` satisfies `(2 * μ) * 2^200 ≤ 2^256`
    with 50 bits of headroom. -/
theorem gf256_sumcheck_rbr_100b {mu : Nat} (hmu : mu ≤ 32) :
    2 * mu * 2 ^ rbrBits100 ≤ 2 ^ gf256Bits := by
  have h1 : 2 * mu ≤ 2 ^ 6 := by omega
  have h2 : 2 ^ 6 * 2 ^ rbrBits100 ≤ 2 ^ gf256Bits := by
    rw [← Nat.pow_add]
    exact Nat.pow_le_pow_right (by decide) (by decide)
  exact Nat.le_trans (Nat.mul_le_mul_right _ h1) h2

/-- **`GF(2^256)` Batching / Folding RBR Error Clears 200-bit RBR (100-bit QROM, Zero Grinding):**
    For `M`-to-1 folding (`M ≤ 64`, polynomial degree `< M`), Schwartz-Zippel batching error
    `M / 2^256` satisfies `M * 2^200 ≤ 2^256`. -/
theorem gf256_batching_rbr_100b {M : Nat} (hM : M ≤ 64) :
    M * 2 ^ rbrBits100 ≤ 2 ^ gf256Bits := by
  have h1 : M ≤ 2 ^ 6 := by omega
  have h2 : 2 ^ 6 * 2 ^ rbrBits100 ≤ 2 ^ gf256Bits := by
    rw [← Nat.pow_add]
    exact Nat.pow_le_pow_right (by decide) (by decide)
  exact Nat.le_trans (Nat.mul_le_mul_right _ h1) h2

/-- **`GF(2^256)` Per-Round Sumcheck & Batching at 128-bit QROM (256-bit RBR) with Grinding:**
    With `Keccak-WARP-v1`'s `10`-bit fold grind and `17`-bit batch grind:
    - Degree-2 sumcheck round error `2 / 2^256` clears `256 - 10 = 246`-bit RBR;
    - `M ≤ 64` batching error `M / 2^256` clears `256 - 17 = 239`-bit RBR. -/
theorem gf256_rbr_128b_with_grind {M : Nat} (hM : M ≤ 64) :
    2 * 2 ^ (rbrBits128 - 10) ≤ 2 ^ gf256Bits ∧
    M * 2 ^ (rbrBits128 - 17) ≤ 2 ^ gf256Bits := by
  constructor
  · have h : 2 * 2 ^ (rbrBits128 - 10) = 2 ^ (1 + (rbrBits128 - 10)) := by
      rw [Nat.pow_add, Nat.pow_one]
    rw [h]
    exact Nat.pow_le_pow_right (by decide) (by decide)
  · have h1 : M ≤ 2 ^ 6 := by omega
    have h2 : 2 ^ 6 * 2 ^ (rbrBits128 - 17) ≤ 2 ^ gf256Bits := by
      rw [← Nat.pow_add]
      exact Nat.pow_le_pow_right (by decide) (by decide)
    exact Nat.le_trans (Nat.mul_le_mul_right _ h1) h2

/-- **Factor-641 `GF(2^64)` Binary FRS (`Keccak-WARP-v1.5`) Subgroup & MCA Bounds:**
    - `N_pts = 3 * 5 * 17 * 257 * 641 = 42,007,935 = 51 * 823,685` divides `2^64 - 1`;
    - Goyal–Guruswami conservative MCA error `N_pts * s / q`:
      - clears 200-bit RBR over `GF(2^256)` with zero grinding (`N_pts * s * 2^200 ≤ 2^256`);
      - clears 256-bit RBR over `GF(2^384)` with zero grinding (`N_pts * s * 2^256 ≤ 2^384`). -/
theorem frs_factor641_bounds :
    frsOrder = 3 * 5 * 17 * 257 * 641 ∧
    frsOrder = frsFoldParam * frsLeaves ∧
    (2 ^ 64 - 1) % frsOrder = 0 ∧
    frsOrder * frsFoldParam * 2 ^ rbrBits100 ≤ 2 ^ gf256Bits ∧
    frsOrder * frsFoldParam * 2 ^ rbrBits128 ≤ 2 ^ gf384Bits := by
  refine ⟨by decide, by decide, by decide, ?_, ?_⟩
  · have h1 : frsOrder * frsFoldParam ≤ 2 ^ 32 := by decide
    have h2 : 2 ^ 32 * 2 ^ rbrBits100 ≤ 2 ^ gf256Bits := by
      rw [← Nat.pow_add]
      exact Nat.pow_le_pow_right (by decide) (by decide)
    exact Nat.le_trans (Nat.mul_le_mul_right _ h1) h2
  · have h1 : frsOrder * frsFoldParam ≤ 2 ^ 32 := by decide
    have h2 : 2 ^ 32 * 2 ^ rbrBits128 ≤ 2 ^ gf384Bits := by
      rw [← Nat.pow_add]
      exact Nat.pow_le_pow_right (by decide) (by decide)
    exact Nat.le_trans (Nat.mul_le_mul_right _ h1) h2

end WarpLean.KeccakWarpParams
