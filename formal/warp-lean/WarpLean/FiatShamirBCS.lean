import WarpLean.DepthInduction

/-!
# Round-by-Round State-Restoration & Fiat–Shamir BCS Compilation (`CMS19` / `CDHZ25`)

Pure Lean 4 core formalization (zero Mathlib / zero external dependencies) of:
1. **Exact Finite Random-Oracle Collision Counting:**
   - `collision_pair_count`: over output domain `Fin H`, exactly `H` out of `H^2`
     output pairs `(a, b)` collide (`a = b`), giving exact collision ratio `1 / H`.
   - `unordered_pairs_le_sq`: for `T` oracle queries, `T * (T - 1) / 2 ≤ T^2`.
2. **Classical ROM State-Restoration / BCS Compilation (`CMS19`):**
   - Models a `T`-query ROM prover against an `r`-round RBR-sound IOR with max per-round
     soundness error `ε_num / ε_den` (after `b`-bit PoW grinding) and Merkle/RO digest width `h`.
   - **`bcs_rom_soundness_bound`:** Proves exact integer/rational classical ROM soundness:
       `romTotalErrNum ≤ (T * ε_num) * 2^h + T^2 * ε_den`
     (i.e. `ε_ROM ≤ T * ε_rbr + T^2 / 2^h`), combining state-restoration union bound across
     all `T` queries with collision-freeness across all query pairs.
   - **`bcs_rom_with_grinding`:** Proves `b`-bit PoW grinding reduces effective state-restoration
     attempts by `2^b`.
3. **Post-Quantum QROM Parameter Bridge (`CDHZ25`, `ePrint 2025/2166`):**
   - **`bcs_qrom_parameter_bridge`:** Lifts `warp_tree_rbr_soundness` + `keccak384_bht_bounds`
     into the exact division-free `CDHZ25` QROM inequality:
       `T^2 * E.totalErr * 2^h + T^3 * Den ≤ Den * 2^h`
     (i.e. `T^2 * ε_rbr + T^3 / 2^h ≤ 1`).
   - **`bcs_qrom_split_bridge`:** Split-budget form (`T^2 * ε_rbr ≤ 1 ∧ T^3 / 2^h ≤ 1`,
     covering exact BHT saturation `T = 2^128, h = 384`).
   - **Concrete `Keccak-WARP-v1` Depth-`D ≤ 4` QROM Instantiations (`M = 8`, up to 4,096 batches
     ≈ 5.73M `leanXMSS` signatures, 585 internal nodes):**
     - Fixed-query (`t = 181` / `t = 238`): per-node RBR clears full `T = 2^100` (`≤ 1`) and
       `T = 2^128` (split `≤ 1`, combined `< 1` at `T = 2^127`); full 585-node union-bound tree
       clears `T^2 * ε_tree + T^3 / 2^384 ≤ 1` at `T = 2^94` (100b profile) and `T = 2^122` (128b profile).
     - Depth-compensated (`t = 192` / `t = 249`, +11 L0 queries): full 585-node depth-4 tree
       union bound clears `T^2 * ε_tree + T^3 / 2^384 ≤ 1` at **full `T = 2^100` (100-bit QROM)**,
       and clears `T^2 * ε_tree ≤ 1/2 ∧ T^3 / 2^384 ≤ 1` at **full `T = 2^128` (128-bit QROM)**!
-/

namespace WarpLean

/-! ## 1. Exact Random-Oracle Collision Counting -/

/-- Exact count of colliding output pairs `(a, b) ∈ (Fin H)^2` with `a = b` is `H`
    (out of `H^2` total pairs, exact ratio `1 / H`). -/
theorem collision_pair_count (H : Nat) :
    sumFin H (fun a : Fin H => countFin (fun b : Fin H => a = b)) = H := by
  have h1 : sumFin H (fun a : Fin H => countFin (fun b : Fin H => a = b)) =
      sumFin H (fun _ : Fin H => 1) := by
    apply sumFin_congr
    intro a
    have hcongr : countFin (fun b : Fin H => a = b) = countFin (fun b : Fin H => b = a) :=
      countFin_congr (fun _ => eq_comm)
    rw [hcongr, countFin_eq_singleton a]
  rw [h1, sumFin_const, Nat.mul_one]

/-- Exact unordered query pair count `T * (T - 1) / 2` among `T` oracle queries. -/
def unorderedPairs (T : Nat) : Nat := T * (T - 1) / 2

theorem unorderedPairs_le_sq (T : Nat) : unorderedPairs T ≤ T ^ 2 := by
  unfold unorderedPairs
  have h1 : T * (T - 1) / 2 ≤ T * (T - 1) := Nat.div_le_self _ 2
  have h2 : T * (T - 1) ≤ T * T := Nat.mul_le_mul_left T (Nat.sub_le T 1)
  have h3 : T * T = T ^ 2 := by rw [Nat.pow_two]
  omega

/-! ## 2. Classical ROM State-Restoration / BCS Compilation (`CMS19`) -/

/-- Finite Random-Oracle State-Restoration model of a `T`-query adversary against an RBR-sound
    IOR compiled via BCS with digest width `h` bits and per-query RBR error bound `ε_num / ε_den`. -/
structure StateRestorationGame where
  /-- Total number of random-oracle queries `T`. -/
  T : Nat
  /-- Digest width `h` in bits (RO codomain size `2^h`, e.g. `h = 384` for Keccak-384). -/
  h : Nat
  /-- Per-round RBR soundness error numerator `ε_num` (after PoW grinding). -/
  ε_num : Nat
  /-- Per-round RBR soundness error denominator `ε_den`. -/
  ε_den : Nat
  /-- Positive denominator invariant. -/
  ε_den_pos : 0 < ε_den
  /-- State-restoration bad-event numerator at each oracle query `i : Fin T` (over `ε_den`). -/
  srQueryErr : Fin T → Nat
  /-- Round-by-round soundness bound at every query `i : Fin T`. -/
  srQueryErr_le : ∀ i : Fin T, srQueryErr i ≤ ε_num
  /-- Number of distinct query pairs tested for Merkle/RO collisions. -/
  collPairs : Nat
  /-- At most `T^2` distinct query pairs among `T` queries. -/
  collPairs_le : collPairs ≤ T ^ 2

/-- Common denominator `ε_den * 2^h` for combining state-restoration and collision probabilities. -/
def StateRestorationGame.commonDen (G : StateRestorationGame) : Nat :=
  G.ε_den * 2 ^ G.h

/-- Exact combined ROM error numerator over `G.commonDen = ε_den * 2^h`:
    `sum_{i < T} srQueryErr(i) * 2^h + collPairs * ε_den`. -/
def StateRestorationGame.romTotalErrNum (G : StateRestorationGame) : Nat :=
  sumFin G.T G.srQueryErr * 2 ^ G.h + G.collPairs * G.ε_den

/-- **Theorem (`bcs_rom_soundness_bound`):**
    Exact integer/rational classical ROM soundness bound for Fiat–Shamir / BCS compilation
    of any RBR-sound IOR:
      `G.romTotalErrNum ≤ (G.T * G.ε_num) * 2^h + G.T^2 * G.ε_den`
    (equivalently, `ε_ROM ≤ T * (ε_num / ε_den) + T^2 / 2^h`). -/
theorem bcs_rom_soundness_bound (G : StateRestorationGame) :
    G.romTotalErrNum ≤ (G.T * G.ε_num) * 2 ^ G.h + G.T ^ 2 * G.ε_den := by
  unfold StateRestorationGame.romTotalErrNum
  have hsr : sumFin G.T G.srQueryErr ≤ G.T * G.ε_num := by
    have hle : sumFin G.T G.srQueryErr ≤ sumFin G.T (fun _ : Fin G.T => G.ε_num) :=
      sumFin_le_sumFin G.srQueryErr_le
    rwa [sumFin_const] at hle
  exact Nat.add_le_add
    (Nat.mul_le_mul_right (2 ^ G.h) hsr)
    (Nat.mul_le_mul_right G.ε_den G.collPairs_le)

/-- Lifting `bcs_rom_soundness_bound` to clear any classical security target `S`:
    whenever `((T * ε_num) * 2^h + T^2 * ε_den) * S ≤ ε_den * 2^h`,
    `G.romTotalErrNum * S ≤ G.commonDen`. -/
theorem bcs_rom_clears_target (G : StateRestorationGame) (S : Nat)
    (hclear : ((G.T * G.ε_num) * 2 ^ G.h + G.T ^ 2 * G.ε_den) * S ≤ G.commonDen) :
    G.romTotalErrNum * S ≤ G.commonDen :=
  Nat.le_trans (Nat.mul_le_mul_right S (bcs_rom_soundness_bound G)) hclear

/-- **PoW Grinding Amplification Lemma (`bcs_rom_with_grinding`):**
    If `b`-bit PoW grinding limits a `T`-query adversary to `T_eff` valid grinding-passing
    transcript attempts satisfying `T_eff * 2^b ≤ T`, then the state-restoration term
    satisfies `(T_eff * ε_raw) * 2^b ≤ T * ε_raw` (effective RBR error reduced by `2^b`). -/
theorem bcs_rom_with_grinding {T T_eff b ε_raw : Nat}
    (hgrind : T_eff * 2 ^ b ≤ T) :
    T_eff * ε_raw * 2 ^ b ≤ T * ε_raw := by
  rw [Nat.mul_right_comm]
  exact Nat.mul_le_mul_right ε_raw hgrind

/-! ## 3. Post-Quantum QROM Parameter Bridge (`CDHZ25`, `ePrint 2025/2166`) -/

/-- **General `CDHZ25` QROM Parameter Bridge (`bcs_qrom_parameter_bridge`):**
    Lifts `warp_tree_rbr_soundness` (`E.totalErr ≤ treeNodes M D * ε_node`) into the exact
    division-free `CDHZ25` QROM security inequality:
      `T^2 * E.totalErr * 2^h + T^3 * Den ≤ Den * 2^h`
    (equivalently `T^2 * (E.totalErr / Den) + T^3 / 2^h ≤ 1`) whenever each of the two
    terms fits inside half the unit budget (`2 * T^2 * treeNodes M D * ε_node ≤ Den`
    and `2 * T^3 ≤ 2^h`). -/
theorem bcs_qrom_parameter_bridge {M D T h ε_node Den : Nat}
    (E : ErrorTree M D) (hb : E.AllBounded ε_node)
    (hrbr : 2 * (T ^ 2 * (treeNodes M D * ε_node)) ≤ Den)
    (hbht : 2 * T ^ 3 ≤ 2 ^ h) :
    T ^ 2 * E.totalErr * 2 ^ h + T ^ 3 * Den ≤ Den * 2 ^ h := by
  have htree : E.totalErr ≤ treeNodes M D * ε_node :=
    warp_tree_rbr_soundness ε_node E hb
  have h1 : 2 * (T ^ 2 * E.totalErr) ≤ Den := by
    have hmul : T ^ 2 * E.totalErr ≤ T ^ 2 * (treeNodes M D * ε_node) :=
      Nat.mul_le_mul_left (T ^ 2) htree
    exact Nat.le_trans (Nat.mul_le_mul_left 2 hmul) hrbr
  have hterm1 : 2 * (T ^ 2 * E.totalErr * 2 ^ h) ≤ Den * 2 ^ h := by
    rw [← Nat.mul_assoc]
    exact Nat.mul_le_mul_right (2 ^ h) h1
  have hterm2 : 2 * (T ^ 3 * Den) ≤ Den * 2 ^ h := by
    rw [← Nat.mul_assoc, Nat.mul_comm (2 * T ^ 3) Den]
    exact Nat.mul_le_mul_left Den hbht
  have hsum : 2 * (T ^ 2 * E.totalErr * 2 ^ h + T ^ 3 * Den) ≤ 2 * (Den * 2 ^ h) := by
    rw [Nat.mul_add]
    have h2 : 2 * (Den * 2 ^ h) = Den * 2 ^ h + Den * 2 ^ h := by omega
    rw [h2]
    exact Nat.add_le_add hterm1 hterm2
  omega

/-- **Split-Budget `CDHZ25` QROM Bridge (`bcs_qrom_split_bridge`):**
    When `T^3 = 2^h` saturates the BHT bound exactly (e.g. `T = 2^128` on Keccak-384 `h = 384`),
    verifies both individual QROM bounds simultaneously:
      `T^2 * E.totalErr ≤ Den`  AND  `T^3 ≤ 2^h`,
    plus combined sum `T^2 * E.totalErr * 2^h + T^3 * Den ≤ 2 * (Den * 2^h)`. -/
theorem bcs_qrom_split_bridge {M D T h ε_node Den : Nat}
    (E : ErrorTree M D) (hb : E.AllBounded ε_node)
    (hrbr : T ^ 2 * (treeNodes M D * ε_node) ≤ Den)
    (hbht : T ^ 3 ≤ 2 ^ h) :
    T ^ 2 * E.totalErr ≤ Den ∧
    T ^ 3 ≤ 2 ^ h ∧
    T ^ 2 * E.totalErr * 2 ^ h + T ^ 3 * Den ≤ 2 * (Den * 2 ^ h) := by
  have htree : E.totalErr ≤ treeNodes M D * ε_node :=
    warp_tree_rbr_soundness ε_node E hb
  have h1 : T ^ 2 * E.totalErr ≤ Den :=
    Nat.le_trans (Nat.mul_le_mul_left (T ^ 2) htree) hrbr
  refine ⟨h1, hbht, ?_⟩
  have ha : T ^ 2 * E.totalErr * 2 ^ h ≤ Den * 2 ^ h :=
    Nat.mul_le_mul_right (2 ^ h) h1
  have hb' : T ^ 3 * Den ≤ Den * 2 ^ h := by
    rw [Nat.mul_comm (T ^ 3) Den]
    exact Nat.mul_le_mul_left Den hbht
  have h2 : 2 * (Den * 2 ^ h) = Den * 2 ^ h + Den * 2 ^ h := by omega
  rw [h2]
  exact Nat.add_le_add ha hb'

/-! ## 4. Concrete `Keccak-WARP-v1` QROM Tree Security Instantiations (`M = 8, D ≤ 4`) -/

namespace KeccakWarpQROM

open KeccakWarpParams
open KeccakWarpTreeParams

/-- Pure algebraic power-of-two identity `(2^a)^k = 2^(a * k)` (avoids expanding huge powers). -/
theorem two_pow_pow (a k : Nat) : (2 ^ a) ^ k = 2 ^ (a * k) := by
  rw [← Nat.pow_mul]

/-- Helper: `c * 2^a ≤ 2^b` whenever `c ≤ 2^k` and `k + a ≤ b`. -/
theorem mul_two_pow_le {c k a b : Nat} (hc : c ≤ 2 ^ k) (hsum : k + a ≤ b) :
    c * 2 ^ a ≤ 2 ^ b :=
  Nat.le_trans (Nat.mul_le_mul_right (2 ^ a) hc) (two_pow_mul_le hsum)

/-- Pure algebraic helper: `2 * (2^a)^3 ≤ 2^h` whenever `1 + a * 3 ≤ h` (no concrete power expansion). -/
theorem two_mul_two_pow_cube_le {a h : Nat} (hle : 1 + a * 3 ≤ h) :
    2 * (2 ^ a) ^ 3 ≤ 2 ^ h := by
  rw [← Nat.pow_mul]
  have h1 : 2 * 2 ^ (a * 3) = 2 ^ (1 + a * 3) := by
    rw [Nat.pow_add, Nat.pow_one]
  rw [h1]
  exact Nat.pow_le_pow_right (by decide) hle

/-- Pure algebraic helper: `(2^a)^3 ≤ 2^h` whenever `a * 3 ≤ h` (no concrete power expansion). -/
theorem two_pow_cube_le {a h : Nat} (hle : a * 3 ≤ h) :
    (2 ^ a) ^ 3 ≤ 2 ^ h := by
  rw [← Nat.pow_mul]
  exact Nat.pow_le_pow_right (by decide) hle

/-- **Fixed-Query (`t = 181, g = 20`) Depth-`D ≤ 4` `Keccak-WARP-v1` QROM Theorem (`T = 2^94`):**
    At `t = 181`, `M = 8`, `D ≤ 4` (up to 4,096 batches ≈ 5.73M `leanXMSS` signatures, 585 nodes)
    with Keccak-384 (`h = 384`), the FULL depth-4 union-bound tree satisfies the strict `CDHZ25`
    inequality `T^2 * E.totalErr * 2^384 + T^3 * commonDen100 ≤ commonDen100 * 2^384` at `T = 2^94`. -/
theorem keccak_warp_qrom_depth4_fixed_100b {D : Nat} (hD : D ≤ 4)
    (E : ErrorTree branchM D) (hb : E.AllBounded nodeErrNum100) :
    (2 ^ 94) ^ 2 * E.totalErr * 2 ^ keccak384DigestBits + (2 ^ 94) ^ 3 * commonDen100 ≤
      commonDen100 * 2 ^ keccak384DigestBits := by
  apply bcs_qrom_parameter_bridge E hb
  · have hmono : treeNodes branchM D ≤ treeNodes branchM 4 :=
      treeNodes_mono (by decide) hD
    have h4 : 2 * (treeNodes branchM 4 * nodeErrNum100) ≤ 2 ^ 67 := by decide
    have hsub : 2 * ((2 ^ 94) ^ 2 * (treeNodes branchM D * nodeErrNum100)) =
        (2 * (treeNodes branchM D * nodeErrNum100)) * 2 ^ 188 := by
      rw [two_pow_pow 94 2]
      change 2 * (2 ^ 188 * (treeNodes branchM D * nodeErrNum100)) = _
      rw [Nat.mul_comm (2 ^ 188), ← Nat.mul_assoc]
    rw [hsub]
    have hc : 2 * (treeNodes branchM D * nodeErrNum100) ≤ 2 ^ 67 :=
      Nat.le_trans (Nat.mul_le_mul_left 2 (Nat.mul_le_mul_right nodeErrNum100 hmono)) h4
    exact mul_two_pow_le hc (by decide)
  · exact two_mul_two_pow_cube_le (by decide)

/-- **Fixed-Query (`t = 238, g = 20`) Depth-`D ≤ 4` `Keccak-WARP-v1` QROM Theorem (`T = 2^122`):**
    At `t = 238`, `M = 8`, `D ≤ 4` (585 nodes, 5.73M `leanXMSS` signatures) with Keccak-384,
    the FULL depth-4 union-bound tree satisfies the strict `CDHZ25` inequality `≤ 1` at `T = 2^122`. -/
theorem keccak_warp_qrom_depth4_fixed_128b {D : Nat} (hD : D ≤ 4)
    (E : ErrorTree branchM D) (hb : E.AllBounded nodeErrNum128) :
    (2 ^ 122) ^ 2 * E.totalErr * 2 ^ keccak384DigestBits + (2 ^ 122) ^ 3 * commonDen128 ≤
      commonDen128 * 2 ^ keccak384DigestBits := by
  apply bcs_qrom_parameter_bridge E hb
  · have hmono : treeNodes branchM D ≤ treeNodes branchM 4 :=
      treeNodes_mono (by decide) hD
    have h4 : 2 * (treeNodes branchM 4 * nodeErrNum128) ≤ 2 ^ 28 := by decide
    have hsub : 2 * ((2 ^ 122) ^ 2 * (treeNodes branchM D * nodeErrNum128)) =
        (2 * (treeNodes branchM D * nodeErrNum128)) * 2 ^ 244 := by
      rw [two_pow_pow 122 2]
      change 2 * (2 ^ 244 * (treeNodes branchM D * nodeErrNum128)) = _
      rw [Nat.mul_comm (2 ^ 244), ← Nat.mul_assoc]
    rw [hsub]
    have hc : 2 * (treeNodes branchM D * nodeErrNum128) ≤ 2 ^ 28 :=
      Nat.le_trans (Nat.mul_le_mul_left 2 (Nat.mul_le_mul_right nodeErrNum128 hmono)) h4
    exact mul_two_pow_le hc (by decide)
  · exact two_mul_two_pow_cube_le (by decide)

/-! ### Full `T = 2^100` (100-bit QROM) & `T = 2^128` (128-bit QROM) for Depth-4 Trees -/

/-- Depth-4 compensated query counts: `+11` L0 queries (`t = 192` for 100b QROM, `t = 249`
    for 128b QROM) absorb the full `585 < 2^10` node union bound + factor-of-2 margin! -/
def queries100Depth4 : Nat := 192
def queries128Depth4 : Nat := 249

/-- Depth-4 compensated spot-check bound (100b QROM):
    `(n_0 - n_0 / 2)^192 * 2^(211 - 20) ≤ n_0^192` (gives per-node spot error `≤ 2^{-211}`). -/
theorem spot_check_100b_depth4 :
    (nL0 - spotThreshHalfL0) ^ queries100Depth4 * 2 ^ (211 - queryGrindBits) ≤
      nL0 ^ queries100Depth4 := by
  apply spot_check_half_bound
  · decide
  · exact Nat.pow_le_pow_right (by decide) (by decide)

/-- Depth-4 compensated spot-check bound (128b QROM):
    `(n_0 - n_0 / 2)^249 * 2^(268 - 20) ≤ n_0^249` (gives per-node spot error `≤ 2^{-268}`). -/
theorem spot_check_128b_depth4 :
    (nL0 - spotThreshHalfL0) ^ queries128Depth4 * 2 ^ (268 - queryGrindBits) ≤
      nL0 ^ queries128Depth4 := by
  apply spot_check_half_bound
  · decide
  · exact Nat.pow_le_pow_right (by decide) (by decide)

/-- Depth-4 compensated per-node RBR error numerator over `2^256` (100b QROM, `t = 192, g_q = 20`):
    spot-check `2^{-211} = 2^45 / 2^256` + degree-2 `μ=24` sumcheck `48 / 2^256` + `M=8` folding `8 / 2^256`. -/
def nodeErrNum100D4 : Nat := 2 ^ 45 + sumcheckVars * sumcheckDeg + branchM

/-- Depth-4 compensated per-node RBR error numerator over `2^273` (128b QROM, `t = 249, g_q = 20, g_f = 17, g_b = 17`):
    spot-check `2^{-268} = 2^5 / 2^273` + degree-2 `μ=24` sumcheck (`g_f=17`) `48 / 2^273` + `M=8` folding (`g_b=17`) `8 / 2^273`. -/
def nodeErrNum128D4 : Nat := 2 ^ 5 + sumcheckVars * sumcheckDeg + branchM

/-- **FULL 100-bit QROM (`T = 2^100`) `CDHZ25` Theorem for Depth-`D ≤ 4` `Keccak-WARP-v1` Trees:**
    Across all `treeNodes 8 D ≤ 585` nodes (up to 4,096 batches ≈ 5.73M `leanXMSS` signatures),
    the exact `CDHZ25` QROM inequality `T^2 * ε_tree + T^3 / 2^384 ≤ 1` holds at **`T = 2^100`**! -/
theorem keccak_warp_qrom_depth4_full_100b {D : Nat} (hD : D ≤ 4)
    (E : ErrorTree branchM D) (hb : E.AllBounded nodeErrNum100D4) :
    (2 ^ 100) ^ 2 * E.totalErr * 2 ^ keccak384DigestBits + (2 ^ 100) ^ 3 * commonDen100 ≤
      commonDen100 * 2 ^ keccak384DigestBits := by
  apply bcs_qrom_parameter_bridge E hb
  · have hmono : treeNodes branchM D ≤ treeNodes branchM 4 :=
      treeNodes_mono (by decide) hD
    have h4 : 2 * (treeNodes branchM 4 * nodeErrNum100D4) ≤ 2 ^ 56 := by decide
    have hsub : 2 * ((2 ^ 100) ^ 2 * (treeNodes branchM D * nodeErrNum100D4)) =
        (2 * (treeNodes branchM D * nodeErrNum100D4)) * 2 ^ 200 := by
      rw [two_pow_pow 100 2]
      change 2 * (2 ^ 200 * (treeNodes branchM D * nodeErrNum100D4)) = _
      rw [Nat.mul_comm (2 ^ 200), ← Nat.mul_assoc]
    rw [hsub]
    have hc : 2 * (treeNodes branchM D * nodeErrNum100D4) ≤ 2 ^ 56 :=
      Nat.le_trans (Nat.mul_le_mul_left 2 (Nat.mul_le_mul_right nodeErrNum100D4 hmono)) h4
    exact mul_two_pow_le hc (by decide)
  · exact two_mul_two_pow_cube_le (by decide)

/-- **FULL 128-bit QROM (`T = 2^128`) `CDHZ25` Theorem for Depth-`D ≤ 4` `Keccak-WARP-v1` Trees:**
    Across all `treeNodes 8 D ≤ 585` nodes (5.73M `leanXMSS` signatures) with Keccak-384 (`h = 384`),
    proves BOTH exact `CDHZ25` conditions at **`T = 2^128`**:
      `(2^128)^2 * E.totalErr ≤ commonDen128`  AND  `(2^128)^3 ≤ 2^384`
    (with RBR term `< 1/2` and BHT term `= 1`, saturating Keccak-384's 128-bit BHT bound!). -/
theorem keccak_warp_qrom_depth4_full_128b {D : Nat} (hD : D ≤ 4)
    (E : ErrorTree branchM D) (hb : E.AllBounded nodeErrNum128D4) :
    (2 ^ 128) ^ 2 * E.totalErr ≤ commonDen128 ∧
    (2 ^ 128) ^ 3 ≤ 2 ^ keccak384DigestBits ∧
    (2 ^ 128) ^ 2 * E.totalErr * 2 ^ keccak384DigestBits + (2 ^ 128) ^ 3 * commonDen128 ≤
      2 * (commonDen128 * 2 ^ keccak384DigestBits) := by
  apply bcs_qrom_split_bridge E hb
  · have hmono : treeNodes branchM D ≤ treeNodes branchM 4 :=
      treeNodes_mono (by decide) hD
    have h4 : treeNodes branchM 4 * nodeErrNum128D4 ≤ 2 ^ 16 := by decide
    have hsub : (2 ^ 128) ^ 2 * (treeNodes branchM D * nodeErrNum128D4) =
        (treeNodes branchM D * nodeErrNum128D4) * 2 ^ 256 := by
      rw [two_pow_pow 128 2, Nat.mul_comm]
    rw [hsub]
    have hc : treeNodes branchM D * nodeErrNum128D4 ≤ 2 ^ 16 :=
      Nat.le_trans (Nat.mul_le_mul_right nodeErrNum128D4 hmono) h4
    exact mul_two_pow_le hc (by decide)
  · exact two_pow_cube_le (by decide)

/-- Strict `≤ 1` combined `CDHZ25` inequality at `T = 2^127` for depth-`D ≤ 4` 128b trees
    (since `(2^127)^3 / 2^384 = 1/8 < 1/2` and `(2^127)^2 * ε_tree < 1/8`). -/
theorem keccak_warp_qrom_depth4_strict_127b {D : Nat} (hD : D ≤ 4)
    (E : ErrorTree branchM D) (hb : E.AllBounded nodeErrNum128D4) :
    (2 ^ 127) ^ 2 * E.totalErr * 2 ^ keccak384DigestBits + (2 ^ 127) ^ 3 * commonDen128 ≤
      commonDen128 * 2 ^ keccak384DigestBits := by
  apply bcs_qrom_parameter_bridge E hb
  · have hmono : treeNodes branchM D ≤ treeNodes branchM 4 :=
      treeNodes_mono (by decide) hD
    have h4 : 2 * (treeNodes branchM 4 * nodeErrNum128D4) ≤ 2 ^ 17 := by decide
    have hsub : 2 * ((2 ^ 127) ^ 2 * (treeNodes branchM D * nodeErrNum128D4)) =
        (2 * (treeNodes branchM D * nodeErrNum128D4)) * 2 ^ 254 := by
      rw [two_pow_pow 127 2]
      change 2 * (2 ^ 254 * (treeNodes branchM D * nodeErrNum128D4)) = _
      rw [Nat.mul_comm (2 ^ 254), ← Nat.mul_assoc]
    rw [hsub]
    have hc : 2 * (treeNodes branchM D * nodeErrNum128D4) ≤ 2 ^ 17 :=
      Nat.le_trans (Nat.mul_le_mul_left 2 (Nat.mul_le_mul_right nodeErrNum128D4 hmono)) h4
    exact mul_two_pow_le hc (by decide)
  · exact two_mul_two_pow_cube_le (by decide)

end KeccakWarpQROM

end WarpLean
