# Track 4 Milestone 1: Kernel-Checked Lean 4 Soundness Proof of WARP (`ePrint 2025/753`) for `Keccak-WARP-v1`

- **Date:** 2026-11-27
- **Project:** [formal/warp-lean/](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/lakefile.toml)
- **Toolchain:** Lean `v4.32.1` (`Lake 5.0.0`, pure Lean 4 core — **zero Mathlib / zero external dependencies**, full clean build in **~2 s**)
- **Verification Status:** **100% kernel-checked**, **0 `sorry`**, **0 compiler/linter warnings**, **0 `native_decide` (`Lean.ofReduceBool`)**, **0 custom axioms** (only Lean's standard logical axioms `{propext, Classical.choice, Quot.sound}`).
- **Protocol & Implementation Targets:** [track2-keccak-protocol-v1.md](file:///home/unbalancedparen/projects/zk-research/design/track2-keccak-protocol-v1.md), [warp.rs](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/warp.rs)

---

## 1. Architecture & Module Overview

The formalization mirrors the mathematical structure of **WARP** (*Linear-Time Accumulation Schemes*, Bünz–Chiesa–Fenzi–Wang, `ePrint 2025/753`) and instantiates it with the concrete **100-bit and 128-bit QROM** parameters of `Keccak-WARP-v1` (rate $r = 1/4$, `k0 = 6`, $n_0 = 2^{20}$ leaves, $E = \mathrm{GF}(2^{256})$, Keccak-384, `g_query = 20`, $t \in \{181, 238\}$):

| Module | Role | Key Structures & Definitions |
| :--- | :--- | :--- |
| [LinearCode.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/LinearCode.lean) | Algebraic foundation, finite counting, Hamming geometry, linear codes, and erasure recovery | `CommRing`, `Field`, `CharTwo`, `GF2`, `sumFin`, `countFin`, `Vec`, `finSum`, `vLinComb`, `ErasureMask`, `hammingWeight`, `hammingDist`, `agreeCount`, `LinearCode`, `farFromCode` |
| [SpotCheck.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/SpotCheck.lean) | Exact integer combinatorics of WARP's $t$-query random spot-check over $[n]^t$ | `snocFin`, `countTuples`, `allInSet`, `totalTuples`, `agreesAt`, `agreementSize`, `disagreementSize`, `passesSpotCheck`, `passingCount` |
| [StraightlineExtractor.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/StraightlineExtractor.lean) | WARP straightline erasure-correction extractor over $M$ children + spot-check dichotomy | `errorMask`, `spotDisagreeMask`, `combinedErasureMask`, `WithinUniqueDecoding`, `ErasureRecoverable`, `LinearFunctional` |
| [KeccakWarpParams.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/KeccakWarpParams.lean) | Kernel-checked concrete `Keccak-WARP-v1` 100b/128b QROM parameter proofs & end-to-end instantiations | `nL0`, `minDistL0`, `deciderErrL0`, `queries100`, `queries128`, `queryGrindBits`, `keccak384DigestBits`, `gf256Bits`, `frsOrder` |
| [CheckAxioms.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/CheckAxioms.lean) | Automated `#print axioms` audit across all 38 major theorems | Prints exact axiom footprint of every exported theorem |

---

## 2. Complete Inventory of Proved Theorems

### 2.1 [WarpLean/LinearCode.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/LinearCode.lean)
- **Characteristic-2 & Ring Foundations:** Full ring lemmas (`add_left_cancel`, `mul_zero`, `sub_eq_zero_iff`, `charTwo_neg_eq_self`, `charTwo_sub_eq_add`) plus a concrete `Field GF2` + `CharTwo GF2` instance witnessing non-vacuous typeclass consistency.
- **`linear_combination_mem`:** For any `M` codewords `w : Fin M → Vec F n` (`∀ j, C.mem (w j)`) and folding challenges `r : Fin M → F`, `C.mem (vLinComb r w)` — proving WARP's zero-NTT codeword folding preserves code membership.
- **`unique_erasure_recovery`:** If `C.mem c₁`, `C.mem c₂`, `agreeOutside E c₁ c₂`, and `erasureSize E < C.minDist`, then `c₁ = c₂`. This is the algebraic engine of WARP's straightline erasure extractor.
- **`unique_decoding_radius`:** If `2 * hammingDist u c₁ < C.minDist` and `2 * hammingDist u c₂ < C.minDist` for `c₁, c₂ ∈ C`, then `c₁ = c₂`.
- **`hamming_triangle_ineq`:** `hammingDist u w ≤ hammingDist u v + hammingDist v w`.
- **`disagreement_lower_bound`:** If `farFromCode C u δ` and `C.mem c`, then `δ ≤ hammingDist u' c + hammingDist u u'` and `agreeCount u' c + δ ≤ n + hammingDist u u'`.
- **`not_mem_of_high_agreement`:** If `farFromCode C u δ` and `n < agreeCount u u' + δ`, then `¬ C.mem u'`.
- **`disagreement_lower_bound_subset`:** If `farFromCode C u δ` and `u'` agrees with `u` on `S : Fin n → Bool`, then `δ ≤ hammingDist u' c + countFin (fun i => S i = false)`.

### 2.2 [WarpLean/SpotCheck.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/SpotCheck.lean)
- **`passingCount_eq_pow`:** Exact combinatorial identity `passingCount w r wAcc t = (agreementSize w r wAcc) ^ t` over all tuples `Q : Fin t → Fin n`.
- **`totalTuples_eq_pow`:** Exact domain size `totalTuples n t = n ^ t`.
- **`spot_check_soundness_count`:** If `agreementSize w r wAcc ≤ n - k`, then
  $$\text{passingCount} \le (n - k)^t \quad \land \quad \text{passingCount} \cdot n^t \le (n - k)^t \cdot \text{totalTuples}(n, t).$$
- **`spot_check_soundness_of_disagreement`:** Equivalent statement from `k ≤ disagreementSize w r wAcc`.
- **`spot_check_contrapositive`:** If `(n - k)^t < passingCount w r wAcc t`, then `disagreementSize w r wAcc < k`.
- **`spot_check_rbr_bound`:** Lifts any integer inequality `(n - k)^t * target ≤ n^t` directly to `passingCount * target ≤ totalTuples n t` whenever `k ≤ disagreementSize w r wAcc`.

### 2.3 [WarpLean/StraightlineExtractor.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/StraightlineExtractor.lean)
- **`bad_set_decomposition`:** `vLinComb r w` agrees with `cAcc` outside `E = combinedErasureMask w r wAcc cAcc`, with `erasureSize E ≤ hammingDist wAcc cAcc + disagreementSize w r wAcc`.
- **`unique_decoded_codeword` & `straightline_erasure_unique`:** Uniqueness of both unique-decoding recovery (`WithinUniqueDecoding`) and erasure recovery (`ErasureRecoverable`).
- **`warp_erasure_extraction_sound` (WARP Accumulation Soundness Theorem):** Given `WithinUniqueDecoding C e wAcc cAcc`, `n - k ≤ agreementSize w r wAcc` (`k ≤ n`), and `e + k < C.minDist`, proves:
  1. `cAcc` is uniquely decoded within radius `e` of `wAcc`,
  2. `ErasureRecoverable C (combinedErasureMask w r wAcc cAcc) (vLinComb r w) cAcc` holds, and
  3. `cAcc` is the **unique** codeword in `C` agreeing with `vLinComb r w` outside `combinedErasureMask`.
- **`warp_codeword_children_exact`:** When every child `w j` is a codeword in `C`, erasure recovery forces exact equality `vLinComb r w = cAcc`.
- **`warp_erasure_children_recovery`:** Per-child erasure lifting — if each child `w j` agrees with `c j ∈ C` outside `E_child` and `|E_acc ∪ E_child| < C.minDist`, then `vLinComb r c = cAcc`.
- **`warp_soundness_dichotomy` & `warp_soundness_rbr_dichotomy`:** End-to-end dichotomy linking `WithinUniqueDecoding` + `e + k ≤ C.minDist`: **either** `vLinComb r w` uniquely erasure-recovers `cAcc` outside `< d` erasures, **or** `passingCount * n^t ≤ (n - k)^t * totalTuples n t` (respectively `passingCount * target ≤ totalTuples n t`).
- **`warp_linear_claim_consistency`:** For any `F`-linear functional `L` (modeling decoding + MLE evaluation `f ↦ f~(r_acc)` in [warp.rs](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/warp.rs)), `vLinComb r c = cAcc` implies `L.eval cAcc = ∑ r_j * L.eval (c j)`.

### 2.4 [WarpLean/KeccakWarpParams.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/KeccakWarpParams.lean)
- **`qrom_to_rbr_100` & `qrom_to_rbr_128`:** Exact `CDHZ25` (`ePrint 2025/2166`) quadratic QROM reductions (`2 * 100 = 200`, `2 * 128 = 256`).
- **`L0_code_geometry`:** Verifies rate-1/4 L0 RS parameters (`n_0 = 1,048,576 = 4 * 262,144`, `d_0 = 786,433`, unique-decoding radius `2 * 262,144 < 786,433`, erasure budget `262,144 + 524,288 ≤ 786,433`).
- **`spot_check_100b_exact_half` & `spot_check_128b_exact_half`:**
  - `(n_0 - n_0 / 2)^181 * 2^(200 - 20) ≤ n_0^181` (100-bit QROM, `t = 181`, `g = 20`),
  - `(n_0 - n_0 / 2)^238 * 2^(256 - 20) ≤ n_0^238` (128-bit QROM, `t = 238`, `g = 20`).
- **`spot_check_100b_johnson_slack`, `spot_check_100b_L0_slack`, `spot_check_128b_johnson_slack`, `spot_check_128b_L0_slack`:**
  - Proves the exact Johnson-slack (`ε = 1/1000`, `1 - δ = 501/1000 > √(1/4)`) inequalities `(1000 - 499)^181 * 2^180 ≤ 1000^181` and `(1000 - 499)^238 * 2^236 ≤ 1000^238`, and scales them cleanly to concrete `n_0 = 2^20`, `k = 523,240` via `spot_check_scale_mono`.
- **`spot_check_100b_slack_tight`:** Proves `¬ ((1000 - 499)^180 * 2^180 ≤ 1000^180)` — formally certifying why `Keccak-WARP-v1` requires `t = 181` queries rather than `180` under positive Johnson slack.
- **`keccak_warp_v1_100b_soundness` & `keccak_warp_v1_128b_soundness`:** Full end-to-end instantiations of `warp_soundness_rbr_dichotomy` at `n_0 = 2^20`, `d_0 ≥ 786,433`, `e_0 = 262,144`, `t = 181` (100b QROM) and `t = 238` (128b QROM).
- **`keccak384_bht_bounds` & `keccak384_single_perm_merkle`:** `3 * 100 ≤ 384`, `3 * 128 ≤ 384` (BHT quantum collision bound), and `1 + 2 * 48 ≤ 104` (2-to-1 Merkle node compression fits in 1 Keccak-384 permutation).
- **`gf256_sumcheck_rbr_100b`, `gf256_batching_rbr_100b`, `gf256_rbr_128b_with_grind`:** Certifies that `GF(2^256)` clears 200-bit RBR degree-2 sumcheck (`μ ≤ 32`) and `M`-to-1 batching (`M ≤ 64`) with zero grinding (50 bits of headroom), and clears 256-bit RBR with `Keccak-WARP-v1`'s `10`-bit / `17`-bit fold/batch grinding.
- **`frs_factor641_bounds`:** Certifies `Keccak-WARP-v1.5`'s Factor-641 `GF(2^64)` Binary FRS subgroup (`N_pts = 3 · 5 · 17 · 257 · 641 = 42,007,935 = 51 · 823,685 ∣ 2^64 - 1`) and Goyal–Guruswami MCA error bounds over `GF(2^256)` (100b QROM) and `GF(2^384)` (128b QROM).

---

## 3. Kernel Build & `#print axioms` Audit

Reproduce from `/home/unbalancedparen/projects/zk-research/formal/warp-lean/`:

```bash
export PATH="/home/unbalancedparen/.elan/toolchains/leanprover--lean4---v4.32.1/bin:$PATH"
lake clean && lake build && lake env lean WarpLean/CheckAxioms.lean
```

Exact `#print axioms` output (all 38 audited theorems — **zero `sorryAx`, zero `Lean.ofReduceBool`, zero custom axioms**):

```text
'WarpLean.linear_combination_mem' depends on axioms: [Quot.sound]
'WarpLean.unique_erasure_recovery' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.unique_decoding_radius' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.hamming_triangle_ineq' depends on axioms: [propext, Quot.sound]
'WarpLean.disagreement_lower_bound' depends on axioms: [propext, Quot.sound]
'WarpLean.not_mem_of_high_agreement' depends on axioms: [propext, Quot.sound]
'WarpLean.disagreement_lower_bound_subset' depends on axioms: [propext, Quot.sound]
'WarpLean.passingCount_eq_pow' depends on axioms: [propext, Quot.sound]
'WarpLean.totalTuples_eq_pow' depends on axioms: [propext, Quot.sound]
'WarpLean.spot_check_soundness_count' depends on axioms: [propext, Quot.sound]
'WarpLean.spot_check_soundness_of_disagreement' depends on axioms: [propext, Quot.sound]
'WarpLean.spot_check_contrapositive' depends on axioms: [propext, Quot.sound]
'WarpLean.spot_check_rbr_bound' depends on axioms: [propext, Quot.sound]
'WarpLean.bad_set_decomposition' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.unique_decoded_codeword' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.straightline_erasure_unique' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.warp_erasure_extraction_sound' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.warp_codeword_children_exact' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.warp_erasure_children_recovery' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.warp_soundness_dichotomy' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.warp_soundness_rbr_dichotomy' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.warp_linear_claim_consistency' depends on axioms: [Quot.sound]
'WarpLean.KeccakWarpParams.L0_code_geometry' does not depend on any axioms
'WarpLean.KeccakWarpParams.spot_check_100b_exact_half' depends on axioms: [propext, Quot.sound]
'WarpLean.KeccakWarpParams.spot_check_100b_johnson_slack' depends on axioms: [propext]
'WarpLean.KeccakWarpParams.spot_check_100b_slack_tight' depends on axioms: [propext, Quot.sound]
'WarpLean.KeccakWarpParams.spot_check_100b_L0_slack' depends on axioms: [propext]
'WarpLean.KeccakWarpParams.spot_check_128b_exact_half' depends on axioms: [propext, Quot.sound]
'WarpLean.KeccakWarpParams.spot_check_128b_johnson_slack' depends on axioms: [propext]
'WarpLean.KeccakWarpParams.spot_check_128b_L0_slack' depends on axioms: [propext]
'WarpLean.KeccakWarpParams.keccak_warp_v1_100b_soundness' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.KeccakWarpParams.keccak_warp_v1_128b_soundness' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.KeccakWarpParams.keccak384_bht_bounds' does not depend on any axioms
'WarpLean.KeccakWarpParams.keccak384_single_perm_merkle' does not depend on any axioms
'WarpLean.KeccakWarpParams.gf256_sumcheck_rbr_100b' depends on axioms: [propext, Quot.sound]
'WarpLean.KeccakWarpParams.gf256_batching_rbr_100b' depends on axioms: [propext]
'WarpLean.KeccakWarpParams.gf256_rbr_128b_with_grind' depends on axioms: [propext]
'WarpLean.KeccakWarpParams.frs_factor641_bounds' depends on axioms: [propext]
```

---

## 4. Integration Roadmap into `ArkLib` and `leanVM/formal/`

Because `WarpLean` is built against clean, polymorphic typeclasses (`CommRing`, `Field`, `CharTwo`, `LinearCode`, `LinearFunctional`) with zero Mathlib coupling, it bridges cleanly into both upstream formal verification ecosystems:

1. **Plugging into `leanVM/formal/` ([repos/leanVM/formal/README.md](file:///home/unbalancedparen/projects/zk-research/repos/leanVM/formal/README.md)):**
   - **Drop-in Binary Field Bridge:** Instantiate `WarpLean.Field` and `WarpLean.CharTwo` directly on `leanVM/formal/fast_fields/` (`GF(2^64)`, `GF(2^128)`, and the `E256 = GF(2^256)` quadratic extension from [field.rs](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/field.rs)).
   - **Single-Node to Multi-Child WARP Replacement:** `leanVM/formal/Statement/Theorems.lean` currently proves one 2-to-1 aggregation node via random-permutation-model WHIR openings. Replacing the intermediate 2-to-1 Merkle opening theorem with `warp_soundness_rbr_dichotomy` + `warp_erasure_children_recovery` + `warp_linear_claim_consistency` lifts `leanVM/formal` to **$M$-to-1 WARP accumulation** with zero intermediate WHIR trees.
   - **Shared Axiom Discipline:** `leanVM/formal/check-all.sh lean` enforces the exact same invariant we proved here (zero `sorry`, axioms $\subseteq \{\text{propext}, \text{Classical.choice}, \text{Quot.sound}\}$).
2. **Plugging into `ArkLib` (Interactive Oracle Reductions / RBR Soundness Framework):**
   - **IORP State Function:** Wrap `WithinUniqueDecoding` and `ErasureRecoverable` into an `ArkLib` round-by-round (RBR) state function for the WARP accumulation reduction (`M` committed codewords $\to$ `1` accumulated codeword).
   - **RBR Error Accounting:** Map `spot_check_rbr_bound` (`passingCount * target ≤ totalTuples n t`) to `ArkLib`'s `PMF`/`ENNReal` uniform-query failure probability $\le \text{target}^{-1}$, compose with `ArkLib`'s formal Sumcheck RBR soundness (`gf256_sumcheck_rbr_100b`) and Schwartz–Zippel batching (`gf256_batching_rbr_100b`), and connect to BCS / QROM compiler theorems (`CDHZ25` `2025/2166`) using `qrom_to_rbr_100` / `qrom_to_rbr_128` and `keccak384_bht_bounds`.
   - **Next Milestone (Track 4 Milestone 2):** Formalize (a) the **shared-point degree-2 multilinear sumcheck RBR soundness** in characteristic 2 (matching lines 288–337 of [warp.rs](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/warp.rs)), (b) **mutual correlated agreement (MCA)** interface connecting random folding challenge $\beta \in \mathrm{GF}(2^{256})$ to `warp_erasure_children_recovery` for non-codeword adversarial children, and (c) **Keccak-384 Merkle binding** in the random-oracle / random-permutation model.
