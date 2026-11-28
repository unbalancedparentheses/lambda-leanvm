# Track 4 Milestone 3: Fiat–Shamir BCS Compilation & Verified Executable `Keccak-WARP-v1` Verifier

- **Date:** 2026-11-27
- **Project:** [formal/warp-lean/](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/lakefile.toml) (8 modules, **90 kernel-audited theorems total**: 38 Milestone 1 + 26 Milestone 2 + 26 new Milestone 3)
- **Toolchain:** Lean `v4.32.1` (`Lake 5.0.0`, pure Lean 4 core — **zero Mathlib / zero external dependencies**, full clean build in **~5 s**)
- **Verification Status:** **100% kernel-checked** (`lake clean && lake build` + `lake env lean WarpLean/CheckAxioms.lean` + `lake env leanchecker WarpLean`), **0 `sorry`**, **0 warnings**, **0 `native_decide` (`Lean.ofReduceBool`)**, **0 custom axioms** (only Lean's standard logical axioms `{propext, Classical.choice, Quot.sound}`).
- **Prior Milestones:** [track4-warp-lean-formalization.md](file:///home/unbalancedparen/projects/zk-research/notes/track4-warp-lean-formalization.md), [track4-milestone2-depth-sumcheck.md](file:///home/unbalancedparen/projects/zk-research/notes/track4-milestone2-depth-sumcheck.md)

---

## 1. End-to-End Formal Verification Stack (`leanVM/formal/` Bar Reached)

With Milestone 3, `WarpLean` now spans the complete formal verification stack for `Keccak-WARP-v1` — from abstract linear codes and exact finite combinatorics, through unbounded-depth WARP tree extraction and Fiat–Shamir / BCS ROM & QROM compilation, all the way down to a **computable, kernel-checked Lean 4 verifier (`verifyWarpStep`)** with proved completeness, soundness, and executable smoke tests:

| Layer | Module | Key Proved Guarantees |
| :--- | :--- | :--- |
| 1. Coding Theory | [LinearCode.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/LinearCode.lean) | `linear_combination_mem`, `unique_erasure_recovery`, `unique_decoding_radius`, `hamming_triangle_ineq`, `disagreement_lower_bound` |
| 2. L0 Spot-Checks | [SpotCheck.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/SpotCheck.lean) | `passingCount_eq_pow`, `spot_check_soundness_count`, `spot_check_rbr_bound` |
| 3. Straightline Extractor | [StraightlineExtractor.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/StraightlineExtractor.lean) | `bad_set_decomposition`, `warp_erasure_extraction_sound`, `warp_erasure_children_recovery`, `warp_soundness_dichotomy`, `warp_linear_claim_consistency` |
| 4. Concrete L0 Params | [KeccakWarpParams.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/KeccakWarpParams.lean) | `spot_check_100b_L0_slack`, `spot_check_128b_L0_slack`, `keccak_warp_v1_100b_soundness`, `keccak_warp_v1_128b_soundness`, `keccak384_bht_bounds`, `frs_factor641_bounds` |
| 5. Multilinear Sumcheck | [SumcheckSoundness.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/SumcheckSoundness.lean) | `evalPoly_divLinear`, `poly_root_count_le`, `sumcheck_completeness`, `sumcheck_rbr_round_count`, `sumcheck_union_bound`, `sumcheck_union_bound_mul` |
| 6. Unbounded-Depth Trees | [DepthInduction.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/DepthInduction.lean) | `treeNodes_formula`, `warp_tree_erasure_induction`, `warp_tree_rbr_soundness`, `keccak_warp_v1_tree_soundness_100b`, `keccak_warp_v1_tree_soundness_128b` |
| **7. Fiat–Shamir / BCS** | [FiatShamirBCS.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/FiatShamirBCS.lean) | `collision_pair_count`, **`bcs_rom_soundness_bound`**, `bcs_rom_with_grinding`, **`bcs_qrom_parameter_bridge`**, `keccak_warp_qrom_depth4_full_100b`, `keccak_warp_qrom_depth4_full_128b` |
| **8. Verified Verifier** | [VerifiedVerifier.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/VerifiedVerifier.lean) | **`verifyWarpStep`**, **`verifyWarpStep_complete`**, **`verifyWarpStep_sound`**, `verifyWarpStep_sumcheck_rbr_bound`, 5 zero-axiom `GF2` smoke tests |

---

## 2. Detailed Theorem Inventory (Milestone 3)

### 2.1 [WarpLean/FiatShamirBCS.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/FiatShamirBCS.lean)

1. **Exact Finite Random-Oracle Collision Counting:**
   - **`collision_pair_count`:** Over any output domain `Fin H`, the exact number of colliding pairs `(a, b) ∈ (Fin H)^2` with `a = b` is `H` (out of `H^2`, exact ratio `1 / H`).
   - **`unorderedPairs_le_sq`:** Exact unordered pair count `T * (T - 1) / 2 ≤ T^2` among `T` oracle queries.

2. **Classical ROM State-Restoration / BCS Compilation (`CMS19`):**
   - **`StateRestorationGame`:** Models a `T`-query ROM prover against an RBR-sound IOR with max per-query RBR soundness error `ε_num / ε_den` (after PoW grinding) and Merkle/RO digest width `h` bits.
   - **`bcs_rom_soundness_bound`:** Proves exact division-free integer/rational classical ROM soundness:
     $$\mathrm{romTotalErrNum} \;\le\; (T \cdot \varepsilon_{\mathrm{num}}) \cdot 2^h + T^2 \cdot \varepsilon_{\mathrm{den}}$$
     (equivalently $\varepsilon_{\mathrm{ROM}} \le T \cdot \varepsilon_{\mathrm{rbr}} + T^2 / 2^h$).
   - **`bcs_rom_clears_target` & `bcs_rom_with_grinding`:** Lifts `bcs_rom_soundness_bound` to arbitrary security target `S`, and proves `b`-bit PoW grinding (`T_eff * 2^b ≤ T`) reduces effective state-restoration error by `2^b`.

3. **Post-Quantum QROM Parameter Bridge (`CDHZ25`, `ePrint 2025/2166`):**
   - **`bcs_qrom_parameter_bridge`:** Lifts `warp_tree_rbr_soundness` (`E.totalErr ≤ treeNodes M D * ε_node`) into the exact division-free `CDHZ25` QROM inequality:
     $$T^2 \cdot E.\mathrm{totalErr} \cdot 2^h + T^3 \cdot \mathrm{Den} \;\le\; \mathrm{Den} \cdot 2^h \qquad\Bigl(\text{i.e., } T^2 \cdot \varepsilon_{\mathrm{tree}} + \frac{T^3}{2^h} \le 1\Bigr).$$
   - **`bcs_qrom_split_bridge`:** Exact split-budget form ($T^2 \cdot \varepsilon_{\mathrm{tree}} \le 1 \land T^3 \le 2^h$), covering exact BHT collision saturation at $T = 2^{128}, h = 384$.
   - **Concrete `Keccak-WARP-v1` Depth-$D \le 4$ Instantiations ($M = 8$, up to $8^4 = 4{,}096$ batches $\approx 5.73\text{M}$ `leanXMSS` signatures, $585$ internal nodes, Keccak-384 $h = 384$):**

   | Profile | Queries $t$ | Depth $D$ / Nodes | Quantum Query Bound $T$ | Proved Exact Inequality | Theorem |
   | :--- | :---: | :---: | :---: | :--- | :--- |
   | Fixed 100b profile | `181` | `D ≤ 4` (585) | $2^{94}$ | $T^2 \varepsilon_{\text{tree}} + T^3 / 2^{384} \le 1$ | `keccak_warp_qrom_depth4_fixed_100b` |
   | Fixed 128b profile | `238` | `D ≤ 4` (585) | $2^{122}$ | $T^2 \varepsilon_{\text{tree}} + T^3 / 2^{384} \le 1$ | `keccak_warp_qrom_depth4_fixed_128b` |
   | **Depth-4 Full 100b QROM** | **`192` (+11)** | **`D ≤ 4` (585)** | **$2^{100}$** | **$T^2 \varepsilon_{\text{tree}} + T^3 / 2^{384} \le 1$** | **`keccak_warp_qrom_depth4_full_100b`** |
   | **Depth-4 Full 128b QROM** | **`249` (+11)** | **`D ≤ 4` (585)** | **$2^{128}$** | **$T^2 \varepsilon_{\text{tree}} \le 1 \;\land\; T^3 \le 2^{384}$** | **`keccak_warp_qrom_depth4_full_128b`** |
   | Depth-4 Strict 127b QROM | `249` (+11) | `D ≤ 4` (585) | $2^{127}$ | $T^2 \varepsilon_{\text{tree}} + T^3 / 2^{384} \le 1$ | `keccak_warp_qrom_depth4_strict_127b` |

   *(Notice the exact accounting: adding just **+11 L0 queries** — `181 → 192` and `238 → 249` — completely absorbs the 585-node depth-4 union bound so the entire 5.73M-signature tree clears full $T = 2^{100}$ / $T = 2^{128}$ QROM!)*

### 2.2 [WarpLean/VerifiedVerifier.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/VerifiedVerifier.lean)

1. **Executable Four-Gate Verifier (`verifyWarpStep`):**
   - `checkParamsWellFormed`: checks `n_0 > 0`, `d > 0`, `2e < d`, `e + k ≤ d`, `k ≤ n_0`, `M > 0`, `t > 0`.
   - `checkSpotQueries`: checks `tr.accWord (tr.queries s) == vLinComb tr.foldChallenges tr.childWords (tr.queries s)` for all `s : Fin t` via `allFin`.
   - `checkSumcheck` / `checkSumcheckRounds`: checks degree `s_k.length ≤ d_sc + 1`, round sum `s_k(0) + s_k(1) == claim_k`, challenge folding `claim_{k+1} = s_k(r_k)`, and terminal evaluation equality across all `μ` rounds.
   - `checkClaimAndPow`: checks `tr.accEval == ∑ r_j * u_j` and PoW threshold `tr.powHashValue * 2^g ≤ tr.powHashBound`.

2. **Completeness & Soundness Theorems:**
   - **`verifyWarpStep_complete`:** Any honest WARP folding + valid `SumcheckInstance` transcript + valid linear claim & PoW nonce guarantees `verifyWarpStep p tr = true`.
   - **`verifyWarpStep_sound`:** Whenever `verifyWarpStep p tr = true`, directly establishes:
     1. Parameter & erasure-budget invariants (`2e < d`, `e + k ≤ d`, `k ≤ n_0`),
     2. `passesSpotCheck tr.childWords tr.foldChallenges tr.accWord tr.queries`,
     3. Direct invocation of `warp_soundness_dichotomy` (either unique erasure recovery of `cAcc` from `∑ r_j w_j` outside `< d` erasures, or `passingCount * n_0^t ≤ (n_0 - k)^t * totalTuples n_0 t`),
     4. Existence of an accepting `SumcheckProver` strategy `P` satisfying `sumcheckAccepts`,
     5. Exact linear evaluation consistency `tr.accEval = ∑ r_j * u_j` and PoW bound `powHashValue * 2^g ≤ powHashBound`.
   - **`verifyWarpStep_sumcheck_rbr_bound`:** Over any finite field `dom : Fin q → F`, if `verifyWarpStep p tr = true` accepts a false initial sumcheck claim (`tr.sumcheckInitClaim ≠ inst.trueSum`), `sumcheck_union_bound` bounds the induced prover's accepting challenge count by `μ * d_sc * q^(μ - 1)`.

3. **Kernel-Checked Executable Smoke Tests over `GF2` (Standard `propext` Only, Zero `sorry` / `native_decide`):**
   - `smoke_test_valid_passes`: `verifyWarpStep sampleParams sampleValidTranscript = true` (by `decide`)
   - `smoke_test_tampered_spot_fails`: `verifyWarpStep sampleParams sampleTamperedSpot = false` (by `decide`)
   - `smoke_test_tampered_sumcheck_fails`: `verifyWarpStep sampleParams sampleTamperedSumcheck = false` (by `decide`)
   - `smoke_test_tampered_claim_fails`: `verifyWarpStep sampleParams sampleTamperedClaim = false` (by `decide`)
   - `smoke_test_tampered_pow_fails`: `verifyWarpStep sampleParams sampleTamperedPow = false` (by `decide`)

---

## 3. Full Kernel Build, `leanchecker`, & `#print axioms` Audit

Reproduce from `/home/unbalancedparen/projects/zk-research/formal/warp-lean/`:

```bash
export PATH="/home/unbalancedparen/.elan/toolchains/leanprover--lean4---v4.32.1/bin:$PATH"
lake clean && lake build && lake env lean WarpLean/CheckAxioms.lean && lake env leanchecker WarpLean
```

Exact `#print axioms` output for all **26 new Milestone 3 theorems** (in addition to all 64 Milestone 1+2 theorems, **90 total**, **0 `sorryAx`, 0 `Lean.ofReduceBool`, 0 custom axioms, 0 warnings**):

```text
-- 7. FiatShamirBCS (Milestone 3)
'WarpLean.collision_pair_count' depends on axioms: [propext, Quot.sound]
'WarpLean.unorderedPairs_le_sq' depends on axioms: [propext, Quot.sound]
'WarpLean.bcs_rom_soundness_bound' depends on axioms: [propext]
'WarpLean.bcs_rom_clears_target' depends on axioms: [propext]
'WarpLean.bcs_rom_with_grinding' depends on axioms: [propext]
'WarpLean.bcs_qrom_parameter_bridge' depends on axioms: [propext, Quot.sound]
'WarpLean.bcs_qrom_split_bridge' depends on axioms: [propext, Quot.sound]
'WarpLean.KeccakWarpQROM.spot_check_100b_depth4' depends on axioms: [propext, Quot.sound]
'WarpLean.KeccakWarpQROM.spot_check_128b_depth4' depends on axioms: [propext, Quot.sound]
'WarpLean.KeccakWarpQROM.keccak_warp_qrom_depth4_fixed_100b' depends on axioms: [propext, Quot.sound]
'WarpLean.KeccakWarpQROM.keccak_warp_qrom_depth4_fixed_128b' depends on axioms: [propext, Quot.sound]
'WarpLean.KeccakWarpQROM.keccak_warp_qrom_depth4_full_100b' depends on axioms: [propext, Quot.sound]
'WarpLean.KeccakWarpQROM.keccak_warp_qrom_depth4_full_128b' depends on axioms: [propext, Quot.sound]
'WarpLean.KeccakWarpQROM.keccak_warp_qrom_depth4_strict_127b' depends on axioms: [propext, Quot.sound]

-- 8. VerifiedVerifier (Milestone 3)
'WarpLean.allFin_eq_true_iff' depends on axioms: [propext, Quot.sound]
'WarpLean.checkSumcheckRounds_honest' depends on axioms: [propext, Quot.sound]
'WarpLean.checkSumcheckRounds_deg' depends on axioms: [propext]
'WarpLean.checkSumcheckRounds_accepts' depends on axioms: [propext, Quot.sound]
'WarpLean.verifyWarpStep_complete' depends on axioms: [propext, Quot.sound]
'WarpLean.verifyWarpStep_sound' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.verifyWarpStep_sumcheck_rbr_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.SmokeTests.smoke_test_valid_passes' depends on axioms: [propext]
'WarpLean.SmokeTests.smoke_test_tampered_spot_fails' depends on axioms: [propext]
'WarpLean.SmokeTests.smoke_test_tampered_sumcheck_fails' depends on axioms: [propext]
'WarpLean.SmokeTests.smoke_test_tampered_claim_fails' depends on axioms: [propext]
'WarpLean.SmokeTests.smoke_test_tampered_pow_fails' depends on axioms: [propext]
```
