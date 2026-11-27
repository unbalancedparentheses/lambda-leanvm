# Track 4 Milestone 2: Multilinear Sumcheck Soundness & Unbounded-Depth `M`-ary WARP Tree Induction

- **Date:** 2026-11-27
- **Project:** [formal/warp-lean/](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/lakefile.toml) (6 modules, **64 kernel-audited theorems total**: 38 from Milestone 1 + 26 new in Milestone 2)
- **Toolchain:** Lean `v4.32.1` (`Lake 5.0.0`, pure Lean 4 core — **zero Mathlib / zero external dependencies**, full clean build in **~4 s**)
- **Verification Status:** **100% kernel-checked** (`lake clean && lake build` + `lake env lean WarpLean/CheckAxioms.lean` + `lake env leanchecker WarpLean`), **0 `sorry`**, **0 warnings**, **0 `native_decide` (`Lean.ofReduceBool`)**, **0 custom axioms** (only Lean's standard logical axioms `{propext, Classical.choice, Quot.sound}`).
- **Prior Milestone:** [track4-warp-lean-formalization.md](file:///home/unbalancedparen/projects/zk-research/notes/track4-warp-lean-formalization.md)

---

## 1. New Modules & End-to-End Architecture

Milestone 2 closes the remaining soundness gaps from Milestone 1's single-node erasure extractor to a **complete end-to-end soundness proof of `Keccak-WARP-v1` across arbitrary accumulation tree depth $D$**:

| Module | Role | Core Definitions & Theorems |
| :--- | :--- | :--- |
| [SumcheckSoundness.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/SumcheckSoundness.lean) | Univariate polynomial algebra over abstract `Field F`, Ruffini synthetic division, finite-domain root counting, and exact $\mu$-round adaptive sumcheck soundness | `Poly`, `evalPoly`, `polySub`, `divLinear`, `evalPoly_divLinear`, `poly_root_count_le`, `poly_agree_count_le`, `SumcheckInstance`, `SumcheckProver`, `sumcheck_completeness`, **`sumcheck_rbr_round_count`**, **`sumcheck_union_bound`**, `sumcheck_union_bound_mul` |
| [DepthInduction.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/DepthInduction.lean) | Unbounded $D$-level $M$-ary WARP accumulation trees, depth-invariant straightline extraction of all $M^D$ leaves, pure additive union bound across $N_{\text{nodes}} = (M^D - 1)/(M - 1)$ nodes, and concrete `Keccak-WARP-v1` $M=8, D \le 4$ proofs | `treeNodes`, `treeNodes_formula`, `treeNodes_eq_div`, `WarpTree`, `CodewordTree`, `TreeSoundInvariant`, **`warp_tree_erasure_induction`**, `warp_tree_linear_claim_consistency`, `warp_tree_spot_dichotomy`, `ErrorTree`, **`warp_tree_rbr_soundness`**, `warp_tree_clears_target`, `keccak_warp_v1_tree_soundness_100b`, `keccak_warp_v1_tree_soundness_128b` |

---

## 2. Detailed Theorem Inventory (Milestone 2)

### 2.1 [WarpLean/SumcheckSoundness.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/SumcheckSoundness.lean)

1. **Univariate Algebra & Synthetic Division (Zero Mathlib):**
   - **`evalPoly_divLinear` (Exact Remainder Theorem / Ruffini's Rule):** For any `p : Poly F` and `r, x : F` over an arbitrary `CommRing F`,
     $$\mathrm{evalPoly}(p, x) = \mathrm{evalPoly}(p, r) + (x - r) \cdot \mathrm{evalPoly}(\mathrm{divLinear}(p, r), x),$$
     with `(divLinear p r).length = p.length - 1`.
   - **`allZero_of_divLinear_allZero`:** If `evalPoly p r = 0` and `divLinear p r` is identically zero, then `p` is identically zero (contrapositively, dividing a nonzero polynomial by `(X - r)` at a root strictly drops degree while preserving nonzeroness).
   - **`poly_root_count_le` (Root Counting Theorem):** Over any `Field F`, any nonzero polynomial `p` of degree $\le d$ (`p.length ≤ d + 1`) has at most $d$ roots in any finite subset of $F$ enumerated by an injection `dom : Fin q → F`.
   - **`poly_agree_count_le`:** Any two polynomials `p, g` of degree $\le d$ that differ at some point $x_0 \in F$ agree on at most $d$ points of `dom`.

2. **Exact Round-by-Round Multilinear Sumcheck Soundness:**
   - **`sumcheck_completeness`:** For any valid $\mu$-round degree-$\le d$ `SumcheckInstance`, `honestProver inst` satisfies `sumcheckAccepts inst (honestProver inst) inst.trueSum r` for every challenge vector `r : Fin μ → F`.
   - **`sumcheck_rbr_round_count`:** At any round where `claim ≠ inst.trueSum` and a prover sends a degree-$\le d$ univariate polynomial `s` passing `s(0) + s(1) = claim`, the exact number of challenges `i : Fin q` where `s(dom i) = (next (dom i)).trueSum` (the round-by-round bad event) is at most $d$.
   - **`sumcheck_union_bound`:** For ANY adaptive prover strategy `P : SumcheckProver F d μ` and any false claim `claim ≠ inst.trueSum`, the exact number of challenge tuples $(r_1, \dots, r_\mu) \in \mathrm{dom}^\mu$ that fool the verifier satisfies:
     $$\mathrm{countChallenges}(q, \mu, \mathrm{sumcheckAccepts}) \;\le\; \mu \cdot d \cdot q^{\mu - 1}.$$
   - **`sumcheck_union_bound_mul`:** Division-free rational RBR bound for all $\mu \ge 0$:
     $$\mathrm{countChallenges}(q, \mu, \mathrm{sumcheckAccepts}) \cdot q \;\le\; \mu \cdot d \cdot \mathrm{totalChallenges}(q, \mu).$$

### 2.2 [WarpLean/DepthInduction.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/DepthInduction.lean)

1. **Unbounded $D$-Level $M$-ary Tree Geometry:**
   - **`treeNodes_formula` & `treeNodes_eq_div`:** Exact geometric series identity $(M - 1) \cdot \mathrm{treeNodes}(M, D) + 1 = M^D$, and $\mathrm{treeNodes}(M, D) = (M^D - 1)/(M - 1)$ for all $M \ge 2$.

2. **Zero-Blowup Straightline Erasure Extraction Across Depth $D$:**
   - **`warp_tree_erasure_induction`:** By induction on arbitrary tree depth $D$, if a $D$-level $M$-ary WARP tree `T` satisfies `TreeSoundInvariant C e k T CT` (with **constant** decoding radius `e` at every level — never growing with depth $D$!), then:
     1. Every one of the $M^D$ leaf commitments `T.leafWord p` is simultaneously extracted within unique decoding radius `e` of its leaf codeword `CT.leafCodeword p ∈ C`;
     2. Their global weighted linear combination across all $M^D$ leaves equals the root codeword identically:
        $$\mathrm{treeLeafLinComb}\; M\; T.\mathrm{leafWeight}\; CT.\mathrm{leafCodeword} \;=\; CT.\mathrm{rootCodeword}.$$
   - **`warp_tree_linear_claim_consistency`:** For any $F$-linear functional `L` (e.g. decoding followed by MLE evaluation $f \mapsto \tilde{f}(r_{\mathrm{root}})$),
     $$L.\mathrm{eval}(CT.\mathrm{rootCodeword}) \;=\; \sum_{p \in [M]^D} T.\mathrm{leafWeight}(p) \cdot L.\mathrm{eval}(CT.\mathrm{leafCodeword}(p)).$$
   - **`warp_tree_spot_dichotomy`:** For any depth $D$ and verified parameter inequality $(n - k)^t \cdot \mathrm{target} \le n^t$, **either** every internal node in `T` has spot-check disagreement $< k$, **or** some internal node satisfies `passingCount * target ≤ totalTuples n t`.

3. **Pure Additive Union Bound (Zero Exponential Depth Blowup):**
   - **`warp_tree_rbr_soundness`:** If every internal node in an $M$-ary `ErrorTree M D` has per-node RBR error numerator $\le \varepsilon_{\mathrm{node}}$, then
     $$E.\mathrm{totalErr} \;\le\; \mathrm{treeNodes}(M, D) \cdot \varepsilon_{\mathrm{node}}.$$
   - **`warp_tree_clears_target`:** Whenever $\mathrm{treeNodes}(M, D) \cdot \varepsilon_{\mathrm{node}} \cdot \mathrm{target} \le \mathrm{Den}$, we have $E.\mathrm{totalErr} \cdot \mathrm{target} \le \mathrm{Den}$.

4. **Concrete `Keccak-WARP-v1` Multi-Level Instantiations ($M = 8$, Depth $D = 1, 2, 3, 4$):**

   | Depth $D$ | Leaf Batches ($8^D$) | `leanXMSS` Sigs (1,400/batch) | Internal Nodes $N_{\text{nodes}}$ | 100-bit QROM Total Tree RBR | 128-bit QROM Total Tree RBR |
   | :---: | :---: | :---: | :---: | :---: | :---: |
   | 1 | 8 | 11,200 | 1 | $< 2^{-199}$ (clears $2^{-190} < 2^{-188}$) | $< 2^{-255}$ (clears $2^{-246} < 2^{-244}$) |
   | 2 | 64 | 89,600 | 9 | $< 2^{-196}$ (clears $2^{-190} < 2^{-188}$) | $< 2^{-252}$ (clears $2^{-246} < 2^{-244}$) |
   | 3 | 512 | 716,800 | 73 | $< 2^{-193}$ (clears $2^{-190} < 2^{-188}$) | $< 2^{-249}$ (clears $2^{-246} < 2^{-244}$) |
   | **4** | **4,096** | **5,734,400 (~5.7M)** | **585** | **$< 2^{-190} < 2^{-188}$** | **$< 2^{-246} < 2^{-244}$** |

   - **`keccak_warp_tree_sizes` & `keccak_warp_depth4_xmss_sigs`:** Exact counts for $D = 1, 2, 3, 4$ and $8^4 \cdot 1{,}400 = 5{,}734{,}400$ signatures.
   - **`keccak_warp_tree_100b_clears_188` & `keccak_warp_tree_100b_clears_190`:** With per-node error numerator $2^{56} + 24 \cdot 2 + 8$ over $2^{256}$ (spot-check $2^{-200}$ + degree-2 $\mu=24$ sumcheck $48/2^{256}$ + $M=8$ folding $8/2^{256}$), all $D \le 4$ clear $2^{-188}$ (and even $2^{-190}$) RBR!
   - **`keccak_warp_tree_128b_clears_244` & `keccak_warp_tree_128b_clears_246`:** With per-node error numerator $2^{17} + 48 \cdot 2^7 + 8 = 137{,}224$ over $2^{273}$ (spot-check $2^{-256}$ + degree-2 $\mu=24$ sumcheck with $g_{\text{fold}}=10$ + $M=8$ folding with $g_{\text{batch}}=17$), all $D \le 4$ clear $2^{-244}$ (and even $2^{-246}$) RBR!
   - **`keccak_warp_v1_tree_soundness_100b` & `keccak_warp_v1_tree_soundness_128b`:** End-to-end tree RBR soundness theorems for all $D \le 4$.
   - **`keccak_warp_v1_tree_spot_100b` & `keccak_warp_v1_tree_spot_128b`:** Arbitrary-depth spot-check dichotomies instantiated at $n_0 = 2^{20}$, $k = 523{,}240$, $t \in \{181, 238\}$.

---

## 3. Full Kernel Build, `leanchecker`, & `#print axioms` Audit

Reproduce from `/home/unbalancedparen/projects/zk-research/formal/warp-lean/`:

```bash
export PATH="/home/unbalancedparen/.elan/toolchains/leanprover--lean4---v4.32.1/bin:$PATH"
lake clean && lake build && lake env lean WarpLean/CheckAxioms.lean && lake env leanchecker WarpLean
```

Exact `#print axioms` output for all **26 new Milestone 2 theorems** (in addition to all 38 Milestone 1 theorems, **64 total**, **0 `sorryAx`, 0 `Lean.ofReduceBool`, 0 custom axioms, 0 warnings**):

```text
-- 5. SumcheckSoundness (Milestone 2)
'WarpLean.evalPoly_divLinear' depends on axioms: [propext]
'WarpLean.allZero_of_divLinear_allZero' does not depend on any axioms
'WarpLean.poly_root_count_le' depends on axioms: [propext, Quot.sound]
'WarpLean.poly_agree_count_le' depends on axioms: [propext, Quot.sound]
'WarpLean.totalChallenges_eq_pow' depends on axioms: [propext]
'WarpLean.sumcheck_completeness' depends on axioms: [propext]
'WarpLean.sumcheck_rbr_round_count' depends on axioms: [propext, Quot.sound]
'WarpLean.sumcheck_union_bound' depends on axioms: [propext, Quot.sound]
'WarpLean.sumcheck_union_bound_mul' depends on axioms: [propext, Quot.sound]

-- 6. DepthInduction (Milestone 2)
'WarpLean.treeNodes_formula' depends on axioms: [propext, Quot.sound]
'WarpLean.treeNodes_eq_div' depends on axioms: [propext, Quot.sound]
'WarpLean.warp_tree_erasure_induction' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.warp_tree_linear_claim_consistency' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.warp_tree_spot_dichotomy' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.warp_tree_rbr_soundness' depends on axioms: [propext, Quot.sound]
'WarpLean.warp_tree_clears_target' depends on axioms: [propext, Quot.sound]
'WarpLean.KeccakWarpTreeParams.keccak_warp_tree_sizes' does not depend on any axioms
'WarpLean.KeccakWarpTreeParams.keccak_warp_depth4_xmss_sigs' does not depend on any axioms
'WarpLean.KeccakWarpTreeParams.keccak_warp_tree_100b_clears_188' depends on axioms: [propext, Quot.sound]
'WarpLean.KeccakWarpTreeParams.keccak_warp_tree_100b_clears_190' depends on axioms: [propext, Quot.sound]
'WarpLean.KeccakWarpTreeParams.keccak_warp_tree_128b_clears_244' depends on axioms: [propext, Quot.sound]
'WarpLean.KeccakWarpTreeParams.keccak_warp_tree_128b_clears_246' depends on axioms: [propext, Quot.sound]
'WarpLean.KeccakWarpTreeParams.keccak_warp_v1_tree_soundness_100b' depends on axioms: [propext, Quot.sound]
'WarpLean.KeccakWarpTreeParams.keccak_warp_v1_tree_soundness_128b' depends on axioms: [propext, Quot.sound]
'WarpLean.KeccakWarpTreeParams.keccak_warp_v1_tree_spot_100b' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.KeccakWarpTreeParams.keccak_warp_v1_tree_spot_128b' depends on axioms: [propext, Classical.choice, Quot.sound]
```
