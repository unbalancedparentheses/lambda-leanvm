# Track 4 Milestone 6: Batched Single-GKR RLC Soundness & Executable Live Rust JSON Cross-Check Runner

- **Date:** 2026-11-27
- **Project:** [formal/warp-lean/](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/lakefile.toml) (**13 library modules + 1 executable target**, **152 kernel-audited theorems total**: 38 M1 + 26 M2 + 26 M3 + 34 M4 + 20 M5 + 8 new in M6)
- **Toolchain:** Lean `v4.32.1` (`Lake 5.0.0`, pure Lean 4 core — **zero Mathlib / zero external dependencies**)
- **Verification Status:** **100% kernel-checked** (`lake build` + `lake build warp_crosscheck` + `lake env lean WarpLean/CheckAxioms.lean` + `lake env leanchecker WarpLean` + `lake exe warp_crosscheck`), **0 `sorry`**, **0 warnings**, **0 `native_decide` (`Lean.ofReduceBool`)**, **0 custom axioms** (only Lean's standard logical axioms `{propext, Classical.choice, Quot.sound}`).
- **New Files:**
  - [WarpLean/BatchedGKR.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/BatchedGKR.lean)
  - [WarpLean/CrossCheckMain.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/CrossCheckMain.lean) (`lake exe warp_crosscheck`)

---

## 1. Batched Single-GKR Vandermonde RLC Soundness ([WarpLean/BatchedGKR.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/BatchedGKR.lean))

In Track 2 Milestone 8, collapsing $M = 8$ separate Depth-12 Keccak GKR transcripts (`455.75 KiB`) into **ONE Batched Single-GKR** (`60.62 KiB`, `-395.1 KiB`) relies on combining the $M$ batch claims $P_0, \dots, P_{M-1}$ via the Vandermonde random linear combination $\sum_{m=0}^{M-1} \gamma^m P_m$ over $E_{256} = \mathrm{GF}(2^{256})$. [BatchedGKR.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/BatchedGKR.lean) proves the complete soundness machinery with 0 `sorry`:

1. **Vandermonde Polynomial Equivalence:**
   - `vandermondeCombine γ vals := ∑_{m : Fin M} γ^m * vals m`
   - `vecToPoly_length`, `allZero_vecToPoly_iff`, `evalPoly_vecToPoly`, `vandermondeCombine_sub`: proves `vandermondeCombine γ v = evalPoly (vecToPoly v) γ` (degree $\le M - 1$) and linearity under vector subtraction.
2. **`batched_gkr_rlc_root_bound` (RLC Root-Counting Soundness):**
   - Over ANY field `F` and finite injective subset `dom : Fin q → F`, if two claim vectors `a, b : Fin M → F` differ at ANY coordinate `m : Fin M`, then $Q(\gamma) = \sum_m \gamma^m (a_m - b_m)$ is nonzero of degree $\le M - 1$, hence by Ruffini root counting (`poly_root_count_le`), `vandermondeCombine (dom i) a = vandermondeCombine (dom i) b` for **at most `M - 1`** challenges!
3. **`batched_gkr_total_rbr_bound` (Joint RLC + Adaptive Sumcheck Union Bound):**
   - Composing Stage-1 RLC (`≤ (M - 1)/q`) with Stage-2 adaptive $\mu$-round degree-$\le d$ sumcheck (`≤ μ * d / q`) yields exact joint accepting count over all `(γ, r_1, ..., r_μ) ∈ dom^(μ + 1)`:
     $$\mathrm{countChallenges}(q, \mu + 1, \mathrm{batchedGKRAccepts}) \cdot q \;\le\; (M - 1 + \mu \cdot d) \cdot \mathrm{totalChallenges}(q, \mu + 1)$$
     for ALL $\mu \ge 0$!
   - `batched_gkr_multilayer_rbr`: extends cleanly to `L` GKR layers + wiring sumcheck (`(M - 1) + L * (μ_layer * d_layer) + μ_wire * d_wire` over `q`).
4. **`keccak_warp_m8_batched_gkr_100b_128b` (Concrete `Keccak-WARP-v1` `M = 8` Instantiation over `E256`):**
   - **Pure `M = 8` RLC error:** $7 / 2^{256} < 2^{-253}$ (`7 * 2^253 ≤ 2^256`).
   - **Full Depth-12 Batched GKR + Wiring Sumcheck:** $7 + 12 \cdot (20 \cdot 3) + 24 \cdot 2 = \mathbf{775} \le 1024 = 2^{10}$ ($\le 2^{-246}$ over $E_{256}$).
   - **100-bit QROM (`200`-bit RBR):** clears with **46 bits of headroom** and **0 bits of PoW grinding** (`775 * 2^246 ≤ 2^256`).
   - **128-bit QROM (`256`-bit RBR):** full Depth-12 Batched GKR clears with exact minimum **`10` bits** of PoW grinding (`775 ≤ 2^10`, `2^9 < 775` — matching `Keccak-WARP-v1`'s exact `10`-bit fold grind!); pure RLC challenge alone needs exact minimum **`3` bits** (`7 ≤ 2^3`, `2^2 < 7`).

---

## 2. Executable Live Rust JSON → Lean 4 Verifier Runner (`lake exe warp_crosscheck`)

[WarpLean/CrossCheckMain.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/CrossCheckMain.lean) builds a standalone native Lean 4 executable (`[[lean_exe]] name = "warp_crosscheck"` in [lakefile.toml](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/lakefile.toml)) using Lean 4's built-in `Lean.Data.Json` (zero external dependencies, zero impact on the pure `Init`-only `WarpLean` library):

- **Suite A (`gf2_lean_direct` — 5 cases):** dynamically parses `params` and all transcript arrays from [warp_step_crosscheck.json](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/test_vectors/warp_step_crosscheck.json) and invokes our kernel-proved **`WarpLean.verifyWarpStep`** directly on `valid` and all 4 tamper mutations (`tampered_spot`, `tampered_sumcheck`, `tampered_claim`, `tampered_pow`).
- **Suite B (`rust_e256_warp_step` — 5 cases):** dynamically parses the live Rust $M = 4$ `E256 = E128[z]/(z^2 + x*z + y)` WARP step (reusing `WarpLean.checkParamsWellFormed` and `WarpLean.CrossCheck.gf64Mul` / `e128Mul`), verifies Vandermonde powers `β^0..β^3`, L0 lane-0 spot-checks across all 4 opened queries, 3-round degree-2 `E256` sumcheck, linear claim consistency `v_acc == ∑ β^j u_j`, and PoW nonce across `valid` and all 4 tamper mutations.

Live execution output (`lake exe warp_crosscheck ../../prototypes/keccak-warp-v1/test_vectors/warp_step_crosscheck.json`, exit code `0`):

```text
=== WarpLean Live Rust JSON Cross-Check (../../prototypes/keccak-warp-v1/test_vectors/warp_step_crosscheck.json) ===
  [PASS] gf2/valid: got=true, expected=true
  [PASS] gf2/tampered_spot: got=false, expected=false
  [PASS] gf2/tampered_sumcheck: got=false, expected=false
  [PASS] gf2/tampered_claim: got=false, expected=false
  [PASS] gf2/tampered_pow: got=false, expected=false
  [PASS] e256/valid: got=true, expected=true
  [PASS] e256/tampered_spot: got=false, expected=false
  [PASS] e256/tampered_sumcheck: got=false, expected=false
  [PASS] e256/tampered_claim: got=false, expected=false
  [PASS] e256/tampered_pow: got=false, expected=false
ALL 10/10 CROSS-CHECK CASES PASSED!
```

---

## 3. Full Kernel Build, `leanchecker`, & `#print axioms` Audit

Reproduce from `/home/unbalancedparen/projects/zk-research/formal/warp-lean/`:

```bash
export PATH="/home/unbalancedparen/.elan/toolchains/leanprover--lean4---v4.32.1/bin:$PATH"
lake build && lake build warp_crosscheck
lake env lean WarpLean/CheckAxioms.lean
lake env leanchecker WarpLean
lake exe warp_crosscheck ../../prototypes/keccak-warp-v1/test_vectors/warp_step_crosscheck.json
```

Exact `#print axioms` output for all **8 new Milestone 6 theorems** (**152 audited theorems total** across all 13 library modules — **0 `sorryAx`, 0 `Lean.ofReduceBool`, 0 custom axioms, 0 warnings**):

```text
-- 13. BatchedGKR (Milestone 6)
'WarpLean.vecToPoly_length' depends on axioms: [propext]
'WarpLean.allZero_vecToPoly_iff' depends on axioms: [propext]
'WarpLean.evalPoly_vecToPoly' depends on axioms: [propext]
'WarpLean.vandermondeCombine_sub' depends on axioms: [propext]
'WarpLean.batched_gkr_rlc_root_bound' depends on axioms: [propext, Quot.sound]
'WarpLean.batched_gkr_total_rbr_bound' depends on axioms: [propext, Quot.sound]
'WarpLean.batched_gkr_multilayer_rbr' depends on axioms: [propext, Quot.sound]
'WarpLean.KeccakWarpBatchedGKR.keccak_warp_m8_batched_gkr_100b_128b' depends on axioms: [propext]
```
