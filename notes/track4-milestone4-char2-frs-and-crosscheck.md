# Track 4 Milestone 4: Char-2 Multiplicity Isometry, Factor-641 Binary FRS & Rust Cross-Check

- **Date:** 2026-11-27
- **Project:** [formal/warp-lean/](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/lakefile.toml) (**11 modules**, **124 kernel-audited theorems total**: 38 M1 + 26 M2 + 26 M3 + 34 new in M4)
- **Toolchain:** Lean `v4.32.1` (`Lake 5.0.0`, pure Lean 4 core — **zero Mathlib / zero external dependencies**, full clean build in **~8 s**)
- **Verification Status:** **100% kernel-checked** (`lake clean && lake build` + `lake env lean WarpLean/CheckAxioms.lean` + `lake env leanchecker WarpLean`), **0 `sorry`**, **0 warnings**, **0 `native_decide` (`Lean.ofReduceBool`)**, **0 custom axioms** (only Lean's standard logical axioms `{propext, Classical.choice, Quot.sound}`).
- **Prior Milestones:** [track4-warp-lean-formalization.md](file:///home/unbalancedparen/projects/zk-research/notes/track4-warp-lean-formalization.md), [track4-milestone2-depth-sumcheck.md](file:///home/unbalancedparen/projects/zk-research/notes/track4-milestone2-depth-sumcheck.md), [track4-milestone3-bcs-verified-verifier.md](file:///home/unbalancedparen/projects/zk-research/notes/track4-milestone3-bcs-verified-verifier.md)

---

## 1. New Modules & Proof Architecture (Milestone 4)

Milestone 4 closes the remaining theoretical and implementation-alignment formalization gaps across all tracks:

| Module | Role | Headline Theorems |
| :--- | :--- | :--- |
| [Char2Multiplicity.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/Char2Multiplicity.lean) | **Characteristic-2 Multiplicity Code Isometry Negative Theorem** (proving why `Keccak-WARP-v1.5` must use Multiplicative Folded-RS rather than char-2 multiplicity codes) | `binom_mul_binom`, `ring_binomial_theorem`, `char2_freshman_dream`, `char2_frobenius_injective`, **`hasseMatrix_mul`**, **`hasseMatrix_mul_self`**, `hasseMatrix_apply_eq_zero_iff`, **`blockDiag_hamming_isometry`**, **`char2_multiplicity_ball_bijection`**, **`char2_multiplicity_frobenius_collapse`**, **`char2_multiplicity_rs_isometric_to_interleaved`** |
| [Factor641FRS.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/Factor641FRS.lean) | **Factor-641 `GF(2^64)` Binary FRS Arithmetic, Constructive Good–Thomas CRT Bijection & Capacity vs. Johnson Query Advantage** | **`factor641_divides_mersenne64`**, `factor641_fold_split`, `factor641_pairwise_coprime`, `crt2_left_inv`, `crt2_right_inv`, **`crt5_left_inv`**, **`crt5_right_inv`**, `capacity_ideal_halves_queries`, **`capacity_vs_johnson_100b_r14`**, **`capacity_vs_johnson_128b_r14`**, `factor641_r15_capacity_queries` |
| [CrossCheck.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/CrossCheck.lean) | **Multi-Field Cross-Check of `VerifiedVerifier` Against Rust `keccak-warp-v1` Semantics (`GF16`, `ZMod17`, & Bit-Exact `GF(2^64)` / `E128`)** | `crosscheck_gf16_valid_accepts`, `crosscheck_gf16_tampered_rejects`, **`crosscheck_gf16_soundness_inst`**, `crosscheck_zmod17_valid_and_tampered`, **`leanvm_k_vectors_bit_exact`**, **`leanvm_e128_vectors_bit_exact`**, `crosscheck_gf64_vandermonde_pows`, **`crosscheck_gf64_m8_warp_step`** |

---

## 2. Detailed Theorem Inventory (Milestone 4 — 34 New Audited Theorems)

### 2.1 [WarpLean/Char2Multiplicity.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/Char2Multiplicity.lean) (14 Audited Theorems)

1. **Combinatorial & Ring Foundations (Arbitrary `CommRing F` / `CharTwo F`):**
   - `binom_mul_fact` & `binom_mul_binom`: $\binom{j}{i}\binom{k}{j} = \binom{k}{i}\binom{k-i}{j-i}$ for $i \le j \le k$.
   - `ring_binomial_theorem`: $(a + b)^n = \sum_{m=0}^n \binom{n}{m} a^m b^{n - m}$ over any `CommRing F`.
   - `char2_freshman_dream`: $(a + b)^{2^k} = a^{2^k} + b^{2^k}$ over any `CharTwo F`.
   - `char2_frobenius_injective`: $a^{2^k} = b^{2^k} \implies a = b$ over any `[Field F] [CharTwo F]` (ensuring the Frobenius-mapped domain $\{\alpha_1^{2^k}, \dots, \alpha_n^{2^k}\}$ preserves full size $n$).
2. **Hasse-Derivative Shift Matrix $M_s(\alpha)$:**
   - Defined by $(M_s(\alpha))_{i,j} = \binom{j}{i} \alpha^{j-i}$ for $i \le j$ and $0$ otherwise.
   - **`hasseMatrix_mul`:** Over ANY `CommRing F`, $M_s(\alpha) \cdot M_s(\beta) = M_s(\alpha + \beta)$.
   - **`hasseMatrix_mul_self` & `hasseMatrix_involution`:** Over ANY `CharTwo F`, $M_s(\alpha)^2 = M_s(\alpha + \alpha) = M_s(0) = I_s$, so $M_s(\alpha)(M_s(\alpha) v) = v$.
   - **`hasseMatrix_apply_eq_zero_iff`:** $M_s(\alpha) v = 0 \iff v = 0$.
3. **Block Hamming Isometry & Multiplicity-to-Interleaved Collapse:**
   - **`blockDiag_involution` & `blockDiag_hamming_isometry`:** For $\Phi = \operatorname{diag}(M_s(\alpha_1), \dots, M_s(\alpha_n))$ on $(F^s)^n$, $\Phi(\Phi(U)) = U$ and $\Delta_{\mathrm{block}}(\Phi(U), \Phi(V)) = \Delta_{\mathrm{block}}(U, V)$.
   - **`char2_multiplicity_ball_bijection`:** Exact distance-preserving involution between radius-$\mathrm{rad}$ decoding balls of the multiplicity code and the $s$-interleaved RS code around any received word $R \in (F^s)^n$ (identical minimum distance and identical list-decoding radius — cannot surpass the Johnson bound!).
   - **`char2_multiplicity_frobenius_collapse` & `char2_multiplicity_rs_isometric_to_interleaved`:** At $s = 2^k$, explicitly proves that the Hasse-derivative vector of $f(X) = \sum_{r=0}^{2^k - 1} X^r g_r(X^{2^k})$ at $\alpha$ equals $M_{2^k}(\alpha) \cdot (g_r(\alpha^{2^k}))_{r < 2^k}$, and therefore the block Hamming distance between any two $2^k$-multiplicity RS codewords identically equals the block Hamming distance between their $2^k$-interleaved RS counterparts.

### 2.2 [WarpLean/Factor641FRS.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/Factor641FRS.lean) (12 Audited Theorems)

1. **Exact Factorization & Mersenne-64 Divisibility:**
   - **`factor641_divides_mersenne64`:** Proves $3 \cdot 5 \cdot 17 \cdot 257 \cdot 641 = 42{,}007{,}935$, $(2^{64} - 1) \bmod 42{,}007{,}935 = 0$, and exact quotient $(2^{64} - 1) / 42{,}007{,}935 = 65{,}537 \cdot 6{,}700{,}417 = \mathbf{439{,}125{,}228{,}929}$. *(Note: Lean's kernel caught that the exact quotient is `439,125,228,929` rather than `439,125,313,009`!)*
   - **`factor641_fold_split`:** $s = 51 = 3 \cdot 17$, $n_0 = 823{,}685 = 5 \cdot 257 \cdot 641$, $51 \cdot 823{,}685 = 42{,}007{,}935$.
   - **`factor641_pairwise_coprime`:** All $\binom{5}{2} = 10$ pairwise `Nat.gcd` equalities $= 1$.
2. **Constructive Good–Thomas PFA CRT Bijection:**
   - **`eq_of_mod_eq_bezout`, `crt2_left_inv`, `crt2_right_inv`:** General 2-factor CRT isomorphism via Bezout witness.
   - **`crt5_left_inv` & `crt5_right_inv`:** Constructive two-sided inverse bijection
     $$\mathrm{Fin}\, 42{,}007{,}935 \;\simeq\; \mathrm{Fin}\, 3 \times \mathrm{Fin}\, 5 \times \mathrm{Fin}\, 17 \times \mathrm{Fin}\, 257 \times \mathrm{Fin}\, 641$$
     justifying `Keccak-WARP-v1.5`'s zero-twiddle 5D Good–Thomas PFA encoder!
3. **Capacity vs. Johnson Query-Count Reduction Theorems:**
   - **`capacity_ideal_halves_queries`:** At $\rho = 1/4$, ideal capacity ($1 - \eta_{\text{cap}} = 1/4$) achieves $2t$ bits in $t$ queries while Johnson ($1 - \eta_J = 1/2$) fails for every $t' < 2t$.
   - **`capacity_vs_johnson_100b_r14`:** At $\rho = 1/4$, slack $\varepsilon = 1/20$ ($1 - \eta_{\text{cap}} = 3/10$), 100-bit QROM ($2^{180}$ after 20b grind): capacity clears at **`t = 104`** (tight: `t = 103` fails!), while Johnson fails for all $t \le 179$ — saving $\ge 76$ L0 queries (`-42.2%`, exact match to Table 1 of `track2-keccak-protocol-v1.md`!).
   - **`capacity_vs_johnson_128b_r14`:** At 128-bit QROM ($2^{236}$): capacity clears at **`t = 136`** (tight: `t = 135` fails!), while Johnson fails for all $t \le 235$ — saving $\ge 100$ L0 queries (`-42.4%`)!
   - **`factor641_r15_capacity_queries`:** At Factor-641 rate $\rho = 1/5$, slack $\varepsilon = 1/20$ ($1 - \eta_{\text{cap}} = 1/4$): clears at exact **`t = 90`** (100b QROM, 278.7 KiB proof) and **`t = 118`** (128b QROM, 406.7 KiB proof)!

### 2.3 [WarpLean/CrossCheck.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/CrossCheck.lean) (8 Audited Theorems)

1. **`GF16 = GF(2)[x]/(x^4 + x + 1)` (`CommRing`, `Field`, `CharTwo`):**
   - `crosscheck_gf16_valid_accepts`: $M = 4$ Vandermonde folding + 3-round degree-2 sumcheck + 4 spot-checks + PoW transcript passes `verifyWarpStep = true`.
   - `crosscheck_gf16_tampered_rejects`: 5 independent tamper mutations (child leaf, acc leaf, sumcheck poly, linear claim `v_acc`, PoW nonce) all return `false`.
   - **`crosscheck_gf16_soundness_inst`:** Direct instantiation of `verifyWarpStep_sound` on `gf16ValidTranscript`.
2. **`ZMod17 = 𝔽_17` (Odd-Characteristic Prime Field, `CommRing`, `Field`):**
   - `crosscheck_zmod17_valid_and_tampered`: $M = 3$ transcript verifies field-agnosticism of `verifyWarpStep` (valid accepts, tampered spot-check & tampered sumcheck reject).
3. **Bit-Exact `leanVM` / `keccak-warp-v1` `K = GF(2^64)` & `E128` Cross-Check:**
   - **`leanvm_k_vectors_bit_exact`:** Kernel-verifies all 3 official `leanVM` `K_VECTORS` (`x^64 + x^4 + x^3 + x + 1`, mask `0x1B`) from [field.rs](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/field.rs#L527-L531) bit-for-bit!
   - **`leanvm_e128_vectors_bit_exact`:** Kernel-verifies all 4 official `leanVM` `E128_VECTORS` (multiplication & squaring over `K[y]/(y^2 + x*y + 1)`) bit-for-bit!
   - **`crosscheck_gf64_vandermonde_pows` & `crosscheck_gf64_m8_warp_step`:** Runs a concrete **$M = 8$ `GF(2^64)` WARP step** using `Keccak-WARP-v1.5`'s exact Factor-641 generator $\beta = \texttt{0x08c8ee863f5bdf91}$ (`acc = 0x529a6b282024ddd4`), proving valid acceptance and 3 tamper rejections (flipped leaf bit, bad sumcheck claim, bad PoW nonce) in the Lean 4 kernel!

---

## 3. Full Kernel Build, `leanchecker`, & `#print axioms` Audit

Reproduce from `/home/unbalancedparen/projects/zk-research/formal/warp-lean/`:

```bash
export PATH="/home/unbalancedparen/.elan/toolchains/leanprover--lean4---v4.32.1/bin:$PATH"
lake clean && lake build && lake env lean WarpLean/CheckAxioms.lean && lake env leanchecker WarpLean
```

Exact `#print axioms` output for all **34 new Milestone 4 theorems** (124 audited theorems total across all 11 modules — **0 `sorryAx`, 0 `Lean.ofReduceBool`, 0 custom axioms, 0 warnings**):

```text
-- 9. Char2Multiplicity (Milestone 4)
'WarpLean.binom_mul_fact' depends on axioms: [propext, Quot.sound]
'WarpLean.binom_mul_binom' depends on axioms: [propext, Quot.sound]
'WarpLean.ring_binomial_theorem' depends on axioms: [propext, Quot.sound]
'WarpLean.char2_freshman_dream' depends on axioms: [propext]
'WarpLean.char2_frobenius_injective' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.hasseMatrix_mul' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.hasseMatrix_mul_self' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.hasseMatrix_involution' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.hasseMatrix_apply_eq_zero_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.blockDiag_involution' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.blockDiag_hamming_isometry' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.char2_multiplicity_ball_bijection' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.char2_multiplicity_frobenius_collapse' depends on axioms: [Quot.sound]
'WarpLean.char2_multiplicity_rs_isometric_to_interleaved' depends on axioms: [propext, Classical.choice, Quot.sound]

-- 10. Factor641FRS (Milestone 4)
'WarpLean.Factor641FRS.factor641_divides_mersenne64' does not depend on any axioms
'WarpLean.Factor641FRS.factor641_fold_split' does not depend on any axioms
'WarpLean.Factor641FRS.factor641_pairwise_coprime' does not depend on any axioms
'WarpLean.Factor641FRS.eq_of_mod_eq_bezout' depends on axioms: [propext, Quot.sound]
'WarpLean.Factor641FRS.crt2_right_inv' depends on axioms: [propext]
'WarpLean.Factor641FRS.crt2_left_inv' depends on axioms: [propext, Quot.sound]
'WarpLean.Factor641FRS.crt5_left_inv' depends on axioms: [propext, Quot.sound]
'WarpLean.Factor641FRS.crt5_right_inv' depends on axioms: [propext]
'WarpLean.Factor641FRS.capacity_ideal_halves_queries' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.Factor641FRS.capacity_vs_johnson_100b_r14' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.Factor641FRS.capacity_vs_johnson_128b_r14' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.Factor641FRS.factor641_r15_capacity_queries' depends on axioms: [propext, Classical.choice, Quot.sound]

-- 11. CrossCheck (Milestone 4)
'WarpLean.CrossCheck.crosscheck_gf16_valid_accepts' depends on axioms: [propext]
'WarpLean.CrossCheck.crosscheck_gf16_tampered_rejects' depends on axioms: [propext]
'WarpLean.CrossCheck.crosscheck_gf16_soundness_inst' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.CrossCheck.crosscheck_zmod17_valid_and_tampered' depends on axioms: [propext, Quot.sound]
'WarpLean.CrossCheck.leanvm_k_vectors_bit_exact' depends on axioms: [propext, Quot.sound]
'WarpLean.CrossCheck.leanvm_e128_vectors_bit_exact' depends on axioms: [propext, Quot.sound]
'WarpLean.CrossCheck.crosscheck_gf64_vandermonde_pows' depends on axioms: [propext, Quot.sound]
'WarpLean.CrossCheck.crosscheck_gf64_m8_warp_step' depends on axioms: [propext, Quot.sound]
```
