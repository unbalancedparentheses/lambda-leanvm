# Track 4 Milestone 5: Concrete Finite-$s$ Capacity MCA Witness Checker & WARP-then-Wrap Composition

- **Date:** 2026-11-27
- **Project:** [formal/warp-lean/](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/lakefile.toml) (**12 modules**, **144 kernel-audited theorems total**: 38 M1 + 26 M2 + 26 M3 + 34 M4 + 20 new in M5)
- **Toolchain:** Lean `v4.32.1` (`Lake 5.0.0`, pure Lean 4 core — **zero Mathlib / zero external dependencies**, full clean build in **~12 s**)
- **Verification Status:** **100% kernel-checked** (`lake clean && lake build` + `lake env lean WarpLean/CheckAxioms.lean` + `lake env leanchecker WarpLean`), **0 `sorry`**, **0 warnings**, **0 `native_decide` (`Lean.ofReduceBool`)**, **0 custom axioms** (only Lean's standard logical axioms `{propext, Classical.choice, Quot.sound}`).
- **New Module:** [WarpLean/CapacityMCA.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/CapacityMCA.lean)

---

## 1. Zero-Big-$O$ Finite-$s$ Capacity MCA Witness Checker

[CapacityMCA.lean](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/CapacityMCA.lean) builds the **capacity-bound analogue of `CWYZ26`'s integer `(m, D, B)` witness checker** for linear-algebraic Folded Reed–Solomon (FRS) list-decoding (`Guruswami–Rudra` / `KRSW` / `Chen–Zhang 2408.15925` / `Goyal–Guruswami 2025/2054` / `CRT-FRS 2026/2133`), replacing asymptotic big-$O$ bounds with **exact cross-multiplied integer certificates** (`ValidFRSCert`):

- **Exact Finite-$s$ Decoding Radius (Zero Division Rounding):**
  $$\eta(s, r, \rho) \;=\; \frac{r}{r+1}\left(1 - \frac{s}{s - r + 1}\rho\right) \;=\; \frac{r \cdot \bigl((s - r + 1)\rho_{\mathrm{den}} - s\rho_{\mathrm{num}}\bigr)}{(r + 1)(s - r + 1)\rho_{\mathrm{den}}}$$
  with exact agreement threshold $\delta_{\mathrm{agree}} = 1 - \eta(s, r, \rho) = \frac{(s - r + 1)\rho_{\mathrm{den}} + r s \rho_{\mathrm{num}}}{(r + 1)(s - r + 1)\rho_{\mathrm{den}}}$ (proved algebraically in `frsAgreeNum_eq`).
- **Strict Johnson Beating (Zero Square Roots):**
  $\delta_{\mathrm{agree}} < \sqrt{\rho} \iff \mathrm{frsAgreeNum}^2 \cdot \rho_{\mathrm{den}} < \rho_{\mathrm{num}} \cdot \mathrm{frsRadiusDen}^2$.
- **Explicit Non-Asymptotic MCA Error (Zero Big-$O$):**
  - Model A (Table 1 of `track2-keccak-protocol-v1.md`): $\mathrm{mcaErrNumLinear}(N_f, s) = s^2 N_f = s \cdot N$.
  - Model B (ultra-conservative polynomial-method): $\mathrm{mcaErrNumPoly}(N_f, s, r) = (r + 1)^2 s^2 N_f = (r + 1)^2 s \cdot N$.
  - `ValidFRSCert.implies_linear_mca_and_spot` proves every valid certificate clears both MCA models AND scales its query soundness to any block length $n$ and disagreement threshold $k$ via `spot_check_scale_mono`.

---

## 2. Exact Optimal $r^*$, Finite-$s$ Radii, & Verified QROM Query Certificates

Every entry below is **globally proved optimal over all $r \in \{1, \dots, s\}$** (`optimal_r_s51_r14`, `optimal_r_s51_r15`, `optimal_r_s64`) and **tight to the single query** (`factor641_r15_query_tight`, `s51_r14_query_tight`, `s64_query_bounds`):

| Config ($N_f = 823{,}685$) | Optimal $r^*$ | Exact $\eta(s, r^*, \rho)$ | Exact $\delta_{\text{agree}} = 1 - \eta$ | vs. Johnson $\sqrt{\rho}$ | 100b QROM ($2^{180}$, $g_q=20$) | 128b QROM ($2^{236}$, $g_q=20$) | `E256` MCA Grind (100b / 128b) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`s = 51, ρ = 1/4`** | **`9`** | `1089 / 1720` (`0.63314`) | `631 / 1720` (`0.36686`) | `0.50000` | **`t = 125`** (saves 55, `-30.6%`) | **`t = 164`** (saves 72, `-30.5%`) | **`0b`** / `38b` (or `0b` on `E384`) |
| **`s = 51, ρ = 1/5` (Factor-641)** | **`11`** | `847 / 1230` (`0.68862`) | `383 / 1230` (`0.31138`) | `0.44721` | **`t = 107`** (saves 49, `-31.4%`) | **`t = 141`** (saves 63, `-30.9%`) | **`0b`** / `39b` (`31b` linear; `0b` on `E384`) |
| `s = 64, ρ = 1/4` (comparison) | `11` | `209 / 324` (`0.64506`) | `115 / 324` (`0.35494`) | `0.50000` | `t = 121` (saves 59) | `t = 158` (saves 78) | `0b` / `0b` on `E384` |
| `s = 64, ρ = 1/5` (comparison) | `12` | `2412 / 3445` (`0.70015`) | `1033 / 3445` (`0.29986`) | `0.44721` | `t = 104` (saves 52) | `t = 136` (saves 68) | `0b` / `0b` on `E384` |

**Exact Cross-Track Agreement:** Notice `t = 125` (`s = 51, ρ = 1/4, 100b`), `t = 107` (`s = 51, ρ = 1/5, 100b`), and `t = 141` (`s = 51, ρ = 1/5, 128b`) match Table 1 of [track2-keccak-protocol-v1.md](file:///home/unbalancedparen/projects/zk-research/design/track2-keccak-protocol-v1.md) **to the exact single query**!

**Tight `E256` 128-bit QROM MCA Grind Proof (`e256_128b_mca_grind_tight`):**
- Under Table-1 linear MCA (`s^2 * N_f = 2,142,404,685`): exact minimum grinding over `E256` is **`31` bits** (`30` fails!).
- Under ultra-conservative polynomial-method MCA (`(r+1)^2 * s^2 * N_f = 308,506,274,640`): exact minimum grinding over `E256` is **`39` bits** (`38` fails!), while **100-bit QROM needs `0` bits** with **17 bits of headroom**, and **`E384` needs `0` bits** even at 128-bit QROM!

---

## 3. Strict Union-Bound Composition for Merkle-Only "WARP-then-Wrap"

- **`warp_then_wrap_qrom_composition`:** If an inner WARP proof satisfies $\varepsilon_{\mathrm{in}} \le 2^{-(\lambda + 1)}$ and a terminal wrap proof (same `E256` + Keccak-384) satisfies $\varepsilon_{\mathrm{wrap}} \le 2^{-(\lambda + 1)}$, then their exact rational union bound satisfies $\varepsilon_{\mathrm{in}} + \varepsilon_{\mathrm{wrap}} \le 2^{-\lambda}$. Adding **just +1 bit** to each layer preserves full $\lambda$-bit PQ QROM security with zero degradation!
- **`warp_then_wrap_shared_ro_qrom`:** Shared-Keccak-384 `CDHZ25` composition theorem paying the BHT collision term $T^3 / 2^h$ **ONCE**:
  $$4 T^2 \varepsilon_{\mathrm{in}} \le 1 \;\land\; 4 T^2 \varepsilon_{\mathrm{wrap}} \le 1 \;\land\; 2 T^3 \le 2^h \;\implies\; T^2 (\varepsilon_{\mathrm{in}} + \varepsilon_{\mathrm{wrap}}) + \frac{T^3}{2^h} \le 1.$$
- **`factor641_r15_wrap_plus1bit_queries`:** Adding **just +1 L0 query** to Factor-641 Binary FRS (`107 → 108` at 100b QROM; `141 → 142` at 128b QROM) clears the extra +1 bit required for zero-degradation WARP-then-Wrap composition (`warp_then_wrap_100b_qrom`, `warp_then_wrap_128b_qrom`)!

---

## 4. Full Kernel Build, `leanchecker`, & `#print axioms` Audit

Reproduce from `/home/unbalancedparen/projects/zk-research/formal/warp-lean/`:

```bash
export PATH="/home/unbalancedparen/.elan/toolchains/leanprover--lean4---v4.32.1/bin:$PATH"
lake clean && lake build && lake env lean WarpLean/CheckAxioms.lean && lake env leanchecker WarpLean
```

Exact `#print axioms` output for all **20 new Milestone 5 theorems** (**144 audited theorems total** across all 12 modules — **0 `sorryAx`, 0 `Lean.ofReduceBool`, 0 custom axioms, 0 warnings**):

```text
-- 12. CapacityMCA (Milestone 5)
'WarpLean.CapacityMCA.frsAgreeNum_eq' depends on axioms: [propext, Quot.sound]
'WarpLean.CapacityMCA.mcaErrNumLinear_le_poly' depends on axioms: [propext, Quot.sound]
'WarpLean.CapacityMCA.ValidFRSCert.implies_linear_mca_and_spot' depends on axioms: [propext, Quot.sound]
'WarpLean.CapacityMCA.optimal_r_s51_r14' does not depend on any axioms
'WarpLean.CapacityMCA.optimal_r_s51_r15' does not depend on any axioms
'WarpLean.CapacityMCA.optimal_r_s64' does not depend on any axioms
'WarpLean.CapacityMCA.factor641_r15_query_tight' depends on axioms: [propext, Quot.sound]
'WarpLean.CapacityMCA.s51_r14_query_tight' depends on axioms: [propext, Quot.sound]
'WarpLean.CapacityMCA.s64_query_bounds' depends on axioms: [propext]
'WarpLean.CapacityMCA.valid_cert_factor641_r15_100b' depends on axioms: [propext, Quot.sound]
'WarpLean.CapacityMCA.valid_cert_factor641_r15_128b_E384' depends on axioms: [propext, Quot.sound]
'WarpLean.CapacityMCA.valid_cert_factor641_r15_128b_E256' depends on axioms: [propext, Quot.sound]
'WarpLean.CapacityMCA.e256_128b_mca_grind_tight' does not depend on any axioms
'WarpLean.CapacityMCA.valid_cert_s51_r14_100b' depends on axioms: [propext, Quot.sound]
'WarpLean.CapacityMCA.valid_cert_s51_r14_128b_E384' depends on axioms: [propext, Quot.sound]
'WarpLean.CapacityMCA.warp_then_wrap_qrom_composition' depends on axioms: [propext, Quot.sound]
'WarpLean.CapacityMCA.warp_then_wrap_shared_ro_qrom' depends on axioms: [propext, Quot.sound]
'WarpLean.CapacityMCA.factor641_r15_wrap_plus1bit_queries' depends on axioms: [propext]
'WarpLean.CapacityMCA.warp_then_wrap_100b_qrom' depends on axioms: [propext, Quot.sound]
'WarpLean.CapacityMCA.warp_then_wrap_128b_qrom' depends on axioms: [propext, Quot.sound]
```
