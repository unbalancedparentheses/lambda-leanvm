# Track 4 Milestone 7 — `BEEP` (`ePrint 2026/2930`) Over `E256`, Dual-Rate Rate-`1/2` WARP QROM Certificates, and Native Compiled Raw-Byte Verifier

**Date:** 2026-11-27  
**Workspace:** `/home/unbalancedparen/projects/lambda-leanvm/formal/warp-lean/`  
**Toolchain:** Lean `v4.32.1`, Lake `5.0.0`, pure Lean 4 core (zero Mathlib, zero `sorry`, zero `native_decide`, zero custom axioms, zero warnings)  
**Audit Total:** **180 kernel-checked theorems** (`152` prior M1–M6 + `28` new M7), all verified by `lake env leanchecker WarpLean` (exit `0`) + **`27/27`** live native checks via `lake exe warp_verify_raw --self-test` + **`10/10`** live Rust cross-checks via `lake exe warp_crosscheck`.

---

## 1. Deliverables Added in Milestone 7

| Artifact | Purpose | Status |
| :--- | :--- | :--- |
| [BeepDualRate.lean](file:///home/unbalancedparen/projects/lambda-leanvm/formal/warp-lean/WarpLean/BeepDualRate.lean) | Formal `BEEP` (`ePrint 2026/2930`) multi-sample DEEP pretender elimination (`ZERO MCA`), concrete `E256 = GF(2^256)` `m = 2` 128-bit QROM zero-grinding theorem, and Dual-Rate Rate-`1/2` bulk WARP + PQ Merkle-Wrap QROM certificates (`15` audited theorems) | Built, `leanchecker` exit `0` |
| [RawByteVerifier.lean](file:///home/unbalancedparen/projects/lambda-leanvm/formal/warp-lean/WarpLean/RawByteVerifier.lean) | Pure Lean 4 canonical little-endian binary wire codec (`u8`, `Bool`, `u32`, `u64`, `RawE256` 32B limbs, length-prefixed `encList`/`decList`, strict trailing-byte rejection) + round-trip proofs + `verifyRawWireBytes_sound` bridge to `WarpLean.verifyWarpStep` (`13` audited theorems) | Built, `leanchecker` exit `0` |
| [RawVerifyMain.lean](file:///home/unbalancedparen/projects/lambda-leanvm/formal/warp-lean/WarpLean/RawVerifyMain.lean) | Native compiled CLI executable `lake exe warp_verify_raw` (`--self-test` and `<file.bin>` raw binary verification) | Built (`0` warnings), `27/27` PASS |
| [WarpLean.lean](file:///home/unbalancedparen/projects/lambda-leanvm/formal/warp-lean/WarpLean.lean), [CheckAxioms.lean](file:///home/unbalancedparen/projects/lambda-leanvm/formal/warp-lean/WarpLean/CheckAxioms.lean), [lakefile.toml](file:///home/unbalancedparen/projects/lambda-leanvm/formal/warp-lean/lakefile.toml) | Wired new modules, registered `[[lean_exe]] warp_verify_raw`, and expanded `#print axioms` audit to **180** theorems | Verified |

---

## 2. Part A — `BEEP` (`ePrint 2026/2930`) Over `E256` & Dual-Rate Rate-`1/2` WARP QROM (`WarpLean/BeepDualRate.lean`)

### 2.1 Multi-Sample DEEP Pretender Elimination (ZERO MCA Assumption)
In `WarpLean.BeepDualRate`:
- `countTuples q m P` counts satisfying `m`-tuples over `Fin q` by structural recursion on `m` (with `totalTuples q m = q^m`).
- `countTuples_or_le` & `countTuples_any_le`: exact union bounds over tuples and candidate lists.
- **`beep_pretender_bound`:** For any two distinct codewords `p ≠ c` agreeing on at most `d` points of `dom : Fin q → F`, the number of `m`-tuples `(z_1, …, z_m) ∈ (Fin q)^m` where `p(z_i) = c(z_i)` for all `i` is bounded by `d^m`.
- **`beep_poly_pretender_bound`:** Specialization via our M2 polynomial root-counting theorem (`evalPoly_root_bound`) for any distinct polynomials `p, q : Poly F` of degree `≤ d` over an abstract `Field F` on an injective domain.
- **`beep_list_decoding_union` & `beep_rs_list_decoding_union`:** For ANY `(δ, L)`-list-decodable code (e.g., Johnson bound at arbitrary rate, **ZERO MCA assumption!**) containing true codeword `c` inside a deduplicated candidate list of size `≤ L`, the total number of `m`-tuples where ANY pretender `p ≠ c` survives all `m` OOD checks is at most **`(L - 1) · d^m`** out of **`q^m`**.

### 2.2 Concrete `E256 = GF(2^256)` `BEEP m = 2` Theorem (128-Bit QROM, Zero Grinding)
- **`beep_e256_m2_128b_qrom_zero_grind`:** Proves via algebraic exponent bounds (without expanding `2^512`) that for `q = 2^256`, list bound `L = 2^20`, degree bound `d = 2^24`, and `m = 2` independent OOD samples:
  $$(2^{20} \cdot (2^{24})^2) \cdot 2^{256} \le (2^{256})^2 \quad\text{and}\quad (2^{20} \cdot (2^{24})^2) \cdot 2^{256} \cdot 2^{188} \le (2^{256})^2$$
  i.e., exponent `20 + 48 + 256 = 324 ≤ 512`, leaving **188 bits of headroom** beyond 256-bit RBR soundness (`0` fold/batch grinding bits and **ZERO MCA** at full **128-bit QROM**!).
- **`beep_e256_m2_pretender_error_256b`:** Directly instantiates `beep_list_decoding_union` + `beep_e256_m2_128b_qrom_zero_grind` to prove `badTuples * 2^256 ≤ totalTuples (2^256) 2`.

### 2.3 Dual-Rate Rate-`1/2` Bulk WARP + PQ Merkle-Wrap QROM Certificates
- **`rate_half_johnson_bound`:** Machine-checked exact integer proof of the Rate-`1/2` Johnson radius:
  $$7072^2 = 50{,}013{,}184 > 50{,}000{,}000 \iff 7072^2 \cdot 2 > 10000^2 \quad (\text{tight: } 7071^2 \cdot 2 = 99{,}998{,}082 < 10000^2)$$
  yielding exact rational agreement upper bound $7072/10000 = 442/625 > \sqrt{1/2}$ and distance lower bound $\delta_{1/2} = 1 - \sqrt{1/2} > 2928/10000 = 183/625$.
- **`dual_rate_half_100b_qrom`** & **`dual_rate_half_128b_qrom`:** Exact tight L0 query certificates at `g_q = 20` (both sufficiency AND `t - 1` infeasibility proved in Lean via split-exponent arithmetic with zero `exponentiation.threshold` warnings):

| Target Security | Exponent (`2λ + margin - g_q`) | Agreement Ratio | Tight Query Count `t` | `t - 1` Infeasible? |
| :--- | :--- | :--- | :---: | :---: |
| **100-bit QROM** (bulk Rate-`1/2` WARP) | `200 - 20 = 180` | `442 / 625` | **`361`** | Yes (`360` fails) |
| **100-bit QROM + `+1`-bit Wrap margin** | `201 - 20 = 181` | `442 / 625` | **`363`** | Yes (`362` fails) |
| **128-bit QROM** (bulk Rate-`1/2` WARP) | `256 - 20 = 236` | `442 / 625` | **`473`** | Yes (`472` fails) |
| **128-bit QROM + `+1`-bit Wrap margin** | `257 - 20 = 237` | `442 / 625` | **`475`** | Yes (`474` fails) |

- **`dual_rate_half_spot_scale_100b`** & **`dual_rate_half_spot_scale_128b`:** Lift the reduced `442 / 625` bounds to arbitrary block length `n` satisfying `(n - k) * 10000 ≤ 7072 * n`.
- **`dual_rate_warp_then_wrap_100b_shared_ro`** & **`dual_rate_warp_then_wrap_128b_shared_ro`:** Compose Rate-`1/2` bulk WARP with terminal PQ Merkle-Wrap sharing the same Keccak-384 RO (`h = 384`), paying the BHT collision term `T^3 / 2^384` **ONCE**.

---

## 3. Part B — Verified Pure-Lean Raw-Byte Binary Verifier (`RawByteVerifier.lean` & `warp_verify_raw`)

Closing the spec-to-code gap beyond JSON parsing:
1. **Canonical Little-Endian Binary Wire Format (`magic = "WRP1" = 0x31505257`, `version = 1`):**
   - Exact encoders/decoders for `u8`, canonical `Bool` (`0x00`/`0x01` only — rejects `≥ 0x02`), `u32` LE, `u64` LE, `RawE256` (4 × `u64` LE = 32 bytes), and `u32`-length-prefixed lists (`encList`/`decList`) with strict `requireNoTrailing`.
   - Kernel-checked round-trip theorems: `decU8_encU8`, `decBool_encBool`, `decU32LE_encU32LE`, `decU64LE_encU64LE`, `decRawE256_encRawE256`, `decList_encList`, `header_encode_decode_roundtrip`, `step_encode_decode_roundtrip`, and **`trailing_byte_rejected`** (any non-empty suffix `extra ≠ []` is rejected).
2. **Direct Soundness Bridge (`verifyRawWireBytes_sound`):**
   - Proves that whenever `verifyRawWireBytes ba = true`, `ba` decodes strictly (zero trailing bytes, valid magic/version, exact list dimensions, in-bounds queries) to a canonical `RawWarpStep` whose typed transcript `(p, tr)` passes `WarpLean.verifyWarpStep p tr = true`, thereby inheriting all soundness guarantees of `verifyWarpStep_sound` (`warp_soundness_dichotomy`, `sumcheck_union_bound`, linear claim consistency, PoW bound).
   - Kernel-checked wire smoke theorems: `raw_wire_valid_passes`, `raw_wire_trailing_byte_fails`, `raw_wire_corrupt_magic_fails`.
3. **Native Executable `lake exe warp_verify_raw`:**
   - `--self-test` verifies **27/27** live binary checks (exact 155-byte step round-trip, valid wire accept, trailing-byte reject, truncation reject, 1-bit wire flips on all 11 header fields, semantic payload corruptions across spot-check/sumcheck/claim/PoW/OOB-query/non-canonical-bool, and 32-byte `RawE256` round-trip + 1-bit flip detection).
   - `<file.bin>` reads raw bytes via `IO.FS.readBinFile` and exits `0` on ACCEPT, `1` on REJECT.

---

## 4. Verification Evidence

### 4.1 Verbatim `#print axioms` Output for All 28 New M7 Theorems (180 Total Audited)
```text
'WarpLean.BeepDualRate.countTuples_or_le' depends on axioms: [propext, Quot.sound]
'WarpLean.BeepDualRate.countTuples_any_le' depends on axioms: [propext, Quot.sound]
'WarpLean.BeepDualRate.beep_pretender_bound' depends on axioms: [propext, Quot.sound]
'WarpLean.BeepDualRate.beep_poly_pretender_bound' depends on axioms: [propext, Quot.sound]
'WarpLean.BeepDualRate.beep_list_decoding_union' depends on axioms: [propext, Quot.sound]
'WarpLean.BeepDualRate.beep_rs_list_decoding_union' depends on axioms: [propext, Quot.sound]
'WarpLean.BeepDualRate.beep_e256_m2_128b_qrom_zero_grind' depends on axioms: [propext]
'WarpLean.BeepDualRate.beep_e256_m2_pretender_error_256b' depends on axioms: [propext, Quot.sound]
'WarpLean.BeepDualRate.rate_half_johnson_bound' does not depend on any axioms
'WarpLean.BeepDualRate.dual_rate_half_100b_qrom' depends on axioms: [propext, Quot.sound]
'WarpLean.BeepDualRate.dual_rate_half_128b_qrom' depends on axioms: [propext, Quot.sound]
'WarpLean.BeepDualRate.dual_rate_half_spot_scale_100b' depends on axioms: [propext, Quot.sound]
'WarpLean.BeepDualRate.dual_rate_half_spot_scale_128b' depends on axioms: [propext, Quot.sound]
'WarpLean.BeepDualRate.dual_rate_warp_then_wrap_100b_shared_ro' depends on axioms: [propext, Quot.sound]
'WarpLean.BeepDualRate.dual_rate_warp_then_wrap_128b_shared_ro' depends on axioms: [propext, Quot.sound]
'WarpLean.RawByteVerifier.decU8_encU8' does not depend on any axioms
'WarpLean.RawByteVerifier.decBool_encBool' does not depend on any axioms
'WarpLean.RawByteVerifier.decU32LE_encU32LE' depends on axioms: [propext, Quot.sound]
'WarpLean.RawByteVerifier.decU64LE_encU64LE' depends on axioms: [propext, Quot.sound]
'WarpLean.RawByteVerifier.decRawE256_encRawE256' depends on axioms: [propext, Quot.sound]
'WarpLean.RawByteVerifier.decList_encList' depends on axioms: [propext, Quot.sound]
'WarpLean.RawByteVerifier.header_encode_decode_roundtrip' depends on axioms: [propext, Quot.sound]
'WarpLean.RawByteVerifier.step_encode_decode_roundtrip' depends on axioms: [propext, Quot.sound]
'WarpLean.RawByteVerifier.trailing_byte_rejected' depends on axioms: [propext, Quot.sound]
'WarpLean.RawByteVerifier.verifyRawWireBytes_sound' depends on axioms: [propext, Classical.choice, Quot.sound]
'WarpLean.RawByteVerifier.raw_wire_valid_passes' depends on axioms: [propext, Quot.sound]
'WarpLean.RawByteVerifier.raw_wire_trailing_byte_fails' depends on axioms: [propext, Quot.sound]
'WarpLean.RawByteVerifier.raw_wire_corrupt_magic_fails' depends on axioms: [propext, Quot.sound]
```

### 4.2 Verbatim `lake exe warp_verify_raw --self-test` Output
```text
=== WarpLean Raw-Byte Verifier Self-Test (155 bytes) ===
  [PASS] roundtrip/step_exact
  [PASS] verify/valid_wire
  [PASS] reject/trailing_byte
  [PASS] reject/truncated_byte
  [PASS] corrupt/magic_bit0
  [PASS] corrupt/version_bit0
  [PASS] corrupt/blockLen_bit0
  [PASS] corrupt/minDist_bit2
  [PASS] corrupt/deciderErr_bit1
  [PASS] corrupt/spotThresh_bit2
  [PASS] corrupt/numChildren_bit0
  [PASS] corrupt/numQueries_bit0
  [PASS] corrupt/scRounds_bit0
  [PASS] corrupt/scDeg_bit1
  [PASS] corrupt/grindBits_bit0
  [PASS] corrupt/accWord_queried
  [PASS] corrupt/childWord_queried
  [PASS] corrupt/foldChallenge
  [PASS] corrupt/sumcheckPoly
  [PASS] corrupt/sumcheckInitClaim
  [PASS] corrupt/sumcheckTerminal
  [PASS] corrupt/accEval
  [PASS] corrupt/powHashValue
  [PASS] corrupt/query_out_of_bounds
  [PASS] corrupt/noncanonical_bool_byte
  [PASS] e256/roundtrip_32B
  [PASS] e256/1bit_flip_detected
ALL 27/27 RAW-BYTE VERIFIER CHECKS PASSED!
```

### 4.3 Gate Summary
- `lake build`: **PASS** (0 errors, 0 warnings)
- `lake build warp_verify_raw`: **PASS** (0 errors, 0 warnings)
- `lake env lean WarpLean/CheckAxioms.lean`: **180/180** theorems strictly within `{propext, Classical.choice, Quot.sound}` (0 `sorryAx`, 0 `ofReduceBool`)
- `lake env leanchecker WarpLean`: **EXIT 0**
- `lake exe warp_verify_raw --self-test`: **27/27 PASS** (exit 0)
- `lake exe warp_crosscheck`: **10/10 PASS** (exit 0)
