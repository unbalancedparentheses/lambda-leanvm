# Track 2 Milestone 7: PQ-Safe Merkle-Only "WARP-then-Wrap" & `M4RI-8` / Bit-Sliced Keccak GKR

**Date:** 2026-11-27  
**Crate:** [`prototypes/keccak-warp-v1/`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/)  
**Hardware:** AMD Ryzen 9 9950X (16C/32T Zen 5, AVX-512 + `VPCLMULQDQ`, 123 GiB RAM), `rustc 1.99.0` (`RUSTFLAGS="-C target-cpu=native"`)  
**Verification Status:** `25/25` unit + integration + tamper tests PASS (`0` warnings, `--offline`), `18/18` full end-to-end benchmark cases PASS standalone verification from raw `proof_bytes` with full 20-bit PoW grinding and **ZERO projections**.

---

## 1. Non-Negotiable Cryptographic & Post-Quantum / QROM Invariants

Every invariant was enforced strictly throughout both the outer prover/verifier and the terminal wrap proof:

1. **Strictly standard 24-round Ethereum Keccak-$f[1600]$ everywhere** — zero reduced-round or Ascon substitutions in inner XMSS, outer Merkle trees, or the Merkle-wrap circuit.
2. **Identical 100-bit / 128-bit QROM cryptography inside the wrap** — full `E256 = GF(2^256)` challenges + `Keccak-384` commitments & Fiat–Shamir transcripts (never `E128` or `Keccak-256`).
3. **Strict Lean 4–verified union-bound margin (`WarpLean/CapacityMCA.lean::warp_then_wrap_shared_ro_qrom`)** — **`+1` query margin** added to **every** level of BOTH the outer `WARP-8` + outer `WHIR` proof AND the terminal `merkle_wrap` WHIR proof (`extra_queries = 1`), guaranteeing $\varepsilon_{\text{inner}} + \varepsilon_{\text{wrap}} \le 2^{-100}$ (100b QROM) and $\le 2^{-128}$ (128b QROM) with zero security degradation.
4. **No small-challenge WARP shortcuts** — all WARP accumulation challenges remain full `E256`.

---

## 2. Engineering Deliverables

### 2.1 `M4RI-8` + `VPCLMULQDQ` + Fused Early-Round Depth-12 Keccak GKR ([`src/keccak_gkr.rs`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/keccak_gkr.rs))

In Milestone 6, `Keccak GKR + Wiring` accounted for `26.5–28.2 s` (`67–71%` of total prove time at `11,200` sigs). In Milestone 7 we eliminated five distinct bottlenecks while preserving **100% bit-exact** outputs (verified by `m4ri8_g_poly_and_p2_match_scalar_bit_exact`):

1. **L1-Resident `M4RI-8` + 4-Way `VPCLMULQDQ` for `5a` (`compute_g_poly_m4ri8_ex`):**
   - Groups the `1,600` bit positions into `200` 8-bit groups (`200 × 256 × 32 B` LUT, `8 KiB` per group), processes `TILE = 16` half-packs (`24 KiB` tile + `8 KiB` LUT = `32 KiB < 48 KiB` Zen-5 L1d) with `g` outer, computes 4 RMFE $\chi$-polynomials in 2 `VPCLMULQDQ`s (`rmfe_chi_polys_4`), and extracts 47 degree-bit masks in 24 branchless SSE2 `_mm_movemask_epi8` instructions (`transpose_8x47_polys`).
   - Reduces `5a` at `b = 18` (`32,768` half-packs) to **`27.7 ms/layer`** (`333 ms` across 12 layers).
2. **`M4RI-8` Quadratic Cross-Term + `g_pack_buf` Reuse for `5b` (`compute_p2_poly_m4ri8_dual`):**
   - Uses $\chi(b_0 + t(b_0 + b_1)) = \chi(b_0) + (\chi(b_0) + \chi(b_1) + p_2)t + p_2 t^2$ in $\mathrm{char}\ 2$, reusing `5a`'s `g_pack_buf` and computing ONLY `p2 = clmul(db, dc)` (`1` `VPCLMULQDQ` per 4 bits, zero `E256` muls inside the 1,600-bit loop!).
   - Reduces `5b_p2` at `b = 18` to **`13.9 ms/layer`** (`174 ms` across 12 layers).
3. **Branchless SSE2 16×64 Bit-Transpose (`transpose_16_states`) + Zero-Copy `rayon::scope` Step 4:**
   - Replaced scalar `while w != 0` transpose with `_mm_movemask_epi8` (`6.0 ms/layer`) and wrote `layer_b_states` in-place via `rayon::scope`, removing a `1.26 GiB` double-allocation and copy per batch.
4. **Eliminated Single-Threaded `536 MiB` `eval_64_bit_slices` Allocation:**
   - Evaluated `s_out` directly over `SLOT_OUT0..SLOT_OUT1` using the already-computed `eq_perm_init` (`64×` less work, saving `~1.0 s/batch` at `b = 18`!).
5. **Fused `5b_fold` + `5c` Round 1 with L1/L2 `Mask16TauLut` & Half-Size `s_buf4` (`419 MiB` vs `838 MiB`):**
   - Evaluates Round 1 directly from `u16` packs in 100 KiB L2 scratch via 2 `Mask16TauLut`s and materializes half-size `s_buf4` via 4 `Mask16TauLut`s (zero `E256` muls), cutting `5b_fold + 5c` DRAM bandwidth by `3×`.
   - Also removed outer nested-Rayon batch parallelism in [`src/e2e.rs`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/e2e.rs) (each batch saturates all 32 threads internally), eliminating `8×` L3 cache thrashing and Rayon worker stack overflow at `b = 18`.
6. **6-Lane Keccak-384 Output Mode (`GkrOutMode::Keccak384_6Lanes`):**
   - Generalized Depth-12 GKR (`prove_keccak_gkr_384` / `verify_keccak_gkr_384`) to prove 384-bit Keccak-384 outputs (`slots 25..31`) via a 3-round degree-2 mask sumcheck (`out_mask_sc`, 192 B, zero zero-padding assumptions), leaving `Xmss2Lanes` byte-for-byte unchanged.

### 2.2 Lane-Aligned `Keccak-384` & PQ-Safe Merkle-Only "WARP-then-Wrap" ([`src/keccak384.rs`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/keccak384.rs), [`src/merkle_wrap.rs`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/merkle_wrap.rs), [`src/whir_decider.rs`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/whir_decider.rs), [`src/e2e.rs`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/e2e.rs))

- **Lane-Aligned Merkle Compression (`compress_384` / `hash_leaf_384`):**
  - Internal compressions place `left` in `lanes 0..6`, `right` in `lanes 6..12`, `lane 12 = 0x8000_0000_0000_0101` (`0x01` internal domain tag + Keccak-384 `0x01..0x80` pad), `lanes 13..25 = 0`, and `parent` in `out[0..6]`. Leaf hashes append a trailing `0x00` domain tag before Keccak-384 padding, guaranteeing prefix-free cryptographic domain separation for all payload lengths while enabling **zero-byte-shift direct `K = GF(2^64)` lane wiring** inside the wrap circuit.
  - Bonus side effect: `Leaf Encode+Merkle` at `11,200` sigs also dropped from `13.3 s` (M6) to **`9.29–9.55 s`** (`1.4×` faster Merkle hashing!).
- **Airtight Linear Merkle-Forest Wiring (`src/merkle_wrap.rs`):**
  - Replays `MerkleTree::verify_pruned` bottom-up across all `8 + 1 + whir_levels` (`13`) outer Merkle trees to construct a 100% public `MerkleForestTopology` binding every opened leaf digest, every left/right path bit (from the leaf index), every parent-child internal link, every row's Keccak-384 padding & zero-capacity lanes, and every tree's expected root.
  - Combines the linear Merkle-forest constraints directly with Binius64 Frobenius Ring-Switching (`K -> E256`) for the Depth-12 standard-24-round Keccak-384 GKR into ONE `(b_wrap + 6)`-round degree-2 sumcheck, opened directly via **`K`-valued L0 Factor-641 Binary-FRS WHIR** (`l0_base_field = true`, 8 B/elem L0 leaves instead of 32 B/elem, `+1` query union-bound margin at every level!).
- **Sibling-Stripped Outer Serialization & Unified Transcript (`src/e2e.rs`):**
  - `XmssWarpWrappedProof` (`KWRP03W\0`) serializes outer `WARP-8` and outer `WHIR` with `include_siblings = false` and appends one `MerkleWrapProof` continuing the exact same Keccak-384 Fiat–Shamir transcript (binding all outer roots, queries, and opened leaf digests before wrap challenges are drawn).
- **Mandatory Full Negative Tamper Suite (`e2e_merkle_only_warp_then_wrap_completeness_and_all_tamper_tests` + `merkle_wrap_completeness_serialization_and_all_tamper_tests`):**
  - Verified at **BOTH 100-bit and 128-bit QROM** that tampering with (a) any WARP or WHIR opened leaf value, (b) any batch or WHIR committed root, (c) any WARP or WHIR path bit / query index, (d) any wrap GKR round polynomial, (e) any wrap WHIR folded polynomial or wrap WHIR Merkle sibling, (f) any Winternitz chain output, or (g) any public key root causes `verify_xmss_warp_wrapped` to return `Err(...)`.

---

## 3. Real End-to-End Wall-Clock Benchmarks (ZERO Projections!)

All numbers below were directly measured by `./target/release/e2e_xmss` on AMD Ryzen 9 9950X (32T, full 20-bit PoW grinding, standalone verification from raw `proof_bytes`, strictly standard 24-round Ethereum Keccak-$f[1600]$ + `E256` + `Keccak-384` everywhere).

### 3.1 `11,200` `leanXMSS` Signatures (`b = 18, mu = 24`, `2,083,200` active Keccak perms)

| System / Mode | QROM | Prover Total | Keccak GKR | Throughput | Verify Time | Verifier Perms | Exact Proof Size | Bytes / Sig |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| M6 Binary-RS Unwrapped | 100b | `39,685 ms` | `27,200 ms` | `282.2 sigs/s` | `52.0 ms` | `52,475` | `3,063.7 KiB` | `280.1 B` |
| **M7 Binary-RS Unwrapped** | **100b** | **`26,418 ms`** | **`15,984 ms`** | **`424.0 sigs/s`** | **`50.8 ms`** | **`52,475`** | **`3,045.6 KiB`** | **`278.4 B`** |
| M6 Factor-641 FRS Unwrapped | 100b | `61,952 ms` | `26,500 ms` | `180.8 sigs/s` | `45.9 ms` | `37,054` | `1,786.8 KiB` | `163.4 B` |
| **M7 Factor-641 FRS Unwrapped** | **100b** | **`35,470 ms`** | **`16,034 ms`** | **`315.8 sigs/s`** | **`45.4 ms`** | **`37,054`** | **`1,789.4 KiB`** | **`163.6 B`** |
| **M7 FRS + PQ Merkle-Wrap (`+1` Q)** | **100b** | **`36,581 ms`** | **`16,085 ms`** | **`306.2 sigs/s`** | **`44.7 ms`** | **`25,605`** | **`1,374.25 KiB`** | **`125.6 B`** |
| | | | | | | | | |
| M6 Binary-RS Unwrapped | 128b | `40,636 ms` | `28,200 ms` | `275.6 sigs/s` | `58.4 ms` | `64,208` | `3,821.2 KiB` | `349.4 B` |
| **M7 Binary-RS Unwrapped** | **128b** | **`26,565 ms`** | **`16,041 ms`** | **`421.6 sigs/s`** | **`55.8 ms`** | **`64,208`** | **`3,820.6 KiB`** | **`349.3 B`** |
| M6 Factor-641 FRS Unwrapped | 128b | `51,433 ms` | `26,500 ms` | `217.8 sigs/s` | `48.9 ms` | `44,265` | `2,184.9 KiB` | `199.8 B` |
| **M7 Factor-641 FRS Unwrapped** | **128b** | **`36,054 ms`** | **`16,254 ms`** | **`310.6 sigs/s`** | **`48.3 ms`** | **`44,265`** | **`2,184.8 KiB`** | **`199.8 B`** |
| **M7 FRS + PQ Merkle-Wrap (`+1` Q)** | **128b** | **`36,915 ms`** | **`16,069 ms`** | **`303.4 sigs/s`** | **`47.3 ms`** | **`29,407`** | **`1,639.99 KiB`** | **`149.9 B`** |

### 3.2 `512` and `1,400` `leanXMSS` Signatures (All Measured M7 Cases)

| Sigs | Mode | QROM | Prover Total | Keccak GKR | Wrap Time | Throughput | Verify | Verifier Perms | Exact Proof Size | Outer Siblings Replaced |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 512 | Binary-RS Unwrapped | 100b | `1,484 ms` | `1,044 ms` | — | `344.9/s` | `25.2 ms` | `37,352` | `2,623.6 KiB` | — |
| 512 | Factor-641 FRS Unwrapped | 100b | `2,410 ms` | `1,027 ms` | — | `212.5/s` | `20.0 ms` | `23,847` | `1,444.4 KiB` | — |
| **512** | **FRS + PQ Merkle-Wrap (`+1` Q)** | **100b** | **`3,024 ms`** | **`1,003 ms`** | **`620 ms`** | **`169.3/s`** | **`21.1 ms`** | **`17,848`** | **`1,269.4 KiB`** | `12,130` (`568.6 KiB`) |
| 512 | Binary-RS Unwrapped | 128b | `1,516 ms` | `1,080 ms` | — | `337.6/s` | `28.8 ms` | `46,276` | `3,261.3 KiB` | — |
| 512 | Factor-641 FRS Unwrapped | 128b | `2,433 ms` | `1,024 ms` | — | `210.4/s` | `22.4 ms` | `29,205` | `1,747.6 KiB` | — |
| **512** | **FRS + PQ Merkle-Wrap (`+1` Q)** | **128b** | **`3,435 ms`** | **`1,049 ms`** | **`984 ms`** | **`149.1/s`** | **`23.5 ms`** | **`21,717`** | **`1,545.6 KiB`** | `15,313` (`717.8 KiB`) |
| 1,400 | Binary-RS Unwrapped | 100b | `2,902 ms` | `2,023 ms` | — | `482.4/s` | `28.0 ms` | `40,434` | `2,747.6 KiB` | — |
| 1,400 | Factor-641 FRS Unwrapped | 100b | `4,411 ms` | `1,920 ms` | — | `317.4/s` | `23.4 ms` | `27,886` | `1,814.2 KiB` | — |
| **1,400** | **FRS + PQ Merkle-Wrap (`+1` Q)** | **100b** | **`5,114 ms`** | **`1,994 ms`** | **`639 ms`** | **`273.8/s`** | **`24.1 ms`** | **`21,793`** | **`1,636.8 KiB`** | `11,978` (`561.5 KiB`) |
| 1,400 | Binary-RS Unwrapped | 128b | `2,986 ms` | `2,088 ms` | — | `468.9/s` | `32.1 ms` | `49,753` | `3,404.0 KiB` | — |
| 1,400 | Factor-641 FRS Unwrapped | 128b | `4,439 ms` | `1,914 ms` | — | `315.4/s` | `26.4 ms` | `34,219` | `2,227.5 KiB` | — |
| **1,400** | **FRS + PQ Merkle-Wrap (`+1` Q)** | **128b** | **`5,415 ms`** | **`1,980 ms`** | **`964 ms`** | **`258.6/s`** | **`27.4 ms`** | **`26,551`** | **`2,019.3 KiB`** | `15,023` (`704.2 KiB`) |

### 3.3 Exact Component Byte Breakdown at `11,200` Sigs (PQ Merkle-Only "WARP-then-Wrap")

| Component | 100-bit QROM | Share | 128-bit QROM | Share |
| :--- | :---: | :---: | :---: | :---: |
| Header + 8 Batch Roots | `0.40 KiB` (`406 B`) | `0.0%` | `0.40 KiB` (`406 B`) | `0.0%` |
| 8× Depth-12 Keccak GKR + Direct XMSS Wiring | `455.75 KiB` (`466,688 B`) | `33.2%` | `455.75 KiB` (`466,688 B`) | `27.8%` |
| Outer WARP-8 (sumcheck + opened leaves ONLY, 0 siblings) | `261.03 KiB` (`267,292 B`) | `19.0%` | `342.70 KiB` (`350,928 B`) | `20.9%` |
| Outer WHIR (folds + OOD + opened leaves ONLY, 0 siblings) | `268.63 KiB` (`275,076 B`) | `19.5%` | `352.33 KiB` (`360,784 B`) | `21.5%` |
| Terminal PQ `MerkleWrapProof` (`b_wrap=15`, `K`-L0 FRS, `+1` Q) | `388.45 KiB` (`397,772 B`) | `28.3%` | `488.81 KiB` (`500,544 B`) | `29.8%` |
| **Total Exact Serialized Proof (`.to_bytes().len()`)** | **`1,374.25 KiB`** (`1,407,234 B`) | **100%** | **`1,639.99 KiB`** (`1,679,350 B`) | **100%** |

---

## 4. Honest Key Takeaways & Next Bottlenecks

1. **Merkle-Only "WARP-then-Wrap" is a clean, unconditional win at scale:**
   - At `11,200` sigs, replacing `17,341–22,206` outer Keccak-384 Merkle siblings (`813–1,041 KiB`) with ONE `388–489 KiB` PQ-safe `E256 + Keccak-384` wrap proof cuts total proof size to **`1.34 MiB` (100b QROM) / `1.60 MiB` (128b QROM)** (`2.23–2.33×` smaller than Binary-RS, `23–25%` smaller than Factor-641 FRS Unwrapped), cuts verifier Keccak permutations by **`31–34%`** (`2.05–2.18×` fewer than Binary-RS), and adds only **`0.91–0.96 s` (`2.5–2.6%`)** to prover wall time!
2. **Fast `5a`/`5b` + Fused `5b_fold`/`5c_r1` + Direct `s_out` delivered `1.71×` faster Keccak GKR (`27.2–28.2 s -> 15.98–16.25 s`) and `1.53×` faster E2E proving (`424 sigs/s` at `11,200` sigs, `482 sigs/s` at `1,400` sigs):**
   - Remaining prover breakdown at `11,200` sigs (FRS Wrapped, `36.6 s`): `Keccak GKR` (`16.1 s`, `44%`), `Factor-641 Leaf Encode+Merkle` (`9.5 s`, `26%`), `Outer WHIR` (`5.9 s`, `16%`), `WARP-8` (`3.6 s`, `10%`), `PQ Merkle-Wrap` (`0.9 s`, `2.5%`).
3. **Clear path to `< 1.0 MiB` at full 100-bit QROM (Milestone 8 candidate):**
   - Look at the `1,374 KiB` wrapped proof breakdown above: **`455.75 KiB` (`33.2%`)** is now the `8` separate Depth-12 Keccak GKR transcripts (`56.97 KiB` each)! Running ONE shared 8-batch Depth-12 GKR across the `8` batches (or batching the 8 GKR sumchecks with $\alpha^m$ BEFORE WARP!) would immediately compress `455.75 KiB -> ~60 KiB`, dropping the full `11,200`-sig 100-bit QROM proof to **`~980 KiB` (`< 1 MiB`!)** with zero security compromises!
