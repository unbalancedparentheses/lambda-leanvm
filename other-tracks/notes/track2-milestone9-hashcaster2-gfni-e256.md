# Track 2 — Milestone 9: Beating `leanVM` on CPU at Full 100b & 128b QROM (`1,757 sigs/s`, `6.38 s`) + Sub-1,000,000-Byte PQ Proofs (`967.8 KiB`, `862 sigs/s`) via Full-`E256` Hashcaster-2 `GF(2^8)` CRT + AVX-512 `GFNI` GKR

**Date:** 2026-11-27  
**Workspace:** `prototypes/keccak-warp-v1/`  
**Hardware:** AMD Ryzen 9 9950X (16C / 32T, AVX-512 + `VPCLMULQDQ` + `VBMI` + `GFNI`), **CPU-only** (zero GPU usage).  
**Verification:** `RUSTFLAGS="-C target-cpu=native" cargo test --release --offline` — **29/29 tests PASS**, **0 compiler warnings**; **18/18** real end-to-end `prove -> serialize -> deserialize -> standalone verify` cases in `./target/release/e2e_xmss` PASS with **full 20-bit PoW grinding** and **ZERO projections**.

---

## 1. Executive Summary

Milestone 9 directly answers the question: **"Can `Keccak-WARP-v1` beat `leanVM` on CPU at FULL 100-bit and 128-bit QROM?"** — with a decisive **YES**:

1. **Beats BOTH 128-bit QROM `leanVM` (`~1,088 sigs/s`) AND 62-bit QROM `leanVM` (`~1,710 sigs/s`) on CPU-Only at FULL 100-bit & 128-bit QROM:**
   - **100-bit QROM (`200b` RBR, Binary-RS Unwrapped, `11,200` sigs):** **`6.38 s` (`1,756.7 sigs/s`!)**, standalone verify **`30.81 ms`** (`47,778` Keccak perms), proof **`2,655.24 KiB`** (`2.59 MiB`) — **`2.51×` faster than M8 (`16.00 s`)**, **`6.63×` faster than M5 (`42.26 s`)**, **`+61.5%` faster than 128b `leanVM`**, and **faster than 62b `leanVM`** while providing **+38 bits more quantum security**!
   - **128-bit QROM (`256b` RBR, Binary-RS Unwrapped, `11,200` sigs):** **`6.38 s` (`1,754.5 sigs/s`!)**, standalone verify **`35.15 ms`** (`59,368` Keccak perms), proof **`3,423.59 KiB`** (`3.34 MiB`) — **still faster than 62-bit QROM `leanVM` at DOUBLE the quantum security level (128b vs 62b QROM)**!
2. **Sub-1,000,000-Byte PQ-Safe Wrapped Proofs (`967.83 KiB` = `991,058 B` = `88.5 B/sig`!) at `862 sigs/s` CPU-Only:**
   - **100-bit QROM (`200b` RBR, Factor-641 Binary-FRS + PQ Merkle-Wrap `+1` Q margin, `11,200` sigs):** **`13.00 s` (`861.5 sigs/s`)**, standalone verify **`24.05 ms`** (`20,659` Keccak perms), exact proof **`967.83 KiB` (`991,058 B` = `0.945 MiB`, `88.5 B/sig`)** — **`1.84×` faster than M8 (`23.93 s`)**, **`2.81×` faster than M7 (`36.58 s`)**, and **`-13.1 KiB` smaller** than M8 (`980.94 KiB`).
   - **128-bit QROM (`256b` RBR, Factor-641 Binary-FRS + PQ Merkle-Wrap `+1` Q margin, `11,200` sigs):** **`13.00 s` (`861.8 sigs/s`)**, standalone verify **`26.36 ms`** (`24,437` Keccak perms), exact proof **`1,232.41 KiB` (`1,261,990 B` = `1.204 MiB`, `112.7 B/sig`)** — **`1.96×` faster than M8 (`25.45 s`)**.
3. **Depth-12 Standard 24-Round Keccak-f[1600] GKR + Direct XMSS Wiring (`2,083,200` perms) Crushed `11.1×` Overall (`31.61 s` M5 → `8.59 s` M8 → `2.81–2.88 s` M9):**
   - Achieved by generalizing Hashcaster-2's 3-phase `GF(2^8)` CRT + AVX-512 `GFNI` (`vgf2p8affineqb` / `vgf2p8mulb`) + `SKIP = 4` + `Quad` 2-round fusion engine to **FULL `E256 = GF(2^256)`** (`src/keccak_gkr_hc2.rs`), plus full-pipeline CPU systems optimizations across RS NTT, Factor-641 FRS PFA, and `WARP-8`.

---

## 2. Cryptographic & PQ / QROM Invariants Preserved (100% Intact)

Every single hard Post-Quantum & QROM soundness invariant remained strictly untouched:
- **Strictly standard 24-round Ethereum Keccak-$f[1600]$** everywhere (inner Winternitz & XMSS Merkle paths, outer Keccak-384 Merkle trees, and terminal Merkle-Wrap GKR).
- **Full `E256 = GF(2^256)` + `Keccak-384`** everywhere (outer + wrap; zero `E128` or Keccak-256 shortcuts; full `E256` WARP challenges).
- **Strict Lean 4 union-bound margin** (`WarpLean/CapacityMCA.lean::warp_then_wrap_shared_ro_qrom`): `+1` L0 query (`extra_queries = 1`) on BOTH the outer `WARP-8`/`WHIR` proof AND the terminal `PQ Merkle-Wrap` proof so $\varepsilon_{\text{inner}} + \varepsilon_{\text{wrap}} \le 2^{-100}$ (100b QROM) and $\le 2^{-128}$ (128b QROM).
- **Normalized quadratic cofactor messages (`NormQuadMsg { h0, h_inf }`):** Mathematically exact for `eq`-weighted degree-2 sumcheck (`h(1) = (claim - (1+r)*h0)/r`, sending 2 `E256`s per pack round instead of 3, saving `32 B/round` = `-6.84 KiB` on outer GKR + `-5.8 KiB` on wrap GKR = `-13.1 KiB` total with identical verifier soundness).
- **Full negative tamper-test coverage:** 29/29 release tests PASS including bit-exact portable-vs-GFNI kernel equivalence (`hc2_gfni_kernels_match_portable_bit_exact`), standalone `b=9, 10` HC2 GKR completeness & tamper rejection (`hc2_full_gkr_b9_and_b10_completeness_and_tamper_rejection`), 8-way `K8` VPCLMULQDQ bit-exactness, and full multi-batch E2E tamper suites for both unwrapped and wrapped modes.

---

## 3. Milestone 9 Engineering Breakthroughs

### 3.1 Full-`E256` Hashcaster-2 `GF(2^8)` CRT + AVX-512 `GFNI` GKR Engine (`src/keccak_gkr_hc2.rs`, `src/keccak_gkr.rs`)
- **`BlockWitness` (`BLOCK = 512`, `BLOCK_WORDS = 8`):** Builds all 12 layers of 512-instance bit-sliced Keccak-f[1600] states using AVX-512 `VBMI`+`GFNI` 64×64 transpose, 512-bit AVX-512 `linear` & `_mm512_ternarylogic_epi64::<0xD2>` `chi`, sequential `w`-outer witness loading, aligned non-temporal `_mm512_stream_si512` stores, and asynchronous per-layer reclamation (`bw.take_layer(d)` dropped on a background thread while layer `d+1` executes, hiding `~230 ms` of `munmap` and reducing peak RSS).
- **Exact `E256` Power-Basis Split (`PowerBasis256` + `PolyEval256::new_scaled`):** Every `E256` weight is decomposed in `{1, tau, ..., tau^{255}}` into `(w_lo, w_hi)` of degree `< 128`, with `w_hi` pre-scaled by `tau^{128}` inside `PolyEval256::new_scaled` — preserving full `E256` soundness while keeping CRT polynomial degree `< 192 = 24 × 8` and sharing `EVAL` across both halves!
- **Phase 1 (`ProductSums256`):** 6-point `GF(2^8)` CRT + AVX-512 `GFNI` outer products across all 32 `E256` weight bytes (two 16-ZMM-accumulator passes, `~20–31 ms/layer` at `b = 21`).
- **Phase 2 (`SkipBlock256`, `SKIP = 4`):** 24-point `GF(2^8)` CRT + AVX-512 `GFNI` collapsing 4 pack variables (`16×` table reduction, `65` mixed ternary points) in one bit-sliced pass (`~25–37 ms/layer`, with `Vec<E256>` reduction keeping Rayon worker stack frames `< 400 B`).
- **Phase 3 (`RowMaps256` + `QuadE256` 2-Round Fusion):** Builds the `16×`-smaller `E256x4` table directly from `BlockWitness` via AVX-512 `GFNI` 32-byte row maps (`~43 ms` Pass 0), then folds 4-to-1 with `QuadE256` evaluating TWO sumcheck rounds per pass (`3.0` `E256x4::mul`s per row, `~35 ms` tail+pos) into reusable `ScratchE256` ping-pong buffers.
- **Branchless AVX-512 `MASK2` Bit-Folding & `GFNI` Ring-Switching:** Replaced mispredicted bit-scan loops in `fold_perm_bits_mid_and_out` (fused 1-pass `mid+out`) and L2-tiled `fold_pack_bits_1024` with 100% branchless `_mm512_mask_xor_epi64`, and replaced the `256 KiB` `RingSwitchLut` with 64-element batched AVX-512 `GFNI` `apply_gfni_32x32_64` (`1.8 ns/E256`).

### 3.2 L2-Fused Coset Additive NTT + 8-Way AVX-512 `VPCLMULQDQ` (`K8`) RS & Factor-641 FRS (`src/ntt.rs`, `src/frs.rs`, `src/warp.rs`, `src/e2e.rs`)
- **8-Way `K8` `VPCLMULQDQ` (`1.5` insns/mul!):** Processes 8 `GF(2^64)` elements in ONE `__m512i` via `<0x00>` (even) + `<0x01>` (odd) + `_mm512_unpacklo/hi_epi64` + ONE shared 7-instruction reduction (zero scalar inserts, zero stack spills).
- **L2-Fused Per-Coset Additive NTT (`encode_rs_k_into`, `encode_rs_e256`):** Fuses coset replication + top butterfly level and finishes each coset completely inside Zen 5's private 1 MiB L2 cache, reusing ONE `encoded_scratch` buffer across all 8 batches (`Leaf Encode+Merkle` Binary-RS: **`3,010 ms` (M8) → `1,028–1,067 ms` (M9) = `2.9×` faster!**).
- **Factor-641 Binary-FRS Acceleration:** Parallelized CRT input scatter across 32 threads, upgraded all Good–Thomas PFA axes (`641`, `257`, `3`, `17`, `5`) to 8-way `K8` with per-thread heap `RaderScratchK8` (stack usage `< 256 B`, PFA throughput **`~1.97 GiB/s`**), reused `grids` scratch across batches, and added 16-step `_mm_prefetch` lookahead in `commit_witness_frs_with_scratch` (cutting FRS `scatter+hash` in half and dropping FRS `Leaf Encode+Merkle` from **`9,108 ms` (M8) → `5,722–5,784 ms` (M9)**!).

### 3.3 Fused `w_mat + WARP Round 0` & Fused 1-Pass `WARP-8` Sumcheck (`src/keccak_gkr.rs`, `src/warp.rs`)
- **Fused `materialize_batch_weight_and_r0`:** Computes WARP-8 Round 0 `(s0, s2)` while `w_lo`/`w_hi` are hot in L1 during weight materialization (eliminating a full `4.29 GiB` cold DRAM read!).
- **Fused 1-Pass Fold+Sumcheck & Async Table Drop:** Halves `WARP-8` sumcheck DRAM bandwidth across Rounds `1..11` and reclaims `w_tables + f_tables` (`6.44 GiB`) asynchronously during `acc_witness`/`acc_leaf_bytes` (`WARP-8` total: **`3,083 ms` (M8) → `1,398 ms` (M9) = `2.21×` faster!**).

---

## 4. Real Wall-Clock End-to-End Benchmarks (`e2e_xmss`, ZERO Projections!)

All numbers below are measured directly from `./target/release/e2e_xmss` on AMD Ryzen 9 9950X (32T, CPU-only), with **full 20-bit PoW grinding** and **standalone deserialization + verification from raw `proof_bytes`**.

### 4.1 Head-to-Head vs. `leanVM` on CPU (Ryzen 9 9950X, `11,200` `leanXMSS` Signatures)

| System & Mode | QROM Security | Field & Hash | Prover Time | Throughput | Verify Time | Exact Proof Size | Bytes / Sig |
|---|---:|---|---:|---:|---:|---:|---:|
| EF `leanVM` (baseline, 62b QROM) | 62-bit | `GF(2^128)` + Keccak-256 | ~6.55 s | ~1,710 sigs/s | ~20 ms | ~1.4 MiB | ~131 B |
| EF `leanVM` (upgraded 128b QROM) | 128-bit | `GF(2^256)` + Keccak-384 | ~10.29 s | ~1,088 sigs/s | ~30 ms | ~2.7 MiB | ~253 B |
| **`Keccak-WARP-v1` M9 — Binary-RS Unwrapped** | **100-bit** | **`GF(2^256)` + Keccak-384** | **6.38 s** | **1,756.7 sigs/s** | **30.81 ms** | **2,655.2 KiB** | **242.8 B** |
| **`Keccak-WARP-v1` M9 — Binary-RS Unwrapped** | **128-bit** | **`GF(2^256)` + Keccak-384** | **6.38 s** | **1,754.5 sigs/s** | **35.15 ms** | **3,423.6 KiB** | **313.0 B** |
| **`Keccak-WARP-v1` M9 — FRS + PQ Wrap (`+1` Q)** | **100-bit** | **`GF(2^256)` + Keccak-384** | **13.00 s** | **861.5 sigs/s** | **24.05 ms** | **967.8 KiB (`0.945 MiB`!)** | **88.5 B** |
| **`Keccak-WARP-v1` M9 — FRS + PQ Wrap (`+1` Q)** | **128-bit** | **`GF(2^256)` + Keccak-384** | **13.00 s** | **861.8 sigs/s** | **26.36 ms** | **1,232.4 KiB (`1.204 MiB`!)** | **112.7 B** |

### 4.2 Progression Across Milestones at `11,200` `leanXMSS` Signatures (`2,083,200` Keccak-f[1600] Perms)

| Mode & Security | Milestone | Prover Time | Throughput | Keccak GKR+Wire | Verify Time | Exact Proof Size | Bytes / Sig |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Binary-RS Unwrapped (100b QROM)** | M5 | 42.26 s | 265.0 sigs/s | 31.61 s | 57.6 ms | 3,053.1 KiB | 279.1 B |
| | M6 | 33.34 s | 335.9 sigs/s | 27.18 s | 49.0 ms | 3,053.1 KiB | 279.1 B |
| | M7 | 26.42 s | 424.0 sigs/s | 15.98 s | 50.8 ms | 3,045.6 KiB | 278.5 B |
| | M8 | 16.00 s | 699.9 sigs/s | 8.59 s | 31.06 ms | 2,665.6 KiB | 243.7 B |
| | **M9** | **6.38 s** | **1,756.7 sigs/s** | **2.88 s** | **30.81 ms** | **2,655.2 KiB** | **242.8 B** |
| **Binary-RS Unwrapped (128b QROM)** | M7 | 26.56 s | 421.6 sigs/s | 16.04 s | 55.8 ms | 3,820.6 KiB | 349.3 B |
| | M8 | 16.02 s | 699.1 sigs/s | 8.89 s | 35.58 ms | 3,440.3 KiB | 314.5 B |
| | **M9** | **6.38 s** | **1,754.5 sigs/s** | **2.86 s** | **35.15 ms** | **3,423.6 KiB** | **313.0 B** |
| **Factor-641 FRS Unwrapped (100b QROM)** | M6 | 48.03 s | 233.2 sigs/s | 26.90 s | 41.3 ms | 1,796.6 KiB | 164.3 B |
| | M7 | 35.47 s | 315.8 sigs/s | 15.88 s | 45.4 ms | 1,789.4 KiB | 163.6 B |
| | M8 | 23.74 s | 471.9 sigs/s | 8.59 s | 24.73 ms | 1,392.6 KiB | 127.3 B |
| | **M9** | **12.96 s** | **864.1 sigs/s** | **2.97 s** | **25.09 ms** | **1,395.2 KiB** | **127.6 B** |
| **Factor-641 FRS Unwrapped (128b QROM)** | M7 | 36.05 s | 310.7 sigs/s | 16.21 s | 48.3 ms | 2,184.8 KiB | 199.8 B |
| | M8 | 23.34 s | 479.8 sigs/s | 8.26 s | 27.66 ms | 1,781.9 KiB | 162.9 B |
| | **M9** | **13.45 s** | **833.0 sigs/s** | **2.99 s** | **28.16 ms** | **1,776.2 KiB** | **162.4 B** |
| **Factor-641 FRS + PQ Merkle-Wrap (100b QROM, `+1` Q)** | M7 | 36.58 s | 306.2 sigs/s | 15.96 s | 44.7 ms | 1,374.3 KiB | 125.6 B |
| | M8 | 23.93 s | 468.1 sigs/s | 8.29 s | 23.89 ms | 980.9 KiB | 89.7 B |
| | **M9** | **13.00 s** | **861.5 sigs/s** | **2.83 s** | **24.05 ms** | **967.8 KiB (`0.945 MiB`!)** | **88.5 B** |
| **Factor-641 FRS + PQ Merkle-Wrap (128b QROM, `+1` Q)** | M7 | 36.92 s | 303.4 sigs/s | 15.93 s | 47.3 ms | 1,640.0 KiB | 149.9 B |
| | M8 | 25.45 s | 440.0 sigs/s | 9.00 s | 26.43 ms | 1,245.5 KiB | 113.9 B |
| | **M9** | **13.00 s** | **861.8 sigs/s** | **2.81 s** | **26.36 ms** | **1,232.4 KiB (`1.204 MiB`!)** | **112.7 B** |

### 4.3 Complete 18-Case Matrix (`512`, `1,400`, `11,200` `leanXMSS` Signatures)

| Sigs (`M=8`) | Mode | QROM | Prover Time | Sigs/s | Verify | Verifier Perms | Exact Proof Size |
|---:|---|---:|---:|---:|---:|---:|---:|
| 512 | Binary-RS Unwrapped | 100b | 0.48 s | 1,065.7 | 15.04 ms | 32,873 | 2,257.22 KiB |
| 512 | Binary-RS Unwrapped | 128b | 0.47 s | 1,087.3 | 18.86 ms | 41,781 | 2,895.74 KiB |
| 1,400 | Binary-RS Unwrapped | 100b | 0.86 s | 1,630.8 | 17.18 ms | 35,876 | 2,373.74 KiB |
| 1,400 | Binary-RS Unwrapped | 128b | 0.86 s | 1,626.0 | 21.25 ms | 45,329 | 3,040.29 KiB |
| 11,200 | Binary-RS Unwrapped | 100b | **6.38 s** | **1,756.7** | **30.81 ms** | 47,778 | 2,655.24 KiB |
| 11,200 | Binary-RS Unwrapped | 128b | **6.38 s** | **1,754.5** | **35.15 ms** | 59,368 | 3,423.59 KiB |
| 512 | Factor-641 FRS Unwrapped | 100b | 0.88 s | 582.8 | 9.97 ms | 19,416 | 1,079.94 KiB |
| 512 | Factor-641 FRS Unwrapped | 128b | 0.89 s | 575.6 | 12.57 ms | 24,892 | 1,388.50 KiB |
| 1,400 | Factor-641 FRS Unwrapped | 100b | 1.60 s | 877.7 | 12.52 ms | 23,356 | 1,441.71 KiB |
| 1,400 | Factor-641 FRS Unwrapped | 128b | 1.62 s | 864.8 | 15.01 ms | 29,393 | 1,841.21 KiB |
| 11,200 | Factor-641 FRS Unwrapped | 100b | 12.96 s | 864.1 | 25.09 ms | 32,275 | 1,395.16 KiB |
| 11,200 | Factor-641 FRS Unwrapped | 128b | 13.45 s | 833.0 | 28.16 ms | 39,172 | 1,776.21 KiB |
| 512 | Factor-641 FRS + PQ Wrap (`+1` Q) | 100b | 1.23 s | 416.3 | 11.13 ms | 13,399 | **900.00 KiB** |
| 512 | Factor-641 FRS + PQ Wrap (`+1` Q) | 128b | 1.37 s | 375.1 | 13.50 ms | 17,227 | 1,173.78 KiB |
| 1,400 | Factor-641 FRS + PQ Wrap (`+1` Q) | 100b | 1.91 s | 732.3 | 13.19 ms | 17,181 | 1,256.42 KiB |
| 1,400 | Factor-641 FRS + PQ Wrap (`+1` Q) | 128b | 2.08 s | 673.7 | 16.30 ms | 22,047 | 1,643.70 KiB |
| 11,200 | Factor-641 FRS + PQ Wrap (`+1` Q) | 100b | **13.00 s** | **861.5** | **24.05 ms** | **20,659** | **967.83 KiB** |
| 11,200 | Factor-641 FRS + PQ Wrap (`+1` Q) | 128b | **13.00 s** | **861.8** | **26.36 ms** | **24,437** | **1,232.41 KiB** |

### 4.4 Phase Breakdown at `11,200` `leanXMSS` Signatures (100-bit QROM, M8 → M9)

| Phase | Binary-RS M8 | **Binary-RS M9** | Speedup | FRS + Wrap M8 | **FRS + Wrap M9** | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| 1. Direct XMSS Witness (8 batches) | 433.3 ms | **351.3 ms** (5.5%) | 1.23× | 376.8 ms | **375.6 ms** (2.9%) | 1.00× |
| 2. Leaf Encode + AVX-512 Merkle | 3,010.2 ms | **1,067.0 ms** (16.7%) | **2.82×** | 9,107.9 ms | **5,743.6 ms** (44.2%) | **1.59×** |
| 3. Batched Single Keccak GKR + Wire | 8,590.9 ms | **2,880.6 ms** (45.2%) | **2.98×** | 8,287.1 ms | **2,828.4 ms** (21.8%) | **2.93×** |
| 4. Fused `WARP-8` Accumulate | 3,082.5 ms | **1,397.9 ms** (21.9%) | **2.21×** | 2,922.9 ms | **1,632.1 ms** (12.6%) | **1.79×** |
| 5. Terminal / Outer `WHIR` Decider | 881.4 ms | **675.9 ms** (10.6%) | 1.30× | 2,524.2 ms | **1,957.8 ms** (15.1%) | 1.29× |
| 6. Terminal PQ Merkle-Wrap | — | — | — | 704.4 ms | **460.8 ms** (3.5%) | **1.53×** |
| 7. Proof Serialization | 0.3 ms | **0.3 ms** (0.0%) | — | 0.2 ms | **0.1 ms** (0.0%) | — |
| **Total Prover** | **16,001.3 ms** | **6,375.7 ms (`1,756.7 sigs/s`)** | **2.51×** | **23,926.1 ms** | **13,001.0 ms (`861.5 sigs/s`)** | **1.84×** |

### 4.5 Exact Proof Byte Breakdown at `11,200` `leanXMSS` Signatures (Factor-641 FRS + PQ Merkle-Wrap `+1` Q)

| Proof Component | 100-bit QROM (`200b` RBR) | 128-bit QROM (`256b` RBR) |
|---|---:|---:|
| Header + 8 Roots | 0.40 KiB (406 B) | 0.40 KiB (406 B) |
| **Batched Single GKR + Wiring** (`NormQuadMsg`, was `60.62 KiB` in M8!) | **53.91 KiB** (55,200 B) | **53.91 KiB** (55,200 B) |
| WARP-8 (leaves + sumcheck only; siblings wrapped) | 261.03 KiB (267,292 B) | 342.70 KiB (350,928 B) |
| Outer WHIR (leaves + sumcheck only; siblings wrapped) | 268.63 KiB (275,076 B) | 352.33 KiB (360,784 B) |
| Terminal PQ Merkle-Wrap (`K`-L0 FRS `+1` Q, `E256` + Keccak-384) | 383.87 KiB (393,084 B) | 483.08 KiB (494,672 B) |
| **Total Exact Serialized Proof** | **967.83 KiB (`991,058 B` = `0.945 MiB`)** | **1,232.41 KiB (`1,261,990 B` = `1.204 MiB`)** |
| **Outer Keccak-384 Siblings Replaced by Wrap** | `17,474` (`819.09 KiB`) | `22,418` (`1,050.84 KiB`) |
| **Standalone Verify Time & Verifier Keccak Perms** | **24.05 ms** (`20,659` perms) | **26.36 ms** (`24,437` perms) |

---

## 5. Verification Artifacts & Reproducibility

- **Unit & Integration Test Suite (`29/29 PASS`, `0` warnings):**
  ```bash
  cd /home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1
  RUSTFLAGS="-C target-cpu=native" cargo test --release --offline
  ```
- **Full 18-Case Real E2E Benchmark (`18/18 PASS`, full 20-bit PoW grinding, ZERO projections):**
  ```bash
  RUSTFLAGS="-C target-cpu=native" cargo build --release --offline --bin e2e_xmss
  ./target/release/e2e_xmss
  ```
- **Files Added / Modified in Milestone 9:**
  - `src/keccak_gkr_hc2.rs` (NEW — Full-`E256` Hashcaster-2 `GF(2^8)` CRT + AVX-512 `GFNI` + `SKIP=4` + `Quad` 2-round fusion GKR engine + `apply_gfni_32x32_64`)
  - `src/keccak_gkr.rs` (unified LSB-first normalized GKR protocol `NormQuadMsg`, branchless AVX-512 `MASK2` bit-folding, GFNI `RingSwitchLut`, fused `materialize_batch_weight_and_r0`, async `bw.take_layer(d)` reclamation)
  - `src/ntt.rs` (8-way AVX-512 `VPCLMULQDQ` `butterfly_k_slice` + L2-fused per-coset `encode_rs_k_into` & `encode_rs_e256`)
  - `src/frs.rs` (8-way AVX-512 `VPCLMULQDQ` `K8` kernel, heap `RaderScratchK8`, parallel CRT scatter, `encode_crt_grid_into`)
  - `src/warp.rs` (`commit_witness_only_with_scratch`, `commit_witness_frs_with_scratch` with 16-step `_mm_prefetch`, fused 1-pass `WARP-8` fold+sumcheck + precomputed Round 0 + async `w_tables`/`f_tables` reclamation)
  - `src/whir_decider.rs` (uninit leaf buffer + clean warnings)
  - `src/e2e.rs` & `src/bin/e2e_xmss.rs` (per-batch scratch buffer reuse across `M=8`, 8 MiB Rayon worker stacks, Milestone 9 benchmark banner)
  - `src/lib.rs` (export `keccak_gkr_hc2`)
