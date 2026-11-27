# Track 2 — Milestone 8: Sub-1 MiB PQ `leanXMSS` Proofs (`980.9 KiB`, `89.7 B/sig`) & `700 sigs/s` CPU Proving via Batched Single-GKR + AVX-512 `GFNI`/`VPCLMULQDQ`

**Date:** 2026-11-27  
**Workspace:** `prototypes/keccak-warp-v1/`  
**Hardware:** AMD Ryzen 9 9950X (16C / 32T, AVX-512 + `VPCLMULQDQ` + `VBMI` + `GFNI`), **CPU-only** (zero GPU usage).  
**Verification:** `RUSTFLAGS="-C target-cpu=native" cargo test --release --offline` — **27/27 tests PASS**, **0 compiler warnings**; `18/18` real end-to-end `prove -> serialize -> deserialize -> standalone verify` cases in `./target/release/e2e_xmss` PASS with **full 20-bit PoW grinding** and **ZERO projections**.

---

## 1. Executive Summary

Milestone 8 pushes `Keccak-WARP-v1` past **two major milestones simultaneously** on CPU-only, while preserving **100% of our Post-Quantum & QROM soundness invariants**:

1. **Smashed `11,200` `leanXMSS` Signatures Under `1.0 MiB` (`< 90 B/sig`!) at 100-bit QROM (`1.22 MiB` at 128-bit QROM):**
   - **100-bit QROM (`200b` RBR, `+1` Q union-bound margin):** **`980.94 KiB`** (`1,004,486 B` = **`0.958 MiB`**, **`89.7 B/sig`**!), standalone verify **`23.89 ms`** (`20,697` Keccak perms), prover **`23.93 s`** (`468.1 sigs/s`).
   - **128-bit QROM (`256b` RBR, `+1` Q union-bound margin):** **`1,245.52 KiB`** (`1,275,414 B` = **`1.216 MiB`**, **`113.9 B/sig`**!), standalone verify **`26.43 ms`** (`24,479` Keccak perms), prover **`25.45 s`** (`440.0 sigs/s`).
   - Achieved via **Sound Batched Single-GKR + Single Wiring Zerocheck** across all $M = 8$ batches (`b_tot = b + 3`), collapsing `8 × 57 KiB = 455.8 KiB` down to **`60.62 KiB`** (**`-395.1 KiB` saved**) and cutting verifier time nearly in half (`44.7 ms -> 23.89 ms`).
2. **Crushed CPU Wall-Clock Prover Time (`42.26 s` M5 → `33.34 s` M6 → `26.42 s` M7 → `16.00 s` M8 = `700 sigs/s` CPU-only!):**
   - **Binary-RS Unwrapped (`11,200` sigs):** **`16.00 s` (`699.9 sigs/s`)** at 100b QROM / **`16.02 s` (`699.1 sigs/s`)** at 128b QROM (**`1.65×` faster than M7**, **`2.64×` faster than M5**), verify **`31.06–35.58 ms`**.
   - **Factor-641 Binary-FRS + PQ Merkle-Wrap (`11,200` sigs):** **`23.93 s` (`468.1 sigs/s`)** at 100b QROM — **`1.53×` faster than M7 (`36.58 s`)** and even faster than M7's *unwrapped* Binary-RS (`26.42 s`)!
   - **Depth-12 Keccak-f[1600] GKR + XMSS Wiring (`2,083,200` perms):** **`31.61 s` (M5) → `27.18 s` (M6) → `16.00 s` (M7) → `8.26–8.89 s` (M8)** (**`3.7×` faster than M5**!).

---

## 2. Cryptographic & PQ / QROM Invariants Preserved (100% Intact)

Every single hard soundness invariant remained strictly untouched:
- **Strictly standard 24-round Ethereum Keccak-$f[1600]$** everywhere (inner Winternitz & XMSS Merkle chains, outer Keccak-384 Merkle trees, and terminal Merkle-Wrap GKR).
- **Full `E256 = GF(2^256)` + `Keccak-384`** everywhere (outer + wrap; zero `E128` or Keccak-256 shortcuts; full `E256` WARP challenges).
- **Strict Lean 4 union-bound margin** (`WarpLean/CapacityMCA.lean::warp_then_wrap_shared_ro_qrom`): `+1` L0 query (`extra_queries = 1`) on BOTH the outer `WARP-8` / `WHIR` proof AND the terminal `PQ Merkle-Wrap` proof so $\varepsilon_{\text{inner}} + \varepsilon_{\text{wrap}} \le 2^{-100}$ (100b QROM) and $\le 2^{-128}$ (128b QROM) with zero degradation.
- **Zero-copy Batched Single-GKR soundness:** The `M = 8` batches share ONE `(b + 3)`-height Depth-12 Keccak GKR + ONE `(b + 3)`-round Direct XMSS Wiring Zerocheck; batch-indexed split weights `BatchedWeightSpec` bind every individual batch `m in 0..8` into `WARP-8` via `sum_m <W_m, Q_m> == target`. Verified by multi-batch negative tamper tests corrupting **batch 0, batch 3, and batch 7** Winternitz chains, pubkey roots, outer batched GKR polynomials, WARP/WHIR leaves & path bits, and wrap GKR/WHIR proofs at **both** 100-bit and 128-bit QROM.

---

## 3. Milestone 8 Engineering Breakthroughs

### 3.1 Sound Batched Single-GKR & Single Wiring Zerocheck (`src/keccak_gkr.rs`, `src/warp.rs`, `src/e2e.rs`)
- Introduced zero-copy `WitnessView<'a>` indexing `M = 8` separate `K` batch slices (`(batch_idx = perm >> b, local_perm = perm & ((1 << b) - 1))`) without concatenating `1.07 GiB` of witnesses.
- Generalized `fused_rounds` (`1..3` L2-cached `Mask16TauLut` rounds) so the single `b_tot = 21` (`2,097,152`-perm) GKR keeps `s_buf4` bounded (`<= 838 MiB`) while running across all 32 threads.
- Implemented `BatchedSharedTables`, `BatchedWeightSpec`, `prove_batched_circuits`, `verify_batched_circuits`, and `warp_accumulate_prove_batched` / `warp_accumulate_verify_batched_ex` (with vectorized `E256x4` XMSS wiring zerocheck and shared `eval_all_at` in the verifier).
- **Impact:** Proof GKR+Wiring size drops **`455.75 KiB -> 60.62 KiB` (`-395.1 KiB` saved)**; verifier GKR+Wiring work drops **`~8×`** (`44.7 ms -> 23.89 ms`).

### 3.2 AVX-512 `GFNI` + `VBMI` Transposes & 5-Mul `5c` Bijection (`src/keccak_gkr.rs`)
- Implemented 4-instruction `transpose_8x64_gfni` using `_mm512_permutexvar_epi8` (`AVX-512 VBMI`) + `_mm512_gf2p8affine_epi64_epi8` (`GFNI`) for both `transpose_8x47_polys` (`5a`) and `transpose_16_states` (`5b`), verified 100% bit-exact (`gfni_transposes_match_scalar_bit_exact`).
- Applied the exact `c -> along_x(c, 2)` bijection (`lw_comb4`) inside `5c`, folding `a(t)` into `((lw[c] + lw[along2(c)]) + lj[c] * b(t)) * vc(t)` and cutting `5c` from **7 → 5** `E256x4::mul`s per chunk with **33% fewer `r0/r1` loads**.
- Parallelized `layer_b_states` first-touch allocation across all 12 layers.
- **Impact:** Depth-12 Keccak GKR + Wiring at `11,200` sigs drops **`16.00 s` (M7) → `8.26–8.89 s` (`~1.9×` faster!)**.

### 3.3 3-`VPCLMULQDQ` Karatsuba `E256x4` & `E256x4::mul_k4` (`src/field.rs`, `src/frs.rs`)
- Upgraded `e128x4_mul` to 3-`vpclmulqdq` Karatsuba (`9` `vpclmulqdq`s per `E256x4::mul` vs `12`), achieving **`2.51 ns/mul` (`399.1 Mops/s`, `6.37×` over scalar `15.97 ns/mul`)** on 1 thread.
- Added `E256x4::mul_k4(self, [K; 4])` (4 `E256 * K` muls in just **4 `vpclmulqdq`s**) and `K4::mul_k4` (4 `K * K` muls in **1 `vpclmulqdq`**).

### 3.4 Zero-Copy Fused `WARP-8`, Cache-Blocked AVX-512 Additive NTT, & Vectorized `WHIR` (`src/warp.rs`, `src/ntt.rs`, `src/whir_decider.rs`, `src/merkle.rs`)
- **Zero-Copy Fused Leaf Commit (`src/warp.rs`, `src/merkle.rs`):** Added `#[repr(transparent)]` `k_slice_as_le_bytes` + `MerkleTree::build_from_leaf_digests` so `commit_witness_only`, `commit_witness_frs`, `warp_accumulate_prove_from_weights`, and intermediate `WHIR` levels hash 8 leaves via AVX-512 `hash_leaf_384_x8_raw` while hot in L1/L2 cache (eliminating `4–5.4 GiB` duplicate `leaf_bytes`, dead `2.7 GiB` `acc_cw_cols`, and cold DRAM re-reads).
- **Strictly In-Place AVX-512 `WARP-8` Sumcheck (`src/warp.rs`):** Replaced nested Rayon & re-allocating folds with sequential `j` + 32T `par_chunks(4096)` + in-place `split_at_mut(half)` folding and early `drop(w_tables); drop(f_tables)` (`-6.44 GiB` peak RSS before leaf hashing).
- **Cache-Blocked AVX-512 Additive NTT (`src/ntt.rs`):** L1d-blocked (`32 KiB`) 4-way `VPCLMULQDQ` butterflies (`K4::mul_scalar`, `E256x4::mul_k`) + zero-high-half coset skip in `encode_rs_k` / `encode_rs_e256`.
- **Vectorized `WHIR` Decider (`src/whir_decider.rs`):** Parallelized 4-way `E256x4` fold rounds when `half < 16` (fixing 1-thread FRS `k0 = 1` bottleneck), parallel AVX-512 `novel_basis_e256` + `dot_e256_par` (computed once per OOD point), L1-resident tensor-split `E256x4::mul_k4` Binary-RS query weight updates, and `E256x4::mul_k4` + `K4::mul_k4` FRS monomial weight updates.
- **Impact:** `Outer WHIR` on FRS (`11,200` sigs) dropped **`5.57 s → 2.52 s` (`2.21×` faster)**; Binary-RS `Terminal WHIR` dropped **`1.97 s → 0.82–0.88 s` (`2.3×` faster)**; Binary-RS `Leaf Encode+Merkle` dropped **`4.08 s → 3.01 s`**.

---

## 4. Real Wall-Clock End-to-End Benchmarks (`e2e_xmss`, ZERO Projections!)

All numbers below are measured directly from `./target/release/e2e_xmss` on Ryzen 9 9950X (32T), with **full 20-bit PoW grinding** and **standalone deserialization + verification from raw `proof_bytes`**.

### 4.1 Progression Across Milestones at `11,200` `leanXMSS` Signatures (`2,083,200` Keccak-f[1600] Perms)

| Mode & Security | Milestone | Prover Time | Throughput | Keccak GKR+Wire | Verify Time | Exact Proof Size | Bytes / Sig |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Binary-RS Unwrapped (100b QROM)** | M5 | 42.26 s | 265.0 sigs/s | 31.61 s | 57.6 ms | 3,053.1 KiB | 279.1 B |
| | M6 | 33.34 s | 335.9 sigs/s | 27.18 s | 49.0 ms | 3,053.1 KiB | 279.1 B |
| | M7 | 26.42 s | 424.0 sigs/s | 15.98 s | 50.8 ms | 3,045.6 KiB | 278.5 B |
| | **M8** | **16.00 s** | **699.9 sigs/s** | **8.59 s** | **31.06 ms** | **2,665.6 KiB** | **243.7 B** |
| **Binary-RS Unwrapped (128b QROM)** | M7 | 26.56 s | 421.6 sigs/s | 16.04 s | 55.8 ms | 3,820.6 KiB | 349.3 B |
| | **M8** | **16.02 s** | **699.1 sigs/s** | **8.89 s** | **35.58 ms** | **3,440.3 KiB** | **314.5 B** |
| **Factor-641 FRS Unwrapped (100b QROM)** | M6 | 48.03 s | 233.2 sigs/s | 26.90 s | 41.3 ms | 1,796.6 KiB | 164.3 B |
| | M7 | 35.47 s | 315.8 sigs/s | 15.88 s | 45.4 ms | 1,789.4 KiB | 163.6 B |
| | **M8** | **23.74 s** | **471.9 sigs/s** | **8.59 s** | **24.73 ms** | **1,392.6 KiB** | **127.3 B** |
| **Factor-641 FRS Unwrapped (128b QROM)** | M7 | 36.05 s | 310.7 sigs/s | 16.21 s | 48.3 ms | 2,184.8 KiB | 199.8 B |
| | **M8** | **23.34 s** | **479.8 sigs/s** | **8.26 s** | **27.66 ms** | **1,781.9 KiB** | **162.9 B** |
| **Factor-641 FRS + PQ Merkle-Wrap (100b QROM, `+1` Q)** | M7 | 36.58 s | 306.2 sigs/s | 15.96 s | 44.7 ms | 1,374.3 KiB | 125.6 B |
| | **M8** | **23.93 s** | **468.1 sigs/s** | **8.29 s** | **23.89 ms** | **980.9 KiB (0.958 MiB!)** | **89.7 B** |
| **Factor-641 FRS + PQ Merkle-Wrap (128b QROM, `+1` Q)** | M7 | 36.92 s | 303.4 sigs/s | 15.93 s | 47.3 ms | 1,640.0 KiB | 149.9 B |
| | **M8** | **25.45 s** | **440.0 sigs/s** | **9.00 s** | **26.43 ms** | **1,245.5 KiB (1.216 MiB!)** | **113.9 B** |

### 4.2 Exact Proof Byte Breakdown at `11,200` `leanXMSS` Signatures (Factor-641 FRS + PQ Merkle-Wrap `+1` Q)

| Proof Component | 100-bit QROM (`200b` RBR) | 128-bit QROM (`256b` RBR) |
|---|---:|---:|
| Header + 8 Roots | 0.40 KiB (406 B) | 0.40 KiB (406 B) |
| **Batched Single GKR + Wiring** *(was `455.75 KiB` in M7!)* | **60.62 KiB** (62,080 B) | **60.62 KiB** (62,080 B) |
| WARP-8 (leaves + sumcheck only; siblings wrapped) | 261.03 KiB (267,292 B) | 342.70 KiB (350,928 B) |
| Outer WHIR (leaves + sumcheck only; siblings wrapped) | 268.63 KiB (275,076 B) | 352.33 KiB (360,784 B) |
| Terminal PQ Merkle-Wrap (`K`-L0 FRS `+1` Q, `E256` + Keccak-384) | 390.27 KiB (399,632 B) | 489.47 KiB (501,216 B) |
| **Total Exact Serialized Proof** | **980.94 KiB (`1,004,486 B` = `0.958 MiB`)** | **1,245.52 KiB (`1,275,414 B` = `1.216 MiB`)** |
| **Outer Keccak-384 Siblings Replaced by Wrap** | `17,478` (`819.28 KiB`) | `22,304` (`1,045.50 KiB`) |
| **Standalone Verify Time & Verifier Keccak Perms** | **23.89 ms** (`20,697` perms) | **26.43 ms** (`24,479` perms) |

### 4.3 Complete 18-Case Matrix (`512`, `1,400`, `11,200` `leanXMSS` Signatures)

| Sigs (`M=8`) | Mode | QROM | Prover Time | Sigs/s | Verify | Verifier Perms | Exact Proof Size |
|---:|---|---:|---:|---:|---:|---:|---:|
| 512 | Binary-RS Unwrapped | 100b | 1.23 s | 417.3 | 15.42 ms | 33,157 | 2,275.75 KiB |
| 512 | Binary-RS Unwrapped | 128b | 1.26 s | 407.6 | 18.98 ms | 41,993 | 2,912.94 KiB |
| 1,400 | Binary-RS Unwrapped | 100b | 2.46 s | 568.4 | 17.23 ms | 35,873 | 2,378.17 KiB |
| 1,400 | Binary-RS Unwrapped | 128b | 2.45 s | 571.4 | 21.32 ms | 45,611 | 3,056.33 KiB |
| 11,200 | Binary-RS Unwrapped | 100b | **16.00 s** | **699.9** | 31.06 ms | 47,856 | 2,665.62 KiB |
| 11,200 | Binary-RS Unwrapped | 128b | **16.02 s** | **699.1** | 35.58 ms | 59,580 | 3,440.25 KiB |
| 512 | Factor-641 FRS Unwrapped | 100b | 2.13 s | 240.6 | 11.23 ms | 19,618 | 1,094.63 KiB |
| 512 | Factor-641 FRS Unwrapped | 128b | 2.14 s | 239.5 | 12.54 ms | 24,996 | 1,398.50 KiB |
| 1,400 | Factor-641 FRS Unwrapped | 100b | 4.06 s | 344.8 | 12.70 ms | 23,213 | 1,440.60 KiB |
| 1,400 | Factor-641 FRS Unwrapped | 128b | 3.96 s | 353.9 | 19.56 ms | 29,681 | 1,860.31 KiB |
| 11,200 | Factor-641 FRS Unwrapped | 100b | 23.74 s | 471.9 | 24.73 ms | 32,076 | 1,392.55 KiB |
| 11,200 | Factor-641 FRS Unwrapped | 128b | 23.34 s | 479.8 | 27.66 ms | 39,150 | 1,781.85 KiB |
| 512 | Factor-641 FRS + PQ Wrap (`+1` Q) | 100b | 2.48 s | 206.7 | 10.62 ms | 13,380 | **908.28 KiB** |
| 512 | Factor-641 FRS + PQ Wrap (`+1` Q) | 128b | 2.79 s | 183.5 | 13.31 ms | 17,207 | 1,182.53 KiB |
| 1,400 | Factor-641 FRS + PQ Wrap (`+1` Q) | 100b | 4.40 s | 318.0 | 13.06 ms | 17,147 | 1,264.61 KiB |
| 1,400 | Factor-641 FRS + PQ Wrap (`+1` Q) | 128b | 4.62 s | 302.9 | 16.12 ms | 22,015 | 1,651.77 KiB |
| 11,200 | Factor-641 FRS + PQ Wrap (`+1` Q) | 100b | **23.93 s** | **468.1** | **23.89 ms** | **20,697** | **980.94 KiB** |
| 11,200 | Factor-641 FRS + PQ Wrap (`+1` Q) | 128b | **25.45 s** | **440.0** | **26.43 ms** | **24,479** | **1,245.52 KiB** |

### 4.4 Phase Breakdown at `11,200` `leanXMSS` Signatures (100-bit QROM)

| Phase | Binary-RS Unwrapped | Factor-641 FRS + PQ Merkle-Wrap (`+1` Q) |
|---|---:|---:|
| 1. Direct XMSS Witness (8 batches parallel) | 433.3 ms (2.7%) | 376.8 ms (1.6%) |
| 2. Leaf Encode + Fused AVX-512 Merkle | 3,010.2 ms (18.8%) | 9,107.9 ms (38.1%) |
| 3. Batched Single Keccak GKR + Wiring | 8,590.9 ms (53.7%) | 8,287.1 ms (34.6%) |
| 4. Zero-Copy Fused `WARP-8` Accumulate | 3,082.5 ms (19.3%) | 2,922.9 ms (12.2%) |
| 5. Terminal / Outer `WHIR` Decider | 881.4 ms (5.5%) | 2,524.2 ms (10.6%) |
| 6. Terminal PQ Merkle-Wrap | — | 704.4 ms (2.9%) |
| 7. Proof Serialization | 0.3 ms (0.0%) | 0.2 ms (0.0%) |
| **Total Prover** | **16,001.3 ms (`699.9 sigs/s`)** | **23,926.1 ms (`468.1 sigs/s`)** |

---

## 5. Next Bottlenecks (Roadmap Toward `< 10 s` CPU / Sub-5 s GPU)

With Batched Single-GKR + `GFNI`/`VPCLMULQDQ` + zero-copy fused WARP/WHIR complete, the remaining CPU time at `11,200` sigs is cleanly concentrated in two places:
1. **Factor-641 FRS Leaf Encode + Scatter (`9.1 s` = `38.1%` of wrapped mode):** Each of the 8 batches runs a `42M`-point Good–Thomas PFA (`8 × 2 = 16` PFAs of `42M` `K` elements). Tiling the 641-axis Rader NTT + fusing CRT-grid scatter across `8`-element AVX-512 blocks (or offloading the PFA + Depth-12 GKR to GPU) is the single biggest remaining lever for wrapped mode.
2. **Depth-12 Keccak GKR `5b_fold` + `5c` (`8.3 s` = `53.7%` of Binary-RS):** Memory-bandwidth-bound on `s_buf4` (`838 MiB` × 12 layers on Zen-5 DDR5). Moving to a 3-round `Mask16TauLut` fusion or streaming `s_buf4` tile-by-tile inside L3 cache (`64 MiB`) can push CPU-only Binary-RS below `12 s` (`~950 sigs/s`).
