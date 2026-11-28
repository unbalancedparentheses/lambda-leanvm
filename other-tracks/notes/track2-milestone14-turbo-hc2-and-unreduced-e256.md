# Track 2 Milestone 14: Turbo HC2 (512-Bit Phase 1, 3-Cofactor Cyclic-5 & GFNI Bit-Slice Folding) + Unreduced `E256x4Acc`/`E256x4KAcc` + Zero-Copy Lane-Major Keccak-384

**Date:** 2026-11-28  
**Crate:** [`prototypes/keccak-warp-v1/`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/keccak-warp-v1/)  
**Hardware:** AMD Ryzen 9 9950X (16C / 32T Zen 5, AVX-512F/BW/VBMI/VPCLMULQDQ/GFNI, 48 KiB L1d, 1 MiB L2, 64 MiB L3) — **CPU-ONLY**  
**Verification:** `31/31` unit + negative tamper tests PASS (`cargo test --release --offline`, plus `KWARP_FORCE_SFOLD4=1` test), **`0` compiler warnings**, **ZERO projections** (every proof serialized via `.to_bytes()` and verified standalone from raw bytes!).

---

## 1. Executive Summary

Milestone 14 brings the best Zen-5 AVX-512 microarchitectural ideas from `TurboLeanVmProver` (`prototypes/leanvm-cpu-turbo`, read-only reference) into our **full 256-bit `E256 = GF(2^256)` + `Keccak-384` + standard 24-round Ethereum Keccak-$f[1600]$** CPU prover, breaking **`3,000+ sigs/s` CPU-ONLY at FULL 128-bit QROM** (`3,637.31 ms` / `3,079.2 sigs/s` for `11,200` `leanXMSS` signatures) and **`529.63 ms` (`2,643.4 sigs/s`) in `0.94 GiB` RAM** for `1,400` signatures!

All post-quantum & QROM soundness invariants remain **100% unchanged**:
- Strictly **standard 24-round Ethereum Keccak-$f[1600]$** everywhere (outer + wrap).
- Full **`E256 = GF(2^256)` + `Keccak-384`** everywhere (zero `E128` or Keccak-256 shortcuts).
- **`BEEP` (`ePrint 2026/2930`) `m = 2` OOD over `E256`** + BCIKS20 2-word CA at proven Johnson bound (`fold_grind_bits = 0`, `batch_grind_bits = 0`, `query_grind_bits = 20`, ZERO MCA assumption).
- Strict **Lean 4 union-bound `+1` L0 query margin** (`WarpLean/CapacityMCA.lean::warp_then_wrap_shared_ro_qrom`) on BOTH outer and wrap proofs in wrapped modes.
- Distributed **`WARP-8`** preserved 100% intact (`31/31` tests PASS).

---

## 2. Clean CPU Benchmark Results (Ryzen 9 9950X, 32T, ZERO Projections)

### 2.1 Milestone 13 vs Milestone 14 Comparison (128-bit QROM & 100-bit QROM)

| Mode (`KWARP_MODE`) | Security | M13 Prove | **M14 Prove** | Speedup | **M14 Throughput** | Verify | Proof Size | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`direct_1400_r2_128`** (`1,400` sigs) | **128b QROM** | `588.34 ms` | **`529.63 ms`** | **`-58.7 ms` (`1.11×`)** | **`2,643.4 sigs/s`** | `10.34 ms` | `766.83 KiB` | **`0.94 GiB`** |
| **`direct_11200_r2_128` (`STORE_CW=1`)** | **128b QROM** | `3,865.94 ms` | **`3,637.31 ms`** | **`-228.6 ms` (`1.06×`)** | **`3,079.2 sigs/s`** | `31.86 ms` | `1,000.06 KiB` | `6.21 GiB` |
| **`direct_11200_r2_128` (`NOSTORE`)** | **128b QROM** | `4,057.67 ms` | **`3,812.25 ms`** | **`-245.4 ms` (`1.06×`)** | **`2,937.9 sigs/s`** | `31.73 ms` | `1,000.06 KiB` | **`4.21 GiB`** |
| **`direct_11200_r2_128` (`NOSTORE`, `K=12`)** | **128b QROM** | `4,145.67 ms` | **`3,877.43 ms`** | **`-268.2 ms` (`1.07×`)** | **`2,888.5 sigs/s`** | `31.61 ms` | `1,000.06 KiB` | **`3.43 GiB`** |
| **`direct_11200_r2_100` (`STORE_CW=1`)** | **100b QROM** | — | **`3,681.55 ms`** | — | **`3,042.2 sigs/s`** | `30.27 ms` | **`788.00 KiB`** | `6.21 GiB` |
| **`direct_11200_r2k6_wrap_128`** (`+1` Q) | **128b QROM** | `~4,600 ms` | **`4,302.64 ms`** | **`~-300 ms`** | **`2,603.1 sigs/s`** | `33.97 ms` | **`974.58 KiB`** | **`4.22 GiB`** |
| **`direct_11200_r4_wrap_128`** (`+1` Q) | **128b QROM** | — | **`4,967.54 ms`** | — | **`2,254.6 sigs/s`** | `32.35 ms` | **`738.64 KiB`** | **`4.58 GiB`** |
| *EF `leanVM` live on this 9950X (`1,400` sigs)* | *62b QROM* | *`740 ms`* | *`740 ms`* | — | *`1,892 sigs/s`* | *`—`* | *`—`* | *`3.31 GiB`* |
| *EF `leanVM` live on this 9950X (`11,200` sigs)* | *62b QROM* | *`6,359 ms`* | *`6,359 ms`* | — | *`1,761.3 sigs/s`* | *`14.70 ms`* | *`276.9 KiB`* | *`3.31 GiB`* |

**Highlights vs EF `leanVM` live on this exact Ryzen 9 9950X:**
- At **`1,400` sigs**: **`1.40×` faster** (`529.6 ms` vs `740 ms`) and **`3.52×` less RAM** (`0.94 GiB` vs `3.31 GiB`) at **2× the post-quantum QROM security** (`128b` vs `62b`)!
- At **`11,200` sigs (`STORE_CW=1`)**: **`1.75×` faster** (`3,637.3 ms` / `3,079.2 sigs/s` vs `6,359 ms` / `1,761.3 sigs/s`) at **full 128-bit QROM**!
- At **`11,200` sigs (`NOSTORE + K=12`)**: **`1.64×` faster** (`3,877.4 ms` / `2,888.5 sigs/s`) in virtually the **same RAM** (`3.43 GiB` vs `3.31 GiB`) at **full 128-bit QROM**!
- **Sub-1 MiB PQ-Wrapped (`direct_11200_r2k6_wrap_128`):** **`4.30 s` (`2,603 sigs/s`)**, **`974.58 KiB`** (`89.1 B/sig`), `4.22 GiB` RAM!
- **Compact PQ-Wrapped (`direct_11200_r4_wrap_128`):** **`4.97 s` (`2,255 sigs/s`)**, **`738.64 KiB`** (`67.5 B/sig`), `4.58 GiB` RAM!

### 2.2 Exact Phase-by-Phase Breakdown (`direct_11200_r2_128`, 128-bit QROM)

| Stage | M13 (`STORE_CW`) | **M14 (`STORE_CW`)** | Delta | M13 (`NOSTORE`) | **M14 (`NOSTORE`)** | Delta |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Direct XMSS Witness | `59.1 ms` | **`57.5 ms`** | `-1.6 ms` | `~59 ms` | **`59.0 ms`** | `0 ms` |
| 2. Single Leaf Commit | `582.3 ms` | **`566.3 ms`** | **`-16.0 ms`** | `474.0 ms` | **`438.8 ms`** | **`-35.2 ms`** |
| 3. Keccak GKR + Wiring | `2,214.0 ms` | **`2,125.3 ms`** | **`-88.7 ms`** | `2,214.0 ms` | **`2,131.2 ms`** | **`-82.8 ms`** |
| 4. Combine Sumcheck | `0.0 ms` | **`0.0 ms`** | `0 ms` | `0.0 ms` | **`0.0 ms`** | `0 ms` |
| 5. K-L0 BEEP WHIR | `1,007.6 ms` | **`885.4 ms`** | **`-122.2 ms`** | `1,293.3 ms` | **`1,180.4 ms`** | **`-112.9 ms`** |
| **Total Prove** | **`3,865.9 ms`** | **`3,637.3 ms`** | **`-228.6 ms`** | **`4,057.7 ms`** | **`3,812.3 ms`** | **`-245.4 ms`** |

Inside Stage 3 (`Keccak GKR + Wiring`, `b = 21`) & Stage 5 (`K-L0 BEEP WHIR`):
- **`HC2 L1` Phase 3 Pass 0 (`p3_pass0`):** dropped from `~68 ms` -> **`42.2 ms`** (**`-38%`!**)
- **`HC2 L1` Phase 3 Tail (`p3_tail+pos`):** dropped from `~48 ms` -> **`33.7 ms`** (**`-30%`!**)
- **`fold_perm_bits_mid_and_out` + `fold_pack_bits_1024` (AVX-512 GFNI):** dropped from `~132 ms` -> **`~73 ms`** (**`-59 ms` at `b=21`**, and `39.4 ms` -> **`15.4 ms`** at `b=18`!)
- **`COMMIT-NOSTORE` Leaf Hash (`hash_leaf_384_x8_from_lanes_k`):** **`71.4–72.2 ms`** for `2,097,152` 512-byte leaves = **`145M` Keccak-$f[1600]$/s**!
- **`WHIR L0` `rs_wlow` (`474` queries, `E256x4KAcc`):** dropped from `56.4 ms` -> **`36.6–37.2 ms`** (**`-35%`!**)
- **`WHIR L0` `mat_r23` (`E256x4Acc`/`KAcc` + vectorized `DirectL0WeightEval`):** dropped from `~128 ms` -> **`94.7–99.5 ms`** (**`-25%`!**)
- **`WHIR L0` `commit` (`reshape_lsb_lanes` sequential pass):** dropped from `~88 ms` -> **`68.1–74.3 ms`**!

---

## 3. Key Optimizations Implemented

### Pillar 1: Unreduced AVX-512 `E256` Accumulators & `#[repr(C)]` (`src/field.rs`)
- **`E256x4Acc`** ([field.rs](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/keccak-warp-v1/src/field.rs)): Unreduced 4-way AVX-512 `E256 * E256` Karatsuba accumulator holding 6 `__m512i` registers `(p0_lo, p0_hi, p1_lo, p1_hi, pm_lo, pm_hi)`, deferring ALL `GF(2^64)` reductions, `times_x`, and `times_y` until `.finish()` / `.hsum()`.
- **`E256x4KAcc`** ([field.rs](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/keccak-warp-v1/src/field.rs)): Unreduced 4-way AVX-512 `E256 * [K; 4]` accumulator holding 4 `__m512i` registers — ONLY 4 `vpclmulqdq` + 4 XORs per step with ZERO in-loop `GF(2^64)` reductions!
- **`E256::sqrt_fast()`** ([field.rs](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/keccak-warp-v1/src/field.rs)): `OnceLock` 32-byte LUT (`~15 ns` vs `~1,000 ns` for 127 squarings).
- **`K::times_x()`** ([field.rs](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/keccak-warp-v1/src/field.rs)): Branchless 2-cycle `(v << 1) ^ (((v as i64) >> 63) & 0x1b)` replacing `clmul + reduce` for `* K::X` in L0 WHIR & Wiring Round 0.
- **`#[repr(C)]`** on `E128` and `E256`, enabling zero-copy `_mm256_loadu_si256` / `_mm256_storeu_si256` inside `apply_gfni_32x32_64`.
- All new primitives verified bit-exact against scalar in `field::tests::e256x4_avx512_vpclmulqdq_matches_scalar_bit_exact`.

### Pillar 2: Turbo Hashcaster-2 `E256` GKR & GFNI Bit-Slice Folding (`src/keccak_gkr_hc2.rs`, `src/keccak_gkr.rs`)
- **Phase 1 (`ProductSums256`):** Upgraded from 256-bit AVX2 to **512-bit AVX-512 paired staging (`P1_POINT_PAIRS = 3`, `P1_STAGED_ZMM = 24`, `P1_EVAL_PAIR`, `P1_ONES_PAIR`, `P1_SLOT` paired layout)**, fused Phase 2 + Phase 3 per-`pair` (`12.8 KiB` row fits 100% in L1d for both `lo`/`hi` 16-ZMM passes, eliminating the `48 KiB` `s.acc` L1d-thrashing buffer completely!), and unreduced `E256x4Acc` accumulation across blocks.
- **Phase 3 (`RoundE256` + `RowMaps256` + `fold_row_4`):**
  - `RoundE256::new`: Montgomery batch inversion (`1` `E256::inv()` across 320 rows instead of `320`) + `E256::sqrt_fast()` + precomputed `tlin4` + sparse `nz_chunks` for `L0 seg=1` (skips 92% zero chunks!).
  - `RowMaps256::build_two_rows_scaled`: Fuses Cyclic-5 `alpha4` scaling directly in registers before storing, eliminating the separate `204.8 KiB` `scale_row_in_place` read+write pass per quad!
  - `RoundE256::quad_sums` & `pair_sums`: **3-cofactor Cyclic-5** (`30` vs `40` muls/slice = `-25%`!) + **`E256x4Acc`** (`8` reductions per quad instead of `3,200`!) tiled per Keccak row (`40 KiB` L1d-hot) via 2-accumulator `#[inline(never)]` helpers (`acc_cyclic_fq`, `acc_cyclic_q02_q0123`, `12` ZMMs -> **ZERO register spills!**).
  - `fold_row_4`: Uses `E256x4Acc` (1 reduction instead of 3 per chunk!).
- **AVX-512 `GFNI` Bit-Slice Folding (`fold_perm_bits_mid_and_out` & `fold_pack_bits_1024` in `src/keccak_gkr.rs`):** Replaced the `64 KiB` L2 M4RI-8 LUT with a `2 KiB` L1d `8 × 32` GFNI matrix kernel (`build_gfni_eq64_mats` + `accum_transposed_gfni`) and right-sized chunking, cutting GKR pre/post-folding by **`-59 ms`** at `b = 21` and **`-24 ms`** at `b = 18`!
- **Direct XMSS Wiring Zerocheck (`src/keccak_gkr.rs`):** Upgraded Round 0 (`E256x4KAcc` + `K::times_x`) and Rounds `1..b_tot` (`E256x4Acc`).
- **Microarchitectural lesson verified:** In `skip_gfni_256` (`p2`), 9× force-inlining `extend8_9` overflowed Zen 5's uop cache and `#[inline(never)]` spilled `2.3 KiB` arrays across 8.8M calls (`48–52 ms`), whereas keeping the compact `for k in 0..9` loop stayed 100% uop-cache-resident (`33.5–39.6 ms`).

### Pillar 3: Zero-Spill Unreduced K-L0 BEEP WHIR & Vectorized `DirectL0WeightEval` (`src/whir_decider.rs`, `src/keccak_gkr.rs`)
- **`DirectL0WeightEval::build_dense_row`:** Packed all 12 scalar shift + wiring `E256` multiplies into 3 `E256x4::mul`s (`6.4×` faster), used `E256x4Acc` for slot scaling (halving reductions), and eliminated `to_le_bytes`/`from_le_bytes` copies inside `apply_gfni_32x32_64`.
- **Zero-Spill `p_quad` Helpers (`whir_decider.rs`):**
  - `stream_linear_r01_from_k`: Split 8 `E256x4KAcc`s (`32` ZMMs -> spilled!) into two `#[inline(never)]` 4-acc helpers (`accum_pquad_k_16_lo4`, `accum_pquad_k_16_hi4`, `16` ZMMs each -> ZERO spills!) + branchless `K::times_x()`.
  - `stream_linear_r23_from_k`, `materialize_and_pquad_linear_r23_from_k`, `run_linear_fold_rounds_e256`: Split 8 `E256x4Acc`s (`48` ZMMs -> spilled!) into four `#[inline(never)]` 2-acc helpers (`accum_pquad_ee_16_p01/p23/p45/p67`, `12` ZMMs each -> ZERO spills!).
  - `materialize_linear_after_stream` & `fold_4to1_inplace_e256` & `fold_4to1_and_pquad_linear_e256` & `dot_e256_par` & `dot_e256_k_seq`: Upgraded to `E256x4Acc` / `E256x4KAcc` (`4–16×` fewer reductions).
- **`rs_wlow` & `frs_wlow`:** Upgraded the `nq`-query (`474` queries at L0!) loop to `E256x4KAcc` (**1 reduction instead of 474 per 4 elements!**), cutting `rs_wlow` by **`-35%`** (`56.4 ms` -> `36.6 ms`)!
- **`reshape_lsb_lanes`:** Replaced the `16`-way strided read of `low` and `w_low` (`1.0 GiB` DRAM read!) with ONE sequential parallel pass over `src`.

### Pillar 4: Zero-Copy Lane-Major AVX-512 Keccak-384 Leaf Hashing (`src/keccak384.rs`, `src/warp.rs`)
- **`hash_leaf_384_x8_from_lanes_k`** ([keccak384.rs](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/keccak-warp-v1/src/keccak384.rs)): Loads `_mm512_loadu_si512` directly from lane-major NTT output `enc[lane * lane_stride + col_base]` into Keccak state lanes `s[w]` with **ZERO byte copies and ZERO transposes**, verified bit-exact against `hash_leaf_384_x8_raw` across `lanes in [1, 4, 12, 13, 16, 32, 64]`.
- Applied in BOTH `commit_witness_rs_no_store` (eliminating `cw_grp` allocation and transpose completely -> **`71.4–72.2 ms` leaf hashing = `145M` Keccak-$f[1600]$/s!**) and `commit_witness_only_with_scratch` (`STORE_CW=1`, paired with AVX-512 non-temporal `stream_copy_u64` + `_mm_sfence()` for `codeword_cols`).
