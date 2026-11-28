# Track 2 Milestone 13: Direct-Spec BEEP Linear WHIR, Pair-Fused Sparse Additive NTT & Zero-`mmap` TLS Hashcaster-2 CPU Engine

**Date:** 2026-11-28  
**Scope:** [`prototypes/keccak-warp-v1/`](../prototypes/keccak-warp-v1/) (CPU-only, strictly standard 24-round Ethereum Keccak-$f[1600]$, full `E256 = GF(2^256)` + `Keccak-384`, ZERO MCA assumption via `BEEP` `m = 2` OOD, strict Lean 4 `+1` L0 query margin in wrapped mode).

---

## 1. Executive Summary

Milestone 13 pushes our Single-Commit Direct CPU prover on a single consumer **AMD Ryzen 9 9950X (16c/32t, AVX-512 + GFNI + VPCLMULQDQ)** to **break `< 3.9 s` (`2,897 sigs/s`)** for **`11,200` `leanXMSS` signatures** at **FULL 128-bit Post-Quantum QROM** (beating EF's live `leanVM` 62-bit tree benchmark by **`1.64×`** at more than **`2×`** the QROM security!), while simultaneously slashing **`1,400` signatures** down to **`588 ms` (`2,380 sigs/s`) in `0.94 GiB` Peak RAM** (`3.5×` less RAM and `1.26×` faster than EF's live `740 ms` / `3.31 GiB` single-leaf prover) and dropping **`11,200` sigs Peak RAM** down to **`4.21 GiB` default (`4.03–4.06 s`, `2,760–2,776 sigs/s`)** and **`3.43 GiB` ultra-low-RAM (`4.15 s`, `2,702 sigs/s`)**!

### Headline Improvements (M12 → M13, 128-bit QROM, Isolated Fresh Processes)

| Benchmark (`leanXMSS` sigs) | Security | M12 Prove | **M13 Prove** | Speedup vs M12 | **M13 Throughput** | **M13 Proof Size** | **M13 Verify** | M12 RAM → **M13 RAM** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Direct `1,400` Unwrapped (`r2`)** | **128b QROM** | 658–694 ms | **588.34 ms** | **-15%** | **2,379.6 sigs/s** | **766.83 KiB** | **9.92 ms** | 1.06 GiB → **0.94 GiB** |
| **Direct `11,200` Unwrapped (`r2`, `STORE_CW`)** | **128b QROM** | 4,807 ms | **3,865.94 ms** | **1.24× (-941 ms)** | **2,897.1 sigs/s** | **1,000.06 KiB** | **32.00 ms** | 6.99 GiB → **6.21 GiB** |
| **Direct `11,200` Unwrapped (`r2`, `NOSTORE`)** | **128b QROM** | 5,375 ms | **4,057.67 ms** | **1.32× (-1,317 ms)** | **2,760.2 sigs/s** | **1,000.06 KiB** | **31.70 ms** | 4.99 GiB → **4.21 GiB** |
| **Direct `11,200` Unwrapped (`r2`, `K=12`)** | **128b QROM** | — | **4,145.67 ms** | — | **2,701.6 sigs/s** | **1,000.94 KiB** | **31.91 ms** | **3.43 GiB** |
| **Direct `11,200` PQ-Wrapped (`r2k6_wrap`)** | **128b QROM** | 5,321 ms | **4,552.89 ms** | **1.17× (-768 ms)** | **2,460.0 sigs/s** | **974.58 KiB** | **33.80 ms** | 4.98 GiB → **4.21 GiB** |
| **Direct `11,200` PQ-Wrapped (`r4_wrap`)** | **128b QROM** | 6,620 ms | **5,176.26 ms** | **1.28× (-1,444 ms)** | **2,163.7 sigs/s** | **740.15 KiB** | **31.72 ms** | 4.99 GiB → **4.58 GiB** |
| **EF `leanVM` LIVE (ref, 9950X)** | *62b QROM* | *6,359 ms* | *6,359 ms* | *1.00×* | *1,761.3 sigs/s* | *276.9 KiB* | *14.70 ms* | *3.31 GiB* |

---

## 2. Core Engineering & Cryptographic Breakthroughs in Milestone 13

### 2.1 Zero-`combine_sc` Direct-Spec BEEP Pure Multilinear WHIR (`src/whir_decider.rs`, `src/e2e.rs`, `src/keccak_gkr.rs`)

In Milestone 12, Direct mode ran a full 27-round `combine_sc` sumcheck (`~707 ms` at `11,200` sigs, `~93 ms` at `1,400` sigs, plus `1.7 KiB` proof overhead) to reduce the structured `BatchedWeightSpec` claim $\sum_{u \in \{0,1\}^{\mu}} W_{\text{spec}}(u) \cdot Q(u) = T$ to a single point claim $(r_{\text{claim}}, v_{\text{claim}})$ before starting WHIR.

In Milestone 13, we **eliminate `combine_sc` completely (`0.00 ms`, `0 B` in proof!)** by feeding `BatchedWeightSpec` **directly into WHIR Level 0** via **`cfg.linear_fold = true`** (pure multilinear folding):

1. **Exact PQ/QROM Soundness (ZERO MCA Assumption):**
   - Instead of affine folding $P' = P_{\text{odd}} + (\alpha + \beta X) P_{\text{even}}$ (which required 31 cross-dot products and 48 `times_x_novel` evaluations per 4 lanes during Direct-Spec L0 streaming), Direct WHIR uses **pure multilinear folding** $P' = (1 + \alpha) P_{\text{even}} + \alpha P_{\text{odd}}$.
   - Each folding step reduces a pair of codewords $(P_0, P_1) \mapsto (1 + \alpha) P_0 + \alpha P_1$ over **`E256 = GF(2^256)`**. By **BCIKS20 Theorem 1.6** (2-word Correlated Agreement at the Johnson bound $\theta = 1 - \sqrt{\rho}$) composed with **`BEEP` (`ePrint 2026/2930`) `m = 2` OOD sampling over `E256`**, proximity up to the Johnson bound holds **without any Mutual Correlated Agreement (MCA) assumption**, with $O(2^{-255})$ round-by-round algebraic soundness error.
   - Because pure multilinear folding introduces zero degree overflow, `lvl.high` is empty (`0 B`), each `FoldRoundMsg` drops from `128 B` to `64 B` (`Deg2Msg`), and `final_level.folded` has exact length $2^{\mu_{\text{final}}}$.
   - Direct proof headers are cleanly version-bumped to `KDIR02\0\0` (unwrapped) and `KDRW02\0\0` (PQ-wrapped). Distributed `WARP-8` and `merkle_wrap` keep `linear_fold = false` untouched (`31/31` tests PASS).

2. **Streaming Direct-Spec L0 Weight Evaluator & 2-Round Biquadratic Fusion:**
   - Added `DirectL0WeightEval` (`BatchedWeightSpec::build_direct_l0_eval(k0)`) with zero-allocation `build_dense_row(t, &mut row)` and lane-bucketed `pub_deltas_by_lane`.
   - Pre-scales `cm`, `co`, `ce`, `w_wire` once, fuses `cm * eq_mid_s + co * eq_out_s` whenever `p_mid[..b] == p_out[..b]` (always true in Keccak GKR), and skips allocating/computing the duplicate `64 MiB` `eq_out_p` table in `BatchedWeightSpec::build_shared_tables`.
   - For `k0 = 6` (`64` lanes):
     - **Pass 0 (`stream_linear_r01_from_k`):** `0 B` RAM, 8 `E256x4::mul_k4` ops per 4 lanes → derives `alphas[0..2]` via 2-round `p_quad[3][3]`.
     - **Pass 1 (`stream_linear_r23_from_k`):** `0 B` RAM, normalizes `w_c2[0..4]` by `w_c2[0]` (`-25%` `E256x4` & `mul_k4` muls!) → derives `alphas[2..4]`.
     - **Pass 2 (`materialize_linear_after_stream`):** materializes only `4` lanes (`512 MiB` at `b = 21`, `64 MiB` at `b = 18`) with sequential L1d-friendly 2-stream writes.
     - **Pass 3 (`run_linear_fold_rounds_e256`):** upgraded to **2-round `p_quad[3][3]` + zero-allocation in-place `4 → 1` folding (`fold_4to1_inplace_e256`)** across L0's final 2 rounds and all `L1..L_last` levels.
   - For `k0 = 4` (`r4_wrap`): uses 2-pass `stream_linear_r01_from_k` + fused `materialize_and_pquad_linear_r23_from_k` + in-place `fold_4to1_inplace_e256`.
   - **Verifier:** `verify_whir_decider_spec` accepts any $O(b)$ verifier weight oracle `eval_w_init(&r_msb)` where `r_msb` reverses the LSB-first WHIR challenge order `[rev(point[..k0]), rev(point[k0..])]`, preserving exact equivalence with `BatchedWeightSpec::eval_all_at`.

### 2.2 Pair-Fused 5-Level L1d Additive NTT & Pruned Sparse Subtree NTT (`src/ntt.rs`, `src/warp.rs`)

- **5-Level L1d-Fused Pair-Coset NTT (`fused_copy_top_levels_k_pair`, `encode_rs_k_coset_fused`):**
  - Fuses the initial coset copy (`butterfly_k_copy`, computing BOTH `hc_lo = 2c` and `hc_hi = 2c + 1` from a single `VPCLMULQDQ` multiply!) together with the top $d \in [1, 4]$ butterfly levels above `L2_LOG = 16` inside `2 × 8 KiB = 16 KiB` L1d tiles, then finishes L2/L1 blocks cache-blocked.
  - Halves witness DRAM reads (`4 GiB → 2 GiB`) and cuts `COMMIT-NOSTORE` & `COMMIT (STORE_CW)` NTT time from **`461.6 ms → 304–308 ms` (`-155 ms`)** at `11,200` sigs!
- **Pruned Sparse Subtree Pair-Coset NTT (`encode_rs_k_coset_sparse`, `forward_k_sparse_rec`, `butterfly_k_lo_only`, `butterfly_k_hi_only`):**
  - During `NOSTORE` L0 opening (`open_rs_k_leaves_streaming`), evaluates only queried `(lo, hi)` subtrees with AVX-512 one-sided butterflies whenever only one half contains queries, cutting `NOSTORE` `[whir L0] ood+open` from **`539 ms → 322 ms` (`-217 ms`)** without storing the `2–4 GiB` codeword table.
  - Verified bit-exact against full `encode_rs_k` by unit test `ntt::tests::fused_and_sparse_half_coset_ntt_match_full_encode_bit_exact`.

### 2.3 Zero-`mmap` Thread-Local Scratch & Tuned Checkpointed `BlockWitness` in Hashcaster-2 (`src/keccak_gkr_hc2.rs`, `src/keccak_gkr.rs`)

- **Zero-`mmap` Thread-Local Buffers (`TLS_ADV`, `TLS_LOCAL4`, `TLS_SKIP`):**
  - Profiling revealed that `AdvanceScratch::new()` (`205 KiB`) and `local4` (`205 KiB`) exceeded glibc's `128 KiB` `mmap` threshold, triggering `> 2,500` concurrent `mmap`/`munmap` syscalls with kernel `mmap_lock` contention across all 12 GKR layers.
  - Caching `AdvanceScratch`, `local4`, and `SkipScratch256` in per-worker `thread_local!` cells slashed **`12_layers` from `2,025 ms → 1,803 ms` (`-222 ms`!)** with zero behavior change.
- **Checkpointed `BlockWitness` Defaults:**
  - `ckpt_k = 6` default for `b >= 18` (`200 MiB` at `1,400` sigs → **`0.94 GiB` Peak RSS**; `1.56 GiB` at `11,200` sigs → **`4.21 GiB` Peak RSS**, faster than M12's `K = 4` because of lower DRAM write volume during `bw_build`).
  - Added `KWARP_CKPT_K=12` support (`780 MiB` `BlockWitness` at `11,200` sigs → **`3.43 GiB` Peak RSS** at **`4.15 s` / `2,702 sigs/s`**!).
- **AVX2 M4RI-8 `accum_transposed_m4ri8` & 1-Pass `fold_pack_bits_1024`:**
  - Upgraded bit-slice accumulation to `_mm256_xor_si256`, tightened Rayon chunking to `<= num_threads` tasks, and skipped zero slots in reduction.

---

## 3. Complete Isolated Milestone 13 Benchmark Tables (Ryzen 9 9950X, 32 Threads)

Every row below is an **isolated fresh-process run** of `./target/release/e2e_xmss` with full 20-bit PoW grinding, exact `.to_bytes().len()`, standalone verification from raw proof bytes, and OS-reported `VmHWM` Peak RSS (ZERO projections!).

### 3.1 `1,400` `leanXMSS` Signatures (`b = 18, mu = 24`, `260,400` Keccak-$f[1600]$ perms)

| Mode (`KWARP_MODE`) | Security | Prove Time | Throughput | Proof Size | Verify Time (Perms) | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `direct_1400_r2_100` (Unwrapped, `k0=6`) | **100b QROM** | **591.78 ms** | **2,365.8 sigs/s** | **606.82 KiB** (621,386 B) | **8.55 ms** (10,647) | **0.94 GiB** |
| `direct_1400_r2_128` (Unwrapped, `k0=6`) | **128b QROM** | **588.34 ms** | **2,379.6 sigs/s** | **766.83 KiB** (785,234 B) | **9.92 ms** (13,186) | **0.94 GiB** |
| `direct_1400_r4_wrap_100` (PQ-Wrap, `+1 Q`) | **100b QROM** | **1,003.30 ms** | **1,395.4 sigs/s** | **538.48 KiB** (551,406 B) | **9.75 ms** (8,653) | **1.50 GiB** |
| `direct_1400_r4_wrap_128` (PQ-Wrap, `+1 Q`) | **128b QROM** | **1,008.26 ms** | **1,388.5 sigs/s** | **671.07 KiB** (687,178 B) | **10.87 ms** (10,559) | **1.50 GiB** |
| *EF `leanVM` LIVE single-leaf (9950X)* | *62b QROM* | *740.0 ms* | *1,891.9 sigs/s* | *~277 KiB* | *~14.7 ms* | *3.31 GiB* |

### 3.2 `11,200` `leanXMSS` Signatures (`b = 21, mu = 27`, `2,083,200` Keccak-$f[1600]$ perms)

| Mode (`KWARP_MODE` / Flags) | Security | Prove Time | Throughput | Proof Size | Verify Time (Perms) | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`direct_11200_r2_128` (`KWARP_STORE_CW=1`)** | **128b QROM** | **3,865.94 ms** | **2,897.1 sigs/s** | **1,000.06 KiB** (1,024,062 B) | **32.00 ms** (23,522) | **6.21 GiB** |
| **`direct_11200_r2_100` (`KWARP_STORE_CW=1`)** | **100b QROM** | **3,879.23 ms** | **2,887.2 sigs/s** | **787.15 KiB** (806,046 B) | **30.36 ms** (20,015) | **6.21 GiB** |
| **`direct_11200_r2_100` (Default `NOSTORE`)** | **100b QROM** | **4,034.74 ms** | **2,775.9 sigs/s** | **788.00 KiB** (806,910 B) | **30.18 ms** (20,033) | **4.21 GiB** |
| **`direct_11200_r2_128` (Default `NOSTORE`)** | **128b QROM** | **4,057.67 ms** | **2,760.2 sigs/s** | **1,000.06 KiB** (1,024,062 B) | **31.70 ms** (23,522) | **4.21 GiB** |
| **`direct_11200_r2_128` (`KWARP_CKPT_K=12`)** | **128b QROM** | **4,145.67 ms** | **2,701.6 sigs/s** | **1,000.94 KiB** (1,024,962 B) | **31.91 ms** (23,536) | **3.43 GiB** |
| **`direct_11200_r2k6_wrap_100` (PQ-Wrap, `+1 Q`)** | **100b QROM** | **4,543.13 ms** | **2,465.3 sigs/s** | **772.52 KiB** (791,058 B) | **32.73 ms** (17,758) | **4.21 GiB** |
| **`direct_11200_r2k6_wrap_128` (PQ-Wrap, `+1 Q`)** | **128b QROM** | **4,552.89 ms** | **2,460.0 sigs/s** | **974.58 KiB** (997,974 B) | **33.80 ms** (20,545) | **4.21 GiB** |
| **`direct_11200_r4_wrap_100` (PQ-Wrap, `+1 Q`)** | **100b QROM** | **5,153.84 ms** | **2,173.1 sigs/s** | **592.47 KiB** (606,690 B) | **31.88 ms** (15,314) | **4.58 GiB** |
| **`direct_11200_r4_wrap_128` (PQ-Wrap, `+1 Q`)** | **128b QROM** | **5,176.26 ms** | **2,163.7 sigs/s** | **740.15 KiB** (757,918 B) | **31.72 ms** (17,377) | **4.58 GiB** |
| **`direct_11200_r4c_wrap_100` (PQ-Wrap, `+1 Q`)** | **100b QROM** | **6,844.86 ms** | **1,636.3 sigs/s** | **547.97 KiB** (561,122 B) | **30.21 ms** (14,960) | **5.62 GiB** |
| **`direct_11200_r4c_wrap_128` (PQ-Wrap, `+1 Q`)** | **128b QROM** | **7,150.89 ms** | **1,566.2 sigs/s** | **745.34 KiB** (763,230 B) | **32.75 ms** (18,193) | **5.62 GiB** |
| *EF `leanVM` LIVE tree (9950X, 8×0.740+0.439s)* | *62b QROM* | *6,359.0 ms* | *1,761.3 sigs/s* | *276.9 KiB* | *14.70 ms* | *3.31 GiB* |

### 3.3 Stage-by-Stage Breakdown (`direct_11200_r2_128`, `128-bit QROM`)

| Prover Stage | M12 (`NOSTORE`) | M13 (`NOSTORE`, `4.21 GiB`) | M13 (`STORE_CW`, `6.21 GiB`) | Delta (M12 → M13 `STORE_CW`) |
| :--- | :---: | :---: | :---: | :---: |
| 1. Direct XMSS Witness | 64.5 ms | 61.9 ms | 59.1 ms | -5.4 ms |
| 2. Single Leaf Commit | 623.8 ms | **474.0 ms** | 582.3 ms | -41.5 ms (`NOSTORE`: -149.8 ms) |
| 3. Keccak GKR + Wiring | 2,663.6 ms | **2,225.5 ms** | **2,214.0 ms** | **-449.6 ms** |
| 4. Combine Sumcheck | 707.2 ms | **0.0 ms** | **0.0 ms** | **-707.2 ms (ELIMINATED!)** |
| 5. K-L0 BEEP WHIR | 1,313.2 ms | **1,293.3 ms** | **1,007.6 ms** | **-305.6 ms** |
| 6. Proof Serialize | 0.2 ms | 0.2 ms | 0.2 ms | — |
| **TOTAL** | **5,375.3 ms** | **4,057.7 ms** | **3,865.9 ms** | **-1,509.4 ms (1.39× faster!)** |

---

## 4. PQ / QROM Invariants Verification & Reproducibility

All hard cryptographic invariants remain 100% preserved:
- Strictly **standard 24-round Ethereum Keccak-$f[1600]$** everywhere (outer + wrap).
- Full **`E256 = GF(2^256)` + `Keccak-384`** everywhere (zero `E128` or Keccak-256 shortcuts).
- **`BEEP` (`ePrint 2026/2930`) `m = 2` OOD over `E256`** + BCIKS20 2-word CA at Johnson bound (ZERO MCA assumption, `fold_grind_bits = 0`, `batch_grind_bits = 0`, `query_grind_bits = 20`).
- Strict Lean 4 **`+1` L0 query union-bound margin (`extra_queries = 1`)** on BOTH outer and wrap proofs in wrapped mode (`WarpLean/CapacityMCA.lean::warp_then_wrap_shared_ro_qrom`).
- Distributed `WARP-8` preserved 100% intact.

### Exact Verification Commands

```bash
cd /home/unbalancedparen/projects/lambda-leanvm/prototypes/keccak-warp-v1

# 1. Full unit + integration + tamper test suite (31/31 PASS, 0 warnings)
RUSTFLAGS="-C target-cpu=native" cargo test --release --offline

# 2. Verify alternate s_fold=4 low-RAM Direct-Spec L0 path across all 5 L0 modes
KWARP_FORCE_SFOLD4=1 RUSTFLAGS="-C target-cpu=native" cargo test --release --offline e2e_single_commit_direct

# 3. Build benchmark binary and run flagship isolated benchmarks
RUSTFLAGS="-C target-cpu=native" cargo build --release --bin e2e_xmss --offline
KWARP_MODE=direct_1400_r2_128 ./target/release/e2e_xmss
KWARP_MODE=direct_11200_r2_128 ./target/release/e2e_xmss
KWARP_STORE_CW=1 KWARP_MODE=direct_11200_r2_128 ./target/release/e2e_xmss
KWARP_CKPT_K=12 KWARP_MODE=direct_11200_r2_128 ./target/release/e2e_xmss
KWARP_MODE=direct_11200_r2k6_wrap_128 ./target/release/e2e_xmss
KWARP_MODE=direct_11200_r4_wrap_128 ./target/release/e2e_xmss
```
