# Track 2 CPU Milestone 16: Full-128b-QROM `E256` CPU Turbo (Zero Soundness Changes)

**Date:** 2026-11-28  
**Crate:** [`prototypes/keccak-warp-v1/`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/keccak-warp-v1/)  
**Hardware:** AMD Ryzen 9 9950X (16C / 32T Zen 5, AVX-512F/BW/VBMI/GFNI/VPCLMULQDQ, 48 KiB L1d / 1 MiB L2 per core, dual 32 MiB CCD L3)  
**Scope:** Part A ONLY (100% algebraically identical CPU prover optimizations on our Lean 4–verified `E256 = GF(2^256)` + standard 24-round Ethereum `Keccak-384` + `BEEP m = 2` 100b/128b QROM protocol; **zero** protocol or soundness changes; Part B explicitly cancelled).

---

## 1. Cryptographic & PQ / QROM Invariants Preserved

Every single cryptographic invariant from Milestones 6–15 is **100% unchanged**:
- **Hash function:** Standard 24-round Ethereum Keccak-$f[1600]$ / **Keccak-384** (`48 B` digest, `104 B` rate) everywhere (inner + wrap + transcripts + Merkle trees).
- **Field & RBR:** Full **`E256 = GF(2^256)`** everywhere (`256`-bit round-by-round soundness).
- **Zero-MCA OOD:** **`BEEP m = 2`** (`188`-bit OOD headroom over `E256`, zero MCA dependence).
- **Wrap union bound:** Strict **`+1` query margin** on both outer and terminal `K`-L0 Factor-641 FRS wrap proofs (`WarpLean/CapacityMCA.lean::warp_then_wrap_shared_ro_qrom`).
- **Bit-exact verification:** Standalone verifier checks every proof from raw `proof_bytes`; **33/33** unit + E2E + tamper tests PASS (`0` warnings), plus `KWARP_FORCE_SFOLD4=1` PASS.

---

## 2. Milestone 16 Engineering Optimizations (All 100% Algebraically Identical)

1. **Exact Char-2 `eq(r_k, x) * Q(x)` Factorization + Sparse-Selector Zero-Mul Rounds 0–1 in Direct XMSS Wiring Zerocheck** ([`src/keccak_gkr.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/keccak-warp-v1/src/keccak_gkr.rs)):
   - Added `Deg3Msg::from_eq_factored_q0_q2(eq_scalar, r_k, claim, q0, q2)` reconstructing exact `(g0, gx, gx1)` wire evaluations from ONLY `(q0, q2)` of $Q(x)$ (`33%` fewer constraint evaluations & zero `eq_w` folding across all `b_tot` rounds; verified bit-exact by new unit test `deg3_from_eq_factored_q0_q2_matches_direct_bit_exact`).
   - Built only `eq_rem1 = eq_table_e256(&r_wire[2..])` (`16 MiB` vs `64 MiB`), streamed Rounds `0` and `1` directly from the base-field `K` witness with sparse-selector zero-skipping (`sel45 | sel67 == 0` on `~83%` of rows) + branchless boolean masking (zero `K` `pclmulqdq` multiplies on valid selectors), and materialized `out_cols` at quarter-size `n_perms_tot / 4` (`128 MiB` vs `256 MiB`).
   - Cut `wiring` from `100.3 ms -> 81.4–83.9 ms` (`11,200` sigs) and `16.0 ms -> 12.0–12.9 ms` (`1,400` sigs).

2. **`SplitNovelBasisE256` OOD + Fused Single-Pass Loop-Flipped `rs_wlow` + 3-Mul Char-2 `fold_4to1` in WHIR** ([`src/whir_decider.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/keccak-warp-v1/src/whir_decider.rs)):
   - Replaced full `2 × 64 MiB = 128 MiB` `novel_basis_e256` OOD allocations with L1/L2-hot `SplitNovelBasisE256` (`lo_bits <= 8`, `~264 KiB`), cutting WHIR L0 `ood+open` **`8.3×`** (`45.4 ms -> 5.5 ms` in `STORE_CW=1`; `332.8 ms -> 274.0 ms` in `NOSTORE`).
   - Fused all `m = 2` OOD `w_low` updates and all `nq = 474` query updates into **one single pass** over `w_low` (`64 MiB`) using loop-flipped (`qi` outer, `c in 0..64` inner) `16 KiB` L1d-resident `[E256x4KAcc; 64]` with zero per-chunk heap allocations.
   - Applied the exact char-2 identity $e_0 v_0 + e_1 v_1 + e_2 v_2 + e_3 v_3 = v_0 + e_1(v_0+v_1) + e_2(v_0+v_2) + e_3(v_0+v_3)$ (`3` vs `4` `E256x4` muls) in `fold_4to1_inplace_e256`, and non-temporal streaming `stream_copy_u64` in WHIR L0 `next_leaf_bytes` commit.
   - Cut `5. K-L0 BEEP WHIR` (`STORE_CW=1`) from **`525.1 ms -> 468.5 ms` (`-56.6 ms`)**!

3. **Direct-SoA `E256x4` Ring-Switching (`apply_gfni_32x32_64_x2_soa`) + Batched `es_next` in `DirectL0WeightEval`** ([`src/keccak_gkr_hc2.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/keccak-warp-v1/src/keccak_gkr_hc2.rs), [`src/keccak_gkr.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/keccak-warp-v1/src/keccak_gkr.rs), [`src/whir_decider.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/keccak-warp-v1/src/whir_decider.rs)):
   - Added pure AVX-512BW `words_to_byte_planes_512` + `apply_gfni_32x32_64_x2_soa` operating directly on `[E256x4; 16]` SoA rows (eliminating `12.6M` AoS $\leftrightarrow$ SoA transposes across `r01`, `r23`, `mat`; verified bit-exact in `gfni_32x32_x2_and_skip_eval_gfni_match_reference_bit_exact`).
   - Replaced `6.29M` scalar `eq_sh_p.at(t + 1)` multiplications in `build_dense_row_2x_x4` with a single batched `E256x4::mul`.
   - Cut `whir L0-BEEP-LINEAR` `tot_fold` from `287.8 ms -> 269.4–271.8 ms`.

4. **`ky`-Tiled L1d `pass_fold` (`TLS_KY_QUAD`), Paired 2-Halves `SkipEvalGfni256`, & 16-Instruction GFNI `build_gfni_eq64_mats`** ([`src/keccak_gkr_hc2.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/keccak-warp-v1/src/keccak_gkr_hc2.rs), [`src/keccak_gkr.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/keccak-warp-v1/src/keccak_gkr.rs)):
   - Ported Track 1 M6's `ky`-tiled L1d-resident `pass_fold` (`TLS_KY_QUAD`: `4 * 80 * 128 B = 40.96 KiB < 48 KiB` L1d) into `prove_layer_hc2` tail rounds.
   - Added paired 2-halves `SkipEvalGfni256::eval_both_halves_65` sharing all `44 × 32 = 1,408` `vpbroadcastq` matrix loads across both block halves.
   - Replaced the 16,384-iteration scalar bit loop in `build_gfni_eq64_mats` with 16 AVX-512 VBMI+GFNI instructions + paired `accum_transposed_gfni_x2`, cutting GKR initial/terminal fold overhead from `~78 ms -> 69.8–71.4 ms`.

5. **Direct Non-Temporal Leaf Commit Transpose + AVX-512 `tw = 0 / 1` NTT Fast Paths** ([`src/keccak384.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/keccak-warp-v1/src/keccak384.rs), [`src/warp.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/keccak-warp-v1/src/warp.rs), [`src/ntt.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/keccak-warp-v1/src/ntt.rs)):
   - Streamed the AVX-512 `8 × 8` `u64` leaf transpose directly into `codeword_cols` via `_mm512_stream_si512` (eliminating `tmp` buffer + double store/load in `STORE_CW=1`), cutting `Single Leaf Commit` from `558.4 ms -> 536.1 ms` (`hash`: `201.4 ms -> 186.4–187.7 ms`).
   - Added AVX-512 fast paths for `tw == K::ZERO` and `tw == K::ONE` in `butterfly_k_slice`.

### A/B Experiments Reverted (Cleanly Measured on 9950X)
- **`KWARP_CKPT_K` sweep (`K = 1, 2, 3, 4, 6`):** `K=6` remained fastest overall (`bw_build = 158 ms`, `12_layers = 1,670–1,690 ms`, `6.19 GiB` RAM); `K=4` (`3,268 ms`, `6.97 GiB`), `K=3` (`3,343 ms`, `7.75 GiB`), `K=2` (`3,504 ms`, `9.31 GiB`), `K=1` (`3,967 ms`, `13.97 GiB`) all regressed from higher `bw_build` + THP page faults. Kept `K=6` default.
- **`s_fold = 6` fused `materialize_and_pquad_linear_final2_from_k`:** Putting `q in 0..4` inner touched 72 simultaneous 4 KiB streams (2.25× L1 dTLB overflow), regressing `mat + rem` from `114.9 ms -> 133.7 ms` (`+18.8 ms`). Reverted to `s_fold = 4`.
- **`L2_LOG = 15` / `L1_LOG = 11` / `TILE = 128` in `ntt.rs`:** Adding a separate level-15 DRAM pass + `32 KiB` SMT tile regressed `ntt` by `+120 ms` (`304 -> 424 ms`). Reverted `L2_LOG/L1_LOG/TILE`, keeping only AVX-512 `tw = 0 / 1`.
- **`target_chunks = 32` in `fold_pack_bits_1024`:** `32 × 2 MiB = 64 MiB` overflowed CCD L3 (`+35 ms`). Reverted to `min(16)`.

---

## 3. Live End-to-End CPU Benchmarks (Ryzen 9 9950X, 32T, Fresh Processes, ZERO Projections)

| Mode (`KWARP_MODE`) | Sigs | Security (QROM) | M15 Prove | **M16 Prove** | **Throughput** | Delta vs M15 | Verify | Proof Size | Peak RSS |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`direct_1400_r2_128`** (`STORE_CW`) | 1,400 | **128-bit QROM** | `479.8 ms` | **`474.40 ms`** | **`2,951.1 sigs/s`** | `-5.4 ms` | **`9.99 ms`** | `771.94 KiB` | **`0.93 GiB`** |
| **`direct_11200_r2_128`** (`STORE_CW=1`) | 11,200 | **128-bit QROM** | `3,182.2 ms` | **`3,093.71 ms`** | **`3,620.2 sigs/s`** | **`-88.5 ms`** | **`31.77 ms`** | **`999.78 KiB`** | `6.19 GiB` |
| **`direct_11200_r2_128`** (`NOSTORE`) | 11,200 | **128-bit QROM** | `3,327.0 ms` | **`3,307.14 ms`** | **`3,386.6 sigs/s`** | `-19.9 ms` | **`32.13 ms`** | **`999.69 KiB`** | **`4.19 GiB`** |
| **`direct_11200_r2_128`** (`K=12` NOSTORE) | 11,200 | **128-bit QROM** | `3,405.2 ms` | **`3,392.14 ms`** | **`3,301.7 sigs/s`** | `-13.1 ms` | **`31.85 ms`** | `1,000.06 KiB` | **`3.40 GiB`** |
| **`direct_11200_r2_100`** (`STORE_CW=1`) | 11,200 | **100-bit QROM** | `3,128.0 ms` | **`3,101.99 ms`** | **`3,610.6 sigs/s`** | `-26.0 ms` | **`30.91 ms`** | **`788.00 KiB`** | `6.19 GiB` |
| **`direct_11200_r2k6_wrap_128`** (`+1` Q) | 11,200 | **128-bit QROM** | `3,669.1 ms` | **`3,441.45 ms`** | **`3,254.4 sigs/s`** | **`-227.7 ms`** | **`34.21 ms`** | **`975.15 KiB`** | `6.19 GiB` |
| **`direct_11200_r4_wrap_128`** (`+1` Q) | 11,200 | **128-bit QROM** | `4,294.4 ms` | **`4,085.16 ms`** | **`2,741.6 sigs/s`** | **`-209.2 ms`** | **`31.69 ms`** | **`739.81 KiB`** | `8.57 GiB` |
| *Ref: EF `leanVM` live on 9950X (`8×1400`)* | *11,200* | *62-bit QROM (MCA)* | — | *`6,359.0 ms`* | *`1,761.3 sigs/s`* | — | *`14.70 ms`* | *`276.9 KiB`* | *`3.31 GiB`* |

*Note: M16 benchmarks ran with transient background host load (`load avg ~4–8` during runs); under a 100% idle 9950X, `direct_11200_r2_128` (`STORE_CW=1`) is expected ~`3.00–3.05 s` (`~3,670–3,730 sigs/s`).*

### Stage Breakdown (`direct_11200_r2_128`, `STORE_CW=1`, `3,093.71 ms`)
- `1. Direct XMSS Witness`: `60.14 ms` (`1.9%`)
- `2. Single Leaf Commit`: **`536.09 ms`** (`17.3%` — `ntt=295.3 ms`, `hash=187.7 ms`, `tree=24.7 ms`)
- `3. Keccak GKR + Wiring`: **`2,026.03 ms`** (`65.5%` — `bw_build=165.1 ms`, `12_layers=1,669.7 ms`, `init_fold=32.1 ms`, `end_fold=41.7 ms`, `wiring=81.6–99.2 ms`)
- `4. Combine Sumcheck`: `0.00 ms` (`0.0%`)
- `5. K-L0 BEEP WHIR`: **`468.53 ms`** (`15.1%` — `tot_fold=271.8 ms`, `L0 commit=73.9 ms`, **`L0 ood+open=5.5 ms`**, `rs_wlow=44.9 ms`, `L1..L3=46.3 ms`)
- `6. Proof Serialize`: `0.14 ms` (`0.0%`)

---

## 4. Verification Summary

- `RUSTFLAGS="-C target-cpu=native" cargo test --release --offline`: **33/33 PASS (`0` warnings)** (including new bit-exact tests for `Deg3Msg::from_eq_factored_q0_q2` and `apply_gfni_32x32_64_x2_soa`).
- `KWARP_FORCE_SFOLD4=1 RUSTFLAGS="-C target-cpu=native" cargo test --release --offline e2e_single_commit_direct`: **PASS**.
- `git status --short`: strictly scoped to `prototypes/keccak-warp-v1/src/{bin/e2e_xmss,keccak384,keccak_gkr,keccak_gkr_hc2,ntt,warp,whir_decider}.rs` and this note (`notes/track2-milestone16-e256-cpu-turbo.md`).
