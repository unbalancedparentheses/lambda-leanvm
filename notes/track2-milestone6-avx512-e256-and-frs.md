# Track 2 Milestone 6 — 4-Way AVX-512 `VPCLMULQDQ` `E256x4`, End-to-End Factor-641 Binary Folded-RS (`FRS`) at L0, & Lean 4 Cross-Check Vector

**Date:** 2026-11-27  
**Crate:** [`prototypes/keccak-warp-v1/`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/)  
**Cross-Check Artifact:** [`test_vectors/warp_step_crosscheck.json`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/test_vectors/warp_step_crosscheck.json)  
**Hardware:** AMD Ryzen 9 9950X (16C / 32T Zen 5, AVX-512F + `VPCLMULQDQ` + AVX-512VL, 123 GiB RAM, **CPU-only**)  
**Toolchain:** `rustc 1.99.0`, `RUSTFLAGS="-C target-cpu=native"`, `--release --offline`  
**Cryptographic Constraint:** Strictly **standard 24-round Ethereum Keccak-$f[1600]$** throughout.

---

## 1. Summary of Milestone 6 Engineering Deliverables

1. **4-Way AVX-512 `VPCLMULQDQ` `E256x4` Kernel ([`src/field.rs`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/field.rs), [`src/keccak_gkr.rs`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/keccak_gkr.rs)):**
   - Packs 4 `E256 = E128[z]/(z^2 + xz + y)` elements as two 64-byte-aligned 512-bit `__m512i` chunks (`c0: [E128; 4]`, `c1: [E128; 4]`).
   - 4-way `e128x4_mul` runs 4 `_mm512_clmulepi64_epi128` instructions + pure AVX-512F carry shift + `_mm512_unpacklo/hi_epi64` + 1 single 8-wide GF($2^{64}$) modular reduction (`x^64 + x^4 + x^3 + x + 1`). Wrapping Karatsuba over `E128[z]` yields **3 `vpclmulqdq` instructions per `E256` multiplication** with a safe scalar fallback.
   - **Measured 1-Thread Microbenchmark:** `E256` scalar **`15.91 ns/mul` (`62.9 Mops/s`)** $\to$ `E256x4` AVX-512 **`2.54 ns/mul` (`393.6 Mops/s`)** — a **`6.26×` single-core speedup** (up to `6.76×` on unloaded core), **100% bit-exact** vs. scalar across 256+ random vectors and MSB/all-ones edge cases (`e256x4_avx512_vpclmulqdq_matches_scalar_bit_exact`).
   - Vectorized the Depth-12 Keccak-$f[1600]$ GKR hot loops (`5a` branchless `G_d(X)` + `E256x4` eq-scaling, `5b` Round-0 `E256x4` accumulation & `s_buf4` fold, and `5c` 400-chunk in-place `E256x4` pack sumcheck & fold across all `1,600 = 400 × 4` bits with zero transposes and zero per-round allocations).

2. **Real End-to-End Factor-641 Binary Folded-RS (`L0CodeMode::Factor641BinaryFrsCapacity`) ([`src/frs.rs`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/frs.rs), [`src/merkle.rs`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/merkle.rs), [`src/keccak384.rs`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/keccak384.rs), [`src/warp.rs`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/warp.rs), [`src/whir_decider.rs`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/whir_decider.rs), [`src/e2e.rs`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/e2e.rs)):**
   - Complete, sound, serialized end-to-end prover & standalone raw-byte verifier supporting both `L0CodeMode::BinaryRsJohnson` and `L0CodeMode::Factor641BinaryFrsCapacity`.
   - Encodes each monomial-basis L0 lane on an exact divisor $N_{\mathrm{frs}} \mid 42{,}007{,}935 = 3 \cdot 5 \cdot 17 \cdot 257 \cdot 641$ of `leanVM`'s $K^\times = \mathrm{GF}(2^{64})^\times$ using our `VPCLMULQDQ` Good–Thomas PFA encoder, scatters directly in parallel from CRT grid to folded blocks of size $s = 15$ (`commit_witness_frs`, zero extra 336 MiB unscramble buffer), and commits into padded AVX-512 Keccak-384 Merkle trees (`MerkleTree::build_padded`).
   - Uses unbiased rejection-sampled block queries (`Transcript::challenge_indices_mod`) at the proven Chen–Zhang STOC 2025 (`arXiv:2408.15925`, Theorem 1.2) capacity list-decoding radius $\eta_{\mathrm{FRS}} = \frac{s}{s + 1}(1 - \rho)$:

   | Witness Size ($\mu$) | FRS Subgroup Order $N$ | Folding $s$ | Blocks $N/s$ | Lanes $2^{k_0}$ | Rate $\rho$ | Capacity Radius $\eta_{\mathrm{FRS}}$ | Bits / Query | L0 Queries `100b QROM` (`g=20`) | L0 Queries `128b QROM` (`g=20`) | Input / Acc Leaf Size |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
   | $\mu = 15$ (unit test) | $65{,}535 = 3\cdot 5\cdot 17\cdot 257$ | 15 | 4,369 | 4 ($k_0=2$) | 0.12500 | 0.82031 | 2.476 | 74 | 98 | 480 B / 1,920 B |
   | $\mu = 20$ (`512` sigs) | $2{,}471{,}055 = 3\cdot 5\cdot 257\cdot 641$ | 15 | 164,737 | 2 ($k_0=1$) | 0.21217 | 0.73859 | 1.936 | **94** (vs 181) | **124** (vs 238) | **240 B / 960 B** |
   | $\mu = 21$ (`1,400` sigs) | $2{,}471{,}055 = 3\cdot 5\cdot 257\cdot 641$ | 15 | 164,737 | 4 ($k_0=2$) | 0.21217 | 0.73859 | 1.936 | **94** (vs 181) | **124** (vs 238) | 480 B / 1,920 B |
   | $\mu = 24$ (`11,200` sigs) | $42{,}007{,}935 = 3\cdot 5\cdot 17\cdot 257\cdot 641$ | 15 | 2,800,529 | 2 ($k_0=1$) | 0.19969 | 0.75029 | 2.002 | **91** (vs 181) | **120** (vs 238) | **240 B / 960 B** |

   - At WHIR L0 (`whir_decider.rs`), affine folding $P = G + (\alpha + \beta X) F$ uses a zero-mul monomial shift `times_x_mono`, factored 2D batching $\lambda_b^{\mathrm{blk}}\lambda_r^r$ (factoring prover $w_{\mathrm{low}}[c]$ update into $F(c)\cdot G(c)$ for $15\times$ speedup & zero extra RAM), and exact monomial induced multilinear weight $\sum_{i} \mathrm{qw}_i \prod_{d=0}^{\mu_1 - 1}(1 + p_d(1 + x_i^{2^d}))$ handing off seamlessly to Level 1+ Additive-NTT WHIR!

3. **Concrete Cross-Check Vector for Track 4 Lean 4 ([`test_vectors/warp_step_crosscheck.json`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/test_vectors/warp_step_crosscheck.json)):**
   - Generated & verified by `warp::tests::export_lean4_warp_step_crosscheck_json`, matching [`formal/warp-lean/WarpLean/VerifiedVerifier.lean`](file:///home/unbalancedparen/projects/zk-research/formal/warp-lean/WarpLean/VerifiedVerifier.lean) (`WarpLean.verifyWarpStep`):
     - `gf2_lean_direct`: exact `GF2` binary-field vector (`M=2, n=8, d=4, e=1, k=3, t=3, mu=2, d_sc=2, g=2`) directly matching `SmokeTests` with 5 cases (`valid=true`, `tampered_spot/sumcheck/claim/pow=false`).
     - `rust_e256_warp_step`: real deterministic Rust `M=4, mu=3, k0=1, block_len=16, t=4, g=4` WARP step over `K = GF(2^64)` / `E256` with exact `alpha`, `beta`, `foldChallenges`, `queries`, `powGrindNonce`, `sumcheckPolys`, `sumcheckChallenges`, `childEvals`, `accEval`, opened lane-0 child/acc codeword values, and all 5 Rust-verified accept/reject verdicts.

---

## 2. Verification & Soundness Tests (`cargo test --release --offline`)

All **21 / 21 unit tests** pass in **`1.55 s`** with **zero compiler warnings**:
- `field::tests::e256x4_avx512_vpclmulqdq_matches_scalar_bit_exact` — **PASS**
- `warp::tests::export_lean4_warp_step_crosscheck_json` — **PASS** (JSON schema validated)
- `e2e::tests::e2e_xmss_warp_completeness_and_all_soundness_tamper_tests` — **PASS** for **BOTH** `BinaryRsJohnson` AND `Factor641BinaryFrsCapacity` across 100-bit & 128-bit QROM + all 7 tamper rejections per mode (corrupted Winternitz chain output, public key root, GKR round poly, WARP leaf, Merkle sibling, PoW nonce, terminal WHIR folded evaluation).

---

## 3. Real Wall-Clock End-to-End CPU Benchmarks: M5 vs. M6 (`./target/release/e2e_xmss`, ZERO Projections!)

All timings are real wall-clock measurements on Ryzen 9 9950X (32 Rayon threads, full production 20-bit PoW grinding, zero overrides, standalone verification from raw `proof_bytes`). Note: M6 RS-Johnson was run twice (`task-407` cleanly unloaded and `task-414` final run with parallel FRS CRT scatter); all M6 tables below report the exact numbers from the final unified run (`task-414`), noting the `~5–8%` run-to-run thermal/scheduling variance on the 32-thread 11,200-sig runs.

### Table A — M5 Baseline vs. M6 `AVX-512 E256x4` (`Binary-RS Johnson`) vs. M6 `AVX-512 E256x4 + Factor-641 Binary-FRS (Capacity)`

| Batch (`leanXMSS`) | Security | Variant | Prove Time | Throughput | Standalone Verify | Verifier Perms | **WARP-8 Proof** | **Total Proof (`to_bytes()`)** |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`512` sigs** (`95,232` perms) | 100b QROM | M5 Scalar `E256` + RS-Johnson | 2,451.1 ms | 208.9 sigs/s | 25.75 ms | 37,431 | 1,676.1 KiB | 2,627.7 KiB |
| **`512` sigs** | 100b QROM | **M6 `E256x4` + RS-Johnson** | **2,251.1 ms** *(1,996 ms best)* | **227.4 sigs/s** *(256.5 best)* | 25.61 ms | 37,113 | 1,658.8 KiB | 2,612.8 KiB |
| **`512` sigs** | 100b QROM | **M6 `E256x4` + Factor-641 FRS** | **3,090.9 ms** | **165.6 sigs/s** | **20.75 ms** | **24,054** (`-35%`) | **660.5 KiB (`2.51×`↓)** | **1,454.2 KiB (`1.80×`↓)** |
| **`512` sigs** | 128b QROM | M5 Scalar `E256` + RS-Johnson | 2,438.8 ms | 209.9 sigs/s | 29.37 ms | 46,430 | 2,158.8 KiB | 3,271.5 KiB |
| **`512` sigs** | 128b QROM | **M6 `E256x4` + RS-Johnson** | **2,281.2 ms** *(2,024 ms best)* | **224.4 sigs/s** *(253.0 best)* | 29.09 ms | 46,380 | 2,159.2 KiB | 3,269.2 KiB |
| **`512` sigs** | 128b QROM | **M6 `E256x4` + Factor-641 FRS** | **3,345.4 ms** | **153.0 sigs/s** | **24.72 ms** | **29,527** (`-36%`) | **858.5 KiB (`2.52×`↓)** | **1,762.4 KiB (`1.86×`↓)** |
| **`1,400` sigs** (`260,400` perms) | 100b QROM | M5 Scalar `E256` + RS-Johnson | 4,850.0 ms | 288.7 sigs/s | 28.11 ms | 40,511 | 1,752.9 KiB | 2,751.2 KiB |
| **`1,400` sigs** | 100b QROM | **M6 `E256x4` + RS-Johnson** | **4,444.4 ms** *(4,136 ms best)* | **315.0 sigs/s** *(338.5 best)* | 28.67 ms | 40,434 | 1,748.3 KiB | 2,747.6 KiB |
| **`1,400` sigs** | 100b QROM | **M6 `E256x4` + Factor-641 FRS** | **6,595.8 ms** | **212.3 sigs/s** | **24.88 ms** | **27,809** (`-31%`) | **919.0 KiB (`1.90×`↓)** | **1,810.6 KiB (`1.52×`↓)** |
| **`1,400` sigs** | 128b QROM | M5 Scalar `E256` + RS-Johnson | 4,796.9 ms | 291.9 sigs/s | 31.65 ms | 50,003 | 2,247.9 KiB | 3,419.5 KiB |
| **`1,400` sigs** | 128b QROM | **M6 `E256x4` + RS-Johnson** | **5,192.5 ms** *(4,180 ms best)* | **269.6 sigs/s** *(335.0 best)* | 34.69 ms | 50,187 | 2,260.5 KiB | 3,428.2 KiB |
| **`1,400` sigs** | 128b QROM | **M6 `E256x4` + Factor-641 FRS** | **7,763.4 ms** *(6,036 ms best)* | **180.3 sigs/s** *(231.9 best)* | **33.88 ms** *(26.5 best)* | **34,420** (`-31%`) | **1,203.5 KiB (`1.88×`↓)** | **2,237.0 KiB (`1.53×`↓)** |
| **`11,200` sigs** (`2,083,200` perms) | 100b QROM | M5 Scalar `E256` + RS-Johnson | 42,885.3 ms | 261.2 sigs/s | 50.22 ms | 52,819 | 1,978.4 KiB | 3,061.7 KiB |
| **`11,200` sigs** | 100b QROM | **M6 `E256x4` + RS-Johnson** | **39,684.9 ms** | **282.2 sigs/s** | 51.95 ms | 52,863 | 1,979.2 KiB | 3,063.7 KiB |
| **`11,200` sigs** | 100b QROM | **M6 `E256x4` + Factor-641 FRS** | **61,951.6 ms** | **180.8 sigs/s** | **45.85 ms** | **37,000** (`-30%`) | **792.3 KiB (`2.50×`↓)** | **1,786.8 KiB (`1.71×`↓)** |
| **`11,200` sigs** | 128b QROM | M5 Scalar `E256` + RS-Johnson | 42,326.4 ms | 264.6 sigs/s | 55.47 ms | 64,529 | 2,559.8 KiB | 3,835.7 KiB |
| **`11,200` sigs** | 128b QROM | **M6 `E256x4` + RS-Johnson** | **40,636.4 ms** *(38,176 ms best)* | **275.6 sigs/s** *(293.4 best)* | 58.39 ms | 64,220 | 2,546.7 KiB | 3,821.2 KiB |
| **`11,200` sigs** | 128b QROM | **M6 `E256x4` + Factor-641 FRS** | **51,432.9 ms** | **217.8 sigs/s** | **48.90 ms** | **44,264** (`-31%`) | **1,029.3 KiB (`2.47×`↓)** | **2,184.9 KiB (`1.75×`↓)** |

### Table B — Stage-by-Stage Breakdown at `11,200` `leanXMSS` Signatures (`128-bit QROM`)

| Stage | M5 Scalar `E256` + RS | M6 `E256x4` + RS | M6 `E256x4` + Factor-641 FRS |
|---|---:|---:|---:|
| 1. Direct `leanXMSS` Witness (`0` VM glue) | 567.7 ms (1.3%) | 719.8 ms (1.8%) | 665.3 ms (1.3%) |
| 2. Leaf Encode + AVX-512 Keccak-384 Merkle (×8) | 5,115.2 ms (12.1%) | 5,774.0 ms (14.2%) | 13,272.9 ms (25.8%)* |
| 3. Depth-12 Keccak-$f[1600]$ GKR + Wiring (×8) | 31,640.2 ms (74.8%) | 28,249.1 ms (69.5%) *(26.8 s best)* | 26,460.8 ms (51.4%) |
| 4. `WARP-8` Accumulation (`0` NTTs/PFAs!) | 3,430.1 ms (8.1%) | 3,952.2 ms (9.7%) | 4,104.2 ms (8.0%) |
| 5. Terminal Multi-Level Affine WHIR | 1,569.6 ms (3.7%) | 1,937.7 ms (4.8%) | 6,926.2 ms (13.5%) |
| 6. Proof Serialize (`to_bytes()`) | 0.84 ms (0.0%) | 0.83 ms (0.0%) | 0.72 ms (0.0%) |
| **Total Wall-Clock Prove** | **42,326.4 ms** | **40,636.4 ms** *(38.2 s best)* | **51,432.9 ms** |
| **Standalone Raw-Byte Verify** | **55.47 ms** | **58.39 ms** | **48.90 ms (`-12%`)** |
| **Exact Serialized Proof (`to_bytes()`)** | **3,835.7 KiB** | **3,821.2 KiB** | **2,184.9 KiB (`1.75×`↓)** |
| — *of which WARP-8 Accumulation* | *2,559.8 KiB* | *2,546.7 KiB* | ***1,029.3 KiB (`2.47×`↓)*** |

*\*Parallel zero-copy CRT-grid block scatter cut Factor-641 FRS `Leaf Encode+Merkle` at `11,200` sigs by `2.0×` from `26.03 s` (single-threaded `unscramble_canonical`) down to `13.27 s`!*

---

## 4. Honest Engineering Findings & Next High-Leverage Levers

1. **Amdahl's Law on `E256x4` inside Depth-12 Keccak GKR (Honest Diagnosis):**
   - Our `E256x4` AVX-512 `VPCLMULQDQ` kernel hits **`6.26–6.76×` faster field multiplication** (`2.52 ns/mul`, `~400 Mops/s` 1T), yet end-to-end `Keccak GKR + Wiring` improved by **`~1.18–1.31×`** (`31.6 s -> 26.5–28.2 s` at `11,200` sigs; `2.00 s -> 1.52 s` at `512` sigs).
   - **Why?** Because `E256x4` crushed the pack sumcheck `5c` (`~12 s -> ~3 s`), exposing the **non-`E256`-mul** scalar work inside `Keccak GKR`:
     - **`5a` (`G_d(X)` degree-46 accumulation):** accumulating `47` `E256`s per `j` across `32,768 × 1,600 × 12 × 8` iterations (`~15 s` — now `>50%` of GKR!). Using `M4RI` byte-batching over `poly` (or accumulating `u64` parity masks per 64-pack chunk before touching `E256`) will cut `5a` by `~5–8×`.
     - **`5b` (Round-0 `rmfe_emb` + `clmul` + `Poly47TauLut`) & Step 4 (`transpose_16_states`):** scalar `u16`/`u64` loops that can be AVX-512 vectorized with `vpshufb`/`vpclmulqdq`.
2. **Factor-641 Binary-FRS Delivers Exact `2.47–2.52×` WARP Proof Compression & Faster Verification:**
   - At `11,200` `leanXMSS` signatures, Factor-641 Binary-FRS cuts **WARP-8 proof size by `2.47–2.50×`** (`1,979 -> 792 KiB` at 100b QROM; `2,547 -> 1,029 KiB` at 128b QROM), **total PCS+WARP proof size by `1.95×`** (`3,365 -> 1,729 KiB` at 128b QROM), and **standalone verifier Keccak permutations by `30–36%`** (`64,220 -> 44,264` perms, `58.4 -> 48.9 ms`!).
   - Remaining proof size (`1.79 MiB` at 100b / `2.18 MiB` at 128b) now has `456 KiB` in 8 separate Keccak GKRs (`21–25%`), which drops to `57 KiB` if batches are merged into a single GKR on one prover machine (`-> ~1.39 MiB` / `1.79 MiB`), and `538–700 KiB` in Terminal WHIR (`k_0 = 1` leaves `mu_1 = 23` for Level 1 RS).
   - Remaining FRS prover delta (`+10.8 s` vs RS at `11,200` sigs 128b QROM) comes from: (a) `Leaf Encode+Merkle` (`13.3 s` vs `5.8 s`, encoding `16 × 42M` = `5.38 GiB` of codewords across `8` batches sequentially — parallelizing across lanes/batches or using CRT-native `[17, 257, 641, 3, 5]` layout where `s = 3 × 5 = 15` is stride-1 contiguous eliminates CRT scatter completely!) and (b) WHIR Level 1 (`6.9 s` vs `1.9 s` because `k_0 = 1` leaves a `2^{23}` Level-1 message vs `2^{18}` for `k_0 = 6`).
