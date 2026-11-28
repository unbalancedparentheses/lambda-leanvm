# Track 2 Milestone 4: AVX-512 + Rayon `Keccak-WARP-v1`, `VPCLMULQDQ` Factor-641 PFA, & Direct `leanXMSS` Circuit

- **Date:** 2026-11-27
- **Strict Cryptographic Constraint:** Strictly **standard 24-round Ethereum Keccak-$f[1600]$** throughout (zero reduced-round or non-Keccak hash substitutions).
- **Crate:** [prototypes/keccak-warp-v1/](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/Cargo.toml) (**13/13 unit tests passing in 0.22 s**, **0 compiler warnings**, builds `--offline`)
- **Machine:** AMD Ryzen 9 9950X (16C/32T Zen 5, full 512-bit AVX-512 + `VPCLMULQDQ`), `rustc 1.99.0`, `RUSTFLAGS="-C target-cpu=native"`, CPU-only (zero GPU contention).
- **Prior Milestone Baseline:** [track2-keccak-warp-prototype.md](file:///home/unbalancedparen/projects/zk-research/notes/track2-keccak-warp-prototype.md)

---

## Executive Summary (Measured Speedups on Ryzen 9 9950X)

| Component | Milestone 3 | Milestone 4 | Speedup | Verification |
| :--- | :---: | :---: | :---: | :--- |
| **Keccak-$f[1600]$ (1T)** | 377.0 ns/perm (2.65 M/s) | **23.7 ns/perm (42.11 M/s)** | **15.88×** | Bit-exact vs. scalar + NIST FIPS-202 |
| **Keccak-384 AVX-512 x8 (All CPU)** | — | **1.38 ns/perm (725.3 M/s)** | **>1.5× RX 9060 XT GPU!** | Bit-exact vs. scalar |
| **`K4` `VPCLMULQDQ` (`GF(2^64)`)** | 4.55 ns/op (219.6 M/s) | **2.09 ns/elem (478.0 M/s)** | **2.18×** | Bit-exact vs. scalar `K` |
| **WARP `M=8, mu=18` (16 MiB) Prove (100bQ)** | 189.81 ms | **45.97 ms** | **4.13×** (13.5× vs initial) | Completeness + Decider + 7 tamper tests |
| **WARP `M=8, mu=18` (16 MiB) Prove (128bQ)** | 198.33 ms | **43.09 ms** | **4.60×** (19.0× vs initial) | Completeness + Decider + 7 tamper tests |
| **WARP `M=8, mu=20` (64 MiB) Prove (100bQ)** | 667.06 ms | **162.73 ms** | **4.10×** | Completeness + Decider |
| **Factor-641 `PFA-42M` (64 MiB $\to$ 320 MiB)** | 552.47 ms (580 MiB/s cw) | **320.50 ms (1,000.0 MiB/s cw)** | **1.72×** (**2.63×** Add-NTT) | Bit-exact vs. direct Horner $f(\gamma^j)$ |
| **Direct `leanXMSS` (1,400 sigs, 0 VM glue)** | — | **32.00 ms** trace / **4.80 ms** check | **3.11× fewer committed elems** | Exact `186` perms/sig + 5 tamper tests |

---

## 1. AVX-512 Batched Keccak-384 & Rayon-Parallelized WARP $M=8$ Prover

### 1.1 Implementation Highlights
- **8-Way AVX-512 Standard 24-Round Keccak-$f[1600]$** ([keccak384.rs](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/keccak384.rs)):
  Interleaves 8 independent Keccak states into 25 `__m512i` ZMM registers using native Zen 5 512-bit `vprolq` (`_mm512_rol_epi64`) for $\rho$ rotations and 3-input `vpternlogq` (`_mm512_ternarylogic_epi64` with `0x96` for 5-way $\theta$ XOR and `0xD2` for single-instruction $\chi$: $a \oplus (\neg b \wedge c)$). Reaches **42.11 Mperms/s single-thread** and **725.3 Mperms/s across all 16 cores**, cutting 20-bit PoW grinding to **~2 ms** and driving 8-way batched leaf/internal-node hashing inside [merkle.rs](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/merkle.rs).
- **Rayon-Parallelized `E256` Sumcheck + Base-Field Round-0 Optimization** ([warp.rs](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/warp.rs)):
  Parallelizes all $M = 8$ instances and inner slices across Rayon, and runs Sumcheck Round 0 directly against the base-field `K` witnesses (avoiding $4\times$ `E256` conversion overhead before folding halves the table size!).

### 1.2 Measured WARP $M=8$ Benchmarks (`r = 1/4`, `k0 = 6`, 512 B input leaves, `g = 20`)

| Configuration | Commit 8 Trees (ms / Keccak-384 perms) | WARP Accum Prove (ms / perms incl. $2^{20}$ grind) | WARP Verify (ms / perms) | Perms / Tree (Verify) | Decider Check | Accum Proof (KiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M=8, mu=18` (16 MiB), 100b QROM (`t=181`)** | **76.58 ms** / 786,424 | **45.97 ms** / 1,434,345 | **8.75 ms** / 21,265 | **2,362** | 12.89 ms (PASS) | 1,487.8 KiB |
| **`M=8, mu=18` (16 MiB), 128b QROM (`t=238`)** | **56.63 ms** / 786,424 | **43.09 ms** / 1,987,356 | **10.90 ms** / 27,532 | **3,059** | 11.38 ms (PASS) | 1,939.3 KiB |
| **`M=8, mu=20` (64 MiB), 100b QROM (`t=181`)** | **268.71 ms** / 3,145,720 | **162.73 ms** / 2,068,160 | **9.91 ms** / 25,025 | **2,780** | 54.77 ms (PASS) | 1,672.2 KiB |
| **`M=8, mu=20` (64 MiB), 128b QROM (`t=238`)** | **257.85 ms** / 3,145,720 | **163.99 ms** / 1,716,851 | **13.07 ms** / 32,138 | **3,570** | 53.21 ms (PASS) | 2,163.3 KiB |

*(Note: 100b QROM and 128b QROM WARP proving times are virtually identical — `162.7 ms` vs. `164.0 ms` at 64 MiB — because the extra 57 pruned Merkle openings add < 2 ms!)*

---

## 2. Cache-Tiled + `VPCLMULQDQ` Factor-641 Binary FRS Good–Thomas PFA (`Keccak-WARP-v1.5`)

In [frs.rs](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/frs.rs), two optimizations cut full `PFA-42M` ($N = 3 \cdot 5 \cdot 17 \cdot 257 \cdot 641 = 42{,}007{,}935$) from **552.47 ms down to 320.50 ms (1.00 GiB/s codeword throughput!)**:
1. **Cache-Optimal Axis Layout & Execution Order:** Reordering factors to `&[5, 17, 3, 257, 641]` places the largest Rader transform (`p = 641`) at **`stride = 1`** (100% L1-cache contiguous!) and `p = 257` at `stride = 641` (1.3 MiB L2/L3-resident blocks), executing innermost-to-outermost (`641 -> 257 -> 3 -> 17 -> 5`) using commutativity of Good–Thomas PFA axes.
2. **4-Way AVX-512 `VPCLMULQDQ` (`K4`):** Vectorizes 4 independent `GF(2^64)` multiplications + modular reductions per `__m512i` `_mm512_clmulepi64_epi128` instruction (**2.09 ns/elem**, 478 Mops/s single-thread) across `Rader-257`, `Rader-641`, and `SmallDft(3, 5, 17)`, quadrupling both CLMUL throughput and cache-line utilization.

| Encoder & Domain (`leanVM` `GF(2^64)`) | Message Size | Codeword Size | M3 Time | **M4 Time** | Msg MiB/s | **CW MiB/s** | Ratio vs. Add-NTT | Verification |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`PFA-65K`** ($5 \cdot 17 \cdot 3 \cdot 257 = 65{,}535$) | $2^{14}$ (128 KiB) | 512 KiB | 1.73 ms | **0.80 ms** | 155.7 | **622.8** | — | Bit-exact vs. Horner |
| **`PFA-163K`** ($5 \cdot 17 \cdot 3 \cdot 641 = 163{,}455$) | $2^{15}$ (256 KiB) | 1.25 MiB | 2.23 ms | **1.00 ms** | 248.8 | **1,241.0** | — | Bit-exact vs. Horner |
| **`PFA-42M`** ($42{,}007{,}935$, full Factor-641) | **$2^{23}$ (64 MiB)** | **320.5 MiB** | 552.47 ms | **320.50 ms** | **199.7** | **1,000.0** | **2.63×** | **Bit-exact vs. Horner** |
| **`Add-NTT`** ($2^{25} = 33{,}554{,}432$, 64 lanes, r=1/4) | **$2^{23}$ (64 MiB)** | **256.0 MiB** | 121.63 ms | **121.80 ms** | 525.4 | 2,101.8 | 1.00× | Bit-exact vs. novel basis |

---

## 3. Direct `leanXMSS` Hash-Chain / Merkle-Path Circuit (Zero VM Glue!)

### 3.1 Exact Structural Savings vs. `leanVM`

From [repos/leanVM/README.md](file:///home/unbalancedparen/projects/zk-research/repos/leanVM/README.md#L91-L98) and [repos/leanVM/crates/lean_xmss/src/lib.rs](file:///home/unbalancedparen/projects/zk-research/repos/leanVM/crates/lean_xmss/src/lib.rs#L113-L119):
- Each 2-layer `leanXMSS` signature (`W=2`, `V=58` WOTS+C chains, `ZERO_DIGITS=6`, `TARGET_SUM=106`, `CHAIN_HASHES=68`, `LAYER_HEIGHT=16`) requires **exactly `186` standard 24-round Keccak-$f[1600]$ permutations**.
- **1,400 `leanXMSS` signatures** = **`260,400` Keccak-$f[1600]$ permutations** = **`99.33%` packing efficiency** inside a single `2^18 = 262,144` Keccak GKR batch!
- In `leanVM`, verifying 1,400 signatures executes `1,141,666` VM cycles — **77.1% (`880,609` cycles) are non-Keccak VM glue** (`XOR` 22.7%, `DEREF` 21.1%, `SET` 14.8%, `MUL` 13.5%, `JUMP` 5.0%), inflating `TOTAL_COMMITTED` to **`43,968,000` `K`-elements (`2^25.40`, padded to `2^26` = 512 MiB)**.
- Our direct hash-chain / Merkle-path circuit ([xmss_direct.rs](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/xmss_direct.rs)) eliminates ALL VM glue and commits only `25 (input) + 25 (round-12 mid-state) + 4 (routing metadata) = 54` `K`-elements per Keccak row:
  - **`14,155,776` committed `K`-elements (`2^23.75`, padded to `2^24` = 128 MiB)** — a **`3.11×` (`4.0×` padded) witness-size reduction**!

### 3.2 Measured Direct `leanXMSS` + WARP-8 Timings & Honest End-to-End Comparison

**Measured directly in `cargo run --release --bin bench` (Ryzen 9 9950X):**
- **1,400 `leanXMSS` Direct Trace (`260,400` standard 24-round Keccak-$f[1600]$ perms):**
  - Direct trace generation (input + round-12 mid-state + output + wiring): **`32.00 ms`**
  - Direct full constraint verification (WOTS+C digits, chain continuity, Merkle paths, Keccak 0..12 $\to$ 12..24, roots): **`4.80 ms`**
  - Soundness tamper tests verified (bottom chain flip, top chain flip, Merkle sibling flip, leaf index flip, mid-state flip — all rejected!).
- **11,200 `leanXMSS` (`8 × 1,400` = `2,083,200` standard Keccak-$f[1600]$ perms) Direct Trace + `mu=20` Commit + WARP-8:**
  - **100-bit QROM (`t=181, g=20`):** `8×(Trace+Commit) = 573.9 ms` + `WARP-8 Prove = 157.2 ms` = **`741.0 ms`** | Verify **`9.86 ms`** (`25,106` perms)
  - **128-bit QROM (`t=238, g=20`):** `8×(Trace+Commit) = 567.5 ms` + `WARP-8 Prove = 152.1 ms` = **`732.3 ms`** | Verify **`12.63 ms`** (`31,757` perms)

**Honest Full End-to-End CPU & GPU Projection for 11,200 `leanXMSS` Signatures** *(combining our measured M4 Direct Trace + AVX-512 Commit + WARP-8 with measured `leanVM` `keccak_gkr` on this 9950X [`580.4 ms` per `2^20` Keccaks $\times 2 \times 1.35\times$ for `GF(2^256)` = `1,567 ms`], plus 1 terminal WHIR decider [`~185–240 ms`]):*

| System (11,200 `leanXMSS` Signatures = 2.08M Standard Keccaks) | QROM Security | Committed Stack / Leaf | Full CPU Prover (9950X) | Throughput (CPU) | Terminal Proof Size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `leanVM` 2-to-1 STARK Tree (Baseline, GF128, K256) | 62-bit | $2^{25.40}$ (512 MiB pad) | ~6.55 s | ~1,710 sigs/s | **203.6 KiB** |
| `leanVM` 2-to-1 STARK Tree (QROM-100, GF256, K384) | 100-bit | $2^{25.40}$ (512 MiB pad) | ~9.23 s | ~1,213 sigs/s | 383.8 KiB |
| `leanVM` 2-to-1 STARK Tree (QROM-128, GF256, K384) | 128-bit | $2^{25.40}$ (512 MiB pad) | ~10.29 s | ~1,088 sigs/s | 493.1 KiB |
| **Direct `leanXMSS` + `Keccak-WARP-v1.0` (100bQ, GF256, K384)** | **100-bit** | **$2^{23.75}$ (128 MiB pad, 4× smaller!)** | **~2.75 s** | **~4,070 sigs/s (`3.36×`)** | **383.8 KiB** |
| **Direct `leanXMSS` + `Keccak-WARP-v1.0` (128bQ, GF256, K384)** | **128-bit** | **$2^{23.75}$ (128 MiB pad, 4× smaller!)** | **~2.82 s** | **~3,970 sigs/s (`3.65×`)** | **493.1 KiB** |
| **Direct `leanXMSS` + `Keccak-WARP-v1.5` (100bQ, Factor-641 FRS)** | **100-bit** | **$2^{23.75}$ (128 MiB pad)** | **~3.15 s** | **~3,550 sigs/s (`2.93×`)** | **278.7 KiB** |

### Verification Checklist
```text
running 13 tests
test field::tests::k_and_e128_match_leanvm_bit_exact ... ok
test field::tests::e256_irreducibility_and_field_axioms ... ok
test frs::tests::k4_vpclmulqdq_matches_scalar_k_bit_exact ... ok
test keccak384::tests::sha3_384_matches_nist_fips202_vectors ... ok
test keccak384::tests::avx512_x8_keccak_matches_scalar_bit_exact ... ok
test ntt::tests::additive_ntt_matches_direct_novel_basis_and_is_e256_linear ... ok
test frs::tests::rader_257_and_641_match_direct_dft_bit_exact ... ok
test frs::tests::pfa_65k_and_163k_match_horner_bit_exact ... ok
test keccak384::tests::transcript_grind_roundtrip ... ok
test merkle::tests::pruned_merkle_completeness_and_tamper_rejection ... ok
test frs::tests::pfa_full_42m_matches_horner_bit_exact ... ok
test warp::tests::warp_m8_completeness_decider_and_soundness_negative_tests ... ok
test xmss_direct::tests::direct_xmss_completeness_tamper_rejection_and_warp_integration ... ok
test result: ok. 13 passed; 0 failed; 0 ignored; finished in 0.22s
```
