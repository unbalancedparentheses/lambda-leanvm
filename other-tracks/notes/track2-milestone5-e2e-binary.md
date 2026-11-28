# Track 2 Milestone 5 — Single-Binary End-to-End `Keccak-WARP-v1` Prover & Verifier (`leanXMSS`, Zero Projections)

**Date:** 2026-11-27  
**Crate:** [`prototypes/keccak-warp-v1/`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/)  
**Hardware:** AMD Ryzen 9 9950X (16C / 32T Zen 5, AVX-512 + `VPCLMULQDQ`, 123 GiB RAM, **CPU-only**)  
**Toolchain:** `rustc 1.99.0`, `RUSTFLAGS="-C target-cpu=native"`, `--release --offline`  
**Cryptographic Constraint:** Strictly **standard 24-round Ethereum Keccak-$f[1600]$** throughout (WOTS+C / Merkle tweakable hash, Keccak-384 Merkle trees, duplex Fiat–Shamir transcript, and PoW grinding).

---

## 1. End-to-End Architecture (Zero Projections, Single Serialized Proof)

Milestone 5 stitches all Track 2 components into a single standalone binary (`e2e_xmss`) and library API (`prove_xmss_warp` -> `XmssWarpProof::to_bytes()` -> `verify_xmss_warp(&public_inputs, &proof_bytes)`):

1. **Direct `leanXMSS` Batch Witness (`src/xmss_direct.rs`, `src/keccak_gkr.rs`):**
   - Exact 2-layer `leanXMSS` parameters (`W=2`, `V=58`, `TARGET_SUM=106`, `ZERO_DIGITS=6`, `LAYER_HEIGHT=16`, exact **`186` standard 24-round Keccak-$f[1600]$ permutations/signature**).
   - Eliminates `leanVM`'s 77.1% non-Keccak VM glue (`XOR`/`DEREF`/`SET`/`MUL`/`JUMP`), packing each permutation directly into `64` base-field `K = GF(2^64)` slots (`input_state[0..25]`, `mid_state[0..25]` at bit-5 offset `32..57`, `output_state[0..2]`, `prev_output_state[0..2]`, and boolean wiring selectors `sel45`, `sel67`).
2. **Depth-12 RMFE Standard 24-Round Keccak-$f[1600]$ GKR + Binius64 Ring-Switching + Direct Wiring (`src/keccak_gkr.rs`):**
   - Exact 7-factor CRT RMFE (`F_2^16 -> F_2^{<=23}[X]`, `proj: F_2^{<=46}[X] -> F_2^16`), verified on 2,000+ random/edge pairs (`proj(emb(u)*emb(v)) == u & v`).
   - Exact 12-layer depth-12 mid-state GKR over **`E256 = GF(2^256)`** proving all 24 rounds (`0..12` and `12..24` simultaneously) with flat in-place `s_buf` folding, `times_x` shift arithmetic (0 `clmul`s), 6-byte `Poly47TauLut`, and exact linear-layer transpose $(\pi \circ \rho \circ \theta)^\top$.
   - Exact 5-round `mid_state` lane-mask sumcheck + 10-round terminal `(i, seg, lane)` reduction sumcheck (zero zero-padding assumptions!).
   - Exact 2-stage Frobenius-sum **Binius64 Ring-Switching** over `K -> E256` (`<= 2^{-255}` soundness error, 0 grinding needed even at 128-bit QROM), accelerated by a `256 KiB` L2-resident `M4RI-8` byte lookup table (`RingSwitchLut`).
   - **Direct `leanXMSS` Wiring, 1-Shift, & Public-Input Zerocheck:**
     - `b`-round degree-3 zerocheck enforcing WOTS+C chain continuity (`sel45 * (in[4..6] - prev_out[0..2]) == 0`), Merkle left/right child wiring (`sel67 * (in[6..8] - prev_out[0..2]) == 0`), and selector booleanity.
     - Exact `O(b)` closed-form 1-shift kernel (`shift_eq_eval`) enforcing `prev_out(t) == out(t - 1)` and `prev_out(0) == 0`.
     - Exact sparse public-position checks binding every signature's `pk.root`, `pk.public_param`, `msg[0..4]`, layer-0-to-layer-1 root handoff, and mandatory Merkle selector sum `sel45 + sel67 == 1`.
3. **Generalized Weighted-Claim `WARP M=8` Linear-Time Accumulation (`src/warp.rs`):**
   - Accumulates all $M = 8$ leaf batch commitments (`Q_0..Q_7` over `K`) and their combined `BatchWeightSpec`s directly into ONE `E256` codeword commitment (`root_acc`, `r_acc`, `v_acc`) with **zero NTTs** and **zero redundant per-batch reduction sumchecks**, using AVX-512 8-way Keccak-384 Merkle trees and full 20-bit PoW grinding.
4. **Terminal Multi-Level Affine-Combiner WHIR Opening Decider (`src/whir_decider.rs`):**
   - Exact `CWYZ26` affine-combiner WHIR (`P = G + (alpha + beta * X) * F`, novel-basis `times_x`, high-part correction `What_mu(x)`, 2 univariate OOD samples/level, induced column weights, LSB-first degree-2 tail sumcheck) over **`E256` + `Keccak-384`**.
   - Starts **directly from WARP's committed L0 `acc_tree`** (zero L0 re-commitment!).
   - Parameterized at proven Johnson bound (`rate 1/4`, `+3` log-rate step per level, `k0 = 6`, `k_i = 4`):
     - **100-bit QROM (`200-bit RBR`):** `fold_grind = 0`, `batch_grind = 0`, `query_grind = 20`, `ood = 2`, L0 queries = `181`.
     - **128-bit QROM (`256-bit RBR`):** `fold_grind = 10`, `batch_grind = 17`, `query_grind = 20`, `ood = 2`, L0 queries = `238`.
5. **Deterministic Binary Serialization & Standalone Verifier (`src/codec.rs`, `src/e2e.rs`):**
   - Zero-dependency little-endian binary codec (`XmssWarpProof::to_bytes()` / `from_bytes()`).
   - `verify_xmss_warp(&public_inputs, &proof_bytes) -> Result<(), VerifyError>` checks every byte (no trailing bytes), every Fiat–Shamir challenge, every GKR/wiring sumcheck round, every WARP query & pruned Keccak-384 Merkle path, and the full terminal WHIR opening.

---

## 2. Verification & Soundness Test Suite (`cargo test --release --offline`)

All **19 / 19 unit tests** pass in **`0.80 s`** with **zero compiler warnings**:

| Test | Coverage | Result |
|---|---|---|
| `field::tests::*` (2 tests) | `K`, `E128` bit-exact vs `leanVM`; `E256` Artin–Schreier irreducibility & axioms | **PASS** |
| `keccak384::tests::*` (3 tests) | NIST FIPS-202 SHA3-384 vectors, AVX-512 8-way bit-exact vs scalar, PoW grind | **PASS** |
| `merkle::tests::*` (1 test) | Pruned Keccak-384 Merkle opening + leaf/sibling/root tamper rejection | **PASS** |
| `ntt::tests::*` (1 test) | Additive NTT bit-exact vs novel basis + `E256`-linearity | **PASS** |
| `frs::tests::*` (4 tests) | `K4` `VPCLMULQDQ`, Rader 257/641, PFA 65K/163K/42M bit-exact vs Horner | **PASS** |
| `warp::tests::*` (1 test) | WARP $M=8$ completeness, decider, + 7 negative tamper tests | **PASS** |
| `xmss_direct::tests::*` (1 test) | Real 2-layer `leanXMSS` trace + 5 tamper tests + WARP integration | **PASS** |
| `keccak_gkr::tests::rmfe_16_bit_product_identity_is_exact` | Exact 7-factor CRT RMFE on 2,000 random & basis pairs | **PASS** |
| `keccak_gkr::tests::keccak_linear_transpose_is_exact_adjoint` | Exact adjoint $\langle \lambda, \mathcal{K}_{\mathrm{lin}}(a)\rangle = \langle \mathcal{K}_{\mathrm{lin}}^\top \lambda, a\rangle$ | **PASS** |
| `keccak_gkr::tests::shift_eq_and_ring_switching_exactness` | 1-shift MLE kernel + Binius64 ring-switching + `256 KiB` `M4RI-8` LUT | **PASS** |
| `keccak_gkr::tests::batch_keccak_gkr_and_xmss_wiring_completeness_and_tamper_rejection` | Full 12-layer Keccak GKR + XMSS wiring + `BatchWeightSpec` exactness + 4 tamper tests | **PASS** |
| `whir_decider::tests::whir_decider_completeness_serialization_and_tamper_rejection` | Multi-level affine WHIR + byte round-trip + 5 tamper tests | **PASS** |
| `e2e::tests::e2e_xmss_warp_completeness_and_all_soundness_tamper_tests` | **Full E2E `prove -> to_bytes() -> verify_xmss_warp`** (100b & 128b QROM) + **7 tamper tests**: (1) corrupted Winternitz chain output, (2) corrupted public key root, (3) corrupted GKR round poly, (4) corrupted WARP input leaf, (5) corrupted Merkle sibling, (6) corrupted PoW nonce, (7) corrupted terminal WHIR folded evaluation | **PASS** |

---

## 3. Real Wall-Clock End-to-End CPU Benchmarks (ZERO Projections!)

Measured directly via `./target/release/e2e_xmss` on AMD Ryzen 9 9950X (32 Rayon threads, full production `20-bit` PoW grinding, zero test overrides, standalone raw-byte verification):

### Summary Table

| Batch Config | Active Keccak-$f[1600]$ Perms | Security Level | Total Prove Time | Throughput | Standalone Verify | Verifier Perms | Exact Proof Size (`to_bytes()`) |
|---|---:|---|---:|---:|---:|---:|---:|
| **`8 × 64 = 512` sigs** (`b=14, mu=20`) | 95,232 | **100-bit QROM** (`200b RBR`) | **2,451.1 ms** | **208.9 sigs/s** | **25.75 ms** | 37,431 | **2,627.7 KiB** (`2,690,765 B`) |
| **`8 × 64 = 512` sigs** (`b=14, mu=20`) | 95,232 | **128-bit QROM** (`256b RBR`) | **2,438.8 ms** | **209.9 sigs/s** | **29.37 ms** | 46,430 | **3,271.5 KiB** (`3,350,029 B`) |
| **`8 × 175 = 1,400` sigs** (`b=15, mu=21`) | 260,400 | **100-bit QROM** (`200b RBR`) | **4,850.0 ms** | **288.7 sigs/s** | **28.11 ms** | 40,511 | **2,751.2 KiB** (`2,817,189 B`) |
| **`8 × 175 = 1,400` sigs** (`b=15, mu=21`) | 260,400 | **128-bit QROM** (`256b RBR`) | **4,796.9 ms** | **291.9 sigs/s** | **31.65 ms** | 50,003 | **3,419.5 KiB** (`3,501,605 B`) |
| **`8 × 1,400 = 11,200` sigs** (`b=18, mu=24`) | 2,083,200 | **100-bit QROM** (`200b RBR`) | **42,885.3 ms** | **261.2 sigs/s** | **50.22 ms** | 52,819 | **3,061.7 KiB** (`3,135,157 B`) |
| **`8 × 1,400 = 11,200` sigs** (`b=18, mu=24`) | 2,083,200 | **128-bit QROM** (`256b RBR`) | **42,326.4 ms** | **264.6 sigs/s** | **55.47 ms** | 64,529 | **3,835.7 KiB** (`3,927,709 B`) |

### Stage-by-Stage Prover Wall-Clock Breakdown

| Stage | `512` sigs (100b) | `1,400` sigs (100b) | `11,200` sigs (100b) | `11,200` sigs (128b) |
|---|---:|---:|---:|---:|
| 1. Direct `leanXMSS` Witness (`0` VM glue) | 26.01 ms (1.1%) | 63.10 ms (1.3%) | 587.13 ms (1.4%) | 567.72 ms (1.3%) |
| 2. Leaf RS Encode + AVX-512 Keccak-384 Merkle (×8) | 145.44 ms (5.9%) | 274.46 ms (5.7%) | 5,075.08 ms (11.8%) | 5,115.18 ms (12.1%) |
| 3. Depth-12 Keccak-$f[1600]$ GKR + Direct Wiring (×8) | 1,995.70 ms (81.4%) | 3,934.91 ms (81.1%) | 32,058.44 ms (74.8%) | 31,640.16 ms (74.8%) |
| 4. `WARP-8` Linear-Time Accumulation (`0` NTTs!) | 237.81 ms (9.7%) | 463.29 ms (9.6%) | 3,718.22 ms (8.7%) | 3,430.13 ms (8.1%) |
| 5. Terminal Multi-Level Affine WHIR Decider | 45.70 ms (1.9%) | 113.46 ms (2.3%) | 1,443.32 ms (3.4%) | 1,569.63 ms (3.7%) |
| 6. Binary Proof Serialization (`to_bytes()`) | 0.30 ms (0.0%) | 0.40 ms (0.0%) | 0.39 ms (0.0%) | 0.84 ms (0.0%) |
| **Total Wall-Clock Prove Time** | **2,451.12 ms** | **4,850.00 ms** | **42,885.29 ms** | **42,326.43 ms** |

### Exact Serialized Proof Size Breakdown (`to_bytes().len()`)

| Component | `512` sigs (100b) | `1,400` sigs (100b) | `11,200` sigs (100b) | `11,200` sigs (128b) |
|---|---:|---:|---:|---:|
| Header + 8 Keccak-384 Roots | 0.40 KiB | 0.40 KiB | 0.40 KiB | 0.40 KiB |
| 8× Depth-12 Keccak GKR + Direct Wiring | 416.75 KiB (15.9%) | 426.50 KiB (15.5%) | 455.75 KiB (14.9%) | 455.75 KiB (11.9%) |
| `WARP-8` Accumulation (`8×K + 1×E256` L0 Merkle) | 1,676.08 KiB (63.8%) | 1,752.93 KiB (63.7%) | 1,978.39 KiB (64.6%) | 2,559.82 KiB (66.7%) |
| Terminal Affine-Combiner WHIR Decider | 534.47 KiB (20.3%) | 571.34 KiB (20.8%) | 627.14 KiB (20.5%) | 819.69 KiB (21.4%) |
| **Total Exact Serialized Proof** | **2,627.70 KiB** | **2,751.16 KiB** | **3,061.68 KiB** | **3,835.65 KiB** |

---

## 4. Honest Engineering Findings & Next Optimization Levers

1. **Zero prove-time overhead for full 128-bit QROM vs. 100-bit QROM:**
   - Moving from `100-bit QROM` (`200b RBR`) to full `128-bit QROM` (`256b RBR`) adds **0% prove latency** (`42.89 s` vs `42.33 s` for `11,200` sigs, within run-to-run noise), `+5.3 ms` verify time (`50.2 -> 55.5 ms`), and `+25%` proof size (`3.06 -> 3.84 MiB`), because AVX-512 8-way Keccak-$f[1600]$ makes `10b/17b/20b` PoW grinding cost `< 5 ms`.
2. **Ultra-fast standalone verification:**
   - Single-threaded standalone verification of **`11,200` `leanXMSS` signatures** (`2.08M` standard Keccak-$f[1600]$ permutations) from raw bytes takes **`50.22 ms`** (100b QROM) / **`55.47 ms`** (128b QROM) — **`4.5–5.0 µs` per signature**!
3. **Clear #1 CPU Prover Bottleneck (`74.8%` of wall-clock time):**
   - `WARP-8` (`3.4–3.7 s`, `8.1–8.7%`) and `Terminal WHIR` (`1.4–1.6 s`, `3.4–3.7%`) are already blazingly fast for `11,200` signatures (`1 GiB` witnesses, `4 GiB` codewords).
   - `Keccak GKR + Wiring` (`31.6–32.1 s`, `74.8%`) is dominated by **scalar `E256` multiplications** (`9` scalar `pclmulqdq`s per `E256` mul) in the 12-layer pack sumcheck.
   - Vectorizing `E256` with **4-way AVX-512 `VPCLMULQDQ`** (matching our `K4` kernel in `src/frs.rs`) + AVX-512 `G_d(X)` accumulation is the highest-leverage next CPU optimization (directly targeting `75%` of total wall time!).
4. **Clear Proof-Size Reduction Levers (from `3.06–3.84 MiB` down toward `< 1 MiB`):**
   - `WARP-8` L0 Merkle openings account for `65%` of the serialized proof (`1.98–2.56 MiB`) because we open `8` `K`-trees + `1` `E256`-tree at proven Johnson-bound query counts (`181` / `238`) with 48-byte Keccak-384 digests.
   - Plugging our Milestone 4 **Factor-641 Binary FRS** encoder (capacity $1 - \rho - \varepsilon$ list-decoding!) into L0 cuts WARP + WHIR L0 queries by `~2.5×`, and folding the 8 batches into one combined GKR (when proving all 8 batches on one machine) saves another `400 KiB`.

---

## 5. Files Created / Modified (Strictly Scoped to Track 2)

- [`prototypes/keccak-warp-v1/src/codec.rs`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/codec.rs) — Deterministic little-endian binary reader/writer (zero external deps).
- [`prototypes/keccak-warp-v1/src/keccak_gkr.rs`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/keccak_gkr.rs) — Exact 7-factor CRT RMFE, Depth-12 Standard 24-Round Keccak-$f[1600]$ GKR, Binius64 `K -> E256` ring-switching (`256 KiB` `M4RI-8` LUT), and Direct `leanXMSS` wiring/shift/public-input zerocheck.
- [`prototypes/keccak-warp-v1/src/whir_decider.rs`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/whir_decider.rs) — Multi-level `CWYZ26` affine-combiner WHIR opening prover & verifier over `E256` + `Keccak-384` (100b & 128b QROM).
- [`prototypes/keccak-warp-v1/src/e2e.rs`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/e2e.rs) — Single-proof E2E prover, exact `.to_bytes()` serializer, standalone `verify_xmss_warp(&pub_in, &proof_bytes)`, and 7 soundness tamper tests.
- [`prototypes/keccak-warp-v1/src/bin/e2e_xmss.rs`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/bin/e2e_xmss.rs) — Real wall-clock E2E benchmark binary (`512`, `1,400`, and `11,200` `leanXMSS` sigs at 100b & 128b QROM).
- Updated [`src/field.rs`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/field.rs) (`times_x`/`times_x2`), [`src/warp.rs`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/warp.rs) (generalized weighted-claim `warp_accumulate_prove_weighted`/`verify_weighted` + binary codec), and [`src/lib.rs`](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/lib.rs).
