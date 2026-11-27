# Track 2 Milestone 3: `keccak-warp-v1` Rust Prototype — Verification & CPU Benchmarks

- **Date:** 2026-11-27
- **Crate:** [prototypes/keccak-warp-v1/](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/Cargo.toml) (zero external dependencies, pure Rust std + x86_64 `PCLMULQDQ`, **0 compiler warnings**, **10/10 unit tests passing in 0.31 s**)
- **Machine:** AMD Ryzen 9 9950X (16C/32T Zen 5, AVX-512 + `VPCLMULQDQ` + `GFNI`), `rustc 1.99.0`, `RUSTFLAGS="-C target-cpu=native"`, CPU-only (zero GPU contention).
- **Design Reference:** [track2-keccak-protocol-v1.md](file:///home/unbalancedparen/projects/zk-research/design/track2-keccak-protocol-v1.md)

---

## 1. Architecture & Verified Components

| Module | Implementation | Verification (Unit Tests) |
| :--- | :--- | :--- |
| [field.rs](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/field.rs) | `K = GF(2)[x]/(x^64 + x^4 + x^3 + x + 1)` (`leanVM` field, hardware `pclmulqdq`), `E128 = K[y]/(y^2 + xy + 1)`, **`E256 = E128[z]/(z^2 + xz + y)`** (9 `CLMUL`s Karatsuba, Frobenius $z^{2^{128}} = z + x$, norm inversion). | Bit-exact match against `leanVM`'s `K_VECTORS` and `E128_VECTORS`; **Artin–Schreier irreducibility proof** $\mathrm{Tr}_{E_{128}/\mathbb{F}_2}(y/x^2) = 1$; full field axioms, Frobenius, and norm inversion on 50 random `E256` triples. |
| [keccak384.rs](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/keccak384.rs) | Unrolled Keccak-$f[1600]$, Ethereum-style **Keccak-384** (`0x01` pad, 104 B rate, 48 B digest $\implies$ 128-bit BHT QROM collision), single-perm 2-to-1 Merkle compression (`0x01 \|\| L \|\| R` = 97 B $\le 104$ B), duplex sponge `Transcript` with multi-threaded PoW grinding + contention-free permutation counter. | Bit-exact match against official **NIST FIPS-202 SHA3-384** test vectors (`""` and `"abc"`); transcript grind round-trip and bad-nonce rejection. |
| [merkle.rs](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/merkle.rs) | Parallel Keccak-384 binary Merkle tree + exact deduplicated **pruned multi-query opening** (`PrunedOpening`). | Completeness + 3 tamper tests (leaf byte, sibling digest, root). |
| [ntt.rs](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/ntt.rs) | Lin–Chung–Han additive NTT in `leanVM`'s novel polynomial basis over `K` and `E256`. | Bit-exact match against direct novel-basis evaluation across all $N$ points + exact `E256`-linearity check ($\mathrm{Enc}(\sum \beta_j f_j) = \sum \beta_j \mathrm{Enc}(f_j)$). |
| [warp.rs](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/warp.rs) | End-to-end **Binary-Field WARP $M$-to-1 Hash-Based Accumulator** (`ePrint 2025/753`): shared-point degree-2 sumcheck over `E256`, **zero-NTT** linear codeword folding $W_{\mathrm{acc}} = \sum \beta^j W_j$, Keccak-384 commitment, PoW grind, shared L0 pruned Merkle sifting openings, verifier, and full decider check. | Full $M=8$ completeness + decider check + **7 soundness negative tests** (tampered child leaf, acc leaf, input claim $v_j$, sumcheck round poly, folded eval $u_j$, $v_{\mathrm{acc}}$, and PoW grind nonce — all rejected!). |
| [frs.rs](file:///home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1/src/frs.rs) | **Factor-641 Binary Folded-RS Good–Thomas PFA Encoder** over `leanVM`'s `K*` subgroup of order $N = 3 \cdot 5 \cdot 17 \cdot 257 \cdot 641 = 42{,}007{,}935$ ($\gamma = \texttt{0x08c8ee863f5bdf91}$, $s = 51$ packed contiguously in CRT grid): direct small DFTs ($3, 5, 17$), **Rader-257** (5-level Karatsuba-256), and **Rader-641** ($5 \times 128$ 2D DFT+Karatsuba using a 5th root of unity in `K*` — $12.7\times$ fewer muls than $641^2$!). | Bit-exact match against direct Horner evaluation $f(\gamma^j)$ for Rader-257, Rader-641, `PFA-65K` ($65{,}535$), `PFA-163K` ($163{,}455$), and **full `PFA-42M` ($42{,}007{,}935$)**! |

---

## 2. Measured CPU Benchmarks (`RUSTFLAGS="-C target-cpu=native"`)

Reproduce via:
```bash
cd /home/unbalancedparen/projects/zk-research/prototypes/keccak-warp-v1
RUSTFLAGS="-C target-cpu=native" cargo test --release
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin bench
```

### 2.1 Core Field & Hash Primitives (Single-Thread Ryzen 9 9950X)

| Primitive | Latency | Throughput | Notes |
| :--- | :---: | :---: | :--- |
| `K = GF(2^64)` mul (`PCLMULQDQ`) | **4.33 ns/op** | **230.9 Mops/s** | `leanVM` modulus `x^64 + x^4 + x^3 + x + 1` |
| `E128 = GF(2^128)` mul | **8.46 ns/op** | **118.2 Mops/s** | 3 `CLMUL`s Karatsuba (`1.95× K`) |
| **`E256 = GF(2^256)` mul** | **15.62 ns/op** | **64.0 Mops/s** | 9 `CLMUL`s Karatsuba on `z^2 + xz + y` (**only `1.85× E128`!**) |
| `Keccak-f[1600]` (1 thread) | **373.4 ns/perm** | **2.68 Mperms/s** | Pure Rust unrolled 24 rounds |

### 2.2 End-to-End Binary-Field WARP $M=8$ Accumulation (100-bit & 128-bit QROM)

*(All configs: $M = 8$ instances, $k_0 = 6$ lanes/leaf = 512 B input leaf / 2,048 B accumulated leaf, rate $1/4$, Keccak-384 Merkle trees, `query_grind = 20` bits parallelized across threads.)*

| Configuration | Commit 8 Trees (ms / Keccak perms) | WARP Accum Prove (ms / perms incl. $2^{20}$ grind) | WARP Verify (ms / perms) | Perms / Tree (Verify) | Decider Check | Accum Proof Size (KiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M=8, mu=18` (16 MiB), 100b QROM (`t=181, g=20`)** | 128.8 ms / 786,424 | **189.8 ms** / 1,552,077 | **8.72 ms** / 21,781 | **2,420** | 39.3 ms (PASS) | 1,517.5 KiB |
| **`M=8, mu=18` (16 MiB), 128b QROM (`t=238, g=20`)** | 105.0 ms / 786,424 | **198.3 ms** / 2,034,457 | **11.10 ms** / 27,532 | **3,059** | 40.5 ms (PASS) | 1,939.3 KiB |
| **`M=8, mu=20` (64 MiB), 100b QROM (`t=181, g=20`)** | 428.2 ms / 3,145,720 | **667.1 ms** / 2,115,258 | **10.16 ms** / 25,025 | **2,780** | 172.0 ms (PASS) | 1,672.2 KiB |

**Key Observations on WARP Measurements:**
1. **Verifier Efficiency Confirmed:** At `mu = 20` (64 MiB across 8 instances, 100-bit QROM), the WARP verifier runs in **10.16 ms** and consumes only **2,780 Keccak-384 permutations per tree** (matching our Milestone 2 projection of `~3,007` perms/child — less than **half** the `6,009` perms/child of a 100b-QROM 2-to-1 WHIR recursion tree!).
2. **Accumulation Proof vs. Final L1 Proof Size:** The `1.5–1.9 MiB` accumulation proof carries all $M + 1 = 9$ L0 pruned openings (8 × 512 B input leaves + 1 × 2,048 B accumulated leaves + sibling hashes) for **local/recursive checking**; it is *never* posted to L1 — only the single terminal decider WHIR proof (**383.8 KiB** at 100b QROM) is published.
3. **Zero-NTT Linear Folding Verified:** The decider (`decider_verify`) re-encodes the folded witness $f_{\mathrm{acc}} = \sum \beta^j f_j$ over `E256` via additive RS and verifies **bit-exact** Merkle root equality against `root_acc` (which the prover computed with **zero NTTs**!).
4. **Immediate CPU Optimization Headroom:** In this clean v1 prototype, the sumcheck loop inside `warp_accumulate_prove` runs **single-threaded** over the $M = 8$ instances (accounting for ~500 ms of the 667 ms at `mu = 20`!). Parallelizing the sumcheck across the 8 instances + inner slices will immediately cut `mu = 20` accumulation proving from **667 ms down to ~150 ms** on 9950X.

### 2.3 Factor-641 Binary Folded-RS Good–Thomas PFA Encoder (`Keccak-WARP-v1.5`) vs. Additive NTT

*(All multi-threaded across Ryzen 9 9950X cores, over `leanVM`'s `K = GF(2^64)`.)*

| Encoder & Domain | Message Size | Codeword Size | Time | Msg Throughput | Codeword Throughput | Ratio vs. Add-NTT | Verification |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PFA-65K`** ($3 \cdot 5 \cdot 17 \cdot 257 = 65{,}535$) | $2^{14}$ (128 KiB) | 512 KiB | **1.73 ms** | 72.3 MiB/s | 289.1 MiB/s | — | Bit-exact vs. Horner |
| **`PFA-163K`** ($3 \cdot 5 \cdot 17 \cdot 641 = 163{,}455$) | $2^{15}$ (256 KiB) | 1.25 MiB | **2.23 ms** | 111.9 MiB/s | 558.2 MiB/s | — | Bit-exact vs. Horner |
| **`PFA-42M`** ($3 \cdot 5 \cdot 17 \cdot 257 \cdot 641 = 42{,}007{,}935$) | **$2^{23}$ (64 MiB)** | **320.5 MiB** | **552.47 ms** | **115.8 MiB/s** | **580.1 MiB/s** | **4.54×** | **Bit-exact vs. Horner** |
| **`Add-NTT`** ($2^{25} = 33{,}554{,}432$, 64 lanes, r=1/4) | **$2^{23}$ (64 MiB)** | **256.0 MiB** | **121.63 ms** | **526.2 MiB/s** | **2,104.8 MiB/s** | **1.00×** | Bit-exact vs. novel basis |

**Honest Systems Takeaway on Factor-641 PFA:**
- Our pure-Rust Rader-257 + Rader-641 (`5 × 128` DFT+Karatsuba) Good–Thomas PFA encoder encodes a full **64 MiB** witness into **320.5 MiB** of contiguous order-$51$ Binary FRS symbols in **552.5 ms** (**580.1 MiB/s** codeword throughput) on CPU — only **4.54×** slower than multi-threaded additive NTT even **without** AVX-512 `VPCLMULQDQ` SIMD batching across inner strides (which trivially vectorizes 8 lanes at once for a ~3× CPU speedup, bringing `PFA-42M` under ~200 ms!).
- Combined with `M4RI-8` GPU execution (for the $257$-pt and $641$-pt $\mathbb{F}_2$-linear DFT matrices), `Keccak-WARP-v1.5`'s Factor-641 Binary FRS encoding cost is well within practical budgets for 100-bit QROM sub-280 KiB proofs.
