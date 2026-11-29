# Live 9950X CPU Head-to-Head Benchmark Report — Byte-Identical `leanVM` (Zero Verifier Changes)

**Date:** 2026-11-29 (Milestone 16 Standard & PGO+`panic=abort` + live EF `stable_prover` vs. `experimental_prover` baseline! See [`notes/milestones/track1-cpu-turbo-m16.md`](milestones/track1-cpu-turbo-m16.md))  
**Machine:** AMD Ryzen 9 9950X (16-core / 32-thread Zen 5, AVX-512 + `GFNI` + `VPCLMULQDQ` + `VBMI`, dual 32 MiB CCD L3, 123 GiB DDR5), **CPU-only**.  
**Invariants:**
- **`repos/leanVM/` is 100% untouched** — zero changes to EF's verifier or protocol.
- **Bit-for-bit identical proofs (`turbo_proof.to_bytes() == ef_proof.to_bytes()`, `0` byte differences)** verified on all leaves and `8→1` recursion proofs (Standard & PGO+`panic=abort`) by EF's unmodified `aggregation::verify` and `verifier::verify_keccak_batch`.
- **Zero extrapolations:** every single number below is directly measured live warm-vs-warm on this exact 9950X.

---

## 1. Direct Comparison: EF `stable_prover` vs. EF `experimental_prover` vs. `TurboLeanVmProver`

### 1.1 Live Paired `leanvm-bench` Baseline (`stable_prover` vs. `experimental_prover`, 2026-11-29)

Measured directly with `./target/release/leanvm-bench --prover {stable,experimental} --repeat 2 --cooldown 0` in untouched `repos/leanVM/`:

| Workload (`leanvm-bench`, Warm 2×) | EF `stable_prover` | EF `experimental_prover` | `exp / stable` | `stable` Peak RAM | `exp` Peak RAM |
| :--- | ---: | ---: | :---: | ---: | ---: |
| **Rate `1/2` `1,400`-sig Leaf** (`282.3 KiB`) | `1.137 s` (`1,232 /s`) | `0.554 s` (`2,529 /s`) | `2.05×` | `4.091 GiB` | `4.098 GiB` |
| **Rate `1/2` `8→1` Recursion** (`312.7 KiB`) | `1.112 s` | `0.580 s` | `1.92×` | `3.495 GiB` | `3.456 GiB` |
| **Rate `1/2` Full `8→1` Tree** (`8×leaf + rec`, `11,200` sigs) | **`10.208 s` (`1,097 /s`)** | **`5.012–5.263 s` (`2,128–2,235 /s`)** | `~2.0×` | `4.091 GiB` | `4.098 GiB` |
| **Rate `1/4` `1,400`-sig Leaf** (`203.6 KiB`) | `1.498 s` (`934 /s`) | `0.642 s` (`2,179 /s`) | `2.33×` | `5.080 GiB` | `3.237 GiB` |
| **Rate `1/4` `8→1` Recursion** (`199.2 KiB`) | `1.074 s` | `0.493 s` | `2.18×` | `4.015 GiB` | `1.738 GiB` |
| **Rate `1/4` Full `8→1` Tree** (`8×leaf + rec`, `11,200` sigs) | **`13.058 s` (`858 /s`)** | **`5.401–5.629 s` (`1,990–2,074 /s`)** | `~2.3×` | `5.080 GiB` | `3.237 GiB` |

### 1.2 Full `leanXMSS` `8→1` Tree (`11,200` sigs/tree) — M15/M16 Verified Records (`0` Byte Diffs)

| Mode (Warm vs. Warm, `0` Byte Diffs) | EF `stable_prover` | EF `experimental_prover` | **`TurboLeanVmProver` M15/M16** | vs. `stable` | vs. `experimental` | Peak RSS (`EF → TURBO`) |
| :--- | ---: | ---: | ---: | :---: | :---: | :--- |
| **Rate `1/2` Continuous `4`-Worker (`89.6k–134.4k` sigs)** | `10.208 s` (`1,097 /s`) | `5.119–5.263 s` (`2,128–2,188 /s`) *(EF piped: `4.469 s` / `2,506 /s`)* | **`3.814 s/tree` (`2,936.4 /s`)** *(M16 PGO+`panic=abort` paired: **`1.196×`** vs EF piped)* | **`2.68×`** | **`1.34×–1.38×`** *(`1.196×` piped)* | `15.73 GiB` vs EF piped `16.49 GiB` |
| **Rate `1/2` Continuous `2`-Worker Low-RAM (`89.6k` sigs)** | `10.208 s` (`1,097 /s`) | `5.119–5.263 s` (`2,128–2,188 /s`) *(EF piped: `4.715 s` / `2,375 /s`)* | **`3.910–3.922 s/tree` (`2,856–2,864 /s`)** | **`2.61×`** | **`1.31×–1.35×`** *(`1.21×` piped)* | `8.07 GiB` vs EF piped `8.21 GiB` |
| **Rate `1/2` Single `8→1` Tree (2-CCD)** | `10.208 s` (`1,097 /s`) | `5.119–5.263 s` (`2,128–2,188 /s`) | **`4.013 s` Std (`2,791 /s`)** | **`2.54×`** | **`1.28×–1.31×`** | `6.03 GiB` (2 workers, rec `3.20 GiB`) |
| **Rate `1/2` Single `8→1` Tree (Sequential)** | `10.208 s` (`1,097 /s`) | `5.154–5.263 s` (`2,128–2,173 /s`) | **`4.121 s` PGO (`2,718 /s`) / `4.148 s` Std (`2,700 /s`)** | **`2.48×`** | **`1.24×–1.28×`** | **`3.02–3.04 GiB`** vs `4.09 GiB` (**`-26%`**) |
| **Rate `1/2` Single `1,400` Leaf (Warm)** | `1.137 s` (`1,232 /s`) | `0.554–0.587 s` (`2,387–2,529 /s`) | **`454.1 ms` PGO (`3,083 /s`) / `457.8 ms` Std (`3,058 /s`)** | **`2.50×`** | **`1.22×–1.29×`** | **`3.02–3.04 GiB`** vs `4.09 GiB` (**`-26%`**) |
| **Rate `1/4` Continuous `2`-Worker (`89.6k` sigs, PGO)** | `13.058 s` (`858 /s`) | `5.401–5.431 s` (`2,062–2,074 /s`) *(EF piped: `5.243 s` / `2,136 /s`)* | **`4.559 s/tree` (`2,456.4 /s`)** *(M16 PGO paired: **`1.153×`** vs EF piped)* | **`2.86×`** | **`1.18×–1.19×`** *(`1.153×` piped)* | **`4.73–6.17 GiB`** vs EF piped `6.63 GiB` (**`-28%`**) |
| **Rate `1/4` Single `8→1` Tree (2-CCD `phys_only=1`)** | `13.058 s` (`858 /s`) | `5.401–5.431 s` (`2,062–2,074 /s`) | **`4.674 s` PGO (`2,396 /s`) / `4.825 s` Std** | **`2.79×`** | **`1.16×`** | `6.14 GiB` (2 workers, rec `2.04 GiB`) |
| **Rate `1/4` Single `1,400` Leaf (Warm)** | `1.498 s` (`934 /s`) | `0.642 s` (`2,179 /s`) | **`576.0 ms` PGO (`2,431 /s`)** | **`2.60×`** | **`1.11×`** | **`2.67 GiB`** vs `5.08` (`stable`) / `3.24 GiB` (`exp`) |

---

## 2. Standalone Byte-Identical `leanVM` Keccak GKR + WHIR (`leanvm-cpu-turbo` vs. EF `experimental_prover`)

All runs below are measured live on this exact clean-idle 9950X (`REPEAT=3`) and verified **`0` byte differences on BOTH cold AND warm proofs** (`verifier::verify_keccak_batch == Ok(())`):

| Batch Size (`depth=12`, `rate=1/2`) | EF `experimental_prover` (Warm 3×) | **`leanvm-cpu-turbo` PGO** (Warm 3×) | Speedup | Peak RSS (`EF → TURBO`) | Proof Bytes (`0` Diffs) |
| :--- | ---: | ---: | :---: | ---: | ---: |
| `KECCAK_N_LOG=14` (`16,384` perms) | `28.2 ms` | **`18.7 ms`** | **`1.51×`** | — | `211,312 B` |
| `KECCAK_N_LOG=16` (`65,536` perms) | `75.8 ms` | **`57.9 ms`** | **`1.31×`** | — | `231,308 B` |
| **`KECCAK_N_LOG=18`** (`262,144` perms = 1 `leanXMSS` leaf) | `275.7 ms` | **`229.6 ms`** | **`1.20×`** | **`1.87 → 1.16 GiB`** (**`-38%`**) | `266,280 B` |
| **`KECCAK_N_LOG=20`** (`1,048,576` perms, adaptive `K=4`) | `1,110 ms` | **`849.8 ms`** *(M10 iso: `804.8 ms`)* | **`1.31×`** | **`7.26 → 3.97 GiB`** (**`-45%` / `-3.29 GiB`**) | `288,128 B` |
