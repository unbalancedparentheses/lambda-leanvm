# `lambda-leanvm` — Faster `leanVM` CPU Proving & Verified Sparkle FPGA RTL (Zero Verifier Changes)

Drop-in CPU prover optimizations and Lean 4–verified FPGA/ASIC RTL for Ethereum Foundation's **`leanVM`** (strictly standard 24-round Ethereum Keccak-$f[1600]$), with **ZERO changes to EF's verifier or protocol**:

- **`repos/leanVM/` is 100% untouched** (read-only reference).
- **100% bit-for-bit identical proofs (`turbo_proof.to_bytes() == ef_proof.to_bytes()`, `0` byte differences)** verified by EF's unmodified `aggregation::verify` and `verifier::verify_keccak_batch` on both cold and warm runs.
- **Cross-platform CPU-only:** native AVX-512 fast paths + clean portable fallbacks for Intel AVX2 (`x86-64-v3`) and macOS (Apple Silicon & Intel Mac), with zero compiler or PGO warnings.

---

## 1. Benchmark Summary: `TurboLeanVmProver` vs. EF `stable_prover` & `experimental_prover`

In `leanEthereum/leanVM`, EF maintains two provers for the same protocol/verifier:
- **`stable_prover`** (`crates/stable_prover`): EF's clean, safety-focused reference prover.
- **`experimental_prover`** (`crates/experimental_prover` + `experimental_tiers`): **EF's fastest, heavily SIMD-optimized official prover** (used for all published README benchmarks).

All numbers below are **measured live warm-vs-warm on an AMD Ryzen 9 9950X (16C/32T Zen 5, dual 32 MiB CCD L3, CPU-only)** — zero extrapolations, `0` byte diffs:

### 1.1 Headline Speedup Ratios (`leanXMSS` `8→1`, `11,200` sigs = 8 × `1,400`-sig leaves + `8→1` recursion)

| Comparison (`0` Byte Diffs, Warm vs. Warm) | EF `stable_prover` | EF `experimental_prover` | **`TurboLeanVmProver` (Ours)** | Speedup vs. `stable` | Speedup vs. `experimental` | Peak RAM |
| :--- | ---: | ---: | ---: | :---: | :---: | :--- |
| **Rate `1/2` — Sustained `8→1` (`4`-worker continuous pipeline)** | `10.21 s` (`1,097 /s`) | `5.12–5.26 s` (`2,128–2,188 /s`) *(in our pipeline: `4.47 s` / `2,506 /s`)* | **`3.814 s/tree` (`2,936 sigs/s`)** *(M16 PGO+`panic=abort` paired: **`1.196×`** vs EF piped)* | **`2.68×`** | **`1.34×–1.38×`** *(`1.196×` prover-only piped)* | `15.73 GiB` *(4 workers vs EF piped `16.49 GiB`)* |
| **Rate `1/2` — Low-RAM `8→1` (`2`-worker continuous pipeline)** | `10.21 s` (`1,097 /s`) | `5.12–5.26 s` (`2,128–2,188 /s`) *(in our pipeline: `4.72 s` / `2,375 /s`)* | **`3.910–3.922 s/tree` (`2,856–2,864 sigs/s`)** | **`2.61×`** | **`1.31×–1.35×`** *(`1.21×` prover-only piped)* | `8.07 GiB` *(2 workers vs EF piped `8.21 GiB`)* |
| **Rate `1/2` — Single `8→1` Tree (Sequential, no pipelining)** | `10.21 s` (`1,097 /s`) | `5.15–5.26 s` (`2,128–2,173 /s`) | **`4.121 s` PGO (`2,718 sigs/s`)** / `4.148 s` Std | **`2.48×`** | **`1.24×–1.28×`** | **`3.02 GiB`** vs `4.09 GiB` (**`-26%`**) |
| **Rate `1/2` — Single `1,400`-sig Leaf (Warm)** | `1.137 s` (`1,232 /s`) | `0.554–0.587 s` (`2,387–2,529 /s`) | **`0.454 s` PGO (`3,083 sigs/s`)** / `0.458 s` Std | **`2.50×`** | **`1.22×–1.29×`** | **`3.02 GiB`** vs `4.09 GiB` (**`-26%`**) |
| **Rate `1/4` — Sustained `8→1` (`2`-worker continuous pipeline)** | `13.06 s` (`858 /s`) | `5.40–5.43 s` (`2,062–2,074 /s`) *(in our pipeline: `5.24 s` / `2,136 /s`)* | **`4.559 s/tree` PGO (`2,456 sigs/s`)** *(M16 PGO paired: **`1.153×`** vs EF piped)* | **`2.86×`** | **`1.18×–1.19×`** *(`1.153×` prover-only piped)* | **`4.73–6.17 GiB`** vs EF piped `6.63 GiB` (**`-28%`**) |
| **Rate `1/4` — Single `1,400`-sig Leaf (Warm)** | `1.498 s` (`934 /s`) | `0.642 s` (`2,179 /s`) | **`0.576 s` PGO (`2,431 sigs/s`)** | **`2.60×`** | **`1.11×`** | **`2.67 GiB`** vs `5.08` (`stable`) / `3.24 GiB` (`exp`) |
| **Standalone `KECCAK_N_LOG=14 / 18 / 20` (Rate `1/2`)** | — | `28.2 / 275.7 / 1,110 ms` | **`18.7 / 229.6 / 849.8 ms` PGO** | — | **`1.51× / 1.20× / 1.31×`** | **`3.97 GiB`** vs `7.26 GiB` at `N=20` (**`-45%`**) |

> **Reading the ratios both ways (Rate `1/2` `8→1`):**
> - **vs. EF `stable_prover`:** we are **`2.48×–2.68×` faster** (EF `stable` runs at `37%–40%` of our speed).
> - **vs. EF `experimental_prover` (stock repo):** we are **`1.24×–1.28×` faster** sequentially (with **`-26%` less RAM**) and **`1.34×–1.38×` faster** in sustained `8→1` throughput (EF `experimental` runs at `72%–75%` of our speed).
> - **Prover-only (giving EF `experimental_prover` our exact same continuous pipeline):** we are still **`1.196×` faster** on Rate `1/2` and **`1.153×` faster** on Rate `1/4` (with **`-28%` less RAM**).

---

## 2. Main Optimizations Found (What Makes It Faster)

A single `8→1` `leanXMSS` tree streams **`~82.5 GiB`** through DRAM (~50% memory-bandwidth-bound on dual-channel DDR5). Our gains come from five main areas — most of which are **algorithmic / universal** (helping Apple Silicon, Intel, and AMD alike), paired with AVX-512 fast paths:

1. **DRAM & Peak-RAM Reduction (`-26%` to `-28%` RSS) — *Universal***
   - **Zero-Write PCS L0 Round 1 (`Pairs::FoldedStack`):** eliminates writing a `208–416 MiB` `F128` Round-1 folded buffer to DRAM by fusing Rounds 1 and 2 in L1d directly from the compact `F64` stack (`r1` ~`2×` faster).
   - **Sparse `K=3` Keccak Witness Checkpointing:** stores every 3rd Keccak round (`~3×` less Keccak witness RAM) and recomputes intermediate rounds in-register on the fly.
   - **Warm-Page Buffer Recycling & Planar `(lo, hi)` `F128` Layout:** eliminates cold page-fault spikes between consecutive proofs and avoids `F128` deinterleave shuffles.

2. **Two-Rounds-Per-Pass Unreduced Bus GKR (`-20%` to `-28%` on Bus) — *Universal***
   - Fuses **two sumcheck rounds per DRAM pass (`4→1` fold)** over `{0, 1, x, x+1, ∞}` (`t = x = F64(2)`, zero-CLMUL grid evaluation, `9`-mul 2D Karatsuba) with **unreduced bilinear accumulators** (`-67%` field reductions, `38 → 12` base CLMULs) and `MaybeUninit` identity padding-skip.

3. **Keccak GKR Register-Spill & L1d Redesign — *Universal + AVX-512/GFNI/VBMI***
   - **Zero-spill `SkipScratch` (`1.53×` faster on `skip`):** pair-by-pair `extend8` (peak `17–21` ZMMs instead of spilling 48 to stack), **`2.75 KiB` L1d-hot `GFNI` `SkipEval`**, fused `Eval_s ∘ CRT`, and `thread_local!` scratch.
   - **Exact char-2 3-product Cyclic-5 identity** (`-20%` multiplications in `quad_sums`), **zero-`s.acc` single-pass `ProductSums`** (`-980 KiB/blk` L1d churn), **quad-row `RowMapsF128`** (`-50%` GFNI broadcasts), and VBMI `vpermb` staging.

4. **Specialized Merkle Hashers, Pre-Decoded Keccak Fill & NT-Streamed AIR — *Universal + AVX-512***
   - Branchless specialized 8-way Merkle leaf hashers (`rw56_pad8` for L0 `leanXMSS`, `rw32_pad0` for WHIR `L1..L4`) + **zero-spill in-place 8-way AVX-512 Keccak-$f[1600]$** (`<= 31` live ZMMs).
   - Universal per-PC **pre-decoded Keccak column fill**, fused execution fixups, paired 2-row `PackedEq` in PCS OOD/opening, and **non-temporal streaming stores (`_mm512_stream_si512`)** in `> 8 MiB` AIR buffers.

5. **Topology-Aware Phase-Staggered Continuous `8→1` Pipeline (`+10%` to `+15%` sustained throughput) — *Universal (AMD / Intel / macOS)***
   - Runs `2–4` persistent, cache-domain-pinned workers (multi-CCD on AMD, disjoint physical cores on single-LLC Intel, partitioned thread pools via `parallel::set_num_threads` on macOS Apple Silicon) with **priority `REC`-first work-stealing** and **`~400 ms` phase staggering** so compute-bound Keccak GKR overlaps DDR5-bound Bus/PCS stages (`99.93%` scheduling efficiency). Even running unmodified EF `experimental_prover` inside this pipeline lifts it from `~2,150` → **`2,506 sigs/s`**.

---

## 3. Lean 4 / Sparkle HDL FPGA & ASIC Prover Core ([`leanvm-sparkle/`](leanvm-sparkle/))

In addition to the CPU prover, [`leanvm-sparkle/`](leanvm-sparkle/) contains our **Lean 4–verified hardware RTL prototype** built against **`Verilean/sparkle`** (`leanprover/lean4:v4.32.1`), targeting `leanVM`'s exact algebraic fields and prover bottlenecks:

| Unit | File | Target `leanVM` Bottleneck | Throughput / Latency |
| :--- | :--- | :--- | :--- |
| **Unit 1** | [`LeanVMSparkle/FieldTower.lean`](leanvm-sparkle/LeanVMSparkle/FieldTower.lean) | `K = GF(2^64)` & `E = GF(2^128)` tower arithmetic (NTT, sumcheck, WHIR fold) | 1 `K`-mul/cycle (2-stage), 1 `E`-mul/cycle (3-stage) |
| **Unit 2** | [`LeanVMSparkle/AffineGFNI.lean`](leanvm-sparkle/LeanVMSparkle/AffineGFNI.lean) | Keccak GKR `table_maps` & `products_gfni` (55%+ of Keccak GKR CPU time) | 1 `8×8` affine byte-map/cycle; 1 full 6-pt RMFE product/cycle |
| **Unit 3** | [`LeanVMSparkle/KeccakPipe.lean`](leanvm-sparkle/LeanVMSparkle/KeccakPipe.lean) | Keccak-$f[1600]$ witness gen (`depth=12` tap) + WHIR Merkle hashing | 1 full Keccak-$f[1600]$/cycle (24-stage, 0-gate `rho`/`pi`) |

See [`leanvm-sparkle/README.md`](leanvm-sparkle/README.md) and [`notes/fpga/`](notes/fpga/) (`track3-sparkle-fpga-asic.md`, synthesis, prover tile, and FPGA shell reports) for full details and Verilator/FPGA shell results.

---

## 4. Quick Start & Verification

```bash
# 1. One-command CPU side-by-side comparison (checks repos/leanVM untouched + tests + 0-byte-diff)
./scripts/bench.sh --quick --check-patches         # ~15s quick table
./scripts/bench.sh --xmss                          # Full leanXMSS Rate 1/2 & 1/4 + RSS + trees
./scripts/bench.sh --full --md bench.md --json bench.json

# 2. Build & benchmark PGO + panic=abort binaries (0 PGO warnings, Linux & macOS supported)
./scripts/build_pgo.sh
./scripts/bench.sh --xmss --pgo

# 3. Verify Sparkle FPGA golden models against leanVM test vectors (zero-toolchain Python)
python3 leanvm-sparkle/scripts/verify_models.py
```

### Reports & Upstream PR Patches
- Latest CPU milestone report: [`notes/track1-cpu-turbo-m16.md`](notes/track1-cpu-turbo-m16.md) (full M2–M16 history in [`notes/`](notes/))
- Live 9950X benchmark log (`stable`, `experimental`, and `TurboLeanVmProver`): [`notes/live-cpu-benchmark-9950x.md`](notes/live-cpu-benchmark-9950x.md)
- Ready-to-apply upstream PR patches for `leanEthereum/leanVM`: [`upstream-prs/`](upstream-prs/README.md) (5 surgical patches verified with `git -C repos/leanVM apply --check`)
- Sparkle FPGA/ASIC architecture & milestone notes: [`notes/fpga/`](notes/fpga/)

---

## 5. Repository Layout

```text
lambda-leanvm/
├── README.md
├── CHANGELOG.md
├── leanvm-cpu-turbo/       # Drop-in byte-identical leanVM CPU prover (M16: AVX-512 + portable Intel/macOS)
├── leanvm-sparkle/         # Lean 4 / Sparkle HDL FPGA & ASIC prover RTL targeting leanVM
├── upstream-prs/           # 5 dry-run verified surgical PR patches for leanEthereum/leanVM
├── scripts/                # One-command verify/bench (bench.sh) & PGO build (build_pgo.sh)
├── notes/                  # CPU milestone reports (M2–M16), 9950X benchmark log, and notes/fpga/
└── repos/                  # Read-only upstream reference repos (gitignored; repos/leanVM untouched)
```
