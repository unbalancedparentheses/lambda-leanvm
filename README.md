# `lambda-leanvm` — Faster `leanVM` CPU Proving & Verified `lambda-hdl` FPGA/ASIC RTL (Zero Verifier Changes)

Drop-in CPU prover optimizations and clean-sheet Lean 4–verified FPGA/ASIC hardware RTL (built on **[`lambda-hdl`](https://github.com/unbalancedparentheses/lambda-hdl)**) for Ethereum Foundation's **`leanVM`** (strictly standard 24-round Ethereum Keccak-$f[1600]$), with **ZERO changes to EF's verifier or protocol**:

- **`repos/leanVM/` is 100% untouched** (read-only reference).
- **100% bit-for-bit identical proofs (`turbo_proof.to_bytes() == ef_proof.to_bytes()`, `0` byte differences)** verified by EF's unmodified `aggregation::verify` and `verifier::verify_keccak_batch` on both cold and warm runs.
- **Cross-platform CPU-only:** native AVX-512 fast paths, an aarch64 NEON port of the PCS/NTT/Merkle and Keccak GKR (Apple Silicon), and portable fallbacks for Intel AVX2 (`x86-64-v3`) and Intel Mac. The large speedups are AVX-512 only; on Apple Silicon Turbo runs `1.10×`–`1.14×` over EF `experimental` (see *Platform support* below), passing `cargo clippy --workspace --all-targets -- -D warnings` with zero warnings.
- **M16-Synced Verified FPGA/ASIC RTL (`leanvm-hdl/`):** deeply-embedded Lean 4 hardware RTL (`0` `sorry`) + cycle-accurate simulation + Z3 BMC & Unbounded $k$-Induction + CIRCT `firtool` + Verilator + Yosys XC7 synthesis.

---

## 1. Benchmark Summary: `TurboLeanVmProver` vs. EF `stable_prover` & `experimental_prover`

In `leanEthereum/leanVM`, EF maintains two provers for the same protocol/verifier:
- **`stable_prover`** (`crates/stable_prover`): EF's clean, safety-focused reference prover.
- **`experimental_prover`** (`crates/experimental_prover` + `experimental_tiers`): **EF's fastest, heavily SIMD-optimized official prover** (used for all published README benchmarks).

All numbers below are **measured live warm-vs-warm on an AMD Ryzen 9 9950X (16C/32T Zen 5, dual 32 MiB CCD L3, CPU-only)** — zero extrapolations, `0` byte diffs:

### Headline Speedup Ratios (`leanXMSS` `8→1`, `11,200` sigs = 8 × `1,400`-sig leaves + `8→1` recursion)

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
> - **vs. EF `stable_prover`:** **`2.48×–2.68×` faster** (EF `stable` runs at `37%–40%` of our throughput).
> - **vs. EF `experimental_prover` (stock repo):** **`1.24×–1.28×` faster** sequentially (**`-26%` RAM**) and **`1.34×–1.38×` faster** in sustained `8→1` throughput (EF `experimental` runs at `72%–75%` of our throughput).
> - **Prover-only (giving EF `experimental_prover` our exact same continuous pipeline):** **`1.196×` faster** on Rate `1/2` and **`1.153×` faster** on Rate `1/4` (**`-28%` RAM**).

---

## 2. Main Optimizations Found (What Makes It Faster)

A single `8→1` `leanXMSS` tree moves **`~82.5 GiB`** through DRAM (~50% memory-bandwidth-bound on dual-channel DDR5). See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the exact file-by-file map to `repos/leanVM/`.

1. **DRAM & Peak-RAM Reduction (`-26%` to `-28%` RSS) — *AVX-512 only (algorithm is portable, port pending)***
   - **Zero-Write PCS L0 Round 1 (`Pairs::FoldedStack`):** fuses Rounds 1 and 2 in L1d directly from the compact `F64` stack, eliminating the `208–416 MiB` Round-1 DRAM write/read (`r1` ~`2×` faster).
   - **Sparse `K=3` Keccak Witness Checkpointing:** stores every 3rd Keccak round (`~3×` less Keccak witness RAM) and recomputes intermediate rounds in-register on the fly.
   - **Warm-Page Buffer Recycling & Planar `(lo, hi)` `F128` Layout:** eliminates cold page-fault spikes and `F128` deinterleave shuffles.

2. **Two-Rounds-Per-Pass Unreduced Bus GKR (`-20%` to `-28%` on Bus) — *AVX-512 only (algorithm is portable, port pending)***
   - Fuses **two sumcheck rounds per DRAM pass (`4→1` fold)** over `{0, 1, x, x+1, ∞}` (`t = x = F64(2)`, zero-CLMUL grid eval, `9`-mul 2D Karatsuba) with **unreduced bilinear accumulators** (`-67%` field reductions, `38 → 12` base CLMULs) and `MaybeUninit` identity padding-skip.

3. **Keccak GKR Register-Spill & L1d Redesign — *AVX-512 + GFNI/VBMI only (port pending)***
   - **Zero-spill `SkipScratch` (`1.53×` faster on `skip`):** pair-by-pair `extend8`, **`2.75 KiB` L1d-hot `GFNI` `SkipEval`**, fused `Eval_s ∘ CRT`, and `thread_local!` scratch.
   - **Exact char-2 3-product Cyclic-5 identity** (`-20%` multiplications in `quad_sums`), **zero-`s.acc` single-pass `ProductSums`** (`-980 KiB/blk` L1d churn), **quad-row `RowMapsF128`**, and VBMI `vpermb` staging.

4. **Specialized Merkle Hashers, Pre-Decoded Keccak Fill & NT-Streamed AIR — *AVX-512 (execution fixups: all platforms)***
   - Branchless specialized 8-way Merkle leaf hashers (`rw56_pad8` for L0 `leanXMSS`, `rw32_pad0` for WHIR `L1..L4`) + **zero-spill in-place 8-way AVX-512 Keccak-$f[1600]$** (`<= 31` live ZMMs).
   - Per-PC **pre-decoded Keccak column fill**, fused execution fixups (all platforms), paired 2-row `PackedEq` in PCS OOD/opening, and **non-temporal streaming stores (`_mm512_stream_si512`)** in `> 8 MiB` AIR buffers.

5. **Topology-Aware Phase-Staggered Continuous `8→1` Pipeline (`+10%` to `+15%` sustained throughput) — *All platforms (AMD / Intel / macOS)***
   - Runs `2–4` persistent, cache-domain-pinned workers (multi-CCD AMD, disjoint physical cores on Intel Linux, `parallel::set_num_threads` on macOS Apple Silicon) with **priority `REC`-first work-stealing** and **`~400 ms` phase staggering** (`99.93%` scheduling efficiency).

### Platform support (what runs where)

`leanvm-cpu-turbo/build.rs` sets `cfg(turbo_avx512)` on x86-64 with AVX-512F + AVX-512BW + GFNI + VPCLMULQDQ, and `cfg(turbo_neon)` on aarch64 with AES (`PMULL`) + SHA3 (`EOR3`/`BCAX`/`XAR`).

| Path | AVX-512 | Apple Silicon (NEON) | Other (AVX2, Intel Mac) |
| :--- | :---: | :---: | :---: |
| PCS commit/open, Merkle (`pcs_turbo`, `ntt_turbo`) | Turbo | Turbo, via `simd512` (AVX-512 subset on NEON); Merkle hashing three states a permutation on performance cores (two-way `XAR` NEON + one scalar), two-way on efficiency cores | EF |
| NTT | Turbo (fused with Merkle hashing) | EF's in-place NTT, rows hashed after it (Turbo's fused AVX-512-shaped NTT ran at `0.67–0.78×` EF's on NEON) | EF |
| Keccak GKR prover | Turbo (`gkr_turbo`) | `gkr_neon` (byte-identical port of EF's, `EOR3` digit-bucket sums) | EF |
| Keccak witness (`K=3` checkpoints), two-round Bus GKR | Turbo | EF (port pending) | EF |
| Pipeline, execution fixups | all | all | all |

On macOS the Turbo PCS keeps the whole codeword, as EF does there (`REBUILD_OVER_STORE` is false), instead of rebuilding queried rows.

Measured 2026-11-29, warm 1,400-sig leaf, `0` byte differences on both machines:

| Machine | Rate | EF `stable` | EF `experimental` | Turbo | Turbo vs `experimental` |
| :--- | :---: | ---: | ---: | ---: | :---: |
| Ryzen 9 9950X3D (AVX-512) | `1/2` | `1.111 s` | `0.565 s` | `0.494 s` | `1.14×` |
| Ryzen 9 9950X3D (AVX-512) | `1/4` | `1.457 s` | `0.666 s` | `0.586 s` | `1.14×` |
| Apple M5 Max (NEON) | `1/2` | `0.819 s` | `0.801 s` | `0.725 s` | `1.10×` |
| Apple M5 Max (NEON) | `1/4` | `1.020 s` | `1.122 s` | `0.982 s` | `1.14×` |

Apple Silicon: medians of 3 interleaved rounds × 8 warm runs (`PHASES=1`); EF `stable` from EF's `leanvm-bench` (one thread per physical core). 8→1 recursion: `1.21×`. `WORKER_THREADS=18` (every core; EF reserves one) speeds both provers ~5% more. Turbo's x86 lead comes from memory-bound phases (witness 103 ms, Bus GKR 83 ms on EF x86) that EF already runs fast on the Mac (17 ms, ~35 ms), so porting those gains little there.

---

## 3. Formally Verified FPGA/ASIC Prover RTL ([`leanvm-hdl/`](leanvm-hdl/), Built on `lambda-hdl`)

Clean-sheet, deeply-embedded Lean 4 hardware RTL built on **[`lambda-hdl`](https://github.com/unbalancedparentheses/lambda-hdl)** (`0` `sorry`) and **synced directly to our M16 CPU prover architecture**:

| Unit | File | Mirrors M16 CPU Stage | Verification Status |
| :--- | :--- | :--- | :--- |
| **Unit 1** | [`LeanVMHDL/FieldTower.lean`](leanvm-hdl/LeanVMHDL/FieldTower.lean) | `MulKPipe`, `MulEPipe`, M13 **`UnreducedEAccPipe`** (`-67%` reductions) | Lean kernel proofs (all EF `K_VECTORS`/`E_VECTORS`) + Lean sim + CIRCT `firtool` |
| **Unit 2** | [`LeanVMHDL/AffineGFNI.lean`](leanvm-hdl/LeanVMHDL/AffineGFNI.lean) | `GF2P8Affine`, `GF2P8Mul`, `RMFEPackProduct`, M5–M13 **`Cyclic5Quad3`** (`-20%` `E`-muls), **`SkipEvalGFNI`** | Lean kernel proofs + Yosys LEC (`Direct ≡ firtool`) + mutant rejected |
| **Unit 3** | [`LeanVMHDL/KeccakPipe.lean`](leanvm-hdl/LeanVMHDL/KeccakPipe.lean) | `KeccakRoundStage`, M5–M16 **`KeccakK3WitnessCore`** (`K=3` taps), M16 **`MerkleLeafHashCore`** (`rw56_pad8`/`rw32_pad0`) | Lean Ethereum Keccak-256 proof + Z3 BMC & $k$-Induction `unsat` + 3-way Verilator cosim |
| **Unit 4** | [`LeanVMHDL/FoldedStackL0.lean`](leanvm-hdl/LeanVMHDL/FoldedStackL0.lean) | M13 **Zero-Write PCS L0 Round-1/Round-2 Fused Fold** (`F64` stack -> planar `E`, 0 Round-1 HBM writes) | Lean equivalence proof + 3-way Verilator cosim |
| **Unit 5** | [`LeanVMHDL/BusGkr2Round.lean`](leanvm-hdl/LeanVMHDL/BusGkr2Round.lean) | M12/M13 **Two-Rounds-Per-Pass `4→1` Bus GKR** (`BusGridEvalX` zero-CLMUL + `BusFold4To1`) | Lean equivalence proof + Yosys LEC + 3-way Verilator cosim |
| **Unit 6** | [`LeanVMHDL/AdditiveNTT.lean`](leanvm-hdl/LeanVMHDL/AdditiveNTT.lean) | `AdditiveNTTButterfly` (`1 butterfly/cycle` over `GF(2^64)`) | Lean proof + 3-way Verilator cosim |
| **Unit 7** | [`LeanVMHDL/ProverTile.lean`](leanvm-hdl/LeanVMHDL/ProverTile.lean) | Z3-verified **`LeanVMStreamCtrl`** + **`LeanVMProverTile`** + **`LeanVMAxiHbmShell`** (`2 × RAMB36E1`) + autonomous **`LeanVMHbmProverTop`** | **`17/17`** pure Lean axiom audit + **`6/6`** Z3 `unsat` + **`6/6`** Yosys LEC + 3-way Verilator batch cosim |

See [`leanvm-hdl/README.md`](leanvm-hdl/README.md) and [`notes/fpga/`](notes/fpga/) for full details.

---

## 4. Quick Start & Verification

```bash
# 0. Fresh clone bootstrap (clones read-only repos/leanVM @ 0884f60; add --hdl for repos/lambda-hdl)
./scripts/setup.sh

# 1. One-command CPU side-by-side comparison (checks repos/leanVM untouched + tests + 0-byte-diff)
./scripts/bench.sh --quick --check-patches         # ~15s quick table
./scripts/bench.sh --xmss                          # Full leanXMSS Rate 1/2 & 1/4 + RSS + trees
./scripts/bench.sh --full --md bench.md --json bench.json

# 2. Build & benchmark PGO + panic=abort binaries (0 PGO warnings, Linux & macOS supported)
./scripts/build_pgo.sh
./scripts/bench.sh --xmss --pgo

# 3. Verify leanvm-hdl hardware golden models (zero-toolchain Python, <1s)
python3 leanvm-hdl/scripts/verify_models.py

# 4. Full Lean 4 + Z3 + CIRCT firtool + Verilator + Yosys hardware flow (after ./scripts/setup.sh --hdl)
nix develop repos/lambda-hdl --command make -C leanvm-hdl all
```

### Reports, Architecture & Upstream PR Patches
- Architecture map (EF files -> Turbo files & RTL): [`ARCHITECTURE.md`](ARCHITECTURE.md)
- Live 9950X benchmark log (`stable`, `experimental`, and `TurboLeanVmProver`): [`notes/live-cpu-benchmark-9950x.md`](notes/live-cpu-benchmark-9950x.md)
- Milestone reports (M2–M16): [`notes/milestones/`](notes/milestones/) (latest: [`track1-cpu-turbo-m16.md`](notes/milestones/track1-cpu-turbo-m16.md))
- Ready-to-apply upstream PR patches for `leanEthereum/leanVM`: [`upstream-prs/`](upstream-prs/README.md) (5 surgical patches verified with `git -C repos/leanVM apply --check`)
- FPGA/ASIC architecture & synthesis notes: [`notes/fpga/`](notes/fpga/)

---

## 5. Repository Layout

```text
lambda-leanvm/
├── README.md
├── ARCHITECTURE.md         # File-by-file map: repos/leanVM -> leanvm-cpu-turbo & leanvm-hdl
├── CHANGELOG.md
├── LICENSE-MIT / LICENSE-APACHE
├── .github/workflows/ci.yml
├── leanvm-cpu-turbo/       # Drop-in byte-identical leanVM CPU prover (M16: AVX-512 kernels, NEON PCS/GKR port; portable fallbacks delegate to EF)
├── leanvm-hdl/             # Formally verified Lean 4 / lambda-hdl FPGA & ASIC prover RTL (M16-synced)
├── upstream-prs/           # 5 dry-run verified surgical PR patches for leanEthereum/leanVM
├── scripts/                # setup.sh (fresh clone), bench.sh / compare.py, build_pgo.sh
├── notes/                  # live-cpu-benchmark-9950x.md, notes/milestones/ (M2-M16), notes/fpga/
└── repos/                  # Read-only upstream reference repos (gitignored; repos/leanVM untouched)
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), matching `leanEthereum/leanVM`.
