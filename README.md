# `lambda-leanvm` — Faster `leanVM` CPU Proving & Verified `lambda-hdl` FPGA/ASIC RTL (Zero Verifier Changes)

Drop-in CPU prover optimizations and clean-sheet Lean 4–verified FPGA/ASIC hardware RTL (built on **[`lambda-hdl`](https://github.com/unbalancedparentheses/lambda-hdl)**) for Ethereum Foundation's **`leanVM`** (strictly standard 24-round Ethereum Keccak-$f[1600]$), with **ZERO changes to EF's verifier or protocol**:

- **`repos/leanVM/` is 100% untouched** (read-only reference).
- **100% bit-for-bit identical proofs (`turbo_proof.to_bytes() == ef_proof.to_bytes()`, `0` byte differences)** verified by EF's unmodified `aggregation::verify` and `verifier::verify_keccak_batch` on both cold and warm runs.
- **Cross-platform CPU-only:** native AVX-512 fast paths, an aarch64 NEON port of the PCS/NTT/Merkle and Keccak GKR (Apple Silicon), and portable fallbacks for Intel AVX2 (`x86-64-v3`) and Intel Mac. The large speedups are AVX-512 only; on Apple Silicon Turbo runs `1.10×`–`1.14×` over EF `experimental` (see *Platform support* below), passing `cargo clippy --workspace --all-targets -- -D warnings` with zero warnings.
- **M16-Synced Verified FPGA/ASIC RTL (`leanvm-hdl/`, 33 Designs on `lambda-hdl v0.18.0`):** Pure Lean 4 kernel theorems (`21/21`, `[propext, Quot.sound]` ONLY) + `16/16` Z3 safety proofs (`unsat`) + `10/10` Z3 reachability covers (`sat`) + `20/20` **unbounded** ($\forall t \ge 0$) ABC `dprove`/PDR RTL & ECP5 Gate-Level LECs + real Lattice ECP5-85F post-route Fmax (`363 MHz` `SkipEvalGFNI`, `266 MHz` AXI4-Burst HBM2 DMA) + Xilinx UltraScale+ VU47P `2 × URAM288` (`64 KiB`, `0` LUTs) & PG276 HBM2 IP + SkyWater `sky130` 130 nm ASIC synthesis & formal LEC + live Rust ↔ Verilator/FPGA AXI4/HBM2 proof offload (`0` bit diffs).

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

## 3. Formally Verified FPGA & 130 nm ASIC Prover RTL ([`leanvm-hdl/`](leanvm-hdl/), Built on `lambda-hdl v0.18.0`)

Clean-sheet, deeply-embedded Lean 4 hardware RTL (**33 verified designs**, `0` `sorry`, built on **[`lambda-hdl v0.18.0`](https://github.com/unbalancedparentheses/lambda-hdl)**) synced 1:1 with our M16 CPU prover and verified end-to-end against live EF `leanXMSS` proofs:

| Subsystem | Lean 4 Module | Key Hardware Units & Throughput | Verification & Measured Silicon/FPGA Metrics |
| :--- | :--- | :--- | :--- |
| **Field Tower** | [`FieldTower.lean`](leanvm-hdl/LeanVMHDL/FieldTower.lean) | `MulKPipe`, `MulEPipe`, M13 **`UnreducedEAccPipe`** (`-67%` reductions, `1 mul/cyc`) | Lean kernel EF `K`/`E` proofs + `sky130` ASIC: `4,637` cells (`0.0328 mm²`) |
| **Affine / GFNI** | [`AffineGFNI.lean`](leanvm-hdl/LeanVMHDL/AffineGFNI.lean) | `GF2P8Affine`, `GF2P8Mul`, M5–M13 **`Cyclic5Quad3`**, **`SkipEvalGFNI`** | Unbounded PDR RTL & Gate LEC + ECP5 **`363.37 MHz`** + `sky130` `8,572 µm²` (`UNB-PROVED`) |
| **Keccak `K=3` & `Pipe24`** | [`KeccakPipe.lean`](leanvm-hdl/LeanVMHDL/KeccakPipe.lean), [`KeccakPipe24.lean`](leanvm-hdl/LeanVMHDL/KeccakPipe24.lean) | **`KeccakPipe24`** (`1 perm/cyc`, 24-stage unrolled), **`MerkleNodeHashPipe`** (`1 parent/cyc`), **`MerkleTreeReducer`**, bit-exact EF **`FiatShamirSponge`** | Z3 `unsat` + `sat` covers + `256`-leaf live Merkle tree & EF duplex transcript on RTL (`0` bit diffs) |
| **PCS / Bus / NTT** | [`FoldedStackL0.lean`](leanvm-hdl/LeanVMHDL/FoldedStackL0.lean), [`BusGkr2Round.lean`](leanvm-hdl/LeanVMHDL/BusGkr2Round.lean), [`AdditiveNTT.lean`](leanvm-hdl/LeanVMHDL/AdditiveNTT.lean) | M13 Zero-Write `FoldedStackL0`, M12/13 2-rd `BusFold4To1` + `BusGridEvalX`, `AdditiveNTTButterfly` | Kernel-checked `submodTyped` (`decide +kernel`) + `sky130` `BusGridEvalX` `12,859 µm²` (`UNB-PROVED`) |
| **4-Lane Cluster & Addr Gens** | [`ProverTile.lean`](leanvm-hdl/LeanVMHDL/ProverTile.lean), [`ProverArray.lean`](leanvm-hdl/LeanVMHDL/ProverArray.lean) | **`LeanVMProverCluster4`** (`4 ops/cyc` = `1.0B ops/s` @ `250 MHz`), `SumcheckQuadAcc`, `CantorNTTStageGen`, `WhirQueryGather` | Unbounded PDR RTL & Gate LEC + ECP5 **`219.88 / 176.06 / 152.46 MHz`** + `sky130` `UNB-PROVED` |
| **AXI4 / HBM2 SoC & AWS F2** | [`AxiHbmTop.lean`](leanvm-hdl/LeanVMHDL/AxiHbmTop.lean), [`UltraScaleVU47P.lean`](leanvm-hdl/LeanVMHDL/UltraScaleVU47P.lean), [`fpga/aws-f2/`](leanvm-hdl/fpga/aws-f2/) | Z3-verified ARM **AXI4-Lite CSR** (+ zero-drift `leanvm_csr_regs.h`), **64B AXI4-Burst HBM2 DMA**, **`2 × URAM288`** (`64 KiB`, `0` LUTs), **PG276 `hbm_0`** (`AXI_00`), AWS F2 `cl_leanvm_top.sv` (`4` clusters + `8` `KeccakPipe24`) | ECP5 DMA **`266.03 MHz`** + VU47P `xcup` **`2 × URAM288`** (`4,096/4,096` Verilator sim) + `4/4` fail-closed Vivado `.xdc`s + live Rust ↔ Verilator AXI4/HBM2 offload (`prove_with_rtl`, `0` bit diffs) |

> **Verification Summary (`make -C leanvm-hdl all lec_unbounded asic_sky130 rtl_offload`):**
> - **Lean 4.32.1 Kernel Axiom Audit:** **`21/21` theorems** verified with `[propext, Quot.sound]` ONLY (`0` `sorryAx`, `0` `ofReduceBool`, `0` `trustCompiler`).
> - **Z3 5.4.1 Formal Proofs:** **`16/16` safety proofs (`unsat`, BMC + Unbounded $k$-Induction)** + **`10/10` reachability covers (`sat`)** proving non-vacuity.
> - **Unbounded Sequential Equivalence ($\forall t \ge 0$, ABC `dprove`/PDR):** **`10/10` RTL LEC (`Direct ≡ CIRCT firtool`)** + **`10/10` ECP5 Gate-Level LEC (`RTL ≡ synth_ecp5`)** + **`10/10` SkyWater `sky130` 130 nm ASIC Gate-Level LEC** + mutant rejected.
> - **Live End-to-End Rust ↔ Verilator/FPGA RTL Offload:** `prove_with_rtl` proves a live `leanXMSS` leaf (`243,700 B`, `0` byte diffs vs. EF) while offloading a full `256`-leaf Merkle tree (`255` parent hashes on `KeccakPipe24`), `512` Mode `0..3` ops over `512 × 64B` AXI4-Burst HBM2 DMA + AXI4-Lite CSR sumcheck (`LeanVMFpgaTop`), and EF `FiatShamirSponge` duplex transcripting directly onto our RTL (`0` bit diffs).

See [`leanvm-hdl/README.md`](leanvm-hdl/README.md) and [`notes/fpga/leanvm-hdl-architecture.md`](notes/fpga/leanvm-hdl-architecture.md) for the complete tables and AWS F2 VU47P build instructions (`fpga/aws-f2/run_aws_f2.sh`).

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
