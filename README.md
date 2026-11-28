# `lambda-leanvm` — Faster `leanVM` Proving Without Changing the Verifier

High-performance drop-in prover optimizations for Ethereum Foundation's **`leanVM`** (`experimental_prover` — strictly standard 24-round Ethereum Keccak-$f[1600]$), with **ZERO changes to EF's verifier or protocol** and **100% bit-for-bit identical proofs (`turbo_proof.to_bytes() == ef_proof.to_bytes()`, `0` byte differences)**.

- **`repos/leanVM/` is 100% untouched** (strictly read-only reference).
- **Every proof is verified by EF's unmodified `aggregation::verify` and `verifier::verify_keccak_batch`** on both cold and warm workspace-reused runs.
- Non-Track-1 research (Track 2 `Keccak-WARP-v1`, Track 3 FPGA/Sparkle, Track 4 Lean 4 `WarpLean`, design docs, and papers) has been moved to [`other-tracks/`](other-tracks/).

---

## Primary Focus: Drop-In CPU Prover ([`leanvm-cpu-turbo/`](leanvm-cpu-turbo/), Milestone 9)

All numbers below are **directly measured live on an AMD Ryzen 9 9950X (16C/32T Zen 5, CPU-only)** — zero extrapolations, `0` compiler warnings, `8/8` unit/regression tests PASS (preserving all 7 M8 audit invariants), and **`0` byte differences** across all 8 workloads (both cold and warm workspace-reused proofs):

### Latest M9 Kernel Speedups (`CLOCK_THREAD_CPUTIME_ID`, Host-Load-Immune) & Verified Peak RSS
- **`SkipScratch::run_eval_acc` (`src/gkr_skip.rs`):** **`33,461 ns/blk` → `21,880 ns/blk` (`1.53×` faster / `-34.6%`)** via zero-spill pair-by-pair `extend8_unrolled` + `transpose_bytes_512_pair` + hoisted `SkipWeights` (at `N_LOG=20`, saves `~35.6 ms` pure compute; `skip` is now faster than both `product` and `tables`).
- **`RowMapsF128::rows_scaled_quad` (`src/gkr_tables.rs`):** **`7,088 ns/blk` → `6,163 ns/blk` (`1.15×` faster)** + single-scratch `layer_into_pair` + contiguous `102.4 KiB` NT store.
- **`ProductSumsTurbo::block_sums_acc` (`src/gkr_products.rs`):** **`~1.12×` faster** (`12,795 ns/blk`), zero `s.acc` (`-980 KiB/blk` L1d churn) + thread-local scratch.
- **Full-VM & PCS M9 upgrades:** Zero-UB `MaybeUninit<Group>`/`BaseGroup` + padding-skip in `Bus leaves`, `AIR` `State::BaseLeft` (`F64x8`), local turbo `cpu/execute.rs` + single-lookup `Segment` fast paths, and paired 2-pattern `dot_base_f128_pair` + AVX-512 `bit_transpose_64bytes_m512`.
- **Verified M9 Peak RSS:** `leanXMSS` Rate `1/2` **`3.17 GiB`** (`1.30×`↓), Rate `1/4` **`2.70 GiB`** (`1.22×`↓), `Keccak N_LOG=20` **`3.97 GiB`** (`1.83×`↓), `Keccak N_LOG=18` **`1.16 GiB`** (`1.61×`↓). *(M9 final verification ran under heavy unrelated host load avg `25–39`; clean-idle wall-clock baseline below is from M8 prior to M9's additional kernel wins.)*

### Clean-Idle Wall-Clock Baseline vs EF `leanVM` (M8 Clean Idle; M9 Idle Re-Run Pending Quiet Host)

| Workload (`0` Byte Diffs, Unmodified EF Verifier) | Original EF `leanVM` | **`TurboLeanVmProver` (Clean Idle M8)** | Speedup | Peak RSS (`EF → TURBO`) |
| :--- | ---: | ---: | :--- | :--- |
| **`leanXMSS` `1,400` Leaf (Rate `1/2`, isolated)** | `538.6 ms` (`4.10 GiB`) | **`506.9 ms`** (`496.7` best / **`487.7 ms` VM**) | **`1.06×` iso / `1.23×` pair** (`2,762–2,819 sigs/s`) | **`3.16–3.17 GiB`** (`-960 MiB` / **`1.29×–1.30×`↓**) |
| **`leanXMSS` `11,200` `8→1` Tree (Rate `1/2`)** | `5.544 s` warm (`6.359 s` bench) | **`4.697 s`** (`4.824 s` matched warm) | **`1.15×` warm / `1.35×` bench** (`2,384 sigs/s`) | **`3.16–3.17 GiB`** |
| **`leanXMSS` `1,400` Leaf (Rate `1/4`, paired / iso)** | `623.9 ms` pair (`3.25 GiB`) | **`601.5 ms` pair / `594–608 ms` iso** (`586.9` VM) | **`1.04×` pair** (`2,327 sigs/s`) | **`2.67–2.70 GiB`** (`-594 MiB` / **`1.22×`↓**) |
| **`leanXMSS` `11,200` `8→1` Tree (Rate `1/4`)** | `5.470 s` warm (`6.359 s` bench) | **`5.251 s`** (`5.294 s` matched warm) | **`1.03×` warm / `1.21×` bench** (`2,133 sigs/s`) | **`2.67–2.70 GiB`** |
| **Standalone `KECCAK_N_LOG=14` (`16K` perms)** | `32.8 ms` | **`22.4 ms`** | **`1.46×` faster** | — |
| **Standalone `KECCAK_N_LOG=16` (`65K` perms)** | `73.9 ms` | **`53.7 ms`** | **`1.38×` faster** | — |
| **Standalone `KECCAK_N_LOG=18` (`262K` perms)** | `264.3 ms` pair / `254.1 ms` iso | **`204.9 ms` pair / `208.1 ms` iso** | **`1.29×` pair / `1.22×` iso** | **`1.16 GiB`** vs `1.87 GiB` (**`1.61×`↓**) |
| **Standalone `KECCAK_N_LOG=20` (`1.05M` perms)** | `1,245.2 ms` pair / `963.2 ms` iso | **`819.5 ms` pair / `790.4 ms` iso** (`1.327M/s`) | **`1.52×` pair / `1.22×` iso** | **`3.97 GiB`** vs `7.26 GiB` (**`1.83×`↓, `-3.29 GiB`**) |

### Key Reports & Quick Start
- Latest CPU milestone report: [`notes/track1-cpu-turbo-m9.md`](notes/track1-cpu-turbo-m9.md) (and M2–M8 history in [`notes/`](notes/))
- Live 9950X benchmark log: [`notes/live-cpu-benchmark-9950x.md`](notes/live-cpu-benchmark-9950x.md)
- Upstream PR roadmap for `leanEthereum/leanVM`: [`notes/track1-cpu-turbo-upstream-prs.md`](notes/track1-cpu-turbo-upstream-prs.md)

```bash
cd leanvm-cpu-turbo
cargo test --release --offline --workspace

# Standalone Keccak GKR + WHIR (0 byte diffs, cold & warm)
KECCAK_N_LOG=20 REPEAT=3 ./target/release/leanvm-cpu-turbo

# Full leanXMSS 1,400-sig leaf + 8->1 recursion (11,200 sigs, 0 byte diffs)
XMSS=1400 RATE=1 REPEAT=3 RECURSION=1 ./target/release/leanvm_xmss_turbo
```

---

## Byte-Identical GPU & CUDA Backends (Unmodified `leanVM` Verifier)

- **[`gpu/leanvm-gpu-e2e/`](gpu/leanvm-gpu-e2e/)** ([M7 report](notes/gpu/track1-milestone7-sub700ms-gpu.md)): Portable core `wgpu` GPU prover hitting **`755.6 ms` (`1,387,747 perms/s`)** at `KECCAK_N_LOG=20` on a `$350` AMD RX 9060 XT (`0` byte diffs).
- **[`gpu/leanvm-cuda-bmma/`](gpu/leanvm-cuda-bmma/)** ([CUDA M2 report](notes/gpu/track1-cuda-full-pipeline.md)): Full 5-kernel native NVIDIA CUDA (`BMMA` 1-bit Tensor Cores + `lop3` + `__shfl_xor_sync`) backend (`8/8` bit-exact warp-32 emulator PASS).

---

## Repository Layout

```text
lambda-leanvm/
├── README.md
├── CHANGELOG.md
├── leanvm-cpu-turbo/                 # Primary focus: Drop-in byte-identical leanVM CPU prover (M9)
├── gpu/                              # Byte-identical leanVM GPU & CUDA backends (wgpu + CUDA BMMA)
│   ├── leanvm-gpu-e2e/
│   ├── leanvm-gpu/
│   ├── leanvm-cuda-bmma/
│   └── gpu-probe/
├── notes/                            # Track 1 CPU verified milestone reports & baselines (+ notes/gpu/)
├── other-tracks/                     # Archived non-Track-1 research (Track 2 Keccak-WARP, Track 3 FPGA, Track 4 Lean 4, docs, design)
└── repos/                            # Read-only upstream reference repos (gitignored; repos/leanVM untouched)
```
