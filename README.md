# `lambda-leanvm` — Faster `leanVM` Proving Without Changing the Verifier

High-performance drop-in prover optimizations for Ethereum Foundation's **`leanVM`** (`experimental_prover` — strictly standard 24-round Ethereum Keccak-$f[1600]$), with **ZERO changes to EF's verifier or protocol** and **100% bit-for-bit identical proofs (`turbo_proof.to_bytes() == ef_proof.to_bytes()`, `0` byte differences)**.

- **`repos/leanVM/` is 100% untouched** (strictly read-only reference).
- **Every proof is verified by EF's unmodified `aggregation::verify` and `verifier::verify_keccak_batch`** on both cold and warm workspace-reused runs.
- Non-Track-1 research (Track 2 `Keccak-WARP-v1`, Track 3 FPGA/Sparkle, Track 4 Lean 4 `WarpLean`, design docs, and papers) has been moved to [`other-tracks/`](other-tracks/).

---

## Primary Focus: Drop-In CPU Prover ([`leanvm-cpu-turbo/`](leanvm-cpu-turbo/), Milestone 10)

All numbers below are **directly measured live on a clean-idle AMD Ryzen 9 9950X (16C/32T Zen 5, 2×32 MiB CCD L3, CPU-only)** — zero extrapolations, `0` compiler warnings, `9/9` unit/regression tests PASS (preserving all M8/M9 audit invariants), and **`0` byte differences** across all 8 workloads + 2-CCD concurrent `11,200`-sig trees (both cold and warm workspace-reused proofs):

| Workload (`0` Byte Diffs, Unmodified EF Verifier) | Original EF `leanVM` | **`TurboLeanVmProver` M10 (Clean Idle)** | Speedup | Peak RSS (`EF → TURBO`) |
| :--- | ---: | ---: | :--- | :--- |
| **`leanXMSS` `11,200` `8→1` Tree (Rate `1/2`, **2-CCD Concurrent**)** | `5.266 s` warm (`6.359 s` bench) | **`4.444 s`** (`2,520 sigs/s`; leaves `3.909 s` / `2,865 sigs/s`) | **`1.19×` warm / `1.43×` bench** | `6.21 GiB` (2 CCD workers) / `3.69 GiB` rec |
| **`leanXMSS` `11,200` `8→1` Tree (Rate `1/4`, **2-CCD Concurrent**)** | `5.712 s` warm (`6.359 s` bench) | **`5.071 s` pair / `5.166 s` iso** (`2,168–2,209 sigs/s`) | **`1.11×–1.13×` warm / `1.25×` bench** | `5.20 GiB` (2 CCD workers) / `2.16 GiB` rec |
| **`leanXMSS` `1,400` Leaf (Rate `1/2`, Sequential)** | `537.6 ms` iso (`1,323 ms` cold) | **`498.3 ms`** idle best (**`484.5 ms` VM**, **`512.0 ms` cold**) | **`1.08×` iso / `2.58×` cold** (`2,809 sigs/s`) | **`3.16 GiB`** vs `4.10 GiB` (**`1.30×`↓**) |
| **`leanXMSS` `8→1` Rec (`11,200` sigs, Rate `1/2`, Sequential)** | `557.9 ms` rec / `5.266 s` tree | **`528.3 ms`** (**`505.3 ms` VM**) / **`4.770 s`** full | **`1.06×` rec / `1.08×` seq tree** | **`<= 3.16 GiB`** |
| **`leanXMSS` `1,400` Leaf (Rate `1/4`, Sequential)** | `654.0 ms` pair / `641.0 ms` iso | **`610.1 ms` pair / `616.3 ms` iso** (`591.9` VM) | **`1.07×` pair / `1.04×` iso / `2.13×` cold** | **`2.66 GiB`** vs `3.24 GiB` (**`1.22×`↓**) |
| **`leanXMSS` `8→1` Rec (`11,200` sigs, Rate `1/4`, Sequential)** | `480.7 ms` rec / `5.712 s` tree | **`462.6 ms`** (**`432.4 ms` VM**) / **`5.344 s`** warm tree | **`1.04×` rec / `1.07×` seq tree** | **`<= 2.66 GiB`** |
| **Standalone `KECCAK_N_LOG=14` (`16K` perms)** | `27.4 ms` | **`19.5 ms`** (first sub-20 ms!) | **`1.41×` faster** | — |
| **Standalone `KECCAK_N_LOG=16` (`65K` perms)** | `70.6 ms` | **`59.8 ms`** | **`1.18×` faster** | — |
| **Standalone `KECCAK_N_LOG=18` (`262K` perms)** | `269.5 ms` pair / `245.2 ms` iso | **`223.5 ms` pair / `233.8 ms` iso** | **`1.21×` pair / `1.05×` iso** | **`1.16 GiB`** vs `1.87 GiB` (**`1.61×`↓**) |
| **Standalone `KECCAK_N_LOG=20` (`1.05M` perms)** | `1,041.1 ms` pair / `947.3 ms` iso | **`800.4 ms` pair / `804.8 ms` iso** (`gkr 565.4 < EF 582.4`) | **`1.30×` pair / `1.18×` iso** | **`3.97 GiB`** vs `7.26 GiB` (**`1.83×`↓, `-3.29 GiB`**) |

### Key Reports & Quick Start
- Latest CPU milestone report: [`notes/track1-cpu-turbo-m10.md`](notes/track1-cpu-turbo-m10.md) (and M2–M9 history in [`notes/`](notes/))
- Live 9950X benchmark log: [`notes/live-cpu-benchmark-9950x.md`](notes/live-cpu-benchmark-9950x.md)
- Upstream PR roadmap for `leanEthereum/leanVM`: [`notes/track1-cpu-turbo-upstream-prs.md`](notes/track1-cpu-turbo-upstream-prs.md)

```bash
cd leanvm-cpu-turbo
cargo test --release --offline --workspace

# Standalone Keccak GKR + WHIR (0 byte diffs, cold & warm)
KECCAK_N_LOG=20 REPEAT=3 ./target/release/leanvm-cpu-turbo

# Full leanXMSS 1,400-sig leaf + 8->1 recursion (11,200 sigs, 0 byte diffs)
XMSS=1400 RATE=1 REPEAT=3 RECURSION=1 ./target/release/leanvm_xmss_turbo

# 2-CCD Concurrent 11,200-sig tree (4.444 s Rate 1/2, 0 byte diffs on leaves & rec!)
XMSS=1400 RATE=1 CONCURRENT_LEAVES=2 REPEAT=3 ./target/release/leanvm_xmss_turbo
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
├── leanvm-cpu-turbo/                 # Primary focus: Drop-in byte-identical leanVM CPU prover (M10)
├── gpu/                              # Byte-identical leanVM GPU & CUDA backends (wgpu + CUDA BMMA)
│   ├── leanvm-gpu-e2e/
│   ├── leanvm-gpu/
│   ├── leanvm-cuda-bmma/
│   └── gpu-probe/
├── notes/                            # Track 1 CPU verified milestone reports & baselines (+ notes/gpu/)
├── other-tracks/                     # Archived non-Track-1 research (Track 2 Keccak-WARP, Track 3 FPGA, Track 4 Lean 4, docs, design)
└── repos/                            # Read-only upstream reference repos (gitignored; repos/leanVM untouched)
```
