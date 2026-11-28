# `lambda-leanvm` — Faster `leanVM` Proving Without Changing the Verifier

High-performance drop-in prover optimizations for Ethereum Foundation's **`leanVM`** (`experimental_prover` — strictly standard 24-round Ethereum Keccak-$f[1600]$), with **ZERO changes to EF's verifier or protocol** and **100% bit-for-bit identical proofs (`turbo_proof.to_bytes() == ef_proof.to_bytes()`, `0` byte differences)**.

- **`repos/leanVM/` is 100% untouched** (strictly read-only reference).
- **Every proof is verified by EF's unmodified `aggregation::verify` and `verifier::verify_keccak_batch`** on both cold and warm workspace-reused runs.
- Non-Track-1 research (Track 2 `Keccak-WARP-v1`, Track 3 FPGA/Sparkle, Track 4 Lean 4 `WarpLean`, design docs, and papers) has been moved to [`other-tracks/`](other-tracks/).

---

## Primary Focus: Drop-In CPU Prover (`prototypes/leanvm-cpu-turbo/`, Milestone 8)

All numbers below are **directly measured live on an AMD Ryzen 9 9950X (16C/32T Zen 5, CPU-only)** — zero extrapolations, `0` compiler warnings, `8/8` unit/regression tests PASS (including full remediation of independent `gpt-6.2-astra` audit findings), and **`0` byte differences** across all 8 workloads:

| Workload (`0` Byte Diffs, Unmodified EF Verifier) | Original EF `leanVM` | **`TurboLeanVmProver` M8** | Speedup | Peak RSS (`EF → TURBO`) |
| :--- | ---: | ---: | :--- | :--- |
| **`leanXMSS` `1,400` Leaf (Rate `1/2`, isolated)** | `538.6 ms` (`4.10 GiB`) | **`506.9 ms`** (`496.7` best / **`487.7 ms` VM**) | **`1.06×` iso / `1.23×` pair** (`2,762–2,819 sigs/s`) | **`3.16 GiB`** (`-960 MiB` / **`1.29×`↓**) |
| **`leanXMSS` `11,200` `8→1` Tree (Rate `1/2`)** | `5.544 s` warm (`6.359 s` bench) | **`4.697 s`** (`4.824 s` matched warm) | **`1.15×` warm / `1.35×` bench** (`2,384 sigs/s`) | **`3.16 GiB`** |
| **`leanXMSS` `1,400` Leaf (Rate `1/4`, paired / iso)** | `623.9 ms` pair (`3.25 GiB`) | **`601.5 ms` pair / `594–608 ms` iso** (`586.9` VM) | **`1.04×` pair** (`2,327 sigs/s`) | **`2.67 GiB`** (`-594 MiB` / **`1.22×`↓**) |
| **`leanXMSS` `11,200` `8→1` Tree (Rate `1/4`)** | `5.470 s` warm (`6.359 s` bench) | **`5.251 s`** (`5.294 s` matched warm) | **`1.03×` warm / `1.21×` bench** (`2,133 sigs/s`) | **`2.67 GiB`** |
| **Standalone `KECCAK_N_LOG=14` (`16K` perms)** | `32.8 ms` | **`22.4 ms`** | **`1.46×` faster** | — |
| **Standalone `KECCAK_N_LOG=16` (`65K` perms)** | `73.9 ms` | **`53.7 ms`** | **`1.38×` faster** | — |
| **Standalone `KECCAK_N_LOG=18` (`262K` perms)** | `264.3 ms` pair / `254.1 ms` iso | **`204.9 ms` pair / `208.1 ms` iso** | **`1.29×` pair / `1.22×` iso** | **`1.16 GiB`** vs `1.87 GiB` (**`1.61×`↓**) |
| **Standalone `KECCAK_N_LOG=20` (`1.05M` perms)** | `1,245.2 ms` pair / `963.2 ms` iso | **`819.5 ms` pair / `790.4 ms` iso** (`1.327M/s`) | **`1.52×` pair / `1.22×` iso** | **`3.97 GiB`** vs `7.26 GiB` (**`1.83×`↓, `-3.29 GiB`**) |

### Key Reports & Quick Start
- Latest CPU milestone report: [`notes/track1-cpu-turbo-m8.md`](notes/track1-cpu-turbo-m8.md) (and M2–M7 history in [`notes/`](notes/))
- Live 9950X benchmark log: [`notes/live-cpu-benchmark-9950x.md`](notes/live-cpu-benchmark-9950x.md)
- Upstream PR roadmap for `leanEthereum/leanVM`: [`notes/track1-cpu-turbo-upstream-prs.md`](notes/track1-cpu-turbo-upstream-prs.md)

```bash
cd prototypes/leanvm-cpu-turbo
cargo test --release --offline --workspace

# Standalone Keccak GKR + WHIR (0 byte diffs, cold & warm)
KECCAK_N_LOG=20 REPEAT=3 ./target/release/leanvm-cpu-turbo

# Full leanXMSS 1,400-sig leaf + 8->1 recursion (11,200 sigs, 0 byte diffs)
XMSS=1400 RATE=1 REPEAT=3 RECURSION=1 ./target/release/leanvm_xmss_turbo
```

---

## Byte-Identical GPU & CUDA Backends (Unmodified `leanVM` Verifier)

- **[`prototypes/leanvm-gpu-e2e/`](prototypes/leanvm-gpu-e2e/)** ([M7 report](notes/track1-milestone7-sub700ms-gpu.md)): Portable core `wgpu` GPU prover hitting **`755.6 ms` (`1,387,747 perms/s`)** at `KECCAK_N_LOG=20` on a `$350` AMD RX 9060 XT (`0` byte diffs).
- **[`prototypes/leanvm-cuda-bmma/`](prototypes/leanvm-cuda-bmma/)** ([CUDA M2 report](notes/track1-cuda-full-pipeline.md)): Full 5-kernel native NVIDIA CUDA (`BMMA` 1-bit Tensor Cores + `lop3` + `__shfl_xor_sync`) backend (`8/8` bit-exact warp-32 emulator PASS).

---

## Repository Layout

```text
lambda-leanvm/
├── README.md
├── CHANGELOG.md
├── notes/                            # Track 1 CPU/GPU/CUDA verified milestone reports & baselines
├── prototypes/
│   ├── leanvm-cpu-turbo/             # Primary focus: Drop-in byte-identical leanVM CPU prover (M8)
│   ├── leanvm-gpu-e2e/               # Byte-identical portable wgpu GPU prover (755.6 ms N_LOG=20)
│   ├── leanvm-gpu/                   # Resident-VRAM wgpu leanVM compute kernels
│   ├── leanvm-cuda-bmma/             # Native NVIDIA CUDA 1-bit BMMA / lop3 5-kernel suite
│   └── gpu-probe/                    # GPU microbenchmarks
├── other-tracks/                     # Archived non-Track-1 research (Track 2 Keccak-WARP, Track 3 FPGA, Track 4 Lean 4, docs, design)
└── repos/                            # Read-only upstream reference repos (gitignored; repos/leanVM untouched)
```
