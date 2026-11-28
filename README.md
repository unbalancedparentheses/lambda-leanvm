# `lambda-leanvm` — Faster `leanVM` Proving Without Changing the Verifier

High-performance drop-in prover optimizations for Ethereum Foundation's **`leanVM`** (`experimental_prover` — strictly standard 24-round Ethereum Keccak-$f[1600]$), with **ZERO changes to EF's verifier or protocol** and **100% bit-for-bit identical proofs (`turbo_proof.to_bytes() == ef_proof.to_bytes()`, `0` byte differences)**.

- **`repos/leanVM/` is 100% untouched** (strictly read-only reference).
- **Every proof is verified by EF's unmodified `aggregation::verify` and `verifier::verify_keccak_batch`** on both cold and warm workspace-reused runs.
- Non-Track-1 research (Track 2 `Keccak-WARP-v1`, Track 3 FPGA/Sparkle, Track 4 Lean 4 `WarpLean`, design docs, and papers) has been moved to [`other-tracks/`](other-tracks/).

---

## Primary Focus: Drop-In CPU Prover ([`leanvm-cpu-turbo/`](leanvm-cpu-turbo/), Milestone 12)

All numbers below are **directly measured live warm-vs-warm on a clean-idle AMD Ryzen 9 9950X (16C/32T Zen 5, 2×32 MiB CCD L3, CPU-only)** — zero extrapolations, `0` compiler warnings, **`10/10` native AVX-512 tests + `5/5` non-AVX-512 `x86-64-v3` portability tests PASS**, and **`0` byte differences** across every workload (Standard & PGO):

| Workload (Warm vs. Warm, `0` Byte Diffs) | Original EF `leanVM` (Warm) | **`TurboLeanVmProver` M12 (Std / PGO)** | Speedup vs EF | Peak RSS (`EF → TURBO`) |
| :--- | ---: | ---: | :--- | :--- |
| **`leanXMSS` `11,200` `8→1` Tree (Rate `1/2`, **2-CCD**)** | `5.119 s` (`2,188 sigs/s`) | **`4.013–4.023 s` Std / `4.008 s` PGO** (**`2,794 sigs/s`!**) | **`1.28×` warm (`+606 sigs/s`) / `1.59×` bench** | `6.13–6.21 GiB` (2 CCD workers) |
| **`leanXMSS` `11,200` `8→1` Tree (Rate `1/2`, Sequential)** | `5.075–5.119 s` (`2,188–2,207 sigs/s`) | **`4.236 s` Std / `4.275 s` PGO** (**`2,644 sigs/s`**) | **`1.20×` warm (`+437 sigs/s`)** | **`3.08–3.12 GiB`** vs `4.09 GiB` (**`1.33×`↓ / `-25%`**) |
| **`leanXMSS` `1,400` Leaf (Rate `1/2`, Isolated Warm)** | `545.3 ms` (`2,567 sigs/s`) | **`463.2 ms` Std (`3,022 sigs/s`!) / `475.0 ms` PGO** | **`1.15×–1.18×` iso (`1.21×` pair)** | **`3.08–3.12 GiB`** vs `4.09 GiB` (**`-1.0 GiB`**) |
| **`leanXMSS` `11,200` `8→1` Tree (Rate `1/4`, **2-CCD `phys_only=1`**)** | `5.431 s` (`2,062 sigs/s`) | **`4.737 s` Std / `4.689 s` PGO** (**`2,389 sigs/s`!**) | **`1.16×` warm (`+327 sigs/s`) / `1.36×` bench** | **`5.14 GiB`** (`2.57 GiB`/worker, rec `1.95 GiB`) |
| **`leanXMSS` `11,200` `8→1` Tree (Rate `1/4`, Sequential)** | `5.431 s` (`2,062 sigs/s`) | **`4.956 s` Std / `4.904 s` PGO** (`2,284 sigs/s`) | **`1.11×` warm (`+222 sigs/s`)** | `3.37 GiB` (`2.66 GiB` w/ `BUS_TWO_ROUNDS=0`) |
| **`leanXMSS` `1,400` Leaf (Rate `1/4`, Isolated Warm)** | `629.5 ms` (`2,224 sigs/s`) | **`581.9 ms` Std / `582.7 ms` PGO** (`2,406 sigs/s`) | **`1.08×` iso (`1.11×` pair)** | `3.37 GiB` (`2.66 GiB` w/ `BUS_TWO_ROUNDS=0`) |
| **Standalone `KECCAK_N_LOG=14` (`16K` perms)** | `28.2 ms` | **`18.7 ms`** (M11) | **`1.51×` faster** | — |
| **Standalone `KECCAK_N_LOG=18` (`262K` perms)** | `275.7 ms` | **`229.6 ms`** (M11) | **`1.20×` faster** | **`1.16 GiB`** vs `1.87 GiB` (**`1.61×`↓**) |
| **Standalone `KECCAK_N_LOG=20` (`1.05M` perms)** | `1,110–1,133 ms` pair (`947 ms` iso) | **`884.2 ms` Std / `849.8 ms` PGO** (`800–805 ms` iso) | **`1.31×` pair / `1.18×–1.22×` iso** | **`3.97 GiB`** vs `7.26 GiB` (**`1.83×`↓, `-3.29 GiB`**) |

### Key Reports, Scripts & Upstream PR Patches
- Latest CPU milestone report: [`notes/track1-cpu-turbo-m12.md`](notes/track1-cpu-turbo-m12.md) (and M2–M11 history in [`notes/`](notes/))
- Live 9950X benchmark log (100% Track 1): [`notes/live-cpu-benchmark-9950x.md`](notes/live-cpu-benchmark-9950x.md)
- Ready-to-apply upstream PR patches for `leanEthereum/leanVM`: [`upstream-prs/`](upstream-prs/README.md) (5 surgical patches verified with `git -C repos/leanVM apply --check`)
- One-command comparison & PGO scripts: [`scripts/bench.sh`](scripts/bench.sh) ([`scripts/compare.py`](scripts/compare.py)) and [`scripts/build_pgo.sh`](scripts/build_pgo.sh)

```bash
# One-command side-by-side comparison table (repos/leanVM untouched + tests + 0-byte-diff check)
./scripts/bench.sh --quick --check-patches         # ~15s quick table
./scripts/bench.sh --xmss                          # Full leanXMSS Rate 1/2 & 1/4 + RSS + 2-CCD trees
./scripts/bench.sh --full --md bench.md --json bench.json

# Build & compare PGO-optimized binaries (4.291 s 2-CCD 11,200-sig tree, 0 byte diffs)
./scripts/build_pgo.sh
./scripts/bench.sh --xmss --pgo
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
├── leanvm-cpu-turbo/                 # Primary focus: Drop-in byte-identical leanVM CPU prover (M12, AVX-512 + portable)
├── scripts/                          # One-command verify/bench (bench.sh) & PGO build (build_pgo.sh)
├── upstream-prs/                     # 5 dry-run verified surgical PR patches for leanEthereum/leanVM
├── gpu/                              # Byte-identical leanVM GPU & CUDA backends (wgpu + CUDA BMMA)
│   ├── leanvm-gpu-e2e/
│   ├── leanvm-gpu/
│   ├── leanvm-cuda-bmma/
│   └── gpu-probe/
├── notes/                            # Track 1 CPU verified milestone reports & baselines (+ notes/gpu/)
├── other-tracks/                     # Archived non-Track-1 research (Track 2 Keccak-WARP, Track 3 FPGA, Track 4 Lean 4, docs, design)
└── repos/                            # Read-only upstream reference repos (gitignored; repos/leanVM untouched)
```
