# `lambda-leanvm` — Faster `leanVM` Proving Without Changing the Verifier

High-performance drop-in prover optimizations for Ethereum Foundation's **`leanVM`** (`experimental_prover` — strictly standard 24-round Ethereum Keccak-$f[1600]$), with **ZERO changes to EF's verifier or protocol** and **100% bit-for-bit identical proofs (`turbo_proof.to_bytes() == ef_proof.to_bytes()`, `0` byte differences)**.

- **`repos/leanVM/` is 100% untouched** (strictly read-only reference).
- **Every proof is verified by EF's unmodified `aggregation::verify` and `verifier::verify_keccak_batch`** on both cold and warm workspace-reused runs.
- Non-Track-1 research (Track 2 `Keccak-WARP-v1`, Track 3 FPGA/Sparkle, Track 4 Lean 4 `WarpLean`, design docs, and papers) has been moved to [`other-tracks/`](other-tracks/).

---

## Primary Focus: Drop-In CPU Prover ([`leanvm-cpu-turbo/`](leanvm-cpu-turbo/), Milestone 11)

All numbers below are **directly measured live on a clean-idle AMD Ryzen 9 9950X (16C/32T Zen 5, 2×32 MiB CCD L3, CPU-only)** — zero extrapolations, `0` compiler warnings, **`9/9` native AVX-512 tests + `5/5` non-AVX-512 `x86-64-v3` portability tests PASS**, and **`0` byte differences** across all 8 workloads + both 2-CCD concurrent `11,200`-sig trees (both cold and warm proofs, Standard & PGO):

| Workload (`0` Byte Diffs, Unmodified EF Verifier) | Original EF `leanVM` | **`TurboLeanVmProver` M11 (Std / PGO)** | Speedup vs EF | Peak RSS (`EF → TURBO`) |
| :--- | ---: | ---: | :--- | :--- |
| **`leanXMSS` `11,200` `8→1` Tree (Rate `1/2`, **2-CCD Concurrent**)** | `5.32–5.57 s` warm (`6.36 s` bench) | **`4.324 s` Std / `4.291 s` PGO** (`2,610 sigs/s`; 8 leaves `3.76 s` / `2,980 sigs/s`) | **`1.23×–1.30×` warm / `1.48×` bench** | `6.22 GiB` (2 CCD workers) |
| **`leanXMSS` `11,200` `8→1` Tree (Rate `1/4`, **2-CCD Concurrent**)** | `5.49–5.61 s` warm (`6.36 s` bench) | **`5.005 s` Std / `5.008 s` PGO** (`2,238 sigs/s`; 8 leaves `4.53 s` / `2,472 sigs/s`) | **`1.11×–1.12×` warm / `1.27×` bench** | `5.19 GiB` (2 CCD workers) |
| **`leanXMSS` `1,400` Leaf (Rate `1/2`, Sequential)** | `596–626 ms` pair (`1.20–1.54 s` cold) | **`505.5 ms` Std / `503.4 ms` PGO** (**`481.9 ms` VM**, **`486.1 ms` cold**) | **`1.24×` pair / `2.46×–2.72×` cold** | **`3.15 GiB`** vs `4.10 GiB` (**`1.30×`↓**) |
| **`leanXMSS` `8→1` Rec (`11,200` sigs, Rate `1/2`)** | `549–562 ms` | `514.3 ms` Std / **`509.4 ms` PGO** (**`492.3 ms` VM**) | **`1.10×`** | **`<= 3.15 GiB`** |
| **`leanXMSS` `1,400` Leaf (Rate `1/4`, Sequential)** | `627–640 ms` pair (`1.23–1.34 s` cold) | **`591–595 ms` Std / `576–578 ms` PGO** (**`568–573 ms` VM**) | **`1.11×` pair / `2.12×–2.23×` cold** | **`2.66–2.67 GiB`** vs `3.24 GiB` (**`1.22×`↓**) |
| **`leanXMSS` `8→1` Rec (`11,200` sigs, Rate `1/4`)** | `488–490 ms` | **`446–474 ms` Std / `444.2 ms` PGO** (**`426.8 ms` VM**) | **`1.10×`** | **`<= 2.67 GiB`** |
| **Standalone `KECCAK_N_LOG=14` (`16K` perms)** | `28.2 ms` | **`18.7 ms`** (NEW RECORD!) | **`1.51×` faster** | — |
| **Standalone `KECCAK_N_LOG=16` (`65K` perms)** | `75.9 ms` | **`57.9 ms`** | **`1.31×` faster** | — |
| **Standalone `KECCAK_N_LOG=18` (`262K` perms)** | `275.7 ms` | **`229.6 ms`** | **`1.20×` faster** | **`1.16 GiB`** vs `1.87 GiB` (**`1.61×`↓**) |
| **Standalone `KECCAK_N_LOG=20` (`1.05M` perms)** | `1,110–1,133 ms` pair (`947 ms` iso) | **`884.2 ms` Std / `849.8 ms` PGO** (`800–805 ms` M10 iso) | **`1.31×` pair / `1.18×–1.22×` iso** | **`3.97 GiB`** vs `7.26 GiB` (**`1.83×`↓, `-3.29 GiB`**) |

### Key Reports, Scripts & Upstream PR Patches
- Latest CPU milestone report: [`notes/track1-cpu-turbo-m11.md`](notes/track1-cpu-turbo-m11.md) (and M2–M10 history in [`notes/`](notes/))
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
├── leanvm-cpu-turbo/                 # Primary focus: Drop-in byte-identical leanVM CPU prover (M11, AVX-512 + portable)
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
