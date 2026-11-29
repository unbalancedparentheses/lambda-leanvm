# `lambda-leanvm` — Faster `leanVM` Proving Without Changing the Verifier

High-performance drop-in prover optimizations for Ethereum Foundation's **`leanVM`** (`experimental_prover` — strictly standard 24-round Ethereum Keccak-$f[1600]$), with **ZERO changes to EF's verifier or protocol** and **100% bit-for-bit identical proofs (`turbo_proof.to_bytes() == ef_proof.to_bytes()`, `0` byte differences)**.

- **`repos/leanVM/` is 100% untouched** (strictly read-only reference).
- **Every proof is verified by EF's unmodified `aggregation::verify` and `verifier::verify_keccak_batch`** on both cold and warm workspace-reused runs.
- Non-Track-1 research (Track 2 `Keccak-WARP-v1`, Track 3 FPGA/Sparkle, Track 4 Lean 4 `WarpLean`, design docs, and papers) has been moved to [`other-tracks/`](other-tracks/).

---

## Primary Focus: Drop-In CPU Prover ([`leanvm-cpu-turbo/`](leanvm-cpu-turbo/), Milestone 16)

All numbers below are **directly measured live warm-vs-warm on an AMD Ryzen 9 9950X (16C/32T Zen 5, 2×32 MiB CCD L3, CPU-only)** — zero extrapolations, `0` compiler warnings, **`10/10` native AVX-512 tests + `5/5` non-AVX-512 `x86-64-v3` portability tests PASS**, cross-platform Intel/macOS/AMD pipeline support, and **`0` byte differences** across every workload (Standard & PGO+`panic=abort`):

| Workload (Warm vs. Warm, `0` Byte Diffs) | Original EF `leanVM` (Warm) | **`TurboLeanVmProver` M15/M16 (Std / PGO)** | Speedup vs EF | Peak RSS (`EF → TURBO`) |
| :--- | ---: | ---: | :--- | :--- |
| **`leanXMSS` `8→1` Continuous — `4`-Worker CCD (`89,600`–`134,400` sigs, Rate `1/2`)** | `5.119–5.263 s` (`2,128–2,188 /s`) *(EF piped: `4.469 s` / `2,506 /s`)* | **`3.814 s/tree` (`2,936 sigs/s`!)** *(M16 PGO+`panic=abort`: **`1.196×`** vs EF piped!)* | **`1.34×`–`1.38×` vs EF stock (`+748 to +808 /s`)** *(`1.17×–1.20×` vs EF piped)* | **`15.73–15.74 GiB`** vs EF `16.49 GiB` (4 workers) |
| **`leanXMSS` `8→1` Continuous — `2`-Worker CCD Low-RAM (`89,600` sigs, Rate `1/2`)** | `5.119–5.263 s` (`2,128–2,188 /s`) *(EF piped: `4.715 s` / `2,375 /s`)* | **`3.910–3.922 s/tree` (`2,856–2,864 sigs/s`!)** | **`1.31×`–`1.35×` vs EF stock (`+676 to +736 /s`)** *(`1.21×` vs EF piped)* | **`8.07 GiB`** vs EF `8.21 GiB` (2 workers) |
| **`leanXMSS` `11,200` `8→1` Single Tree (Rate `1/2`, **2-CCD**)** | `5.119–5.263 s` (`2,128–2,188 /s`) | **`4.013 s` Std (`2,791 sigs/s`!)** | **`1.28×`–`1.30×` warm (`+603 to +663 /s`)** | **`6.03–6.04 GiB`** (2 CCD workers, rec `3.20 GiB`) |
| **`leanXMSS` `11,200` `8→1` Single Tree (Rate `1/2`, Sequential)** | `5.154–5.263 s` (`2,128–2,173 /s`) | **`4.148 s` Std / `4.121 s` PGO** (**`2,718 sigs/s`!**) | **`1.24×`–`1.28×` warm (`+527 to +590 /s`)** | **`3.02–3.04 GiB`** vs `4.09 GiB` (**`1.35×`↓ / `-26%`**) |
| **`leanXMSS` `1,400` Leaf (Rate `1/2`, Paired Warm)** | `575.0–586.5 ms` (`2,387–2,435 /s`) | **`457.8 ms` Std (`3,058 /s`) / `454.1 ms` PGO (`3,083 /s`!)** | **`1.26×`–`1.29×` paired** | **`3.02–3.04 GiB`** vs `4.09 GiB` (**`-1.06 GiB`**) |
| **`leanXMSS` `8→1` Continuous — `2`-Worker CCD (Rate `1/4`, `89,600` sigs)** | `5.401–5.431 s` (`2,062–2,074 /s`) *(EF piped: `5.243 s` / `2,136 /s`)* | **`4.559 s/tree` PGO (`2,456 sigs/s`!)** | **`1.18×`–`1.19×` vs EF stock (`+382 to +394 /s`)** *(`1.15×` vs EF piped)* | **`4.73–6.17 GiB`** vs EF `6.63 GiB` (**`-28%`**) |
| **`leanXMSS` `11,200` `8→1` Single Tree (Rate `1/4`, **2-CCD `phys_only=1`**)** | `5.401–5.431 s` (`2,062–2,074 /s`) | **`4.825 s` Std / `4.674 s` PGO** (**`2,396 sigs/s`!**) | **`1.16×` warm (`+334 sigs/s`)** | `6.14–6.15 GiB` (2 CCD workers, rec `2.04 GiB`) |
| **Standalone `KECCAK_N_LOG=14 / 18 / 20`** | `28.2 / 275.7 / 1,110 ms` | **`18.7 / 229.6 / 849.8 ms` PGO** | **`1.51× / 1.20× / 1.31×`** | **`3.97 GiB`** vs `7.26 GiB` at `N=20` (**`1.83×`↓**) |

### Key Reports, Scripts & Upstream PR Patches
- Latest CPU milestone report: [`notes/track1-cpu-turbo-m16.md`](notes/track1-cpu-turbo-m16.md) (and M2–M15 history in [`notes/`](notes/))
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
