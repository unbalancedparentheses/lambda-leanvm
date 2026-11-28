# `lambda-leanvm` — Next-Generation Hash-Based Proving Systems for Post-Quantum Ethereum

Research & engineering workspace for post-quantum, **standard 24-round Ethereum Keccak-f[1600]** hash-based proving systems across **4 parallel tracks**.

## Completed Tracks & Key Results

| Track | Scope & Compatibility | Location | Headline Verified Result |
| :--- | :--- | :--- | :--- |
| **Track 1** | **100% `leanVM`-compatible** drop-in `TurboLeanVmProver` CPU (`isa::Prover`) + portable `wgpu` GPU prover (AMD / NVIDIA / Metal) + Full 5-kernel Native CUDA 1-bit `BMMA` / `lop3` backend | [prototypes/leanvm-cpu-turbo/](prototypes/leanvm-cpu-turbo/) · [prototypes/leanvm-gpu-e2e/](prototypes/leanvm-gpu-e2e/) · [prototypes/leanvm-cuda-bmma/](prototypes/leanvm-cuda-bmma/) · [CPU M8](notes/track1-cpu-turbo-m8.md) · [Live 9950X](notes/live-cpu-benchmark-9950x.md) · [M7 GPU](notes/track1-milestone7-sub700ms-gpu.md) · [CUDA M2](notes/track1-cuda-full-pipeline.md) | **100% BYTE-IDENTICAL** proofs (`0` byte diffs on cold & warm workspace-reused runs across ALL 8 workloads, `8/8` tests incl. all `gpt-6.2-astra` audit fixes, `repos/leanVM` untouched): **Drop-in `TurboLeanVmProver` M8 CPU** sweeps **every** isolated workload on BOTH speed & RAM — real EF `leanXMSS` `1,400`-sig leaf in **`506.9 ms` iso (`496.7` best / `487.7 ms` VM, `3.16 GiB` = `-960 MiB` RAM)** Rate `1/2` and **`601.5 ms` paired / `594–608 ms` iso (`2.67 GiB` = `-594 MiB` RAM)** Rate `1/4`, full **`11,200`-sig `8→1` tree in `4.697 s` (`4.824` vs EF `5.544 s` = `1.15×` warm) / `5.251 s` (`2,133 sigs/s`)**, plus standalone `N_LOG=20` in **`790.4 ms` iso (`1.22×` vs EF `963.2 ms`, `3.97 GiB` = `-3.29 GiB` RAM)**; **$350 RX 9060 XT `wgpu` GPU** hits **`755.6 ms` (`1,387,747 perms/s`)**; full 5-kernel CUDA suite (`8/8` bit-exact emulator PASS) |
| **Track 2** | **Next-gen Keccak-heavy protocol** (`Keccak-WARP-v1`: 100–128b QROM, standard 24-rd Keccak-384, `GF(2^256)`, `BEEP m=2` ZERO MCA, Direct-Spec Linear WHIR, Hashcaster-2 `GFNI` GKR, Direct `leanXMSS` + Distributed `WARP-8`, Factor-641 Binary FRS, PQ Merkle-Wrap + `wgpu` GPU) | [prototypes/keccak-warp-v1/](prototypes/keccak-warp-v1/) · [prototypes/keccak-warp-gpu/](prototypes/keccak-warp-gpu/) · [M16 CPU](notes/track2-milestone16-e256-cpu-turbo.md) · [GPU M3](notes/track2-wgpu-keccak-warp-m3.md) · [Live 9950X](notes/live-cpu-benchmark-9950x.md) | **`2.06×` FASTER THAN EF `leanVM` ON CPU-ONLY (`3.09 s` / `3,620 sigs/s`) & SUB-3 s ON GPU+CPU (`2.92 s` / `3,833 sigs/s`) AT FULL 128b QROM (`33/33` CPU tests, `7/7` GPU + `5/5` tamper PASS, ZERO projections):** On 9950X CPU (M16), `1,400` sigs prove in **`474.4 ms` (`2,951 sigs/s`) in `0.93 GiB` RAM (`3.56×` less RAM than EF!)** and `11,200` sigs prove in **`3.094 s` (`3,620 sigs/s`, `2.06×` vs EF `leanvm-bench`, `999.8 KiB` `< 1 MiB`)** (`3.31 s` in `4.19 GiB`; **`3.39 s` in `3.40 GiB` RAM**); PQ-Wrapped (`+1` Q): **`3.44 s` (`3,254 sigs/s`, `975.2 KiB`, 128b)**, **`4.09 s` (`739.8 KiB`, 128b)**, **`548.0 KiB` (`48.9 B/sig`, 100b)**; on `$350` RX 9060 XT + 9950X (GPU M3): **`2.922–2.959 s` (`3,785–3,833 sigs/s`, `2.18×` EF!)** (`PureGpu` `3.74 s`) verified end-to-end by unmodified `verify_xmss_direct` |
| **Track 3** | **100% `leanVM`-compatible** Lean 4–verified FPGA/ASIC prover hardware (`Verilean/sparkle`) + **512-bit AXI4-Stream / HBM2 U280 Shell** | [prototypes/leanvm-sparkle/](prototypes/leanvm-sparkle/) · [M3 notes](notes/track3-milestone3-prover-tile.md) · [M4 FPGA shell](notes/track3-milestone4-fpga-shell.md) | **Lean 4.32.1 kernel-checked (`0 sorry`)**, **14 SystemVerilog modules** including `leanvm_u280_shell.sv` (constructive ARM §2.2.1 stall-invariance proofs without `Classical.choice`), **7,341 LUTs = 0.42% of Alveo U280** (**0 DSP48E2, 0 CARRY8, 0 backpressure LUT penalty**), **12/12 Verilator 5.052 PASS** (286 randomized stall cycles), Vivado 350 MHz Alveo U280 / AWS F2 TCL+XDC |
| **Track 4** | **Lean 4 formal soundness proof of WARP** (`ePrint 2025/753`) **+ `BEEP` + Dual-Rate + BCS + Char-2 Isometry + Factor-641 FRS + `CapacityMCA` + `BatchedGKR` + Native Raw-Byte Verifier** | [formal/warp-lean/](formal/warp-lean/) · [M5 CapacityMCA](notes/track4-milestone5-capacity-mca.md) · [M6 BatchedGKR](notes/track4-milestone6-batched-gkr-and-crosscheck-exe.md) · [M7 BEEP & Raw](notes/track4-milestone7-beep-e256-and-raw-verifier.md) | **180 `leanchecker`-verified theorems** across 15 zero-Mathlib modules (`0 sorry`, `0 warnings`, `0 native_decide`, standard axioms only): WARP trees (`5.73M` sigs), Fiat–Shamir BCS, Char-2 Multiplicity Isometry, Factor-641 CRT bijection, finite-$s=51$ `CapacityMCA`, shared-RO `WARP-then-Wrap` (`+1` Q), `BatchedGKR` RLC, **`BEEP` `m=2` over `E256` (`188`b headroom, ZERO MCA)**, Dual-Rate Rate-`1/2` tight QROM bounds, live **`lake exe warp_crosscheck`** (`10/10` PASS), and native **`lake exe warp_verify_raw`** (`27/27` wire checks PASS) |

## Repository Layout

```text
lambda-leanvm/
├── README.md
├── CHANGELOG.md                      # Chronological log of all verified milestones
├── docs/
│   ├── landscape.md                  # State-of-the-art map (2024–2026)
│   ├── reading-list.md               # Prioritized papers & repos
│   ├── open-problems-and-angles.md   # Candidate research angles
│   └── publications/                 # ethresear.ch PQAI #1 post & ePrint Keccak-WARP paper draft
├── design/
│   ├── track2-multiplicity-whir-analysis.md # Char-2 isometry proof, capacity & QROM analysis
│   ├── track2-keccak-protocol-v1.md         # Keccak-WARP-v1.0 & Factor-641 Binary FRS spec
│   └── track3-sparkle-fpga-asic.md          # FPGA/ASIC architecture & lean-silicon audit
├── notes/                            # Verified benchmark, synthesis & formalization reports
├── formal/
│   └── warp-lean/                    # Track 4: 180 leanchecker-verified Lean 4 theorems (15 modules) + warp_verify_raw
├── prototypes/
│   ├── gpu-probe/                    # RX 9060 XT wgpu M4RI-8 & Vulkan WMMA microbenchmarks
│   ├── soundness-calc/               # Exact leanVM CWYZ26 port, QROM & Factor-641 FRS models
│   ├── leanvm-gpu/                   # Track 1: 100% VRAM-resident portable wgpu leanVM kernels
│   ├── leanvm-gpu-e2e/               # Track 1 M7: 755.6 ms byte-identical verified EF leanVM GPU prover
│   ├── leanvm-cpu-turbo/             # Track 1 CPU Turbo M4: drop-in TurboLeanVmProver (4.82 s 11.2k tree, 827.3 ms N_LOG=20, 0 diffs)
│   ├── leanvm-cuda-bmma/             # Track 1 CUDA M2: Full 5-kernel native NVIDIA CUDA suite (8/8 bit-exact emulator)
│   ├── keccak-warp-v1/               # Track 2: E2E Keccak-WARP-v1 (`e2e_xmss`), AVX-512 E256x4, Factor-641 FRS & PQ Merkle-Wrap
│   ├── keccak-warp-gpu/              # Track 2 GPU: Portable wgpu E256 + Keccak-384 + WARP-8 + Depth-12 Keccak GKR
│   └── leanvm-sparkle/               # Track 3: Lean 4 Sparkle HDL, AXI4-Stream/HBM2 U280 shell & Vivado TCL
└── repos/                            # Cloned reference repos (gitignored)
```
