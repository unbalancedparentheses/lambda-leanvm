# ZK Research — Next-Generation Hash-Based Proving Systems

Research & engineering workspace for post-quantum, **standard 24-round Ethereum Keccak-f[1600]** hash-based proving systems across **4 parallel tracks**.

## Completed Tracks & Key Results

| Track | Scope & Compatibility | Location | Headline Verified Result |
| :--- | :--- | :--- | :--- |
| **Track 1** | **100% `leanVM`-compatible** portable `wgpu` GPU prover (AMD / NVIDIA / Metal) **+ Full 5-kernel Native CUDA 1-bit `BMMA` / `lop3` backend** | [prototypes/leanvm-gpu/](prototypes/leanvm-gpu/) · [prototypes/leanvm-gpu-e2e/](prototypes/leanvm-gpu-e2e/) · [prototypes/leanvm-cuda-bmma/](prototypes/leanvm-cuda-bmma/) · [M7 E2E notes](notes/track1-milestone7-sub700ms-gpu.md) · [CUDA M2](notes/track1-cuda-full-pipeline.md) | **Beats 16-core Ryzen 9 9950X by `1.22×` and Apple M4 Max by `1.60×` on a $350 RX 9060 XT:** **`755.6 ms` (`1,387,747 perms/s`)** end-to-end at `KECCAK_N_LOG=20`, emitting **100% BYTE-IDENTICAL** proofs verified by EF's `verifier::verify_keccak_batch` (`0` byte diffs at `N_LOG=14/16/20`, `282.0 KiB`, verify `4.56–4.74 ms`) + complete 5-kernel CUDA suite (`8/8` bit-exact warp-32 PTX emulator PASS, `-D__CUDACC__` validated) + [`UPSTREAM_PR_GUIDE.md`](prototypes/leanvm-gpu-e2e/UPSTREAM_PR_GUIDE.md) |
| **Track 2** | **Next-gen Keccak-heavy protocol** (`Keccak-WARP-v1`: 100–128b QROM, standard 24-rd Keccak-384, `GF(2^256)`, Hashcaster-2 `GFNI` GKR, WARP-8, Direct `leanXMSS`, Factor-641 Binary FRS, PQ Merkle-Wrap + `wgpu` GPU) | [prototypes/keccak-warp-v1/](prototypes/keccak-warp-v1/) · [prototypes/keccak-warp-gpu/](prototypes/keccak-warp-gpu/) · [M9 CPU notes](notes/track2-milestone9-hashcaster2-gfni-e256.md) · [GPU M2 notes](notes/track2-wgpu-keccak-warp-v2.md) | **BEATS `leanVM` ON BOTH CPU AND GPU AT FULL 100b & 128b QROM (`29/29` CPU tests, `7/7` GPU suites, 0 projections):** On 9950X CPU, `11,200` `leanXMSS` sigs (`2.08M` standard 24-rd Keccaks) prove in **`6.38 s` (`1,756.7 sigs/s` — `+61.5%` faster than 128b `leanVM` and faster than even 62b `leanVM`!)**; with Factor-641 Binary FRS + Batched Single-GKR + PQ Merkle-Wrap (`+1` Q Lean 4 margin): **`967.83 KiB` (`991,058 B` = `88.5 B/sig`!, `24.05 ms` verify) at 100b QROM** and **`1,232.41 KiB` (`1.204 MiB`, `112.7 B/sig`, `26.36 ms` verify) at 128b QROM** in `13.00 s`; on `$350` RX 9060 XT (`keccak-warp-gpu`): **`4.54 s` (`2,468.3 sigs/s`, `36.15×` WARP-8 speedup)** + verified E2E `e2e_xmss_gpu` (`2,323 sigs/s`) |
| **Track 3** | **100% `leanVM`-compatible** Lean 4–verified FPGA/ASIC prover hardware (`Verilean/sparkle`) + **512-bit AXI4-Stream / HBM2 U280 Shell** | [prototypes/leanvm-sparkle/](prototypes/leanvm-sparkle/) · [M3 notes](notes/track3-milestone3-prover-tile.md) · [M4 FPGA shell](notes/track3-milestone4-fpga-shell.md) | **Lean 4.32.1 kernel-checked (`0 sorry`)**, **14 SystemVerilog modules** including `leanvm_u280_shell.sv` (constructive ARM §2.2.1 stall-invariance proofs without `Classical.choice`), **7,341 LUTs = 0.42% of Alveo U280** (**0 DSP48E2, 0 CARRY8, 0 backpressure LUT penalty**), **12/12 Verilator 5.052 PASS** (286 randomized stall cycles), Vivado 350 MHz Alveo U280 / AWS F2 TCL+XDC |
| **Track 4** | **Lean 4 formal soundness proof of WARP** (`ePrint 2025/753`) **+ BCS + Char-2 Isometry + Factor-641 FRS + `CapacityMCA` + `BatchedGKR` + Live Rust Cross-Check** | [formal/warp-lean/](formal/warp-lean/) · [M5 CapacityMCA](notes/track4-milestone5-capacity-mca.md) · [M6 BatchedGKR](notes/track4-milestone6-batched-gkr-and-crosscheck-exe.md) | **152 `leanchecker`-verified theorems** across 13 zero-Mathlib modules (`0 sorry`, `0 warnings`, `0 native_decide`, standard axioms only; 4 optimality theorems use 0 axioms): WARP trees (`5.73M` sigs), Fiat–Shamir BCS, Char-2 Multiplicity Isometry, Factor-641 CRT bijection, zero-big-$O$ finite-$s=51$ `CapacityMCA` (`r*=11`, tight `t_100=107 / t_128=141`), shared-RO `WARP-then-Wrap` (`+1` Q margin), `BatchedGKR` RLC soundness, and live **`lake exe warp_crosscheck`** (`10/10` Rust→Lean JSON transcripts PASS) |

## Repository Layout

```text
zk-research/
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
│   └── warp-lean/                    # Track 4: 144 leanchecker-verified Lean 4 theorems (12 modules)
├── prototypes/
│   ├── gpu-probe/                    # RX 9060 XT wgpu M4RI-8 & Vulkan WMMA microbenchmarks
│   ├── soundness-calc/               # Exact leanVM CWYZ26 port, QROM & Factor-641 FRS models
│   ├── leanvm-gpu/                   # Track 1: 100% VRAM-resident portable wgpu leanVM kernels
│   ├── leanvm-gpu-e2e/               # Track 1 M7: 755.6 ms byte-identical verified EF leanVM GPU prover
│   ├── leanvm-cpu-turbo/             # Track 1 CPU Turbo: 853.4 ms (1.64x cold / 1.16x warm, 3.1x less RAM) byte-identical leanVM CPU prover
│   ├── leanvm-cuda-bmma/             # Track 1 CUDA M2: Full 5-kernel native NVIDIA CUDA suite (8/8 bit-exact emulator)
│   ├── keccak-warp-v1/               # Track 2: E2E Keccak-WARP-v1 (`e2e_xmss`), AVX-512 E256x4, Factor-641 FRS & PQ Merkle-Wrap
│   ├── keccak-warp-gpu/              # Track 2 GPU: Portable wgpu E256 + Keccak-384 + WARP-8 + Depth-12 Keccak GKR
│   └── leanvm-sparkle/               # Track 3: Lean 4 Sparkle HDL, AXI4-Stream/HBM2 U280 shell & Vivado TCL
└── repos/                            # Cloned reference repos (gitignored)
```
