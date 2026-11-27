# ZK Research — Next-Generation Hash-Based Proving Systems

Research & engineering workspace for post-quantum, **standard 24-round Ethereum Keccak-f[1600]** hash-based proving systems across **4 parallel tracks**.

## Completed Tracks & Key Results

| Track | Scope & Compatibility | Location | Headline Verified Result |
| :--- | :--- | :--- | :--- |
| **Track 1** | **100% `leanVM`-compatible** portable `wgpu` GPU prover (AMD / NVIDIA / Metal) **+ Native CUDA 1-bit `BMMA` backend** | [prototypes/leanvm-gpu/](prototypes/leanvm-gpu/) · [prototypes/leanvm-gpu-e2e/](prototypes/leanvm-gpu-e2e/) · [prototypes/leanvm-cuda-bmma/](prototypes/leanvm-cuda-bmma/) · [M6 E2E notes](notes/track1-milestone6-full-gpu-whir-e2e.md) · [M5 CUDA BMMA](notes/track1-cuda-bmma-design.md) | **Beats 16-core Ryzen 9 9950X end-to-end on a $350 RX 9060 XT:** **`899.2 ms` peak / `902.3 ms` full suite (`1,166K perms/s`, `1.34×` M4 Max)** at `KECCAK_N_LOG=20` (`831.4 ms` standalone core), emitting **100% BYTE-IDENTICAL** proofs verified by EF's `verifier::verify_keccak_batch` (`N_LOG=14/16/20`, `282.0 KiB`, verify `4.66 ms`) + native CUDA 1-bit `BMMA` (`4/4` bit-exact warp-32 PTX emulator) + [`UPSTREAM_PR_GUIDE.md`](prototypes/leanvm-gpu-e2e/UPSTREAM_PR_GUIDE.md) |
| **Track 2** | **Next-gen Keccak-heavy protocol** (`Keccak-WARP-v1`: 100–128b QROM, standard 24-rd Keccak-384, `GF(2^256)`, WARP-8, Direct `leanXMSS`, Factor-641 Binary FRS, PQ Merkle-Only Wrap + `wgpu` GPU) | [prototypes/keccak-warp-v1/](prototypes/keccak-warp-v1/) · [prototypes/keccak-warp-gpu/](prototypes/keccak-warp-gpu/) · [M7 notes](notes/track2-milestone7-merkle-wrap-and-bitsliced-gkr.md) · [GPU notes](notes/track2-wgpu-keccak-warp.md) | **Single-binary E2E `e2e_xmss` (`25/25` tests, full tamper suite, 0 projections):** `M4RI-8` + 4-way AVX-512 `VPCLMULQDQ` `E256x4` (`424–482 sigs/s` CPU) + **Factor-641 Binary FRS** + **PQ-safe Merkle-Only WARP-then-Wrap** (`+1`-query Lean 4 margin) shrinks `11,200` `leanXMSS` sigs (`2.08M` Keccaks) to **`1.34 MiB` (`125.6 B/sig`, `44.7 ms` verify) at 100b QROM** and **`1.60 MiB` (`149.9 B/sig`, `47.3 ms` verify) at 128b QROM**; portable **`wgpu` GPU (`keccak-warp-gpu`, `6/6` bit-exact)** runs `11,200`-sig GPU core in **`12.37 s` (`905.2 sigs/s`, `30.1×` WARP-8 speedup)** on RX 9060 XT |
| **Track 3** | **100% `leanVM`-compatible** Lean 4–verified FPGA/ASIC prover hardware (`Verilean/sparkle`) + **512-bit AXI4-Stream / HBM2 U280 Shell** | [prototypes/leanvm-sparkle/](prototypes/leanvm-sparkle/) · [M3 notes](notes/track3-milestone3-prover-tile.md) · [M4 FPGA shell](notes/track3-milestone4-fpga-shell.md) | **Lean 4.32.1 kernel-checked (`0 sorry`)**, **14 SystemVerilog modules** including `leanvm_u280_shell.sv` (constructive ARM §2.2.1 stall-invariance proofs without `Classical.choice`), **7,341 LUTs = 0.42% of Alveo U280** (**0 DSP48E2, 0 CARRY8, 0 backpressure LUT penalty**), **12/12 Verilator 5.052 PASS** (286 randomized stall cycles), Vivado 350 MHz Alveo U280 / AWS F2 TCL+XDC |
| **Track 4** | **Lean 4 formal soundness proof of WARP** (`ePrint 2025/753`) **+ Fiat–Shamir BCS + Char-2 Isometry + Factor-641 FRS + `CapacityMCA`** | [formal/warp-lean/](formal/warp-lean/) · [M4 notes](notes/track4-milestone4-char2-frs-and-crosscheck.md) · [M5 CapacityMCA](notes/track4-milestone5-capacity-mca.md) | **144 `leanchecker`-verified theorems** across 12 modules (`0 sorry`, `0 warnings`, `0 native_decide`, standard axioms only; 4 headline optimality theorems use 0 axioms) covering WARP tree extraction (`5.73M` sigs), Fiat–Shamir BCS, executable `verifyWarpStep` + bit-exact `leanVM`/`GF(2^64)` cross-checks, **Char-2 Multiplicity Isometry**, **Factor-641 Binary FRS CRT bijection**, zero-big-$O$ finite-$s=51$ **`CapacityMCA`** (`r*=11`, tight `t_100=107 / t_128=141`), and **shared-RO `WARP-then-Wrap` QROM composition** (`+1` query margin) |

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
│   ├── leanvm-gpu-e2e/               # Track 1 M6: 899.2 ms byte-identical verified EF leanVM GPU prover
│   ├── leanvm-cuda-bmma/             # Track 1 M5: Native NVIDIA CUDA 1-bit BMMA Tensor-Core backend
│   ├── keccak-warp-v1/               # Track 2: E2E Keccak-WARP-v1 (`e2e_xmss`), AVX-512 E256x4, Factor-641 FRS & PQ Merkle-Wrap
│   ├── keccak-warp-gpu/              # Track 2 GPU: Portable wgpu E256 + Keccak-384 + WARP-8 + Depth-12 Keccak GKR
│   └── leanvm-sparkle/               # Track 3: Lean 4 Sparkle HDL, AXI4-Stream/HBM2 U280 shell & Vivado TCL
└── repos/                            # Cloned reference repos (gitignored)
```
