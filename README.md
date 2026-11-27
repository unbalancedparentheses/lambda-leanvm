# ZK Research — Next-Generation Hash-Based Proving Systems

Research & engineering workspace for post-quantum, **standard 24-round Ethereum Keccak-f[1600]** hash-based proving systems across **4 parallel tracks**.

## Completed Tracks & Key Results

| Track | Scope & Compatibility | Location | Headline Verified Result |
| :--- | :--- | :--- | :--- |
| **Track 1** | **100% `leanVM`-compatible** portable `wgpu` GPU prover (AMD / NVIDIA / Metal) **+ Native CUDA 1-bit `BMMA` backend** | [prototypes/leanvm-gpu/](prototypes/leanvm-gpu/) · [prototypes/leanvm-gpu-e2e/](prototypes/leanvm-gpu-e2e/) · [prototypes/leanvm-cuda-bmma/](prototypes/leanvm-cuda-bmma/) · [M4 notes](notes/track1-milestone4-verified-e2e-proof.md) · [M5 CUDA BMMA](notes/track1-cuda-bmma-design.md) | **100% BYTE-IDENTICAL** proofs passing EF's `verifier::verify_keccak_batch` (`N_LOG=14/16/20`, `282.0 KiB`, verify `4.68 ms`); **`921.0 ms`** (`1,139K perms/s`) 12-layer GPU core on $350 RX 9060 XT (matching 9950X, 1.31× vs M4 Max); native CUDA `mma.sync.aligned.m16n8k256...and.popc` (`4/4` bit-exact warp-32 PTX emulator, single `K=256` step for `Layer::table`, ready for `sm_89`/`sm_90`/`sm_120`) |
| **Track 2** | **Next-gen Keccak-heavy protocol** (`Keccak-WARP-v1`: 100–128b QROM, standard 24-rd Keccak-384, `GF(2^256)`, WARP-8, Direct `leanXMSS`, Factor-641 Binary FRS) | [prototypes/keccak-warp-v1/](prototypes/keccak-warp-v1/) · [design](design/track2-keccak-protocol-v1.md) · [M5 E2E notes](notes/track2-milestone5-e2e-binary.md) | **Single-binary E2E `e2e_xmss` (`prove_xmss_warp -> to_bytes() -> verify_xmss_warp`, 0 projections, 19/19 tests incl. 7 tamper rejections)**: **`11,200` `leanXMSS` sigs** (`2.08M` standard Keccak perms) verified in **`50.2 / 55.5 ms`** (`< 5 µs/sig`) at **100b / 128b QROM** (`3.06 / 3.84 MiB` proof, **0% prove-time penalty** 100b → 128b QROM, `42.3 s` CPU scalar-`E256` GKR; WARP-8 + WHIR only `11.8%` of wall time) + `1.00 GiB/s` Factor-641 Binary FRS PFA |
| **Track 3** | **100% `leanVM`-compatible** Lean 4–verified FPGA/ASIC prover hardware (`Verilean/sparkle`) + **512-bit AXI4-Stream / HBM2 U280 Shell** | [prototypes/leanvm-sparkle/](prototypes/leanvm-sparkle/) · [M3 notes](notes/track3-milestone3-prover-tile.md) · [M4 FPGA shell](notes/track3-milestone4-fpga-shell.md) | **Lean 4.32.1 kernel-checked (`0 sorry`)**, **14 SystemVerilog modules** including `leanvm_u280_shell.sv` (constructive ARM §2.2.1 stall-invariance proofs without `Classical.choice`), **7,341 LUTs = 0.42% of Alveo U280** (**0 DSP48E2, 0 CARRY8, 0 backpressure LUT penalty**), **12/12 Verilator 5.052 PASS** (286 randomized stall cycles), Vivado 350 MHz Alveo U280 / AWS F2 TCL+XDC |
| **Track 4** | **Lean 4 formal soundness proof of WARP** (`ePrint 2025/753`) **+ Fiat–Shamir BCS + Verified Verifier** | [formal/warp-lean/](formal/warp-lean/) · [M2 notes](notes/track4-milestone2-depth-sumcheck.md) · [M3 BCS & Verifier](notes/track4-milestone3-bcs-verified-verifier.md) | **90 kernel-checked theorems** (`lake env leanchecker WarpLean` PASS, **0 `sorry`, 0 `native_decide`, standard axioms only**) covering erasure recovery, spot-check counting, multilinear sumcheck, unbounded $D$-level $M$-ary WARP tree extraction (5.7M sigs @ 100b/128b QROM), Fiat–Shamir BCS ROM/QROM compilation, and executable verified `verifyWarpStep` (5 `by decide` smoke tests) |

## Repository Layout

```text
zk-research/
├── README.md
├── docs/
│   ├── landscape.md                  # State-of-the-art map (2024–2026)
│   ├── reading-list.md               # Prioritized papers & repos
│   └── open-problems-and-angles.md   # Candidate research angles
├── design/
│   ├── track2-multiplicity-whir-analysis.md # Char-2 isometry proof, capacity & QROM analysis
│   ├── track2-keccak-protocol-v1.md         # Keccak-WARP-v1.0 & Factor-641 Binary FRS spec
│   └── track3-sparkle-fpga-asic.md          # FPGA/ASIC architecture & lean-silicon audit
├── notes/                            # Verified benchmark, synthesis & formalization reports
├── formal/
│   └── warp-lean/                    # Track 4: Lean 4 WARP + Fiat–Shamir BCS + Verified Verifier (90 theorems)
├── prototypes/
│   ├── gpu-probe/                    # RX 9060 XT wgpu M4RI-8 & Vulkan WMMA microbenchmarks
│   ├── soundness-calc/               # Exact leanVM CWYZ26 port, QROM & Factor-641 FRS models
│   ├── leanvm-gpu/                   # Track 1: 100% VRAM-resident portable wgpu leanVM kernels
│   ├── leanvm-gpu-e2e/               # Track 1 M4: Byte-identical verified EF leanVM GPU prover
│   ├── leanvm-cuda-bmma/             # Track 1 M5: Native NVIDIA CUDA 1-bit BMMA Tensor-Core backend
│   ├── keccak-warp-v1/               # Track 2: E2E Keccak-WARP-v1 binary (`e2e_xmss`), AVX-512 E256x4 & Factor-641 FRS
│   ├── keccak-warp-gpu/              # Track 2 GPU: Portable wgpu E256 + Keccak-384 + WARP-8 + Depth-12 Keccak GKR
│   └── leanvm-sparkle/               # Track 3: Lean 4 Sparkle HDL, AXI4-Stream/HBM2 U280 shell & Vivado TCL
└── repos/                            # Cloned reference repos (gitignored)
```
