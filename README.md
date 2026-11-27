# ZK Research — Next-Generation Hash-Based Proving Systems

Research & engineering workspace for post-quantum, **standard 24-round Ethereum Keccak-f[1600]** hash-based proving systems across **4 parallel tracks**.

## Completed Tracks & Key Results

| Track | Scope & Compatibility | Location | Headline Verified Result |
| :--- | :--- | :--- | :--- |
| **Track 1** | **100% `leanVM`-compatible** portable `wgpu` GPU prover (AMD / NVIDIA / Metal) | [prototypes/leanvm-gpu/](prototypes/leanvm-gpu/) · [notes](notes/track1-milestone3-full-gpu-prover.md) | All 7 Keccak GKR + PCS Commit stages **100% bit-exact** resident in 6.7 GiB VRAM (`Witness` 28.9 ms = 4.6× vs 9950X, `TableMaps` 2.49 ms = 5.9× vs 9950X GFNI, `PackProducts` 9.8 ms peak = 131 TOPS-bit, `Keccak Merkle` 730M/s; **1,067 ms** full 12-layer core on $350 RX 9060 XT, projected **202–270 ms** on RTX 4090/5090/H100) |
| **Track 2** | **Next-gen Keccak-heavy protocol** (`Keccak-WARP-v1`: 100–128b QROM, standard 24-rd Keccak-384, `GF(2^256)`, WARP-8, Direct `leanXMSS`, Factor-641 Binary FRS) | [prototypes/keccak-warp-v1/](prototypes/keccak-warp-v1/) · [design](design/track2-keccak-protocol-v1.md) · [notes](notes/track2-milestone4-direct-xmss-warp.md) | **725.3M/s** AVX-512 Keccak, **43–164 ms** parallel WARP-8 (100b/128b QROM, 13/13 tests incl. 7 tamper tests), **1.00 GiB/s** Factor-641 Binary FRS PFA (`N = 42,007,935`), **4.0×** padded witness cut via Direct `leanXMSS` (**~4,000 sigs/s @ 128b QROM**, **3.65×** faster than 128b `leanVM` recursion) |
| **Track 3** | **100% `leanVM`-compatible** Lean 4–verified FPGA/ASIC prover hardware (`Verilean/sparkle`) | [prototypes/leanvm-sparkle/](prototypes/leanvm-sparkle/) · [notes](notes/track3-milestone3-prover-tile.md) | **158/158** Lean 4.32.1 kernel jobs (`0 sorry`), **13 SystemVerilog modules (22,084 lines)**, **0 DSP48E2 & 0 CARRY8** on Yosys 0.70 UltraScale+, **11/11 Verilator 5.052 PASS** at 1 beat/cycle (Alveo U280: **36–50 ms**; 5nm ASIC: **3.5–5.2 ms** for 1M Keccak GKR) |
| **Track 4** | **Lean 4 formal soundness proof of WARP** (`ePrint 2025/753`) backing Track 2 | [formal/warp-lean/](formal/warp-lean/) · [notes](notes/track4-milestone2-depth-sumcheck.md) | **64 kernel-checked theorems** (`lake env leanchecker WarpLean` PASS, **0 `sorry`, 0 `native_decide`, standard axioms only**) proving linear-code erasure recovery, spot-check counting, multilinear sumcheck soundness, and unbounded $D$-level $M$-ary WARP tree extraction (up to **5.7M `leanXMSS` sigs** @ 100b/128b QROM) |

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
│   └── warp-lean/                    # Track 4: Lean 4 formal soundness proof of WARP (64 theorems)
├── prototypes/
│   ├── gpu-probe/                    # RX 9060 XT wgpu M4RI-8 & Vulkan WMMA microbenchmarks
│   ├── soundness-calc/               # Exact leanVM CWYZ26 port, QROM & Factor-641 FRS models
│   ├── leanvm-gpu/                   # Track 1: 100% VRAM-resident portable wgpu leanVM prover
│   ├── keccak-warp-v1/               # Track 2: Rust Keccak-WARP-v1, Direct XMSS & Factor-641 FRS
│   └── leanvm-sparkle/               # Track 3: Lean 4 Sparkle HDL, 13 SV modules & Verilator TB
├── papers/                           # Local PDFs (gitignored)
└── repos/                            # Cloned reference repos (gitignored)
```
