# `leanvm-hdl` — Formally Verified `lambda-hdl` FPGA/ASIC Prover RTL for `leanVM`

Clean-sheet, deeply-embedded Lean 4 hardware RTL built on **[`lambda-hdl`](https://github.com/unbalancedparentheses/lambda-hdl)** (`0` `sorry`, pure Lean kernel axioms `[propext, Quot.sound]` only) and **synced directly to our M16 `leanvm-cpu-turbo` architecture** for Ethereum Foundation's `leanVM` (strictly standard 24-round Ethereum Keccak-$f[1600]$).

> **Scope note:** `leanvm-hdl` implements the verified FPGA/ASIC compute, hashing, and planar `syncBRAM`/HBM batch-streaming accelerator top-level (`LeanVMHbmProverTop` + `MerkleLeafHashCore`). Host-side control (VM trace generation, Fiat-Shamir transcript/PoW, WHIR query driver, PCIe/XRT host software) remains on CPU.

---

## Hardware Modules (20 Verified Designs, M16-Synced)

| Unit | File | Synced `leanvm-cpu-turbo` Stage | Architecture & Verification |
| :--- | :--- | :--- | :--- |
| **Unit 1** | [`LeanVMHDL/FieldTower.lean`](LeanVMHDL/FieldTower.lean) | `experimental_primitives` / M13 `gkr.rs` | `MulKPipe` (`GF(2^64)`, `1,318` XC7 LCs), `MulEPipe` (`GF(2^128)`), **`UnreducedEAccPipe`** (M13 unreduced bilinear MAC, `-67%` reductions) |
| **Unit 2** | [`LeanVMHDL/AffineGFNI.lean`](LeanVMHDL/AffineGFNI.lean) | `gkr_tables.rs` / `gkr_products.rs` / `gkr_skip.rs` | `GF2P8Affine` (`32` LCs), `GF2P8Mul` (`39` LCs), `RMFEPackProduct`, **`Cyclic5Quad3`** (`-20%` `E`-muls), **`SkipEvalGFNI`** (`320` LCs) |
| **Unit 3** | [`LeanVMHDL/KeccakPipe.lean`](LeanVMHDL/KeccakPipe.lean) | `witness_turbo.rs` / M16 `ntt_turbo.rs` | `KeccakRoundStage`, **`KeccakK3WitnessCore`** (`K=3` taps), **`MerkleLeafAbsorber`** & **`MerkleLeafHashCore`** (M16 `rw56_pad8` L0 & `rw32_pad0` WHIR `L1..L4`) |
| **Unit 4** | [`LeanVMHDL/FoldedStackL0.lean`](LeanVMHDL/FoldedStackL0.lean) | M13 `pcs_turbo.rs` (`Pairs::FoldedStack`) | **Zero-Write PCS L0 Round-1/Round-2 Fused Fold** (`F64` stack -> planar `E`, eliminates Round-1 HBM write+read) |
| **Unit 5** | [`LeanVMHDL/BusGkr2Round.lean`](LeanVMHDL/BusGkr2Round.lean) | M12/M13 `crates/lean_vm_turbo/src/gkr.rs` | **Two-Rounds-Per-Pass `4→1` Bus GKR** (`BusGridEvalX` zero-CLMUL `256` LCs + `BusFold4To1`, `-50%` Bus HBM passes) |
| **Unit 6** | [`LeanVMHDL/AdditiveNTT.lean`](LeanVMHDL/AdditiveNTT.lean) | `ntt_turbo.rs` | `AdditiveNTTButterfly` (`1 butterfly/cycle` over `GF(2^64)`) |
| **Unit 7** | [`LeanVMHDL/ProverTile.lean`](LeanVMHDL/ProverTile.lean) | Autonomous Batch Accelerator Top | Z3-verified **`LeanVMStreamCtrl`** (`40` LCs) + **`LeanVMProverTile`** + **`LeanVMAxiHbmShell`** (`2 × RAMB36E1`) + **`LeanVMHbmProverTop`** (planar `syncBRAM` → tile → `syncBRAM`) |

---

## Quick Verification

```bash
# 1. Zero-toolchain bit-exact Python golden verification (runs in <1s, also in CI)
python3 scripts/verify_models.py

# 2. Full hardware flow: Lean 4 build + 17-thm pure axiom audit + 9 Lean sims + 6 Z3 BMC/k-Ind proofs
#    + 20 CIRCT firtool lowerings + 6 RTL LEC + 5 ECP5 Gate-Level LEC + nextpnr-ecp5 post-route Fmax
#    + 3-way CppSim == Verilator batch co-simulation + Yosys Xilinx XC7 synthesis
# (Bootstrap ../repos/lambda-hdl first via `../scripts/setup.sh --hdl`)
nix develop ../repos/lambda-hdl --command make all

# 3. Live EF leanXMSS Rust proof -> 576 live vectors -> CppSim == Verilator RTL cross-check (0 bit diffs)
nix develop ../repos/lambda-hdl --command make live_crosscheck
```

See [`../notes/fpga/leanvm-hdl-architecture.md`](../notes/fpga/leanvm-hdl-architecture.md) for the complete Yosys XC7 PPA table and verification ledger.
