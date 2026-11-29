# `leanvm-hdl` — Formally Verified `lambda-hdl` FPGA/ASIC Architecture (M16-Synced)

Verified hardware architecture report for [`leanvm-hdl/`](../../leanvm-hdl/), built cleanly in Lean 4 on **[`lambda-hdl`](https://github.com/unbalancedparentheses/lambda-hdl)** and synced directly to our M16 CPU prover (`leanvm-cpu-turbo/`) for Ethereum Foundation's `leanVM` (strictly standard 24-round Ethereum Keccak-$f[1600]$).

---

## 1. M16-Synced Hardware Units

| Unit | Module (`leanvm-hdl/LeanVMHDL/`) | Mirrors `leanvm-cpu-turbo` M16 Stage | Throughput / Latency | Formal & EDA Verification |
| :--- | :--- | :--- | :--- | :--- |
| **1a** | `FieldTower.lean` (`MulKPipe`) | `GF(2^64)` Karatsuba + `0x1B` reduction | `1 mul/cycle` (2-stage, 1-cycle lat) | Lean kernel proofs (all 3 EF `K_VECTORS`) + Lean sim + CIRCT `firtool` |
| **1b** | `FieldTower.lean` (`MulEPipe`) | `GF(2^128) = K[y]/(y^2+xy+1)` planar `(lo, hi)` | `1 mul/cycle` (3-stage, 2-cycle lat) | Lean kernel proofs (all 4 EF `E_VECTORS` + `y^2 = xy+1`) + Lean sim + CIRCT `firtool` |
| **1c** | `FieldTower.lean` (`UnreducedEAccPipe`) | M13 Unreduced bilinear MAC (`-67%` reductions) | `1 MAC/cycle`, reduce on flush only | Bit-exact Lean sim + CIRCT `firtool` |
| **2a–c** | `AffineGFNI.lean` (`GF2P8Affine`, `GF2P8Mul`, `RMFEPackProduct`) | Keccak GKR `table_maps` & `products_gfni` | `1 byte/cycle`, `1 6-pt RMFE pack/cycle` | Lean kernel proofs + exhaustive 65,536/65,536 `GF(2^8)` Python check + CIRCT `firtool` |
| **2d** | `AffineGFNI.lean` (`Cyclic5Quad3`) | M5–M13 Exact char-2 3-product Cyclic-5 (`-20%` `E`-muls) | `1 quad-pair/cycle` (2-cycle lat) | Lean equivalence proof + Lean sim + CIRCT `firtool` |
| **3a–c** | `KeccakPipe.lean` (`KeccakRoundStage`, `KeccakK3WitnessCore`, `MerkleLeafAbsorber`) | 24-rd Keccak-$f[1600]$ (0-gate `rho`/`pi`), M5–M16 `K=3` witness taps (`r ∈ {0,3,6,9,12,15,18,21}`), M16 branchless `rw56_pad8`/`rw32_pad0` Merkle absorber | `1 round/cycle` (or `1 perm/cycle` unrolled) | Lean Ethereum Keccak-256 `""` proof + Z3 BMC & Unbounded $k$-Induction `unsat` + Verilator |
| **4** | `FoldedStackL0.lean` (`FoldedStackL0`) | M13 Zero-Write PCS L0 Round-1/Round-2 fused fold (`F64` stack -> planar `E`, 0 Round-1 HBM writes) | `1 quad/cycle` (4-cycle lat) | Lean 2-pass equivalence proof + Lean sim + CIRCT `firtool` |
| **5a–b** | `BusGkr2Round.lean` (`BusGridEvalX`, `BusFold4To1`) | M12/M13 Two-Rounds-Per-Pass `4→1` Bus GKR (`t = x = F64(2)` zero-CLMUL grid + 3-mul `4→1` fold, `-50%` HBM passes) | `1 quad/cycle` (2-cycle lat) | Lean 2-round equivalence proof + Lean sim + CIRCT `firtool` |
| **6** | `AdditiveNTT.lean` (`AdditiveNTTButterfly`) | WHIR L0 Cantor/additive NTT over `GF(2^64)` | `1 butterfly/cycle` (1-cycle lat) | Lean proof + CIRCT `firtool` |
| **7a–b** | `ProverTile.lean` (`LeanVMProverTile`, `LeanVMAxiHbmShell`) | Composed multi-mode prover tile + planar `256 × 128-bit` `syncBRAM` HBM streaming shell | Guarded atomic FSM (`IDLE → RUN → DONE`) | Z3 BMC & Unbounded $k$-Induction `unsat` + Verilator + Yosys XC7 (`2 × RAMB36E1`, `35 LUTs`, `35 FDRE`, `0` latches) |

---

## 2. Live Verification Summary (2026-11-29)

- **Lean 4.32.1 (`lake build`)**: `15/15` jobs PASS, `0` errors, `0` warnings, `0` `sorry`.
- **Lean Cycle-Accurate Hardware Simulations (`lake exe leanvm-hdl-gen`)**: `7/7` PASS bit-exact against EF `repos/leanVM` vectors.
- **Static IR & CDC Checks (`LambdaHDL.Check.checkDesign`)**: `16/16` designs OK.
- **Fail-Closed Z3 5.4.1 SMT2 Formal Proofs**:
  - `KeccakK3WitnessCore_bmc.smt2` → **`unsat`**
  - `KeccakK3WitnessCore_kind.smt2` (Unbounded $k$-Induction) → **`unsat`**
  - `LeanVMAxiHbmShell_bmc.smt2` → **`unsat`**
  - `LeanVMAxiHbmShell_kind.smt2` (Unbounded $k$-Induction) → **`unsat`**
- **CIRCT `firtool 1.163.0`**: `16/16` FIRRTL 4.0 → SystemVerilog lowerings OK.
- **Verilator 5.054**: `--lint-only` PASS on `LeanVMProverTile`, `LeanVMAxiHbmShell`, and `KeccakK3WitnessCore`.
- **Yosys 0.71 Xilinx XC7 Synthesis (`LeanVMAxiHbmShell`)**: `2 × RAMB36E1` (planar `(lo, hi)` `syncBRAM`), `35` LUTs, `35` `FDRE`, `8` `CARRY4`, `1` `BUFG`, **`0` latches**.
- **Zero-Toolchain Python Golden Suite (`leanvm-hdl/scripts/verify_models.py`)**: ALL UNITS PASS.
