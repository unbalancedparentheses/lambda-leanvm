# `leanvm-hdl` — Formally Verified `lambda-hdl` FPGA/ASIC Architecture (M16-Synced)

Verified hardware architecture report for [`leanvm-hdl/`](../../leanvm-hdl/), built cleanly in Lean 4 on **[`lambda-hdl`](https://github.com/unbalancedparentheses/lambda-hdl)** and synced directly to our M16 CPU prover (`leanvm-cpu-turbo/`) for Ethereum Foundation's `leanVM` (strictly standard 24-round Ethereum Keccak-$f[1600]$).

---

## 1. M16-Synced Hardware Units (20 Verified Designs)

| Unit | Module (`leanvm-hdl/LeanVMHDL/`) | Mirrors `leanvm-cpu-turbo` M16 Stage | Throughput / Latency | Verification |
| :--- | :--- | :--- | :--- | :--- |
| **1a–c** | `FieldTower.lean` (`MulKPipe`, `MulEPipe`, `UnreducedEAccPipe`) | `GF(2^64)` & `GF(2^128)` Karatsuba + M13 unreduced bilinear MAC (`-67%` reductions) | `1 mul/cycle` (1–2 cyc lat) | Lean kernel proofs (all EF `K_VECTORS`/`E_VECTORS`) + Lean sim + CIRCT `firtool` |
| **2a–e** | `AffineGFNI.lean` (`GF2P8Affine`, `GF2P8Mul`, `RMFEPackProduct`, `Cyclic5Quad3`, `SkipEvalGFNI`) | Keccak GKR `table_maps`, `products_gfni`, M5–M13 3-product Cyclic-5 (`-20%` `E`-muls), M6–M13 zero-spill `SkipEval` | `1 op/cycle` | Lean proofs + 65,536/65,536 `GF(2^8)` + Yosys LEC (`Direct ≡ firtool`) |
| **3a–d** | `KeccakPipe.lean` (`KeccakRoundStage`, `KeccakK3WitnessCore`, `MerkleLeafAbsorber`, `MerkleLeafHashCore`) | 24-rd Keccak-$f[1600]$ (0-gate `rho`/`pi`), M5–M16 `K=3` taps (`r ∈ {0,3,..,21}`), M16 branchless `rw56_pad8` (L0) & `rw32_pad0` (WHIR `L1..L4`) hasher | `1 round/cycle` (24-cyc digest) | Lean Ethereum Keccak-256 proof + Z3 BMC & $k$-Induction `unsat` + 3-way Verilator cosim |
| **4** | `FoldedStackL0.lean` (`FoldedStackL0`) | M13 Zero-Write PCS L0 Round-1/Round-2 fused fold (`F64` stack -> planar `E`, 0 Round-1 HBM writes) | `1 quad/cycle` (4-cyc lat) | Lean 2-pass equivalence proof + 3-way Verilator cosim |
| **5a–b** | `BusGkr2Round.lean` (`BusGridEvalX`, `BusFold4To1`) | M12/M13 Two-Rounds-Per-Pass `4→1` Bus GKR (`t = x = F64(2)` zero-CLMUL grid + 3-mul `4→1` fold, `-50%` HBM passes) | `1 quad/cycle` (2-cyc lat) | Lean 2-round equivalence proof + Yosys LEC + 3-way Verilator cosim |
| **6** | `AdditiveNTT.lean` (`AdditiveNTTButterfly`) | WHIR L0 Cantor/additive NTT over `GF(2^64)` | `1 butterfly/cycle` (1-cyc lat) | Lean proof + 3-way Verilator cosim |
| **7a–d** | `ProverTile.lean` (`LeanVMStreamCtrl`, `LeanVMProverTile`, `LeanVMAxiHbmShell`, `LeanVMHbmProverTop`) | Z3-verified guarded streaming controller + 4-mode prover tile + autonomous planar `syncBRAM` batch accelerator | Autonomous `IDLE → STREAM → DRAIN` batch engine | Z3 BMC & Unbounded $k$-Induction `unsat` + Yosys LEC + 3-way Verilator batch cosim |

---

## 2. Live Measured FPGA Synthesis (Xilinx XC7) & Post-Route P&R (Lattice ECP5-85F)

| Module | XC7 LCs (LUTs) | XC7 FFs / BRAM | ECP5-85F Routed (`TRELLIS_COMB` / `FF` / `DP16KD`) | ECP5-85F Post-Route **Fmax** | Backend & Gate-Level LEC |
| :--- | ---: | :--- | :--- | ---: | :--- |
| `GF2P8Affine` | `32` (`48` LUTs) | `8` `FDRE` | `57` / `8` / `0` | 1-cyc input→FF | RTL LEC + **Gate-Level LEC PASS** |
| `GF2P8Mul` | `39` (`45` LUTs) | `8` `FDRE` | `76` / `8` / `0` | 1-cyc input→FF | RTL LEC + **Gate-Level LEC PASS** + mutant **REJECTED** |
| `BusGridEvalX` (0 CLMULs) | `256` (`384` LUTs) | `384` `FDRE` | `405` / `384` / `0` | 1-cyc input→FF | RTL LEC + **Gate-Level LEC PASS** |
| `SkipEvalGFNI` (8-lane) | `320` (`448` LUTs) | `64` `FDRE` | `936` / `64` / `0` | **`363.37 MHz`** | RTL LEC + **Gate-Level LEC PASS** |
| `MulKPipe` (64×64 Karatsuba) | `1,318` (`1,715` LUTs) | `128` `FDRE` | `1,981` / `128` / `0` (`2%` ECP5-85F) | 2-stage pipe | Lean `K_VECTORS` + CIRCT `firtool` |
| `LeanVMStreamCtrl` (FSM) | `40` (`45` LUTs) | `47` `FDRE`, `8 CARRY4` | `108` / `47` / `0` | **`136.00 MHz`** | RTL LEC + **Gate-Level LEC PASS** + Z3 BMC & $k$-Ind `unsat` |
| `LeanVMAxiHbmShell` | `32` (`35` LUTs) | `35` `FDRE`, **`2 × RAMB36E1`** | `238` / `301` / **`4 × DP16KD`** | **`208.94 MHz`** | Z3 BMC & $k$-Ind `unsat` |

---

## 3. Complete Formal, Post-Route & Live-Proof Verification Summary (`make -C leanvm-hdl all live_crosscheck`)

- **Pure Lean 4.32.1 Kernel Axiom Audit (`make audit`)**: **`17/17` theorems** verified with **`[propext, Quot.sound]` ONLY** (`0` `sorryAx`, `0` `bv_decide`, `0` `ofReduceBool`, `0` `trustCompiler`).
- **Lean Cycle-Accurate Simulations (`lake exe leanvm-hdl-gen`)**: **`9/9` PASS** bit-exact against EF `repos/leanVM` vectors (including `MerkleLeafHashCore` `rw56_pad8`/`rw32_pad0` and autonomous 2-element `syncBRAM → FoldedStackL0 → syncBRAM` batch execution on `LeanVMHbmProverTop`).
- **Static IR & CDC Checks (`LambdaHDL.Check.checkDesign`)**: **`20/20` designs OK**.
- **CIRCT `firtool 1.163.0`**: **`20/20` FIRRTL 4.0 → SystemVerilog lowerings OK**.
- **Fail-Closed Z3 5.4.1 SMT2 Formal Proofs (`6/6` `unsat`)**:
  - `KeccakK3WitnessCore` (BMC depth 28 + Unbounded $k$-Induction) → **`unsat`**
  - `LeanVMAxiHbmShell` (BMC depth 12 + Unbounded $k$-Induction) → **`unsat`**
  - `LeanVMStreamCtrl` (BMC depth 16 + Unbounded $k$-Induction) → **`unsat`**
- **Non-Vacuous Yosys RTL & Gate-Level LEC (`6/6` RTL LEC + `5/5` Gate-Level LEC + `1/1` Mutant Rejected)**:
  - `Direct SV ≡ CIRCT firtool SV` proved via 4-cycle pure-I/O SAT miter on 6 designs; 1-bit inverted `GF2P8Mul_mutant.sv` cleanly **REJECTED**.
  - `RTL SV ≡ Yosys synth_ecp5 Gate Netlist` proved via 4-cycle SAT miter across 5 designs + real `nextpnr-ecp5 --85k` post-route timing (`363.37 MHz` `SkipEvalGFNI`, `208.94 MHz` `LeanVMAxiHbmShell`, `136.00 MHz` `LeanVMStreamCtrl`).
- **Live EF `leanXMSS` Rust Proof ↔ C++17 `CppSim` ↔ Verilator 5.054 RTL Co-Verification (`make live_crosscheck`, `576/576` PASS, `0` bit diffs):**
  - Proved a live `leanXMSS` batch (`64` sigs, `243,700 B`, `0` byte diffs vs. EF `ExperimentalProver`) and streamed **576 live EF Rust vectors** autonomously through `LeanVMHbmProverTop` & `MerkleLeafHashCore`:
    - `Mode0 AdditiveNTTButterfly`: **`128/128`** bit-exact (`132` cycles = `1/cyc` steady-state)
    - `Mode1 M13 FoldedStackL0`: **`128/128`** bit-exact (`135` cycles = `1/cyc` steady-state)
    - `Mode2 M12/13 BusFold4To1`: **`128/128`** bit-exact (`133` cycles = `1/cyc` steady-state)
    - `Mode3 M5-13 Cyclic5Quad3`: **`128/128`** bit-exact (`133` cycles = `1/cyc` steady-state)
    - `M16 MerkleLeafHashCore`: **`64/64`** leaves bit-exact (`32` `rw56_pad8` L0 + `32` `rw32_pad0` WHIR `L1..L4`, `8` `K=3` taps/leaf)
- **Zero-Toolchain Python Golden Suite (`scripts/verify_models.py`)**: ALL UNITS PASS.
