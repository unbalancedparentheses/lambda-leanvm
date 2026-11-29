# `leanvm-hdl` — Formally Verified `lambda-hdl` FPGA/ASIC Architecture (31 Designs, M16-Synced)

Verified hardware architecture report for [`leanvm-hdl/`](../../leanvm-hdl/), built cleanly in Lean 4 on **[`lambda-hdl`](https://github.com/unbalancedparentheses/lambda-hdl)** and synced directly to our M16 CPU prover (`leanvm-cpu-turbo/`) for Ethereum Foundation's `leanVM` (strictly standard 24-round Ethereum Keccak-$f[1600]$).

---

## 1. M16-Synced Hardware Units (31 Verified Designs)

| Unit | Module (`leanvm-hdl/LeanVMHDL/`) | Mirrors `leanvm-cpu-turbo` / EF `leanVM` Stage | Throughput / Latency | Verification |
| :--- | :--- | :--- | :--- | :--- |
| **1a–c** | `FieldTower.lean` (`MulKPipe`, `MulEPipe`, `UnreducedEAccPipe`) | `GF(2^64)` & `GF(2^128)` Karatsuba + M13 unreduced bilinear MAC (`-67%` reductions) | `1 mul/cycle` (1–2 cyc lat) | Lean kernel proofs (all EF `K_VECTORS`/`E_VECTORS`) + Lean sim + CIRCT `firtool` |
| **2a–e** | `AffineGFNI.lean` (`GF2P8Affine`, `GF2P8Mul`, `RMFEPackProduct`, `Cyclic5Quad3`, `SkipEvalGFNI`) | Keccak GKR `table_maps`, `products_gfni`, M5–M13 3-product Cyclic-5 (`-20%` `E`-muls), M6–M13 zero-spill `SkipEval` | `1 op/cycle` | Lean proofs + 65,536/65,536 `GF(2^8)` + Yosys RTL & Gate-Level LEC |
| **3a–d** | `KeccakPipe.lean` (`KeccakRoundStage`, `KeccakK3WitnessCore`, `MerkleLeafAbsorber`, `MerkleLeafHashCore`) | 24-rd Keccak-$f[1600]$ (0-gate `rho`/`pi`), M5–M16 `K=3` taps (`r ∈ {0,3,..,21}`), M16 branchless `rw56_pad8` (L0) & `rw32_pad0` (WHIR `L1..L4`) | `1 round/cycle` (24-cyc digest) | Lean Ethereum Keccak-256 proof + Z3 BMC & $k$-Induction `unsat` + live Verilator cosim |
| **4a–d** | `KeccakPipe24.lean` (`KeccakPipe24`, `MerkleNodeHashPipe`, `MerkleTreeReducer`, `FiatShamirSponge`) | **24-stage unrolled `1 perm/cycle` Keccak-$f[1600]$** + `K=3` tap mux, `1 parent/cycle` EF `merkle::hash_pair`, O(D) streaming 64-leaf→root reducer, bit-exact EF `transcript::Sponge` duplex challenger | **`1 perm/cycle`** (`24`-cyc pipe) | Lean kernel proof + live EF Merkle root & `FiatShamirState` Verilator cosim (`0` bit diffs) |
| **5** | `FoldedStackL0.lean` (`FoldedStackL0`) | M13 Zero-Write PCS L0 Round-1/Round-2 fused fold (`F64` stack -> planar `E`, `0` Round-1 HBM writes) | `1 quad/cycle` (4-cyc lat) | Lean 2-pass equivalence proof + live Verilator cosim |
| **6a–b** | `BusGkr2Round.lean` (`BusGridEvalX`, `BusFold4To1`) | M12/M13 Two-Rounds-Per-Pass `4→1` Bus GKR (`t = x = F64(2)` zero-CLMUL grid + 3-mul `4→1` fold, `-50%` HBM passes) | `1 quad/cycle` (2-cyc lat) | Lean 2-round equivalence proof + Yosys RTL & Gate LEC + live Verilator cosim |
| **7** | `AdditiveNTT.lean` (`AdditiveNTTButterfly`) | WHIR L0 Cantor/additive NTT over `GF(2^64)` | `1 butterfly/cycle` (1-cyc lat) | Lean proof + live Verilator cosim |
| **8a–d** | `ProverTile.lean` (`LeanVMStreamCtrl`, `LeanVMProverTile`, `LeanVMAxiHbmShell`, `LeanVMHbmProverTop`) | Z3-verified guarded streaming controller + 4-mode prover tile + autonomous planar `syncBRAM` batch engine | Autonomous `IDLE → STREAM → DRAIN` | Z3 BMC & $k$-Induction `unsat` + Yosys RTL & Gate LEC + live Verilator cosim |
| **9a–d** | `ProverArray.lean` (`SumcheckQuadAcc`, `CantorNTTStageGen`, `WhirQueryGather`, `LeanVMProverCluster4`) | **4-lane parallel prover cluster (`4 ops/cycle`)** + binary-field XOR sumcheck accumulator + Cantor NTT butterfly address/twiddle generator + EF WHIR `MerklePath` sibling gather | **`4 ops/cycle`** per cluster (`1.0B ops/s` @ 250 MHz) | Lean proofs + Z3 BMC & $k$-Induction `unsat` + Yosys RTL & Gate LEC + live Verilator cosim |
| **10a–c** | `AxiHbmTop.lean` (`LeanVMAxiLiteCSR`, `LeanVMHbmBurstDMA`, `LeanVMFpgaTop`) + `fpga/aws-f2/` | ARM AMBA **AXI4-Lite 32-bit CSR Slave** (+ zero-drift `leanvm_csr_regs.h`) + **4-beat 64B AXI4-Burst HBM2 Read DMA** + complete SoC + AWS F2 VU47P `cl_leanvm_top.sv` (`4` clusters + `8` `KeccakPipe24`) | `64B` AXI4 bursts -> `1 quad/cycle` + CSR telemetry | Z3 ARM IHI 0022E BMC & $k$-Induction `unsat` + Gate LEC + `nextpnr-ecp5` P&R + live AXI4/HBM2 Verilator cosim |
| **11a–b** | `UltraScaleVU47P.lean` (`LeanVMUramPlanarBank`, `LeanVMHbmAxi3Channel`, 4× `.xdc`) | Xilinx UltraScale+ **`2 × URAM288`** (`4096 × 128b` = `64 KiB`, `0` LUTs) + PG276 **HBM2 IP (`hbm_0`, `AXI_00` 256-bit, 3 clock domains)** + `Backend.XDC.emitXDCTiming` | `400–500 MHz` URAM + `450 MHz` HBM2 AXI3 | `synth_xilinx -family xcup` (`2 × URAM288`, `1 × hbm_0`) + `4,096/4,096` `URAM288_stub.v` Verilator cosim + `4/4` fail-closed `check_xdc.py` |

---

## 2. Live Measured FPGA Synthesis (Xilinx XC7) & Post-Route P&R (Lattice ECP5-85F)

| Module | XC7 LCs | ECP5-85F Routed (`TRELLIS_COMB` / `FF` / `DP16KD`) | ECP5-85F Post-Route **Fmax** | Backend & Gate-Level LEC |
| :--- | ---: | :--- | ---: | :--- |
| `SkipEvalGFNI` (8-lane) | `320` | `936` / `64` / `0` | **`363.37 MHz`** | RTL LEC + **Gate-Level LEC PASS** |
| `LeanVMHbmBurstDMA` (4-beat 64B AXI4) | `6` | `51` / `61` / `0` | **`266.03 MHz`** | RTL LEC + **Gate-Level LEC PASS** + Z3 ARM IHI 0022E `unsat` |
| `SumcheckQuadAcc` (4-lane `GF(2^128)`) | `416` | `456` / `160` / `0` | **`219.88 MHz`** | RTL LEC + **Gate-Level LEC PASS** + Z3 BMC & $k$-Ind `unsat` |
| `LeanVMAxiHbmShell` | `32` | `238` / `301` / **`4 × DP16KD`** | **`208.94 MHz`** | Z3 BMC & $k$-Ind `unsat` |
| `WhirQueryGather` (EF `MerklePath`) | `81` | `200` / `36` / `0` | **`176.06 MHz`** | RTL LEC + **Gate-Level LEC PASS** + Z3 BMC & $k$-Ind `unsat` |
| `CantorNTTStageGen` (`log_n ≤ 24`) | `282` | `898` / `55` / `0` | **`152.46 MHz`** | RTL LEC + **Gate-Level LEC PASS** + Z3 BMC & $k$-Ind `unsat` |
| `LeanVMAxiLiteCSR` (30-reg BAR0 Slave) | `522` | `2,252` / `629` / `0` | **`139.28 MHz`** | RTL LEC + **Gate-Level LEC PASS** + Z3 ARM IHI 0022E `unsat` |
| `LeanVMStreamCtrl` (FSM) | `40` | `108` / `47` / `0` | **`136.00 MHz`** | RTL LEC + **Gate-Level LEC PASS** + Z3 BMC & $k$-Ind `unsat` |
| `MulKPipe` (`64×64` Karatsuba) | `1,318` | `1,981` / `128` / `0` (`2%` ECP5-85F) | Routed cleanly | Lean `K_VECTORS` + CIRCT `firtool` |
| `BusGridEvalX` (0 CLMULs) | `256` | `405` / `384` / `0` | Routed cleanly | RTL LEC + **Gate-Level LEC PASS** |
| `GF2P8Mul` / `GF2P8Affine` | `39` / `32` | `76` / `8` & `57` / `8` | Routed cleanly | RTL LEC + **Gate-Level LEC PASS** + mutant **REJECTED** |

---

## 3. Complete Formal, Post-Route & Full-SoC Live-Proof Verification Summary (`make -C leanvm-hdl all live_crosscheck full_soc_crosscheck`)

- **Pure Lean 4.32.1 Kernel Axiom Audit (`make audit`)**: **`20/20` theorems** verified with **`[propext, Quot.sound]` ONLY** (`0` `sorryAx`, `0` `bv_decide`, `0` `ofReduceBool`, `0` `trustCompiler`).
- **Lean Cycle-Accurate Simulations (`lake exe leanvm-hdl-gen`)**: **`12/12` PASS** bit-exact against EF `repos/leanVM` vectors (including 24-stage `MerkleNodeHashPipe` @ `1/cycle`, `CantorNTTStageGen`, `WhirQueryGather`, `MerkleLeafHashCore`, and autonomous `LeanVMHbmProverTop`).
- **Static IR & CDC Checks (`LambdaHDL.Check.checkDesign`)**: **`31/31` designs OK**.
- **CIRCT `firtool 1.163.0`**: **`31/31` FIRRTL 4.0 → SystemVerilog lowerings OK**.
- **Fail-Closed Z3 5.4.1 SMT2 Formal Proofs (`16/16` `unsat`, 8 modules × BMC + Unbounded $k$-Induction)**:
  - `KeccakK3WitnessCore`, `LeanVMAxiHbmShell`, `LeanVMStreamCtrl`, `SumcheckQuadAcc`, `CantorNTTStageGen`, `WhirQueryGather`, `LeanVMAxiLiteCSR`, `LeanVMHbmBurstDMA` → ALL **`unsat`**.
- **Non-Vacuous Yosys RTL & Gate-Level LEC (`11/11` RTL LEC + `10/10` Gate-Level LEC + `1/1` Mutant Rejected)**:
  - `Direct SV ≡ CIRCT firtool SV` proved via 4-cycle pure-I/O SAT miter on 11 designs; 1-bit inverted `GF2P8Mul_mutant.sv` cleanly **REJECTED**.
  - `RTL SV ≡ Yosys synth_ecp5 Gate Netlist` proved via 4-cycle SAT miter across 10 designs + real `nextpnr-ecp5 --85k` post-route timing.
- **AWS F2 VU47P Custom Logic Shell Lint (`make lint_f2`)**: `fpga/aws-f2/cl_leanvm_top.sv` (`4 × LeanVMFpgaTop + 8 × MerkleNodeHashPipe`) passes `verilator --lint-only -Wall` with zero errors.
- **Live EF `leanXMSS` Proof ↔ Verilator 5.054 Full-SoC Co-Verification (`make live_crosscheck full_soc_crosscheck`, `0` bit diffs)**:
  - Proved a live `leanXMSS` batch (`64` sigs, `243,700 B`, `0` byte diffs vs. EF `ExperimentalProver`) and verified:
    - **`LeanVMFpgaTop` (ARM AXI4-Lite CSR + 512 × 64B AXI4-Burst HBM2 DMA via `fpga/aws-f2/host_driver.hpp`):** `512/512` vectors across Modes `0..3` (`131–134` cycles/128) + exact on-chip `GF(2^128)` CSR sumcheck readback, `CantorNTTStageGen` `1,024/1,024` butterfly addresses (`log_n=8, stages 0..7`), `WhirQueryGather` `96/96` EF sibling steps.
    - **`LeanVMProverCluster4` (`4 ops/cycle` parallel array):** `512/512` vectors in `32` cycles/mode + exact 4-lane cross-tile sumcheck accumulation.
    - **`MerkleNodeHashPipe` (24-stage unrolled `KeccakPipe24`):** `32/32` live EF parent hashes @ **`1 parent/cycle`**.
    - **`MerkleTreeReducer` (autonomous 64-leaf streaming reducer):** exact 256-bit EF Merkle root in `1,829` cycles.
    - **`FiatShamirSponge` (exact EF `transcript::Sponge`):** `INIT + 6×OBSERVE (auto-duplex rollover) + SAMPLE + 2×OBSERVE + SAMPLE` bit-exact vs. EF `FiatShamirState`.
    - **`MerkleLeafHashCore`:** `64/64` leaves bit-exact (`32` `rw56_pad8` L0 + `32` `rw32_pad0` WHIR `L1..L4`, `8` `K=3` witness taps/leaf).
---

## 4. Open-Source SkyWater `sky130` 130 nm ASIC Synthesis & Gate-Level Equivalence (`make asic_sky130`)

Measured live with Yosys + ABC against SkyWater `sky130_fd_sc_hd__tt_025C_1v80.lib` (`200 MHz` / `5.0 ns` target):

| Module | Std Cells | Flip-Flops | Die Area (`µm²`) | Die Area (`mm²`) | `RTL ≡ sky130` Gate LEC |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `GF2P8Affine` | `144` | `8` | `990.95` | `0.00099` | **Unbounded Proved** |
| `GF2P8Mul` | `156` | `8` | `1,084.79` | `0.00108` | **Unbounded Proved** |
| `SkipEvalGFNI` (8-lane) | `1,280` | `64` | `8,571.97` | `0.00857` | **Unbounded Proved** |
| `BusGridEvalX` (0 CLMULs) | `1,159` | `384` | `12,858.58` | `0.01286` | **Unbounded Proved** |
| `MulKPipe` (`64×64` Karatsuba) | `4,637` | `128` | `32,771.43` | `0.03277` | Synthesized (`check -assert`) |
| `LeanVMStreamCtrl` | `247` | `47` | `2,029.45` | `0.00203` | **Proved (8-cyc Miter)** |
| `LeanVMHbmBurstDMA` (4-beat 64B AXI4) | `253` | `61` | `2,173.33` | `0.00217` | **Unbounded Proved** |
| `SumcheckQuadAcc` (4-lane `GF(2^128)`) | `1,689` | `160` | `11,544.82` | `0.01154` | **Unbounded Proved** |
| `CantorNTTStageGen` (`log_n ≤ 24`) | `706` | `55` | `4,789.59` | `0.00479` | **Unbounded Proved** |
| `WhirQueryGather` (EF `MerklePath`) | `324` | `36` | `2,282.19` | `0.00228` | **Unbounded Proved** |
| `LeanVMAxiLiteCSR` (30-reg BAR0 Slave) | `2,587` | `629` | `24,358.36` | `0.02436` | **Unbounded Proved** |

## 5. Unbounded PDR Equivalence, Non-Vacuity Covers & End-to-End Rust Offload

- **Unbounded Sequential Equivalence (`make lec_unbounded`, ABC `dprove`/PDR, $\forall t \ge 0$):** **`10/10` RTL LEC (`Direct ≡ CIRCT firtool`)** AND **`10/10` Post-Synthesis ECP5 Gate-Level LEC (`RTL ≡ synth_ecp5`)** proved unconditionally for all time!
- **Z3 Non-Vacuity Reachability Covers (`make z3`):** **`10/10` `sat`** across `LeanVMStreamCtrl` (`STREAM`, `DRAIN`, `done`), `KeccakK3WitnessCore` (`K=3 tap`, `done`), `SumcheckQuadAcc` (`accum`), `CantorNTTStageGen` (`busy`, `done`), and `WhirQueryGather` (`busy`, `done`).
- **Live End-to-End Rust ↔ Verilator/FPGA RTL Offload (`make rtl_offload`):** `prove_with_rtl` proves a live `leanXMSS` leaf (`64` sigs, `243,700 B`, `0` byte diffs vs. EF) while offloading a full `256`-leaf Merkle tree (`255` parent hashes in `463` cycles on `KeccakPipe24`), `512` Mode `0..3` ops via `512 × 64B` AXI4-Burst HBM2 DMA + AXI4-Lite CSR sumcheck (`529` active cycles on `LeanVMFpgaTop`), and EF `FiatShamirSponge` duplex transcripting (`8` cmds in `83` cycles) directly onto our RTL (`0` bit diffs).
- **Turnkey AWS F2 VU47P Deployment:** [`fpga/aws-f2/run_aws_f2.sh`](../../leanvm-hdl/fpga/aws-f2/run_aws_f2.sh) packages all VU47P SV/XDC/Vivado TCL/driver files (`--package`) and runs Vivado P&R (`--vivado-local`) the moment AWS F2 credentials are configured.
