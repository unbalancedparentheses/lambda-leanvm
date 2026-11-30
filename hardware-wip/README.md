# `hardware-wip/` — FPGA/ASIC RTL for `leanVM` (work in progress)

> **Status: experimental, separate from the CPU prover.** Nothing here is needed to build, run or
> benchmark `leanvm-cpu-turbo/`, and none of it has run on real FPGA silicon yet.
>
> | Done | Not done |
> | :--- | :--- |
> | Lean 4 kernel theorems, Z3 BMC/k-induction proofs, ABC unbounded LEC (see below) | AWS F2 (VU47P) build: the HDK run stopped during routing with timing failing (WNS −0.208 ns, 388 nets not routed); no AFI/bitstream exists |
> | Verilator co-simulation, bit-exact against EF test vectors and the live Rust prover (`make rtl_offload`) | `fpga/aws-f2/cl_leanvm_silicon.sv` + `test_leanvm_f2_silicon.cpp` have never run on hardware |
> | Lattice ECP5 post-route Fmax, SkyWater sky130 synthesis + gate-level LEC | `build_vivado.tcl` / `run_aws_f2.sh --package` still target `cl_leanvm_top.sv`, not the silicon top |
>
> This directory was `leanvm-hdl/` until 2026-11-29; the Lean package is still named `leanvm-hdl`.

Clean-sheet formally verified Lean 4 hardware RTL built on **[`lambda-hdl`](https://github.com/unbalancedparentheses/lambda-hdl)** (synced 1:1 with our M16 CPU prover [`../leanvm-cpu-turbo/`](../leanvm-cpu-turbo/)) targeting standard 24-round Ethereum Keccak-$f[1600]$ and untouched EF `repos/leanVM/`.

## Hardware Architecture (33 Verified `lambda-hdl` Designs)

| File | Modules | Role & Throughput |
|---|---|---|
| [`LeanVMHDL/FieldTower.lean`](LeanVMHDL/FieldTower.lean) | `MulKPipe`, `MulEPipe`, `UnreducedEAccPipe` | `GF(2^64)` & `GF(2^128)` Karatsuba + M13 unreduced bilinear MAC (`1 mul/cycle`, `-67%` reductions) |
| [`LeanVMHDL/AffineGFNI.lean`](LeanVMHDL/AffineGFNI.lean) | `GF2P8Affine`, `GF2P8Mul`, `RMFEPackProduct`, `Cyclic5Quad3`, `SkipEvalGFNI` | Exact GFNI / RMFE pack + M5–M13 3-product Cyclic-5 (`-20%` `E`-muls) + M6–M13 zero-spill `SkipEval` |
| [`LeanVMHDL/KeccakPipe.lean`](LeanVMHDL/KeccakPipe.lean) | `KeccakRoundStage`, `KeccakK3WitnessCore`, `MerkleLeafAbsorber`, `MerkleLeafHashCore` | 0-gate `rho`/`pi`, M5–M16 `K=3` witness taps, M16 branchless `rw56_pad8` (L0) & `rw32_pad0` (WHIR) leaf hasher |
| [`LeanVMHDL/KeccakPipe24.lean`](LeanVMHDL/KeccakPipe24.lean) | `KeccakPipe24`, `MerkleNodeHashPipe`, `MerkleTreeReducer`, `FiatShamirSponge` | **24-stage unrolled `1 perm/cycle` Keccak-$f[1600]$**, `1 parent/cycle` EF `merkle::hash_pair`, O(D) streaming leaf→root Merkle reducer, bit-exact EF `transcript::Sponge` duplex challenger |
| [`LeanVMHDL/FoldedStackL0.lean`](LeanVMHDL/FoldedStackL0.lean) | `FoldedStackL0` | M13 Zero-Write PCS L0 Round-1/Round-2 fused fold (`1 quad/cycle`, `0` Round-1 HBM writes) |
| [`LeanVMHDL/BusGkr2Round.lean`](LeanVMHDL/BusGkr2Round.lean) | `BusGridEvalX`, `BusFold4To1` | M12/M13 Two-Rounds-Per-Pass `4→1` Bus GKR (`0` CLMUL grid + 3-mul fold, `-50%` HBM passes) |
| [`LeanVMHDL/AdditiveNTT.lean`](LeanVMHDL/AdditiveNTT.lean) | `AdditiveNTTButterfly` | WHIR L0 Cantor/additive NTT butterfly (`1 butterfly/cycle`) |
| [`LeanVMHDL/ProverTile.lean`](LeanVMHDL/ProverTile.lean) | `LeanVMStreamCtrl`, `LeanVMProverTile`, `LeanVMAxiHbmShell`, `LeanVMHbmProverTop` | Z3-verified streaming FSM + 4-mode prover tile + autonomous planar `syncBRAM` batch accelerator |
| [`LeanVMHDL/ProverArray.lean`](LeanVMHDL/ProverArray.lean) | `SumcheckQuadAcc`, `CantorNTTStageGen`, `WhirQueryGather`, `LeanVMProverCluster4` | **4-lane parallel prover cluster (`4 ops/cycle`)** + `GF(2^128)` XOR sumcheck accumulator + Cantor NTT stage/twiddle generator + EF WHIR `MerklePath` sibling gather |
| [`LeanVMHDL/AxiHbmTop.lean`](LeanVMHDL/AxiHbmTop.lean) | `LeanVMAxiLiteCSR`, `LeanVMHbmBurstDMA`, `LeanVMFpgaTop` | Z3-verified ARM AMBA **AXI4-Lite 32-bit CSR Slave** (+ auto-generated `gen/leanvm_csr_regs.h`) + **4-beat 64B AXI4-Burst HBM2 DMA Master** + complete FPGA SoC top |
| [`LeanVMHDL/UltraScaleVU47P.lean`](LeanVMHDL/UltraScaleVU47P.lean) | `LeanVMUramPlanarBank`, `LeanVMHbmAxi3Channel` + 4 Vivado `.xdc`s | Xilinx UltraScale+ **`2 × URAM288`** (`4096 × 128b` = `64 KiB` planar scratchpad, `0` LUTs) + PG276 **HBM2 IP (`hbm_0`, `AXI_00` 256-bit, 3 clock domains)** + `Backend.XDC.emitXDCTiming` |
| [`fpga/aws-f2/`](fpga/aws-f2/) | `cl_leanvm_top.sv`, `leanvm_vu47p.xdc`, `build_vivado.tcl`, `host_driver.hpp` | AWS F2 Xilinx Virtex UltraScale+ VU47P HBM2 custom logic shell (`4 × LeanVMFpgaTop` + `8 × MerkleNodeHashPipe`), `250 MHz` 3-SLR XDC, Vivado P&R script & zero-drift C++ host driver |

## Quick Verification Commands

```bash
# Zero-toolchain golden check (Python only)
python3 scripts/verify_models.py

# Full formal + EDA + P&R + Xilinx VU47P + Unbounded PDR LEC + SkyWater sky130 ASIC + Live Rust RTL Offload
nix develop ../repos/lambda-hdl --command bash -lc \
  'make all lec_unbounded asic_sky130 live_crosscheck full_soc_crosscheck rtl_offload'
```

## Latest Verified Results

- **Pure Lean 4.32.1 Kernel Axiom Audit (`make audit`):** **`21/21` theorems** depend ONLY on `[propext, Quot.sound]` (`0` `sorryAx`, `0` `bv_decide`, `0` `trustCompiler`), with kernel-checked `submodTyped` (`decide +kernel`) on wide wire-DAG `MulEPipe`/`MulKPipe` children (`FoldedStackL0`, `BusFold4To1`).
- **Z3 5.4.1 Formal Safety & Non-Vacuity (`make z3`):** **`16/16` safety proofs (`unsat`, BMC + Unbounded $k$-Induction)** + **`10/10` reachability covers (`sat`)** proving every FSM state (`STREAM`, `DRAIN`, `done`, `K=3 tap`, `accum`, `NTT/WHIR busy/done`) is reachable!
- **Unbounded Sequential Equivalence (`make lec_unbounded`, ABC `dprove`/PDR, $\forall t \ge 0$):** **`10/10` Unbounded RTL LEC (`Direct ≡ CIRCT firtool`)** + **`10/10` Unbounded ECP5 Gate-Level LEC (`RTL ≡ synth_ecp5`)** + `1/1` mutant rejected!
- **SkyWater `sky130` 130 nm ASIC Synthesis & Gate-Level LEC (`make asic_sky130`):** `11/11` hardware kernels synthesized to `sky130_fd_sc_hd` (`GF2P8Affine` `991 µm²`, `SkipEvalGFNI` `8,572 µm²`, `BusGridEvalX` `12,859 µm²`, `MulKPipe` `32,771 µm²`, `LeanVMHbmBurstDMA` `2,173 µm²`, `SumcheckQuadAcc` `11,545 µm²`, `LeanVMAxiLiteCSR` `24,358 µm²`) with **`10/10` formal `RTL ≡ sky130` gate-level LEC PASS** (`9` unbounded + `1` 8-cycle miter)!
- **End-to-End Live Rust ↔ Verilator RTL Offload (simulation) (`make rtl_offload`):** `prove_with_rtl` proves a live `leanXMSS` leaf (`64` sigs, `243,700 B`, `0` byte diffs vs. EF) while offloading a full `256`-leaf Merkle tree (`255` parent hashes in `463` cycles on `KeccakPipe24`), `512` Mode `0..3` ops via `512 × 64B` AXI4-Burst HBM2 DMA + AXI4-Lite CSR sumcheck (`529` active cycles on `LeanVMFpgaTop`), and EF `FiatShamirSponge` duplex transcripting (`8` cmds in `83` cycles) directly onto our RTL (`0` bit diffs)!
- **Xilinx UltraScale+ VU47P Primitives & XDC (`make xilinx`):**
  - `LeanVMUramPlanarBank` (`2 × URAM288`, `0` LUTs, both Direct & CIRCT `firtool` SV verified via `synth_xilinx -family xcup`), `4,096/4,096` words + UG573 read-first hazard verified against `URAM288_stub.v` in Verilator!
  - `LeanVMHbmAxi3Channel` (`1 × PG276 hbm_0`, 256-bit `AXI_00`, 3 clock domains: `450/100/100 MHz`) elaborated cleanly under `synth_xilinx -family xcup`!
  - All 4 auto-generated Vivado `.xdc` files (`LeanVMFpgaTop`, `MerkleNodeHashPipe`, `LeanVMUramPlanarBank`, `LeanVMHbmAxi3Channel`) passed fail-closed `check_xdc.py`.
- **Lean Cycle-Accurate Simulations (`make gen`):** **`12/12` PASS**, **`31/31` `checkDesign OK`**, **`31/31` CIRCT `firtool 1.163.0` lowerings OK**.
- **Z3 5.4.1 Formal Proofs (`make z3`):** **`16/16` `unsat`** (BMC + Unbounded $k$-Induction across `KeccakK3WitnessCore`, `LeanVMAxiHbmShell`, `LeanVMStreamCtrl`, `SumcheckQuadAcc`, `CantorNTTStageGen`, `WhirQueryGather`, `LeanVMAxiLiteCSR`, `LeanVMHbmBurstDMA`).
- **Yosys Formal LEC (`make lec` & `make pnr`):** **`11/11` RTL LEC PASS** (`Direct SV ≡ CIRCT firtool SV`) + `1/1` mutant rejected + **`10/10` Post-Synthesis Gate-Level SAT LEC PASS** (`RTL SV ≡ Yosys synth_ecp5 Gate Netlist`).
- **Real Lattice ECP5-85F Post-Route P&R (`nextpnr-ecp5`):** `SkipEvalGFNI` **`363.37 MHz`**, `LeanVMHbmBurstDMA` **`266.03 MHz`**, `SumcheckQuadAcc` **`219.88 MHz`**, `LeanVMAxiHbmShell` **`208.94 MHz`** (`4 × DP16KD`), `WhirQueryGather` **`176.06 MHz`**, `CantorNTTStageGen` **`152.46 MHz`**, `LeanVMAxiLiteCSR` **`139.28 MHz`**, `LeanVMStreamCtrl` **`136.00 MHz`**.
- **AWS F2 Shell Lint (`make lint_f2`):** `fpga/aws-f2/cl_leanvm_top.sv` (`4 × LeanVMFpgaTop + 8 × MerkleNodeHashPipe`) passes `verilator --lint-only -Wall` cleanly.
- **Live EF `leanXMSS` Full-SoC Co-Verification (`make live_crosscheck full_soc_crosscheck`):**
  - `LeanVMFpgaTop` driven via `LeanVMHostDriver` (AXI4-Lite CSR + 512 × 64B AXI4-Burst HBM2 reads): **`512/512`** vectors + CSR sumcheck bit-exact (`131–134` cyc/128), `CantorNTTStageGen` **`1,024/1,024`** addresses, `WhirQueryGather` **`96/96`** EF sibling steps.
  - `LeanVMProverCluster4` (`4 ops/cycle`): **`512/512`** vectors in `32` cycles/mode + 4-lane sumcheck bit-exact.
  - `MerkleNodeHashPipe` (`KeccakPipe24`): **`32/32`** live EF parent hashes @ **`1 parent/cycle`**.
  - `MerkleTreeReducer` (64 leaves → root): exact 256-bit EF Merkle root in `1,829` cycles.
  - `FiatShamirSponge`: `INIT + 6×OBSERVE (auto-duplex rollover) + SAMPLE + 2×OBSERVE + SAMPLE` bit-exact vs. EF `FiatShamirState`.
  - `MerkleLeafHashCore`: **`64/64`** live EF leaves (`32` `rw56_pad8` + `32` `rw32_pad0`) bit-exact.
