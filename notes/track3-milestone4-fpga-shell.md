# Track 3 Milestone 4 (Upgrade #4): FPGA-Ready 512-Bit AXI4-Stream + HBM2 Prover Shell & Vivado U280/F2 Build Flow

## 1. Executive Summary

Milestone 4 upgrades `prototypes/leanvm-sparkle/` from standalone verified compute cores into a **drop-in, FPGA-ready 512-bit AXI4-Stream + HBM2 Prover Shell** (`leanvm_u280_shell.sv`) targeting **AMD/Xilinx Alveo U280 (`xcu280-fsvh2892-2L-e`)** and **AWS F2 (`xcvu47p-fsvh2892-2-e`)** at **350 MHz**:

- **Lean 4.32.1 Verified AXI4-Stream Shell ([`LeanVMSparkle/AxiHbmShell.lean`](../prototypes/leanvm-sparkle/LeanVMSparkle/AxiHbmShell.lean))**:
  - `159/159` Lake build jobs GREEN (`0.98s`), **0 errors, 0 warnings, 0 `sorry`**.
  - Proves **ARM AXI4-Stream §2.2.1 protocol stability** (`leanVMAxiShellHW_stall_stable`) AND **universal stall-invariance / zero-drop / zero-duplication** (`SyncPipeModel.stall_invariance_zero_drop`) over **EVERY arbitrary `m_axis_tready : Nat → Bool` backpressure schedule** using **only `[propext]` / `[propext, Quot.sound]`** (pure constructive Lean kernel — not even `Classical.choice`!).
- **Zero-LUT-Overhead Backpressure Verified by Yosys 0.70 (`synth_xilinx -family xcup`)**:
  - `leanvm_u280_shell.sv` (`3,839` lines): **7,341 raw UltraScale+ LUTs (~5,500 packed `LUT6_2`), 1,993 `FDRE` (all clock-enabled!), 0 DSP48E2, 0 CARRY8** (`19,877` ASIC 2-input gates / **50.3 KGE**).
  - Remarkably, the **full backpressured 512-bit AXI4-Stream shell (`7,341` LUTs) uses 109 FEWER LUTs than the sum of its three standalone stall-free compute units (`5,207 + 1,806 + 437 = 7,450` LUTs)** because `Signal.registerWithEnable` maps every one of the 1,993 flip-flops directly onto UltraScale+'s dedicated `FDRE` clock-enable (`CE`) pins (`$_SDFFE_PP0P_` in ASIC)!
- **Verilator 5.052 Randomized Backpressure Stress Test — 100% PASS (12/12 Modules)**:
  - Streamed **300 randomized 512-bit beats across 12 multi-beat `TLAST` packets** through `leanvm_u280_shell.sv` under **286 downstream backpressure stall cycles** (including two 15-cycle continuous burst stalls) + **75 upstream `tvalid` bubble cycles** (`636` total cycles): **0 dropped beats, 0 duplicated beats, 153,600/153,600 output bits + 300/300 `tlast` bits bit-exact, 100% ARM AXI4-Stream §2.2.1 stability on every stalled cycle**!
- **Ready-to-Run Vivado Batch Build Flow**:
  - Added [`scripts/vivado_u280.tcl`](../prototypes/leanvm-sparkle/scripts/vivado_u280.tcl) and [`scripts/u280_350mhz.xdc`](../prototypes/leanvm-sparkle/scripts/u280_350mhz.xdc) for non-project Out-of-Context (OOC) synthesis, physical optimization, placement, routing, and sign-off timing/utilization/power reporting at **350 MHz (`2.857 ns`)** on Alveo U280 and AWS F2.

---

## 2. 512-Bit HBM2 AXI4-Stream Beat Architecture (`AxiHbmShell.lean`)

Matches one native 512-bit Xilinx Alveo U280 / AWS F2 HBM2 AXI pseudo-channel beat (`22.4 GB/s` per channel @ `350 MHz`).

### 2.1 Beat Packing Layout

| Bit Slice | Input Beat (`s_axis_tdata[511:0]`) | Output Beat (`m_axis_tdata[511:0]`, latency = 4 logical steps) |
|---|---|---|
| `[63:0]` | `a0` (`E` operand limb 0 / witness lane 0) | `eProd128[63:0]` (`(a0,a1)*(b0,b1)` limb 0 in `E`) |
| `[127:64]` | `a1` (`E` operand limb 1 / witness lane 1) | `eProd128[127:64]` (`(a0,a1)*(b0,b1)` limb 1 in `E`) |
| `[191:128]` | `b0` (GKR fold weight limb 0) | `gkrAcc128[63:0]` (running `E`-MAC accumulator limb 0) |
| `[255:192]` | `b1` (GKR fold weight limb 1) | `gkrAcc128[127:64]` (running `E`-MAC accumulator limb 1) |
| `[319:256]` | `nttU` (LCH Additive NTT operand `u ∈ K`) | `nttUOut` (`u ⊕ tw·v ∈ K`) |
| `[383:320]` | `nttV` (LCH Additive NTT operand `v ∈ K`) | `nttVOut` (`u ⊕ tw·v ⊕ v ∈ K`) |
| `[447:384]` | `nttTw` (LCH Additive NTT twiddle `tw ∈ K`) | `[431:384]`: `rmfeProd48` (6-pt `GF(2^8)` RMFE product)<br>`[447:432]`: `tag` (16-bit beat metadata passthrough) |
| `[511:448]` | `[448]`: `gkrClr`, `[449]`: `gkrEn`<br>`[479:464]`: `rmfePackA`, `[495:480]`: `rmfePackB`<br>`[511:496]`: `tag` | `[511:448]`: `0#64` (reserved / status padding) |

### 2.2 Backpressure Control Architecture (`pipeAdv = m_axis_tready || !m_axis_tvalid`)
- A 4-bit valid shift register (`validPipe4HW`) tracks stage occupancy `v[0..3]`, where `m_axis_tvalid = v[3]` and `pipeAdv = m_axis_tready || !m_axis_tvalid`.
- `s_axis_tready := pipeAdv` (zero combinational loop: `v[3]` is registered!).
- Every datapath register across Stages 1–4 uses **`Signal.registerWithEnable init pipeAdv next`**, mapping directly to UltraScale+ `FDRE` clock-enable (`CE`) pins.
- The Stage 4 running `E`-MAC accumulator (`acc128BackpressureHW`) updates **strictly when `pipeAdv && v[2]`**, guaranteeing that neither downstream stalls (`pipeAdv = 0`) nor upstream input bubbles (`v[2] = 0`) can ever corrupt the running sumcheck/GKR inner product!

---

## 3. Lean 4.32.1 Formal Verification Status & Axioms

Built via `lake build LeanVMSparkle` (`LEAN_NUM_THREADS=8`, `159/159` jobs, `0.98s` for `AxiHbmShell.lean`, **0 errors, 0 warnings, 0 `sorry`**):

| Theorem | Formal Statement Summary | Exact Lean Axioms (`#print axioms`) |
|---|---|---|
| `registerWithEnable_timewarp` | Any clock-enabled register `Signal.registerWithEnable init en inp` tracks the stall-free reference register at logical time `advanceCount en.val t` | **`[propext]`** |
| `SyncPipeModel.axi_protocol_stable` | Whenever `outValid = true ∧ m_ready = false`, the entire pipeline state is frozen on cycle `t + 1` | **`[propext]`** |
| `SyncPipeModel.stall_invariance_zero_drop` | For **ALL** arbitrary `m_ready : Nat → Bool` schedules and horizons `T`, `acceptedBeats inSeq m_ready T = stallFreeBeats inSeq (runStalled T).2` (**zero drops, zero duplicates, exact `tlast` order**) | **`[propext]`** |
| `leanVMAxiShellHW_stall_stable` | On the actual synthesizable `leanVMAxiShellHW` Signal circuit: `m_axis_tvalid t = true ∧ m_axis_tready t = false → s_axis_tready t = false ∧ m_axis_tvalid (t+1) = true ∧ m_axis_tlast (t+1) = m_axis_tlast t ∧ m_axis_tdata (t+1) = m_axis_tdata t` | **`[propext, Quot.sound]`** |

---

## 4. Yosys 0.70 Synthesis Results (`leanvm_u280_shell.sv` vs. Bare Compute)

Synthesized with `yosys -p "read_verilog -sv build/verilog/leanvm_u280_shell.sv; synth_xilinx -family xcup -nobram -nodsp; stat"` (21.10s) and ASIC `synth` (5.83s):

| Module | Raw `xcup` LUTs (`L2/L3/L4/L5/L6`) | Est. Packed `LUT6_2` | FDRE (FFs) | DSP48 / CARRY8 | ASIC Comb. Gates | Total ASIC GE |
|---|---:|---:|---:|:---:|---:|---:|
| Bare `mac_e_pipe.sv` (full 128b `E × E` MAC) | 5,207 | ~3,905 | 898 | 0 / 0 | 14,141 | 31.3 KGE |
| Bare `ntt_butterfly_pipe.sv` (64b LCH NTT) | 1,806 | ~1,355 | 575 | 0 / 0 | 4,586 | 11.9 KGE |
| Bare `rmfe_pack_product.sv` (6-pt RMFE) | 437 | ~330 | 48 | 0 / 0 | 1,157 | 2.5 KGE |
| **Sum of 3 Bare Stall-Free Units** | **7,450** | **~5,590** | **1,521** | **0 / 0** | **19,884** | **45.7 KGE** |
| Bare `leanvm_prover_tile.sv` *(specialized `E×K`)* | 5,677 | ~4,260 | 1,669 | 0 / 0 | 15,945 | 39.9 KGE |
| **`leanvm_u280_shell.sv` (Full 512b AXI4-Stream Shell)** | **7,341** (`1752/336/2427/1784/1042`) | **~5,500** | **1,993** (`$_SDFFE_PP0P_`) | **0 / 0** | **19,877** | **50.3 KGE** |

**Key Hardware Takeaways:**
1. **Zero LUT overhead for full AXI4-Stream backpressure**: `7,341` raw LUTs is **109 LUTs smaller** than the sum of its three bare stall-free units (`7,450`), because Yosys maps all `1,993` registers onto dedicated `FDRE` clock-enable (`CE`) pins (zero mux LUTs!) while sharing common input fan-in logic!
2. **Tiny Alveo U280 footprint per HBM2 channel**: One complete 512-bit AXI4-Stream channel (`leanvm_u280_shell.sv`) consumes only **0.56% raw LUTs (~0.42% packed LUT6_2)** and **0.08% FFs** of an Alveo U280! Replicating **32× `leanvm_u280_shell`** (1 dedicated shell per Alveo U280 HBM2 pseudo-channel = full 460 GB/s aggregate bandwidth!) uses only **234,912 raw LUTs (18.0% raw / ~13.5% packed)** and **63,776 FFs (2.4%)**, leaving >80% of the FPGA free for the 24-stage Keccak-f[1600] array (`keccak_f1600_pipe.sv`) and `RowMaps` engines!

---

## 5. Verilator 5.052 Randomized Backpressure Stress Test Results

Executed [`scripts/tb_leanvm_sparkle.cpp`](../prototypes/leanvm-sparkle/scripts/tb_leanvm_sparkle.cpp) across **all 12 Sparkle-emitted SystemVerilog modules** (25,923 total lines across 14 emitted `.sv` files):

```text
[PASS] Verilator RTL: mul_k_pipe.sv (2-stage, 1 K-mul/cycle, 5/5 leanVM vectors)
[PASS] Verilator RTL: mul_e_pipe.sv (3-stage Karatsuba, 1 E-mul/cycle, 5/5 leanVM vectors)
[PASS] Verilator RTL: gf2p8_mul.sv (EXHAUSTIVE 65,536/65,536 GF(2^8) pairs)
[PASS] Verilator RTL: gf2p8_affine.sv & gf2p8_affine_eval0.sv (256/256 bytes)
[PASS] Verilator RTL: rmfe_pack_product.sv (1,000 random 16-bit RMFE packs x 6 points)
[PASS] Verilator RTL: keccak_f1600_pipe.sv (24-stage, 1 perm/cycle Ethereum Keccak-256("") & [0x00])
[PASS] Verilator RTL: ntt_butterfly_pipe.sv (3-stage LCH NTT, 1 butterfly/cycle, 6/6 vectors + inverse)
[PASS] Verilator RTL: fma_e_pipe.sv (4-stage E-FMA, 1 FMA/cycle, 4/4 leanVM E_VECTORS)
[PASS] Verilator RTL: mac_e_pipe.sv (4-stage stateful E-MAC, 1 MAC/cycle, 6/6 back-to-back clr/en/hold beats)
[PASS] Verilator RTL: leanvm_prover_tile.sv (END-TO-END Keccak->RMFE->E-MAC + Parallel NTT, 5/5 beats at 1 beat/cycle!)
[PASS] Verilator RTL: leanvm_u280_shell.sv (AXI4-Stream 512b BACKPRESSURE STRESS: 300/300 beats, 12 TLAST packets, 286 stall cyc, 75 bubble cyc, 636 total cyc — 0 drops, 0 dups, 100% ARM AXI §2.2.1 stable!)

=== ALL 12 SPARKLE-EMITTED SYSTEMVERILOG MODULES PASSED VERILATOR CO-SIMULATION ===
```

---

## 6. Running Vivado 350 MHz Synthesis & P&R (Alveo U280 / AWS F2)

On any machine with AMD/Xilinx Vivado (e.g., AWS F2 FPGA Developer AMI or local Alveo U280 host), run directly from `prototypes/leanvm-sparkle/`:

```bash
# 1. Alveo U280 (xcu280-fsvh2892-2L-e) @ 350 MHz OOC Synth + P&R + Timing/Power Sign-off
vivado -mode batch -source scripts/vivado_u280.tcl -tclargs leanvm_u280_shell

# 2. AWS F2 (AMD Virtex UltraScale+ VU47P HBM, xcvu47p-fsvh2892-2-e) @ 350 MHz
vivado -mode batch -source scripts/vivado_u280.tcl -tclargs leanvm_u280_shell xcvu47p-fsvh2892-2-e

# 3. Also supported: full 24-stage Keccak-f[1600] pipeline & standalone units
vivado -mode batch -source scripts/vivado_u280.tcl -tclargs keccak_f1600_pipe
vivado -mode batch -source scripts/vivado_u280.tcl -tclargs leanvm_prover_tile
```

Outputs generated under `build/vivado/<target>_<part>/`:
- `<target>_synth.dcp` & `<target>_routed.dcp` (Vivado OOC checkpoints ready for Vitis `.xo` / AWS F2 CL packaging)
- `<target>_util_synth.rpt` & `<target>_util_routed.rpt` (exact post-LUT-combining LUT6/FF utilization)
- `<target>_timing_routed.rpt` (setup/hold WNS & TNS against 350 MHz / `2.857 ns` with `120 ps` clock uncertainty)
- `<target>_power_routed.rpt` (post-route dynamic + static power estimate)
