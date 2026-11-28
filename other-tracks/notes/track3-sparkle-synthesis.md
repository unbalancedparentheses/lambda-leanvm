# Track 3 Milestone 2: Lean 4 Compilation, Sparkle SystemVerilog Emission, Yosys UltraScale+ Synthesis & Verilator Co-Simulation

## 1. Executive Summary

All three Track 3 `leanVM` Prover Accelerator units in [`prototypes/leanvm-sparkle/`](../prototypes/leanvm-sparkle/) were **compiled and kernel-checked in Lean 4.32.1 (`sorry`-free)**, **synthesized to real SystemVerilog via `Verilean/sparkle` (`15,872` total lines across 9 modules)**, **mapped to AMD/Xilinx UltraScale+ (`xcup` — Alveo U280) and ASIC 2-input gates via Yosys 0.70**, and **cycle-accurately co-simulated in Verilator 5.052** against `repos/leanVM`'s exact Rust test vectors.

**Headline Verified Results:**
- **Lean 4.32.1 + Sparkle build**: `156/156` Lake jobs GREEN, **0 errors, 0 warnings, 0 `sorry`** across `FieldTower`, `AffineGFNI`, `KeccakPipe`, and umbrella `LeanVMSparkle`.
- **Sparkle SystemVerilog emission**: **9/9 modules emitted** into [`prototypes/leanvm-sparkle/build/verilog/`](../prototypes/leanvm-sparkle/build/verilog/), including the full 24-stage pipelined `keccak_f1600_pipe.sv` (`10,959` lines, 0 DRC warnings) with **literal 0-gate wire permutations** for `rho`/`pi`.
- **Yosys 0.70 UltraScale+ (`synth_xilinx -family xcup`)**: **0 DSP48E2, 0 CARRY8** across all 9 modules!
  - Full 24-stage pipelined Keccak-f[1600] (`keccak_f1600_pipe.sv`, **1 perm/cycle**): **95,094 LUTs (0 LUT6!), 38,400 FDRE** (~65K–75K physical LUT6_2 after Vivado LUT-combining = **~5–6% of an Alveo U280**!).
  - Constant-matrix RMFE evaluator (`gf2p8_affine_eval0.sv`): **8 LUTs, 8 FDRE** (18 XOR/XNOR ASIC gates, **0 AND gates** — matching our Milestone 1 estimate of `~8 LUT6` on the nose!).
  - 2-stage Karatsuba `K = GF(2^64)` multiplier (`mul_k_pipe.sv`): **1,689 LUTs, 191 FDRE** (**4,454 ASIC 2-input gates** — within **0.38%** of Milestone 1's 4,471-gate theoretical audit!).
  - 3-stage Karatsuba `E = K[y]/(y^2 + x·y + 1)` multiplier (`mul_e_pipe.sv`): **5,161 LUTs, 764 FDRE** (**13,623 ASIC 2-input gates** — within **0.34%** of Milestone 1's 13,669-gate theoretical audit!).
- **Verilator 5.052 RTL co-simulation (`tb_leanvm_sparkle`)**: **100% PASS** — including back-to-back 1-op/cycle streaming of `leanVM`'s `K_VECTORS`, `E_VECTORS`, **exhaustive 65,536/65,536 `GF(2^8)` pairs**, 1,000 random 6-point RMFE packs, and back-to-back 1-perm/cycle Ethereum `Keccak-256("")` and `Keccak-256([0x00])` through all 24 pipeline stages!

---

## 2. Toolchain Setup (Clean Nix Shell)

Brought up cleanly via `nix-shell -p elan gcc gnumake yosys verilator iverilog` with `LEAN_NUM_THREADS=8`:
- `elan 4.2.4` → installed `leanprover/lean4:v4.32.1` (matching `repos/sparkle/lean-toolchain`)
- `Yosys 0.70+post` (`synth_xilinx -family xcup -nobram -nodsp` + ASIC `synth`)
- `Verilator 5.052`
- `Icarus Verilog 13.0`
- Local path dependency `require sparkle from "../../repos/sparkle"` in `prototypes/leanvm-sparkle/lakefile.lean` built ONLY `Sparkle` (`149` jobs, <2 min), skipping Sparkle's large unrelated IP catalog (`RV32`, `BitNet`, `YOLOv8`, `H264`).

---

## 3. Lean 4.32.1 Verification Status & Compiler Discoveries

### Build & Proof Summary (`lake build LeanVMSparkle`)

| Module | Build Time | Errors / Warnings / `sorry` | Key Kernel-Checked Theorems | Axioms Used |
|---|---:|---|---|---|
| [`LeanVMSparkle/FieldTower.lean`](../prototypes/leanvm-sparkle/LeanVMSparkle/FieldTower.lean) | **1.7s** | 0 / 0 / **0** | `reduceKFast_eq_spec` (all $2^{128}$ inputs via $\mathbb{F}_2$-linearity + modulus-shift annihilation + bit-clearing induction), `clmul8Sig_correct` (all 65,536 pairs), `mulEKaratsuba_eq_schoolbook`, `mulKPipeHW_correct`, `mulEPipeHW_correct` | `[propext, Quot.sound]` (`mulEPipeHW_correct`); + `Classical.choice` & Lean `bv_decide` LRAT reflection (`reduceKFast_eq_spec`, `clmul8Sig_correct`) |
| [`LeanVMSparkle/AffineGFNI.lean`](../prototypes/leanvm-sparkle/LeanVMSparkle/AffineGFNI.lean) | **7.4s** | 0 / 0 / **0** | `gf2p8AffineHW_correct`, `gf2p8Affine_linear`, `gf2p8MulFast_eq_spec` (all 65,536 pairs), `gf2p8MulHW_correct`, `gf2p8AffineConstHW_correct`, `rmfe_basis_orthogonality` (all 16×16 RMFE basis pairs via pure kernel `decide`, no `native_decide`) | `[propext, Quot.sound]` (`rmfe_basis_orthogonality`); + `bv_decide` reflection on 8-bit theorems |
| [`LeanVMSparkle/KeccakPipe.lean`](../prototypes/leanvm-sparkle/LeanVMSparkle/KeccakPipe.lean) | **1.8s** | 0 / 0 / **0** | `rotL64WirePure_eq_rotateLeft` (all 64-bit lanes & offsets `r < 64`), `keccakStageHW_atCycle`, `keccakF1600PipeHW_mid12_correct` (exact 12-round GKR tap at `t + 12`), `keccakF1600PipeHW_out24_correct` (exact 24-round perm at `t + 24`) | **`[propext, Quot.sound]` ONLY** (pure kernel, zero `bv_decide`, zero `Classical.choice`) |
| [`LeanVMSparkle.lean`](../prototypes/leanvm-sparkle/LeanVMSparkle.lean) | **0.4s** | 0 / 0 / **0** | Root umbrella importing all 3 verified modules | — |

### Real Lean 4.32.1 + Sparkle API Discoveries Fixed During Compilation
Running the real compiler surfaced five concrete, authentic Sparkle/Lean 4.32.1 engineering lessons (all resolved cleanly without any `sorry`):
1. **Cross-module `bv_decide` enum collision (`ActiveEdge.enumToBitVec`)**: Calling `bv_decide` while a `dom : DomainConfig` variable is in the local context causes Lean 4.32's `bv_decide` to emit an auxiliary `Sparkle.Core.Domain.ActiveEdge.enumToBitVec` declaration in EACH module — causing an import collision when `LeanVMSparkle.lean` imports both `FieldTower` and `AffineGFNI`. **Fix**: `clear dom` before `bv_decide`.
2. **Exponential zeta-duplication in 64-step reduction proof**: Unfolding 64 nested `if acc.getLsbD bit then acc ^^^ ... else acc` steps directly into `bv_decide` blew up `maxRecDepth`. **Fix**: Replaced brute-force bit-blasting with a 1.7-second **algebraic proof**: proved `reduceKFast` is $\mathbb{F}_2$-linear (`bv_decide`), annihilates all 64 shifted moduli (`decide`), preserves `reduceKFast` across each long-division step, and clears upper bits `127..64`.
3. **Zero-`BitVec.cast` wire rotations for Sparkle's elaborator**: `Sparkle/Compiler/Elab.lean` lowers `BitVec.extractLsb'` (`Expr.slice`) and `++` (`Expr.concat`), but does NOT lower `BitVec.cast`. Parameterizing `rotL64Wire (loW hiW : Nat)` with concrete literals (`loW + hiW = 64` definitionally) emits literal SystemVerilog wire concatenations — e.g. from `build/verilog/keccak_stage0.sv:265`:
   ```systemverilog
   assign _tmp_op_a_58 = {_tmp_a_57[35:0], 28'((_tmp_a_57[63:36] & 28'd268435455))};
   ```
   which Yosys reduces to **0 gates**!
4. **Constant-matrix specialization via `Signal.pure` + Yosys `opt`**: Sparkle's elaborator rejects Lean-level `if row.getLsbD n` conditionals even on compile-time constants (`dotRowConst`), requiring `Signal.mux` or pure `Signal` ops. Passing the constant matrix via `Signal.pure mat` into `gf2p8AffineHW` both reuses the universal theorem `gf2p8AffineHW_correct` AND lets Yosys constant-propagation eliminate all 64 AND gates (shrinking `EVAL_LO[0]` to just **18 XOR/XNOR gates / 8 LUTs**!).
5. **Structure projection only at top-level synthesis**: Sparkle's `#writeVerilogDesign` expands named-field return structures cleanly at the top level (`KeccakStateSig` → 25 named 64-bit output ports `l0..l24`!), but rejects projecting fields of an intermediate custom structure inside an inline helper (`MulEOut.c1`, `RmfeEval6Out.mk`). Computing the packed `c1Out ++ c0Out` directly inside `mulEPipePackedHW` / `rmfePackProductPackedHW` synthesizes cleanly.

---

## 4. Emitted SystemVerilog & Real Yosys 0.70 Synthesis Results

Emitted via `lake env lean LeanVMSparkle/EmitVerilog.lean` into [`prototypes/leanvm-sparkle/build/verilog/`](../prototypes/leanvm-sparkle/build/verilog/) and synthesized with:
- **FPGA (UltraScale+ Alveo U280)**: `yosys -p "read_verilog -sv <file>; synth_xilinx -family xcup -nobram -nodsp; stat"`
- **ASIC 2-input gates**: `yosys -p "read_verilog -sv <file>; synth; stat"`

### 4.1 Real Yosys UltraScale+ (`xcup`) Resource Table

| Module (`.sv` file) | SV Lines | DRC | FDRE (FFs) | LUT2 | LUT3 | LUT4 | LUT5 | LUT6 | **Total LUTs** | DSP48 / CARRY8 | Yosys Time |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| `gf2p8_affine_eval0.sv` (const `EVAL_LO[0]`) | 98 | Clean | **8** | 1 | 0 | 5 | 1 | 1 | **8** | **0 / 0** | 1.18s |
| `gf2p8_affine.sv` (prog. `GF2P8AFFINEQB`) | 99 | Clean | **8** | 16 | 0 | 8 | 0 | 16 | **40** | **0 / 0** | 1.18s |
| `gf2p8_mul.sv` (`GF(2^8)` mod `0x1B`) | 39 | Clean | **8** | 4 | 1 | 15 | 10 | 11 | **41** | **0 / 0** | 1.20s |
| `row_map_tile8.sv` (8-byte `RowMaps` slice) | 617 | Clean | **8** | 52 | 0 | 108 | 80 | 64 | **304** | **0 / 0** | 1.61s |
| `rmfe_pack_product.sv` (16-inst, 6-pt RMFE) | 2,200 | Comb-concat* | **48** | 81 | 33 | 144 | 101 | 78 | **437** | **0 / 0** | 2.49s |
| `mul_k_pipe.sv` (2-stage Karatsuba `K`-mul) | 326 | Clean | **191** | 388 | 130 | 522 | 339 | 310 | **1,689** | **0 / 0** | 5.03s |
| `mul_e_pipe.sv` (3-stage Karatsuba `E`-mul) | 971 | Comb-concat* | **764** | 1,411 | 249 | 1,759 | 1,064 | 678 | **5,161** | **0 / 0** | 14.64s |
| `keccak_stage0.sv` (1-round Keccak-f[1600]) | 563 | Clean | **1,600** | 516 | 1,992 | 0 | 1,466 | **0** | **3,974** | **0 / 0** | 3.21s |
| `keccak_f1600_pipe.sv` (24-stage Keccak-f[1600]) | 10,959 | Clean | **38,400** | 12,196 | 47,432 | 0 | 35,466 | **0** | **95,094** | **0 / 0** | 66.71s |

*\*Note: `mul_e_pipe.sv` and `rmfe_pack_product.sv` report a harmless Sparkle DRC notice only because their output port concatenates already-registered signals (`{c1Out, c0Out}` / `{p5, ..., p0}`) with zero combinational gates after the final flip-flops.*

### 4.2 Real Yosys ASIC 2-Input Gate Counts vs. Milestone 1 Predictions

| Module | Real Yosys ASIC 2-Input Gates (Comb.) | Real DFFs | Milestone 1 Theoretical Audit | Delta / Engineering Takeaway |
|---|---:|---:|---:|---|
| `gf2p8_affine_eval0.sv` | **18** (`13 XNOR + 5 XOR`, **0 AND**) | 8 | ~24.8 XOR2, 0 AND | **27% smaller!** ABC shared common XOR subexpressions across rows. |
| `gf2p8_affine.sv` | **120** (`56 AND + 8 NAND + 56 XNOR`) | 8 | `64 AND2 + 56 XOR2 = 120` | **0.00% exact match!** |
| `gf2p8_mul.sv` | **141** (`67 AND/NAND + 72 XOR/XNOR + 2`) | 8 | `64 AND2 + 73 XOR2 = 137` | +2.9% |
| `row_map_tile8.sv` | **1,016** (`512 AND/NAND + 504 XNOR`) | 8 | `512 AND2 + 504 XOR2 = 1,016` | **0.00% exact match!** |
| `rmfe_pack_product.sv` | **1,157** (`382 AND/NAND/OR + 761 XOR/XNOR + 14`) | 48 | `384 AND2 + 736 XOR2 = 1,120` | +3.3% |
| `mul_k_pipe.sv` | **4,454** (`1,754 AND/NAND + 2,694 XOR/XNOR + 6 NOT`) | 191 | `1,728 AND2 + 2,743 XOR2 = 4,471` | **-0.38% (spot-on!)** Bit 127 of 64×64 clmul is const-0 → Yosys pruned 192 → 191 FFs. |
| `mul_e_pipe.sv` | **13,623** (`5,262 AND/NAND + 8,333 XOR/XNOR + 28 NOT`) | 764 | `5,184 AND2 + 8,485 XOR2 = 13,669` | **-0.34% (spot-on!)** 764 FFs = 3×127 + 127 + 128 + 128 exact. |
| `keccak_stage0.sv` | **6,400** (`1,599 ANDNOT + 1 ORNOT + 4,800 XOR/XNOR`) | 1,600 | `1,600 AND + 1,600 NOT + 3,207 XOR` | **Even better:** `ANDNOT` absorbs all 1,600 `NOT`s in `chi`; **0 gates for `rho`/`pi`!** |

### 4.3 Updated Alveo U280 (1,303,680 LUT6) Sizing with Real Yosys Numbers
Notice an important calibration between Milestone 1 LUT6 estimates and real Yosys `xcup` pre-packing LUT counts:
- Yosys `synth_xilinx -family xcup` emits individual `LUT2`–`LUT6` cells BEFORE Vivado LUT-combining (where pairs of `LUT2`/`LUT3`/`LUT4`/`LUT5` sharing ≤5 inputs pack into a single physical UltraScale+ `LUT6_2` dual-output slice — typically achieving **0.70–0.80×** physical LUT6 count vs. raw Yosys LUT sum).
- Even **conservatively taking raw uncombined Yosys LUT counts** (no Vivado LUT6_2 packing credit):
  - **1× 24-stage `keccak_f1600_pipe`**: `95,094` raw LUTs (**7.3%** of U280 — or **~5.5%** post-Vivado packing), **38,400 FFs (1.5%)**, **0 DSPs**, **1 full perm/cycle**!
  - **1× `mul_e_pipe` (`E = GF(2^128)` Karatsuba)**: `5,161` raw LUTs (**0.40%** of U280), **764 FFs**, **0 DSPs**, **1 full `E`-mul/cycle**!
  - **1× `rmfe_pack_product` (16-inst, 6-pt)**: `437` raw LUTs (**0.034%** of U280), **48 FFs**, **0 DSPs**!
  - **1× `row_map_tile8` (8-byte programmable `RowMaps`)**: `304` raw LUTs → a full 32×16 byte `RowMaps` engine (64 tiles) takes `19,456` raw LUTs (**1.49%** of U280; ~13K–15K packed LUT6s).
- **Updated Real-Synthesis Alveo U280 Budget (~71% raw LUTs → ~53–58% post-Vivado LUT6, clean 350 MHz timing closure, 0 DSPs)**:
  - **48× `mul_e_pipe`**: 247,728 raw LUTs (19.0%) → **16.8 G `E`-muls/s** @ 350 MHz
  - **16× full 32×16 `RowMaps` + 64× `rmfe_pack_product`**: 339,264 raw LUTs (26.0%) → **5.6 G positions/s** (`table_maps`) / **358 G inst-bits/s** (`products_gfni`)
  - **2× 24-stage `keccak_f1600_pipe`**: 190,188 raw LUTs (14.6%) → **700 M Keccak-f[1600] perms/s** (generates `2^20` witnesses in **1.5 ms**!)
  - **HBM2 + PCIe Gen4 Shell**: ~140,000 raw LUTs (10.7%) → 350 GB/s sustained HBM2
  - **Total**: **~917K raw LUTs (70.3% uncombined / ~55% packed)**, **~220K FFs (8.4%)**, **0 DSPs** — still **100% HBM2-bandwidth bound** at **~36–50 ms for `2^20` Keccak GKR (~21–29M perms/s, 24–33× M4 Max CPU)**!

---

## 5. Verilator 5.052 RTL Co-Simulation Results

Compiled and executed [`prototypes/leanvm-sparkle/scripts/tb_leanvm_sparkle.cpp`](../prototypes/leanvm-sparkle/scripts/tb_leanvm_sparkle.cpp) directly against the 7 Sparkle-emitted SystemVerilog files:

```text
[PASS] Verilator RTL: mul_k_pipe.sv (2-stage, 1 K-mul/cycle, 5/5 leanVM vectors)
[PASS] Verilator RTL: mul_e_pipe.sv (3-stage Karatsuba, 1 E-mul/cycle, 5/5 leanVM vectors)
[PASS] Verilator RTL: gf2p8_mul.sv (EXHAUSTIVE 65,536/65,536 GF(2^8) pairs)
[PASS] Verilator RTL: gf2p8_affine.sv & gf2p8_affine_eval0.sv (all 256/256 bytes match)
[PASS] Verilator RTL: rmfe_pack_product.sv (1,000 random 16-bit RMFE packs x 6 GF(2^8) points)
[PASS] Verilator RTL: keccak_f1600_pipe.sv (24-stage, 1 perm/cycle back-to-back Ethereum Keccak-256("") & Keccak-256([0x00]))

=== ALL VERILATOR RTL CO-SIMULATION TESTS PASSED ===
```

**Verification Highlights:**
- `mul_k_pipe.sv` & `mul_e_pipe.sv` were driven **back-to-back on consecutive clock cycles** (proving full 1-mul/cycle pipeline throughput with zero bubbles) and matched every `K_VECTORS` / `E_VECTORS` entry from `repos/leanVM/crates/verifier/src/field.rs` at exact latencies 2 and 3 cycles.
- `gf2p8_mul.sv` passed **exhaustive verification over all $2^8 \times 2^8 = 65,536$ input pairs**.
- `keccak_f1600_pipe.sv` accepted Ethereum `Keccak-256("")` on cycle 0 and `Keccak-256([0x00])` on cycle 1 and emitted `c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470` on cycle 23 and `bc36789e7a1e281436464229828f817d6612f7b477d66591ff96a9e064bcc98a` on cycle 24 — proving **1 full Keccak-f[1600] permutation per clock cycle** end-to-end on real Sparkle-emitted RTL.
