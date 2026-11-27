/-
  EmitVerilog — Synthesize all Track 3 leanVM Accelerator Units (Units 1–4 +
  ProverTile + 512-bit AXI4-Stream HBM2 U280 Shell) to SystemVerilog under `build/verilog/`.

  Run with:
    lake env lean LeanVMSparkle/EmitVerilog.lean
-/

import LeanVMSparkle

open LeanVMSparkle.FieldTower
open LeanVMSparkle.AffineGFNI
open LeanVMSparkle.KeccakPipe
open LeanVMSparkle.AdditiveNTT
open LeanVMSparkle.ProverTile
open LeanVMSparkle.AxiHbmShell

set_option maxHeartbeats 8000000
set_option maxRecDepth 100000

-- Unit 1: K = GF(2^64) (2-stage) and E = K[y]/(y^2 + x*y + 1) (3-stage Karatsuba)
#writeVerilogDesign synth_mulKPipe "build/verilog/mul_k_pipe.sv"
#writeVerilogDesign synth_mulEPipe "build/verilog/mul_e_pipe.sv"

-- Unit 2: 8x8 F2 Affine Byte-Map (programmable & constant EVAL), GF(2^8) mul,
--         8-byte RowMaps accumulator tile, and 1-cycle 6-point RMFE product tile
#writeVerilogDesign synth_gf2p8Affine "build/verilog/gf2p8_affine.sv"
#writeVerilogDesign synth_gf2p8AffineConstEval0 "build/verilog/gf2p8_affine_eval0.sv"
#writeVerilogDesign synth_gf2p8Mul "build/verilog/gf2p8_mul.sv"
#writeVerilogDesign synth_rowMapTile8 "build/verilog/row_map_tile8.sv"
#writeVerilogDesign synth_rmfePackProduct "build/verilog/rmfe_pack_product.sv"

-- Unit 3: Keccak-f[1600] 1-round registered stage AND full 24-stage pipeline (0-gate wire rho/pi)
#writeVerilogDesign synth_keccakStage0 "build/verilog/keccak_stage0.sv"
#writeVerilogDesign synth_keccakF1600Pipe "build/verilog/keccak_f1600_pipe.sv"

-- Unit 4: LCH Binary Additive NTT Butterfly over K & E-FMA / E-MAC Accumulator
#writeVerilogDesign synth_nttButterflyPipe "build/verilog/ntt_butterfly_pipe.sv"
#writeVerilogDesign synth_fmaEPipe "build/verilog/fma_e_pipe.sv"
#writeVerilogDesign synth_macEPipe "build/verilog/mac_e_pipe.sv"

-- Top-Level Streaming leanVM Keccak GKR + PCS Prover Tile (Units 1 + 2 + 3 + 4)
#writeVerilogDesign synth_leanVMProverTile "build/verilog/leanvm_prover_tile.sv"

-- FPGA-Ready 512-Bit AXI4-Stream + HBM2 Alveo U280 / AWS F2 Shell
#writeVerilogDesign synth_leanVMAxiShell "build/verilog/leanvm_u280_shell.sv"
