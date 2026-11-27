/-
  LeanVMSparkle — Lean 4–Verified FPGA/ASIC Prover Accelerator Core for leanVM
  built on Verilean/sparkle (Lean 4.32.1).

  Four hardware accelerator units + unified streaming tile + Alveo U280 / AWS F2 AXI4-Stream Shell:

    1. LeanVMSparkle.FieldTower   — Carry-free pipelined K = GF(2^64) and E = GF(2^128) multipliers
    2. LeanVMSparkle.AffineGFNI   — 8x8 F2 affine byte-map (GFNI), GF(2^8) mul, & 6-pt RMFE tile
    3. LeanVMSparkle.KeccakPipe   — 24-stage pipelined Keccak-f[1600] with 0-gate wire rho/pi
    4. LeanVMSparkle.AdditiveNTT  — LCH Binary Additive NTT butterfly over K & running E-MAC
    5. LeanVMSparkle.ProverTile   — Top-level streaming Keccak GKR + PCS Prover Tile
    6. LeanVMSparkle.AxiHbmShell  — 512-bit AXI4-Stream + HBM2 Backpressure-Safe Shell
-/

import LeanVMSparkle.FieldTower
import LeanVMSparkle.AffineGFNI
import LeanVMSparkle.KeccakPipe
import LeanVMSparkle.AdditiveNTT
import LeanVMSparkle.ProverTile
import LeanVMSparkle.AxiHbmShell
