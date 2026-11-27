/-
  LeanVMSparkle — Lean 4–Verified FPGA/ASIC Prover Accelerator Core for leanVM
  built on Verilean/sparkle (Lean 4.32.1).

  Three hardware accelerator units targeting the real bottlenecks of leanEthereum/leanVM
  (Keccak GKR + RMFE + WHIR over K = GF(2^64) and E = K[y]/(y^2 + x·y + 1)):

    1. LeanVMSparkle.FieldTower  — Carry-free single-cycle / pipelined K and E multipliers
    2. LeanVMSparkle.AffineGFNI  — 8x8 F2 affine byte-map (GFNI), GF(2^8) mul, & RMFE tile
    3. LeanVMSparkle.KeccakPipe  — 24-stage pipelined Keccak-f[1600] with 0-gate wire rho/pi
-/

import LeanVMSparkle.FieldTower
import LeanVMSparkle.AffineGFNI
import LeanVMSparkle.KeccakPipe
