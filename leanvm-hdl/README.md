# `leanvm-hdl` — Formally Verified `lambda-hdl` FPGA/ASIC Prover RTL for `leanVM`

Clean-sheet, deeply-embedded Lean 4 hardware RTL built on **[`lambda-hdl`](https://github.com/unbalancedparentheses/lambda-hdl)** (**zero Sparkle dependency**, zero `MetaM` scraping, zero `sorry`) and **synced directly to our M16 `leanvm-cpu-turbo` architecture** for Ethereum Foundation's `leanVM` (strictly standard 24-round Ethereum Keccak-$f[1600]$).

---

## Hardware Modules (M16-Synced)

| Unit | File | Synced `leanvm-cpu-turbo` Stage | Architecture & Verification |
| :--- | :--- | :--- | :--- |
| **Unit 1** | [`LeanVMHDL/FieldTower.lean`](LeanVMHDL/FieldTower.lean) | `experimental_primitives` / M13 `gkr.rs` | `MulKPipe` (`GF(2^64)`, 2-stage Karatsuba), `MulEPipe` (`GF(2^128)`, 3-stage), **`UnreducedEAccPipe`** (M13 unreduced bilinear MAC, `-67%` reductions) — kernel-proved against all EF `K_VECTORS` & `E_VECTORS` |
| **Unit 2** | [`LeanVMHDL/AffineGFNI.lean`](LeanVMHDL/AffineGFNI.lean) | `gkr_tables.rs` / `gkr_products.rs` | `GF2P8Affine`, `GF2P8Mul`, 6-pt `RMFEPackProduct`, and **`Cyclic5Quad3`** (M5–M13 exact char-2 3-product Cyclic-5 cutting `E`-muls `-20%`) |
| **Unit 3** | [`LeanVMHDL/KeccakPipe.lean`](LeanVMHDL/KeccakPipe.lean) | `witness_turbo.rs` / M16 `ntt_turbo.rs` | `KeccakRoundStage` (0-gate `rho`/`pi`), **`KeccakK3WitnessCore`** (M5–M16 `K=3` sparse witness taps at `r ∈ {0,3,6,9,12,15,18,21}`), **`MerkleLeafAbsorber`** (M16 branchless `rw56_pad8` L0 & `rw32_pad0` WHIR `L1..L4`) — kernel-proved Ethereum Keccak-256 |
| **Unit 4** | [`LeanVMHDL/FoldedStackL0.lean`](LeanVMHDL/FoldedStackL0.lean) | M13 `pcs_turbo.rs` (`Pairs::FoldedStack`) | **Zero-Write PCS L0 Round-1/Round-2 Fused Fold (`FoldedStackL0`)**: streams `F64` stack -> planar `(lo, hi)` `F128` in 1 HBM pass (`1 quad/cycle`, eliminates Round-1 HBM write+read!) |
| **Unit 5** | [`LeanVMHDL/BusGkr2Round.lean`](LeanVMHDL/BusGkr2Round.lean) | M12/M13 `crates/lean_vm_turbo/src/gkr.rs` | **Two-Rounds-Per-Pass `4→1` Bus GKR (`BusFold4To1` + `BusGridEvalX`)**: zero-CLMUL `times_x` (`t = F64(2)`) grid eval + 3-mul `4→1` fold (`-50%` Bus HBM passes) |
| **Unit 6** | [`LeanVMHDL/AdditiveNTT.lean`](LeanVMHDL/AdditiveNTT.lean) | `ntt_turbo.rs` | `AdditiveNTTButterfly` (`1 butterfly/cycle` over `GF(2^64)`) |
| **Unit 7** | [`LeanVMHDL/ProverTile.lean`](LeanVMHDL/ProverTile.lean) | Full FPGA/ASIC Prover Tile + HBM Shell | Hierarchical `LeanVMProverTile` + `LeanVMAxiHbmShell` (`2 × RAMB18E1` planar `syncBRAM` scratchpad + guarded FSM + Z3 BMC & Unbounded $k$-Induction `unsat` safety proofs) |

---

## Quick Verification

```bash
# 1. Zero-toolchain bit-exact Python golden verification (runs in <1s, also in CI)
python3 scripts/verify_models.py

# 2. Full Lean 4 proofs + RTL emission + Z3 BMC/k-induction + CIRCT firtool + Verilator + Yosys
# (Bootstrap ../repos/lambda-hdl first via `../scripts/setup.sh --hdl`)
nix develop ../repos/lambda-hdl --command make all
```

See [`../notes/fpga/`](../notes/fpga/) for FPGA/ASIC architecture notes and area/bandwidth analysis.
