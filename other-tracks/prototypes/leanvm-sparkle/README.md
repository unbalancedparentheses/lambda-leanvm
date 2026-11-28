# `leanvm-sparkle` — Lean 4–Verified FPGA/ASIC Prover Core for `leanVM`

Built against **`Verilean/sparkle`** (`leanprover/lean4:v4.32.1`) and targeting **`leanEthereum/leanVM`**'s exact algebraic fields and Keccak GKR + WHIR prover bottlenecks.

## Modules

| Unit | File | Target `leanVM` Bottleneck | Throughput / Latency | Key Theorems |
|---|---|---|---|---|
| **Unit 1** | [`LeanVMSparkle/FieldTower.lean`](LeanVMSparkle/FieldTower.lean) | `K = GF(2)[x]/(x^64 + x^4 + x^3 + x + 1)` & `E = K[y]/(y^2 + x·y + 1)` (NTT, sumcheck, WHIR fold) | 1 `K`-mul/cycle (2-stage), 1 `E`-mul/cycle (3-stage) | `reduceKFast_eq_spec`, `mulEKaratsuba_eq_schoolbook`, `mulKPipeHW_correct`, `mulEPipeHW_correct` |
| **Unit 2** | [`LeanVMSparkle/AffineGFNI.lean`](LeanVMSparkle/AffineGFNI.lean) | Keccak GKR `table_maps.rs` & `products_gfni.rs` (55%+ of Keccak GKR CPU time) | 1 8×8 affine byte-map/cycle; 1 full 6-pt RMFE pack product/cycle | `gf2p8AffineHW_correct`, `gf2p8Affine_linear`, `gf2p8MulFast_eq_spec`, `rmfe_basis_orthogonality` |
| **Unit 3** | [`LeanVMSparkle/KeccakPipe.lean`](LeanVMSparkle/KeccakPipe.lean) | Keccak-f[1600] witness gen (`depth=12` tap) + WHIR Merkle tree hashing | 1 full Keccak-f[1600]/cycle (24-stage, 0-gate `rho`/`pi`) | `rotL64WirePure_eq_rotateLeft`, `keccakF1600PipeHW_mid12_correct`, `keccakF1600PipeHW_out24_correct` |

## Golden Model Verification (Zero-Toolchain, Runs Immediately)

Run the standalone Python bit-exact verifier against `repos/leanVM`'s exact Rust test vectors (`K_VECTORS`, `E_VECTORS`, exhaustive 65,536 `GF(2^8)` pairs, 16×16 RMFE basis + 6-point `EVAL`, and all 11 Ethereum Keccak-256 vectors):

```bash
python3 scripts/verify_models.py
```

## Building & Synthesizing with Sparkle (`Lean 4.32.1`)

Once `elan` + `leanprover/lean4:v4.32.1` is available (e.g., via `nix-shell ../../repos/sparkle/shell.nix`):

```bash
# 1. Build Sparkle first (one-time, ~5 min)
(cd ../../repos/sparkle && lake build && lake build Tools.VedU1Entry)

# 2. Typecheck proofs and build leanvm-sparkle
lake build

# 3. Emit SystemVerilog or run kernel-checked VED synthesis
lake env lean LeanVMSparkle/FieldTower.lean
```

See [`../../design/track3-sparkle-fpga-asic.md`](../../design/track3-sparkle-fpga-asic.md) for the full architecture, comparison vs. `lfglabs-dev/lean-silicon`, honest assessment of Sparkle maturity, and FPGA (Alveo U280 / VU9P / Agilex) & ASIC PPA estimates.
