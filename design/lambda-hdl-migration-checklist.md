# `lambda-hdl` Migration Readiness Checklist (Track 3: `leanvm-sparkle` $\to$ `unbalancedparentheses/lambda-hdl`)

- **Date:** 2026-11-27
- **Source Codebase:** [`prototypes/leanvm-sparkle/`](../prototypes/leanvm-sparkle/) (`2,360` LoC across 8 Lean 4.32.1 files, 14 emitted `.sv` modules = `25,923` lines, `159/159` Lake jobs GREEN, `0 sorry`)
- **Current Backend:** `Verilean/sparkle` (`Signal` DSL + `#writeVerilogDesign`, pinned to `leanprover/lean4:v4.32.1`)
- **Target Framework:** `unbalancedparentheses/lambda-hdl` (Guarded Atomic Rules, first-class `Vec` / `BRAM` / `Hierarchy`, CIRCT / FIRRTL backend)

---

## 1. Executive Summary: Clean Separation of Algebraic Spec vs. Hardware Wrapper

An audit of all 8 `.lean` files in `prototypes/leanvm-sparkle/` reveals an exceptionally clean migration boundary:

- **~52% of the codebase (`~1,220` LoC) is 100% Sparkle-independent pure-`BitVec` algebraic specification, constants, and kernel-checked proofs** — these port into `lambda-hdl` with **ZERO rewrite** (literally drop `import Sparkle` / `open Sparkle.Core.*` and keep every definition and theorem verbatim).
- **~48% (`~1,140` LoC) is a thin hardware-wrapper & cycle-equivalence layer** that uses only **12 Sparkle primitives** (`DomainConfig`, `defaultDomain`, `HasDomain`, `Signal`, `Signal.pure`, `<$>`/`<*>`, `===`, bitvector operators, `Signal.mux`, `Signal.register`, `Signal.registerWithEnable`, `Signal.loop` + `Signal.loopGo_eq`, `#writeVerilogDesign`).
- Migrating to `lambda-hdl` directly resolves **six concrete Sparkle friction points** observed during Milestones 1–4:
  1. **25-field port boilerplate (`KeccakStateSig`):** Sparkle cannot synthesize runtime/indexed `Vector` module ports, forcing manual `l0..l24` fields and `mkState` wrappers in `KeccakPipe.lean` and `ProverTile.lean`.
  2. **Opaque submodule projection (`ProverTile.lean:112`, `AxiHbmShell.lean:362–416`):** Sparkle cannot project fields from an instantiated sub-module record during SV synthesis, forcing manual inlining of `nttButterflyPipeHW`, `mulEPipeHW`, and `rmfePackProductPackedHW` inside parent modules.
  3. **Manual backpressure plumbing (`AxiHbmShell.lean:283–377`):** `validPipe4HW`, `pipeAdv`, `acc128BackpressureHW`, and 20+ explicit `Signal.registerWithEnable` calls are hand-wired; `lambda-hdl`'s **Guarded Atomic Rules** generate conflict-free `RDY`/`EN` backpressure automatically.
  4. **No first-class `BRAM`/`URAM` primitives:** Witness ping-pong buffers, NTT twiddle ROMs, and WHIR folding SRAMs currently require external vendor wrappers.
  5. **Toolchain skew (`v4.32.1` vs. `leanVM/formal/` `v4.36.0`):** `lambda-hdl` can track current Lean 4 directly so `LeanVMSparkle` specs can import or bridge cleanly with `leanVM/formal/Statement/{Field,Keccak}.lean`.
  6. **Rung-2 VED ceiling:** Sparkle's `#ved_u1` stops at unoptimized internal IR; emitting FIRRTL into **CIRCT (`firtool`)** unlocks industry-standard hierarchy preservation, `FDRE` clock-enable inference, and FIRRTL-to-SV formal equivalence.

---

## 2. Exact File-by-File Inventory: Zero-Rewrite Pure Layer vs. Hardware Wrapper Layer

| File | Total LoC | Layer A: 0-Rewrite Pure `BitVec` Spec & Proofs | Layer B: Sparkle `Signal` Wrapper & Cycle Proofs | Sparkle Primitives Used |
| :--- | ---: | :--- | :--- | :--- |
| [`FieldTower.lean`](../prototypes/leanvm-sparkle/LeanVMSparkle/FieldTower.lean) | 432 | **Lines 20–95, 240–355, 382–395** (`~205` LoC): `clmulLoop`, `clmulSpec`, `clmul8Spec`, `reduceKStep`, `reduceK8`, `reduceKSpec`, `reduceKFast`, `mulKSpec`, `mulESchoolbookSpec`, `mulEKaratsuba`; theorems `reduceKFast_xor`, `reduceKFast_mod_shift`, `reduceKFast_step`, `mod128_hi_zero`, `reduceKStep_hi_clear`, `reduceKFast_of_hi_zero`, `reduceKFast_reduceK8`, `reduceK8_hi_clear`, **`reduceKFast_eq_spec`**, `xor_cancel_karatsuba`, **`mulEKaratsuba_eq_schoolbook`** | **Lines 96–239, 356–381, 396–431** (`~205` LoC): `partialProd8Sig`, `clmul8Sig`, `clmul{16,32,64}KaratsubaSig`, `reduceKSig`, `mulKPipeHW`, `MulEOut`, `mulEPipeHW`, `mulEPipePackedHW`, `synth_mul{K,E}Pipe`; theorems `clmul8Sig_correct`, `reduceKSig_atTime`, `mulKPipeHW_correct`, `mulEPipeHW_correct` | `Signal`, `pure`, `<$>`, `===`, `mux`, `register`, `HasDomain`, `^^^`, `<<<`, `>>>`, `++` |
| [`AffineGFNI.lean`](../prototypes/leanvm-sparkle/LeanVMSparkle/AffineGFNI.lean) | 366 | **Lines 18–135, 286–299, 332–340** (`~140` LoC): `RMFE_EMBED`, `RMFE_PROJECT`, `EVAL_LO`, `EVAL_HI`, `parity8`, `parity47`, `gf2p8AffineSpec`, `gf2p8MulGo`, `gf2p8MulSpec`, `gf2p8MulFast`, `clmul24Go`, `clmul24Spec`, `rmfeProjectGo`, `rmfeProjectSpec`; theorems **`gf2p8Affine_linear`**, **`gf2p8MulFast_eq_spec`**, **`rmfe_basis_orthogonality`** | **Lines 136–285, 300–331, 341–365** (`~205` LoC): `parity8Sig`, `gf2p8AffineHW`, `gf2p8AffineConstHW`, `gf2p8MulHW`, `rowMapTile8HW`, `RmfeEval6Out`, `rmfePackProductTileHW`, `rmfePackProductPackedHW`, 5 `synth_*` wrappers; theorems `gf2p8AffineHW_correct`, `gf2p8MulHW_correct`, `gf2p8AffineConstHW_correct` | `Signal`, `pure`, `<$>`, `===`, `mux`, `register`, `HasDomain`, `&&&`, `^^^`, `<<<`, `>>>`, `++` |
| [`KeccakPipe.lean`](../prototypes/leanvm-sparkle/LeanVMSparkle/KeccakPipe.lean) | 434 | **Lines 17–145, 327–339** (`~142` LoC): `KECCAK_RC`, `KeccakStatePure`, `rotL64WirePure`, `keccakRoundPure`, `keccakRoundsPure`, `keccakHalf12Pure`, `keccakF1600Pure`; theorem **`rotL64WirePure_eq_rotateLeft`** | **Lines 146–324, 340–433** (`~272` LoC): `KeccakStateSig`, `atCycle`, `rotL64Wire`, `registerState`, `keccakRoundComb`, `keccakStageHW`, `KeccakGkrPipeOut`, `keccakF1600PipeHW`, `mkState`, `synth_keccakStage0`, `synth_keccakF1600Pipe`; theorems `keccakStageHW_atCycle`, `keccakF1600PipeHW_mid12_correct`, `keccakF1600PipeHW_out24_correct` | `Signal`, `pure`, `<$>`, `register`, `HasDomain`, `^^^`, `&&&`, `~~~`, `++` |
| [`AdditiveNTT.lean`](../prototypes/leanvm-sparkle/LeanVMSparkle/AdditiveNTT.lean) | 272 | **Lines 27–60, 138–151** (`~48` LoC): `nttButterflySpec`, `nttButterflyInvSpec`, `fmaESpec`, `macEAccStep`, `mulEKaratsubaPacked`; theorem **`nttButterfly_inv_left`** | **Lines 61–135, 152–271** (`~195` LoC): `NttButterflyOut`, `nttButterflyPipeHW`, `nttButterflyPackedHW`, `fmaEPipeHW`, `acc128LoopHW`, `macEPipeHW`, 3 `synth_*` wrappers; theorems `nttButterflyPipeHW_correct`, `mulEPipePackedHW_correct`, `fmaEPipeHW_correct`, `acc128LoopHW_{zero,succ}`, `macEPipeHW_correct` | `Signal`, `pure`, `mux`, `register`, **`Signal.loop` + `Signal.loopGo_eq`**, `HasDomain`, `^^^`, `++` |
| [`ProverTile.lean`](../prototypes/leanvm-sparkle/LeanVMSparkle/ProverTile.lean) | 249 | **Lines 44–68** (`~25` LoC): `rmfePackProductPure`, `keccakToRmfePure` | **Lines 69–248** (`~180` LoC): `ProverTileOut`, `leanVMProverTileHW`, `synth_leanVMProverTile`; theorems `rmfePtHW_correct`, `rmfePackProductPackedHW_correct`, `proverTile_{rmfe,gkrAcc,ntt}_correct` | `Signal`, `pure`, `<$>`, `register`, `HasDomain`, `^^^`, `++` |
| [`AxiHbmShell.lean`](../prototypes/leanvm-sparkle/LeanVMSparkle/AxiHbmShell.lean) | 541 | **Lines 64–70, 110–269** (`~167` LoC): `advanceCount`, **`SyncPipeModel`** (`runStallFree`, `stallFreeBeats`, `runStalled`, `acceptedBeats`), `axi_fireOut_iff_valid_and_adv`, **`SyncPipeModel.axi_protocol_stable`**, `stalled_state_eq_stallFree`, **`SyncPipeModel.stall_invariance_zero_drop`**, `HbmBeatIn`, `decodeHbmBeat`, `encodeHbmBeatOut`, `shellBeatComputePure` | **Lines 71–109, 270–540** (`~310` LoC): `registerWithEnable_{zero,succ,timewarp}`, `AxiHbmShellOut`, `validPipe4HW`, `acc128BackpressureHW`, `leanVMAxiShellHW`, `validPipe4HW_succ`, `acc128BackpressureHW_succ`, **`leanVMAxiShellHW_stall_stable`**, `synth_leanVMAxiShell` | `Signal`, `pure`, `<$>`, `<*>`, `===`, `mux`, `register`, **`Signal.registerWithEnable`**, **`Signal.loop` + `Signal.loopGo_eq`**, `HasDomain` |
| [`EmitVerilog.lean`](../prototypes/leanvm-sparkle/LeanVMSparkle/EmitVerilog.lean) | 46 | None (pure driver) | **Lines 1–46**: 14 `#writeVerilogDesign` commands | `#writeVerilogDesign` |
| [`LeanVMSparkle.lean`](../prototypes/leanvm-sparkle/LeanVMSparkle.lean) | 20 | Umbrella imports only | Umbrella imports only | — |

### Immediate Pre-Migration Refactor (Can Be Done Inside `lambda-hdl` on Day 0)
- [ ] Split every module's Layer A into a pure library namespace `LeanVMCore.Spec.{FieldTower,AffineGFNI,Keccak,AdditiveNTT,AxiPipeModel}` with **zero HDL imports** (`import Std.Tactic.BVDecide` only).
- [ ] Discharge the remaining `h_clmul` hypothesis in `FieldTower.lean` (`mulKPipeHW_correct`, `mulEPipeHW_correct`) once and for all inside pure `LeanVMCore.Spec.FieldTower` by proving algebraic Karatsuba-64 equivalence (`clmul64KaratsubaPure = clmulSpec`) via XOR-polynomial bilinearity + `clmul8` `bv_decide`.

---

## 3. Mapping Sparkle Patterns $\to$ `lambda-hdl` Core Abstractions

| Sparkle Pattern (Current) | `lambda-hdl` Target Abstraction | Engineering & Verification Payoff |
| :--- | :--- | :--- |
| Pure combinational `Signal` (`reduceKSig`, `clmul64KaratsubaSig`, `gf2p8AffineHW`, `gf2p8MulHW`, `keccakRoundComb`) | `lambda-hdl` combinational IR expressions lowered to FIRRTL `xor`/`and`/`cat`/`bits` | Identical 0-DSP / 0-CARRY8 netlist; preserves 0-gate wire `rotL64Wire` (`bits` + `cat`) and constant-matrix `EVAL` pruning in `firtool`. |
| Named 25-lane `KeccakStateSig` (`l0..l24`) & hardcoded 6-point `rmfePackProductPackedHW` | **First-class `Vec n (BitVec w)`** (e.g., `Vec 25 (BitVec 64)`, `Vec 6 (BitVec 8)`) | Eliminates ~250 LoC of manual lane unrolling and `mkState` glue; enables parametric `keccakF1600Pipe : Vec 25 (BitVec 64) → ...`. |
| Manual inlining of `nttButterflyPipeHW` / `mulEPipeHW` inside `ProverTile` & `AxiHbmShell` | **First-class `Hierarchy`** (named submodule instantiation with structured record/bundle ports) | Eliminates code duplication, speeds up FIRRTL elaboration & Yosys/Vivado incremental synthesis, enables modular assume-guarantee proofs. |
| External/unmodeled witness & twiddle memories | **First-class `BRAM` / `URAM`** (1R1W synchronous read-first/write-first memory primitive) | Enables verified on-chip ping-pong witness buffers, `RowMaps` 32×16 matrix tables, and LCH NTT twiddle ROMs directly in Lean. |
| `validPipe4HW` + `pipeAdv` + `acc128BackpressureHW` + `Signal.registerWithEnable` | **Guarded Atomic Rules** (`rule step when (outFifo.notFull)` / conflict-free pipeline stages with automatic `RDY`/`EN` synthesis) | Replaces hand-wired stall logic with Bluespec/Kami-style atomic transition semantics; lowers stage enables directly to UltraScale+ `FDRE` `CE` pins; connects directly to `SyncPipeModel.stall_invariance_zero_drop`! |
| `#writeVerilogDesign` (Sparkle internal emitter) | **CIRCT / FIRRTL backend (`firtool --verilog`)** | Standards-compliant SystemVerilog, clean `FDRE` clock-enable inference, source-loc preservation, and compatibility with CIRCT formal LEC / `sby`. |

---

## 4. Phased Migration Plan & Minimum `lambda-hdl` MVP Feature Gates

Do **not** attempt a big-bang port. Migrate in three strictly gated phases matching `lambda-hdl`'s IR bring-up:

### Phase 1: Combinational & Feed-Forward Leaf Kernels (`FieldTower`, `AffineGFNI`, `KeccakPipe`, `AdditiveNTT` leaf)

**Minimum `lambda-hdl` MVP Feature Gates Required:**
- [ ] **Bitvector combinational IR:** width-indexed `BitVec w` literals, `^^^`, `&&&`, `~~~`, `<<<`, `>>>`, `extractLsb'` (`bits`), `++` (`cat`), `zeroExtend`, `==`, `mux`.
- [ ] **Constant propagation / zero-cost static constants:** `EVAL_LO`/`EVAL_HI` compile-time 64-bit masks must lower to constant FIRRTL masks so `firtool`/Yosys prunes all 64 AND2 gates (`gf2p8_affine_eval0.sv` $\le 8$ raw LUTs, `0` AND gates).
- [ ] **Zero-gate wire slice/concat:** `rotL64Wire` must emit pure FIRRTL `cat(bits(x, loW-1, 0), bits(x, 63, loW))` with `0` dynamic shifters.
- [ ] **Basic synchronous register primitive (`Reg (BitVec w) init`)** for feed-forward pipeline stages (2-stage `mul_k`, 3-stage `mul_e`, 3-stage `ntt_butterfly`, 4-stage `fma_e`, 24-stage `keccak_f1600` with 12-round tap).
- [ ] **FIRRTL emission + `firtool` SV generation** (`--disable-all-randomization --strip-debug-info` or deterministic reset matching Verilator TB).
- [ ] **Denotational cycle semantics compatible with `bv_decide`:** each combinational expression evaluates identically to pure Lean `BitVec` ops so `clmul8Sig_correct`, `gf2p8AffineHW_correct`, `gf2p8MulHW_correct`, and `keccakF1600PipeHW_{mid12,out24}_correct` re-prove directly.

**Phase 1 Port Checklist (9 Modules):**
- [ ] `mul_k_pipe.sv` (`FieldTower.mulKPipeHW`) + theorem `mulKPipeHW_correct` (with algebraic `h_clmul` discharged!)
- [ ] `mul_e_pipe.sv` (`FieldTower.mulEPipePackedHW`) + theorem `mulEPipeHW_correct`
- [ ] `gf2p8_affine.sv` & `gf2p8_affine_eval0.sv` (`AffineGFNI`) + theorems `gf2p8AffineHW_correct`, `gf2p8AffineConstHW_correct`
- [ ] `gf2p8_mul.sv` (`AffineGFNI.gf2p8MulHW`) + theorem `gf2p8MulHW_correct`
- [ ] `row_map_tile8.sv` & `rmfe_pack_product.sv` (`AffineGFNI`) + theorem `rmfePackProductPackedHW_correct`
- [ ] `keccak_stage0.sv` & `keccak_f1600_pipe.sv` (`KeccakPipe`) + theorems `keccakF1600PipeHW_mid12_correct`, `keccakF1600PipeHW_out24_correct`
- [ ] `ntt_butterfly_pipe.sv` & `fma_e_pipe.sv` (`AdditiveNTT`) + theorems `nttButterflyPipeHW_correct`, `fmaEPipeHW_correct`

---

### Phase 2: Hierarchical Pipelined `ProverTile`, Stateful `E`-MAC, First-Class `Vec` & `BRAM`

**Minimum `lambda-hdl` MVP Feature Gates Required:**
- [ ] **First-class `Vec n T` ports & combinators (`Vec.map`, `Vec.zipWith`, `Vec.foldl`):** replace `KeccakStateSig` (`l0..l24`) with `Vec 25 (BitVec 64)` and 6-point `RmfeEval6Out` with `Vec 6 (BitVec 8)` while emitting clean SV port packing or unpacked arrays compatible with Verilator.
- [ ] **First-class `Hierarchy` (submodule instantiation):** instantiate `keccakStage`, `rmfePackProduct`, `macEPipe`, and `nttButterflyPipe` as real FIRRTL `inst` modules inside `leanvm_prover_tile` (eliminating all manual inlining from `ProverTile.lean:112`).
- [ ] **Stateful register feedback (`macEPipeHW`):** express `acc ← macEAccStep acc clr en prod` as an atomic rule or clean registered state update with transparent step theorem matching `acc128LoopHW_succ` (using `[propext, Quot.sound]` only).
- [ ] **First-class `BRAM` primitive (`BRAM addrW dataW`, 1R1W synchronous read/write):**
  - Needed for the first *new* post-Sparkle capabilities: on-chip **LCH NTT twiddle ROM** (`64`-bit $\times$ `2^13`), **32×16 `RowMaps` weight table BRAM**, and **ping-pong Keccak GKR witness scratchpad** (cutting HBM2 bandwidth pressure on Alveo U280 / AWS F2).

**Phase 2 Port Checklist (2 Core Modules + 2 New BRAM-Backed Tiles):**
- [ ] `mac_e_pipe.sv` (`AdditiveNTT.macEPipeHW`) + theorem `macEPipeHW_correct` (`[propext, Quot.sound]`)
- [ ] `leanvm_prover_tile.sv` (`ProverTile.leanVMProverTileHW` via hierarchical `inst`!) + theorems `proverTile_{rmfe,gkrAcc,ntt}_correct`
- [ ] *(New in `lambda-hdl`)* `ntt_twiddle_engine.sv` (hierarchical `ntt_butterfly_pipe` + verified `BRAM` twiddle bank)
- [ ] *(New in `lambda-hdl`)* `row_maps_engine_bram.sv` (32×16 `RowMaps` + `BRAM` matrix bank)

---

### Phase 3: `AxiHbmShell` via Guarded Atomic Rules + Constructive ARM §2.2.1 Stability Proof

**Minimum `lambda-hdl` MVP Feature Gates Required:**
- [ ] **Guarded Atomic Rules + Scheduler:** support multi-stage elastic pipelines / 1-rule synchronous step guarded by downstream ready (`pipeAdv = m_axis_tready || !m_axis_tvalid`) with a formal **One-Rule-At-A-Time (ORAAT) $\to$ RTL cycle refinement theorem**.
- [ ] **Clock-Enable (`EN`) Register Lowering:** conditional register writes (`when pipeAdv do r := next`) MUST lower to FIRRTL `when (pipeAdv)` / Verilog `if (pipeAdv) r <= next;` so Yosys/Vivado infers dedicated UltraScale+ **`FDRE` `CE` pins** (guaranteeing `0` LUT backpressure overhead!).
- [ ] **AXI4-Stream Interface Bundle & Protocol Proof Hook:** expose standard `(s_axis_tvalid, s_axis_tready, s_axis_tlast, s_axis_tdata[511:0])` and `(m_axis_tvalid, m_axis_tready, m_axis_tlast, m_axis_tdata[511:0])` ports with zero combinational loop on `s_axis_tready`.
- [ ] **Multi-Channel `Hierarchy` Replication:** parameterize `N_CH` instances (`N_CH = 32` for full Alveo U280 32-pseudo-channel HBM2 = `460 GB/s`).

**Phase 3 Port Checklist:**
- [ ] `leanvm_u280_shell.sv` (`AxiHbmShell.leanVMAxiShellHW`) instantiated hierarchically over Phase 1/2 `mul_e_pipe`, `mac_e_pipe`, `ntt_butterfly_pipe`, and `rmfe_pack_product` with Guarded Atomic Rule backpressure.
- [ ] Re-prove **`leanVMAxiShellHW_stall_stable`** (ARM AXI4-Stream §2.2.1: `m_axis_tvalid && !m_axis_tready` $\implies$ `s_axis_tready = false` and `m_axis_{tvalid,tlast,tdata}` frozen bit-for-bit) constructively (`[propext, Quot.sound]` — **no `Classical.choice`, no `sorry`**).
- [ ] Connect `leanVMAxiShellHW` via refinement theorem directly to the zero-rewrite **`SyncPipeModel.stall_invariance_zero_drop`** (`[propext]`): prove zero dropped beats, zero duplicated beats, and exact `tlast` framing under every arbitrary `m_axis_tready : Nat → Bool`.
- [ ] Emit 32-channel `leanvm_u280_hbm32_top.sv` targeting full Alveo U280 / AWS F2 bandwidth.

---

## 5. Exact Acceptance Tests & Regression Gates

A migrated module is **not complete** until all four automated gates pass with zero regressions against the Sparkle Milestone 4 baseline.

### Gate 1: Lean 4 Kernel & Axiom Audit
- [ ] `lake clean && lake build` passes with **0 errors, 0 warnings, 0 `sorry`**.
- [ ] `lake env leanchecker` passes on all migrated modules.
- [ ] `#print axioms` confirms **0 `sorryAx`**, **0 `Lean.ofReduceBool` (`native_decide`)**, and **no `Classical.choice`** on `macEPipeHW_correct`, `SyncPipeModel.stall_invariance_zero_drop`, and `leanVMAxiShellHW_stall_stable`.

### Gate 2: Verilator 5.052 Co-Simulation (Drop-In Reuse of `scripts/tb_leanvm_sparkle.cpp`)
Run [`prototypes/leanvm-sparkle/scripts/tb_leanvm_sparkle.cpp`](../prototypes/leanvm-sparkle/scripts/tb_leanvm_sparkle.cpp) against the `lambda-hdl` / `firtool`-emitted `.sv` files (port names and cycle latencies must match 1:1):
- [ ] `mul_k_pipe.sv`: 2-stage, 1 `K`-mul/cycle, `5/5` `leanVM` `K_VECTORS`.
- [ ] `mul_e_pipe.sv`: 3-stage Karatsuba, 1 `E`-mul/cycle, `5/5` `leanVM` `E_VECTORS`.
- [ ] `gf2p8_mul.sv`: **exhaustive `65,536 / 65,536`** `GF(2^8)` pairs.
- [ ] `gf2p8_affine.sv` & `gf2p8_affine_eval0.sv`: **exhaustive `256 / 256`** input bytes.
- [ ] `rmfe_pack_product.sv`: `1,000` random 16-bit RMFE packs $\times$ 6 points.
- [ ] `keccak_f1600_pipe.sv`: 24-stage, 1 perm/cycle, Ethereum Keccak-256 `""` and `[0x00]` vectors (+ 12-round GKR tap check).
- [ ] `ntt_butterfly_pipe.sv`: 3-stage LCH NTT, 1 butterfly/cycle, `6/6` forward + inverse recovery vectors.
- [ ] `fma_e_pipe.sv`: 4-stage `E`-FMA, `4/4` `leanVM` `E_VECTORS`.
- [ ] `mac_e_pipe.sv`: 4-stage stateful `E`-MAC, `6/6` back-to-back `clr`/`en`/hold beats.
- [ ] `leanvm_prover_tile.sv`: `5/5` streaming Keccak $\to$ RMFE $\to$ `E`-MAC + parallel NTT beats at 1 beat/cycle.
- [ ] `leanvm_u280_shell.sv`: **300 randomized 512-bit beats across 12 multi-beat `TLAST` packets under 286 downstream backpressure stall cycles (incl. two 15-cycle continuous burst stalls) + 75 upstream `tvalid` bubble cycles (`636` total cycles)** $\implies$ `153,600/153,600` output bits + `300/300` `tlast` bits bit-exact, `0` drops, `0` duplicates, `100%` ARM AXI4-Stream §2.2.1 stability on every stalled cycle.

### Gate 3: Yosys 0.70 `xcup` 0-DSP / 0-CARRY8 & Area Regression Gate
Run on every emitted `.sv` file:
```bash
yosys -p "read_verilog -sv <mod>.sv; synth_xilinx -family xcup -nobram -nodsp; stat"
yosys -p "read_verilog -sv <mod>.sv; synth; stat"
```
**Hard Regression Invariants (Must Pass for All 14 Modules):**
- [ ] **`DSP48E2 == 0`** and **`CARRY8 == 0`** across **100% of modules** (any non-zero DSP or CARRY8 indicates an accidental arithmetic/adder lowering regression in FIRRTL/CIRCT).
- [ ] **`leanvm_u280_shell.sv` Clock-Enable Inference:** all pipeline registers (`1,993` FFs) map to `FDRE` (`$_SDFFE_PP0P_` in ASIC) with **`raw LUTs <= 7,341`** (0 backpressure LUT penalty vs. `7,450` bare-unit sum!).
- [ ] **Per-Module Hard Area Ceilings (Sparkle M4 Measured Baseline, $\le +2\%$ tolerance):**

| Module | Max Raw `xcup` LUTs | Expected `FDRE` | DSP48 / CARRY8 | Max ASIC GE |
| :--- | ---: | ---: | :---: | ---: |
| `mul_k_pipe.sv` | $\le 1,720$ (base `1,689`) | 191 | **0 / 0** | $\le 9.5$ KGE |
| `mul_e_pipe.sv` | $\le 5,260$ (base `5,161`) | 764 | **0 / 0** | $\le 30.2$ KGE |
| `gf2p8_affine_eval0.sv` | $\le 8$ (base `8`) | 8 | **0 / 0** | $\le 0.09$ KGE (`0` AND!) |
| `rmfe_pack_product.sv` | $\le 445$ (base `437`) | 48 | **0 / 0** | $\le 2.55$ KGE |
| `keccak_stage0.sv` | $\le 4,050$ (base `3,974`) | 1,600 | **0 / 0** | $\le 22.8$ KGE |
| `keccak_f1600_pipe.sv` | $\le 96,995$ (base `95,094`) | 38,400 | **0 / 0** | $\le 548$ KGE |
| `ntt_butterfly_pipe.sv` | $\le 1,842$ (base `1,806`) | 575 | **0 / 0** | $\le 12.2$ KGE |
| `mac_e_pipe.sv` | $\le 5,311$ (base `5,207`) | 898 | **0 / 0** | $\le 32.0$ KGE |
| `leanvm_prover_tile.sv` | $\le 5,790$ (base `5,677`) | 1,669 | **0 / 0** | $\le 40.7$ KGE |
| **`leanvm_u280_shell.sv`** | **$\le 7,341$ (0 stall penalty)** | **1,993** | **0 / 0** | **$\le 50.3$ KGE** |

### Gate 4: Formal RTL Equivalence (Closing Rungs 3–5) & Vivado 350 MHz Sign-Off
- [ ] **Yosys Formal Equivalence Check (Gold = Sparkle `.sv`, Gate = `lambda-hdl` `.sv`):**
  ```bash
  yosys -p "read_verilog -sv gold/<mod>.sv; rename <top> gold; \
            read_verilog -sv gate/<mod>.sv; rename <top> gate; \
            proc; opt; equiv_make gold gate equiv; \
            equiv_simple; equiv_induct; equiv_status -assert"
  ```
  Must pass with `0` unproven cells for all Phase 1–3 modules, proving bit-for-bit RTL equivalence between the Sparkle golden netlist and the CIRCT/FIRRTL output.
- [ ] **Vivado Batch Timing Sign-Off (Alveo U280 & AWS F2 @ 350 MHz / `2.857 ns`):**
  Re-run [`scripts/vivado_u280.tcl`](../prototypes/leanvm-sparkle/scripts/vivado_u280.tcl) + [`scripts/u280_350mhz.xdc`](../prototypes/leanvm-sparkle/scripts/u280_350mhz.xdc) on `leanvm_u280_shell`, `keccak_f1600_pipe`, and `leanvm_prover_tile`; verify post-route `WNS >= 0.000 ns`, `TNS == 0.000 ns`, `0` DSP48E2, `0` CARRY8.
