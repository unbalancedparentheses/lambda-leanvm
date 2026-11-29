# Changelog

Chronological log of verified CPU prover (`leanvm-cpu-turbo`) and formally verified Lean 4 FPGA/ASIC RTL (`leanvm-hdl`) milestones in **`lambda-leanvm`** — strictly targeting Ethereum Foundation's **`leanVM`** (standard 24-round Ethereum Keccak-$f[1600]$, **zero changes to EF's verifier or protocol**, **`0` byte differences**).

---

## 2026-11-29 — Repo Polish & Full Migration from Sparkle to `lambda-hdl` (`leanvm-hdl/`)

- **Migrated FPGA/ASIC RTL from `Verilean/sparkle` (`leanvm-sparkle/`) to our clean-sheet [`lambda-hdl`](https://github.com/unbalancedparentheses/lambda-hdl) (`leanvm-hdl/`):**
  - Removed all dependency on `Verilean/sparkle` (zero external Sparkle/MetaM macros).
  - Synced the Lean 4 deeply-embedded hardware RTL (`HExpr` / `HRule` / `HModule`) directly to our **M16 CPU prover architecture**:
    - `FieldTower`: `GF(2^64)` & `GF(2^128)` Karatsuba multipliers + **unreduced bilinear accumulator** (`-67%` reductions).
    - `AffineGFNI`: `GF2P8AFFINE`, 6-pt RMFE pack product, **exact char-2 3-product Cyclic-5 `quad_sums`** (`-20%` `E`-muls), and compact `SkipEval` unit.
    - `KeccakPipe`: 24-stage pipelined Keccak-$f[1600]$ (`1 perm/cycle`) with **`K=3` sparse witness taps** (`r = 0,3,6,9,12,15,18,21`) and **branchless `rw56_pad8` / `rw32_pad0` Merkle leaf absorber**.
    - `FoldedStackL0`: **Zero-Write PCS L0 Round-1/Round-2 fused fold datapath** streaming directly from `F64` stack to planar `(lo, hi)` `F128`.
    - `BusGkr2Round`: **Two-rounds-per-pass `4→1` Bus GKR engine** (`t = x = F64(2)` zero-mul grid eval, `9`-mul 2D Karatsuba).
    - `AdditiveNTT`, `ProverTile`, and `AxiHbmShell` with Lean 4 proofs, emitted SystemVerilog, CIRCT `firtool`, C++17 `CppSim` / Verilator / Yosys verification.
- **Repository & Documentation Polish:**
  - Removed archived GPU and Track 2 (`Keccak-WARP`) folders; focused repo cleanly on `leanvm-cpu-turbo/` + `leanvm-hdl/`.
  - Added dual `LICENSE-MIT` / `LICENSE-APACHE`, fresh-clone [`scripts/setup.sh`](scripts/setup.sh), [`ARCHITECTURE.md`](ARCHITECTURE.md), `.github/workflows/ci.yml`, `build.rs` `#[cfg(turbo_avx512)]` cleanup, workspace `cargo fmt` + `clippy`, and live EF `stable_prover` vs. `experimental_prover` benchmarks (`2.48×–2.86×` vs. `stable`, `1.24×–1.38×` vs. `experimental`) in [`README.md`](README.md) & [`notes/live-cpu-benchmark-9950x.md`](notes/live-cpu-benchmark-9950x.md).

---

## 2026-11-29 — CPU Turbo M16: Cross-Platform Intel/macOS/AMD Pipeline, Specialized AVX-512 Merkle Hashers, Pre-Decoded Keccak Fill & Zero-Mismatch PGO+`panic=abort`

- Upgraded [`leanvm-cpu-turbo/`](leanvm-cpu-turbo/) + [`scripts/build_pgo.sh`](scripts/build_pgo.sh) ([M16 notes](notes/milestones/track1-cpu-turbo-m16.md)): `0` compiler warnings, `0` PGO CFG-mismatch warnings, `10/10` native AVX-512 tests + `5/5` portable `x86-64-v3` tests PASS, `0` byte diffs.
- **Paired M16 PGO+`panic=abort` gains (`8×11,200 = 89,600` sigs):** widened Rate `1/2` prover-only speedup over EF in the exact same continuous pipeline from `1.173×` → **`1.196×`**; Rate `1/4` **`1.153×`** over EF piped while slashing combined worker Peak RSS to **`4.73 GiB`** vs EF `6.61 GiB` (**`-28.4%`**).
- **Engineering:** Branchless specialized AVX-512 `hash_leaves_x8_rw56_pad8` (L0) & `hash_leaves_x8_rw32_pad0` (WHIR `L1..L4`), universal per-PC pre-decoded `KeccakPcInfo` witness fill, cross-platform `partition_ccd_workers()` (multi-CCD AMD, single-LLC Intel Linux, macOS Apple Silicon `parallel::set_num_threads`), macOS `getrusage` Peak RSS, and matched `-C panic=abort` + macOS `xcrun`/`Homebrew` `llvm-profdata` in `scripts/build_pgo.sh`.

---

## 2026-11-28 — CPU Turbo M15: Continuous Phase-Staggered CCD Streaming & NT-Streamed `AIR` (`3.814 s/tree` / `2,936 sigs/s` Rate `1/2`, `4.559 s/tree` / `2,456 sigs/s` Rate `1/4`)

- ([M15 notes](notes/milestones/track1-cpu-turbo-m15.md)): Zero-drain continuous steady-state streaming (`PIPELINE_CONTINUOUS=1`, `99.93%` scheduling efficiency), initial worker phase staggering (`PIPELINE_STAGGER_MS=400`, overlapping pure-CPU Keccak GKR with DDR5-bound Bus/PCS), and AVX-512 `_mm512_stream_si512` NT stores in `AIR` `expand` & `fold_base_left_and_message_inner` (`> 8 MiB`).
- **Clean-idle warm-vs-warm records:** Rate `1/2` `4`-worker **`3.814 s/tree` (`2,936.4 sigs/s` = `1.34×–1.38×` vs EF stock)**; `2`-worker Low-RAM **`3.910–3.922 s/tree` (`2,856–2,864 sigs/s`, `8.07 GiB`)**; Rate `1/4` **`4.559 s/tree` (`2,456.4 sigs/s` = `1.18×–1.19×` vs EF stock)**.

---

## 2026-11-28 — CPU Turbo M14: Persistent Multi-Worker CCD Dynamic Work-Stealing `8→1` Engine (`3.910 s/tree` / `2,864 sigs/s`)

- ([M14 notes](notes/milestones/track1-cpu-turbo-m14.md)): Persistent CCD-pinned workers with priority `REC`-first dynamic work-stealing, RAM-backed `/dev/shm` IPC handoff, parent full-CPU drain tail, and full `8→1` recursion profiling in `scripts/build_pgo.sh`.

---

## 2026-11-28 — CPU Turbo M13: Zero-Write PCS Round 1 (`Pairs::FoldedStack`), Planar `F128` L0, Unreduced Bilinear `4→1` Bus Fold, VBMI `vpermb` Keccak & Zero-Spill In-Place Keccak-x8

- ([M13 notes](notes/milestones/track1-cpu-turbo-m13.md)): Eliminated `208–416 MiB` Round-1 DRAM writes by fusing `r1+r2` inside L1d from the compact `F64` stack; 64-byte-aligned planar `(lo, hi)` `F128` L0; unreduced bilinear `4→1` Bus GKR fold (`-67%` field reductions, `38 → 12` base CLMULs); VBMI `vpermb` Keccak GKR staging; zero-spill in-place 8-way AVX-512 Keccak-$f[1600]$ (`<= 31` live ZMMs).
- **Records:** Rate `1/2` single `1,400` leaf **`454.1 ms` PGO (`3,083 sigs/s`, `3.02 GiB` = `-26%` RAM)**; sequential `8→1` tree **`4.121 s` PGO (`2,718 sigs/s`, `3.02 GiB`)**; 2-CCD tree **`4.013 s` (`2,791 sigs/s`)**; Rate `1/4` 2-CCD tree **`4.674 s` PGO (`2,396 sigs/s`)**.

---

## 2026-11-28 — CPU Turbo M12: Two-Rounds-Per-Pass `4→1` Bus GKR (`bus` `-20%` to `-28%`)

- ([M12 notes](notes/milestones/track1-cpu-turbo-m12.md)): Fused two sumcheck rounds per DRAM pass over `{0,1,x,x+1,∞}` (`t = x = F64(2)`, zero-CLMUL grid evaluation, `9`-mul 2D Karatsuba) + `init_groups` THP recycling. First `> 3,000 sigs/s` byte-identical single leaf (`463 ms`).

---

## 2026-11-28 — CPU Turbo M11: Full `x86-64-v3` Portability, PGO Build, `scripts/bench.sh` & 5 Upstream EF PR Patches

- ([M11 notes](notes/milestones/track1-cpu-turbo-m11.md)): Added portable non-AVX-512 fallback modules (`gkr_portable`, `pcs_portable`, `witness_portable`), paired `dot_base_f64_pair` + `vpternlogq(0x96)`, automated PGO (`scripts/build_pgo.sh`), `scripts/bench.sh`, and 5 verified patches in [`upstream-prs/`](upstream-prs/README.md).

---

## 2026-11-27–28 — CPU Turbo M2–M10: Foundation, Zero-Spill `SkipScratch`, Char-2 Cyclic-5 & 2-CCD Concurrency

- ([M2–M10 notes](notes/milestones/)): Sparse `K=3` Keccak witness checkpointing (`~3×` less witness RAM), `2.75 KiB` L1d-hot GFNI `SkipEval` + zero-spill pair-by-pair `SkipScratch` (`1.53×`), exact char-2 3-product Cyclic-5 (`-20%` muls), zero-`s.acc` single-pass `ProductSums`, quad-row `RowMapsF128`, `MaybeUninit` Bus padding-skip, `AIR` `State::BaseLeft`, zero-copy execution fixups, and sysfs L3 CCD worker pinning.
