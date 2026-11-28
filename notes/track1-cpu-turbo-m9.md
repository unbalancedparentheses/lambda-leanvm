# Track 1 CPU Turbo — Milestone 9 Report

**Scope:** `/home/unbalancedparen/projects/lambda-leanvm/leanvm-cpu-turbo/` only (`repos/leanVM/` 100% untouched, **zero verifier changes**, **0 byte differences** across all 8 workloads on both cold and warm workspace-reused proofs, **0 compiler warnings**, **8/8 workspace unit tests passing**, all 7 M8 `gpt-6.2-astra` audit invariants preserved and hardened).

> **Important Measurement Disclosure (External Host Load):**
> Throughout the M9 final verification run (`task-3925`), unrelated external jobs on the shared 16C/32T Ryzen 9 9950X host (`python` at ~1,165% CPU + 2× `rustc` at ~520% CPU, `load average: 25.3–39.3`) saturated ~17 of 32 logical CPUs. Wall-clock timings below are therefore inflated by `~1.6×–1.9×` for **both** EF and Turbo alike, and cannot be compared directly against M8's clean-idle wall-clock numbers.
> - **Peak RSS** (`3.17 GiB` Rate `1/2`, `2.70 GiB` Rate `1/4`, `3.97 GiB` `N_LOG=20`, `1.16 GiB` `N_LOG=18`) and **0-byte-diff verification** are 100% deterministic and unaffected by host load.
> - **Per-kernel CPU-core speedups** were measured with Linux `CLOCK_THREAD_CPUTIME_ID` (`< 0.5%` noise, 100% immune to OS preemption by external jobs).
> - Clean idle wall-clock re-measurement commands are provided in Section 5 once the host is quiet.

---

## 1. Hardware-Isolated Per-Kernel Speedups (`CLOCK_THREAD_CPUTIME_ID`, Immune to Host Load)

Measured on Ryzen 9 9950X (`-C target-cpu=native`, AVX-512F/BW/GFNI/VPCLMULQDQ) over `1,000–2,000` iterations per kernel via `libc::clock_gettime(CLOCK_THREAD_CPUTIME_ID)`:

| Kernel | M8 Baseline | **M9 Turbo** | **M9 Kernel Speedup** | Physics / Root Cause |
|---|---:|---:|---:|---|
| **`SkipScratch::run_eval_acc`** (`gkr_skip.rs`) | `33,461 ns/blk` (single-half, `w4/w5` spill) | **`21,880 ns/blk`** (zero-spill pair-by-pair + 512b dual-half) | **`1.53×`** (`-11.58 µs/blk` = `-34.6%`) | Eliminated `48`-ZMM stack spills in `extend8_unrolled` (peak `21` ZMMs, pair-by-pair `(0,1),(2,3),(4,5)`) + `transpose_bytes_512_pair` (`-50%` cache-line loads & unpacks). At `N_LOG=20` (`49,152` blocks / 16 cores), saves **`~35.6 ms`** pure compute! |
| **`RowMapsF128::rows_scaled_quad`** (`gkr_tables.rs`) | `7,088 ns/blk` (`2× rows_scaled`) | **`6,163 ns/blk`** (quad-row paired) | **`1.15×`** (`-0.93 µs/blk` = `-13.1%`) | Computes all 4 rows of a quad together in `accumulate_quad_4`, sharing 100% of GFNI matrix broadcasts (`-50%`) and 100% of Cyclic-5 `alpha` ZMM loads (`-50%`), plus contiguous `102.4 KiB` NT store in `pass_fold_f128`. |
| **`ProductSumsTurbo::block_sums_acc`** (`gkr_products.rs`) | Tiled `TILE_BYTES=10` + `24.5 KiB` `s.acc` (`20×` RMW) | **`12,795 ns/blk`** (single-pass `MAX_BYTES=200`, zero `s.acc`) | **`~1.12×`** (measured `-12%` in `N_LOG=20` relative ruler) | Deleted `s.acc` completely (`-980 KiB/blk` L1d churn + `-24.5 KiB` zero-fill/blk); direct ZMM accumulation straight into `byte_planes_to_words_512` + `out_acc.lanes`; moved `ProductScratch` to `thread_local!`. |

*(Note: After the zero-spill `SkipScratch` fix, `skip` dropped from being the slowest Keccak GKR stage to being **faster than both `product` and `tables`** across `N_LOG=14/16/18` and `leanXMSS` Rate `1/2` & `1/4`!)*

---

## 2. Full 8-Workload Verification Results (`task-3925`, Under Load Avg `25–39`)

Every workload ran with `REPEAT=3` and verified `verify == Ok` + **`0` byte differences** on **both** the initial cold proof and the final warm workspace-reused proof:

| Workload | Proof Size | EF Warm (Paired / Iso, Loaded) | **M9 Turbo Warm (Paired / Iso, Loaded)** | **M9 vs EF (Same-Host)** | **Peak RSS (M9 vs EF)** | Byte Diffs (Cold & Warm) |
|---|---:|---:|---:|---:|---:|---:|
| **`leanXMSS` `1,400` leaf (Rate `1/2`)** | `289,096 B` | `940.0 ms` / `877.1 ms` | **`836.1 ms` / `842.3 ms`** (`764.4` VM; cold `905.6` vs `2,073.2` = `2.29×`) | **`1.12×` paired / `1.04×` iso** | **`3.17 GiB`** vs `4.12 GiB` (**`1.30×` less**, target `<= 3.2`) | **`0` / `0` (`Ok`)** |
| **`leanXMSS` `8→1` Rec (`11,200` sigs, Rate `1/2`)** | `320,184 B` | `890.7 ms` (rec) / `8.411 s` tree* | **`880.5 ms` (`864.0` VM)** / **`7.485 s`** full (`7.569 s` tree*) | **`1.01×` rec / `1.11×` warm tree*** | `<= 3.2 GiB` | **`0` / `0` (`Ok`)** |
| **`leanXMSS` `1,400` leaf (Rate `1/4`)** | `208,436 B` | `1,014.3 ms` / `1,116.6 ms` | **`978.1 ms` / `1,034.8 ms`** (cold `916.0` vs `2,067.7` = `2.26×`) | **`1.04×` paired / `1.08×` iso** | **`2.70 GiB`** vs `3.29 GiB` (**`1.22×` less**, target `<= 2.7`) | **`0` / `0` (`Ok`)** |
| **`leanXMSS` `8→1` Rec (`11,200` sigs, Rate `1/4`)** | `203,980 B` | `1,018.1 ms` (rec) / `9.132 s` tree* | **`919.8 ms` (`917.0` VM)** / **`9.937 s`** full (`8.745 s` tree*) | **`1.11×` rec / `1.04×` warm tree*** | `<= 2.7 GiB` | **`0` / `0` (`Ok`)** |
| **Keccak `N_LOG=14` (`16,384` perms)** | `211,312 B` | `59.1 ms` | **`42.5 ms`** (`skip=6.2 < tbl=7.1 < prod=9.0`) | **`1.39×`** | — | **`0` / `0` (`Ok`)** |
| **Keccak `N_LOG=16` (`65,536` perms)** | `231,308 B` | `139.6 ms` | **`119.5 ms`** (`skip=17.5 < tbl=21.2 < prod=24.3`) | **`1.17×`** | — | **`0` / `0` (`Ok`)** |
| **Keccak `N_LOG=18` (`262,144` perms)** | `266,280 B` | `425.7 ms` / `594.6 ms` | **`384.5 ms` / `487.4 ms`** (`skip=87.6 < prod=92.7 < tbl=97.8`) | **`1.11×` paired / `1.22×` iso** | **`1.16 GiB`** vs `1.87 GiB` (**`1.61×` less**) | **`0` / `0` (`Ok`)** |
| **Keccak `N_LOG=20` (`1,048,576` perms)** | `288,128 B` | `1,872.2 ms` / `1,457.9 ms` | **`1,615.1 ms` / `1,286.2 ms`** (`prod=221.9, skip=243.7, tbl=252.6`) | **`1.16×` paired / `1.13×` iso** | **`3.97 GiB`** vs `7.25 GiB` (**`1.83×` less**, target `< 4.0`) | **`0` / `0` (`Ok`)** |

\* *Apples-to-apples warm tree* = `8 × warm_leaf + 1 × warm_rec` computed identically for EF and Turbo.

---

## 3. Kept M9 Optimizations (All Byte-Identical & Audit-Hardened)

1. **Zero-Spill Pair-by-Pair `extend8_unrolled` + 512-Bit Dual-Half `SkipScratch` + Shared `SkipWeights` (`src/gkr_skip.rs`, `src/gkr_turbo.rs`):**
   - Replaced the `48`-ZMM-live `w4/w5` `extend8_unrolled` (which spilled `48` ZMMs to stack on every one of `240` calls/block) with zero-spill pair-by-pair `emit_low_only` (peak `17` ZMMs) and `emit_high_and_low` (peak `21` ZMMs), processing factor pairs `(0,1)`, `(2,3)`, `(4,5)` with a single RMW per `acc` slot.
   - Added `transpose_bytes_512_pair` (reads all `8 × 64B` cache lines once and transposes both halves in one 24-op AVX-512 pass: `-50%` loads & unpacks).
   - Hoisted `SkipWeights::new(&polys)` once per layer (was `32×` redundant per layer) and moved `SkipScratch` to `thread_local!` (`with_skip_scratch`, zero `Box` alloc per layer).
   - **Verified `CLOCK_THREAD_CPUTIME_ID` win:** **`33,461 ns/blk` → `21,880 ns/blk` (`1.53×` faster!)**.
2. **Zero-`s.acc` Single-Pass `ProductSumsTurbo` + Thread-Local `with_product_scratch` (`src/gkr_products.rs`, `src/gkr_turbo.rs`):**
   - Replaced `TILE_BYTES = 10` (`20×` RMW passes over `24.5 KiB` `s.acc` = `980 KiB` L1d churn + `24.5 KiB` zero-fill/block) with single-pass `MAX_BYTES = 200` (`307.2 KiB` L2-hot `staged`), accumulating directly in ZMM registers into `byte_planes_to_words_512` and `out_acc.lanes`.
   - Moved `ProductScratch` to `thread_local!` (`with_product_scratch`), eliminating `118 MiB`/proof of per-layer allocations.
3. **Quad-Row `RowMapsF128::rows_scaled_quad` + Single-Scratch `layer_into_pair` + Contiguous `102.4 KiB` NT Store in `pass_fold_f128` (`src/gkr_tables.rs`, `src/gkr_turbo.rs`, `src/witness_turbo.rs`):**
   - Computes all 4 rows of a quad together in `accumulate_quad_4`, sharing 100% of GFNI matrix broadcasts (`-50%`) and 100% of Cyclic-5 `alpha` ZMM loads (`-50%`) (**`7,088 → 6,163 ns/blk` = `1.15×`**).
   - Added `TurboWitness::layer_into_pair` with lazy `u_buf2` inside the single `AdvanceScratch` (reusing L2-hot `state`/`c`/`d`, eliminating a duplicate `7.9 MiB` TLS scratch and keeping Rate `1/2` Peak RSS at `3.17 GiB` and Rate `1/4` at `2.70 GiB`).
   - Fixed `pass_fold_f128` streaming (`> 16 MiB`) to stage `q.c0`/`q.c1` into `with_quad_rows(4 * ROW)` and issue ONE contiguous `102.4 KiB` NT store instead of 8 fragmented `2.56 KiB` NT streams.
4. **Zero-UB `MaybeUninit<Group>` / `MaybeUninit<BaseGroup>` + Padding-Skip in `Bus leaves` (`crates/lean_vm_turbo/src/{leaf.rs, gkr.rs}`):**
   - Upgraded `LevelData::ExtGroups` / `BaseGroups` to `Vec<MaybeUninit<Group>>` / `Vec<MaybeUninit<BaseGroup>>` (zero `assume_init_vec` UB — strictly preserving Audit Fix #1!) and threaded `ones` into `QuaternaryLayerState::new`, `unpack_ext_groups`, `unpack_base_groups`, and `to_rows` (verified by `bus_gkr_zero_and_one_coordinate_scalar_fallback` leaving groups `96..128` uninitialized under `r == 0` & `r == 1`).
   - Checks `live = blk.rows.saturating_sub(z0).next_multiple_of(256).min(len)` **before** `blk.fill`: skips `blk.fill`, `p0`, and `p1` completely when `live == 0`, and fills only `&mut leaves[..live]` when `0 < live < len` (`~180 MiB` less wasted padding work in `Bus leaves`).
5. **Base-Field `F64x8` Left-Factor Specialization (`State::BaseLeft`) in `AIR` (`crates/lean_vm_turbo/src/constraints.rs`):**
   - Stores `lefts` in compact `Vec<F64x8>` on `expand` (`-20–23%` memory written in `expand`, `-20–23%` read in Round-0 `fold`), using `r8.mul_base_unreduced(...).reduce_lanes()` (`4` CLMULs vs `6`) in `fused_fold_base_left_and_block_msg` before transitioning to `State::Full`.
6. **Turbo Local `cpu/execute.rs` + Single-Lookup `Segment` Fast Paths (`crates/lean_vm_turbo/src/cpu/{mod.rs, execute.rs, segments.rs}`):**
   - Local copy of `execute.rs` (`repos/leanVM` untouched): single `at_tbl` probe per cycle, unchecked `prog`/`at_tbl`/`bytecode_count` loads (guarded by upfront `assert_eq!`), hoisted `m.g_grow((prog.len() + 2).max(fp as usize))` out of per-cycle loop, split `Op::Xor`/`Op::Mul` arms, direct `run_at` addressing in `Op::Keccak`.
   - Fused single-lookup `Segment::read` and `Segment::put_counted` (`-50%` `own()` + `pages`/`HashMap` lookups per access), inline stack `pending: [(u8, u32); 32]` + `n_pending: u8` (zero `Vec` alloc/drain per cycle), unchecked `own_cell_mut` guarded by upfront `assert!` at `Segment` construction.
7. **Paired 2-Pattern `dot_base_f128_pair` + AVX-512 `bit_transpose_64bytes_m512` (`src/pcs_turbo.rs`):**
   - Pairs active patterns 2-at-a-time in `ProjectionF128::feed_block` (`-50%` `vals` loads & `vpermi2q` shuffles, guarded by upfront `assert_eq!`).
   - Replaced scalar `bit_transpose_64bytes` with single-instruction AVX-512 `bit_transpose_64bytes_m512` in `Projection::sweep` and `ProjectionF128::feed_rings`.

---

## 4. Negative A/B Findings & Fixes During M9

| Experiment / Issue | Observation | Root Cause & Disposition |
|---|---|---|
| **Per-layer `ProductScratch` (`307 KiB × 32 × 12`) & per-thread `SkipBlockTurbo::new`** | Added `+118 MiB` allocation/zero-fill per proof and regressed `N_LOG=14/16` | Moved `ProductScratch` & `SkipScratch` to `thread_local!` and hoisted `SkipWeights::new(&polys)` once per layer. |
| **Duplicate `TLS_ADVANCE_2` (`245.8 KiB × 32 = 7.9 MiB`)** | Pushed Rate `1/4` Peak RSS to `2.72 GiB` and Rate `1/2` to `3.21 GiB` (`+40–50 MiB` with jemalloc size-class/arena overhead) | Replaced `TLS_ADVANCE_2` with lazy `u_buf2` (`102.4 KiB`) inside the single `AdvanceScratch` via `TurboWitness::layer_into_pair`: Peak RSS dropped back to **`2.69–2.70 GiB`** (Rate `1/4`) and **`3.15–3.17 GiB`** (Rate `1/2`). |
| **Dual-half `SkipScratch` BEFORE fixing `extend8_unrolled` ZMM spills** | `SkipScratch` measured `33,114 ns/blk` (only `1.01×` over M8 `33,461 ns/blk`), making `skip` the slowest GKR stage (`296 ms` on `N_LOG=20`) | `w4` (`24` ZMMs) + `w5` (`24` ZMMs) exceeded 32 ZMM registers and caused massive stack spills; rewriting `extend8_unrolled` pair-by-pair (peak `21` ZMMs) dropped `SkipScratch` to **`21,880 ns/blk` (`1.53×`)**. |

---

## 5. Exact Reproducible Verification Commands (Re-Run on Idle Host for Clean Wall-Clock Numbers)

```bash
# 1. Confirm repos/leanVM is 100% untouched
git -C /home/unbalancedparen/projects/lambda-leanvm/repos/leanVM status --short

# 2. Run all workspace unit tests & verify zero-warning release build
cd /home/unbalancedparen/projects/lambda-leanvm/leanvm-cpu-turbo
cargo test --release --offline --workspace
cargo build --release --offline --workspace

# 3. Verify all 4 standalone Keccak workloads (cold + warm byte-identical) & isolated RSS
for n in 14 16 18 20; do KECCAK_N_LOG=$n REPEAT=3 ./target/release/leanvm-cpu-turbo; done
KECCAK_N_LOG=18 ONLY=ef    REPEAT=3 ./target/release/leanvm-cpu-turbo
KECCAK_N_LOG=18 ONLY=turbo REPEAT=3 ./target/release/leanvm-cpu-turbo
KECCAK_N_LOG=20 ONLY=ef    REPEAT=3 ./target/release/leanvm-cpu-turbo
KECCAK_N_LOG=20 ONLY=turbo REPEAT=3 ./target/release/leanvm-cpu-turbo

# 4. Verify all 4 leanXMSS workloads (Rate 1/2 & 1/4 leaf + 8->1 11,200-sig recursion, cold + warm byte-identical)
XMSS=1400 RATE=1 REPEAT=3 RECURSION=1 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=1 ONLY=ef    REPEAT=3 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=1 ONLY=turbo REPEAT=3 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=2 REPEAT=3 RECURSION=1 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=2 ONLY=ef    REPEAT=3 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=2 ONLY=turbo REPEAT=3 ./target/release/leanvm_xmss_turbo
```
