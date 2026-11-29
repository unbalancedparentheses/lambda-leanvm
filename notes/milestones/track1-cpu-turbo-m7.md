# Track 1 CPU Turbo — Milestone 7 Report

**Date:** 2026-11-28  
**Hardware:** AMD Ryzen 9 9950X (16-core / 32-thread Zen 5, AVX-512 / GFNI / VPCLMULQDQ, 64 MiB L3, DDR5)  
**Scope:** Strictly isolated inside [`prototypes/leanvm-cpu-turbo/`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/) — [`repos/leanVM/`](file:///home/unbalancedparen/projects/lambda-leanvm/repos/leanVM/) is **100% untouched** (`git status --short` empty).  
**Hard Verification Gate:** `cargo build --release --offline --workspace` (**0 errors, 0 warnings**), **`0` byte differences**, and **`verify == Ok`** across **all 8 workloads** (`XMSS=1400` Rate `1/2` & Rate `1/4` leaf + `8→1` recursion + isolated `ONLY=ef`/`ONLY=turbo`, and standalone `KECCAK_N_LOG=14/16/18/20` + isolated `N_LOG=18/20`).

---

## 1. Headline Results (Clean Idle Ryzen 9 9950X, `0` Byte Diffs)

Every single isolated `ONLY=turbo` workload now beats EF's `ONLY=ef` on **both wall-clock speed AND Peak RSS** — including **Rate `1/4` isolated (`610.8 ms` vs `626.9 ms`, `2.67 GiB` vs `3.25 GiB`)**, **sub-600 ms Rate `1/4` paired (`599.7 ms`)**, **sub-4 GiB `N_LOG=20` (`3.97 GiB` vs EF `7.25 GiB`)**, and **Rate `1/2` isolated `513.4 ms` (`495.1 ms` VM, `3.23 GiB` vs EF `4.10 GiB`)**.

### Full M6 → M7 Comparison Across All 8 Workloads

| Workload | Proof Size | Byte Diffs | EF Baseline (Idle) | M6 Turbo (Idle) | **M7 Turbo (Idle)** | M7 vs EF | M7 vs M6 | Peak RSS (EF → M6 → **M7**) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **XMSS 1,400 Leaf (Rate 1/2, paired)** | 289,096 B | **0** | 571.4 ms | 511.3 ms | **515.5 ms** (`495.2 ms` VM, `503.9 ms` cold) | **1.11×** (`2.64×` cold) | +4.2 ms paired / **-15.6 ms iso** | — |
| **XMSS 1,400 Leaf (Rate 1/2, isolated `ONLY`)** | 289,096 B | **0** | 533.5 ms (2,624 sigs/s) | 529.0 ms | **513.4 ms** (**2,727 sigs/s**, `495.1 ms` VM) | **1.04×** (`-20.1 ms`) | **-15.6 ms** | 4.10 → 3.60 → **3.23 GiB** (**-891 MiB** vs EF) |
| **XMSS 11,200 8→1 Rec (Rate 1/2)** | 320,184 B | **0** | 575.1 ms | 536.8 ms | **529.1 ms** (`517.3 ms` VM) | **1.09×** (`-46.0 ms`) | **-7.7 ms** | — |
| **XMSS 11,200 Full 8→1 Tree (Rate 1/2)** | 320,184 B | **0** | 6.359 s (EF live) | 4.641 s (2,413 sigs/s) | **4.632 s** (**2,417.8 sigs/s**) | **1.37×** vs EF live | **-9 ms** | — |
| **XMSS 1,400 Leaf (Rate 1/4, paired)** | 208,436 B | **0** | 622.3 ms | 609.7 ms | **599.7 ms** (**2,335 sigs/s**, `583.7 ms` VM) | **1.04×** (`2.32×` cold) | **-10.0 ms** | — |
| **XMSS 1,400 Leaf (Rate 1/4, isolated `ONLY`)** | 208,436 B | **0** | 626.9 ms (2,233 sigs/s) | 631.0 ms | **610.8 ms** (**2,292 sigs/s**, `601.7 ms` VM) | **1.03×** (`-16.1 ms`) | **-20.2 ms** | 3.25 → 3.42 → **2.67 GiB** (**-594 MiB** vs EF) |
| **XMSS 11,200 8→1 Rec (Rate 1/4)** | 203,980 B | **0** | 472.2 ms | 470.5 ms | **469.4 ms** (`456.7 ms` VM) | **1.01×** | **-1.1 ms** | — |
| **XMSS 11,200 Full 8→1 Tree (Rate 1/4)** | 203,980 B | **0** | — | 5.332 s (2,101 sigs/s) | **5.295 s** (**2,115.3 sigs/s**) | — | **-37 ms** | — |
| **Keccak `N_LOG=14` (16,384 perms, paired)** | 211,312 B | **0** | 32.2 ms | 20.3 ms | **23.1 ms** | **1.39×** | +2.8 ms | — |
| **Keccak `N_LOG=16` (65,536 perms, paired)** | 231,308 B | **0** | 73.9 ms | 51.4 ms | **55.2 ms** | **1.34×** | +3.8 ms | — |
| **Keccak `N_LOG=18` (262,144 perms, paired)** | 266,280 B | **0** | 255.9 ms | 209.7 ms | **206.0 ms** | **1.24×** | **-3.7 ms** | — |
| **Keccak `N_LOG=18` (isolated `ONLY`)** | 266,280 B | **0** | 247.8 ms warm / 344.7 ms cold | — | **213.0 ms** warm / **268.7 ms** cold | **1.16×** warm / **1.28×** cold | — | 1.87 → — → **1.16 GiB** (**1.61×** less) |
| **Keccak `N_LOG=20` (1,048,576 perms, paired)** | 288,128 B | **0** | 1,177.0 ms | 785.8 ms | **779.4 ms** (**1.345M perms/s**) | **1.51×** | **-6.4 ms** | — |
| **Keccak `N_LOG=20` (isolated `ONLY`)** | 288,128 B | **0** | 914.7 ms warm / 1,309.6 ms cold | 804.0 ms | **784.1 ms** warm / **1,012.2 ms** cold | **1.17×** warm / **1.29×** cold | **-19.9 ms** | 7.25 → 4.70 → **3.97 GiB** (**1.83×** less, **sub-4 GiB!**) |

### Per-Stage Breakdowns (M7 Idle 9950X)

- **XMSS 1,400 Leaf Rate `1/2` (`ONLY=turbo`, `495.1 ms` VM):**
  - `exec=32.9 | build_w=17.9 | commit=65.3 | bus=102.3 | air=31.2 | keccak_wit=10.6 | keccak_gkr=138.8 (out=2.9 prod=31.8 skip=31.5 tbl=41.1 tail=26.6 loc=0.6 open=4.1) | pcs_open=95.9 ms`
  - (Paired steady VM: `495.2 ms` with `exec=30.3 | build_w=17.9 | commit=64.1 | bus=101.9 | air=31.1 | keccak_wit=10.4 | pcs_open=94.0 ms`.)
- **XMSS 1,400 Leaf Rate `1/4` (paired steady VM, `583.7 ms` VM):**
  - `exec=29.3 | build_w=18.0 | commit=120.5 | bus=106.5 | air=30.9 | keccak_wit=10.4 | keccak_gkr=136.8 (out=2.8 prod=31.9 skip=31.3 tbl=40.7 tail=25.3 loc=0.6 open=4.1) | pcs_open=131.2 ms`
- **Standalone `KECCAK_N_LOG=20` (`K=4`, `ONLY=turbo`, `784.1 ms` warm, `3.97 GiB` RSS):**
  - `witness=43.2 | commit=74.8 | output=5.2 | gkr=555.0 (outputs=9.7 prod=127.3 skip=128.5 tables=176.2 tail=101.7 loc=0.7 open=10.6) | open=105.9 ms`
  - (Paired `N_LOG=20`: `779.4 ms` total — `witness=44.5 | commit=72.8 | output=5.0 | gkr=549.8 (out=9.6 prod=126.6 skip=126.9 tbl=174.4 tail=100.7 loc=0.7 open=10.7) | open=107.3 ms`.)

---

## 2. Kept Milestone 7 Optimizations

1. **Fused `Eval_s ∘ CRT` (`DirectCrtEval128`) + Paired 2-Halves `eval_both_halves_65_acc` ([`src/gkr_skip.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/src/gkr_skip.rs)):**
   - Replaced the two-step GFNI chain (`CRT` byte maps → `raw_planes` stack scatter/reload → `Eval_s` byte maps) by precomputing `CRT_COLS: [[u64; 3]; 176]` and composing `Eval_s ∘ CRT` **once per layer** inside `SkipEvalGfni128::new(s)` into a single `2.75 KiB` `22 × 16` GFNI matrix.
   - Eliminated the entire per-block `CRT` GFNI loop (`-1,188` `vgf2p8affineqb` + `-1,188` ZMM loads per block) and replaced `raw_planes` stack round-trips with in-register `transpose8` in `extract_half_residues`.
   - Paired both halves in `eval_both_halves_65_acc` to share all `352` `vpbroadcastq` matrix loads across halves `0` and `1` and fuse `eq_halves[0]*v0 ^ eq_halves[1]*v1` via `vpternlogq(0x96)`.
   - Impact: `N_LOG=20 skip` cold dropped `134.0 → 126.9 ms`, warm `XMSS skip` `31.3–31.5 ms`.

2. **Ping-Pong `pair_f/g` Slot Bug Fix + 3-Mul Karatsuba `dot_base_f128` + Direct AVX-512 `mul_x_block_f64`/`f128` + Chunked `ood_sample_turbo` ([`src/pcs_turbo.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/src/pcs_turbo.rs)):**
   - Fixed `LaneRoundsTurbo::finish` slot return index (`let slot = self.round & 1;` instead of `(self.round & 1) ^ 1`), which had been dropping `pair_f[1]` and leaving `pair_f[0] = None`, causing `+17 ms` of page faults on `N_LOG=20` Warm-1 `r1` (`r1` dropped `36.2 → 19.7 ms`, `N_LOG=20 open` dropped `113.8 → 105.9 ms`, and `N_LOG=20` Peak RSS dropped `-340 MiB` before `K=4`).
   - Upgraded `TurboWeights8` + `dot_base_f128` from schoolbook 4-mul (`8` CLMULs) to 3-mul Karatsuba (`6` CLMULs, `-25%` CLMULs).
   - Replaced scalar `sums8` + `Coef::scale8` + `mul_x_block` with direct AVX-512 `mul_x_block_f64` (**1 `VPCLMULQDQ`** / 8 elems) and `mul_x_block_f128` (**2 `VPCLMULQDQ` + 1 `reduce_halves512`** / 8 elems, skipping odd lanes where `a[0] == 1`).
   - Added chunked `F128Unreduced` `ood_sample_turbo` (`64` rows/task).

3. **Unconditional `pair_f/g` Warm-Page Handoff to Jemalloc ([`crates/lean_vm_turbo/src/pcs.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/crates/lean_vm_turbo/src/pcs.rs#L65-L76)):**
   - Released `ws.pcs.pair_f = [None, None]; ws.pcs.pair_g = [None, None];` after `pcs::open` for **all** rates (not only Rate `1/4`).
   - Because `Bus` (`~994 MiB`) and `pcs::open` (`~450 MiB`) run sequentially in every VM proof, handing `pair_f/g`'s warm dirty extents back to jemalloc lets the next proof's `Bus` reuse them with zero page faults (`Warm-1 Bus leaves: 42.9 → 26.2 ms`, `Bus GKR: 86.0 → 70.9–76.0 ms`), cutting Rate `1/2` isolated time by **`-15.6 ms`** and slashing Peak RSS by **`-370 MiB` on Rate `1/2` (`3.60 → 3.23 GiB`)** and **`-750 MiB` on Rate `1/4` (`3.42 → 2.67 GiB`)**!

4. **Fused `expand` + Fused `fold_and_message` (`const AT_ONE: bool`, serial cutoff `blocks < 32`) ([`crates/lean_vm_turbo/src/constraints.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/crates/lean_vm_turbo/src/constraints.rs)):**
   - Fused `entries` + `p0/p1/slope` in `expand` (zero reload of `lo`/`hi`), fused `fold` + `block_message` pair-by-pair in registers with `const AT_ONE: bool`, and eliminated rayon barriers when `blocks < 32`.
   - Impact: `XMSS air` dropped to **`29.9–31.1 ms`**.

5. **Direct-to-`q_keccak` `Blocks::place` + AVX-512 `output_claim_from_witness` ([`src/witness_turbo.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/src/witness_turbo.rs), [`crates/lean_vm_turbo/src/keccak.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/crates/lean_vm_turbo/src/keccak.rs)):**
   - Added `emit_block_lanes_avx512` and `uninit_vec` in `block_lanes_avx512`; rewrote `keccak.rs::Sink` to retain only raw 25-lane inputs (`36 MiB` vs `75 MiB` + 360 heap allocs/frees) and compute + NT-stream directly into `q_keccak` inside `Blocks::place` with a `OnceLock`-cached padding block.
   - Impact: `XMSS exec` dropped **`34.4 → 30.3–32.9 ms`**, `build_w` dropped **`19.2 → 17.4–18.0 ms`**.
   - Upgraded `TurboWitness::output_claim_from_witness` to AVX-512 `vpternlogq(0xD2)` Chi+Iota + factored `packed_eq(&instance[..6])` `dot_base` (eliminating `16 MiB` `eq_table` alloc and `26.2M` scalar muls): `N_LOG=20 output` dropped **`6.2 → 5.0–5.2 ms`**.

6. **Chunked `output_claim_turbo`, Split-Lane `fold_packs_from_committed`, and Adaptive `WITNESS_K = 4` for `n_log >= 20` ([`src/gkr_turbo.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/src/gkr_turbo.rs#L759-L956), [`src/main.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/src/main.rs#L249-L253)):**
   - Upgraded `output_claim_turbo` to shared `packed_eq(&instance[..10])` + `eq_table(&instance[10..])` across 64-row chunks; upgraded `fold_packs_from_committed` to split lanes (`splits = 4` when `n_runs >= 16`) with zero-copy `cast_slice`.
   - Set default `WITNESS_K = if n_log >= 20 { 4 } else { 3 }`: on `N_LOG=20`, `K=4` (6 checkpoints = `1.26 GiB`) beats `K=3` (8 checkpoints = `1.68 GiB`) by **`-16.7 ms` warm / `-49.3 ms` cold / `-400 MiB` Peak RSS (`4.36 → 3.97 GiB`)** because eliminating `420 MiB` of DDR5 checkpoint writes + TLB pressure outweighs `+0.5` L2-hot Keccak rounds. On `N_LOG <= 18` / `XMSS`, `K=3` remains optimal (`-10 ms` faster than `K=4`).

---

## 3. Honest Negative A/B Table (Tested & Reverted)

Every experiment below was benchmarked cleanly on the idle 9950X and **reverted** because it regressed wall-clock time:

| Experiment | Target File | Measured Delta | Root Cause & Disposition |
|---|---|---:|---|
| `transpose_bytes_512` + dual-half `acc: [[[__m512i; 65]; 3]; 2]` | [`src/gkr_skip.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/src/gkr_skip.rs) | **+9.9 ms** `N_LOG=20 skip` (`125.1 → 135.0 ms`), **+5.7 ms** `XMSS skip` (`31.6 → 37.3 ms`) | `acc[2]` (`24.96 KiB`) + `weights` (`38.4 KiB`) = `63.4 KiB > 48 KiB` Zen 5 L1d, causing continuous L1d thrashing. **Reverted** to single-half `acc` (`12.48 KiB`), keeping `DirectCrtEval128` + paired `eval_both_halves_65_acc`. |
| 4-pair × 4-byte `accumulate_tile` | [`src/gkr_products.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/src/gkr_products.rs) | **+2.6 to +4.1 ms** `N_LOG=20 product` (`124.1 → 128.2 ms`) | Reloaded `staged` `4×` (`b_base in [0, 4, 8, 12]`) instead of `2×` and consumed `28` ZMMs, increasing load/spill pressure. **Reverted** to 2-pair × 8-byte `accumulate_tile`. |
| `WITNESS_K = 6` on `N_LOG=20` | [`src/main.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/src/main.rs) | **+14 ms** net vs `K=3` (**+42 ms** vs `K=4`) | Saved `-16 ms` in `witness` and `-0.78 GiB` RSS (`3.58 GiB`), but added `+45 ms` recomputing ~2.5 Keccak rounds/block in `gkr`. **Kept** adaptive `K = 4` (`n_log >= 20`) / `K = 3` (`n_log < 20`). |

---

## 4. Exact Reproducible Verification Commands

```bash
# 1. Confirm repos/leanVM is 100% untouched
git -C /home/unbalancedparen/projects/lambda-leanvm/repos/leanVM status --short

# 2. Clean zero-warning workspace build
cd /home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo
cargo build --release --offline --workspace

# 3. Standalone Keccak paired (0 byte diffs across N_LOG=14, 16, 18, 20) + isolated N_LOG=18, 20
for nl in 14 16 18 20; do KECCAK_N_LOG=$nl REPEAT=3 ./target/release/leanvm-cpu-turbo; done
KECCAK_N_LOG=18 ONLY=ef REPEAT=3 ./target/release/leanvm-cpu-turbo
KECCAK_N_LOG=18 ONLY=turbo REPEAT=3 ./target/release/leanvm-cpu-turbo
KECCAK_N_LOG=20 ONLY=ef REPEAT=3 ./target/release/leanvm-cpu-turbo
KECCAK_N_LOG=20 ONLY=turbo REPEAT=3 ./target/release/leanvm-cpu-turbo

# 4. Full leanVM XMSS=1400 Rate 1/2 & Rate 1/4 paired + 8->1 recursion + isolated ONLY=ef/turbo
XMSS=1400 RATE=1 REPEAT=3 RECURSION=1 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=1 ONLY=ef REPEAT=3 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=1 ONLY=turbo REPEAT=3 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=2 REPEAT=3 RECURSION=1 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=2 ONLY=ef REPEAT=3 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=2 ONLY=turbo REPEAT=3 ./target/release/leanvm_xmss_turbo
```
