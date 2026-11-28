# Track 1 — CPU Turbo Milestone 5: Sub-500 ms `leanXMSS` VM & Sub-800 ms `N_LOG=20` (100% Byte-Identical)

**Date:** 2026-11-28  
**Hardware:** AMD Ryzen 9 9950X (16C / 32T Zen 5, dual 32 MiB CCD L3, 48 KiB L1d / 1 MiB L2 per core, AVX-512F/BW/VBMI/GFNI/VPCLMULQDQ), 96 GiB DDR5  
**Scope:** Strictly scoped to [`prototypes/leanvm-cpu-turbo/`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/) (`repos/leanVM/` 100% untouched — `git -C repos/leanVM status --short` is empty)  
**Verification Gate:** **0 compiler warnings**, **0 byte differences**, and `verify == Ok` across **all 8 workloads** (`KECCAK_N_LOG=14/16/18/20` + real `leanXMSS` `1,400`-sig leaf & `11,200`-sig `8→1` recursion at both Rate `1/2` and Rate `1/4`).

---

## 1. Headline Results (M4 → M5, Clean Ryzen 9 9950X)

| Workload | Proof Size | Byte Diffs | EF Baseline (Warm) | Turbo M4 (Warm) | **Turbo M5 (Warm)** | **M5 vs EF** | **Peak RSS (M5 vs EF)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`leanXMSS` 1,400 leaf (Rate `1/2`, paired 3×)** | `289,096 B` | **0** | `573.3 ms` (`2,442 sigs/s`) | `535.0 ms` (`2,617 sigs/s`) | **`512.5 ms` (`2,731.5 sigs/s`)** | **`1.12×` (`2.55×` cold)** | — |
| **`leanXMSS` 1,400 leaf (Rate `1/2`, isolated `ONLY`)** | `289,096 B` | **0** | `541.9 ms` (`2,584 sigs/s`) | — | **`517.9 ms` (`2,703.1 sigs/s`)** (`499.8 ms` VM!) | **`1.05×`** (`-24.0 ms`) | **`3.59 GiB`** vs `4.09 GiB` (**`-512 MiB`**) |
| **`leanXMSS` 11,200 `8→1` tree (Rate `1/2`)** | `320,184 B` | **0** | `568.2 ms` rec | `4.824 s` (`2,322 sigs/s`) | **`4.692 s` (`2,387.3 sigs/s`)** (`541.4 ms` rec) | **`1.05×` rec** | **`3.59 GiB`** |
| **`leanXMSS` 1,400 leaf (Rate `1/4`, paired 3×)** | `208,436 B` | **0** | `641.4 ms` (`2,183 sigs/s`) | `646.4 ms` (`2,166 sigs/s`) | **`622.6 ms` (`2,248.8 sigs/s`)** | **`1.03×` (`2.19×` cold)** | — |
| **`leanXMSS` 1,400 leaf (Rate `1/4`, isolated `ONLY`)** | `208,436 B` | **0** | `643.1 ms` (`2,177 sigs/s`) | — | **`636.1 ms` (`2,201.0 sigs/s`)** (`618.2 ms` VM) | **`1.01×`** (`-7.0 ms`) | **`3.43 GiB`** vs `3.26 GiB` |
| **`leanXMSS` 11,200 `8→1` tree (Rate `1/4`)** | `203,980 B` | **0** | `468.9 ms` rec | `5.470 s` (`2,048 sigs/s`) | **`5.445 s` (`2,056.8 sigs/s`)** (`461.5 ms` rec) | **`1.02×` rec** | **`3.43 GiB`** |
| **Standalone `KECCAK_N_LOG=14` (`16,384` perms)** | `211,312 B` | **0** | `28.1 ms` | `21.2 ms` | **`20.8 ms`** | **`1.35×`** | — |
| **Standalone `KECCAK_N_LOG=16` (`65,536` perms)** | `231,308 B` | **0** | `72.1 ms` | `55.7 ms` | **`54.4 ms`** | **`1.33×`** | — |
| **Standalone `KECCAK_N_LOG=18` (`262,144` perms)** | `266,280 B` | **0** | `251.1 ms` | `215.9 ms` | **`208.7 ms`** | **`1.20×`** | **`1.16 GiB`** vs `1.86 GiB` (cold) |
| **Standalone `KECCAK_N_LOG=20` (`1,048,576` perms)** | `288,128 B` | **0** | `1,004.7 ms` (`1.044M/s`) | `827.3 ms` (`1.267M/s`) | **`792.6 ms` (`1.323M perms/s`)** | **`1.27×`** | **`4.29 GiB`** vs `7.20 GiB` (cold persistent) |

### Key Milestone 5 Landmarks
1. **First Sub-500 ms `leanXMSS` VM Proof (`499.0–499.8 ms` VM / `512.5 ms` paired / `517.9 ms` isolated = `2,703–2,731 sigs/s`)** at Rate `1/2`, with **`3.59 GiB` Peak RSS** (`-512 MiB` below EF's `4.09 GiB`).
2. **First Sub-800 ms `KECCAK_N_LOG=20` (`792.6 ms` = `1.323M perms/s`, `-34.7 ms` vs M4)** — and Turbo's checkpointed `K=3` GKR core (**`550.2 ms`**) now **outruns EF's full-RAM `K=1` GKR core (`566.0 ms`) by `15.8 ms`** while storing `3.12×` less Keccak witness RAM!
3. **Every single stage of the `leanXMSS` VM improved simultaneously** (M4 → M5, Rate `1/2` isolated):
   - `exec`: `35.1 → 33.4 ms` (`-1.7 ms`)
   - `build_w`: `18.9 → 18.6 ms` (`-0.3 ms`)
   - `commit`: `69.1 → 65.5 ms` (`-3.6 ms`)
   - `bus`: `108.3 → 101.4 ms` (`-6.9 ms`)
   - `air`: `32.0 → 30.4 ms` (`-1.6 ms`)
   - `keccak_wit`: `11.1 → 10.7 ms` (`-0.4 ms`)
   - `keccak_gkr`: `146.7 → 141.7 ms` (`-5.0 ms`; `138.9–141.0 ms` in paired runs)
   - `pcs_open`: `99.9 → 96.3–98.0 ms` (`-2.0 to -3.6 ms`)
   - **Total VM:** `521.1 ms → 499.8 ms` (**`-21.3 ms`**)!
4. **Rate `1/4` Isolated Win:** Turbo now cleanly beats EF isolated (`636.1 ms` vs `643.1 ms`) as well as paired (`622.6 ms` vs `641.4 ms`) and `8→1` recursion (`461.5 ms` vs `468.9 ms`).

---

## 2. Exact Stage Breakdowns (M4 → M5)

### A. Standalone `KECCAK_N_LOG=20` (`1,048,576` permutations, mean over 3 warm runs)

| Stage | EF Baseline | Turbo M4 | **Turbo M5** | M5 Delta vs M4 |
|---|---:|---:|---:|---:|
| `witness` | `218.1 ms` | `53.9 ms` | **`54.7 ms`** | `+0.8 ms` |
| `commit` | `89.6 ms` | `78.9 ms` | **`77.3 ms`** | **`-1.6 ms`** |
| `output` | `12.3 ms` | `6.9 ms` | **`6.5 ms`** | **`-0.4 ms`** |
| `gkr` total | `566.0 ms` | `579.1 ms` | **`550.2 ms`** | **`-28.9 ms`** |
| — `outputs` | — | `9.7 ms` | **`9.8 ms`** | `+0.1 ms` |
| — `product` | — | `133.9 ms` | **`127.8 ms`** | **`-6.1 ms`** |
| — `skip` | — | `132.1 ms` | **`124.5 ms`** | **`-7.6 ms`** |
| — `tables` | — | `184.7 ms` | **`176.9 ms`** | **`-7.8 ms`** |
| — `tail` | — | `105.8 ms` | **`99.7 ms`** | **`-6.1 ms`** |
| — `local` | — | `0.8 ms` | **`0.7 ms`** | `-0.1 ms` |
| — `openings` | — | `11.1 ms` | **`10.6 ms`** | **`-0.5 ms`** |
| `open` (PCS) | `118.8 ms` | `108.6 ms` | **`104.0 ms`** | **`-4.6 ms`** |
| **Total** | **`1,004.7 ms`** | **`827.3 ms`** | **`792.6 ms`** | **`-34.7 ms`** |

### B. Full `leanXMSS` `1,400`-sig Leaf & `8→1` Recursion (`11,200` sigs)

| Stage | Rate `1/2` Leaf (M4) | **Rate `1/2` Leaf (M5 iso)** | **Rate `1/2` `8→1` Rec (M5)** | **Rate `1/4` Leaf (M5 iso)** | **Rate `1/4` `8→1` Rec (M5)** |
|---|---:|---:|---:|---:|---:|
| `exec` | `35.1 ms` | **`33.4 ms`** | `48.8 ms` | `33.7 ms` | `39.9 ms` |
| `build_w` | `18.9 ms` | **`18.6 ms`** | `20.5 ms` | `18.6 ms` | `17.3 ms` |
| `commit` | `69.1 ms` | **`65.5 ms`** | `97.1 ms` | `125.2 ms` | `104.5 ms` |
| `bus` | `108.3 ms` | **`101.4 ms`** | `141.6 ms` | `118.0 ms` (`109.7` paired) | `97.6 ms` |
| `air` | `32.0 ms` | **`30.4 ms`** | `52.6 ms` | `32.5 ms` (`31.0` paired) | `31.6 ms` |
| `keccak_wit` | `11.1 ms` | **`10.7 ms`** | `3.2 ms` | `10.8 ms` | `2.5 ms` |
| `keccak_gkr` | `146.7 ms` | **`141.7 ms`** (`141.0` paired) | `40.0 ms` | `149.5 ms` (`145.5` paired) | `28.8 ms` |
| `pcs_open` | `99.9 ms` | **`98.0 ms`** (`96.3` paired) | `115.4 ms` | `129.7 ms` | `124.4 ms` |
| **VM Total** | **`521.1 ms`** | **`499.8 ms`** | **`519.3 ms`** | **`618.2 ms`** | **`446.6 ms`** |

---

## 3. Milestone 5 Optimizations Implemented

### 1. Exact 3-Product Bilinear `F(t)` Identity & Paired `h = 0, 1` `RowMapsF128` ([`src/gkr_tables.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/src/gkr_tables.rs))
- **3-Product Exact `F(t)` Identity in Characteristic 2 (`quad_sums_scaled`):**
  For Cyclic-5 scaled coordinates $t_0,\dots,t_4$ and linear weights $l_0,\dots,l_4$:
  $$F(t) = t_0 t_1 + t_1 t_2 + t_2 t_3 + t_3 t_4 + t_4 t_0 + \sum_{c=0}^4 l_c t_c \equiv (t_0 + l_1 + l_3)(t_1 + l_0) + (t_2 + l_3)(t_1 + t_3 + l_2) + t_4(t_3 + t_0 + l_4) + C$$
  where $C = l_0(l_1 + l_3) + l_2 l_3$ is independent of $t$ (the cross term $l_3 t_1$ cancels identically in characteristic 2). Precomputing `c_row = sum_{ky,z} C` and packing `[l0, l1^l3, l2, l3, l4]` directly into `tl0`/`tl1` (eliminating `self.tls`) cuts `quad_sums_scaled` from **`30 → 24` `F128x8` multiplies (`180 → 144` `VPCLMULQDQ`, `-20%`)** across `Tables` and all 6 `Tail` passes, and loads `l0..l4` once per `z` shared across `F(r0)` and `F(r2)`.
- **Paired `h = 0, 1` `RowMapsF128::rows_avx512`:**
  Splits `o = 0..8` and `o = 8..16` across both halves simultaneously (`16` ZMM accumulators, 0 spills), halving GFNI matrix broadcasts (`1024 → 512` per 64 positions) and halving `alpha0`/`alpha1`/`alphas` ZMM loads (`48 → 24`).
- **3-Way `vpternlogq(0x96)` `fold_row_f128_avx512` (`N == 3`):**
  Specialized 2-variable bind path folds all 3 Karatsuba lanes with `vpternlogq(0x96)` instead of chained XORs (`Tail` at `N_LOG=20`: `105.8 → 99.7 ms`).

### 2. Fused Unreduced `ProductAcc` + Paired L1d-Tight `accumulate_tile` ([`src/gkr_products.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/src/gkr_products.rs), [`src/gkr_turbo.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/src/gkr_turbo.rs))
- **Fused 512-bit `byte_planes_to_words_512` + 6-ZMM Unreduced Karatsuba `ProductAcc`:**
  Eliminates `s.out` (`24.5 KiB` write/read per block), replaces 48× 256-bit transposes + 192× scalar `F128x8::from_array` gathers with direct 512-bit register transposes, and defers all `times_x512` and `reduce_halves512` reductions from per-block (`4,096×` per layer) to once at end-of-layer.
- **L1d-Tight `TILE_BYTES = 10` + Paired 2-Pair `accumulate_tile`:**
  Keeps `staged (23.0 KiB) + acc (24.5 KiB) = 47.5 KiB < 48 KiB` Zen 5 L1d and halves `vpbroadcastq` broadcasts (`76,800 → 38,400` per block). Result: `product` at `N_LOG=20` dropped `133.9 → 127.8 ms` (`-6.1 ms`).

### 3. Bounds-Check-Free, Branch-Hoisted AVX-512 Keccak Advance & Zero-Spawn VM Collector ([`src/witness_turbo.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/src/witness_turbo.rs), [`crates/lean_vm_turbo/src/keccak.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/crates/lean_vm_turbo/src/keccak.rs))
- Hoisted `x == 0` Iota out of the inner `z` loop in `chi_iota_and_theta_c_avx512`, split `((z + rot) & 63)` into two contiguous runs (`0..64-rot`, `64-rot..64`) in `linear_from_c_avx512`, and eliminated ~3,200 slice bounds checks per Keccak round (`skip` at `N_LOG=20`: `132.1 → 124.5 ms`, `-7.6 ms`!).
- Replaced the 16 `std::thread::scope` OS worker threads + `mpsc`/`Mutex` + scalar `keccak_gkr::witness::block_lanes` in `lean_vm_turbo/src/keccak.rs` with zero-spawn rayon dispatch over `block_lanes_avx512` (`exec`: `35.1 → 33.4 ms`).

### 4. Bus GKR 3-ZMM Unreduced `VSum` + Zero-Copy `fold` + Pre-Split `leaf::fill_lanes` ([`crates/lean_vm_turbo/src/gkr.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/crates/lean_vm_turbo/src/gkr.rs), [`crates/lean_vm_turbo/src/leaf.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/crates/lean_vm_turbo/src/leaf.rs))
- Upgraded `VSum` from `[__m512i; 2]` to unreduced 3-ZMM `[p0, p1, pm]` with `vpternlogq(0x96)`, deferring all `times_x_wide` and `d0` folding out of all 5 Toom-3 `mul_acc`s per group to `Message::flush()` (once per 512 groups), plus dedicated 2-ZMM `VSumBase`/`MessageBase` for the pure-`F64` count tree.
- Hoisted `match inputs[t].data` outside `for g in first..end` in `fold`, replaced `2 KiB` by-value `Group` stack copies with direct `&Group` references, replaced per-group `partition_point` binary searches with O(1) monotonic `ones` cursors, used direct 16-ZMM `stream.copy_lines`, and increased task granularity to `128` groups when `>= 8,192`.
- Pre-split `terms` in `leaf::fill_lanes` into `(col_terms, prod_terms, index_coeff)` and hoisted `onto`, eliminating `index = index * step` (`F64x8` mul) and enum dispatch on the 95% of blocks without `Source::Index`.
- Combined result: `Bus leaves`: `~31 → 27.4 ms`; `Bus GKR`: `~82 → 73.0 ms`; total `bus`: **`108.3 → 101.4 ms`** (`-6.9 ms`).

### 5. Direct AVX-512 `Folded::block` (`Pairs::Stack` & `Pairs::Stored`), `constraints.rs` L1d Tuning & Rate `1/4` Dirty-Extent Release ([`src/pcs_turbo.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/src/pcs_turbo.rs), [`crates/lean_vm_turbo/src/constraints.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/crates/lean_vm_turbo/src/constraints.rs), [`crates/lean_vm_turbo/src/pcs.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/crates/lean_vm_turbo/src/pcs.rs))
- Upgraded both `Pairs::Stack` (`r1`) and `Pairs::Stored` (`r2..r5`) in `Folded::block` to direct AVX-512 with precomputed `cx_base` ZMMs (single-instruction lane-0 masked update `_mm512_mask_set1_epi64`), hoisted `a0/a1/a01`, and direct interleaved stores; skipped `mul_x_block` when `!active[0]`; upgraded `dot_base_f128` to `vpternlogq(0x96)`. Result: `pcs_open` on `N_LOG=20`: `108.6 → 104.0 ms` (`-4.6 ms`), `XMSS=1400` Rate `1/2`: `99.9 → 96.3 ms`.
- Lowered `constraints::TASK_BLOCKS` from `16 → 8` (fitting `vals` inside 48 KiB L1d) and deferred reductions in `Constraint evals` via `F128Unreduced` (`air`: `32.0 → 30.4 ms`, `8→1` rec `air`: `60.7 → 52.6 ms`!).
- On Rate `1/4` (`log_inv_rate >= 2`), releasing `ws.keccak_extent` and `ws.pcs.pair_f/g` after `pcs::open` returns dirty extents to jemalloc between proofs so the next proof's `1 GiB` half-coset buffer reuses warm pages without page faults (`ONLY=turbo` Rate `1/4` dropped `648.1 → 636.1 ms`, beating `ONLY=ef` `643.1 ms`).

---

## 4. Negative A/B Results Documented (Measured & Reverted)

| Experiment | Measured Impact | Root Cause | Action |
|---|---:|---|---|
| Compact `for k in 0..9` `extend8_compact` in `gkr_skip.rs` | **`+17.0 ms`** at `N_LOG=20` (`132 → 149 ms`) | Runtime `match k` jump table + lost constant propagation | Reverted to branchless `extend8_unrolled` |
| Fused `LAYER_CACHE=1` in `gkr_turbo.rs` | **`+78.2 ms`** at `N_LOG=20` (`800 → 879 ms`) | AVX-512 `advance_u_avx512` is `< 5 ms` total; streaming `3.35 GiB` to DRAM costs `~90 ms` | Removed |
| `SINGLE_COSET_THP=1` (`512 MiB` × 4 passes) on Rate `1/4` | **`+21.6 ms`** in `commit` (`126.7 → 148.3 ms`) | Reading `512 MiB` `msg` 4× instead of 2× outweighs THP savings | Removed |
| Raising streaming cutoffs to `56 MiB` (`gkr_turbo`, `gkr`, `pcs`) | **`+20.6 ms`** in `N_LOG=20` `tail`, **`+15.0 ms`** in `XMSS` `tables` | Zen 5 9950X has **dual 32 MiB CCD L3s** (not unified 64 MiB); `52.4 MiB` temporal writes trigger DRAM RFO + cross-CCD snoops | Reverted to dual-CCD-optimal `16 MiB` (`pass_fold`) / `32 MiB` (`gkr`/`pcs`) / NT (`pass_tables`) |
| `WITNESS_K = 4` vs `K = 3` (no `layer_cache`) | `+38 ms` on `XMSS` (`527 → 566 ms`), `-13 ms` on `N_LOG=20` (`1.27×` vs `1.31×`) | `K=3` remains optimal for `leanXMSS` & balanced throughput | Kept `K = 3` default |

---

## 5. Reproducible Verification Commands

```bash
cd /home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo
cargo build --release --offline --workspace
git -C /home/unbalancedparen/projects/lambda-leanvm/repos/leanVM status --short

# Real leanXMSS 1,400-sig leaf + 11,200-sig 8->1 recursion (0 byte diffs)
XMSS=1400 RATE=1 REPEAT=3 RECURSION=1 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=1 REPEAT=3 RECURSION=0 ONLY=ef ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=1 REPEAT=3 RECURSION=0 ONLY=turbo ./target/release/leanvm_xmss_turbo

XMSS=1400 RATE=2 REPEAT=3 RECURSION=1 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=2 REPEAT=3 RECURSION=0 ONLY=ef ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=2 REPEAT=3 RECURSION=0 ONLY=turbo ./target/release/leanvm_xmss_turbo

# Standalone Keccak GKR + WHIR PCS (0 byte diffs)
for L in 14 16 18 20; do
  KECCAK_N_LOG=$L REPEAT=3 ./target/release/leanvm-cpu-turbo
done
KECCAK_N_LOG=18 ONLY=ef ./target/release/leanvm-cpu-turbo
KECCAK_N_LOG=18 ONLY=turbo ./target/release/leanvm-cpu-turbo
KECCAK_N_LOG=20 ONLY=ef ./target/release/leanvm-cpu-turbo
KECCAK_N_LOG=20 ONLY=turbo ./target/release/leanvm-cpu-turbo
```
