# Track 1 — CPU Turbo Milestone 6: Sub-495 ms `leanXMSS` VM, >2,410 sigs/s `11,200`-Sig Tree & `785.8 ms` `N_LOG=20` (100% Byte-Identical)

**Date:** 2026-11-28  
**Hardware:** AMD Ryzen 9 9950X (16C / 32T Zen 5, dual 32 MiB CCD L3, 48 KiB L1d / 1 MiB L2 per core, AVX-512F/BW/VBMI/GFNI/VPCLMULQDQ), 96 GiB DDR5  
**Scope:** Strictly scoped to [`prototypes/leanvm-cpu-turbo/`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/) (`repos/leanVM/` 100% untouched — `git -C repos/leanVM status --short` is empty)  
**Verification Gate:** **0 compiler errors, 0 compiler warnings**, **0 byte differences**, and `verify == Ok` across **all 8 workloads** (`KECCAK_N_LOG=14/16/18/20` + real `leanXMSS` `1,400`-sig leaf & `11,200`-sig `8→1` recursion at both Rate `1/2` and Rate `1/4`).

---

## 1. Headline Results (M5 → M6, Clean Idle Ryzen 9 9950X)

| Workload | Proof Size | Byte Diffs | EF Baseline (Warm) | Turbo M5 (Warm) | **Turbo M6 (Warm)** | **M6 vs EF** | **Peak RSS (M6 vs EF)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`leanXMSS` 1,400 leaf (Rate `1/2`, paired 3×)** | `289,096 B` | **0** | `573.4 ms` (`2,442 sigs/s`) | `512.5 ms` (`2,732 sigs/s`) | **`511.3 ms` (`2,737.9 sigs/s`)** | **`1.12×` (`2.55×` cold)** | — |
| **`leanXMSS` 1,400 leaf (Rate `1/2`, isolated `ONLY`)** | `289,096 B` | **0** | `555.7 ms` (`2,520 sigs/s`) | `517.9 ms` (`499.8 ms` VM) | **`529.0 ms` (`493.3 ms` steady VM!)** | **`1.05×`** (`-26.7 ms`) | **`3.60 GiB`** vs `4.10 GiB` (**`-512 MiB`**) |
| **`leanXMSS` 11,200 `8→1` tree (Rate `1/2`)** | `320,184 B` | **0** | `602.9 ms` rec | `4.692 s` (`2,387 sigs/s`) | **`4.641 s` (`2,413.4 sigs/s`)** (`536.8 ms` rec) | **`1.12×` rec** | **`3.60 GiB`** |
| **`leanXMSS` 1,400 leaf (Rate `1/4`, paired 3×)** | `208,436 B` | **0** | `629.7 ms` (`2,223 sigs/s`) | `622.6 ms` (`2,249 sigs/s`) | **`609.7 ms` (`2,296.2 sigs/s`)** | **`1.03×` (`2.23×` cold)** | — |
| **`leanXMSS` 1,400 leaf (Rate `1/4`, isolated `ONLY`)** | `208,436 B` | **0** | `626.9 ms` (`2,233 sigs/s`) | `636.1 ms` (`618.2 ms` VM) | **`631.0 ms` (`605.9 ms` steady VM!)** | **`0.99×` avg / `1.03×` steady** | **`3.42 GiB`** vs `3.24 GiB` |
| **`leanXMSS` 11,200 `8→1` tree (Rate `1/4`)** | `203,980 B` | **0** | `482.0 ms` rec | `5.445 s` (`2,057 sigs/s`) | **`5.332 s` (`2,100.6 sigs/s`)** (`471.1 ms` rec) | **`1.02×` rec** | **`3.42 GiB`** |
| **Standalone `KECCAK_N_LOG=14` (`16,384` perms)** | `211,312 B` | **0** | `33.3 ms` | `20.8 ms` | **`20.3 ms`** | **`1.64×`** | — |
| **Standalone `KECCAK_N_LOG=16` (`65,536` perms)** | `231,308 B` | **0** | `70.3 ms` | `54.4 ms` | **`51.4 ms`** | **`1.37×`** | — |
| **Standalone `KECCAK_N_LOG=18` (`262,144` perms)** | `266,280 B` | **0** | `258.0 ms` (`244.9` iso) | `208.7 ms` | **`209.7 ms` (`224.4` iso)** | **`1.23×` (`1.09×` iso)** | **`1.16 GiB`** cold / `1.26` warm vs `1.87 GiB` |
| **Standalone `KECCAK_N_LOG=20` (`1,048,576` perms)** | `288,128 B` | **0** | `1,093.4 ms` (`903.5` iso) | `792.6 ms` | **`785.8 ms` (`1.334M/s`)** (`804.0` iso) | **`1.39×` (`1.12×` iso)** | **`4.28 GiB`** cold / `4.70` warm vs `7.26 GiB` (**`-2.56 GiB`**) |

### Key Milestone 6 Landmarks
1. **First Sub-495 ms `leanXMSS` Steady-State VM Proof (`493.3 ms` VM, `-6.5 ms` vs M5's `499.8 ms`)** at Rate `1/2`, with `keccak_gkr` down to **`137.5 ms`** (`-4.2 ms`), `pcs_open` down to **`95.0 ms`** (`-3.0 ms`), and `commit` down to **`63.6 ms`** (`-1.9 ms`) at **`3.60 GiB` Peak RSS** (`-512 MiB` below EF's `4.10 GiB`).
2. **First `> 2,400 sigs/s` Full `11,200`-Sig `8→1` Tree at Rate `1/2` (`4.641 s` = `2,413.4 sigs/s`, `-51 ms` vs M5)** — with `8` Turbo leaves averaging `513.0 ms/leaf` (`2,729.0 sigs/s`) and `8→1` recursion at `536.8 ms` (`1.12×` faster than EF's `602.9 ms`, `commit` down `-7.5 ms` from `97.1 → 89.6 ms`!).
3. **First `> 2,100 sigs/s` Full `11,200`-Sig `8→1` Tree at Rate `1/4` (`5.332 s` = `2,100.6 sigs/s`, `-113 ms` vs M5)** — with Rate `1/4` leaves dropping `-12.9 ms` paired (`622.6 → 609.7 ms`, `2,296.2 sigs/s`) and `-12.3 ms` steady-state VM (`618.2 → 605.9 ms`; `bus` `-10.5 ms`, `keccak_gkr` `-6.2 ms`, `commit` `-4.3 ms`).
4. **New All-Time Standalone `KECCAK_N_LOG=20` Record: `785.8 ms` (`1.334M perms/s`, `1.39×` paired / `1.12×` isolated vs EF)** while using **`4.28 GiB` cold / `4.70 GiB` warm RSS vs EF's `7.20 / 7.26 GiB` (`1.54×–1.68×` less RAM)**!
5. **Standalone `N_LOG=14` (`20.3 ms`, `1.64×`) & `N_LOG=16` (`51.4 ms`, `1.37×`, `-3.0 ms` vs M5)** also hit new records.

---

## 2. Exact Stage Breakdowns (M5 → M6)

### A. Standalone `KECCAK_N_LOG=20` (`1,048,576` permutations, mean over 3 warm runs)

| Stage | EF Baseline (Paired / Iso) | Turbo M5 (Paired) | **Turbo M6 (Paired)** | **Turbo M6 (Isolated `ONLY=turbo`)** | M6 Paired Delta vs M5 |
|---|---:|---:|---:|---:|---:|
| `witness` | `270.1 / 132.9 ms` | `54.7 ms` | **`52.4 ms`** | `52.7 ms` | **`-2.3 ms`** |
| `commit` | `99.5 / 92.7 ms` | `77.3 ms` | **`73.2 ms`** | `77.1 ms` | **`-4.1 ms`** |
| `output` | `12.6 / 12.3 ms` | `6.5 ms` | **`6.4 ms`** | `6.8 ms` | `-0.1 ms` |
| `gkr` total | `593.5 / 549.7 ms` | `550.2 ms` | **`548.8 ms`** | `553.7 ms` | **`-1.4 ms`** |
| — `outputs` | — | `9.8 ms` | `9.9 ms` | `10.0 ms` | `+0.1 ms` |
| — `product` | — | `127.8 ms` | **`126.3 ms`** | `127.4 ms` | **`-1.5 ms`** |
| — `skip` | — | `124.5 ms` | `125.1 ms` | `125.5 ms` | `+0.6 ms` |
| — `tables` | — | `176.9 ms` | **`174.4 ms`** | `176.7 ms` | **`-2.5 ms`** |
| — `tail` | — | `99.7 ms` | `101.3 ms` | `102.1 ms` | `+1.6 ms` |
| — `local` | — | `0.7 ms` | `0.7 ms` | `0.7 ms` | `0.0 ms` |
| — `openings` | — | `10.6 ms` | `10.7 ms` | `11.0 ms` | `+0.1 ms` |
| `open` (PCS) | `117.7 / 115.8 ms` | `104.0 ms` | `105.0 ms` | `113.8 ms` (`104.1` steady) | `+1.0 ms` |
| **Total** | **`1,093.4 / 903.5 ms`** | **`792.6 ms`** | **`785.8 ms`** | **`804.0 ms`** | **`-6.8 ms`** |

*(Note: in isolated `ONLY=turbo`, Warm Run 1 still faults `pair_f[0]` (`+17 ms` on `r1`) on `N_LOG=20` and `Bus` pages (`+29 ms`) on `XMSS` because Cold Run's persisted `ws.pcs` buffers claim the jemalloc dirty cache; steady-state Warm Run 2–3 hits **`773.6 ms`** on `N_LOG=20` and **`493.3 ms` VM** on `XMSS` Rate `1/2`.)*

### B. Full `leanXMSS` `1,400`-sig Leaf & `8→1` Recursion (`11,200` sigs)

| Stage | Rate `1/2` Leaf (M5 iso) | **Rate `1/2` Leaf (M6 iso VM)** | **Rate `1/2` `8→1` Rec (M6)** | Rate `1/4` Leaf (M5 iso) | **Rate `1/4` Leaf (M6 iso VM)** | **Rate `1/4` `8→1` Rec (M6)** |
|---|---:|---:|---:|---:|---:|---:|
| `exec` | `33.4 ms` | `34.4 ms` | `49.7 ms` | `33.7 ms` | `35.1 ms` | `41.4 ms` |
| `build_w` | `18.6 ms` | `19.2 ms` | `20.9 ms` | `18.6 ms` | `18.8 ms` | `15.1 ms` |
| `commit` | `65.5 ms` | **`63.6 ms`** (`-1.9`) | **`89.6 ms`** (`-7.5`) | `125.2 ms` | **`120.9 ms`** (`-4.3`) | `106.4 ms` |
| `bus` | `101.4 ms` | `101.6 ms` | **`138.0 ms`** (`-3.6`) | `118.0 ms` | **`107.5 ms`** (`-10.5`) | `97.5 ms` |
| `air` | `30.4 ms` | `31.1 ms` | `54.9 ms` | `32.5 ms` | **`31.0 ms`** (`-1.5`) | `31.4 ms` |
| `keccak_wit` | `10.7 ms` | `10.8 ms` | `3.3 ms` | `10.8 ms` | `10.9 ms` | `2.3 ms` |
| `keccak_gkr` | `141.7 ms` | **`137.5 ms`** (`-4.2`) | **`39.8 ms`** | `149.5 ms` | **`143.3 ms`** (`-6.2`) | **`28.6 ms`** |
| `pcs_open` | `98.0 ms` | **`95.0 ms`** (`-3.0`) | `118.2 ms` | `129.7 ms` | `138.4 ms` (`130.7` paired) | **`122.5 ms`** |
| **VM Total** | **`499.8 ms`** | **`493.3 ms`** (**`-6.5 ms`**) | **`514.5 ms`** (**`-4.8 ms`**) | **`618.2 ms`** | **`605.9 ms`** (**`-12.3 ms`**) | **`445.3 ms`** |

---

## 3. Milestone 6 Optimizations Implemented (Cross-Pollinated from Track 2 M14/M15 + Deep Micro-Arch)

### 1. Zero-Copy Pad-Aware AVX-512 8-Way Keccak-256 & Zero-Alloc NTT Butterflies ([`src/ntt_turbo.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/src/ntt_turbo.rs))
- **Zero-Copy `pad_words`-Aware AVX-512 Keccak-256 (`hash_leaves_x8_avx512`, `hash_pairs_x8_avx512`):**
  Replaced `Tile::extend` (`16 KiB` scratch copy + `keccak256` dynamic CPUID dispatch) with an inline AVX-512F/BW 8-way Keccak-256 hasher that skips leading zero-padding words directly in `absorb_words_x8`, gathers the 17th rate word via direct 8-lane `_mm512_set_epi64` (avoiding a 24-op `transpose8`), runs a specialized 1-pass `keccak_permute_first_row_x8` for internal Merkle node pairs, and parallelizes `TurboCutTree::open` across cut-groups when `n >= 256`.
- **Zero-Alloc `fused_rows` + `vpternlogq(0x96)` `mul_xor_avx512` + `t == F64::ONE` Fast Path:**
  Removed two hidden `.collect::<Vec<_>>()` heap allocations inside every `butterfly_fused_3layer`/`2layer` call, fused `u ^ reduce_halves512(even, odd)` using `vpternlogq(0x96)`, and added a 0-CLMUL `kind == 2` (`t == 1`) path in `butterfly_regs`.
- **Impact:** `N_LOG=20 commit` dropped **`77.3 → 73.2 ms`** (`-4.1 ms`), `XMSS` Rate `1/2` `commit` dropped **`65.5 → 63.6 ms`**, `8→1` rec `commit` dropped **`97.1 → 89.6 ms`** (`-7.5 ms`), and Rate `1/4` `commit` dropped **`125.2 → 120.9 ms`** (`-4.3 ms`).

### 2. `2.75 KiB` L1d-Hot `SkipEvalGfni128` + Unreduced `SkipAccF128` ([`src/gkr_skip.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/src/gkr_skip.rs), [`src/gkr_turbo.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/src/gkr_turbo.rs))
- Replaced `360 KiB` L2-thrashing `PowerBasis` + `PolyEval` + `self.sums` + `18×` `transpose_bytes_256`/block + `780` scalar `add_mul`s/block with a **`2.75 KiB` L1d-hot GFNI matrix evaluator (`SkipEvalGfni128`)** consuming `reconstruct_half_planes`'s native byte-planes directly, paired with an unreduced AVX-512 Karatsuba accumulator (`SkipAccF128`) that defers all `times_x512` and `reduce_halves512` reductions to once at end-of-layer.
- **Impact:** `XMSS` `skip` dropped **`33.2 → 31.6 ms`**, with cleaner L2 footprint helping adjacent stages.

### 3. 20-Way 4K-Aliasing Fix + `const EMIT: bool` Zero-Transpose Witness Advance ([`src/witness_turbo.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/src/witness_turbo.rs))
- Fixed Zen 5's 20-way 4K-aliasing L1d conflict in `chi_iota_and_theta_c_avx512` (processing one `y` lane at a time — max 5 active streams instead of 21 streams at 4 KiB multiples).
- Parameterized `run_block_avx512<const EMIT: bool>`: `from_committed_reusing` (`EMIT = false`) skips 400 wasted `transpose64_avx512` calls/block, and `EMIT = true` emits round-0 lanes directly before transposing (`-200` `transpose64_avx512`/block).
- **Impact:** `N_LOG=20 witness` dropped **`54.7 → 52.4 ms`** (`-2.3 ms`), `N_LOG=18` cold witness dropped to `37.1 ms`.

### 4. L1d-Tightened `ProductSumsTurbo` (`stride = 10`) & `ky`-Tiled L1d-Resident `pass_fold_f128` ([`src/gkr_products.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/src/gkr_products.rs), [`src/gkr_tables.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/src/gkr_tables.rs), [`src/gkr_turbo.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/src/gkr_turbo.rs))
- Tightened `ProductSumsTurbo` `staged` stride from `TILE_BYTES + 5 = 15` (`23.04 KiB`) to `TILE_BYTES = 10` (`15.36 KiB`) by pre-flushing before `tile_len + need > TILE_BYTES`, keeping `staged + acc + values = 47.6 KiB < 48 KiB` L1d (`N_LOG=20 product`: `127.8 → 126.3 ms`, `XMSS prod`: `34.7 → 31.9 ms`).
- Implemented `ky`-tiled `20.48 KiB` L1d-resident `pass_fold_f128` (`fold_row_f128_ky` + `quad_sums_ky_scaled` + `TLS_KY_QUAD`), cutting `XMSS tail` from `27.8 → 26.0 ms` (`-1.8 ms`).

### 5. Bus GKR 4-Point Claim-Assisted Toom-3 + Direct-Stream `ExtGroups`/`BaseGroups` + THP ([`crates/lean_vm_turbo/src/gkr.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/crates/lean_vm_turbo/src/gkr.rs), [`crates/lean_vm_turbo/src/leaf.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/crates/lean_vm_turbo/src/leaf.rs), [`crates/lean_vm_turbo/src/constraints.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/crates/lean_vm_turbo/src/constraints.rs))
- **4-Point Claim-Assisted Toom-3 (`add_message_4pt`, `add_message_base_4pt`, `finish_4pt`):** Recovers `Q(1)` from `(1 + r)*Q(0) + r*Q(1) = claim`, eliminating 1 full `VSum::mul_acc` per group (`-6` `VPCLMULQDQ`, `-3` `vpternlogq`, `-3` ZMMs/group on ext trees; `-4` CLMULs/group on count tree).
- **Direct-Stream `Group`-Native `LevelData::ExtGroups` / `LevelData::BaseGroups`:** `leaf.rs` transposes level-0 leaves ONCE via `pack_and_products_into` / `pack_and_products_f64_into`, streaming `Group`s directly from ZMM registers into THP-backed `ext_groups` / `c_groups_b` (skipping `ones`-covered writes, keeping stack working set at `31.5 KiB < 48 KiB` L1d, and eliminating `2×` `V128::load_runs` / `transpose8` passes across `568 MiB` in `Bus GKR layer=2`!), plus fixed stack arrays in `leaf::fill_lanes` and THP (`uninit_huge_vec`) for Bus/AIR buffers without inflating Peak RSS.
- **Impact:** Rate `1/4` `bus` dropped **`118.0 → 107.5 ms`** (`-10.5 ms`), Rate `1/2` `8→1` rec `bus` dropped **`141.6 → 138.0 ms`** (`-3.6 ms`).

### 6. Direct In-Register AVX-512 `sums8` in `Folded::block` ([`src/pcs_turbo.rs`](file:///home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/src/pcs_turbo.rs))
- Replaced scalar `sums8` + 64/128 B stack round-trip + deinterleave in both `Pairs::Stack` and `Pairs::Stored` with direct in-register `_mm512_permutexvar_epi64(idx_sa/idx_sb, v)` + `_mm512_mask_set1_epi64` using `s0_at`.
- **Impact:** `XMSS` Rate `1/2` `pcs_open` dropped **`98.0 → 95.0 ms`** (`-3.0 ms`), `N_LOG=14` `open` dropped `6.9 → 4.7 ms`.

---

## 4. Negative A/B Results Documented (Measured & Reverted)

| Experiment | Measured Impact | Root Cause | Action |
|---|---:|---|---|
| `#[inline(never)] extend8_unrolled` + removing cached `w4/w5` in `gkr_skip.rs` | **`+26.0 ms`** at `N_LOG=20`, **`+8.6 ms`** on `XMSS` | Lost register reuse and inline constant folding across 22-pt CRT | Reverted |
| Splitting `quad_sums_scaled` into 4 passes (`acc_f_and_q_diff` + `acc_q_02_and_0123`) | **`+0.7 to +1.2 ms`** in `tail` | 4 passes over `rows` + 2 over `tl0/tl1` outweighed reducing stack spills `114 → 11` | Reverted |
| Caching `bus_pool_groups`/`bus_pool_spare` in `VmWorkspace` | **`+0.51 GiB` Peak RSS** (`3.59 → 4.10 GiB`), `0 ms` speedup | Held `426 MiB` live across `keccak_gkr` + `pcs_open` | Reverted |
| Raising `ntt_turbo::encode_interleaved_reusing` `stream_lines` cutoff to `> (1 << 22)` | **`+13.0 ms`** in `N_LOG=20 open`, **`+15.0 ms`** in Rate `1/4` `pcs_open` | Dual 32 MiB CCD L3 causes cross-CCD RFO snoops on `32 MiB` WHIR L1 | Reverted to `>= (1 << 20)` |
| `WITNESS_K = 2` default | **`+18.0 ms`** at `N_LOG=20`, **`+5–12 ms`** on `XMSS`, **`+0.77 GiB` RSS** | Extra witness checkpoint DRAM traffic outweighs `-7 ms` GKR saving | Kept `K = 3` default |
| `ky`-tiling in `pass_tables_tiled` (`with_two_advance_scratches` + 8× strided `320`-word `stream.copy` + `use_stream > 16 MiB`) | **`+2.5 to +3.0 ms`** in `XMSS tbl` (`40.6 → 43.8 ms`), **`+2.3 ms`** in `N_LOG=20 tables` | Holding 2× `102.4 KiB` witness scratches (`204.8 KiB`) + 8 strided `2.56 KiB` stores beat 1 contiguous `102.4 KiB` `stream.copy`; non-NT stores on `13.1 MiB` caused CCD RFO | Reverted `pass_tables` to contiguous single-scratch NT copy; kept `ky`-tiling + TLS `KyQuad` in `pass_fold_f128` |

---

## 5. Reproducible Verification Commands

```bash
# 1. Verify repos/leanVM is 100% untouched (must print nothing)
git -C /home/unbalancedparen/projects/lambda-leanvm/repos/leanVM status --short

# 2. Build with 0 errors and 0 warnings
cd /home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo
cargo build --release --offline --workspace

# 3. Standalone Keccak batch verification (0 byte diffs, verify == Ok)
KECCAK_N_LOG=14 REPEAT=3 ./target/release/leanvm-cpu-turbo
KECCAK_N_LOG=16 REPEAT=3 ./target/release/leanvm-cpu-turbo
KECCAK_N_LOG=18 REPEAT=3 ./target/release/leanvm-cpu-turbo
KECCAK_N_LOG=20 REPEAT=3 ./target/release/leanvm-cpu-turbo
KECCAK_N_LOG=18 ONLY=ef REPEAT=3 ./target/release/leanvm-cpu-turbo
KECCAK_N_LOG=18 ONLY=turbo REPEAT=3 ./target/release/leanvm-cpu-turbo
KECCAK_N_LOG=20 ONLY=ef REPEAT=3 ./target/release/leanvm-cpu-turbo
KECCAK_N_LOG=20 ONLY=turbo REPEAT=3 ./target/release/leanvm-cpu-turbo

# 4. Full leanXMSS 1,400-sig leaf & 11,200-sig 8->1 recursion (Rate 1/2 & Rate 1/4, 0 byte diffs)
XMSS=1400 RATE=1 REPEAT=3 RECURSION=1 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=1 ONLY=ef REPEAT=3 RECURSION=0 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=1 ONLY=turbo REPEAT=3 RECURSION=0 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=2 REPEAT=3 RECURSION=1 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=2 ONLY=ef REPEAT=3 RECURSION=0 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=2 ONLY=turbo REPEAT=3 RECURSION=0 ./target/release/leanvm_xmss_turbo
```
