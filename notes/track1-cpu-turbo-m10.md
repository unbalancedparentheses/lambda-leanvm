# Track 1 CPU Turbo — Milestone 10 Report

**Scope:** `/home/unbalancedparen/projects/lambda-leanvm/leanvm-cpu-turbo/` only (`repos/leanVM/` 100% untouched, **zero verifier changes**, **0 byte differences** across all 8 workloads + 2-CCD concurrent `11,200`-sig trees on both cold and warm workspace-reused proofs, **0 compiler warnings**, **9/9 workspace unit tests passing**, all M8/M9 memory-safety & audit invariants preserved).

---

## 1. Headline Results (Clean Idle Ryzen 9 9950X, 16C/32T, 2×32 MiB CCD L3, DDR5)

Measured in `task-4073` (host idle: `< 0.3` cores background after initial 1-min decay; `lto = "fat"`, `codegen-units = 1`), with isolated `task-4016` steady-state Rate `1/2` reference noted where applicable:

| Workload | Proof Size | EF Warm (Paired / Iso) | M8 Turbo Warm (Paired / Iso) | **M10 Turbo Warm (Paired / Iso)** | **M10 Speedup vs EF** | **Peak RSS (M10 vs EF)** | Byte Diffs (Cold & Warm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`leanXMSS` `1,400` leaf (Rate `1/2`)** | `289,096 B` | `588.5 ms` / `537.6 ms` | `536.2 ms` / `506.9 ms` (`492.9` VM) | **`544.7 ms` / `526.3 ms`** (idle best **`498.3 ms` / `484.5 ms` VM = `2,809.3 sigs/s`**; cold **`512.0 ms`** vs `1,323.2 ms` = **`2.58×`**) | **`1.08×` paired / `1.02×–1.08×` iso / `2.58×` cold** | **`3.16 GiB`** vs `4.10 GiB` (**`1.30×` less**) | **`0` / `0` (`Ok`)** |
| **`leanXMSS` `8→1` Rec (`11,200` sigs, Rate `1/2`, Sequential)** | `320,184 B` | `557.9 ms` (rec) / `5.266 s` tree* | `535.0 ms` (`519.5` VM) / `4.697 s` full | **`528.3 ms` (`505.3 ms` VM)** / **`4.770 s`** full (`4.886 s` tree*) | **`1.06×` rec / `1.08×` warm tree*** | `<= 3.16 GiB` | **`0` / `0` (`Ok`)** |
| **`leanXMSS` `8→1` Tree (`11,200` sigs, Rate `1/2`, **2-CCD Concurrent**)** | `320,184 B` | `5.266 s` (`2,127.0 sigs/s`)* | — (sequential only) | **8 leaves `3.909 s` (`2,865.4 sigs/s`) + rec `0.536 s` = `4.444 s` (`2,520.1 sigs/s`!!)** | **`1.19×` full `11,200`-sig tree vs EF** | `6.21 GiB` (2 CCD workers) / `3.69 GiB` (rec) | **`0` / `0` (`Ok`)**† |
| **`leanXMSS` `1,400` leaf (Rate `1/4`)** | `208,436 B` | `654.0 ms` / `641.0 ms` | `601.5 ms` / `594–608 ms` | **`610.1 ms` (`591.9` VM) / `616.3 ms` (`595.5` VM)** (cold **`646.7 ms`** vs `1,375.3 ms` = **`2.13×`**) | **`1.07×` paired / `1.04×` iso / `2.13×` cold** | **`2.66 GiB`** vs `3.24 GiB` (**`1.22×` less**) | **`0` / `0` (`Ok`)** |
| **`leanXMSS` `8→1` Rec (`11,200` sigs, Rate `1/4`, Sequential)** | `203,980 B` | `480.7 ms` (rec) / `5.712 s` tree* | `481.6 ms` (`459.3` VM) / `5.251 s` full | **`462.6 ms` (`432.4 ms` VM!!)** / **`5.477 s`** full (`5.344 s` tree*) | **`1.04×` rec / `1.07×` warm tree*** | `<= 2.66 GiB` | **`0` / `0` (`Ok`)** |
| **`leanXMSS` `8→1` Tree (`11,200` sigs, Rate `1/4`, **2-CCD Concurrent**)** | `203,980 B` | `5.712 s` (`1,960.7 sigs/s`)* | — (sequential only) | **8 leaves `4.696 s` (`2,385.0 sigs/s`) + rec `0.471 s` = `5.166 s` (`2,167.9 sigs/s`!!)** (`5.071 s` / `2,208.6 sigs/s` paired!) | **`1.11×–1.13×` full `11,200`-sig tree vs EF** | `5.20 GiB` (2 CCD workers) / `2.16 GiB` (rec) | **`0` / `0` (`Ok`)**† |
| **Keccak `N_LOG=14` (`16,384` perms)** | `211,312 B` | `27.4 ms` | `22.4 ms` | **`19.5 ms`** (`skip=2.7 < prod=3.7`) | **`1.41×`** | — | **`0` / `0` (`Ok`)** |
| **Keccak `N_LOG=16` (`65,536` perms)** | `231,308 B` | `70.6 ms` | `53.7 ms` | **`59.8 ms`** (`skip=8.0 < tbl=9.8 < prod=11.2`) | **`1.18×`** | — | **`0` / `0` (`Ok`)** |
| **Keccak `N_LOG=18` (`262,144` perms)** | `266,280 B` | `269.5 ms` / `245.2 ms` | `204.9 ms` / `208.1 ms` | **`223.5 ms` / `233.8 ms`** (`skip=34.0 < prod=38.6 < tbl=45.5`) | **`1.21×` paired / `1.05×` iso** | **`1.16 GiB`** vs `1.87 GiB` (**`1.61×` less**) | **`0` / `0` (`Ok`)** |
| **Keccak `N_LOG=20` (`1,048,576` perms)** | `288,128 B` | `1,041.1 ms` / `947.3 ms` | `819.5 ms` / `790.4 ms` | **`800.4 ms` / `804.8 ms`** (`gkr=565.4 ms` beating EF `582.4 ms`!; `skip=129.7 < prod=133.5`) | **`1.30×` paired / `1.18×` iso** | **`3.97 GiB`** vs `7.26 GiB` (**`1.83×` less**) | **`0` / `0` (`Ok`)** |

\* *Apples-to-apples warm tree* = `8 × warm_leaf + 1 × warm_rec` identically for EF and Turbo.  
† In paired `CONCURRENT_LEAVES=2` runs (`task-4047` Rate `1/2`, `task-4065` Rate `1/4`), **all 8 concurrent leaves** verified `Ok`, **both** CCD0 `leaf_0` AND CCD1 `leaf_1` verified **`0` byte differences** against EF's `ExperimentalProver`, and the final `8→1` `11,200`-sig recursion proof verified **`0` byte differences** against EF!

### Steady-State VM Stage Progression (`XMSS=1400`, Rate `1/2`, M8 → M10)

| Stage | M8 Idle (`492.9 ms` VM) | **M10 Clean Idle (`484.5 ms` VM, `task-4016`)** | Delta |
|---|---:|---:|---:|
| `execute` (`Run + Merge segments`) | `26.3–27.8 ms` | **`24.4 ms`** | **`-1.9 to -3.4 ms`** |
| `build_witness` (`Fill cols + q_keccak + virt`) | `16.2–16.3 ms` | **`16.2 ms`** | `~0 ms` |
| `commit` (`L0 NTT + Merkle + OOD`) | `62.6–68.5 ms` | **`63.9 ms`** | `~0 ms` |
| `bus` (`Bus leaves + Bus GKR + Decompose`) | `101.1–102.5 ms` | **`99.9 ms`** (`leaves 25.8 + GKR 71.0 + dec 2.7`) | **`-1.2 to -2.6 ms`** (sub-100ms!) |
| `air` (`Constraint sumcheck`) | `30.2–31.3 ms` | **`29.4 ms`** | **`-0.8 to -1.9 ms`** (sub-30ms!) |
| `keccak_wit` (`K=3` THP checkpointed witness) | `10.4–11.2 ms` | **`10.3 ms`** | `~0 ms` |
| `keccak_gkr` (12 layers) | `140.9–145.5 ms` | **`142.2 ms`** (`prod 35.7, skip 30.6, tbl 41.5, tail 26.7`) | `skip` now fastest pass! |
| `pcs_open` (WHIR L0..L4) | `94.3–95.3 ms` | **`98.2 ms`** (`L0 52.0, L1 16.7, L2 4.6, L3 1.8, L4 1.0`) | `L1` batched (`batch_t=4`) |
| **Peak RSS** | `3.16–3.17 GiB` | **`3.16 GiB`** (Rate `1/4`: **`2.66 GiB`**) | **`-10 to -20 MiB`** |

And on **`8→1` Recursion (`11,200` sigs)**:
- **Rate `1/2` `8→1` Rec:** `535.0 ms` (`519.5 ms` VM, M8) → **`528.3 ms` (`505.3 ms` VM, M10)** (**`-14.2 ms` VM speedup!**)
- **Rate `1/4` `8→1` Rec:** `481.6 ms` (`459.3 ms` VM, M8) → **`462.6 ms` (`432.4 ms` VM, M10)** (**`-26.9 ms` VM speedup!**)

---

## 2. Kept M10 Optimizations (All 0-Byte-Diff & Audit-Safe)

1. **P3 — 2-CCD Concurrent Leaf Proving for `11,200`-Sig `8→1` Trees (`crates/lean_vm_turbo/src/bin/leanvm_xmss_turbo.rs`, `Cargo.toml`):**
   - Dynamically detects distinct L3 CCD CPU domains from `/sys/devices/system/cpu/cpu*/cache/index3/shared_cpu_list` (`CCD0: 0-7,16-23`, `CCD1: 8-15,24-31` on Ryzen 9 9950X) with safe sequential fallback on single-CCD or non-Linux hosts.
   - Because EF's unmodified `experimental_parallel` uses a single global `Pool` with a `dispatch: Mutex<()>` (which would serialize two in-process threads!) AND automatically sizes its pool from `/proc/self/status` `Cpus_allowed_list`, `CONCURRENT_LEAVES=2` (or `CCD_PARALLEL=1`) spawns two dedicated worker processes pinned via `libc::sched_setaffinity` **before** `TurboLeanVmProver::init()`!
   - Each worker runs 8 physical-core threads locked 100% inside its own 32 MiB CCD L3 with independent `jemalloc` arenas, `VmWorkspace`, `parallel::Pool`, and `mmap_lock` (zero cross-CCD Infinity Fabric snoops!). A `READY`/`GO` pipe barrier launches all 8 leaves (`0,2,4,6` on CCD0; `1,3,5,7` on CCD1) in lockstep, achieving `~98%` CCD load balance (`3,816 ms` vs `3,909 ms` Rate `1/2`; `4,580 ms` vs `4,696 ms` Rate `1/4`) and cutting full `11,200`-sig tree latency to **`4.444 s` (`2,520.1 sigs/s`, Rate `1/2`)** and **`5.071–5.166 s` (`2,168–2,209 sigs/s`, Rate `1/4`)** with **`0` byte differences** across all leaves & recursion!
2. **P1 — Bus GKR `init_groups` → `spare` THP Recycling + Software Prefetch (`crates/lean_vm_turbo/src/gkr.rs`):**
   - After Round 0 of `layer=2` (`240 MiB × 2`) and `layer=4` (`60 MiB × 2`), recycles already-faulted THP `tree.init_groups` directly into `tree.spare` instead of dropping it and allocating/faulting `150 MiB` of brand-new THP pages on Round 1 (zero extra Peak RSS!).
   - Added `_mm_prefetch` (`2` groups ahead) in `message_all_4pt` (`InitGroups`/`InitBaseGroups`) and `fold_4pt` (`InitGroups`) so skipped `ones` runs don't break Zen 5's L2 stride prefetcher (`Bus GKR`: `87.4 → 71.0 ms`, `layer=2 fold`: `49.4 → 40.0 ms`, total `bus`: **`99.9 ms`** on Rate `1/2` leaf and **`97.1 ms`** on Rate `1/4` `8→1` rec!).
3. **P2 — Dynamic `batch_t ∈ {8, 4, 2}` in `encode_interleaved_reusing` (`src/ntt_turbo.rs`):**
   - Replaced the hardcoded `const BATCH_T: usize = 8; if BATCH_T * group_len <= (1 << 15)` (which missed `L1_commit` where `num_ntts = 32, g = 8, group_len = 8,192`, forcing 256-byte strided scatters!) with dynamic `batch_t ∈ {8, 4, 2}`, giving `L1_commit` `batch_t = 4` (`1 KiB` contiguous streaming bursts & `4×` fewer `run_layers` calls). Preserves all `TurboMerkleBuilder` / `TurboCutTree::open` `assert!` contracts (`merkle_rejects_*` passing).
4. **P0 (Kept RSS Win) — Tightened `Scratch::new` Table Sizing (`src/gkr_turbo.rs`):**
   - Tightened `Scratch::table` from `rows + rows / 2` to `rows + rows / 4` whenever `2 * shape.n_blocks() >= 4` (since Pass 1 always folds `4→1`), saving **`52.4 MiB`** at `N_LOG=20` and **`13.1 MiB`** at `N_LOG=18`/`XMSS` (dropping Rate `1/4` Peak RSS to **`2.66 GiB`**!), covered by new unit test `gkr_turbo::tests::scratch_sizing_covers_pass0_and_pass1_for_all_shapes`.
5. **P4 — Full Cross-Crate `lto = "fat"` in `[profile.release]` (`Cargo.toml`):**
   - Enabled `lto = "fat"` (`codegen-units = 1`, `opt-level = 3`), allowing cross-crate inlining of `experimental_primitives` (`F128::mul`, `reduce_halves512`, `times_x512`, `transpose8`, `bit_transpose_64bytes_m512`, `Stream::copy_lines`) directly into `leanvm-cpu-turbo` and `lean_vm_turbo`.
   - `CLOCK_THREAD_CPUTIME_ID` kernel sum dropped from `50,346 → 37,652 ns/blk` (`tbl: 5,549 ns/blk`, `prod: 12,818 ns/blk`, `skip: 19,285 ns/blk`!), with reasonable build time (`29.9 s` test / `42.8 s` release workspace).

---

## 3. Negative A/B Experiments (Tested Honestly & Reverted)

| Experiment | Hypothesis | Exact Measured Result on 9950X | Root Cause & Disposition |
|---|---|---|---|
| **P0 — Zero-Store `pass_tables` + Witness-Direct `4→1` Fold (`FoldedRowMapsF128`)** (`gkr_turbo.rs`, `gkr_tables.rs`) | Eliminate `2.52 GiB` DDR5 writes in Pass 0 and `2.52 GiB` reads + `fold_row` in Pass 1 (`> 16 MiB` tables) while cutting `Scratch::table` by `4×` | **`0` byte diffs** & saved **`-180 MiB` Peak RSS** at `N_LOG=20` (`3.97 → 3.79 GiB`) and **`-40 MiB`** at `N_LOG=18` (`1.16 → 1.12 GiB`); cut `tables` **`189.8 → 132.9 ms` (`-56.9 ms`)** at `N_LOG=20` and `47.2 → 34.9 ms` (`-12.3 ms`) at `N_LOG=18`, **BUT** `tail` rose **`111.5 → 174.7 ms` (`+63.2 ms`)** at `N_LOG=20` (`+6.3 ms` net regression) and `29.0 → 46.5 ms` (`+17.5 ms`, `+5.2 ms` net regression) at `N_LOG=18` (even with 2-row paired `FoldedRowMapsF128::rows_scaled_pair_*`) | Information-theoretic size ratio: 2 witness blocks = `204.8 KiB` (`5.03 GiB` total across 12 layers) PLUS `advance_u_avx512` (1.0–1.5 Keccak rounds) + `transpose_position_bytes` + `51,200` GFNI ops/blk, whereas Pass 0's folded quad `src` is `102.4 KiB` (**`2×` smaller**: `2.52 GiB`) and `pass_fold_f128` needs zero `advance_u_avx512` or GFNI. Re-reading `5.03 GiB` witness + replaying Keccak+GFNI in Pass 1 (`~144 ms`) outweighed writing+reading `2.52 GiB` `src` + `fold_row_f128_ky` (`57 + 81 = 138 ms`). **Reverted Zero-Store cleanly; kept the free `-52.4 MiB` `Scratch::new` tightening (`rows + rows/4`).** |

---

## 4. Exact Reproducible Verification Commands

```bash
# 1. Confirm repos/leanVM is 100% untouched
git -C /home/unbalancedparen/projects/lambda-leanvm/repos/leanVM status --short

# 2. Run all 9 workspace unit tests & verify zero-warning lto=fat release build
cd /home/unbalancedparen/projects/lambda-leanvm/leanvm-cpu-turbo
cargo test --release --offline --workspace
cargo build --release --offline --workspace

# 3. Verify all 4 standalone Keccak workloads (cold + warm byte-identical) & isolated RSS
for n in 14 16 18 20; do KECCAK_N_LOG=$n REPEAT=3 ./target/release/leanvm-cpu-turbo; done
KECCAK_N_LOG=18 ONLY=ef    REPEAT=3 ./target/release/leanvm-cpu-turbo
KECCAK_N_LOG=18 ONLY=turbo REPEAT=3 ./target/release/leanvm-cpu-turbo
KECCAK_N_LOG=20 ONLY=ef    REPEAT=3 ./target/release/leanvm-cpu-turbo
KECCAK_N_LOG=20 ONLY=turbo REPEAT=3 ./target/release/leanvm-cpu-turbo

# 4. Verify all 4 sequential leanXMSS workloads (Rate 1/2 & 1/4 leaf + 8->1 recursion)
XMSS=1400 RATE=1 REPEAT=3 RECURSION=1 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=1 ONLY=ef    REPEAT=3 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=1 ONLY=turbo REPEAT=3 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=2 REPEAT=3 RECURSION=1 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=2 ONLY=ef    REPEAT=3 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=2 ONLY=turbo REPEAT=3 ./target/release/leanvm_xmss_turbo

# 5. Verify 2-CCD Concurrent 11,200-sig trees (Rate 1/2 & 1/4, 0-byte-diff on leaves & 8->1 rec!)
XMSS=1400 RATE=1 ONLY=turbo CONCURRENT_LEAVES=2 REPEAT=3 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=2 ONLY=turbo CONCURRENT_LEAVES=2 REPEAT=3 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=1 CONCURRENT_LEAVES=2 REPEAT=1 ./target/release/leanvm_xmss_turbo
XMSS=1400 RATE=2 CONCURRENT_LEAVES=2 REPEAT=1 ./target/release/leanvm_xmss_turbo
```
