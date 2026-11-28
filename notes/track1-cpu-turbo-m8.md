# Track 1 CPU Turbo — Milestone 8 Report

**Scope:** `/home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/` only (`repos/leanVM/` 100% untouched, **zero verifier changes**, **0 byte differences** across all 8 workloads on both cold and warm workspace-reused proofs, **0 compiler warnings**, **8/8 workspace unit tests passing**).

---

## 1. Headline Results (Ryzen 9 9950X, 16C/32T, DDR5)

| Workload | Proof Size | EF Warm (Paired / Iso) | M7 Turbo Warm (Paired / Iso) | **M8 Turbo Warm (Paired / Iso)** | **M8 Speedup vs EF** | **Peak RSS (M8 vs EF)** | Byte Diffs (Cold & Warm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`leanXMSS` `1,400` leaf (Rate `1/2`)** | `289,096 B` | `623.5 ms` / `538.6 ms` | `511.3 ms` / `513.4 ms` (`495.1` VM) | **`536.2 ms` / `506.9 ms`** (`492.9` VM; idle best `496.7 ms` / `487.7` VM = **`2,818.7 sigs/s`**) | **`1.16×` paired / `1.06×–1.08×` iso** | **`3.16–3.17 GiB`** vs `4.10 GiB` (**`1.29×` less**) | **`0` / `0` (`Ok`)** |
| **`leanXMSS` `8→1` Rec (`11,200` sigs, Rate `1/2`)** | `320,184 B` | `555.7 ms` (rec) / `5.544 s` tree* | `529.1 ms` (rec) / `4.632 s` full | **`535.0 ms` (`519.5` VM)** / **`4.697 s`** full (`4.824 s` apples-to-apples*) | **`1.04×` rec / `1.15×` warm tree*** | `<= 3.2 GiB` | **`0` / `0` (`Ok`)** |
| **`leanXMSS` `1,400` leaf (Rate `1/4`)** | `208,436 B` | `623.9 ms` / `668.4–697.4 ms`† | `599.7 ms` / `610.8 ms` | **`601.5 ms` (`586.9` VM)** / **`594.0–608.2 ms`** clean idle (`635.4 ms`†) | **`1.04×` paired / `1.05×–1.10×` iso** | **`2.67–2.68 GiB`** vs `3.25–3.26 GiB` (**`1.22×` less**) | **`0` / `0` (`Ok`)** |
| **`leanXMSS` `8→1` Rec (`11,200` sigs, Rate `1/4`)** | `203,980 B` | `478.9 ms` (rec) / `5.470 s` tree* | `484.3 ms` (rec) / `5.324 s` full | **`481.6 ms` (`459.3` VM)** / **`5.251 s`** full (`5.294 s` apples-to-apples*) | **`0.99×` rec / `1.03×` warm tree*** | `<= 2.7 GiB` | **`0` / `0` (`Ok`)** |
| **Keccak `N_LOG=14` (`16,384` perms)** | `211,312 B` | `32.8 ms` | `23.1 ms` | **`22.4 ms`** (`1.46×`) | **`1.46×`** | — | **`0` / `0` (`Ok`)** |
| **Keccak `N_LOG=16` (`65,536` perms)** | `231,308 B` | `73.9 ms` | `56.9 ms` | **`53.7 ms`** (`1.38×`) | **`1.38×`** | — | **`0` / `0` (`Ok`)** |
| **Keccak `N_LOG=18` (`262,144` perms)** | `266,280 B` | `263.5 ms` / `254.1 ms` | `207.2 ms` / `209.6 ms` | **`204.9 ms` / `208.1 ms`** | **`1.29×` paired / `1.22×` iso** | **`1.16 GiB`** vs `1.87 GiB` (**`1.61×` less**) | **`0` / `0` (`Ok`)** |
| **Keccak `N_LOG=20` (`1,048,576` perms)** | `288,128 B` | `1,245.2 ms` / `963.2 ms` | `779.4 ms` / `784.1 ms` | **`819.5 ms` / `790.4 ms`** (`1.327M perms/s`) | **`1.52×` paired / `1.22×` iso** | **`3.97 GiB`** vs `7.26 GiB` (**`1.83×` less**) | **`0` / `0` (`Ok`)** |

\* *Apples-to-apples warm tree* computes `8 × warm_leaf + 1 × warm_rec` identically for both EF and Turbo (`leanvm_xmss_turbo.rs` now reports both the 8-measured-leaves total and the apples-to-apples EF vs Turbo comparison).  
† During the final Rate `1/4` isolated run, a background `brave` process briefly used ~73% of 1 core (`EF-ONLY 697.4 ms` vs `TURBO-ONLY 635.4 ms`, `1.10×`, `613.7 ms` VM); clean idle Rate `1/4` `TURBO-ONLY` measured `594.0–608.2 ms` (`593.7–598.1 ms` VM) immediately prior.

### Steady-State VM Stage Breakdown (`XMSS=1400`, Rate `1/2`, M7 → M8)

| Stage | M7 Idle (`495.1 ms` VM) | **M8 Idle (`487.7–492.9 ms` VM)** | Delta |
|---|---:|---:|---:|
| `execute` (`Run + Merge segments`) | `32.9 ms` | **`26.3–27.8 ms`** | **`-5.1 to -6.6 ms`** |
| `build_witness` (`Fill cols + q_keccak + virt`) | `17.9 ms` | **`16.2–16.3 ms`** | **`-1.7 ms`** |
| `commit` (`L0 NTT + Merkle + OOD`) | `65.3 ms` | **`62.6–68.5 ms`** | `-2.7 to +3.2 ms` |
| `bus` (`Bus leaves + Bus GKR + Decompose`) | `102.3 ms` | **`101.1–102.5 ms`** | `-1.2 to +0.2 ms` |
| `air` (`Constraint sumcheck`) | `31.2 ms` | **`30.2–31.3 ms`** | `-1.0 to +0.1 ms` |
| `keccak_wit` (`K=3` THP checkpointed witness) | `10.6 ms` | **`10.4–11.2 ms`** | `~0 ms` |
| `keccak_gkr` (12 layers) | `138.8 ms` | **`140.9–145.5 ms`** (`135.6 ms` Rate `1/4`) | `~0 ms` |
| `pcs_open` (WHIR L0..L4) | `95.9 ms` | **`94.3–95.3 ms`** | **`-0.6 to -1.6 ms`** |
| **Peak RSS** | `3.23 GiB` | **`3.16–3.17 GiB`** | **`-70 MiB`** |

---

## 2. Audit Remediation Checklist (`gpt-6.2-astra` Independent Review)

All 7 findings from the adversarial `gpt-6.2-astra` audit of M7 (`0dc16b8`) were fixed with **zero speed regression** and covered by new regression unit tests:

| # | Audit Finding | Files Modified | Concrete Fix | Verification / Unit Test |
|---|---|---|---|---|
| **1** | `leaf.rs` `assume_init_vec` UB on unwritten trailing `Group` / `BaseGroup` slots when `live < len` | `crates/lean_vm_turbo/src/leaf.rs`, `crates/lean_vm_turbo/src/gkr.rs` | Exported `ones_group()` & `ones_base_group()` from `gkr.rs`; explicitly initialize every trailing padded group (`if live < len`) in both `ExtGroups` and `BaseGroups` (and `fours` groups) to multiplicative identity `1` before `assume_init_vec`. | Verified across all `XMSS=1400` + `8→1` recursion runs (`0` byte diffs) + `cargo test`. |
| **2** | `TurboMerkleBuilder` missing contract validation on non-power-of-two / partial / mixed-size `absorb` calls and `open` bounds | `src/ntt_turbo.rs` | Hardened `TurboMerkleBuilder::new`, `Progress::claim`, `absorb`, and `TurboCutTree::open` with explicit `assert!` checks for power-of-two `num_leaves`, `row_words <= leaf_words`, alignment, uniform power-of-two block size (`OnceLock<usize>`), cut-size floor, disjoint complete coverage, and `group_rows.len() >= n * row_words`. | `ntt_turbo::tests::merkle_rejects_partial_non_power_of_two_absorb`, `ntt_turbo::tests::merkle_rejects_mixed_block_sizes` (both `#[should_panic]`, passing). |
| **3** | 64-byte alignment UB in `chi_iota_and_theta_c_avx512` (`from_raw_parts::<__m512i>`) and `cast_slice::<F64, Line>` panics in `ntt_turbo.rs` | `src/witness_turbo.rs`, `src/ntt_turbo.rs` | Changed `chi_iota_and_theta_c_avx512` to accept `&[u64]` and use `_mm512_loadu_si512`; added alignment-checked `stream_line_f64` in `src/ntt_turbo.rs` checking `(dst as usize).is_multiple_of(64)` and removed all 4 `cast_slice::<F64, Line>` calls. | Verified `0` remaining `cast_slice::<F64, Line>` and `0` regression on `N_LOG=20` & `XMSS`. |
| **4** | Missing upfront dimension / bounds checks before `unsafe` pointer arithmetic in GKR & witness kernels | `src/gkr_products.rs`, `src/gkr_tables.rs`, `src/witness_turbo.rs` | Added explicit upfront `assert!` bounds checks in `ProductSumsTurbo::block_sums_acc`, `RoundF128::quad_sums`, `fold_row_f128_ky`, `TurboWitness::layer_into`, `generate_reusing`, `block_lanes_avx512`, `block_lanes_and_outputs_avx512`, `emit_block_lanes_avx512`, and `emit_block_lanes_and_outputs_avx512`. | Verified `cargo test` & all 8 workloads. |
| **5** | Dead code `ThpU64Pool` in `huge.rs`, missing `encode_*` divisibility asserts, and `ood_sample_turbo` dropping partial trailing rows `< 1024` words | `src/huge.rs`, `src/ntt_turbo.rs`, `src/pcs_turbo.rs` | Deleted unused `ThpU64Pool` (`-88` LOC); added power-of-two/divisibility asserts in `encode_lane_major_reusing`, `encode_interleaved_reusing`, and `TurboCodeword::Nothing`; fixed `ood_sample_turbo` to evaluate partial trailing rows (`rem < 1024`) via `dot_base`. | `pcs_turbo::tests::ood_sample_handles_partial_row_below_1024` (passing). |
| **6** | Bus GKR `r == 0` scalar fallback hardcoded `Q(0) = F128::ZERO` and `ensure_ext_values()` failed to unpack `ExtGroups`/`BaseGroups` | `crates/lean_vm_turbo/src/gkr.rs`, `crates/lean_vm_turbo/src/leaf.rs` | Updated `ensure_ext_values()` to unpack all non-`Ext` variants (`ExtGroups`, `BaseGroups`, `Base`); fixed `quartic_summand`, `SplitEq::sum5`, `round_message_scalar`, and `fold_and_message_scalar` to evaluate exact `Q(0)` including skipped `ones` ranges and tail padding `eq` mass. Added `#[cfg(test)] BusForm::eval` so EF's `tables::tests` compile and run. | `gkr::tests::bus_gkr_zero_and_one_coordinate_scalar_fallback` (tests `r == 0` and `r == 1` across `ExtGroups` & `BaseGroups` against exact reference `mle_eval_f128`, passing). |
| **7** | Warm workspace-reused proofs were not verified / byte-compared; tree report lacked apples-to-apples EF vs Turbo line; stale comments | `src/main.rs`, `crates/lean_vm_turbo/src/bin/leanvm_xmss_turbo.rs`, `src/gkr_skip.rs`, `crates/lean_vm_turbo/src/lib.rs` | Added verification + 0-byte-diff assertion on the **final warm workspace-reused proof** (outside timed windows) in both binaries; added apples-to-apples EF vs Turbo `11,200`-sig warm tree summary; fixed comment `127+23+23=173<176` in `gkr_skip.rs:25` and `lib.rs`. | Verified `[PASS] ... 0 byte differences!` on both cold AND warm proofs in every workload. |

---

## 3. Kept M8 Optimizations

1. **Zero-Copy Segment Keccak Transfer + Fused Merge (`crates/lean_vm_turbo/src/cpu/{segments.rs, trace.rs}`, `keccak.rs`):**
   - Added `Steps::take_steps(Vec<Vec<[u64; 25]>>)` to move ownership of all 32 per-segment Keccak input buffers directly into `Sink` (`[PROF merge] keccak: 4.19 ms → 0.00 ms`, eliminates `36 MiB` intermediate allocation, dropping Rate `1/2` Peak RSS from `3.23 → 3.16–3.17 GiB`).
   - Fused `fixups + bc` into a single parallel dispatch, parallelized `drop_outs` (`0.11 ms`), and split `RowSet::append` at the single `CHUNK` boundary for flat `*mut T` writes (`Merge segments`: `13.3–14.1 ms → 8.7–8.9 ms`; `exec`: `32.9 → 26.3–27.8 ms`).
2. **Fused 24-Round AVX-512 `KeccakTable` + `Blocks::place_with_outputs` (`src/witness_turbo.rs`, `crates/lean_vm_turbo/src/keccak.rs`, `cpu/layout.rs`):**
   - Replaced `KeccakTable::fill`'s ~180,000 scalar `keccak_f` calls and `13 × 180k` random memory reads with a fast `fill_keccak_non_output_columns` (`5.39 ms → 2.94 ms` warm; `14 ms → 7 ms` cold) plus `emit_block_lanes_and_outputs_avx512` that emits BOTH `q_keccak` (rounds 0 & 12) and all 25 virtual output lane columns `virt[0..25]` (round 24, including padding rows) in one L1/L2-hot 8-way AVX-512 pass (`build_w`: `17.9 → 16.2 ms` warm).
   - Cached monotonically-growing `g_powers(span)` table (`with_g_powers` in `layout.rs`, `0.00 ms` on every warm proof).
3. **L3-Resident Octet-by-Octet `TurboCodeword::Nothing` + Pruned Masked Radix-8/4 Butterflies + Prefetch (`src/ntt_turbo.rs`):**
   - Replaced `84 MiB` DRAM-spilling `built` buffer in Rate `1/4` query reconstruction with a `14 MiB` L3-hot octet-by-octet pass (`deep`: `2.60 → 1.44 ms`) and THP `uninit_huge_vec` on Rate `1/4` half-coset & L1 codewords.
   - Added `butterfly_fused_3layer_masked` and `butterfly_fused_2layer_masked` skipping dead sub-blocks' Layer `+1/+2` butterflies and dead stores during sparse query reconstruction (`rebuild`: `17.8 → 16.5 ms`), plus `_mm_prefetch` in `fill_stage_tiles`.
4. **L3-Aware NT Streaming Cutoff (`> 16 MiB`) in `pass_tables_tiled` (`src/gkr_turbo.rs`):**
   - Keeps `N_LOG=14` and `N_LOG=16` (`<= 16 MiB`) hot in L3 cache instead of flushing to DDR5 (`N_LOG=14`: `23.1 → 22.4 ms`, `1.46×`; `N_LOG=16`: `56.9 → 53.7 ms`, `1.38×`) while preserving non-temporal streaming on `N_LOG=18/20`.
5. **Pre-Transposed `fours` `Group`/`BaseGroup` Packing (`crates/lean_vm_turbo/src/leaf.rs`):**
   - Packs both level-0 `values` and level-2 `fours` into `Group`/`BaseGroup` layout in one pass (`bus`: `102.3 → 101.1 ms` on idle Rate `1/2`).

---

## 4. Negative A/B Experiments (Tested & Reverted)

| Experiment | Hypothesis | Measured Result on 9950X | Root Cause & Disposition |
|---|---|---|---|
| **`ky`-tiled `pass_tables_tiled` + `use_stream > 64 MiB`** (`gkr_tables.rs`, `gkr_turbo.rs`) | Eliminate `102.4 KiB` L2 spill/reload in `RowMapsF128` and keep `52.4 MiB` `XMSS` tables in L3 | Regressed `XMSS tbl` **`41.1 → 58.7 ms` (`+17.6 ms`)** and `N_LOG=20 tables` **`176.2 → 179.1 ms` (`+2.9 ms`)** | Zen 5 has **2×32 MiB CCD L3** (not unified 64 MiB): disabling NT stores on `52.4 MiB` caused cross-CCD RFO traffic (`2×` DRAM bandwidth + snoops), and 8 non-contiguous `2.56 KiB` NT streams broke WC buffers. **Reverted `ky`-tiling; kept contiguous `102.4 KiB` NT copy with `> 16 MiB` cutoff.** |
| **L3-hot coset-batch `InterleavedNothing` for WHIR L1** (`ntt_turbo.rs`) | Avoid keeping `256–512 MiB` L1 codeword in RAM and cut Peak RSS | Regressed `L1_commit` **`16.66 → 26.72 ms` (`+10 ms`)** on Rate `1/2` and **`32.22 → 49.31 ms` (`+17 ms`)** on Rate `1/4` (despite `-160 MiB` RSS on `N_LOG=20`) | Re-reading `16 MiB` `msg` 8–16× + 16–32 Rayon barriers + RFO on `32 MiB` coset chunks dominated L1 latency. **Reverted cleanly.** |
| **`WITNESS_K=1` / `K=2` sweep on `XMSS`** | Trade extra witness RAM to skip L2 `advance_u_avx512` | `K=1` added **`+18 ms`** to `keccak_wit` and **`+740 MiB`** Peak RSS with **0 ms** GKR speedup | `advance_u_avx512` runs 100% inside per-core 1 MiB L2 (`< 3 ms` total across all 12 layers); `K=3` (`XMSS`) and `K=4` (`N_LOG=20`) remain Pareto-optimal. |

---

## 5. Exact Reproducible Verification Commands

```bash
# 1. Confirm repos/leanVM is 100% untouched
git -C /home/unbalancedparen/projects/lambda-leanvm/repos/leanVM status --short

# 2. Run all workspace unit tests & verify zero-warning release build
cd /home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo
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
