# Track 1 CPU Turbo — Milestone 13: Zero-Write PCS Round 1 (`Pairs::FoldedStack`), Planar `F128` WHIR L0, Unreduced Bilinear `4→1` Bus Fold, VBMI `vpermb` Keccak Staging & Zero-Spill In-Place 8-Way Keccak-f[1600] (`454.1 ms` / `3,083 sigs/s` Leaf, `4.121 s` Seq & `4.013 s` 2-CCD Rate `1/2` Tree, `4.674 s` Rate `1/4` Tree, `3.02 GiB` RAM, `0` Byte Diffs!)

**Date:** 2026-11-28  
**Hardware:** AMD Ryzen 9 9950X (16C / 32T Zen 5, AVX-512 + `GFNI` + `VPCLMULQDQ` + `VBMI`, dual 32 MiB CCD L3, 123 GiB DDR5), **CPU-only**.  
**Invariants:**
- **`repos/leanVM/` is 100% untouched** (`git -C repos/leanVM status --short` empty; zero verifier or protocol changes).
- **`0` compiler warnings** across both native AVX-512 (`cargo test --release --offline --workspace`: **`10/10` PASS**) and portable non-AVX-512 (`RUSTFLAGS="-C target-cpu=x86-64-v3"`: **`5/5` PASS**).
- **`0` byte differences** verified against EF's unmodified `ExperimentalProver` and `aggregation::verify` on every leaf (`289,096 B` Rate `1/2`, `208,436 B` Rate `1/4`) and `8→1` recursion proof (`320,184 B` Rate `1/2`, `203,980 B` Rate `1/4`), across both Standard (`lto = "fat"`) and PGO (`scripts/build_pgo.sh`) builds.

---

## 1. Headline Warm-vs-Warm `leanXMSS` Results (EF vs. M13)

| Workload (Warm vs. Warm, `0` Byte Diffs) | EF `leanVM` (Warm) | **M13 Standard (`lto=fat`)** | **M13 PGO (`build_pgo.sh`)** | Speedup vs EF | Peak RSS (`EF → M13`) |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **`11,200`-sig `8→1` Tree — Rate `1/2` (2-CCD)** | `5.119–5.263 s` (`2,128–2,188 /s`) | **`4.013 s` (`2,791 sigs/s`!)** (`3.528 s` 8 leaves + `485 ms` rec) | **`4.062 s` (`2,757 /s`)** *(under load 4.0)* | **`1.28×`–`1.30×` (`+603 to +663 /s`)** | **`6.03–6.04 GiB`** (2 workers, `-150 MiB` vs M12) / **`3.20 GiB`** rec (`-100 MiB`) |
| **`11,200`-sig `8→1` Tree — Rate `1/2` (Seq)** | `5.154–5.263 s` (`2,128–2,173 /s`) | **`4.148 s` warm / `4.245 s` full** (`2,638–2,700 /s`) | **`4.121 s` warm / `4.175 s` full** (**`2,682–2,718 /s`!**) | **`1.24×`–`1.28×` (`+527 to +590 /s`)** | **`3.02–3.04 GiB`** vs `4.09 GiB` (**`-26%` / `-1.06 GiB`!**) |
| **`1,400`-sig Leaf — Rate `1/2` (Paired Warm)** | `575.0–586.5 ms` (`2,387–2,435 /s`) | **`457.8 ms` (`3,058 /s`!, `448.0 ms` VM)** | **`454.1 ms` (`3,083 /s`!, `449.4 ms` VM)** | **`1.26×`–`1.29×`** | **`3.02–3.04 GiB`** vs `4.09 GiB` (**`-26%`!**) |
| **`11,200`-sig `8→1` Tree — Rate `1/4` (2-CCD `phys_only=1`)** | `5.401–5.431 s` (`2,062–2,074 /s`) | `4.825 s` (`2,321 /s`) | **`4.674 s` (`2,396 sigs/s`!)** *(NEW RECORD!)* | **`1.16×` (`+322 to +334 /s`)** | `6.14–6.15 GiB` (2 workers) / **`2.04 GiB`** rec |
| **`11,200`-sig `8→1` Tree — Rate `1/4` (Seq)** | `5.401 s` (`2,074 /s`) | **`4.970 s` full / `5.067 s` warm** (`2,211–2,254 /s`) | — | **`1.07×`–`1.09×`** | **`3.10 GiB`** vs `3.24 GiB` EF / `3.37 GiB` M12 (**`-270 MiB` vs M12!**) |

**Head-to-Head Back-to-Back A/B (M12 vs. M13 on identical host load, `CONCURRENT_LEAVES=2`, Rate `1/2`):**
- Pair A: M12 `4.349 s` (`2,575 sigs/s`, `6.18 GiB` / `3.30 GiB`) → **M13 `4.163 s` (`2,691 sigs/s`, `-186 ms` / `+4.5%`, `6.04 GiB` / `3.20 GiB`)**
- Pair B: M12 `4.144 s` (`2,703 sigs/s`, `6.19 GiB` / `3.30 GiB`) → **M13 `4.039 s` (`2,773 sigs/s`, `-105 ms` / `+2.6%`, `6.03 GiB` / `3.20 GiB`)**
- Clean idle M13 Std hit **`4.013 s` (`2,791 sigs/s`)** with CCD0 completing 4 leaves in **`3,426.6 ms`** (`3,269 sigs/s` effective leaf rate!).

---

## 2. Core Engineering Upgrades in M13

1. **Zero-Write PCS WHIR Level-0 Round 1 (`Pairs::FoldedStack`) & Planar `F128` L0 (`src/pcs_turbo.rs`):**
   - **Zero-Write Round 1 (`project_folded_stack`):** Eliminated allocating and streaming the `208–416 MiB` Round-1 `f, g` pair buffers to DDR5 DRAM completely. Round 1 projects `Pairs::Stack` directly inside L1d and hands `Pairs::FoldedStack { ch1, cx1 }` to Round 2, which fuses the `r1 + r2` folds directly from the compact `F64` `stack` (`200 MiB` leaf / `400 MiB` rec) inside thread-local L1d `R1Stage` buffers before releasing `stack`.
   - **Impact:** Slashed cold `L0` from **`80.8 → 45.2 ms` (`1.79×`)**, warm `r1` from **`16.3–17.1 → 7.9–8.8 ms` (`1.95×`)**, warm `L0` from **`54.0–56.8 → 44.3–47.6 ms`**, leaf `pcs_open` from **`89.7 → 81.2–81.8 ms`**, `8→1` rec `pcs_open` from **`107.1–110.9 → 95.7–96.6 ms`**, and cut Peak RSS by **`-90 to -100 MiB` (Rate `1/2` leaf & rec)** and **`-270 MiB` (Rate `1/4` sequential)**!
   - **64-Byte-Aligned Planar `(lo, hi)` `F128` `Pairs::Stored`:** Laid out each stored lane `i` as `[lo[0..len] | pad | hi[0..len] | pad]` (`stride = len.next_multiple_of(8)`) inside the existing `Vec<F128>` `PcsWorkspace` allocations (zero API or `pcs_portable.rs` workspace changes!), eliminating all `vpermi2q` limb deinterleave/re-interleave shuffles across `block_planar`, `mul_x_block_f128_planar` (`2 VPCLMULQDQ + 1 reduce_halves512 + 0 vpermi2q`), `dot_base_f128_planar_pair`, and `feed_rings` (zero `unpack_f128_limbs_avx512`).
2. **Shared 2-Row Paired `PackedEqTurbo` (`src/pcs_turbo.rs`, `src/pcs_portable.rs`, `crates/lean_vm_turbo/src/constraints.rs`, `src/gkr_turbo.rs`):**
   - Added `dot_base_f64_2rows` + `PackedEqTurbo` (loading `TurboWeights8` once per 2 consecutive rows with `vpternlogq(0x96)` accumulation, with matching portable fallback in `pcs_portable.rs`) across `ood_sample_turbo`, `Constraint evals`, and `output_claim_turbo`.
3. **Unreduced Bilinear `4→1` Bus GKR Fold (`crates/lean_vm_turbo/src/gkr.rs`):**
   - Replaced the 2-stage serial `fold_4to1` / `fold_4to1_base` (which performed 3 `reduce_halves512` pairs per half-group with a serial `r0 → r1` dependency chain) with the algebraically identical unreduced bilinear identity `v0 + reduce(r0*(v0+v1) ^ r1*(v0+v2) ^ (r0*r1)*(v0+v1+v2+v3))` (`V128::mul_sum3` / `V128::mul_base_sum3`), cutting field reductions by **`-67%`** (`3 → 1`) and `BaseGroup` fold CLMULs from **`38 → 12`** (`-47%` total CLMULs) with `vpternlogq(0x96)` fusion.
   - Also tested & honestly rejected a 4-pair buffered `GridAcc::drain` (added 15 KiB zero-init + 3.8 KiB stack bounce per pair, slower than direct row-streaming `bilinear_rows_v128` + `at_points5`). Kept zero-bounce row-streaming `add_grid_pair` + unreduced `fold_4to1`.
   - Fixed the 1-line `unused_mut` warning on `x86-64-v3` (`#[allow(unused_mut)]` on `pending_single`).
4. **AVX-512 VBMI `vpermb` Direct 512-Bit Staging in Keccak GKR (`src/gkr_products.rs`):**
   - Guarded behind `#[cfg(target_feature = "avx512vbmi")]` (`#[cfg_attr(..., target_feature(enable = "avx512vbmi"))]`), replaced the 8-instruction AVX2 load/shuffle/unpack/broadcast sequence (`2 × vmovdqu + 2 × vpshufb + 2 × vpunpcklqdq/hqdq + 2 × vbroadcasti64x4`) with a 3-instruction 512-bit load + `2 × _mm512_permutexvar_epi8` (`vpermb`), dropping `prod` on `1,400` leaves from **`37.8 → 34.5–36.2 ms`** (`prod / tbl` ratio `0.920 → 0.858`).
5. **Zero-Spill In-Place 8-Way AVX-512 Keccak-f[1600] (`src/ntt_turbo.rs`):**
   - Replaced the 25-ZMM ping-pong `e` buffer (`65` live ZMMs) with a zero-spill in-place 24-element `ρ+π` cycle + in-place row-by-row `χ` (`<= 31` live ZMMs) and 4-lane digest-only final round `keccak_final_row0_x8` (`-32` LOC), improving Rate `1/4` `ntt+merkle` (`124.2 → 121.9 ms`) and `L1_commit` (`31.09 → 29.54 ms`) in direct A/B testing.
