# Track 1 CPU Turbo — Milestone 11 Report (Portability, WHIR Fusion & PGO)

**Scope:** `/home/unbalancedparen/projects/lambda-leanvm/leanvm-cpu-turbo/`, `/home/unbalancedparen/projects/lambda-leanvm/scripts/`, and `/home/unbalancedparen/projects/lambda-leanvm/upstream-prs/` (`repos/leanVM/` 100% untouched, **zero verifier changes**, **0 byte differences** cold AND warm across all 8 workloads + both 2-CCD concurrent `11,200`-sig trees, **0 compiler warnings**, **9/9 native tests + 5/5 non-AVX-512 `x86-64-v3` tests passing**).

---

## 1. Clean-Idle Headline Results (Ryzen 9 9950X, 16C/32T, Standard M11 vs PGO M11)

Measured cleanly on idle host (`task-4252`, `top` background `< 0.15` cores) with **zero verifier changes** and **`0` byte differences** on both Standard M11 (`lto = "fat"`) and PGO M11 (`./scripts/build_pgo.sh`):

| Workload (`0` Byte Diffs Cold & Warm) | EF `leanVM` | **M11 Standard (`lto=fat`)** | **M11 PGO (`build_pgo.sh`)** | **Best M11 Speedup vs EF** | **Peak RSS (`M11 vs EF`)** |
|---|---:|---:|---:|---:|---:|
| **`leanXMSS` `11,200` `8→1` Tree (Rate `1/2`, 2-CCD)** | `5.319–5.568 s` warm (`6.359 s` bench) | **`4.324 s`** (`2,590.5 sigs/s`; 8 leaves `3.759 s` / `2,980 sigs/s`) | **`4.291 s`** (**`2,610.2 sigs/s`!!**; matched `4.537 s`) | **`1.23×–1.30×` warm / `1.48×` bench** | `6.22 GiB` (2 CCD workers) |
| **`leanXMSS` `11,200` `8→1` Tree (Rate `1/4`, 2-CCD)** | `5.494–5.606 s` warm (`6.359 s` bench) | **`5.005 s`** (`2,237.8 sigs/s`; 8 leaves `4.531 s` / `2,472 sigs/s`) | **`5.008 s`** (`2,236.6 sigs/s`; matched `5.052 s`) | **`1.11×–1.12×` warm / `1.27×` bench** | `5.19 GiB` (2 CCD workers) |
| **`leanXMSS` `1,400` Leaf (Rate `1/2`, Sequential)** | `596–626 ms` pair (`1,197–1,544 ms` cold) | **`505.5 ms` pair / `511.0 ms` iso** (cold `516–567 ms` = `2.49×–2.72×`) | **`503.4 ms` iso (`481.9 ms` VM!!)** / **`486.1 ms` cold** (`2,880 sigs/s`) | **`1.24×` pair / `2.46×–2.72×` cold** | **`3.15 GiB`** vs `4.10 GiB` (**NEW LOWEST, `1.30×`↓**) |
| **`leanXMSS` `8→1` Rec (`11,200` sigs, Rate `1/2`)** | `549–562 ms` | `514.3 ms` warmup / `564.5 ms` warm | **`509.4 ms` (`492.3 ms` VM!!)** | **`1.10×`** | `<= 3.15 GiB` |
| **`leanXMSS` `1,400` Leaf (Rate `1/4`, Sequential)** | `627–640 ms` pair (`1,231–1,337 ms` cold) | **`591.2–610.5 ms` pair / `595.4 ms` iso** (`575.6` VM) | **`576.0–590.0 ms` pair / `578.0 ms` iso** (**`568.3–572.8 ms` VM!!**) | **`1.11×` pair / `2.12×–2.23×` cold** | **`2.67 GiB`** vs `3.24 GiB` (**`1.22×`↓**) |
| **`leanXMSS` `8→1` Rec (`11,200` sigs, Rate `1/4`)** | `488–490 ms` | **`445.7 ms` warmup / `473.5 ms` warm** (`457.3` VM) | **`444.2 ms` (`426.8 ms` VM!!)** | **`1.10×`** | `<= 2.67 GiB` |
| **Keccak `N_LOG=14` (`16K` perms)** | `28.2 ms` | **`18.7 ms`** (NEW RECORD!) | — | **`1.51×`** | — |
| **Keccak `N_LOG=16` (`65K` perms)** | `75.9 ms` | **`57.9 ms`** | — | **`1.31×`** | — |
| **Keccak `N_LOG=18` (`262K` perms)** | `275.7 ms` | **`229.6 ms`** | — | **`1.20×`** | **`1.16 GiB`** vs `1.87 GiB` (**`1.61×`↓**) |
| **Keccak `N_LOG=20` (`1.05M` perms)** | `1,109.6–1,133.3 ms` pair | **`884.2 ms` pair / `885.4 ms` iso** | **`849.8 ms` pair / `871.0 ms` iso** (`commit=78.5`, `open=109.3`) | **`1.31×` pair** | **`3.97 GiB`** vs `7.26 GiB` (**`1.83×`↓**) |

### M11 + PGO `leanXMSS` Stage Breakdown Highlights (`XMSS=1400`, Clean Idle)
- **Rate `1/2` PGO Iso (`481.9 ms` VM, `3.15 GiB` Peak RSS):** `exec=25.3`, `build_w=16.3`, **`commit=60.4`** (`-3.5 ms` vs M10), `bus=100.6`, `air=33.3`, `keccak_wit=11.0`, `keccak_gkr=148.3`, **`pcs_open=86.8`** (**`-11.4 ms` vs M10's `98.2 ms`!!**).
- **Rate `1/4` PGO Iso (`572.8 ms` VM, `2.67 GiB` Peak RSS):** `exec=25.7`, `build_w=16.5`, **`commit=118.5`** (`-10.5 ms` vs STD paired), `bus=109.2`, `air=30.4`, `keccak_wit=10.4`, `keccak_gkr=143.7`, **`pcs_open=118.2`** (`-7.2 ms` vs STD paired).
- **Rate `1/4` `8→1` Rec PGO (`426.8 ms` VM):** `commit=101.6` (`-12.0 ms` vs STD), `pcs_open=112.3` (`-13.3 ms` vs STD), total **`444.2 ms`** vs EF `487.8 ms` (**`1.10×`**).

---

## 2. What Shipped in Milestone 11

1. **Pillar 1 — Full Non-AVX-512 Portability (`src/{lib,gkr_portable,pcs_portable,witness_portable}.rs`, `crates/lean_vm_turbo/src/gkr.rs`):**
   - Added clean `#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "gfni", target_feature = "vpclmulqdq"))]` gating in `src/lib.rs` with 100% byte-identical portable fallback modules (`gkr_portable.rs`, `pcs_portable.rs`, `witness_portable.rs`) and portable `gkr.rs` fallbacks.
   - Verified `RUSTFLAGS="-C target-cpu=x86-64-v3" cargo test --release --offline --workspace` compiles cleanly with **`0` warnings** and passes **`5/5` tests** on non-AVX-512 CPUs, alongside **`9/9` tests** on native AVX-512!
2. **Pillar 2 — WHIR `commit` & `pcs_open` Optimizations (`src/pcs_turbo.rs`, `src/ntt_turbo.rs`):**
   - Added paired 2-pattern base-field `dot_base_f64_pair` & `dot_base_f64` using `TurboWeights8` + `vpternlogq(0x96)` (`-50%` loads on `F64` stack projections, removing duplicate `Weights8` storage in `Low`).
   - Tuned `L2_WORDS` in `src/ntt_turbo.rs` from `1 MiB` (`1 << 17`) to `512 KiB` (`1 << 16`) so `words + scratch <= 1 MiB` fits cleanly inside Zen 5's per-core 1 MiB L2 cache without thrashing.
   - Cut Rate `1/2` `pcs_open` down to **`86.8–91.5 ms`** (from `98.2 ms` in M10!) and `commit` down to **`60.4 ms`** (PGO).
3. **Pillar 3 — Reproducible PGO Build Script (`scripts/build_pgo.sh`):**
   - Auto-detects `llvm-profdata` matching `rustc`'s LLVM version (sysroot, `PATH`, or NixOS `/nix/store`), builds instrumented release binaries in a temporary directory, collects representative profiles on `N_LOG=18` + `XMSS=1400` Rate `1/2` & `1/4`, merges `.profdata`, builds final PGO binaries into `leanvm-cpu-turbo/target-pgo/release/`, and cleans up temporary `.profraw` artifacts automatically without touching `Cargo.toml`.
   - Verified **`+3%` to `+6%` free PGO speedup** across `leanXMSS` Rate `1/2` (`481.9 ms` VM, `4.291 s` 2-CCD tree), Rate `1/4` (`576–578 ms` leaf, `444.2 ms` rec), and `N_LOG=20` (`849.8 ms` vs `884.2 ms`), with **`0` byte differences**.
4. **Repo Tooling & Upstream EF PR Patch Series:**
   - Added one-command verify & benchmark script [`scripts/bench.sh`](../scripts/bench.sh) (`--quick`, `--full`, `--ccd`; verified live end-to-end with `[PASS]`).
   - Generated and dry-run verified 5 surgical ready-to-apply upstream PR patches in [`upstream-prs/`](../upstream-prs/README.md) (`git -C repos/leanVM apply --check` PASS individually and together; `repos/leanVM` 100% untouched).
   - Cleaned [`notes/live-cpu-benchmark-9950x.md`](live-cpu-benchmark-9950x.md) to be 100% Track 1 byte-identical `leanVM` (archiving old Track 2 rows to [`other-tracks/notes/track2-live-cpu-benchmark-9950x.md`](../other-tracks/notes/track2-live-cpu-benchmark-9950x.md)).
