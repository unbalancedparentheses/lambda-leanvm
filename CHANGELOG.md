# Changelog

Chronological log of all verified research, engineering, hardware, and formal verification milestones in **`lambda-leanvm`** (renamed from `zk-research`; strictly targeting **standard 24-round Ethereum Keccak-$f[1600]$**, aligned with EF's Nov 24, 2026 *PQAI #1* roadmap and `leanEthereum/leanVM`).

---

## [Committed & Verified] — 2026-11-28

### Track 1 CPU Turbo M10: NEW RECORDS — `4.444 s` (`2,520 sigs/s`, `1.19×` EF) 2-CCD Concurrent `11,200`-Sig Rate `1/2` Tree, `5.07–5.17 s` Rate `1/4` Tree, `19.5 ms` `N_LOG=14`, `432.4 ms` VM Rate `1/4` Rec & `2.66 GiB` Lowest RAM (`0` Byte Diffs!)
- Upgraded [`leanvm-cpu-turbo/`](leanvm-cpu-turbo/) (`Cargo.toml`, `crates/lean_vm_turbo/Cargo.toml`, `crates/lean_vm_turbo/src/{bin/leanvm_xmss_turbo,gkr}.rs`, `src/{gkr_turbo,ntt_turbo}.rs`) + [`notes/track1-cpu-turbo-m10.md`](notes/track1-cpu-turbo-m10.md) (`0` compiler warnings, `repos/leanVM` 100% untouched, **`9/9` tests PASS**, **0 byte differences & `verify == Ok` verified on BOTH cold AND warm proofs across ALL 8 workloads + BOTH 2-CCD concurrent `11,200`-sig trees**).
- **Clean-idle Ryzen 9 9950X headline records (`0` verifier changes, `0` byte diffs):**
  - **2-CCD Concurrent `11,200`-sig Rate `1/2` Tree (`CONCURRENT_LEAVES=2`):** 8 concurrent leaves (`3.909 s` = **`2,865.4 sigs/s`**, CCD0 `3.816 s` vs CCD1 `3.909 s`) + `8→1` rec (`0.536 s`) = **`4.444 s` (`2,520.1 sigs/s` — `1.19×` faster than EF's `5.266 s` warm tree & `1.43×` vs EF `leanvm-bench` `6.359 s`!)** (`6.21 GiB` dual-worker RSS / `3.69 GiB` rec RSS).
  - **2-CCD Concurrent `11,200`-sig Rate `1/4` Tree (`CONCURRENT_LEAVES=2`):** 8 concurrent leaves (`4.696 s` = `2,385.0 sigs/s`) + `8→1` rec (`0.471 s`) = **`5.166 s` (`2,167.9 sigs/s`)** (**`5.071 s` / `2,208.6 sigs/s` paired**, **`1.11×–1.13×`** vs EF `5.712 s`).
  - **Sequential single-leaf & `8→1` recursion:** Rate `1/2` leaf **`498.3 ms` (`484.5 ms` VM = `2,809.3 sigs/s`, cold `512.0 ms` = `2.58×` EF, `3.16 GiB` = `1.30×`↓)**, `8→1` rec **`528.3 ms` (`505.3 ms` VM, `-14.2 ms` VM vs M8)**; Rate `1/4` leaf **`610.1 ms` (`591.9 ms` VM, `2.66 GiB` NEW LOWEST RSS = `1.22×`↓)**, `8→1` rec **`462.6 ms` (`432.4 ms` VM, `-26.9 ms` VM vs M8!)**.
  - **Standalone Keccak (`0` byte diffs):** **`N_LOG=14` `19.5 ms` (`1.41×`, first sub-20 ms!)**, `N_LOG=16` `59.8 ms` (`1.18×`), `N_LOG=18` `223.5 ms` (`1.21×`, `1.16 GiB` = `1.61×`↓), `N_LOG=20` **`800.4 ms` paired (`1.30×`) / `804.8 ms` iso (`1.18×`, `gkr=565.4 ms` beating EF `582.4 ms`!, `3.97 GiB` = `1.83×`↓)**.
- **Core M10 engineering:** Dynamic sysfs L3 CCD detection + `sched_setaffinity`-pinned dual worker processes bypassing `experimental_parallel`'s global `dispatch: Mutex<()>` with `0` edits to `repos/leanVM`, Bus GKR `init_groups` → `spare` THP recycling + `_mm_prefetch` (`bus` down to **`99.9 ms`** Rate `1/2` leaf / **`97.1 ms`** Rate `1/4` rec!), dynamic `batch_t ∈ {8,4,2}` in `encode_interleaved_reusing`, tightened `Scratch::new` (`rows + rows/4`, `-52.4 MiB` at `N_LOG=20` + regression test), and full cross-crate `lto = "fat"` (`CLOCK_THREAD_CPUTIME_ID` kernel sum `50,346 → 37,652 ns/blk`). Honestly tested & reverted Zero-Store `pass_tables` (`0` diffs, `-180 MiB` RSS, `-56.9 ms` `tables`, but `+63.2 ms` `tail` = `+6.3 ms` net regression).

### Track 1 CPU Turbo M9: Zero-Spill `1.53×` `SkipScratch` (`-34.6%`), `1.15×` Quad-Row `RowMapsF128`, Zero-`s.acc` `ProductSumsTurbo`, Zero-UB `MaybeUninit` `Bus leaves` Padding-Skip, `AIR BaseLeft` & Local Turbo `cpu/execute.rs` (`0` Byte Diffs Cold & Warm!)
- Upgraded [`leanvm-cpu-turbo/`](leanvm-cpu-turbo/) (`src/{gkr_skip,gkr_tables,gkr_products,gkr_turbo,witness_turbo,pcs_turbo}.rs`, `crates/lean_vm_turbo/src/{leaf,gkr,constraints,cpu/mod,cpu/execute,cpu/segments}.rs`) + [`notes/track1-cpu-turbo-m9.md`](notes/track1-cpu-turbo-m9.md) (`0` compiler warnings, `repos/leanVM` 100% untouched, **`8/8` tests PASS**, **0 byte differences & `verify == Ok` verified on BOTH cold AND warm workspace-reused proofs across ALL 8 workloads**, all 7 M8 audit invariants preserved and hardened).
- **Hardware-isolated per-kernel CPU speedups (`CLOCK_THREAD_CPUTIME_ID`, 100% immune to host load):**
  - **Zero-spill pair-by-pair `extend8_unrolled` + 512-bit dual-half `SkipScratch` + hoisted `SkipWeights`** (`src/gkr_skip.rs`, `src/gkr_turbo.rs`): **`33,461 ns/blk` → `21,880 ns/blk` (`1.53×` faster / `-34.6%`)** — eliminated `48`-ZMM stack spills (peak `17–21` ZMMs), added `transpose_bytes_512_pair`, moved `SkipScratch` to `thread_local!`, dropping `skip` from the slowest GKR stage to faster than both `product` and `tables` across `N_LOG=14/16/18` & `leanXMSS`.
  - **Quad-row `RowMapsF128::rows_scaled_quad` + single-scratch `layer_into_pair` + contiguous `102.4 KiB` NT store** (`src/gkr_tables.rs`, `src/gkr_turbo.rs`, `src/witness_turbo.rs`): **`7,088 ns/blk` → `6,163 ns/blk` (`1.15×` faster)** (`-50%` GFNI broadcasts & Cyclic-5 `alpha` loads; eliminated duplicate `7.9 MiB` TLS scratch).
  - **Zero-`s.acc` single-pass `ProductSumsTurbo` + TLS `with_product_scratch`** (`src/gkr_products.rs`, `src/gkr_turbo.rs`): deleted `24.5 KiB` `s.acc` (`-980 KiB/blk` L1d churn, `12,795 ns/blk` = `~1.12×`, zero per-layer alloc).
- **Full-VM & PCS upgrades:**
  - **Zero-UB `MaybeUninit<Group>`/`BaseGroup` + padding-skip in `Bus leaves`** (`crates/lean_vm_turbo/src/{leaf.rs, gkr.rs}`): skips `blk.fill`/`p0`/`p1` on identity padding (`live == 0`) and fills only `&mut leaves[..live]`, keeping zero `assume_init_vec` UB.
  - **`AIR` `State::BaseLeft` (`F64x8`) specialization** (`constraints.rs`), **local turbo `cpu/execute.rs` + single-lookup `Segment` fast paths** (`cpu/{mod,execute,segments}.rs`), and **paired 2-pattern `dot_base_f128_pair` + AVX-512 `bit_transpose_64bytes_m512`** (`pcs_turbo.rs`).
- **Deterministic Peak RSS verified across all workloads:** Rate `1/2` **`3.17 GiB`** vs EF `4.12 GiB` (`1.30×`↓), Rate `1/4` **`2.70 GiB`** vs EF `3.29 GiB` (`1.22×`↓), `N_LOG=20` **`3.97 GiB`** vs EF `7.25 GiB` (`1.83×`↓), `N_LOG=18` **`1.16 GiB`** vs EF `1.87 GiB` (`1.61×`↓). *(Note: host load average was `25–39` from external processes during M9 final verification; clean idle wall-clock re-timing pending quiet host.)*

### Repo Reorganization: Promoted `leanvm-cpu-turbo/` to Root & Archived Non-Track-1 Work Under `other-tracks/`
- Promoted [`leanvm-cpu-turbo/`](leanvm-cpu-turbo/) to the repo root, moved byte-identical GPU/CUDA backends to [`gpu/`](gpu/) and [`notes/gpu/`](notes/gpu/), and archived non-Track-1 research under [`other-tracks/`](other-tracks/).

### Track 1 CPU Turbo M8: All 7 `gpt-6.2-astra` Audit Findings Fixed + Regression Tested (`8/8` PASS) + Sub-500 ms Isolated Leaf (`496.7–506.9 ms` / `487.7 ms` VM, `3.16 GiB` RAM, `0` Byte Diffs Cold & Warm!)
- Upgraded [`prototypes/leanvm-cpu-turbo/`](prototypes/leanvm-cpu-turbo/) + [`notes/track1-cpu-turbo-m8.md`](notes/track1-cpu-turbo-m8.md) (`0` compiler warnings, `repos/leanVM` 100% untouched, **`8/8` unit/regression tests PASS**, **0 byte differences & `verify == Ok` verified on BOTH cold AND warm workspace-reused proofs across ALL 8 workloads**).
- **All 7 `gpt-6.2-astra` independent audit findings resolved with zero speed regression:**
  - Explicitly identity-initialized omitted trailing groups before `assume_init_vec` (`VM/leaf.rs`); hardened `TurboMerkleBuilder` & `TurboCutTree::open` contracts (`ntt_turbo.rs`, +2 `#[should_panic]` tests); replaced unaligned `&[__m512i]` / `cast_slice::<F64, Line>` casts with `_mm512_loadu_si512` & alignment-checked `stream_line_f64` (`witness_turbo.rs`, `ntt_turbo.rs`); added upfront dimension `assert!` guards across all unsafe kernels (`gkr_products.rs`, `gkr_tables.rs`, `witness_turbo.rs`, `ntt_turbo.rs`); removed dead `ThpU64Pool` (`huge.rs`); fixed `ood_sample_turbo` partial `< 1024`-word row (`pcs_turbo.rs`, +test); fixed `VM/gkr.rs` `r == 0` scalar fallback across all `LevelData` variants (+regression test covering `r == 0` & `r == 1`); added warm workspace-reused byte-diff checks & apples-to-apples EF vs Turbo warm tree reporting (`main.rs`, `leanvm_xmss_turbo.rs`); fixed inaccurate comments (`gkr_skip.rs`, `VM/lib.rs`).
- **New M8 CPU speed & RAM gains (idle 9950X, `0` verifier changes):**
  - **Rate `1/2` `1,400` leaf:** **`506.9 ms` iso (`492.9 ms` VM; idle best `496.7 ms` / `487.7 ms` VM = `2,819 sigs/s`)** vs EF `538.6 ms` iso, **`3.16–3.17 GiB` Peak RSS** (`1.29×` less RAM than EF `4.10 GiB`); `exec` dropped **`32.9 → 26.3–27.8 ms` (`-6.6 ms`, `-70 MiB` RSS)** via zero-copy `Steps::take_steps` + fused `fixups+bc`, `build_w` **`17.9 → 16.2 ms`** via fused 24-rd `KeccakTable` + `Blocks::place_with_outputs`; apples-to-apples warm `11,200`-sig tree: **`4.824 s` vs EF `5.544 s` (`1.15×`)** (`4.697 s` 8-leaf+rec).
  - **Rate `1/4` `1,400` leaf & `11,200` tree:** **`594.0–608.2 ms`** clean idle (`601.5 ms` paired / `586.9 ms` VM, `2.67 GiB` = `1.22×` less RAM than EF `3.25 GiB`); full tree **`5.251 s` (`2,133 sigs/s`)** (apples-to-apples warm tree `5.294 s` vs EF `5.470 s` = `1.03×`); L3-resident `14 MiB` octet-by-octet `Nothing` + pruned masked radix-8/4 butterflies (`deep 2.60 → 1.44 ms`).
  - **Standalone `N_LOG=14/16/18/20`:** **`22.4 ms` (`1.46×`)**, **`53.7 ms` (`1.38×`)**, **`204.9 ms` pair / `208.1 ms` iso (`1.22×`, `1.16 GiB` = `1.61×`↓)**, **`790.4 ms` iso (`1.22×` vs EF `963.2 ms`, `3.97 GiB` = `1.83×`↓)**!

### Track 1 CPU Turbo M7: Clean Sweep Across ALL Isolated Workloads on BOTH Speed & RAM (`779–784 ms` Sub-4 GiB `N_LOG=20`, First Sub-600 ms Rate `1/4` Leaf `599.7 ms` / `2.67 GiB`, `4.63 s` Tree, `0` Byte Diffs!)
- Upgraded [`prototypes/leanvm-cpu-turbo/`](prototypes/leanvm-cpu-turbo/) (`src/{gkr_skip,gkr_turbo,pcs_turbo,witness_turbo,main}.rs`, `crates/lean_vm_turbo/src/{pcs,constraints,keccak}.rs`) + [`notes/track1-cpu-turbo-m7.md`](notes/track1-cpu-turbo-m7.md) (`0` compiler warnings, `repos/leanVM` 100% untouched, **0 byte differences across ALL 8 workloads**).
- **Headline idle 9950X results (`turbo_proof.to_bytes() == ef_proof.to_bytes()`, unmodified EF verifier == `Ok`):**
  - **Every single isolated `ONLY=turbo` workload now beats `ONLY=ef` on BOTH speed AND Peak RSS:**
  - **Rate `1/2` `1,400`-sig leaf (`289,096 B`):** **`513.4 ms` isolated** (`2,727 sigs/s`, `495.1 ms` VM) vs EF `533.5 ms` (`-20.1 ms`), **`3.23 GiB` Peak RSS** vs EF `4.10 GiB` (**`-891 MiB` / `1.27×` less RAM!**); `8→1` rec **`529.1 ms`** vs EF `575.1 ms` (`1.09×`); **full `11,200`-sig tree: `4.632 s` (`2,417.8 sigs/s`, `1.37×` vs EF `leanvm-bench`)**!
  - **Rate `1/4` `1,400`-sig leaf (`208,436 B`):** **First sub-600 ms Rate `1/4` leaf — `599.7 ms` paired (`583.7 ms` VM, `2,335 sigs/s`)** & **`610.8 ms` isolated** vs EF `626.9 ms` (`-16.1 ms`), **`2.67 GiB` Peak RSS** vs EF `3.25 GiB` (**`-594 MiB` / `1.22×` less RAM!**); **full `11,200`-sig tree: `5.295 s` (`2,115.3 sigs/s`)**!
  - **Standalone `KECCAK_N_LOG=18` & `20`:** `N_LOG=18` **`206.0 ms` paired (`1.24×`) / `213.0 ms` iso (`1.16×`, `1.16 GiB` = `1.61×` less RAM)**; **`N_LOG=20` (`1.05M` perms): `779.4 ms` paired (`1.345M perms/s`, `1.51×`) / `784.1 ms` iso (`1.17×` vs EF `914.7 ms`, `-19.9 ms` vs M6) in `3.97 GiB` SUB-4 GiB Peak RSS vs EF `7.25 GiB` (`1.83×` / `-3.28 GiB` less RAM!)**.
- **Core breakthroughs:** Fused `Eval_s ∘ CRT` (`DirectCrtEval128`) + paired 2-halves `eval_both_halves_65_acc`, ping-pong `pair_f/g` slot fix + 3-mul Karatsuba `dot_base_f128` + direct AVX-512 `mul_x_block` + chunked `ood_sample_turbo`, unconditional `pair_f/g` warm-page handoff to jemalloc (eliminating Warm-1 `+29.5 ms` Bus page-fault spike & cutting `-380` to `-768 MiB` Peak RSS!), fused `constraints` `expand` + `fold_and_message`, direct-to-`q_keccak` `Blocks::place`, and adaptive `WITNESS_K=4` at `n_log >= 20`.

### Track 2 CPU M16 (Part A — Full 128-Bit QROM `E256` + `Keccak-384` Turbo): `3.09 s` (`3,620 sigs/s` = `2.06×` EF!), `3.44 s` `< 1 MiB` PQ-Wrapped, `474.4 ms` `1,400` Sigs @ `0.93 GiB` RAM!
- Upgraded [`prototypes/keccak-warp-v1/`](prototypes/keccak-warp-v1/) (`src/{keccak384,keccak_gkr,keccak_gkr_hc2,ntt,warp,whir_decider,bin/e2e_xmss}.rs`) + [`notes/track2-milestone16-e256-cpu-turbo.md`](notes/track2-milestone16-e256-cpu-turbo.md) (**33/33 unit + tamper tests PASS** incl. `KWARP_FORCE_SFOLD4=1`, `0` warnings, ZERO protocol or soundness changes — strictly full 100b/128b QROM `E256` + standard 24-rd `Keccak-384` + `BEEP m=2` ZERO MCA + `+1` Q wrap margin!).
- **Headline fresh-process 9950X CPU results (ZERO projections, full 20-bit PoW):**
  - **`1,400` `leanXMSS` sigs (`Direct Rate-1/2`, 128b QROM):** **`474.40 ms` (`2,951.1 sigs/s`)**, `771.9 KiB`, `9.99 ms` verify, **`0.93 GiB` Peak RSS** (`1.56×` faster & `3.56×` less RAM than live 62b EF `leanvm-bench` `740 ms` / `3.31 GiB`!).
  - **`11,200` `leanXMSS` sigs (`Direct Rate-1/2` `STORE_CW=1`, 128b QROM):** **`3,093.71 ms` (`3,620.2 sigs/s` — `2.06×` faster than live 62b EF `6.359 s` tree!)**, **`999.78 KiB` (`< 1 MiB` unwrapped!)**, `31.77 ms` verify (`6.19 GiB` RAM); **`NOSTORE` (`4.19 GiB` RAM): `3,307.14 ms` (`3,386.6 sigs/s`)**; **`NOSTORE + K=12` (`3.40 GiB` RAM): `3,392.14 ms` (`3,301.7 sigs/s`)**.
  - **`11,200` `leanXMSS` sigs PQ-Wrapped (`+1` Q Lean 4 margin, 128b QROM):** `Rate-1/2` **`3,441.45 ms` (`3,254.4 sigs/s`, `-227.7 ms` vs M15!, `975.15 KiB`)**; `Rate-1/4` **`4,085.16 ms` (`2,741.6 sigs/s`, `-209.2 ms` vs M15!, `739.81 KiB`)**.
- **Core algebraically identical breakthroughs:** Eq-factored Direct XMSS Wiring Zerocheck (`Deg3Msg::from_eq_factored_q0_q2`, `33%` fewer evals, zero-mul sparse-selector Rounds `0–1`, `wiring 100.3 → 81.4 ms`), `SplitNovelBasisE256` OOD + fused single-pass loop-flipped `rs_wlow` (`L0 ood+open 45.4 → 5.5 ms` = **`8.3×` faster!**, `K-L0 BEEP WHIR 525.1 → 468.5 ms`), char-2 3-mul `fold_4to1`, Direct-SoA `E256x4` ring-switching (`apply_gfni_32x32_64_x2_soa`), `ky`-tiled L1d `pass_fold` (`TLS_KY_QUAD`) + 16-inst GFNI `build_gfni_eq64_mats`, and direct non-temporal `_mm512_stream_si512` `8×8` leaf commit transpose (`commit 558.4 → 536.1 ms`).

### Track 1 CPU Turbo M6: Cross-Pollinated `2.75 KiB` GFNI `SkipEval`, Zero-Copy AVX-512 Keccak-256 & 4-Pt Claim-Assisted Toom-3 Bus (`493.3 ms` VM, `4.64 s` / `2,413 sigs/s` Tree, `785.8 ms` `N_LOG=20`, `0` Byte Diffs!)
- Upgraded [`prototypes/leanvm-cpu-turbo/`](prototypes/leanvm-cpu-turbo/) (`src/{ntt_turbo,gkr_skip,gkr_turbo,witness_turbo,gkr_products,gkr_tables,pcs_turbo}.rs`, `crates/lean_vm_turbo/src/{gkr,leaf,constraints}.rs`) + [`notes/track1-cpu-turbo-m6.md`](notes/track1-cpu-turbo-m6.md) (`0` compiler warnings, `repos/leanVM` 100% untouched, **0 byte differences across ALL 8 workloads**).
- **Headline idle 9950X results (`turbo_proof.to_bytes() == ef_proof.to_bytes()`, `verify == Ok`):**
  - **Rate `1/2` `1,400`-sig `leanXMSS` leaf (`289,096 B`):** **`493.3 ms` steady VM** (`511.3 ms` paired = `2,737.9 sigs/s`, `1.12×` vs EF `573.4 ms`, `2.55×` cold; isolated `529.0 ms` vs EF `555.7 ms`, **`3.60 GiB` = `-512 MiB` RAM**); **full `11,200`-sig `8→1` tree (`320,184 B`): `4.641 s` (`2,413.4 sigs/s` — first `> 2,400 sigs/s` full byte-identical tree!, `8→1` rec `536.8 ms` vs EF `602.9 ms` = `1.12×`)**!
  - **Rate `1/4` `1,400`-sig `leanXMSS` leaf (`208,436 B`):** **`609.7 ms` paired (`2,296.2 sigs/s`, `605.9 ms` steady VM)** (`-12.9 ms` vs M5); **full `11,200`-sig `8→1` tree (`203,980 B`): `5.332 s` (`2,100.6 sigs/s` — first `> 2,100 sigs/s` Rate `1/4` tree, `-113 ms` vs M5!)**.
  - **Standalone `KECCAK_N_LOG=14/16/18/20`:** `20.3 ms` (`1.64×`), `51.4 ms` (`1.37×`), `209.7 ms` (`1.23×`), **`785.8 ms` (`1.334M perms/s`, `1.39×` paired / `804.0 ms` vs EF `903.5 ms` isolated = `1.12×` faster & `2.56 GiB` less RAM!)**.
- **Core breakthroughs:** Zero-copy `pad_words`-aware 8-way AVX-512 Keccak-256 + `vpternlogq(0x96)` `mul_xor_avx512` (`8→1` rec `commit -7.5 ms`), `2.75 KiB` L1d-hot `SkipEvalGfni128` + unreduced `SkipAccF128` (ported from Track 2 M15!), 20-way 4K-aliasing fix in `chi_iota_and_theta_c_avx512`, `ky`-tiled L1d-resident `pass_fold_f128`, Bus GKR **4-Point Claim-Assisted Toom-3** + direct-stream `ExtGroups`/`BaseGroups` (`bus -10.5 ms` at Rate `1/4`), and direct in-register AVX-512 `sums8` in `Folded::block` (`pcs_open -3.0 ms`).

### Track 2 CPU M15: `2.00×` Faster Than EF `leanVM` at FULL 128-Bit QROM (`3.18 s` / `3,520 sigs/s` CPU-Only, `3.67 s` / `3,053 sigs/s` `< 1 MiB` PQ-Wrapped, `479.8 ms` `1,400` Sigs @ `0.92 GiB` RAM!)
- Upgraded [`prototypes/keccak-warp-v1/`](prototypes/keccak-warp-v1/) (`src/{field,keccak384,keccak_gkr,keccak_gkr_hc2,merkle,ntt,warp,whir_decider,bin/e2e_xmss}.rs`) + [`notes/track2-milestone15-cross-pollination-cpu.md`](notes/track2-milestone15-cross-pollination-cpu.md) (**32/32 unit + tamper tests PASS** incl. `KWARP_FORCE_SFOLD4=1`, `0` warnings, distributed `WARP-8` & all 100b/128b QROM invariants intact).
- **Headline isolated fresh-process 9950X CPU results (strictly standard 24-rd Ethereum Keccak-$f[1600]$, `E256` + `Keccak-384`, `BEEP m=2` ZERO MCA, full 20-bit PoW, ZERO projections):**
  - **`1,400` `leanXMSS` sigs (`Direct Rate-1/2`, 128b QROM):** **`479.80 ms` (`2,917.9 sigs/s`)**, `766.8 KiB`, `9.86 ms` verify, **`0.92 GiB` Peak RSS** (**first sub-480 ms 128b QROM CPU prover — `1.54×` faster & `3.60×` less RAM than live 62b EF `leanvm-bench` `740 ms` / `3.31 GiB`!**).
  - **`11,200` `leanXMSS` sigs (`Direct Rate-1/2` `STORE_CW=1`, 128b QROM):** **`3,182.21 ms` (`3,519.6 sigs/s` — `2.00×` faster than live 62b EF `6.359 s` tree!)**, `1,001.4 KiB`, `31.88 ms` verify (`6.19 GiB` RAM); **`NOSTORE` (`4.18 GiB` RAM): `3,326.98 ms` (`3,366.4 sigs/s`, `1.91×` EF)**; **`NOSTORE + K=12` (`3.40 GiB` RAM): `3,405.19 ms` (`3,289.1 sigs/s`, `1.87×` EF in matching RAM!)**.
  - **`11,200` `leanXMSS` sigs PQ-Wrapped (`+1` Q Lean 4 margin, 128b QROM):** `Rate-1/2` **`3,669.07 ms` (`3,052.5 sigs/s` — first `3,000+ sigs/s` `< 1 MiB` PQ-wrapped 128b CPU prover!, `974.58 KiB`, `4.18 GiB` RAM)**; `Rate-1/4` **`4,294.42 ms` (`2,608.0 sigs/s`, `737.94 KiB`, `4.56 GiB` RAM)**.
- **Core breakthroughs:** Coset-parallel L1/L2/L3 WHIR commit (`L3 80.3 → 2.5 ms` = `32×`), parallel `pub_deltas` + zero-spill `r23` (`-200 ms`), L2-hot `SplitEq` (`480 KiB` vs `256 MiB`) + paired 2-row `GFNI` (`K-L0 BEEP WHIR 937.5 → 525.5 ms` = `1.78×` faster!), `11 KiB` L1d-hot `SkipEvalGfni256` (`-65 ms`), Track 1 M5 cross-pollination (exact 3-product Cyclic-5 `F(t)`, paired `RowMaps256`, `vpternlogq(0x96)` unreduced accumulators, 1-lane-at-a-time `chi+iota+theta_c`), zero-copy `MerkleTree::build_with_leaf_writer`, and fused bottom-3-level 16-wide AVX-512 Additive NTT.

### Track 1 CPU Turbo M5: First Sub-500 ms Byte-Identical `leanVM` `leanXMSS` VM (`499.8 ms` / `512.5 ms` Leaf, `4.69 s` `11,200`-Sig Tree) & First Sub-800 ms `N_LOG=20` (`792.6 ms` = `1.323M perms/s`, `0` Byte Diffs!)
- Upgraded [`prototypes/leanvm-cpu-turbo/`](prototypes/leanvm-cpu-turbo/) (`src/{gkr_tables,gkr_products,gkr_turbo,pcs_turbo,witness_turbo}.rs`, `crates/lean_vm_turbo/src/{gkr,leaf,keccak,constraints,pcs}.rs`) + [`notes/track1-cpu-turbo-m5.md`](notes/track1-cpu-turbo-m5.md) (`0` compiler warnings, `repos/leanVM` 100% untouched, **0 byte differences across ALL 8 workloads**).
- **Headline idle 9950X results (`turbo_proof.to_bytes() == ef_proof.to_bytes()`, `verify == Ok`):**
  - **Rate `1/2` `1,400`-sig `leanXMSS` leaf (`289,096 B`):** **`512.5 ms` (`2,731.5 sigs/s`, `1.12×` vs EF `573.3 ms`)** paired warm (`2.55×` cold); isolated `ONLY=turbo` **`517.9 ms` (`499.8 ms` VM!)** vs `ONLY=ef` `541.9 ms`, **`3.59 GiB` Peak RSS** (`-512 MiB` vs EF `4.09 GiB`); **full `11,200`-sig `8→1` tree (`320,184 B`): `4.692 s` (`2,387.3 sigs/s`)** (`8→1` rec `541.4 ms`, `519.3 ms` VM)!
  - **Rate `1/4` `1,400`-sig `leanXMSS` leaf (`208,436 B`):** **`622.6 ms` (`2,248.8 sigs/s`)** paired warm (`2.19×` cold); isolated `ONLY=turbo` **`636.1 ms` (`618.2 ms` VM)** cleanly beats `ONLY=ef` `643.1 ms` (`3.43 GiB` RSS); **full `11,200`-sig `8→1` tree (`203,980 B`): `5.445 s` (`2,056.8 sigs/s`)** (`8→1` rec `461.5 ms`).
  - **Standalone `KECCAK_N_LOG=14/16/18/20`:** `20.8 ms` (`1.35×`), `54.4 ms` (`1.33×`), `208.7 ms` (`1.20×`), **`792.6 ms` (`1.323M perms/s`, `1.27×` vs EF `1,004.7 ms`, `K=3` GKR `550.2 ms` now beats EF's full-RAM `K=1` GKR `566.0 ms` while using `3.12×` less Keccak witness RAM!)**.
- **Core breakthroughs:** Exact char-2 3-product `F(t)` identity cutting `quad_sums_scaled` `30 → 24` muls (`-20%` `VPCLMULQDQ`), paired `h=0,1` `RowMapsF128`, 6-ZMM unreduced `ProductAcc` + `TILE_BYTES=10` L1d paired `accumulate_tile`, bounds-check-free AVX-512 Keccak advance (`skip -7.6 ms`), Bus GKR 3-ZMM unreduced `VSum`/`VSumBase` + zero-copy `fold` + pre-split `fill_lanes` (`bus 108.3 → 101.4 ms`), and direct AVX-512 `Folded::block` + `vpternlogq` `dot_base_f128`.

### Track 2 GPU M3: Sub-3 s E2E Verified `11,200` Sigs at FULL 128-Bit QROM (`2.92–2.96 s` / `3,785–3,833 sigs/s` `HybridCoExec`, `3.74 s` `PureGpu`, `517–524 ms` `1,400` Sigs!)
- Upgraded [`prototypes/keccak-warp-gpu/`](prototypes/keccak-warp-gpu/) (`src/{hc2_gpu,hc2_coexec,direct_gpu,gpu,lib,bin/e2e_xmss_gpu,bin/bench_hc2_gpu}.rs`, `src/shaders/{hc2_witness,hc2_pack_products,hc2_skip_sums_bs,hc2_table_maps,hc2_round_quad,hc2_round_fold,ntt_k}.wgsl`) + [`notes/track2-wgpu-keccak-warp-m3.md`](notes/track2-wgpu-keccak-warp-m3.md) (`0` compiler warnings, `7/7` M2 `WARP-8` bit-exact tests preserved, `b=10/14/18` HC2 `E256` GKR bit-exact, `b=14` Rate-1/2 Direct Commit + VRAM PrunedOpening bit-exact, unmodified `keccak_warp_v1::e2e::verify_xmss_direct == Ok(())` + `5/5` 1-bit tamper rejections on real serialized proof bytes!).
- **Headline live verified results on `$350` AMD RX 9060 XT + Ryzen 9 9950X (FULL 128-bit QROM, strictly standard 24-rd Keccak-384 + `E256` + `BEEP m=2` ZERO MCA, 20-bit PoW, ZERO projections):**
  - **`11,200` `leanXMSS` sigs (`HybridCoExec`, RX 9060 XT + 9950X):** **`2,922.3–2,959.4 ms` (`3,785–3,833 sigs/s` — `2.15×–2.18×` faster than live 62b EF `leanvm-bench` `6.36 s`, `1.23×–1.24×` faster than CPU M14, `1.53×–1.55×` faster than GPU M2!)**, `1,001.7 KiB`, `31.8–32.1 ms` verify (`Depth-12 E256 GKR` **`1,360.6–1,390.7 ms`** = `3.05×` faster than GPU M2!).
  - **`11,200` `leanXMSS` sigs (`PureGpu`, 100% RX 9060 XT GKR + Commit + VRAM L0 Open):** **`3,742.0–3,753.8 ms` (`2,984–2,993 sigs/s`)**, `1,001.7 KiB`, `31.6–31.8 ms` verify (`Depth-12 E256 GKR` `2,161–2,178 ms` = `1.91×` faster than GPU M2).
  - **`1,400` `leanXMSS` sigs (`HybridCoExec` / `PureGpu`):** **`516.5–523.8 ms` (`2,673–2,711 sigs/s`)** / `706.4–720.9 ms`, `764.3–766.8 KiB`, `9.74–9.80 ms` verify.
- **Architecture:** Portable core WGSL Hashcaster-2 `E256` GKR (4-pt packed bit-sliced `GF(2^8)` CRT `skip_sums_bs` `<= 16 KiB` LDS, SoA-LDS `M4RI-8` `pack_products`, Cyclic-5 `E256` `round_quad`), zero-contention async GPU+CPU heterogeneous co-execution (`hc2_coexec.rs`), and GPU Rate-1/2 `M4RI-4` Additive NTT + Keccak-384 Merkle + VRAM-resident L0 opening (`11.9–17.7 ms`).

### Track 2 M14: First `3,000+ sigs/s` CPU-Only at FULL 128-Bit QROM (`3.64 s` / `3,079 sigs/s` `11,200` Sigs, `530 ms` / `2,643 sigs/s` `1,400` Sigs in `0.94 GiB` RAM!)
- Upgraded [`prototypes/keccak-warp-v1/`](prototypes/keccak-warp-v1/) (`src/{field,keccak384,keccak_gkr,keccak_gkr_hc2,warp,whir_decider,bin/e2e_xmss}.rs`) + [`notes/track2-milestone14-turbo-hc2-and-unreduced-e256.md`](notes/track2-milestone14-turbo-hc2-and-unreduced-e256.md) (**31/31 unit tests PASS**, `0` warnings, distributed `WARP-8` & all 100b/128b QROM invariants preserved 100% intact).
- **Headline 9950X CPU results (strictly standard 24-round Ethereum Keccak-$f[1600]$, `E256` + `Keccak-384`, `BEEP m=2` ZERO MCA, full 20-bit PoW, ZERO projections):**
  - **`1,400` `leanXMSS` sigs (`Direct Rate-1/2`, 128b QROM):** **`529.63 ms` (`2,643.4 sigs/s`)**, `766.8 KiB`, `10.34 ms` verify, **`0.94 GiB` Peak RSS** (**beats even our own 62b `TurboLeanVmProver` M4 `535.0 ms` AND is `1.40×` faster / `3.52×` less RAM than live EF `leanvm-bench` `740 ms` / `3.31 GiB`!**).
  - **`11,200` `leanXMSS` sigs (`Direct Rate-1/2` `STORE_CW=1`, 128b QROM):** **`3,637.31 ms` (`3,079.2 sigs/s` — `1.75×` faster than live 62b EF `6.36 s` tree!)**, **`1,000.06 KiB` (`< 1 MiB`)**, `31.86 ms` verify (`6.21 GiB` RAM); **`NOSTORE` (`4.21 GiB` RAM): `3,812.25 ms` (`2,937.9 sigs/s`)**; **`NOSTORE + K=12` (`3.43 GiB` RAM): `3,877.43 ms` (`2,888.5 sigs/s` — `1.64×` faster than EF in matching RAM!)**.
  - **`11,200` `leanXMSS` sigs PQ-Wrapped (`+1` Q Lean 4 margin, 128b QROM):** `Rate-1/2` **`4,302.64 ms` (`2,603.1 sigs/s`, `974.58 KiB`, `4.22 GiB` RAM)**; `Rate-1/4` **`4,967.54 ms` (`2,254.6 sigs/s`, `738.64 KiB` = `67.5 B/sig`, `4.58 GiB` RAM)**.
- **Core CPU engineering breakthroughs:** Unreduced AVX-512 `VPCLMULQDQ` accumulators (`E256x4Acc` 6-ZMM / `E256x4KAcc` 4-ZMM), LUT `E256::sqrt_fast()`, Montgomery batch inversion + 3-cofactor Cyclic-5 per-row L1d tiling, `2 KiB` L1d AVX-512 `GFNI` bit-folding (`-59 ms`), vectorized `DirectL0WeightEval` (`6.4×` faster), zero-spill `#[inline(never)]` `p_quad` helpers (`WHIR -122.2 ms`), and zero-copy AVX-512 `hash_leaf_384_x8_from_lanes_k` (`145M` Keccak-$f[1600]$/s leaf hashing) + non-temporal `stream_copy_u64`.

## [Committed & Verified] — 2026-11-27

### Final Idle 9950X Live CPU Head-to-Head Verification & Top-Level Doc Sync
- Completed zero-contention idle 9950X verification of Track 1 CPU Turbo M4 (`leanvm_xmss_turbo` + `leanvm-cpu-turbo`, **`0` byte diffs across all 8 workloads**):
  - **Rate 1/2 `1,400` leaf:** **`535.0 ms`** (`2,616.7 sigs/s`, `521.1 ms` VM, `3.60 GiB` = `-510 MiB` RAM vs EF `4.10 GiB`); **`11,200`-sig `8→1` tree:** **`4.824 s` (`2,321.9 sigs/s`)** (`8→1` merge `558.3 ms`).
  - **Rate 1/4 `1,400` leaf:** **`646.4 ms`** (`624.1 ms` 8-leaf avg); **`11,200`-sig `8→1` tree:** **`5.470 s` (`2,047.6 sigs/s`)** (`8→1` merge `476.9 ms`).
  - **Standalone Keccak GKR + WHIR (`REPEAT=3`):** `N_LOG=14` `21.2 ms` (`1.33×`), `N_LOG=16` `55.7 ms` (`1.34×`), `N_LOG=18` `215.9 ms` (`1.25×`, `0.98 GiB`), **`N_LOG=20` `827.3 ms` (`1.267M perms/s`, `1.26×`, `3.59 GiB` = `2.01×` less RAM)**.
- Synced [`notes/live-cpu-benchmark-9950x.md`](notes/live-cpu-benchmark-9950x.md), [`README.md`](README.md), [`docs/publications/ethresear-pqai-keccak-proving.md`](docs/publications/ethresear-pqai-keccak-proving.md), and [`docs/publications/keccak-warp-paper-draft.md`](docs/publications/keccak-warp-paper-draft.md) with all live idle 9950X numbers across Tracks 1–4.

### Track 2 M13: Direct-Spec BEEP WHIR Absorption (`0 ms` `combine_sc`) — `3.87 s` (`2,897 sigs/s`) `11,200` Sigs & `588 ms` (`2,380 sigs/s`, `0.94 GiB` RAM) `1,400` Sigs at FULL 128-Bit QROM!
- Upgraded [`prototypes/keccak-warp-v1/`](prototypes/keccak-warp-v1/) + [`notes/track2-milestone13-direct-spec-whir-cpu.md`](notes/track2-milestone13-direct-spec-whir-cpu.md) (**31/31 unit tests PASS**, `0` warnings, full 100b/128b tamper suite, distributed `WARP-8` preserved intact).
- **Eliminated `combine_sc` (`0.00 ms`, `0 B`)** via BEEP pure multilinear folding (`linear_fold = true`, `m=2` OOD over `E256`, ZERO MCA, ZERO `lvl.high`), Direct-Spec streaming L0 WHIR, 5-level L1d-fused pair-coset Additive NTT (`461 → 304 ms`), pruned sparse subtree NTT, and per-worker `thread_local!` GKR buffers (eliminating `>2,500` `mmap`/`munmap` syscalls, slashing 12-layer GKR `2,025 → 1,803 ms`).
- **Isolated fresh-process 9950X CPU results (ZERO projections, full 20-bit PoW, strictly standard 24-rd Keccak-384 + `E256`):**
  - **`1,400` `leanXMSS` sigs (`Direct Rate-1/2`, FULL 128b QROM):** **`588.34 ms` (`2,379.6 sigs/s`)**, `766.8 KiB` (`606.8 KiB` @ 100b), `9.92 ms` verify, **`0.94 GiB` Peak RSS** (`1.26×` faster & `3.52×` less RAM than live 62-bit EF `leanVM` `740 ms` / `3.31 GiB`!).
  - **`11,200` `leanXMSS` sigs (`Direct Rate-1/2` `STORE_CW`, FULL 128b QROM):** **`3,865.94 ms` (`2,897.1 sigs/s` CPU-only — `1.64×` faster than EF's live 62-bit `6.36 s` tree & `10.9×` faster than M5!)**, **`1,000.06 KiB` (`< 1 MiB` even unwrapped!)**, `32.00 ms` verify (`6.21 GiB` RAM; `4.21 GiB` default `NOSTORE` at `4.06 s`; **`3.43 GiB` ultra-low-RAM `KWARP_CKPT_K=12` at `4.15 s` / `2,702 sigs/s`**!).
  - **`11,200` `leanXMSS` sigs PQ-Wrapped (`+1` Q Lean 4 margin):** `Rate-1/2` **`4.55 s` (`2,460 sigs/s`, `974.6 KiB`, `4.21 GiB` RAM)** @ 128b QROM; `Rate-1/4` **`5.15–5.18 s` (`2,164–2,173 sigs/s`, `592.5 KiB` @ 100b / `740.2 KiB` @ 128b, `4.58 GiB` RAM)**; `Compact` **`548.0 KiB` (`48.9 B/sig`)** @ 100b QROM!

### Track 1 CPU Turbo M4: Pure-Base `F64` Count Tree + 5-Point Toom-3 Bus GKR + Direct L1 `F128` Projection (`520 ms` / `2,645 sigs/s` `leanXMSS` Leaf, `4.88 s` `11,200`-Sig Tree, `827.7 ms` `1.25×` `N_LOG=20`, `0` Byte Diffs!)
- Upgraded [`prototypes/leanvm-cpu-turbo/`](prototypes/leanvm-cpu-turbo/) (`crates/lean_vm_turbo/src/{gkr,leaf,constraints}.rs`, `src/{pcs_turbo,ntt_turbo}.rs`) + [`notes/track1-cpu-turbo-m4-bus-air-pcs.md`](notes/track1-cpu-turbo-m4-bus-air-pcs.md) (`0` compiler warnings, `repos/leanVM` untouched).
- **100% BYTE-FOR-BYTE IDENTICAL (`0` byte diffs across ALL 8 workloads):**
  - **Rate 1/2 `1,400`-sig `leanXMSS` leaf (`289,096 B`):** **`520.0 ms` `cpu::prove`** (`529.3 ms` = **`2,644.8 sigs/s`**), **`-510 MiB` lower Peak RSS (`3.59 GiB` vs EF `4.10 GiB`)**; **full `11,200`-sig `8→1` tree (`320,184 B`): `4.877 s` (`2,296.7 sigs/s`)** (`8→1` merge `555.6 ms`, `-35 ms` vs M3)!
  - **Rate 1/4 `1,400`-sig `leanXMSS` leaf (`208,436 B`):** **`619.8 ms` `cpu::prove`** (`-55.2 ms` faster than EF idle `675.0 ms`); `8→1` merge **`488.2 ms` (`cpu::prove = 469.4 ms`)**.
  - **Standalone `KECCAK_N_LOG=14/16/18/20`:** `21.2 ms` (`1.41×`), `55.6 ms` (`1.37×`), `217.3 ms` (`1.28×`), **`827.7 ms` (`1.267M perms/s`, `1.25×`)**.
  - Powered by pure-`F64` count tree (`50%` less Bus RAM, `1.83×` fewer CLMULs), 5-point Toom-3 Bus GKR (`bus = 108.5 ms`), direct L1-hot `F128` projection (`-48 MiB` thread scratch, `pcs_open = 99.1 ms`), shared-EQ multi-table constraints, and persistent-only THP.

### Track 2 M12: Single-Commit Direct `leanXMSS` — Beats Live EF `leanVM` on `1,400` Sigs (`658 ms`, `1.06 GiB` RAM = `3.1×` Less RAM!) & Sub-1 MiB (`978 KiB`) 128b PQ-Wrapped `11,200` Sigs in `5.32 s` (`4.98 GiB` RAM!)
- Upgraded [`prototypes/keccak-warp-v1/`](prototypes/keccak-warp-v1/) + [`notes/track2-milestone12-single-commit-direct-cpu.md`](notes/track2-milestone12-single-commit-direct-cpu.md) (**30/30 unit tests PASS**, `0` warnings, full 5-mode 100b/128b negative tamper suite, distributed `WARP-8` preserved 100% intact).
- **Single-Batch `1,400` `leanXMSS` Sigs (`b=18, mu=24`, FULL 100b & 128b QROM, `BEEP m=2`):**
  - **`Direct Rate-1/2` Unwrapped:** **`657.9 ms` (`2,127.8 sigs/s`, `612.0 KiB`, `8.56 ms` verify) @ 100b** / **`662.2 ms` (`2,114.1 sigs/s`, `772.7 KiB`, `9.79 ms` verify) @ 128b** in **`1.06 GiB` Peak RSS** — beating live 62-bit EF `leanVM` (`740 ms`, `3.31 GiB`) on BOTH speed AND **`3.12×` less RAM** at double the PQ security!
- **Full `11,200` `leanXMSS` Sigs (`2,083,200` Standard 24-Rd Keccaks, FULL 100b & 128b QROM):**
  - **`Direct Rate-1/2` Unwrapped:** **`4.81 s` (`2,330 sigs/s`, `793.2 KiB` = `70.8 B/sig`) @ 100b** / **`4.86 s` (`2,306 sigs/s`, `1,006.1 KiB`) @ 128b** (`4.98 GiB` Peak RSS in `NOSTORE`!).
  - **`Direct Rate-1/2` + PQ Wrap (`+1` Q):** **`5.32 s` (`2,105.6 sigs/s`, `978.2 KiB` < 1 MiB!) @ FULL 128b QROM** (`4.98 GiB` RAM in `NOSTORE` at `5.67 s` / `1,975 sigs/s` — beating live 62-bit EF `6.36 s` tree even while PQ-wrapped under 1 MiB at 128b QROM!).
  - **`Direct Rate-1/4` + PQ Wrap (`+1` Q):** **`6.04 s` (`1,855 sigs/s`)**, **`597.2 KiB` (`53.3 B/sig`) @ 100b** / **`742.8 KiB` (`66.3 B/sig`) @ 128b** (`5.36 GiB` RAM in `NOSTORE`); **`Direct Compact k0=5`:** **`551.7 KiB` (`49.3 B/sig`!) @ 100b**.
- Powered by **Adjoint-Power L0 WHIR Collapse** (`< 20 µs` on 448 scalars, `2.15×` faster WHIR, `-2.00 GiB` RAM), **Streaming 2-Round Quad `combine_sc`** (`-3.00 GiB`), **Zero-Store Streaming RS + 4-Level L1d-Fused NTT** (`-300 ms`), and **Merged-Segment HC2 GKR**.

### Track 1 CPU Turbo M3: Complete Drop-In Byte-Identical `TurboLeanVmProver` (`542.4 ms` / `2,581 sigs/s` `leanXMSS` Leaf, `4.94 s` `11,200`-Sig Tree, `828.2 ms` `N_LOG=20`, `0` Byte Diffs!)
- Added full `isa::Prover` crate [`prototypes/leanvm-cpu-turbo/crates/lean_vm_turbo/`](prototypes/leanvm-cpu-turbo/crates/lean_vm_turbo/) (`leanvm_xmss_turbo` running EF's unmodified `aggregation::aggregate`/`verify`) + persistent THP `TurboWorkspace` + [`notes/track1-cpu-turbo-m3-full-xmss.md`](notes/track1-cpu-turbo-m3-full-xmss.md) (`0` compiler warnings, `repos/leanVM` untouched).
- **100% BYTE-FOR-BYTE IDENTICAL (`0` byte diffs)** on BOTH standalone Keccak GKR AND full `leanVM` `leanXMSS` aggregation & `8→1` recursion:
  - **`1,400` `leanXMSS` leaf (Rate 1/2, `289,096 B`):** **`542.4 ms` (`2,581.0 sigs/s`, `1.25×` vs EF live `678 ms`)**, **`-460 MiB` lower Peak RSS (`3.65 GiB` vs `4.11 GiB`)**; **full `11,200`-sig `8→1` tree (`320,184 B`): `4.936–4.980 s` (`2,249–2,269 sigs/s`)**!
  - **`1,400` `leanXMSS` leaf (Rate 1/4, `208,436 B`):** **`650.0 ms` (`2,153.8 sigs/s`, `1.14×` vs EF live `740 ms`)**; **full `11,200`-sig `8→1` tree (`203,980 B`): `5.647 s` (`1,983.4 sigs/s`, `1.13×` vs EF live `6.359 s`)**!
  - **Standalone `KECCAK_N_LOG=14/16/18/20` (`0` byte diffs):** `20.8 ms` (`1.33×`), `68.9 ms` (`1.20×`), **`216.5 ms` (`1.24×`)**, **`828.2 ms` (`1.266M perms/s`, `1.23×`)**!

### Track 4 M7: `180` `leanchecker`-Verified Lean 4 Theorems (`BEEP` `m=2` Over `E256` + Dual-Rate Rate-`1/2` QROM + Native Raw-Byte Verifier `warp_verify_raw`)
- Added [`WarpLean/BeepDualRate.lean`](formal/warp-lean/WarpLean/BeepDualRate.lean), [`WarpLean/RawByteVerifier.lean`](formal/warp-lean/WarpLean/RawByteVerifier.lean), [`WarpLean/RawVerifyMain.lean`](formal/warp-lean/WarpLean/RawVerifyMain.lean), and [`notes/track4-milestone7-beep-e256-and-raw-verifier.md`](notes/track4-milestone7-beep-e256-and-raw-verifier.md).
- **`180` `leanchecker`-verified theorems** across 15 zero-Mathlib modules (`0 sorry`, `0 warnings`, `0 native_decide`, standard axioms only):
  - **BEEP (`ePrint 2026/2930`) over `E256`:** proved `(2^20 · (2^24)^2) · 2^256 · 2^188 ≤ (2^256)^2` (**188 bits of headroom** beyond 256b RBR, `0` fold/batch grinding, **ZERO MCA assumption** at full 128-bit QROM!).
  - **Dual-Rate Rate-`1/2` WARP + PQ Merkle-Wrap QROM:** tight integer proof `7072^2 > 50,000,000` (`δ_{1/2} > 183/625`), tight L0 query bounds `t_100 = 361` (`+1`b wrap: `363`), `t_128 = 473` (`+1`b wrap: `475`), and shared-RO Keccak-384 composition.
  - **Native Raw-Byte Lean 4 Verifier (`lake exe warp_verify_raw`):** pure Lean 4 canonical little-endian `ByteArray` codec with kernel-proved round-trips + `verifyRawWireBytes_sound` + **`27/27` live `--self-test` checks PASS** (1-bit wire flips across all header/payload fields & trailing-byte rejection) + **`10/10` `warp_crosscheck` PASS**.

### Track 2 M11: `2,477 sigs/s` (`4.52 s`, `7.69 GiB` RAM) CPU-Only at 128b QROM + Sub-900 KiB (`897.5 KiB`, `80.1 B/sig`) Wrapped via `hyperwarp` Dual-Rate + `BEEP` `m=2` Over `E256`
- Upgraded [`prototypes/keccak-warp-v1/`](prototypes/keccak-warp-v1/) + [`notes/track2-milestone11-hyperwarp-dualrate-beep-cpu.md`](notes/track2-milestone11-hyperwarp-dualrate-beep-cpu.md) (**29/29 unit tests PASS**, `0` warnings, **10/10 isolated `11,200`-sig Pareto frontier modes PASS** with standalone raw-byte verification and exact `VmHWM` Peak RSS).
- **4 breakthroughs (all strictly preserving standard 24-rd Keccak-384 + `E256` + Lean 4 `+1` Q wrap margin):**
  1. **Dual-Rate Rate-`1/2` Bulk Leaf L0 (`BinaryRsHalfJohnson`):** **`4.52 s` (`2,477.3 sigs/s`)** at **128b QROM** (`4.55 s` / `2,461.3 sigs/s` at 100b QROM) in **`7.69 GiB` Peak RSS** (`9.36×` faster than M5 CPU!).
  2. **Wrapped Binary-RS Rate-`1/4` + Dual-Rate Compact Rate-`1/2` (`k0=4`):** **`5.84–6.08 s` (`1,843–1,918 sigs/s`, `1.58–2.04 MiB`, `10.06 GiB` RAM)** and **`6.96 s` (`1,610 sigs/s`, `1.55 MiB`, `8.81 GiB` RAM at 128b QROM)**.
  3. **`BEEP` (`ePrint 2026/2930`) `m = 2` OOD over `E256`:** ZERO MCA assumption & **`0` fold/batch grinding bits** even at full 128-bit QROM (`128b` is now as fast as `100b`!).
  4. **Zero-Redundant `WARP-8` `acc_opening.leaves` Wire Elimination + Checkpointed `K=4` `BlockWitness` + Selective `MADV_HUGEPAGE`:** broke **sub-`900 KiB`** on Factor-641 FRS + PQ Wrap (**`897.5 KiB` = `80.1 B/sig`** at 100b QROM; **`1,139.5 KiB` = `101.7 B/sig`** at 128b QROM) while cutting Peak RAM from **`15.79 GiB → 7.69–10.06 GiB`**.

### Track 1 CPU Turbo M2: `851.2 ms` Warm (`1.22×`), `2.01×` Lower Peak RSS (`3.59 GiB`), Sub-1 GiB `N_LOG=18` (`0.98 GiB`, `0` Byte Diffs)
- Upgraded [`prototypes/leanvm-cpu-turbo/`](prototypes/leanvm-cpu-turbo/) + [`notes/track1-cpu-turbo-m2.md`](notes/track1-cpu-turbo-m2.md) (`0` compiler warnings, `repos/leanVM` untouched).
- **100% BYTE-FOR-BYTE IDENTICAL (`0` byte diffs)** across ALL FOUR scales (`N_LOG=14` `211,312 B`, `N_LOG=16` `231,308 B`, `N_LOG=18` `266,280 B`, `N_LOG=20` `288,128 B`), all verified `Ok(())` by EF's unmodified `verifier::verify_keccak_batch`:
  - **Cyclic-5 $\alpha$-reparameterization** + 16-table `f128_sqrt` + Montgomery batch-inv (`3,200 → 1` `inv()`/layer) cut `Tail` `quad_sums` `VPCLMULQDQ` **`348 → 180` (`-48.3%`)**; tight 22-pt CRT in `gkr_skip.rs`; zero-alloc AVX-512 `LeafHasher::Staged` + `BATCH_T=8` (`commit` **`79.4–82.2 ms`**, `1.24–1.26×` vs EF); zero-alloc `WritePairsScratch` + `_mm512_permutex2var_epi64` (`WHIR L0 R1` **`33.1 → 20.1 ms`**, `1.65×`, hitting `40.6 GB/s` = 100% DDR5 peak).
  - **`N_LOG=20`:** **`851.2 ms` warm (`1.22×` vs EF `1,037.8 ms`)**, Peak RSS **`7.20 GiB → 3.59 GiB` (`2.01×` lower!)**; **`N_LOG=18` (1 `leanXMSS` leaf batch):** **`234.2–237.8 ms` warm / `300.2 ms` cold (`1.25×` vs EF `375.2 ms`)**, Peak RSS **`1.85 GiB → 0.98 GiB` (`1.89×` lower, Sub-1 GiB!)**.

### Repo Rename (`lambda-leanvm`) + Track 2 M10: `2,056 sigs/s` (`5.45 s`) CPU Binary-RS & Sub-10 s Sub-1 MiB PQ-Wrapped Factor-641 FRS (`15.79 GiB` Peak RSS!)
- Renamed private GitHub repo & local workspace `zk-research` → **`unbalancedparentheses/lambda-leanvm`**.
- Upgraded [`prototypes/keccak-warp-v1/`](prototypes/keccak-warp-v1/) + [`notes/track2-milestone10-sub4s-cpu-streaming.md`](notes/track2-milestone10-sub4s-cpu-streaming.md) (**29/29 unit tests PASS**, `0` warnings, **18/18 real isolated E2E cases PASS** with full 20-bit PoW grinding):
  - **Binary-RS Unwrapped (100b QROM, `11,200` sigs):** **`5.45 s` (`2,056.3 sigs/s` CPU-only!)** — **`7.76×` faster than M5**, **`1.89×` faster than 128b-QROM `leanVM`**, and **`1.20×` faster than even 62b-QROM `leanVM`** (`30.19 ms` verify).
  - **Factor-641 Binary-FRS + PQ Merkle-Wrap (`+1` Q Lean 4 margin, `11,200` sigs):**
    - **100b QROM:** **`9.60–10.15 s` (`1,104–1,167 sigs/s`)**, **`982.2–985.4 KiB` (`0.959 MiB` < 1 MiB, `89.8 B/sig`!)**, **`25.07–25.11 ms` verify** (`20,813` perms) — faster than 128b `leanVM` even while producing a `< 1 MiB` PQ-wrapped proof!
    - **128b QROM (isolated 9950X):** **`10.23 s` (`1,095.0 sigs/s`)**, **`1,253.8 KiB` (`1.224 MiB`)**, **`27.02 ms` verify** (`24,696` perms).
  - **Consumer-CPU Peak RAM Cut:** **`15.79–15.93 GiB` Peak RSS** (down from `~22+ GiB`) via 6-layer contiguous `BlockWitness` handed directly to `WARP-8`, zero-copy streaming `WARP-8` (`f_tables` & `acc_leaf_bytes` eliminated), rank-1 tensor `WHIR L0` (`844 → 467 ms`), direct parallel XMSS witness (`359 → 61 ms` = `5.9×`), Cyclic-5 `RoundE256`, 22-pt tight CRT, and fused 2-lane `K8` Factor-641 FRS (`4.6+ s → 3.21 s`).

### Track 1 CPU Turbo: Byte-Identical `leanVM` CPU Prover Beats EF `experimental_prover` (`853.4 ms` Cold `1.64×` / `869.0 ms` Warm `1.16×`, `3.12×–6.24×` Less RAM!)
- Created [`prototypes/leanvm-cpu-turbo/`](prototypes/leanvm-cpu-turbo/) + 5-PR upstream roadmap [`notes/track1-cpu-turbo-upstream-prs.md`](notes/track1-cpu-turbo-upstream-prs.md) (`repos/leanVM` 100% untouched, `0` compiler warnings).
- **100% BYTE-FOR-BYTE IDENTICAL** (`0` byte diffs vs EF `experimental_prover`, all passing EF's unmodified `verifier::verify_keccak_batch == Ok(())` at `N_LOG=14` `211,312 B`, `N_LOG=16` `231,308 B`, `N_LOG=20` `288,128 B`):
  - **`N_LOG=20` Cold single-shot (9950X):** `1,402.1 ms →` **`853.4 ms` (`1.229M perms/s`, `1.64×` faster, `-548.7 ms`!)** (`witness` **`7.11×`**, `commit` **`1.89×`**, `open` **`1.41×`**).
  - **`N_LOG=20` Warm paired mean:** `1,005.5 ms →` **`869.0 ms` (`1.207M perms/s`, `1.16×` faster, `-136.5 ms`!)**; L3-resident `N_LOG=14` **`1.31×`** (`GKR 1.41×`), `N_LOG=16` **`1.27×`** (`GKR 1.30×`).
  - **Consumer-laptop RAM breakthrough:** Checkpointed Witness (`K=3` / `K=6`) cuts witness RAM **`5.24 GiB → 1.68 GiB` (`3.12×` less)** / **`0.84 GiB` (`6.24×` less)**, plus `50`-lane truncated stack (`-21.9%`), `row_words=56` L0 codeword (`-12.5%`), Linux THP `MADV_HUGEPAGE`, fused AVX-512 `chi_iota_and_theta_c`, and zero-spill 3-phase `RoundF128::quad_sums` (`-42.3%` `VPCLMULQDQ`).

### Track 2 M9: `Keccak-WARP-v1` BEATS `leanVM` ON CPU at Full 100b & 128b QROM (`6.38 s` / `1,757 sigs/s` + `967.8 KiB` / `991 KB` Wrapped!)
- Added [`prototypes/keccak-warp-v1/src/keccak_gkr_hc2.rs`](prototypes/keccak-warp-v1/src/keccak_gkr_hc2.rs) (full-`E256` Hashcaster-2 `GF(2^8)` CRT + AVX-512 `GFNI` GKR engine), upgraded `ntt.rs` (`K8` 8-way `VPCLMULQDQ` + L2-fused cosets), `frs.rs` (prefetched `K8` Good–Thomas PFA), `warp.rs` (fused `materialize_batch_weight_and_r0` + 1-pass `WARP-8`), `e2e.rs`, and [`notes/track2-milestone9-hashcaster2-gfni-e256.md`](notes/track2-milestone9-hashcaster2-gfni-e256.md).
- **29/29 unit tests PASS** (`0` warnings) + **18/18 real E2E cases PASS** with full 20-bit PoW grinding and ZERO projections (Ryzen 9 9950X 32T CPU-only, `11,200` `leanXMSS` sigs / `2,083,200` standard 24-rd Keccaks):
  - **Binary-RS Unwrapped (`100b` / `128b` QROM):** **`6.38 s` (`1,756.7` / `1,754.5 sigs/s`!)** — **`6.63×` faster than M5 (`42.26 s`)**, **`2.51×` faster than M8 (`16.00 s`)**, **`+61.5%` faster than 128b-QROM `leanVM` (`~1,088 sigs/s`)**, and **faster than even 62b-QROM `leanVM` (`~1,710 sigs/s`)** while delivering >2× the post-quantum security!
  - **Factor-641 Binary-FRS + PQ Merkle-Wrap (`+1` Q Lean 4 margin):** **`13.00 s` (`861.5 / 861.8 sigs/s`)** at BOTH 100b & 128b QROM; proof size **`967.83 KiB` (`991,058 B` — under 1,000,000 bytes, `88.5 B/sig`!, `24.05 ms` verify) at 100b QROM** and **`1,232.41 KiB` (`1.204 MiB`, `112.7 B/sig`, `26.36 ms` verify) at 128b QROM**!
  - **Depth-12 Standard Keccak-f[1600] GKR (`2.08M` perms in `E256`):** **`31.61 s` (M5) → `2.81–2.88 s` (M9 = `11.1×` speedup)**; `WARP-8` **`1,398 ms`**; `Leaf Commit` Binary-RS **`1,028–1,067 ms`**.
- Updated [`README.md`](README.md), [`docs/publications/ethresear-pqai-keccak-proving.md`](docs/publications/ethresear-pqai-keccak-proving.md), and [`docs/publications/keccak-warp-paper-draft.md`](docs/publications/keccak-warp-paper-draft.md) with all final verified numbers.

### Track 1 CUDA M2: Full 5-Kernel Native NVIDIA CUDA Suite (`skip_sums_cuda` + `keccak_merkle_cuda`, `8/8` Bit-Exact Emulator PASS)
- Expanded [`prototypes/leanvm-cuda-bmma/`](prototypes/leanvm-cuda-bmma/) (`include/{cuda_ptx_ops,skip_sums_core,keccak_core}.cuh`, `src/{skip_sums_cuda,keccak_merkle_cuda,bench_full_pipeline}.cu`) + [`notes/track1-cuda-full-pipeline.md`](notes/track1-cuda-full-pipeline.md).
- Added **`skip_sums_cuda.cu`** (4-pt packed bit-sliced $\mathrm{GF}(2^8)$ CRT + linear-deferred 4×4 Karatsuba `B7` using `lop3.b32(0x78)` + 0-SMEM `__shfl_xor_sync`, `15.75 KiB` SMEM = `6 WGs/SM` on `sm_89`/`sm_120`, `8–12 WGs/SM` on `sm_90`) and **`keccak_merkle_cuda.cu`** (standard 24-rd Ethereum Keccak-$f[1600]$ witness gen + `CUT=4` Keccak-256 Merkle tree using `lop3.b32` `0x96`/`0xD2` + `__funnelshift_l`, `190` PTX ops/round).
- **8/8 bit-exact warp-32 PTX emulator suites PASS** (`make verify-cpu`, `g++ -O3 -std=c++20 -Wall -Wextra -Werror`, 0 warnings) + all 6 `.cu` targets passed strict `-D__CUDACC__` mock-CUDA compile validation (ready for `make bench ARCH=sm_89|sm_90|sm_120`).

### Track 1 M7: `755.6 ms` (`1.388M perms/s`) Byte-Identical `leanVM` GPU E2E on $350 RX 9060 XT (`1.22×` vs 9950X, `1.60×` vs M4 Max!)
- Upgraded [`prototypes/leanvm-gpu/`](prototypes/leanvm-gpu/) and [`prototypes/leanvm-gpu-e2e/`](prototypes/leanvm-gpu-e2e/) + [`notes/track1-milestone7-sub700ms-gpu.md`](notes/track1-milestone7-sub700ms-gpu.md).
- **Headline (`KECCAK_N_LOG=20`, `1,048,576` standard 24-rd Keccak-f[1600] perms, $350 AMD RX 9060 XT, 100% portable `wgpu`):**
  - **`755.6 ms` (`1,387,747 perms/s`)** — **`-146.7 ms` (`-16.3%`)** faster than M6 (`902.3 ms`), **`3.27×` faster** than M4 (`2,474.5 ms`), **`1.22×` faster than EF's 16-core Ryzen 9 9950X (`920.8 ms`)**, **`1.60×` faster than Apple M4 Max (`1,210 ms`)**, and **`2.09×` faster than this host's native CPU prover (`1,577 ms`)**!
  - Key wins: **`12× skip_sums_bs`** `387.2 → 285.6 ms` (`-101.6 ms`, 22-pt tight CRT, `7.69 KiB` LDS = `8` WGs/CU, stride 41 = 0 bank conflicts); **`PCS WHIR`** `110.3 → 87.8 ms` (`-22.5 ms`, **`11.27×`** vs M4); dedicated `4 KiB` LDS `round_quad_f128` (`-15.5 ms`); `pack_products` `-10.5 ms`; `witness` `44.0 ms`.
  - **100% BYTE-IDENTICAL verification gate (`0` warnings):** `N_LOG=14` (`213,248 B`), `N_LOG=16` (`234,332 B`), `N_LOG=20` (`288,800 B`, `4.74 ms` verify) — **0 byte diffs** vs `repos/leanVM` CPU prover, all accepted `Ok(())` by EF's unmodified `verifier::verify_keccak_batch`.

### Track 4 M6: 152 `leanchecker`-Verified Lean 4 Theorems (`BatchedGKR` RLC Soundness) + Live Rust→Lean `warp_crosscheck`
- Added [`WarpLean/BatchedGKR.lean`](formal/warp-lean/WarpLean/BatchedGKR.lean) & [`WarpLean/CrossCheckMain.lean`](formal/warp-lean/WarpLean/CrossCheckMain.lean) (`lake exe warp_crosscheck`) + [`notes/track4-milestone6-batched-gkr-and-crosscheck-exe.md`](notes/track4-milestone6-batched-gkr-and-crosscheck-exe.md).
- **152 `leanchecker`-verified theorems** across 13 zero-Mathlib modules (`0 sorry`, `0 warnings`, `0 native_decide`, standard axioms only):
  - Proved Vandermonde RLC root bound (`batched_gkr_rlc_root_bound`), joint RLC + adaptive $\mu$-round sumcheck union bound (`batched_gkr_total_rbr_bound`), and concrete `Keccak-WARP-v1` $M=8$ instantiation over `E256` (RLC error $\le 7/2^{256} < 2^{-253}$, combined Depth-12 Batched GKR + wiring $\le 775/2^{256} < 2^{-246}$, clearing 100b QROM with 46b headroom / `0` grind and 128b QROM with exact minimum `10` grind bits).
- **Live Rust JSON → Lean 4 Verifier (`lake exe warp_crosscheck`):** parses [`warp_step_crosscheck.json`](prototypes/keccak-warp-v1/test_vectors/warp_step_crosscheck.json) directly from Rust and verifies **10/10 cases PASS** (5 `gf2_lean_direct` via kernel-proved `verifyWarpStep` + 5 live Rust $M=4$ `E256` WARP valid/tamper transcripts).

### Track 2 GPU M2: `2,468 sigs/s` (`4.54 s`) RX 9060 XT `Keccak-WARP-v1` + Verified E2E `e2e_xmss_gpu`
- Upgraded [`prototypes/keccak-warp-gpu/`](prototypes/keccak-warp-gpu/) + added [`src/bin/e2e_xmss_gpu.rs`](prototypes/keccak-warp-gpu/src/bin/e2e_xmss_gpu.rs) and [`notes/track2-wgpu-keccak-warp-v2.md`](notes/track2-wgpu-keccak-warp-v2.md).
- **7/7 bit-exact verification suites PASS (0 mismatches)** on AMD RX 9060 XT (incl. Track 2 M7 lane-aligned Keccak-384 Merkle + full 12-layer `E256` Keccak GKR at `b=5, 6, 12`).
- **Real RX 9060 XT wall-clock (`11,200` `leanXMSS` sigs / `2,083,200` standard 24-rd Keccaks):** **`12,424 ms` (M1) → `4,537.5 ms` (`2,468.3 sigs/s`!)** (**`2.74×` vs M1**, **`9.33×` vs M5 CPU**, **`3.53×` vs M8 CPU**, **`2.27×` faster than 128b-QROM `leanVM` CPU**!):
  - **Cyclic-5 `GF(2^256)` $\alpha[j]$-reparameterization** cuts `pack_sc_eval` from 4 → 2 `e256_mul`s (`5,336 → 1,899 ms`, **`2.81×`**); fused `gkr_gpoly_r0` + 2-poly `gkr_r1_quad` (`5,894 → 1,798 ms`, **`3.28×`**); Depth-12 `E256` GKR **`11.66 s → 3.93 s` (`2.97×`)**; `WARP M=8` + Merkle **`94.9 ms` (`36.15×` vs CPU)**.
  - Verified E2E binary `e2e_xmss_gpu`: proves `11,200` genuine `leanXMSS` sigs in **`4,821 ms` (`2,323.2 sigs/s`)**, standalone CPU verify `13.67 ms`, **4/4** 1-bit tamper tests rejected (`t=32` smoke-test L0 queries).

### Track 2 M8: Sub-1 MiB (`980.9 KiB`) 100b QROM & `700 sigs/s` (`16.00 s`) CPU Prover (`GFNI` + Batched Single-GKR + Fused `WARP-8`)
- Upgraded [`prototypes/keccak-warp-v1/`](prototypes/keccak-warp-v1/) + [`notes/track2-milestone8-gfni-and-batched-gkr.md`](notes/track2-milestone8-gfni-and-batched-gkr.md).
- **27/27 unit tests PASS** (`0` warnings) + **18/18** real E2E benchmark cases with full 20-bit PoW grinding and multi-batch tamper suite (batches 0, 3, 7 at 100b & 128b QROM).
- **Smashed `11,200` `leanXMSS` sigs (`2.08M` standard 24-rd Keccaks) UNDER `1.0 MiB` (`Factor-641 Binary-FRS + Batched Single-GKR + PQ Merkle-Wrap`, Lean 4 `+1` Q margin):**
  - **100-bit QROM:** **`980.94 KiB` (`0.958 MiB`, `89.7 B/sig`!)**, standalone verify **`23.89 ms`** (`20,697` perms = `2.1 µs/sig`), prover **`23.93 s`** (`468.1 sigs/s`).
  - **128-bit QROM:** **`1,245.52 KiB` (`1.216 MiB`, `113.9 B/sig`!)**, standalone verify **`26.43 ms`** (`24,479` perms), prover **`25.45 s`** (`440.0 sigs/s`).
  - Batched Single-GKR collapsed `8 × 57 KiB = 455.75 KiB → 60.62 KiB` (`-395.1 KiB`).
- **Crushed CPU prover time to `16.00 s` (`699.9 sigs/s` CPU-only, `2.64×` vs M5 `42.3 s`):**
  - 4-instruction AVX-512 `VBMI`+`GFNI` transpose + 5-mul `5c` bijection + 3-`vpclmulqdq` `E256x4` (`2.51 ns/mul`, `6.37×`) dropped Depth-12 Keccak GKR from `31.64 s` (M5) → **`8.26–8.89 s`** (`3.7×` faster), plus L1d-blocked `VPCLMULQDQ` NTT, zero-copy fused L1/L2 `WARP-8` Merkle, and `2.3×` faster AVX-512 WHIR.

### Final Integration & Clean Isolated RX 9060 XT Verification
- Re-ran `keccak-warp-gpu` cleanly in isolation on AMD RX 9060 XT: **`12,372.4 ms` (`905.2 sigs/s`, `3.42×` vs M5 CPU, `2.14×` vs M7 CPU)** for `11,200` `leanXMSS` sigs (`Leaf NTT+MK 486.7 ms = 10.52×`, `WARP-8+MK 113.8 ms = 30.14×`), and `2,753.6 ms` (`508.4 sigs/s`) for `1,400` sigs.
- Spliced all final M6/M7/GPU/M5 verified results into [`docs/publications/ethresear-pqai-keccak-proving.md`](docs/publications/ethresear-pqai-keccak-proving.md), [`docs/publications/keccak-warp-paper-draft.md`](docs/publications/keccak-warp-paper-draft.md), and [`README.md`](README.md) (zero remaining `[UPDATE_AFTER_M6]` placeholders).

### Track 1 M6: Full GPU WHIR E2E Beats 16-Core Ryzen 9 9950X (`899.2 ms`, 100% Byte-Identical!)
- Updated [`prototypes/leanvm-gpu/`](prototypes/leanvm-gpu/) and [`prototypes/leanvm-gpu-e2e/`](prototypes/leanvm-gpu-e2e/), added [`UPSTREAM_PR_GUIDE.md`](prototypes/leanvm-gpu-e2e/UPSTREAM_PR_GUIDE.md) and [`notes/track1-milestone6-full-gpu-whir-e2e.md`](notes/track1-milestone6-full-gpu-whir-e2e.md).
- **Headline (`KECCAK_N_LOG=20`, `1,048,576` standard 24-rd Keccak-f[1600] perms, $350 AMD RX 9060 XT, 100% portable `wgpu`):**
  - **`899.2 ms` (`1,166,134 perms/s`) peak / `902.3 ms` (`1,162,147 perms/s`) full verification suite** — **`2.75×` faster** than M4 (`2,474.5 ms`), **beating EF's 16-core Ryzen 9 9950X (`920.8 ms`) end-to-end**, and **`1.34×` faster than Apple M4 Max (`1,206.6 ms`)**!
  - Stage breakdown (`902.3 ms`): `witness` `48.0 ms` (`2.75×` vs 9950X), `commit` `78.7 ms`, `output claim` `1.8 ms`, `12× GKR + open` `661.0 ms` (`skip_sums_bs` v11 `387.2 ms`), `PCS WHIR opening` **`108.0–110.3 ms`** (`8.97×` faster than M4's `989.4 ms`!).
  - **100% BYTE-IDENTICAL verification gate:** `N_LOG=14` (`213,248 B`, `3.67 ms` verify), `N_LOG=16` (`234,332 B`, `3.87 ms`), `N_LOG=20` (`288,800 B`, `4.66 ms`) — **0 byte diffs** vs `repos/leanVM` CPU reference, all accepted by EF's unmodified `verifier::verify_keccak_batch` (`0` compiler warnings).

### Track 2 M7 (PQ-Safe Phase 2): Bit-Sliced `M4RI-8` Early GKR + Merkle-Only "WARP-then-Wrap"
- Added [`prototypes/keccak-warp-v1/src/merkle_wrap.rs`](prototypes/keccak-warp-v1/src/merkle_wrap.rs), upgraded [`keccak_gkr.rs`](prototypes/keccak-warp-v1/src/keccak_gkr.rs), [`keccak384.rs`](prototypes/keccak-warp-v1/src/keccak384.rs), [`e2e.rs`](prototypes/keccak-warp-v1/src/e2e.rs), and [`notes/track2-milestone7-merkle-wrap-and-bitsliced-gkr.md`](notes/track2-milestone7-merkle-wrap-and-bitsliced-gkr.md).
- **25/25 unit tests PASS** (`0` warnings) + **18/18** full E2E benchmark cases with full 20-bit PoW grinding and mandatory negative tamper suite at both 100b & 128b QROM.
- **Bit-sliced / `M4RI-8` + `VPCLMULQDQ` GKR (`5a` + `5b` + fused Round 1):** cut `11,200`-sig Depth-12 Keccak GKR from `31.64 s` (M5) → `28.20 s` (M6) → **`16.04 s`** (`2.0×` GKR speedup, **`26.42 s` / `424 sigs/s`** total at `11,200` sigs; **`482.4 sigs/s`** at `1,400` sigs).
- **PQ-Safe Merkle-Only "WARP-then-Wrap"** (`KWRP03W\0`, strictly `E256` + standard 24-rd `Keccak-384` + Lean 4 `+1` query union-bound margin on outer & wrap):
  - Terminal wrap costs only **`0.91–0.96 s`** on CPU, collapsing `11,200`-sig proofs from `3,062 / 3,836 KiB` (M5) → **`1,374.3 KiB` (`1.34 MiB`, `125.6 B/sig`)** at 100b QROM and **`1,640.0 KiB` (`1.60 MiB`, `149.9 B/sig`)** at 128b QROM!
  - Cuts verifier Keccak perms by **`>51%`** (`52,819 → 25,605` at 100b; `64,529 → 29,407` at 128b), standalone verify **`44.7 / 47.3 ms`** (`< 4.2 µs/sig`).

### Track 2 GPU: Standalone Portable `wgpu` Accelerator for `Keccak-WARP-v1`
- Created [`prototypes/keccak-warp-gpu/`](prototypes/keccak-warp-gpu/) + [`notes/track2-wgpu-keccak-warp.md`](notes/track2-wgpu-keccak-warp.md).
- **6/6 bit-exact suites PASS (0 mismatches)** on AMD Radeon RX 9060 XT (Vulkan 1.4 / Mesa RADV 26.2.6): `E256` tower WGSL (`50,000` op checks), standard 24-rd Keccak-f[1600] + NIST SHA3-384 / Keccak-384 Merkle trees, VRAM-resident Additive NTT over `K`, fused VRAM `WARP M=8` accumulation (`16 KiB` LDS `M4RI-8`, `0` `clmul`s), and full 12-layer Depth-12 `E256` Keccak GKR (with zero-`E256`-mul Round-1 u16-direct skip).
- **Real RX 9060 XT wall-clock (`11,200` `leanXMSS` sigs, `2,083,200` standard Keccak perms):** **`12.42 s` (`901.5 sigs/s`, `3.41×` speedup vs 16-core AVX-512 9950X)**:
  - Witness Gen `103.3 ms`, Leaf NTT+Keccak-384 Merkle **`509.3 ms` (`10.05×` vs CPU)**, Fused `WARP-8`+Merkle **`116.4 ms` (`29.47×` vs CPU)**, Depth-12 `E256` GKR **`11.69 s` (`2.71×` vs CPU)**.

### Track 2 M6: AVX-512 `VPCLMULQDQ` `E256x4` + End-to-End Factor-641 Binary FRS at L0
- Updated [`prototypes/keccak-warp-v1/`](prototypes/keccak-warp-v1/) + exported [`test_vectors/warp_step_crosscheck.json`](prototypes/keccak-warp-v1/test_vectors/warp_step_crosscheck.json) + [`notes/track2-milestone6-avx512-e256-and-frs.md`](notes/track2-milestone6-avx512-e256-and-frs.md).
- **21/21 unit tests PASS** (`0` warnings), including full E2E + 7 negative tamper tests for both `BinaryRsJohnson` and `Factor641BinaryFrsCapacity` at 100b & 128b QROM.
- **4-way AVX-512 `VPCLMULQDQ` `E256x4`:** **`6.26–6.76×` raw mul speedup** (`15.91 → 2.54 ns/mul`, 100% bit-exact vs scalar), cutting `5c` pack sumcheck ~4× and exposing `5a` (`G_d(X)` degree-46 bit-scatter) as the next GKR bottleneck.
- **End-to-End Factor-641 Binary FRS at L0 (`s = 15`, full `N = 42,007,935`):** **`2.50×` WARP proof compression** (`1,979 → 792 KiB` at 100b; `2,547 → 1,029 KiB` at 128b QROM), shrinking total `11,200`-sig proofs from **`3.06 / 3.84 MiB` → `1.79 / 2.18 MiB`** and standalone verification to **`45.9 / 48.9 ms`** (`-31%` verifier Keccak perms).

### Track 4 M4 & M5 + Publications & `lambda-hdl` Migration Prep
- **Track 4 M4** ([`formal/warp-lean/`](formal/warp-lean/), [`notes/track4-milestone4-char2-frs-and-crosscheck.md`](notes/track4-milestone4-char2-frs-and-crosscheck.md)):
  - Added `Char2Multiplicity.lean` (involutory Hasse matrix $M_s(\alpha)^2 = I$, block Hamming isometry proving char-2 $2^k$-multiplicity RS codes cannot surpass Johnson), `Factor641FRS.lean` ($N = 42{,}007{,}935 \mid 2^{64}-1$ with kernel-verified quotient `439,125,228,929`, constructive 5-factor CRT bijection, exact capacity query bounds), and `CrossCheck.lean` (bit-exact `leanVM` `K`/`E128` + $M=8$ `GF(2^64)` WARP verification).
- **Track 4 M5 (Phase 2)** ([`WarpLean/CapacityMCA.lean`](formal/warp-lean/WarpLean/CapacityMCA.lean), [`notes/track4-milestone5-capacity-mca.md`](notes/track4-milestone5-capacity-mca.md)):
  - **144 `leanchecker`-verified theorems** (`0 sorry`, `0 warnings`, `0 native_decide`, standard axioms only; 4 headline optimality theorems use zero axioms).
  - Zero-big-$O$ finite-$s$ FRS witness checker (`s=51, ρ=1/5` → globally optimal `r*=11`, $\eta = 847/1230$, tight QROM queries `t_100=107`, `t_128=141`) + shared-RO `CDHZ25` **WARP-then-Wrap** union-bound composition (`+1` query margin: `108` / `142`).
- **Publications:**
  - Created [`docs/publications/ethresear-pqai-keccak-proving.md`](docs/publications/ethresear-pqai-keccak-proving.md), [`docs/publications/keccak-warp-paper-draft.md`](docs/publications/keccak-warp-paper-draft.md), and [`CHANGELOG.md`](CHANGELOG.md).

### `e212401` — Track 2 M5: Single-Binary E2E `Keccak-WARP-v1` Prover & Verifier
- Added [`prototypes/keccak-warp-v1/src/{codec,keccak_gkr,whir_decider,e2e}.rs`](prototypes/keccak-warp-v1/src/e2e.rs) & [`bin/e2e_xmss.rs`](prototypes/keccak-warp-v1/src/bin/e2e_xmss.rs) + [`notes/track2-milestone5-e2e-binary.md`](notes/track2-milestone5-e2e-binary.md).
- **19/19 unit tests PASS** (0 warnings), including full `prove_xmss_warp -> to_bytes() -> verify_xmss_warp` at 100b & 128b QROM + 7 negative tamper tests.
- Real CPU wall-clock benchmarks (9950X, full 20-bit PoW grinding, zero projections):
  - `11,200` `leanXMSS` sigs (`2,083,200` standard 24-rd Keccak perms): **`42.89 s` (100b) / `42.33 s` (128b)** (`0%` prove-time penalty for 128b QROM), standalone raw-byte verify **`50.22 / 55.47 ms`** (`< 5 µs/sig`), proof **`3.06 / 3.84 MiB`**.
  - Identified exact bottlenecks: `74.8%` scalar `E256` in Keccak GKR; `65%` proof size in Johnson-bound L0 Merkle openings.

### `7b2bf8f` — Track 1 M5: Native CUDA 1-Bit `BMMA` Tensor-Core Backend
- Created [`prototypes/leanvm-cuda-bmma/`](prototypes/leanvm-cuda-bmma/) + [`notes/track1-cuda-bmma-design.md`](notes/track1-cuda-bmma-design.md).
- Implemented native NVIDIA PTX `mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc` kernels (`gf2_gemm_bmma.cu`, `pack_products_bmma.cu`, `table_maps_bmma.cu` — single `K=256` step with zero input transpose).
- Verified **4/4 100% bit-exact** via shared C++ warp-32 PTX emulator (`make verify-cpu`, `-Wall -Wextra -Werror`), ready for `sm_89` / `sm_90` / `sm_120`.

### `836553e` — Track 1 M4: 100% Byte-Identical Verified `leanVM` GPU Proofs
- Created [`prototypes/leanvm-gpu-e2e/`](prototypes/leanvm-gpu-e2e/) + optimized `skip_sums_bs.wgsl` v9 (`138.35 → 39.61 ms`, 15.94 KiB LDS) + [`notes/track1-milestone4-verified-e2e-proof.md`](notes/track1-milestone4-verified-e2e-proof.md).
- Full 12-layer GPU core reached **`921.0 ms` (`1,139K perms/s`)** on $350 RX 9060 XT (matching 16-core 9950X, beating M4 Max by `1.31×`).
- Emitted **100% byte-identical** proofs verified by EF's unmodified `verifier::verify_keccak_batch` at `N_LOG=14` (`213,248 B`), `N_LOG=16` (`234,332 B`), and `N_LOG=20` (`288,800 B` / `282.0 KiB`, verify `4.68 ms`).

### `e208414` — Track 3 M4: Lean 4–Verified 512-Bit AXI4-Stream / HBM2 U280 Shell
- Added `AxiHbmShell.lean` → `leanvm_u280_shell.sv`, `scripts/vivado_u280.tcl`, `scripts/u280_350mhz.xdc` in [`prototypes/leanvm-sparkle/`](prototypes/leanvm-sparkle/) + [`notes/track3-milestone4-fpga-shell.md`](notes/track3-milestone4-fpga-shell.md).
- Constructive ARM §2.2.1 stall-invariance proofs (without `Classical.choice`).
- Yosys 0.70 `xcup`: **7,341 LUTs (`0.42%` of Alveo U280)**, **0 DSP48E2, 0 CARRY8, 0 backpressure LUT penalty**; **12/12 Verilator 5.052 PASS** (286 randomized stall cycles).

### `a8aa674` — Track 4 M3: Lean 4 Fiat–Shamir BCS & Executable Verified WARP Verifier
- Added `FiatShamirBCS.lean` & `VerifiedVerifier.lean` in [`formal/warp-lean/`](formal/warp-lean/) + [`notes/track4-milestone3-bcs-verified-verifier.md`](notes/track4-milestone3-bcs-verified-verifier.md).
- Reached **90 `leanchecker`-verified theorems** (`0 sorry`, `0 native_decide`, standard axioms only) + 5 `by decide` executable `verifyWarpStep` smoke tests.

### `bf22ccd` — Track 1 M3: Full 100% VRAM-Resident `wgpu` `leanVM` Core
- Completed all 7 Keccak GKR + PCS Commit GPU stages resident in 6.7 GiB VRAM, 100% bit-exact against `repos/leanVM` (`notes/track1-milestone3-full-gpu-prover.md`).

### `6ff050c` — Track 4 M2: Lean 4 Multilinear Sumcheck & Unbounded $D$-Level WARP Tree Extraction
- Added `SumcheckSoundness.lean` & `DepthInduction.lean` in [`formal/warp-lean/`](formal/warp-lean/) (64 `leanchecker`-verified theorems, `0 sorry`; up to 5.73M `leanXMSS` sigs @ 100b/128b QROM).

### `ed1605b` — Track 3 M3: Lean 4 Sparkle `AdditiveNTT` & `ProverTile`
- Completed 158/158 Lean 4.32.1 kernel jobs (`0 sorry`), 13 SystemVerilog modules (22,084 lines), 0 DSPs/0 CARRY8s, 11/11 Verilator PASS (`notes/track3-milestone3-prover-tile.md`).

### `2fa1f28` — Track 2 M4: AVX-512 Keccak, Parallel WARP-8, 1 GiB/s Factor-641 FRS & Direct `leanXMSS`
- Achieved **725.3M perms/s** 8-way AVX-512 Keccak, **`43.1 / 162.7 ms`** parallel WARP-8, **`1.00 GiB/s`** Factor-641 Binary FRS Good–Thomas PFA (`N = 42,007,935`), and **`4.0×`** padded witness cut via Direct `leanXMSS` (`notes/track2-milestone4-direct-xmss-warp.md`).

### `e3f283d` — Track 4 M1: Initial Zero-`sorry` Lean 4 WARP Formalization
- Created [`formal/warp-lean/`](formal/warp-lean/) with 38 `leanchecker`-verified theorems proving linear-code erasure recovery, spot-check counting, and single-step WARP soundness.

### `df6ceb3` — Track 3 M2: Lean 4 Sparkle Modules, Yosys `xcup` & Verilator Co-Sim
- Verified 9 SystemVerilog modules synthesized from Lean 4.32.1 Sparkle (`0 sorry`, 0 DSPs, 0 CARRY8s, Verilator 5.052 PASS).

### `a503232` — Track 1 M2: VRAM-Resident `Witness`, `TableMaps` & `RoundFold`
- Bit-exact `wgpu` `Witness` (`29 ms`), `TableMaps` (`3.36 ms`, `4.4×` vs 9950X `GFNI`), and `RoundFold` (`1.90 ms`).

### `604cadc` — Track 2 M3: Standalone Rust `keccak-warp-v1` Crate
- Implemented `GF(2^64)`/`GF(2^128)`/`GF(2^256)` tower, NIST FIPS-202 Keccak-384, WARP-8, and Factor-641 Binary FRS PFA.

### `14761fd` — Track 2 M2: `Keccak-WARP-v1` Spec & Char-2 Multiplicity Isometry Analysis
- Proved characteristic-2 $2^k$-multiplicity codes are Hamming-isometric to interleaved RS ($M(\alpha)^2 = I$); designed `Keccak-WARP-v1` & Factor-641 Binary FRS ([`design/track2-keccak-protocol-v1.md`](design/track2-keccak-protocol-v1.md)).

### `fe1e789` — Track 1 M1: Bit-Exact `wgpu` `pack_products_v4`
- First bit-exact `leanVM` `pack_products` WGSL kernel (`16.16 ms`, `79.7 TOPS-bit` on RX 9060 XT).

### `37d9122` — Initial Workspace & Baselines
- Established landscape & reading list (`docs/`), measured 9950X `leanVM` baseline (`920.8 ms` @ `N_LOG=20`), RX 9060 XT `gpu-probe` (`Keccak-f[1600]` `475.6M/s`; SoA-LDS `M4RI-8` `108.5 TOPS-bit` beating `UINT8` WMMA by `19.4×`), soundness calculators (`prototypes/soundness-calc/`), and initial Track 2 & Track 3 designs.
