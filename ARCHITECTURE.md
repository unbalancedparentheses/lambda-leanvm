# `lambda-leanvm` Architecture Map

Quick reference for `leanEthereum/leanVM` engineers showing **where each optimization lives**, how it maps back to upstream `repos/leanVM/`, and which pieces run on **all platforms**, on **x86-64 AVX-512** (`cfg(turbo_avx512)`), on **x86-64 AVX2 + PCLMULQDQ** without AVX-512 (`cfg(turbo_avx2)`, Haswell and Zen 1 onward, using 256-bit VPCLMULQDQ where present; plus `cfg(turbo_avx2_gfni)` with GFNI, Intel Alder Lake and later) and on **aarch64 NEON** (`cfg(turbo_neon)`), all set by `leanvm-cpu-turbo/build.rs`. On AVX2 the AVX-512 kernels compile unchanged against `src/simd512.rs`, which provides the AVX-512 intrinsics they use over two YMM registers. Elsewhere (x86 without AVX2 + PCLMULQDQ, Intel Mac) the Turbo rows fall back to EF's `experimental_prover` code.

---

## 1. Drop-In CPU Prover (`leanvm-cpu-turbo/`)

All crates link directly against untouched `repos/leanVM/` (`verifier`, `isa`, `fiat_shamir_prover`, `experimental_primitives`, `experimental_parallel`, `experimental_pcs`, `experimental_keccak_gkr`, `aggregation`) and produce **100% bit-for-bit identical proofs (`0` byte differences)**.

| Upstream `repos/leanVM/` Crate / Module | Our Drop-In File(s) | Main Optimization(s) | Portability |
| :--- | :--- | :--- | :--- |
| `experimental_prover/pcs` (`l0`, `whir`, `open`, `ood`) | `leanvm-cpu-turbo/src/pcs_turbo.rs`<br>`leanvm-cpu-turbo/src/pcs_portable.rs` | **Zero-Write PCS L0 Round 1 (`Pairs::FoldedStack`)** fusing r1+r2 in L1d (eliminates `208–416 MiB` DRAM write), **planar `(lo, hi)` `F128` L0**, paired 2-row `PackedEq`, `dot_base_f64_pair`, warm-page `jemalloc`/THP reuse | AVX-512, AVX2 and NEON (`simd512` maps the AVX-512 subset onto two YMM or four NEON registers); on AVX2 an L0 codeword above 1 GiB is dropped and rebuilt on open, as EF does; other targets delegate to EF |
| `experimental_prover/pcs` (`ntt`, `merkle`) | `leanvm-cpu-turbo/src/ntt_turbo.rs` | **Zero-spill in-place 8-way AVX-512 Keccak-$f[1600]$** (`<= 31` live ZMMs), **branchless specialized Merkle leaf hashers** (`hash_leaves_x8_rw56_pad8` for L0, `hash_leaves_x8_rw32_pad0` for WHIR `L1..L4`), L3-resident pruned radix-8/4 NTT | AVX-512, AVX2 and NEON (AVX2 and NEON encode on EF's NTT; AVX2 hashes with EF's four-way AVX2 Keccak, NEON with the two-way `XAR` Keccak in `keccak_neon.rs`); other targets delegate to EF |
| `experimental_prover/keccak_gkr` (`witness`, `skip`, `tables`, `products`) | `leanvm-cpu-turbo/src/witness_turbo.rs`<br>`leanvm-cpu-turbo/src/gkr_skip.rs`<br>`leanvm-cpu-turbo/src/gkr_tables.rs`<br>`leanvm-cpu-turbo/src/gkr_products.rs`<br>`leanvm-cpu-turbo/src/gkr_turbo.rs`<br>(`*_portable.rs` fallbacks) | **Sparse `K=3` witness checkpointing** (`~3×` less Keccak witness RAM), **zero-spill pair-by-pair `SkipScratch`** (`1.53×`), **`2.75 KiB` L1d-hot `GFNI` `SkipEval`** + fused `Eval_s ∘ CRT`, **exact char-2 3-product Cyclic-5** (`-20%` muls), **zero-`s.acc` single-pass `ProductSums`**, quad-row `RowMapsF128`, VBMI `vpermb` staging, **L3-domain-local task shares** across Product/Skip/Tables/Tail (`src/l3.rs`) | AVX-512 / GFNI / VBMI, and AVX2 + GFNI through `simd512`; NEON runs `gkr_neon.rs` (byte-identical port of EF's GKR prover) with EF's witness; other targets delegate to EF |
| `experimental_prover/lean_vm_core` (`gkr`, `leaf`) | `leanvm-cpu-turbo/crates/lean_vm_turbo/src/gkr.rs`<br>`leanvm-cpu-turbo/crates/lean_vm_turbo/src/leaf.rs` | **Two-rounds-per-pass `4→1` Bus GKR** over `{0,1,x,x+1,∞}` (`t = F64(2)`, zero-CLMUL grid, `9`-mul 2D Karatsuba), **unreduced bilinear accumulators** (`-67%` field reductions), zero-UB `MaybeUninit` identity padding-skip, `init_groups` THP recycling | Two-round fold, grid and identity padding-skip: AVX-512, and AVX2 + PCLMULQDQ through `simd512` (`cfg(turbo_bus_vertical)`, set by `crates/lean_vm_turbo/build.rs`; `BUS_GKR=ef` runs EF's AVX2 Bus GKR instead); single-round path portable |
| `experimental_prover/lean_vm_core` (`constraints`) | `leanvm-cpu-turbo/crates/lean_vm_turbo/src/constraints.rs` | `State::BaseLeft` (`F64x8`) specialization, fused `expand` + `fold_and_message`, **NT streaming stores** (`_mm512_stream_si512` above `8 MiB`) | All platforms (NT stores AVX-512 only) |
| `experimental_prover/lean_vm_core` (`cpu/*`, `keccak`) | `leanvm-cpu-turbo/crates/lean_vm_turbo/src/cpu/{execute,layout,segments,trace,mod}.rs`<br>`leanvm-cpu-turbo/crates/lean_vm_turbo/src/keccak.rs` | **Per-PC pre-decoded `KeccakPcInfo` column fill**, zero-copy `Steps::take_steps` + fused fixups, direct-to-`q_keccak` placement | Execution / fixups / placement: all platforms (fused 24-round Keccak fill: AVX-512) |
| `lean_xmss` / `aggregation` tree driver | `leanvm-cpu-turbo/crates/lean_vm_turbo/src/bin/leanvm_xmss_turbo.rs` | **Cross-platform continuous phase-staggered multi-worker `8→1` pipeline** (`partition_ccd_workers`: multi-CCD AMD / single-LLC Intel Linux / macOS `parallel::set_num_threads`), priority `REC`-first work-stealing, `/dev/shm` IPC | **All platforms (AMD / Intel / macOS)** |

---

## 2. Hardware RTL (`hardware-wip/`, work in progress, built on `lambda-hdl`)

Experimental Lean 4 hardware RTL (`HExpr`/`HRule`/`HModule`, built on `lambda-hdl`) mirroring the CPU prover stages. Verified formally and in simulation; not yet run on an FPGA (status: [`hardware-wip/README.md`](hardware-wip/README.md)).

| Module (`hardware-wip/LeanVMHDL/`) | Mirrors CPU Prover Stage | Hardware Architecture |
| :--- | :--- | :--- |
| `FieldTower.lean` | `experimental_primitives` / `gkr.rs` | Pipelined `K = GF(2^64)` & `E = GF(2^128)` Karatsuba multipliers (`1 mul/cycle`) + **unreduced bilinear accumulator** (`-67%` reductions) |
| `AffineGFNI.lean` | `gkr_tables.rs` / `gkr_products.rs` / `gkr_skip.rs` | `8×8` affine byte-map (`GF2P8AFFINE`), 6-pt RMFE pack product, **exact 3-product Cyclic-5 `quad_sums`** (`-20%` `E`-muls), and compact `SkipEval` unit |
| `KeccakPipe.lean` | `ntt_turbo.rs` / `witness_turbo.rs` | 24-stage pipelined Keccak-$f[1600]$ (`1 perm/cycle`, 0-gate `rho`/`pi`) with **`K=3` sparse witness taps** (`r = 0,3,6,9,12,15,18,21`) + **branchless `rw56_pad8` / `rw32_pad0` Merkle leaf absorber** |
| `FoldedStackL0.lean` | `pcs_turbo.rs` (`Pairs::FoldedStack`) | **Zero-Write PCS L0 Round-1/Round-2 fused fold datapath** streaming directly from `F64` stack to planar `(lo, hi)` `F128` without an intermediate Round-1 HBM write |
| `BusGkr2Round.lean` | `crates/lean_vm_turbo/src/gkr.rs` | **Two-rounds-per-pass `4→1` Bus GKR engine** (`t = x = F64(2)` zero-mul grid eval, `9`-mul 2D Karatsuba, halving HBM passes) |
| `AdditiveNTT.lean` | `ntt_turbo.rs` | Pipelined `GF(2^64)` / `GF(2^128)` Cantor/additive NTT butterfly (`1 butterfly/cycle`) |
| `ProverTile.lean` & `AxiHbmShell.lean` | Full `leanVM` FPGA/ASIC Accelerator | Composed prover tile + `lambda-hdl` AXI4/HBM streaming shell with formal BMC / $k$-induction & Yosys/Verilator/CIRCT verification |

---

## 3. Upstream PR Patches (`upstream-prs/`)

Ready-to-apply surgical patches verified directly against untouched `repos/leanVM/` with `git -C repos/leanVM apply --check` — see [`upstream-prs/README.md`](upstream-prs/README.md).
