# Track 1 CPU Turbo — Milestone 15: Continuous Phase-Staggered CCD Streaming Pipeline & NT-Streamed `AIR` (`3.814 s/tree` / `2,936 sigs/s` Rate `1/2`, `4.559 s/tree` / `2,456 sigs/s` Rate `1/4`, `0` Byte Diffs!)

**Date:** 2026-11-28  
**Host:** AMD Ryzen 9 9950X (16C / 32T Zen 5, AVX-512F/BW/VBMI/GFNI/VPCLMULQDQ, dual 32 MiB CCD L3, 123 GiB DDR5, CPU-only)  
**Strict Invariants Preserved:**
- **`repos/leanVM/` is 100% untouched** (`git -C repos/leanVM status --short` empty).
- **`0` byte differences (`turbo_proof.to_bytes() == ef_proof.to_bytes()`)** verified on BOTH leaf and full `8→1` recursion proofs across Rate `1/2` (`320,184 B`) and Rate `1/4` (`203,980 B`), Standard & PGO!
- **Every single leaf and `8→1` root proof** produced in the continuous stream is freshly computed and verified `Ok` by EF's unmodified `aggregation::verify`.
- **`0` compiler warnings** on native AVX-512 (`10/10` unit tests PASS) AND non-AVX-512 `x86-64-v3` (`5/5` unit tests PASS).

---

## 1. Headline Full Warm-vs-Warm `leanXMSS` `8→1` Results (`0` Byte Diffs)

| Full `8→1` Workload (Warm vs. Warm, `0` Byte Diffs) | Original EF `leanVM` (Stock Warm) | EF in Same Continuous CCD Pipeline | **`TurboLeanVmProver` M15** | Speedup vs EF Stock (vs EF Pipelined) | Peak RAM (Workers) |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **Rate `1/2` — `4`-Worker CCD Continuous (`8×11,200 = 89,600` sigs, `stagger=400ms`)** | `5.119–5.263 s/tree` (`2,128–2,188 /s`) | `4.473 s/tree` (`2,504 /s`) | **`3.814 s/tree` (`2,936.4 /s`!)** *(12 trees / `134,400` sigs: **`3.826 s/tree` / `2,927.4 /s`**)* | **`1.34×–1.38×` (`+748 to +808 /s`)** *(`1.17×` / `+432 /s` vs EF piped!)* | **`15.73 GiB`** *(vs EF `16.49 GiB`, `-778 MiB`!)* |
| **Rate `1/2` — `2`-Worker CCD Low-RAM Continuous (`8×11,200 = 89,600` sigs, `stagger=420ms`)** | `5.119–5.263 s/tree` (`2,128–2,188 /s`) | `4.715 s/tree` (`2,375 /s`) | **`3.910–3.922 s/tree` (`2,856–2,864 /s`!)** | **`1.31×–1.35×` (`+676 to +736 /s`)** *(`1.21×` / `+489 /s` vs EF piped!)* | **`8.07 GiB`** *(vs EF `8.21 GiB`)* |
| **Rate `1/4` — `2`-Worker CCD `phys_only=1` Continuous (`8×11,200 = 89,600` sigs, PGO)** | `5.401–5.431 s/tree` (`2,062–2,074 /s`) | `5.243 s/tree` (`2,136 /s`) | **`4.559 s/tree` (`2,456.4 /s`!)** | **`1.18×–1.19×` (`+382 to +394 /s`)** *(`1.15×` / `+320 /s` vs EF piped!)* | **`6.17 GiB`** *(vs EF `6.63 GiB`, `-471 MiB`!)* |

---

## 2. What Changed in Milestone 15

1. **Zero-Drain Continuous Phase-Staggered CCD Streaming Pipeline (`crates/lean_vm_turbo/src/bin/leanvm_xmss_turbo.rs`):**
   - Added `PIPELINE_CONTINUOUS=1` continuous streaming mode: runs `warmup_trees + n_trees + lookahead` in one unbroken stream and measures exact steady-state wall-clock between completion of the last warmup `8→1` root proof and the `n_trees`-th measured `8→1` root proof, achieving **`99.93%` scheduling efficiency** (`3,814 ms/tree` measured vs `3,811.6 ms/tree` raw worker mean — completely eliminating the `~100 ms/tree` finite-batch drain tail!).
   - Added `PIPELINE_STAGGER_MS` initial worker phase staggering (`400 ms` on `W=4`, `420 ms` on `W=2`): prevents all 4 workers from hitting DDR5-bound stages (`commit`/`Bus`/`PCS`) in lockstep while leaving DDR5 idle during pure-CPU `keccak_gkr`, boosting `W=4` from `2,916.9 → 2,936.4 sigs/s`!
   - Added `CCD_THREADS_PER_WORKER` physical-core-first CPU pinning (e.g. `12T = 8P + 4SMT` per CCD on `W=2` pushed low-RAM `W=2` to **`2,864.2 sigs/s`** at `8.07 GiB`!).
   - Supported `PIPELINE_PROVER=ef` in the exact same continuous staggered harness for 100% apples-to-apples warm-vs-warm comparisons.

2. **Non-Temporal Streaming Stores in `AIR` (`crates/lean_vm_turbo/src/constraints.rs`):**
   - Added `write_stream_or_norm` (`_mm512_stream_si512` guarded by `Stream::new()` for automatic `_mm_sfence()` on drop, zero-warning portable fallback on `x86-64-v3`) in `expand` (`state_v`, `state_l`) and `fold_base_left_and_message_inner` (`out`) when buffer size exceeds `8 MiB`, eliminating RFO DRAM reads on the last remaining non-streamed large-buffer stage in the VM.

3. **Empirical Discipline — Experiments Tested & Reverted (Zero Bloat Kept):**
   - **Residue-major `4.16 KiB` `SkipScratch` with `102.4 KiB` pre-transposed buffer (`src/gkr_skip.rs`):** `-0.6 ms` on 16C, but `+4.3 ms` slower on `4C SMT` (`85.0` vs `80.2 ms`) from `102.4 KiB` L2 transpose bounce; cleanly reverted.
   - **Lowering `leaf`/`gkr`/`pcs` NT streaming cutoff from `32 MiB → 8 MiB`:** `32 MiB` decisively beat `8 MiB` on `W=4` (`avg leaf 1,683` vs `1,719 ms`, `avg rec 1,607` vs `1,710 ms`) because `15–22 MiB` intermediate buffers (`c_fours_bg`, `ext_sixteens`, `L0 r4`) are immediately re-read on the very next round; cleanly reverted to `32 MiB`.
   - **Layer-materialization cache in `Keccak GKR`:** Bandwidth math showed writing `72 MiB × 8` steps (`576 MiB` DRAM) costs `~10 ms` vs `~2.2 ms` of L1d-hot `advance_u_avx512` recomputation; confirmed `K=3` on-the-fly advance is strictly superior.
   - **Commit/OOD fusion:** Checked protocol Fiat-Shamir ordering — `OOD` samples its evaluation point *after* absorbing the Merkle root (`ps.add_root(&root)`), so OOD cannot precede commitment without changing the verifier.
   - **`llvm-bolt` / `perf`:** Not installed on this NixOS host.

---

## 3. Reproducible Commands

```bash
cd leanvm-cpu-turbo
cargo build --release --offline -p lean_vm_turbo --bin leanvm_xmss_turbo

# Peak throughput: 4-worker CCD continuous streaming (12 x 11,200 = 134,400 sigs, 0-byte-diff check)
RATE=1 XMSS=1400 PIPELINE_TREES=12 PIPELINE_WORKERS=4 PIPELINE_CONTINUOUS=1 PIPELINE_STAGGER_MS=400 ./target/release/leanvm_xmss_turbo

# Low-RAM (~8 GiB): 2-worker CCD continuous streaming (8 x 11,200 = 89,600 sigs)
CCD_THREADS_PER_WORKER=12 RATE=1 XMSS=1400 PIPELINE_TREES=8 PIPELINE_WORKERS=2 PIPELINE_CONTINUOUS=1 PIPELINE_STAGGER_MS=420 ./target/release/leanvm_xmss_turbo

# Apples-to-apples EF baseline in the exact same continuous pipeline
RATE=1 XMSS=1400 PIPELINE_TREES=12 PIPELINE_WORKERS=4 PIPELINE_CONTINUOUS=1 PIPELINE_STAGGER_MS=400 PIPELINE_PROVER=ef ./target/release/leanvm_xmss_turbo
```
