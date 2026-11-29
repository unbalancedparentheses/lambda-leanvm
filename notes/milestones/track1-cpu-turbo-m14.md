# Track 1 CPU Turbo — Milestone 14: Persistent CCD Dynamic Work-Stealing Pipelined `8→1` Engine (`3.910 s/tree` / `2,864 sigs/s` Rate `1/2`, `4.576 s/tree` / `2,447 sigs/s` Rate `1/4`, `0` Byte Diffs!)

**Date:** 2026-11-28  
**Host:** AMD Ryzen 9 9950X (16C / 32T Zen 5, AVX-512F/BW/VBMI/GFNI/VPCLMULQDQ, dual 32 MiB CCD L3, 123 GiB DDR5, CPU-only)  
**Strict Invariants Preserved:**
- **`repos/leanVM/` is 100% untouched** (`git -C repos/leanVM status --short` empty).
- **`0` byte differences (`turbo_proof.to_bytes() == ef_proof.to_bytes()`)** verified on BOTH leaf and full `8→1` recursion proofs across Rate `1/2` (`320,184 B`) and Rate `1/4` (`203,980 B`), Standard & PGO!
- **Every single leaf and `8→1` root proof** produced by the persistent pipeline is verified `Ok` by EF's unmodified `aggregation::verify`.
- **`0` compiler warnings** on native AVX-512 (`10/10` unit tests PASS) AND non-AVX-512 `x86-64-v3` (`5/5` unit tests PASS).

---

## 1. Headline Full Warm-vs-Warm `leanXMSS` `8→1` Results (`0` Byte Diffs)

| Workload (Warm vs. Warm, `0` Byte Diffs) | Original EF `leanVM` (Stock Seq) | EF in Same CCD Pipeline | **`TurboLeanVmProver` M14** | Speedup vs EF Stock (vs EF Pipelined) | Peak RSS (Workers) |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **Rate `1/2` `8→1` Sustained — `4`-Worker CCD (`8×11,200 = 89,600` sigs)** | `5.119–5.263 s` (`2,128–2,188 /s`) | `4.553 s/tree` (`2,460 /s`) | **`3.910 s/tree` Std (`2,864 /s`!) / `3.917 s/tree` PGO (`2,859 /s`)** *(12 trees / `134,400` sigs: `3.918 s/tree`, `2,859 /s`)* | **`1.31×–1.35×` (`+676 to +736 /s`)** *(+405 /s = `1.16×` vs EF piped!)* | **`15.72–15.73 GiB`** *(vs EF `16.26 GiB`)* |
| **Rate `1/2` `8→1` Sustained — `2`-Worker CCD Low-RAM (`4×11,200 = 44,800` sigs)** | `5.119–5.263 s` (`2,128–2,188 /s`) | `4.715 s/tree` (`2,375 /s`) | **`3.945 s/tree` Std (`2,839 /s`!) / `3.974 s/tree` PGO (`2,818 /s`)** | **`1.30×–1.33×` (`+651 to +711 /s`)** *(+464 /s = `1.20×` vs EF piped!)* | **`8.06–8.07 GiB`** *(vs EF `8.21 GiB`)* |
| **Rate `1/4` `8→1` Sustained — `2`-Worker CCD `phys_only=1` (`4×11,200 = 44,800` sigs)** | `5.401–5.431 s` (`2,062–2,074 /s`) | `5.189 s/tree` (`2,159 /s`) | **`4.576 s/tree` PGO (`2,447 /s`!)** | **`1.18×–1.19×` (`+373 to +385 /s`)** *(+289 /s = `1.13×` vs EF piped!)* | **`6.17 GiB`** *(vs EF `6.60 GiB`)* |

---

## 2. What Changed in Milestone 14

1. **Persistent Multi-Worker CCD Dynamic Work-Stealing Pipelined `8→1` Engine (`crates/lean_vm_turbo/src/bin/leanvm_xmss_turbo.rs`):**
   - Spawns `W ∈ {2, 4, 8}` persistent CCD-pinned worker processes ONCE (`PIPELINE_TREES=N`, `PIPELINE_WORKERS=W`, `PIPELINE_PROVER=turbo|ef`), eliminating all per-tree process startup, warmup, and cross-CCD synchronization barriers.
   - **Priority dynamic work-stealing:** Whenever a tree's 8 leaves finish, its `8→1` recursion (`REC`) is pushed to the front of the queue so the very next idle worker executes `8→1` recursion strictly inside a single CCD's 32 MiB L3 cache (cutting `8→1` rec CCD-time from `968 ms` cross-CCD down to **`857 ms` on `W=2`** and **`1,620 ms` / `405 ms` equiv on `W=4`**!) while other workers immediately start leaves of the next tree.
   - **Full-CPU drain tail (`PIPELINE_PARENT_TAIL=1` default):** When only the final tree's `8→1` recursion remains and all other workers are idle, the coordinator executes it across all 16 cores (`475–505 ms` vs `857–1,650 ms` single-worker), minimizing finite-batch drain overhead.
   - **RAM-backed `/dev/shm` IPC handoff** (`ipc_temp_dir`) for zero-disk-I/O leaf proof handoff (`~289 KiB`), plus tuning env forwarding (`WITNESS_K`, `BUS_TWO_ROUNDS`, `CCD_PROVER`).
   - **Apples-to-apples EF support (`PIPELINE_PROVER=ef`):** Runs unmodified `ExperimentalProver` through the exact same persistent CCD scheduler so comparisons are 100% fair.

2. **`8→1` Recursion Profiling in [`scripts/build_pgo.sh`](../scripts/build_pgo.sh):**
   - Upgraded PGO profile collection from leaf-only to full `CONCURRENT_LEAVES=2` (`8` leaves + `8→1` recursion), cutting PGO `W=4` `1-CCD rec` to `1,620.0 ms` and `parent_tail_rec` to `475.0 ms` (Rate `1/2`) / `420.3 ms` (Rate `1/4`).

3. **Empirical Discipline — Experiments Tested & Rejected (Zero Bloat Kept):**
   - **`WITNESS_K ∈ {1, 2, 3, 4, 6, 12}` sweep:** Confirmed `K=3` remains optimal for `8→1` throughput (`W=2`: `K=3` `2,774–2,839 /s` vs `K=4` `2,740 /s` vs `K=6` `2,698 /s`; `K=1` regressed `+18 ms`/leaf from `630 MiB` DRAM traffic).
   - **`W=8` (`2C`/worker):** `2,660 sigs/s` (`30 GiB`) — 4 workers sharing a 32 MiB CCD L3 (`8 MiB`/worker) thrashed L3; `W=4 SMT` (`2` workers/CCD, `16 MiB` L3/worker) is the exact Zen 5 throughput sweet spot (`2,859–2,864 sigs/s`), while `W=2` (`1` worker/CCD, `32 MiB` L3/worker) is the low-RAM sweet spot (`2,818–2,839 sigs/s` at `8.06 GiB`).
   - **`gkr_products` tiled `4×4` & `gkr_skip` unrolled 3-pair `vpternlogq`:** Alternating A/B showed neutral `prod` and slight `skip` register-pressure regression (`+2–3%`); both cleanly reverted.
   - **`MALLOC_CONF="thp:always,dirty_decay_ms:60000"`:** Neutral (`2,817` vs `2,826 /s`) because all large Turbo buffers already use explicit `MADV_HUGEPAGE`.

---

## 3. Reproducible Commands

```bash
cd leanvm-cpu-turbo
cargo build --release --offline -p lean_vm_turbo --bin leanvm_xmss_turbo

# Peak throughput: 4-worker CCD pipeline (8 x 11,200 = 89,600 sigs, 0-byte-diff check vs EF)
RATE=1 XMSS=1400 PIPELINE_TREES=8 PIPELINE_WORKERS=4 ./target/release/leanvm_xmss_turbo

# Low-RAM (~8 GiB): 2-worker CCD pipeline (4 x 11,200 = 44,800 sigs, 0-byte-diff check vs EF)
RATE=1 XMSS=1400 PIPELINE_TREES=4 PIPELINE_WORKERS=2 ./target/release/leanvm_xmss_turbo

# Apples-to-apples EF baseline in the exact same 4-worker CCD pipeline
RATE=1 XMSS=1400 PIPELINE_TREES=8 PIPELINE_WORKERS=4 PIPELINE_PROVER=ef ./target/release/leanvm_xmss_turbo
```
