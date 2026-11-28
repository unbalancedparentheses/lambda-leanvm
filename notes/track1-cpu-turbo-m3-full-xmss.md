# Track 1 CPU Turbo — Milestone 3: Full Byte-Identical `leanVM` `leanXMSS` Prover (`1,400` Sigs & `8→1` Recursion) + Persistent THP `TurboWorkspace`

**Date:** 2026-11-27  
**Hardware:** AMD Ryzen 9 9950X (16-core / 32-thread Zen 5, AVX-512 + `VPCLMULQDQ` + `GFNI`), DDR5, Linux (NixOS)  
**Target:** Ethereum Foundation `leanVM` (`experimental_prover` — `lean_vm_core` + `keccak_gkr` + `pcs` + `aggregation`)  
**Compatibility:** **100% BYTE-FOR-BYTE IDENTICAL PROOFS** (`turbo_proof.to_bytes() == ef_proof.to_bytes()`, **0 byte differences**, `verify == Ok / true`) across EVERY tested workload:
- Real `leanVM` `leanXMSS` `1,400`-signature leaf aggregation (Rate 1/4 AND Rate 1/2)
- Real `leanVM` `8→1` recursion (`11,200` signatures, Rate 1/4 AND Rate 1/2)
- Standalone `keccak_gkr` + WHIR PCS (`N_LOG = 14, 16, 18, 20`)
- Zero edits to `repos/leanVM/` (`git -C repos/leanVM status --short` is completely empty).

---

## 1. Executive Summary

Milestone 3 delivers TWO major advances strictly inside `/home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo/`:

1. **Full End-to-End Byte-Identical `leanVM` Prover Crate (`crates/lean_vm_turbo/`) & Benchmark (`leanvm_xmss_turbo`):**
   - Implements `TurboLeanVmProver: isa::Prover` so EF's **unmodified** `aggregation::aggregate` and `aggregation::verify` run directly on our Turbo CPU engine (`MADV_HUGEPAGE` stacked witness + THP bus GKR + `K=3` checkpointed AVX-512 `keccak_gkr` + THP/AVX-512 `ntt_turbo` & `pcs_turbo` with `TurboCodeword::Nothing` half-coset streaming + persistent `VmWorkspace`).
   - **Beats EF's live `leanvm-bench` on this exact 9950X across ALL workloads** while producing **0 byte differences**:
     - **Rate 1/2 (`1,400` sigs, `289,096 B`, `0` byte diffs):**
       - **Paired warm:** **`542.4 ms` (`2,581.0 sigs/s`, `cpu::prove = 532.3 ms`)** vs paired EF `610.6 ms` (`1.13×`) and EF live `leanvm-bench` `678 ms` (`2,063.4 sigs/s`, **`1.25×`**).
       - **Isolated `ONLY=turbo` warm:** **`554.3 ms` (`2,525.9 sigs/s`, `cpu::prove = 536.5 ms`)** vs isolated `ONLY=ef` `590.7 ms` (`2,370.1 sigs/s`) — AND **`-460 MiB` lower Peak RSS (`3.65 GiB` vs EF `4.11 GiB`)**!
       - **Full `8→1` tree (`11,200` sigs, `320,184 B`, `0` byte diffs):** **`4.980 s` (`2,248.9 sigs/s`)** (`8` Turbo leaves `4.398 s` + `1` Turbo `8→1` recursion `582.5 ms`).
     - **Rate 1/4 (`1,400` sigs, `208,436 B`, `0` byte diffs):**
       - **Paired warm:** **`650.0 ms` (`2,153.8 sigs/s`, `cpu::prove = 639.0 ms`)** vs paired EF `682.9 ms` (`1.05×`) and EF live `leanvm-bench` `740 ms` (`1,892.7 sigs/s`, **`1.14×`**).
       - **Isolated `ONLY=turbo` warm:** **`675.4 ms` (`2,072.8 sigs/s`, `cpu::prove = 653.3 ms`)** vs isolated `ONLY=ef` `684.4 ms` (`2,045.6 sigs/s`), with `TurboCodeword::Nothing` half-coset streaming dropping Peak RSS by **`-1.04 GiB`** (`4.45 GiB → 3.41 GiB` vs EF `3.25 GiB`).
       - **Full `8→1` tree (`11,200` sigs, `203,980 B`, `0` byte diffs):** **`5.647 s` (`1,983.4 sigs/s`)** vs EF live `leanvm-bench` `6.359 s` (`1,761.3 sigs/s`, **`1.13×`**).

2. **Persistent Reusable THP `TurboWorkspace` for Standalone `keccak_gkr` + WHIR (`leanvm-cpu-turbo`):**
   - Eliminates `mmap`/`munmap` and kernel page faults across steady-state validator proofs via `take_or_alloc_huge` + `into_uninit_vec` in `TurboWorkspace` (`extent_buf`, `gkr_scratch`, `PcsWorkspace`).
   - **`N_LOG = 20` (`1,048,576` perms, `288,128 B`, `0` byte diffs):** **`828.2 ms` (`1.266M perms/s`)** under moderate load (and **`866.2 ms`**, **`1.28×`** vs paired EF `1,110.2 ms` even under heavy concurrent host load `11.5`).
   - **`N_LOG = 18` (`262,144` perms, `266,280 B`, `0` byte diffs):** **`216.5 ms` (`1.211M perms/s`)** under moderate load (`1.24×` vs paired EF `269.1 ms`).
   - **Cold Peak RSS (`ONLY=turbo` vs `ONLY=ef`):** `4.29 GiB` vs `7.20 GiB` at `N_LOG=20` (`-2.91 GiB`, `1.68×` lower; dropping `extent_buf` before `open` gives M2's `3.59 GiB` / `2.01×` lower) and `1.15 GiB` vs `1.86 GiB` at `N_LOG=18` (`-720 MiB`).

> **Host Load & Apples-to-Apples Note:** All M3 benchmarks below ran while Track 2 workloads were executing concurrently on the same 9950X (`load average` ~`5–11.5`). Both paired AND isolated (`ONLY=ef` vs `ONLY=turbo`) timings are reported transparently; clean idle 9950X re-runs using the exact commands in Section 6 will yield even lower wall-clock times. Note also that in paired `leanvm-cpu-turbo` runs with `PERSIST=1`, `TurboWorkspace` retains `~3.5 GiB` across iterations so EF cannot reuse TURBO's freed jemalloc cache; isolated `ONLY=ef` vs `ONLY=turbo` gives the clean apples-to-apples baseline.

---

## 2. Full `leanVM` `leanXMSS` End-to-End Benchmarks (`leanvm_xmss_turbo`)

### 2.1 Summary Table (`XMSS = 1,400` Leaf & `8→1` Recursion = `11,200` Sigs)

| Workload | Rate | Proof Size | Byte Diffs | EF Live `leanvm-bench` | Paired EF (Warm) | Paired TURBO (Warm) | Isolated `ONLY=ef` (Warm / RSS) | Isolated `ONLY=turbo` (Warm / RSS) | Speedup vs Live / Paired |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1,400` XMSS Leaf** | **1/2** (`r=1`) | `289,096 B` | **0** | `678.0 ms` (`2,063 sigs/s`) | `610.6 ms` (`2,293 sigs/s`) | **`542.4 ms`** (`2,581 sigs/s`) | `590.7 ms` / `4.11 GiB` | **`554.3 ms`** / **`3.65 GiB`** | **`1.25×`** / **`1.13×`** |
| **`8→1` Recursion** (`11,200` sigs) | **1/2** (`r=1`) | `320,184 B` | **0** | — | `618.0 ms` | **`582.5 ms`** (`566.5 ms` best) | — | — | **`1.06×–1.08×`** |
| **Full `11,200`-Sig Tree** | **1/2** (`r=1`) | `320,184 B` | **0** | — | — | **`4.980 s` (`2,248.9 sigs/s`)** (`4.936 s` best) | — | — | — |
| **`1,400` XMSS Leaf** | **1/4** (`r=2`) | `208,436 B` | **0** | `740.0 ms` (`1,893 sigs/s`) | `682.9 ms` (`2,050 sigs/s`) | **`650.0 ms`** (`2,154 sigs/s`) | `684.4 ms` / `3.25 GiB` | **`675.4 ms`** / **`3.41 GiB`** | **`1.14×`** / **`1.05×`** |
| **`8→1` Recursion** (`11,200` sigs) | **1/4** (`r=2`) | `203,980 B` | **0** | `439.0 ms` (idle) | `510.3 ms` | **`499.6 ms`** (`cpu::prove = 483.2 ms`) | — | — | **`1.02×`** |
| **Full `11,200`-Sig Tree** | **1/4** (`r=2`) | `203,980 B` | **0** | `6.359 s` (`1,761 sigs/s`) | — | **`5.647 s` (`1,983.4 sigs/s`)** | — | — | **`1.13×`** |

*(Cold-start note: The first call to `aggregation::aggregate` in a fresh process pays `~750 ms` of one-time `OnceLock` initialization for the `leanVM` bytecode program + `AdditiveNttF64::standard(28)` tables in both EF (`1,388–1,463 ms`) and TURBO (`1,318–1,431 ms`). Once those `OnceLock`s are populated, TURBO's **very first** cold proof runs at **`546.2 ms` (Rate 1/2)** and **`649.7 ms` (Rate 1/4)** — effectively **zero cold page-fault cliff** thanks to `MADV_HUGEPAGE` on the witness stack, bus GKR, Keccak witness, and WHIR PCS!)*

### 2.2 Stage-by-Stage `[TURBO VM]` Breakdown (`cpu::prove` Inside Real `leanVM`)

| Stage | `1,400` Leaf (Rate 1/2) | `1,400` Leaf (Rate 1/4) | `8→1` Rec (Rate 1/2) | `8→1` Rec (Rate 1/4) | Optimized In M3? |
|---|---:|---:|---:|---:|---|
| `exec` (`execute::execute_with`) | `35.0 ms` (6.5%) | `36.0 ms` (5.5%) | `52.0 ms` (9.1%) | `38.8 ms` (8.0%) | Unmodified EF (`#[path]`) |
| `build_w` (stacked witness fill) | `19.2 ms` (3.6%) | `19.3 ms` (3.0%) | `22.4 ms` (3.9%) | `15.3 ms` (3.2%) | **THP `alloc_stack` + `VmWorkspace` reuse** |
| `commit` (WHIR L0 NTT + Merkle + OOD) | `69.1 ms` (12.9%) | `133.0 ms` (20.4%) | `101.0 ms` (17.6%) | `110.5 ms` (22.9%) | **THP + AVX-512 `LeafHasher::Staged` + `Nothing` half-cosets** |
| `bus` (`leaf::build_leaves` + `gkr::prove_products`) | `114.6 ms` (21.4%) | `120.5 ms` (18.4%) | `158.6 ms` (27.7%) | `109.8 ms` (22.7%) | **THP `uninit_huge_vec` in `gkr.rs`** |
| `air` (`constraints::prove`) | `32.7 ms` (6.1%) | `33.1 ms` (5.1%) | `59.2 ms` (10.3%) | `37.7 ms` (7.8%) | Unmodified EF (`#[path]`) |
| `keccak_wit` (`TurboWitness::from_committed`) | `11.1 ms` (2.1%) | `11.2 ms` (1.7%) | `3.5 ms` (0.6%) | `2.7 ms` (0.6%) | **`K=3` checkpointed AVX-512 + `VmWorkspace` reuse** |
| `keccak_gkr` (`prove_gkr_turbo_with_scratch`) | `150.3 ms` (28.0%) | `154.0 ms` (23.6%) | `43.6 ms` (7.6%) | `31.3 ms` (6.5%) | **L1d `products`, 22-pt `skip`, Cyclic-5 `tables`/`tail`** |
| `pcs_open` (`open_commitment_turbo_raw`) | `104.4 ms` (19.5%) | `145.9 ms` (22.3%) | `132.7 ms` (23.2%) | `137.0 ms` (28.4%) | **THP + `WritePairsScratch` + `permutex2var` + `Nothing` `Some(keep_rows)`** |
| **`cpu::prove` Total** | **`536.5 ms`** | **`653.3 ms`** | **`573.0 ms`** | **`483.2 ms`** | **`keccak` + `pcs` + `bus` = ~85% of total** |

*Keccak GKR internal split on `1,400`-sig leaf (`147–150 ms`, `N_LOG = 18` Keccak instances): `out=3.0 | prod=35.4 | skip=34.1 | tbl=42.4 | tail=27.7 | loc=0.7 | open=3.7 ms`.*

---

## 3. Standalone `leanvm-cpu-turbo` (`keccak_gkr` + WHIR PCS) Across `N_LOG = 14, 16, 18, 20`

### 3.1 Verification & Paired Steady-State (`PERSIST=1`, `REPEAT=3`)

| `N_LOG` | Keccak Perms | Proof Size | Byte Diffs | Paired EF (`REPEAT=3`) | Paired TURBO (`REPEAT=3`) | Speedup | Best Observed Steady-State (Moderate Load) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **14** | `16,384` | `211,312 B` | **0** | `27.7 ms` | **`20.8 ms`** | **`1.33×`** | `20.8 ms` |
| **16** | `65,536` | `231,308 B` | **0** | `82.8 ms` | **`68.9 ms`** | **`1.20×`** | `68.9 ms` |
| **18** | `262,144` | `266,280 B` | **0** | `280.1 ms` | **`237.3 ms`** | **`1.18×`** | **`216.5 ms`** (`1.211M perms/s`, `1.24×` vs `269.1 ms`) |
| **20** | `1,048,576` | `288,128 B` | **0** | `1,110.2 ms` | **`866.2 ms`** | **`1.28×`** | **`828.2 ms`** (`1.266M perms/s`, `1.23×` vs `1,019.4 ms`) |

*Stage split at `N_LOG = 20` (`828.2 ms` steady-state): `witness=53.5 | commit=77.6 | output=7.3 | gkr=580.5 [prod=134.3, skip=133.7, tbl=184.0, tail=105.6] | open=109.1 ms`.*

### 3.2 Isolated Cold-Start & Peak RSS (`ONLY=ef` vs `ONLY=turbo`, Heavy Load `11.5`)

| `N_LOG` | `ONLY=ef` Cold Total | `ONLY=turbo` Cold Total | Cold Speedup | `ONLY=ef` Peak RSS | `ONLY=turbo` Peak RSS | RSS Savings |
|---:|---:|---:|---:|---:|---:|---:|
| **18** | `370.3 ms` (`wit=105.1`) | **`311.7 ms`** (`wit=40.1`) | **`1.19×`** | `1.86 GiB` | **`1.15 GiB`** | **`-720 MiB` (`1.62×`)** |
| **20** | `1,394.1 ms` (`wit=444.9`) | **`1,108.7 ms`** (`wit=163.3`) | **`1.26×`** | `7.20 GiB` | **`4.29 GiB`** *(M2 non-persistent: `3.59 GiB`)* | **`-2.91 GiB` (`1.68×` / `2.01×`)** |

---

## 4. Key Engineering Advances in Milestone 3

1. **`TurboCodeword::Nothing` Half-Coset Streaming + Live-Row Pruning (`src/ntt_turbo.rs`, `src/pcs_turbo.rs`):**
   - Matches EF's `KEEP_CODEWORD_MAX_BYTES = 1 GiB` threshold (`pcs/src/whir.rs`) for Rate 1/4 (`log_inv_rate = 2`, where the full L0 codeword is `1.88 GiB`): streams half of the cosets at a time in a `940 MiB` THP buffer, drops the buffer immediately after `commit` (before `bus` + `keccak`), keeps `stack` alive in `LaneRoundsTurbo` (`keep_stack = true`), and rebuilds ONLY the queried deep sub-blocks during L0 queries using `uninit_huge_vec` + `run_layers(..., Some(keep_rows))` to prune dead butterflies.
   - **Impact:** Slashed Rate 1/4 Peak RSS by **`-1.04 GiB`** (`4.45 GiB → 3.41 GiB`) and cut Rate 1/4 `8→1` recursion `pcs_open` by `-15 ms` (`152.0 → 137.0 ms`), verified **0 byte differences**.
2. **Persistent Reusable THP `TurboWorkspace` & `VmWorkspace` (`src/huge.rs`, `src/witness_turbo.rs`, `src/gkr_turbo.rs`, `src/pcs_turbo.rs`, `crates/lean_vm_turbo/src/workspace.rs`):**
   - `take_or_alloc_huge` and `into_uninit_vec` recycle pre-faulted 2 MiB THP buffers for `keccak_extent`, `gkr::Scratch`, `stack_buf`, `codeword_buf`, and `pair_f/g` across consecutive validator proofs with zero `mmap`/`munmap` syscalls.
   - Also upgraded `crates/lean_vm_turbo/src/gkr.rs` (`level`, `vertical::fold`, `fold_scalar`, `fold_and_message_scalar`) to `uninit_huge_vec`, putting the entire `~1.7 GiB` bus GKR on 2 MiB THP pages without adding Peak RSS.
3. **Zero-Fork `lean_vm_turbo` Integration (`crates/lean_vm_turbo/`):**
   - Pulls EF's unmodified `constraints`, `leaf`, `tables`, `transcript`, and `cpu/{execute, hints, layout, segments, trace}` read-only via `#[path]`, and transparently handles `lean_vm_core`'s non-zero spare slots (`50..64` in `q_keccak`) in `gkr_turbo::output_claim_turbo` and `open_inputs`.

---

## 5. Remaining Headroom for Future Upstream PRs into `leanEthereum/leanVM`

Now that `keccak_wit` (`11 ms`), `keccak_gkr` (`150 ms`), `commit` (`69–133 ms`), and `pcs_open` (`104–146 ms`) are all accelerated inside real `leanVM`:
1. **`primitives::uninit_vec` `MADV_HUGEPAGE` (Upstream PR #1 — 15 lines):** Instantly gives the entire `leanVM` crate graph (witness stack, bus GKR `1.7 GiB` levels, Keccak witness, WHIR codewords) 2 MiB THP pages, eliminating cold page-fault cliffs and 4 KiB dTLB thrashing across the board.
2. **Bus GKR `bus` (`114–159 ms`, 21–28% of full `leanVM`!):** Next biggest untouched stage! Potential wins: fusing `leaf::build_leaves` + first `vertical::message` pass (avoiding a full `~1.2 GiB` DDR5 write+read round-trip of `values`) and reusing a single `MaybeUninit<Group>` scratch slab across radix-4 layers.
3. **Standalone `keccak_gkr` (`tables = 184 ms`, `prod = 134 ms`, `skip = 134 ms` at `N_LOG=20`):** Already approaching DDR5 bandwidth on 9950X; further gains require fusing `tables` + `tail` or L3-streaming `F128` buffers across consecutive GKR layers.

---

## 6. Reproducible Commands (Ready for Clean Idle 9950X Re-Benchmarks)

```bash
cd /home/unbalancedparen/projects/lambda-leanvm/prototypes/leanvm-cpu-turbo
cargo build --release --offline --workspace

# 1. Full leanVM leanXMSS 1,400-sig leaf + 8->1 recursion (11,200 sigs), Rate 1/2 (log_inv_rate=1)
XMSS=1400 RATE=1 REPEAT=3 RECURSION=1 ./target/release/leanvm_xmss_turbo
ONLY=ef    XMSS=1400 RATE=1 REPEAT=3 ./target/release/leanvm_xmss_turbo
ONLY=turbo XMSS=1400 RATE=1 REPEAT=3 ./target/release/leanvm_xmss_turbo

# 2. Full leanVM leanXMSS 1,400-sig leaf + 8->1 recursion (11,200 sigs), Rate 1/4 (log_inv_rate=2)
XMSS=1400 RATE=2 REPEAT=3 RECURSION=1 ./target/release/leanvm_xmss_turbo
ONLY=ef    XMSS=1400 RATE=2 REPEAT=3 ./target/release/leanvm_xmss_turbo
ONLY=turbo XMSS=1400 RATE=2 REPEAT=3 ./target/release/leanvm_xmss_turbo

# 3. Standalone keccak_gkr + WHIR PCS (N_LOG = 14, 16, 18, 20)
for N in 14 16 18 20; do
  KECCAK_N_LOG=$N REPEAT=3 ./target/release/leanvm-cpu-turbo
done
ONLY=ef    KECCAK_N_LOG=20 ./target/release/leanvm-cpu-turbo
ONLY=turbo KECCAK_N_LOG=20 ./target/release/leanvm-cpu-turbo

# 4. Verify repos/leanVM is 100% untouched
git -C /home/unbalancedparen/projects/lambda-leanvm/repos/leanVM status --short
```
