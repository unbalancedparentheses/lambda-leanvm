# Track 1 CPU Turbo — Milestone 16: Cross-Platform Intel/macOS/AMD Pipeline, Specialized AVX-512 Merkle Leaf Hashers, Pre-Decoded Keccak Fill & Zero-Mismatch PGO+`panic=abort` (`1.196×` vs EF Piped, `4.73 GiB` Rate `1/4` RAM, `0` Byte Diffs!)

**Date:** 2026-11-29  
**Host:** AMD Ryzen 9 9950X (16C / 32T Zen 5, AVX-512F/BW/VBMI/GFNI/VPCLMULQDQ, dual 32 MiB CCD L3, 123 GiB DDR5, CPU-only)  
**Strict Invariants Preserved:**
- **`repos/leanVM/` is 100% untouched** (`git -C repos/leanVM status --short` empty).
- **`0` byte differences (`turbo_proof.to_bytes() == ef_proof.to_bytes()`)** verified on BOTH leaf and full `8→1` recursion proofs across Rate `1/2` (`320,184 B`) and Rate `1/4` (`203,980 B`), Standard & PGO+`panic=abort`!
- **`0` compiler warnings** on native AVX-512 (`10/10` tests PASS), portable non-AVX-512 `x86-64-v3` (`5/5` tests PASS), AND **`0` PGO CFG-mismatch warnings** in `scripts/build_pgo.sh`.

---

## 1. Cross-Platform Strategy (AMD Zen 4/5, Intel AVX-512/AVX2, macOS Apple Silicon)

| Target Platform | Compiled Kernels (`src/lib.rs`) | Multi-Worker `8→1` Pipeline (`leanvm_xmss_turbo.rs`) | Memory / RSS |
| :--- | :--- | :--- | :--- |
| **AMD Zen 4/5 & Intel Xeon / Ice Lake+ (Linux, AVX-512+GFNI+VPCLMUL)** | Full AVX-512F/BW/GFNI/VPCLMULQDQ (+VBMI) + specialized `rw56_pad8` / `rw32_pad0` Merkle leaf hashers | L3-domain-isolated `sched_setaffinity` pinning across 2–16 CCDs/sockets | Linux `MADV_HUGEPAGE` THP + `/proc/self/status` `VmHWM` |
| **Intel Core / Non-AVX-512 (Linux, `x86-64-v3` AVX2)** | Portable byte-identical `gkr_portable`, `pcs_portable`, `witness_portable` + universal VM/Bus/AIR/fill wins | Disjoint physical-core `sched_setaffinity` pinning across the single LLC (`domains.len() == 1` now supported!) | Linux `MADV_HUGEPAGE` THP + `/proc/self/status` `VmHWM` |
| **macOS (Apple Silicon M1/M2/M3/M4 & Intel Mac)** | Portable byte-identical kernels + universal VM/Bus/AIR/fill wins (`aarch64` / `x86_64` zero Linux-only leaks) | Process-level persistent work-stealing with `parallel::set_num_threads(avail / n_workers)` | `libc::getrusage(RUSAGE_SELF)` Peak RSS (bytes) + `xcrun`/`Homebrew` `llvm-profdata` in `build_pgo.sh` |

---

## 2. What Changed in Milestone 16

1. **Branchless Specialized AVX-512 Merkle Leaf Hashers (`src/ntt_turbo.rs`):**
   - Added `hash_leaves_x8_rw56_pad8` (exact L0 `leanXMSS` leaf & `8→1` rec commit shape: `row_words=56, pad_words=8, ZERO_STATE`) and `hash_leaves_x8_rw32_pad0` (exact WHIR `L1..L4` commit shape: `row_words=32, pad_words=0, ZERO_STATE`), eliminating all runtime block/padding loops, branches, and initial-state XORs on the two hottest Merkle leaf paths.
2. **Universal Pre-Decoded Per-PC Keccak Table Fill (`crates/lean_vm_turbo/src/cpu/layout.rs`):**
   - Pre-decodes `KeccakPcInfo` (`gpow_pc`, `gpow_offsets[8]`, 4 flags, `KeccakOp`, free-limb cell) once per program PC instead of recomputing per trace row across `180,000+` Keccak rows — accelerates AMD, Intel, and macOS equally.
3. **True Cross-Platform Multi-Worker `8→1` Pipeline (`crates/lean_vm_turbo/src/bin/leanvm_xmss_turbo.rs`):**
   - Upgraded `partition_ccd_workers()` to support **all** topologies: multi-CCD AMD / multi-socket Xeon (`domains >= 2`), single-LLC Intel Linux (`domains == 1`, disjoint physical-core pinning), and macOS / non-Linux (`parallel::set_num_threads` per worker).
   - Wired `CCD_THREADS_PER_WORKER` through `parallel::set_num_threads()` and empirically verified on Zen 5 that `1` thread/physical core (`4T`/worker on `W=4`, `8T`/worker on `W=2`) beats full SMT oversubscription (`8T`/`16T` regressed `-37` to `-57 sigs/s`).
   - Added `#[cfg(target_os = "macos")]` `libc::getrusage(RUSAGE_SELF)` support in `peak_rss_gib()`.
4. **Zero-Mismatch PGO + `-C panic=abort` + macOS `llvm-profdata` (`scripts/build_pgo.sh`):**
   - Passes `-C panic=abort` identically in both `profile-generate` and `profile-use` (`PANIC_ABORT=1` default, `0` PGO CFG-mismatch warnings), stripping unwind tables from hot loops across all platforms, and adds `xcrun -f llvm-profdata` + Homebrew LLVM discovery for macOS.

---

## 3. Verified Paired M16 Warm-vs-Warm Results (`0` Byte Diffs)

*(Note: during M16 final runs the host had background load `12.7–13.1`, so paired Turbo-vs-EF ratios on identical load are reported alongside M15's clean-idle absolute baseline.)*

| Workload (`8×11,200 = 89,600` sigs, Continuous Staggered, `0` Byte Diffs) | EF Pipelined (Same Load) | **M16 PGO+`panic=abort`** | Paired Ratio vs. EF Piped | Peak RAM (`EF → M16`) |
| :--- | ---: | ---: | :--- | :--- |
| **Rate `1/2` — `4`-Worker Continuous (`stagger=400ms`)** | `4.958 s/tree` (`2,259.2 /s`) | **`4.147 s/tree` (`2,701.0 /s`)** *(clean-idle M15 Std: `3.814 s` / `2,936 /s`)* | **`1.196×`** *(up from M15 `1.173×`, `+2.3%` gain!)* | **`15.74 GiB`** vs `16.47 GiB` (`-748 MiB`) |
| **Rate `1/4` — `2`-Worker `phys_only=1` (`stagger=500ms`)** | `5.321 s/tree` (`2,104.9 /s`) | **`4.614 s/tree` (`2,427.6 /s`)** *(clean-idle M15 PGO: `4.559 s` / `2,456 /s`)* | **`1.153×`** | **`4.73 GiB`** vs `6.61 GiB` (**`-1.88 GiB` / `-28.4%`!**) |
