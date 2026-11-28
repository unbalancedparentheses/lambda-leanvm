# Track 1 CPU Turbo — Milestone 12 Report (`leanXMSS` `8→1` Warm Throughput Records!)

**Scope:** `/home/unbalancedparen/projects/lambda-leanvm/leanvm-cpu-turbo/crates/lean_vm_turbo/src/{gkr.rs, bin/leanvm_xmss_turbo.rs}` (`repos/leanVM/` 100% untouched, **zero verifier changes**, **0 byte differences** across all leaves & `8→1` recursion proofs, **0 compiler warnings**, **`10/10` native AVX-512 tests + `5/5` non-AVX-512 `x86-64-v3` tests PASS**).

---

## 1. Clean-Idle Warm-vs-Warm `leanXMSS` Records (Ryzen 9 9950X, 16C/32T)

| Full Workload (Warm vs. Warm, `0` Byte Diffs) | EF `leanVM` (Warm) | **M12 Standard (`lto=fat`)** | **M12 PGO (`build_pgo.sh`)** | Speedup (`sigs/s`) | Peak RAM (`EF → M12`) |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **`11,200`-sig `8→1` Tree — Rate `1/2` (2-CCD)** | `5.119 s` (`2,188 sigs/s`) | **`4.013–4.023 s` (`2,784–2,791 sigs/s`)** *(leaves `3.538 s` = `3,166 sigs/s`)* | **`4.008 s` (`2,794 sigs/s`)** *(iso `4.042 s` / `2,771 sigs/s`)* | **`1.28×` (`+606 sigs/s`)** | `6.13–6.21 GiB` (2 CCD workers) |
| **`11,200`-sig `8→1` Tree — Rate `1/2` (Sequential)** | `5.075–5.119 s` (`2,188–2,207 sigs/s`) | **`4.236 s` (`2,644 sigs/s`)** | **`4.275 s` (`2,620 sigs/s`)** | **`1.20×` (`+437 sigs/s`)** | `4.09 GiB` → **`3.08–3.12 GiB` (`-24%` to `-25%` / `-1.0 GiB`!)** |
| **`1,400`-sig Leaf — Rate `1/2` (Isolated Warm)** | `545.3 ms` (`2,567 sigs/s`) | **`463.2 ms` (`3,022 sigs/s`!!, `457.3` VM)** | **`475.0 ms` (`2,947 sigs/s`)** (`473.0` pair = `1.21×`) | **`1.15×–1.18×`** | `4.09 GiB` → **`3.08–3.12 GiB` (`-25%`!)** |
| **`11,200`-sig `8→1` Tree — Rate `1/4` (2-CCD `phys_only=1`)** | `5.431 s` (`2,062 sigs/s`) | **`4.737–4.764 s` (`2,351–2,364 sigs/s`)** *(leaves `4.302 s` = `2,603 sigs/s`)* | **`4.689 s` (`2,389 sigs/s`)** *(rec `411.5 ms` / `400.0` VM!)* | **`1.16×` (`+327 sigs/s`)** | **`5.14 GiB`** (`2.57 GiB`/worker, Parent Rec `1.95–2.04 GiB`) |
| **`11,200`-sig `8→1` Tree — Rate `1/4` (Sequential)** | `5.431 s` (`2,062 sigs/s`) | **`4.956 s` (`2,260 sigs/s`)** | **`4.904 s` (`2,284 sigs/s`)** | **`1.11×` (`+222 sigs/s`)** | `3.24 GiB` → `3.37 GiB` (`2.66 GiB` w/ `BUS_TWO_ROUNDS=0`) |
| **`1,400`-sig Leaf — Rate `1/4` (Isolated Warm)** | `629.5 ms` (`2,224 sigs/s`) | **`581.9 ms` (`2,406 sigs/s`, `543.9` VM)** | **`582.7 ms` (`2,403 sigs/s`)** (`560.7` pair = `1.11×`) | **`1.08×–1.11×`** | `3.24 GiB` → `3.37 GiB` (`2.66 GiB` w/ `BUS_TWO_ROUNDS=0`) |

---

## 2. What Shipped in Milestone 12

1. **Two-Rounds-Per-Pass Bus GKR Over Tall Layers (`crates/lean_vm_turbo/src/gkr.rs`, inspired by upstream PR `#716`):**
   - Adapted 2-rounds-per-pass directly onto `lean_vm_turbo`'s `F128` vertical `Group` (`16` rows) and pure-`F64` count-tree `BaseGroup` layouts using a `5 × 5` grid over `{0, 1, x, x+1, ∞}` (`t = x = F64(2)` — zero CLMULs for grid evaluation, 2-base-mul closed-form quartic interpolation, `9`-mul 2D Karatsuba per child pair, `4→1` fused fold directly into the next `Grid` or `4pt` pass).
   - Cuts Bus DRAM traffic by `~1.8×` on `layer=2` & `layer=4`: **`bus` dropped `99.4 → 75.1–79.6 ms` (`-20% to -24%`) on `1,400` leaves and `134.5 → 105.2–108.9 ms` (`-20%` Rate `1/2`) / `103.7 → 73.8–75.1 ms` (`-28%` Rate `1/4`) on `8→1` recursion!**
   - Restored `init_groups -> tree.spare` THP recycling in `finish_fold` (`-1.47 GiB` on 2-CCD Rate `1/4`, down to `5.14 GiB` = `2.57 GiB`/worker!).
   - Added bit-exact unit test `gkr::tests::bus_gkr_two_rounds_matches_single_rounds` (`10/10` native tests + `5/5` `x86-64-v3` tests PASS) + `BUS_TWO_ROUNDS=0|1` toggle for A/B verification.
2. **Generalized `2 / 4 / 8`-Worker CCD-Local Concurrency & SMT/Physical-Core Sweep (`crates/lean_vm_turbo/src/bin/leanvm_xmss_turbo.rs`):**
   - Dynamically partitions each CCD's physical cores (`/sys/devices/system/cpu/cpu*/topology/thread_siblings_list`) across `CONCURRENT_LEAVES ∈ {2, 4, 8}` with `CCD_PHYS_ONLY ∈ {0, 1}`.
   - **Empirical sweep result on Ryzen 9 9950X:**
     - **Rate `1/2`:** **`2` workers × 16 SMT threads (`4.023 s` Std / `4.008 s` PGO @ `6.13–6.21 GiB`)** strictly beat `4` workers (`4.152 s` @ `11.96 GiB`) and `8` workers (`4.146 s` @ `23.33 GiB`) on BOTH speed and RAM!
     - **Rate `1/4`:** **`2` workers × 8 physical cores (`CCD_PHYS_ONLY=1`: `4.737 s` Std / `4.689 s` PGO @ `5.14 GiB`)** beat `2` workers SMT (`4.860 s`), `4` workers (`4.883 s`), and `8` workers (`5.400–5.955 s`).
