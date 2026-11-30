# Benchmarks

EF `experimental_prover` against Turbo, end to end: EF's `aggregation::aggregate` on 1,400 leanXMSS signatures, every proof checked by EF's verifier and compared byte for byte with EF's (`Proof bytes identical`). All runs on 2026-11-30, upstream `repos/leanVM` at `0884f60`, `./scripts/bench.sh --xmss --repeat 10` (the Intel 12th gen, Cascade Lake, Zen 3, Haswell and Zen 2 builds: `./scripts/bench_matrix.py --repeat 5`).

How to read the tables:

- **Paired rows** alternate EF and Turbo in one process, 10 warm runs each. The time is the median; the range is the min–max of the per-run EF/Turbo ratio.
- **Isolated rows** run each prover alone in its own process (`ONLY=ef` / `ONLY=turbo`), which is what the peak RSS is taken from. Their range is min(EF)/max(Turbo) to max(EF)/min(Turbo).
- **11,200 tree rows** are an estimate: 8 × the warm leaf + the warm 8→1 recursion.
- The machine is an AMD Ryzen 9 9950X (16 cores, 32 threads). The 1-minute load was below 3 at the start of each run and rose during it. Ratios come from alternating runs, so load affects both provers alike.

## AMD Ryzen 9 9950X, native (AVX-512)

| Workload | EF `experimental` | Turbo | Speedup | Range (n) | Peak RSS (Turbo vs EF) | Proof bytes identical |
| :--- | ---: | ---: | ---: | :---: | :--- | :---: |
| `leanXMSS` 1,400 leaf (Rate `1/2`, warm paired) | 601.8 ms | **513.1 ms** | **1.17x** | 1.08-1.36x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/2`, warm) | 593.2 ms | **515.4 ms** | **1.16x** | 1.11-1.18x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/2`, est. = 8 x warm leaf + warm rec) | 5.526 s | **4.700 s** | **1.18x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/2`, isolated) | 592.0 ms | **498.2 ms** | **1.19x** | 1.11-1.25x (10) | **3.07 GiB** vs 4.13 GiB (-26%) | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, warm paired) | 661.5 ms | **582.6 ms** | **1.12x** | 1.09-1.17x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/4`, warm) | 485.5 ms | **435.8 ms** | **1.10x** | 1.09-1.14x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/4`, est. = 8 x warm leaf + warm rec) | 5.765 s | **5.122 s** | **1.13x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, isolated) | 689.8 ms | **625.6 ms** | **1.10x** | 0.97-1.23x (10) | **2.38 GiB** vs 3.25 GiB (-27%) | yes |

## Builds for CPUs without AVX-512

These ran on the same 9950X, built with `-C target-cpu=` for each CPU's instruction set. It is the code those CPUs run, on this machine's caches and memory.

### Intel 12th gen and later: `znver3` + `+gfni` (AVX2, VPCLMULQDQ, GFNI)

5 warm runs per workload.

| Workload | EF `experimental` | Turbo | Speedup | Range (n) | Peak RSS (Turbo vs EF) | Proof bytes identical |
| :--- | ---: | ---: | ---: | :---: | :--- | :---: |
| `leanXMSS` 1,400 leaf (Rate `1/2`, warm paired) | 614.2 ms | **539.4 ms** | **1.12x** | 1.11-1.33x (5) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/2`, warm) | 640.9 ms | **568.3 ms** | **1.09x** | 1.06-1.17x (5) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/2`, est. = 8 x warm leaf + warm rec) | 5.753 s | **4.980 s** | **1.16x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/2`, isolated) | 596.1 ms | **539.5 ms** | **1.10x** | 1.07-1.23x (5) | **3.09 GiB** vs 4.11 GiB (-25%) | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, warm paired) | 712.9 ms | **632.5 ms** | **1.11x** | 1.08-1.13x (5) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/4`, warm) | 523.3 ms | **484.7 ms** | **1.08x** | 1.06-1.12x (5) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/4`, est. = 8 x warm leaf + warm rec) | 6.208 s | **5.602 s** | **1.11x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, isolated) | 716.7 ms | **636.0 ms** | **1.13x** | 1.07-1.16x (5) | **2.39 GiB** vs 3.25 GiB (-26%) | yes |

### Intel Skylake-SP / Cascade Lake: `cascadelake` (AVX-512 without GFNI or VPCLMULQDQ, so the AVX2 path)

5 warm runs per workload, measured after Turbo took over the Keccak GKR and the checkpointed witness on these CPUs (`628dfd7`, `dbfea12`). The load was 5 at the start and rose to 15–22 during the runs, so the speedups are noisier than the native table; the peak RSS is not. The earlier 1.10× here came from a quieter machine: run side by side at the same load, the build from before these changes measured 1.03× and 1.06× and this one 1.05× twice.

| Workload | EF `experimental` | Turbo | Speedup | Range (n) | Peak RSS (Turbo vs EF) | Proof bytes identical |
| :--- | ---: | ---: | ---: | :---: | :--- | :---: |
| `leanXMSS` 1,400 leaf (Rate `1/2`, warm paired) | 816.4 ms | **780.8 ms** | **1.04x** | 1.03-1.11x (5) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/2`, warm) | 752.4 ms | **688.2 ms** | **1.06x** | 0.91-1.12x (5) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/2`, est. = 8 x warm leaf + warm rec) | 7.357 s | **6.982 s** | **1.05x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/2`, isolated) | 895.8 ms | **813.3 ms** | **1.10x** | 1.00-1.18x (5) | **3.07 GiB** vs 3.96 GiB (-22%) | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, warm paired) | 1019.7 ms | **992.0 ms** | **1.02x** | 1.00-1.06x (5) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/4`, warm) | 627.7 ms | **575.6 ms** | **1.09x** | 1.04-1.14x (5) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/4`, est. = 8 x warm leaf + warm rec) | 8.783 s | **8.532 s** | **1.03x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, isolated) | 987.2 ms | **966.3 ms** | **1.02x** | 0.93-1.06x (5) | **2.35 GiB** vs 3.08 GiB (-24%) | yes |

### AMD Zen 3: `znver3` (AVX2, VPCLMULQDQ)

5 warm runs per workload, measured after Turbo took over the Keccak GKR and the checkpointed witness on these CPUs (`628dfd7`, `dbfea12`). The load was 5 at the start and rose to 15–22 during the runs, so the speedups are noisier than the native table; the peak RSS is not.

| Workload | EF `experimental` | Turbo | Speedup | Range (n) | Peak RSS (Turbo vs EF) | Proof bytes identical |
| :--- | ---: | ---: | ---: | :---: | :--- | :---: |
| `leanXMSS` 1,400 leaf (Rate `1/2`, warm paired) | 729.5 ms | **672.8 ms** | **1.10x** | 1.08-1.22x (5) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/2`, warm) | 615.9 ms | **579.4 ms** | **1.07x** | 1.03-1.13x (5) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/2`, est. = 8 x warm leaf + warm rec) | 6.612 s | **5.938 s** | **1.11x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/2`, isolated) | 736.3 ms | **699.8 ms** | **1.05x** | 1.00-1.15x (5) | **3.08 GiB** vs 4.11 GiB (-25%) | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, warm paired) | 788.1 ms | **726.5 ms** | **1.08x** | 1.03-1.13x (5) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/4`, warm) | 604.3 ms | **567.6 ms** | **1.06x** | 1.02-1.16x (5) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/4`, est. = 8 x warm leaf + warm rec) | 6.881 s | **6.381 s** | **1.08x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, isolated) | 886.4 ms | **823.6 ms** | **1.08x** | 0.96-1.16x (5) | **2.37 GiB** vs 3.25 GiB (-27%) | yes |

### Intel Haswell / Skylake: `haswell` (AVX2, PCLMULQDQ)

5 warm runs per workload, measured after Turbo took over the Keccak GKR and the checkpointed witness on these CPUs (`628dfd7`, `dbfea12`). The load was 5 at the start and rose to 15–22 during the runs, so the speedups are noisier than the native table; the peak RSS is not.

| Workload | EF `experimental` | Turbo | Speedup | Range (n) | Peak RSS (Turbo vs EF) | Proof bytes identical |
| :--- | ---: | ---: | ---: | :---: | :--- | :---: |
| `leanXMSS` 1,400 leaf (Rate `1/2`, warm paired) | 923.1 ms | **847.4 ms** | **1.08x** | 1.07-1.13x (5) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/2`, warm) | 762.4 ms | **722.5 ms** | **1.08x** | 1.03-1.14x (5) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/2`, est. = 8 x warm leaf + warm rec) | 8.177 s | **7.533 s** | **1.09x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/2`, isolated) | 823.1 ms | **772.9 ms** | **1.06x** | 1.02-1.12x (5) | **3.07 GiB** vs 3.96 GiB (-22%) | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, warm paired) | 948.5 ms | **897.2 ms** | **1.06x** | 1.00-1.10x (5) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/4`, warm) | 744.5 ms | **671.0 ms** | **1.05x** | 1.02-1.15x (5) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/4`, est. = 8 x warm leaf + warm rec) | 8.336 s | **7.878 s** | **1.06x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, isolated) | 1074.8 ms | **941.1 ms** | **1.14x** | 1.06-1.22x (5) | **2.37 GiB** vs 3.09 GiB (-23%) | yes |

### AMD Zen 2: `znver2` (AVX2, PCLMULQDQ)

5 warm runs per workload, measured after Turbo took over the Keccak GKR and the checkpointed witness on these CPUs (`628dfd7`, `dbfea12`). The load was 5 at the start and rose to 15–22 during the runs, so the speedups are noisier than the native table; the peak RSS is not.

| Workload | EF `experimental` | Turbo | Speedup | Range (n) | Peak RSS (Turbo vs EF) | Proof bytes identical |
| :--- | ---: | ---: | ---: | :---: | :--- | :---: |
| `leanXMSS` 1,400 leaf (Rate `1/2`, warm paired) | 831.5 ms | **784.5 ms** | **1.05x** | 0.99-1.19x (5) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/2`, warm) | 754.7 ms | **697.1 ms** | **1.08x** | 1.05-1.11x (5) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/2`, est. = 8 x warm leaf + warm rec) | 7.575 s | **7.055 s** | **1.07x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/2`, isolated) | 831.0 ms | **795.2 ms** | **1.05x** | 1.00-1.08x (5) | **3.08 GiB** vs 3.96 GiB (-22%) | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, warm paired) | 969.0 ms | **943.3 ms** | **1.03x** | 1.01-1.07x (5) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/4`, warm) | 689.1 ms | **612.4 ms** | **1.09x** | 0.96-1.18x (5) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/4`, est. = 8 x warm leaf + warm rec) | 8.504 s | **8.188 s** | **1.04x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, isolated) | 1042.1 ms | **995.8 ms** | **1.05x** | 1.00-1.08x (5) | **2.37 GiB** vs 3.08 GiB (-23%) | yes |
