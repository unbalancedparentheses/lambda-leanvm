# Benchmarks

EF `experimental_prover` against Turbo, end to end: EF's `aggregation::aggregate` on 1,400 leanXMSS signatures, every proof checked by EF's verifier and compared byte for byte with EF's (`Proof bytes identical`). All runs on 2026-11-30, upstream `repos/leanVM` at `0884f60`, `./scripts/bench.sh --xmss --repeat 10` (the Intel 12th gen and Cascade Lake builds: `./scripts/bench_matrix.py --repeat 5`).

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

5 warm runs per workload.

| Workload | EF `experimental` | Turbo | Speedup | Range (n) | Peak RSS (Turbo vs EF) | Proof bytes identical |
| :--- | ---: | ---: | ---: | :---: | :--- | :---: |
| `leanXMSS` 1,400 leaf (Rate `1/2`, warm paired) | 819.4 ms | **743.2 ms** | **1.10x** | 1.00-1.14x (5) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/2`, warm) | 744.9 ms | **686.1 ms** | **1.09x** | 0.98-1.13x (5) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/2`, est. = 8 x warm leaf + warm rec) | 7.304 s | **6.698 s** | **1.09x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/2`, isolated) | 831.0 ms | **775.1 ms** | **1.07x** | 0.99-1.14x (5) | **3.80 GiB** vs 3.95 GiB (-4%) | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, warm paired) | 909.5 ms | **872.9 ms** | **1.06x** | 1.03-1.08x (5) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/4`, warm) | 657.3 ms | **629.7 ms** | **1.05x** | 1.02-1.12x (5) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/4`, est. = 8 x warm leaf + warm rec) | 8.030 s | **7.609 s** | **1.06x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, isolated) | 1004.4 ms | **929.2 ms** | **1.08x** | 1.03-1.10x (5) | **3.08 GiB** vs 3.08 GiB (+0%) | yes |

### AMD Zen 3: `znver3` (AVX2, VPCLMULQDQ)

| Workload | EF `experimental` | Turbo | Speedup | Range (n) | Peak RSS (Turbo vs EF) | Proof bytes identical |
| :--- | ---: | ---: | ---: | :---: | :--- | :---: |
| `leanXMSS` 1,400 leaf (Rate `1/2`, warm paired) | 696.6 ms | **648.4 ms** | **1.07x** | 1.04-1.14x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/2`, warm) | 660.1 ms | **620.0 ms** | **1.06x** | 1.01-1.18x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/2`, est. = 8 x warm leaf + warm rec) | 6.269 s | **5.816 s** | **1.08x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/2`, isolated) | 734.0 ms | **664.3 ms** | **1.10x** | 0.98-1.15x (10) | **3.81 GiB** vs 4.11 GiB (-7%) | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, warm paired) | 804.2 ms | **754.5 ms** | **1.08x** | 1.03-1.15x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/4`, warm) | 552.2 ms | **506.4 ms** | **1.09x** | 1.05-1.23x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/4`, est. = 8 x warm leaf + warm rec) | 7.034 s | **6.545 s** | **1.07x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, isolated) | 801.0 ms | **746.0 ms** | **1.07x** | 1.04-1.13x (10) | **3.08 GiB** vs 3.26 GiB (-6%) | yes |

### Intel Haswell / Skylake: `haswell` (AVX2, PCLMULQDQ)

| Workload | EF `experimental` | Turbo | Speedup | Range (n) | Peak RSS (Turbo vs EF) | Proof bytes identical |
| :--- | ---: | ---: | ---: | :---: | :--- | :---: |
| `leanXMSS` 1,400 leaf (Rate `1/2`, warm paired) | 805.2 ms | **763.0 ms** | **1.06x** | 1.01-1.42x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/2`, warm) | 688.1 ms | **647.3 ms** | **1.08x** | 1.03-1.10x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/2`, est. = 8 x warm leaf + warm rec) | 7.323 s | **6.754 s** | **1.08x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/2`, isolated) | 796.9 ms | **775.0 ms** | **1.03x** | 0.97-1.12x (10) | **3.81 GiB** vs 3.98 GiB (-4%) | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, warm paired) | 942.9 ms | **902.1 ms** | **1.04x** | 1.01-1.10x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/4`, warm) | 622.3 ms | **585.4 ms** | **1.08x** | 1.02-1.15x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/4`, est. = 8 x warm leaf + warm rec) | 8.170 s | **7.795 s** | **1.05x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, isolated) | 946.4 ms | **903.2 ms** | **1.05x** | 1.02-1.10x (10) | **3.09 GiB** vs 3.15 GiB (-2%) | yes |

### AMD Zen 2: `znver2` (AVX2, PCLMULQDQ)

| Workload | EF `experimental` | Turbo | Speedup | Range (n) | Peak RSS (Turbo vs EF) | Proof bytes identical |
| :--- | ---: | ---: | ---: | :---: | :--- | :---: |
| `leanXMSS` 1,400 leaf (Rate `1/2`, warm paired) | 823.3 ms | **781.5 ms** | **1.05x** | 1.00-1.11x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/2`, warm) | 699.5 ms | **636.8 ms** | **1.10x** | 1.06-1.14x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/2`, est. = 8 x warm leaf + warm rec) | 7.297 s | **6.916 s** | **1.06x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/2`, isolated) | 801.4 ms | **762.7 ms** | **1.05x** | 1.02-1.10x (10) | **3.81 GiB** vs 3.98 GiB (-4%) | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, warm paired) | 918.3 ms | **875.2 ms** | **1.05x** | 1.01-1.20x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/4`, warm) | 605.9 ms | **563.7 ms** | **1.07x** | 1.04-1.10x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/4`, est. = 8 x warm leaf + warm rec) | 8.085 s | **7.621 s** | **1.06x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, isolated) | 925.3 ms | **887.0 ms** | **1.04x** | 0.97-1.09x (10) | **3.09 GiB** vs 3.10 GiB (-0%) | yes |
