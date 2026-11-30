# Benchmarks

EF `experimental_prover` against Turbo, end to end: EF's `aggregation::aggregate` on 1,400 leanXMSS signatures, every proof checked by EF's verifier and compared byte for byte with EF's. Measured 2026-11-30 on AMD Ryzen 9 9950X 16-Core Processor, upstream `repos/leanVM` at `0884f60`, 10 warm runs per workload, with `./scripts/bench_matrix.py`.

Rows other than the native one are builds for another CPU's instruction set, run on this machine: the code that CPU runs, on this machine's caches and memory.

| Machine / build | Rate 1/2 | Rate 1/4 | 8→1 recursion (1/2, 1/4) | Peak RAM (1/2, 1/4) |
| :--- | :---: | :---: | :---: | :---: |
| AMD Ryzen 9 9950X 16-Core Processor (native, AVX-512) | **1.21×** | **1.15×** | 1.20×, 1.13× | −25%, −28% |
| Intel 12th gen and later (AVX2 + VPCLMULQDQ + GFNI) | **1.13×** | **1.12×** | 1.12×, 1.13× | −25%, −27% |
| AMD Zen 3 (AVX2 + VPCLMULQDQ) | **1.10×** | **1.10×** | 1.10×, 1.11× | −25%, −27% |
| Intel Skylake-SP / Cascade Lake (AVX-512 without GFNI or VPCLMULQDQ) | **1.07×** | **1.05×** | 1.11×, 1.09× | −22%, −23% |
| Intel Haswell / Skylake (AVX2 + PCLMULQDQ) | **1.07×** | **1.07×** | 1.06×, 1.08× | −23%, −23% |
| AMD Zen 2 (AVX2 + PCLMULQDQ) | **1.09×** | **1.06×** | 1.12×, 1.09× | −23%, −24% |

How to read the full tables:

- **Paired rows** alternate EF and Turbo in one process. The time is the median; the range is the min–max of the per-run EF/Turbo ratio.
- **Isolated rows** run each prover alone in its own process, which is what the peak RSS is taken from. Their range is min(EF)/max(Turbo) to max(EF)/min(Turbo).
- **11,200 tree rows** are an estimate: 8 × the warm leaf + the warm 8→1 recursion.
- Ratios come from alternating runs, so load on the machine affects both provers alike.

## AMD Ryzen 9 9950X 16-Core Processor (native, AVX-512)

`-C target-cpu=native` → AVX-512; load 2.53 at the start

| Workload | EF `experimental` | Turbo | Speedup | Range (n) | Peak RSS (Turbo vs EF) | Proof bytes identical |
| :--- | ---: | ---: | ---: | :---: | :--- | :---: |
| `leanXMSS` 1,400 leaf (Rate `1/2`, warm paired) | 606.5 ms | **508.1 ms** | **1.21x** | 1.11-1.40x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/2`, warm) | 578.5 ms | **480.4 ms** | **1.20x** | 1.14-1.27x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/2`, est. = 8 x warm leaf + warm rec) | 5.530 s | **4.537 s** | **1.22x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/2`, isolated) | 616.0 ms | **522.3 ms** | **1.18x** | 1.11-1.29x (10) | **3.09 GiB** vs 4.11 GiB (-25%) | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, warm paired) | 703.2 ms | **617.7 ms** | **1.15x** | 1.10-1.16x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/4`, warm) | 528.8 ms | **469.9 ms** | **1.13x** | 1.07-1.14x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/4`, est. = 8 x warm leaf + warm rec) | 6.077 s | **5.347 s** | **1.14x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, isolated) | 660.0 ms | **589.3 ms** | **1.12x** | 1.05-1.18x (10) | **2.36 GiB** vs 3.26 GiB (-28%) | yes |

## Intel 12th gen and later (AVX2 + VPCLMULQDQ + GFNI)

`-C target-cpu=znver3 -C target-feature=+gfni` → AVX2 + GFNI; load 3.0 at the start

| Workload | EF `experimental` | Turbo | Speedup | Range (n) | Peak RSS (Turbo vs EF) | Proof bytes identical |
| :--- | ---: | ---: | ---: | :---: | :--- | :---: |
| `leanXMSS` 1,400 leaf (Rate `1/2`, warm paired) | 654.2 ms | **576.6 ms** | **1.13x** | 1.08-1.34x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/2`, warm) | 646.6 ms | **575.1 ms** | **1.12x** | 0.99-1.16x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/2`, est. = 8 x warm leaf + warm rec) | 5.954 s | **5.160 s** | **1.15x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/2`, isolated) | 598.4 ms | **523.9 ms** | **1.14x** | 1.06-1.29x (10) | **3.09 GiB** vs 4.12 GiB (-25%) | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, warm paired) | 753.1 ms | **675.6 ms** | **1.12x** | 1.07-1.19x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/4`, warm) | 558.9 ms | **499.1 ms** | **1.13x** | 1.05-1.28x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/4`, est. = 8 x warm leaf + warm rec) | 6.620 s | **5.882 s** | **1.13x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, isolated) | 765.8 ms | **663.9 ms** | **1.15x** | 1.07-1.31x (10) | **2.37 GiB** vs 3.26 GiB (-27%) | yes |

## AMD Zen 3 (AVX2 + VPCLMULQDQ)

`-C target-cpu=znver3` → AVX2; load 2.52 at the start

| Workload | EF `experimental` | Turbo | Speedup | Range (n) | Peak RSS (Turbo vs EF) | Proof bytes identical |
| :--- | ---: | ---: | ---: | :---: | :--- | :---: |
| `leanXMSS` 1,400 leaf (Rate `1/2`, warm paired) | 721.3 ms | **659.3 ms** | **1.10x** | 1.07-1.22x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/2`, warm) | 617.2 ms | **564.4 ms** | **1.10x** | 1.00-1.15x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/2`, est. = 8 x warm leaf + warm rec) | 6.483 s | **5.848 s** | **1.11x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/2`, isolated) | 671.0 ms | **658.7 ms** | **1.02x** | 0.98-1.09x (10) | **3.08 GiB** vs 4.12 GiB (-25%) | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, warm paired) | 822.8 ms | **744.1 ms** | **1.10x** | 1.06-1.22x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/4`, warm) | 578.2 ms | **520.3 ms** | **1.11x** | 1.04-1.17x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/4`, est. = 8 x warm leaf + warm rec) | 7.102 s | **6.441 s** | **1.10x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, isolated) | 785.0 ms | **709.8 ms** | **1.11x** | 1.04-1.13x (10) | **2.37 GiB** vs 3.26 GiB (-27%) | yes |

## Intel Skylake-SP / Cascade Lake (AVX-512 without GFNI or VPCLMULQDQ)

`-C target-cpu=cascadelake` → AVX2 (AVX-512 without GFNI); load 2.61 at the start

| Workload | EF `experimental` | Turbo | Speedup | Range (n) | Peak RSS (Turbo vs EF) | Proof bytes identical |
| :--- | ---: | ---: | ---: | :---: | :--- | :---: |
| `leanXMSS` 1,400 leaf (Rate `1/2`, warm paired) | 831.0 ms | **779.5 ms** | **1.07x** | 1.03-1.21x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/2`, warm) | 718.0 ms | **647.0 ms** | **1.11x** | 1.02-1.14x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/2`, est. = 8 x warm leaf + warm rec) | 7.402 s | **6.816 s** | **1.09x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/2`, isolated) | 834.1 ms | **739.8 ms** | **1.13x** | 0.93-1.18x (10) | **3.08 GiB** vs 3.97 GiB (-22%) | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, warm paired) | 929.9 ms | **908.0 ms** | **1.05x** | 1.00-1.08x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/4`, warm) | 611.1 ms | **565.2 ms** | **1.09x** | 1.01-1.13x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/4`, est. = 8 x warm leaf + warm rec) | 8.197 s | **7.815 s** | **1.05x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, isolated) | 974.0 ms | **846.4 ms** | **1.15x** | 1.08-1.21x (10) | **2.37 GiB** vs 3.09 GiB (-23%) | yes |

## Intel Haswell / Skylake (AVX2 + PCLMULQDQ)

`-C target-cpu=haswell` → AVX2; load 2.71 at the start

| Workload | EF `experimental` | Turbo | Speedup | Range (n) | Peak RSS (Turbo vs EF) | Proof bytes identical |
| :--- | ---: | ---: | ---: | :---: | :--- | :---: |
| `leanXMSS` 1,400 leaf (Rate `1/2`, warm paired) | 912.4 ms | **846.5 ms** | **1.07x** | 1.00-1.19x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/2`, warm) | 788.3 ms | **721.0 ms** | **1.06x** | 0.93-1.23x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/2`, est. = 8 x warm leaf + warm rec) | 8.120 s | **7.557 s** | **1.07x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/2`, isolated) | 900.9 ms | **800.5 ms** | **1.13x** | 0.95-1.34x (10) | **3.08 GiB** vs 3.98 GiB (-23%) | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, warm paired) | 950.1 ms | **886.5 ms** | **1.07x** | 1.03-1.14x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/4`, warm) | 676.4 ms | **628.0 ms** | **1.08x** | 1.01-1.11x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/4`, est. = 8 x warm leaf + warm rec) | 8.454 s | **7.858 s** | **1.08x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, isolated) | 951.3 ms | **953.5 ms** | **1.00x** | 0.96-1.15x (10) | **2.37 GiB** vs 3.09 GiB (-23%) | yes |

## AMD Zen 2 (AVX2 + PCLMULQDQ)

`-C target-cpu=znver2` → AVX2; load 2.78 at the start

| Workload | EF `experimental` | Turbo | Speedup | Range (n) | Peak RSS (Turbo vs EF) | Proof bytes identical |
| :--- | ---: | ---: | ---: | :---: | :--- | :---: |
| `leanXMSS` 1,400 leaf (Rate `1/2`, warm paired) | 853.2 ms | **760.0 ms** | **1.09x** | 1.06-1.20x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/2`, warm) | 703.5 ms | **610.7 ms** | **1.12x** | 1.08-1.17x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/2`, est. = 8 x warm leaf + warm rec) | 7.524 s | **6.862 s** | **1.10x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/2`, isolated) | 852.2 ms | **793.2 ms** | **1.07x** | 0.98-1.09x (10) | **3.08 GiB** vs 3.98 GiB (-23%) | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, warm paired) | 988.6 ms | **930.2 ms** | **1.06x** | 1.02-1.09x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/4`, warm) | 608.9 ms | **558.7 ms** | **1.09x** | 1.04-1.15x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/4`, est. = 8 x warm leaf + warm rec) | 8.463 s | **7.956 s** | **1.06x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, isolated) | 980.3 ms | **939.7 ms** | **1.04x** | 0.94-1.08x (10) | **2.36 GiB** vs 3.09 GiB (-24%) | yes |
