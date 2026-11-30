# EF `experimental` vs Turbo, 2026-11-29 (10 warm repeats, two machines)

Commit `12735ce` plus the per-run `SAMPLES` reporting. Standard release builds (no PGO; a PGO run
on the 9950X moved the ratios by under 2%). EF `repos/leanVM` at `0884f60`, unmodified.
Produced with `./scripts/bench.sh --xmss --repeat 10`.

How to read it:
- Times are medians of 10 warm runs. "Range" is min-max of the per-run EF/Turbo ratio; paired rows
  alternate EF and Turbo each run, so both see the same machine state.
- "11,200 tree" rows are estimates (8 x warm leaf + warm recursion), not one timed tree.
- "2-CCD concurrent" times Turbo once; the EF figure is an estimate.
- Cold rows include first-run page faults, mostly on EF's side; don't quote them as the speedup.
- Every row checks that Turbo's proof bytes equal EF's and that EF's verifier accepts both.

## AMD Ryzen 9 9950X (load 1.7)

| Workload | EF `experimental` | Turbo | Speedup | Range (n) | Peak RSS (Turbo vs EF) | Proof bytes identical |
| :--- | ---: | ---: | ---: | :---: | :--- | :---: |
| `leanXMSS` 1,400 leaf (Rate `1/2`, cold paired) | 1339.0 ms | **502.2 ms** | **2.67x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/2`, warm paired) | 580.5 ms | **506.4 ms** | **1.14x** | 1.10-1.31x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/2`, warm) | 573.7 ms | **501.0 ms** | **1.15x** | 1.10-1.17x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/2`, est. = 8 x warm leaf + warm rec) | 5.288 s | **4.561 s** | **1.16x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/2`, isolated) | 577.8 ms | **493.2 ms** | **1.17x** | 1.11-1.25x (10) | **3.07 GiB** vs 4.12 GiB (-25%) | yes |
| `leanXMSS` 11,200 tree (Rate `1/2`, 2-CCD concurrent, Turbo measured once, EF est.) | 5.837 s | **4.360 s** | **1.34x** | — | 6.04 GiB | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, cold paired) | 1411.8 ms | **588.1 ms** | **2.40x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, warm paired) | 654.7 ms | **595.5 ms** | **1.10x** | 1.08-1.13x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/4`, warm) | 495.8 ms | **447.5 ms** | **1.12x** | 1.08-1.17x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/4`, est. = 8 x warm leaf + warm rec) | 5.744 s | **5.188 s** | **1.11x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, isolated) | 665.6 ms | **587.9 ms** | **1.13x** | 1.07-1.19x (10) | **2.37 GiB** vs 3.27 GiB (-28%) | yes |
| `leanXMSS` 11,200 tree (Rate `1/4`, 2-CCD concurrent, Turbo measured once, EF est.) | 5.598 s | **4.901 s** | **1.14x** | — | 4.57 GiB | yes |

## AMD Ryzen 9 9950X3D (shared host; load 3.6 at start, ~14 by the end)

| Workload | EF `experimental` | Turbo | Speedup | Range (n) | Peak RSS (Turbo vs EF) | Proof bytes identical |
| :--- | ---: | ---: | ---: | :---: | :--- | :---: |
| `leanXMSS` 1,400 leaf (Rate `1/2`, cold paired) | 2.162 s | **924.2 ms** | **2.34x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/2`, warm paired) | 538.0 ms | **460.6 ms** | **1.17x** | 1.13-1.36x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/2`, warm) | 555.9 ms | **483.8 ms** | **1.14x** | 1.13-1.19x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/2`, est. = 8 x warm leaf + warm rec) | 4.934 s | **4.182 s** | **1.18x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/2`, isolated) | 535.4 ms | **458.5 ms** | **1.17x** | 1.13-1.19x (10) | **3.08 GiB** vs 4.12 GiB (-25%) | yes |
| `leanXMSS` 11,200 tree (Rate `1/2`, 2-CCD concurrent, Turbo measured once, EF est.) | 5.273 s | **4.049 s** | **1.30x** | — | 6.04 GiB | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, cold paired) | 1350.4 ms | **563.9 ms** | **2.39x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, warm paired) | 630.8 ms | **561.5 ms** | **1.12x** | 1.08-1.14x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/4`, warm) | 479.4 ms | **433.3 ms** | **1.10x** | 1.01-1.14x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/4`, est. = 8 x warm leaf + warm rec) | 5.529 s | **4.947 s** | **1.12x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, isolated) | 636.7 ms | **570.0 ms** | **1.12x** | 1.09-1.14x (10) | **2.35 GiB** vs 3.26 GiB (-28%) | yes |
| `leanXMSS` 11,200 tree (Rate `1/4`, 2-CCD concurrent, Turbo measured once, EF est.) | 5.569 s | **4.581 s** | **1.22x** | — | 4.57 GiB | yes |

## x86 without AVX-512: AVX2 builds (2026-11-30)

These ran on the same 9950X, built for other CPUs' feature sets. `-C target-cpu=znver3` is AMD Zen 3: AVX2, PCLMULQDQ and VPCLMULQDQ, with no GFNI and no AVX-512. `znver3` plus `+gfni` is the Intel Alder Lake set. So this is the code each of those CPUs runs, on this machine's caches and memory. 10 alternating EF/Turbo runs; the load was 2.7 at the start and about 15 by the end. The 2-CCD rows are left out: their EF side is an estimate, and the load changed while they ran.

Before these changes, the Zen 3 build was 0.95× (rate 1/2) and 0.97× (rate 1/4) against EF. Turbo used scalar Bus GKR kernels there, while EF has AVX2 ones.

### Zen 3 build (AVX2 + VPCLMULQDQ)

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

### Alder Lake build (AVX2 + VPCLMULQDQ + GFNI: adds the Keccak GKR kernels and the K=3 witness)

| Workload | EF `experimental` | Turbo | Speedup | Range (n) | Peak RSS (Turbo vs EF) | Proof bytes identical |
| :--- | ---: | ---: | ---: | :---: | :--- | :---: |
| `leanXMSS` 1,400 leaf (Rate `1/2`, warm paired) | 675.2 ms | **620.6 ms** | **1.09x** | 0.98-1.20x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/2`, warm) | 658.9 ms | **606.1 ms** | **1.09x** | 1.07-1.14x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/2`, est. = 8 x warm leaf + warm rec) | 6.060 s | **5.542 s** | **1.09x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/2`, isolated) | 605.1 ms | **558.8 ms** | **1.08x** | 1.03-1.16x (10) | **3.09 GiB** vs 4.11 GiB (-25%) | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, warm paired) | 701.0 ms | **645.9 ms** | **1.10x** | 1.05-1.13x (10) | — | yes |
| `leanXMSS` 8->1 Rec (Rate `1/4`, warm) | 518.3 ms | **469.0 ms** | **1.12x** | 1.07-1.14x (10) | — | yes |
| `leanXMSS` 11,200 tree (Rate `1/4`, est. = 8 x warm leaf + warm rec) | 6.149 s | **5.615 s** | **1.10x** | — | — | yes |
| `leanXMSS` 1,400 leaf (Rate `1/4`, isolated) | 705.2 ms | **648.4 ms** | **1.09x** | 1.02-1.16x (10) | **2.36 GiB** vs 3.26 GiB (-28%) | yes |
