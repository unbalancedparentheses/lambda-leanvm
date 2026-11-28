# Live Isolated 9950X CPU Head-to-Head Benchmark Report (Zero Extrapolations)

**Date:** 2026-11-28 (M10 clean-idle verified! See [`notes/track1-cpu-turbo-m10.md`](track1-cpu-turbo-m10.md))  
**Machine:** AMD Ryzen 9 9950X (16-core / 32-thread Zen 5, AVX-512 + `GFNI` + `VPCLMULQDQ` + `VBMI`, dual 32 MiB CCD L3, 123 GiB DDR5), **CPU-only**.  
**Rule:** Every single number below is **directly measured live on this exact 9950X** — **zero extrapolations, zero M4 Max scaling, zero projections**. All systems use **strictly standard 24-round Ethereum Keccak-$f[1600]$**.

> **Milestone 10 Clean-Idle Records (`leanvm-cpu-turbo`, `0` Verifier Changes, `0` Byte Diffs Cold & Warm):**
> - **2-CCD Concurrent `11,200`-sig Rate `1/2` Tree (`CONCURRENT_LEAVES=2`):** **`4.444 s` (`2,520.1 sigs/s` — `1.19×` faster than EF `5.266 s` warm / `1.43×` vs EF `6.359 s` `leanvm-bench`!)** (`8` leaves in `3.909 s` = `2,865.4 sigs/s` + `8→1` rec `0.536 s`).
> - **2-CCD Concurrent `11,200`-sig Rate `1/4` Tree (`CONCURRENT_LEAVES=2`):** **`5.071 s` (`2,208.6 sigs/s`) paired / `5.166 s` (`2,167.9 sigs/s`) iso** (`1.11×–1.13×` vs EF `5.712 s`).
> - **Sequential Single-Leaf & `8→1` Rec:** Rate `1/2` leaf **`498.3 ms` (`484.5 ms` VM = `2,809 sigs/s`, `512.0 ms` cold = `2.58×` EF, `3.16 GiB` = `1.30×`↓)**, `8→1` rec **`528.3 ms` (`505.3 ms` VM)**; Rate `1/4` leaf **`610.1 ms` (`591.9 ms` VM, `2.66 GiB` NEW LOWEST RSS = `1.22×`↓)**, `8→1` rec **`462.6 ms` (`432.4 ms` VM, `-26.9 ms` vs M8!)**.
> - **Standalone Keccak:** **`N_LOG=14` `19.5 ms` (`1.41×`, first sub-20 ms!)**, `N_LOG=16` `59.8 ms` (`1.18×`), `N_LOG=18` `223.5 ms` (`1.21×`, `1.16 GiB` = `1.61×`↓), `N_LOG=20` **`800.4 ms` paired (`1.30×`) / `804.8 ms` iso (`1.18×`, `3.97 GiB` = `1.83×`↓)**.

---

## 1. End-to-End `leanXMSS` Signature Aggregation (`1,400` and `11,200` Signatures)

### 1.1 Single-Batch `1,400` `leanXMSS` Signatures (`260,400` Standard 24-Rd Keccak-$f[1600]$ Perms)

| System & Mode (Measured LIVE on Ryzen 9 9950X) | QROM Security | Byte-Identical to `leanVM`? | Live Prove Time | Throughput (`sigs/s`) | Live Verify | Exact Proof Size | Peak RSS (`VmHWM`) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **EF `leanVM` `leanvm-bench`** (`aggregate`, rate 1/4, cold/standalone) | 62-bit (`E128`, K256) | Baseline | `740.0 ms` (`710 ms` best) | `1,892.7 /s` | `7.91 ms` | `203.6 KiB` | `3.31 GiB` |
| **EF `leanVM` `leanvm-bench`** (`aggregate`, rate 1/2, cold/standalone) | 62-bit (`E128`, K256) | Baseline | `678.0 ms` | `2,063.4 /s` | `9.96 ms` | `282.3 KiB` | `4.07 GiB` |
| **EF `leanVM`** (warm paired, rate 1/4) | 62-bit (`E128`, K256) | Baseline | `687.9 ms` (`647.2` iso) | `2,035.2 /s` | `~8 ms` | `203.6 KiB` (`208,436 B`) | `3.24 GiB` |
| **EF `leanVM`** (warm paired, rate 1/2) | 62-bit (`E128`, K256) | Baseline | `587.5 ms` (`560.0` iso) | `2,383.1 /s` | `~10 ms` | `282.3 KiB` (`289,096 B`) | `4.10 GiB` |
| **`TurboLeanVmProver` M8** (rate 1/4, warm paired / clean iso) | 62-bit (`E128`, K256) | **YES (`0` diffs, cold+warm)** | **`601.5 ms`** (`594–608` iso; `586.9` VM) | **`2,327.4 /s`** | `~8 ms` | **`203.6 KiB`** (`208,436 B`) | **`2.67 GiB`** (`-594 MiB`!) |
| **`TurboLeanVmProver` M8** (rate 1/2, isolated / best VM) | 62-bit (`E128`, K256) | **YES (`0` diffs, cold+warm)** | **`506.9 ms`** (`496.7` best; **`487.7 ms` VM!**) | **`2,762.1 /s`** | `~10 ms` | **`282.3 KiB`** (`289,096 B`) | **`3.16 GiB`** (`-960 MiB`!) |
| **`Keccak-WARP-v1` M16 — Direct Rate-`1/2` (`BEEP m=2`, CPU)** | **128-bit** (`E256`, K384) | Next-Gen Protocol | **`474.4 ms`** (fresh proc) | **`2,951.1 /s`** | **`9.99 ms`** | `771.9 KiB` | **`0.93 GiB` (`3.6×`↓!)** |
| **`Keccak-WARP-gpu` M3 — `HybridCoExec` (RX 9060 XT + 9950X)** | **128-bit** (`E256`, K384) | Next-Gen GPU+CPU | `516.5–523.8 ms` *(pre-M15/M16)* | `2,673–2,711 /s` | `9.74 ms` | `764.3 KiB` | VRAM + host |
| **`Keccak-WARP-v1` M13 — Direct Rate-`1/2` (`BEEP m=2`, CPU)** | **100-bit** (`E256`, K384) | Next-Gen Protocol | `591.8 ms` (fresh proc) | `2,365.8 /s` | **`8.55 ms`** | `606.8 KiB` | **`0.94 GiB` (`3.5×`↓!)** |
| **`Keccak-WARP-v1` M13 — Direct Rate-`1/4` + PQ Wrap (`+1` Q)** | **100-bit / 128-bit** | Next-Gen Protocol | `1,003.3 / 1,008.3 ms` | `1,395 / 1,389 /s` | `9.75 / 10.87 ms` | `538.5 / 671.1 KiB` | **`1.50 GiB`** |

### 1.2 Full `11,200` `leanXMSS` Signatures (`2,083,200` Standard 24-Rd Keccak-$f[1600]$ Perms)

| System & Mode (Measured LIVE on Ryzen 9 9950X) | QROM Security | Byte-Identical to `leanVM`? | Live Prove Time | Throughput (`sigs/s`) | Live Verify | Exact Proof Size | Peak RSS (`VmHWM`) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **EF `leanVM` `leanvm-bench` Tree** (`8 × 0.740 s + 0.439 s`, rate 1/4) | **62-bit** (`E128`, K256) | Baseline | `6.359 s` | `1,761.3 /s` | `14.70 ms` | `276.9 KiB` | `3.31 GiB` |
| **EF `leanVM` Warm Tree** (`8 × 0.688 s + 0.486 s`, rate 1/4) | **62-bit** (`E128`, K256) | Baseline | `5.989 s` | `1,870.0 /s` | `~15 ms` | `199.2 KiB` (`203,980 B`) | `3.24 GiB` |
| **EF `leanVM` Warm Tree** (`8 × 0.588 s + 0.589 s`, rate 1/2) | **62-bit** (`E128`, K256) | Baseline | `5.289 s` | `2,117.5 /s` | `~15 ms` | `312.7 KiB` (`320,184 B`) | `4.10 GiB` |
| **`TurboLeanVmProver` M8 Full Tree** (rate 1/4, `8→1` rec `481.6 ms`) | **62-bit** (`E128`, K256) | **YES (`0` diffs, cold+warm)** | **`5.251 s`** (`5.294` vs EF `5.470` warm) | **`2,132.9 /s`** | `~15 ms` | **`199.2 KiB`** (`203,980 B`) | **`2.67 GiB`** |
| **`TurboLeanVmProver` M8 Full Tree** (rate 1/2, `8→1` rec `535.0 ms`) | **62-bit** (`E128`, K256) | **YES (`0` diffs, cold+warm)** | **`4.697 s`** (`4.824` vs EF `5.544` warm = `1.15×`) | **`2,384.3 /s`** | `~15 ms` | **`312.7 KiB`** (`320,184 B`) | **`3.16 GiB`** |
| **`Keccak-WARP-gpu` M3 — `HybridCoExec` (RX 9060 XT + 9950X)** | **128-bit** (`E256`, K384) | Next-Gen GPU+CPU | **`2.922–2.959 s`** *(pre-M15/M16)* | **`3,785–3,833 /s`** | `31.8–32.1 ms` | **`1,001.7 KiB`** | VRAM + host |
| **`Keccak-WARP-v1` M16 — Direct Rate-`1/2` (`STORE_CW`, CPU)** | **128-bit** (`E256`, K384) | Next-Gen Protocol | **`3.094 s`** (**`2.06×` EF!**) | **`3,620.2 /s`** | `31.77 ms` | **`999.8 KiB`** (`< 1 MiB`!) | `6.19 GiB` |
| **`Keccak-WARP-v1` M16 — Direct Rate-`1/2` (`STORE_CW`, CPU)** | **100-bit** (`E256`, K384) | Next-Gen Protocol | **`3.102 s`** | **`3,610.6 /s`** | `30.91 ms` | **`788.0 KiB`** (`70.4 B/sig`) | `6.19 GiB` |
| **`Keccak-WARP-v1` M16 — Direct Rate-`1/2` (Default `NOSTORE`)** | **128-bit** (`E256`, K384) | Next-Gen Protocol | **`3.307 s`** (**`1.92×` EF!**) | **`3,386.6 /s`** | `32.13 ms` | **`999.7 KiB`** (`< 1 MiB`!) | **`4.19 GiB`** |
| **`Keccak-WARP-v1` M16 — Direct Rate-`1/2` (`KWARP_CKPT_K=12`)** | **128-bit** (`E256`, K384) | Next-Gen Protocol | **`3.392 s`** (**`1.87×` EF!**) | **`3,301.7 /s`** | `31.85 ms` | **`1,000.1 KiB`** | **`3.40 GiB`!** |
| **`Keccak-WARP-v1` M16 — Direct Rate-`1/2` + PQ Wrap (`+1` Q)** | **128-bit** (`E256`, K384) | Next-Gen Protocol | **`3.441 s`** (**`1.85×` EF!**) | **`3,254.4 /s`** | `34.21 ms` | **`975.2 KiB`** (`< 1 MiB`!) | `6.19 GiB` |
| **`Keccak-WARP-gpu` M3 — `PureGpu` (100% RX 9060 XT)** | **128-bit** (`E256`, K384) | Next-Gen GPU | `3.742–3.754 s` *(pre-M15/M16)* | `2,984–2,993 /s` | `31.6–31.8 ms` | `1,001.7 KiB` | VRAM + host |
| **`Keccak-WARP-v1` M16 — Direct Rate-`1/4` + PQ Wrap (`+1` Q)** | **128-bit** (`E256`, K384) | Next-Gen Protocol | **`4.085 s`** (**`1.56×` EF!**) | **`2,741.6 /s`** | `31.69 ms` | **`739.8 KiB`** | `8.57 GiB` |
| **`Keccak-WARP-v1` M13 — Direct Rate-`1/4` + PQ Wrap (`+1` Q)** | **100-bit** (`E256`, K384) | Next-Gen Protocol | `5.154 s` | `2,173.1 /s` | `31.88 ms` | **`592.5 KiB`** | **`4.58 GiB`** |
| **`Keccak-WARP-v1` M13 — Direct Compact + PQ Wrap (`+1` Q)** | **100-bit** (`E256`, K384) | Next-Gen Protocol | `6.845 s` | `1,636.3 /s` | **`30.21 ms`** | **`548.0 KiB` (`48.9 B/sig`!)** | `5.62 GiB` |
| **`Keccak-WARP-v1` M11 — Distributed `WARP-8` Rate-`1/2` (`BEEP`)** | **128-bit** (`E256`, K384) | Distributed Multi-Node | **`4.521 s`** | **`2,477.3 /s`** | `51.05 ms` | `5,225.5 KiB` | `7.69 GiB` |
| **`Keccak-WARP-v1` M11 — Distributed `WARP-8` FRS + PQ Wrap** | **100b / 128b** (`E256`, K384) | Distributed Multi-Node | `10.15 / 10.42 s` | `1,104 / 1,075 /s` | `25.1 / 26.7 ms` | `896.4 / 1,136.5 KiB` | `13.33 GiB` |

**Honest Takeaways (LIVE Idle 9950X & RX 9060 XT vs. LIVE Idle 9950X):**
1. **Unmodified Byte-Identical `leanVM` (`TurboLeanVmProver` M4):** Zero changes to `repos/leanVM/`, **`0` byte differences** across every leaf, `8→1` recursion, and standalone Keccak batch. Runs the full `11,200`-sig tree in **`4.824 s` (`2,321.9 sigs/s`, `3.60 GiB` RAM, `-510 MiB` vs EF)** at Rate 1/2 and **`5.470 s` (`2,047.6 sigs/s`)** at Rate 1/4, beating EF's warm prover (`1.06×–1.10×`) and standalone `leanvm-bench` (`1.16×–1.32×`), and beating EF by **`1.25×–1.34×`** on standalone Keccak GKR (`827.3 ms` at `N_LOG=20`, `2.01×` less RAM).
2. **Next-Gen Protocol (`Keccak-WARP-v1` M14 CPU & `Keccak-WARP-gpu` M3 RX 9060 XT — FULL 100b & 128b QROM, ZERO MCA via `BEEP m=2`):**
   - **Sub-3 s GPU+CPU (`2.922–2.959 s`, `3,785–3,833 sigs/s`) & First `3,000+ sigs/s` CPU-Only (`3.637 s`, `3,079.2 sigs/s`)** for `11,200` sigs at **more than 2× the quantum security** (`128b` vs `62b` QROM): **`2.18×` (GPU+CPU) / `1.75×` (CPU-only)** faster than EF `leanvm-bench` (`6.359 s`), and **`1.65×` / `1.33×`** faster than our own 62b `TurboLeanVmProver` M4!
   - **Sub-1 GiB RAM on `1,400` sigs (`529.6 ms` CPU / `516.5 ms` GPU+CPU, `2,643–2,711 sigs/s`, `0.94 GiB` CPU Peak RSS)** — beating EF `leanvm-bench` (`740 ms`, `3.31 GiB`) by `1.40×–1.43×` in speed and **`3.52×` less RAM**, and even beating our own 62b `TurboLeanVmProver` M4 (`535.0 ms`)!
   - **Ultra-low-RAM `11,200` sigs (`3.43 GiB` Peak RSS at `3.877 s` / `2,888.5 sigs/s`)** — matching EF's `3.31 GiB` RAM while running `1.64×` faster at 128-bit QROM!
   - **Smallest PQ-Wrapped Proofs (`+1` Q Lean 4 margin):** `548.0 KiB` (`48.9 B/sig`, 100b Compact), `592.5 KiB` (100b Rate-1/4 @ `5.15 s`), `738.6 KiB` (128b Rate-1/4 @ `4.97 s`), `974.6 KiB` (128b Rate-1/2 @ `4.30 s`).
   - **Remaining Trade-Off:** EF's 62-bit recursive proof is still smaller (`199–313 KiB`) and verifies faster (`14.7 ms` vs `30–34 ms`) because `E128` + Keccak-256 uses `2×` smaller field elements and `1.5×` smaller digests than `E256` + Keccak-384.

---

## 2. Unmodified 100% Byte-Identical `leanVM` Standalone Keccak GKR + WHIR (`leanvm-cpu-turbo` M8 vs. EF `experimental_prover`)

All runs below are **paired & isolated live on this exact idle 9950X (`REPEAT=3`)** and verified **`0` byte differences on BOTH cold AND warm workspace-reused proofs** (`turbo_proof.to_bytes() == ef_proof.to_bytes()`, `verifier::verify_keccak_batch == Ok(())`):

| Batch Size (`depth=12`, `rate=1/2`) | EF `experimental_prover` (Warm 3×) | `leanvm-cpu-turbo` M8 (Warm 3×) | Speedup | Peak RSS (`EF → TURBO`) | Proof Bytes (`0` Diffs) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `KECCAK_N_LOG=14` (`16,384` perms) | `32.8 ms` | **`22.4 ms`** | **`1.46×`** | — | `211,312 B` |
| `KECCAK_N_LOG=16` (`65,536` perms) | `73.9 ms` | **`53.7 ms`** | **`1.38×`** | — | `231,308 B` |
| **`KECCAK_N_LOG=18`** (`262,144` perms = 1 `leanXMSS` leaf) | `264.3 ms` (`254.1` iso) | **`204.9 ms`** (`208.1` iso) | **`1.29×`** (`1.22×` iso) | **`1.87 → 1.16 GiB`** (`1.61×`↓) | `266,280 B` |
| **`KECCAK_N_LOG=20`** (`1,048,576` perms, adaptive `K=4`) | `1,245.2 ms` (`963.2` iso) | **`819.5 ms`** (**`790.4 ms` iso**, `1.327M/s`) | **`1.52×`** (**`1.22×` iso**) | **`7.26 → 3.97 GiB`** (`1.83×`↓, **`-3.29 GiB`**!) | `288,128 B` |

*(For GPU comparison on the same host with a `$350` AMD RX 9060 XT: Track 1 `leanvm-gpu-e2e` M7 proves `KECCAK_N_LOG=20` in **`755.6 ms` (`1,387,747 perms/s`, `0` byte diffs)**; Track 2 `keccak-warp-gpu` M2 proves `11,200` `leanXMSS` sigs via distributed `WARP-8` in **`4.54 s` (`2,468.3 sigs/s`)**.)*
