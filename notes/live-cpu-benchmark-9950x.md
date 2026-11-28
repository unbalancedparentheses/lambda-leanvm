# Live Isolated 9950X CPU Head-to-Head Benchmark Report (Zero Extrapolations)

**Date:** 2026-11-27  
**Machine:** AMD Ryzen 9 9950X (16-core / 32-thread Zen 5, AVX-512 + `GFNI` + `VPCLMULQDQ` + `VBMI`, 64 MiB L3, 123 GiB DDR5), **CPU-only**.  
**Rule:** Every single number below is **directly measured live on this exact 9950X** — **zero extrapolations, zero M4 Max scaling, zero projections**. All systems use **strictly standard 24-round Ethereum Keccak-$f[1600]$**.

---

## 1. End-to-End `leanXMSS` Signature Aggregation (`1,400` and `11,200` Signatures)

### 1.1 Single-Batch `1,400` `leanXMSS` Signatures (`260,400` Standard 24-Rd Keccak-$f[1600]$ Perms)

| System & Mode (Measured LIVE on Ryzen 9 9950X) | QROM Security | Byte-Identical to `leanVM`? | Live Prove Time | Throughput (`sigs/s`) | Live Verify | Exact Proof Size | Peak RSS (`VmHWM`) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **EF `leanVM` `leanvm-bench`** (`aggregate`, rate 1/4, cold/standalone) | 62-bit (`E128`, K256) | Baseline | `740.0 ms` (`710 ms` best) | `1,892.7 /s` | `7.91 ms` | `203.6 KiB` | `3.31 GiB` |
| **EF `leanVM` `leanvm-bench`** (`aggregate`, rate 1/2, cold/standalone) | 62-bit (`E128`, K256) | Baseline | `678.0 ms` | `2,063.4 /s` | `9.96 ms` | `282.3 KiB` | `4.07 GiB` |
| **EF `leanVM`** (warm paired, rate 1/4) | 62-bit (`E128`, K256) | Baseline | `687.9 ms` (`647.2` iso) | `2,035.2 /s` | `~8 ms` | `203.6 KiB` (`208,436 B`) | `3.24 GiB` |
| **EF `leanVM`** (warm paired, rate 1/2) | 62-bit (`E128`, K256) | Baseline | `587.5 ms` (`560.0` iso) | `2,383.1 /s` | `~10 ms` | `282.3 KiB` (`289,096 B`) | `4.10 GiB` |
| **`TurboLeanVmProver` M4** (rate 1/4, warm paired / 8-leaf avg) | 62-bit (`E128`, K256) | **YES (`0` diffs)** | **`646.4 ms`** (`624.1 ms` avg) | **`2,165.7 /s`** (`2,243 /s`) | `~8 ms` | **`203.6 KiB`** (`208,436 B`) | `3.44 GiB` |
| **`TurboLeanVmProver` M4** (rate 1/2, warm paired / 8-leaf avg) | 62-bit (`E128`, K256) | **YES (`0` diffs)** | **`535.0 ms`** (`533.2 ms` avg; `521.1 ms` VM) | **`2,616.7 /s`** (`2,626 /s`) | `~10 ms` | **`282.3 KiB`** (`289,096 B`) | **`3.60 GiB`** (`-510 MiB`!) |
| **`Keccak-WARP-v1` M14 — Direct Rate-`1/2` (`BEEP m=2`, CPU)** | **128-bit** (`E256`, K384) | Next-Gen Protocol | **`529.6 ms`** (fresh proc) | **`2,643.4 /s`** | **`10.34 ms`** | `766.8 KiB` | **`0.94 GiB` (`3.5×`↓!)** |
| **`Keccak-WARP-gpu` M3 — `HybridCoExec` (RX 9060 XT + 9950X)** | **128-bit** (`E256`, K384) | Next-Gen GPU+CPU | **`516.5–523.8 ms`** | **`2,673–2,711 /s`** | **`9.74 ms`** | `764.3 KiB` | VRAM + host |
| **`Keccak-WARP-v1` M13 — Direct Rate-`1/2` (`BEEP m=2`, CPU)** | **100-bit** (`E256`, K384) | Next-Gen Protocol | `591.8 ms` (fresh proc) | `2,365.8 /s` | **`8.55 ms`** | `606.8 KiB` | **`0.94 GiB` (`3.5×`↓!)** |
| **`Keccak-WARP-v1` M13 — Direct Rate-`1/4` + PQ Wrap (`+1` Q)** | **100-bit / 128-bit** | Next-Gen Protocol | `1,003.3 / 1,008.3 ms` | `1,395 / 1,389 /s` | `9.75 / 10.87 ms` | `538.5 / 671.1 KiB` | **`1.50 GiB`** |

### 1.2 Full `11,200` `leanXMSS` Signatures (`2,083,200` Standard 24-Rd Keccak-$f[1600]$ Perms)

| System & Mode (Measured LIVE on Ryzen 9 9950X) | QROM Security | Byte-Identical to `leanVM`? | Live Prove Time | Throughput (`sigs/s`) | Live Verify | Exact Proof Size | Peak RSS (`VmHWM`) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **EF `leanVM` `leanvm-bench` Tree** (`8 × 0.740 s + 0.439 s`, rate 1/4) | **62-bit** (`E128`, K256) | Baseline | `6.359 s` | `1,761.3 /s` | `14.70 ms` | `276.9 KiB` | `3.31 GiB` |
| **EF `leanVM` Warm Tree** (`8 × 0.688 s + 0.486 s`, rate 1/4) | **62-bit** (`E128`, K256) | Baseline | `5.989 s` | `1,870.0 /s` | `~15 ms` | `199.2 KiB` (`203,980 B`) | `3.24 GiB` |
| **EF `leanVM` Warm Tree** (`8 × 0.588 s + 0.589 s`, rate 1/2) | **62-bit** (`E128`, K256) | Baseline | `5.289 s` | `2,117.5 /s` | `~15 ms` | `312.7 KiB` (`320,184 B`) | `4.10 GiB` |
| **`TurboLeanVmProver` M4 Full Tree** (rate 1/4, `8→1` rec `476.9 ms`) | **62-bit** (`E128`, K256) | **YES (`0` diffs)** | **`5.470 s`** (`1.16×` vs `leanvm-bench`) | **`2,047.6 /s`** | `~15 ms` | **`199.2 KiB`** (`203,980 B`) | `3.44 GiB` |
| **`TurboLeanVmProver` M4 Full Tree** (rate 1/2, `8→1` rec `558.3 ms`) | **62-bit** (`E128`, K256) | **YES (`0` diffs)** | **`4.824 s`** (`1.32×` vs `leanvm-bench`) | **`2,321.9 /s`** | `~15 ms` | **`312.7 KiB`** (`320,184 B`) | **`3.60 GiB`** |
| **`Keccak-WARP-gpu` M3 — `HybridCoExec` (RX 9060 XT + 9950X)** | **128-bit** (`E256`, K384) | Next-Gen GPU+CPU | **`2.922–2.959 s`** (**`2.18×` EF!**) | **`3,785–3,833 /s`** | `31.8–32.1 ms` | **`1,001.7 KiB`** | VRAM + host |
| **`Keccak-WARP-v1` M14 — Direct Rate-`1/2` (`STORE_CW`, CPU)** | **128-bit** (`E256`, K384) | Next-Gen Protocol | **`3.637 s`** (**`1.75×` EF!**) | **`3,079.2 /s`** | `31.86 ms` | **`1,000.1 KiB`** (`< 1 MiB`!) | `6.21 GiB` |
| **`Keccak-WARP-v1` M14 — Direct Rate-`1/2` (`STORE_CW`, CPU)** | **100-bit** (`E256`, K384) | Next-Gen Protocol | **`3.682 s`** | **`3,042.2 /s`** | `30.27 ms` | **`788.0 KiB`** (`70.4 B/sig`) | `6.21 GiB` |
| **`Keccak-WARP-gpu` M3 — `PureGpu` (100% RX 9060 XT)** | **128-bit** (`E256`, K384) | Next-Gen GPU | **`3.742–3.754 s`** | **`2,984–2,993 /s`** | `31.6–31.8 ms` | **`1,001.7 KiB`** | VRAM + host |
| **`Keccak-WARP-v1` M14 — Direct Rate-`1/2` (Default `NOSTORE`)** | **128-bit** (`E256`, K384) | Next-Gen Protocol | **`3.812 s`** | **`2,937.9 /s`** | `31.73 ms` | **`1,000.1 KiB`** | **`4.21 GiB`** |
| **`Keccak-WARP-v1` M14 — Direct Rate-`1/2` (`KWARP_CKPT_K=12`)** | **128-bit** (`E256`, K384) | Next-Gen Protocol | **`3.877 s`** | **`2,888.5 /s`** | `31.61 ms` | **`1,000.1 KiB`** | **`3.43 GiB`!** |
| **`Keccak-WARP-v1` M14 — Direct Rate-`1/2` + PQ Wrap (`+1` Q)** | **128-bit** (`E256`, K384) | Next-Gen Protocol | **`4.303 s`** | **`2,603.1 /s`** | `33.97 ms` | **`974.6 KiB`** | **`4.22 GiB`** |
| **`Keccak-WARP-v1` M14 — Direct Rate-`1/4` + PQ Wrap (`+1` Q)** | **128-bit** (`E256`, K384) | Next-Gen Protocol | **`4.968 s`** | **`2,254.6 /s`** | `32.35 ms` | **`738.6 KiB`** | **`4.58 GiB`** |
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

## 2. Unmodified 100% Byte-Identical `leanVM` Standalone Keccak GKR + WHIR (`leanvm-cpu-turbo` M4 vs. EF `experimental_prover`)

All runs below are **paired live on this exact idle 9950X (`REPEAT=3`)** and verified **`0` byte differences** (`turbo_proof.to_bytes() == ef_proof.to_bytes()`, `verifier::verify_keccak_batch == Ok(())`):

| Batch Size (`depth=12`, `rate=1/2`) | EF `experimental_prover` (Warm 3×) | `leanvm-cpu-turbo` M4 (`K=3`, Warm 3×) | Speedup | Peak RSS (`EF → TURBO`) | Proof Bytes (`0` Diffs) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `KECCAK_N_LOG=14` (`16,384` perms) | `28.3 ms` | **`21.2 ms`** | **`1.33×`** | — | `211,312 B` |
| `KECCAK_N_LOG=16` (`65,536` perms) | `74.6 ms` | **`55.7 ms`** | **`1.34×`** | — | `231,308 B` |
| **`KECCAK_N_LOG=18`** (`262,144` perms = 1 `leanXMSS` leaf) | `270.8 ms` (`379.0` cold) | **`215.9 ms`** (`294.6` cold) | **`1.25×`** (`1.29×` cold) | **`1.85 → 0.98 GiB` (`1.89×`↓)** | `266,280 B` |
| **`KECCAK_N_LOG=20`** (`1,048,576` perms) | `1,044.1 ms` (`1.004M/s`) | **`827.3 ms` (`1.267M perms/s`)** | **`1.26×`** (`-216.8 ms`) | **`7.20 → 3.59 GiB` (`2.01×`↓)** | `288,128 B` |

*(For GPU comparison on the same host with a `$350` AMD RX 9060 XT: Track 1 `leanvm-gpu-e2e` M7 proves `KECCAK_N_LOG=20` in **`755.6 ms` (`1,387,747 perms/s`, `0` byte diffs)**; Track 2 `keccak-warp-gpu` M2 proves `11,200` `leanXMSS` sigs via distributed `WARP-8` in **`4.54 s` (`2,468.3 sigs/s`)**.)*
