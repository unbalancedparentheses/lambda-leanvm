# Live 9950X CPU Head-to-Head Benchmark Report — Byte-Identical `leanVM` (Zero Verifier Changes)

**Date:** 2026-11-28 (Milestone 15 Standard & PGO verified! See [`notes/track1-cpu-turbo-m15.md`](track1-cpu-turbo-m15.md))  
**Machine:** AMD Ryzen 9 9950X (16-core / 32-thread Zen 5, AVX-512 + `GFNI` + `VPCLMULQDQ` + `VBMI`, dual 32 MiB CCD L3, 123 GiB DDR5), **CPU-only**.  
**Invariants:**
- **`repos/leanVM/` is 100% untouched** — zero changes to EF's verifier or protocol.
- **Bit-for-bit identical proofs (`turbo_proof.to_bytes() == ef_proof.to_bytes()`, `0` byte differences)** verified on all leaves and `8→1` recursion proofs (Standard & PGO) by EF's unmodified `aggregation::verify` and `verifier::verify_keccak_batch`.
- **Zero extrapolations:** every single number below is directly measured live warm-vs-warm on this exact 9950X.

> **Milestone 15 Warm-vs-Warm `leanXMSS` `8→1` Verified Records (`0` Byte Diffs):**
> - **Rate `1/2` `8→1` Continuous (`4`-Worker CCD, `89,600`–`134,400` sigs, `stagger=400ms`):** **`3.814 s/tree` (`2,936.4 sigs/s`!)** on `8` trees / **`3.826 s/tree` (`2,927.4 sigs/s`)** on `12` trees at **`15.73 GiB`** workers (vs EF `16.45–16.49 GiB` / `4.469–4.473 s/tree` / `2,504–2,506 sigs/s` in the same pipeline, and EF stock warm `5.119–5.263 s` / `2,128–2,188 sigs/s` = **`1.34×–1.38×` faster / `+748 to +808 sigs/s`!**)
> - **Rate `1/2` `8→1` Continuous Low-RAM (`2`-Worker CCD, `89,600` sigs, `12T`/CCD):** **`3.910–3.922 s/tree` (`2,856–2,864 sigs/s`!)** at **`8.07 GiB`** workers (vs EF `8.21 GiB` / `4.715 s/tree` / `2,375 sigs/s` piped = **`1.21×`**, **`1.31×–1.35×`** vs EF stock!)
> - **Rate `1/4` `8→1` Continuous (`2`-Worker CCD `phys_only=1`, `89,600` sigs, PGO):** **`4.559 s/tree` (`2,456.4 sigs/s`!)** at **`6.17 GiB`** workers (vs EF `6.63 GiB` / `5.243 s/tree` / `2,136 sigs/s` piped = **`1.15×`**, **`1.18×–1.19×`** vs EF stock!)
> - **Rate `1/2` `11,200`-sig Single Tree (2-CCD / Seq):** **`4.013 s` 2-CCD (`2,791 sigs/s`, `6.03 GiB`)** | **`4.121 s` Seq PGO (`2,718 sigs/s`, `3.02–3.04 GiB` = `-26%` RAM!)**
> - **Rate `1/2` `1,400` Leaf (paired warm):** **`454.1 ms` PGO (`3,083 sigs/s`, `1.29×`) / `457.8 ms` Std (`3,058 sigs/s`, `3.02–3.04 GiB`)**

*(Archived non-Track-1 Track 2 `Keccak-WARP` benchmark rows have been moved to [`other-tracks/notes/track2-live-cpu-benchmark-9950x.md`](../other-tracks/notes/track2-live-cpu-benchmark-9950x.md).)*

---

## 1. End-to-End `leanXMSS` Signature Aggregation (`1,400` and `11,200` Signatures)

### 1.1 Single-Batch `1,400` `leanXMSS` Signatures (`260,400` Standard 24-Rd Keccak-$f[1600]$ Perms)

| System & Mode (Measured LIVE on Clean-Idle 9950X) | Byte-Identical to EF? | Cold Prove | Warm Prove (Paired / Iso) | Throughput (`sigs/s`) | Proof Size | Peak RSS (`VmHWM`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **EF `leanVM` `leanvm-bench`** (rate `1/4`, standalone) | Baseline | `740.0 ms` | — | `1,892.7 /s` | `203.6 KiB` | `3.31 GiB` |
| **EF `leanVM` `leanvm-bench`** (rate `1/2`, standalone) | Baseline | `678.0 ms` | — | `2,063.4 /s` | `282.3 KiB` | `4.07 GiB` |
| **EF `leanVM`** (rate `1/4`, paired / isolated) | Baseline | `1,375.3 ms` | `654.0 ms` / `641.0 ms` | `2,140.7–2,184.1 /s` | `208,436 B` | `3.24 GiB` |
| **EF `leanVM`** (rate `1/2`, paired / isolated) | Baseline | `1,323.2 ms` | `588.5 ms` / `537.6 ms` | `2,378.9–2,604.2 /s` | `289,096 B` | `4.10 GiB` |
| **`TurboLeanVmProver` M10** (rate `1/4`) | **YES (`0` diffs)** | **`646.7 ms` (`2.13×`)** | **`610.1 ms` / `616.3 ms`** (`591.9` VM) | **`2,294.7 /s`** | **`208,436 B`** | **`2.66 GiB`** (**`-594 MiB` / `1.22×`↓**) |
| **`TurboLeanVmProver` M10** (rate `1/2`) | **YES (`0` diffs)** | **`512.0 ms` (`2.58×`)** | **`544.7 ms` / `526.3 ms`** (best **`498.3 ms` / `484.5 ms` VM**) | **`2,660–2,809 /s`** | **`289,096 B`** | **`3.16 GiB`** (**`-960 MiB` / `1.30×`↓**) |

### 1.2 Full `11,200` `leanXMSS` Signatures (`8→1` Recursive Tree, `2,083,200` Standard 24-Rd Keccaks)

| System & Mode (Measured LIVE on Clean-Idle 9950X) | Byte-Identical to EF? | `8→1` Rec Time | Full `11,200`-Sig Tree Time | Throughput (`sigs/s`) | Proof Size | Peak RSS (`VmHWM`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **EF `leanVM` `leanvm-bench` Tree** (rate `1/4`) | Baseline | `439.0 ms` | `6.359 s` | `1,761.3 /s` | `276.9 KiB` | `3.31 GiB` |
| **EF `leanVM` Warm Tree** (rate `1/4`, matched `8×leaf+rec`) | Baseline | `480.7 ms` | `5.712 s` | `1,960.7 /s` | `203,980 B` | `3.24 GiB` |
| **EF `leanVM` Warm Tree** (rate `1/2`, matched `8×leaf+rec`) | Baseline | `557.9 ms` | `5.266 s` | `2,127.0 /s` | `320,184 B` | `4.10 GiB` |
| **`TurboLeanVmProver` M10 Sequential** (rate `1/4`) | **YES (`0` diffs)** | **`462.6 ms` (`432.4` VM)** | **`5.344 s`** warm (`5.477 s` full) | **`2,095.8 /s`** | **`203,980 B`** | **`<= 2.66 GiB`** (`1.22×`↓) |
| **`TurboLeanVmProver` M10 Sequential** (rate `1/2`) | **YES (`0` diffs)** | **`528.3 ms` (`505.3` VM)** | **`4.770 s`** full (`4.886 s` warm) | **`2,348.0 /s`** | **`320,184 B`** | **`<= 3.16 GiB`** (`1.30×`↓) |
| **`TurboLeanVmProver` M10 2-CCD Concurrent** (rate `1/4`, `CONCURRENT_LEAVES=2`) | **YES (`0` diffs)** | **`470.5 ms`** | **`5.071 s` pair / `5.166 s` iso** (**`1.11×–1.13×`**) | **`2,168–2,209 /s`** | **`203,980 B`** | `5.20 GiB` (2 CCD workers) / `2.16 GiB` rec |
| **`TurboLeanVmProver` M10 2-CCD Concurrent** (rate `1/2`, `CONCURRENT_LEAVES=2`) | **YES (`0` diffs)** | **`535.6 ms`** | **`4.444 s`** (**`1.19×` warm / `1.43×` bench!**) | **`2,520.1 /s`** | **`320,184 B`** | `6.21 GiB` (2 CCD workers) / `3.69 GiB` rec |

---

## 2. Standalone Byte-Identical `leanVM` Keccak GKR + WHIR (`leanvm-cpu-turbo` M10 vs. EF `experimental_prover`)

All runs below are measured live on this exact clean-idle 9950X (`REPEAT=3`) and verified **`0` byte differences on BOTH cold AND warm proofs** (`verifier::verify_keccak_batch == Ok(())`):

| Batch Size (`depth=12`, `rate=1/2`) | EF `experimental_prover` (Warm 3×) | **`leanvm-cpu-turbo` M10** (Warm 3×) | Speedup | Peak RSS (`EF → TURBO`) | Proof Bytes (`0` Diffs) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `KECCAK_N_LOG=14` (`16,384` perms) | `27.4 ms` | **`19.5 ms`** (first sub-20 ms!) | **`1.41×`** | — | `211,312 B` |
| `KECCAK_N_LOG=16` (`65,536` perms) | `70.6 ms` | **`59.8 ms`** | **`1.18×`** | — | `231,308 B` |
| **`KECCAK_N_LOG=18`** (`262,144` perms = 1 `leanXMSS` leaf) | `269.5 ms` pair / `245.2 ms` iso | **`223.5 ms` pair / `233.8 ms` iso** | **`1.21×` pair / `1.05×` iso** | **`1.87 → 1.16 GiB`** (**`1.61×`↓**) | `266,280 B` |
| **`KECCAK_N_LOG=20`** (`1,048,576` perms, adaptive `K=4`) | `1,041.1 ms` pair / `947.3 ms` iso | **`800.4 ms` pair / `804.8 ms` iso** (`gkr 565.4 < EF 582.4`) | **`1.30×` pair / `1.18×` iso** | **`7.26 → 3.97 GiB`** (**`1.83×`↓, `-3.29 GiB`**) | `288,128 B` |

*(For byte-identical GPU comparison on the same host with a `$350` AMD RX 9060 XT: [`gpu/leanvm-gpu-e2e/`](../gpu/leanvm-gpu-e2e/) M7 proves `KECCAK_N_LOG=20` in **`755.6 ms` (`1,387,747 perms/s`, `0` byte diffs)**.)*
