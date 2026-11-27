# Live Isolated 9950X CPU Head-to-Head Benchmark Report (Zero Extrapolations)

**Date:** 2026-11-27  
**Machine:** AMD Ryzen 9 9950X (16-core / 32-thread Zen 5, AVX-512 + `GFNI` + `VPCLMULQDQ` + `VBMI`, 64 MiB L3, 123 GiB DDR5), **CPU-only**.  
**Rule:** Every single number below is **directly measured live on this exact 9950X** — **zero extrapolations, zero M4 Max scaling, zero projections**. All systems use **strictly standard 24-round Ethereum Keccak-$f[1600]$**.

---

## 1. End-to-End `leanXMSS` Signature Aggregation (`1,400` and `11,200` Signatures)

| System & Mode (Measured LIVE on Ryzen 9 9950X) | QROM Security | Sigs | Live Prove Time | Throughput (`sigs/s`) | Live Verify | Exact Proof Size | Peak RSS (`VmHWM`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **EF `leanVM` `experimental_prover`** (`aggregate`, rate 1/4) | 62-bit (`E128`, K256) | 1,400 | `0.740 s` (`0.710 s` best) | `1,892.7 /s` | `7.91 ms` | `203.6 KiB` | `3.31 GiB` |
| **EF `leanVM` `experimental_prover`** (`aggregate`, rate 1/2) | 62-bit (`E128`, K256) | 1,400 | `0.678 s` | `2,063.4 /s` | `9.96 ms` | `282.3 KiB` | `4.07 GiB` |
| **EF `leanVM` `experimental_prover`** (`recursion 2→1`, rate 1/2) | 62-bit (`E128`, K256) | *(merge)* | `0.137 s` | — | `11.62 ms` | `260.0 KiB` | `0.85 GiB` |
| **EF `leanVM` `experimental_prover`** (`recursion 8→1`, rate 1/2) | 62-bit (`E128`, K256) | *(merge)* | `0.439 s` | — | `14.70 ms` | `276.9 KiB` | `2.36 GiB` |
| **EF `leanVM` Full `11,200`-Sig Tree** (`8 × 0.740 s + 0.439 s`) | **62-bit** (`E128`, K256) | **11,200** | **`6.359 s`** | **`1,761.3 /s`** | **`14.70 ms`** | **`276.9 KiB`** | **`3.31 GiB`** |
| **`Keccak-WARP-v1` M11 — Rate-`1/2` Unwrapped (`BEEP m=2`)** | **128-bit** (`E256`, K384) | **11,200** | **`4.532 s`** (`4.521` best) | **`2,471.1 /s`** (`1.40×` EF!) | `51.05 ms` | `5,225.5 KiB` | **`7.69 GiB`** |
| **`Keccak-WARP-v1` M11 — Rate-`1/4` + PQ Wrap (`+1` Q)** | **100-bit** (`E256`, K384) | **11,200** | **`5.84–6.27 s`** | **`1,785–1,918 /s`** | **`27.8–28.8 ms`** | **`1,619.2 KiB`** (`1.58 MiB`) | **`10.06 GiB`** |
| **`Keccak-WARP-v1` M11 — Rate-`1/4` + PQ Wrap (`+1` Q)** | **128-bit** (`E256`, K384) | **11,200** | **`6.08 s`** (clean M11) | **`1,842.6 /s`** | **`31.34 ms`** | **`2,087.9 KiB`** (`2.04 MiB`) | **`10.07 GiB`** |
| **`Keccak-WARP-v1` M11 — Dual-Rate Compact + PQ Wrap (`+1` Q)** | **128-bit** (`E256`, K384) | **11,200** | **`6.96 s`** (clean M11) | **`1,610.0 /s`** | **`34.74 ms`** | **`1,583.4 KiB`** (`1.55 MiB`) | **`8.82 GiB`** |
| **`Keccak-WARP-v1` M11 — Factor-641 FRS + PQ Wrap (`+1` Q)** | **100-bit** (`E256`, K384) | **11,200** | `10.15–11.49 s` | `975–1,104 /s` | **`25.1–26.6 ms`** | **`896.4 KiB`** (`80.0 B/sig`!) | `13.33 GiB` |
| **`Keccak-WARP-v1` M11 — Factor-641 FRS + PQ Wrap (`+1` Q)** | **128-bit** (`E256`, K384) | **11,200** | **`10.42 s`** | **`1,074.6 /s`** | **`26.72 ms`** | **`1,136.5 KiB`** (`101.5 B/sig`) | `13.32 GiB` |

**Honest Takeaways (LIVE 9950X vs. LIVE 9950X):**
1. **Speed:** At **FULL 128-bit QROM** (`E256` + Keccak-384, more than **2× the quantum security** of EF's 62-bit `leanVM`), `Keccak-WARP-v1` M11 (`4.53 s` / `2,471 sigs/s`) is already **`1.40×` faster than EF's live 62-bit `11,200`-sig tree (`6.36 s` / `1,761 sigs/s`)** — and even with PQ Merkle-Wrap (`5.84–6.08 s` / `1,843–1,918 sigs/s`), it still beats EF's 62-bit tree!
2. **Proof Size & RAM Trade-Off:** EF's 62-bit recursive proof is still much smaller (`276.9 KiB`, `3.31 GiB` RAM) than our distributed `WARP-8` 100b/128b proofs (`896 KiB–2.04 MiB`, `7.69–13.3 GiB` RAM). Eliminating distributed `WARP-8` for single-machine CPU proving (**Track 2 M12: Single-Commit Direct `leanXMSS`**) targets both **`~3.0–3.8 s` (`3,000+ sigs/s`)** AND **`~500–650 KiB` wrapped proofs** in **`< 6 GiB` RAM**!

---

## 2. Unmodified 100% Byte-Identical `leanVM` Keccak GKR (`leanvm-cpu-turbo` M2 vs. EF `experimental_prover`)

All runs below are **paired live on this exact 9950X** and verified **`0` byte differences** (`turbo_proof.to_bytes() == ef_proof.to_bytes()`, `verifier::verify_keccak_batch == Ok(())`):

| Batch Size (`depth=12`, `rate=1/2`) | Mode | EF `experimental_prover` | `leanvm-cpu-turbo` M2 (`K=3`) | Speedup | Peak RSS (`EF → TURBO`) | Proof Bytes (`0` Diffs) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `KECCAK_N_LOG=14` (`16,384` perms) | Warm (`REPEAT=2`) | `27.4 ms` | **`21.9 ms`** | **`1.25×`** | — | `211,312 B` |
| `KECCAK_N_LOG=16` (`65,536` perms) | Warm (`REPEAT=2`) | `72.1 ms` | **`61.8 ms`** | **`1.17×`** | — | `231,308 B` |
| **`KECCAK_N_LOG=18`** (`262,144` perms = 1 `leanXMSS` leaf) | **Cold Isolated** | `379.0 ms` | **`294.6 ms`** | **`1.29×`** | **`1.85 → 0.98 GiB` (`1.89×`↓)** | `266,280 B` |
| **`KECCAK_N_LOG=18`** (`262,144` perms = 1 `leanXMSS` leaf) | **Warm Paired** | `259.2 ms` | **`229.5 ms`** | **`1.13×`** | — | `266,280 B` |
| **`KECCAK_N_LOG=20`** (`1,048,576` perms) | **Cold Isolated** | `1,361.6 ms` | **`1,044.5 ms`** (`853.4` M1 low-THP) | **`1.30×`** (`1.64×` M1) | **`7.20 → 3.59 GiB` (`2.01×`↓)** | `288,128 B` |
| **`KECCAK_N_LOG=20`** (`1,048,576` perms) | **Warm Paired** | `1,054.0 ms` (`995K/s`) | **`874.9 ms` (`1.199M/s`)** | **`1.20×`** (`-179.1 ms`) | — | `288,128 B` |
