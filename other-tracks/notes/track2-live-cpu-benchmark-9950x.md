# Archived Track 2 (`Keccak-WARP`) Live 9950X CPU Benchmark Snapshot

> Archived from `notes/live-cpu-benchmark-9950x.md` when non-Track-1 research was moved into [`other-tracks/`](../).  
> For current **Track 1 byte-identical `leanVM`** (`0` verifier changes, `0` byte diffs) live benchmarks, see [`notes/live-cpu-benchmark-9950x.md`](../../notes/live-cpu-benchmark-9950x.md).

## `1,400` `leanXMSS` Signatures (`260,400` Standard 24-Rd Keccak-$f[1600]$ Perms)

| System & Mode (Measured LIVE on Ryzen 9 9950X) | QROM Security | Live Prove Time | Throughput (`sigs/s`) | Live Verify | Exact Proof Size | Peak RSS (`VmHWM`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **`Keccak-WARP-v1` M16 — Direct Rate-`1/2` (`BEEP m=2`, CPU)** | **128-bit** (`E256`, K384) | **`474.4 ms`** | **`2,951.1 /s`** | **`9.99 ms`** | `771.9 KiB` | **`0.93 GiB`** |
| **`Keccak-WARP-gpu` M3 — `HybridCoExec` (RX 9060 XT + 9950X)** | **128-bit** (`E256`, K384) | `516.5–523.8 ms` | `2,673–2,711 /s` | `9.74 ms` | `764.3 KiB` | VRAM + host |
| **`Keccak-WARP-v1` M13 — Direct Rate-`1/2` (`BEEP m=2`, CPU)** | **100-bit** (`E256`, K384) | `591.8 ms` | `2,365.8 /s` | **`8.55 ms`** | `606.8 KiB` | **`0.94 GiB`** |
| **`Keccak-WARP-v1` M13 — Direct Rate-`1/4` + PQ Wrap (`+1` Q)** | **100-bit / 128-bit** | `1,003.3 / 1,008.3 ms` | `1,395 / 1,389 /s` | `9.75 / 10.87 ms` | `538.5 / 671.1 KiB` | **`1.50 GiB`** |

## Full `11,200` `leanXMSS` Signatures (`2,083,200` Standard 24-Rd Keccak-$f[1600]$ Perms)

| System & Mode (Measured LIVE on Ryzen 9 9950X) | QROM Security | Live Prove Time | Throughput (`sigs/s`) | Live Verify | Exact Proof Size | Peak RSS (`VmHWM`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **`Keccak-WARP-gpu` M3 — `HybridCoExec` (RX 9060 XT + 9950X)** | **128-bit** (`E256`, K384) | **`2.922–2.959 s`** | **`3,785–3,833 /s`** | `31.8–32.1 ms` | **`1,001.7 KiB`** | VRAM + host |
| **`Keccak-WARP-v1` M16 — Direct Rate-`1/2` (`STORE_CW`, CPU)** | **128-bit** (`E256`, K384) | **`3.094 s`** | **`3,620.2 /s`** | `31.77 ms` | **`999.8 KiB`** | `6.19 GiB` |
| **`Keccak-WARP-v1` M16 — Direct Rate-`1/2` (`STORE_CW`, CPU)** | **100-bit** (`E256`, K384) | **`3.102 s`** | **`3,610.6 /s`** | `30.91 ms` | **`788.0 KiB`** | `6.19 GiB` |
| **`Keccak-WARP-v1` M16 — Direct Rate-`1/2` (Default `NOSTORE`)** | **128-bit** (`E256`, K384) | **`3.307 s`** | **`3,386.6 /s`** | `32.13 ms` | **`999.7 KiB`** | **`4.19 GiB`** |
| **`Keccak-WARP-v1` M16 — Direct Rate-`1/2` (`KWARP_CKPT_K=12`)** | **128-bit** (`E256`, K384) | **`3.392 s`** | **`3,301.7 /s`** | `31.85 ms` | **`1,000.1 KiB`** | **`3.40 GiB`** |
| **`Keccak-WARP-v1` M16 — Direct Rate-`1/2` + PQ Wrap (`+1` Q)** | **128-bit** (`E256`, K384) | **`3.441 s`** | **`3,254.4 /s`** | `34.21 ms` | **`975.2 KiB`** | `6.19 GiB` |
| **`Keccak-WARP-gpu` M3 — `PureGpu` (100% RX 9060 XT)** | **128-bit** (`E256`, K384) | `3.742–3.754 s` | `2,984–2,993 /s` | `31.6–31.8 ms` | `1,001.7 KiB` | VRAM + host |
| **`Keccak-WARP-v1` M16 — Direct Rate-`1/4` + PQ Wrap (`+1` Q)** | **128-bit** (`E256`, K384) | **`4.085 s`** | **`2,741.6 /s`** | `31.69 ms` | **`739.8 KiB`** | `8.57 GiB` |
| **`Keccak-WARP-v1` M13 — Direct Rate-`1/4` + PQ Wrap (`+1` Q)** | **100-bit** (`E256`, K384) | `5.154 s` | `2,173.1 /s` | `31.88 ms` | **`592.5 KiB`** | **`4.58 GiB`** |
| **`Keccak-WARP-v1` M13 — Direct Compact + PQ Wrap (`+1` Q)** | **100-bit** (`E256`, K384) | `6.845 s` | `1,636.3 /s` | **`30.21 ms`** | **`548.0 KiB`** | `5.62 GiB` |
| **`Keccak-WARP-v1` M11 — Distributed `WARP-8` Rate-`1/2` (`BEEP`)** | **128-bit** (`E256`, K384) | **`4.521 s`** | **`2,477.3 /s`** | `51.05 ms` | `5,225.5 KiB` | `7.69 GiB` |
| **`Keccak-WARP-v1` M11 — Distributed `WARP-8` FRS + PQ Wrap** | **100b / 128b** (`E256`, K384) | `10.15 / 10.42 s` | `1,104 / 1,075 /s` | `25.1 / 26.7 ms` | `896.4 / 1,136.5 KiB` | `13.33 GiB` |
