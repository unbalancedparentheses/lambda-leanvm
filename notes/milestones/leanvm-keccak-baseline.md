# Baseline Teardown: EF `leanVM` & `leanPCS` (Keccak + Binary Fields + Affine-Combiner WHIR)

- **Repos cloned:**
  - `repos/leanVM` (`leanEthereum/leanVM`)
  - `repos/leanPCS` (`leanEthereum/leanPCS`, incl. `eip-draft_leanPCS.md` dated 2026-11-01)
- **Core Hash:** Ethereum Keccak-256 (only hash primitive in the entire stack).

## 1. Exact Cryptographic Stack (Nov 2026)

- **Fields:**
  - Base field: $K = \mathrm{GF}(2)[x]/(x^{64} + x^4 + x^3 + x + 1)$ (`F64`)
  - Extension field: $E = K[y]/(y^2 + x y + 1)$ (`F128`, 1 VM word)
- **PCS:** WHIR / Ligerito over binary fields using **Affine Combiners** (*Chiesa, Weissenberg, Yogev, Zheng*, ePrint `2026/2863`: $f(x) + (\alpha + \beta x) g(x)$) — **no proximity gap conjecture**, targeting 125-bit ROM / 62-bit QROM soundness with per-round PoW grinding.
- **Keccak Proving (`keccak_gkr`):** **Hashcaster 2** (GKR + RMFE) + Binius64 ring switching + M3 arithmetization.
- **Formal Verification:** Lean 4 proofs in random-permutation model (`formal/`, `leanerVM`).

## 2. Official CPU Benchmarks (M4 Max, CPU only, no GPU)

| Workload | Throughput / Time | Proof Size | Verify | Peak RAM |
| :--- | :--- | :--- | :--- | :--- |
| `leanXMSS` aggregation (1,400 sigs, rate 1/4) | **0.702 s** (~2,000 sigs/s) | 203.6 KiB | 5.4 ms | 4.68 GiB |
| `leanSPHINCS` aggregation (500 sigs, rate 1/2) | **0.722 s** (~692 sigs/s) | 285.6 KiB | 6.0 ms | 5.43 GiB |
| `2-to-1 recursion` (rate 1/2) | **0.134 s** | 260.0 KiB | 8.8 ms | 0.75 GiB |
| **Keccak GKR batch (`2^20 = 1,048,576` perms)** | **1.207 s** (**869K perms/s**) | **281.4 KiB** | **2.7 ms** | — |

### Keccak GKR Time & Size Breakdown (`experimental_keccak_gkr`, `KECCAK_N_LOG=20`)
- **Time:**
  - `layers and openings` (GKR sumcheck + RMFE): **903.7 ms (74.9%)** ← **#1 Prover Bottleneck**
  - `commit` (Binary NTT + Keccak Merkle tree): **117.5 ms (9.7%)**
  - `pcs opening` (WHIR): **109.7 ms (9.1%)**
  - `witness`: **63.4 ms (5.3%)**
  - `output claim`: **12.3 ms (1.0%)**
- **Proof Size:** **281.4 KiB** total, of which **254.5 KiB (90.4%) is Merkle openings** and only 1,722 scalars (~27 KiB) are field elements ← **#1 Proof-Size Bottleneck**.

## 3. Immediate Research & Engineering Opportunities (Keccak-Targeted)

1. **GPU 1-Bit Binary Tensor Cores (`BMMA`: `AND + POPC`) for `leanVM`:**
   - `leanVM` has **no GPU prover** at all.
   - Its 74.9% Keccak GKR bottleneck (`layers and openings` — RMFE projections, bit-matrix products, binary sumcheck) and binary NTT/Ligerito encoding map directly onto NVIDIA 1-bit `BMMA` Tensor Cores (`mma.sync ... b1.b1 ... and.popc` mod 2) + SIMT Keccak Merkle hashing.
2. **Shrinking the 90.4% Merkle Opening Proof Size (`254.5 KiB`):**
   - Even with affine combiners (`2026/2863`), soundness is bounded by the **Johnson radius** ($1 - \sqrt{\rho}$).
   - **Folded-WHIR / Multiplicity-WHIR** over binary fields (using Chen–Zhang STOC 2025 capacity list-decoding) or **subtree-coupled queries** could cut Merkle openings by **2×–3×** (from ~280 KiB down to ~100 KiB) *while remaining conjecture-free*!
3. **Eliminating the `62-bit QROM` Gap:**
   - Notice `leanVM` currently gets **125-bit ROM / only 62-bit QROM** (because Grover halves PoW/collision/Fiat-Shamir bounds!). Designing a **QROM-tight** Keccak + binary PCS (fewer rounds, stronger round-by-round soundness, or higher-security Keccak-512/sponge modes where needed) is a sharp theoretical contribution.
4. **Zen 5 Local Benchmarking & Protocol Speedups:**
   - Local machine is an **AMD Ryzen 9 9950X** (16C/32T Zen 5 with AVX-512, `GFNI`, `VPCLMULQDQ`), and `leanVM/AGENTS.md` specifically notes Zen 5's CLMUL scarcity as a live optimization challenge.
