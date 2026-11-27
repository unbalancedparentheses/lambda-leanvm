# Track 2 Protocol Spec v1: Keccak-Heavy Binary-Field Proving System (WARP + QROM-Hardened Affine-WHIR / Binary FRS)

- **Date:** 2026-11-27
- **Target Workload:** Keccak-heavy proving (`leanXMSS` / `leanSPHINCS` aggregation, Keccak Merkle proofs, Ethereum consensus proofs) staying natively in **characteristic-2 binary fields** for `Hashcaster 2` + `M4RI-8` Keccak GKR acceleration.
- **Reproducible Quantitative Model & Unit Tests:** [keccak_protocol_model.py](file:///home/unbalancedparen/projects/zk-research/prototypes/soundness-calc/keccak_protocol_model.py) (reusing exact `CWYZ26` solver from [compare_pcs.py](file:///home/unbalancedparen/projects/zk-research/prototypes/soundness-calc/compare_pcs.py))
- **Prior Milestone & Hardware Baselines:** [track2-multiplicity-whir-analysis.md](file:///home/unbalancedparen/projects/zk-research/design/track2-multiplicity-whir-analysis.md), [leanvm-keccak-baseline.md](file:///home/unbalancedparen/projects/zk-research/notes/leanvm-keccak-baseline.md), [rx9060xt-vs-9950x-baseline.md](file:///home/unbalancedparen/projects/zk-research/notes/rx9060xt-vs-9950x-baseline.md)

---

## Executive Summary & v1 Recommendation

Our Milestone 2 analysis resolves three central questions for a Keccak-heavy, binary-field, 100–128-bit QROM proving system:

1. **Binary-Field Capacity Codes (Folded-RS inside char 2):**
   - **Small-block $\mathrm{GF}(2^{16})$ FRS ($N \le 65{,}535$) fails for large (128 MiB) witnesses** due to the hard matrix-commitment invariant $\text{LeafBytes} = \text{EncodedBytes} / n_0$: $n_0 \le 4{,}369$ forces $\ge 122.9$ KiB leaves and **11.3 MiB proofs** (viable only for tiny $\le 2$ MiB circuits).
   - **Fermat-smooth $\mathrm{GF}(2^{32})$ FRS ($N = 3 \cdot 5 \cdot 17 \cdot 65537 = 16.71\text{M}$, $s = 51$, $n_0 = 327{,}685$)** still has 1,632 B leaves at 128 MiB rate 1/4, making its finite-$s$ Chen–Zhang proof (**488.6 KiB** at 100b QROM) *larger* than `leanVM` Affine-WHIR (**383.8 KiB**).
   - **Factor-641 $\mathrm{GF}(2^{64})$ Binary FRS ($N = 3 \cdot 5 \cdot 17 \cdot 257 \cdot 641 = 42{,}007{,}935$, $s = 51$, $n_0 = 823{,}685$, $\rho = 0.200$)** is the **cleanest binary capacity code**: every prime factor is $\le 641$ (enabling L2/LDS-resident Good–Thomas PFA on **`M4RI-8`** without any global length-65537 Rader FFT), it embeds directly in `leanVM`'s $\mathrm{GF}(2^{64}) \subset \mathrm{GF}(2^{256})$ tower, and its monomial-basis column weights are trivially MLE-friendly in char 2 ($\widetilde{W}_x(r) = \prod_{b} (1 + r_b(1 + x^{2^b}))$).
   - **Honest Verdict:** Under *today's* finite-$s$ Chen–Zhang bound, Factor-641 Binary FRS (**396.8 KiB** at 100b QROM) roughly ties Affine-WHIR (**383.8 KiB**). It wins meaningfully (**278.7 KiB**, **-27.4%**) only once tight concrete constants for Goyal–Guruswami (`2025/2054`) asymptotic capacity are derived!
2. **WARP Linear-Time Hash Accumulation (`ePrint 2025/753`) Is the Dominant Systems Win for Keccak Aggregation:**
   - WARP is field-agnostic (works natively over $\mathrm{GF}(2^{64}) / \mathrm{GF}(2^{256})$ with **Keccak-384**) and plugs directly into **Chiesa–Di–Hu–Zheng (`ePrint 2025/2166`, EUROCRYPT 2026)** for provable **100-bit and 128-bit QROM** unbounded-depth accumulation.
   - Upgrading `leanVM`'s 2-to-1 recursive STARK tree to 100b/128b QROM causes per-child recursive Keccak hashes to explode (`3,351` $\to$ **`6,009` / `7,687`**). Replacing local tree nodes with **WARP $M$-to-1 accumulation** eliminates ALL per-leaf WHIR openings and ALL intermediate NTTs, cutting per-child verifier Keccaks in half (`3,007` / `3,860`) and making **100-bit QROM (`6.45 s` CPU / `321 ms` GPU for 11,200 `leanXMSS` sigs) *faster* than `leanVM`'s 62-bit QROM baseline (`6.55 s` CPU / `446 ms` GPU)!**
3. **Recommended v1 Architecture (`Keccak-WARP-v1`):**
   - **Frontend:** `leanVM` Binary Keccak GKR (`Hashcaster 2` + `M4RI-8` GPU kernel at 108.5 TOPS-bit) over $K = \mathrm{GF}(2^{64})$, challenge field **$E = \mathrm{GF}(2^{256})$**, hash **Keccak-384** (48 B digest, 128-bit BHT QROM collision security).
   - **Local Aggregation:** **WARP $M$-to-1** ($M = 8\text{--}16$) linear-time accumulation over binary codewords (zero leaf WHIR, zero accumulation NTTs).
   - **Terminal Decider (v1.0 — Ship Now, 100% Conjecture-Free):** **QROM-Hardened Affine-Combiner WHIR** (`CWYZ26` `2026/2863` + `CDHZ25` `2025/2166`, 2 OOD samples, 0 fold/batch/OOD grinding at 100b QROM, `10/17/0/20` at 128b QROM) $\implies$ **383.8 KiB (100b QROM) / 493.1 KiB (128b QROM)**, **321–345 ms GPU** for 11,200 `leanXMSS` signatures.
   - **Terminal Decider (v1.5 — Capacity Upgrade Path):** Swap L0 code to **Factor-641 $\mathrm{GF}(2^{64})$ Binary FRS ($s = 51$)** once finite-constant `2025/2054` MCA witnesses are tightened $\implies$ **278.7 KiB** at 100b QROM (100% binary, zero prime-field conversion).

---

## 1. Binary-Field Capacity Codes: Honest Assessment of Small-Block & Fermat-Smooth Binary FRS

In [Milestone 1](file:///home/unbalancedparen/projects/zk-research/design/track2-multiplicity-whir-analysis.md), we proved that characteristic-2 Hasse-derivative multiplicity codes with $s = 2^k$ collapse via Frobenius isometry to $s$-interleaved RS codes and cannot exceed the Johnson bound. **Folded Reed–Solomon (FRS) codes**, by contrast, use multiplicative $\gamma$-shifts $\bigl(f(x), f(\gamma x), \dots, f(\gamma^{s-1} x)\bigr)$ on a multiplicative subgroup $H = \langle \gamma \rangle \subseteq \mathbb{F}_{2^m}^\times$ of order $N_{\mathrm{pts}} = s \cdot n \mid (2^m - 1)$. Both **Chen–Zhang (STOC 2025, `arXiv:2408.15925`)** and **Goyal–Guruswami (`ePrint 2025/2054`, STOC 2026)** hold for FRS in **arbitrary characteristic**, including characteristic $2$.

### 1.1 Algebraic & Hardware Compatibility with Binary Keccak GKR

1. **Exact Binary Tower:** $\mathrm{GF}(2^{16}) \subset \mathrm{GF}(2^{32}) \subset \mathrm{GF}(2^{64}) \subset \mathrm{GF}(2^{256})$. Witness bits from `Hashcaster 2` / `M4RI-8` Keccak GKR pack directly into $\mathrm{GF}(2^{32})$ or $\mathrm{GF}(2^{64})$ with **zero base-field conversion**.
2. **Exact Power-of-Two Witness Length + MLE-Friendly Monomial Weights (Verified in Unit Tests):**
   Even though $|H| = N_{\mathrm{pts}}$ is odd (dividing $2^m - 1$), the message polynomial $P(X) = \sum_{j=0}^{2^\kappa - 1} f_j X^j$ takes an **exact power-of-two** $K = 2^\kappa$ witness elements (zero padding waste!). In characteristic $2$, evaluating $P(x)$ at any $x \in H$ (including every FRS shift $\gamma^t \alpha$) is a rank-1 tensor inner product:
   $$P(x) \;=\; \bigl\langle f,\; W_x \bigr\rangle, \qquad \widetilde{W}_x(r_0, \dots, r_{\kappa-1}) \;=\; \prod_{b=0}^{\kappa-1} \Bigl(1 + r_b\bigl(1 + x^{2^b}\bigr)\Bigr).$$
   Because Frobenius squaring $x \mapsto x^{2^b}$ is $\mathbb{F}_2$-linear and virtually free in binary fields, evaluating $\widetilde{W}_x(r)$ costs only $\kappa$ squarings and $\kappa$ multiplications — *simpler* than `leanVM`'s novel-basis subspace weights! Verified computationally over $\mathrm{GF}(2^{16})$, $\mathrm{GF}(2^{32})$, and `leanVM`'s $\mathrm{GF}(2^{64})$ in [keccak_protocol_model.py](file:///home/unbalancedparen/projects/zk-research/prototypes/soundness-calc/keccak_protocol_model.py).

### 1.2 The Hard Matrix-Leaf Invariant: Why $\mathrm{GF}(2^{16})$ Fails on 128 MiB Witnesses & Why Factor-641 $\mathrm{GF}(2^{64})$ Wins

For any Ligerito/WHIR matrix commitment to a witness of size $W$ bytes at code rate $\rho$ with $n_0$ Merkle leaves, total encoded bytes equal $E = W / \rho$, forcing:
$$\text{LeafBytes} \;=\; \frac{W}{\rho \cdot n_0}.$$
Notice that the folding parameter $s$ cancels out of $\text{LeafBytes}$ for fixed $n_0$, while capacity gains require $s \ge 32\text{--}64$ (Milestone 1 Table 3). Thus for a **128 MiB** witness at rate $\sim 1/4$ ($E = 512$ MiB) to maintain sub-KiB leaves, we **must** have $n_0 \approx 5 \times 10^5 \text{--} 10^6$ and $N_{\mathrm{pts}} = s \cdot n_0 \approx 30\text{M}\text{--}60\text{M}$ dividing $2^m - 1$:

- **$\mathrm{GF}(2^{16})^\times$** ($2^{16} - 1 = 3 \cdot 5 \cdot 17 \cdot 257 = 65{,}535$): Max $n_0 = 4{,}369$ (at $s=15$) $\implies$ **122.9 KiB/leaf** on a 128 MiB witness $\implies$ **11.3 MiB proof (FAILS!)**. Usable only for small $\le 2$ MiB witnesses (239.8 KiB) or inner recursion levels.
- **$\mathrm{GF}(2^{32})^\times$** ($2^{32} - 1 = 3 \cdot 5 \cdot 17 \cdot 257 \cdot 65537$): At $N_{\mathrm{pts}} = 3 \cdot 5 \cdot 17 \cdot 65537 = 16{,}711{,}935$ with $s = 51$, $n_0 = 327{,}685$ leaves gives **1,632 B/leaf** ($3.2\times$ `leanVM`'s 512 B leaf!) and requires a length-65537 Rader cyclic convolution ($\sim 6\times$ additive-NTT arithmetic).
- **$\mathrm{GF}(2^{64})^\times$ Factor-641 Subgroup** ($2^{64} - 1 = 3 \cdot 5 \cdot 17 \cdot 257 \cdot 641 \cdot 65537 \cdot 6700417$):
  Pick the exact subgroup $H_{42\mathrm{M}} = \langle \gamma \rangle$ of order **$N_{\mathrm{pts}} = 3 \cdot 5 \cdot 17 \cdot 257 \cdot 641 = 42{,}007{,}935$** (explicit verified generator $\gamma = \texttt{0x08c8ee863f5bdf91}$ in `leanVM`'s $\mathrm{GF}(2^{64})$!):
  - **$s = 51 = 3 \cdot 17$**, **$n_0 = 5 \cdot 257 \cdot 641 = 823{,}685$ leaves**, message degree $K = 2^{23}$ ($\rho = 0.200 \approx 1/5$), $R_0 = 2$ rows $\implies$ **816 B/leaf**!
  - **Encoding via Good–Thomas PFA + `M4RI-8` (NO 65537 Rader FFT!):** Since $3, 5, 17, 257, 641$ are pairwise coprime and ALL $\le 641$, the 5-dimensional PFA decomposes into tiny $\mathbb{F}_2$-linear matrix transforms (max size $641 \times 641$ over $\mathrm{GF}(2^{64})$), each fitting inside CPU L2 cache / GPU LDS and executing directly on our **108.5 TOPS-bit `M4RI-8` GPU kernel** (projected **~8–12 ms** on RX 9060 XT for a 128 MiB witness, vs. ~3–4 ms for additive NTT; on CPU ~2.5–3.5× additive NTT, adding ~120 ms to a 920 ms Keccak GKR proof).

### 1.3 Exact Quantitative Comparison (Table 1 from `keccak_protocol_model.py`)

*(128 MiB witness unless noted; `MCA err` = conservative Goyal–Guruswami $N_{\mathrm{pts}} \cdot s / q$ bound; `OK` = clears RBR target with $\le 10$b grind, `!!` = exceeds budget without $>25$b grind.)*

| Configuration (128 MiB unless noted) | $n_0$ leaves | Leaf | Queries ($L_0 \dots L_r$) | Total (KiB) | Hash* | ROM / QROM | MCA err |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **Ref: `leanVM` Baseline (GF128, K256, r=1/4)** | 1,048,576 | 512 B | `[109, 44, 28, 21, 18]` | **169.3** | 2.00× | 125 / 62 | $2^{-125}$ OK |
| **Ref: `leanVM` QROM-100 (GF256, K384, r=1/4)** | 1,048,576 | 512 B | `[181, 73, 46, 34, 30]` | **383.8** | 2.40× | 200 / 100 | $2^{-250}$ OK |
| **Ref: `leanVM` QROM-128 (GF256, K384, r=1/4)** | 1,048,576 | 512 B | `[238, 95, 60, 45, 39]` | **493.1** | 2.40× | 256 / 128 | $2^{-256}$ OK |
| $\mathrm{GF}(2^{16})$ FRS $s=15$, r=1/4 (128 MiB — **FAILS**) | 4,369 | 122.9 KB | `[94, 41, 28, 21]` | **11,280.7** | 1.51× | 125 / 62 | $2^{-108}$ !! |
| $\mathrm{GF}(2^{16})$ FRS $s=15$, r=1/4 (2 MiB small witness) | 4,369 | 1,920 B | `[94, 41, 28, 21]` | 239.8 | 0.03× | 125 / 62 | $2^{-108}$ !! |
| $\mathrm{GF}(2^{32})$ FRS $s=51$, r=1/4 (GF256, CZ, 100bQ) | 327,685 | 1,632 B | `[125, 53, 39, 34, 29, 25]` | 488.6 | 2.13× | 200 / 100 | $2^{-226}$ OK |
| $\mathrm{GF}(2^{32})$ FRS $s=51$, r=1/4 (GF256, Cap, 100bQ) | 327,685 | 1,632 B | `[104, 39, 24, 17, 14, 11]` | 358.6 | 2.13× | 200 / 100 | $2^{-226}$ OK |
| **$\mathrm{GF}(2^{64})$ FRS $s=51$, r=1/5 (GF256, CZ, 100bQ)** | 823,685 | 816 B | `[107, 53, 37, 32, 27, 25]` | **396.8** | 2.83× | 200 / 100 | **$2^{-225}$ OK** |
| **$\mathrm{GF}(2^{64})$ FRS $s=51$, r=1/5 (GF256, Cap, 100bQ)** | 823,685 | 816 B | `[90, 39, 21, 16, 13, 11]` | **278.7** | 2.83× | 200 / 100 | **$2^{-225}$ OK** |
| $\mathrm{GF}(2^{64})$ FRS $s=51$, r=1/5 (GF256, CZ, 128bQ*) | 823,685 | 816 B | `[141, 70, 48, 42, 36, 32]` | 513.2 | 2.83× | 256 / 128 | $2^{-225}$ **!!** |
| **$\mathrm{GF}(2^{64})$ FRS $s=51$, r=1/5 (GF384, CZ, 128bQ)** | 823,685 | 816 B | `[141, 70, 48, 42, 36, 32]` | 589.7 | 2.83× | 256 / 128 | **$2^{-353}$ OK** |
| **$\mathrm{GF}(2^{64})$ FRS $s=51$, r=1/5 (GF384, Cap, 128bQ)** | 823,685 | 816 B | `[118, 51, 28, 21, 17, 14]` | **406.7** | 2.83× | 256 / 128 | **$2^{-353}$ OK** |

**Honest Conclusions from Table 1:**
1. At **100-bit QROM**, $\mathrm{GF}(2^{256})$ automatically absorbs Goyal–Guruswami's $N_{\mathrm{pts}} s / q \approx 2^{-225} \ll 2^{-200}$ MCA error with **zero fold grinding**. Factor-641 $\mathrm{GF}(2^{64})$ FRS cuts proof size by **27.4%** (**383.8 $\to$ 278.7 KiB**) under asymptotic capacity, but slightly *trails* Affine-WHIR under finite-$s$ Chen–Zhang (**396.8 vs. 383.8 KiB**).
2. At **128-bit QROM (256-bit RBR)**, $\mathrm{GF}(2^{256})$ does **not** clear Goyal–Guruswami's scalar MCA error ($2^{-225} > 2^{-256}$); one needs either $\mathrm{GF}(2^{384})$ (**406.7 KiB** asymptotic capacity, **-17.5%** vs. Affine-WHIR's 493.1 KiB) or the open $O(1/q)$ affine-combiner-at-capacity theorem (Section 3).

---

## 2. WARP Linear-Time Hash Accumulation (`ePrint 2025/753`) for Keccak-Heavy Aggregation

### 2.1 Requirements & Binary-Field / QROM Compatibility

**WARP** (Bünz, Chiesa, Fenzi, Wang, `ePrint 2025/753`) is an Interactive Oracle Reduction of Proximity (IORP) that accumulates $M$ constrained evaluation instances $(C_1, \dots, C_M)$ into a single accumulated instance $C_{\mathrm{acc}}$ in **strictly linear prover time** and **logarithmic verifier time**, supporting unbounded accumulation depth:

- **Code Requirement:** Works with **any linear code** $\mathcal{C} \subseteq \mathbb{F}^n$ with good distance (including `leanVM`'s binary additive RS code, Factor-641 Binary FRS, or linear-time Brakedown codes). Its straightline extractor relies on **erasure correction** (via mutual correlated agreement) rather than expensive error-tolerant algebraic decoding.
- **Binary-Field Compatibility:** **100% native.** Because WARP only performs linear combinations of committed codewords ($w_{\mathrm{acc}} = \sum_{j=1}^M \alpha_j w_j$), multilinear sumcheck, and Merkle openings, it operates cleanly over $K = \mathrm{GF}(2^{64})$ with challenge field $E = \mathrm{GF}(2^{256})$.
- **QROM Compatibility (`ePrint 2025/2166`):** WARP satisfies **straightline round-by-round (RBR) knowledge soundness**. Compiled via BCS with **Keccak-384** (48 B digest, 128-bit BHT collision security), it falls directly under **Chiesa–Di–Hu–Zheng (`ePrint 2025/2166`, EUROCRYPT 2026)** (*"How to Prove Post-Quantum Security for Succinct Non-Interactive Reductions"*), achieving provable **100-bit QROM** at 200-bit RBR and **128-bit QROM** at 256-bit RBR.

### 2.2 Quantitative Comparison: Binary Keccak GKR + WARP vs. `leanVM` 2-to-1 Recursive STARK Tree

In `leanVM`'s current 2-to-1 recursive STARK tree ([10-ethereum.tex](file:///home/unbalancedparen/projects/zk-research/repos/leanVM/doc/leanvm/body/10-ethereum.tex)), each leaf proves 1,400 `leanXMSS` signatures (`702 ms` CPU) **including a full 5-level WHIR opening**, and every 2-to-1 internal node (`134 ms` CPU) verifies **2 full child WHIR proofs inside the VM guest** (`3,351` Keccaks/child at 62b QROM). At 100b/128b QROM, those in-circuit Merkle verifications blow up to **`6,009` / `7,687` Keccaks/child**.

With **Binary Keccak GKR + WARP-$M$ Accumulation**:
1. Each of the $M = 8$ leaves executes **Witness + L0 Commit + Keccak GKR ONLY** (**zero per-leaf WHIR opening** — saving ~120–240 ms/leaf on CPU and ~19–25 ms/leaf on GPU).
2. A single **WARP 8-to-1 accumulator** linearly folds the 8 committed codewords ($w_{\mathrm{acc}} = \sum_{j=0}^{7} \alpha_j w_j$ — **zero new NTTs!**), commits to $w_{\mathrm{acc}}$ at L0, and verifies consistency at **L0 queries only** (no L1..L4 WHIR trees!), halving recursive Keccak hashing (`6,009 -> 3,007` at 100b QROM; `7,687 -> 3,860` at 128b QROM).
3. Only the **final root** produces **1 terminal WHIR (or Binary FRS) decider proof**.

#### Table 2: End-to-End 8-Leaf Aggregation (11,200 `leanXMSS` Signatures $\approx 8 \times 2^{20}$ Keccak Perms)

*(Calibrated to measured Ryzen 9 9950X / M4 CPU and RX 9060 XT `M4RI-8` + unrolled Keccak GPU primitives from [rx9060xt-vs-9950x-baseline.md](file:///home/unbalancedparen/projects/zk-research/notes/rx9060xt-vs-9950x-baseline.md).)*

| Architecture (11,200 `leanXMSS` = 8 leaves) | QROM | Keccaks / Child | CPU Total | CPU Latency | RX 9060 XT GPU | Final Proof (KiB) | Deployment Fit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `leanVM` Baseline 2-to-1 (GF128, K256, r=1/4) | 62b | 3,351 | 6.55 s | 1.10 s | 446 ms | **169.3** | Stateless P2P OK |
| `leanVM` QROM-100 2-to-1 (GF256, K384, r=1/4) | 100b | 6,009 | 9.23 s | 1.68 s | 664 ms | 383.8 | 1.8× rec. Keccaks |
| `leanVM` QROM-128 2-to-1 (GF256, K384, r=1/4) | 128b | 7,687 | 10.29 s | 1.96 s | 768 ms | 493.1 | 2.3× rec. Keccaks |
| **Keccak-GKR + WARP-8 + Affine-WHIR (100bQ)** | **100b** | **3,007** | **6.45 s** | **1.12 s** | **321 ms** | **383.8** | **0 leaf WHIR / 0 acc NTT** |
| **Keccak-GKR + WARP-8 + Affine-WHIR (128bQ)** | **128b** | **3,860** | **6.69 s** | **1.23 s** | **345 ms** | **493.1** | **-35% CPU / -55% GPU vs 2-to-1** |
| Keccak-GKR + WARP-8 + GF64-FRS CZ (100bQ) | 100b | 2,180 | 7.49 s | 1.26 s | 385 ms | 396.8 | Proven finite-$s$ CZ |
| **Keccak-GKR + WARP-8 + GF64-FRS Cap (100bQ)** | **100b** | **1,856** | **7.46 s** | **1.23 s** | **382 ms** | **278.7** | **GG25 capacity (-27% size)** |
| Keccak-GKR + WARP-8 + GF64-FRS CZ (128bQ) | 128b | 2,817 | 8.16 s | 1.44 s | 424 ms | 589.7 | GF384, 0 fold grind |
| Keccak-GKR + WARP-8 + GF64-FRS Cap (128bQ) | 128b | 2,388 | 8.12 s | 1.40 s | 420 ms | **406.7** | GF384 capacity (-18% size) |

> **Honest Trade-Off (Witness Locality vs. P2P Gossip):**
> Forming $w_{\mathrm{acc}} = \sum_{j=1}^M \alpha_j w_j$ requires the accumulator prover to stream the child codewords $w_j$. Thus WARP is ideal for **single-node / GPU-rig / builder-cluster aggregation** (e.g., 1 prover aggregating 11,200 `leanXMSS` or 4,000 `leanSPHINCS` signatures in **~321–345 ms on an RX 9060 XT**!). For **distributed P2P gossip** across independent nodes that only exchange compact proofs, use a **Hybrid Topology**: WARP-$M$ locally inside each aggregator node, and 2-to-1 WHIR recursion only across P2P network hops.

---

## 3. Exact Mathematical Obstruction: Why `CWYZ26` ($O(1/q)$) Does Not Directly Apply to Capacity MCA (`2025/2054` / `2026/2133`)

Can we combine `CWYZ26`'s affine combiner $G(X) + (\alpha + \beta X) F(X)$ ($O(1/q)$ error) with Goyal–Guruswami (`2025/2054`) / Li–Xing–Yao–Yuan–Zhu (`2026/2133`) capacity MCA ($1 - \rho - \varepsilon$)? Isolating the exact proof mechanics shows **what still works** and **where the true obstruction sits**:

### 3.1 What Does *Not* Break
1. **Symbol Repair Geometry Survives (and Gets Stronger!) on FRS:**
   Applying $(\alpha + \beta X)$ to an order-$s$ FRS codeword $G(X) + (\alpha + \beta X)F(X)$ increases polynomial degree by only $1$ (preserving FRS structure) and multiplies entry $j \in \{0, \dots, s-1\}$ of symbol $x$ by $\alpha + \beta \gamma^j x$. Because all points $\gamma^j x$ across distinct cosets are distinct, repairing a bad symbol with $\ge 2$ corrupted entries fixes a **unique** $(\alpha, \beta)$ ($O(n/q^2)$ even at agreement loss $0$), and repairing two symbols with $1$ corrupted entry each still crosses in $\le 1$ point ($\binom{n}{2}/q^2$ at agreement loss $1$).
2. **Persistent List Bound Gets *Smaller*:**
   In `CWYZ26` Theorem 4.10, the leading $O(1/q)$ term is $\ell_B / q$, where $\ell_B$ is the list size at intermediate threshold $B$. For FRS at capacity, Chen–Zhang gives $\ell_B \le O(1/\varepsilon)$ — strictly tighter than Johnson!

### 3.2 The True Mathematical Obstruction (Codimension-1 vs. Codimension-2 Non-Persistent Sets)

`CWYZ26`'s error $\frac{\ell_B}{q} + \frac{D^2 + 4 d^2 M^2 D^3 (n/(A-B))^2}{q^2}$ achieves **$1/q^2$** on the non-persistent ("spurious codeword") term specifically because:
1. It interpolates a **single trivariate polynomial $Q(X, Y, Z)$** with multiplicity $m$ at every $(x, f(x), g(x))$ — whose existence counting inequality (Eq. 4.5 of `CWYZ26`, [affine_mca.rs](file:///home/unbalancedparen/projects/zk-research/repos/leanVM/crates/experimental_prover/pcs/src/whir_config/affine_mca.rs#L47-L67)) has a solution **if and only if $A^2 > n d$ (strictly above the Johnson radius $\sqrt{\rho}$)**.
2. Using $Q(X, Y, Z)$, `CWYZ26` proves that non-persistent bad pairs $(\alpha, \beta) \in \mathbb{F}^2$ lie in a **codimension-2 (0-dimensional) set** of size $\mathrm{poly}(n, D)$ inside $\mathbb{F}^2$ (yielding $\mathrm{poly}(n, D)/q^2$).

To pass below $A = \sqrt{nd}$ toward capacity $A = (\rho + \varepsilon)n$, **Goyal–Guruswami (`2025/2054`)** replaces $Q(X, Y, Z)$ with **linear-algebraic subspace-design / curve-decodability**: solving a linear functional $A_0(X) + \sum_{i=1}^r A_i(X) Y_{i-1} = 0$ over the univariate rational function field $\mathbb{F}(Z)$ (a PID!) and pruning the resulting $(r-1)$-dimensional solution subspace via subspace-design / folded-Wronskian matrices. Lifting this to 2D $(\alpha, \beta) \in \mathbb{F}^2$ hits two coupled walls:
1. **Non-PID Bivariate Linear Algebra:** Over $\mathbb{F}(\alpha, \beta)$, polynomial matrix / syzygy degree bounds lose the clean PID structure of $\mathbb{F}(Z)$, and vanishing of a folded-Wronskian determinant cuts out a **codimension-1 curve** $R(\alpha, \beta) = 0$ of size $\deg(R) \cdot q$ in $\mathbb{F}^2$, giving $\deg(R)/q = \mathrm{poly}(n, s, 1/\varepsilon)/q$ — *no improvement over scalar combiners!*
2. **Naive 1D Fubini Slicing Fails at $E_1 / q$:** Even if one fixes $\beta$ and applies `2025/2054`'s 1D MCA along the affine line $\alpha \mapsto (f + \beta X g) + \alpha g$ (which yields at most $E_1 = \mathrm{poly}(n, s, 1/\varepsilon)$ bad $\alpha$'s per good $\beta$), summing $E_1$ bad $\alpha$'s across all $q$ good values of $\beta$ still totals $q \cdot E_1 / q^2 = E_1 / q = \mathrm{poly}(n, s, 1/\varepsilon)/q$!

### 3.3 Realistic Assessment: Clean Theoretical Angle vs. Engineering Reality

- **Clean Theoretical Angle:** To push `2025/2054` to $\ell_B / q + \mathrm{poly}(n, s, 1/\varepsilon)/q^2$, one does **not** need full 2D bivariate Gröbner theory — one needs a **slice-refinement lemma** showing that for all but $\mathrm{poly}(n, s, 1/\varepsilon)$ bad values of $\beta$, the 1D line $\alpha \mapsto (f + \beta X g) + \alpha g$ has **at most $\ell_B$** persistent bad $\alpha$'s plus **$O(1)$** (not $\mathrm{poly}(n)$!) non-persistent bad $\alpha$'s (by combining the folded-Wronskian rank drop in $\alpha$ with transversality in $\beta$, i.e. showing the non-persistent variety has no $\beta$-independent vertical components). This is a legitimate, publishable coding-theory problem, but non-trivial (~6–12 months of proof effort).
- **Engineering Reality (Why v1 Does NOT Wait for It):** For **100-bit QROM**, we **already** need $E = \mathrm{GF}(2^{256})$ (because $\mathrm{GF}(2^{128})$ is infeasible at 200-bit RBR!). Over $\mathrm{GF}(2^{256})$, Goyal–Guruswami's existing $\mathrm{poly}(n, s)/2^{256} \approx 2^{-225}$ bound **already clears 200-bit RBR with zero grinding**! Thus the open $O(1/q)$ capacity theorem only matters if one wants *either* 125-bit ROM over $\mathrm{GF}(2^{128})$ *or* 128-bit QROM over $\mathrm{GF}(2^{256})$ without stepping up to $\mathrm{GF}(2^{384})$.

---

## 4. Concrete v1 Protocol Specification: `Keccak-WARP-v1`

We recommend committing to **`Keccak-WARP-v1`** as our primary Track 2 protocol spec — 100% conjecture-free, natively binary, GPU-optimal on `M4RI-8`, and provably **100–128-bit QROM**:

| Layer | `Keccak-WARP-v1.0` (Ship Now — 100% Conjecture-Free) | `Keccak-WARP-v1.5` (Capacity Upgrade) |
| :--- | :--- | :--- |
| **Base / Challenge Field** | $K = \mathrm{GF}(2^{64})$ (`leanVM` poly) / **$E = \mathrm{GF}(2^{256})$** (binary tower) | Same ($E = \mathrm{GF}(2^{256})$ for 100bQ; $\mathrm{GF}(2^{384})$ for 128bQ) |
| **Hash / Sponge** | **Keccak-384** (48 B digest, 104 B rate $\implies$ 128b BHT QROM collision, same Keccak-$f[1600]$ GKR!) | Same (**Keccak-384**) |
| **Leaf PIOP** | `Hashcaster 2` + **`M4RI-8` GPU Keccak GKR** (zero leaf WHIR opening!) | Same |
| **Local Aggregation** | **WARP $M$-to-1** ($M = 8\text{--}16$, `2025/753`), straightline erasure extraction, **0 accumulation NTTs** | Same (**WARP $M$-to-1**) |
| **Terminal Decider PCS** | **Affine-Combiner WHIR** (`CWYZ26` `2026/2863`, rate 1/4, $k_0=6$, 512 B leaf, 2 OOD samples) | **Factor-641 $\mathrm{GF}(2^{64})$ Binary FRS WHIR** ($N = 42{,}007{,}935$, $s=51$, $n_0=823{,}685$, `M4RI-8` PFA) |
| **Grinding (`fold/batch/ood/query`)** | **100b QROM:** `0 / 0 / 0 / 20` &nbsp;\|&nbsp; **128b QROM:** `10 / 17 / 0 / 20` | **100b QROM:** `0 / 0 / 0 / 20` (zero fold grind!) |
| **Soundness Basis** | `CWYZ26` (`2026/2863`) + `WARP` (`2025/753`) + `CDHZ25` QROM BCS (`2025/2166`) | + `Chen–Zhang` (`2408.15925`) + `Goyal–Guruswami` (`2025/2054`) |
| **11,200 `leanXMSS` Proof Size** | **383.8 KiB** (100b QROM) / **493.1 KiB** (128b QROM) | **278.7 KiB** (100b QROM) / **406.7 KiB** (128b QROM) |
| **11,200 `leanXMSS` Prover Time** | **6.45 s CPU / 321 ms RX 9060 XT** (100bQ) &nbsp;\|&nbsp; **6.69 s / 345 ms** (128bQ) | **7.46 s CPU / 382 ms RX 9060 XT** (100bQ) |

### Recommended Immediate Next Engineering & Theory Steps
1. **Prototype `Keccak-WARP-v1.0` Accumulator & QROM Parameter Verifier:** Implement the WARP $M$-to-1 binary codeword linear-folder + Keccak-384 Merkle commitment + $\mathrm{GF}(2^{256})$ Affine-WHIR decider benchmark on top of our `M4RI-8` GPU / Zen 5 AVX-512 kernels to validate the **~321 ms for 11,200 `leanXMSS` signatures at 100-bit QROM** projection.
2. **Prototype Factor-641 $\mathrm{GF}(2^{64})$ Binary FRS Encoder (`3 × 5 × 17 × 257 × 641` Good–Thomas PFA on `M4RI-8`):** Measure real encoding throughput vs. `leanVM`'s additive NTT on both 9950X and RX 9060 XT, and derive non-asymptotic `2025/2054` MCA witness constants at $s = 51$ to unlock `v1.5`'s **278.7 KiB** 100-bit QROM proof size.
