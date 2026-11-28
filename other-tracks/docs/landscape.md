# Hash-Based Proving Systems Landscape (2024–2026)

A structured map of the current frontier across **EF Lean Cryptography**, **STARKs & Circle STARKs**, **Chiesa et al. IOPPs & Soundness**, **Field-Agnostic / Binary / Tensor PCS**, and **Modern Frontends**.

---

## 1. Ethereum Foundation: Lean Ethereum & Lean Cryptography

Ethereum's long-term "Lean" roadmap aims to replace heterogeneous, quantum-vulnerable primitives (BLS, KZG, ECDSA) with a minimalist **hash-based, post-quantum stack** centered on recursive STARK/SNARG verification.

- **Key components (`github.com/leanEthereum` & Ethereum repos):**
  - `leanPCS` — Hash-based polynomial commitment schemes targeting fast verification and recursion (heavily influenced by WHIR and binary/small-field optimizations).
  - `leanVM` — Minimalist zkVM architecture designed for fast proving, recursion, and clean arithmetization.
  - `leanMultisig` / `leanXMSS` / `leanSPHINCS` — Post-quantum hash-based signature aggregation inside zkVMs.
  - `whir-p3`, `spartan-whir`, `sol-whir-p3` — Practical Plonky3 / Spartan + WHIR integrations and EVM verifiers.
- **Why study this first:** It provides concrete engineering targets (recursion speed, verifier circuit size, proof size, PQ security, hash-only assumptions) rather than abstract asymptotics.

---

## 2. STARKs & Circle STARKs

- **Classical STARKs (FRI / DEEP-FRI):**
  - Rely on Reed–Solomon (RS) codes over smooth multiplicative subgroups (e.g., Goldilocks, BabyBear, KoalaBear).
  - Bottlenecks: FRI query complexity $O(\lambda \log d)$ for $\lambda$-bit security, NTT memory bandwidth, and Merkle commitment hashing.
- **Circle STARKs (Haböck, Levit, Papini — ePrint 2024/278; implemented in StarkWare's *Stwo* & Plonky3):**
  - Replaces smooth multiplicative subgroups with the **circle group** $x^2 + y^2 = 1$ over primes like Mersenne-31 ($p = 2^{31} - 1$), where $p + 1 = 2^{31}$ is 2-adic smooth even though $p - 1$ is not.
  - Unlocks extremely fast modular arithmetic on CPUs/SIMD/GPUs via Mersenne primes while keeping FFT-like Circle FFTs and Circle FRI.
  - **Open research thread:** Combining Circle domains (or other algebraic-geometry / small-prime domains) with next-gen IOPPs like STIR/WHIR and tighter multilinear sumcheck frontends.

---

## 3. Chiesa & Collaborators: IOPPs, Proximity Gaps & Post-Quantum Foundations

Alessandro Chiesa and collaborators (Gal Arnon, Giacomo Fenzi, Eylon Yogev, Sarah Bordage, Ziyi Guan, Nicholas Spooner, etc.) have driven both the **protocol frontier** and the **theoretical soundness foundations** of hash-based SNARGs:

- **STIR (CRYPTO 2024, ePrint 2024/390):** *Shift To Improve Rate.* Improves the rate of the RS code across folding rounds, cutting query complexity from $O(\lambda \log d)$ to $O(\log d + \lambda \log \log d)$ and shrinking proof sizes ~1.25×–2.5× over FRI.
- **WHIR (ePrint 2024/1586):** *Reed–Solomon Proximity Testing with Super-Fast Verification.* Unifies ideas from BaseFold (multilinear sumcheck + folding) and STIR (rate improvement + out-of-domain sampling) for constrained RS codes, achieving sub-millisecond verification and compact proofs.
- **Mutual Correlated Agreement (MCA) & Proximity Gaps (2025–2026 shakeup):**
  - **Crites & Stewart (ePrint 2025/2046):** Disproved several "up-to-capacity" RS proximity gap / correlated agreement conjectures previously used to justify aggressive FRI/STIR/WHIR parameters, and connected small-error CA to classical list decoding.
  - **Bordage, Chiesa, Guan, & Manzur (ePrint 2025/2051):** *All Polynomial Generators Preserve Distance with Mutual Correlated Agreement.*
  - **Ben-Sasson, Carmon, Haböck, Kopparty, & Saraf (ePrint 2025/2055):** *On Proximity Gaps for Reed–Solomon Codes.*
  - **Haböck (ePrint 2025/2110):** *A note on mutual correlated agreement for Reed–Solomon codes* (generalizing Guruswami–Sudan analyses).
  - **Arnon, Boneh, & Fenzi (ePrint 2026/680):** *Open Problems in List Decoding and Correlated Agreement* (mapping the EF Proximity Prize challenges).
  - **Jo (ePrint 2026/1432):** *Reed–Solomon Mutual Correlated Agreement Beyond the Johnson Radius.*
- **Post-Quantum & Complexity Foundations:**
  - **Chiesa, Di, Hu, & Zheng (ePrint 2025/2166):** *How to Prove Post-Quantum Security for Succinct Non-Interactive Reductions* (QROM security for BCS/Merkle-compiled IORs).
  - **Chiesa, Guan, Paneth, & Spooner (ePrint 2026/2406):** *Time-Space Tradeoffs For Probabilistic Proofs.*

---

## 4. Field-Agnostic, Binary-Tower & Tensor/Linear-Code PCS

The two historical lineages of hash-based PCS — **RS proximity tests** (FRI → STIR → WHIR) and **linear-code tensor commitments** (Ligero → Brakedown) — have largely converged:

| Protocol | Code / Structure | Field Regime | Strengths | Watch-outs / Limits |
| :--- | :--- | :--- | :--- | :--- |
| **FRI / Circle FRI** | Reed–Solomon / Circle RS | Smooth 31/64-bit primes, M31 | Simple, battle-tested, fast prover | Higher query count / larger proofs |
| **STIR** | Rate-improving RS | Smooth prime / ext. fields | Much fewer queries than FRI | Univariate; slightly more complex |
| **WHIR** | Constrained RS + Sumcheck | Smooth prime / ext. / binary | Native multilinear, tiny verifier & proof | Soundness tightly coupled to MCA bounds |
| **BaseFold** | Foldable linear codes | Field-agnostic | No FFT-friendly field required | Proof size / soundness vs. RS list decoding |
| **DeepFold** | RS multilinear (list-decoding) | Smooth fields | Fewer queries than BaseFold | Soundness relies on list-decoding bounds |
| **FRI-Binius / Binius64** | Block-level RS over binary towers | $\mathbb{F}_2$ towers | Zero embedding overhead for bitwise ops/hashes | Extension-field sumcheck & tower SIMD complexity |
| **Ligerito** (2025/1187) | Recursive Ligero-style linear codes | Flexible (incl. 32-bit binary) | Very simple, fast on consumer CPUs | Proof size vs. WHIR at huge instances |
| **SmallWood** (2025/061) | DECS / Brakedown-style | Small instances ($\le 2^{16}$) | Great for small-degree / PQ sigs | Not aimed at giant zkVM traces |

---

## 5. Frontend Co-Design: Multilinear Sumcheck, Lookups & Memory

A hash-based PCS is only half the proving system. Modern prover speedups increasingly come from pairing **multilinear PCS** (WHIR, BaseFold, FRI-Binius, Ligerito) with **sumcheck-native frontends**:
- **Multilinear PIOPs + Sumcheck** eliminate large quotient-polynomial FFTs (major prover bottleneck in classical univariate STARKs/PLONK).
- **Twist & Shout (Setty, Thaler, Zhu — ePrint 2025/105):** Memory-checking and lookup arguments via one-hot addressing and increments, enabling ultra-fast zkVMs (Jolt) where the PCS primarily commits to tiny/sparse values.
- **Small-value / sparse commitments:** When 90%+ of a zkVM witness consists of bits, bytes, or zeros, committing over large extension fields wastes massive encoding & hashing work.
