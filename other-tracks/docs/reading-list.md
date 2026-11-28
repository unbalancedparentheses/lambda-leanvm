# Prioritized Reading List & Reference Repos

## Tier 1 — Foundational & Current Frontier (Start Here)

### Surveys & Systematizations
1. **Skatharoudis (ePrint 2026/1367)** — *SoK: Hash-Based Polynomial Commitments and Low-Degree Tests: From FRI to Basefold, STIR, and WHIR*
2. **Arnon, Boneh, & Fenzi (ePrint 2026/680)** — *Open Problems in List Decoding and Correlated Agreement*
3. **ePrint 2026/1133** — *SoK: PIOP-based SNARKs for General Computation*

### Core Hash-Based PCS / IOPPs
4. **Arnon, Chiesa, Fenzi, & Yogev (ePrint 2024/1586)** — *WHIR: Reed–Solomon Proximity Testing with Super-Fast Verification*
5. **Arnon, Chiesa, Fenzi, & Yogev (ePrint 2024/390, CRYPTO 2024)** — *STIR: Reed–Solomon Proximity Testing with Smaller Prover Bandwidth*
6. **Haböck, Levit, & Papini (ePrint 2024/278)** — *Circle STARKs*
7. **Zeilberger, Chen, & Fisch (ePrint 2023/1705)** — *BaseFold: Efficient Field-Agnostic Polynomial Commitment Schemes from Foldable Codes*
8. **Diamond & Posen (ePrint 2024/504)** — *Polylogarithmic Proofs for Multilinears over Binary Towers (FRI-Binius)*
9. **Novakovic & Angeris (ePrint 2025/1187)** — *Ligerito: A Small and Concretely Fast Polynomial Commitment Scheme*
10. **Guo et al. (ePrint 2024/1595, USENIX Security)** — *DeepFold: Efficient Multilinear Polynomial Commitment from Reed-Solomon Code*

### Proximity Gaps, MCA & Soundness (Critical for "Theoretically Better")
11. **Crites & Stewart (ePrint 2025/2046)** — *On Reed–Solomon Proximity Gaps Conjectures*
12. **Bordage, Chiesa, Guan, & Manzur (ePrint 2025/2051)** — *All Polynomial Generators Preserve Distance with Mutual Correlated Agreement*
13. **Ben-Sasson, Carmon, Haböck, Kopparty, & Saraf (ePrint 2025/2055)** — *On Proximity Gaps for Reed–Solomon Codes*
14. **Haböck (ePrint 2025/2110)** — *A note on mutual correlated agreement for Reed–Solomon codes*
15. **Jo (ePrint 2026/1432)** — *Reed–Solomon Mutual Correlated Agreement Beyond the Johnson Radius*
16. **Chiesa, Weissenberg, Yogev, & Zheng (ePrint 2026/2863)** — *Affine Combiners for Reed-Solomon Proximity Gaps* (used directly in `leanVM` / `leanPCS`!)
17. **Chiesa, Di, Hu, & Zheng (ePrint 2025/2166)** — *How to Prove Post-Quantum Security for Succinct Non-Interactive Reductions*
18. **Chiesa, Guan, Paneth, & Spooner (ePrint 2026/2406)** — *Time-Space Tradeoffs For Probabilistic Proofs*

### Frontend / Arithmetization, Accumulation & Hardware Co-Design
18. **Setty, Thaler, & Zhu (ePrint 2025/105, CRYPTO)** — *Twist and Shout: Faster memory checking arguments via one-hot addressing and increments*
19. **SmallWood (ePrint 2025/061, updated 2026)** — *Hash-Based Polynomial Commitments and Zero-Knowledge Arguments for Relatively Small Instances*
20. **Bünz, Chiesa, Fenzi, & Wang (ePrint 2025/753)** — *WARP: Linear-Time Accumulation Schemes* (hash-based folding/accumulation with straightline erasure extraction)
21. **Chen & Zhang (arXiv:2408.15925, STOC 2025)** — *Explicit Folded Reed-Solomon and Multiplicity Codes Achieve Relaxed Generalized Singleton Bounds*
22. **Lu, Zhang, Guo, Liu, Qu, Wang, Chen, & Zhang (ePrint 2026/1250, USENIX Security '26)** — *TensorZKP: Repurposing GPU Tensor Cores for High-Performance Zero-Knowledge Proofs*

---

## Tier 2 — Reference Codebases to Study & Benchmark

Clone selected repos into `../repos/`:

- **EF Lean Ethereum:**
  - `https://github.com/leanEthereum` (`leanVM`, `leanPCS`, `leanSpec`, `leanMultisig`)
  - `https://github.com/ethereum/spartan-whir`
  - `https://github.com/ethereum/sol-whir-p3`
  - `whir-p3` (Plonky3-based WHIR implementation)
- **STARK / Circle STARK Engines:**
  - `https://github.com/starkware-libs/stwo` (Circle STARKs over M31)
  - `https://github.com/Plonky3/Plonky3` (Modular STARKs: BabyBear, KoalaBear, M31, Poseidon2, Circle FRI, etc.)
- **Binary Tower & Code-Based PCS:**
  - `https://github.com/IrreducibleOSS/binius` / Binius64
  - Ligerito reference implementation
- **Sumcheck / Lookup zkVMs:**
  - `https://github.com/a16z/jolt` (Sumcheck + Twist & Shout)
- **Lean 4 Hardware Verification & `leanVM` Silicon:**
  - `https://github.com/lfglabs-dev/lean-silicon` (SystemVerilog + Lean 4 scalar coprocessor for `leanVM-b`)
  - `https://github.com/Verilean/sparkle` (Lean 4 embedded HDL compiler to Verilog / FPGA / ASIC / C++ JIT)
