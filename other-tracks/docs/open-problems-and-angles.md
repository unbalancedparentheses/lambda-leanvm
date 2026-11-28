# Candidate Research Angles: Faster & Theoretically Better Hash-Based Proving

To make a **genuinely faster AND theoretically better** hash-based proving system in 2026, we need to identify where existing systems still leave large constant factors or theoretical gaps on the table.

---

## 1. The Theoretical Frontier ("Theoretically Better")

### A. Provable Soundness Beyond Johnson vs. Honest Capacity Bounds
- Following **Crites & Stewart (2025/2046)**, several optimistic "up-to-capacity" RS proximity gap conjectures are dead.
- **Opportunity:** Either:
  1. Design IOPPs/PCS whose **provable** soundness (under Johnson bound or new beyond-Johnson MCA results like Jo 2026/1432) achieves near-conjectured query counts via better rate scheduling, batching, or folding degrees; **or**
  2. Explore **non-RS codes** (algebraic geometry codes, folded RS codes, multiplicity codes, or structured tensor/Reed–Muller codes) that have *provable* list-decoding capacity or superior correlated agreement over smaller fields.

### B. Native Post-Quantum (QROM) Tightness
- Most production STARKs tune Fiat–Shamir / BCS soundness classically (ignoring rewinding/QROM losses or round-by-round soundness degradation).
- **Opportunity:** Co-design the PIOP + IOPP with **round-by-round soundness** and minimal interactive rounds so the QROM reduction (e.g., Chiesa–Di–Hu–Zheng 2025/2166) has minimal security-bit overhead.

### C. Time-Space Optimal Proving (Streaming / Low-RAM)
- Large zkVM proofs hit RAM walls long before CPU walls.
- **Opportunity:** Apply ideas from **Time-Space Tradeoffs for Probabilistic Proofs (2026/2406)** and streaming sumcheck/WHIR to design a hash-based prover with sublinear space overhead without blowing up prover time.

---

## 2. The Systems & Algebraic Frontier ("Way Faster")

### A. Where Does Prover Time Actually Go?
In a modern multilinear hash-based SNARK (Sumcheck + PCS), prover cost decomposes roughly into:
1. **Encoding (NTT / Circle FFT / Additive NTT / Linear code encoding)**
2. **Commitment Hashing (Merkle trees over encoded columns — Poseidon2 vs. Blake3 vs. SHA/Keccak)**
3. **Sumcheck / PIOP rounds** (field multiplications + small-field-to-extension-field transitions)
4. **Memory bandwidth** (often the true bottleneck on modern CPUs/GPUs!)

### B. High-Leverage Synthesis Ideas to Explore
1. **Circle-WHIR / Mersenne-31 WHIR:**
   - WHIR gives sub-ms verification and tiny proofs; Circle STARKs give ultra-fast M31 arithmetic.
   - How cleanly can WHIR's out-of-domain sampling + rate-shifting work over Circle RS spaces (or twin-coset circle domains) while preserving clean MCA soundness?
2. **Small-Value / Mixed-Width Commitments (Binius + WHIR + Twist/Shout):**
   - Most zkVM witness polynomials are tiny (1-bit, 8-bit, 16-bit, or sparse one-hot vectors).
   - Combining **block-level packing / small-field embedding** (FRI-Binius / Ligerito style) with **WHIR-style verification** and **small-value sumcheck optimizations** (e.g., Gruen/Dao-Thaler tricks) can slash both encoding and hashing cost by 4×–10×.
3. **Encoding-Light / Linear-Time-Encodable PCS with Polylog Proofs:**
   - Reed–Solomon encoding costs $O(N \log N)$ and has poor cache locality at large $N$.
   - Can hybrid **tensor/expander + WHIR/Ligerito** layers achieve near-linear-time proving with cache-friendly local encoding while keeping WHIR-like verifier speed and proof size?
4. **Hash-Function & Merkle-Layout Co-Design:**
   - For recursion (SNARK-in-SNARK): algebraic hashes (Poseidon2, Rescue-Prime, Tip5, Monolith) minimize verifier constraints, whereas for native proving speed (non-recursive or outer layer): Blake3 / SIMD-friendly hashes dominate.
   - What is the optimal split between **wide-arity Merkle trees**, **truncated/packed leaves**, and **hybrid hash layers** (fast hash at leaves, algebraic hash at upper levels or recursion boundary)?

---

## 3. Concrete First Experiments

1. **Soundness & Proof-Size Modeler (`prototypes/soundness-calc/`):**
   - Encode exact formulas for FRI, Circle FRI, STIR, WHIR, FRI-Binius, and Ligerito under:
     - Proven Unique Decoding
     - Proven Johnson Bound / MCA
     - Beyond-Johnson / Conjectured bounds
     - QROM-adjusted parameters
   - Identify exact parameter regimes where current systems overpay in queries or blowup factor.
2. **Bottleneck Profiler:**
   - Benchmark M31 / KoalaBear / Binary-Tower encoding + Merkle hashing (Poseidon2 vs. Blake3) + multilinear sumcheck on this machine to establish a ground-truth roofline model.
3. **Deep-Dive Teardowns (`notes/`):**
   - Start with 4 foundational teardowns: `leanPCS` / `WHIR`, `Circle STARKs`, `Crites-Stewart 2025/2046 + MCA`, and `FRI-Binius / Ligerito`.
