# ZK Research — Next-Generation Hash-Based Proving Systems

Research workspace for studying modern hash-based zero-knowledge / succinct proof systems and designing a proving system that improves on both **concrete prover/verifier performance** and **theoretical soundness/efficiency**.

## Core Thesis & Guiding Questions

Recent breakthroughs across **Interactive Oracle Proofs of Proximity (IOPPs)**, **small/binary/circle fields**, **multilinear sumcheck frontends**, and **coding-theoretic soundness** have reshaped what is possible with purely hash-based, post-quantum proof systems. At the same time, major 2025–2026 results (such as the refutation of up-to-capacity Reed–Solomon proximity gap conjectures) have exposed gaps between conjectured and provable security parameters.

Key questions driving this research:
1. **Where do modern hash-based provers actually spend time?** (Encoding/FFT vs. Merkle hashing vs. sumcheck/witness generation vs. memory bandwidth.)
2. **Can we unify the best algebraic domains with the best proximity tests?** (e.g., Circle curves / Mersenne-31 / BabyBear / KoalaBear / binary towers paired with WHIR-, STIR-, BaseFold-, or Ligerito-style PCS.)
3. **Provable vs. conjectured soundness:** How do we get tight, *provable* (not merely conjectured) security—including QROM/post-quantum security—without blowing up proof size or prover cost?
4. **Frontend–backend co-design:** How should the PIOP (multilinear sumcheck, AIR/logUp, Twist & Shout memory checking, sparse commitments) co-evolve with the hash-based PCS and hash function?
5. **Recursion & minimal verification:** What makes a hash-based proof system optimal for recursive aggregation (e.g., EF Lean Ethereum's `leanVM` / `leanPCS` goals)?

## Directory Structure

```text
zk-research/
├── README.md
├── docs/
│   ├── landscape.md                # State-of-the-art map (2024–2026)
│   ├── reading-list.md             # Prioritized papers & reference repositories
│   └── open-problems-and-angles.md # Candidate directions for a faster & better system
├── notes/
│   └── template.md                 # Structured template for paper/protocol teardowns
├── design/                         # Specs, parameter sheets & architecture drafts for new designs
├── prototypes/                     # Soundness calculators, microbenchmarks & Rust/Python PoCs
├── papers/                         # Local PDFs (ignored by git)
└── repos/                          # Cloned reference implementations (ignored by git)
```

## Suggested Starting Workflow

1. Review [docs/landscape.md](docs/landscape.md) and [docs/open-problems-and-angles.md](docs/open-problems-and-angles.md) to pick 1–2 primary design axes.
2. Build a **parameter & cost calculator** in `prototypes/` comparing FRI, Circle FRI, STIR, WHIR, FRI-Binius, and Ligerito under *both* proven (Johnson bound / MCA) and conjectured bounds.
3. Clone key reference repos (`leanEthereum/leanVM`, `leanEthereum/leanPCS`, `whir-p3`, `stwo`, `Plonky3`, `binius`) into `repos/` and profile real prover/verifier bottlenecks.
4. Draft concrete protocol improvements in `design/` and validate them with toy implementations and soundness proofs.
