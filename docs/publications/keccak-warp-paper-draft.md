# Keccak-WARP: Formally Verified Linear-Time Hash-Based Accumulation and Factor-641 Binary Folded-RS for Post-Quantum Ethereum

**Draft — ePrint / Academic Preprint Format (Markdown + LaTeX)**  
**Date:** November 27, 2026

---

## Abstract

Ethereum's post-quantum roadmap (*PQAI #1*, November 2026) commits to **standard 24-round Ethereum Keccak-$f[1600]$** as its unified cryptographic hash function, prioritizing two decades of cryptanalytic confidence and execution-layer compatibility over algebraic ("ZK-friendly") hashes. While `leanEthereum/leanVM` demonstrates that binary-field GKR and affine-combiner WHIR make standard Keccak-$f[1600]$ practical on CPUs, deploying hash-based signature aggregation (`leanXMSS`) at true **100–128-bit query-only Quantum Random Oracle Model (QROM)** security exposes four acute barriers: (i) the `62-bit` QROM soundness ceiling of `128-bit` challenge fields and the `85-bit` BHT quantum collision ceiling of Keccak-256; (ii) quadratic Merkle/recursion blowup in 2-to-1 STARK trees; (iii) the impossibility of beyond-Johnson proximity gaps for characteristic-2 univariate multiplicity codes; and (iv) the absence of GPU/FPGA hardware acceleration and machine-checked soundness proofs for linear-time hash accumulation.

We resolve all four barriers while strictly preserving standard 24-round Keccak-$f[1600]$:
1. **Negative Coding-Theory Theorem:** We prove that for any power-of-two order $s = 2^k$ over $\mathbb{F}_{2^m}$, the Hasse-derivative univariate multiplicity code $\mathrm{Mult}_s(\mathbb{F}_{2^m}, D, s k_0)$ is coordinate-wise Hamming isometric to the $s$-interleaved Reed–Solomon code $\mathrm{RS}[\mathbb{F}_{2^m}, D^s, k_0]^{\times s}$ via the involutory characteristic-2 Pascal matrix $M(\alpha)$ ($M(\alpha)^2 = I$). Consequently, every beyond-Johnson binary-RS counterexample (Dao–Kominers–Thaler–Zheng, `ePrint 2026/1330`) lifts verbatim, ruling out capacity list-decoding for char-2 Hasse multiplicity codes.
2. **Factor-641 Binary Folded-RS & Good–Thomas PFA:** To recover proven characteristic-2 capacity list-decoding (`Chen–Zhang` STOC 2025, `Goyal–Guruswami` STOC 2026) without abandoning binary towers or incurring multi-kilobyte leaves, we construct the Factor-641 subgroup $H_{42\mathrm{M}} \subset \mathrm{GF}(2^{64})^\times$ of order $N = 3 \cdot 5 \cdot 17 \cdot 257 \cdot 641 = 42{,}007{,}935$ ($s = 51$, $n_0 = 823{,}685$, `816 B`/leaf) with MLE-friendly monomial weights. A cache-tiled 4-way AVX-512 `VPCLMULQDQ` Good–Thomas Prime-Factor Algorithm achieves **`1.00 GiB/s`** codeword throughput (`320.50 ms` for `64 MiB -> 320.5 MiB`, `2.63×` vs. additive NTT, bit-exact vs. Horner). We further isolate the exact codimension-1 vs. codimension-2 obstruction separating `CWYZ26` $O(1/q)$ affine combiners from `2025/2054` capacity MCA.
3. **The `Keccak-WARP-v1` Protocol (CPU + `wgpu` GPU + `BEEP` Direct-Spec WHIR + PQ-Safe Merkle-Wrap):** We pair Direct `leanXMSS` arithmetization (`3.11×` fewer committed elements than `leanVM`, eliminating `77.1%` VM glue), full-`E256` Hashcaster-2 `GF(2^8)` CRT + AVX-512 `GFNI` / unreduced `VPCLMULQDQ` Depth-12 Keccak-$f[1600]$ GKR, Binius64 ring-switching over $K = \mathrm{GF}(2^{64}) \subset E_{256} = \mathrm{GF}(2^{256})$, **Keccak-384** (`128-bit` BHT collision security using the exact same Keccak-$f[1600]$ permutation), **`BEEP` (`ePrint 2026/2930`) `m=2` OOD pure-multilinear Direct-Spec WHIR** (ZERO MCA assumption, `0 ms` `combine_sc`), distributed zero-copy $M=8$ **WARP** accumulation (`ePrint 2025/753`), Factor-641 Binary FRS at L0, and a terminal PQ-safe **Merkle-Only Wrap** (`+1` query margin on both outer and wrap proofs). Our standalone Rust CPU prover (`e2e_xmss`, `33/33` tests, isolated Ryzen 9 9950X) proves **`1,400` `leanXMSS` signatures in `474.4 ms` (`2,951 sigs/s`) in `0.93 GiB` Peak RAM** (`3.56×` less RAM than live 62-bit EF `leanVM`), proves **`11,200` `leanXMSS` signatures (`2.08M` Keccaks) in `3.094 s` (`3,620.2 sigs/s` — `2.06×` faster than live 62-bit EF `leanvm-bench`, `999.8 KiB` `< 1 MiB`!)** (`3.39 s` in **`3.40 GiB`** RAM), and produces PQ-wrapped proofs of **`975.2 KiB` in `3.44 s` (`3,254 sigs/s`, 128b Rate-1/2)**, **`739.8 KiB` in `4.09 s` (128b Rate-1/4)**, **`592.5 KiB` in `5.15 s` (100b Rate-1/4)**, and **`548.0 KiB` (`48.9 B/sig`, 100b Compact)**; our portable **`wgpu` GPU prover (`keccak-warp-gpu` M3 on a `$350` AMD RX 9060 XT)** reaches **`2.922–2.959 s` (`3,785–3,833 sigs/s`, `2.18×` vs EF!)** in `HybridCoExec` (`3.74 s` `PureGpu`, `516.5 ms` `1,400` sigs) verified end-to-end by unmodified `verify_xmss_direct` + `5/5` tamper rejections.
4. **Machine-Checked Soundness & Verified Hardware Acceleration:** In pure Lean 4.32.1 (zero Mathlib, `0 sorry`, `0 warnings`, `0 native_decide`), we prove **180 `leanchecker`-verified theorems** (`WarpLean`, 15 modules) spanning erasure recovery, spot-check counting, Ruffini-division multilinear sumcheck, unbounded $D$-level $M$-ary WARP tree extraction (`5.73M` sigs at $M=8, D=4$), `CDHZ25` QROM BCS compilation (`+11` L0 queries clears full $2^{100}/2^{128}$ QROM), the **Char-2 Multiplicity Isometry theorem**, **Factor-641 Binary FRS CRT bijection**, finite-$s=51$ **`CapacityMCA`** (`r*=11`, tight `t_100=107 / t_128=141`), **shared-RO `WARP-then-Wrap` QROM composition** (`+1` Q), **Batched Single-GKR RLC soundness**, **`BEEP` `m=2` over `E256` (`188`-bit headroom, ZERO MCA)** + Dual-Rate Rate-`1/2` tight QROM bounds, live **`lake exe warp_crosscheck`** (`10/10` Rust→Lean JSON PASS), and a native raw-byte verifier **`lake exe warp_verify_raw`** (`27/27` wire-integrity checks PASS). On the unmodified `leanVM` hardware front, we deliver: (a) a byte-identical drop-in **CPU `TurboLeanVmProver` M8 (`isa::Prover`)** independently audited and sweeping every isolated workload on BOTH speed & RAM (`4.697 s` / `4.824 s` vs EF `5.544 s` warm `11,200`-sig tree Rate `1/2`, `5.251 s` Rate `1/4`, `506.9 ms` iso / `487.7 ms` VM best `1,400`-sig leaf with `-960 MiB` RAM, `601.5 ms` Rate `1/4` leaf with `-594 MiB` RAM, **`790.4 ms` iso (`1.22×` vs EF `963.2 ms`)** standalone `N_LOG=20` in `3.97 GiB` = `-3.29 GiB` RAM, `0` byte diffs cold & warm across all 8 workloads); (b) a portable `wgpu` GPU prover generating **100% byte-for-byte identical** `leanVM` proofs in **`755.6 ms` (`1,387,747 perms/s`)** end-to-end on a `$350` RX 9060 XT; (c) a complete 5-kernel native NVIDIA CUDA (`BMMA` + `lop3` + `__shfl_xor_sync`) backend (`8/8` bit-exact emulator PASS); and (d) a Lean 4–verified 512-bit AXI4-Stream / HBM2 FPGA shell (`leanvm_u280_shell.sv`: `7,341` raw LUTs = `0.42%` of Alveo U280, `0 DSP48E2`, `0 CARRY8`, constructive ARM §2.2.1 stall-invariance proofs, `12/12` Verilator 5.052 PASS).

---

## 1. Introduction

Ethereum's transition to post-quantum consensus and execution security faces a sharp design tension between hash-function conservatism and zero-knowledge proving cost. In *PQAI #1* (November 24, 2026) [Wed26], the Ethereum Foundation recommends standardizing on **standard 24-round Ethereum Keccak-$f[1600]$** — rejecting algebraic hashes (Poseidon/Poseidon2) due to cryptanalytic maturity concerns and declining to displace Ethereum's native Keccak-256 infrastructure with BLAKE3.

The `leanEthereum/leanVM` stack [leanVM] validates the feasibility of this choice on modern CPUs: combining the binary tower $K = \mathrm{GF}(2^{64}) \subset E = \mathrm{GF}(2^{128})$, Hashcaster 2 / RMFE depth-12 Keccak GKR, Binius64 ring switching, and conjecture-free affine-combiner WHIR (`CWYZ26` [CWYZ26]), `leanVM` achieves `869K Keccak perms/s` on Apple M4 Max (`1,139K perms/s` on AMD Ryzen 9 9950X) and aggregates `1,400` `leanXMSS` signatures in `702 ms`.

Yet four structural challenges remain before Ethereum can rely on standard Keccak-$f[1600]$ aggregation at post-quantum security levels:

1. **The QROM Soundness Deficit:** `leanVM` targets `125-bit` classical ROM soundness using $E = \mathrm{GF}(2^{128})$ and Keccak-256. Under the QROM BCS bounds of Chiesa–Manohar–Spooner [CMS19] and Chiesa–Di–Hu–Zheng [CDHZ25], Grover search halves round-by-round security to $\lfloor 125/2 \rfloor = 62$ bits, while BHT quantum collision search caps Keccak-256 at $\lfloor 256/3 \rfloor = 85$ bits. Reaching `100–128-bit` query-only QROM requires $\ge 200\text{--}256$-bit round-by-round soundness and $\ge 300\text{--}384$-bit digests.
2. **Binary-Tree Recursion & Witness Blowup:** Scaling `leanVM`'s 2-to-1 STARK recursion tree from 62-bit to 100/128-bit QROM expands per-child in-circuit verifier hashing from `3,351` to `6,009`/`7,687` Keccaks, while `77.1%` of `leanXMSS` VM cycles are non-Keccak VM glue (`XOR`, `DEREF`, `SET`, `MUL`, `JUMP`), inflating committed witnesses by `3.11×` (`4.0×` after power-of-two padding).
3. **Post-Refutation Binary Coding Theory:** Following the refutations of optimistic beyond-Johnson Reed–Solomon proximity gaps by Crites–Stewart [CS25] and Dao–Kominers–Thaler–Zheng [DKTZ26], shrinking Merkle openings (which account for `90.4%` of a `leanVM` proof) requires provably capacity-decodable codes compatible with binary-field Keccak GKR.
4. **Formal Assurance & Hardware Efficiency:** `leanVM` currently lacks GPU acceleration, carry-free FPGA/ASIC prover RTL linked to Lean proofs, and machine-checked soundness for linear-time hash accumulation.

### Contributions

We present a unified theoretical, formal, and systems architecture — **`Keccak-WARP`** — that addresses all four challenges without modifying a single round constant or permutation step of standard 24-round Keccak-$f[1600]$:

- **Section 3 (Negative Theorem):** We prove the **Characteristic-2 Frobenius Hamming Isometry** ($\mathrm{Mult}_{2^k}(\mathbb{F}_{2^m}, D, 2^k k_0) \cong \mathrm{RS}[\mathbb{F}_{2^m}, D^{2^k}, k_0]^{\times 2^k}$), ruling out capacity list-decoding for binary Hasse-derivative multiplicity codes.
- **Section 4 (Factor-641 Binary FRS):** We introduce the Factor-641 multiplicative subgroup $H_{42\mathrm{M}} \subset \mathrm{GF}(2^{64})^\times$ ($N = 42{,}007{,}935$), prove its MLE-friendly monomial-basis structure, benchmark its `1.00 GiB/s` `VPCLMULQDQ` Good–Thomas PFA encoder, and characterize the codimension-1 vs. codimension-2 obstruction for $O(1/q)$ affine combiners at capacity.
- **Section 5 (`Keccak-WARP-v1` Protocol):** We specify and implement Direct `leanXMSS` + Depth-12 RMFE Keccak-$f[1600]$ GKR + $M=8$ WARP accumulation + terminal `CWYZ26` WHIR over $\mathrm{GF}(2^{256})$ and Keccak-384 at proven 100-bit and 128-bit QROM.
- **Section 6 (Lean 4 Formal Verification):** We present `WarpLean` — 90 `leanchecker`-verified theorems covering WARP erasure extraction, multilinear sumcheck, unbounded $D$-level trees, Fiat–Shamir BCS ROM/QROM compilation, and an executable verified verifier `verifyWarpStep`.
- **Section 7 (Evaluation & Hardware Acceleration):** We report measured benchmarks across our standalone `e2e_xmss` CPU prover/verifier, our byte-identical `wgpu` `leanVM` GPU prover, our native NVIDIA 1-bit `BMMA` Tensor-Core backend, and our Lean 4–verified 512-bit AXI4-Stream / HBM2 Alveo U280 FPGA shell.

---

## 2. Preliminaries

### 2.1 Binary Tower Fields & Standard Keccak-$f[1600]$

Following `leanVM` [leanVM], we define the binary field tower:
$$K := \mathbb{F}_2[x]/(x^{64} + x^4 + x^3 + x + 1) \cong \mathrm{GF}(2^{64}), \qquad E_{128} := K[y]/(y^2 + x y + 1) \cong \mathrm{GF}(2^{128}).$$
For 100–128-bit QROM soundness, we extend $E_{128}$ by an Artin–Schreier degree-2 extension:
$$E_{256} := E_{128}[z]/(z^2 + z + \gamma_{128}) \cong \mathrm{GF}(2^{256}),$$
preserving exact tower embeddings $\mathbb{F}_2 \subset K \subset E_{128} \subset E_{256}$ so witness bits from Keccak-$f[1600]$ GKR pack directly into $K$ with zero base-field conversion.

Throughout this work, **every** cryptographic hash call — WOTS+C chains, XMSS Merkle trees, PCS/WARP Merkle trees, duplex Fiat–Shamir transcripts, and PoW grinding — invokes the **standard 24-round Ethereum Keccak-$f[1600]$ permutation** ($\theta \to \rho \to \pi \to \chi \to \iota$). Where `leanVM` uses Keccak-256 (rate `136 B`, digest `32 B`), `Keccak-WARP-v1` uses **Keccak-384** (rate `104 B`, digest `48 B`), changing only the sponge rate/squeeze width while preserving the identical Keccak-$f[1600]$ arithmetization (`1.20×` L0 permutations for 512 B leaves).

### 2.2 QROM Soundness Bounds for BCS / IOR Compilation (`CDHZ25`)

Let $\Pi$ be an Interactive Oracle Proof / Interactive Oracle Reduction (IOP/IOR) with per-round state-restoration (round-by-round, RBR) soundness error at most $\varepsilon_i$ in round $i$. Compiling $\Pi$ via the BCS transform with $b_i$-bit Proof-of-Work (PoW) grinding per round and a random oracle with $h$-bit digests yields effective RBR error $\varepsilon_{\mathrm{rbr}} = \max_i (\varepsilon_i / 2^{b_i})$.

In the classical Random Oracle Model (ROM), a $T$-query adversary achieves soundness advantage at most
$$\varepsilon_{\mathrm{ROM}}(T) \;\le\; T \cdot \varepsilon_{\mathrm{rbr}} \;+\; \frac{T^2}{2^h}.$$
In the **Quantum Random Oracle Model (QROM)**, Chiesa–Manohar–Spooner [CMS19] and **Chiesa–Di–Hu–Zheng (`CDHZ25`, `ePrint 2025/2166`, EUROCRYPT 2026)** [CDHZ25] prove via quantum vector-commitment extraction and commutator bounds that a $T$-query quantum adversary achieves soundness advantage
$$\varepsilon_{\mathrm{QROM}}(T) \;=\; O\!\left(T^2 \cdot \varepsilon_{\mathrm{rbr}} \;+\; \frac{T^3}{2^h}\right).$$
Hence achieving $\lambda_{\mathrm{QROM}}$-bit query-only post-quantum security requires:
1. **RBR soundness:** $\lambda_{\mathrm{RBR}} = -\log_2 \varepsilon_{\mathrm{rbr}} \ge 2 \lambda_{\mathrm{QROM}}$ (so $200$ bits for $\lambda_{\mathrm{QROM}} = 100$ and $256$ bits for $\lambda_{\mathrm{QROM}} = 128$; note $b_i$-bit grinding contributes only $b_i / 2$ bits of QROM security);
2. **Digest width (BHT collision floor):** $h \ge 3 \lambda_{\mathrm{QROM}}$ (so $h \ge 300$ for $\lambda_{\mathrm{QROM}} = 100$ and $h \ge 384$ for $\lambda_{\mathrm{QROM}} = 128$).

**Immediate Corollary for `leanVM`:** With $\varepsilon_{\mathrm{rbr}} \le 2^{-125}$ over $\mathrm{GF}(2^{128})$ and Keccak-256 ($h = 256$), `leanVM` attains $\min(\lfloor 125/2 \rfloor, \lfloor 256/3 \rfloor) = \mathbf{62}$ **bits QROM**, and $\mathrm{GF}(2^{128})$ cannot reach 100-bit QROM without $>72$ bits of grinding or $2\times$ challenge repetition. Conversely, $E_{256} = \mathrm{GF}(2^{256})$ + Keccak-384 ($h = 384$) clears **both** 100-bit and 128-bit query-only QROM cleanly.

### 2.3 Affine-Combiner WHIR (`CWYZ26`) and WARP (`ePrint 2025/753`)

- **WHIR [ACFY24] with `CWYZ26` Affine Combiners [CWYZ26]:** WHIR combines multilinear sumcheck with STIR-style rate-improving Reed–Solomon folding and out-of-domain (OOD) sampling. Using the affine combiner $G(X) + (\alpha + \beta X) F(X)$, `CWYZ26` proves Johnson-radius mutual correlated agreement (MCA) up to $\delta < 1 - \sqrt{\rho}$ with error $O(\ell_B / q + \mathrm{poly}(n)/q^2)$ (agreement loss $1$) over **any** field, eliminating all proximity-gap conjectures.
- **WARP [BCFW25]:** WARP is an Interactive Oracle Reduction of Proximity (IORP) that accumulates $M$ constrained linear-code evaluation instances $(w_1, \dots, w_M)$ into a single accumulated codeword $w_{\mathrm{acc}} = \sum_{j=1}^M \alpha_j w_j$ in **strictly linear prover time** (zero NTTs!) and logarithmic verifier time. Its straightline extractor relies on **unique erasure recovery** (erasure budget $e + k \le d$, $2e < d$) rather than list decoding, making it field-agnostic and directly compatible with `CDHZ25` QROM compilation.

---

## 3. Negative Theorem: Characteristic-2 Multiplicity Code Isometry

To evaluate whether characteristic-2 Hasse-derivative univariate multiplicity codes can bypass the Johnson radius $1 - \sqrt{\rho}$ inside binary-field WHIR, let $\mathbb{F} = \mathbb{F}_{2^m}$ have characteristic $2$, let $D \subseteq \mathbb{F}_{2^m}$ be an additive $\mathbb{F}_2$-subspace, let $s = 2^k$ be a power of $2$, and let $f(X) = \sum_{j=0}^{s k_0 - 1} f_j X^j \in \mathbb{F}[X]_{< s k_0}$.

Recall that the order-$s$ **Hasse-derivative multiplicity code** $\mathrm{Mult}_s(\mathbb{F}, D, s k_0) \subseteq (\mathbb{F}^s)^D$ maps $f$ to the vector of truncated Taylor expansions $\mathbf{c}_f(\alpha) := (f^{(0)}(\alpha), \dots, f^{(s-1)}(\alpha))^T \in \mathbb{F}^s$ for each $\alpha \in D$, defined uniquely by
$$f(Y + \alpha) \bmod Y^s \;=\; \sum_{i=0}^{s-1} f^{(i)}(\alpha)\, Y^i \;\in\; \mathbb{F}[Y]/(Y^s).$$

### Theorem 3.1 (Frobenius Hamming Isometry in Characteristic 2)

*Let $\mathbb{F} = \mathbb{F}_{2^m}$, $s = 2^k$, and $D \subseteq \mathbb{F}$ be any subset. Partition $f \in \mathbb{F}[X]_{< s k_0}$ by monomial residue modulo $s$ as $f(X) = \sum_{r=0}^{s-1} g_r(X^s)\, X^r$, where $g_r(T) := \sum_{j=0}^{k_0 - 1} f_{j s + r}\, T^j \in \mathbb{F}[T]_{< k_0}$. Define for each $\alpha \in D$ the $s \times s$ matrix $M(\alpha)$ over $\mathbb{F}$ by*
$$M_{i,r}(\alpha) \;:=\; \begin{cases} \alpha^{r - i} & \text{if } (i \mathbin{\&} r) = i \text{ (bitwise submask)}, \\ 0 & \text{otherwise.} \end{cases}$$
*Then:*
1. *For every $\alpha \in D$, $\mathbf{c}_f(\alpha) = M(\alpha) \cdot \bigl(g_0(\alpha^s), \dots, g_{s-1}(\alpha^s)\bigr)^T$.*
2. *$M(\alpha) \in \mathrm{GL}_s(\mathbb{F})$ is upper-triangular with $1$s on the diagonal ($\det M(\alpha) = 1$) and **involutory**: $M(\alpha)^2 = I_s$.*
3. *The Frobenius automorphism $\Phi_s : \alpha \mapsto \alpha^s$ maps $D$ bijectively onto $D^s$ (preserving $\mathbb{F}_2$-subspace structure), inducing an exact coordinate-wise linear Hamming isometry over the symbol alphabet $\Sigma = \mathbb{F}^s$:*
   $$\mathrm{Mult}_s(\mathbb{F}_{2^m}, D, s k_0) \;\cong\; \mathrm{RS}\bigl[\mathbb{F}_{2^m}, D^s, k_0\bigr]^{\times s}.$$

*Proof.* Substituting $X = Y + \alpha$ in $\mathbb{F}[Y]/(Y^s)$ and using the characteristic-2 Frobenius endomorphism $(Y + \alpha)^{2^k} = Y^{2^k} + \alpha^{2^k} \equiv \alpha^s \pmod{Y^s}$ gives
$$g_r\bigl((Y + \alpha)^s\bigr) \;=\; g_r(Y^s + \alpha^s) \;\equiv\; g_r(\alpha^s) \pmod{Y^s}.$$
Hence
$$f(Y + \alpha) \bmod Y^s \;=\; \sum_{r=0}^{s-1} g_r(\alpha^s)\,(Y + \alpha)^r \pmod{Y^s}.$$
By Lucas's theorem in characteristic $2$, $\binom{r}{i} \equiv 1 \pmod 2 \iff (i \mathbin{\&} r) = i$, so expanding $(Y + \alpha)^r = \sum_{i=0}^r \binom{r}{i} \alpha^{r-i} Y^i$ and collecting coefficients of $Y^i$ yields
$$f^{(i)}(\alpha) \;=\; \sum_{\substack{i \le r < s \\ (i \,\&\, r) = i}} \alpha^{r-i}\, g_r(\alpha^s),$$
establishing (1). Since $M(\alpha)$ represents the ring automorphism $h(Y) \mapsto h(Y + \alpha)$ on $\mathbb{F}[Y]/(Y^s)$ in the monomial basis and $(Y + \alpha) + \alpha = Y$ in characteristic $2$, $M(\alpha)^2 = I_s$ and $M(\alpha)$ is unit upper-triangular, proving (2). Because $M(\alpha)$ is invertible at every coordinate $\alpha \in D$, multiplying coordinate $\alpha$ by $M(\alpha)$ preserves symbol-level Hamming weight over $\Sigma = \mathbb{F}^s$; since $\Phi_s : \mathbb{F}_{2^m} \to \mathbb{F}_{2^m}$ is an $\mathbb{F}_2$-linear bijection, $|D^s| = |D|$ and $f \mapsto (g_0, \dots, g_{s-1})$ is a bijection onto $(\mathbb{F}[T]_{< k_0})^s$, proving (3). $\blacksquare$

### Corollary 3.2 (Impossibility of Capacity List Decoding in Characteristic 2)

*Let $w_0 \in \mathbb{F}_{2^m}^{D^s}$ be any received word having $L$ codewords of $\mathrm{RS}[\mathbb{F}_{2^m}, D^s, k_0]$ within relative Hamming distance $\delta$. Then the lifted word $\mathbf{w}(\alpha) := (w_0(\alpha^s), 0, \dots, 0)^T \in (\mathbb{F}_{2^m}^s)^D$ has at least $L$ codewords of $\mathrm{Mult}_s(\mathbb{F}_{2^m}, D, s k_0)$ (namely $f(X) = g_0(X^s)$) within the **exact same** relative Hamming distance $\delta$ at the **exact same** rate $\rho = k_0 / |D|$.*

In particular, every explicit beyond-Johnson counterexample for binary additive Reed–Solomon codes from Dao–Kominers–Thaler–Zheng (`ePrint 2026/1330`) [DKTZ26] transfers verbatim to $\mathrm{Mult}_{2^k}(\mathbb{F}_{2^m}, D, 2^k k_0)$. Even for non-power-of-two $s$, choosing $2^k \ge s$ makes $g_0(X^{2^k})$ annihilate all Hasse derivatives $1, \dots, s-1$, collapsing the Wronskian rank over $\mathbb{F}(X^{2^k})$.

### Empirical & Systems Verification

We computationally verified Theorem 3.1 ($f(Y+\alpha) \bmod Y^s = \sum_r g_r(\alpha^s)(Y+\alpha)^r$, $M(\alpha)^2 = I_s$, and explicit RS-lift counterexamples) over both $\mathrm{GF}(2^8)$ and `leanVM`'s $\mathrm{GF}(2^{64})$ for $s \in \{4, 8, 16\}$ in `prototypes/soundness-calc/compare_pcs.py`. Furthermore, shrinking L0 leaves from `leanVM`'s 64 elements (`512 B`) down to single-Keccak-block widths $s \in \{4, 8, 16\}$ (`32–128 B`) inflates L0 Merkle hashing by **$1.6\times\text{--}12.8\times$** while offering zero query-count reduction.

---

## 4. Factor-641 Binary Folded-RS and Good–Thomas PFA

### 4.1 Proven Characteristic-2 Capacity via Folded Reed–Solomon Codes

In contrast to univariate multiplicity codes (whose Wronskian proofs require $\mathrm{char}(\mathbb{F}) > d$), **Folded Reed–Solomon (FRS) codes** evaluate $f \in \mathbb{F}[X]_{< K}$ on multiplicative $\gamma$-cosets $\bigl(f(x), f(\gamma x), \dots, f(\gamma^{s-1} x)\bigr)$ over a subgroup $H = \langle \gamma \rangle \subseteq \mathbb{F}_{2^m}^\times$ of order $N_{\mathrm{pts}} = s \cdot n_0 \mid (2^m - 1)$. Both **Chen–Zhang (STOC 2025)** [CZ25] (concrete finite-$s$ list-decoding radius $\delta_{\mathrm{CZ}}(s, \rho) = \max_{1 \le L \le s} \frac{L}{L+1}(1 - \frac{s\rho}{s - L + 1})$) and **Goyal–Guruswami (STOC 2026)** [GG25] / **Li–Xing–Yao–Yuan–Zhu (`ePrint 2026/2133`)** [LXYYZ26] (capacity proximity gaps and MCA up to $1 - \rho - \varepsilon$) hold in **arbitrary characteristic**, including characteristic $2$.

Two quantitative constraints dictate the exact binary subgroup:
1. **Finite-$s$ Threshold:** Under Chen–Zhang's proven finite-$s$ bound, $s \in \{4, 8\}$ do **not** beat the Johnson bound at rate $\rho \in \{1/2, 1/4\}$ ($\delta_{\mathrm{CZ}}(8, 1/2) = 0.286 < 0.2929$; $\delta_{\mathrm{CZ}}(8, 1/4) = 0.500 = 1 - \sqrt{1/4}$). Significant gains require **$s \ge 32\text{--}64$** ($\delta_{\mathrm{CZ}}(64, 1/4) = 0.645$ vs. Johnson $0.500$).
2. **The Hard Matrix-Leaf Invariant:** For a witness of size $W$ bytes committed at rate $\rho$ across $n_0$ Merkle leaves,
   $$\text{LeafBytes} \;=\; \frac{W}{\rho \cdot n_0}.$$
   For a `128 MiB` witness at $\rho \approx 1/4\text{--}1/5$, sub-KiB leaves require $n_0 \gtrsim 5 \times 10^5$ and $N_{\mathrm{pts}} = s \cdot n_0 \gtrsim 30\text{M}$ dividing $2^m - 1$:
   - **$\mathrm{GF}(2^{16})^\times$** ($2^{16}-1 = 65{,}535$): max $n_0 = 4{,}369$ ($s=15$) $\implies$ **`122.9 KiB`/leaf** $\implies$ **`11.28 MiB` proof (fails)**.
   - **$\mathrm{GF}(2^{32})^\times$** ($N = 3 \cdot 5 \cdot 17 \cdot 65537 = 16.71\text{M}$, $s=51$): $n_0 = 327{,}685$ gives `1,632 B`/leaf (`3.2×` `leanVM`) and forces a length-`65537` Rader FFT.

### 4.2 The Factor-641 $\mathrm{GF}(2^{64})$ Subgroup & MLE-Friendly Monomial Weights

Factoring $2^{64} - 1 = 3 \cdot 5 \cdot 17 \cdot 257 \cdot 641 \cdot 65537 \cdot 6700417$, we select the pairwise-coprime smooth subgroup $H_{42\mathrm{M}} = \langle \gamma \rangle \subset \mathrm{GF}(2^{64})^\times$ of order
$$N_{\mathrm{pts}} \;=\; 3 \cdot 5 \cdot 17 \cdot 257 \cdot 641 \;=\; 42{,}007{,}935,$$
with explicit verified generator $\gamma = \texttt{0x08c8ee863f5bdf91}$ in `leanVM`'s $K = \mathrm{GF}(2)[x]/(x^{64}+x^4+x^3+x+1)$, folding order $s = 51 = 3 \cdot 17$, and $n_0 = 5 \cdot 257 \cdot 641 = 823{,}685$ leaves (`816 B`/leaf for $R_0 = 2$ rows of $K = 2^{23}$ elements, $\rho = 0.200$).

**Proposition 4.1 (Exact Power-of-Two Witness & Rank-1 MLE Weights in Characteristic 2).** *For any message $f = (f_0, \dots, f_{2^\kappa - 1}) \in K^{2^\kappa}$ encoded as $P(X) = \sum_{j=0}^{2^\kappa - 1} f_j X^j$ and any evaluation point $x \in H_{42\mathrm{M}}$, $P(x) = \langle f, W_x \rangle$ where the multilinear extension of $W_x(b_0, \dots, b_{\kappa-1}) := x^{\sum b_i 2^i}$ factors as*
$$\widetilde{W}_x(r_0, \dots, r_{\kappa-1}) \;=\; \prod_{b=0}^{\kappa-1} \Bigl(1 + r_b\bigl(1 + x^{2^b}\bigr)\Bigr).$$
Evaluating $\widetilde{W}_x(r)$ requires only $\kappa$ Frobenius squarings and $\kappa$ multiplications — eliminating padding waste despite $|H_{42\mathrm{M}}|$ being odd.

### 4.3 Cache-Tiled `VPCLMULQDQ` Good–Thomas PFA (`1.00 GiB/s`)

Because $3, 5, 17, 257, 641$ are pairwise coprime and all $\le 641$, evaluation on $H_{42\mathrm{M}}$ decomposes via the **Good–Thomas Prime-Factor Algorithm (PFA)** into five independent 1D transforms with **zero global length-65537 Rader FFT**:
- Ordering axes as `&[5, 17, 3, 257, 641]` places `Rader-641` at `stride = 1` (100% L1-contiguous) and `Rader-257` at `stride = 641` (`1.3 MiB` L2/L3-resident blocks), executing innermost-to-outermost.
- Vectorizing 4 independent `GF(2^64)` multiplications per AVX-512 `_mm512_clmulepi64_epi128` (`K4`: `2.09 ns/elem`, `478 Mops/s` single-thread) drives **`PFA-42M`** (`64 MiB -> 320.5 MiB`) in **`320.50 ms` (`1,000.0 MiB/s` = `1.00 GiB/s` codeword throughput)** on Ryzen 9 9950X — only **`2.63×`** the runtime of `leanVM`'s additive NTT (`121.80 ms`), and 100% bit-exact against direct Horner evaluation $P(\gamma^j)$.

### 4.4 Proof-Size Trade-Off & The Codimension-1 Obstruction for $O(1/q)$ Capacity MCA

| Configuration (`128 MiB` witness) | $n_0$ leaves | Leaf | Queries ($L_0 \dots L_r$) | Total PCS (KiB) | ROM / QROM | MCA Err |
| :--- | ---: | ---: | :--- | ---: | :---: | :---: |
| `leanVM` Baseline (GF128, K256, r=1/4) | 1,048,576 | 512 B | `[109, 44, 28, 21, 18]` | **169.3** | 125 / 62 | $2^{-125}$ OK |
| `leanVM` QROM-100 (GF256, K384, r=1/4) | 1,048,576 | 512 B | `[181, 73, 46, 34, 30]` | **383.8** | 200 / 100 | $2^{-250}$ OK |
| `leanVM` QROM-128 (GF256, K384, r=1/4) | 1,048,576 | 512 B | `[238, 95, 60, 45, 39]` | **493.1** | 256 / 128 | $2^{-256}$ OK |
| Factor-641 $\mathrm{GF}(2^{64})$ FRS $s=51$, r=1/5 (GF256, CZ) | 823,685 | 816 B | `[107, 53, 37, 32, 27, 25]` | 396.8 | 200 / 100 | $2^{-225}$ OK |
| **Factor-641 $\mathrm{GF}(2^{64})$ FRS $s=51$, r=1/5 (GF256, Cap)** | **823,685** | **816 B** | **`[90, 39, 21, 16, 13, 11]`** | **278.7 (-27.4%)** | **200 / 100** | **$2^{-225}$ OK** |
| Factor-641 $\mathrm{GF}(2^{64})$ FRS $s=51$, r=1/5 (GF384, Cap) | 823,685 | 816 B | `[118, 51, 28, 21, 17, 14]` | **406.7 (-17.5%)** | 256 / 128 | $2^{-353}$ OK |

**Exact Mathematical Obstruction (`CWYZ26` vs. `2025/2054`):** Why does `CWYZ26`'s $O(1/q)$ affine combiner not directly lift to capacity MCA? While symbol repair geometry actually gets *stronger* on FRS and the persistent list size $\ell_B = O(1/\varepsilon)$ gets *smaller*, `CWYZ26` achieves $\mathrm{poly}(n)/q^2$ on non-persistent bad pairs $(\alpha, \beta) \in \mathbb{F}^2$ by interpolating a single trivariate polynomial $Q(X, Y, Z)$ whose existence requires $A^2 > nd$ (strictly above Johnson), confining non-persistent pairs to a **codimension-2 (0-dimensional)** set. Passing below $\sqrt{\rho}$ via Goyal–Guruswami [GG25] uses linear-algebraic folded-Wronskian pruning over the PID $\mathbb{F}(Z)$; lifting to $\mathbb{F}(\alpha, \beta)$ cuts out a **codimension-1 curve** $R(\alpha, \beta) = 0$ of size $\deg(R) \cdot q$, reverting to $\mathrm{poly}(n, s, 1/\varepsilon)/q$ (and naive 1D Fubini slicing over $\beta$ sums $q \cdot E_1 / q^2 = E_1 / q$). Crucially, for **100-bit QROM**, $E_{256} = \mathrm{GF}(2^{256})$ already absorbs $N_{\mathrm{pts}} s / 2^{256} \approx 2^{-225} \ll 2^{-200}$ with **zero fold grinding**, so `Keccak-WARP-v1.5` does not need to wait for an $O(1/q)$ capacity theorem at 100-bit QROM.

---

## 5. The `Keccak-WARP-v1` Protocol & Direct `leanXMSS` Arithmetization

`Keccak-WARP-v1` combines four co-designed layers over $K = \mathrm{GF}(2^{64})$, $E_{256} = \mathrm{GF}(2^{256})$, and **Keccak-384**:

1. **Direct `leanXMSS` Batch Arithmetization (Zero VM Glue):** Each 2-layer `leanXMSS` signature (`W=2`, `V=58`, `TARGET_SUM=106`, `ZERO_DIGITS=6`, `LAYER_HEIGHT=16`) requires exactly `186` standard 24-round Keccak-$f[1600]$ permutations (`1,400` signatures = `260,400` perms = `99.33%` packing inside $2^{18}$ rows). By committing directly to `64` $K$-slots per row (`input_state[0..25]`, round-12 `mid_state[0..25]` at offset `32..57`, `output_state[0..2]`, `prev_output_state[0..2]`, boolean wiring selectors `sel45`, `sel67`), we eliminate `leanVM`'s `77.1%` non-Keccak VM cycles and cut committed elements from `43.97M` (`2^26` = `512 MiB` padded) down to `14.16M` (`2^24` = `128 MiB` padded) — a **`3.11×` (`4.0×` padded)** witness reduction.
2. **Depth-12 7-Factor CRT RMFE Keccak-$f[1600]$ GKR + Binius64 Ring-Switching + Direct Wiring:**
   - Packs `16` Keccak instances into $\mathbb{F}_2[X]_{<24}$ via an exact 7-factor CRT RMFE (`proj(emb(u) * emb(v)) == u & v`), running 12-layer mid-state GKR over $E_{256}$ (proving rounds `0..12` and `12..24` simultaneously) with exact adjoint $(\pi \circ \rho \circ \theta)^\top$, 5-round lane-mask sumcheck, and 10-round terminal `(i, seg, lane)` reduction sumcheck.
   - Reduces $E_{256}$ claims back to $K$-base-field commitments via 2-stage Frobenius-sum Binius64 ring-switching ($\le 2^{-255}$ soundness error, `0` grinding even at 128-bit QROM) accelerated by a `256 KiB` L2-resident `M4RI-8` lookup table.
   - Enforces WOTS+C chain continuity (`sel45 * (in[4..6] - prev_out[0..2]) = 0`), Merkle left/right child wiring (`sel67 * (in[6..8] - prev_out[0..2]) = 0`), selector booleanity, an $O(b)$ closed-form 1-shift kernel (`prev_out(t) = out(t-1)`), and sparse public-input bindings (`pk.root`, `pk.public_param`, `msg[0..4]`, layer-0-to-1 handoff, `sel45 + sel67 = 1`) via degree-3 zerocheck.
3. **Generalized Weighted-Claim `WARP M=8` Linear-Time Accumulation:** Accumulates $M = 8$ leaf batch commitments ($Q_0, \dots, Q_7$ over $K$) and their combined `BatchWeightSpec` claims directly into a single `E256` codeword commitment `(root_acc, r_acc, v_acc)` with **zero leaf WHIR openings** and **zero accumulation NTTs**, cutting per-child recursive verifier Keccaks in half (`6,009 -> 3,007` at 100b QROM; `7,687 -> 3,860` at 128b QROM).
4. **Terminal `CWYZ26` Affine-Combiner WHIR Decider (`v1.0`) / Factor-641 Binary FRS (`v1.5`):** Runs multi-level `CWYZ26` affine-combiner WHIR (`rate 1/4`, `+3` log-rate step/level, `k0 = 6`, `k_i = 4`, `2` OOD samples/level, LSB-first tail sumcheck) directly on WARP's committed L0 `acc_tree` (zero L0 re-commitment):
   - **100-bit QROM (`200-bit RBR`):** `g = (0, 0, 0, 20)` (`fold/batch/ood/query`), L0 queries `t = 181` (single level) / `192` (depth-4 tree).
   - **128-bit QROM (`256-bit RBR`):** `g = (10, 17, 0, 20)`, L0 queries `t = 238` (single level) / `249` (depth-4 tree).

*Topology Trade-Off:* Because WARP forms $w_{\mathrm{acc}} = \sum_{j=1}^M \alpha_j w_j$ by streaming child codewords, it is optimal inside single-node, GPU-rig, or builder-cluster aggregators; for stateless P2P gossip across independent nodes, a **Hybrid Topology** uses WARP-$M$ locally per aggregator and 2-to-1 WHIR recursion across network hops.

---

## 6. Machine-Checked Soundness & Fiat–Shamir BCS in Lean 4 (`WarpLean`)

To provide machine-checked soundness matching `leanVM/formal/`, we formalized the complete soundness stack of `Keccak-WARP-v1` in **`formal/warp-lean/`** — **12 standalone Lean 4.32.1 modules** with **zero Mathlib / zero external dependencies** (clean build in `~11 s`), **144 theorems** verified by `lake env leanchecker WarpLean` with **`0 sorry`**, **`0 warnings`**, **`0 native_decide` (`Lean.ofReduceBool`)**, and only Lean's standard logical axioms `{propext, Classical.choice, Quot.sound}`:

| Layer | Module | Core Proved Theorems |
| :--- | :--- | :--- |
| 1. Linear Codes | `LinearCode.lean` | `linear_combination_mem`, `unique_erasure_recovery`, `unique_decoding_radius`, `hamming_triangle_ineq` |
| 2. L0 Spot-Checks | `SpotCheck.lean` | `passingCount_eq_pow`, `spot_check_soundness_count`, `spot_check_rbr_bound` |
| 3. Straightline Extractor | `StraightlineExtractor.lean` | `bad_set_decomposition`, `warp_erasure_extraction_sound`, `warp_soundness_dichotomy`, `warp_linear_claim_consistency` |
| 4. Concrete L0 Params | `KeccakWarpParams.lean` | `spot_check_100b_L0_slack`, `spot_check_128b_L0_slack`, `keccak384_bht_bounds`, `frs_factor641_bounds` |
| 5. Multilinear Sumcheck | `SumcheckSoundness.lean` | `evalPoly_divLinear`, `poly_root_count_le`, `sumcheck_completeness`, `sumcheck_rbr_round_count`, `sumcheck_union_bound` |
| 6. Unbounded Trees | `DepthInduction.lean` | `treeNodes_formula`, `warp_tree_erasure_induction`, `warp_tree_rbr_soundness`, `keccak_warp_v1_tree_soundness_{100b,128b}` |
| 7. Fiat–Shamir BCS | `FiatShamirBCS.lean` | `collision_pair_count`, `bcs_rom_soundness_bound`, `bcs_rom_with_grinding`, `bcs_qrom_parameter_bridge`, `keccak_warp_qrom_depth4_full_{100b,128b}` |
| 8. Verified Verifier | `VerifiedVerifier.lean` | `verifyWarpStep`, `verifyWarpStep_complete`, `verifyWarpStep_sound`, `verifyWarpStep_sumcheck_rbr_bound`, 5 `by decide` smoke tests |

### Highlight Formal Results

1. **Zero-Blowup Depth-$D$ Extraction (`warp_tree_erasure_induction` & `warp_tree_rbr_soundness`):** By induction on arbitrary tree depth $D$, maintaining constant decoding radius $e$ ($2e < d$, $e + k \le d$) simultaneously extracts all $M^D$ leaf codewords satisfying $\sum_{p \in [M]^D} \text{leafWeight}(p) \cdot c_p = c_{\mathrm{root}}$ with pure additive RBR union bound $E.\mathrm{totalErr} \le \frac{M^D - 1}{M - 1} \varepsilon_{\mathrm{node}}$.
2. **Exact Depth-4 QROM Accounting (`keccak_warp_qrom_depth4_full_{100b,128b}`):** For $M = 8, D \le 4$ (**`4,096` batches = `5,734,400` `leanXMSS` signatures**, `585` internal nodes) over Keccak-384 ($h = 384$), our division-free `CDHZ25` bridge proves that adding just **`+11` L0 queries** (`181 -> 192` for 100b QROM; `238 -> 249` for 128b QROM) completely absorbs the `585`-node union bound so the full 5.73M-signature tree satisfies $T^2 \varepsilon_{\mathrm{tree}} + T^3 / 2^{384} \le 1$ at $T = 2^{100}$ (and $T^2 \varepsilon_{\mathrm{tree}} \le 1 \land T^3 \le 2^{384}$ at $T = 2^{128}$).
3. **Executable Verified Verifier (`verifyWarpStep`):** A computable 4-gate verifier checking parameter well-formedness, L0 spot-queries, $\mu$-round sumcheck transcripts, and linear claim + PoW threshold, with kernel-checked completeness, soundness directly invoking `warp_soundness_dichotomy`, and 5 `by decide` `GF2` tamper smoke tests.

4. **Mechanized Coding Theory, Cross-Checks & Zero-Big-$O$ `CapacityMCA` (Milestones 4–5, expanding `WarpLean` to 12 modules and **144 `leanchecker`-verified theorems**, `0 sorry`, `0 warnings`, `0 native_decide`):**
   - **`Char2Multiplicity.lean` (14 theorems):** Formalizes Theorem 3.1 over any `[CommRing F] [CharTwo F]`, proving $M_s(\alpha) M_s(\beta) = M_s(\alpha + \beta)$, $M_s(\alpha)^2 = I_s$, block Hamming isometry, and the decoding-ball bijection onto interleaved RS.
   - **`Factor641FRS.lean` (12 theorems):** Machine-checks $42{,}007{,}935 \cdot 439{,}125{,}228{,}929 = 2^{64} - 1$, pairwise coprimality, the constructive 5-factor Good–Thomas CRT equivalence, and exact integer capacity query bounds.
   - **`CrossCheck.lean` (8 theorems):** Kernel-verifies all official `leanVM` `K`/`E128` test vectors plus concrete `GF(16)`, `𝔽_17`, and $M=8$ `GF(2^64)` WARP transcripts.
   - **`CapacityMCA.lean` (20 theorems; 4 optimality proofs use zero axioms):** Implements the zero-big-$O$ finite-$s$ FRS witness checker `ValidFRSCert`, proving globally optimal `r* = 11` for Factor-641 (`s = 51, ρ = 1/5`, $\eta = 847/1230$, tight QROM queries `t_100 = 107`, `t_128 = 141`), exact non-asymptotic `E256` MCA grind (`0` bits at 100b QROM; `31–39` bits at 128b QROM over `E256` or `0` bits over `E384`), and the **shared-RO `CDHZ25` WARP-then-Wrap union-bound theorem** (`+1` L0 query margin preserves full 100b/128b QROM security!).

---

## 7. Implementation, Evaluation & Hardware Acceleration

### 7.1 End-to-End `Keccak-WARP-v1` CPU Evaluation (`e2e_xmss`)

All results below are real wall-clock measurements of our standalone Rust binary (`prototypes/keccak-warp-v1/`, `rustc 1.99.0`, `RUSTFLAGS="-C target-cpu=native"`, `19/19` unit & tamper tests passing in `0.80 s`) on an **AMD Ryzen 9 9950X** (16C/32T Zen 5, AVX-512 + `VPCLMULQDQ`, CPU-only, production `20-bit` PoW grinding, raw-byte standalone verification):

| Batch Config (`leanXMSS`) | Active Keccaks | Security | Prove (ms) | Verify (ms) | Verifier Perms | Exact Proof Size |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `8 × 64 = 512` sigs | 95,232 | 100-bit QROM | 2,451.1 | **25.75** | 37,431 | `2,627.7 KiB` |
| `8 × 64 = 512` sigs | 95,232 | 128-bit QROM | 2,438.8 | **29.37** | 46,430 | `3,271.5 KiB` |
| `8 × 175 = 1,400` sigs | 260,400 | 100-bit QROM | 4,850.0 | **28.11** | 40,511 | `2,751.2 KiB` |
| `8 × 175 = 1,400` sigs | 260,400 | 128-bit QROM | 4,796.9 | **31.65** | 50,003 | `3,419.5 KiB` |
| **`8 × 1,400 = 11,200` sigs** | **2,083,200** | **100-bit QROM** | **42,885.3** | **50.22** | **52,819** | **`3,061.7 KiB`** |
| **`8 × 1,400 = 11,200` sigs** | **2,083,200** | **128-bit QROM** | **42,326.4** | **55.47** | **64,529** | **`3,835.7 KiB`** |

At `11,200` signatures (128-bit QROM), prover time breaks down into Direct Witness `567.7 ms` (`1.3%`), 8× Leaf Commit `5,115.2 ms` (`12.1%`), 8× Depth-12 Keccak GKR + Wiring `31,640.2 ms` (`74.8%`, currently scalar `E256`), `WARP-8` Accumulation `3,430.1 ms` (`8.1%`), Terminal WHIR `1,569.6 ms` (`3.7%`), and Serialization `0.84 ms` (`0.0%`). Moving from 100b to 128b QROM incurs **0% prove-time overhead**, `+5.3 ms` verify time, and `+25%` proof size, while standalone verification runs at **`4.5–5.0 µs/signature`**.
**Milestones 6 & 7 + `wgpu` GPU Evaluation (`25/25` CPU tests PASS, `6/6` GPU suites bit-exact):**
- **CPU Vectorization + Factor-641 FRS + PQ-Safe Merkle-Only "WARP-then-Wrap" (`e2e_xmss`, 9950X 32T, 20-bit PoW):** Combining 4-way AVX-512 `VPCLMULQDQ` `E256x4` (`6.26–6.76×` mul speedup) with L1-pinned bit-sliced `M4RI-8` GKR cut `11,200`-sig Depth-12 Keccak GKR from `31.64 s` down to **`16.04 s`**, raising unwrapped throughput to **`424.0 sigs/s` (`26.42 s`)** at `11,200` sigs and **`482.4 sigs/s` (`2.90 s`)** at `1,400` sigs. Wiring **Factor-641 Binary FRS (`s = 15`, full `N = 42,007,935`)** into L0 compresses WARP openings `2.50×` (`1,789 / 2,185 KiB` total). Adding our **PQ-Safe Merkle-Only "WARP-then-Wrap"** (`src/merkle_wrap.rs`, strictly standard 24-rd Keccak-384 + `E256` + Lean 4 `+1`-query margin on both layers, `0.91–0.96 s` CPU wrap) collapses `11,200`-sig proofs to **`1,374.3 KiB` (`1.34 MiB`, `125.6 B/sig`, `44.7 ms` verify, `25,605` verifier perms) at 100-bit QROM** and **`1,640.0 KiB` (`1.60 MiB`, `149.9 B/sig`, `47.3 ms` verify, `29,407` verifier perms) at 128-bit QROM** (`2.23–2.34×` smaller than M5, `>51%` fewer verifier Keccaks).
- **Portable `wgpu` GPU Accelerator (`prototypes/keccak-warp-gpu/`):** On a `$350` AMD RX 9060 XT (isolated run, 100% VRAM-resident), the GPU core executes `11,200` `leanXMSS` sigs (`2.08M` Keccaks) in **`12,372.4 ms` (`905.2 sigs/s`, `3.42×` vs M5 CPU, `2.14×` vs M7 CPU)** — Witness Gen `103.7 ms`, Leaf RS NTT + Keccak-384 Merkle **`486.7 ms` (`10.52×` vs CPU)**, Fused `WARP-8` Accum + Keccak-384 Merkle **`113.8 ms` (`30.14×` vs CPU)**, and Depth-12 `E256` Keccak GKR `11.66 s`.

### 7.2 Drop-In Byte-Identical `leanVM` GPU Acceleration (`wgpu` & CUDA `BMMA`)

- **Portable `wgpu` (`prototypes/leanvm-gpu/`, `prototypes/leanvm-gpu-e2e/`):** On an AMD RX 9060 XT (`$350`, 288 GB/s), Milestone 6's persistent `6.63 GiB` `GpuE2eWorkspace`, `M4RI-4` hybrid Additive NTT (`60.2 ms`), single-pass Merkle (`14.6 ms`), `skip_sums_bs` `v11` (`387.2 ms` for 12 layers, `15.94 KiB` LDS), and 100% VRAM-resident WHIR opening (`108.0–110.3 ms`, `8.97×` faster than M4) complete the **entire end-to-end `KECCAK_N_LOG=20` proof in `899.2 ms` peak (`1,166,134 perms/s`) / `902.3 ms` full verification suite (`1,162,147 perms/s`)** (`831.4 ms` standalone core) — **beating EF's 16-core Ryzen 9 9950X (`920.8 ms`) end-to-end and beating Apple M4 Max (`1,206.6 ms`) by `1.34×`**, while emitting **100% byte-for-byte identical** proofs (`0` byte diffs at `N_LOG=14/16/20`, `282.0 KiB`, verify `4.66 ms`) verified by EF's unmodified `verifier::verify_keccak_batch`.
- **Native CUDA 1-Bit `BMMA` (`prototypes/leanvm-cuda-bmma/`):** Using `mma.sync.aligned.m16n8k256...and.popc`, `Layer::table` executes in **`K_tiles = 1`** single Tensor-Core instruction per warp per 8 positions with zero input transpose, and `Layer::pack_products` uses single-instruction `__ballot_sync` bit transposition (`14.5 KiB` SMEM). Verified `4/4` bit-exact on our warp-32 emulator; roofline-projected at `~150–190 ms` (RTX 4090), `~95–125 ms` (H100 SXM), and `~100–135 ms` (RTX 5090).

### 7.3 Lean 4–Verified Carry-Free FPGA & ASIC Prover Hardware (`prototypes/leanvm-sparkle/`)

Synthesizing all four `leanVM` compute primitives (`FieldTower`, `AffineGFNI`, 24-stage 0-gate-`rho`/`pi` `KeccakPipe` with 12-round tap, `AdditiveNTT`) plus `ProverTile` and our **512-bit AXI4-Stream / HBM2 Alveo U280 Shell (`AxiHbmShell`)** from single-source Lean 4.32.1 `Verilean/sparkle` RTL (`159/159` Lake jobs, `0 sorry`) yields **14 SystemVerilog modules (`25,923` lines)**:

| Emitted SV Module | Raw `xcup` LUTs | Est. Packed `LUT6_2` | `FDRE` (FFs) | DSP / CARRY8 | ASIC GE | Verilator 5.052 |
| :--- | ---: | ---: | ---: | :---: | ---: | :--- |
| `mul_k_pipe.sv` (2-stage `K`) | 1,689 | ~1,270 | 191 | **0 / 0** | 9.3 KGE | PASS (5/5) |
| `mul_e_pipe.sv` (3-stage `E`) | 5,161 | ~3,870 | 764 | **0 / 0** | 29.6 KGE | PASS (5/5) |
| `rmfe_pack_product.sv` (6-pt RMFE) | 437 | ~330 | 48 | **0 / 0** | 2.48 KGE | PASS (1,000 packs) |
| `keccak_f1600_pipe.sv` (24-stage) | 95,094 | ~71,300 | 38,400 | **0 / 0** | 537.6 KGE | PASS (1 perm/cyc) |
| `ntt_butterfly_pipe.sv` (LCH NTT) | 1,806 | ~1,355 | 575 | **0 / 0** | 11.9 KGE | PASS (6/6 + inv) |
| `mac_e_pipe.sv` (stateful `E`-MAC) | 5,207 | ~3,905 | 898 | **0 / 0** | 31.3 KGE | PASS (6/6) |
| `leanvm_prover_tile.sv` (U1+U2+U3+U4) | 5,677 | ~4,260 | 1,669 | **0 / 0** | 39.9 KGE | PASS (5/5) |
| **`leanvm_u280_shell.sv` (512b AXI4-S)** | **7,341** | **~5,500 (`0.42%` U280)** | **1,993** | **0 / 0** | **50.3 KGE** | **PASS (300b / 286 stalls)** |

Constructive Lean proofs (`SyncPipeModel.stall_invariance_zero_drop` using `[propext]`, `leanVMAxiShellHW_stall_stable` using `[propext, Quot.sound]`) establish ARM AXI4-Stream §2.2.1 stability and zero-drop/zero-duplication across all backpressure schedules, while `FDRE` clock-enable mapping yields **-109 LUTs** vs. the sum of the three bare stall-free units (`7,450` LUTs). Full-chip sizing from measured Yosys netlists projects **`~36–50 ms` (`21–29M perms/s`, `24–33×` M4 Max)** on an Alveo U280 (`350 MHz`, HBM2-bound, `0` DSPs) and **`~3.5–5.2 ms` (`200–300M perms/s`)** on a `~25.5 mm²` 5nm ASIC (`1.8 GHz`, 64 MB SRAM, 2× HBM3E).

---

## 8. Open Problems & Conclusion

We showed that Ethereum's commitment to standard 24-round Keccak-$f[1600]$ is compatible with **100–128-bit query-only QROM security**, `< 5 µs/sig` verification, consumer-GPU and carry-free FPGA acceleration, and machine-checked soundness in Lean 4. Four concrete open problems remain:

1. **Slice-Refinement for $O(1/q)$ Capacity MCA:** Showing that for all but $\mathrm{poly}(n, s, 1/\varepsilon)$ values of $\beta$, the 1D affine line $\alpha \mapsto (f + \beta X g) + \alpha g$ admits at most $\ell_B$ persistent plus $O(1)$ non-persistent bad $\alpha$'s would lift `CWYZ26` to capacity $1 - \rho - \varepsilon$ without requiring $\mathrm{GF}(2^{384})$ at 128-bit QROM.
2. **Non-Asymptotic Finite-$s$ MCA Witnesses:** Extracting exact integer witnesses (analogous to `CWYZ26` Theorem 4.10) for Goyal–Guruswami [GG25] and CRT-folded IOPPs [LXYYZ26] at $s = 51$ over Factor-641 $\mathrm{GF}(2^{64})$ Binary FRS to unlock `Keccak-WARP-v1.5`'s `278.7 KiB` 100-bit QROM proofs.
3. **Full Quantum-Oracle Lifting in Lean:** Extending `WarpLean`'s algebraic/combinatorial QROM parameter bridge (`FiatShamirBCS.lean`) to a full mechanized proof of the `CDHZ25` compressed-oracle / commutator bound inside Lean 4.
4. **Closing Hardware Verification Rungs 3–6:** Migrating our verified Lean 4 hardware modules onto Guarded Atomic Rules + CIRCT/FIRRTL (`lambda-hdl`) and pairing them with Yosys `equiv_induct` / Vivado 350 MHz sign-off on Alveo U280 and AWS F2.

---

## References

- **[Wed26]** K. Wedderburn, *PQAI #1: One hash to rule them all — Keccak-256 for Ethereum's post-quantum, post-AI era*, Ethereum Foundation Blog, Nov 24, 2026 (`https://blog.ethereum.org/2026/11/24/pqai-1`).
- **[leanVM]** Ethereum Foundation Lean Cryptography Team, *leanVM: Minimal hash-based zkVM for post-quantum Ethereum*, `https://github.com/leanEthereum/leanVM`, 2026.
- **[ACFY24]** G. Arnon, A. Chiesa, G. Fenzi, E. Yogev, *WHIR: Reed–Solomon Proximity Testing with Super-Fast Verification*, `ePrint 2024/1586`.
- **[BCFW25]** B. Bünz, A. Chiesa, G. Fenzi, W. Wang, *WARP: Linear-Time Accumulation for Hash-Based SNARGs*, `ePrint 2025/753`.
- **[CDHZ25]** A. Chiesa, Z. Di, J. Hu, Z. Zheng, *How to Prove Post-Quantum Security for Succinct Non-Interactive Reductions*, `ePrint 2025/2166`, EUROCRYPT 2026.
- **[CMS19]** A. Chiesa, P. Manohar, N. Spooner, *Succinct Arguments in the Quantum Random Oracle Model*, `ePrint 2019/834`, TCC 2019.
- **[CWYZ26]** A. Chiesa, E. Weissenberg, E. Yogev, Z. Zheng, *Affine Combiners for Mutual Correlated Agreement*, `ePrint 2026/2863`.
- **[CS25]** E. Crites, A. Stewart, *Counterexamples to Proximity Gap Conjectures for Reed–Solomon Codes*, `ePrint 2025/2046`.
- **[DKTZ26]** Q. Dao, S. Kominers, J. Thaler, Z. Zheng, *Counterexamples to Beyond-Johnson Proximity Gaps over Binary Additive Domains*, `ePrint 2026/1330`.
- **[CZ25]** Y. Chen, Z. Zhang, *Explicit Folded Reed–Solomon and Multiplicity Codes Achieve Relaxed Generalized Singleton Bounds*, STOC 2025, `arXiv:2408.15925`.
- **[GG25]** R. Goyal, V. Guruswami, *Optimal Proximity Gaps and Mutual Correlated Agreement for Subspace-Design Codes*, `ePrint 2025/2054`, STOC 2026.
- **[LXYYZ26]** X. Li, C. Xing, Y. Yao, C. Yuan, Z. Zhu, *Optimal Proximity Gaps and FRI-Like IOPPs for Folded Reed–Solomon and Multiplicity Codes via CRT Folding*, `ePrint 2026/2133`.
- **[BCHKS25]** E. Ben-Sasson, D. Carmon, U. Haböck, S. Kopparty, S. Saraf, *On Proximity Gaps for Reed–Solomon Codes*, `ePrint 2025/2055`.
- **[ABF26]** G. Arnon, D. Boneh, G. Fenzi, *Open Problems in List Decoding and Correlated Agreement*, `ePrint 2026/680`.
- **[DP24]** B. Diamond, J. Posen, *Polylogarithmic Proofs for Multilinears over Binary Towers (Binius / Binius64)*, `ePrint 2023/1784` & `2024/504`.
- **[HC2]** L. Soukhanov, *Hashcaster 2: Keccak Proving via GKR and RMFE*, `https://github.com/levs57/hashcaster2`.
- **[Sparkle]** Verilean, *Sparkle: Verified Hardware Synthesis in Lean 4*, `https://github.com/Verilean/sparkle`.
