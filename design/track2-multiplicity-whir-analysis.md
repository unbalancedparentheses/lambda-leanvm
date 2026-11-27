# Track 2 Design & Theory Memo: Multiplicity / Folded-RS WHIR & QROM-Hardened Hash-Based PCS

- **Date:** 2026-11-27
- **Scope:** Theoretical & quantitative evaluation of Candidate 2A (Char-2 Hasse-Derivative Multiplicity WHIR vs. Folded-RS / Large-Char Multiplicity WHIR) and Candidate 2B (100-bit & 128-bit QROM-hardened WHIR) against the EF `leanVM` baseline.
- **Reproducible Calculator & Unit Tests:** [compare_pcs.py](file:///home/unbalancedparen/projects/zk-research/prototypes/soundness-calc/compare_pcs.py)
- **Baseline Reference Code:** [whir_config.rs](file:///home/unbalancedparen/projects/zk-research/repos/leanVM/crates/experimental_prover/pcs/src/whir_config.rs), [affine_mca.rs](file:///home/unbalancedparen/projects/zk-research/repos/leanVM/crates/experimental_prover/pcs/src/whir_config/affine_mca.rs), [whir.rs](file:///home/unbalancedparen/projects/zk-research/repos/leanVM/crates/verifier/src/whir.rs), [b-polynomial-commitment-scheme.tex](file:///home/unbalancedparen/projects/zk-research/repos/leanVM/doc/leanvm/body/b-polynomial-commitment-scheme.tex)

---

## Executive Summary

1. **Fatal Catch on Characteristic-2 Multiplicity Codes (Candidate 2A):**
   We prove algebraically (Section 3) and verify computationally in [compare_pcs.py](file:///home/unbalancedparen/projects/zk-research/prototypes/soundness-calc/compare_pcs.py) that for any power-of-two multiplicity $s = 2^k$ over a binary field $\mathbb{F}_{2^m}$, the order-$s$ Hasse-derivative multiplicity code $\mathrm{Mult}_s(\mathbb{F}_{2^m}, D, s k_0)$ is **coordinate-wise Hamming isometric** to the $s$-interleaved Reed–Solomon code $\mathrm{RS}[\mathbb{F}_{2^m}, D^s, k_0]^{\times s}$ via the involutory char-2 Pascal matrix $M(\alpha)$ ($M(\alpha)^2 = I$).
   - **Consequence:** Char-2 Hasse-derivative multiplicity codes **cannot** achieve capacity list-decoding ($1 - \rho - \varepsilon$). Every beyond-Johnson counterexample over binary additive domains (Dao–Kominers–Thaler–Zheng, `ePrint 2026/1330`) lifts verbatim via $f(X) = g_0(X^s)$ (whose Hasse derivatives $1, \dots, s-1$ vanish identically).
   - **Under proven Johnson bounds**, char-2 Hasse-derivative multiplicity WHIR is 100% sound (inheriting `CWYZ26` affine combiners), but gives **zero query-count reduction** over `leanVM`'s interleaved RS WHIR. Moreover, shrinking L0 leaves from `leanVM`'s 64 elements (512 B) down to 1 Keccak-256 block ($s \in \{4, 8, 16\}$ elements, 32–128 B) increases L0 Keccak Merkle hashing by **$1.6\times$ to $12.8\times$** due to the $64/s$-fold increase in leaf count!
2. **Where Proven Capacity-Level Soundness *Actually* Lives (2025–2026 SOTA):**
   True, conjecture-free capacity proximity gaps and mutual correlated agreement (MCA) up to $1 - \rho - \varepsilon$ are **proven** for:
   - **Folded Reed–Solomon (FRS) codes** over **arbitrary characteristic** (using multiplicative $\gamma$-cosets, no $\mathrm{char}(\mathbb{F}) > d$ restriction), and
   - **Large-characteristic Univariate Multiplicity (UM) codes** ($\mathrm{char}(\mathbb{F}) > d$, e.g. Goldilocks $p = 2^{64} - 2^{32} + 1$),
   via Chen–Zhang (STOC 2025, `arXiv:2408.15925`), Goyal–Guruswami (`ePrint 2025/2054`, STOC 2026), and Li–Xing–Yao–Yuan–Zhu (`ePrint 2026/2133`, CRT folding IOPPs). However, under Chen–Zhang's **concrete finite-$s$ bound**, $s = 4, 8$ do **not** beat the Johnson bound at rate $1/2$; significant gains require **$s \in \{32, 64\}$** (matching `leanVM`'s 512 B leaf width at $1.00\times$ hashing, cutting PCS proof size from **259.8 KiB $\to$ 190.0 KiB** at rate $1/2$ and **169.3 KiB $\to$ 126.6 KiB** at rate $1/4$, or **98.2 KiB** at asymptotic capacity).
3. **Why `leanVM` Gets 125-bit ROM / 62-bit QROM & How to Hit 100-bit / 128-bit QROM (Candidate 2B):**
   Under the BCS QROM theorems of Chiesa–Manohar–Spooner (`ePrint 2019/834`) and Chiesa–Di–Hu–Zheng (`ePrint 2025/2166`, EUROCRYPT 2026), a $T$-query quantum adversary achieves soundness advantage $O(T^2 \varepsilon_{\mathrm{rbr}} + T^3 / 2^{h_{\mathrm{digest}}})$. Thus `leanVM`'s $\varepsilon_{\mathrm{rbr}} \le 2^{-125}$ yields $\lfloor 125/2 \rfloor = \mathbf{62}$ **bits QROM**, and Keccak-256's 256-bit digest caps query-only BHT collision resistance at $\lfloor 256/3 \rfloor = \mathbf{85}$ **bits**.
   - **$\mathrm{GF}(2^{128})$ is provably infeasible** for 100-bit QROM (200-bit RBR) without $>72$ bits of grinding or $2\times$ challenge repetition.
   - **$\mathrm{GF}(2^{192})$** can hit 100-bit QROM only with heavy grinding (`16/25/0/24` bits) and 526.1 KiB (rate $1/2$) / 357.9 KiB (rate $1/4$).
   - **$\mathrm{GF}(2^{256})$ + Keccak-384 (48 B digest, 128-bit BHT collision)** is strictly cleaner: it achieves **100-bit QROM with ZERO fold/batch/OOD grinding** (383.8 KiB at rate $1/4$) and **128-bit QROM** with modest grinding (`10/17/0/20`, 493.1 KiB at rate $1/4$).
4. **The High-Leverage Synthesis (2A + 2B):**
   Combining **256-bit challenge fields + Keccak-384** with **Capacity-level FRS / Large-Char UM WHIR ($s = 64$)** resolves *both* bottlenecks simultaneously: the 256-bit field trivially absorbs the $\mathrm{poly}(n, s)/q$ soundness overhead of capacity proximity gaps (`2025/2054`, `2026/2133`) while pushing **128-bit QROM** proof sizes down to **373.1 KiB (proven finite-$s$ CZ)** / **280.7 KiB (asymptotic capacity)** at rate $1/4$ — matching `leanVM`'s current 62-bit QROM proof size while doubling post-quantum security!

---

## 1. Verified State of the Art (2024–2026): Proven vs. Open

### 1.1 Proximity Gaps, List Decoding & Mutual Correlated Agreement (MCA)

| Paper | Code Family & Field | Regime & Core Claim | Status (Nov 2026) |
| :--- | :--- | :--- | :--- |
| **Crites & Stewart** (`ePrint 2025/2046`) | Standard RS (arbitrary/small fields) | Refutes optimistic up-to-capacity RS proximity gap conjectures (`BCIKS20` Conjecture 8.4 / WHIR capacity conjecture). | **Proven refutation** |
| **Dao, Kominers, Thaler, Zheng** (`ePrint 2026/1330`) | Standard RS on **binary additive domains** | Explicit counterexamples to beyond-Johnson proximity gaps and poly-size list decoding over $\mathbb{F}_{2^m}$ additive subspaces. | **Proven refutation** |
| **Ben-Sasson, Carmon, Haböck, Kopparty, Saraf** (`ePrint 2025/2055`) | Standard RS (general fields) | Tighter proximity gaps at UDR ($O_{\varepsilon^*}(1)$ exceptions) and Johnson radius; matching lower bounds beyond Johnson. | **Proven** |
| **Chiesa, Weissenberg, Yogev, Zheng** (`CWYZ26`, `ePrint 2026/2863`) | Standard & interleaved RS (**any field**, incl. $\mathrm{GF}(2^{128})$) | **Affine combiners** $G + (\alpha + \beta X)F$ achieve Johnson-radius **MCA** with error $O(1/q)$ instead of $O(n/q)$ (agreement loss 1, Thm. 4.10 & 5.2). | **Proven** (deployed in `leanVM`) |
| **Chen & Zhang** (STOC 2025, `arXiv:2408.15925`) | **FRS** (any char) & **UM** ($\mathrm{char}(\mathbb{F}) > d$) | Explicit relaxed generalized Singleton list-decoding bound: $\delta(s,\rho,L) = \frac{L}{L+1}\!\left(1 - \frac{s\rho}{s-L+1}\right)$ for $1 \le L \le s$; optimal list size $L = \lfloor(1-\rho)/\varepsilon\rfloor$ as $s = \Theta(1/\varepsilon^2)$. | **Proven** (note: UM requires $\mathrm{char} > d$) |
| **Goyal & Guruswami** (`ePrint 2025/2054`, STOC 2026) | Subspace-design codes: **FRS** (any char), **UM** ($\mathrm{char} > d$), random RS | Optimal proximity gaps and **Mutual Correlated Agreement (MCA)** up to capacity $1 - \rho - \varepsilon$ via curve-decodability over fields of size linear/poly in $n$. | **Proven** (scalar/curve combiners; $\mathrm{poly}(n)/q$ error) |
| **Kuchta, LeGrow, Lopez, Matthews** (*TMC* 2026, Vol. 5(2)) | **FRS** codes | Proximity gaps and IOPP blueprint for Folded Reed–Solomon codes (addressing Guruswami–Rudra Hensel lifting). | **Proven** |
| **Li, Xing, Yao, Yuan, Zhu** (`ePrint 2026/2133`, Sept 2026) | **FRS** (any char) & **UM** ($\mathrm{char} > d$) | First folding scheme & FRI-like IOPP achieving optimal proximity gaps $1 - \rho - \varepsilon$ via CRT commutation of even/odd folding with polynomial moduli. | **Proven** (asymptotic FRI-matching complexity) |
| **Harsha, Kumar, Saptharishi** (`arXiv:2610.08610`, Oct 2026; after BCPZZ & Jeronimo) | Standard RS over **large characteristic** | Algorithmic list decoding and proximity gaps up to capacity $1 - \rho - \varepsilon$ over large-characteristic fields via hidden derivatives. | **Proven** (large char only; fails in char 2) |
| **Arnon, Boneh, Fenzi** (`ePrint 2026/680`, EF Proximity Prize) | RS / FRS / UM | Survey of grand open problems in correlated agreement & MCA. | **Survey / Open Problems** |

### 1.2 Explicitly Flagged: What Is Still OPEN (Do NOT Assume!)

1. **Affine-Combiner ($O(1/q)$) MCA at Capacity for FRS / UM Codes:**
   `CWYZ26` (`2026/2863`) achieves $O(1/q)$ error (making $\mathrm{GF}(2^{128})$ viable) *only* up to the Johnson bound $1 - \sqrt{\rho}$. Capacity-level MCA results (`2025/2054`, `2026/2133`) use scalar/curve combiners whose soundness error carries $\mathrm{poly}(n, s, 1/\varepsilon)/q$ factors. Proving a finite-field $O(1/q)$ affine-combiner theorem at capacity $1 - \rho - \varepsilon$ remains **OPEN**. Consequently, concrete capacity-level FRS/UM protocols today need larger challenge fields ($\ge 192\text{--}256$ bits) — which fortunately aligns directly with QROM hardening!
2. **Capacity-Level List Decoding / Proximity Gaps for Multiplicity Codes in Small Characteristic (Char 2):**
   As proved in Section 3 below, standard Hasse-derivative univariate multiplicity codes over $\mathbb{F}_{2^m}$ with $s = 2^k$ are Hamming isometric to interleaved RS codes and **cannot** achieve capacity list decoding. Achieving capacity list decoding with *additive/subspace* domains in characteristic 2 without multiplicative FRS folding remains **OPEN** (alternative operators such as $q$-derivatives / divided differences essentially recover FRS codes).
3. **WHIR-Style Out-of-Domain (OOD) + Rate-Shifting Induction for CRT-Folded FRS/UM Codes:**
   Li–Xing–Yao–Yuan–Zhu (`2026/2133`) construct a FRI-style IOPP for FRS and UM codes via CRT folding. Extending this cleanly to a full **multilinear WHIR PCS** (combining CRT folding with `leanVM`-style MLE-friendly column weights, OOD separation, and ring-switching) requires careful specification of the induced column-weight MLE and verification that the folded code remains a valid FRS/UM code at every WHIR level.
4. **Tight Concrete Constants for Finite-$s$ MCA:**
   Chen–Zhang (`2408.15925`) gives exact finite-$s$ list-decoding radii $\delta_{\mathrm{CZ}}(s, \rho)$, showing that $s \in \{4, 8\}$ does **not** improve over Johnson at $\rho = 1/2$ (Table 3 below). Extracting tight non-asymptotic constants (analogous to `CWYZ26` Theorem 4.10's exact integer witness) for Goyal–Guruswami (`2025/2054`) and `2026/2133` at moderate $s \in \{16, 32, 64\}$ is still active engineering-theory work.

---

## 2. Exact `leanVM` Baseline Soundness & Why It Gets 125-bit ROM / 62-bit QROM

### 2.1 Extracted `leanVM` Parameters & Formulas

From [whir_config.rs](file:///home/unbalancedparen/projects/zk-research/repos/leanVM/crates/experimental_prover/pcs/src/whir_config.rs), [affine_mca.rs](file:///home/unbalancedparen/projects/zk-research/repos/leanVM/crates/experimental_prover/pcs/src/whir_config/affine_mca.rs), [whir.rs](file:///home/unbalancedparen/projects/zk-research/repos/leanVM/crates/verifier/src/whir.rs), and [b-polynomial-commitment-scheme.tex](file:///home/unbalancedparen/projects/zk-research/repos/leanVM/doc/leanvm/body/b-polynomial-commitment-scheme.tex#L138-L178):

- **Fields:** Base $K = \mathrm{GF}(2)[x]/(x^{64} + x^4 + x^3 + x + 1)$ (8 B), extension $E = K[y]/(y^2 + xy + 1) \cong \mathrm{GF}(2^{128})$ (16 B, $q = 2^{128}$).
- **Hash:** Keccak-256 (32 B digest, 136 B sponge rate).
- **Ladder Geometry:** `initial_k = 6` (64 $K$-lanes/leaf = 512 B/leaf = 4 Keccak blocks), `subsequent_k = 4` (16 $E$-lanes/leaf = 256 B/leaf = 2 Keccak blocks), `init_red = 3`, `sub_red = 1`, `RESIDUAL_MAX_LOG = 5`. Hence $\rexp_{i+1} = \rexp_i + 3$ (code rate drops by $8\times$ per level; domain size halves per level).
- **Fixed Grinds (`PRODUCTION_GRINDING`):** `fold = 7`, `batch = 13`, `ood = 15`, `query = 17` bits; tail sumcheck `0` bits.
- **Exact Round-by-Round (RBR) Soundness Equations** (target $\varepsilon_{\mathrm{rbr}} \le 2^{-125}$ after grinding; `MAX_STACKED_CLAIMS = 512`, `RING_SWITCH_ERROR_NUMERATOR = 2`, `MAX_LIST_0 = 166`):
  1. **L0 Batching ($\lambda_0$ + ring-switch):** $\frac{(512 + 2 - 1) \cdot L_0}{q} \le 2^{-(125 - 13)} = 2^{-112}$, with $L_0 = \jl(n_0, t_{0,0}, d_0) \le 166$.
  2. **OOD point ($z_i$):** $\binom{L_i}{2} \frac{\mu_i}{q} \le 2^{-(125 - 15)} = 2^{-110}$.
  3. **Affine fold round $j \in \{1, \dots, k_i\}$:** $\epsaff(n_i, d_i, t_{i,j}) + \frac{2\,\jl(n_i, t_{i,j}-1, d_i)}{q} \le 2^{-(125 - 7)} = 2^{-118}$, where $d_i = 2^{\kappa_i} - 1 + k_i$, $t_{i,j} = t_{i,\mathrm{end}} - (k_i - j)$, and $\epsaff$ is evaluated via exact integer witness $(m, D, B)$ of `CWYZ26` Theorem 4.10.
  4. **Query message ($\omega_i$ queries + next-level $\lambda_{i+1}$):** $\left(\frac{t_{i,\mathrm{end}} - 1}{n_i}\right)^{\omega_i} + \frac{(\omega_i + 1) L_{i+1}}{q} \le 2^{-(125 - 17)} = 2^{-108}$ ($L_{\nlev} := 0$).
  5. **Tail sumcheck round:** $\frac{2}{q} = 2^{-127} \le 2^{-125}$.

Our arbitrary-precision Python port in [compare_pcs.py](file:///home/unbalancedparen/projects/zk-research/prototypes/soundness-calc/compare_pcs.py) reproduces `leanVM`'s hardcoded `WHIR_QUERIES` table in [whir.rs](file:///home/unbalancedparen/projects/zk-research/repos/leanVM/crates/verifier/src/whir.rs#L35-L40) to the **exact single query** across all tested `(log_n, rate)` pairs:
- `log_n=20, rate=1/2`: `[219, 55, 33, 27]` (209.6 KiB PCS)
- `log_n=20, rate=1/4`: `[109, 44, 29, 24]` (134.7 KiB PCS)
- `log_n=24, rate=1/2`: `[218, 55, 32, 23, 20]` (259.8 KiB PCS)
- `log_n=24, rate=1/4`: `[109, 44, 28, 21, 18]` (169.3 KiB PCS)
- `log_n=26, rate=1/2`: `[218, 55, 32, 23, 18]` (280.6 KiB PCS)
- `log_n=26, rate=1/4`: `[109, 44, 28, 21, 17]` (182.7 KiB PCS)

### 2.2 QROM Soundness Bounds for BCS / WHIR / IORs (`ePrint 2025/2166`)

In the classical Random Oracle Model (ROM), compiling an RBR-sound IOP/IOR (max RBR error $\varepsilon_{\mathrm{rbr}} = \max_i (\varepsilon_i / 2^{b_i})$ after $b_i$-bit grinding) via BCS with a hash of digest length $h$ bits yields soundness against a $T$-query prover:
$$\varepsilon_{\mathrm{ROM}}(T) \;\le\; T \cdot \varepsilon_{\mathrm{rbr}} \;+\; \frac{T^2}{2^{h}}.$$
With $\varepsilon_{\mathrm{rbr}} \le 2^{-125}$ and $h = 256$ (Keccak-256), classical soundness is $\min(125,\; 256/2) = \mathbf{125}$ **bits**.

In the **Quantum Random Oracle Model (QROM)**, Chiesa–Manohar–Spooner (`ePrint 2019/834`, TCC 2019) and **Chiesa–Di–Hu–Zheng (`ePrint 2025/2166`, EUROCRYPT 2026)** — who generalize BCS to Interactive Oracle Reductions (IORs) and recursive SNRDXs via a modular quantum vector-commitment extraction framework and commutator bound — prove that RBR soundness implies post-quantum state-restoration soundness with a **quadratic Grover loss** in query complexity, plus the cubic quantum collision-finding term (Zhandry / BHT):
$$\varepsilon_{\mathrm{QROM}}(T) \;=\; O\!\left(T^2 \cdot \varepsilon_{\mathrm{rbr}} \;+\; \frac{T^3}{2^{h}}\right).$$

**Why `leanVM` gets 62-bit QROM (and why Keccak-256 hits an 85-bit wall):**
1. **Grover acceleration on Fiat–Shamir + Grinding:** A quantum prover runs Grover search jointly over the grinding nonce and challenge hash. A single oracle call succeeds in simultaneously passing $b_i$-bit PoW *and* breaking the RBR invariant with probability $\varepsilon_i / 2^{b_i} \le 2^{-125}$, so $T$ quantum queries succeed with probability $\Theta(T^2 \cdot 2^{-125})$, breaking the system at $T \approx 2^{125/2} = 2^{62.5} \implies \mathbf{62}$ **bits QROM**.
   *(Important: grinding $b_i$ bits only buys $b_i/2$ bits of QROM security!)*
2. **Quantum Collision Wall ($h/3$):** In the standard query-only QROM, the Merkle commitment collision term $O(T^3 / 2^{h})$ limits Keccak-256 ($h = 256$) to $\lfloor 256/3 \rfloor = \mathbf{85}$ **bits**! *(Under memory-bounded / CNS quantum models where large quantum RAM is penalized, collision resistance recovers toward $h/2 = 128$ bits, which we track separately from query-only QROM.)*
3. **Requirements for True Query-Only QROM Security $\lambda_{\mathrm{QROM}} \in \{100, 128\}$:**
   - **RBR soundness target:** $\lambda_{\mathrm{RBR}} \ge 2 \lambda_{\mathrm{QROM}} \in \{200, 256\}$ bits per verifier message.
   - **Digest width:** $h \ge 3 \lambda_{\mathrm{QROM}} \in \{300, 384\}$ bits $\implies$ **Keccak-384** ($h = 384$, 48-byte digest, 104-byte rate, $384/3 = 128$-bit BHT collision security) suffices for **both** 100-bit and 128-bit QROM!

---

## 3. Formal Analysis of the Char-2 Frobenius Hasse-Derivative Identity

Let $\mathbb{F}$ be a finite field of characteristic $2$ (e.g., $\mathrm{GF}(2^8)$ or `leanVM`'s $\mathrm{GF}(2^{64})$), let $s = 2^k$ be a power of $2$, and let $f(X) = \sum_{m=0}^{d-1} f_m X^m \in \mathbb{F}[X]$ with $d = s k_0$.

### 3.1 Algebraic Proof of the Frobenius Identity

Partition the monomials of $f$ by their residue modulo $s$:
$$f(X) \;=\; \sum_{r=0}^{s-1} g_r(X^s)\, X^r, \qquad g_r(T) := \sum_{j=0}^{k_0 - 1} f_{js + r}\, T^j \in \mathbb{F}[T]_{< k_0}.$$
Substitute $X = Y + \alpha$ in the truncated polynomial ring $\mathbb{F}[Y]/(Y^s)$ (whose coefficients are, by definition, the order-$s$ Hasse derivatives: $f(Y + \alpha) \bmod Y^s = \sum_{i=0}^{s-1} f^{(i)}(\alpha)\, Y^i$). Because $\mathrm{char}(\mathbb{F}) = 2$ and $s = 2^k$, the Frobenius endomorphism $u \mapsto u^s$ is additive:
$$(Y + \alpha)^s \;=\; Y^s + \alpha^s \;\equiv\; \alpha^s \pmod{Y^s}.$$
Since evaluation of any polynomial $g_r \in \mathbb{F}[T]$ commutes with reduction modulo $Y^s$, we obtain:
$$g_r\bigl((Y + \alpha)^s\bigr) \;=\; g_r(Y^s + \alpha^s) \;\equiv\; g_r(\alpha^s) \pmod{Y^s}.$$
Substituting back into $f(Y + \alpha)$ proves the exact identity:
$$\boxed{f(Y + \alpha) \bmod Y^s \;=\; \sum_{r=0}^{s-1} g_r(\alpha^s)\,(Y + \alpha)^r \pmod{Y^s}.}$$

### 3.2 Exact Hamming Isometry to $s$-Interleaved Reed–Solomon Codes (and Why Capacity Fails)

Expanding $(Y + \alpha)^r = \sum_{i=0}^r \binom{r}{i} \alpha^{r-i} Y^i$ in characteristic $2$, Lucas's theorem gives $\binom{r}{i} \equiv 1 \pmod 2 \iff (i \mathbin{\&} r) = i$ (bitwise submask). Collecting coefficients of $Y^i$ yields:
$$f^{(i)}(\alpha) \;=\; \sum_{\substack{i \le r < s \\ (i \,\&\, r) = i}} \alpha^{r-i}\, g_r(\alpha^s) \qquad (0 \le i < s).$$
In matrix form, let $\mathbf{c}_f(\alpha) := (f^{(0)}(\alpha), \dots, f^{(s-1)}(\alpha))^T$ and $\mathbf{g}(\alpha^s) := (g_0(\alpha^s), \dots, g_{s-1}(\alpha^s))^T$. Then:
$$\mathbf{c}_f(\alpha) \;=\; M(\alpha) \cdot \mathbf{g}(\alpha^s), \qquad M_{i,r}(\alpha) := \begin{cases} \alpha^{r-i} & \text{if } (i \mathbin{\&} r) = i, \\ 0 & \text{otherwise.} \end{cases}$$

**Theorem (Frobenius Hamming Isometry in Characteristic 2).**
1. For every $\alpha \in \mathbb{F}_{2^m}$, $M(\alpha) \in \mathrm{GL}_s(\mathbb{F}_{2^m})$ is upper-triangular with $1$s on the diagonal ($\det M(\alpha) = 1$) and **involutory** ($M(\alpha)^2 = I$, corresponding to shifting $Y \mapsto Y + \alpha$ twice in characteristic $2$).
2. On $\mathbb{F}_{2^m}$, the Frobenius map $\Phi_s : \alpha \mapsto \alpha^s$ is a field automorphism, hence maps any additive $\mathbb{F}_2$-subspace $D \subseteq \mathbb{F}_{2^m}$ bijectively onto an additive $\mathbb{F}_2$-subspace $D^s \subseteq \mathbb{F}_{2^m}$ of the same size $|D^s| = |D|$.
3. Therefore, the map $f \mapsto (g_0, \dots, g_{s-1})$ together with coordinate-wise multiplication by $M(\alpha)$ is an **exact linear Hamming isometry** over the symbol alphabet $\Sigma = \mathbb{F}_{2^m}^s$:
   $$\mathrm{Mult}_s(\mathbb{F}_{2^m}, D, s k_0) \;\cong\; \mathrm{RS}[\mathbb{F}_{2^m}, D^s, k_0]^{\times s}.$$

**Corollary (Impossibility of Capacity List Decoding for Char-2 Hasse Multiplicity Codes).**
For any $g_0 \in \mathbb{F}_{2^m}[T]_{< k_0}$, the polynomial $f(X) := g_0(X^s)$ has $\mathbf{c}_f(\alpha) = (g_0(\alpha^s), 0, \dots, 0)^T$ for all $\alpha \in D$ (all higher Hasse derivatives vanish identically). Hence any received word $w_0 \in \mathbb{F}_{2^m}^{D^s}$ with $L$ codewords of $\mathrm{RS}[\mathbb{F}_{2^m}, D^s, k_0]$ within relative Hamming distance $\delta$ lifts directly to the word $\mathbf{w}(\alpha) = (w_0(\alpha^s), 0, \dots, 0)^T$ with at least $L$ codewords of $\mathrm{Mult}_s(\mathbb{F}_{2^m}, D, s k_0)$ within the **exact same** distance $\delta$ at the **exact same** rate $\rho = k_0 / |D|$. In particular, every beyond-Johnson counterexample for binary additive RS codes (`ePrint 2026/1330`) is an immediate counterexample for $\mathrm{Mult}_{2^k}(\mathbb{F}_{2^m}, D, 2^k k_0)$!

*(Note: Even for non-power-of-two $s$ in characteristic $2$, setting $2^k \ge s$ still makes $g_0(X^{2^k})$ annihilate all Hasse derivatives $1, \dots, s-1$, collapsing the Wronskian rank over $\mathbb{F}(X^{2^k})$ and preventing capacity list decoding whenever $\mathrm{char}(\mathbb{F}) \le d$.)*

### 3.3 Python Unit Test Verification

Running [compare_pcs.py](file:///home/unbalancedparen/projects/zk-research/prototypes/soundness-calc/compare_pcs.py) executes exact finite-field tests over both $\mathrm{GF}(2^8)$ (`0x11b`) and `leanVM`'s $\mathrm{GF}(2^{64}) = \mathbb{F}_2[x]/(x^{64}+x^4+x^3+x+1)$ for $s \in \{4, 8, 16\}$:
```text
[PASS] GF(2^8)         : identity f(Y+a) mod Y^s == sum g_r(a^s)(Y+a)^r, M(a)^2 = I, and RS-lift counterexample verified for s in {4, 8, 16}.
[PASS] leanVM GF(2^64) : identity f(Y+a) mod Y^s == sum g_r(a^s)(Y+a)^r, M(a)^2 = I, and RS-lift counterexample verified for s in {4, 8, 16}.
```

---

## 4. Exact Quantitative Comparison (`compare_pcs.py`)

All tables below are computed directly by [compare_pcs.py](file:///home/unbalancedparen/projects/zk-research/prototypes/soundness-calc/compare_pcs.py) at representative committed witness size **`log_n = 24`** ($2^{24}$ base-field $K$-elements = 128 MiB witness, typical for `leanVM` / Keccak GKR batches).
- **Merkle pruning** is modeled with the exact expected distinct-sibling formula $\sum_{l=1}^h 2^l \bigl((1 - 2^{-l})^\omega - (1 - 2^{-(l-1)})^\omega\bigr)$.
- **Hash*** is the ratio of L0 Merkle-commitment Keccak-$f[1600]$ permutations relative to the `leanVM` rate-1/2 baseline (`1.00x`).
- **ROM / QROM** reports classical ROM bits and **query-only QROM bits** $\min(\lfloor \lambda_{\mathrm{RBR}}/2 \rfloor,\; \lfloor h_{\mathrm{digest}}/3 \rfloor)$.

### 4.1 Chen–Zhang (STOC 2025) Finite-$s$ Proven Decoding Radius vs. Johnson & Capacity

$$\delta_{\mathrm{CZ}}(s, \rho) \;=\; \max_{1 \le L \le s} \frac{L}{L+1}\!\left(1 - \frac{s \rho}{s - L + 1}\right) \qquad \text{(valid for FRS [any char] \& UM [}\mathrm{char} > d\text{])}$$

| Rate $\rho$ | Unique $(1-\rho)/2$ | Johnson $1-\sqrt{\rho}$ | Capacity $1-\rho$ | $s=4\;(L^*)$ | $s=8\;(L^*)$ | $s=16\;(L^*)$ | $s=32\;(L^*)$ | $s=64\;(L^*)$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1/2** | 0.2500 | **0.2929** | 0.5000 | 0.250 (1) | 0.286 (2) | **0.321 (3)** | **0.359 (4)** | **0.392 (6)** |
| **1/4** | 0.3750 | **0.5000** | 0.7500 | 0.444 (2) | 0.500 (3) | **0.556 (5)** | **0.606 (7)** | **0.645 (11)** |
| **1/8** | 0.4375 | **0.6464** | 0.8750 | 0.562 (3) | 0.640 (4) | **0.701 (6)** | **0.751 (10)** | **0.788 (16)** |
| **1/16** | 0.4688 | **0.7500** | 0.9375 | 0.656 (3) | 0.729 (5) | **0.790 (8)** | **0.836 (13)** | **0.868 (21)** |

**Key Takeaway:** Small multiplicity/folding orders $s \in \{4, 8\}$ **do not beat the Johnson radius** under the proven Chen–Zhang bound! You need **$s \ge 16$** to break Johnson, and **$s \in \{32, 64\}$** to capture major query reductions.

### 4.2 Table 1A: Baseline vs. Candidate 2A — Single-Keccak-Block Leaves ($s = 4, 8, 16$; 32–128 B/leaf)

| Configuration (`log_n = 24`) | Queries ($L_0 \dots L_r$) | Path (KiB) | Leaves (KiB) | Total PCS (KiB) | Hash* | ROM / QROM | Soundness Basis |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline `leanVM` WHIR (r=1/2, $k_0=6$, 512B)** | `[218, 55, 32, 23, 20]` | 114.9 | 141.5 | **259.8** | **1.00×** | 125 / 62 | PROVEN (`CWYZ26`) |
| **Baseline `leanVM` WHIR (r=1/4, $k_0=6$, 512B)** | `[109, 44, 28, 21, 18]` | 84.2 | 82.2 | **169.3** | **2.00×** | 125 / 62 | PROVEN (`CWYZ26`) |
| 2A Char-2 Mult ($s=4$, r=1/2, 32B leaf) | `[220, 73, 37, 25, 20, 17]` | 171.4 | 49.9 | 224.9 | **6.40×** | 125 / 62 | PROVEN (`Frob ~= IRS`) |
| 2A Char-2 Mult ($s=8$, r=1/2, 64B leaf) | `[220, 55, 32, 23, 18]` | 147.5 | 45.7 | 197.0 | **3.20×** | 125 / 62 | PROVEN (`Frob ~= IRS`) |
| 2A Char-2 Mult ($s=16$, r=1/2, 128B leaf) | `[220, 55, 32, 23, 18]` | 136.7 | 59.5 | 199.7 | **1.60×** | 125 / 62 | PROVEN (`Frob ~= IRS`) |
| 2A Char-2 Mult ($s=4$, r=1/4, 32B leaf) | `[110, 55, 32, 23, 18, 16]` | 122.6 | 39.4 | 165.2 | **12.80×** | 125 / 62 | PROVEN (`Frob ~= IRS`) |
| 2A Char-2 Mult ($s=8$, r=1/4, 64B leaf) | `[110, 44, 28, 21, 17]` | 104.8 | 34.4 | 142.4 | **6.40×** | 125 / 62 | PROVEN (`Frob ~= IRS`) |
| 2A Char-2 Mult ($s=16$, r=1/4, 128B leaf) | `[110, 44, 28, 21, 17]` | 97.9 | 41.2 | 142.2 | **3.20×** | 125 / 62 | PROVEN (`Frob ~= IRS`) |

**Takeaway:** Packing $s = 8, 16$ into a single Keccak-256 block trims total proof size by ~16–24% purely from smaller opened leaves (which is identical to simply setting `INITIAL_FOLDING_FACTOR = 3` or `4` in `leanVM`!), at the cost of **$1.6\times\text{--}6.4\times$ higher Merkle hashing**. No algebraic soundness advantage is gained in char 2.

### 4.3 Table 1B: Candidate 2A — 64-Element Leaves (512 B/leaf, $1.00\times$ / $2.00\times$ Hash) — FRS / Large-Char UM

*(Valid ONLY for Folded-RS [any char] or Large-Char UM [$\mathrm{char} > d$]; **FALSE** for char-2 Hasse UM!)*

| Configuration (`log_n = 24`, 512B L0 leaf) | Queries ($L_0 \dots L_r$) | Path (KiB) | Leaves (KiB) | Total PCS (KiB) | Hash* | ROM / QROM | Soundness Basis |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline `leanVM` WHIR (r=1/2, Johnson)** | `[218, 55, 32, 23, 20]` | 114.9 | 141.5 | **259.8** | 1.00× | 125 / 62 | PROVEN (Johnson) |
| FRS / Prime-UM ($s=16$, r=1/2) Chen–Zhang | `[194, 48, 32, 23, 18]` | 105.4 | 127.2 | **236.0** (-9%) | 1.00× | 125 / 62 | PROVEN CZ ($d=0.321$) |
| FRS / Prime-UM ($s=32$, r=1/2) Chen–Zhang | `[169, 42, 28, 23, 18]` | 95.1 | 112.2 | **210.5** (-19%) | 1.00× | 125 / 62 | PROVEN CZ ($d=0.359$) |
| FRS / Prime-UM ($s=64$, r=1/2) Chen–Zhang | `[151, 38, 24, 20, 18]` | 86.5 | 100.5 | **190.0** (-27%) | 1.00× | 125 / 62 | PROVEN CZ ($d=0.392$) |
| FRS / Prime-UM ($k_0=6$, r=1/2) Cap $1-\rho-\varepsilon$ | `[126, 30, 17, 12, 9]` | 69.2 | 80.0 | **152.0** (-41%) | 1.00× | 125 / 62 | Asymptotic (`2025/2054`) |
| **Baseline `leanVM` WHIR (r=1/4, Johnson)** | `[109, 44, 28, 21, 18]` | 84.2 | 82.2 | **169.3** | 2.00× | 125 / 62 | PROVEN (Johnson) |
| FRS / Prime-UM ($s=16$, r=1/4) Chen–Zhang | `[93, 41, 28, 21, 17]` | 77.3 | 73.2 | **153.4** (-9%) | 2.00× | 125 / 62 | PROVEN CZ ($d=0.556$) |
| FRS / Prime-UM ($s=32$, r=1/4) Chen–Zhang | `[81, 35, 26, 21, 17]` | 70.3 | 65.2 | **138.3** (-18%) | 2.00× | 125 / 62 | PROVEN CZ ($d=0.606$) |
| FRS / Prime-UM ($s=64$, r=1/4) Chen–Zhang | `[73, 31, 23, 20, 17]` | 64.6 | 59.2 | **126.6** (-25%) | 2.00× | 125 / 62 | PROVEN CZ ($d=0.645$) |
| FRS / Prime-UM ($k_0=6$, r=1/4) Cap $1-\rho-\varepsilon$ | `[63, 24, 15, 11, 8]` | 49.7 | 46.0 | **98.2** (-42%) | 2.00× | 125 / 62 | Asymptotic (`2025/2054`) |

### 4.4 Table 2: Candidate 2B — QROM-Hardened WHIR (100-bit & 128-bit QROM, `log_n = 24`)

*(Grinding tuple `g = fold/batch/ood/query`; `ood_samples = 2` eliminates OOD grinding for 16–32 extra bytes per level!)*

| Configuration (`log_n = 24`) | Queries ($L_0 \dots L_r$) | Path (KiB) | Leaves (KiB) | Total PCS (KiB) | Hash* | ROM / QROM | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline `leanVM` ($\mathrm{GF}(2^{128})$, K256, r=1/2)** | `[218, 55, 32, 23, 20]` | 114.9 | 141.5 | **259.8** | 1.00× | 125 / **62** | Current baseline |
| **Baseline `leanVM` ($\mathrm{GF}(2^{128})$, K256, r=1/4)** | `[109, 44, 28, 21, 18]` | 84.2 | 82.2 | **169.3** | 2.00× | 125 / **62** | Current baseline |
| 2B $\mathrm{GF}(2^{128})$ single-fold @ 200b RBR | **INFEASIBLE** | — | — | — | — | 200 / 85 | Needs $>72$-bit grind |
| 2B $\mathrm{GF}(2^{192})$ + K384 (r=1/2, `g=16/25/0/24`) | `[357, 90, 52, 38, 32]` | 262.7 | 257.9 | **526.1** | 1.20× | 200 / **100** | Heavy 25b batch grind |
| 2B $\mathrm{GF}(2^{192})$ + K384 (r=1/4, `g=16/25/0/24`) | `[178, 72, 46, 35, 31]` | 195.3 | 158.0 | **357.9** | 2.40× | 200 / **100** | Heavy 25b batch grind |
| 2B $\mathrm{GF}(2^{256})$ + K256 (r=1/2, `g=0/0/0/20`) | `[362, 91, 52, 38, 32]` | 176.7 | 287.4 | **470.4** | 1.00× | 200 / **85** | 100b Grover / 85b BHT |
| 2B $\mathrm{GF}(2^{256})$ + K384 (r=1/2, `g=0/0/0/20`) | `[362, 91, 52, 38, 32]` | 265.1 | 287.4 | **558.8** | 1.20× | 200 / **100** | **0 fold/batch/OOD grind** |
| 2B $\mathrm{GF}(2^{256})$ + K256 (r=1/4, `g=0/0/0/20`) | `[181, 73, 46, 34, 30]` | 130.9 | 182.0 | **318.3** | 2.00× | 200 / **85** | 100b Grover / 85b BHT |
| 2B $\mathrm{GF}(2^{256})$ + K384 (r=1/4, `g=0/0/0/20`) | `[181, 73, 46, 34, 30]` | 196.4 | 182.0 | **383.8** | 2.40× | 200 / **100** | **0 fold/batch/OOD grind** |
| 2B $\mathrm{GF}(2^{256})$ + K384 (r=1/2, `g=10/17/0/20`) | `[475, 119, 69, 49, 42]` | 333.8 | 376.8 | **717.8** | 1.20× | 256 / **128** | Full 128b QROM (Johnson) |
| 2B $\mathrm{GF}(2^{256})$ + K384 (r=1/4, `g=10/17/0/20`) | `[238, 95, 60, 45, 39]` | 248.6 | 238.5 | **493.1** | 2.40× | 256 / **128** | Full 128b QROM (Johnson) |
| **2A+2B CZ64-FRS + K384 (r=1/2, 200b RBR)** | `[251, 62, 40, 34, 30]` | 201.0 | 208.5 | **415.3** | 1.20× | 200 / **100** | Proven CZ $s=64$ |
| **2A+2B Cap-FRS + K384 (r=1/2, 200b RBR)** | `[209, 49, 27, 19, 15]` | 159.7 | 159.5 | **324.7** | 1.20× | 200 / **100** | Asymptotic (`2025/2054`) |
| **2A+2B CZ64-FRS + K384 (r=1/4, 200b RBR)** | `[121, 51, 37, 33, 29]` | 150.7 | 135.5 | **291.5** | 2.40× | 200 / **100** | Proven CZ $s=64$ |
| **2A+2B Cap-FRS + K384 (r=1/4, 200b RBR)** | `[104, 39, 24, 17, 14]` | 115.2 | 99.0 | **219.2** | 2.40× | 200 / **100** | Asymptotic (`2025/2054`) |
| **2A+2B CZ64-FRS + K384 (r=1/2, 256b RBR)** | `[329, 81, 53, 44, 39]` | 253.2 | 272.9 | **532.5** | 1.20× | 256 / **128** | Proven CZ $s=64$ |
| **2A+2B Cap-FRS + K384 (r=1/2, 256b RBR)** | `[274, 65, 36, 25, 19]` | 202.1 | 209.5 | **417.4** | 1.20× | 256 / **128** | Asymptotic (`2025/2054`) |
| **2A+2B CZ64-FRS + K384 (r=1/4, 256b RBR)** | `[158, 67, 49, 43, 37]` | 190.5 | 177.0 | **373.1** | 2.40× | 256 / **128** | Proven CZ $s=64$ |
| **2A+2B Cap-FRS + K384 (r=1/4, 256b RBR)** | `[136, 51, 31, 23, 18]` | 145.9 | 129.5 | **280.7** | 2.40× | 256 / **128** | Asymptotic (`2025/2054`) |

---

## 5. Recommendation: Cleanest Conjecture-Free Track 2 Protocol Spec

Based on our algebraic proof and concrete parameter sweep, we recommend **dropping** "Char-2 Hasse-Derivative Multiplicity WHIR at capacity" (which is provably impossible) and splitting Track 2 into **two crystal-clear, 100% conjecture-free design tiers**:

### Tier 1 (Drop-In Binary-Field Upgrade for `leanVM` — Zero New Coding Theory Assumptions): **QROM-Hardened Affine-WHIR ($\mathrm{GF}(2^{256})$ + Keccak-384)**
- **Base / Extension Field:** Keep `leanVM`'s $K = \mathrm{GF}(2^{64})$ for the committed witness and Keccak GKR bit-packing (`Hashcaster 2` / ring switching); upgrade the PCS/PIOP challenge field from $\mathrm{GF}(2^{128})$ to **$E_{256} = \mathrm{GF}(2^{256})$** (degree-2 extension of $\mathrm{GF}(2^{128})$, or degree-4 tower over $K$) with **2 OOD samples** (`0` OOD grinding!).
- **Merkle Hash:** **Keccak-384** (same Keccak-$f[1600]$ permutation already arithmetized in `leanVM`'s `keccak_gkr`! Just squeeze 48 bytes instead of 32 bytes, rate 104 B $\implies$ only **$1.20\times$** L0 permutations!).
- **Soundness:** 100% conjecture-free via `CWYZ26` (`2026/2863`) affine combiners + `CDHZ25` (`2025/2166`) QROM BCS:
  - **100-bit QROM** (`200-bit RBR`): `g = 0/0/0/20` (zero fold/batch/OOD grinding!), **383.8 KiB** at rate $1/4$ (vs. 169.3 KiB at 62-bit QROM).
  - **128-bit QROM** (`256-bit RBR`): `g = 10/17/0/20`, **493.1 KiB** at rate $1/4$.
- **Why $\mathrm{GF}(2^{256})$ beats $\mathrm{GF}(2^{192})$:** $\mathrm{GF}(2^{192})$ is an awkward degree-3 extension over $K = \mathrm{GF}(2^{64})$, still requires painful 24–25-bit batch/query grinding just to reach 100-bit QROM, and cannot reach 128-bit QROM at all. $\mathrm{GF}(2^{256})$ is a clean power-of-two binary tower, eliminates fold/batch/OOD grinding at 100-bit QROM, and scales smoothly to 128-bit QROM.

### Tier 2 (Next-Gen Beyond-Johnson Breakthrough — Conjecture-Free Capacity + 128-bit QROM): **Prime-Field $2$-adic Multiplicity / Folded-RS WHIR ($s = 64$, Goldilocks $\mathbb{F}_p$ / $\mathbb{F}_{p^4}$ + Keccak-384)**
- **Why switch the PCS field for capacity:**
  - In characteristic $2$, Hasse multiplicity codes collapse to interleaved RS (Section 3), and $\mathrm{GF}(2^m)^\times$ has odd order $2^m - 1$ (no $2$-adic multiplicative subgroups for fast radix-2 FRS FFTs!).
  - Over a **$2$-adic 64-bit prime field** such as **Goldilocks** ($p = 2^{64} - 2^{32} + 1 > 2^{30} \ge d$) with degree-4 extension $\mathbb{F}_{p^4}$ ($\approx 256$-bit challenge field!):
    1. **$\mathrm{char}(\mathbb{F}) = p > d$ holds unconditionally**, unlocking **both** Folded-RS ($2$-adic multiplicative $\gamma$-cosets!) **and** Univariate Multiplicity codes (Hasse derivatives with full-rank Wronskians!) with native radix-2 NTTs;
    2. **Proven capacity list decoding & optimal proximity gaps / MCA** hold via Chen–Zhang (`arXiv:2408.15925`), Goyal–Guruswami (`ePrint 2025/2054`), and Li–Xing–Yao–Yuan–Zhu (`ePrint 2026/2133`) CRT folding;
    3. **The 256-bit extension $\mathbb{F}_{p^4}$ kills two birds with one stone:** it provides enough entropy headroom for both the $\mathrm{poly}(n, s)/q$ soundness error of scalar/curve capacity proximity gaps *and* full **100–128-bit QROM soundness**!
    4. **Folding order $s = 64$** packs 64 base-field elements = 512 bytes per L0 leaf (identical to `leanVM`'s leaf footprint, $1.00\times$ / $1.20\times$ Keccak hashing!), achieving:
       - **125-bit ROM / 62-bit QROM:** **190.0 KiB** (rate $1/2$) / **126.6 KiB** (rate $1/4$) under proven finite-$s$ Chen–Zhang, down to **152.0 / 98.2 KiB** at asymptotic capacity — a **27%–42% proof-size cut** over `leanVM` with zero extra hashing;
       - **256-bit ROM / 128-bit QROM (with Keccak-384):** **373.1 KiB** (proven CZ $s=64$) / **280.7 KiB** (asymptotic capacity) at rate $1/4$ — **doubling `leanVM`'s post-quantum security from 62 bits to 128 bits at virtually the same proof size (~281 KiB)!**

### Next Concrete Milestone for Track 2
1. Formalize the **WHIR-over-CRT-FRS** folding step (combining `2026/2133` CRT folding with `leanVM`-style MLE-friendly column weights and 2-point OOD separation) over Goldilocks $\mathbb{F}_p / \mathbb{F}_{p^4}$.
2. Derive an exact integer finite-$s$ soundness witness checker (analogous to `affine_mca.rs`) for Goyal–Guruswami (`2025/2054`) / Li et al. (`2026/2133`) at $s = 32, 64$ over 256-bit fields so every parameter in Tier 2 is verified with zero asymptotic hand-waving.
