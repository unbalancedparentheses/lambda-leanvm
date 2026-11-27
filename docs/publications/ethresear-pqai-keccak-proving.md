# Pushing Standard 24-Round Keccak-f[1600] Proving to 100–128-Bit QROM: Byte-Identical `leanVM` GPUs, `Keccak-WARP-v1`, Lean-Verified FPGA RTL, and Machine-Checked Soundness

*A direct research & engineering response to EF's **PQAI #1** ("One hash to rule them all — Keccak-256 for Ethereum's post-quantum, post-AI era", Nov 24, 2026) and `leanEthereum/leanVM`.*

---

## Executive TL;DR

In [**PQAI #1**](https://blog.ethereum.org/2026/11/24/pqai-1), Kev Wedderburn makes the case for standardizing Ethereum's post-quantum, post-AI stack on **standard 24-round Ethereum Keccak-$f[1600]$** rather than introducing algebraic hashes (Poseidon/Poseidon2) or migrating execution-layer infrastructure to BLAKE3. That decision sharpens four concrete engineering and cryptographic bottlenecks in `leanEthereum/leanVM`:

1. **Proving throughput on standard 24-round Keccak-$f[1600]$** (currently CPU-only at `869K perms/s` on M4 Max / `1,139K perms/s` on Ryzen 9 9950X, with `layers and openings` consuming `74.9%` of Keccak GKR runtime).
2. **Binary-tree recursive hashing & Merkle opening blowup** (`90.4%` of a `leanVM` proof is Merkle openings, and `77.1%` of `leanXMSS` VM cycles are non-Keccak VM glue).
3. **The QROM soundness gap:** `leanVM`'s current `125-bit ROM` parameters yield only **`62-bit` query-only QROM soundness** ($\lfloor 125/2 \rfloor = 62$), and Keccak-256's 256-bit digest caps BHT quantum collision resistance at $\lfloor 256/3 \rfloor = \mathbf{85}$ **bits** under `CDHZ25` (`ePrint 2025/2166`, EUROCRYPT 2026).
4. **End-to-end formal assurance** across both the prover/verifier protocol and dedicated hardware accelerators.

Keeping **strictly standard 24-round Ethereum Keccak-$f[1600]$** throughout (zero reduced-round Keccak, zero Poseidon/BLAKE3), we built and verified four complementary systems across software, protocol theory, hardware, and Lean 4 formalization:

| Pillar | What We Built & Verified | Headline Measured / Proved Result |
| :--- | :--- | :--- |
| **1. Drop-In `leanVM` GPU Prover** | Portable `wgpu` core WGSL (`M4RI-8` + bit-sliced CRT) + Native NVIDIA 1-bit `BMMA` Tensor-Core kernels | **100% byte-for-byte identical** proofs passing EF `verifier::verify_keccak_batch` (`N_LOG=14/16/20`, `282.0 KiB`, verify `4.68 ms`); **`921.0 ms` (`1,139K perms/s`)** 12-layer GPU core on a **$350 AMD RX 9060 XT** (matching 9950X, `1.31×` M4 Max); `4/4` bit-exact warp-32 CUDA `BMMA` emulator (`~95–190 ms` projected on RTX 4090 / H100 / RTX 5090). `[UPDATE_AFTER_M6]` |
| **2. `Keccak-WARP-v1` Protocol** | Direct `leanXMSS` + Depth-12 RMFE Keccak GKR + `WARP M=8` linear-time accumulation + `CWYZ26` WHIR over `GF(2^256)` + **Keccak-384** + Factor-641 Binary FRS | Single-binary E2E `e2e_xmss` (`19/19` tests, 7 tamper rejections, 0 projections): **`11,200` `leanXMSS` sigs (`2.08M` Keccaks)** verified in **`50.2 / 55.5 ms` (`< 5 µs/sig`)** at **100b / 128b QROM** (`3.06 / 3.84 MiB` proof, **0% prove-time penalty** 100b $\to$ 128b QROM); **`1.00 GiB/s`** Factor-641 Binary FRS encoder (`N = 42,007,935`); algebraic proof that char-2 Hasse multiplicity codes cannot beat Johnson. `[UPDATE_AFTER_M6]` |
| **3. Lean 4–Verified FPGA/ASIC RTL** | Single-source Lean 4.32.1 `Verilean/sparkle` RTL + 512-bit AXI4-Stream / HBM2 Alveo U280 Shell | **`0 sorry`**, **14 SV modules** (`25,923` lines), **12/12 Verilator 5.052 PASS** (286 randomized stall cycles); Yosys 0.70 `xcup`: **`7,341` raw LUTs (~`5,500` packed = `0.42%` of Alveo U280), `0 DSP48E2`, `0 CARRY8`, `-109` LUT backpressure overhead**; constructive ARM AXI §2.2.1 stall-invariance proofs (`[propext]`/`[propext, Quot.sound]`). |
| **4. Machine-Checked WARP + BCS Soundness** | Standalone zero-Mathlib Lean 4.32.1 formalization (`WarpLean`) of WARP + Multilinear Sumcheck + Fiat–Shamir BCS + Verified Verifier | **90 `leanchecker`-verified theorems** (`0 sorry`, `0 native_decide`, standard axioms only): unbounded $D$-level $M$-ary WARP extraction (`5.73M` sigs at $M=8, D=4$), `CDHZ25` QROM bridge (`+11` L0 queries clears full $2^{100}$ / $2^{128}$ QROM), executable verified `verifyWarpStep`. `[UPDATE_AFTER_M6]` |

---

## Part 1: Drop-In 100% Byte-Identical `leanVM` GPU Proving (`wgpu` + NVIDIA `BMMA`)

`leanVM` currently ships CPU-only provers (AVX-512/GFNI on x86, NEON on Apple Silicon), where `74.9%` of `2^20` Keccak GKR runtime sits inside `layers and openings` — specifically $\mathbb{F}_2$ bit-matrix multiplications (`Layer::pack_products`, `Layer::table`) and 24-point $\mathrm{GF}(2^8)$ CRT evaluation (`Layer::skip_sums`). We built two drop-in GPU backends targeting `leanVM`'s exact algebraic spec ($K = \mathrm{GF}(2)[x]/(x^{64}+x^4+x^3+x+1)$, $E = K[y]/(y^2+xy+1)$, Keccak-256).

### 1.1 Portable Core WebGPU (`wgpu`) on Consumer Hardware ($350 AMD RX 9060 XT)

Every compute shader uses strictly portable core WGSL (running on Vulkan/RADV, CUDA/Vulkan, Metal, and DX12 with zero vendor extensions) and keeps all 25 bit-sliced Keccak rounds, additive NTT codewords, and CutTree Merkle nodes resident in VRAM.

Two algorithmic breakthroughs unlocked CPU-parity on a $350 GPU (AMD RX 9060 XT, 32 CUs / 2,048 ALUs, 288 GB/s GDDR6):

1. **SoA-LDS `M4RI-8` for `Layer::pack_products` & `Layer::table`:** Packing 8-bit Method-of-Four-Russians lookup tables in bank-conflict-free Structure-of-Arrays LDS reaches **`99.6–131.4 TOPS-bit`** (`12.93 ms` per layer for `pack_products`, `2.47 ms` at `254.4 GB/s` for `table_maps` at `N_LOG=20`).
2. **4-Point Packed Bit-Sliced $\mathrm{GF}(2^8)$ CRT for `Layer::skip_sums` (`v9`):** Across a 9-version ablation, naive LDS `log`/`exp` LUTs took `138.35 ms`/layer and even our `126 TOPS-bit` `M4RI-8` engine (`v5`) took `51.97 ms`/layer. Packing **4 CRT points $\times$ 8 `z`-slices into a single `u32`** with 100% Wave32-uniform 64-byte coalesced loads, fused `p64`, and `wid.x = batch` L3 locality crushed `skip_sums` down to **`39.61 ms`/layer** (`3.49×` faster than `v1`, `1.31×` faster than `v5` `M4RI-8`) using only **`15.94 KiB` LDS** ($\le 16$ KiB $\implies$ 4 WGs/CU on RDNA 4, 6 WGs/SM on NVIDIA).

**Measured Resident-VRAM Core GPU Breakdown (`KECCAK_N_LOG=20`, `1,048,576` standard 24-round Keccak-$f[1600]$ perms, `depth=12`, rate `1/2`, AMD RX 9060 XT):**

| Stage | WGSL Kernel | RX 9060 XT (ms) | Notes | Verification |
| :--- | :--- | ---: | :--- | :--- |
| `[1]` `Witness::generate` | `witness.wgsl` | **28.87** | 181.6 GB/s (4.88 GiB VRAM) | 100% bit-exact |
| `[2a]` `PCS Additive NTT` | `ntt.wgsl` | **94.13** | 3 sweeps, `D=7`, 896 MiB CW | 100% bit-exact |
| `[2b]` `PCS Keccak Merkle` | `merkle.wgsl` | **19.75** | `2^21` leaves, 512 B/leaf | 100% bit-exact root |
| `[3]` `Layer::pack_products` | `pack_products_v4_resident.wgsl` | **12.93** | 99.6 TOPS-bit SoA-LDS `M4RI-8` | 100% bit-exact |
| `[4]` `Layer::skip_sums` | `skip_sums_bs.wgsl` (`v9`) | **39.61** | 4-pt $\times$ 8-`z` bit-sliced CRT, 15.94 KiB LDS | 100% bit-exact |
| `[5]` `Layer::table` | `table_maps.wgsl` | **2.47** | 254.4 GB/s (200 MiB) | 100% bit-exact |
| `[6]` `Round::quad_sums` | `round_quad.wgsl` | **8.40** | 7 passes, 8 `F128`/pass | 100% bit-exact |
| `[7]` `Round::fold` | `round_fold.wgsl` | **1.43** | 7 passes, 13 vars $\to$ 1 row | 100% bit-exact |
| **12-Layer GKR Sum** | `12 × ([3]..[7])` | **778.2** | `64.85 ms`/layer | 100% bit-exact |
| **Resident-VRAM Core Total** | **Witness + Commit + 12×Layer** | **921.0 ms** | **`1,139K perms/s`** (`1.00×` 9950X, `1.31×` M4 Max) | **100% bit-exact** |

### 1.2 End-to-End Byte-Identical Verification Against EF `leanVM`

Driving EF `leanVM`'s real `ProverState` transcript end-to-end (`leanvm-gpu-e2e`) produces proofs that pass `verifier::verify_keccak_batch` **and** satisfy `assert_eq!(gpu_proof.to_bytes(), cpu_proof.to_bytes())` with **zero byte differences**:

| Batch Size | Permutations | EF `verify_keccak_batch` | Verify Time | Proof Size | `gpu_proof == cpu_proof` |
| :--- | ---: | :--- | ---: | ---: | :--- |
| `KECCAK_N_LOG=14` | 16,384 | **PASS** | 3.62 ms | `208.2 KiB` (`213,248 B`) | **100% BYTE-IDENTICAL** |
| `KECCAK_N_LOG=16` | 65,536 | **PASS** | 3.86 ms | `228.8 KiB` (`234,332 B`) | **100% BYTE-IDENTICAL** |
| `KECCAK_N_LOG=20` | 1,048,576 | **PASS** | 4.68 ms | `282.0 KiB` (`288,800 B`) | **100% BYTE-IDENTICAL** |

*Milestone 4 E2E wall-clock (`N_LOG=20`, RX 9060 XT):* `2,474.5 ms` (`423.7K perms/s`), where the gap above the `921.0 ms` core GPU floor is pure host plumbing (`154 ms` `committed` PCIe readback + CPU OOD, `76 ms` `outputs` readback, `~330 ms` per-layer buffer alloc/poll, `875 ms` CPU-side WHIR L0 fold).
> **`[UPDATE_AFTER_M6]`**: *Splice in Milestone 6 persistent-buffer / GPU-OOD / GPU-WHIR-L0 end-to-end wall-clock numbers on RX 9060 XT here.*

### 1.3 Native NVIDIA 1-Bit `BMMA` Tensor-Core Backend

On NVIDIA `sm_80+` GPUs (Ampere / Ada / Hopper / Blackwell), PTX ISA 8.x exposes native 1-bit binary Tensor-Core matrix multiply-accumulate:
```ptx
mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc
    {d0, d1, d2, d3}, {a0, a1, a2, a3}, {b0, b1}, {c0, c1, c2, c3};
```
Each warp instruction executes **$16 \times 8 \times 256 = 32{,}768$ binary MACs**; taking `d[r] & 1` after accumulating across `K`-tiles computes exact $\mathbb{F}_2$ GEMM at **1,300–3,350+ TOPS-bit** (`10–30×` faster than LUT-based `M4RI-8`):

- **`Layer::table` (`table_maps_bmma.cu`):** Maps `256` input bits $\to$ `128` output bits per position. **`K = 256` hits `m16n8k256` in literally `K_tiles = 1` single Tensor-Core instruction per warp per 8 positions**, with zero input transpose (witness memory is already PTX `.col` `B`-fragment order) and zero SMEM reads for $A$ ($M_{\text{table}} = 4$ KiB stays in warp registers).
- **`Layer::pack_products` (`pack_products_bmma.cu`):** Each 8-warp CTA owns 2 packs (`96` product bits = `12` `n8` BMMA tiles, zero pack straddling) across `7` `K`-tiles (`1600` padded to `1792`), using single-instruction `__ballot_sync` for warp-level bit transposition (`14.5 KiB` total SMEM, zero spill).
- **Verification:** `4/4` suites (raw PTX `m16n8k256`, `128 × 1600 × 1536` $\mathbb{F}_2$ GEMM, fused `Layer::pack_products`, and `Layer::table`) pass **100% bit-exact** against our warp-32 PTX emulator (`make verify-cpu`, `-Wall -Wextra -Werror`).
- **Roofline Projections (`N_LOG=20`, 12-layer core prover):** `~150–190 ms` (`~6.0M perms/s`) on **RTX 4090** (`sm_89`), `~95–125 ms` (`~9.5M perms/s`) on **H100 SXM** (`sm_90`), and `~100–135 ms` (`~8.5M perms/s`) on **RTX 5090** (`sm_120`).

---

## Part 2: `Keccak-WARP-v1` — Protocol Design Beyond `leanVM` (100–128-Bit QROM & Linear-Time Accumulation)

While Part 1 accelerates `leanVM` as-is, upgrading Ethereum's post-quantum signature aggregation to **true 100–128-bit query-only QROM** exposes three protocol-level challenges that hardware alone cannot fix.

### 2.1 Negative Result: Why Characteristic-2 Hasse-Derivative Multiplicity Codes Fail to Beat Johnson

After Crites–Stewart (`ePrint 2025/2046`) and Dao–Kominers–Thaler–Zheng (`ePrint 2026/1330`) refuted beyond-Johnson RS proximity gaps over binary additive domains, a natural proposal is to replace RS in binary-field WHIR with order-$s$ **Hasse-derivative univariate multiplicity codes** $\mathrm{Mult}_s(\mathbb{F}_{2^m}, D, s k_0)$ to reach capacity $1 - \rho - \varepsilon$.

**Theorem (Frobenius Hamming Isometry in Characteristic 2).** *For any power-of-two multiplicity $s = 2^k$ over $\mathbb{F}_{2^m}$ and any additive subspace $D \subseteq \mathbb{F}_{2^m}$, writing $f(X) = \sum_{r=0}^{s-1} g_r(X^s) X^r$ gives $(Y + \alpha)^s \equiv \alpha^s \pmod{Y^s}$ in characteristic 2, so the Hasse-derivative vector $\mathbf{c}_f(\alpha) = (f^{(0)}(\alpha), \dots, f^{(s-1)}(\alpha))^T$ satisfies*
$$\mathbf{c}_f(\alpha) = M(\alpha) \cdot \bigl(g_0(\alpha^s), \dots, g_{s-1}(\alpha^s)\bigr)^T, \qquad M_{i,r}(\alpha) = \begin{cases} \alpha^{r-i} & \text{if } (i \mathbin{\&} r) = i, \\ 0 & \text{otherwise.} \end{cases}$$
*Here $M(\alpha) \in \mathrm{GL}_s(\mathbb{F}_{2^m})$ is upper-triangular with $\det M(\alpha) = 1$ and **involutory** ($M(\alpha)^2 = I$), and $\alpha \mapsto \alpha^s$ is a field automorphism mapping $D \xrightarrow{\sim} D^s$. Therefore:*
$$\mathrm{Mult}_{2^k}(\mathbb{F}_{2^m}, D, 2^k k_0) \;\cong\; \mathrm{RS}\bigl[\mathbb{F}_{2^m}, D^{2^k}, k_0\bigr]^{\times 2^k}$$
*as a coordinate-wise Hamming isometry over $\Sigma = \mathbb{F}_{2^m}^s$.*

**Consequence:** Every beyond-Johnson binary-RS counterexample from `ePrint 2026/1330` lifts verbatim via $f(X) = g_0(X^s)$ (whose Hasse derivatives $1, \dots, s-1$ vanish identically). Char-2 Hasse multiplicity codes give **zero query-count reduction** over interleaved RS WHIR; shrinking L0 leaves to $s \in \{4, 8, 16\}$ elements merely inflates L0 Keccak Merkle hashing by **$1.6\times\text{--}12.8\times$**.

### 2.2 Where Binary Capacity *Actually* Lives: Factor-641 Binary Folded-RS ($N = 42{,}007{,}935$)

Unlike univariate multiplicity codes (which require $\mathrm{char}(\mathbb{F}) > d$), **Folded Reed–Solomon (FRS) codes** use multiplicative $\gamma$-cosets $(f(x), f(\gamma x), \dots, f(\gamma^{s-1}x))$ and retain proven capacity list-decoding and MCA up to $1 - \rho - \varepsilon$ in **characteristic 2** via Chen–Zhang (STOC 2025, `arXiv:2408.15925`), Goyal–Guruswami (`ePrint 2025/2054`, STOC 2026), and Li–Xing–Yao–Yuan–Zhu (`ePrint 2026/2133`).

However, the matrix-commitment invariant $\text{LeafBytes} = W / (\rho \cdot n_0)$ rules out small binary fields for 128 MiB witnesses:
- **$\mathrm{GF}(2^{16})^\times$** ($N \le 65{,}535$): max $n_0 = 4{,}369$ forces `122.9 KiB`/leaf and an **`11.3 MiB`** proof (**fails**).
- **$\mathrm{GF}(2^{32})^\times$** ($N = 16.71\text{M}$, $s=51$): `1,632 B`/leaf and requires a global length-`65537` Rader FFT.
- **Factor-641 $\mathrm{GF}(2^{64})^\times$ Subgroup (Our Construction):** Since $2^{64} - 1 = 3 \cdot 5 \cdot 17 \cdot 257 \cdot 641 \cdot 65537 \cdot 6700417$, we select the exact subgroup $H_{42\mathrm{M}} = \langle \gamma \rangle \subset \mathrm{GF}(2^{64})^\times$ of order
  $$N = 3 \cdot 5 \cdot 17 \cdot 257 \cdot 641 = 42{,}007{,}935 \mid (2^{64} - 1)$$
  with verified generator $\gamma = \texttt{0x08c8ee863f5bdf91}$ in `leanVM`'s exact $\mathrm{GF}(2^{64})$, folding order $s = 51 = 3 \cdot 17$, and $n_0 = 5 \cdot 257 \cdot 641 = 823{,}685$ leaves (`816 B`/leaf at $\rho = 0.200$).
  - **MLE-friendly monomial weights:** Even though $|H_{42\mathrm{M}}|$ is odd, messages remain exact power-of-two length $K = 2^\kappa$ with rank-1 evaluation weights $\widetilde{W}_x(r) = \prod_{b=0}^{\kappa-1}(1 + r_b(1 + x^{2^b}))$ (only $\kappa$ Frobenius squarings + $\kappa$ muls).
  - **Measured `VPCLMULQDQ` Good–Thomas PFA (`PFA-42M`):** Every prime factor is $\le 641$ (zero length-65537 Rader FFT!). With cache-optimal axis order `&[5, 17, 3, 257, 641]` and 4-way AVX-512 `VPCLMULQDQ`, our Rust implementation encodes `64 MiB -> 320.5 MiB` in **`320.50 ms` (`1,000.0 MiB/s` = `1.00 GiB/s` codeword throughput, `2.63×` vs Add-NTT, 100% bit-exact vs Horner)**.
  - **Honest status:** Under *today's* finite-$s$ Chen–Zhang bound, Factor-641 FRS (`396.8 KiB` at 100b QROM) roughly ties Affine-WHIR (`383.8 KiB`); once non-asymptotic constants for `2025/2054` are tightened, it drops 100b QROM PCS proofs by **`-27.4%` (`383.8 -> 278.7 KiB`)** while staying 100% binary.

### 2.3 Closing the `62-bit` QROM Wall: Keccak-384 + $\mathrm{GF}(2^{256})$

Under the QROM BCS bounds of `CMS19` (`ePrint 2019/834`) and `CDHZ25` (`ePrint 2025/2166`, EUROCRYPT 2026), a $T$-query quantum prover has soundness error
$$\varepsilon_{\mathrm{QROM}}(T) = O\!\left(T^2 \cdot \varepsilon_{\mathrm{rbr}} + \frac{T^3}{2^{h}}\right).$$
Therefore:
- `leanVM`'s $\varepsilon_{\mathrm{rbr}} \le 2^{-125}$ over $\mathrm{GF}(2^{128})$ yields $\lfloor 125/2 \rfloor = \mathbf{62}$ **bits QROM**, and $\mathrm{GF}(2^{128})$ is provably infeasible at 200-bit RBR without $>72$ bits of grinding.
- Keccak-256 ($h = 256$) hits a hard **85-bit** query-only BHT collision wall ($\lfloor 256/3 \rfloor = 85$).
- Upgrading to **Keccak-384** ($h = 384$, 48 B digest, 104 B rate $\implies$ **128-bit** BHT collision resistance, using the **exact same standard 24-round Keccak-$f[1600]$ permutation** at only `1.20×` L0 permutations!) and **$E_{256} = \mathrm{GF}(2^{256})$** (clean degree-2 Artin–Schreier tower over `leanVM`'s $E_{128}$) with 2 OOD samples achieves:
  - **100-bit QROM (`200-bit RBR`):** `0` fold / `0` batch / `0` OOD / `20` query grinding (`383.8 KiB` rate-1/4 WHIR PCS).
  - **128-bit QROM (`256-bit RBR`):** `10` fold / `17` batch / `0` OOD / `20` query grinding (`493.1 KiB` rate-1/4 WHIR PCS).

### 2.4 WARP $M=8$ Linear-Time Accumulation + Direct `leanXMSS` (Single-Binary Measured E2E)

Upgrading `leanVM`'s 2-to-1 recursive STARK tree to 100b/128b QROM causes per-child in-circuit verifier Keccaks to explode (`3,351 -> 6,009 / 7,687`). In `Keccak-WARP-v1`, we combine two levers:
1. **Direct `leanXMSS` Arithmetization (Zero VM Glue):** `leanXMSS` (`W=2, V=58, TARGET_SUM=106, LAYER_HEIGHT=16`) needs exactly `186` standard 24-round Keccak-$f[1600]$ permutations per signature (`1,400` sigs = `260,400` perms = `99.33%` of $2^{18}$). In `leanVM`, `77.1%` of cycles are VM glue (`XOR`/`DEREF`/`SET`/`MUL`/`JUMP`). Committing directly to `54` $K$-elements/row (input + round-12 mid-state + routing metadata) cuts committed elements by **`3.11×` (`4.0×` padded: `128 MiB` vs `512 MiB`)**.
2. **WARP $M=8$ Linear-Time Accumulation (`ePrint 2025/753`):** Eliminates all per-leaf WHIR openings and all intermediate accumulation NTTs, linearly folding 8 child codewords into one `E256` accumulator commitment verified at L0 queries only, followed by a single terminal `CWYZ26` Affine-Combiner WHIR decider directly over WARP's committed L0 tree. *(Honest trade-off: WARP requires streaming child codewords on the aggregator node; for distributed P2P gossip across stateless hops, run WARP-$M$ locally inside each aggregator and 2-to-1 recursion across network hops.)*

**Measured Single-Binary E2E Results (`e2e_xmss`: `prove_xmss_warp -> to_bytes() -> verify_xmss_warp`, Ryzen 9 9950X CPU-only, 32 threads, `19/19` tests incl. 7 tamper rejections, zero projections):**

| Batch Config | Active Keccak-$f[1600]$ Perms | Security Level | Total CPU Prove | Standalone Verify | Verifier Perms | Exact Proof Size (`to_bytes()`) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `8 × 64 = 512` sigs | 95,232 | **100-bit QROM** | 2,451.1 ms | **25.75 ms** | 37,431 | `2,627.7 KiB` |
| `8 × 64 = 512` sigs | 95,232 | **128-bit QROM** | 2,438.8 ms | **29.37 ms** | 46,430 | `3,271.5 KiB` |
| `8 × 175 = 1,400` sigs | 260,400 | **100-bit QROM** | 4,850.0 ms | **28.11 ms** | 40,511 | `2,751.2 KiB` |
| `8 × 175 = 1,400` sigs | 260,400 | **128-bit QROM** | 4,796.9 ms | **31.65 ms** | 50,003 | `3,419.5 KiB` |
| **`8 × 1,400 = 11,200` sigs** | **2,083,200** | **100-bit QROM** | **42,885.3 ms** | **50.22 ms (`4.5 µs/sig`)** | **52,819** | **`3,061.7 KiB` (`3.06 MiB`)** |
| **`8 × 1,400 = 11,200` sigs** | **2,083,200** | **128-bit QROM** | **42,326.4 ms** | **55.47 ms (`5.0 µs/sig`)** | **64,529** | **`3,835.7 KiB` (`3.84 MiB`)** |

**Key Observations:**
- **0% prove-time penalty from 100-bit to 128-bit QROM** (`42.89 s` vs `42.33 s`), because 8-way AVX-512 Keccak-$f[1600]$ (`725.3 Mperms/s` on 9950X) completes 20-bit PoW grinding in `< 5 ms`.
- **`WARP-8` (`3.43–3.72 s`, `8.1–8.7%`) + `Terminal WHIR` (`1.44–1.57 s`, `3.4–3.7%`) are only `11.8%` of wall-clock time** for `11,200` signatures (`1 GiB` witnesses, `4 GiB` codewords). The remaining `74.8%` (`31.6–32.1 s`) is our unvectorized scalar-`E256` GKR loop (next lever: 4-way AVX-512 `VPCLMULQDQ` `E256` + Factor-641 FRS L0 to drop proof size toward `< 1 MiB`).
> **`[UPDATE_AFTER_M6]`**: *Splice in Milestone 6 AVX-512 vectorized `E256` GKR prover wall-clock and Factor-641 FRS E2E proof-size numbers here.*

---

## Part 3: Lean 4–Verified FPGA/ASIC Hardware & Machine-Checked WARP + BCS Soundness

### 3.1 Single-Source Lean 4–Verified FPGA/ASIC Hardware (`prototypes/leanvm-sparkle/`)

Every primitive in `leanVM` ($K$/$E$ binary tower multiplication, 8×8 $\mathbb{F}_2$ affine byte-maps, 6-point RMFE products, LCH Additive NTT butterflies, and Keccak-$f[1600]$) is **100% carry-free** (pure XOR/AND/wire permutations — **zero DSPs, zero carry chains**).

Unlike `lfglabs-dev/lean-silicon` (which builds a 161-cycle/mul byte-serial Tiny Tapeout scalar execution coprocessor for frozen legacy `leanVM-b` using `0x87` GHASH, off-chip BLAKE3, and handwritten SystemVerilog disconnected from Lean), we built a **single-source Lean 4.32.1 Sparkle HDL prover accelerator** targeting `leanVM`'s exact field, hash, and prover datapaths:

- **14 emitted SystemVerilog modules (`25,923` lines)** across Units 1–4 (`mul_k_pipe`, `mul_e_pipe`, `gf2p8_affine`, `gf2p8_mul`, `row_map_tile8`, `rmfe_pack_product`, 24-stage 0-gate-`rho`/`pi` `keccak_f1600_pipe` with 12-round GKR tap, `ntt_butterfly_pipe`, `fma_e_pipe`, `mac_e_pipe`), composed into `leanvm_prover_tile.sv` and a **512-bit AXI4-Stream / HBM2 Alveo U280 & AWS F2 shell (`leanvm_u280_shell.sv`)**.
- **Measured Yosys 0.70 (`synth_xilinx -family xcup`) — ZERO DSP48E2, ZERO CARRY8 across all 14 modules:**
  - `leanvm_u280_shell.sv`: **`7,341` raw UltraScale+ LUTs (~`5,500` packed `LUT6_2` = `0.42%` of Alveo U280), `1,993` `FDRE`, `0 DSP48E2`, `0 CARRY8` (`50.3 KGE` ASIC)**.
  - **Zero-LUT-overhead backpressure:** `leanvm_u280_shell.sv` (`7,341` LUTs) uses **109 fewer LUTs** than the sum of its three bare stall-free units (`7,450` LUTs) because `Signal.registerWithEnable` maps all `1,993` flip-flops directly onto UltraScale+ `FDRE` clock-enable (`CE`) pins.
  - Replicating `32×` shells (1 per Alveo U280 HBM2 pseudo-channel = full `460 GB/s` bandwidth) consumes only `~13.5%` packed LUTs, leaving `>80%` of the chip for `keccak_f1600_pipe` and `RowMaps` engines.
- **Constructive Lean 4.32.1 Proofs (`159/159` Lake jobs, `0 sorry`) & Verilator 5.052 (`12/12` PASS):**
  - `SyncPipeModel.stall_invariance_zero_drop` (`[propext]`) and `leanVMAxiShellHW_stall_stable` (`[propext, Quot.sound]` — not even `Classical.choice`!) prove **ARM AXI4-Stream §2.2.1 protocol stability** and **zero dropped / zero duplicated beats** over every arbitrary `m_axis_tready : Nat → Bool` backpressure schedule.
  - Verilator 5.052 streamed `300` randomized 512-bit beats across `12` `TLAST` packets under `286` backpressure stall cycles + `75` upstream bubble cycles (`636` cycles): `153,600/153,600` output bits bit-exact, `0` drops, `0` duplicates.
- **Full-Chip Performance (from measured Yosys netlists):**
  - **Alveo U280 FPGA (`350 MHz`, HBM2-bound):** `~36–50 ms` for `2^20` Keccak GKR (**`21–29M perms/s`**, `24–33×` M4 Max, `0` DSPs); Vivado batch TCL + 350 MHz XDC ready for Alveo U280 & AWS F2.
  - **5nm Prover ASIC (`~25.5 mm²`, `1.8 GHz`, 64 MB SRAM, 2× HBM3E, `~45 W`):** `~3.5–5.2 ms` for `2^20` Keccak GKR (**`200–300M perms/s`**, `230–345×` M4 Max).

### 3.2 Machine-Checked WARP + Fiat–Shamir BCS Soundness in Lean 4 (`formal/warp-lean/`)

To match `leanVM/formal/`'s formal-verification bar, we built `WarpLean` — an 8-module, zero-Mathlib Lean 4.32.1 development (**`~5 s` clean build**, **90 kernel-checked theorems**, verified end-to-end by `lake env leanchecker WarpLean`, **`0 sorry`**, **`0 native_decide`**, standard logical axioms `{propext, Classical.choice, Quot.sound}` only):

1. **Coding Theory & L0 Spot-Checks (`LinearCode.lean`, `SpotCheck.lean`):** Unique erasure recovery (`< d` erasures), Hamming triangle inequality, and exact finite spot-check counting `passingCount_eq_pow`.
2. **Straightline Erasure Extractor (`StraightlineExtractor.lean`):** `warp_erasure_extraction_sound`, `warp_soundness_dichotomy`, and `warp_linear_claim_consistency`.
3. **Multilinear Sumcheck (`SumcheckSoundness.lean`):** Exact Ruffini synthetic division (`evalPoly_divLinear`), finite-domain root counting (`poly_root_count_le`), and exact adaptive $\mu$-round union bound `sumcheck_union_bound` ($\le \mu \cdot d \cdot q^{\mu-1}$).
4. **Unbounded $D$-Level $M$-ary Tree Induction (`DepthInduction.lean`):** `warp_tree_erasure_induction` (constant decoding radius $e$ across arbitrary depth $D$ — zero blowup!) and additive tree union bound `warp_tree_rbr_soundness` ($E.\mathrm{totalErr} \le \frac{M^D - 1}{M - 1} \varepsilon_{\mathrm{node}}$), instantiated up to $M=8, D=4$ (**`4,096` batches = `5,734,400` `leanXMSS` signatures**, `585` internal nodes).
5. **Fiat–Shamir BCS ROM & `CDHZ25` QROM Bridge (`FiatShamirBCS.lean`):** Exact division-free classical ROM (`bcs_rom_soundness_bound`, `bcs_rom_with_grinding`) and `CDHZ25` QROM inequalities (`bcs_qrom_parameter_bridge`, `bcs_qrom_split_bridge`), proving that adding just **`+11` L0 queries** (`181 -> 192` for 100b QROM; `238 -> 249` for 128b QROM) completely absorbs the `585`-node depth-4 tree union bound for the full `5.73M`-signature tree!
6. **Verified Executable Verifier (`VerifiedVerifier.lean`):** Computable four-gate `verifyWarpStep` with proved completeness (`verifyWarpStep_complete`), soundness (`verifyWarpStep_sound`), RBR sumcheck bound (`verifyWarpStep_sumcheck_rbr_bound`), and 5 kernel-checked `by decide` smoke tests over `GF2`.

> **`[UPDATE_AFTER_M6]`**: *Splice in Track 4 Milestone 4 additional Lean 4 theorems (if expanded) here.*

---

## Summary & Open Collaboration Directions

Standard 24-round Ethereum Keccak-$f[1600]$ is not a performance compromise for Ethereum's post-quantum roadmap — it is an **engineering advantage** across consumer GPUs, 1-bit Tensor Cores, carry-free FPGAs/ASICs, and linear-time WARP accumulation at full **100–128-bit QROM**.

Four high-leverage open questions we invite the `leanEthereum` & ethresear.ch community to collaborate on:
1. **Upstream `wgpu` + CUDA `BMMA` backends into `leanEthereum/leanVM`** (preserving 100% byte-identical proof compatibility).
2. **Tight non-asymptotic constants for Goyal–Guruswami (`2025/2054`) & Li et al. (`2026/2133`)** at $s = 51$ over Factor-641 $\mathrm{GF}(2^{64})$ Binary FRS to unlock `< 280 KiB` 100-bit QROM proofs without leaving characteristic 2.
3. **Proving the slice-refinement lemma for $O(1/q)$ affine combiners at capacity** (closing the codimension-1 vs. codimension-2 obstruction between `CWYZ26` and `2025/2054`).
4. **End-to-end Vivado P&R on AWS F2 / Alveo U280 + SEC (Rungs 3–6)** for `leanvm_u280_shell.sv` and migrating our pure-`BitVec` verified compute library onto Guarded Atomic Rules + CIRCT/FIRRTL.
