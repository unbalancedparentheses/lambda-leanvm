# lambda-leanvm

A faster CPU prover for Ethereum Foundation's [**leanVM**](https://github.com/leanEthereum/leanVM). It produces **exactly the same proofs** as EF's prover, byte for byte. Separately, [`hardware-wip/`](hardware-wip/README.md) holds experimental FPGA/ASIC designs for the same prover; they are not needed for anything below.

## What we changed (and what we didn't)

**We changed only how the prover computes.** We did not change what it computes.

- **The verifier is unchanged.** Every proof is checked by EF's own, unmodified verifier (`aggregation::verify`, `verifier::verify_keccak_batch`).
- **The protocol is unchanged.** Same hash (standard 24-round Keccak-f[1600]), same field, same Fiat–Shamir transcript, same parameters, same proof format.
- **The proofs are identical.** For every run, the benchmark asserts `turbo_proof.to_bytes() == ef_proof.to_bytes()`, so not a single byte may differ. Since the bytes are equal, Turbo proofs are exactly as secure as EF's.
- **EF's code is untouched.** `repos/leanVM/` (pinned at `0884f60`) is a read-only checkout. Turbo links against it and replaces only the prover's internal hot loops.
- **CPU only.** No GPU.

So Turbo is a drop-in replacement for EF's prover. Anything that accepts EF's proofs accepts Turbo's.

## Results

All numbers are **end to end**. The benchmark calls EF's real `aggregation::aggregate` on 1,400 real leanXMSS signatures and times the whole proof. It alternates EF's prover and Turbo, verifies both proofs with EF's verifier, and compares the bytes. Every run below had 0 byte differences.

We compare against EF's **`experimental_prover`**, its fastest, heavily optimized prover.

| Machine | Rate 1/2 | Rate 1/4 | 8→1 recursion (1/2, 1/4) | Peak RAM (1/2, 1/4) |
| :--- | :---: | :---: | :---: | :---: |
| AMD Ryzen 9 9950X3D (AVX-512) | **1.20×** | **1.16×** | — | — |
| AMD Ryzen 9 9950X (AVX-512) | **1.17×** | **1.12×** | 1.16×, 1.10× | −26%, −27% |
| Intel 12th gen and later (AVX2 + GFNI) † | **1.12×** | **1.11×** | 1.09×, 1.08× | −25%, −26% |
| AMD Zen 3 (AVX2 + VPCLMULQDQ) † | **1.10×** | **1.08×** | 1.07×, 1.06× | −25%, −27% |
| Intel Haswell / Skylake (AVX2 + PCLMULQDQ) † | **1.08×** | **1.06×** | 1.08×, 1.05× | −22%, −23% |
| AMD Zen 2 (AVX2 + PCLMULQDQ) † | **1.05×** | **1.03×** | 1.08×, 1.09× | −22%, −23% |
| Intel Skylake-SP / Cascade Lake (AVX-512 without GFNI) † | **1.04×** | **1.02×** | 1.06×, 1.09× | −22%, −24% |
| Apple M5 Max (NEON), sustained | **1.03×** | **1.02×** | about 1.00× | −3%, +2% |

- **How each was measured:** the median of 10 alternating EF/Turbo warm runs (5 for the † builds; the Zen 3, Haswell, Zen 2 and Cascade Lake ones ran at a load of 5 rising to 15–22, so their speedups carry a few percent of noise, while their peak RAM does not). On the 9950X3D it's the median of 3–4 rounds × 8 warm runs. On the Mac it's sustained runs: warm runs 5–16 of each process, 6 rounds, with a 60 s cool-down between processes; its peak RAM is each prover alone in its own process (EF 3.96 vs Turbo 3.86 GiB at rate 1/2, 4.64 vs 4.72 GiB at rate 1/4, 3 rounds each). Per-run ranges are in [`notes/benchmarks.md`](notes/benchmarks.md).
- **† These rows ran on the 9950X**, built with each CPU's exact instruction set (`-C target-cpu=` `znver3` plus `+gfni` for Intel 12th gen, `cascadelake`, `znver3`, `haswell`, `znver2`). That is the code those CPUs run, but on this machine's caches and memory; it has not been measured on the CPUs themselves.
- **Against EF `stable_prover`:** Turbo is about 2.2–2.5× faster on x86.
- **Running two trees at once** (one per CCD on a 9950X) gives about 1.2–1.3× more throughput than EF.
- **The Mac** is a MacBook Pro, which hits its power limit within seconds of sustained proving. From then on what counts is the work per proof, and on NEON Turbo's Keccak GKR does the same work as EF's.

## How it gets faster

A proof spends most of its time in a few phases. Turbo rewrites the inner loops of each phase, and the output stays the same.

### 1. Merkle hashing and NTT (PCS commit)
- **x86:** 8 Keccak permutations at once in AVX-512 registers, with no register spills. Leaf hashers are specialized for the exact leaf sizes leanVM uses. The NTT is fused with the hashing.
- **Mac:** 3 Keccak permutations at once on the fast cores (2 in NEON registers using ARM's SHA3 instructions, 1 on the scalar units, which would otherwise sit idle). The efficiency cores run 2 at a time. The NTT is EF's own, compiled into Turbo from EF's unchanged sources so that Turbo's leaf hashing runs inside its deep pass, while the rows are in cache (EF keeps that entry point private). The committed Keccak states are built on the same NEON permutation (14 → 3.5 ms).

### 2. Keccak GKR (the largest phase)
- **x86:** register-resident kernels, GFNI byte-matrix instructions, and a char-2 identity that saves 20% of the multiplications in one sum.
- **Mac:** a faithful port of EF's GKR prover to NEON. The core GF(2) matrix multiply uses ARM's three-way XOR (`EOR3`), which makes it 15% faster per block.

### 3. Less memory traffic (x86)
- **Keccak witness:** stores every 3rd round and recomputes the others in registers, so it needs about 3× less memory.
- **PCS:** the first two folding rounds are fused, which removes a 208–416 MiB write to DRAM and the read back.
- **Buffers:** reused between proofs, so pages are already mapped (no page-fault stalls).
- **Keccak GKR cache locality:** each layer's Product, Skip and Tables passes (and the Tail after Tables) hand every L3 domain (CCD) the same share of the witness blocks, sized by its L3, so the blocks a CCD read in one pass are still in its L3 for the next (`leanvm-cpu-turbo/src/l3.rs`). On the 9950X3D (96 + 32 MiB L3) this cuts the Keccak GKR by ~7–10%.

### 4. Bus GKR (x86)
- Two sumcheck rounds per pass over memory instead of one.
- Accumulators stay unreduced until the end, which removes 67% of field reductions.

### 5. Pipeline (all platforms)
- For 8→1 trees, 2–4 workers run continuously, each pinned to a cache domain (CCD on AMD). Recursion jobs go first, and start times are staggered so workers don't hit the same phase at once. This gives 10–15% more sustained throughput.

## Platform support

| Part of the prover | x86 AVX-512 + GFNI + VPCLMULQDQ (Zen 4+, Ice Lake+) | x86 AVX2 + GFNI (Intel 12th gen+) | x86 AVX2 + PCLMULQDQ (Haswell+, Skylake-SP/Cascade Lake, Zen 1–3, Intel Macs) | Apple Silicon | Other CPUs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PCS commit/open and Merkle hashing | Turbo | Turbo (EF's 4-way Keccak) | Turbo (EF's 4-way Keccak) | Turbo | EF's code |
| NTT | Turbo | EF's code | EF's code | EF's code, fused with Turbo's hashing | EF's code |
| Keccak GKR, Keccak witness | Turbo | Turbo | Turbo GKR (port of EF's carry-less one), Turbo's checkpointed witness | Turbo GKR (NEON port), EF's witness | EF's code |
| Bus GKR | Turbo | Turbo | Turbo | EF's code | EF's code |
| Pipeline | Turbo | Turbo | Turbo | Turbo | Turbo |

- **How the AVX2 paths work:** Turbo's AVX-512 kernels are compiled for AVX2 against [`src/simd512.rs`](leanvm-cpu-turbo/src/simd512.rs), which provides each AVX-512 instruction they use, with the same semantics, over two 256-bit registers. Carry-less multiply uses 256-bit VPCLMULQDQ where the CPU has it, otherwise four 128-bit PCLMULQDQs.
- **AVX2 safety:** the AVX2 path provides only named AVX2/PCLMULQDQ/GFNI instructions, so no AVX-512 instruction can reach a CPU without it. A disassembly of the AVX2 binaries finds AVX-512 instructions only in EF's Keccak, which checks the CPU at run time before using them.
- **Any CPU:** where a column says "EF's code", Turbo calls EF's implementation, so it runs and is byte-identical everywhere.
- **How it's chosen:** `leanvm-cpu-turbo/build.rs` picks the path at build time. AVX-512 needs AVX-512F/BW, GFNI and VPCLMULQDQ; AVX-512 CPUs without them (Skylake-SP, Cascade Lake) take the AVX2 path. The AVX2 path needs AVX2 and PCLMULQDQ; with GFNI it takes Turbo's GFNI Keccak GKR, and without it Turbo's port of EF's carry-less Keccak GKR (the same one the NEON path uses). Both read Turbo's checkpointed witness. Apple Silicon needs the AES and SHA3 extensions.

## Run it

```bash
./scripts/setup.sh                 # clones EF's leanVM (read-only) into repos/
./scripts/bench.sh --quick         # quick comparison table
./scripts/bench.sh --xmss          # full leanXMSS benchmark, rates 1/2 and 1/4
./scripts/build_pgo.sh && ./scripts/bench.sh --xmss --pgo   # profile-guided build
./scripts/bench_matrix.py          # every CPU target this machine can run, 10 repeats each -> notes/benchmarks.md
```

`bench_matrix.py` builds the benchmark once per CPU target (`--list` shows them: this machine's native build, and on x86 also builds for Intel 12th gen+, Zen 3, Skylake-SP/Cascade Lake, Haswell/Skylake and Zen 2). It skips any target this machine can't run, waits for the machine to be quiet (`--max-load`, default 3), and writes a summary table plus every target's full table.

Or run the end-to-end benchmark directly:

```bash
cd leanvm-cpu-turbo
cargo run --release -p lean_vm_turbo --bin leanvm_xmss_turbo                 # 1,400 signatures, rate 1/4
RATE=1 cargo run --release -p lean_vm_turbo --bin leanvm_xmss_turbo          # rate 1/2
RECURSION=1 cargo run --release -p lean_vm_turbo --bin leanvm_xmss_turbo     # 8→1 recursion
PHASES=1 cargo run --release -p lean_vm_turbo --bin leanvm_xmss_turbo        # per-phase timings
```

Each run fails if either proof fails EF's verifier or if a single byte differs from EF's proof.

## Hardware (work in progress, `hardware-wip/`)

An experimental hardware version of parts of Turbo's prover, written in Lean 4 with [`lambda-hdl`](https://github.com/unbalancedparentheses/lambda-hdl). It is independent of the CPU prover and **has not run on a real FPGA yet**.
- **Done:** formal proofs (Lean kernel theorems, Z3, unbounded ABC equivalence checks), Verilator simulation bit-exact against EF and the live Rust prover, Lattice ECP5 place-and-route (up to 363 MHz), SkyWater sky130 synthesis.
- **Not done:** the AWS F2 (Xilinx VU47P) build has not closed timing, so no bitstream exists and nothing has been measured on silicon.

Details and full status: [`hardware-wip/README.md`](hardware-wip/README.md).

## More

- [`ARCHITECTURE.md`](ARCHITECTURE.md): which EF file each Turbo file replaces, and where each optimization lives.
- [`upstream-prs/`](upstream-prs/README.md): 5 small patches ready to send to EF's leanVM.
- [`notes/benchmarks.md`](notes/benchmarks.md): the full benchmark tables, with per-run ranges.

## Repository layout

```text
leanvm-cpu-turbo/   the Turbo CPU prover (Rust)
hardware-wip/       experimental FPGA/ASIC designs (Lean 4 / lambda-hdl), not on silicon yet
upstream-prs/       patches for EF's leanVM
scripts/            setup, benchmarks, PGO build
notes/              benchmark tables
repos/              EF's leanVM, read-only (gitignored)
```

## License

MIT or Apache-2.0, matching leanVM.
