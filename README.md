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

All numbers are **end to end**. The benchmark calls EF's real `aggregation::aggregate` on 1,400 real leanXMSS signatures and times the whole proof. It runs once with EF's prover and once with Turbo, verifies both proofs, and compares the bytes.

We compare against EF's **`experimental_prover`**, its fastest, heavily optimized prover. EF's **`stable_prover`** is shown for reference.

Measured 2026-11-29: median of 3–4 alternating EF/Turbo rounds × 8 warm runs, 0 byte differences:

| Machine | Rate | EF `stable` | EF `experimental` | **Turbo** | **Turbo vs `experimental`** |
| :--- | :---: | ---: | ---: | ---: | :---: |
| AMD Ryzen 9 9950X3D (x86, AVX-512) | 1/2 | 1.111 s | 0.551 s | **0.460 s** | **1.20× faster** |
| AMD Ryzen 9 9950X3D (x86, AVX-512) | 1/4 | 1.457 s | 0.650 s | **0.562 s** | **1.16× faster** |
| Apple M5 Max (ARM, NEON), sustained | 1/2 | — | 0.738 s | **0.718 s** | **1.03× faster** |
| Apple M5 Max (ARM, NEON), sustained | 1/4 | — | 0.960 s | **0.939 s** | **1.02× faster** |

- **Against EF `stable`:** Turbo is about 2.2–2.5× faster on x86.
- **Memory:** Turbo uses about 26–28% less peak RAM on x86.

A 10-repeat rerun on both a 9950X and a 9950X3D, with per-run ranges, is in [`notes/benchmark-2026-11-29.md`](notes/benchmark-2026-11-29.md): warm speedups of 1.14–1.17× at rate 1/2 and 1.10–1.13× at rate 1/4, with Turbo faster in every one of the paired runs. Earlier, longer runs on a Ryzen 9 9950X, including multi-worker pipelines, are in [`notes/live-cpu-benchmark-9950x.md`](notes/live-cpu-benchmark-9950x.md) and [`notes/milestones/`](notes/milestones/).

### x86 without AVX-512 (AVX2)

Most x86 machines in use have AVX2 but not AVX-512. Turbo's AVX-512 kernels also build for them, on an AVX2 version of the same instructions (`leanvm-cpu-turbo/src/simd512.rs`). Measured 2026-11-30 on the 9950X, with builds for each CPU's exact feature set (`-C target-cpu=znver3`, and `znver3` plus GFNI, which is Alder Lake's set). They are not yet confirmed on those CPUs themselves. Each figure is the median of 10 alternating EF/Turbo warm runs, with 0 byte differences:

| Build for | Rate 1/2 leaf | Rate 1/2 recursion | Rate 1/4 leaf | Rate 1/4 recursion | Peak RAM (1/2, 1/4) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| AMD Zen 3 (AVX2 + VPCLMULQDQ) | **1.07×** | 1.06× | **1.08×** | 1.09× | −7%, −6% |
| Intel 12th gen and later (AVX2 + VPCLMULQDQ + GFNI) | **1.09×** | 1.09× | **1.10×** | 1.12× | −25%, −28% |

Before this, Turbo ran 3–7% *slower* than EF on AVX2. It fell back to scalar Bus GKR code, while EF has vectorized AVX2 kernels for that phase. Per-run ranges are in [`notes/benchmark-2026-11-29.md`](notes/benchmark-2026-11-29.md).

**Why the Mac gains so little:** the M5 Max here is a MacBook Pro, and sustained proving hits its power limit within a few seconds. The Mac rows are therefore sustained numbers: the median of warm runs 5–16 of a 16-run process, 6 alternating EF/Turbo rounds with a 60 s cool-down before each process. On a cool chip Turbo's first warm run is 10–15% faster than EF's, but once the chip throttles what counts is the work per proof, and on NEON Turbo's Keccak GKR does EF's work (the kernels are at their PMULL and Keccak-latency bounds). Turbo's sustained lead comes from removing work and serial stretches around them. 8→1 recursion is a tie (Turbo 0.98–1.01× EF): its larger Bus phase runs at EF's speed. An earlier Mac measurement of 1.10–1.14× most likely caught EF throttled and Turbo cool; it does not hold up in sustained runs, so it is withdrawn.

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

| Part of the prover | x86 with AVX-512 | x86 AVX2 + GFNI (Intel 12th gen+) | x86 AVX2 (Zen 3) | Apple Silicon | Other CPUs (Zen 2 and older, Haswell/Skylake, Intel Mac) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PCS commit/open and Merkle hashing | Turbo | Turbo (EF's 4-way Keccak) | Turbo (EF's 4-way Keccak) | Turbo | EF's code |
| NTT | Turbo | EF's code | EF's code | EF's code, fused with Turbo's hashing | EF's code |
| Keccak GKR, Keccak witness | Turbo | Turbo | EF's code | Turbo GKR (NEON port), EF's witness | EF's code |
| Bus GKR | Turbo | Turbo | Turbo | EF's code | EF's code |
| Pipeline | Turbo | Turbo | Turbo | Turbo | Turbo |

- **Why x86 gains more:** the x86-only parts speed up phases that are memory-bound on x86. The Mac's memory is fast enough that EF already runs those phases quickly there.
- **Any CPU:** where a column says "EF's code", Turbo calls EF's implementation, so it runs and is byte-identical everywhere.
- **How it's chosen:** `leanvm-cpu-turbo/build.rs` picks the path at build time. AVX-512 needs AVX-512F/BW, GFNI and VPCLMULQDQ. The AVX2 path needs AVX2, PCLMULQDQ and VPCLMULQDQ, and with GFNI also takes the Keccak GKR and witness. Apple Silicon needs the AES and SHA3 extensions.
- **AVX2 safety:** the AVX2 path provides only named AVX2/GFNI instructions, so no AVX-512 instruction can reach an AVX2-only CPU. A disassembly of the AVX2 binaries finds AVX-512 instructions only in EF's Keccak, which checks the CPU at run time before using them.

**Tried and rejected on the Mac** (measured, not worth it):
- **SME matrix unit:** at most 3% gain, because the unit is shared by a whole cluster of cores.
- **More Keccak states per core:** spills registers.
- **Hybrid hashing on the efficiency cores:** slower.
- **Porting the x86 witness and Bus GKR code:** EF already runs those phases fast on the Mac.
- **EF's whole PCS (commit + open) in place of Turbo's:** ties at rate 1/2, 2–5% slower at rate 1/4 (EF's commit allocates its codeword each proof).
- **EF's Keccak GKR in place of the NEON port, or 2-way Keccak only on the fast cores:** no sustained difference beyond noise.
- **Splitting SHA3 instructions (`BCAX` → `BIC`+`EOR`, `XAR` → `EOR`+`SHL`+`SRI`):** no change; the NEON Keccak is latency-bound, about 57 ns a state either way.

## Run it

```bash
./scripts/setup.sh                 # clones EF's leanVM (read-only) into repos/
./scripts/bench.sh --quick         # quick comparison table
./scripts/bench.sh --xmss          # full leanXMSS benchmark, rates 1/2 and 1/4
./scripts/build_pgo.sh && ./scripts/bench.sh --xmss --pgo   # profile-guided build
```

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
- [`notes/milestones/`](notes/milestones/): the history of each optimization round.

## Repository layout

```text
leanvm-cpu-turbo/   the Turbo CPU prover (Rust)
hardware-wip/       experimental FPGA/ASIC designs (Lean 4 / lambda-hdl), not on silicon yet
upstream-prs/       patches for EF's leanVM
scripts/            setup, benchmarks, PGO build
notes/              benchmark logs and milestone reports
repos/              EF's leanVM, read-only (gitignored)
```

## License

MIT or Apache-2.0, matching leanVM.
