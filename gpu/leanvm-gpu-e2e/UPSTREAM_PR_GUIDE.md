# Upstream Integration Guide: Portable GPU (`wgpu`) & CUDA `BMMA` Backend for EF `leanVM`

This guide explains how Ethereum Foundation engineers and contributors can integrate our **100% proof-compatible, byte-for-byte identical GPU prover** into [`leanEthereum/leanVM`](https://github.com/leanEthereum/leanVM) with **zero verifier changes** and **zero protocol changes**.

---

## 1. Compatibility Guarantee

Every proof emitted by the GPU backend is **100% byte-for-byte identical** to `leanVM`'s native CPU prover and passes EF's unmodified `verifier::verify_keccak_batch`:

| Batch (`depth=12`, `rate=1/2`) | Proof Size | `verifier::verify_keccak_batch` | `gpu_proof.to_bytes() == cpu_proof.to_bytes()` |
| :--- | ---: | :---: | :---: |
| `KECCAK_N_LOG=14` (16,384 perms) | 213,248 B (208.2 KiB) | **PASS** (3.67 ms) | **0 byte diffs** |
| `KECCAK_N_LOG=16` (65,536 perms) | 234,332 B (228.8 KiB) | **PASS** (3.87 ms) | **0 byte diffs** |
| `KECCAK_N_LOG=20` (1,048,576 perms) | 288,800 B (282.0 KiB) | **PASS** (4.66 ms) | **0 byte diffs** |

At `KECCAK_N_LOG=20` (1,048,576 Keccak-f[1600] permutations), the portable `wgpu` backend runs in **`899.2–902.3 ms` (`1.16M perms/s`)** on a **$350 AMD RX 9060 XT (16 GiB, RADV GFX1200)** — beating EF's **16-core AMD Ryzen 9 9950X (`920.8 ms`)** and **Apple M4 Max (`1,206.6 ms`, `1.34×` faster)** using 100% core WebGPU WGSL (`<= 30 KiB` LDS, `<= 2.00 GiB` storage bindings, zero vendor extensions).

---

## 2. Clean Crate & Trait Boundary for `leanVM`

Our prototype is intentionally split into **two cleanly decoupled crates** so upstreaming into `repos/leanVM` requires minimal glue:

1. **Standalone GPU Kernel Crate (`prototypes/leanvm-gpu/` -> upstream `crates/experimental_prover/gpu_backend/`):**
   - **Zero dependencies** on `leanVM` internals (`wgpu = "30.0.2"`, `pollster`, `bytemuck`, `rayon`).
   - Pure core WebGPU WGSL compute shaders (`src/*.wgsl`):
     - `witness.wgsl` — 25-round bit-sliced Keccak-f[1600] witness (`slab0/1/2`) + lane-major `committed` & `outputs` in VRAM.
     - `ntt.wgsl` — Binary Additive NTT (`transpose_replicate`, `replicate_interleaved`, `M4RI-4`-accelerated `ntt_stage` `D<=7` & 32-lane coalesced `ntt_stage_w32` `D<=5`, plus transposed `ntt_transpose_f128_stage` & `ntt_coset_fold_inplace` for WHIR `induce_basis_via_ntt`).
     - `merkle.wgsl` — Single-pass Ethereum Keccak-256 `CutTree` (`hash_leaves`, `hash_level`, `hash_level_flat`).
     - `mle_lanes.wgsl` — VRAM-resident multi-lane MLE evaluation (`mle_lanes_f64`) for `ood_sample` & `OutputClaim`, plus VRAM-resident `fold_packs_f64` for `open_inputs`.
     - `pack_products_v4_resident.wgsl` + `reduce_partials.wgsl` — `SoA64` Dual-Block `M4RI-8` `Layer::pack_products` (`10.2 ms/layer` = `127 TOPS-bit`).
     - `skip_sums_bs.wgsl` — 32-wide bit-sliced 24-point $\mathrm{GF}(2^8)$ CRT + Linear-Deferred Karatsuba `Layer::skip_sums` (`32.1 ms/layer`, `15.94 KiB` LDS = 4 WGs/CU).
     - `table_maps.wgsl` — Direct-`F128` isomorphic `Layer::table` (`RowMaps::rows`).
     - `round_quad.wgsl` — Direct-`F128` 128-thread 1-pass 8-way LDS `Round::quad_sums` (`main_f128`).
     - `round_fold.wgsl` — Direct-`F128` `SoA64` `M4RI-8` `Round::fold`.
     - `whir_l0.wgsl` — Complete VRAM-resident WHIR stacked opening (`build_eq_f128`, `M4RI-8` `project_f64_l0`, `project_f64_pts_l0`, `fold_f64_to_f128`, `Batched-M4RI-4` `project_xf_f128`, `fold_f128`, `lift_w_l0`, `dot_f128`, `glue_w`, `dense_table`, `dense_fold`).
   - Exposes `GpuPipeline` + persistent `GpuE2eWorkspace` (eliminating per-proof `vkAllocateMemory` and WebGPU's `6.63 GiB` `vkCmdFillBuffer` zero-initialization!).

2. **Protocol Adapter (`prototypes/leanvm-gpu-e2e/src/{gkr_gpu.rs, whir_gpu.rs}` -> upstream feature-gated `#[cfg(feature = "gpu")]`):**
   - `gkr_gpu::prove_keccak_batch_gpu`: Drop-in replacement for the `Witness::generate` + `pcs::whir::commit` + `OutputClaim` + `witness.prove` + `open_batch_mixed_whir_stacked` pipeline.
   - `whir_gpu::open_batch_mixed_whir_stacked_gpu`: Drop-in replacement for `pcs::stack_open::open_batch_mixed_whir_stacked`, reading directly from VRAM `committed_buf` and L0 `cw_buf` + `CutTree`.

### Suggested Upstream Trait Boundary

In `crates/experimental_prover/`, a single optional Cargo feature (`--features gpu-wgpu` and/or `--features gpu-cuda-bmma`) can dispatch behind a thin trait:

```rust
pub trait KeccakBatchBackend {
    fn prove_keccak_batch(
        &self,
        label: &[u8],
        n_log: usize,
        depth: usize,
        log_inv_rate: usize,
        inputs: &[[u64; STATE_LANES]],
    ) -> verifier::Proof;
}
```

- **Default (`cpu`):** Existing AVX-512 GFNI / NEON backend (zero new dependencies).
- **`--features gpu-wgpu`:** Portable Vulkan / Metal / DX12 backend (`prototypes/leanvm-gpu` + `gkr_gpu.rs` + `whir_gpu.rs`), works on AMD RDNA 3/4, NVIDIA RTX, Apple Silicon Metal, and Intel Arc out of the box.
- **`--features gpu-cuda-bmma`:** Native NVIDIA CUDA 1-bit `BMMA` tensor-core backend (`prototypes/leanvm-cuda-bmma/`, PTX `mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc`, `sm_89`/`sm_90`/`sm_120`), accelerating the `pack_products` / `skip_sums` / `table_maps` / `round_fold` $\mathbb{F}_2$ matrix-multiply kernels by an additional **`8–15×`** on RTX 4090 / H100 / RTX 5090 (projected **`~95–150 ms`** end-to-end at `N_LOG=20`, **`7–10M perms/s`**!).

---

## 3. Critical Upstream Engineering Notes

1. **Direct-`F128` Ring Isomorphism for GKR Tail Sumcheck:**
   Because $\mathrm{PowerField} \to \mathbb{F}_{2^{128}}$ (`eval_s`) is a ring homomorphism, storing `F128` directly in `table_a`/`table_b` via `build_table_m4ri8_lut_f128` and `build_f128_mul_m4ri8_lut` eliminates 100% of `poly_eval_s` lookups in `round_quad` and cuts `fold` LUT builds by 10× while remaining **100% bit-identical**.
2. **Zero-`vkCmdFillBuffer` Persistent Workspace (`GpuE2eWorkspace`):**
   WebGPU mandates zero-initializing every newly created `wgpu::Buffer` before first shader access. At `N_LOG=20`, allocating `slab0/1/2` (4.88 GiB) + `committed` (400 MiB) + `outputs` (200 MiB) + `cw_buf` (896 MiB) + `layer_sc` (256 MiB) fresh per proof forces **6.63 GiB of wasted `vkCmdFillBuffer`** (`~21 ms` at 320 GB/s). Reusing `GpuE2eWorkspace` across proofs eliminates both `vkAllocateMemory` and `vkCmdFillBuffer` completely (total VRAM footprint `~7.3 GiB`, fits on any 12–16 GiB consumer GPU).
3. **Zero-PCIe Resident Pipeline:**
   The ONLY large PCIe transfer is the initial `200 MiB` Keccak inputs upload (`8.4 ms` via cached `inputs_buf` + `rayon` parallel `queue.write_buffer_with`). `committed_buf` (400 MiB), `outputs_buf` (200 MiB), `witness` slabs (4.88 GiB), and `cw_buf` (896 MiB) **never cross PCIe back to CPU**; only `<= 156 KiB` sumcheck projections and `~255 KiB` opened Merkle rows/paths are read back.
4. **CPU Tail Sumcheck Cutoff (`dst_rows <= 8`):**
   Switching the last 2–3 tiny GKR folds (`<= 8` rows, `<= 200 KiB`) to CPU eliminates 24 tiny Vulkan fence roundtrips per proof.

---

## 4. Exact Build & Verification Commands

### Prerequisites
- Rust toolchain (nightly/2024 edition matching `repos/leanVM`)
- Vulkan driver (`RADV` on AMD Linux, NVIDIA Vulkan on Linux/Windows, or Metal on macOS)
- On NixOS, point `LD_LIBRARY_PATH` at `vulkan-loader` and `/run/opengl-driver/lib`:
  ```bash
  VULKAN_DIR=$(ls -d /nix/store/*vulkan-loader*/lib | head -n 1)
  export LD_LIBRARY_PATH="${VULKAN_DIR}:/run/opengl-driver/lib"
  ```

### 1. Run Full End-to-End Byte-Identical Proof Verification (`N_LOG=14, 16, 20`)
```bash
cd prototypes/leanvm-gpu-e2e
RUSTFLAGS="-C target-cpu=native" cargo build --release
./target/release/leanvm-gpu-e2e
```
This runs both the GPU prover and EF's native CPU prover at `N_LOG=14`, `16`, and `20`, asserting:
- `verifier::verify_keccak_batch(&iv, n_log, depth, log_inv_rate, &gpu_proof).is_ok()`
- `gpu_proof.to_bytes() == cpu_proof.to_bytes()` (0 byte diffs)

### 2. Fast `N_LOG=20` GPU Benchmark with Detailed WHIR Profiling
```bash
BENCH_ONLY_N20=1 PROFILE_DETAIL=1 ./target/release/leanvm-gpu-e2e
```

### 3. Run Standalone Kernel Verification (`prototypes/leanvm-gpu`, zero `leanVM` deps)
```bash
cd prototypes/leanvm-gpu
cargo build --release
./target/release/leanvm-gpu
```

### 4. Run CUDA `BMMA` Verification & Benchmark (on NVIDIA `sm_89`/`sm_90`/`sm_120`, or CPU emulator locally)
```bash
cd prototypes/leanvm-cuda-bmma
make test       # 100% bit-exact C++ warp-lane BMMA emulator (no GPU required)
make bench      # Native nvcc benchmark on RTX 4090 / H100 / RTX 5090
```
