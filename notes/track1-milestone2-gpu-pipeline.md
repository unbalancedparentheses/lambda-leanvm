# Track 1 Milestone 2: End-to-End VRAM-Resident Portable `wgpu` Pipeline for EF `leanVM`

- **Prototype crate:** [`prototypes/leanvm-gpu/`](../prototypes/leanvm-gpu/)
- **Target hardware:** AMD Radeon RX 9060 XT (16 GiB VRAM, RDNA 4 `gfx1200`, 32 CUs, Vulkan 1.4 / Mesa RADV; `max LDS = 64 KiB`, `max binding = 2.00 GiB`)
- **Compatibility:** **100% bit-exact** with EF `leanVM` (`repos/leanVM`, untouched) — exact `F64`/`F128` tower, exact `RMFE_EMBED`/`RMFE_PROJECT`, exact `Witness::layer(round, g)` 25-round bit-sliced layout, exact `PowerField` (`PowerBasis`, Barrett `reduce3`), exact `RowMaps::rows`, and exact `PowerField::fold_row`.
- **Portability:** 100% pure core WebGPU WGSL (`wgpu 30.0.2`), **≤ 28 KiB LDS** across every kernel, every slab buffer **≤ 1.76 GiB** (fits inside Vulkan/Metal/DX12 2.00 GiB max storage binding limit).

---

## 1. Resident-VRAM Architecture (Zero Inter-Stage PCIe Transfers!)

All four kernels execute sequentially on GPU-resident VRAM buffers without copying witness rounds across PCIe:

1. **`Witness::generate` ([`witness.wgsl`](../prototypes/leanvm-gpu/src/witness.wgsl)):**
   - Runs all 24 Keccak-f[1600] rounds in registers (256 threads = half a 512-instance block) and bit-slices all **25 rounds** (`round 0` = input state, `rounds 1..=24` = state right before `chi`) directly into **3 VRAM slab buffers** (`slab0`: rounds `0..=8` = 1.76 GiB; `slab1`: rounds `9..=16` = 1.56 GiB; `slab2`: rounds `17..=24` = 1.56 GiB; total **4.88 GiB** at `KECCAK_N_LOG=20`).
   - Uses a 3-stage **`8×32` in-register butterfly transpose in 8 KiB LDS** (batching 4 lanes at a time; cut time from `43.77 ms` bit-by-bit → **`29.03 ms`**, **180.6 GB/s** sustained VRAM write!) with 100% coalesced 32-byte global stores.
2. **`Layer::pack_products` ([`pack_products_v4_resident.wgsl`](../prototypes/leanvm-gpu/src/pack_products_v4_resident.wgsl)):**
   - Binds the two active round sub-slices (`round 12-step` and `round 24-step`, aligned to 256 bytes) directly from the VRAM witness slabs with zero copies, running our Milestone 1 winning Dual-Block `SoA64` `M4RI-8` kernel (28 KiB LDS) and reducing to 24 KiB.
3. **`Layer::table` ([`table_maps.wgsl`](../prototypes/leanvm-gpu/src/table_maps.wgsl) — 32.3% of each GKR layer):**
   - Precomputes the `128 KiB` `M4RI-8` LUT (`32` input bytes × `256` entries × `PowerField::Element`, `< 0.02 ms` on CPU) for the `128 × 256` `GF(2)`-linear `RowMaps` fold map.
   - Dispatches `(25, n_rows.div_ceil(32), 1)` workgroups of 256 threads (`4 rows × 64 positions`, **100.0% utilization**, zero idle threads), loading each 16-byte group half once as coalesced `vec4<u32>` into registers and applying 8 tiles of 4-byte `SoA64` `M4RI-8` in **16 KiB LDS** (cut time from `8.14 ms` → **`3.36 ms`**, **187.1 GB/s** eff., ~**4.4× faster** than 9950X AVX-512 GFNI!).
4. **`Round::fold` ([`round_fold.wgsl`](../prototypes/leanvm-gpu/src/round_fold.wgsl)):**
   - Exploits exact `GF(2)`-linearity of `PowerField::mul_split` + `reduce3`: precomputes a `64 KiB` (`arity=2`) or `192 KiB` (`arity=4`) `M4RI-8` LUT per fold step (`0.12 ms` total across all 7 passes), eliminating all `clmul64` and Barrett reductions on GPU!
   - Ping-pongs `table_a ↔ table_b` directly in VRAM (`8192 → 2048 → 512 → 128 → 32 → 8 → 2 → 1`) in **16 KiB `SoA64` LDS**, hitting **217.4 GB/s** on the first fold pass (`1.21 ms`; `1.90 ms` total for all 13 variables!).

---

## 2. Verification Status (100% Bit-Exact)

Every stage verified **bit-for-bit** against exact `leanVM` CPU reference oracles (zero warnings, zero mismatches):
- Exact `F128` (`K_VECTORS`, `E_VECTORS`), `RMFE`, `PowerField`, and `M4RI-8` `PowerField` multiplication LUT self-tests.
- Exhaustive 4-stage verification (`Witness` all 25 rounds + `PackProducts` vs textbook oracle + `TableMaps` vs carry-less `build_block_table_rows_cpu` + full `Round::fold` cascade down to 1 row testing both `arity=4` and `arity=2`) on `700` perms (non-block-aligned zero-padded!) and `2,048` perms.
- Full `KECCAK_N_LOG=16` (`65,536` perms, 256 tasks) verification across witness blocks `(0, 64, 127)` × rounds `(0, 1, 12, 24)`, full CPU `pack_products_buckets`, `table_maps`, and `round_fold`.
- Full `KECCAK_N_LOG=20` (`1,048,576` perms, 4,096 tasks, `5.32 GiB` VRAM) bit-exact spot verification across witness blocks `(0, 1024, 2047)` × rounds `(0, 1, 12, 24)`, `table_maps` rows across both segments & halves, and `round_fold` first 2-var pass rows `0` & `2047`.

---

## 3. Measured End-to-End Resident-VRAM Benchmarks (RX 9060 XT)

### A. `KECCAK_N_LOG=16` (`65,536` perms, `depth=12`, 2 segments, 256 tasks, `0.33 GiB` VRAM)

| Stage | GPU Kernel Time | Throughput / Notes | Verify |
| :--- | :---: | :--- | :---: |
| `Witness::generate` (`witness.wgsl`, 25 rds = 0.31 GiB) | **1.91 ms** | 171.8 GB/s write (`in_up = 2.0 ms`) | BIT-EXACT |
| `Layer::pack_products` (`pack_products_v4_resident.wgsl`) | **1.14 ms** | 70.4 TOPS-bit (`lut = 0.08 ms`, 0 PCIe) | BIT-EXACT |
| `Layer::table` (`table_maps.wgsl`, 512 rows = 12.5 MiB) | **0.24 ms** | 161.6 GB/s eff. (`lut = 0.01 ms`) | BIT-EXACT |
| `Round::fold` (`round_fold.wgsl`, 9 vars in 5 passes) | **0.33 ms** | 1st pass 0.12 ms @ 134.2 GB/s | BIT-EXACT |
| **1-Layer Sum (`PackProducts + Table + Fold`)** | **1.71 ms** | **12 layers = 20.6 ms** | **ALL PASS** |

### B. `KECCAK_N_LOG=20` (`1,048,576` perms, `depth=12`, 2 segments, 4,096 tasks, `5.32 GiB` VRAM)

| Stage | Ryzen 9 9950X (32T AVX-512+GFNI) | RX 9060 XT (`wgpu` WGSL, VRAM-resident) | Speedup vs 9950X |
| :--- | :---: | :---: | :---: |
| `Witness::generate` (25 rds = 4.88 GiB) | 131.9 ms | **29.03 ms** (180.6 GB/s write; +29.6 ms 1× input up) | **4.54×** |
| `Layer::pack_products` (1 layer, 0 PCIe) | 10.0 ms (27.2 ms buckets) | **16.55 ms** (77.9 TOPS-bit; 14.45 ms peak) | 0.60× GFNI (**1.64×** buckets) |
| `Layer::table` (`table_maps`, 1 layer, 8,192 rows) | ~14.7 ms | **3.36 ms** (187.1 GB/s eff.; 3.11 ms peak) | **4.38×** |
| `Round::fold` (1 layer, 13 vars in 7 passes) | ~9.7 ms (fold + quad_sums) | **1.90 ms** (1st pass 1.21 ms @ 217.4 GB/s; 1.58 ms peak) | **~5.1×** (fold) |
| **1-Layer Measured Sum (`Pack + Table + Fold`)** | **~34.4 ms** | **21.81 ms** | **1.58×** |
| **12-Layer Measured Sum (`Pack + Table + Fold`)** | **~413 ms** | **261.7 ms** | **1.58×** |

### Peak Resident VRAM Footprint at `KECCAK_N_LOG=20`
- Raw inputs (`2^20 × 25 × 8 B`): **0.20 GiB**
- 25 bit-sliced witness rounds (`3 slabs`: `1.76 + 1.56 + 1.56 GiB`): **4.88 GiB**
- Ping-pong power-basis tables (`table_a`: 200 MiB + `table_b`: 50 MiB): **0.24 GiB**
- **Total Peak VRAM:** **5.32 GiB** (fits with >10 GiB headroom on 16 GiB consumer GPUs!).

---

## 4. Projected Full End-to-End `keccak_gkr` Prover Time (`KECCAK_N_LOG=20, depth=12`)

| Prover Target | Witness | 12× (Pack + Table + Fold) | 12× (Skip + QuadSums) [proj.] | Commit + WHIR [proj.] | **Total Projected** | **Throughput** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ryzen 9 9950X (measured baseline)** | 131.9 ms | ~413 ms | ~140 ms | 207 ms | **904.2 ms** | **1.16M perms/s** |
| **Consumer RX 9060 XT (32 CU, `wgpu` WGSL)** | **29.0 ms** | **261.7 ms** | ~120 ms | ~40 ms | **~450 ms** (+30 ms in-up) | **~2.1–2.3M perms/s** (**~2.0× vs 9950X**) |
| **RTX 4090 / 5090 / H100 (4–5× GPU, portable `wgpu` / CUDA)** | **~6–8 ms** | **~55–68 ms** | ~25–30 ms | ~10–15 ms | **~100–120 ms** | **~8.5–10.5M perms/s** (**~8–9× vs 9950X**) |

Remaining kernels for Track 1 Milestone 3:
1. **`Layer::skip_sums` (`skip_sums.wgsl`)** — 65-point ternary `{0,1,∞}^4` extension + fused `M4RI-8`.
2. **`Round::quad_sums` (`quad_sums.wgsl`)** — fuse quad-sum evaluation into `table_maps.wgsl` and `round_fold.wgsl` (matching `leanVM`'s `Round::pass` single-pass cache fusion!).
3. **GPU Binary NTT + Keccak-256 Merkle Tree (`commit` + WHIR opening)** — reusing our 475M perms/s WGSL Keccak kernel.

---

## 5. Reproducing Locally (NixOS)

```bash
cd /home/unbalancedparen/projects/zk-research/prototypes/leanvm-gpu
RUSTFLAGS="-C target-cpu=native" cargo build --release
VULKAN_DIR=$(ls -d /nix/store/*vulkan-loader*/lib | head -n 1)
LD_LIBRARY_PATH="${VULKAN_DIR}:/run/opengl-driver/lib" ./target/release/leanvm-gpu
```
