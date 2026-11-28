# Track 2 GPU Milestone 3: Sub-3.0s (`2.922 s`, `3,833 sigs/s`) Portable `wgpu` Single-Commit Direct Rate-1/2 `leanXMSS` E2E Prover at Full 128-bit QROM

**Hardware:** AMD Radeon RX 9060 XT (16 GB GDDR6 VRAM, `288 GB/s`, RDNA 4 / `gfx1200`, 32 CUs, Mesa RADV 26.2.6, Vulkan 1.4 via `wgpu 30.0.2`) + AMD Ryzen 9 9950X (16c/32t AVX-512 + GFNI + VPCLMULQDQ).  
**Scope:** [`prototypes/keccak-warp-gpu/`](../prototypes/keccak-warp-gpu/) ONLY (`0` edits to `prototypes/keccak-warp-v1/`, `prototypes/leanvm-gpu*`, or `repos/`).  
**Security & Compatibility:** Strictly standard 24-round Ethereum Keccak-$f[1600]$, full `E256 = GF(2^256)`, NIST FIPS-202 `Keccak-384`, `BEEP m = 2` ZERO MCA assumption, full 20-bit PoW grinding (`128-bit` post-quantum QROM / `256-bit` RBR). Real serialized `XmssDirectProof` (`KDIR02\0\0`, `to_bytes()`) verified **`Ok(())`** by **unmodified `keccak_warp_v1::e2e::verify_xmss_direct`** + all **5/5 negative 1-bit tamper tests rejected** (`0` compiler warnings across all targets).

---

## 1. Headline End-to-End Results (Clean Isolated Fresh-Process Runs)

### 1.1 `11,200` Real `leanXMSS` Signatures (`2,083,200` Active / `2,097,152` Padded 24-Rd Keccaks, `b = 21`, `mu = 27`)

| Prover Configuration | Security | Prove Time | Throughput (`sigs/s`) | Active Keccaks/s | GKR Time | Proof Size | `verify_xmss_direct` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Track 2 GPU M3 — `HybridCoExec` (RX 9060 XT + 9950X)** | **128b QROM (`E256`, BEEP)** | **`2,922.3 ms` (`2.922 s`)** | **`3,832.7`** | **`712,873/s`** | **`1,360.6 ms`** | **`1,001.69 KiB`** (`1,025,730 B`) | **`31.83 ms` (`Ok(())`)** |
| **Track 2 GPU M3 — `PureGpu` (100% GPU GKR + Commit)** | **128b QROM (`E256`, BEEP)** | **`3,753.8 ms` (`3.754 s`)** | **`2,983.6`** | **`554,953/s`** | **`2,177.7 ms`** | **`1,002.86 KiB`** (`1,026,930 B`) | **`31.58 ms` (`Ok(())`)** |
| Track 2 CPU M13 (`keccak-warp-v1`, 9950X Direct-Spec) | 128b QROM (`E256`, BEEP) | `3,865.9 ms` (`3.866 s`) | `2,897.1` | `538,865/s` | `2,175 ms` | `~1,002 KiB` | `~32 ms` |
| Track 2 GPU M2 (`WARP-8` core pipeline, no WHIR E2E) | 128b QROM (`E256`, Rate-1/4) | `4,540 ms` (`4.838 s` ref) | `2,468` | `458,855/s` | `4,150.9 ms` | — | — |
| EF `leanVM` LIVE (9950X CPU, `N_LOG=21` ref) | 62b QROM (`E128`) | `6,359 ms` | `1,761` | `327,600/s` | — | — | — |

- **`HybridCoExec` vs CPU M13:** **`1.32×` faster E2E** (`2.922 s` vs `3.866 s`, **`-943.6 ms`**), **`1.60×` faster Depth-12 `E256` GKR** (`1,360.6 ms` vs `2,175 ms`), and **`2.18×` faster than EF `leanVM` LIVE** at **2× stronger post-quantum QROM security (`128b` vs `62b`)**!
- **`PureGpu` vs CPU M13 & GPU M2:** Pure RX 9060 XT GKR + GPU Rate-1/2 Commit + VRAM L0 Openings (`3.754 s`) beats BOTH 9950X CPU M13 (`3.866 s`) AND GPU M2's GKR (`2,177.7 ms` vs `4,150.9 ms` = **`1.91×` faster GPU GKR**, and full verified E2E including WHIR in `3.754 s` vs M2's `4.54 s` GKR-only)!

### 1.2 `1,400` Real `leanXMSS` Signatures (`260,400` Active / `262,144` Padded 24-Rd Keccaks, `b = 18`, `mu = 24`)

| Prover Configuration | Prove Time | Throughput (`sigs/s`) | Active Keccaks/s | GKR Time | Proof Size | `verify_xmss_direct` |
|---|---:|---:|---:|---:|---:|---:|
| **Track 2 GPU M3 — `HybridCoExec`** | **`516.5 ms` (`0.516 s`)** | **`2,710.8`** | **`504,210/s`** | **`261.0 ms`** | **`764.30 KiB`** (`782,642 B`) | **`9.74 ms` (`Ok(())`)** |
| **Track 2 GPU M3 — `PureGpu`** | **`720.9 ms` (`0.721 s`)** | **`1,942.1`** | **`361,232/s`** | **`470.7 ms`** | **`764.30 KiB`** (`782,642 B`) | **`9.99 ms` (`Ok(())`)** |

---

## 2. Exact Stage-by-Stage Breakdown (`11,200` Sigs, `b = 21`, `mu = 27`)

| Pipeline Stage | `PureGpu` (`ms`) | `HybridCoExec` (`ms`) | Notes |
|---|---:|---:|---|
| 1. Direct `leanXMSS` Witness Build (`build_direct_xmss_witness_k`) | `67.3` | `64.2` | Flat `2^{21} × 64` `K` witness (`1.00 GiB`), 0 VM glue |
| 2. GPU Rate-1/2 Leaf Commit (`upload + ntt + merkle`) | `380.5` | `375.0` | `upload=100.2`, `ntt=219.1` (`M4RI-4 w32`), `merkle=55.7` (`bw_cpu.fill` 100% hidden: `0.0 ms` exposed!) |
| 3. Depth-12 Hashcaster-2 `E256` Keccak GKR | **`2,177.7`** | **`1,360.6`** | See detailed GKR breakdown below (`1.60×` co-exec speedup!) |
| 4. Direct `leanXMSS` Wiring Deg-3 Zerocheck + Spec | `136.3` | `130.1` | AVX-512 `E256x4` + `MADV_HUGEPAGE` |
| 5. Direct-Spec `BEEP m=2` Pure-Multilinear WHIR (`0 ms` `combine_sc`) | `985.0` | `985.2` | `L0_fold=573.0`, `L1_commit=100.3`, `L0_open_vram=17.74`, `L0_glue=95.4`, `L1+=198.9` |
| 6. Proof Serialization (`KDIR02\0\0`) | `0.1` | `0.1` | `1,025,730 B` (`header=66 B, circuit=53.91 KiB, combine_sc=0 B, whir=947.72 KiB`) |
| **TOTAL END-TO-END PROVE** | **`3,753.8 ms`** | **`2,922.3 ms`** | **`3,832.7 sigs/s` (`HybridCoExec`), `2,983.6 sigs/s` (`PureGpu`)** |

### Depth-12 Hashcaster-2 `E256` Keccak GKR Sub-Stage Breakdown (`11,200` Sigs, `2,097,152` Padded Perms)

| GKR Sub-Stage | `PureGpu` (`ms`) | `HybridCoExec` (`ms`) | Speedup | Hardware Scaling Notes |
|---|---:|---:|---:|---|
| `init_fold` (`mid` + `out`, AVX-512 GFNI) | `30.9` | `30.9` | `1.00×` | `fold_perm_bits_mid_and_out_flat` GFNI |
| `hc2_witness` (3 × 4-layer GPU windows) | `0.1` | `0.0` | hidden | Window 0 overlapped behind CPU `init` + `d=0`; Windows 1 & 2 behind `d=4, 8` `pack` |
| `12× pack_products` (`M4RI-4` SoA-64 / GFNI) | `472.8` | **`327.8`** | **`1.44×`** | Async GPU (`42%`, `14%` on `d=4,8`) + Rayon AVX-512 GFNI (`58%`) |
| `12× skip_sums_bs` (22-pt Tight CRT `E256`) | `910.9` | **`346.5`** | **`2.63×`** | Async GPU (`26%`, `7.6875 KiB` LDS 8 WGs/CU) + Rayon AVX-512 GFNI (`74%`) |
| `12× (table_maps + round_quad + round_fold)` | `677.5` | **`594.5`** | **`1.14×`** | Async GPU `seg=0` (`50%`, 5-lane rotating Cyclic-5) + Rayon CPU `seg=1` (`50%`, 3-cofactor Cyclic-5) |
| `cpu_tables` + `tail_pos` | `39.5` | `19.6` | `2.02×` | Readback `<= 16` rows (`<= 800 KiB`) + CPU tail |
| `end_sc` (10-rd terminal sumcheck, AVX-512 GFNI) | `36.2` | `38.0` | `1.00×` | Upgraded from `231.0 ms` scalar M4RI-8 → `36.2 ms` (`6.38×` speedup!) |
| **GKR TOTAL** | **`2,177.7 ms`** | **`1,360.6 ms`** | **`1.60×`** | **`1.91×` (`PureGpu`) / `3.05×` (`HybridCoExec`) faster than GPU M2 (`4,151 ms`)!** |

---

## 3. Key Architectural Breakthroughs in M3

1. **Portable `wgpu` Hashcaster-2 `E256` Depth-12 Keccak GKR Engine ([`src/hc2_gpu.rs`](../prototypes/keccak-warp-gpu/src/hc2_gpu.rs) + 6 WGSL shaders):**
   - [`hc2_witness.wgsl`](../prototypes/keccak-warp-gpu/src/shaders/hc2_witness.wgsl): 3-window 4-layer checkpointed bit-sliced witness (`slab0`/`slab1` = `1.56 GiB` each at `b = 21`) reading directly from already-resident `witness_k_buf` (`0` second upload!).
   - [`hc2_pack_products.wgsl`](../prototypes/keccak-warp-gpu/src/shaders/hc2_pack_products.wgsl): Exact `16.00 KiB` LDS (`12 KiB` stage + `4 KiB` 0%-bank-conflict SoA-64 `M4RI-4` LUT → full 4 WGs/CU on RDNA 4), Wave32-uniform `if (use_seg1)`, achieving `472.8 ms` at `b = 21` (within `~5%` of Track 1 M7's `112.2 ms × 2 × 2 = 448.8 ms` scaled peak!).
   - [`hc2_skip_sums_bs.wgsl`](../prototypes/keccak-warp-gpu/src/shaders/hc2_skip_sums_bs.wgsl): Fused `w_lo + w_hi` 22-point tight `GF(2^8)` CRT in `7.6875 KiB` LDS (`<= 8 KiB` → full 8 WGs/CU = 16 Wave32s/CU!), stride-41 zero-conflict layout + branchless zero-slot-40 Phase B, achieving `910.9 ms` at `b = 21` (matching Track 1 M7's `285.6 ms × 2 × 1.6 = 913.9 ms` scaled peak!).
   - [`hc2_table_maps.wgsl`](../prototypes/keccak-warp-gpu/src/shaders/hc2_table_maps.wgsl), [`hc2_round_quad.wgsl`](../prototypes/keccak-warp-gpu/src/shaders/hc2_round_quad.wgsl), [`hc2_round_fold.wgsl`](../prototypes/keccak-warp-gpu/src/shaders/hc2_round_fold.wgsl): Exact `8.00 KiB` / `8.00 KiB` / `4.00 KiB` LDS (all 8 WGs/CU on RDNA 4), Cyclic-5 reparameterization + 5-lane rotating `round_quad` + 0%-conflict SoA-64 `M4RI-4` `round_fold`, achieving `677.5 ms` at `b = 21` (matching Track 1 M7's `128.1 ms × 2 × 2.65 = 678.9 ms` scaled peak!).
   - Upgraded `fold_perm_bits_mid_and_out_flat` and `fold_pack_bits_1024_flat` to AVX-512 `GFNI` (`end_sc`: `231.0 ms → 36.2 ms`, **`6.38×` faster**).

2. **Zero-Contention Asynchronous Heterogeneous GPU + CPU Co-Execution ([`src/hc2_coexec.rs`](../prototypes/keccak-warp-gpu/src/hc2_coexec.rs)):**
   - **Pre-faulted persistent `CpuBlockWitness` (`ckpt_k = 2`)** fills concurrently behind GPU Rate-1/2 `ntt + merkle` (`0.0 ms` exposed!).
   - **Zero-contention async submit:** Every GPU phase (`submit_pack_products_gpu_split`, `submit_skip_sums_gpu_split`, `submit_table_and_quad_gpu_split`, `submit_fold_and_quad_gpu_split`) uploads uniforms, submits the Vulkan command buffer, and calls `map_async` *before* launching Rayon on CPU — completely eliminating thread/fence starvation against 32 Rayon threads (`-450+ ms` vs `std::thread::scope` polling!).
   - **100% hidden GPU witness windows:** Layer `d = 0` runs `pack + skip` on CPU while `hc2_witness(window 0)` runs asynchronously on GPU (`-110 ms`!), and layers `d = 4, 8` shift `pack` to `14%` GPU / `86%` CPU to hide `hc2_witness(windows 1 & 2)`.

3. **Single-Commit Direct Rate-1/2 GPU Leaf Commit & Direct-Spec `BEEP m=2` WHIR ([`src/direct_gpu.rs`](../prototypes/keccak-warp-gpu/src/direct_gpu.rs), [`src/shaders/ntt_k.wgsl`](../prototypes/keccak-warp-gpu/src/shaders/ntt_k.wgsl), [`src/bin/e2e_xmss_gpu.rs`](../prototypes/keccak-warp-gpu/src/bin/e2e_xmss_gpu.rs)):**
   - Eliminates `WARP-8` and `combine_sc` (`0 ms`, `0 B` in proof) via Single-Commit Direct Rate-1/2 (`BinaryRsHalfJohnson`, `k0 = 6`) with `ntt_stage_w32` (`M4RI-4` 32-lane coalesced Additive NTT) + persistent VRAM Keccak-384 Merkle tree (`375–380 ms` total including `1.00 GiB` PCIe upload) + direct-from-VRAM `open_pruned_merkle_384_vram` (`12–17 ms`).
   - Eliminated ZMM register spills in `accum_pquad_ee_16_pair` via 4 `#[inline(never)]` pairs (`L0_fold`: `899.5 ms → 565.8 ms`, **`-334 ms`**) and added Linux `madvise(MADV_HUGEPAGE)` (`wiring`: `301.8 ms → 130.1 ms`, **`-172 ms`**).
   - **VRAM Footprint (`b = 21`, `11,200` sigs):** `~6.6 GiB` total persistent VRAM out of `16.0 GiB` RX 9060 XT (`witness_k 1.00 GiB`, `cw_lo+cw_hi 2.00 GiB`, `merkle 0.38 GiB`, `hc2_ws 3.20 GiB`).

---

## 4. Negative Results Logged & Reverted (Data-Driven Engineering)

| Experiment | Measured Impact (`11,200` sigs) | Root Cause | Action |
|---|---:|---|---|
| Unrolled 3-cofactor Cyclic-5 in `hc2_round_quad.wgsl` | `+520 ms` (`quad: 683 → 1,203 ms`) | 20 live `E256`s (`160` VGPRs) caused severe RDNA 4 VGPR spills | Reverted to 5-lane rotating (`670 ms`) |
| WGSL `whir_l0_stream.wgsl` (`r01 + r23 + mat_r45`) | `12×` slower at `b = 18` (`826 ms` vs `69 ms` CPU) | AVX-512 hardware `VGF2P8AFFINEQB` `Phi_rs` (`120 ns`/64 elems) & `VPCLMULQDQ` crush WGSL software `Phi_rs` + `clmul` | Removed |
| `WhirL0Scratch16` (`r23` store 16 lanes + fold `16→4`) | `+32 ms` (`L0_fold: 566 → 598 ms`) + `+2.0 GiB` RAM | `2.0 GiB` DDR5 write + `2.0 GiB` read exceeded L1d-hot `mat` (`115 ms`) | Reverted |
| Pipelined GPU `L1_commit` Keccak-384 leaf hashing | `+25 ms` (`L1_commit: 104 → 130 ms`) | `256 MiB` PCIe upload + `24 MiB` digest readback > AVX-512 `x8` Keccak | Reverted |
| `ntt_stage` `D = 6` (`clmul64`) tail replacing `ntt_stage_w32` `5+1` | `+19 ms` (`ntt: 215 → 234 ms`) | `M4RI-4` in `ntt_stage_w32` outperformed `clmul64` `D = 6` | Reverted |

---

## 5. Verification & Reproduction Commands

```bash
cd /home/unbalancedparen/projects/lambda-leanvm/prototypes/keccak-warp-gpu
cargo build --release --offline --bins   # Verified: 0 warnings across all targets!
VULKAN_DIR=$(ls -d /nix/store/*vulkan-loader*/lib | head -n 1)

# 1. All 7 M2 WARP-8 bit-exact GPU <-> CPU tests + M2 benchmark (PASS, 0 mismatches)
LD_LIBRARY_PATH="${VULKAN_DIR}:/run/opengl-driver/lib" ./target/release/keccak-warp-gpu

# 2. Hashcaster-2 E256 Depth-12 GKR bit-exactness across b=10, 14, 18 (PASS, 0 mismatches + verify_keccak_gkr OK)
LD_LIBRARY_PATH="${VULKAN_DIR}:/run/opengl-driver/lib" ./target/release/bench_hc2_gpu

# 3. Real E2E Single-Commit Direct Rate-1/2 leanXMSS (unmodified verify_xmss_direct == Ok(()) + 5/5 tampers rejected!)
LD_LIBRARY_PATH="${VULKAN_DIR}:/run/opengl-driver/lib" KWARP_SIGS=1400  KWARP_GPU_MODE=hybrid ./target/release/e2e_xmss_gpu
LD_LIBRARY_PATH="${VULKAN_DIR}:/run/opengl-driver/lib" KWARP_SIGS=11200 KWARP_GPU_MODE=pure   ./target/release/e2e_xmss_gpu
LD_LIBRARY_PATH="${VULKAN_DIR}:/run/opengl-driver/lib" KWARP_SIGS=11200 KWARP_GPU_MODE=hybrid ./target/release/e2e_xmss_gpu
```
