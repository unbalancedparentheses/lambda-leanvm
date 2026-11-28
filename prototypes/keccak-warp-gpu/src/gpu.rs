//! Portable `wgpu` VRAM-resident GPU accelerator for `Keccak-WARP-v1` (Optimized v2):
//! - `E256` tower arithmetic verification
//! - Standard 24-round Keccak-f[1600] witness generation + Keccak-384 / SHA3-384 Merkle trees
//! - VRAM-resident Additive NTT over `K = GF(2^64)`
//! - Fused VRAM-resident `WARP M=8` accumulation (`K -> E256`) + Keccak-384 Merkle tree
//! - Full 12-layer Depth-12 `E256` Keccak GKR with:
//!   * 8x32 butterfly M4RI-8 LDS `g_poly` & `round0_sc`
//!   * ZERO-E256-mul Round-1 u16-direct skip (`gkr_round1_sc_quad` + `gkr_round1_sc_lin`)
//!   * Fused 2-round fold (`gkr_round01_fold`) halving `s_buf` VRAM footprint!
//!   * VGPR-spill-free `@workgroup_size(64)` `gkr_pack_sc_eval` + persistent VRAM staging buffers!

use std::time::Instant;
use rayon::prelude::*;
use wgpu::util::DeviceExt;

use crate::cpu_ref::{
    AdditiveNtt, DIGEST_BYTES, Deg3Msg, Digest384, E256, GkrLayerOutput, K, RC, Transcript,
    along_x, build_gpu_rmfe_table, eq_table_e256, eval_poly_u32_e256, eval_poly47_e256,
    keccak_linear_transpose_e256, powers_e256, rmfe_proj_e256, rmfe_tables,
};

pub struct GkrBreakdownMs {
    pub witness_gen_ms: f64,
    pub g_poly_ms: f64,
    pub round0_sc_ms: f64,
    pub round1_sc_ms: f64,
    pub round01_fold_ms: f64,
    pub pack_sc_ms: f64,
    pub pack_fold_ms: f64,
    pub host_glue_ms: f64,
    pub total_ms: f64,
}

impl Default for GkrBreakdownMs {
    fn default() -> Self {
        Self {
            witness_gen_ms: 0.0,
            g_poly_ms: 0.0,
            round0_sc_ms: 0.0,
            round1_sc_ms: 0.0,
            round01_fold_ms: 0.0,
            pack_sc_ms: 0.0,
            pack_fold_ms: 0.0,
            host_glue_ms: 0.0,
            total_ms: 0.0,
        }
    }
}

pub struct KeccakWarpGpu {
    pub adapter_name: String,
    pub backend: String,
    pub max_storage_binding: u64,
    pub max_buffer_size: u64,
    pub max_workgroup_storage: u32,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,

    pipe_e256_verify: wgpu::ComputePipeline,
    pipe_hash_leaves: wgpu::ComputePipeline,
    pipe_hash_level: wgpu::ComputePipeline,
    pipe_sha3_test: wgpu::ComputePipeline,
    pipe_witness_gen: wgpu::ComputePipeline,
    pipe_warp8: wgpu::ComputePipeline,
    pipe_ntt_pad: wgpu::ComputePipeline,
    pipe_ntt_stage: wgpu::ComputePipeline,
    pipe_ntt_stage_w32: wgpu::ComputePipeline,
    pipe_gkr_gpoly_r0: wgpu::ComputePipeline,
    pipe_gkr_r1_quad: wgpu::ComputePipeline,
    pipe_gkr_r1_lin: wgpu::ComputePipeline,
    pipe_gkr_r01_fold: wgpu::ComputePipeline,
    pipe_gkr_pack_sc: wgpu::ComputePipeline,
    pipe_gkr_pack_fold: wgpu::ComputePipeline,
    pipe_gkr_gather_tail: wgpu::ComputePipeline,
    pipe_reduce_e256: wgpu::ComputePipeline,

    rmfe_buf: wgpu::Buffer,
}

fn make_pipe(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    label: &str,
    entry: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn dispatch_2d(total_wg: u32) -> (u32, u32) {
    if total_wg <= 65535 {
        (total_wg.max(1), 1)
    } else {
        let wx = 32768u32;
        let wy = total_wg.div_ceil(wx);
        (wx, wy)
    }
}

pub fn build_lam_m4ri4(lam: &[E256], n_nibbles: usize) -> Vec<[u32; 8]> {
    let mut lut = vec![[0u32; 8]; n_nibbles * 16];
    for c in 0..n_nibbles {
        let base = c * 16;
        for bit in 0..4 {
            let w = lam[c * 4 + bit].to_u32x8();
            let step = 1usize << bit;
            for m in 0..step {
                let p = lut[base + m];
                lut[base + m + step] = [
                    p[0] ^ w[0], p[1] ^ w[1], p[2] ^ w[2], p[3] ^ w[3],
                    p[4] ^ w[4], p[5] ^ w[5], p[6] ^ w[6], p[7] ^ w[7],
                ];
            }
        }
    }
    lut
}

pub fn build_warp8_m4ri_luts(beta_pows: &[E256; 8]) -> Vec<[u32; 8]> {
    let mut out = vec![[0u32; 8]; 8 * 8 * 256];
    for m in 0..8 {
        let b = beta_pows[m];
        for byte_idx in 0..8 {
            let base = (m * 8 + byte_idx) * 256;
            for bit in 0..8 {
                let k_basis = K(1u64 << (byte_idx * 8 + bit));
                let w = (b * k_basis).to_u32x8();
                let step = 1usize << bit;
                for j in 0..step {
                    let p = out[base + j];
                    out[base + j + step] = [
                        p[0] ^ w[0], p[1] ^ w[1], p[2] ^ w[2], p[3] ^ w[3],
                        p[4] ^ w[4], p[5] ^ w[5], p[6] ^ w[6], p[7] ^ w[7],
                    ];
                }
            }
        }
    }
    out
}

/// Build the 64 nibbles x 16 = 1,024 E256 M4RI-4 LUT (32 KiB) for multiplying by scalar `chal`.
pub fn build_e256_m4ri4(chal: E256) -> Vec<[u32; 8]> {
    let mut lut = vec![[0u32; 8]; 1024];
    for nib in 0..64 {
        let base = nib * 16;
        let bit_base = nib * 4;
        let limb = bit_base >> 6;
        let shift = bit_base & 63;
        for bit in 0..4 {
            let mut limbs = [0u64; 4];
            limbs[limb] = 1u64 << (shift + bit);
            let w = (chal * E256::from_limbs(limbs)).to_u32x8();
            let step = 1usize << bit;
            for m in 0..step {
                let p = lut[base + m];
                lut[base + m + step] = [
                    p[0] ^ w[0], p[1] ^ w[1], p[2] ^ w[2], p[3] ^ w[3],
                    p[4] ^ w[4], p[5] ^ w[5], p[6] ^ w[6], p[7] ^ w[7],
                ];
            }
        }
    }
    lut
}

/// Compute the cyclic-5 `GF(2^256)` reparameterization `alpha[0..1600]`, `alpha_inv[0..1600]`,
/// and `lin_bias[0..1600]` such that:
///   `alpha[along_x(j, 1)] * alpha[along_x(j, 2)] == lam_active[j]` for ALL `j in 0..1600`,
///   and `sum_j (lin_bias[j] + s_tilde[j1]) * s_tilde[j2] == S_0`,
/// cutting `gkr_pack_sc_eval` from 4 -> 2 `e256_mul`s per `(p, j)` (EXACT 2.00x reduction)!
pub fn build_alpha_reparam(
    lam_active: &[E256],
    lam_w: &[E256],
) -> (Vec<[u32; 8]>, Vec<E256>, Vec<[u32; 8]>) {
    // Batch invert 1,600 denominators + 320 `p_sqrt`s with ONE single `E256::inv()`!
    let mut vals = Vec::with_capacity(1920);
    let mut p_sqrts = [E256::ZERO; 320];
    let mut denoms = [E256::ZERO; 1600];
    for y in 0..5 {
        for z in 0..64 {
            let idx5 = y * 64 + z;
            let js = [
                ((5 * y + 0) << 6) | z,
                ((5 * y + 1) << 6) | z,
                ((5 * y + 2) << 6) | z,
                ((5 * y + 3) << 6) | z,
                ((5 * y + 4) << 6) | z,
            ];
            let l = [
                lam_active[js[0]],
                lam_active[js[1]],
                lam_active[js[2]],
                lam_active[js[3]],
                lam_active[js[4]],
            ];
            let p_sq = (l[0] * l[1] * l[2] * l[3] * l[4]).sqrt();
            p_sqrts[idx5] = p_sq;
            vals.push(p_sq);
            let ds = [l[0] * l[2], l[1] * l[3], l[2] * l[4], l[3] * l[0], l[4] * l[1]];
            for x in 0..5 {
                denoms[js[x]] = ds[x];
                vals.push(ds[x]);
            }
        }
    }
    // Montgomery batch inversion
    let n = vals.len();
    let mut pref = vec![E256::ONE; n];
    pref[0] = vals[0];
    for i in 1..n {
        pref[i] = pref[i - 1] * vals[i];
    }
    let mut inv_acc = pref[n - 1].inv();
    let mut invs = vec![E256::ZERO; n];
    for i in (1..n).rev() {
        invs[i] = inv_acc * pref[i - 1];
        inv_acc = inv_acc * vals[i];
    }
    invs[0] = inv_acc;

    let mut alpha_raw = vec![[0u32; 8]; 1600];
    let mut alpha_inv = vec![E256::ZERO; 1600];
    for y in 0..5 {
        for z in 0..64 {
            let idx5 = y * 64 + z;
            let base = idx5 * 6;
            let p_sq = p_sqrts[idx5];
            let p_sq_inv = invs[base];
            for x in 0..5 {
                let j = ((5 * y + x) << 6) | z;
                let a = p_sq * invs[base + 1 + x];
                let a_inv = denoms[j] * p_sq_inv;
                alpha_raw[j] = a.to_u32x8();
                alpha_inv[j] = a_inv;
            }
        }
    }
    let mut lin_bias_raw = vec![[0u32; 8]; 1600];
    for j in 0..1600 {
        let j2 = along_x(j, 2);
        lin_bias_raw[j] = ((lam_w[j] + lam_w[j2]) * alpha_inv[j2]).to_u32x8();
    }
    (alpha_raw, alpha_inv, lin_bias_raw)
}

/// Build the 4 x 16 = 64 E256 scaled basis vectors for `gkr_round01_fold` (2 KiB):
///   scales: `(1+c1)(1+c0)`, `(1+c1)*c0`, `c1*(1+c0)`, `c1*c0` x `w_next[0..16]`.
pub fn build_round01_wscaled(w_next: &[E256; 16], chal0: E256, chal1: E256) -> Vec<[u32; 8]> {
    let c0b = E256::ONE + chal0;
    let c1b = E256::ONE + chal1;
    let scales = [c1b * c0b, c1b * chal0, chal1 * c0b, chal1 * chal0];
    let mut out = Vec::with_capacity(64);
    for &scale in &scales {
        for &w in w_next {
            out.push((w * scale).to_u32x8());
        }
    }
    out
}

impl KeccakWarpGpu {
    pub async fn new() -> Self {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .expect("No GPU adapter found (on NixOS, set LD_LIBRARY_PATH with vulkan-loader and /run/opengl-driver/lib)");

        let info = adapter.get_info();
        let limits = adapter.limits();
        let max_storage_binding = limits.max_storage_buffer_binding_size as u64;
        let max_buffer_size = limits.max_buffer_size;
        let max_workgroup_storage = limits.max_compute_workgroup_storage_size;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("keccak-warp-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                ..Default::default()
            })
            .await
            .expect("Failed to create wgpu device");

        let mod_e256 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("e256.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/e256.wgsl").into()),
        });
        let mod_keccak = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("keccak384_merkle.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/keccak384_merkle.wgsl").into()),
        });
        let mod_warp8 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("warp8_accum.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/warp8_accum.wgsl").into()),
        });
        let mod_ntt = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ntt_k.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/ntt_k.wgsl").into()),
        });
        let mod_gkr = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("keccak_gkr_e256.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/keccak_gkr_e256.wgsl").into()),
        });

        assert_eq!(rmfe_tables().emb_all1, 0x00b1_b9b1u32, "RMFE_ONES constant mismatch!");
        let rmfe_tbl = build_gpu_rmfe_table();
        let rmfe_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rmfe_tables"),
            contents: bytemuck::cast_slice(&rmfe_tbl),
            usage: wgpu::BufferUsages::STORAGE,
        });

        Self {
            adapter_name: info.name,
            backend: format!("{:?}", info.backend),
            max_storage_binding,
            max_buffer_size,
            max_workgroup_storage,
            pipe_e256_verify: make_pipe(&device, &mod_e256, "e256_verify", "verify_e256_ops"),
            pipe_hash_leaves: make_pipe(&device, &mod_keccak, "hash_leaves_384", "hash_leaves_384"),
            pipe_hash_level: make_pipe(&device, &mod_keccak, "hash_level_384", "hash_level_384"),
            pipe_sha3_test: make_pipe(&device, &mod_keccak, "sha3_384_test", "sha3_384_single_block"),
            pipe_witness_gen: make_pipe(&device, &mod_keccak, "witness_gen_depth12", "keccak_witness_gen_depth12"),
            pipe_warp8: make_pipe(&device, &mod_warp8, "warp8_accum", "warp8_accumulate"),
            pipe_ntt_pad: make_pipe(&device, &mod_ntt, "ntt_pad", "ntt_transpose_pad"),
            pipe_ntt_stage: make_pipe(&device, &mod_ntt, "ntt_stage", "ntt_stage"),
            pipe_ntt_stage_w32: make_pipe(&device, &mod_ntt, "ntt_stage_w32", "ntt_stage_w32"),
            pipe_gkr_gpoly_r0: make_pipe(&device, &mod_gkr, "gkr_gpoly_r0", "gkr_gpoly_r0"),
            pipe_gkr_r1_quad: make_pipe(&device, &mod_gkr, "gkr_r1_quad", "gkr_r1_quad"),
            pipe_gkr_r1_lin: make_pipe(&device, &mod_gkr, "gkr_r1_lin", "gkr_r1_lin"),
            pipe_gkr_r01_fold: make_pipe(&device, &mod_gkr, "gkr_r01_fold", "gkr_round01_fold"),
            pipe_gkr_pack_sc: make_pipe(&device, &mod_gkr, "gkr_pack_sc", "gkr_pack_sc_eval"),
            pipe_gkr_pack_fold: make_pipe(&device, &mod_gkr, "gkr_pack_fold", "gkr_pack_fold"),
            pipe_gkr_gather_tail: make_pipe(&device, &mod_gkr, "gkr_gather_tail", "gkr_gather_tail"),
            pipe_reduce_e256: make_pipe(&device, &mod_gkr, "reduce_e256", "reduce_e256"),
            device,
            queue,
            rmfe_buf,
        }
    }

    pub fn read_buffer_bytes(&self, src: &wgpu::Buffer, size: u64) -> Vec<u8> {
        let rb = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(src, 0, &rb, 0, size);
        self.queue.submit(Some(enc.finish()));
        let slice = rb.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let data = slice.get_mapped_range().unwrap().to_vec();
        rb.unmap();
        data
    }

    fn read_staging_e256(&self, rb: &wgpu::Buffer, count: usize) -> Vec<E256> {
        let byte_len = (count * 32) as u64;
        let slice = rb.slice(0..byte_len);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let out = {
            let mapped = slice.get_mapped_range().unwrap();
            let raw: &[[u32; 8]] = bytemuck::cast_slice(&mapped);
            raw.iter().map(|&v| E256::from_u32x8(v)).collect()
        };
        rb.unmap();
        out
    }

    pub fn run_e256_verify(&self, a: &[E256], b: &[E256], k: &[K]) -> (Vec<E256>, f64) {
        let n = a.len();
        let a_raw: Vec<[u32; 8]> = a.iter().map(|v| v.to_u32x8()).collect();
        let b_raw: Vec<[u32; 8]> = b.iter().map(|v| v.to_u32x8()).collect();
        let k_raw: Vec<[u32; 2]> = k.iter().map(|v| v.to_u32x2()).collect();
        let params = [n as u32, 0, 0, 0];

        let p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("e256_p"), contents: bytemuck::cast_slice(&params), usage: wgpu::BufferUsages::UNIFORM,
        });
        let a_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("e256_a"), contents: bytemuck::cast_slice(&a_raw), usage: wgpu::BufferUsages::STORAGE,
        });
        let b_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("e256_b"), contents: bytemuck::cast_slice(&b_raw), usage: wgpu::BufferUsages::STORAGE,
        });
        let k_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("e256_k"), contents: bytemuck::cast_slice(&k_raw), usage: wgpu::BufferUsages::STORAGE,
        });
        let out_size = (n * 5 * 32) as u64;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("e256_out"), size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("e256_bg"),
            layout: &self.pipe_e256_verify.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: a_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: k_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_buf.as_entire_binding() },
            ],
        });

        let t0 = Instant::now();
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_e256_verify);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((n as u32).div_ceil(256), 1, 1);
        }
        self.queue.submit(Some(enc.finish()));
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let ms = t0.elapsed().as_secs_f64() * 1e3;

        let bytes = self.read_buffer_bytes(&out_buf, out_size);
        let raw: &[[u32; 8]] = bytemuck::cast_slice(&bytes);
        (raw.iter().map(|&v| E256::from_u32x8(v)).collect(), ms)
    }

    pub fn run_sha3_384_single_block(&self, msg: &[u8], pad_byte: u8) -> Digest384 {
        let mut in_u32 = vec![0u32; 26];
        for (i, &b) in msg.iter().enumerate() {
            in_u32[i >> 2] |= (b as u32) << ((i & 3) * 8);
        }
        let params = [msg.len() as u32, pad_byte as u32, 0, 0];
        let p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("s3_p"), contents: bytemuck::cast_slice(&params), usage: wgpu::BufferUsages::UNIFORM,
        });
        let in_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("s3_in"), contents: bytemuck::cast_slice(&in_u32), usage: wgpu::BufferUsages::STORAGE,
        });
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("s3_out"), size: 48,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("s3_bg"),
            layout: &self.pipe_sha3_test.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: in_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: out_buf.as_entire_binding() },
            ],
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_sha3_test);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.queue.submit(Some(enc.finish()));
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        self.read_buffer_bytes(&out_buf, 48).try_into().unwrap()
    }

    pub fn build_merkle_384_vram(
        &self,
        leaf_bufs: &[(&wgpu::Buffer, u32)],
        stride_bytes: u32,
        pad_byte: u8,
    ) -> (Digest384, f64) {
        let stride_u32 = stride_bytes / 4;
        let total_leaves: u32 = leaf_bufs.iter().map(|(_, n)| *n).sum();
        let buf_a = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("merkle_a"), size: (total_leaves as u64) * 48,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        });
        let buf_b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("merkle_b"), size: ((total_leaves / 2) as u64) * 48,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        });

        let mut leaf_bgs = Vec::new();
        let mut offset = 0u32;
        for &(lbuf, count) in leaf_bufs {
            let params = [count, stride_u32, pad_byte as u32, offset];
            let p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("leaf_p"), contents: bytemuck::cast_slice(&params), usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("leaf_bg"),
                layout: &self.pipe_hash_leaves.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: lbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: buf_a.as_entire_binding() },
                ],
            });
            leaf_bgs.push((bg, count));
            offset += count;
        }

        let mut level_steps = Vec::new();
        let mut cur_nodes = total_leaves;
        let mut src_is_a = true;
        while cur_nodes > 1 {
            let n_parents = cur_nodes / 2;
            let params = [n_parents, pad_byte as u32, 0, 0];
            let p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lv_p"), contents: bytemuck::cast_slice(&params), usage: wgpu::BufferUsages::UNIFORM,
            });
            let (src, dst) = if src_is_a { (&buf_a, &buf_b) } else { (&buf_b, &buf_a) };
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lv_bg"),
                layout: &self.pipe_hash_level.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: dst.as_entire_binding() },
                ],
            });
            level_steps.push((bg, n_parents));
            src_is_a = !src_is_a;
            cur_nodes = n_parents;
        }

        let t0 = Instant::now();
        let mut enc = self.device.create_command_encoder(&Default::default());
        for (bg, count) in &leaf_bgs {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_hash_leaves);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(count.div_ceil(128), 1, 1);
        }
        for (bg, n_parents) in &level_steps {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_hash_level);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(n_parents.div_ceil(128), 1, 1);
        }
        self.queue.submit(Some(enc.finish()));
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let ms = t0.elapsed().as_secs_f64() * 1e3;

        let final_buf = if src_is_a { &buf_a } else { &buf_b };
        (self.read_buffer_bytes(final_buf, DIGEST_BYTES as u64).try_into().unwrap(), ms)
    }

    /// Build a full Keccak-384 Merkle tree in VRAM retaining all levels, returning `(root, levels, gpu_ms)`
    /// so any set of Fiat-Shamir query indices can extract real authentication paths directly from VRAM!
    pub fn build_merkle_384_vram_tree(
        &self,
        leaf_bufs: &[(&wgpu::Buffer, u32)],
        stride_bytes: u32,
        pad_byte: u8,
    ) -> (Digest384, Vec<wgpu::Buffer>, f64) {
        let stride_u32 = stride_bytes / 4;
        let total_leaves: u32 = leaf_bufs.iter().map(|(_, n)| *n).sum();
        assert!(total_leaves.is_power_of_two() && total_leaves >= 2);
        let depth = total_leaves.trailing_zeros() as usize;

        let mut level_bufs = Vec::with_capacity(depth + 1);
        let mut cur = total_leaves;
        for _ in 0..=depth {
            level_bufs.push(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("merkle_lvl"),
                size: (cur as u64) * 48,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            cur = (cur / 2).max(1);
        }

        let mut leaf_bgs = Vec::new();
        let mut offset = 0u32;
        for &(lbuf, count) in leaf_bufs {
            let params = [count, stride_u32, pad_byte as u32, offset];
            let p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("leaf_p"), contents: bytemuck::cast_slice(&params), usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("leaf_bg"),
                layout: &self.pipe_hash_leaves.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: lbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: level_bufs[0].as_entire_binding() },
                ],
            });
            leaf_bgs.push((bg, count));
            offset += count;
        }

        let mut level_steps = Vec::with_capacity(depth);
        let mut cur_nodes = total_leaves;
        for lv in 0..depth {
            let n_parents = cur_nodes / 2;
            let params = [n_parents, pad_byte as u32, 0, 0];
            let p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lv_p"), contents: bytemuck::cast_slice(&params), usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lv_bg"),
                layout: &self.pipe_hash_level.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: level_bufs[lv].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: level_bufs[lv + 1].as_entire_binding() },
                ],
            });
            level_steps.push((bg, n_parents));
            cur_nodes = n_parents;
        }

        let t0 = Instant::now();
        let mut enc = self.device.create_command_encoder(&Default::default());
        for (bg, count) in &leaf_bgs {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_hash_leaves);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(count.div_ceil(128), 1, 1);
        }
        for (bg, n_parents) in &level_steps {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_hash_level);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(n_parents.div_ceil(128), 1, 1);
        }
        self.queue.submit(Some(enc.finish()));
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let ms = t0.elapsed().as_secs_f64() * 1e3;

        let root: Digest384 = self.read_buffer_bytes(&level_bufs[depth], DIGEST_BYTES as u64).try_into().unwrap();
        (root, level_bufs, ms)
    }

    /// Extract ONLY the `query_indices` leaves + Keccak-384 Merkle sibling paths directly from VRAM
    /// in a single batched copy encoder (zero full-tree readback!).
    pub fn open_merkle_384_vram_queries(
        &self,
        leaf_bufs: &[(&wgpu::Buffer, u32)],
        level_bufs: &[wgpu::Buffer],
        stride_bytes: u32,
        query_indices: &[usize],
    ) -> (Vec<Vec<u8>>, Vec<Vec<Digest384>>) {
        let depth = level_bufs.len() - 1;
        let q_cnt = query_indices.len();
        let leaf_sb = stride_bytes as u64;
        let total_leaf_bytes = (q_cnt as u64) * leaf_sb;
        let total_sib_bytes = (q_cnt as u64) * (depth as u64) * (DIGEST_BYTES as u64);

        let rb_leaves = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("q_leaves_rb"), size: total_leaf_bytes.max(32),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let rb_sibs = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("q_sibs_rb"), size: total_sib_bytes.max(32),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });

        let mut enc = self.device.create_command_encoder(&Default::default());
        for (qi, &leaf_idx) in query_indices.iter().enumerate() {
            // Find which split buffer owns `leaf_idx`
            let mut rem = leaf_idx as u32;
            for &(lbuf, count) in leaf_bufs {
                if rem < count {
                    enc.copy_buffer_to_buffer(
                        lbuf,
                        (rem as u64) * leaf_sb,
                        &rb_leaves,
                        (qi as u64) * leaf_sb,
                        leaf_sb,
                    );
                    break;
                }
                rem -= count;
            }
            let mut node = leaf_idx;
            for lv in 0..depth {
                let sib = node ^ 1;
                let dst_off = ((qi * depth + lv) * DIGEST_BYTES) as u64;
                enc.copy_buffer_to_buffer(
                    &level_bufs[lv],
                    (sib as u64) * (DIGEST_BYTES as u64),
                    &rb_sibs,
                    dst_off,
                    DIGEST_BYTES as u64,
                );
                node >>= 1;
            }
        }
        self.queue.submit(Some(enc.finish()));

        let l_slice = rb_leaves.slice(0..total_leaf_bytes);
        let s_slice = rb_sibs.slice(0..total_sib_bytes);
        l_slice.map_async(wgpu::MapMode::Read, |_| {});
        s_slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let l_raw = l_slice.get_mapped_range().unwrap();
        let s_raw = s_slice.get_mapped_range().unwrap();
        let mut leaves_out = Vec::with_capacity(q_cnt);
        let mut paths_out = Vec::with_capacity(q_cnt);
        for qi in 0..q_cnt {
            let l0 = qi * stride_bytes as usize;
            leaves_out.push(l_raw[l0..l0 + stride_bytes as usize].to_vec());
            let mut path = Vec::with_capacity(depth);
            for lv in 0..depth {
                let s0 = (qi * depth + lv) * DIGEST_BYTES;
                let d: Digest384 = s_raw[s0..s0 + DIGEST_BYTES].try_into().unwrap();
                path.push(d);
            }
            paths_out.push(path);
        }
        drop(l_raw);
        drop(s_raw);
        rb_leaves.unmap();
        rb_sibs.unmap();
        (leaves_out, paths_out)
    }

    pub fn run_warp8_accum_and_merkle_tree(
        &self,
        cw_bufs: &[&wgpu::Buffer; 8],
        block_len: u32,
        lanes: u32,
        beta_pows: &[E256; 8],
        pad_byte: u8,
    ) -> (Vec<wgpu::Buffer>, u32, Digest384, Vec<wgpu::Buffer>, f64, f64) {
        let total_elems = (block_len as u64) * (lanes as u64);
        let total_bytes = total_elems * 32;
        let max_half = self.max_storage_binding.min(1024 * 1024 * 1024);
        let n_splits: u32 = if total_bytes > max_half { 2 } else { 1 };
        let leaves_per_split = block_len / n_splits;
        let elems_per_split = (leaves_per_split as u64) * (lanes as u64);

        let luts = build_warp8_m4ri_luts(beta_pows);
        let lut_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("warp8_luts"), contents: bytemuck::cast_slice(&luts), usage: wgpu::BufferUsages::STORAGE,
        });

        let mut acc_bufs = Vec::with_capacity(n_splits as usize);
        let mut dispatches = Vec::with_capacity(n_splits as usize);
        for s in 0..n_splits {
            let acc_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("acc_cw_split"), size: elems_per_split * 32,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
            });
            let params = [elems_per_split as u32, (s as u64 * elems_per_split) as u32, 0, 0];
            let p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("warp8_p"), contents: bytemuck::cast_slice(&params), usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("warp8_bg"),
                layout: &self.pipe_warp8.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: lut_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: cw_bufs[0].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: cw_bufs[1].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: cw_bufs[2].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: cw_bufs[3].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: cw_bufs[4].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: cw_bufs[5].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: cw_bufs[6].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: cw_bufs[7].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 10, resource: acc_buf.as_entire_binding() },
                ],
            });
            acc_bufs.push(acc_buf);
            dispatches.push(bg);
        }

        let t0 = Instant::now();
        let mut enc = self.device.create_command_encoder(&Default::default());
        let (wx, wy) = dispatch_2d((elems_per_split as u32).div_ceil(1024));
        for bg in &dispatches {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_warp8);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        self.queue.submit(Some(enc.finish()));
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let accum_ms = t0.elapsed().as_secs_f64() * 1e3;

        let leaf_refs: Vec<(&wgpu::Buffer, u32)> = acc_bufs.iter().map(|b| (b, leaves_per_split)).collect();
        let (root, levels, merkle_ms) = self.build_merkle_384_vram_tree(&leaf_refs, lanes * 32, pad_byte);
        (acc_bufs, leaves_per_split, root, levels, accum_ms, merkle_ms)
    }

    pub fn encode_rs_k_vram(
        &self,
        witness_k_buf: &wgpu::Buffer,
        tw_buf: &wgpu::Buffer,
        msg_len: u32,
        log_inv_rate: u32,
        lanes: u32,
    ) -> (wgpu::Buffer, f64) {
        let block_len = msg_len << log_inv_rate;
        let log_n = block_len.trailing_zeros();
        let total_elems = (block_len as u64) * (lanes as u64);
        let cw_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cw_k"), size: total_elems * 8,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        });

        let pad_params = [msg_len, block_len, lanes, 0];
        let pad_p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pad_p"), contents: bytemuck::cast_slice(&pad_params), usage: wgpu::BufferUsages::UNIFORM,
        });
        let pad_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pad_bg"),
            layout: &self.pipe_ntt_pad.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pad_p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: witness_k_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cw_buf.as_entire_binding() },
            ],
        });

        let mut stages = Vec::new();
        let mut rem = log_n;
        while rem > 0 {
            let d = rem.min(7);
            let level_hi = rem - 1;
            let n_groups = 1u32 << (log_n - d);
            let g_per_wg = 128u32 >> d;
            let (wx, wz) = dispatch_2d(n_groups.div_ceil(g_per_wg));
            let wy = lanes.div_ceil(16);
            let np = [log_n, level_hi, d, lanes, n_groups, 0, 0, 0];
            let np_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ntt_p"), contents: bytemuck::cast_slice(&np), usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ntt_bg"),
                layout: &self.pipe_ntt_stage.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: np_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: tw_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: cw_buf.as_entire_binding() },
                ],
            });
            stages.push((bg, wx, wy, wz));
            rem -= d;
        }

        let t0 = Instant::now();
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let r_tiles = block_len.div_ceil(16);
            let (py, pz) = dispatch_2d(r_tiles);
            let px = lanes.div_ceil(16);
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_ntt_pad);
            pass.set_bind_group(0, &pad_bg, &[]);
            pass.dispatch_workgroups(px, py, pz);
        }
        for (bg, wx, wy, wz) in &stages {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_ntt_stage);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(*wx, *wy, *wz);
        }
        self.queue.submit(Some(enc.finish()));
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        (cw_buf, t0.elapsed().as_secs_f64() * 1e3)
    }

    /// Rate-1/2 Split-Coset VRAM Additive NTT (`cw_lo` = coset 0, `cw_hi` = coset 1, each `msg_len * lanes` K-elems).
    /// Supports `b = 21` (`2^22 * 64 K = 2.00 GiB`) cleanly as `1.00 GiB + 1.00 GiB <= 2,047 MiB` max binding!
    /// Bit-exact with `keccak_warp_v1::ntt::AdditiveNtt::encode_rs_k` at `log_inv_rate = 1`.
    pub fn encode_rs_k_r2_split_vram_into(
        &self,
        witness_k_buf: &wgpu::Buffer,
        tw_buf: &wgpu::Buffer,
        cw_lo_buf: &wgpu::Buffer,
        cw_hi_buf: &wgpu::Buffer,
        msg_len: u32,
        lanes: u32,
    ) -> f64 {
        let log_sub = msg_len.trailing_zeros();
        let pad_params = [msg_len, msg_len, lanes, 0];
        let pad_p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("r2_pad_p"),
            contents: bytemuck::cast_slice(&pad_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let pad_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("r2_pad_bg"),
            layout: &self.pipe_ntt_pad.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pad_p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: witness_k_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cw_lo_buf.as_entire_binding() },
            ],
        });

        let make_coset_stages = |cw_buf: &wgpu::Buffer, coset_idx: u32| {
            let mut stages = Vec::new();
            let mut rem = log_sub;
            while rem > 0 {
                let d = rem.min(5);
                let level_hi = rem - 1;
                let n_groups = 1u32 << (log_sub - d);
                let g_per_wg = 32u32 >> d;
                let (wx, wz) = dispatch_2d(n_groups.div_ceil(g_per_wg));
                let wy = lanes.div_ceil(32);
                let np = [log_sub, level_hi, d, lanes, n_groups, coset_idx, 0, 0];
                let np_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("r2_ntt_p"),
                    contents: bytemuck::cast_slice(&np),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("r2_ntt_bg"),
                    layout: &self.pipe_ntt_stage_w32.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: np_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: tw_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: cw_buf.as_entire_binding() },
                    ],
                });
                stages.push((bg, wx, wy, wz));
                rem -= d;
            }
            stages
        };
        let stages_lo = make_coset_stages(cw_lo_buf, 0);
        let stages_hi = make_coset_stages(cw_hi_buf, 1);
        let half_bytes = (msg_len as u64) * (lanes as u64) * 8;

        let t0 = Instant::now();
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let r_tiles = msg_len.div_ceil(16);
            let (py, pz) = dispatch_2d(r_tiles);
            let px = lanes.div_ceil(16);
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_ntt_pad);
            pass.set_bind_group(0, &pad_bg, &[]);
            pass.dispatch_workgroups(px, py, pz);
        }
        // Top butterfly (`level = log_sub`, twiddle == 0) copies transposed witness into BOTH halves!
        enc.copy_buffer_to_buffer(cw_lo_buf, 0, cw_hi_buf, 0, half_bytes);
        for (bg, wx, wy, wz) in stages_lo.iter().chain(stages_hi.iter()) {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_ntt_stage_w32);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(*wx, *wy, *wz);
        }
        self.queue.submit(Some(enc.finish()));
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        t0.elapsed().as_secs_f64() * 1e3
    }

    /// Build a full Keccak-384 Merkle tree into pre-allocated VRAM `level_bufs` (ZERO per-proof VRAM allocs!).
    pub fn build_merkle_384_vram_tree_into(
        &self,
        leaf_bufs: &[(&wgpu::Buffer, u32)],
        level_bufs: &[wgpu::Buffer],
        stride_bytes: u32,
        pad_byte: u8,
    ) -> (Digest384, f64) {
        let stride_u32 = stride_bytes / 4;
        let total_leaves: u32 = leaf_bufs.iter().map(|(_, n)| *n).sum();
        let depth = total_leaves.trailing_zeros() as usize;
        assert_eq!(level_bufs.len(), depth + 1);

        let mut leaf_bgs = Vec::new();
        let mut offset = 0u32;
        for &(lbuf, count) in leaf_bufs {
            let params = [count, stride_u32, pad_byte as u32, offset];
            let p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("leaf_p"), contents: bytemuck::cast_slice(&params), usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("leaf_bg"),
                layout: &self.pipe_hash_leaves.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: lbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: level_bufs[0].as_entire_binding() },
                ],
            });
            leaf_bgs.push((bg, count));
            offset += count;
        }

        let mut level_steps = Vec::with_capacity(depth);
        let mut cur_nodes = total_leaves;
        for lv in 0..depth {
            let n_parents = cur_nodes / 2;
            let params = [n_parents, pad_byte as u32, 0, 0];
            let p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lv_p"), contents: bytemuck::cast_slice(&params), usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lv_bg"),
                layout: &self.pipe_hash_level.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: level_bufs[lv].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: level_bufs[lv + 1].as_entire_binding() },
                ],
            });
            level_steps.push((bg, n_parents));
            cur_nodes = n_parents;
        }

        let t0 = Instant::now();
        let mut enc = self.device.create_command_encoder(&Default::default());
        for (bg, count) in &leaf_bgs {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_hash_leaves);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(count.div_ceil(128), 1, 1);
        }
        for (bg, n_parents) in &level_steps {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_hash_level);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(n_parents.div_ceil(128), 1, 1);
        }
        self.queue.submit(Some(enc.finish()));
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let ms = t0.elapsed().as_secs_f64() * 1e3;

        let root: Digest384 = self.read_buffer_bytes(&level_bufs[depth], DIGEST_BYTES as u64).try_into().unwrap();
        (root, ms)
    }

    /// Extract a bit-exact `keccak_warp_v1::merkle::PrunedOpening` directly from VRAM `leaf_bufs` + `level_bufs`
    /// in ONE batched copy encoder (`< 2 ms`, ZERO full-tree readback!).
    pub fn open_pruned_merkle_384_vram(
        &self,
        leaf_bufs: &[(&wgpu::Buffer, u32)],
        level_bufs: &[wgpu::Buffer],
        stride_bytes: u32,
        query_indices: &[usize],
    ) -> keccak_warp_v1::merkle::PrunedOpening {
        use std::collections::BTreeSet;
        let depth = level_bufs.len() - 1;
        let num_leaves = 1usize << depth;
        let unique: Vec<usize> = {
            let set: BTreeSet<usize> = query_indices.iter().copied().collect();
            set.into_iter().collect()
        };

        // Match `keccak_warp_v1::merkle::MerkleTree::open_pruned` sibling order 100% bit-exact!
        let mut cur_level: BTreeSet<usize> = unique.iter().map(|&i| num_leaves + i).collect();
        let mut sib_coords: Vec<(usize, usize)> = Vec::new();
        let mut lv = 0usize;
        while cur_level.len() > 1 || *cur_level.iter().next().unwrap() > 1 {
            let base = num_leaves >> lv;
            let mut next_level = BTreeSet::new();
            for &node in &cur_level {
                let sib = node ^ 1;
                if !cur_level.contains(&sib) {
                    sib_coords.push((lv, sib - base));
                }
                next_level.insert(node >> 1);
            }
            cur_level = next_level;
            lv += 1;
            if cur_level.len() == 1 && *cur_level.iter().next().unwrap() == 1 {
                break;
            }
        }

        let leaf_sb = stride_bytes as u64;
        let total_leaf_bytes = (unique.len() as u64) * leaf_sb;
        let total_sib_bytes = (sib_coords.len() as u64) * (DIGEST_BYTES as u64);

        let rb_leaves = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pruned_leaves_rb"),
            size: total_leaf_bytes.max(32),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rb_sibs = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pruned_sibs_rb"),
            size: total_sib_bytes.max(32),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc = self.device.create_command_encoder(&Default::default());
        for (qi, &leaf_idx) in unique.iter().enumerate() {
            let mut rem = leaf_idx as u32;
            for &(lbuf, count) in leaf_bufs {
                if rem < count {
                    enc.copy_buffer_to_buffer(
                        lbuf,
                        (rem as u64) * leaf_sb,
                        &rb_leaves,
                        (qi as u64) * leaf_sb,
                        leaf_sb,
                    );
                    break;
                }
                rem -= count;
            }
        }
        for (si, &(s_lv, s_idx)) in sib_coords.iter().enumerate() {
            enc.copy_buffer_to_buffer(
                &level_bufs[s_lv],
                (s_idx as u64) * (DIGEST_BYTES as u64),
                &rb_sibs,
                (si as u64) * (DIGEST_BYTES as u64),
                DIGEST_BYTES as u64,
            );
        }
        self.queue.submit(Some(enc.finish()));

        let l_slice = rb_leaves.slice(0..total_leaf_bytes);
        let s_slice = rb_sibs.slice(0..total_sib_bytes);
        l_slice.map_async(wgpu::MapMode::Read, |_| {});
        if total_sib_bytes > 0 {
            s_slice.map_async(wgpu::MapMode::Read, |_| {});
        }
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let l_raw = l_slice.get_mapped_range().unwrap();
        let leaves: Vec<(usize, Vec<u8>)> = unique
            .iter()
            .enumerate()
            .map(|(qi, &idx)| {
                let off = qi * (stride_bytes as usize);
                (idx, l_raw[off..off + (stride_bytes as usize)].to_vec())
            })
            .collect();
        drop(l_raw);
        rb_leaves.unmap();

        let siblings: Vec<Digest384> = if total_sib_bytes > 0 {
            let s_raw = s_slice.get_mapped_range().unwrap();
            let v: Vec<Digest384> = (0..sib_coords.len())
                .map(|si| {
                    let off = si * DIGEST_BYTES;
                    s_raw[off..off + DIGEST_BYTES].try_into().unwrap()
                })
                .collect();
            drop(s_raw);
            rb_sibs.unmap();
            v
        } else {
            Vec::new()
        };

        keccak_warp_v1::merkle::PrunedOpening { leaves, siblings }
    }

    pub fn run_warp8_accum_and_merkle(
        &self,
        cw_bufs: &[&wgpu::Buffer; 8],
        block_len: u32,
        lanes: u32,
        beta_pows: &[E256; 8],
        pad_byte: u8,
    ) -> (Vec<wgpu::Buffer>, Digest384, f64, f64) {
        let total_elems = (block_len as u64) * (lanes as u64);
        let total_bytes = total_elems * 32;
        let max_half = self.max_storage_binding.min(1024 * 1024 * 1024);
        let n_splits: u32 = if total_bytes > max_half { 2 } else { 1 };
        let leaves_per_split = block_len / n_splits;
        let elems_per_split = (leaves_per_split as u64) * (lanes as u64);

        let luts = build_warp8_m4ri_luts(beta_pows);
        let lut_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("warp8_luts"), contents: bytemuck::cast_slice(&luts), usage: wgpu::BufferUsages::STORAGE,
        });

        let mut acc_bufs = Vec::with_capacity(n_splits as usize);
        let mut dispatches = Vec::with_capacity(n_splits as usize);
        for s in 0..n_splits {
            let acc_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("acc_cw_split"), size: elems_per_split * 32,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
            });
            let params = [elems_per_split as u32, (s as u64 * elems_per_split) as u32, 0, 0];
            let p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("warp8_p"), contents: bytemuck::cast_slice(&params), usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("warp8_bg"),
                layout: &self.pipe_warp8.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: lut_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: cw_bufs[0].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: cw_bufs[1].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: cw_bufs[2].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: cw_bufs[3].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: cw_bufs[4].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: cw_bufs[5].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: cw_bufs[6].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: cw_bufs[7].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 10, resource: acc_buf.as_entire_binding() },
                ],
            });
            acc_bufs.push(acc_buf);
            dispatches.push(bg);
        }

        let t0 = Instant::now();
        let mut enc = self.device.create_command_encoder(&Default::default());
        let (wx, wy) = dispatch_2d((elems_per_split as u32).div_ceil(1024));
        for bg in &dispatches {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_warp8);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        self.queue.submit(Some(enc.finish()));
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let accum_ms = t0.elapsed().as_secs_f64() * 1e3;

        let leaf_refs: Vec<(&wgpu::Buffer, u32)> = acc_bufs.iter().map(|b| (b, leaves_per_split)).collect();
        let (root, merkle_ms) = self.build_merkle_384_vram(&leaf_refs, lanes * 32, pad_byte);
        (acc_bufs, root, accum_ms, merkle_ms)
    }

    /// Full 12-Layer Depth-12 `E256` Keccak GKR Prover on GPU (Optimized v2):
    /// - Persistent VRAM workspace (zero per-round allocations!)
    /// - 8x32 butterfly M4RI-8 `g_poly` & `round0_sc`
    /// - ZERO-E256-mul Round-1 u16-direct skip (`gkr_round1_sc_quad` + `gkr_round1_sc_lin`)
    /// - Fused 2-round fold (`gkr_round01_fold`) writing ONLY half-size `s_buf` (`(n_packs/2) * 1600`)!
    /// - VGPR-spill-free `@workgroup_size(64)` `gkr_pack_sc_eval` for rounds 2+!
    pub fn prove_keccak_gkr_12layers_gpu(
        &self,
        in_states_buf: &wgpu::Buffer,
        b: usize,
        tr: &mut Transcript,
        verify_claims: bool,
    ) -> (Vec<GkrLayerOutput>, Vec<E256>, E256, wgpu::Buffer, GkrBreakdownMs) {
        assert!(b >= 5, "Optimized Round-1 skip requires b >= 5 (n_packs >= 2)");
        let t_total = Instant::now();
        let mut tm = GkrBreakdownMs::default();

        let n_perms = 1usize << b;
        let n_packs = 1usize << (b - 4);
        let n_grp = n_packs.div_ceil(32);
        let n_grp16 = n_packs.div_ceil(16);
        let half1 = n_packs / 2;
        let n_grp16_h = half1.div_ceil(16);

        // Persistent VRAM allocations reused across ALL 12 layers!
        let slab_bytes = (6 * 2 * n_grp * 25600 * 4) as u64;
        let slab0 = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gkr_slab0"), size: slab_bytes, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false,
        });
        let slab1 = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gkr_slab1"), size: slab_bytes, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false,
        });
        let witness_k_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("witness_k"), size: (n_perms * 64 * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        });
        let s_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gkr_sbuf_half"), size: (half1 * 1600 * 32) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        });

        let max_ps_wgs = ((half1 / 2).div_ceil(128).max(1) * 25) as u32;
        let partials_elems = (((n_grp16 as u32) * 141)
            .max((n_grp16_h as u32) * 282)
            .max(max_ps_wgs * 2)) as u64;
        let partials_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gkr_partials"), size: partials_elems * 32,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        });
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gkr_out"), size: 512 * 32,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        });
        let staging_rb = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gkr_staging_rb"), size: (max_ps_wgs * 2).max(512) as u64 * 32,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });

        let uniform_a = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("u_a"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let uniform_pf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("u_pf"), size: 48, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let uniform_red = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("u_red"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let u_red_1 = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ured1"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let lam_m4ri_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lam_m4ri4"), size: (400 * 16 * 32) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let tail_rb_size = (32.min(half1) * 1600 * 32) as u64;
        let tail_gpu_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gkr_tail_gpu"), size: tail_rb_size.max(32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        });
        let tail_rb = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gkr_tail_rb"), size: tail_rb_size.max(32),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let eq_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eq_buf"), size: (n_packs * 32) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let fold01_wscaled_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("f01_wscaled"), size: (64 * 32) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let alpha_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("alpha_buf"), size: (1600 * 32) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let lin_bias_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lin_bias_buf"), size: (1600 * 32) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });

        // Pre-create reusable bind groups for slab0 & slab1!
        let make_slab_bgs = |slab: &wgpu::Buffer| {
            let bg_gp = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gp_bg"), layout: &self.pipe_gkr_gpoly_r0.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: slab.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: lam_m4ri_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: eq_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.rmfe_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: partials_buf.as_entire_binding() },
                ],
            });
            let bg_r1q = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("r1q_bg"), layout: &self.pipe_gkr_r1_quad.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: slab.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: lam_m4ri_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: eq_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.rmfe_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: partials_buf.as_entire_binding() },
                ],
            });
            let bg_r1l = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("r1l_bg"), layout: &self.pipe_gkr_r1_lin.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: slab.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: lam_m4ri_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: eq_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: partials_buf.as_entire_binding() },
                ],
            });
            let bg_f01 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("f01_bg"), layout: &self.pipe_gkr_r01_fold.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: slab.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: fold01_wscaled_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: alpha_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: s_buf.as_entire_binding() },
                ],
            });
            (bg_gp, bg_r1q, bg_r1l, bg_f01)
        };
        let (bg_gp0, bg_r1q_0, bg_r1l_0, bg_f01_0) = make_slab_bgs(&slab0);
        let (bg_gp1, bg_r1q_1, bg_r1l_1, bg_f01_1) = make_slab_bgs(&slab1);

        let bg_ps = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ps_bg"), layout: &self.pipe_gkr_pack_sc.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: s_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: eq_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: lin_bias_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: partials_buf.as_entire_binding() },
            ],
        });
        let bg_pf = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pf_bg"), layout: &self.pipe_gkr_pack_fold.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_pf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: s_buf.as_entire_binding() },
            ],
        });
        let bg_gt = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gt_bg"), layout: &self.pipe_gkr_gather_tail.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: s_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: tail_gpu_buf.as_entire_binding() },
            ],
        });
        let make_red_bg = |ub: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("red_bg"), layout: &self.pipe_reduce_e256.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: partials_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: out_buf.as_entire_binding() },
                ],
            })
        };
        let bg_red = make_red_bg(&uniform_red);
        let bg_red_1 = make_red_bg(&u_red_1);

        // Step A: 24-round Keccak-f[1600] depth-12 coalesced 32-pack witness generation in VRAM
        let t_wg = Instant::now();
        {
            let wg_p = [n_packs as u32, n_grp as u32, 0, 0];
            self.queue.write_buffer(&uniform_a, 0, bytemuck::cast_slice(&wg_p));
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("wg_bg"), layout: &self.pipe_witness_gen.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: in_states_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: slab0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: slab1.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: witness_k_buf.as_entire_binding() },
                ],
            });
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipe_witness_gen);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups((n_packs as u32).div_ceil(16).max(1), 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        }
        tm.witness_gen_ms = t_wg.elapsed().as_secs_f64() * 1e3;

        // Step B: Initial challenges
        let t_gl0 = Instant::now();
        let r_pack: Vec<E256> = (0..(b - 4)).map(|_| tr.challenge_e256()).collect();
        let r_inpack: Vec<E256> = (0..4).map(|_| tr.challenge_e256()).collect();
        let r_mid_lane: Vec<E256> = (0..5).map(|_| tr.challenge_e256()).collect();
        let r_mid_bit: Vec<E256> = (0..6).map(|_| tr.challenge_e256()).collect();
        let r_out_lane0 = tr.challenge_e256();
        let r_out_bit: Vec<E256> = (0..6).map(|_| tr.challenge_e256()).collect();
        let alpha_seg = tr.challenge_e256();

        let eq_mid_lane = eq_table_e256(&r_mid_lane);
        let eq_mid_bit = eq_table_e256(&r_mid_bit);
        let eq_out_bit = eq_table_e256(&r_out_bit);
        let mut lambda_mid = vec![E256::ZERO; 1600];
        for lane in 0..25 {
            for z in 0..64 { lambda_mid[(lane << 6) | z] = eq_mid_lane[lane] * eq_mid_bit[z]; }
        }
        let mut lambda_out = vec![E256::ZERO; 1600];
        let eq_ol = [E256::ONE + r_out_lane0, r_out_lane0];
        for lane in 0..2 {
            for z in 0..64 { lambda_out[(lane << 6) | z] = eq_ol[lane] * eq_out_bit[z]; }
        }

        let mut w_cur: [E256; 16] = eq_table_e256(&r_inpack).try_into().unwrap();
        let mut r_cur = Vec::with_capacity(b - 3);
        r_cur.push(E256::ZERO);
        r_cur.extend_from_slice(&r_pack);
        let mut lam_cur = lambda_mid.clone();
        let mut claim_cur = E256::ZERO;

        let rmfe = rmfe_tables();
        let one_poly = rmfe.emb_all1;
        let mut layers = Vec::with_capacity(12);
        tm.host_glue_ms += t_gl0.elapsed().as_secs_f64() * 1e3;

        // Step C: 12 GKR Layers
        for d in 0..12usize {
            let (bg_gp, bg_r1q, bg_r1l, bg_f01) = if d < 6 {
                (&bg_gp0, &bg_r1q_0, &bg_r1l_0, &bg_f01_0)
            } else {
                (&bg_gp1, &bg_r1q_1, &bg_r1l_1, &bg_f01_1)
            };
            let local_layer = (d % 6) as u32;

            let t_prep = Instant::now();
            let eq_rest_r0: Vec<E256> = if d == 0 {
                eq_table_e256(&r_pack)
            } else {
                eq_table_e256(&r_cur[1..])
            };
            let eq_rest_raw: Vec<[u32; 8]> = eq_rest_r0.iter().map(|v| v.to_u32x8()).collect();
            self.queue.write_buffer(&eq_buf, 0, bytemuck::cast_slice(&eq_rest_raw));
            let lam_m4ri = build_lam_m4ri4(&lam_cur, 400);
            self.queue.write_buffer(&lam_m4ri_buf, 0, bytemuck::cast_slice(&lam_m4ri));
            tm.host_glue_ms += t_prep.elapsed().as_secs_f64() * 1e3;

            // 5a + 5b FUSED: `G_d(X) + Round-0 Sumcheck` in ONE coalesced 18 KiB SoA-64 M4RI-4 butterfly pass!
            let t_gp = Instant::now();
            let run_gpoly_r0 = |n_lanes: u32| -> Vec<E256> {
                self.queue.write_buffer(&uniform_a, 0, bytemuck::cast_slice(&[local_layer, n_packs as u32, n_grp as u32, n_lanes]));
                self.queue.write_buffer(&uniform_red, 0, bytemuck::cast_slice(&[n_grp16 as u32, 141u32, 0u32, 0u32]));
                let mut enc = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.pipe_gkr_gpoly_r0);
                    pass.set_bind_group(0, bg_gp, &[]);
                    pass.dispatch_workgroups(n_grp16 as u32, 3, 1);
                    pass.set_pipeline(&self.pipe_reduce_e256);
                    pass.set_bind_group(0, &bg_red, &[]);
                    pass.dispatch_workgroups(141u32.div_ceil(64), 1, 1);
                }
                enc.copy_buffer_to_buffer(&out_buf, 0, &staging_rb, 0, 141 * 32);
                self.queue.submit(Some(enc.finish()));
                self.read_staging_e256(&staging_rb, 141)
            };

            let (g_poly, r0_mid, r0_out_opt): ([E256; 47], Vec<E256>, Option<Vec<E256>>) = if d == 0 {
                let res_m = run_gpoly_r0(25);
                let lam_out_m4ri = build_lam_m4ri4(&lambda_out, 32);
                self.queue.write_buffer(&lam_m4ri_buf, 0, bytemuck::cast_slice(&lam_out_m4ri));
                let res_o = run_gpoly_r0(2);
                let g: [E256; 47] = core::array::from_fn(|i| res_m[i] + alpha_seg * res_o[47 + i]);
                (g, res_m, Some(res_o))
            } else {
                let res = run_gpoly_r0(25);
                let r0_var = r_cur[0];
                let one_p_r0 = E256::ONE + r0_var;
                let g: [E256; 47] = core::array::from_fn(|i| one_p_r0 * res[i] + r0_var * res[47 + i]);
                (g, res, None)
            };
            tm.g_poly_ms += t_gp.elapsed().as_secs_f64() * 1e3;

            let t_mid = Instant::now();
            if verify_claims && d > 0 {
                let proj_g = rmfe_proj_e256(&g_poly);
                let w_sum_prev = w_cur.iter().fold(E256::ZERO, |a, &x| a + x);
                let mut iota_term = E256::ZERO;
                let (s0_w, s1_w) = (E256::ONE + r_cur[0], r_cur[0]);
                for z in 0..64 {
                    if (RC[11 - d] >> z) & 1 == 1 { iota_term += s0_w * lam_cur[z]; }
                    if (RC[23 - d] >> z) & 1 == 1 { iota_term += s1_w * lam_cur[z]; }
                }
                let lhs = (0..16).fold(E256::ZERO, |a, i| a + w_cur[i] * proj_g[i]) + w_sum_prev * iota_term;
                assert_eq!(lhs, claim_cur, "GPU GKR layer {d} G_poly claim mismatch!");
            }

            for &c in &g_poly { tr.absorb_e256(c); }
            let tau = tr.challenge_e256();
            let tau_pows: [E256; 47] = powers_e256(tau, 47).try_into().unwrap();
            let mut w_next = [E256::ZERO; 16];
            for i in 0..16 { w_next[i] = eval_poly_u32_e256(rmfe.emb_basis[i], &tau_pows); }
            let w_sum = eval_poly_u32_e256(one_poly, &tau_pows);
            let mut sc_claim = eval_poly47_e256(&g_poly, tau);

            let num_pack_rounds = b - 3;
            let mut sumcheck_msgs = Vec::with_capacity(num_pack_rounds + 11);
            let mut f_pack = Vec::with_capacity(num_pack_rounds);

            // Round-0 sumcheck message directly from fused `(S_0, S_1, S_inf)` — ZERO extra GPU pass!
            let eval47 = |s: &[E256]| -> E256 {
                let arr: [E256; 47] = s.try_into().unwrap();
                eval_poly47_e256(&arr, tau)
            };
            let msg0 = if d == 0 {
                let res_o = r0_out_opt.as_ref().unwrap();
                let (s0_m, s1_m, sinf_m) = (eval47(&r0_mid[0..47]), eval47(&r0_mid[47..94]), eval47(&r0_mid[94..141]));
                let slin_m = s0_m + s1_m + sinf_m;
                let sx_m = s0_m + slin_m.times_x() + sinf_m.times_x2();
                let sx1_m = sx_m + s0_m + s1_m;

                let (s0_o, s1_o, sinf_o) = (eval47(&res_o[0..47]), eval47(&res_o[47..94]), eval47(&res_o[94..141]));
                let slin_o = s0_o + s1_o + sinf_o;
                let sx_o = s0_o + slin_o.times_x() + sinf_o.times_x2();
                let sx1_o = sx_o + s0_o + s1_o;

                Deg3Msg {
                    g0: s0_m,
                    gx: (sx_m + sx_m.times_x()) + alpha_seg * sx_o.times_x(),
                    gx1: sx1_m.times_x() + alpha_seg * (sx1_o + sx1_o.times_x()),
                }
            } else {
                let r0_var = r_cur[0];
                let (s0, s1, sinf) = (eval47(&r0_mid[0..47]), eval47(&r0_mid[47..94]), eval47(&r0_mid[94..141]));
                let slin = s0 + s1 + sinf;
                let sx = s0 + slin.times_x() + sinf.times_x2();
                let sx1 = sx + s0 + s1;
                Deg3Msg {
                    g0: (E256::ONE + r0_var) * s0,
                    gx: (E256::ONE + r0_var + E256::from(K::X)) * sx,
                    gx1: (r0_var + E256::from(K::X)) * sx1,
                }
            };

            tr.absorb_e256(msg0.g0); tr.absorb_e256(msg0.gx); tr.absorb_e256(msg0.gx1);
            sumcheck_msgs.push(msg0);
            let chal0 = tr.challenge_e256();
            sc_claim = msg0.eval(sc_claim, chal0);
            f_pack.push(chal0);

            let lam_active: Vec<E256> = if d == 0 {
                let one_p_c = E256::ONE + chal0;
                let c_alpha = chal0 * alpha_seg;
                (0..1600).map(|j| {
                    if j < 128 { one_p_c * lambda_mid[j] + c_alpha * lambda_out[j] } else { one_p_c * lambda_mid[j] }
                }).collect()
            } else {
                lam_cur.clone()
            };
            let lam_w: Vec<E256> = lam_active.iter().map(|&l| l * w_sum).collect();
            let mut eq_cur: Vec<E256> = if d == 0 {
                eq_rest_r0
            } else {
                let scale0 = E256::ONE + r_cur[0] + chal0;
                eq_rest_r0.iter().map(|&e| e * scale0).collect()
            };

            // Upload eq_r1_rest (size half1) and lam_active M4RI (for d==0 it changed; for d>=1 lam_m4ri_buf ALREADY has it!)
            let eq_r1_rest_raw: Vec<[u32; 8]> = (0..half1).map(|p| (eq_cur[p] + eq_cur[p + half1]).to_u32x8()).collect();
            self.queue.write_buffer(&eq_buf, 0, bytemuck::cast_slice(&eq_r1_rest_raw));
            if d == 0 {
                let lam_act_m4ri = build_lam_m4ri4(&lam_active, 400);
                self.queue.write_buffer(&lam_m4ri_buf, 0, bytemuck::cast_slice(&lam_act_m4ri));
            }
            tm.host_glue_ms += t_mid.elapsed().as_secs_f64() * 1e3;

            // 5b-2: 2-POLY ROUND 1 DIRECTLY FROM COALESCED u16 PACKS — 16-pack 24-VGPR SoA64 M4RI4!
            let t_r1 = Instant::now();
            self.queue.write_buffer(&uniform_a, 0, bytemuck::cast_slice(&[local_layer, n_grp as u32, half1 as u32, 0u32]));
            self.queue.write_buffer(&uniform_red, 0, bytemuck::cast_slice(&[n_grp16_h as u32, 282u32, 0u32, 0u32]));
            self.queue.write_buffer(&u_red_1, 0, bytemuck::cast_slice(&[n_grp16_h as u32, 32u32, 282u32, 0u32]));

            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipe_gkr_r1_quad);
                pass.set_bind_group(0, bg_r1q, &[]);
                pass.dispatch_workgroups(n_grp16_h as u32, 6, 1);
                pass.set_pipeline(&self.pipe_reduce_e256);
                pass.set_bind_group(0, &bg_red, &[]);
                pass.dispatch_workgroups(282u32.div_ceil(64), 1, 1);
            }
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipe_gkr_r1_lin);
                pass.set_bind_group(0, bg_r1l, &[]);
                pass.dispatch_workgroups(n_grp16_h as u32, 1, 1);
                pass.set_pipeline(&self.pipe_reduce_e256);
                pass.set_bind_group(0, &bg_red_1, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&out_buf, 0, &staging_rb, 0, 314 * 32);
            self.queue.submit(Some(enc.finish()));
            let r1_all = self.read_staging_e256(&staging_rb, 314);

            let c0 = chal0;
            let c0b = E256::ONE + c0;
            let c0_sq = c0.square();
            let c0b_sq = c0b.square();
            let c0_c0b = c0 * c0b;

            let q00_0   = eval47(&r1_all[0..47]);
            let q00_inf = eval47(&r1_all[47..94]);
            let q11_0   = eval47(&r1_all[94..141]);
            let q11_inf = eval47(&r1_all[141..188]);
            let q01_0   = eval47(&r1_all[188..235]);
            let q01_inf = eval47(&r1_all[235..282]);
            let lin = &r1_all[282..314];

            let mut lin0 = E256::ZERO;
            let mut lin1 = E256::ZERO;
            for i in 0..16 {
                let wi = w_sum * w_next[i];
                lin0 += wi * lin[i];
                lin1 += wi * lin[16 + i];
            }
            let r1_var = if d == 0 { r_pack[0] } else { r_cur[1] };
            assert_ne!(r1_var, E256::ZERO);
            let s0_r1 = c0b * lin0 + c0 * lin1 + c0b_sq * q00_0 + c0_sq * q11_0 + c0_c0b * q01_0;
            let sinf_r1 = c0b_sq * q00_inf + c0_sq * q11_inf + c0_c0b * q01_inf;
            let g0_r1 = (E256::ONE + r1_var) * s0_r1;
            let s1_r1 = (sc_claim + g0_r1) * r1_var.inv();
            let slin_r1 = s0_r1 + s1_r1 + sinf_r1;
            let sx_r1 = s0_r1 + slin_r1.times_x() + sinf_r1.times_x2();
            let sx1_r1 = sx_r1 + s0_r1 + s1_r1;
            let msg1 = Deg3Msg {
                g0: g0_r1,
                gx: (E256::ONE + r1_var + E256::from(K::X)) * sx_r1,
                gx1: (r1_var + E256::from(K::X)) * sx1_r1,
            };
            tm.round1_sc_ms += t_r1.elapsed().as_secs_f64() * 1e3;

            let t_r1g = Instant::now();
            tr.absorb_e256(msg1.g0); tr.absorb_e256(msg1.gx); tr.absorb_e256(msg1.gx1);
            sumcheck_msgs.push(msg1);
            let chal1 = tr.challenge_e256();
            sc_claim = msg1.eval(sc_claim, chal1);
            f_pack.push(chal1);

            for p in 0..half1 {
                eq_cur[p] = eq_cur[p] + (eq_cur[p] + eq_cur[p + half1]) * chal1;
            }
            eq_cur.truncate(half1);

            let (alpha_raw, alpha_inv, lin_bias_raw) = build_alpha_reparam(&lam_active, &lam_w);
            let f01_wscaled = build_round01_wscaled(&w_next, chal0, chal1);
            self.queue.write_buffer(&alpha_buf, 0, bytemuck::cast_slice(&alpha_raw));
            self.queue.write_buffer(&lin_bias_buf, 0, bytemuck::cast_slice(&lin_bias_raw));
            self.queue.write_buffer(&fold01_wscaled_buf, 0, bytemuck::cast_slice(&f01_wscaled));
            tm.host_glue_ms += t_r1g.elapsed().as_secs_f64() * 1e3;

            // Fused 2-round alpha[j]-scaled fold directly into half-size VRAM `s_buf` (`half1 * 1600`) — ZERO CPU wait!
            let t_f01 = Instant::now();
            {
                let u_f01 = [local_layer, n_grp as u32, half1 as u32, 0u32];
                self.queue.write_buffer(&uniform_a, 0, bytemuck::cast_slice(&u_f01));
                let n_p_chunks = (half1 as u32).div_ceil(2048).max(1);
                let mut enc = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.pipe_gkr_r01_fold);
                    pass.set_bind_group(0, bg_f01, &[]);
                    pass.dispatch_workgroups(1600, n_p_chunks, 1);
                }
                self.queue.submit(Some(enc.finish()));
            }
            tm.round01_fold_ms += t_f01.elapsed().as_secs_f64() * 1e3;

            // 5c: Remaining pack sumcheck rounds (`2..num_pack_rounds`) via 2-MUL GPU kernel (`cur_len > 32`) + Rayon CPU tail!
            let mut cur_len = half1;
            let mut host_s_tail: Option<Vec<E256>> = None;

            for round in 2..num_pack_rounds {
                let h = cur_len / 2;
                let r_var = if d == 0 { r_pack[round - 1] } else { r_cur[round] };
                if cur_len > 16 && host_s_tail.is_none() && r_var != E256::ZERO {
                    let t_ps = Instant::now();
                    let eq_rest_raw: Vec<[u32; 8]> = (0..h).map(|p| (eq_cur[p] + eq_cur[p + h]).to_u32x8()).collect();
                    self.queue.write_buffer(&eq_buf, 0, bytemuck::cast_slice(&eq_rest_raw));
                    let n_wx = (h as u32).div_ceil(128).max(1);
                    let total_wgs = n_wx * 25;
                    self.queue.write_buffer(&uniform_a, 0, bytemuck::cast_slice(&[h as u32, half1 as u32, 0u32, 0u32]));
                    self.queue.write_buffer(&uniform_red, 0, bytemuck::cast_slice(&[total_wgs, 2u32, 0u32, 0u32]));
                    let mut enc = self.device.create_command_encoder(&Default::default());
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&self.pipe_gkr_pack_sc);
                        pass.set_bind_group(0, &bg_ps, &[]);
                        pass.dispatch_workgroups(n_wx, 25, 1);
                        pass.set_pipeline(&self.pipe_reduce_e256);
                        pass.set_bind_group(0, &bg_red, &[]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                    enc.copy_buffer_to_buffer(&out_buf, 0, &staging_rb, 0, 2 * 32);
                    self.queue.submit(Some(enc.finish()));
                    let res = self.read_staging_e256(&staging_rb, 2);

                    let s0 = res[0];
                    let sinf = res[1];
                    let g0 = (E256::ONE + r_var) * s0;
                    let g1 = sc_claim + g0;
                    let s1 = g1 * r_var.inv();
                    let s_lin = s0 + s1 + sinf;
                    let sx = s0 + s_lin.times_x() + sinf.times_x2();
                    let sx1 = sx + s0 + s1;
                    let gx = (E256::ONE + r_var + E256::from(K::X)) * sx;
                    let gx1 = (r_var + E256::from(K::X)) * sx1;
                    let msg = Deg3Msg { g0, gx, gx1 };
                    tm.pack_sc_ms += t_ps.elapsed().as_secs_f64() * 1e3;

                    tr.absorb_e256(msg.g0); tr.absorb_e256(msg.gx); tr.absorb_e256(msg.gx1);
                    sumcheck_msgs.push(msg);
                    let chal = tr.challenge_e256();
                    sc_claim = msg.eval(sc_claim, chal);
                    f_pack.push(chal);

                    for p in 0..h {
                        eq_cur[p] = eq_cur[p] + (eq_cur[p] + eq_cur[p + h]) * chal;
                    }
                    eq_cur.truncate(h);

                    let t_pf = Instant::now();
                    let total_fold = (h * 1600) as u32;
                    let cw = chal.to_u32x8();
                    let u_pf = [
                        total_fold, h as u32, h.trailing_zeros(), half1 as u32,
                        cw[0], cw[1], cw[2], cw[3], cw[4], cw[5], cw[6], cw[7],
                    ];
                    self.queue.write_buffer(&uniform_pf, 0, bytemuck::cast_slice(&u_pf));
                    let (wx, wy) = dispatch_2d(total_fold.div_ceil(256));
                    let mut enc = self.device.create_command_encoder(&Default::default());
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&self.pipe_gkr_pack_fold);
                        pass.set_bind_group(0, &bg_pf, &[]);
                        pass.dispatch_workgroups(wx, wy, 1);
                    }
                    self.queue.submit(Some(enc.finish()));
                    tm.pack_fold_ms += t_pf.elapsed().as_secs_f64() * 1e3;
                } else {
                    let t_tail = Instant::now();
                    if host_s_tail.is_none() {
                        let elems = cur_len * 1600;
                        self.queue.write_buffer(&uniform_a, 0, bytemuck::cast_slice(&[cur_len as u32, half1 as u32, 0u32, 0u32]));
                        let mut enc = self.device.create_command_encoder(&Default::default());
                        {
                            let mut pass = enc.begin_compute_pass(&Default::default());
                            pass.set_pipeline(&self.pipe_gkr_gather_tail);
                            pass.set_bind_group(0, &bg_gt, &[]);
                            pass.dispatch_workgroups((elems as u32).div_ceil(256), 1, 1);
                        }
                        enc.copy_buffer_to_buffer(&tail_gpu_buf, 0, &tail_rb, 0, (elems * 32) as u64);
                        self.queue.submit(Some(enc.finish()));
                        let mut v = self.read_staging_e256(&tail_rb, elems);
                        v.par_chunks_exact_mut(1600).for_each(|row| {
                            for j in 0..1600 {
                                row[j] = row[j] * alpha_inv[j];
                            }
                        });
                        host_s_tail = Some(v);
                    }
                    let tail = host_s_tail.as_mut().unwrap();
                    let (s_lo, s_hi) = tail[..cur_len * 1600].split_at_mut(h * 1600);
                    let msg = if r_var != E256::ZERO {
                        let (s0, sinf) = s_lo
                            .par_chunks(1600)
                            .zip(s_hi.par_chunks(1600))
                            .enumerate()
                            .map(|(p, (r0, r1))| {
                                let (mut sum_0, mut sum_inf) = (E256::ZERO, E256::ZERO);
                                for j in 0..1600 {
                                    let lj = lam_active[j];
                                    let lw = lam_w[j];
                                    let j1 = along_x(j, 1);
                                    let j2 = along_x(j, 2);
                                    let a0 = r0[j];
                                    let b0 = r0[j1]; let db = b0 + r1[j1];
                                    let c0 = r0[j2]; let dc = c0 + r1[j2];
                                    sum_0 += lw * (a0 + c0) + lj * (b0 * c0);
                                    sum_inf += lj * (db * dc);
                                }
                                let e_rest = eq_cur[p] + eq_cur[p + h];
                                (e_rest * sum_0, e_rest * sum_inf)
                            })
                            .reduce(|| (E256::ZERO, E256::ZERO), |u, v| (u.0 + v.0, u.1 + v.1));
                        let g0 = (E256::ONE + r_var) * s0;
                        let s1 = (sc_claim + g0) * r_var.inv();
                        let s_lin = s0 + s1 + sinf;
                        let sx = s0 + s_lin.times_x() + sinf.times_x2();
                        let sx1 = sx + s0 + s1;
                        Deg3Msg {
                            g0,
                            gx: (E256::ONE + r_var + E256::from(K::X)) * sx,
                            gx1: (r_var + E256::from(K::X)) * sx1,
                        }
                    } else {
                        let (g0, gx, gx1) = s_lo
                            .par_chunks(1600)
                            .zip(s_hi.par_chunks(1600))
                            .enumerate()
                            .map(|(p, (r0, r1))| {
                                let (mut sum_a0, mut sum_da) = (E256::ZERO, E256::ZERO);
                                let (mut sum_q0, mut sum_qx, mut sum_qx1) = (E256::ZERO, E256::ZERO, E256::ZERO);
                                for j in 0..1600 {
                                    let lj = lam_active[j];
                                    let lw = lam_w[j];
                                    let j1 = along_x(j, 1);
                                    let j2 = along_x(j, 2);
                                    let a0 = r0[j]; let da = a0 + r1[j];
                                    sum_a0 += lw * a0; sum_da += lw * da;
                                    let b0 = r0[j1]; let db = b0 + r1[j1];
                                    let c0 = r0[j2]; let dc = c0 + r1[j2];
                                    let lb0 = lw + lj * b0; let ldb = lj * db;
                                    let lbx = lb0 + ldb.times_x(); let lbx1 = lbx + ldb;
                                    let cx = c0 + dc.times_x(); let cx1 = cx + dc;
                                    sum_q0 += lb0 * c0; sum_qx += lbx * cx; sum_qx1 += lbx1 * cx1;
                                }
                                let ax_sum = sum_a0 + sum_da.times_x();
                                let ax1_sum = ax_sum + sum_da;
                                let (e0, e1) = (eq_cur[p], eq_cur[p + h]);
                                let de = e0 + e1; let ex = e0 + de.times_x(); let ex1 = ex + de;
                                (e0 * (sum_a0 + sum_q0), ex * (ax_sum + sum_qx), ex1 * (ax1_sum + sum_qx1))
                            })
                            .reduce(|| (E256::ZERO, E256::ZERO, E256::ZERO), |u, v| (u.0 + v.0, u.1 + v.1, u.2 + v.2));
                        Deg3Msg { g0, gx, gx1 }
                    };
                    tr.absorb_e256(msg.g0); tr.absorb_e256(msg.gx); tr.absorb_e256(msg.gx1);
                    sumcheck_msgs.push(msg);
                    let chal = tr.challenge_e256();
                    sc_claim = msg.eval(sc_claim, chal);
                    f_pack.push(chal);
                    for p in 0..h {
                        eq_cur[p] = eq_cur[p] + (eq_cur[p] + eq_cur[p + h]) * chal;
                    }
                    eq_cur.truncate(h);
                    s_lo.par_chunks_mut(1600).zip(s_hi.par_chunks(1600)).for_each(|(r0, r1)| {
                        for j in 0..1600 {
                            r0[j] = r0[j] + (r0[j] + r1[j]) * chal;
                        }
                    });
                    tm.host_glue_ms += t_tail.elapsed().as_secs_f64() * 1e3;
                }
                cur_len = h;
            }

            // 5d: Tiny 11-round bit-position sumcheck (`2048` elements on CPU -> < 0.02 ms with pclmulqdq!)
            let t_pos = Instant::now();
            let s_vec: Vec<E256> = match host_s_tail {
                Some(v) => v[..1600].to_vec(),
                None => {
                    self.queue.write_buffer(&uniform_a, 0, bytemuck::cast_slice(&[1u32, half1 as u32, 0u32, 0u32]));
                    let mut enc = self.device.create_command_encoder(&Default::default());
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&self.pipe_gkr_gather_tail);
                        pass.set_bind_group(0, &bg_gt, &[]);
                        pass.dispatch_workgroups(1600u32.div_ceil(256), 1, 1);
                    }
                    enc.copy_buffer_to_buffer(&tail_gpu_buf, 0, &tail_rb, 0, 1600 * 32);
                    self.queue.submit(Some(enc.finish()));
                    self.read_staging_e256(&tail_rb, 1600)
                        .into_iter()
                        .enumerate()
                        .map(|(j, v)| v * alpha_inv[j])
                        .collect()
                }
            };
            let eq_pack_val = eq_cur[0];
            let mut l_pos = vec![E256::ZERO; 2048];
            let mut a_pos = vec![E256::ZERO; 2048];
            let mut b_pos = vec![E256::ZERO; 2048];
            let mut c_pos = vec![E256::ZERO; 2048];
            for j in 0..1600 {
                l_pos[j] = eq_pack_val * lam_active[j];
                a_pos[j] = s_vec[j];
                b_pos[j] = s_vec[along_x(j, 1)];
                c_pos[j] = s_vec[along_x(j, 2)];
            }
            let mut f_pos = Vec::with_capacity(11);
            let mut pos_half = 1024usize;
            for _ in 0..11 {
                let (mut g0, mut gx, mut gx1) = (E256::ZERO, E256::ZERO, E256::ZERO);
                for j in 0..pos_half {
                    let (l0, dl) = (l_pos[j], l_pos[j] + l_pos[j + pos_half]);
                    let (a0, da) = (a_pos[j], a_pos[j] + a_pos[j + pos_half]);
                    let (b0, db) = (b_pos[j], b_pos[j] + b_pos[j + pos_half]);
                    let (c0, dc) = (c_pos[j], c_pos[j] + c_pos[j + pos_half]);
                    let (lx, ax, bx, cx) = (l0 + dl.times_x(), a0 + da.times_x(), b0 + db.times_x(), c0 + dc.times_x());
                    let (lx1, ax1, bx1, cx1) = (lx + dl, ax + da, bx + db, cx + dc);
                    g0 += l0 * (w_sum * a0 + (w_sum + b0) * c0);
                    gx += lx * (w_sum * ax + (w_sum + bx) * cx);
                    gx1 += lx1 * (w_sum * ax1 + (w_sum + bx1) * cx1);
                }
                let msg = Deg3Msg { g0, gx, gx1 };
                tr.absorb_e256(msg.g0); tr.absorb_e256(msg.gx); tr.absorb_e256(msg.gx1);
                sumcheck_msgs.push(msg);
                let chal = tr.challenge_e256();
                sc_claim = msg.eval(sc_claim, chal);
                f_pos.push(chal);
                for j in 0..pos_half {
                    l_pos[j] = l_pos[j] + (l_pos[j] + l_pos[j + pos_half]) * chal;
                    a_pos[j] = a_pos[j] + (a_pos[j] + a_pos[j + pos_half]) * chal;
                    b_pos[j] = b_pos[j] + (b_pos[j] + b_pos[j + pos_half]) * chal;
                    c_pos[j] = c_pos[j] + (c_pos[j] + c_pos[j + pos_half]) * chal;
                }
                pos_half /= 2;
            }
            let evals = [a_pos[0], b_pos[0], c_pos[0]];
            if verify_claims {
                assert_eq!(
                    l_pos[0] * (w_sum * evals[0] + (w_sum + evals[1]) * evals[2]),
                    sc_claim,
                    "GPU GKR layer {d} pos sumcheck terminal mismatch!"
                );
            }
            for &e in &evals { tr.absorb_e256(e); }

            let beta = tr.challenge_e256();
            let beta2 = beta.square();
            claim_cur = evals[0] + beta * evals[1] + beta2 * evals[2];
            let eq_fpos = eq_table_e256(&f_pos);
            let mut lam_flat = vec![E256::ZERO; 1600];
            for j in 0..1600 {
                lam_flat[j] = eq_fpos[j] + beta * eq_fpos[along_x(j, 4)] + beta2 * eq_fpos[along_x(j, 3)];
            }
            lam_cur = keccak_linear_transpose_e256(&lam_flat);
            w_cur = w_next;
            r_cur = f_pack;
            layers.push(GkrLayerOutput { g_poly, sumcheck_msgs, evals });
            tm.host_glue_ms += t_pos.elapsed().as_secs_f64() * 1e3;
        }

        tm.total_ms = t_total.elapsed().as_secs_f64() * 1e3;
        (layers, r_cur, claim_cur, witness_k_buf, tm)
    }

    pub fn upload_ntt_tables(&self, ntt: &AdditiveNtt) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ntt_tw_tables"),
            contents: bytemuck::cast_slice(&ntt.gpu_tw_tables),
            usage: wgpu::BufferUsages::STORAGE,
        })
    }
}
