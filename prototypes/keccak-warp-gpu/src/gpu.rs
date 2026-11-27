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
    pipe_gkr_g_poly: wgpu::ComputePipeline,
    pipe_gkr_r0_sc: wgpu::ComputePipeline,
    pipe_gkr_r1_quad: wgpu::ComputePipeline,
    pipe_gkr_r1_lin: wgpu::ComputePipeline,
    pipe_gkr_r01_fold: wgpu::ComputePipeline,
    pipe_gkr_pack_sc: wgpu::ComputePipeline,
    pipe_gkr_pack_fold: wgpu::ComputePipeline,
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

pub fn build_lam_m4ri8(lam: &[E256], n_chunks: usize) -> Vec<[u32; 8]> {
    let mut lut = vec![[0u32; 8]; n_chunks * 256];
    for c in 0..n_chunks {
        let base = c * 256;
        for bit in 0..8 {
            let w = lam[c * 8 + bit].to_u32x8();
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

pub fn build_e256_scalar_m4ri_lut(chal: E256) -> Vec<[u32; 8]> {
    let mut out = vec![[0u32; 8]; 32 * 256];
    for byte_idx in 0..32 {
        let base = byte_idx * 256;
        let limb_idx = byte_idx / 8;
        let bit_in_limb_base = (byte_idx % 8) * 8;
        for bit in 0..8 {
            let mut limbs = [0u64; 4];
            limbs[limb_idx] = 1u64 << (bit_in_limb_base + bit);
            let basis = E256::from_limbs(limbs);
            let w = (basis * chal).to_u32x8();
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
    out
}

/// Build the 4 x 512 = 2,048 E256 LUTs for fused 2-round fold `gkr_round01_fold`:
///   scales: `(1+c1)(1+c0)`, `(1+c1)*c0`, `c1*(1+c0)`, `c1*c0` x `w_next[0..16]`.
pub fn build_round01_fold_luts(w_next: &[E256; 16], chal0: E256, chal1: E256) -> Vec<[u32; 8]> {
    let c0b = E256::ONE + chal0;
    let c1b = E256::ONE + chal1;
    let scales = [c1b * c0b, c1b * chal0, chal1 * c0b, chal1 * chal0];
    let mut out = vec![[0u32; 8]; 2048];
    for (s_idx, &scale) in scales.iter().enumerate() {
        let dst = &mut out[s_idx * 512..(s_idx + 1) * 512];
        for half in 0..2 {
            let base = half * 256;
            for bit in 0..8 {
                let w = (w_next[half * 8 + bit] * scale).to_u32x8();
                let step = 1usize << bit;
                for j in 0..step {
                    let p = dst[base + j];
                    dst[base + j + step] = [
                        p[0] ^ w[0], p[1] ^ w[1], p[2] ^ w[2], p[3] ^ w[3],
                        p[4] ^ w[4], p[5] ^ w[5], p[6] ^ w[6], p[7] ^ w[7],
                    ];
                }
            }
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
            pipe_gkr_g_poly: make_pipe(&device, &mod_gkr, "gkr_g_poly", "gkr_g_poly"),
            pipe_gkr_r0_sc: make_pipe(&device, &mod_gkr, "gkr_r0_sc", "gkr_round0_sc"),
            pipe_gkr_r1_quad: make_pipe(&device, &mod_gkr, "gkr_r1_quad", "gkr_round1_sc_quad"),
            pipe_gkr_r1_lin: make_pipe(&device, &mod_gkr, "gkr_r1_lin", "gkr_round1_sc_lin"),
            pipe_gkr_r01_fold: make_pipe(&device, &mod_gkr, "gkr_r01_fold", "gkr_round01_fold"),
            pipe_gkr_pack_sc: make_pipe(&device, &mod_gkr, "gkr_pack_sc", "gkr_pack_sc_eval"),
            pipe_gkr_pack_fold: make_pipe(&device, &mod_gkr, "gkr_pack_fold", "gkr_pack_fold"),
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
            let wy = lanes.div_ceil(8);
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
            let (px, py) = dispatch_2d((total_elems as u32).div_ceil(256));
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_ntt_pad);
            pass.set_bind_group(0, &pad_bg, &[]);
            pass.dispatch_workgroups(px, py, 1);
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
        let n_half_packs = 2 * n_packs;
        let half1 = n_packs / 2;

        // Persistent VRAM allocations reused across ALL 12 layers!
        let slab_bytes = (6 * n_half_packs * 800 * 4) as u64;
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
        // HALF-SIZE `s_buf` thanks to fused 2-round fold! (419 MiB instead of 838 MiB at b=18!)
        let s_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gkr_sbuf_half"), size: (half1 * 1600 * 32) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        });

        let max_wg_g = (n_half_packs as u32).div_ceil(16).max(1);
        let max_wg_r0 = (n_packs as u32).div_ceil(8).max(1);
        let max_wg_r1l = (half1 as u32).div_ceil(16).max(1);
        let max_wg_ps = (half1 as u32 / 2).clamp(1, 2048);
        let partials_elems = ((max_wg_g * 47).max(max_wg_r0 * 141).max(max_wg_r1l * 96).max(max_wg_ps * 3)) as u64;
        let partials_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gkr_partials"), size: partials_elems * 32, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false,
        });
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gkr_out"), size: 519 * 32,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        });
        let staging_rb = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gkr_staging_rb"), size: 519 * 32,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });

        // Persistent mutable parameter/LUT buffers updated via `queue.write_buffer` (ZERO Vulkan allocs in loops!)
        let uniform_a = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("u_a"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let uniform_red = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("u_red"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        // Dedicated uniform buffers for single-submit batched Round-1 (Q00, Q11, Q01, LIN -> 1 submit, 1 readback!)
        let u_r1_q0 = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("ur1q0"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let u_r1_q1 = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("ur1q1"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let u_r1_q2 = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("ur1q2"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let u_r1_lin = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("ur1l"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let u_red_0 = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("ured0"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let u_red_1 = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("ured1"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let u_red_2 = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("ured2"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let u_red_3 = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("ured3"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let lam_m4ri_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lam_m4ri"), size: (200 * 256 * 32) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let eq_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eq_buf"), size: (n_half_packs * 32) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let lam_act_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lam_act"), size: (1600 * 32) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let lam_w_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lam_w"), size: (1600 * 32) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let fold01_lut_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("f01_lut"), size: (2048 * 32) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let chal_lut_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chal_lut"), size: (32 * 256 * 32) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });

        // Pre-create reusable bind groups for slab0 & slab1!
        let make_slab_bgs = |slab: &wgpu::Buffer| {
            let bg_gp = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gp_bg"), layout: &self.pipe_gkr_g_poly.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: slab.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: lam_m4ri_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: eq_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.rmfe_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: partials_buf.as_entire_binding() },
                ],
            });
            let bg_r0 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("r0_bg"), layout: &self.pipe_gkr_r0_sc.get_bind_group_layout(0),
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
            (bg_gp, bg_r0, bg_r1q)
        };
        let (bg_gp0, bg_r0_0, bg_r1q_0_unused) = make_slab_bgs(&slab0);
        let (bg_gp1, bg_r0_1, bg_r1q_1_unused) = make_slab_bgs(&slab1);

        let make_r1_batch_bgs = |slab: &wgpu::Buffer| {
            let mk_q = |ub: &wgpu::Buffer| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("r1q_bg"), layout: &self.pipe_gkr_r1_quad.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: slab.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: lam_m4ri_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: eq_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: self.rmfe_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: partials_buf.as_entire_binding() },
                    ],
                })
            };
            let bgl = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("r1l_bg"), layout: &self.pipe_gkr_r1_lin.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u_r1_lin.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: slab.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: lam_m4ri_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: eq_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: partials_buf.as_entire_binding() },
                ],
            });
            ([mk_q(&u_r1_q0), mk_q(&u_r1_q1), mk_q(&u_r1_q2)], bgl)
        };
        let (bg_r1q_0, bg_r1l_0) = make_r1_batch_bgs(&slab0);
        let (bg_r1q_1, bg_r1l_1) = make_r1_batch_bgs(&slab1);
        let _ = (bg_r1q_0_unused, bg_r1q_1_unused);

        let make_f01_bg = |slab: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("f01_bg"), layout: &self.pipe_gkr_r01_fold.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: slab.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: fold01_lut_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: s_buf.as_entire_binding() },
                ],
            })
        };
        let bg_f01_0 = make_f01_bg(&slab0);
        let bg_f01_1 = make_f01_bg(&slab1);

        let bg_ps = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ps_bg"), layout: &self.pipe_gkr_pack_sc.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: s_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: lam_act_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: lam_w_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: eq_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: partials_buf.as_entire_binding() },
            ],
        });
        let bg_pf = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pf_bg"), layout: &self.pipe_gkr_pack_fold.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: chal_lut_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: s_buf.as_entire_binding() },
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
        let bg_red_r1 = [make_red_bg(&u_red_0), make_red_bg(&u_red_1), make_red_bg(&u_red_2), make_red_bg(&u_red_3)];

        // Helper closure: dispatch + reduce + copy to staging + readback
        let dispatch_and_read = |pipe: &wgpu::ComputePipeline, bg: &wgpu::BindGroup, u_vals: [u32; 4], n_wg: u32, stride: u32| -> Vec<E256> {
            self.queue.write_buffer(&uniform_a, 0, bytemuck::cast_slice(&u_vals));
            let red_u = [n_wg, stride, 0, 0];
            self.queue.write_buffer(&uniform_red, 0, bytemuck::cast_slice(&red_u));
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(n_wg, 1, 1);
                pass.set_pipeline(&self.pipe_reduce_e256);
                pass.set_bind_group(0, &bg_red, &[]);
                pass.dispatch_workgroups(stride.div_ceil(64), 1, 1);
            }
            enc.copy_buffer_to_buffer(&out_buf, 0, &staging_rb, 0, (stride as u64) * 32);
            self.queue.submit(Some(enc.finish()));
            self.read_staging_e256(&staging_rb, stride as usize)
        };

        // Step A: 24-round Keccak-f[1600] depth-12 witness generation in VRAM
        let t_wg = Instant::now();
        {
            let wg_p = [n_packs as u32, n_half_packs as u32, 0, 0];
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
        let lambda_out_scaled: Vec<E256> = lambda_out[..128].iter().map(|&v| v * alpha_seg).collect();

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
            let (bg_gp, bg_r0, bg_r1q, bg_r1l, bg_f01) = if d < 6 {
                (&bg_gp0, &bg_r0_0, &bg_r1q_0, &bg_r1l_0, &bg_f01_0)
            } else {
                (&bg_gp1, &bg_r0_1, &bg_r1q_1, &bg_r1l_1, &bg_f01_1)
            };
            let local_layer = (d % 6) as u32;
            let layer_u32_offset = local_layer * (n_half_packs as u32) * 800u32;

            let t_prep = Instant::now();
            let eq_hp: Vec<E256> = if d == 0 {
                let ep = eq_table_e256(&r_pack);
                let mut v = Vec::with_capacity(n_half_packs);
                v.extend_from_slice(&ep);
                for &e in &ep { v.push(e * alpha_seg); }
                v
            } else {
                eq_table_e256(&r_cur)
            };
            let eq_hp_raw: Vec<[u32; 8]> = eq_hp.iter().map(|v| v.to_u32x8()).collect();
            self.queue.write_buffer(&eq_buf, 0, bytemuck::cast_slice(&eq_hp_raw));
            let lam_m4ri = build_lam_m4ri8(&lam_cur, 200);
            self.queue.write_buffer(&lam_m4ri_buf, 0, bytemuck::cast_slice(&lam_m4ri));
            tm.host_glue_ms += t_prep.elapsed().as_secs_f64() * 1e3;

            // 5a: G_d(X) on GPU (32 half-packs/WG 8x32 butterfly M4RI-8)
            let t_gp = Instant::now();
            let g_poly: [E256; 47] = if d == 0 {
                let g0 = dispatch_and_read(
                    &self.pipe_gkr_g_poly, bg_gp,
                    [layer_u32_offset, 0, n_packs as u32, 100],
                    (n_packs as u32).div_ceil(32).max(1), 47,
                );
                let lam_out_m4ri = build_lam_m4ri8(&lambda_out, 16);
                self.queue.write_buffer(&lam_m4ri_buf, 0, bytemuck::cast_slice(&lam_out_m4ri));
                let g1 = dispatch_and_read(
                    &self.pipe_gkr_g_poly, bg_gp,
                    [layer_u32_offset, n_packs as u32, n_packs as u32, 8],
                    (n_packs as u32).div_ceil(32).max(1), 47,
                );
                // Restore lam_mid M4RI for round0_sc
                self.queue.write_buffer(&lam_m4ri_buf, 0, bytemuck::cast_slice(&lam_m4ri));
                core::array::from_fn(|i| g0[i] + g1[i])
            } else {
                dispatch_and_read(
                    &self.pipe_gkr_g_poly, bg_gp,
                    [layer_u32_offset, 0, n_half_packs as u32, 100],
                    (n_half_packs as u32).div_ceil(32).max(1), 47,
                ).try_into().unwrap()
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
            tm.host_glue_ms += t_mid.elapsed().as_secs_f64() * 1e3;

            // 5b: Round 0 sumcheck on GPU (16 packs/WG 8x32 butterfly ZERO-E256-mul)
            let t_r0 = Instant::now();
            let n_wg_r0 = (n_packs as u32).div_ceil(16).max(1);
            let msg0 = if d == 0 {
                let r_a = dispatch_and_read(&self.pipe_gkr_r0_sc, bg_r0, [layer_u32_offset, n_packs as u32, 100, 1], n_wg_r0, 141);
                let lam_os_m4ri = build_lam_m4ri8(&lambda_out_scaled, 16);
                self.queue.write_buffer(&lam_m4ri_buf, 0, bytemuck::cast_slice(&lam_os_m4ri));
                let r_b = dispatch_and_read(&self.pipe_gkr_r0_sc, bg_r0, [layer_u32_offset, n_packs as u32, 8, 2], n_wg_r0, 141);
                let p0: [E256; 47] = r_a[0..47].try_into().unwrap();
                let px: [E256; 47] = core::array::from_fn(|i| r_a[47 + i] + r_b[47 + i]);
                let px1: [E256; 47] = core::array::from_fn(|i| r_a[94 + i] + r_b[94 + i]);
                Deg3Msg {
                    g0: eval_poly47_e256(&p0, tau),
                    gx: eval_poly47_e256(&px, tau),
                    gx1: eval_poly47_e256(&px1, tau),
                }
            } else {
                let r = dispatch_and_read(&self.pipe_gkr_r0_sc, bg_r0, [layer_u32_offset, n_packs as u32, 100, 0], n_wg_r0, 141);
                let p0: [E256; 47] = r[0..47].try_into().unwrap();
                let px: [E256; 47] = r[47..94].try_into().unwrap();
                let px1: [E256; 47] = r[94..141].try_into().unwrap();
                Deg3Msg {
                    g0: eval_poly47_e256(&p0, tau),
                    gx: eval_poly47_e256(&px, tau),
                    gx1: eval_poly47_e256(&px1, tau),
                }
            };
            tm.round0_sc_ms += t_r0.elapsed().as_secs_f64() * 1e3;

            let t_r0g = Instant::now();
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
                eq_table_e256(&r_pack)
            } else {
                (0..n_packs).map(|p| eq_hp[p] + (eq_hp[p] + eq_hp[p + n_packs]) * chal0).collect()
            };

            // Upload eq_cur (size n_packs) and lam_active M4RI (for d==0 it changed; for d>=1 lam_m4ri_buf ALREADY has it!)
            let eq_cur_raw: Vec<[u32; 8]> = eq_cur.iter().map(|v| v.to_u32x8()).collect();
            self.queue.write_buffer(&eq_buf, 0, bytemuck::cast_slice(&eq_cur_raw));
            if d == 0 {
                let lam_act_m4ri = build_lam_m4ri8(&lam_active, 200);
                self.queue.write_buffer(&lam_m4ri_buf, 0, bytemuck::cast_slice(&lam_act_m4ri));
            }
            let lam_act_raw: Vec<[u32; 8]> = lam_active.iter().map(|v| v.to_u32x8()).collect();
            let lam_w_raw: Vec<[u32; 8]> = lam_w.iter().map(|v| v.to_u32x8()).collect();
            self.queue.write_buffer(&lam_act_buf, 0, bytemuck::cast_slice(&lam_act_raw));
            self.queue.write_buffer(&lam_w_buf, 0, bytemuck::cast_slice(&lam_w_raw));
            tm.host_glue_ms += t_r0g.elapsed().as_secs_f64() * 1e3;

            // 5b-2: ROUND 1 DIRECTLY FROM u16 PACKS — 16 pairs/WG, ALL 4 PASSES IN ONE SINGLE SUBMIT + 1 READBACK!
            let t_r1 = Instant::now();
            let n_wg_r1q = (half1 as u32).div_ceil(16).max(1);
            let n_wg_r1l = (half1 as u32).div_ceil(16).max(1);

            self.queue.write_buffer(&u_r1_q0, 0, bytemuck::cast_slice(&[layer_u32_offset, n_packs as u32, half1 as u32, 0u32]));
            self.queue.write_buffer(&u_r1_q1, 0, bytemuck::cast_slice(&[layer_u32_offset, n_packs as u32, half1 as u32, 1u32]));
            self.queue.write_buffer(&u_r1_q2, 0, bytemuck::cast_slice(&[layer_u32_offset, n_packs as u32, half1 as u32, 2u32]));
            self.queue.write_buffer(&u_r1_lin, 0, bytemuck::cast_slice(&[layer_u32_offset, n_packs as u32, half1 as u32, 0u32]));
            self.queue.write_buffer(&u_red_0, 0, bytemuck::cast_slice(&[n_wg_r1q, 141u32, 0u32, 0u32]));
            self.queue.write_buffer(&u_red_1, 0, bytemuck::cast_slice(&[n_wg_r1q, 141u32, 141u32, 0u32]));
            self.queue.write_buffer(&u_red_2, 0, bytemuck::cast_slice(&[n_wg_r1q, 141u32, 282u32, 0u32]));
            self.queue.write_buffer(&u_red_3, 0, bytemuck::cast_slice(&[n_wg_r1l, 96u32, 423u32, 0u32]));

            let mut enc = self.device.create_command_encoder(&Default::default());
            for pass_k in 0..3usize {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipe_gkr_r1_quad);
                pass.set_bind_group(0, &bg_r1q[pass_k], &[]);
                pass.dispatch_workgroups(n_wg_r1q, 1, 1);
                pass.set_pipeline(&self.pipe_reduce_e256);
                pass.set_bind_group(0, &bg_red_r1[pass_k], &[]);
                pass.dispatch_workgroups(141u32.div_ceil(64), 1, 1);
            }
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipe_gkr_r1_lin);
                pass.set_bind_group(0, bg_r1l, &[]);
                pass.dispatch_workgroups(n_wg_r1l, 1, 1);
                pass.set_pipeline(&self.pipe_reduce_e256);
                pass.set_bind_group(0, &bg_red_r1[3], &[]);
                pass.dispatch_workgroups(96u32.div_ceil(64), 1, 1);
            }
            enc.copy_buffer_to_buffer(&out_buf, 0, &staging_rb, 0, 519 * 32);
            self.queue.submit(Some(enc.finish()));
            let r1_all = self.read_staging_e256(&staging_rb, 519);
            let q00 = &r1_all[0..141];
            let q11 = &r1_all[141..282];
            let q01 = &r1_all[282..423];
            let lin = &r1_all[423..519];

            let c0 = chal0;
            let c0b = E256::ONE + c0;
            let c0_sq = c0.square();
            let c0b_sq = c0b.square();
            let c0_c0b = c0 * c0b;

            let eval_3 = |v: &[E256]| -> (E256, E256, E256) {
                let a0: [E256; 47] = v[0..47].try_into().unwrap();
                let ax: [E256; 47] = v[47..94].try_into().unwrap();
                let ax1: [E256; 47] = v[94..141].try_into().unwrap();
                (eval_poly47_e256(&a0, tau), eval_poly47_e256(&ax, tau), eval_poly47_e256(&ax1, tau))
            };
            let (q00_0, q00_x, q00_x1) = eval_3(&q00);
            let (q11_0, q11_x, q11_x1) = eval_3(&q11);
            let (q01_0, q01_x, q01_x1) = eval_3(&q01);

            let mut lin0 = [E256::ZERO; 3];
            let mut lin1 = [E256::ZERO; 3];
            for k in 0..3 {
                let mut a0 = E256::ZERO;
                let mut a1 = E256::ZERO;
                for i in 0..16 {
                    let wi = w_sum * w_next[i];
                    a0 += wi * lin[k * 16 + i];
                    a1 += wi * lin[(3 + k) * 16 + i];
                }
                lin0[k] = a0;
                lin1[k] = a1;
            }
            let msg1 = Deg3Msg {
                g0: c0b * lin0[0] + c0 * lin1[0] + c0b_sq * q00_0 + c0_sq * q11_0 + c0_c0b * q01_0,
                gx: c0b * lin0[1] + c0 * lin1[1] + c0b_sq * q00_x + c0_sq * q11_x + c0_c0b * q01_x,
                gx1: c0b * lin0[2] + c0 * lin1[2] + c0b_sq * q00_x1 + c0_sq * q11_x1 + c0_c0b * q01_x1,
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

            let f01_luts = build_round01_fold_luts(&w_next, chal0, chal1);
            self.queue.write_buffer(&fold01_lut_buf, 0, bytemuck::cast_slice(&f01_luts));
            tm.host_glue_ms += t_r1g.elapsed().as_secs_f64() * 1e3;

            // Fused 2-round fold directly into half-size VRAM `s_buf` (`half1 * 1600`) — ZERO CPU wait!
            let t_f01 = Instant::now();
            {
                let total_elems = (half1 * 1600) as u32;
                let u_f01 = [layer_u32_offset, n_packs as u32, half1 as u32, total_elems];
                self.queue.write_buffer(&uniform_a, 0, bytemuck::cast_slice(&u_f01));
                let (wx, wy) = dispatch_2d(total_elems.div_ceil(1024));
                let mut enc = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.pipe_gkr_r01_fold);
                    pass.set_bind_group(0, bg_f01, &[]);
                    pass.dispatch_workgroups(wx, wy, 1);
                }
                self.queue.submit(Some(enc.finish()));
            }
            tm.round01_fold_ms += t_f01.elapsed().as_secs_f64() * 1e3;

            // 5c: Remaining pack sumcheck rounds (`2..num_pack_rounds`) on GPU (cur_len > 64) + Rayon CPU tail (cur_len <= 64)!
            let mut cur_len = half1;
            let mut host_s_tail: Option<Vec<E256>> = None;

            for _round in 2..num_pack_rounds {
                let h = cur_len / 2;
                if cur_len > 64 && host_s_tail.is_none() {
                    let t_ps = Instant::now();
                    let eq_raw: Vec<[u32; 8]> = eq_cur.iter().map(|v| v.to_u32x8()).collect();
                    self.queue.write_buffer(&eq_buf, 0, bytemuck::cast_slice(&eq_raw));
                    let n_wg = (h as u32).min(2048);
                    let res = dispatch_and_read(&self.pipe_gkr_pack_sc, &bg_ps, [h as u32, n_wg, 0, 0], n_wg, 3);
                    let msg = Deg3Msg { g0: res[0], gx: res[1], gx1: res[2] };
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
                    let chal_lut = build_e256_scalar_m4ri_lut(chal);
                    self.queue.write_buffer(&chal_lut_buf, 0, bytemuck::cast_slice(&chal_lut));
                    let total_fold = (h * 1600) as u32;
                    let u_pf = [total_fold, 0, 0, 0];
                    self.queue.write_buffer(&uniform_a, 0, bytemuck::cast_slice(&u_pf));
                    let (wx, wy) = dispatch_2d(total_fold.div_ceil(1024));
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
                        let bytes = self.read_buffer_bytes(&s_buf, (cur_len * 1600 * 32) as u64);
                        let raw: &[[u32; 8]] = bytemuck::cast_slice(&bytes);
                        host_s_tail = Some(raw.par_iter().map(|&v| E256::from_u32x8(v)).collect());
                    }
                    let tail = host_s_tail.as_mut().unwrap();
                    let (s_lo, s_hi) = tail[..cur_len * 1600].split_at_mut(h * 1600);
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
                    let msg = Deg3Msg { g0, gx, gx1 };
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
                    let bytes = self.read_buffer_bytes(&s_buf, 1600 * 32);
                    let raw: &[[u32; 8]] = bytemuck::cast_slice(&bytes);
                    raw.iter().map(|&v| E256::from_u32x8(v)).collect()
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
