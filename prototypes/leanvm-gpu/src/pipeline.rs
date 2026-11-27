//! End-to-end VRAM-resident portable `wgpu` pipeline for EF `leanVM` `keccak_gkr` + PCS Commit:
//!   1. `Witness::generate` (`witness.wgsl`) -> 3 VRAM slabs (rounds 0..=8, 9..=16, 17..=24)
//!   2. `PCS::commit`: Binary Additive NTT (`ntt.wgsl`) + Keccak-256 Merkle Tree (`merkle.wgsl`)
//!   3. `Layer::pack_products` (`pack_products_v4_resident.wgsl`) reading directly from VRAM slabs
//!   4. `Layer::skip_sums` (`skip_sums.wgsl`) reading directly from VRAM slabs (65 ternary points)
//!   5. `Layer::table` (`table_maps.wgsl`) reading directly from VRAM slabs -> VRAM `table_a`
//!   6. `Round::quad_sums` (`round_quad.wgsl`) + `Round::fold` (`round_fold.wgsl`) ping-ponging in VRAM

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use rayon::prelude::*;
use wgpu::util::DeviceExt;

use crate::field::{F128, eq_table};
use crate::gpu::build_global_m4ri8_lut;
use crate::pcs_cpu::{AdditiveNttF64, Hash, zero_prefix_state};
use crate::power::{
    Element, GROUP, PolyEval, PowerField, ROW_U64, build_f128_mul_m4ri8_lut, build_power_mul_m4ri8_lut,
    build_table_m4ri8_lut, build_table_m4ri8_lut_f128,
};
use crate::rmfe::{BITS, BLOCK, BLOCK_LEN, PACKS, PAYLOAD_BITS, PRODUCT_BITS, RMFE};
use crate::skip_cpu::{MIXED, build_skip_bs_layer_tables, build_skip_bs_static_eval, build_skip_mix_masks};
use crate::witness_cpu::STATE_LANES;

pub struct GpuWitness {
    #[allow(dead_code)]
    pub n_instances: usize,
    pub n_blocks: usize,
    pub round_bytes: u64,
    pub slab0: wgpu::Buffer, // rounds 0..=8  (9 rounds)
    pub slab1: wgpu::Buffer, // rounds 9..=16 (8 rounds)
    pub slab2: wgpu::Buffer, // rounds 17..=24 (8 rounds)
}

impl GpuWitness {
    pub fn total_vram_bytes(&self) -> u64 {
        25 * self.round_bytes
    }

    pub fn round_binding(&self, round: usize) -> wgpu::BindingResource<'_> {
        let (buf, local_r) = if round < 9 {
            (&self.slab0, round)
        } else if round < 17 {
            (&self.slab1, round - 9)
        } else {
            (&self.slab2, round - 17)
        };
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: buf,
            offset: (local_r as u64) * self.round_bytes,
            size: NonZeroU64::new(self.round_bytes),
        })
    }

    pub fn round_slab_and_offset(&self, round: usize, g: usize) -> (&wgpu::Buffer, u64) {
        let (buf, local_r) = if round < 9 {
            (&self.slab0, round)
        } else if round < 17 {
            (&self.slab1, round - 9)
        } else {
            (&self.slab2, round - 17)
        };
        let block_bytes = (BLOCK_LEN * 8) as u64;
        (buf, (local_r as u64) * self.round_bytes + (g as u64) * block_bytes)
    }

    pub fn destroy(self) {
        self.slab0.destroy();
        self.slab1.destroy();
        self.slab2.destroy();
    }
}

/// Per-layer constant GPU buffers reused across every `Round::quad_sums` pass of a GKR layer.
pub struct GpuQuadLayerConst {
    pub claim_weights_buf: wgpu::Buffer,
    pub const_f128_buf: wgpu::Buffer,
    pub poly_eval_s_buf: wgpu::Buffer,
}

/// Persistent preallocated GPU scratch buffers reused across ALL `depth` GKR layers.
/// Eliminates ~3 GiB of per-layer VRAM alloc/free + ~100 redundant Vulkan submit/poll fences!
pub struct GpuLayerScratch {
    pub max_tasks: usize,
    pub max_rows: usize,
    pub pack_max_wg: u32,
    pub skip_max_wg_t: u32,
    pub quad_max_wg: u32,

    // Ping-pong table buffers (`table_a`: max_rows, `table_b`: max_rows/2)
    pub table_a: wgpu::Buffer,
    pub table_b: wgpu::Buffer,
    pub row_rb: wgpu::Buffer,

    // `pack_products` buffers + prebuilt reduce bind group
    pack_params: wgpu::Buffer,
    pack_lut: wgpu::Buffer,
    pack_tw: wgpu::Buffer,
    pack_partials: wgpu::Buffer,
    pack_out: wgpu::Buffer,
    pack_rb: wgpu::Buffer,
    pack_reduce_bg: wgpu::BindGroup,

    // `skip_sums_bs` buffers + prebuilt reduce bind group
    skip_params: wgpu::Buffer,
    skip_w: wgpu::Buffer,
    skip_crt: wgpu::Buffer,
    skip_eq: wgpu::Buffer,
    skip_partials: wgpu::Buffer,
    skip_out: wgpu::Buffer,
    skip_rb: wgpu::Buffer,
    skip_reduce_bg: wgpu::BindGroup,

    // `table_maps` buffers
    table_params: wgpu::Buffer,
    table_lut: wgpu::Buffer,

    // `round_quad` buffers + prebuilt bind groups for `table_a` and `table_b`
    quad_claim_weights: wgpu::Buffer,
    quad_const_f128: wgpu::Buffer,
    quad_poly_eval_s: wgpu::Buffer,
    quad_params: wgpu::Buffer,
    quad_eq: wgpu::Buffer,
    quad_partials: wgpu::Buffer,
    quad_rb: wgpu::Buffer,
    quad_bg_a: wgpu::BindGroup,
    quad_bg_b: wgpu::BindGroup,
    quad_f128_bg_a: wgpu::BindGroup,
    quad_f128_bg_b: wgpu::BindGroup,

    // `round_fold` buffers + prebuilt bind groups for `a->b` and `b->a`
    fold_params: wgpu::Buffer,
    fold_luts: wgpu::Buffer,
    fold_bg_a_to_b: wgpu::BindGroup,
    fold_bg_b_to_a: wgpu::BindGroup,
}

impl GpuLayerScratch {
    pub fn destroy(self) {
        self.table_a.destroy();
        self.table_b.destroy();
        self.row_rb.destroy();
        self.pack_partials.destroy();
        self.skip_partials.destroy();
    }
}

/// Persistent zero-alloc WHIR L0/L1 scratch buffers reused across proofs!
/// Eliminates ~693 MiB of per-proof `vkAllocateMemory` + WebGPU `vkCmdFillBuffer` zero-init!
struct GpuWhirL0Pool {
    lanes_a_bytes: u64,
    lanes_b_bytes: u64,
    eq_bytes: u64,
    partials_bytes: u64,
    half_bytes: u64,
    lanes_a: Arc<wgpu::Buffer>,
    lanes_b: Arc<wgpu::Buffer>,
    k_pt0: Arc<wgpu::Buffer>,
    k_pt1: Arc<wgpu::Buffer>,
    k_rs: Arc<wgpu::Buffer>,
    partials: Arc<wgpu::Buffer>,
    f_alt: Arc<wgpu::Buffer>,
    w_alt: Arc<wgpu::Buffer>,
}

/// Persistent zero-alloc Merkle scratch buffers reused across L0 and all WHIR levels!
/// Eliminates ~201 MiB of per-proof `vkAllocateMemory` + WebGPU `vkCmdFillBuffer` zero-init!
struct GpuMerkleScratch {
    max_leaves: usize,
    max_cut_bytes: u64,
    tree_a: wgpu::Buffer,
    tree_b: wgpu::Buffer,
    cut_buf: wgpu::Buffer,
    cut_rb: wgpu::Buffer,
}

/// Persistent zero-allocation end-to-end GPU prover workspace for a fixed `(n_log, depth, log_inv_rate)`.
/// Eliminates ~6.63 GiB of per-proof `vkAllocateMemory` + WebGPU `vkCmdFillBuffer` zero-initialization!
pub struct GpuE2eWorkspace {
    pub witness: GpuWitness,
    pub committed_buf: wgpu::Buffer,
    pub outputs_buf: wgpu::Buffer,
    pub cw_buf: wgpu::Buffer,
    pub layer_sc: GpuLayerScratch,
}

pub struct GpuPipeline {
    pub adapter_name: String,
    pub backend: String,
    pub max_lds_bytes: u32,
    pub max_storage_binding: u64,
    pub max_buffer_size: u64,
    device: wgpu::Device,
    queue: wgpu::Queue,
    witness_pipe: wgpu::ComputePipeline,
    witness_e2e_pipe: wgpu::ComputePipeline,
    pack_res_pipe: wgpu::ComputePipeline,
    reduce_pipe: wgpu::ComputePipeline,
    skip_pipe: wgpu::ComputePipeline,
    skip_p64_pipe: wgpu::ComputePipeline,
    skip_reduce_pipe: wgpu::ComputePipeline,
    skip_bs_pipe: wgpu::ComputePipeline,
    skip_bs_p64_pipe: wgpu::ComputePipeline,
    skip_bs_reduce_pipe: wgpu::ComputePipeline,
    table_pipe: wgpu::ComputePipeline,
    quad_pipe: wgpu::ComputePipeline,
    quad_f128_pipe: wgpu::ComputePipeline,
    fold_pipe: wgpu::ComputePipeline,
    ntt_transpose_pipe: wgpu::ComputePipeline,
    ntt_replicate_pipe: wgpu::ComputePipeline,
    ntt_stage_pipe: wgpu::ComputePipeline,
    ntt_stage_w32_pipe: wgpu::ComputePipeline,
    ntt_transpose_f128_pipe: wgpu::ComputePipeline,
    ntt_coset_fold_pipe: wgpu::ComputePipeline,
    merkle_leaves_pipe: wgpu::ComputePipeline,
    merkle_level_pipe: wgpu::ComputePipeline,
    merkle_level_flat_pipe: wgpu::ComputePipeline,
    mle_lanes_pipe: wgpu::ComputePipeline,
    fold_packs_pipe: wgpu::ComputePipeline,
    reduce_fold_packs_pipe: wgpu::ComputePipeline,
    whir_build_eq_pipe: wgpu::ComputePipeline,
    whir_proj_f64_pipe: wgpu::ComputePipeline,
    whir_proj_f64_pts_pipe: wgpu::ComputePipeline,
    whir_fold_f64_pipe: wgpu::ComputePipeline,
    whir_proj_f128_pipe: wgpu::ComputePipeline,
    whir_proj_f128_pts_pipe: wgpu::ComputePipeline,
    whir_fold_f128_pipe: wgpu::ComputePipeline,
    whir_reduce_proj_pipe: wgpu::ComputePipeline,
    whir_lift_w_pipe: wgpu::ComputePipeline,
    whir_dot_pipe: wgpu::ComputePipeline,
    whir_glue_pipe: wgpu::ComputePipeline,
    whir_dense_table_pipe: wgpu::ComputePipeline,
    whir_dense_fold_pipe: wgpu::ComputePipeline,
    rmfe_buf: wgpu::Buffer,
    skip_mix_masks_buf: wgpu::Buffer,
    skip_bs_eval_buf: wgpu::Buffer,
    ntt_tw_cache: Mutex<HashMap<usize, Arc<wgpu::Buffer>>>,
    witness_inputs_cache: Mutex<Option<(u64, Arc<wgpu::Buffer>)>>,
    e2e_ws_cache: Mutex<Option<((usize, usize, usize, usize), Arc<GpuE2eWorkspace>)>>,
    merkle_sc: Mutex<Option<GpuMerkleScratch>>,
    whir_cw_pool: Mutex<[Option<(u64, Arc<wgpu::Buffer>)>; 2]>,
    whir_l0_pool: Mutex<Option<GpuWhirL0Pool>>,
}

fn make_pipe(device: &wgpu::Device, label: &str, src: &str) -> wgpu::ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    make_pipe_entry(device, label, &shader, "main")
}

fn make_pipe_entry(
    device: &wgpu::Device,
    label: &str,
    shader: &wgpu::ShaderModule,
    entry: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: shader,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn build_rmfe_table_u32() -> Vec<u32> {
    let mut tbl = Vec::with_capacity(1536);
    tbl.extend_from_slice(&RMFE.emb_lo);
    tbl.extend_from_slice(&RMFE.emb_hi);
    for pair in &RMFE.lin_lo {
        tbl.push(pair[0]);
        tbl.push(pair[1]);
    }
    for pair in &RMFE.lin_hi {
        tbl.push(pair[0]);
        tbl.push(pair[1]);
    }
    tbl
}

impl GpuPipeline {
    pub async fn new() -> Self {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .expect("No GPU adapter found");

        let info = adapter.get_info();
        let limits = adapter.limits();
        let max_lds_bytes = limits.max_compute_workgroup_storage_size;
        let max_storage_binding = limits.max_storage_buffer_binding_size;
        let max_buffer_size = limits.max_buffer_size;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("leanvm-gpu-pipeline"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                ..Default::default()
            })
            .await
            .expect("Failed to create wgpu device");

        let witness_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("witness"),
            source: wgpu::ShaderSource::Wgsl(include_str!("witness.wgsl").into()),
        });
        let witness_pipe = make_pipe_entry(&device, "witness", &witness_shader, "main");
        let witness_e2e_pipe = make_pipe_entry(&device, "witness_e2e", &witness_shader, "generate_e2e");
        let pack_res_pipe = make_pipe(
            &device,
            "pack_products_v4_resident",
            include_str!("pack_products_v4_resident.wgsl"),
        );
        let reduce_pipe = make_pipe(&device, "reduce_partials", include_str!("reduce_partials.wgsl"));
        let skip_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("skip_sums"),
            source: wgpu::ShaderSource::Wgsl(include_str!("skip_sums.wgsl").into()),
        });
        let skip_pipe = make_pipe_entry(&device, "skip_sums", &skip_shader, "main");
        let skip_p64_pipe = make_pipe_entry(&device, "skip_p64", &skip_shader, "skip_p64");
        let skip_reduce_pipe = make_pipe_entry(&device, "reduce_skip", &skip_shader, "reduce_skip");
        let skip_bs_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("skip_sums_bs"),
            source: wgpu::ShaderSource::Wgsl(include_str!("skip_sums_bs.wgsl").into()),
        });
        let skip_bs_pipe = make_pipe_entry(&device, "skip_sums_bs", &skip_bs_shader, "main");
        let skip_bs_p64_pipe = make_pipe_entry(&device, "skip_bs_p64", &skip_bs_shader, "skip_bs_p64");
        let skip_bs_reduce_pipe = make_pipe_entry(&device, "reduce_skip_bs", &skip_bs_shader, "reduce_skip_bs");
        let table_pipe = make_pipe(&device, "table_maps", include_str!("table_maps.wgsl"));
        let quad_pipe = make_pipe(&device, "round_quad", include_str!("round_quad.wgsl"));
        let quad_f128_pipe = make_pipe(&device, "round_quad_f128", include_str!("round_quad_f128.wgsl"));
        let fold_pipe = make_pipe(&device, "round_fold", include_str!("round_fold.wgsl"));

        let ntt_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ntt"),
            source: wgpu::ShaderSource::Wgsl(include_str!("ntt.wgsl").into()),
        });
        let ntt_transpose_pipe = make_pipe_entry(&device, "ntt_transpose", &ntt_shader, "transpose_replicate");
        let ntt_replicate_pipe = make_pipe_entry(&device, "ntt_replicate", &ntt_shader, "replicate_interleaved");
        let ntt_stage_pipe = make_pipe_entry(&device, "ntt_stage", &ntt_shader, "ntt_stage");
        let ntt_stage_w32_pipe = make_pipe_entry(&device, "ntt_stage_w32", &ntt_shader, "ntt_stage_w32");
        let ntt_transpose_f128_pipe =
            make_pipe_entry(&device, "ntt_transpose_f128", &ntt_shader, "ntt_transpose_f128_stage");
        let ntt_coset_fold_pipe = make_pipe_entry(&device, "ntt_coset_fold", &ntt_shader, "ntt_coset_fold_inplace");

        let merkle_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("merkle"),
            source: wgpu::ShaderSource::Wgsl(include_str!("merkle.wgsl").into()),
        });
        let merkle_leaves_pipe = make_pipe_entry(&device, "merkle_leaves", &merkle_shader, "hash_leaves");
        let merkle_level_pipe = make_pipe_entry(&device, "merkle_level", &merkle_shader, "hash_level");
        let merkle_level_flat_pipe = make_pipe_entry(&device, "merkle_level_flat", &merkle_shader, "hash_level_flat");

        let mle_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mle_lanes"),
            source: wgpu::ShaderSource::Wgsl(include_str!("mle_lanes.wgsl").into()),
        });
        let mle_lanes_pipe = make_pipe_entry(&device, "mle_lanes_f64", &mle_shader, "mle_lanes_f64");
        let fold_packs_pipe = make_pipe_entry(&device, "fold_packs_f64", &mle_shader, "fold_packs_f64");
        let reduce_fold_packs_pipe = make_pipe_entry(&device, "reduce_fold_packs", &mle_shader, "reduce_fold_packs");

        let whir_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("whir_l0"),
            source: wgpu::ShaderSource::Wgsl(include_str!("whir_l0.wgsl").into()),
        });
        let whir_build_eq_pipe = make_pipe_entry(&device, "whir_build_eq", &whir_shader, "build_eq_f128");
        let whir_proj_f64_pipe = make_pipe_entry(&device, "whir_proj_f64", &whir_shader, "project_f64_l0");
        let whir_proj_f64_pts_pipe = make_pipe_entry(&device, "whir_proj_f64_pts", &whir_shader, "project_f64_pts_l0");
        let whir_fold_f64_pipe = make_pipe_entry(&device, "whir_fold_f64", &whir_shader, "fold_f64_to_f128");
        let whir_proj_f128_pipe = make_pipe_entry(&device, "whir_proj_f128", &whir_shader, "project_xf_f128");
        let whir_proj_f128_pts_pipe = make_pipe_entry(&device, "whir_proj_f128_pts", &whir_shader, "project_xf_pts_f128");
        let whir_fold_f128_pipe = make_pipe_entry(&device, "whir_fold_f128", &whir_shader, "fold_f128");
        let whir_reduce_proj_pipe = make_pipe_entry(&device, "whir_reduce_proj", &whir_shader, "reduce_proj");
        let whir_lift_w_pipe = make_pipe_entry(&device, "whir_lift_w", &whir_shader, "lift_w_l0");
        let whir_dot_pipe = make_pipe_entry(&device, "whir_dot", &whir_shader, "dot_f128");
        let whir_glue_pipe = make_pipe_entry(&device, "whir_glue", &whir_shader, "glue_w");
        let whir_dense_table_pipe = make_pipe_entry(&device, "whir_dense_table", &whir_shader, "dense_table");
        let whir_dense_fold_pipe = make_pipe_entry(&device, "whir_dense_fold", &whir_shader, "dense_fold");

        let rmfe_tbl = build_rmfe_table_u32();
        let rmfe_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rmfe_tables"),
            contents: bytemuck::cast_slice(&rmfe_tbl),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let mix_masks = build_skip_mix_masks();
        let skip_mix_masks_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skip_mix_masks"),
            contents: bytemuck::cast_slice(&mix_masks),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bs_eval = build_skip_bs_static_eval();
        let skip_bs_eval_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skip_bs_eval"),
            contents: bytemuck::cast_slice(&bs_eval),
            usage: wgpu::BufferUsages::STORAGE,
        });

        Self {
            adapter_name: info.name,
            backend: format!("{:?}", info.backend),
            max_lds_bytes,
            max_storage_binding,
            max_buffer_size,
            device,
            queue,
            witness_pipe,
            witness_e2e_pipe,
            pack_res_pipe,
            reduce_pipe,
            skip_pipe,
            skip_p64_pipe,
            skip_reduce_pipe,
            skip_bs_pipe,
            skip_bs_p64_pipe,
            skip_bs_reduce_pipe,
            table_pipe,
            quad_pipe,
            quad_f128_pipe,
            fold_pipe,
            ntt_transpose_pipe,
            ntt_replicate_pipe,
            ntt_stage_pipe,
            ntt_stage_w32_pipe,
            ntt_transpose_f128_pipe,
            ntt_coset_fold_pipe,
            merkle_leaves_pipe,
            merkle_level_pipe,
            merkle_level_flat_pipe,
            mle_lanes_pipe,
            fold_packs_pipe,
            reduce_fold_packs_pipe,
            whir_build_eq_pipe,
            whir_proj_f64_pipe,
            whir_proj_f64_pts_pipe,
            whir_fold_f64_pipe,
            whir_proj_f128_pipe,
            whir_proj_f128_pts_pipe,
            whir_fold_f128_pipe,
            whir_reduce_proj_pipe,
            whir_lift_w_pipe,
            whir_dot_pipe,
            whir_glue_pipe,
            whir_dense_table_pipe,
            whir_dense_fold_pipe,
            rmfe_buf,
            skip_mix_masks_buf,
            skip_bs_eval_buf,
            ntt_tw_cache: Mutex::new(HashMap::new()),
            witness_inputs_cache: Mutex::new(None),
            e2e_ws_cache: Mutex::new(None),
            merkle_sc: Mutex::new(None),
            whir_cw_pool: Mutex::new([None, None]),
            whir_l0_pool: Mutex::new(None),
        }
    }

    fn get_or_upload_ntt_tw(&self, k_code: usize, ntt_opt: Option<&AdditiveNttF64>) -> Arc<wgpu::Buffer> {
        let mut cache = self.ntt_tw_cache.lock().unwrap();
        if let Some(buf) = cache.get(&k_code) {
            return Arc::clone(buf);
        }
        let owned;
        let ntt = match ntt_opt {
            Some(n) => n,
            None => {
                owned = AdditiveNttF64::standard(k_code);
                &owned
            }
        };
        let tw_flat = ntt.gpu_twiddle_tables();
        let buf = Arc::new(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ntt_tw_cached"),
            contents: bytemuck::cast_slice(&tw_flat),
            usage: wgpu::BufferUsages::STORAGE,
        }));
        cache.insert(k_code, Arc::clone(&buf));
        buf
    }

    pub fn upload_u64_buffer(&self, label: &str, data: &[u64]) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        })
    }

    pub fn upload_f128_buffer(&self, label: &str, data: &[F128]) -> wgpu::Buffer {
        let u32s: Vec<[u32; 4]> = data.iter().map(|x| x.to_u32x4()).collect();
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(&u32s),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        })
    }

    pub fn readback_u64_slice(&self, buf: &wgpu::Buffer, offset_words: usize, len_words: usize) -> Vec<u64> {
        let mut out = vec![0u64; len_words];
        self.readback_u64_into(buf, offset_words, &mut out);
        out
    }

    pub fn readback_u64_into(&self, buf: &wgpu::Buffer, offset_words: usize, dst: &mut [u64]) {
        let bytes = (dst.len() * 8) as u64;
        let offset = (offset_words * 8) as u64;
        let rb = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("u64_rb"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, offset, &rb, 0, bytes);
        self.queue.submit(Some(enc.finish()));
        let slice = rb.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        {
            let mapped = slice.get_mapped_range().unwrap();
            let src: &[u64] = bytemuck::cast_slice(&mapped);
            dst.copy_from_slice(src);
        }
        rb.unmap();
    }

    /// Generate all 25 bit-sliced Keccak rounds directly in VRAM (`witness.wgsl`).
    pub fn generate_witness(
        &self,
        inputs: &[[u64; STATE_LANES]],
        bench_iters: usize,
    ) -> (GpuWitness, f64, f64) {
        let n_instances = inputs.len();
        let n_blocks = n_instances.div_ceil(BLOCK).max(1);
        let round_bytes = (n_blocks * BLOCK_LEN * 8) as u64;

        let t_up = Instant::now();
        let flat_inputs: &[u64] = bytemuck::cast_slice(inputs);
        let inputs_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("witness_inputs"),
            contents: bytemuck::cast_slice(flat_inputs),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let params = [n_instances as u32, n_blocks as u32, 0u32, 0u32];
        let params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("witness_params"),
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let make_slab = |label: &str, rounds: u64| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: rounds * round_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let slab0 = make_slab("witness_slab0", 9);
        let slab1 = make_slab("witness_slab1", 8);
        let slab2 = make_slab("witness_slab2", 8);
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let upload_ms = t_up.elapsed().as_secs_f64() * 1e3;

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("witness_bg"),
            layout: &self.witness_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: inputs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: slab0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: slab1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: slab2.as_entire_binding() },
            ],
        });

        let total_runs = if bench_iters > 1 { bench_iters + 1 } else { 1 };
        let mut best_ms = f64::INFINITY;
        for run in 0..total_runs {
            let t0 = Instant::now();
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.witness_pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups((n_blocks * 2) as u32, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if (total_runs == 1 || run > 0) && ms < best_ms {
                best_ms = ms;
            }
        }

        (
            GpuWitness {
                n_instances,
                n_blocks,
                round_bytes,
                slab0,
                slab1,
                slab2,
            },
            upload_ms,
            best_ms,
        )
    }

    /// Get or allocate a persistent zero-alloc E2E GPU prover workspace (`slab0/1/2`, `committed_buf`,
    /// `outputs_buf`, `cw_buf`, `layer_sc`). Eliminates ~6.63 GiB of per-proof `vkCmdFillBuffer` zero-init!
    pub fn get_or_alloc_e2e_workspace(
        &self,
        n_log: usize,
        depth: usize,
        log_inv_rate: usize,
        row_words: usize,
        k_code: usize,
    ) -> Arc<GpuE2eWorkspace> {
        let key = (n_log, depth, log_inv_rate, row_words);
        let mut cache = self.e2e_ws_cache.lock().unwrap();
        if let Some((k, ws)) = cache.as_ref()
            && *k == key
        {
            return Arc::clone(ws);
        }
        // Release any previous smaller workspace before allocating the new one
        *cache = None;
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        assert!(24 % depth == 0);
        let segments = 24 / depth;
        let n_padded = 1usize << n_log;
        let n_blocks = n_padded.div_ceil(BLOCK).max(1);
        let round_bytes = (n_blocks * BLOCK_LEN * 8) as u64;
        let make_slab = |label: &str, rounds: u64| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: rounds * round_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let witness = GpuWitness {
            n_instances: n_padded,
            n_blocks,
            round_bytes,
            slab0: make_slab("ws_slab0", 9),
            slab1: make_slab("ws_slab1", 8),
            slab2: make_slab("ws_slab2", 8),
        };
        let committed_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ws_committed"),
            size: (segments * STATE_LANES * n_padded * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let outputs_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ws_outputs"),
            size: (STATE_LANES * n_padded * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let n_positions = 1usize << k_code;
        let cw_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ws_ntt_cw"),
            size: (n_positions * row_words * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let layer_sc = self.alloc_layer_scratch(n_blocks, segments);
        let ws = Arc::new(GpuE2eWorkspace {
            witness,
            committed_buf,
            outputs_buf,
            cw_buf,
            layer_sc,
        });
        *cache = Some((key, Arc::clone(&ws)));
        ws
    }

    /// Generate all 25 bit-sliced Keccak rounds + `committed_buf` + `outputs_buf` directly into a persistent
    /// `GpuE2eWorkspace` (ZERO `vkAllocateMemory` + ZERO `5.48 GiB` `vkCmdFillBuffer` zero-init!).
    pub fn generate_witness_e2e_into(
        &self,
        inputs: &[[u64; STATE_LANES]],
        n_log: usize,
        depth: usize,
        ws: &GpuE2eWorkspace,
    ) -> (f64, f64) {
        let n_padded = 1usize << n_log;
        let n_instances = inputs.len();
        assert!(n_instances <= n_padded);
        let n_blocks = ws.witness.n_blocks;

        let t_up = Instant::now();
        let flat_inputs: &[u8] = bytemuck::cast_slice(inputs);
        let in_bytes = flat_inputs.len() as u64;
        let inputs_buf = {
            let mut cache = self.witness_inputs_cache.lock().unwrap();
            let need_alloc = match cache.as_ref() {
                Some((sz, _)) => *sz < in_bytes,
                None => true,
            };
            if need_alloc {
                let buf = Arc::new(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("witness_e2e_inputs_cached"),
                    size: in_bytes.max(16),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                *cache = Some((in_bytes, Arc::clone(&buf)));
                buf
            } else {
                Arc::clone(&cache.as_ref().unwrap().1)
            }
        };
        const CHUNK: usize = 8 << 20;
        let mut views: Vec<(wgpu::QueueWriteBufferView, &[u8])> = Vec::new();
        let mut ok_all = true;
        for (ci, src_chunk) in flat_inputs.chunks(CHUNK).enumerate() {
            let off = (ci * CHUNK) as u64;
            if let Some(v) = self
                .queue
                .write_buffer_with(&inputs_buf, off, NonZeroU64::new(src_chunk.len() as u64).unwrap())
            {
                views.push((v, src_chunk));
            } else {
                ok_all = false;
                break;
            }
        }
        if ok_all {
            views.par_iter_mut().for_each(|(v, src)| v.copy_from_slice(src));
            drop(views);
        } else {
            drop(views);
            self.queue.write_buffer(&inputs_buf, 0, flat_inputs);
        }
        let w_params = [n_instances as u32, n_blocks as u32, depth as u32, n_padded as u32];
        let w_params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("witness_main_params"),
            contents: bytemuck::cast_slice(&w_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let upload_ms = t_up.elapsed().as_secs_f64() * 1e3;

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("witness_e2e_bg"),
            layout: &self.witness_e2e_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: w_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: inputs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ws.witness.slab0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ws.witness.slab1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: ws.witness.slab2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: ws.committed_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: ws.outputs_buf.as_entire_binding() },
            ],
        });

        let t0 = Instant::now();
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.witness_e2e_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((n_blocks * 2) as u32, 1, 1);
        }
        self.queue.submit(Some(enc.finish()));
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let gpu_ms = t0.elapsed().as_secs_f64() * 1e3;
        (upload_ms, gpu_ms)
    }

    /// Generate all 25 bit-sliced Keccak rounds (`GpuWitness`) via the zero-spill `witness_pipe` (`main`)
    /// PLUS fast coalesced `extract_e2e_round` passes for `committed_buf` (segments * 25 lanes) and `outputs_buf` (25 lanes)!
    pub fn generate_witness_e2e(
        &self,
        inputs: &[[u64; STATE_LANES]],
        n_log: usize,
        depth: usize,
    ) -> (GpuWitness, wgpu::Buffer, wgpu::Buffer, f64, f64) {
        assert!(24 % depth == 0);
        let segments = 24 / depth;
        let n_padded = 1usize << n_log;
        let n_instances = inputs.len();
        assert!(n_instances <= n_padded);
        let n_blocks = n_padded.div_ceil(BLOCK).max(1);
        let round_bytes = (n_blocks * BLOCK_LEN * 8) as u64;

        let t_up = Instant::now();
        let flat_inputs: &[u8] = bytemuck::cast_slice(inputs);
        let in_bytes = flat_inputs.len() as u64;
        let inputs_buf = {
            let mut cache = self.witness_inputs_cache.lock().unwrap();
            let need_alloc = match cache.as_ref() {
                Some((sz, _)) => *sz < in_bytes,
                None => true,
            };
            if need_alloc {
                let buf = Arc::new(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("witness_e2e_inputs_cached"),
                    size: in_bytes.max(16),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                *cache = Some((in_bytes, Arc::clone(&buf)));
                buf
            } else {
                Arc::clone(&cache.as_ref().unwrap().1)
            }
        };
        const CHUNK: usize = 8 << 20; // 8 MiB chunks -> parallel memcpy across CPU cores!
        let mut views: Vec<(wgpu::QueueWriteBufferView, &[u8])> = Vec::new();
        let mut ok_all = true;
        for (ci, src_chunk) in flat_inputs.chunks(CHUNK).enumerate() {
            let off = (ci * CHUNK) as u64;
            if let Some(v) = self
                .queue
                .write_buffer_with(&inputs_buf, off, NonZeroU64::new(src_chunk.len() as u64).unwrap())
            {
                views.push((v, src_chunk));
            } else {
                ok_all = false;
                break;
            }
        }
        if ok_all {
            views.par_iter_mut().for_each(|(v, src)| v.copy_from_slice(src));
            drop(views);
        } else {
            drop(views);
            self.queue.write_buffer(&inputs_buf, 0, flat_inputs);
        }
        let w_params = [n_instances as u32, n_blocks as u32, depth as u32, n_padded as u32];
        let w_params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("witness_main_params"),
            contents: bytemuck::cast_slice(&w_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let make_slab = |label: &str, rounds: u64| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: rounds * round_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let slab0 = make_slab("witness_slab0", 9);
        let slab1 = make_slab("witness_slab1", 8);
        let slab2 = make_slab("witness_slab2", 8);
        let committed_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("witness_committed"),
            size: (segments * STATE_LANES * n_padded * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let outputs_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("witness_outputs"),
            size: (STATE_LANES * n_padded * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let upload_ms = t_up.elapsed().as_secs_f64() * 1e3;

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("witness_e2e_bg"),
            layout: &self.witness_e2e_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: w_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: inputs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: slab0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: slab1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: slab2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: committed_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: outputs_buf.as_entire_binding() },
            ],
        });

        let t0 = Instant::now();
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.witness_e2e_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((n_blocks * 2) as u32, 1, 1);
        }
        self.queue.submit(Some(enc.finish()));
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let kernel_ms = t0.elapsed().as_secs_f64() * 1e3;

        (
            GpuWitness {
                n_instances,
                n_blocks,
                round_bytes,
                slab0,
                slab1,
                slab2,
            },
            committed_buf,
            outputs_buf,
            upload_ms,
            kernel_ms,
        )
    }

    pub fn readback_witness_block(&self, witness: &GpuWitness, round: usize, g: usize) -> Vec<u64> {
        let block_bytes = (BLOCK_LEN * 8) as u64;
        let (slab, offset) = witness.round_slab_and_offset(round, g);
        let rb = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("witness_block_rb"),
            size: block_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(slab, offset, &rb, 0, block_bytes);
        self.queue.submit(Some(enc.finish()));
        let slice = rb.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let out = {
            let mapped = slice.get_mapped_range().unwrap();
            bytemuck::cast_slice::<u8, u64>(&mapped).to_vec()
        };
        rb.unmap();
        out
    }

    /// Run `pack_products_v4` directly against VRAM-resident witness round slices (ZERO PCIe upload!).
    pub fn pack_products_resident(
        &self,
        witness: &GpuWitness,
        rounds: &[usize],
        claim_weights: &[F128; BITS],
        task_weights: &[F128],
        max_wg: u32,
        bench_iters: usize,
    ) -> ([[F128; PRODUCT_BITS]; PACKS], f64, f64) {
        assert!(rounds.len() == 1 || rounds.len() == 2);
        let n_tasks = witness.n_blocks * rounds.len();
        assert_eq!(task_weights.len(), n_tasks);

        let t_lut = Instant::now();
        let global_lut = build_global_m4ri8_lut(claim_weights);
        let tw_u32: Vec<[u32; 4]> = task_weights.iter().map(|w| w.to_u32x4()).collect();
        let lut_ms = t_lut.elapsed().as_secs_f64() * 1e3;

        let n_wg = ((n_tasks as u32).div_ceil(2)).min(max_wg).max(1);
        let params = [n_tasks as u32, n_wg, witness.n_blocks as u32, 0u32];

        let params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pack_res_params"),
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let lut_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pack_res_lut"),
            contents: bytemuck::cast_slice(&global_lut),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let tw_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pack_res_tw"),
            contents: bytemuck::cast_slice(&tw_u32),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let partials_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pack_res_partials"),
            size: (n_wg as usize * PAYLOAD_BITS * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let out_size = (PAYLOAD_BITS * 16) as u64;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pack_res_out"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rb_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pack_res_rb"),
            size: out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let pack_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pack_res_bg"),
            layout: &self.pack_res_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: witness.round_binding(rounds[0]) },
                wgpu::BindGroupEntry { binding: 2, resource: witness.round_binding(*rounds.last().unwrap()) },
                wgpu::BindGroupEntry { binding: 3, resource: lut_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: tw_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.rmfe_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: partials_buf.as_entire_binding() },
            ],
        });
        let reduce_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pack_res_reduce_bg"),
            layout: &self.reduce_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: partials_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: out_buf.as_entire_binding() },
            ],
        });

        let total_runs = if bench_iters > 1 { bench_iters + 1 } else { 1 };
        let mut best_ms = f64::INFINITY;
        for run in 0..total_runs {
            let t0 = Instant::now();
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pack_res_pipe);
                pass.set_bind_group(0, &pack_bg, &[]);
                pass.dispatch_workgroups(n_wg, 1, 1);

                pass.set_pipeline(&self.reduce_pipe);
                pass.set_bind_group(0, &reduce_bg, &[]);
                pass.dispatch_workgroups((PAYLOAD_BITS as u32).div_ceil(256), 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if (total_runs == 1 || run > 0) && ms < best_ms {
                best_ms = ms;
            }
        }

        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&out_buf, 0, &rb_buf, 0, out_size);
        self.queue.submit(Some(enc.finish()));
        let slice = rb_buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let mut res = [[F128::ZERO; PRODUCT_BITS]; PACKS];
        {
            let mapped = slice.get_mapped_range().unwrap();
            let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
            for q in 0..PACKS {
                for c in 0..PRODUCT_BITS {
                    res[q][c] = F128::from_u32x4(raw[q * 48 + c]);
                }
                assert_eq!(raw[q * 48 + 47], [0, 0, 0, 0]);
            }
        }
        rb_buf.unmap();
        (res, lut_ms, best_ms)
    }

    /// Run `Layer::skip_sums` (`skip_sums.wgsl` v4 Dual-Half `SoA64` `M4RI-8`) directly against VRAM witness!
    /// Reuses the exact same `build_global_m4ri8_lut(claim_weights)` LUT as `pack_products`!
    pub fn skip_sums_resident(
        &self,
        witness: &GpuWitness,
        rounds: &[usize],
        claim_weights: &[F128; BITS],
        eq_group: &[F128],
        s: F128,
        max_wg_x: u32,
        bench_iters: usize,
    ) -> ([F128; MIXED], f64, f64) {
        assert!(rounds.len() == 1 || rounds.len() == 2);
        let n_tasks = witness.n_blocks * rounds.len();
        let n_groups = 2 * n_tasks;
        assert_eq!(eq_group.len(), n_groups);

        let t_lut = Instant::now();
        let global_lut = build_global_m4ri8_lut(claim_weights);
        let eq_u32: Vec<[u32; 4]> = eq_group.iter().map(|w| w.to_u32x4()).collect();
        let mut s_pows = vec![[0u32; 4]; 48];
        let mut cur = F128::ONE;
        for slot in s_pows.iter_mut().take(PRODUCT_BITS) {
            *slot = cur.to_u32x4();
            cur *= s;
        }
        let lut_ms = t_lut.elapsed().as_secs_f64() * 1e3;

        let n_wg_x = (n_tasks as u32).min(max_wg_x).max(1);
        let n_wg_p64 = n_wg_x;
        let params = [n_tasks as u32, n_wg_x, witness.n_blocks as u32, n_wg_p64];

        let params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skip_params"),
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let lut_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skip_lut"),
            contents: bytemuck::cast_slice(&global_lut),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let eq_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skip_eq"),
            contents: bytemuck::cast_slice(&eq_u32),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let spows_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skip_spows"),
            contents: bytemuck::cast_slice(&s_pows),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let partials_bytes = ((n_wg_x as usize) * MIXED * 48 * 16) as u64;
        let partials_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("skip_partials"),
            size: partials_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let out_bytes = (MIXED * 16) as u64;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("skip_out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rb_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("skip_rb"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("skip_bg"),
            layout: &self.skip_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: witness.round_binding(rounds[0]) },
                wgpu::BindGroupEntry { binding: 2, resource: witness.round_binding(*rounds.last().unwrap()) },
                wgpu::BindGroupEntry { binding: 3, resource: lut_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: eq_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.rmfe_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.skip_mix_masks_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: partials_buf.as_entire_binding() },
            ],
        });
        let p64_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("skip_p64_bg"),
            layout: &self.skip_p64_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: witness.round_binding(rounds[0]) },
                wgpu::BindGroupEntry { binding: 2, resource: witness.round_binding(*rounds.last().unwrap()) },
                wgpu::BindGroupEntry { binding: 3, resource: lut_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: eq_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.rmfe_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: partials_buf.as_entire_binding() },
            ],
        });
        let red_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("skip_red_bg"),
            layout: &self.skip_reduce_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: partials_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: spows_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
            ],
        });

        let total_runs = if bench_iters > 1 { bench_iters + 1 } else { 1 };
        let mut best_ms = f64::INFINITY;
        for run in 0..total_runs {
            let t0 = Instant::now();
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.skip_pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(n_wg_x, 2, 1);

                pass.set_pipeline(&self.skip_p64_pipe);
                pass.set_bind_group(0, &p64_bg, &[]);
                pass.dispatch_workgroups(n_wg_p64, 1, 1);

                pass.set_pipeline(&self.skip_reduce_pipe);
                pass.set_bind_group(0, &red_bg, &[]);
                pass.dispatch_workgroups(MIXED as u32, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if (total_runs == 1 || run > 0) && ms < best_ms {
                best_ms = ms;
            }
        }

        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&out_buf, 0, &rb_buf, 0, out_bytes);
        self.queue.submit(Some(enc.finish()));
        let slice = rb_buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let mut out = [F128::ZERO; MIXED];
        {
            let mapped = slice.get_mapped_range().unwrap();
            let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
            for p in 0..MIXED {
                out[p] = F128::from_u32x4(raw[p]);
            }
        }
        rb_buf.unmap();
        (out, lut_ms, best_ms)
    }

    /// Run `Layer::skip_sums` v7 (`skip_sums_bs.wgsl`, 4-point packed 15.5 KiB LDS bit-sliced GF(2^8) CRT)!
    pub fn skip_sums_bs_resident(
        &self,
        witness: &GpuWitness,
        rounds: &[usize],
        weight_polys: &[Element; BITS],
        eq_group: &[F128],
        s: F128,
        max_wg_t: u32,
        bench_iters: usize,
    ) -> ([F128; MIXED], f64, f64) {
        assert!(rounds.len() == 1 || rounds.len() == 2);
        let n_tasks = witness.n_blocks * rounds.len();
        assert_eq!(eq_group.len(), 2 * n_tasks);

        let t_lut = Instant::now();
        let (weight_bs, crt_eval_s) = build_skip_bs_layer_tables(weight_polys, s);
        let eq_u32: Vec<[u32; 4]> = eq_group.iter().map(|w| w.to_u32x4()).collect();
        let lut_ms = t_lut.elapsed().as_secs_f64() * 1e3;

        let n_wg_t = (n_tasks as u32).min(max_wg_t.min(128)).max(1);
        let params = [n_tasks as u32, n_wg_t, witness.n_blocks as u32, 0u32];

        let params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skip_bs_params"),
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let w_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skip_bs_w"),
            contents: bytemuck::cast_slice(&weight_bs),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let crt_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skip_bs_crt"),
            contents: bytemuck::cast_slice(&crt_eval_s),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let eq_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skip_bs_eq"),
            contents: bytemuck::cast_slice(&eq_u32),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let n_slots = (n_wg_t as usize) * 6;
        let partials_bytes = (n_slots * MIXED * 16) as u64;
        let partials_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("skip_bs_partials"),
            size: partials_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let out_bytes = (MIXED * 16) as u64;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("skip_bs_out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rb_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("skip_bs_rb"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("skip_bs_bg"),
            layout: &self.skip_bs_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: witness.round_binding(rounds[0]) },
                wgpu::BindGroupEntry { binding: 2, resource: witness.round_binding(*rounds.last().unwrap()) },
                wgpu::BindGroupEntry { binding: 3, resource: self.skip_bs_eval_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: w_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: crt_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: eq_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: partials_buf.as_entire_binding() },
            ],
        });

        let p64_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("skip_bs_p64_bg"),
            layout: &self.skip_bs_p64_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: witness.round_binding(rounds[0]) },
                wgpu::BindGroupEntry { binding: 2, resource: witness.round_binding(*rounds.last().unwrap()) },
                wgpu::BindGroupEntry { binding: 3, resource: self.skip_bs_eval_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: w_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: crt_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: eq_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: partials_buf.as_entire_binding() },
            ],
        });

        let red_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("skip_bs_red_bg"),
            layout: &self.skip_bs_reduce_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: partials_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: out_buf.as_entire_binding() },
            ],
        });

        let total_runs = if bench_iters > 1 { bench_iters + 1 } else { 1 };
        let mut best_ms = f64::INFINITY;
        for run in 0..total_runs {
            let t0 = Instant::now();
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.skip_bs_pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(6, n_wg_t, 1);

                pass.set_pipeline(&self.skip_bs_p64_pipe);
                pass.set_bind_group(0, &p64_bg, &[]);
                pass.dispatch_workgroups(n_wg_t, 1, 1);

                pass.set_pipeline(&self.skip_bs_reduce_pipe);
                pass.set_bind_group(0, &red_bg, &[]);
                pass.dispatch_workgroups(MIXED as u32, 1, 1);
            }
            if run + 1 == total_runs {
                enc.copy_buffer_to_buffer(&out_buf, 0, &rb_buf, 0, out_bytes);
            }
            self.queue.submit(Some(enc.finish()));
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if (total_runs == 1 || run > 0) && ms < best_ms {
                best_ms = ms;
            }
        }

        let slice = rb_buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let mut out = [F128::ZERO; MIXED];
        {
            let mapped = slice.get_mapped_range().unwrap();
            let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
            for p in 0..MIXED {
                out[p] = F128::from_u32x4(raw[p]);
            }
        }
        rb_buf.unmap();
        (out, lut_ms, best_ms)
    }

    /// Build `Layer::table` (`table_maps.wgsl`) directly in VRAM from resident witness round slices.
    pub fn build_table_resident(
        &self,
        witness: &GpuWitness,
        rounds: &[usize],
        field: &PowerField,
        fold: &[[u64; GROUP]; 2],
        bench_iters: usize,
    ) -> (wgpu::Buffer, usize, f64, f64) {
        assert!(rounds.len() == 1 || rounds.len() == 2);
        let n_tasks = witness.n_blocks * rounds.len();
        let n_rows = n_tasks * 2;

        let t_lut = Instant::now();
        let table_lut = build_table_m4ri8_lut(field, fold);
        let lut_ms = t_lut.elapsed().as_secs_f64() * 1e3;

        let params = [n_rows as u32, witness.n_blocks as u32, 0u32, 0u32];
        let params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("table_params"),
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let lut_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("table_lut"),
            contents: bytemuck::cast_slice(&table_lut),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let table_bytes = (n_rows * ROW_U64 * 8) as u64;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("table_rows"),
            size: table_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("table_bg"),
            layout: &self.table_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: witness.round_binding(rounds[0]) },
                wgpu::BindGroupEntry { binding: 2, resource: witness.round_binding(*rounds.last().unwrap()) },
                wgpu::BindGroupEntry { binding: 3, resource: lut_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_buf.as_entire_binding() },
            ],
        });

        let wg_y = (n_rows as u32).div_ceil(32);
        let total_runs = if bench_iters > 1 { bench_iters + 1 } else { 1 };
        let mut best_ms = f64::INFINITY;
        for run in 0..total_runs {
            let t0 = Instant::now();
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.table_pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(25, wg_y, 1);
            }
            self.queue.submit(Some(enc.finish()));
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if (total_runs == 1 || run > 0) && ms < best_ms {
                best_ms = ms;
            }
        }

        (out_buf, n_rows, lut_ms, best_ms)
    }

    pub fn readback_table_row(&self, table_buf: &wgpu::Buffer, row: usize) -> Vec<u64> {
        self.readback_u64_slice(table_buf, row * ROW_U64, ROW_U64)
    }

    /// Upload per-layer constant tables for `Round::quad_sums` (reused across all passes in a layer).
    pub fn prepare_quad_layer_const(
        &self,
        field: &PowerField,
        s: F128,
        weight_polys: &[Element; BITS],
        constant_polys: &[Element; BITS],
    ) -> (GpuQuadLayerConst, f64) {
        let t0 = Instant::now();
        let cw_u32: Vec<[u32; 4]> = weight_polys.iter().map(|w| field.to_field(w).to_u32x4()).collect();
        let cf_u32: Vec<[u32; 4]> = constant_polys.iter().map(|c| field.to_field(c).to_u32x4()).collect();
        let poly_eval_s = PolyEval::new(s, 16).to_gpu_table();

        let claim_weights_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("quad_claim_weights"),
            contents: bytemuck::cast_slice(&cw_u32),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let const_f128_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("quad_const_f128"),
            contents: bytemuck::cast_slice(&cf_u32),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let poly_eval_s_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("quad_poly_eval_s"),
            contents: bytemuck::cast_slice(&poly_eval_s),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        (
            GpuQuadLayerConst {
                claim_weights_buf,
                const_f128_buf,
                poly_eval_s_buf,
            },
            prep_ms,
        )
    }

    /// Run `Round::quad_sums` (`round_quad.wgsl`) on VRAM-resident `table_buf` (`n_rows` rows).
    pub fn quad_sums_resident(
        &self,
        table_buf: &wgpu::Buffer,
        n_rows: usize,
        layer_const: &GpuQuadLayerConst,
        eq_quad: &[F128],
        max_wg: u32,
        bench_iters: usize,
    ) -> ([F128; 8], f64) {
        self.quad_sums_resident_grouped(table_buf, n_rows, n_rows.min(4), layer_const, eq_quad, max_wg, bench_iters)
    }

    /// Run `Round::quad_sums` (`round_quad.wgsl`) with explicit `group_size` (`m.min(4)` from `Rows`).
    pub fn quad_sums_resident_grouped(
        &self,
        table_buf: &wgpu::Buffer,
        n_rows: usize,
        group_size: usize,
        layer_const: &GpuQuadLayerConst,
        eq_quad: &[F128],
        max_wg: u32,
        bench_iters: usize,
    ) -> ([F128; 8], f64) {
        let n_groups = n_rows / group_size;
        assert_eq!(eq_quad.len(), n_groups);
        let n_wg = (n_groups as u32).min(max_wg).max(1);

        let params = [n_groups as u32, group_size as u32, n_wg, 0u32];
        let params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("quad_params"),
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let eq_u32: Vec<[u32; 4]> = eq_quad.iter().map(|w| w.to_u32x4()).collect();
        let eq_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("quad_eq"),
            contents: bytemuck::cast_slice(&eq_u32),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let partials_bytes = (n_wg as usize * 8 * 16) as u64;
        let partials_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quad_partials"),
            size: partials_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rb_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quad_rb"),
            size: partials_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quad_bg"),
            layout: &self.quad_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: table_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: layer_const.claim_weights_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: layer_const.const_f128_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: layer_const.poly_eval_s_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: eq_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: partials_buf.as_entire_binding() },
            ],
        });

        let total_runs = if bench_iters > 1 { bench_iters + 1 } else { 1 };
        let mut best_ms = f64::INFINITY;
        for run in 0..total_runs {
            let t0 = Instant::now();
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.quad_pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(n_wg, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if (total_runs == 1 || run > 0) && ms < best_ms {
                best_ms = ms;
            }
        }

        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&partials_buf, 0, &rb_buf, 0, partials_bytes);
        self.queue.submit(Some(enc.finish()));
        let slice = rb_buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let mut out = [F128::ZERO; 8];
        {
            let mapped = slice.get_mapped_range().unwrap();
            let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
            for w in 0..(n_wg as usize) {
                for k in 0..8 {
                    out[k] += F128::from_u32x4(raw[w * 8 + k]);
                }
            }
        }
        rb_buf.unmap();
        (out, best_ms)
    }

    /// Execute one `Round::fold` step (`arity = 2` or `4`) directly in VRAM.
    pub fn fold_table_step(
        &self,
        src_buf: &wgpu::Buffer,
        dst_buf: &wgpu::Buffer,
        n_in_rows: usize,
        field: &PowerField,
        challenges: &[F128],
        bench_iters: usize,
    ) -> (f64, f64) {
        let arity = 1usize << challenges.len();
        assert!(arity == 2 || arity == 4);
        assert_eq!(n_in_rows % arity, 0);
        let n_out_rows = n_in_rows / arity;

        let t_lut = Instant::now();
        let eq = eq_table(challenges);
        let mut fold_luts = Vec::with_capacity((arity - 1) * 16 * 256);
        for &w in &eq[1..arity] {
            let poly = field.to_poly(w);
            fold_luts.extend_from_slice(&build_power_mul_m4ri8_lut(field, &poly));
        }
        let lut_ms = t_lut.elapsed().as_secs_f64() * 1e3;

        let params = [n_out_rows as u32, arity as u32, 0u32, 0u32];
        let params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fold_params"),
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let lut_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fold_luts"),
            contents: bytemuck::cast_slice(&fold_luts),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fold_bg"),
            layout: &self.fold_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: lut_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dst_buf.as_entire_binding() },
            ],
        });

        let wg_y = (n_out_rows as u32).div_ceil(16);
        let total_runs = if bench_iters > 1 { bench_iters + 1 } else { 1 };
        let mut best_ms = f64::INFINITY;
        for run in 0..total_runs {
            let t0 = Instant::now();
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.fold_pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(25, wg_y, 1);
            }
            self.queue.submit(Some(enc.finish()));
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if (total_runs == 1 || run > 0) && ms < best_ms {
                best_ms = ms;
            }
        }

        (lut_ms, best_ms)
    }

    pub fn alloc_table_buf(&self, n_rows: usize) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("table_scratch"),
            size: (n_rows.max(1) * ROW_U64 * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// Run `leanVM`'s Binary Additive NTT (`ntt.wgsl`: `transpose_replicate` + multi-layer LDS `ntt_stage`)
    /// directly in VRAM. Returns `(cw_buf, best_kernel_ms, n_passes)`.
    pub fn ntt_encode_gpu(
        &self,
        msg_buf: &wgpu::Buffer,
        ntt: &AdditiveNttF64,
        n_lanes: usize,
        row_words: usize,
        log_rows: usize,
        log_inv_rate: usize,
        bench_iters: usize,
    ) -> (wgpu::Buffer, f64, usize) {
        let k_code = log_rows + log_inv_rate;
        assert_eq!(ntt.log_domain_size(), k_code);
        self.ntt_encode_gpu_inner(msg_buf, Some(ntt), n_lanes, row_words, log_rows, log_inv_rate, bench_iters)
    }

    /// Cached-twiddle `ntt_encode_gpu` — avoids rebuilding `AdditiveNttF64::standard(k_code)` on CPU every proof!
    pub fn ntt_encode_gpu_k(
        &self,
        msg_buf: &wgpu::Buffer,
        n_lanes: usize,
        row_words: usize,
        log_rows: usize,
        log_inv_rate: usize,
        bench_iters: usize,
    ) -> (wgpu::Buffer, f64, usize) {
        self.ntt_encode_gpu_inner(msg_buf, None, n_lanes, row_words, log_rows, log_inv_rate, bench_iters)
    }

    /// Cached-twiddle `ntt_encode_gpu` writing directly into a persistent `cw_buf` (ZERO `vkCmdFillBuffer`!)
    /// using the 3-sweep `D <= 7` `M4RI-4` `ntt_stage` kernel (`63.7 ms` at `N_LOG=20`!).
    pub fn ntt_encode_gpu_k_into(
        &self,
        msg_buf: &wgpu::Buffer,
        cw_buf: &wgpu::Buffer,
        n_lanes: usize,
        row_words: usize,
        log_rows: usize,
        log_inv_rate: usize,
    ) -> f64 {
        let k_code = log_rows + log_inv_rate;
        let msg_rows = 1usize << log_rows;
        let n_cosets = 1usize << log_inv_rate;
        let t_lane_chunks = row_words.div_ceil(16) as u32;
        let n_lane_chunks = row_words.div_ceil(8) as u32;

        let tw_buf = self.get_or_upload_ntt_tw(k_code, None);
        let t_params = [msg_rows as u32, n_lanes as u32, row_words as u32, n_cosets as u32];
        let t_params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ntt_t_params"),
            contents: bytemuck::cast_slice(&t_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let t_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ntt_t_bg"),
            layout: &self.ntt_transpose_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: t_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: msg_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cw_buf.as_entire_binding() },
            ],
        });

        let mut stage_bgs = Vec::new();
        let mut cur = log_inv_rate;
        while cur < k_code {
            let d = (k_code - cur).min(7);
            let n_groups = 1u32 << (k_code - d);
            let g_per_wg = 128u32 >> d;
            let wg_total = n_groups.div_ceil(g_per_wg);
            let n_params = [
                k_code as u32,
                cur as u32,
                d as u32,
                row_words as u32,
                n_groups,
                n_lane_chunks,
                0u32,
                0u32,
            ];
            let p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ntt_stage_params"),
                contents: bytemuck::cast_slice(&n_params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ntt_stage_bg"),
                layout: &self.ntt_stage_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: tw_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: cw_buf.as_entire_binding() },
                ],
            });
            let wg_z = wg_total.div_ceil(32768).max(1);
            let wg_x = wg_total / wg_z;
            stage_bgs.push((bg, wg_x, wg_z));
            cur += d;
        }
        let t_wg_x = (msg_rows as u32).div_ceil(32);

        let t0 = Instant::now();
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.ntt_transpose_pipe);
            pass.set_bind_group(0, &t_bg, &[]);
            pass.dispatch_workgroups(t_wg_x, t_lane_chunks, 1);

            pass.set_pipeline(&self.ntt_stage_pipe);
            for (bg, wg_x, wg_z) in &stage_bgs {
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(*wg_x, n_lane_chunks, *wg_z);
            }
        }
        self.queue.submit(Some(enc.finish()));
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        t0.elapsed().as_secs_f64() * 1e3
    }

    fn ntt_encode_gpu_inner(
        &self,
        msg_buf: &wgpu::Buffer,
        ntt_opt: Option<&AdditiveNttF64>,
        n_lanes: usize,
        row_words: usize,
        log_rows: usize,
        log_inv_rate: usize,
        bench_iters: usize,
    ) -> (wgpu::Buffer, f64, usize) {
        let k_code = log_rows + log_inv_rate;
        let msg_rows = 1usize << log_rows;
        let n_positions = 1usize << k_code;
        let n_cosets = 1usize << log_inv_rate;
        let t_lane_chunks = row_words.div_ceil(16) as u32;
        let n_lane_chunks = row_words.div_ceil(8) as u32;

        let cw_bytes = (n_positions * row_words * 8) as u64;
        let cw_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ntt_codeword"),
            size: cw_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let tw_buf = self.get_or_upload_ntt_tw(k_code, ntt_opt);

        let t_params = [msg_rows as u32, n_lanes as u32, row_words as u32, n_cosets as u32];
        let t_params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ntt_t_params"),
            contents: bytemuck::cast_slice(&t_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let t_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ntt_t_bg"),
            layout: &self.ntt_transpose_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: t_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: msg_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cw_buf.as_entire_binding() },
            ],
        });

        // Plan 3-sweep `D <= 7` M4RI-4 LDS passes (`7 + 7 + 6 = 20` layers)
        let mut stage_bgs = Vec::new();
        let mut cur = log_inv_rate;
        while cur < k_code {
            let d = (k_code - cur).min(7);
            let n_groups = 1u32 << (k_code - d);
            let g_per_wg = 128u32 >> d;
            let wg_total = n_groups.div_ceil(g_per_wg);
            let n_params = [
                k_code as u32,
                cur as u32,
                d as u32,
                row_words as u32,
                n_groups,
                n_lane_chunks,
                0u32,
                0u32,
            ];
            let p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ntt_stage_params"),
                contents: bytemuck::cast_slice(&n_params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ntt_stage_bg"),
                layout: &self.ntt_stage_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: tw_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: cw_buf.as_entire_binding() },
                ],
            });
            let wg_z = wg_total.div_ceil(32768).max(1);
            let wg_x = wg_total / wg_z;
            stage_bgs.push((bg, wg_x, wg_z));
            cur += d;
        }
        let n_passes = stage_bgs.len();
        let t_wg_x = (msg_rows as u32).div_ceil(32);

        let total_runs = if bench_iters > 1 { bench_iters + 1 } else { 1 };
        let mut best_ms = f64::INFINITY;
        for run in 0..total_runs {
            let t0 = Instant::now();
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.ntt_transpose_pipe);
                pass.set_bind_group(0, &t_bg, &[]);
                pass.dispatch_workgroups(t_wg_x, t_lane_chunks, 1);

                pass.set_pipeline(&self.ntt_stage_pipe);
                for (bg, wg_x, wg_z) in &stage_bgs {
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(*wg_x, n_lane_chunks, *wg_z);
                }
            }
            self.queue.submit(Some(enc.finish()));
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if (total_runs == 1 || run > 0) && ms < best_ms {
                best_ms = ms;
            }
        }

        if bench_iters > 1 && k_code >= 20 {
            let t_tr = Instant::now();
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.ntt_transpose_pipe);
                pass.set_bind_group(0, &t_bg, &[]);
                pass.dispatch_workgroups(t_wg_x, t_lane_chunks, 1);
            }
            self.queue.submit(Some(enc.finish()));
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            let tr_ms = t_tr.elapsed().as_secs_f64() * 1e3;
            let mut pass_ms = Vec::new();
            for (bg, wg_x, wg_z) in &stage_bgs {
                let tp = Instant::now();
                let mut enc = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.ntt_stage_pipe);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(*wg_x, n_lane_chunks, *wg_z);
                }
                self.queue.submit(Some(enc.finish()));
                let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
                pass_ms.push(tp.elapsed().as_secs_f64() * 1e3);
            }
            println!(
                "       [ntt profile] transpose={tr_ms:.2} ms, passes={:?}",
                pass_ms.iter().map(|v| format!("{v:.2}ms")).collect::<Vec<_>>()
            );
        }

        (cw_buf, best_ms, n_passes)
    }

    /// Build `leanVM`'s Ethereum Keccak-256 Merkle tree directly in VRAM from `cw_buf`.
    /// Returns `(root_hash, best_kernel_ms)`.
    pub fn merkle_commit_gpu(
        &self,
        cw_buf: &wgpu::Buffer,
        n_leaves: usize,
        row_words: usize,
        leaf_words: usize,
        bench_iters: usize,
    ) -> (Hash, f64) {
        assert!(n_leaves.is_power_of_two());
        assert!(row_words <= leaf_words);

        let zero_words = leaf_words - row_words;
        let zero_blocks = zero_words / 17;
        let pad_words = zero_words % 17;
        let rem_words = pad_words + row_words;
        let init_state = zero_prefix_state(zero_blocks);
        let init_u32: Vec<[u32; 2]> = init_state.iter().map(|&w| [w as u32, (w >> 32) as u32]).collect();

        let init_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("merkle_init_state"),
            contents: bytemuck::cast_slice(&init_u32),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let l_params = [n_leaves as u32, row_words as u32, pad_words as u32, rem_words as u32];
        let l_params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("merkle_leaf_params"),
            contents: bytemuck::cast_slice(&l_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let tree_a = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("merkle_tree_a"),
            size: (n_leaves * 32) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let tree_b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("merkle_tree_b"),
            size: ((n_leaves / 2).max(1) * 32) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rb_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("merkle_root_rb"),
            size: 32,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let leaves_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("merkle_leaves_bg"),
            layout: &self.merkle_leaves_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: l_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: init_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cw_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: tree_a.as_entire_binding() },
            ],
        });

        let mut level_bgs = Vec::new();
        let mut n_parents = n_leaves / 2;
        let mut src_is_a = true;
        while n_parents >= 1 {
            let lv_params = [n_parents as u32, 0u32, 0u32, 0u32];
            let lv_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("merkle_lv_params"),
                contents: bytemuck::cast_slice(&lv_params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let (src, dst) = if src_is_a { (&tree_a, &tree_b) } else { (&tree_b, &tree_a) };
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("merkle_lv_bg"),
                layout: &self.merkle_level_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: lv_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: dst.as_entire_binding() },
                ],
            });
            level_bgs.push((bg, (n_parents as u32).div_ceil(128)));
            src_is_a = !src_is_a;
            n_parents /= 2;
        }
        let root_buf = if src_is_a { &tree_a } else { &tree_b };
        let leaves_wg = (n_leaves as u32).div_ceil(128);

        let total_runs = if bench_iters > 1 { bench_iters + 1 } else { 1 };
        let mut best_ms = f64::INFINITY;
        for run in 0..total_runs {
            let t0 = Instant::now();
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.merkle_leaves_pipe);
                pass.set_bind_group(0, &leaves_bg, &[]);
                pass.dispatch_workgroups(leaves_wg, 1, 1);

                pass.set_pipeline(&self.merkle_level_pipe);
                for (bg, wg) in &level_bgs {
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(*wg, 1, 1);
                }
            }
            self.queue.submit(Some(enc.finish()));
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if (total_runs == 1 || run > 0) && ms < best_ms {
                best_ms = ms;
            }
        }

        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(root_buf, 0, &rb_buf, 0, 32);
        self.queue.submit(Some(enc.finish()));
        let slice = rb_buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let mut root = [0u8; 32];
        {
            let mapped = slice.get_mapped_range().unwrap();
            root.copy_from_slice(&mapped);
        }
        rb_buf.unmap();
        (root, best_ms)
    }

    /// Build `leanVM`'s Ethereum Keccak-256 Merkle tree directly in VRAM from `cw_buf`, AND return the exact
    /// flat `CutTree` nodes from level `cut` up to root (ready for L0 WHIR Merkle openings!).
    /// Returns `(root_hash, cut_nodes, gpu_ms)`.
    pub fn merkle_commit_gpu_with_tree(
        &self,
        cw_buf: &wgpu::Buffer,
        n_leaves: usize,
        row_words: usize,
        leaf_words: usize,
        cut: usize,
    ) -> (Hash, Vec<Hash>, f64) {
        assert!(n_leaves.is_power_of_two());
        assert!(row_words <= leaf_words);
        let log_leaves = n_leaves.trailing_zeros() as usize;
        assert!(cut <= log_leaves);

        let zero_words = leaf_words - row_words;
        let zero_blocks = zero_words / 17;
        let pad_words = zero_words % 17;
        let rem_words = pad_words + row_words;
        let init_state = zero_prefix_state(zero_blocks);
        let init_u32: Vec<[u32; 2]> = init_state.iter().map(|&w| [w as u32, (w >> 32) as u32]).collect();

        let init_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("merkle_tree_init"),
            contents: bytemuck::cast_slice(&init_u32),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let l_params = [n_leaves as u32, row_words as u32, pad_words as u32, rem_words as u32];
        let l_params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("merkle_tree_lparams"),
            contents: bytemuck::cast_slice(&l_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let cut_total_nodes = ((2 * n_leaves) >> cut) - 1;
        let cut_bytes = (cut_total_nodes * 32) as u64;

        let mut sc_guard = self.merkle_sc.lock().unwrap();
        let need_alloc = match sc_guard.as_ref() {
            Some(sc) => sc.max_leaves < n_leaves || sc.max_cut_bytes < cut_bytes,
            None => true,
        };
        if need_alloc {
            let max_leaves = sc_guard.as_ref().map_or(n_leaves, |s| s.max_leaves.max(n_leaves));
            let max_cut_bytes = sc_guard.as_ref().map_or(cut_bytes, |s| s.max_cut_bytes.max(cut_bytes));
            *sc_guard = Some(GpuMerkleScratch {
                max_leaves,
                max_cut_bytes,
                tree_a: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("merkle_sc_tree_a"),
                    size: (max_leaves * 32) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                tree_b: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("merkle_sc_tree_b"),
                    size: ((max_leaves / 2).max(1) * 32) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                cut_buf: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("merkle_sc_cut_buf"),
                    size: max_cut_bytes.max(32),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                cut_rb: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("merkle_sc_cut_rb"),
                    size: max_cut_bytes.max(32),
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
            });
        }
        let sc = sc_guard.as_ref().unwrap();
        let tree_a = &sc.tree_a;
        let tree_b = &sc.tree_b;
        let cut_buf = &sc.cut_buf;
        let cut_rb = &sc.cut_rb;

        let leaves_dst = if cut == 0 { cut_buf } else { tree_a };
        let leaves_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("merkle_leaves_bg"),
            layout: &self.merkle_leaves_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: l_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: init_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cw_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: leaves_dst.as_entire_binding() },
            ],
        });

        let mut pre_cut_bgs = Vec::with_capacity(cut);
        let mut flat_bgs = Vec::with_capacity(log_leaves.saturating_sub(cut));
        let mut n_parents = n_leaves / 2;
        let mut src_is_a = true;
        let mut cut_src_off = 0u32;
        let mut cut_dst_off = if cut == 0 { n_leaves as u32 } else { 0u32 };
        let mut lvl = 1usize;
        while n_parents >= 1 {
            if lvl < cut {
                let lv_params = [n_parents as u32, 0u32, 0u32, 0u32];
                let lv_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("merkle_lv_params"),
                    contents: bytemuck::cast_slice(&lv_params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let (src, dst) = if src_is_a { (tree_a, tree_b) } else { (tree_b, tree_a) };
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("merkle_lv_bg"),
                    layout: &self.merkle_level_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: lv_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: dst.as_entire_binding() },
                    ],
                });
                pre_cut_bgs.push((bg, (n_parents as u32).div_ceil(128)));
                src_is_a = !src_is_a;
            } else if lvl == cut {
                let lv_params = [n_parents as u32, 0u32, 0u32, 0u32];
                let lv_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("merkle_cut_entry_p"),
                    contents: bytemuck::cast_slice(&lv_params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let src = if src_is_a { tree_a } else { tree_b };
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("merkle_cut_entry_bg"),
                    layout: &self.merkle_level_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: lv_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: cut_buf.as_entire_binding() },
                    ],
                });
                pre_cut_bgs.push((bg, (n_parents as u32).div_ceil(128)));
                cut_src_off = 0;
                cut_dst_off = n_parents as u32;
            } else {
                let lv_params = [n_parents as u32, cut_src_off, cut_dst_off, 0u32];
                let lv_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("merkle_flat_p"),
                    contents: bytemuck::cast_slice(&lv_params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("merkle_flat_bg"),
                    layout: &self.merkle_level_flat_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: lv_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: cut_buf.as_entire_binding() },
                    ],
                });
                flat_bgs.push((bg, (n_parents as u32).div_ceil(128)));
                cut_src_off = cut_dst_off;
                cut_dst_off += n_parents as u32;
            }
            n_parents /= 2;
            lvl += 1;
        }
        debug_assert_eq!(cut_dst_off as usize, cut_total_nodes);

        let t0 = Instant::now();
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.merkle_leaves_pipe);
            pass.set_bind_group(0, &leaves_bg, &[]);
            pass.dispatch_workgroups((n_leaves as u32).div_ceil(128), 1, 1);

            if !pre_cut_bgs.is_empty() {
                pass.set_pipeline(&self.merkle_level_pipe);
                for (bg, wg) in &pre_cut_bgs {
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(*wg, 1, 1);
                }
            }
            if !flat_bgs.is_empty() {
                pass.set_pipeline(&self.merkle_level_flat_pipe);
                for (bg, wg) in &flat_bgs {
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(*wg, 1, 1);
                }
            }
        }
        enc.copy_buffer_to_buffer(cut_buf, 0, cut_rb, 0, cut_bytes);
        self.queue.submit(Some(enc.finish()));
        let slice = cut_rb.slice(0..cut_bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let ms = t0.elapsed().as_secs_f64() * 1e3;

        let cut_nodes: Vec<Hash> = {
            let mapped = slice.get_mapped_range().unwrap();
            let raw: &[[u8; 32]] = bytemuck::cast_slice(&mapped);
            raw.to_vec()
        };
        cut_rb.unmap();
        let root = *cut_nodes.last().unwrap();
        (root, cut_nodes, ms)
    }

    /// Read back an arbitrary list of codeword rows from VRAM `cw_buf` in a single GPU submit!
    pub fn readback_cw_rows(&self, cw_buf: &wgpu::Buffer, positions: &[usize], row_words: usize) -> Vec<u64> {
        if positions.is_empty() {
            return Vec::new();
        }
        let row_bytes = (row_words * 8) as u64;
        let total_bytes = row_bytes * (positions.len() as u64);
        let rb = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cw_rows_rb"),
            size: total_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        for (i, &pos) in positions.iter().enumerate() {
            enc.copy_buffer_to_buffer(cw_buf, (pos as u64) * row_bytes, &rb, (i as u64) * row_bytes, row_bytes);
        }
        self.queue.submit(Some(enc.finish()));
        let slice = rb.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let out = {
            let mapped = slice.get_mapped_range().unwrap();
            bytemuck::cast_slice::<u8, u64>(&mapped).to_vec()
        };
        rb.unmap();
        out
    }

    // =========================================================================
    // Persistent Zero-Alloc GKR Layer Scratch Pool (eliminates 3 GiB VRAM alloc/free + ~100 fences!)
    // =========================================================================

    pub fn alloc_layer_scratch(&self, n_blocks: usize, segments: usize) -> GpuLayerScratch {
        let max_tasks = n_blocks * segments;
        let max_rows = (max_tasks * 2).max(1);
        let pack_max_wg = (max_tasks as u32).div_ceil(2).min(512).max(1);
        let skip_max_wg_t = (max_tasks as u32).min(1024).max(1);
        let quad_max_wg = ((max_rows.div_ceil(4)).max(512 * 5)).max(2560) as u32;

        let mk = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };

        let table_a = mk(
            "sc_table_a",
            (max_rows * ROW_U64 * 8) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let table_b = mk(
            "sc_table_b",
            ((max_rows / 2).max(1) * ROW_U64 * 8) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let row_rb = mk(
            "sc_row_rb",
            (32 * ROW_U64 * 8) as u64,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );

        let pack_params = mk("sc_pack_params", 16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let pack_lut = mk("sc_pack_lut", (200 * 256 * 16) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let pack_tw = mk("sc_pack_tw", (max_tasks * 16) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let pack_partials = mk("sc_pack_partials", (pack_max_wg as usize * PAYLOAD_BITS * 16) as u64, wgpu::BufferUsages::STORAGE);
        let pack_out = mk("sc_pack_out", (PAYLOAD_BITS * 16) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let pack_rb = mk("sc_pack_rb", (PAYLOAD_BITS * 16) as u64, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let pack_reduce_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sc_pack_red_bg"),
            layout: &self.reduce_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pack_params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: pack_partials.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: pack_out.as_entire_binding() },
            ],
        });

        let skip_params = mk("sc_skip_params", 16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let skip_w = mk("sc_skip_w", (6 * 5 * 8 * 5 * 8 * 4) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let skip_crt = mk("sc_skip_crt", (24 * 256 * 16) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let skip_eq = mk("sc_skip_eq", (2 * max_tasks * 16) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let skip_partials = mk("sc_skip_partials", (skip_max_wg_t as usize * 6 * MIXED * 16) as u64, wgpu::BufferUsages::STORAGE);
        let skip_out = mk("sc_skip_out", (MIXED * 16) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let skip_rb = mk("sc_skip_rb", (MIXED * 16) as u64, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let skip_reduce_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sc_skip_red_bg"),
            layout: &self.skip_bs_reduce_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: skip_params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: skip_partials.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: skip_out.as_entire_binding() },
            ],
        });

        let table_params = mk("sc_table_params", 16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let table_lut = mk("sc_table_lut", (32 * 256 * 16) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);

        let quad_claim_weights = mk("sc_quad_cw", (BITS * 16) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let quad_const_f128 = mk("sc_quad_cf", (BITS * 16) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let quad_poly_eval_s = mk("sc_quad_pe", (16 * 256 * 16) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let quad_params = mk("sc_quad_params", 16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let quad_eq = mk("sc_quad_eq", (max_rows * 16) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let quad_partials = mk("sc_quad_partials", (quad_max_wg as usize * 8 * 16) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let quad_rb = mk("sc_quad_rb", (quad_max_wg as usize * 8 * 16) as u64, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);

        let make_quad_bg = |label: &str, tbl: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.quad_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: quad_params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: tbl.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: quad_claim_weights.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: quad_const_f128.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: quad_poly_eval_s.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: quad_eq.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: quad_partials.as_entire_binding() },
                ],
            })
        };
        let quad_bg_a = make_quad_bg("sc_quad_bg_a", &table_a);
        let quad_bg_b = make_quad_bg("sc_quad_bg_b", &table_b);

        let make_quad_f128_bg = |label: &str, tbl: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.quad_f128_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: quad_params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: tbl.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: quad_claim_weights.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: quad_const_f128.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: quad_eq.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: quad_partials.as_entire_binding() },
                ],
            })
        };
        let quad_f128_bg_a = make_quad_f128_bg("sc_quad_f128_bg_a", &table_a);
        let quad_f128_bg_b = make_quad_f128_bg("sc_quad_f128_bg_b", &table_b);

        let fold_params = mk("sc_fold_params", 16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let fold_luts = mk("sc_fold_luts", (3 * 16 * 256 * 16) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let make_fold_bg = |label: &str, src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.fold_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: fold_params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: fold_luts.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: dst.as_entire_binding() },
                ],
            })
        };
        let fold_bg_a_to_b = make_fold_bg("sc_fold_a_b", &table_a, &table_b);
        let fold_bg_b_to_a = make_fold_bg("sc_fold_b_a", &table_b, &table_a);

        GpuLayerScratch {
            max_tasks,
            max_rows,
            pack_max_wg,
            skip_max_wg_t,
            quad_max_wg,
            table_a,
            table_b,
            row_rb,
            pack_params,
            pack_lut,
            pack_tw,
            pack_partials,
            pack_out,
            pack_rb,
            pack_reduce_bg,
            skip_params,
            skip_w,
            skip_crt,
            skip_eq,
            skip_partials,
            skip_out,
            skip_rb,
            skip_reduce_bg,
            table_params,
            table_lut,
            quad_claim_weights,
            quad_const_f128,
            quad_poly_eval_s,
            quad_params,
            quad_eq,
            quad_partials,
            quad_rb,
            quad_bg_a,
            quad_bg_b,
            quad_f128_bg_a,
            quad_f128_bg_b,
            fold_params,
            fold_luts,
            fold_bg_a_to_b,
            fold_bg_b_to_a,
        }
    }

    pub fn pack_products_scratch(
        &self,
        sc: &GpuLayerScratch,
        witness: &GpuWitness,
        rounds: &[usize],
        claim_weights: &[F128; BITS],
        task_weights: &[F128],
    ) -> ([[F128; PRODUCT_BITS]; PACKS], f64) {
        let t0 = Instant::now();
        let n_tasks = witness.n_blocks * rounds.len();
        debug_assert!(n_tasks <= sc.max_tasks);
        let global_lut = build_global_m4ri8_lut(claim_weights);
        let tw_u32: Vec<[u32; 4]> = task_weights.iter().map(|w| w.to_u32x4()).collect();
        let n_wg = ((n_tasks as u32).div_ceil(2)).min(sc.pack_max_wg).max(1);
        let params = [n_tasks as u32, n_wg, witness.n_blocks as u32, 0u32];

        self.queue.write_buffer(&sc.pack_params, 0, bytemuck::cast_slice(&params));
        self.queue.write_buffer(&sc.pack_lut, 0, bytemuck::cast_slice(&global_lut));
        self.queue.write_buffer(&sc.pack_tw, 0, bytemuck::cast_slice(&tw_u32));

        let pack_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sc_pack_bg"),
            layout: &self.pack_res_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: sc.pack_params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: witness.round_binding(rounds[0]) },
                wgpu::BindGroupEntry { binding: 2, resource: witness.round_binding(*rounds.last().unwrap()) },
                wgpu::BindGroupEntry { binding: 3, resource: sc.pack_lut.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: sc.pack_tw.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.rmfe_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: sc.pack_partials.as_entire_binding() },
            ],
        });

        let out_size = (PAYLOAD_BITS * 16) as u64;
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pack_res_pipe);
            pass.set_bind_group(0, &pack_bg, &[]);
            pass.dispatch_workgroups(n_wg, 1, 1);

            pass.set_pipeline(&self.reduce_pipe);
            pass.set_bind_group(0, &sc.pack_reduce_bg, &[]);
            pass.dispatch_workgroups((PAYLOAD_BITS as u32).div_ceil(256), 1, 1);
        }
        enc.copy_buffer_to_buffer(&sc.pack_out, 0, &sc.pack_rb, 0, out_size);
        self.queue.submit(Some(enc.finish()));

        let slice = sc.pack_rb.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let mut res = [[F128::ZERO; PRODUCT_BITS]; PACKS];
        {
            let mapped = slice.get_mapped_range().unwrap();
            let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
            for q in 0..PACKS {
                for c in 0..PRODUCT_BITS {
                    res[q][c] = F128::from_u32x4(raw[q * 48 + c]);
                }
            }
        }
        sc.pack_rb.unmap();
        (res, t0.elapsed().as_secs_f64() * 1e3)
    }

    pub fn skip_sums_bs_scratch(
        &self,
        sc: &GpuLayerScratch,
        witness: &GpuWitness,
        rounds: &[usize],
        weight_polys: &[Element; BITS],
        eq_group: &[F128],
        s: F128,
    ) -> ([F128; MIXED], f64) {
        let t0 = Instant::now();
        let n_tasks = witness.n_blocks * rounds.len();
        let (weight_bs, crt_eval_s) = build_skip_bs_layer_tables(weight_polys, s);
        let eq_u32: Vec<[u32; 4]> = eq_group.iter().map(|w| w.to_u32x4()).collect();
        let n_wg_t = (n_tasks as u32).min(sc.skip_max_wg_t).max(1);
        let params = [n_tasks as u32, n_wg_t, witness.n_blocks as u32, 0u32];

        self.queue.write_buffer(&sc.skip_params, 0, bytemuck::cast_slice(&params));
        self.queue.write_buffer(&sc.skip_w, 0, bytemuck::cast_slice(&weight_bs));
        self.queue.write_buffer(&sc.skip_crt, 0, bytemuck::cast_slice(&crt_eval_s));
        self.queue.write_buffer(&sc.skip_eq, 0, bytemuck::cast_slice(&eq_u32));

        let entries = [
            wgpu::BindGroupEntry { binding: 0, resource: sc.skip_params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: witness.round_binding(rounds[0]) },
            wgpu::BindGroupEntry { binding: 2, resource: witness.round_binding(*rounds.last().unwrap()) },
            wgpu::BindGroupEntry { binding: 3, resource: self.skip_bs_eval_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: sc.skip_w.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: sc.skip_crt.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: sc.skip_eq.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: sc.skip_partials.as_entire_binding() },
        ];
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sc_skip_bg"),
            layout: &self.skip_bs_pipe.get_bind_group_layout(0),
            entries: &entries,
        });
        let p64_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sc_skip_p64_bg"),
            layout: &self.skip_bs_p64_pipe.get_bind_group_layout(0),
            entries: &entries,
        });

        let out_bytes = (MIXED * 16) as u64;
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.skip_bs_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(6, n_wg_t, 1);

            pass.set_pipeline(&self.skip_bs_p64_pipe);
            pass.set_bind_group(0, &p64_bg, &[]);
            pass.dispatch_workgroups(n_wg_t, 1, 1);

            pass.set_pipeline(&self.skip_bs_reduce_pipe);
            pass.set_bind_group(0, &sc.skip_reduce_bg, &[]);
            pass.dispatch_workgroups(MIXED as u32, 1, 1);
        }
        enc.copy_buffer_to_buffer(&sc.skip_out, 0, &sc.skip_rb, 0, out_bytes);
        self.queue.submit(Some(enc.finish()));

        let slice = sc.skip_rb.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let mut out = [F128::ZERO; MIXED];
        {
            let mapped = slice.get_mapped_range().unwrap();
            let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
            for p in 0..MIXED {
                out[p] = F128::from_u32x4(raw[p]);
            }
        }
        sc.skip_rb.unmap();
        (out, t0.elapsed().as_secs_f64() * 1e3)
    }

    /// Fused single-submit `Layer::table` -> `table_a` + `Round::quad_sums` (pass 0) + readback!
    pub fn build_table_and_quad0_scratch(
        &self,
        sc: &GpuLayerScratch,
        witness: &GpuWitness,
        rounds: &[usize],
        field: &PowerField,
        fold_polys: &[[u64; GROUP]; 2],
        s: F128,
        weight_polys: &[Element; BITS],
        constant_polys: &[Element; BITS],
        group_size: usize,
        eq_quad: &[F128],
    ) -> (usize, [F128; 8], f64) {
        let t0 = Instant::now();
        let n_tasks = witness.n_blocks * rounds.len();
        let n_rows = n_tasks * 2;
        let n_groups = n_rows / group_size;
        debug_assert_eq!(eq_quad.len(), n_groups);
        let n_wg_q = (n_groups as u32).min(sc.quad_max_wg).max(1);

        let table_lut = build_table_m4ri8_lut(field, fold_polys);
        let cw_u32: Vec<[u32; 4]> = weight_polys.iter().map(|w| field.to_field(w).to_u32x4()).collect();
        let cf_u32: Vec<[u32; 4]> = constant_polys.iter().map(|c| field.to_field(c).to_u32x4()).collect();
        let poly_eval_s = PolyEval::new(s, 16).to_gpu_table();
        let eq_u32: Vec<[u32; 4]> = eq_quad.iter().map(|w| w.to_u32x4()).collect();

        let t_params = [n_rows as u32, witness.n_blocks as u32, 0u32, 0u32];
        let q_params = [n_groups as u32, group_size as u32, n_wg_q, 0u32];

        self.queue.write_buffer(&sc.table_params, 0, bytemuck::cast_slice(&t_params));
        self.queue.write_buffer(&sc.table_lut, 0, bytemuck::cast_slice(&table_lut));
        self.queue.write_buffer(&sc.quad_claim_weights, 0, bytemuck::cast_slice(&cw_u32));
        self.queue.write_buffer(&sc.quad_const_f128, 0, bytemuck::cast_slice(&cf_u32));
        self.queue.write_buffer(&sc.quad_poly_eval_s, 0, bytemuck::cast_slice(&poly_eval_s));
        self.queue.write_buffer(&sc.quad_params, 0, bytemuck::cast_slice(&q_params));
        self.queue.write_buffer(&sc.quad_eq, 0, bytemuck::cast_slice(&eq_u32));

        let table_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sc_table_bg"),
            layout: &self.table_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: sc.table_params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: witness.round_binding(rounds[0]) },
                wgpu::BindGroupEntry { binding: 2, resource: witness.round_binding(*rounds.last().unwrap()) },
                wgpu::BindGroupEntry { binding: 3, resource: sc.table_lut.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: sc.table_a.as_entire_binding() },
            ],
        });

        let partials_bytes = (n_wg_q as usize * 8 * 16) as u64;
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.table_pipe);
            pass.set_bind_group(0, &table_bg, &[]);
            pass.dispatch_workgroups(25, (n_rows as u32).div_ceil(32), 1);

            pass.set_pipeline(&self.quad_pipe);
            pass.set_bind_group(0, &sc.quad_bg_a, &[]);
            pass.dispatch_workgroups(n_wg_q, 1, 1);
        }
        enc.copy_buffer_to_buffer(&sc.quad_partials, 0, &sc.quad_rb, 0, partials_bytes);
        self.queue.submit(Some(enc.finish()));

        let slice = sc.quad_rb.slice(0..partials_bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let mut out = [F128::ZERO; 8];
        {
            let mapped = slice.get_mapped_range().unwrap();
            let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
            for w in 0..(n_wg_q as usize) {
                for k in 0..8 {
                    out[k] += F128::from_u32x4(raw[w * 8 + k]);
                }
            }
        }
        sc.quad_rb.unmap();
        (n_rows, out, t0.elapsed().as_secs_f64() * 1e3)
    }

    /// Fused single-submit `Round::fold` (`src -> dst`) + either `Round::quad_sums` (if `dst_rows > 1`)
    /// OR final row-0 readback (if `dst_rows == 1`)!
    pub fn fold_and_quad_or_row_scratch(
        &self,
        sc: &GpuLayerScratch,
        src_is_a: bool,
        cur_rows: usize,
        field: &PowerField,
        challenges: &[F128],
        next_quad: Option<(usize, &[F128])>,
    ) -> (Option<[F128; 8]>, Option<Vec<u64>>, f64) {
        let t0 = Instant::now();
        let arity = 1usize << challenges.len();
        let dst_rows = cur_rows / arity;

        let eq = eq_table(challenges);
        let mut fold_luts = Vec::with_capacity((arity - 1) * 16 * 256);
        for &w in &eq[1..arity] {
            let poly = field.to_poly(w);
            fold_luts.extend_from_slice(&build_power_mul_m4ri8_lut(field, &poly));
        }
        let f_params = [dst_rows as u32, arity as u32, 0u32, 0u32];
        self.queue.write_buffer(&sc.fold_params, 0, bytemuck::cast_slice(&f_params));
        self.queue.write_buffer(&sc.fold_luts, 0, bytemuck::cast_slice(&fold_luts));

        let fold_bg = if src_is_a { &sc.fold_bg_a_to_b } else { &sc.fold_bg_b_to_a };
        let dst_is_a = !src_is_a;

        if let Some((group_size, eq_quad)) = next_quad {
            let n_groups = dst_rows / group_size;
            let n_wg_q = (n_groups as u32).min(sc.quad_max_wg).max(1);
            let q_params = [n_groups as u32, group_size as u32, n_wg_q, 0u32];
            let eq_u32: Vec<[u32; 4]> = eq_quad.iter().map(|w| w.to_u32x4()).collect();
            self.queue.write_buffer(&sc.quad_params, 0, bytemuck::cast_slice(&q_params));
            self.queue.write_buffer(&sc.quad_eq, 0, bytemuck::cast_slice(&eq_u32));

            let quad_bg = if dst_is_a { &sc.quad_bg_a } else { &sc.quad_bg_b };
            let partials_bytes = (n_wg_q as usize * 8 * 16) as u64;
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.fold_pipe);
                pass.set_bind_group(0, fold_bg, &[]);
                pass.dispatch_workgroups(25, (dst_rows as u32).div_ceil(16), 1);

                pass.set_pipeline(&self.quad_pipe);
                pass.set_bind_group(0, quad_bg, &[]);
                pass.dispatch_workgroups(n_wg_q, 1, 1);
            }
            enc.copy_buffer_to_buffer(&sc.quad_partials, 0, &sc.quad_rb, 0, partials_bytes);
            self.queue.submit(Some(enc.finish()));

            let slice = sc.quad_rb.slice(0..partials_bytes);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

            let mut out = [F128::ZERO; 8];
            {
                let mapped = slice.get_mapped_range().unwrap();
                let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
                for w in 0..(n_wg_q as usize) {
                    for k in 0..8 {
                        out[k] += F128::from_u32x4(raw[w * 8 + k]);
                    }
                }
            }
            sc.quad_rb.unmap();
            (Some(out), None, t0.elapsed().as_secs_f64() * 1e3)
        } else {
            let row_bytes = (ROW_U64 * 8) as u64;
            let dst_buf = if dst_is_a { &sc.table_a } else { &sc.table_b };
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.fold_pipe);
                pass.set_bind_group(0, fold_bg, &[]);
                pass.dispatch_workgroups(25, (dst_rows as u32).div_ceil(16), 1);
            }
            enc.copy_buffer_to_buffer(dst_buf, 0, &sc.row_rb, 0, row_bytes);
            self.queue.submit(Some(enc.finish()));

            let slice = sc.row_rb.slice(..);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

            let row = {
                let mapped = slice.get_mapped_range().unwrap();
                bytemuck::cast_slice::<u8, u64>(&mapped).to_vec()
            };
            sc.row_rb.unmap();
            (None, Some(row), t0.elapsed().as_secs_f64() * 1e3)
        }
    }

    /// Ultra-fast direct-`F128` fused `Layer::table` -> `table_a` (storing `F128` directly!) +
    /// `Round::quad_sums` (`main_f128`, ZERO `poly_eval_s` lookups, 5-lane rotating load!) in ONE submit!
    pub fn build_table_and_quad0_f128_scratch(
        &self,
        sc: &GpuLayerScratch,
        witness: &GpuWitness,
        rounds: &[usize],
        fold_eq: &[F128; GROUP],
        s: F128,
        claim_weights: &[F128; BITS],
        const_f128: &[F128; BITS],
        group_size: usize,
        eq_quad: &[F128],
    ) -> (usize, [F128; 8], f64) {
        let t0 = Instant::now();
        let n_tasks = witness.n_blocks * rounds.len();
        let n_rows = n_tasks * 2;
        let n_groups = n_rows / group_size;
        debug_assert_eq!(eq_quad.len(), n_groups);
        let j_splits = if n_groups <= 512 { 5u32 } else { 1u32 };
        let n_wg_q = (n_groups as u32) * j_splits;

        let table_lut = build_table_m4ri8_lut_f128(fold_eq, s);
        let cw_u32: Vec<[u32; 4]> = claim_weights.iter().map(|w| w.to_u32x4()).collect();
        let cf_u32: Vec<[u32; 4]> = const_f128.iter().map(|c| c.to_u32x4()).collect();
        let eq_u32: Vec<[u32; 4]> = eq_quad.iter().map(|w| w.to_u32x4()).collect();

        let t_params = [n_rows as u32, witness.n_blocks as u32, 0u32, 0u32];
        let q_params = [n_groups as u32, group_size as u32, j_splits, 0u32];

        self.queue.write_buffer(&sc.table_params, 0, bytemuck::cast_slice(&t_params));
        self.queue.write_buffer(&sc.table_lut, 0, bytemuck::cast_slice(&table_lut));
        self.queue.write_buffer(&sc.quad_claim_weights, 0, bytemuck::cast_slice(&cw_u32));
        self.queue.write_buffer(&sc.quad_const_f128, 0, bytemuck::cast_slice(&cf_u32));
        self.queue.write_buffer(&sc.quad_params, 0, bytemuck::cast_slice(&q_params));
        self.queue.write_buffer(&sc.quad_eq, 0, bytemuck::cast_slice(&eq_u32));

        let table_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sc_table_f128_bg"),
            layout: &self.table_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: sc.table_params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: witness.round_binding(rounds[0]) },
                wgpu::BindGroupEntry { binding: 2, resource: witness.round_binding(*rounds.last().unwrap()) },
                wgpu::BindGroupEntry { binding: 3, resource: sc.table_lut.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: sc.table_a.as_entire_binding() },
            ],
        });

        let partials_bytes = (n_wg_q as usize * 8 * 16) as u64;
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.table_pipe);
            pass.set_bind_group(0, &table_bg, &[]);
            pass.dispatch_workgroups(25, (n_rows as u32).div_ceil(32), 1);

            pass.set_pipeline(&self.quad_f128_pipe);
            pass.set_bind_group(0, &sc.quad_f128_bg_a, &[]);
            pass.dispatch_workgroups(n_groups as u32, j_splits, 1);
        }
        enc.copy_buffer_to_buffer(&sc.quad_partials, 0, &sc.quad_rb, 0, partials_bytes);
        self.queue.submit(Some(enc.finish()));

        let slice = sc.quad_rb.slice(0..partials_bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let mut out = [F128::ZERO; 8];
        {
            let mapped = slice.get_mapped_range().unwrap();
            let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
            for w in 0..(n_wg_q as usize) {
                for k in 0..8 {
                    out[k] += F128::from_u32x4(raw[w * 8 + k]);
                }
            }
        }
        sc.quad_rb.unmap();
        (n_rows, out, t0.elapsed().as_secs_f64() * 1e3)
    }

    /// Ultra-fast direct-`F128` fused `Round::fold` (`src -> dst`) + either `quad_f128` OR final `[F128; BITS]` row readback!
    pub fn fold_and_quad_or_row_f128_scratch(
        &self,
        sc: &GpuLayerScratch,
        src_is_a: bool,
        cur_rows: usize,
        challenges: &[F128],
        next_quad: Option<(usize, &[F128])>,
    ) -> (Option<[F128; 8]>, Option<Vec<F128>>, f64) {
        let t0 = Instant::now();
        let arity = 1usize << challenges.len();
        let dst_rows = cur_rows / arity;

        let eq = eq_table(challenges);
        let mut fold_luts = Vec::with_capacity((arity - 1) * 16 * 256);
        for &w in &eq[1..arity] {
            fold_luts.extend_from_slice(&build_f128_mul_m4ri8_lut(w));
        }
        let f_params = [dst_rows as u32, arity as u32, 0u32, 0u32];
        self.queue.write_buffer(&sc.fold_params, 0, bytemuck::cast_slice(&f_params));
        self.queue.write_buffer(&sc.fold_luts, 0, bytemuck::cast_slice(&fold_luts));

        let fold_bg = if src_is_a { &sc.fold_bg_a_to_b } else { &sc.fold_bg_b_to_a };
        let dst_is_a = !src_is_a;

        if let Some((group_size, eq_quad)) = next_quad {
            let n_groups = dst_rows / group_size;
            let j_splits = if n_groups <= 512 { 5u32 } else { 1u32 };
            let n_wg_q = (n_groups as u32) * j_splits;
            let q_params = [n_groups as u32, group_size as u32, j_splits, 0u32];
            let eq_u32: Vec<[u32; 4]> = eq_quad.iter().map(|w| w.to_u32x4()).collect();
            self.queue.write_buffer(&sc.quad_params, 0, bytemuck::cast_slice(&q_params));
            self.queue.write_buffer(&sc.quad_eq, 0, bytemuck::cast_slice(&eq_u32));

            let quad_bg = if dst_is_a { &sc.quad_f128_bg_a } else { &sc.quad_f128_bg_b };
            let partials_bytes = (n_wg_q as usize * 8 * 16) as u64;
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.fold_pipe);
                pass.set_bind_group(0, fold_bg, &[]);
                pass.dispatch_workgroups(25, (dst_rows as u32).div_ceil(16), 1);

                pass.set_pipeline(&self.quad_f128_pipe);
                pass.set_bind_group(0, quad_bg, &[]);
                pass.dispatch_workgroups(n_groups as u32, j_splits, 1);
            }
            enc.copy_buffer_to_buffer(&sc.quad_partials, 0, &sc.quad_rb, 0, partials_bytes);
            self.queue.submit(Some(enc.finish()));

            let slice = sc.quad_rb.slice(0..partials_bytes);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

            let mut out = [F128::ZERO; 8];
            {
                let mapped = slice.get_mapped_range().unwrap();
                let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
                for w in 0..(n_wg_q as usize) {
                    for k in 0..8 {
                        out[k] += F128::from_u32x4(raw[w * 8 + k]);
                    }
                }
            }
            sc.quad_rb.unmap();
            (Some(out), None, t0.elapsed().as_secs_f64() * 1e3)
        } else {
            assert!(dst_rows <= 32, "tail CPU readback expects dst_rows <= 32");
            let copy_bytes = (dst_rows * ROW_U64 * 8) as u64;
            let dst_buf = if dst_is_a { &sc.table_a } else { &sc.table_b };
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.fold_pipe);
                pass.set_bind_group(0, fold_bg, &[]);
                pass.dispatch_workgroups(25, (dst_rows as u32).div_ceil(16), 1);
            }
            enc.copy_buffer_to_buffer(dst_buf, 0, &sc.row_rb, 0, copy_bytes);
            self.queue.submit(Some(enc.finish()));

            let slice = sc.row_rb.slice(0..copy_bytes);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

            let rows_f128: Vec<F128> = {
                let mapped = slice.get_mapped_range().unwrap();
                let raw: &[u64] = bytemuck::cast_slice(&mapped);
                let mut out = Vec::with_capacity(dst_rows * BITS);
                for r in 0..dst_rows {
                    let base = r * ROW_U64;
                    for j in 0..BITS {
                        out.push(F128::new(raw[base + j], raw[base + BITS + j]));
                    }
                }
                out
            };
            sc.row_rb.unmap();
            (None, Some(rows_f128), t0.elapsed().as_secs_f64() * 1e3)
        }
    }

    pub fn poll_maintain(&self) {
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }

    pub fn readback_f128_slice(&self, buf: &wgpu::Buffer, len_f128: usize) -> Vec<F128> {
        let bytes = (len_f128 * 16) as u64;
        let rb = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("f128_rb"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, 0, &rb, 0, bytes);
        self.queue.submit(Some(enc.finish()));
        let slice = rb.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let out: Vec<F128> = {
            let mapped = slice.get_mapped_range().unwrap();
            let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
            raw.iter().map(|&r| F128::from_u32x4(r)).collect()
        };
        rb.unmap();
        out
    }

    // =========================================================================
    // Zero-PCIe VRAM-Resident MLE, Pack-Fold, WHIR L0 & Interleaved L1 Commit!
    // =========================================================================

    /// Evaluate `n_lanes` VRAM-resident `F64` lanes (each of length `1 << point.len()`) at `point`.
    /// ZERO `committed` or `outputs` PCIe readback!
    pub fn mle_lanes_f64_gpu(
        &self,
        lanes_buf: &wgpu::Buffer,
        n_lanes: usize,
        point: &[F128],
    ) -> Vec<F128> {
        let n_log = point.len();
        let lo_vars = n_log.min(8);
        let n_lo = 1usize << lo_vars;
        let n_hi = 1usize << (n_log - lo_vars);
        let n_wg_hi = n_hi.min(16).max(1);

        let eq_lo: Vec<[u32; 4]> = eq_table(&point[..lo_vars]).into_iter().map(|x| x.to_u32x4()).collect();
        let eq_hi: Vec<[u32; 4]> = eq_table(&point[lo_vars..]).into_iter().map(|x| x.to_u32x4()).collect();
        let params = [n_lanes as u32, n_lo as u32, n_hi as u32, n_wg_hi as u32];

        let params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mle_params"),
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let eq_lo_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mle_eq_lo"),
            contents: bytemuck::cast_slice(&eq_lo),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let eq_hi_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mle_eq_hi"),
            contents: bytemuck::cast_slice(&eq_hi),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_bytes = (n_lanes * n_wg_hi * 16) as u64;
        let partials_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mle_partials"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rb_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mle_rb"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mle_bg"),
            layout: &self.mle_lanes_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: lanes_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: eq_lo_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: eq_hi_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: partials_buf.as_entire_binding() },
            ],
        });

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.mle_lanes_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(n_lanes as u32, n_wg_hi as u32, 1);
        }
        enc.copy_buffer_to_buffer(&partials_buf, 0, &rb_buf, 0, out_bytes);
        self.queue.submit(Some(enc.finish()));

        let slice = rb_buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let mut out = vec![F128::ZERO; n_lanes];
        {
            let mapped = slice.get_mapped_range().unwrap();
            let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
            for l in 0..n_lanes {
                let mut acc = F128::ZERO;
                for w in 0..n_wg_hi {
                    acc += F128::from_u32x4(raw[l * n_wg_hi + w]);
                }
                out[l] = acc;
            }
        }
        rb_buf.unmap();
        out
    }

    /// Compute `open_inputs` `folded[(i + 16*slot)*64 + z]` directly from VRAM `committed_buf`!
    /// Returns `n_lanes * 1024` `F128`s (`slot`-major, matching `gkr_gpu::fold_packs_from_committed`!).
    pub fn fold_packs_f64_gpu(
        &self,
        lanes_buf: &wgpu::Buffer,
        n_lanes: usize,
        pack_point: &[F128],
    ) -> Vec<F128> {
        let pack_vars = pack_point.len();
        assert!(pack_vars >= 4, "pack_vars >= 4 expected");
        let lo_vars = pack_vars.min(8);
        let n_lo = 1usize << lo_vars;
        let n_hi = 1usize << (pack_vars - lo_vars);
        let n_wg_hi = n_hi.min(8).max(1);

        let eq_lo: Vec<[u32; 4]> = eq_table(&pack_point[..lo_vars]).into_iter().map(|x| x.to_u32x4()).collect();
        let eq_hi: Vec<[u32; 4]> = eq_table(&pack_point[lo_vars..]).into_iter().map(|x| x.to_u32x4()).collect();
        let params = [n_lanes as u32, n_lo as u32, n_hi as u32, n_wg_hi as u32];

        let params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fp_params"),
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let eq_lo_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fp_eq_lo"),
            contents: bytemuck::cast_slice(&eq_lo),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let eq_hi_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fp_eq_hi"),
            contents: bytemuck::cast_slice(&eq_hi),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let total_out = n_lanes * 1024;
        let partials_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fp_partials"),
            size: (n_wg_hi * total_out * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let out_bytes = (total_out * 16) as u64;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fp_out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rb_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fp_rb"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fp_bg"),
            layout: &self.fold_packs_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: lanes_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: eq_lo_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: eq_hi_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: partials_buf.as_entire_binding() },
            ],
        });
        let red_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fp_red_bg"),
            layout: &self.reduce_fold_packs_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: partials_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: out_buf.as_entire_binding() },
            ],
        });

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.fold_packs_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(n_lanes as u32, n_wg_hi as u32, 1);

            pass.set_pipeline(&self.reduce_fold_packs_pipe);
            pass.set_bind_group(0, &red_bg, &[]);
            pass.dispatch_workgroups((total_out as u32).div_ceil(256), 1, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &rb_buf, 0, out_bytes);
        self.queue.submit(Some(enc.finish()));

        let slice = rb_buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let out: Vec<F128> = {
            let mapped = slice.get_mapped_range().unwrap();
            let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
            raw.iter().map(|&r| F128::from_u32x4(r)).collect()
        };
        rb_buf.unmap();
        out
    }

    /// Fused 1-submit persistent-VRAM interleaved NTT (`D<=7` 3-sweep `M4RI-4`!) + Keccak-256 CutTree Merkle!
    /// Eliminates ~480 MiB of per-proof WHIR `cw_buf` alloc/zero-init + 4 redundant GPU submits + 25% L1 NTT traffic!
    pub fn ntt_and_merkle_interleaved_gpu_k(
        &self,
        poly_f128_buf: &wgpu::Buffer,
        pool_slot: usize,
        log_msg_cols: usize,
        num_interleaved: usize,
        log_inv_rate: usize,
        cut: usize,
    ) -> (Arc<wgpu::Buffer>, Hash, Vec<Hash>) {
        let k_code = log_msg_cols + log_inv_rate;
        let msg_cols = 1usize << log_msg_cols;
        let n_positions = 1usize << k_code;
        let n_cosets = 1usize << log_inv_rate;
        let row_words = 2 * num_interleaved;
        let cw_bytes = (n_positions * row_words * 8) as u64;

        let cw_buf: Arc<wgpu::Buffer> = {
            let mut pool = self.whir_cw_pool.lock().unwrap();
            let slot = &mut pool[pool_slot & 1];
            let need_new = match slot {
                Some((sz, _)) => *sz < cw_bytes,
                None => true,
            };
            if need_new {
                let buf = Arc::new(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("whir_cw_pool"),
                    size: cw_bytes.max(64),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                *slot = Some((cw_bytes, Arc::clone(&buf)));
                buf
            } else {
                Arc::clone(&slot.as_ref().unwrap().1)
            }
        };

        let tw_buf = self.get_or_upload_ntt_tw(k_code, None);

        // Use 3-sweep `D<=7` `M4RI-4` `ntt_stage` when `k_code >= 14` (25% fewer VRAM sweeps on L1..L3!)
        let use_d7 = k_code >= 14;
        let max_d = if use_d7 { 7usize } else { 5usize };
        let tile_rows = if use_d7 { 128u32 } else { 32u32 };
        let n_lane_chunks = if use_d7 {
            row_words.div_ceil(8) as u32
        } else {
            row_words.div_ceil(32) as u32
        };
        let ntt_pipe = if use_d7 { &self.ntt_stage_pipe } else { &self.ntt_stage_w32_pipe };

        let mut stage_bgs = Vec::new();
        let mut cur = log_inv_rate;
        while cur < k_code {
            let d = (k_code - cur).min(max_d);
            let n_groups = 1u32 << (k_code - d);
            let g_per_wg = tile_rows >> d;
            let wg_total = n_groups.div_ceil(g_per_wg);
            let n_params = [
                k_code as u32,
                cur as u32,
                d as u32,
                row_words as u32,
                n_groups,
                n_lane_chunks,
                0u32,
                0u32,
            ];
            let p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ntt_il_params"),
                contents: bytemuck::cast_slice(&n_params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ntt_il_bg"),
                layout: &ntt_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: tw_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: cw_buf.as_entire_binding() },
                ],
            });
            let wg_z = wg_total.div_ceil(32768).max(1);
            let wg_x = wg_total / wg_z;
            stage_bgs.push((bg, wg_x, wg_z));
            cur += d;
        }

        let total_words = (n_positions * row_words) as u32;
        let rep_params = [msg_cols as u32, 0u32, row_words as u32, n_cosets as u32];
        let rep_p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ntt_rep_params"),
            contents: bytemuck::cast_slice(&rep_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let rep_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ntt_rep_bg"),
            layout: &self.ntt_replicate_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: rep_p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: poly_f128_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cw_buf.as_entire_binding() },
            ],
        });

        // Merkle CutTree setup sharing the SAME CommandEncoder!
        let n_leaves = n_positions;
        let log_leaves = k_code;
        let init_state = zero_prefix_state(0);
        let init_u32: Vec<[u32; 2]> = init_state.iter().map(|&w| [w as u32, (w >> 32) as u32]).collect();
        let init_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("merkle_il_init"),
            contents: bytemuck::cast_slice(&init_u32),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let l_params = [n_leaves as u32, row_words as u32, 0u32, row_words as u32];
        let l_params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("merkle_il_lparams"),
            contents: bytemuck::cast_slice(&l_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let cut_total_nodes = ((2 * n_leaves) >> cut) - 1;
        let cut_bytes = (cut_total_nodes * 32) as u64;

        let mut sc_guard = self.merkle_sc.lock().unwrap();
        let need_alloc = match sc_guard.as_ref() {
            Some(sc) => sc.max_leaves < n_leaves || sc.max_cut_bytes < cut_bytes,
            None => true,
        };
        if need_alloc {
            let max_leaves = sc_guard.as_ref().map_or(n_leaves, |s| s.max_leaves.max(n_leaves));
            let max_cut_bytes = sc_guard.as_ref().map_or(cut_bytes, |s| s.max_cut_bytes.max(cut_bytes));
            *sc_guard = Some(GpuMerkleScratch {
                max_leaves,
                max_cut_bytes,
                tree_a: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("merkle_sc_tree_a"),
                    size: (max_leaves * 32) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                tree_b: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("merkle_sc_tree_b"),
                    size: ((max_leaves / 2).max(1) * 32) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                cut_buf: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("merkle_sc_cut_buf"),
                    size: max_cut_bytes.max(32),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                cut_rb: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("merkle_sc_cut_rb"),
                    size: max_cut_bytes.max(32),
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
            });
        }
        let sc = sc_guard.as_ref().unwrap();
        let tree_a = &sc.tree_a;
        let tree_b = &sc.tree_b;
        let cut_buf = &sc.cut_buf;
        let cut_rb = &sc.cut_rb;

        let leaves_dst = if cut == 0 { cut_buf } else { tree_a };
        let leaves_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("merkle_il_leaves_bg"),
            layout: &self.merkle_leaves_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: l_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: init_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cw_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: leaves_dst.as_entire_binding() },
            ],
        });

        let mut pre_cut_bgs = Vec::with_capacity(cut);
        let mut flat_bgs = Vec::with_capacity(log_leaves.saturating_sub(cut));
        let mut n_parents = n_leaves / 2;
        let mut src_is_a = true;
        let mut cut_src_off = 0u32;
        let mut cut_dst_off = if cut == 0 { n_leaves as u32 } else { 0u32 };
        let mut lvl = 1usize;
        while n_parents >= 1 {
            if lvl < cut {
                let lv_params = [n_parents as u32, 0u32, 0u32, 0u32];
                let lv_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("merkle_il_lv_p"),
                    contents: bytemuck::cast_slice(&lv_params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let (src, dst) = if src_is_a { (tree_a, tree_b) } else { (tree_b, tree_a) };
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("merkle_il_lv_bg"),
                    layout: &self.merkle_level_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: lv_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: dst.as_entire_binding() },
                    ],
                });
                pre_cut_bgs.push((bg, (n_parents as u32).div_ceil(128)));
                src_is_a = !src_is_a;
            } else if lvl == cut {
                let lv_params = [n_parents as u32, 0u32, 0u32, 0u32];
                let lv_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("merkle_il_cut_p"),
                    contents: bytemuck::cast_slice(&lv_params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let src = if src_is_a { tree_a } else { tree_b };
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("merkle_il_cut_bg"),
                    layout: &self.merkle_level_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: lv_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: cut_buf.as_entire_binding() },
                    ],
                });
                pre_cut_bgs.push((bg, (n_parents as u32).div_ceil(128)));
                cut_src_off = 0;
                cut_dst_off = n_parents as u32;
            } else {
                let lv_params = [n_parents as u32, cut_src_off, cut_dst_off, 0u32];
                let lv_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("merkle_il_flat_p"),
                    contents: bytemuck::cast_slice(&lv_params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("merkle_il_flat_bg"),
                    layout: &self.merkle_level_flat_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: lv_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: cut_buf.as_entire_binding() },
                    ],
                });
                flat_bgs.push((bg, (n_parents as u32).div_ceil(128)));
                cut_src_off = cut_dst_off;
                cut_dst_off += n_parents as u32;
            }
            n_parents /= 2;
            lvl += 1;
        }
        debug_assert_eq!(cut_dst_off as usize, cut_total_nodes);

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.ntt_replicate_pipe);
            pass.set_bind_group(0, &rep_bg, &[]);
            pass.dispatch_workgroups(total_words.div_ceil(256).min(32768), 1, 1);

            pass.set_pipeline(ntt_pipe);
            for (bg, wg_x, wg_z) in &stage_bgs {
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(*wg_x, n_lane_chunks, *wg_z);
            }

            pass.set_pipeline(&self.merkle_leaves_pipe);
            pass.set_bind_group(0, &leaves_bg, &[]);
            pass.dispatch_workgroups((n_leaves as u32).div_ceil(128), 1, 1);

            if !pre_cut_bgs.is_empty() {
                pass.set_pipeline(&self.merkle_level_pipe);
                for (bg, wg) in &pre_cut_bgs {
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(*wg, 1, 1);
                }
            }
            if !flat_bgs.is_empty() {
                pass.set_pipeline(&self.merkle_level_flat_pipe);
                for (bg, wg) in &flat_bgs {
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(*wg, 1, 1);
                }
            }
        }
        enc.copy_buffer_to_buffer(cut_buf, 0, cut_rb, 0, cut_bytes);
        self.queue.submit(Some(enc.finish()));
        let slice = cut_rb.slice(0..cut_bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let cut_nodes: Vec<Hash> = {
            let mapped = slice.get_mapped_range().unwrap();
            let raw: &[[u8; 32]] = bytemuck::cast_slice(&mapped);
            raw.to_vec()
        };
        cut_rb.unmap();
        let root = *cut_nodes.last().unwrap();
        (cw_buf, root, cut_nodes)
    }

    /// Encode an already-row-major interleaved `F128` polynomial buffer (`(1 << log_msg_cols) * num_interleaved` F128s,
    /// sitting in VRAM!) into a `(1 << (log_msg_cols + log_inv_rate)) * (2 * num_interleaved)` F64 codeword buffer
    /// matching `SmallLigero::commit` bit-for-bit (NO L0 lane reversal!).
    /// Cached-twiddle `ntt_encode_interleaved_gpu` — avoids rebuilding `AdditiveNttF64::standard(k)` on CPU!
    pub fn ntt_encode_interleaved_gpu_k(
        &self,
        poly_f128_buf: &wgpu::Buffer,
        log_msg_cols: usize,
        num_interleaved: usize,
        log_inv_rate: usize,
    ) -> wgpu::Buffer {
        self.ntt_encode_interleaved_gpu_inner(poly_f128_buf, None, log_msg_cols, num_interleaved, log_inv_rate)
    }

    pub fn ntt_encode_interleaved_gpu(
        &self,
        poly_f128_buf: &wgpu::Buffer,
        ntt: &AdditiveNttF64,
        log_msg_cols: usize,
        num_interleaved: usize,
        log_inv_rate: usize,
    ) -> wgpu::Buffer {
        assert_eq!(ntt.log_domain_size(), log_msg_cols + log_inv_rate);
        self.ntt_encode_interleaved_gpu_inner(poly_f128_buf, Some(ntt), log_msg_cols, num_interleaved, log_inv_rate)
    }

    fn ntt_encode_interleaved_gpu_inner(
        &self,
        poly_f128_buf: &wgpu::Buffer,
        ntt_opt: Option<&AdditiveNttF64>,
        log_msg_cols: usize,
        num_interleaved: usize,
        log_inv_rate: usize,
    ) -> wgpu::Buffer {
        let k_code = log_msg_cols + log_inv_rate;
        let msg_cols = 1usize << log_msg_cols;
        let n_positions = 1usize << k_code;
        let n_cosets = 1usize << log_inv_rate;
        let row_words = 2 * num_interleaved;
        let n_lane_chunks = row_words.div_ceil(32) as u32;

        let cw_bytes = (n_positions * row_words * 8) as u64;
        let cw_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ntt_interleaved_cw"),
            size: cw_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let tw_buf = self.get_or_upload_ntt_tw(k_code, ntt_opt);

        let mut stage_bgs = Vec::new();
        let mut cur = log_inv_rate;
        while cur < k_code {
            let d = (k_code - cur).min(5);
            let n_groups = 1u32 << (k_code - d);
            let g_per_wg = 32u32 >> d;
            let wg_total = n_groups.div_ceil(g_per_wg);
            let n_params = [
                k_code as u32,
                cur as u32,
                d as u32,
                row_words as u32,
                n_groups,
                n_lane_chunks,
                0u32,
                0u32,
            ];
            let p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ntt_il_params"),
                contents: bytemuck::cast_slice(&n_params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ntt_il_bg"),
                layout: &self.ntt_stage_w32_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: tw_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: cw_buf.as_entire_binding() },
                ],
            });
            let wg_z = wg_total.div_ceil(32768).max(1);
            let wg_x = wg_total / wg_z;
            stage_bgs.push((bg, wg_x, wg_z));
            cur += d;
        }

        let total_words = (n_positions * row_words) as u32;
        let rep_params = [msg_cols as u32, 0u32, row_words as u32, n_cosets as u32];
        let rep_p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ntt_rep_params"),
            contents: bytemuck::cast_slice(&rep_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let rep_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ntt_rep_bg"),
            layout: &self.ntt_replicate_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: rep_p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: poly_f128_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cw_buf.as_entire_binding() },
            ],
        });

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.ntt_replicate_pipe);
            pass.set_bind_group(0, &rep_bg, &[]);
            pass.dispatch_workgroups(total_words.div_ceil(256).min(32768), 1, 1);

            pass.set_pipeline(&self.ntt_stage_w32_pipe);
            for (bg, wg_x, wg_z) in &stage_bgs {
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(*wg_x, n_lane_chunks, *wg_z);
            }
        }
        self.queue.submit(Some(enc.finish()));
        cw_buf
    }

    /// Build a `lane_block`-element `F128` eq table in VRAM from factored `(eq_lo, eq_hi)`!
    fn build_eq_f128_buf(&self, point: &[F128], label: &str) -> wgpu::Buffer {
        let n_log = point.len();
        let n = 1usize << n_log;
        let lo_vars = n_log / 2;
        let n_lo = 1usize << lo_vars;
        let eq_lo: Vec<[u32; 4]> = eq_table(&point[..lo_vars]).into_iter().map(|x| x.to_u32x4()).collect();
        let eq_hi: Vec<[u32; 4]> = eq_table(&point[lo_vars..]).into_iter().map(|x| x.to_u32x4()).collect();

        let params: [u32; 20] = [
            n as u32, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
            n_lo as u32, 0, 0, 0,
        ];
        let params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("beq_params"),
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let lo_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("beq_lo"),
            contents: bytemuck::cast_slice(&eq_lo),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let hi_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("beq_hi"),
            contents: bytemuck::cast_slice(&eq_hi),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (n * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("beq_bg"),
            layout: &self.whir_build_eq_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: lo_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: hi_buf.as_entire_binding() },
            ],
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.whir_build_eq_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((n as u32).div_ceil(256), 1, 1);
        }
        self.queue.submit(Some(enc.finish()));
        out_buf
    }

    /// Record a `build_eq_f128` dispatch into `enc` writing directly into `out_buf` (zero alloc!).
    fn encode_build_eq_f128(&self, enc: &mut wgpu::CommandEncoder, point: &[F128], out_buf: &wgpu::Buffer) {
        let n_log = point.len();
        let n = 1usize << n_log;
        let lo_vars = n_log / 2;
        let n_lo = 1usize << lo_vars;
        let eq_lo: Vec<[u32; 4]> = eq_table(&point[..lo_vars]).into_iter().map(|x| x.to_u32x4()).collect();
        let eq_hi: Vec<[u32; 4]> = eq_table(&point[lo_vars..]).into_iter().map(|x| x.to_u32x4()).collect();

        let params: [u32; 20] = [
            n as u32, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
            n_lo as u32, 0, 0, 0,
        ];
        let params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("beq_params"),
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let lo_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("beq_lo"),
            contents: bytemuck::cast_slice(&eq_lo),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let hi_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("beq_hi"),
            contents: bytemuck::cast_slice(&eq_hi),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("beq_bg"),
            layout: &self.whir_build_eq_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: lo_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: hi_buf.as_entire_binding() },
            ],
        });
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.whir_build_eq_pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups((n as u32).div_ceil(256), 1, 1);
    }

    /// Initialize VRAM-resident WHIR Level-0 Factored Affine Fold state (`k_pts`, `k_rs`, ping-pong `lanes_a`/`lanes_b`).
    /// Reuses persistent `whir_l0_pool` (~693 MiB zero-alloc across proofs!) and fuses all eq builds in 1 submit!
    pub fn whir_l0_init(
        &self,
        lane_block: usize,
        n_live_lanes: usize,
        initial_k: usize,
        xmul_a_u64: &[u64; 64],
        pt_low_points: &[&[F128]],
        rs_low_point: &[F128],
    ) -> GpuWhirL0State {
        assert!(pt_low_points.len() == 1 || pt_low_points.len() == 2);
        let n_pts = pt_low_points.len();
        let n_terms = n_pts + 128;
        let lane_stride = lane_block + initial_k + 4;
        let live_pairs = n_live_lanes.div_ceil(2);
        let n_vlanes_r0 = n_live_lanes + live_pairs;

        let xmul_u32: Vec<[u32; 2]> = xmul_a_u64.iter().map(|&w| [w as u32, (w >> 32) as u32]).collect();
        let xmul_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("whir_xmul"),
            contents: bytemuck::cast_slice(&xmul_u32),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let mk = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };

        let lanes_a_bytes = ((live_pairs * lane_stride * 16) as u64).max(16);
        let lanes_b_bytes = ((live_pairs.div_ceil(2).max(1) * lane_stride * 16) as u64).max(16);
        let eq_bytes = ((lane_block * 16) as u64).max(16);
        let max_partials_elems = (32 * n_vlanes_r0).max(64 * live_pairs).max(256 * 2) * n_terms;
        let partials_bytes = ((max_partials_elems * 16) as u64).max(16);
        let half_bytes = ((((lane_block / 2) + 256) * 16) as u64).max(16);

        let (lanes_a, lanes_b, k_pt0_buf, k_pt1_buf, k_rs_buf, partials_buf, f_alt, w_alt) = {
            let mut guard = self.whir_l0_pool.lock().unwrap();
            let need_alloc = match guard.as_ref() {
                Some(p) => {
                    p.lanes_a_bytes < lanes_a_bytes
                        || p.lanes_b_bytes < lanes_b_bytes
                        || p.eq_bytes < eq_bytes
                        || p.partials_bytes < partials_bytes
                        || p.half_bytes < half_bytes
                }
                None => true,
            };
            if need_alloc {
                let la = guard.as_ref().map_or(lanes_a_bytes, |p| p.lanes_a_bytes.max(lanes_a_bytes));
                let lb = guard.as_ref().map_or(lanes_b_bytes, |p| p.lanes_b_bytes.max(lanes_b_bytes));
                let eb = guard.as_ref().map_or(eq_bytes, |p| p.eq_bytes.max(eq_bytes));
                let pb = guard.as_ref().map_or(partials_bytes, |p| p.partials_bytes.max(partials_bytes));
                let hb = guard.as_ref().map_or(half_bytes, |p| p.half_bytes.max(half_bytes));
                *guard = Some(GpuWhirL0Pool {
                    lanes_a_bytes: la,
                    lanes_b_bytes: lb,
                    eq_bytes: eb,
                    partials_bytes: pb,
                    half_bytes: hb,
                    lanes_a: Arc::new(mk("whir_pool_la", la, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC)),
                    lanes_b: Arc::new(mk("whir_pool_lb", lb, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC)),
                    k_pt0: Arc::new(mk("whir_pool_kpt0", eb, wgpu::BufferUsages::STORAGE)),
                    k_pt1: Arc::new(mk("whir_pool_kpt1", eb, wgpu::BufferUsages::STORAGE)),
                    k_rs: Arc::new(mk("whir_pool_krs", eb, wgpu::BufferUsages::STORAGE)),
                    partials: Arc::new(mk("whir_pool_part", pb, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC)),
                    f_alt: Arc::new(mk("whir_pool_falt", hb, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC)),
                    w_alt: Arc::new(mk("whir_pool_walt", hb, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC)),
                });
            }
            let p = guard.as_ref().unwrap();
            (
                Arc::clone(&p.lanes_a),
                Arc::clone(&p.lanes_b),
                Arc::clone(&p.k_pt0),
                Arc::clone(&p.k_pt1),
                Arc::clone(&p.k_rs),
                Arc::clone(&p.partials),
                Arc::clone(&p.f_alt),
                Arc::clone(&p.w_alt),
            )
        };

        let mut enc = self.device.create_command_encoder(&Default::default());
        self.encode_build_eq_f128(&mut enc, pt_low_points[0], &k_pt0_buf);
        if n_pts > 1 {
            self.encode_build_eq_f128(&mut enc, pt_low_points[1], &k_pt1_buf);
        }
        self.encode_build_eq_f128(&mut enc, rs_low_point, &k_rs_buf);
        self.queue.submit(Some(enc.finish()));

        let params_buf = mk("whir_params", 80, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let final_out_buf = mk(
            "whir_proj_out",
            (n_vlanes_r0 * n_terms * 16) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let proj_rb_buf = mk(
            "whir_proj_rb",
            (n_vlanes_r0 * n_terms * 16) as u64,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        let reduce_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("whir_red_bg"),
            layout: &self.whir_reduce_proj_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: partials_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: final_out_buf.as_entire_binding() },
            ],
        });

        GpuWhirL0State {
            lane_block,
            lane_stride,
            n_live_lanes,
            n_pts,
            n_terms,
            xmul_buf,
            k_pt0_buf,
            k_pt1_buf,
            k_rs_buf,
            lanes_a,
            lanes_b,
            f_alt,
            w_alt,
            params_buf,
            partials_buf,
            final_out_buf,
            proj_rb_buf,
            reduce_bg,
            cur_is_a: true,
        }
    }

    /// Round 0 GPU projection: projects all `n_live_lanes` F64 lanes + `live_pairs` `X F` lanes from VRAM `committed_buf`!
    /// If `precomputed_live_pts` (`n_pts` slices of length `n_live_lanes`) is provided, skips `project_f64_pts_l0`
    /// on the `n_live_lanes` live lanes (3x faster point projection!).
    pub fn whir_l0_project_r0(
        &self,
        st: &GpuWhirL0State,
        committed_buf: &wgpu::Buffer,
        precomputed_live_pts: Option<&[&[F128]]>,
    ) -> Vec<Vec<F128>> {
        let live_pairs = st.n_live_lanes.div_ceil(2);
        let n_vlanes = st.n_live_lanes + live_pairs;
        let n_chunks = (st.lane_block / 128).max(1);
        let n_wg_c = n_chunks.min(32).max(1);
        let pts_start_vl = if precomputed_live_pts.is_some() { st.n_live_lanes } else { 0 };
        let pts_count = n_vlanes - pts_start_vl;

        let params: [u32; 20] = [
            st.lane_block as u32,
            st.lane_stride as u32,
            st.n_live_lanes as u32,
            st.lane_block as u32,
            st.n_pts as u32,
            st.n_terms as u32,
            n_wg_c as u32,
            n_vlanes as u32,
            0, 0, 0, 0, 0, 0, 0, 0,
            pts_start_vl as u32, 0, 0, 0,
        ];
        self.queue.write_buffer(&st.params_buf, 0, bytemuck::cast_slice(&params));

        let rs_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("whir_p0_rs_bg"),
            layout: &self.whir_proj_f64_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: st.params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: st.xmul_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: committed_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: st.k_rs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: st.partials_buf.as_entire_binding() },
            ],
        });
        let pts_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("whir_p0_pts_bg"),
            layout: &self.whir_proj_f64_pts_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: st.params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: st.xmul_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: committed_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: st.k_pt0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: st.k_pt1_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: st.partials_buf.as_entire_binding() },
            ],
        });

        let total = n_vlanes * st.n_terms;
        let out_bytes = (total * 16) as u64;
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.whir_proj_f64_pipe);
            pass.set_bind_group(0, &rs_bg, &[]);
            pass.dispatch_workgroups((n_vlanes as u32).div_ceil(4), n_wg_c as u32, 1);

            pass.set_pipeline(&self.whir_proj_f64_pts_pipe);
            pass.set_bind_group(0, &pts_bg, &[]);
            pass.dispatch_workgroups(pts_count as u32, n_wg_c as u32, 1);

            pass.set_pipeline(&self.whir_reduce_proj_pipe);
            pass.set_bind_group(0, &st.reduce_bg, &[]);
            pass.dispatch_workgroups((total as u32).div_ceil(256), 1, 1);
        }
        enc.copy_buffer_to_buffer(&st.final_out_buf, 0, &st.proj_rb_buf, 0, out_bytes);
        self.queue.submit(Some(enc.finish()));

        let slice = st.proj_rb_buf.slice(0..out_bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let mut res = Vec::with_capacity(n_vlanes);
        {
            let mapped = slice.get_mapped_range().unwrap();
            let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
            for vl in 0..n_vlanes {
                let mut row: Vec<F128> = raw[vl * st.n_terms..(vl + 1) * st.n_terms]
                    .iter()
                    .map(|&r| F128::from_u32x4(r))
                    .collect();
                if let Some(live_pts) = precomputed_live_pts
                    && vl < st.n_live_lanes
                {
                    for (pi, vals) in live_pts.iter().enumerate() {
                        row[pi] = vals[vl];
                    }
                }
                res.push(row);
            }
        }
        st.proj_rb_buf.unmap();
        res
    }

    /// Round 0 GPU fold (`committed_buf` F64 -> `st.lanes_a` F128) + IMMEDIATE Round 1 `project_xf_f128` in ONE submit!
    /// (Or just fold if `next_pairs == 0`).
    pub fn whir_l0_fold_r0_and_project_next(
        &self,
        st: &mut GpuWhirL0State,
        committed_buf: &wgpu::Buffer,
        alpha: F128,
        beta: F128,
        project_next: bool,
    ) -> Option<Vec<Vec<F128>>> {
        let live_pairs = st.n_live_lanes.div_ceil(2);
        let a = alpha.to_u32x4();
        let b = beta.to_u32x4();
        let f_params: [u32; 20] = [
            st.lane_block as u32,
            st.lane_stride as u32,
            st.n_live_lanes as u32,
            st.lane_block as u32,
            st.n_pts as u32,
            st.n_terms as u32,
            0,
            0,
            a[0], a[1], a[2], a[3],
            b[0], b[1], b[2], b[3],
            0, 0, 0, 0,
        ];
        let f_params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("whir_f0_p"),
            contents: bytemuck::cast_slice(&f_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let f_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("whir_f0_bg"),
            layout: &self.whir_fold_f64_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: f_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: st.xmul_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: committed_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: st.lanes_a.as_entire_binding() },
            ],
        });
        st.cur_is_a = true;

        if !project_next {
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.whir_fold_f64_pipe);
                pass.set_bind_group(0, &f_bg, &[]);
                pass.dispatch_workgroups(((st.lane_block + 1) as u32).div_ceil(1024), live_pairs as u32, 1);
            }
            self.queue.submit(Some(enc.finish()));
            return None;
        }

        let next_pairs = live_pairs.div_ceil(2);
        let n_chunks = (st.lane_block / 128).max(1);
        let n_wg_c = n_chunks.min(if next_pairs <= 7 { 64 } else { 32 }).max(1);
        let p_params: [u32; 20] = [
            st.lane_block as u32,
            st.lane_stride as u32,
            live_pairs as u32,
            (st.lane_block + 1) as u32,
            st.n_pts as u32,
            st.n_terms as u32,
            n_wg_c as u32,
            next_pairs as u32,
            0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0,
        ];
        self.queue.write_buffer(&st.params_buf, 0, bytemuck::cast_slice(&p_params));
        let p_rs_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("whir_p1_rs_bg"),
            layout: &self.whir_proj_f128_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: st.params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: st.xmul_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: st.lanes_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: st.k_rs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: st.partials_buf.as_entire_binding() },
            ],
        });
        let p_pts_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("whir_p1_pts_bg"),
            layout: &self.whir_proj_f128_pts_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: st.params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: st.xmul_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: st.lanes_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: st.k_pt0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: st.k_pt1_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: st.partials_buf.as_entire_binding() },
            ],
        });

        let total = next_pairs * st.n_terms;
        let out_bytes = (total * 16) as u64;
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.whir_fold_f64_pipe);
            pass.set_bind_group(0, &f_bg, &[]);
            pass.dispatch_workgroups(((st.lane_block + 1) as u32).div_ceil(1024), live_pairs as u32, 1);

            pass.set_pipeline(&self.whir_proj_f128_pipe);
            pass.set_bind_group(0, &p_rs_bg, &[]);
            pass.dispatch_workgroups((next_pairs as u32).div_ceil(2), n_wg_c as u32, 1);

            pass.set_pipeline(&self.whir_proj_f128_pts_pipe);
            pass.set_bind_group(0, &p_pts_bg, &[]);
            pass.dispatch_workgroups(next_pairs as u32, n_wg_c as u32, 1);

            pass.set_pipeline(&self.whir_reduce_proj_pipe);
            pass.set_bind_group(0, &st.reduce_bg, &[]);
            pass.dispatch_workgroups((total as u32).div_ceil(256), 1, 1);
        }
        enc.copy_buffer_to_buffer(&st.final_out_buf, 0, &st.proj_rb_buf, 0, out_bytes);
        self.queue.submit(Some(enc.finish()));

        let slice = st.proj_rb_buf.slice(0..out_bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let mut res = Vec::with_capacity(next_pairs);
        {
            let mapped = slice.get_mapped_range().unwrap();
            let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
            for m in 0..next_pairs {
                res.push(
                    raw[m * st.n_terms..(m + 1) * st.n_terms]
                        .iter()
                        .map(|&r| F128::from_u32x4(r))
                        .collect(),
                );
            }
        }
        st.proj_rb_buf.unmap();
        Some(res)
    }

    /// Rounds `1..initial_k`: Fused `fold_f128` + next `project_xf_f128` (or just `fold_f128` on final round)!
    pub fn whir_l0_fold_f128_and_project_next(
        &self,
        st: &mut GpuWhirL0State,
        cur_live: usize,
        cur_len: usize,
        alpha: F128,
        beta: F128,
        project_next: bool,
    ) -> Option<Vec<Vec<F128>>> {
        let pairs_live = cur_live.div_ceil(2);
        let out_len = cur_len + 1;
        let a = alpha.to_u32x4();
        let b = beta.to_u32x4();
        let f_params: [u32; 20] = [
            st.lane_block as u32,
            st.lane_stride as u32,
            cur_live as u32,
            cur_len as u32,
            st.n_pts as u32,
            st.n_terms as u32,
            0,
            0,
            a[0], a[1], a[2], a[3],
            b[0], b[1], b[2], b[3],
            0, 0, 0, 0,
        ];
        let f_params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("whir_fk_p"),
            contents: bytemuck::cast_slice(&f_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let (src, dst) = if st.cur_is_a {
            (&st.lanes_a, &st.lanes_b)
        } else {
            (&st.lanes_b, &st.lanes_a)
        };
        let f_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("whir_fk_bg"),
            layout: &self.whir_fold_f128_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: f_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: st.xmul_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: src.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: dst.as_entire_binding() },
            ],
        });
        st.cur_is_a = !st.cur_is_a;

        if !project_next {
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.whir_fold_f128_pipe);
                pass.set_bind_group(0, &f_bg, &[]);
                pass.dispatch_workgroups((out_len as u32).div_ceil(1024), pairs_live as u32, 1);
            }
            self.queue.submit(Some(enc.finish()));
            return None;
        }

        let next_pairs = pairs_live.div_ceil(2);
        let n_chunks = (st.lane_block / 128).max(1);
        let n_wg_c = n_chunks.min(if next_pairs <= 2 { 256 } else if next_pairs <= 4 { 128 } else if next_pairs <= 7 { 64 } else { 32 }).max(1);
        let p_params: [u32; 20] = [
            st.lane_block as u32,
            st.lane_stride as u32,
            pairs_live as u32,
            out_len as u32,
            st.n_pts as u32,
            st.n_terms as u32,
            n_wg_c as u32,
            next_pairs as u32,
            0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0,
        ];
        self.queue.write_buffer(&st.params_buf, 0, bytemuck::cast_slice(&p_params));
        let p_rs_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("whir_pk_rs_bg"),
            layout: &self.whir_proj_f128_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: st.params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: st.xmul_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dst.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: st.k_rs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: st.partials_buf.as_entire_binding() },
            ],
        });
        let p_pts_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("whir_pk_pts_bg"),
            layout: &self.whir_proj_f128_pts_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: st.params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: st.xmul_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dst.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: st.k_pt0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: st.k_pt1_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: st.partials_buf.as_entire_binding() },
            ],
        });

        let total = next_pairs * st.n_terms;
        let out_bytes = (total * 16) as u64;
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.whir_fold_f128_pipe);
            pass.set_bind_group(0, &f_bg, &[]);
            pass.dispatch_workgroups((out_len as u32).div_ceil(1024), pairs_live as u32, 1);

            pass.set_pipeline(&self.whir_proj_f128_pipe);
            pass.set_bind_group(0, &p_rs_bg, &[]);
            pass.dispatch_workgroups((next_pairs as u32).div_ceil(2), n_wg_c as u32, 1);

            pass.set_pipeline(&self.whir_proj_f128_pts_pipe);
            pass.set_bind_group(0, &p_pts_bg, &[]);
            pass.dispatch_workgroups(next_pairs as u32, n_wg_c as u32, 1);

            pass.set_pipeline(&self.whir_reduce_proj_pipe);
            pass.set_bind_group(0, &st.reduce_bg, &[]);
            pass.dispatch_workgroups((total as u32).div_ceil(256), 1, 1);
        }
        enc.copy_buffer_to_buffer(&st.final_out_buf, 0, &st.proj_rb_buf, 0, out_bytes);
        self.queue.submit(Some(enc.finish()));

        let slice = st.proj_rb_buf.slice(0..out_bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let mut res = Vec::with_capacity(next_pairs);
        {
            let mapped = slice.get_mapped_range().unwrap();
            let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
            for m in 0..next_pairs {
                res.push(
                    raw[m * st.n_terms..(m + 1) * st.n_terms]
                        .iter()
                        .map(|&r| F128::from_u32x4(r))
                        .collect(),
                );
            }
        }
        st.proj_rb_buf.unmap();
        Some(res)
    }

    /// Lift `a_rows[0]` onto `w[0..lane_block]` on GPU AND read back BOTH `p` (`lane_block + initial_k`)
    /// and `w` (`lane_block`) in ONE single submit, while returning `p_buf` still resident in VRAM for GPU L1 Commit!
    pub fn whir_l0_lift_and_readback(
        &self,
        st: GpuWhirL0State,
        final_p_len: usize,
        a0: &[F128],
    ) -> (Arc<wgpu::Buffer>, Vec<F128>, Vec<F128>) {
        let mut m4ri_lut = vec![[0u32; 4]; 16 * 256];
        let rs_weights = &a0[st.n_pts..st.n_pts + 128];
        for byte_i in 0..16 {
            let base = byte_i * 256;
            for b in 0..8 {
                let w = rs_weights[byte_i * 8 + b].to_u32x4();
                let step = 1usize << b;
                for m in 0..step {
                    let prev = m4ri_lut[base + m];
                    m4ri_lut[base + m + step] = [
                        prev[0] ^ w[0],
                        prev[1] ^ w[1],
                        prev[2] ^ w[2],
                        prev[3] ^ w[3],
                    ];
                }
            }
        }
        let lut_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("whir_lift_lut"),
            contents: bytemuck::cast_slice(&m4ri_lut),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let a0_0 = a0[0].to_u32x4();
        let a0_1 = if st.n_pts > 1 { a0[1].to_u32x4() } else { [0; 4] };
        let l_params: [u32; 20] = [
            st.lane_block as u32,
            st.lane_stride as u32,
            0,
            0,
            st.n_pts as u32,
            st.n_terms as u32,
            0,
            0,
            a0_0[0], a0_0[1], a0_0[2], a0_0[3],
            a0_1[0], a0_1[1], a0_1[2], a0_1[3],
            0, 0, 0, 0,
        ];
        self.queue.write_buffer(&st.params_buf, 0, bytemuck::cast_slice(&l_params));

        let (p_buf, w_buf) = if st.cur_is_a {
            (st.lanes_a, st.lanes_b)
        } else {
            (st.lanes_b, st.lanes_a)
        };
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("whir_lift_bg"),
            layout: &self.whir_lift_w_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: st.params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: lut_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: w_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: st.k_pt0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: st.k_pt1_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: st.k_rs_buf.as_entire_binding() },
            ],
        });

        let p_bytes = (final_p_len * 16) as u64;
        let w_bytes = (st.lane_block * 16) as u64;
        let rb_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("whir_pw_rb"),
            size: p_bytes + w_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.whir_lift_w_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((st.lane_block as u32).div_ceil(256), 1, 1);
        }
        enc.copy_buffer_to_buffer(&p_buf, 0, &rb_buf, 0, p_bytes);
        enc.copy_buffer_to_buffer(&w_buf, 0, &rb_buf, p_bytes, w_bytes);
        self.queue.submit(Some(enc.finish()));

        let slice = rb_buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let (p_vec, w_vec) = {
            let mapped = slice.get_mapped_range().unwrap();
            let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
            let p_vec: Vec<F128> = raw[..final_p_len].iter().map(|&r| F128::from_u32x4(r)).collect();
            let w_vec: Vec<F128> = raw[final_p_len..final_p_len + st.lane_block]
                .iter()
                .map(|&r| F128::from_u32x4(r))
                .collect();
            (p_vec, w_vec)
        };
        rb_buf.unmap();
        (p_buf, p_vec, w_vec)
    }

    /// Lift `a_rows[0]` onto `w_buf` in VRAM AND read back ONLY `p_high` (`final_p_len - lane_block` F128s = 96 B!),
    /// keeping BOTH `p_buf` and `w_buf` resident in VRAM for GPU L1 Commit + GPU L0 OOD + GPU L1 Dense Fold!
    pub fn whir_l0_lift_resident(
        &self,
        st: GpuWhirL0State,
        final_p_len: usize,
        a0: &[F128],
    ) -> (GpuWhirDenseState, Vec<F128>) {
        let mut m4ri_lut = vec![[0u32; 4]; 16 * 256];
        let rs_weights = &a0[st.n_pts..st.n_pts + 128];
        for byte_i in 0..16 {
            let base = byte_i * 256;
            for b in 0..8 {
                let w = rs_weights[byte_i * 8 + b].to_u32x4();
                let step = 1usize << b;
                for m in 0..step {
                    let prev = m4ri_lut[base + m];
                    m4ri_lut[base + m + step] = [
                        prev[0] ^ w[0],
                        prev[1] ^ w[1],
                        prev[2] ^ w[2],
                        prev[3] ^ w[3],
                    ];
                }
            }
        }
        let lut_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("whir_lift_lut"),
            contents: bytemuck::cast_slice(&m4ri_lut),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let a0_0 = a0[0].to_u32x4();
        let a0_1 = if st.n_pts > 1 { a0[1].to_u32x4() } else { [0; 4] };
        let l_params: [u32; 20] = [
            st.lane_block as u32,
            st.lane_stride as u32,
            0,
            0,
            st.n_pts as u32,
            st.n_terms as u32,
            0,
            0,
            a0_0[0], a0_0[1], a0_0[2], a0_0[3],
            a0_1[0], a0_1[1], a0_1[2], a0_1[3],
            0, 0, 0, 0,
        ];
        self.queue.write_buffer(&st.params_buf, 0, bytemuck::cast_slice(&l_params));

        let (p_buf, w_buf) = if st.cur_is_a {
            (st.lanes_a, st.lanes_b)
        } else {
            (st.lanes_b, st.lanes_a)
        };
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("whir_lift_res_bg"),
            layout: &self.whir_lift_w_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: st.params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: lut_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: w_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: st.k_pt0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: st.k_pt1_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: st.k_rs_buf.as_entire_binding() },
            ],
        });

        let n_high = final_p_len - st.lane_block;
        let high_bytes = (n_high.max(1) * 16) as u64;
        let rb_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("whir_phigh_rb"),
            size: high_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.whir_lift_w_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((st.lane_block as u32).div_ceil(256), 1, 1);
        }
        if n_high > 0 {
            enc.copy_buffer_to_buffer(&p_buf, (st.lane_block * 16) as u64, &rb_buf, 0, (n_high * 16) as u64);
        }
        self.queue.submit(Some(enc.finish()));

        let slice = rb_buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let p_high: Vec<F128> = if n_high > 0 {
            let mapped = slice.get_mapped_range().unwrap();
            let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
            raw[..n_high].iter().map(|&r| F128::from_u32x4(r)).collect()
        } else {
            Vec::new()
        };
        rb_buf.unmap();

        let table_rb = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("whir_dense_tbl_rb"),
            size: (256 * 4 * 16) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let dense_st = GpuWhirDenseState {
            n_elems: st.lane_block,
            xmul_buf: st.xmul_buf,
            f_a: p_buf,
            f_b: st.f_alt,
            w_a: w_buf,
            w_b: st.w_alt,
            params_buf: st.params_buf,
            partials_buf: st.partials_buf,
            table_rb,
            cur_is_a: true,
        };
        (dense_st, p_high)
    }

    /// Build `eq_ood` in VRAM and evaluate `y = dot(p_buf[0..n], eq_ood)` in ONE submit (`~0.3 ms`!).
    pub fn whir_ood_dot_gpu(
        &self,
        ds: &GpuWhirDenseState,
        point: &[F128],
    ) -> (wgpu::Buffer, F128) {
        let eq_buf = self.build_eq_f128_buf(point, "whir_l0_eq_ood");
        let n_wg = (ds.n_elems.div_ceil(128)).min(256).max(1);
        let params: [u32; 20] = [
            ds.n_elems as u32, 0, 0, 0, 0, 0, n_wg as u32, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0,
        ];
        self.queue.write_buffer(&ds.params_buf, 0, bytemuck::cast_slice(&params));
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("whir_dot_bg"),
            layout: &self.whir_dot_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ds.params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ds.f_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: eq_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: ds.partials_buf.as_entire_binding() },
            ],
        });
        let out_bytes = (n_wg * 16) as u64;
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.whir_dot_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(n_wg as u32, 1, 1);
        }
        enc.copy_buffer_to_buffer(&ds.partials_buf, 0, &ds.table_rb, 0, out_bytes);
        self.queue.submit(Some(enc.finish()));

        let slice = ds.table_rb.slice(0..out_bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let mut y = F128::ZERO;
        {
            let mapped = slice.get_mapped_range().unwrap();
            let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
            for r in raw {
                y += F128::from_u32x4(*r);
            }
        }
        ds.table_rb.unmap();
        (eq_buf, y)
    }

    /// Glue `w_a += lambda * eq_buf + lambda^2 * basis_buf` (BOTH already in VRAM!) AND immediately
    /// compute Round-0 `dense_table` in ONE submit!
    pub fn whir_glue_buf_and_dense_table0_gpu(
        &self,
        ds: &GpuWhirDenseState,
        eq_buf: &wgpu::Buffer,
        basis_buf: &wgpu::Buffer,
        lambda: F128,
        stride: usize,
    ) -> [F128; 4] {
        let lam1 = lambda.to_u32x4();
        let lam2 = (lambda * lambda).to_u32x4();
        let g_params: [u32; 20] = [
            ds.n_elems as u32, 0, 0, 0, 0, 0, 0, 0,
            lam1[0], lam1[1], lam1[2], lam1[3],
            lam2[0], lam2[1], lam2[2], lam2[3],
            0, 0, 0, 0,
        ];
        let g_params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("whir_glue_p"),
            contents: bytemuck::cast_slice(&g_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let g_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("whir_glue_bg"),
            layout: &self.whir_glue_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: g_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: ds.w_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: eq_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: basis_buf.as_entire_binding() },
            ],
        });

        let pairs = stride / 2;
        let low = ds.n_elems / stride;
        let n_cols = low;
        let total = low * pairs;
        let n_wg = (total.div_ceil(128)).min(256).max(1);
        let t_params: [u32; 20] = [
            ds.n_elems as u32, 0, 0, n_cols as u32, 0, 0, n_wg as u32, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
            stride as u32, low as u32, pairs.trailing_zeros(), 0,
        ];
        self.queue.write_buffer(&ds.params_buf, 0, bytemuck::cast_slice(&t_params));
        let t_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("whir_dt0_bg"),
            layout: &self.whir_dense_table_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ds.params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ds.xmul_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ds.f_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: ds.w_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: ds.partials_buf.as_entire_binding() },
            ],
        });

        let out_bytes = (n_wg * 4 * 16) as u64;
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.whir_glue_pipe);
            pass.set_bind_group(0, &g_bg, &[]);
            pass.dispatch_workgroups((ds.n_elems as u32).div_ceil(256), 1, 1);

            pass.set_pipeline(&self.whir_dense_table_pipe);
            pass.set_bind_group(0, &t_bg, &[]);
            pass.dispatch_workgroups(n_wg as u32, 1, 1);
        }
        enc.copy_buffer_to_buffer(&ds.partials_buf, 0, &ds.table_rb, 0, out_bytes);
        self.queue.submit(Some(enc.finish()));

        let slice = ds.table_rb.slice(0..out_bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let mut tbl = [F128::ZERO; 4];
        {
            let mapped = slice.get_mapped_range().unwrap();
            let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
            for w in 0..n_wg {
                for k in 0..4 {
                    tbl[k] += F128::from_u32x4(raw[w * 4 + k]);
                }
            }
        }
        ds.table_rb.unmap();
        tbl
    }

    /// Cached-twiddle `induce_basis_gpu_buf` — avoids rebuilding `AdditiveNttF64::standard(k)` on CPU!
    pub fn induce_basis_gpu_buf_k(
        &self,
        log_msg_cols: usize,
        log_inv_rate: usize,
        queries: &[usize],
        weights: &[F128],
    ) -> wgpu::Buffer {
        self.induce_basis_gpu_buf_inner(None, log_msg_cols, log_inv_rate, queries, weights)
    }

    /// Compute WHIR `induce_basis_via_ntt` directly in VRAM via transposed Binary Additive NTT (`ntt.wgsl`),
    /// returning the `msg_cols`-element `F128` basis buffer still in VRAM (`~1.5 ms` vs `25 ms` CPU)!
    pub fn induce_basis_gpu_buf(
        &self,
        ntt: &AdditiveNttF64,
        log_msg_cols: usize,
        log_inv_rate: usize,
        queries: &[usize],
        weights: &[F128],
    ) -> wgpu::Buffer {
        assert_eq!(ntt.log_domain_size(), log_msg_cols + log_inv_rate);
        self.induce_basis_gpu_buf_inner(Some(ntt), log_msg_cols, log_inv_rate, queries, weights)
    }

    fn induce_basis_gpu_buf_inner(
        &self,
        ntt_opt: Option<&AdditiveNttF64>,
        log_msg_cols: usize,
        log_inv_rate: usize,
        queries: &[usize],
        weights: &[F128],
    ) -> wgpu::Buffer {
        let k_code = log_msg_cols + log_inv_rate;
        let block_len = 1usize << k_code;
        let msg_cols = 1usize << log_msg_cols;
        let n_cosets = 1usize << log_inv_rate;

        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("induce_basis_buf"),
            size: (block_len * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        // Deduplicate & accumulate `data[q] ^= w` for the ~30 queries on CPU, then scatter directly into zeroed VRAM!
        let mut pairs: Vec<(usize, F128)> = queries.iter().copied().zip(weights.iter().copied()).collect();
        pairs.sort_unstable_by_key(|&(q, _)| q);
        let mut merged: Vec<(usize, F128)> = Vec::with_capacity(pairs.len());
        for (q, w) in pairs {
            if let Some(last) = merged.last_mut()
                && last.0 == q
            {
                last.1 += w;
            } else {
                merged.push((q, w));
            }
        }

        // First clear buffer to zero on GPU, then write the ~30 non-zero query positions!
        let mut enc0 = self.device.create_command_encoder(&Default::default());
        enc0.clear_buffer(&buf, 0, None);
        self.queue.submit(Some(enc0.finish()));
        for (q, w) in &merged {
            let raw = w.to_u32x4();
            self.queue.write_buffer(&buf, (*q as u64) * 16, bytemuck::cast_slice(&raw));
        }

        let tw_buf = self.get_or_upload_ntt_tw(k_code, ntt_opt);

        // Reverse sweeps from `k_code` down to `log_inv_rate`, `d <= 7` per sweep!
        let mut stage_bgs = Vec::new();
        let mut cur_hi = k_code;
        while cur_hi > log_inv_rate {
            let d = (cur_hi - log_inv_rate).min(7);
            let layer_start = cur_hi - d;
            let n_groups = 1u32 << (k_code - d);
            let g_per_wg = 128u32 >> d;
            let wg_total = n_groups.div_ceil(g_per_wg);
            let n_params = [
                k_code as u32,
                layer_start as u32,
                d as u32,
                2u32,
                n_groups,
                1u32,
                0u32,
                0u32,
            ];
            let p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("induce_stage_p"),
                contents: bytemuck::cast_slice(&n_params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("induce_stage_bg"),
                layout: &self.ntt_transpose_f128_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: tw_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: buf.as_entire_binding() },
                ],
            });
            let (wg_x, wg_z) = if wg_total > 32768 {
                (wg_total / 2, 2u32)
            } else {
                (wg_total, 1u32)
            };
            stage_bgs.push((bg, wg_x, wg_z));
            cur_hi = layer_start;
        }

        let fold_params = [(msg_cols * 2) as u32, 0u32, 0u32, n_cosets as u32];
        let fold_p_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("induce_fold_p"),
            contents: bytemuck::cast_slice(&fold_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let fold_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("induce_fold_bg"),
            layout: &self.ntt_coset_fold_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: fold_p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: buf.as_entire_binding() },
            ],
        });

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.ntt_transpose_f128_pipe);
            for (bg, wg_x, wg_z) in &stage_bgs {
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(*wg_x, 1, *wg_z);
            }
            pass.set_pipeline(&self.ntt_coset_fold_pipe);
            pass.set_bind_group(0, &fold_bg, &[]);
            pass.dispatch_workgroups(((msg_cols * 2) as u32).div_ceil(256), 1, 1);
        }
        self.queue.submit(Some(enc.finish()));
        buf
    }

    /// Fused `dense_fold` + either next `dense_table` (if `has_next`) OR final `(f, w)` readback (only 512 KiB!)
    pub fn whir_dense_fold_step_gpu(
        &self,
        ds: &mut GpuWhirDenseState,
        n_cols: usize,
        low: usize,
        stride: usize,
        alpha: F128,
        beta: F128,
        has_next: bool,
    ) -> (Option<[F128; 4]>, Option<(Vec<F128>, Vec<F128>)>) {
        let pairs = stride / 2;
        let total_f = (n_cols + 1) * pairs;
        let a = alpha.to_u32x4();
        let b = beta.to_u32x4();
        let f_params: [u32; 20] = [
            ds.n_elems as u32, 0, 0, n_cols as u32, 0, 0, 0, 0,
            a[0], a[1], a[2], a[3],
            b[0], b[1], b[2], b[3],
            stride as u32, low as u32, pairs.trailing_zeros(), 0,
        ];
        let f_params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("whir_df_p"),
            contents: bytemuck::cast_slice(&f_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let (f_src, f_dst, w_src, w_dst) = if ds.cur_is_a {
            (&ds.f_a, &ds.f_b, &ds.w_a, &ds.w_b)
        } else {
            (&ds.f_b, &ds.f_a, &ds.w_b, &ds.w_a)
        };
        let f_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("whir_df_bg"),
            layout: &self.whir_dense_fold_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: f_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ds.xmul_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: f_src.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: f_dst.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: w_src.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: w_dst.as_entire_binding() },
            ],
        });
        ds.cur_is_a = !ds.cur_is_a;

        if has_next {
            let next_stride = pairs;
            let next_pairs = next_stride / 2;
            let next_cols = n_cols + 1;
            let total_t = low * next_pairs;
            let n_wg = (total_t.div_ceil(128)).min(256).max(1);
            let t_params: [u32; 20] = [
                ds.n_elems as u32, 0, 0, next_cols as u32, 0, 0, n_wg as u32, 0,
                0, 0, 0, 0, 0, 0, 0, 0,
                next_stride as u32, low as u32, next_pairs.trailing_zeros(), 0,
            ];
            self.queue.write_buffer(&ds.params_buf, 0, bytemuck::cast_slice(&t_params));
            let t_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("whir_dt_bg"),
                layout: &self.whir_dense_table_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: ds.params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: ds.xmul_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: f_dst.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: w_dst.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: ds.partials_buf.as_entire_binding() },
                ],
            });
            let out_bytes = (n_wg * 4 * 16) as u64;
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.whir_dense_fold_pipe);
                pass.set_bind_group(0, &f_bg, &[]);
                pass.dispatch_workgroups((total_f as u32).div_ceil(256), 1, 1);

                pass.set_pipeline(&self.whir_dense_table_pipe);
                pass.set_bind_group(0, &t_bg, &[]);
                pass.dispatch_workgroups(n_wg as u32, 1, 1);
            }
            enc.copy_buffer_to_buffer(&ds.partials_buf, 0, &ds.table_rb, 0, out_bytes);
            self.queue.submit(Some(enc.finish()));

            let slice = ds.table_rb.slice(0..out_bytes);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            let mut tbl = [F128::ZERO; 4];
            {
                let mapped = slice.get_mapped_range().unwrap();
                let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
                for w in 0..n_wg {
                    for k in 0..4 {
                        tbl[k] += F128::from_u32x4(raw[w * 4 + k]);
                    }
                }
            }
            ds.table_rb.unmap();
            (Some(tbl), None)
        } else {
            let f_len = total_f;
            let w_len = low * pairs;
            let f_bytes = (f_len * 16) as u64;
            let w_bytes = (w_len * 16) as u64;
            let rb = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("whir_dense_fin_rb"),
                size: f_bytes + w_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.whir_dense_fold_pipe);
                pass.set_bind_group(0, &f_bg, &[]);
                pass.dispatch_workgroups((total_f as u32).div_ceil(256), 1, 1);
            }
            enc.copy_buffer_to_buffer(f_dst, 0, &rb, 0, f_bytes);
            enc.copy_buffer_to_buffer(w_dst, 0, &rb, f_bytes, w_bytes);
            self.queue.submit(Some(enc.finish()));

            let slice = rb.slice(..);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            let (f_vec, w_vec) = {
                let mapped = slice.get_mapped_range().unwrap();
                let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
                let fv: Vec<F128> = raw[..f_len].iter().map(|&r| F128::from_u32x4(r)).collect();
                let wv: Vec<F128> = raw[f_len..f_len + w_len].iter().map(|&r| F128::from_u32x4(r)).collect();
                (fv, wv)
            };
            rb.unmap();
            (None, Some((f_vec, w_vec)))
        }
    }
}

/// VRAM-resident state for Level-0 OOD/Glue + Level-1 Dense Affine Fold (`whir_l0.wgsl`).
pub struct GpuWhirDenseState {
    pub n_elems: usize,
    xmul_buf: wgpu::Buffer,
    pub f_a: Arc<wgpu::Buffer>,
    f_b: Arc<wgpu::Buffer>,
    w_a: Arc<wgpu::Buffer>,
    w_b: Arc<wgpu::Buffer>,
    params_buf: wgpu::Buffer,
    partials_buf: Arc<wgpu::Buffer>,
    table_rb: wgpu::Buffer,
    cur_is_a: bool,
}

/// VRAM-resident state for WHIR Level-0 Factored Affine Fold (`whir_l0.wgsl`).
pub struct GpuWhirL0State {
    pub lane_block: usize,
    pub lane_stride: usize,
    pub n_live_lanes: usize,
    pub n_pts: usize,
    pub n_terms: usize,
    xmul_buf: wgpu::Buffer,
    k_pt0_buf: Arc<wgpu::Buffer>,
    k_pt1_buf: Arc<wgpu::Buffer>,
    k_rs_buf: Arc<wgpu::Buffer>,
    lanes_a: Arc<wgpu::Buffer>,
    lanes_b: Arc<wgpu::Buffer>,
    f_alt: Arc<wgpu::Buffer>,
    w_alt: Arc<wgpu::Buffer>,
    params_buf: wgpu::Buffer,
    partials_buf: Arc<wgpu::Buffer>,
    final_out_buf: wgpu::Buffer,
    proj_rb_buf: wgpu::Buffer,
    reduce_bg: wgpu::BindGroup,
    cur_is_a: bool,
}
