//! End-to-end VRAM-resident portable `wgpu` pipeline for EF `leanVM` `keccak_gkr` + PCS Commit:
//!   1. `Witness::generate` (`witness.wgsl`) -> 3 VRAM slabs (rounds 0..=8, 9..=16, 17..=24)
//!   2. `PCS::commit`: Binary Additive NTT (`ntt.wgsl`) + Keccak-256 Merkle Tree (`merkle.wgsl`)
//!   3. `Layer::pack_products` (`pack_products_v4_resident.wgsl`) reading directly from VRAM slabs
//!   4. `Layer::skip_sums` (`skip_sums.wgsl`) reading directly from VRAM slabs (65 ternary points)
//!   5. `Layer::table` (`table_maps.wgsl`) reading directly from VRAM slabs -> VRAM `table_a`
//!   6. `Round::quad_sums` (`round_quad.wgsl`) + `Round::fold` (`round_fold.wgsl`) ping-ponging in VRAM

use std::num::NonZeroU64;
use std::time::Instant;
use wgpu::util::DeviceExt;

use crate::field::{F128, eq_table};
use crate::gpu::build_global_m4ri8_lut;
use crate::pcs_cpu::{AdditiveNttF64, Hash, zero_prefix_state};
use crate::power::{
    Element, GROUP, PolyEval, PowerField, ROW_U64, build_power_mul_m4ri8_lut, build_table_m4ri8_lut,
};
use crate::rmfe::{BITS, BLOCK, BLOCK_LEN, PACKS, PAYLOAD_BITS, PRODUCT_BITS, RMFE};
use crate::skip_cpu::{MIXED, build_skip_mix_masks};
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
}

/// Per-layer constant GPU buffers reused across every `Round::quad_sums` pass of a GKR layer.
pub struct GpuQuadLayerConst {
    pub claim_weights_buf: wgpu::Buffer,
    pub const_f128_buf: wgpu::Buffer,
    pub poly_eval_s_buf: wgpu::Buffer,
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
    pack_res_pipe: wgpu::ComputePipeline,
    reduce_pipe: wgpu::ComputePipeline,
    skip_pipe: wgpu::ComputePipeline,
    skip_p64_pipe: wgpu::ComputePipeline,
    skip_reduce_pipe: wgpu::ComputePipeline,
    table_pipe: wgpu::ComputePipeline,
    quad_pipe: wgpu::ComputePipeline,
    fold_pipe: wgpu::ComputePipeline,
    ntt_transpose_pipe: wgpu::ComputePipeline,
    ntt_stage_pipe: wgpu::ComputePipeline,
    merkle_leaves_pipe: wgpu::ComputePipeline,
    merkle_level_pipe: wgpu::ComputePipeline,
    rmfe_buf: wgpu::Buffer,
    skip_mix_masks_buf: wgpu::Buffer,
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

        let witness_pipe = make_pipe(&device, "witness", include_str!("witness.wgsl"));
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
        let table_pipe = make_pipe(&device, "table_maps", include_str!("table_maps.wgsl"));
        let quad_pipe = make_pipe(&device, "round_quad", include_str!("round_quad.wgsl"));
        let fold_pipe = make_pipe(&device, "round_fold", include_str!("round_fold.wgsl"));

        let ntt_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ntt"),
            source: wgpu::ShaderSource::Wgsl(include_str!("ntt.wgsl").into()),
        });
        let ntt_transpose_pipe = make_pipe_entry(&device, "ntt_transpose", &ntt_shader, "transpose_replicate");
        let ntt_stage_pipe = make_pipe_entry(&device, "ntt_stage", &ntt_shader, "ntt_stage");

        let merkle_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("merkle"),
            source: wgpu::ShaderSource::Wgsl(include_str!("merkle.wgsl").into()),
        });
        let merkle_leaves_pipe = make_pipe_entry(&device, "merkle_leaves", &merkle_shader, "hash_leaves");
        let merkle_level_pipe = make_pipe_entry(&device, "merkle_level", &merkle_shader, "hash_level");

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

        Self {
            adapter_name: info.name,
            backend: format!("{:?}", info.backend),
            max_lds_bytes,
            max_storage_binding,
            max_buffer_size,
            device,
            queue,
            witness_pipe,
            pack_res_pipe,
            reduce_pipe,
            skip_pipe,
            skip_p64_pipe,
            skip_reduce_pipe,
            table_pipe,
            quad_pipe,
            fold_pipe,
            ntt_transpose_pipe,
            ntt_stage_pipe,
            merkle_leaves_pipe,
            merkle_level_pipe,
            rmfe_buf,
            skip_mix_masks_buf,
        }
    }

    pub fn upload_u64_buffer(&self, label: &str, data: &[u64]) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        })
    }

    pub fn readback_u64_slice(&self, buf: &wgpu::Buffer, offset_words: usize, len_words: usize) -> Vec<u64> {
        let bytes = (len_words * 8) as u64;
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
        let out = {
            let mapped = slice.get_mapped_range().unwrap();
            bytemuck::cast_slice::<u8, u64>(&mapped).to_vec()
        };
        rb.unmap();
        out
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
        let group_size = n_rows.min(4);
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

        let tw_flat = ntt.gpu_twiddle_tables();
        let tw_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ntt_tw_tables"),
            contents: bytemuck::cast_slice(&tw_flat),
            usage: wgpu::BufferUsages::STORAGE,
        });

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

        // Plan multi-layer 3-sweep LDS passes (D <= 7 -> 128 rows x 8 lanes; 20 layers = 7 + 7 + 6 = 3 passes!)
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
            let (wg_x, wg_z) = if wg_total > 32768 {
                (wg_total / 2, 2u32)
            } else {
                (wg_total, 1u32)
            };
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
}
