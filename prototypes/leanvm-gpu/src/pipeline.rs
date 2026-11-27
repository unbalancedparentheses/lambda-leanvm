//! End-to-end VRAM-resident portable `wgpu` pipeline for EF `leanVM` `keccak_gkr`:
//!   1. `Witness::generate` (`witness.wgsl`) -> 3 VRAM slabs (rounds 0..=8, 9..=16, 17..=24)
//!   2. `Layer::pack_products` (`pack_products_v4_resident.wgsl`) reading directly from VRAM slabs
//!   3. `Layer::table` (`table_maps.wgsl`) reading directly from VRAM slabs -> VRAM `table_a`
//!   4. `Round::fold` (`round_fold.wgsl`) ping-ponging `table_a` <-> `table_b` in VRAM down to 1 row

use std::num::NonZeroU64;
use std::time::Instant;
use wgpu::util::DeviceExt;

use crate::field::{F128, eq_table};
use crate::gpu::build_global_m4ri8_lut;
use crate::power::{
    GROUP, PowerField, ROW_U64, build_power_mul_m4ri8_lut, build_table_m4ri8_lut,
};
use crate::rmfe::{BITS, BLOCK, BLOCK_LEN, PACKS, PAYLOAD_BITS, PRODUCT_BITS, RMFE};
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
    table_pipe: wgpu::ComputePipeline,
    fold_pipe: wgpu::ComputePipeline,
    rmfe_buf: wgpu::Buffer,
}

fn make_pipe(device: &wgpu::Device, label: &str, src: &str) -> wgpu::ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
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
        let table_pipe = make_pipe(&device, "table_maps", include_str!("table_maps.wgsl"));
        let fold_pipe = make_pipe(&device, "round_fold", include_str!("round_fold.wgsl"));

        let rmfe_tbl = build_rmfe_table_u32();
        let rmfe_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rmfe_tables"),
            contents: bytemuck::cast_slice(&rmfe_tbl),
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
            table_pipe,
            fold_pipe,
            rmfe_buf,
        }
    }

    /// Generate all 25 bit-sliced Keccak rounds directly in VRAM (`witness.wgsl`).
    /// Returns `(GpuWitness, input_upload_ms, best_kernel_ms)`.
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

    /// Read back a single block `(round, g)` (`BLOCK_LEN` u64s = 100 KiB) from VRAM for verification.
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
        rounds: &[usize], // 1 round (depth=24) or 2 rounds (depth=12)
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

        let seg0 = witness.round_binding(rounds[0]);
        let seg1 = witness.round_binding(*rounds.last().unwrap());

        let pack_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pack_res_bg"),
            layout: &self.pack_res_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: seg0 },
                wgpu::BindGroupEntry { binding: 2, resource: seg1 },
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

    /// Build `Layer::table` (`table_maps.wgsl`) directly in VRAM from resident witness round slices.
    /// Returns `(table_buf, n_rows, lut_ms, best_kernel_ms)`.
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

        let seg0 = witness.round_binding(rounds[0]);
        let seg1 = witness.round_binding(*rounds.last().unwrap());

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("table_bg"),
            layout: &self.table_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: seg0 },
                wgpu::BindGroupEntry { binding: 2, resource: seg1 },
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

    /// Read back a single table row (`ROW_U64 = 3,200` u64s = 25.6 KiB) from VRAM for verification.
    pub fn readback_table_row(&self, table_buf: &wgpu::Buffer, row: usize) -> Vec<u64> {
        let row_bytes = (ROW_U64 * 8) as u64;
        let offset = (row as u64) * row_bytes;
        let rb = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("table_row_rb"),
            size: row_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(table_buf, offset, &rb, 0, row_bytes);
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

    /// Execute one `Round::fold` step (`arity = 2` for 1-var fold, `arity = 4` for 2-var fold)
    /// directly in VRAM from `src_buf` -> `dst_buf`.
    /// Returns `(lut_ms, best_kernel_ms)`.
    pub fn fold_table_step(
        &self,
        src_buf: &wgpu::Buffer,
        dst_buf: &wgpu::Buffer,
        n_in_rows: usize,
        field: &PowerField,
        challenges: &[F128], // length 1 (arity=2) or 2 (arity=4)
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

    /// Allocate a ping-pong scratch table buffer of `n_rows` rows in VRAM.
    pub fn alloc_table_buf(&self, n_rows: usize) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("table_scratch"),
            size: (n_rows.max(1) * ROW_U64 * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }
}
