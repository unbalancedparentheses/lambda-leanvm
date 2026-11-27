#![allow(dead_code)]
//! Portable `wgpu` GPU driver for `leanVM`'s `Layer::pack_products`.

use std::time::Instant;
use wgpu::util::DeviceExt;

use crate::field::F128;
use crate::rmfe::{BITS, BLOCK_LEN, PACKS, PAYLOAD_BITS, PRODUCT_BITS, RMFE};

#[derive(Clone, Copy, Debug)]
pub enum KernelVariant {
    V2DualBlock,
    V4DualSoa64,
    V6QuadByteSoa64,
    V7LdsRmfeSoa64,
}

impl KernelVariant {
    pub fn label(self) -> &'static str {
        match self {
            Self::V2DualBlock     => "v2 (2-blk clmul24 SoA32)",
            Self::V4DualSoa64     => "v4 (2-blk clmul24 SoA64)",
            Self::V6QuadByteSoa64 => "v6 (4B-read SoA64 L0hot)",
            Self::V7LdsRmfeSoa64  => "v7 (4B-read LDS-RMFE   )",
        }
    }
}

pub struct GpuProver {
    pub adapter_name: String,
    pub backend: String,
    pub max_workgroup_storage: u32,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipe_v2: wgpu::ComputePipeline,
    pipe_v4: wgpu::ComputePipeline,
    pipe_v6: wgpu::ComputePipeline,
    pipe_v7: wgpu::ComputePipeline,
    reduce_pipe: wgpu::ComputePipeline,
    rmfe_buf: wgpu::Buffer,
}

pub struct GpuTimings {
    pub lut_build_ms: f64,
    pub upload_ms: f64,
    pub kernel_ms: f64,
    pub readback_ms: f64,
}

/// Precompute the 819.2 KB M4RI-8 global LUT (`200` chunks x `256` entries x `F128`) on CPU (< 0.05 ms).
pub fn build_global_m4ri8_lut(claim_weights: &[F128; BITS]) -> Vec<[u32; 4]> {
    let mut lut = vec![[0u32; 4]; 200 * 256];
    for chunk in 0..200 {
        let base = chunk * 256;
        for b in 0..8 {
            let w = claim_weights[chunk * 8 + b].to_u32x4();
            let step = 1usize << b;
            for m in 0..step {
                let prev = lut[base + m];
                lut[base + m + step] = [
                    prev[0] ^ w[0],
                    prev[1] ^ w[1],
                    prev[2] ^ w[2],
                    prev[3] ^ w[3],
                ];
            }
        }
    }
    lut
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
    assert_eq!(tbl.len(), 1536);
    tbl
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

impl GpuProver {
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
        let max_workgroup_storage = limits.max_compute_workgroup_storage_size;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("leanvm-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                ..Default::default()
            })
            .await
            .expect("Failed to create wgpu device");

        let pipe_v2 = make_pipe(&device, "pack_products_v2", include_str!("pack_products_v2.wgsl"));
        let pipe_v4 = make_pipe(&device, "pack_products_v4", include_str!("pack_products_v4.wgsl"));
        let pipe_v6 = make_pipe(&device, "pack_products_v6", include_str!("pack_products_v6.wgsl"));
        let pipe_v7 = make_pipe(&device, "pack_products_v7", include_str!("pack_products_v7.wgsl"));
        let reduce_pipe = make_pipe(&device, "reduce_partials", include_str!("reduce_partials.wgsl"));

        let rmfe_tbl = build_rmfe_table_u32();
        let rmfe_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rmfe_tables"),
            contents: bytemuck::cast_slice(&rmfe_tbl),
            usage: wgpu::BufferUsages::STORAGE,
        });

        Self {
            adapter_name: info.name,
            backend: format!("{:?}", info.backend),
            max_workgroup_storage,
            device,
            queue,
            pipe_v2,
            pipe_v4,
            pipe_v6,
            pipe_v7,
            reduce_pipe,
            rmfe_buf,
        }
    }

    pub fn pack_products(
        &self,
        variant: KernelVariant,
        blocks: &[u64],
        n_tasks: usize,
        claim_weights: &[F128; BITS],
        task_weights: &[F128],
        max_wg: u32,
        bench_iters: usize,
    ) -> ([[F128; PRODUCT_BITS]; PACKS], GpuTimings) {
        assert_eq!(blocks.len(), n_tasks * BLOCK_LEN);
        assert_eq!(task_weights.len(), n_tasks);

        let (pipe, partials_mult) = match variant {
            KernelVariant::V2DualBlock => (&self.pipe_v2, 1usize),
            KernelVariant::V4DualSoa64 => (&self.pipe_v4, 1usize),
            KernelVariant::V6QuadByteSoa64 => (&self.pipe_v6, 2usize),
            KernelVariant::V7LdsRmfeSoa64 => (&self.pipe_v7, 2usize),
        };

        let t_lut = Instant::now();
        let global_lut = build_global_m4ri8_lut(claim_weights);
        let tw_u32: Vec<[u32; 4]> = task_weights.iter().map(|w| w.to_u32x4()).collect();
        let lut_build_ms = t_lut.elapsed().as_secs_f64() * 1e3;

        let work_items = (n_tasks as u32).div_ceil(2);
        let n_wg = work_items.min(max_wg).max(1);
        let params = [n_tasks as u32, n_wg, 0u32, 0u32];
        let reduce_params = [n_tasks as u32, n_wg * (partials_mult as u32), 0u32, 0u32];

        let t_up = Instant::now();
        let params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let reduce_params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("reduce_params"),
            contents: bytemuck::cast_slice(&reduce_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let blocks_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("blocks"),
            contents: bytemuck::cast_slice(blocks),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let lut_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("global_lut"),
            contents: bytemuck::cast_slice(&global_lut),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let tw_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("task_weights"),
            contents: bytemuck::cast_slice(&tw_u32),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let partials_size = (n_wg as usize * partials_mult * PAYLOAD_BITS * 16) as u64;
        let partials_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("partials"),
            size: partials_size,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let out_size = (PAYLOAD_BITS * 16) as u64;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("output"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let upload_ms = t_up.elapsed().as_secs_f64() * 1e3;

        let pack_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pack_bg"),
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: blocks_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: lut_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: tw_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.rmfe_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: partials_buf.as_entire_binding() },
            ],
        });

        let reduce_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("reduce_bg"),
            layout: &self.reduce_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: reduce_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: partials_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: out_buf.as_entire_binding() },
            ],
        });

        let total_runs = if bench_iters > 1 { bench_iters + 1 } else { 1 };
        let mut best_kernel_ms = f64::INFINITY;
        for run in 0..total_runs {
            let t0 = Instant::now();
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &pack_bg, &[]);
                pass.dispatch_workgroups(n_wg, 1, 1);

                pass.set_pipeline(&self.reduce_pipe);
                pass.set_bind_group(0, &reduce_bg, &[]);
                pass.dispatch_workgroups((PAYLOAD_BITS as u32).div_ceil(256), 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if (total_runs == 1 || run > 0) && ms < best_kernel_ms {
                best_kernel_ms = ms;
            }
        }

        let t_rb = Instant::now();
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&out_buf, 0, &readback_buf, 0, out_size);
        self.queue.submit(Some(enc.finish()));
        let slice = readback_buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let result = {
            let mapped = slice.get_mapped_range().unwrap();
            let raw: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
            let mut res = [[F128::ZERO; PRODUCT_BITS]; PACKS];
            for q in 0..PACKS {
                for c in 0..PRODUCT_BITS {
                    res[q][c] = F128::from_u32x4(raw[q * 48 + c]);
                }
                assert_eq!(raw[q * 48 + 47], [0, 0, 0, 0], "bit 47 must be zero for pack {q}");
            }
            res
        };
        readback_buf.unmap();
        let readback_ms = t_rb.elapsed().as_secs_f64() * 1e3;

        (
            result,
            GpuTimings {
                lut_build_ms,
                upload_ms,
                kernel_ms: best_kernel_ms,
                readback_ms,
            },
        )
    }
}
