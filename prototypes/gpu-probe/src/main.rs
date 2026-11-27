use ash::vk;
use std::time::Instant;
use wgpu::util::DeviceExt;

const N_COLS: u32 = 1 << 19; // 524,288 columns => 107.37B GF(2) bit-MACs

/// Compute exact CPU oracle for selected columns of C = W[128 x 1600] * P[1600 x N] (mod 2).
/// `w_cols` holds 1600 columns of W, each as `[u32; 4]` (128 bits).
/// `p_soa` holds `p_soa[k_word * N + col]` (50 words per column).
fn cpu_oracle(w_cols: &[[u32; 4]], p_soa: &[u32], n_cols: usize, check_cols: &[usize]) -> Vec<[u32; 4]> {
    check_cols
        .iter()
        .map(|&col| {
            let mut acc = [0u32; 4];
            for kw in 0..50 {
                let word = p_soa[kw * n_cols + col];
                for b in 0..32 {
                    if (word >> b) & 1 != 0 {
                        let w = w_cols[kw * 32 + b];
                        acc[0] ^= w[0];
                        acc[1] ^= w[1];
                        acc[2] ^= w[2];
                        acc[3] ^= w[3];
                    }
                }
            }
            acc
        })
        .collect()
}

fn build_test_data(n_cols: usize) -> (Vec<[u32; 4]>, Vec<u8>, Vec<u32>) {
    // 1600 columns of W, each 128 bits ([u32; 4])
    let mut w_cols = vec![[0u32; 4]; 1600];
    for k in 0..1600 {
        for r in 0..4 {
            let seed = ((k as u32).wrapping_mul(0x85ebca6b) ^ (r as u32).wrapping_mul(0xc2b2ae35))
                .wrapping_add(0x27d4eb2d);
            w_cols[k][r] = seed ^ (seed >> 15);
        }
    }
    // Unpacked row-major uint8 W[128][1600] (0 or 1) for WMMA Matrix Cores
    let mut w_u8 = vec![0u8; 128 * 1600];
    for r in 0..128 {
        let word = r / 32;
        let bit = r % 32;
        for k in 0..1600 {
            w_u8[r * 1600 + k] = ((w_cols[k][word] >> bit) & 1) as u8;
        }
    }
    // Bit-packed SoA P[50][n_cols]
    let mut p_soa = vec![0u32; 50 * n_cols];
    for i in 0..p_soa.len() {
        let x = (i as u32).wrapping_mul(0x9e3779b9).wrapping_add(1);
        p_soa[i] = x ^ (x >> 16);
    }
    (w_cols, w_u8, p_soa)
}

async fn run_wgpu_m4ri_and_keccak(
    w_cols: &[[u32; 4]],
    p_soa: &[u32],
    check_cols: &[usize],
    oracle: &[[u32; 4]],
) {
    println!("=== 1. Portable Rust wgpu Benchmarks (AMD / NVIDIA / Metal) ===");
    let instance = wgpu::Instance::default();
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        })
        .await
        .expect("No GPU adapter found");

    let info = adapter.get_info();
    println!("  Adapter: {} ({:?}, backend: {:?})", info.name, info.device_type, info.backend);

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("zk-probe"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            ..Default::default()
        })
        .await
        .expect("Failed to create device");

    // --- A. Keccak-f[1600] x 2^20 ---
    let n_keccak: u32 = 1 << 20;
    let in_data: Vec<u32> = (0..(n_keccak as usize * 8))
        .map(|i| (i as u32).wrapping_mul(0x9e3779b9))
        .collect();
    let in_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("keccak_in"),
        contents: bytemuck::cast_slice(&in_data),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("keccak_out"),
        size: (in_data.len() * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let keccak_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("keccak_wgsl"),
        source: wgpu::ShaderSource::Wgsl(include_str!("keccak_fast.wgsl").into()),
    });
    let keccak_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("keccak_pipe"),
        layout: None,
        module: &keccak_shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let keccak_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("keccak_bg"),
        layout: &keccak_pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: in_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: out_buf.as_entire_binding() },
        ],
    });
    let mut best_keccak = f64::INFINITY;
    for run in 0..6 {
        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&keccak_pipe);
            pass.set_bind_group(0, &keccak_bg, &[]);
            pass.dispatch_workgroups(n_keccak / 64, 1, 1);
        }
        queue.submit(Some(enc.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        if run > 0 && ms < best_keccak {
            best_keccak = ms;
        }
    }
    println!(
        "  [Keccak-f[1600] x 2^20 UNROLLED (wgpu)] {:.2} ms  ({:.1}M perms/sec)",
        best_keccak,
        (n_keccak as f64) / (best_keccak * 1e-3) / 1e6
    );

    // Helper to run and verify a GF(2) GEMM shader
    let params = [N_COLS, 0u32, 0u32, 0u32];
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("params"),
        contents: bytemuck::cast_slice(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let w_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("w_cols"),
        contents: bytemuck::cast_slice(w_cols),
        usage: wgpu::BufferUsages::STORAGE,
    });
    // Precompute 819 KB global 8-bit M4RI LUT (takes <0.1 ms on CPU!)
    let mut global_lut = vec![[0u32; 4]; 200 * 256];
    for chunk in 0..200 {
        let base = chunk * 256;
        for b in 0..8 {
            let w = w_cols[chunk * 8 + b];
            let step = 1 << b;
            for m in 0..step {
                let prev = global_lut[base + m];
                global_lut[base + m + step] = [prev[0] ^ w[0], prev[1] ^ w[1], prev[2] ^ w[2], prev[3] ^ w[3]];
            }
        }
    }
    let glut_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("global_lut"),
        contents: bytemuck::cast_slice(&global_lut),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("p_soa"),
        contents: bytemuck::cast_slice(p_soa),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let c_size = (N_COLS as usize * 16) as u64;
    let c_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("c_mat"),
        size: c_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: c_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let variants: [(&str, &str, &wgpu::Buffer, u32); 3] = [
        ("GF(2) M4RI-8 AoS LDS (4 cols/thr)   ", include_str!("gf2_m4ri8.wgsl"), &w_buf, N_COLS.div_ceil(1024)),
        ("GF(2) M4RI-8 SoA LDS (8 cols/thr)   ", include_str!("gf2_m4ri8_fast.wgsl"), &w_buf, N_COLS.div_ceil(2048)),
        ("GF(2) M4RI-8 L3-Cached LUT (0 sync) ", include_str!("gf2_m4ri8_l2.wgsl"), &glut_buf, N_COLS.div_ceil(64)),
    ];

    for (label, src, lut_or_w, wg_x) in variants {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: lut_or_w.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: c_buf.as_entire_binding() },
            ],
        });
        let mut best = f64::INFINITY;
        for run in 0..8 {
            let t0 = Instant::now();
            let mut enc = device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wg_x, 1, 1);
            }
            queue.submit(Some(enc.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if run > 0 && ms < best {
                best = ms;
            }
        }
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&c_buf, 0, &readback, 0, c_size);
        queue.submit(Some(enc.finish()));
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let mut ok = true;
        {
            let mapped = slice.get_mapped_range().unwrap();
            let got: &[[u32; 4]] = bytemuck::cast_slice(&mapped);
            for (i, &col) in check_cols.iter().enumerate() {
                if got[col] != oracle[i] {
                    println!("  [{label} MISMATCH at col {col}]: got {:08x?} expected {:08x?}", got[col], oracle[i]);
                    ok = false;
                    break;
                }
            }
        }
        readback.unmap();
        let gops = (128.0 * 1600.0 * N_COLS as f64) / (best * 1e-3) / 1e9;
        let gbps = ((50.0 + 4.0) * 4.0 * N_COLS as f64) / (best * 1e-3) / 1e9;
        println!(
            "  [{label}]  {:.2} ms  ({:.1} TOPS-bit, {:.1} GB/s eff.)  verify={}",
            best,
            gops / 1e3,
            gbps,
            if ok { "BIT-EXACT PASS" } else { "FAIL" }
        );
    }
}

fn find_mem_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> u32 {
    for i in 0..mem_props.memory_type_count {
        if (type_bits & (1 << i)) != 0
            && mem_props.memory_types[i as usize].property_flags.contains(required)
        {
            return i;
        }
    }
    panic!("No matching Vulkan memory type");
}

fn create_vk_buf(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
    usage: vk::BufferUsageFlags,
    flags: vk::MemoryPropertyFlags,
) -> (vk::Buffer, vk::DeviceMemory) {
    unsafe {
        let buf = device
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
            .unwrap();
        let req = device.get_buffer_memory_requirements(buf);
        let mem_idx = find_mem_type(mem_props, req.memory_type_bits, flags);
        let mem = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_idx),
                None,
            )
            .unwrap();
        device.bind_buffer_memory(buf, mem, 0).unwrap();
        (buf, mem)
    }
}

fn run_vulkan_wmma_benchmark(
    w_u8: &[u8],
    p_soa: &[u32],
    check_cols: &[usize],
    oracle: &[[u32; 4]],
) {
    println!("\n=== 2. Real Hardware Matrix Cores (VK_KHR_cooperative_matrix UINT8 16x16x16) ===");
    unsafe {
        let entry = ash::Entry::load().expect("Vulkan loader not found");
        let app_info = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
        let instance = entry
            .create_instance(&vk::InstanceCreateInfo::default().application_info(&app_info), None)
            .unwrap();

        let pdev = instance
            .enumerate_physical_devices()
            .unwrap()
            .into_iter()
            .find(|&p| {
                instance.get_physical_device_properties(p).device_type
                    == vk::PhysicalDeviceType::DISCRETE_GPU
            })
            .expect("No discrete GPU");
        let props = instance.get_physical_device_properties(pdev);
        let name = std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();
        println!("  Device: {name}");

        let qf_idx = instance
            .get_physical_device_queue_family_properties(pdev)
            .iter()
            .enumerate()
            .find(|(_, q)| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .unwrap()
            .0 as u32;

        let priorities = [1.0f32];
        let q_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qf_idx)
            .queue_priorities(&priorities)];

        let ext_names = [ash::khr::cooperative_matrix::NAME.as_ptr()];
        let mut coop_feat = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default()
            .cooperative_matrix(true);
        let mut v12_feat = vk::PhysicalDeviceVulkan12Features::default()
            .shader_int8(true)
            .storage_buffer8_bit_access(true)
            .vulkan_memory_model(true)
            .vulkan_memory_model_device_scope(true);
        let mut v13_feat = vk::PhysicalDeviceVulkan13Features::default()
            .subgroup_size_control(true);

        let dev_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&q_info)
            .enabled_extension_names(&ext_names)
            .push_next(&mut coop_feat)
            .push_next(&mut v12_feat)
            .push_next(&mut v13_feat);
        let device = instance.create_device(pdev, &dev_info, None).unwrap();
        let queue = device.get_device_queue(qf_idx, 0);
        let mem_props = instance.get_physical_device_memory_properties(pdev);

        // Allocate device-local buffers + staging upload/readback
        let w_bytes = w_u8.len() as u64;
        let p_bytes = (p_soa.len() * 4) as u64;
        let c_bytes = (N_COLS as usize * 16) as u64;

        let (w_dev, w_dev_mem) = create_vk_buf(
            &device,
            &mem_props,
            w_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        );
        let (p_dev, p_dev_mem) = create_vk_buf(
            &device,
            &mem_props,
            p_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        );
        let (c_dev, c_dev_mem) = create_vk_buf(
            &device,
            &mem_props,
            c_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        );

        let staging_size = p_bytes.max(c_bytes).max(w_bytes);
        let (stg, stg_mem) = create_vk_buf(
            &device,
            &mem_props,
            staging_size,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        );
        let stg_ptr = device.map_memory(stg_mem, 0, staging_size, vk::MemoryMapFlags::empty()).unwrap() as *mut u8;

        let cmd_pool = device
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(qf_idx)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .unwrap();
        let cmd = device
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
            .unwrap()[0];

        // Helper to copy staging -> device
        let copy_buf = |src: vk::Buffer, dst: vk::Buffer, size: u64| {
            device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
            device.cmd_copy_buffer(cmd, src, dst, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size }]);
            device.end_command_buffer(cmd).unwrap();
            device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], vk::Fence::null()).unwrap();
            device.queue_wait_idle(queue).unwrap();
        };

        std::ptr::copy_nonoverlapping(w_u8.as_ptr(), stg_ptr, w_u8.len());
        copy_buf(stg, w_dev, w_bytes);
        std::ptr::copy_nonoverlapping(bytemuck::cast_slice::<u32, u8>(p_soa).as_ptr(), stg_ptr, p_bytes as usize);
        copy_buf(stg, p_dev, p_bytes);

        // Load compiled SPIR-V shader (gf2_wmma.spv)
        let spv_bytes = include_bytes!("gf2_wmma.spv");
        let spv_words: Vec<u32> = spv_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let module = device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv_words), None)
            .unwrap();

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let dsl = device
            .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
            .unwrap();
        let push_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(4)];
        let pipe_layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[dsl])
                    .push_constant_ranges(&push_range),
                None,
            )
            .unwrap();

        let entry_name = std::ffi::CStr::from_bytes_with_nul(b"main\0").unwrap();
        let mut req_sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(32);
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(entry_name)
            .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
            .push_next(&mut req_sg);
        let pipe = device
            .create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(pipe_layout)],
                None,
            )
            .unwrap()[0];

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(3)];
        let dpool = device
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&pool_sizes),
                None,
            )
            .unwrap();
        let dset = device
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&[dsl]),
            )
            .unwrap()[0];
        let bi_w = [vk::DescriptorBufferInfo::default().buffer(w_dev).range(w_bytes)];
        let bi_p = [vk::DescriptorBufferInfo::default().buffer(p_dev).range(p_bytes)];
        let bi_c = [vk::DescriptorBufferInfo::default().buffer(c_dev).range(c_bytes)];
        device.update_descriptor_sets(
            &[
                vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi_w),
                vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi_p),
                vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi_c),
            ],
            &[],
        );

        let wg_count = N_COLS.div_ceil(16);
        let mut best_ms = f64::INFINITY;
        for run in 0..6 {
            let t0 = Instant::now();
            device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pipe_layout, 0, &[dset], &[]);
            device.cmd_push_constants(cmd, pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, &N_COLS.to_le_bytes());
            device.cmd_dispatch(cmd, wg_count, 1, 1);
            device.end_command_buffer(cmd).unwrap();
            device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], vk::Fence::null()).unwrap();
            device.queue_wait_idle(queue).unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if run > 0 && ms < best_ms {
                best_ms = ms;
            }
        }

        // Readback & verify bit-exact
        copy_buf(c_dev, stg, c_bytes);
        let got: &[[u32; 4]] = std::slice::from_raw_parts(stg_ptr as *const [u32; 4], N_COLS as usize);
        let mut ok = true;
        for (i, &col) in check_cols.iter().enumerate() {
            if got[col] != oracle[i] {
                println!("  [WMMA MISMATCH at col {col}]: got {:08x?} expected {:08x?}", got[col], oracle[i]);
                ok = false;
                break;
            }
        }
        let gops = (128.0 * 1600.0 * N_COLS as f64) / (best_ms * 1e-3) / 1e9;
        let gbps = ((50.0 + 4.0) * 4.0 * N_COLS as f64) / (best_ms * 1e-3) / 1e9;
        println!(
            "  [GF(2) GEMM UINT8 WMMA Matrix Cores]    {:.2} ms  ({:.1} TOPS-bit, {:.1} GB/s eff.)  verify={}",
            best_ms,
            gops / 1e3,
            gbps,
            if ok { "BIT-EXACT PASS" } else { "FAIL" }
        );

        device.unmap_memory(stg_mem);
        device.destroy_buffer(w_dev, None);
        device.destroy_buffer(p_dev, None);
        device.destroy_buffer(c_dev, None);
        device.destroy_buffer(stg, None);
        device.free_memory(w_dev_mem, None);
        device.free_memory(p_dev_mem, None);
        device.free_memory(c_dev_mem, None);
        device.free_memory(stg_mem, None);
        device.destroy_descriptor_pool(dpool, None);
        device.destroy_pipeline(pipe, None);
        device.destroy_pipeline_layout(pipe_layout, None);
        device.destroy_descriptor_set_layout(dsl, None);
        device.destroy_shader_module(module, None);
        device.destroy_command_pool(cmd_pool, None);
        device.destroy_device(None);
        instance.destroy_instance(None);
    }
}

fn main() {
    let n = N_COLS as usize;
    let (w_cols, w_u8, p_soa) = build_test_data(n);
    let check_cols = [0usize, 1, 7, 15, 16, 31, 63, 255, 1023, 4097, 65535, n - 1];
    let oracle = cpu_oracle(&w_cols, &p_soa, n, &check_cols);

    pollster::block_on(run_wgpu_m4ri_and_keccak(&w_cols, &p_soa, &check_cols, &oracle));
    run_vulkan_wmma_benchmark(&w_u8, &p_soa, &check_cols, &oracle);
}
