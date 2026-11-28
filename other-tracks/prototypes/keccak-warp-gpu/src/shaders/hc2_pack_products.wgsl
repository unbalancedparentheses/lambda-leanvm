// Portable WebGPU (WGSL) Hashcaster-2 `E256` Phase 1 `pack_products` Kernel!
//
// Computes `per_pack[32][47]` in `E256` across 512-instance (32-pack) blocks with:
//   - 16.00 KiB EXACT LDS (`12 KiB` `stage` + `4 KiB` 0%-bank-conflict `SoA-64 M4RI-4` LUT) -> FULL 4 WGs/CU on RDNA 4!
//   - Wave32-uniform `if (use_seg1)` (2x less VRAM bandwidth!)
//   - 48 VGPR accumulators (`a0..a5` in `E256`, ZERO VGPR spills!)
//   - `n_lanes` support (`25` normally, `2` for `d == 0, seg == 1` -> 12.5x faster!)
//   - Only 6 `e256_mul_compact` calls per 512-instance block (once per task!)

struct E256 {
    c0: vec4<u32>,
    c1: vec4<u32>,
}

struct PackProdParams {
    n_tasks: u32,          // n_blocks (d==0) or 2*n_blocks (d>=1)
    n_wg: u32,
    n_blocks: u32,         // blocks per segment in slab
    local_layer: u32,      // 0..3 inside 4-layer slab
    n_lanes: u32,          // 25 normally, 2 for d==0 seg==1
    force_seg1: u32,       // 1 for d==0 seg==1, else 0
    seg_tasks: u32,        // 0 => n_blocks (full); >0 => per-segment block count for GPU/CPU split!
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: PackProdParams;
@group(0) @binding(1) var<storage, read> slab0: array<u32>;
@group(0) @binding(2) var<storage, read> slab1: array<u32>;
@group(0) @binding(3) var<storage, read> lam_m4ri4: array<E256>;     // 400 nibbles x 16 = 6,400 E256s
@group(0) @binding(4) var<storage, read> task_weights: array<E256>;  // n_tasks E256s
@group(0) @binding(5) var<storage, read> rmfe_tables: array<u32>;    // 1,536 u32s (L0 cached!)
@group(0) @binding(6) var<storage, read_write> partials: array<E256>; // n_wg * 1536 E256s (32 x 48)
@group(0) @binding(7) var<storage, read_write> final_out: array<E256>; // 1536 E256s

// EXACT 16.00 KiB LDS -> FULL 4 WGs/CU = 32 Wave32/CU on RDNA 4!
// `l4_0..l4_3`: 8 nibbles (4 byte-chunks) x 16 entries x 8 B = 4.00 KiB (16 vec2 = 32 banks EXACT = 0% conflicts!)
// `stage`: 8 byte-chunks (1 full lane = 64 bits) x 12 u32s x 32 packs = 12.00 KiB!
var<workgroup> l4_0: array<vec2<u32>, 128>;
var<workgroup> l4_1: array<vec2<u32>, 128>;
var<workgroup> l4_2: array<vec2<u32>, 128>;
var<workgroup> l4_3: array<vec2<u32>, 128>;
var<workgroup> stage: array<u32, 3072>;

fn clmul12(x: u32, y: u32) -> u32 {
    let x0 = x & 0x249u; let x1 = x & 0x492u; let x2 = x & 0x924u;
    let y0 = y & 0x249u; let y1 = y & 0x492u; let y2 = y & 0x924u;
    let z0 = (x0 * y0) ^ (x1 * y2) ^ (x2 * y1);
    let z1 = (x0 * y1) ^ (x1 * y0) ^ (x2 * y2);
    let z2 = (x0 * y2) ^ (x1 * y1) ^ (x2 * y0);
    return (z0 & 0x249249u) | (z1 & 0x492492u) | (z2 & 0x924924u);
}

fn clmul24(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xfffu; let a1 = a >> 12u;
    let b0 = b & 0xfffu; let b1 = b >> 12u;
    let p0 = clmul12(a0, b0);
    let p1 = clmul12(a1, b1);
    let pm = clmul12(a0 ^ a1, b0 ^ b1) ^ p0 ^ p1;
    return vec2<u32>(p0 ^ (pm << 12u) ^ (p1 << 24u), (pm >> 20u) ^ (p1 >> 8u));
}

fn clmul16(x: u32, y: u32) -> u32 {
    let x0 = x & 0x9249u; let x1 = x & 0x2492u; let x2 = x & 0x4924u;
    let y0 = y & 0x9249u; let y1 = y & 0x2492u; let y2 = y & 0x4924u;
    let z0 = (x0 * y0) ^ (x1 * y2) ^ (x2 * y1);
    let z1 = (x0 * y1) ^ (x1 * y0) ^ (x2 * y2);
    let z2 = (x0 * y2) ^ (x1 * y1) ^ (x2 * y0);
    return (z0 & 0x49249249u) | (z1 & 0x92492492u) | (z2 & 0x24924924u);
}

fn clmul32(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu; let a1 = a >> 16u;
    let b0 = b & 0xffffu; let b1 = b >> 16u;
    let p0 = clmul16(a0, b0);
    let p1 = clmul16(a1, b1);
    let pm = clmul16(a0 ^ a1, b0 ^ b1) ^ p0 ^ p1;
    return vec2<u32>(p0 ^ (pm << 16u), (pm >> 16u) ^ p1);
}

fn clmul64(a: vec2<u32>, b: vec2<u32>) -> vec4<u32> {
    let p0 = clmul32(a.x, b.x);
    let p1 = clmul32(a.y, b.y);
    let pm = clmul32(a.x ^ a.y, b.x ^ b.y) ^ p0 ^ p1;
    return vec4<u32>(p0.x, p0.y ^ pm.x, pm.y ^ p1.x, p1.y);
}

fn reduce64(p: vec4<u32>) -> vec2<u32> {
    let spill = (p.w >> 31u) ^ (p.w >> 29u) ^ (p.w >> 28u);
    let vl = p.z ^ spill;
    let vh = p.w;
    let rl = p.x ^ vl ^ (vl << 1u) ^ (vl << 3u) ^ (vl << 4u);
    let rh = p.y ^ vh ^ ((vh << 1u) | (vl >> 31u)) ^ ((vh << 3u) | (vl >> 29u)) ^ ((vh << 4u) | (vl >> 28u));
    return vec2<u32>(rl, rh);
}

fn k_times_x(v: vec2<u32>) -> vec2<u32> {
    let mask = 0u - (v.y >> 31u);
    return vec2<u32>((v.x << 1u) ^ (mask & 0x1bu), (v.y << 1u) | (v.x >> 31u));
}

fn e128_times_x(a: vec4<u32>) -> vec4<u32> { return vec4<u32>(k_times_x(a.xy), k_times_x(a.zw)); }
fn e128_times_y(a: vec4<u32>) -> vec4<u32> { return vec4<u32>(a.zw, a.xy ^ k_times_x(a.zw)); }

fn e128_mul(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    let p0 = clmul64(a.xy, b.xy);
    let p1 = clmul64(a.zw, b.zw);
    let pm = clmul64(a.xy ^ a.zw, b.xy ^ b.zw) ^ p0 ^ p1;
    let p1s = vec4<u32>(p1.x << 1u, (p1.y << 1u) | (p1.x >> 31u), (p1.z << 1u) | (p1.y >> 31u), (p1.w << 1u) | (p1.z >> 31u));
    return vec4<u32>(reduce64(p0 ^ p1), reduce64(pm ^ p1s));
}

fn e256_mul(a: E256, b: E256) -> E256 {
    let p0 = e128_mul(a.c0, b.c0);
    let p1 = e128_mul(a.c1, b.c1);
    let pm = e128_mul(a.c0 ^ a.c1, b.c0 ^ b.c1) ^ p0 ^ p1;
    return E256(p0 ^ e128_times_y(p1), pm ^ e128_times_x(p1));
}

fn rmfe_embed(u: u32) -> u32 {
    return rmfe_tables[u & 255u] ^ rmfe_tables[256u + (u >> 8u)];
}

fn chi_prod(ua: u32, ub: u32, uc: u32) -> vec2<u32> {
    let ac = ua ^ uc;
    let ac_lo = 512u + ((ac & 255u) << 1u);
    let ac_hi = 1024u + ((ac >> 8u) << 1u);
    let lin = vec2<u32>(
        rmfe_tables[ac_lo] ^ rmfe_tables[ac_hi],
        rmfe_tables[ac_lo + 1u] ^ rmfe_tables[ac_hi + 1u],
    );
    return lin ^ clmul24(rmfe_embed(ub), rmfe_embed(uc));
}

fn load_u16_s0(base: u32, j: u32, q_u32: u32, q_sh: u32) -> u32 {
    return (slab0[base + j * 16u + q_u32] >> q_sh) & 0xffffu;
}
fn load_u16_s1(base: u32, j: u32, q_u32: u32, q_sh: u32) -> u32 {
    return (slab1[base + j * 16u + q_u32] >> q_sh) & 0xffffu;
}

fn col_out_idx(s: u32, byte_idx: u32) -> u32 {
    let w = s >> 5u;
    let q = s & 31u;
    var c: u32;
    if (w < 8u) {
        c = byte_idx * 8u + w;
    } else {
        let hw = w - 8u;
        c = 32u + 2u * hw + (byte_idx & 1u) * 8u + (byte_idx >> 1u);
    }
    return q * 48u + c;
}

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let q_write = tid & 31u;     // 0..31 (32 packs = 64B coalesced cacheline!)
    let chunk = tid >> 5u;       // 0..7  (8 byte-chunks = all 64 bits of 1 lane!)
    let q_u32 = q_write >> 1u;
    let q_sh = (q_write & 1u) * 16u;
    let stage_wbase = chunk * 384u + q_write; // 12 * 32 = 384 u32s per chunk

    // Read phase: 256 threads cover 384 u32s x 4 bytes = 1,536 outputs (`6` outputs per thread!)
    let s_base = tid >> 2u;      // 0..63
    let byte_idx = tid & 3u;     // 0..3
    let r_shift = byte_idx * 8u;

    let out_base = wid.x * 1536u;
    let oi0 = out_base + col_out_idx(s_base + 0u,   byte_idx);
    let oi1 = out_base + col_out_idx(s_base + 64u,  byte_idx);
    let oi2 = out_base + col_out_idx(s_base + 128u, byte_idx);
    let oi3 = out_base + col_out_idx(s_base + 192u, byte_idx);
    let oi4 = out_base + col_out_idx(s_base + 256u, byte_idx);
    let oi5 = out_base + col_out_idx(s_base + 320u, byte_idx);

    let n_tasks = params.n_tasks;
    let n_wg = params.n_wg;
    let n_blocks = params.n_blocks;
    let layer_blk_off = params.local_layer * n_blocks;
    let n_lanes = params.n_lanes;
    let force_seg1 = params.force_seg1 != 0u;

    // Zero our WG's 6 output slots once (frees 48 VGPRs of `t0..t5` from the 25-lane inner loop!)
    partials[oi0] = E256(vec4<u32>(0u), vec4<u32>(0u));
    partials[oi1] = E256(vec4<u32>(0u), vec4<u32>(0u));
    partials[oi2] = E256(vec4<u32>(0u), vec4<u32>(0u));
    partials[oi3] = E256(vec4<u32>(0u), vec4<u32>(0u));
    partials[oi4] = E256(vec4<u32>(0u), vec4<u32>(0u));
    partials[oi5] = E256(vec4<u32>(0u), vec4<u32>(0u));

    let seg_stride = select(params.seg_tasks, n_blocks, params.seg_tasks == 0u);
    for (var task: u32 = wid.x; task < n_tasks; task = task + n_wg) {
        let use_seg1 = force_seg1 || (task >= seg_stride);
        let local_g = select(task, task - seg_stride, task >= seg_stride);
        let blk_base = (layer_blk_off + local_g) * 25600u;

        var a0_c0 = vec4<u32>(0u); var a0_c1 = vec4<u32>(0u);
        var a1_c0 = vec4<u32>(0u); var a1_c1 = vec4<u32>(0u);
        var a2_c0 = vec4<u32>(0u); var a2_c1 = vec4<u32>(0u);
        var a3_c0 = vec4<u32>(0u); var a3_c1 = vec4<u32>(0u);
        var a4_c0 = vec4<u32>(0u); var a4_c1 = vec4<u32>(0u);
        var a5_c0 = vec4<u32>(0u); var a5_c1 = vec4<u32>(0u);

        for (var lane: u32 = 0u; lane < n_lanes; lane = lane + 1u) {
            let y = lane / 5u;
            let x = lane - y * 5u;
            let x1 = select(x + 1u, x - 4u, x + 1u >= 5u);
            let x2 = select(x + 2u, x - 3u, x + 2u >= 5u);
            let z_base = chunk * 8u;
            let l0 = (lane << 6u) + z_base;
            let l1 = ((5u * y + x1) << 6u) + z_base;
            let l2 = ((5u * y + x2) << 6u) + z_base;

            var p0: vec2<u32>; var p1: vec2<u32>; var p2: vec2<u32>; var p3: vec2<u32>;
            var p4: vec2<u32>; var p5: vec2<u32>; var p6: vec2<u32>; var p7: vec2<u32>;
            if (use_seg1) {
                p0 = chi_prod(load_u16_s1(blk_base, l0 + 0u, q_u32, q_sh), load_u16_s1(blk_base, l1 + 0u, q_u32, q_sh), load_u16_s1(blk_base, l2 + 0u, q_u32, q_sh));
                p1 = chi_prod(load_u16_s1(blk_base, l0 + 1u, q_u32, q_sh), load_u16_s1(blk_base, l1 + 1u, q_u32, q_sh), load_u16_s1(blk_base, l2 + 1u, q_u32, q_sh));
                p2 = chi_prod(load_u16_s1(blk_base, l0 + 2u, q_u32, q_sh), load_u16_s1(blk_base, l1 + 2u, q_u32, q_sh), load_u16_s1(blk_base, l2 + 2u, q_u32, q_sh));
                p3 = chi_prod(load_u16_s1(blk_base, l0 + 3u, q_u32, q_sh), load_u16_s1(blk_base, l1 + 3u, q_u32, q_sh), load_u16_s1(blk_base, l2 + 3u, q_u32, q_sh));
                p4 = chi_prod(load_u16_s1(blk_base, l0 + 4u, q_u32, q_sh), load_u16_s1(blk_base, l1 + 4u, q_u32, q_sh), load_u16_s1(blk_base, l2 + 4u, q_u32, q_sh));
                p5 = chi_prod(load_u16_s1(blk_base, l0 + 5u, q_u32, q_sh), load_u16_s1(blk_base, l1 + 5u, q_u32, q_sh), load_u16_s1(blk_base, l2 + 5u, q_u32, q_sh));
                p6 = chi_prod(load_u16_s1(blk_base, l0 + 6u, q_u32, q_sh), load_u16_s1(blk_base, l1 + 6u, q_u32, q_sh), load_u16_s1(blk_base, l2 + 6u, q_u32, q_sh));
                p7 = chi_prod(load_u16_s1(blk_base, l0 + 7u, q_u32, q_sh), load_u16_s1(blk_base, l1 + 7u, q_u32, q_sh), load_u16_s1(blk_base, l2 + 7u, q_u32, q_sh));
            } else {
                p0 = chi_prod(load_u16_s0(blk_base, l0 + 0u, q_u32, q_sh), load_u16_s0(blk_base, l1 + 0u, q_u32, q_sh), load_u16_s0(blk_base, l2 + 0u, q_u32, q_sh));
                p1 = chi_prod(load_u16_s0(blk_base, l0 + 1u, q_u32, q_sh), load_u16_s0(blk_base, l1 + 1u, q_u32, q_sh), load_u16_s0(blk_base, l2 + 1u, q_u32, q_sh));
                p2 = chi_prod(load_u16_s0(blk_base, l0 + 2u, q_u32, q_sh), load_u16_s0(blk_base, l1 + 2u, q_u32, q_sh), load_u16_s0(blk_base, l2 + 2u, q_u32, q_sh));
                p3 = chi_prod(load_u16_s0(blk_base, l0 + 3u, q_u32, q_sh), load_u16_s0(blk_base, l1 + 3u, q_u32, q_sh), load_u16_s0(blk_base, l2 + 3u, q_u32, q_sh));
                p4 = chi_prod(load_u16_s0(blk_base, l0 + 4u, q_u32, q_sh), load_u16_s0(blk_base, l1 + 4u, q_u32, q_sh), load_u16_s0(blk_base, l2 + 4u, q_u32, q_sh));
                p5 = chi_prod(load_u16_s0(blk_base, l0 + 5u, q_u32, q_sh), load_u16_s0(blk_base, l1 + 5u, q_u32, q_sh), load_u16_s0(blk_base, l2 + 5u, q_u32, q_sh));
                p6 = chi_prod(load_u16_s0(blk_base, l0 + 6u, q_u32, q_sh), load_u16_s0(blk_base, l1 + 6u, q_u32, q_sh), load_u16_s0(blk_base, l2 + 6u, q_u32, q_sh));
                p7 = chi_prod(load_u16_s0(blk_base, l0 + 7u, q_u32, q_sh), load_u16_s0(blk_base, l1 + 7u, q_u32, q_sh), load_u16_s0(blk_base, l2 + 7u, q_u32, q_sh));
            }

            var lo0 = p0.x; var lo1 = p1.x; var lo2 = p2.x; var lo3 = p3.x;
            var lo4 = p4.x; var lo5 = p5.x; var lo6 = p6.x; var lo7 = p7.x;
            var hi0 = p0.y; var hi1 = p1.y; var hi2 = p2.y; var hi3 = p3.y;
            var hi4 = p4.y; var hi5 = p5.y; var hi6 = p6.y; var hi7 = p7.y;

            var t: u32;
            t = ((lo0 >> 1u) ^ lo1) & 0x55555555u; lo1 ^= t; lo0 ^= (t << 1u);
            t = ((lo2 >> 1u) ^ lo3) & 0x55555555u; lo3 ^= t; lo2 ^= (t << 1u);
            t = ((lo4 >> 1u) ^ lo5) & 0x55555555u; lo5 ^= t; lo4 ^= (t << 1u);
            t = ((lo6 >> 1u) ^ lo7) & 0x55555555u; lo7 ^= t; lo6 ^= (t << 1u);
            t = ((lo0 >> 2u) ^ lo2) & 0x33333333u; lo2 ^= t; lo0 ^= (t << 2u);
            t = ((lo1 >> 2u) ^ lo3) & 0x33333333u; lo3 ^= t; lo1 ^= (t << 2u);
            t = ((lo4 >> 2u) ^ lo6) & 0x33333333u; lo6 ^= t; lo4 ^= (t << 2u);
            t = ((lo5 >> 2u) ^ lo7) & 0x33333333u; lo7 ^= t; lo5 ^= (t << 2u);
            t = ((lo0 >> 4u) ^ lo4) & 0x0f0f0f0fu; lo4 ^= t; lo0 ^= (t << 4u);
            t = ((lo1 >> 4u) ^ lo5) & 0x0f0f0f0fu; lo5 ^= t; lo1 ^= (t << 4u);
            t = ((lo2 >> 4u) ^ lo6) & 0x0f0f0f0fu; lo6 ^= t; lo2 ^= (t << 4u);
            t = ((lo3 >> 4u) ^ lo7) & 0x0f0f0f0fu; lo7 ^= t; lo3 ^= (t << 4u);

            t = ((hi0 >> 1u) ^ hi1) & 0x5555u; hi1 ^= t; hi0 ^= (t << 1u);
            t = ((hi2 >> 1u) ^ hi3) & 0x5555u; hi3 ^= t; hi2 ^= (t << 1u);
            t = ((hi4 >> 1u) ^ hi5) & 0x5555u; hi5 ^= t; hi4 ^= (t << 1u);
            t = ((hi6 >> 1u) ^ hi7) & 0x5555u; hi7 ^= t; hi6 ^= (t << 1u);
            t = ((hi0 >> 2u) ^ hi2) & 0x3333u; hi2 ^= t; hi0 ^= (t << 2u);
            t = ((hi1 >> 2u) ^ hi3) & 0x3333u; hi3 ^= t; hi1 ^= (t << 2u);
            t = ((hi4 >> 2u) ^ hi6) & 0x3333u; hi6 ^= t; hi4 ^= (t << 2u);
            t = ((hi5 >> 2u) ^ hi7) & 0x3333u; hi7 ^= t; hi5 ^= (t << 2u);
            t = ((hi0 >> 4u) ^ hi4) & 0x0f0fu; hi4 ^= t; hi0 ^= (t << 4u);
            t = ((hi1 >> 4u) ^ hi5) & 0x0f0fu; hi5 ^= t; hi1 ^= (t << 4u);
            t = ((hi2 >> 4u) ^ hi6) & 0x0f0fu; hi6 ^= t; hi2 ^= (t << 4u);
            t = ((hi3 >> 4u) ^ hi7) & 0x0f0fu; hi7 ^= t; hi3 ^= (t << 4u);

            stage[stage_wbase + 0u * 32u]  = lo0;
            stage[stage_wbase + 1u * 32u]  = lo1;
            stage[stage_wbase + 2u * 32u]  = lo2;
            stage[stage_wbase + 3u * 32u]  = lo3;
            stage[stage_wbase + 4u * 32u]  = lo4;
            stage[stage_wbase + 5u * 32u]  = lo5;
            stage[stage_wbase + 6u * 32u]  = lo6;
            stage[stage_wbase + 7u * 32u]  = lo7;
            stage[stage_wbase + 8u * 32u]  = hi0 | (hi1 << 16u);
            stage[stage_wbase + 9u * 32u]  = hi2 | (hi3 << 16u);
            stage[stage_wbase + 10u * 32u] = hi4 | (hi5 << 16u);
            stage[stage_wbase + 11u * 32u] = hi6 | (hi7 << 16u);

            for (var hl: u32 = 0u; hl < 2u; hl = hl + 1u) {
                if (tid < 128u) {
                    let e = lam_m4ri4[(lane * 2u + hl) * 128u + tid];
                    l4_0[tid] = e.c0.xy; l4_1[tid] = e.c0.zw;
                    l4_2[tid] = e.c1.xy; l4_3[tid] = e.c1.zw;
                }
                workgroupBarrier();

                let c_off = hl * 4u * 384u;
                for (var k: u32 = 0u; k < 4u; k = k + 1u) {
                    let sb = c_off + k * 384u + s_base;
                    let n_lo = k * 32u;
                    let n_hi = n_lo + 16u;

                    let b0 = (stage[sb + 0u]   >> r_shift) & 255u;
                    let i0l = n_lo + (b0 & 15u); let i0h = n_hi + (b0 >> 4u);
                    a0_c0 ^= vec4<u32>(l4_0[i0l] ^ l4_0[i0h], l4_1[i0l] ^ l4_1[i0h]);
                    a0_c1 ^= vec4<u32>(l4_2[i0l] ^ l4_2[i0h], l4_3[i0l] ^ l4_3[i0h]);

                    let b1 = (stage[sb + 64u]  >> r_shift) & 255u;
                    let i1l = n_lo + (b1 & 15u); let i1h = n_hi + (b1 >> 4u);
                    a1_c0 ^= vec4<u32>(l4_0[i1l] ^ l4_0[i1h], l4_1[i1l] ^ l4_1[i1h]);
                    a1_c1 ^= vec4<u32>(l4_2[i1l] ^ l4_2[i1h], l4_3[i1l] ^ l4_3[i1h]);

                    let b2 = (stage[sb + 128u] >> r_shift) & 255u;
                    let i2l = n_lo + (b2 & 15u); let i2h = n_hi + (b2 >> 4u);
                    a2_c0 ^= vec4<u32>(l4_0[i2l] ^ l4_0[i2h], l4_1[i2l] ^ l4_1[i2h]);
                    a2_c1 ^= vec4<u32>(l4_2[i2l] ^ l4_2[i2h], l4_3[i2l] ^ l4_3[i2h]);

                    let b3 = (stage[sb + 192u] >> r_shift) & 255u;
                    let i3l = n_lo + (b3 & 15u); let i3h = n_hi + (b3 >> 4u);
                    a3_c0 ^= vec4<u32>(l4_0[i3l] ^ l4_0[i3h], l4_1[i3l] ^ l4_1[i3h]);
                    a3_c1 ^= vec4<u32>(l4_2[i3l] ^ l4_2[i3h], l4_3[i3l] ^ l4_3[i3h]);

                    let b4 = (stage[sb + 256u] >> r_shift) & 255u;
                    let i4l = n_lo + (b4 & 15u); let i4h = n_hi + (b4 >> 4u);
                    a4_c0 ^= vec4<u32>(l4_0[i4l] ^ l4_0[i4h], l4_1[i4l] ^ l4_1[i4h]);
                    a4_c1 ^= vec4<u32>(l4_2[i4l] ^ l4_2[i4h], l4_3[i4l] ^ l4_3[i4h]);

                    let b5 = (stage[sb + 320u] >> r_shift) & 255u;
                    let i5l = n_lo + (b5 & 15u); let i5h = n_hi + (b5 >> 4u);
                    a5_c0 ^= vec4<u32>(l4_0[i5l] ^ l4_0[i5h], l4_1[i5l] ^ l4_1[i5h]);
                    a5_c1 ^= vec4<u32>(l4_2[i5l] ^ l4_2[i5h], l4_3[i5l] ^ l4_3[i5h]);
                }
                workgroupBarrier();
            }
        }

        let tw = task_weights[task];
        let m0 = e256_mul(E256(a0_c0, a0_c1), tw);
        let p_0 = partials[oi0]; partials[oi0] = E256(p_0.c0 ^ m0.c0, p_0.c1 ^ m0.c1);
        let m1 = e256_mul(E256(a1_c0, a1_c1), tw);
        let p_1 = partials[oi1]; partials[oi1] = E256(p_1.c0 ^ m1.c0, p_1.c1 ^ m1.c1);
        let m2 = e256_mul(E256(a2_c0, a2_c1), tw);
        let p_2 = partials[oi2]; partials[oi2] = E256(p_2.c0 ^ m2.c0, p_2.c1 ^ m2.c1);
        let m3 = e256_mul(E256(a3_c0, a3_c1), tw);
        let p_3 = partials[oi3]; partials[oi3] = E256(p_3.c0 ^ m3.c0, p_3.c1 ^ m3.c1);
        let m4 = e256_mul(E256(a4_c0, a4_c1), tw);
        let p_4 = partials[oi4]; partials[oi4] = E256(p_4.c0 ^ m4.c0, p_4.c1 ^ m4.c1);
        let m5 = e256_mul(E256(a5_c0, a5_c1), tw);
        let p_5 = partials[oi5]; partials[oi5] = E256(p_5.c0 ^ m5.c0, p_5.c1 ^ m5.c1);
    }
}

// Fast GPU reduction of `n_wg * 1536` -> `1536` E256s (`48 KiB` readback!)
@compute @workgroup_size(64)
fn reduce_pack_products(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= 1536u) {
        return;
    }
    let n_wg = params.n_wg;
    var c0 = vec4<u32>(0u);
    var c1 = vec4<u32>(0u);
    for (var w: u32 = 0u; w < n_wg; w = w + 1u) {
        let v = partials[w * 1536u + idx];
        c0 ^= v.c0;
        c1 ^= v.c1;
    }
    final_out[idx] = E256(c0, c1);
}
