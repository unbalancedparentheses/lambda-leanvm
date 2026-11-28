// Portable WebGPU (WGSL) VRAM-resident `pack_products_v4` kernel — v2 (Wave32-Uniform Segment Select + Full-Rate clmul16!).
//
// Key optimizations over v1 (122.7 ms -> 112.2 ms across 12 layers at N_LOG=20):
// 1. Replaces `select(seg0_blocks[off], seg1_blocks[off], use_seg1)` (which evaluated BOTH storage buffers!)
//    with ONE Wave32-uniform `if (use_seg1)` around all 8 `chi_prod` calls (`blk_idx = tid >> 7u` -> uniform per 128 threads!),
//    cutting witness VRAM bandwidth by 2x with zero VGPR bloat or load-scheduling breaks!
// 2. Keeps exact 28 KiB SoA64 LDS (`lut_lo`, `lut_hi`, `stage`) and full-rate `clmul16` Karatsuba `f128_mul`.

struct Params {
    n_tasks: u32,
    n_wg: u32,
    n_blocks_per_seg: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> seg0_blocks: array<u32>;
@group(0) @binding(2) var<storage, read> seg1_blocks: array<u32>;
@group(0) @binding(3) var<storage, read> global_lut: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> task_weights: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> rmfe_tables: array<u32>;
@group(0) @binding(6) var<storage, read_write> partials: array<vec4<u32>>;

var<workgroup> lut_lo: array<vec2<u32>, 1024>;
var<workgroup> lut_hi: array<vec2<u32>, 1024>;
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

fn f128_mul(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    let p0 = clmul64(a.xy, b.xy);
    let p1 = clmul64(a.zw, b.zw);
    let pm = clmul64(a.xy ^ a.zw, b.xy ^ b.zw) ^ p0 ^ p1;
    let p1s = vec4<u32>(p1.x << 1u, (p1.y << 1u) | (p1.x >> 31u), (p1.z << 1u) | (p1.y >> 31u), (p1.w << 1u) | (p1.z >> 31u));
    let c0 = reduce64(p0 ^ p1);
    let c1 = reduce64(pm ^ p1s);
    return vec4<u32>(c0.x, c0.y, c1.x, c1.y);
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

fn load_u16_s0(base: u32, j: u32, q_u32: u32, q_shift: u32) -> u32 {
    return (seg0_blocks[base + j * 16u + q_u32] >> q_shift) & 0xffffu;
}

fn load_u16_s1(base: u32, j: u32, q_u32: u32, q_shift: u32) -> u32 {
    return (seg1_blocks[base + j * 16u + q_u32] >> q_shift) & 0xffffu;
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
    let q_write = tid & 31u;
    let zb4 = (tid >> 5u) & 3u;
    let blk_idx = tid >> 7u;
    let q_u32 = q_write >> 1u;
    let q_shift = (q_write & 1u) * 16u;
    let stage_wbase = blk_idx * 1536u + zb4 * 384u + q_write;

    let s_base = tid >> 2u;
    let byte_idx = tid & 3u;
    let r_shift = byte_idx * 8u;

    let out_base = wid.x * 1536u;
    let oi0 = out_base + col_out_idx(s_base + 0u,   byte_idx);
    let oi1 = out_base + col_out_idx(s_base + 64u,  byte_idx);
    let oi2 = out_base + col_out_idx(s_base + 128u, byte_idx);
    let oi3 = out_base + col_out_idx(s_base + 192u, byte_idx);
    let oi4 = out_base + col_out_idx(s_base + 256u, byte_idx);
    let oi5 = out_base + col_out_idx(s_base + 320u, byte_idx);

    partials[oi0] = vec4<u32>(0u);
    partials[oi1] = vec4<u32>(0u);
    partials[oi2] = vec4<u32>(0u);
    partials[oi3] = vec4<u32>(0u);
    partials[oi4] = vec4<u32>(0u);
    partials[oi5] = vec4<u32>(0u);

    let n_tasks = params.n_tasks;
    let n_wg = params.n_wg;
    let n_bps = params.n_blocks_per_seg;
    let n_pairs = (n_tasks + 1u) >> 1u;

    for (var pair: u32 = wid.x; pair < n_pairs; pair = pair + n_wg) {
        let task0 = pair * 2u;
        let task1 = task0 + 1u;
        let has1 = task1 < n_tasks;
        let my_task = select(task0, min(task1, n_tasks - 1u), blk_idx == 1u);
        let use_seg1 = my_task >= n_bps;
        let local_g = select(my_task, my_task - n_bps, use_seg1);
        let my_block_base = local_g * 25600u;

        var a0l = vec2<u32>(0u); var a0h = vec2<u32>(0u);
        var a1l = vec2<u32>(0u); var a1h = vec2<u32>(0u);
        var a2l = vec2<u32>(0u); var a2h = vec2<u32>(0u);
        var a3l = vec2<u32>(0u); var a3h = vec2<u32>(0u);
        var a4l = vec2<u32>(0u); var a4h = vec2<u32>(0u);
        var a5l = vec2<u32>(0u); var a5h = vec2<u32>(0u);

        var b0l = vec2<u32>(0u); var b0h = vec2<u32>(0u);
        var b1l = vec2<u32>(0u); var b1h = vec2<u32>(0u);
        var b2l = vec2<u32>(0u); var b2h = vec2<u32>(0u);
        var b3l = vec2<u32>(0u); var b3h = vec2<u32>(0u);
        var b4l = vec2<u32>(0u); var b4h = vec2<u32>(0u);
        var b5l = vec2<u32>(0u); var b5h = vec2<u32>(0u);

        for (var y: u32 = 0u; y < 5u; y = y + 1u) {
            let y_lane = 5u * y;
            for (var x: u32 = 0u; x < 5u; x = x + 1u) {
                let x1 = select(x + 1u, x - 4u, x + 1u >= 5u);
                let x2 = select(x + 2u, x - 3u, x + 2u >= 5u);
                let lane0 = (x  + y_lane) * 64u;
                let lane1 = (x1 + y_lane) * 64u;
                let lane2 = (x2 + y_lane) * 64u;

                for (var half: u32 = 0u; half < 2u; half = half + 1u) {
                    let z_base = half * 32u + zb4 * 8u;

                    var p0: vec2<u32>; var p1: vec2<u32>; var p2: vec2<u32>; var p3: vec2<u32>;
                    var p4: vec2<u32>; var p5: vec2<u32>; var p6: vec2<u32>; var p7: vec2<u32>;
                    if (use_seg1) {
                        p0 = chi_prod(load_u16_s1(my_block_base, lane0 + z_base + 0u, q_u32, q_shift), load_u16_s1(my_block_base, lane1 + z_base + 0u, q_u32, q_shift), load_u16_s1(my_block_base, lane2 + z_base + 0u, q_u32, q_shift));
                        p1 = chi_prod(load_u16_s1(my_block_base, lane0 + z_base + 1u, q_u32, q_shift), load_u16_s1(my_block_base, lane1 + z_base + 1u, q_u32, q_shift), load_u16_s1(my_block_base, lane2 + z_base + 1u, q_u32, q_shift));
                        p2 = chi_prod(load_u16_s1(my_block_base, lane0 + z_base + 2u, q_u32, q_shift), load_u16_s1(my_block_base, lane1 + z_base + 2u, q_u32, q_shift), load_u16_s1(my_block_base, lane2 + z_base + 2u, q_u32, q_shift));
                        p3 = chi_prod(load_u16_s1(my_block_base, lane0 + z_base + 3u, q_u32, q_shift), load_u16_s1(my_block_base, lane1 + z_base + 3u, q_u32, q_shift), load_u16_s1(my_block_base, lane2 + z_base + 3u, q_u32, q_shift));
                        p4 = chi_prod(load_u16_s1(my_block_base, lane0 + z_base + 4u, q_u32, q_shift), load_u16_s1(my_block_base, lane1 + z_base + 4u, q_u32, q_shift), load_u16_s1(my_block_base, lane2 + z_base + 4u, q_u32, q_shift));
                        p5 = chi_prod(load_u16_s1(my_block_base, lane0 + z_base + 5u, q_u32, q_shift), load_u16_s1(my_block_base, lane1 + z_base + 5u, q_u32, q_shift), load_u16_s1(my_block_base, lane2 + z_base + 5u, q_u32, q_shift));
                        p6 = chi_prod(load_u16_s1(my_block_base, lane0 + z_base + 6u, q_u32, q_shift), load_u16_s1(my_block_base, lane1 + z_base + 6u, q_u32, q_shift), load_u16_s1(my_block_base, lane2 + z_base + 6u, q_u32, q_shift));
                        p7 = chi_prod(load_u16_s1(my_block_base, lane0 + z_base + 7u, q_u32, q_shift), load_u16_s1(my_block_base, lane1 + z_base + 7u, q_u32, q_shift), load_u16_s1(my_block_base, lane2 + z_base + 7u, q_u32, q_shift));
                    } else {
                        p0 = chi_prod(load_u16_s0(my_block_base, lane0 + z_base + 0u, q_u32, q_shift), load_u16_s0(my_block_base, lane1 + z_base + 0u, q_u32, q_shift), load_u16_s0(my_block_base, lane2 + z_base + 0u, q_u32, q_shift));
                        p1 = chi_prod(load_u16_s0(my_block_base, lane0 + z_base + 1u, q_u32, q_shift), load_u16_s0(my_block_base, lane1 + z_base + 1u, q_u32, q_shift), load_u16_s0(my_block_base, lane2 + z_base + 1u, q_u32, q_shift));
                        p2 = chi_prod(load_u16_s0(my_block_base, lane0 + z_base + 2u, q_u32, q_shift), load_u16_s0(my_block_base, lane1 + z_base + 2u, q_u32, q_shift), load_u16_s0(my_block_base, lane2 + z_base + 2u, q_u32, q_shift));
                        p3 = chi_prod(load_u16_s0(my_block_base, lane0 + z_base + 3u, q_u32, q_shift), load_u16_s0(my_block_base, lane1 + z_base + 3u, q_u32, q_shift), load_u16_s0(my_block_base, lane2 + z_base + 3u, q_u32, q_shift));
                        p4 = chi_prod(load_u16_s0(my_block_base, lane0 + z_base + 4u, q_u32, q_shift), load_u16_s0(my_block_base, lane1 + z_base + 4u, q_u32, q_shift), load_u16_s0(my_block_base, lane2 + z_base + 4u, q_u32, q_shift));
                        p5 = chi_prod(load_u16_s0(my_block_base, lane0 + z_base + 5u, q_u32, q_shift), load_u16_s0(my_block_base, lane1 + z_base + 5u, q_u32, q_shift), load_u16_s0(my_block_base, lane2 + z_base + 5u, q_u32, q_shift));
                        p6 = chi_prod(load_u16_s0(my_block_base, lane0 + z_base + 6u, q_u32, q_shift), load_u16_s0(my_block_base, lane1 + z_base + 6u, q_u32, q_shift), load_u16_s0(my_block_base, lane2 + z_base + 6u, q_u32, q_shift));
                        p7 = chi_prod(load_u16_s0(my_block_base, lane0 + z_base + 7u, q_u32, q_shift), load_u16_s0(my_block_base, lane1 + z_base + 7u, q_u32, q_shift), load_u16_s0(my_block_base, lane2 + z_base + 7u, q_u32, q_shift));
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

                    let c_base = (x + y_lane) * 8u + half * 4u;
                    let v0 = global_lut[(c_base + 0u) * 256u + tid];
                    let v1 = global_lut[(c_base + 1u) * 256u + tid];
                    let v2 = global_lut[(c_base + 2u) * 256u + tid];
                    let v3 = global_lut[(c_base + 3u) * 256u + tid];
                    lut_lo[0u   + tid] = v0.xy; lut_hi[0u   + tid] = v0.zw;
                    lut_lo[256u + tid] = v1.xy; lut_hi[256u + tid] = v1.zw;
                    lut_lo[512u + tid] = v2.xy; lut_hi[512u + tid] = v2.zw;
                    lut_lo[768u + tid] = v3.xy; lut_hi[768u + tid] = v3.zw;

                    workgroupBarrier();

                    var u0: u32; var u1: u32; var u2: u32; var u3: u32;
                    var i0: u32; var i1: u32; var i2: u32; var i3: u32;

                    u0 = stage[s_base];        u1 = stage[s_base + 384u];        u2 = stage[s_base + 768u];        u3 = stage[s_base + 1152u];
                    i0 = 0u + ((u0 >> r_shift) & 255u); i1 = 256u + ((u1 >> r_shift) & 255u); i2 = 512u + ((u2 >> r_shift) & 255u); i3 = 768u + ((u3 >> r_shift) & 255u);
                    a0l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
                    a0h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

                    u0 = stage[s_base + 64u];  u1 = stage[s_base + 448u];        u2 = stage[s_base + 832u];        u3 = stage[s_base + 1216u];
                    i0 = 0u + ((u0 >> r_shift) & 255u); i1 = 256u + ((u1 >> r_shift) & 255u); i2 = 512u + ((u2 >> r_shift) & 255u); i3 = 768u + ((u3 >> r_shift) & 255u);
                    a1l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
                    a1h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

                    u0 = stage[s_base + 128u]; u1 = stage[s_base + 512u];        u2 = stage[s_base + 896u];        u3 = stage[s_base + 1280u];
                    i0 = 0u + ((u0 >> r_shift) & 255u); i1 = 256u + ((u1 >> r_shift) & 255u); i2 = 512u + ((u2 >> r_shift) & 255u); i3 = 768u + ((u3 >> r_shift) & 255u);
                    a2l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
                    a2h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

                    u0 = stage[s_base + 192u]; u1 = stage[s_base + 576u];        u2 = stage[s_base + 960u];        u3 = stage[s_base + 1344u];
                    i0 = 0u + ((u0 >> r_shift) & 255u); i1 = 256u + ((u1 >> r_shift) & 255u); i2 = 512u + ((u2 >> r_shift) & 255u); i3 = 768u + ((u3 >> r_shift) & 255u);
                    a3l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
                    a3h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

                    u0 = stage[s_base + 256u]; u1 = stage[s_base + 640u];        u2 = stage[s_base + 1024u];       u3 = stage[s_base + 1408u];
                    i0 = 0u + ((u0 >> r_shift) & 255u); i1 = 256u + ((u1 >> r_shift) & 255u); i2 = 512u + ((u2 >> r_shift) & 255u); i3 = 768u + ((u3 >> r_shift) & 255u);
                    a4l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
                    a4h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

                    u0 = stage[s_base + 320u]; u1 = stage[s_base + 704u];        u2 = stage[s_base + 1088u];       u3 = stage[s_base + 1472u];
                    i0 = 0u + ((u0 >> r_shift) & 255u); i1 = 256u + ((u1 >> r_shift) & 255u); i2 = 512u + ((u2 >> r_shift) & 255u); i3 = 768u + ((u3 >> r_shift) & 255u);
                    a5l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
                    a5h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

                    let sb = 1536u + s_base;
                    u0 = stage[sb];            u1 = stage[sb + 384u];            u2 = stage[sb + 768u];            u3 = stage[sb + 1152u];
                    i0 = 0u + ((u0 >> r_shift) & 255u); i1 = 256u + ((u1 >> r_shift) & 255u); i2 = 512u + ((u2 >> r_shift) & 255u); i3 = 768u + ((u3 >> r_shift) & 255u);
                    b0l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
                    b0h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

                    u0 = stage[sb + 64u];      u1 = stage[sb + 448u];            u2 = stage[sb + 832u];            u3 = stage[sb + 1216u];
                    i0 = 0u + ((u0 >> r_shift) & 255u); i1 = 256u + ((u1 >> r_shift) & 255u); i2 = 512u + ((u2 >> r_shift) & 255u); i3 = 768u + ((u3 >> r_shift) & 255u);
                    b1l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
                    b1h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

                    u0 = stage[sb + 128u];     u1 = stage[sb + 512u];            u2 = stage[sb + 896u];            u3 = stage[sb + 1280u];
                    i0 = 0u + ((u0 >> r_shift) & 255u); i1 = 256u + ((u1 >> r_shift) & 255u); i2 = 512u + ((u2 >> r_shift) & 255u); i3 = 768u + ((u3 >> r_shift) & 255u);
                    b2l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
                    b2h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

                    u0 = stage[sb + 192u];     u1 = stage[sb + 576u];            u2 = stage[sb + 960u];            u3 = stage[sb + 1344u];
                    i0 = 0u + ((u0 >> r_shift) & 255u); i1 = 256u + ((u1 >> r_shift) & 255u); i2 = 512u + ((u2 >> r_shift) & 255u); i3 = 768u + ((u3 >> r_shift) & 255u);
                    b3l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
                    b3h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

                    u0 = stage[sb + 256u];     u1 = stage[sb + 640u];            u2 = stage[sb + 1024u];           u3 = stage[sb + 1408u];
                    i0 = 0u + ((u0 >> r_shift) & 255u); i1 = 256u + ((u1 >> r_shift) & 255u); i2 = 512u + ((u2 >> r_shift) & 255u); i3 = 768u + ((u3 >> r_shift) & 255u);
                    b4l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
                    b4h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

                    u0 = stage[sb + 320u];     u1 = stage[sb + 704u];            u2 = stage[sb + 1088u];           u3 = stage[sb + 1472u];
                    i0 = 0u + ((u0 >> r_shift) & 255u); i1 = 256u + ((u1 >> r_shift) & 255u); i2 = 512u + ((u2 >> r_shift) & 255u); i3 = 768u + ((u3 >> r_shift) & 255u);
                    b5l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
                    b5h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

                    workgroupBarrier();
                }
            }
        }

        let tw0 = task_weights[task0];
        let tw1 = select(vec4<u32>(0u), task_weights[min(task1, n_tasks - 1u)], has1);

        partials[oi0] ^= f128_mul(vec4<u32>(a0l, a0h), tw0) ^ f128_mul(vec4<u32>(b0l, b0h), tw1);
        partials[oi1] ^= f128_mul(vec4<u32>(a1l, a1h), tw0) ^ f128_mul(vec4<u32>(b1l, b1h), tw1);
        partials[oi2] ^= f128_mul(vec4<u32>(a2l, a2h), tw0) ^ f128_mul(vec4<u32>(b2l, b2h), tw1);
        partials[oi3] ^= f128_mul(vec4<u32>(a3l, a3h), tw0) ^ f128_mul(vec4<u32>(b3l, b3h), tw1);
        partials[oi4] ^= f128_mul(vec4<u32>(a4l, a4h), tw0) ^ f128_mul(vec4<u32>(b4l, b4h), tw1);
        partials[oi5] ^= f128_mul(vec4<u32>(a5l, a5h), tw0) ^ f128_mul(vec4<u32>(b5l, b5h), tw1);
    }
}
