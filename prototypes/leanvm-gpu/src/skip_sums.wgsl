// Portable WebGPU (WGSL) `leanVM` `Layer::skip_sums` v5 — Exact `pack_products_v4` Dual-Half Engine!
//
// Combines three breakthroughs:
// 1. F2-linearity of RMFE::embed: extends all 16 raw packs BEFORE embedding using 8 branchless
//    precomputed masks (`k0..k7`) over wave-uniform witness loads (`0` LDS, `0` loops, `0` branches!).
// 2. Exact `pack_products_v4` 4-byte-group batched `SoA64` `M4RI-8` engine (`28 KiB` LDS:
//    `16 KiB` `lut_lo/hi` + `12 KiB` `stage`), cutting barriers 8x (`100` vs `800`/task) and
//    eliminating VGPR spilling by accumulating straight into `partials`!
// 3. Companion `reduce_skip` entry point collapses `n_wg_x * 65 * 48` -> final `65` `F128`s on GPU!

struct SkipParams {
    n_tasks: u32,
    n_wg_x: u32,
    n_blocks_per_seg: u32,
    n_wg_p64: u32,
}

@group(0) @binding(0) var<uniform> params: SkipParams;
@group(0) @binding(1) var<storage, read> seg0_blocks: array<u32>;
@group(0) @binding(2) var<storage, read> seg1_blocks: array<u32>;
@group(0) @binding(3) var<storage, read> global_lut: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> eq_group: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> rmfe_tables: array<u32>;
@group(0) @binding(6) var<storage, read> mix_masks: array<u32>;
@group(0) @binding(7) var<storage, read_write> partials: array<vec4<u32>>; // n_wg_x * 65 * 48

// Exact 28 KiB LDS layout of `pack_products_v4` (123.8 TOPS-bit on RX 9060 XT!)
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

fn make_mask_pair(m: u32, pair_idx: u32) -> u32 {
    let lo = (0u - ((m >> (pair_idx * 2u)) & 1u)) & 0xffffu;
    let hi = (0u - ((m >> (pair_idx * 2u + 1u)) & 1u)) & 0xffff0000u;
    return lo | hi;
}

// Branchless wave-uniform extension of 16 packs at `(use_seg1, blk_base, j, h)` using `k0..k7`!
fn load_ext_u16(
    use_seg1: bool, blk_base: u32, j: u32, h_off: u32,
    k0: u32, k1: u32, k2: u32, k3: u32, k4: u32, k5: u32, k6: u32, k7: u32,
) -> u32 {
    let off = blk_base + j * 16u + h_off;
    var x: u32;
    if (use_seg1) {
        x = (seg1_blocks[off + 0u] & k0) ^ (seg1_blocks[off + 1u] & k1)
          ^ (seg1_blocks[off + 2u] & k2) ^ (seg1_blocks[off + 3u] & k3)
          ^ (seg1_blocks[off + 4u] & k4) ^ (seg1_blocks[off + 5u] & k5)
          ^ (seg1_blocks[off + 6u] & k6) ^ (seg1_blocks[off + 7u] & k7);
    } else {
        x = (seg0_blocks[off + 0u] & k0) ^ (seg0_blocks[off + 1u] & k1)
          ^ (seg0_blocks[off + 2u] & k2) ^ (seg0_blocks[off + 3u] & k3)
          ^ (seg0_blocks[off + 4u] & k4) ^ (seg0_blocks[off + 5u] & k5)
          ^ (seg0_blocks[off + 6u] & k6) ^ (seg0_blocks[off + 7u] & k7);
    }
    return (x ^ (x >> 16u)) & 0xffffu;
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
    let chunk = wid.y; // 0 -> p=0..31, 1 -> p=32..63, 2 -> p=64
    let p_base = chunk * 32u;
    let p_count = select(32u, 1u, chunk == 2u);

    let pl_write = tid & 31u;
    let zb4 = (tid >> 5u) & 3u;
    let h_idx = tid >> 7u; // 0 or 1
    let h_off = h_idx * 8u;
    let stage_wbase = h_idx * 1536u + zb4 * 384u + pl_write;

    let my_mask = select(0u, mix_masks[p_base + pl_write], pl_write < p_count);
    let k0 = make_mask_pair(my_mask, 0u); let k1 = make_mask_pair(my_mask, 1u);
    let k2 = make_mask_pair(my_mask, 2u); let k3 = make_mask_pair(my_mask, 3u);
    let k4 = make_mask_pair(my_mask, 4u); let k5 = make_mask_pair(my_mask, 5u);
    let k6 = make_mask_pair(my_mask, 6u); let k7 = make_mask_pair(my_mask, 7u);

    let s_base = tid >> 2u;
    let byte_idx = tid & 3u;
    let r_shift = byte_idx * 8u;

    let out_base = wid.x * (65u * 48u) + p_base * 48u;
    let ci0 = col_out_idx(s_base + 0u,   byte_idx);
    let ci1 = col_out_idx(s_base + 64u,  byte_idx);
    let ci2 = col_out_idx(s_base + 128u, byte_idx);
    let ci3 = col_out_idx(s_base + 192u, byte_idx);
    let ci4 = col_out_idx(s_base + 256u, byte_idx);
    let ci5 = col_out_idx(s_base + 320u, byte_idx);

    let max_ci = p_count * 48u;
    if (ci0 < max_ci) { partials[out_base + ci0] = vec4<u32>(0u); }
    if (ci1 < max_ci) { partials[out_base + ci1] = vec4<u32>(0u); }
    if (ci2 < max_ci) { partials[out_base + ci2] = vec4<u32>(0u); }
    if (ci3 < max_ci) { partials[out_base + ci3] = vec4<u32>(0u); }
    if (ci4 < max_ci) { partials[out_base + ci4] = vec4<u32>(0u); }
    if (ci5 < max_ci) { partials[out_base + ci5] = vec4<u32>(0u); }

    let n_tasks = params.n_tasks;
    let n_wg_x = params.n_wg_x;
    let n_bps = params.n_blocks_per_seg;

    for (var task: u32 = wid.x; task < n_tasks; task = task + n_wg_x) {
        let use_seg1 = task >= n_bps;
        let local_g = select(task, task - n_bps, use_seg1);
        let blk_base = local_g * 25600u;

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
            for (var x: u32 = 0u; x < 5u; x = x + 1u) {
                let x1 = select(x + 1u, x - 4u, x + 1u >= 5u);
                let x2 = select(x + 2u, x - 3u, x + 2u >= 5u);
                let lane1 = (x1 + 5u * y) * 64u;
                let lane2 = (x2 + 5u * y) * 64u;
                let lane_chunk_base = (x + 5u * y) * 8u;

                for (var z_half: u32 = 0u; z_half < 2u; z_half = z_half + 1u) {
                    let z_base = z_half * 32u + zb4 * 8u;

                    let p0 = clmul24(
                        rmfe_embed(load_ext_u16(use_seg1, blk_base, lane1 + z_base + 0u, h_off, k0, k1, k2, k3, k4, k5, k6, k7)),
                        rmfe_embed(load_ext_u16(use_seg1, blk_base, lane2 + z_base + 0u, h_off, k0, k1, k2, k3, k4, k5, k6, k7)),
                    );
                    let p1 = clmul24(
                        rmfe_embed(load_ext_u16(use_seg1, blk_base, lane1 + z_base + 1u, h_off, k0, k1, k2, k3, k4, k5, k6, k7)),
                        rmfe_embed(load_ext_u16(use_seg1, blk_base, lane2 + z_base + 1u, h_off, k0, k1, k2, k3, k4, k5, k6, k7)),
                    );
                    let p2 = clmul24(
                        rmfe_embed(load_ext_u16(use_seg1, blk_base, lane1 + z_base + 2u, h_off, k0, k1, k2, k3, k4, k5, k6, k7)),
                        rmfe_embed(load_ext_u16(use_seg1, blk_base, lane2 + z_base + 2u, h_off, k0, k1, k2, k3, k4, k5, k6, k7)),
                    );
                    let p3 = clmul24(
                        rmfe_embed(load_ext_u16(use_seg1, blk_base, lane1 + z_base + 3u, h_off, k0, k1, k2, k3, k4, k5, k6, k7)),
                        rmfe_embed(load_ext_u16(use_seg1, blk_base, lane2 + z_base + 3u, h_off, k0, k1, k2, k3, k4, k5, k6, k7)),
                    );
                    let p4 = clmul24(
                        rmfe_embed(load_ext_u16(use_seg1, blk_base, lane1 + z_base + 4u, h_off, k0, k1, k2, k3, k4, k5, k6, k7)),
                        rmfe_embed(load_ext_u16(use_seg1, blk_base, lane2 + z_base + 4u, h_off, k0, k1, k2, k3, k4, k5, k6, k7)),
                    );
                    let p5 = clmul24(
                        rmfe_embed(load_ext_u16(use_seg1, blk_base, lane1 + z_base + 5u, h_off, k0, k1, k2, k3, k4, k5, k6, k7)),
                        rmfe_embed(load_ext_u16(use_seg1, blk_base, lane2 + z_base + 5u, h_off, k0, k1, k2, k3, k4, k5, k6, k7)),
                    );
                    let p6 = clmul24(
                        rmfe_embed(load_ext_u16(use_seg1, blk_base, lane1 + z_base + 6u, h_off, k0, k1, k2, k3, k4, k5, k6, k7)),
                        rmfe_embed(load_ext_u16(use_seg1, blk_base, lane2 + z_base + 6u, h_off, k0, k1, k2, k3, k4, k5, k6, k7)),
                    );
                    let p7 = clmul24(
                        rmfe_embed(load_ext_u16(use_seg1, blk_base, lane1 + z_base + 7u, h_off, k0, k1, k2, k3, k4, k5, k6, k7)),
                        rmfe_embed(load_ext_u16(use_seg1, blk_base, lane2 + z_base + 7u, h_off, k0, k1, k2, k3, k4, k5, k6, k7)),
                    );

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

                    let c_base = lane_chunk_base + z_half * 4u;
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

        let eq0 = eq_group[task * 2u];
        let eq1 = eq_group[task * 2u + 1u];
        if (ci0 < max_ci) { partials[out_base + ci0] ^= f128_mul(vec4<u32>(a0l, a0h), eq0) ^ f128_mul(vec4<u32>(b0l, b0h), eq1); }
        if (ci1 < max_ci) { partials[out_base + ci1] ^= f128_mul(vec4<u32>(a1l, a1h), eq0) ^ f128_mul(vec4<u32>(b1l, b1h), eq1); }
        if (ci2 < max_ci) { partials[out_base + ci2] ^= f128_mul(vec4<u32>(a2l, a2h), eq0) ^ f128_mul(vec4<u32>(b2l, b2h), eq1); }
        if (ci3 < max_ci) { partials[out_base + ci3] ^= f128_mul(vec4<u32>(a3l, a3h), eq0) ^ f128_mul(vec4<u32>(b3l, b3h), eq1); }
        if (ci4 < max_ci) { partials[out_base + ci4] ^= f128_mul(vec4<u32>(a4l, a4h), eq0) ^ f128_mul(vec4<u32>(b4l, b4h), eq1); }
        if (ci5 < max_ci) { partials[out_base + ci5] ^= f128_mul(vec4<u32>(a5l, a5h), eq0) ^ f128_mul(vec4<u32>(b5l, b5h), eq1); }
    }
}

// Fast dedicated kernel for the single 65th mixed point `p = 64` (all 16 packs XORed -> mask = 0xffff!).
// Runs in < 0.8 ms instead of wasting a full 3rd chunk (saves ~18 ms/layer = 216 ms across 12 layers!).
fn load_xor_all_u16(use_seg1: bool, blk_base: u32, j: u32, h_off: u32) -> u32 {
    let off = blk_base + j * 16u + h_off;
    var x: u32;
    if (use_seg1) {
        x = seg1_blocks[off + 0u] ^ seg1_blocks[off + 1u] ^ seg1_blocks[off + 2u] ^ seg1_blocks[off + 3u]
          ^ seg1_blocks[off + 4u] ^ seg1_blocks[off + 5u] ^ seg1_blocks[off + 6u] ^ seg1_blocks[off + 7u];
    } else {
        x = seg0_blocks[off + 0u] ^ seg0_blocks[off + 1u] ^ seg0_blocks[off + 2u] ^ seg0_blocks[off + 3u]
          ^ seg0_blocks[off + 4u] ^ seg0_blocks[off + 5u] ^ seg0_blocks[off + 6u] ^ seg0_blocks[off + 7u];
    }
    return (x ^ (x >> 16u)) & 0xffffu;
}

@compute @workgroup_size(64)
fn skip_p64(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x; // 0..63 (active output bits: 0..46)
    let n_tasks = params.n_tasks;
    let n_wg_p64 = params.n_wg_p64;
    let n_bps = params.n_blocks_per_seg;

    let out_idx = wid.x * (65u * 48u) + 64u * 48u + tid;
    var total = vec4<u32>(0u);

    // 64 threads = 2 halves (h=tid>>5) x 4 byte-groups (zb4=(tid>>3)&3) x 8 z-values (lz=tid&7)!
    let h_idx = tid >> 5u;        // 0..1
    let h_off = h_idx * 8u;
    let zb4   = (tid >> 3u) & 3u; // 0..3
    let lz    = tid & 7u;         // 0..7

    for (var task: u32 = wid.x; task < n_tasks; task = task + n_wg_p64) {
        let use_seg1 = task >= n_bps;
        let local_g = select(task, task - n_bps, use_seg1);
        let blk_base = local_g * 25600u;

        var al = vec2<u32>(0u); var ah = vec2<u32>(0u);
        var bl = vec2<u32>(0u); var bh = vec2<u32>(0u);

        for (var y: u32 = 0u; y < 5u; y = y + 1u) {
            for (var x: u32 = 0u; x < 5u; x = x + 1u) {
                let x1 = select(x + 1u, x - 4u, x + 1u >= 5u);
                let x2 = select(x + 2u, x - 3u, x + 2u >= 5u);
                let lane1 = (x1 + 5u * y) * 64u;
                let lane2 = (x2 + 5u * y) * 64u;
                let lane_chunk_base = (x + 5u * y) * 8u;

                for (var z_half: u32 = 0u; z_half < 2u; z_half = z_half + 1u) {
                    let z = z_half * 32u + zb4 * 8u + lz;
                    let prod = clmul24(
                        rmfe_embed(load_xor_all_u16(use_seg1, blk_base, lane1 + z, h_off)),
                        rmfe_embed(load_xor_all_u16(use_seg1, blk_base, lane2 + z, h_off)),
                    );
                    stage[tid * 2u + 0u] = prod.x;
                    stage[tid * 2u + 1u] = prod.y;

                    // Load 4 x 256 LUT entries using 64 threads (16 entries/thread)
                    let c_base = lane_chunk_base + z_half * 4u;
                    for (var k: u32 = 0u; k < 16u; k = k + 1u) {
                        let idx = k * 64u + tid;
                        let v = global_lut[c_base * 256u + idx];
                        lut_lo[idx] = v.xy;
                        lut_hi[idx] = v.zw;
                    }
                    workgroupBarrier();

                    if (tid < 47u) {
                        let w_sel = select(0u, 1u, tid >= 32u);
                        let bit_sh = select(tid, tid - 32u, tid >= 32u);
                        for (var zb: u32 = 0u; zb < 4u; zb = zb + 1u) {
                            var m0 = 0u;
                            var m1 = 0u;
                            for (var z_i: u32 = 0u; z_i < 8u; z_i = z_i + 1u) {
                                let b0 = (stage[((0u * 32u + zb * 8u + z_i) * 2u) + w_sel] >> bit_sh) & 1u;
                                let b1 = (stage[((1u * 32u + zb * 8u + z_i) * 2u) + w_sel] >> bit_sh) & 1u;
                                m0 |= b0 << z_i;
                                m1 |= b1 << z_i;
                            }
                            al ^= lut_lo[zb * 256u + m0]; ah ^= lut_hi[zb * 256u + m0];
                            bl ^= lut_lo[zb * 256u + m1]; bh ^= lut_hi[zb * 256u + m1];
                        }
                    }
                    workgroupBarrier();
                }
            }
        }

        if (tid < 47u) {
            let eq0 = eq_group[task * 2u];
            let eq1 = eq_group[task * 2u + 1u];
            total ^= f128_mul(vec4<u32>(al, ah), eq0) ^ f128_mul(vec4<u32>(bl, bh), eq1);
        }
    }
    if (tid < 48u) {
        partials[out_idx] = total;
    }
}

// Companion GPU reduction: sums partials and evaluates `sum_{c=0..46} s^c * acc[p][c]` -> 65 F128s!
@group(0) @binding(1) var<storage, read> red_partials: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> s_pows: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> red_out: array<vec4<u32>>; // 65 F128s

@compute @workgroup_size(64)
fn reduce_skip(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let p = wid.x; // 0..64
    let c = lid.x; // 0..63 (active: 0..46)
    var acc = vec4<u32>(0u);
    if (c < 47u) {
        let n_wg = select(params.n_wg_x, params.n_wg_p64, p == 64u);
        let p_off = p * 48u + c;
        for (var w: u32 = 0u; w < n_wg; w = w + 1u) {
            acc ^= red_partials[w * (65u * 48u) + p_off];
        }
        acc = f128_mul(acc, s_pows[c]);
    }
    // Reuse `lut_lo` / `lut_hi` (first 64 entries) for 64->1 tree reduction
    lut_lo[c] = acc.xy;
    lut_hi[c] = acc.zw;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (c < s) {
            lut_lo[c] ^= lut_lo[c + s];
            lut_hi[c] ^= lut_hi[c + s];
        }
        workgroupBarrier();
    }
    if (c == 0u) {
        red_out[p] = vec4<u32>(lut_lo[0], lut_hi[0]);
    }
}
