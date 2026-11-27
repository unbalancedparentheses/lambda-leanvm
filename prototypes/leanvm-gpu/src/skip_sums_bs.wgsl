// Portable WebGPU (WGSL) `leanVM` `Layer::skip_sums` v9 — Schoolbook 4-Point Packed 15.9 KiB LDS Bit-Sliced GF(2^8) CRT!
//
// Combines every winning optimization from v1..v8:
// 1. 4 CRT points x 8 z-slices packed directly into ONE 32-bit word (`gf256_mul_bs` & `clmul8_bs_add`
//    operate on all 4 CRT points simultaneously — ZERO Step A2b repack, ZERO Step A4 copy, ZERO `s_res`!).
// 2. Schoolbook `clmul8_bs_add` (maps natively to RDNA 4 3-input `v_xor3_b32` / CUDA `LOP3.LUT`!).
// 3. `wid.x = batch (0..5), wid.y = wg_t`: schedules all 6 CRT batches for the SAME task concurrently
//    to keep the 100 KiB witness block hot in L3 cache!
// 4. Zero-bank-conflict `s_f` (`H_STRIDE = 1744`), 100% Wave32-uniform Phase A, fused `p = 64` (1 kernel launch!),
//    total LDS = `15.94 KiB <= 16 KiB` -> 4 WGs/CU (100% portable core WebGPU!).

struct SkipBsParams {
    n_tasks: u32,
    n_wg_t: u32,
    n_blocks_per_seg: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: SkipBsParams;
@group(0) @binding(1) var<storage, read> seg0_blocks: array<u32>;
@group(0) @binding(2) var<storage, read> seg1_blocks: array<u32>;
@group(0) @binding(3) var<storage, read> eval24_tables: array<u32>; // 24 * 512 u32s
@group(0) @binding(4) var<storage, read> weight_bs: array<u32>;     // 6 * 5 * 8 * 5 * 8 u32s (38.4 KiB!)
@group(0) @binding(5) var<storage, read> crt_eval_s: array<vec4<u32>>; // 24 * 256 F128s
@group(0) @binding(6) var<storage, read> eq_group: array<vec4<u32>>;   // (2 * n_tasks) F128s
@group(0) @binding(7) var<storage, read_write> partials: array<vec4<u32>>; // (n_wg_t * 6) * 65

// Total LDS = 2.05 + 13.89 = 15.94 KiB <= 16 KiB!
var<workgroup> s_eval: array<u32, 512>;
var<workgroup> s_f: array<u32, 3472>;

const H_STRIDE: u32 = 1744u; // 6 * 288 + 16 (zero bank conflicts across h=0,1!)
const SUB_A: array<u32, 4> = array<u32, 4>(0u, 2u, 0u, 1u);
const SUB_B: array<u32, 4> = array<u32, 4>(1u, 3u, 2u, 3u);

struct B8 { lo: vec4<u32>, hi: vec4<u32> }
struct B15 { w0: vec4<u32>, w1: vec4<u32>, w2: vec4<u32>, w3: vec4<u32> }

fn eval_u16_x4(u: u32) -> u32 {
    return s_eval[u & 255u] ^ s_eval[256u + (u >> 8u)];
}

fn transpose_8x32_x4(
    v0: u32, v1: u32, v2: u32, v3: u32, v4: u32, v5: u32, v6: u32, v7: u32,
) -> B8 {
    var x0 = v0; var x1 = v1; var x2 = v2; var x3 = v3;
    var x4 = v4; var x5 = v5; var x6 = v6; var x7 = v7;
    var t: u32;
    t = ((x0 >> 1u) ^ x1) & 0x55555555u; x1 ^= t; x0 ^= (t << 1u);
    t = ((x2 >> 1u) ^ x3) & 0x55555555u; x3 ^= t; x2 ^= (t << 1u);
    t = ((x4 >> 1u) ^ x5) & 0x55555555u; x5 ^= t; x4 ^= (t << 1u);
    t = ((x6 >> 1u) ^ x7) & 0x55555555u; x7 ^= t; x6 ^= (t << 1u);

    t = ((x0 >> 2u) ^ x2) & 0x33333333u; x2 ^= t; x0 ^= (t << 2u);
    t = ((x1 >> 2u) ^ x3) & 0x33333333u; x3 ^= t; x1 ^= (t << 2u);
    t = ((x4 >> 2u) ^ x6) & 0x33333333u; x6 ^= t; x4 ^= (t << 2u);
    t = ((x5 >> 2u) ^ x7) & 0x33333333u; x7 ^= t; x5 ^= (t << 2u);

    t = ((x0 >> 4u) ^ x4) & 0x0f0f0f0fu; x4 ^= t; x0 ^= (t << 4u);
    t = ((x1 >> 4u) ^ x5) & 0x0f0f0f0fu; x5 ^= t; x1 ^= (t << 4u);
    t = ((x2 >> 4u) ^ x6) & 0x0f0f0f0fu; x6 ^= t; x2 ^= (t << 4u);
    t = ((x3 >> 4u) ^ x7) & 0x0f0f0f0fu; x7 ^= t; x3 ^= (t << 4u);
    return B8(vec4<u32>(x0, x1, x2, x3), vec4<u32>(x4, x5, x6, x7));
}

fn load_lane_x4(use_seg1: bool, blk_base: u32, lane_j0: u32, h_off: u32, q: u32) -> B8 {
    let q_word = h_off + (q >> 1u);
    let q_sh = (q & 1u) * 16u;
    let base = blk_base + lane_j0 * 16u + q_word;
    var w0: u32; var w1: u32; var w2: u32; var w3: u32;
    var w4: u32; var w5: u32; var w6: u32; var w7: u32;
    if (use_seg1) {
        w0 = seg1_blocks[base + 0u];   w1 = seg1_blocks[base + 16u];
        w2 = seg1_blocks[base + 32u];  w3 = seg1_blocks[base + 48u];
        w4 = seg1_blocks[base + 64u];  w5 = seg1_blocks[base + 80u];
        w6 = seg1_blocks[base + 96u];  w7 = seg1_blocks[base + 112u];
    } else {
        w0 = seg0_blocks[base + 0u];   w1 = seg0_blocks[base + 16u];
        w2 = seg0_blocks[base + 32u];  w3 = seg0_blocks[base + 48u];
        w4 = seg0_blocks[base + 64u];  w5 = seg0_blocks[base + 80u];
        w6 = seg0_blocks[base + 96u];  w7 = seg0_blocks[base + 112u];
    }
    return transpose_8x32_x4(
        eval_u16_x4((w0 >> q_sh) & 0xffffu),
        eval_u16_x4((w1 >> q_sh) & 0xffffu),
        eval_u16_x4((w2 >> q_sh) & 0xffffu),
        eval_u16_x4((w3 >> q_sh) & 0xffffu),
        eval_u16_x4((w4 >> q_sh) & 0xffffu),
        eval_u16_x4((w5 >> q_sh) & 0xffffu),
        eval_u16_x4((w6 >> q_sh) & 0xffffu),
        eval_u16_x4((w7 >> q_sh) & 0xffffu),
    );
}

fn store_b8(h: u32, fac: u32, slot: u32, v: B8) {
    let b = h * H_STRIDE + fac * 288u + slot;
    s_f[b + 0u]   = v.lo.x; s_f[b + 36u]  = v.lo.y; s_f[b + 72u]  = v.lo.z; s_f[b + 108u] = v.lo.w;
    s_f[b + 144u] = v.hi.x; s_f[b + 180u] = v.hi.y; s_f[b + 216u] = v.hi.z; s_f[b + 252u] = v.hi.w;
}

fn gf256_mul_bs(a: B8, b: B8) -> B8 {
    let a0 = a.lo.x; let a1 = a.lo.y; let a2 = a.lo.z; let a3 = a.lo.w;
    let a4 = a.hi.x; let a5 = a.hi.y; let a6 = a.hi.z; let a7 = a.hi.w;
    let b0 = b.lo.x; let b1 = b.lo.y; let b2 = b.lo.z; let b3 = b.lo.w;
    let b4 = b.hi.x; let b5 = b.hi.y; let b6 = b.hi.z; let b7 = b.hi.w;

    let r0  = (a0 & b0);
    let r1  = (a0 & b1) ^ (a1 & b0);
    let r2  = (a0 & b2) ^ (a1 & b1) ^ (a2 & b0);
    let r3  = (a0 & b3) ^ (a1 & b2) ^ (a2 & b1) ^ (a3 & b0);
    let r4  = (a0 & b4) ^ (a1 & b3) ^ (a2 & b2) ^ (a3 & b1) ^ (a4 & b0);
    let r5  = (a0 & b5) ^ (a1 & b4) ^ (a2 & b3) ^ (a3 & b2) ^ (a4 & b1) ^ (a5 & b0);
    let r6  = (a0 & b6) ^ (a1 & b5) ^ (a2 & b4) ^ (a3 & b3) ^ (a4 & b2) ^ (a5 & b1) ^ (a6 & b0);
    let r7  = (a0 & b7) ^ (a1 & b6) ^ (a2 & b5) ^ (a3 & b4) ^ (a4 & b3) ^ (a5 & b2) ^ (a6 & b1) ^ (a7 & b0);
    let r8  = (a1 & b7) ^ (a2 & b6) ^ (a3 & b5) ^ (a4 & b4) ^ (a5 & b3) ^ (a6 & b2) ^ (a7 & b1);
    let r9  = (a2 & b7) ^ (a3 & b6) ^ (a4 & b5) ^ (a5 & b4) ^ (a6 & b3) ^ (a7 & b2);
    let r10 = (a3 & b7) ^ (a4 & b6) ^ (a5 & b5) ^ (a6 & b4) ^ (a7 & b3);
    let r11 = (a4 & b7) ^ (a5 & b6) ^ (a6 & b5) ^ (a7 & b4);
    let r12 = (a5 & b7) ^ (a6 & b6) ^ (a7 & b5);
    let r13 = (a6 & b7) ^ (a7 & b6);
    let r14 = (a7 & b7);

    let h10 = r10 ^ r14;
    let h9  = r9  ^ r14 ^ r13;
    let h8  = r8  ^ r13 ^ r12;
    return B8(
        vec4<u32>(
            r0 ^ h8,
            r1 ^ h9 ^ h8,
            r2 ^ h10 ^ h9,
            r3 ^ r11 ^ h10 ^ h8,
        ),
        vec4<u32>(
            r4 ^ r12 ^ r11 ^ h9 ^ h8,
            r5 ^ r13 ^ r12 ^ h10 ^ h9,
            r6 ^ r14 ^ r13 ^ r11 ^ h10,
            r7 ^ r14 ^ r12 ^ r11,
        ),
    );
}

fn clmul8_bs_add(acc: B15, a: B8, b: B8) -> B15 {
    let a0 = a.lo.x; let a1 = a.lo.y; let a2 = a.lo.z; let a3 = a.lo.w;
    let a4 = a.hi.x; let a5 = a.hi.y; let a6 = a.hi.z; let a7 = a.hi.w;
    let b0 = b.lo.x; let b1 = b.lo.y; let b2 = b.lo.z; let b3 = b.lo.w;
    let b4 = b.hi.x; let b5 = b.hi.y; let b6 = b.hi.z; let b7 = b.hi.w;

    return B15(
        vec4<u32>(
            acc.w0.x ^ (a0 & b0),
            acc.w0.y ^ (a0 & b1) ^ (a1 & b0),
            acc.w0.z ^ (a0 & b2) ^ (a1 & b1) ^ (a2 & b0),
            acc.w0.w ^ (a0 & b3) ^ (a1 & b2) ^ (a2 & b1) ^ (a3 & b0),
        ),
        vec4<u32>(
            acc.w1.x ^ (a0 & b4) ^ (a1 & b3) ^ (a2 & b2) ^ (a3 & b1) ^ (a4 & b0),
            acc.w1.y ^ (a0 & b5) ^ (a1 & b4) ^ (a2 & b3) ^ (a3 & b2) ^ (a4 & b1) ^ (a5 & b0),
            acc.w1.z ^ (a0 & b6) ^ (a1 & b5) ^ (a2 & b4) ^ (a3 & b3) ^ (a4 & b2) ^ (a5 & b1) ^ (a6 & b0),
            acc.w1.w ^ (a0 & b7) ^ (a1 & b6) ^ (a2 & b5) ^ (a3 & b4) ^ (a4 & b3) ^ (a5 & b2) ^ (a6 & b1) ^ (a7 & b0),
        ),
        vec4<u32>(
            acc.w2.x ^ (a1 & b7) ^ (a2 & b6) ^ (a3 & b5) ^ (a4 & b4) ^ (a5 & b3) ^ (a6 & b2) ^ (a7 & b1),
            acc.w2.y ^ (a2 & b7) ^ (a3 & b6) ^ (a4 & b5) ^ (a5 & b4) ^ (a6 & b3) ^ (a7 & b2),
            acc.w2.z ^ (a3 & b7) ^ (a4 & b6) ^ (a5 & b5) ^ (a6 & b4) ^ (a7 & b3),
            acc.w2.w ^ (a4 & b7) ^ (a5 & b6) ^ (a6 & b5) ^ (a7 & b4),
        ),
        vec4<u32>(
            acc.w3.x ^ (a5 & b7) ^ (a6 & b6) ^ (a7 & b5),
            acc.w3.y ^ (a6 & b7) ^ (a7 & b6),
            acc.w3.z ^ (a7 & b7),
            0u,
        ),
    );
}

fn load_w_bs(w_base: u32, x: u32) -> B8 {
    let b = w_base + x * 8u;
    return B8(
        vec4<u32>(weight_bs[b + 0u], weight_bs[b + 1u], weight_bs[b + 2u], weight_bs[b + 3u]),
        vec4<u32>(weight_bs[b + 4u], weight_bs[b + 5u], weight_bs[b + 6u], weight_bs[b + 7u]),
    );
}

fn load_mixed_f(h: u32, fac: u32, p_kind: u32, s0: u32, s1: u32) -> B8 {
    let fbase = h * H_STRIDE + fac * 288u;
    if (p_kind == 0u) {
        let b = fbase + s0;
        return B8(
            vec4<u32>(s_f[b + 0u],   s_f[b + 36u],  s_f[b + 72u],  s_f[b + 108u]),
            vec4<u32>(s_f[b + 144u], s_f[b + 180u], s_f[b + 216u], s_f[b + 252u]),
        );
    } else if (p_kind == 1u) {
        let b0 = fbase + s0;
        let b1 = fbase + s1;
        return B8(
            vec4<u32>(
                s_f[b0 + 0u]   ^ s_f[b1 + 0u],
                s_f[b0 + 36u]  ^ s_f[b1 + 36u],
                s_f[b0 + 72u]  ^ s_f[b1 + 72u],
                s_f[b0 + 108u] ^ s_f[b1 + 108u],
            ),
            vec4<u32>(
                s_f[b0 + 144u] ^ s_f[b1 + 144u],
                s_f[b0 + 180u] ^ s_f[b1 + 180u],
                s_f[b0 + 216u] ^ s_f[b1 + 216u],
                s_f[b0 + 252u] ^ s_f[b1 + 252u],
            ),
        );
    } else {
        let b = fbase + s0;
        return B8(
            vec4<u32>(
                s_f[b + 0u]   ^ s_f[b + 1u]   ^ s_f[b + 2u]   ^ s_f[b + 3u],
                s_f[b + 36u]  ^ s_f[b + 37u]  ^ s_f[b + 38u]  ^ s_f[b + 39u],
                s_f[b + 72u]  ^ s_f[b + 73u]  ^ s_f[b + 74u]  ^ s_f[b + 75u],
                s_f[b + 108u] ^ s_f[b + 109u] ^ s_f[b + 110u] ^ s_f[b + 111u],
            ),
            vec4<u32>(
                s_f[b + 144u] ^ s_f[b + 145u] ^ s_f[b + 146u] ^ s_f[b + 147u],
                s_f[b + 180u] ^ s_f[b + 181u] ^ s_f[b + 182u] ^ s_f[b + 183u],
                s_f[b + 216u] ^ s_f[b + 217u] ^ s_f[b + 218u] ^ s_f[b + 219u],
                s_f[b + 252u] ^ s_f[b + 253u] ^ s_f[b + 254u] ^ s_f[b + 255u],
            ),
        );
    }
}

fn load_p64_f(h: u32, fac: u32) -> B8 {
    let b = h * H_STRIDE + fac * 288u + 32u;
    return B8(
        vec4<u32>(
            s_f[b + 0u]   ^ s_f[b + 1u]   ^ s_f[b + 2u]   ^ s_f[b + 3u],
            s_f[b + 36u]  ^ s_f[b + 37u]  ^ s_f[b + 38u]  ^ s_f[b + 39u],
            s_f[b + 72u]  ^ s_f[b + 73u]  ^ s_f[b + 74u]  ^ s_f[b + 75u],
            s_f[b + 108u] ^ s_f[b + 109u] ^ s_f[b + 110u] ^ s_f[b + 111u],
        ),
        vec4<u32>(
            s_f[b + 144u] ^ s_f[b + 145u] ^ s_f[b + 146u] ^ s_f[b + 147u],
            s_f[b + 180u] ^ s_f[b + 181u] ^ s_f[b + 182u] ^ s_f[b + 183u],
            s_f[b + 216u] ^ s_f[b + 217u] ^ s_f[b + 218u] ^ s_f[b + 219u],
            s_f[b + 252u] ^ s_f[b + 253u] ^ s_f[b + 254u] ^ s_f[b + 255u],
        ),
    );
}

fn byte_parity(v_in: u32) -> u32 {
    var v = v_in ^ (v_in >> 4u);
    v ^= (v >> 2u);
    v ^= (v >> 1u);
    return v & 0x01010101u;
}

fn red_gf256(p15: u32) -> u32 {
    let hi = p15 >> 8u;
    let h1 = hi ^ (hi << 1u) ^ (hi << 3u) ^ (hi << 4u);
    let hi2 = h1 >> 8u;
    return (p15 ^ h1 ^ hi2 ^ (hi2 << 1u) ^ (hi2 << 3u) ^ (hi2 << 4u)) & 255u;
}

fn eval_crt_x4(acc: B15, pt_base: u32) -> vec4<u32> {
    let lo = (byte_parity(acc.w0.x) << 0u) | (byte_parity(acc.w0.y) << 1u)
           | (byte_parity(acc.w0.z) << 2u) | (byte_parity(acc.w0.w) << 3u)
           | (byte_parity(acc.w1.x) << 4u) | (byte_parity(acc.w1.y) << 5u)
           | (byte_parity(acc.w1.z) << 6u) | (byte_parity(acc.w1.w) << 7u);
    let hi = (byte_parity(acc.w2.x) << 0u) | (byte_parity(acc.w2.y) << 1u)
           | (byte_parity(acc.w2.z) << 2u) | (byte_parity(acc.w2.w) << 3u)
           | (byte_parity(acc.w3.x) << 4u) | (byte_parity(acc.w3.y) << 5u)
           | (byte_parity(acc.w3.z) << 6u);
    let r0 = red_gf256(((lo >> 0u)  & 255u) | (((hi >> 0u)  & 127u) << 8u));
    let r1 = red_gf256(((lo >> 8u)  & 255u) | (((hi >> 8u)  & 127u) << 8u));
    let r2 = red_gf256(((lo >> 16u) & 255u) | (((hi >> 16u) & 127u) << 8u));
    let r3 = red_gf256(((lo >> 24u) & 255u) | (((hi >> 24u) & 127u) << 8u));
    return crt_eval_s[(pt_base + 0u) * 256u + r0]
         ^ crt_eval_s[(pt_base + 1u) * 256u + r1]
         ^ crt_eval_s[(pt_base + 2u) * 256u + r2]
         ^ crt_eval_s[(pt_base + 3u) * 256u + r3];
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

// Dispatch: `(6, n_wg_t, 1)` so all 6 batches share the same task hot in L3 cache!
@compute @workgroup_size(128)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let batch = wid.x;
    let wg_t = wid.y;
    let pt_base = batch * 4u;

    let e0_src = (pt_base + 0u) * 512u;
    let e1_src = (pt_base + 1u) * 512u;
    let e2_src = (pt_base + 2u) * 512u;
    let e3_src = (pt_base + 3u) * 512u;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let i = k * 128u + tid;
        s_eval[i] = eval24_tables[e0_src + i]
                  | (eval24_tables[e1_src + i] << 8u)
                  | (eval24_tables[e2_src + i] << 16u)
                  | (eval24_tables[e3_src + i] << 24u);
    }
    workgroupBarrier();

    let a_sub = tid >> 5u;
    let a_h   = (tid >> 4u) & 1u;
    let a_q   = tid & 15u;
    let a_hoff = a_h * 8u;

    let q_h  = tid >> 6u;
    let q_b  = (tid >> 3u) & 7u;
    let q_l  = (tid >> 1u) & 3u;
    let q_fg = tid & 1u;

    let b_h = tid >> 6u;
    let b_p = tid & 63u;

    var p_kind: u32 = 0u;
    var s0: u32 = 0u;
    var s1: u32 = 0u;
    if (b_p < 20u) {
        p_kind = 0u;
        s0 = 16u + b_p;
    } else if (b_p < 56u) {
        p_kind = 1u;
        let m = b_p - 20u;
        let kb = (m >> 2u) * 4u;
        let sub = m & 3u;
        s0 = kb + SUB_A[sub];
        s1 = kb + SUB_B[sub];
    } else {
        p_kind = 2u;
        s0 = (b_p - 56u) * 4u;
    }

    let n_tasks = params.n_tasks;
    let n_wg_t = params.n_wg_t;
    let n_bps = params.n_blocks_per_seg;
    let w_batch_base = batch * 1600u;

    var total_f128 = vec4<u32>(0u);
    var total_p64  = vec4<u32>(0u);

    for (var task: u32 = wg_t; task < n_tasks; task = task + n_wg_t) {
        let use_seg1 = task >= n_bps;
        let local_g = select(task, task - n_bps, use_seg1);
        let blk_base = local_g * 25600u;

        var acc_p   = B15(vec4<u32>(0u), vec4<u32>(0u), vec4<u32>(0u), vec4<u32>(0u));
        var acc_p64 = B15(vec4<u32>(0u), vec4<u32>(0u), vec4<u32>(0u), vec4<u32>(0u));

        for (var y: u32 = 0u; y < 5u; y = y + 1u) {
            let y_lane = y * 5u;
            for (var zc: u32 = 0u; zc < 8u; zc = zc + 1u) {
                let z0 = zc * 8u;
                let w_base = w_batch_base + (y * 8u + zc) * 40u;

                if (a_sub == 0u) {
                    let e0 = load_lane_x4(use_seg1, blk_base, (y_lane + 0u) * 64u + z0, a_hoff, a_q);
                    let e2 = load_lane_x4(use_seg1, blk_base, (y_lane + 2u) * 64u + z0, a_hoff, a_q);
                    let p3 = gf256_mul_bs(load_w_bs(w_base, 3u), e0);
                    store_b8(a_h, 0u, a_q, e2);
                    store_b8(a_h, 4u, a_q, e0);
                    store_b8(a_h, 3u, a_q, p3);
                } else if (a_sub == 1u) {
                    let e1 = load_lane_x4(use_seg1, blk_base, (y_lane + 1u) * 64u + z0, a_hoff, a_q);
                    let p0 = gf256_mul_bs(load_w_bs(w_base, 0u), e1);
                    let c2 = gf256_mul_bs(load_w_bs(w_base, 4u), e1);
                    store_b8(a_h, 1u, a_q, p0);
                    store_b8(a_h, 5u, a_q, c2);
                } else if (a_sub == 2u) {
                    let e3 = load_lane_x4(use_seg1, blk_base, (y_lane + 3u) * 64u + z0, a_hoff, a_q);
                    let p1 = gf256_mul_bs(load_w_bs(w_base, 1u), e3);
                    let p2 = gf256_mul_bs(load_w_bs(w_base, 2u), e3);
                    store_b8(a_h, 1u, 16u + a_q, p1);
                    store_b8(a_h, 3u, 16u + a_q, p2);
                } else {
                    let e4 = load_lane_x4(use_seg1, blk_base, (y_lane + 4u) * 64u + z0, a_hoff, a_q);
                    store_b8(a_h, 2u, a_q, e4);
                }
                workgroupBarrier();

                for (var df: u32 = 0u; df < 3u; df = df + 1u) {
                    let fac = q_fg * 3u + df;
                    let fb = q_h * H_STRIDE + (fac * 8u + q_b) * 36u;
                    var v0 = s_f[fb + 0u  + q_l];
                    var v1 = s_f[fb + 4u  + q_l];
                    var v2 = s_f[fb + 8u  + q_l];
                    var v3 = s_f[fb + 12u + q_l];
                    if (fac == 1u || fac == 3u) {
                        v0 ^= s_f[fb + 16u + q_l];
                        v1 ^= s_f[fb + 20u + q_l];
                        v2 ^= s_f[fb + 24u + q_l];
                        v3 ^= s_f[fb + 28u + q_l];
                        s_f[fb + 0u  + q_l] = v0;
                        s_f[fb + 4u  + q_l] = v1;
                        s_f[fb + 8u  + q_l] = v2;
                        s_f[fb + 12u + q_l] = v3;
                    }
                    let w4 = v0 ^ v1;
                    let w5 = v2 ^ v3;
                    s_f[fb + 16u + q_l] = w4;
                    s_f[fb + 20u + q_l] = w5;
                    s_f[fb + 24u + q_l] = v0 ^ v2;
                    s_f[fb + 28u + q_l] = v1 ^ v3;
                    s_f[fb + 32u + q_l] = w4 ^ w5;
                }
                workgroupBarrier();

                let f0 = load_mixed_f(b_h, 0u, p_kind, s0, s1);
                let f1 = load_mixed_f(b_h, 1u, p_kind, s0, s1);
                acc_p = clmul8_bs_add(acc_p, f0, f1);
                let f2 = load_mixed_f(b_h, 2u, p_kind, s0, s1);
                let f3 = load_mixed_f(b_h, 3u, p_kind, s0, s1);
                acc_p = clmul8_bs_add(acc_p, f2, f3);
                let f4 = load_mixed_f(b_h, 4u, p_kind, s0, s1);
                let f5 = load_mixed_f(b_h, 5u, p_kind, s0, s1);
                acc_p = clmul8_bs_add(acc_p, f4, f5);

                if (b_p == 0u) {
                    acc_p64 = clmul8_bs_add(acc_p64, load_p64_f(b_h, 0u), load_p64_f(b_h, 1u));
                    acc_p64 = clmul8_bs_add(acc_p64, load_p64_f(b_h, 2u), load_p64_f(b_h, 3u));
                    acc_p64 = clmul8_bs_add(acc_p64, load_p64_f(b_h, 4u), load_p64_f(b_h, 5u));
                }
                workgroupBarrier();
            }
        }

        let eq = eq_group[task * 2u + b_h];
        total_f128 ^= f128_mul(eval_crt_x4(acc_p, pt_base), eq);
        if (b_p == 0u) {
            total_p64 ^= f128_mul(eval_crt_x4(acc_p64, pt_base), eq);
        }
    }

    if (b_h == 1u) {
        let sb = b_p * 4u;
        s_f[sb + 0u] = total_f128.x;
        s_f[sb + 1u] = total_f128.y;
        s_f[sb + 2u] = total_f128.z;
        s_f[sb + 3u] = total_f128.w;
        if (b_p == 0u) {
            s_f[256u] = total_p64.x;
            s_f[257u] = total_p64.y;
            s_f[258u] = total_p64.z;
            s_f[259u] = total_p64.w;
        }
    }
    workgroupBarrier();

    if (b_h == 0u) {
        let sb = b_p * 4u;
        let other = vec4<u32>(s_f[sb + 0u], s_f[sb + 1u], s_f[sb + 2u], s_f[sb + 3u]);
        let out_base = (wg_t * 6u + batch) * 65u;
        partials[out_base + b_p] = total_f128 ^ other;
        if (b_p == 0u) {
            let other64 = vec4<u32>(s_f[256u], s_f[257u], s_f[258u], s_f[259u]);
            partials[out_base + 64u] = total_p64 ^ other64;
        }
    }
}
