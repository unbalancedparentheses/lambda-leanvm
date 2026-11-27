// Portable WebGPU (WGSL) `leanVM` `Layer::skip_sums` v10 — Low-VGPR Wave-Uniform Bit-Sliced GF(2^8) CRT!
//
// Key breakthroughs over v9 (39.61 ms):
// 1. Eliminates `acc_p64` / `total_p64` (-19 VGPRs/thread -> higher RDNA 4 occupancy!) AND removes the
//    `if (b_p == 0u)` stall that forced Waves 0 & 2 to execute 2x Phase B (`6x` clmul8_bs_add instead of `3x`!).
// 2. Reorders the 64 mixed points so Wave 0 (`b_p = 0..31`) is 100% `p_kind == 1` (ZERO warp divergence
//    in `load_mixed_f`!), cutting Wave 0's LDS traffic from 24 -> 16 reads/factor!
// 3. Dedicated 1-pass 24-point `skip_bs_p64` reads witness memory ONLY ONCE (all 24 CRT points per task,
//    < 1.5 ms total) instead of 6x!
// 4. Total LDS = `15.94 KiB <= 16 KiB` -> 4 WGs/CU (100% core WebGPU portable!).

struct SkipBsParams {
    n_tasks: u32,
    n_wg_t: u32,
    n_blocks_per_seg: u32,
    n_wg_p64: u32,
}

@group(0) @binding(0) var<uniform> params: SkipBsParams;
@group(0) @binding(1) var<storage, read> seg0_blocks: array<u32>;
@group(0) @binding(2) var<storage, read> seg1_blocks: array<u32>;
@group(0) @binding(3) var<storage, read> eval24_tables: array<u32>; // 24 * 512 u32s
@group(0) @binding(4) var<storage, read> weight_bs: array<u32>;     // 6 * 5 * 8 * 5 * 8 u32s (38.4 KiB!)
@group(0) @binding(5) var<storage, read> crt_eval_s: array<vec4<u32>>; // 24 * 256 F128s
@group(0) @binding(6) var<storage, read> eq_group: array<vec4<u32>>;   // (2 * n_tasks) F128s
@group(0) @binding(7) var<storage, read_write> partials: array<vec4<u32>>; // (n_wg_t * 6) * 65
@group(0) @binding(8) var<storage, read_write> final_out: array<vec4<u32>>; // 65 F128s (1.04 KiB!)

// Total LDS = 2.05 + 13.89 = 15.94 KiB <= 16 KiB -> 4 WGs/CU on RDNA 4!
var<workgroup> s_eval: array<u32, 512>;
var<workgroup> s_f: array<u32, 3472>;

const H_STRIDE: u32 = 1744u; // 6 * 288 + 16 (36 slots/bit * 8 bits = 288)
const SUB_A: array<u32, 4> = array<u32, 4>(0u, 2u, 0u, 1u);
const SUB_B: array<u32, 4> = array<u32, 4>(1u, 3u, 2u, 3u);

struct B8 { lo: vec4<u32>, hi: vec4<u32> }
struct B7 { lo: vec4<u32>, hi: vec4<u32> } // degrees 0..6 (hi.w == 0)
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

// Linear-deferred 4x4 Karatsuba building block: 16 ANDs + 9 XOR3s per 4x4, ZERO per-call recombination!
fn clmul4_bs_add(acc: B7, u: vec4<u32>, v: vec4<u32>) -> B7 {
    return B7(
        vec4<u32>(
            acc.lo.x ^ (u.x & v.x),
            acc.lo.y ^ (u.x & v.y) ^ (u.y & v.x),
            acc.lo.z ^ (u.x & v.z) ^ (u.y & v.y) ^ (u.z & v.x),
            acc.lo.w ^ (u.x & v.w) ^ (u.y & v.z) ^ (u.z & v.y) ^ (u.w & v.x),
        ),
        vec4<u32>(
            acc.hi.x ^ (u.y & v.w) ^ (u.z & v.z) ^ (u.w & v.y),
            acc.hi.y ^ (u.z & v.w) ^ (u.w & v.z),
            acc.hi.z ^ (u.w & v.w),
            0u,
        ),
    );
}

// Recombine 3 linear-deferred 4x4 Karatsuba accumulators into 15-bit polynomial ONCE per task!
fn karatsuba_recombine(p0: B7, p1: B7, pm: B7) -> B15 {
    let mid_lo = p0.lo ^ p1.lo ^ pm.lo;
    let mid_hi = p0.hi ^ p1.hi ^ pm.hi;
    return B15(
        p0.lo,
        p0.hi ^ mid_lo,
        p1.lo ^ mid_hi,
        p1.hi,
    );
}

// Kept for `skip_bs_p64` (single pass): streaming 4x4 Karatsuba
fn clmul8_bs_add(acc: B15, a: B8, b: B8) -> B15 {
    let z = B7(vec4<u32>(0u), vec4<u32>(0u));
    let p0 = clmul4_bs_add(z, a.lo, b.lo);
    let p1 = clmul4_bs_add(z, a.hi, b.hi);
    let pm = clmul4_bs_add(z, a.lo ^ a.hi, b.lo ^ b.hi);
    let r = karatsuba_recombine(p0, p1, pm);
    return B15(acc.w0 ^ r.w0, acc.w1 ^ r.w1, acc.w2 ^ r.w2, acc.w3 ^ r.w3);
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
    let b0 = fbase + s0;
    var lo = vec4<u32>(s_f[b0 + 0u],   s_f[b0 + 36u],  s_f[b0 + 72u],  s_f[b0 + 108u]);
    var hi = vec4<u32>(s_f[b0 + 144u], s_f[b0 + 180u], s_f[b0 + 216u], s_f[b0 + 252u]);
    if (p_kind >= 1u) {
        let b1 = fbase + s1;
        lo ^= vec4<u32>(s_f[b1 + 0u],   s_f[b1 + 36u],  s_f[b1 + 72u],  s_f[b1 + 108u]);
        hi ^= vec4<u32>(s_f[b1 + 144u], s_f[b1 + 180u], s_f[b1 + 216u], s_f[b1 + 252u]);
    }
    if (p_kind == 2u) {
        let b2 = b0 + 2u; let b3 = b0 + 3u;
        lo ^= vec4<u32>(s_f[b2 + 0u]   ^ s_f[b3 + 0u],
                        s_f[b2 + 36u]  ^ s_f[b3 + 36u],
                        s_f[b2 + 72u]  ^ s_f[b3 + 72u],
                        s_f[b2 + 108u] ^ s_f[b3 + 108u]);
        hi ^= vec4<u32>(s_f[b2 + 144u] ^ s_f[b3 + 144u],
                        s_f[b2 + 180u] ^ s_f[b3 + 180u],
                        s_f[b2 + 216u] ^ s_f[b3 + 216u],
                        s_f[b2 + 252u] ^ s_f[b3 + 252u]);
    }
    return B8(lo, hi);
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

// Dispatch: `(6, n_wg_t, 1)` — handles mixed points `0..63` with ZERO `acc_p64` VGPR overhead!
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

    // Phase A2 mapping: 96 threads (Waves 0,1,2) -> 100% WAVE-UNIFORM!
    // Wave 0 (tid 0..31): fac 1,3 (needs XOR); Wave 1 (tid 32..63): fac 0,2; Wave 2 (tid 64..95): fac 4,5!
    let a2_wave = tid >> 5u;
    let a2_h    = (tid >> 4u) & 1u;
    let a2_pair = (tid >> 3u) & 1u;
    let a2_b    = tid & 7u;
    var a2_fac: u32 = 0u;
    if (a2_wave == 0u) {
        a2_fac = select(1u, 3u, a2_pair == 1u);
    } else if (a2_wave == 1u) {
        a2_fac = select(0u, 2u, a2_pair == 1u);
    } else {
        a2_fac = select(4u, 5u, a2_pair == 1u);
    }
    let a2_fb = a2_h * H_STRIDE + (a2_fac * 8u + a2_b) * 36u;

    // Reorder `b_slot = tid & 63` -> `b_p`:
    // Wave 0 (`b_slot = 0..31`): 100% `p_kind == 1` (ZERO warp divergence!).
    // Wave 1 (`b_slot = 32..63`): 4 `p_kind == 1` + 20 `p_kind == 0` + 8 `p_kind == 2`.
    let b_h = tid >> 6u;
    let b_slot = tid & 63u;
    var b_p: u32 = 0u;
    var p_kind: u32 = 0u;
    var s0: u32 = 0u;
    var s1: u32 = 0u;
    if (b_slot < 36u) {
        b_p = 20u + b_slot;
        p_kind = 1u;
        let kb = (b_slot >> 2u) * 4u;
        let sub = b_slot & 3u;
        s0 = kb + SUB_A[sub];
        s1 = kb + SUB_B[sub];
    } else if (b_slot < 56u) {
        b_p = b_slot - 36u;
        p_kind = 0u;
        s0 = 16u + b_p;
    } else {
        b_p = b_slot;
        p_kind = 2u;
        s0 = (b_p - 56u) * 4u;
        s1 = s0 + 1u;
    }

    let n_tasks = params.n_tasks;
    let n_wg_t = params.n_wg_t;
    let n_bps = params.n_blocks_per_seg;
    let w_batch_base = batch * 1600u;

    var total_f128 = vec4<u32>(0u);

    for (var task: u32 = wg_t; task < n_tasks; task = task + n_wg_t) {
        let use_seg1 = task >= n_bps;
        let local_g = select(task, task - n_bps, use_seg1);
        let blk_base = local_g * 25600u;

        var acc_p0 = B7(vec4<u32>(0u), vec4<u32>(0u));
        var acc_p1 = B7(vec4<u32>(0u), vec4<u32>(0u));
        var acc_pm = B7(vec4<u32>(0u), vec4<u32>(0u));

        for (var y: u32 = 0u; y < 5u; y = y + 1u) {
            let y_lane = y * 5u;
            for (var zc: u32 = 0u; zc < 8u; zc = zc + 1u) {
                let z0 = zc * 8u;
                let w_base = w_batch_base + (y * 8u + zc) * 40u;

                if (a_sub == 0u) {
                    let e0 = load_lane_x4(use_seg1, blk_base, (y_lane + 0u) * 64u + z0, a_hoff, a_q);
                    let p3 = gf256_mul_bs(load_w_bs(w_base, 3u), e0);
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
                    let e2 = load_lane_x4(use_seg1, blk_base, (y_lane + 2u) * 64u + z0, a_hoff, a_q);
                    let e4 = load_lane_x4(use_seg1, blk_base, (y_lane + 4u) * 64u + z0, a_hoff, a_q);
                    store_b8(a_h, 0u, a_q, e2);
                    store_b8(a_h, 2u, a_q, e4);
                }
                workgroupBarrier();

                // 100% Wave-Uniform Single-Owner Phase A2: each thread in Waves 0..2 owns ONE entire 36-slot slice!
                if (a2_wave < 3u) {
                    for (var l: u32 = 0u; l < 4u; l = l + 1u) {
                        var v0 = s_f[a2_fb + 0u  + l];
                        var v1 = s_f[a2_fb + 4u  + l];
                        var v2 = s_f[a2_fb + 8u  + l];
                        var v3 = s_f[a2_fb + 12u + l];
                        if (a2_wave == 0u) {
                            v0 ^= s_f[a2_fb + 16u + l];
                            v1 ^= s_f[a2_fb + 20u + l];
                            v2 ^= s_f[a2_fb + 24u + l];
                            v3 ^= s_f[a2_fb + 28u + l];
                            s_f[a2_fb + 0u  + l] = v0;
                            s_f[a2_fb + 4u  + l] = v1;
                            s_f[a2_fb + 8u  + l] = v2;
                            s_f[a2_fb + 12u + l] = v3;
                        }
                        let w4 = v0 ^ v1;
                        let w5 = v2 ^ v3;
                        s_f[a2_fb + 16u + l] = w4;
                        s_f[a2_fb + 20u + l] = w5;
                        s_f[a2_fb + 24u + l] = v0 ^ v2;
                        s_f[a2_fb + 28u + l] = v1 ^ v3;
                        s_f[a2_fb + 32u + l] = w4 ^ w5;
                    }
                }
                workgroupBarrier();

                let f0 = load_mixed_f(b_h, 0u, p_kind, s0, s1);
                let f1 = load_mixed_f(b_h, 1u, p_kind, s0, s1);
                acc_p0 = clmul4_bs_add(acc_p0, f0.lo, f1.lo);
                acc_p1 = clmul4_bs_add(acc_p1, f0.hi, f1.hi);
                acc_pm = clmul4_bs_add(acc_pm, f0.lo ^ f0.hi, f1.lo ^ f1.hi);
                let f2 = load_mixed_f(b_h, 2u, p_kind, s0, s1);
                let f3 = load_mixed_f(b_h, 3u, p_kind, s0, s1);
                acc_p0 = clmul4_bs_add(acc_p0, f2.lo, f3.lo);
                acc_p1 = clmul4_bs_add(acc_p1, f2.hi, f3.hi);
                acc_pm = clmul4_bs_add(acc_pm, f2.lo ^ f2.hi, f3.lo ^ f3.hi);
                let f4 = load_mixed_f(b_h, 4u, p_kind, s0, s1);
                let f5 = load_mixed_f(b_h, 5u, p_kind, s0, s1);
                acc_p0 = clmul4_bs_add(acc_p0, f4.lo, f5.lo);
                acc_p1 = clmul4_bs_add(acc_p1, f4.hi, f5.hi);
                acc_pm = clmul4_bs_add(acc_pm, f4.lo ^ f4.hi, f5.lo ^ f5.hi);
                workgroupBarrier();
            }
        }

        let eq = eq_group[task * 2u + b_h];
        let acc_p = karatsuba_recombine(acc_p0, acc_p1, acc_pm);
        total_f128 ^= f128_mul(eval_crt_x4(acc_p, pt_base), eq);
    }

    if (b_h == 1u) {
        let sb = b_p * 4u;
        s_f[sb + 0u] = total_f128.x;
        s_f[sb + 1u] = total_f128.y;
        s_f[sb + 2u] = total_f128.z;
        s_f[sb + 3u] = total_f128.w;
    }
    workgroupBarrier();

    if (b_h == 0u) {
        let sb = b_p * 4u;
        let other = vec4<u32>(s_f[sb + 0u], s_f[sb + 1u], s_f[sb + 2u], s_f[sb + 3u]);
        let out_base = (wg_t * 6u + batch) * 65u;
        partials[out_base + b_p] = total_f128 ^ other;
    }
}

fn eval_p64_u16(u: u32, e0_src: u32, e1_src: u32, e2_src: u32, e3_src: u32) -> u32 {
    let lo = u & 255u;
    let hi = 256u + (u >> 8u);
    let r0 = eval24_tables[e0_src + lo] ^ eval24_tables[e0_src + hi];
    let r1 = eval24_tables[e1_src + lo] ^ eval24_tables[e1_src + hi];
    let r2 = eval24_tables[e2_src + lo] ^ eval24_tables[e2_src + hi];
    let r3 = eval24_tables[e3_src + lo] ^ eval24_tables[e3_src + hi];
    return r0 | (r1 << 8u) | (r2 << 16u) | (r3 << 24u);
}

fn load_p64_lane(base_i: u32, e0_src: u32, e1_src: u32, e2_src: u32, e3_src: u32) -> B8 {
    return transpose_8x32_x4(
        eval_p64_u16(s_f[base_i + 0u],  e0_src, e1_src, e2_src, e3_src),
        eval_p64_u16(s_f[base_i + 2u],  e0_src, e1_src, e2_src, e3_src),
        eval_p64_u16(s_f[base_i + 4u],  e0_src, e1_src, e2_src, e3_src),
        eval_p64_u16(s_f[base_i + 6u],  e0_src, e1_src, e2_src, e3_src),
        eval_p64_u16(s_f[base_i + 8u],  e0_src, e1_src, e2_src, e3_src),
        eval_p64_u16(s_f[base_i + 10u], e0_src, e1_src, e2_src, e3_src),
        eval_p64_u16(s_f[base_i + 12u], e0_src, e1_src, e2_src, e3_src),
        eval_p64_u16(s_f[base_i + 14u], e0_src, e1_src, e2_src, e3_src),
    );
}

// Fast 1-pass 24-point `p = 64` kernel: reads witness memory ONLY ONCE across all 6 CRT batches!
// Pure SSA registers (ZERO local arrays / scratch spills!).
@compute @workgroup_size(96)
fn skip_bs_p64(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x; // 0..95
    let wg_t = wid.x;
    let n_tasks = params.n_tasks;
    let n_wg_t = params.n_wg_t;
    let n_bps = params.n_blocks_per_seg;

    let b_idx = tid >> 4u;
    let b_h   = (tid >> 3u) & 1u;
    let b_zc  = tid & 7u;
    let pt_base = b_idx * 4u;
    let w_batch_base = b_idx * 1600u;
    let e0_src = (pt_base + 0u) * 512u;
    let e1_src = (pt_base + 1u) * 512u;
    let e2_src = (pt_base + 2u) * 512u;
    let e3_src = (pt_base + 3u) * 512u;
    let z0 = b_zc * 8u;

    var total_f128 = vec4<u32>(0u);

    for (var task: u32 = wg_t; task < n_tasks; task = task + n_wg_t) {
        let use_seg1 = task >= n_bps;
        let local_g = select(task, task - n_bps, use_seg1);
        let blk_base = local_g * 25600u;

        var acc = B15(vec4<u32>(0u), vec4<u32>(0u), vec4<u32>(0u), vec4<u32>(0u));

        for (var y: u32 = 0u; y < 5u; y = y + 1u) {
            let y_lane = y * 5u;
            for (var step: u32 = 0u; step < 7u; step = step + 1u) {
                let idx = step * 96u + tid;
                if (idx < 640u) {
                    let h = idx & 1u;
                    let tmp = idx >> 1u;
                    let x = tmp >> 6u;
                    let z = tmp & 63u;
                    let off = blk_base + ((y_lane + x) * 64u + z) * 16u + h * 8u;
                    var xv: u32;
                    if (use_seg1) {
                        xv = seg1_blocks[off + 0u] ^ seg1_blocks[off + 1u] ^ seg1_blocks[off + 2u] ^ seg1_blocks[off + 3u]
                           ^ seg1_blocks[off + 4u] ^ seg1_blocks[off + 5u] ^ seg1_blocks[off + 6u] ^ seg1_blocks[off + 7u];
                    } else {
                        xv = seg0_blocks[off + 0u] ^ seg0_blocks[off + 1u] ^ seg0_blocks[off + 2u] ^ seg0_blocks[off + 3u]
                           ^ seg0_blocks[off + 4u] ^ seg0_blocks[off + 5u] ^ seg0_blocks[off + 6u] ^ seg0_blocks[off + 7u];
                    }
                    s_f[idx] = (xv ^ (xv >> 16u)) & 0xffffu;
                }
            }
            workgroupBarrier();

            let e0 = load_p64_lane((0u * 64u + z0) * 2u + b_h, e0_src, e1_src, e2_src, e3_src);
            let e1 = load_p64_lane((1u * 64u + z0) * 2u + b_h, e0_src, e1_src, e2_src, e3_src);
            let e2 = load_p64_lane((2u * 64u + z0) * 2u + b_h, e0_src, e1_src, e2_src, e3_src);
            let e3 = load_p64_lane((3u * 64u + z0) * 2u + b_h, e0_src, e1_src, e2_src, e3_src);
            let e4 = load_p64_lane((4u * 64u + z0) * 2u + b_h, e0_src, e1_src, e2_src, e3_src);

            let w_base = w_batch_base + (y * 8u + b_zc) * 40u;
            let p0 = gf256_mul_bs(load_w_bs(w_base, 0u), e1);
            let p1 = gf256_mul_bs(load_w_bs(w_base, 1u), e3);
            let c0 = B8(p0.lo ^ p1.lo, p0.hi ^ p1.hi);
            let p2 = gf256_mul_bs(load_w_bs(w_base, 2u), e3);
            let p3 = gf256_mul_bs(load_w_bs(w_base, 3u), e0);
            let c1 = B8(p2.lo ^ p3.lo, p2.hi ^ p3.hi);
            let c2 = gf256_mul_bs(load_w_bs(w_base, 4u), e1);
            acc = clmul8_bs_add(acc, e2, c0);
            acc = clmul8_bs_add(acc, e4, c1);
            acc = clmul8_bs_add(acc, e0, c2);
            workgroupBarrier();
        }

        // Collapse `acc` across `b_zc = 0..7` per `(b_idx, b_h)` via `s_f[640..2176]`!
        let rb = 640u + tid * 16u;
        s_f[rb + 0u]  = acc.w0.x; s_f[rb + 1u]  = acc.w0.y; s_f[rb + 2u]  = acc.w0.z; s_f[rb + 3u]  = acc.w0.w;
        s_f[rb + 4u]  = acc.w1.x; s_f[rb + 5u]  = acc.w1.y; s_f[rb + 6u]  = acc.w1.z; s_f[rb + 7u]  = acc.w1.w;
        s_f[rb + 8u]  = acc.w2.x; s_f[rb + 9u]  = acc.w2.y; s_f[rb + 10u] = acc.w2.z; s_f[rb + 11u] = acc.w2.w;
        s_f[rb + 12u] = acc.w3.x; s_f[rb + 13u] = acc.w3.y; s_f[rb + 14u] = acc.w3.z;
        workgroupBarrier();

        if (b_zc == 0u) {
            var comb = B15(vec4<u32>(0u), vec4<u32>(0u), vec4<u32>(0u), vec4<u32>(0u));
            for (var zc: u32 = 0u; zc < 8u; zc = zc + 1u) {
                let sb = 640u + ((b_idx * 2u + b_h) * 8u + zc) * 16u;
                comb.w0 ^= vec4<u32>(s_f[sb + 0u],  s_f[sb + 1u],  s_f[sb + 2u],  s_f[sb + 3u]);
                comb.w1 ^= vec4<u32>(s_f[sb + 4u],  s_f[sb + 5u],  s_f[sb + 6u],  s_f[sb + 7u]);
                comb.w2 ^= vec4<u32>(s_f[sb + 8u],  s_f[sb + 9u],  s_f[sb + 10u], s_f[sb + 11u]);
                comb.w3 ^= vec4<u32>(s_f[sb + 12u], s_f[sb + 13u], s_f[sb + 14u], 0u);
            }
            total_f128 ^= f128_mul(eval_crt_x4(comb, pt_base), eq_group[task * 2u + b_h]);
        }
        workgroupBarrier();
    }

    if (b_zc == 0u && b_h == 1u) {
        let sb = b_idx * 4u;
        s_f[sb + 0u] = total_f128.x; s_f[sb + 1u] = total_f128.y;
        s_f[sb + 2u] = total_f128.z; s_f[sb + 3u] = total_f128.w;
    }
    workgroupBarrier();
    if (b_zc == 0u && b_h == 0u) {
        let sb = b_idx * 4u;
        let other = vec4<u32>(s_f[sb + 0u], s_f[sb + 1u], s_f[sb + 2u], s_f[sb + 3u]);
        partials[(wg_t * 6u + b_idx) * 65u + 64u] = total_f128 ^ other;
    }
}

// Ultra-fast GPU partial reduction: collapses `(n_wg_t * 6) * 65` -> `65` F128s (`1.04 KiB` readback!)
// Dispatch: `(65, 1, 1)` with `@workgroup_size(64)`.
@compute @workgroup_size(64)
fn reduce_skip_bs(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let p = wid.x;
    let n_slots = params.n_wg_t * 6u;

    var acc = vec4<u32>(0u);
    for (var s: u32 = tid; s < n_slots; s = s + 64u) {
        acc ^= partials[s * 65u + p];
    }
    let sb = tid * 4u;
    s_f[sb + 0u] = acc.x; s_f[sb + 1u] = acc.y; s_f[sb + 2u] = acc.z; s_f[sb + 3u] = acc.w;
    workgroupBarrier();

    for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            let ob = (tid + stride) * 4u;
            s_f[sb + 0u] ^= s_f[ob + 0u];
            s_f[sb + 1u] ^= s_f[ob + 1u];
            s_f[sb + 2u] ^= s_f[ob + 2u];
            s_f[sb + 3u] ^= s_f[ob + 3u];
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        final_out[p] = vec4<u32>(s_f[0u], s_f[1u], s_f[2u], s_f[3u]);
    }
}
