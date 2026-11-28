// Portable WebGPU (WGSL) Hashcaster-2 `E256` Bit-Sliced 22-Point Tight-CRT `skip_sums_bs`!
//
// Direct RDNA-4 port of Track 1 M7 `skip_sums_bs.wgsl` v15 upgraded to FULL `E256 = GF(2^256)`:
//   - Splits each 256-bit `PowerBasis256` weight into `(w_lo, w_hi)` of degree `< 128` (`deg <= 173 < 176 = 22*8`).
//   - Fuses `w_lo` and `w_hi` inside the SAME `(y, zc)` iteration so `w_hi` pays:
//       * ZERO extra witness reads (`1x` witness reads total!),
//       * ZERO extra `eval_u16_x4` / `transpose_8x8_x4`,
//       * ZERO extra Phase A2 for `e2, e4, e0` (`s_f[0, 2, 4]` stay intact & extended in LDS!).
//   - ULTRA-COMPACT 7.6875 KiB LDS (`<= 8.00 KiB` -> FULL 8 WGs/CU = 16 Wave32s/CU = 4 Wave32s/SIMD on RDNA 4!)
//   - Stride `41` (`gcd(41, 32) == 1`) + zero-slot `40` branchless `load_mixed_f`!
//   - `y_limit` (`5` normally, `1` for `d == 0, seg == 1` -> 5x faster!)

struct E256 {
    c0: vec4<u32>,
    c1: vec4<u32>,
}

struct SkipBsParams {
    n_tasks: u32,
    n_wg_t: u32,
    n_blocks: u32,
    local_layer: u32,
    y_limit: u32,     // 5 normally, 1 for d==0 seg==1!
    force_seg1: u32,  // 1 for d==0 seg==1, else 0
    seg_tasks: u32,   // 0 => n_blocks (full); >0 => per-segment block count for GPU/CPU split!
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: SkipBsParams;
@group(0) @binding(1) var<storage, read> slab0: array<u32>;
@group(0) @binding(2) var<storage, read> slab1: array<u32>;
@group(0) @binding(3) var<storage, read> eval24_tables: array<u32>; // 6 * 512 u32s (L0 cached!)
// `weight_bs`: `2 * 9,600 = 19,200` u32s (`0..9600` = w_lo, `9600..19200` = w_hi)
@group(0) @binding(4) var<storage, read> weight_bs: array<u32>;
// `crt_eval_s`: `2 * 24 * 256 = 12,288` E256s (`0..6144` = lo, `6144..12288` = hi * tau^128)
@group(0) @binding(5) var<storage, read> crt_eval_s: array<E256>;
@group(0) @binding(6) var<storage, read> eq_group: array<E256>;     // 2 * n_tasks E256s
@group(0) @binding(7) var<storage, read_write> partials: array<E256>; // (n_wg_t * 6) * 65 E256s
@group(0) @binding(8) var<storage, read_write> final_out: array<E256>; // 65 E256s

// EXACT 7.6875 KiB LDS (`<= 8.00 KiB` -> FULL 8 WGs/CU = 16 Wave32s/CU = 4 Wave32s/SIMD on RDNA 4!)
var<workgroup> s_f: array<u32, 1968>;

const SUB_A: array<u32, 4> = array<u32, 4>(0u, 2u, 0u, 1u);
const SUB_B: array<u32, 4> = array<u32, 4>(1u, 3u, 2u, 3u);

struct B8 { lo: vec4<u32>, hi: vec4<u32> }
struct B7 { lo: vec4<u32>, hi: vec4<u32> }
struct B15 { w0: vec4<u32>, w1: vec4<u32>, w2: vec4<u32>, w3: vec4<u32> }

fn load_w_bs(w_base: u32, x: u32) -> B8 {
    let o = w_base + x * 8u;
    return B8(
        vec4<u32>(weight_bs[o + 0u], weight_bs[o + 1u], weight_bs[o + 2u], weight_bs[o + 3u]),
        vec4<u32>(weight_bs[o + 4u], weight_bs[o + 5u], weight_bs[o + 6u], weight_bs[o + 7u]),
    );
}

fn eval_u16_x4(u: u32, e_src: u32) -> u32 {
    return eval24_tables[e_src + (u & 255u)] ^ eval24_tables[e_src + 256u + (u >> 8u)];
}

fn transpose_8x8_x4(
    i0: u32, i1: u32, i2: u32, i3: u32,
    i4: u32, i5: u32, i6: u32, i7: u32,
) -> B8 {
    var r0 = i0; var r1 = i1; var r2 = i2; var r3 = i3;
    var r4 = i4; var r5 = i5; var r6 = i6; var r7 = i7;
    var t: u32;

    t = ((r0 >> 1u) ^ r1) & 0x55555555u; r1 ^= t; r0 ^= (t << 1u);
    t = ((r2 >> 1u) ^ r3) & 0x55555555u; r3 ^= t; r2 ^= (t << 1u);
    t = ((r4 >> 1u) ^ r5) & 0x55555555u; r5 ^= t; r4 ^= (t << 1u);
    t = ((r6 >> 1u) ^ r7) & 0x55555555u; r7 ^= t; r6 ^= (t << 1u);

    t = ((r0 >> 2u) ^ r2) & 0x33333333u; r2 ^= t; r0 ^= (t << 2u);
    t = ((r1 >> 2u) ^ r3) & 0x33333333u; r3 ^= t; r1 ^= (t << 2u);
    t = ((r4 >> 2u) ^ r6) & 0x33333333u; r6 ^= t; r4 ^= (t << 2u);
    t = ((r5 >> 2u) ^ r7) & 0x33333333u; r7 ^= t; r5 ^= (t << 2u);

    t = ((r0 >> 4u) ^ r4) & 0x0f0f0f0fu; r4 ^= t; r0 ^= (t << 4u);
    t = ((r1 >> 4u) ^ r5) & 0x0f0f0f0fu; r5 ^= t; r1 ^= (t << 4u);
    t = ((r2 >> 4u) ^ r6) & 0x0f0f0f0fu; r6 ^= t; r2 ^= (t << 4u);
    t = ((r3 >> 4u) ^ r7) & 0x0f0f0f0fu; r7 ^= t; r3 ^= (t << 4u);

    return B8(vec4<u32>(r0, r1, r2, r3), vec4<u32>(r4, r5, r6, r7));
}

fn load_lane_8z(use_seg1: bool, blk_base: u32, pos0: u32, h_off: u32, q: u32, e_src: u32) -> B8 {
    let w_off = h_off + (q >> 1u);
    let sh = (q & 1u) * 16u;
    let base = blk_base + pos0 * 16u + w_off;
    var u0: u32; var u1: u32; var u2: u32; var u3: u32;
    var u4: u32; var u5: u32; var u6: u32; var u7: u32;
    if (use_seg1) {
        u0 = (slab1[base + 0u]   >> sh) & 0xffffu;
        u1 = (slab1[base + 16u]  >> sh) & 0xffffu;
        u2 = (slab1[base + 32u]  >> sh) & 0xffffu;
        u3 = (slab1[base + 48u]  >> sh) & 0xffffu;
        u4 = (slab1[base + 64u]  >> sh) & 0xffffu;
        u5 = (slab1[base + 80u]  >> sh) & 0xffffu;
        u6 = (slab1[base + 96u]  >> sh) & 0xffffu;
        u7 = (slab1[base + 112u] >> sh) & 0xffffu;
    } else {
        u0 = (slab0[base + 0u]   >> sh) & 0xffffu;
        u1 = (slab0[base + 16u]  >> sh) & 0xffffu;
        u2 = (slab0[base + 32u]  >> sh) & 0xffffu;
        u3 = (slab0[base + 48u]  >> sh) & 0xffffu;
        u4 = (slab0[base + 64u]  >> sh) & 0xffffu;
        u5 = (slab0[base + 80u]  >> sh) & 0xffffu;
        u6 = (slab0[base + 96u]  >> sh) & 0xffffu;
        u7 = (slab0[base + 112u] >> sh) & 0xffffu;
    }
    return transpose_8x8_x4(
        eval_u16_x4(u0, e_src), eval_u16_x4(u1, e_src), eval_u16_x4(u2, e_src), eval_u16_x4(u3, e_src),
        eval_u16_x4(u4, e_src), eval_u16_x4(u5, e_src), eval_u16_x4(u6, e_src), eval_u16_x4(u7, e_src),
    );
}

fn load_lane_x4(is_b5: bool, use_seg1: bool, blk_base: u32, pos0: u32, h_off: u32, q: u32, e_src: u32) -> B8 {
    let lo = load_lane_8z(use_seg1, blk_base, pos0, h_off, q, e_src);
    if (!is_b5) {
        return lo;
    }
    let hi = load_lane_8z(use_seg1, blk_base, pos0 + 8u, h_off, q, e_src);
    return B8(lo.lo | (hi.lo << vec4<u32>(16u)), lo.hi | (hi.hi << vec4<u32>(16u)));
}

fn gf256_mul_bs(a: B8, b: B8) -> B8 {
    let a0 = a.lo.x; let a1 = a.lo.y; let a2 = a.lo.z; let a3 = a.lo.w;
    let a4 = a.hi.x; let a5 = a.hi.y; let a6 = a.hi.z; let a7 = a.hi.w;
    let b0 = b.lo.x; let b1 = b.lo.y; let b2 = b.lo.z; let b3 = b.lo.w;
    let b4 = b.hi.x; let b5 = b.hi.y; let b6 = b.hi.z; let b7 = b.hi.w;

    let c0  = a0 & b0;
    let c1  = (a0 & b1) ^ (a1 & b0);
    let c2  = (a0 & b2) ^ (a1 & b1) ^ (a2 & b0);
    let c3  = (a0 & b3) ^ (a1 & b2) ^ (a2 & b1) ^ (a3 & b0);
    let c4  = (a0 & b4) ^ (a1 & b3) ^ (a2 & b2) ^ (a3 & b1) ^ (a4 & b0);
    let c5  = (a0 & b5) ^ (a1 & b4) ^ (a2 & b3) ^ (a3 & b2) ^ (a4 & b1) ^ (a5 & b0);
    let c6  = (a0 & b6) ^ (a1 & b5) ^ (a2 & b4) ^ (a3 & b3) ^ (a4 & b2) ^ (a5 & b1) ^ (a6 & b0);
    let c7  = (a0 & b7) ^ (a1 & b6) ^ (a2 & b5) ^ (a3 & b4) ^ (a4 & b3) ^ (a5 & b2) ^ (a6 & b1) ^ (a7 & b0);
    let c8  = (a1 & b7) ^ (a2 & b6) ^ (a3 & b5) ^ (a4 & b4) ^ (a5 & b3) ^ (a6 & b2) ^ (a7 & b1);
    let c9  = (a2 & b7) ^ (a3 & b6) ^ (a4 & b5) ^ (a5 & b4) ^ (a6 & b3) ^ (a7 & b2);
    let c10 = (a3 & b7) ^ (a4 & b6) ^ (a5 & b5) ^ (a6 & b4) ^ (a7 & b3);
    let c11 = (a4 & b7) ^ (a5 & b6) ^ (a6 & b5) ^ (a7 & b4);
    let c12 = (a5 & b7) ^ (a6 & b6) ^ (a7 & b5);
    let c13 = (a6 & b7) ^ (a7 & b6);
    let c14 = a7 & b7;

    let t0 = c8 ^ c12;
    let t1 = c9 ^ c10;
    let t2 = c11 ^ c14;
    let t3 = c10 ^ c13;

    let r0 = c0 ^ t0 ^ c13;
    let r1 = c1 ^ t0 ^ c9 ^ c14;
    let r2 = c2 ^ c9 ^ t3;
    let r3 = c3 ^ t0 ^ t2 ^ t3;
    let r4 = c4 ^ c8 ^ c9 ^ t2;
    let r5 = c5 ^ t1 ^ c12;
    let r6 = c6 ^ t3 ^ c11;
    let r7 = c7 ^ t2 ^ c12;

    return B8(vec4<u32>(r0, r1, r2, r3), vec4<u32>(r4, r5, r6, r7));
}

fn clmul4_bs_add(acc: B7, a: vec4<u32>, b: vec4<u32>) -> B7 {
    let a0 = a.x; let a1 = a.y; let a2 = a.z; let a3 = a.w;
    let b0 = b.x; let b1 = b.y; let b2 = b.z; let b3 = b.w;
    return B7(
        vec4<u32>(
            acc.lo.x ^ (a0 & b0),
            acc.lo.y ^ (a0 & b1) ^ (a1 & b0),
            acc.lo.z ^ (a0 & b2) ^ (a1 & b1) ^ (a2 & b0),
            acc.lo.w ^ (a0 & b3) ^ (a1 & b2) ^ (a2 & b1) ^ (a3 & b0),
        ),
        vec4<u32>(
            acc.hi.x ^ (a1 & b3) ^ (a2 & b2) ^ (a3 & b1),
            acc.hi.y ^ (a2 & b3) ^ (a3 & b2),
            acc.hi.z ^ (a3 & b3),
            0u,
        ),
    );
}

fn karatsuba_recombine(p0: B7, p1: B7, pm: B7) -> B15 {
    let mid_lo = pm.lo ^ p0.lo ^ p1.lo;
    let mid_hi = pm.hi ^ p0.hi ^ p1.hi;
    return B15(
        p0.lo,
        vec4<u32>(p0.hi.x ^ mid_lo.x, p0.hi.y ^ mid_lo.y, p0.hi.z ^ mid_lo.z, mid_lo.w),
        vec4<u32>(p1.lo.x ^ mid_hi.x, p1.lo.y ^ mid_hi.y, p1.lo.z ^ mid_hi.z, p1.lo.w),
        vec4<u32>(p1.hi.x, p1.hi.y, p1.hi.z, 0u),
    );
}

fn store_b8_sf(fac: u32, slot: u32, v: B8) {
    let b = fac * 328u + slot; // 8 * 41 = 328
    s_f[b + 0u]   = v.lo.x; s_f[b + 41u]  = v.lo.y;
    s_f[b + 82u]  = v.lo.z; s_f[b + 123u] = v.lo.w;
    s_f[b + 164u] = v.hi.x; s_f[b + 205u] = v.hi.y;
    s_f[b + 246u] = v.hi.z; s_f[b + 287u] = v.hi.w;
}

fn load_mixed_f(fac: u32, s0: u32, s1: u32) -> B8 {
    let fb = fac * 328u;
    let b0 = fb + s0;
    let b1 = fb + s1;
    return B8(
        vec4<u32>(s_f[b0 + 0u]   ^ s_f[b1 + 0u],   s_f[b0 + 41u]  ^ s_f[b1 + 41u],
                  s_f[b0 + 82u]  ^ s_f[b1 + 82u],  s_f[b0 + 123u] ^ s_f[b1 + 123u]),
        vec4<u32>(s_f[b0 + 164u] ^ s_f[b1 + 164u], s_f[b0 + 205u] ^ s_f[b1 + 205u],
                  s_f[b0 + 246u] ^ s_f[b1 + 246u], s_f[b0 + 287u] ^ s_f[b1 + 287u]),
    );
}

fn parity8_x4(x: u32) -> u32 {
    var v = x ^ (x >> 4u);
    v ^= (v >> 2u);
    v ^= (v >> 1u);
    return v & 0x01010101u;
}

fn red_gf256(p_in: u32) -> u32 {
    var p = p_in;
    let h1 = p >> 11u;
    p = (p & 0x7ffu) ^ (h1 << 7u) ^ (h1 << 6u) ^ (h1 << 4u) ^ (h1 << 3u);
    let h2 = p >> 8u;
    return (p & 0xffu) ^ (h2 << 4u) ^ (h2 << 3u) ^ (h2 << 1u) ^ h2;
}

fn eval_crt_x4_e256(acc: B15, pt_base: u32, half_off: u32) -> E256 {
    let lo4 = parity8_x4(acc.w0.x)
            | (parity8_x4(acc.w0.y) << 1u)
            | (parity8_x4(acc.w0.z) << 2u)
            | (parity8_x4(acc.w0.w) << 3u)
            | (parity8_x4(acc.w1.x) << 4u)
            | (parity8_x4(acc.w1.y) << 5u)
            | (parity8_x4(acc.w1.z) << 6u)
            | (parity8_x4(acc.w1.w) << 7u);
    let hi4 = parity8_x4(acc.w2.x)
            | (parity8_x4(acc.w2.y) << 1u)
            | (parity8_x4(acc.w2.z) << 2u)
            | (parity8_x4(acc.w2.w) << 3u)
            | (parity8_x4(acc.w3.x) << 4u)
            | (parity8_x4(acc.w3.y) << 5u)
            | (parity8_x4(acc.w3.z) << 6u);
    let r0 = red_gf256((lo4 & 255u) | ((hi4 & 127u) << 8u));
    let r1 = red_gf256(((lo4 >> 8u) & 255u) | (((hi4 >> 8u) & 127u) << 8u));
    let r2 = red_gf256(((lo4 >> 16u) & 255u) | (((hi4 >> 16u) & 127u) << 8u));
    let r3 = red_gf256((lo4 >> 24u) | (((hi4 >> 24u) & 127u) << 8u));
    let e0 = crt_eval_s[half_off + (pt_base + 0u) * 256u + r0];
    let e1 = crt_eval_s[half_off + (pt_base + 1u) * 256u + r1];
    let e2 = crt_eval_s[half_off + (pt_base + 2u) * 256u + r2];
    let e3 = crt_eval_s[half_off + (pt_base + 3u) * 256u + r3];
    return E256(e0.c0 ^ e1.c0 ^ e2.c0 ^ e3.c0, e0.c1 ^ e1.c1 ^ e2.c1 ^ e3.c1);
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

fn extend_factor_a2(a2_fb: u32, combine_hi16: bool) {
    var sum0 = 0u; var sum1 = 0u; var sum2 = 0u; var sum3 = 0u;
    for (var l: u32 = 0u; l < 4u; l = l + 1u) {
        var v0 = s_f[a2_fb + 0u  + l];
        var v1 = s_f[a2_fb + 4u  + l];
        var v2 = s_f[a2_fb + 8u  + l];
        var v3 = s_f[a2_fb + 12u + l];
        if (combine_hi16) {
            v0 ^= s_f[a2_fb + 16u + l];
            v1 ^= s_f[a2_fb + 20u + l];
            v2 ^= s_f[a2_fb + 24u + l];
            v3 ^= s_f[a2_fb + 28u + l];
            s_f[a2_fb + 0u  + l] = v0;
            s_f[a2_fb + 4u  + l] = v1;
            s_f[a2_fb + 8u  + l] = v2;
            s_f[a2_fb + 12u + l] = v3;
        }
        sum0 ^= v0; sum1 ^= v1; sum2 ^= v2; sum3 ^= v3;
        let w4 = v0 ^ v1;
        let w5 = v2 ^ v3;
        s_f[a2_fb + 16u + l] = w4;
        s_f[a2_fb + 20u + l] = w5;
        s_f[a2_fb + 24u + l] = v0 ^ v2;
        s_f[a2_fb + 28u + l] = v1 ^ v3;
        s_f[a2_fb + 32u + l] = w4 ^ w5;
    }
    s_f[a2_fb + 36u] = sum0;
    s_f[a2_fb + 37u] = sum1;
    s_f[a2_fb + 38u] = sum2;
    s_f[a2_fb + 39u] = sum3;
}

// Dispatch: `(6, n_wg_t, 1)` — `wid.x = batch (0..5)`, `wid.y = wg_t`!
// Fuses `w_lo` and `w_hi` inside the SAME `(y, zc)` iteration sharing 100% of witness loads,
// `eval_u16_x4`, `transpose_8x8_x4`, and `s_f[0, 2, 4]` (`-204 ms` vs split 12-batch!)
@compute @workgroup_size(64)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x; // 0..63
    let batch = wid.x;
    let wg_t = wid.y;
    let is_b5 = batch == 5u;
    let zc_limit = select(8u, 4u, is_b5);
    let z_step = select(8u, 16u, is_b5);
    let pt_base = batch * 4u;
    let e_src = batch * 512u;

    if (tid < 48u) {
        s_f[tid * 41u + 40u] = 0u;
    }
    workgroupBarrier();

    let a_lane = tid >> 4u;
    let a_q = tid & 15u;
    var a_x: u32 = 1u;
    if (a_lane == 1u) { a_x = 3u; }
    else if (a_lane == 2u) { a_x = 0u; }
    else if (a_lane == 3u) { a_x = 2u; }
    let w_x1 = select(0u, 1u, a_lane == 1u);
    let w_x2 = select(4u, 2u, a_lane == 1u);

    var a2_fac: u32 = 0u;
    if (tid < 32u) {
        let grp = tid >> 3u;
        if (grp == 0u) { a2_fac = 0u; }
        else if (grp == 1u) { a2_fac = 2u; }
        else if (grp == 2u) { a2_fac = 4u; }
        else { a2_fac = 5u; }
    } else if (tid < 48u) {
        a2_fac = select(1u, 3u, tid >= 40u);
    }
    let a2_bit = tid & 7u;
    let a2_fb = (a2_fac * 8u + a2_bit) * 41u;

    var hi_fac: u32 = 5u;
    if (tid >= 8u && tid < 16u) { hi_fac = 1u; }
    else if (tid >= 16u && tid < 24u) { hi_fac = 3u; }
    let hi_fb = (hi_fac * 8u + a2_bit) * 41u;

    var b_p: u32 = 0u;
    var s0: u32 = 0u;
    var s1: u32 = 40u;
    if (tid < 36u) {
        b_p = 20u + tid;
        let kb = (tid >> 2u) * 4u;
        let sub = tid & 3u;
        s0 = kb + SUB_A[sub];
        s1 = kb + SUB_B[sub];
    } else if (tid < 40u) {
        let idx = tid - 36u;
        b_p = 60u + idx;
        s0 = 36u + SUB_A[idx];
        s1 = 36u + SUB_B[idx];
    } else if (tid < 60u) {
        b_p = tid - 40u;
        s0 = 16u + b_p;
        s1 = 40u;
    } else {
        b_p = 56u + (tid - 60u);
        s0 = 36u + (tid - 60u);
        s1 = 40u;
    }

    let n_tasks = params.n_tasks;
    let n_wg_t = params.n_wg_t;
    let n_blocks = params.n_blocks;
    let layer_blk_off = params.local_layer * n_blocks;
    let y_limit = params.y_limit;
    let force_seg1 = params.force_seg1 != 0u;
    let w_lo_batch_base = batch * 1600u;
    let w_hi_batch_base = 9600u + batch * 1600u;

    var total_c0 = vec4<u32>(0u);
    var total_c1 = vec4<u32>(0u);

    let seg_stride = select(params.seg_tasks, n_blocks, params.seg_tasks == 0u);
    for (var task: u32 = wg_t; task < n_tasks; task = task + n_wg_t) {
        let use_seg1 = force_seg1 || (task >= seg_stride);
        let local_g = select(task, task - seg_stride, task >= seg_stride);
        let blk_base = (layer_blk_off + local_g) * 25600u;

        for (var h: u32 = 0u; h < 2u; h = h + 1u) {
            let h_off = h * 8u;
            var lo_p0 = B7(vec4<u32>(0u), vec4<u32>(0u));
            var lo_p1 = B7(vec4<u32>(0u), vec4<u32>(0u));
            var lo_pm = B7(vec4<u32>(0u), vec4<u32>(0u));
            var hi_p0 = B7(vec4<u32>(0u), vec4<u32>(0u));
            var hi_p1 = B7(vec4<u32>(0u), vec4<u32>(0u));
            var hi_pm = B7(vec4<u32>(0u), vec4<u32>(0u));

            for (var y: u32 = 0u; y < y_limit; y = y + 1u) {
                let y_lane = y * 5u;
                for (var zc: u32 = 0u; zc < zc_limit; zc = zc + 1u) {
                    let z0 = zc * z_step;
                    let w_off = (y * 8u + zc) * 40u;
                    let w_lo_base = w_lo_batch_base + w_off;
                    let w_hi_base = w_hi_batch_base + w_off;

                    let e = load_lane_x4(is_b5, use_seg1, blk_base, (y_lane + a_x) * 64u + z0, h_off, a_q, e_src);
                    if (tid < 32u) {
                        let m1 = gf256_mul_bs(load_w_bs(w_lo_base, w_x1), e);
                        let m2 = gf256_mul_bs(load_w_bs(w_lo_base, w_x2), e);
                        if (a_lane == 0u) {
                            store_b8_sf(1u, a_q, m1);
                            store_b8_sf(5u, a_q, m2);
                        } else {
                            store_b8_sf(1u, 16u + a_q, m1);
                            store_b8_sf(3u, 16u + a_q, m2);
                        }
                    } else {
                        if (a_lane == 2u) {
                            store_b8_sf(4u, a_q, e);
                            store_b8_sf(3u, a_q, gf256_mul_bs(load_w_bs(w_lo_base, 3u), e));
                        } else {
                            store_b8_sf(0u, a_q, e);
                            let e4 = load_lane_x4(is_b5, use_seg1, blk_base, (y_lane + 4u) * 64u + z0, h_off, a_q, e_src);
                            store_b8_sf(2u, a_q, e4);
                        }
                    }
                    workgroupBarrier();

                    if (tid < 48u) {
                        extend_factor_a2(a2_fb, tid >= 32u);
                    }
                    workgroupBarrier();

                    {
                        let f0 = load_mixed_f(0u, s0, s1);
                        let f1 = load_mixed_f(1u, s0, s1);
                        lo_p0 = clmul4_bs_add(lo_p0, f0.lo, f1.lo);
                        lo_p1 = clmul4_bs_add(lo_p1, f0.hi, f1.hi);
                        lo_pm = clmul4_bs_add(lo_pm, f0.lo ^ f0.hi, f1.lo ^ f1.hi);

                        let f2 = load_mixed_f(2u, s0, s1);
                        let f3 = load_mixed_f(3u, s0, s1);
                        lo_p0 = clmul4_bs_add(lo_p0, f2.lo, f3.lo);
                        lo_p1 = clmul4_bs_add(lo_p1, f2.hi, f3.hi);
                        lo_pm = clmul4_bs_add(lo_pm, f2.lo ^ f2.hi, f3.lo ^ f3.hi);

                        let f4 = load_mixed_f(4u, s0, s1);
                        let f5 = load_mixed_f(5u, s0, s1);
                        lo_p0 = clmul4_bs_add(lo_p0, f4.lo, f5.lo);
                        lo_p1 = clmul4_bs_add(lo_p1, f4.hi, f5.hi);
                        lo_pm = clmul4_bs_add(lo_pm, f4.lo ^ f4.hi, f5.lo ^ f5.hi);
                    }
                    workgroupBarrier();

                    if (tid < 32u) {
                        let m1 = gf256_mul_bs(load_w_bs(w_hi_base, w_x1), e);
                        let m2 = gf256_mul_bs(load_w_bs(w_hi_base, w_x2), e);
                        if (a_lane == 0u) {
                            store_b8_sf(1u, a_q, m1);
                            store_b8_sf(5u, a_q, m2);
                        } else {
                            store_b8_sf(1u, 16u + a_q, m1);
                            store_b8_sf(3u, 16u + a_q, m2);
                        }
                    } else if (a_lane == 2u) {
                        store_b8_sf(3u, a_q, gf256_mul_bs(load_w_bs(w_hi_base, 3u), e));
                    }
                    workgroupBarrier();

                    if (tid < 24u) {
                        extend_factor_a2(hi_fb, tid >= 8u);
                    }
                    workgroupBarrier();

                    {
                        let f0 = load_mixed_f(0u, s0, s1);
                        let f1 = load_mixed_f(1u, s0, s1);
                        hi_p0 = clmul4_bs_add(hi_p0, f0.lo, f1.lo);
                        hi_p1 = clmul4_bs_add(hi_p1, f0.hi, f1.hi);
                        hi_pm = clmul4_bs_add(hi_pm, f0.lo ^ f0.hi, f1.lo ^ f1.hi);

                        let f2 = load_mixed_f(2u, s0, s1);
                        let f3 = load_mixed_f(3u, s0, s1);
                        hi_p0 = clmul4_bs_add(hi_p0, f2.lo, f3.lo);
                        hi_p1 = clmul4_bs_add(hi_p1, f2.hi, f3.hi);
                        hi_pm = clmul4_bs_add(hi_pm, f2.lo ^ f2.hi, f3.lo ^ f3.hi);

                        let f4 = load_mixed_f(4u, s0, s1);
                        let f5 = load_mixed_f(5u, s0, s1);
                        hi_p0 = clmul4_bs_add(hi_p0, f4.lo, f5.lo);
                        hi_p1 = clmul4_bs_add(hi_p1, f4.hi, f5.hi);
                        hi_pm = clmul4_bs_add(hi_pm, f4.lo ^ f4.hi, f5.lo ^ f5.hi);
                    }
                    workgroupBarrier();
                }
            }

            let v_lo = eval_crt_x4_e256(karatsuba_recombine(lo_p0, lo_p1, lo_pm), pt_base, 0u);
            let v_hi = eval_crt_x4_e256(karatsuba_recombine(hi_p0, hi_p1, hi_pm), pt_base, 6144u);
            let comb = E256(v_lo.c0 ^ v_hi.c0, v_lo.c1 ^ v_hi.c1);
            let prod = e256_mul(comb, eq_group[task * 2u + h]);
            total_c0 ^= prod.c0;
            total_c1 ^= prod.c1;
        }
    }

    let out_base = (wg_t * 6u + batch) * 65u;
    partials[out_base + b_p] = E256(total_c0, total_c1);
}

fn load_p64_lane_z8(base_i: u32, e_src: u32) -> B8 {
    return transpose_8x8_x4(
        eval_u16_x4(s_f[base_i + 0u],  e_src), eval_u16_x4(s_f[base_i + 2u],  e_src),
        eval_u16_x4(s_f[base_i + 4u],  e_src), eval_u16_x4(s_f[base_i + 6u],  e_src),
        eval_u16_x4(s_f[base_i + 8u],  e_src), eval_u16_x4(s_f[base_i + 10u], e_src),
        eval_u16_x4(s_f[base_i + 12u], e_src), eval_u16_x4(s_f[base_i + 14u], e_src),
    );
}

fn load_p64_lane(is_b5: bool, base_i: u32, e_src: u32) -> B8 {
    let lo = load_p64_lane_z8(base_i, e_src);
    if (!is_b5) {
        return lo;
    }
    let hi = load_p64_lane_z8(base_i + 16u, e_src);
    return B8(lo.lo | (hi.lo << vec4<u32>(16u)), lo.hi | (hi.hi << vec4<u32>(16u)));
}

// Fast 1-pass fused `w_lo + w_hi` 22-point `p = 64` kernel (`88` active threads in 96)!
@compute @workgroup_size(96)
fn skip_bs_p64(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x; // 0..95
    let wg_t = wid.x;
    let n_tasks = params.n_tasks;
    let n_wg_t = params.n_wg_t;
    let n_blocks = params.n_blocks;
    let layer_blk_off = params.local_layer * n_blocks;
    let y_limit = params.y_limit;
    let force_seg1 = params.force_seg1 != 0u;

    let b_idx = tid >> 4u;       // 0..5
    let b_h   = (tid >> 3u) & 1u; // 0..1
    let b_zc  = tid & 7u;         // 0..7
    let is_b5 = b_idx == 5u;
    let is_active = (!is_b5) || (b_zc < 4u);
    let pt_base = b_idx * 4u;
    let e_src = b_idx * 512u;
    let w_lo_batch_base = b_idx * 1600u;
    let w_hi_batch_base = 9600u + b_idx * 1600u;
    let z0 = b_zc * select(8u, 16u, is_b5);

    var total_c0 = vec4<u32>(0u);
    var total_c1 = vec4<u32>(0u);

    let seg_stride = select(params.seg_tasks, n_blocks, params.seg_tasks == 0u);
    for (var task: u32 = wg_t; task < n_tasks; task = task + n_wg_t) {
        let use_seg1 = force_seg1 || (task >= seg_stride);
        let local_g = select(task, task - seg_stride, task >= seg_stride);
        let blk_base = (layer_blk_off + local_g) * 25600u;

        var lo_p0 = B7(vec4<u32>(0u), vec4<u32>(0u));
        var lo_p1 = B7(vec4<u32>(0u), vec4<u32>(0u));
        var lo_pm = B7(vec4<u32>(0u), vec4<u32>(0u));
        var hi_p0 = B7(vec4<u32>(0u), vec4<u32>(0u));
        var hi_p1 = B7(vec4<u32>(0u), vec4<u32>(0u));
        var hi_pm = B7(vec4<u32>(0u), vec4<u32>(0u));

        for (var y: u32 = 0u; y < y_limit; y = y + 1u) {
            let y_lane = y * 5u;
            for (var step: u32 = 0u; step < 7u; step = step + 1u) {
                let idx = step * 96u + tid;
                if (idx < 640u) {
                    let hh = idx & 1u;
                    let tmp = idx >> 1u;
                    let x = tmp >> 6u;
                    let z = tmp & 63u;
                    let off = blk_base + ((y_lane + x) * 64u + z) * 16u + hh * 8u;
                    var xv: u32;
                    if (use_seg1) {
                        xv = slab1[off + 0u] ^ slab1[off + 1u] ^ slab1[off + 2u] ^ slab1[off + 3u]
                           ^ slab1[off + 4u] ^ slab1[off + 5u] ^ slab1[off + 6u] ^ slab1[off + 7u];
                    } else {
                        xv = slab0[off + 0u] ^ slab0[off + 1u] ^ slab0[off + 2u] ^ slab0[off + 3u]
                           ^ slab0[off + 4u] ^ slab0[off + 5u] ^ slab0[off + 6u] ^ slab0[off + 7u];
                    }
                    s_f[idx] = (xv ^ (xv >> 16u)) & 0xffffu;
                }
            }
            workgroupBarrier();

            if (is_active) {
                let e0 = load_p64_lane(is_b5, (0u * 64u + z0) * 2u + b_h, e_src);
                let e1 = load_p64_lane(is_b5, (1u * 64u + z0) * 2u + b_h, e_src);
                let e2 = load_p64_lane(is_b5, (2u * 64u + z0) * 2u + b_h, e_src);
                let e3 = load_p64_lane(is_b5, (3u * 64u + z0) * 2u + b_h, e_src);
                let e4 = load_p64_lane(is_b5, (4u * 64u + z0) * 2u + b_h, e_src);

                let w_off = (y * 8u + b_zc) * 40u;
                // w_lo
                {
                    let wb = w_lo_batch_base + w_off;
                    let p0 = gf256_mul_bs(load_w_bs(wb, 0u), e1);
                    let p1 = gf256_mul_bs(load_w_bs(wb, 1u), e3);
                    let c0 = B8(p0.lo ^ p1.lo, p0.hi ^ p1.hi);
                    let p2 = gf256_mul_bs(load_w_bs(wb, 2u), e3);
                    let p3 = gf256_mul_bs(load_w_bs(wb, 3u), e0);
                    let c1 = B8(p2.lo ^ p3.lo, p2.hi ^ p3.hi);
                    let c2 = gf256_mul_bs(load_w_bs(wb, 4u), e1);

                    lo_p0 = clmul4_bs_add(lo_p0, e2.lo, c0.lo);
                    lo_p1 = clmul4_bs_add(lo_p1, e2.hi, c0.hi);
                    lo_pm = clmul4_bs_add(lo_pm, e2.lo ^ e2.hi, c0.lo ^ c0.hi);

                    lo_p0 = clmul4_bs_add(lo_p0, e4.lo, c1.lo);
                    lo_p1 = clmul4_bs_add(lo_p1, e4.hi, c1.hi);
                    lo_pm = clmul4_bs_add(lo_pm, e4.lo ^ e4.hi, c1.lo ^ c1.hi);

                    lo_p0 = clmul4_bs_add(lo_p0, e0.lo, c2.lo);
                    lo_p1 = clmul4_bs_add(lo_p1, e0.hi, c2.hi);
                    lo_pm = clmul4_bs_add(lo_pm, e0.lo ^ e0.hi, c2.lo ^ c2.hi);
                }
                // w_hi (reuses e0..e4 already in registers!)
                {
                    let wb = w_hi_batch_base + w_off;
                    let p0 = gf256_mul_bs(load_w_bs(wb, 0u), e1);
                    let p1 = gf256_mul_bs(load_w_bs(wb, 1u), e3);
                    let c0 = B8(p0.lo ^ p1.lo, p0.hi ^ p1.hi);
                    let p2 = gf256_mul_bs(load_w_bs(wb, 2u), e3);
                    let p3 = gf256_mul_bs(load_w_bs(wb, 3u), e0);
                    let c1 = B8(p2.lo ^ p3.lo, p2.hi ^ p3.hi);
                    let c2 = gf256_mul_bs(load_w_bs(wb, 4u), e1);

                    hi_p0 = clmul4_bs_add(hi_p0, e2.lo, c0.lo);
                    hi_p1 = clmul4_bs_add(hi_p1, e2.hi, c0.hi);
                    hi_pm = clmul4_bs_add(hi_pm, e2.lo ^ e2.hi, c0.lo ^ c0.hi);

                    hi_p0 = clmul4_bs_add(hi_p0, e4.lo, c1.lo);
                    hi_p1 = clmul4_bs_add(hi_p1, e4.hi, c1.hi);
                    hi_pm = clmul4_bs_add(hi_pm, e4.lo ^ e4.hi, c1.lo ^ c1.hi);

                    hi_p0 = clmul4_bs_add(hi_p0, e0.lo, c2.lo);
                    hi_p1 = clmul4_bs_add(hi_p1, e0.hi, c2.hi);
                    hi_pm = clmul4_bs_add(hi_pm, e0.lo ^ e0.hi, c2.lo ^ c2.hi);
                }
            }
            workgroupBarrier();
        }

        // Collapse lo then hi across `b_zc = 0..7` (`0..3` for batch 5) via `s_f[0..1536]`!
        var v_lo = E256(vec4<u32>(0u), vec4<u32>(0u));
        {
            let acc = karatsuba_recombine(lo_p0, lo_p1, lo_pm);
            let rb = tid * 16u;
            s_f[rb + 0u]  = acc.w0.x; s_f[rb + 1u]  = acc.w0.y; s_f[rb + 2u]  = acc.w0.z; s_f[rb + 3u]  = acc.w0.w;
            s_f[rb + 4u]  = acc.w1.x; s_f[rb + 5u]  = acc.w1.y; s_f[rb + 6u]  = acc.w1.z; s_f[rb + 7u]  = acc.w1.w;
            s_f[rb + 8u]  = acc.w2.x; s_f[rb + 9u]  = acc.w2.y; s_f[rb + 10u] = acc.w2.z; s_f[rb + 11u] = acc.w2.w;
            s_f[rb + 12u] = acc.w3.x; s_f[rb + 13u] = acc.w3.y; s_f[rb + 14u] = acc.w3.z;
            workgroupBarrier();
            if (b_zc == 0u) {
                var comb = B15(vec4<u32>(0u), vec4<u32>(0u), vec4<u32>(0u), vec4<u32>(0u));
                let zlim = select(8u, 4u, is_b5);
                for (var zc: u32 = 0u; zc < zlim; zc = zc + 1u) {
                    let sb = ((b_idx * 2u + b_h) * 8u + zc) * 16u;
                    comb.w0 ^= vec4<u32>(s_f[sb + 0u],  s_f[sb + 1u],  s_f[sb + 2u],  s_f[sb + 3u]);
                    comb.w1 ^= vec4<u32>(s_f[sb + 4u],  s_f[sb + 5u],  s_f[sb + 6u],  s_f[sb + 7u]);
                    comb.w2 ^= vec4<u32>(s_f[sb + 8u],  s_f[sb + 9u],  s_f[sb + 10u], s_f[sb + 11u]);
                    comb.w3 ^= vec4<u32>(s_f[sb + 12u], s_f[sb + 13u], s_f[sb + 14u], 0u);
                }
                v_lo = eval_crt_x4_e256(comb, pt_base, 0u);
            }
            workgroupBarrier();
        }
        {
            let acc = karatsuba_recombine(hi_p0, hi_p1, hi_pm);
            let rb = tid * 16u;
            s_f[rb + 0u]  = acc.w0.x; s_f[rb + 1u]  = acc.w0.y; s_f[rb + 2u]  = acc.w0.z; s_f[rb + 3u]  = acc.w0.w;
            s_f[rb + 4u]  = acc.w1.x; s_f[rb + 5u]  = acc.w1.y; s_f[rb + 6u]  = acc.w1.z; s_f[rb + 7u]  = acc.w1.w;
            s_f[rb + 8u]  = acc.w2.x; s_f[rb + 9u]  = acc.w2.y; s_f[rb + 10u] = acc.w2.z; s_f[rb + 11u] = acc.w2.w;
            s_f[rb + 12u] = acc.w3.x; s_f[rb + 13u] = acc.w3.y; s_f[rb + 14u] = acc.w3.z;
            workgroupBarrier();
            if (b_zc == 0u) {
                var comb = B15(vec4<u32>(0u), vec4<u32>(0u), vec4<u32>(0u), vec4<u32>(0u));
                let zlim = select(8u, 4u, is_b5);
                for (var zc: u32 = 0u; zc < zlim; zc = zc + 1u) {
                    let sb = ((b_idx * 2u + b_h) * 8u + zc) * 16u;
                    comb.w0 ^= vec4<u32>(s_f[sb + 0u],  s_f[sb + 1u],  s_f[sb + 2u],  s_f[sb + 3u]);
                    comb.w1 ^= vec4<u32>(s_f[sb + 4u],  s_f[sb + 5u],  s_f[sb + 6u],  s_f[sb + 7u]);
                    comb.w2 ^= vec4<u32>(s_f[sb + 8u],  s_f[sb + 9u],  s_f[sb + 10u], s_f[sb + 11u]);
                    comb.w3 ^= vec4<u32>(s_f[sb + 12u], s_f[sb + 13u], s_f[sb + 14u], 0u);
                }
                let v_hi = eval_crt_x4_e256(comb, pt_base, 6144u);
                let prod = e256_mul(E256(v_lo.c0 ^ v_hi.c0, v_lo.c1 ^ v_hi.c1), eq_group[task * 2u + b_h]);
                total_c0 ^= prod.c0;
                total_c1 ^= prod.c1;
            }
            workgroupBarrier();
        }
    }

    if (b_zc == 0u && b_h == 1u) {
        let sb = b_idx * 8u;
        s_f[sb + 0u] = total_c0.x; s_f[sb + 1u] = total_c0.y; s_f[sb + 2u] = total_c0.z; s_f[sb + 3u] = total_c0.w;
        s_f[sb + 4u] = total_c1.x; s_f[sb + 5u] = total_c1.y; s_f[sb + 6u] = total_c1.z; s_f[sb + 7u] = total_c1.w;
    }
    workgroupBarrier();
    if (b_zc == 0u && b_h == 0u) {
        let sb = b_idx * 8u;
        let oc0 = vec4<u32>(s_f[sb + 0u], s_f[sb + 1u], s_f[sb + 2u], s_f[sb + 3u]);
        let oc1 = vec4<u32>(s_f[sb + 4u], s_f[sb + 5u], s_f[sb + 6u], s_f[sb + 7u]);
        partials[(wg_t * 6u + b_idx) * 65u + 64u] = E256(total_c0 ^ oc0, total_c1 ^ oc1);
    }
}

// Fast GPU partial reduction: `(n_wg_t * 6) * 65` -> `65` E256s (`2.08 KiB` readback!)
@compute @workgroup_size(64)
fn reduce_skip_bs(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let p = wid.x;
    let n_slots = params.n_wg_t * 6u;

    var c0 = vec4<u32>(0u);
    var c1 = vec4<u32>(0u);
    for (var s: u32 = tid; s < n_slots; s = s + 64u) {
        let v = partials[s * 65u + p];
        c0 ^= v.c0;
        c1 ^= v.c1;
    }
    let sb = tid * 8u;
    s_f[sb + 0u] = c0.x; s_f[sb + 1u] = c0.y; s_f[sb + 2u] = c0.z; s_f[sb + 3u] = c0.w;
    s_f[sb + 4u] = c1.x; s_f[sb + 5u] = c1.y; s_f[sb + 6u] = c1.z; s_f[sb + 7u] = c1.w;
    workgroupBarrier();

    for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            let ob = (tid + stride) * 8u;
            for (var k: u32 = 0u; k < 8u; k = k + 1u) {
                s_f[sb + k] ^= s_f[ob + k];
            }
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        final_out[p] = E256(
            vec4<u32>(s_f[0u], s_f[1u], s_f[2u], s_f[3u]),
            vec4<u32>(s_f[4u], s_f[5u], s_f[6u], s_f[7u]),
        );
    }
}
