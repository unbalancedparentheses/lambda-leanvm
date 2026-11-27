// Portable WebGPU (WGSL) Binary Field Tower Arithmetic for `Keccak-WARP-v1`:
//   - K    = GF(2)[x] / (x^64 + x^4 + x^3 + x + 1)         (vec2<u32>: lo, hi)
//   - E128 = K[y]     / (y^2 + x*y + 1)                    (vec4<u32>: c0.lo, c0.hi, c1.lo, c1.hi)
//   - E256 = E128[z]  / (z^2 + x*z + y)                    (struct E256 { c0: vec4<u32>, c1: vec4<u32> })
//
// Bit-exact with `prototypes/keccak-warp-v1/src/field.rs`.
// Uses 9-mul mod-3 `clmul16` (all operands <= 16-bit -> 1-cycle `v_mul_u32_u24` on RDNA 4)
// + 2-level Karatsuba (`clmul16 -> clmul32 -> clmul64 -> e128_mul -> e256_mul`).

struct E256 {
    c0: vec4<u32>,
    c1: vec4<u32>,
}

struct VerifyParams {
    n_pairs: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: VerifyParams;
@group(0) @binding(1) var<storage, read> in_a: array<E256>;
@group(0) @binding(2) var<storage, read> in_b: array<E256>;
@group(0) @binding(3) var<storage, read> in_k: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> out_res: array<E256>; // 5 outputs per pair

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

// Carry-less square of a 32-bit word: spread bits to even positions -> 64-bit vec2<u32>
fn spread16(x_in: u32) -> u32 {
    var x = x_in & 0xffffu;
    x = (x | (x << 8u)) & 0x00ff00ffu;
    x = (x | (x << 4u)) & 0x0f0f0f0fu;
    x = (x | (x << 2u)) & 0x33333333u;
    return (x | (x << 1u)) & 0x55555555u;
}

fn spread64(a: vec2<u32>) -> vec4<u32> {
    return vec4<u32>(
        spread16(a.x & 0xffffu),
        spread16(a.x >> 16u),
        spread16(a.y & 0xffffu),
        spread16(a.y >> 16u),
    );
}

// Reduce 128-bit carry-less product modulo x^64 + x^4 + x^3 + x + 1
fn reduce64(p: vec4<u32>) -> vec2<u32> {
    let spill = (p.w >> 31u) ^ (p.w >> 29u) ^ (p.w >> 28u);
    let vl = p.z ^ spill;
    let vh = p.w;
    let rl = p.x ^ vl ^ (vl << 1u) ^ (vl << 3u) ^ (vl << 4u);
    let rh = p.y ^ vh ^ ((vh << 1u) | (vl >> 31u)) ^ ((vh << 3u) | (vl >> 29u)) ^ ((vh << 4u) | (vl >> 28u));
    return vec2<u32>(rl, rh);
}

fn k_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return reduce64(clmul64(a, b));
}

fn k_times_x(v: vec2<u32>) -> vec2<u32> {
    let mask = 0u - (v.y >> 31u);
    return vec2<u32>((v.x << 1u) ^ (mask & 0x1bu), (v.y << 1u) | (v.x >> 31u));
}

fn shl1_128(p: vec4<u32>) -> vec4<u32> {
    return vec4<u32>(
        p.x << 1u,
        (p.y << 1u) | (p.x >> 31u),
        (p.z << 1u) | (p.y >> 31u),
        (p.w << 1u) | (p.z >> 31u),
    );
}

// E128 = K[y] / (y^2 + x*y + 1)
fn e128_times_x(a: vec4<u32>) -> vec4<u32> {
    return vec4<u32>(k_times_x(a.xy), k_times_x(a.zw));
}

fn e128_times_y(a: vec4<u32>) -> vec4<u32> {
    return vec4<u32>(a.zw, a.xy ^ k_times_x(a.zw));
}

fn e128_mul(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    let p0 = clmul64(a.xy, b.xy);
    let p1 = clmul64(a.zw, b.zw);
    let pm = clmul64(a.xy ^ a.zw, b.xy ^ b.zw) ^ p0 ^ p1;
    let c0 = reduce64(p0 ^ p1);
    let c1 = reduce64(pm ^ shl1_128(p1));
    return vec4<u32>(c0, c1);
}

fn e128_mul_k(a: vec4<u32>, k: vec2<u32>) -> vec4<u32> {
    return vec4<u32>(k_mul(a.xy, k), k_mul(a.zw, k));
}

fn e128_square(a: vec4<u32>) -> vec4<u32> {
    let s0 = spread64(a.xy);
    let s1 = spread64(a.zw);
    return vec4<u32>(reduce64(s0 ^ s1), reduce64(shl1_128(s1)));
}

// E256 = E128[z] / (z^2 + x*z + y)
fn e256_add(a: E256, b: E256) -> E256 {
    return E256(a.c0 ^ b.c0, a.c1 ^ b.c1);
}

fn e256_times_x(a: E256) -> E256 {
    return E256(e128_times_x(a.c0), e128_times_x(a.c1));
}

fn e256_times_x2(a: E256) -> E256 {
    return e256_times_x(e256_times_x(a));
}

fn e256_mul(a: E256, b: E256) -> E256 {
    let p0 = e128_mul(a.c0, b.c0);
    let p1 = e128_mul(a.c1, b.c1);
    let pm = e128_mul(a.c0 ^ a.c1, b.c0 ^ b.c1) ^ p0 ^ p1;
    return E256(p0 ^ e128_times_y(p1), pm ^ e128_times_x(p1));
}

fn e256_mul_k(a: E256, k: vec2<u32>) -> E256 {
    return E256(e128_mul_k(a.c0, k), e128_mul_k(a.c1, k));
}

fn e256_square(a: E256) -> E256 {
    let s0 = e128_square(a.c0);
    let s1 = e128_square(a.c1);
    return E256(s0 ^ e128_times_y(s1), e128_times_x(s1));
}

@compute @workgroup_size(256)
fn verify_e256_ops(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.n_pairs) {
        return;
    }
    let a = in_a[idx];
    let b = in_b[idx];
    let k = in_k[idx];
    let base = idx * 5u;
    out_res[base + 0u] = e256_mul(a, b);
    out_res[base + 1u] = e256_square(a);
    out_res[base + 2u] = e256_mul_k(a, k);
    out_res[base + 3u] = e256_times_x(a);
    out_res[base + 4u] = e256_times_x2(a);
}
