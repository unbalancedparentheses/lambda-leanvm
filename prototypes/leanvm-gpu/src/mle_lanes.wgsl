// Portable WebGPU (WGSL) Zero-PCIe VRAM-Resident MLE & Pack-Fold Kernels for EF `leanVM`:
//   1. `mle_lanes_f64`:   Evaluates `n_lanes` F64 lanes (length `2^n_log`) at factored `(eq_lo, eq_hi)`
//                         in a single coalesced VRAM sweep (handles `ood_sample`, `OutputClaim`, `output_claim`!).
//   2. `fold_packs_f64`:  Computes `open_inputs` `folded[(i + 16*slot)*64 + z]` directly from VRAM `committed_buf`
//                         with 100% coalesced 256-word tile loads (`4 KiB` LDS, ZERO CPU `committed` readback!).
//   3. `reduce_fold_packs`: Collapses `n_wg_hi` workgroup partials into the final `n_lanes * 1024` F128 output.

struct MleParams {
    n_lanes: u32,
    n_lo: u32,     // <= 256 (power of 2)
    n_hi: u32,     // n = n_lo * n_hi (or n_packs = n_lo * n_hi for fold_packs)
    n_wg_hi: u32,
}

@group(0) @binding(0) var<uniform> params: MleParams;
@group(0) @binding(1) var<storage, read> lanes: array<vec2<u32>>;     // n_lanes * n F64s
@group(0) @binding(2) var<storage, read> eq_lo: array<vec4<u32>>;     // n_lo F128s
@group(0) @binding(3) var<storage, read> eq_hi: array<vec4<u32>>;     // n_hi F128s
@group(0) @binding(4) var<storage, read_write> partials: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> final_out: array<vec4<u32>>;

var<workgroup> s_red: array<vec4<u32>, 256>;
var<workgroup> s_w_lo: array<u32, 256>;
var<workgroup> s_w_hi: array<u32, 256>;
var<workgroup> s_eq_tile: array<vec4<u32>, 16>;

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

fn f64_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return reduce64(clmul64(a, b));
}

fn f128_mul_base(a: vec4<u32>, b: vec2<u32>) -> vec4<u32> {
    let c0 = f64_mul(a.xy, b);
    let c1 = f64_mul(a.zw, b);
    return vec4<u32>(c0.x, c0.y, c1.x, c1.y);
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

// Dispatch: `(n_lanes, n_wg_hi, 1)` with `@workgroup_size(256)`
// Computes `partials[lane * n_wg_hi + wg_y] = sum_{h in stride, l < n_lo} lanes[lane*n + h*n_lo + l] * eq_lo[l] * eq_hi[h]`.
@compute @workgroup_size(256)
fn mle_lanes_f64(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let lane = wid.x;
    let wg_y = wid.y;
    let n_lo = params.n_lo;
    let n_hi = params.n_hi;
    let n_wg_hi = params.n_wg_hi;
    let n = n_lo * n_hi;
    let lane_base = lane * n;

    var acc = vec4<u32>(0u);
    if (tid < n_lo) {
        for (var h: u32 = wg_y; h < n_hi; h = h + n_wg_hi) {
            let v = lanes[lane_base + h * n_lo + tid];
            acc ^= f128_mul_base(eq_hi[h], v);
        }
        acc = f128_mul(acc, eq_lo[tid]);
    }
    s_red[tid] = acc;
    workgroupBarrier();

    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            s_red[tid] ^= s_red[tid + s];
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        partials[lane * n_wg_hi + wg_y] = s_red[0u];
    }
}

// Dispatch: `(n_lanes, n_wg_hi, 1)` with `@workgroup_size(256)`
// Here `n_packs = n / 16 = n_lo * n_hi`, with `n_lo` a multiple of 16 (`<= 256`, e.g. 256 for N_LOG >= 12).
// Thread `(i = tid & 15, z4 = tid >> 4)` accumulates bits `4*z4 .. 4*z4+3` of `lanes[slot*n + 16*pack + i]`.
@compute @workgroup_size(256)
fn fold_packs_f64(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let slot = wid.x;
    let wg_y = wid.y;
    let n_lanes = params.n_lanes;
    let n_lo = params.n_lo;   // 256 (multiple of 16)
    let n_hi = params.n_hi;
    let n_wg_hi = params.n_wg_hi;
    let n = n_lo * n_hi * 16u;
    let lane_base = slot * n;

    let inst_i = tid & 15u;
    let z4 = tid >> 4u;       // 0..15 (4 bits per thread)
    let use_hi_word = z4 >= 8u;
    let bit_shift = (z4 & 7u) * 4u;

    var tot0 = vec4<u32>(0u);
    var tot1 = vec4<u32>(0u);
    var tot2 = vec4<u32>(0u);
    var tot3 = vec4<u32>(0u);

    for (var h: u32 = wg_y; h < n_hi; h = h + n_wg_hi) {
        var acc0 = vec4<u32>(0u);
        var acc1 = vec4<u32>(0u);
        var acc2 = vec4<u32>(0u);
        var acc3 = vec4<u32>(0u);

        let h_pack_base = h * n_lo;
        for (var l_tile: u32 = 0u; l_tile < n_lo; l_tile = l_tile + 16u) {
            // 100% coalesced load of 16 packs x 16 instances = 256 F64s!
            let w = lanes[lane_base + (h_pack_base + l_tile) * 16u + tid];
            s_w_lo[tid] = w.x;
            s_w_hi[tid] = w.y;
            if (tid < 16u) {
                s_eq_tile[tid] = eq_lo[l_tile + tid];
            }
            workgroupBarrier();

            for (var dp: u32 = 0u; dp < 16u; dp = dp + 1u) {
                let idx = dp * 16u + inst_i;
                let word = select(s_w_lo[idx], s_w_hi[idx], use_hi_word);
                let nib = (word >> bit_shift) & 15u;
                let eqv = s_eq_tile[dp];
                if ((nib & 1u) != 0u) { acc0 ^= eqv; }
                if ((nib & 2u) != 0u) { acc1 ^= eqv; }
                if ((nib & 4u) != 0u) { acc2 ^= eqv; }
                if ((nib & 8u) != 0u) { acc3 ^= eqv; }
            }
            workgroupBarrier();
        }

        let eh = eq_hi[h];
        tot0 ^= f128_mul(acc0, eh);
        tot1 ^= f128_mul(acc1, eh);
        tot2 ^= f128_mul(acc2, eh);
        tot3 ^= f128_mul(acc3, eh);
    }

    let out_base = (wg_y * n_lanes + slot) * 1024u + inst_i * 64u + z4 * 4u;
    partials[out_base + 0u] = tot0;
    partials[out_base + 1u] = tot1;
    partials[out_base + 2u] = tot2;
    partials[out_base + 3u] = tot3;
}

// Dispatch: `(n_lanes * 4, 1, 1)` with `@workgroup_size(256)` — collapses `n_wg_hi` partials -> `n_lanes * 1024` F128s!
@compute @workgroup_size(256)
fn reduce_fold_packs(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let idx = wid.x * 256u + lid.x; // 0 .. n_lanes * 1024 - 1
    let stride = params.n_lanes * 1024u;
    let n_wg_hi = params.n_wg_hi;
    if (idx < stride) {
        var acc = vec4<u32>(0u);
        for (var w: u32 = 0u; w < n_wg_hi; w = w + 1u) {
            acc ^= partials[w * stride + idx];
        }
        final_out[idx] = acc;
    }
}
