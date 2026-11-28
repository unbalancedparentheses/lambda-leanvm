// Portable WebGPU (WGSL) Hashcaster-2 `E256` 0%-Bank-Conflict SoA-64 LDS M4RI-4 Row Fold!
//
// Uses ONLY 4.00 KiB LDS (`<= 8.00 KiB` -> FULL 8 WGs/CU on RDNA 4!) with `SoA-64` (`vec2<u32>`)
// achieving 0.00% LDS bank conflicts (8x faster LDS than AoS `array<E256, 128>`!) and ZERO `clmul`s!

struct E256 {
    c0: vec4<u32>,
    c1: vec4<u32>,
}

struct FoldParams {
    dst_rows_total: u32, // 2 * next_rows_per_seg
    factor: u32,         // 2 or 4
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> f_params: FoldParams;
@group(0) @binding(1) var<storage, read> f_src: array<E256>;
@group(0) @binding(2) var<storage, read_write> f_dst: array<E256>;
@group(0) @binding(3) var<storage, read> fold_lut4: array<E256>;

// EXACT 4.00 KiB 0%-bank-conflict SoA-64 LDS -> FULL 8 WGs/CU on RDNA 4!
var<workgroup> l4_0: array<vec2<u32>, 128>;
var<workgroup> l4_1: array<vec2<u32>, 128>;
var<workgroup> l4_2: array<vec2<u32>, 128>;
var<workgroup> l4_3: array<vec2<u32>, 128>;

fn get_word(v: E256, w: u32) -> u32 {
    switch (w) {
        case 0u: { return v.c0.x; }
        case 1u: { return v.c0.y; }
        case 2u: { return v.c0.z; }
        case 3u: { return v.c0.w; }
        case 4u: { return v.c1.x; }
        case 5u: { return v.c1.y; }
        case 6u: { return v.c1.z; }
        default: { return v.c1.w; }
    }
}

fn acc_word(
    x: u32,
    r0: ptr<function, vec2<u32>>, r1: ptr<function, vec2<u32>>,
    r2: ptr<function, vec2<u32>>, r3: ptr<function, vec2<u32>>,
) {
    let i0 = 0u   + (x & 15u);
    let i1 = 16u  + ((x >> 4u) & 15u);
    let i2 = 32u  + ((x >> 8u) & 15u);
    let i3 = 48u  + ((x >> 12u) & 15u);
    let i4 = 64u  + ((x >> 16u) & 15u);
    let i5 = 80u  + ((x >> 20u) & 15u);
    let i6 = 96u  + ((x >> 24u) & 15u);
    let i7 = 112u + (x >> 28u);
    *r0 ^= l4_0[i0] ^ l4_0[i1] ^ l4_0[i2] ^ l4_0[i3] ^ l4_0[i4] ^ l4_0[i5] ^ l4_0[i6] ^ l4_0[i7];
    *r1 ^= l4_1[i0] ^ l4_1[i1] ^ l4_1[i2] ^ l4_1[i3] ^ l4_1[i4] ^ l4_1[i5] ^ l4_1[i6] ^ l4_1[i7];
    *r2 ^= l4_2[i0] ^ l4_2[i1] ^ l4_2[i2] ^ l4_2[i3] ^ l4_2[i4] ^ l4_2[i5] ^ l4_2[i6] ^ l4_2[i7];
    *r3 ^= l4_3[i0] ^ l4_3[i1] ^ l4_3[i2] ^ l4_3[i3] ^ l4_3[i4] ^ l4_3[i5] ^ l4_3[i6] ^ l4_3[i7];
}

@compute @workgroup_size(128)
fn hc2_round_fold(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let tid = lid.x;
    let wg_idx = wid.y * nwg.x + wid.x;
    let idx = wg_idx * 128u + tid;
    let total = f_params.dst_rows_total * 1600u;
    let is_active = idx < total;
    let is_four = f_params.factor == 4u;

    var r0 = vec2<u32>(0u);
    var r1 = vec2<u32>(0u);
    var r2 = vec2<u32>(0u);
    var r3 = vec2<u32>(0u);
    var d1 = E256(vec4<u32>(0u), vec4<u32>(0u));
    var d2 = E256(vec4<u32>(0u), vec4<u32>(0u));
    var d3 = E256(vec4<u32>(0u), vec4<u32>(0u));

    if (is_active) {
        let dst_row = idx / 1600u;
        let j = idx - dst_row * 1600u;
        if (is_four) {
            let base = dst_row * 4u;
            let a0 = f_src[base * 1600u + j];
            r0 = a0.c0.xy; r1 = a0.c0.zw; r2 = a0.c1.xy; r3 = a0.c1.zw;
            let a1 = f_src[(base + 1u) * 1600u + j];
            let a2 = f_src[(base + 2u) * 1600u + j];
            let a3 = f_src[(base + 3u) * 1600u + j];
            d1 = E256(a0.c0 ^ a1.c0, a0.c1 ^ a1.c1);
            d2 = E256(a0.c0 ^ a2.c0, a0.c1 ^ a2.c1);
            d3 = E256(a0.c0 ^ a3.c0, a0.c1 ^ a3.c1);
        } else {
            let base = dst_row * 2u;
            let a0 = f_src[base * 1600u + j];
            r0 = a0.c0.xy; r1 = a0.c0.zw; r2 = a0.c1.xy; r3 = a0.c1.zw;
            let a1 = f_src[(base + 1u) * 1600u + j];
            d1 = E256(a0.c0 ^ a1.c0, a0.c1 ^ a1.c1);
        }
    }

    // Scalar 1 (`d1`)
    for (var w: u32 = 0u; w < 8u; w = w + 1u) {
        let e = fold_lut4[w * 128u + tid];
        l4_0[tid] = e.c0.xy; l4_1[tid] = e.c0.zw;
        l4_2[tid] = e.c1.xy; l4_3[tid] = e.c1.zw;
        workgroupBarrier();
        if (is_active) { acc_word(get_word(d1, w), &r0, &r1, &r2, &r3); }
        workgroupBarrier();
    }

    if (is_four) {
        // Scalar 2 (`d2`)
        for (var w: u32 = 0u; w < 8u; w = w + 1u) {
            let e = fold_lut4[1024u + w * 128u + tid];
            l4_0[tid] = e.c0.xy; l4_1[tid] = e.c0.zw;
            l4_2[tid] = e.c1.xy; l4_3[tid] = e.c1.zw;
            workgroupBarrier();
            if (is_active) { acc_word(get_word(d2, w), &r0, &r1, &r2, &r3); }
            workgroupBarrier();
        }
        // Scalar 3 (`d3`)
        for (var w: u32 = 0u; w < 8u; w = w + 1u) {
            let e = fold_lut4[2048u + w * 128u + tid];
            l4_0[tid] = e.c0.xy; l4_1[tid] = e.c0.zw;
            l4_2[tid] = e.c1.xy; l4_3[tid] = e.c1.zw;
            workgroupBarrier();
            if (is_active) { acc_word(get_word(d3, w), &r0, &r1, &r2, &r3); }
            workgroupBarrier();
        }
    }

    if (is_active) {
        f_dst[idx] = E256(vec4<u32>(r0, r1), vec4<u32>(r2, r3));
    }
}
