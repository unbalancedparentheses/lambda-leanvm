// Portable WebGPU (WGSL) Fused VRAM-Resident `WARP M=8` Linear-Time Accumulation (`K -> E256`).
//
// Computes:
//   `acc_cw[j] = sum_{m=0}^7 beta_pows[m] * cw_m[j]`
// directly in VRAM (ZERO NTTs, ZERO host copies, ZERO `clmul`s!).
//
// Uses 16 KiB LDS M4RI-8 byte LUTs:
//   - Precomputed on CPU (< 0.05 ms): `m4ri_luts[m * 8 * 256 + byte_pos * 256 + byte_val]` (512 KiB total).
//   - Each workgroup (256 threads) processes 1,024 elements (4 elements/thread in registers).
//   - For each `m = 0..7`, loads 2 bytes (512 E256s = 16 KiB) at a time into LDS -> 100% VRAM bandwidth bound!
//   - Supports `elem_offset` so `acc_cw` can be split across 2 x 1 GiB halves for 11,200 sigs (2 GiB total).

struct E256 {
    c0: vec4<u32>,
    c1: vec4<u32>,
}

struct Warp8Params {
    n_elems: u32,      // number of elements to process in this dispatch
    src_offset: u32,   // starting element offset in cw0..cw7
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Warp8Params;
@group(0) @binding(1) var<storage, read> m4ri_luts: array<E256>; // 8 * 8 * 256 E256s (512 KiB)
@group(0) @binding(2) var<storage, read> cw0: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> cw1: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> cw2: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> cw3: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read> cw4: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read> cw5: array<vec2<u32>>;
@group(0) @binding(8) var<storage, read> cw6: array<vec2<u32>>;
@group(0) @binding(9) var<storage, read> cw7: array<vec2<u32>>;
@group(0) @binding(10) var<storage, read_write> acc_out: array<E256>;

// 16 KiB LDS: 2 bytes x 256 entries x E256 (vec4 + vec4)
var<workgroup> lut_c0: array<vec4<u32>, 512>;
var<workgroup> lut_c1: array<vec4<u32>, 512>;

fn load_cw(m: u32, idx: u32, ok: bool) -> vec2<u32> {
    if (!ok) {
        return vec2<u32>(0u, 0u);
    }
    switch m {
        case 0u: { return cw0[idx]; }
        case 1u: { return cw1[idx]; }
        case 2u: { return cw2[idx]; }
        case 3u: { return cw3[idx]; }
        case 4u: { return cw4[idx]; }
        case 5u: { return cw5[idx]; }
        case 6u: { return cw6[idx]; }
        default: { return cw7[idx]; }
    }
}

@compute @workgroup_size(256)
fn warp8_accumulate(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let tid = lid.x;
    let wg_idx = wid.y * nwg.x + wid.x;
    let base_local = wg_idx * 1024u + tid;
    let n_elems = params.n_elems;
    let src_off = params.src_offset;

    let i0 = base_local + 0u;   let ok0 = i0 < n_elems;
    let i1 = base_local + 256u; let ok1 = i1 < n_elems;
    let i2 = base_local + 512u; let ok2 = i2 < n_elems;
    let i3 = base_local + 768u; let ok3 = i3 < n_elems;

    var a0_c0 = vec4<u32>(0u); var a0_c1 = vec4<u32>(0u);
    var a1_c0 = vec4<u32>(0u); var a1_c1 = vec4<u32>(0u);
    var a2_c0 = vec4<u32>(0u); var a2_c1 = vec4<u32>(0u);
    var a3_c0 = vec4<u32>(0u); var a3_c1 = vec4<u32>(0u);

    for (var m: u32 = 0u; m < 8u; m = m + 1u) {
        let v0 = load_cw(m, src_off + i0, ok0);
        let v1 = load_cw(m, src_off + i1, ok1);
        let v2 = load_cw(m, src_off + i2, ok2);
        let v3 = load_cw(m, src_off + i3, ok3);

        let m_base = m * 2048u; // 8 * 256

        // 4 tiles of 2 bytes each (covering all 8 bytes of K)
        for (var tile: u32 = 0u; tile < 4u; tile = tile + 1u) {
            let t_off = m_base + tile * 512u;
            let e_lo = m4ri_luts[t_off + tid];
            let e_hi = m4ri_luts[t_off + 256u + tid];
            lut_c0[tid]        = e_lo.c0; lut_c1[tid]        = e_lo.c1;
            lut_c0[256u + tid] = e_hi.c0; lut_c1[256u + tid] = e_hi.c1;
            workgroupBarrier();

            let use_hi = (tile >= 2u);
            let sh = (tile & 1u) * 16u;

            let w0 = select(v0.x, v0.y, use_hi) >> sh;
            let w1 = select(v1.x, v1.y, use_hi) >> sh;
            let w2 = select(v2.x, v2.y, use_hi) >> sh;
            let w3 = select(v3.x, v3.y, use_hi) >> sh;

            let b0a = w0 & 255u; let b0b = 256u + ((w0 >> 8u) & 255u);
            a0_c0 ^= lut_c0[b0a] ^ lut_c0[b0b];
            a0_c1 ^= lut_c1[b0a] ^ lut_c1[b0b];

            let b1a = w1 & 255u; let b1b = 256u + ((w1 >> 8u) & 255u);
            a1_c0 ^= lut_c0[b1a] ^ lut_c0[b1b];
            a1_c1 ^= lut_c1[b1a] ^ lut_c1[b1b];

            let b2a = w2 & 255u; let b2b = 256u + ((w2 >> 8u) & 255u);
            a2_c0 ^= lut_c0[b2a] ^ lut_c0[b2b];
            a2_c1 ^= lut_c1[b2a] ^ lut_c1[b2b];

            let b3a = w3 & 255u; let b3b = 256u + ((w3 >> 8u) & 255u);
            a3_c0 ^= lut_c0[b3a] ^ lut_c0[b3b];
            a3_c1 ^= lut_c1[b3a] ^ lut_c1[b3b];

            workgroupBarrier();
        }
    }

    if (ok0) { acc_out[i0] = E256(a0_c0, a0_c1); }
    if (ok1) { acc_out[i1] = E256(a1_c0, a1_c1); }
    if (ok2) { acc_out[i2] = E256(a2_c0, a2_c1); }
    if (ok3) { acc_out[i3] = E256(a3_c0, a3_c1); }
}
