// Portable WebGPU (WGSL) `leanVM` `Round::fold` (`PowerField::fold_row`) kernel — SoA64 M4RI-8!
//
// Folds `arity` rows (`arity = 2` for 1-var fold, `arity = 4` for 2-var fold) into 1 row directly
// in VRAM in `PowerField`:
//   dst[v][j] = src[arity*v][j] ^ sum_{m=1..arity-1} weight_m * (src[arity*v][j] ^ src[arity*v + m][j])
//
// Because multiplication by a fixed `PowerField` weight is GF(2)-linear (128 -> 128 bits),
// each weight multiplication is 16 SoA64 M4RI-8 byte lookups in 16 KiB LDS (zero clmul64, zero Barrett!).
//
// Dispatch: `(25, n_out_rows.div_ceil(16), 1)` with `@workgroup_size(256)`:
// - 256 threads = 4 rows (`r_loc = tid >> 6`) x 64 positions (`j_loc = tid & 63`)
// - 4 output rows per thread (16 output rows x 64 positions = 1,024 outputs/WG).

struct FoldParams {
    n_out_rows: u32,
    arity: u32, // 2 (1-var fold) or 4 (2-var fold)
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: FoldParams;
@group(0) @binding(1) var<storage, read> src_rows: array<vec2<u32>>;
// (arity - 1) x 16 bytes x 256 entries x vec4<u32> (64 KiB for arity=2, 192 KiB for arity=4)
@group(0) @binding(2) var<storage, read> fold_luts: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> dst_rows: array<vec2<u32>>;

// 16 KiB SoA-64 M4RI-8 LDS LUT (4 input bytes x 256 entries x 2 vec2<u32>)
var<workgroup> lut_lo: array<vec2<u32>, 1024>;
var<workgroup> lut_hi: array<vec2<u32>, 1024>;

fn load_elem(row: u32, j: u32, valid: bool) -> vec4<u32> {
    if (!valid) {
        return vec4<u32>(0u);
    }
    let base = row * 3200u + j;
    return vec4<u32>(src_rows[base], src_rows[base + 1600u]);
}

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let j = wid.x * 64u + (tid & 63u);
    let r_loc = tid >> 6u;
    let v_base = wid.y * 16u + r_loc;
    let n_out = params.n_out_rows;
    let arity = params.arity;
    let n_others = arity - 1u;

    let v0 = v_base + 0u;  let ok0 = v0 < n_out;
    let v1 = v_base + 4u;  let ok1 = v1 < n_out;
    let v2 = v_base + 8u;  let ok2 = v2 < n_out;
    let v3 = v_base + 12u; let ok3 = v3 < n_out;

    let l0 = load_elem(v0 * arity, j, ok0);
    let l1 = load_elem(v1 * arity, j, ok1);
    let l2 = load_elem(v2 * arity, j, ok2);
    let l3 = load_elem(v3 * arity, j, ok3);

    var a0l = l0.xy; var a0h = l0.zw;
    var a1l = l1.xy; var a1h = l1.zw;
    var a2l = l2.xy; var a2h = l2.zw;
    var a3l = l3.xy; var a3h = l3.zw;

    for (var m: u32 = 0u; m < n_others; m = m + 1u) {
        let d0 = l0 ^ load_elem(v0 * arity + 1u + m, j, ok0);
        let d1 = l1 ^ load_elem(v1 * arity + 1u + m, j, ok1);
        let d2 = l2 ^ load_elem(v2 * arity + 1u + m, j, ok2);
        let d3 = l3 ^ load_elem(v3 * arity + 1u + m, j, ok3);

        let lut_m_base = m * 16u;

        // 4 tiles (one per u32 limb of 128-bit `d`: x, y, z, w)
        for (var tile: u32 = 0u; tile < 4u; tile = tile + 1u) {
            let t_base = lut_m_base + tile * 4u;
            let u0 = fold_luts[(t_base + 0u) * 256u + tid];
            let u1 = fold_luts[(t_base + 1u) * 256u + tid];
            let u2 = fold_luts[(t_base + 2u) * 256u + tid];
            let u3 = fold_luts[(t_base + 3u) * 256u + tid];
            lut_lo[0u   + tid] = u0.xy; lut_hi[0u   + tid] = u0.zw;
            lut_lo[256u + tid] = u1.xy; lut_hi[256u + tid] = u1.zw;
            lut_lo[512u + tid] = u2.xy; lut_hi[512u + tid] = u2.zw;
            lut_lo[768u + tid] = u3.xy; lut_hi[768u + tid] = u3.zw;
            workgroupBarrier();

            let w0 = d0[tile];
            let w1 = d1[tile];
            let w2 = d2[tile];
            let w3 = d3[tile];

            var i0: u32; var i1: u32; var i2: u32; var i3: u32;

            i0 = w0 & 255u; i1 = 256u + ((w0 >> 8u) & 255u); i2 = 512u + ((w0 >> 16u) & 255u); i3 = 768u + (w0 >> 24u);
            a0l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
            a0h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

            i0 = w1 & 255u; i1 = 256u + ((w1 >> 8u) & 255u); i2 = 512u + ((w1 >> 16u) & 255u); i3 = 768u + (w1 >> 24u);
            a1l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
            a1h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

            i0 = w2 & 255u; i1 = 256u + ((w2 >> 8u) & 255u); i2 = 512u + ((w2 >> 16u) & 255u); i3 = 768u + (w2 >> 24u);
            a2l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
            a2h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

            i0 = w3 & 255u; i1 = 256u + ((w3 >> 8u) & 255u); i2 = 512u + ((w3 >> 16u) & 255u); i3 = 768u + (w3 >> 24u);
            a3l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
            a3h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

            workgroupBarrier();
        }
    }

    if (ok0) { dst_rows[v0 * 3200u + j] = a0l; dst_rows[v0 * 3200u + 1600u + j] = a0h; }
    if (ok1) { dst_rows[v1 * 3200u + j] = a1l; dst_rows[v1 * 3200u + 1600u + j] = a1h; }
    if (ok2) { dst_rows[v2 * 3200u + j] = a2l; dst_rows[v2 * 3200u + 1600u + j] = a2h; }
    if (ok3) { dst_rows[v3 * 3200u + j] = a3l; dst_rows[v3 * 3200u + 1600u + j] = a3h; }
}
