// Portable WebGPU (WGSL) 100% VRAM-Resident WHIR Level-0 Factored Affine Fold for EF `leanVM`!
//
// Eliminates BOTH the 400 MiB `committed` PCIe readback AND the entire 850+ ms CPU WHIR L0 fold:
//   1. `build_eq_f128`:     Expands factored `(eq_lo, eq_hi)` into `lane_block`-element `F128` eq table in VRAM.
//   2. `project_f64_l0`:    4-lane tiled projection of all `n_live_lanes` F64 lanes + `live_pairs` `X F` lanes
//                           directly from VRAM `committed_buf` onto `k_pt0`, `k_pt1`, and `k_rs` (128 bit-buckets)!
//   3. `fold_f64_to_f128`:  Folds `n_live_lanes` F64 lanes -> `live_pairs` F128 lanes in VRAM (`lanes_a`).
//   4. `project_xf_f128`:   2-lane tiled projection of `X F` (F128) for Rounds `1..initial_k` onto `k_pts` + `k_rs`.
//   5. `fold_f128`:         Ping-pong folds `cur_live` F128 lanes -> `pairs_live` F128 lanes in VRAM.
//   6. `reduce_proj`:       Collapses `n_wg_c` projection partials -> `n_vlanes * n_terms` F128s (`<= 156 KiB` readback!).
//   7. `lift_w_l0`:         Lifts the single surviving weight row `a_rows[0]` (`130` terms) onto `w[0..lane_block]`
//                           via 64 KiB M4RI-8 LUT in VRAM (`~0.3 ms`!).

struct WhirParams {
    lane_block: u32,    // 1 << log_msg_cols_0
    lane_stride: u32,   // >= lane_block + initial_k + 1 (fixed stride for F128 ping-pong buffers)
    n_live_lanes: u32,  // active input lanes (50 in round 0; 25, 13, 7, 4, 2 in rounds 1..5)
    cur_len: u32,       // active length per lane (`lane_block` in r0, `lane_block + r` in round r)
    n_pts: u32,         // 1 or 2
    n_terms: u32,       // n_pts + 128
    n_wg_c: u32,        // chunk workgroups along `0..lane_block`
    n_vlanes: u32,      // number of projected virtual lanes (`n_live + live_pairs` in r0, `pairs_live` in r>=1)
    alpha: vec4<u32>,   // fold challenge alpha (or a0_pt0 for lift_w_l0)
    beta: vec4<u32>,    // fold challenge beta  (or a0_pt1 for lift_w_l0)
    extra0: u32,        // eq_lo len (for build_eq_f128)
    extra1: u32,
    extra2: u32,
    extra3: u32,
}

@group(0) @binding(0) var<uniform> params: WhirParams;
@group(0) @binding(1) var<storage, read> xmul_a: array<vec2<u32>>;        // 64 F64 constants
@group(0) @binding(2) var<storage, read> lanes_f64: array<vec2<u32>>;     // committed_buf (n_live * lane_block F64s)
@group(0) @binding(3) var<storage, read> lanes_in: array<vec4<u32>>;      // F128 ping-pong src
@group(0) @binding(4) var<storage, read_write> lanes_out: array<vec4<u32>>; // F128 ping-pong dst
@group(0) @binding(5) var<storage, read> k_pt0: array<vec4<u32>>;         // lane_block F128s
@group(0) @binding(6) var<storage, read> k_pt1: array<vec4<u32>>;         // lane_block F128s
@group(0) @binding(7) var<storage, read> k_rs: array<vec4<u32>>;          // lane_block F128s
@group(0) @binding(8) var<storage, read_write> partials: array<vec4<u32>>;
@group(0) @binding(9) var<storage, read_write> final_out: array<vec4<u32>>;

// Total LDS = 2 KiB (`s_kr`) + 4 KiB (`s_v`) + 4 KiB (`s_t` Batched-M4RI-4!) = 10.0 KiB -> 6 WGs/CU on RDNA 4!
var<workgroup> s_kr: array<u32, 512>;
var<workgroup> s_v: array<vec2<u32>, 512>;
var<workgroup> s_t: array<vec2<u32>, 512>;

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

struct Unred128 {
    c0: vec4<u32>,
    c1: vec4<u32>,
}

fn f128_mul_add_unred(acc: Unred128, a: vec4<u32>, b: vec4<u32>) -> Unred128 {
    let p0 = clmul64(a.xy, b.xy);
    let p1 = clmul64(a.zw, b.zw);
    let pm = clmul64(a.xy ^ a.zw, b.xy ^ b.zw) ^ p0 ^ p1;
    let p1s = vec4<u32>(p1.x << 1u, (p1.y << 1u) | (p1.x >> 31u), (p1.z << 1u) | (p1.y >> 31u), (p1.w << 1u) | (p1.z >> 31u));
    return Unred128(acc.c0 ^ p0 ^ p1, acc.c1 ^ pm ^ p1s);
}

fn finish_unred(u: Unred128) -> vec4<u32> {
    let c0 = reduce64(u.c0);
    let c1 = reduce64(u.c1);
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

fn xmul_at_f64(lane_base: u32, in_len: u32, c: u32) -> vec2<u32> {
    if (c == 0u) {
        return vec2<u32>(0u, 0u);
    }
    let a = select(vec2<u32>(0u, 0u), lanes_f64[lane_base + c - 1u], (c - 1u) < in_len);
    if ((c & 1u) == 1u) {
        let b = select(vec2<u32>(0u, 0u), lanes_f64[lane_base + c], c < in_len);
        return a ^ b;
    } else {
        let tz = countTrailingZeros(c);
        let far = c + (1u << tz) - 1u;
        let b = select(vec2<u32>(0u, 0u), lanes_f64[lane_base + far], far < in_len);
        return f64_mul(a ^ b, xmul_a[tz]);
    }
}

fn xmul_at_f128(lane_base: u32, in_len: u32, c: u32) -> vec4<u32> {
    if (c == 0u) {
        return vec4<u32>(0u);
    }
    let a = select(vec4<u32>(0u), lanes_in[lane_base + c - 1u], (c - 1u) < in_len);
    if ((c & 1u) == 1u) {
        let b = select(vec4<u32>(0u), lanes_in[lane_base + c], c < in_len);
        return a ^ b;
    } else {
        let tz = countTrailingZeros(c);
        let far = c + (1u << tz) - 1u;
        let b = select(vec4<u32>(0u), lanes_in[lane_base + far], far < in_len);
        return f128_mul_base(a ^ b, xmul_a[tz]);
    }
}

fn load_vlane_f64(vl: u32, n_live: u32, lane_block: u32, c: u32) -> vec2<u32> {
    if (vl < n_live) {
        return lanes_f64[vl * lane_block + c];
    } else {
        let m = vl - n_live;
        return xmul_at_f64((2u * m) * lane_block, lane_block, c);
    }
}

fn reduce128_vec4(tid: u32, val: vec4<u32>) -> vec4<u32> {
    let b = tid * 4u;
    s_kr[b + 0u] = val.x; s_kr[b + 1u] = val.y; s_kr[b + 2u] = val.z; s_kr[b + 3u] = val.w;
    workgroupBarrier();
    for (var s: u32 = 64u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            let ob = (tid + s) * 4u;
            s_kr[b + 0u] ^= s_kr[ob + 0u];
            s_kr[b + 1u] ^= s_kr[ob + 1u];
            s_kr[b + 2u] ^= s_kr[ob + 2u];
            s_kr[b + 3u] ^= s_kr[ob + 3u];
        }
        workgroupBarrier();
    }
    return vec4<u32>(s_kr[0u], s_kr[1u], s_kr[2u], s_kr[3u]);
}

// Entry 1: Expand factored `(eq_lo in k_pt0, eq_hi in k_pt1)` -> `lanes_out[0..lane_block]`.
// Dispatch: `(ceil(lane_block / 256), 1, 1)` with `@workgroup_size(256)`
@compute @workgroup_size(256)
fn build_eq_f128(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let idx = wid.x * 256u + lid.x;
    let n = params.lane_block;
    let n_lo = params.extra0;
    if (idx < n) {
        let l = idx & (n_lo - 1u);
        let h = idx / n_lo;
        lanes_out[idx] = f128_mul(k_pt1[h], k_pt0[l]);
    }
}

// Entry 2a: Ultra-Fast M4RI-8 4-lane Round-0 RS-ONLY F64 projection (half the LDS lookups of M4RI-4!)
// Dispatch: `(ceil(n_vlanes / 4), n_wg_c, 1)` with `@workgroup_size(128)`
@compute @workgroup_size(128)
fn project_f64_l0(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x; // 0..127
    let vl_base = wid.x * 4u;
    let wg_c = wid.y;
    let lane_block = params.lane_block;
    let n_live = params.n_live_lanes;
    let n_pts = params.n_pts;
    let n_terms = params.n_terms;
    let n_wg_c = params.n_wg_c;
    let n_vlanes = params.n_vlanes;

    let ok0 = (vl_base + 0u) < n_vlanes; let ok1 = (vl_base + 1u) < n_vlanes;
    let ok2 = (vl_base + 2u) < n_vlanes; let ok3 = (vl_base + 3u) < n_vlanes;

    var r0 = vec2<u32>(0u); var r1 = vec2<u32>(0u); var r2 = vec2<u32>(0u); var r3 = vec2<u32>(0u);

    let wi = tid >> 5u;
    let bm = tid & 31u;
    let tbl_id = tid >> 4u;
    let b0 = vec2<u32>(select(0u, 0xffffffffu, (tid & 1u) != 0u));
    let b1 = vec2<u32>(select(0u, 0xffffffffu, (tid & 2u) != 0u));
    let b2 = vec2<u32>(select(0u, 0xffffffffu, (tid & 4u) != 0u));
    let b3 = vec2<u32>(select(0u, 0xffffffffu, (tid & 8u) != 0u));
    let total_chunks = lane_block >> 7u;
    let chunk_mask = total_chunks - 1u;
    let c_shift = (wid.x * 137u) & chunk_mask;

    for (var iter: u32 = wg_c; iter < total_chunks; iter = iter + n_wg_c) {
        let c0 = ((iter + c_shift) & chunk_mask) << 7u;
        let c = c0 + tid;
        let kr = k_rs[c];
        s_kr[tid * 4u + 0u] = kr.x;
        s_kr[tid * 4u + 1u] = kr.y;
        s_kr[tid * 4u + 2u] = kr.z;
        s_kr[tid * 4u + 3u] = kr.w;

        if (ok0) { s_v[0u   + tid] = load_vlane_f64(vl_base + 0u, n_live, lane_block, c); }
        if (ok1) { s_v[128u + tid] = load_vlane_f64(vl_base + 1u, n_live, lane_block, c); }
        if (ok2) { s_v[256u + tid] = load_vlane_f64(vl_base + 2u, n_live, lane_block, c); }
        if (ok3) { s_v[384u + tid] = load_vlane_f64(vl_base + 3u, n_live, lane_block, c); }
        workgroupBarrier();

        // Batched M4RI-4 (8 barriers/chunk instead of 32 + 10 KiB LDS -> 6 WGs/CU on RDNA 4!)
        for (var k0: u32 = 0u; k0 < 128u; k0 = k0 + 32u) {
            let elem_base = k0 + tbl_id * 4u;
            for (var u: u32 = 0u; u < 4u; u = u + 1u) {
                let vb = u * 128u + elem_base;
                s_t[u * 128u + tid] = (s_v[vb + 0u] & b0) ^ (s_v[vb + 1u] & b1)
                                    ^ (s_v[vb + 2u] & b2) ^ (s_v[vb + 3u] & b3);
            }
            workgroupBarrier();

            for (var t: u32 = 0u; t < 8u; t = t + 1u) {
                let kb = (k0 + t * 4u) * 4u + wi;
                let nib = ((s_kr[kb + 0u]  >> bm) & 1u)
                        | (((s_kr[kb + 4u]  >> bm) & 1u) << 1u)
                        | (((s_kr[kb + 8u]  >> bm) & 1u) << 2u)
                        | (((s_kr[kb + 12u] >> bm) & 1u) << 3u);
                let idx = t * 16u + nib;
                r0 ^= s_t[0u   + idx];
                r1 ^= s_t[128u + idx];
                r2 ^= s_t[256u + idx];
                r3 ^= s_t[384u + idx];
            }
            workgroupBarrier();
        }
    }

    let base_wg = wg_c * n_vlanes;
    if (ok0) { partials[(base_wg + vl_base + 0u) * n_terms + n_pts + tid] = vec4<u32>(r0, 0u, 0u); }
    if (ok1) { partials[(base_wg + vl_base + 1u) * n_terms + n_pts + tid] = vec4<u32>(r1, 0u, 0u); }
    if (ok2) { partials[(base_wg + vl_base + 2u) * n_terms + n_pts + tid] = vec4<u32>(r2, 0u, 0u); }
    if (ok3) { partials[(base_wg + vl_base + 3u) * n_terms + n_pts + tid] = vec4<u32>(r3, 0u, 0u); }
}

// Entry 2b: Tiny Round-0 Point-Claims-ONLY F64 projection (runs ONLY on `live_pairs` X F lanes when `extra0 > 0`!)
// `params.extra0` = `start_vl` (e.g. `n_live` when live lanes are precomputed, or `0` for all `n_vlanes`).
// Dispatch: `(n_vlanes - start_vl, n_wg_c, 1)` with `@workgroup_size(128)`
@compute @workgroup_size(128)
fn project_f64_pts_l0(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let vl = params.extra0 + wid.x;
    let wg_c = wid.y;
    let lane_block = params.lane_block;
    let n_live = params.n_live_lanes;
    let n_pts = params.n_pts;
    let n_terms = params.n_terms;
    let n_wg_c = params.n_wg_c;
    let n_vlanes = params.n_vlanes;

    var p0 = vec4<u32>(0u);
    var p1 = vec4<u32>(0u);
    let step = n_wg_c * 128u;
    for (var c0: u32 = wg_c * 128u; c0 < lane_block; c0 = c0 + step) {
        let c = c0 + tid;
        let v = load_vlane_f64(vl, n_live, lane_block, c);
        p0 ^= f128_mul_base(k_pt0[c], v);
        if (n_pts > 1u) {
            p1 ^= f128_mul_base(k_pt1[c], v);
        }
    }
    let s0 = reduce128_vec4(tid, p0);
    if (tid == 0u) {
        partials[(wg_c * n_vlanes + vl) * n_terms + 0u] = s0;
    }
    if (n_pts > 1u) {
        let s1 = reduce128_vec4(tid, p1);
        if (tid == 0u) {
            partials[(wg_c * n_vlanes + vl) * n_terms + 1u] = s1;
        }
    }
}

fn f64_mul_x(a: vec2<u32>) -> vec2<u32> {
    let mask = select(0u, 0x1bu, (a.y & 0x80000000u) != 0u);
    return vec2<u32>((a.x << 1u) ^ mask, (a.y << 1u) | (a.x >> 31u));
}

fn f64_shift_nib(p: vec2<u32>, k_nib: u32) -> vec2<u32> {
    let sh = k_nib * 4u;
    if (sh == 0u) {
        return p;
    }
    var q = vec4<u32>(0u);
    if (sh < 32u) {
        let rsh = 32u - sh;
        q = vec4<u32>(p.x << sh, (p.y << sh) | (p.x >> rsh), p.y >> rsh, 0u);
    } else if (sh == 32u) {
        q = vec4<u32>(0u, p.x, p.y, 0u);
    } else {
        let s = sh - 32u;
        let rs = 32u - s;
        q = vec4<u32>(0u, p.x << s, (p.y << s) | (p.x >> rs), p.y >> rs);
    }
    return reduce64(q);
}

fn f128_mul_nib_shifted(w: vec4<u32>, k_nib: u32, val: u32) -> vec4<u32> {
    let t0 = vec4<u32>(f64_shift_nib(w.xy, k_nib), f64_shift_nib(w.zw, k_nib));
    let t1 = vec4<u32>(f64_mul_x(t0.xy), f64_mul_x(t0.zw));
    let t2 = vec4<u32>(f64_mul_x(t1.xy), f64_mul_x(t1.zw));
    let t3 = vec4<u32>(f64_mul_x(t2.xy), f64_mul_x(t2.zw));
    var p = vec4<u32>(0u);
    if ((val & 1u) != 0u) { p ^= t0; }
    if ((val & 2u) != 0u) { p ^= t1; }
    if ((val & 4u) != 0u) { p ^= t2; }
    if ((val & 8u) != 0u) { p ^= t3; }
    return p;
}

fn m4ri4_base_sv(v: vec2<u32>) -> vec4<u32> {
    let x = v.x; let y = v.y;
    let lo = s_v[0u   + (x & 15u)]        ^ s_v[16u  + ((x >> 4u)  & 15u)]
           ^ s_v[32u  + ((x >> 8u)  & 15u)] ^ s_v[48u  + ((x >> 12u) & 15u)]
           ^ s_v[64u  + ((x >> 16u) & 15u)] ^ s_v[80u  + ((x >> 20u) & 15u)]
           ^ s_v[96u  + ((x >> 24u) & 15u)] ^ s_v[112u + (x >> 28u)]
           ^ s_v[128u + (y & 15u)]        ^ s_v[144u + ((y >> 4u)  & 15u)]
           ^ s_v[160u + ((y >> 8u)  & 15u)] ^ s_v[176u + ((y >> 12u) & 15u)]
           ^ s_v[192u + ((y >> 16u) & 15u)] ^ s_v[208u + ((y >> 20u) & 15u)]
           ^ s_v[224u + ((y >> 24u) & 15u)] ^ s_v[240u + (y >> 28u)];
    let hi = s_v[256u + (x & 15u)]        ^ s_v[272u + ((x >> 4u)  & 15u)]
           ^ s_v[288u + ((x >> 8u)  & 15u)] ^ s_v[304u + ((x >> 12u) & 15u)]
           ^ s_v[320u + ((x >> 16u) & 15u)] ^ s_v[336u + ((x >> 20u) & 15u)]
           ^ s_v[352u + ((x >> 24u) & 15u)] ^ s_v[368u + (x >> 28u)]
           ^ s_v[384u + (y & 15u)]        ^ s_v[400u + ((y >> 4u)  & 15u)]
           ^ s_v[416u + ((y >> 8u)  & 15u)] ^ s_v[432u + ((y >> 12u) & 15u)]
           ^ s_v[448u + ((y >> 16u) & 15u)] ^ s_v[464u + ((y >> 20u) & 15u)]
           ^ s_v[480u + ((y >> 24u) & 15u)] ^ s_v[496u + (y >> 28u)];
    return vec4<u32>(lo, hi);
}

fn m4ri4_base_st(v: vec2<u32>) -> vec4<u32> {
    let x = v.x; let y = v.y;
    let lo = s_t[0u   + (x & 15u)]        ^ s_t[16u  + ((x >> 4u)  & 15u)]
           ^ s_t[32u  + ((x >> 8u)  & 15u)] ^ s_t[48u  + ((x >> 12u) & 15u)]
           ^ s_t[64u  + ((x >> 16u) & 15u)] ^ s_t[80u  + ((x >> 20u) & 15u)]
           ^ s_t[96u  + ((x >> 24u) & 15u)] ^ s_t[112u + (x >> 28u)]
           ^ s_t[128u + (y & 15u)]        ^ s_t[144u + ((y >> 4u)  & 15u)]
           ^ s_t[160u + ((y >> 8u)  & 15u)] ^ s_t[176u + ((y >> 12u) & 15u)]
           ^ s_t[192u + ((y >> 16u) & 15u)] ^ s_t[208u + ((y >> 20u) & 15u)]
           ^ s_t[224u + ((y >> 24u) & 15u)] ^ s_t[240u + (y >> 28u)];
    let hi = s_t[256u + (x & 15u)]        ^ s_t[272u + ((x >> 4u)  & 15u)]
           ^ s_t[288u + ((x >> 8u)  & 15u)] ^ s_t[304u + ((x >> 12u) & 15u)]
           ^ s_t[320u + ((x >> 16u) & 15u)] ^ s_t[336u + ((x >> 20u) & 15u)]
           ^ s_t[352u + ((x >> 24u) & 15u)] ^ s_t[368u + (x >> 28u)]
           ^ s_t[384u + (y & 15u)]        ^ s_t[400u + ((y >> 4u)  & 15u)]
           ^ s_t[416u + ((y >> 8u)  & 15u)] ^ s_t[432u + ((y >> 12u) & 15u)]
           ^ s_t[448u + ((y >> 16u) & 15u)] ^ s_t[464u + ((y >> 20u) & 15u)]
           ^ s_t[480u + ((y >> 24u) & 15u)] ^ s_t[496u + (y >> 28u)];
    return vec4<u32>(lo, hi);
}

// Entry 3: Ultra-fast M4RI-4 fold `n_live_lanes` F64 -> `live_pairs` F128 (4 elems/thread, ZERO extra LDS!)
// Dispatch: `(ceil((lane_block + 1) / 1024), live_pairs, 1)` with `@workgroup_size(256)`
@compute @workgroup_size(256)
fn fold_f64_to_f128(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let nib = tid >> 4u;
    let val = tid & 15u;
    let pa = f128_mul_nib_shifted(params.alpha, nib, val);
    let pb = f128_mul_nib_shifted(params.beta, nib, val);
    s_v[tid] = pa.xy; s_v[256u + tid] = pa.zw;
    s_t[tid] = pb.xy; s_t[256u + tid] = pb.zw;
    workgroupBarrier();

    let m = wid.y;
    let in_len = params.lane_block;
    let out_len = in_len + 1u;
    let n_live = params.n_live_lanes;
    let l0 = 2u * m;
    let l1 = l0 + 1u;
    let c_base = wid.x * 1024u + tid;

    for (var s: u32 = 0u; s < 4u; s = s + 1u) {
        let c = c_base + s * 256u;
        if (c < out_len) {
            let fv = select(vec2<u32>(0u), lanes_f64[l0 * in_len + c], c < in_len);
            let gv = select(vec2<u32>(0u), lanes_f64[l1 * in_len + c], (l1 < n_live) && (c < in_len));
            let xfv = xmul_at_f64(l0 * in_len, in_len, c);
            lanes_out[m * params.lane_stride + c] =
                vec4<u32>(gv.x, gv.y, 0u, 0u) ^ m4ri4_base_sv(fv) ^ m4ri4_base_st(xfv);
        }
    }
}

// Entry 4a: Ultra-Fast Batched-M4RI-4 2-lane RS-ONLY projection of `X F` (F128) for Rounds `1..initial_k` (10 KiB LDS!)
// Dispatch: `(ceil(pairs_live / 2), n_wg_c, 1)` with `@workgroup_size(128)`
@compute @workgroup_size(128)
fn project_xf_f128(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let m_base = wid.x * 2u;
    let wg_c = wid.y;
    let lane_block = params.lane_block;
    let lane_stride = params.lane_stride;
    let cur_len = params.cur_len;
    let n_pts = params.n_pts;
    let n_terms = params.n_terms;
    let n_wg_c = params.n_wg_c;
    let pairs_live = params.n_vlanes;

    let ok0 = (m_base + 0u) < pairs_live;
    let ok1 = (m_base + 1u) < pairs_live;
    let bl0 = (2u * (m_base + 0u)) * lane_stride;
    let bl1 = (2u * (m_base + 1u)) * lane_stride;

    var r0l = vec2<u32>(0u); var r0h = vec2<u32>(0u);
    var r1l = vec2<u32>(0u); var r1h = vec2<u32>(0u);

    let wi = tid >> 5u;
    let bm = tid & 31u;
    let tbl_id = tid >> 4u;
    let b0 = vec2<u32>(select(0u, 0xffffffffu, (tid & 1u) != 0u));
    let b1 = vec2<u32>(select(0u, 0xffffffffu, (tid & 2u) != 0u));
    let b2 = vec2<u32>(select(0u, 0xffffffffu, (tid & 4u) != 0u));
    let b3 = vec2<u32>(select(0u, 0xffffffffu, (tid & 8u) != 0u));
    let total_chunks = lane_block >> 7u;
    let chunk_mask = total_chunks - 1u;
    let c_shift = (wid.x * 137u) & chunk_mask;

    for (var iter: u32 = wg_c; iter < total_chunks; iter = iter + n_wg_c) {
        let c0 = ((iter + c_shift) & chunk_mask) << 7u;
        let c = c0 + tid;
        let kr = k_rs[c];
        s_kr[tid * 4u + 0u] = kr.x;
        s_kr[tid * 4u + 1u] = kr.y;
        s_kr[tid * 4u + 2u] = kr.z;
        s_kr[tid * 4u + 3u] = kr.w;

        if (ok0) {
            let v = xmul_at_f128(bl0, cur_len, c);
            s_v[0u   + tid] = v.xy;
            s_v[128u + tid] = v.zw;
        }
        if (ok1) {
            let v = xmul_at_f128(bl1, cur_len, c);
            s_v[256u + tid] = v.xy;
            s_v[384u + tid] = v.zw;
        }
        workgroupBarrier();

        for (var k0: u32 = 0u; k0 < 128u; k0 = k0 + 32u) {
            let elem_base = k0 + tbl_id * 4u;
            for (var u: u32 = 0u; u < 4u; u = u + 1u) {
                let vb = u * 128u + elem_base;
                s_t[u * 128u + tid] = (s_v[vb + 0u] & b0) ^ (s_v[vb + 1u] & b1)
                                    ^ (s_v[vb + 2u] & b2) ^ (s_v[vb + 3u] & b3);
            }
            workgroupBarrier();

            for (var t: u32 = 0u; t < 8u; t = t + 1u) {
                let kb = (k0 + t * 4u) * 4u + wi;
                let nib = ((s_kr[kb + 0u]  >> bm) & 1u)
                        | (((s_kr[kb + 4u]  >> bm) & 1u) << 1u)
                        | (((s_kr[kb + 8u]  >> bm) & 1u) << 2u)
                        | (((s_kr[kb + 12u] >> bm) & 1u) << 3u);
                let idx = t * 16u + nib;
                r0l ^= s_t[0u   + idx];
                r0h ^= s_t[128u + idx];
                r1l ^= s_t[256u + idx];
                r1h ^= s_t[384u + idx];
            }
            workgroupBarrier();
        }
    }

    let base_wg = wg_c * pairs_live;
    if (ok0) { partials[(base_wg + m_base + 0u) * n_terms + n_pts + tid] = vec4<u32>(r0l, r0h); }
    if (ok1) { partials[(base_wg + m_base + 1u) * n_terms + n_pts + tid] = vec4<u32>(r1l, r1h); }
}

// Entry 4b: Tiny Rounds `1..initial_k` Point-Claims-ONLY F128 projection!
// Dispatch: `(pairs_live, n_wg_c, 1)` with `@workgroup_size(128)`
@compute @workgroup_size(128)
fn project_xf_pts_f128(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let m = wid.x;
    let wg_c = wid.y;
    let lane_block = params.lane_block;
    let lane_stride = params.lane_stride;
    let cur_len = params.cur_len;
    let n_pts = params.n_pts;
    let n_terms = params.n_terms;
    let n_wg_c = params.n_wg_c;
    let pairs_live = params.n_vlanes;
    let base_l = (2u * m) * lane_stride;

    var p0 = Unred128(vec4<u32>(0u), vec4<u32>(0u));
    var p1 = Unred128(vec4<u32>(0u), vec4<u32>(0u));
    let step = n_wg_c * 128u;
    for (var c0: u32 = wg_c * 128u; c0 < lane_block; c0 = c0 + step) {
        let c = c0 + tid;
        let v = xmul_at_f128(base_l, cur_len, c);
        p0 = f128_mul_add_unred(p0, k_pt0[c], v);
        if (n_pts > 1u) {
            p1 = f128_mul_add_unred(p1, k_pt1[c], v);
        }
    }
    let s0 = reduce128_vec4(tid, finish_unred(p0));
    if (tid == 0u) {
        partials[(wg_c * pairs_live + m) * n_terms + 0u] = s0;
    }
    if (n_pts > 1u) {
        let s1 = reduce128_vec4(tid, finish_unred(p1));
        if (tid == 0u) {
            partials[(wg_c * pairs_live + m) * n_terms + 1u] = s1;
        }
    }
}

// Entry 5: Ultra-fast M4RI-4 ping-pong fold `cur_live` F128 -> `pairs_live` F128 (4 elems/thread, ZERO extra LDS!)
// Uses `s_v` (`w`) + `s_t` (`w * u`) = 8 KiB for `alpha`, then `beta`!
// Dispatch: `(ceil((cur_len + 1) / 1024), pairs_live, 1)` with `@workgroup_size(256)`
@compute @workgroup_size(256)
fn fold_f128(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let nib = tid >> 4u;
    let val = tid & 15u;

    let a_w = params.alpha;
    let a_u = vec4<u32>(a_w.zw, a_w.xy ^ f64_mul_x(a_w.zw));
    let p_al = f128_mul_nib_shifted(a_w, nib, val);
    let p_ah = f128_mul_nib_shifted(a_u, nib, val);
    s_v[tid] = p_al.xy; s_v[256u + tid] = p_al.zw;
    s_t[tid] = p_ah.xy; s_t[256u + tid] = p_ah.zw;
    workgroupBarrier();

    let m = wid.y;
    let cur_len = params.cur_len;
    let out_len = cur_len + 1u;
    let n_live = params.n_live_lanes;
    let stride = params.lane_stride;
    let l0 = 2u * m;
    let l1 = l0 + 1u;
    let c_base = wid.x * 1024u + tid;

    var acc0 = vec4<u32>(0u); var acc1 = vec4<u32>(0u);
    var acc2 = vec4<u32>(0u); var acc3 = vec4<u32>(0u);
    if (c_base + 0u < out_len) {
        let c = c_base + 0u;
        let fv = select(vec4<u32>(0u), lanes_in[l0 * stride + c], c < cur_len);
        let gv = select(vec4<u32>(0u), lanes_in[l1 * stride + c], (l1 < n_live) && (c < cur_len));
        acc0 = gv ^ m4ri4_base_sv(fv.xy) ^ m4ri4_base_st(fv.zw);
    }
    if (c_base + 256u < out_len) {
        let c = c_base + 256u;
        let fv = select(vec4<u32>(0u), lanes_in[l0 * stride + c], c < cur_len);
        let gv = select(vec4<u32>(0u), lanes_in[l1 * stride + c], (l1 < n_live) && (c < cur_len));
        acc1 = gv ^ m4ri4_base_sv(fv.xy) ^ m4ri4_base_st(fv.zw);
    }
    if (c_base + 512u < out_len) {
        let c = c_base + 512u;
        let fv = select(vec4<u32>(0u), lanes_in[l0 * stride + c], c < cur_len);
        let gv = select(vec4<u32>(0u), lanes_in[l1 * stride + c], (l1 < n_live) && (c < cur_len));
        acc2 = gv ^ m4ri4_base_sv(fv.xy) ^ m4ri4_base_st(fv.zw);
    }
    if (c_base + 768u < out_len) {
        let c = c_base + 768u;
        let fv = select(vec4<u32>(0u), lanes_in[l0 * stride + c], c < cur_len);
        let gv = select(vec4<u32>(0u), lanes_in[l1 * stride + c], (l1 < n_live) && (c < cur_len));
        acc3 = gv ^ m4ri4_base_sv(fv.xy) ^ m4ri4_base_st(fv.zw);
    }
    workgroupBarrier();

    let b_w = params.beta;
    let b_u = vec4<u32>(b_w.zw, b_w.xy ^ f64_mul_x(b_w.zw));
    let p_bl = f128_mul_nib_shifted(b_w, nib, val);
    let p_bh = f128_mul_nib_shifted(b_u, nib, val);
    s_v[tid] = p_bl.xy; s_v[256u + tid] = p_bl.zw;
    s_t[tid] = p_bh.xy; s_t[256u + tid] = p_bh.zw;
    workgroupBarrier();

    if (c_base + 0u < out_len) {
        let c = c_base + 0u;
        let xfv = xmul_at_f128(l0 * stride, cur_len, c);
        lanes_out[m * stride + c] = acc0 ^ m4ri4_base_sv(xfv.xy) ^ m4ri4_base_st(xfv.zw);
    }
    if (c_base + 256u < out_len) {
        let c = c_base + 256u;
        let xfv = xmul_at_f128(l0 * stride, cur_len, c);
        lanes_out[m * stride + c] = acc1 ^ m4ri4_base_sv(xfv.xy) ^ m4ri4_base_st(xfv.zw);
    }
    if (c_base + 512u < out_len) {
        let c = c_base + 512u;
        let xfv = xmul_at_f128(l0 * stride, cur_len, c);
        lanes_out[m * stride + c] = acc2 ^ m4ri4_base_sv(xfv.xy) ^ m4ri4_base_st(xfv.zw);
    }
    if (c_base + 768u < out_len) {
        let c = c_base + 768u;
        let xfv = xmul_at_f128(l0 * stride, cur_len, c);
        lanes_out[m * stride + c] = acc3 ^ m4ri4_base_sv(xfv.xy) ^ m4ri4_base_st(xfv.zw);
    }
}

// Entry 6: Reduce `n_wg_c` partials -> `n_vlanes * n_terms` F128s (`<= 156 KiB` readback!)
// Dispatch: `(ceil(n_vlanes * n_terms / 256), 1, 1)` with `@workgroup_size(256)`
@compute @workgroup_size(256)
fn reduce_proj(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let idx = wid.x * 256u + lid.x;
    let total = params.n_vlanes * params.n_terms;
    let n_wg_c = params.n_wg_c;
    if (idx < total) {
        var acc = vec4<u32>(0u);
        for (var w: u32 = 0u; w < n_wg_c; w = w + 1u) {
            acc ^= partials[w * total + idx];
        }
        final_out[idx] = acc;
    }
}

// Entry 7: Lift surviving weight row `a_rows[0]` onto `lanes_out[0..lane_block]` via 64 KiB M4RI-8 LUT in `lanes_in`!
// `params.alpha` = `a0[0]`, `params.beta` = `a0[1]` (if `n_pts > 1`), `lanes_in` = 16 * 256 F128 M4RI-8 LUT for `a0[n_pts..n_pts+128]`.
// Dispatch: `(ceil(lane_block / 256), 1, 1)` with `@workgroup_size(256)`
@compute @workgroup_size(256)
fn lift_w_l0(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let c = wid.x * 256u + lid.x;
    if (c >= params.lane_block) {
        return;
    }
    var acc = f128_mul(params.alpha, k_pt0[c]);
    if (params.n_pts > 1u) {
        acc ^= f128_mul(params.beta, k_pt1[c]);
    }
    let kr = k_rs[c];
    acc ^= lanes_in[0u  * 256u + (kr.x & 255u)];
    acc ^= lanes_in[1u  * 256u + ((kr.x >> 8u) & 255u)];
    acc ^= lanes_in[2u  * 256u + ((kr.x >> 16u) & 255u)];
    acc ^= lanes_in[3u  * 256u + (kr.x >> 24u)];
    acc ^= lanes_in[4u  * 256u + (kr.y & 255u)];
    acc ^= lanes_in[5u  * 256u + ((kr.y >> 8u) & 255u)];
    acc ^= lanes_in[6u  * 256u + ((kr.y >> 16u) & 255u)];
    acc ^= lanes_in[7u  * 256u + (kr.y >> 24u)];
    acc ^= lanes_in[8u  * 256u + (kr.z & 255u)];
    acc ^= lanes_in[9u  * 256u + ((kr.z >> 8u) & 255u)];
    acc ^= lanes_in[10u * 256u + ((kr.z >> 16u) & 255u)];
    acc ^= lanes_in[11u * 256u + (kr.z >> 24u)];
    acc ^= lanes_in[12u * 256u + (kr.w & 255u)];
    acc ^= lanes_in[13u * 256u + ((kr.w >> 8u) & 255u)];
    acc ^= lanes_in[14u * 256u + ((kr.w >> 16u) & 255u)];
    acc ^= lanes_in[15u * 256u + (kr.w >> 24u)];
    lanes_out[c] = acc;
}

// ===========================================================================
// GPU Level-0 OOD Dot, Glue, and Level-1 Dense Affine Fold (eliminates 172 ms CPU stall!)
// ===========================================================================

fn xmul_dense_f128(n_cols: u32, stride: u32, c: u32, col_off: u32) -> vec4<u32> {
    if (c == 0u) {
        return vec4<u32>(0u);
    }
    let a = select(vec4<u32>(0u), lanes_in[(c - 1u) * stride + col_off], (c - 1u) < n_cols);
    if ((c & 1u) == 1u) {
        let b = select(vec4<u32>(0u), lanes_in[c * stride + col_off], c < n_cols);
        return a ^ b;
    } else {
        let tz = countTrailingZeros(c);
        let far = c + (1u << tz) - 1u;
        let b = select(vec4<u32>(0u), lanes_in[far * stride + col_off], far < n_cols);
        return f128_mul_base(a ^ b, xmul_a[tz]);
    }
}

// Entry 8: `dot(lanes_in[0..lane_block], k_pt0[0..lane_block])` -> `partials[0..n_wg_c]`.
// Dispatch: `(n_wg_c, 1, 1)` with `@workgroup_size(128)`
@compute @workgroup_size(128)
fn dot_f128(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let n = params.lane_block;
    let step = params.n_wg_c * 128u;
    var acc = vec4<u32>(0u);
    for (var idx: u32 = wid.x * 128u + tid; idx < n; idx = idx + step) {
        acc ^= f128_mul(lanes_in[idx], k_pt0[idx]);
    }
    let s = reduce128_vec4(tid, acc);
    if (tid == 0u) {
        partials[wid.x] = s;
    }
}

// Entry 9: `lanes_out[c] ^= alpha * k_pt0[c] ^ beta * k_pt1[c]` (`glue` directly in VRAM!).
// Dispatch: `(ceil(lane_block / 256), 1, 1)` with `@workgroup_size(256)`
@compute @workgroup_size(256)
fn glue_w(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let c = wid.x * 256u + lid.x;
    if (c < params.lane_block) {
        lanes_out[c] ^= f128_mul(params.alpha, k_pt0[c]) ^ f128_mul(params.beta, k_pt1[c]);
    }
}

// Entry 10: Dense::table in VRAM! `lanes_in` = `f`, `k_pt0` = `w`, `partials` = `n_wg * 4` F128s.
// `params.cur_len` = `n_cols`, `params.extra0` = `stride`, `params.extra1` = `low`, `params.extra2` = `log_pairs`.
// Dispatch: `(n_wg_c, 1, 1)` with `@workgroup_size(128)`
@compute @workgroup_size(128)
fn dense_table(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let n_cols = params.cur_len;
    let stride = params.extra0;
    let low = params.extra1;
    let log_pairs = params.extra2;
    let pairs = stride >> 1u;
    let pair_mask = pairs - 1u;
    let total = low * pairs;
    let step = params.n_wg_c * 128u;

    var a0 = Unred128(vec4<u32>(0u), vec4<u32>(0u));
    var a1 = Unred128(vec4<u32>(0u), vec4<u32>(0u));
    var a2 = Unred128(vec4<u32>(0u), vec4<u32>(0u));
    var a3 = Unred128(vec4<u32>(0u), vec4<u32>(0u));

    for (var idx: u32 = wid.x * 128u + tid; idx < total; idx = idx + step) {
        let c = idx >> log_pairs;
        let m = idx & pair_mask;
        let base = c * stride + (m << 1u);
        let w0 = k_pt0[base];
        let w1 = k_pt0[base + 1u];
        let fv = lanes_in[base];
        let gv = lanes_in[base + 1u];
        let xfv = xmul_dense_f128(n_cols, stride, c, m << 1u);
        a0 = f128_mul_add_unred(a0, w0, gv);
        a1 = f128_mul_add_unred(a1, w0 ^ w1, fv);
        a2 = f128_mul_add_unred(a2, w0, xfv);
        a3 = f128_mul_add_unred(a3, w1, xfv);
    }

    let s0 = reduce128_vec4(tid, finish_unred(a0));
    let s1 = reduce128_vec4(tid, finish_unred(a1));
    let s2 = reduce128_vec4(tid, finish_unred(a2));
    let s3 = reduce128_vec4(tid, finish_unred(a3));
    if (tid == 0u) {
        let ob = wid.x * 4u;
        partials[ob + 0u] = s0;
        partials[ob + 1u] = s1;
        partials[ob + 2u] = s2;
        partials[ob + 3u] = s3;
    }
}

// Entry 11: Dense::fold in VRAM! Folds BOTH `f` (`lanes_in -> lanes_out`) AND `w` (`k_pt0 -> final_out`)!
// Dispatch: `(ceil((n_cols + 1) * pairs / 256), 1, 1)` with `@workgroup_size(256)`
@compute @workgroup_size(256)
fn dense_fold(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let idx = wid.x * 256u + lid.x;
    let n_cols = params.cur_len;
    let stride = params.extra0;
    let low = params.extra1;
    let log_pairs = params.extra2;
    let pairs = stride >> 1u;
    let pair_mask = pairs - 1u;
    let total_f = (n_cols + 1u) * pairs;
    if (idx >= total_f) {
        return;
    }
    let c = idx >> log_pairs;
    let m = idx & pair_mask;
    let xfv = xmul_dense_f128(n_cols, stride, c, m << 1u);
    if (c == n_cols) {
        lanes_out[idx] = f128_mul(params.beta, xfv);
    } else {
        let base = c * stride + (m << 1u);
        lanes_out[idx] = lanes_in[base + 1u] ^ f128_mul(params.alpha, lanes_in[base]) ^ f128_mul(params.beta, xfv);
        if (c < low) {
            let w0 = k_pt0[base];
            let w1 = k_pt0[base + 1u];
            final_out[idx] = w0 ^ f128_mul(params.alpha, w0 ^ w1);
        }
    }
}
