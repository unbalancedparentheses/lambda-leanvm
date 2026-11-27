// Portable WebGPU (WGSL) Lin-Chung-Han Binary Additive NTT over `K = GF(2^64)`.
//
// Bit-exact with `prototypes/keccak-warp-v1/src/ntt.rs` and `warp.rs::commit_witness_only`:
//   1. `ntt_transpose_pad`: 16x16 bank-conflict-free LDS coalesced transpose of
//      `witness[lane * msg_len + r]` -> `cw[r * 64 + lane]` + zero-pad `r in msg_len..block_len`.
//   2. `ntt_stage`: 16-lane x 128-row (16 KiB LDS) 100%-coalesced 128B cacheline forward
//      additive NTT (`D <= 7`) using 9-mul mod-3 `clmul16 -> clmul64` (1-cycle `v_mul_u32_u24`).

struct PadParams {
    msg_len: u32,
    block_len: u32,
    lanes: u32,     // 64
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> p_params: PadParams;
@group(0) @binding(1) var<storage, read> witness_in: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> cw_init: array<vec2<u32>>;

// Bank-conflict-free 16x17 LDS transpose tile (2.1 KiB)
var<workgroup> tr_lo: array<u32, 272>;
var<workgroup> tr_hi: array<u32, 272>;

@compute @workgroup_size(256)
fn ntt_transpose_pad(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let tid = lid.x;
    let tx = tid & 15u;
    let ty = tid >> 4u;
    let lane_tile = wid.x * 16u;
    let r_tile = (wid.z * nwg.y + wid.y) * 16u;
    let lanes = p_params.lanes;
    let msg_len = p_params.msg_len;
    let block_len = p_params.block_len;

    if (r_tile >= msg_len) {
        let dst_r = r_tile + ty;
        let dst_l = lane_tile + tx;
        if (dst_r < block_len && dst_l < lanes) {
            cw_init[dst_r * lanes + dst_l] = vec2<u32>(0u, 0u);
        }
        return;
    }

    let src_l = lane_tile + ty;
    let src_r = r_tile + tx;
    var v = vec2<u32>(0u, 0u);
    if (src_l < lanes && src_r < msg_len) {
        v = witness_in[src_l * msg_len + src_r];
    }
    tr_lo[ty * 17u + tx] = v.x;
    tr_hi[ty * 17u + tx] = v.y;
    workgroupBarrier();

    let dst_r = r_tile + ty;
    let dst_l = lane_tile + tx;
    if (dst_r < block_len && dst_l < lanes) {
        let s = tx * 17u + ty;
        cw_init[dst_r * lanes + dst_l] = vec2<u32>(tr_lo[s], tr_hi[s]);
    }
}

struct NttParams {
    log_n: u32,
    level_hi: u32,   // highest level in this tile (e.g. log_n - 1)
    d_layers: u32,   // 1..=7
    lanes: u32,      // 64
    n_groups: u32,   // 1 << (log_n - d_layers)
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> n_params: NttParams;
@group(0) @binding(1) var<storage, read> tw_tables: array<vec2<u32>>; // max_log_n * 768
@group(0) @binding(2) var<storage, read_write> cw: array<vec2<u32>>;

// 16.5 KiB LDS: 128 rows x 16 lanes x 2 u32 (100% coalesced 128B cacheline!) + 64 twiddles
var<workgroup> s_lo: array<u32, 2048>;
var<workgroup> s_hi: array<u32, 2048>;
var<workgroup> s_tw_lo: array<u32, 64>;
var<workgroup> s_tw_hi: array<u32, 64>;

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

fn k_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let p = clmul64(a, b);
    let spill = (p.w >> 31u) ^ (p.w >> 29u) ^ (p.w >> 28u);
    let vl = p.z ^ spill;
    let vh = p.w;
    let rl = p.x ^ vl ^ (vl << 1u) ^ (vl << 3u) ^ (vl << 4u);
    let rh = p.y ^ vh ^ ((vh << 1u) | (vl >> 31u)) ^ ((vh << 3u) | (vl >> 29u)) ^ ((vh << 4u) | (vl >> 28u));
    return vec2<u32>(rl, rh);
}

fn get_twiddle(level: u32, blk: u32) -> vec2<u32> {
    let base = level * 768u;
    return tw_tables[base + (blk & 255u)]
         ^ tw_tables[base + 256u + ((blk >> 8u) & 255u)]
         ^ tw_tables[base + 512u + ((blk >> 16u) & 255u)];
}

fn prefetch_twiddles(tid: u32, level: u32, d: u32, wg_grp_base: u32, g_per_wg: u32, n_groups: u32, low_bits: u32) {
    let n_tw = g_per_wg << d;
    if (tid < n_tw) {
        let sub_g = tid >> d;
        let sub_blk = tid & ((1u << d) - 1u);
        let grp = wg_grp_base + sub_g;
        if (grp < n_groups) {
            let top = grp >> low_bits;
            let tw = get_twiddle(level, (top << d) | sub_blk);
            s_tw_lo[tid] = tw.x;
            s_tw_hi[tid] = tw.y;
        }
    }
}

fn ntt_bfly(pg: u32, d: u32, d_layers: u32, d_m1: u32, pair_mask: u32, shift_half: u32, half: u32, half_mask: u32, wg_grp_base: u32, n_groups: u32, lane: u32, lane_ok: bool) {
    let sg = pg >> d_m1;
    if (wg_grp_base + sg < n_groups && lane_ok) {
        let pl = pg & pair_mask;
        let sb = pl >> shift_half;
        let tw = vec2<u32>(s_tw_lo[(sg << d) | sb], s_tw_hi[(sg << d) | sb]);
        let m = (sb << (d_layers - d)) | (pl & half_mask);
        let r0 = (sg << d_layers) | m;
        let r1 = r0 | half;
        let i0 = (r0 << 4u) | lane;
        let i1 = (r1 << 4u) | lane;
        let u = vec2<u32>(s_lo[i0], s_hi[i0]);
        let v = vec2<u32>(s_lo[i1], s_hi[i1]);
        var t = u;
        if ((tw.x | tw.y) != 0u) {
            t = u ^ k_mul(v, tw);
        }
        s_lo[i0] = t.x; s_hi[i0] = t.y;
        s_lo[i1] = t.x ^ v.x; s_hi[i1] = t.y ^ v.y;
    }
}

@compute @workgroup_size(256)
fn ntt_stage(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let tid = lid.x;
    let level_hi = n_params.level_hi;
    let d_layers = n_params.d_layers;
    let lanes = n_params.lanes;
    let n_groups = n_params.n_groups;

    let tile_rows = 1u << d_layers;
    let g_per_wg = 128u >> d_layers;
    let d_m1 = d_layers - 1u;
    let pair_mask = (1u << d_m1) - 1u;
    let low_bits = level_hi + 1u - d_layers;
    let low_mask = (1u << low_bits) - 1u;
    let l_base = wid.y * 16u;
    let wg_grp_base = (wid.z * nwg.x + wid.x) * g_per_wg;

    let lane = tid & 15u;
    let p_in_wg = tid >> 4u; // 0..15
    let dst_lane = l_base + lane;
    let lane_ok = dst_lane < lanes;

    for (var s: u32 = 0u; s < 8u; s = s + 1u) {
        let local_row = s * 16u + p_in_wg;
        let sub_g = local_row >> d_layers;
        let mid = local_row & (tile_rows - 1u);
        let grp = wg_grp_base + sub_g;
        if (grp < n_groups && lane_ok) {
            let top = grp >> low_bits;
            let bot = grp & low_mask;
            let pos = (top << (low_bits + d_layers)) | (mid << low_bits) | bot;
            let v = cw[pos * lanes + dst_lane];
            s_lo[(local_row << 4u) | lane] = v.x;
            s_hi[(local_row << 4u) | lane] = v.y;
        }
    }
    prefetch_twiddles(tid, level_hi, 0u, wg_grp_base, g_per_wg, n_groups, low_bits);
    workgroupBarrier();

    for (var d: u32 = 0u; d < d_layers; d = d + 1u) {
        let shift_half = d_m1 - d;
        let half = 1u << shift_half;
        let half_mask = half - 1u;

        ntt_bfly(p_in_wg,       d, d_layers, d_m1, pair_mask, shift_half, half, half_mask, wg_grp_base, n_groups, lane, lane_ok);
        ntt_bfly(16u + p_in_wg, d, d_layers, d_m1, pair_mask, shift_half, half, half_mask, wg_grp_base, n_groups, lane, lane_ok);
        ntt_bfly(32u + p_in_wg, d, d_layers, d_m1, pair_mask, shift_half, half, half_mask, wg_grp_base, n_groups, lane, lane_ok);
        ntt_bfly(48u + p_in_wg, d, d_layers, d_m1, pair_mask, shift_half, half, half_mask, wg_grp_base, n_groups, lane, lane_ok);

        workgroupBarrier();
        if (d + 1u < d_layers) {
            prefetch_twiddles(tid, level_hi - d - 1u, d + 1u, wg_grp_base, g_per_wg, n_groups, low_bits);
            workgroupBarrier();
        }
    }

    for (var s: u32 = 0u; s < 8u; s = s + 1u) {
        let local_row = s * 16u + p_in_wg;
        let sub_g = local_row >> d_layers;
        let mid = local_row & (tile_rows - 1u);
        let grp = wg_grp_base + sub_g;
        if (grp < n_groups && lane_ok) {
            let top = grp >> low_bits;
            let bot = grp & low_mask;
            let pos = (top << (low_bits + d_layers)) | (mid << low_bits) | bot;
            let idx = (local_row << 4u) | lane;
            cw[pos * lanes + dst_lane] = vec2<u32>(s_lo[idx], s_hi[idx]);
        }
    }
}
