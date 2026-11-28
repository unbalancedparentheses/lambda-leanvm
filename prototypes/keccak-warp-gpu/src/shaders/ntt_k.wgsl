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
    coset_idx: u32,  // 0 for full NTT or cw_lo; 1 for cw_hi (Rate-1/2 2-half split!)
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
            let local_blk = (top << d) | sub_blk;
            let blk_shift = n_params.log_n - 1u - level;
            let global_blk = (n_params.coset_idx << blk_shift) | local_blk;
            let tw = get_twiddle(level, global_blk);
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

// =============================================================================
// Ultra-Fast 32-Lane Coalesced `D <= 5` `M4RI-4` NTT Stage (`ntt_stage_w32`):
//   - 32 rows x 32 lanes = 1,024 K-elems (`8 KiB` + `1 KiB` tw + `4 KiB` M4RI-4 = `13.0 KiB` LDS -> 4 WGs/CU!)
//   - Every Wave32 loads/stores 32 contiguous K-elems = 256-byte coalesced VRAM bursts!
//   - `n_tw <= 8` (`d = 0, 1, 2, 3`, 80% of all layers!) run on 16-lookup `M4RI-4` LDS tables (0 `clmul64`s!)
// =============================================================================

var<workgroup> s32_lo: array<u32, 1024>;
var<workgroup> s32_hi: array<u32, 1024>;
var<workgroup> s32_tw_lo: array<u32, 128>;
var<workgroup> s32_tw_hi: array<u32, 128>;
var<workgroup> s32_m4: array<vec2<u32>, 512>;

fn k_mul_x(a: vec2<u32>) -> vec2<u32> {
    let mask = select(0u, 0x1bu, (a.y & 0x80000000u) != 0u);
    return vec2<u32>((a.x << 1u) ^ mask, (a.y << 1u) | (a.x >> 31u));
}

fn k_mul_nib_shifted(tw: vec2<u32>, nib: u32, val: u32) -> vec2<u32> {
    let t1 = k_mul_x(tw);
    let t2 = k_mul_x(t1);
    let t3 = k_mul_x(t2);
    var p = vec2<u32>(0u, 0u);
    if ((val & 1u) != 0u) { p ^= tw; }
    if ((val & 2u) != 0u) { p ^= t1; }
    if ((val & 4u) != 0u) { p ^= t2; }
    if ((val & 8u) != 0u) { p ^= t3; }
    let sh = nib * 4u;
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
    let spill = (q.w >> 31u) ^ (q.w >> 29u) ^ (q.w >> 28u);
    let vl = q.z ^ spill;
    let vh = q.w;
    let rl = q.x ^ vl ^ (vl << 1u) ^ (vl << 3u) ^ (vl << 4u);
    let rh = q.y ^ vh ^ ((vh << 1u) | (vl >> 31u)) ^ ((vh << 3u) | (vl >> 29u)) ^ ((vh << 4u) | (vl >> 28u));
    return vec2<u32>(rl, rh);
}

fn m4ri4_mul32(tab_off: u32, w: vec2<u32>) -> vec2<u32> {
    let a = w.x;
    let b = w.y;
    return s32_m4[tab_off + 0u   + (a & 15u)]
         ^ s32_m4[tab_off + 16u  + ((a >> 4u)  & 15u)]
         ^ s32_m4[tab_off + 32u  + ((a >> 8u)  & 15u)]
         ^ s32_m4[tab_off + 48u  + ((a >> 12u) & 15u)]
         ^ s32_m4[tab_off + 64u  + ((a >> 16u) & 15u)]
         ^ s32_m4[tab_off + 80u  + ((a >> 20u) & 15u)]
         ^ s32_m4[tab_off + 96u  + ((a >> 24u) & 15u)]
         ^ s32_m4[tab_off + 112u + (a >> 28u)]
         ^ s32_m4[tab_off + 128u + (b & 15u)]
         ^ s32_m4[tab_off + 144u + ((b >> 4u)  & 15u)]
         ^ s32_m4[tab_off + 160u + ((b >> 8u)  & 15u)]
         ^ s32_m4[tab_off + 176u + ((b >> 12u) & 15u)]
         ^ s32_m4[tab_off + 192u + ((b >> 16u) & 15u)]
         ^ s32_m4[tab_off + 208u + ((b >> 20u) & 15u)]
         ^ s32_m4[tab_off + 224u + ((b >> 24u) & 15u)]
         ^ s32_m4[tab_off + 240u + (b >> 28u)];
}

fn prefetch_twiddles_w32(buf_off: u32, tid: u32, level: u32, d: u32, wg_grp_base: u32, g_per_wg: u32, n_groups: u32, low_bits: u32) {
    let n_tw = g_per_wg << d;
    if (tid < n_tw) {
        let sub_g = tid >> d;
        let sub_blk = tid & ((1u << d) - 1u);
        let grp = wg_grp_base + sub_g;
        if (grp < n_groups) {
            let top = grp >> low_bits;
            let local_blk = (top << d) | sub_blk;
            let blk_shift = n_params.log_n - 1u - level;
            let global_blk = (n_params.coset_idx << blk_shift) | local_blk;
            let tw = get_twiddle(level, global_blk);
            s32_tw_lo[buf_off + tid] = tw.x;
            s32_tw_hi[buf_off + tid] = tw.y;
        }
    }
}

@compute @workgroup_size(256)
fn ntt_stage_w32(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let tid = lid.x;
    let level_hi = n_params.level_hi;
    let d_layers = n_params.d_layers; // 1..=5
    let lanes = n_params.lanes;
    let n_groups = n_params.n_groups;

    let tile_rows = 1u << d_layers;
    let g_per_wg = 32u >> d_layers;
    let d_m1 = d_layers - 1u;
    let pair_mask = (1u << d_m1) - 1u;
    let low_bits = level_hi + 1u - d_layers;
    let low_mask = (1u << low_bits) - 1u;
    let l_base = wid.y * 32u;
    let wg_grp_base = (wid.z * nwg.x + wid.x) * g_per_wg;

    let lane = tid & 31u;
    let p_in_wg = tid >> 5u; // 0..7
    let dst_lane = l_base + lane;
    let lane_ok = dst_lane < lanes;

    for (var s: u32 = 0u; s < 4u; s = s + 1u) {
        let local_row = s * 8u + p_in_wg;
        let sub_g = local_row >> d_layers;
        let mid = local_row & (tile_rows - 1u);
        let grp = wg_grp_base + sub_g;
        if (grp < n_groups && lane_ok) {
            let top = grp >> low_bits;
            let bot = grp & low_mask;
            let pos = (top << (low_bits + d_layers)) | (mid << low_bits) | bot;
            let v = cw[pos * lanes + dst_lane];
            s32_lo[(local_row << 5u) | lane] = v.x;
            s32_hi[(local_row << 5u) | lane] = v.y;
        }
    }
    prefetch_twiddles_w32(0u, tid, level_hi, 0u, wg_grp_base, g_per_wg, n_groups, low_bits);
    workgroupBarrier();

    let nib = tid >> 4u;
    let val = tid & 15u;

    for (var d: u32 = 0u; d < d_layers; d = d + 1u) {
        let cur_tw_off = (d & 1u) * 64u;
        let nxt_tw_off = ((d + 1u) & 1u) * 64u;
        let shift_half = d_m1 - d;
        let half = 1u << shift_half;
        let half_mask = half - 1u;
        let n_tw = g_per_wg << d;

        let pg0 = p_in_wg;
        let pg1 = 8u + p_in_wg;

        let sg0 = pg0 >> d_m1;
        let pl0 = pg0 & pair_mask;
        let sb0 = pl0 >> shift_half;
        let idx0 = (sg0 << d) | sb0;

        let sg1 = pg1 >> d_m1;
        let pl1 = pg1 & pair_mask;
        let sb1 = pl1 >> shift_half;
        let idx1 = (sg1 << d) | sb1;

        if (d + 1u < d_layers) {
            prefetch_twiddles_w32(nxt_tw_off, tid, level_hi - d - 1u, d + 1u, wg_grp_base, g_per_wg, n_groups, low_bits);
        }

        let ok0 = (wg_grp_base + sg0 < n_groups) && lane_ok;
        let ok1 = (wg_grp_base + sg1 < n_groups) && lane_ok;
        let m0_0 = (sb0 << (d_layers - d)) | (pl0 & half_mask);
        let r0_0 = (sg0 << d_layers) | m0_0;
        let i0_0 = (r0_0 << 5u) | lane;
        let i1_0 = ((r0_0 | half) << 5u) | lane;

        let m0_1 = (sb1 << (d_layers - d)) | (pl1 & half_mask);
        let r0_1 = (sg1 << d_layers) | m0_1;
        let i0_1 = (r0_1 << 5u) | lane;
        let i1_1 = ((r0_1 | half) << 5u) | lane;

        if (n_tw <= 2u) {
            let t0 = vec2<u32>(s32_tw_lo[cur_tw_off + 0u], s32_tw_hi[cur_tw_off + 0u]);
            s32_m4[tid] = k_mul_nib_shifted(t0, nib, val);
            if (n_tw == 2u) {
                let t1 = vec2<u32>(s32_tw_lo[cur_tw_off + 1u], s32_tw_hi[cur_tw_off + 1u]);
                s32_m4[256u + tid] = k_mul_nib_shifted(t1, nib, val);
            }
            workgroupBarrier();

            if (ok0) {
                let u = vec2<u32>(s32_lo[i0_0], s32_hi[i0_0]);
                let w = vec2<u32>(s32_lo[i1_0], s32_hi[i1_0]);
                let new_u = u ^ m4ri4_mul32(idx0 * 256u, w);
                let new_w = w ^ new_u;
                s32_lo[i0_0] = new_u.x; s32_hi[i0_0] = new_u.y;
                s32_lo[i1_0] = new_w.x; s32_hi[i1_0] = new_w.y;
            }
            if (ok1) {
                let u = vec2<u32>(s32_lo[i0_1], s32_hi[i0_1]);
                let w = vec2<u32>(s32_lo[i1_1], s32_hi[i1_1]);
                let new_u = u ^ m4ri4_mul32(idx1 * 256u, w);
                let new_w = w ^ new_u;
                s32_lo[i0_1] = new_u.x; s32_hi[i0_1] = new_u.y;
                s32_lo[i1_1] = new_w.x; s32_hi[i1_1] = new_w.y;
            }
        } else if (n_tw == 4u) {
            let t0 = vec2<u32>(s32_tw_lo[cur_tw_off + 0u], s32_tw_hi[cur_tw_off + 0u]);
            let t1 = vec2<u32>(s32_tw_lo[cur_tw_off + 1u], s32_tw_hi[cur_tw_off + 1u]);
            s32_m4[tid] = k_mul_nib_shifted(t0, nib, val);
            s32_m4[256u + tid] = k_mul_nib_shifted(t1, nib, val);
            workgroupBarrier();
            if (ok0) {
                let u = vec2<u32>(s32_lo[i0_0], s32_hi[i0_0]);
                let w = vec2<u32>(s32_lo[i1_0], s32_hi[i1_0]);
                let new_u = u ^ m4ri4_mul32(idx0 * 256u, w);
                let new_w = w ^ new_u;
                s32_lo[i0_0] = new_u.x; s32_hi[i0_0] = new_u.y;
                s32_lo[i1_0] = new_w.x; s32_hi[i1_0] = new_w.y;
            }
            workgroupBarrier();

            let t2 = vec2<u32>(s32_tw_lo[cur_tw_off + 2u], s32_tw_hi[cur_tw_off + 2u]);
            let t3 = vec2<u32>(s32_tw_lo[cur_tw_off + 3u], s32_tw_hi[cur_tw_off + 3u]);
            s32_m4[tid] = k_mul_nib_shifted(t2, nib, val);
            s32_m4[256u + tid] = k_mul_nib_shifted(t3, nib, val);
            workgroupBarrier();
            if (ok1) {
                let u = vec2<u32>(s32_lo[i0_1], s32_hi[i0_1]);
                let w = vec2<u32>(s32_lo[i1_1], s32_hi[i1_1]);
                let new_u = u ^ m4ri4_mul32((idx1 - 2u) * 256u, w);
                let new_w = w ^ new_u;
                s32_lo[i0_1] = new_u.x; s32_hi[i0_1] = new_u.y;
                s32_lo[i1_1] = new_w.x; s32_hi[i1_1] = new_w.y;
            }
        } else if (n_tw == 8u) {
            let t0 = vec2<u32>(s32_tw_lo[cur_tw_off + 0u], s32_tw_hi[cur_tw_off + 0u]);
            let t1 = vec2<u32>(s32_tw_lo[cur_tw_off + 1u], s32_tw_hi[cur_tw_off + 1u]);
            s32_m4[tid] = k_mul_nib_shifted(t0, nib, val);
            s32_m4[256u + tid] = k_mul_nib_shifted(t1, nib, val);
            workgroupBarrier();
            if (ok0 && idx0 < 2u) {
                let u = vec2<u32>(s32_lo[i0_0], s32_hi[i0_0]);
                let w = vec2<u32>(s32_lo[i1_0], s32_hi[i1_0]);
                let new_u = u ^ m4ri4_mul32(idx0 * 256u, w);
                let new_w = w ^ new_u;
                s32_lo[i0_0] = new_u.x; s32_hi[i0_0] = new_u.y;
                s32_lo[i1_0] = new_w.x; s32_hi[i1_0] = new_w.y;
            }
            workgroupBarrier();

            let t2 = vec2<u32>(s32_tw_lo[cur_tw_off + 2u], s32_tw_hi[cur_tw_off + 2u]);
            let t3 = vec2<u32>(s32_tw_lo[cur_tw_off + 3u], s32_tw_hi[cur_tw_off + 3u]);
            s32_m4[tid] = k_mul_nib_shifted(t2, nib, val);
            s32_m4[256u + tid] = k_mul_nib_shifted(t3, nib, val);
            workgroupBarrier();
            if (ok0 && idx0 >= 2u) {
                let u = vec2<u32>(s32_lo[i0_0], s32_hi[i0_0]);
                let w = vec2<u32>(s32_lo[i1_0], s32_hi[i1_0]);
                let new_u = u ^ m4ri4_mul32((idx0 - 2u) * 256u, w);
                let new_w = w ^ new_u;
                s32_lo[i0_0] = new_u.x; s32_hi[i0_0] = new_u.y;
                s32_lo[i1_0] = new_w.x; s32_hi[i1_0] = new_w.y;
            }
            workgroupBarrier();

            let t4 = vec2<u32>(s32_tw_lo[cur_tw_off + 4u], s32_tw_hi[cur_tw_off + 4u]);
            let t5 = vec2<u32>(s32_tw_lo[cur_tw_off + 5u], s32_tw_hi[cur_tw_off + 5u]);
            s32_m4[tid] = k_mul_nib_shifted(t4, nib, val);
            s32_m4[256u + tid] = k_mul_nib_shifted(t5, nib, val);
            workgroupBarrier();
            if (ok1 && idx1 < 6u) {
                let u = vec2<u32>(s32_lo[i0_1], s32_hi[i0_1]);
                let w = vec2<u32>(s32_lo[i1_1], s32_hi[i1_1]);
                let new_u = u ^ m4ri4_mul32((idx1 - 4u) * 256u, w);
                let new_w = w ^ new_u;
                s32_lo[i0_1] = new_u.x; s32_hi[i0_1] = new_u.y;
                s32_lo[i1_1] = new_w.x; s32_hi[i1_1] = new_w.y;
            }
            workgroupBarrier();

            let t6 = vec2<u32>(s32_tw_lo[cur_tw_off + 6u], s32_tw_hi[cur_tw_off + 6u]);
            let t7 = vec2<u32>(s32_tw_lo[cur_tw_off + 7u], s32_tw_hi[cur_tw_off + 7u]);
            s32_m4[tid] = k_mul_nib_shifted(t6, nib, val);
            s32_m4[256u + tid] = k_mul_nib_shifted(t7, nib, val);
            workgroupBarrier();
            if (ok1 && idx1 >= 6u) {
                let u = vec2<u32>(s32_lo[i0_1], s32_hi[i0_1]);
                let w = vec2<u32>(s32_lo[i1_1], s32_hi[i1_1]);
                let new_u = u ^ m4ri4_mul32((idx1 - 6u) * 256u, w);
                let new_w = w ^ new_u;
                s32_lo[i0_1] = new_u.x; s32_hi[i0_1] = new_u.y;
                s32_lo[i1_1] = new_w.x; s32_hi[i1_1] = new_w.y;
            }
        } else {
            let tw0 = vec2<u32>(s32_tw_lo[cur_tw_off + idx0], s32_tw_hi[cur_tw_off + idx0]);
            let tw1 = vec2<u32>(s32_tw_lo[cur_tw_off + idx1], s32_tw_hi[cur_tw_off + idx1]);
            if (ok0) {
                let u = vec2<u32>(s32_lo[i0_0], s32_hi[i0_0]);
                let w = vec2<u32>(s32_lo[i1_0], s32_hi[i1_0]);
                var new_u = u;
                if ((tw0.x | tw0.y) != 0u) {
                    new_u = u ^ k_mul(w, tw0);
                }
                let new_w = w ^ new_u;
                s32_lo[i0_0] = new_u.x; s32_hi[i0_0] = new_u.y;
                s32_lo[i1_0] = new_w.x; s32_hi[i1_0] = new_w.y;
            }
            if (ok1) {
                let u = vec2<u32>(s32_lo[i0_1], s32_hi[i0_1]);
                let w = vec2<u32>(s32_lo[i1_1], s32_hi[i1_1]);
                var new_u = u;
                if ((tw1.x | tw1.y) != 0u) {
                    new_u = u ^ k_mul(w, tw1);
                }
                let new_w = w ^ new_u;
                s32_lo[i0_1] = new_u.x; s32_hi[i0_1] = new_u.y;
                s32_lo[i1_1] = new_w.x; s32_hi[i1_1] = new_w.y;
            }
        }
        workgroupBarrier();
    }

    for (var s: u32 = 0u; s < 4u; s = s + 1u) {
        let local_row = s * 8u + p_in_wg;
        let sub_g = local_row >> d_layers;
        let mid = local_row & (tile_rows - 1u);
        let grp = wg_grp_base + sub_g;
        if (grp < n_groups && lane_ok) {
            let top = grp >> low_bits;
            let bot = grp & low_mask;
            let pos = (top << (low_bits + d_layers)) | (mid << low_bits) | bot;
            let idx = (local_row << 5u) | lane;
            cw[pos * lanes + dst_lane] = vec2<u32>(s32_lo[idx], s32_hi[idx]);
        }
    }
}
