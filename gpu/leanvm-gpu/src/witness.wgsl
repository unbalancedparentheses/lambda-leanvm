// Portable WebGPU (WGSL) GPU-resident `leanVM` `Witness::generate` kernel — v2 (8x32 Butterfly LDS).
//
// Uses a 3-stage 8x32 in-register butterfly transpose in 8 KiB LDS (7x fewer VALU ops and
// 5.3x fewer LDS reads than bit-by-bit transposition), batching 4 Keccak lanes at a time
// with 100% coalesced 32-byte global VRAM writes into 3 slabs (<= 1.76 GiB each):
//   - slab0: rounds  0..=8  (9 rounds)
//   - slab1: rounds  9..=16 (8 rounds)
//   - slab2: rounds 17..=24 (8 rounds)

struct WitnessParams {
    n_instances: u32,
    n_blocks: u32,
    depth: u32,
    n_padded: u32,
}

@group(0) @binding(0) var<uniform> params: WitnessParams;
@group(0) @binding(1) var<storage, read> inputs: array<u32>;
@group(0) @binding(2) var<storage, read_write> slab0: array<u32>;
@group(0) @binding(3) var<storage, read_write> slab1: array<u32>;
@group(0) @binding(4) var<storage, read_write> slab2: array<u32>;
@group(0) @binding(5) var<storage, read_write> committed_out: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> outputs_out: array<vec2<u32>>;

// 8 KiB LDS: 4 lanes x 2 halves (lo/hi) x 8 chunks x 32 u32s = 2,048 u32s
var<workgroup> s_data: array<u32, 2048>;

struct U64 { lo: u32, hi: u32 }

fn ux(a: U64, b: U64) -> U64 { return U64(a.lo ^ b.lo, a.hi ^ b.hi); }
fn uc(a: U64, b: U64, c: U64) -> U64 { return U64(a.lo ^ ((~b.lo) & c.lo), a.hi ^ ((~b.hi) & c.hi)); }

fn rlo(x: U64, r: u32) -> U64 {
    let nr = 32u - r;
    return U64((x.lo << r) | (x.hi >> nr), (x.hi << r) | (x.lo >> nr));
}

fn rhi(x: U64, r: u32) -> U64 {
    let s = r - 32u;
    let ns = 32u - s;
    return U64((x.hi << s) | (x.lo >> ns), (x.lo << s) | (x.hi >> ns));
}

const RC_LO: array<u32, 24> = array<u32, 24>(
    0x00000001u, 0x00008082u, 0x0000808au, 0x80008000u,
    0x0000808bu, 0x80000001u, 0x80008081u, 0x00008009u,
    0x0000008au, 0x00000088u, 0x80008009u, 0x8000000au,
    0x8000808bu, 0x0000008bu, 0x00008089u, 0x00008003u,
    0x00008002u, 0x00000080u, 0x0000800au, 0x8000000au,
    0x80008081u, 0x00008080u, 0x80000001u, 0x80008008u
);

const RC_HI: array<u32, 24> = array<u32, 24>(
    0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u,
    0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u,
    0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u,
    0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u
);

fn load_in(inst: u32, lane: u32, in_bounds: bool) -> U64 {
    if (!in_bounds) {
        return U64(0u, 0u);
    }
    let idx = (inst * 25u + lane) * 2u;
    return U64(inputs[idx], inputs[idx + 1u]);
}

fn pack_transposed(bbase: u32, shift: u32) -> u32 {
    let b0 = (s_data[bbase + 0u]  >> shift) & 255u;
    let b1 = (s_data[bbase + 8u]  >> shift) & 255u;
    let b2 = (s_data[bbase + 16u] >> shift) & 255u;
    let b3 = (s_data[bbase + 24u] >> shift) & 255u;
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

fn store_lanes4(
    round: u32,
    n_blocks: u32,
    g: u32,
    lane_base: u32,
    count: u32,
    w32_base: u32,
    tid: u32,
    v0: U64,
    v1: U64,
    v2: U64,
    v3: U64,
) {
    // Step 1: Write 4 lanes' (lo, hi) for this thread's (chunk, t) into LDS
    let chunk = tid >> 5u;
    let t = tid & 31u;
    let c_off = chunk * 32u + t;
    s_data[0u * 256u + c_off] = v0.lo; s_data[1u * 256u + c_off] = v0.hi;
    s_data[2u * 256u + c_off] = v1.lo; s_data[3u * 256u + c_off] = v1.hi;
    s_data[4u * 256u + c_off] = v2.lo; s_data[5u * 256u + c_off] = v2.hi;
    s_data[6u * 256u + c_off] = v3.lo; s_data[7u * 256u + c_off] = v3.hi;
    workgroupBarrier();

    // Step 2: 256 threads each run an 8x32 in-register butterfly transpose on 8 u32s
    let tr_base = tid * 8u;
    var x0 = s_data[tr_base + 0u]; var x1 = s_data[tr_base + 1u];
    var x2 = s_data[tr_base + 2u]; var x3 = s_data[tr_base + 3u];
    var x4 = s_data[tr_base + 4u]; var x5 = s_data[tr_base + 5u];
    var x6 = s_data[tr_base + 6u]; var x7 = s_data[tr_base + 7u];

    var tmp: u32;
    tmp = ((x0 >> 1u) ^ x1) & 0x55555555u; x1 ^= tmp; x0 ^= (tmp << 1u);
    tmp = ((x2 >> 1u) ^ x3) & 0x55555555u; x3 ^= tmp; x2 ^= (tmp << 1u);
    tmp = ((x4 >> 1u) ^ x5) & 0x55555555u; x5 ^= tmp; x4 ^= (tmp << 1u);
    tmp = ((x6 >> 1u) ^ x7) & 0x55555555u; x7 ^= tmp; x6 ^= (tmp << 1u);

    tmp = ((x0 >> 2u) ^ x2) & 0x33333333u; x2 ^= tmp; x0 ^= (tmp << 2u);
    tmp = ((x1 >> 2u) ^ x3) & 0x33333333u; x3 ^= tmp; x1 ^= (tmp << 2u);
    tmp = ((x4 >> 2u) ^ x6) & 0x33333333u; x6 ^= tmp; x4 ^= (tmp << 2u);
    tmp = ((x5 >> 2u) ^ x7) & 0x33333333u; x7 ^= tmp; x5 ^= (tmp << 2u);

    tmp = ((x0 >> 4u) ^ x4) & 0x0f0f0f0fu; x4 ^= tmp; x0 ^= (tmp << 4u);
    tmp = ((x1 >> 4u) ^ x5) & 0x0f0f0f0fu; x5 ^= tmp; x1 ^= (tmp << 4u);
    tmp = ((x2 >> 4u) ^ x6) & 0x0f0f0f0fu; x6 ^= tmp; x2 ^= (tmp << 4u);
    tmp = ((x3 >> 4u) ^ x7) & 0x0f0f0f0fu; x7 ^= tmp; x3 ^= (tmp << 4u);

    s_data[tr_base + 0u] = x0; s_data[tr_base + 1u] = x1;
    s_data[tr_base + 2u] = x2; s_data[tr_base + 3u] = x3;
    s_data[tr_base + 4u] = x4; s_data[tr_base + 5u] = x5;
    s_data[tr_base + 6u] = x6; s_data[tr_base + 7u] = x7;
    workgroupBarrier();

    // Step 3: Pack 4 bytes into 1 u32 and execute 100% coalesced global VRAM writes
    let w32_local = tid & 7u;
    let z_local = tid >> 3u;
    let w = z_local & 7u;
    let shift = (z_local >> 3u) * 8u;
    let w_col = w32_base + w32_local;
    let lds_cw = w32_local * 32u + w;

    if (round < 9u) {
        let rb = (round * n_blocks + g) * 25600u;
        for (var lx: u32 = 0u; lx < count; lx = lx + 1u) {
            let lane = lane_base + lx;
            let lo_val = pack_transposed((lx * 2u + 0u) * 256u + lds_cw, shift);
            let hi_val = pack_transposed((lx * 2u + 1u) * 256u + lds_cw, shift);
            slab0[rb + (lane * 64u + z_local) * 16u + w_col] = lo_val;
            slab0[rb + (lane * 64u + 32u + z_local) * 16u + w_col] = hi_val;
        }
    } else if (round < 17u) {
        let rb = ((round - 9u) * n_blocks + g) * 25600u;
        for (var lx: u32 = 0u; lx < count; lx = lx + 1u) {
            let lane = lane_base + lx;
            let lo_val = pack_transposed((lx * 2u + 0u) * 256u + lds_cw, shift);
            let hi_val = pack_transposed((lx * 2u + 1u) * 256u + lds_cw, shift);
            slab1[rb + (lane * 64u + z_local) * 16u + w_col] = lo_val;
            slab1[rb + (lane * 64u + 32u + z_local) * 16u + w_col] = hi_val;
        }
    } else {
        let rb = ((round - 17u) * n_blocks + g) * 25600u;
        for (var lx: u32 = 0u; lx < count; lx = lx + 1u) {
            let lane = lane_base + lx;
            let lo_val = pack_transposed((lx * 2u + 0u) * 256u + lds_cw, shift);
            let hi_val = pack_transposed((lx * 2u + 1u) * 256u + lds_cw, shift);
            slab2[rb + (lane * 64u + z_local) * 16u + w_col] = lo_val;
            slab2[rb + (lane * 64u + 32u + z_local) * 16u + w_col] = hi_val;
        }
    }
    workgroupBarrier();
}

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let g = wid.x >> 1u;
    let half_blk = wid.x & 1u;
    let w32_base = half_blk * 8u;

    let chunk = tid >> 5u;
    let t = tid & 31u;
    let inst = g * 512u + (w32_base + chunk) * 32u + t;
    let in_bounds = inst < params.n_instances;
    let n_blocks = params.n_blocks;

    var a00 = load_in(inst, 0u, in_bounds);  var a01 = load_in(inst, 1u, in_bounds);
    var a02 = load_in(inst, 2u, in_bounds);  var a03 = load_in(inst, 3u, in_bounds);
    var a04 = load_in(inst, 4u, in_bounds);  var a05 = load_in(inst, 5u, in_bounds);
    var a06 = load_in(inst, 6u, in_bounds);  var a07 = load_in(inst, 7u, in_bounds);
    var a08 = load_in(inst, 8u, in_bounds);  var a09 = load_in(inst, 9u, in_bounds);
    var a10 = load_in(inst, 10u, in_bounds); var a11 = load_in(inst, 11u, in_bounds);
    var a12 = load_in(inst, 12u, in_bounds); var a13 = load_in(inst, 13u, in_bounds);
    var a14 = load_in(inst, 14u, in_bounds); var a15 = load_in(inst, 15u, in_bounds);
    var a16 = load_in(inst, 16u, in_bounds); var a17 = load_in(inst, 17u, in_bounds);
    var a18 = load_in(inst, 18u, in_bounds); var a19 = load_in(inst, 19u, in_bounds);
    var a20 = load_in(inst, 20u, in_bounds); var a21 = load_in(inst, 21u, in_bounds);
    var a22 = load_in(inst, 22u, in_bounds); var a23 = load_in(inst, 23u, in_bounds);
    var a24 = load_in(inst, 24u, in_bounds);

    let zero = U64(0u, 0u);
    store_lanes4(0u, n_blocks, g, 0u,  4u, w32_base, tid, a00, a01, a02, a03);
    store_lanes4(0u, n_blocks, g, 4u,  4u, w32_base, tid, a04, a05, a06, a07);
    store_lanes4(0u, n_blocks, g, 8u,  4u, w32_base, tid, a08, a09, a10, a11);
    store_lanes4(0u, n_blocks, g, 12u, 4u, w32_base, tid, a12, a13, a14, a15);
    store_lanes4(0u, n_blocks, g, 16u, 4u, w32_base, tid, a16, a17, a18, a19);
    store_lanes4(0u, n_blocks, g, 20u, 4u, w32_base, tid, a20, a21, a22, a23);
    store_lanes4(0u, n_blocks, g, 24u, 1u, w32_base, tid, a24, zero, zero, zero);

    for (var r: u32 = 0u; r < 24u; r = r + 1u) {
        let c0 = ux(ux(ux(ux(a00, a05), a10), a15), a20);
        let c1 = ux(ux(ux(ux(a01, a06), a11), a16), a21);
        let c2 = ux(ux(ux(ux(a02, a07), a12), a17), a22);
        let c3 = ux(ux(ux(ux(a03, a08), a13), a18), a23);
        let c4 = ux(ux(ux(ux(a04, a09), a14), a19), a24);

        let d0 = ux(c4, rlo(c1, 1u));
        let d1 = ux(c0, rlo(c2, 1u));
        let d2 = ux(c1, rlo(c3, 1u));
        let d3 = ux(c2, rlo(c4, 1u));
        let d4 = ux(c3, rlo(c0, 1u));

        let b00 = ux(a00, d0);
        let b10 = rlo(ux(a01, d1), 1u);
        let b20 = rhi(ux(a02, d2), 62u);
        let b05 = rlo(ux(a03, d3), 28u);
        let b15 = rlo(ux(a04, d4), 27u);

        let b16 = rhi(ux(a05, d0), 36u);
        let b01 = rhi(ux(a06, d1), 44u);
        let b11 = rlo(ux(a07, d2), 6u);
        let b21 = rhi(ux(a08, d3), 55u);
        let b06 = rlo(ux(a09, d4), 20u);

        let b07 = rlo(ux(a10, d0), 3u);
        let b17 = rlo(ux(a11, d1), 10u);
        let b02 = rhi(ux(a12, d2), 43u);
        let b12 = rlo(ux(a13, d3), 25u);
        let b22 = rhi(ux(a14, d4), 39u);

        let b23 = rhi(ux(a15, d0), 41u);
        let b08 = rhi(ux(a16, d1), 45u);
        let b18 = rlo(ux(a17, d2), 15u);
        let b03 = rlo(ux(a18, d3), 21u);
        let b13 = rlo(ux(a19, d4), 8u);

        let b14 = rlo(ux(a20, d0), 18u);
        let b24 = rlo(ux(a21, d1), 2u);
        let b09 = rhi(ux(a22, d2), 61u);
        let b19 = rhi(ux(a23, d3), 56u);
        let b04 = rlo(ux(a24, d4), 14u);

        let round = r + 1u;
        store_lanes4(round, n_blocks, g, 0u,  4u, w32_base, tid, b00, b01, b02, b03);
        store_lanes4(round, n_blocks, g, 4u,  4u, w32_base, tid, b04, b05, b06, b07);
        store_lanes4(round, n_blocks, g, 8u,  4u, w32_base, tid, b08, b09, b10, b11);
        store_lanes4(round, n_blocks, g, 12u, 4u, w32_base, tid, b12, b13, b14, b15);
        store_lanes4(round, n_blocks, g, 16u, 4u, w32_base, tid, b16, b17, b18, b19);
        store_lanes4(round, n_blocks, g, 20u, 4u, w32_base, tid, b20, b21, b22, b23);
        store_lanes4(round, n_blocks, g, 24u, 1u, w32_base, tid, b24, zero, zero, zero);

        a00 = ux(uc(b00, b01, b02), U64(RC_LO[r], RC_HI[r]));
        a01 = uc(b01, b02, b03); a02 = uc(b02, b03, b04); a03 = uc(b03, b04, b00); a04 = uc(b04, b00, b01);
        a05 = uc(b05, b06, b07); a06 = uc(b06, b07, b08); a07 = uc(b07, b08, b09); a08 = uc(b08, b09, b05); a09 = uc(b09, b05, b06);
        a10 = uc(b10, b11, b12); a11 = uc(b11, b12, b13); a12 = uc(b12, b13, b14); a13 = uc(b13, b14, b10); a14 = uc(b14, b10, b11);
        a15 = uc(b15, b16, b17); a16 = uc(b16, b17, b18); a17 = uc(b17, b18, b19); a18 = uc(b18, b19, b15); a19 = uc(b19, b15, b16);
        a20 = uc(b20, b21, b22); a21 = uc(b21, b22, b23); a22 = uc(b22, b23, b24); a23 = uc(b23, b24, b20); a24 = uc(b24, b20, b21);
    }
}

fn store_committed_lane(base_slot: u32, n_padded: u32, inst: u32, lane: u32, v: U64) {
    committed_out[(base_slot + lane) * n_padded + inst] = vec2<u32>(v.lo, v.hi);
}

fn store_output_lane(n_padded: u32, inst: u32, lane: u32, v: U64) {
    outputs_out[lane * n_padded + inst] = vec2<u32>(v.lo, v.hi);
}

// End-to-end entry point: generates all 25 bit-sliced rounds into slab0/1/2 AND writes
// lane-major `committed_out` (every `depth` rounds, ready for VRAM-resident `ntt.wgsl`!)
// and `outputs_out` (round 24 final states, for zero-Keccak-CPU `OutputClaim`!).
@compute @workgroup_size(256)
fn generate_e2e(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let g = wid.x >> 1u;
    let half_blk = wid.x & 1u;
    let w32_base = half_blk * 8u;

    let chunk = tid >> 5u;
    let t = tid & 31u;
    let n_blocks = params.n_blocks;
    let inst0 = g * 512u + (w32_base + chunk) * 32u + t;
    let in_bounds = inst0 < params.n_instances;

    var a00 = load_in(inst0, 0u, in_bounds);  var a01 = load_in(inst0, 1u, in_bounds);
    var a02 = load_in(inst0, 2u, in_bounds);  var a03 = load_in(inst0, 3u, in_bounds);
    var a04 = load_in(inst0, 4u, in_bounds);  var a05 = load_in(inst0, 5u, in_bounds);
    var a06 = load_in(inst0, 6u, in_bounds);  var a07 = load_in(inst0, 7u, in_bounds);
    var a08 = load_in(inst0, 8u, in_bounds);  var a09 = load_in(inst0, 9u, in_bounds);
    var a10 = load_in(inst0, 10u, in_bounds); var a11 = load_in(inst0, 11u, in_bounds);
    var a12 = load_in(inst0, 12u, in_bounds); var a13 = load_in(inst0, 13u, in_bounds);
    var a14 = load_in(inst0, 14u, in_bounds); var a15 = load_in(inst0, 15u, in_bounds);
    var a16 = load_in(inst0, 16u, in_bounds); var a17 = load_in(inst0, 17u, in_bounds);
    var a18 = load_in(inst0, 18u, in_bounds); var a19 = load_in(inst0, 19u, in_bounds);
    var a20 = load_in(inst0, 20u, in_bounds); var a21 = load_in(inst0, 21u, in_bounds);
    var a22 = load_in(inst0, 22u, in_bounds); var a23 = load_in(inst0, 23u, in_bounds);
    var a24 = load_in(inst0, 24u, in_bounds);

    if (inst0 < params.n_padded) {
        let np = params.n_padded;
        store_committed_lane(0u, np, inst0, 0u,  a00); store_committed_lane(0u, np, inst0, 1u,  a01);
        store_committed_lane(0u, np, inst0, 2u,  a02); store_committed_lane(0u, np, inst0, 3u,  a03);
        store_committed_lane(0u, np, inst0, 4u,  a04); store_committed_lane(0u, np, inst0, 5u,  a05);
        store_committed_lane(0u, np, inst0, 6u,  a06); store_committed_lane(0u, np, inst0, 7u,  a07);
        store_committed_lane(0u, np, inst0, 8u,  a08); store_committed_lane(0u, np, inst0, 9u,  a09);
        store_committed_lane(0u, np, inst0, 10u, a10); store_committed_lane(0u, np, inst0, 11u, a11);
        store_committed_lane(0u, np, inst0, 12u, a12); store_committed_lane(0u, np, inst0, 13u, a13);
        store_committed_lane(0u, np, inst0, 14u, a14); store_committed_lane(0u, np, inst0, 15u, a15);
        store_committed_lane(0u, np, inst0, 16u, a16); store_committed_lane(0u, np, inst0, 17u, a17);
        store_committed_lane(0u, np, inst0, 18u, a18); store_committed_lane(0u, np, inst0, 19u, a19);
        store_committed_lane(0u, np, inst0, 20u, a20); store_committed_lane(0u, np, inst0, 21u, a21);
        store_committed_lane(0u, np, inst0, 22u, a22); store_committed_lane(0u, np, inst0, 23u, a23);
        store_committed_lane(0u, np, inst0, 24u, a24);
    }

    let zero = U64(0u, 0u);
    store_lanes4(0u, n_blocks, g, 0u,  4u, w32_base, tid, a00, a01, a02, a03);
    store_lanes4(0u, n_blocks, g, 4u,  4u, w32_base, tid, a04, a05, a06, a07);
    store_lanes4(0u, n_blocks, g, 8u,  4u, w32_base, tid, a08, a09, a10, a11);
    store_lanes4(0u, n_blocks, g, 12u, 4u, w32_base, tid, a12, a13, a14, a15);
    store_lanes4(0u, n_blocks, g, 16u, 4u, w32_base, tid, a16, a17, a18, a19);
    store_lanes4(0u, n_blocks, g, 20u, 4u, w32_base, tid, a20, a21, a22, a23);
    store_lanes4(0u, n_blocks, g, 24u, 1u, w32_base, tid, a24, zero, zero, zero);

    for (var r: u32 = 0u; r < 24u; r = r + 1u) {
        let c0 = ux(ux(ux(ux(a00, a05), a10), a15), a20);
        let c1 = ux(ux(ux(ux(a01, a06), a11), a16), a21);
        let c2 = ux(ux(ux(ux(a02, a07), a12), a17), a22);
        let c3 = ux(ux(ux(ux(a03, a08), a13), a18), a23);
        let c4 = ux(ux(ux(ux(a04, a09), a14), a19), a24);

        let d0 = ux(c4, rlo(c1, 1u));
        let d1 = ux(c0, rlo(c2, 1u));
        let d2 = ux(c1, rlo(c3, 1u));
        let d3 = ux(c2, rlo(c4, 1u));
        let d4 = ux(c3, rlo(c0, 1u));

        let b00 = ux(a00, d0);
        let b10 = rlo(ux(a01, d1), 1u);
        let b20 = rhi(ux(a02, d2), 62u);
        let b05 = rlo(ux(a03, d3), 28u);
        let b15 = rlo(ux(a04, d4), 27u);

        let b16 = rhi(ux(a05, d0), 36u);
        let b01 = rhi(ux(a06, d1), 44u);
        let b11 = rlo(ux(a07, d2), 6u);
        let b21 = rhi(ux(a08, d3), 55u);
        let b06 = rlo(ux(a09, d4), 20u);

        let b07 = rlo(ux(a10, d0), 3u);
        let b17 = rlo(ux(a11, d1), 10u);
        let b02 = rhi(ux(a12, d2), 43u);
        let b12 = rlo(ux(a13, d3), 25u);
        let b22 = rhi(ux(a14, d4), 39u);

        let b23 = rhi(ux(a15, d0), 41u);
        let b08 = rhi(ux(a16, d1), 45u);
        let b18 = rlo(ux(a17, d2), 15u);
        let b03 = rlo(ux(a18, d3), 21u);
        let b13 = rlo(ux(a19, d4), 8u);

        let b14 = rlo(ux(a20, d0), 18u);
        let b24 = rlo(ux(a21, d1), 2u);
        let b09 = rhi(ux(a22, d2), 61u);
        let b19 = rhi(ux(a23, d3), 56u);
        let b04 = rlo(ux(a24, d4), 14u);

        let round = r + 1u;
        store_lanes4(round, n_blocks, g, 0u,  4u, w32_base, tid, b00, b01, b02, b03);
        store_lanes4(round, n_blocks, g, 4u,  4u, w32_base, tid, b04, b05, b06, b07);
        store_lanes4(round, n_blocks, g, 8u,  4u, w32_base, tid, b08, b09, b10, b11);
        store_lanes4(round, n_blocks, g, 12u, 4u, w32_base, tid, b12, b13, b14, b15);
        store_lanes4(round, n_blocks, g, 16u, 4u, w32_base, tid, b16, b17, b18, b19);
        store_lanes4(round, n_blocks, g, 20u, 4u, w32_base, tid, b20, b21, b22, b23);
        store_lanes4(round, n_blocks, g, 24u, 1u, w32_base, tid, b24, zero, zero, zero);

        a00 = ux(uc(b00, b01, b02), U64(RC_LO[r], RC_HI[r]));
        a01 = uc(b01, b02, b03); a02 = uc(b02, b03, b04); a03 = uc(b03, b04, b00); a04 = uc(b04, b00, b01);
        a05 = uc(b05, b06, b07); a06 = uc(b06, b07, b08); a07 = uc(b07, b08, b09); a08 = uc(b08, b09, b05); a09 = uc(b09, b05, b06);
        a10 = uc(b10, b11, b12); a11 = uc(b11, b12, b13); a12 = uc(b12, b13, b14); a13 = uc(b13, b14, b10); a14 = uc(b14, b10, b11);
        a15 = uc(b15, b16, b17); a16 = uc(b16, b17, b18); a17 = uc(b17, b18, b19); a18 = uc(b18, b19, b15); a19 = uc(b19, b15, b16);
        a20 = uc(b20, b21, b22); a21 = uc(b21, b22, b23); a22 = uc(b22, b23, b24); a23 = uc(b23, b24, b20); a24 = uc(b24, b20, b21);

        if (round < 24u && (round % params.depth) == 0u) {
            let inst = g * 512u + (w32_base + (tid >> 5u)) * 32u + (tid & 31u);
            let np = params.n_padded;
            if (inst < np) {
                let seg_slot = (round / params.depth) * 25u;
                store_committed_lane(seg_slot, np, inst, 0u,  a00); store_committed_lane(seg_slot, np, inst, 1u,  a01);
                store_committed_lane(seg_slot, np, inst, 2u,  a02); store_committed_lane(seg_slot, np, inst, 3u,  a03);
                store_committed_lane(seg_slot, np, inst, 4u,  a04); store_committed_lane(seg_slot, np, inst, 5u,  a05);
                store_committed_lane(seg_slot, np, inst, 6u,  a06); store_committed_lane(seg_slot, np, inst, 7u,  a07);
                store_committed_lane(seg_slot, np, inst, 8u,  a08); store_committed_lane(seg_slot, np, inst, 9u,  a09);
                store_committed_lane(seg_slot, np, inst, 10u, a10); store_committed_lane(seg_slot, np, inst, 11u, a11);
                store_committed_lane(seg_slot, np, inst, 12u, a12); store_committed_lane(seg_slot, np, inst, 13u, a13);
                store_committed_lane(seg_slot, np, inst, 14u, a14); store_committed_lane(seg_slot, np, inst, 15u, a15);
                store_committed_lane(seg_slot, np, inst, 16u, a16); store_committed_lane(seg_slot, np, inst, 17u, a17);
                store_committed_lane(seg_slot, np, inst, 18u, a18); store_committed_lane(seg_slot, np, inst, 19u, a19);
                store_committed_lane(seg_slot, np, inst, 20u, a20); store_committed_lane(seg_slot, np, inst, 21u, a21);
                store_committed_lane(seg_slot, np, inst, 22u, a22); store_committed_lane(seg_slot, np, inst, 23u, a23);
                store_committed_lane(seg_slot, np, inst, 24u, a24);
            }
        }
    }

    let inst_out = g * 512u + (w32_base + (tid >> 5u)) * 32u + (tid & 31u);
    let np_out = params.n_padded;
    if (inst_out < np_out) {
        store_output_lane(np_out, inst_out, 0u,  a00); store_output_lane(np_out, inst_out, 1u,  a01);
        store_output_lane(np_out, inst_out, 2u,  a02); store_output_lane(np_out, inst_out, 3u,  a03);
        store_output_lane(np_out, inst_out, 4u,  a04); store_output_lane(np_out, inst_out, 5u,  a05);
        store_output_lane(np_out, inst_out, 6u,  a06); store_output_lane(np_out, inst_out, 7u,  a07);
        store_output_lane(np_out, inst_out, 8u,  a08); store_output_lane(np_out, inst_out, 9u,  a09);
        store_output_lane(np_out, inst_out, 10u, a10); store_output_lane(np_out, inst_out, 11u, a11);
        store_output_lane(np_out, inst_out, 12u, a12); store_output_lane(np_out, inst_out, 13u, a13);
        store_output_lane(np_out, inst_out, 14u, a14); store_output_lane(np_out, inst_out, 15u, a15);
        store_output_lane(np_out, inst_out, 16u, a16); store_output_lane(np_out, inst_out, 17u, a17);
        store_output_lane(np_out, inst_out, 18u, a18); store_output_lane(np_out, inst_out, 19u, a19);
        store_output_lane(np_out, inst_out, 20u, a20); store_output_lane(np_out, inst_out, 21u, a21);
        store_output_lane(np_out, inst_out, 22u, a22); store_output_lane(np_out, inst_out, 23u, a23);
        store_output_lane(np_out, inst_out, 24u, a24);
    }
}

// Fast zero-branch specialized `depth == 12` witness generator:
// Splits 24 rounds into two branchless 12-round loops so `a00..a24` stay 100% in registers!
// Writes `seg 0` via `transpose_inputs_seg0`, `seg 1` after round 11, and `outputs` after round 23.
@compute @workgroup_size(256)
fn transpose_inputs_seg0(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let inst = wid.x * 256u + lid.x;
    let lane = wid.y;
    let n_padded = params.n_padded;
    if (inst < n_padded) {
        let v = load_in(inst, lane, inst < params.n_instances);
        committed_out[lane * n_padded + inst] = vec2<u32>(v.lo, v.hi);
    }
}

@compute @workgroup_size(256)
fn generate_e2e_d12(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let g = wid.x >> 1u;
    let half_blk = wid.x & 1u;
    let w32_base = half_blk * 8u;

    let chunk = tid >> 5u;
    let t = tid & 31u;
    let inst = g * 512u + (w32_base + chunk) * 32u + t;
    let in_bounds = inst < params.n_instances;
    let n_blocks = params.n_blocks;
    let n_padded = params.n_padded;
    let write_ok = inst < n_padded;

    var a00 = load_in(inst, 0u, in_bounds);  var a01 = load_in(inst, 1u, in_bounds);
    var a02 = load_in(inst, 2u, in_bounds);  var a03 = load_in(inst, 3u, in_bounds);
    var a04 = load_in(inst, 4u, in_bounds);  var a05 = load_in(inst, 5u, in_bounds);
    var a06 = load_in(inst, 6u, in_bounds);  var a07 = load_in(inst, 7u, in_bounds);
    var a08 = load_in(inst, 8u, in_bounds);  var a09 = load_in(inst, 9u, in_bounds);
    var a10 = load_in(inst, 10u, in_bounds); var a11 = load_in(inst, 11u, in_bounds);
    var a12 = load_in(inst, 12u, in_bounds); var a13 = load_in(inst, 13u, in_bounds);
    var a14 = load_in(inst, 14u, in_bounds); var a15 = load_in(inst, 15u, in_bounds);
    var a16 = load_in(inst, 16u, in_bounds); var a17 = load_in(inst, 17u, in_bounds);
    var a18 = load_in(inst, 18u, in_bounds); var a19 = load_in(inst, 19u, in_bounds);
    var a20 = load_in(inst, 20u, in_bounds); var a21 = load_in(inst, 21u, in_bounds);
    var a22 = load_in(inst, 22u, in_bounds); var a23 = load_in(inst, 23u, in_bounds);
    var a24 = load_in(inst, 24u, in_bounds);

    let zero = U64(0u, 0u);
    store_lanes4(0u, n_blocks, g, 0u,  4u, w32_base, tid, a00, a01, a02, a03);
    store_lanes4(0u, n_blocks, g, 4u,  4u, w32_base, tid, a04, a05, a06, a07);
    store_lanes4(0u, n_blocks, g, 8u,  4u, w32_base, tid, a08, a09, a10, a11);
    store_lanes4(0u, n_blocks, g, 12u, 4u, w32_base, tid, a12, a13, a14, a15);
    store_lanes4(0u, n_blocks, g, 16u, 4u, w32_base, tid, a16, a17, a18, a19);
    store_lanes4(0u, n_blocks, g, 20u, 4u, w32_base, tid, a20, a21, a22, a23);
    store_lanes4(0u, n_blocks, g, 24u, 1u, w32_base, tid, a24, zero, zero, zero);

    for (var seg: u32 = 0u; seg < 2u; seg = seg + 1u) {
        let r_start = seg * 12u;
        let r_end = r_start + 12u;
        for (var r: u32 = r_start; r < r_end; r = r + 1u) {
            let c0 = ux(ux(ux(ux(a00, a05), a10), a15), a20);
            let c1 = ux(ux(ux(ux(a01, a06), a11), a16), a21);
            let c2 = ux(ux(ux(ux(a02, a07), a12), a17), a22);
            let c3 = ux(ux(ux(ux(a03, a08), a13), a18), a23);
            let c4 = ux(ux(ux(ux(a04, a09), a14), a19), a24);

            let d0 = ux(c4, rlo(c1, 1u));
            let d1 = ux(c0, rlo(c2, 1u));
            let d2 = ux(c1, rlo(c3, 1u));
            let d3 = ux(c2, rlo(c4, 1u));
            let d4 = ux(c3, rlo(c0, 1u));

            let b00 = ux(a00, d0);
            let b10 = rlo(ux(a01, d1), 1u);
            let b20 = rhi(ux(a02, d2), 62u);
            let b05 = rlo(ux(a03, d3), 28u);
            let b15 = rlo(ux(a04, d4), 27u);

            let b16 = rhi(ux(a05, d0), 36u);
            let b01 = rhi(ux(a06, d1), 44u);
            let b11 = rlo(ux(a07, d2), 6u);
            let b21 = rhi(ux(a08, d3), 55u);
            let b06 = rlo(ux(a09, d4), 20u);

            let b07 = rlo(ux(a10, d0), 3u);
            let b17 = rlo(ux(a11, d1), 10u);
            let b02 = rhi(ux(a12, d2), 43u);
            let b12 = rlo(ux(a13, d3), 25u);
            let b22 = rhi(ux(a14, d4), 39u);

            let b23 = rhi(ux(a15, d0), 41u);
            let b08 = rhi(ux(a16, d1), 45u);
            let b18 = rlo(ux(a17, d2), 15u);
            let b03 = rlo(ux(a18, d3), 21u);
            let b13 = rlo(ux(a19, d4), 8u);

            let b14 = rlo(ux(a20, d0), 18u);
            let b24 = rlo(ux(a21, d1), 2u);
            let b09 = rhi(ux(a22, d2), 61u);
            let b19 = rhi(ux(a23, d3), 56u);
            let b04 = rlo(ux(a24, d4), 14u);

            let round = r + 1u;
            store_lanes4(round, n_blocks, g, 0u,  4u, w32_base, tid, b00, b01, b02, b03);
            store_lanes4(round, n_blocks, g, 4u,  4u, w32_base, tid, b04, b05, b06, b07);
            store_lanes4(round, n_blocks, g, 8u,  4u, w32_base, tid, b08, b09, b10, b11);
            store_lanes4(round, n_blocks, g, 12u, 4u, w32_base, tid, b12, b13, b14, b15);
            store_lanes4(round, n_blocks, g, 16u, 4u, w32_base, tid, b16, b17, b18, b19);
            store_lanes4(round, n_blocks, g, 20u, 4u, w32_base, tid, b20, b21, b22, b23);
            store_lanes4(round, n_blocks, g, 24u, 1u, w32_base, tid, b24, zero, zero, zero);

            a00 = ux(uc(b00, b01, b02), U64(RC_LO[r], RC_HI[r]));
            a01 = uc(b01, b02, b03); a02 = uc(b02, b03, b04); a03 = uc(b03, b04, b00); a04 = uc(b04, b00, b01);
            a05 = uc(b05, b06, b07); a06 = uc(b06, b07, b08); a07 = uc(b07, b08, b09); a08 = uc(b08, b09, b05); a09 = uc(b09, b05, b06);
            a10 = uc(b10, b11, b12); a11 = uc(b11, b12, b13); a12 = uc(b12, b13, b14); a13 = uc(b13, b14, b10); a14 = uc(b14, b10, b11);
            a15 = uc(b15, b16, b17); a16 = uc(b16, b17, b18); a17 = uc(b17, b18, b19); a18 = uc(b18, b19, b15); a19 = uc(b19, b15, b16);
            a20 = uc(b20, b21, b22); a21 = uc(b21, b22, b23); a22 = uc(b22, b23, b24); a23 = uc(b23, b24, b20); a24 = uc(b24, b20, b21);
        }
        if (write_ok) {
            if (seg == 0u) {
                store_committed_lane(25u, n_padded, inst, 0u,  a00); store_committed_lane(25u, n_padded, inst, 1u,  a01);
                store_committed_lane(25u, n_padded, inst, 2u,  a02); store_committed_lane(25u, n_padded, inst, 3u,  a03);
                store_committed_lane(25u, n_padded, inst, 4u,  a04); store_committed_lane(25u, n_padded, inst, 5u,  a05);
                store_committed_lane(25u, n_padded, inst, 6u,  a06); store_committed_lane(25u, n_padded, inst, 7u,  a07);
                store_committed_lane(25u, n_padded, inst, 8u,  a08); store_committed_lane(25u, n_padded, inst, 9u,  a09);
                store_committed_lane(25u, n_padded, inst, 10u, a10); store_committed_lane(25u, n_padded, inst, 11u, a11);
                store_committed_lane(25u, n_padded, inst, 12u, a12); store_committed_lane(25u, n_padded, inst, 13u, a13);
                store_committed_lane(25u, n_padded, inst, 14u, a14); store_committed_lane(25u, n_padded, inst, 15u, a15);
                store_committed_lane(25u, n_padded, inst, 16u, a16); store_committed_lane(25u, n_padded, inst, 17u, a17);
                store_committed_lane(25u, n_padded, inst, 18u, a18); store_committed_lane(25u, n_padded, inst, 19u, a19);
                store_committed_lane(25u, n_padded, inst, 20u, a20); store_committed_lane(25u, n_padded, inst, 21u, a21);
                store_committed_lane(25u, n_padded, inst, 22u, a22); store_committed_lane(25u, n_padded, inst, 23u, a23);
                store_committed_lane(25u, n_padded, inst, 24u, a24);
            } else {
                store_output_lane(n_padded, inst, 0u,  a00); store_output_lane(n_padded, inst, 1u,  a01);
                store_output_lane(n_padded, inst, 2u,  a02); store_output_lane(n_padded, inst, 3u,  a03);
                store_output_lane(n_padded, inst, 4u,  a04); store_output_lane(n_padded, inst, 5u,  a05);
                store_output_lane(n_padded, inst, 6u,  a06); store_output_lane(n_padded, inst, 7u,  a07);
                store_output_lane(n_padded, inst, 8u,  a08); store_output_lane(n_padded, inst, 9u,  a09);
                store_output_lane(n_padded, inst, 10u, a10); store_output_lane(n_padded, inst, 11u, a11);
                store_output_lane(n_padded, inst, 12u, a12); store_output_lane(n_padded, inst, 13u, a13);
                store_output_lane(n_padded, inst, 14u, a14); store_output_lane(n_padded, inst, 15u, a15);
                store_output_lane(n_padded, inst, 16u, a16); store_output_lane(n_padded, inst, 17u, a17);
                store_output_lane(n_padded, inst, 18u, a18); store_output_lane(n_padded, inst, 19u, a19);
                store_output_lane(n_padded, inst, 20u, a20); store_output_lane(n_padded, inst, 21u, a21);
                store_output_lane(n_padded, inst, 22u, a22); store_output_lane(n_padded, inst, 23u, a23);
                store_output_lane(n_padded, inst, 24u, a24);
            }
        }
    }
}

fn load_slab_word(round: u32, n_blocks: u32, g: u32, lane: u32, z: u32, w_col: u32) -> u32 {
    if (round < 9u) {
        return slab0[(round * n_blocks + g) * 25600u + (lane * 64u + z) * 16u + w_col];
    } else if (round < 17u) {
        return slab1[((round - 9u) * n_blocks + g) * 25600u + (lane * 64u + z) * 16u + w_col];
    } else {
        return slab2[((round - 17u) * n_blocks + g) * 25600u + (lane * 64u + z) * 16u + w_col];
    }
}

// Ultra-fast 5-lane row-shared 8x32-butterfly bit-untranspose from bit-sliced witness slab -> lane-major F64 output!
// Uses the exact inverse 3-stage 8x32 butterfly (4 LDS reads/thread instead of 32 -> 8x faster than bit-by-bit!)
// Reads each slab lane ONLY ONCE, applying bit-sliced `chi + RC[round-1]` across all 5 lanes of row `y` in registers.
// Dispatch: `(n_blocks * 2, 5, 1)` with `@workgroup_size(256)` — 100% coalesced reads AND writes!
fn butterfly_untranspose_lane(chunk: u32, t: u32, z_load: u32, c_load: u32, tid: u32, a_lo: u32, a_hi: u32) -> vec2<u32> {
    // Store both halves (`0..255` = lo, `256..511` = hi) into `s_data[0..512]`
    // Wait: `z_load = tid >> 3` (0..31), `c_load = tid & 7` (0..7)
    s_data[c_load * 32u + z_load] = a_lo;
    s_data[256u + c_load * 32u + z_load] = a_hi;
    workgroupBarrier();

    // 64 threads (`tid < 64`) transpose ALL 8 chunks x 4 z-groups x 2 halves = 64 8x32 butterflies!
    if (tid < 64u) {
        let tr_base = tid * 8u;
        var x0 = s_data[tr_base + 0u]; var x1 = s_data[tr_base + 1u];
        var x2 = s_data[tr_base + 2u]; var x3 = s_data[tr_base + 3u];
        var x4 = s_data[tr_base + 4u]; var x5 = s_data[tr_base + 5u];
        var x6 = s_data[tr_base + 6u]; var x7 = s_data[tr_base + 7u];

        var tmp: u32;
        tmp = ((x0 >> 1u) ^ x1) & 0x55555555u; x1 ^= tmp; x0 ^= (tmp << 1u);
        tmp = ((x2 >> 1u) ^ x3) & 0x55555555u; x3 ^= tmp; x2 ^= (tmp << 1u);
        tmp = ((x4 >> 1u) ^ x5) & 0x55555555u; x5 ^= tmp; x4 ^= (tmp << 1u);
        tmp = ((x6 >> 1u) ^ x7) & 0x55555555u; x7 ^= tmp; x6 ^= (tmp << 1u);

        tmp = ((x0 >> 2u) ^ x2) & 0x33333333u; x2 ^= tmp; x0 ^= (tmp << 2u);
        tmp = ((x1 >> 2u) ^ x3) & 0x33333333u; x3 ^= tmp; x1 ^= (tmp << 2u);
        tmp = ((x4 >> 2u) ^ x6) & 0x33333333u; x6 ^= tmp; x4 ^= (tmp << 2u);
        tmp = ((x5 >> 2u) ^ x7) & 0x33333333u; x7 ^= tmp; x5 ^= (tmp << 2u);

        tmp = ((x0 >> 4u) ^ x4) & 0x0f0f0f0fu; x4 ^= tmp; x0 ^= (tmp << 4u);
        tmp = ((x1 >> 4u) ^ x5) & 0x0f0f0f0fu; x5 ^= tmp; x1 ^= (tmp << 4u);
        tmp = ((x2 >> 4u) ^ x6) & 0x0f0f0f0fu; x6 ^= tmp; x2 ^= (tmp << 4u);
        tmp = ((x3 >> 4u) ^ x7) & 0x0f0f0f0fu; x7 ^= tmp; x3 ^= (tmp << 4u);

        s_data[tr_base + 0u] = x0; s_data[tr_base + 1u] = x1;
        s_data[tr_base + 2u] = x2; s_data[tr_base + 3u] = x3;
        s_data[tr_base + 4u] = x4; s_data[tr_base + 5u] = x5;
        s_data[tr_base + 6u] = x6; s_data[tr_base + 7u] = x7;
    }
    workgroupBarrier();

    let t_lo = t & 7u;
    let shift = (t >> 3u) * 8u;
    let lo_v = pack_transposed(chunk * 32u + t_lo, shift);
    let hi_v = pack_transposed(256u + chunk * 32u + t_lo, shift);
    workgroupBarrier();
    return vec2<u32>(lo_v, hi_v);
}

@compute @workgroup_size(256)
fn extract_e2e_round(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let g = wid.x >> 1u;
    let half_blk = wid.x & 1u;
    let y = wid.y; // 0..4 (handles all 5 lanes `y*5 + 0..4`!)
    let y_lane = y * 5u;

    let round = params.n_instances;
    let n_blocks = params.n_blocks;
    let dst_slot_base = params.depth;
    let n_padded = params.n_padded;

    let z_load = tid >> 3u;       // 0..31
    let c_load = tid & 7u;        // 0..7
    let w_col_load = half_blk * 8u + c_load;

    let chunk = tid >> 5u;        // 0..7
    let t = tid & 31u;            // 0..31
    let inst = g * 512u + (half_blk * 8u + chunk) * 32u + t;

    // Load lo half (`z = 0..31`) & hi half (`z = 32..63`) for all 5 lanes of row `y`!
    let w0l = load_slab_word(round, n_blocks, g, y_lane + 0u, z_load, w_col_load);
    let w1l = load_slab_word(round, n_blocks, g, y_lane + 1u, z_load, w_col_load);
    let w2l = load_slab_word(round, n_blocks, g, y_lane + 2u, z_load, w_col_load);
    let w3l = load_slab_word(round, n_blocks, g, y_lane + 3u, z_load, w_col_load);
    let w4l = load_slab_word(round, n_blocks, g, y_lane + 4u, z_load, w_col_load);

    let w0h = load_slab_word(round, n_blocks, g, y_lane + 0u, 32u + z_load, w_col_load);
    let w1h = load_slab_word(round, n_blocks, g, y_lane + 1u, 32u + z_load, w_col_load);
    let w2h = load_slab_word(round, n_blocks, g, y_lane + 2u, 32u + z_load, w_col_load);
    let w3h = load_slab_word(round, n_blocks, g, y_lane + 3u, 32u + z_load, w_col_load);
    let w4h = load_slab_word(round, n_blocks, g, y_lane + 4u, 32u + z_load, w_col_load);

    var a0l = w0l; var a1l = w1l; var a2l = w2l; var a3l = w3l; var a4l = w4l;
    var a0h = w0h; var a1h = w1h; var a2h = w2h; var a3h = w3h; var a4h = w4h;
    if (round > 0u) {
        a0l = w0l ^ ((~w1l) & w2l); a1l = w1l ^ ((~w2l) & w3l); a2l = w2l ^ ((~w3l) & w4l);
        a3l = w3l ^ ((~w4l) & w0l); a4l = w4l ^ ((~w0l) & w1l);
        a0h = w0h ^ ((~w1h) & w2h); a1h = w1h ^ ((~w2h) & w3h); a2h = w2h ^ ((~w3h) & w4h);
        a3h = w3h ^ ((~w4h) & w0h); a4h = w4h ^ ((~w0h) & w1h);
        if (y == 0u) {
            if (((RC_LO[round - 1u] >> z_load) & 1u) != 0u) { a0l ^= 0xffffffffu; }
            if (((RC_HI[round - 1u] >> z_load) & 1u) != 0u) { a0h ^= 0xffffffffu; }
        }
    }

    // Batch 4 lanes (`a0..a3`) into 100% full 256-thread 8x32 butterfly (`2,048` u32s = 8 KiB LDS)!
    let slot = c_load * 32u + z_load;
    s_data[0u * 256u + slot] = a0l; s_data[1u * 256u + slot] = a0h;
    s_data[2u * 256u + slot] = a1l; s_data[3u * 256u + slot] = a1h;
    s_data[4u * 256u + slot] = a2l; s_data[5u * 256u + slot] = a2h;
    s_data[6u * 256u + slot] = a3l; s_data[7u * 256u + slot] = a3h;
    workgroupBarrier();

    let tr_base = tid * 8u;
    var x0 = s_data[tr_base + 0u]; var x1 = s_data[tr_base + 1u];
    var x2 = s_data[tr_base + 2u]; var x3 = s_data[tr_base + 3u];
    var x4 = s_data[tr_base + 4u]; var x5 = s_data[tr_base + 5u];
    var x6 = s_data[tr_base + 6u]; var x7 = s_data[tr_base + 7u];

    var tmp: u32;
    tmp = ((x0 >> 1u) ^ x1) & 0x55555555u; x1 ^= tmp; x0 ^= (tmp << 1u);
    tmp = ((x2 >> 1u) ^ x3) & 0x55555555u; x3 ^= tmp; x2 ^= (tmp << 1u);
    tmp = ((x4 >> 1u) ^ x5) & 0x55555555u; x5 ^= tmp; x4 ^= (tmp << 1u);
    tmp = ((x6 >> 1u) ^ x7) & 0x55555555u; x7 ^= tmp; x6 ^= (tmp << 1u);

    tmp = ((x0 >> 2u) ^ x2) & 0x33333333u; x2 ^= tmp; x0 ^= (tmp << 2u);
    tmp = ((x1 >> 2u) ^ x3) & 0x33333333u; x3 ^= tmp; x1 ^= (tmp << 2u);
    tmp = ((x4 >> 2u) ^ x6) & 0x33333333u; x6 ^= tmp; x4 ^= (tmp << 2u);
    tmp = ((x5 >> 2u) ^ x7) & 0x33333333u; x7 ^= tmp; x5 ^= (tmp << 2u);

    tmp = ((x0 >> 4u) ^ x4) & 0x0f0f0f0fu; x4 ^= tmp; x0 ^= (tmp << 4u);
    tmp = ((x1 >> 4u) ^ x5) & 0x0f0f0f0fu; x5 ^= tmp; x1 ^= (tmp << 4u);
    tmp = ((x2 >> 4u) ^ x6) & 0x0f0f0f0fu; x6 ^= tmp; x2 ^= (tmp << 4u);
    tmp = ((x3 >> 4u) ^ x7) & 0x0f0f0f0fu; x7 ^= tmp; x3 ^= (tmp << 4u);

    s_data[tr_base + 0u] = x0; s_data[tr_base + 1u] = x1;
    s_data[tr_base + 2u] = x2; s_data[tr_base + 3u] = x3;
    s_data[tr_base + 4u] = x4; s_data[tr_base + 5u] = x5;
    s_data[tr_base + 6u] = x6; s_data[tr_base + 7u] = x7;
    workgroupBarrier();

    let t_lo = t & 7u;
    let shift = (t >> 3u) * 8u;
    let cb = chunk * 32u + t_lo;
    let v0 = vec2<u32>(pack_transposed(0u * 256u + cb, shift), pack_transposed(1u * 256u + cb, shift));
    let v1 = vec2<u32>(pack_transposed(2u * 256u + cb, shift), pack_transposed(3u * 256u + cb, shift));
    let v2 = vec2<u32>(pack_transposed(4u * 256u + cb, shift), pack_transposed(5u * 256u + cb, shift));
    let v3 = vec2<u32>(pack_transposed(6u * 256u + cb, shift), pack_transposed(7u * 256u + cb, shift));
    workgroupBarrier();

    let v4 = butterfly_untranspose_lane(chunk, t, z_load, c_load, tid, a4l, a4h);

    if (inst < n_padded) {
        committed_out[(dst_slot_base + y_lane + 0u) * n_padded + inst] = v0;
        committed_out[(dst_slot_base + y_lane + 1u) * n_padded + inst] = v1;
        committed_out[(dst_slot_base + y_lane + 2u) * n_padded + inst] = v2;
        committed_out[(dst_slot_base + y_lane + 3u) * n_padded + inst] = v3;
        committed_out[(dst_slot_base + y_lane + 4u) * n_padded + inst] = v4;
    }
}
