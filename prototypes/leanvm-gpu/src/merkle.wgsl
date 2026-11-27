// Portable WebGPU (WGSL) Ethereum Keccak-256 Merkle Tree Builder matching EF `leanVM` `pcs/src/merkle.rs`.
//
// Two entry points:
// 1. `hash_leaves`: hashes each codeword row `zeros(leaf_words - row_words) || row_i` using the
//    precomputed `zero_prefix_state` for whole leading 17-word (136-byte) zero blocks, plus
//    unrolled constant-rotation Keccak-f[1600].
// 2. `hash_level`: hashes consecutive pairs of 32-byte digests `(left || right)` -> 32-byte parent
//    digest in 1 unrolled Keccak-f[1600] permutation per node.

struct LeafParams {
    n_leaves: u32,
    row_words: u32,
    pad_words: u32,   // (leaf_words - row_words) % 17
    rem_words: u32,   // pad_words + row_words
}

@group(0) @binding(0) var<uniform> l_params: LeafParams;
@group(0) @binding(1) var<storage, read> init_state: array<vec2<u32>>; // 25 u64s = zero_prefix_state
@group(0) @binding(2) var<storage, read> cw_rows: array<vec2<u32>>;    // n_leaves * row_words F64s
@group(0) @binding(3) var<storage, read_write> out_digests: array<vec2<u32>>; // n_leaves * 4 u64s

struct LevelParams {
    n_parents: u32,
    src_off: u32, // offset in digests (32B units) into child_digests / flat_tree
    dst_off: u32, // offset in digests (32B units) into parent_digests / flat_tree
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> lv_params: LevelParams;
@group(0) @binding(1) var<storage, read> child_digests: array<vec2<u32>>;      // 2 * n_parents * 4 u64s
@group(0) @binding(2) var<storage, read_write> parent_digests: array<vec2<u32>>; // n_parents * 4 u64s
@group(0) @binding(3) var<storage, read_write> flat_tree: array<vec2<u32>>;      // single-pass CutTree buffer!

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

fn rlo(x: vec2<u32>, r: u32) -> vec2<u32> {
    let nr = 32u - r;
    return vec2<u32>((x.x << r) | (x.y >> nr), (x.y << r) | (x.x >> nr));
}

fn rhi(x: vec2<u32>, r: u32) -> vec2<u32> {
    let s = r - 32u;
    let ns = 32u - s;
    return vec2<u32>((x.y << s) | (x.x >> ns), (x.x << s) | (x.y >> ns));
}

fn chi(a: vec2<u32>, b: vec2<u32>, c: vec2<u32>) -> vec2<u32> {
    return a ^ ((~b) & c);
}

fn keccak_f(s: ptr<function, array<vec2<u32>, 25>>) {
    var a00 = (*s)[0];  var a01 = (*s)[1];  var a02 = (*s)[2];  var a03 = (*s)[3];  var a04 = (*s)[4];
    var a05 = (*s)[5];  var a06 = (*s)[6];  var a07 = (*s)[7];  var a08 = (*s)[8];  var a09 = (*s)[9];
    var a10 = (*s)[10]; var a11 = (*s)[11]; var a12 = (*s)[12]; var a13 = (*s)[13]; var a14 = (*s)[14];
    var a15 = (*s)[15]; var a16 = (*s)[16]; var a17 = (*s)[17]; var a18 = (*s)[18]; var a19 = (*s)[19];
    var a20 = (*s)[20]; var a21 = (*s)[21]; var a22 = (*s)[22]; var a23 = (*s)[23]; var a24 = (*s)[24];

    for (var r: u32 = 0u; r < 24u; r = r + 1u) {
        let c0 = a00 ^ a05 ^ a10 ^ a15 ^ a20;
        let c1 = a01 ^ a06 ^ a11 ^ a16 ^ a21;
        let c2 = a02 ^ a07 ^ a12 ^ a17 ^ a22;
        let c3 = a03 ^ a08 ^ a13 ^ a18 ^ a23;
        let c4 = a04 ^ a09 ^ a14 ^ a19 ^ a24;

        let d0 = c4 ^ rlo(c1, 1u);
        let d1 = c0 ^ rlo(c2, 1u);
        let d2 = c1 ^ rlo(c3, 1u);
        let d3 = c2 ^ rlo(c4, 1u);
        let d4 = c3 ^ rlo(c0, 1u);

        let b00 = a00 ^ d0;
        let b10 = rlo(a01 ^ d1, 1u);
        let b20 = rhi(a02 ^ d2, 62u);
        let b05 = rlo(a03 ^ d3, 28u);
        let b15 = rlo(a04 ^ d4, 27u);

        let b16 = rhi(a05 ^ d0, 36u);
        let b01 = rhi(a06 ^ d1, 44u);
        let b11 = rlo(a07 ^ d2, 6u);
        let b21 = rhi(a08 ^ d3, 55u);
        let b06 = rlo(a09 ^ d4, 20u);

        let b07 = rlo(a10 ^ d0, 3u);
        let b17 = rlo(a11 ^ d1, 10u);
        let b02 = rhi(a12 ^ d2, 43u);
        let b12 = rlo(a13 ^ d3, 25u);
        let b22 = rhi(a14 ^ d4, 39u);

        let b23 = rhi(a15 ^ d0, 41u);
        let b08 = rhi(a16 ^ d1, 45u);
        let b18 = rlo(a17 ^ d2, 15u);
        let b03 = rlo(a18 ^ d3, 21u);
        let b13 = rlo(a19 ^ d4, 8u);

        let b14 = rlo(a20 ^ d0, 18u);
        let b24 = rlo(a21 ^ d1, 2u);
        let b09 = rhi(a22 ^ d2, 61u);
        let b19 = rhi(a23 ^ d3, 56u);
        let b04 = rlo(a24 ^ d4, 14u);

        a00 = chi(b00, b01, b02) ^ vec2<u32>(RC_LO[r], RC_HI[r]);
        a01 = chi(b01, b02, b03);
        a02 = chi(b02, b03, b04);
        a03 = chi(b03, b04, b00);
        a04 = chi(b04, b00, b01);

        a05 = chi(b05, b06, b07);
        a06 = chi(b06, b07, b08);
        a07 = chi(b07, b08, b09);
        a08 = chi(b08, b09, b05);
        a09 = chi(b09, b05, b06);

        a10 = chi(b10, b11, b12);
        a11 = chi(b11, b12, b13);
        a12 = chi(b12, b13, b14);
        a13 = chi(b13, b14, b10);
        a14 = chi(b14, b10, b11);

        a15 = chi(b15, b16, b17);
        a16 = chi(b16, b17, b18);
        a17 = chi(b17, b18, b19);
        a18 = chi(b18, b19, b15);
        a19 = chi(b19, b15, b16);

        a20 = chi(b20, b21, b22);
        a21 = chi(b21, b22, b23);
        a22 = chi(b22, b23, b24);
        a23 = chi(b23, b24, b20);
        a24 = chi(b24, b20, b21);
    }

    (*s)[0]  = a00; (*s)[1]  = a01; (*s)[2]  = a02; (*s)[3]  = a03; (*s)[4]  = a04;
    (*s)[5]  = a05; (*s)[6]  = a06; (*s)[7]  = a07; (*s)[8]  = a08; (*s)[9]  = a09;
    (*s)[10] = a10; (*s)[11] = a11; (*s)[12] = a12; (*s)[13] = a13; (*s)[14] = a14;
    (*s)[15] = a15; (*s)[16] = a16; (*s)[17] = a17; (*s)[18] = a18; (*s)[19] = a19;
    (*s)[20] = a20; (*s)[21] = a21; (*s)[22] = a22; (*s)[23] = a23; (*s)[24] = a24;
}

@compute @workgroup_size(128)
fn hash_leaves(@builtin(global_invocation_id) gid: vec3<u32>) {
    let leaf = gid.x;
    if (leaf >= l_params.n_leaves) {
        return;
    }
    let row_words = l_params.row_words;
    let pad_words = l_params.pad_words;
    let rem_words = l_params.rem_words;
    let row_base = leaf * row_words;

    var st: array<vec2<u32>, 25>;
    for (var i: u32 = 0u; i < 25u; i = i + 1u) {
        st[i] = init_state[i];
    }

    // Absorb all full 17-word (136-byte) blocks
    var w: u32 = 0u;
    loop {
        if (w + 17u > rem_words) {
            break;
        }
        for (var i: u32 = 0u; i < 17u; i = i + 1u) {
            let idx = w + i;
            if (idx >= pad_words) {
                st[i] ^= cw_rows[row_base + (idx - pad_words)];
            }
        }
        keccak_f(&st);
        w = w + 17u;
    }

    // Absorb final partial block + Ethereum Keccak-256 `10*1` padding (0x01 ... 0x80)
    let tail = rem_words - w;
    for (var i: u32 = 0u; i < tail; i = i + 1u) {
        let idx = w + i;
        if (idx >= pad_words) {
            st[i] ^= cw_rows[row_base + (idx - pad_words)];
        }
    }
    st[tail] ^= vec2<u32>(0x00000001u, 0x00000000u);
    st[16] ^= vec2<u32>(0x00000000u, 0x80000000u);
    keccak_f(&st);

    let out_base = leaf * 4u;
    out_digests[out_base + 0u] = st[0];
    out_digests[out_base + 1u] = st[1];
    out_digests[out_base + 2u] = st[2];
    out_digests[out_base + 3u] = st[3];
}

@compute @workgroup_size(128)
fn hash_level(@builtin(global_invocation_id) gid: vec3<u32>) {
    let node = gid.x;
    if (node >= lv_params.n_parents) {
        return;
    }
    let cbase = (lv_params.src_off + node * 2u) * 4u;
    var st: array<vec2<u32>, 25>;
    st[0] = child_digests[cbase + 0u];
    st[1] = child_digests[cbase + 1u];
    st[2] = child_digests[cbase + 2u];
    st[3] = child_digests[cbase + 3u];
    st[4] = child_digests[cbase + 4u];
    st[5] = child_digests[cbase + 5u];
    st[6] = child_digests[cbase + 6u];
    st[7] = child_digests[cbase + 7u];
    st[8] = vec2<u32>(0x00000001u, 0x00000000u);
    for (var i: u32 = 9u; i < 16u; i = i + 1u) {
        st[i] = vec2<u32>(0u, 0u);
    }
    st[16] = vec2<u32>(0x00000000u, 0x80000000u);
    for (var i: u32 = 17u; i < 25u; i = i + 1u) {
        st[i] = vec2<u32>(0u, 0u);
    }
    keccak_f(&st);

    let obase = (lv_params.dst_off + node) * 4u;
    parent_digests[obase + 0u] = st[0];
    parent_digests[obase + 1u] = st[1];
    parent_digests[obase + 2u] = st[2];
    parent_digests[obase + 3u] = st[3];
}

// Single-buffer CutTree internal level (`src_off` and `dst_off` are disjoint ranges inside `flat_tree`).
// Lets ALL Merkle levels run in ONE single ComputePass + ONE single DMA readback!
@compute @workgroup_size(128)
fn hash_level_flat(@builtin(global_invocation_id) gid: vec3<u32>) {
    let node = gid.x;
    if (node >= lv_params.n_parents) {
        return;
    }
    let cbase = (lv_params.src_off + node * 2u) * 4u;
    var st: array<vec2<u32>, 25>;
    st[0] = flat_tree[cbase + 0u];
    st[1] = flat_tree[cbase + 1u];
    st[2] = flat_tree[cbase + 2u];
    st[3] = flat_tree[cbase + 3u];
    st[4] = flat_tree[cbase + 4u];
    st[5] = flat_tree[cbase + 5u];
    st[6] = flat_tree[cbase + 6u];
    st[7] = flat_tree[cbase + 7u];
    st[8] = vec2<u32>(0x00000001u, 0x00000000u);
    for (var i: u32 = 9u; i < 16u; i = i + 1u) {
        st[i] = vec2<u32>(0u, 0u);
    }
    st[16] = vec2<u32>(0x00000000u, 0x80000000u);
    for (var i: u32 = 17u; i < 25u; i = i + 1u) {
        st[i] = vec2<u32>(0u, 0u);
    }
    keccak_f(&st);

    let obase = (lv_params.dst_off + node) * 4u;
    flat_tree[obase + 0u] = st[0];
    flat_tree[obase + 1u] = st[1];
    flat_tree[obase + 2u] = st[2];
    flat_tree[obase + 3u] = st[3];
}
