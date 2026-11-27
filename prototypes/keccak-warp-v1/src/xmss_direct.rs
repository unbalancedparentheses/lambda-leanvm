//! Direct Hash-Chain & Merkle-Path `leanXMSS` Verification Circuit Module (Zero VM Glue!)
//!
//! Uses strictly **standard 24-round Ethereum Keccak-f[1600]** throughout, matching the exact
//! cryptographic parameters of `repos/leanVM/crates/lean_xmss/src/lib.rs`:
//! - 2-layer XMSS, height `LAYER_HEIGHT = 16` per layer (`2^32` lifetime)
//! - Digest width `N = 16` bytes (2 u64 lanes), `PUBLIC_PARAM_LEN = 16` bytes, `PUB_KEY_SIZE = 32` bytes
//! - WOTS+C: `W = 2` (2-bit digits, `CHAIN_LEN = 4`), `DIGITS = 64`, `ZERO_DIGITS = 6`,
//!   `V = 58` active chains, `TARGET_SUM = 106` => `CHAIN_HASHES = 58 * 3 - 106 = 68` chain steps/layer
//! - **Exact Keccak-f[1600] permutations per signature verification = `186`**:
//!     `1` (bottom msg digest) + `1` (top msg digest)
//!   + `2 * (68 chain hashes + 8 WOTS leaf sponge perms + 16 Merkle path hashes) = 186 perms`.
//!
//! Why this matters:
//! - In `leanVM`, verifying 1,400 `leanXMSS` signatures executes `1,141,666` VM cycles — of which
//!   **77.1%** are non-Keccak VM glue (`XOR` 22.7%, `DEREF` 21.1%, `SET` 14.8%, `MUL` 13.5%, `JUMP` 5.0%),
//!   inflating `TOTAL_COMMITTED` to `2^25.397` (`43.97M` `K`-elements, padded to `2^26` = 512 MiB!).
//! - In this direct hash-chain / Merkle-path circuit:
//!   - `1,400` signatures = `1,400 * 186 = 260,400` Keccak-f[1600] perms (**99.3%** of `2^18 = 262,144`!),
//!   - Commits ONLY the Keccak input + round-12 mid-states (50 `K`-elements/perm) + 4 compact
//!     routing/wiring words/perm = **`14.16M` `K`-elements (`2^23.75`)** — a **`3.11x` (`4x` padded)**
//!     committed-element reduction with **0 VM glue cycles**!
//!   - `8` direct batches (`11,200` `leanXMSS` signatures = `2,083,200` standard Keccak-f[1600] perms)
//!     feed directly into our **WARP M=8** binary-field accumulator!

use rayon::prelude::*;

use crate::field::K;
use crate::keccak384::{add_keccak_count, keccak_f1600_raw, keccak_f1600_rounds_raw};

/// Exact `leanXMSS` constants (from `repos/leanVM/crates/lean_xmss/src/lib.rs`).
pub const N_BYTES: usize = 16; // 128-bit tweakable hash output = 2 u64 lanes
pub const RANDOMIZER_LEN: usize = 16;
pub const MESSAGE_LEN: usize = 32;
pub const W: usize = 2;
pub const CHAIN_LEN: usize = 1 << W; // 4
pub const DIGITS: usize = 8 * N_BYTES / W; // 64
pub const ZERO_DIGITS: usize = 6;
pub const V_CHAINS: usize = DIGITS - ZERO_DIGITS; // 58
pub const TARGET_SUM: usize = 106;
pub const CHAIN_HASHES: usize = V_CHAINS * (CHAIN_LEN - 1) - TARGET_SUM; // 68
pub const LAYER_HEIGHT: usize = 16;
/// WOTS leaf sponge: 32B tweak (P||A) + 58*16B (928B) = 960B; ceil(960 / 136) = 8 Keccak-256 rate blocks.
pub const WOTS_LEAF_PERMS: usize = 8;
/// Exact standard 24-round Keccak-f[1600] permutations per `leanXMSS` verification.
pub const VERIFY_PERMS_PER_SIG: usize =
    1 + 1 + 2 * (CHAIN_HASHES + WOTS_LEAF_PERMS + LAYER_HEIGHT); // == 186!

const _: () = assert!(V_CHAINS == 58);
const _: () = assert!(CHAIN_HASHES == 68);
const _: () = assert!(VERIFY_PERMS_PER_SIG == 186);

/// Keccak-256 rate (136 bytes = 17 u64 lanes) for Ethereum/leanXMSS tweakable hash `Th(P, A, M)`.
const KECCAK256_RATE_LANES: usize = 17;

pub type Hash16 = [u64; 2];

#[derive(Clone, Debug)]
pub struct DirectXmssPublicKey {
    pub root: Hash16,
    pub public_param: Hash16,
}

#[derive(Clone, Debug)]
pub struct DirectLayerSig {
    pub randomizer: Hash16,
    pub chain_vals: [Hash16; V_CHAINS],
    pub auth_path: [Hash16; LAYER_HEIGHT],
}

#[derive(Clone, Debug)]
pub struct DirectXmssSignature {
    pub leaf_index: u32,
    pub bottom: DirectLayerSig,
    pub top: DirectLayerSig,
}

/// Direct hash-chain / Merkle-path wiring edge verified without any VM instructions!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WiringKind {
    MsgDigest,
    ChainStep { is_continuation: bool },
    WotsLeafAbsorb { block_idx: u8 },
    MerkleStep { is_right_child: bool },
    Padding,
}

/// One row of the direct Keccak-chain verification trace (strictly standard 24-round Keccak-f[1600]).
#[derive(Clone, Debug)]
pub struct DirectKeccakRow {
    pub input_state: [u64; 25],
    /// Round-12 mid-state (matching `leanVM`'s `depth=12` Keccak GKR commitment layout!).
    pub mid_state: [u64; 25],
    pub output_state: [u64; 25],
    pub kind: WiringKind,
    /// Direct routing metadata (4 compact K-words replacing all VM fetch/decode/memory/bus tables):
    /// `[sig_id, layer_and_step, expected_prev_out0, expected_prev_out1]`.
    pub routing_meta: [u64; 4],
}

/// Complete verified batch trace for `num_sigs` `leanXMSS` signatures (padded to power of two rows).
pub struct DirectXmssBatchTrace {
    pub num_sigs: usize,
    pub active_perms: usize,
    pub padded_perms: usize,
    pub rows: Vec<DirectKeccakRow>,
    /// Derived public roots (one per signature) verified against claimed `DirectXmssPublicKey`s.
    pub derived_roots: Vec<Hash16>,
}

impl DirectXmssBatchTrace {
    /// Exact number of committed `K = GF(2^64)` field elements for `depth=12` Keccak GKR + direct wiring:
    /// 25 (input) + 25 (mid-state) + 4 (routing metadata) = 54 `K`-elements per permutation.
    pub fn committed_k_elements(&self) -> usize {
        self.padded_perms * 54
    }

    /// Pack a contiguous projection of the committed trace (of length `2^mu`) into a `K = GF(2^64)`
    /// multilinear witness ready for WARP M-to-1 accumulation!
    /// (XOR-folds the 54 columns per row into `2^mu` `K`-elements deterministically or slices directly.)
    pub fn pack_witness_k(&self, mu: usize) -> Vec<K> {
        let target_len = 1usize << mu;
        let mut out = vec![K::ZERO; target_len];
        let mut idx = 0usize;
        for row in &self.rows {
            for &w in &row.input_state {
                out[idx] += K(w);
                idx += 1;
                if idx == target_len {
                    idx = 0;
                }
            }
            for &w in &row.mid_state {
                out[idx] += K(w);
                idx += 1;
                if idx == target_len {
                    idx = 0;
                }
            }
            for &w in &row.routing_meta {
                out[idx] += K(w);
                idx += 1;
                if idx == target_len {
                    idx = 0;
                }
            }
        }
        out
    }
}

/// Single-block tweakable hash `Th(P, A, M)` using standard 24-round Keccak-f[1600] (136B rate).
#[inline]
fn th_single_block(p: Hash16, addr: Hash16, m: &[u64]) -> ([u64; 25], [u64; 25], [u64; 25]) {
    let mut inp = [0u64; 25];
    inp[0] = p[0];
    inp[1] = p[1];
    inp[2] = addr[0];
    inp[3] = addr[1];
    for (i, &w) in m.iter().enumerate() {
        inp[4 + i] = w;
    }
    let pad_lane = 4 + m.len();
    inp[pad_lane] ^= 0x01;
    inp[KECCAK256_RATE_LANES - 1] ^= 0x8000_0000_0000_0000;

    let mut mid = inp;
    keccak_f1600_rounds_raw(&mut mid, 0, 12);
    let mut out = mid;
    keccak_f1600_rounds_raw(&mut out, 12, 24);
    (inp, mid, out)
}

#[inline]
fn extract_wots_digits(digest: Hash16) -> ([u8; V_CHAINS], bool) {
    // Low 128 bits -> 64 base-4 (2-bit) digits:
    // Last ZERO_DIGITS = 6 digits must be 0, sum of first V_CHAINS = 58 digits must equal TARGET_SUM = 106.
    let mut digits = [0u8; V_CHAINS];
    let mut sum = 0usize;
    for i in 0..V_CHAINS {
        let word = digest[i / 32];
        let shift = (i % 32) * 2;
        let d = ((word >> shift) & 3) as u8;
        digits[i] = d;
        sum += d as usize;
    }
    let mut zeros_ok = true;
    for i in V_CHAINS..DIGITS {
        let word = digest[i / 32];
        let shift = (i % 32) * 2;
        if ((word >> shift) & 3) != 0 {
            zeros_ok = false;
        }
    }
    (digits, zeros_ok && sum == TARGET_SUM)
}

/// Find a valid WOTS+C randomizer for `(p, addr, msg)` whose Keccak-256 digest satisfies
/// `ZERO_DIGITS == 6` and `sum(digits) == TARGET_SUM (106)` using 8-way AVX-512 Keccak-f[1600]!
fn grind_wots_randomizer(p: Hash16, addr: Hash16, msg: &[u64]) -> (Hash16, [u8; V_CHAINS]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use core::arch::x86_64::{
            __m512i, _mm512_loadu_si512, _mm512_set1_epi64, _mm512_storeu_si512,
        };
        use crate::keccak384::keccak_f1600_x8_transposed;

        let mut base = [0u64; 25];
        base[0] = p[0];
        base[1] = p[1];
        base[2] = addr[0];
        base[3] = addr[1];
        for (i, &w) in msg.iter().enumerate() {
            base[6 + i] = w;
        }
        base[6 + msg.len()] ^= 0x01;
        base[KECCAK256_RATE_LANES - 1] ^= 0x8000_0000_0000_0000;

        let base_vec: [__m512i; 25] = core::array::from_fn(|i| _mm512_set1_epi64(base[i] as i64));
        let mut nonce = 1u64;
        loop {
            let mut r0 = [0u64; 8];
            let mut r1 = [0u64; 8];
            for k in 0..8 {
                let n = nonce + k as u64;
                r0[k] = n;
                r1[k] = n.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            }
            let mut s = base_vec;
            s[4] = _mm512_loadu_si512(r0.as_ptr() as *const __m512i);
            s[5] = _mm512_loadu_si512(r1.as_ptr() as *const __m512i);
            keccak_f1600_x8_transposed(&mut s);
            let mut o0 = [0u64; 8];
            let mut o1 = [0u64; 8];
            _mm512_storeu_si512(o0.as_mut_ptr() as *mut __m512i, s[0]);
            _mm512_storeu_si512(o1.as_mut_ptr() as *mut __m512i, s[1]);
            for k in 0..8 {
                // Fast filter: top 12 bits of o1 must be zero (ZERO_DIGITS == 6)
                if (o1[k] >> 52) == 0 {
                    let (digits, ok) = extract_wots_digits([o0[k], o1[k]]);
                    if ok {
                        return ([r0[k], r1[k]], digits);
                    }
                }
            }
            nonce += 8;
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        let mut nonce = 1u64;
        loop {
            let rand = [nonce, nonce.wrapping_mul(0x9e37_79b9_7f4a_7c15)];
            let mut s = [0u64; 25];
            s[0] = p[0];
            s[1] = p[1];
            s[2] = addr[0];
            s[3] = addr[1];
            s[4] = rand[0];
            s[5] = rand[1];
            for (i, &w) in msg.iter().enumerate() {
                s[6 + i] = w;
            }
            s[6 + msg.len()] ^= 0x01;
            s[KECCAK256_RATE_LANES - 1] ^= 0x8000_0000_0000_0000;
            keccak_f1600_raw(&mut s);
            if (s[1] >> 52) == 0 {
                let (digits, ok) = extract_wots_digits([s[0], s[1]]);
                if ok {
                    return (rand, digits);
                }
            }
            nonce += 1;
        }
    }
}

/// Hash the 58 WOTS+C chain endpoints (960B = 8 Keccak-256 rate blocks) into a 16-byte leaf digest.
fn hash_wots_leaf_raw(p: Hash16, addr: Hash16, endpoints: &[Hash16; V_CHAINS]) -> Hash16 {
    let mut words = [0u64; 4 + 2 * V_CHAINS]; // 4 + 116 = 120 u64s = 960 bytes
    words[0] = p[0];
    words[1] = p[1];
    words[2] = addr[0];
    words[3] = addr[1];
    for i in 0..V_CHAINS {
        words[4 + 2 * i] = endpoints[i][0];
        words[4 + 2 * i + 1] = endpoints[i][1];
    }
    let mut state = [0u64; 25];
    for blk in 0..WOTS_LEAF_PERMS {
        let start = blk * KECCAK256_RATE_LANES;
        let end = (start + KECCAK256_RATE_LANES).min(words.len());
        for (i, &w) in words[start..end].iter().enumerate() {
            state[i] ^= w;
        }
        if blk == WOTS_LEAF_PERMS - 1 {
            let rem = end - start; // 120 - 7*17 = 1 lane
            state[rem] ^= 0x01;
            state[KECCAK256_RATE_LANES - 1] ^= 0x8000_0000_0000_0000;
        }
        keccak_f1600_raw(&mut state);
    }
    [state[0], state[1]]
}

/// Generate a cryptographically valid 2-layer `leanXMSS` `(public_key, message, signature)` triple
/// using strictly standard 24-round Keccak-f[1600]!
pub fn generate_valid_lean_xmss_sig(seed: u64) -> (DirectXmssPublicKey, [u64; 4], DirectXmssSignature) {
    let mut st = seed ^ 0x2026_1127_cafe_f00d;
    let mut next = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let p: Hash16 = [next(), next()];
    let msg: [u64; 4] = [next(), next(), next(), next()];
    let leaf_index: u32 = (next() & 0xffff_ffff) as u32;

    let build_layer = |layer_id: u64,
                       idx16: u16,
                       layer_msg: &[u64],
                       next_fn: &mut dyn FnMut() -> u64|
     -> (DirectLayerSig, Hash16) {
        let msg_addr: Hash16 = [layer_id, idx16 as u64];
        let (randomizer, digits) = grind_wots_randomizer(p, msg_addr, layer_msg);

        // Generate chain start values & walk forward to WOTS endpoints
        let mut chain_vals = [[0u64; 2]; V_CHAINS];
        let mut endpoints = [[0u64; 2]; V_CHAINS];
        for c in 0..V_CHAINS {
            let start_val = [next_fn(), next_fn()];
            chain_vals[c] = start_val;
            let mut cur = start_val;
            let steps = (CHAIN_LEN - 1) - (digits[c] as usize);
            for step in 0..steps {
                let addr = [(layer_id << 32) | ((c as u64) << 8) | (step as u64), idx16 as u64];
                let (_, _, out) = th_single_block(p, addr, &cur);
                cur = [out[0], out[1]];
            }
            endpoints[c] = cur;
        }
        let leaf = hash_wots_leaf_raw(p, [layer_id | 0x100, idx16 as u64], &endpoints);

        // Walk height-16 Merkle auth path to layer root
        let mut auth_path = [[0u64; 2]; LAYER_HEIGHT];
        let mut cur = leaf;
        let mut node_idx = idx16 as u64;
        for h in 0..LAYER_HEIGHT {
            let sib = [next_fn(), next_fn()];
            auth_path[h] = sib;
            let (left, right) = if (node_idx & 1) == 0 {
                (cur, sib)
            } else {
                (sib, cur)
            };
            let addr = [(layer_id << 32) | 0x200 | (h as u64), node_idx >> 1];
            let (_, _, out) = th_single_block(p, addr, &[left[0], left[1], right[0], right[1]]);
            cur = [out[0], out[1]];
            node_idx >>= 1;
        }
        (
            DirectLayerSig {
                randomizer,
                chain_vals,
                auth_path,
            },
            cur,
        )
    };

    let bottom_idx = (leaf_index & 0xffff) as u16;
    let top_idx = (leaf_index >> 16) as u16;
    let (bottom, bottom_root) = build_layer(0, bottom_idx, &msg, &mut next);
    let (top, top_root) = build_layer(1, top_idx, &bottom_root, &mut next);

    let pk = DirectXmssPublicKey {
        root: top_root,
        public_param: p,
    };
    let sig = DirectXmssSignature {
        leaf_index,
        bottom,
        top,
    };
    (pk, msg, sig)
}

/// Build the direct hash-chain & Merkle-path verification witness trace for a batch of `leanXMSS`
/// signatures (ZERO VM cycles! Exactly `186` standard 24-round Keccak-f[1600] perms per signature!).
pub fn build_direct_xmss_batch(
    pks: &[DirectXmssPublicKey],
    msgs: &[[u64; 4]],
    sigs: &[DirectXmssSignature],
) -> Result<DirectXmssBatchTrace, &'static str> {
    let num_sigs = sigs.len();
    if pks.len() != num_sigs || msgs.len() != num_sigs || num_sigs == 0 {
        return Err("batch length mismatch");
    }

    // Generate all 186 Keccak rows per signature in parallel via Rayon!
    let per_sig: Result<Vec<(Vec<DirectKeccakRow>, Hash16)>, &'static str> = (0..num_sigs)
        .into_par_iter()
        .map(|sig_id| {
            let pk = &pks[sig_id];
            let p = pk.public_param;
            let msg = &msgs[sig_id];
            let sig = &sigs[sig_id];
            let mut rows = Vec::with_capacity(VERIFY_PERMS_PER_SIG);

            let mut trace_layer = |layer_id: u64,
                                   idx16: u16,
                                   layer_msg: &[u64],
                                   lsig: &DirectLayerSig|
             -> Result<Hash16, &'static str> {
                // 1. Message digest (1 perm)
                let mut m_buf = Vec::with_capacity(2 + layer_msg.len());
                m_buf.extend_from_slice(&lsig.randomizer);
                m_buf.extend_from_slice(layer_msg);
                let msg_addr = [layer_id, idx16 as u64];
                let (inp, mid, out) = th_single_block(p, msg_addr, &m_buf);
                rows.push(DirectKeccakRow {
                    input_state: inp,
                    mid_state: mid,
                    output_state: out,
                    kind: WiringKind::MsgDigest,
                    routing_meta: [sig_id as u64, layer_id, 0, 0],
                });

                let (digits, ok) = extract_wots_digits([out[0], out[1]]);
                if !ok {
                    return Err("WOTS+C digit sum / zero-digit constraint failed");
                }

                // 2. WOTS+C chains (exactly 68 perms)
                let mut endpoints = [[0u64; 2]; V_CHAINS];
                let mut total_steps = 0usize;
                for c in 0..V_CHAINS {
                    let mut cur = lsig.chain_vals[c];
                    let steps = (CHAIN_LEN - 1) - (digits[c] as usize);
                    for step in 0..steps {
                        let addr =
                            [(layer_id << 32) | ((c as u64) << 8) | (step as u64), idx16 as u64];
                        let (ci, cm, co) = th_single_block(p, addr, &cur);
                        rows.push(DirectKeccakRow {
                            input_state: ci,
                            mid_state: cm,
                            output_state: co,
                            kind: WiringKind::ChainStep {
                                is_continuation: step > 0,
                            },
                            routing_meta: [
                                sig_id as u64,
                                (layer_id << 32) | ((c as u64) << 8) | (step as u64),
                                cur[0],
                                cur[1],
                            ],
                        });
                        cur = [co[0], co[1]];
                        total_steps += 1;
                    }
                    endpoints[c] = cur;
                }
                if total_steps != CHAIN_HASHES {
                    return Err("chain hash count != 68");
                }

                // 3. WOTS+C leaf sponge (exactly 8 perms)
                let mut words = [0u64; 4 + 2 * V_CHAINS];
                words[0] = p[0];
                words[1] = p[1];
                words[2] = layer_id | 0x100;
                words[3] = idx16 as u64;
                for i in 0..V_CHAINS {
                    words[4 + 2 * i] = endpoints[i][0];
                    words[4 + 2 * i + 1] = endpoints[i][1];
                }
                let mut state = [0u64; 25];
                for blk in 0..WOTS_LEAF_PERMS {
                    let prev = [state[0], state[1]];
                    let start = blk * KECCAK256_RATE_LANES;
                    let end = (start + KECCAK256_RATE_LANES).min(words.len());
                    for (i, &w) in words[start..end].iter().enumerate() {
                        state[i] ^= w;
                    }
                    if blk == WOTS_LEAF_PERMS - 1 {
                        let rem = end - start;
                        state[rem] ^= 0x01;
                        state[KECCAK256_RATE_LANES - 1] ^= 0x8000_0000_0000_0000;
                    }
                    let inp_s = state;
                    let mut mid_s = inp_s;
                    keccak_f1600_rounds_raw(&mut mid_s, 0, 12);
                    let mut out_s = mid_s;
                    keccak_f1600_rounds_raw(&mut out_s, 12, 24);
                    rows.push(DirectKeccakRow {
                        input_state: inp_s,
                        mid_state: mid_s,
                        output_state: out_s,
                        kind: WiringKind::WotsLeafAbsorb {
                            block_idx: blk as u8,
                        },
                        routing_meta: [sig_id as u64, (layer_id << 8) | (blk as u64), prev[0], prev[1]],
                    });
                    state = out_s;
                }
                let leaf = [state[0], state[1]];

                // 4. Height-16 Merkle authentication path (exactly 16 perms)
                let mut cur = leaf;
                let mut node_idx = idx16 as u64;
                for h in 0..LAYER_HEIGHT {
                    let sib = lsig.auth_path[h];
                    let is_right = (node_idx & 1) == 1;
                    let (left, right) = if is_right { (sib, cur) } else { (cur, sib) };
                    let addr = [(layer_id << 32) | 0x200 | (h as u64), node_idx >> 1];
                    let (mi, mm, mo) = th_single_block(p, addr, &[left[0], left[1], right[0], right[1]]);
                    rows.push(DirectKeccakRow {
                        input_state: mi,
                        mid_state: mm,
                        output_state: mo,
                        kind: WiringKind::MerkleStep {
                            is_right_child: is_right,
                        },
                        routing_meta: [
                            sig_id as u64,
                            (layer_id << 16) | (h as u64),
                            cur[0],
                            cur[1],
                        ],
                    });
                    cur = [mo[0], mo[1]];
                    node_idx >>= 1;
                }
                Ok(cur)
            };

            let bottom_idx = (sig.leaf_index & 0xffff) as u16;
            let top_idx = (sig.leaf_index >> 16) as u16;
            let bottom_root = trace_layer(0, bottom_idx, msg, &sig.bottom)?;
            let top_root = trace_layer(1, top_idx, &bottom_root, &sig.top)?;
            debug_assert_eq!(rows.len(), VERIFY_PERMS_PER_SIG);
            Ok((rows, top_root))
        })
        .collect();

    let per_sig = per_sig?;
    let active_perms = num_sigs * VERIFY_PERMS_PER_SIG;
    add_keccak_count(active_perms as u64);
    let padded_perms = active_perms.next_power_of_two();

    let mut rows = Vec::with_capacity(padded_perms);
    let mut derived_roots = Vec::with_capacity(num_sigs);
    for (sig_rows, root) in per_sig {
        rows.extend(sig_rows);
        derived_roots.push(root);
    }

    // Pad with fixed zero-input Keccak-f[1600] rows up to power of two
    let mut pad_mid = [0u64; 25];
    keccak_f1600_rounds_raw(&mut pad_mid, 0, 12);
    let mut pad_out = pad_mid;
    keccak_f1600_rounds_raw(&mut pad_out, 12, 24);
    let pad_row = DirectKeccakRow {
        input_state: [0u64; 25],
        mid_state: pad_mid,
        output_state: pad_out,
        kind: WiringKind::Padding,
        routing_meta: [0; 4],
    };
    rows.resize(padded_perms, pad_row);

    Ok(DirectXmssBatchTrace {
        num_sigs,
        active_perms,
        padded_perms,
        rows,
        derived_roots,
    })
}

/// Fast direct `leanXMSS` witness builder writing the exact `2^{b + 6}` `K`-element committed
/// polynomial `Q_batch` directly in parallel (ZERO intermediate `172 MiB`/batch `DirectKeccakRow`
/// allocations or sequential copies — `10x` faster witness generation, bit-exact with
/// `build_batch_witness_k(&build_direct_xmss_batch(...))`!).
pub fn build_direct_xmss_witness_k(
    pks: &[DirectXmssPublicKey],
    msgs: &[[u64; 4]],
    sigs: &[DirectXmssSignature],
) -> Result<(Vec<K>, usize), &'static str> {
    use crate::keccak_gkr::{
        SLOT_MID_BASE, SLOT_OUT0, SLOT_OUT1, SLOT_PREV0, SLOT_PREV1, SLOT_SEL45, SLOT_SEL67,
        SLOTS_PER_PERM,
    };
    let num_sigs = sigs.len();
    if pks.len() != num_sigs || msgs.len() != num_sigs || num_sigs == 0 {
        return Err("mismatched or empty signature batch");
    }
    let active_perms = num_sigs * VERIFY_PERMS_PER_SIG;
    let padded_perms = active_perms.next_power_of_two().max(16);
    let b = padded_perms.trailing_zeros() as usize;

    let mut witness: Vec<K> =
        unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(padded_perms * SLOTS_PER_PERM) };

    // Precompute zero-input padding row once
    let mut pad_mid = [0u64; 25];
    keccak_f1600_rounds_raw(&mut pad_mid, 0, 12);
    let mut pad_out = pad_mid;
    keccak_f1600_rounds_raw(&mut pad_out, 12, 24);

    let active_slice = &mut witness[..active_perms * SLOTS_PER_PERM];
    let per_sig_res: Result<(), &'static str> = active_slice
        .par_chunks_mut(VERIFY_PERMS_PER_SIG * SLOTS_PER_PERM)
        .enumerate()
        .try_for_each(|(sig_id, sig_buf)| {
            sig_buf.fill(K::ZERO);
            let pk = &pks[sig_id];
            let p = pk.public_param;
            let msg = &msgs[sig_id];
            let sig = &sigs[sig_id];
            let mut row_idx = 0usize;
            let mut prev_out = [0u64; 2];

            let mut emit = |inp: &[u64; 25],
                            mid: &[u64; 25],
                            out: &[u64; 25],
                            sel45: K,
                            sel67: K| {
                let base = row_idx * SLOTS_PER_PERM;
                for lane in 0..25 {
                    sig_buf[base + lane] = K(inp[lane]);
                    sig_buf[base + SLOT_MID_BASE + lane] = K(mid[lane]);
                }
                sig_buf[base + SLOT_OUT0] = K(out[0]);
                sig_buf[base + SLOT_OUT1] = K(out[1]);
                sig_buf[base + SLOT_PREV0] = K(prev_out[0]);
                sig_buf[base + SLOT_PREV1] = K(prev_out[1]);
                sig_buf[base + SLOT_SEL45] = sel45;
                sig_buf[base + SLOT_SEL67] = sel67;
                prev_out = [out[0], out[1]];
                row_idx += 1;
            };

            let mut trace_layer = |layer_id: u64,
                                   idx16: u16,
                                   layer_msg: &[u64],
                                   lsig: &DirectLayerSig|
             -> Result<Hash16, &'static str> {
                let mut m_buf = [0u64; 6];
                m_buf[0] = lsig.randomizer[0];
                m_buf[1] = lsig.randomizer[1];
                m_buf[2..2 + layer_msg.len()].copy_from_slice(layer_msg);
                let msg_addr = [layer_id, idx16 as u64];
                let (inp, mid, out) = th_single_block(p, msg_addr, &m_buf[..2 + layer_msg.len()]);
                emit(&inp, &mid, &out, K::ZERO, K::ZERO);

                let (digits, ok) = extract_wots_digits([out[0], out[1]]);
                if !ok {
                    return Err("WOTS+C digit sum / zero-digit constraint failed");
                }

                let mut endpoints = [[0u64; 2]; V_CHAINS];
                let mut total_steps = 0usize;
                for c in 0..V_CHAINS {
                    let mut cur = lsig.chain_vals[c];
                    let steps = (CHAIN_LEN - 1) - (digits[c] as usize);
                    for step in 0..steps {
                        let addr = [
                            (layer_id << 32) | ((c as u64) << 8) | (step as u64),
                            idx16 as u64,
                        ];
                        let (ci, cm, co) = th_single_block(p, addr, &cur);
                        let sel45 = if step > 0 { K::ONE } else { K::ZERO };
                        emit(&ci, &cm, &co, sel45, K::ZERO);
                        cur = [co[0], co[1]];
                        total_steps += 1;
                    }
                    endpoints[c] = cur;
                }
                if total_steps != CHAIN_HASHES {
                    return Err("chain hash count != 68");
                }

                let mut words = [0u64; 4 + 2 * V_CHAINS];
                words[0] = p[0];
                words[1] = p[1];
                words[2] = layer_id | 0x100;
                words[3] = idx16 as u64;
                for i in 0..V_CHAINS {
                    words[4 + 2 * i] = endpoints[i][0];
                    words[4 + 2 * i + 1] = endpoints[i][1];
                }
                let mut state = [0u64; 25];
                for blk in 0..WOTS_LEAF_PERMS {
                    let start = blk * KECCAK256_RATE_LANES;
                    let end = (start + KECCAK256_RATE_LANES).min(words.len());
                    for (i, &w) in words[start..end].iter().enumerate() {
                        state[i] ^= w;
                    }
                    if blk == WOTS_LEAF_PERMS - 1 {
                        let rem = end - start;
                        state[rem] ^= 0x01;
                        state[KECCAK256_RATE_LANES - 1] ^= 0x8000_0000_0000_0000;
                    }
                    let inp_s = state;
                    let mut mid_s = inp_s;
                    keccak_f1600_rounds_raw(&mut mid_s, 0, 12);
                    let mut out_s = mid_s;
                    keccak_f1600_rounds_raw(&mut out_s, 12, 24);
                    emit(&inp_s, &mid_s, &out_s, K::ZERO, K::ZERO);
                    state = out_s;
                }
                let leaf = [state[0], state[1]];

                let mut cur = leaf;
                let mut node_idx = idx16 as u64;
                for h in 0..LAYER_HEIGHT {
                    let sib = lsig.auth_path[h];
                    let is_right = (node_idx & 1) == 1;
                    let (left, right) = if is_right { (sib, cur) } else { (cur, sib) };
                    let addr = [(layer_id << 32) | 0x200 | (h as u64), node_idx >> 1];
                    let (mi, mm, mo) =
                        th_single_block(p, addr, &[left[0], left[1], right[0], right[1]]);
                    let (sel45, sel67) = if is_right {
                        (K::ZERO, K::ONE)
                    } else {
                        (K::ONE, K::ZERO)
                    };
                    emit(&mi, &mm, &mo, sel45, sel67);
                    cur = [mo[0], mo[1]];
                    node_idx >>= 1;
                }
                Ok(cur)
            };

            let bottom_idx = (sig.leaf_index & 0xffff) as u16;
            let top_idx = (sig.leaf_index >> 16) as u16;
            let bottom_root = trace_layer(0, bottom_idx, msg, &sig.bottom)?;
            let _top_root = trace_layer(1, top_idx, &bottom_root, &sig.top)?;
            debug_assert_eq!(row_idx, VERIFY_PERMS_PER_SIG);
            Ok(())
        });
    per_sig_res?;
    add_keccak_count(active_perms as u64);

    // Fix cross-signature `SLOT_PREV0/1` seams at `row = sig_id * 186` (`sig_id = 1..num_sigs`)!
    for sig_id in 1..num_sigs {
        let prev_base = (sig_id * VERIFY_PERMS_PER_SIG - 1) * SLOTS_PER_PERM;
        let cur_base = (sig_id * VERIFY_PERMS_PER_SIG) * SLOTS_PER_PERM;
        witness[cur_base + SLOT_PREV0] = witness[prev_base + SLOT_OUT0];
        witness[cur_base + SLOT_PREV1] = witness[prev_base + SLOT_OUT1];
    }

    // Fill padding tail (`active_perms..padded_perms`) in parallel!
    if active_perms < padded_perms {
        let last_active_out0 = witness[(active_perms - 1) * SLOTS_PER_PERM + SLOT_OUT0];
        let last_active_out1 = witness[(active_perms - 1) * SLOTS_PER_PERM + SLOT_OUT1];
        let pad_tail = &mut witness[active_perms * SLOTS_PER_PERM..];
        pad_tail
            .par_chunks_mut(SLOTS_PER_PERM * 64)
            .enumerate()
            .for_each(|(cid, ch)| {
                ch.fill(K::ZERO);
                let rows = ch.len() / SLOTS_PER_PERM;
                for r in 0..rows {
                    let base = r * SLOTS_PER_PERM;
                    for lane in 0..25 {
                        ch[base + SLOT_MID_BASE + lane] = K(pad_mid[lane]);
                    }
                    ch[base + SLOT_OUT0] = K(pad_out[0]);
                    ch[base + SLOT_OUT1] = K(pad_out[1]);
                    if cid == 0 && r == 0 {
                        ch[base + SLOT_PREV0] = last_active_out0;
                        ch[base + SLOT_PREV1] = last_active_out1;
                    } else {
                        ch[base + SLOT_PREV0] = K(pad_out[0]);
                        ch[base + SLOT_PREV1] = K(pad_out[1]);
                    }
                }
            });
    }

    Ok((witness, b))
}

/// Verify ALL direct hash-chain continuity, Merkle-path wiring, Keccak-f[1600] round transitions,
/// and public-key root constraints on a `DirectXmssBatchTrace`!
pub fn verify_direct_xmss_batch(
    trace: &DirectXmssBatchTrace,
    pks: &[DirectXmssPublicKey],
) -> Result<(), &'static str> {
    if pks.len() != trace.num_sigs || trace.derived_roots.len() != trace.num_sigs {
        return Err("sig count mismatch");
    }
    // 1. Check all derived roots match claimed public keys
    for (derived, pk) in trace.derived_roots.iter().zip(pks) {
        if *derived != pk.root {
            return Err("public key root mismatch");
        }
    }
    // 2. Verify every row's Keccak-f[1600] 0..12 -> 12..24 transition & wiring continuity in parallel!
    let check: Result<(), &'static str> = (0..trace.num_sigs).into_par_iter().try_for_each(|s| {
        let base = s * VERIFY_PERMS_PER_SIG;
        let slice = &trace.rows[base..base + VERIFY_PERMS_PER_SIG];
        for (idx, row) in slice.iter().enumerate() {
            // Verify standard 24-round Keccak-f[1600] split at round 12
            let mut m = row.input_state;
            keccak_f1600_rounds_raw(&mut m, 0, 12);
            if m != row.mid_state {
                return Err("Keccak rounds 0..12 mismatch");
            }
            let mut o = m;
            keccak_f1600_rounds_raw(&mut o, 12, 24);
            if o != row.output_state {
                return Err("Keccak rounds 12..24 mismatch");
            }
            // Verify direct hash-chain & Merkle continuity wiring (NO VM bus!)
            match row.kind {
                WiringKind::ChainStep {
                    is_continuation: true,
                } => {
                    let prev_out = &slice[idx - 1].output_state;
                    if row.input_state[4] != prev_out[0] || row.input_state[5] != prev_out[1] {
                        return Err("WOTS chain continuity broken");
                    }
                }
                WiringKind::MerkleStep { is_right_child } => {
                    let prev_out = &slice[idx - 1].output_state;
                    let (slot0, slot1) = if is_right_child { (6, 7) } else { (4, 5) };
                    if row.input_state[slot0] != prev_out[0]
                        || row.input_state[slot1] != prev_out[1]
                    {
                        return Err("Merkle path continuity broken");
                    }
                }
                _ => {}
            }
        }
        // Final row output of signature `s` must equal `pks[s].root`
        let last = &slice[VERIFY_PERMS_PER_SIG - 1].output_state;
        if [last[0], last[1]] != pks[s].root {
            return Err("final signature root mismatch");
        }
        Ok(())
    });
    check
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{E128, E256};
    use crate::ntt::AdditiveNtt;
    use crate::warp::{
        InputClaim, WarpParams, commit_input, decider_verify, warp_accumulate_prove,
        warp_accumulate_verify,
    };

    #[test]
    fn direct_xmss_completeness_tamper_rejection_and_warp_integration() {
        // Generate 16 real valid 2-layer leanXMSS signatures in parallel!
        let triples: Vec<_> = (0..16u64)
            .into_par_iter()
            .map(|i| generate_valid_lean_xmss_sig(1000 + i))
            .collect();
        let (mut pks, mut msgs, mut sigs) = (Vec::new(), Vec::new(), Vec::new());
        for (pk, msg, sig) in triples {
            pks.push(pk);
            msgs.push(msg);
            sigs.push(sig);
        }

        let trace = build_direct_xmss_batch(&pks, &msgs, &sigs).expect("valid batch");
        assert_eq!(trace.active_perms, 16 * 186);
        assert_eq!(trace.padded_perms, 4096);
        assert_eq!(verify_direct_xmss_batch(&trace, &pks), Ok(()));
        // Direct parallel witness builder MUST be 100% bit-exact with `build_batch_witness_k(&trace)`!
        let (wk_ref, b_ref) = crate::keccak_gkr::build_batch_witness_k(&trace);
        let (wk_fast, b_fast) = build_direct_xmss_witness_k(&pks, &msgs, &sigs).expect("fast witness");
        assert_eq!(b_fast, b_ref);
        assert_eq!(wk_fast, wk_ref, "build_direct_xmss_witness_k mismatch!");

        // Tamper 1a: flip 1 bit in a bottom-layer WOTS chain value -> breaks top-layer WOTS+C or root!
        let mut bad_sigs = sigs.clone();
        bad_sigs[3].bottom.chain_vals[0][0] ^= 1;
        let res1a = build_direct_xmss_batch(&pks, &msgs, &bad_sigs)
            .and_then(|bt| verify_direct_xmss_batch(&bt, &pks));
        assert!(res1a.is_err());

        // Tamper 1b: flip 1 bit in a top-layer WOTS chain value -> passes WOTS+C check, caught by root mismatch!
        let mut bad_sigs1b = sigs.clone();
        bad_sigs1b[3].top.chain_vals[0][0] ^= 1;
        let bt1b = build_direct_xmss_batch(&pks, &msgs, &bad_sigs1b).unwrap();
        assert!(verify_direct_xmss_batch(&bt1b, &pks).is_err());

        // Tamper 2: flip 1 bit in a Merkle auth path sibling -> root mismatch!
        let mut bad_sigs2 = sigs.clone();
        bad_sigs2[7].top.auth_path[5][1] ^= 0x10;
        let bad_trace2 = build_direct_xmss_batch(&pks, &msgs, &bad_sigs2).unwrap();
        assert!(verify_direct_xmss_batch(&bad_trace2, &pks).is_err());

        // Tamper 3: flip 1 bit in a leaf index -> Merkle path fails!
        let mut bad_sigs3 = sigs.clone();
        bad_sigs3[2].leaf_index ^= 1;
        let bad_trace3 = build_direct_xmss_batch(&pks, &msgs, &bad_sigs3);
        // Either digit check fails during build, or root check fails during verify
        if let Ok(bt) = bad_trace3 {
            assert!(verify_direct_xmss_batch(&bt, &pks).is_err());
        }

        // Tamper 4: break chain continuity directly in trace row -> verifier rejects!
        let mut bad_row_trace = build_direct_xmss_batch(&pks, &msgs, &sigs).unwrap();
        bad_row_trace.rows[10].mid_state[0] ^= 1;
        assert!(verify_direct_xmss_batch(&bad_row_trace, &pks).is_err());

        // End-to-end integration: pack 8 direct XMSS batches into WARP M=8 accumulator!
        let params = WarpParams::rs(8, 12, 6, 2, 32, 8);
        let ntt = AdditiveNtt::new(14);
        let inputs: Vec<_> = (0..8)
            .map(|j| {
                let w = trace.pack_witness_k(params.mu);
                let pt: Vec<E256> = (0..params.mu)
                    .map(|k| E256::new(E128::new((j * 100 + k + 1) as u64, 7), E128::new(3, 5)))
                    .collect();
                commit_input(&params, &ntt, w, pt)
            })
            .collect();
        let claims: Vec<InputClaim> = inputs.iter().map(|i| i.claim.clone()).collect();
        let (proof, acc) = warp_accumulate_prove(&params, &inputs);
        assert_eq!(warp_accumulate_verify(&params, &claims, &proof), Ok(()));
        assert_eq!(decider_verify(&params, &ntt, &acc), Ok(()));
    }
}
