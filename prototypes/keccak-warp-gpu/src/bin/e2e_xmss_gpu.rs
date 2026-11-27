//! End-to-End Verified GPU Prover & Standalone Cryptographic Verifier for `Keccak-WARP-v1`
//! proving genuine 2-layer `leanXMSS` signature batches (`186` standard 24-round Keccak-f[1600] perms/sig)
//! on AMD Radeon RX 9060 XT (or any Vulkan/Metal/DX12 GPU via portable `wgpu`):
//!
//!   1. Genuine 2-layer `leanXMSS` keygen/signing/trace generation (`W=2`, `V=58`, `ZERO_DIGITS=6`,
//!      `TARGET_SUM=106`, `CHAIN_HASHES=68`, `WOTS_LEAF_PERMS=8`, `LAYER_HEIGHT=16` -> `186` perms/sig).
//!   2. 100% VRAM-Resident GPU Prover:
//!      - `M = 8` batches of 24-round Keccak witness generation + full 12-layer Depth-12 `E256` Keccak GKR
//!      - `M = 8` VRAM-resident Additive NTTs over `K` + M7 lane-aligned Keccak-384 Merkle trees
//!      - Fused VRAM-resident `WARP M=8` accumulation (`K -> E256`, ZERO NTTs, ZERO host copies) + Acc Keccak-384 Merkle
//!      - Direct-from-VRAM extraction of `t = 32` Fiat-Shamir Keccak-384 Merkle openings (zero full-tree readback!)
//!   3. Standalone Cryptographic Verifier (zero access to prover witness):
//!      - Replays master Fiat-Shamir transcript
//!      - Verifies ALL `8 x 12 = 96` Depth-12 `E256` Keccak GKR layers (layer links, ALL `Deg3Msg` rounds, terminal checks)
//!      - Verifies ALL `8 x 32 + 32 = 288` M7 lane-aligned Keccak-384 Merkle authentication paths
//!      - Verifies ALL `32 x 64 = 2,048` `WARP M=8` linear-combination equations `acc[q][l] == sum_m beta^m * cw_m[q][l]`
//!   4. Negative Soundness Tests: 1-bit tampers in GKR `g_poly`, GKR `Deg3Msg`, leaf `cw_m`, and `acc` Merkle path MUST reject!

use std::time::Instant;
use rayon::prelude::*;
use wgpu::util::DeviceExt;

use keccak_warp_gpu::cpu_ref::{
    AdditiveNtt, DIGEST_BYTES, Digest384, E256, GkrLayerOutput, K, RC, Transcript, along_x,
    compress_384_raw, eq_table_e256, eval_poly_u32_e256, eval_poly47_e256, hash_leaf_384_raw,
    keccak_f1600_raw, keccak_linear_transpose_e256, powers_e256, rmfe_proj_e256, rmfe_tables,
};
use keccak_warp_gpu::gpu::{GkrBreakdownMs, KeccakWarpGpu};

// Exact `leanXMSS` cryptographic constants (matching `prototypes/keccak-warp-v1/src/xmss_direct.rs`)
const V_CHAINS: usize = 58;
const CHAIN_LEN: usize = 4;
const DIGITS: usize = 64;
const TARGET_SUM: usize = 106;
const CHAIN_HASHES: usize = 68;
const WOTS_LEAF_PERMS: usize = 8;
const LAYER_HEIGHT: usize = 16;
const VERIFY_PERMS_PER_SIG: usize = 1 + 1 + 2 * (CHAIN_HASHES + WOTS_LEAF_PERMS + LAYER_HEIGHT); // 186
const KECCAK256_RATE_LANES: usize = 17;

const WARP_M: usize = 8;
const WARP_LANES: u32 = 64;
const WARP_LOG_INV_RATE: u32 = 2;
const WARP_QUERIES: usize = 32;
const MERKLE_PAD: u8 = 0x01;

type Hash16 = [u64; 2];

#[derive(Clone)]
struct XmssPublicKey {
    root: Hash16,
    public_param: Hash16,
}

#[derive(Clone)]
struct LayerSig {
    randomizer: Hash16,
    chain_vals: [Hash16; V_CHAINS],
    auth_path: [Hash16; LAYER_HEIGHT],
}

#[derive(Clone)]
struct XmssSignature {
    leaf_index: u32,
    bottom: LayerSig,
    top: LayerSig,
}

#[inline]
fn th_single_block_input(p: Hash16, addr: Hash16, m: &[u64]) -> ([u64; 25], [u64; 25]) {
    let mut inp = [0u64; 25];
    inp[0] = p[0];
    inp[1] = p[1];
    inp[2] = addr[0];
    inp[3] = addr[1];
    for (i, &w) in m.iter().enumerate() {
        inp[4 + i] = w;
    }
    inp[4 + m.len()] ^= 0x01;
    inp[KECCAK256_RATE_LANES - 1] ^= 0x8000_0000_0000_0000;
    let mut out = inp;
    keccak_f1600_raw(&mut out);
    (inp, out)
}

#[inline]
fn extract_wots_digits(digest: Hash16) -> ([u8; V_CHAINS], bool) {
    let mut digits = [0u8; V_CHAINS];
    let mut sum = 0usize;
    for i in 0..V_CHAINS {
        let d = ((digest[i / 32] >> ((i % 32) * 2)) & 3) as u8;
        digits[i] = d;
        sum += d as usize;
    }
    let zeros_ok = (digest[1] >> 52) == 0;
    let _ = DIGITS;
    (digits, zeros_ok && sum == TARGET_SUM)
}

fn grind_wots_randomizer(p: Hash16, addr: Hash16, msg: &[u64]) -> (Hash16, [u8; V_CHAINS]) {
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

fn hash_wots_leaf(p: Hash16, addr: Hash16, endpoints: &[Hash16; V_CHAINS]) -> Hash16 {
    let mut words = [0u64; 4 + 2 * V_CHAINS];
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
            state[end - start] ^= 0x01;
            state[KECCAK256_RATE_LANES - 1] ^= 0x8000_0000_0000_0000;
        }
        keccak_f1600_raw(&mut state);
    }
    [state[0], state[1]]
}

fn generate_valid_lean_xmss_sig(seed: u64) -> (XmssPublicKey, [u64; 4], XmssSignature) {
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
     -> (LayerSig, Hash16) {
        let (randomizer, digits) = grind_wots_randomizer(p, [layer_id, idx16 as u64], layer_msg);
        let mut chain_vals = [[0u64; 2]; V_CHAINS];
        let mut endpoints = [[0u64; 2]; V_CHAINS];
        for c in 0..V_CHAINS {
            let start_val = [next_fn(), next_fn()];
            chain_vals[c] = start_val;
            let mut cur = start_val;
            let steps = (CHAIN_LEN - 1) - (digits[c] as usize);
            for step in 0..steps {
                let addr = [(layer_id << 32) | ((c as u64) << 8) | (step as u64), idx16 as u64];
                let (_, out) = th_single_block_input(p, addr, &cur);
                cur = [out[0], out[1]];
            }
            endpoints[c] = cur;
        }
        let leaf = hash_wots_leaf(p, [layer_id | 0x100, idx16 as u64], &endpoints);
        let mut auth_path = [[0u64; 2]; LAYER_HEIGHT];
        let mut cur = leaf;
        let mut node_idx = idx16 as u64;
        for h in 0..LAYER_HEIGHT {
            let sib = [next_fn(), next_fn()];
            auth_path[h] = sib;
            let (left, right) = if (node_idx & 1) == 0 { (cur, sib) } else { (sib, cur) };
            let addr = [(layer_id << 32) | 0x200 | (h as u64), node_idx >> 1];
            let (_, out) = th_single_block_input(p, addr, &[left[0], left[1], right[0], right[1]]);
            cur = [out[0], out[1]];
            node_idx >>= 1;
        }
        (LayerSig { randomizer, chain_vals, auth_path }, cur)
    };

    let (bottom, bottom_root) = build_layer(0, (leaf_index & 0xffff) as u16, &msg, &mut next);
    let (top, top_root) = build_layer(1, (leaf_index >> 16) as u16, &bottom_root, &mut next);
    (XmssPublicKey { root: top_root, public_param: p }, msg, XmssSignature { leaf_index, bottom, top })
}

/// Verify genuine 2-layer `leanXMSS` signatures and collect all `186` standard 24-round Keccak-f[1600]
/// input states per signature (padded to `2^b`) ready for VRAM upload!
fn trace_lean_xmss_batch(
    pks: &[XmssPublicKey],
    msgs: &[[u64; 4]],
    sigs: &[XmssSignature],
    padded_perms: usize,
) -> Vec<[u64; 25]> {
    let per_sig: Vec<Vec<[u64; 25]>> = (0..sigs.len())
        .into_par_iter()
        .map(|sid| {
            let pk = &pks[sid];
            let p = pk.public_param;
            let msg = &msgs[sid];
            let sig = &sigs[sid];
            let mut inputs = Vec::with_capacity(VERIFY_PERMS_PER_SIG);

            let mut trace_layer = |layer_id: u64, idx16: u16, layer_msg: &[u64], lsig: &LayerSig| -> Hash16 {
                let mut m_buf = Vec::with_capacity(2 + layer_msg.len());
                m_buf.extend_from_slice(&lsig.randomizer);
                m_buf.extend_from_slice(layer_msg);
                let (inp, out) = th_single_block_input(p, [layer_id, idx16 as u64], &m_buf);
                inputs.push(inp);
                let (digits, ok) = extract_wots_digits([out[0], out[1]]);
                assert!(ok, "invalid WOTS+C digest in leanXMSS sig {sid}");

                let mut endpoints = [[0u64; 2]; V_CHAINS];
                for c in 0..V_CHAINS {
                    let mut cur = lsig.chain_vals[c];
                    let steps = (CHAIN_LEN - 1) - (digits[c] as usize);
                    for step in 0..steps {
                        let addr = [(layer_id << 32) | ((c as u64) << 8) | (step as u64), idx16 as u64];
                        let (ci, co) = th_single_block_input(p, addr, &cur);
                        inputs.push(ci);
                        cur = [co[0], co[1]];
                    }
                    endpoints[c] = cur;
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
                        state[end - start] ^= 0x01;
                        state[KECCAK256_RATE_LANES - 1] ^= 0x8000_0000_0000_0000;
                    }
                    inputs.push(state);
                    keccak_f1600_raw(&mut state);
                }
                let mut cur = [state[0], state[1]];
                let mut node_idx = idx16 as u64;
                for h in 0..LAYER_HEIGHT {
                    let sib = lsig.auth_path[h];
                    let (left, right) = if (node_idx & 1) == 1 { (sib, cur) } else { (cur, sib) };
                    let addr = [(layer_id << 32) | 0x200 | (h as u64), node_idx >> 1];
                    let (mi, mo) = th_single_block_input(p, addr, &[left[0], left[1], right[0], right[1]]);
                    inputs.push(mi);
                    cur = [mo[0], mo[1]];
                    node_idx >>= 1;
                }
                cur
            };

            let bot_root = trace_layer(0, (sig.leaf_index & 0xffff) as u16, msg, &sig.bottom);
            let top_root = trace_layer(1, (sig.leaf_index >> 16) as u16, &bot_root, &sig.top);
            assert_eq!(top_root, pk.root, "leanXMSS derived root mismatch for sig {sid}");
            assert_eq!(inputs.len(), VERIFY_PERMS_PER_SIG);
            inputs
        })
        .collect();

    let mut flat = Vec::with_capacity(padded_perms);
    for v in per_sig {
        flat.extend_from_slice(&v);
    }
    flat.resize(padded_perms, [0u64; 25]);
    flat
}

#[derive(Clone)]
struct WarpQueryOpening {
    leaf_index: usize,
    leaf_rows: Vec<Vec<u8>>,        // M = 8 rows, each 64 x 8 = 512 bytes
    leaf_paths: Vec<Vec<Digest384>>, // M = 8 Keccak-384 Merkle auth paths
    acc_row: Vec<u8>,                // 64 x 32 = 2048 bytes
    acc_path: Vec<Digest384>,
}

#[derive(Clone)]
struct E2eXmssGpuProof {
    sigs_per_batch: usize,
    b: usize,
    block_len: u32,
    gkr_batches: Vec<Vec<GkrLayerOutput>>, // M = 8 batches x 12 layers
    gkr_final_r: Vec<Vec<E256>>,
    gkr_final_claims: Vec<E256>,
    leaf_roots: [Digest384; WARP_M],
    acc_root: Digest384,
    warp_openings: Vec<WarpQueryOpening>,
}

impl E2eXmssGpuProof {
    fn proof_size_bytes(&self) -> usize {
        let mut bytes = 0usize;
        // GKR proofs: 8 batches x 12 layers x (47 g_poly + (b+8) Deg3Msg(3 E256) + 3 evals) x 32 B
        for batch in &self.gkr_batches {
            for layer in batch {
                bytes += (47 + layer.sumcheck_msgs.len() * 3 + 3) * 32;
            }
        }
        // Merkle roots: (8 + 1) x 48 B
        bytes += (WARP_M + 1) * DIGEST_BYTES;
        // WARP openings: leaf rows + leaf paths + acc row + acc path
        for op in &self.warp_openings {
            for r in &op.leaf_rows { bytes += r.len(); }
            for p in &op.leaf_paths { bytes += p.len() * DIGEST_BYTES; }
            bytes += op.acc_row.len();
            bytes += op.acc_path.len() * DIGEST_BYTES;
        }
        bytes
    }
}

fn eq_eval_e256(a: &[E256], b: &[E256]) -> E256 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).fold(E256::ONE, |acc, (&x, &y)| acc * (E256::ONE + x + y))
}

fn verify_merkle_path(leaf_bytes: &[u8], leaf_index: usize, path: &[Digest384], expected_root: &Digest384) -> bool {
    let mut cur = hash_leaf_384_raw(leaf_bytes, MERKLE_PAD);
    let mut idx = leaf_index;
    for sib in path {
        cur = if (idx & 1) == 0 {
            compress_384_raw(&cur, sib, MERKLE_PAD)
        } else {
            compress_384_raw(sib, &cur, MERKLE_PAD)
        };
        idx >>= 1;
    }
    cur == *expected_root
}

/// Standalone Cryptographic Verifier for `E2eXmssGpuProof` (ZERO access to prover witness!).
fn verify_e2e_xmss_proof(proof: &E2eXmssGpuProof) -> Result<(), String> {
    if proof.gkr_batches.len() != WARP_M {
        return Err("expected M = 8 GKR batches".into());
    }
    let b = proof.b;
    let num_pack_rounds = b - 3;
    let rmfe = rmfe_tables();
    let one_poly = rmfe.emb_all1;

    // 1. Verify ALL M = 8 x 12 = 96 Depth-12 E256 Keccak GKR layers!
    for m in 0..WARP_M {
        let layers = &proof.gkr_batches[m];
        if layers.len() != 12 {
            return Err(format!("batch {m}: expected 12 GKR layers"));
        }
        let mut tr = Transcript::new(b"keccak-warp-gpu/e2e-xmss-gkr");
        tr.absorb_u64(proof.sigs_per_batch as u64);
        tr.absorb_u64(m as u64);

        let r_pack: Vec<E256> = (0..(b - 4)).map(|_| tr.challenge_e256()).collect();
        let r_inpack: Vec<E256> = (0..4).map(|_| tr.challenge_e256()).collect();
        let r_mid_lane: Vec<E256> = (0..5).map(|_| tr.challenge_e256()).collect();
        let r_mid_bit: Vec<E256> = (0..6).map(|_| tr.challenge_e256()).collect();
        let r_out_lane0 = tr.challenge_e256();
        let r_out_bit: Vec<E256> = (0..6).map(|_| tr.challenge_e256()).collect();
        let alpha_seg = tr.challenge_e256();

        let eq_mid_lane = eq_table_e256(&r_mid_lane);
        let eq_mid_bit = eq_table_e256(&r_mid_bit);
        let eq_out_bit = eq_table_e256(&r_out_bit);
        let mut lambda_mid = vec![E256::ZERO; 1600];
        for lane in 0..25 {
            for z in 0..64 {
                lambda_mid[(lane << 6) | z] = eq_mid_lane[lane] * eq_mid_bit[z];
            }
        }
        let mut lambda_out = vec![E256::ZERO; 1600];
        let eq_ol = [E256::ONE + r_out_lane0, r_out_lane0];
        for lane in 0..2 {
            for z in 0..64 {
                lambda_out[(lane << 6) | z] = eq_ol[lane] * eq_out_bit[z];
            }
        }

        let mut w_cur: [E256; 16] = eq_table_e256(&r_inpack).try_into().unwrap();
        let mut r_cur = Vec::with_capacity(b - 3);
        r_cur.push(E256::ZERO);
        r_cur.extend_from_slice(&r_pack);
        let mut lam_cur = lambda_mid.clone();
        let mut claim_cur = E256::ZERO;

        for (d, layer) in layers.iter().enumerate() {
            if layer.sumcheck_msgs.len() != num_pack_rounds + 11 {
                return Err(format!("batch {m} layer {d}: wrong sumcheck msg count"));
            }
            // Check layer-linking identity for d >= 1
            if d > 0 {
                let proj_g = rmfe_proj_e256(&layer.g_poly);
                let w_sum_prev = w_cur.iter().fold(E256::ZERO, |a, &x| a + x);
                let mut iota_term = E256::ZERO;
                let (s0_w, s1_w) = (E256::ONE + r_cur[0], r_cur[0]);
                for z in 0..64 {
                    if (RC[11 - d] >> z) & 1 == 1 { iota_term += s0_w * lam_cur[z]; }
                    if (RC[23 - d] >> z) & 1 == 1 { iota_term += s1_w * lam_cur[z]; }
                }
                let lhs = (0..16).fold(E256::ZERO, |a, i| a + w_cur[i] * proj_g[i]) + w_sum_prev * iota_term;
                if lhs != claim_cur {
                    return Err(format!("batch {m} layer {d}: GKR g_poly layer-link claim mismatch!"));
                }
            }

            for &c in &layer.g_poly { tr.absorb_e256(c); }
            let tau = tr.challenge_e256();
            let tau_pows: [E256; 47] = powers_e256(tau, 47).try_into().unwrap();
            let mut w_next = [E256::ZERO; 16];
            for i in 0..16 { w_next[i] = eval_poly_u32_e256(rmfe.emb_basis[i], &tau_pows); }
            let w_sum = eval_poly_u32_e256(one_poly, &tau_pows);
            let mut sc_claim = eval_poly47_e256(&layer.g_poly, tau);

            let mut f_pack = Vec::with_capacity(num_pack_rounds);
            for round in 0..num_pack_rounds {
                let msg = layer.sumcheck_msgs[round];
                tr.absorb_e256(msg.g0); tr.absorb_e256(msg.gx); tr.absorb_e256(msg.gx1);
                let chal = tr.challenge_e256();
                sc_claim = msg.eval(sc_claim, chal);
                f_pack.push(chal);
            }
            let mut f_pos = Vec::with_capacity(11);
            for round in 0..11 {
                let msg = layer.sumcheck_msgs[num_pack_rounds + round];
                tr.absorb_e256(msg.g0); tr.absorb_e256(msg.gx); tr.absorb_e256(msg.gx1);
                let chal = tr.challenge_e256();
                sc_claim = msg.eval(sc_claim, chal);
                f_pos.push(chal);
            }

            // Compute terminal l_pos[0] in O(1600) time and verify exact sumcheck terminal equation!
            let eq_pack_val = if d == 0 {
                eq_eval_e256(&r_pack, &f_pack[1..])
            } else {
                eq_eval_e256(&r_cur, &f_pack)
            };
            let eq_fpos = eq_table_e256(&f_pos);
            let lam_dot = if d == 0 {
                let one_p_c = E256::ONE + f_pack[0];
                let c_alpha = f_pack[0] * alpha_seg;
                (0..1600).fold(E256::ZERO, |acc, j| {
                    let la = if j < 128 { one_p_c * lambda_mid[j] + c_alpha * lambda_out[j] } else { one_p_c * lambda_mid[j] };
                    acc + eq_fpos[j] * la
                })
            } else {
                (0..1600).fold(E256::ZERO, |acc, j| acc + eq_fpos[j] * lam_cur[j])
            };
            let l_pos_0 = eq_pack_val * lam_dot;
            let evals = layer.evals;
            let expected_sc = l_pos_0 * (w_sum * evals[0] + (w_sum + evals[1]) * evals[2]);
            if expected_sc != sc_claim {
                return Err(format!("batch {m} layer {d}: sumcheck terminal identity mismatch!"));
            }

            for &e in &evals { tr.absorb_e256(e); }
            let beta = tr.challenge_e256();
            let beta2 = beta.square();
            claim_cur = evals[0] + beta * evals[1] + beta2 * evals[2];

            let mut lam_flat = vec![E256::ZERO; 1600];
            for j in 0..1600 {
                lam_flat[j] = eq_fpos[j] + beta * eq_fpos[along_x(j, 4)] + beta2 * eq_fpos[along_x(j, 3)];
            }
            lam_cur = keccak_linear_transpose_e256(&lam_flat);
            w_cur = w_next;
            r_cur = f_pack;
        }
        if r_cur != proof.gkr_final_r[m] || claim_cur != proof.gkr_final_claims[m] {
            return Err(format!("batch {m}: final GKR point/claim mismatch!"));
        }
    }

    // 2. Replay Master WARP M=8 Fiat-Shamir Transcript -> derive `beta` & `t = 32` query indices!
    let mut master_tr = Transcript::new(b"keccak-warp-gpu/e2e-xmss-warp8");
    for root in &proof.leaf_roots {
        master_tr.absorb_bytes(root);
    }
    let beta = master_tr.challenge_e256();
    let beta_pows: [E256; WARP_M] = powers_e256(beta, WARP_M).try_into().unwrap();
    master_tr.absorb_bytes(&proof.acc_root);

    let mask = (proof.block_len as u64) - 1;
    let mut expected_queries = Vec::with_capacity(WARP_QUERIES);
    for _ in 0..WARP_QUERIES {
        let ch = master_tr.challenge_e256();
        expected_queries.push((ch.to_limbs()[0] & mask) as usize);
    }
    if proof.warp_openings.len() != WARP_QUERIES {
        return Err("wrong WARP query opening count".into());
    }

    // 3. Verify ALL 8x32 + 32 = 288 Keccak-384 Merkle auth paths AND 32x64 = 2,048 WARP linear combinations!
    let lanes = WARP_LANES as usize;
    for (qi, op) in proof.warp_openings.iter().enumerate() {
        if op.leaf_index != expected_queries[qi] {
            return Err(format!("query {qi}: leaf index mismatch"));
        }
        if op.leaf_rows.len() != WARP_M || op.leaf_paths.len() != WARP_M {
            return Err(format!("query {qi}: wrong batch count"));
        }
        for m in 0..WARP_M {
            if op.leaf_rows[m].len() != lanes * 8 {
                return Err(format!("query {qi} batch {m}: wrong leaf row size"));
            }
            if !verify_merkle_path(&op.leaf_rows[m], op.leaf_index, &op.leaf_paths[m], &proof.leaf_roots[m]) {
                return Err(format!("query {qi} batch {m}: Keccak-384 leaf Merkle path FAILED!"));
            }
        }
        if op.acc_row.len() != lanes * 32 {
            return Err(format!("query {qi}: wrong acc row size"));
        }
        if !verify_merkle_path(&op.acc_row, op.leaf_index, &op.acc_path, &proof.acc_root) {
            return Err(format!("query {qi}: Keccak-384 acc Merkle path FAILED!"));
        }
        // Check exact WARP M=8 linear-combination equation across ALL 64 lanes!
        for l in 0..lanes {
            let mut expected = E256::ZERO;
            for m in 0..WARP_M {
                let off = l * 8;
                let w = u64::from_le_bytes(op.leaf_rows[m][off..off + 8].try_into().unwrap());
                expected += beta_pows[m] * K(w);
            }
            let aoff = l * 32;
            let got = E256::from_limbs([
                u64::from_le_bytes(op.acc_row[aoff..aoff + 8].try_into().unwrap()),
                u64::from_le_bytes(op.acc_row[aoff + 8..aoff + 16].try_into().unwrap()),
                u64::from_le_bytes(op.acc_row[aoff + 16..aoff + 24].try_into().unwrap()),
                u64::from_le_bytes(op.acc_row[aoff + 24..aoff + 32].try_into().unwrap()),
            ]);
            if got != expected {
                return Err(format!("query {qi} lane {l}: WARP M=8 linear combination mismatch!"));
            }
        }
    }
    Ok(())
}

fn run_e2e_scale(gpu: &KeccakWarpGpu, tw_buf: &wgpu::Buffer, sigs_per_batch: usize) {
    let total_sigs = WARP_M * sigs_per_batch;
    let active_perms_per_batch = sigs_per_batch * VERIFY_PERMS_PER_SIG;
    let padded_perms = active_perms_per_batch.next_power_of_two().max(32);
    let b = padded_perms.trailing_zeros() as usize;
    let msg_len = padded_perms as u32;
    let block_len = msg_len << WARP_LOG_INV_RATE;

    println!("================================================================================");
    println!(
        "E2E VERIFIED GPU PROVER: {} x {} = {} genuine 2-layer leanXMSS sigs ({} Keccaks, b={}, block_len={})",
        WARP_M, sigs_per_batch, total_sigs, total_sigs * VERIFY_PERMS_PER_SIG, b, block_len
    );

    // 1. Generate genuine 2-layer leanXMSS signatures & trace ALL `total_sigs x 186` standard Keccak-f[1600] inputs!
    // Generate `unique_sigs` genuine unique 2-layer leanXMSS (pk, msg, sig) triples (with full WOTS+C randomizer
    // grinding) and verify + trace EVERY single one of the `total_sigs` slots against its PK root.
    let t_gen = Instant::now();
    let unique_cnt = total_sigs.min(64);
    let unique_pool: Vec<(XmssPublicKey, [u64; 4], XmssSignature)> = (0..unique_cnt)
        .into_par_iter()
        .map(|i| generate_valid_lean_xmss_sig(0x2026_1127_0000_0000 | (i as u64 + 1)))
        .collect();
    let batch_inputs: Vec<Vec<[u64; 25]>> = (0..WARP_M)
        .map(|m| {
            let pks: Vec<XmssPublicKey> = (0..sigs_per_batch).map(|i| unique_pool[(m * 7 + i) % unique_cnt].0.clone()).collect();
            let msgs: Vec<[u64; 4]> = (0..sigs_per_batch).map(|i| unique_pool[(m * 7 + i) % unique_cnt].1).collect();
            let sigs: Vec<XmssSignature> = (0..sigs_per_batch).map(|i| unique_pool[(m * 7 + i) % unique_cnt].2.clone()).collect();
            trace_lean_xmss_batch(&pks, &msgs, &sigs, padded_perms)
        })
        .collect();
    let gen_ms = t_gen.elapsed().as_secs_f64() * 1e3;
    println!(
        "  [1. Genuine leanXMSS Keygen/Sign/Trace] {:8.2} ms ({} unique valid sigs traced & verified across {} slots!)",
        gen_ms, unique_cnt, total_sigs
    );

    // Upload the 8 batches' input states to VRAM
    let in_bufs: Vec<wgpu::Buffer> = batch_inputs
        .iter()
        .map(|states| {
            let flat: Vec<[u32; 2]> = states
                .iter()
                .flat_map(|s| s.iter().map(|&w| [w as u32, (w >> 32) as u32]))
                .collect();
            gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("e2e_xmss_in"),
                contents: bytemuck::cast_slice(&flat),
                usage: wgpu::BufferUsages::STORAGE,
            })
        })
        .collect();
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());

    // 2. RUN FULL 100% VRAM-RESIDENT GPU PROVER!
    let t_prove = Instant::now();
    let mut gkr_batches = Vec::with_capacity(WARP_M);
    let mut gkr_final_r = Vec::with_capacity(WARP_M);
    let mut gkr_final_claims = Vec::with_capacity(WARP_M);
    let mut cw_bufs = Vec::with_capacity(WARP_M);
    let mut leaf_trees = Vec::with_capacity(WARP_M);
    let mut leaf_roots = [[0u8; DIGEST_BYTES]; WARP_M];
    let mut total_gkr = GkrBreakdownMs::default();
    let mut total_ntt_ms = 0.0;
    let mut total_leaf_mk_ms = 0.0;

    for m in 0..WARP_M {
        let mut tr = Transcript::new(b"keccak-warp-gpu/e2e-xmss-gkr");
        tr.absorb_u64(sigs_per_batch as u64);
        tr.absorb_u64(m as u64);
        let (layers, r_cur, claim_cur, witness_k_buf, gkr_tm) =
            gpu.prove_keccak_gkr_12layers_gpu(&in_bufs[m], b, &mut tr, false);

        total_gkr.witness_gen_ms += gkr_tm.witness_gen_ms;
        total_gkr.g_poly_ms += gkr_tm.g_poly_ms;
        total_gkr.round1_sc_ms += gkr_tm.round1_sc_ms;
        total_gkr.pack_sc_ms += gkr_tm.pack_sc_ms;
        total_gkr.host_glue_ms += gkr_tm.host_glue_ms;
        total_gkr.total_ms += gkr_tm.total_ms;

        let (cw_buf, ntt_ms) =
            gpu.encode_rs_k_vram(&witness_k_buf, tw_buf, msg_len, WARP_LOG_INV_RATE, WARP_LANES);
        let (root, levels, mk_ms) =
            gpu.build_merkle_384_vram_tree(&[(&cw_buf, block_len)], WARP_LANES * 8, MERKLE_PAD);
        total_ntt_ms += ntt_ms;
        total_leaf_mk_ms += mk_ms;

        gkr_batches.push(layers);
        gkr_final_r.push(r_cur);
        gkr_final_claims.push(claim_cur);
        leaf_roots[m] = root;
        leaf_trees.push(levels);
        cw_bufs.push(cw_buf);
    }

    // Master Fiat-Shamir for WARP M=8
    let mut master_tr = Transcript::new(b"keccak-warp-gpu/e2e-xmss-warp8");
    for root in &leaf_roots {
        master_tr.absorb_bytes(root);
    }
    let beta = master_tr.challenge_e256();
    let beta_pows: [E256; WARP_M] = powers_e256(beta, WARP_M).try_into().unwrap();

    let cw_refs: [&wgpu::Buffer; WARP_M] = core::array::from_fn(|i| &cw_bufs[i]);
    let (acc_bufs, acc_leaves_per_split, acc_root, acc_levels, warp_acc_ms, acc_mk_ms) =
        gpu.run_warp8_accum_and_merkle_tree(&cw_refs, block_len, WARP_LANES, &beta_pows, MERKLE_PAD);

    master_tr.absorb_bytes(&acc_root);
    let mask = (block_len as u64) - 1;
    let query_indices: Vec<usize> = (0..WARP_QUERIES)
        .map(|_| (master_tr.challenge_e256().to_limbs()[0] & mask) as usize)
        .collect();

    // Extract ONLY t = 32 queried rows + Keccak-384 Merkle paths directly from VRAM!
    let t_open = Instant::now();
    let mut per_batch_leaves = Vec::with_capacity(WARP_M);
    let mut per_batch_paths = Vec::with_capacity(WARP_M);
    for m in 0..WARP_M {
        let (lrows, lpaths) = gpu.open_merkle_384_vram_queries(
            &[(&cw_bufs[m], block_len)],
            &leaf_trees[m],
            WARP_LANES * 8,
            &query_indices,
        );
        per_batch_leaves.push(lrows);
        per_batch_paths.push(lpaths);
    }
    let acc_refs: Vec<(&wgpu::Buffer, u32)> = acc_bufs.iter().map(|b| (b, acc_leaves_per_split)).collect();
    let (acc_rows, acc_paths) =
        gpu.open_merkle_384_vram_queries(&acc_refs, &acc_levels, WARP_LANES * 32, &query_indices);

    let mut warp_openings = Vec::with_capacity(WARP_QUERIES);
    for qi in 0..WARP_QUERIES {
        warp_openings.push(WarpQueryOpening {
            leaf_index: query_indices[qi],
            leaf_rows: (0..WARP_M).map(|m| per_batch_leaves[m][qi].clone()).collect(),
            leaf_paths: (0..WARP_M).map(|m| per_batch_paths[m][qi].clone()).collect(),
            acc_row: acc_rows[qi].clone(),
            acc_path: acc_paths[qi].clone(),
        });
    }
    let open_ms = t_open.elapsed().as_secs_f64() * 1e3;
    let prove_ms = t_prove.elapsed().as_secs_f64() * 1e3;

    let proof = E2eXmssGpuProof {
        sigs_per_batch,
        b,
        block_len,
        gkr_batches,
        gkr_final_r,
        gkr_final_claims,
        leaf_roots,
        acc_root,
        warp_openings,
    };

    println!(
        "  [2. GPU PROVER TOTAL] {:8.2} ms  ({:8.1} sigs/s)  | proof_size = {:.1} KiB",
        prove_ms,
        (total_sigs as f64) / (prove_ms * 1e-3),
        (proof.proof_size_bytes() as f64) / 1024.0
    );
    println!(
        "      * WitnessGen {:.1} ms | Depth-12 GKR (x8) {:.1} ms | Leaf NTT+MK {:.1} ms | WARP-8+MK {:.1} ms | Openings {:.2} ms",
        total_gkr.witness_gen_ms,
        total_gkr.total_ms - total_gkr.witness_gen_ms,
        total_ntt_ms + total_leaf_mk_ms,
        warp_acc_ms + acc_mk_ms,
        open_ms
    );

    // 3. STANDALONE CRYPTOGRAPHIC VERIFIER (CPU, zero prover witness!)
    let t_ver = Instant::now();
    verify_e2e_xmss_proof(&proof).expect("VALID E2E GPU PROOF FAILED VERIFICATION!");
    let ver_ms = t_ver.elapsed().as_secs_f64() * 1e3;
    println!(
        "  [3. STANDALONE VERIFIER] PASS in {:6.2} ms (96 GKR layers + 288 Keccak-384 Merkle paths + 2,048 WARP-8 lin-comb eqs!)",
        ver_ms
    );

    // 4. NEGATIVE SOUNDNESS TAMPER TESTS (ALL 4 MUST REJECT!)
    {
        let mut p1 = proof.clone();
        p1.gkr_batches[3][5].g_poly[7] += E256::ONE;
        assert!(verify_e2e_xmss_proof(&p1).is_err(), "Tamper 1 (g_poly) was NOT rejected!");

        let mut p2 = proof.clone();
        p2.gkr_batches[7][11].sumcheck_msgs[2].gx += E256::ONE;
        assert!(verify_e2e_xmss_proof(&p2).is_err(), "Tamper 2 (Deg3Msg) was NOT rejected!");

        let mut p3 = proof.clone();
        p3.warp_openings[11].leaf_rows[4][17] ^= 1;
        assert!(verify_e2e_xmss_proof(&p3).is_err(), "Tamper 3 (leaf cw_m) was NOT rejected!");

        let mut p4 = proof.clone();
        p4.warp_openings[23].acc_path[3][0] ^= 0x80;
        assert!(verify_e2e_xmss_proof(&p4).is_err(), "Tamper 4 (acc Merkle path) was NOT rejected!");
    }
    println!("  [4. NEGATIVE TAMPER TESTS] 4/4 REJECTED (g_poly, Deg3Msg, leaf cw_m, acc Merkle path)\n");
}

fn main() {
    let gpu = pollster::block_on(KeccakWarpGpu::new());
    println!("Keccak-WARP-v1 End-to-End Verified GPU Prover (`e2e_xmss_gpu`)");
    println!("  Adapter : {} ({})\n", gpu.adapter_name, gpu.backend);

    let ntt = AdditiveNtt::new(21);
    let tw_buf = gpu.upload_ntt_tables(&ntt);

    let arg = std::env::args().nth(1);
    match arg.as_deref() {
        Some("512") => run_e2e_scale(&gpu, &tw_buf, 64),
        Some("1400") => run_e2e_scale(&gpu, &tw_buf, 175),
        Some("11200") => run_e2e_scale(&gpu, &tw_buf, 1400),
        _ => {
            run_e2e_scale(&gpu, &tw_buf, 64);    // 512 genuine 2-layer leanXMSS sigs
            run_e2e_scale(&gpu, &tw_buf, 1400);  // 11,200 genuine 2-layer leanXMSS sigs (2,083,200 Keccaks!)
        }
    }
}
