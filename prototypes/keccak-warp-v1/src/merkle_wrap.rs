//! PQ-Safe Merkle-Only "WARP-then-Wrap" Prover & Standalone Verifier (`Keccak-WARP-v1` Milestone 7).
//!
//! Replaces ALL Keccak-384 Merkle sibling paths from outer `WARP-8` (9 trees) and outer `WHIR`
//! (3–4 trees) with ONE single terminal `E256` + `Keccak-384` proof over strictly standard
//! 24-round Ethereum Keccak-f[1600]:
//!   1. Deterministic Pruned-Forest Topology (100% public from opened leaf indices + roots)
//!   2. Depth-12 Standard 24-Round Keccak-384 GKR (`output_state[0..6]` at slots `25..31`)
//!   3. Linear Merkle-Forest Wiring + Padding/Capacity + Expected-Root Constraints combined with
//!      Binius64 Ring-Switching (`K -> E256`) into ONE `(b_wrap + 6)`-round degree-2 sumcheck
//!   4. Terminal Factor-641 Binary-FRS `K`-valued L0 WHIR Opening (`l0_base_field = true`,
//!      `+1` union-bound query margin matching Lean 4 `warp_then_wrap_shared_ro_qrom`!)

use std::collections::BTreeMap;

use rayon::prelude::*;

use crate::codec::{ByteReader, ByteWriter, CodecError};
use crate::field::{E256, K, powers_e256};
use crate::frs::BinaryFrsPfa;
use crate::keccak384::{
    COMPRESS_384_PAD_LANE12, Digest384, Transcript, keccak_f1600_rounds_raw,
};
use crate::keccak_gkr::{
    Deg2Msg, GkrOutMode, KeccakGkrProof, RingSwitchMap, SLOT_MID_BASE, SLOT_WRAP_OUT_BASE,
    SLOTS_LOG, SLOTS_PER_PERM, prove_keccak_gkr_384, verify_keccak_gkr_384,
};
use crate::merkle::{PrunedMerklePublic, PrunedMerkleWitness};
use crate::ntt::AdditiveNtt;
use crate::warp::{
    AccumulatedClaim, WarpParams, commit_witness_frs, eq_table_e256,
};
use crate::whir_decider::{
    L0CodeMode, SecurityLevel, WhirConfig, WhirProof, prove_whir_decider_k, verify_whir_decider_ex,
};

#[inline]
fn digest_to_lanes(d: &Digest384) -> [u64; 6] {
    core::array::from_fn(|l| u64::from_le_bytes(d[l * 8..(l + 1) * 8].try_into().unwrap()))
}

#[inline]
fn lanes_to_digest(lanes: &[u64; 6]) -> Digest384 {
    let mut out = [0u8; 48];
    for l in 0..6 {
        out[l * 8..(l + 1) * 8].copy_from_slice(&lanes[l].to_le_bytes());
    }
    out
}

/// Deterministic public wire source for each child of an internal Merkle compression row `t`.
#[derive(Clone, Copy, Debug)]
enum WireSource {
    /// Opened outer leaf digest (computed by verifier via `hash_leaf_384`).
    PublicLeaf([u64; 6]),
    /// Output digest `out[0..6]` of earlier compression row `tc < t`.
    ChildRow(usize),
    /// Prover-only Merkle sibling `(tree_idx, sibling_idx)` (NEVER serialized in proof!).
    PrivateSibling(usize, usize),
}

#[derive(Clone, Copy, Debug)]
struct ForestRow {
    left: WireSource,
    right: WireSource,
}

/// Deterministic public Merkle-forest circuit topology reconstructed identically by prover & verifier
/// from `trees: &[PrunedMerklePublic]` (opened leaf indices + digests + expected roots).
struct MerkleForestTopology {
    rows: Vec<ForestRow>,
    /// `(t_root, expected_root_lanes)` for every tree in `trees`.
    root_checks: Vec<(usize, [u64; 6])>,
    /// Expected sibling count per tree (checked by prover against witness).
    siblings_per_tree: Vec<usize>,
    /// `b_wrap = log2(rows.len().next_power_of_two().max(16))`.
    b_wrap: usize,
}

fn build_merkle_forest_topology(
    trees: &[PrunedMerklePublic],
) -> Result<MerkleForestTopology, &'static str> {
    if trees.is_empty() {
        return Err("merkle_wrap: empty tree forest");
    }
    let mut rows = Vec::new();
    let mut root_checks = Vec::with_capacity(trees.len());
    let mut siblings_per_tree = Vec::with_capacity(trees.len());

    for (tree_idx, tree) in trees.iter().enumerate() {
        let n = tree.num_leaves_pow2;
        if !n.is_power_of_two() || n < 2 || tree.leaf_digests.is_empty() {
            return Err("merkle_wrap: invalid tree parameters");
        }
        let mut cur_map: BTreeMap<usize, WireSource> = BTreeMap::new();
        for &(idx, ref dig) in &tree.leaf_digests {
            if idx >= n {
                return Err("merkle_wrap: leaf index out of bounds");
            }
            if cur_map
                .insert(n + idx, WireSource::PublicLeaf(digest_to_lanes(dig)))
                .is_some()
            {
                return Err("merkle_wrap: duplicate leaf index");
            }
        }
        let mut sib_count = 0usize;
        while !(cur_map.len() == 1 && cur_map.contains_key(&1)) {
            let mut next_map: BTreeMap<usize, WireSource> = BTreeMap::new();
            let keys: Vec<usize> = cur_map.keys().copied().collect();
            let mut i = 0usize;
            while i < keys.len() {
                let node = keys[i];
                let sib = node ^ 1;
                let parent = node >> 1;
                let (left, right) = if i + 1 < keys.len() && keys[i + 1] == sib {
                    let l = cur_map[&node];
                    let r = cur_map[&sib];
                    i += 2;
                    (l, r)
                } else {
                    let sib_src = WireSource::PrivateSibling(tree_idx, sib_count);
                    sib_count += 1;
                    let me = cur_map[&node];
                    i += 1;
                    if node & 1 == 0 {
                        (me, sib_src)
                    } else {
                        (sib_src, me)
                    }
                };
                let t = rows.len();
                rows.push(ForestRow { left, right });
                next_map.insert(parent, WireSource::ChildRow(t));
            }
            cur_map = next_map;
        }
        let Some(&WireSource::ChildRow(t_root)) = cur_map.get(&1) else {
            return Err("merkle_wrap: degenerate single-node tree");
        };
        root_checks.push((t_root, digest_to_lanes(&tree.expected_root)));
        siblings_per_tree.push(sib_count);
    }

    let padded_perms = rows.len().next_power_of_two().max(16);
    let b_wrap = padded_perms.trailing_zeros() as usize;
    Ok(MerkleForestTopology {
        rows,
        root_checks,
        siblings_per_tree,
        b_wrap,
    })
}

/// Build the exact `2^{b_wrap + 6}` `K`-element committed witness `Q_wrap` for all internal
/// Keccak-384 Merkle compressions in `witnesses`, verifying all root digests during witness gen.
fn build_merkle_wrap_witness_k(
    topo: &MerkleForestTopology,
    witnesses: &[PrunedMerkleWitness],
) -> Result<Vec<K>, &'static str> {
    if witnesses.len() != topo.siblings_per_tree.len() {
        return Err("merkle_wrap: witness count mismatch");
    }
    for (w, &exp_sibs) in witnesses.iter().zip(&topo.siblings_per_tree) {
        if w.siblings.len() != exp_sibs {
            return Err("merkle_wrap: witness sibling count mismatch");
        }
    }

    let n_perms = 1usize << topo.b_wrap;
    let mut witness = vec![K::ZERO; n_perms * SLOTS_PER_PERM];
    let mut row_outputs: Vec<[u64; 6]> = Vec::with_capacity(topo.rows.len());

    let resolve = |src: WireSource, row_outputs: &[[u64; 6]]| -> [u64; 6] {
        match src {
            WireSource::PublicLeaf(lanes) => lanes,
            WireSource::ChildRow(tc) => row_outputs[tc],
            WireSource::PrivateSibling(ti, si) => digest_to_lanes(&witnesses[ti].siblings[si]),
        }
    };

    for (t, row) in topo.rows.iter().enumerate() {
        let left = resolve(row.left, &row_outputs);
        let right = resolve(row.right, &row_outputs);
        let mut st = [0u64; 25];
        st[..6].copy_from_slice(&left);
        st[6..12].copy_from_slice(&right);
        st[12] = COMPRESS_384_PAD_LANE12;

        let mut mid = st;
        keccak_f1600_rounds_raw(&mut mid, 0, 12);
        let mut out = mid;
        keccak_f1600_rounds_raw(&mut out, 12, 24);

        let out6: [u64; 6] = core::array::from_fn(|l| out[l]);
        row_outputs.push(out6);

        let base = t * SLOTS_PER_PERM;
        for lane in 0..25 {
            witness[base + lane] = K(st[lane]);
            witness[base + SLOT_MID_BASE + lane] = K(mid[lane]);
        }
        for lane in 0..6 {
            witness[base + SLOT_WRAP_OUT_BASE + lane] = K(out6[lane]);
        }
    }

    // Verify roots match expected roots in witness build (catches prover bugs immediately!)
    for (ti, &(t_root, exp_root)) in topo.root_checks.iter().enumerate() {
        if lanes_to_digest(&row_outputs[t_root]) != lanes_to_digest(&exp_root) {
            return Err(if ti == 0 {
                "merkle_wrap: tree 0 root mismatch in witness"
            } else {
                "merkle_wrap: tree root mismatch in witness"
            });
        }
    }

    // Fill padding rows with valid zero-input 24-round Keccak-f[1600] states
    let mut pad_mid = [0u64; 25];
    keccak_f1600_rounds_raw(&mut pad_mid, 0, 12);
    let mut pad_out = pad_mid;
    keccak_f1600_rounds_raw(&mut pad_out, 12, 24);
    for t in topo.rows.len()..n_perms {
        let base = t * SLOTS_PER_PERM;
        for lane in 0..25 {
            witness[base + SLOT_MID_BASE + lane] = K(pad_mid[lane]);
        }
        for lane in 0..6 {
            witness[base + SLOT_WRAP_OUT_BASE + lane] = K(pad_out[lane]);
        }
    }

    Ok(witness)
}

/// Absorb all public Merkle-forest statements (`expected_root`, `num_leaves_pow2`, and every
/// `(leaf_idx, leaf_digest)`) into the unified Fiat-Shamir Keccak-384 transcript!
fn absorb_merkle_forest_public(trees: &[PrunedMerklePublic], tr: &mut Transcript) {
    tr.absorb_u64(trees.len() as u64);
    for tree in trees {
        tr.absorb_digest(&tree.expected_root);
        tr.absorb_u64(tree.num_leaves_pow2 as u64);
        tr.absorb_u64(tree.leaf_digests.len() as u64);
        for &(idx, ref dig) in &tree.leaf_digests {
            tr.absorb_u64(idx as u64);
            tr.absorb_digest(dig);
        }
    }
}

/// Derive the exact wrap WHIR configuration:
/// Factor-641 Binary-FRS at L0, **`K`-valued L0 (`l0_base_field = true`)**, and strict Lean 4
/// **`+1` union-bound query margin (`extra_queries = 1`)** at every WHIR level!
pub fn derive_wrap_whir_config(
    b_wrap: usize,
    security: SecurityLevel,
    override_grind: Option<u32>,
) -> WhirConfig {
    let mu_wrap = b_wrap + SLOTS_LOG;
    let mut cfg = WhirConfig::derive_with_mode_ex(
        mu_wrap,
        security,
        L0CodeMode::Factor641BinaryFrsCapacity,
        true, // K-valued L0 (`8 B/elem` instead of `32 B/elem`!)
        1,    // Strict Lean 4 `warp_then_wrap_shared_ro_qrom` `+1` query union-bound margin!
    );
    if let Some(g) = override_grind {
        cfg.query_grind_bits = g;
        if cfg.fold_grind_bits > 0 {
            cfg.fold_grind_bits = g.min(cfg.fold_grind_bits);
        }
        if cfg.batch_grind_bits > 0 {
            cfg.batch_grind_bits = g.min(cfg.batch_grind_bits);
        }
    }
    cfg
}

/// Serialized terminal Merkle-Only "WARP-then-Wrap" proof over `E256` + `Keccak-384`
/// proving ALL outer `WARP-8` + `WHIR` Keccak-384 Merkle sibling compressions in ONE shot!
#[derive(Clone, Debug)]
pub struct MerkleWrapProof {
    pub b_wrap: usize,
    pub root_wrap: Digest384,
    pub gkr: KeccakGkrProof,
    /// `(b_wrap + 6)`-round degree-2 sumcheck reducing `sum_u W_wrap(u) * Q_wrap(u) == T_wrap`
    /// to a single point claim `(root_wrap, r_wrap, v_wrap)`.
    pub combine_sc: Vec<Deg2Msg>,
    pub v_wrap: E256,
    /// Terminal Factor-641 Binary-FRS `K`-valued L0 WHIR opening with `+1` union-bound query margin.
    pub whir_proof: WhirProof,
}

impl MerkleWrapProof {
    pub fn write(&self, w: &mut ByteWriter, security: SecurityLevel) {
        let cfg = derive_wrap_whir_config(self.b_wrap, security, None);
        w.write_u32(self.b_wrap as u32);
        w.write_digest(&self.root_wrap);
        self.gkr.write_with_mode(w, GkrOutMode::Keccak384_6Lanes);
        w.write_u32(self.combine_sc.len() as u32);
        for msg in &self.combine_sc {
            msg.write(w);
        }
        w.write_e256(self.v_wrap);
        self.whir_proof.write(w, &cfg);
    }

    pub fn read(r: &mut ByteReader<'_>, security: SecurityLevel) -> Result<Self, CodecError> {
        let b_wrap = r.read_u32()? as usize;
        if b_wrap < 4 || b_wrap > 18 {
            return Err(CodecError::InvalidLength);
        }
        let cfg = derive_wrap_whir_config(b_wrap, security, None);
        let root_wrap = r.read_digest()?;
        let gkr = KeccakGkrProof::read_with_mode(r, b_wrap, GkrOutMode::Keccak384_6Lanes)?;
        let sc_len = r.read_u32()? as usize;
        if sc_len != b_wrap + SLOTS_LOG {
            return Err(CodecError::InvalidLength);
        }
        let mut combine_sc = Vec::with_capacity(sc_len);
        for _ in 0..sc_len {
            combine_sc.push(Deg2Msg::read(r)?);
        }
        let v_wrap = r.read_e256()?;
        let whir_proof = WhirProof::read(r, &cfg)?;
        Ok(Self {
            b_wrap,
            root_wrap,
            gkr,
            combine_sc,
            v_wrap,
            whir_proof,
        })
    }
}

/// Shared linear Merkle-forest constraint challenges drawn identically by prover & verifier.
struct MerkleLinearChallenges {
    w0: E256,
    w1: E256,
    w2: E256,
    w3: E256,
    r_row: Vec<E256>,
    gl: Vec<E256>,
    gr: Vec<E256>,
}

impl MerkleLinearChallenges {
    fn sample(b_wrap: usize, num_trees: usize, tr: &mut Transcript) -> Self {
        let w_merkle = tr.challenge_e256();
        let r_row: Vec<E256> = (0..b_wrap).map(|_| tr.challenge_e256()).collect();
        let gamma_sub = tr.challenge_e256();
        let gs = powers_e256(gamma_sub, 4);
        let gamma_lane = tr.challenge_e256();
        let gl = powers_e256(gamma_lane, 13);
        let gamma_root = tr.challenge_e256();
        let gr = powers_e256(gamma_root, num_trees);
        Self {
            w0: w_merkle * gs[0],
            w1: w_merkle * gs[1],
            w2: w_merkle * gs[2],
            w3: w_merkle * gs[3],
            r_row,
            gl,
            gr,
        }
    }

    /// Public expected linear target `T_merkle` (depends ONLY on public leaves, padding constant,
    /// and expected roots — computed identically by prover & verifier!).
    fn public_target(&self, topo: &MerkleForestTopology, eq_row: &[E256]) -> E256 {
        let mut sum_eq_active = E256::ZERO;
        let mut acc_left = E256::ZERO;
        let mut acc_right = E256::ZERO;
        for (t, row) in topo.rows.iter().enumerate() {
            let er = eq_row[t];
            sum_eq_active += er;
            if let WireSource::PublicLeaf(lanes) = row.left {
                let mut dot = E256::ZERO;
                for l in 0..6 {
                    dot += self.gl[l] * K(lanes[l]);
                }
                acc_left += er * dot;
            }
            if let WireSource::PublicLeaf(lanes) = row.right {
                let mut dot = E256::ZERO;
                for l in 0..6 {
                    dot += self.gl[l] * K(lanes[l]);
                }
                acc_right += er * dot;
            }
        }
        let mut acc_roots = E256::ZERO;
        for (ti, &(_, exp_root)) in topo.root_checks.iter().enumerate() {
            let mut dot = E256::ZERO;
            for l in 0..6 {
                dot += self.gl[l] * K(exp_root[l]);
            }
            acc_roots += self.gr[ti] * dot;
        }
        let t_pad = self.w0 * sum_eq_active * self.gl[0] * K(COMPRESS_384_PAD_LANE12);
        t_pad + self.w1 * acc_left + self.w2 * acc_right + self.w3 * acc_roots
    }

    /// Add `W_merkle` directly onto `w_full: &mut [E256]` (length `2^{b_wrap + 6}`)!
    fn add_to_weight_table(&self, topo: &MerkleForestTopology, eq_row: &[E256], w_full: &mut [E256]) {
        for (t, row) in topo.rows.iter().enumerate() {
            let er = eq_row[t];
            let base = t << SLOTS_LOG;
            // Sub-constraint 0: padding (`slot 12`) & zero capacity (`slots 13..25`)
            let c0 = self.w0 * er;
            for k in 0..13 {
                w_full[base + 12 + k] += c0 * self.gl[k];
            }
            // Sub-constraint 1: left wire (`slots 0..6`)
            match row.left {
                WireSource::PublicLeaf(_) => {
                    let c1 = self.w1 * er;
                    for l in 0..6 {
                        w_full[base + l] += c1 * self.gl[l];
                    }
                }
                WireSource::ChildRow(tc) => {
                    let c1 = self.w1 * er;
                    let cbase = (tc << SLOTS_LOG) + SLOT_WRAP_OUT_BASE;
                    for l in 0..6 {
                        let term = c1 * self.gl[l];
                        w_full[base + l] += term;
                        w_full[cbase + l] += term;
                    }
                }
                WireSource::PrivateSibling(_, _) => {}
            }
            // Sub-constraint 2: right wire (`slots 6..12`)
            match row.right {
                WireSource::PublicLeaf(_) => {
                    let c2 = self.w2 * er;
                    for l in 0..6 {
                        w_full[base + 6 + l] += c2 * self.gl[l];
                    }
                }
                WireSource::ChildRow(tc) => {
                    let c2 = self.w2 * er;
                    let cbase = (tc << SLOTS_LOG) + SLOT_WRAP_OUT_BASE;
                    for l in 0..6 {
                        let term = c2 * self.gl[l];
                        w_full[base + 6 + l] += term;
                        w_full[cbase + l] += term;
                    }
                }
                WireSource::PrivateSibling(_, _) => {}
            }
        }
        // Sub-constraint 3: expected tree roots (`out[0..6](t_root) == expected_root`)
        for (ti, &(t_root, _)) in topo.root_checks.iter().enumerate() {
            let c3 = self.w3 * self.gr[ti];
            let rbase = (t_root << SLOTS_LOG) + SLOT_WRAP_OUT_BASE;
            for l in 0..6 {
                w_full[rbase + l] += c3 * self.gl[l];
            }
        }
    }

    /// Exact verifier evaluation `W_merkle(r_wrap)` in ONE O(`rows.len()`) pass (~0.5 ms)!
    fn eval_at(&self, topo: &MerkleForestTopology, eq_row: &[E256], r_wrap: &[E256]) -> E256 {
        let b = topo.b_wrap;
        let eq_perm = eq_table_e256(&r_wrap[..b]);
        let eq_slot = eq_table_e256(&r_wrap[b..]);

        let s_pad = (0..13).fold(E256::ZERO, |a, k| a + self.gl[k] * eq_slot[12 + k]);
        let s_left = (0..6).fold(E256::ZERO, |a, l| a + self.gl[l] * eq_slot[l]);
        let s_right = (0..6).fold(E256::ZERO, |a, l| a + self.gl[l] * eq_slot[6 + l]);
        let s_out = (0..6).fold(E256::ZERO, |a, l| {
            a + self.gl[l] * eq_slot[SLOT_WRAP_OUT_BASE + l]
        });

        let mut acc_pad = E256::ZERO;
        let mut acc_l = E256::ZERO;
        let mut acc_r = E256::ZERO;
        for (t, row) in topo.rows.iter().enumerate() {
            let er = eq_row[t];
            let ep = eq_perm[t];
            acc_pad += er * ep;
            match row.left {
                WireSource::PublicLeaf(_) => acc_l += er * ep * s_left,
                WireSource::ChildRow(tc) => acc_l += er * (ep * s_left + eq_perm[tc] * s_out),
                WireSource::PrivateSibling(_, _) => {}
            }
            match row.right {
                WireSource::PublicLeaf(_) => acc_r += er * ep * s_right,
                WireSource::ChildRow(tc) => acc_r += er * (ep * s_right + eq_perm[tc] * s_out),
                WireSource::PrivateSibling(_, _) => {}
            }
        }
        let mut acc_root = E256::ZERO;
        for (ti, &(t_root, _)) in topo.root_checks.iter().enumerate() {
            acc_root += self.gr[ti] * eq_perm[t_root];
        }

        self.w0 * acc_pad * s_pad + self.w1 * acc_l + self.w2 * acc_r + self.w3 * acc_root * s_out
    }
}

/// Prove ALL pruned Keccak-384 Merkle trees in `witnesses` using ONE PQ-safe `E256` + `Keccak-384`
/// Depth-12 standard-24-round Keccak GKR + Factor-641 Binary-FRS `K`-L0 WHIR proof!
pub fn prove_merkle_wrap(
    witnesses: &[PrunedMerkleWitness],
    security: SecurityLevel,
    ntt: &AdditiveNtt,
    pfa_opt: Option<&BinaryFrsPfa>,
    override_grind: Option<u32>,
    tr: &mut Transcript,
) -> Result<MerkleWrapProof, &'static str> {
    let public_trees: Vec<PrunedMerklePublic> = witnesses.iter().map(|w| w.public.clone()).collect();
    absorb_merkle_forest_public(&public_trees, tr);

    let topo = build_merkle_forest_topology(&public_trees)?;
    let b_wrap = topo.b_wrap;
    let mu_wrap = b_wrap + SLOTS_LOG;
    let witness_k = build_merkle_wrap_witness_k(&topo, witnesses)?;

    let whir_cfg = derive_wrap_whir_config(b_wrap, security, override_grind);
    let frs_spec = whir_cfg.l0_frs.as_ref().expect("wrap uses Factor-641 FRS");
    let owned_pfa: Option<BinaryFrsPfa> = match pfa_opt {
        Some(p) if p.n == frs_spec.n_frs => None,
        _ => Some(frs_spec.build_pfa()),
    };
    let pfa = match pfa_opt {
        Some(p) if p.n == frs_spec.n_frs => p,
        _ => owned_pfa.as_ref().unwrap(),
    };
    let commit_params = WarpParams::frs(1, frs_spec, whir_cfg.queries[0], whir_cfg.query_grind_bits);
    let committed = if commit_params.lanes() == 2 {
        let mut grid2: Vec<[K; 2]> =
            unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(pfa.n) };
        crate::warp::commit_witness_frs_2lanes_with_scratch(&commit_params, pfa, witness_k, &mut grid2)
    } else {
        commit_witness_frs(&commit_params, pfa, witness_k)
    };
    let root_wrap = committed.claim.root;

    tr.absorb_u64(b_wrap as u64);
    tr.absorb_digest(&root_wrap);

    // 1. Depth-12 Standard 24-Round Keccak-384 GKR (`output_state[0..6]` at slots `25..31`)
    let (gkr_proof, gkr_claims) = prove_keccak_gkr_384(&committed.witness, b_wrap, tr);

    // 2. Ring-Switching + Linear Merkle-Forest Constraints
    let rs_map = RingSwitchMap::sample(tr);
    let eta = tr.challenge_e256();
    let eta2 = eta.square();
    let lin = MerkleLinearChallenges::sample(b_wrap, public_trees.len(), tr);
    let eq_row = eq_table_e256(&lin.r_row);

    let combined_slices: [E256; 64] = core::array::from_fn(|z| {
        gkr_claims.s_mid[z] + eta * gkr_claims.s_out[z] + eta2 * gkr_claims.s_end[z]
    });
    let t_rs = rs_map.target_from_slices(&combined_slices);
    let t_merkle = lin.public_target(&topo, &eq_row);
    let mut running_claim = t_rs + t_merkle;

    // Materialize `W_wrap = W_rs + W_merkle` (`2^{mu_wrap}` elements)
    let rs_lut = rs_map.build_lut();
    let eq_mid = eq_table_e256(&gkr_claims.p_mid);
    let eq_out = eq_table_e256(&gkr_claims.p_out);
    let eq_end = eq_table_e256(&gkr_claims.p_end);
    let mut w_cur: Vec<E256> = (0..(1usize << mu_wrap))
        .into_par_iter()
        .map(|u| rs_lut.apply(eq_mid[u] + eta * eq_out[u] + eta2 * eq_end[u]))
        .collect();
    lin.add_to_weight_table(&topo, &eq_row, &mut w_cur);

    #[cfg(debug_assertions)]
    {
        let inner = w_cur
            .par_iter()
            .zip(committed.witness.par_iter())
            .map(|(&w, &q)| w * q)
            .reduce(|| E256::ZERO, |a, b| a + b);
        debug_assert_eq!(inner, running_claim, "merkle_wrap combined inner product mismatch!");
    }

    // 3. Single `(mu_wrap)`-round degree-2 sumcheck reducing `sum_u W_wrap(u) * Q_wrap(u) == T_wrap`
    //    to ONE point claim `(root_wrap, r_wrap, v_wrap)` on `Q_wrap`!
    let pt2 = E256::from(K::X);
    let mut combine_sc = Vec::with_capacity(mu_wrap);
    let mut r_wrap = Vec::with_capacity(mu_wrap);
    let mut half = 1usize << (mu_wrap - 1);

    // Round 0 directly on base-field `K` witness
    let (g0_r0, gx_r0) = {
        let (w_lo, w_hi) = w_cur.split_at(half);
        let (q_lo, q_hi) = committed.witness.split_at(half);
        w_lo.par_iter()
            .zip(w_hi.par_iter())
            .zip(q_lo.par_iter().zip(q_hi.par_iter()))
            .fold(
                || (E256::ZERO, E256::ZERO),
                |(a0, ax), ((&w0, &w1), (&q0, &q1))| {
                    let wx = w0 + (w0 + w1) * pt2;
                    let qx = q0 + (q0 + q1) * K::X;
                    (a0 + w0 * q0, ax + wx * qx)
                },
            )
            .reduce(|| (E256::ZERO, E256::ZERO), |x, y| (x.0 + y.0, x.1 + y.1))
    };
    let msg0 = Deg2Msg { g0: g0_r0, gx: gx_r0 };
    tr.absorb_e256(msg0.g0);
    tr.absorb_e256(msg0.gx);
    combine_sc.push(msg0);
    let chal0 = tr.challenge_e256();
    running_claim = msg0.eval(running_claim, chal0);
    r_wrap.push(chal0);

    w_cur = {
        let (lo, hi) = w_cur.split_at(half);
        lo.par_iter()
            .zip(hi.par_iter())
            .map(|(&a, &b)| a + (a + b) * chal0)
            .collect()
    };
    let mut q_cur: Vec<E256> = {
        let (lo, hi) = committed.witness.split_at(half);
        lo.par_iter()
            .zip(hi.par_iter())
            .map(|(&q0, &q1)| E256::from(q0) + chal0 * (q0 + q1))
            .collect()
    };
    half /= 2;

    for _ in 1..mu_wrap {
        let (g0, gx) = if half >= 2048 {
            let (w_lo, w_hi) = w_cur.split_at(half);
            let (q_lo, q_hi) = q_cur.split_at(half);
            w_lo.par_iter()
                .zip(w_hi.par_iter())
                .zip(q_lo.par_iter().zip(q_hi.par_iter()))
                .fold(
                    || (E256::ZERO, E256::ZERO),
                    |(a0, ax), ((&w0, &w1), (&q0, &q1))| {
                        let wx = w0 + (w0 + w1) * pt2;
                        let qx = q0 + (q0 + q1) * pt2;
                        (a0 + w0 * q0, ax + wx * qx)
                    },
                )
                .reduce(|| (E256::ZERO, E256::ZERO), |x, y| (x.0 + y.0, x.1 + y.1))
        } else {
            let (mut a0, mut ax) = (E256::ZERO, E256::ZERO);
            for i in 0..half {
                let (w0, w1) = (w_cur[i], w_cur[i + half]);
                let (q0, q1) = (q_cur[i], q_cur[i + half]);
                a0 += w0 * q0;
                ax += (w0 + (w0 + w1) * pt2) * (q0 + (q0 + q1) * pt2);
            }
            (a0, ax)
        };
        let msg = Deg2Msg { g0, gx };
        tr.absorb_e256(msg.g0);
        tr.absorb_e256(msg.gx);
        combine_sc.push(msg);
        let chal = tr.challenge_e256();
        running_claim = msg.eval(running_claim, chal);
        r_wrap.push(chal);

        if half >= 4096 {
            w_cur = {
                let (lo, hi) = w_cur.split_at(half);
                lo.par_iter()
                    .zip(hi.par_iter())
                    .map(|(&a, &b)| a + (a + b) * chal)
                    .collect()
            };
            q_cur = {
                let (lo, hi) = q_cur.split_at(half);
                lo.par_iter()
                    .zip(hi.par_iter())
                    .map(|(&a, &b)| a + (a + b) * chal)
                    .collect()
            };
        } else {
            for i in 0..half {
                w_cur[i] = w_cur[i] + (w_cur[i] + w_cur[i + half]) * chal;
                q_cur[i] = q_cur[i] + (q_cur[i] + q_cur[i + half]) * chal;
            }
            w_cur.truncate(half);
            q_cur.truncate(half);
        }
        half /= 2;
    }

    let v_wrap = q_cur[0];
    debug_assert_eq!(w_cur[0] * v_wrap, running_claim, "merkle_wrap combine_sc mismatch!");
    tr.absorb_e256(v_wrap);

    // 4. Open `(root_wrap, r_wrap, v_wrap)` via Factor-641 Binary-FRS `K`-valued L0 WHIR (+1 query margin!)
    let whir_proof = prove_whir_decider_k(&whir_cfg, ntt, &committed, &r_wrap, v_wrap, tr);

    Ok(MerkleWrapProof {
        b_wrap,
        root_wrap,
        gkr: gkr_proof,
        combine_sc,
        v_wrap,
        whir_proof,
    })
}

/// Standalone verifier for PQ-safe Merkle-Only "WARP-then-Wrap"!
/// Verifies that every pruned Merkle tree in `public_trees` hashes via strictly standard 24-round
/// Keccak-384 compressions from its opened leaf digests & exact path bits up to `expected_root`.
pub fn verify_merkle_wrap(
    public_trees: &[PrunedMerklePublic],
    proof: &MerkleWrapProof,
    security: SecurityLevel,
    override_grind: Option<u32>,
    tr: &mut Transcript,
) -> Result<(), &'static str> {
    absorb_merkle_forest_public(public_trees, tr);

    let topo = build_merkle_forest_topology(public_trees)?;
    let b_wrap = topo.b_wrap;
    let mu_wrap = b_wrap + SLOTS_LOG;
    if proof.b_wrap != b_wrap || proof.combine_sc.len() != mu_wrap {
        return Err("merkle_wrap: proof shape mismatch");
    }

    tr.absorb_u64(b_wrap as u64);
    tr.absorb_digest(&proof.root_wrap);

    // 1. Verify Depth-12 Standard 24-Round Keccak-384 GKR
    let gkr_claims = verify_keccak_gkr_384(&proof.gkr, b_wrap, tr)?;

    // 2. Reconstruct Ring-Switching + Linear Merkle-Forest target
    let rs_map = RingSwitchMap::sample(tr);
    let eta = tr.challenge_e256();
    let eta2 = eta.square();
    let lin = MerkleLinearChallenges::sample(b_wrap, public_trees.len(), tr);
    let eq_row = eq_table_e256(&lin.r_row);

    let combined_slices: [E256; 64] = core::array::from_fn(|z| {
        gkr_claims.s_mid[z] + eta * gkr_claims.s_out[z] + eta2 * gkr_claims.s_end[z]
    });
    let t_rs = rs_map.target_from_slices(&combined_slices);
    let t_merkle = lin.public_target(&topo, &eq_row);
    let mut running_claim = t_rs + t_merkle;

    // 3. Verify `(mu_wrap)`-round degree-2 combine sumcheck
    let mut r_wrap = Vec::with_capacity(mu_wrap);
    for msg in &proof.combine_sc {
        tr.absorb_e256(msg.g0);
        tr.absorb_e256(msg.gx);
        let chal = tr.challenge_e256();
        running_claim = msg.eval(running_claim, chal);
        r_wrap.push(chal);
    }

    // Exact Frobenius-linear `W_rs(r_wrap) = sum_{k=0}^{63} c_k * (eq(p_mid^{2^k}, r) + eta^{2^k} eq(p_out^{2^k}, r) + eta2^{2^k} eq(p_end^{2^k}, r))`!
    let mut p_mid_pow = gkr_claims.p_mid.clone();
    let mut p_out_pow = gkr_claims.p_out.clone();
    let mut p_end_pow = gkr_claims.p_end.clone();
    let mut eta_pow = eta;
    let mut eta2_pow = eta2;
    let mut w_rs_val = E256::ZERO;
    for k in 0..64 {
        let eq_m = crate::warp::eq_eval_e256(&p_mid_pow, &r_wrap);
        let eq_o = crate::warp::eq_eval_e256(&p_out_pow, &r_wrap);
        let eq_e = crate::warp::eq_eval_e256(&p_end_pow, &r_wrap);
        w_rs_val += rs_map.c[k] * (eq_m + eta_pow * eq_o + eta2_pow * eq_e);
        for v in &mut p_mid_pow {
            *v = v.square();
        }
        for v in &mut p_out_pow {
            *v = v.square();
        }
        for v in &mut p_end_pow {
            *v = v.square();
        }
        eta_pow = eta_pow.square();
        eta2_pow = eta2_pow.square();
    }
    let w_merkle_val = lin.eval_at(&topo, &eq_row, &r_wrap);
    if (w_rs_val + w_merkle_val) * proof.v_wrap != running_claim {
        return Err("merkle_wrap: combine sumcheck terminal mismatch");
    }
    tr.absorb_e256(proof.v_wrap);

    // 4. Verify terminal Factor-641 Binary-FRS `K`-valued L0 WHIR opening (+1 query margin!)
    let whir_cfg = derive_wrap_whir_config(b_wrap, security, override_grind);
    let claim = AccumulatedClaim {
        root: proof.root_wrap,
        point: r_wrap,
        value: proof.v_wrap,
    };
    verify_whir_decider_ex(&whir_cfg, &claim, &proof.whir_proof, tr, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::merkle::MerkleTree;

    #[test]
    fn merkle_wrap_completeness_serialization_and_all_tamper_tests() {
        let ntt = AdditiveNtt::new(16);
        // Build 3 real Keccak-384 Merkle trees of different sizes (including non-pow2 padded!)
        let sizes = [(64usize, 64usize), (97usize, 96usize), (128usize, 48usize)];
        let mut witnesses = Vec::new();
        for (ti, &(n_real, stride)) in sizes.iter().enumerate() {
            let mut data = vec![0u8; n_real * stride];
            for (i, b) in data.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(37 + ti * 13)) ^ (i >> 4)) as u8;
            }
            let tree = MerkleTree::build_padded(&data, stride, n_real);
            let queries = vec![0, 1, 7, 19, n_real - 1];
            let opening = tree.open_pruned(&data, stride, &queries);
            assert!(MerkleTree::verify_pruned_padded(
                &tree.root(),
                n_real,
                &queries,
                stride,
                &opening
            ));
            witnesses.push(MerkleTree::witness_from_opening_padded(
                &tree.root(),
                n_real,
                &opening,
            ));
        }
        let pub_trees: Vec<PrunedMerklePublic> = witnesses.iter().map(|w| w.public.clone()).collect();

        for sec in [SecurityLevel::Qrom100, SecurityLevel::Qrom128] {
            let mut tr_p = Transcript::new(b"test-merkle-wrap");
            let proof = prove_merkle_wrap(&witnesses, sec, &ntt, None, Some(6), &mut tr_p)
                .expect("prove merkle_wrap");

            // Exact byte round-trip!
            let mut bw = ByteWriter::new();
            proof.write(&mut bw, sec);
            let bytes = bw.into_bytes();
            let mut br = ByteReader::new(&bytes);
            let decoded = MerkleWrapProof::read(&mut br, sec).expect("decode merkle_wrap");
            br.finish().expect("no trailing bytes");

            // 0. Honest proof MUST verify!
            let mut tr_v = Transcript::new(b"test-merkle-wrap");
            assert_eq!(
                verify_merkle_wrap(&pub_trees, &decoded, sec, Some(6), &mut tr_v),
                Ok(())
            );

            // 1. Tamper opened leaf digest -> Err!
            let mut bad_leaf = pub_trees.clone();
            bad_leaf[1].leaf_digests[2].1[0] ^= 1;
            let mut tr1 = Transcript::new(b"test-merkle-wrap");
            assert!(verify_merkle_wrap(&bad_leaf, &decoded, sec, Some(6), &mut tr1).is_err());

            // 2. Tamper expected root -> Err!
            let mut bad_root = pub_trees.clone();
            bad_root[2].expected_root[47] ^= 0x80;
            let mut tr2 = Transcript::new(b"test-merkle-wrap");
            assert!(verify_merkle_wrap(&bad_root, &decoded, sec, Some(6), &mut tr2).is_err());

            // 3. Tamper leaf index / path bit -> Err!
            let mut bad_idx = pub_trees.clone();
            bad_idx[0].leaf_digests[2].0 ^= 1; // flips left/right path bit!
            let mut tr3 = Transcript::new(b"test-merkle-wrap");
            assert!(verify_merkle_wrap(&bad_idx, &decoded, sec, Some(6), &mut tr3).is_err());

            // 4. Tamper wrap GKR round poly -> Err!
            let mut bad_gkr = decoded.clone();
            bad_gkr.gkr.layers[3].g_poly[9] += E256::ONE;
            let mut tr4 = Transcript::new(b"test-merkle-wrap");
            assert!(verify_merkle_wrap(&pub_trees, &bad_gkr, sec, Some(6), &mut tr4).is_err());

            // 5. Tamper wrap WHIR opening -> Err!
            let mut bad_whir = decoded.clone();
            bad_whir.whir_proof.final_level.folded[0] += E256::ONE;
            let mut tr5 = Transcript::new(b"test-merkle-wrap");
            assert!(verify_merkle_wrap(&pub_trees, &bad_whir, sec, Some(6), &mut tr5).is_err());
        }
    }
}
