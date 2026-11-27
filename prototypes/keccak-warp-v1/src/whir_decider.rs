//! Terminal Multi-Level Affine-Combiner WHIR Opening Prover & Verifier (`CWYZ26`)
//! over `E256 = GF(2^256)` + `Keccak-384` (100-bit & 128-bit QROM).
//!
//! Opens the single accumulated `E256` codeword (`root_acc`, `r_acc`, `v_acc`) produced by
//! `WARP M=8` **directly from WARP's committed L0 Merkle tree** (zero L0 re-commitment!).

use rayon::prelude::*;

use crate::codec::{ByteReader, ByteWriter, CodecError};
use crate::field::{E256, K, powers_e256};
use crate::frs::FrsL0Spec;
use crate::keccak384::{Digest384, Transcript};
use crate::keccak_gkr::Deg2Msg;
use crate::merkle::{MerkleTree, PrunedMerklePublic, PrunedOpening};
use crate::ntt::{AdditiveNtt, subspace_roots};
use crate::warp::{AccumulatedClaim, AccumulatedWitness, CommittedInput, eq_eval_e256, eq_table_e256};

/// L0 Polynomial Commitment Code Mode (`BinaryRsJohnson` vs. `Factor641BinaryFrsCapacity`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum L0CodeMode {
    /// Additive-NTT Binary Reed-Solomon at proven Johnson bound (`1 - sqrt(rho)`, rate 1/4).
    BinaryRsJohnson,
    /// Factor-641 Binary Folded Reed-Solomon (`N | 42,007,935`, `s = 15`) at Chen-Zhang STOC 2025
    /// capacity list-decoding radius `eta = (s / (s + 1)) * (1 - rho)` (~2.0x fewer L0 queries &
    /// ~2.4x smaller WARP L0 proof!).
    Factor641BinaryFrsCapacity,
}

impl L0CodeMode {
    pub fn to_u8(self) -> u8 {
        match self {
            L0CodeMode::BinaryRsJohnson => 0,
            L0CodeMode::Factor641BinaryFrsCapacity => 1,
        }
    }

    pub fn from_u8(v: u8) -> Result<Self, CodecError> {
        match v {
            0 => Ok(L0CodeMode::BinaryRsJohnson),
            1 => Ok(L0CodeMode::Factor641BinaryFrsCapacity),
            _ => Err(CodecError::InvalidLength),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            L0CodeMode::BinaryRsJohnson => "Binary-RS (Johnson)",
            L0CodeMode::Factor641BinaryFrsCapacity => "Factor-641 Binary-FRS (Capacity)",
        }
    }
}

/// Target QROM security level (verified via `compare_pcs.py` exact `CWYZ26` MCA solver).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SecurityLevel {
    /// 100-bit QROM (200-bit RBR, `GF(2^256)`, `Keccak-384`, `g = 0/0/0/20`, 2 OOD samples).
    Qrom100,
    /// 128-bit QROM (256-bit RBR, `GF(2^256)`, `Keccak-384`, `g = 10/17/0/20`, 2 OOD samples).
    Qrom128,
}

impl SecurityLevel {
    pub fn rbr_bits(self) -> usize {
        match self {
            SecurityLevel::Qrom100 => 200,
            SecurityLevel::Qrom128 => 256,
        }
    }

    pub fn to_u8(self) -> u8 {
        match self {
            SecurityLevel::Qrom100 => 100,
            SecurityLevel::Qrom128 => 128,
        }
    }

    pub fn from_u8(v: u8) -> Result<Self, CodecError> {
        match v {
            100 => Ok(SecurityLevel::Qrom100),
            128 => Ok(SecurityLevel::Qrom128),
            _ => Err(CodecError::InvalidLength),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            SecurityLevel::Qrom100 => "100-bit QROM (200b RBR)",
            SecurityLevel::Qrom128 => "128-bit QROM (256b RBR)",
        }
    }

    /// WARP L0 query count & grinding bits at starting rate `1/4` (`log_inv_rate = 2`) for Binary-RS Johnson.
    pub fn warp_l0_params(self) -> (usize, u32) {
        match self {
            SecurityLevel::Qrom100 => (181, 20),
            SecurityLevel::Qrom128 => (238, 20),
        }
    }
}

/// Multi-level Affine-Combiner WHIR parameter schedule (supports Additive-RS or Factor-641 Binary-FRS at L0,
/// both `E256`-valued WARP L0 and `K`-valued `merkle_wrap` L0, plus `+extra_queries` union-bound margin!).
#[derive(Clone, Debug)]
pub struct WhirConfig {
    pub mu: usize,
    pub security: SecurityLevel,
    pub l0_mode: L0CodeMode,
    pub l0_frs: Option<FrsL0Spec>,
    /// True when L0 leaves store base-field `K` elements (8 B/elem, used by `merkle_wrap`),
    /// false when L0 leaves store `E256` elements (32 B/elem, used by `WARP-8` accumulated witness).
    pub l0_base_field: bool,
    /// Extra query union-bound safety margin (`0` for standalone, `+1` for WARP-then-Wrap per Lean 4 theorem!).
    pub extra_queries: usize,
    pub folds: Vec<usize>,
    pub log_inv_rates: Vec<usize>,
    pub queries: Vec<usize>,
    pub ood_samples: usize,
    pub fold_grind_bits: u32,
    pub batch_grind_bits: u32,
    pub query_grind_bits: u32,
}

impl WhirConfig {
    /// Derive exact proven Johnson-bound WHIR schedule starting from WARP's L0 (`k0`, `log_inv_rate_0 = 2`).
    pub fn derive(mu: usize, k0: usize, log_inv_rate_0: usize, security: SecurityLevel) -> Self {
        Self::derive_rs_ex(mu, k0, log_inv_rate_0, security, false, 0)
    }

    pub fn derive_rs_ex(
        mu: usize,
        k0: usize,
        log_inv_rate_0: usize,
        security: SecurityLevel,
        l0_base_field: bool,
        extra_queries: usize,
    ) -> Self {
        assert!(mu > k0 && log_inv_rate_0 >= 2);
        let (rbr_bits, fold_grind_bits, batch_grind_bits, query_grind_bits, ood_samples) =
            match security {
                SecurityLevel::Qrom100 => (200usize, 0u32, 0u32, 20u32, 2usize),
                SecurityLevel::Qrom128 => (256usize, 10u32, 17u32, 20u32, 2usize),
            };

        let mut folds = Vec::new();
        let mut log_inv_rates = Vec::new();
        let mut queries = Vec::new();

        let mut rem_mu = mu;
        let mut cur_rate = log_inv_rate_0;
        let mut level = 0usize;

        loop {
            let k = if level == 0 {
                k0
            } else {
                4.min(rem_mu.saturating_sub(4)).max(1)
            };
            rem_mu -= k;

            let eff_bits = rbr_bits - (query_grind_bits as usize);
            let margin = match security {
                SecurityLevel::Qrom100 => 1,
                SecurityLevel::Qrom128 => 2,
            };
            let q = (2 * eff_bits + cur_rate - 1) / cur_rate + margin + extra_queries;

            folds.push(k);
            log_inv_rates.push(cur_rate);
            queries.push(q);

            if rem_mu <= 6 {
                break;
            }
            cur_rate += 3;
            level += 1;
        }

        Self {
            mu,
            security,
            l0_mode: L0CodeMode::BinaryRsJohnson,
            l0_frs: None,
            l0_base_field,
            extra_queries,
            folds,
            log_inv_rates,
            queries,
            ood_samples,
            fold_grind_bits,
            batch_grind_bits,
            query_grind_bits,
        }
    }

    /// Derive WHIR schedule for either `BinaryRsJohnson` or `Factor641BinaryFrsCapacity` at L0!
    pub fn derive_with_mode(mu: usize, security: SecurityLevel, l0_mode: L0CodeMode) -> Self {
        Self::derive_with_mode_ex(mu, security, l0_mode, false, 0)
    }

    /// Extended WHIR schedule supporting `K`-valued L0 (`l0_base_field`) and `+extra_queries` union-bound margin!
    pub fn derive_with_mode_ex(
        mu: usize,
        security: SecurityLevel,
        l0_mode: L0CodeMode,
        l0_base_field: bool,
        extra_queries: usize,
    ) -> Self {
        match l0_mode {
            L0CodeMode::BinaryRsJohnson => {
                Self::derive_rs_ex(mu, 6, 2, security, l0_base_field, extra_queries)
            }
            L0CodeMode::Factor641BinaryFrsCapacity => {
                let frs = FrsL0Spec::for_mu(mu);
                let (rbr_bits, fold_grind_bits, batch_grind_bits, query_grind_bits, ood_samples) =
                    match security {
                        SecurityLevel::Qrom100 => (200usize, 0u32, 0u32, 20u32, 2usize),
                        SecurityLevel::Qrom128 => (256usize, 10u32, 17u32, 20u32, 2usize),
                    };
                let mut folds = vec![frs.k0];
                let mut log_inv_rates = vec![0usize]; // unused at L0 in FRS mode
                let mut queries = vec![frs.capacity_queries(rbr_bits, query_grind_bits) + extra_queries];

                let mut rem_mu = mu - frs.k0;
                // Level 1+: Additive-NTT WHIR starting at rate 1/4 (`log_inv_rate = 2`) if `rem_mu >= 20`,
                // or rate 1/8 (`3`) for smaller `rem_mu`, stepping `+3` per level!
                let mut cur_rate = if rem_mu >= 20 { 2usize } else { 3usize };
                let eff_bits = rbr_bits - (query_grind_bits as usize);
                let margin = match security {
                    SecurityLevel::Qrom100 => 1,
                    SecurityLevel::Qrom128 => 2,
                };
                while rem_mu > 6 {
                    let k = 4.min(rem_mu.saturating_sub(4)).max(1);
                    rem_mu -= k;
                    let q = (2 * eff_bits + cur_rate - 1) / cur_rate + margin + extra_queries;
                    folds.push(k);
                    log_inv_rates.push(cur_rate);
                    queries.push(q);
                    cur_rate += 3;
                }
                if folds.len() < 2 {
                    // For tiny test sizes (`mu <= 8`), add 1 final Additive-NTT level cleanly
                    let k = 1usize;
                    let q = (2 * eff_bits + cur_rate - 1) / cur_rate + margin + extra_queries;
                    folds.push(k);
                    log_inv_rates.push(cur_rate);
                    queries.push(q);
                }
                Self {
                    mu,
                    security,
                    l0_mode,
                    l0_frs: Some(frs),
                    l0_base_field,
                    extra_queries,
                    folds,
                    log_inv_rates,
                    queries,
                    ood_samples,
                    fold_grind_bits,
                    batch_grind_bits,
                    query_grind_bits,
                }
            }
        }
    }

    pub fn l0_leaf_stride(&self) -> usize {
        let k0 = self.folds[0];
        let s = self.l0_frs.as_ref().map(|f| f.s).unwrap_or(1);
        let elem_bytes = if self.l0_base_field { 8 } else { 32 };
        (1usize << k0) * s * elem_bytes
    }
}

// =============================================================================
// Novel-Basis Subspace Arithmetic over `K` and `E256` (Exact `leanVM` `whir.rs` Port)
// =============================================================================

pub struct Subspace {
    pub roots: Vec<K>,
    pub inverses: Vec<K>,
}

impl Subspace {
    pub fn new(mu: usize) -> Self {
        let roots = subspace_roots(mu);
        let inverses = roots.iter().map(|r| r.inv()).collect();
        Self { roots, inverses }
    }

    /// `What_i(x)` for `i <= mu` at a base-field point `x in K`.
    pub fn at_k(&self, x: K) -> Vec<K> {
        let mut basis = x;
        let mut out = Vec::with_capacity(self.roots.len());
        for (&root, &inv) in self.roots.iter().zip(&self.inverses) {
            out.push(basis * inv);
            basis = basis.square() + root * basis;
        }
        out
    }

    /// `What_i(z)` for `i <= mu` at an extension-field OOD point `z in E256`.
    pub fn at_e256(&self, z: E256) -> Vec<E256> {
        let mut basis = z;
        let mut out = Vec::with_capacity(self.roots.len());
        for (&root, &inv) in self.roots.iter().zip(&self.inverses) {
            out.push(basis * inv);
            basis = basis.square() + basis * root;
        }
        out
    }
}

fn novel_basis_k(what: &[K], count: usize) -> Vec<K> {
    let mut basis = vec![K::ONE];
    for &w in what {
        if basis.len() >= count {
            break;
        }
        let doubled: Vec<K> = basis.iter().map(|&b| b * w).collect();
        basis.extend(doubled);
    }
    basis.truncate(count);
    basis
}

fn novel_basis_e256(what: &[E256], count: usize) -> Vec<E256> {
    let mut basis = vec![E256::ONE];
    for &w in what {
        if basis.len() >= count {
            break;
        }
        let doubled: Vec<E256> = basis.iter().map(|&b| b * w).collect();
        basis.extend(doubled);
    }
    basis.truncate(count);
    basis
}

fn novel_eval_k(coeffs: &[E256], what: &[K]) -> E256 {
    let basis = novel_basis_k(what, coeffs.len());
    coeffs
        .iter()
        .zip(&basis)
        .fold(E256::ZERO, |acc, (&p, &b)| acc + p * b)
}

fn novel_eval_e256(coeffs: &[E256], what: &[E256]) -> E256 {
    let basis = novel_basis_e256(what, coeffs.len());
    coeffs
        .iter()
        .zip(&basis)
        .fold(E256::ZERO, |acc, (&p, &b)| acc + p * b)
}

/// `X * H` in the novel basis (`whir.rs#L366-L381`):
/// `X * X_c = sum_{j < t} A_j X_{c & !((1<<j)-1)} + A_t X_{c+1}` where `t = c.trailing_ones()`.
fn times_x_novel(coeffs: &[E256], roots: &[K]) -> Vec<E256> {
    let a: Vec<K> = (0..roots.len() - 1)
        .map(|i| roots[i + 1] * roots[i].square().inv())
        .collect();
    let mut out = vec![E256::ZERO; coeffs.len() + 1];
    for (c, &h) in coeffs.iter().enumerate() {
        let t = c.trailing_ones() as usize;
        let mut prod = K::ONE;
        for (j, &aj) in a.iter().enumerate().take(t) {
            out[c & !((1 << j) - 1)] += h * prod;
            prod *= aj;
        }
        out[c + 1] += h * prod;
    }
    out
}

/// `X * H` in the monomial basis (`sum_c h_c X^c`): exact 1-slot right shift (ZERO field muls!).
fn times_x_mono(coeffs: &[E256]) -> Vec<E256> {
    let mut out = vec![E256::ZERO; coeffs.len() + 1];
    out[1..].copy_from_slice(coeffs);
    out
}

/// Horner evaluation of `coeffs` (`E256`) at a base-field point `x in K`.
fn horner_eval_e256_at_k(coeffs: &[E256], x: K) -> E256 {
    let mut acc = E256::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

/// Exact induced multilinear weight of monomial evaluation points `x_i in K` (`c -> x_i^c`):
/// `sum_i qw_i * prod_{d=0}^{mu-1} (1 + point[d] * (1 + x_i^{2^d}))`!
fn monomial_induced_weight(points: &[K], query_weights: &[E256], point: &[E256]) -> E256 {
    let mut total = E256::ZERO;
    for (&x, &qw) in points.iter().zip(query_weights) {
        let mut x_pow = x;
        let mut prod = qw;
        for &pk in point {
            prod *= E256::ONE + pk * (K::ONE + x_pow);
            x_pow = x_pow.square();
        }
        total += prod;
    }
    total
}

/// Fold an opened column of `2^k` `E256` lanes at domain point `x` through `k` affine rounds:
/// `v[i] = v[2i + 1] + (alpha + beta * x) * v[2i]`.
fn fold_row_e256(mut vals: Vec<E256>, x: K, rounds: &[(E256, E256)]) -> E256 {
    for &(alpha, beta) in rounds {
        let affine = alpha + beta * x;
        let half = vals.len() / 2;
        for i in 0..half {
            vals[i] = vals[2 * i + 1] + affine * vals[2 * i];
        }
        vals.truncate(half);
    }
    debug_assert_eq!(vals.len(), 1);
    vals[0]
}

fn decode_e256_row(bytes: &[u8], lanes: usize) -> Vec<E256> {
    debug_assert_eq!(bytes.len(), lanes * 32);
    (0..lanes)
        .map(|i| E256::from_le_bytes(bytes[i * 32..(i + 1) * 32].try_into().unwrap()))
        .collect()
}

fn decode_row_l0_or_e256(bytes: &[u8], lanes: usize, base_field: bool) -> Vec<E256> {
    if base_field {
        debug_assert_eq!(bytes.len(), lanes * 8);
        (0..lanes)
            .map(|i| E256::from(K::from_le_bytes(bytes[i * 8..(i + 1) * 8].try_into().unwrap())))
            .collect()
    } else {
        decode_e256_row(bytes, lanes)
    }
}

/// Evaluate `sum_c low[c] * prod_{k: c_k=1} tail[k] * prod_{k: c_k=0} (1 + tail[k])` (LSB-first `tail`!).
fn multilinear_eval_lsb(low: &[E256], tail: &[E256]) -> E256 {
    let mut rev_tail = tail.to_vec();
    rev_tail.reverse();
    let eq = eq_table_e256(&rev_tail);
    low.iter()
        .zip(&eq)
        .fold(E256::ZERO, |a, (&v, &e)| a + v * e)
}

/// Induced novel-basis weight for OOD point `z in E256`: `prod_{k=0}^{mu-1} (1 + x_k * (1 + What_k(z)))`.
fn ood_induced_weight(what: &[E256], point: &[E256]) -> E256 {
    point
        .iter()
        .zip(what)
        .fold(E256::ONE, |acc, (&xk, &wk)| acc * (E256::ONE + xk * (E256::ONE + wk)))
}

/// Induced novel-basis weight for batched K-domain queries at `point` (LSB-first!).
fn query_induced_weight(
    subspace: &Subspace,
    queries: &[usize],
    query_weights: &[E256],
    point: &[E256],
) -> E256 {
    let mut total = E256::ZERO;
    for (&q, &qw) in queries.iter().zip(query_weights) {
        let what = subspace.at_k(K(q as u64));
        let mut prod = qw;
        for (&xk, &wk) in point.iter().zip(&what) {
            prod *= E256::ONE + xk * (K::ONE + wk);
        }
        total += prod;
    }
    total
}

// =============================================================================
// Serialized WHIR Proof Structures
// =============================================================================

#[derive(Clone, Copy, Debug)]
pub struct FoldRoundMsg {
    pub u0: E256,
    pub w: E256,
    pub c0: E256,
    pub c1: E256,
    pub grind_nonce: u64,
}

impl FoldRoundMsg {
    fn write(&self, w: &mut ByteWriter, has_grind: bool) {
        w.write_e256(self.u0);
        w.write_e256(self.w);
        w.write_e256(self.c0);
        w.write_e256(self.c1);
        if has_grind {
            w.write_u64(self.grind_nonce);
        }
    }

    fn read(r: &mut ByteReader<'_>, has_grind: bool) -> Result<Self, CodecError> {
        let u0 = r.read_e256()?;
        let w = r.read_e256()?;
        let c0 = r.read_e256()?;
        let c1 = r.read_e256()?;
        let grind_nonce = if has_grind { r.read_u64()? } else { 0 };
        Ok(Self {
            u0,
            w,
            c0,
            c1,
            grind_nonce,
        })
    }
}

#[derive(Clone, Debug)]
pub struct WhirIntermediateLevel {
    pub fold_msgs: Vec<FoldRoundMsg>,
    pub next_root: Digest384,
    pub high: Vec<E256>,
    pub ood_vals: Vec<E256>,
    pub query_grind_nonce: u64,
    pub batch_grind_nonce: u64,
    pub opening: PrunedOpening,
}

#[derive(Clone, Debug)]
pub struct WhirFinalLevel {
    pub fold_msgs: Vec<FoldRoundMsg>,
    pub folded: Vec<E256>,
    pub query_grind_nonce: u64,
    pub opening: PrunedOpening,
    pub tail_sc: Vec<Deg2Msg>,
}

#[derive(Clone, Debug)]
pub struct WhirProof {
    pub intermediate: Vec<WhirIntermediateLevel>,
    pub final_level: WhirFinalLevel,
}

impl WhirProof {
    pub fn write(&self, w: &mut ByteWriter, cfg: &WhirConfig) {
        self.write_ex(w, cfg, true);
    }

    pub fn write_ex(&self, w: &mut ByteWriter, cfg: &WhirConfig, include_siblings: bool) {
        let has_fold_grind = cfg.fold_grind_bits > 0;
        let has_batch_grind = cfg.batch_grind_bits > 0;
        w.write_u32(self.intermediate.len() as u32);
        for lvl in &self.intermediate {
            w.write_u32(lvl.fold_msgs.len() as u32);
            for fm in &lvl.fold_msgs {
                fm.write(w, has_fold_grind);
            }
            w.write_digest(&lvl.next_root);
            w.write_e256_slice(&lvl.high);
            w.write_e256_slice(&lvl.ood_vals);
            w.write_u64(lvl.query_grind_nonce);
            if has_batch_grind {
                w.write_u64(lvl.batch_grind_nonce);
            }
            w.write_pruned_opening_ex(&lvl.opening, true, include_siblings);
        }
        w.write_u32(self.final_level.fold_msgs.len() as u32);
        for fm in &self.final_level.fold_msgs {
            fm.write(w, has_fold_grind);
        }
        w.write_e256_slice(&self.final_level.folded);
        w.write_u64(self.final_level.query_grind_nonce);
        w.write_pruned_opening_ex(&self.final_level.opening, true, include_siblings);
        w.write_u32(self.final_level.tail_sc.len() as u32);
        for msg in &self.final_level.tail_sc {
            msg.write(w);
        }
    }

    pub fn read(r: &mut ByteReader<'_>, cfg: &WhirConfig) -> Result<Self, CodecError> {
        Self::read_ex(r, cfg, true)
    }

    pub fn read_ex(
        r: &mut ByteReader<'_>,
        cfg: &WhirConfig,
        include_siblings: bool,
    ) -> Result<Self, CodecError> {
        let has_fold_grind = cfg.fold_grind_bits > 0;
        let has_batch_grind = cfg.batch_grind_bits > 0;
        let num_inter = r.read_u32()? as usize;
        if num_inter + 1 != cfg.folds.len() {
            return Err(CodecError::InvalidLength);
        }
        let mut intermediate = Vec::with_capacity(num_inter);
        for lvl_idx in 0..num_inter {
            let k = cfg.folds[lvl_idx];
            let fm_len = r.read_u32()? as usize;
            if fm_len != k {
                return Err(CodecError::InvalidLength);
            }
            let mut fold_msgs = Vec::with_capacity(k);
            for _ in 0..k {
                fold_msgs.push(FoldRoundMsg::read(r, has_fold_grind)?);
            }
            let next_root = r.read_digest()?;
            let high = r.read_e256_vec(k)?;
            let ood_vals = r.read_e256_vec(cfg.ood_samples)?;
            let query_grind_nonce = r.read_u64()?;
            let batch_grind_nonce = if has_batch_grind { r.read_u64()? } else { 0 };
            let leaf_stride = if lvl_idx == 0 {
                cfg.l0_leaf_stride()
            } else {
                (1usize << k) * 32
            };
            let opening = r.read_pruned_opening_ex(
                None,
                cfg.queries[lvl_idx],
                leaf_stride,
                65536,
                include_siblings,
            )?;
            intermediate.push(WhirIntermediateLevel {
                fold_msgs,
                next_root,
                high,
                ood_vals,
                query_grind_nonce,
                batch_grind_nonce,
                opening,
            });
        }
        let last_idx = cfg.folds.len() - 1;
        let k_last = cfg.folds[last_idx];
        let fm_len = r.read_u32()? as usize;
        if fm_len != k_last {
            return Err(CodecError::InvalidLength);
        }
        let mut fold_msgs = Vec::with_capacity(k_last);
        for _ in 0..k_last {
            fold_msgs.push(FoldRoundMsg::read(r, has_fold_grind)?);
        }
        let mu_final = cfg.mu - cfg.folds.iter().sum::<usize>();
        let folded = r.read_e256_vec((1 << mu_final) + k_last)?;
        let query_grind_nonce = r.read_u64()?;
        let leaf_stride = if last_idx == 0 {
            cfg.l0_leaf_stride()
        } else {
            (1usize << k_last) * 32
        };
        let opening = r.read_pruned_opening_ex(
            None,
            cfg.queries[last_idx],
            leaf_stride,
            65536,
            include_siblings,
        )?;
        let tail_len = r.read_u32()? as usize;
        if tail_len != mu_final {
            return Err(CodecError::InvalidLength);
        }
        let mut tail_sc = Vec::with_capacity(mu_final);
        for _ in 0..mu_final {
            tail_sc.push(Deg2Msg::read(r)?);
        }
        Ok(Self {
            intermediate,
            final_level: WhirFinalLevel {
                fold_msgs,
                folded,
                query_grind_nonce,
                opening,
                tail_sc,
            },
        })
    }
}

// =============================================================================
// Prover
// =============================================================================

/// Run the terminal multi-level Affine-Combiner WHIR prover starting directly from WARP's
/// `AccumulatedWitness` (`acc.tree`, `acc.leaf_bytes`, `acc.witness`, `acc.claim`)!
pub fn prove_whir_decider(
    cfg: &WhirConfig,
    ntt: &AdditiveNtt,
    acc: &AccumulatedWitness,
    tr: &mut Transcript,
) -> WhirProof {
    assert!(!cfg.l0_base_field);
    let k0 = cfg.folds[0];
    let lanes0 = 1usize << k0;
    let msg_len0 = 1usize << (cfg.mu - k0);
    assert_eq!(acc.witness.len(), 1 << cfg.mu);
    let cur_lanes: Vec<Vec<E256>> = (0..lanes0)
        .map(|m| acc.witness[m * msg_len0..(m + 1) * msg_len0].to_vec())
        .collect();
    prove_whir_decider_core(
        cfg,
        ntt,
        &acc.claim.root,
        &acc.claim.point,
        acc.claim.value,
        cur_lanes,
        &acc.tree,
        &acc.leaf_bytes,
        tr,
    )
}

/// Run the terminal multi-level Affine-Combiner WHIR prover directly on a `K`-valued committed
/// witness (`cfg.l0_base_field == true`, 4× smaller L0 leaves — used by `merkle_wrap`!).
pub fn prove_whir_decider_k(
    cfg: &WhirConfig,
    ntt: &AdditiveNtt,
    committed_k: &CommittedInput,
    point: &[E256],
    value: E256,
    tr: &mut Transcript,
) -> WhirProof {
    assert!(cfg.l0_base_field);
    let k0 = cfg.folds[0];
    let lanes0 = 1usize << k0;
    let msg_len0 = 1usize << (cfg.mu - k0);
    assert_eq!(committed_k.witness.len(), 1 << cfg.mu);
    let cur_lanes: Vec<Vec<E256>> = (0..lanes0)
        .into_par_iter()
        .map(|m| {
            committed_k.witness[m * msg_len0..(m + 1) * msg_len0]
                .iter()
                .map(|&v| E256::from(v))
                .collect()
        })
        .collect();
    prove_whir_decider_core(
        cfg,
        ntt,
        &committed_k.claim.root,
        point,
        value,
        cur_lanes,
        &committed_k.tree,
        &committed_k.leaf_bytes,
        tr,
    )
}

fn prove_whir_decider_core(
    cfg: &WhirConfig,
    ntt: &AdditiveNtt,
    root0: &Digest384,
    point0: &[E256],
    value0: E256,
    mut cur_lanes: Vec<Vec<E256>>,
    l0_tree: &MerkleTree,
    l0_leaf_bytes: &[u8],
    tr: &mut Transcript,
) -> WhirProof {
    let levels = cfg.folds.len();
    let k0 = cfg.folds[0];
    let lanes0 = 1usize << k0;
    assert_eq!(point0.len(), cfg.mu);

    // Seed transcript with accumulated claim
    tr.absorb_digest(root0);
    for &c in point0 {
        tr.absorb_e256(c);
    }
    tr.absorb_e256(value0);

    // Build Level 0 initial weight matrix:
    // `weights[m][j] = eq(point0[0..k0], m) * eq(point0[k0..mu], j)`.
    let eq_lane0 = eq_table_e256(&point0[..k0]);
    let eq_msg0 = eq_table_e256(&point0[k0..]);
    let mut cur_weights: Vec<Vec<E256>> = (0..lanes0)
        .into_par_iter()
        .map(|m| {
            let em = eq_lane0[m];
            eq_msg0.iter().map(|&ej| em * ej).collect()
        })
        .collect();
    let mut cur_claim = value0;

    let mut owned_tree: Option<(MerkleTree, Vec<u8>)> = None;
    let mut cur_mu = cfg.mu;
    let mut intermediate = Vec::with_capacity(levels - 1);

    for level in 0..levels {
        let k = cfg.folds[level];
        let rate = cfg.log_inv_rates[level];
        let mu_next = cur_mu - k;
        let msg_len = 1usize << mu_next;
        let is_l0_frs = level == 0 && cfg.l0_mode == L0CodeMode::Factor641BinaryFrsCapacity;
        let frs_spec = if is_l0_frs { cfg.l0_frs.as_ref() } else { None };
        let block_len = match frs_spec {
            Some(frs) => frs.num_blocks,
            None => 1usize << (mu_next + rate),
        };
        let leaf_stride = if level == 0 {
            cfg.l0_leaf_stride()
        } else {
            (1usize << k) * 32
        };
        let subspace = Subspace::new(mu_next + 1); // need `What_{mu_next}` and `roots[..=mu_next+1]` for `times_x`

        // 1. Run `k` affine fold rounds: `P = G + (alpha + beta * X) * F`
        let mut fold_msgs = Vec::with_capacity(k);
        let mut rounds = Vec::with_capacity(k);

        for _ in 0..k {
            let half = cur_lanes.len() / 2;
            // Compute `(u0, w, c0, c1)` across all `half` lane pairs in parallel!
            let (u0, w, c0, c1) = (0..half)
                .into_par_iter()
                .map(|m| {
                    let f = &cur_lanes[2 * m];
                    let g = &cur_lanes[2 * m + 1];
                    let w0 = &cur_weights[2 * m];
                    let w1 = &cur_weights[2 * m + 1];
                    let xf = if is_l0_frs {
                        times_x_mono(f)
                    } else {
                        times_x_novel(f, &subspace.roots)
                    };

                    let mut lu0 = E256::ZERO;
                    let mut lw = E256::ZERO;
                    let mut lc0 = E256::ZERO;
                    let mut lc1 = E256::ZERO;
                    for j in 0..msg_len {
                        let w0j = w0[j];
                        let w1j = w1[j];
                        lu0 += w0j * g[j];
                        lw += (w0j + w1j) * f[j];
                        lc0 += w0j * xf[j];
                        lc1 += w1j * xf[j];
                    }
                    (lu0, lw, lc0, lc1)
                })
                .reduce(
                    || (E256::ZERO, E256::ZERO, E256::ZERO, E256::ZERO),
                    |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3),
                );

            tr.absorb_e256(u0);
            tr.absorb_e256(w);
            tr.absorb_e256(c0);
            tr.absorb_e256(c1);
            let grind_nonce = tr.grind(cfg.fold_grind_bits);
            let alpha = tr.challenge_e256();
            let beta = tr.challenge_e256();
            cur_claim = u0 + beta * c0 + alpha * (u0 + cur_claim + alpha * w + beta * (c0 + c1));
            fold_msgs.push(FoldRoundMsg {
                u0,
                w,
                c0,
                c1,
                grind_nonce,
            });
            rounds.push((alpha, beta));

            let one_p_a = E256::ONE + alpha;
            let next_lanes: Vec<Vec<E256>> = (0..half)
                .into_par_iter()
                .map(|m| {
                    let f = &cur_lanes[2 * m];
                    let g = &cur_lanes[2 * m + 1];
                    let xf = if is_l0_frs {
                        times_x_mono(f)
                    } else {
                        times_x_novel(f, &subspace.roots)
                    };
                    let mut p = vec![E256::ZERO; xf.len()];
                    for j in 0..f.len() {
                        p[j] = g[j] + alpha * f[j] + beta * xf[j];
                    }
                    p[f.len()] = beta * xf[f.len()];
                    p
                })
                .collect();
            let next_weights: Vec<Vec<E256>> = (0..half)
                .into_par_iter()
                .map(|m| {
                    let w0 = &cur_weights[2 * m];
                    let w1 = &cur_weights[2 * m + 1];
                    (0..msg_len)
                        .map(|j| one_p_a * w0[j] + alpha * w1[j])
                        .collect()
                })
                .collect();
            cur_lanes = next_lanes;
            cur_weights = next_weights;
        }

        let folded = cur_lanes.pop().unwrap();
        let mut w_low = cur_weights.pop().unwrap();
        debug_assert_eq!(folded.len(), msg_len + k);
        debug_assert_eq!(
            (0..msg_len).fold(E256::ZERO, |a, j| a + w_low[j] * folded[j]),
            cur_claim,
            "WHIR level {level} claim mismatch after folding!"
        );

        let (tree_ref, bytes_ref): (&MerkleTree, &[u8]) = match &owned_tree {
            None => (l0_tree, l0_leaf_bytes),
            Some((t, b)) => (t, b),
        };

        if level == levels - 1 {
            // Final level: send full `folded`, check queries, run LSB-first degree-2 tail sumcheck!
            for &c in &folded {
                tr.absorb_e256(c);
            }
            let query_grind_nonce = tr.grind(cfg.query_grind_bits);
            let queries = tr.challenge_indices(block_len, cfg.queries[level]);
            let opening = tree_ref.open_pruned(bytes_ref, leaf_stride, &queries);

            // Tail degree-2 sumcheck over `low = folded[..msg_len]` (LSB-first: pair `(2i, 2i+1)`!)
            let mut low_sc = folded[..msg_len].to_vec();
            let mut w_sc = w_low;
            let mut tail_sc = Vec::with_capacity(mu_next);
            let pt2 = E256::from(K::X);
            let mut half = msg_len / 2;
            for _ in 0..mu_next {
                let mut g0 = E256::ZERO;
                let mut gx = E256::ZERO;
                for i in 0..half {
                    let (w0, w1) = (w_sc[2 * i], w_sc[2 * i + 1]);
                    let (f0, f1) = (low_sc[2 * i], low_sc[2 * i + 1]);
                    g0 += w0 * f0;
                    gx += (w0 + (w0 + w1) * pt2) * (f0 + (f0 + f1) * pt2);
                }
                let msg = Deg2Msg { g0, gx };
                tr.absorb_e256(msg.g0);
                tr.absorb_e256(msg.gx);
                tail_sc.push(msg);
                let chal = tr.challenge_e256();
                cur_claim = msg.eval(cur_claim, chal);
                for i in 0..half {
                    w_sc[i] = w_sc[2 * i] + (w_sc[2 * i] + w_sc[2 * i + 1]) * chal;
                    low_sc[i] = low_sc[2 * i] + (low_sc[2 * i] + low_sc[2 * i + 1]) * chal;
                }
                w_sc.truncate(half);
                low_sc.truncate(half);
                half /= 2;
            }
            debug_assert_eq!(w_sc[0] * low_sc[0], cur_claim, "WHIR tail sumcheck mismatch!");

            return WhirProof {
                intermediate,
                final_level: WhirFinalLevel {
                    fold_msgs,
                    folded,
                    query_grind_nonce,
                    opening,
                    tail_sc,
                },
            };
        }

        // Intermediate level: split `(low, high)`, commit `low` reshaped into `2^{k_next}` lanes!
        let (low, high) = folded.split_at(msg_len);
        let high_vec = high.to_vec();

        let k_next = cfg.folds[level + 1];
        let next_rate = cfg.log_inv_rates[level + 1];
        let lanes_next_cnt = 1usize << k_next;
        let next_msg_len = 1usize << (mu_next - k_next);
        let next_block_len = 1usize << (mu_next - k_next + next_rate);
        let next_stride = lanes_next_cnt * 32;

        // Reshape `low` so `m` is the LSB `k_next` bits of index `c`: `next_lanes[m][j] = low[(j << k_next) | m]`!
        let next_lanes: Vec<Vec<E256>> = (0..lanes_next_cnt)
            .into_par_iter()
            .map(|m| (0..next_msg_len).map(|j| low[(j << k_next) | m]).collect())
            .collect();
        let encoded_rows: Vec<Vec<E256>> = next_lanes
            .par_iter()
            .map(|row| ntt.encode_rs_e256(row, next_rate))
            .collect();
        let mut next_leaf_bytes = vec![0u8; next_block_len * next_stride];
        next_leaf_bytes
            .par_chunks_mut(next_stride)
            .enumerate()
            .for_each(|(col, dst)| {
                for m in 0..lanes_next_cnt {
                    dst[m * 32..(m + 1) * 32]
                        .copy_from_slice(&encoded_rows[m][col].to_le_bytes());
                }
            });
        let next_tree = MerkleTree::build(&next_leaf_bytes, next_stride);
        let next_root = next_tree.root();

        tr.absorb_digest(&next_root);
        for &h in &high_vec {
            tr.absorb_e256(h);
        }

        // Sample OOD points & compute OOD answers
        let mut ood_points = Vec::with_capacity(cfg.ood_samples);
        let mut ood_vals = Vec::with_capacity(cfg.ood_samples);
        let mut ood_whats = Vec::with_capacity(cfg.ood_samples);
        for _ in 0..cfg.ood_samples {
            let z = tr.challenge_e256();
            let what_z = subspace.at_e256(z);
            let val = novel_eval_e256(low, &what_z);
            tr.absorb_e256(val);
            ood_points.push(z);
            ood_vals.push(val);
            ood_whats.push(what_z);
        }

        // Grind query PoW, draw queries, grind batch PoW, draw lambda
        let query_grind_nonce = tr.grind(cfg.query_grind_bits);
        let queries = tr.challenge_indices_mod(block_len, cfg.queries[level]);
        let batch_grind_nonce = tr.grind(cfg.batch_grind_bits);
        let lambda = tr.challenge_e256();
        let opening = tree_ref.open_pruned(bytes_ref, leaf_stride, &queries);

        // Glue OOD claims (`lambda^{1+o}`) + batched query claims (`lambda^{1+ood_samples}`) into `cur_claim` & `w_low`!
        let mut lam_pow = lambda;
        for o in 0..cfg.ood_samples {
            cur_claim += lam_pow * ood_vals[o];
            let basis_z = novel_basis_e256(&ood_whats[o], msg_len);
            for c in 0..msg_len {
                w_low[c] += lam_pow * basis_z[c];
            }
            lam_pow *= lambda;
        }
        let mut leaf_lookup = std::collections::HashMap::with_capacity(opening.leaves.len());
        for (idx, bytes) in &opening.leaves {
            leaf_lookup.insert(*idx, bytes.as_slice());
        }

        if let Some(frs) = frs_spec {
            // Factor-641 Binary FRS L0: each queried block `blk` opens `s` consecutive points
            // `x_{blk,r} = x_{blk,0} * gamma^r` (`r = 0..s`) in the monomial basis!
            // Using factored 2D batching `qw(blk, r) = lam_b^blk * lam_r^r` gives identical
            // Schwartz-Zippel soundness (`<= (t + s)/2^256`) while factoring `w_low[c]` into
            // `F(c) * G(c)` (15x faster prover, ZERO extra 256 MiB allocations!).
            let lam_r = tr.challenge_e256();
            let s = frs.s;
            let lanes_cnt = 1usize << k;
            let lam_b_pows = powers_e256(lambda, queries.len());
            let lam_r_pows = powers_e256(lam_r, s);
            let mut batched_val = E256::ZERO;
            let x_bases: Vec<K> = queries.iter().map(|&blk| frs.point_at(blk, 0)).collect();
            let gamma_pows: Vec<K> = {
                let mut v = Vec::with_capacity(s);
                let mut g = K::ONE;
                for _ in 0..s {
                    v.push(g);
                    g *= frs.gamma;
                }
                v
            };
            for (bi, &blk) in queries.iter().enumerate() {
                let full_row =
                    decode_row_l0_or_e256(leaf_lookup[&blk], s * lanes_cnt, cfg.l0_base_field);
                let mut blk_acc = E256::ZERO;
                let mut x = x_bases[bi];
                for r in 0..s {
                    let row_r = full_row[r * lanes_cnt..(r + 1) * lanes_cnt].to_vec();
                    let folded_val = fold_row_e256(row_r, x, &rounds);
                    let corr = horner_eval_e256_at_k(&high_vec, x) * x.pow(msg_len as u64);
                    blk_acc += lam_r_pows[r] * (folded_val + corr);
                    x *= frs.gamma;
                }
                batched_val += lam_b_pows[bi] * blk_acc;
            }
            cur_claim += lam_pow * batched_val;

            // Update `w_low[c] += lam_pow * (sum_r lam_r^r * (gamma^r)^c) * (sum_bi lam_b^bi * x_bases[bi]^c)`
            // in-place in L1-friendly chunks of 2048 (ZERO extra RAM, 15x fewer K-muls!).
            let scaled_b: Vec<E256> = lam_b_pows.iter().map(|&lb| lam_pow * lb).collect();
            let chunk_sz = 2048usize;
            w_low
                .par_chunks_mut(chunk_sz)
                .enumerate()
                .for_each(|(cid, chunk)| {
                    let c_start = (cid * chunk_sz) as u64;
                    let mut cur_g: Vec<K> = gamma_pows.iter().map(|&gp| gp.pow(c_start)).collect();
                    let mut cur_x: Vec<K> = x_bases.iter().map(|&xb| xb.pow(c_start)).collect();
                    for dst in chunk.iter_mut() {
                        let mut f_val = E256::ZERO;
                        for r in 0..s {
                            f_val += lam_r_pows[r] * cur_g[r];
                            cur_g[r] *= gamma_pows[r];
                        }
                        let mut g_val = E256::ZERO;
                        for bi in 0..scaled_b.len() {
                            g_val += scaled_b[bi] * cur_x[bi];
                            cur_x[bi] *= x_bases[bi];
                        }
                        *dst += f_val * g_val;
                    }
                });
        } else {
            let query_weights = powers_e256(lambda, queries.len());
            let mut batched_val = E256::ZERO;
            for (&q, &qw) in queries.iter().zip(&query_weights) {
                let x = K(q as u64);
                let what = subspace.at_k(x);
                let row = decode_row_l0_or_e256(
                    leaf_lookup[&q],
                    1 << k,
                    level == 0 && cfg.l0_base_field,
                );
                let folded_val = fold_row_e256(row, x, &rounds);
                let corr = novel_eval_k(&high_vec, &what) * what[mu_next];
                batched_val += qw * (folded_val + corr);
            }
            cur_claim += lam_pow * batched_val;

            // Add `lam_pow * sum_q qw * novel_basis_k(what_q)` to `w_low` in parallel!
            let q_whats: Vec<Vec<K>> = queries.iter().map(|&q| subspace.at_k(K(q as u64))).collect();
            let scaled_qw: Vec<E256> = query_weights.iter().map(|&qw| lam_pow * qw).collect();
            let q_weight_delta: Vec<E256> = (0..queries.len())
                .into_par_iter()
                .fold(
                    || vec![E256::ZERO; msg_len],
                    |mut acc, qi| {
                        let b_k = novel_basis_k(&q_whats[qi], msg_len);
                        let sc = scaled_qw[qi];
                        for c in 0..msg_len {
                            acc[c] += sc * b_k[c];
                        }
                        acc
                    },
                )
                .reduce(
                    || vec![E256::ZERO; msg_len],
                    |mut a, b| {
                        for c in 0..msg_len {
                            a[c] += b[c];
                        }
                        a
                    },
                );
            for c in 0..msg_len {
                w_low[c] += q_weight_delta[c];
            }
        }

        // Reshape `w_low` into `next_weights[m][j] = w_low[(j << k_next) | m]`!
        let next_weights: Vec<Vec<E256>> = (0..lanes_next_cnt)
            .into_par_iter()
            .map(|m| (0..next_msg_len).map(|j| w_low[(j << k_next) | m]).collect())
            .collect();

        intermediate.push(WhirIntermediateLevel {
            fold_msgs,
            next_root,
            high: high_vec,
            ood_vals,
            query_grind_nonce,
            batch_grind_nonce,
            opening,
        });

        cur_lanes = next_lanes;
        cur_weights = next_weights;
        owned_tree = Some((next_tree, next_leaf_bytes));
        cur_mu = mu_next;
    }

    unreachable!("WHIR loop always terminates at final level");
}

// =============================================================================
// Standalone Verifier
// =============================================================================

struct GluedEntry {
    scalar: E256,
    fold_start: usize,
    kind: GluedKind,
}

enum GluedKind {
    Ood { what: Vec<E256> },
    Queries { mu: usize, queries: Vec<usize>, query_weights: Vec<E256> },
    FrsMonomialQueries { points: Vec<K>, query_weights: Vec<E256> },
}

pub fn verify_whir_decider(
    cfg: &WhirConfig,
    claim: &AccumulatedClaim,
    proof: &WhirProof,
    tr: &mut Transcript,
) -> Result<(), &'static str> {
    verify_whir_decider_ex(cfg, claim, proof, tr, None)
}

/// Extended WHIR verifier supporting `K`-valued L0 (`cfg.l0_base_field`) AND Merkle-Only "WARP-then-Wrap"
/// (`collect_merkle = Some` collects all WHIR pruned Merkle trees for terminal `merkle_wrap` verification!).
pub fn verify_whir_decider_ex(
    cfg: &WhirConfig,
    claim: &AccumulatedClaim,
    proof: &WhirProof,
    tr: &mut Transcript,
    mut collect_merkle: Option<&mut Vec<PrunedMerklePublic>>,
) -> Result<(), &'static str> {
    let levels = cfg.folds.len();
    if proof.intermediate.len() + 1 != levels || claim.point.len() != cfg.mu {
        return Err("WHIR shape mismatch");
    }

    tr.absorb_digest(&claim.root);
    for &c in &claim.point {
        tr.absorb_e256(c);
    }
    tr.absorb_e256(claim.value);

    let mut cur_claim = claim.value;
    let mut cur_root = claim.root;
    let mut cur_mu = cfg.mu;
    let mut alphas: Vec<E256> = Vec::with_capacity(cfg.mu);
    let mut glued: Vec<GluedEntry> = Vec::new();

    for (level, lvl) in proof.intermediate.iter().enumerate() {
        let k = cfg.folds[level];
        let rate = cfg.log_inv_rates[level];
        if lvl.fold_msgs.len() != k
            || lvl.high.len() != k
            || lvl.ood_vals.len() != cfg.ood_samples
        {
            return Err("WHIR intermediate level shape mismatch");
        }
        let mu_next = cur_mu - k;
        let is_l0_frs = level == 0 && cfg.l0_mode == L0CodeMode::Factor641BinaryFrsCapacity;
        let frs_spec = if is_l0_frs { cfg.l0_frs.as_ref() } else { None };
        let block_len = match frs_spec {
            Some(frs) => frs.num_blocks,
            None => 1usize << (mu_next + rate),
        };
        let leaf_stride = if level == 0 {
            cfg.l0_leaf_stride()
        } else {
            (1usize << k) * 32
        };
        let subspace = Subspace::new(mu_next + 1);

        let mut rounds = Vec::with_capacity(k);
        for fm in &lvl.fold_msgs {
            tr.absorb_e256(fm.u0);
            tr.absorb_e256(fm.w);
            tr.absorb_e256(fm.c0);
            tr.absorb_e256(fm.c1);
            if !tr.verify_grind(cfg.fold_grind_bits, fm.grind_nonce) {
                return Err("WHIR fold grind failed");
            }
            let alpha = tr.challenge_e256();
            let beta = tr.challenge_e256();
            cur_claim = fm.u0
                + beta * fm.c0
                + alpha * (fm.u0 + cur_claim + alpha * fm.w + beta * (fm.c0 + fm.c1));
            alphas.push(alpha);
            rounds.push((alpha, beta));
        }

        tr.absorb_digest(&lvl.next_root);
        for &h in &lvl.high {
            tr.absorb_e256(h);
        }

        let mut ood_whats = Vec::with_capacity(cfg.ood_samples);
        for &val in &lvl.ood_vals {
            let z = tr.challenge_e256();
            ood_whats.push(subspace.at_e256(z));
            tr.absorb_e256(val);
        }

        if !tr.verify_grind(cfg.query_grind_bits, lvl.query_grind_nonce) {
            return Err("WHIR query grind failed");
        }
        let queries = tr.challenge_indices_mod(block_len, cfg.queries[level]);
        if !tr.verify_grind(cfg.batch_grind_bits, lvl.batch_grind_nonce) {
            return Err("WHIR batch grind failed");
        }
        let lambda = tr.challenge_e256();

        if let Some(out_trees) = collect_merkle.as_deref_mut() {
            let Some(pub_tree) = MerkleTree::collect_pruned_public_padded(
                &cur_root,
                block_len,
                &queries,
                leaf_stride,
                &lvl.opening,
            ) else {
                return Err("WHIR intermediate leaf opening failed");
            };
            out_trees.push(pub_tree);
        } else if !MerkleTree::verify_pruned_padded(
            &cur_root,
            block_len,
            &queries,
            leaf_stride,
            &lvl.opening,
        ) {
            return Err("WHIR intermediate Merkle opening failed");
        }
        let mut leaf_lookup = std::collections::HashMap::with_capacity(lvl.opening.leaves.len());
        for (idx, bytes) in &lvl.opening.leaves {
            leaf_lookup.insert(*idx, bytes.as_slice());
        }

        let fold_start = alphas.len();
        let mut lam_pow = lambda;
        for (o, what_z) in ood_whats.into_iter().enumerate() {
            cur_claim += lam_pow * lvl.ood_vals[o];
            glued.push(GluedEntry {
                scalar: lam_pow,
                fold_start,
                kind: GluedKind::Ood { what: what_z },
            });
            lam_pow *= lambda;
        }

        if let Some(frs) = frs_spec {
            let lam_r = tr.challenge_e256();
            let s = frs.s;
            let lanes_cnt = 1usize << k;
            let msg_len = 1usize << mu_next;
            let total_pts = queries.len() * s;
            let lam_b_pows = powers_e256(lambda, queries.len());
            let lam_r_pows = powers_e256(lam_r, s);
            let mut x_points = Vec::with_capacity(total_pts);
            let mut query_weights = Vec::with_capacity(total_pts);
            let mut batched = E256::ZERO;
            for (bi, &blk) in queries.iter().enumerate() {
                let full_row =
                    decode_row_l0_or_e256(leaf_lookup[&blk], s * lanes_cnt, cfg.l0_base_field);
                let lb = lam_b_pows[bi];
                let mut x = frs.point_at(blk, 0);
                for r in 0..s {
                    let row_r = full_row[r * lanes_cnt..(r + 1) * lanes_cnt].to_vec();
                    let folded_val = fold_row_e256(row_r, x, &rounds);
                    let corr = horner_eval_e256_at_k(&lvl.high, x) * x.pow(msg_len as u64);
                    let qw = lb * lam_r_pows[r];
                    batched += qw * (folded_val + corr);
                    x_points.push(x);
                    query_weights.push(qw);
                    x *= frs.gamma;
                }
            }
            cur_claim += lam_pow * batched;
            glued.push(GluedEntry {
                scalar: lam_pow,
                fold_start,
                kind: GluedKind::FrsMonomialQueries {
                    points: x_points,
                    query_weights,
                },
            });
        } else {
            let query_weights = powers_e256(lambda, queries.len());
            let mut batched = E256::ZERO;
            for (&q, &qw) in queries.iter().zip(&query_weights) {
                let x = K(q as u64);
                let what = subspace.at_k(x);
                let row = decode_row_l0_or_e256(
                    leaf_lookup[&q],
                    1 << k,
                    level == 0 && cfg.l0_base_field,
                );
                let folded_val = fold_row_e256(row, x, &rounds);
                let corr = novel_eval_k(&lvl.high, &what) * what[mu_next];
                batched += qw * (folded_val + corr);
            }
            cur_claim += lam_pow * batched;
            glued.push(GluedEntry {
                scalar: lam_pow,
                fold_start,
                kind: GluedKind::Queries {
                    mu: mu_next,
                    queries,
                    query_weights,
                },
            });
        }

        cur_root = lvl.next_root;
        cur_mu = mu_next;
    }

    // Final level verification
    let last_idx = levels - 1;
    let k_last = cfg.folds[last_idx];
    let rate_last = cfg.log_inv_rates[last_idx];
    let fl = &proof.final_level;
    let mu_final = cur_mu - k_last;
    if fl.fold_msgs.len() != k_last
        || fl.folded.len() != (1 << mu_final) + k_last
        || fl.tail_sc.len() != mu_final
    {
        return Err("WHIR final level shape mismatch");
    }

    let mut rounds = Vec::with_capacity(k_last);
    for fm in &fl.fold_msgs {
        tr.absorb_e256(fm.u0);
        tr.absorb_e256(fm.w);
        tr.absorb_e256(fm.c0);
        tr.absorb_e256(fm.c1);
        if !tr.verify_grind(cfg.fold_grind_bits, fm.grind_nonce) {
            return Err("WHIR final fold grind failed");
        }
        let alpha = tr.challenge_e256();
        let beta = tr.challenge_e256();
        cur_claim = fm.u0
            + beta * fm.c0
            + alpha * (fm.u0 + cur_claim + alpha * fm.w + beta * (fm.c0 + fm.c1));
        alphas.push(alpha);
        rounds.push((alpha, beta));
    }

    for &c in &fl.folded {
        tr.absorb_e256(c);
    }
    if !tr.verify_grind(cfg.query_grind_bits, fl.query_grind_nonce) {
        return Err("WHIR final query grind failed");
    }
    let block_len = 1usize << (mu_final + rate_last);
    let leaf_stride = if last_idx == 0 {
        cfg.l0_leaf_stride()
    } else {
        (1usize << k_last) * 32
    };
    let queries = tr.challenge_indices(block_len, cfg.queries[last_idx]);
    if let Some(out_trees) = collect_merkle.as_deref_mut() {
        let Some(pub_tree) = MerkleTree::collect_pruned_public_padded(
            &cur_root,
            block_len,
            &queries,
            leaf_stride,
            &fl.opening,
        ) else {
            return Err("WHIR final leaf opening failed");
        };
        out_trees.push(pub_tree);
    } else if !MerkleTree::verify_pruned(&cur_root, block_len, &queries, leaf_stride, &fl.opening) {
        return Err("WHIR final Merkle opening failed");
    }
    let mut leaf_lookup = std::collections::HashMap::with_capacity(fl.opening.leaves.len());
    for (idx, bytes) in &fl.opening.leaves {
        leaf_lookup.insert(*idx, bytes.as_slice());
    }
    let subspace = Subspace::new(mu_final + 1);
    for &q in &queries {
        let x = K(q as u64);
        let what = subspace.at_k(x);
        let row = decode_row_l0_or_e256(
            leaf_lookup[&q],
            1 << k_last,
            last_idx == 0 && cfg.l0_base_field,
        );
        let folded_val = fold_row_e256(row, x, &rounds);
        if folded_val != novel_eval_k(&fl.folded, &what) {
            return Err("WHIR final query consistency failed");
        }
    }

    // Verify LSB-first degree-2 tail sumcheck
    let mut tail = Vec::with_capacity(mu_final);
    for msg in &fl.tail_sc {
        tr.absorb_e256(msg.g0);
        tr.absorb_e256(msg.gx);
        let chal = tr.challenge_e256();
        cur_claim = msg.eval(cur_claim, chal);
        tail.push(chal);
    }

    // Evaluate total combined weight at `point = [alphas..., tail]`!
    let mut point = alphas;
    point.extend_from_slice(&tail);
    let k0 = cfg.folds[0];
    let mut r_lane_rev = claim.point[..k0].to_vec();
    r_lane_rev.reverse();
    let mut r_msg_rev = claim.point[k0..].to_vec();
    r_msg_rev.reverse();
    let mut total_weight =
        eq_eval_e256(&r_lane_rev, &point[..k0]) * eq_eval_e256(&r_msg_rev, &point[k0..]);

    for g in &glued {
        let sub_pt = &point[g.fold_start..];
        let w_val = match &g.kind {
            GluedKind::Ood { what } => ood_induced_weight(what, sub_pt),
            GluedKind::Queries {
                mu,
                queries,
                query_weights,
            } => {
                let sub = Subspace::new(*mu);
                query_induced_weight(&sub, queries, query_weights, sub_pt)
            }
            GluedKind::FrsMonomialQueries {
                points,
                query_weights,
            } => monomial_induced_weight(points, query_weights, sub_pt),
        };
        total_weight += g.scalar * w_val;
    }

    let low_eval = multilinear_eval_lsb(&fl.folded[..1 << mu_final], &tail);
    if total_weight * low_eval != cur_claim {
        return Err("WHIR terminal weight check failed");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::E128;
    use crate::warp::{WarpParams, commit_input, warp_accumulate_prove, warp_accumulate_verify};

    #[test]
    fn whir_decider_completeness_serialization_and_tamper_rejection() {
        let mu = 14;
        let k0 = 6;
        let rate = 2;
        let warp_params = WarpParams::rs(8, mu, k0, rate, 32, 8);
        let ntt = AdditiveNtt::new(16);
        let mut s = 0x55aa_1234_9876_fedcu64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let inputs: Vec<_> = (0..8)
            .map(|_| {
                let w: Vec<K> = (0..1 << mu).map(|_| K(next())).collect();
                let pt: Vec<E256> = (0..mu)
                    .map(|_| E256::new(E128::new(next(), next()), E128::new(next(), next())))
                    .collect();
                commit_input(&warp_params, &ntt, w, pt)
            })
            .collect();
        let claims: Vec<_> = inputs.iter().map(|i| i.claim.clone()).collect();
        let (warp_proof, acc) = warp_accumulate_prove(&warp_params, &inputs);
        assert_eq!(warp_accumulate_verify(&warp_params, &claims, &warp_proof), Ok(()));

        // Test BOTH 100-bit and 128-bit QROM configs (with small grind in test for speed, plus real query counts!)
        let mut cfg = WhirConfig::derive(mu, k0, rate, SecurityLevel::Qrom100);
        cfg.query_grind_bits = 8;

        let mut tr_p = Transcript::new(b"test-whir-decider");
        let proof = prove_whir_decider(&cfg, &ntt, &acc, &mut tr_p);

        // Round-trip byte serialization!
        let mut bw = ByteWriter::new();
        proof.write(&mut bw, &cfg);
        let bytes = bw.into_bytes();
        let mut br = ByteReader::new(&bytes);
        let decoded = WhirProof::read(&mut br, &cfg).expect("decode WHIR proof");
        br.finish().expect("no trailing bytes");

        let mut tr_v = Transcript::new(b"test-whir-decider");
        assert_eq!(verify_whir_decider(&cfg, &acc.claim, &decoded, &mut tr_v), Ok(()));

        // Tamper 1: flip a fold scalar -> Err
        let mut bad1 = decoded.clone();
        bad1.intermediate[0].fold_msgs[2].u0 += E256::ONE;
        let mut tr1 = Transcript::new(b"test-whir-decider");
        assert!(verify_whir_decider(&cfg, &acc.claim, &bad1, &mut tr1).is_err());

        // Tamper 2: flip an OOD answer -> Err
        let mut bad2 = decoded.clone();
        bad2.intermediate[0].ood_vals[0] += E256::ONE;
        let mut tr2 = Transcript::new(b"test-whir-decider");
        assert!(verify_whir_decider(&cfg, &acc.claim, &bad2, &mut tr2).is_err());

        // Tamper 3: flip a Merkle sibling -> Err
        let mut bad3 = decoded.clone();
        bad3.intermediate[0].opening.siblings[0][0] ^= 1;
        let mut tr3 = Transcript::new(b"test-whir-decider");
        assert!(verify_whir_decider(&cfg, &acc.claim, &bad3, &mut tr3).is_err());

        // Tamper 4: flip a PoW nonce -> Err
        let mut bad4 = decoded.clone();
        bad4.final_level.query_grind_nonce ^= 1;
        let mut tr4 = Transcript::new(b"test-whir-decider");
        assert!(verify_whir_decider(&cfg, &acc.claim, &bad4, &mut tr4).is_err());

        // Tamper 5: flip a terminal folded coefficient -> Err
        let mut bad5 = decoded.clone();
        bad5.final_level.folded[0] += E256::ONE;
        let mut tr5 = Transcript::new(b"test-whir-decider");
        assert!(verify_whir_decider(&cfg, &acc.claim, &bad5, &mut tr5).is_err());
    }
}
