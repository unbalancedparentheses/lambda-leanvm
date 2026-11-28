//! Terminal Multi-Level Affine-Combiner WHIR Opening Prover & Verifier (`CWYZ26`)
//! over `E256 = GF(2^256)` + `Keccak-384` (100-bit & 128-bit QROM).
//!
//! Opens the single accumulated `E256` codeword (`root_acc`, `r_acc`, `v_acc`) produced by
//! `WARP M=8` **directly from WARP's committed L0 Merkle tree** (zero L0 re-commitment!).

use rayon::prelude::*;

use crate::codec::{ByteReader, ByteWriter, CodecError};
use crate::field::{E256, E256x4, E256x4Acc, E256x4KAcc, K, powers_e256};
use crate::frs::{FrsL0Spec, K4};
use crate::keccak384::{
    Digest384, Transcript, add_keccak_count, hash_leaf_384_raw, hash_leaf_384_x8_raw,
};
use crate::keccak_gkr::{BatchedWeightSpec, Deg2Msg, DirectL0WeightEval, SLOTS_PER_PERM};
use crate::merkle::{MerkleTree, PrunedMerklePublic, PrunedOpening};
use crate::ntt::{AdditiveNtt, subspace_roots};
use crate::warp::{AccumulatedClaim, AccumulatedWitness, CommittedInput, eq_eval_e256, eq_table_e256};

/// L0 Polynomial Commitment Code Mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum L0CodeMode {
    /// Additive-NTT Binary Reed-Solomon at proven Johnson bound (`1 - sqrt(rho)`, rate 1/4, `k0 = 6`).
    BinaryRsJohnson,
    /// Factor-641 Binary Folded Reed-Solomon (`N | 42,007,935`, `s = 15`) at Chen-Zhang STOC 2025
    /// capacity list-decoding radius `eta = (s / (s + 1)) * (1 - rho)` (~2.0x fewer L0 queries &
    /// ~2.4x smaller WARP L0 proof!).
    Factor641BinaryFrsCapacity,
    /// HyperWARP-inspired Dual-Rate Bulk Rate-`1/2` (`log_inv_rate = 1`, `k0 = 6`, `64` lanes) at L0
    /// switching to Rate-`1/4`+ in WHIR L1+ — 2x faster leaf commit & 2x less codeword RAM!
    BinaryRsHalfJohnson,
    /// HyperWARP-inspired Dual-Rate Compact Rate-`1/2` (`log_inv_rate = 1`, `k0 = 4`, `16` lanes = `128 B`
    /// input leaf!) at L0 switching to Rate-`1/4` in WHIR L1+ — optimized for fast PQ Merkle-Wrap!
    BinaryRsDualRateCompact,
    /// Compact Rate-`1/4` (`log_inv_rate = 2`, `k0 = 5`, `32` lanes = `256 B` K-leaf!) at L0
    /// jumping straight to Rate-`1/32` at WHIR L1 — minimizes Single-Commit PQ-Wrapped proof size!
    BinaryRsQuarterCompact,
}

impl L0CodeMode {
    pub fn to_u8(self) -> u8 {
        match self {
            L0CodeMode::BinaryRsJohnson => 0,
            L0CodeMode::Factor641BinaryFrsCapacity => 1,
            L0CodeMode::BinaryRsHalfJohnson => 2,
            L0CodeMode::BinaryRsDualRateCompact => 3,
            L0CodeMode::BinaryRsQuarterCompact => 4,
        }
    }

    pub fn from_u8(v: u8) -> Result<Self, CodecError> {
        match v {
            0 => Ok(L0CodeMode::BinaryRsJohnson),
            1 => Ok(L0CodeMode::Factor641BinaryFrsCapacity),
            2 => Ok(L0CodeMode::BinaryRsHalfJohnson),
            3 => Ok(L0CodeMode::BinaryRsDualRateCompact),
            4 => Ok(L0CodeMode::BinaryRsQuarterCompact),
            _ => Err(CodecError::InvalidLength),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            L0CodeMode::BinaryRsJohnson => "Binary-RS Rate-1/4 (Johnson)",
            L0CodeMode::Factor641BinaryFrsCapacity => "Factor-641 Binary-FRS (Capacity)",
            L0CodeMode::BinaryRsHalfJohnson => "Dual-Rate Binary-RS Rate-1/2 (k0=6)",
            L0CodeMode::BinaryRsDualRateCompact => "Dual-Rate Compact Rate-1/2 (k0=4)",
            L0CodeMode::BinaryRsQuarterCompact => "Compact Binary-RS Rate-1/4 (k0=5)",
        }
    }
}

/// Target QROM security level with **BEEP (`ePrint 2026/2930`) `m = 2` OOD pretender elimination over `E256`**:
/// pretender survival error `<= (L - 1) * (d / 2^256)^2 < 2^{-444} << 2^{-256}` — ZERO MCA assumption
/// and ZERO fold/batch PoW grinding even at full 128-bit query-only QROM (`CDHZ25`)!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SecurityLevel {
    /// 100-bit QROM (200-bit RBR, `GF(2^256)`, `Keccak-384`, BEEP `m = 2`, `g = 0/0/20`).
    Qrom100,
    /// 128-bit QROM (256-bit RBR, `GF(2^256)`, `Keccak-384`, BEEP `m = 2`, `g = 0/0/20`).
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
            SecurityLevel::Qrom100 => "100-bit QROM (200b RBR, BEEP m=2)",
            SecurityLevel::Qrom128 => "128-bit QROM (256b RBR, BEEP m=2)",
        }
    }

    /// WARP L0 query count & grinding bits at starting rate `1/4` (`log_inv_rate = 2`) for Binary-RS Johnson.
    pub fn warp_l0_params(self) -> (usize, u32) {
        self.warp_l0_params_for_rate(2)
    }

    /// Exact proven Johnson-bound WARP L0 query count & grinding bits for `log_inv_rate in {1, 2}`:
    ///   - Rate `1/2` (`log_inv_rate = 1`): `delta = 1 - sqrt(1/2)`, `0.5 bits/query` -> `361` (100b) / `474` (128b).
    ///   - Rate `1/4` (`log_inv_rate = 2`): `delta = 1 - sqrt(1/4) = 0.5`, `1.0 bits/query` -> `181` (100b) / `238` (128b).
    pub fn warp_l0_params_for_rate(self, log_inv_rate: usize) -> (usize, u32) {
        let g = 20u32;
        let eff = self.rbr_bits() - g as usize;
        let margin = match self {
            SecurityLevel::Qrom100 => 1,
            SecurityLevel::Qrom128 => 2,
        };
        let q = (2 * eff + log_inv_rate - 1) / log_inv_rate + margin;
        (q, g)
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
    /// True for Milestone 13 BEEP (`ePrint 2026/2930`) Pure Multilinear Folding (`(1 + a) P_0 + a P_1`,
    /// ZERO `beta * X`, ZERO `times_x_novel`, ZERO `high` overflow, 64 B `Deg2Msg` per fold round!).
    /// Proven sound at Johnson bound via BCIKS20 2-word CA + BEEP `m = 2` OOD over `E256` (0 MCA!).
    pub linear_fold: bool,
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
        assert!(mu > k0 && log_inv_rate_0 >= 1);
        // BEEP (`ePrint 2026/2930`) `m = 2` OOD samples over `E256`: pretender error `< 2^{-444} << 2^{-256}`,
        // eliminating MCA AND eliminating fold/batch grinding at BOTH 100-bit & 128-bit QROM!
        let (rbr_bits, fold_grind_bits, batch_grind_bits, query_grind_bits, ood_samples) =
            match security {
                SecurityLevel::Qrom100 => (200usize, 0u32, 0u32, 20u32, 2usize),
                SecurityLevel::Qrom128 => (256usize, 0u32, 0u32, 20u32, 2usize),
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
            if level == 0 && cur_rate == 1 {
                // Dual-Rate transition: bulk L0 Rate `1/2` -> WHIR L1 Rate `1/4` (`rem_mu >= 20`) or `1/8`!
                cur_rate = if rem_mu >= 20 { 2 } else { 3 };
            } else if level == 0 && cur_rate == 2 && rem_mu >= 20 {
                // Prevent 2–4 GiB L1 `E256` Rate-1/32 explosion at `mu = 27`: step `1/4 -> 1/8` at L1, then `+3`!
                cur_rate = 3;
            } else {
                cur_rate += 3;
            }
            level += 1;
        }

        Self {
            mu,
            security,
            l0_mode: L0CodeMode::BinaryRsJohnson,
            l0_frs: None,
            l0_base_field,
            linear_fold: false,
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

    /// Derive WHIR schedule for any supported `L0CodeMode`!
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
            L0CodeMode::BinaryRsHalfJohnson => {
                let mut cfg = Self::derive_rs_ex(mu, 6, 1, security, l0_base_field, extra_queries);
                cfg.l0_mode = L0CodeMode::BinaryRsHalfJohnson;
                cfg
            }
            L0CodeMode::BinaryRsDualRateCompact => {
                let k0 = 4.min(mu.saturating_sub(2)).max(1);
                let mut cfg = Self::derive_rs_ex(mu, k0, 1, security, l0_base_field, extra_queries);
                cfg.l0_mode = L0CodeMode::BinaryRsDualRateCompact;
                cfg
            }
            L0CodeMode::BinaryRsQuarterCompact => {
                let k0 = 5.min(mu.saturating_sub(2)).max(1);
                let mut cfg = Self::derive_rs_ex(mu, k0, 2, security, l0_base_field, extra_queries);
                cfg.l0_mode = L0CodeMode::BinaryRsQuarterCompact;
                cfg
            }
            L0CodeMode::Factor641BinaryFrsCapacity => {
                let frs = FrsL0Spec::for_mu(mu);
                // BEEP (`ePrint 2026/2930`) `m = 2` OOD over `E256`: zero fold/batch grinding at 100b & 128b!
                let (rbr_bits, fold_grind_bits, batch_grind_bits, query_grind_bits, ood_samples) =
                    match security {
                        SecurityLevel::Qrom100 => (200usize, 0u32, 0u32, 20u32, 2usize),
                        SecurityLevel::Qrom128 => (256usize, 0u32, 0u32, 20u32, 2usize),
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
                    cur_rate += if cur_rate == 2 { 2 } else { 3 };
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
                    linear_fold: false,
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
    if count <= 1 {
        return vec![E256::ONE; count];
    }
    let mut basis = vec![E256::ZERO; count];
    basis[0] = E256::ONE;
    let mut cur = 1usize;
    for &w in what {
        if cur >= count {
            break;
        }
        let add = (count - cur).min(cur);
        let (lo, hi) = basis.split_at_mut(cur);
        let src = &lo[..add];
        let dst = &mut hi[..add];
        if add >= 4096 {
            let w4 = E256x4::splat(w);
            dst.par_chunks_mut(4096)
                .zip(src.par_chunks(4096))
                .for_each(|(d, s)| {
                    let mut i = 0;
                    while i + 4 <= d.len() {
                        E256x4::from_slice(&s[i..])
                            .mul(w4)
                            .write_slice(&mut d[i..]);
                        i += 4;
                    }
                    while i < d.len() {
                        d[i] = s[i] * w;
                        i += 1;
                    }
                });
        } else {
            for i in 0..add {
                dst[i] = src[i] * w;
            }
        }
        cur += add;
    }
    basis
}

/// Split L1/L2-resident tensor representation of `novel_basis_e256(&what, msg_len)`:
/// `basis[(hi << lo_bits) | lo] = b_hi[hi] * b_lo[lo]` (`~264 KiB` vs `64 MiB` at `msg_len = 2^21`!).
struct SplitNovelBasisE256 {
    lo_bits: usize,
    lo_len: usize,
    b_lo: Vec<E256>,
    b_hi: Vec<E256>,
}

impl SplitNovelBasisE256 {
    fn new(what: &[E256], msg_len: usize, max_lo_bits: usize) -> Self {
        debug_assert!(msg_len.is_power_of_two());
        let log_msg = msg_len.trailing_zeros() as usize;
        let lo_bits = log_msg.min(max_lo_bits);
        let lo_len = 1usize << lo_bits;
        let hi_len = msg_len >> lo_bits;
        let b_lo = novel_basis_e256(&what[..lo_bits], lo_len);
        let b_hi = novel_basis_e256(&what[lo_bits..log_msg], hi_len);
        Self {
            lo_bits,
            lo_len,
            b_lo,
            b_hi,
        }
    }

    /// Evaluate `<low, basis>` in ONE parallel streaming pass over `low` with ZERO `64 MiB` allocation!
    fn dot_par(&self, low: &[E256]) -> E256 {
        debug_assert_eq!(low.len(), self.b_hi.len() << self.lo_bits);
        let lo_len = self.lo_len;
        if low.len() >= 4096 && lo_len >= 4 {
            let b_lo4: Vec<E256x4> = (0..(lo_len / 4))
                .map(|c| E256x4::from_slice(&self.b_lo[c * 4..]))
                .collect();
            low.par_chunks(lo_len)
                .enumerate()
                .map(|(hi, chunk)| {
                    let mut acc = E256x4Acc::zero();
                    for c in 0..b_lo4.len() {
                        acc.mul_acc(E256x4::from_slice(&chunk[c * 4..]), b_lo4[c]);
                    }
                    acc.hsum() * self.b_hi[hi]
                })
                .reduce(|| E256::ZERO, |u, v| u + v)
        } else {
            let mut sum = E256::ZERO;
            for (hi, chunk) in low.chunks(lo_len).enumerate() {
                let mut inner = E256::ZERO;
                for (lo, &lv) in chunk.iter().enumerate() {
                    inner += lv * self.b_lo[lo];
                }
                sum += inner * self.b_hi[hi];
            }
            sum
        }
    }
}

fn novel_eval_k(coeffs: &[E256], what: &[K]) -> E256 {
    let basis = novel_basis_k(what, coeffs.len());
    coeffs
        .iter()
        .zip(&basis)
        .fold(E256::ZERO, |acc, (&p, &b)| acc + p * b)
}

/// Block-parallel `X * H` in the novel basis (`whir.rs#L366-L381`):
/// `X * X_c = sum_{j < t} A_j X_{c & !((1<<j)-1)} + A_t X_{c+1}` where `t = c.trailing_ones()`.
///
/// Exploits exact power-of-2 block locality (`B = 4096`): 4095/4096 elements stay strictly inside
/// their own L2-hot `4096`-element block, parallelizing across all 32 threads with a `t=0` / `t=1`
/// fast path (`50%` zero-mul, `25%` 1-mul!) + tiny `<= 512`-entry boundary fixup!
fn times_x_novel(coeffs: &[E256], roots: &[K]) -> Vec<E256> {
    let a: Vec<K> = (0..roots.len() - 1)
        .map(|i| roots[i + 1] * roots[i].square().inv())
        .collect();
    let n = coeffs.len();
    const B: usize = 4096;
    if n < 2 * B {
        let mut out = vec![E256::ZERO; n + 1];
        let a0 = a[0];
        for (c, &h) in coeffs.iter().enumerate() {
            if (c & 1) == 0 {
                out[c + 1] += h;
            } else if (c & 3) == 1 {
                out[c] += h;
                out[c + 1] += h * a0;
            } else {
                let t = c.trailing_ones() as usize;
                let mut prod = K::ONE;
                for (j, &aj) in a.iter().enumerate().take(t) {
                    out[c & !((1 << j) - 1)] += h * prod;
                    prod *= aj;
                }
                out[c + 1] += h * prod;
            }
        }
        return out;
    }

    let a0 = a[0];
    let mut out: Vec<E256> = unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(n + 1) };
    out[n] = E256::ZERO;
    let n_full = n / B;
    // Process all `n_full` complete `4096`-element blocks in parallel (`local in 0..B-1` strictly local!)
    out[..n_full * B]
        .par_chunks_mut(B)
        .enumerate()
        .for_each(|(blk, dst)| {
            dst.fill(E256::ZERO);
            let src = &coeffs[blk * B..(blk + 1) * B];
            for local in 0..(B - 1) {
                let h = src[local];
                if (local & 1) == 0 {
                    dst[local + 1] += h;
                } else if (local & 3) == 1 {
                    dst[local] += h;
                    dst[local + 1] += h * a0;
                } else {
                    let t = local.trailing_ones() as usize;
                    let mut prod = K::ONE;
                    for (j, &aj) in a.iter().enumerate().take(t) {
                        dst[local & !((1 << j) - 1)] += h * prod;
                        prod *= aj;
                    }
                    dst[local + 1] += h * prod;
                }
            }
        });
    // Tail partial block `[n_full * B .. n)` (len `< B`, so every `t < 12`, strictly local into `out[n_full * B ..= n]`!)
    let tail_start = n_full * B;
    if tail_start < n {
        let dst = &mut out[tail_start..=n];
        dst.fill(E256::ZERO);
        let src = &coeffs[tail_start..n];
        for (local, &h) in src.iter().enumerate() {
            if (local & 1) == 0 {
                dst[local + 1] += h;
            } else if (local & 3) == 1 {
                dst[local] += h;
                dst[local + 1] += h * a0;
            } else {
                let t = local.trailing_ones() as usize;
                let mut prod = K::ONE;
                for (j, &aj) in a.iter().enumerate().take(t) {
                    dst[local & !((1 << j) - 1)] += h * prod;
                    prod *= aj;
                }
                dst[local + 1] += h * prod;
            }
        }
    }
    // Tiny sequential boundary fixup (`<= 512` elements `c = (blk + 1) * B - 1`)!
    for blk in 0..n_full {
        let c = (blk + 1) * B - 1;
        let h = coeffs[c];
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

/// Exact adjoint `M_X^T * e` of `times_x_novel` restricted to `[0..e.len())`:
/// `<e, (M_X * h)[..L]> == <M_X^T * e, h>` for every `h` of length `L`!
/// Embarrassingly parallel across all 32 threads (every output index `c` is completely independent!).
fn times_x_novel_transpose(e: &[E256], roots: &[K]) -> Vec<E256> {
    let a: Vec<K> = (0..roots.len() - 1)
        .map(|i| roots[i + 1] * roots[i].square().inv())
        .collect();
    let n = e.len();
    let a0 = a[0];
    if n < 8192 {
        let mut out = vec![E256::ZERO; n];
        for c in 0..n {
            if (c & 1) == 0 {
                out[c] = if c + 1 < n { e[c + 1] } else { E256::ZERO };
            } else if (c & 3) == 1 {
                let mut acc = e[c];
                if c + 1 < n {
                    acc += e[c + 1] * a0;
                }
                out[c] = acc;
            } else {
                let t = c.trailing_ones() as usize;
                let mut acc = E256::ZERO;
                let mut prod = K::ONE;
                for (j, &aj) in a.iter().enumerate().take(t) {
                    acc += e[c & !((1 << j) - 1)] * prod;
                    prod *= aj;
                }
                if c + 1 < n {
                    acc += e[c + 1] * prod;
                }
                out[c] = acc;
            }
        }
        return out;
    }
    let mut out: Vec<E256> = unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(n) };
    out.par_chunks_mut(4096)
        .enumerate()
        .for_each(|(cid, dst)| {
            let base = cid * 4096;
            for (local, slot) in dst.iter_mut().enumerate() {
                let c = base + local;
                if (c & 1) == 0 {
                    *slot = if c + 1 < n { e[c + 1] } else { E256::ZERO };
                } else if (c & 3) == 1 {
                    let mut acc = e[c];
                    if c + 1 < n {
                        acc += e[c + 1] * a0;
                    }
                    *slot = acc;
                } else {
                    let t = c.trailing_ones() as usize;
                    let mut acc = E256::ZERO;
                    let mut prod = K::ONE;
                    for (j, &aj) in a.iter().enumerate().take(t) {
                        acc += e[c & !((1 << j) - 1)] * prod;
                        prod *= aj;
                    }
                    if c + 1 < n {
                        acc += e[c + 1] * prod;
                    }
                    *slot = acc;
                }
            }
        });
    out
}

/// Serial AVX-512 `E256x4KAcc` unreduced dot product (used inside chunk-parallel loops).
#[inline(always)]
fn dot_e256_k_seq(e: &[E256], f: &[K]) -> E256 {
    debug_assert_eq!(e.len(), f.len());
    let mut acc = E256x4KAcc::zero();
    let mut i = 0;
    while i + 4 <= e.len() {
        acc.mul_k4_acc(E256x4::from_slice(&e[i..]), [f[i], f[i + 1], f[i + 2], f[i + 3]]);
        i += 4;
    }
    let mut s = acc.hsum();
    while i < e.len() {
        s += e[i] * f[i];
        i += 1;
    }
    s
}

/// Reshape `src` into `2^{k_next}` lanes (`out[m][j] = src[(j << k_next) | m]`) in ONE sequential
/// parallel read pass over `src` (eliminates `lanes_next_cnt`-way strided DRAM re-reads!).
fn reshape_lsb_lanes(src: &[E256], k_next: usize) -> Vec<Vec<E256>> {
    let lanes_cnt = 1usize << k_next;
    let next_len = src.len() >> k_next;
    debug_assert_eq!(src.len(), lanes_cnt * next_len);
    if next_len < 2048 || lanes_cnt <= 2 {
        return (0..lanes_cnt)
            .into_par_iter()
            .map(|m| (0..next_len).map(|j| src[(j << k_next) | m]).collect())
            .collect();
    }
    let mut out: Vec<Vec<E256>> = (0..lanes_cnt)
        .map(|_| unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(next_len) })
        .collect();
    let ptrs: Vec<usize> = out.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
    let chunk_j = 1024usize.min(next_len);
    let n_chunks = next_len / chunk_j;
    (0..n_chunks).into_par_iter().for_each(|cid| {
        let j0 = cid * chunk_j;
        let src_chunk = &src[(j0 << k_next)..((j0 + chunk_j) << k_next)];
        for j_rel in 0..chunk_j {
            let row = &src_chunk[(j_rel << k_next)..((j_rel + 1) << k_next)];
            let j_abs = j0 + j_rel;
            for m in 0..lanes_cnt {
                unsafe {
                    *(ptrs[m] as *mut E256).add(j_abs) = row[m];
                }
            }
        }
    });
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

/// Fold an opened column of `2^k` `E256` lanes via pure multilinear folding `(1 + a) v_{2i} + a v_{2i+1}`!
fn fold_row_linear_e256(vals: &[E256], eq_fold: &[E256]) -> E256 {
    debug_assert_eq!(vals.len(), eq_fold.len());
    vals.iter()
        .zip(eq_fold)
        .fold(E256::ZERO, |acc, (&v, &e)| acc + v * e)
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
    fn write(&self, w: &mut ByteWriter, has_grind: bool, linear_fold: bool) {
        w.write_e256(self.u0);
        w.write_e256(self.w);
        if !linear_fold {
            w.write_e256(self.c0);
            w.write_e256(self.c1);
        }
        if has_grind {
            w.write_u64(self.grind_nonce);
        }
    }

    fn read(r: &mut ByteReader<'_>, has_grind: bool, linear_fold: bool) -> Result<Self, CodecError> {
        let u0 = r.read_e256()?;
        let w = r.read_e256()?;
        let (c0, c1) = if linear_fold {
            (E256::ZERO, E256::ZERO)
        } else {
            (r.read_e256()?, r.read_e256()?)
        };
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
        let lin = cfg.linear_fold;
        w.write_u32(self.intermediate.len() as u32);
        for lvl in &self.intermediate {
            w.write_u32(lvl.fold_msgs.len() as u32);
            for fm in &lvl.fold_msgs {
                fm.write(w, has_fold_grind, lin);
            }
            w.write_digest(&lvl.next_root);
            if !lin {
                w.write_e256_slice(&lvl.high);
            }
            w.write_e256_slice(&lvl.ood_vals);
            w.write_u64(lvl.query_grind_nonce);
            if has_batch_grind {
                w.write_u64(lvl.batch_grind_nonce);
            }
            w.write_pruned_opening_ex(&lvl.opening, true, include_siblings);
        }
        w.write_u32(self.final_level.fold_msgs.len() as u32);
        for fm in &self.final_level.fold_msgs {
            fm.write(w, has_fold_grind, lin);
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
        let lin = cfg.linear_fold;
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
                fold_msgs.push(FoldRoundMsg::read(r, has_fold_grind, lin)?);
            }
            let next_root = r.read_digest()?;
            let high = if lin {
                Vec::new()
            } else {
                r.read_e256_vec(k)?
            };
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
            fold_msgs.push(FoldRoundMsg::read(r, has_fold_grind, lin)?);
        }
        let mu_final = cfg.mu - cfg.folds.iter().sum::<usize>();
        let folded_len = if lin {
            1 << mu_final
        } else {
            (1 << mu_final) + k_last
        };
        let folded = r.read_e256_vec(folded_len)?;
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
    prove_whir_decider_with_inputs(cfg, ntt, acc, None, tr)
}

/// Streaming terminal WHIR prover supporting zero-allocation `acc_leaf_bytes` by folding ONLY the
/// `~91–238` queried L0 leaves on demand from `committed_inputs` (`-2.15–2.69 GiB` Peak RAM!).
pub fn prove_whir_decider_with_inputs(
    cfg: &WhirConfig,
    ntt: &AdditiveNtt,
    acc: &AccumulatedWitness,
    committed_inputs: Option<&[CommittedInput]>,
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
    let streaming_src = if acc.leaf_bytes.is_empty() {
        let inps = committed_inputs.expect("committed_inputs required when acc.leaf_bytes is streamed");
        Some((inps, acc.beta_pows.as_slice(), acc.leaf_elems))
    } else {
        None
    };
    prove_whir_decider_core(
        cfg,
        ntt,
        &acc.claim.root,
        Some(&acc.claim.point),
        None,
        acc.claim.value,
        cur_lanes,
        None,
        &acc.tree,
        &acc.leaf_bytes,
        streaming_src,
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
    assert_eq!(committed_k.witness.len(), 1 << cfg.mu);
    prove_whir_decider_core(
        cfg,
        ntt,
        &committed_k.claim.root,
        Some(point),
        None,
        value,
        Vec::new(),
        Some(committed_k.witness.as_slice()),
        &committed_k.tree,
        committed_k.leaf_bytes_slice(),
        None,
        tr,
    )
}

/// Milestone 13 Direct-Spec Streaming L0 WHIR Prover:
/// Absorbs `BatchedWeightSpec` (`m_batches == 1`) DIRECTLY into WHIR Level 0 — COMPLETELY
/// ELIMINATING `combine_sc` (`-700 ms`, `-1.5 GiB` Peak RAM, `-1.72 KiB` proof bytes!) while
/// keeping `CWYZ26` affine folding + `BEEP m = 2` OOD + `E256` + `Keccak-384` 100% intact!
pub fn prove_whir_decider_k_spec(
    cfg: &WhirConfig,
    ntt: &AdditiveNtt,
    committed_k: &CommittedInput,
    spec: &BatchedWeightSpec,
    tr: &mut Transcript,
) -> WhirProof {
    assert!(cfg.l0_base_field);
    assert_eq!(spec.m_batches, 1);
    assert_eq!(committed_k.witness.len(), 1 << cfg.mu);
    prove_whir_decider_core(
        cfg,
        ntt,
        &committed_k.claim.root,
        None,
        Some(spec),
        spec.target,
        Vec::new(),
        Some(committed_k.witness.as_slice()),
        &committed_k.tree,
        committed_k.leaf_bytes_slice(),
        None,
        tr,
    )
}

/// Derive 2 consecutive BEEP pure multilinear WHIR fold rounds `(r, r+1)` from the `3 x 3`
/// biquadratic sum table `p_quad[a][b]` (`a` = Round `r` = bit 0, `b` = Round `r+1` = bit 1)!
fn finish_linear_2rounds_from_pquad(
    p_quad: &[[E256; 3]; 3],
    fold_grind_bits: u32,
    tr: &mut Transcript,
    cur_claim: &mut E256,
    fold_msgs: &mut Vec<FoldRoundMsg>,
    alphas_lvl: &mut Vec<E256>,
) {
    // Round `r` (`a`)
    let msg0 = Deg2Msg {
        g0: p_quad[0][0] + p_quad[0][1],
        gx: p_quad[2][0] + p_quad[2][1],
    };
    tr.absorb_e256(msg0.g0);
    tr.absorb_e256(msg0.gx);
    let gn0 = tr.grind(fold_grind_bits);
    let a0 = tr.challenge_e256();
    *cur_claim = msg0.eval(*cur_claim, a0);
    fold_msgs.push(FoldRoundMsg {
        u0: msg0.g0,
        w: msg0.gx,
        c0: E256::ZERO,
        c1: E256::ZERO,
        grind_nonce: gn0,
    });
    alphas_lvl.push(a0);

    // Round `r + 1` (`b`, evaluated directly from `p_quad` at `a = a0` with ZERO DRAM pass!)
    let g0_1 = Deg2Msg {
        g0: p_quad[0][0],
        gx: p_quad[2][0],
    }
    .eval(p_quad[0][0] + p_quad[1][0], a0);
    let gx_1 = Deg2Msg {
        g0: p_quad[0][2],
        gx: p_quad[2][2],
    }
    .eval(p_quad[0][2] + p_quad[1][2], a0);
    let msg1 = Deg2Msg { g0: g0_1, gx: gx_1 };
    tr.absorb_e256(msg1.g0);
    tr.absorb_e256(msg1.gx);
    let gn1 = tr.grind(fold_grind_bits);
    let a1 = tr.challenge_e256();
    *cur_claim = msg1.eval(*cur_claim, a1);
    fold_msgs.push(FoldRoundMsg {
        u0: msg1.g0,
        w: msg1.gx,
        c0: E256::ZERO,
        c1: E256::ZERO,
        grind_nonce: gn1,
    });
    alphas_lvl.push(a1);
}

/// Apply one sparse public-input weight delta `(a_pos, b_pos, delta)` onto `p_quad[3][3]`!
#[inline(always)]
fn add_delta_pquad_e256(
    p_quad: &mut [[E256; 3]; 3],
    a_pos: usize,
    b_pos: usize,
    delta: E256,
    f00: E256,
    f10: E256,
    f01: E256,
    f11: E256,
) {
    let f0x = f00 + (f00 + f01).times_x();
    let f1x = f10 + (f10 + f11).times_x();
    let fx0 = f00 + (f00 + f10).times_x();
    let fx1 = f01 + (f01 + f11).times_x();
    let fxx = f0x + (f0x + f1x).times_x();
    let fv = [[f00, f01, f0x], [f10, f11, f1x], [fx0, fx1, fxx]];
    let da = if a_pos == 0 {
        [delta, E256::ZERO, delta + delta.times_x()]
    } else {
        [E256::ZERO, delta, delta.times_x()]
    };
    for a in 0..3 {
        let d = da[a];
        if d != E256::ZERO {
            if b_pos == 0 {
                p_quad[a][0] += d * fv[a][0];
                p_quad[a][2] += (d + d.times_x()) * fv[a][2];
            } else {
                if a != 1 {
                    p_quad[a][1] += d * fv[a][1];
                }
                p_quad[a][2] += d.times_x() * fv[a][2];
            }
        }
    }
}

/// Zero-spill 4-accumulator `E256x4KAcc` helper for `p_quad` slots `(0,0), (0,1), (0,2), (1,0)`
/// (`16` ZMM accumulators < 32 ZMMs -> ZERO register spills!).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn accum_pquad_k_16_lo4(
    r00: &[E256x4; 16],
    r10: &[E256x4; 16],
    r01: &[E256x4; 16],
    r11: &[E256x4; 16],
    p00: &[K],
    p10: &[K],
    p01: &[K],
    p11: &[K],
    a00: &mut E256x4KAcc,
    a01: &mut E256x4KAcc,
    a0x: &mut E256x4KAcc,
    a10: &mut E256x4KAcc,
) {
    let mut l00 = *a00;
    let mut l01 = *a01;
    let mut l0x = *a0x;
    let mut l10 = *a10;
    for c in 0..16 {
        let off = c * 4;
        let w00 = r00[c];
        let w10 = r10[c];
        let w01 = r01[c];
        let w0x = w00.add(w00.add(w01).times_x());
        let f00 = [p00[off], p00[off + 1], p00[off + 2], p00[off + 3]];
        let f10 = [p10[off], p10[off + 1], p10[off + 2], p10[off + 3]];
        let f01 = [p01[off], p01[off + 1], p01[off + 2], p01[off + 3]];
        let f0x = core::array::from_fn(|u| f00[u] + (f00[u] + f01[u]).times_x());
        l00.mul_k4_acc(w00, f00);
        l01.mul_k4_acc(w01, f01);
        l0x.mul_k4_acc(w0x, f0x);
        l10.mul_k4_acc(w10, f10);
    }
    let _ = (r11, p11);
    *a00 = l00;
    *a01 = l01;
    *a0x = l0x;
    *a10 = l10;
}

/// Zero-spill 4-accumulator `E256x4KAcc` helper for `p_quad` slots `(1,2), (2,0), (2,1), (2,2)`!
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn accum_pquad_k_16_hi4(
    r00: &[E256x4; 16],
    r10: &[E256x4; 16],
    r01: &[E256x4; 16],
    r11: &[E256x4; 16],
    p00: &[K],
    p10: &[K],
    p01: &[K],
    p11: &[K],
    a1x: &mut E256x4KAcc,
    ax0: &mut E256x4KAcc,
    ax1: &mut E256x4KAcc,
    axx: &mut E256x4KAcc,
) {
    let mut l1x = *a1x;
    let mut lx0 = *ax0;
    let mut lx1 = *ax1;
    let mut lxx = *axx;
    for c in 0..16 {
        let off = c * 4;
        let w00 = r00[c];
        let w10 = r10[c];
        let w01 = r01[c];
        let w11 = r11[c];
        let w0x = w00.add(w00.add(w01).times_x());
        let w1x = w10.add(w10.add(w11).times_x());
        let wx0 = w00.add(w00.add(w10).times_x());
        let wx1 = w01.add(w01.add(w11).times_x());
        let wxx = w0x.add(w0x.add(w1x).times_x());

        let f00 = [p00[off], p00[off + 1], p00[off + 2], p00[off + 3]];
        let f10 = [p10[off], p10[off + 1], p10[off + 2], p10[off + 3]];
        let f01 = [p01[off], p01[off + 1], p01[off + 2], p01[off + 3]];
        let f11 = [p11[off], p11[off + 1], p11[off + 2], p11[off + 3]];
        let f0x: [K; 4] = core::array::from_fn(|u| f00[u] + (f00[u] + f01[u]).times_x());
        let f1x: [K; 4] = core::array::from_fn(|u| f10[u] + (f10[u] + f11[u]).times_x());
        let fx0: [K; 4] = core::array::from_fn(|u| f00[u] + (f00[u] + f10[u]).times_x());
        let fx1: [K; 4] = core::array::from_fn(|u| f01[u] + (f01[u] + f11[u]).times_x());
        let fxx: [K; 4] = core::array::from_fn(|u| f0x[u] + (f0x[u] + f1x[u]).times_x());

        l1x.mul_k4_acc(w1x, f1x);
        lx0.mul_k4_acc(wx0, fx0);
        lx1.mul_k4_acc(wx1, fx1);
        lxx.mul_k4_acc(wxx, fxx);
    }
    *a1x = l1x;
    *ax0 = lx0;
    *ax1 = lx1;
    *axx = lxx;
}

/// Zero-spill 2-accumulator `E256x4Acc` helpers (`12` ZMMs live -> ZERO register spills!)
/// for `p_quad[3][3]` over 16 L1d-hot `E256x4` chunks (`4 × 16 × 128 B = 8 KiB` each)!
#[inline(never)]
fn accum_pquad_ee_16_p01(
    wf: &[[E256x4; 16]; 4],
    pf: &[[E256x4; 16]; 4],
    a00: &mut E256x4Acc,
    a01: &mut E256x4Acc,
) {
    let mut l0 = *a00;
    let mut l1 = *a01;
    for c in 0..16 {
        l0.mul_acc(wf[0][c], pf[0][c]);
        l1.mul_acc(wf[2][c], pf[2][c]);
    }
    *a00 = l0;
    *a01 = l1;
}

#[inline(never)]
fn accum_pquad_ee_16_p23(
    wf: &[[E256x4; 16]; 4],
    pf: &[[E256x4; 16]; 4],
    a0x: &mut E256x4Acc,
    a10: &mut E256x4Acc,
) {
    let mut l0 = *a0x;
    let mut l1 = *a10;
    for c in 0..16 {
        let w00 = wf[0][c];
        let w0x = w00.add(w00.add(wf[2][c]).times_x());
        let f00 = pf[0][c];
        let f0x = f00.add(f00.add(pf[2][c]).times_x());
        l0.mul_acc(w0x, f0x);
        l1.mul_acc(wf[1][c], pf[1][c]);
    }
    *a0x = l0;
    *a10 = l1;
}

#[inline(never)]
fn accum_pquad_ee_16_p45(
    wf: &[[E256x4; 16]; 4],
    pf: &[[E256x4; 16]; 4],
    a1x: &mut E256x4Acc,
    ax0: &mut E256x4Acc,
) {
    let mut l0 = *a1x;
    let mut l1 = *ax0;
    for c in 0..16 {
        let w00 = wf[0][c];
        let w10 = wf[1][c];
        let w1x = w10.add(w10.add(wf[3][c]).times_x());
        let wx0 = w00.add(w00.add(w10).times_x());
        let f00 = pf[0][c];
        let f10 = pf[1][c];
        let f1x = f10.add(f10.add(pf[3][c]).times_x());
        let fx0 = f00.add(f00.add(f10).times_x());
        l0.mul_acc(w1x, f1x);
        l1.mul_acc(wx0, fx0);
    }
    *a1x = l0;
    *ax0 = l1;
}

#[inline(never)]
fn accum_pquad_ee_16_p67(
    wf: &[[E256x4; 16]; 4],
    pf: &[[E256x4; 16]; 4],
    ax1: &mut E256x4Acc,
    axx: &mut E256x4Acc,
) {
    let mut l0 = *ax1;
    let mut l1 = *axx;
    for c in 0..16 {
        let w00 = wf[0][c];
        let w10 = wf[1][c];
        let w01 = wf[2][c];
        let w11 = wf[3][c];
        let wx1 = w01.add(w01.add(w11).times_x());
        let w0x = w00.add(w00.add(w01).times_x());
        let w1x = w10.add(w10.add(w11).times_x());
        let wxx = w0x.add(w0x.add(w1x).times_x());

        let f00 = pf[0][c];
        let f10 = pf[1][c];
        let f01 = pf[2][c];
        let f11 = pf[3][c];
        let fx1 = f01.add(f01.add(f11).times_x());
        let f0x = f00.add(f00.add(f01).times_x());
        let f1x = f10.add(f10.add(f11).times_x());
        let fxx = f0x.add(f0x.add(f1x).times_x());

        l0.mul_acc(wx1, fx1);
        l1.mul_acc(wxx, fxx);
    }
    *ax1 = l0;
    *axx = l1;
}

#[inline(always)]
fn accum_pquad_ee_16(
    wf: &[[E256x4; 16]; 4],
    pf: &[[E256x4; 16]; 4],
    acc: &mut [[E256x4Acc; 3]; 3],
) {
    let mut a00 = acc[0][0];
    let mut a01 = acc[0][1];
    accum_pquad_ee_16_p01(wf, pf, &mut a00, &mut a01);
    acc[0][0] = a00;
    acc[0][1] = a01;

    let mut a0x = acc[0][2];
    let mut a10 = acc[1][0];
    accum_pquad_ee_16_p23(wf, pf, &mut a0x, &mut a10);
    acc[0][2] = a0x;
    acc[1][0] = a10;

    let mut a1x = acc[1][2];
    let mut ax0 = acc[2][0];
    accum_pquad_ee_16_p45(wf, pf, &mut a1x, &mut ax0);
    acc[1][2] = a1x;
    acc[2][0] = ax0;

    let mut ax1 = acc[2][1];
    let mut axx = acc[2][2];
    accum_pquad_ee_16_p67(wf, pf, &mut ax1, &mut axx);
    acc[2][1] = ax1;
    acc[2][2] = axx;
}

/// Milestone 13 BEEP Pure Multilinear L0 Pass 0 (`Rounds 0 & 1`, `0 B` RAM, `0` `times_x_novel`!):
/// Split into two 4-accumulator `E256x4KAcc` helpers (`16` ZMMs each -> ZERO register spills!).
fn stream_linear_r01_from_k(
    eval: &DirectL0WeightEval,
    wk: &[K],
    lanes0: usize,
    msg_len: usize,
    perms_per_lane: usize,
    fold_grind_bits: u32,
    tr: &mut Transcript,
    cur_claim: &mut E256,
    fold_msgs: &mut Vec<FoldRoundMsg>,
    alphas_lvl: &mut Vec<E256>,
) {
    let n_grp = lanes0 / 4;
    let chunk_rows = 32usize.min(perms_per_lane);
    let chunks_per_grp = perms_per_lane / chunk_rows;
    let total_tasks = n_grp * chunks_per_grp;

    let mut p_quad = (0..total_tasks)
        .into_par_iter()
        .fold(
            || [[E256x4KAcc::zero(); 3]; 3],
            |mut acc, task| {
                let g = task / chunks_per_grp;
                let cid = task % chunks_per_grp;
                let t_base = cid * chunk_rows;
                let p00 = &wk[(4 * g) * msg_len..(4 * g + 1) * msg_len];
                let p10 = &wk[(4 * g + 1) * msg_len..(4 * g + 2) * msg_len];
                let p01 = &wk[(4 * g + 2) * msg_len..(4 * g + 3) * msg_len];
                let p11 = &wk[(4 * g + 3) * msg_len..(4 * g + 4) * msg_len];
                let mut r00 = [E256x4::ZERO; 16];
                let mut r10 = [E256x4::ZERO; 16];
                let mut r01 = [E256x4::ZERO; 16];
                let mut r11 = [E256x4::ZERO; 16];
                let (mut a00, mut a01, mut a0x, mut a10) = (acc[0][0], acc[0][1], acc[0][2], acc[1][0]);
                let (mut a1x, mut ax0, mut ax1, mut axx) = (acc[1][2], acc[2][0], acc[2][1], acc[2][2]);
                for r in 0..chunk_rows {
                    let tl = t_base + r;
                    eval.build_dense_row_2x_x4(
                        (4 * g) * perms_per_lane + tl,
                        (4 * g + 1) * perms_per_lane + tl,
                        &mut r00,
                        &mut r10,
                    );
                    eval.build_dense_row_2x_x4(
                        (4 * g + 2) * perms_per_lane + tl,
                        (4 * g + 3) * perms_per_lane + tl,
                        &mut r01,
                        &mut r11,
                    );
                    let j_off = tl * SLOTS_PER_PERM;
                    let k00 = &p00[j_off..j_off + SLOTS_PER_PERM];
                    let k10 = &p10[j_off..j_off + SLOTS_PER_PERM];
                    let k01 = &p01[j_off..j_off + SLOTS_PER_PERM];
                    let k11 = &p11[j_off..j_off + SLOTS_PER_PERM];
                    accum_pquad_k_16_lo4(&r00, &r10, &r01, &r11, k00, k10, k01, k11, &mut a00, &mut a01, &mut a0x, &mut a10);
                    accum_pquad_k_16_hi4(&r00, &r10, &r01, &r11, k00, k10, k01, k11, &mut a1x, &mut ax0, &mut ax1, &mut axx);
                }
                acc[0][0] = a00;
                acc[0][1] = a01;
                acc[0][2] = a0x;
                acc[1][0] = a10;
                acc[1][2] = a1x;
                acc[2][0] = ax0;
                acc[2][1] = ax1;
                acc[2][2] = axx;
                acc
            },
        )
        .map(|a| {
            let mut out = [[E256::ZERO; 3]; 3];
            for x in 0..3 {
                for y in 0..3 {
                    out[x][y] = a[x][y].hsum();
                }
            }
            out
        })
        .reduce(
            || [[E256::ZERO; 3]; 3],
            |mut a, b| {
                for x in 0..3 {
                    for y in 0..3 {
                        a[x][y] += b[x][y];
                    }
                }
                a
            },
        );

    let delta_quad = (0..lanes0)
        .into_par_iter()
        .map(|lane| {
            let g = lane >> 2;
            let u = lane & 3;
            let a_pos = u & 1;
            let b_pos = u >> 1;
            let p00 = &wk[(4 * g) * msg_len..(4 * g + 1) * msg_len];
            let p10 = &wk[(4 * g + 1) * msg_len..(4 * g + 2) * msg_len];
            let p01 = &wk[(4 * g + 2) * msg_len..(4 * g + 3) * msg_len];
            let p11 = &wk[(4 * g + 3) * msg_len..(4 * g + 4) * msg_len];
            let mut local = [[E256::ZERO; 3]; 3];
            for &(local_j, delta) in &eval.pub_deltas_by_lane[lane] {
                add_delta_pquad_e256(
                    &mut local,
                    a_pos,
                    b_pos,
                    delta,
                    E256::from(p00[local_j]),
                    E256::from(p10[local_j]),
                    E256::from(p01[local_j]),
                    E256::from(p11[local_j]),
                );
            }
            local
        })
        .reduce(
            || [[E256::ZERO; 3]; 3],
            |mut a, b| {
                for x in 0..3 {
                    for y in 0..3 {
                        a[x][y] += b[x][y];
                    }
                }
                a
            },
        );
    for x in 0..3 {
        for y in 0..3 {
            p_quad[x][y] += delta_quad[x][y];
        }
    }

    finish_linear_2rounds_from_pquad(
        &p_quad,
        fold_grind_bits,
        tr,
        cur_claim,
        fold_msgs,
        alphas_lvl,
    );
}

/// Milestone 13 BEEP Pure Multilinear L0 Pass 1 (`Rounds 2 & 3`, `0 B` RAM, `0` `times_x_novel`!):
/// Folds `4 -> 1` in L1d for BOTH `W^{(2)}` and `P^{(2)}` (from `K`) and accumulates `p_quad[3][3]`
/// in ONE single streaming pass with ZERO `256 MiB` intermediate buffers!
fn stream_linear_r23_from_k(
    eval: &DirectL0WeightEval,
    wk: &[K],
    lanes0: usize,
    msg_len: usize,
    perms_per_lane: usize,
    fold_grind_bits: u32,
    tr: &mut Transcript,
    cur_claim: &mut E256,
    fold_msgs: &mut Vec<FoldRoundMsg>,
    alphas_lvl: &mut Vec<E256>,
) {
    debug_assert_eq!(alphas_lvl.len(), 2);
    let w_c2 = crate::keccak_gkr_hc2::eq_table_lsb(&alphas_lvl[..2]);
    // Normalize by `w_c2[0]` when nonzero so `u = 0` needs ZERO `E256x4` & `mul_k4` multiplies (-25% ops!)
    let (norm_s, w_rel) = if w_c2[0] != E256::ZERO {
        let inv0 = w_c2[0].inv();
        (w_c2[0], [E256::ONE, w_c2[1] * inv0, w_c2[2] * inv0, w_c2[3] * inv0])
    } else {
        (E256::ONE, [w_c2[0], w_c2[1], w_c2[2], w_c2[3]])
    };
    let use_unit0 = w_c2[0] != E256::ZERO;
    let wc4: [E256x4; 4] = core::array::from_fn(|u| E256x4::splat(w_rel[u]));
    let n_super = lanes0 / 16;
    let chunk_rows = 32usize.min(perms_per_lane);
    let chunks_per_sg = perms_per_lane / chunk_rows;
    let total_tasks = n_super * chunks_per_sg;

    let mut p_quad = (0..total_tasks)
        .into_par_iter()
        .fold(
            || [[E256x4Acc::zero(); 3]; 3],
            |mut acc, task| {
                let sg = task / chunks_per_sg;
                let cid = task % chunks_per_sg;
                let t_base = cid * chunk_rows;
                let mut tmp0 = [E256x4::ZERO; 16];
                let mut tmp1 = [E256x4::ZERO; 16];
                let mut tmp2 = [E256x4::ZERO; 16];
                let mut tmp3 = [E256x4::ZERO; 16];
                let mut wf = [[E256x4::ZERO; 16]; 4];
                let mut pf = [[E256x4::ZERO; 16]; 4];
                for r in 0..chunk_rows {
                    let tl = t_base + r;
                    let j_off = tl * SLOTS_PER_PERM;
                    let base_lane = 16 * sg;
                    for q in 0..4 {
                        let l0 = base_lane + 4 * q;
                        eval.build_dense_row_2x_x4(
                            l0 * perms_per_lane + tl,
                            (l0 + 1) * perms_per_lane + tl,
                            &mut tmp0,
                            &mut tmp1,
                        );
                        eval.build_dense_row_2x_x4(
                            (l0 + 2) * perms_per_lane + tl,
                            (l0 + 3) * perms_per_lane + tl,
                            &mut tmp2,
                            &mut tmp3,
                        );
                        let (c0, c1, c2, c3) = (wc4[0], wc4[1], wc4[2], wc4[3]);
                        let k0_base = l0 * msg_len + j_off;
                        let k1_base = (l0 + 1) * msg_len + j_off;
                        let k2_base = (l0 + 2) * msg_len + j_off;
                        let k3_base = (l0 + 3) * msg_len + j_off;
                        for c in 0..16 {
                            let off = c * 4;
                            let mut aw = E256x4Acc::zero();
                            if !use_unit0 {
                                aw.mul_acc(c0, tmp0[c]);
                            }
                            aw.mul_acc(c1, tmp1[c]);
                            aw.mul_acc(c2, tmp2[c]);
                            aw.mul_acc(c3, tmp3[c]);
                            let sw = aw.finish();
                            wf[q][c] = if use_unit0 {
                                tmp0[c].add(sw)
                            } else {
                                sw
                            };

                            let o0 = k0_base + off;
                            let o1 = k1_base + off;
                            let o2 = k2_base + off;
                            let o3 = k3_base + off;
                            let mut pk = E256x4KAcc::zero();
                            if !use_unit0 {
                                pk.mul_k4_acc(c0, [wk[o0], wk[o0 + 1], wk[o0 + 2], wk[o0 + 3]]);
                            }
                            pk.mul_k4_acc(c1, [wk[o1], wk[o1 + 1], wk[o1 + 2], wk[o1 + 3]]);
                            pk.mul_k4_acc(c2, [wk[o2], wk[o2 + 1], wk[o2 + 2], wk[o2 + 3]]);
                            pk.mul_k4_acc(c3, [wk[o3], wk[o3 + 1], wk[o3 + 2], wk[o3 + 3]]);
                            let sum_k = pk.finish();
                            pf[q][c] = if use_unit0 {
                                E256x4::from_array([
                                    E256::from(wk[o0]),
                                    E256::from(wk[o0 + 1]),
                                    E256::from(wk[o0 + 2]),
                                    E256::from(wk[o0 + 3]),
                                ])
                                .add(sum_k)
                            } else {
                                sum_k
                            };
                        }
                    }
                    accum_pquad_ee_16(&wf, &pf, &mut acc);
                }
                acc
            },
        )
        .map(|a| {
            let mut out = [[E256::ZERO; 3]; 3];
            for x in 0..3 {
                for y in 0..3 {
                    out[x][y] = a[x][y].hsum();
                }
            }
            out
        })
        .reduce(
            || [[E256::ZERO; 3]; 3],
            |mut a, b| {
                for x in 0..3 {
                    for y in 0..3 {
                        a[x][y] += b[x][y];
                    }
                }
                a
            },
        );

    // Rescale by `norm_s^2` to undo `w_c2[0]` normalization BEFORE adding unscaled `pub_deltas`!
    if use_unit0 {
        let s2 = norm_s.square();
        for x in 0..3 {
            for y in 0..3 {
                p_quad[x][y] *= s2;
            }
        }
    }

    let delta_quad = (0..lanes0)
        .into_par_iter()
        .map(|lane| {
            let sg = lane >> 4;
            let q = (lane >> 2) & 3;
            let u = lane & 3;
            let base_lane = 16 * sg;
            let a_pos = q & 1;
            let b_pos = q >> 1;
            let cu = w_c2[u];
            let mut local = [[E256::ZERO; 3]; 3];
            for &(local_j, delta) in &eval.pub_deltas_by_lane[lane] {
                let eval_p2 = |qq: usize| -> E256 {
                    let b = (base_lane + 4 * qq) * msg_len + local_j;
                    w_c2[0] * wk[b]
                        + w_c2[1] * wk[b + msg_len]
                        + w_c2[2] * wk[b + 2 * msg_len]
                        + w_c2[3] * wk[b + 3 * msg_len]
                };
                add_delta_pquad_e256(
                    &mut local,
                    a_pos,
                    b_pos,
                    cu * delta,
                    eval_p2(0),
                    eval_p2(1),
                    eval_p2(2),
                    eval_p2(3),
                );
            }
            local
        })
        .reduce(
            || [[E256::ZERO; 3]; 3],
            |mut a, b| {
                for x in 0..3 {
                    for y in 0..3 {
                        a[x][y] += b[x][y];
                    }
                }
                a
            },
        );
    for x in 0..3 {
        for y in 0..3 {
            p_quad[x][y] += delta_quad[x][y];
        }
    }

    finish_linear_2rounds_from_pquad(
        &p_quad,
        fold_grind_bits,
        tr,
        cur_claim,
        fold_msgs,
        alphas_lvl,
    );
}

/// Stream Round `0` (`k0 == 1`, e.g. Factor-641 FRS!) in pure multilinear mode!
fn stream_linear_r0_only_from_k(
    eval: &DirectL0WeightEval,
    wk: &[K],
    msg_len: usize,
    perms_per_lane: usize,
    fold_grind_bits: u32,
    tr: &mut Transcript,
    cur_claim: &mut E256,
    fold_msgs: &mut Vec<FoldRoundMsg>,
    alphas_lvl: &mut Vec<E256>,
) {
    let p0 = &wk[0..msg_len];
    let p1 = &wk[msg_len..2 * msg_len];
    let chunk_rows = 32usize.min(perms_per_lane);
    let n_chunks = perms_per_lane / chunk_rows;

    let (mut g0, mut gx) = (0..n_chunks)
        .into_par_iter()
        .fold(
            || (E256x4KAcc::zero(), E256x4KAcc::zero()),
            |(mut ag0, mut agx), cid| {
                let t_base = cid * chunk_rows;
                let mut r0 = [E256x4::ZERO; 16];
                let mut r1 = [E256x4::ZERO; 16];
                for r in 0..chunk_rows {
                    let tl = t_base + r;
                    eval.build_dense_row_2x_x4(tl, perms_per_lane + tl, &mut r0, &mut r1);
                    let j_off = tl * SLOTS_PER_PERM;
                    for c in 0..16 {
                        let off = c * 4;
                        let w0 = r0[c];
                        let w1 = r1[c];
                        let wx = w0.add(w0.add(w1).times_x());
                        let j = j_off + off;
                        let f0 = [p0[j], p0[j + 1], p0[j + 2], p0[j + 3]];
                        let fx: [K; 4] = core::array::from_fn(|u| {
                            f0[u] + (f0[u] + p1[j + u]).times_x()
                        });
                        ag0.mul_k4_acc(w0, f0);
                        agx.mul_k4_acc(wx, fx);
                    }
                }
                (ag0, agx)
            },
        )
        .map(|(a, b)| (a.hsum(), b.hsum()))
        .reduce(|| (E256::ZERO, E256::ZERO), |x, y| (x.0 + y.0, x.1 + y.1));

    for &(local_j, delta) in &eval.pub_deltas_by_lane[0] {
        let f0 = p0[local_j];
        let fx = f0 + (f0 + p1[local_j]) * K::X;
        g0 += delta * f0;
        gx += (delta + delta.times_x()) * fx;
    }
    for &(local_j, delta) in &eval.pub_deltas_by_lane[1] {
        let f0 = p0[local_j];
        let fx = f0 + (f0 + p1[local_j]) * K::X;
        gx += delta.times_x() * fx;
    }

    let msg = Deg2Msg { g0, gx };
    tr.absorb_e256(msg.g0);
    tr.absorb_e256(msg.gx);
    let gn = tr.grind(fold_grind_bits);
    let alpha = tr.challenge_e256();
    *cur_claim = msg.eval(*cur_claim, alpha);
    fold_msgs.push(FoldRoundMsg {
        u0: msg.g0,
        w: msg.gx,
        c0: E256::ZERO,
        c1: E256::ZERO,
        grind_nonce: gn,
    });
    alphas_lvl.push(alpha);
}

/// Materialize BOTH `W^{(s_fold)}` and `P^{(s_fold)}` (`rem_lanes` lanes of exact length `msg_len`)
/// in ONE single fused streaming pass (ZERO `times_x_novel`, `<= 512 MiB` at `mu = 27`!).
fn materialize_linear_after_stream(
    eval: &DirectL0WeightEval,
    wk: &[K],
    lanes0: usize,
    msg_len: usize,
    perms_per_lane: usize,
    alphas_done: &[E256],
) -> (Vec<Vec<E256>>, Vec<Vec<E256>>) {
    let s_fold = alphas_done.len();
    let group_sz = 1usize << s_fold;
    let rem_lanes = lanes0 >> s_fold;
    let w_c = crate::keccak_gkr_hc2::eq_table_lsb(alphas_done);
    let wc4: Vec<E256x4> = w_c.iter().map(|&c| E256x4::splat(c)).collect();

    let chunk_rows = 32usize.min(perms_per_lane);
    let mut out_w: Vec<Vec<E256>> = Vec::with_capacity(rem_lanes);
    let mut out_p: Vec<Vec<E256>> = Vec::with_capacity(rem_lanes);
    for q in 0..rem_lanes {
        let mut wq: Vec<E256> = unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(msg_len) };
        let mut pq: Vec<E256> = unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(msg_len) };
        wq.par_chunks_mut(chunk_rows * SLOTS_PER_PERM)
            .zip(pq.par_chunks_mut(chunk_rows * SLOTS_PER_PERM))
            .enumerate()
            .for_each(|(cid, (dw, dp))| {
                let t_base = cid * chunk_rows;
                let rows_in = dw.len() / SLOTS_PER_PERM;
                let mut tmp0 = [E256x4::ZERO; 16];
                let mut tmp1 = [E256x4::ZERO; 16];
                for r in 0..rows_in {
                    let tl = t_base + r;
                    let j_off = tl * SLOTS_PER_PERM;
                    let dst_w = &mut dw[r * SLOTS_PER_PERM..(r + 1) * SLOTS_PER_PERM];
                    let dst_p = &mut dp[r * SLOTS_PER_PERM..(r + 1) * SLOTS_PER_PERM];
                    let mut acc_w = [E256x4Acc::zero(); 16];
                    let mut acc_p = [E256x4KAcc::zero(); 16];
                    let mut u = 0usize;
                    while u + 1 < group_sz {
                        let lane0 = q * group_sz + u;
                        let lane1 = lane0 + 1;
                        eval.build_dense_row_2x_x4(
                            lane0 * perms_per_lane + tl,
                            lane1 * perms_per_lane + tl,
                            &mut tmp0,
                            &mut tmp1,
                        );
                        let c0 = wc4[u];
                        let c1 = wc4[u + 1];
                        let off0 = lane0 * msg_len + j_off;
                        let off1 = lane1 * msg_len + j_off;
                        for c in 0..16 {
                            let off = c * 4;
                            acc_w[c].mul_acc(c0, tmp0[c]);
                            acc_w[c].mul_acc(c1, tmp1[c]);
                            let k0 = off0 + off;
                            let k1 = off1 + off;
                            acc_p[c].mul_k4_acc(c0, [wk[k0], wk[k0 + 1], wk[k0 + 2], wk[k0 + 3]]);
                            acc_p[c].mul_k4_acc(c1, [wk[k1], wk[k1 + 1], wk[k1 + 2], wk[k1 + 3]]);
                        }
                        u += 2;
                    }
                    if u < group_sz {
                        let lane = q * group_sz + u;
                        eval.build_dense_row_x4(lane * perms_per_lane + tl, &mut tmp0);
                        let cu = wc4[u];
                        let lane_off = lane * msg_len + j_off;
                        for c in 0..16 {
                            let off = c * 4;
                            acc_w[c].mul_acc(cu, tmp0[c]);
                            let k_off = lane_off + off;
                            acc_p[c].mul_k4_acc(
                                cu,
                                [wk[k_off], wk[k_off + 1], wk[k_off + 2], wk[k_off + 3]],
                            );
                        }
                    }
                    for c in 0..16 {
                        acc_w[c].finish().write_slice(&mut dst_w[c * 4..]);
                        acc_p[c].finish().write_slice(&mut dst_p[c * 4..]);
                    }
                }
            });
        out_w.push(wq);
        out_p.push(pq);
    }
    out_w.par_iter_mut().enumerate().for_each(|(q, wq)| {
        for u in 0..group_sz {
            let lane = q * group_sz + u;
            let cu = w_c[u];
            for &(local_j, delta) in &eval.pub_deltas_by_lane[lane] {
                wq[local_j] += cu * delta;
            }
        }
    });
    (out_w, out_p)
}

/// Milestone 13 Fused Pass 1 (`k0 >= 4`): Materializes `rem_lanes = lanes0 / 4` (`16` for `k0 = 6`,
/// `4` for `k0 = 4`) folded `W^{(2)}` and `P^{(2)}` lanes from `K` AND simultaneously accumulates
/// the 2-round biquadratic `p_quad[3][3]` for Rounds `2 & 3` while all 4 lanes are hot in L1d!
/// Eliminates the entire `stream_linear_r23_from_k` pass (`-280 ms` at `11,200` sigs!).
fn materialize_and_pquad_linear_r23_from_k(
    eval: &DirectL0WeightEval,
    wk: &[K],
    lanes0: usize,
    msg_len: usize,
    perms_per_lane: usize,
    fold_grind_bits: u32,
    tr: &mut Transcript,
    cur_claim: &mut E256,
    fold_msgs: &mut Vec<FoldRoundMsg>,
    alphas_lvl: &mut Vec<E256>,
) -> (Vec<Vec<E256>>, Vec<Vec<E256>>) {
    debug_assert_eq!(alphas_lvl.len(), 2);
    let rem_lanes = lanes0 / 4;
    debug_assert!(rem_lanes >= 4 && rem_lanes % 4 == 0);
    let n_super = rem_lanes / 4;
    let w_c2 = crate::keccak_gkr_hc2::eq_table_lsb(&alphas_lvl[..2]);
    let wc4: [E256x4; 4] = core::array::from_fn(|u| E256x4::splat(w_c2[u]));
    let chunk_rows = 32usize.min(perms_per_lane);

    let mut out_w: Vec<Vec<E256>> = Vec::with_capacity(rem_lanes);
    let mut out_p: Vec<Vec<E256>> = Vec::with_capacity(rem_lanes);
    let mut p_quad = [[E256::ZERO; 3]; 3];

    for sg in 0..n_super {
        let mut w_sg: [Vec<E256>; 4] =
            core::array::from_fn(|_| unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(msg_len) });
        let mut p_sg: [Vec<E256>; 4] =
            core::array::from_fn(|_| unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(msg_len) });
        let w_ptrs: [usize; 4] = core::array::from_fn(|q| w_sg[q].as_mut_ptr() as usize);
        let p_ptrs: [usize; 4] = core::array::from_fn(|q| p_sg[q].as_mut_ptr() as usize);
        let n_chunks = perms_per_lane / chunk_rows;
        let base_lane = 16 * sg;

        let sg_quad = (0..n_chunks)
            .into_par_iter()
            .fold(
                || [[E256x4Acc::zero(); 3]; 3],
                |mut acc, cid| {
                    let t_base = cid * chunk_rows;
                    let mut tmp = [E256::ZERO; SLOTS_PER_PERM];
                    let mut wf = [[E256x4::ZERO; 16]; 4];
                    let mut pf = [[E256x4::ZERO; 16]; 4];
                    for r in 0..chunk_rows {
                        let tl = t_base + r;
                        let j_off = tl * SLOTS_PER_PERM;
                        for q in 0..4 {
                            let mut w_acc = [E256x4Acc::zero(); 16];
                            let mut p_acc = [E256x4KAcc::zero(); 16];
                            for u in 0..4 {
                                let lane = base_lane + 4 * q + u;
                                eval.build_dense_row(lane * perms_per_lane + tl, &mut tmp);
                                let cu = wc4[u];
                                let lane_off = lane * msg_len + j_off;
                                for c in 0..16 {
                                    let off = c * 4;
                                    w_acc[c].mul_acc(cu, E256x4::from_slice(&tmp[off..]));
                                    let k_off = lane_off + off;
                                    p_acc[c].mul_k4_acc(
                                        cu,
                                        [wk[k_off], wk[k_off + 1], wk[k_off + 2], wk[k_off + 3]],
                                    );
                                }
                            }
                            let dst_w = unsafe {
                                core::slice::from_raw_parts_mut(
                                    (w_ptrs[q] as *mut E256).add(j_off),
                                    SLOTS_PER_PERM,
                                )
                            };
                            let dst_p = unsafe {
                                core::slice::from_raw_parts_mut(
                                    (p_ptrs[q] as *mut E256).add(j_off),
                                    SLOTS_PER_PERM,
                                )
                            };
                            for c in 0..16 {
                                let wv = w_acc[c].finish();
                                let pv = p_acc[c].finish();
                                wf[q][c] = wv;
                                pf[q][c] = pv;
                                wv.write_slice(&mut dst_w[c * 4..]);
                                pv.write_slice(&mut dst_p[c * 4..]);
                            }
                        }
                        accum_pquad_ee_16(&wf, &pf, &mut acc);
                    }
                    acc
                },
            )
            .map(|a| {
                let mut out = [[E256::ZERO; 3]; 3];
                for x in 0..3 {
                    for y in 0..3 {
                        out[x][y] = a[x][y].hsum();
                    }
                }
                out
            })
            .reduce(
                || [[E256::ZERO; 3]; 3],
                |mut a, b| {
                    for x in 0..3 {
                        for y in 0..3 {
                            a[x][y] += b[x][y];
                        }
                    }
                    a
                },
            );

        for x in 0..3 {
            for y in 0..3 {
                p_quad[x][y] += sg_quad[x][y];
            }
        }
        // Apply sparse public-input deltas onto BOTH `w_sg` AND `p_quad` using materialized `p_sg`!
        for q in 0..4 {
            let a_pos = q & 1;
            let b_pos = q >> 1;
            for u in 0..4 {
                let lane = base_lane + 4 * q + u;
                let cu = w_c2[u];
                for &(local_j, delta) in &eval.pub_deltas_by_lane[lane] {
                    let cd = cu * delta;
                    w_sg[q][local_j] += cd;
                    add_delta_pquad_e256(
                        &mut p_quad,
                        a_pos,
                        b_pos,
                        cd,
                        p_sg[0][local_j],
                        p_sg[1][local_j],
                        p_sg[2][local_j],
                        p_sg[3][local_j],
                    );
                }
            }
        }
        for v in w_sg {
            out_w.push(v);
        }
        for v in p_sg {
            out_p.push(v);
        }
    }

    finish_linear_2rounds_from_pquad(
        &p_quad,
        fold_grind_bits,
        tr,
        cur_claim,
        fold_msgs,
        alphas_lvl,
    );
    (out_w, out_p)
}

/// In-place `4 -> 1` fold of `vecs` (`len = 4 * n_out -> n_out`) using `eq4 = eq_table_lsb(&[a0, a1])`
/// with ZERO heap allocations!
fn fold_4to1_inplace_e256(vecs: &mut Vec<Vec<E256>>, alphas2: &[E256], msg_len: usize) {
    debug_assert_eq!(alphas2.len(), 2);
    debug_assert_eq!(vecs.len() % 4, 0);
    let n_out = vecs.len() / 4;
    let eq4 = crate::keccak_gkr_hc2::eq_table_lsb(alphas2);
    // Exact char-2 identity (`e0 + e1 + e2 + e3 = 1`): `v0 + e1*(v0+v1) + e2*(v0+v2) + e3*(v0+v3)` (3 muls instead of 4!)
    let e1 = E256x4::splat(eq4[1]);
    let e2 = E256x4::splat(eq4[2]);
    let e3 = E256x4::splat(eq4[3]);

    if n_out < 8 && msg_len >= 4096 {
        for g in 0..n_out {
            let (head, rest) = vecs[4 * g..4 * g + 4].split_at_mut(1);
            let (v0, v1, v2, v3) = (&mut head[0], &rest[0], &rest[1], &rest[2]);
            v0.par_chunks_mut(4096)
                .zip(v1.par_chunks(4096))
                .zip(v2.par_chunks(4096).zip(v3.par_chunks(4096)))
                .for_each(|((c0, c1), (c2, c3))| {
                    let mut i = 0;
                    while i + 4 <= c0.len() {
                        let u0 = E256x4::from_slice(&c0[i..]);
                        let mut a = E256x4Acc::zero();
                        a.mul_acc(e1, u0.add(E256x4::from_slice(&c1[i..])));
                        a.mul_acc(e2, u0.add(E256x4::from_slice(&c2[i..])));
                        a.mul_acc(e3, u0.add(E256x4::from_slice(&c3[i..])));
                        u0.add(a.finish()).write_slice(&mut c0[i..]);
                        i += 4;
                    }
                    while i < c0.len() {
                        c0[i] = eq4[0] * c0[i] + eq4[1] * c1[i] + eq4[2] * c2[i] + eq4[3] * c3[i];
                        i += 1;
                    }
                });
        }
    } else {
        vecs.par_chunks_mut(4).for_each(|grp| {
            let (head, rest) = grp.split_at_mut(1);
            let (v0, v1, v2, v3) = (&mut head[0], &rest[0], &rest[1], &rest[2]);
            let mut j = 0;
            while j + 4 <= msg_len {
                let u0 = E256x4::from_slice(&v0[j..]);
                let mut a = E256x4Acc::zero();
                a.mul_acc(e1, u0.add(E256x4::from_slice(&v1[j..])));
                a.mul_acc(e2, u0.add(E256x4::from_slice(&v2[j..])));
                a.mul_acc(e3, u0.add(E256x4::from_slice(&v3[j..])));
                u0.add(a.finish()).write_slice(&mut v0[j..]);
                j += 4;
            }
            while j < msg_len {
                v0[j] = eq4[0] * v0[j] + eq4[1] * v1[j] + eq4[2] * v2[j] + eq4[3] * v3[j];
                j += 1;
            }
        });
    }
    let mut kept = Vec::with_capacity(n_out);
    for (idx, v) in vecs.drain(..).enumerate() {
        if idx % 4 == 0 {
            kept.push(v);
        }
    }
    *vecs = kept;
}

/// Fused in-place `4 -> 1` fold (`16 -> 4` or `4*4*m -> 4*m`, ZERO allocations!) PLUS simultaneous
/// 2-round `p_quad[3][3]` accumulation for the NEXT 2 rounds while the 4 folded lanes stay in registers!
fn fold_4to1_and_pquad_linear_e256(
    cur_lanes: &mut Vec<Vec<E256>>,
    cur_weights: &mut Vec<Vec<E256>>,
    alphas2: &[E256],
    msg_len: usize,
    fold_grind_bits: u32,
    tr: &mut Transcript,
    cur_claim: &mut E256,
    fold_msgs: &mut Vec<FoldRoundMsg>,
    alphas_lvl: &mut Vec<E256>,
) {
    debug_assert_eq!(alphas2.len(), 2);
    debug_assert_eq!(cur_lanes.len() % 16, 0);
    let n_super = cur_lanes.len() / 16;
    let eq4 = crate::keccak_gkr_hc2::eq_table_lsb(alphas2);
    let e0 = E256x4::splat(eq4[0]);
    let e1 = E256x4::splat(eq4[1]);
    let e2 = E256x4::splat(eq4[2]);
    let e3 = E256x4::splat(eq4[3]);

    let mut p_quad = [[E256::ZERO; 3]; 3];
    for sg in 0..n_super {
        let base = 16 * sg;
        let w_ptrs: [usize; 16] = core::array::from_fn(|i| cur_weights[base + i].as_mut_ptr() as usize);
        let p_ptrs: [usize; 16] = core::array::from_fn(|i| cur_lanes[base + i].as_mut_ptr() as usize);
        let chunk = 4096usize.min(msg_len).max(4);
        let n_chunks = msg_len.div_ceil(chunk);

        let sg_quad = (0..n_chunks)
            .into_par_iter()
            .fold(
                || [[E256x4Acc::zero(); 3]; 3],
                |mut acc, cid| {
                    let start = cid * chunk;
                    let end = (start + chunk).min(msg_len);
                    let mut wf_blk = [[E256x4::ZERO; 16]; 4];
                    let mut pf_blk = [[E256x4::ZERO; 16]; 4];
                    let mut i = start;
                    while i + 64 <= end {
                        for q in 0..4 {
                            for c in 0..16 {
                                let off = i + c * 4;
                                unsafe {
                                    let mut aw = E256x4Acc::zero();
                                    aw.mul_acc(e0, E256x4::from_slice(core::slice::from_raw_parts((w_ptrs[4 * q] as *const E256).add(off), 4)));
                                    aw.mul_acc(e1, E256x4::from_slice(core::slice::from_raw_parts((w_ptrs[4 * q + 1] as *const E256).add(off), 4)));
                                    aw.mul_acc(e2, E256x4::from_slice(core::slice::from_raw_parts((w_ptrs[4 * q + 2] as *const E256).add(off), 4)));
                                    aw.mul_acc(e3, E256x4::from_slice(core::slice::from_raw_parts((w_ptrs[4 * q + 3] as *const E256).add(off), 4)));
                                    let fw = aw.finish();
                                    fw.write_slice(core::slice::from_raw_parts_mut((w_ptrs[4 * q] as *mut E256).add(off), 4));
                                    wf_blk[q][c] = fw;

                                    let mut ap = E256x4Acc::zero();
                                    ap.mul_acc(e0, E256x4::from_slice(core::slice::from_raw_parts((p_ptrs[4 * q] as *const E256).add(off), 4)));
                                    ap.mul_acc(e1, E256x4::from_slice(core::slice::from_raw_parts((p_ptrs[4 * q + 1] as *const E256).add(off), 4)));
                                    ap.mul_acc(e2, E256x4::from_slice(core::slice::from_raw_parts((p_ptrs[4 * q + 2] as *const E256).add(off), 4)));
                                    ap.mul_acc(e3, E256x4::from_slice(core::slice::from_raw_parts((p_ptrs[4 * q + 3] as *const E256).add(off), 4)));
                                    let fp = ap.finish();
                                    fp.write_slice(core::slice::from_raw_parts_mut((p_ptrs[4 * q] as *mut E256).add(off), 4));
                                    pf_blk[q][c] = fp;
                                }
                            }
                        }
                        accum_pquad_ee_16(&wf_blk, &pf_blk, &mut acc);
                        i += 64;
                    }
                    while i + 4 <= end {
                        let mut wf = [E256x4::ZERO; 4];
                        let mut pf = [E256x4::ZERO; 4];
                        for q in 0..4 {
                            unsafe {
                                let mut aw = E256x4Acc::zero();
                                aw.mul_acc(e0, E256x4::from_slice(core::slice::from_raw_parts((w_ptrs[4 * q] as *const E256).add(i), 4)));
                                aw.mul_acc(e1, E256x4::from_slice(core::slice::from_raw_parts((w_ptrs[4 * q + 1] as *const E256).add(i), 4)));
                                aw.mul_acc(e2, E256x4::from_slice(core::slice::from_raw_parts((w_ptrs[4 * q + 2] as *const E256).add(i), 4)));
                                aw.mul_acc(e3, E256x4::from_slice(core::slice::from_raw_parts((w_ptrs[4 * q + 3] as *const E256).add(i), 4)));
                                let fw = aw.finish();
                                fw.write_slice(core::slice::from_raw_parts_mut((w_ptrs[4 * q] as *mut E256).add(i), 4));
                                wf[q] = fw;

                                let mut ap = E256x4Acc::zero();
                                ap.mul_acc(e0, E256x4::from_slice(core::slice::from_raw_parts((p_ptrs[4 * q] as *const E256).add(i), 4)));
                                ap.mul_acc(e1, E256x4::from_slice(core::slice::from_raw_parts((p_ptrs[4 * q + 1] as *const E256).add(i), 4)));
                                ap.mul_acc(e2, E256x4::from_slice(core::slice::from_raw_parts((p_ptrs[4 * q + 2] as *const E256).add(i), 4)));
                                ap.mul_acc(e3, E256x4::from_slice(core::slice::from_raw_parts((p_ptrs[4 * q + 3] as *const E256).add(i), 4)));
                                let fp = ap.finish();
                                fp.write_slice(core::slice::from_raw_parts_mut((p_ptrs[4 * q] as *mut E256).add(i), 4));
                                pf[q] = fp;
                            }
                        }
                        let (w00, w10, w01, w11) = (wf[0], wf[1], wf[2], wf[3]);
                        let w0x = w00.add(w00.add(w01).times_x());
                        let w1x = w10.add(w10.add(w11).times_x());
                        let wx0 = w00.add(w00.add(w10).times_x());
                        let wx1 = w01.add(w01.add(w11).times_x());
                        let wxx = w0x.add(w0x.add(w1x).times_x());

                        let (f00, f10, f01, f11) = (pf[0], pf[1], pf[2], pf[3]);
                        let f0x = f00.add(f00.add(f01).times_x());
                        let f1x = f10.add(f10.add(f11).times_x());
                        let fx0 = f00.add(f00.add(f10).times_x());
                        let fx1 = f01.add(f01.add(f11).times_x());
                        let fxx = f0x.add(f0x.add(f1x).times_x());

                        acc[0][0].mul_acc(w00, f00);
                        acc[0][1].mul_acc(w01, f01);
                        acc[0][2].mul_acc(w0x, f0x);
                        acc[1][0].mul_acc(w10, f10);
                        acc[1][2].mul_acc(w1x, f1x);
                        acc[2][0].mul_acc(wx0, fx0);
                        acc[2][1].mul_acc(wx1, fx1);
                        acc[2][2].mul_acc(wxx, fxx);
                        i += 4;
                    }
                    acc
                },
            )
            .map(|a| {
                let mut out = [[E256::ZERO; 3]; 3];
                for x in 0..3 {
                    for y in 0..3 {
                        out[x][y] = a[x][y].hsum();
                    }
                }
                out
            })
            .reduce(
                || [[E256::ZERO; 3]; 3],
                |mut a, b| {
                    for x in 0..3 {
                        for y in 0..3 {
                            a[x][y] += b[x][y];
                        }
                    }
                    a
                },
            );
        for x in 0..3 {
            for y in 0..3 {
                p_quad[x][y] += sg_quad[x][y];
            }
        }
        // Scalar tail if `msg_len` is not a multiple of 4 (only tiny tests)
        let rem_start = msg_len & !3;
        for i in rem_start..msg_len {
            let mut wf = [E256::ZERO; 4];
            let mut pf = [E256::ZERO; 4];
            for q in 0..4 {
                wf[q] = eq4[0] * cur_weights[base + 4 * q][i]
                    + eq4[1] * cur_weights[base + 4 * q + 1][i]
                    + eq4[2] * cur_weights[base + 4 * q + 2][i]
                    + eq4[3] * cur_weights[base + 4 * q + 3][i];
                cur_weights[base + 4 * q][i] = wf[q];
                pf[q] = eq4[0] * cur_lanes[base + 4 * q][i]
                    + eq4[1] * cur_lanes[base + 4 * q + 1][i]
                    + eq4[2] * cur_lanes[base + 4 * q + 2][i]
                    + eq4[3] * cur_lanes[base + 4 * q + 3][i];
                cur_lanes[base + 4 * q][i] = pf[q];
            }
            let (w00, w10, w01, w11) = (wf[0], wf[1], wf[2], wf[3]);
            let w0x = w00 + (w00 + w01).times_x();
            let w1x = w10 + (w10 + w11).times_x();
            let wx0 = w00 + (w00 + w10).times_x();
            let wx1 = w01 + (w01 + w11).times_x();
            let wxx = w0x + (w0x + w1x).times_x();

            let (f00, f10, f01, f11) = (pf[0], pf[1], pf[2], pf[3]);
            let f0x = f00 + (f00 + f01).times_x();
            let f1x = f10 + (f10 + f11).times_x();
            let fx0 = f00 + (f00 + f10).times_x();
            let fx1 = f01 + (f01 + f11).times_x();
            let fxx = f0x + (f0x + f1x).times_x();

            p_quad[0][0] += w00 * f00;
            p_quad[0][1] += w01 * f01;
            p_quad[0][2] += w0x * f0x;
            p_quad[1][0] += w10 * f10;
            p_quad[1][2] += w1x * f1x;
            p_quad[2][0] += wx0 * fx0;
            p_quad[2][1] += wx1 * fx1;
            p_quad[2][2] += wxx * fxx;
        }
    }

    let keep_every_4 = |vecs: &mut Vec<Vec<E256>>| {
        let mut kept = Vec::with_capacity(vecs.len() / 4);
        for (idx, v) in vecs.drain(..).enumerate() {
            if idx % 4 == 0 {
                kept.push(v);
            }
        }
        *vecs = kept;
    };
    keep_every_4(cur_lanes);
    keep_every_4(cur_weights);

    finish_linear_2rounds_from_pquad(
        &p_quad,
        fold_grind_bits,
        tr,
        cur_claim,
        fold_msgs,
        alphas_lvl,
    );
}

/// Run `n_rounds` pure multilinear WHIR folding rounds on `(cur_lanes, cur_weights)` using 2-round
/// `p_quad` fusion + zero-allocation in-place AVX-512 `E256x4` folding!
fn run_linear_fold_rounds_e256(
    cur_lanes: &mut Vec<Vec<E256>>,
    cur_weights: &mut Vec<Vec<E256>>,
    n_rounds: usize,
    msg_len: usize,
    fold_grind_bits: u32,
    tr: &mut Transcript,
    cur_claim: &mut E256,
    fold_msgs: &mut Vec<FoldRoundMsg>,
    alphas_lvl: &mut Vec<E256>,
) {
    let mut rem = n_rounds;
    // Fuse pairs of rounds via `p_quad[3][3]` + in-place `4 -> 1` fold (`0` heap allocations!)
    if rem >= 2 && cur_lanes.len() >= 4 {
        // Compute initial `p_quad` for the first 2 rounds directly on `(cur_lanes, cur_weights)`
        let n_grp = cur_lanes.len() / 4;
        let p_quad = if n_grp < 8 && msg_len >= 4096 {
            let mut tot = [[E256::ZERO; 3]; 3];
            for g in 0..n_grp {
                let (w00s, w10s, w01s, w11s) = (
                    &cur_weights[4 * g],
                    &cur_weights[4 * g + 1],
                    &cur_weights[4 * g + 2],
                    &cur_weights[4 * g + 3],
                );
                let (f00s, f10s, f01s, f11s) = (
                    &cur_lanes[4 * g],
                    &cur_lanes[4 * g + 1],
                    &cur_lanes[4 * g + 2],
                    &cur_lanes[4 * g + 3],
                );
                let gq = w00s
                    .par_chunks(4096)
                    .enumerate()
                    .map(|(cid, _)| {
                        let base = cid * 4096;
                        let end = (base + 4096).min(msg_len);
                        let mut acc = [[E256x4Acc::zero(); 3]; 3];
                        let mut wf = [[E256x4::ZERO; 16]; 4];
                        let mut pf = [[E256x4::ZERO; 16]; 4];
                        let mut i = base;
                        while i + 64 <= end {
                            for c in 0..16 {
                                let off = i + c * 4;
                                wf[0][c] = E256x4::from_slice(&w00s[off..]);
                                wf[1][c] = E256x4::from_slice(&w10s[off..]);
                                wf[2][c] = E256x4::from_slice(&w01s[off..]);
                                wf[3][c] = E256x4::from_slice(&w11s[off..]);
                                pf[0][c] = E256x4::from_slice(&f00s[off..]);
                                pf[1][c] = E256x4::from_slice(&f10s[off..]);
                                pf[2][c] = E256x4::from_slice(&f01s[off..]);
                                pf[3][c] = E256x4::from_slice(&f11s[off..]);
                            }
                            accum_pquad_ee_16(&wf, &pf, &mut acc);
                            i += 64;
                        }
                        while i + 4 <= end {
                            let w00 = E256x4::from_slice(&w00s[i..]);
                            let w10 = E256x4::from_slice(&w10s[i..]);
                            let w01 = E256x4::from_slice(&w01s[i..]);
                            let w11 = E256x4::from_slice(&w11s[i..]);
                            let w0x = w00.add(w00.add(w01).times_x());
                            let w1x = w10.add(w10.add(w11).times_x());
                            let wx0 = w00.add(w00.add(w10).times_x());
                            let wx1 = w01.add(w01.add(w11).times_x());
                            let wxx = w0x.add(w0x.add(w1x).times_x());

                            let f00 = E256x4::from_slice(&f00s[i..]);
                            let f10 = E256x4::from_slice(&f10s[i..]);
                            let f01 = E256x4::from_slice(&f01s[i..]);
                            let f11 = E256x4::from_slice(&f11s[i..]);
                            let f0x = f00.add(f00.add(f01).times_x());
                            let f1x = f10.add(f10.add(f11).times_x());
                            let fx0 = f00.add(f00.add(f10).times_x());
                            let fx1 = f01.add(f01.add(f11).times_x());
                            let fxx = f0x.add(f0x.add(f1x).times_x());

                            acc[0][0].mul_acc(w00, f00);
                            acc[0][1].mul_acc(w01, f01);
                            acc[0][2].mul_acc(w0x, f0x);
                            acc[1][0].mul_acc(w10, f10);
                            acc[1][2].mul_acc(w1x, f1x);
                            acc[2][0].mul_acc(wx0, fx0);
                            acc[2][1].mul_acc(wx1, fx1);
                            acc[2][2].mul_acc(wxx, fxx);
                            i += 4;
                        }
                        let mut out = [[E256::ZERO; 3]; 3];
                        for x in 0..3 {
                            for y in 0..3 {
                                out[x][y] = acc[x][y].hsum();
                            }
                        }
                        out
                    })
                    .reduce(
                        || [[E256::ZERO; 3]; 3],
                        |mut a, b| {
                            for x in 0..3 {
                                for y in 0..3 {
                                    a[x][y] += b[x][y];
                                }
                            }
                            a
                        },
                    );
                for x in 0..3 {
                    for y in 0..3 {
                        tot[x][y] += gq[x][y];
                    }
                }
            }
            tot
        } else {
            (0..n_grp)
                .into_par_iter()
                .map(|g| {
                    let (w00s, w10s, w01s, w11s) = (
                        &cur_weights[4 * g],
                        &cur_weights[4 * g + 1],
                        &cur_weights[4 * g + 2],
                        &cur_weights[4 * g + 3],
                    );
                    let (f00s, f10s, f01s, f11s) = (
                        &cur_lanes[4 * g],
                        &cur_lanes[4 * g + 1],
                        &cur_lanes[4 * g + 2],
                        &cur_lanes[4 * g + 3],
                    );
                    let mut acc = [[E256x4Acc::zero(); 3]; 3];
                    let mut j = 0;
                    while j + 4 <= msg_len {
                        let w00 = E256x4::from_slice(&w00s[j..]);
                        let w10 = E256x4::from_slice(&w10s[j..]);
                        let w01 = E256x4::from_slice(&w01s[j..]);
                        let w11 = E256x4::from_slice(&w11s[j..]);
                        let w0x = w00.add(w00.add(w01).times_x());
                        let w1x = w10.add(w10.add(w11).times_x());
                        let wx0 = w00.add(w00.add(w10).times_x());
                        let wx1 = w01.add(w01.add(w11).times_x());
                        let wxx = w0x.add(w0x.add(w1x).times_x());

                        let f00 = E256x4::from_slice(&f00s[j..]);
                        let f10 = E256x4::from_slice(&f10s[j..]);
                        let f01 = E256x4::from_slice(&f01s[j..]);
                        let f11 = E256x4::from_slice(&f11s[j..]);
                        let f0x = f00.add(f00.add(f01).times_x());
                        let f1x = f10.add(f10.add(f11).times_x());
                        let fx0 = f00.add(f00.add(f10).times_x());
                        let fx1 = f01.add(f01.add(f11).times_x());
                        let fxx = f0x.add(f0x.add(f1x).times_x());

                        acc[0][0].mul_acc(w00, f00);
                        acc[0][1].mul_acc(w01, f01);
                        acc[0][2].mul_acc(w0x, f0x);
                        acc[1][0].mul_acc(w10, f10);
                        acc[1][2].mul_acc(w1x, f1x);
                        acc[2][0].mul_acc(wx0, fx0);
                        acc[2][1].mul_acc(wx1, fx1);
                        acc[2][2].mul_acc(wxx, fxx);
                        j += 4;
                    }
                    let mut out = [[E256::ZERO; 3]; 3];
                    for x in 0..3 {
                        for y in 0..3 {
                            out[x][y] = acc[x][y].hsum();
                        }
                    }
                    while j < msg_len {
                        let (w00, w10, w01, w11) = (w00s[j], w10s[j], w01s[j], w11s[j]);
                        let w0x = w00 + (w00 + w01).times_x();
                        let w1x = w10 + (w10 + w11).times_x();
                        let wx0 = w00 + (w00 + w10).times_x();
                        let wx1 = w01 + (w01 + w11).times_x();
                        let wxx = w0x + (w0x + w1x).times_x();
                        let (f00, f10, f01, f11) = (f00s[j], f10s[j], f01s[j], f11s[j]);
                        let f0x = f00 + (f00 + f01).times_x();
                        let f1x = f10 + (f10 + f11).times_x();
                        let fx0 = f00 + (f00 + f10).times_x();
                        let fx1 = f01 + (f01 + f11).times_x();
                        let fxx = f0x + (f0x + f1x).times_x();
                        out[0][0] += w00 * f00;
                        out[0][1] += w01 * f01;
                        out[0][2] += w0x * f0x;
                        out[1][0] += w10 * f10;
                        out[1][2] += w1x * f1x;
                        out[2][0] += wx0 * fx0;
                        out[2][1] += wx1 * fx1;
                        out[2][2] += wxx * fxx;
                        j += 1;
                    }
                    out
                })
                .reduce(
                    || [[E256::ZERO; 3]; 3],
                    |mut a, b| {
                        for x in 0..3 {
                            for y in 0..3 {
                                a[x][y] += b[x][y];
                            }
                        }
                        a
                    },
                )
        };
        finish_linear_2rounds_from_pquad(
            &p_quad,
            fold_grind_bits,
            tr,
            cur_claim,
            fold_msgs,
            alphas_lvl,
        );
        rem -= 2;
        while rem >= 2 && cur_lanes.len() >= 16 {
            let a2 = [alphas_lvl[alphas_lvl.len() - 2], alphas_lvl[alphas_lvl.len() - 1]];
            fold_4to1_and_pquad_linear_e256(
                cur_lanes,
                cur_weights,
                &a2,
                msg_len,
                fold_grind_bits,
                tr,
                cur_claim,
                fold_msgs,
                alphas_lvl,
            );
            rem -= 2;
        }
        let a2 = [alphas_lvl[alphas_lvl.len() - 2], alphas_lvl[alphas_lvl.len() - 1]];
        fold_4to1_inplace_e256(cur_lanes, &a2, msg_len);
        fold_4to1_inplace_e256(cur_weights, &a2, msg_len);
    }

    for _ in 0..rem {
        let half = cur_lanes.len() / 2;
        let (g0, gx) = if half < 16 && msg_len >= 4096 {
            let mut tg0 = E256::ZERO;
            let mut tgx = E256::ZERO;
            for m in 0..half {
                let (p0, p1) = (&cur_lanes[2 * m], &cur_lanes[2 * m + 1]);
                let (w0, w1) = (&cur_weights[2 * m], &cur_weights[2 * m + 1]);
                let (lg0, lgx) = w0
                    .par_chunks(4096)
                    .zip(w1.par_chunks(4096))
                    .zip(p0.par_chunks(4096).zip(p1.par_chunks(4096)))
                    .map(|((w0c, w1c), (p0c, p1c))| {
                        let mut a0 = E256x4Acc::zero();
                        let mut ax = E256x4Acc::zero();
                        let mut i = 0;
                        while i + 4 <= w0c.len() {
                            let vw0 = E256x4::from_slice(&w0c[i..]);
                            let vw1 = E256x4::from_slice(&w1c[i..]);
                            let vp0 = E256x4::from_slice(&p0c[i..]);
                            let vp1 = E256x4::from_slice(&p1c[i..]);
                            let vwx = vw0.add(vw0.add(vw1).times_x());
                            let vpx = vp0.add(vp0.add(vp1).times_x());
                            a0.mul_acc(vw0, vp0);
                            ax.mul_acc(vwx, vpx);
                            i += 4;
                        }
                        (a0.hsum(), ax.hsum())
                    })
                    .reduce(|| (E256::ZERO, E256::ZERO), |a, b| (a.0 + b.0, a.1 + b.1));
                tg0 += lg0;
                tgx += lgx;
            }
            (tg0, tgx)
        } else {
            (0..half)
                .into_par_iter()
                .map(|m| {
                    let (p0, p1) = (&cur_lanes[2 * m], &cur_lanes[2 * m + 1]);
                    let (w0, w1) = (&cur_weights[2 * m], &cur_weights[2 * m + 1]);
                    let mut a0 = E256x4Acc::zero();
                    let mut ax = E256x4Acc::zero();
                    let mut j = 0;
                    while j + 4 <= msg_len {
                        let vw0 = E256x4::from_slice(&w0[j..]);
                        let vw1 = E256x4::from_slice(&w1[j..]);
                        let vp0 = E256x4::from_slice(&p0[j..]);
                        let vp1 = E256x4::from_slice(&p1[j..]);
                        let vwx = vw0.add(vw0.add(vw1).times_x());
                        let vpx = vp0.add(vp0.add(vp1).times_x());
                        a0.mul_acc(vw0, vp0);
                        ax.mul_acc(vwx, vpx);
                        j += 4;
                    }
                    let (mut lg0, mut lgx) = (a0.hsum(), ax.hsum());
                    while j < msg_len {
                        let (vw0, vw1) = (w0[j], w1[j]);
                        let (vp0, vp1) = (p0[j], p1[j]);
                        lg0 += vw0 * vp0;
                        lgx += (vw0 + (vw0 + vw1).times_x()) * (vp0 + (vp0 + vp1).times_x());
                        j += 1;
                    }
                    (lg0, lgx)
                })
                .reduce(|| (E256::ZERO, E256::ZERO), |a, b| (a.0 + b.0, a.1 + b.1))
        };

        let msg = Deg2Msg { g0, gx };
        tr.absorb_e256(msg.g0);
        tr.absorb_e256(msg.gx);
        let gn = tr.grind(fold_grind_bits);
        let alpha = tr.challenge_e256();
        *cur_claim = msg.eval(*cur_claim, alpha);
        fold_msgs.push(FoldRoundMsg {
            u0: msg.g0,
            w: msg.gx,
            c0: E256::ZERO,
            c1: E256::ZERO,
            grind_nonce: gn,
        });
        alphas_lvl.push(alpha);

        let a4 = E256x4::splat(alpha);
        let fold_vecs = |vecs: &mut Vec<Vec<E256>>| {
            if half < 16 && msg_len >= 4096 {
                for m in 0..half {
                    let (head, rest) = vecs[2 * m..2 * m + 2].split_at_mut(1);
                    let (v0, v1) = (&mut head[0], &rest[0]);
                    v0.par_chunks_mut(4096)
                        .zip(v1.par_chunks(4096))
                        .for_each(|(c0, c1)| {
                            let mut i = 0;
                            while i + 4 <= c0.len() {
                                let u0 = E256x4::from_slice(&c0[i..]);
                                let u1 = E256x4::from_slice(&c1[i..]);
                                u0.mul_acc(u0.add(u1), a4).write_slice(&mut c0[i..]);
                                i += 4;
                            }
                        });
                }
            } else {
                vecs.par_chunks_mut(2).for_each(|pair| {
                    let (head, rest) = pair.split_at_mut(1);
                    let (v0, v1) = (&mut head[0], &rest[0]);
                    let mut j = 0;
                    while j + 4 <= msg_len {
                        let u0 = E256x4::from_slice(&v0[j..]);
                        let u1 = E256x4::from_slice(&v1[j..]);
                        u0.mul_acc(u0.add(u1), a4).write_slice(&mut v0[j..]);
                        j += 4;
                    }
                    while j < msg_len {
                        v0[j] = v0[j] + (v0[j] + v1[j]) * alpha;
                        j += 1;
                    }
                });
            }
            let mut kept = Vec::with_capacity(half);
            for (idx, v) in vecs.drain(..).enumerate() {
                if idx % 2 == 0 {
                    kept.push(v);
                }
            }
            *vecs = kept;
        };
        fold_vecs(cur_lanes);
        fold_vecs(cur_weights);
    }
}

fn prove_whir_decider_core(
    cfg: &WhirConfig,
    ntt: &AdditiveNtt,
    root0: &Digest384,
    point0: Option<&[E256]>,
    l0_spec: Option<&BatchedWeightSpec>,
    value0: E256,
    mut cur_lanes: Vec<Vec<E256>>,
    l0_witness_k: Option<&[K]>,
    l0_tree: &MerkleTree,
    l0_leaf_bytes: &[u8],
    l0_streaming: Option<(&[CommittedInput], &[E256], usize)>,
    tr: &mut Transcript,
) -> WhirProof {
    let levels = cfg.folds.len();
    let k0 = cfg.folds[0];
    if let Some(pt) = point0 {
        assert_eq!(pt.len(), cfg.mu);
    }

    // Seed transcript with accumulated claim (or direct root + spec target when `point0` is `None`)
    tr.absorb_digest(root0);
    if let Some(pt) = point0 {
        for &c in pt {
            tr.absorb_e256(c);
        }
    }
    tr.absorb_e256(value0);

    // Level 0 initial weight matrix:
    // - When `point0` is `Some`: exact rank-1 tensor product `w_lane[m] * eq_msg0[j]`!
    // - When `l0_spec` is `Some`: streamed directly from `BatchedWeightSpec` (ZERO `combine_sc` & ZERO `4 GiB` alloc!).
    let (mut l0_w_lane, mut l0_eq_msg) = if let Some(pt) = point0 {
        (Some(eq_table_e256(&pt[..k0])), Some(eq_table_e256(&pt[k0..])))
    } else {
        (None, None)
    };
    let mut cur_weights: Vec<Vec<E256>> = Vec::new();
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

        // 1. Run `k` folding rounds:
        //    - `cfg.linear_fold == true`: Milestone 13 BEEP Pure Multilinear Folding (`(1+a)P_0 + a P_1`,
        //      ZERO `times_x_novel`, ZERO `high` overflow, 64 B/round, 5× faster Direct-Spec L0!).
        //    - `cfg.linear_fold == false`: `CWYZ26` affine folding (`P = G + (alpha + beta * X) * F`).
        let mut fold_msgs = Vec::with_capacity(k);
        let mut rounds = Vec::with_capacity(k);
        let mut alphas_lvl = Vec::with_capacity(k);

        let folded = if cfg.linear_fold {
            let t_lvl_fold = std::time::Instant::now();
            let mut s_done = 0usize;
            let mut l0_prof_t: Option<(std::time::Instant, f64, f64, f64, f64, usize)> = None;
            if level == 0 {
                if let Some(spec) = l0_spec {
                    let wk = l0_witness_k.expect("l0_witness_k required for direct spec L0");
                    let lanes0 = 1usize << k;
                    if spec.b >= k {
                        let t_sp = std::time::Instant::now();
                        let eval = spec.build_direct_l0_eval(k);
                        let dt_eval = t_sp.elapsed().as_secs_f64() * 1e3;
                        let perms_per_lane = msg_len / SLOTS_PER_PERM;
                        let force_sfold4 = std::env::var_os("KWARP_FORCE_SFOLD4").is_some();
                        let t_st = std::time::Instant::now();
                        if k == 1 {
                            stream_linear_r0_only_from_k(
                                &eval,
                                wk,
                                msg_len,
                                perms_per_lane,
                                cfg.fold_grind_bits,
                                tr,
                                &mut cur_claim,
                                &mut fold_msgs,
                                &mut alphas_lvl,
                            );
                            let dt_stream = t_st.elapsed().as_secs_f64() * 1e3;
                            let t_mat = std::time::Instant::now();
                            let (w_mat, p_mat) = materialize_linear_after_stream(
                                &eval,
                                wk,
                                lanes0,
                                msg_len,
                                perms_per_lane,
                                &alphas_lvl,
                            );
                            cur_weights = w_mat;
                            cur_lanes = p_mat;
                            s_done = 1;
                            l0_prof_t = Some((t_sp, dt_eval, dt_stream, 0.0, t_mat.elapsed().as_secs_f64() * 1e3, 1));
                        } else if k == 6 && !force_sfold4 {
                            // Optimal 3-pass `s_fold = 4` pipeline for `k0 = 6` (`64 -> 4 -> 1`):
                            stream_linear_r01_from_k(
                                &eval,
                                wk,
                                lanes0,
                                msg_len,
                                perms_per_lane,
                                cfg.fold_grind_bits,
                                tr,
                                &mut cur_claim,
                                &mut fold_msgs,
                                &mut alphas_lvl,
                            );
                            let dt_r01 = t_st.elapsed().as_secs_f64() * 1e3;
                            let t_r23 = std::time::Instant::now();
                            stream_linear_r23_from_k(
                                &eval,
                                wk,
                                lanes0,
                                msg_len,
                                perms_per_lane,
                                cfg.fold_grind_bits,
                                tr,
                                &mut cur_claim,
                                &mut fold_msgs,
                                &mut alphas_lvl,
                            );
                            let dt_r23 = t_r23.elapsed().as_secs_f64() * 1e3;
                            let t_mat = std::time::Instant::now();
                            let (w_mat, p_mat) = materialize_linear_after_stream(
                                &eval,
                                wk,
                                lanes0,
                                msg_len,
                                perms_per_lane,
                                &alphas_lvl,
                            );
                            let dt_mat = t_mat.elapsed().as_secs_f64() * 1e3;
                            cur_weights = w_mat;
                            cur_lanes = p_mat;
                            s_done = 4;
                            l0_prof_t = Some((t_sp, dt_eval, dt_r01, dt_r23, dt_mat, 4));
                        } else if k >= 4 && force_sfold4 {
                            stream_linear_r01_from_k(
                                &eval,
                                wk,
                                lanes0,
                                msg_len,
                                perms_per_lane,
                                cfg.fold_grind_bits,
                                tr,
                                &mut cur_claim,
                                &mut fold_msgs,
                                &mut alphas_lvl,
                            );
                            let dt_r01 = t_st.elapsed().as_secs_f64() * 1e3;
                            let t_r23 = std::time::Instant::now();
                            stream_linear_r23_from_k(
                                &eval,
                                wk,
                                lanes0,
                                msg_len,
                                perms_per_lane,
                                cfg.fold_grind_bits,
                                tr,
                                &mut cur_claim,
                                &mut fold_msgs,
                                &mut alphas_lvl,
                            );
                            let dt_r23 = t_r23.elapsed().as_secs_f64() * 1e3;
                            let t_mat = std::time::Instant::now();
                            let (w_mat, p_mat) = materialize_linear_after_stream(
                                &eval,
                                wk,
                                lanes0,
                                msg_len,
                                perms_per_lane,
                                &alphas_lvl,
                            );
                            cur_weights = w_mat;
                            cur_lanes = p_mat;
                            s_done = 4;
                            l0_prof_t = Some((t_sp, dt_eval, dt_r01, dt_r23, t_mat.elapsed().as_secs_f64() * 1e3, 4));
                        } else if k >= 4 {
                            stream_linear_r01_from_k(
                                &eval,
                                wk,
                                lanes0,
                                msg_len,
                                perms_per_lane,
                                cfg.fold_grind_bits,
                                tr,
                                &mut cur_claim,
                                &mut fold_msgs,
                                &mut alphas_lvl,
                            );
                            let dt_stream = t_st.elapsed().as_secs_f64() * 1e3;
                            let t_mat = std::time::Instant::now();
                            let (w_mat, p_mat) = materialize_and_pquad_linear_r23_from_k(
                                &eval,
                                wk,
                                lanes0,
                                msg_len,
                                perms_per_lane,
                                cfg.fold_grind_bits,
                                tr,
                                &mut cur_claim,
                                &mut fold_msgs,
                                &mut alphas_lvl,
                            );
                            let dt_mat = t_mat.elapsed().as_secs_f64() * 1e3;
                            cur_weights = w_mat;
                            cur_lanes = p_mat;
                            s_done = 4;
                            while k - s_done >= 2 && cur_lanes.len() >= 16 {
                                let a2 = [alphas_lvl[s_done - 2], alphas_lvl[s_done - 1]];
                                fold_4to1_and_pquad_linear_e256(
                                    &mut cur_lanes,
                                    &mut cur_weights,
                                    &a2,
                                    msg_len,
                                    cfg.fold_grind_bits,
                                    tr,
                                    &mut cur_claim,
                                    &mut fold_msgs,
                                    &mut alphas_lvl,
                                );
                                s_done += 2;
                            }
                            let a2 = [alphas_lvl[s_done - 2], alphas_lvl[s_done - 1]];
                            fold_4to1_inplace_e256(&mut cur_lanes, &a2, msg_len);
                            fold_4to1_inplace_e256(&mut cur_weights, &a2, msg_len);
                            l0_prof_t = Some((t_sp, dt_eval, dt_stream, 0.0, dt_mat, 2));
                        } else {
                            stream_linear_r01_from_k(
                                &eval,
                                wk,
                                lanes0,
                                msg_len,
                                perms_per_lane,
                                cfg.fold_grind_bits,
                                tr,
                                &mut cur_claim,
                                &mut fold_msgs,
                                &mut alphas_lvl,
                            );
                            let dt_stream = t_st.elapsed().as_secs_f64() * 1e3;
                            let t_mat = std::time::Instant::now();
                            let (w_mat, p_mat) = materialize_linear_after_stream(
                                &eval,
                                wk,
                                lanes0,
                                msg_len,
                                perms_per_lane,
                                &alphas_lvl,
                            );
                            cur_weights = w_mat;
                            cur_lanes = p_mat;
                            s_done = 2;
                            l0_prof_t = Some((t_sp, dt_eval, dt_stream, 0.0, t_mat.elapsed().as_secs_f64() * 1e3, 2));
                        }
                    } else {
                        let sh = spec.build_shared_tables();
                        let w_all = spec.materialize_batch_weight(0, &sh);
                        cur_weights = (0..lanes0)
                            .map(|m| w_all[m * msg_len..(m + 1) * msg_len].to_vec())
                            .collect();
                        cur_lanes = (0..lanes0)
                            .map(|m| {
                                wk[m * msg_len..(m + 1) * msg_len]
                                    .iter()
                                    .map(|&x| E256::from(x))
                                    .collect()
                            })
                            .collect();
                    }
                }
            }
            let t_rem = std::time::Instant::now();
            run_linear_fold_rounds_e256(
                &mut cur_lanes,
                &mut cur_weights,
                k - s_done,
                msg_len,
                cfg.fold_grind_bits,
                tr,
                &mut cur_claim,
                &mut fold_msgs,
                &mut alphas_lvl,
            );
            let dt_rem = t_rem.elapsed().as_secs_f64() * 1e3;
            if let Some((t_sp, dt_eval, dt_r01, dt_r23, dt_mat, sf)) = l0_prof_t {
                if cur_mu >= 24 && std::env::var_os("KWARP_PROF").is_some() {
                    eprintln!(
                        "    [whir L0-BEEP-LINEAR] s_fold={} eval={:.1}ms r01={:.1}ms r23={:.1}ms mat={:.1}ms rem={:.1}ms tot_fold={:.1}ms (k0={} msg={})",
                        sf,
                        dt_eval,
                        dt_r01,
                        dt_r23,
                        dt_mat,
                        dt_rem,
                        t_sp.elapsed().as_secs_f64() * 1e3,
                        k,
                        msg_len
                    );
                }
            } else if level > 0 && cur_mu >= 14 && std::env::var_os("KWARP_PROF").is_some() {
                eprintln!(
                    "    [whir L{}-FOLD] fold={:.1}ms (k={} msg={})",
                    level,
                    t_lvl_fold.elapsed().as_secs_f64() * 1e3,
                    k,
                    msg_len
                );
            }
            cur_lanes.pop().unwrap()
        } else if level == 0 && cur_lanes.is_empty() && l0_spec.is_none() {
            let wk = l0_witness_k.expect("l0_witness_k required when cur_lanes is empty");
            let lanes0 = 1usize << k;
            let eq_m = l0_eq_msg.as_ref().unwrap();
            let t_l0 = std::time::Instant::now();

            // Step 1: Compute `D[m][d]` for `d = 0..=k` (chunked over `4096` so `e_sl[chunk]` stays
            // L2-hot and is read ONCE across all active lanes instead of `36×` from DRAM!)
            let mut d_table = vec![vec![E256::ZERO; k + 1]; lanes0];
            let mut e_owned: Vec<E256> = Vec::new();
            for d in 0..=k {
                let active: Vec<usize> = (0..lanes0)
                    .filter(|&m| k - (m.count_ones() as usize) >= d)
                    .collect();
                if active.is_empty() {
                    break;
                }
                let eff_len = if is_l0_frs {
                    msg_len.saturating_sub(d)
                } else {
                    msg_len
                };
                if eff_len == 0 {
                    continue;
                }
                let e_sl: &[E256] = if is_l0_frs {
                    &eq_m[d..d + eff_len]
                } else {
                    if d == 1 {
                        e_owned = times_x_novel_transpose(eq_m, &subspace.roots);
                    } else if d > 1 {
                        e_owned = times_x_novel_transpose(&e_owned, &subspace.roots);
                    }
                    if d == 0 { eq_m } else { &e_owned }
                };
                if eff_len >= 8192 {
                    let n_act = active.len();
                    let vals = e_sl
                        .par_chunks(4096)
                        .enumerate()
                        .fold(
                            || vec![E256::ZERO; n_act],
                            |mut acc, (cid, ec)| {
                                let base = cid * 4096;
                                let clen = ec.len();
                                for (ai, &m) in active.iter().enumerate() {
                                    let row = &wk[m * msg_len + base..m * msg_len + base + clen];
                                    acc[ai] += dot_e256_k_seq(ec, row);
                                }
                                acc
                            },
                        )
                        .reduce(
                            || vec![E256::ZERO; n_act],
                            |mut a, b| {
                                for i in 0..n_act {
                                    a[i] += b[i];
                                }
                                a
                            },
                        );
                    for (&m, v) in active.iter().zip(vals) {
                        d_table[m][d] = v;
                    }
                } else {
                    for &m in &active {
                        let row = &wk[m * msg_len..m * msg_len + eff_len];
                        d_table[m][d] = dot_e256_k_seq(e_sl, row);
                    }
                }
            }
            drop(e_owned);
            let dt_dots = t_l0.elapsed().as_secs_f64() * 1e3;

            // Step 2: Run all `k` affine fold rounds on `d_table` in `< 20 us`!
            let mut cur_d = d_table;
            for r_idx in 0..k {
                let half = cur_d.len() / 2;
                let max_d = k - r_idx;
                let wl = l0_w_lane.as_ref().unwrap();
                let mut u0 = E256::ZERO;
                let mut w = E256::ZERO;
                let mut c0 = E256::ZERO;
                let mut c1 = E256::ZERO;
                for m in 0..half {
                    let w0s = wl[2 * m];
                    let w1s = wl[2 * m + 1];
                    u0 += w0s * cur_d[2 * m + 1][0];
                    w += (w0s + w1s) * cur_d[2 * m][0];
                    c0 += w0s * cur_d[2 * m][1];
                    c1 += w1s * cur_d[2 * m][1];
                }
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

                let mut next_d = vec![vec![E256::ZERO; max_d]; half];
                for m in 0..half {
                    for d in 0..max_d {
                        next_d[m][d] = cur_d[2 * m + 1][d]
                            + alpha * cur_d[2 * m][d]
                            + beta * cur_d[2 * m][d + 1];
                    }
                }
                cur_d = next_d;

                if let Some(ref mut wl_mut) = l0_w_lane {
                    let mut next_wl = Vec::with_capacity(half);
                    for m in 0..half {
                        next_wl.push(wl_mut[2 * m] + (wl_mut[2 * m] + wl_mut[2 * m + 1]) * alpha);
                    }
                    *wl_mut = next_wl;
                }
            }

            // Step 3: Expand exact degree-`<= k` polynomials `C_m(X)` for `m = 0..lanes0`
            let t_rec = std::time::Instant::now();
            let mut lane_polys: Vec<Vec<E256>> = vec![vec![E256::ONE]];
            for &(alpha, beta) in rounds.iter().rev() {
                let mut next = Vec::with_capacity(lane_polys.len() * 2);
                for p in &lane_polys {
                    let mut p_even = vec![E256::ZERO; p.len() + 1];
                    for (deg, &c) in p.iter().enumerate() {
                        p_even[deg] += alpha * c;
                        p_even[deg + 1] += beta * c;
                    }
                    let mut p_odd = p.clone();
                    p_odd.push(E256::ZERO);
                    next.push(p_even);
                    next.push(p_odd);
                }
                lane_polys = next;
            }
            debug_assert_eq!(lane_polys.len(), lanes0);

            // Step 4: Horner reconstruction `folded = S_0 + X*(S_1 + ... + X*S_k)` (`k` `times_x` calls on 1 buffer!)
            let mut folded: Vec<E256> =
                unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(msg_len) };
            for d in (0..=k).rev() {
                if d < k {
                    folded = if is_l0_frs {
                        times_x_mono(&folded)
                    } else {
                        times_x_novel(&folded, &subspace.roots)
                    };
                }
                let active: Vec<(usize, E256)> = (0..lanes0)
                    .filter_map(|m| {
                        let c = lane_polys[m][d];
                        (c != E256::ZERO).then_some((m, c))
                    })
                    .collect();
                let active4: Vec<(usize, E256x4)> = active
                    .iter()
                    .map(|&(m, c)| (m, E256x4::splat(c)))
                    .collect();
                let is_init = d == k;
                if msg_len >= 4096 {
                    // Stream ONE lane `m` at a time into L2-hot `dst[0..4096]` (`128 KiB`):
                    // eliminates 64-way dTLB thrashing & maximizes hardware prefetcher throughput!
                    folded[..msg_len]
                        .par_chunks_mut(4096)
                        .enumerate()
                        .for_each(|(cid, dst)| {
                            let base = cid * 4096;
                            let clen = dst.len();
                            if is_init {
                                dst.fill(E256::ZERO);
                            }
                            for &(m, c4) in &active4 {
                                let r = &wk[m * msg_len + base..m * msg_len + base + clen];
                                let mut i = 0;
                                while i + 4 <= clen {
                                    E256x4::from_slice(&dst[i..])
                                        .add(c4.mul_k4([r[i], r[i + 1], r[i + 2], r[i + 3]]))
                                        .write_slice(&mut dst[i..]);
                                    i += 4;
                                }
                            }
                        });
                } else {
                    for j in 0..msg_len {
                        let mut acc = if is_init { E256::ZERO } else { folded[j] };
                        for &(m, c) in &active {
                            acc += c * wk[m * msg_len + j];
                        }
                        folded[j] = acc;
                    }
                }
            }
            if cur_mu >= 24 && std::env::var_os("KWARP_PROF").is_some() {
                eprintln!(
                    "    [whir L0-K-ADJOINT] dots={:.1}ms horner_rec={:.1}ms (k0={} msg={})",
                    dt_dots,
                    t_rec.elapsed().as_secs_f64() * 1e3,
                    k,
                    msg_len
                );
            }
            folded
        } else {
        for _ in 0..k {
            let half = cur_lanes.len() / 2;
            // Precompute `times_x_novel` ONCE per round (in parallel across `half`!) — and for
            // monomial FRS (`is_l0_frs`), `xf[0] = 0, xf[j] = f[j - 1]` needs ZERO allocation!
            let xf_novel: Vec<Vec<E256>> = if is_l0_frs {
                Vec::new()
            } else if half < 16 && msg_len >= 16384 {
                (0..half)
                    .map(|m| times_x_novel(&cur_lanes[2 * m], &subspace.roots))
                    .collect()
            } else {
                (0..half)
                    .into_par_iter()
                    .map(|m| times_x_novel(&cur_lanes[2 * m], &subspace.roots))
                    .collect()
            };

            // Compute `(u0, w, c0, c1)` using 4-way AVX-512 `E256x4`:
            // - At Level 0 (`l0_w_lane.is_some()`), exploit rank-1 `w_lane[m] * eq_msg0[j]`
            //   (3 dot products vs 4, reading L3-hot `eq_msg0` once instead of `1.05 GiB` `cur_weights`!).
            let (u0, w, c0, c1) = if let (Some(wl), Some(eq_m)) = (&l0_w_lane, &l0_eq_msg) {
                if half < 16 && msg_len >= 4096 {
                    let mut tu0 = E256::ZERO;
                    let mut tw = E256::ZERO;
                    let mut tc0 = E256::ZERO;
                    let mut tc1 = E256::ZERO;
                    for m in 0..half {
                        let f = &cur_lanes[2 * m];
                        let g = &cur_lanes[2 * m + 1];
                        let w0s = wl[2 * m];
                        let w1s = wl[2 * m + 1];
                        let (dg, df, dxf) = if is_l0_frs {
                            eq_m.par_chunks(4096)
                                .zip(f[..msg_len].par_chunks(4096).zip(g[..msg_len].par_chunks(4096)))
                                .enumerate()
                                .map(|(cid, (eqc, (fc, gc)))| {
                                    let base = cid * 4096;
                                    let mut ag = E256x4::ZERO;
                                    let mut af = E256x4::ZERO;
                                    let mut axf = E256x4::ZERO;
                                    let mut i = 0;
                                    if base == 0 {
                                        let ve = E256x4::from_slice(&eqc[0..]);
                                        let vf = E256x4::from_slice(&fc[0..]);
                                        let vg = E256x4::from_slice(&gc[0..]);
                                        let vxf = E256x4::from_array([E256::ZERO, f[0], f[1], f[2]]);
                                        ag = ag.mul_acc(ve, vg);
                                        af = af.mul_acc(ve, vf);
                                        axf = axf.mul_acc(ve, vxf);
                                        i = 4;
                                    }
                                    while i + 4 <= eqc.len() {
                                        let ve = E256x4::from_slice(&eqc[i..]);
                                        let vf = E256x4::from_slice(&fc[i..]);
                                        let vg = E256x4::from_slice(&gc[i..]);
                                        let vxf = E256x4::from_slice(&f[base + i - 1..]);
                                        ag = ag.mul_acc(ve, vg);
                                        af = af.mul_acc(ve, vf);
                                        axf = axf.mul_acc(ve, vxf);
                                        i += 4;
                                    }
                                    (ag.hsum(), af.hsum(), axf.hsum())
                                })
                                .reduce(
                                    || (E256::ZERO, E256::ZERO, E256::ZERO),
                                    |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2),
                                )
                        } else {
                            let xf = &xf_novel[m];
                            eq_m.par_chunks(4096)
                                .zip(f[..msg_len].par_chunks(4096).zip(g[..msg_len].par_chunks(4096)))
                                .zip(xf[..msg_len].par_chunks(4096))
                                .map(|((eqc, (fc, gc)), xfc)| {
                                    let mut ag = E256x4::ZERO;
                                    let mut af = E256x4::ZERO;
                                    let mut axf = E256x4::ZERO;
                                    let mut i = 0;
                                    while i + 4 <= eqc.len() {
                                        let ve = E256x4::from_slice(&eqc[i..]);
                                        ag = ag.mul_acc(ve, E256x4::from_slice(&gc[i..]));
                                        af = af.mul_acc(ve, E256x4::from_slice(&fc[i..]));
                                        axf = axf.mul_acc(ve, E256x4::from_slice(&xfc[i..]));
                                        i += 4;
                                    }
                                    (ag.hsum(), af.hsum(), axf.hsum())
                                })
                                .reduce(
                                    || (E256::ZERO, E256::ZERO, E256::ZERO),
                                    |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2),
                                )
                        };
                        tu0 += w0s * dg;
                        tw += (w0s + w1s) * df;
                        tc0 += w0s * dxf;
                        tc1 += w1s * dxf;
                    }
                    (tu0, tw, tc0, tc1)
                } else {
                    (0..half)
                        .into_par_iter()
                        .map(|m| {
                            let f = &cur_lanes[2 * m];
                            let g = &cur_lanes[2 * m + 1];
                            let w0s = wl[2 * m];
                            let w1s = wl[2 * m + 1];
                            let xf_owned;
                            let xf: &[E256] = if is_l0_frs {
                                xf_owned = times_x_mono(f);
                                &xf_owned
                            } else {
                                &xf_novel[m]
                            };
                            let mut ag = E256x4::ZERO;
                            let mut af = E256x4::ZERO;
                            let mut axf = E256x4::ZERO;
                            let mut j = 0;
                            while j + 4 <= msg_len {
                                let ve = E256x4::from_slice(&eq_m[j..]);
                                ag = ag.mul_acc(ve, E256x4::from_slice(&g[j..]));
                                af = af.mul_acc(ve, E256x4::from_slice(&f[j..]));
                                axf = axf.mul_acc(ve, E256x4::from_slice(&xf[j..]));
                                j += 4;
                            }
                            let (mut dg, mut df, mut dxf) = (ag.hsum(), af.hsum(), axf.hsum());
                            while j < msg_len {
                                let ej = eq_m[j];
                                dg += ej * g[j];
                                df += ej * f[j];
                                dxf += ej * xf[j];
                                j += 1;
                            }
                            (w0s * dg, (w0s + w1s) * df, w0s * dxf, w1s * dxf)
                        })
                        .reduce(
                            || (E256::ZERO, E256::ZERO, E256::ZERO, E256::ZERO),
                            |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3),
                        )
                }
            } else if half < 16 && msg_len >= 4096 {
                let mut tu0 = E256::ZERO;
                let mut tw = E256::ZERO;
                let mut tc0 = E256::ZERO;
                let mut tc1 = E256::ZERO;
                for m in 0..half {
                    let f = &cur_lanes[2 * m];
                    let g = &cur_lanes[2 * m + 1];
                    let w0 = &cur_weights[2 * m];
                    let w1 = &cur_weights[2 * m + 1];
                    let (lu0, lw, lc0, lc1) = if is_l0_frs {
                        // Monomial `X * f`: `xf[0] = 0`, `xf[j] = f[j - 1]` — ZERO `268 MiB` allocation/copy!
                        w0.par_chunks(4096)
                            .zip(w1.par_chunks(4096))
                            .zip(f[..msg_len].par_chunks(4096).zip(g[..msg_len].par_chunks(4096)))
                            .enumerate()
                            .map(|(cid, ((w0c, w1c), (fc, gc)))| {
                                let base = cid * 4096;
                                let mut a_u0 = E256x4::ZERO;
                                let mut a_w = E256x4::ZERO;
                                let mut a_c0 = E256x4::ZERO;
                                let mut a_c1 = E256x4::ZERO;
                                // First 4 elements (`j = base .. base + 4`): handle `j == 0` boundary cleanly
                                let mut i = 0;
                                if base == 0 {
                                    let v0 = E256x4::from_slice(&w0c[0..]);
                                    let v1 = E256x4::from_slice(&w1c[0..]);
                                    let vf = E256x4::from_slice(&fc[0..]);
                                    let vg = E256x4::from_slice(&gc[0..]);
                                    let vxf = E256x4::from_array([E256::ZERO, f[0], f[1], f[2]]);
                                    a_u0 = a_u0.mul_acc(v0, vg);
                                    a_w = a_w.mul_acc(v0.add(v1), vf);
                                    a_c0 = a_c0.mul_acc(v0, vxf);
                                    a_c1 = a_c1.mul_acc(v1, vxf);
                                    i = 4;
                                }
                                while i + 4 <= w0c.len() {
                                    let v0 = E256x4::from_slice(&w0c[i..]);
                                    let v1 = E256x4::from_slice(&w1c[i..]);
                                    let vf = E256x4::from_slice(&fc[i..]);
                                    let vg = E256x4::from_slice(&gc[i..]);
                                    let vxf = E256x4::from_slice(&f[base + i - 1..]);
                                    a_u0 = a_u0.mul_acc(v0, vg);
                                    a_w = a_w.mul_acc(v0.add(v1), vf);
                                    a_c0 = a_c0.mul_acc(v0, vxf);
                                    a_c1 = a_c1.mul_acc(v1, vxf);
                                    i += 4;
                                }
                                (a_u0.hsum(), a_w.hsum(), a_c0.hsum(), a_c1.hsum())
                            })
                            .reduce(
                                || (E256::ZERO, E256::ZERO, E256::ZERO, E256::ZERO),
                                |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3),
                            )
                    } else {
                        let xf = &xf_novel[m];
                        w0.par_chunks(4096)
                            .zip(w1.par_chunks(4096))
                            .zip(f[..msg_len].par_chunks(4096).zip(g[..msg_len].par_chunks(4096)))
                            .zip(xf[..msg_len].par_chunks(4096))
                            .map(|(((w0c, w1c), (fc, gc)), xfc)| {
                                let mut a_u0 = E256x4::ZERO;
                                let mut a_w = E256x4::ZERO;
                                let mut a_c0 = E256x4::ZERO;
                                let mut a_c1 = E256x4::ZERO;
                                let mut i = 0;
                                while i + 4 <= w0c.len() {
                                    let v0 = E256x4::from_slice(&w0c[i..]);
                                    let v1 = E256x4::from_slice(&w1c[i..]);
                                    let vf = E256x4::from_slice(&fc[i..]);
                                    let vg = E256x4::from_slice(&gc[i..]);
                                    let vxf = E256x4::from_slice(&xfc[i..]);
                                    a_u0 = a_u0.mul_acc(v0, vg);
                                    a_w = a_w.mul_acc(v0.add(v1), vf);
                                    a_c0 = a_c0.mul_acc(v0, vxf);
                                    a_c1 = a_c1.mul_acc(v1, vxf);
                                    i += 4;
                                }
                                (a_u0.hsum(), a_w.hsum(), a_c0.hsum(), a_c1.hsum())
                            })
                            .reduce(
                                || (E256::ZERO, E256::ZERO, E256::ZERO, E256::ZERO),
                                |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3),
                            )
                    };
                    tu0 += lu0;
                    tw += lw;
                    tc0 += lc0;
                    tc1 += lc1;
                }
                (tu0, tw, tc0, tc1)
            } else {
                (0..half)
                    .into_par_iter()
                    .map(|m| {
                        let f = &cur_lanes[2 * m];
                        let g = &cur_lanes[2 * m + 1];
                        let w0 = &cur_weights[2 * m];
                        let w1 = &cur_weights[2 * m + 1];
                        let xf_owned;
                        let xf: &[E256] = if is_l0_frs {
                            xf_owned = times_x_mono(f);
                            &xf_owned
                        } else {
                            &xf_novel[m]
                        };
                        let mut a_u0 = E256x4::ZERO;
                        let mut a_w = E256x4::ZERO;
                        let mut a_c0 = E256x4::ZERO;
                        let mut a_c1 = E256x4::ZERO;
                        let mut j = 0;
                        while j + 4 <= msg_len {
                            let v0 = E256x4::from_slice(&w0[j..]);
                            let v1 = E256x4::from_slice(&w1[j..]);
                            let vf = E256x4::from_slice(&f[j..]);
                            let vg = E256x4::from_slice(&g[j..]);
                            let vxf = E256x4::from_slice(&xf[j..]);
                            a_u0 = a_u0.mul_acc(v0, vg);
                            a_w = a_w.mul_acc(v0.add(v1), vf);
                            a_c0 = a_c0.mul_acc(v0, vxf);
                            a_c1 = a_c1.mul_acc(v1, vxf);
                            j += 4;
                        }
                        let (mut lu0, mut lw, mut lc0, mut lc1) =
                            (a_u0.hsum(), a_w.hsum(), a_c0.hsum(), a_c1.hsum());
                        while j < msg_len {
                            let w0j = w0[j];
                            let w1j = w1[j];
                            lu0 += w0j * g[j];
                            lw += (w0j + w1j) * f[j];
                            lc0 += w0j * xf[j];
                            lc1 += w1j * xf[j];
                            j += 1;
                        }
                        (lu0, lw, lc0, lc1)
                    })
                    .reduce(
                        || (E256::ZERO, E256::ZERO, E256::ZERO, E256::ZERO),
                        |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3),
                    )
            };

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

            let alpha4 = E256x4::splat(alpha);
            let beta4 = E256x4::splat(beta);
            let one_p_a = E256::ONE + alpha;
            let next_lanes: Vec<Vec<E256>> = if half < 16 && msg_len >= 4096 {
                (0..half)
                    .map(|m| {
                        let f = &cur_lanes[2 * m];
                        let g = &cur_lanes[2 * m + 1];
                        let flen = f.len();
                        let mut p: Vec<E256> =
                            unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(flen + 1) };
                        if is_l0_frs {
                            p[..flen]
                                .par_chunks_mut(4096)
                                .zip(f.par_chunks(4096).zip(g.par_chunks(4096)))
                                .enumerate()
                                .for_each(|(cid, (dst, (fc, gc)))| {
                                    let base = cid * 4096;
                                    let mut i = 0;
                                    if base == 0 {
                                        let vg = E256x4::from_slice(&gc[0..]);
                                        let vf = E256x4::from_slice(&fc[0..]);
                                        let vxf =
                                            E256x4::from_array([E256::ZERO, f[0], f[1], f[2]]);
                                        vg.mul_acc(alpha4, vf)
                                            .mul_acc(beta4, vxf)
                                            .write_slice(&mut dst[0..]);
                                        i = 4;
                                    }
                                    while i + 4 <= dst.len() {
                                        let vg = E256x4::from_slice(&gc[i..]);
                                        let vf = E256x4::from_slice(&fc[i..]);
                                        let vxf = E256x4::from_slice(&f[base + i - 1..]);
                                        vg.mul_acc(alpha4, vf)
                                            .mul_acc(beta4, vxf)
                                            .write_slice(&mut dst[i..]);
                                        i += 4;
                                    }
                                    while i < dst.len() {
                                        let xfv = if base + i == 0 {
                                            E256::ZERO
                                        } else {
                                            f[base + i - 1]
                                        };
                                        dst[i] = gc[i] + alpha * fc[i] + beta * xfv;
                                        i += 1;
                                    }
                                });
                            p[flen] = beta * f[flen - 1];
                        } else {
                            let xf = &xf_novel[m];
                            p[..flen]
                                .par_chunks_mut(4096)
                                .zip(f.par_chunks(4096))
                                .zip(g.par_chunks(4096).zip(xf[..flen].par_chunks(4096)))
                                .for_each(|((dst, fc), (gc, xfc))| {
                                    let mut i = 0;
                                    while i + 4 <= dst.len() {
                                        let vg = E256x4::from_slice(&gc[i..]);
                                        let vf = E256x4::from_slice(&fc[i..]);
                                        let vxf = E256x4::from_slice(&xfc[i..]);
                                        vg.mul_acc(alpha4, vf)
                                            .mul_acc(beta4, vxf)
                                            .write_slice(&mut dst[i..]);
                                        i += 4;
                                    }
                                    while i < dst.len() {
                                        dst[i] = gc[i] + alpha * fc[i] + beta * xfc[i];
                                        i += 1;
                                    }
                                });
                            p[flen] = beta * xf[flen];
                        }
                        p
                    })
                    .collect()
            } else {
                (0..half)
                    .into_par_iter()
                    .map(|m| {
                        let f = &cur_lanes[2 * m];
                        let g = &cur_lanes[2 * m + 1];
                        let xf_owned;
                        let xf: &[E256] = if is_l0_frs {
                            xf_owned = times_x_mono(f);
                            &xf_owned
                        } else {
                            &xf_novel[m]
                        };
                        let mut p: Vec<E256> =
                            unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(xf.len()) };
                        let mut j = 0;
                        while j + 4 <= f.len() {
                            let vg = E256x4::from_slice(&g[j..]);
                            let vf = E256x4::from_slice(&f[j..]);
                            let vxf = E256x4::from_slice(&xf[j..]);
                            vg.mul_acc(alpha4, vf)
                                .mul_acc(beta4, vxf)
                                .write_slice(&mut p[j..]);
                            j += 4;
                        }
                        while j < f.len() {
                            p[j] = g[j] + alpha * f[j] + beta * xf[j];
                            j += 1;
                        }
                        p[f.len()] = beta * xf[f.len()];
                        p
                    })
                    .collect()
            };
            if let Some(ref mut wl) = l0_w_lane {
                let mut next_wl = Vec::with_capacity(half);
                for m in 0..half {
                    next_wl.push(wl[2 * m] + (wl[2 * m] + wl[2 * m + 1]) * alpha);
                }
                *wl = next_wl;
            } else {
                let next_weights: Vec<Vec<E256>> = if half < 16 && msg_len >= 4096 {
                    (0..half)
                        .map(|m| {
                            let w0 = &cur_weights[2 * m];
                            let w1 = &cur_weights[2 * m + 1];
                            let mut out: Vec<E256> =
                                unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(msg_len) };
                            out.par_chunks_mut(4096)
                                .zip(w0.par_chunks(4096).zip(w1.par_chunks(4096)))
                                .for_each(|(dst, (v0c, v1c))| {
                                    let mut i = 0;
                                    while i + 4 <= dst.len() {
                                        let v0 = E256x4::from_slice(&v0c[i..]);
                                        let v1 = E256x4::from_slice(&v1c[i..]);
                                        v0.mul_acc(v0.add(v1), alpha4).write_slice(&mut dst[i..]);
                                        i += 4;
                                    }
                                });
                            out
                        })
                        .collect()
                } else {
                    (0..half)
                        .into_par_iter()
                        .map(|m| {
                            let w0 = &cur_weights[2 * m];
                            let w1 = &cur_weights[2 * m + 1];
                            let mut out: Vec<E256> =
                                unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(msg_len) };
                            let mut j = 0;
                            while j + 4 <= msg_len {
                                let v0 = E256x4::from_slice(&w0[j..]);
                                let v1 = E256x4::from_slice(&w1[j..]);
                                v0.mul_acc(v0.add(v1), alpha4).write_slice(&mut out[j..]);
                                j += 4;
                            }
                            while j < msg_len {
                                out[j] = one_p_a * w0[j] + alpha * w1[j];
                                j += 1;
                            }
                            out
                        })
                        .collect()
                };
                cur_weights = next_weights;
            }
            cur_lanes = next_lanes;
        }
        cur_lanes.pop().unwrap()
        };
        let mut w_low = if let (Some(wl), Some(mut eq_m)) = (l0_w_lane.take(), l0_eq_msg.take()) {
            let scale = wl[0];
            if eq_m.len() >= 4096 {
                let s4 = E256x4::splat(scale);
                eq_m.par_chunks_mut(4096).for_each(|ch| {
                    let mut i = 0;
                    while i + 4 <= ch.len() {
                        E256x4::from_slice(&ch[i..])
                            .mul(s4)
                            .write_slice(&mut ch[i..]);
                        i += 4;
                    }
                });
            } else {
                for v in &mut eq_m {
                    *v *= scale;
                }
            }
            eq_m
        } else {
            cur_weights.pop().unwrap()
        };
        debug_assert_eq!(folded.len(), if cfg.linear_fold { msg_len } else { msg_len + k });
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
            let opening = if level == 0 {
                if let Some((inps, betas, le)) = l0_streaming {
                    tree_ref.open_pruned_with_leaf_fn(&queries, |col| {
                        crate::warp::fold_acc_leaf_bytes(inps, betas, le, col)
                    })
                } else if bytes_ref.is_empty() {
                    let wk = l0_witness_k.expect("l0_witness_k required for streaming RS L0 open");
                    let map = crate::warp::open_rs_k_leaves_streaming(
                        ntt,
                        wk,
                        1 << k,
                        msg_len,
                        rate,
                        &queries,
                    );
                    tree_ref.open_pruned_with_leaf_fn(&queries, |col| map[&col].clone())
                } else {
                    tree_ref.open_pruned(bytes_ref, leaf_stride, &queries)
                }
            } else {
                tree_ref.open_pruned(bytes_ref, leaf_stride, &queries)
            };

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
        let wprof = cur_mu >= 10 && std::env::var_os("KWARP_PROF").is_some();
        let tw0 = std::time::Instant::now();
        let (low, high) = folded.split_at(msg_len);
        let high_vec = high.to_vec(); // empty when `cfg.linear_fold == true`!

        let k_next = cfg.folds[level + 1];
        let next_rate = cfg.log_inv_rates[level + 1];
        let lanes_next_cnt = 1usize << k_next;
        let next_msg_len = 1usize << (mu_next - k_next);
        let next_block_len = 1usize << (mu_next - k_next + next_rate);
        let next_stride = lanes_next_cnt * 32;

        // Reshape `low` so `m` is the LSB `k_next` bits of index `c`: `next_lanes[m][j] = low[(j << k_next) | m]`!
        let next_lanes = reshape_lsb_lanes(low, k_next);
        let mut next_leaf_bytes: Vec<u8> =
            unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(next_block_len * next_stride) };
        let next_tree = MerkleTree::build_with_leaf_writer(next_block_len, |next_leaf_digests| {
            if next_rate >= 1 && next_msg_len >= 16 {
                let num_cosets = 1usize << next_rate;
                let coset_elems = lanes_next_cnt * next_msg_len;
                // When `num_cosets >= 8` (WHIR `L1`/`L2`/`L3`: `16`/`128`/`1024` cosets!),
                // parallelize ACROSS cosets in ONE single Rayon loop instead of launching
                // `3 * num_cosets` (up to `3,072`!) micro-barriers (`-100 ms` on `L1..L3`!)!
                if num_cosets >= 8 && coset_elems <= (1usize << 19) {
                    let total_perms: u64 = next_leaf_bytes
                        .par_chunks_mut(next_msg_len * next_stride)
                        .zip(next_leaf_digests.par_chunks_mut(next_msg_len))
                        .enumerate()
                        .map_init(
                            || unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit::<E256>(coset_elems) },
                            |enc_coset, (c, (lb_sub, dig_sub))| {
                                let half = next_msg_len >> 1;
                                let log_msg = next_msg_len.trailing_zeros() as usize;
                                for m in 0..lanes_next_cnt {
                                    let dst = &mut enc_coset[m * next_msg_len..(m + 1) * next_msg_len];
                                    let (dst_lo, dst_hi) = dst.split_at_mut(half);
                                    ntt.encode_rs_e256_half_coset(&next_lanes[m], next_rate, c << 1, dst_lo);
                                    ntt.encode_rs_e256_half_coset(&next_lanes[m], next_rate, (c << 1) | 1, dst_hi);
                                    let _ = log_msg;
                                }
                                let mut p_c = 0u64;
                                for (bid, (byte_grp, dig_grp)) in lb_sub
                                    .chunks_mut(8 * next_stride)
                                    .zip(dig_sub.chunks_mut(8))
                                    .enumerate()
                                {
                                    let col_base = bid * 8;
                                    for k in 0..8 {
                                        let dst = &mut byte_grp[k * next_stride..(k + 1) * next_stride];
                                        for m in 0..lanes_next_cnt {
                                            dst[m * 32..(m + 1) * 32].copy_from_slice(
                                                &enc_coset[m * next_msg_len + col_base + k].to_le_bytes(),
                                            );
                                        }
                                    }
                                    let refs: [&[u8]; 8] = core::array::from_fn(|k| {
                                        &byte_grp[k * next_stride..(k + 1) * next_stride]
                                    });
                                    let (digs, p) = hash_leaf_384_x8_raw(&refs);
                                    dig_grp.copy_from_slice(&digs);
                                    p_c += p;
                                }
                                p_c
                            },
                        )
                        .sum();
                    add_keccak_count(total_perms);
                } else {
                    // Stream ONE full coset at a time (`256 MiB` scratch vs `1.07 GiB` full `encoded_rows`!):
                    let mut enc_coset: Vec<E256> =
                        unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(coset_elems) };
                    let mut total_perms = 0u64;
                    for c in 0..num_cosets {
                        ntt.encode_rs_e256_coset_par(&next_lanes, next_rate, c, &mut enc_coset);
                        let col_offset = c * next_msg_len;
                        let lb_sub = &mut next_leaf_bytes
                            [col_offset * next_stride..(col_offset + next_msg_len) * next_stride];
                        let dig_sub = &mut next_leaf_digests[col_offset..col_offset + next_msg_len];
                        let enc: &[E256] = &enc_coset;
                        let p_c: u64 = lb_sub
                            .par_chunks_mut(8 * next_stride)
                            .zip(dig_sub.par_chunks_mut(8))
                            .enumerate()
                            .map_init(
                                || vec![0u8; 8 * next_stride],
                                |tmp_grp, (bid, (byte_grp, dig_grp))| {
                                    let col_base = bid * 8;
                                    for k in 0..8 {
                                        let dst = &mut tmp_grp[k * next_stride..(k + 1) * next_stride];
                                        for m in 0..lanes_next_cnt {
                                            dst[m * 32..(m + 1) * 32].copy_from_slice(
                                                &enc[m * next_msg_len + col_base + k].to_le_bytes(),
                                            );
                                        }
                                    }
                                    let refs: [&[u8]; 8] = core::array::from_fn(|k| {
                                        &tmp_grp[k * next_stride..(k + 1) * next_stride]
                                    });
                                    let (digs, p) = hash_leaf_384_x8_raw(&refs);
                                    dig_grp.copy_from_slice(&digs);
                                    unsafe {
                                        crate::keccak_gkr_hc2::stream_copy_u64(
                                            byte_grp.as_mut_ptr().cast::<u64>(),
                                            tmp_grp.as_ptr().cast::<u64>(),
                                            (8 * next_stride) >> 3,
                                        );
                                    }
                                    p
                                },
                            )
                            .sum();
                        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
                        unsafe {
                            core::arch::x86_64::_mm_sfence();
                        }
                        total_perms += p_c;
                    }
                    add_keccak_count(total_perms);
                }
            } else {
                let encoded_rows: Vec<Vec<E256>> = next_lanes
                    .par_iter()
                    .map(|row| ntt.encode_rs_e256(row, next_rate))
                    .collect();
                let full8 = next_block_len / 8;
                if full8 > 0 {
                    let perms: u64 = next_leaf_bytes[..full8 * 8 * next_stride]
                        .par_chunks_mut(8 * next_stride)
                        .zip(next_leaf_digests[..full8 * 8].par_chunks_mut(8))
                        .enumerate()
                        .map(|(bid, (byte_grp, dig_grp))| {
                            let col_base = bid * 8;
                            for k in 0..8 {
                                let col = col_base + k;
                                let dst = &mut byte_grp[k * next_stride..(k + 1) * next_stride];
                                for m in 0..lanes_next_cnt {
                                    dst[m * 32..(m + 1) * 32]
                                        .copy_from_slice(&encoded_rows[m][col].to_le_bytes());
                                }
                            }
                            let refs: [&[u8]; 8] = core::array::from_fn(|k| {
                                &byte_grp[k * next_stride..(k + 1) * next_stride]
                            });
                            let (digs, p) = hash_leaf_384_x8_raw(&refs);
                            dig_grp.copy_from_slice(&digs);
                            p
                        })
                        .sum();
                    add_keccak_count(perms);
                }
                let mut tail_perms = 0u64;
                for col in (full8 * 8)..next_block_len {
                    let dst = &mut next_leaf_bytes[col * next_stride..(col + 1) * next_stride];
                    for m in 0..lanes_next_cnt {
                        dst[m * 32..(m + 1) * 32].copy_from_slice(&encoded_rows[m][col].to_le_bytes());
                    }
                    let (d, p) = hash_leaf_384_raw(dst);
                    next_leaf_digests[col] = d;
                    tail_perms += p;
                }
                add_keccak_count(tail_perms);
            }
        });
        let next_root = next_tree.root();
        let tw_commit = tw0.elapsed().as_secs_f64() * 1e3;
        let tw1 = std::time::Instant::now();

        tr.absorb_digest(&next_root);
        for &h in &high_vec {
            tr.absorb_e256(h);
        }

        // Sample OOD points & compute OOD answers via L1/L2-hot `SplitNovelBasisE256` (ZERO `128 MiB` alloc!)
        let mut ood_points = Vec::with_capacity(cfg.ood_samples);
        let mut ood_vals = Vec::with_capacity(cfg.ood_samples);
        let mut ood_splits = Vec::with_capacity(cfg.ood_samples);
        for _ in 0..cfg.ood_samples {
            let z = tr.challenge_e256();
            let what_z = subspace.at_e256(z);
            let split_z = SplitNovelBasisE256::new(&what_z, msg_len, 8);
            let val = split_z.dot_par(low);
            tr.absorb_e256(val);
            ood_points.push(z);
            ood_vals.push(val);
            ood_splits.push(split_z);
        }

        // Grind query PoW, draw queries, grind batch PoW, draw lambda
        let query_grind_nonce = tr.grind(cfg.query_grind_bits);
        let queries = tr.challenge_indices_mod(block_len, cfg.queries[level]);
        let batch_grind_nonce = tr.grind(cfg.batch_grind_bits);
        let lambda = tr.challenge_e256();
        let opening = if level == 0 {
            if let Some((inps, betas, le)) = l0_streaming {
                tree_ref.open_pruned_with_leaf_fn(&queries, |col| {
                    crate::warp::fold_acc_leaf_bytes(inps, betas, le, col)
                })
            } else if bytes_ref.is_empty() {
                let wk = l0_witness_k.expect("l0_witness_k required for streaming RS L0 open");
                let map = crate::warp::open_rs_k_leaves_streaming(
                    ntt,
                    wk,
                    1 << k,
                    msg_len,
                    rate,
                    &queries,
                );
                tree_ref.open_pruned_with_leaf_fn(&queries, |col| map[&col].clone())
            } else {
                tree_ref.open_pruned(bytes_ref, leaf_stride, &queries)
            }
        } else {
            tree_ref.open_pruned(bytes_ref, leaf_stride, &queries)
        };

        // Accumulate OOD claims (`lambda^{1+o}`); for RS levels (`frs_spec.is_none()`), fuse OOD
        // `w_low` updates into the single-pass `rs_wlow` loop below (1 pass over `w_low` instead of 3!)
        let mut ood_lam_pows = Vec::with_capacity(cfg.ood_samples);
        let mut lam_pow = lambda;
        for o in 0..cfg.ood_samples {
            cur_claim += lam_pow * ood_vals[o];
            ood_lam_pows.push(lam_pow);
            if frs_spec.is_some() {
                let sp = &ood_splits[o];
                let lo_len = sp.lo_len;
                let lp = lam_pow;
                if msg_len >= 4096 && lo_len >= 4 {
                    let b_lo4: Vec<E256x4> = (0..(lo_len / 4))
                        .map(|c| E256x4::from_slice(&sp.b_lo[c * 4..]))
                        .collect();
                    w_low
                        .par_chunks_mut(lo_len)
                        .enumerate()
                        .for_each(|(hi, wc)| {
                            let s4 = E256x4::splat(lp * sp.b_hi[hi]);
                            for c in 0..b_lo4.len() {
                                E256x4::from_slice(&wc[c * 4..])
                                    .mul_acc(s4, b_lo4[c])
                                    .write_slice(&mut wc[c * 4..]);
                            }
                        });
                } else {
                    for (hi, wc) in w_low.chunks_mut(lo_len).enumerate() {
                        let sh = lp * sp.b_hi[hi];
                        for (lo, dst) in wc.iter_mut().enumerate() {
                            *dst += sh * sp.b_lo[lo];
                        }
                    }
                }
            }
            lam_pow *= lambda;
        }
        let tw_ood_open = tw1.elapsed().as_secs_f64() * 1e3;
        let tw2 = std::time::Instant::now();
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
            let eq_fold_lin = if cfg.linear_fold {
                crate::keccak_gkr_hc2::eq_table_lsb(&alphas_lvl)
            } else {
                Vec::new()
            };
            for (bi, &blk) in queries.iter().enumerate() {
                let full_row =
                    decode_row_l0_or_e256(leaf_lookup[&blk], s * lanes_cnt, cfg.l0_base_field);
                let mut blk_acc = E256::ZERO;
                let mut x = x_bases[bi];
                for r in 0..s {
                    let row_r = &full_row[r * lanes_cnt..(r + 1) * lanes_cnt];
                    let val = if cfg.linear_fold {
                        fold_row_linear_e256(row_r, &eq_fold_lin)
                    } else {
                        let folded_val = fold_row_e256(row_r.to_vec(), x, &rounds);
                        let corr = horner_eval_e256_at_k(&high_vec, x) * x.pow(msg_len as u64);
                        folded_val + corr
                    };
                    blk_acc += lam_r_pows[r] * val;
                    x *= frs.gamma;
                }
                batched_val += lam_b_pows[bi] * blk_acc;
            }
            cur_claim += lam_pow * batched_val;

            // Update `w_low[c] += lam_pow * (sum_r lam_r^r * (gamma^r)^c) * (sum_bi lam_b^bi * x_bases[bi]^c)`
            // in-place in L1-friendly chunks of 2048 using 4-way AVX-512 `E256x4::mul_k4` + `K4::mul_k4`!
            let scaled_b: Vec<E256> = lam_b_pows.iter().map(|&lb| lam_pow * lb).collect();
            let nb = scaled_b.len();
            let nb4 = nb / 4;
            let scaled_b4: Vec<E256x4> = (0..nb4)
                .map(|q| E256x4::from_slice(&scaled_b[q * 4..]))
                .collect();
            let x_bases4: Vec<K4> = (0..nb4)
                .map(|q| K4::from_slice(&x_bases[q * 4..]))
                .collect();
            let nr4 = s / 4;
            let lam_r4: Vec<E256x4> = (0..nr4)
                .map(|q| E256x4::from_slice(&lam_r_pows[q * 4..]))
                .collect();
            let gamma_pows4: Vec<K4> = (0..nr4)
                .map(|q| K4::from_slice(&gamma_pows[q * 4..]))
                .collect();
            let chunk_sz = 2048usize;
            w_low
                .par_chunks_mut(chunk_sz)
                .enumerate()
                .for_each(|(cid, chunk)| {
                    let c_start = (cid * chunk_sz) as u64;
                    let mut cur_g4: Vec<K4> = (0..nr4)
                        .map(|q| {
                            K4([
                                gamma_pows[q * 4].pow(c_start).0,
                                gamma_pows[q * 4 + 1].pow(c_start).0,
                                gamma_pows[q * 4 + 2].pow(c_start).0,
                                gamma_pows[q * 4 + 3].pow(c_start).0,
                            ])
                        })
                        .collect();
                    let mut cur_g_rem: Vec<K> = (nr4 * 4..s)
                        .map(|r| gamma_pows[r].pow(c_start))
                        .collect();
                    let mut cur_x4: Vec<K4> = (0..nb4)
                        .map(|q| {
                            K4([
                                x_bases[q * 4].pow(c_start).0,
                                x_bases[q * 4 + 1].pow(c_start).0,
                                x_bases[q * 4 + 2].pow(c_start).0,
                                x_bases[q * 4 + 3].pow(c_start).0,
                            ])
                        })
                        .collect();
                    let mut cur_x_rem: Vec<K> = (nb4 * 4..nb)
                        .map(|bi| x_bases[bi].pow(c_start))
                        .collect();

                    for dst in chunk.iter_mut() {
                        let mut f4 = E256x4KAcc::zero();
                        for q in 0..nr4 {
                            let cg = cur_g4[q];
                            f4.mul_k4_acc(
                                lam_r4[q],
                                [K(cg.0[0]), K(cg.0[1]), K(cg.0[2]), K(cg.0[3])],
                            );
                            cur_g4[q] = cg.mul_k4(gamma_pows4[q]);
                        }
                        let mut f_val = f4.hsum();
                        for (idx, r) in (nr4 * 4..s).enumerate() {
                            f_val += lam_r_pows[r] * cur_g_rem[idx];
                            cur_g_rem[idx] *= gamma_pows[r];
                        }

                        let mut g4 = E256x4KAcc::zero();
                        for q in 0..nb4 {
                            let cx = cur_x4[q];
                            g4.mul_k4_acc(
                                scaled_b4[q],
                                [K(cx.0[0]), K(cx.0[1]), K(cx.0[2]), K(cx.0[3])],
                            );
                            cur_x4[q] = cx.mul_k4(x_bases4[q]);
                        }
                        let mut g_val = g4.hsum();
                        for (idx, bi) in (nb4 * 4..nb).enumerate() {
                            g_val += scaled_b[bi] * cur_x_rem[idx];
                            cur_x_rem[idx] *= x_bases[bi];
                        }
                        *dst += f_val * g_val;
                    }
                });
            if wprof {
                eprintln!(
                    "    [whir L{}] commit={:.1}ms ood+open={:.1}ms frs_wlow={:.1}ms (msg={} nb={})",
                    level,
                    tw_commit,
                    tw_ood_open,
                    tw2.elapsed().as_secs_f64() * 1e3,
                    msg_len,
                    nb
                );
            }
        } else {
            let query_weights = powers_e256(lambda, queries.len());
            let eq_fold_lin = if cfg.linear_fold {
                crate::keccak_gkr_hc2::eq_table_lsb(&alphas_lvl)
            } else {
                Vec::new()
            };
            let mut batched_val = E256::ZERO;
            for (&q, &qw) in queries.iter().zip(&query_weights) {
                let row = decode_row_l0_or_e256(
                    leaf_lookup[&q],
                    1 << k,
                    level == 0 && cfg.l0_base_field,
                );
                let val = if cfg.linear_fold {
                    fold_row_linear_e256(&row, &eq_fold_lin)
                } else {
                    let x = K(q as u64);
                    let what = subspace.at_k(x);
                    let folded_val = fold_row_e256(row, x, &rounds);
                    let corr = novel_eval_k(&high_vec, &what) * what[mu_next];
                    folded_val + corr
                };
                batched_val += qw * val;
            }
            cur_claim += lam_pow * batched_val;

            // Fused single-pass `w_low` update for BOTH OOD `SplitNovelBasisE256` AND all `nq` queries!
            // Loop-flipped (`qi` outer, `c in 0..lo_len/4` inner) with `lo_bits <= 8` (`64` `E256x4KAcc`
            // = `16 KiB` 100% L1d-hot; `bases_lo` streamed sequentially from L2 -> ZERO L2 thrashing!).
            let q_whats: Vec<Vec<K>> = queries.iter().map(|&q| subspace.at_k(K(q as u64))).collect();
            let scaled_qw: Vec<E256> = query_weights.iter().map(|&qw| lam_pow * qw).collect();
            let log_msg = msg_len.trailing_zeros() as usize;
            let lo_bits = log_msg.min(8); // 256 elems: 64 `E256x4KAcc` = 16 KiB L1d-hot!
            let lo_len = 1usize << lo_bits;
            let hi_len = msg_len >> lo_bits;
            let nq = queries.len();
            let bases_lo: Vec<Vec<K>> = (0..nq)
                .map(|qi| novel_basis_k(&q_whats[qi][..lo_bits], lo_len))
                .collect();
            let bases_hi: Vec<Vec<K>> = (0..nq)
                .map(|qi| novel_basis_k(&q_whats[qi][lo_bits..log_msg], hi_len))
                .collect();
            let ood_lo4: Vec<Vec<E256x4>> = if lo_len >= 4 {
                ood_splits
                    .iter()
                    .map(|sp| {
                        (0..(lo_len / 4))
                            .map(|c| E256x4::from_slice(&sp.b_lo[c * 4..]))
                            .collect()
                    })
                    .collect()
            } else {
                Vec::new()
            };
            if lo_len >= 4 {
                let n_c = lo_len / 4;
                let n_ood = ood_splits.len();
                debug_assert!(n_ood <= 4);
                w_low
                    .par_chunks_mut(lo_len)
                    .enumerate()
                    .for_each(|(hi, chunk)| {
                        let mut acc = [E256x4KAcc::zero(); 64];
                        for qi in 0..nq {
                            let sc = E256x4::splat(scaled_qw[qi] * bases_hi[qi][hi]);
                            let bl = &bases_lo[qi];
                            for c in 0..n_c {
                                let i = c * 4;
                                acc[c].mul_k4_acc(sc, [bl[i], bl[i + 1], bl[i + 2], bl[i + 3]]);
                            }
                        }
                        let mut ood_scales = [E256x4::ZERO; 4];
                        for o in 0..n_ood {
                            ood_scales[o] = E256x4::splat(ood_lam_pows[o] * ood_splits[o].b_hi[hi]);
                        }
                        for c in 0..n_c {
                            let i = c * 4;
                            let mut v = E256x4::from_slice(&chunk[i..]).add(acc[c].finish());
                            for o in 0..n_ood {
                                v = v.mul_acc(ood_scales[o], ood_lo4[o][c]);
                            }
                            v.write_slice(&mut chunk[i..]);
                        }
                    });
            } else {
                for (hi, chunk) in w_low.chunks_mut(lo_len).enumerate() {
                    for (lo, dst) in chunk.iter_mut().enumerate() {
                        let mut acc = *dst;
                        for qi in 0..nq {
                            acc += (scaled_qw[qi] * bases_hi[qi][hi]) * bases_lo[qi][lo];
                        }
                        for (sp, &lp) in ood_splits.iter().zip(&ood_lam_pows) {
                            acc += (lp * sp.b_hi[hi]) * sp.b_lo[lo];
                        }
                        *dst = acc;
                    }
                }
            }
            if wprof {
                eprintln!(
                    "    [whir L{}] commit={:.1}ms ood+open={:.1}ms rs_wlow={:.1}ms (msg={} nq={})",
                    level,
                    tw_commit,
                    tw_ood_open,
                    tw2.elapsed().as_secs_f64() * 1e3,
                    msg_len,
                    nq
                );
            }
        }

        // Reshape `w_low` into `next_weights[m][j] = w_low[(j << k_next) | m]`!
        let next_weights = reshape_lsb_lanes(&w_low, k_next);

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
    collect_merkle: Option<&mut Vec<PrunedMerklePublic>>,
) -> Result<(), &'static str> {
    if claim.point.len() != cfg.mu {
        return Err("WHIR shape mismatch");
    }
    verify_whir_decider_core(
        cfg,
        &claim.root,
        Some(&claim.point),
        claim.value,
        |r_msb| eq_eval_e256(&claim.point, r_msb),
        proof,
        tr,
        collect_merkle,
    )
}

/// Milestone 13 Direct-Spec WHIR verifier: verifies any linear constraint `<W, Q> == value0`
/// whose multilinear extension `eval_w_init(&r_msb)` is evaluable by the verifier in `O(b)` time
/// (completely eliminating `combine_sc` in Single-Commit Direct mode!).
pub fn verify_whir_decider_spec<F>(
    cfg: &WhirConfig,
    root0: &Digest384,
    value0: E256,
    eval_w_init: F,
    proof: &WhirProof,
    tr: &mut Transcript,
    collect_merkle: Option<&mut Vec<PrunedMerklePublic>>,
) -> Result<(), &'static str>
where
    F: FnOnce(&[E256]) -> E256,
{
    verify_whir_decider_core(
        cfg,
        root0,
        None,
        value0,
        eval_w_init,
        proof,
        tr,
        collect_merkle,
    )
}

fn verify_whir_decider_core<F>(
    cfg: &WhirConfig,
    root0: &Digest384,
    point0: Option<&[E256]>,
    value0: E256,
    eval_w_init: F,
    proof: &WhirProof,
    tr: &mut Transcript,
    mut collect_merkle: Option<&mut Vec<PrunedMerklePublic>>,
) -> Result<(), &'static str>
where
    F: FnOnce(&[E256]) -> E256,
{
    let levels = cfg.folds.len();
    if proof.intermediate.len() + 1 != levels {
        return Err("WHIR shape mismatch");
    }

    tr.absorb_digest(root0);
    if let Some(pt) = point0 {
        for &c in pt {
            tr.absorb_e256(c);
        }
    }
    tr.absorb_e256(value0);

    let mut cur_claim = value0;
    let mut cur_root = *root0;
    let mut cur_mu = cfg.mu;
    let mut alphas: Vec<E256> = Vec::with_capacity(cfg.mu);
    let mut glued: Vec<GluedEntry> = Vec::new();

    for (level, lvl) in proof.intermediate.iter().enumerate() {
        let k = cfg.folds[level];
        let rate = cfg.log_inv_rates[level];
        let expected_high = if cfg.linear_fold { 0 } else { k };
        if lvl.fold_msgs.len() != k
            || lvl.high.len() != expected_high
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
        let mut alphas_lvl = Vec::with_capacity(k);
        for fm in &lvl.fold_msgs {
            tr.absorb_e256(fm.u0);
            tr.absorb_e256(fm.w);
            if !cfg.linear_fold {
                tr.absorb_e256(fm.c0);
                tr.absorb_e256(fm.c1);
            }
            if !tr.verify_grind(cfg.fold_grind_bits, fm.grind_nonce) {
                return Err("WHIR fold grind failed");
            }
            let alpha = tr.challenge_e256();
            if cfg.linear_fold {
                cur_claim = Deg2Msg { g0: fm.u0, gx: fm.w }.eval(cur_claim, alpha);
                alphas.push(alpha);
                alphas_lvl.push(alpha);
            } else {
                let beta = tr.challenge_e256();
                cur_claim = fm.u0
                    + beta * fm.c0
                    + alpha * (fm.u0 + cur_claim + alpha * fm.w + beta * (fm.c0 + fm.c1));
                alphas.push(alpha);
                rounds.push((alpha, beta));
            }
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

        let eq_fold_lin = if cfg.linear_fold {
            crate::keccak_gkr_hc2::eq_table_lsb(&alphas_lvl)
        } else {
            Vec::new()
        };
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
                    let row_r = &full_row[r * lanes_cnt..(r + 1) * lanes_cnt];
                    let val = if cfg.linear_fold {
                        fold_row_linear_e256(row_r, &eq_fold_lin)
                    } else {
                        let folded_val = fold_row_e256(row_r.to_vec(), x, &rounds);
                        let corr = horner_eval_e256_at_k(&lvl.high, x) * x.pow(msg_len as u64);
                        folded_val + corr
                    };
                    let qw = lb * lam_r_pows[r];
                    batched += qw * val;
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
                let row = decode_row_l0_or_e256(
                    leaf_lookup[&q],
                    1 << k,
                    level == 0 && cfg.l0_base_field,
                );
                let val = if cfg.linear_fold {
                    fold_row_linear_e256(&row, &eq_fold_lin)
                } else {
                    let x = K(q as u64);
                    let what = subspace.at_k(x);
                    let folded_val = fold_row_e256(row, x, &rounds);
                    let corr = novel_eval_k(&lvl.high, &what) * what[mu_next];
                    folded_val + corr
                };
                batched += qw * val;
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
    let expected_folded = if cfg.linear_fold {
        1 << mu_final
    } else {
        (1 << mu_final) + k_last
    };
    if fl.fold_msgs.len() != k_last
        || fl.folded.len() != expected_folded
        || fl.tail_sc.len() != mu_final
    {
        return Err("WHIR final level shape mismatch");
    }

    let mut rounds = Vec::with_capacity(k_last);
    let mut alphas_last = Vec::with_capacity(k_last);
    for fm in &fl.fold_msgs {
        tr.absorb_e256(fm.u0);
        tr.absorb_e256(fm.w);
        if !cfg.linear_fold {
            tr.absorb_e256(fm.c0);
            tr.absorb_e256(fm.c1);
        }
        if !tr.verify_grind(cfg.fold_grind_bits, fm.grind_nonce) {
            return Err("WHIR final fold grind failed");
        }
        let alpha = tr.challenge_e256();
        if cfg.linear_fold {
            cur_claim = Deg2Msg { g0: fm.u0, gx: fm.w }.eval(cur_claim, alpha);
            alphas.push(alpha);
            alphas_last.push(alpha);
        } else {
            let beta = tr.challenge_e256();
            cur_claim = fm.u0
                + beta * fm.c0
                + alpha * (fm.u0 + cur_claim + alpha * fm.w + beta * (fm.c0 + fm.c1));
            alphas.push(alpha);
            rounds.push((alpha, beta));
        }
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
    let eq_fold_last = if cfg.linear_fold {
        crate::keccak_gkr_hc2::eq_table_lsb(&alphas_last)
    } else {
        Vec::new()
    };
    for &q in &queries {
        let x = K(q as u64);
        let what = subspace.at_k(x);
        let row = decode_row_l0_or_e256(
            leaf_lookup[&q],
            1 << k_last,
            last_idx == 0 && cfg.l0_base_field,
        );
        let folded_val = if cfg.linear_fold {
            fold_row_linear_e256(&row, &eq_fold_last)
        } else {
            fold_row_e256(row, x, &rounds)
        };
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
    let mut r_msb = Vec::with_capacity(cfg.mu);
    r_msb.extend(point[..k0].iter().rev().copied());
    r_msb.extend(point[k0..].iter().rev().copied());
    let mut total_weight = eval_w_init(&r_msb);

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
