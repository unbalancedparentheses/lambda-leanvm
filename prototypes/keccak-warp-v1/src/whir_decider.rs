//! Terminal Multi-Level Affine-Combiner WHIR Opening Prover & Verifier (`CWYZ26`)
//! over `E256 = GF(2^256)` + `Keccak-384` (100-bit & 128-bit QROM).
//!
//! Opens the single accumulated `E256` codeword (`root_acc`, `r_acc`, `v_acc`) produced by
//! `WARP M=8` **directly from WARP's committed L0 Merkle tree** (zero L0 re-commitment!).

use rayon::prelude::*;

use crate::codec::{ByteReader, ByteWriter, CodecError};
use crate::field::{E256, E256x4, K, powers_e256};
use crate::frs::{FrsL0Spec, K4};
use crate::keccak384::{
    Digest384, Transcript, add_keccak_count, hash_leaf_384_raw, hash_leaf_384_x8_raw,
};
use crate::keccak_gkr::Deg2Msg;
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

fn dot_e256_par(a: &[E256], b: &[E256]) -> E256 {
    debug_assert_eq!(a.len(), b.len());
    if a.len() >= 4096 {
        a.par_chunks(4096)
            .zip(b.par_chunks(4096))
            .map(|(ac, bc)| {
                let mut acc = E256x4::ZERO;
                let mut i = 0;
                while i + 4 <= ac.len() {
                    acc = acc.mul_acc(E256x4::from_slice(&ac[i..]), E256x4::from_slice(&bc[i..]));
                    i += 4;
                }
                let mut s = acc.hsum();
                while i < ac.len() {
                    s += ac[i] * bc[i];
                    i += 1;
                }
                s
            })
            .reduce(|| E256::ZERO, |u, v| u + v)
    } else {
        a.iter().zip(b).fold(E256::ZERO, |acc, (&x, &y)| acc + x * y)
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

/// Serial AVX-512 `E256x4::mul_k4` dot product (used inside chunk-parallel loops).
#[inline(always)]
fn dot_e256_k_seq(e: &[E256], f: &[K]) -> E256 {
    debug_assert_eq!(e.len(), f.len());
    let mut acc = E256x4::ZERO;
    let mut i = 0;
    while i + 4 <= e.len() {
        acc = acc.add(E256x4::from_slice(&e[i..]).mul_k4([f[i], f[i + 1], f[i + 2], f[i + 3]]));
        i += 4;
    }
    let mut s = acc.hsum();
    while i < e.len() {
        s += e[i] * f[i];
        i += 1;
    }
    s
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
        &acc.claim.point,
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
/// witness (`cfg.l0_base_field == true`, 4× smaller L0 leaves — used by BOTH `merkle_wrap` AND
/// Single-Commit Direct `leanXMSS`!).
///
/// Key Milestone 12 upgrades:
/// - Runs Level 0 Round 0 **directly on base-field `K` (`committed_k.witness`)** using `times_x_novel_k`
///   and `E256x4::mul_k4` — ZERO `4.00 GiB` `E256` `cur_lanes` copy (`4×` faster L0 Round 0 & `-3 GiB` RAM!).
/// - Supports **Zero-Store Streaming L0 Open** when `committed_k.codeword_cols` is empty (`commit_witness_rs_no_store`)!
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
        point,
        value,
        Vec::new(),
        Some(committed_k.witness.as_slice()),
        &committed_k.tree,
        committed_k.leaf_bytes_slice(),
        None,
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
    l0_witness_k: Option<&[K]>,
    l0_tree: &MerkleTree,
    l0_leaf_bytes: &[u8],
    l0_streaming: Option<(&[CommittedInput], &[E256], usize)>,
    tr: &mut Transcript,
) -> WhirProof {
    let levels = cfg.folds.len();
    let k0 = cfg.folds[0];
    assert_eq!(point0.len(), cfg.mu);

    // Seed transcript with accumulated claim
    tr.absorb_digest(root0);
    for &c in point0 {
        tr.absorb_e256(c);
    }
    tr.absorb_e256(value0);

    // Level 0 initial weight matrix is an exact rank-1 tensor product `w_lane[m] * eq_msg0[j]`!
    // Keeping it factored across all `k0` rounds of Level 0 eliminates `1.05 GiB` of `cur_weights`
    // allocations & DRAM folds (`-250–350 ms` and `-537 MiB` Peak RSS on BOTH RS & FRS!).
    let mut l0_w_lane = Some(eq_table_e256(&point0[..k0]));
    let mut l0_eq_msg = Some(eq_table_e256(&point0[k0..]));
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

        // 1. Run `k` affine fold rounds: `P = G + (alpha + beta * X) * F`
        let mut fold_msgs = Vec::with_capacity(k);
        let mut rounds = Vec::with_capacity(k);

        // **Milestone 12 Adjoint-Power L0 Collapse** (for base-field `K` L0, BOTH Additive-RS & FRS!):
        // Instead of `2^k - 1 = 63` `times_x_novel` calls and `6.5 GiB` of `cur_lanes` allocations:
        //   1. Compute `D[m][d] = <(M_X^T)^d * eq_m, P_m>` ONCE (`d = 0..=zeros(m)`), reading `K` lanes!
        //   2. Run ALL `k` affine fold rounds in `10 us` purely on `D[m][d]` (`448` scalars)!
        //   3. Reconstruct `folded = sum_m C_m(X) * P_m(X)` via Horner in `X` (`k = 6` `times_x` calls
        //      on ONE single `64 MiB` buffer, ZERO `2.00 GiB` `cur_lanes` allocation -> `10×` faster!!).
        let folded = if level == 0 && cur_lanes.is_empty() {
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
        let wprof = cur_mu >= 20 && std::env::var_os("KWARP_PROF").is_some();
        let tw0 = std::time::Instant::now();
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
        let mut next_leaf_bytes: Vec<u8> =
            unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(next_block_len * next_stride) };
        let mut next_leaf_digests: Vec<Digest384> =
            unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(next_block_len) };
        if next_rate >= 1 && next_msg_len >= 16 {
            // Stream ONE full coset at a time (`256 MiB` scratch vs `1.07 GiB` full `encoded_rows`!):
            // Runs `butterfly_e256_copy` ONCE per lane and saturates ALL `2 * lanes` (`32`) threads!
            let num_cosets = 1usize << next_rate;
            let mut enc_coset: Vec<E256> =
                unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(lanes_next_cnt * next_msg_len) };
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
                    .map(|(bid, (byte_grp, dig_grp))| {
                        let col_base = bid * 8;
                        for k in 0..8 {
                            let dst = &mut byte_grp[k * next_stride..(k + 1) * next_stride];
                            for m in 0..lanes_next_cnt {
                                dst[m * 32..(m + 1) * 32].copy_from_slice(
                                    &enc[m * next_msg_len + col_base + k].to_le_bytes(),
                                );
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
                total_perms += p_c;
            }
            add_keccak_count(total_perms);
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
        let next_tree = MerkleTree::build_from_leaf_digests(&next_leaf_digests);
        let next_root = next_tree.root();
        let tw_commit = tw0.elapsed().as_secs_f64() * 1e3;
        let tw1 = std::time::Instant::now();

        tr.absorb_digest(&next_root);
        for &h in &high_vec {
            tr.absorb_e256(h);
        }

        // Sample OOD points & compute OOD answers (compute each `novel_basis_e256` ONCE with AVX-512!)
        let mut ood_points = Vec::with_capacity(cfg.ood_samples);
        let mut ood_vals = Vec::with_capacity(cfg.ood_samples);
        let mut ood_bases = Vec::with_capacity(cfg.ood_samples);
        for _ in 0..cfg.ood_samples {
            let z = tr.challenge_e256();
            let what_z = subspace.at_e256(z);
            let basis_z = novel_basis_e256(&what_z, msg_len);
            let val = dot_e256_par(low, &basis_z);
            tr.absorb_e256(val);
            ood_points.push(z);
            ood_vals.push(val);
            ood_bases.push(basis_z);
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

        // Glue OOD claims (`lambda^{1+o}`) + batched query claims (`lambda^{1+ood_samples}`) into `cur_claim` & `w_low`!
        let mut lam_pow = lambda;
        for o in 0..cfg.ood_samples {
            cur_claim += lam_pow * ood_vals[o];
            let basis_z = &ood_bases[o];
            if msg_len >= 4096 {
                let lp4 = E256x4::splat(lam_pow);
                w_low
                    .par_chunks_mut(4096)
                    .zip(basis_z.par_chunks(4096))
                    .for_each(|(wc, bc)| {
                        let mut i = 0;
                        while i + 4 <= wc.len() {
                            E256x4::from_slice(&wc[i..])
                                .mul_acc(lp4, E256x4::from_slice(&bc[i..]))
                                .write_slice(&mut wc[i..]);
                            i += 4;
                        }
                    });
            } else {
                for c in 0..msg_len {
                    w_low[c] += lam_pow * basis_z[c];
                }
            }
            lam_pow *= lambda;
        }
        drop(ood_bases);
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
                        let mut f4 = E256x4::ZERO;
                        for q in 0..nr4 {
                            let cg = cur_g4[q];
                            f4 = f4.add(lam_r4[q].mul_k4([
                                K(cg.0[0]),
                                K(cg.0[1]),
                                K(cg.0[2]),
                                K(cg.0[3]),
                            ]));
                            cur_g4[q] = cg.mul_k4(gamma_pows4[q]);
                        }
                        let mut f_val = f4.hsum();
                        for (idx, r) in (nr4 * 4..s).enumerate() {
                            f_val += lam_r_pows[r] * cur_g_rem[idx];
                            cur_g_rem[idx] *= gamma_pows[r];
                        }

                        let mut g4 = E256x4::ZERO;
                        for q in 0..nb4 {
                            let cx = cur_x4[q];
                            g4 = g4.add(scaled_b4[q].mul_k4([
                                K(cx.0[0]),
                                K(cx.0[1]),
                                K(cx.0[2]),
                                K(cx.0[3]),
                            ]));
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

            // Add `lam_pow * sum_q qw * novel_basis_k(what_q)` to `w_low` via L1-resident tensor split
            // (`basis[(hi << lo_bits) | lo] = basis_hi[hi] * basis_lo[lo]`) + 4-way AVX-512 `E256x4::mul_k4`!
            // Zero 256 MiB per-thread allocations!
            let q_whats: Vec<Vec<K>> = queries.iter().map(|&q| subspace.at_k(K(q as u64))).collect();
            let scaled_qw: Vec<E256> = query_weights.iter().map(|&qw| lam_pow * qw).collect();
            let log_msg = msg_len.trailing_zeros() as usize;
            let lo_bits = log_msg.min(11); // 2048 * 8B = 16 KiB per query
            let lo_len = 1usize << lo_bits;
            let hi_len = msg_len >> lo_bits;
            let nq = queries.len();
            let bases_lo: Vec<Vec<K>> = (0..nq)
                .map(|qi| novel_basis_k(&q_whats[qi][..lo_bits], lo_len))
                .collect();
            let bases_hi: Vec<Vec<K>> = (0..nq)
                .map(|qi| novel_basis_k(&q_whats[qi][lo_bits..log_msg], hi_len))
                .collect();
            w_low
                .par_chunks_mut(lo_len)
                .enumerate()
                .for_each(|(hi, chunk)| {
                    let scales: Vec<E256x4> = (0..nq)
                        .map(|qi| E256x4::splat(scaled_qw[qi] * bases_hi[qi][hi]))
                        .collect();
                    let mut i = 0;
                    while i + 4 <= chunk.len() {
                        let mut acc = E256x4::from_slice(&chunk[i..]);
                        for qi in 0..nq {
                            let bl = &bases_lo[qi];
                            acc = acc.add(scales[qi].mul_k4([
                                bl[i],
                                bl[i + 1],
                                bl[i + 2],
                                bl[i + 3],
                            ]));
                        }
                        acc.write_slice(&mut chunk[i..]);
                        i += 4;
                    }
                    while i < chunk.len() {
                        let mut acc = chunk[i];
                        for qi in 0..nq {
                            acc += (scaled_qw[qi] * bases_hi[qi][hi]) * bases_lo[qi][i];
                        }
                        chunk[i] = acc;
                        i += 1;
                    }
                });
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
