//! Lin-Chung-Han Additive NTT (novel polynomial basis) over `K = GF(2^64)` and `E256 = GF(2^256)`.
//!
//! Matches leanVM's additive subspace hierarchy `V_0 = {0}, V_i = span(1, x, ..., x^(i-1))`
//! so that `Enc_{kappa, r}(f)` evaluates the novel-basis polynomial `P_f(X) = sum_c f_c X_c(X)`
//! on the additive domain `D = { K(0), K(1), ..., K(2^(kappa+r) - 1) }`.
//!
//! Crucially, `Enc` is `E256`-linear:
//!   `Enc(sum_j beta_j * f_j) == sum_j beta_j * Enc(f_j)`
//! which enables WARP's zero-NTT linear codeword accumulation!

use crate::field::{E256, K};

/// Precomputed normalized subspace evaluation constants for additive NTT up to `max_log_n`.
pub struct AdditiveNtt {
    pub max_log_n: usize,
    /// `twiddles[level]` holds `W_level(shift) / W_level(2^level)` for `shift` in each coset.
    /// Specifically, for level `i` (0..max_log_n), `roots[i] = W_i(2^i)` and
    /// `coset_evals[i][j]` is `What_i(j * 2^(i+1))` for `j < 2^(max_log_n - 1 - i)`.
    coset_evals: Vec<Vec<K>>,
}

/// Compute `W_i(2^i)` for `i = 0..=max_log_n` (identical to `leanVM`'s `subspace_roots`).
pub fn subspace_roots(log_n: usize) -> Vec<K> {
    let mut roots = vec![K::ONE];
    let mut layer: Vec<K> = (1..=log_n).map(|i| K(1u64 << i)).collect();
    for _ in 0..log_n {
        let root = *roots.last().unwrap();
        for v in &mut layer {
            *v = v.square() + root * *v;
        }
        roots.push(layer.remove(0));
    }
    roots
}

impl AdditiveNtt {
    /// Build additive NTT tables for domains up to `2^max_log_n` (requires `max_log_n <= 28`).
    pub fn new(max_log_n: usize) -> Self {
        assert!(max_log_n <= 28);
        // Basis elements at level i: image of {2^(i+1), ..., 2^(max_log_n-1)} under What_i.
        // We compute recursively using the subspace polynomial map W_{i+1}(x) = W_i(x)^2 + W_i(2^i)*W_i(x).
        let mut cur_basis: Vec<K> = (0..max_log_n).map(|i| K(1u64 << i)).collect();
        let mut coset_evals = Vec::with_capacity(max_log_n);

        for _level in 0..max_log_n {
            let pivot = cur_basis[0];
            let pivot_inv = pivot.inv();
            let rem = cur_basis.len() - 1;
            // Normalized images of remaining basis vectors: b_j = W_level(2^(level+1+j)) / pivot
            let norm_basis: Vec<K> = cur_basis[1..].iter().map(|&v| v * pivot_inv).collect();

            // Span of `norm_basis` gives `What_level(j * 2^(level+1))` for all `j < 2^rem`
            let mut evals = vec![K::ZERO; 1 << rem];
            for (bit, &nb) in norm_basis.iter().enumerate() {
                let half = 1 << bit;
                for j in 0..half {
                    evals[half + j] = evals[j] + nb;
                }
            }
            coset_evals.push(evals);

            // Advance `cur_basis` to level + 1: v -> v^2 + pivot * v (dropping pivot, which maps to 0)
            cur_basis = cur_basis[1..]
                .iter()
                .map(|&v| v.square() + pivot * v)
                .collect();
        }

        Self {
            max_log_n,
            coset_evals,
        }
    }

    /// Forward additive NTT in-place over `K` on `data` of length `2^log_n` (`log_n <= max_log_n`).
    /// Converts novel-basis coefficients `f_0..f_{N-1}` into evaluations `P_f(K(0))..P_f(K(N-1))`.
    pub fn forward_k(&self, data: &mut [K]) {
        let n = data.len();
        assert!(n.is_power_of_two());
        let log_n = n.trailing_zeros() as usize;
        assert!(log_n <= self.max_log_n);
        if log_n == 0 {
            return;
        }
        // Top-down butterflies from level `log_n - 1` down to `0`
        for level in (0..log_n).rev() {
            let half = 1 << level;
            let step = half << 1;
            let num_blocks = n >> (level + 1);
            let tws = &self.coset_evals[level];
            for block in 0..num_blocks {
                let tw = tws[block];
                let base = block * step;
                if tw == K::ZERO {
                    for j in 0..half {
                        let u = data[base + j];
                        let v = data[base + half + j];
                        data[base + half + j] = u + v;
                    }
                } else {
                    for j in 0..half {
                        let u = data[base + j];
                        let v = data[base + half + j];
                        let t = u + v * tw;
                        data[base + j] = t;
                        data[base + half + j] = t + v;
                    }
                }
            }
        }
    }

    /// Forward additive NTT in-place over `E256` on `data` of length `2^log_n`.
    pub fn forward_e256(&self, data: &mut [E256]) {
        let n = data.len();
        assert!(n.is_power_of_two());
        let log_n = n.trailing_zeros() as usize;
        assert!(log_n <= self.max_log_n);
        if log_n == 0 {
            return;
        }
        for level in (0..log_n).rev() {
            let half = 1 << level;
            let step = half << 1;
            let num_blocks = n >> (level + 1);
            let tws = &self.coset_evals[level];
            for block in 0..num_blocks {
                let tw = tws[block];
                let base = block * step;
                if tw == K::ZERO {
                    for j in 0..half {
                        let u = data[base + j];
                        let v = data[base + half + j];
                        data[base + half + j] = u + v;
                    }
                } else {
                    for j in 0..half {
                        let u = data[base + j];
                        let v = data[base + half + j];
                        let t = u + v * tw;
                        data[base + j] = t;
                        data[base + half + j] = t + v;
                    }
                }
            }
        }
    }

    /// Encode a message of length `2^log_msg` at rate `2^-log_inv_rate` into a codeword of length
    /// `2^(log_msg + log_inv_rate)` over `K`.
    pub fn encode_rs_k(&self, msg: &[K], log_inv_rate: usize) -> Vec<K> {
        assert!(msg.len().is_power_of_two());
        let n = msg.len() << log_inv_rate;
        let mut out = vec![K::ZERO; n];
        out[..msg.len()].copy_from_slice(msg);
        self.forward_k(&mut out);
        out
    }

    /// Encode a message of length `2^log_msg` at rate `2^-log_inv_rate` over `E256`.
    pub fn encode_rs_e256(&self, msg: &[E256], log_inv_rate: usize) -> Vec<E256> {
        assert!(msg.len().is_power_of_two());
        let n = msg.len() << log_inv_rate;
        let mut out = vec![E256::ZERO; n];
        out[..msg.len()].copy_from_slice(msg);
        self.forward_e256(&mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::E128;

    fn direct_novel_eval(coeffs: &[K], x: K, log_n: usize) -> K {
        let roots = subspace_roots(log_n);
        let invs: Vec<K> = roots.iter().map(|r| r.inv()).collect();
        let mut basis_val = x;
        let mut what = Vec::with_capacity(log_n);
        for (&r, &inv) in roots.iter().zip(&invs).take(log_n) {
            what.push(basis_val * inv);
            basis_val = basis_val.square() + r * basis_val;
        }
        let mut basis = vec![K::ONE];
        for &w in &what {
            let doubled: Vec<K> = basis.iter().map(|&b| b * w).collect();
            basis.extend(doubled);
        }
        coeffs
            .iter()
            .zip(&basis)
            .fold(K::ZERO, |acc, (&c, &b)| acc + c * b)
    }

    #[test]
    fn additive_ntt_matches_direct_novel_basis_and_is_e256_linear() {
        let ntt = AdditiveNtt::new(10);
        let msg_len = 1 << 6;
        let rate_exp = 2;
        let n = msg_len << rate_exp;
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let msg1: Vec<K> = (0..msg_len).map(|_| K(next())).collect();
        let msg2: Vec<K> = (0..msg_len).map(|_| K(next())).collect();
        let cw1 = ntt.encode_rs_k(&msg1, rate_exp);
        let cw2 = ntt.encode_rs_k(&msg2, rate_exp);

        // Bit-exact check vs direct novel-basis evaluation on all N points
        for x in 0..n {
            assert_eq!(cw1[x], direct_novel_eval(&msg1, K(x as u64), 8));
        }

        // E256-linearity check (core WARP invariant!)
        let a = E256::new(E128::new(next(), next()), E128::new(next(), next()));
        let b = E256::new(E128::new(next(), next()), E128::new(next(), next()));
        let comb_msg: Vec<E256> = msg1
            .iter()
            .zip(&msg2)
            .map(|(&u, &v)| a * u + b * v)
            .collect();
        let comb_cw = ntt.encode_rs_e256(&comb_msg, rate_exp);
        for x in 0..n {
            assert_eq!(comb_cw[x], a * cw1[x] + b * cw2[x]);
        }
    }
}
