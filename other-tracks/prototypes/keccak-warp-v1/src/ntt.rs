//! Lin-Chung-Han Additive NTT (novel polynomial basis) over `K = GF(2^64)` and `E256 = GF(2^256)`.
//!
//! Matches leanVM's additive subspace hierarchy `V_0 = {0}, V_i = span(1, x, ..., x^(i-1))`
//! so that `Enc_{kappa, r}(f)` evaluates the novel-basis polynomial `P_f(X) = sum_c f_c X_c(X)`
//! on the additive domain `D = { K(0), K(1), ..., K(2^(kappa+r) - 1) }`.
//!
//! Crucially, `Enc` is `E256`-linear:
//!   `Enc(sum_j beta_j * f_j) == sum_j beta_j * Enc(f_j)`
//! which enables WARP's zero-NTT linear codeword accumulation!

use crate::field::{E256, E256x4, K};
use crate::frs::K4;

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

    /// Cache-blocked 4-way AVX-512 `VPCLMULQDQ` forward additive NTT in-place over `K` on `data`.
    /// Once a sub-block fits in Zen-5 L1d (`<= 4096` `K` = `32 KiB`), finishes all remaining
    /// levels inside L1d with zero DRAM traffic!
    pub fn forward_k(&self, data: &mut [K]) {
        let n = data.len();
        assert!(n.is_power_of_two());
        let log_n = n.trailing_zeros() as usize;
        assert!(log_n <= self.max_log_n);
        if log_n == 0 {
            return;
        }
        const L1_LOG: usize = 12; // 4096 * 8B = 32 KiB (< 48 KiB Zen-5 L1d!)
        // Outer levels above L1_LOG
        for level in (L1_LOG.min(log_n)..log_n).rev() {
            let half = 1 << level;
            let step = half << 1;
            let num_blocks = n >> (level + 1);
            let tws = &self.coset_evals[level];
            for block in 0..num_blocks {
                let tw = tws[block];
                let base = block * step;
                let (lo, hi) = data[base..base + step].split_at_mut(half);
                butterfly_k_slice(lo, hi, tw);
            }
        }
        // Inner L1-resident levels: finish each `2^inner_log` block completely while hot in L1d!
        let inner_log = log_n.min(L1_LOG);
        let blk_len = 1usize << inner_log;
        let num_l1_blocks = n >> inner_log;
        for b_idx in 0..num_l1_blocks {
            let blk = &mut data[b_idx * blk_len..(b_idx + 1) * blk_len];
            self.finish_l1_block_k(blk, inner_log, b_idx);
        }
    }

    /// Finish a single L1-resident block of length `1 << inner_log` (`<= 4096` `K`s),
    /// fusing the bottom 3 levels (`level = 2, 1, 0`) into a single 16-wide AVX-512 `VPCLMULQDQ` pass!
    #[inline(always)]
    fn finish_l1_block_k(&self, blk: &mut [K], inner_log: usize, b_idx: usize) {
        let l1_len = 1usize << inner_log;
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))]
        let stop_level = if inner_log >= 4 { 3 } else { 0 };
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        )))]
        let stop_level = 0usize;

        for level in (stop_level..inner_log).rev() {
            let half = 1 << level;
            let step = half << 1;
            let sub_blocks = l1_len >> (level + 1);
            let tw_offset = b_idx << (inner_log - 1 - level);
            let tws = &self.coset_evals[level];
            for sb in 0..sub_blocks {
                let tw = tws[tw_offset + sb];
                let base = sb * step;
                let (lo, hi) = blk[base..base + step].split_at_mut(half);
                butterfly_k_slice(lo, hi, tw);
            }
        }
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))]
        if stop_level == 3 {
            let off2 = b_idx << (inner_log - 3);
            let off1 = b_idx << (inner_log - 2);
            let off0 = b_idx << (inner_log - 1);
            unsafe {
                butterfly_k_bottom3_avx512(
                    blk,
                    &self.coset_evals[2][off2..],
                    &self.coset_evals[1][off1..],
                    &self.coset_evals[0][off0..],
                );
            }
        }
    }

    /// Cache-blocked 4-way AVX-512 `VPCLMULQDQ` forward additive NTT in-place over `E256` on `data`.
    pub fn forward_e256(&self, data: &mut [E256]) {
        let n = data.len();
        assert!(n.is_power_of_two());
        let log_n = n.trailing_zeros() as usize;
        assert!(log_n <= self.max_log_n);
        if log_n == 0 {
            return;
        }
        const L1_LOG: usize = 10; // 1024 * 32B = 32 KiB (< 48 KiB Zen-5 L1d!)
        for level in (L1_LOG.min(log_n)..log_n).rev() {
            let half = 1 << level;
            let step = half << 1;
            let num_blocks = n >> (level + 1);
            let tws = &self.coset_evals[level];
            for block in 0..num_blocks {
                let tw = tws[block];
                let base = block * step;
                let (lo, hi) = data[base..base + step].split_at_mut(half);
                butterfly_e256_slice(lo, hi, tw);
            }
        }
        let inner_log = log_n.min(L1_LOG);
        let blk_len = 1usize << inner_log;
        let num_l1_blocks = n >> inner_log;
        for b_idx in 0..num_l1_blocks {
            let blk = &mut data[b_idx * blk_len..(b_idx + 1) * blk_len];
            for level in (0..inner_log).rev() {
                let half = 1 << level;
                let step = half << 1;
                let sub_blocks = blk_len >> (level + 1);
                let tw_offset = b_idx << (inner_log - 1 - level);
                let tws = &self.coset_evals[level];
                for sb in 0..sub_blocks {
                    let tw = tws[tw_offset + sb];
                    let base = sb * step;
                    let (lo, hi) = blk[base..base + step].split_at_mut(half);
                    butterfly_e256_slice(lo, hi, tw);
                }
            }
        }
    }

    /// Encode ONE half-coset `hc = (c << 1) | half_bit` (length `msg.len() / 2`) of `encode_rs_k(msg, log_inv_rate)`
    /// directly into `out_half`, fusing the initial copy+top butterfly DIRECTLY into the 4-level L1d-fused
    /// top pass when `log_msg - 1 in 17..=20` (eliminating `4.0 GiB` of DRAM round-trips at `mu = 27`!).
    pub fn encode_rs_k_half_coset(
        &self,
        msg: &[K],
        log_inv_rate: usize,
        hc: usize,
        out_half: &mut [K],
    ) {
        assert!(log_inv_rate >= 1 && msg.len().is_power_of_two() && msg.len() >= 2);
        let msg_len = msg.len();
        let half = msg_len >> 1;
        assert_eq!(out_half.len(), half);
        let log_msg = msg_len.trailing_zeros() as usize;
        let c = hc >> 1;
        let half_bit = hc & 1;
        let (msg_lo, msg_hi) = msg.split_at(half);
        // `dst_lo = msg_lo + msg_hi * tw`, `dst_hi = dst_lo + msg_hi = msg_lo + msg_hi * (tw + 1)`!
        let top_tw = if half_bit == 0 {
            self.coset_evals[log_msg - 1][c]
        } else {
            self.coset_evals[log_msg - 1][c] + K::ONE
        };
        let start_log = log_msg - 1;
        const L2_LOG: usize = 16;
        if start_log > L2_LOG && start_log <= L2_LOG + 4 {
            // Fused 1+d level L1d pass (`d in 1..=4`, `<= 16` slices of `64` `K` = `8 KiB` in L1d!):
            // reads `(msg_lo, msg_hi)` directly into `tile_buf`, runs `top_tw` + `d` butterfly levels
            // in L1d, and writes `out_half` ONCE before running L2/L1 sub-blocks!
            self.fused_copy_top_levels_k(msg_lo, msg_hi, top_tw, out_half, start_log, hc);
            self.finish_l2_l1_blocks_k(out_half, start_log, hc);
        } else {
            butterfly_k_copy_one(msg_lo, msg_hi, out_half, top_tw);
            self.forward_k_coset_sub(out_half, start_log, hc);
        }
    }

    /// Milestone 13 Pruned Sparse Subtree Additive NTT:
    /// Evaluates `encode_rs_k_half_coset(msg, log_inv_rate, hc)` ONLY at the sorted local column indices
    /// `sorted_local_cols` (`0..msg.len()/2`), pruning `90–98%` of all lower butterfly subtrees (`L1`/`L2`)
    /// and using one-sided butterflies when only one child half contains queries!
    /// Guarantees `out_half[col]` is BIT-EXACT with `encode_rs_k_half_coset` for every `col in sorted_local_cols`.
    pub fn encode_rs_k_half_coset_sparse(
        &self,
        msg: &[K],
        log_inv_rate: usize,
        hc: usize,
        sorted_local_cols: &[usize],
        out_half: &mut [K],
    ) {
        if sorted_local_cols.is_empty() {
            return;
        }
        assert!(log_inv_rate >= 1 && msg.len().is_power_of_two() && msg.len() >= 2);
        let msg_len = msg.len();
        let half = msg_len >> 1;
        assert_eq!(out_half.len(), half);
        let log_msg = msg_len.trailing_zeros() as usize;
        let c = hc >> 1;
        let half_bit = hc & 1;
        let (msg_lo, msg_hi) = msg.split_at(half);
        let top_tw = if half_bit == 0 {
            self.coset_evals[log_msg - 1][c]
        } else {
            self.coset_evals[log_msg - 1][c] + K::ONE
        };
        let start_log = log_msg - 1;
        const L2_LOG: usize = 16;
        if start_log > L2_LOG && start_log <= L2_LOG + 4 {
            self.fused_copy_top_levels_k(msg_lo, msg_hi, top_tw, out_half, start_log, hc);
            let l2_len = 1usize << L2_LOG;
            let num_l2 = half >> L2_LOG;
            let l2_base_idx = hc << (start_log - L2_LOG);
            for l2_sub in 0..num_l2 {
                let lo_b = l2_sub * l2_len;
                let hi_b = lo_b + l2_len;
                let s0 = sorted_local_cols.partition_point(|&x| x < lo_b);
                let s1 = sorted_local_cols.partition_point(|&x| x < hi_b);
                if s0 < s1 {
                    self.forward_k_sparse_rec(
                        &mut out_half[lo_b..hi_b],
                        L2_LOG,
                        l2_base_idx + l2_sub,
                        lo_b,
                        &sorted_local_cols[s0..s1],
                    );
                }
            }
        } else {
            butterfly_k_copy_one(msg_lo, msg_hi, out_half, top_tw);
            self.forward_k_sparse_rec(out_half, start_log, hc, 0, sorted_local_cols);
        }
    }

    /// Recursive pruned DIF butterfly: skips unqueried subtrees completely & uses 1-sided butterflies
    /// whenever only `lo` or only `hi` contains queried indices (zero heap allocations!).
    fn forward_k_sparse_rec(
        &self,
        data: &mut [K],
        cur_log: usize,
        block_idx: usize,
        base: usize,
        sorted_cols: &[usize],
    ) {
        if sorted_cols.is_empty() || cur_log == 0 {
            return;
        }
        let half = 1usize << (cur_log - 1);
        let mid = base + half;
        let split = sorted_cols.partition_point(|&c| c < mid);
        let lo_cols = &sorted_cols[..split];
        let hi_cols = &sorted_cols[split..];
        let tw = self.coset_evals[cur_log - 1][block_idx];
        let (lo, hi) = data.split_at_mut(half);
        if !lo_cols.is_empty() && !hi_cols.is_empty() {
            butterfly_k_slice(lo, hi, tw);
            self.forward_k_sparse_rec(lo, cur_log - 1, block_idx << 1, base, lo_cols);
            self.forward_k_sparse_rec(hi, cur_log - 1, (block_idx << 1) | 1, mid, hi_cols);
        } else if !lo_cols.is_empty() {
            // Only `lo` is needed: `lo[j] = lo[j] + hi[j] * tw`!
            butterfly_k_lo_only(lo, hi, tw);
            self.forward_k_sparse_rec(lo, cur_log - 1, block_idx << 1, base, lo_cols);
        } else {
            // Only `hi` is needed: `hi[j] = lo[j] + hi[j] * (tw + 1)`!
            butterfly_k_hi_only(lo, hi, tw + K::ONE);
            self.forward_k_sparse_rec(hi, cur_log - 1, (block_idx << 1) | 1, mid, hi_cols);
        }
    }

    /// Encode ONE full coset `c` (`hc_lo = 2*c`, `hc_hi = 2*c + 1`) into `(out_lo, out_hi)`
    /// reading `(msg_lo, msg_hi)` ONCE and sharing ONE `butterfly_k_copy` (`2×` fewer witness DRAM reads!).
    pub fn encode_rs_k_coset_fused(
        &self,
        msg: &[K],
        log_inv_rate: usize,
        c: usize,
        out_lo: &mut [K],
        out_hi: &mut [K],
    ) {
        assert!(log_inv_rate >= 1 && msg.len().is_power_of_two() && msg.len() >= 2);
        let msg_len = msg.len();
        let half = msg_len >> 1;
        assert_eq!(out_lo.len(), half);
        assert_eq!(out_hi.len(), half);
        let log_msg = msg_len.trailing_zeros() as usize;
        let (msg_lo, msg_hi) = msg.split_at(half);
        let coset_tw = self.coset_evals[log_msg - 1][c];
        let start_log = log_msg - 1;
        const L2_LOG: usize = 16;
        if start_log > L2_LOG && start_log <= L2_LOG + 4 {
            self.fused_copy_top_levels_k_pair(msg_lo, msg_hi, coset_tw, out_lo, out_hi, start_log, c);
            self.finish_l2_l1_blocks_k(out_lo, start_log, c << 1);
            self.finish_l2_l1_blocks_k(out_hi, start_log, (c << 1) | 1);
        } else {
            butterfly_k_copy(msg_lo, msg_hi, out_lo, out_hi, coset_tw);
            self.forward_k_coset_sub(out_lo, start_log, c << 1);
            self.forward_k_coset_sub(out_hi, start_log, (c << 1) | 1);
        }
    }

    /// Pruned sparse subtree evaluation for BOTH half-cosets of full coset `c` (`hc_lo = 2*c`, `hc_hi = 2*c + 1`)
    /// from ONE single read of `msg` + ONE `butterfly_k_copy`!
    pub fn encode_rs_k_coset_sparse(
        &self,
        msg: &[K],
        log_inv_rate: usize,
        c: usize,
        locals_lo: &[usize],
        locals_hi: &[usize],
        out_lo: &mut [K],
        out_hi: &mut [K],
    ) {
        if locals_lo.is_empty() && locals_hi.is_empty() {
            return;
        }
        if locals_hi.is_empty() {
            self.encode_rs_k_half_coset_sparse(msg, log_inv_rate, c << 1, locals_lo, out_lo);
            return;
        }
        if locals_lo.is_empty() {
            self.encode_rs_k_half_coset_sparse(msg, log_inv_rate, (c << 1) | 1, locals_hi, out_hi);
            return;
        }
        assert!(log_inv_rate >= 1 && msg.len().is_power_of_two() && msg.len() >= 2);
        let msg_len = msg.len();
        let half = msg_len >> 1;
        assert_eq!(out_lo.len(), half);
        assert_eq!(out_hi.len(), half);
        let log_msg = msg_len.trailing_zeros() as usize;
        let (msg_lo, msg_hi) = msg.split_at(half);
        let coset_tw = self.coset_evals[log_msg - 1][c];
        let start_log = log_msg - 1;
        const L2_LOG: usize = 16;
        if start_log > L2_LOG && start_log <= L2_LOG + 4 {
            self.fused_copy_top_levels_k_pair(msg_lo, msg_hi, coset_tw, out_lo, out_hi, start_log, c);
            let l2_len = 1usize << L2_LOG;
            let num_l2 = half >> L2_LOG;
            let lo_base_idx = (c << 1) << (start_log - L2_LOG);
            let hi_base_idx = ((c << 1) | 1) << (start_log - L2_LOG);
            for l2_sub in 0..num_l2 {
                let lo_b = l2_sub * l2_len;
                let hi_b = lo_b + l2_len;
                let s0 = locals_lo.partition_point(|&x| x < lo_b);
                let s1 = locals_lo.partition_point(|&x| x < hi_b);
                if s0 < s1 {
                    self.forward_k_sparse_rec(
                        &mut out_lo[lo_b..hi_b],
                        L2_LOG,
                        lo_base_idx + l2_sub,
                        lo_b,
                        &locals_lo[s0..s1],
                    );
                }
                let h0 = locals_hi.partition_point(|&x| x < lo_b);
                let h1 = locals_hi.partition_point(|&x| x < hi_b);
                if h0 < h1 {
                    self.forward_k_sparse_rec(
                        &mut out_hi[lo_b..hi_b],
                        L2_LOG,
                        hi_base_idx + l2_sub,
                        lo_b,
                        &locals_hi[h0..h1],
                    );
                }
            }
        } else {
            butterfly_k_copy(msg_lo, msg_hi, out_lo, out_hi, coset_tw);
            self.forward_k_sparse_rec(out_lo, start_log, c << 1, 0, locals_lo);
            self.forward_k_sparse_rec(out_hi, start_log, (c << 1) | 1, 0, locals_hi);
        }
    }

    /// Fused pair-coset copy (`butterfly_k_copy`) + `d = start_log - 16` (`1..=4`) butterfly levels
    /// for BOTH `hc_lo = 2*c` and `hc_hi = 2*c + 1` in L1d (`2 * 8 KiB = 16 KiB` < `48 KiB` L1d)!
    fn fused_copy_top_levels_k_pair(
        &self,
        msg_lo: &[K],
        msg_hi: &[K],
        coset_tw: K,
        out_lo: &mut [K],
        out_hi: &mut [K],
        start_log: usize,
        c: usize,
    ) {
        const L2_LOG: usize = 16;
        const TILE: usize = 64;
        let d = start_log - L2_LOG;
        debug_assert!((1..=4).contains(&d));
        let n_slices = 1usize << d;
        let slice_len = 1usize << L2_LOG;
        let mut tile_lo = [[K::ZERO; TILE]; 16];
        let mut tile_hi = [[K::ZERO; TILE]; 16];
        let mut tw_lo = [[K::ZERO; 8]; 4];
        let mut tw_hi = [[K::ZERO; 8]; 4];
        let hc_lo = c << 1;
        let hc_hi = hc_lo | 1;
        for lv_i in 0..d {
            let level = start_log - 1 - lv_i;
            let n_sb = 1usize << lv_i;
            let tws = &self.coset_evals[level];
            let off_lo = hc_lo << lv_i;
            let off_hi = hc_hi << lv_i;
            for sb in 0..n_sb {
                tw_lo[lv_i][sb] = tws[off_lo + sb];
                tw_hi[lv_i][sb] = tws[off_hi + sb];
            }
        }
        let mut off = 0usize;
        while off < slice_len {
            for s in 0..n_slices {
                let idx = s * slice_len + off;
                butterfly_k_copy(
                    &msg_lo[idx..idx + TILE],
                    &msg_hi[idx..idx + TILE],
                    &mut tile_lo[s],
                    &mut tile_hi[s],
                    coset_tw,
                );
            }
            for lv_i in 0..d {
                let half_s = n_slices >> (lv_i + 1);
                let step_s = half_s << 1;
                let n_sb = 1usize << lv_i;
                for sb in 0..n_sb {
                    let base_s = sb * step_s;
                    let tw0 = tw_lo[lv_i][sb];
                    let (lo0, hi0) = tile_lo[base_s..base_s + step_s].split_at_mut(half_s);
                    for k in 0..half_s {
                        butterfly_k_slice(&mut lo0[k], &mut hi0[k], tw0);
                    }
                    let tw1 = tw_hi[lv_i][sb];
                    let (lo1, hi1) = tile_hi[base_s..base_s + step_s].split_at_mut(half_s);
                    for k in 0..half_s {
                        butterfly_k_slice(&mut lo1[k], &mut hi1[k], tw1);
                    }
                }
            }
            for s in 0..n_slices {
                let idx = s * slice_len + off;
                out_lo[idx..idx + TILE].copy_from_slice(&tile_lo[s]);
                out_hi[idx..idx + TILE].copy_from_slice(&tile_hi[s]);
            }
            off += TILE;
        }
    }

    /// Fused copy (`msg_lo + msg_hi * top_tw`) + `d = start_log - 16` (`1..=4`) butterfly levels in L1d!
    fn fused_copy_top_levels_k(
        &self,
        msg_lo: &[K],
        msg_hi: &[K],
        top_tw: K,
        out_half: &mut [K],
        start_log: usize,
        block_idx: usize,
    ) {
        const L2_LOG: usize = 16;
        const TILE: usize = 64; // `16 * 64 * 8B = 8 KiB` in L1d!
        let d = start_log - L2_LOG;
        debug_assert!((1..=4).contains(&d));
        let n_slices = 1usize << d;
        let slice_len = 1usize << L2_LOG;
        let mut tile_buf = [[K::ZERO; TILE]; 16];
        let mut tw_levels = [[K::ZERO; 8]; 4];
        for lv_i in 0..d {
            let level = start_log - 1 - lv_i;
            let n_sb = 1usize << lv_i;
            let tw_off = block_idx << lv_i;
            let tws = &self.coset_evals[level];
            for sb in 0..n_sb {
                tw_levels[lv_i][sb] = tws[tw_off + sb];
            }
        }
        let mut off = 0usize;
        while off < slice_len {
            for s in 0..n_slices {
                let idx = s * slice_len + off;
                butterfly_k_copy_one(
                    &msg_lo[idx..idx + TILE],
                    &msg_hi[idx..idx + TILE],
                    &mut tile_buf[s],
                    top_tw,
                );
            }
            for lv_i in 0..d {
                let half_s = n_slices >> (lv_i + 1);
                let step_s = half_s << 1;
                let n_sb = 1usize << lv_i;
                for sb in 0..n_sb {
                    let tw = tw_levels[lv_i][sb];
                    let base_s = sb * step_s;
                    let (lo_part, hi_part) =
                        tile_buf[base_s..base_s + step_s].split_at_mut(half_s);
                    for k in 0..half_s {
                        butterfly_k_slice(&mut lo_part[k], &mut hi_part[k], tw);
                    }
                }
            }
            for s in 0..n_slices {
                let idx = s * slice_len + off;
                out_half[idx..idx + TILE].copy_from_slice(&tile_buf[s]);
            }
            off += TILE;
        }
    }

    /// Finish all L2 (`<= 65536`) and L1 (`<= 4096`) butterfly levels on `data` in cache-blocked order.
    fn finish_l2_l1_blocks_k(&self, data: &mut [K], start_log: usize, block_idx: usize) {
        const L2_LOG: usize = 16;
        const L1_LOG: usize = 12;
        let len = data.len();
        let l2_log = start_log.min(L2_LOG);
        let l2_len = 1usize << l2_log;
        let num_l2 = len >> l2_log;
        let l2_base_idx = block_idx << (start_log - l2_log);
        let inner_log = l2_log.min(L1_LOG);
        let l1_len = 1usize << inner_log;
        let l1_per_l2 = l2_len >> inner_log;
        for l2_sub in 0..num_l2 {
            let l2_idx = l2_base_idx + l2_sub;
            let l2_blk = &mut data[l2_sub * l2_len..(l2_sub + 1) * l2_len];
            for level in (inner_log..l2_log).rev() {
                let half = 1 << level;
                let step = half << 1;
                let sub_blocks = l2_len >> (level + 1);
                let tw_offset = l2_idx << (l2_log - 1 - level);
                let tws = &self.coset_evals[level];
                for sb in 0..sub_blocks {
                    let tw = tws[tw_offset + sb];
                    let base = sb * step;
                    let (lo, hi) = l2_blk[base..base + step].split_at_mut(half);
                    butterfly_k_slice(lo, hi, tw);
                }
            }
            for l1_sub in 0..l1_per_l2 {
                let b_idx = l2_idx * l1_per_l2 + l1_sub;
                let blk = &mut l2_blk[l1_sub * l1_len..(l1_sub + 1) * l1_len];
                self.finish_l1_block_k(blk, inner_log, b_idx);
            }
        }
    }

    /// Encode ONE full coset `c` (`0..(1 << log_inv_rate)`) across `lanes` rows of `K` in parallel:
    /// uses `encode_rs_k_coset_fused` when `lanes >= 32` (1× witness read + 5-level L1d fusion!), or
    /// splits into `2 * lanes` half-cosets when `lanes < 32` to saturate all 32 threads!
    pub fn encode_rs_k_coset_par(
        &self,
        witness: &[K],
        lanes: usize,
        msg_len: usize,
        log_inv_rate: usize,
        c: usize,
        out_coset: &mut [K],
    ) {
        use rayon::prelude::*;
        assert!(log_inv_rate >= 1 && msg_len.is_power_of_two() && msg_len >= 2);
        assert_eq!(out_coset.len(), lanes * msg_len);
        let half = msg_len >> 1;
        if lanes >= 32 {
            out_coset
                .par_chunks_mut(msg_len)
                .enumerate()
                .for_each(|(lane, dst)| {
                    let row = &witness[lane * msg_len..(lane + 1) * msg_len];
                    let (dst_lo, dst_hi) = dst.split_at_mut(half);
                    self.encode_rs_k_coset_fused(row, log_inv_rate, c, dst_lo, dst_hi);
                });
        } else {
            let log_msg = msg_len.trailing_zeros() as usize;
            let top_tw = self.coset_evals[log_msg - 1][c];
            out_coset
                .par_chunks_mut(msg_len)
                .enumerate()
                .for_each(|(lane, dst)| {
                    let row = &witness[lane * msg_len..(lane + 1) * msg_len];
                    let (msg_lo, msg_hi) = row.split_at(half);
                    let (dst_lo, dst_hi) = dst.split_at_mut(half);
                    butterfly_k_copy(msg_lo, msg_hi, dst_lo, dst_hi, top_tw);
                });
            out_coset
                .par_chunks_mut(half)
                .enumerate()
                .for_each(|(idx, dst_half)| {
                    let half_bit = idx & 1;
                    self.forward_k_coset_sub(dst_half, log_msg - 1, (c << 1) | half_bit);
                });
        }
    }

    /// Encode a message of length `2^log_msg` at rate `2^-log_inv_rate` directly into pre-allocated `out`
    /// (`out.len() == msg.len() << log_inv_rate`), fusing coset replication + top butterfly level and
    /// finishing each coset completely inside Zen-5's 1 MiB L2 cache (5x less DRAM traffic!).
    pub fn encode_rs_k_into(&self, msg: &[K], log_inv_rate: usize, out: &mut [K]) {
        assert!(msg.len().is_power_of_two());
        let msg_len = msg.len();
        let n = msg_len << log_inv_rate;
        assert_eq!(out.len(), n);
        let log_n = n.trailing_zeros() as usize;
        assert!(log_n <= self.max_log_n);
        if log_inv_rate == 0 {
            out.copy_from_slice(msg);
            self.forward_k(out);
            return;
        }
        let log_msg = msg_len.trailing_zeros() as usize;
        let num_cosets = 1usize << log_inv_rate;
        if log_msg == 0 {
            for c in 0..num_cosets {
                out[c] = msg[0];
            }
            return;
        }
        // Process ONE coset at a time: fuse `copy(msg)` + top level `log_msg - 1` directly into
        // `coset_out`, then finish levels `log_msg - 2 .. 0` while both halves are hot in L2 cache!
        let half = msg_len >> 1;
        let (msg_lo, msg_hi) = msg.split_at(half);
        let top_tws = &self.coset_evals[log_msg - 1];
        for c in 0..num_cosets {
            let coset = &mut out[c * msg_len..(c + 1) * msg_len];
            let (dst_lo, dst_hi) = coset.split_at_mut(half);
            let tw = top_tws[c];
            butterfly_k_copy(msg_lo, msg_hi, dst_lo, dst_hi, tw);
            self.forward_k_coset_sub(dst_lo, log_msg - 1, c << 1);
            self.forward_k_coset_sub(dst_hi, log_msg - 1, (c << 1) | 1);
        }
    }

    /// Finish levels `start_log - 1 .. 0` on a single contiguous sub-block of length `1 << start_log`
    /// whose global block index at level `start_log` is `block_idx`!
    ///
    /// Fuses up to 4 levels above `L2_LOG` (`16` slices of `64` elements = `8 KiB` in L1d!) into ONE
    /// single pass over DRAM, cutting DRAM traffic by up to `4×` at `mu = 27` (`start_log = 20`)!
    fn forward_k_coset_sub(&self, data: &mut [K], start_log: usize, block_idx: usize) {
        if start_log == 0 {
            return;
        }
        const L2_LOG: usize = 16; // 65536 * 8B = 512 KiB (< 1 MiB Zen-5 L2!)
        const L1_LOG: usize = 12; // 4096 * 8B = 32 KiB (< 48 KiB Zen-5 L1d!)
        let len = data.len();

        // Any rare levels strictly above `L2_LOG + 4` (e.g., `start_log > 20`) run directly first
        let fuse_top = start_log.min(L2_LOG + 4);
        for level in (fuse_top..start_log).rev() {
            let half = 1 << level;
            let step = half << 1;
            let sub_blocks = len >> (level + 1);
            let tw_offset = block_idx << (start_log - 1 - level);
            let tws = &self.coset_evals[level];
            for sb in 0..sub_blocks {
                let tw = tws[tw_offset + sb];
                let base = sb * step;
                let (lo, hi) = data[base..base + step].split_at_mut(half);
                butterfly_k_slice(lo, hi, tw);
            }
        }

        // L1d-fused pass for the `d = fuse_top - L2_LOG` levels (`1..=4` levels, `2^d <= 16` slices!)
        if fuse_top > L2_LOG {
            let d = fuse_top - L2_LOG;
            let n_slices = 1usize << d; // <= 16
            let slice_len = 1usize << L2_LOG; // 65,536
            let outer_blocks = len >> fuse_top;
            let outer_base_idx = block_idx << (start_log - fuse_top);
            const TILE: usize = 64; // `16 * 64 * 8B = 8 KiB` (100% L1d-resident!)
            let mut tile_buf = [[K::ZERO; TILE]; 16];
            let mut tw_levels = [[K::ZERO; 8]; 4];

            for ob in 0..outer_blocks {
                let ob_idx = outer_base_idx + ob;
                let ob_data = &mut data[ob * (n_slices * slice_len)..(ob + 1) * (n_slices * slice_len)];
                for lv_i in 0..d {
                    let level = fuse_top - 1 - lv_i;
                    let n_sb = 1usize << lv_i;
                    let tw_off = ob_idx << lv_i;
                    let tws = &self.coset_evals[level];
                    for sb in 0..n_sb {
                        tw_levels[lv_i][sb] = tws[tw_off + sb];
                    }
                }
                let mut off = 0usize;
                while off < slice_len {
                    for s in 0..n_slices {
                        tile_buf[s].copy_from_slice(&ob_data[s * slice_len + off..s * slice_len + off + TILE]);
                    }
                    for lv_i in 0..d {
                        let half_s = n_slices >> (lv_i + 1);
                        let step_s = half_s << 1;
                        let n_sb = 1usize << lv_i;
                        for sb in 0..n_sb {
                            let tw = tw_levels[lv_i][sb];
                            let base_s = sb * step_s;
                            let (lo_part, hi_part) =
                                tile_buf[base_s..base_s + step_s].split_at_mut(half_s);
                            for k in 0..half_s {
                                butterfly_k_slice(&mut lo_part[k], &mut hi_part[k], tw);
                            }
                        }
                    }
                    for s in 0..n_slices {
                        ob_data[s * slice_len + off..s * slice_len + off + TILE]
                            .copy_from_slice(&tile_buf[s]);
                    }
                    off += TILE;
                }
            }
        }
        let l2_log = start_log.min(L2_LOG);
        let l2_len = 1usize << l2_log;
        let num_l2 = len >> l2_log;
        let l2_base_idx = block_idx << (start_log - l2_log);
        let inner_log = l2_log.min(L1_LOG);
        let l1_len = 1usize << inner_log;
        let l1_per_l2 = l2_len >> inner_log;
        for l2_sub in 0..num_l2 {
            let l2_idx = l2_base_idx + l2_sub;
            let l2_blk = &mut data[l2_sub * l2_len..(l2_sub + 1) * l2_len];
            for level in (inner_log..l2_log).rev() {
                let half = 1 << level;
                let step = half << 1;
                let sub_blocks = l2_len >> (level + 1);
                let tw_offset = l2_idx << (l2_log - 1 - level);
                let tws = &self.coset_evals[level];
                for sb in 0..sub_blocks {
                    let tw = tws[tw_offset + sb];
                    let base = sb * step;
                    let (lo, hi) = l2_blk[base..base + step].split_at_mut(half);
                    butterfly_k_slice(lo, hi, tw);
                }
            }
            for l1_sub in 0..l1_per_l2 {
                let b_idx = l2_idx * l1_per_l2 + l1_sub;
                let blk = &mut l2_blk[l1_sub * l1_len..(l1_sub + 1) * l1_len];
                self.finish_l1_block_k(blk, inner_log, b_idx);
            }
        }
    }

    /// Encode a message of length `2^log_msg` at rate `2^-log_inv_rate` into a codeword of length
    /// `2^(log_msg + log_inv_rate)` over `K`.
    /// Skips the top `log_inv_rate` all-zero high-half butterfly levels via pure block replication!
    pub fn encode_rs_k(&self, msg: &[K], log_inv_rate: usize) -> Vec<K> {
        let n = msg.len() << log_inv_rate;
        let mut out: Vec<K> = Vec::with_capacity(n);
        // SAFETY: `K` is `Copy`/`repr(transparent)` u64 and every element in `0..n` is written below before reading.
        unsafe { out.set_len(n); }
        self.encode_rs_k_into(msg, log_inv_rate, &mut out);
        out
    }

    /// Encode a single full coset `c` (`0..(1 << log_inv_rate)`) across `lanes` rows in parallel:
    /// runs `butterfly_e256_copy` ONCE per lane into `(dst_lo, dst_hi)`, then runs all `2 * lanes`
    /// half-coset `forward_e256_coset_sub` tasks in parallel (saturates ALL 32 threads at `lanes = 16`!).
    pub fn encode_rs_e256_coset_par(
        &self,
        lanes: &[Vec<E256>],
        log_inv_rate: usize,
        c: usize,
        out_coset: &mut [E256],
    ) {
        use rayon::prelude::*;
        let n_lanes = lanes.len();
        let msg_len = lanes[0].len();
        assert!(log_inv_rate >= 1 && msg_len.is_power_of_two() && msg_len >= 2);
        assert_eq!(out_coset.len(), n_lanes * msg_len);
        let half = msg_len >> 1;
        let log_msg = msg_len.trailing_zeros() as usize;
        let top_tw = self.coset_evals[log_msg - 1][c];
        out_coset
            .par_chunks_mut(msg_len)
            .enumerate()
            .for_each(|(m, dst)| {
                let (msg_lo, msg_hi) = lanes[m].split_at(half);
                let (dst_lo, dst_hi) = dst.split_at_mut(half);
                butterfly_e256_copy(msg_lo, msg_hi, dst_lo, dst_hi, top_tw);
            });
        out_coset
            .par_chunks_mut(half)
            .enumerate()
            .for_each(|(idx, dst_half)| {
                let half_bit = idx & 1;
                self.forward_e256_coset_sub(dst_half, log_msg - 1, (c << 1) | half_bit);
            });
    }

    /// Encode ONE half-coset `hc = (c << 1) | half_bit` (length `msg.len() / 2`) of `encode_rs_e256`
    /// directly into `out_half`, eliminating `1.07 GiB` `encoded_rows` allocation in WHIR L1!
    pub fn encode_rs_e256_half_coset(
        &self,
        msg: &[E256],
        log_inv_rate: usize,
        hc: usize,
        out_half: &mut [E256],
    ) {
        assert!(log_inv_rate >= 1 && msg.len().is_power_of_two() && msg.len() >= 2);
        let msg_len = msg.len();
        let half = msg_len >> 1;
        assert_eq!(out_half.len(), half);
        let log_msg = msg_len.trailing_zeros() as usize;
        let c = hc >> 1;
        let half_bit = hc & 1;
        let (msg_lo, msg_hi) = msg.split_at(half);
        let tw = if half_bit == 0 {
            self.coset_evals[log_msg - 1][c]
        } else {
            self.coset_evals[log_msg - 1][c] + K::ONE
        };
        butterfly_e256_copy_one(msg_lo, msg_hi, out_half, tw);
        self.forward_e256_coset_sub(out_half, log_msg - 1, hc);
    }

    /// Encode a message of length `2^log_msg` at rate `2^-log_inv_rate` over `E256`
    /// using L2-fused per-coset top butterfly + L2/L1 cache blocking!
    pub fn encode_rs_e256(&self, msg: &[E256], log_inv_rate: usize) -> Vec<E256> {
        assert!(msg.len().is_power_of_two());
        let msg_len = msg.len();
        let n = msg_len << log_inv_rate;
        let log_n = n.trailing_zeros() as usize;
        assert!(log_n <= self.max_log_n);
        let mut out: Vec<E256> = Vec::with_capacity(n);
        // SAFETY: `E256` is `Copy` POD and every element in `0..n` is written below before reading.
        unsafe { out.set_len(n); }
        if log_inv_rate == 0 {
            out.copy_from_slice(msg);
            self.forward_e256(&mut out);
            return out;
        }
        let log_msg = msg_len.trailing_zeros() as usize;
        let num_cosets = 1usize << log_inv_rate;
        if log_msg == 0 {
            for c in 0..num_cosets {
                out[c] = msg[0];
            }
            return out;
        }
        let half = msg_len >> 1;
        let (msg_lo, msg_hi) = msg.split_at(half);
        let top_tws = &self.coset_evals[log_msg - 1];
        for c in 0..num_cosets {
            let coset = &mut out[c * msg_len..(c + 1) * msg_len];
            let (dst_lo, dst_hi) = coset.split_at_mut(half);
            butterfly_e256_copy(msg_lo, msg_hi, dst_lo, dst_hi, top_tws[c]);
            self.forward_e256_coset_sub(dst_lo, log_msg - 1, c << 1);
            self.forward_e256_coset_sub(dst_hi, log_msg - 1, (c << 1) | 1);
        }
        out
    }

    fn forward_e256_coset_sub(&self, data: &mut [E256], start_log: usize, block_idx: usize) {
        if start_log == 0 {
            return;
        }
        const L2_LOG: usize = 14; // 16384 * 32B = 512 KiB (< 1 MiB Zen-5 L2!)
        const L1_LOG: usize = 10; // 1024 * 32B = 32 KiB (< 48 KiB Zen-5 L1d!)
        let len = data.len();
        for level in (L2_LOG.min(start_log)..start_log).rev() {
            let half = 1 << level;
            let step = half << 1;
            let sub_blocks = len >> (level + 1);
            let tw_offset = block_idx << (start_log - 1 - level);
            let tws = &self.coset_evals[level];
            for sb in 0..sub_blocks {
                let tw = tws[tw_offset + sb];
                let base = sb * step;
                let (lo, hi) = data[base..base + step].split_at_mut(half);
                butterfly_e256_slice(lo, hi, tw);
            }
        }
        let l2_log = start_log.min(L2_LOG);
        let l2_len = 1usize << l2_log;
        let num_l2 = len >> l2_log;
        let l2_base_idx = block_idx << (start_log - l2_log);
        let inner_log = l2_log.min(L1_LOG);
        let l1_len = 1usize << inner_log;
        let l1_per_l2 = l2_len >> inner_log;
        for l2_sub in 0..num_l2 {
            let l2_idx = l2_base_idx + l2_sub;
            let l2_blk = &mut data[l2_sub * l2_len..(l2_sub + 1) * l2_len];
            for level in (inner_log..l2_log).rev() {
                let half = 1 << level;
                let step = half << 1;
                let sub_blocks = l2_len >> (level + 1);
                let tw_offset = l2_idx << (l2_log - 1 - level);
                let tws = &self.coset_evals[level];
                for sb in 0..sub_blocks {
                    let tw = tws[tw_offset + sb];
                    let base = sb * step;
                    let (lo, hi) = l2_blk[base..base + step].split_at_mut(half);
                    butterfly_e256_slice(lo, hi, tw);
                }
            }
            for l1_sub in 0..l1_per_l2 {
                let b_idx = l2_idx * l1_per_l2 + l1_sub;
                let blk = &mut l2_blk[l1_sub * l1_len..(l1_sub + 1) * l1_len];
                for level in (0..inner_log).rev() {
                    let half = 1 << level;
                    let step = half << 1;
                    let sub_blocks = l1_len >> (level + 1);
                    let tw_offset = b_idx << (inner_log - 1 - level);
                    let tws = &self.coset_evals[level];
                    for sb in 0..sub_blocks {
                        let tw = tws[tw_offset + sb];
                        let base = sb * step;
                        let (lo, hi) = blk[base..base + step].split_at_mut(half);
                        butterfly_e256_slice(lo, hi, tw);
                    }
                }
            }
        }
    }
}

/// Fused bottom-3-level (`level = 2, 1, 0`) 16-wide AVX-512 `VPCLMULQDQ` butterfly over `K`:
/// eliminates scalar `level 0, 1` loops, `K4` `level 2`, and 2 of 3 L1d memory passes!
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
#[inline(always)]
unsafe fn butterfly_k_bottom3_avx512(blk: &mut [K], tw2: &[K], tw1: &[K], tw0: &[K]) {
    use core::arch::x86_64::*;
    debug_assert_eq!(blk.len() & 15, 0);
    #[inline(always)]
    unsafe fn mul_k8(v: __m512i, tw: __m512i) -> __m512i {
        unsafe {
            let pe = _mm512_clmulepi64_epi128::<0x00>(v, tw);
            let po = _mm512_clmulepi64_epi128::<0x11>(v, tw);
            let plo = _mm512_unpacklo_epi64(pe, po);
            let phi = _mm512_unpackhi_epi64(pe, po);
            let s63 = _mm512_srli_epi64::<63>(phi);
            let s61 = _mm512_srli_epi64::<61>(phi);
            let s60 = _mm512_srli_epi64::<60>(phi);
            let rv = _mm512_ternarylogic_epi64::<0x96>(phi, s63, _mm512_xor_si512(s61, s60));
            _mm512_ternarylogic_epi64::<0x96>(
                plo,
                rv,
                _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_slli_epi64::<1>(rv),
                    _mm512_slli_epi64::<3>(rv),
                    _mm512_slli_epi64::<4>(rv),
                ),
            )
        }
    }
    unsafe {
        let idx_tw2 = _mm512_set_epi64(1, 1, 1, 1, 0, 0, 0, 0);
        let idx_tw1 = _mm512_set_epi64(3, 3, 1, 1, 2, 2, 0, 0);
        let idx_tw0 = _mm512_set_epi64(7, 6, 3, 2, 5, 4, 1, 0);
        let ptr = blk.as_mut_ptr();
        let tw2_ptr = tw2.as_ptr();
        let tw1_ptr = tw1.as_ptr();
        let tw0_ptr = tw0.as_ptr();
        let n_groups = blk.len() >> 4;
        for q in 0..n_groups {
            let p = ptr.add(16 * q);
            let v0 = _mm512_loadu_si512(p.cast());
            let v1 = _mm512_loadu_si512(p.add(8).cast());

            // Level 2 (`half = 4`): lo2 = [0..4, 8..12], hi2 = [4..8, 12..16]
            let lo2 = _mm512_shuffle_i64x2::<0b01_00_01_00>(v0, v1);
            let hi2 = _mm512_shuffle_i64x2::<0b11_10_11_10>(v0, v1);
            let t2 = _mm512_permutexvar_epi64(
                idx_tw2,
                _mm512_castsi128_si512(_mm_loadu_si128(tw2_ptr.add(2 * q).cast())),
            );
            let lo2_n = _mm512_xor_si512(lo2, mul_k8(hi2, t2));
            let hi2_n = _mm512_xor_si512(lo2_n, hi2);

            // Level 1 (`half = 2`):
            // lo1 = [(0,1), (8,9), (4,5), (12,13)], hi1 = [(2,3), (10,11), (6,7), (14,15)]
            let lo1 = _mm512_shuffle_i64x2::<0b10_00_10_00>(lo2_n, hi2_n);
            let hi1 = _mm512_shuffle_i64x2::<0b11_01_11_01>(lo2_n, hi2_n);
            let t1 = _mm512_permutexvar_epi64(
                idx_tw1,
                _mm512_castsi256_si512(_mm256_loadu_si256(tw1_ptr.add(4 * q).cast())),
            );
            let lo1_n = _mm512_xor_si512(lo1, mul_k8(hi1, t1));
            let hi1_n = _mm512_xor_si512(lo1_n, hi1);

            // Level 0 (`half = 1`):
            // lo0 = [0, 2, 8, 10, 4, 6, 12, 14], hi0 = [1, 3, 9, 11, 5, 7, 13, 15]
            let lo0 = _mm512_unpacklo_epi64(lo1_n, hi1_n);
            let hi0 = _mm512_unpackhi_epi64(lo1_n, hi1_n);
            let t0 = _mm512_permutexvar_epi64(
                idx_tw0,
                _mm512_loadu_si512(tw0_ptr.add(8 * q).cast()),
            );
            let lo0_n = _mm512_xor_si512(lo0, mul_k8(hi0, t0));
            let hi0_n = _mm512_xor_si512(lo0_n, hi0);

            // Reassemble `[0..8]` and `[8..16]` in contiguous order!
            let u_lo = _mm512_unpacklo_epi64(lo0_n, hi0_n); // [(0,1), (8,9), (4,5), (12,13)]
            let u_hi = _mm512_unpackhi_epi64(lo0_n, hi0_n); // [(2,3), (10,11), (6,7), (14,15)]
            let p0 = _mm512_shuffle_i64x2::<0b10_00_10_00>(u_lo, u_hi); // [(0,1), (4,5), (2,3), (6,7)]
            let p1 = _mm512_shuffle_i64x2::<0b11_01_11_01>(u_lo, u_hi); // [(8,9), (12,13), (10,11), (14,15)]
            let out0 = _mm512_shuffle_i64x2::<0b11_01_10_00>(p0, p0);
            let out1 = _mm512_shuffle_i64x2::<0b11_01_10_00>(p1, p1);
            _mm512_storeu_si512(p.cast(), out0);
            _mm512_storeu_si512(p.add(8).cast(), out1);
        }
    }
}

/// One-sided in-place `lo` butterfly: `lo[j] = lo[j] + hi[j] * tw` (skips writing `hi`!).
#[inline(always)]
fn butterfly_k_lo_only(lo: &mut [K], hi: &[K], tw: K) {
    let half = lo.len();
    if tw == K::ZERO {
        return;
    }
    if tw == K::ONE {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        if half >= 8 {
            unsafe {
                use core::arch::x86_64::*;
                let mut j = 0;
                while j + 8 <= half {
                    let u = _mm512_loadu_si512(lo.as_ptr().add(j).cast());
                    let v = _mm512_loadu_si512(hi.as_ptr().add(j).cast());
                    _mm512_storeu_si512(lo.as_mut_ptr().add(j).cast(), _mm512_xor_si512(u, v));
                    j += 8;
                }
                return;
            }
        }
        for j in 0..half {
            lo[j] += hi[j];
        }
        return;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    if half >= 8 {
        unsafe {
            use core::arch::x86_64::*;
            let tw_b = _mm512_set1_epi64(tw.0 as i64);
            let mut j = 0;
            while j + 8 <= half {
                let u = _mm512_loadu_si512(lo.as_ptr().add(j).cast());
                let v = _mm512_loadu_si512(hi.as_ptr().add(j).cast());
                let pe = _mm512_clmulepi64_epi128::<0x00>(v, tw_b);
                let po = _mm512_clmulepi64_epi128::<0x01>(v, tw_b);
                let plo = _mm512_unpacklo_epi64(pe, po);
                let phi = _mm512_unpackhi_epi64(pe, po);
                let s63 = _mm512_srli_epi64::<63>(phi);
                let s61 = _mm512_srli_epi64::<61>(phi);
                let s60 = _mm512_srli_epi64::<60>(phi);
                let rv = _mm512_ternarylogic_epi64::<0x96>(
                    phi,
                    s63,
                    _mm512_xor_si512(s61, s60),
                );
                let prod = _mm512_ternarylogic_epi64::<0x96>(
                    plo,
                    rv,
                    _mm512_ternarylogic_epi64::<0x96>(
                        _mm512_slli_epi64::<1>(rv),
                        _mm512_slli_epi64::<3>(rv),
                        _mm512_slli_epi64::<4>(rv),
                    ),
                );
                _mm512_storeu_si512(lo.as_mut_ptr().add(j).cast(), _mm512_xor_si512(u, prod));
                j += 8;
            }
            return;
        }
    }
    for j in 0..half {
        lo[j] += hi[j] * tw;
    }
}

/// One-sided in-place `hi` butterfly: `hi[j] = lo[j] + hi[j] * tw_plus_1` (skips writing `lo`!).
#[inline(always)]
fn butterfly_k_hi_only(lo: &[K], hi: &mut [K], tw_plus_1: K) {
    let half = lo.len();
    if tw_plus_1 == K::ZERO {
        hi.copy_from_slice(lo);
        return;
    }
    if tw_plus_1 == K::ONE {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        if half >= 8 {
            unsafe {
                use core::arch::x86_64::*;
                let mut j = 0;
                while j + 8 <= half {
                    let u = _mm512_loadu_si512(lo.as_ptr().add(j).cast());
                    let v = _mm512_loadu_si512(hi.as_ptr().add(j).cast());
                    _mm512_storeu_si512(hi.as_mut_ptr().add(j).cast(), _mm512_xor_si512(u, v));
                    j += 8;
                }
                return;
            }
        }
        for j in 0..half {
            hi[j] += lo[j];
        }
        return;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    if half >= 8 {
        unsafe {
            use core::arch::x86_64::*;
            let tw_b = _mm512_set1_epi64(tw_plus_1.0 as i64);
            let mut j = 0;
            while j + 8 <= half {
                let u = _mm512_loadu_si512(lo.as_ptr().add(j).cast());
                let v = _mm512_loadu_si512(hi.as_ptr().add(j).cast());
                let pe = _mm512_clmulepi64_epi128::<0x00>(v, tw_b);
                let po = _mm512_clmulepi64_epi128::<0x01>(v, tw_b);
                let plo = _mm512_unpacklo_epi64(pe, po);
                let phi = _mm512_unpackhi_epi64(pe, po);
                let s63 = _mm512_srli_epi64::<63>(phi);
                let s61 = _mm512_srli_epi64::<61>(phi);
                let s60 = _mm512_srli_epi64::<60>(phi);
                let rv = _mm512_ternarylogic_epi64::<0x96>(
                    phi,
                    s63,
                    _mm512_xor_si512(s61, s60),
                );
                let prod = _mm512_ternarylogic_epi64::<0x96>(
                    plo,
                    rv,
                    _mm512_ternarylogic_epi64::<0x96>(
                        _mm512_slli_epi64::<1>(rv),
                        _mm512_slli_epi64::<3>(rv),
                        _mm512_slli_epi64::<4>(rv),
                    ),
                );
                _mm512_storeu_si512(hi.as_mut_ptr().add(j).cast(), _mm512_xor_si512(u, prod));
                j += 8;
            }
            return;
        }
    }
    for j in 0..half {
        hi[j] = lo[j] + hi[j] * tw_plus_1;
    }
}

/// Single-half fused copy + top-level butterfly: `dst = src_lo + src_hi * tw`!
#[inline(always)]
fn butterfly_k_copy_one(src_lo: &[K], src_hi: &[K], dst: &mut [K], tw: K) {
    let half = src_lo.len();
    if tw == K::ZERO {
        dst.copy_from_slice(src_lo);
        return;
    }
    if tw == K::ONE {
        for j in 0..half {
            dst[j] = src_lo[j] + src_hi[j];
        }
        return;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    if half >= 8 {
        unsafe {
            use core::arch::x86_64::*;
            let tw_b = _mm512_set1_epi64(tw.0 as i64);
            let mut j = 0;
            while j + 8 <= half {
                let u = _mm512_loadu_si512(src_lo.as_ptr().add(j).cast());
                let v = _mm512_loadu_si512(src_hi.as_ptr().add(j).cast());
                let pe = _mm512_clmulepi64_epi128::<0x00>(v, tw_b);
                let po = _mm512_clmulepi64_epi128::<0x01>(v, tw_b);
                let plo = _mm512_unpacklo_epi64(pe, po);
                let phi = _mm512_unpackhi_epi64(pe, po);
                let s63 = _mm512_srli_epi64::<63>(phi);
                let s61 = _mm512_srli_epi64::<61>(phi);
                let s60 = _mm512_srli_epi64::<60>(phi);
                let rv = _mm512_ternarylogic_epi64::<0x96>(
                    phi,
                    s63,
                    _mm512_xor_si512(s61, s60),
                );
                let prod = _mm512_ternarylogic_epi64::<0x96>(
                    plo,
                    rv,
                    _mm512_ternarylogic_epi64::<0x96>(
                        _mm512_slli_epi64::<1>(rv),
                        _mm512_slli_epi64::<3>(rv),
                        _mm512_slli_epi64::<4>(rv),
                    ),
                );
                _mm512_storeu_si512(dst.as_mut_ptr().add(j).cast(), _mm512_xor_si512(u, prod));
                j += 8;
            }
            return;
        }
    }
    for j in 0..half {
        dst[j] = src_lo[j] + src_hi[j] * tw;
    }
}

/// Out-of-place fused copy + top-level butterfly: `dst_lo = src_lo + src_hi * tw`, `dst_hi = dst_lo + src_hi`.
#[inline(always)]
fn butterfly_k_copy(src_lo: &[K], src_hi: &[K], dst_lo: &mut [K], dst_hi: &mut [K], tw: K) {
    let half = src_lo.len();
    if tw == K::ZERO {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        if half >= 8 {
            unsafe {
                use core::arch::x86_64::*;
                let mut j = 0;
                while j + 8 <= half {
                    let u = _mm512_loadu_si512(src_lo.as_ptr().add(j).cast());
                    let v = _mm512_loadu_si512(src_hi.as_ptr().add(j).cast());
                    _mm512_storeu_si512(dst_lo.as_mut_ptr().add(j).cast(), u);
                    _mm512_storeu_si512(dst_hi.as_mut_ptr().add(j).cast(), _mm512_xor_si512(u, v));
                    j += 8;
                }
                return;
            }
        }
        dst_lo.copy_from_slice(src_lo);
        for j in 0..half {
            dst_hi[j] = src_lo[j] + src_hi[j];
        }
        return;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    if half >= 8 {
        unsafe {
            use core::arch::x86_64::*;
            let tw_b = _mm512_set1_epi64(tw.0 as i64);
            let mut j = 0;
            while j + 8 <= half {
                let u = _mm512_loadu_si512(src_lo.as_ptr().add(j).cast());
                let v = _mm512_loadu_si512(src_hi.as_ptr().add(j).cast());
                let pe = _mm512_clmulepi64_epi128::<0x00>(v, tw_b);
                let po = _mm512_clmulepi64_epi128::<0x01>(v, tw_b);
                let plo = _mm512_unpacklo_epi64(pe, po);
                let phi = _mm512_unpackhi_epi64(pe, po);
                let s63 = _mm512_srli_epi64::<63>(phi);
                let s61 = _mm512_srli_epi64::<61>(phi);
                let s60 = _mm512_srli_epi64::<60>(phi);
                let rv = _mm512_ternarylogic_epi64::<0x96>(
                    phi,
                    s63,
                    _mm512_xor_si512(s61, s60),
                );
                let prod = _mm512_ternarylogic_epi64::<0x96>(
                    plo,
                    rv,
                    _mm512_ternarylogic_epi64::<0x96>(
                        _mm512_slli_epi64::<1>(rv),
                        _mm512_slli_epi64::<3>(rv),
                        _mm512_slli_epi64::<4>(rv),
                    ),
                );
                let t = _mm512_xor_si512(u, prod);
                let nh = _mm512_xor_si512(t, v);
                _mm512_storeu_si512(dst_lo.as_mut_ptr().add(j).cast(), t);
                _mm512_storeu_si512(dst_hi.as_mut_ptr().add(j).cast(), nh);
                j += 8;
            }
            return;
        }
    }
    for j in 0..half {
        let u = src_lo[j];
        let v = src_hi[j];
        let t = u + v * tw;
        dst_lo[j] = t;
        dst_hi[j] = t + v;
    }
}

#[inline(always)]
fn butterfly_k_slice(lo: &mut [K], hi: &mut [K], tw: K) {
    let half = lo.len();
    if tw == K::ZERO {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        if half >= 8 {
            unsafe {
                use core::arch::x86_64::*;
                let mut j = 0;
                while j + 8 <= half {
                    let u = _mm512_loadu_si512(lo.as_ptr().add(j).cast());
                    let v = _mm512_loadu_si512(hi.as_ptr().add(j).cast());
                    _mm512_storeu_si512(hi.as_mut_ptr().add(j).cast(), _mm512_xor_si512(u, v));
                    j += 8;
                }
                return;
            }
        }
        for j in 0..half {
            hi[j] += lo[j];
        }
    } else if tw == K::ONE {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        if half >= 8 {
            unsafe {
                use core::arch::x86_64::*;
                let mut j = 0;
                while j + 8 <= half {
                    let u = _mm512_loadu_si512(lo.as_ptr().add(j).cast());
                    let v = _mm512_loadu_si512(hi.as_ptr().add(j).cast());
                    let t = _mm512_xor_si512(u, v);
                    _mm512_storeu_si512(lo.as_mut_ptr().add(j).cast(), t);
                    _mm512_storeu_si512(hi.as_mut_ptr().add(j).cast(), u);
                    j += 8;
                }
                return;
            }
        }
        for j in 0..half {
            let u = lo[j];
            lo[j] = u + hi[j];
            hi[j] = u;
        }
    } else if half >= 8 {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))]
        unsafe {
            use core::arch::x86_64::*;
            let tw_b = _mm512_set1_epi64(tw.0 as i64);
            let mut j = 0;
            while j + 8 <= half {
                let u = _mm512_loadu_si512(lo.as_ptr().add(j).cast());
                let v = _mm512_loadu_si512(hi.as_ptr().add(j).cast());
                let pe = _mm512_clmulepi64_epi128::<0x00>(v, tw_b);
                let po = _mm512_clmulepi64_epi128::<0x01>(v, tw_b);
                let plo = _mm512_unpacklo_epi64(pe, po);
                let phi = _mm512_unpackhi_epi64(pe, po);
                let s63 = _mm512_srli_epi64::<63>(phi);
                let s61 = _mm512_srli_epi64::<61>(phi);
                let s60 = _mm512_srli_epi64::<60>(phi);
                let rv = _mm512_ternarylogic_epi64::<0x96>(
                    phi,
                    s63,
                    _mm512_xor_si512(s61, s60),
                );
                let prod = _mm512_ternarylogic_epi64::<0x96>(
                    plo,
                    rv,
                    _mm512_ternarylogic_epi64::<0x96>(
                        _mm512_slli_epi64::<1>(rv),
                        _mm512_slli_epi64::<3>(rv),
                        _mm512_slli_epi64::<4>(rv),
                    ),
                );
                let t = _mm512_xor_si512(u, prod);
                let nh = _mm512_xor_si512(t, v);
                _mm512_storeu_si512(lo.as_mut_ptr().add(j).cast(), t);
                _mm512_storeu_si512(hi.as_mut_ptr().add(j).cast(), nh);
                j += 8;
            }
            return;
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        )))]
        {
            let mut j = 0;
            while j + 4 <= half {
                let u = K4::from_slice(&lo[j..]);
                let v = K4::from_slice(&hi[j..]);
                let t = u.add(v.mul_scalar(tw));
                t.write_slice(&mut lo[j..]);
                t.add(v).write_slice(&mut hi[j..]);
                j += 4;
            }
        }
    } else if half >= 4 {
        let mut j = 0;
        while j + 4 <= half {
            let u = K4::from_slice(&lo[j..]);
            let v = K4::from_slice(&hi[j..]);
            let t = u.add(v.mul_scalar(tw));
            t.write_slice(&mut lo[j..]);
            t.add(v).write_slice(&mut hi[j..]);
            j += 4;
        }
    } else {
        for j in 0..half {
            let u = lo[j];
            let v = hi[j];
            let t = u + v * tw;
            lo[j] = t;
            hi[j] = t + v;
        }
    }
}

#[inline(always)]
fn butterfly_e256_copy_one(src_lo: &[E256], src_hi: &[E256], dst: &mut [E256], tw: K) {
    let half = src_lo.len();
    if tw == K::ZERO {
        dst.copy_from_slice(src_lo);
    } else if tw == K::ONE {
        for j in 0..half {
            dst[j] = src_lo[j] + src_hi[j];
        }
    } else if half >= 4 {
        let mut j = 0;
        while j + 4 <= half {
            let u = E256x4::from_slice(&src_lo[j..]);
            let v = E256x4::from_slice(&src_hi[j..]);
            u.add(v.mul_k(tw)).write_slice(&mut dst[j..]);
            j += 4;
        }
    } else {
        for j in 0..half {
            dst[j] = src_lo[j] + src_hi[j] * tw;
        }
    }
}

#[inline(always)]
fn butterfly_e256_copy(src_lo: &[E256], src_hi: &[E256], dst_lo: &mut [E256], dst_hi: &mut [E256], tw: K) {
    let half = src_lo.len();
    if tw == K::ZERO {
        dst_lo.copy_from_slice(src_lo);
        for j in 0..half {
            dst_hi[j] = src_lo[j] + src_hi[j];
        }
    } else if half >= 4 {
        let mut j = 0;
        while j + 4 <= half {
            let u = E256x4::from_slice(&src_lo[j..]);
            let v = E256x4::from_slice(&src_hi[j..]);
            let t = u.add(v.mul_k(tw));
            t.write_slice(&mut dst_lo[j..]);
            t.add(v).write_slice(&mut dst_hi[j..]);
            j += 4;
        }
    } else {
        for j in 0..half {
            let u = src_lo[j];
            let v = src_hi[j];
            let t = u + v * tw;
            dst_lo[j] = t;
            dst_hi[j] = t + v;
        }
    }
}

#[inline(always)]
fn butterfly_e256_slice(lo: &mut [E256], hi: &mut [E256], tw: K) {
    let half = lo.len();
    if tw == K::ZERO {
        for j in 0..half {
            hi[j] += lo[j];
        }
    } else if half >= 4 {
        let mut j = 0;
        while j + 4 <= half {
            let u = E256x4::from_slice(&lo[j..]);
            let v = E256x4::from_slice(&hi[j..]);
            let t = u.add(v.mul_k(tw));
            t.write_slice(&mut lo[j..]);
            t.add(v).write_slice(&mut hi[j..]);
            j += 4;
        }
    } else {
        for j in 0..half {
            let u = lo[j];
            let v = hi[j];
            let t = u + v * tw;
            lo[j] = t;
            hi[j] = t + v;
        }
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

    #[test]
    fn fused_and_sparse_half_coset_ntt_match_full_encode_bit_exact() {
        // Test BOTH `start_log == 17` (`mu = 24`, fused `d = 1`) AND `start_log == 12` (unfused)!
        let ntt = AdditiveNtt::new(20);
        let mut s = 0xfeed_face_cafe_babeu64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for &(log_msg, rate) in &[(13usize, 1usize), (18usize, 1usize), (18usize, 2usize)] {
            let msg_len = 1usize << log_msg;
            let sub_len = msg_len >> 1;
            let msg: Vec<K> = (0..msg_len).map(|_| K(next())).collect();
            let full = ntt.encode_rs_k(&msg, rate);
            let num_hc = 2usize << rate;
            let mut dense_buf = vec![K::ZERO; sub_len];
            let mut sparse_buf = vec![K::ZERO; sub_len];
            for hc in 0..num_hc {
                ntt.encode_rs_k_half_coset(&msg, rate, hc, &mut dense_buf);
                assert_eq!(
                    &dense_buf[..],
                    &full[hc * sub_len..(hc + 1) * sub_len],
                    "fused half-coset mismatch for log_msg={log_msg} rate={rate} hc={hc}"
                );
                let mut qcols: Vec<usize> = (0..37)
                    .map(|_| (next() as usize) & (sub_len - 1))
                    .collect();
                qcols.push(0);
                qcols.push(sub_len - 1);
                qcols.sort_unstable();
                qcols.dedup();
                sparse_buf.fill(K::ZERO);
                ntt.encode_rs_k_half_coset_sparse(&msg, rate, hc, &qcols, &mut sparse_buf);
                for &c in &qcols {
                    assert_eq!(
                        sparse_buf[c], dense_buf[c],
                        "sparse half-coset mismatch at col={c} log_msg={log_msg} rate={rate} hc={hc}"
                    );
                }
            }
            // Verify pair-fused full-coset dense & sparse evaluation!
            let num_cosets = 1usize << rate;
            let mut lo_buf = vec![K::ZERO; sub_len];
            let mut hi_buf = vec![K::ZERO; sub_len];
            for c in 0..num_cosets {
                ntt.encode_rs_k_coset_fused(&msg, rate, c, &mut lo_buf, &mut hi_buf);
                assert_eq!(&lo_buf[..], &full[(2 * c) * sub_len..(2 * c + 1) * sub_len]);
                assert_eq!(&hi_buf[..], &full[(2 * c + 1) * sub_len..(2 * c + 2) * sub_len]);
                let mut qlo: Vec<usize> = (0..23).map(|_| (next() as usize) & (sub_len - 1)).collect();
                let mut qhi: Vec<usize> = (0..23).map(|_| (next() as usize) & (sub_len - 1)).collect();
                qlo.sort_unstable();
                qlo.dedup();
                qhi.sort_unstable();
                qhi.dedup();
                lo_buf.fill(K::ZERO);
                hi_buf.fill(K::ZERO);
                ntt.encode_rs_k_coset_sparse(&msg, rate, c, &qlo, &qhi, &mut lo_buf, &mut hi_buf);
                for &q in &qlo {
                    assert_eq!(lo_buf[q], full[(2 * c) * sub_len + q]);
                }
                for &q in &qhi {
                    assert_eq!(hi_buf[q], full[(2 * c + 1) * sub_len + q]);
                }
            }
        }
    }
}
