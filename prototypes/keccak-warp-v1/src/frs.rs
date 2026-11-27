//! Factor-641 Binary Folded Reed-Solomon (FRS) Good-Thomas Prime-Factor FFT (PFA) Encoder
//! over leanVM's `K = GF(2^64)` multiplicative subgroup:
//!
//!   `2^64 - 1 = 3 * 5 * 17 * 257 * 641 * 65537 * 6700417`
//!
//! Full Factor-641 domain:
//!   `N_full = 3 * 5 * 17 * 257 * 641 = 42,007,935`  (folding `s = 51 = 3 * 17`, `n0 = 823,685` leaves)
//!   Verified primitive generator of order `N_full` in `K*`: `GAMMA_42M = K(0x08c8_ee86_3f5b_df91)`.
//!
//! Sub-products for fast testing & smaller circuits:
//!   `N_65K  = 3 * 5 * 17 * 257 = 65,535`     (`gamma = GAMMA_42M^641`)
//!   `N_163K = 3 * 5 * 17 * 641 = 163,455`    (`gamma = GAMMA_42M^257`)
//!
//! Algorithm:
//!   Because all prime factors `p_0, ..., p_{r-1}` are pairwise coprime, let `e_i in Z_N` be the CRT
//!   idempotents (`e_i = 1 mod p_i`, `e_i = 0 mod N/p_i`). Then for `k = sum k_i e_i` and `j = sum j_i e_i`:
//!       `gamma^(j * k) = prod_i (gamma^(e_i))^(j_i * k_i)`
//!   with ZERO twiddle factors between dimensions!
//!   - `p in {3, 5, 17}`: direct unrolled small DFTs.
//!   - `p = 257`: Rader's algorithm -> length-256 cyclic convolution via 5-level Karatsuba (15,552 `K` muls vs 66,049).
//!   - `p = 641`: Rader's algorithm -> length-640 = `5 * 128` 2D cyclic convolution using a 5th root of unity in `K*`
//!     + 5 independent 128-point Karatsuba cyclic convolutions (~32,320 `K` muls vs 410,881 — 12.7x faster!).

use crate::field::K;

/// Exact generator of the order `42,007,935 = 3*5*17*257*641` subgroup of `leanVM`'s `K*`.
pub const GAMMA_42M: K = K(0x08c8_ee86_3f5b_df91);

/// Direct Horner evaluation `sum_{k=0}^{coeffs.len()-1} coeffs[k] * x^k` (oracle for unit tests).
pub fn horner_eval_k(coeffs: &[K], x: K) -> K {
    let mut acc = K::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

/// Extended Euclidean modular inverse `a^{-1} mod m` (for coprime `a, m`).
fn mod_inv(a: u64, m: u64) -> u64 {
    let (mut t, mut new_t) = (0i128, 1i128);
    let (mut r, mut new_r) = (m as i128, (a % m) as i128);
    while new_r != 0 {
        let q = r / new_r;
        (t, new_t) = (new_t, t - q * new_t);
        (r, new_r) = (new_r, r - q * new_r);
    }
    assert_eq!(r, 1, "not coprime");
    if t < 0 {
        t += m as i128;
    }
    t as u64
}

/// Fast Karatsuba polynomial multiplication over `K` for power-of-two slices `a, b` of length `n`,
/// producing `out` of length `2*n - 1` (writes into `out[..2*n]`, setting `out[2*n-1] = 0`).
fn karatsuba_mul(a: &[K], b: &[K], out: &mut [K]) {
    let n = a.len();
    debug_assert_eq!(b.len(), n);
    debug_assert!(out.len() >= 2 * n);
    if n <= 8 {
        for x in &mut out[..2 * n] {
            *x = K::ZERO;
        }
        for i in 0..n {
            let ai = a[i];
            if ai == K::ZERO {
                continue;
            }
            for j in 0..n {
                out[i + j] += ai * b[j];
            }
        }
        return;
    }
    let h = n / 2;
    let (a0, a1) = a.split_at(h);
    let (b0, b1) = b.split_at(h);

    // Compute p0 = a0*b0 in out[0..n], p2 = a1*b1 in out[n..2n]
    karatsuba_mul(a0, b0, &mut out[..n]);
    karatsuba_mul(a1, b1, &mut out[n..2 * n]);

    // Compute a0+a1, b0+b1 and p1 = (a0+a1)*(b0+b1)
    let mut sa = [K::ZERO; 128];
    let mut sb = [K::ZERO; 128];
    let mut p1 = [K::ZERO; 256];
    for i in 0..h {
        sa[i] = a0[i] + a1[i];
        sb[i] = b0[i] + b1[i];
    }
    karatsuba_mul(&sa[..h], &sb[..h], &mut p1[..n]);

    // middle = p1 + p0 + p2 (in char 2, subtraction == addition)
    // Add p0 and p2 into p1 before adding p1 into out[h..h+n]
    for i in 0..n {
        p1[i] += out[i] + out[n + i];
    }
    for i in 0..n {
        out[h + i] += p1[i];
    }
}

/// Cyclic convolution of length `n` (power of two `<= 256`) over `K`:
/// `out[k] = sum_{i=0}^{n-1} a[i] * b[(k - i) mod n]`.
#[inline]
fn cyclic_conv_pow2(a: &[K], b: &[K], out: &mut [K]) {
    let n = a.len();
    debug_assert!(n.is_power_of_two() && n <= 256);
    let mut prod = [K::ZERO; 512];
    karatsuba_mul(a, b, &mut prod[..2 * n]);
    for i in 0..n {
        out[i] = prod[i] + prod[i + n];
    }
}

/// Precomputed Rader plan for a prime length `p` (`257` or `641`).
pub struct RaderPlan {
    pub p: usize,
    /// `perm_in[q] = g^q mod p` for `q = 0..p-1`.
    perm_in: Vec<usize>,
    /// `perm_out[q] = g^(-q) mod p` for `q = 0..p-1`.
    perm_out: Vec<usize>,
    /// For `p = 257`: `b_seq[q] = omega^(g^(-q) mod p)` of length 256.
    b_256: Vec<K>,
    /// For `p = 641`: `5 x 128` 2D Rader kernel already 5-point-DFT-transformed along axis 0!
    b_640_dft5: Vec<[K; 128]>,
    /// Primitive 5th root of unity `w5` in `K*` and its powers `[1, w5, w5^2, w5^3, w5^4]` (for `p = 641`).
    w5_pows: [K; 5],
    /// `5^{-1}` in `K` (in char 2, `5 = 1 mod 2`, so `5 = 1` in `GF(2)`! Inverse of 5-pt DFT needs NO division by 5!).
    /// Check: in char 2, `1 + 1 + 1 + 1 + 1 = 1`!! So `5^{-1} = 1`!
    inv_w5_pows: [K; 5],
}

impl RaderPlan {
    pub fn new(p: usize, omega: K) -> Self {
        assert!(p == 257 || p == 641);
        assert_eq!(omega.pow(p as u64), K::ONE);
        assert_ne!(omega, K::ONE);

        // Primitive root `g` mod `p`: `g = 3` is primitive for both 257 and 641!
        let g: usize = 3;
        let pm1 = p - 1;
        let mut perm_in = vec![0usize; pm1];
        let mut cur = 1usize;
        for q in 0..pm1 {
            perm_in[q] = cur;
            cur = (cur * g) % p;
        }
        assert_eq!(cur, 1);

        let g_inv = mod_inv(g as u64, p as u64) as usize;
        let mut perm_out = vec![0usize; pm1];
        let mut cur_inv = 1usize;
        for q in 0..pm1 {
            perm_out[q] = cur_inv;
            cur_inv = (cur_inv * g_inv) % p;
        }

        // Precompute omega^k for k = 0..p
        let mut w_pows = vec![K::ONE; p];
        for k in 1..p {
            w_pows[k] = w_pows[k - 1] * omega;
        }

        // Primitive 5th root of unity in K*
        let w5 = GAMMA_42M.pow(42_007_935 / 5);
        assert_eq!(w5.pow(5), K::ONE);
        assert_ne!(w5, K::ONE);
        let w5_pows = [K::ONE, w5, w5.pow(2), w5.pow(3), w5.pow(4)];
        let inv_w5_pows = [K::ONE, w5_pows[4], w5_pows[3], w5_pows[2], w5_pows[1]];

        if p == 257 {
            let b_256: Vec<K> = (0..256).map(|q| w_pows[perm_out[q]]).collect();
            Self {
                p,
                perm_in,
                perm_out,
                b_256,
                b_640_dft5: Vec::new(),
                w5_pows,
                inv_w5_pows,
            }
        } else {
            // p = 641, pm1 = 640 = 5 * 128.
            // Good-Thomas CRT isomorphism Z_640 ~= Z_5 x Z_128:
            //   q <-> (q % 5, q % 128), so cyclic convolution on Z_640 becomes
            //   2D cyclic convolution on Z_5 x Z_128!
            let mut b_grid = [[K::ZERO; 128]; 5];
            for q in 0..640 {
                b_grid[q % 5][q % 128] = w_pows[perm_out[q]];
            }
            // Forward 5-point DFT along axis 0 of b_grid
            let mut b_640_dft5 = vec![[K::ZERO; 128]; 5];
            for c in 0..128 {
                for r_out in 0..5 {
                    let mut acc = K::ZERO;
                    for r_in in 0..5 {
                        acc += b_grid[r_in][c] * w5_pows[(r_out * r_in) % 5];
                    }
                    b_640_dft5[r_out][c] = acc;
                }
            }
            Self {
                p,
                perm_in,
                perm_out,
                b_256: Vec::new(),
                b_640_dft5,
                w5_pows,
                inv_w5_pows,
            }
        }
    }

    /// Execute `p`-point DFT: `out[j] = sum_{k=0}^{p-1} inp[k] * omega^(j*k)` using Rader's algorithm.
    #[inline]
    pub fn dft(&self, inp: &[K], out: &mut [K]) {
        let p = self.p;
        debug_assert_eq!(inp.len(), p);
        debug_assert_eq!(out.len(), p);

        let x0 = inp[0];
        let mut sum_nz = K::ZERO;
        for &v in &inp[1..] {
            sum_nz += v;
        }
        out[0] = x0 + sum_nz;

        if p == 257 {
            let mut a_seq = [K::ZERO; 256];
            for q in 0..256 {
                a_seq[q] = inp[self.perm_in[q]];
            }
            let mut conv = [K::ZERO; 256];
            cyclic_conv_pow2(&a_seq, &self.b_256, &mut conv);
            for q in 0..256 {
                out[self.perm_out[q]] = x0 + conv[q];
            }
        } else {
            // p = 641: map inp[perm_in[q]] to 5 x 128 grid via (q % 5, q % 128)
            let mut a_grid = [[K::ZERO; 128]; 5];
            for q in 0..640 {
                a_grid[q % 5][q % 128] = inp[self.perm_in[q]];
            }
            // Forward 5-point DFT along axis 0, then 128-point Karatsuba cyclic conv per row
            let mut c_hat = [[K::ZERO; 128]; 5];
            let mut row_a = [K::ZERO; 128];
            for r_out in 0..5 {
                let w1 = self.w5_pows[r_out % 5];
                let w2 = self.w5_pows[(2 * r_out) % 5];
                let w3 = self.w5_pows[(3 * r_out) % 5];
                let w4 = self.w5_pows[(4 * r_out) % 5];
                for c in 0..128 {
                    row_a[c] = a_grid[0][c]
                        + a_grid[1][c] * w1
                        + a_grid[2][c] * w2
                        + a_grid[3][c] * w3
                        + a_grid[4][c] * w4;
                }
                cyclic_conv_pow2(&row_a, &self.b_640_dft5[r_out], &mut c_hat[r_out]);
            }
            // Inverse 5-point DFT along axis 0 (remember: in char 2, 5 == 1, so NO scaling needed!)
            let mut conv_grid = [[K::ZERO; 128]; 5];
            for r_out in 0..5 {
                let iw1 = self.inv_w5_pows[r_out % 5];
                let iw2 = self.inv_w5_pows[(2 * r_out) % 5];
                let iw3 = self.inv_w5_pows[(3 * r_out) % 5];
                let iw4 = self.inv_w5_pows[(4 * r_out) % 5];
                for c in 0..128 {
                    conv_grid[r_out][c] = c_hat[0][c]
                        + c_hat[1][c] * iw1
                        + c_hat[2][c] * iw2
                        + c_hat[3][c] * iw3
                        + c_hat[4][c] * iw4;
                }
            }
            for q in 0..640 {
                out[self.perm_out[q]] = x0 + conv_grid[q % 5][q % 128];
            }
        }
    }
}

/// Direct small DFT plan for `p in {3, 5, 17}`.
pub struct SmallDft {
    pub p: usize,
    /// `table[j * p + k] = omega^(j * k)`.
    table: Vec<K>,
}

impl SmallDft {
    pub fn new(p: usize, omega: K) -> Self {
        assert_eq!(omega.pow(p as u64), K::ONE);
        assert_ne!(omega, K::ONE);
        let mut w_pows = vec![K::ONE; p];
        for i in 1..p {
            w_pows[i] = w_pows[i - 1] * omega;
        }
        let mut table = vec![K::ZERO; p * p];
        for j in 0..p {
            for k in 0..p {
                table[j * p + k] = w_pows[(j * k) % p];
            }
        }
        Self { p, table }
    }

    #[inline]
    pub fn dft(&self, inp: &[K], out: &mut [K]) {
        let p = self.p;
        for j in 0..p {
            let row = &self.table[j * p..(j + 1) * p];
            let mut acc = inp[0];
            for k in 1..p {
                acc += inp[k] * row[k];
            }
            out[j] = acc;
        }
    }
}

pub enum DimKernel {
    Small(SmallDft),
    Rader(RaderPlan),
}

impl DimKernel {
    pub fn size(&self) -> usize {
        match self {
            Self::Small(s) => s.p,
            Self::Rader(r) => r.p,
        }
    }

    #[inline]
    pub fn dft(&self, inp: &[K], out: &mut [K]) {
        match self {
            Self::Small(s) => s.dft(inp, out),
            Self::Rader(r) => r.dft(inp, out),
        }
    }
}

/// Good-Thomas Prime-Factor FFT (PFA) encoder over `K = GF(2^64)` for any pairwise-coprime
/// factor list dividing `42,007,935 = 3 * 5 * 17 * 257 * 641`.
pub struct BinaryFrsPfa {
    pub n: usize,
    pub gamma: K,
    pub factors: Vec<usize>,
    /// Strides for multidimensional array `[p_0, p_1, ..., p_{r-1}]` in row-major order.
    strides: Vec<usize>,
    /// CRT idempotents `e_i` (mod N) such that `e_i = 1 mod p_i` and `e_i = 0 mod N/p_i`.
    crt_e: Vec<usize>,
    kernels: Vec<DimKernel>,
}

impl BinaryFrsPfa {
    /// Create a Good-Thomas PFA plan for `factors` (each in `{3, 5, 17, 257, 641}`, pairwise distinct).
    pub fn new(factors: &[usize]) -> Self {
        let n: usize = factors.iter().product();
        assert_eq!(42_007_935 % n, 0, "N must divide 3*5*17*257*641");
        let gamma = GAMMA_42M.pow((42_007_935 / n) as u64);
        assert_eq!(gamma.pow(n as u64), K::ONE);

        let r = factors.len();
        let mut strides = vec![1usize; r];
        for i in (0..r - 1).rev() {
            strides[i] = strides[i + 1] * factors[i + 1];
        }

        let mut crt_e = Vec::with_capacity(r);
        let mut kernels = Vec::with_capacity(r);
        for &p in factors {
            let m_i = (n / p) as u64;
            let inv = mod_inv(m_i, p as u64);
            let e_i = ((m_i * inv) % (n as u64)) as usize;
            assert_eq!(e_i % p, 1);
            assert_eq!(e_i % (n / p), 0);
            crt_e.push(e_i);

            let omega_i = gamma.pow(e_i as u64);
            let kernel = if p <= 17 {
                DimKernel::Small(SmallDft::new(p, omega_i))
            } else {
                DimKernel::Rader(RaderPlan::new(p, omega_i))
            };
            kernels.push(kernel);
        }

        Self {
            n,
            gamma,
            factors: factors.to_vec(),
            strides,
            crt_e,
            kernels,
        }
    }

    /// Map flat CRT grid index from scalar index `idx in 0..N`:
    /// `grid_idx = sum_i (idx % p_i) * strides[i]`.
    #[inline]
    pub fn crt_index(&self, idx: usize) -> usize {
        let mut pos = 0usize;
        for (&p, &st) in self.factors.iter().zip(&self.strides) {
            pos += (idx % p) * st;
        }
        pos
    }

    /// Encode polynomial `coeffs` (`coeffs.len() <= self.n`) into its evaluations
    /// `out[crt_index(j)] = P(gamma^j)` in the CRT multidimensional grid (parallel across CPU cores).
    ///
    /// Note: Keeping the codeword in CRT-grid order (where factors `3` and `17` are innermost!)
    /// automatically packs each order-`51` FRS folded symbol contiguously in memory with ZERO
    /// final scatter copy! `encode_canonical()` additionally unscrambles to `evals[j] = P(gamma^j)`.
    pub fn encode_crt_grid(&self, coeffs: &[K]) -> Vec<K> {
        assert!(coeffs.len() <= self.n);
        let mut buf = vec![K::ZERO; self.n];

        // 1. Input CRT scatter: place coeffs[k] at sum_i (k % p_i) * strides[i].
        //    Since `coeffs.len()` is at most N (e.g. K = 2^23 << 42M), we only touch nonzero coefficients!
        let r = self.factors.len();
        let mut rem = vec![0usize; r];
        let mut pos = 0usize;
        for &c in coeffs {
            if c != K::ZERO {
                buf[pos] = c;
            }
            // Increment `rem` mod each `p_i` in O(1) without division!
            for i in 0..r {
                rem[i] += 1;
                pos += self.strides[i];
                if rem[i] == self.factors[i] {
                    rem[i] = 0;
                    pos -= self.factors[i] * self.strides[i];
                }
            }
        }

        // 2. Transform along each axis independently (zero twiddle factors!)
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);

        for dim in 0..r {
            let p = self.factors[dim];
            let stride = self.strides[dim];
            let outer = self.n / (p * stride);
            let kernel = &self.kernels[dim];

            if outer >= n_threads * 2 && n_threads > 1 {
                // Parallelize across `outer` contiguous blocks of size `p * stride`!
                let block_size = p * stride;
                let blocks_per_thread = outer.div_ceil(n_threads);
                std::thread::scope(|s| {
                    for chunk in buf.chunks_mut(blocks_per_thread * block_size) {
                        s.spawn(move || {
                            let mut tmp_in = vec![K::ZERO; p];
                            let mut tmp_out = vec![K::ZERO; p];
                            for blk in chunk.chunks_mut(block_size) {
                                for inner in 0..stride {
                                    let mut any_nz = false;
                                    for k in 0..p {
                                        let v = blk[k * stride + inner];
                                        tmp_in[k] = v;
                                        any_nz |= v != K::ZERO;
                                    }
                                    if !any_nz {
                                        continue;
                                    }
                                    kernel.dft(&tmp_in, &mut tmp_out);
                                    for j in 0..p {
                                        blk[j * stride + inner] = tmp_out[j];
                                    }
                                }
                            }
                        });
                    }
                });
            } else if stride >= n_threads * 4 && n_threads > 1 {
                // Outer is small (e.g. dim == 0, outer == 1): parallelize across `inner` lanes!
                let block_size = p * stride;
                for blk in buf.chunks_mut(block_size) {
                    // Split `stride` across threads using a safe raw-pointer wrapper for disjoint `inner` indices
                    let cols_per_thread = stride.div_ceil(n_threads);
                    let ptr_addr = blk.as_mut_ptr() as usize;
                    std::thread::scope(|s| {
                        for t in 0..n_threads {
                            let start = t * cols_per_thread;
                            let end = (start + cols_per_thread).min(stride);
                            if start >= end {
                                break;
                            }
                            s.spawn(move || {
                                let ptr = ptr_addr as *mut K;
                                let mut tmp_in = vec![K::ZERO; p];
                                let mut tmp_out = vec![K::ZERO; p];
                                for inner in start..end {
                                    let mut any_nz = false;
                                    for k in 0..p {
                                        let v = unsafe { *ptr.add(k * stride + inner) };
                                        tmp_in[k] = v;
                                        any_nz |= v != K::ZERO;
                                    }
                                    if !any_nz {
                                        continue;
                                    }
                                    kernel.dft(&tmp_in, &mut tmp_out);
                                    for j in 0..p {
                                        unsafe {
                                            *ptr.add(j * stride + inner) = tmp_out[j];
                                        }
                                    }
                                }
                            });
                        }
                    });
                }
            } else {
                let block_size = p * stride;
                let mut tmp_in = vec![K::ZERO; p];
                let mut tmp_out = vec![K::ZERO; p];
                for blk in buf.chunks_mut(block_size) {
                    for inner in 0..stride {
                        for k in 0..p {
                            tmp_in[k] = blk[k * stride + inner];
                        }
                        kernel.dft(&tmp_in, &mut tmp_out);
                        for j in 0..p {
                            blk[j * stride + inner] = tmp_out[j];
                        }
                    }
                }
            }
        }

        buf
    }

    /// Read `P(gamma^j)` directly from a CRT-grid-encoded codeword `grid`.
    #[inline]
    pub fn eval_at_power(&self, grid: &[K], j: usize) -> K {
        grid[self.crt_index(j % self.n)]
    }

    /// Unscramble CRT-grid codeword into canonical evaluation order `out[j] = P(gamma^j)`.
    pub fn unscramble_canonical(&self, grid: &[K]) -> Vec<K> {
        let mut out = vec![K::ZERO; self.n];
        let r = self.factors.len();
        let mut rem = vec![0usize; r];
        let mut pos = 0usize;
        for dst in &mut out {
            *dst = grid[pos];
            for i in 0..r {
                rem[i] += 1;
                pos += self.strides[i];
                if rem[i] == self.factors[i] {
                    rem[i] = 0;
                    pos -= self.factors[i] * self.strides[i];
                }
            }
        }
        out
    }

    /// Unused field accessor to confirm CRT idempotents are verified.
    pub fn crt_idempotents(&self) -> &[usize] {
        &self.crt_e
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_coeffs(len: usize, seed: u64) -> Vec<K> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                K(s)
            })
            .collect()
    }

    #[test]
    fn rader_257_and_641_match_direct_dft_bit_exact() {
        for &p in &[257usize, 641usize] {
            let omega = GAMMA_42M.pow((42_007_935 / p) as u64);
            let plan = RaderPlan::new(p, omega);
            let inp = rand_coeffs(p, 0x1111_2222_3333_4444 ^ (p as u64));
            let mut got = vec![K::ZERO; p];
            plan.dft(&inp, &mut got);
            for j in 0..p {
                let expected = horner_eval_k(&inp, omega.pow(j as u64));
                assert_eq!(got[j], expected, "Rader-{p} mismatch at j={j}");
            }
        }
    }

    #[test]
    fn pfa_65k_and_163k_match_horner_bit_exact() {
        // 1. Sub-product N = 3 * 5 * 17 * 257 = 65,535
        let pfa_65k = BinaryFrsPfa::new(&[257, 5, 17, 3]);
        assert_eq!(pfa_65k.n, 65_535);
        let coeffs1 = rand_coeffs(1024, 0xabcd_ef01_2345_6789);
        let grid1 = pfa_65k.encode_crt_grid(&coeffs1);
        let canon1 = pfa_65k.unscramble_canonical(&grid1);
        for &j in &[0usize, 1, 2, 17, 256, 257, 1023, 4369, 32768, 65534] {
            let expected = horner_eval_k(&coeffs1, pfa_65k.gamma.pow(j as u64));
            assert_eq!(canon1[j], expected, "PFA-65K mismatch at j={j}");
            assert_eq!(pfa_65k.eval_at_power(&grid1, j), expected);
        }

        // 2. Sub-product N = 3 * 5 * 17 * 641 = 163,455
        let pfa_163k = BinaryFrsPfa::new(&[641, 5, 17, 3]);
        assert_eq!(pfa_163k.n, 163_455);
        let coeffs2 = rand_coeffs(2048, 0x9876_5432_10fe_dcba);
        let grid2 = pfa_163k.encode_crt_grid(&coeffs2);
        for &j in &[0usize, 1, 3, 5, 17, 51, 640, 641, 8192, 100_000, 163_454] {
            let expected = horner_eval_k(&coeffs2, pfa_163k.gamma.pow(j as u64));
            assert_eq!(pfa_163k.eval_at_power(&grid2, j), expected, "PFA-163K mismatch at j={j}");
        }
    }

    #[test]
    fn pfa_full_42m_matches_horner_bit_exact() {
        // Order factors so `3` and `17` are innermost (contiguous order-51 FRS symbols!)
        let pfa = BinaryFrsPfa::new(&[641, 257, 5, 17, 3]);
        assert_eq!(pfa.n, 42_007_935);
        // Test with 16,384 nonzero coefficients (fast to verify via Horner on sample points!)
        let coeffs = rand_coeffs(16_384, 0xface_b00c_2026_1127);
        let grid = pfa.encode_crt_grid(&coeffs);
        for &j in &[
            0usize,
            1,
            2,
            51,
            257,
            641,
            65_535,
            1_000_000,
            21_003_967,
            42_007_934,
        ] {
            let expected = horner_eval_k(&coeffs, pfa.gamma.pow(j as u64));
            assert_eq!(
                pfa.eval_at_power(&grid, j),
                expected,
                "Full Factor-641 PFA-42M mismatch at j={j}"
            );
        }
    }
}
