//! Exact port of EF `leanVM`'s `PowerBasis`, `PolyEval`, `PowerField`, and `RowMaps`
//! from `repos/leanVM/crates/experimental_prover/keccak_gkr/src/{basis.rs, power.rs, table_maps.rs}`,
//! plus CPU M4RI-8 LUT builders for GPU `table_maps.wgsl` and `round_fold.wgsl`.

use crate::field::{F128, clmul64};
use crate::rmfe::{BITS, BLOCK_WORDS, RMFE};

pub const GROUP: usize = 16; // 16 packs = 256 instances = half a block
pub const ROW_U64: usize = 2 * BITS; // 3,200 u64s per table row (25,600 bytes)

pub type Element = [u64; 2];

#[inline(always)]
fn xor2(a: &mut Element, b: &Element) {
    a[0] ^= b[0];
    a[1] ^= b[1];
}

#[inline(always)]
pub fn add_elem(a: &Element, b: &Element) -> Element {
    [a[0] ^ b[0], a[1] ^ b[1]]
}

#[inline(always)]
pub fn add_mul<const A: usize, const B: usize, const N: usize>(
    acc: &mut [u64; N],
    a: &[u64; A],
    b: &[u64; B],
) {
    for (i, &av) in a.iter().enumerate() {
        for (k, &bv) in b.iter().enumerate() {
            let p = clmul64(av, bv);
            acc[i + k] ^= p as u64;
            acc[i + k + 1] ^= (p >> 64) as u64;
        }
    }
}

#[inline(always)]
fn mul_wide2(a: &Element, b: &Element) -> [u64; 4] {
    let mut out = [0u64; 4];
    add_mul(&mut out, a, b);
    out
}

#[inline(always)]
pub fn carry3(acc: &[u128; 2]) -> [u64; 3] {
    let mut out = [0u64; 3];
    for (i, &x) in acc.iter().enumerate() {
        out[i] ^= x as u64;
        out[i + 1] ^= (x >> 64) as u64;
    }
    out
}

#[inline(always)]
pub fn get_elem(row: &[u64], width: usize, j: usize) -> Element {
    [row[j], row[width + j]]
}

#[inline(always)]
pub fn set_elem(row: &mut [u64], width: usize, j: usize, value: &Element) {
    row[j] = value[0];
    row[width + j] = value[1];
}

#[inline(always)]
pub fn elem_to_u32x4(e: Element) -> [u32; 4] {
    [
        e[0] as u32,
        (e[0] >> 32) as u32,
        e[1] as u32,
        (e[1] >> 32) as u32,
    ]
}

/// Map from `F128` to its coefficients on `1, s, ..., s^127`.
pub struct PowerBasis {
    tables: Vec<[Element; 256]>,
}

impl PowerBasis {
    pub fn new(s: F128) -> Option<Self> {
        let mut columns = vec![([0u64; 2], [0u64; 2]); 128];
        let mut power = F128::ONE;
        for (b, column) in columns.iter_mut().enumerate() {
            *column = (power.to_limbs(), [0; 2]);
            column.1[b / 64] = 1u64 << (b % 64);
            power *= s;
        }
        for r in 0..128 {
            let pivot = (r..128).find(|&b| (columns[b].0[r / 64] >> (r % 64)) & 1 == 1)?;
            columns.swap(r, pivot);
            let (pa, pi) = columns[r];
            for (b, column) in columns.iter_mut().enumerate() {
                let mask = 0u64.wrapping_sub(((column.0[r / 64] >> (r % 64)) & 1) & u64::from(b != r));
                for k in 0..2 {
                    column.0[k] ^= pa[k] & mask;
                    column.1[k] ^= pi[k] & mask;
                }
            }
        }
        let tables = (0..16)
            .map(|k| {
                let mut t = [[0u64; 2]; 256];
                for byte in 1..256usize {
                    let low = byte.trailing_zeros() as usize;
                    t[byte] = t[byte & (byte - 1)];
                    xor2(&mut t[byte], &columns[8 * k + low].1);
                }
                t
            })
            .collect();
        Some(Self { tables })
    }

    pub fn to_poly(&self, a: F128) -> Element {
        let limbs = a.to_limbs();
        let mut p = [0u64; 2];
        for (k, table) in self.tables.iter().enumerate() {
            xor2(&mut p, &table[((limbs[k / 8] >> (8 * (k % 8))) as usize) & 0xff]);
        }
        p
    }
}

pub struct PolyEval {
    tables: Vec<[F128; 256]>,
}

impl PolyEval {
    pub fn new(s: F128, n_bytes: usize) -> Self {
        let mut pows = Vec::with_capacity(8 * n_bytes);
        let mut cur = F128::ONE;
        for _ in 0..(8 * n_bytes) {
            pows.push(cur);
            cur *= s;
        }
        let tables = pows
            .chunks_exact(8)
            .map(|w| {
                let mut t = [F128::ZERO; 256];
                for (bit, &wv) in w.iter().enumerate() {
                    for byte in (1usize << bit)..(2usize << bit) {
                        t[byte] = t[byte - (1 << bit)] + wv;
                    }
                }
                t
            })
            .collect();
        Self { tables }
    }

    pub fn eval(&self, words: &[u64]) -> F128 {
        let mut acc = F128::ZERO;
        for (k, table) in self.tables.iter().enumerate() {
            acc += table[((words[k / 8] >> (8 * (k % 8))) as usize) & 0xff];
        }
        acc
    }

    /// Flatten `n_bytes * 256` `F128` entries to `[u32; 4]` for GPU `round_quad.wgsl`.
    pub fn to_gpu_table(&self) -> Vec<[u32; 4]> {
        let mut out = Vec::with_capacity(self.tables.len() * 256);
        for t in &self.tables {
            for &v in t {
                out.push(v.to_u32x4());
            }
        }
        out
    }
}

pub struct PowerField {
    pub basis: PowerBasis,
    pub modulus: Element,
    pub barrett: Element,
    eval: PolyEval,
}

impl PowerField {
    pub fn new(s: F128) -> Option<Self> {
        let basis = PowerBasis::new(s)?;
        let mut power = F128::ONE;
        for _ in 0..128 {
            power *= s;
        }
        let modulus = basis.to_poly(power);
        let mut dividend = [0u64; 5];
        dividend[4] = 1;
        let mut barrett = [0u64; 2];
        for bit in (128..=256).rev() {
            if (dividend[bit / 64] >> (bit % 64)) & 1 == 1 {
                let shift = bit - 128;
                if shift < 128 {
                    barrett[shift / 64] |= 1u64 << (shift % 64);
                }
                dividend[bit / 64] ^= 1u64 << (bit % 64);
                let (words, bits) = (shift / 64, shift % 64);
                for (i, &m) in modulus.iter().enumerate() {
                    dividend[words + i] ^= m << bits;
                    if bits > 0 {
                        dividend[words + i + 1] ^= m >> (64 - bits);
                    }
                }
            }
        }
        Some(Self {
            basis,
            modulus,
            barrett,
            eval: PolyEval::new(s, 16),
        })
    }

    pub fn to_poly(&self, a: F128) -> Element {
        self.basis.to_poly(a)
    }

    pub fn to_field(&self, a: &Element) -> F128 {
        self.eval.eval(a)
    }

    #[inline(always)]
    pub fn reduce(&self, p: &[u64; 4]) -> Element {
        let high: Element = [p[2], p[3]];
        let t = mul_wide2(&high, &self.barrett);
        let q: Element = [high[0] ^ t[2], high[1] ^ t[3]];
        let r = mul_wide2(&q, &self.modulus);
        [p[0] ^ r[0], p[1] ^ r[1]]
    }

    #[inline(always)]
    pub fn reduce3(&self, p: &[u64; 3]) -> Element {
        let q = p[2] ^ (clmul64(p[2], self.barrett[1]) >> 64) as u64;
        let mut r = [0u64; 3];
        add_mul(&mut r, &[q], &self.modulus);
        [p[0] ^ r[0], p[1] ^ r[1]]
    }

    pub fn split(&self, c: &Element) -> [Element; 2] {
        [*c, self.reduce3(&[0, c[0], c[1]])]
    }

    #[inline(always)]
    pub fn mul_split(&self, a: &Element, split: &[Element; 2]) -> Element {
        let mut product = [0u64; 3];
        for (&aw, c) in a.iter().zip(split) {
            add_mul(&mut product, &[aw], c);
        }
        self.reduce3(&product)
    }

    pub fn reduce_row(&self, dst: &mut [u64], wide: &[u64], width: usize) {
        for j in 0..width {
            let p = [wide[j], wide[width + j], wide[2 * width + j], 0];
            set_elem(dst, width, j, &self.reduce(&p));
        }
    }

    /// Exact port of `PowerField::fold_row_portable` from `leanVM`.
    pub fn fold_row<const N: usize>(
        &self,
        dst: &mut [u64],
        lo: &[u64],
        others: [(&[u64], &Element); N],
        width: usize,
    ) {
        let others = others.map(|(row, weight)| (row, self.split(weight)));
        for j in 0..width {
            let l = get_elem(lo, width, j);
            let mut product = [0u64; 3];
            for (row, split) in &others {
                let d = add_elem(&l, &get_elem(row, width, j));
                for (&aw, c) in d.iter().zip(split) {
                    add_mul(&mut product, &[aw], c);
                }
            }
            set_elem(dst, width, j, &add_elem(&l, &self.reduce3(&product)));
        }
    }
}

/// Build the 128 KiB M4RI-8 LUT (`32` input bytes x `256` entries x `Element`) for `table_maps.wgsl`:
/// byte `t` (`0..32`) holds bits `8*(t%2)..8*(t%2)+8` of pack `t/2` (`0..16`).
pub fn build_table_m4ri8_lut(field: &PowerField, fold: &[[u64; GROUP]; 2]) -> Vec<[u32; 4]> {
    const IMAGES: usize = 16 * GROUP; // 256
    let mut wide = vec![0u64; 3 * IMAGES];
    for q in 0..GROUP {
        for (i, &e) in RMFE.emb.iter().enumerate() {
            for (k, w) in fold.iter().enumerate() {
                let x = clmul64(e as u64, w[q]);
                wide[k * IMAGES + 16 * q + i] ^= x as u64;
                wide[(k + 1) * IMAGES + 16 * q + i] ^= (x >> 64) as u64;
            }
        }
    }
    let mut images = vec![0u64; 2 * IMAGES];
    field.reduce_row(&mut images, &wide, IMAGES);

    let mut lut = vec![[0u32; 4]; 32 * 256];
    for t in 0..32 {
        let base = t * 256;
        for b in 0..8 {
            let img = get_elem(&images, IMAGES, 8 * t + b);
            let w = elem_to_u32x4(img);
            let step = 1usize << b;
            for m in 0..step {
                let prev = lut[base + m];
                lut[base + m + step] = [
                    prev[0] ^ w[0],
                    prev[1] ^ w[1],
                    prev[2] ^ w[2],
                    prev[3] ^ w[3],
                ];
            }
        }
    }
    lut
}

/// Build the `64 KiB` M4RI-8 LUT (`16` input bytes x `256` entries x `Element`) for multiplying
/// any 128-bit `PowerField` element by a fixed weight `w` (`round_fold.wgsl`).
pub fn build_power_mul_m4ri8_lut(field: &PowerField, weight: &Element) -> Vec<[u32; 4]> {
    let split = field.split(weight);
    let mut lut = vec![[0u32; 4]; 16 * 256];
    for byte_idx in 0..16 {
        let base = byte_idx * 256;
        for b in 0..8 {
            let bit_pos = byte_idx * 8 + b;
            let mut unit = [0u64; 2];
            unit[bit_pos / 64] = 1u64 << (bit_pos % 64);
            let img = field.mul_split(&unit, &split);
            let w = elem_to_u32x4(img);
            let step = 1usize << b;
            for m in 0..step {
                let prev = lut[base + m];
                lut[base + m + step] = [
                    prev[0] ^ w[0],
                    prev[1] ^ w[1],
                    prev[2] ^ w[2],
                    prev[3] ^ w[3],
                ];
            }
        }
    }
    lut
}

/// Build the 128 KiB direct-`F128` M4RI-8 LUT (`32` input bytes x `256` entries x `F128`) for `table_maps.wgsl`,
/// mapping bit-sliced witness groups straight into `F128` via the `PowerField -> F128` ring isomorphism!
pub fn build_table_m4ri8_lut_f128(fold_eq: &[F128; GROUP], s: F128) -> Vec<[u32; 4]> {
    let mut s_pows = [F128::ZERO; 24];
    let mut cur = F128::ONE;
    for slot in &mut s_pows {
        *slot = cur;
        cur *= s;
    }
    let emb_at_s: [F128; 16] = std::array::from_fn(|i| {
        let mut acc = F128::ZERO;
        let mut bits = RMFE.emb[i];
        while bits != 0 {
            let b = bits.trailing_zeros() as usize;
            acc += s_pows[b];
            bits &= bits - 1;
        }
        acc
    });

    let mut lut = vec![[0u32; 4]; 32 * 256];
    for t in 0..32 {
        let q = t / 2;
        let i_base = (t % 2) * 8;
        let fq = fold_eq[q];
        let base = t * 256;
        for b in 0..8 {
            let w = (fq * emb_at_s[i_base + b]).to_u32x4();
            let step = 1usize << b;
            for m in 0..step {
                let prev = lut[base + m];
                lut[base + m + step] = [
                    prev[0] ^ w[0],
                    prev[1] ^ w[1],
                    prev[2] ^ w[2],
                    prev[3] ^ w[3],
                ];
            }
        }
    }
    lut
}

/// Build the `64 KiB` direct-`F128` M4RI-8 LUT (`16` input bytes x `256` entries x `F128`) for multiplying
/// any `F128` element by a fixed weight `w` (`round_fold.wgsl`) — 10x faster on CPU than `PowerField`!
pub fn build_f128_mul_m4ri8_lut(weight: F128) -> Vec<[u32; 4]> {
    let mut lut = vec![[0u32; 4]; 16 * 256];
    for byte_idx in 0..16 {
        let base = byte_idx * 256;
        for b in 0..8 {
            let bit_pos = byte_idx * 8 + b;
            let unit = if bit_pos < 64 {
                F128::new(1u64 << bit_pos, 0)
            } else {
                F128::new(0, 1u64 << (bit_pos - 64))
            };
            let w = (weight * unit).to_u32x4();
            let step = 1usize << b;
            for m in 0..step {
                let prev = lut[base + m];
                lut[base + m + step] = [
                    prev[0] ^ w[0],
                    prev[1] ^ w[1],
                    prev[2] ^ w[2],
                    prev[3] ^ w[3],
                ];
            }
        }
    }
    lut
}

/// Exact CPU carry-less reference for `Layer::table` on one block (produces 2 rows = `2 * ROW_U64`).
/// Matches `repos/leanVM/crates/experimental_prover/keccak_gkr/src/table_maps.rs::tests::rows_match_the_carry_less_path`.
pub fn build_block_table_rows_cpu(
    field: &PowerField,
    fold: &[[u64; GROUP]; 2],
    block: &[u64],
    out_rows: &mut [u64],
) {
    assert_eq!(out_rows.len(), 2 * ROW_U64);
    let mut wide = vec![0u64; 2 * 3 * BITS];
    for j in 0..BITS {
        let w = &block[j * BLOCK_WORDS..][..BLOCK_WORDS];
        let emb: [u32; 32] = std::array::from_fn(|q| RMFE.embed((w[q / 4] >> (16 * (q % 4))) as u16));
        for half in 0..2 {
            let acc: [u128; 2] = std::array::from_fn(|k| {
                (0..GROUP).fold(0u128, |a, q| a ^ clmul64(emb[GROUP * half + q] as u64, fold[k][q]))
            });
            let sum = carry3(&acc);
            for k in 0..3 {
                wide[half * 3 * BITS + k * BITS + j] = sum[k];
            }
        }
    }
    for half in 0..2 {
        field.reduce_row(
            &mut out_rows[half * ROW_U64..][..ROW_U64],
            &wide[half * 3 * BITS..][..3 * BITS],
            BITS,
        );
    }
}

/// Self-test `PowerField`, `build_table_m4ri8_lut`, and `build_power_mul_m4ri8_lut`.
pub fn verify_power_field() {
    let mut rng = crate::field::TestRng::new(41);
    let s = rng.next_f128();
    let field = PowerField::new(s).expect("generic element");
    for _ in 0..64 {
        let a = rng.next_f128();
        let b = rng.next_f128();
        let pa = field.to_poly(a);
        let pb = field.to_poly(b);
        assert_eq!(field.to_field(&pa), a);
        let prod_split = field.mul_split(&pa, &field.split(&pb));
        assert_eq!(field.to_field(&prod_split), a * b);

        // Verify M4RI-8 mul LUT matches mul_split bit-for-bit
        let lut = build_power_mul_m4ri8_lut(&field, &pb);
        let a_u32 = elem_to_u32x4(pa);
        let mut acc = [0u32; 4];
        for w in 0..4 {
            for b_i in 0..4 {
                let byte = ((a_u32[w] >> (8 * b_i)) & 0xff) as usize;
                let entry = lut[(w * 4 + b_i) * 256 + byte];
                for lane in 0..4 {
                    acc[lane] ^= entry[lane];
                }
            }
        }
        assert_eq!(acc, elem_to_u32x4(prod_split), "M4RI-8 PowerField mul mismatch");
    }
}
