//! Exact CPU reference for EF `leanVM`'s `Layer::skip_sums` and `Round::quad_sums`,
//! plus 24-point GF(2^8) residue + `crt_eval_s` precomputation for `skip_sums.wgsl`.

use crate::field::{F128, clmul64};
use crate::power::{Element, GROUP, PolyEval, PowerField, ROW_U64, add_elem, add_mul, carry3, get_elem};
use crate::rmfe::{BITS, BLOCK_LEN, BLOCK_WORDS, RMFE, row_positions};

pub const TERNARY: usize = 81; // 3^4
pub const MIXED: usize = TERNARY - GROUP; // 65

/// Exact 65-entry 16-bit subset masks for `extend_group`:
/// bit `q` of `masks[p]` is 1 iff `extend_group(v)[p]` XORs `v[q]`.
/// Generated directly by running `extend_group` on basis vectors `[1 << 0, ..., 1 << 15]`!
pub fn build_skip_mix_masks() -> [u32; MIXED] {
    let basis: [u32; GROUP] = std::array::from_fn(|q| 1u32 << q);
    extend_group(&basis)
}

/// Exact `extend_group` from `repos/leanVM/crates/experimental_prover/keccak_gkr/src/kernels.rs`.
pub fn extend_group(v: &[u32; GROUP]) -> [u32; MIXED] {
    let q = |k: usize| -> [u32; 4] { v[4 * k..][..4].try_into().unwrap() };
    let x = |a: [u32; 4], b: [u32; 4]| -> [u32; 4] { std::array::from_fn(|l| a[l] ^ b[l]) };
    let (w4, w5) = (x(q(0), q(1)), x(q(2), q(3)));
    let w = [
        q(0),
        q(1),
        q(2),
        q(3),
        w4,
        w5,
        x(q(0), q(2)),
        x(q(1), q(3)),
        x(w4, w5),
    ];
    let mut out = [0u32; MIXED];
    for (k, wk) in w[4..].iter().enumerate() {
        out[4 * k..][..4].copy_from_slice(wk);
    }
    for (k, wk) in w.iter().enumerate() {
        out[20 + 4 * k..][..4].copy_from_slice(&[
            wk[0] ^ wk[1],
            wk[2] ^ wk[3],
            wk[0] ^ wk[2],
            wk[1] ^ wk[3],
        ]);
        out[56 + k] = wk[0] ^ wk[1] ^ wk[2] ^ wk[3];
    }
    out
}

/// Exact CPU reference for `Layer::skip_sums` (`mixed` 65 outputs as `F128` after `PolyEval::new(s, 40)`),
/// matching `prover.rs:361-405` bit-for-bit.
pub fn skip_sums_cpu(
    blocks: &[u64],
    n_tasks: usize,
    weight_polys: &[Element; BITS],
    group_weights_poly: &[Element], // length = 2 * n_tasks
    s: F128,
) -> [F128; MIXED] {
    assert_eq!(blocks.len(), n_tasks * BLOCK_LEN);
    assert_eq!(group_weights_poly.len(), 2 * n_tasks);

    let mut total = [[0u64; 5]; MIXED];
    for task in 0..n_tasks {
        let block = &blocks[task * BLOCK_LEN..(task + 1) * BLOCK_LEN];
        let mut block_acc = [[[0u128; 2]; MIXED]; 2];
        for r in 0..5 {
            for z in 0..64 {
                let js = row_positions(r, z);
                let mut ext = [[[0u32; MIXED]; 2]; 5];
                for x in 0..5 {
                    let w = &block[js[x] * BLOCK_WORDS..][..BLOCK_WORDS];
                    let emb: [u32; 32] =
                        std::array::from_fn(|q| RMFE.embed((w[q / 4] >> (16 * (q % 4))) as u16));
                    for half in 0..2 {
                        ext[x][half] = extend_group(emb[GROUP * half..][..GROUP].try_into().unwrap());
                    }
                }
                for half in 0..2 {
                    for x in 0..5 {
                        let b = &ext[(x + 1) % 5][half];
                        let c = &ext[(x + 2) % 5][half];
                        let wj = &weight_polys[js[x]];
                        for p in 0..MIXED {
                            let prod = clmul64(b[p] as u64, c[p] as u64) as u64;
                            block_acc[half][p][0] ^= clmul64(prod, wj[0]);
                            block_acc[half][p][1] ^= clmul64(prod, wj[1]);
                        }
                    }
                }
            }
        }
        for half in 0..2 {
            let gw = &group_weights_poly[2 * task + half];
            for p in 0..MIXED {
                let bpoly: [u64; 3] = carry3(&block_acc[half][p]);
                add_mul(&mut total[p], &bpoly, gw);
            }
        }
    }
    let eval = PolyEval::new(s, 40);
    std::array::from_fn(|p| eval.eval(&total[p]))
}

#[inline(always)]
pub fn along_pos(j: usize, k: usize) -> usize {
    let (lane, z) = (j / 64, j % 64);
    64 * ((lane % 5 + k) % 5 + 5 * (lane / 5)) + z
}

/// Exact CPU reference for `Round::quad_sums` across all `n_rows / 4` quads (or 1 pair if `n_rows == 2`),
/// matching `prover.rs:545-615` + `power.rs:178-200` bit-for-bit.
/// Returns the 8 `F128` scalars `[f0, q01, f2, q23, f1, q02, q13, q0123]`.
pub fn quad_sums_cpu(
    field: &PowerField,
    s: F128,
    weight_polys: &[Element; BITS],
    constant_polys: &[Element; BITS],
    table_rows: &[u64],
    n_rows: usize,
    eq_quad: &[F128],
) -> [F128; 8] {
    let group = n_rows.min(4);
    let n_groups = n_rows / group;
    assert_eq!(eq_quad.len(), n_groups);
    let splits: Vec<[Element; 2]> = weight_polys.iter().map(|w| field.split(w)).collect();
    let mut totals = [[0u64; 6]; 8];

    for g in 0..n_groups {
        let mut qsums = [[0u64; 4]; 8];
        let r = |k: usize| {
            let idx = g * group + (k % group);
            &table_rows[idx * ROW_U64..(idx + 1) * ROW_U64]
        };
        let rows = [r(0), r(1), r(2), r(3)];
        for j in 0..BITS {
            let j1 = along_pos(j, 1);
            let j2 = along_pos(j, 2);
            let b: [Element; 4] =
                std::array::from_fn(|k| field.mul_split(&get_elem(rows[k], BITS, j1), &splits[j]));
            let y: [Element; 4] = std::array::from_fn(|k| get_elem(rows[k], BITS, j2));
            let c = constant_polys[j];
            let b02 = add_elem(&b[0], &b[2]);
            let b13 = add_elem(&b[1], &b[3]);
            let y02 = add_elem(&y[0], &y[2]);
            let y13 = add_elem(&y[1], &y[3]);
            let terms = [
                (add_elem(&b[0], &c), y[0]),
                (add_elem(&b[0], &b[1]), add_elem(&y[0], &y[1])),
                (add_elem(&b[2], &c), y[2]),
                (add_elem(&b[2], &b[3]), add_elem(&y[2], &y[3])),
                (add_elem(&b[1], &c), y[1]),
                (b02, y02),
                (b13, y13),
                (add_elem(&b02, &b13), add_elem(&y02, &y13)),
            ];
            for (sum, (tb, ty)) in qsums.iter_mut().zip(terms) {
                add_mul(sum, &tb, &ty);
            }
        }
        let eq_poly = field.to_poly(eq_quad[g]);
        for (tot, qs) in totals.iter_mut().zip(&qsums) {
            add_mul(tot, qs, &eq_poly);
        }
    }
    let eval = PolyEval::new(s, 48);
    totals.map(|sum| eval.eval(&sum))
}
