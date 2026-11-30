//! The input openings' pack folds, read straight from the committed states rather than from a
//! witness layer: the checkpointed witness (`witness_turbo`) stores no round 0. Shared by the AVX-512
//! / AVX2 + GFNI Keccak GKR (`gkr_turbo`) and the AVX2 + PCLMULQDQ one (`gkr_neon` on x86).

use keccak_gkr::Shape;
use primitives::bit_fold::{BLOCK as BF_ROWS, BitFold};
use primitives::field::{F64, F128, F128Unreduced};
use primitives::multilinear::eq_table;

use crate::witness_turbo::{BLOCK_WORDS, transpose64_avx512};

/// Fast `fold_packs` reading directly from `committed` (eliminates storing round 0 AND eliminates
/// recomputing Chi+Iota on round 12!).
///
/// For each lane `s in 0..shape.slots()`, `committed[s * n .. (s + 1) * n]` already holds all `n`
/// instances' 64-bit words of that committed state. One task per lane transposes each 512-instance
/// block in L1 (`8 × transpose64_avx512`) and runs `BitFold::fold_columns` over 16 4-bit-slice groups!
pub(crate) fn fold_packs_from_committed(shape: Shape, committed: &[F64], written: usize, point: &[F128]) -> Vec<F128> {
    let n = shape.n();
    let padding = eq_table(&point[5..])[written..].iter().sum();
    let run_vars = (point.len() - 5).min(3);
    let (low, runs) = (eq_table(&point[..5 + run_vars]), eq_table(&point[5 + run_vars..]));
    let weights: Vec<F128> = (0..8 * 32)
        .map(|b| {
            let (block, p, w) = (b / 32, (b / 8) % 4, b % 8);
            low.get(32 * block + 4 * w + p).copied().unwrap_or(F128::ZERO)
        })
        .collect();
    let fold = BitFold::new(&weights);

    let n_runs = written.div_ceil(1 << run_vars);
    // Split each lane across `splits` run-chunks (`50 * splits` tasks on 32 threads) to eliminate
    // 50-on-32-thread tail imbalance while keeping each task's memory reads contiguous!
    let splits = if n_runs >= 16 { 4 } else if n_runs >= 4 { 2 } else { 1 };
    let runs_per_split = n_runs.div_ceil(splits);
    let slots = shape.slots();
    let partials: Vec<[[F128; BF_ROWS]; 16]> = parallel::map_collect(slots * splits, |task| {
        let lane = task / splits;
        let sp = task % splits;
        let run_lo = sp * runs_per_split;
        let run_hi = (run_lo + runs_per_split).min(n_runs);
        let col_slice = &committed[lane * n..][..n];
        let mut acc = [[F128Unreduced::ZERO; BF_ROWS]; 16];
        let mut cols = [[[0u8; BF_ROWS]; 32]; 16];
        let mut rows64 = [0u64; 64];
        let mut bit_words = [[0u64; BLOCK_WORDS]; 64];

        for run in run_lo..run_hi {
            let scale = runs[run];
            let n_blks = (1 << run_vars).min(written - (run << run_vars));
            for c in cols.iter_mut() {
                *c = [[0u8; BF_ROWS]; 32];
            }
            for blk in 0..n_blks {
                let g = (run << run_vars) + blk;
                let base = g * 512;
                for w in 0..BLOCK_WORDS {
                    let src = &col_slice[base + 64 * w..][..64];
                    rows64.copy_from_slice(primitives::cast_slice::<F64, u64>(src));
                    unsafe { transpose64_avx512(&mut rows64) };
                    for z in 0..64 {
                        bit_words[z][w] = rows64[z];
                    }
                }
                for grp in 0..16 {
                    for dz in 0..4 {
                        let mut gathered = [0u8; 64];
                        let bytes: &[u8; 64] = &primitives::cast_slice::<u64, [u8; 64]>(&bit_words[4 * grp + dz])[0];
                        primitives::bits::bit_transpose_64bytes(bytes, &mut gathered);
                        for (p, gathered) in gathered.as_chunks::<16>().0.iter().enumerate() {
                            cols[grp][4 * blk + p][16 * dz..][..16].copy_from_slice(gathered);
                        }
                    }
                }
            }
            for grp in 0..16 {
                let mut sums = [F128::ZERO; BF_ROWS];
                fold.fold_columns(&cols[grp], &mut sums);
                for (a, s) in acc[grp].iter_mut().zip(sums) {
                    *a ^= scale.mul_unreduced(s);
                }
            }
        }
        std::array::from_fn(|grp| std::array::from_fn(|r| acc[grp][r].reduce()))
    });

    let mut out = vec![F128::ZERO; (16 * 64) << shape.slot_log()];
    for lane in 0..slots {
        let pad_word = if written < shape.n_blocks() {
            committed[lane * n + written * 512].0
        } else {
            0
        };
        for grp in 0..16 {
            let z = 4 * grp;
            for r in 0..BF_ROWS {
                let mut sum = F128::ZERO;
                for sp in 0..splits {
                    sum += partials[lane * splits + sp][grp][r];
                }
                if written < shape.n_blocks() && ((pad_word >> (z + r / 16)) & 1 == 1) {
                    sum += padding;
                }
                out[(r % 16 + 16 * lane) * 64 + z + r / 16] = sum;
            }
        }
    }
    out
}

