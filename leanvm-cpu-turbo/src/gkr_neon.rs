//! aarch64 (NEON + PMULL) and x86 AVX2 + PCLMULQDQ without GFNI Keccak GKR prover: the layers and openings of EF's
//! `experimental_keccak_gkr` `Witness::prove`, rebuilt here so its phases can be reworked for
//! Apple Silicon while the transcript stays byte for byte EF's.
//!
//! The protocol pieces (`protocol`, `basis`, `power`, `open`, `prover`) start as copies of EF's
//! private modules; the kernels that differ are documented where they are.

use std::time::Instant;

use keccak_gkr::{Openings, OutputClaim, Shape};
use primitives::field::{F64, F128};
use primitives::hash::STATE_LANES;
use primitives::multilinear::eq_table;
use primitives::transcript::ProverState;
use verifier::keccak::LANE_BITS;

use crate::witness_turbo::TurboWitness;

#[path = "gkr_neon/basis.rs"]
mod basis;
#[path = "gkr_neon/open.rs"]
mod open;
#[path = "gkr_neon/power.rs"]
mod power;
#[cfg(target_arch = "x86_64")]
#[path = "gkr_neon/clmul.rs"]
mod clmul;
#[cfg(target_arch = "x86_64")]
#[path = "gkr_neon/skip_clmul.rs"]
mod skip_clmul;
#[cfg(target_arch = "x86_64")]
pub(crate) use skip_clmul::SkipBlock;
#[cfg(target_arch = "x86_64")]
#[path = "gkr_neon/table_maps.rs"]
mod table_maps;
#[path = "gkr_neon/protocol.rs"]
mod protocol;
#[path = "gkr_neon/prover.rs"]
mod prover;

use protocol::{Claim, dot, first_claim};

/// The witness the layers read: EF's on aarch64, and on x86 Turbo's checkpointed one (`witness_turbo`, a third of
/// the rounds stored, the others recomputed per block in L2).
#[cfg(target_arch = "aarch64")]
pub(crate) type LayerWitness = keccak_gkr::Witness;
#[cfg(target_arch = "x86_64")]
pub(crate) type LayerWitness = crate::witness_turbo::TurboWitness;

/// Block `g` of the layer `round` applies `chi` to, lent to `f`.
pub(crate) trait Layers {
    fn with_layer<R>(&self, round: usize, g: usize, f: impl FnOnce(&[u64]) -> R) -> R;
}

#[cfg(target_arch = "aarch64")]
impl Layers for keccak_gkr::Witness {
    #[inline(always)]
    fn with_layer<R>(&self, round: usize, g: usize, f: impl FnOnce(&[u64]) -> R) -> R {
        f(self.layer(round, g))
    }
}

#[cfg(target_arch = "x86_64")]
impl Layers for crate::witness_turbo::TurboWitness {
    #[inline(always)]
    fn with_layer<R>(&self, round: usize, g: usize, f: impl FnOnce(&[u64]) -> R) -> R {
        crate::witness_turbo::with_advance_scratch(|adv| f(self.layer_into(round, g, adv)))
    }
}

/// Per-phase wall time, summed over the layers.
#[derive(Default, Clone, Copy, Debug)]
pub struct GkrBreakdown {
    pub outputs_ms: f64,
    pub product_ms: f64,
    pub skip_ms: f64,
    pub tables_ms: f64,
    pub tail_ms: f64,
    pub local_ms: f64,
    pub openings_ms: f64,
}

fn lap(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Packs in a block position, the variables indexing a group's, and the points of
/// `{0, 1, infinity}^SKIP`, those with a coordinate at infinity apart.
pub(crate) const PACKS: usize = 32;
pub(crate) const SKIP: usize = 4;
pub(crate) const TERNARY: usize = 3usize.pow(SKIP as u32);
pub(crate) const MIXED: usize = TERNARY - keccak_gkr::kernels::GROUP;
pub(crate) const BLOCK_WORDS: usize = 8;

const fn pack_vars(shape: Shape) -> usize {
    shape.n_log() - 4
}

const fn y_vars(shape: Shape) -> usize {
    pack_vars(shape) + shape.seg_log()
}

/// The eight words of position `j` of a sliced block.
#[inline(always)]
fn words(block: &[u64], j: usize) -> &[u64; BLOCK_WORDS] {
    block[j * BLOCK_WORDS..][..BLOCK_WORDS].try_into().expect("eight words")
}

/// The points of `{0, 1, infinity}^2` of the high two variables, with infinity as 2, in the
/// order `extend_group` builds their values, and the mixed points of the low two.
const HIGH: [(usize, usize); 9] = [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (2, 1), (0, 2), (1, 2), (2, 2)];
const LOW_MIXED: [(usize, usize); 4] = [(2, 0), (2, 1), (0, 2), (1, 2)];

/// The ternary index of each output of EF's `extend_group`.
fn mixed_points() -> [usize; MIXED] {
    let index = |(c0, c1): (usize, usize), (c2, c3): (usize, usize)| c0 + 3 * c1 + 9 * c2 + 27 * c3;
    std::array::from_fn(|i| match i {
        0..20 => index(((i % 4) & 1, (i % 4) >> 1), HIGH[4 + i / 4]),
        20..56 => index(LOW_MIXED[(i - 20) % 4], HIGH[(i - 20) / 4]),
        _ => index((2, 2), HIGH[i - 56]),
    })
}

#[cfg(target_arch = "aarch64")]
/// EF's generic `SkipBlock` (`skip_row` over every row and slice of a block), on EF's NEON kernels.
pub(crate) struct SkipBlock<'a> {
    acc: Box<keccak_gkr::kernels::SkipAcc>,
    extended: [[u32; keccak_gkr::kernels::SLOTS]; 5],
    weights: &'a [[u64; 2]],
}

#[cfg(target_arch = "aarch64")]
impl<'a> SkipBlock<'a> {
    pub fn new(weights: &'a [[u64; 2]]) -> Box<Self> {
        Box::new(Self {
            acc: keccak_gkr::kernels::SkipAcc::new(),
            extended: [[0; keccak_gkr::kernels::SLOTS]; 5],
            weights,
        })
    }

    pub fn run(&mut self, block: &[u64]) {
        self.acc.clear();
        for r in 0..5 {
            for z in 0..64 {
                let js = primitives::hash::positions::row_positions(r, z);
                for x in 0..5 {
                    keccak_gkr::kernels::embed_extend(words(block, js[x]), &mut self.extended[x]);
                }
                keccak_gkr::kernels::skip_row(&mut self.acc, &self.extended, std::array::from_fn(|x| &self.weights[js[x]]));
            }
        }
    }

    pub fn get(&self, i: usize) -> [u64; 3] {
        self.acc.get(i)
    }
}

/// Transpose a 64 by 64 bit matrix (EF's NEON form): bit `c` of row `r` becomes bit `r` of row `c`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn transpose64(a: &mut [u64; 64]) {
    use core::arch::aarch64::*;
    // SAFETY: aarch64 always has NEON; every access is within the 64 words.
    unsafe {
        let mut v: [uint64x2_t; 32] = std::array::from_fn(|i| vld1q_u64(a.as_ptr().add(2 * i)));
        macro_rules! lanes {
            ($d:expr, $trn1:ident, $trn2:ident, $as:ident, $back:ident) => {
                for i in (0..32).filter(|i| i & $d == 0) {
                    let (x, y) = ($as(v[i]), $as(v[i + $d]));
                    (v[i], v[i + $d]) = ($back($trn1(x, y)), $back($trn2(x, y)));
                }
            };
        }
        lanes!(16, vtrn1q_u32, vtrn2q_u32, vreinterpretq_u32_u64, vreinterpretq_u64_u32);
        lanes!(8, vtrn1q_u16, vtrn2q_u16, vreinterpretq_u16_u64, vreinterpretq_u64_u16);
        lanes!(4, vtrn1q_u8, vtrn2q_u8, vreinterpretq_u8_u64, vreinterpretq_u64_u8);
        macro_rules! swap {
            ($d:expr, $j:expr, $mask:expr) => {
                let mask = vdupq_n_u64($mask);
                for i in (0..32).filter(|i| i & $d == 0) {
                    let t = vandq_u64(veorq_u64(vshrq_n_u64::<$j>(v[i]), v[i + $d]), mask);
                    v[i + $d] = veorq_u64(v[i + $d], t);
                    v[i] = veorq_u64(v[i], vshlq_n_u64::<$j>(t));
                }
            };
        }
        swap!(2, 4, 0x0f0f_0f0f_0f0f_0f0f);
        swap!(1, 2, 0x3333_3333_3333_3333);
        let mask = vdupq_n_u64(0x5555_5555_5555_5555);
        for x in &mut v {
            let partner = vextq_u64::<1>(*x, *x);
            let t = vandq_u64(veorq_u64(vshrq_n_u64::<1>(*x), partner), mask);
            let t = vcombine_u64(vget_low_u64(vshlq_n_u64::<1>(t)), vget_low_u64(t));
            *x = veorq_u64(*x, t);
        }
        for (i, x) in v.iter().enumerate() {
            vst1q_u64(a.as_mut_ptr().add(2 * i), *x);
        }
    }
}


/// EF's AVX2 64 by 64 bit transpose: bit `c` of row `r` becomes bit `r` of row `c`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn transpose64(a: &mut [u64; 64]) {
    // SAFETY: the x86 GKR is built with AVX2.
    unsafe { avx2::transpose64(a) }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::*;

    /// A 4 by 4 transpose of words.
    #[inline(always)]
    unsafe fn transpose4([a, b, c, d]: [__m256i; 4]) -> [__m256i; 4] {
        unsafe {
            let (ab0, ab1) = (_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b));
            let (cd0, cd1) = (_mm256_unpacklo_epi64(c, d), _mm256_unpackhi_epi64(c, d));
            [
                _mm256_permute2x128_si256::<0x20>(ab0, cd0),
                _mm256_permute2x128_si256::<0x20>(ab1, cd1),
                _mm256_permute2x128_si256::<0x31>(ab0, cd0),
                _mm256_permute2x128_si256::<0x31>(ab1, cd1),
            ]
        }
    }

    /// The portable form's swaps, which commute, with rows `i + 16 l` in lane `l` of register
    /// `i`: those of `j` below 16 are across registers, a masked swap by shifts, and those of 16
    /// and 32 within one, a permutation of its 16- and 32-bit fields.
    #[inline(always)]
    pub unsafe fn transpose64(a: &mut [u64; 64]) {
        unsafe {
            let mut r = [_mm256_setzero_si256(); 16];
            for m in 0..4 {
                let rows = std::array::from_fn(|l| _mm256_loadu_si256(a.as_ptr().add(4 * m + 16 * l).cast()));
                r[4 * m..][..4].copy_from_slice(&transpose4(rows));
            }
            macro_rules! swap {
                ($j:expr, $mask:expr) => {
                    let mask = _mm256_set1_epi64x($mask);
                    for i in (0..16).filter(|i| i & $j == 0) {
                        let t = _mm256_and_si256(
                            _mm256_xor_si256(_mm256_srli_epi64::<$j>(r[i]), r[i + $j]),
                            mask,
                        );
                        r[i + $j] = _mm256_xor_si256(r[i + $j], t);
                        r[i] = _mm256_xor_si256(r[i], _mm256_slli_epi64::<$j>(t));
                    }
                };
            }
            swap!(8, 0x00ff_00ff_00ff_00ff);
            swap!(4, 0x0f0f_0f0f_0f0f_0f0f);
            swap!(2, 0x3333_3333_3333_3333);
            swap!(1, 0x5555_5555_5555_5555);
            // Rows `k` and `k + 32` trade the high half of the one for the low half of the other,
            // and rows `k` and `k + 16` the same of each 32-bit field.
            let halves = _mm256_setr_epi32(0, 4, 2, 6, 1, 5, 3, 7);
            let fields =
                _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 8, 9, 4, 5, 12, 13, 2, 3, 10, 11, 6, 7, 14, 15));
            for x in &mut r {
                *x = _mm256_shuffle_epi8(_mm256_permutevar8x32_epi32(*x, halves), fields);
            }
            for m in 0..4 {
                let rows = transpose4(r[4 * m..][..4].try_into().unwrap());
                for (l, row) in rows.into_iter().enumerate() {
                    _mm256_storeu_si256(a.as_mut_ptr().add(4 * m + 16 * l).cast(), row);
                }
            }
        }
    }
}

/// The tables the layers fold, reused from proof to proof.
pub struct Scratch {
    inner: prover::Scratch,
    shape: Shape,
}

impl Scratch {
    pub fn new(shape: Shape) -> Self {
        Self {
            inner: prover::Scratch::new(shape),
            shape,
        }
    }
}

/// The first claim, valued at the last segment's part only: the caller's lanes, at the claim's
/// segment and lane weights.
fn first(shape: Shape, output: &OutputClaim, segment: Vec<F128>, r_lane: &[F128]) -> Claim {
    assert_eq!(output.instance.len(), shape.n_log());
    let point = [&output.instance[4..], &segment[..]].concat();
    let mut claim = first_claim(shape, &output.instance[..4], point, r_lane);
    let last = eq_table(&segment)[shape.segments() - 1];
    claim.value = last * dot(&eq_table(r_lane)[..STATE_LANES], &output.lanes);
    claim
}

pub fn prove_gkr_turbo(
    witness: &TurboWitness,
    ps: &mut ProverState,
    committed: &[F64],
    output: &OutputClaim,
) -> (Openings, GkrBreakdown) {
    let mut scratch = Scratch::new(witness.shape);
    prove_gkr_turbo_with_scratch(witness, ps, committed, output, &mut scratch)
}

/// EF's `Witness::prove`, byte for byte. `committed` may stop short of the whole committed block:
/// the words past it are zero.
pub fn prove_gkr_turbo_with_scratch(
    witness: &TurboWitness,
    ps: &mut ProverState,
    committed: &[F64],
    output: &OutputClaim,
    scratch: &mut Scratch,
) -> (Openings, GkrBreakdown) {
    let shape = witness.shape;
    let full_len = 1usize << shape.stack_log();
    let padded;
    let committed = if committed.len() == full_len {
        committed
    } else {
        let mut p = vec![F64::ZERO; full_len];
        p[..committed.len()].copy_from_slice(committed);
        padded = p;
        &padded[..]
    };
    if scratch.shape.n_log() < shape.n_log() || scratch.shape.depth() != shape.depth() {
        *scratch = Scratch::new(shape);
    }
    #[cfg(target_arch = "aarch64")]
    let inner = &witness.inner;
    #[cfg(target_arch = "x86_64")]
    let inner = witness;
    let mut bd = GkrBreakdown::default();

    let t = Instant::now();
    ps.grind(fiat_shamir::grinding_bits((shape.seg_log() + LANE_BITS) as u128));
    let (segment, r_lane) = (ps.sample_vec(shape.seg_log()), ps.sample_vec(LANE_BITS));
    let mut first = first(shape, output, segment, &r_lane);
    let instance = &output.instance;
    let (folded, committed_value) = open::output_claim(shape, committed, instance, &first);
    if shape.segments() > 1 {
        ps.add_scalar(committed_value);
    }
    first.value += committed_value;
    bd.outputs_ms += lap(t);

    let mut claim = first.clone();
    for step in 0..shape.depth() {
        claim = prover::prove_layer(ps, inner, &mut scratch.inner, step, &claim, &mut bd);
    }
    let t = Instant::now();
    let outputs =
        (shape.segments() > 1).then(|| open::open_outputs(ps, shape, instance, &first, committed_value, folded));
    let inputs = open::open_inputs(ps, inner, committed, &claim);
    bd.openings_ms += lap(t);
    (Openings { outputs, inputs }, bd)
}
