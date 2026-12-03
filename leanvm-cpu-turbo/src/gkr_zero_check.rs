//! Test support for EF #977: the Keccak GKR layers at a zero claim coordinate.
//!
//! A round derives its middle coefficient from the claim `(1 + r) h(0) + r h(1)`. At `r = 0` that claim is `h(0)`
//! alone, so the prover sums `h(1)` itself. These helpers value a first claim from its definition, on EF's witness;
//! `prove_layer` then checks, in test builds, that its rounds keep that value down to the last row.

use keccak_gkr::{Shape, Witness};
use primitives::field::{F64, F128};
use primitives::hash::STATE_LANES;
use primitives::hash::positions::iota_bit;
use primitives::multilinear::eq_table;
use primitives::test_rng::Rng;
use verifier::keccak::{BITS, along};

const BLOCK_WORDS: usize = 8;
const BLOCK_LEN: usize = BITS * BLOCK_WORDS;
/// The skipped variables, before the layer sumcheck's first round.
pub(crate) const SKIP: usize = 4;

/// Random Keccak inputs and EF's witness over them.
pub(crate) struct Case {
    pub shape: Shape,
    /// Read on x86, where Turbo proves the layers from its own witness over the same inputs.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub inputs: Vec<[u64; STATE_LANES]>,
    pub witness: Witness,
}

impl Case {
    pub fn new(n_instances: usize, depth: usize) -> Self {
        let mut rng = Rng::new(21 + depth as u64);
        let inputs: Vec<[u64; STATE_LANES]> = (0..n_instances)
            .map(|_| std::array::from_fn(|_| rng.next_u64()))
            .collect();
        let shape = Shape::new(n_instances, depth);
        let mut committed = primitives::uninit_vec::<F64>(1 << shape.stack_log());
        let witness = Witness::generate(shape, &inputs, &mut committed);
        Self {
            shape,
            inputs,
            witness,
        }
    }

    /// The layer sumcheck's variables: a pack, then a segment.
    pub fn y_vars(&self) -> usize {
        self.shape.n_log() - 4 + self.shape.seg_log()
    }

    /// A claim's value on the states the layers start from: each segment's output.
    pub fn value(&self, point: &[F128], mu: &[F128; 16], weights: &[F128]) -> F128 {
        let depth = self.shape.depth();
        let states: Vec<Vec<u64>> = (0..self.shape.segments()).map(|m| self.state_after(depth * (m + 1))).collect();
        let eq = eq_table(point);
        let mut acc = F128::ZERO;
        for (segment, state) in states.iter().enumerate() {
            for (g, block) in state.as_chunks::<BLOCK_LEN>().0.iter().enumerate() {
                for j in 0..BITS {
                    let mut inner = F128::ZERO;
                    for w in 0..BLOCK_WORDS {
                        let word = block[j * BLOCK_WORDS + w];
                        for p in 0..4 {
                            let pack = 4 * w + p + 32 * (g + self.shape.n_blocks() * segment);
                            for i in 0..16 {
                                if word >> (16 * p + i) & 1 == 1 {
                                    inner += eq[pack] * mu[i];
                                }
                            }
                        }
                    }
                    acc += inner * weights[j];
                }
            }
        }
        acc
    }

    /// The sliced state after `round` rounds.
    fn state_after(&self, round: usize) -> Vec<u64> {
        (0..self.shape.n_blocks())
            .flat_map(|g| (0..BITS).flat_map(move |j| self.state_words(round, g, j)))
            .collect()
    }

    fn state_words(&self, round: usize, g: usize, j: usize) -> [u64; BLOCK_WORDS] {
        let block = self.witness.layer(round, g);
        let words = |j: usize| -> [u64; BLOCK_WORDS] {
            block[j * BLOCK_WORDS..][..BLOCK_WORDS].try_into().unwrap()
        };
        let a = words(j);
        if round == 0 {
            return a;
        }
        let (b, c) = (words(along(j, 1)), words(along(j, 2)));
        let iota = if j < 64 && iota_bit(round, j) { !0 } else { 0 };
        std::array::from_fn(|w| a[w] ^ (!b[w] & c[w]) ^ iota)
    }
}

/// The coordinate sets to zero: each sumcheck coordinate alone, the first two together, and none.
pub(crate) fn zero_sets(y_vars: usize) -> Vec<Vec<usize>> {
    let mut sets: Vec<Vec<usize>> = (SKIP..y_vars).map(|i| vec![i]).collect();
    sets.push(vec![SKIP, SKIP + 1]);
    sets.push(vec![]);
    sets
}
