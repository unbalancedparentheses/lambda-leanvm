//! Parallel AVX-512 8-way Batched Keccak-384 binary Merkle tree with pruned multi-query openings.

use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;

use crate::keccak384::{
    DIGEST_BYTES, Digest384, add_keccak_count, compress_384, compress_384_raw, compress_384_x8_raw,
    hash_leaf_384, hash_leaf_384_raw, hash_leaf_384_x8_raw,
};

pub struct MerkleTree {
    pub num_leaves: usize,
    nodes: Vec<Digest384>,
}

#[derive(Clone, Debug)]
pub struct PrunedOpening {
    pub leaves: Vec<(usize, Vec<u8>)>,
    pub siblings: Vec<Digest384>,
}

/// Public statement of a single pruned Keccak-384 Merkle tree opening (used by `merkle_wrap`!).
/// Every `leaf_digests` entry is `(leaf_idx, hash_leaf_384(opened_leaf_bytes))` computed directly
/// by the outer verifier from the opened leaves and bound into the unified Fiat-Shamir transcript.
#[derive(Clone, Debug)]
pub struct PrunedMerklePublic {
    pub expected_root: Digest384,
    pub num_leaves_pow2: usize,
    pub leaf_digests: Vec<(usize, Digest384)>,
}

/// Prover-only witness for a single pruned Keccak-384 Merkle tree opening (public spec + private siblings).
#[derive(Clone, Debug)]
pub struct PrunedMerkleWitness {
    pub public: PrunedMerklePublic,
    pub siblings: Vec<Digest384>,
}

impl PrunedOpening {
    pub fn byte_size(&self, include_indices: bool) -> usize {
        let leaf_bytes: usize = self.leaves.iter().map(|(_, p)| p.len()).sum();
        let sib_bytes = self.siblings.len() * DIGEST_BYTES;
        let idx_bytes = if include_indices {
            self.leaves.len() * 4
        } else {
            0
        };
        leaf_bytes + sib_bytes + idx_bytes
    }
}

impl MerkleTree {
    /// Build a Keccak-384 Merkle tree over `num_leaves` fixed-size leaf chunks in `leaf_data`
    /// using Rayon + 8-way AVX-512 batched Keccak-f[1600].
    pub fn build(leaf_data: &[u8], leaf_stride: usize) -> Self {
        assert!(leaf_stride > 0 && leaf_data.len() % leaf_stride == 0);
        let num_leaves = leaf_data.len() / leaf_stride;
        assert!(num_leaves.is_power_of_two() && num_leaves >= 2);

        let mut nodes = vec![[0u8; DIGEST_BYTES]; 2 * num_leaves];

        // 1. Hash leaves in parallel batches of 8 (AVX-512 x8!)
        if num_leaves >= 8 {
            let leaf_digests = &mut nodes[num_leaves..];
            let total_perms: u64 = leaf_digests
                .par_chunks_mut(8)
                .enumerate()
                .map(|(batch_idx, out_batch)| {
                    let base = batch_idx * 8;
                    let refs: [&[u8]; 8] = core::array::from_fn(|k| {
                        let off = (base + k) * leaf_stride;
                        &leaf_data[off..off + leaf_stride]
                    });
                    let (digests, perms) = hash_leaf_384_x8_raw(&refs);
                    out_batch.copy_from_slice(&digests);
                    perms
                })
                .sum();
            add_keccak_count(total_perms);
        } else {
            let mut perms = 0u64;
            for i in 0..num_leaves {
                let (d, p) = hash_leaf_384_raw(&leaf_data[i * leaf_stride..(i + 1) * leaf_stride]);
                nodes[num_leaves + i] = d;
                perms += p;
            }
            add_keccak_count(perms);
        }

        // 2. Build internal levels bottom-up in parallel batches of 8 (AVX-512 x8!)
        let mut level_size = num_leaves / 2;
        while level_size >= 1 {
            let (upper, lower) = nodes.split_at_mut(2 * level_size);
            let dst = &mut upper[level_size..2 * level_size];
            let src = &lower[..2 * level_size];
            if level_size >= 64 {
                dst.par_chunks_mut(8)
                    .enumerate()
                    .for_each(|(batch_idx, out_batch)| {
                        let base = batch_idx * 8;
                        let lefts: [Digest384; 8] = core::array::from_fn(|k| src[2 * (base + k)]);
                        let rights: [Digest384; 8] =
                            core::array::from_fn(|k| src[2 * (base + k) + 1]);
                        let res = compress_384_x8_raw(&lefts, &rights);
                        out_batch.copy_from_slice(&res);
                    });
                add_keccak_count(level_size as u64);
            } else if level_size >= 8 {
                for (batch_idx, out_batch) in dst.chunks_mut(8).enumerate() {
                    let base = batch_idx * 8;
                    let lefts: [Digest384; 8] = core::array::from_fn(|k| src[2 * (base + k)]);
                    let rights: [Digest384; 8] = core::array::from_fn(|k| src[2 * (base + k) + 1]);
                    out_batch.copy_from_slice(&compress_384_x8_raw(&lefts, &rights));
                }
                add_keccak_count(level_size as u64);
            } else {
                for i in 0..level_size {
                    dst[i] = compress_384_raw(&src[2 * i], &src[2 * i + 1]);
                }
                add_keccak_count(level_size as u64);
            }
            level_size /= 2;
        }

        Self { num_leaves, nodes }
    }

    /// Build a Keccak-384 Merkle tree over `num_real_leaves` fixed-size leaf chunks in `leaf_data`,
    /// padding remaining leaves up to `num_real_leaves.next_power_of_two().max(2)` with zero digests
    /// (zero extra hashing or RAM for non-power-of-two Factor-641 FRS block counts!).
    pub fn build_padded(leaf_data: &[u8], leaf_stride: usize, num_real_leaves: usize) -> Self {
        assert!(leaf_stride > 0 && num_real_leaves >= 1);
        assert_eq!(leaf_data.len(), num_real_leaves * leaf_stride);
        if num_real_leaves.is_power_of_two() && num_real_leaves >= 2 {
            return Self::build(leaf_data, leaf_stride);
        }
        let num_leaves = num_real_leaves.next_power_of_two().max(2);
        let mut nodes = vec![[0u8; DIGEST_BYTES]; 2 * num_leaves];

        let full_batches = num_real_leaves / 8;
        if full_batches > 0 {
            let leaf_digests = &mut nodes[num_leaves..num_leaves + full_batches * 8];
            let total_perms: u64 = leaf_digests
                .par_chunks_mut(8)
                .enumerate()
                .map(|(batch_idx, out_batch)| {
                    let base = batch_idx * 8;
                    let refs: [&[u8]; 8] = core::array::from_fn(|k| {
                        let off = (base + k) * leaf_stride;
                        &leaf_data[off..off + leaf_stride]
                    });
                    let (digests, perms) = hash_leaf_384_x8_raw(&refs);
                    out_batch.copy_from_slice(&digests);
                    perms
                })
                .sum();
            add_keccak_count(total_perms);
        }
        let mut tail_perms = 0u64;
        for i in (full_batches * 8)..num_real_leaves {
            let (d, p) = hash_leaf_384_raw(&leaf_data[i * leaf_stride..(i + 1) * leaf_stride]);
            nodes[num_leaves + i] = d;
            tail_perms += p;
        }
        add_keccak_count(tail_perms);

        // Build internal levels bottom-up in parallel batches of 8 (AVX-512 x8!)
        let mut level_size = num_leaves / 2;
        while level_size >= 1 {
            let (upper, lower) = nodes.split_at_mut(2 * level_size);
            let dst = &mut upper[level_size..2 * level_size];
            let src = &lower[..2 * level_size];
            if level_size >= 64 {
                dst.par_chunks_mut(8)
                    .enumerate()
                    .for_each(|(batch_idx, out_batch)| {
                        let base = batch_idx * 8;
                        let lefts: [Digest384; 8] = core::array::from_fn(|k| src[2 * (base + k)]);
                        let rights: [Digest384; 8] =
                            core::array::from_fn(|k| src[2 * (base + k) + 1]);
                        let res = compress_384_x8_raw(&lefts, &rights);
                        out_batch.copy_from_slice(&res);
                    });
                add_keccak_count(level_size as u64);
            } else if level_size >= 8 {
                for (batch_idx, out_batch) in dst.chunks_mut(8).enumerate() {
                    let base = batch_idx * 8;
                    let lefts: [Digest384; 8] = core::array::from_fn(|k| src[2 * (base + k)]);
                    let rights: [Digest384; 8] = core::array::from_fn(|k| src[2 * (base + k) + 1]);
                    out_batch.copy_from_slice(&compress_384_x8_raw(&lefts, &rights));
                }
                add_keccak_count(level_size as u64);
            } else {
                for i in 0..level_size {
                    dst[i] = compress_384_raw(&src[2 * i], &src[2 * i + 1]);
                }
                add_keccak_count(level_size as u64);
            }
            level_size /= 2;
        }

        Self { num_leaves, nodes }
    }

    /// Build a Keccak-384 Merkle tree directly by having `writer` populate `&mut nodes[num_leaves..]`
    /// in-place, eliminating a separate `192 MiB` `leaf_digests` allocation, copy, and `munmap`!
    pub fn build_with_leaf_writer<F>(num_real_leaves: usize, writer: F) -> Self
    where
        F: FnOnce(&mut [Digest384]),
    {
        assert!(num_real_leaves >= 1);
        let num_leaves = num_real_leaves.next_power_of_two().max(2);
        let total = 2 * num_leaves;
        let mut nodes: Vec<Digest384> = Vec::with_capacity(total);
        // SAFETY: `Digest384 = [u8; 48]` is POD; slot 0 and padding leaves are zeroed, `writer` initializes all active leaves.
        unsafe { nodes.set_len(total); }
        nodes[0] = [0u8; DIGEST_BYTES];
        writer(&mut nodes[num_leaves..num_leaves + num_real_leaves]);
        if num_real_leaves < num_leaves {
            nodes[num_leaves + num_real_leaves..total].fill([0u8; DIGEST_BYTES]);
        }

        let mut level_size = num_leaves / 2;
        while level_size >= 1 {
            let (upper, lower) = nodes.split_at_mut(2 * level_size);
            let dst = &mut upper[level_size..2 * level_size];
            let src = &lower[..2 * level_size];
            if level_size >= 64 {
                dst.par_chunks_mut(8)
                    .enumerate()
                    .for_each(|(batch_idx, out_batch)| {
                        let base = batch_idx * 8;
                        let lefts: [Digest384; 8] = core::array::from_fn(|k| src[2 * (base + k)]);
                        let rights: [Digest384; 8] =
                            core::array::from_fn(|k| src[2 * (base + k) + 1]);
                        out_batch.copy_from_slice(&compress_384_x8_raw(&lefts, &rights));
                    });
                add_keccak_count(level_size as u64);
            } else if level_size >= 8 {
                for (batch_idx, out_batch) in dst.chunks_mut(8).enumerate() {
                    let base = batch_idx * 8;
                    let lefts: [Digest384; 8] = core::array::from_fn(|k| src[2 * (base + k)]);
                    let rights: [Digest384; 8] = core::array::from_fn(|k| src[2 * (base + k) + 1]);
                    out_batch.copy_from_slice(&compress_384_x8_raw(&lefts, &rights));
                }
                add_keccak_count(level_size as u64);
            } else {
                for i in 0..level_size {
                    dst[i] = compress_384_raw(&src[2 * i], &src[2 * i + 1]);
                }
                add_keccak_count(level_size as u64);
            }
            level_size /= 2;
        }
        Self { num_leaves, nodes }
    }

    /// Build a Keccak-384 Merkle tree directly from pre-hashed leaf digests (computed in-cache
    /// during fused encode/fold passes — eliminates cold DRAM re-read of multi-GiB leaf buffers!).
    pub fn build_from_leaf_digests(leaf_digests: &[Digest384]) -> Self {
        Self::build_with_leaf_writer(leaf_digests.len(), |dst_leaves| {
            if leaf_digests.len() >= 4096 {
                dst_leaves
                    .par_chunks_mut(4096)
                    .zip(leaf_digests.par_chunks(4096))
                    .for_each(|(dst, src)| dst.copy_from_slice(src));
            } else {
                dst_leaves.copy_from_slice(leaf_digests);
            }
        })
    }

    pub fn verify_pruned_padded(
        expected_root: &Digest384,
        num_real_leaves: usize,
        expected_indices: &[usize],
        leaf_stride: usize,
        opening: &PrunedOpening,
    ) -> bool {
        if num_real_leaves == 0 {
            return false;
        }
        if expected_indices.iter().any(|&idx| idx >= num_real_leaves) {
            return false;
        }
        let num_leaves = num_real_leaves.next_power_of_two().max(2);
        Self::verify_pruned(expected_root, num_leaves, expected_indices, leaf_stride, opening)
    }

    /// Validate leaf indices & payload lengths for a pruned opening, hash each opened leaf via
    /// standard `hash_leaf_384`, and return the public `PrunedMerklePublic` statement (deferring
    /// internal Merkle sibling compressions to `merkle_wrap`!).
    pub fn collect_pruned_public_padded(
        expected_root: &Digest384,
        num_real_leaves: usize,
        expected_indices: &[usize],
        leaf_stride: usize,
        opening: &PrunedOpening,
    ) -> Option<PrunedMerklePublic> {
        if num_real_leaves == 0 {
            return None;
        }
        if expected_indices.iter().any(|&idx| idx >= num_real_leaves) {
            return None;
        }
        let num_leaves_pow2 = num_real_leaves.next_power_of_two().max(2);
        let expected_unique: BTreeSet<usize> = expected_indices.iter().copied().collect();
        if opening.leaves.len() != expected_unique.len() {
            return None;
        }
        let mut leaf_digests = Vec::with_capacity(opening.leaves.len());
        for ((idx, payload), &exp_idx) in opening.leaves.iter().zip(expected_unique.iter()) {
            if *idx != exp_idx || payload.len() != leaf_stride || *idx >= num_leaves_pow2 {
                return None;
            }
            leaf_digests.push((*idx, hash_leaf_384(payload)));
        }
        Some(PrunedMerklePublic {
            expected_root: *expected_root,
            num_leaves_pow2,
            leaf_digests,
        })
    }

    /// Build a `PrunedMerkleWitness` (public leaf digests + private sibling digests) directly from
    /// an already-generated `PrunedOpening` (used by the wrapped prover to feed `merkle_wrap`).
    pub fn witness_from_opening_padded(
        expected_root: &Digest384,
        num_real_leaves: usize,
        opening: &PrunedOpening,
    ) -> PrunedMerkleWitness {
        let num_leaves_pow2 = num_real_leaves.next_power_of_two().max(2);
        let leaf_digests: Vec<(usize, Digest384)> = opening
            .leaves
            .iter()
            .map(|(idx, payload)| (*idx, hash_leaf_384(payload)))
            .collect();
        PrunedMerkleWitness {
            public: PrunedMerklePublic {
                expected_root: *expected_root,
                num_leaves_pow2,
                leaf_digests,
            },
            siblings: opening.siblings.clone(),
        }
    }

    #[inline]
    pub fn root(&self) -> Digest384 {
        self.nodes[1]
    }

    pub fn open_pruned(&self, leaf_data: &[u8], leaf_stride: usize, indices: &[usize]) -> PrunedOpening {
        self.open_pruned_with_leaf_fn(indices, |idx| {
            leaf_data[idx * leaf_stride..(idx + 1) * leaf_stride].to_vec()
        })
    }

    /// Open pruned Merkle paths using an on-demand leaf generator (eliminates `2.15–2.69 GiB`
    /// materialized `acc_leaf_bytes` when only `~91–238` leaves are queried!).
    pub fn open_pruned_with_leaf_fn(
        &self,
        indices: &[usize],
        mut get_leaf: impl FnMut(usize) -> Vec<u8>,
    ) -> PrunedOpening {
        let unique: BTreeSet<usize> = indices.iter().copied().collect();
        let leaves: Vec<(usize, Vec<u8>)> = unique
            .iter()
            .map(|&idx| {
                assert!(idx < self.num_leaves);
                (idx, get_leaf(idx))
            })
            .collect();

        let mut cur_level: BTreeSet<usize> = unique.iter().map(|&i| self.num_leaves + i).collect();
        let mut siblings = Vec::new();
        while cur_level.len() > 1 || *cur_level.iter().next().unwrap() > 1 {
            let mut next_level = BTreeSet::new();
            for &node in &cur_level {
                let sib = node ^ 1;
                if !cur_level.contains(&sib) {
                    siblings.push(self.nodes[sib]);
                }
                next_level.insert(node >> 1);
            }
            cur_level = next_level;
            if cur_level.len() == 1 && *cur_level.iter().next().unwrap() == 1 {
                break;
            }
        }

        PrunedOpening { leaves, siblings }
    }

    pub fn verify_pruned(
        expected_root: &Digest384,
        num_leaves: usize,
        expected_indices: &[usize],
        leaf_stride: usize,
        opening: &PrunedOpening,
    ) -> bool {
        if !num_leaves.is_power_of_two() || num_leaves < 2 {
            return false;
        }
        let expected_unique: BTreeSet<usize> = expected_indices.iter().copied().collect();
        if opening.leaves.len() != expected_unique.len() {
            return false;
        }

        let mut cur_map: BTreeMap<usize, Digest384> = BTreeMap::new();
        for ((idx, payload), &exp_idx) in opening.leaves.iter().zip(expected_unique.iter()) {
            if *idx != exp_idx || payload.len() != leaf_stride || *idx >= num_leaves {
                return false;
            }
            cur_map.insert(num_leaves + *idx, hash_leaf_384(payload));
        }

        let mut sib_iter = opening.siblings.iter();
        while !(cur_map.len() == 1 && cur_map.contains_key(&1)) {
            let mut next_map: BTreeMap<usize, Digest384> = BTreeMap::new();
            let keys: Vec<usize> = cur_map.keys().copied().collect();
            let mut i = 0;
            while i < keys.len() {
                let node = keys[i];
                let sib = node ^ 1;
                let parent = node >> 1;
                if i + 1 < keys.len() && keys[i + 1] == sib {
                    let left = &cur_map[&node];
                    let right = &cur_map[&sib];
                    next_map.insert(parent, compress_384(left, right));
                    i += 2;
                } else {
                    let Some(sib_hash) = sib_iter.next() else {
                        return false;
                    };
                    let node_hash = &cur_map[&node];
                    let parent_hash = if node & 1 == 0 {
                        compress_384(node_hash, sib_hash)
                    } else {
                        compress_384(sib_hash, node_hash)
                    };
                    next_map.insert(parent, parent_hash);
                    i += 1;
                }
            }
            cur_map = next_map;
        }

        if sib_iter.next().is_some() {
            return false;
        }
        cur_map.get(&1) == Some(expected_root)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pruned_merkle_completeness_and_tamper_rejection() {
        let num_leaves = 1024;
        let stride = 512;
        let mut data = vec![0u8; num_leaves * stride];
        for (i, b) in data.iter_mut().enumerate() {
            *b = (i.wrapping_mul(31) ^ (i >> 5)) as u8;
        }
        let tree = MerkleTree::build(&data, stride);
        let root = tree.root();
        let indices = vec![0, 1, 2, 17, 17, 511, 512, 1023];
        let opening = tree.open_pruned(&data, stride, &indices);
        assert!(MerkleTree::verify_pruned(&root, num_leaves, &indices, stride, &opening));

        let mut bad_leaf = opening.clone();
        bad_leaf.leaves[2].1[0] ^= 1;
        assert!(!MerkleTree::verify_pruned(&root, num_leaves, &indices, stride, &bad_leaf));

        let mut bad_sib = opening.clone();
        bad_sib.siblings[0][0] ^= 1;
        assert!(!MerkleTree::verify_pruned(&root, num_leaves, &indices, stride, &bad_sib));

        let mut bad_root = root;
        bad_root[47] ^= 1;
        assert!(!MerkleTree::verify_pruned(&bad_root, num_leaves, &indices, stride, &opening));
    }
}
