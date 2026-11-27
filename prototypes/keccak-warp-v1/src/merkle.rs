//! Parallel Keccak-384 binary Merkle tree with pruned multi-query openings.
//!
//! Layout:
//! - Tree stored in 1-indexed binary heap order: `nodes[1]` is the root,
//!   `nodes[num_leaves..2*num_leaves]` are leaf digests, `nodes[i] = compress_384(nodes[2*i], nodes[2*i+1])`.
//! - Pruned multi-opening deduplicates both queried leaves and shared internal sibling hashes.

use std::collections::{BTreeMap, BTreeSet};

use crate::keccak384::{
    DIGEST_BYTES, Digest384, add_keccak_count, compress_384, compress_384_raw, hash_leaf_384,
    hash_leaf_384_raw,
};

pub struct MerkleTree {
    pub num_leaves: usize,
    nodes: Vec<Digest384>,
}

/// Pruned multi-query opening for a single Merkle tree.
#[derive(Clone, Debug)]
pub struct PrunedOpening {
    /// Sorted unique queried leaf indices and their raw leaf payloads.
    pub leaves: Vec<(usize, Vec<u8>)>,
    /// Minimal set of auxiliary sibling digests (ordered bottom-up, left-to-right).
    pub siblings: Vec<Digest384>,
}

impl PrunedOpening {
    /// Exact serialized proof size in bytes (excluding index table if shared across WARP trees).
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
    /// using parallel threads (`std::thread::scope`).
    pub fn build(leaf_data: &[u8], leaf_stride: usize) -> Self {
        assert!(leaf_stride > 0 && leaf_data.len() % leaf_stride == 0);
        let num_leaves = leaf_data.len() / leaf_stride;
        assert!(num_leaves.is_power_of_two() && num_leaves >= 2);

        let mut nodes = vec![[0u8; DIGEST_BYTES]; 2 * num_leaves];
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(num_leaves / 64)
            .max(1);

        // 1. Hash leaves in parallel (contention-free per-thread perm counter)
        {
            let leaf_digests = &mut nodes[num_leaves..];
            let chunk_leaves = num_leaves.div_ceil(n_threads);
            std::thread::scope(|s| {
                for (t, out_chunk) in leaf_digests.chunks_mut(chunk_leaves).enumerate() {
                    let start_leaf = t * chunk_leaves;
                    let in_slice =
                        &leaf_data[start_leaf * leaf_stride..(start_leaf + out_chunk.len()) * leaf_stride];
                    s.spawn(move || {
                        let mut local_perms = 0u64;
                        for (i, dst) in out_chunk.iter_mut().enumerate() {
                            let (d, p) = hash_leaf_384_raw(&in_slice[i * leaf_stride..(i + 1) * leaf_stride]);
                            *dst = d;
                            local_perms += p;
                        }
                        add_keccak_count(local_perms);
                    });
                }
            });
        }

        // 2. Build internal levels bottom-up (parallel for large levels)
        let mut level_size = num_leaves / 2;
        while level_size >= 1 {
            let (upper, lower) = nodes.split_at_mut(2 * level_size);
            let dst = &mut upper[level_size..2 * level_size];
            let src = &lower[..2 * level_size];
            if level_size >= 512 && n_threads > 1 {
                let chunk = level_size.div_ceil(n_threads);
                std::thread::scope(|s| {
                    for (t, out_chunk) in dst.chunks_mut(chunk).enumerate() {
                        let start = t * chunk;
                        let in_chunk = &src[2 * start..2 * (start + out_chunk.len())];
                        s.spawn(move || {
                            for (i, d) in out_chunk.iter_mut().enumerate() {
                                *d = compress_384_raw(&in_chunk[2 * i], &in_chunk[2 * i + 1]);
                            }
                            add_keccak_count(out_chunk.len() as u64);
                        });
                    }
                });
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

    #[inline]
    pub fn root(&self) -> Digest384 {
        self.nodes[1]
    }

    /// Generate a pruned multi-query opening for `indices` (deduplicated & sorted).
    pub fn open_pruned(&self, leaf_data: &[u8], leaf_stride: usize, indices: &[usize]) -> PrunedOpening {
        let unique: BTreeSet<usize> = indices.iter().copied().collect();
        let leaves: Vec<(usize, Vec<u8>)> = unique
            .iter()
            .map(|&idx| {
                assert!(idx < self.num_leaves);
                (
                    idx,
                    leaf_data[idx * leaf_stride..(idx + 1) * leaf_stride].to_vec(),
                )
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

    /// Verify a pruned multi-query opening against `expected_root` and the exact expected `indices`.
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
                    // Both children present (node is even, sib = node + 1)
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
        let stride = 64;
        let mut data = vec![0u8; num_leaves * stride];
        for (i, b) in data.iter_mut().enumerate() {
            *b = (i.wrapping_mul(31) ^ (i >> 5)) as u8;
        }
        let tree = MerkleTree::build(&data, stride);
        let root = tree.root();
        let indices = vec![0, 1, 2, 17, 17, 511, 512, 1023];
        let opening = tree.open_pruned(&data, stride, &indices);
        assert!(MerkleTree::verify_pruned(&root, num_leaves, &indices, stride, &opening));

        // Tamper leaf byte -> must reject
        let mut bad_leaf = opening.clone();
        bad_leaf.leaves[2].1[0] ^= 1;
        assert!(!MerkleTree::verify_pruned(&root, num_leaves, &indices, stride, &bad_leaf));

        // Tamper sibling digest -> must reject
        let mut bad_sib = opening.clone();
        bad_sib.siblings[0][0] ^= 1;
        assert!(!MerkleTree::verify_pruned(&root, num_leaves, &indices, stride, &bad_sib));

        // Tamper root -> must reject
        let mut bad_root = root;
        bad_root[47] ^= 1;
        assert!(!MerkleTree::verify_pruned(&bad_root, num_leaves, &indices, stride, &opening));
    }
}
