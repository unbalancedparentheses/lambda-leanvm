# Upstream PR Patch Series for `leanEthereum/leanVM` (`0` Verifier Changes, `0` Byte Diffs)

This directory contains clean, self-contained, reviewable patches against upstream [`leanEthereum/leanVM`](https://github.com/leanEthereum/leanVM) (`0884f606`, `crates/experimental_prover/`). Every single patch is **100% prover-side** — zero changes to any verifier, transcript, PoW, or proof byte.

## Ready-to-Apply Surgical Patches (Verified with `git apply --check`)

| Patch | Target Crate(s) | Scope | ISA Portability | Measured Impact (9950X, `0` Byte Diffs) |
|---|---|---|---|---|
| [`0001-primitives-linux-madv-hugepage.patch`](0001-primitives-linux-madv-hugepage.patch) | `experimental_primitives` | ~21 LoC | Linux THP (`madvise`); no-op elsewhere | **`-380 to -450 ms`** on every cold `N_LOG=20` proof; eliminates ~1.6M 4 KiB page faults |
| [`0002-pcs-truncated-50-lane-stack.patch`](0002-pcs-truncated-50-lane-stack.patch) | `pcs`, `keccak_gkr` | ~17 LoC | **100% ISA-agnostic** (x86 & ARM64) | **`-40 to -50 ms`** warm, **`-100+ ms`** cold, **`-21.9%`** stack RAM, **`-12.5%`** codeword/NTT/Merkle |
| [`0003-keccak-gkr-scratch-table-sizing.patch`](0003-keccak-gkr-scratch-table-sizing.patch) | `keccak_gkr` | ~6 LoC | **100% ISA-agnostic** | **`-52.4 MiB`** Peak RSS at `N_LOG=20`, **`-13.1 MiB`** on `leanXMSS` |
| [`0004-vm-zero-copy-segment-keccak-transfer.patch`](0004-vm-zero-copy-segment-keccak-transfer.patch) | `lean_vm_core` | ~38 LoC | **100% ISA-agnostic** | **`-4.2 ms`** segment merge, **`-36 to -70 MiB`** Peak RSS on `leanXMSS` |
| [`0005-vm-bus-leaf-padding-skip.patch`](0005-vm-bus-leaf-padding-skip.patch) | `lean_vm_core` | ~25 LoC | **100% ISA-agnostic** | Skips `blk.fill` & `products_into` on pure-padding chunks (`~180 MiB` less wasted padding work) |

### Dry-Run Verification Against Untouched `repos/leanVM`

```bash
for p in upstream-prs/000*.patch; do
  echo "Checking $p..."
  git -C repos/leanVM apply --check "$(realpath "$p")"
done
```

---

## Larger Follow-On Kernel PRs (Full Reference Implementations in [`leanvm-cpu-turbo/`](../leanvm-cpu-turbo/))

Once the 5 surgical PRs above land, the remaining major speed & RAM gains from Milestones 2–11 are cleanly isolated in [`leanvm-cpu-turbo/`](../leanvm-cpu-turbo/):

- **PR 6 — Checkpointed Keccak Witness (`WITNESS_K = 3 / 4`, `-3.29 GiB` Peak RSS):** [`leanvm-cpu-turbo/src/witness_turbo.rs`](../leanvm-cpu-turbo/src/witness_turbo.rs) — stores `24 / K` pre-`chi` checkpoints and advances `0..K-1` rounds in per-core L2 (`7.26 → 3.97 GiB` at `N_LOG=20` = **`1.83×` less RAM**, `-82 ms` warm witness).
- **PR 7 — Zero-Spill `1.53×` `SkipScratch` + Standard-Basis `F128` 3-Cofactor `gkr_tables` + Single-Pass `ProductSumsTurbo`:** [`leanvm-cpu-turbo/src/gkr_skip.rs`](../leanvm-cpu-turbo/src/gkr_skip.rs), [`gkr_tables.rs`](../leanvm-cpu-turbo/src/gkr_tables.rs), [`gkr_products.rs`](../leanvm-cpu-turbo/src/gkr_products.rs) — eliminates `48`-ZMM stack spills (`33,461 → 19,285 ns/blk`), eliminates `PowerField` Barrett reductions (`520 → 300` CLMULs), and removes `24.5 KiB` `s.acc` L1d churn.
- **PR 8 — Bus GKR Two-Rounds-Per-Pass `4→1` Unreduced Bilinear Fold + `init_groups` THP Recycling:** [`leanvm-cpu-turbo/crates/lean_vm_turbo/src/{gkr.rs,leaf.rs}`](../leanvm-cpu-turbo/crates/lean_vm_turbo/src/gkr.rs) (M12/M13, **`-20%` to `-28%`** on Bus GKR; x86 only: AVX-512, or AVX2 + VPCLMULQDQ through `simd512`).
- **PR 9 — Zero-Write PCS L0 Round 1 (`Pairs::FoldedStack`) + Planar `F128` L0 + Specialized Merkle Hashers:** [`leanvm-cpu-turbo/src/{pcs_turbo.rs,ntt_turbo.rs}`](../leanvm-cpu-turbo/src/pcs_turbo.rs) (M13/M16, eliminates `208–416 MiB` Round-1 DRAM write & cuts Peak RSS `-26%`).
- **PR 10 — Pre-Decoded Keccak Column Fill + Cross-Platform Continuous Phase-Staggered `8→1` Pipeline:** [`leanvm-cpu-turbo/crates/lean_vm_turbo/src/{cpu/layout.rs,bin/leanvm_xmss_turbo.rs}`](../leanvm-cpu-turbo/crates/lean_vm_turbo/src/cpu/layout.rs) (M14–M16, works on multi-CCD AMD, Intel Linux, and macOS Apple Silicon).

See [`notes/milestones/track1-cpu-turbo-upstream-prs.md`](../notes/milestones/track1-cpu-turbo-upstream-prs.md) for the full design rationale and ablation log.
