# Patches for upstream `leanEthereum/leanVM`

Small prover-side patches against EF's `crates/experimental_prover/`, at the pinned revision (`daa9592`). None changes
the verifier, the transcript or a proof byte. CI checks that each still applies.

| Patch | Crate | Claimed effect | Status |
| --- | --- | --- | --- |
| [`0004-vm-zero-copy-segment-keccak-transfer.patch`](0004-vm-zero-copy-segment-keccak-transfer.patch) | `lean_vm_core` | ~4 ms segment merge, 36–70 MiB less peak RSS on leanXMSS | Not yet measured on the current pin |
| [`0005-vm-bus-leaf-padding-skip.patch`](0005-vm-bus-leaf-padding-skip.patch) | `lean_vm_core` | Skips leaf fills on chunks that are only padding | Not yet measured on the current pin |

EF takes changes worth a few percent for little code (#986: 4–7% for a one-line limit) and declines ~1% for a large
diff (#985). A patch is sent only after it is measured on the current pin and clears that bar.

Removed on 2026-12-03, at the move to `daa9592`:

- `0001` (Linux `MADV_HUGEPAGE`): its claimed 1.6M page faults per cold proof did not reproduce; huge pages were
  measured on fede-256gb at ~400 faults and no gain.
- `0002` (truncated 50-lane stack): its only allocation change was in `batch_bench.rs`, not in the prover.
- `0003` (Keccak GKR scratch at `rows / 4`): unsound since EF #977. A round at a zero claim coordinate binds its
  variable alone, so the pass after it writes `rows / 2` rows. The patch would index past the buffer.

The larger kernels (checkpointed Keccak witness, standard-basis Keccak GKR tables, two-rounds-per-pass Bus GKR, the
PCS level-0 round 1, the pipelined recursion) live in [`leanvm-cpu-turbo/`](../leanvm-cpu-turbo/). They are not
patches: each is a port of hundreds of lines, the size EF declined in #985, so they are offered as ideas with numbers
rather than as pull requests.
