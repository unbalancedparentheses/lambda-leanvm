//! Single-Commit Direct `leanXMSS` Rate-1/2 (`BEEP m=2`, 128-bit QROM) GPU Prover!
//!
//! End-to-end portable `wgpu` pipeline producing real serialized `keccak_warp_v1::e2e::XmssDirectProof`
//! (`KDIR02\0\0`) verified by unmodified `keccak_warp_v1::e2e::verify_xmss_direct`:
//!   1. Direct `leanXMSS` flat witness generation (`build_direct_xmss_witness_k`, 0 VM glue)
//!   2. Single-Upload Persistent VRAM Rate-1/2 Split-Coset Additive NTT + Keccak-384 Merkle Tree
//!      (`cw_lo`, `cw_hi`, and all Merkle levels stay resident in VRAM for `< 2 ms` L0 openings!)
//!   3. Depth-12 Hashcaster-2 `E256` Keccak-f[1600] GKR (`Hc2Gpu`, reusing VRAM `witness_k_buf`!)
//!   4. Direct `leanXMSS` Chain & Merkle Wiring Degree-3 Zerocheck + Ring-Switching `BatchedWeightSpec`
//!   5. Direct-Spec Streaming `BEEP m=2` Pure-Multilinear WHIR (`0 ms` / `0 B` `combine_sc`!)
//!      with `< 2 ms` direct-from-VRAM L0 `PrunedOpening` extraction!

use std::collections::HashMap;
use std::time::Instant;

use rayon::prelude::*;
use wgpu::util::DeviceExt;

use crate::gpu::KeccakWarpGpu;
use crate::hc2_coexec::{CpuBlockWitness, prove_keccak_gkr_xmss_coexec};
use crate::hc2_gpu::{Hc2GpuEngine, Hc2GpuTimings, Hc2GpuWorkspace};

use keccak_warp_v1::e2e::{XmssDirectProof, XmssDirectPublicInputs};
use keccak_warp_v1::field::{E256, E256x4, E256x4Acc, E256x4KAcc, K, powers_e256};
use keccak_warp_v1::keccak384::{
    DIGEST_BYTES, Digest384, Transcript, add_keccak_count, hash_leaf_384_raw,
    hash_leaf_384_x8_raw, keccak_count, reset_keccak_count,
};
use keccak_warp_v1::keccak_gkr::{
    BatchCircuitProof, BatchedWeightSpec, Deg2Msg, Deg3Msg, DirectL0WeightEval, GkrBitSliceClaims,
    RingSwitchMap, SLOTS_LOG, SLOTS_PER_PERM, SLOT_PREV0, SLOT_PREV1,
    SLOT_SEL45, SLOT_SEL67, XmssWiringProof,
};
use keccak_warp_v1::keccak_gkr_hc2::{ScratchE256, eq_table_lsb};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecMode {
    /// 100% GPU Depth-12 HC2 GKR + GPU Rate-1/2 Commit + VRAM L0 Open.
    PureGpu,
    /// Simultaneous Heterogeneous GPU + CPU Co-Execution:
    ///   - Overlaps `CpuBlockWitness` build behind GPU Rate-1/2 Commit (`0 ms` exposed!)
    ///   - Splits HC2 GKR Phase 1 & 2 simultaneously across RX 9060 XT + 9950X AVX-512 GFNI
    ///   - Runs HC2 GKR Phase 3 on 9950X AVX-512 VPCLMULQDQ overlapping GPU witness windows!
    HybridCoExec,
}

#[inline]
unsafe fn alloc_huge_uninit<T>(len: usize) -> Vec<T> {
    let mut v = Vec::with_capacity(len);
    #[cfg(target_os = "linux")]
    {
        let bytes = len.saturating_mul(core::mem::size_of::<T>());
        if bytes >= (2 << 20) {
            unsafe extern "C" {
                fn madvise(
                    addr: *mut core::ffi::c_void,
                    length: usize,
                    advice: core::ffi::c_int,
                ) -> core::ffi::c_int;
            }
            const MADV_HUGEPAGE: core::ffi::c_int = 14;
            let ptr = v.as_mut_ptr() as usize;
            let page = 4096usize;
            let start = ptr & !(page - 1);
            let end = (ptr + bytes + page - 1) & !(page - 1);
            unsafe {
                madvise(start as *mut core::ffi::c_void, end - start, MADV_HUGEPAGE);
            }
        }
    }
    unsafe {
        v.set_len(len);
    }
    v
}
use keccak_warp_v1::merkle::{MerkleTree, PrunedOpening};
use keccak_warp_v1::ntt::AdditiveNtt;
use keccak_warp_v1::warp::{WarpParams, commit_witness_only, eq_table_e256};
use keccak_warp_v1::whir_decider::{
    FoldRoundMsg, L0CodeMode, SecurityLevel, Subspace, WhirConfig, WhirFinalLevel,
    WhirIntermediateLevel, WhirProof,
};
use keccak_warp_v1::xmss_direct::{
    DirectXmssPublicKey, DirectXmssSignature, LAYER_HEIGHT, VERIFY_PERMS_PER_SIG,
    build_direct_xmss_witness_k,
};

const WIRE_SLOTS: [usize; 8] = [4, 5, 6, 7, SLOT_PREV0, SLOT_PREV1, SLOT_SEL45, SLOT_SEL67];
const MERKLE_PAD_V1: u8 = 0x01;

/// Persistent VRAM workspace for Single-Commit Direct Rate-1/2 (`k0 = 6`, `64` lanes, `log_inv_rate = 1`).
/// Shares `witness_k_buf` between Rate-1/2 NTT AND `Hc2Gpu` (single upload, `-1.00 GiB` VRAM!).
pub struct DirectGpuWorkspace {
    pub b: usize,
    pub msg_len: u32,
    pub lanes: u32,
    pub block_len: u32,
    pub witness_k_buf: wgpu::Buffer,
    pub tw_buf: wgpu::Buffer,
    pub cw_lo_buf: wgpu::Buffer,
    pub cw_hi_buf: wgpu::Buffer,
    pub merkle_level_bufs: Vec<wgpu::Buffer>,
    pub hc2_ws: Hc2GpuWorkspace,
}

impl DirectGpuWorkspace {
    pub fn new(device: &wgpu::Device, b: usize) -> Self {
        assert!(b >= 10 && b <= 22, "DirectGpuWorkspace expects 10 <= b <= 22");
        let lanes: u32 = 64; // k0 = 6 (BinaryRsHalfJohnson)
        let msg_len: u32 = 1u32 << b;
        let block_len: u32 = msg_len << 1; // Rate-1/2 (`log_inv_rate = 1`)
        let half_bytes = (msg_len as u64) * (lanes as u64) * 8;

        let witness_k_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("direct_witness_k"),
            size: half_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cw_lo_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("direct_cw_lo"),
            size: half_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cw_hi_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("direct_cw_hi"),
            size: half_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let gpu_ntt = crate::cpu_ref::AdditiveNtt::new(b + 1);
        let tw_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("direct_ntt_tw"),
            contents: bytemuck::cast_slice(&gpu_ntt.gpu_tw_tables),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let depth = block_len.trailing_zeros() as usize;
        let mut merkle_level_bufs = Vec::with_capacity(depth + 1);
        let mut cur = block_len;
        for lv in 0..=depth {
            merkle_level_bufs.push(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("direct_merkle_lv{lv}")),
                size: (cur as u64) * (DIGEST_BYTES as u64),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            cur = (cur / 2).max(1);
        }

        let hc2_ws = Hc2GpuWorkspace::new(device, b);

        Self {
            b,
            msg_len,
            lanes,
            block_len,
            witness_k_buf,
            tw_buf,
            cw_lo_buf,
            cw_hi_buf,
            merkle_level_bufs,
            hc2_ws,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct DirectGpuTimings {
    pub witness_build_ms: f64,
    pub upload_ms: f64,
    pub ntt_ms: f64,
    pub merkle_ms: f64,
    pub gkr_ms: f64,
    pub gkr_breakdown: Hc2GpuTimings,
    pub wiring_ms: f64,
    pub whir_l0_fold_ms: f64,
    pub whir_l1_commit_ms: f64,
    pub whir_l0_open_vram_ms: f64,
    pub whir_l0_glue_ms: f64,
    pub whir_rest_ms: f64,
    pub serialize_ms: f64,
    pub total_ms: f64,
    pub cpu_keccak_perms: u64,
}

impl DirectGpuTimings {
    pub fn leaf_commit_ms(&self) -> f64 {
        self.upload_ms + self.ntt_ms + self.merkle_ms
    }
    pub fn whir_total_ms(&self) -> f64 {
        self.whir_l0_fold_ms
            + self.whir_l1_commit_ms
            + self.whir_l0_open_vram_ms
            + self.whir_l0_glue_ms
            + self.whir_rest_ms
    }
}

/// Upload `witness_k` ONCE to VRAM, run Rate-1/2 Split-Coset Additive NTT (`cw_lo`, `cw_hi`),
/// and build the full Keccak-384 Merkle tree in VRAM (`root` read back = 48 B!).
pub fn commit_direct_r2_gpu(
    gpu: &KeccakWarpGpu,
    ws: &DirectGpuWorkspace,
    witness_k: &[K],
) -> (Digest384, f64, f64, f64) {
    let expected_len = (ws.msg_len as usize) * (ws.lanes as usize);
    assert_eq!(witness_k.len(), expected_len);

    let t_up = Instant::now();
    let raw_bytes: &[u8] = unsafe {
        core::slice::from_raw_parts(witness_k.as_ptr() as *const u8, witness_k.len() * 8)
    };
    gpu.queue.write_buffer(&ws.witness_k_buf, 0, raw_bytes);
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    let upload_ms = t_up.elapsed().as_secs_f64() * 1e3;

    let ntt_ms = gpu.encode_rs_k_r2_split_vram_into(
        &ws.witness_k_buf,
        &ws.tw_buf,
        &ws.cw_lo_buf,
        &ws.cw_hi_buf,
        ws.msg_len,
        ws.lanes,
    );

    let leaf_bufs = [(&ws.cw_lo_buf, ws.msg_len), (&ws.cw_hi_buf, ws.msg_len)];
    let (root, merkle_ms) = gpu.build_merkle_384_vram_tree_into(
        &leaf_bufs,
        &ws.merkle_level_bufs,
        ws.lanes * 8,
        MERKLE_PAD_V1,
    );
    (root, upload_ms, ntt_ms, merkle_ms)
}

/// Bit-exact GPU <-> CPU verification test for Rate-1/2 Split-Coset Additive NTT + Keccak-384 Merkle
/// + `open_pruned_merkle_384_vram` against `keccak_warp_v1::warp::commit_witness_only`!
pub fn verify_direct_r2_commit_bit_exact(gpu: &KeccakWarpGpu, b: usize) -> (f64, f64, f64) {
    let mu = b + SLOTS_LOG;
    let n = 1usize << mu;
    let mut s = 0x2026_1128_cafe_babeu64 ^ (b as u64);
    let witness_k: Vec<K> = (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            K(s)
        })
        .collect();

    let ws = DirectGpuWorkspace::new(&gpu.device, b);
    let (gpu_root, up_ms, ntt_ms, mk_ms) = commit_direct_r2_gpu(gpu, &ws, &witness_k);

    let ntt_cpu = AdditiveNtt::new(b + 1);
    let params = WarpParams::rs(1, mu, 6, 1, 32, 0);
    let cpu_committed = commit_witness_only(&params, &ntt_cpu, witness_k);
    assert_eq!(
        gpu_root, cpu_committed.claim.root,
        "GPU Rate-1/2 Direct commit root MISMATCH vs keccak-warp-v1 CPU at b={b}!"
    );

    // Also verify `open_pruned_merkle_384_vram` 100% bit-exact across queries spanning BOTH `cw_lo` and `cw_hi`!
    let block_len = 1usize << (b + 1);
    let queries = vec![
        0,
        1,
        7,
        (1 << b) - 1,
        1 << b,
        (1 << b) + 13,
        block_len - 2,
        block_len - 1,
    ];
    let leaf_bufs = [(&ws.cw_lo_buf, ws.msg_len), (&ws.cw_hi_buf, ws.msg_len)];
    let gpu_open =
        gpu.open_pruned_merkle_384_vram(&leaf_bufs, &ws.merkle_level_bufs, ws.lanes * 8, &queries);
    let cpu_open =
        cpu_committed
            .tree
            .open_pruned(cpu_committed.leaf_bytes_slice(), 64 * 8, &queries);

    assert_eq!(gpu_open.leaves.len(), cpu_open.leaves.len());
    for (g, c) in gpu_open.leaves.iter().zip(&cpu_open.leaves) {
        assert_eq!(g.0, c.0, "opened leaf index mismatch");
        assert_eq!(g.1, c.1, "opened leaf payload mismatch at col {}", g.0);
    }
    assert_eq!(
        gpu_open.siblings, cpu_open.siblings,
        "pruned Merkle sibling list mismatch!"
    );
    assert!(
        MerkleTree::verify_pruned(&gpu_root, block_len, &queries, 64 * 8, &gpu_open),
        "MerkleTree::verify_pruned failed on GPU opening!"
    );

    (up_ms, ntt_ms, mk_ms)
}

// =============================================================================
// Direct XMSS Wiring Zerocheck + BatchedWeightSpec (m_batches = 1)
// =============================================================================

struct SplitEq {
    lo_bits: usize,
    lo_mask: usize,
    eq_lo: Vec<E256>,
    eq_hi: Vec<E256>,
}

impl SplitEq {
    fn new(r: &[E256]) -> Self {
        let mid = r.len() / 2;
        let lo_bits = r.len() - mid;
        Self {
            lo_bits,
            lo_mask: (1usize << lo_bits) - 1,
            eq_hi: eq_table_e256(&r[..mid]),
            eq_lo: eq_table_e256(&r[mid..]),
        }
    }
    #[inline(always)]
    fn at(&self, idx: usize) -> E256 {
        self.eq_hi[idx >> self.lo_bits] * self.eq_lo[idx & self.lo_mask]
    }
}

fn compute_public_target(
    pks: &[DirectXmssPublicKey],
    msgs: &[[u64; 4]],
    r_pub: &[E256],
    gamma_pub: E256,
) -> E256 {
    let eq_pub = SplitEq::new(r_pub);
    let gp = powers_e256(gamma_pub, 12);
    let mut acc = E256::ZERO;
    for (s, (pk, msg)) in pks.iter().zip(msgs).enumerate() {
        let base_t = s * VERIFY_PERMS_PER_SIG;
        let t_end = base_t + (VERIFY_PERMS_PER_SIG - 1);
        acc += eq_pub.at(t_end) * (gp[0] * K(pk.root[0]) + gp[1] * K(pk.root[1]));

        acc += eq_pub.at(base_t)
            * (gp[2] * K(pk.public_param[0])
                + gp[3] * K(pk.public_param[1])
                + gp[4] * K(msg[0])
                + gp[5] * K(msg[1])
                + gp[6] * K(msg[2])
                + gp[7] * K(msg[3]));

        let t_m1 = base_t + 93;
        acc += eq_pub.at(t_m1) * (gp[8] * K(pk.public_param[0]) + gp[9] * K(pk.public_param[1]));

        for off in (77..77 + LAYER_HEIGHT).chain(170..170 + LAYER_HEIGHT) {
            acc += eq_pub.at(base_t + off) * gp[11];
        }
    }
    acc
}

/// Bit-exact Direct `leanXMSS` Wiring Degree-3 Zerocheck + Ring-Switching `BatchedWeightSpec`
/// matching `keccak_warp_v1::keccak_gkr::prove_batched_circuits_with_arena` (`m_batches = 1`).
pub fn prove_direct_wiring_and_spec(
    witness_k: &[K],
    b: usize,
    pks: &[DirectXmssPublicKey],
    msgs: &[[u64; 4]],
    gkr_claims: GkrBitSliceClaims,
    tr: &mut Transcript,
) -> (XmssWiringProof, BatchedWeightSpec) {
    let n_perms = 1usize << b;
    assert_eq!(witness_k.len(), n_perms * SLOTS_PER_PERM);
    assert_eq!(pks.len(), msgs.len());

    let r_wire: Vec<E256> = (0..b).map(|_| tr.challenge_e256()).collect();
    let gamma_w = tr.challenge_e256();
    let gw = powers_e256(gamma_w, 6);

    let mut eq_w = eq_table_e256(&r_wire);
    let eval_c = |v: [E256; 8]| -> E256 {
        let [in4, in5, in6, in7, prev0, prev1, s45, s67] = v;
        gw[0] * s45 * (in4 + prev0)
            + gw[1] * s45 * (in5 + prev1)
            + gw[2] * s67 * (in6 + prev0)
            + gw[3] * s67 * (in7 + prev1)
            + gw[4] * s45 * (s45 + E256::ONE)
            + gw[5] * s67 * (s67 + E256::ONE)
    };

    let gw4: [E256x4; 6] = core::array::from_fn(|k| E256x4::splat(gw[k]));
    let one4 = E256x4::splat(E256::ONE);
    let eval_c4 = |v: [E256x4; 8]| -> E256x4 {
        let [in4, in5, in6, in7, prev0, prev1, s45, s67] = v;
        let mut t45 = E256x4Acc::zero();
        t45.mul_acc(gw4[0], in4.add(prev0));
        t45.mul_acc(gw4[1], in5.add(prev1));
        t45.mul_acc(gw4[4], s45.add(one4));
        let mut t67 = E256x4Acc::zero();
        t67.mul_acc(gw4[2], in6.add(prev0));
        t67.mul_acc(gw4[3], in7.add(prev1));
        t67.mul_acc(gw4[5], s67.add(one4));
        let mut out = E256x4Acc::zero();
        out.mul_acc(s45, t45.finish());
        out.mul_acc(s67, t67.finish());
        out.finish()
    };

    let mut wire_sc = Vec::with_capacity(b);
    let mut r_wire_prime = Vec::with_capacity(b);
    let mut running = E256::ZERO;
    let mut half = n_perms / 2;

    let mut cols: [Vec<E256>; 8] = if half >= 2048 {
        let eval_c_k4 = |v: [[K; 4]; 8]| -> E256x4 {
            let [in4, in5, in6, in7, prev0, prev1, s45, s67] = v;
            let k0 = core::array::from_fn(|r| s45[r] * (in4[r] + prev0[r]));
            let k1 = core::array::from_fn(|r| s45[r] * (in5[r] + prev1[r]));
            let k2 = core::array::from_fn(|r| s67[r] * (in6[r] + prev0[r]));
            let k3 = core::array::from_fn(|r| s67[r] * (in7[r] + prev1[r]));
            let k4 = core::array::from_fn(|r| s45[r] * (s45[r] + K::ONE));
            let k5 = core::array::from_fn(|r| s67[r] * (s67[r] + K::ONE));
            let mut acc = E256x4KAcc::zero();
            acc.mul_k4_acc(gw4[0], k0);
            acc.mul_k4_acc(gw4[1], k1);
            acc.mul_k4_acc(gw4[2], k2);
            acc.mul_k4_acc(gw4[3], k3);
            acc.mul_k4_acc(gw4[4], k4);
            acc.mul_k4_acc(gw4[5], k5);
            acc.finish()
        };
        let (ew_lo, ew_hi) = eq_w.split_at(half);
        let (g0, gx, gx1) = ew_lo
            .par_chunks(4096)
            .zip(ew_hi.par_chunks(4096))
            .enumerate()
            .map(|(cid, (el, eh))| {
                let base = cid * 4096;
                let mut a0 = E256x4Acc::zero();
                let mut ax = E256x4Acc::zero();
                let mut ax1 = E256x4Acc::zero();
                let mut i = 0;
                while i + 4 <= el.len() {
                    let e0 = E256x4::from_slice(&el[i..]);
                    let de = e0.add(E256x4::from_slice(&eh[i..]));
                    let ex = e0.add(de.times_x());
                    let ex1 = ex.add(de);
                    let idx0 = base + i;
                    let idx1 = idx0 + half;
                    let mut v0 = [[K::ZERO; 4]; 8];
                    let mut vx = [[K::ZERO; 4]; 8];
                    let mut vx1 = [[K::ZERO; 4]; 8];
                    for r in 0..4 {
                        let r0 = &witness_k[(idx0 + r) * SLOTS_PER_PERM..];
                        let r1 = &witness_k[(idx1 + r) * SLOTS_PER_PERM..];
                        for k in 0..8 {
                            let s = WIRE_SLOTS[k];
                            let c0 = r0[s];
                            let dc = c0 + r1[s];
                            let cx = c0 + dc.times_x();
                            v0[k][r] = c0;
                            vx[k][r] = cx;
                            vx1[k][r] = cx + dc;
                        }
                    }
                    a0.mul_acc(e0, eval_c_k4(v0));
                    ax.mul_acc(ex, eval_c_k4(vx));
                    ax1.mul_acc(ex1, eval_c_k4(vx1));
                    i += 4;
                }
                (a0.hsum(), ax.hsum(), ax1.hsum())
            })
            .reduce(
                || (E256::ZERO, E256::ZERO, E256::ZERO),
                |u, v| (u.0 + v.0, u.1 + v.1, u.2 + v.2),
            );
        let msg = Deg3Msg { g0, gx, gx1 };
        tr.absorb_e256(msg.g0);
        tr.absorb_e256(msg.gx);
        tr.absorb_e256(msg.gx1);
        wire_sc.push(msg);
        let chal = tr.challenge_e256();
        running = msg.eval(running, chal);
        r_wire_prime.push(chal);

        let chal4 = E256x4::splat(chal);
        let (lo, hi) = eq_w.split_at_mut(half);
        lo.par_chunks_mut(4096)
            .zip(hi.par_chunks(4096))
            .for_each(|(l, h)| {
                let mut i = 0;
                while i + 4 <= l.len() {
                    let e0 = E256x4::from_slice(&l[i..]);
                    let e1 = E256x4::from_slice(&h[i..]);
                    e0.mul_acc(e0.add(e1), chal4).write_slice(&mut l[i..]);
                    i += 4;
                }
            });
        eq_w.truncate(half);

        let mut out_cols: [Vec<E256>; 8] =
            core::array::from_fn(|_| unsafe { alloc_huge_uninit(half) });
        let col_ptrs: [usize; 8] = core::array::from_fn(|k| out_cols[k].as_mut_ptr() as usize);
        let chunk_sz = 4096usize.min(half);
        let n_chunks = half / chunk_sz;
        (0..n_chunks).into_par_iter().for_each(|cid| {
            let base = cid * chunk_sz;
            for i in (0..chunk_sz).step_by(4) {
                let idx0 = base + i;
                let idx1 = idx0 + half;
                let r0s = [
                    &witness_k[idx0 * SLOTS_PER_PERM..],
                    &witness_k[(idx0 + 1) * SLOTS_PER_PERM..],
                    &witness_k[(idx0 + 2) * SLOTS_PER_PERM..],
                    &witness_k[(idx0 + 3) * SLOTS_PER_PERM..],
                ];
                let r1s = [
                    &witness_k[idx1 * SLOTS_PER_PERM..],
                    &witness_k[(idx1 + 1) * SLOTS_PER_PERM..],
                    &witness_k[(idx1 + 2) * SLOTS_PER_PERM..],
                    &witness_k[(idx1 + 3) * SLOTS_PER_PERM..],
                ];
                for k in 0..8 {
                    let s = WIRE_SLOTS[k];
                    let c0 = [r0s[0][s], r0s[1][s], r0s[2][s], r0s[3][s]];
                    let dc = [
                        c0[0] + r1s[0][s],
                        c0[1] + r1s[1][s],
                        c0[2] + r1s[2][s],
                        c0[3] + r1s[3][s],
                    ];
                    let base4 = E256x4::from_array([
                        E256::from(c0[0]),
                        E256::from(c0[1]),
                        E256::from(c0[2]),
                        E256::from(c0[3]),
                    ]);
                    let folded = base4.add(chal4.mul_k4(dc));
                    let dst = unsafe {
                        core::slice::from_raw_parts_mut(
                            (col_ptrs[k] as *mut E256).add(idx0),
                            4,
                        )
                    };
                    folded.write_slice(dst);
                }
            }
        });
        half /= 2;
        out_cols
    } else {
        core::array::from_fn(|k| {
            let slot = WIRE_SLOTS[k];
            (0..n_perms)
                .map(|t| E256::from(witness_k[t * SLOTS_PER_PERM + slot]))
                .collect()
        })
    };

    let start_round = wire_sc.len();
    for _ in start_round..b {
        let (g0, gx, gx1) = if half >= 2048 {
            let (ew_lo, ew_hi) = eq_w.split_at(half);
            ew_lo
                .par_chunks(4096)
                .zip(ew_hi.par_chunks(4096))
                .enumerate()
                .map(|(cid, (el, eh))| {
                    let base = cid * 4096;
                    let mut a0 = E256x4Acc::zero();
                    let mut ax = E256x4Acc::zero();
                    let mut ax1 = E256x4Acc::zero();
                    let mut i = 0;
                    while i + 4 <= el.len() {
                        let e0 = E256x4::from_slice(&el[i..]);
                        let de = e0.add(E256x4::from_slice(&eh[i..]));
                        let ex = e0.add(de.times_x());
                        let ex1 = ex.add(de);
                        let idx0 = base + i;
                        let idx1 = idx0 + half;
                        let mut v0 = [E256x4::ZERO; 8];
                        let mut vx = [E256x4::ZERO; 8];
                        let mut vx1 = [E256x4::ZERO; 8];
                        for k in 0..8 {
                            let c0 = E256x4::from_slice(&cols[k][idx0..]);
                            let dc = c0.add(E256x4::from_slice(&cols[k][idx1..]));
                            let cx = c0.add(dc.times_x());
                            v0[k] = c0;
                            vx[k] = cx;
                            vx1[k] = cx.add(dc);
                        }
                        a0.mul_acc(e0, eval_c4(v0));
                        ax.mul_acc(ex, eval_c4(vx));
                        ax1.mul_acc(ex1, eval_c4(vx1));
                        i += 4;
                    }
                    (a0.hsum(), ax.hsum(), ax1.hsum())
                })
                .reduce(
                    || (E256::ZERO, E256::ZERO, E256::ZERO),
                    |u, v| (u.0 + v.0, u.1 + v.1, u.2 + v.2),
                )
        } else {
            let (mut a0, mut ax, mut ax1) = (E256::ZERO, E256::ZERO, E256::ZERO);
            for i in 0..half {
                let (e0, e1) = (eq_w[i], eq_w[i + half]);
                let de = e0 + e1;
                let ex = e0 + de.times_x();
                let ex1 = ex + de;
                let v0: [E256; 8] = core::array::from_fn(|k| cols[k][i]);
                let dv: [E256; 8] = core::array::from_fn(|k| v0[k] + cols[k][i + half]);
                let vx: [E256; 8] = core::array::from_fn(|k| v0[k] + dv[k].times_x());
                let vx1: [E256; 8] = core::array::from_fn(|k| vx[k] + dv[k]);
                a0 += e0 * eval_c(v0);
                ax += ex * eval_c(vx);
                ax1 += ex1 * eval_c(vx1);
            }
            (a0, ax, ax1)
        };
        let msg = Deg3Msg { g0, gx, gx1 };
        tr.absorb_e256(msg.g0);
        tr.absorb_e256(msg.gx);
        tr.absorb_e256(msg.gx1);
        wire_sc.push(msg);
        let chal = tr.challenge_e256();
        running = msg.eval(running, chal);
        r_wire_prime.push(chal);

        let chal4 = E256x4::splat(chal);
        if half >= 4096 {
            let (lo, hi) = eq_w.split_at_mut(half);
            lo.par_chunks_mut(4096)
                .zip(hi.par_chunks(4096))
                .for_each(|(l, h)| {
                    let mut i = 0;
                    while i + 4 <= l.len() {
                        let e0 = E256x4::from_slice(&l[i..]);
                        let e1 = E256x4::from_slice(&h[i..]);
                        e0.mul_acc(e0.add(e1), chal4).write_slice(&mut l[i..]);
                        i += 4;
                    }
                });
        } else {
            for i in 0..half {
                eq_w[i] = eq_w[i] + (eq_w[i] + eq_w[i + half]) * chal;
            }
        }
        eq_w.truncate(half);
        for col in &mut cols {
            if half >= 4096 {
                let (lo, hi) = col.split_at_mut(half);
                lo.par_chunks_mut(4096)
                    .zip(hi.par_chunks(4096))
                    .for_each(|(l, h)| {
                        let mut i = 0;
                        while i + 4 <= l.len() {
                            let c0 = E256x4::from_slice(&l[i..]);
                            let c1 = E256x4::from_slice(&h[i..]);
                            c0.mul_acc(c0.add(c1), chal4).write_slice(&mut l[i..]);
                            i += 4;
                        }
                    });
            } else {
                for i in 0..half {
                    col[i] = col[i] + (col[i] + col[i + half]) * chal;
                }
            }
            col.truncate(half);
        }
        half /= 2;
    }

    let wire_evals: [E256; 8] = core::array::from_fn(|k| cols[k][0]);
    debug_assert_eq!(eq_w[0] * eval_c(wire_evals), running, "direct wiring zerocheck mismatch");
    for &e in &wire_evals {
        tr.absorb_e256(e);
    }

    let rs_map = RingSwitchMap::sample(tr);
    let eta = tr.challenge_e256();
    let eta2 = eta.square();
    let w_shift = tr.challenge_e256();
    let w_pub = tr.challenge_e256();
    let w_wire = tr.challenge_e256();
    let r_shift: Vec<E256> = (0..b).map(|_| tr.challenge_e256()).collect();
    let gamma_shift = tr.challenge_e256();
    let r_pub: Vec<E256> = (0..b).map(|_| tr.challenge_e256()).collect();
    let gamma_pub = tr.challenge_e256();
    let gamma_wire_evals = tr.challenge_e256();

    let combined_slices: [E256; 64] = core::array::from_fn(|z| {
        gkr_claims.s_mid[z] + eta * gkr_claims.s_out[z] + eta2 * gkr_claims.s_end[z]
    });
    let t_rs = rs_map.target_from_slices(&combined_slices);
    let t_pub = compute_public_target(pks, msgs, &r_pub, gamma_pub);
    let g_we = powers_e256(gamma_wire_evals, 8);
    let t_wire = (0..8).fold(E256::ZERO, |a, k| a + g_we[k] * wire_evals[k]);
    let target = t_rs + w_pub * t_pub + w_wire * t_wire;

    let wiring = XmssWiringProof {
        wire_sc,
        wire_evals,
    };
    let spec = BatchedWeightSpec {
        m_batches: 1,
        m_log: 0,
        b,
        sigs_per_batch: pks.len(),
        rs_map,
        eta,
        p_mid: gkr_claims.p_mid,
        p_out: gkr_claims.p_out,
        p_end: gkr_claims.p_end,
        w_shift,
        w_pub,
        w_wire,
        r_shift,
        gamma_shift,
        r_pub,
        gamma_pub,
        r_wire_prime,
        gamma_wire_evals,
        target,
    };
    (wiring, spec)
}

// =============================================================================
// Direct-Spec BEEP m=2 Pure-Multilinear WHIR Prover with <2ms VRAM L0 Openings!
// =============================================================================

fn novel_basis_k(what: &[K], count: usize) -> Vec<K> {
    let mut basis = vec![K::ONE];
    for &w in what {
        if basis.len() >= count {
            break;
        }
        let doubled: Vec<K> = basis.iter().map(|&b| b * w).collect();
        basis.extend(doubled);
    }
    basis.truncate(count);
    basis
}

fn novel_basis_e256(what: &[E256], count: usize) -> Vec<E256> {
    if count <= 1 {
        return vec![E256::ONE; count];
    }
    let mut basis = vec![E256::ZERO; count];
    basis[0] = E256::ONE;
    let mut cur = 1usize;
    for &w in what {
        if cur >= count {
            break;
        }
        let add = (count - cur).min(cur);
        let (lo, hi) = basis.split_at_mut(cur);
        let src = &lo[..add];
        let dst = &mut hi[..add];
        if add >= 4096 {
            let w4 = E256x4::splat(w);
            dst.par_chunks_mut(4096)
                .zip(src.par_chunks(4096))
                .for_each(|(d, s)| {
                    let mut i = 0;
                    while i + 4 <= d.len() {
                        E256x4::from_slice(&s[i..]).mul(w4).write_slice(&mut d[i..]);
                        i += 4;
                    }
                    while i < d.len() {
                        d[i] = s[i] * w;
                        i += 1;
                    }
                });
        } else {
            for i in 0..add {
                dst[i] = src[i] * w;
            }
        }
        cur += add;
    }
    basis
}

fn dot_e256_par(a: &[E256], b: &[E256]) -> E256 {
    if a.len() >= 4096 {
        a.par_chunks(4096)
            .zip(b.par_chunks(4096))
            .map(|(ac, bc)| {
                let mut acc = E256x4Acc::zero();
                let mut i = 0;
                while i + 4 <= ac.len() {
                    acc.mul_acc(E256x4::from_slice(&ac[i..]), E256x4::from_slice(&bc[i..]));
                    i += 4;
                }
                let mut s = acc.hsum();
                while i < ac.len() {
                    s += ac[i] * bc[i];
                    i += 1;
                }
                s
            })
            .reduce(|| E256::ZERO, |u, v| u + v)
    } else {
        a.iter().zip(b).fold(E256::ZERO, |acc, (&x, &y)| acc + x * y)
    }
}

fn reshape_lsb_lanes(poly: &[E256], k: usize) -> Vec<Vec<E256>> {
    let lanes = 1usize << k;
    let sub_len = poly.len() >> k;
    if sub_len >= 4096 {
        let mut out: Vec<Vec<E256>> = (0..lanes)
            .map(|_| unsafe { alloc_huge_uninit(sub_len) })
            .collect();
        let ptrs: Vec<usize> = out.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
        let chunk_j = 1024usize.min(sub_len);
        let n_chunks = sub_len / chunk_j;
        (0..n_chunks).into_par_iter().for_each(|cid| {
            let j0 = cid * chunk_j;
            for j in j0..j0 + chunk_j {
                let src = &poly[j << k..(j + 1) << k];
                for m in 0..lanes {
                    unsafe {
                        *(ptrs[m] as *mut E256).add(j) = src[m];
                    }
                }
            }
        });
        out
    } else {
        let mut out = vec![vec![E256::ZERO; sub_len]; lanes];
        for j in 0..sub_len {
            let base = j << k;
            for m in 0..lanes {
                out[m][j] = poly[base | m];
            }
        }
        out
    }
}

fn decode_row_l0_or_e256(bytes: &[u8], count: usize, is_k: bool) -> Vec<E256> {
    if is_k {
        (0..count)
            .map(|i| E256::from(K(u64::from_le_bytes(bytes[i * 8..(i + 1) * 8].try_into().unwrap()))))
            .collect()
    } else {
        (0..count)
            .map(|i| E256::from_le_bytes(bytes[i * 32..(i + 1) * 32].try_into().unwrap()))
            .collect()
    }
}

#[inline(always)]
fn fold_row_linear_e256(row: &[E256], eq_fold: &[E256]) -> E256 {
    row.iter()
        .zip(eq_fold)
        .fold(E256::ZERO, |acc, (&r, &w)| acc + w * r)
}

fn finish_linear_2rounds_from_pquad(
    p_quad: &[[E256; 3]; 3],
    fold_grind_bits: u32,
    tr: &mut Transcript,
    cur_claim: &mut E256,
    fold_msgs: &mut Vec<FoldRoundMsg>,
    alphas_lvl: &mut Vec<E256>,
) {
    let msg0 = Deg2Msg {
        g0: p_quad[0][0] + p_quad[0][1],
        gx: p_quad[2][0] + p_quad[2][1],
    };
    tr.absorb_e256(msg0.g0);
    tr.absorb_e256(msg0.gx);
    let gn0 = tr.grind(fold_grind_bits);
    let a0 = tr.challenge_e256();
    *cur_claim = msg0.eval(*cur_claim, a0);
    fold_msgs.push(FoldRoundMsg {
        u0: msg0.g0,
        w: msg0.gx,
        c0: E256::ZERO,
        c1: E256::ZERO,
        grind_nonce: gn0,
    });
    alphas_lvl.push(a0);

    let g0_1 = Deg2Msg {
        g0: p_quad[0][0],
        gx: p_quad[2][0],
    }
    .eval(p_quad[0][0] + p_quad[1][0], a0);
    let gx_1 = Deg2Msg {
        g0: p_quad[0][2],
        gx: p_quad[2][2],
    }
    .eval(p_quad[0][2] + p_quad[1][2], a0);
    let msg1 = Deg2Msg { g0: g0_1, gx: gx_1 };
    tr.absorb_e256(msg1.g0);
    tr.absorb_e256(msg1.gx);
    let gn1 = tr.grind(fold_grind_bits);
    let a1 = tr.challenge_e256();
    *cur_claim = msg1.eval(*cur_claim, a1);
    fold_msgs.push(FoldRoundMsg {
        u0: msg1.g0,
        w: msg1.gx,
        c0: E256::ZERO,
        c1: E256::ZERO,
        grind_nonce: gn1,
    });
    alphas_lvl.push(a1);
}

#[inline(always)]
fn add_delta_pquad_e256(
    p_quad: &mut [[E256; 3]; 3],
    a_pos: usize,
    b_pos: usize,
    delta: E256,
    f00: E256,
    f10: E256,
    f01: E256,
    f11: E256,
) {
    let f0x = f00 + (f00 + f01).times_x();
    let f1x = f10 + (f10 + f11).times_x();
    let fx0 = f00 + (f00 + f10).times_x();
    let fx1 = f01 + (f01 + f11).times_x();
    let fxx = f0x + (f0x + f1x).times_x();
    let fv = [[f00, f01, f0x], [f10, f11, f1x], [fx0, fx1, fxx]];
    let da = if a_pos == 0 {
        [delta, E256::ZERO, delta + delta.times_x()]
    } else {
        [E256::ZERO, delta, delta.times_x()]
    };
    for a in 0..3 {
        let d = da[a];
        if d != E256::ZERO {
            if b_pos == 0 {
                p_quad[a][0] += d * fv[a][0];
                p_quad[a][2] += (d + d.times_x()) * fv[a][2];
            } else {
                if a != 1 {
                    p_quad[a][1] += d * fv[a][1];
                }
                p_quad[a][2] += d.times_x() * fv[a][2];
            }
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn accum_pquad_k_16_lo4(
    r00: &[E256; SLOTS_PER_PERM],
    r10: &[E256; SLOTS_PER_PERM],
    r01: &[E256; SLOTS_PER_PERM],
    p00: &[K],
    p10: &[K],
    p01: &[K],
    a00: &mut E256x4KAcc,
    a01: &mut E256x4KAcc,
    a0x: &mut E256x4KAcc,
    a10: &mut E256x4KAcc,
) {
    let (mut l00, mut l01, mut l0x, mut l10) = (*a00, *a01, *a0x, *a10);
    for c in 0..16 {
        let off = c * 4;
        let w00 = E256x4::from_slice(&r00[off..]);
        let w10 = E256x4::from_slice(&r10[off..]);
        let w01 = E256x4::from_slice(&r01[off..]);
        let w0x = w00.add(w00.add(w01).times_x());
        let f00 = [p00[off], p00[off + 1], p00[off + 2], p00[off + 3]];
        let f10 = [p10[off], p10[off + 1], p10[off + 2], p10[off + 3]];
        let f01 = [p01[off], p01[off + 1], p01[off + 2], p01[off + 3]];
        let f0x = core::array::from_fn(|u| f00[u] + (f00[u] + f01[u]).times_x());
        l00.mul_k4_acc(w00, f00);
        l01.mul_k4_acc(w01, f01);
        l0x.mul_k4_acc(w0x, f0x);
        l10.mul_k4_acc(w10, f10);
    }
    (*a00, *a01, *a0x, *a10) = (l00, l01, l0x, l10);
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn accum_pquad_k_16_hi4(
    r00: &[E256; SLOTS_PER_PERM],
    r10: &[E256; SLOTS_PER_PERM],
    r01: &[E256; SLOTS_PER_PERM],
    r11: &[E256; SLOTS_PER_PERM],
    p00: &[K],
    p10: &[K],
    p01: &[K],
    p11: &[K],
    a1x: &mut E256x4KAcc,
    ax0: &mut E256x4KAcc,
    ax1: &mut E256x4KAcc,
    axx: &mut E256x4KAcc,
) {
    let (mut l1x, mut lx0, mut lx1, mut lxx) = (*a1x, *ax0, *ax1, *axx);
    for c in 0..16 {
        let off = c * 4;
        let w00 = E256x4::from_slice(&r00[off..]);
        let w10 = E256x4::from_slice(&r10[off..]);
        let w01 = E256x4::from_slice(&r01[off..]);
        let w11 = E256x4::from_slice(&r11[off..]);
        let w0x = w00.add(w00.add(w01).times_x());
        let w1x = w10.add(w10.add(w11).times_x());
        let wx0 = w00.add(w00.add(w10).times_x());
        let wx1 = w01.add(w01.add(w11).times_x());
        let wxx = w0x.add(w0x.add(w1x).times_x());

        let f00 = [p00[off], p00[off + 1], p00[off + 2], p00[off + 3]];
        let f10 = [p10[off], p10[off + 1], p10[off + 2], p10[off + 3]];
        let f01 = [p01[off], p01[off + 1], p01[off + 2], p01[off + 3]];
        let f11 = [p11[off], p11[off + 1], p11[off + 2], p11[off + 3]];
        let f0x: [K; 4] = core::array::from_fn(|u| f00[u] + (f00[u] + f01[u]).times_x());
        let f1x: [K; 4] = core::array::from_fn(|u| f10[u] + (f10[u] + f11[u]).times_x());
        let fx0: [K; 4] = core::array::from_fn(|u| f00[u] + (f00[u] + f10[u]).times_x());
        let fx1: [K; 4] = core::array::from_fn(|u| f01[u] + (f01[u] + f11[u]).times_x());
        let fxx: [K; 4] = core::array::from_fn(|u| f0x[u] + (f0x[u] + f1x[u]).times_x());

        l1x.mul_k4_acc(w1x, f1x);
        lx0.mul_k4_acc(wx0, fx0);
        lx1.mul_k4_acc(wx1, fx1);
        lxx.mul_k4_acc(wxx, fxx);
    }
    (*a1x, *ax0, *ax1, *axx) = (l1x, lx0, lx1, lxx);
}

#[inline(never)]
fn accum_pquad_ee_16_p01(
    wf: &[[E256x4; 16]; 4],
    pf: &[[E256x4; 16]; 4],
    a00: &mut E256x4Acc,
    a01: &mut E256x4Acc,
) {
    let (mut l0, mut l1) = (*a00, *a01);
    for c in 0..16 {
        l0.mul_acc(wf[0][c], pf[0][c]);
        l1.mul_acc(wf[2][c], pf[2][c]);
    }
    (*a00, *a01) = (l0, l1);
}

#[inline(never)]
fn accum_pquad_ee_16_p23(
    wf: &[[E256x4; 16]; 4],
    pf: &[[E256x4; 16]; 4],
    a0x: &mut E256x4Acc,
    a10: &mut E256x4Acc,
) {
    let (mut l0, mut l1) = (*a0x, *a10);
    for c in 0..16 {
        let w00 = wf[0][c];
        let w0x = w00.add(w00.add(wf[2][c]).times_x());
        let f00 = pf[0][c];
        let f0x = f00.add(f00.add(pf[2][c]).times_x());
        l0.mul_acc(w0x, f0x);
        l1.mul_acc(wf[1][c], pf[1][c]);
    }
    (*a0x, *a10) = (l0, l1);
}

#[inline(never)]
fn accum_pquad_ee_16_p45(
    wf: &[[E256x4; 16]; 4],
    pf: &[[E256x4; 16]; 4],
    a1x: &mut E256x4Acc,
    ax0: &mut E256x4Acc,
) {
    let (mut l0, mut l1) = (*a1x, *ax0);
    for c in 0..16 {
        let w00 = wf[0][c];
        let w10 = wf[1][c];
        let w1x = w10.add(w10.add(wf[3][c]).times_x());
        let wx0 = w00.add(w00.add(w10).times_x());
        let f00 = pf[0][c];
        let f10 = pf[1][c];
        let f1x = f10.add(f10.add(pf[3][c]).times_x());
        let fx0 = f00.add(f00.add(f10).times_x());
        l0.mul_acc(w1x, f1x);
        l1.mul_acc(wx0, fx0);
    }
    (*a1x, *ax0) = (l0, l1);
}

#[inline(never)]
fn accum_pquad_ee_16_p67(
    wf: &[[E256x4; 16]; 4],
    pf: &[[E256x4; 16]; 4],
    ax1: &mut E256x4Acc,
    axx: &mut E256x4Acc,
) {
    let (mut l0, mut l1) = (*ax1, *axx);
    for c in 0..16 {
        let (w00, w10, w01, w11) = (wf[0][c], wf[1][c], wf[2][c], wf[3][c]);
        let wx1 = w01.add(w01.add(w11).times_x());
        let w0x = w00.add(w00.add(w01).times_x());
        let w1x = w10.add(w10.add(w11).times_x());
        let wxx = w0x.add(w0x.add(w1x).times_x());

        let (f00, f10, f01, f11) = (pf[0][c], pf[1][c], pf[2][c], pf[3][c]);
        let fx1 = f01.add(f01.add(f11).times_x());
        let f0x = f00.add(f00.add(f01).times_x());
        let f1x = f10.add(f10.add(f11).times_x());
        let fxx = f0x.add(f0x.add(f1x).times_x());

        l0.mul_acc(wx1, fx1);
        l1.mul_acc(wxx, fxx);
    }
    (*ax1, *axx) = (l0, l1);
}

#[inline(always)]
fn accum_pquad_ee_16_pair(
    wf: &[[E256x4; 16]; 4],
    pf: &[[E256x4; 16]; 4],
    acc: &mut [[E256x4Acc; 3]; 3],
) {
    let (mut a00, mut a01) = (acc[0][0], acc[0][1]);
    accum_pquad_ee_16_p01(wf, pf, &mut a00, &mut a01);
    (acc[0][0], acc[0][1]) = (a00, a01);

    let (mut a0x, mut a10) = (acc[0][2], acc[1][0]);
    accum_pquad_ee_16_p23(wf, pf, &mut a0x, &mut a10);
    (acc[0][2], acc[1][0]) = (a0x, a10);

    let (mut a1x, mut ax0) = (acc[1][2], acc[2][0]);
    accum_pquad_ee_16_p45(wf, pf, &mut a1x, &mut ax0);
    (acc[1][2], acc[2][0]) = (a1x, ax0);

    let (mut ax1, mut axx) = (acc[2][1], acc[2][2]);
    accum_pquad_ee_16_p67(wf, pf, &mut ax1, &mut axx);
    (acc[2][1], acc[2][2]) = (ax1, axx);
}

fn stream_linear_r01_from_k(
    eval: &DirectL0WeightEval,
    wk: &[K],
    lanes0: usize,
    msg_len: usize,
    perms_per_lane: usize,
    fold_grind_bits: u32,
    tr: &mut Transcript,
    cur_claim: &mut E256,
    fold_msgs: &mut Vec<FoldRoundMsg>,
    alphas_lvl: &mut Vec<E256>,
) {
    let n_grp = lanes0 / 4;
    let chunk_rows = 32usize.min(perms_per_lane);
    let chunks_per_grp = perms_per_lane / chunk_rows;
    let total_tasks = n_grp * chunks_per_grp;

    let mut p_quad = (0..total_tasks)
        .into_par_iter()
        .fold(
            || [[E256x4KAcc::zero(); 3]; 3],
            |mut acc, task| {
                let g = task / chunks_per_grp;
                let cid = task % chunks_per_grp;
                let t_base = cid * chunk_rows;
                let p00 = &wk[(4 * g) * msg_len..(4 * g + 1) * msg_len];
                let p10 = &wk[(4 * g + 1) * msg_len..(4 * g + 2) * msg_len];
                let p01 = &wk[(4 * g + 2) * msg_len..(4 * g + 3) * msg_len];
                let p11 = &wk[(4 * g + 3) * msg_len..(4 * g + 4) * msg_len];
                let mut r00 = [E256::ZERO; SLOTS_PER_PERM];
                let mut r10 = [E256::ZERO; SLOTS_PER_PERM];
                let mut r01 = [E256::ZERO; SLOTS_PER_PERM];
                let mut r11 = [E256::ZERO; SLOTS_PER_PERM];
                let (mut a00, mut a01, mut a0x, mut a10) =
                    (acc[0][0], acc[0][1], acc[0][2], acc[1][0]);
                let (mut a1x, mut ax0, mut ax1, mut axx) =
                    (acc[1][2], acc[2][0], acc[2][1], acc[2][2]);
                for r in 0..chunk_rows {
                    let tl = t_base + r;
                    eval.build_dense_row((4 * g) * perms_per_lane + tl, &mut r00);
                    eval.build_dense_row((4 * g + 1) * perms_per_lane + tl, &mut r10);
                    eval.build_dense_row((4 * g + 2) * perms_per_lane + tl, &mut r01);
                    eval.build_dense_row((4 * g + 3) * perms_per_lane + tl, &mut r11);
                    let j_off = tl * SLOTS_PER_PERM;
                    let k00 = &p00[j_off..j_off + SLOTS_PER_PERM];
                    let k10 = &p10[j_off..j_off + SLOTS_PER_PERM];
                    let k01 = &p01[j_off..j_off + SLOTS_PER_PERM];
                    let k11 = &p11[j_off..j_off + SLOTS_PER_PERM];
                    accum_pquad_k_16_lo4(
                        &r00, &r10, &r01, k00, k10, k01, &mut a00, &mut a01, &mut a0x, &mut a10,
                    );
                    accum_pquad_k_16_hi4(
                        &r00, &r10, &r01, &r11, k00, k10, k01, k11, &mut a1x, &mut ax0, &mut ax1,
                        &mut axx,
                    );
                }
                acc[0][0] = a00;
                acc[0][1] = a01;
                acc[0][2] = a0x;
                acc[1][0] = a10;
                acc[1][2] = a1x;
                acc[2][0] = ax0;
                acc[2][1] = ax1;
                acc[2][2] = axx;
                acc
            },
        )
        .map(|a| {
            let mut out = [[E256::ZERO; 3]; 3];
            for x in 0..3 {
                for y in 0..3 {
                    out[x][y] = a[x][y].hsum();
                }
            }
            out
        })
        .reduce(
            || [[E256::ZERO; 3]; 3],
            |mut a, b| {
                for x in 0..3 {
                    for y in 0..3 {
                        a[x][y] += b[x][y];
                    }
                }
                a
            },
        );

    for g in 0..n_grp {
        let p00 = &wk[(4 * g) * msg_len..(4 * g + 1) * msg_len];
        let p10 = &wk[(4 * g + 1) * msg_len..(4 * g + 2) * msg_len];
        let p01 = &wk[(4 * g + 2) * msg_len..(4 * g + 3) * msg_len];
        let p11 = &wk[(4 * g + 3) * msg_len..(4 * g + 4) * msg_len];
        for u in 0..4 {
            let a_pos = u & 1;
            let b_pos = u >> 1;
            for &(local_j, delta) in &eval.pub_deltas_by_lane[4 * g + u] {
                add_delta_pquad_e256(
                    &mut p_quad,
                    a_pos,
                    b_pos,
                    delta,
                    E256::from(p00[local_j]),
                    E256::from(p10[local_j]),
                    E256::from(p01[local_j]),
                    E256::from(p11[local_j]),
                );
            }
        }
    }

    finish_linear_2rounds_from_pquad(
        &p_quad,
        fold_grind_bits,
        tr,
        cur_claim,
        fold_msgs,
        alphas_lvl,
    );
}

fn stream_linear_r23_from_k(
    eval: &DirectL0WeightEval,
    wk: &[K],
    lanes0: usize,
    msg_len: usize,
    perms_per_lane: usize,
    fold_grind_bits: u32,
    tr: &mut Transcript,
    cur_claim: &mut E256,
    fold_msgs: &mut Vec<FoldRoundMsg>,
    alphas_lvl: &mut Vec<E256>,
) {
    let w_c2 = eq_table_lsb(&alphas_lvl[..2]);
    let use_unit0 = w_c2[0] != E256::ZERO;
    let (norm_s, w_rel) = if use_unit0 {
        let inv0 = w_c2[0].inv();
        (w_c2[0], [E256::ONE, w_c2[1] * inv0, w_c2[2] * inv0, w_c2[3] * inv0])
    } else {
        (E256::ONE, [w_c2[0], w_c2[1], w_c2[2], w_c2[3]])
    };
    let wc4: [E256x4; 4] = core::array::from_fn(|u| E256x4::splat(w_rel[u]));
    let n_super = lanes0 / 16;
    let chunk_rows = 32usize.min(perms_per_lane);
    let chunks_per_sg = perms_per_lane / chunk_rows;
    let total_tasks = n_super * chunks_per_sg;

    let mut p_quad = (0..total_tasks)
        .into_par_iter()
        .fold(
            || [[E256x4Acc::zero(); 3]; 3],
            |mut acc, task| {
                let sg = task / chunks_per_sg;
                let cid = task % chunks_per_sg;
                let t_base = cid * chunk_rows;
                let mut tmp = [E256::ZERO; SLOTS_PER_PERM];
                let mut wf = [[E256x4::ZERO; 16]; 4];
                for r in 0..chunk_rows {
                    let tl = t_base + r;
                    let j_off = tl * SLOTS_PER_PERM;
                    let base_lane = 16 * sg;
                    for q in 0..4 {
                        let l0 = base_lane + 4 * q;
                        let mut wf_acc = [E256x4Acc::zero(); 16];
                        eval.build_dense_row(l0 * perms_per_lane + tl, &mut tmp);
                        if use_unit0 {
                            for c in 0..16 {
                                wf[q][c] = E256x4::from_slice(&tmp[c * 4..]);
                            }
                        } else {
                            let c0 = wc4[0];
                            for c in 0..16 {
                                wf_acc[c].mul_acc(c0, E256x4::from_slice(&tmp[c * 4..]));
                            }
                        }
                        for u in 1..4 {
                            eval.build_dense_row((l0 + u) * perms_per_lane + tl, &mut tmp);
                            let cu = wc4[u];
                            for c in 0..16 {
                                wf_acc[c].mul_acc(cu, E256x4::from_slice(&tmp[c * 4..]));
                            }
                        }
                        if use_unit0 {
                            for c in 0..16 {
                                wf[q][c] = wf[q][c].add(wf_acc[c].finish());
                            }
                        } else {
                            for c in 0..16 {
                                wf[q][c] = wf_acc[c].finish();
                            }
                        }
                    }
                    let mut pf = [[E256x4::ZERO; 16]; 4];
                    for q in 0..4 {
                        let l0 = base_lane + 4 * q;
                        for c in 0..16 {
                            let j = j_off + c * 4;
                            let o0 = l0 * msg_len + j;
                            let mut pk = E256x4KAcc::zero();
                            if !use_unit0 {
                                pk.mul_k4_acc(
                                    wc4[0],
                                    [wk[o0], wk[o0 + 1], wk[o0 + 2], wk[o0 + 3]],
                                );
                            }
                            for u in 1..4 {
                                let off = (l0 + u) * msg_len + j;
                                pk.mul_k4_acc(
                                    wc4[u],
                                    [wk[off], wk[off + 1], wk[off + 2], wk[off + 3]],
                                );
                            }
                            let sum_k = pk.finish();
                            pf[q][c] = if use_unit0 {
                                E256x4::from_array([
                                    E256::from(wk[o0]),
                                    E256::from(wk[o0 + 1]),
                                    E256::from(wk[o0 + 2]),
                                    E256::from(wk[o0 + 3]),
                                ])
                                .add(sum_k)
                            } else {
                                sum_k
                            };
                        }
                    }
                    accum_pquad_ee_16_pair(&wf, &pf, &mut acc);
                }
                acc
            },
        )
        .map(|a| {
            let mut out = [[E256::ZERO; 3]; 3];
            for x in 0..3 {
                for y in 0..3 {
                    out[x][y] = a[x][y].hsum();
                }
            }
            out
        })
        .reduce(
            || [[E256::ZERO; 3]; 3],
            |mut a, b| {
                for x in 0..3 {
                    for y in 0..3 {
                        a[x][y] += b[x][y];
                    }
                }
                a
            },
        );

    if use_unit0 {
        let s2 = norm_s.square();
        for x in 0..3 {
            for y in 0..3 {
                p_quad[x][y] *= s2;
            }
        }
    }

    for sg in 0..n_super {
        let base_lane = 16 * sg;
        for q in 0..4 {
            let a_pos = q & 1;
            let b_pos = q >> 1;
            for u in 0..4 {
                let lane = base_lane + 4 * q + u;
                let cu = w_c2[u];
                for &(local_j, delta) in &eval.pub_deltas_by_lane[lane] {
                    let eval_p2 = |qq: usize| -> E256 {
                        let mut v = E256::ZERO;
                        for uu in 0..4 {
                            v += w_c2[uu] * wk[(base_lane + 4 * qq + uu) * msg_len + local_j];
                        }
                        v
                    };
                    add_delta_pquad_e256(
                        &mut p_quad,
                        a_pos,
                        b_pos,
                        cu * delta,
                        eval_p2(0),
                        eval_p2(1),
                        eval_p2(2),
                        eval_p2(3),
                    );
                }
            }
        }
    }

    finish_linear_2rounds_from_pquad(
        &p_quad,
        fold_grind_bits,
        tr,
        cur_claim,
        fold_msgs,
        alphas_lvl,
    );
}

fn materialize_linear_after_stream(
    eval: &DirectL0WeightEval,
    wk: &[K],
    lanes0: usize,
    msg_len: usize,
    perms_per_lane: usize,
    alphas_done: &[E256],
) -> (Vec<Vec<E256>>, Vec<Vec<E256>>) {
    let s_fold = alphas_done.len();
    let group_sz = 1usize << s_fold;
    let rem_lanes = lanes0 >> s_fold;
    let w_c = eq_table_lsb(alphas_done);
    let wc4: Vec<E256x4> = w_c.iter().map(|&c| E256x4::splat(c)).collect();
    let chunk_rows = 32usize.min(perms_per_lane);
    let mut out_w: Vec<Vec<E256>> = Vec::with_capacity(rem_lanes);
    let mut out_p: Vec<Vec<E256>> = Vec::with_capacity(rem_lanes);
    for q in 0..rem_lanes {
        let mut wq: Vec<E256> = unsafe { alloc_huge_uninit(msg_len) };
        let mut pq: Vec<E256> = unsafe { alloc_huge_uninit(msg_len) };
        wq.par_chunks_mut(chunk_rows * SLOTS_PER_PERM)
            .zip(pq.par_chunks_mut(chunk_rows * SLOTS_PER_PERM))
            .enumerate()
            .for_each(|(cid, (dw, dp))| {
                let t_base = cid * chunk_rows;
                let rows_in = dw.len() / SLOTS_PER_PERM;
                let mut tmp = [E256::ZERO; SLOTS_PER_PERM];
                for r in 0..rows_in {
                    let tl = t_base + r;
                    let j_off = tl * SLOTS_PER_PERM;
                    let dst_w = &mut dw[r * SLOTS_PER_PERM..(r + 1) * SLOTS_PER_PERM];
                    let dst_p = &mut dp[r * SLOTS_PER_PERM..(r + 1) * SLOTS_PER_PERM];
                    let mut acc_w = [E256x4Acc::zero(); 16];
                    let mut acc_p = [E256x4KAcc::zero(); 16];
                    for u in 0..group_sz {
                        let lane = q * group_sz + u;
                        eval.build_dense_row(lane * perms_per_lane + tl, &mut tmp);
                        let cu = wc4[u];
                        let lane_off = lane * msg_len + j_off;
                        for c in 0..16 {
                            let off = c * 4;
                            acc_w[c].mul_acc(cu, E256x4::from_slice(&tmp[off..]));
                            let k_off = lane_off + off;
                            acc_p[c].mul_k4_acc(
                                cu,
                                [wk[k_off], wk[k_off + 1], wk[k_off + 2], wk[k_off + 3]],
                            );
                        }
                    }
                    for c in 0..16 {
                        acc_w[c].finish().write_slice(&mut dst_w[c * 4..]);
                        acc_p[c].finish().write_slice(&mut dst_p[c * 4..]);
                    }
                }
            });
        for u in 0..group_sz {
            let lane = q * group_sz + u;
            let cu = w_c[u];
            for &(local_j, delta) in &eval.pub_deltas_by_lane[lane] {
                wq[local_j] += cu * delta;
            }
        }
        out_w.push(wq);
        out_p.push(pq);
    }
    (out_w, out_p)
}

fn fold_4to1_inplace_e256(vecs: &mut Vec<Vec<E256>>, alphas2: &[E256], msg_len: usize) {
    let n_out = vecs.len() / 4;
    let eq4 = eq_table_lsb(alphas2);
    let e0 = E256x4::splat(eq4[0]);
    let e1 = E256x4::splat(eq4[1]);
    let e2 = E256x4::splat(eq4[2]);
    let e3 = E256x4::splat(eq4[3]);
    if n_out < 8 && msg_len >= 4096 {
        for g in 0..n_out {
            let (head, rest) = vecs[4 * g..4 * g + 4].split_at_mut(1);
            let (v0, v1, v2, v3) = (&mut head[0], &rest[0], &rest[1], &rest[2]);
            v0.par_chunks_mut(4096)
                .zip(v1.par_chunks(4096))
                .zip(v2.par_chunks(4096).zip(v3.par_chunks(4096)))
                .for_each(|((c0, c1), (c2, c3))| {
                    let mut i = 0;
                    while i + 4 <= c0.len() {
                        let mut a = E256x4Acc::zero();
                        a.mul_acc(e0, E256x4::from_slice(&c0[i..]));
                        a.mul_acc(e1, E256x4::from_slice(&c1[i..]));
                        a.mul_acc(e2, E256x4::from_slice(&c2[i..]));
                        a.mul_acc(e3, E256x4::from_slice(&c3[i..]));
                        a.finish().write_slice(&mut c0[i..]);
                        i += 4;
                    }
                });
        }
    } else {
        vecs.par_chunks_mut(4).for_each(|grp| {
            let (head, rest) = grp.split_at_mut(1);
            let (v0, v1, v2, v3) = (&mut head[0], &rest[0], &rest[1], &rest[2]);
            let mut j = 0;
            while j + 4 <= msg_len {
                let mut a = E256x4Acc::zero();
                a.mul_acc(e0, E256x4::from_slice(&v0[j..]));
                a.mul_acc(e1, E256x4::from_slice(&v1[j..]));
                a.mul_acc(e2, E256x4::from_slice(&v2[j..]));
                a.mul_acc(e3, E256x4::from_slice(&v3[j..]));
                a.finish().write_slice(&mut v0[j..]);
                j += 4;
            }
            while j < msg_len {
                v0[j] = eq4[0] * v0[j] + eq4[1] * v1[j] + eq4[2] * v2[j] + eq4[3] * v3[j];
                j += 1;
            }
        });
    }
    let mut kept = Vec::with_capacity(n_out);
    for (idx, v) in vecs.drain(..).enumerate() {
        if idx % 4 == 0 {
            kept.push(v);
        }
    }
    *vecs = kept;
}

fn fold_4to1_and_pquad_linear_e256(
    cur_lanes: &mut Vec<Vec<E256>>,
    cur_weights: &mut Vec<Vec<E256>>,
    alphas2: &[E256],
    msg_len: usize,
    fold_grind_bits: u32,
    tr: &mut Transcript,
    cur_claim: &mut E256,
    fold_msgs: &mut Vec<FoldRoundMsg>,
    alphas_lvl: &mut Vec<E256>,
) {
    let n_super = cur_lanes.len() / 16;
    let eq4 = eq_table_lsb(alphas2);
    let e0 = E256x4::splat(eq4[0]);
    let e1 = E256x4::splat(eq4[1]);
    let e2 = E256x4::splat(eq4[2]);
    let e3 = E256x4::splat(eq4[3]);

    let mut p_quad = [[E256::ZERO; 3]; 3];
    for sg in 0..n_super {
        let base = 16 * sg;
        let w_ptrs: [usize; 16] =
            core::array::from_fn(|i| cur_weights[base + i].as_mut_ptr() as usize);
        let p_ptrs: [usize; 16] =
            core::array::from_fn(|i| cur_lanes[base + i].as_mut_ptr() as usize);
        let chunk = 4096usize.min(msg_len).max(4);
        let n_chunks = msg_len.div_ceil(chunk);
        let sg_quad = (0..n_chunks)
            .into_par_iter()
            .fold(
                || [[E256x4Acc::zero(); 3]; 3],
                |mut acc, cid| {
                    let start = cid * chunk;
                    let end = (start + chunk).min(msg_len);
                    let mut i = start;
                    while i + 4 <= end {
                        let mut wf = [E256x4::ZERO; 4];
                        let mut pf = [E256x4::ZERO; 4];
                        for q in 0..4 {
                            unsafe {
                                let mut aw = E256x4Acc::zero();
                                aw.mul_acc(e0, E256x4::from_slice(core::slice::from_raw_parts((w_ptrs[4 * q] as *const E256).add(i), 4)));
                                aw.mul_acc(e1, E256x4::from_slice(core::slice::from_raw_parts((w_ptrs[4 * q + 1] as *const E256).add(i), 4)));
                                aw.mul_acc(e2, E256x4::from_slice(core::slice::from_raw_parts((w_ptrs[4 * q + 2] as *const E256).add(i), 4)));
                                aw.mul_acc(e3, E256x4::from_slice(core::slice::from_raw_parts((w_ptrs[4 * q + 3] as *const E256).add(i), 4)));
                                let fw = aw.finish();
                                fw.write_slice(core::slice::from_raw_parts_mut((w_ptrs[4 * q] as *mut E256).add(i), 4));
                                wf[q] = fw;

                                let mut ap = E256x4Acc::zero();
                                ap.mul_acc(e0, E256x4::from_slice(core::slice::from_raw_parts((p_ptrs[4 * q] as *const E256).add(i), 4)));
                                ap.mul_acc(e1, E256x4::from_slice(core::slice::from_raw_parts((p_ptrs[4 * q + 1] as *const E256).add(i), 4)));
                                ap.mul_acc(e2, E256x4::from_slice(core::slice::from_raw_parts((p_ptrs[4 * q + 2] as *const E256).add(i), 4)));
                                ap.mul_acc(e3, E256x4::from_slice(core::slice::from_raw_parts((p_ptrs[4 * q + 3] as *const E256).add(i), 4)));
                                let fp = ap.finish();
                                fp.write_slice(core::slice::from_raw_parts_mut((p_ptrs[4 * q] as *mut E256).add(i), 4));
                                pf[q] = fp;
                            }
                        }
                        let (w00, w10, w01, w11) = (wf[0], wf[1], wf[2], wf[3]);
                        let w0x = w00.add(w00.add(w01).times_x());
                        let w1x = w10.add(w10.add(w11).times_x());
                        let wx0 = w00.add(w00.add(w10).times_x());
                        let wx1 = w01.add(w01.add(w11).times_x());
                        let wxx = w0x.add(w0x.add(w1x).times_x());

                        let (f00, f10, f01, f11) = (pf[0], pf[1], pf[2], pf[3]);
                        let f0x = f00.add(f00.add(f01).times_x());
                        let f1x = f10.add(f10.add(f11).times_x());
                        let fx0 = f00.add(f00.add(f10).times_x());
                        let fx1 = f01.add(f01.add(f11).times_x());
                        let fxx = f0x.add(f0x.add(f1x).times_x());

                        acc[0][0].mul_acc(w00, f00);
                        acc[0][1].mul_acc(w01, f01);
                        acc[0][2].mul_acc(w0x, f0x);
                        acc[1][0].mul_acc(w10, f10);
                        acc[1][2].mul_acc(w1x, f1x);
                        acc[2][0].mul_acc(wx0, fx0);
                        acc[2][1].mul_acc(wx1, fx1);
                        acc[2][2].mul_acc(wxx, fxx);
                        i += 4;
                    }
                    acc
                },
            )
            .map(|a| {
                let mut out = [[E256::ZERO; 3]; 3];
                for x in 0..3 {
                    for y in 0..3 {
                        out[x][y] = a[x][y].hsum();
                    }
                }
                out
            })
            .reduce(
                || [[E256::ZERO; 3]; 3],
                |mut a, b| {
                    for x in 0..3 {
                        for y in 0..3 {
                            a[x][y] += b[x][y];
                        }
                    }
                    a
                },
            );
        for x in 0..3 {
            for y in 0..3 {
                p_quad[x][y] += sg_quad[x][y];
            }
        }
    }
    let keep4 = |vecs: &mut Vec<Vec<E256>>| {
        let mut kept = Vec::with_capacity(vecs.len() / 4);
        for (idx, v) in vecs.drain(..).enumerate() {
            if idx % 4 == 0 {
                kept.push(v);
            }
        }
        *vecs = kept;
    };
    keep4(cur_lanes);
    keep4(cur_weights);
    finish_linear_2rounds_from_pquad(
        &p_quad,
        fold_grind_bits,
        tr,
        cur_claim,
        fold_msgs,
        alphas_lvl,
    );
}

fn run_linear_fold_rounds_e256(
    cur_lanes: &mut Vec<Vec<E256>>,
    cur_weights: &mut Vec<Vec<E256>>,
    n_rounds: usize,
    msg_len: usize,
    fold_grind_bits: u32,
    tr: &mut Transcript,
    cur_claim: &mut E256,
    fold_msgs: &mut Vec<FoldRoundMsg>,
    alphas_lvl: &mut Vec<E256>,
) {
    let mut rem = n_rounds;
    if rem >= 2 && cur_lanes.len() >= 4 {
        let n_grp = cur_lanes.len() / 4;
        let p_quad = if n_grp < 8 && msg_len >= 4096 {
            let mut tot = [[E256::ZERO; 3]; 3];
            for g in 0..n_grp {
                let (w00s, w10s, w01s, w11s) = (
                    &cur_weights[4 * g],
                    &cur_weights[4 * g + 1],
                    &cur_weights[4 * g + 2],
                    &cur_weights[4 * g + 3],
                );
                let (f00s, f10s, f01s, f11s) = (
                    &cur_lanes[4 * g],
                    &cur_lanes[4 * g + 1],
                    &cur_lanes[4 * g + 2],
                    &cur_lanes[4 * g + 3],
                );
                let gq = w00s
                    .par_chunks(4096)
                    .enumerate()
                    .map(|(cid, _)| {
                        let base = cid * 4096;
                        let end = (base + 4096).min(msg_len);
                        let mut acc = [[E256x4Acc::zero(); 3]; 3];
                        let mut wf = [[E256x4::ZERO; 16]; 4];
                        let mut pf = [[E256x4::ZERO; 16]; 4];
                        let mut i = base;
                        while i + 64 <= end {
                            for c in 0..16 {
                                let off = i + c * 4;
                                wf[0][c] = E256x4::from_slice(&w00s[off..]);
                                wf[1][c] = E256x4::from_slice(&w10s[off..]);
                                wf[2][c] = E256x4::from_slice(&w01s[off..]);
                                wf[3][c] = E256x4::from_slice(&w11s[off..]);
                                pf[0][c] = E256x4::from_slice(&f00s[off..]);
                                pf[1][c] = E256x4::from_slice(&f10s[off..]);
                                pf[2][c] = E256x4::from_slice(&f01s[off..]);
                                pf[3][c] = E256x4::from_slice(&f11s[off..]);
                            }
                            accum_pquad_ee_16_pair(&wf, &pf, &mut acc);
                            i += 64;
                        }
                        let mut out = [[E256::ZERO; 3]; 3];
                        for x in 0..3 {
                            for y in 0..3 {
                                out[x][y] = acc[x][y].hsum();
                            }
                        }
                        out
                    })
                    .reduce(
                        || [[E256::ZERO; 3]; 3],
                        |mut a, b| {
                            for x in 0..3 {
                                for y in 0..3 {
                                    a[x][y] += b[x][y];
                                }
                            }
                            a
                        },
                    );
                for x in 0..3 {
                    for y in 0..3 {
                        tot[x][y] += gq[x][y];
                    }
                }
            }
            tot
        } else {
            (0..n_grp)
                .into_par_iter()
                .map(|g| {
                    let (w00s, w10s, w01s, w11s) = (
                        &cur_weights[4 * g],
                        &cur_weights[4 * g + 1],
                        &cur_weights[4 * g + 2],
                        &cur_weights[4 * g + 3],
                    );
                    let (f00s, f10s, f01s, f11s) = (
                        &cur_lanes[4 * g],
                        &cur_lanes[4 * g + 1],
                        &cur_lanes[4 * g + 2],
                        &cur_lanes[4 * g + 3],
                    );
                    let mut acc = [[E256x4Acc::zero(); 3]; 3];
                    let mut j = 0;
                    while j + 4 <= msg_len {
                        let w00 = E256x4::from_slice(&w00s[j..]);
                        let w10 = E256x4::from_slice(&w10s[j..]);
                        let w01 = E256x4::from_slice(&w01s[j..]);
                        let w11 = E256x4::from_slice(&w11s[j..]);
                        let w0x = w00.add(w00.add(w01).times_x());
                        let w1x = w10.add(w10.add(w11).times_x());
                        let wx0 = w00.add(w00.add(w10).times_x());
                        let wx1 = w01.add(w01.add(w11).times_x());
                        let wxx = w0x.add(w0x.add(w1x).times_x());

                        let f00 = E256x4::from_slice(&f00s[j..]);
                        let f10 = E256x4::from_slice(&f10s[j..]);
                        let f01 = E256x4::from_slice(&f01s[j..]);
                        let f11 = E256x4::from_slice(&f11s[j..]);
                        let f0x = f00.add(f00.add(f01).times_x());
                        let f1x = f10.add(f10.add(f11).times_x());
                        let fx0 = f00.add(f00.add(f10).times_x());
                        let fx1 = f01.add(f01.add(f11).times_x());
                        let fxx = f0x.add(f0x.add(f1x).times_x());

                        acc[0][0].mul_acc(w00, f00);
                        acc[0][1].mul_acc(w01, f01);
                        acc[0][2].mul_acc(w0x, f0x);
                        acc[1][0].mul_acc(w10, f10);
                        acc[1][2].mul_acc(w1x, f1x);
                        acc[2][0].mul_acc(wx0, fx0);
                        acc[2][1].mul_acc(wx1, fx1);
                        acc[2][2].mul_acc(wxx, fxx);
                        j += 4;
                    }
                    let mut out = [[E256::ZERO; 3]; 3];
                    for x in 0..3 {
                        for y in 0..3 {
                            out[x][y] = acc[x][y].hsum();
                        }
                    }
                    out
                })
                .reduce(
                    || [[E256::ZERO; 3]; 3],
                    |mut a, b| {
                        for x in 0..3 {
                            for y in 0..3 {
                                a[x][y] += b[x][y];
                            }
                        }
                        a
                    },
                )
        };
        finish_linear_2rounds_from_pquad(
            &p_quad,
            fold_grind_bits,
            tr,
            cur_claim,
            fold_msgs,
            alphas_lvl,
        );
        rem -= 2;
        while rem >= 2 && cur_lanes.len() >= 16 {
            let a2 = [
                alphas_lvl[alphas_lvl.len() - 2],
                alphas_lvl[alphas_lvl.len() - 1],
            ];
            fold_4to1_and_pquad_linear_e256(
                cur_lanes,
                cur_weights,
                &a2,
                msg_len,
                fold_grind_bits,
                tr,
                cur_claim,
                fold_msgs,
                alphas_lvl,
            );
            rem -= 2;
        }
        let a2 = [
            alphas_lvl[alphas_lvl.len() - 2],
            alphas_lvl[alphas_lvl.len() - 1],
        ];
        fold_4to1_inplace_e256(cur_lanes, &a2, msg_len);
        fold_4to1_inplace_e256(cur_weights, &a2, msg_len);
    }

    for _ in 0..rem {
        let half = cur_lanes.len() / 2;
        let (g0, gx) = (0..half)
            .into_par_iter()
            .map(|m| {
                let (p0, p1) = (&cur_lanes[2 * m], &cur_lanes[2 * m + 1]);
                let (w0, w1) = (&cur_weights[2 * m], &cur_weights[2 * m + 1]);
                let mut a0 = E256x4Acc::zero();
                let mut ax = E256x4Acc::zero();
                let mut j = 0;
                while j + 4 <= msg_len {
                    let vw0 = E256x4::from_slice(&w0[j..]);
                    let vw1 = E256x4::from_slice(&w1[j..]);
                    let vp0 = E256x4::from_slice(&p0[j..]);
                    let vp1 = E256x4::from_slice(&p1[j..]);
                    let vwx = vw0.add(vw0.add(vw1).times_x());
                    let vpx = vp0.add(vp0.add(vp1).times_x());
                    a0.mul_acc(vw0, vp0);
                    ax.mul_acc(vwx, vpx);
                    j += 4;
                }
                (a0.hsum(), ax.hsum())
            })
            .reduce(|| (E256::ZERO, E256::ZERO), |a, b| (a.0 + b.0, a.1 + b.1));
        let msg = Deg2Msg { g0, gx };
        tr.absorb_e256(msg.g0);
        tr.absorb_e256(msg.gx);
        let gn = tr.grind(fold_grind_bits);
        let alpha = tr.challenge_e256();
        *cur_claim = msg.eval(*cur_claim, alpha);
        fold_msgs.push(FoldRoundMsg {
            u0: msg.g0,
            w: msg.gx,
            c0: E256::ZERO,
            c1: E256::ZERO,
            grind_nonce: gn,
        });
        alphas_lvl.push(alpha);
        let a4 = E256x4::splat(alpha);
        let fold_vecs = |vecs: &mut Vec<Vec<E256>>| {
            vecs.par_chunks_mut(2).for_each(|pair| {
                let (head, rest) = pair.split_at_mut(1);
                let (v0, v1) = (&mut head[0], &rest[0]);
                let mut j = 0;
                while j + 4 <= msg_len {
                    let u0 = E256x4::from_slice(&v0[j..]);
                    let u1 = E256x4::from_slice(&v1[j..]);
                    u0.mul_acc(u0.add(u1), a4).write_slice(&mut v0[j..]);
                    j += 4;
                }
            });
            let mut kept = Vec::with_capacity(half);
            for (idx, v) in vecs.drain(..).enumerate() {
                if idx % 2 == 0 {
                    kept.push(v);
                }
            }
            *vecs = kept;
        };
        fold_vecs(cur_lanes);
        fold_vecs(cur_weights);
    }
}

/// Direct-Spec `BEEP m=2` Pure-Multilinear WHIR Prover with `< 2 ms` Direct-From-VRAM L0 Openings!
#[allow(clippy::too_many_arguments)]
pub fn prove_whir_direct_gpu(
    gpu: &KeccakWarpGpu,
    ws: &DirectGpuWorkspace,
    cfg: &WhirConfig,
    ntt: &AdditiveNtt,
    root0: &Digest384,
    witness_k: &[K],
    spec: &BatchedWeightSpec,
    tr: &mut Transcript,
    tm: &mut DirectGpuTimings,
) -> WhirProof {
    assert!(cfg.linear_fold && cfg.l0_base_field && spec.m_batches == 1);
    let levels = cfg.folds.len();

    tr.absorb_digest(root0);
    tr.absorb_e256(spec.target);

    let mut cur_lanes: Vec<Vec<E256>> = Vec::new();
    let mut cur_weights: Vec<Vec<E256>> = Vec::new();
    let mut cur_claim = spec.target;
    let mut owned_tree: Option<(MerkleTree, Vec<u8>)> = None;
    let mut cur_mu = cfg.mu;
    let mut intermediate = Vec::with_capacity(levels - 1);

    for level in 0..levels {
        let t_lvl = Instant::now();
        let k = cfg.folds[level];
        let rate = cfg.log_inv_rates[level];
        let mu_next = cur_mu - k;
        let msg_len = 1usize << mu_next;
        let block_len = 1usize << (mu_next + rate);
        let leaf_stride = if level == 0 {
            cfg.l0_leaf_stride()
        } else {
            (1usize << k) * 32
        };
        let subspace = Subspace::new(mu_next + 1);

        let mut fold_msgs = Vec::with_capacity(k);
        let mut alphas_lvl = Vec::with_capacity(k);

        let t_fold = Instant::now();
        let prof_whir = std::env::var_os("KWARP_PROF").is_some();
        let mut s_done = 0usize;
        if level == 0 {
            let lanes0 = 1usize << k;
            let t_ev = Instant::now();
            let eval = spec.build_direct_l0_eval(k);
            let perms_per_lane = msg_len / SLOTS_PER_PERM;
            assert_eq!(k, 6, "Direct Rate-1/2 GPU WHIR expects k0 = 6");
            let t_r01 = Instant::now();
            stream_linear_r01_from_k(
                &eval,
                witness_k,
                lanes0,
                msg_len,
                perms_per_lane,
                cfg.fold_grind_bits,
                tr,
                &mut cur_claim,
                &mut fold_msgs,
                &mut alphas_lvl,
            );
            let t_r23 = Instant::now();
            stream_linear_r23_from_k(
                &eval,
                witness_k,
                lanes0,
                msg_len,
                perms_per_lane,
                cfg.fold_grind_bits,
                tr,
                &mut cur_claim,
                &mut fold_msgs,
                &mut alphas_lvl,
            );
            let t_mat = Instant::now();
            let (w_mat, p_mat) = materialize_linear_after_stream(
                &eval,
                witness_k,
                lanes0,
                msg_len,
                perms_per_lane,
                &alphas_lvl,
            );
            let t_mat_done = Instant::now();
            if prof_whir {
                eprintln!(
                    "    [PROF WHIR L0] eval={:.1}ms r01={:.1}ms r23={:.1}ms mat={:.1}ms",
                    (t_r01 - t_ev).as_secs_f64() * 1e3,
                    (t_r23 - t_r01).as_secs_f64() * 1e3,
                    (t_mat - t_r23).as_secs_f64() * 1e3,
                    (t_mat_done - t_mat).as_secs_f64() * 1e3,
                );
            }
            cur_weights = w_mat;
            cur_lanes = p_mat;
            s_done = 4;
        }
        let t_rf = Instant::now();
        run_linear_fold_rounds_e256(
            &mut cur_lanes,
            &mut cur_weights,
            k - s_done,
            msg_len,
            cfg.fold_grind_bits,
            tr,
            &mut cur_claim,
            &mut fold_msgs,
            &mut alphas_lvl,
        );
        if prof_whir {
            eprintln!(
                "    [PROF WHIR L{level}] run_lin_fold={:.1}ms",
                t_rf.elapsed().as_secs_f64() * 1e3
            );
        }
        let folded = cur_lanes.pop().unwrap();
        let mut w_low = cur_weights.pop().unwrap();
        if level == 0 {
            tm.whir_l0_fold_ms = t_fold.elapsed().as_secs_f64() * 1e3;
        }

        if level == levels - 1 {
            for &c in &folded {
                tr.absorb_e256(c);
            }
            let query_grind_nonce = tr.grind(cfg.query_grind_bits);
            let queries = tr.challenge_indices(block_len, cfg.queries[level]);
            let (tree_ref, bytes_ref) = owned_tree.as_ref().expect("owned_tree at final level");
            let opening = tree_ref.open_pruned(bytes_ref, leaf_stride, &queries);

            let mut low_sc = folded[..msg_len].to_vec();
            let mut w_sc = w_low;
            let mut tail_sc = Vec::with_capacity(mu_next);
            let pt2 = E256::from(K::X);
            let mut half = msg_len / 2;
            for _ in 0..mu_next {
                let (mut g0, mut gx) = (E256::ZERO, E256::ZERO);
                for i in 0..half {
                    let (w0, w1) = (w_sc[2 * i], w_sc[2 * i + 1]);
                    let (f0, f1) = (low_sc[2 * i], low_sc[2 * i + 1]);
                    g0 += w0 * f0;
                    gx += (w0 + (w0 + w1) * pt2) * (f0 + (f0 + f1) * pt2);
                }
                let msg = Deg2Msg { g0, gx };
                tr.absorb_e256(msg.g0);
                tr.absorb_e256(msg.gx);
                tail_sc.push(msg);
                let chal = tr.challenge_e256();
                cur_claim = msg.eval(cur_claim, chal);
                for i in 0..half {
                    w_sc[i] = w_sc[2 * i] + (w_sc[2 * i] + w_sc[2 * i + 1]) * chal;
                    low_sc[i] = low_sc[2 * i] + (low_sc[2 * i] + low_sc[2 * i + 1]) * chal;
                }
                w_sc.truncate(half);
                low_sc.truncate(half);
                half /= 2;
            }
            debug_assert_eq!(w_sc[0] * low_sc[0], cur_claim, "WHIR tail mismatch!");
            tm.whir_rest_ms += t_lvl.elapsed().as_secs_f64() * 1e3;
            return WhirProof {
                intermediate,
                final_level: WhirFinalLevel {
                    fold_msgs,
                    folded,
                    query_grind_nonce,
                    opening,
                    tail_sc,
                },
            };
        }

        // Intermediate level commit (`low` -> `next_lanes` -> Rate-1/4+ NTT + Merkle)
        let t_c = Instant::now();
        let low = &folded[..msg_len];
        let k_next = cfg.folds[level + 1];
        let next_rate = cfg.log_inv_rates[level + 1];
        let lanes_next_cnt = 1usize << k_next;
        let next_msg_len = 1usize << (mu_next - k_next);
        let next_block_len = 1usize << (mu_next - k_next + next_rate);
        let next_stride = lanes_next_cnt * 32;

        let next_lanes = reshape_lsb_lanes(low, k_next);
        let mut next_leaf_bytes: Vec<u8> = unsafe { alloc_huge_uninit(next_block_len * next_stride) };
        let mut next_leaf_digests: Vec<Digest384> = unsafe { alloc_huge_uninit(next_block_len) };
        if next_rate >= 1 && next_msg_len >= 16 {
            let num_cosets = 1usize << next_rate;
            let mut enc_coset: Vec<E256> =
                unsafe { alloc_huge_uninit(lanes_next_cnt * next_msg_len) };
            let mut total_perms = 0u64;
            for c in 0..num_cosets {
                ntt.encode_rs_e256_coset_par(&next_lanes, next_rate, c, &mut enc_coset);
                let col_offset = c * next_msg_len;
                let lb_sub = &mut next_leaf_bytes
                    [col_offset * next_stride..(col_offset + next_msg_len) * next_stride];
                let dig_sub = &mut next_leaf_digests[col_offset..col_offset + next_msg_len];
                let enc: &[E256] = &enc_coset;
                let p_c: u64 = lb_sub
                    .par_chunks_mut(8 * next_stride)
                    .zip(dig_sub.par_chunks_mut(8))
                    .enumerate()
                    .map(|(bid, (byte_grp, dig_grp))| {
                        let col_base = bid * 8;
                        for kk in 0..8 {
                            let dst = &mut byte_grp[kk * next_stride..(kk + 1) * next_stride];
                            for m in 0..lanes_next_cnt {
                                dst[m * 32..(m + 1) * 32].copy_from_slice(
                                    &enc[m * next_msg_len + col_base + kk].to_le_bytes(),
                                );
                            }
                        }
                        let refs: [&[u8]; 8] = core::array::from_fn(|kk| {
                            &byte_grp[kk * next_stride..(kk + 1) * next_stride]
                        });
                        let (digs, p) = hash_leaf_384_x8_raw(&refs);
                        dig_grp.copy_from_slice(&digs);
                        p
                    })
                    .sum();
                total_perms += p_c;
            }
            add_keccak_count(total_perms);
        } else {
            let encoded_rows: Vec<Vec<E256>> = next_lanes
                .par_iter()
                .map(|row| ntt.encode_rs_e256(row, next_rate))
                .collect();
            for col in 0..next_block_len {
                let dst = &mut next_leaf_bytes[col * next_stride..(col + 1) * next_stride];
                for m in 0..lanes_next_cnt {
                    dst[m * 32..(m + 1) * 32].copy_from_slice(&encoded_rows[m][col].to_le_bytes());
                }
                let (d, p) = hash_leaf_384_raw(dst);
                next_leaf_digests[col] = d;
                add_keccak_count(p);
            }
        }
        let next_tree = MerkleTree::build_from_leaf_digests(&next_leaf_digests);
        let next_root = next_tree.root();
        if level == 0 {
            tm.whir_l1_commit_ms = t_c.elapsed().as_secs_f64() * 1e3;
        }

        tr.absorb_digest(&next_root);

        let t_gl = Instant::now();
        let mut ood_vals = Vec::with_capacity(cfg.ood_samples);
        let mut ood_bases = Vec::with_capacity(cfg.ood_samples);
        for _ in 0..cfg.ood_samples {
            let z = tr.challenge_e256();
            let what_z = subspace.at_e256(z);
            let basis_z = novel_basis_e256(&what_z, msg_len);
            let val = dot_e256_par(low, &basis_z);
            tr.absorb_e256(val);
            ood_vals.push(val);
            ood_bases.push(basis_z);
        }

        let t_gr = Instant::now();
        let query_grind_nonce = tr.grind(cfg.query_grind_bits);
        let queries = tr.challenge_indices_mod(block_len, cfg.queries[level]);
        let batch_grind_nonce = tr.grind(cfg.batch_grind_bits);
        let lambda = tr.challenge_e256();
        if prof_whir {
            eprintln!(
                "    [PROF WHIR L{level}] ood={:.1}ms grind(q={},b={})={:.1}ms",
                (t_gr - t_gl).as_secs_f64() * 1e3,
                cfg.query_grind_bits,
                cfg.batch_grind_bits,
                t_gr.elapsed().as_secs_f64() * 1e3,
            );
        }

        let opening: PrunedOpening = if level == 0 {
            let t_open = Instant::now();
            let leaf_bufs = [(&ws.cw_lo_buf, ws.msg_len), (&ws.cw_hi_buf, ws.msg_len)];
            let op = gpu.open_pruned_merkle_384_vram(
                &leaf_bufs,
                &ws.merkle_level_bufs,
                leaf_stride as u32,
                &queries,
            );
            tm.whir_l0_open_vram_ms = t_open.elapsed().as_secs_f64() * 1e3;
            op
        } else {
            let (tree_ref, bytes_ref) = owned_tree.as_ref().unwrap();
            tree_ref.open_pruned(bytes_ref, leaf_stride, &queries)
        };

        let mut lam_pow = lambda;
        for o in 0..cfg.ood_samples {
            cur_claim += lam_pow * ood_vals[o];
            let basis_z = &ood_bases[o];
            if msg_len >= 4096 {
                let lp4 = E256x4::splat(lam_pow);
                w_low
                    .par_chunks_mut(4096)
                    .zip(basis_z.par_chunks(4096))
                    .for_each(|(wc, bc)| {
                        let mut i = 0;
                        while i + 4 <= wc.len() {
                            E256x4::from_slice(&wc[i..])
                                .mul_acc(lp4, E256x4::from_slice(&bc[i..]))
                                .write_slice(&mut wc[i..]);
                            i += 4;
                        }
                    });
            } else {
                for c in 0..msg_len {
                    w_low[c] += lam_pow * basis_z[c];
                }
            }
            lam_pow *= lambda;
        }
        drop(ood_bases);

        let mut leaf_lookup = HashMap::with_capacity(opening.leaves.len());
        for (idx, bytes) in &opening.leaves {
            leaf_lookup.insert(*idx, bytes.as_slice());
        }
        let query_weights = powers_e256(lambda, queries.len());
        let eq_fold_lin = eq_table_lsb(&alphas_lvl);
        let mut batched_val = E256::ZERO;
        for (&q, &qw) in queries.iter().zip(&query_weights) {
            let row = decode_row_l0_or_e256(
                leaf_lookup[&q],
                1 << k,
                level == 0 && cfg.l0_base_field,
            );
            let val = fold_row_linear_e256(&row, &eq_fold_lin);
            batched_val += qw * val;
        }
        cur_claim += lam_pow * batched_val;

        let q_whats: Vec<Vec<K>> = queries
            .iter()
            .map(|&q| subspace.at_k(K(q as u64)))
            .collect();
        let scaled_qw: Vec<E256> = query_weights.iter().map(|&qw| lam_pow * qw).collect();
        let log_msg = msg_len.trailing_zeros() as usize;
        let lo_bits = log_msg.min(11);
        let lo_len = 1usize << lo_bits;
        let hi_len = msg_len >> lo_bits;
        let nq = queries.len();
        let bases_lo: Vec<Vec<K>> = (0..nq)
            .map(|qi| novel_basis_k(&q_whats[qi][..lo_bits], lo_len))
            .collect();
        let bases_hi: Vec<Vec<K>> = (0..nq)
            .map(|qi| novel_basis_k(&q_whats[qi][lo_bits..log_msg], hi_len))
            .collect();
        w_low
            .par_chunks_mut(lo_len)
            .enumerate()
            .for_each(|(hi, chunk)| {
                let scales: Vec<E256x4> = (0..nq)
                    .map(|qi| E256x4::splat(scaled_qw[qi] * bases_hi[qi][hi]))
                    .collect();
                let mut i = 0;
                while i + 4 <= chunk.len() {
                    let mut acc = E256x4KAcc::zero();
                    for qi in 0..nq {
                        let bl = &bases_lo[qi];
                        acc.mul_k4_acc(scales[qi], [bl[i], bl[i + 1], bl[i + 2], bl[i + 3]]);
                    }
                    E256x4::from_slice(&chunk[i..])
                        .add(acc.finish())
                        .write_slice(&mut chunk[i..]);
                    i += 4;
                }
                while i < chunk.len() {
                    let mut acc = chunk[i];
                    for qi in 0..nq {
                        acc += (scaled_qw[qi] * bases_hi[qi][hi]) * bases_lo[qi][i];
                    }
                    chunk[i] = acc;
                    i += 1;
                }
            });

        let next_weights = reshape_lsb_lanes(&w_low, k_next);
        if level == 0 {
            tm.whir_l0_glue_ms = t_gl.elapsed().as_secs_f64() * 1e3 - tm.whir_l0_open_vram_ms;
        } else {
            tm.whir_rest_ms += t_lvl.elapsed().as_secs_f64() * 1e3;
        }

        intermediate.push(WhirIntermediateLevel {
            fold_msgs,
            next_root,
            high: Vec::new(),
            ood_vals,
            query_grind_nonce,
            batch_grind_nonce,
            opening,
        });

        cur_lanes = next_lanes;
        cur_weights = next_weights;
        owned_tree = Some((next_tree, next_leaf_bytes));
        cur_mu = mu_next;
    }

    unreachable!("WHIR loop terminates at final level")
}

/// Complete End-to-End Single-Commit Direct Rate-1/2 (`BEEP m=2`, 128-bit QROM) GPU Prover!
/// Output bytes are 100% verified by unmodified `keccak_warp_v1::e2e::verify_xmss_direct`.
pub fn prove_xmss_direct_gpu(
    gpu: &KeccakWarpGpu,
    hc2: &Hc2GpuEngine,
    ws: &DirectGpuWorkspace,
    pub_in: &XmssDirectPublicInputs,
    sigs: &[DirectXmssSignature],
    ntt: &AdditiveNtt,
) -> Result<(XmssDirectProof, Vec<u8>, DirectGpuTimings), &'static str> {
    prove_xmss_direct_gpu_mode(gpu, hc2, ws, pub_in, sigs, ntt, ExecMode::PureGpu, None, None)
}

/// Same as `prove_xmss_direct_gpu`, supporting BOTH `ExecMode::PureGpu` and `ExecMode::HybridCoExec`
/// (with optional persistent `ScratchE256` & `CpuBlockWitness` to avoid per-proof `mmap`/`munmap`!).
#[allow(clippy::too_many_arguments)]
pub fn prove_xmss_direct_gpu_mode(
    gpu: &KeccakWarpGpu,
    hc2: &Hc2GpuEngine,
    ws: &DirectGpuWorkspace,
    pub_in: &XmssDirectPublicInputs,
    sigs: &[DirectXmssSignature],
    ntt: &AdditiveNtt,
    mode: ExecMode,
    scratch_opt: Option<&mut ScratchE256>,
    bw_cpu_ws_opt: Option<&mut CpuBlockWitness>,
) -> Result<(XmssDirectProof, Vec<u8>, DirectGpuTimings), &'static str> {
    if pub_in.pks.is_empty() || pub_in.pks.len() != pub_in.msgs.len() || sigs.len() != pub_in.pks.len()
    {
        return Err("direct xmss signature count mismatch");
    }
    if pub_in.l0_mode != L0CodeMode::BinaryRsHalfJohnson {
        return Err("prove_xmss_direct_gpu requires L0CodeMode::BinaryRsHalfJohnson (Rate-1/2)");
    }

    reset_keccak_count();
    let t_total = Instant::now();
    let mut tm = DirectGpuTimings::default();

    let b = pub_in.perm_log_b();
    assert_eq!(b, ws.b, "workspace b mismatch");
    let mu = b + SLOTS_LOG;
    let mut whir_cfg =
        WhirConfig::derive_with_mode_ex(mu, pub_in.security, pub_in.l0_mode, true, 0);
    whir_cfg.linear_fold = true;

    // 1. Direct `leanXMSS` flat witness generation
    let t0 = Instant::now();
    let (witness_k, b_actual) = build_direct_xmss_witness_k(&pub_in.pks, &pub_in.msgs, sigs)?;
    debug_assert_eq!(b_actual, b);
    tm.witness_build_ms = t0.elapsed().as_secs_f64() * 1e3;

    // 2. Single-Upload Persistent VRAM Rate-1/2 Split NTT + Keccak-384 Merkle Tree
    //    In `HybridCoExec`, CPU simultaneously fills persistent `CpuBlockWitness` behind GPU `ntt+merkle`!
    let mut owned_bw: Option<CpuBlockWitness> = None;
    let mut bw_ws = bw_cpu_ws_opt;
    let root = match mode {
        ExecMode::PureGpu => {
            let (root, up_ms, ntt_ms, mk_ms) = commit_direct_r2_gpu(gpu, ws, &witness_k);
            tm.upload_ms = up_ms;
            tm.ntt_ms = ntt_ms;
            tm.merkle_ms = mk_ms;
            root
        }
        ExecMode::HybridCoExec => {
            if bw_ws.is_none() {
                owned_bw = Some(CpuBlockWitness::alloc(b));
            }
            let bw_mut: &mut CpuBlockWitness = match bw_ws.as_deref_mut() {
                Some(r) => r,
                None => owned_bw.as_mut().unwrap(),
            };
            let t_up = Instant::now();
            let raw_bytes: &[u8] = unsafe {
                core::slice::from_raw_parts(witness_k.as_ptr() as *const u8, witness_k.len() * 8)
            };
            gpu.queue.write_buffer(&ws.witness_k_buf, 0, raw_bytes);
            let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
            tm.upload_ms = t_up.elapsed().as_secs_f64() * 1e3;

            let (root, ntt_ms, mk_ms) = std::thread::scope(|s| {
                let h_bw = s.spawn(|| bw_mut.fill(&witness_k));
                let ntt_ms = gpu.encode_rs_k_r2_split_vram_into(
                    &ws.witness_k_buf,
                    &ws.tw_buf,
                    &ws.cw_lo_buf,
                    &ws.cw_hi_buf,
                    ws.msg_len,
                    ws.lanes,
                );
                let leaf_bufs = [(&ws.cw_lo_buf, ws.msg_len), (&ws.cw_hi_buf, ws.msg_len)];
                let (root, mk_ms) = gpu.build_merkle_384_vram_tree_into(
                    &leaf_bufs,
                    &ws.merkle_level_bufs,
                    ws.lanes * 8,
                    MERKLE_PAD_V1,
                );
                h_bw.join().unwrap();
                (root, ntt_ms, mk_ms)
            });
            tm.ntt_ms = ntt_ms;
            tm.merkle_ms = mk_ms;
            root
        }
    };

    // Unified Fiat-Shamir Transcript (EXACT match with `keccak_warp_v1::e2e::verify_xmss_direct`)
    let mut tr = Transcript::new(b"keccak-warp-v1/e2e-xmss-direct/v2");
    pub_in.absorb_into(&mut tr);
    tr.absorb_digest(&root);

    // 3. Depth-12 Hashcaster-2 `E256` Keccak-f[1600] GKR (Pure-GPU OR Simultaneous GPU+CPU Co-Exec!)
    let t_gkr = Instant::now();
    let (gkr_proof, gkr_claims, gkr_tm) = match mode {
        ExecMode::PureGpu => hc2.prove_keccak_gkr_xmss_gpu(
            &gpu.device,
            &gpu.queue,
            &ws.hc2_ws,
            &ws.witness_k_buf,
            &witness_k,
            &mut tr,
        ),
        ExecMode::HybridCoExec => {
            let bw_cpu: &CpuBlockWitness = match bw_ws.as_deref() {
                Some(r) => r,
                None => owned_bw.as_ref().unwrap(),
            };
            let mut owned_scratch: Option<ScratchE256> = if scratch_opt.is_none() {
                Some(ScratchE256::new(ws.hc2_ws.n_blocks))
            } else {
                None
            };
            let sc = scratch_opt.unwrap_or_else(|| owned_scratch.as_mut().unwrap());
            prove_keccak_gkr_xmss_coexec(
                hc2,
                &gpu.device,
                &gpu.queue,
                &ws.hc2_ws,
                &ws.witness_k_buf,
                &witness_k,
                bw_cpu,
                sc,
                &mut tr,
            )
        }
    };
    tm.gkr_ms = t_gkr.elapsed().as_secs_f64() * 1e3;
    tm.gkr_breakdown = gkr_tm;
    let bw_drop_handle = owned_bw.map(|bw| std::thread::spawn(move || drop(bw)));

    // 4. Direct `leanXMSS` Wiring Degree-3 Zerocheck + Ring-Switching `BatchedWeightSpec`
    let t_wire = Instant::now();
    let (wiring, spec) =
        prove_direct_wiring_and_spec(&witness_k, b, &pub_in.pks, &pub_in.msgs, gkr_claims, &mut tr);
    tm.wiring_ms = t_wire.elapsed().as_secs_f64() * 1e3;

    // 5. Direct-Spec Streaming `BEEP m=2` Pure-Multilinear WHIR with `< 2 ms` VRAM L0 Openings!
    let whir_proof = prove_whir_direct_gpu(
        gpu,
        ws,
        &whir_cfg,
        ntt,
        &root,
        &witness_k,
        &spec,
        &mut tr,
        &mut tm,
    );
    if let Some(h) = bw_drop_handle {
        let _ = h.join();
    }

    let proof = XmssDirectProof {
        security: pub_in.security,
        l0_mode: pub_in.l0_mode,
        num_sigs: pub_in.pks.len(),
        b,
        root,
        circuit: BatchCircuitProof {
            gkr: gkr_proof,
            wiring,
        },
        whir_proof,
    };

    let t_ser = Instant::now();
    let bytes = proof.to_bytes();
    tm.serialize_ms = t_ser.elapsed().as_secs_f64() * 1e3;
    tm.total_ms = t_total.elapsed().as_secs_f64() * 1e3;
    tm.cpu_keccak_perms = keccak_count();
    let _ = SecurityLevel::Qrom128;

    Ok((proof, bytes, tm))
}
