//! Export 576 live Ethereum Foundation `leanVM` vectors (derived from a live bit-exact
//! `leanXMSS` proof!) for 3-way Rust <-> C++17 CppSim <-> Verilator RTL co-verification
//! in `hardware-wip/sim/tb_live_crosscheck.cpp`.

use std::fs::File;
use std::io::{BufWriter, Write};

use aggregation::{OutputClaims, aggregate, signers_cache};
use experimental_lean_vm_core::ExperimentalProver;
use fiat_shamir::FiatShamirState;
use isa::Prover;
use lean_vm_turbo::TurboLeanVmProver;
use primitives::field::{F64, F128};
use primitives::multilinear::interp;

struct ProofWordStream {
    bytes: Vec<u8>,
    pos: usize,
    ctr: u64,
}

impl ProofWordStream {
    fn new(bytes: Vec<u8>) -> Self {
        Self { bytes, pos: 0, ctr: 0 }
    }

    fn next_u64(&mut self) -> u64 {
        let mut buf = [0u8; 8];
        for b in &mut buf {
            *b = self.bytes[self.pos % self.bytes.len()];
            self.pos += 1;
        }
        self.ctr = self.ctr.wrapping_add(0x9E37_79B9_7F4A_7C15);
        u64::from_le_bytes(buf) ^ self.ctr
    }

    fn next_f64(&mut self) -> F64 {
        F64(self.next_u64())
    }

    fn next_f128(&mut self) -> F128 {
        F128::new(self.next_u64(), self.next_u64())
    }
}

fn main() {
    let out_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "../hardware-wip/gen/live_leanvm_vectors.txt".to_string());

    ExperimentalProver::init();
    TurboLeanVmProver::init();

    // 1. Run a real live leanXMSS proof with BOTH EF ExperimentalProver & TurboLeanVmProver
    //    and verify 0 byte differences & unmodified verifier == Ok!
    let n_xmss: usize = std::env::var("XMSS").ok().and_then(|s| s.parse().ok()).unwrap_or(64);
    let signers = signers_cache::get_signers::<ExperimentalProver>(n_xmss);
    let (ef_c, ef_p, _) =
        aggregate::<ExperimentalProver>(&[], signers.clone(), vec![], None, OutputClaims::All, 1)
            .expect("EF live leanXMSS prove");
    let (tb_c, tb_p, _) =
        aggregate::<TurboLeanVmProver>(&[], signers, vec![], None, OutputClaims::All, 1)
            .expect("Turbo live leanXMSS prove");
    assert!(ef_p.verify(&ef_c), "EF verify failed");
    assert!(tb_p.verify(&tb_c), "Turbo verify failed");
    let proof_bytes = tb_p.to_bytes();
    assert_eq!(proof_bytes, ef_p.to_bytes(), "Live leanXMSS proof has non-zero byte diff vs EF!");
    println!(
        "[RUST] Live leanXMSS ({n_xmss} sigs, {} B): verified Ok, 0 byte differences vs EF!",
        proof_bytes.len()
    );

    let mut rng = ProofWordStream::new(proof_bytes);
    let file = File::create(&out_path).expect("create live vector file");
    let mut w = BufWriter::new(file);

    // 2. Mode 0: 128 AdditiveNTTButterfly vectors (batch=128, shared twiddle per batch)
    let n_batch = 128usize;
    let tw = rng.next_f64();
    writeln!(w, "NTT {n_batch} {:016x}", tw.0).unwrap();
    for _ in 0..n_batch {
        let u = rng.next_f64();
        let v = rng.next_f64();
        let u_out = u + tw * v;
        let v_out = u_out + v;
        writeln!(w, "{:016x} {:016x} {:016x} {:016x}", u.0, v.0, u_out.0, v_out.0).unwrap();
    }

    // 3. Mode 1: 128 M13 FoldedStackL0 quads (F64 stack -> r1 -> r2 -> planar F128)
    let r1 = rng.next_f128();
    let r2 = rng.next_f128();
    writeln!(w, "FOLD {n_batch} {:016x} {:016x} {:016x} {:016x}", r1.c0, r1.c1, r2.c0, r2.c1).unwrap();
    for _ in 0..n_batch {
        let a0 = rng.next_f64();
        let a1 = rng.next_f64();
        let a2 = rng.next_f64();
        let a3 = rng.next_f64();
        let f0 = interp(F128::from(a0), F128::from(a1), r1);
        let f1 = interp(F128::from(a2), F128::from(a3), r1);
        let out = interp(f0, f1, r2);
        writeln!(
            w,
            "{:016x} {:016x} {:016x} {:016x} {:016x} {:016x}",
            a0.0, a1.0, a2.0, a3.0, out.c0, out.c1
        )
        .unwrap();
    }

    // 4. Mode 2: 128 M12/M13 BusFold4To1 quads (two-rounds-per-pass 4->1 Bus GKR)
    let b_r0 = rng.next_f128();
    let b_r1 = rng.next_f128();
    let w11 = b_r0 * b_r1;
    let w01 = b_r0 + w11;
    let w10 = b_r1 + w11;
    writeln!(
        w,
        "BUS4 {n_batch} {:016x} {:016x} {:016x} {:016x} {:016x} {:016x}",
        w01.c0, w01.c1, w10.c0, w10.c1, w11.c0, w11.c1
    )
    .unwrap();
    for _ in 0..n_batch {
        let v0 = rng.next_f128();
        let v1 = rng.next_f128();
        let v2 = rng.next_f128();
        let v3 = rng.next_f128();
        let out = interp(interp(v0, v1, b_r0), interp(v2, v3, b_r0), b_r1);
        writeln!(
            w,
            "{:016x} {:016x} {:016x} {:016x} {:016x} {:016x} {:016x} {:016x} {:016x} {:016x}",
            v0.c0, v0.c1, v1.c0, v1.c1, v2.c0, v2.c1, v3.c0, v3.c1, out.c0, out.c1
        )
        .unwrap();
    }

    // 5. Mode 3: 128 M5-M13 Cyclic5Quad3 pairs (cross = p0*q1 + p1*q0)
    writeln!(w, "CYC5 {n_batch}").unwrap();
    for _ in 0..n_batch {
        let p0 = rng.next_f128();
        let p1 = rng.next_f128();
        let q0 = rng.next_f128();
        let q1 = rng.next_f128();
        let cross = p0 * q1 + p1 * q0;
        writeln!(
            w,
            "{:016x} {:016x} {:016x} {:016x} {:016x} {:016x} {:016x} {:016x} {:016x} {:016x}",
            p0.c0, p0.c1, p1.c0, p1.c1, q0.c0, q0.c1, q1.c0, q1.c1, cross.c0, cross.c1
        )
        .unwrap();
    }

    // 6. 64 M16 MerkleLeafHashCore leaves (32 rw56_pad8 L0 + 32 rw32_pad0 WHIR L1..L4)
    let n_merkle = 64usize;
    let mut leaf_digests: Vec<[u64; 4]> = Vec::with_capacity(n_merkle);
    writeln!(w, "MERKLE {n_merkle}").unwrap();
    for i in 0..n_merkle {
        let mode_rw32 = i >= 32;
        let words: [u64; 7] = std::array::from_fn(|_| rng.next_u64());
        let n_words = if mode_rw32 { 4 } else { 7 };
        let mut msg = Vec::with_capacity(n_words * 8);
        for &word in &words[..n_words] {
            msg.extend_from_slice(&word.to_le_bytes());
        }
        let h = keccak256::hash(&msg);
        let digest: [u64; 4] = std::array::from_fn(|k| {
            u64::from_le_bytes(h[k * 8..(k + 1) * 8].try_into().unwrap())
        });
        leaf_digests.push(digest);
        writeln!(
            w,
            "{} {:016x} {:016x} {:016x} {:016x} {:016x} {:016x} {:016x} {:016x} {:016x} {:016x} {:016x}",
            if mode_rw32 { 1 } else { 0 },
            words[0], words[1], words[2], words[3], words[4], words[5], words[6],
            digest[0], digest[1], digest[2], digest[3]
        )
        .unwrap();
    }

    // 7. Full 64-leaf EF Merkle tree (level-1 parent hashes + final 256-bit Merkle root!)
    let hash_pair = |l: [u64; 4], r: [u64; 4]| -> [u64; 4] {
        let mut buf = [0u8; 64];
        for k in 0..4 {
            buf[k * 8..(k + 1) * 8].copy_from_slice(&l[k].to_le_bytes());
            buf[(k + 4) * 8..(k + 5) * 8].copy_from_slice(&r[k].to_le_bytes());
        }
        let h = keccak256::hash(&buf);
        std::array::from_fn(|k| u64::from_le_bytes(h[k * 8..(k + 1) * 8].try_into().unwrap()))
    };
    let mut level = leaf_digests.clone();
    let mut lvl1_parents: Vec<[u64; 4]> = Vec::new();
    while level.len() > 1 {
        let next: Vec<[u64; 4]> = (0..level.len() / 2)
            .map(|i| hash_pair(level[2 * i], level[2 * i + 1]))
            .collect();
        if lvl1_parents.is_empty() {
            lvl1_parents = next.clone();
        }
        level = next;
    }
    let root = level[0];
    writeln!(
        w,
        "MERKLE_TREE {} {:016x} {:016x} {:016x} {:016x}",
        lvl1_parents.len(),
        root[0], root[1], root[2], root[3]
    )
    .unwrap();
    for p in &lvl1_parents {
        writeln!(w, "{:016x} {:016x} {:016x} {:016x}", p[0], p[1], p[2], p[3]).unwrap();
    }

    // 8. Live EF FiatShamirState (overwrite-mode duplex Keccak-f[1600] sponge with auto-rollover!)
    let iv: [u64; 4] = std::array::from_fn(|_| rng.next_u64());
    let pub_in: [u64; 4] = std::array::from_fn(|_| rng.next_u64());
    let mut fs = FiatShamirState::<verifier::E>::new(iv, pub_in);
    let obs_a: [verifier::E; 6] = std::array::from_fn(|_| {
        let e = rng.next_f128();
        verifier::E::new(e.c0, e.c1)
    });
    for &x in &obs_a {
        fs.observe(x);
    }
    let chal0 = fs.sample();
    let obs_b: [verifier::E; 2] = std::array::from_fn(|_| {
        let e = rng.next_f128();
        verifier::E::new(e.c0, e.c1)
    });
    for &x in &obs_b {
        fs.observe(x);
    }
    let chal1 = fs.sample();
    writeln!(
        w,
        "SPONGE {:016x} {:016x} {:016x} {:016x} {:016x} {:016x} {:016x} {:016x}",
        iv[0], iv[1], iv[2], iv[3], pub_in[0], pub_in[1], pub_in[2], pub_in[3]
    )
    .unwrap();
    for x in obs_a {
        writeln!(w, "{:016x} {:016x}", x.c0, x.c1).unwrap();
    }
    writeln!(w, "{:016x} {:016x}", chal0.c0, chal0.c1).unwrap();
    for x in obs_b {
        writeln!(w, "{:016x} {:016x}", x.c0, x.c1).unwrap();
    }
    writeln!(w, "{:016x} {:016x}", chal1.c0, chal1.c1).unwrap();

    w.flush().unwrap();
    println!(
        "[RUST] Exported {} live EF/Rust vectors (4x{n_batch} tile + {n_merkle} Merkle + 32 MerklePipe24 + root + EF Sponge) -> {out_path}",
        4 * n_batch + n_merkle + lvl1_parents.len() + 3
    );
}
