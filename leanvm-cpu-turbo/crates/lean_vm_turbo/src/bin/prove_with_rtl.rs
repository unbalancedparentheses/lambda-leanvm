//! End-to-End Live `leanXMSS` Proof + Verilator/FPGA RTL Hardware Offload Verification
//!
//! Dynamically loads `hardware-wip/sim/lib_leanvm_rtl_offload.so` (which links our formally verified
//! `lambda-hdl` RTL models: `VLeanVMFpgaTop` driven via `fpga/aws-f2/host_driver.hpp` AXI4-Lite +
//! 64B AXI4-Burst HBM2 DMA, `VMerkleNodeHashPipe` 24-stage unrolled `KeccakPipe24` @ 1 parent/cyc,
//! and `VFiatShamirSponge` bit-exact EF duplex challenger), proves a live `leanXMSS` leaf, offloads
//! real Merkle tree hashing, Fiat-Shamir duplex transcripting, and Modes 0..3 field batches directly
//! onto the RTL, and verifies `0` bit differences + unmodified EF `aggregation::verify == Ok`!

use std::ffi::CString;

use aggregation::{OutputClaims, aggregate, signers_cache};
use experimental_lean_vm_core::ExperimentalProver;
use fiat_shamir::FiatShamirState;
use isa::Prover;
use lean_vm_turbo::TurboLeanVmProver;
use primitives::field::{F64, F128};
use primitives::multilinear::interp;

type InitFn = unsafe extern "C" fn();
type MerklePairsFn = unsafe extern "C" fn(u32, *const u64, *const u64, *mut u64);
type FpgaBatchFn =
    unsafe extern "C" fn(u32, u32, *const u64, *const u64, *mut u64, *mut u64);
type SpongeRunFn = unsafe extern "C" fn(*const u64, *const u64, u32, *const u64, *mut u64);
type GetStatsFn = unsafe extern "C" fn(*mut u64);

struct RtlBridge {
    _handle: *mut libc::c_void,
    init: InitFn,
    merkle_hash_pairs: MerklePairsFn,
    fpga_run_batch: FpgaBatchFn,
    sponge_run: SpongeRunFn,
    get_stats: GetStatsFn,
}

impl RtlBridge {
    fn load(path: &str) -> Self {
        let c_path = CString::new(path).expect("valid C path");
        // SAFETY: loading our freshly compiled Verilator RTL offload shared library.
        let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW) };
        assert!(
            !handle.is_null(),
            "failed to dlopen {path} (build it first with `make -C hardware-wip rtl_offload`)"
        );
        unsafe fn sym<T>(h: *mut libc::c_void, name: &str) -> T {
            let c_name = CString::new(name).unwrap();
            let ptr = unsafe { libc::dlsym(h, c_name.as_ptr()) };
            assert!(!ptr.is_null(), "missing symbol {name} in RTL offload library");
            unsafe { std::mem::transmute_copy(&ptr) }
        }
        unsafe {
            let b = Self {
                _handle: handle,
                init: sym(handle, "leanvm_rtl_init"),
                merkle_hash_pairs: sym(handle, "leanvm_rtl_merkle_hash_pairs"),
                fpga_run_batch: sym(handle, "leanvm_rtl_fpga_run_batch"),
                sponge_run: sym(handle, "leanvm_rtl_sponge_run"),
                get_stats: sym(handle, "leanvm_rtl_get_stats"),
            };
            (b.init)();
            b
        }
    }
}

struct WordRng {
    bytes: Vec<u8>,
    pos: usize,
    ctr: u64,
}

impl WordRng {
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

fn hash_pair_cpu(l: [u64; 4], r: [u64; 4]) -> [u64; 4] {
    let mut buf = [0u8; 64];
    for k in 0..4 {
        buf[k * 8..(k + 1) * 8].copy_from_slice(&l[k].to_le_bytes());
        buf[(k + 4) * 8..(k + 5) * 8].copy_from_slice(&r[k].to_le_bytes());
    }
    let h = keccak256::hash(&buf);
    std::array::from_fn(|k| u64::from_le_bytes(h[k * 8..(k + 1) * 8].try_into().unwrap()))
}

fn main() {
    let lib_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "../hardware-wip/sim/lib_leanvm_rtl_offload.so".to_string());

    println!("=== Live leanXMSS Prover <-> Formally Verified lambda-hdl RTL Offload ===");
    let rtl = RtlBridge::load(&lib_path);

    ExperimentalProver::init();
    TurboLeanVmProver::init();

    // 1. Prove a live leanXMSS leaf & verify 0 byte diffs vs untouched EF ExperimentalProver
    let n_xmss: usize = std::env::var("XMSS").ok().and_then(|s| s.parse().ok()).unwrap_or(64);
    let signers = signers_cache::get_signers::<ExperimentalProver>(n_xmss);
    let (ef_c, ef_p, _) =
        aggregate::<ExperimentalProver>(&[], signers.clone(), vec![], None, OutputClaims::All, 1)
            .expect("EF prove");
    let (tb_c, tb_p, _) =
        aggregate::<TurboLeanVmProver>(&[], signers, vec![], None, OutputClaims::All, 1)
            .expect("Turbo prove");
    assert!(ef_p.verify(&ef_c), "EF verify failed");
    assert!(tb_p.verify(&tb_c), "Turbo verify failed");
    let proof_bytes = tb_p.to_bytes();
    assert_eq!(proof_bytes, ef_p.to_bytes(), "proof byte diff vs EF!");
    println!(
        "  [1/4 PASS] Live leanXMSS proof ({n_xmss} sigs, {} B): EF verify Ok, 0 byte diffs!",
        proof_bytes.len()
    );

    let mut rng = WordRng::new(proof_bytes);

    // 2. Offload an entire 256-leaf (255 internal parent hashes) Merkle tree reduction onto
    //    24-stage unrolled KeccakPipe24 (MerkleNodeHashPipe @ 1 parent/cycle) RTL!
    let mut cur_level: Vec<[u64; 4]> = (0..256)
        .map(|_| std::array::from_fn(|_| rng.next_u64()))
        .collect();
    let mut cpu_level = cur_level.clone();
    while cur_level.len() > 1 {
        let pairs = cur_level.len() / 2;
        let mut lefts = Vec::with_capacity(pairs * 4);
        let mut rights = Vec::with_capacity(pairs * 4);
        for i in 0..pairs {
            lefts.extend_from_slice(&cur_level[2 * i]);
            rights.extend_from_slice(&cur_level[2 * i + 1]);
        }
        let mut out = vec![0u64; pairs * 4];
        unsafe {
            (rtl.merkle_hash_pairs)(pairs as u32, lefts.as_ptr(), rights.as_ptr(), out.as_mut_ptr());
        }
        let mut next_rtl = Vec::with_capacity(pairs);
        let mut next_cpu = Vec::with_capacity(pairs);
        for i in 0..pairs {
            let r_node = [out[4 * i], out[4 * i + 1], out[4 * i + 2], out[4 * i + 3]];
            let c_node = hash_pair_cpu(cpu_level[2 * i], cpu_level[2 * i + 1]);
            assert_eq!(r_node, c_node, "KeccakPipe24 RTL Merkle node mismatch!");
            next_rtl.push(r_node);
            next_cpu.push(c_node);
        }
        cur_level = next_rtl;
        cpu_level = next_cpu;
    }
    assert_eq!(cur_level[0], cpu_level[0]);
    println!(
        "  [2/4 PASS] Full 256-leaf Merkle tree (255 parent hashes) offloaded to KeccakPipe24 RTL: root {:016x}.. bit-exact!",
        cur_level[0][0]
    );

    // 3. Offload 4 x 128 = 512 live proof-derived ops (Modes 0..3) to LeanVMFpgaTop via
    //    ARM AMBA AXI4-Lite CSRs + 512 x 64B AXI4-Burst HBM2 DMA + on-chip GF(2^128) Sumcheck!
    let n = 128usize;
    for mode in 0u32..4u32 {
        let mut quads = vec![0u64; n * 8];
        let mut exp = Vec::with_capacity(n);
        let mut exp_sum = (0u64, 0u64);
        let c0 = rng.next_f128();
        let c1 = rng.next_f128();
        let w11 = c0 * c1;
        let w01 = c0 + w11;
        let w10 = c1 + w11;
        let challenges6: [u64; 6] = match mode {
            0 => [c0.c0, 0, 0, 0, 0, 0],
            1 => [c0.c0, c0.c1, c1.c0, c1.c1, 0, 0],
            2 => [w01.c0, w01.c1, w10.c0, w10.c1, w11.c0, w11.c1],
            _ => [0; 6],
        };
        for i in 0..n {
            let (out_lo, out_hi) = match mode {
                0 => {
                    let u = rng.next_f64();
                    let v = rng.next_f64();
                    quads[8 * i] = u.0;
                    quads[8 * i + 2] = v.0;
                    let uo = u + F64(c0.c0) * v;
                    let vo = uo + v;
                    (uo.0, vo.0)
                }
                1 => {
                    let a = [rng.next_f64(), rng.next_f64(), rng.next_f64(), rng.next_f64()];
                    for k in 0..4 {
                        quads[8 * i + 2 * k] = a[k].0;
                    }
                    let f0 = interp(F128::from(a[0]), F128::from(a[1]), c0);
                    let f1 = interp(F128::from(a[2]), F128::from(a[3]), c0);
                    let r = interp(f0, f1, c1);
                    (r.c0, r.c1)
                }
                2 => {
                    let v = [rng.next_f128(), rng.next_f128(), rng.next_f128(), rng.next_f128()];
                    for k in 0..4 {
                        quads[8 * i + 2 * k] = v[k].c0;
                        quads[8 * i + 2 * k + 1] = v[k].c1;
                    }
                    let r = interp(interp(v[0], v[1], c0), interp(v[2], v[3], c0), c1);
                    (r.c0, r.c1)
                }
                _ => {
                    let v = [rng.next_f128(), rng.next_f128(), rng.next_f128(), rng.next_f128()];
                    for k in 0..4 {
                        quads[8 * i + 2 * k] = v[k].c0;
                        quads[8 * i + 2 * k + 1] = v[k].c1;
                    }
                    let cross = v[0] * v[3] + v[1] * v[2];
                    (cross.c0, cross.c1)
                }
            };
            exp.push((out_lo, out_hi));
            exp_sum.0 ^= out_lo;
            exp_sum.1 ^= out_hi;
        }
        let mut got = vec![0u64; n * 2];
        let mut got_sum = [0u64; 2];
        unsafe {
            (rtl.fpga_run_batch)(
                mode,
                n as u32,
                challenges6.as_ptr(),
                quads.as_ptr(),
                got.as_mut_ptr(),
                got_sum.as_mut_ptr(),
            );
        }
        for i in 0..n {
            assert_eq!((got[2 * i], got[2 * i + 1]), exp[i], "Mode {mode} item {i} mismatch!");
        }
        assert_eq!((got_sum[0], got_sum[1]), exp_sum, "Mode {mode} CSR Sumcheck mismatch!");
    }
    println!("  [3/4 PASS] 512/512 proof-derived ops across Modes 0..3 offloaded to LeanVMFpgaTop (AXI4-Lite + 512x 64B AXI4-Burst HBM2) bit-exact!");

    // 4. Offload live EF FiatShamirState duplex sponge (6 observations + auto-rollover + sample) to RTL!
    let iv: [u64; 4] = std::array::from_fn(|_| rng.next_u64());
    let pub_in: [u64; 4] = std::array::from_fn(|_| rng.next_u64());
    let mut fs = FiatShamirState::<verifier::E>::new(iv, pub_in);
    let mut obs_raw = Vec::with_capacity(12);
    for _ in 0..6 {
        let e = rng.next_f128();
        fs.observe(verifier::E::new(e.c0, e.c1));
        obs_raw.push(e.c0);
        obs_raw.push(e.c1);
    }
    let cpu_chal = fs.sample();
    let mut rtl_chal = [0u64; 2];
    unsafe {
        (rtl.sponge_run)(iv.as_ptr(), pub_in.as_ptr(), 6, obs_raw.as_ptr(), rtl_chal.as_mut_ptr());
    }
    assert_eq!((rtl_chal[0], rtl_chal[1]), (cpu_chal.c0, cpu_chal.c1), "FiatShamirSponge RTL mismatch!");
    println!(
        "  [4/4 PASS] EF FiatShamirSponge duplex transcript offloaded to RTL: challenge {:016x}_{:016x} bit-exact!",
        rtl_chal[0], rtl_chal[1]
    );

    let mut st = [0u64; 7];
    unsafe { (rtl.get_stats)(st.as_mut_ptr()) };
    println!("=== Hardware Offload Telemetry ===");
    println!("  KeccakPipe24 (MerkleNodeHashPipe) : {} parent hashes in {} cycles", st[0], st[1]);
    println!("  LeanVMFpgaTop (AXI4-Lite + HBM2)  : {} ops, {} x 64B AXI4 bursts, {} active batch cycles", st[2], st[3], st[4]);
    println!("  FiatShamirSponge (EF Duplex)      : {} cmds in {} cycles", st[5], st[6]);
    println!("=== END-TO-END RUST <-> VERILATOR/FPGA RTL OFFLOAD PASS (0 BIT DIFFS) ===");
}
