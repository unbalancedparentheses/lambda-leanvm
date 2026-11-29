//! Microbenchmarks for the aarch64 commit path: Keccak throughput and EF's commit.
use std::time::Instant;

#[global_allocator]
static GLOBAL: allocator::Jemalloc = allocator::Jemalloc;

use primitives::field::F64;
use primitives::hash::STATE_LANES;

fn best<R>(n: usize, mut f: impl FnMut() -> R) -> f64 {
    let mut best = f64::MAX;
    let mut all = Vec::new();
    for _ in 0..n {
        let t = Instant::now();
        std::hint::black_box(f());
        let e = t.elapsed().as_secs_f64();
        all.push(format!("{:.1}", e * 1e3));
        best = best.min(e);
    }
    if std::env::var("ALL").is_ok() {
        println!("  runs ms: {}", all.join(" "));
    }
    best
}

/// Run `f` on `threads` threads at QoS `class` (0x21 interactive: performance cores; 0x11 utility: efficiency).
#[cfg(all(target_os = "macos", target_arch = "aarch64", target_feature = "sha3"))]
fn on_qos(class: u32, threads: usize, f: impl Fn() + Sync) -> f64 {
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(class: u32, relative: i32) -> i32;
    }
    let t = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                unsafe { pthread_set_qos_class_self_np(class, 0) };
                f()
            });
        }
    });
    t.elapsed().as_secs_f64()
}

fn main() {
    #[cfg(all(target_os = "macos", target_arch = "aarch64", target_feature = "sha3"))]
    if std::env::var("ECORE").is_ok() {
        use leanvm_cpu_turbo::keccak_neon as k;
        let per = 1usize << 16;
        let run = |name: &str, class: u32, threads: usize, f: &(dyn Fn(&mut [[u64; STATE_LANES]]) + Sync)| {
            let secs = on_qos(class, threads, || {
                let mut st: Vec<[u64; STATE_LANES]> = (0..per).map(|s| core::array::from_fn(|i| (i + s) as u64)).collect();
                for _ in 0..8 {
                    f(&mut st);
                }
                std::hint::black_box(&st);
            });
            println!("{name:>28} x{threads:2}: {:.2} ns/perm aggregate", secs * 1e9 / (per * 8 * threads) as f64);
        };
        let both = |name: &str, pf: &(dyn Fn(&mut [[u64; STATE_LANES]]) + Sync), ef: &(dyn Fn(&mut [[u64; STATE_LANES]]) + Sync)| {
            let work = |f: &(dyn Fn(&mut [[u64; STATE_LANES]]) + Sync)| {
                let mut st: Vec<[u64; STATE_LANES]> = (0..per).map(|s| core::array::from_fn(|i| (i + s) as u64)).collect();
                for _ in 0..8 {
                    f(&mut st);
                }
                std::hint::black_box(&st);
            };
            let t = Instant::now();
            std::thread::scope(|s| {
                s.spawn(|| on_qos(0x21, 5, || work(pf)));
                s.spawn(|| on_qos(0x11, 12, || work(ef)));
            });
            println!("{name:>28}: {:.2} ns/perm aggregate (17 threads, wall)", t.elapsed().as_secs_f64() * 1e9 / (per * 8 * 17) as f64);
        };
        both("P x2 + E x2", &|s| k::keccak_f_many(s), &|s| k::keccak_f_many(s));
        both("P x3 + E x3", &|s| k::keccak_f_many3(s), &|s| k::keccak_f_many3(s));
        both("P x3 + E x2", &|s| k::keccak_f_many3(s), &|s| k::keccak_f_many(s));
        both("P x2 + E x3", &|s| k::keccak_f_many(s), &|s| k::keccak_f_many3(s));
        for (cls, n, tag) in [(0x11u32, 12usize, "E"), (0x21, 5, "P")] {
            run(&format!("{tag} XAR 2-way"), cls, n, &|s| k::keccak_f_many(s));
            run(&format!("{tag} XAR+scalar 3"), cls, n, &|s| k::keccak_f_many3(s));
            run(&format!("{tag} EF lanes"), cls, n, &|s| primitives::hash::keccak_f_many(s));
            run(&format!("{tag} scalar"), cls, n, &|s| s.iter_mut().for_each(|x| { for &rc in &primitives::hash::RC { k::round_scalar(x, rc) } }));
        }
        return;
    }
    parallel::init();
    let n = 1usize << 16;
    let mut states: Vec<[u64; STATE_LANES]> =
        (0..n).map(|s| core::array::from_fn(|i| (i * 7 + s) as u64)).collect();
    let t = best(5, || primitives::hash::keccak_f_many(&mut states));
    println!("EF keccak_f_many 1T: {:.1} ns/perm", t * 1e9 / n as f64);
    #[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
    {
        let t = best(5, || leanvm_cpu_turbo::keccak_neon::keccak_f_many(&mut states));
        println!("XAR keccak_f_many 1T: {:.1} ns/perm", t * 1e9 / n as f64);
        let t = best(5, || leanvm_cpu_turbo::keccak_neon::keccak_f_many3(&mut states));
        println!("XAR+scalar keccak_f_many3 1T: {:.1} ns/perm", t * 1e9 / n as f64);
        let mut big: Vec<[u64; STATE_LANES]> = (0..n * 32).map(|s| core::array::from_fn(|i| (i * 5 + s) as u64)).collect();
        let t = best(5, || parallel::chunks_mut(&mut big, 3 * 1024, |_, c| leanvm_cpu_turbo::keccak_neon::keccak_f_many(c)));
        println!("XAR keccak_f_many all threads: {:.2} ns/perm", t * 1e9 / big.len() as f64);
        let t = best(5, || parallel::chunks_mut(&mut big, 3 * 1024, |_, c| leanvm_cpu_turbo::keccak_neon::keccak_f_many3(c)));
        println!("XAR+scalar keccak_f_many3 all threads: {:.2} ns/perm", t * 1e9 / big.len() as f64);
        let t = best(5, || parallel::chunks_mut(&mut big, 3 * 1024, |_, c| if leanvm_cpu_turbo::keccak_neon::scalar_pipes_spare() { leanvm_cpu_turbo::keccak_neon::keccak_f_many3(c) } else { leanvm_cpu_turbo::keccak_neon::keccak_f_many(c) }));
        println!("by core type all threads: {:.2} ns/perm", t * 1e9 / big.len() as f64);
        let t = best(5, || parallel::chunks_mut(&mut big, 3 * 1024, |_, c| if leanvm_cpu_turbo::keccak_neon::scalar_pipes_spare() { leanvm_cpu_turbo::keccak_neon::keccak_f_many(c) } else { leanvm_cpu_turbo::keccak_neon::keccak_f_many3(c) }));
        println!("inverse (P x2, E x3) all threads: {:.2} ns/perm", t * 1e9 / big.len() as f64);
    }
    let t = best(5, || {
        for s in states.iter_mut() {
            primitives::hash::keccak_f(s);
        }
    });
    println!("EF keccak_f scalar 1T: {:.1} ns/perm", t * 1e9 / n as f64);

    // EF commit at the 1400-sig leaf shape: log_n = 26, 43 lanes.
    let log_n: usize = std::env::var("LOG_N").ok().map_or(26, |v| v.parse().unwrap());
    let lanes: usize = std::env::var("LANES").ok().map_or(43, |v| v.parse().unwrap());
    let rate: usize = std::env::var("RATE").ok().map_or(1, |v| v.parse().unwrap());
    let len = lanes << (log_n - 6);
    let msg: Vec<F64> = (0..len).map(|i| F64((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1234)).collect();
    let t = best(5, || pcs::whir::commit(&msg, log_n, 6, rate).0.root);
    println!("EF commit log_n={log_n} lanes={lanes} rate={rate}: {:.1} ms", t * 1e3);

    // Leaf hashing alone, as EF hashes it: 512-byte images, every thread.
    let rows = 1usize << (log_n - 6 + rate);
    let row_words = lanes.next_multiple_of(8);
    let img: Vec<u8> = (0..rows * 512).map(|i| i as u8).collect();
    let mut out = vec![0u8; rows * 32];
    let t = best(5, || {
        parallel::chunks_mut(&mut out, 32 * 256, |i, o| {
            primitives::hash::hash_many(&img[i * 256 * 512..][..256 * 512], 512, o)
        })
    });
    println!("EF hash_many {rows} x 512 B (row_words={row_words}), all threads: {:.1} ms", t * 1e3);
}
