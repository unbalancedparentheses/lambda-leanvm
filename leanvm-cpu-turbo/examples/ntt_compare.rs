//! EF's interleaved encode vs Turbo's, no Merkle tree: the WHIR shapes, codewords compared.
#[global_allocator]
static GLOBAL: allocator::Jemalloc = allocator::Jemalloc;

#[cfg(any(turbo_avx512, turbo_neon))]
fn best(mut f: impl FnMut()) -> f64 {
    use std::time::Instant;
    (0..6)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e3
        })
        .skip(1)
        .fold(f64::MAX, f64::min)
}

#[cfg(any(turbo_avx512, turbo_neon))]
fn main() {
    use pcs::ntt::AdditiveNttF64;
    use primitives::field::F64;

    parallel::init();
    for (log_msg, words, rate) in [(17usize, 32usize, 4usize), (16, 32, 4), (20, 48, 2)] {
        let log_d = log_msg + rate;
        let ntt = AdditiveNttF64::standard(log_d);
        let msg: Vec<F64> = (0..words << log_msg)
            .map(|i| F64((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 7))
            .collect();
        let mut data = vec![F64::ZERO; words << log_d];
        let ef = best(|| {
            data[..msg.len()].copy_from_slice(&msg);
            ntt.encode_interleaved_in_place(&mut data, words, rate);
        });
        let mut got = None;
        let tu = best(|| {
            got = Some(leanvm_cpu_turbo::ntt_turbo::encode_interleaved_reusing(
                &ntt,
                &msg,
                words,
                rate,
                &|_, _| {},
                &mut None,
            ));
        });
        let rows = leanvm_cpu_turbo::ntt_turbo::codeword_rows(
            &ntt,
            got.as_ref().unwrap(),
            &msg,
            &[0, 1, 12345, (1 << log_d) - 1],
        );
        let want: Vec<F64> = [0usize, 1, 12345, (1 << log_d) - 1]
            .iter()
            .flat_map(|&r| data[r * words..][..words].to_vec())
            .collect();
        assert!(rows == want, "codewords differ");
        println!(
            "log_d={log_d} words={words} rate=1/{}: EF {ef:.1} ms | Turbo {tu:.1} ms ({:.2}x)",
            1 << rate,
            ef / tu
        );
    }
}

#[cfg(not(any(turbo_avx512, turbo_neon)))]
fn main() {
    eprintln!("ntt_compare requires turbo_avx512 or turbo_neon (skipped on portable x86-64-v3)");
}
