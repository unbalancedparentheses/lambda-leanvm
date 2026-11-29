use pcs::ntt::AdditiveNttF64;
use primitives::field::F64;
use std::time::Instant;
fn main() {
    for (log_d, words) in [(20usize, 32usize), (19, 32), (18, 32)] {
        let ntt = AdditiveNttF64::standard(log_d);
        let mut data: Vec<F64> = (0..(words << log_d)).map(|i| F64(i as u64 * 0x9E3779B97F4A7C15)).collect();
        for it in 0..4 {
            let t = Instant::now();
            ntt.encode_interleaved_in_place(&mut data, words, 1);
            if it > 0 { println!("log_d={log_d} words={words}: {:.2} ms", t.elapsed().as_secs_f64() * 1e3); }
        }
        let t = Instant::now();
        let v: Vec<F64> = vec![F64(0); words << log_d];
        let s: u64 = v.iter().step_by(2048).map(|x| x.0).sum();
        println!("  fresh alloc+touch {:.2} ms {s}", t.elapsed().as_secs_f64() * 1e3);
    }
}
