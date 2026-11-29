//! Keccak GKR profile: EF `Witness::prove` vs Turbo `prove_gkr_turbo` on one random batch, the
//! transcripts compared byte for byte, EF's sub-phases timed off its tracing spans.
//!
//! `N=261064 REPEAT=5 cargo run --release --example gkr_profile`

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Instant;

use keccak_gkr::{OutputClaim, Shape, Witness};
use leanvm_cpu_turbo::gkr_turbo::prove_gkr_turbo;
use leanvm_cpu_turbo::witness_turbo::TurboWitness;
use primitives::field::F64;
use primitives::test_rng::Rng;
use primitives::transcript::ProverState;

/// Accumulates the wall time of every span, by name, for spans entered on one thread at a time.
#[derive(Default)]
struct Timer {
    names: Mutex<Vec<&'static str>>,
    open: Mutex<HashMap<u64, Instant>>,
    total: Mutex<HashMap<&'static str, f64>>,
}

impl tracing::Subscriber for Timer {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        let mut names = self.names.lock().unwrap();
        names.push(span.metadata().name());
        tracing::span::Id::from_u64(names.len() as u64)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, _: &tracing::Event<'_>) {}
    fn enter(&self, span: &tracing::span::Id) {
        self.open.lock().unwrap().insert(span.into_u64(), Instant::now());
    }
    fn exit(&self, span: &tracing::span::Id) {
        if let Some(t) = self.open.lock().unwrap().remove(&span.into_u64()) {
            let name = self.names.lock().unwrap()[span.into_u64() as usize - 1];
            *self.total.lock().unwrap().entry(name).or_default() += t.elapsed().as_secs_f64() * 1e3;
        }
    }
}

fn main() {
    let n: usize = std::env::var("N").ok().and_then(|s| s.parse().ok()).unwrap_or(261_064);
    let repeat: usize = std::env::var("REPEAT").ok().and_then(|s| s.parse().ok()).unwrap_or(5);
    let skip_ef = std::env::var("SKIP_EF").is_ok();
    if let Some(t) = std::env::var("THREADS").ok().and_then(|s| s.parse().ok()) {
        parallel::set_num_threads(t);
    }
    let shape = Shape::new(n, 12);
    let mut rng = Rng::new(0x5EED ^ n as u64);
    let inputs: Vec<[u64; 25]> = (0..n).map(|_| std::array::from_fn(|_| rng.next_u64())).collect();
    let mut committed = vec![std::mem::MaybeUninit::<F64>::uninit(); 1 << shape.stack_log()];
    let witness = Witness::generate(shape, &inputs, &mut committed);
    let committed: Vec<F64> = committed.into_iter().map(|w| unsafe { w.assume_init() }).collect();
    let used = shape.slots() * shape.n();
    let turbo = TurboWitness::from_committed(shape, n, &committed[..used], 3);

    let transcript = || {
        let mut ps = ProverState::from_label(b"gkr-profile");
        let instance = ps.sample_vec(shape.n_log());
        let output = OutputClaim::of_inputs(shape, &inputs, instance);
        ps.add_scalars(&output.lanes);
        (ps, output)
    };

    let timer: &'static Timer = Box::leak(Box::default());
    tracing::subscriber::set_global_default(TimerRef(timer)).unwrap();

    let (mut ef_ms, mut tb_ms) = (Vec::new(), Vec::new());
    let mut breakdown = HashMap::new();
    for rep in 0..=repeat {
        let (mut ps_ef, output) = transcript();
        let ef = (!skip_ef).then(|| {
            timer.total.lock().unwrap().clear();
            let t = Instant::now();
            let o = witness.prove(&mut ps_ef, &committed, &output);
            if rep > 0 {
                ef_ms.push(t.elapsed().as_secs_f64() * 1e3);
            }
            breakdown = timer.total.lock().unwrap().clone();
            (o, ps_ef.into_proof().to_bytes())
        });
        let (mut ps_tb, output) = transcript();
        let t = Instant::now();
        let (o, bd) = prove_gkr_turbo(&turbo, &mut ps_tb, &committed[..used], &output);
        if rep > 0 {
            tb_ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let tb = ps_tb.into_proof().to_bytes();
        if let Some((eo, eb)) = ef {
            assert!(eo == o, "openings differ");
            let diffs = eb.iter().zip(&tb).filter(|(a, b)| a != b).count() + eb.len().abs_diff(tb.len());
            assert_eq!(diffs, 0, "{diffs} byte differences");
        }
        if rep == repeat {
            println!(
                "turbo breakdown: out={:.1} prod={:.1} skip={:.1} tbl={:.1} tail={:.1} loc={:.1} open={:.1}",
                bd.outputs_ms, bd.product_ms, bd.skip_ms, bd.tables_ms, bd.tail_ms, bd.local_ms, bd.openings_ms
            );
        }
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(0.0)
    };
    let mut names: Vec<_> = breakdown.into_iter().filter(|(k, _)| *k != "Layer").collect();
    names.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!("EF spans (last run): {names:.1?}");
    println!("n={n}: EF median {:.1} ms | Turbo median {:.1} ms (0 byte differences)", med(&mut ef_ms), med(&mut tb_ms));
}

struct TimerRef(&'static Timer);

impl tracing::Subscriber for TimerRef {
    fn enabled(&self, m: &tracing::Metadata<'_>) -> bool {
        self.0.enabled(m)
    }
    fn new_span(&self, s: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        self.0.new_span(s)
    }
    fn record(&self, a: &tracing::span::Id, b: &tracing::span::Record<'_>) {
        self.0.record(a, b)
    }
    fn record_follows_from(&self, a: &tracing::span::Id, b: &tracing::span::Id) {
        self.0.record_follows_from(a, b)
    }
    fn event(&self, e: &tracing::Event<'_>) {
        self.0.event(e)
    }
    fn enter(&self, s: &tracing::span::Id) {
        self.0.enter(s)
    }
    fn exit(&self, s: &tracing::span::Id) {
        self.0.exit(s)
    }
}
