//! `SPAN_PROF=1`: a minimal `tracing` subscriber that sums each span's entered wall time by name and fields
//! (`Fold round level=0 round=1`), printed by [`report`]. Profiling only; off by default.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

#[derive(Default)]
struct State {
    names: HashMap<u64, String>,
    entered: HashMap<(u64, std::thread::ThreadId), Instant>,
    totals: HashMap<String, (f64, u64)>,
    /// [`resume`]'s tag, which spans closed from then on are summed under ([`report_tagged`]); empty: not summed.
    tag: String,
    tagged: HashMap<(String, String), (f64, u64)>,
}

struct Prof {
    next: AtomicU64,
    state: Mutex<State>,
}

struct Fields(String);

impl Visit for Fields {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        let _ = write!(self.0, " {}={:?}", field.name(), value);
    }
}

impl Subscriber for Prof {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, span: &Attributes<'_>) -> Id {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let mut f = Fields(span.metadata().name().to_string());
        span.record(&mut f);
        self.state.lock().unwrap().names.insert(id, f.0);
        Id::from_u64(id)
    }
    fn record(&self, _: &Id, _: &Record<'_>) {}
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn event(&self, _: &Event<'_>) {}
    fn enter(&self, span: &Id) {
        self.state.lock().unwrap().entered.insert((span.into_u64(), std::thread::current().id()), Instant::now());
    }
    fn exit(&self, span: &Id) {
        let mut s = self.state.lock().unwrap();
        let id = span.into_u64();
        if let Some(t) = s.entered.remove(&(id, std::thread::current().id())) {
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let name = s.names.get(&id).cloned().unwrap_or_default();
            if !s.tag.is_empty() {
                let key = (s.tag.clone(), name.clone());
                let e = s.tagged.entry(key).or_default();
                e.0 += ms;
                e.1 += 1;
            }
            let e = s.totals.entry(name).or_default();
            e.0 += ms;
            e.1 += 1;
        }
    }
    fn try_close(&self, id: Id) -> bool {
        self.state.lock().unwrap().names.remove(&id.into_u64());
        true
    }
}

static PROF: std::sync::OnceLock<&'static Prof> = std::sync::OnceLock::new();

pub fn init() {
    if std::env::var("SPAN_PROF").ok().as_deref() != Some("1") {
        return;
    }
    let prof: &'static Prof = Box::leak(Box::new(Prof {
        next: AtomicU64::new(1),
        state: Mutex::default(),
    }));
    PROF.set(prof).ok();
    tracing::subscriber::set_global_default(StaticProf(prof)).expect("one global subscriber");
}

/// Drop the totals so far: the cold run's one-time work (the guest's compile, first page faults) is not a warm cost.
pub fn reset() {
    if let Some(prof) = PROF.get() {
        prof.state.lock().unwrap().totals.clear();
    }
}

/// Print and clear the totals, `divisor` runs averaged.
pub fn report(tag: &str, divisor: f64) {
    let Some(prof) = PROF.get() else { return };
    let mut s = prof.state.lock().unwrap();
    let mut rows: Vec<_> = s.totals.drain().collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, (ms, n)) in rows {
        println!("    [SPAN {tag}] {:>8.2} ms  x{:<4} {name}", ms / divisor, n as f64 / divisor);
    }
}

/// Sum the spans closed from now on under `tag` (empty: stop), for [`report_tagged`].
pub fn resume(tag: &str) {
    if let Some(prof) = PROF.get() {
        prof.state.lock().unwrap().tag = tag.to_string();
    }
}

/// Print and clear the tagged totals, `divisor` runs averaged, each span's tags side by side.
pub fn report_tagged(divisor: f64) {
    let Some(prof) = PROF.get() else { return };
    let mut s = prof.state.lock().unwrap();
    let mut rows: Vec<_> = s.tagged.drain().collect();
    rows.sort_by(|a, b| (&a.0.1, &a.0.0).cmp(&(&b.0.1, &b.0.0)));
    for ((tag, name), (ms, n)) in rows {
        println!("    [SPAN {tag}] {:>8.2} ms  x{:<4} {name}", ms / divisor, n as f64 / divisor);
    }
}

struct StaticProf(&'static Prof);

impl Subscriber for StaticProf {
    fn enabled(&self, m: &Metadata<'_>) -> bool {
        self.0.enabled(m)
    }
    fn new_span(&self, span: &Attributes<'_>) -> Id {
        self.0.new_span(span)
    }
    fn record(&self, s: &Id, r: &Record<'_>) {
        self.0.record(s, r)
    }
    fn record_follows_from(&self, a: &Id, b: &Id) {
        self.0.record_follows_from(a, b)
    }
    fn event(&self, e: &Event<'_>) {
        self.0.event(e)
    }
    fn enter(&self, s: &Id) {
        self.0.enter(s)
    }
    fn exit(&self, s: &Id) {
        self.0.exit(s)
    }
    fn try_close(&self, id: Id) -> bool {
        self.0.try_close(id)
    }
}

static PHASES: Mutex<Vec<[f64; 4]>> = Mutex::new(Vec::new());

/// `PHASES=1`: record one warm run's total, bus, PCS open and commit.
pub fn phases(total_ms: f64, b: &lean_vm_turbo::VmBreakdown) {
    if std::env::var("PHASES").ok().as_deref() == Some("1") {
        PHASES.lock().unwrap().push([total_ms, b.bus_ms, b.pcs_open_ms, b.commit_ms]);
    }
}

/// `PHASES=1`: record one warm run's total only (a prover without a phase breakdown).
pub fn total(total_ms: f64) {
    if std::env::var("PHASES").ok().as_deref() == Some("1") {
        PHASES.lock().unwrap().push([total_ms, 0.0, 0.0, 0.0]);
    }
}

/// Print the recorded runs' min and median per phase, skipping phases never recorded.
pub fn phases_report() {
    let runs = std::mem::take(&mut *PHASES.lock().unwrap());
    if runs.is_empty() {
        return;
    }
    let stat = |i: usize| {
        let mut v: Vec<f64> = runs.iter().map(|r| r[i]).collect();
        v.sort_by(f64::total_cmp);
        (v[0], v[v.len() / 2])
    };
    let order: Vec<String> = runs.iter().map(|r| format!("{:.0}", r[0])).collect();
    println!("    [PHASE]   runs: {} ms (in order)", order.join(" "));
    for (i, name) in ["total", "bus", "pcs_open", "commit"].iter().enumerate() {
        let (min, med) = stat(i);
        if med == 0.0 {
            continue;
        }
        println!("    [PHASE] {name:>8}: min={min:7.1} med={med:7.1} ms (n={})", runs.len());
    }
}
