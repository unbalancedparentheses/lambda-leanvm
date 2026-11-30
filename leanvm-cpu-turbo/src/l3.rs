//! Last-level-cache-aware scheduling for passes that sweep the same data several times.
//!
//! The Keccak GKR reads each layer's witness blocks in three passes (Product, Skip, Tables), a checkpoint's blocks for
//! three layers in a row, and the Tail reads back the rows the Tables pass wrote. The pool hands tasks out in order to whichever worker asks first, so a block
//! is read by a core of either CCD each pass, and a 2-CCD part (one L3 per CCD, e.g. the Ryzen 9950X3D's 96 + 32 MiB)
//! re-reads it from DRAM every time.
//!
//! [`map_reduce_with_state`] instead gives every L3 domain a fixed share of the task range, sized by its L3, and a
//! worker claims from the share of the domain it runs on (front first), stealing from the back of the others' once its
//! own is empty. A pass whose task `t` of `n` touches the same data as another pass's task at the same fraction `t / n`
//! then finds that data in its own L3. Sums over the tasks are XORs, so which worker runs a task changes no result.
//!
//! With one L3 domain (or off Linux) it is the pool's own reduce.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// L3 domains: the domain of each logical CPU, and each domain's cumulative share of the tasks.
struct Domains {
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    of_cpu: Vec<u8>,
    /// `bounds[d]..bounds[d + 1]`, as fractions of `1 << 16`.
    bounds: Vec<u32>,
}

fn domains() -> Option<&'static Domains> {
    static D: OnceLock<Option<Domains>> = OnceLock::new();
    D.get_or_init(detect).as_ref()
}

#[cfg(target_os = "linux")]
fn detect() -> Option<Domains> {
    let cpu_list = |s: &str| -> Vec<usize> {
        let mut cpus = Vec::new();
        for part in s.trim().split(',').filter(|p| !p.is_empty()) {
            let (lo, hi) = part.split_once('-').unwrap_or((part, part));
            if let (Ok(a), Ok(b)) = (lo.parse::<usize>(), hi.parse::<usize>()) {
                cpus.extend(a..=b);
            }
        }
        cpus
    };
    let size_kib = |s: &str| -> Option<u64> {
        let s = s.trim();
        let (num, mul) = match s.strip_suffix('K') {
            Some(n) => (n, 1),
            None => match s.strip_suffix('M') {
                Some(n) => (n, 1024),
                None => (s, 1),
            },
        };
        num.parse::<u64>().ok().map(|n| n * mul)
    };
    let mut lists: Vec<(String, u64)> = Vec::new();
    let mut n_cpus = 0;
    for entry in std::fs::read_dir("/sys/devices/system/cpu").ok()?.flatten() {
        let name = entry.file_name();
        let Some(id) = name.to_str().and_then(|n| n.strip_prefix("cpu")).and_then(|n| n.parse::<usize>().ok()) else {
            continue;
        };
        n_cpus = n_cpus.max(id + 1);
        let dir = entry.path().join("cache/index3");
        let (Ok(list), Ok(size)) = (
            std::fs::read_to_string(dir.join("shared_cpu_list")),
            std::fs::read_to_string(dir.join("size")),
        ) else {
            continue;
        };
        let list = list.trim().to_owned();
        if !lists.iter().any(|(l, _)| *l == list) {
            lists.push((list, size_kib(&size)?));
        }
    }
    if lists.len() < 2 || lists.len() > 255 {
        return None;
    }
    lists.sort_by_key(|(l, _)| cpu_list(l).first().copied().unwrap_or(usize::MAX));
    let mut of_cpu = vec![0u8; n_cpus];
    for (d, (list, _)) in lists.iter().enumerate() {
        for cpu in cpu_list(list) {
            if cpu < n_cpus {
                of_cpu[cpu] = d as u8;
            }
        }
    }
    let total: u64 = lists.iter().map(|(_, s)| s).sum();
    let mut acc = 0u64;
    let mut bounds = vec![0u32];
    for (_, size) in &lists {
        acc += size;
        bounds.push(((acc << 16) / total) as u32);
    }
    Some(Domains { of_cpu, bounds })
}

#[cfg(not(target_os = "linux"))]
fn detect() -> Option<Domains> {
    None
}

#[inline]
fn current_domain(d: &Domains) -> usize {
    #[cfg(target_os = "linux")]
    {
        let cpu = unsafe { libc::sched_getcpu() };
        if cpu >= 0 {
            return d.of_cpu.get(cpu as usize).copied().unwrap_or(0) as usize;
        }
    }
    let _ = d;
    0
}

/// Passes started so far, for the direction of the next one.
static PASSES: AtomicU64 = AtomicU64::new(0);

/// A domain's remaining tasks `front..back`, packed as `front << 32 | back`.
struct Share(AtomicU64);

impl Share {
    fn front(&self) -> Option<usize> {
        let mut cur = self.0.load(Ordering::Relaxed);
        loop {
            let (front, back) = (cur >> 32, cur & 0xffff_ffff);
            if front >= back {
                return None;
            }
            match self.0.compare_exchange_weak(cur, cur + (1 << 32), Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return Some(front as usize),
                Err(now) => cur = now,
            }
        }
    }

    fn back(&self) -> Option<usize> {
        let mut cur = self.0.load(Ordering::Relaxed);
        loop {
            let (front, back) = (cur >> 32, cur & 0xffff_ffff);
            if front >= back {
                return None;
            }
            match self.0.compare_exchange_weak(cur, cur - 1, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return Some(back as usize - 1),
                Err(now) => cur = now,
            }
        }
    }
}

/// [`parallel::map_reduce_with_state`] with each task run preferably by a worker of the L3 domain that owns it (see
/// the module docs). `combine` must be associative and commutative, with `init_acc()` neutral.
pub fn map_reduce_with_state<S, A, IS, IA, F, C>(n_tasks: usize, init_state: IS, init_acc: IA, fold: F, combine: C) -> A
where
    S: Send,
    A: Send,
    IS: Fn() -> S + Sync,
    IA: Fn() -> A + Sync,
    F: Fn(&mut S, &mut A, usize) + Sync,
    C: Fn(A, A) -> A,
{
    let Some(d) = domains().filter(|_| n_tasks >= 2 * parallel::num_threads() && n_tasks < u32::MAX as usize) else {
        return parallel::map_reduce_with_state(n_tasks, init_state, init_acc, fold, combine);
    };
    let at = |b: u32| (n_tasks as u64 * u64::from(b)) >> 16;
    let shares: Vec<Share> = d
        .bounds
        .windows(2)
        .map(|w| Share(AtomicU64::new(at(w[0]) << 32 | at(w[1]))))
        .collect();
    // Consecutive passes walk their shares in opposite directions: a pass ends on the blocks the next one starts
    // with, so those are still in L3 instead of the ones it read first (long since evicted).
    let reverse = PASSES.fetch_add(1, Ordering::Relaxed) & 1 == 1;
    let claim = || {
        let own = current_domain(d).min(shares.len() - 1);
        let others = |k: usize| &shares[(own + k) % shares.len()];
        if reverse {
            shares[own].back().or_else(|| (1..shares.len()).find_map(|k| others(k).front()))
        } else {
            shares[own].front().or_else(|| (1..shares.len()).find_map(|k| others(k).back()))
        }
    };
    // More runners than workers: a worker that joins late still finds one, and an extra runner finds nothing left.
    parallel::map_reduce_with_state(
        4 * parallel::num_threads(),
        init_state,
        init_acc,
        |state, acc, _| {
            while let Some(task) = claim() {
                fold(state, acc, task);
            }
        },
        combine,
    )
}

