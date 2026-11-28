//! Turbo `cpu::prove` driver with per-stage timing capture, using EF's unmodified execution,
//! trace, layout, bus, and constraint modules read-only via `#[path]`.

use std::sync::Mutex;
use std::time::Instant;

use crate::constraints;
use crate::leaf::{self, Block, ColumnClaim, Coord};
use crate::pcs;
use crate::tables::{self, FillCtx, FlushBuilder, SEP_BYTECODE, SEP_MEM, SEP_STATE};
use crate::transcript::ProverState;
use crate::witness;
use leanvm_cpu_turbo::gkr_turbo::GkrBreakdown;
use primitives::field::{F64, F128, g_pow};
use verifier::layout::{BYTECODE_FINAL_COUNTERS, MEMORY_0, MEMORY_1, MEMORY_FINAL_COUNTERS, NUM_GLOBAL_COLUMNS};

#[path = "../../../../../../repos/leanVM/crates/experimental_prover/lean_vm_core/src/cpu/execute.rs"]
mod execute;
#[path = "../../../../../../repos/leanVM/crates/experimental_prover/lean_vm_core/src/cpu/hints.rs"]
pub mod hints;
#[path = "../../../../../../repos/leanVM/crates/experimental_prover/lean_vm_core/src/cpu/layout.rs"]
pub mod layout;
#[path = "../../../../../../repos/leanVM/crates/experimental_prover/lean_vm_core/src/cpu/segments.rs"]
mod segments;
#[path = "../../../../../../repos/leanVM/crates/experimental_prover/lean_vm_core/src/cpu/trace.rs"]
mod trace;

pub(crate) use execute::Cell;
pub use execute::{ExecError, Execution, Fault, Memory, execute};
use isa::Program;
pub use isa::{DerefMode, Op, OutCells, Stats};
pub use layout::*;
pub(crate) use trace::{Drow, Jrow, Krow, Rows, Srow, Trace, Xrow};
pub use verifier::Proof;

#[derive(Clone, Copy, Debug, Default)]
pub struct VmBreakdown {
    pub execute_ms: f64,
    pub build_witness_ms: f64,
    pub commit_ms: f64,
    pub bus_ms: f64,
    pub constraints_ms: f64,
    pub keccak_wit_ms: f64,
    pub keccak_gkr_ms: f64,
    pub keccak_bd: GkrBreakdown,
    pub pcs_open_ms: f64,
    pub total_ms: f64,
}

static LAST_BD: Mutex<VmBreakdown> = Mutex::new(VmBreakdown {
    execute_ms: 0.0,
    build_witness_ms: 0.0,
    commit_ms: 0.0,
    bus_ms: 0.0,
    constraints_ms: 0.0,
    keccak_wit_ms: 0.0,
    keccak_gkr_ms: 0.0,
    keccak_bd: GkrBreakdown {
        outputs_ms: 0.0,
        product_ms: 0.0,
        skip_ms: 0.0,
        tables_ms: 0.0,
        tail_ms: 0.0,
        local_ms: 0.0,
        openings_ms: 0.0,
    },
    pcs_open_ms: 0.0,
    total_ms: 0.0,
});

pub fn last_vm_breakdown() -> VmBreakdown {
    *LAST_BD.lock().unwrap()
}

fn announce_public(ps: &mut ProverState, log_mem: usize, rows: [usize; tables::N_TABLES], log_inv_rate: usize) {
    ps.add_scalar(F128::new(log_mem as u64, 0));
    for n in rows {
        ps.add_scalar(F128::new(n as u64, 0));
    }
    ps.add_scalar(F128::new(log_inv_rate as u64, 0));
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProveError {
    InvalidRate { log_inv_rate: usize },
    Execution(ExecError),
    UnconstrainedReads(Vec<u32>),
    WitnessOutOfRange { log_committed: usize },
}

impl std::fmt::Display for ProveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidRate { log_inv_rate } => write!(f, "log_inv_rate {log_inv_rate} is not supported"),
            Self::Execution(e) => write!(f, "{e}"),
            Self::UnconstrainedReads(cells) => write!(f, "unconstrained reads: {} cells", cells.len()),
            Self::WitnessOutOfRange { log_committed } => write!(f, "witness 2^{log_committed} out of range"),
        }
    }
}

impl std::error::Error for ProveError {}

type BlockOwners = [Vec<Option<(usize, usize)>>; 3];
type TableSpans = Vec<(usize, usize)>;

fn block_owners(log_bytecode: usize, sides: [usize; 3]) -> BlockOwners {
    let sch = schema();
    let src = block_kappa_sources(log_bytecode);
    let mut it = src
        .into_iter()
        .map(|(source, _)| source.checked_sub(2).map(|t| (t, sch.base[t])));
    sides.map(|n| it.by_ref().take(n).collect())
}

fn bus_wiring(program: &Program, l: &Layout) -> (BlockOwners, TableSpans) {
    let owners = block_owners(
        crate::log2_strict_usize(program.prog.len()),
        [l.push.len(), l.pull.len(), l.count.len()],
    );
    (owners, table_spans())
}

fn table_spans() -> TableSpans {
    let sch = schema();
    tables::tables()
        .iter()
        .enumerate()
        .map(|(t, tb)| (sch.base[t], tb.n_committed_columns()))
        .collect()
}

fn airs<'a>(
    taus: &[usize; tables::N_TABLES],
    bus: &leaf::BusProof,
    cols: &'a [&'a [F64]],
    spans: &[(usize, usize)],
    xi: F128,
) -> Vec<constraints::Air<'a>> {
    let base = xi_form_base();
    let pows = primitives::field::powers(xi, n_xi_powers());
    let offsets = constraints::xi_offsets(tables::tables().iter().map(|t| t.n_constraints()));
    tables::tables()
        .iter()
        .zip(taus.iter().zip(spans))
        .enumerate()
        .map(|(t, (&table, (&tau, &(start, n))))| {
            let identities = table.constraint(&pows[offsets[t]..][..table.n_constraints()]);
            let bus_forms = (0..verifier::N_BUS_TREES).map(|s| bus.forms[s][t].scaled(pows[base + s]));
            constraints::Air {
                tau,
                cols: &cols[start..start + n],
                form: leaf::BusForm::sum(bus_forms.chain([identities])),
            }
        })
        .collect()
}

pub fn xi_form_base() -> usize {
    tables::tables().iter().map(|t| t.n_constraints()).sum()
}

pub fn n_xi_powers() -> usize {
    xi_form_base() + verifier::N_BUS_TREES
}

fn keccak_output_claim(table_claims: &[constraints::Claims]) -> keccak_gkr::OutputClaim {
    let claims = &table_claims[verifier::layout::OP_KECCAK];
    keccak_gkr::OutputClaim {
        instance: claims.chi.clone(),
        lanes: std::array::from_fn(|l| claims.evals[tables::keccakt::V_OUT + l]),
    }
}

pub fn prove(
    program: &Program,
    witness: &[(String, Vec<Vec<F128>>)],
    public_input: [F128; 2],
    log_inv_rate: usize,
) -> Result<(Proof, Stats), ProveError> {
    if ::pcs::whir::validate_log_inv_rate(log_inv_rate).is_err() {
        return Err(ProveError::InvalidRate { log_inv_rate });
    }
    let t_total = Instant::now();
    let mut bd = VmBreakdown::default();

    let t = Instant::now();
    let (exec, keccak_blocks) = crate::keccak::while_executing(|step| {
        execute::execute_with(program, witness, public_input, step)
    });
    let exec = exec.map_err(ProveError::Execution)?;
    if !exec.unconstrained_reads.is_empty() {
        return Err(ProveError::UnconstrainedReads(exec.unconstrained_reads));
    }
    let layout = layout_of(
        crate::log2_strict_usize(program.prog.len()),
        crate::log2_strict_usize(exec.mem.len()),
        exec.trace.row_counts(),
        public_input,
    );
    if layout.shape.mu > pcs::MAX_STACKED_LOG {
        return Err(ProveError::WitnessOutOfRange {
            log_committed: layout.shape.mu,
        });
    }
    let cycles = exec.cycles;
    bd.execute_ms = t.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    let mut w = build(program, &exec, layout, keccak_blocks);
    let memory_used = exec.mem_used;
    drop(exec);
    let committed_size = w.committed_size();
    bd.build_witness_ms = t.elapsed().as_secs_f64() * 1e3;

    let mut ps = ProverState::new(
        verifier::Digest(program.bytecode().fiat_shamir_iv()).words(),
        verifier::Digest(public_input_bytes(&public_input)).words(),
    );

    announce_public(&mut ps, w.log_mem, w.layout.rows, log_inv_rate);
    let t = Instant::now();
    let committed = pcs::commit(&mut ps, &w.q, w.layout.shape, log_inv_rate);
    bd.commit_ms = t.elapsed().as_secs_f64() * 1e3;

    let (owners, spans) = bus_wiring(program, &w.layout);
    let (bus, table_claims) = {
        let l = &w.layout;
        let cols = w.columns();
        let t = Instant::now();
        let bus = leaf::prove_balance(
            &l.push,
            &l.pull,
            &l.count,
            &cols,
            program.stacked_bytecode(),
            &owners,
            &spans,
            &mut ps,
        );
        bd.bus_ms = t.elapsed().as_secs_f64() * 1e3;

        let t = Instant::now();
        ps.grind(fiat_shamir::grinding_bits(n_xi_powers() as u128 - 1));
        let xi = ps.sample();
        let table_claims = constraints::prove(&airs(&l.taus, &bus, &cols, &spans, xi), &bus.point, &mut ps);
        bd.constraints_ms = t.elapsed().as_secs_f64() * 1e3;
        (bus, table_claims)
    };
    drop(std::mem::take(&mut w.virt));
    let l = &w.layout;

    let r_pi = ps.sample();
    let mut slots = finish_claims(l, bus.claims, &table_claims, r_pi);
    let output = keccak_output_claim(&table_claims);

    let keccak_reduction = w.keccak_reduction;
    let witness::Placement { offset, n_vars } = w.layout.placements[QKECCAK];
    let q_keccak = &w.q[offset..][..1 << n_vars];
    let t = Instant::now();
    let (openings, k_wit_ms, k_bd) = keccak_reduction.prove(&mut ps, q_keccak, &output);
    let k_tot = t.elapsed().as_secs_f64() * 1e3;
    bd.keccak_wit_ms = k_wit_ms;
    bd.keccak_gkr_ms = k_tot - k_wit_ms;
    bd.keccak_bd = k_bd;

    let (ring, outputs) = openings.into_pcs_claims(offset);
    slots.extend(outputs);

    let t = Instant::now();
    pcs::open(&mut ps, committed, w.q, &slots, &ring);
    bd.pcs_open_ms = t.elapsed().as_secs_f64() * 1e3;
    bd.total_ms = t_total.elapsed().as_secs_f64() * 1e3;

    *LAST_BD.lock().unwrap() = bd;

    Ok((
        ps.into_proof(),
        Stats {
            cycles,
            table_heights: w.layout.rows,
            total_committed: committed_size,
            memory_used,
        },
    ))
}

fn finish_claims(
    l: &Layout,
    bus_claims: Vec<ColumnClaim>,
    table_claims: &[constraints::Claims],
    r_pi: F128,
) -> Vec<pcs::StackClaim> {
    let mut claims = bus_claims;
    let sch = schema();
    claims.reserve(sch.n - NUM_GLOBAL_COLUMNS);
    for (t, table) in tables::tables().iter().enumerate() {
        for c in 0..table.n_committed_columns() {
            let col = sch.base[t] + c;
            if let Some(KeccakLane::Output(_)) = keccak_value(col) {
                continue;
            }
            claims.push(ColumnClaim {
                col,
                point: table_claims[t].chi.clone(),
                value: table_claims[t].evals[c],
            });
        }
    }
    claims.extend(bind_pi_claim(r_pi, l));
    slot_claims(l, claims)
}

fn bind_pi_claim(r: F128, l: &Layout) -> [ColumnClaim; 2] {
    let [a, b] = l.pi;
    let limbs = [(a.c0, b.c0), (a.c1, b.c1)];
    let mut point = vec![F128::ZERO; l.placements[MEMORY_0].n_vars];
    point[0] = r;
    [MEMORY_0, MEMORY_1].map(|col| {
        let (x, y) = limbs[col - MEMORY_0];
        ColumnClaim {
            col,
            point: point.clone(),
            value: primitives::multilinear::interp_k(F64(x), F64(y), r),
        }
    })
}

pub fn to_scalar(value: &F128) -> verifier::E {
    verifier::E::new(value.c0, value.c1)
}

pub fn from_scalar(value: verifier::E) -> F128 {
    F128::new(value.c0, value.c1)
}

pub fn public_input_bytes(public_input: &[F128; 2]) -> [u8; 32] {
    verifier::Digest::from_halves(to_scalar(&public_input[0]), to_scalar(&public_input[1])).0
}

fn slot_claims(l: &Layout, claims: Vec<ColumnClaim>) -> Vec<pcs::StackClaim> {
    claims
        .into_iter()
        .map(|c| {
            if let Some(KeccakLane::Slot(slot)) = keccak_value(c.col) {
                return pcs::StackClaim::Point {
                    offset: l.placements[QKECCAK].offset + (slot << c.point.len()),
                    low_point: c.point,
                    value: c.value,
                };
            }
            pcs::StackClaim::Point {
                offset: l.placements[c.col].offset,
                low_point: c.point,
                value: c.value,
            }
        })
        .collect()
}
