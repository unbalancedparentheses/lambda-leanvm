//! Persistent reusable THP workspace for steady-state `lean_vm_turbo` proving (zero `mmap`/`munmap` on
//! the long-lived witness stack, Keccak checkpoint extent, and PCS codeword/pair buffers!).

use std::mem::MaybeUninit;
use std::sync::{Mutex, MutexGuard};

use leanvm_cpu_turbo::gkr_turbo::Scratch;
use leanvm_cpu_turbo::pcs_turbo::PcsWorkspace;

#[derive(Default)]
pub struct VmWorkspace {
    pub keccak_extent: Option<Vec<MaybeUninit<u64>>>,
    pub keccak_scratch: Option<(usize, Scratch)>,
    pub pcs: PcsWorkspace,
}

static WS: Mutex<Option<VmWorkspace>> = Mutex::new(None);

pub fn lock_workspace() -> MutexGuard<'static, Option<VmWorkspace>> {
    WS.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn with_workspace<R>(f: impl FnOnce(&mut VmWorkspace) -> R) -> R {
    let mut guard = lock_workspace();
    let ws = guard.get_or_insert_with(VmWorkspace::default);
    f(ws)
}
