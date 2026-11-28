//! Transparent Huge Page (THP) allocation helpers for large prover buffers.
//!
//! Linux defaults to `transparent_hugepage=madvise`, where `mmap`-backed allocations
//! above jemalloc's large threshold incur 4 KiB minor page faults on first touch
//! (~1.28M faults for a 5.24 GiB Keccak witness extent). Advising `MADV_HUGEPAGE`
//! upgrades those mappings to 2 MiB huge pages (512x fewer page faults and dTLB misses).

use std::mem::MaybeUninit;

/// Allocate an uninitialized `Vec<MaybeUninit<T>>` and advise `MADV_HUGEPAGE` on Linux
/// when the allocation is at least 2 MiB.
pub fn uninit_huge_vec<T>(len: usize) -> Vec<MaybeUninit<T>> {
    let mut v = Vec::with_capacity(len);
    #[cfg(target_os = "linux")]
    {
        let bytes = len.saturating_mul(std::mem::size_of::<T>());
        if bytes >= (2 << 20) {
            let ptr = v.as_mut_ptr() as usize;
            let page = 4096usize;
            let start = ptr & !(page - 1);
            let end = (ptr + bytes + page - 1) & !(page - 1);
            unsafe {
                libc::madvise(
                    start as *mut libc::c_void,
                    end - start,
                    libc::MADV_HUGEPAGE,
                );
            }
        }
    }
    // SAFETY: `MaybeUninit<T>` requires no initialization; capacity is at least `len`.
    unsafe {
        v.set_len(len);
    }
    v
}

/// Convert an initialized `Vec<MaybeUninit<T>>` into `Vec<T>` without copying.
///
/// # Safety
/// Every element of `v` must be initialized.
pub unsafe fn assume_init_vec<T>(v: Vec<MaybeUninit<T>>) -> Vec<T> {
    let mut v = std::mem::ManuallyDrop::new(v);
    unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast::<T>(), v.len(), v.capacity()) }
}

/// Convert an initialized `Vec<T>` back into `Vec<MaybeUninit<T>>` for zero-syscall buffer reuse.
pub fn into_uninit_vec<T>(v: Vec<T>) -> Vec<MaybeUninit<T>> {
    let mut v = std::mem::ManuallyDrop::new(v);
    unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast::<MaybeUninit<T>>(), v.len(), v.capacity()) }
}

/// Reuse `buf` if its capacity covers `len` (zero `mmap`/`munmap`/page-faults!), else allocate via THP.
pub fn take_or_alloc_huge<T>(slot: &mut Option<Vec<MaybeUninit<T>>>, len: usize) -> Vec<MaybeUninit<T>> {
    if let Some(mut v) = slot.take()
        && v.capacity() >= len
    {
        unsafe {
            v.set_len(len);
        }
        return v;
    }
    uninit_huge_vec(len)
}
