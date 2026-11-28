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

/// Shared pool of pre-faulted 2 MiB THP slabs (`align == 8`, even `u64` capacity),
/// safely reused across sequential stages (`Commit` -> `Bus` -> `Keccak` -> `PCS Open`)
/// for any 8-byte-aligned `8 B` or `16 B` type (`u64`, `F64`, `F128`).
///
/// Eliminates `mmap`/`munmap`/THP page faults across stages AND keeps Peak RSS at
/// `max(stage)` instead of `sum(stage)`!
#[derive(Default)]
pub struct ThpU64Pool {
    slabs: Vec<Vec<MaybeUninit<u64>>>,
}

impl ThpU64Pool {
    /// Check out a pre-faulted THP buffer of `len` elements of `T` (`align == 8`, `size ∈ {8, 16}`).
    pub fn checkout<T>(&mut self, len: usize) -> Vec<MaybeUninit<T>> {
        let size = std::mem::size_of::<T>();
        let align = std::mem::align_of::<T>();
        assert!(align == 8 && (size == 8 || size == 16), "ThpU64Pool supports 8-byte-aligned 8B/16B types");
        let mult = size / 8;
        let need_u64 = len.saturating_mul(mult);
        if need_u64 * 8 < (2 << 20) {
            return uninit_huge_vec(len);
        }
        // Best-fit slab with capacity >= need_u64 (and capacity even so `cap_u64 / mult` is exact).
        let mut best: Option<(usize, usize)> = None;
        for (i, s) in self.slabs.iter().enumerate() {
            let cap = s.capacity();
            if cap >= need_u64 && cap % mult == 0 {
                if best.is_none_or(|(_, bcap)| cap < bcap) {
                    best = Some((i, cap));
                }
            }
        }
        let slab = if let Some((idx, _)) = best {
            self.slabs.swap_remove(idx)
        } else {
            // Allocate even u64 capacity so the slab can serve both 8B and 16B types later.
            uninit_huge_vec::<u64>(need_u64.next_multiple_of(2))
        };
        let mut slab = std::mem::ManuallyDrop::new(slab);
        let cap_t = slab.capacity() / mult;
        // SAFETY: `align_of::<T>() == 8 == align_of::<u64>()`, `cap_t * size_of::<T>() == slab.capacity() * 8`.
        unsafe { Vec::from_raw_parts(slab.as_mut_ptr().cast::<MaybeUninit<T>>(), len, cap_t) }
    }

    /// Check out an already-pooled THP slab with capacity `>= len` if one exists (does not allocate).
    pub fn try_checkout<T>(&mut self, len: usize) -> Option<Vec<MaybeUninit<T>>> {
        let size = std::mem::size_of::<T>();
        let align = std::mem::align_of::<T>();
        assert!(align == 8 && (size == 8 || size == 16));
        let mult = size / 8;
        let need_u64 = len.saturating_mul(mult);
        let mut best: Option<(usize, usize)> = None;
        for (i, s) in self.slabs.iter().enumerate() {
            let cap = s.capacity();
            if cap >= need_u64 && cap % mult == 0 {
                if best.is_none_or(|(_, bcap)| cap < bcap) {
                    best = Some((i, cap));
                }
            }
        }
        let (idx, _) = best?;
        let mut slab = std::mem::ManuallyDrop::new(self.slabs.swap_remove(idx));
        let cap_t = slab.capacity() / mult;
        Some(unsafe { Vec::from_raw_parts(slab.as_mut_ptr().cast::<MaybeUninit<T>>(), len, cap_t) })
    }

    /// Return an initialized `Vec<T>` (`align == 8`, `size ∈ {8, 16}`) to the pool if `>= 2 MiB`.
    pub fn checkin<T>(&mut self, v: Vec<T>) {
        self.checkin_uninit(into_uninit_vec(v));
    }

    /// Return an uninitialized `Vec<MaybeUninit<T>>` (`align == 8`, `size ∈ {8, 16}`) to the pool if `>= 2 MiB`.
    pub fn checkin_uninit<T>(&mut self, v: Vec<MaybeUninit<T>>) {
        let size = std::mem::size_of::<T>();
        let align = std::mem::align_of::<T>();
        assert!(align == 8 && (size == 8 || size == 16));
        let mult = size / 8;
        let cap_u64 = v.capacity().saturating_mul(mult);
        if cap_u64 * 8 < (2 << 20) || cap_u64 % 2 != 0 {
            return;
        }
        let mut v = std::mem::ManuallyDrop::new(v);
        // SAFETY: exact same byte capacity & alignment (`8`).
        let slab = unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast::<MaybeUninit<u64>>(), 0, cap_u64) };
        self.slabs.push(slab);
    }
}
