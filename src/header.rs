//! Packed 16-byte allocation header shared by `Gc<T>` and `ThinGc<H, T>`.

use crate::{
    collect::{
        self, BoxId, BoxVTable, current_epoch, mark_clean_local,
        mark_dirty_and_maybe_collect, sync_dying_upgrade,
    },
    sync::{AtomicU64, Ordering, fence, fetch_max_u64, yield_now},
};
use std::{process::abort, ptr::NonNull};

// Bit layout of `GcHeader::counts`:
//   bits  0..28 : strong   (28 bits, max ~268M; soft cap at 134M)
//   bits 28..50 : weak     (22 bits, max ~4.19M; soft cap at 2M; starts at 1 for strong > 0)
//   bits 50..60 : in_drop  (10 bits, max 1023 concurrent slow-path droppers on one box)
//   bit  60     : DFS_PIN
//   bit  61     : VALUE_DROPPED
//   bit  62     : DYING
//   bit  63     : ACYCLIC

pub(crate) const STRONG_BITS: u32 = 28;
pub(crate) const STRONG_MASK: u64 = (1u64 << STRONG_BITS) - 1;
pub(crate) const STRONG_ONE: u64 = 1;
pub(crate) const MAX_STRONG: u64 = 1u64 << (STRONG_BITS - 1);

pub(crate) const WEAK_SHIFT: u32 = 28;
pub(crate) const WEAK_BITS: u32 = 22;
pub(crate) const WEAK_MASK: u64 = ((1u64 << WEAK_BITS) - 1) << WEAK_SHIFT;
pub(crate) const WEAK_ONE: u64 = 1u64 << WEAK_SHIFT;
pub(crate) const MAX_WEAK: u64 = 1u64 << (WEAK_BITS - 1);

pub(crate) const IN_DROP_SHIFT: u32 = 50;
pub(crate) const IN_DROP_BITS: u32 = 10;
pub(crate) const IN_DROP_MASK: u64 = ((1u64 << IN_DROP_BITS) - 1) << IN_DROP_SHIFT;
pub(crate) const IN_DROP_ONE: u64 = 1u64 << IN_DROP_SHIFT;
pub(crate) const MAX_IN_DROP: u64 = (1u64 << IN_DROP_BITS) - 1;

pub(crate) const DFS_PIN: u64 = 1u64 << 60;
pub(crate) const VALUE_DROPPED: u64 = 1u64 << 61;
pub(crate) const DYING: u64 = 1u64 << 62;
pub(crate) const ACYCLIC: u64 = 1u64 << 63;

#[inline(always)]
pub(crate) const fn strong_of(counts: u64) -> u64 {
    counts & STRONG_MASK
}

#[inline(always)]
pub(crate) const fn weak_of(counts: u64) -> u64 {
    (counts & WEAK_MASK) >> WEAK_SHIFT
}

#[inline(always)]
pub(crate) const fn in_drop_of(counts: u64) -> u64 {
    (counts & IN_DROP_MASK) >> IN_DROP_SHIFT
}

#[repr(C)]
pub(crate) struct GcHeader {
    pub(crate) counts: AtomicU64,
    pub(crate) touched: AtomicU64,
}

const _: () = assert!(size_of::<GcHeader>() == 16);
const _: () = assert!(align_of::<GcHeader>() == 8);

impl GcHeader {
    #[inline]
    pub(crate) fn new(acyclic: bool) -> Self {
        let flags = if acyclic { ACYCLIC } else { 0 };
        Self {
            counts: AtomicU64::new(STRONG_ONE | WEAK_ONE | flags),
            touched: AtomicU64::new(current_epoch()),
        }
    }

    #[inline(always)]
    pub(crate) fn clone_strong(&self) {
        let prev = self.counts.fetch_add(STRONG_ONE, Ordering::Relaxed);
        if strong_of(prev) >= MAX_STRONG {
            abort();
        }
    }

    #[inline(always)]
    pub(crate) fn clone_weak(&self) {
        let prev = self.counts.fetch_add(WEAK_ONE, Ordering::Relaxed);
        if weak_of(prev) >= MAX_WEAK {
            abort();
        }
    }

    #[inline(always)]
    pub(crate) fn is_acyclic(&self) -> bool {
        (self.counts.load(Ordering::Relaxed) & ACYCLIC) != 0
    }

    #[inline(always)]
    pub(crate) fn strong_count(&self) -> usize {
        strong_of(self.counts.load(Ordering::Acquire)) as usize
    }

    /// Number of weak references beyond the collective strong-reference weak pin.
    #[inline(always)]
    pub(crate) fn weak_count(&self) -> usize {
        let c = self.counts.load(Ordering::Acquire);
        let w = weak_of(c);
        if strong_of(c) > 0 { w.saturating_sub(1) as usize } else { w as usize }
    }

    /// Upgrade a weak handle to a strong handle, coordinating with the collector's
    /// `DYING` bit so live rollbacks never produce false `None` and dead cycles
    /// cannot be resurrected.
    pub(crate) fn upgrade_weak(&self, may_cycle: bool) -> bool {
        loop {
            let cur = self.counts.load(Ordering::Acquire);
            let s = strong_of(cur);
            if s == 0 {
                return false;
            }
            if (cur & DYING) != 0 {
                if !sync_dying_upgrade(self) {
                    return false;
                }
                continue;
            }
            if s >= MAX_STRONG {
                abort();
            }
            if self
                .counts
                .compare_exchange_weak(
                    cur,
                    cur + STRONG_ONE,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                if may_cycle && (cur & ACYCLIC) == 0 {
                    fence(Ordering::SeqCst);
                    let e = current_epoch();
                    fetch_max_u64(&self.touched, e, Ordering::Release);
                }
                return true;
            }
        }
    }

    /// Attempt to claim unique mutable access (`strong == 1 && weak == 1 && !DFS_PIN &&
    /// in_drop == 0`), first removing any local dirty-buffer pin on this thread.
    /// Conservatively clears `ACYCLIC` before returning `true`.
    pub(crate) fn try_get_mut(&self, ptr: NonNull<GcHeader>, may_cycle: bool) -> bool {
        let cur = self.counts.load(Ordering::Acquire);
        if strong_of(cur) != 1 || (cur & DFS_PIN) != 0 || in_drop_of(cur) != 0 {
            return false;
        }
        if may_cycle && weak_of(cur) > 1 {
            mark_clean_local(BoxId(ptr));
        }
        let cur = self.counts.load(Ordering::Acquire);
        if strong_of(cur) != 1
            || weak_of(cur) != 1
            || (cur & (DFS_PIN | DYING)) != 0
            || in_drop_of(cur) != 0
        {
            return false;
        }
        // Unique owner: nobody else has a strong, weak, or collector pointer.
        if may_cycle && (cur & ACYCLIC) != 0 {
            self.counts.fetch_and(!ACYCLIC, Ordering::Relaxed);
        }
        true
    }

    /// Refresh the dynamic `ACYCLIC` bit when uniquely owned.
    pub(crate) fn set_acyclic_unique(&self, ptr: NonNull<GcHeader>, acyclic: bool) {
        if !self.try_get_mut(ptr, true) {
            return;
        }
        if acyclic {
            self.counts.fetch_or(ACYCLIC, Ordering::Relaxed);
        }
    }
}

/// Drop one strong handle to `ptr`.
///
/// # Safety
/// `ptr` must point to a live `GcHeader` matching `vtable`, and the caller must
/// transfer ownership of one strong reference.
#[inline]
pub(crate) unsafe fn drop_strong(
    ptr: NonNull<GcHeader>,
    vtable: &'static BoxVTable,
    may_cycle: bool,
) {
    let header = unsafe { ptr.as_ref() };

    if !may_cycle || header.is_acyclic() {
        let prev = header.counts.fetch_sub(STRONG_ONE, Ordering::Release);
        debug_assert!(strong_of(prev) >= 1);
        if strong_of(prev) == 1 {
            unsafe { drop_last_strong_acyclic(ptr, prev, vtable) };
        }
        return;
    }

    unsafe { drop_strong_cyclic(ptr, vtable) };
}

#[cold]
unsafe fn drop_last_strong_acyclic(
    ptr: NonNull<GcHeader>,
    prev: u64,
    vtable: &'static BoxVTable,
) {
    // Acyclic boxes are never visited by DFS, so `DFS_PIN` is never set.
    debug_assert!((prev & DFS_PIN) == 0);
    if weak_of(prev) == 1 {
        let _ = unsafe { ptr.as_ref() }.counts.load(Ordering::Acquire);
        unsafe {
            (vtable.drop_value)(ptr);
            (vtable.dealloc_box)(ptr);
        }
        return;
    }
    let header = unsafe { ptr.as_ref() };
    let _ = header.counts.load(Ordering::Acquire);
    header.counts.fetch_or(VALUE_DROPPED, Ordering::Relaxed);
    unsafe { (vtable.drop_value)(ptr) };
    unsafe { release_weak(ptr, vtable) };
}

unsafe fn drop_strong_cyclic(ptr: NonNull<GcHeader>, vtable: &'static BoxVTable) {
    let header = unsafe { ptr.as_ref() };
    let mut cur = header.counts.load(Ordering::Relaxed);
    loop {
        let s = strong_of(cur);
        debug_assert!(s >= 1);

        if s == 1 {
            // Fast uncontended teardown: no other strong, weak, DFS pin, or dropper.
            if weak_of(cur) == 1 && (cur & DFS_PIN) == 0 && in_drop_of(cur) == 0 {
                match header.counts.compare_exchange_weak(
                    cur,
                    (cur - STRONG_ONE - WEAK_ONE) | VALUE_DROPPED,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        unsafe {
                            (vtable.drop_value)(ptr);
                            (vtable.dealloc_box)(ptr);
                        }
                        return;
                    }
                    Err(next) => {
                        cur = next;
                        continue;
                    }
                }
            }

            if (cur & DFS_PIN) == 0 {
                // Claim VALUE_DROPPED while keeping the collective WEAK_ONE as a pin
                // until `drop_value` finishes.
                let next = (cur - STRONG_ONE) | VALUE_DROPPED;
                match header.counts.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        unsafe { (vtable.drop_value)(ptr) };
                        mark_clean_local(BoxId(ptr));
                        unsafe { release_weak(ptr, vtable) };
                        return;
                    }
                    Err(n) => {
                        cur = n;
                        continue;
                    }
                }
            } else {
                // Collector holds DFS_PIN (and its own WEAK_ONE, so weak >= 2).
                // Drop strong + collective weak; the collector will claim VALUE_DROPPED
                // and run `drop_value` when clearing DFS_PIN.
                let next = cur - STRONG_ONE - WEAK_ONE;
                match header.counts.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::Release,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => return,
                    Err(n) => {
                        cur = n;
                        continue;
                    }
                }
            }
        }

        // `s > 1`: potential cycle isolation.
        if in_drop_of(cur) == MAX_IN_DROP {
            yield_now();
            cur = header.counts.load(Ordering::Relaxed);
            continue;
        }
        if weak_of(cur) >= MAX_WEAK {
            abort();
        }

        // Atomically decrement strong, pin weak, and raise in_drop before any collector
        // can observe the lowered strong count.
        let next = cur - STRONG_ONE + WEAK_ONE + IN_DROP_ONE;
        match header.counts.compare_exchange_weak(
            cur,
            next,
            Ordering::Release,
            Ordering::Relaxed,
        ) {
            Ok(_) => {
                fence(Ordering::SeqCst);
                let e = current_epoch();
                fetch_max_u64(&header.touched, e, Ordering::Release);
                // Release IN_DROP_ONE while we still exclusively own WEAK_ONE so
                // transferring WEAK_ONE to the global queue cannot race with dealloc.
                header.counts.fetch_sub(IN_DROP_ONE, Ordering::Release);
                let transferred = collect::mark_dirty_with_weak(ptr, vtable);
                if !transferred {
                    unsafe { release_weak(ptr, vtable) };
                }
                mark_dirty_and_maybe_collect();
                return;
            }
            Err(n) => cur = n,
        }
    }
}

/// Release one weak pin (collective strong-zero pin, `WeakGc`, dirty buffer, or `ref_graph`).
///
/// # Safety
/// Caller must own one weak count increment on `ptr` matching `vtable`.
#[inline]
pub(crate) unsafe fn release_weak(ptr: NonNull<GcHeader>, vtable: &'static BoxVTable) {
    let header = unsafe { ptr.as_ref() };
    let prev = header.counts.fetch_sub(WEAK_ONE, Ordering::Release);
    debug_assert!(weak_of(prev) >= 1);
    if weak_of(prev) == 1 {
        let _ = header.counts.load(Ordering::Acquire);
        debug_assert_eq!(strong_of(prev), 0);
        debug_assert!((prev & DFS_PIN) == 0);
        unsafe { (vtable.dealloc_box)(ptr) };
    }
}
