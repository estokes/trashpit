//! Packed 16-byte allocation header shared by `Gc<T>` and `ThinGc<H, T>`.

use crate::{
    collect::{
        BoxId, BoxVTable, current_epoch, mark_clean_local, mark_dirty_and_maybe_collect,
        note_dead_dirty_shell, sync_dying_upgrade,
    },
    sync::{AtomicU64, Ordering, fetch_max_u64, yield_now},
};
use std::{process::abort, ptr::NonNull};

// Bit layout of `GcHeader::counts`:
//   bits  0..30 : strong   (30 bits, max ~1.07B; soft cap at 2^29 = 536,870,912)
//   bits 30..54 : weak     (24 bits, max ~16.7M; soft cap at 2^23 = 8,388,608; starts at 1 for strong > 0)
//   bits 54..59 : in_drop  (5 bits, max 31 concurrent slow-path droppers on one box)
//   bit  59     : DIRTY    (1 = queued in a dirty buffer or GLOBAL_QUEUE with 1 WEAK_ONE pin)
//   bit  60     : DFS_PIN
//   bit  61     : VALUE_DROPPED
//   bit  62     : DYING
//   bit  63     : ACYCLIC

pub(crate) const STRONG_BITS: u32 = 30;
pub(crate) const STRONG_MASK: u64 = (1u64 << STRONG_BITS) - 1;
pub(crate) const STRONG_ONE: u64 = 1;
pub(crate) const MAX_STRONG: u64 = 1u64 << (STRONG_BITS - 1);

pub(crate) const WEAK_SHIFT: u32 = 30;
pub(crate) const WEAK_BITS: u32 = 24;
pub(crate) const WEAK_MASK: u64 = ((1u64 << WEAK_BITS) - 1) << WEAK_SHIFT;
pub(crate) const WEAK_ONE: u64 = 1u64 << WEAK_SHIFT;
pub(crate) const MAX_WEAK: u64 = 1u64 << (WEAK_BITS - 1);

pub(crate) const IN_DROP_SHIFT: u32 = 54;
pub(crate) const IN_DROP_BITS: u32 = 5;
pub(crate) const IN_DROP_MASK: u64 = ((1u64 << IN_DROP_BITS) - 1) << IN_DROP_SHIFT;
pub(crate) const IN_DROP_ONE: u64 = 1u64 << IN_DROP_SHIFT;
pub(crate) const MAX_IN_DROP: u64 = (1u64 << IN_DROP_BITS) - 1;

pub(crate) const DIRTY: u64 = 1u64 << 59;
pub(crate) const DFS_PIN: u64 = 1u64 << 60;
pub(crate) const VALUE_DROPPED: u64 = 1u64 << 61;
pub(crate) const DYING: u64 = 1u64 << 62;
pub(crate) const ACYCLIC: u64 = 1u64 << 63;

const _: () = assert!(STRONG_BITS + WEAK_BITS + IN_DROP_BITS + 5 == 64);
const _: () = assert!(IN_DROP_SHIFT + IN_DROP_BITS == 59);
const _: () = assert!(
    (STRONG_MASK
        | WEAK_MASK
        | IN_DROP_MASK
        | DIRTY
        | DFS_PIN
        | VALUE_DROPPED
        | DYING
        | ACYCLIC)
        == u64::MAX
);
const _: () = assert!(
    (STRONG_MASK & WEAK_MASK) == 0
        && (WEAK_MASK & IN_DROP_MASK) == 0
        && (IN_DROP_MASK & DIRTY) == 0
);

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
    pub(crate) fn upgrade_weak(&self) -> bool {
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
                return true;
            }
        }
    }

    /// Verify unique ownership (`strong == 1 && weak == 1 && !DIRTY && !DFS_PIN &&
    /// !VALUE_DROPPED && !DYING && in_drop == 0`), first removing any local
    /// dirty-buffer pin on this thread.
    /// Returns the observed `counts` word without modifying `ACYCLIC`.
    #[inline]
    pub(crate) fn try_claim_unique(
        &self,
        ptr: NonNull<GcHeader>,
        may_cycle: bool,
    ) -> Option<u64> {
        const UNIQUE_MASK: u64 = !ACYCLIC;
        const UNIQUE_VAL: u64 = STRONG_ONE | WEAK_ONE;
        const DIRTY_LOCAL_VAL: u64 = STRONG_ONE | (2 * WEAK_ONE) | DIRTY;

        let cur = self.counts.load(Ordering::Acquire);
        if (cur & UNIQUE_MASK) == UNIQUE_VAL {
            return Some(cur);
        }
        if may_cycle && (cur & UNIQUE_MASK) == DIRTY_LOCAL_VAL {
            mark_clean_local(BoxId(ptr));
            let cur = self.counts.load(Ordering::Acquire);
            if (cur & UNIQUE_MASK) == UNIQUE_VAL {
                return Some(cur);
            }
        }
        None
    }

    /// Attempt to claim unique mutable access (`strong == 1 && weak == 1 && !DFS_PIN &&
    /// in_drop == 0`), first removing any local dirty-buffer pin on this thread.
    /// Conservatively clears `ACYCLIC` before returning `true`.
    #[inline]
    pub(crate) fn try_get_mut(&self, ptr: NonNull<GcHeader>, may_cycle: bool) -> bool {
        let Some(cur) = self.try_claim_unique(ptr, may_cycle) else {
            return false;
        };
        // Unique owner: nobody else has a strong, weak, or collector pointer.
        if may_cycle && (cur & ACYCLIC) != 0 {
            self.counts.store(cur & !ACYCLIC, Ordering::Release);
        }
        true
    }

    /// Update the dynamic `ACYCLIC` bit when uniqueness was already proven by
    /// `try_claim_unique`, issuing a store only when the bit changes.
    #[inline]
    pub(crate) fn update_acyclic_unique(&self, cur: u64, acyclic: bool) {
        let next = if acyclic { cur | ACYCLIC } else { cur & !ACYCLIC };
        if next != cur {
            self.counts.store(next, Ordering::Release);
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

struct DeallocOnDrop {
    ptr: NonNull<GcHeader>,
    vtable: &'static BoxVTable,
}

impl Drop for DeallocOnDrop {
    #[inline]
    fn drop(&mut self) {
        unsafe { (self.vtable.dealloc_box)(self.ptr) };
    }
}

struct ReleaseWeakOnDrop {
    ptr: NonNull<GcHeader>,
    vtable: &'static BoxVTable,
    was_dirty: bool,
}

impl Drop for ReleaseWeakOnDrop {
    #[inline]
    fn drop(&mut self) {
        unsafe { release_weak(self.ptr, self.vtable) };
        if self.was_dirty {
            note_dead_dirty_shell();
        }
    }
}

#[cold]
unsafe fn drop_last_strong_acyclic(
    ptr: NonNull<GcHeader>,
    prev: u64,
    vtable: &'static BoxVTable,
) {
    // Acyclic boxes are never visited by DFS, so `DFS_PIN` is never set.
    debug_assert!((prev & DFS_PIN) == 0);
    let _ = unsafe { ptr.as_ref() }.counts.load(Ordering::Acquire);
    if weak_of(prev) == 1 {
        let _guard = DeallocOnDrop { ptr, vtable };
        unsafe { (vtable.drop_value)(ptr) };
        return;
    }
    let _guard = ReleaseWeakOnDrop { ptr, vtable, was_dirty: false };
    unsafe { (vtable.drop_value)(ptr) };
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
                        let _guard = DeallocOnDrop { ptr, vtable };
                        unsafe { (vtable.drop_value)(ptr) };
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
                        let _guard = ReleaseWeakOnDrop {
                            ptr,
                            vtable,
                            was_dirty: (cur & DIRTY) != 0,
                        };
                        unsafe { (vtable.drop_value)(ptr) };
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

        // Atomically decrement strong, pin weak, raise in_drop, and claim DIRTY
        // if not already queued. The `Acquire` half is load-bearing: every write
        // to `counts` is an atomic RMW, or a `Release` store by a unique owner
        // that has just loaded it with `Acquire` (no collector holds the box
        // then), so this CAS synchronizes with any `pin_for_dfs` or
        // `try_set_dying` that precedes it on this box, and `current_epoch()`
        // below is then at least that collection's epoch.
        let already_dirty = (cur & DIRTY) != 0;
        let next = (cur - STRONG_ONE + WEAK_ONE + IN_DROP_ONE) | DIRTY;
        match header.counts.compare_exchange_weak(
            cur,
            next,
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            Ok(_) => {
                let e = current_epoch();
                fetch_max_u64(&header.touched, e, Ordering::Release);
                if already_dirty {
                    // Already queued with its own WEAK_ONE pin: drop our IN_DROP_ONE
                    // and temporary WEAK_ONE in one atomic operation.
                    let prev = header
                        .counts
                        .fetch_sub(IN_DROP_ONE + WEAK_ONE, Ordering::Release);
                    debug_assert!(weak_of(prev) >= 1);
                    if weak_of(prev) == 1 {
                        let _ = header.counts.load(Ordering::Acquire);
                        debug_assert_eq!(strong_of(prev), 0);
                        debug_assert!((prev & DFS_PIN) == 0);
                        unsafe { (vtable.dealloc_box)(ptr) };
                    }
                    return;
                }
                // Release IN_DROP_ONE while we still exclusively own WEAK_ONE so
                // transferring WEAK_ONE to the queue cannot race with dealloc.
                header.counts.fetch_sub(IN_DROP_ONE, Ordering::Release);
                mark_dirty_and_maybe_collect(ptr, vtable);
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
