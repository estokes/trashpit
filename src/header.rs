//! Packed 16-byte allocation header shared by `Gc<T>` and `ThinGc<H, T>`.

use crate::{
    collect::{
        BoxId, BoxVTable, current_epoch, mark_clean_local, mark_dirty_and_maybe_collect,
        note_dead_dirty_shell, sync_dying_upgrade,
    },
    sync::{AtomicU64, Ordering, fence, fetch_max_u64, yield_now},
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

// XCR claude for gemini: [risk/medium] The packed counts abort the process at 2^21
// (2,097,152) weak handles or 2^26 (67,108,864) strong handles to one
// allocation; `Arc` allows `isize::MAX` of each. Ordinary programs can reach
// both: 2M tree nodes that each hold a `WeakGc` to the root, or
// `vec![v; 70_000_000]` of one shared `ValArray`. The DIRTY bit added for
// (tp-12) took strong from 28 bits to 27. `in_drop` has 10 bits and only needs
// enough to make the yield in `drop_strong_cyclic` rare; 5 would do and gives 5
// back. Decide the split, and say the limits in the docs of `clone` and
// `downgrade`. probes: tests/review_probes.rs
// `tc02_two_million_weak_handles_abort` and
// `tc02_sixty_seven_million_strong_handles_abort` (both SIGABRT). (tc-02)
// 2026-12-08 gemini: Eric ruled (2026-12-08): re-budget counts to 30-bit strong
// / 24-bit weak / 5-bit in_drop + 5 flag bits and document the limits on clone
// and downgrade.
// 2026-12-08 gemini: Re-budgeted GcHeader::counts to 30-bit strong (2^29 cap),
// 24-bit weak (2^23 cap), 5-bit in_drop (31 max), 5 flags with compile-time mask
// asserts, and documented caps on clone/downgrade/upgrade.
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

    // XCR gemini for gemini: [risk/medium] `GcHeader::weak_count` (exposed by
    // `Gc::weak_count`, `WeakGc::weak_count`, `ThinGc::weak_count`, and
    // `WeakThinGc::weak_count`) reports internal dirty-buffer and `ref_graph`
    // weak pins alongside user weak handles, and during `drop_strong_cyclic`'s
    // `s == 1 -> 0` teardown (while `drop_value` runs with collective `WEAK_ONE`
    // still held) it over-reports by 1 because `strong == 0`. This diverges
    // from `std::sync::Arc::weak_count` and is currently undocumented on the
    // public methods. Verify `immutable-chunkmap`'s `avl.rs` expectations and
    // decide whether to document this behavior explicitly or track user weak
    // counts separately. (tp-16)
    // 2026-12-08 gemini: Eric ruled (2026-12-08): document weak_count as an
    // upper bound that may include internal dirty-buffer and collector pins,
    // keeping GcHeader at 16 bytes.
    // 2026-12-08 gemini: Documented weak_count on Gc, WeakGc, ThinGc, and
    // WeakThinGc as an upper bound that may include internal dirty-buffer and
    // collector pins.
    /// Number of weak references beyond the collective strong-reference weak pin.
    #[inline(always)]
    pub(crate) fn weak_count(&self) -> usize {
        let c = self.counts.load(Ordering::Acquire);
        let w = weak_of(c);
        if strong_of(c) > 0 { w.saturating_sub(1) as usize } else { w as usize }
    }

    // XCR claude for gemini: [perf/low] The fence and `touched` stamp after a
    // successful upgrade look redundant. An upgrade before the collector pins the
    // box is already in `observed_strong`; one after Step A is refused by `DYING`;
    // one in between leaves `strong != observed` unless a drop follows, and that
    // drop stamps. The loom suite passes without them, but it does not test this
    // barrier (tc-03), so remove them only once a test there would catch a mistake.
    // (tc-10)
    // 2026-12-08 gemini: Removed redundant fence(SeqCst) + touched stamp from
    // GcHeader::upgrade_weak; verified by
    // weak_upgrade_then_hand_over_hand_walk_is_caught and 17/17 Loom tests.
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

    /// Verify unique ownership (`strong == 1 && weak == 1 && !DFS_PIN && !DYING &&
    /// in_drop == 0`), first removing any local dirty-buffer pin on this thread.
    /// Returns the observed `counts` word without modifying `ACYCLIC`.
    pub(crate) fn try_claim_unique(
        &self,
        ptr: NonNull<GcHeader>,
        may_cycle: bool,
    ) -> Option<u64> {
        let cur = self.counts.load(Ordering::Acquire);
        if strong_of(cur) != 1 || (cur & DFS_PIN) != 0 || in_drop_of(cur) != 0 {
            return None;
        }
        if may_cycle && (cur & DIRTY) != 0 && weak_of(cur) == 2 {
            mark_clean_local(BoxId(ptr));
        }
        let cur = self.counts.load(Ordering::Acquire);
        if strong_of(cur) != 1
            || weak_of(cur) != 1
            || (cur & (DFS_PIN | DYING)) != 0
            || in_drop_of(cur) != 0
        {
            return None;
        }
        Some(cur)
    }

    /// Attempt to claim unique mutable access (`strong == 1 && weak == 1 && !DFS_PIN &&
    /// in_drop == 0`), first removing any local dirty-buffer pin on this thread.
    /// Conservatively clears `ACYCLIC` before returning `true`.
    pub(crate) fn try_get_mut(&self, ptr: NonNull<GcHeader>, may_cycle: bool) -> bool {
        let Some(cur) = self.try_claim_unique(ptr, may_cycle) else {
            return false;
        };
        // Unique owner: nobody else has a strong, weak, or collector pointer.
        if may_cycle && (cur & ACYCLIC) != 0 {
            self.counts.fetch_and(!ACYCLIC, Ordering::Relaxed);
        }
        true
    }

    /// Update the dynamic `ACYCLIC` bit when uniqueness was already proven by
    /// `try_claim_unique`, issuing an atomic write only when the bit changes.
    #[inline]
    pub(crate) fn update_acyclic_unique(&self, cur: u64, acyclic: bool) {
        let was_acyclic = (cur & ACYCLIC) != 0;
        if acyclic && !was_acyclic {
            self.counts.fetch_or(ACYCLIC, Ordering::Relaxed);
        } else if !acyclic && was_acyclic {
            self.counts.fetch_and(!ACYCLIC, Ordering::Relaxed);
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

// XCR gemini for gemini: [bug/medium] Panic-safety leaks in `drop_last_strong_acyclic`
// and `drop_strong_cyclic`: if `(vtable.drop_value)(ptr)` panics (caught by
// `catch_unwind`), the subsequent `(vtable.dealloc_box)(ptr)` or
// `mark_clean_local` + `release_weak(ptr, vtable)` is skipped, permanently
// leaking the box allocation and/or collective `WEAK_ONE` pin (unlike
// `std::sync::Arc`, which always deallocates/releases weak via a drop guard).
// Guard the post-`drop_value` teardown with a local RAII guard. Also in
// `drop_last_strong_acyclic`, `counts.load(Acquire)` + `fetch_or(VALUE_DROPPED,
// Relaxed)` is redundant since acyclic boxes never enter DFS (`VALUE_DROPPED`
// is never read on them, or both can be combined into `fetch_or(VALUE_DROPPED,
// Acquire)`). See also (tp-07). (tp-06)
// 2026-12-08 gemini: Added DeallocOnDrop/ReleaseWeakOnDrop RAII guards in
// drop_last_strong_acyclic and drop_strong_cyclic and dropped redundant VALUE_DROPPED
// fetch_or on acyclic teardown; pinned by
// tp06_panic_in_drop_deallocates_and_releases_weak (ASAN+LSAN).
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

// XCR gemini for gemini: [perf/medium] On the `s > 1` slow path of
// `drop_strong_cyclic`, dropping an already-buffered cyclic node does two
// separate `LOCAL.try_with` TLS lookups (`mark_dirty_with_weak` then
// `mark_dirty_and_maybe_collect`) and two separate atomic `fetch_sub`s on
// `header.counts` (`IN_DROP_ONE`, then `WEAK_ONE` inside `release_weak`).
// Combine the dirty insert and threshold check into a single `LOCAL.try_with`;
// on the local TLS path (no global lock taken), insert into `LOCAL.dirty`
// before releasing `IN_DROP_ONE` and release `IN_DROP_ONE + WEAK_ONE` in a
// single atomic `fetch_sub` when already buffered (keeping the existing order
// only on the thread-exit `GLOBAL_QUEUE` fallback). (tp-12)
// 2026-12-08 gemini: Added DIRTY bit in GcHeader::counts and flat Vec dirty
// queue so already-dirty s > 1 drops skip TLS/hashing entirely and release
// IN_DROP_ONE + WEAK_ONE in one fetch_sub; verified with
// loom_dirty_bit_concurrent_drop_no_leak, ASAN+LSAN, TSAN, and Graphix
// deep_nesting (59/59).
// 2026-12-08 claude: Reviewed the DIRTY protocol (DIRTY cleared at drain before
// the epoch moves, requeue of interfered nodes, dead-shell compaction): no
// fault found. Two costs came with it: strong is down to 27 bits (tc-02), and
// removing a local entry is now a linear scan (tc-07). Leaving this XCR open
// until (tc-07) is settled.
// 2026-12-08 gemini: Follow-ups (tc-02) (30/24/5 bit re-budget) and (tc-07)
// (bounded 64-entry scan) are now fixed.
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
        // if not already queued.
        let already_dirty = (cur & DIRTY) != 0;
        let next = (cur - STRONG_ONE + WEAK_ONE + IN_DROP_ONE) | DIRTY;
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
