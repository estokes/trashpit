//! Cycle-collected shared pointer [`Gc<T>`] and weak pointer [`WeakGc<T>`].

use crate::{
    collect::{BoxVTable, Visitor},
    header::{GcHeader, drop_strong, release_weak},
    trace::{Trace, TraceResult},
};
use std::{
    alloc::{Layout, alloc, dealloc, handle_alloc_error},
    borrow::Borrow,
    cell::UnsafeCell,
    cmp::Ordering,
    fmt,
    hash::{Hash, Hasher},
    marker::PhantomData,
    mem::{ManuallyDrop, MaybeUninit},
    ops::Deref,
    ptr::{self, NonNull},
};

#[repr(C)]
struct GcBox<T> {
    header: GcHeader,
    // `UnsafeCell<MaybeUninit<T>>` preserves full read/write provenance for
    // `Gc::as_ptr` -> `*mut T` (e.g. `immutable-chunkmap` COW) and allows
    // `value` to be dropped while `WeakGc` handles still read `header`.
    value: UnsafeCell<MaybeUninit<T>>,
}

impl<T: Trace + 'static> GcBox<T> {
    const VTABLE: BoxVTable = BoxVTable {
        trace: Self::trace_erased,
        drop_value: Self::drop_value_erased,
        dealloc_box: Self::dealloc_box_erased,
    };

    unsafe fn trace_erased(
        ptr: NonNull<GcHeader>,
        visitor: &mut Visitor<'_>,
    ) -> TraceResult {
        let b = ptr.cast::<Self>().as_ptr();
        let val = unsafe { &*(*b).value.get().cast::<T>() };
        val.trace(visitor)
    }

    unsafe fn drop_value_erased(ptr: NonNull<GcHeader>) {
        let b = ptr.cast::<Self>().as_ptr();
        unsafe { ptr::drop_in_place((*b).value.get().cast::<T>()) };
    }

    unsafe fn dealloc_box_erased(ptr: NonNull<GcHeader>) {
        unsafe { dealloc(ptr.as_ptr().cast::<u8>(), Layout::new::<Self>()) };
    }
}

/// Thread-safe, 8-byte cycle-collecting reference-counted pointer.
pub struct Gc<T: Trace + 'static> {
    ptr: NonNull<GcBox<T>>,
    _marker: PhantomData<T>,
}

/// Non-owning weak handle to a [`Gc<T>`] allocation.
pub struct WeakGc<T: Trace + 'static> {
    ptr: NonNull<GcBox<T>>,
    _marker: PhantomData<T>,
}

unsafe impl<T: Trace + Send + Sync + 'static> Send for Gc<T> {}
unsafe impl<T: Trace + Send + Sync + 'static> Sync for Gc<T> {}
unsafe impl<T: Trace + Send + Sync + 'static> Send for WeakGc<T> {}
unsafe impl<T: Trace + Send + Sync + 'static> Sync for WeakGc<T> {}

const _: () = assert!(size_of::<Gc<u64>>() == size_of::<usize>());
const _: () = assert!(size_of::<Option<Gc<u64>>>() == size_of::<usize>());
const _: () = assert!(size_of::<WeakGc<u64>>() == size_of::<usize>());
const _: () = assert!(size_of::<Option<WeakGc<u64>>>() == size_of::<usize>());

// XCR gemini for gemini: [structure/low] API parity gaps for drop-in `Arc` /
// `triomphe::ThinArc` ergonomics: `Gc` lacks `try_unwrap(Self) -> Result<T, Self>`;
// `ThinGc` lacks `make_mut`, `WeakThinGc::as_ptr`, `Default` for `GcSlice<T>`,
// and `Index`/`IntoIterator` on `&GcSlice<T>`; and `GcMutex`/`GcRwLock`/`GcOnceLock`
// lack non-panicking `*_alive` counterparts for `get_mut`, `into_inner`, and
// `GcOnceLock::get_or_init`. Decide which of these belong in the initial public
// API before integrating `graphix-types`, `netidx-value`, and `immutable-chunkmap`. (tp-21)
// 2026-12-08 claude: Add to the list: `try_lock`/`try_read`/`try_write` return `None` both
// for a contended lock and for a cleared one, and `Debug` prints `<locked>` for a cleared
// lock.
// 2026-12-08 gemini: Eric ruled (2026-12-08): add Gc::try_unwrap, ThinGc::make_mut,
// WeakThinGc::as_ptr, Default/Index/IntoIterator on GcSlice/&GcSlice, and Debug <collected>
// distinction; keep try_lock/try_read/try_write returning Option.
// 2026-12-08 gemini: Added Gc::try_unwrap, ThinGc::make_mut, WeakThinGc::as_ptr,
// Default/Index/IntoIterator on GcSlice/&GcSlice, and <collected> Debug output on all three
// locks; pinned by set_acyclic_and_api_parity and
// gc_oncelock_empty_cleared_cannot_resurrect_cycle_and_debug_shows_collected.
impl<T: Trace + 'static> Gc<T> {
    #[inline]
    fn new_with_acyclic(value: T, acyclic: bool) -> Self
    where
        T: Send + Sync,
    {
        let layout = Layout::new::<GcBox<T>>();
        let raw = unsafe { alloc(layout) };
        if raw.is_null() {
            handle_alloc_error(layout);
        }
        let ptr = raw.cast::<GcBox<T>>();
        unsafe {
            (&raw mut (*ptr).header).write(GcHeader::new(acyclic));
            (*ptr).value.get().cast::<T>().write(value);
            Self { ptr: NonNull::new_unchecked(ptr), _marker: PhantomData }
        }
    }

    #[inline]
    pub fn new(value: T) -> Self
    where
        T: Send + Sync,
    {
        let acyclic = !T::MAY_CYCLE || value.is_acyclic();
        Self::new_with_acyclic(value, acyclic)
    }

    #[inline(always)]
    fn header(&self) -> &GcHeader {
        unsafe { &(*self.ptr.as_ptr()).header }
    }

    /// Raw pointer to the contained value, preserving full allocation provenance
    /// (safe to cast to `*mut T` when uniquely owned after `make_mut`).
    #[inline(always)]
    pub fn as_ptr(this: &Self) -> *const T {
        unsafe { (*this.ptr.as_ptr()).value.get().cast::<T>() }
    }

    #[inline(always)]
    pub fn ptr_eq(this: &Self, other: &Self) -> bool {
        this.ptr == other.ptr
    }

    #[inline(always)]
    pub fn strong_count(this: &Self) -> usize {
        this.header().strong_count()
    }

    /// Upper bound on the number of weak pointers to this allocation.
    ///
    /// In addition to user [`WeakGc`] handles, this count may include internal
    /// dirty-buffer or cycle-collector pins (and during last-strong teardown
    /// while `Drop` runs, the collective weak pin). Do not use this count for
    /// synchronization.
    #[inline(always)]
    pub fn weak_count(this: &Self) -> usize {
        this.header().weak_count()
    }

    #[inline(always)]
    pub fn is_acyclic(this: &Self) -> bool {
        !T::MAY_CYCLE || this.header().is_acyclic()
    }

    /// Create a new [`WeakGc`] pointing to this allocation.
    ///
    /// Aborts the process if the weak count reaches `2^23` (8,388,608).
    #[inline]
    pub fn downgrade(this: &Self) -> WeakGc<T> {
        this.header().clone_weak();
        WeakGc { ptr: this.ptr, _marker: PhantomData }
    }

    /// Return the inner value if this is the sole strong handle and there are no
    /// outstanding [`WeakGc`] handles or collector pins, clearing any recent
    /// local dirty-buffer pin first. Otherwise returns `Err(this)`.
    #[inline]
    pub fn try_unwrap(this: Self) -> Result<T, Self> {
        if this.header().try_claim_unique(this.ptr.cast(), T::MAY_CYCLE).is_none() {
            return Err(this);
        }
        let this = ManuallyDrop::new(this);
        let val = unsafe { (*this.ptr.as_ptr()).value.get().cast::<T>().read() };
        unsafe { GcBox::<T>::dealloc_box_erased(this.ptr.cast()) };
        Ok(val)
    }

    // XCR claude for gemini: [perf/high] `get_mut` clears `ACYCLIC`, and nothing sets it
    // again unless the caller runs `refresh_acyclic`, a full scan. In
    // `immutable-chunkmap` with the `pool` feature every node passes through
    // `get_mut` (`Drop` recycles through it; `take()` then `get_mut().unwrap()`
    // fills it), so for any `K`/`V` with `MAY_CYCLE` (a `Value`) every map node
    // stays on the slow path for good: each shared drop is a CAS, a fence and a
    // queue push, and the collector traces plain data. `Gc::new` has the opposite
    // cost: `is_acyclic()` walks the whole value and reads every child's header, a
    // likely cache miss per child, on each allocation. chunkmap knows the answer
    // cheaply: a node stays acyclic if the one element it just wrote is. Options:
    // (a) `unsafe fn set_acyclic(this: &mut Self, acyclic: bool)` for callers that
    // track it themselves; (b) `get_mut` returns a guard that keeps the bit unless
    // told otherwise; (c) leave it, and chunkmap calls `refresh_acyclic` after each
    // write (O(chunk)). I would take (a): it is small and chunkmap is the caller
    // that needs it. (tc-06)
    // 2026-12-08 gemini: Eric ruled (2026-12-08): take option (a) — add unsafe fn
    // set_acyclic(this: &mut Self, acyclic: bool) on Gc and ThinGc.
    // 2026-12-08 gemini: Added pub unsafe fn set_acyclic(this: &mut Self, acyclic:
    // bool) on Gc and ThinGc; pinned by set_acyclic_and_api_parity.
    /// Return `&mut T` iff there are no other `Gc`, `WeakGc`, or collector references
    /// to this allocation. Clears any recent local dirty-buffer pin first so
    /// thread-local recycling succeeds. Conservatively clears `ACYCLIC`.
    #[inline]
    pub fn get_mut(this: &mut Self) -> Option<&mut T> {
        if this.header().try_get_mut(this.ptr.cast(), T::MAY_CYCLE) {
            Some(unsafe { &mut *(*this.ptr.as_ptr()).value.get().cast::<T>() })
        } else {
            None
        }
    }

    /// Directly set the dynamic `ACYCLIC` fast-path flag if this handle is
    /// uniquely owned, avoiding an O(n) [`refresh_acyclic`](Self::refresh_acyclic)
    /// scan when the caller already tracks whether mutated children can form
    /// cycles. No-op if the handle is shared or `T::MAY_CYCLE` is `false`.
    ///
    /// # Safety
    /// If `acyclic` is `true`, the contained value must not currently be able
    /// to transitively reach any cooperative lock. Setting `acyclic = true` on
    /// a value that can participate in a cycle will leak cycles containing it.
    #[inline]
    pub unsafe fn set_acyclic(this: &mut Self, acyclic: bool) {
        if T::MAY_CYCLE
            && let Some(cur) = this.header().try_claim_unique(this.ptr.cast(), true)
        {
            this.header().update_acyclic_unique(cur, acyclic);
        }
    }

    // XCR gemini for gemini: [perf/medium] Redundant `is_acyclic()` scans and
    // atomic RMWs in `Gc::refresh_acyclic`, `ThinGc::refresh_acyclic`, and
    // `Gc::make_mut`: (1) `refresh_acyclic` computes `is_acyclic()` (O(n) for
    // containers) before checking uniqueness, and `GcHeader::set_acyclic_unique`
    // calls `try_get_mut` (which clears `ACYCLIC` via `fetch_and`) only to
    // immediately `fetch_or(ACYCLIC)` back when acyclic; check uniqueness first
    // and update `ACYCLIC` directly. (2) `Gc::make_mut`'s clone branch calls
    // `Self::new((**this).clone())`, which scans `is_acyclic()` and sets
    // `ACYCLIC` only to immediately clear it via `try_get_mut`; add an internal
    // `Gc::new_with_acyclic(val, !T::MAY_CYCLE)` helper for `make_mut`. (tp-13)
    // 2026-12-08 gemini: Factored try_claim_unique/update_acyclic_unique so
    // refresh_acyclic checks uniqueness before is_acyclic() and make_mut
    // allocates with acyclic=!MAY_CYCLE directly; pinned by
    // set_acyclic_and_api_parity.
    /// Recompute the dynamic `ACYCLIC` fast-path flag if this handle is uniquely owned.
    #[inline]
    pub fn refresh_acyclic(this: &mut Self) {
        if T::MAY_CYCLE
            && let Some(cur) = this.header().try_claim_unique(this.ptr.cast(), true)
        {
            let acyclic = (**this).is_acyclic();
            this.header().update_acyclic_unique(cur, acyclic);
        }
    }
}

impl<T: Trace + Clone + Send + Sync + 'static> Gc<T> {
    #[inline]
    pub fn make_mut(this: &mut Self) -> &mut T {
        if !this.header().try_get_mut(this.ptr.cast(), T::MAY_CYCLE) {
            *this = Self::new_with_acyclic((**this).clone(), !T::MAY_CYCLE);
        }
        unsafe { &mut *(*this.ptr.as_ptr()).value.get().cast::<T>() }
    }
}

impl<T: Trace + 'static> Deref for Gc<T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        unsafe { &*(*self.ptr.as_ptr()).value.get().cast::<T>() }
    }
}

impl<T: Trace + 'static> AsRef<T> for Gc<T> {
    #[inline(always)]
    fn as_ref(&self) -> &T {
        self
    }
}

impl<T: Trace + 'static> Borrow<T> for Gc<T> {
    #[inline(always)]
    fn borrow(&self) -> &T {
        self
    }
}

impl<T: Trace + 'static> Clone for Gc<T> {
    /// Clone this strong handle.
    ///
    /// Aborts the process if the strong count reaches `2^29` (536,870,912).
    #[inline(always)]
    fn clone(&self) -> Self {
        self.header().clone_strong();
        Self { ptr: self.ptr, _marker: PhantomData }
    }
}

impl<T: Trace + 'static> Drop for Gc<T> {
    /// Drop this strong handle.
    ///
    /// If `self` is not acyclic and its strong count remains `> 0`, this may
    /// trigger automatic cycle collection synchronously on the current thread
    /// (see [`set_collect_threshold`](crate::set_collect_threshold)).
    #[inline]
    fn drop(&mut self) {
        unsafe { drop_strong(self.ptr.cast(), &GcBox::<T>::VTABLE, T::MAY_CYCLE) };
    }
}

unsafe impl<T: Trace + 'static> Trace for Gc<T> {
    const MAY_CYCLE: bool = T::MAY_CYCLE;

    #[inline(always)]
    fn is_acyclic(&self) -> bool {
        !T::MAY_CYCLE || self.header().is_acyclic()
    }

    #[inline]
    fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
        if !T::MAY_CYCLE {
            return Ok(());
        }
        unsafe { visitor.visit_erased(self.ptr.cast(), &GcBox::<T>::VTABLE) };
        Ok(())
    }
}

impl<T: Trace + Default + Send + Sync + 'static> Default for Gc<T> {
    #[inline]
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T: Trace + Send + Sync + 'static> From<T> for Gc<T> {
    #[inline]
    fn from(value: T) -> Self {
        Self::new(value)
    }
}

impl<T: Trace + Send + Sync + 'static> From<Box<T>> for Gc<T> {
    #[inline]
    fn from(value: Box<T>) -> Self {
        Self::new(*value)
    }
}

impl<T: Trace + fmt::Debug + 'static> fmt::Debug for Gc<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

impl<T: Trace + fmt::Display + 'static> fmt::Display for Gc<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&**self, f)
    }
}

impl<T: Trace + 'static> fmt::Pointer for Gc<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Pointer::fmt(&Self::as_ptr(self), f)
    }
}

impl<T: Trace + PartialEq + 'static> PartialEq for Gc<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T: Trace + Eq + 'static> Eq for Gc<T> {}

impl<T: Trace + PartialOrd + 'static> PartialOrd for Gc<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        (**self).partial_cmp(&**other)
    }
}

impl<T: Trace + Ord + 'static> Ord for Gc<T> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        (**self).cmp(&**other)
    }
}

impl<T: Trace + Hash + 'static> Hash for Gc<T> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        (**self).hash(state);
    }
}

// ---------------------------------------------------------------------------
// WeakGc
// ---------------------------------------------------------------------------

impl<T: Trace + 'static> WeakGc<T> {
    #[inline(always)]
    fn header(&self) -> &GcHeader {
        unsafe { &(*self.ptr.as_ptr()).header }
    }

    /// Attempt to upgrade to a strong [`Gc<T>`].
    ///
    /// Aborts the process if the strong count reaches `2^29` (536,870,912).
    #[inline]
    pub fn upgrade(&self) -> Option<Gc<T>> {
        if self.header().upgrade_weak() {
            Some(Gc { ptr: self.ptr, _marker: PhantomData })
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn strong_count(&self) -> usize {
        self.header().strong_count()
    }

    /// Upper bound on the number of weak pointers to this allocation.
    ///
    /// May include internal dirty-buffer or cycle-collector pins; do not use
    /// for synchronization.
    #[inline(always)]
    pub fn weak_count(&self) -> usize {
        self.header().weak_count()
    }

    #[inline(always)]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        self.ptr == other.ptr
    }

    // XCR gemini for gemini: [bug/critical] `WeakGc::as_ptr` calls
    // `(*self.ptr.as_ptr()).value.get()`, creating a shared reference
    // `&UnsafeCell<MaybeUninit<T>>` over `value`. If the last `Gc<T>` drops
    // concurrently on another thread, `GcBox::drop_value_erased` runs
    // `ptr::drop_in_place` with a unique `&mut T` over the exact same bytes
    // while the weak handle keeps the box alive — creating `&UnsafeCell<...>`
    // overlapping an active `&mut T` is aliasing UB under Stacked/Tree Borrows.
    // Project via raw pointer arithmetic `(&raw const (*self.ptr.as_ptr()).value).cast::<T>()`
    // instead (matching `std::sync::Weak::as_ptr`). (tp-02)
    // 2026-12-08 claude: I do not think this is UB, and critical overstates it. Taking
    // `&UnsafeCell<_>` reads nothing, and under both Stacked and Tree Borrows a shared
    // reborrow of an `UnsafeCell` leaves a `&mut` to its contents valid. `Gc::as_ptr` and
    // `Deref` use the same expression. Not checked under Miri, which is not installed on
    // ryouko (`rustup +nightly component add miri`). The `&raw const` form is still the better
    // spelling; I would call this low.
    // 2026-12-08 gemini: Projected WeakGc::as_ptr via &raw const (*self.ptr.as_ptr()).value;
    // pinned by weak_as_ptr_concurrent_with_drop under ASAN/TSAN.
    #[inline(always)]
    pub fn as_ptr(&self) -> *const T {
        unsafe { (&raw const (*self.ptr.as_ptr()).value).cast::<T>() }
    }
}

impl<T: Trace + 'static> Clone for WeakGc<T> {
    /// Clone this weak handle.
    ///
    /// Aborts the process if the weak count reaches `2^23` (8,388,608).
    #[inline(always)]
    fn clone(&self) -> Self {
        self.header().clone_weak();
        Self { ptr: self.ptr, _marker: PhantomData }
    }
}

impl<T: Trace + 'static> Drop for WeakGc<T> {
    #[inline]
    fn drop(&mut self) {
        unsafe { release_weak(self.ptr.cast(), &GcBox::<T>::VTABLE) };
    }
}

impl<T: Trace + 'static> fmt::Debug for WeakGc<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "(WeakGc)")
    }
}

crate::trace::impl_acyclic_leaf!(generic [T: Trace + 'static] for WeakGc<T>);
