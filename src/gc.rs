//! Cycle-collected shared pointer [`Gc<T>`] and weak pointer [`WeakGc<T>`].

use crate::{
    collect::{BoxVTable, Visitor},
    header::{ACYCLIC, GcHeader, STRONG_ONE, WEAK_ONE, drop_strong, release_weak},
    sync::Ordering as AtomicOrdering,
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
///
/// `Gc<T>` behaves like `Arc<T>`, except that reference cycles formed through
/// `trashpit`'s cooperative locks ([`GcMutex`](crate::GcMutex),
/// [`GcRwLock`](crate::GcRwLock), [`GcOnceLock`](crate::GcOnceLock)) are
/// reclaimed by the cycle collector instead of leaking.
///
/// Both `Gc<T>` and `Option<Gc<T>>` are pointer-sized (8 bytes on 64-bit
/// targets). When `T::MAY_CYCLE` is `false`, cloning and dropping `Gc<T>`
/// compiles down to plain atomic reference counting with zero collector
/// overhead.
///
/// # Examples
///
/// ```
/// use trashpit::Gc;
///
/// let a = Gc::new(42u64);
/// let b = a.clone();
/// assert_eq!(*a, 42);
/// assert!(Gc::ptr_eq(&a, &b));
/// assert_eq!(Gc::strong_count(&a), 2);
/// ```
pub struct Gc<T: Trace + 'static> {
    ptr: NonNull<GcBox<T>>,
    _marker: PhantomData<T>,
}

/// Non-owning weak handle to a [`Gc<T>`] allocation.
///
/// Created with [`Gc::downgrade`] and upgraded back to a strong [`Gc<T>`] via
/// [`WeakGc::upgrade`]. Weak handles do not prevent an allocation or a cycle
/// containing it from being collected; once the value is dropped or collected,
/// [`upgrade`](Self::upgrade) returns `None`.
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

    /// Allocate a new cycle-collected `Gc<T>` containing `value`.
    ///
    /// Computes the initial dynamic `ACYCLIC` fast-path flag from
    /// `T::MAY_CYCLE` and [`Trace::is_acyclic`].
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

    /// Return a raw pointer to the contained value.
    ///
    /// The returned pointer preserves full read/write allocation provenance
    /// (safe to cast to `*mut T` when uniquely owned, for example after
    /// [`make_mut`](Self::make_mut)). Does not change reference counts.
    #[inline(always)]
    pub fn as_ptr(this: &Self) -> *const T {
        unsafe { (*this.ptr.as_ptr()).value.get().cast::<T>() }
    }

    /// Return `true` if `this` and `other` point to the same allocation.
    #[inline(always)]
    pub fn ptr_eq(this: &Self, other: &Self) -> bool {
        this.ptr == other.ptr
    }

    /// Return the number of strong [`Gc<T>`] handles to this allocation.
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

    /// Return `true` if this allocation is statically or dynamically marked
    /// acyclic and therefore uses the lock-free drop fast path.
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

    /// Return `(&mut T, AcyclicGuard<'_>)` iff `this` is uniquely owned,
    /// without preemptively clearing the dynamic `ACYCLIC` flag.
    ///
    /// Both the `&mut T` and the [`AcyclicGuard`] borrow `this` exclusively, so
    /// `this` cannot be cloned, downgraded, or dropped while the guard is live.
    /// Dropping the guard (including on panic unwind) clears `ACYCLIC`; call
    /// [`AcyclicGuard::keep_acyclic`] after mutating to preserve `ACYCLIC` with
    /// zero writes to the header.
    #[inline]
    pub fn get_mut_acyclic(this: &mut Self) -> Option<(&mut T, AcyclicGuard<'_>)> {
        let cur = this.header().try_claim_unique(this.ptr.cast(), T::MAY_CYCLE)?;
        let guard =
            AcyclicGuard::new(this.ptr.cast(), cur, T::MAY_CYCLE && (cur & ACYCLIC) != 0);
        let val = unsafe { &mut *(*this.ptr.as_ptr()).value.get().cast::<T>() };
        Some((val, guard))
    }
}

/// Unwind-safe guard returned by [`Gc::get_mut_acyclic`] and
/// [`Gc::make_mut_acyclic`].
///
/// Borrows the `Gc` exclusively for `'a` and clears the allocation's dynamic
/// `ACYCLIC` flag on drop (including during a panic unwind) unless disarmed
/// via [`keep_acyclic`](Self::keep_acyclic).
///
/// Leaking the guard (`mem::forget`) keeps the flag, as `keep_acyclic` does. A
/// flag kept on a value that can reach a cooperative lock leaks any cycle
/// through the allocation; it is memory-safe.
pub struct AcyclicGuard<'a> {
    header: Option<NonNull<GcHeader>>,
    cur: u64,
    _marker: PhantomData<&'a mut ()>,
}

impl<'a> AcyclicGuard<'a> {
    #[inline(always)]
    fn new(header: NonNull<GcHeader>, cur: u64, armed: bool) -> Self {
        Self {
            header: if armed { Some(header) } else { None },
            cur,
            _marker: PhantomData,
        }
    }

    /// Disarm the guard, preserving the allocation's `ACYCLIC` flag with zero
    /// writes to the header.
    ///
    /// # Safety
    /// If the allocation was acyclic, the mutated value must remain acyclic
    /// (unable to transitively reach any cooperative lock).
    #[inline(always)]
    pub unsafe fn keep_acyclic(self) {
        std::mem::forget(self);
    }
}

impl Drop for AcyclicGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some(header) = self.header {
            #[cold]
            #[inline(never)]
            unsafe fn clear(header: NonNull<GcHeader>, cur: u64) {
                unsafe {
                    header.as_ref().counts.store(cur & !ACYCLIC, AtomicOrdering::Release);
                }
            }
            unsafe { clear(header, self.cur) };
        }
    }
}

impl<T: Trace + Clone + Send + Sync + 'static> Gc<T> {
    /// Make a mutable reference into the given `Gc`, cloning the inner value
    /// into a fresh allocation if there are other strong, weak, or collector
    /// references.
    ///
    /// Conservatively clears the dynamic `ACYCLIC` flag when `T::MAY_CYCLE` is
    /// `true`. Call [`refresh_acyclic`](Self::refresh_acyclic) afterward or use
    /// [`make_mut_acyclic`](Self::make_mut_acyclic) to preserve `ACYCLIC` across
    /// copy-on-write updates.
    #[inline]
    pub fn make_mut(this: &mut Self) -> &mut T {
        if !this.header().try_get_mut(this.ptr.cast(), T::MAY_CYCLE) {
            *this = Self::new_with_acyclic((**this).clone(), !T::MAY_CYCLE);
        }
        unsafe { &mut *(*this.ptr.as_ptr()).value.get().cast::<T>() }
    }

    #[cold]
    #[inline(never)]
    fn clone_unique_acyclic(this: &mut Self) -> u64 {
        let acyclic = Self::is_acyclic(this);
        *this = Self::new_with_acyclic((**this).clone(), acyclic);
        STRONG_ONE | WEAK_ONE | if acyclic { ACYCLIC } else { 0 }
    }

    /// Copy-on-write mutation like [`make_mut`](Self::make_mut), preserving
    /// `ACYCLIC` on both the unique fast path and the shared clone path.
    ///
    /// Both the `&mut T` and the [`AcyclicGuard`] borrow `this` exclusively.
    /// Dropping the guard (including on panic unwind) clears `ACYCLIC`; call
    /// [`AcyclicGuard::keep_acyclic`] to preserve it with zero writes to the
    /// header.
    #[inline]
    pub fn make_mut_acyclic(this: &mut Self) -> (&mut T, AcyclicGuard<'_>) {
        let cur = match this.header().try_claim_unique(this.ptr.cast(), T::MAY_CYCLE) {
            Some(cur) => cur,
            None => Self::clone_unique_acyclic(this),
        };
        let guard =
            AcyclicGuard::new(this.ptr.cast(), cur, T::MAY_CYCLE && (cur & ACYCLIC) != 0);
        let val = unsafe { &mut *(*this.ptr.as_ptr()).value.get().cast::<T>() };
        (val, guard)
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

    /// Return the number of strong [`Gc<T>`] handles to this allocation, or `0`
    /// if the allocation has already been dropped or collected.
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

    /// Return `true` if `self` and `other` point to the same allocation.
    #[inline(always)]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        self.ptr == other.ptr
    }

    /// Return a raw pointer to the contained value.
    ///
    /// The returned pointer may be dangling if all strong handles have been
    /// dropped or collected; do not dereference without calling
    /// [`upgrade`](Self::upgrade) first.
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
