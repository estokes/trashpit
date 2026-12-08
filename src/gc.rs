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
    mem::MaybeUninit,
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

impl<T: Trace + 'static> Gc<T> {
    #[inline]
    pub fn new(value: T) -> Self
    where
        T: Send + Sync,
    {
        let acyclic = !T::MAY_CYCLE || value.is_acyclic();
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

    #[inline(always)]
    pub fn weak_count(this: &Self) -> usize {
        this.header().weak_count()
    }

    #[inline(always)]
    pub fn is_acyclic(this: &Self) -> bool {
        !T::MAY_CYCLE || this.header().is_acyclic()
    }

    #[inline]
    pub fn downgrade(this: &Self) -> WeakGc<T> {
        this.header().clone_weak();
        WeakGc { ptr: this.ptr, _marker: PhantomData }
    }

    /// Return `&mut T` iff there are no other `Gc`, `WeakGc`, or collector references
    /// to this allocation. Clears any local dirty-buffer pin first so thread-local
    /// recycling succeeds. Conservatively clears `ACYCLIC`.
    #[inline]
    pub fn get_mut(this: &mut Self) -> Option<&mut T> {
        if this.header().try_get_mut(this.ptr.cast(), T::MAY_CYCLE) {
            Some(unsafe { &mut *(*this.ptr.as_ptr()).value.get().cast::<T>() })
        } else {
            None
        }
    }

    /// Recompute the dynamic `ACYCLIC` fast-path flag if this handle is uniquely owned.
    #[inline]
    pub fn refresh_acyclic(this: &mut Self) {
        if T::MAY_CYCLE {
            let acyclic = (**this).is_acyclic();
            this.header().set_acyclic_unique(this.ptr.cast(), acyclic);
        }
    }
}

impl<T: Trace + Clone + Send + Sync + 'static> Gc<T> {
    #[inline]
    pub fn make_mut(this: &mut Self) -> &mut T {
        if !this.header().try_get_mut(this.ptr.cast(), T::MAY_CYCLE) {
            *this = Self::new((**this).clone());
            // Newly allocated unique box: clear ACYCLIC before handing out `&mut T`.
            let ok = this.header().try_get_mut(this.ptr.cast(), T::MAY_CYCLE);
            debug_assert!(ok);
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
    #[inline(always)]
    fn clone(&self) -> Self {
        self.header().clone_strong();
        Self { ptr: self.ptr, _marker: PhantomData }
    }
}

impl<T: Trace + 'static> Drop for Gc<T> {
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

    #[inline]
    pub fn upgrade(&self) -> Option<Gc<T>> {
        if self.header().upgrade_weak(T::MAY_CYCLE) {
            Some(Gc { ptr: self.ptr, _marker: PhantomData })
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn strong_count(&self) -> usize {
        self.header().strong_count()
    }

    #[inline(always)]
    pub fn weak_count(&self) -> usize {
        self.header().weak_count()
    }

    #[inline(always)]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        self.ptr == other.ptr
    }

    #[inline(always)]
    pub fn as_ptr(&self) -> *const T {
        unsafe { (*self.ptr.as_ptr()).value.get().cast::<T>() }
    }
}

impl<T: Trace + 'static> Clone for WeakGc<T> {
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

unsafe impl<T: Trace + 'static> Trace for WeakGc<T> {
    const MAY_CYCLE: bool = false;

    #[inline(always)]
    fn is_acyclic(&self) -> bool {
        true
    }

    #[inline(always)]
    fn trace(&self, _visitor: &mut Visitor<'_>) -> TraceResult {
        Ok(())
    }
}
