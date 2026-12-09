//! Single-word thin cycle-collected header+slice pointer [`ThinGc<H, T>`] and
//! weak pointer [`WeakThinGc<H, T>`], modeled after `triomphe::ThinArc`.

use crate::{
    collect::{BoxVTable, Visitor},
    header::{GcHeader, drop_strong, release_weak},
    trace::{Trace, TraceResult},
};
use std::{
    alloc::{Layout, alloc, dealloc, handle_alloc_error},
    borrow::Borrow,
    cmp::Ordering,
    fmt,
    hash::{Hash, Hasher},
    iter,
    marker::PhantomData,
    mem,
    ops::{Deref, Index},
    ptr::{self, NonNull},
    slice::{self, SliceIndex},
};

/// Inline header, slice length, and trailing slice stored inside a [`ThinGc<H, T>`].
///
/// The slice length is private so safe code cannot corrupt the allocation
/// layout via [`ThinGc::get_mut`]:
///
/// ```compile_fail
/// use trashpit::{GcSlice, ThinGc};
/// let mut s: GcSlice<u64> = ThinGc::from_slice(&[1, 2, 3]);
/// ThinGc::get_mut(&mut s).unwrap().length = 2;
/// ```
#[repr(C)]
pub struct HeaderSlice<H, T: ?Sized> {
    /// User-defined header stored inline before the slice.
    pub header: H,
    length: usize,
    /// Trailing slice elements stored inline in the same allocation.
    pub slice: T,
}

impl<H, T: ?Sized> HeaderSlice<H, T> {
    /// Length of the trailing slice.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.length
    }

    /// Returns `true` if the trailing slice has length 0.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }
}

impl<H: fmt::Debug, T: fmt::Debug> fmt::Debug for HeaderSlice<H, [T]> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HeaderSlice")
            .field("header", &self.header)
            .field("slice", &&self.slice)
            .finish()
    }
}

impl<H: PartialEq, T: PartialEq> PartialEq for HeaderSlice<H, [T]> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.header == other.header && self.slice == other.slice
    }
}

impl<H: Eq, T: Eq> Eq for HeaderSlice<H, [T]> {}

impl<H: PartialOrd, T: PartialOrd> PartialOrd for HeaderSlice<H, [T]> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        match self.header.partial_cmp(&other.header) {
            Some(Ordering::Equal) => self.slice.partial_cmp(&other.slice),
            o => o,
        }
    }
}

impl<H: Ord, T: Ord> Ord for HeaderSlice<H, [T]> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.header.cmp(&other.header).then_with(|| self.slice.cmp(&other.slice))
    }
}

impl<H: Hash, T: Hash> Hash for HeaderSlice<H, [T]> {
    #[inline]
    fn hash<HS: Hasher>(&self, state: &mut HS) {
        self.header.hash(state);
        self.slice.hash(state);
    }
}

#[repr(C)]
struct ThinGcBox<H, T: ?Sized> {
    gc: GcHeader,
    data: HeaderSlice<H, T>,
}

/// Compute exact allocation layout and byte offsets matching `#[repr(C)] ThinGcBox<H, [T]>`:
/// `(box_layout, off_data, off_len, off_slice)`.
#[inline]
fn thin_layout<H, T>(len: usize) -> (Layout, usize, usize, usize) {
    let (hs_layout, off_len) = Layout::new::<H>()
        .extend(Layout::new::<usize>())
        .expect("HeaderSlice layout overflow");
    let slice_layout = Layout::array::<T>(len).expect("ThinGc slice layout overflow");
    let (hs_layout, off_slice) =
        hs_layout.extend(slice_layout).expect("HeaderSlice slice overflow");
    let hs_layout = hs_layout.pad_to_align();
    let (box_layout, off_data) =
        Layout::new::<GcHeader>().extend(hs_layout).expect("ThinGcBox layout overflow");
    let box_layout = box_layout.pad_to_align();
    (box_layout, off_data, off_data + off_len, off_data + off_slice)
}

#[inline]
unsafe fn read_len<H, T>(base: NonNull<u8>) -> usize {
    let (_, _, off_len, _) = thin_layout::<H, T>(0);
    unsafe { base.as_ptr().add(off_len).cast::<usize>().read() }
}

#[inline]
unsafe fn data_ptr_mut<H, T>(base: NonNull<u8>) -> *mut HeaderSlice<H, [T]> {
    let (_, off_data, off_len, _) = thin_layout::<H, T>(0);
    let len = unsafe { base.as_ptr().add(off_len).cast::<usize>().read() };
    let data = unsafe { base.as_ptr().add(off_data) };
    ptr::slice_from_raw_parts_mut(data, len) as *mut HeaderSlice<H, [T]>
}

struct ThinVTable<H, T>(PhantomData<(H, T)>);

impl<H: Trace + 'static, T: Trace + 'static> ThinVTable<H, T> {
    const MAY_CYCLE: bool = H::MAY_CYCLE || T::MAY_CYCLE;

    const VTABLE: BoxVTable = BoxVTable {
        trace: Self::trace_erased,
        drop_value: Self::drop_value_erased,
        dealloc_box: Self::dealloc_box_erased,
    };

    unsafe fn trace_erased(
        ptr: NonNull<GcHeader>,
        visitor: &mut Visitor<'_>,
    ) -> TraceResult {
        let base = ptr.cast::<u8>();
        let data = unsafe { &*data_ptr_mut::<H, T>(base) };
        data.header.trace(visitor)?;
        data.slice.trace(visitor)
    }

    unsafe fn drop_value_erased(ptr: NonNull<GcHeader>) {
        struct DropSlice<T>(*mut [T]);

        impl<T> Drop for DropSlice<T> {
            fn drop(&mut self) {
                unsafe { ptr::drop_in_place(self.0) };
            }
        }

        // `length` must never be borrowed mutably: `WeakThinGc::as_ptr` may read
        // it from another thread while the value is being dropped.
        let data = unsafe { data_ptr_mut::<H, T>(ptr.cast::<u8>()) };
        let _slice = DropSlice(unsafe { &raw mut (*data).slice });
        unsafe { ptr::drop_in_place(&raw mut (*data).header) };
    }

    unsafe fn dealloc_box_erased(ptr: NonNull<GcHeader>) {
        let base = ptr.cast::<u8>();
        let len = unsafe { read_len::<H, T>(base) };
        let (layout, _, _, _) = thin_layout::<H, T>(len);
        unsafe { dealloc(base.as_ptr(), layout) };
    }
}

/// Single-word (8-byte) cycle-collected header + inline slice pointer.
///
/// Stores the GC header, a user header `H`, the slice length, and the trailing
/// `[T]` elements in one heap allocation behind a single pointer (similar to
/// `triomphe::ThinArc`). Both `ThinGc<H, T>` and `Option<ThinGc<H, T>>` are
/// pointer-sized.
///
/// When no extra header is needed, use the [`GcSlice<T>`] alias (`ThinGc<(), T>`).
pub struct ThinGc<H: Trace + 'static, T: Trace + 'static> {
    // Raw allocation base pointer (`NonNull<u8>`) preserves full provenance over the
    // trailing slice under Miri / Stacked Borrows.
    ptr: NonNull<u8>,
    _marker: PhantomData<ThinGcBox<H, [T]>>,
}

/// Non-owning thin weak handle to a [`ThinGc<H, T>`].
///
/// Created with [`ThinGc::downgrade`] and upgraded via
/// [`WeakThinGc::upgrade`]. Pointer-sized, with niche optimization for
/// `Option<WeakThinGc<H, T>>`.
pub struct WeakThinGc<H: Trace + 'static, T: Trace + 'static> {
    ptr: NonNull<u8>,
    _marker: PhantomData<ThinGcBox<H, [T]>>,
}

/// Convenience alias for an 8-byte cycle-collected slice without extra header data.
pub type GcSlice<T> = ThinGc<(), T>;

unsafe impl<H: Trace + Send + Sync + 'static, T: Trace + Send + Sync + 'static> Send
    for ThinGc<H, T>
{
}
unsafe impl<H: Trace + Send + Sync + 'static, T: Trace + Send + Sync + 'static> Sync
    for ThinGc<H, T>
{
}
unsafe impl<H: Trace + Send + Sync + 'static, T: Trace + Send + Sync + 'static> Send
    for WeakThinGc<H, T>
{
}
unsafe impl<H: Trace + Send + Sync + 'static, T: Trace + Send + Sync + 'static> Sync
    for WeakThinGc<H, T>
{
}

const _: () = assert!(size_of::<ThinGc<(), u64>>() == size_of::<usize>());
const _: () = assert!(size_of::<Option<ThinGc<(), u64>>>() == size_of::<usize>());
const _: () = assert!(size_of::<WeakThinGc<(), u64>>() == size_of::<usize>());
const _: () = assert!(size_of::<Option<WeakThinGc<(), u64>>>() == size_of::<usize>());

impl<H: Trace + 'static, T: Trace + 'static> ThinGc<H, T> {
    fn from_header_and_iter_inner<I>(
        header: H,
        mut items: I,
        acyclic_override: Option<bool>,
    ) -> Self
    where
        H: Send + Sync,
        T: Send + Sync,
        I: ExactSizeIterator<Item = T>,
    {
        struct InitGuard<H, T> {
            base: NonNull<u8>,
            layout: Layout,
            off_header: usize,
            off_slice: usize,
            header_init: bool,
            init_count: usize,
            _marker: PhantomData<(H, T)>,
        }

        impl<H, T> Drop for InitGuard<H, T> {
            fn drop(&mut self) {
                unsafe {
                    if self.header_init {
                        ptr::drop_in_place(
                            self.base.as_ptr().add(self.off_header).cast::<H>(),
                        );
                    }
                    let slice = self.base.as_ptr().add(self.off_slice).cast::<T>();
                    ptr::drop_in_place(ptr::slice_from_raw_parts_mut(
                        slice,
                        self.init_count,
                    ));
                    dealloc(self.base.as_ptr(), self.layout);
                }
            }
        }

        let mut acyclic = match acyclic_override {
            Some(flag) => flag,
            None => !ThinVTable::<H, T>::MAY_CYCLE || header.is_acyclic(),
        };
        let len = items.len();
        let (layout, off_data, off_len, off_slice) = thin_layout::<H, T>(len);
        let raw = unsafe { alloc(layout) };
        let Some(base) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };

        let mut guard = InitGuard::<H, T> {
            base,
            layout,
            off_header: off_data,
            off_slice,
            header_init: false,
            init_count: 0,
            _marker: PhantomData,
        };

        unsafe {
            base.as_ptr().add(off_data).cast::<H>().write(header);
            guard.header_init = true;
            base.as_ptr().add(off_len).cast::<usize>().write(len);

            let slice_ptr = base.as_ptr().add(off_slice).cast::<T>();
            for i in 0..len {
                let item = items
                    .next()
                    .expect("ExactSizeIterator yielded fewer items than reported len()");
                if acyclic_override.is_none() && acyclic && ThinVTable::<H, T>::MAY_CYCLE
                {
                    acyclic = item.is_acyclic();
                }
                slice_ptr.add(i).write(item);
                guard.init_count = i + 1;
            }

            base.as_ptr().cast::<GcHeader>().write(GcHeader::new(acyclic));
        }

        mem::forget(guard);
        let this = Self { ptr: base, _marker: PhantomData };
        #[cfg(debug_assertions)]
        debug_assert_eq!(
            Layout::for_value(unsafe { &*this.box_ptr() }),
            layout,
            "ThinGcBox layout mismatch"
        );
        this
    }

    /// Allocate a `ThinGc` from a header and an exact-size iterator.
    ///
    /// # Panics
    /// Panics if the iterator yields fewer elements than `items.len()`, or if
    /// the combined layout overflows `isize::MAX`.
    pub fn from_header_and_iter<I>(header: H, items: I) -> Self
    where
        H: Send + Sync,
        T: Send + Sync,
        I: ExactSizeIterator<Item = T>,
    {
        Self::from_header_and_iter_inner(header, items, None)
    }

    /// Allocate a `ThinGc` from a header and a slice by cloning each element.
    pub fn from_header_and_slice(header: H, slice: &[T]) -> Self
    where
        H: Send + Sync,
        T: Clone + Send + Sync,
    {
        Self::from_header_and_iter(header, slice.iter().cloned())
    }

    #[inline(always)]
    fn gc_header(&self) -> &GcHeader {
        unsafe { &*self.ptr.as_ptr().cast::<GcHeader>() }
    }

    #[cfg(debug_assertions)]
    #[inline]
    unsafe fn box_ptr(&self) -> *const ThinGcBox<H, [T]> {
        let len = unsafe { read_len::<H, T>(self.ptr) };
        ptr::slice_from_raw_parts(self.ptr.as_ptr(), len) as *const ThinGcBox<H, [T]>
    }

    /// Return a raw fat pointer to the inline [`HeaderSlice<H, [T]>`].
    #[inline(always)]
    pub fn as_ptr(this: &Self) -> *const HeaderSlice<H, [T]> {
        unsafe { data_ptr_mut::<H, T>(this.ptr) as *const _ }
    }

    /// Return `true` if `this` and `other` point to the same allocation.
    #[inline(always)]
    pub fn ptr_eq(this: &Self, other: &Self) -> bool {
        this.ptr == other.ptr
    }

    /// Return a shared reference to the inline user header.
    #[inline(always)]
    pub fn header(&self) -> &H {
        &self.deref().header
    }

    /// Return a shared reference to the inline trailing slice.
    #[inline(always)]
    pub fn slice(&self) -> &[T] {
        &self.deref().slice
    }

    /// Return the number of strong [`ThinGc<H, T>`] handles to this allocation.
    #[inline(always)]
    pub fn strong_count(this: &Self) -> usize {
        this.gc_header().strong_count()
    }

    /// Upper bound on the number of weak pointers to this allocation.
    ///
    /// In addition to user [`WeakThinGc`] handles, this count may include
    /// internal dirty-buffer or cycle-collector pins (and during last-strong
    /// teardown while `Drop` runs, the collective weak pin). Do not use this
    /// count for synchronization.
    #[inline(always)]
    pub fn weak_count(this: &Self) -> usize {
        this.gc_header().weak_count()
    }

    /// Return `true` if this allocation is statically or dynamically marked
    /// acyclic and therefore uses the lock-free drop fast path.
    #[inline(always)]
    pub fn is_acyclic(this: &Self) -> bool {
        !ThinVTable::<H, T>::MAY_CYCLE || this.gc_header().is_acyclic()
    }

    /// Create a new [`WeakThinGc`] pointing to this allocation.
    ///
    /// Aborts the process if the weak count reaches `2^23` (8,388,608).
    #[inline]
    pub fn downgrade(this: &Self) -> WeakThinGc<H, T> {
        this.gc_header().clone_weak();
        WeakThinGc { ptr: this.ptr, _marker: PhantomData }
    }

    /// Return `&mut HeaderSlice<H, [T]>` iff there are no other strong, weak,
    /// or collector references to this allocation.
    ///
    /// Clears any recent local dirty-buffer pin first so thread-local recycling
    /// succeeds. Conservatively clears the dynamic `ACYCLIC` flag when either
    /// `H` or `T` can cycle.
    #[inline]
    pub fn get_mut(this: &mut Self) -> Option<&mut HeaderSlice<H, [T]>> {
        if this.gc_header().try_get_mut(this.ptr.cast(), ThinVTable::<H, T>::MAY_CYCLE) {
            Some(unsafe { &mut *data_ptr_mut::<H, T>(this.ptr) })
        } else {
            None
        }
    }

    /// Directly set the dynamic `ACYCLIC` fast-path flag if this handle is
    /// uniquely owned, avoiding an O(n) [`refresh_acyclic`](Self::refresh_acyclic)
    /// scan when the caller already tracks whether mutated children can form
    /// cycles. No-op if the handle is shared or neither `H` nor `T` can cycle.
    ///
    /// # Safety
    /// If `acyclic` is `true`, neither the header nor any slice element may
    /// currently be able to transitively reach a cooperative lock.
    #[inline]
    pub unsafe fn set_acyclic(this: &mut Self, acyclic: bool) {
        if ThinVTable::<H, T>::MAY_CYCLE
            && let Some(cur) = this.gc_header().try_claim_unique(this.ptr.cast(), true)
        {
            this.gc_header().update_acyclic_unique(cur, acyclic);
        }
    }

    /// Recompute the dynamic `ACYCLIC` fast-path flag from the header and every
    /// slice element if this handle is uniquely owned.
    #[inline]
    pub fn refresh_acyclic(this: &mut Self) {
        if ThinVTable::<H, T>::MAY_CYCLE
            && let Some(cur) = this.gc_header().try_claim_unique(this.ptr.cast(), true)
        {
            let acyclic = this.header().is_acyclic() && this.slice().is_acyclic();
            this.gc_header().update_acyclic_unique(cur, acyclic);
        }
    }
}

impl<H, T> ThinGc<H, T>
where
    H: Trace + Clone + Send + Sync + 'static,
    T: Trace + Clone + Send + Sync + 'static,
{
    /// Make a mutable reference into this `ThinGc`, cloning the header and
    /// slice into a fresh allocation if there are other strong, weak, or
    /// collector references. Conservatively clears `ACYCLIC`.
    #[inline]
    pub fn make_mut(this: &mut Self) -> &mut HeaderSlice<H, [T]> {
        if !this.gc_header().try_get_mut(this.ptr.cast(), ThinVTable::<H, T>::MAY_CYCLE) {
            let header = this.header().clone();
            let cloned = Self::from_header_and_iter_inner(
                header,
                this.slice().iter().cloned(),
                Some(!ThinVTable::<H, T>::MAY_CYCLE),
            );
            *this = cloned;
        }
        unsafe { &mut *data_ptr_mut::<H, T>(this.ptr) }
    }
}

impl<T: Trace + Send + Sync + 'static> ThinGc<(), T> {
    /// Allocate a [`GcSlice<T>`] by cloning elements from `slice`.
    #[inline]
    pub fn from_slice(slice: &[T]) -> Self
    where
        T: Clone,
    {
        Self::from_header_and_slice((), slice)
    }

    /// Allocate a [`GcSlice<T>`] from an exact-size iterator.
    ///
    /// # Panics
    /// Panics if the iterator yields fewer elements than `items.len()`.
    #[inline]
    pub fn from_exact_iter<I>(items: I) -> Self
    where
        I: ExactSizeIterator<Item = T>,
    {
        Self::from_header_and_iter((), items)
    }
}

impl<T: Trace + Send + Sync + 'static> From<Vec<T>> for ThinGc<(), T> {
    #[inline]
    fn from(v: Vec<T>) -> Self {
        Self::from_header_and_iter((), v.into_iter())
    }
}

impl<T: Trace + Clone + Send + Sync + 'static> From<&[T]> for ThinGc<(), T> {
    #[inline]
    fn from(s: &[T]) -> Self {
        Self::from_header_and_slice((), s)
    }
}

impl<T: Trace + Send + Sync + 'static, const N: usize> From<[T; N]> for ThinGc<(), T> {
    #[inline]
    fn from(a: [T; N]) -> Self {
        Self::from_header_and_iter((), a.into_iter())
    }
}

impl<T: Trace + Send + Sync + 'static> FromIterator<T> for ThinGc<(), T> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let v: Vec<T> = iter.into_iter().collect();
        Self::from(v)
    }
}

impl<T: Trace + Send + Sync + 'static> Default for ThinGc<(), T> {
    #[inline]
    fn default() -> Self {
        Self::from_header_and_iter((), iter::empty())
    }
}

impl<T: Trace + 'static, I: SliceIndex<[T]>> Index<I> for ThinGc<(), T> {
    type Output = I::Output;

    #[inline(always)]
    fn index(&self, index: I) -> &Self::Output {
        &self.slice()[index]
    }
}

impl<'a, T: Trace + 'static> IntoIterator for &'a ThinGc<(), T> {
    type Item = &'a T;
    type IntoIter = slice::Iter<'a, T>;

    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.slice().iter()
    }
}

impl<T: Trace + 'static> AsRef<[T]> for ThinGc<(), T> {
    #[inline(always)]
    fn as_ref(&self) -> &[T] {
        self.slice()
    }
}

impl<T: Trace + 'static> Borrow<[T]> for ThinGc<(), T> {
    #[inline(always)]
    fn borrow(&self) -> &[T] {
        self.slice()
    }
}

impl<H: Trace + 'static, T: Trace + 'static> Deref for ThinGc<H, T> {
    type Target = HeaderSlice<H, [T]>;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        unsafe { &*data_ptr_mut::<H, T>(self.ptr) }
    }
}

impl<H: Trace + 'static, T: Trace + 'static> Clone for ThinGc<H, T> {
    /// Clone this strong handle.
    ///
    /// Aborts the process if the strong count reaches `2^29` (536,870,912).
    #[inline(always)]
    fn clone(&self) -> Self {
        self.gc_header().clone_strong();
        Self { ptr: self.ptr, _marker: PhantomData }
    }
}

impl<H: Trace + 'static, T: Trace + 'static> Drop for ThinGc<H, T> {
    /// Drop this strong handle.
    ///
    /// If `self` is not acyclic and its strong count remains `> 0`, this may
    /// trigger automatic cycle collection synchronously on the current thread
    /// (see [`set_collect_threshold`](crate::set_collect_threshold)).
    #[inline]
    fn drop(&mut self) {
        unsafe {
            drop_strong(
                self.ptr.cast(),
                &ThinVTable::<H, T>::VTABLE,
                ThinVTable::<H, T>::MAY_CYCLE,
            );
        }
    }
}

unsafe impl<H: Trace + 'static, T: Trace + 'static> Trace for ThinGc<H, T> {
    const MAY_CYCLE: bool = ThinVTable::<H, T>::MAY_CYCLE;

    #[inline(always)]
    fn is_acyclic(&self) -> bool {
        !Self::MAY_CYCLE || self.gc_header().is_acyclic()
    }

    #[inline]
    fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
        if !Self::MAY_CYCLE {
            return Ok(());
        }
        unsafe { visitor.visit_erased(self.ptr.cast(), &ThinVTable::<H, T>::VTABLE) };
        Ok(())
    }
}

impl<H, T> fmt::Debug for ThinGc<H, T>
where
    H: Trace + fmt::Debug + 'static,
    T: Trace + fmt::Debug + 'static,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

impl<H: Trace + 'static, T: Trace + 'static> fmt::Pointer for ThinGc<H, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Pointer::fmt(&Self::as_ptr(self), f)
    }
}

impl<H, T> PartialEq for ThinGc<H, T>
where
    H: Trace + PartialEq + 'static,
    T: Trace + PartialEq + 'static,
{
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<H, T> Eq for ThinGc<H, T>
where
    H: Trace + Eq + 'static,
    T: Trace + Eq + 'static,
{
}

impl<H, T> PartialOrd for ThinGc<H, T>
where
    H: Trace + PartialOrd + 'static,
    T: Trace + PartialOrd + 'static,
{
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        (**self).partial_cmp(&**other)
    }
}

impl<H, T> Ord for ThinGc<H, T>
where
    H: Trace + Ord + 'static,
    T: Trace + Ord + 'static,
{
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        (**self).cmp(&**other)
    }
}

impl<H, T> Hash for ThinGc<H, T>
where
    H: Trace + Hash + 'static,
    T: Trace + Hash + 'static,
{
    #[inline]
    fn hash<HS: Hasher>(&self, state: &mut HS) {
        (**self).hash(state);
    }
}

// ---------------------------------------------------------------------------
// WeakThinGc
// ---------------------------------------------------------------------------

impl<H: Trace + 'static, T: Trace + 'static> WeakThinGc<H, T> {
    #[inline(always)]
    fn gc_header(&self) -> &GcHeader {
        unsafe { &*self.ptr.as_ptr().cast::<GcHeader>() }
    }

    /// Attempt to upgrade to a strong [`ThinGc<H, T>`].
    ///
    /// Aborts the process if the strong count reaches `2^29` (536,870,912).
    #[inline]
    pub fn upgrade(&self) -> Option<ThinGc<H, T>> {
        if self.gc_header().upgrade_weak() {
            Some(ThinGc { ptr: self.ptr, _marker: PhantomData })
        } else {
            None
        }
    }

    /// Return the number of strong [`ThinGc<H, T>`] handles to this allocation,
    /// or `0` if the allocation has already been dropped or collected.
    #[inline(always)]
    pub fn strong_count(&self) -> usize {
        self.gc_header().strong_count()
    }

    /// Upper bound on the number of weak pointers to this allocation.
    ///
    /// May include internal dirty-buffer or cycle-collector pins; do not use
    /// for synchronization.
    #[inline(always)]
    pub fn weak_count(&self) -> usize {
        self.gc_header().weak_count()
    }

    /// Return `true` if `self` and `other` point to the same allocation.
    #[inline(always)]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        self.ptr == other.ptr
    }

    /// Raw pointer to the contained `HeaderSlice<H, [T]>`.
    ///
    /// The returned pointer may be dangling if all strong handles have been
    /// dropped; do not dereference without upgrading first.
    #[inline(always)]
    pub fn as_ptr(&self) -> *const HeaderSlice<H, [T]> {
        unsafe { data_ptr_mut::<H, T>(self.ptr) as *const HeaderSlice<H, [T]> }
    }
}

impl<H: Trace + 'static, T: Trace + 'static> Clone for WeakThinGc<H, T> {
    /// Clone this weak handle.
    ///
    /// Aborts the process if the weak count reaches `2^23` (8,388,608).
    #[inline(always)]
    fn clone(&self) -> Self {
        self.gc_header().clone_weak();
        Self { ptr: self.ptr, _marker: PhantomData }
    }
}

impl<H: Trace + 'static, T: Trace + 'static> Drop for WeakThinGc<H, T> {
    #[inline]
    fn drop(&mut self) {
        unsafe { release_weak(self.ptr.cast(), &ThinVTable::<H, T>::VTABLE) };
    }
}

impl<H: Trace + 'static, T: Trace + 'static> fmt::Debug for WeakThinGc<H, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "(WeakThinGc)")
    }
}

crate::trace::impl_acyclic_leaf!(
    generic [H: Trace + 'static, T: Trace + 'static] for WeakThinGc<H, T>
);
