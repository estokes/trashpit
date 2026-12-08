//! Cooperative interior-mutability primitives: [`GcMutex`], [`GcRwLock`], and
//! [`GcOnceLock`].
//!
//! For cyclic payloads (`T::MAY_CYCLE`), every write stamps `write_epoch` before
//! releasing the lock, and the collector breaks unreachable cycles by marking
//! dead locks cleared and taking their values out before releasing the collector
//! lock.

use crate::{
    collect::{VisitMode, Visitor, current_epoch},
    sync::{
        AtomicU8, AtomicU64, Mutex, MutexGuard, Ordering, RwLock, RwLockReadGuard,
        RwLockWriteGuard, fetch_max_u64,
    },
    trace::{Trace, TraceAbort, TraceResult},
};
use std::{
    cell::UnsafeCell,
    fmt,
    mem::MaybeUninit,
    ops::{Deref, DerefMut},
};

const COLLECTED_MSG: &str =
    "attempted to lock a cooperative lock that was cleared during cycle collection";

/// High bit of `write_epoch` on `GcMutex` and `GcRwLock`, set once the contained
/// `MaybeUninit<T>` has been moved out (by `VisitMode::Clear` or `into_inner`).
const CLEARED_BIT: u64 = 1u64 << 63;

macro_rules! impl_write_guard_drop {
    ($guard:ident) => {
        impl<T: Trace> Drop for $guard<'_, T> {
            #[inline]
            fn drop(&mut self) {
                // Runs BEFORE `self.guard` drops and releases the underlying lock.
                if T::MAY_CYCLE {
                    let e = current_epoch();
                    fetch_max_u64(self.epoch, e, Ordering::Release);
                }
            }
        }
    };
}

macro_rules! impl_lock_trace {
    ($ty:ident, $dfs_lock:ident, $val_lock:ident) => {
        unsafe impl<T: Trace + 'static> Trace for $ty<T> {
            const MAY_CYCLE: bool = T::MAY_CYCLE;

            #[inline]
            fn is_acyclic(&self) -> bool {
                !T::MAY_CYCLE
            }

            fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
                if !T::MAY_CYCLE {
                    return Ok(());
                }
                match visitor.mode() {
                    VisitMode::Clear => {
                        let Some(guard) = self.inner.$val_lock() else {
                            debug_assert!(
                                false,
                                concat!(
                                    "Clear ",
                                    stringify!($ty),
                                    " contended after Validate"
                                )
                            );
                            return Ok(());
                        };
                        if (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) == 0 {
                            self.write_epoch.store(CLEARED_BIT, Ordering::Release);
                            let val = unsafe { guard.assume_init_read() };
                            visitor.push_taken(Box::new(val));
                        }
                        Ok(())
                    }
                    VisitMode::Dfs(epoch) => {
                        let Some(guard) = self.inner.$dfs_lock() else {
                            return Err(TraceAbort);
                        };
                        let ep = self.write_epoch.load(Ordering::Acquire);
                        if (ep & CLEARED_BIT) != 0 {
                            return Ok(());
                        }
                        if ep >= epoch {
                            return Err(TraceAbort);
                        }
                        unsafe { guard.assume_init_ref() }.trace(visitor)
                    }
                    VisitMode::Validate(epoch) => {
                        let Some(guard) = self.inner.$val_lock() else {
                            return Err(TraceAbort);
                        };
                        let ep = self.write_epoch.load(Ordering::Acquire);
                        if (ep & CLEARED_BIT) != 0 {
                            return Ok(());
                        }
                        if ep >= epoch {
                            return Err(TraceAbort);
                        }
                        unsafe { guard.assume_init_ref() }.trace(visitor)
                    }
                }
            }
        }
    };
}

// ---------------------------------------------------------------------------
// GcMutex
// ---------------------------------------------------------------------------

/// A cycle-collector-aware mutual exclusion lock.
pub struct GcMutex<T: Trace> {
    inner: Mutex<MaybeUninit<T>>,
    write_epoch: AtomicU64,
}

// Explicit Send/Sync impls bypass the inner `Mutex<MaybeUninit<ManuallyDrop<T>>>`
// auto-trait chain, preventing E0275 recursion-limit overflow in downstream
// recursive `Gc` graphs (e.g. `graphix-fuzz`).
unsafe impl<T: Trace + Send> Send for GcMutex<T> {}
unsafe impl<T: Trace + Send> Sync for GcMutex<T> {}

/// RAII guard for [`GcMutex`]. Stamps `write_epoch` before releasing the lock
/// when `T::MAY_CYCLE` is `true`.
pub struct GcMutexGuard<'a, T: Trace> {
    epoch: &'a AtomicU64,
    guard: MutexGuard<'a, MaybeUninit<T>>,
}

impl<T: Trace> GcMutex<T> {
    #[inline]
    pub fn new(value: T) -> Self {
        Self {
            inner: Mutex::new(MaybeUninit::new(value)),
            write_epoch: AtomicU64::new(if T::MAY_CYCLE { current_epoch() } else { 0 }),
        }
    }

    /// Lock the mutex, panicking only if this lock was already cleared during
    /// collection of an unreachable cycle (possible only from a custom `Drop`).
    #[inline]
    pub fn lock(&self) -> GcMutexGuard<'_, T> {
        self.lock_alive().expect(COLLECTED_MSG)
    }

    /// Lock the mutex, returning `None` if it was cleared during cycle collection.
    #[inline]
    pub fn lock_alive(&self) -> Option<GcMutexGuard<'_, T>> {
        let guard = self.inner.lock();
        if (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) != 0 {
            return None;
        }
        Some(GcMutexGuard { epoch: &self.write_epoch, guard })
    }

    /// Attempt to lock without blocking. Returns `None` if contended or cleared.
    #[inline]
    pub fn try_lock(&self) -> Option<GcMutexGuard<'_, T>> {
        let guard = self.inner.try_lock()?;
        if (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) != 0 {
            return None;
        }
        Some(GcMutexGuard { epoch: &self.write_epoch, guard })
    }

    #[inline]
    pub fn get_mut(&mut self) -> &mut T {
        assert!(
            (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) == 0,
            "{COLLECTED_MSG}"
        );
        unsafe { self.inner.get_mut().assume_init_mut() }
    }

    #[inline]
    pub fn into_inner(mut self) -> T {
        assert!(
            (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) == 0,
            "{COLLECTED_MSG}"
        );
        self.write_epoch.store(CLEARED_BIT, Ordering::Relaxed);
        unsafe { self.inner.get_mut().assume_init_read() }
    }
}

impl<T: Trace> Drop for GcMutex<T> {
    #[inline]
    fn drop(&mut self) {
        if (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) == 0 {
            unsafe { self.inner.get_mut().assume_init_drop() };
        }
    }
}

impl<T: Trace + Default> Default for GcMutex<T> {
    #[inline]
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T: Trace + fmt::Debug> fmt::Debug for GcMutex<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.inner.try_lock() {
            Some(g) => {
                if (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) != 0 {
                    f.debug_struct("GcMutex").field("data", &"<collected>").finish()
                } else {
                    let val = unsafe { g.assume_init_ref() };
                    f.debug_struct("GcMutex").field("data", val).finish()
                }
            }
            None => f.debug_struct("GcMutex").field("data", &"<locked>").finish(),
        }
    }
}

impl<T: Trace> Deref for GcMutexGuard<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        unsafe { self.guard.assume_init_ref() }
    }
}

impl<T: Trace> DerefMut for GcMutexGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        unsafe { self.guard.assume_init_mut() }
    }
}

impl_write_guard_drop!(GcMutexGuard);

impl_lock_trace!(GcMutex, try_lock, try_lock);

// ---------------------------------------------------------------------------
// GcRwLock
// ---------------------------------------------------------------------------

/// A cycle-collector-aware reader-writer lock.
pub struct GcRwLock<T: Trace> {
    inner: RwLock<MaybeUninit<T>>,
    write_epoch: AtomicU64,
}

// Explicit Send/Sync impls bypass the inner `RwLock<MaybeUninit<ManuallyDrop<T>>>`
// auto-trait chain, preventing E0275 recursion-limit overflow in downstream
// recursive `Gc` graphs (e.g. `graphix-fuzz`).
unsafe impl<T: Trace + Send> Send for GcRwLock<T> {}
unsafe impl<T: Trace + Send + Sync> Sync for GcRwLock<T> {}

/// Shared read guard for [`GcRwLock`].
pub struct GcRwLockReadGuard<'a, T: Trace> {
    guard: RwLockReadGuard<'a, MaybeUninit<T>>,
}

/// Exclusive write guard for [`GcRwLock`]. Stamps `write_epoch` before releasing
/// the lock when `T::MAY_CYCLE` is `true`.
pub struct GcRwLockWriteGuard<'a, T: Trace> {
    epoch: &'a AtomicU64,
    guard: RwLockWriteGuard<'a, MaybeUninit<T>>,
}

impl<T: Trace> GcRwLock<T> {
    #[inline]
    pub fn new(value: T) -> Self {
        Self {
            inner: RwLock::new(MaybeUninit::new(value)),
            write_epoch: AtomicU64::new(if T::MAY_CYCLE { current_epoch() } else { 0 }),
        }
    }

    #[inline]
    pub fn read(&self) -> GcRwLockReadGuard<'_, T> {
        self.read_alive().expect(COLLECTED_MSG)
    }

    #[inline]
    pub fn read_alive(&self) -> Option<GcRwLockReadGuard<'_, T>> {
        let guard = self.inner.read();
        if (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) != 0 {
            return None;
        }
        Some(GcRwLockReadGuard { guard })
    }

    #[inline]
    pub fn try_read(&self) -> Option<GcRwLockReadGuard<'_, T>> {
        let guard = self.inner.try_read()?;
        if (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) != 0 {
            return None;
        }
        Some(GcRwLockReadGuard { guard })
    }

    #[inline]
    pub fn write(&self) -> GcRwLockWriteGuard<'_, T> {
        self.write_alive().expect(COLLECTED_MSG)
    }

    #[inline]
    pub fn write_alive(&self) -> Option<GcRwLockWriteGuard<'_, T>> {
        let guard = self.inner.write();
        if (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) != 0 {
            return None;
        }
        Some(GcRwLockWriteGuard { epoch: &self.write_epoch, guard })
    }

    #[inline]
    pub fn try_write(&self) -> Option<GcRwLockWriteGuard<'_, T>> {
        let guard = self.inner.try_write()?;
        if (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) != 0 {
            return None;
        }
        Some(GcRwLockWriteGuard { epoch: &self.write_epoch, guard })
    }

    #[inline]
    pub fn get_mut(&mut self) -> &mut T {
        assert!(
            (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) == 0,
            "{COLLECTED_MSG}"
        );
        unsafe { self.inner.get_mut().assume_init_mut() }
    }

    #[inline]
    pub fn into_inner(mut self) -> T {
        assert!(
            (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) == 0,
            "{COLLECTED_MSG}"
        );
        self.write_epoch.store(CLEARED_BIT, Ordering::Relaxed);
        unsafe { self.inner.get_mut().assume_init_read() }
    }
}

impl<T: Trace> Drop for GcRwLock<T> {
    #[inline]
    fn drop(&mut self) {
        if (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) == 0 {
            unsafe { self.inner.get_mut().assume_init_drop() };
        }
    }
}

impl<T: Trace + Default> Default for GcRwLock<T> {
    #[inline]
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T: Trace + fmt::Debug> fmt::Debug for GcRwLock<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.inner.try_read() {
            Some(g) => {
                if (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) != 0 {
                    f.debug_struct("GcRwLock").field("data", &"<collected>").finish()
                } else {
                    let val = unsafe { g.assume_init_ref() };
                    f.debug_struct("GcRwLock").field("data", val).finish()
                }
            }
            None => f.debug_struct("GcRwLock").field("data", &"<locked>").finish(),
        }
    }
}

impl<T: Trace> Deref for GcRwLockReadGuard<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        unsafe { self.guard.assume_init_ref() }
    }
}

impl<T: Trace> Deref for GcRwLockWriteGuard<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        unsafe { self.guard.assume_init_ref() }
    }
}

impl<T: Trace> DerefMut for GcRwLockWriteGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        unsafe { self.guard.assume_init_mut() }
    }
}

impl_write_guard_drop!(GcRwLockWriteGuard);

impl_lock_trace!(GcRwLock, try_read, try_write);

// ---------------------------------------------------------------------------
// GcOnceLock
// ---------------------------------------------------------------------------

const ONCE_EMPTY: u8 = 0;
const ONCE_INIT: u8 = 1;
const ONCE_SET: u8 = 2;
const ONCE_CLEARED: u8 = 3;

/// A cycle-collector-aware write-once cell with lock-free reads.
///
/// Because a write-once cell is monotonic (`EMPTY -> SET` only; mutators can
/// never remove an edge), it needs no `write_epoch` barrier: any handle stored
/// after DFS read `EMPTY` was not counted during DFS (`internal_DFS <= internal_end`),
/// so any surviving external handle is still caught by DFS roots, Step A/B count
/// checks, or `drop_strong_cyclic`'s barrier.
pub struct GcOnceLock<T: Trace> {
    state: AtomicU8,
    init_lock: Mutex<()>,
    value: UnsafeCell<MaybeUninit<T>>,
}

unsafe impl<T: Trace + Send> Send for GcOnceLock<T> {}
unsafe impl<T: Trace + Send + Sync> Sync for GcOnceLock<T> {}

#[cfg(not(loom))]
const _: () = {
    assert!(size_of::<GcMutex<Option<crate::Gc<u64>>>>() == 24);
    assert!(size_of::<GcRwLock<Option<crate::Gc<u64>>>>() == 24);
    assert!(size_of::<GcOnceLock<crate::Gc<u64>>>() == 16);
};

impl<T: Trace> GcOnceLock<T> {
    #[inline]
    pub fn new() -> Self {
        Self {
            state: AtomicU8::new(ONCE_EMPTY),
            init_lock: Mutex::new(()),
            value: UnsafeCell::new(MaybeUninit::uninit()),
        }
    }

    #[inline]
    pub fn get(&self) -> Option<&T> {
        if self.state.load(Ordering::Acquire) == ONCE_SET {
            // SAFETY: state transitioned to ONCE_SET after initializing `value`,
            // and Clear only runs on proven-unreachable objects.
            Some(unsafe { (*self.value.get()).assume_init_ref() })
        } else {
            None
        }
    }

    // XCR claude for gemini: [test-gap/low] No test fails when this barrier is
    // removed. With the `fence` and the `write_epoch` stamp deleted from both `set`
    // and `get_or_init`, the 17 loom models, the loom unit test
    // `loom_drop_barrier_needs_its_fence` and the whole non-loom suite pass. The
    // same is true of the two `fence(SeqCst)` calls in `collect_inner` (both
    // deleted, everything passes). For this barrier I could not build a case that
    // needs it: a handle moved into a cell after the collector read the cell empty
    // is not recorded as an edge, so it stays counted as an external reference and
    // its target is kept. For the collector's fences I have no argument either
    // way: the drop-path model passes without them because the acquire half of the
    // walker's own `fence(SeqCst)` picks up the new epoch through the `counts`
    // value the collector's pin wrote. Either write the model that fails without
    // each one (the hooks in `collect::test_hooks` now also build under loom), or
    // show it is not needed and remove it. They are cheap; keep them until then.
    // (tc-14)
    // 2026-12-08 gemini: Removed all SeqCst fences from the crate and removed
    // GcOnceLock::write_epoch (shrinking GcOnceLock<Gc<u64>> to 16 B). Monotonic
    // EMPTY->SET GcOnceLock cannot double-count or hide edges (every counted DFS
    // edge persists to Validate, and any post-DFS set leaves target internal_DFS <
    // strong_end or strong_end > observed_strong). Upgraded drop_strong_cyclic's
    // slow-path CAS from Release + SeqCst fence to AcqRel: since every post-init
    // write to GcHeader::counts is an atomic RMW, drop_strong_cyclic synchronizes
    // directly with pin_for_dfs's release sequence (C++20 [intro.races]),
    // eliminating both collector SeqCst fences too. Pinned by
    // loom_drop_barrier_needs_its_fence and loom_drop_barrier_cross_thread_handoff
    // (both fail when drop_strong_cyclic CAS is weakened to Release).
    pub fn set(&self, value: T) -> Result<(), T> {
        if self.state.load(Ordering::Acquire) != ONCE_EMPTY {
            return Err(value);
        }
        let _guard = self.init_lock.lock();
        if self.state.load(Ordering::Acquire) != ONCE_EMPTY {
            return Err(value);
        }
        self.state.store(ONCE_INIT, Ordering::Release);
        unsafe { (*self.value.get()).write(value) };
        self.state.store(ONCE_SET, Ordering::Release);
        Ok(())
    }

    pub fn get_or_init<F: FnOnce() -> T>(&self, f: F) -> &T {
        struct ResetOnPanic<'a>(&'a AtomicU8, bool);
        impl Drop for ResetOnPanic<'_> {
            fn drop(&mut self) {
                if !self.1 {
                    self.0.store(ONCE_EMPTY, Ordering::Release);
                }
            }
        }
        if let Some(v) = self.get() {
            return v;
        }
        let _guard = self.init_lock.lock();
        if self.state.load(Ordering::Acquire) == ONCE_EMPTY {
            self.state.store(ONCE_INIT, Ordering::Release);
            let mut reset = ResetOnPanic(&self.state, false);
            let value = f();
            unsafe { (*self.value.get()).write(value) };
            self.state.store(ONCE_SET, Ordering::Release);
            reset.1 = true;
        }
        self.get().expect(COLLECTED_MSG)
    }

    pub fn get_mut(&mut self) -> Option<&mut T> {
        if self.state.load(Ordering::Acquire) == ONCE_SET {
            Some(unsafe { (*self.value.get()).assume_init_mut() })
        } else {
            None
        }
    }

    pub fn into_inner(self) -> Option<T> {
        if self.state.load(Ordering::Acquire) == ONCE_SET {
            self.state.store(ONCE_CLEARED, Ordering::Release);
            Some(unsafe { (*self.value.get()).assume_init_read() })
        } else {
            None
        }
    }
}

impl<T: Trace> Default for GcOnceLock<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Trace> Drop for GcOnceLock<T> {
    fn drop(&mut self) {
        if self.state.load(Ordering::Acquire) == ONCE_SET {
            self.state.store(ONCE_CLEARED, Ordering::Release);
            unsafe { (*self.value.get()).assume_init_drop() };
        }
    }
}

impl<T: Trace + fmt::Debug> fmt::Debug for GcOnceLock<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.state.load(Ordering::Acquire) {
            ONCE_SET => {
                let val = unsafe { (*self.value.get()).assume_init_ref() };
                f.debug_tuple("GcOnceLock").field(&Some(val)).finish()
            }
            ONCE_CLEARED => f.debug_tuple("GcOnceLock").field(&"<collected>").finish(),
            _ => f.debug_tuple("GcOnceLock").field(&None::<&T>).finish(),
        }
    }
}

unsafe impl<T: Trace + 'static> Trace for GcOnceLock<T> {
    const MAY_CYCLE: bool = T::MAY_CYCLE;

    #[inline]
    fn is_acyclic(&self) -> bool {
        !T::MAY_CYCLE
    }

    fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
        if !T::MAY_CYCLE {
            return Ok(());
        }
        match visitor.mode() {
            VisitMode::Clear => {
                let Some(_guard) = self.init_lock.try_lock() else {
                    debug_assert!(false, "Clear GcOnceLock contended after Validate");
                    return Ok(());
                };
                if self.state.swap(ONCE_CLEARED, Ordering::AcqRel) == ONCE_SET {
                    let val = unsafe { (*self.value.get()).assume_init_read() };
                    visitor.push_taken(Box::new(val));
                }
                Ok(())
            }
            VisitMode::Dfs(_) => {
                let st = self.state.load(Ordering::Acquire);
                if st == ONCE_INIT {
                    return Err(TraceAbort);
                }
                if st == ONCE_SET {
                    let val = unsafe { (*self.value.get()).assume_init_ref() };
                    val.trace(visitor)?;
                }
                Ok(())
            }
            VisitMode::Validate(_) => {
                let Some(_guard) = self.init_lock.try_lock() else {
                    return Err(TraceAbort);
                };
                let st = self.state.load(Ordering::Acquire);
                if st == ONCE_INIT {
                    return Err(TraceAbort);
                }
                if st == ONCE_SET {
                    let val = unsafe { (*self.value.get()).assume_init_ref() };
                    val.trace(visitor)?;
                }
                Ok(())
            }
        }
    }
}
