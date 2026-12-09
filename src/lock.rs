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
///
/// Use `GcMutex` instead of `std::sync::Mutex` or `parking_lot::Mutex` inside
/// types stored in [`Gc`](crate::Gc) or [`ThinGc`](crate::ThinGc) whenever the
/// guarded value can hold cycle-collected references. Writes stamp an internal
/// epoch barrier so concurrent cycle collection never clears a live lock.
///
/// When the collector reclaims an unreachable cycle, it marks the cycle's
/// cooperative locks cleared and moves their values out to break the cycle.
/// Normal reachable code can never observe a cleared lock; only a custom `Drop`
/// running while a cycle tears down can, in which case [`lock`](Self::lock)
/// panics and [`lock_alive`](Self::lock_alive) returns `None`.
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
    /// Create a new unlocked `GcMutex` containing `value`.
    #[inline]
    pub fn new(value: T) -> Self {
        Self {
            inner: Mutex::new(MaybeUninit::new(value)),
            write_epoch: AtomicU64::new(if T::MAY_CYCLE { current_epoch() } else { 0 }),
        }
    }

    /// Acquire the mutex, blocking until it is available.
    ///
    /// # Panics
    /// Panics if this lock was already cleared during collection of an
    /// unreachable cycle (observable only from a custom `Drop`). Use
    /// [`lock_alive`](Self::lock_alive) inside `Drop` if the lock may belong to
    /// a cycle being torn down.
    #[inline]
    pub fn lock(&self) -> GcMutexGuard<'_, T> {
        self.lock_alive().expect(COLLECTED_MSG)
    }

    /// Acquire the mutex, returning `None` if it was cleared during cycle
    /// collection.
    #[inline]
    pub fn lock_alive(&self) -> Option<GcMutexGuard<'_, T>> {
        let guard = self.inner.lock();
        if (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) != 0 {
            return None;
        }
        Some(GcMutexGuard { epoch: &self.write_epoch, guard })
    }

    /// Attempt to acquire the mutex without blocking.
    ///
    /// Returns `None` if the mutex is currently locked or has been cleared
    /// during cycle collection.
    #[inline]
    pub fn try_lock(&self) -> Option<GcMutexGuard<'_, T>> {
        let guard = self.inner.try_lock()?;
        if (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) != 0 {
            return None;
        }
        Some(GcMutexGuard { epoch: &self.write_epoch, guard })
    }

    /// Return a mutable reference to the inner value without locking, since
    /// `&mut self` guarantees exclusive access.
    ///
    /// # Panics
    /// Panics if this lock was already cleared during cycle collection.
    #[inline]
    pub fn get_mut(&mut self) -> &mut T {
        assert!(
            (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) == 0,
            "{COLLECTED_MSG}"
        );
        unsafe { self.inner.get_mut().assume_init_mut() }
    }

    /// Consume the mutex and return the contained value.
    ///
    /// # Panics
    /// Panics if this lock was already cleared during cycle collection.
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
///
/// Allows multiple concurrent readers or a single writer while coordinating
/// with the cycle collector via an epoch barrier on writes. As with
/// [`GcMutex`], locks belonging to an unreachable cycle are cleared during
/// cycle collection; [`read`](Self::read) and [`write`](Self::write) panic only
/// if called from a custom `Drop` on an already-cleared lock, whereas
/// [`read_alive`](Self::read_alive) and [`write_alive`](Self::write_alive)
/// return `None`.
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
    /// Create a new unlocked `GcRwLock` containing `value`.
    #[inline]
    pub fn new(value: T) -> Self {
        Self {
            inner: RwLock::new(MaybeUninit::new(value)),
            write_epoch: AtomicU64::new(if T::MAY_CYCLE { current_epoch() } else { 0 }),
        }
    }

    /// Acquire shared read access, blocking until no writer holds the lock.
    ///
    /// # Panics
    /// Panics if this lock was already cleared during cycle collection
    /// (observable only from a custom `Drop`).
    #[inline]
    pub fn read(&self) -> GcRwLockReadGuard<'_, T> {
        self.read_alive().expect(COLLECTED_MSG)
    }

    /// Acquire shared read access, returning `None` if this lock was cleared
    /// during cycle collection.
    #[inline]
    pub fn read_alive(&self) -> Option<GcRwLockReadGuard<'_, T>> {
        let guard = self.inner.read();
        if (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) != 0 {
            return None;
        }
        Some(GcRwLockReadGuard { guard })
    }

    /// Attempt to acquire shared read access without blocking.
    ///
    /// Returns `None` if a writer holds the lock or if it was cleared during
    /// cycle collection.
    #[inline]
    pub fn try_read(&self) -> Option<GcRwLockReadGuard<'_, T>> {
        let guard = self.inner.try_read()?;
        if (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) != 0 {
            return None;
        }
        Some(GcRwLockReadGuard { guard })
    }

    /// Acquire exclusive write access, blocking until all readers and writers
    /// release the lock.
    ///
    /// # Panics
    /// Panics if this lock was already cleared during cycle collection
    /// (observable only from a custom `Drop`).
    #[inline]
    pub fn write(&self) -> GcRwLockWriteGuard<'_, T> {
        self.write_alive().expect(COLLECTED_MSG)
    }

    /// Acquire exclusive write access, returning `None` if this lock was
    /// cleared during cycle collection.
    #[inline]
    pub fn write_alive(&self) -> Option<GcRwLockWriteGuard<'_, T>> {
        let guard = self.inner.write();
        if (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) != 0 {
            return None;
        }
        Some(GcRwLockWriteGuard { epoch: &self.write_epoch, guard })
    }

    /// Attempt to acquire exclusive write access without blocking.
    ///
    /// Returns `None` if the lock is currently held or was cleared during cycle
    /// collection.
    #[inline]
    pub fn try_write(&self) -> Option<GcRwLockWriteGuard<'_, T>> {
        let guard = self.inner.try_write()?;
        if (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) != 0 {
            return None;
        }
        Some(GcRwLockWriteGuard { epoch: &self.write_epoch, guard })
    }

    /// Return a mutable reference to the inner value without locking, since
    /// `&mut self` guarantees exclusive access.
    ///
    /// # Panics
    /// Panics if this lock was already cleared during cycle collection.
    #[inline]
    pub fn get_mut(&mut self) -> &mut T {
        assert!(
            (self.write_epoch.load(Ordering::Acquire) & CLEARED_BIT) == 0,
            "{COLLECTED_MSG}"
        );
        unsafe { self.inner.get_mut().assume_init_mut() }
    }

    /// Consume the lock and return the contained value.
    ///
    /// # Panics
    /// Panics if this lock was already cleared during cycle collection.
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
/// so any surviving external handle is still caught by DFS roots, validation count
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
    /// Create a new empty `GcOnceLock`.
    #[inline]
    pub fn new() -> Self {
        Self {
            state: AtomicU8::new(ONCE_EMPTY),
            init_lock: Mutex::new(()),
            value: UnsafeCell::new(MaybeUninit::uninit()),
        }
    }

    /// Return a reference to the initialized value, or `None` if empty or
    /// cleared during cycle collection.
    ///
    /// Lock-free (a single `Acquire` load).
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

    /// Initialize the cell with `value`.
    ///
    /// # Errors
    /// Returns `Err(value)` if the cell was already initialized or cleared
    /// during cycle collection.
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

    /// Return a reference to the contained value, initializing it with `f` if
    /// the cell is currently empty.
    ///
    /// If `f` panics, the cell remains empty so a later call can retry.
    ///
    /// # Panics
    /// Panics if `f` panics or if this cell was already cleared during cycle
    /// collection (observable only from a custom `Drop`).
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

    /// Return a mutable reference to the initialized value, or `None` if empty
    /// or cleared during cycle collection.
    pub fn get_mut(&mut self) -> Option<&mut T> {
        if self.state.load(Ordering::Acquire) == ONCE_SET {
            Some(unsafe { (*self.value.get()).assume_init_mut() })
        } else {
            None
        }
    }

    /// Consume the cell and return the initialized value, or `None` if empty or
    /// cleared during cycle collection.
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
