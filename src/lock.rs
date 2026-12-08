//! Cooperative interior-mutability primitives: [`GcMutex`], [`GcRwLock`], and
//! [`GcOnceLock`].
//!
//! Every write stamps `write_epoch` across a `SeqCst` fence before releasing the
//! lock, and the collector breaks unreachable cycles by taking the inner `Option<T>`
//! out of dead locks before releasing the collector lock.

use crate::{
    collect::{VisitMode, Visitor, current_epoch},
    sync::{
        AtomicU64, Mutex, MutexGuard, Ordering, RwLock, RwLockReadGuard,
        RwLockWriteGuard, fence, fetch_max_u64,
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

// ---------------------------------------------------------------------------
// GcMutex
// ---------------------------------------------------------------------------

/// A cycle-collector-aware mutual exclusion lock.
pub struct GcMutex<T> {
    inner: Mutex<Option<T>>,
    write_epoch: AtomicU64,
}

/// RAII guard for [`GcMutex`]. Stamps `write_epoch` before releasing the lock.
pub struct GcMutexGuard<'a, T> {
    epoch: &'a AtomicU64,
    guard: MutexGuard<'a, Option<T>>,
}

impl<T> GcMutex<T> {
    #[inline]
    pub fn new(value: T) -> Self {
        Self {
            inner: Mutex::new(Some(value)),
            write_epoch: AtomicU64::new(current_epoch()),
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
        if guard.is_none() {
            return None;
        }
        Some(GcMutexGuard { epoch: &self.write_epoch, guard })
    }

    /// Attempt to lock without blocking. Returns `None` if contended or cleared.
    #[inline]
    pub fn try_lock(&self) -> Option<GcMutexGuard<'_, T>> {
        let guard = self.inner.try_lock()?;
        if guard.is_none() {
            return None;
        }
        Some(GcMutexGuard { epoch: &self.write_epoch, guard })
    }

    #[inline]
    pub fn get_mut(&mut self) -> &mut T {
        fence(Ordering::SeqCst);
        fetch_max_u64(&self.write_epoch, current_epoch(), Ordering::Release);
        self.inner.get_mut().as_mut().expect(COLLECTED_MSG)
    }

    #[inline]
    pub fn into_inner(self) -> T {
        self.inner.into_inner().expect(COLLECTED_MSG)
    }
}

impl<T: Default> Default for GcMutex<T> {
    #[inline]
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T: fmt::Debug> fmt::Debug for GcMutex<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.try_lock() {
            Some(g) => f.debug_struct("GcMutex").field("data", &*g).finish(),
            None => f.debug_struct("GcMutex").field("data", &"<locked>").finish(),
        }
    }
}

impl<T> Deref for GcMutexGuard<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        self.guard.as_ref().expect(COLLECTED_MSG)
    }
}

impl<T> DerefMut for GcMutexGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        self.guard.as_mut().expect(COLLECTED_MSG)
    }
}

impl<T> Drop for GcMutexGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        // Runs BEFORE `self.guard` drops and releases the underlying mutex.
        fence(Ordering::SeqCst);
        let e = current_epoch();
        fetch_max_u64(self.epoch, e, Ordering::Release);
    }
}

unsafe impl<T: Trace + 'static> Trace for GcMutex<T> {
    const MAY_CYCLE: bool = true;

    #[inline]
    fn is_acyclic(&self) -> bool {
        false
    }

    fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
        match visitor.mode() {
            VisitMode::Clear => {
                if let Some(val) = self.inner.lock().take() {
                    visitor.push_taken(Box::new(val));
                }
                Ok(())
            }
            VisitMode::Dfs(epoch) | VisitMode::Validate(epoch) => {
                let Some(guard) = self.inner.try_lock() else {
                    return Err(TraceAbort);
                };
                if self.write_epoch.load(Ordering::Acquire) >= epoch {
                    return Err(TraceAbort);
                }
                if let Some(val) = &*guard {
                    val.trace(visitor)?;
                }
                Ok(())
            }
        }
    }
}

// ---------------------------------------------------------------------------
// GcRwLock
// ---------------------------------------------------------------------------

/// A cycle-collector-aware reader-writer lock.
pub struct GcRwLock<T> {
    inner: RwLock<Option<T>>,
    write_epoch: AtomicU64,
}

/// Shared read guard for [`GcRwLock`].
pub struct GcRwLockReadGuard<'a, T> {
    guard: RwLockReadGuard<'a, Option<T>>,
}

/// Exclusive write guard for [`GcRwLock`]. Stamps `write_epoch` before releasing
/// the lock.
pub struct GcRwLockWriteGuard<'a, T> {
    epoch: &'a AtomicU64,
    guard: RwLockWriteGuard<'a, Option<T>>,
}

impl<T> GcRwLock<T> {
    #[inline]
    pub fn new(value: T) -> Self {
        Self {
            inner: RwLock::new(Some(value)),
            write_epoch: AtomicU64::new(current_epoch()),
        }
    }

    #[inline]
    pub fn read(&self) -> GcRwLockReadGuard<'_, T> {
        self.read_alive().expect(COLLECTED_MSG)
    }

    #[inline]
    pub fn read_alive(&self) -> Option<GcRwLockReadGuard<'_, T>> {
        let guard = self.inner.read();
        if guard.is_none() {
            return None;
        }
        Some(GcRwLockReadGuard { guard })
    }

    #[inline]
    pub fn try_read(&self) -> Option<GcRwLockReadGuard<'_, T>> {
        let guard = self.inner.try_read()?;
        if guard.is_none() {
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
        if guard.is_none() {
            return None;
        }
        Some(GcRwLockWriteGuard { epoch: &self.write_epoch, guard })
    }

    #[inline]
    pub fn try_write(&self) -> Option<GcRwLockWriteGuard<'_, T>> {
        let guard = self.inner.try_write()?;
        if guard.is_none() {
            return None;
        }
        Some(GcRwLockWriteGuard { epoch: &self.write_epoch, guard })
    }

    #[inline]
    pub fn get_mut(&mut self) -> &mut T {
        fence(Ordering::SeqCst);
        fetch_max_u64(&self.write_epoch, current_epoch(), Ordering::Release);
        self.inner.get_mut().as_mut().expect(COLLECTED_MSG)
    }

    #[inline]
    pub fn into_inner(self) -> T {
        self.inner.into_inner().expect(COLLECTED_MSG)
    }
}

impl<T: Default> Default for GcRwLock<T> {
    #[inline]
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T: fmt::Debug> fmt::Debug for GcRwLock<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.try_read() {
            Some(g) => f.debug_struct("GcRwLock").field("data", &*g).finish(),
            None => f.debug_struct("GcRwLock").field("data", &"<locked>").finish(),
        }
    }
}

impl<T> Deref for GcRwLockReadGuard<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        self.guard.as_ref().expect(COLLECTED_MSG)
    }
}

impl<T> Deref for GcRwLockWriteGuard<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        self.guard.as_ref().expect(COLLECTED_MSG)
    }
}

impl<T> DerefMut for GcRwLockWriteGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        self.guard.as_mut().expect(COLLECTED_MSG)
    }
}

impl<T> Drop for GcRwLockWriteGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        // Runs BEFORE `self.guard` drops and releases the underlying write lock.
        fence(Ordering::SeqCst);
        let e = current_epoch();
        fetch_max_u64(self.epoch, e, Ordering::Release);
    }
}

unsafe impl<T: Trace + 'static> Trace for GcRwLock<T> {
    const MAY_CYCLE: bool = true;

    #[inline]
    fn is_acyclic(&self) -> bool {
        false
    }

    fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
        match visitor.mode() {
            VisitMode::Clear => {
                if let Some(val) = self.inner.write().take() {
                    visitor.push_taken(Box::new(val));
                }
                Ok(())
            }
            VisitMode::Dfs(epoch) | VisitMode::Validate(epoch) => {
                let Some(guard) = self.inner.try_read() else {
                    return Err(TraceAbort);
                };
                if self.write_epoch.load(Ordering::Acquire) >= epoch {
                    return Err(TraceAbort);
                }
                if let Some(val) = &*guard {
                    val.trace(visitor)?;
                }
                Ok(())
            }
        }
    }
}

// ---------------------------------------------------------------------------
// GcOnceLock
// ---------------------------------------------------------------------------

const ONCE_EMPTY: u64 = 0;
const ONCE_INIT: u64 = 1;
const ONCE_SET: u64 = 2;
const ONCE_CLEARED: u64 = 3;

/// A cycle-collector-aware write-once cell with lock-free reads.
pub struct GcOnceLock<T> {
    state: AtomicU64,
    write_epoch: AtomicU64,
    init_lock: Mutex<()>,
    value: UnsafeCell<MaybeUninit<T>>,
}

unsafe impl<T: Send> Send for GcOnceLock<T> {}
unsafe impl<T: Send + Sync> Sync for GcOnceLock<T> {}

impl<T> GcOnceLock<T> {
    #[inline]
    pub fn new() -> Self {
        Self {
            state: AtomicU64::new(ONCE_EMPTY),
            write_epoch: AtomicU64::new(current_epoch()),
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
        fence(Ordering::SeqCst);
        fetch_max_u64(&self.write_epoch, current_epoch(), Ordering::Release);
        self.state.store(ONCE_SET, Ordering::Release);
        Ok(())
    }

    pub fn get_or_init<F: FnOnce() -> T>(&self, f: F) -> &T {
        struct ResetOnPanic<'a>(&'a AtomicU64, bool);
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
            fence(Ordering::SeqCst);
            fetch_max_u64(&self.write_epoch, current_epoch(), Ordering::Release);
            self.state.store(ONCE_SET, Ordering::Release);
            reset.1 = true;
        }
        self.get().expect(COLLECTED_MSG)
    }

    pub fn get_mut(&mut self) -> Option<&mut T> {
        if self.state.load(Ordering::Acquire) == ONCE_SET {
            fence(Ordering::SeqCst);
            fetch_max_u64(&self.write_epoch, current_epoch(), Ordering::Release);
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

impl<T> Default for GcOnceLock<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Drop for GcOnceLock<T> {
    fn drop(&mut self) {
        if self.state.load(Ordering::Acquire) == ONCE_SET {
            self.state.store(ONCE_CLEARED, Ordering::Release);
            unsafe { (*self.value.get()).assume_init_drop() };
        }
    }
}

impl<T: fmt::Debug> fmt::Debug for GcOnceLock<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("GcOnceLock").field(&self.get()).finish()
    }
}

unsafe impl<T: Trace + 'static> Trace for GcOnceLock<T> {
    const MAY_CYCLE: bool = true;

    #[inline]
    fn is_acyclic(&self) -> bool {
        false
    }

    fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
        match visitor.mode() {
            VisitMode::Clear => {
                let _guard = self.init_lock.lock();
                if self.state.load(Ordering::Acquire) == ONCE_SET {
                    self.state.store(ONCE_CLEARED, Ordering::Release);
                    let val = unsafe { (*self.value.get()).assume_init_read() };
                    visitor.push_taken(Box::new(val));
                }
                Ok(())
            }
            VisitMode::Dfs(epoch) | VisitMode::Validate(epoch) => {
                let st = self.state.load(Ordering::Acquire);
                if st == ONCE_INIT {
                    return Err(TraceAbort);
                }
                if self.write_epoch.load(Ordering::Acquire) >= epoch {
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
