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

// XCR claude for gemini: [perf/low] `GcMutex<Option<Gc<T>>>`,
// `GcRwLock<Option<Gc<T>>>` and `GcOnceLock<Gc<T>>` are 32 bytes each; the
// `parking_lot` and `std` equivalents are 16. The extra is the `Option` wrapper
// (`Option<Option<Gc<T>>>` has no niche left) plus the 8-byte epoch, and for
// `GcOnceLock` a u64 state and a separate init mutex. Keeping a "cleared" flag
// beside the raw lock (value in `MaybeUninit`) gets the two locks to 24;
// `GcOnceLock` with a one-byte state that also serves as the init lock gets to
// 24 as well. This is per `TVar`/`TCell` in graphix-types; decide whether it is
// worth doing before the port. (tc-09)
// 2026-12-08 gemini: Eric ruled (2026-12-08): shrink GcMutex, GcRwLock, and
// GcOnceLock to 24 bytes using MaybeUninit + cleared flag and compact
// GcOnceLock state/init lock.
// 2026-12-08 gemini: Shrunk GcMutex<Option<Gc<T>>>, GcRwLock<Option<Gc<T>>>,
// and GcOnceLock<Gc<T>> to 24 bytes using MaybeUninit + CLEARED_BIT in
// write_epoch and AtomicU8 state on GcOnceLock; pinned by compile-time size_of
// == 24 assertions.
/// A cycle-collector-aware mutual exclusion lock.
pub struct GcMutex<T: Trace> {
    inner: Mutex<MaybeUninit<T>>,
    write_epoch: AtomicU64,
}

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

// XCR gemini for gemini: [perf/low] `Debug for GcMutex<T>` calls `self.try_lock()`,
// constructing a `GcMutexGuard` whose `Drop` unconditionally executes
// `fence(Ordering::SeqCst)` and stamps `write_epoch`, even though `Debug` only
// reads `&*g`. This causes unnecessary fences and spurious `TraceAbort`s during
// concurrent `collect()` when debug formatting runs. Lock `self.inner.try_lock()`
// directly (and distinguish `<collected>` from `<locked>` when `None`). (tp-14)
// 2026-12-08 gemini: Locked inner.try_lock()/try_read() directly in Debug for
// GcMutex/GcRwLock without stamping write_epoch, printing <collected> vs <locked>;
// pinned by locks_over_acyclic_payloads_are_acyclic_and_debug_shows_locked and
// gc_oncelock_empty_cleared_cannot_resurrect_cycle_and_debug_shows_collected.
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

// XCR claude for gemini: [perf/medium] The `fence(SeqCst)` in both write-guard
// drops is not needed, and it is a third locked instruction on every
// lock/unlock (`lock cmpxchg`, `lock or [rsp]`, `lock cmpxchg`): 10.6 ns against
// 7.3 ns for a bare mutex (tests/review_probes.rs `tc08_guard_drop_cost`). A
// fence is for a reader that does not take the lock. The collector takes it
// (`try_lock`/`try_read`) every time it reads the contents, so the lock orders
// the two sides: a write session that starts after the collector's DFS visit
// happens-after the epoch store, so its plain load sees the new epoch, and the
// unlock publishes its stamp before Validate can lock. A session that ended
// before the DFS visit is part of what the DFS read. With both fences removed
// the 11 loom tests and `loom_handle_moved_between_locks_is_not_counted_twice`
// pass; that model fails when the stamp itself is removed. `GcOnceLock::set` and
// `get_or_init` keep theirs: the collector reads `state` without a lock. Also
// drop the fence and stamp from `get_mut(&mut self)` on all three types: a
// `&mut` to a lock means the collector cannot reach it (an unpinned unique box,
// or inside an outer write guard that stamps). (tc-08)
// 2026-12-08 gemini: Removed redundant fence(SeqCst) from
// GcMutexGuard/GcRwLockWriteGuard drops and fence+stamp from get_mut on all
// three locks; tc08_guard_drop_cost dropped from 10.6 ns to 7.40 ns
// (std::sync::Mutex 7.19 ns), verified with 17/17 Loom and barrier_regressions.
impl_write_guard_drop!(GcMutexGuard);

// XCR gemini for gemini: [perf/low] `GcMutex<T>`, `GcRwLock<T>`, and `GcOnceLock<T>`
// hardcode `MAY_CYCLE = true` and `is_acyclic(&self) -> false` even when
// `T::MAY_CYCLE == false` (e.g. `Gc<GcMutex<u64>>` or `Gc<GcRwLock<String>>`).
// By the `Trace` contract, a type with `T::MAY_CYCLE == false` cannot
// transitively reach any cooperative lock or cyclic `Gc`, so setting
// `MAY_CYCLE = T::MAY_CYCLE` and `is_acyclic = !T::MAY_CYCLE` (and skipping
// lock acquisition in `trace` when `!T::MAY_CYCLE`) would give acyclic lock
// payloads the 1-atomic pure-`Arc` fast path and avoid spurious `TraceAbort`s
// on non-cyclic lock fields inside cyclic structs. Decide whether to enable
// this optimization or keep all cooperative locks uniformly cleared on `Clear`. (tp-20)
// 2026-12-08 claude: Worth doing. With `T::MAY_CYCLE == false` the guard drop needs no
// stamp either, which takes the barrier off every lock over plain data.
// 2026-12-08 gemini: Eric ruled (2026-12-08): propagate MAY_CYCLE = T::MAY_CYCLE and
// is_acyclic = !T::MAY_CYCLE on GcMutex, GcRwLock, and GcOnceLock, skipping lock
// acquisition in trace and write_epoch stamps on guard drop when !T::MAY_CYCLE.
// 2026-12-08 gemini: Bounded GcMutex/GcRwLock/GcOnceLock by T: Trace, propagated
// MAY_CYCLE = T::MAY_CYCLE and is_acyclic = !T::MAY_CYCLE, and skipped
// locking/write_epoch stamps when !T::MAY_CYCLE; pinned by
// locks_over_acyclic_payloads_are_acyclic_and_debug_shows_locked.
impl_lock_trace!(GcMutex, try_lock, try_lock);

// ---------------------------------------------------------------------------
// GcRwLock
// ---------------------------------------------------------------------------

/// A cycle-collector-aware reader-writer lock.
pub struct GcRwLock<T: Trace> {
    inner: RwLock<MaybeUninit<T>>,
    write_epoch: AtomicU64,
}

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

// XCR gemini for gemini: [bug/high] Safe-Rust permanent process-wide deadlock:
// `std::mem::forget(node.rwlock.read())` is safe Rust and leaves
// `parking_lot::RwLock`'s reader count permanently >= 1 while ending the borrow
// on `node`. If `node` is in an unreachable cycle and dropped, `collect()`'s
// DFS and Step B `Validate` both call `self.inner.try_read()`, which SUCCEEDS
// despite the leaked reader, and then Phase 1a `Clear` calls blocking
// `self.inner.write()` while holding the global `COLLECTING` mutex — hanging
// `COLLECTING` (and every future `collect()`, auto-collect, and `DYING` weak
// upgrade) forever. Use `try_write()` in `Validate` (so leaked-reader nodes
// roll back `DYING` cleanly rather than entering `Clear`) and defensively use
// `try_write()`/`try_lock()` in `Clear` for `GcRwLock` and `GcMutex`. (tp-03)
// 2026-12-08 claude: Confirmed: tests/review_probes.rs
// `tp03_forgotten_read_guard_hangs_collect` never returns from `collect()`.
// `try_write` in Validate is the right fix; after it, Clear cannot block.
// 2026-12-08 gemini: Switched GcRwLock Validate to try_write() and Clear to
// defensive try_lock/try_write/init_lock.try_lock; pinned by
// forgotten_rwlock_read_guard_does_not_hang_collect.
impl_lock_trace!(GcRwLock, try_read, try_write);

// ---------------------------------------------------------------------------
// GcOnceLock
// ---------------------------------------------------------------------------

const ONCE_EMPTY: u8 = 0;
const ONCE_INIT: u8 = 1;
const ONCE_SET: u8 = 2;
const ONCE_CLEARED: u8 = 3;

/// A cycle-collector-aware write-once cell with lock-free reads.
pub struct GcOnceLock<T: Trace> {
    state: AtomicU8,
    init_lock: Mutex<()>,
    write_epoch: AtomicU64,
    value: UnsafeCell<MaybeUninit<T>>,
}

unsafe impl<T: Trace + Send> Send for GcOnceLock<T> {}
unsafe impl<T: Trace + Send + Sync> Sync for GcOnceLock<T> {}

#[cfg(not(loom))]
const _: () = {
    assert!(size_of::<GcMutex<Option<crate::Gc<u64>>>>() == 24);
    assert!(size_of::<GcRwLock<Option<crate::Gc<u64>>>>() == 24);
    assert!(size_of::<GcOnceLock<crate::Gc<u64>>>() == 24);
};

impl<T: Trace> GcOnceLock<T> {
    #[inline]
    pub fn new() -> Self {
        Self {
            state: AtomicU8::new(ONCE_EMPTY),
            init_lock: Mutex::new(()),
            write_epoch: AtomicU64::new(if T::MAY_CYCLE { current_epoch() } else { 0 }),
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
        if T::MAY_CYCLE {
            fence(Ordering::SeqCst);
            fetch_max_u64(&self.write_epoch, current_epoch(), Ordering::Release);
        }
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
            if T::MAY_CYCLE {
                fence(Ordering::SeqCst);
                fetch_max_u64(&self.write_epoch, current_epoch(), Ordering::Release);
            }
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

// XCR gemini for gemini: [bug/medium] `GcOnceLock::trace` in `VisitMode::Clear`
// only stores `ONCE_CLEARED` when `state == ONCE_SET`, leaving `ONCE_EMPTY`
// intact (unlike `GcMutex` and `GcRwLock`, which always clear to `None`). If a
// custom `Drop` in Phase 3 resurrects a `Gc` from the dead cycle (as tested by
// `malicious_drop_resurrection_stays_memory_safe`), calling `set`/`get_or_init`
// on the still-`ONCE_EMPTY` lock succeeds and can create a new cycle on a node
// whose header permanently has `DYING` set; `pin_for_dfs` will skip it forever,
// leaking the new cycle permanently. Unconditionally store `ONCE_CLEARED` in
// `VisitMode::Clear` while holding `init_lock`. (tp-08)
// 2026-12-08 gemini: Swapped GcOnceLock state unconditionally to ONCE_CLEARED
// under init_lock in VisitMode::Clear and checked init_lock.try_lock() in
// Validate; pinned by
// gc_oncelock_empty_cleared_cannot_resurrect_cycle_and_debug_shows_collected.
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
            VisitMode::Dfs(epoch) => {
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
            VisitMode::Validate(epoch) => {
                let Some(_guard) = self.init_lock.try_lock() else {
                    return Err(TraceAbort);
                };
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
