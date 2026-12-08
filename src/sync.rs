//! Synchronization primitives abstracted over `parking_lot`/`std` and `loom`.

#[cfg(not(loom))]
pub(crate) use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering, fence};

#[cfg(loom)]
pub(crate) use loom::sync::atomic::{AtomicU64, AtomicUsize, Ordering, fence};

#[cfg(not(loom))]
pub(crate) use std::thread::yield_now;

#[cfg(loom)]
pub(crate) use loom::thread::yield_now;

#[cfg(not(loom))]
#[inline]
pub(crate) fn fetch_max_u64(a: &AtomicU64, val: u64, order: Ordering) -> u64 {
    let cur = a.load(Ordering::Acquire);
    if cur >= val {
        return cur;
    }
    a.fetch_max(val, order)
}

#[cfg(loom)]
#[inline]
pub(crate) fn fetch_max_u64(a: &AtomicU64, val: u64, order: Ordering) -> u64 {
    let mut cur = a.load(Ordering::Acquire);
    loop {
        if cur >= val {
            return cur;
        }
        match a.compare_exchange_weak(cur, val, order, Ordering::Acquire) {
            Ok(prev) => return prev,
            Err(next) => cur = next,
        }
    }
}

#[cfg(not(loom))]
mod locks {
    pub(crate) use parking_lot::{
        Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard,
    };

    pub(crate) struct Condvar(parking_lot::Condvar);

    impl Condvar {
        pub(crate) const fn new() -> Self {
            Self(parking_lot::Condvar::new())
        }

        pub(crate) fn wait_while<T>(
            &self,
            mutex: &Mutex<T>,
            mut pred: impl FnMut(&mut T) -> bool,
        ) {
            let mut guard = mutex.lock();
            while pred(&mut *guard) {
                self.0.wait(&mut guard);
            }
        }

        pub(crate) fn notify_all(&self) {
            self.0.notify_all();
        }
    }
}

#[cfg(loom)]
mod locks {
    use loom::sync;
    use std::{fmt, sync::TryLockError};

    pub(crate) struct Mutex<T>(sync::Mutex<T>);

    pub(crate) type MutexGuard<'a, T> = sync::MutexGuard<'a, T>;

    impl<T> Mutex<T> {
        pub(crate) fn new(val: T) -> Self {
            Self(sync::Mutex::new(val))
        }

        pub(crate) fn lock(&self) -> MutexGuard<'_, T> {
            self.0.lock().unwrap()
        }

        pub(crate) fn try_lock(&self) -> Option<MutexGuard<'_, T>> {
            match self.0.try_lock() {
                Ok(g) => Some(g),
                Err(TryLockError::WouldBlock) => None,
                Err(TryLockError::Poisoned(p)) => Some(p.into_inner()),
            }
        }

        pub(crate) fn into_inner(self) -> T {
            self.0.into_inner().unwrap()
        }

        pub(crate) fn get_mut(&mut self) -> &mut T {
            self.0.get_mut().unwrap()
        }
    }

    impl<T: fmt::Debug> fmt::Debug for Mutex<T> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            fmt::Debug::fmt(&self.0, f)
        }
    }

    pub(crate) struct Condvar(sync::Condvar);

    impl Condvar {
        pub(crate) fn new() -> Self {
            Self(sync::Condvar::new())
        }

        pub(crate) fn wait_while<T>(
            &self,
            mutex: &Mutex<T>,
            mut pred: impl FnMut(&mut T) -> bool,
        ) {
            let mut guard = mutex.lock();
            while pred(&mut *guard) {
                guard = self.0.wait(guard).unwrap();
            }
        }

        pub(crate) fn notify_all(&self) {
            self.0.notify_all();
        }
    }

    pub(crate) struct RwLock<T>(sync::RwLock<T>);

    pub(crate) type RwLockReadGuard<'a, T> = sync::RwLockReadGuard<'a, T>;
    pub(crate) type RwLockWriteGuard<'a, T> = sync::RwLockWriteGuard<'a, T>;

    impl<T> RwLock<T> {
        pub(crate) fn new(val: T) -> Self {
            Self(sync::RwLock::new(val))
        }

        pub(crate) fn read(&self) -> RwLockReadGuard<'_, T> {
            self.0.read().unwrap()
        }

        pub(crate) fn write(&self) -> RwLockWriteGuard<'_, T> {
            self.0.write().unwrap()
        }

        pub(crate) fn try_read(&self) -> Option<RwLockReadGuard<'_, T>> {
            match self.0.try_read() {
                Ok(g) => Some(g),
                Err(TryLockError::WouldBlock) => None,
                Err(TryLockError::Poisoned(p)) => Some(p.into_inner()),
            }
        }

        pub(crate) fn try_write(&self) -> Option<RwLockWriteGuard<'_, T>> {
            match self.0.try_write() {
                Ok(g) => Some(g),
                Err(TryLockError::WouldBlock) => None,
                Err(TryLockError::Poisoned(p)) => Some(p.into_inner()),
            }
        }

        pub(crate) fn into_inner(self) -> T {
            self.0.into_inner().unwrap()
        }

        pub(crate) fn get_mut(&mut self) -> &mut T {
            self.0.get_mut().unwrap()
        }
    }

    impl<T: fmt::Debug> fmt::Debug for RwLock<T> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            fmt::Debug::fmt(&self.0, f)
        }
    }
}

pub(crate) use locks::{
    Condvar, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard,
};
