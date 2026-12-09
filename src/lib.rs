//! Thread-safe cycle-collecting reference-counted pointers with cooperative
//! interior mutability.
//!
//! `trashpit` provides 8-byte [`Gc<T>`] and [`ThinGc<H, T>`] pointers (plus weak
//! handles [`WeakGc<T>`] and [`WeakThinGc<H, T>`]) alongside cooperative locks
//! ([`GcMutex<T>`], [`GcRwLock<T>`], [`GcOnceLock<T>`]).
//!
//! Types implementing [`Trace`] must keep all interior mutability over `Gc`/`ThinGc`
//! inside `trashpit`'s cooperative locks and must not route cycles through
//! uncooperative shared pointers (`std::sync::Arc`, `triomphe::Arc`).
//!
//! # Automatic collection and `Drop`
//!
//! Dropping a cyclic `Gc` or `ThinGc` handle can trigger automatic cycle
//! collection synchronously on the dropping thread, running `Drop`
//! implementations of unrelated unreachable cycles. Therefore, `Drop`
//! implementations reachable from a `Gc` must not acquire locks that might be
//! held across a `Gc`/`ThinGc` drop; release such locks before dropping `Gc`
//! handles or disable automatic collection via [`set_collect_threshold`].

mod collect;
mod gc;
mod header;
mod lock;
mod sync;
mod thin;
mod trace;

pub use collect::{Visitor, collect, set_collect_threshold};
pub use gc::{AcyclicGuard, Gc, WeakGc};
pub use lock::{
    GcMutex, GcMutexGuard, GcOnceLock, GcRwLock, GcRwLockReadGuard, GcRwLockWriteGuard,
};
pub use thin::{GcSlice, HeaderSlice, ThinGc, WeakThinGc};
pub use trace::{Trace, TraceAbort, TraceResult};
#[cfg(feature = "derive")]
pub use trashpit_derive::Trace;

#[cfg(all(doctest, feature = "derive"))]
mod derive_compile_fail_tests {
    /// Non-`Trace` field is rejected:
    ///
    /// ```compile_fail,E0277
    /// use std::sync::Mutex;
    /// use trashpit::Trace;
    ///
    /// #[derive(Trace)]
    /// struct Bad {
    ///     lock: Mutex<u64>,
    /// }
    /// ```
    ///
    /// Uncooperative `Arc` field is rejected:
    ///
    /// ```compile_fail,E0277
    /// use std::sync::Arc;
    /// use trashpit::Trace;
    ///
    /// #[derive(Trace)]
    /// struct BadArc {
    ///     shared: Arc<u64>,
    /// }
    /// ```
    ///
    /// `#[trace(acyclic)]` still rejects non-`Trace` fields:
    ///
    /// ```compile_fail,E0277
    /// use trashpit::Trace;
    ///
    /// struct NotTrace;
    ///
    /// #[derive(Trace)]
    /// #[trace(acyclic)]
    /// struct BadAcyclic {
    ///     x: NotTrace,
    /// }
    /// ```
    ///
    /// Unions are rejected:
    ///
    /// ```compile_fail
    /// use trashpit::Trace;
    ///
    /// #[derive(Trace)]
    /// union BadUnion {
    ///     a: u64,
    ///     b: f64,
    /// }
    /// ```
    ///
    /// Conflicting `cyclic` and `acyclic` attributes are rejected:
    ///
    /// ```compile_fail
    /// use trashpit::Trace;
    ///
    /// #[derive(Trace)]
    /// #[trace(cyclic, acyclic)]
    /// struct Conflict {
    ///     x: u64,
    /// }
    /// ```
    ///
    /// Unknown container attribute is rejected:
    ///
    /// ```compile_fail
    /// use trashpit::Trace;
    ///
    /// #[derive(Trace)]
    /// #[trace(bogus)]
    /// struct UnknownContainer {
    ///     x: u64,
    /// }
    /// ```
    ///
    /// Container attribute on a field is rejected:
    ///
    /// ```compile_fail
    /// use trashpit::Trace;
    ///
    /// #[derive(Trace)]
    /// struct BadFieldAttr {
    ///     #[trace(cyclic)]
    ///     x: u64,
    /// }
    /// ```
    struct _CompileFailDoctests;
}

#[cfg(doctest)]
mod guard_compile_fail_tests {
    /// `AcyclicGuard<'a>` borrows the `Gc` exclusively, so `Gc::downgrade`
    /// while the guard is live is rejected at compile time:
    ///
    /// ```compile_fail,E0502
    /// use trashpit::Gc;
    ///
    /// let mut g = Gc::new(1u64);
    /// let (v, guard) = Gc::get_mut_acyclic(&mut g).unwrap();
    /// *v = 2;
    /// let _w = Gc::downgrade(&g);
    /// drop(guard);
    /// ```
    ///
    /// Stable rustdoc does not check the error code, so the same code without
    /// the `downgrade` must compile:
    ///
    /// ```
    /// use trashpit::Gc;
    ///
    /// let mut g = Gc::new(1u64);
    /// let (v, guard) = Gc::get_mut_acyclic(&mut g).unwrap();
    /// *v = 2;
    /// drop(guard);
    /// ```
    struct _GuardCompileFailDoctests;
}
