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
pub use gc::{Gc, WeakGc};
pub use lock::{
    GcMutex, GcMutexGuard, GcOnceLock, GcRwLock, GcRwLockReadGuard, GcRwLockWriteGuard,
};
pub use thin::{GcSlice, HeaderSlice, ThinGc, WeakThinGc};
pub use trace::{Trace, TraceAbort, TraceResult};
