//! Thread-safe, cycle-collecting reference-counted pointers with cooperative
//! interior mutability.
//!
//! `trashpit` provides 8-byte shared pointers ([`Gc<T>`], [`ThinGc<H, T>`],
//! [`GcSlice<T>`]) — a cycle-collecting replacement for `triomphe::Arc` and
//! `triomphe::ThinArc` — paired with collector-aware locks ([`GcMutex<T>`],
//! [`GcRwLock<T>`], [`GcOnceLock<T>`]).
//!
//! Acyclic values drop immediately at `Arc` speed without touching the cycle
//! collector. Reference cycles that become unreachable are reclaimed
//! concurrently without stop-the-world pauses or recursive stack traversal.
//!
//! # Quick start
//!
//! Derive [`Trace`] (enabled by default via the `derive` feature), store cyclic
//! back-references inside a cooperative lock, and call [`collect`] (or let
//! automatic collection run on drop):
//!
//! ```
//! # #[cfg(feature = "derive")]
//! # {
//! use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};
//! use trashpit::{Gc, GcMutex, Trace, collect};
//!
//! #[derive(Trace)]
//! struct Node {
//!     label: &'static str,
//!     next: GcMutex<Option<Gc<Node>>>,
//!     #[trace(ignore)]
//!     drops: Arc<AtomicUsize>,
//! }
//!
//! impl Drop for Node {
//!     fn drop(&mut self) {
//!         self.drops.fetch_add(1, Ordering::Relaxed);
//!     }
//! }
//!
//! let drops = Arc::new(AtomicUsize::new(0));
//! {
//!     let a = Gc::new(Node { label: "a", next: GcMutex::new(None), drops: drops.clone() });
//!     let b = Gc::new(Node { label: "b", next: GcMutex::new(Some(a.clone())), drops: drops.clone() });
//!     *a.next.lock() = Some(b.clone());
//!     assert_eq!(a.label, "a");
//! }
//!
//! collect();
//! assert_eq!(drops.load(Ordering::Relaxed), 2);
//! # }
//! ```
//!
//! For inline variable-length slices behind a single 8-byte pointer, use
//! [`ThinGc<H, T>`] or [`GcSlice<T>`]:
//!
//! ```
//! use trashpit::{GcSlice, ThinGc};
//!
//! let slice: GcSlice<u64> = GcSlice::from([1, 2, 3]);
//! assert_eq!(slice.slice(), &[1, 2, 3]);
//!
//! let tagged = ThinGc::from_header_and_slice("header", &[10u32, 20]);
//! assert_eq!(*tagged.header(), "header");
//! assert_eq!(tagged.slice(), &[10, 20]);
//! ```
//!
//! # Acyclicity fast paths
//!
//! - **Static**: types that cannot transitively reach a cooperative lock set
//!   [`Trace::MAY_CYCLE`] to `false`. Dropping `Gc<T>` or `ThinGc<H, T>` for
//!   such types compiles down to plain reference counting with zero collector
//!   overhead.
//! - **Dynamic**: cycle-capable types (such as a dynamic `Value` enum or a
//!   persistent collection) track an `ACYCLIC` bit in each allocation's header
//!   via [`Trace::is_acyclic`]. Acyclic instances still take the lock-free fast
//!   path. Copy-on-write callers that track acyclicity incrementally can mutate
//!   in place without writing the header via [`Gc::get_mut_acyclic`] and
//!   [`Gc::make_mut_acyclic`].
//!
//! # Enforced [`Trace`] discipline
//!
//! Types implementing [`Trace`] must keep all interior mutability over
//! `Gc`/`ThinGc` inside `trashpit`'s cooperative locks ([`GcMutex`],
//! [`GcRwLock`], [`GcOnceLock`]) and must not route cycles through
//! uncooperative shared pointers (`std::sync::Arc`, `std::rc::Rc`).
//! `#[derive(Trace)]` enforces this at compile time.
//!
//! # Automatic collection and `Drop`
//!
//! Dropping a cyclic [`Gc`] or [`ThinGc`] handle can trigger automatic cycle
//! collection synchronously on the dropping thread, running `Drop`
//! implementations of unrelated unreachable cycles. Therefore, `Drop`
//! implementations reachable from a `Gc` must not acquire locks that might be
//! held across a `Gc`/`ThinGc` drop; release such locks before dropping `Gc`
//! handles or disable automatic collection via [`set_collect_threshold`].
//!
//! A drop can also wait: when a collection is already running on another thread
//! and the dropping thread's own garbage keeps piling up, the drop waits for
//! that collection to finish. This keeps threads from making garbage faster
//! than it is collected.
//!
//! # Feature flags
//!
//! - `derive` *(enabled by default)*: re-exports `#[derive(Trace)]` from
//!   `trashpit-derive`.
//! - `arcstr`: implements [`Trace`] for `arcstr::ArcStr` and `arcstr::Substr`.
//! - `arrayvec`: implements [`Trace`] for `arrayvec::ArrayVec` and
//!   `arrayvec::ArrayString`.
//! - `bytes`: implements [`Trace`] for `bytes::Bytes` and `bytes::BytesMut`.
//! - `compact_str`: implements [`Trace`] for `compact_str::CompactString`.
//! - `indexmap`: implements [`Trace`] for `indexmap::IndexMap` and
//!   `indexmap::IndexSet`.
//! - `smallvec`: implements [`Trace`] for `smallvec::SmallVec`.

#![warn(missing_docs)]

mod collect;
mod gc;
mod header;
mod lock;
mod sync;
mod thin;
mod trace;

pub use collect::{Visitor, collect, set_collect_threshold};
pub use gc::{AcyclicGuard, Gc};
pub use lock::{
    GcMutex, GcMutexGuard, GcOnceLock, GcRwLock, GcRwLockReadGuard, GcRwLockWriteGuard,
};
pub use thin::{GcSlice, HeaderSlice, ThinGc};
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
    /// `AcyclicGuard<'a>` borrows the `Gc` exclusively, so cloning `g` while
    /// the guard is live is rejected at compile time:
    ///
    /// ```compile_fail,E0502
    /// use trashpit::Gc;
    ///
    /// let mut g = Gc::new(1u64);
    /// let (v, guard) = Gc::get_mut_acyclic(&mut g).unwrap();
    /// *v = 2;
    /// let _c = g.clone();
    /// drop(guard);
    /// ```
    ///
    /// Stable rustdoc does not check the error code, so the same code without
    /// the `clone` must compile:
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
