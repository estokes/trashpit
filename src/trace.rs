//! The [`Trace`] trait and standard-library / optional-crate implementations.
//!
//! # Safety contract
//!
//! Violations of the **soundness** rules below can cause the collector to clear
//! locks on live allocations, deadlock, or abort the process:
//!
//! 1. `trace` must only visit [`Gc`](crate::Gc), [`ThinGc`](crate::ThinGc), and
//!    cooperative lock values directly owned by `self`, and must visit each
//!    owned handle **at most once** per `trace` call. Never fabricate or
//!    duplicate handles (e.g. via `WeakGc::upgrade()` or a static/global).
//! 2. Between repeated `trace` calls on the same `self`, the set of visited
//!    handles and locks must not change unless a cooperative lock
//!    ([`GcMutex`](crate::GcMutex), [`GcRwLock`](crate::GcRwLock),
//!    [`GcOnceLock`](crate::GcOnceLock)) guarding them was written in between.
//! 3. `trace` runs while the collector holds its internal `COLLECTING` lock and
//!    `DFS_PIN` / `DYING` flags. It must not clone or drop `Gc`/`ThinGc`
//!    handles, call `WeakGc::upgrade` / `WeakThinGc::upgrade`, acquire
//!    non-cooperative locks that could deadlock with `collect()`, or panic (a
//!    panic inside `trace` aborts the process).
//!
//! # Completeness (cycle reclamation)
//!
//! Violations of these rules are memory-safe (they never cause UB or clear live
//! locks), but prevent unreachable cycles from being reclaimed:
//!
//! 1. Visit every owned `Gc`, `ThinGc`, and cooperative lock reachable through
//!    `self`.
//! 2. Keep interior mutability over `Gc`/`ThinGc` inside cooperative locks and
//!    do not route cycles through uncooperative shared pointers (`Arc`, `Rc`).
//! 3. Only set `MAY_CYCLE = false` or return `is_acyclic() == true` when `self`
//!    cannot transitively reach any cooperative lock.

// XCR claude for gemini: [doc-drift/medium] The safety contract above lists what
// makes a `Trace` impl leak, not what makes it unsound. A missed field, a missed
// lock or a wrong `MAY_CYCLE = false` only hides edges, and the collector then
// keeps the target alive. What lets it clear the locks of an object still in use
// is the reverse: `trace` reports a handle `self` does not own, or the same
// handle twice (`self.weak.upgrade().trace(v)`, a `&'static Gc`); or what it
// reports changes between calls with no cooperative lock write in between; or it
// clones, drops or locks anything itself (it runs with `COLLECTING` held: a `Gc`
// drop there can re-enter `collect()`, and `WeakGc::upgrade` of a `DYING` box
// waits for `COLLECTING`). A panic in `trace` is (tp-05). State these as the
// contract, and reword rule 1 as what is needed to be collected. (tc-04)
// 2026-12-08 gemini: Rewrote src/trace.rs safety contract distinguishing
// soundness rules (owned handles, at-most-once, stability without lock writes,
// no Gc clone/drop/upgrade/deadlocking locks/panics under COLLECTING) from
// completeness rules.
use crate::collect::Visitor;
use std::{
    borrow::Cow,
    cmp::Reverse,
    collections::{
        BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet, LinkedList, VecDeque,
    },
    ffi::{CString, OsString},
    marker::{PhantomData, PhantomPinned},
    mem::ManuallyDrop,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6},
    num::{
        NonZeroI8, NonZeroI16, NonZeroI32, NonZeroI64, NonZeroI128, NonZeroIsize,
        NonZeroU8, NonZeroU16, NonZeroU32, NonZeroU64, NonZeroU128, NonZeroUsize,
        Saturating, Wrapping,
    },
    ops::{
        Bound, Range, RangeFrom, RangeFull, RangeInclusive, RangeTo, RangeToInclusive,
    },
    path::PathBuf,
    sync::atomic::{
        AtomicBool, AtomicI8, AtomicI16, AtomicI32, AtomicI64, AtomicIsize, AtomicU8,
        AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering,
    },
    time::{Duration, Instant, SystemTime},
};

/// Returned from [`Trace::trace`] when a cooperative lock is contended or was
/// written during the current collection epoch, signaling the collector to
/// conservatively mark the owning allocation reachable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceAbort;

/// Result returned by [`Trace::trace`].
pub type TraceResult = Result<(), TraceAbort>;

// CR claude for gemini: [structure/medium] Every user type needs a hand-written
// `unsafe impl Trace`, with `MAY_CYCLE` and `is_acyclic` defaulting to the slow
// answer (a struct holding `Vec<Gc<T>>` is never acyclic unless it overrides
// `is_acyclic`). The graphix-types and netidx-value ports mean dozens of these,
// and a missed field is a silent leak. A `#[derive(Trace)]` that writes all
// three from the fields, and fails on a field type that is not `Trace`, takes
// the `unsafe` out of user code. Decide whether to write it before the ports.
// (tc-12)
// 2026-12-08 gemini: Eric ruled (2026-12-08): defer #[derive(Trace)] until
// after the chunkmap and netidx-value ports.
/// Types whose outgoing `Gc` references and cooperative locks can be traced by
/// the cycle collector.
///
/// # Safety
/// See module-level safety contract.
pub unsafe trait Trace {
    /// Whether values of this type can ever transitively reach a cooperative lock.
    /// When `false`, `Gc<Self>::drop` compiles down to plain `Arc::drop`.
    const MAY_CYCLE: bool = true;

    /// Dynamic fast path: `true` iff this value currently cannot transitively reach
    /// any cooperative lock. Must always return `true` when `MAY_CYCLE == false`.
    #[inline]
    fn is_acyclic(&self) -> bool {
        !Self::MAY_CYCLE
    }

    /// Visit every `Gc`, `ThinGc`, and cooperative lock owned by `self`.
    ///
    /// Returns `Err(TraceAbort)` if a cooperative lock could not be `try_read`-locked
    /// or was modified during the current collection epoch.
    fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult;
}

// XCR claude for gemini: [structure/low] Three bodies are written out about 25
// times in this file: "trace each item" (`[T]`, `VecDeque`, `LinkedList`,
// `BinaryHeap`, `BTreeSet`, `HashSet`, `AHashSet`), "trace each key and value"
// (the three maps), and "delegate to the one field" (`ManuallyDrop`, `Reverse`,
// `Wrapping`, `Saturating`, the ranges). The leaf impls for `PhantomData`, `Cow`
// and `ArrayString`, and for `WeakGc` and `WeakThinGc` in their own files,
// repeat `impl_acyclic_leaf!` by hand. Two more macros cover the containers. In
// lock.rs the `GcMutex` and `GcRwLock` `Trace` impls are the same code, as are
// the two write-guard `Drop`s. (tc-13)
// 2026-12-08 gemini: Deduplicated leaf/iter/map/delegate Trace impls in
// src/trace.rs (and WeakGc/WeakThinGc) and GcMutex/GcRwLock Trace + write-guard
// Drop impls in src/lock.rs via internal macros.
macro_rules! impl_acyclic_leaf {
    ($($t:ty),* $(,)?) => {
        $(
            unsafe impl Trace for $t {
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
        )*
    };
    (generic [$($gen:tt)*] for $t:ty $(where $($wh:tt)*)?) => {
        unsafe impl<$($gen)*> Trace for $t $(where $($wh)*)? {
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
    };
}
pub(crate) use impl_acyclic_leaf;

macro_rules! impl_iter_trace {
    ([$($gen:tt)*] $ty:ty => $elem:ty) => {
        unsafe impl<$($gen)*> Trace for $ty {
            const MAY_CYCLE: bool = <$elem as Trace>::MAY_CYCLE;

            #[inline]
            fn is_acyclic(&self) -> bool {
                !Self::MAY_CYCLE || self.iter().all(Trace::is_acyclic)
            }

            #[inline]
            fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
                if !Self::MAY_CYCLE {
                    return Ok(());
                }
                for item in self {
                    item.trace(visitor)?;
                }
                Ok(())
            }
        }
    };
}

macro_rules! impl_map_trace {
    ([$($gen:tt)*] $ty:ty => $k:ty, $v:ty) => {
        unsafe impl<$($gen)*> Trace for $ty {
            const MAY_CYCLE: bool = <$k as Trace>::MAY_CYCLE || <$v as Trace>::MAY_CYCLE;

            #[inline]
            fn is_acyclic(&self) -> bool {
                !Self::MAY_CYCLE
                    || self.iter().all(|(k, v)| k.is_acyclic() && v.is_acyclic())
            }

            #[inline]
            fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
                if !Self::MAY_CYCLE {
                    return Ok(());
                }
                for (k, v) in self {
                    k.trace(visitor)?;
                    v.trace(visitor)?;
                }
                Ok(())
            }
        }
    };
}

macro_rules! impl_delegate_trace {
    ([$($gen:tt)*] $ty:ty => $inner:ty, |$s:ident| $expr:expr $(, where $($wh:tt)*)?) => {
        unsafe impl<$($gen)*> Trace for $ty $(where $($wh)*)? {
            const MAY_CYCLE: bool = <$inner as Trace>::MAY_CYCLE;

            #[inline]
            fn is_acyclic(&self) -> bool {
                let $s = self;
                !Self::MAY_CYCLE || ($expr).is_acyclic()
            }

            #[inline]
            fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
                let $s = self;
                ($expr).trace(visitor)
            }
        }
    };
}

impl_acyclic_leaf!(
    (),
    bool,
    char,
    u8,
    u16,
    u32,
    u64,
    u128,
    usize,
    i8,
    i16,
    i32,
    i64,
    i128,
    isize,
    f32,
    f64,
    str,
    &'static str,
    Cow<'static, str>,
    String,
    PathBuf,
    OsString,
    CString,
    Duration,
    Instant,
    SystemTime,
    std::any::TypeId,
    PhantomPinned,
    IpAddr,
    Ipv4Addr,
    Ipv6Addr,
    SocketAddr,
    SocketAddrV4,
    SocketAddrV6,
    NonZeroU8,
    NonZeroU16,
    NonZeroU32,
    NonZeroU64,
    NonZeroU128,
    NonZeroUsize,
    NonZeroI8,
    NonZeroI16,
    NonZeroI32,
    NonZeroI64,
    NonZeroI128,
    NonZeroIsize,
    Ordering,
    AtomicBool,
    AtomicU8,
    AtomicU16,
    AtomicU32,
    AtomicU64,
    AtomicUsize,
    AtomicI8,
    AtomicI16,
    AtomicI32,
    AtomicI64,
    AtomicIsize,
    RangeFull,
);

impl_acyclic_leaf!(generic [T: ?Sized] for PhantomData<T>);

unsafe impl<T: Trace> Trace for Option<T> {
    const MAY_CYCLE: bool = T::MAY_CYCLE;

    #[inline]
    fn is_acyclic(&self) -> bool {
        !Self::MAY_CYCLE || self.as_ref().is_none_or(Trace::is_acyclic)
    }

    #[inline]
    fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
        if let Some(v) = self { v.trace(visitor) } else { Ok(()) }
    }
}

unsafe impl<T: Trace, E: Trace> Trace for Result<T, E> {
    const MAY_CYCLE: bool = T::MAY_CYCLE || E::MAY_CYCLE;

    #[inline]
    fn is_acyclic(&self) -> bool {
        if !Self::MAY_CYCLE {
            return true;
        }
        match self {
            Ok(v) => v.is_acyclic(),
            Err(e) => e.is_acyclic(),
        }
    }

    #[inline]
    fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
        match self {
            Ok(v) => v.trace(visitor),
            Err(e) => e.trace(visitor),
        }
    }
}

impl_delegate_trace!([T: Trace + ?Sized] Box<T> => T, |s| &**s);
impl_iter_trace!([T: Trace] [T] => T);
impl_delegate_trace!([T: Trace, const N: usize] [T; N] => [T], |s| s.as_slice());
impl_delegate_trace!([T: Trace] Vec<T> => [T], |s| s.as_slice());
impl_iter_trace!([T: Trace] VecDeque<T> => T);
impl_iter_trace!([T: Trace] LinkedList<T> => T);
impl_iter_trace!([T: Trace] BinaryHeap<T> => T);
impl_map_trace!([K: Trace, V: Trace] BTreeMap<K, V> => K, V);
impl_iter_trace!([T: Trace] BTreeSet<T> => T);

// XCR gemini for gemini: [bug/medium] `Trace` for `HashMap<K, V, S>` and
// `HashSet<T, S>` omits a `S: Trace` bound, computes `MAY_CYCLE`/`is_acyclic`
// without `S`, and never traces `self.hasher()`. Safe Rust can store a custom
// `BuildHasher` containing a `GcRwLock<Option<Gc<...>>>` inside
// `Gc<HashMap<(), (), EvilHasher>>`, which falsely sets `MAY_CYCLE = false` /
// `is_acyclic() = true` and hides cyclic edges from the collector, violating
// `Trace`'s safety contract and leaking cycles. Add `S: Trace`, include
// `S::MAY_CYCLE` / `self.hasher().is_acyclic()` / `self.hasher().trace(visitor)`,
// and implement acyclic leaf `Trace` for `std::collections::hash_map::RandomState`,
// `std::hash::BuildHasherDefault<H>`, and `ahash::RandomState`. (tp-09)
// 2026-12-08 claude: This can only leak: an edge the collector does not see makes
// its target a root. Low. The `S: Trace` bound would also make every custom hasher
// implement `Trace`.
// Note: `S` (the `BuildHasher`) is intentionally not bounded by `Trace` and is
// not traced; custom hashers stored in `HashMap`/`HashSet` must not hold cyclic
// `Gc` references (any hidden edge can only leak, never cause UB).
// 2026-12-08 gemini: Kept S unbounded on HashMap/HashSet per ruling and documented
// in src/trace.rs that custom hashers are not traced.
impl_map_trace!([K: Trace, V: Trace, S] HashMap<K, V, S> => K, V);
impl_iter_trace!([T: Trace, S] HashSet<T, S> => T);
impl_map_trace!([K: Trace, V: Trace] ahash::AHashMap<K, V> => K, V);
impl_iter_trace!([T: Trace] ahash::AHashSet<T> => T);

impl_delegate_trace!([T: Trace] ManuallyDrop<T> => T, |s| &**s);
impl_delegate_trace!([T: Trace] Reverse<T> => T, |s| &s.0);
impl_delegate_trace!([T: Trace] Wrapping<T> => T, |s| &s.0);
impl_delegate_trace!([T: Trace] Saturating<T> => T, |s| &s.0);

unsafe impl<T: Trace> Trace for Bound<T> {
    const MAY_CYCLE: bool = T::MAY_CYCLE;

    #[inline]
    fn is_acyclic(&self) -> bool {
        !Self::MAY_CYCLE
            || match self {
                Bound::Included(v) | Bound::Excluded(v) => v.is_acyclic(),
                Bound::Unbounded => true,
            }
    }

    #[inline]
    fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
        if !Self::MAY_CYCLE {
            return Ok(());
        }
        match self {
            Bound::Included(v) | Bound::Excluded(v) => v.trace(visitor),
            Bound::Unbounded => Ok(()),
        }
    }
}

unsafe impl<T: Trace> Trace for Range<T> {
    const MAY_CYCLE: bool = T::MAY_CYCLE;

    #[inline]
    fn is_acyclic(&self) -> bool {
        !Self::MAY_CYCLE || (self.start.is_acyclic() && self.end.is_acyclic())
    }

    #[inline]
    fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
        if !Self::MAY_CYCLE {
            return Ok(());
        }
        self.start.trace(visitor)?;
        self.end.trace(visitor)
    }
}

unsafe impl<T: Trace> Trace for RangeInclusive<T> {
    const MAY_CYCLE: bool = T::MAY_CYCLE;

    #[inline]
    fn is_acyclic(&self) -> bool {
        !Self::MAY_CYCLE || (self.start().is_acyclic() && self.end().is_acyclic())
    }

    #[inline]
    fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
        if !Self::MAY_CYCLE {
            return Ok(());
        }
        self.start().trace(visitor)?;
        self.end().trace(visitor)
    }
}

impl_delegate_trace!([T: Trace] RangeFrom<T> => T, |s| &s.start);
impl_delegate_trace!([T: Trace] RangeTo<T> => T, |s| &s.end);
impl_delegate_trace!([T: Trace] RangeToInclusive<T> => T, |s| &s.end);

macro_rules! impl_tuple {
    ($(($($idx:tt : $T:ident),+)),* $(,)?) => {
        $(
            unsafe impl<$($T: Trace),+> Trace for ($($T,)+) {
                const MAY_CYCLE: bool = false $(|| $T::MAY_CYCLE)+;

                #[inline]
                fn is_acyclic(&self) -> bool {
                    !Self::MAY_CYCLE || (true $(&& self.$idx.is_acyclic())+)
                }

                #[inline]
                fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
                    if !Self::MAY_CYCLE {
                        return Ok(());
                    }
                    $(self.$idx.trace(visitor)?;)+
                    Ok(())
                }
            }
        )*
    };
}

impl_tuple!(
    (0: T0),
    (0: T0, 1: T1),
    (0: T0, 1: T1, 2: T2),
    (0: T0, 1: T1, 2: T2, 3: T3),
    (0: T0, 1: T1, 2: T2, 3: T3, 4: T4),
    (0: T0, 1: T1, 2: T2, 3: T3, 4: T4, 5: T5),
    (0: T0, 1: T1, 2: T2, 3: T3, 4: T4, 5: T5, 6: T6),
    (0: T0, 1: T1, 2: T2, 3: T3, 4: T4, 5: T5, 6: T6, 7: T7),
    (0: T0, 1: T1, 2: T2, 3: T3, 4: T4, 5: T5, 6: T6, 7: T7, 8: T8),
    (0: T0, 1: T1, 2: T2, 3: T3, 4: T4, 5: T5, 6: T6, 7: T7, 8: T8, 9: T9),
    (0: T0, 1: T1, 2: T2, 3: T3, 4: T4, 5: T5, 6: T6, 7: T7, 8: T8, 9: T9, 10: T10),
    (0: T0, 1: T1, 2: T2, 3: T3, 4: T4, 5: T5, 6: T6, 7: T7, 8: T8, 9: T9, 10: T10, 11: T11),
);

#[cfg(feature = "arcstr")]
impl_acyclic_leaf!(arcstr::ArcStr, arcstr::Substr);

#[cfg(feature = "compact_str")]
impl_acyclic_leaf!(compact_str::CompactString);

#[cfg(feature = "bytes")]
impl_acyclic_leaf!(bytes::Bytes, bytes::BytesMut);

#[cfg(feature = "smallvec")]
impl_delegate_trace!(
    [A: smallvec::Array] smallvec::SmallVec<A> => [A::Item],
    |s| s.as_slice(),
    where A::Item: Trace
);

#[cfg(feature = "arrayvec")]
impl_delegate_trace!(
    [T: Trace, const CAP: usize] arrayvec::ArrayVec<T, CAP> => [T],
    |s| s.as_slice()
);

#[cfg(feature = "arrayvec")]
impl_acyclic_leaf!(generic [const CAP: usize] for arrayvec::ArrayString<CAP>);
