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
//!    duplicate handles (e.g. from a static/global).
//! 2. Between repeated `trace` calls on the same `self`, the set of visited
//!    handles and locks must not change unless a cooperative lock
//!    ([`GcMutex`](crate::GcMutex), [`GcRwLock`](crate::GcRwLock),
//!    [`GcOnceLock`](crate::GcOnceLock)) guarding them was written in between.
//! 3. `trace` runs while the collector holds its internal `COLLECTING` lock and
//!    `DFS_PIN` / `DYING` flags. It must not clone or drop `Gc`/`ThinGc`
//!    handles, acquire non-cooperative locks that could deadlock with
//!    `collect()`, or panic (a panic inside `trace` aborts the process).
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
//! 4. The hasher of a `HashMap`, `HashSet`, `IndexMap`, or `IndexSet` is not
//!    traced, so a custom `BuildHasher` must not hold `Gc`/`ThinGc` handles.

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

/// Types whose outgoing [`Gc`](crate::Gc), [`ThinGc`](crate::ThinGc), and
/// cooperative lock fields can be visited by the cycle collector.
///
/// Prefer `#[derive(Trace)]` (enabled by default via the `derive` feature)
/// whenever possible; manual implementations are `unsafe` because violating the
/// soundness rules below can cause live locks to be cleared or the process to
/// abort.
///
/// # Safety
///
/// Violations of these **soundness** rules can cause the collector to clear
/// locks on live allocations, deadlock, or abort the process:
///
/// 1. [`trace`](Self::trace) must only visit [`Gc`](crate::Gc),
///    [`ThinGc`](crate::ThinGc), and cooperative lock values directly owned by
///    `self`, and must visit each owned handle **at most once** per `trace`
///    call. Never fabricate or duplicate handles (for example from a
///    static/global).
/// 2. Between repeated `trace` calls on the same `self`, the set of visited
///    handles and locks must not change unless a cooperative lock
///    ([`GcMutex`](crate::GcMutex), [`GcRwLock`](crate::GcRwLock),
///    [`GcOnceLock`](crate::GcOnceLock)) guarding them was written in between.
/// 3. `trace` runs while the collector holds its internal lock and pin flags.
///    It must not clone or drop `Gc`/`ThinGc` handles, acquire non-cooperative
///    locks that could deadlock with [`collect`](crate::collect), or panic (a
///    panic inside `trace` aborts the process).
///
/// # Completeness (cycle reclamation)
///
/// Violations of these rules are memory-safe (they never cause UB or clear live
/// locks), but prevent unreachable cycles from being reclaimed:
///
/// 1. Visit every owned `Gc`, `ThinGc`, and cooperative lock reachable through
///    `self`.
/// 2. Keep interior mutability over `Gc`/`ThinGc` inside cooperative locks and
///    do not route cycles through uncooperative shared pointers (`Arc`, `Rc`).
/// 3. Only set [`MAY_CYCLE`](Self::MAY_CYCLE) to `false` or return `true` from
///    [`is_acyclic`](Self::is_acyclic) when `self` cannot transitively reach
///    any cooperative lock.
/// 4. The hasher of a `HashMap`, `HashSet`, `IndexMap`, or `IndexSet` is not
///    traced, so a custom `BuildHasher` must not hold `Gc`/`ThinGc` handles.
pub unsafe trait Trace {
    /// Whether values of this type can ever transitively reach a cooperative lock.
    ///
    /// When `false`, `Gc<Self>::drop` and `ThinGc<H, T>::drop` compile down to
    /// plain reference-counted drops with zero collector traffic.
    const MAY_CYCLE: bool = true;

    /// Dynamic fast path: returns `true` if this value currently cannot
    /// transitively reach any cooperative lock.
    ///
    /// Must always return `true` when [`MAY_CYCLE`](Self::MAY_CYCLE) is `false`.
    #[inline]
    fn is_acyclic(&self) -> bool {
        !Self::MAY_CYCLE
    }

    /// Visit every [`Gc`](crate::Gc), [`ThinGc`](crate::ThinGc), and
    /// cooperative lock owned by `self`.
    ///
    /// Returns `Err(TraceAbort)` if a cooperative lock is contended or was
    /// modified during the current collection epoch, signaling the collector to
    /// conservatively treat the owning allocation as reachable.
    fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult;
}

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

#[cfg(feature = "indexmap")]
impl_map_trace!([K: Trace, V: Trace, S] indexmap::IndexMap<K, V, S> => K, V);
#[cfg(feature = "indexmap")]
impl_iter_trace!([T: Trace, S] indexmap::IndexSet<T, S> => T);
