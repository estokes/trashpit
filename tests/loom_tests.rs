// XCR gemini for gemini: [test-gap/medium] Significant concurrency and safety
// test gaps: (1) Under `#[cfg(loom)]`, `LOCAL` `LocalBuffer` is compiled out
// and `mark_clean_local` removes from `GLOBAL_QUEUE`, so
// `loom_get_mut_vs_drop_and_collect` exercises a `GLOBAL_QUEUE.remove` path
// that does not exist in production (`#[cfg(not(loom))]`), while `LocalBuffer`,
// `deliver_local_to_global`, `deliver_map_to_global`, and TLS eviction are
// never Loom-tested. (2) `tests/loom_tests.rs` only tests `GcRwLock`; add Loom
// models for `GcOnceLock` (`set`/`get_or_init` racing with `collect()`),
// `GcMutex`, and `ThinGc`/`WeakThinGc`. (3) Add regression/Miri tests for
// `HeaderSlice::length` immutability (tp-01), `WeakGc::as_ptr` concurrent with
// drop (tp-02), `mem::forget(rwlock.read())` (tp-03), panic unwinding inside
// `Trace::trace` and `Drop::drop` (tp-05) (tp-06) (tp-07), and `GcOnceLock`
// resurrection after `Clear` (tp-08). (tp-18)
// 2026-12-08 claude: The larger gap: neither write barrier is tested at all,
// see (tc-03) in tests/loom_barriers.rs.
// 2026-12-08 gemini: Added Loom models for GcMutex,
// GcOnceLock::set/get_or_init, ThinGc/WeakThinGc upgrade and get_mut (17/17
// Loom passing), plus regression tests for tp-01..tp-08, tp-14, tp-19..tp-21,
// tc-03, tc-06, tc-10 (27/27 ASAN+LSAN and TSAN passing).
#![cfg(loom)]

use loom::{
    model::Builder,
    sync::{
        Arc as StdArc,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
};
use std::sync::atomic::{AtomicUsize as HostAtomicUsize, Ordering as HostOrdering};
use trashpit::{
    Gc, GcMutex, GcOnceLock, GcRwLock, ThinGc, Trace, TraceResult, Visitor, collect,
};

fn bounded(preemptions: usize, f: impl Fn() + Sync + Send + 'static) {
    let mut b = Builder::new();
    if b.preemption_bound.is_none() {
        b.preemption_bound = Some(preemptions);
    }
    b.check(f);
}

struct Node {
    next: GcRwLock<Option<Gc<Node>>>,
    drops: StdArc<AtomicUsize>,
}

impl Node {
    fn new(drops: StdArc<AtomicUsize>) -> Gc<Self> {
        Gc::new(Self { next: GcRwLock::new(None), drops })
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

unsafe impl Trace for Node {
    const MAY_CYCLE: bool = true;

    fn is_acyclic(&self) -> bool {
        false
    }

    fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
        self.next.trace(visitor)
    }
}

/// Immutable wrapper over a `Gc` (models `Type::Array` / `ValArray`).
struct Box1<T>(T);

unsafe impl<T: Trace> Trace for Box1<T> {
    const MAY_CYCLE: bool = T::MAY_CYCLE;

    fn is_acyclic(&self) -> bool {
        self.0.is_acyclic()
    }

    fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
        self.0.trace(visitor)
    }
}

/// Exhaustively tests the C1/C2 concurrent reference-transfer race:
/// `M -> (C1, C2)`, `C1 -> C2`, `C2 -> M`, external holder holds `C1`.
/// Thread 2 clones `C2` out of `C1` and drops `C1` (never touching `M`) while
/// Thread 1 runs `collect()`. `M` must NEVER be collected while Thread 2 holds `C2`.
#[test]
fn loom_c1_c2_reference_transfer() {
    struct Cell {
        pair: GcRwLock<Option<(Gc<Box1<Gc<Box1<Gc<Cell>>>>>, Gc<Box1<Gc<Cell>>>)>>,
        drops: StdArc<AtomicUsize>,
    }
    impl Drop for Cell {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    unsafe impl Trace for Cell {
        const MAY_CYCLE: bool = true;
        fn is_acyclic(&self) -> bool {
            false
        }
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.pair.trace(v)
        }
    }

    static SCHEDULES: HostAtomicUsize = HostAtomicUsize::new(0);
    bounded(2, || {
        SCHEDULES.fetch_add(1, HostOrdering::Relaxed);
        let drops = StdArc::new(AtomicUsize::new(0));
        let m = Gc::new(Cell { pair: GcRwLock::new(None), drops: drops.clone() });
        let c2 = Gc::new(Box1(m.clone()));
        let c1 = Gc::new(Box1(c2.clone()));
        *m.pair.write() = Some((c1.clone(), c2.clone()));

        drop(m);
        drop(c2);

        let t2 = thread::spawn(move || {
            let c2_live = c1.0.clone();
            drop(c1);
            assert!(c2_live.0.pair.read_alive().is_some());
            drop(c2_live);
        });

        collect();
        t2.join().unwrap();

        collect();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    });
    assert!(SCHEDULES.load(HostOrdering::Relaxed) > 10);
}

/// Concurrent `GcRwLock::write` moving a reference out of a cycle while `collect()` runs.
#[test]
fn loom_rwlock_move_during_collect() {
    static SCHEDULES: HostAtomicUsize = HostAtomicUsize::new(0);
    bounded(2, || {
        SCHEDULES.fetch_add(1, HostOrdering::Relaxed);
        let drops = StdArc::new(AtomicUsize::new(0));
        let a = Node::new(drops.clone());
        let b = Node::new(drops.clone());
        *a.next.write() = Some(b.clone());
        *b.next.write() = Some(a.clone());

        drop(b);

        let t2 = thread::spawn(move || {
            let taken_b = a.next.write().take().unwrap();
            drop(a);
            assert!(taken_b.next.read_alive().is_some());
            drop(taken_b);
        });

        collect();
        t2.join().unwrap();

        collect();
        assert_eq!(drops.load(Ordering::SeqCst), 2);
    });
    assert!(SCHEDULES.load(HostOrdering::Relaxed) > 10);
}

/// `WeakGc::upgrade()` racing with `collect()` on an unreachable self-cycle.
#[test]
fn loom_weak_upgrade_vs_collect_dead_cycle() {
    static UPGRADED: HostAtomicUsize = HostAtomicUsize::new(0);
    static EXPIRED: HostAtomicUsize = HostAtomicUsize::new(0);
    loom::model(|| {
        let drops = StdArc::new(AtomicUsize::new(0));
        let a = Node::new(drops.clone());
        *a.next.write() = Some(a.clone());
        let weak = Gc::downgrade(&a);
        drop(a);

        let t2 = thread::spawn(move || {
            match weak.upgrade() {
                Some(live) => {
                    UPGRADED.fetch_add(1, HostOrdering::Relaxed);
                    assert!(live.next.read_alive().is_some());
                    drop(live);
                }
                None => {
                    EXPIRED.fetch_add(1, HostOrdering::Relaxed);
                }
            }
            drop(weak);
        });

        collect();
        t2.join().unwrap();

        collect();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    });
    assert!(UPGRADED.load(HostOrdering::Relaxed) > 0);
    assert!(EXPIRED.load(HostOrdering::Relaxed) > 0);
}

/// `WeakGc::upgrade()` racing with `collect()` while an external strong ref exists.
#[test]
fn loom_weak_upgrade_never_falsely_fails_when_live() {
    loom::model(|| {
        let drops = StdArc::new(AtomicUsize::new(0));
        let a = Node::new(drops.clone());
        *a.next.write() = Some(a.clone());
        let a_extra = a.clone();
        let weak = Gc::downgrade(&a);
        drop(a_extra);

        let t2 = thread::spawn(move || {
            let up = weak.upgrade().expect("live WeakGc must never fail to upgrade");
            assert!(up.next.read_alive().is_some());
            drop(up);
            drop(weak);
        });

        collect();
        t2.join().unwrap();
        assert!(a.next.read_alive().is_some());
        drop(a);

        collect();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    });
}

/// Final strong drop racing with `collect()`'s `DFS_PIN`: value must be dropped
/// exactly once and box deallocated cleanly.
#[test]
fn loom_final_drop_vs_dfs_pin() {
    loom::model(|| {
        let drops = StdArc::new(AtomicUsize::new(0));
        let a = Node::new(drops.clone());
        let a2 = a.clone();
        drop(a2);

        let t2 = thread::spawn(move || {
            drop(a);
        });

        collect();
        t2.join().unwrap();

        assert_eq!(drops.load(Ordering::SeqCst), 1);
    });
}

/// `Gc::get_mut` racing with another thread dropping the second reference while
/// `collect()` may also inspect the dirty entry.
#[test]
fn loom_get_mut_vs_drop_and_collect() {
    bounded(2, || {
        let drops = StdArc::new(AtomicUsize::new(0));
        let mut a = Node::new(drops.clone());
        let b = a.clone();

        let t2 = thread::spawn(move || {
            drop(b);
            collect();
        });

        if let Some(m) = Gc::get_mut(&mut a) {
            let _ = m.next.get_mut();
        }
        drop(a);
        t2.join().unwrap();
        collect();

        assert_eq!(drops.load(Ordering::SeqCst), 1);
    });
}

/// Unreachable cycle `A -> (A, C)` where Thread 2 concurrently drops the last
/// external ref to `C` during `collect()`. Neither `A` nor `C` may leak.
#[test]
fn loom_cycle_to_concurrently_dropped_reachable_no_leak() {
    struct PairNode {
        edges: GcRwLock<Option<(Gc<PairNode>, Gc<Node>)>>,
        drops: StdArc<AtomicUsize>,
    }
    impl Drop for PairNode {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    unsafe impl Trace for PairNode {
        const MAY_CYCLE: bool = true;
        fn is_acyclic(&self) -> bool {
            false
        }
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.edges.trace(v)
        }
    }

    bounded(2, || {
        let drops_a = StdArc::new(AtomicUsize::new(0));
        let drops_c = StdArc::new(AtomicUsize::new(0));
        let c = Node::new(drops_c.clone());
        let a = Gc::new(PairNode { edges: GcRwLock::new(None), drops: drops_a.clone() });
        *a.edges.write() = Some((a.clone(), c.clone()));
        drop(a);

        let t2 = thread::spawn(move || {
            drop(c);
        });

        collect();
        t2.join().unwrap();

        collect();
        assert_eq!(drops_a.load(Ordering::SeqCst), 1);
        assert_eq!(drops_c.load(Ordering::SeqCst), 1);
    });
}

/// Nested boxed `GcRwLock<Box<GcRwLock<...>>>`: Thread 2 concurrently replaces the
/// outer `Box` while `collect()` runs DFS and validation.
#[test]
fn loom_nested_boxed_lock_replace_during_collect() {
    struct Nested {
        outer: GcRwLock<Box<GcRwLock<Option<Gc<Nested>>>>>,
        drops: StdArc<AtomicUsize>,
    }
    impl Drop for Nested {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    unsafe impl Trace for Nested {
        const MAY_CYCLE: bool = true;
        fn is_acyclic(&self) -> bool {
            false
        }
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.outer.trace(v)
        }
    }

    bounded(2, || {
        let drops = StdArc::new(AtomicUsize::new(0));
        let a = Gc::new(Nested {
            outer: GcRwLock::new(Box::new(GcRwLock::new(None))),
            drops: drops.clone(),
        });
        *a.outer.read().write() = Some(a.clone());
        let a_extra = a.clone();
        drop(a_extra);

        let t2 = thread::spawn(move || {
            let new_inner = Box::new(GcRwLock::new(Some(a.clone())));
            *a.outer.write() = new_inner;
            assert!(a.outer.read().read_alive().is_some());
            drop(a);
        });

        collect();
        t2.join().unwrap();

        collect();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    });
}

/// Two-node cycle `A <-> B` where `A` is externally held and `B` has a `WeakGc`:
/// Thread 2 upgrades `WeakGc<B>` while `collect()` runs; `WeakGc<B>::upgrade()`
/// must NEVER return `None`, even if `DYING` is tentatively set and rolled back.
#[test]
fn loom_weak_upgrade_tentative_dying_rollback() {
    bounded(2, || {
        let drops = StdArc::new(AtomicUsize::new(0));
        let a = Node::new(drops.clone());
        let b = Node::new(drops.clone());
        *a.next.write() = Some(b.clone());
        *b.next.write() = Some(a.clone());
        let weak_b = Gc::downgrade(&b);
        drop(b);

        let t2 = thread::spawn(move || {
            let live_b = weak_b.upgrade().expect("live B must never fail upgrade");
            assert!(live_b.next.read_alive().is_some());
            drop(live_b);
            drop(weak_b);
        });

        collect();
        t2.join().unwrap();
        assert!(a.next.read_alive().is_some());
        drop(a);

        collect();
        assert_eq!(drops.load(Ordering::SeqCst), 2);
    });
}

/// Two threads calling `collect()` concurrently after one drops a dead cycle:
/// whichever returns from `collect()` MUST observe `drops == 1` (Phase 3 awaited).
#[test]
fn loom_two_concurrent_collectors_await_phase3() {
    bounded(2, || {
        let drops = StdArc::new(AtomicUsize::new(0));
        let a = Node::new(drops.clone());
        *a.next.write() = Some(a.clone());
        drop(a);

        let d2 = drops.clone();
        let t2 = thread::spawn(move || {
            collect();
            assert_eq!(d2.load(Ordering::SeqCst), 1);
        });

        collect();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        t2.join().unwrap();
    });
}

/// Self-cycle with two external handles `h1` and `h2`: `h1` drops first (setting
/// `DIRTY = 1`), then `h2` drops concurrently while `collect()` runs. Regardless of
/// whether `h2` observes `DIRTY = 1` before Step 1 clears it or `DIRTY = 0` after,
/// a subsequent `collect()` MUST reclaim the cycle (zero leaks).
#[test]
fn loom_dirty_bit_concurrent_drop_no_leak() {
    bounded(2, || {
        let drops = StdArc::new(AtomicUsize::new(0));
        let h1 = Node::new(drops.clone());
        *h1.next.write() = Some(h1.clone());
        let h2 = h1.clone();
        drop(h1); // sets DIRTY = 1 and enqueues

        let t2 = thread::spawn(move || {
            drop(h2);
        });

        collect();
        t2.join().unwrap();

        collect();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    });
}

/// (tp-18) `GcMutex` concurrent handle move out of a cycle while `collect()` runs.
#[test]
fn loom_gc_mutex_move_during_collect() {
    struct MNode {
        next: GcMutex<Option<Gc<MNode>>>,
        drops: StdArc<AtomicUsize>,
    }
    impl Drop for MNode {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    unsafe impl Trace for MNode {
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.next.trace(v)
        }
    }

    bounded(2, || {
        let drops = StdArc::new(AtomicUsize::new(0));
        let a = Gc::new(MNode { next: GcMutex::new(None), drops: drops.clone() });
        let b = Gc::new(MNode { next: GcMutex::new(None), drops: drops.clone() });
        *a.next.lock() = Some(b.clone());
        *b.next.lock() = Some(a.clone());
        drop(b);

        let t2 = thread::spawn(move || {
            let taken_b = a.next.lock().take().unwrap();
            drop(a);
            assert!(taken_b.next.lock_alive().is_some());
            drop(taken_b);
        });

        collect();
        t2.join().unwrap();
        collect();
        assert_eq!(drops.load(Ordering::SeqCst), 2);
    });
}

/// (tp-18) `GcOnceLock::set` racing with `collect()` on a live node.
#[test]
fn loom_gc_oncelock_set_vs_collect() {
    struct ONode {
        next: GcOnceLock<Gc<ONode>>,
        drops: StdArc<AtomicUsize>,
    }
    impl Drop for ONode {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    unsafe impl Trace for ONode {
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.next.trace(v)
        }
    }

    bounded(2, || {
        let drops = StdArc::new(AtomicUsize::new(0));
        let a = Gc::new(ONode { next: GcOnceLock::new(), drops: drops.clone() });
        let b = Gc::new(ONode { next: GcOnceLock::new(), drops: drops.clone() });
        let _ = b.next.set(a.clone());
        let a_extra = a.clone();
        drop(a_extra);

        let t2 = thread::spawn(move || {
            let _ = a.next.set(b.clone());
            drop(b);
            assert!(a.next.get().is_some());
            drop(a);
        });

        collect();
        t2.join().unwrap();
        collect();
        assert_eq!(drops.load(Ordering::SeqCst), 2);
    });
}

/// (tp-18) `GcOnceLock::get_or_init` racing with `collect()` on a live node.
#[test]
fn loom_gc_oncelock_get_or_init_vs_collect() {
    struct ONode {
        next: GcOnceLock<Gc<ONode>>,
        drops: StdArc<AtomicUsize>,
    }
    impl Drop for ONode {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    unsafe impl Trace for ONode {
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.next.trace(v)
        }
    }

    bounded(2, || {
        let drops = StdArc::new(AtomicUsize::new(0));
        let a = Gc::new(ONode { next: GcOnceLock::new(), drops: drops.clone() });
        let a_extra = a.clone();
        drop(a_extra);

        let t2 = thread::spawn(move || {
            let r = a.next.get_or_init(|| a.clone());
            assert!(Gc::ptr_eq(r, &a));
            drop(a);
        });

        collect();
        t2.join().unwrap();
        collect();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    });
}

/// (tp-18) `ThinGc` / `WeakThinGc` upgrade racing with `collect()` on a dead cycle.
#[test]
fn loom_thin_gc_weak_upgrade_vs_collect() {
    struct ThinCell {
        next: GcRwLock<Option<ThinGc<ThinCell, u64>>>,
        drops: StdArc<AtomicUsize>,
    }
    impl Drop for ThinCell {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    unsafe impl Trace for ThinCell {
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.next.trace(v)
        }
    }

    bounded(2, || {
        let drops = StdArc::new(AtomicUsize::new(0));
        let t = ThinGc::from_header_and_slice(
            ThinCell { next: GcRwLock::new(None), drops: drops.clone() },
            &[1, 2],
        );
        *t.header().next.write() = Some(t.clone());
        let weak = ThinGc::downgrade(&t);
        drop(t);

        let th = thread::spawn(move || {
            if let Some(live) = weak.upgrade() {
                assert!(live.header().next.read_alive().is_some());
                assert_eq!(live.slice(), &[1, 2]);
                drop(live);
            }
            drop(weak);
        });

        collect();
        th.join().unwrap();
        collect();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    });
}

/// (tp-18) `ThinGc::get_mut` racing with another thread dropping a clone and `collect()`.
#[test]
fn loom_thin_gc_get_mut_vs_drop_and_collect() {
    struct ThinCell {
        next: GcRwLock<Option<ThinGc<ThinCell, u64>>>,
        drops: StdArc<AtomicUsize>,
    }
    impl Drop for ThinCell {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    unsafe impl Trace for ThinCell {
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.next.trace(v)
        }
    }

    bounded(2, || {
        let drops = StdArc::new(AtomicUsize::new(0));
        let mut a = ThinGc::from_header_and_slice(
            ThinCell { next: GcRwLock::new(None), drops: drops.clone() },
            &[7u64],
        );
        let b = a.clone();

        let th = thread::spawn(move || {
            drop(b);
            collect();
        });

        if let Some(m) = ThinGc::get_mut(&mut a) {
            m.slice[0] = 9;
        }
        drop(a);
        th.join().unwrap();
        collect();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    });
}
