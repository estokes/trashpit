//! Probes for the 2026-12-08 review. Every probe is `#[ignore]`d: each one either
//! fails, hangs a thread, or aborts the process by design, so run them one at a
//! time:
//!
//!     cargo test --release --test review_probes -- --ignored --exact <name> --nocapture
#![cfg(not(loom))]

use std::{
    mem,
    sync::{
        Arc as StdArc, Mutex as StdMutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};
use trashpit::{
    Gc, GcMutex, GcRwLock, GcSlice, ThinGc, Trace, TraceResult, Visitor, collect,
    set_collect_threshold,
};

struct Node {
    next: GcRwLock<Option<Gc<Node>>>,
    drops: StdArc<AtomicUsize>,
}

impl Drop for Node {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

unsafe impl Trace for Node {
    fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
        self.next.trace(v)
    }
}

fn self_cycle(drops: &StdArc<AtomicUsize>) -> Gc<Node> {
    let n = Gc::new(Node { next: GcRwLock::new(None), drops: drops.clone() });
    *n.next.write() = Some(n.clone());
    n
}

/// Runs `f` on its own thread and reports whether it finished within `limit`.
fn finishes_within(limit: Duration, f: impl FnOnce() + Send + 'static) -> bool {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        f();
        let _ = tx.send(());
    });
    rx.recv_timeout(limit).is_ok()
}

/// (tp-01) Safe code corrupts the slice length the allocation layout depends on.
#[test]
#[ignore]
fn tp01_safe_code_can_overwrite_length() {
    let mut s: GcSlice<u64> = ThinGc::from_slice(&[1, 2, 3]);
    ThinGc::get_mut(&mut s).unwrap().length = 2;
    assert_eq!(s.slice().len(), 3, "safe code changed the length to {}", s.slice().len());
}

/// (tp-03) A leaked read guard makes `collect()` block forever inside `COLLECTING`.
#[test]
#[ignore]
fn tp03_forgotten_read_guard_hangs_collect() {
    let done = finishes_within(Duration::from_secs(3), || {
        let drops = StdArc::new(AtomicUsize::new(0));
        let n = self_cycle(&drops);
        mem::forget(n.next.read());
        drop(n);
        collect();
    });
    assert!(done, "collect() hung");
}

/// (tp-04) `collect()` waits for another thread's Phase 3, whose `Drop` waits for
/// a lock the caller holds.
#[test]
#[ignore]
fn tp04_collect_waits_on_foreign_drop_that_needs_callers_lock() {
    struct Locker {
        me: GcMutex<Option<Gc<Locker>>>,
        app: StdArc<StdMutex<()>>,
        in_drop: StdArc<AtomicBool>,
    }
    impl Drop for Locker {
        fn drop(&mut self) {
            self.in_drop.store(true, Ordering::SeqCst);
            drop(self.app.lock().unwrap());
        }
    }
    unsafe impl Trace for Locker {
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.me.trace(v)
        }
    }

    let app = StdArc::new(StdMutex::new(()));
    let in_drop = StdArc::new(AtomicBool::new(false));
    let held = app.lock().unwrap();
    let (app2, in_drop2) = (app.clone(), in_drop.clone());
    let t1 = thread::spawn(move || {
        let l = Gc::new(Locker { me: GcMutex::new(None), app: app2, in_drop: in_drop2 });
        *l.me.lock() = Some(l.clone());
        drop(l);
        collect();
    });
    while !in_drop.load(Ordering::SeqCst) {
        thread::yield_now();
    }
    // This thread has no garbage of its own; it only waits for t1's Phase 3.
    let done = finishes_within(Duration::from_secs(3), collect);
    drop(held);
    t1.join().unwrap();
    assert!(done, "collect() blocked on another thread's destructor");
}

/// (tp-19) A cycle dropped on a thread that stays alive is invisible to
/// `collect()` on every other thread.
#[test]
#[ignore]
fn tp19_collect_cannot_see_other_threads_garbage() {
    let drops = StdArc::new(AtomicUsize::new(0));
    let (d2, (tx, rx)) = (drops.clone(), mpsc::channel::<()>());
    let (ready_tx, ready_rx) = mpsc::channel();
    let t = thread::spawn(move || {
        drop(self_cycle(&d2));
        ready_tx.send(()).unwrap();
        let _ = rx.recv();
    });
    ready_rx.recv().unwrap();
    collect();
    let seen = drops.load(Ordering::SeqCst);
    drop(tx);
    t.join().unwrap();
    assert_eq!(seen, 1, "collect() on main reclaimed {seen} of 1 dead cycles");
}

/// (tc-02) 2^21 weak handles to one allocation abort the process.
#[test]
#[ignore]
fn tc02_two_million_weak_handles_abort() {
    let g = Gc::new(7u64);
    for _ in 0..(1u32 << 21) + 1 {
        mem::forget(Gc::downgrade(&g));
    }
    println!("survived");
}

/// (tc-02) 2^26 strong handles to one allocation abort the process.
#[test]
#[ignore]
fn tc02_sixty_seven_million_strong_handles_abort() {
    let g = Gc::new(7u64);
    for _ in 0..(1u32 << 26) + 1 {
        mem::forget(g.clone());
    }
    println!("survived");
}

/// (tc-01) A `Gc` dropped while a lock is held runs the destructors of unrelated
/// garbage on this thread; one that takes the same lock deadlocks against itself.
#[test]
#[ignore]
fn tc01_auto_collect_under_guard_self_deadlocks() {
    struct Registry {
        table: GcMutex<Vec<Gc<Node>>>,
    }
    unsafe impl Trace for Registry {
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.table.trace(v)
        }
    }
    struct Item {
        me: GcMutex<Option<Gc<Item>>>,
        reg: Gc<Registry>,
    }
    impl Drop for Item {
        fn drop(&mut self) {
            let _ = self.reg.table.lock().len();
        }
    }
    unsafe impl Trace for Item {
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.me.trace(v)?;
            self.reg.trace(v)
        }
    }

    let ok = finishes_within(Duration::from_secs(3), || {
        set_collect_threshold(usize::MAX);
        let drops = StdArc::new(AtomicUsize::new(0));
        let reg = Gc::new(Registry { table: GcMutex::new(Vec::new()) });
        let live = Gc::new(Node { next: GcRwLock::new(None), drops });
        reg.table.lock().push(live.clone());
        let item = Gc::new(Item { me: GcMutex::new(None), reg: reg.clone() });
        *item.me.lock() = Some(item.clone());
        drop(item);
        set_collect_threshold(1);
        // Dropping the popped handle (strong 2 -> 1) triggers auto-collection
        // while `table` is still locked.
        reg.table.lock().pop();
    });
    set_collect_threshold(usize::MAX);
    assert!(ok, "Gc::drop under a held GcMutex guard deadlocked in a foreign Drop");
}

/// (tc-07) `Gc::get_mut` scans the whole thread-local dirty buffer.
#[test]
#[ignore]
fn tc07_get_mut_is_linear_in_dirty_buffer() {
    set_collect_threshold(usize::MAX);
    let drops = StdArc::new(AtomicUsize::new(0));
    for n in [10_000usize, 20_000, 40_000, 80_000] {
        let mut nodes: Vec<Gc<Node>> = (0..n)
            .map(|_| Gc::new(Node { next: GcRwLock::new(None), drops: drops.clone() }))
            .collect();
        for g in &nodes {
            drop(g.clone());
        }
        let t = Instant::now();
        for g in &mut nodes {
            assert!(Gc::get_mut(g).is_some());
        }
        let per = t.elapsed().as_nanos() as f64 / n as f64;
        println!("{n:>6} dirty entries: {per:>9.0} ns per get_mut");
    }
}

/// (tc-08) Cost of the write barrier on an uncontended lock/unlock.
#[test]
#[ignore]
fn tc08_guard_drop_cost() {
    const N: u32 = 50_000_000;
    let plain = StdMutex::new(0u64);
    let t = Instant::now();
    for _ in 0..N {
        *plain.lock().unwrap() += 1;
    }
    let std_ns = t.elapsed().as_nanos() as f64 / N as f64;
    let gc = GcMutex::new(0u64);
    let t = Instant::now();
    for _ in 0..N {
        *gc.lock() += 1;
    }
    let gc_ns = t.elapsed().as_nanos() as f64 / N as f64;
    println!("std::sync::Mutex {std_ns:.2} ns, GcMutex {gc_ns:.2} ns per lock+unlock");
}
