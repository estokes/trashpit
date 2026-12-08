//! Panic-safety and isolated auto-collect regression tests.
//!
//! Kept in a separate integration-test binary from `basic_and_stress.rs` because
//! these tests intentionally panic inside `Drop::drop` during `collect()` or
//! adjust `set_collect_threshold`, which is process-wide state.
#![cfg(not(loom))]

use std::{
    panic,
    sync::{
        Arc as StdArc, Mutex as StdMutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};
use trashpit::{
    Gc, GcMutex, GcRwLock, ThinGc, Trace, TraceResult, Visitor, collect,
    set_collect_threshold,
};

static SERIAL: StdMutex<()> = StdMutex::new(());

struct PanicOnDrop {
    armed: bool,
    drops: StdArc<AtomicUsize>,
}

impl Drop for PanicOnDrop {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
        if self.armed {
            panic!("intentional panic in Drop");
        }
    }
}

unsafe impl Trace for PanicOnDrop {
    const MAY_CYCLE: bool = false;
    fn is_acyclic(&self) -> bool {
        true
    }
    fn trace(&self, _v: &mut Visitor<'_>) -> TraceResult {
        Ok(())
    }
}

struct CyclicPanic {
    next: GcRwLock<Option<Gc<CyclicPanic>>>,
    armed: bool,
    drops: StdArc<AtomicUsize>,
}

impl Drop for CyclicPanic {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
        if self.armed {
            panic!("intentional panic in CyclicPanic::drop");
        }
    }
}

unsafe impl Trace for CyclicPanic {
    fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
        self.next.trace(v)
    }
}

/// (tp-06) Panicking inside `Drop` on acyclic (`weak == 1` and `weak > 1`) and
/// cyclic (`s == 1 -> 0` with `weak == 1` and `DIRTY` `weak > 1`) handles must
/// still deallocate / release the collective weak pin without leaking.
#[test]
fn tp06_panic_in_drop_deallocates_and_releases_weak() {
    let _g = SERIAL.lock().unwrap();
    set_collect_threshold(usize::MAX);
    let drops = StdArc::new(AtomicUsize::new(0));

    // 1. Acyclic, weak == 1
    let res = panic::catch_unwind(panic::AssertUnwindSafe(|| {
        let g = Gc::new(PanicOnDrop { armed: true, drops: drops.clone() });
        drop(g);
    }));
    assert!(res.is_err());

    // 2. Acyclic, weak > 1
    let w = {
        let g = Gc::new(PanicOnDrop { armed: true, drops: drops.clone() });
        let w = Gc::downgrade(&g);
        let res = panic::catch_unwind(panic::AssertUnwindSafe(move || drop(g)));
        assert!(res.is_err());
        w
    };
    assert_eq!(w.strong_count(), 0);
    assert_eq!(w.weak_count(), 1, "the collective weak pin was not released");
    drop(w);

    // 3. Cyclic, s == 1 && weak == 1
    let res = panic::catch_unwind(panic::AssertUnwindSafe(|| {
        let g = Gc::new(CyclicPanic {
            next: GcRwLock::new(None),
            armed: true,
            drops: drops.clone(),
        });
        drop(g);
    }));
    assert!(res.is_err());

    // 4. Cyclic, s == 1 && weak > 1 (dirty buffer pin)
    let g = Gc::new(CyclicPanic {
        next: GcRwLock::new(None),
        armed: true,
        drops: drops.clone(),
    });
    let w = Gc::downgrade(&g);
    let res = panic::catch_unwind(panic::AssertUnwindSafe(move || {
        let g2 = g.clone();
        drop(g2); // queues DIRTY pin (`weak == 2`)
        drop(g);
    }));
    assert!(res.is_err());

    collect();
    assert_eq!(drops.load(Ordering::SeqCst), 4);
    assert_eq!(w.weak_count(), 1, "the collective weak pin was not released");
}

/// (tp-05) A panic inside Phase 3 `taken_values` drop must still drop remaining
/// taken values, run deferred value drops, release every weak pin (0 leaks),
/// clear `IN_PHASE3` / `PHASE3_STATE`, and leave `collect()` healthy.
#[test]
fn tp05_panic_in_phase3_drop_still_releases_all_pins() {
    let _g = SERIAL.lock().unwrap();
    set_collect_threshold(usize::MAX);
    collect();

    struct Bomb {
        next: GcRwLock<Option<(Gc<Bomb>, PanicOnDrop)>>,
        drops: StdArc<AtomicUsize>,
    }
    impl Drop for Bomb {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    unsafe impl Trace for Bomb {
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.next.trace(v)
        }
    }

    let bomb_drops = StdArc::new(AtomicUsize::new(0));
    let payload_drops = StdArc::new(AtomicUsize::new(0));
    let (weak_a, weak_b) = {
        let a = Gc::new(Bomb { next: GcRwLock::new(None), drops: bomb_drops.clone() });
        let b = Gc::new(Bomb { next: GcRwLock::new(None), drops: bomb_drops.clone() });
        *a.next.write() =
            Some((b.clone(), PanicOnDrop { armed: true, drops: payload_drops.clone() }));
        *b.next.write() =
            Some((a.clone(), PanicOnDrop { armed: false, drops: payload_drops.clone() }));
        (Gc::downgrade(&a), Gc::downgrade(&b))
    };

    let res = panic::catch_unwind(collect);
    assert!(res.is_err());
    // Both payloads and both cyclic boxes must have been dropped despite the panic.
    assert_eq!(payload_drops.load(Ordering::SeqCst), 2);
    assert_eq!(bomb_drops.load(Ordering::SeqCst), 2);
    // Only the two `WeakGc` handles may still pin the boxes.
    assert_eq!(weak_a.weak_count(), 1, "a collector weak pin was not released");
    assert_eq!(weak_b.weak_count(), 1, "a collector weak pin was not released");

    // Subsequent collections must still work cleanly (no stuck Phase 3 state).
    let healthy_drops = StdArc::new(AtomicUsize::new(0));
    {
        let n = Gc::new(CyclicPanic {
            next: GcRwLock::new(None),
            armed: false,
            drops: healthy_drops.clone(),
        });
        *n.next.write() = Some(n.clone());
    }
    collect();
    assert_eq!(healthy_drops.load(Ordering::SeqCst), 1);
}

/// (tp-07) Panicking inside `H::drop` on `ThinGc<H, T>` must still drop all `T`
/// slice elements, and panicking inside `H::is_acyclic` before allocation must
/// not leak.
#[test]
fn tp07_thin_gc_panic_in_header_drop_and_is_acyclic() {
    let _g = SERIAL.lock().unwrap();
    set_collect_threshold(usize::MAX);

    let hdr_drops = StdArc::new(AtomicUsize::new(0));
    let elem_drops = StdArc::new(AtomicUsize::new(0));

    let res = panic::catch_unwind(panic::AssertUnwindSafe(|| {
        let thin = ThinGc::from_header_and_iter(
            PanicOnDrop { armed: true, drops: hdr_drops.clone() },
            (0..8).map(|_| PanicOnDrop { armed: false, drops: elem_drops.clone() }),
        );
        drop(thin);
    }));
    assert!(res.is_err());
    assert_eq!(hdr_drops.load(Ordering::SeqCst), 1);
    assert_eq!(elem_drops.load(Ordering::SeqCst), 8);

    struct PanicAcyclic;
    unsafe impl Trace for PanicAcyclic {
        const MAY_CYCLE: bool = true;
        fn is_acyclic(&self) -> bool {
            panic!("intentional panic in is_acyclic");
        }
        fn trace(&self, _v: &mut Visitor<'_>) -> TraceResult {
            Ok(())
        }
    }

    let res = panic::catch_unwind(|| {
        let _ = ThinGc::from_header_and_iter(PanicAcyclic, [1u64, 2, 3].into_iter());
    });
    assert!(res.is_err());
}

/// (tp-04) Automatic collection triggered from `Gc::drop` must never block waiting
/// on another thread's Phase 3 teardown (so dropping a cyclic `Gc` while holding
/// an application lock that a foreign Phase-3 `Drop` needs cannot ABBA deadlock).
#[test]
fn tp04_auto_collect_does_not_wait_on_foreign_phase3() {
    let _g = SERIAL.lock().unwrap();
    set_collect_threshold(usize::MAX);
    collect();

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

    // While `held` is locked and `t1` is stuck in Phase 3 waiting for `app`,
    // trigger auto-collection on a second thread: it must return immediately.
    let (done_tx, done_rx) = mpsc::channel();
    let t2 = thread::spawn(move || {
        let d = StdArc::new(AtomicUsize::new(0));
        let n =
            Gc::new(CyclicPanic { next: GcRwLock::new(None), armed: false, drops: d });
        let n2 = n.clone();
        set_collect_threshold(1);
        drop(n2); // triggers auto-collect
        set_collect_threshold(usize::MAX);
        drop(n);
        let _ = done_tx.send(());
    });

    let finished = done_rx.recv_timeout(Duration::from_secs(3)).is_ok();
    drop(held);
    t1.join().unwrap();
    t2.join().unwrap();
    assert!(finished, "auto-collect blocked on another thread's Phase 3");
}
