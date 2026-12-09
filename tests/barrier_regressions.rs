//! Deterministic interleaving tests for the collector's write barriers.
//!
//! `Trace::trace` runs on the collecting thread at a known point of the DFS, so a
//! test type can use it to hand control to a mutator thread and wait for it. That
//! places a mutation at an exact point of a collection with real threads and no
//! scheduler luck.
#![cfg(not(loom))]

use std::{
    sync::{
        Arc, Mutex as StdMutex,
        atomic::{AtomicUsize, Ordering},
        mpsc::{Receiver, Sender, channel},
    },
    thread,
};
use trashpit::{
    Gc, GcMutex, GcOnceLock, GcRwLock, Trace, TraceResult, Visitor, collect,
    set_collect_threshold,
};

// An explicit `collect()` traces every thread's boxes, so one test's collection
// would otherwise run the other test's `trace` hand-off before it is set up.
static SERIAL: StdMutex<()> = StdMutex::new(());

struct Holder {
    next: GcMutex<Option<Gc<TwoSlots>>>,
}

unsafe impl Trace for Holder {
    fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
        self.next.trace(v)
    }
}

struct TwoSlots {
    first: GcMutex<Option<Gc<Holder>>>,
    second: GcMutex<Option<Gc<Holder>>>,
    traces: AtomicUsize,
    between_slots: StdMutex<(Sender<()>, Receiver<()>)>,
}

unsafe impl Trace for TwoSlots {
    fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
        self.first.trace(v)?;
        if self.traces.fetch_add(1, Ordering::SeqCst) == 0 {
            let chan = self.between_slots.lock().unwrap();
            chan.0.send(()).unwrap();
            chan.1.recv().unwrap();
        }
        self.second.trace(v)
    }
}

/// `holder -> slots`, `slots.first -> holder`, and the mutator owns the only
/// external handle (to `holder`). After the DFS has counted the handle in `first`
/// the mutator moves it to `second`, where the DFS counts it again. That second
/// count stands in for the mutator's own handle, so only the lock write barrier
/// stops the collector from clearing a cycle the mutator can still reach.
#[test]
fn handle_moved_between_locks_during_dfs_is_not_counted_twice() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    set_collect_threshold(usize::MAX);
    let (to_mutator, from_collector) = channel();
    let (to_collector, from_mutator) = channel();
    let holder = Gc::new(Holder { next: GcMutex::new(None) });
    let slots = Gc::new(TwoSlots {
        first: GcMutex::new(Some(holder.clone())),
        second: GcMutex::new(None),
        traces: AtomicUsize::new(0),
        between_slots: StdMutex::new((to_mutator, from_mutator)),
    });
    *holder.next.lock() = Some(slots.clone());

    let mutator = thread::spawn(move || {
        from_collector.recv().unwrap();
        {
            let next = holder.next.lock();
            let slots = next.as_ref().unwrap();
            let moved = slots.first.lock().take();
            *slots.second.lock() = moved;
        }
        to_collector.send(()).unwrap();
        holder
    });

    // The last handle this thread owns: `slots` becomes a collection candidate.
    drop(slots);
    collect();

    let holder = mutator.join().unwrap();
    let next = holder.next.lock_alive().expect("a reachable lock was cleared");
    let slots = next.as_ref().expect("a reachable edge was cleared");
    assert!(slots.first.lock_alive().is_some());
    assert!(slots.second.lock_alive().is_some_and(|s| s.is_some()));
}

struct Parent {
    child: GcMutex<Option<Gc<Child>>>,
    traces: AtomicUsize,
    after_child: StdMutex<(Sender<()>, Receiver<()>)>,
}

unsafe impl Trace for Parent {
    fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
        let res = self.child.trace(v);
        if self.traces.fetch_add(1, Ordering::SeqCst) == 0 {
            let chan = self.after_child.lock().unwrap();
            chan.0.send(()).unwrap();
            chan.1.recv().unwrap();
        }
        res
    }
}

struct Child {
    parent: GcRwLock<Option<Gc<Parent>>>,
    this: GcOnceLock<Gc<Child>>,
    drops: Arc<AtomicUsize>,
}

impl Drop for Child {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

unsafe impl Trace for Child {
    fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
        self.parent.trace(v)?;
        self.this.trace(v)
    }
}

/// `parent.child -> child`, `child.parent -> parent`, and the mutator owns the
/// only external handle (to `child`). The DFS traces `parent` first and counts
/// the handle in `parent.child`. Before the DFS reaches `child`, the mutator
/// moves that handle into `child.this`, which has no write barrier, so the DFS
/// counts it a second time in place of the mutator's own handle. No count
/// changes and no handle is dropped: only re-checking `parent.child`'s write
/// stamp when the candidates are validated stops the collector from clearing a
/// cycle the mutator still holds.
#[test]
fn handle_moved_out_of_a_traced_lock_into_a_once_lock_is_not_counted_twice() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    set_collect_threshold(usize::MAX);
    collect();
    let drops = Arc::new(AtomicUsize::new(0));
    let (to_mutator, from_collector) = channel();
    let (to_collector, from_mutator) = channel();
    let child = Gc::new(Child {
        parent: GcRwLock::new(None),
        this: GcOnceLock::new(),
        drops: drops.clone(),
    });
    let parent = Gc::new(Parent {
        child: GcMutex::new(Some(child.clone())),
        traces: AtomicUsize::new(0),
        after_child: StdMutex::new((to_mutator, from_mutator)),
    });
    // Queue `parent` so the collection starts its DFS there, then hand this
    // thread's handle to the cycle.
    drop(parent.clone());
    *child.parent.write() = Some(parent);

    let mutator = thread::spawn(move || {
        from_collector.recv().unwrap();
        {
            let parent = child.parent.read();
            let moved = parent.as_ref().unwrap().child.lock().take().unwrap();
            assert!(child.this.set(moved).is_ok());
        }
        to_collector.send(()).unwrap();
        child
    });
    collect();

    let child = mutator.join().unwrap();
    {
        let parent = child.parent.read_alive().expect("a reachable lock was cleared");
        let parent = parent.as_ref().expect("a reachable edge was cleared");
        assert!(parent.child.lock_alive().is_some_and(|c| c.is_none()));
    }
    assert!(child.this.get().is_some_and(|this| Gc::ptr_eq(this, &child)));
    assert_eq!(drops.load(Ordering::SeqCst), 0);

    drop(child);
    collect();
    assert_eq!(drops.load(Ordering::SeqCst), 1, "the cycle was never collected");
}
