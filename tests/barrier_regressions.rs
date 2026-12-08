//! Deterministic interleaving tests for the collector's write barriers.
//!
//! `Trace::trace` runs on the collecting thread at a known point of the DFS, so a
//! test type can use it to hand control to a mutator thread and wait for it. That
//! places a mutation at an exact point of a collection with real threads and no
//! scheduler luck.
#![cfg(not(loom))]

use std::{
    sync::{
        Mutex as StdMutex,
        atomic::{AtomicUsize, Ordering},
        mpsc::{Receiver, Sender, channel},
    },
    thread,
};
use trashpit::{
    Gc, GcMutex, Trace, TraceResult, Visitor, collect, set_collect_threshold,
};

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
