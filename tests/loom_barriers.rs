//! Loom models aimed at the collector's write barriers: each one fails if the
//! barrier it names is removed.
#![cfg(loom)]

use loom::{model::Builder, thread};
use trashpit::{Gc, GcMutex, GcRwLock, Trace, TraceResult, Visitor, collect};

struct Holder {
    next: GcRwLock<Option<Gc<TwoSlots>>>,
}

unsafe impl Trace for Holder {
    fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
        self.next.trace(v)
    }
}

struct TwoSlots {
    first: GcMutex<Option<Gc<Holder>>>,
    second: GcMutex<Option<Gc<Holder>>>,
}

unsafe impl Trace for TwoSlots {
    fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
        self.first.trace(v)?;
        self.second.trace(v)
    }
}

/// Lock write barrier (`write_epoch`). `holder -> slots`, `slots.first -> holder`,
/// and the mutator owns the only external handle (to `holder`). It moves the
/// handle in `first` to `second` while `collect()` runs. A DFS that reads `first`
/// before the move and `second` after it counts one handle twice, and the extra
/// count stands in for the mutator's own handle.
#[test]
fn loom_handle_moved_between_locks_is_not_counted_twice() {
    let mut b = Builder::new();
    if b.preemption_bound.is_none() {
        b.preemption_bound = Some(3);
    }
    b.check(|| {
        let holder = Gc::new(Holder { next: GcRwLock::new(None) });
        let slots = Gc::new(TwoSlots {
            first: GcMutex::new(Some(holder.clone())),
            second: GcMutex::new(None),
        });
        *holder.next.write() = Some(slots.clone());
        drop(slots);

        let mutator = thread::spawn(move || {
            {
                let next = holder.next.read();
                let slots = next.as_ref().unwrap();
                let moved = slots.first.lock().take();
                *slots.second.lock() = moved;
            }
            holder
        });

        collect();
        let holder = mutator.join().unwrap();
        {
            let next = holder.next.read_alive().expect("a reachable lock was cleared");
            let slots = next.as_ref().expect("a reachable edge was cleared");
            assert!(slots.second.lock_alive().is_some_and(|s| s.is_some()));
        }
        drop(holder);
        collect();
    });
}

struct Ring {
    next: GcRwLock<Option<Gc<Ring>>>,
}

unsafe impl Trace for Ring {
    fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
        self.next.trace(v)
    }
}

/// Drop barrier (`touched` stamp when `DFS_PIN` is set): a mutator walks its
/// sole external handle read-only around a 2-node ring (`A <-> B`) while
/// `collect()` runs. No lock is written; the `DFS_PIN == 0` fast path may
/// drop a node before the collector pins it, and the slow path must fire once
/// the walk drops a node that `pin_for_dfs` has pinned.
#[test]
fn loom_drop_barrier_hand_over_hand_2_node() {
    let mut b = Builder::new();
    if b.preemption_bound.is_none() {
        b.preemption_bound = Some(2);
    }
    b.check(|| {
        let a = Gc::new(Ring { next: GcRwLock::new(None) });
        let b_node = Gc::new(Ring { next: GcRwLock::new(None) });
        *a.next.write() = Some(b_node.clone());
        *b_node.next.write() = Some(a.clone());
        // Queue `b_node` as dirty so `collect()` traces `B -> A` while `a` is
        // held externally. Also dirty `a` once so the already-dirty fast path
        // is exercised under loom.
        drop(a.clone());
        drop(b_node);

        let mutator = thread::spawn(move || {
            let next = a.next.read().as_ref().unwrap().clone();
            drop(a);
            let back = next.next.read().as_ref().unwrap().clone();
            drop(next);
            back
        });

        collect();
        let live = mutator.join().unwrap();
        let peer = live
            .next
            .read_alive()
            .expect("a reachable lock was cleared")
            .as_ref()
            .expect("a reachable edge was cleared")
            .clone();
        assert!(peer.next.read_alive().is_some(), "peer's reachable lock was cleared");
        drop(peer);
        drop(live);
        collect();
    });
}

/// Hand-over-hand walk over a 3-node ring (`A -> B -> C -> A`) while
/// `collect()` runs, exercising the `DFS_PIN == 0` fast path across multiple
/// unpinned hops before returning to a pinned node.
#[test]
fn loom_drop_barrier_hand_over_hand_3_node() {
    let mut b = Builder::new();
    if b.preemption_bound.is_none() {
        b.preemption_bound = Some(2);
    }
    b.check(|| {
        let a = Gc::new(Ring { next: GcRwLock::new(None) });
        let b_node = Gc::new(Ring { next: GcRwLock::new(None) });
        let c = Gc::new(Ring { next: GcRwLock::new(None) });
        *a.next.write() = Some(b_node.clone());
        *b_node.next.write() = Some(c.clone());
        *c.next.write() = Some(a.clone());
        drop(b_node);
        drop(c);

        let mutator = thread::spawn(move || {
            let n1 = a.next.read().as_ref().unwrap().clone();
            drop(a);
            let n2 = n1.next.read().as_ref().unwrap().clone();
            drop(n1);
            let n3 = n2.next.read().as_ref().unwrap().clone();
            drop(n2);
            n3
        });

        collect();
        let live = mutator.join().unwrap();
        assert!(live.next.read_alive().is_some(), "a reachable lock was cleared");
        drop(live);
        collect();
    });
}
