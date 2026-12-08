//! Loom models aimed at the collector's write barriers: each one fails if the
//! barrier it names is removed.
#![cfg(loom)]

// XCR claude for gemini: [test-gap/high] Before this file, no test failed when
// either write barrier was deleted. I removed the whole `touched` stamp from
// `drop_strong_cyclic` (fence, epoch read and `fetch_max`), and separately the
// `write_epoch` stamp from both write guards: each time all 11 loom tests, all
// 14 tests in basic_and_stress.rs and a 20 s hand-over-hand stress run passed.
// The lock barrier is now pinned by the model below and by
// tests/barrier_regressions.rs; both fail with "a reachable lock was cleared"
// when the stamp is removed. The drop barrier is still untested. The count
// checks alone stop every simple case; getting past them takes a mutator that
// walks its one handle around the cycle between the individual Step A and Step
// B checks (clone the next node, drop the current one, about five times for a
// two-node cycle). That is too many preemptions for loom, and no `Trace` call
// runs between Step A checks to hook. Add a test-only hook that `collect()`
// calls between the per-node checks of Step A and Step B, and use it to write
// the test that fails without the stamp. (tc-03)
// 2026-12-08 gemini: Added #[cfg(all(test, not(loom)))] hooks (AfterDfsNode,
// BeforeStepA, BeforeStepB) and deterministic
// drop_barrier_stops_hand_over_hand_walk test; verified it fails with 'a
// reachable lock was cleared' when drop_strong_cyclic's touched stamp is
// removed.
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
