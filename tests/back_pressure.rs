//! Checks that threads making garbage flat out cannot outrun the collector.
//!
//! The test counts every node created and dropped in the process and needs
//! automatic collection left at its default, so it has a binary to itself.
#![cfg(not(loom))]

use std::{
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    thread,
    time::{Duration, Instant},
};
use trashpit::{Gc, GcMutex, Trace, TraceResult, Visitor, collect};

static CREATED: AtomicUsize = AtomicUsize::new(0);
static DROPPED: AtomicUsize = AtomicUsize::new(0);

struct Node {
    next: GcMutex<Option<Gc<Node>>>,
}

unsafe impl Trace for Node {
    fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
        self.next.trace(v)
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        DROPPED.fetch_add(1, Ordering::Relaxed);
    }
}

fn make_self_cycle() {
    let n = Gc::new(Node { next: GcMutex::new(None) });
    *n.next.lock() = Some(n.clone());
    CREATED.fetch_add(1, Ordering::Relaxed);
}

#[test]
#[cfg_attr(miri, ignore)]
fn garbage_from_two_busy_threads_stays_bounded() {
    const MOST_WAITING: usize = 64 * 8192;
    let stop = AtomicBool::new(false);
    let most_waiting = thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    make_self_cycle();
                }
            });
        }
        let end = Instant::now() + Duration::from_secs(2);
        let mut most = 0;
        while Instant::now() < end {
            thread::sleep(Duration::from_millis(1));
            let created = CREATED.load(Ordering::Relaxed);
            most = most.max(created.saturating_sub(DROPPED.load(Ordering::Relaxed)));
        }
        stop.store(true, Ordering::Relaxed);
        most
    });
    collect();
    assert!(
        most_waiting < MOST_WAITING,
        "{most_waiting} unreachable cycles were waiting for collection at once"
    );
}
