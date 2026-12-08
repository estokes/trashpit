#![cfg(not(loom))]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};
use trashpit::{Gc, GcRwLock, Trace, TraceResult, Visitor, collect};

const LARGE_THRESHOLD: usize = 16 * 1024;

struct CountingAlloc;

static COUNTING: AtomicBool = AtomicBool::new(false);
static LARGE_ALLOCS: AtomicUsize = AtomicUsize::new(0);
static LARGE_BYTES: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) && layout.size() >= LARGE_THRESHOLD {
            LARGE_ALLOCS.fetch_add(1, Ordering::Relaxed);
            LARGE_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) && layout.size() >= LARGE_THRESHOLD {
            LARGE_ALLOCS.fetch_add(1, Ordering::Relaxed);
            LARGE_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) && new_size >= LARGE_THRESHOLD {
            LARGE_ALLOCS.fetch_add(1, Ordering::Relaxed);
            LARGE_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

struct SelfCycle {
    next: GcRwLock<Option<Gc<SelfCycle>>>,
}

unsafe impl Trace for SelfCycle {
    fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
        self.next.trace(v)
    }
}

fn make_self_cycles(n: usize) {
    for _ in 0..n {
        let node = Gc::new(SelfCycle { next: GcRwLock::new(None) });
        *node.next.write() = Some(node.clone());
        drop(node);
    }
}

/// (tc-11) Steady-state automatic collections at the default threshold must
/// perform zero large (>= 16 KiB) collector-buffer allocations.
#[test]
#[cfg_attr(
    miri,
    ignore = "checks allocation counts at the default threshold, not memory safety"
)]
fn steady_state_auto_collect_does_zero_large_allocations() {
    // Warm up two default-threshold automatic collections (8,192 drops each).
    make_self_cycles(8_192 * 2);
    collect();

    LARGE_ALLOCS.store(0, Ordering::Relaxed);
    LARGE_BYTES.store(0, Ordering::Relaxed);
    COUNTING.store(true, Ordering::SeqCst);

    // Run 4 full default-threshold automatic collections in steady state.
    make_self_cycles(8_192 * 4);
    collect();

    COUNTING.store(false, Ordering::SeqCst);
    let allocs = LARGE_ALLOCS.load(Ordering::Relaxed);
    let bytes = LARGE_BYTES.load(Ordering::Relaxed);
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "steady-state automatic collections performed {allocs} large allocs ({bytes} bytes)"
    );
}
