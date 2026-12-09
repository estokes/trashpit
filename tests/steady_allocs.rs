#![cfg(not(loom))]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    panic::{self, AssertUnwindSafe},
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
};
use trashpit::{Gc, GcRwLock, GcSlice, Trace, TraceResult, Visitor, collect};

const LARGE_THRESHOLD: usize = 16 * 1024;

struct CountingAlloc;

static COUNTING: AtomicBool = AtomicBool::new(false);
static LARGE_ALLOCS: AtomicUsize = AtomicUsize::new(0);
static LARGE_BYTES: AtomicUsize = AtomicUsize::new(0);

// Allocations minus deallocations made by this thread while `TRACKING` is set.
// Both are const-initialized and have no destructor, so the allocator can read
// them at any point in a thread's life without allocating.
thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static LIVE: Cell<isize> = const { Cell::new(0) };
}

fn track(delta: isize) {
    if TRACKING.get() {
        LIVE.set(LIVE.get() + delta);
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        track(1);
        if COUNTING.load(Ordering::Relaxed) && layout.size() >= LARGE_THRESHOLD {
            LARGE_ALLOCS.fetch_add(1, Ordering::Relaxed);
            LARGE_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        track(-1);
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        track(1);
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

// The two tests share the collector and this thread's dirty buffer.
static SERIAL: Mutex<()> = Mutex::new(());

static NODE_DROPS: AtomicUsize = AtomicUsize::new(0);

// Handshake for the roles that hand off: the collector parks inside `trace` (so
// it holds `DFS_PIN` on the node) until the helper thread has dropped the
// node's last handle. The collector then owns the drop of the node's value.
const IDLE: usize = 0;
const ARMED: usize = 1;
const TRACING: usize = 2;
const DROPPED: usize = 3;
const EXIT: usize = 4;
static HANDOFF_STAGE: AtomicUsize = AtomicUsize::new(IDLE);
static HANDOFF: Mutex<Option<Gc<Node>>> = Mutex::new(None);

#[derive(Clone, Copy, PartialEq)]
enum Role {
    Plain,
    PanicOnDrop,
    DropLastHandleDuringTrace,
    DropLastHandleDuringTraceThenPanic,
}

impl Role {
    fn panics_on_drop(self) -> bool {
        matches!(self, Self::PanicOnDrop | Self::DropLastHandleDuringTraceThenPanic)
    }

    fn hands_off(self) -> bool {
        matches!(
            self,
            Self::DropLastHandleDuringTrace | Self::DropLastHandleDuringTraceThenPanic
        )
    }
}

struct Node {
    next: GcRwLock<Option<Gc<Node>>>,
    role: Role,
}

impl Node {
    fn new(role: Role) -> Gc<Self> {
        Gc::new(Self { next: GcRwLock::new(None), role })
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        NODE_DROPS.fetch_add(1, Ordering::Relaxed);
        if self.role.panics_on_drop() {
            panic!("node drop panics");
        }
    }
}

unsafe impl Trace for Node {
    fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
        if self.role.hands_off()
            && HANDOFF_STAGE
                .compare_exchange(ARMED, TRACING, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
        {
            while HANDOFF_STAGE.load(Ordering::SeqCst) != DROPPED {
                thread::yield_now();
            }
        }
        self.next.trace(v)
    }
}

struct AcyclicPanicOnDrop;

impl Drop for AcyclicPanicOnDrop {
    fn drop(&mut self) {
        panic!("acyclic drop panics");
    }
}

unsafe impl Trace for AcyclicPanicOnDrop {
    const MAY_CYCLE: bool = false;

    fn trace(&self, _v: &mut Visitor<'_>) -> TraceResult {
        Ok(())
    }
}

/// Queue a node whose last handle the helper thread drops while the next
/// collection is tracing it.
fn arm_hand_off(role: Role) {
    let n = Node::new(role);
    drop(n.clone());
    *HANDOFF.lock().unwrap() = Some(n);
    HANDOFF_STAGE.store(ARMED, Ordering::SeqCst);
}

fn make_panicking_cycle() {
    let a = Node::new(Role::PanicOnDrop);
    let b = Node::new(Role::Plain);
    *a.next.write() = Some(b.clone());
    *b.next.write() = Some(a.clone());
}

fn make_self_cycles(n: usize) {
    for _ in 0..n {
        let node = Node::new(Role::Plain);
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
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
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

/// Run `scenario` once to grow the collector's buffers and any lazily created
/// runtime state, then return this thread's allocations minus deallocations
/// over a second run.
fn live_after(mut scenario: impl FnMut()) -> isize {
    scenario();
    LIVE.set(0);
    TRACKING.set(true);
    scenario();
    TRACKING.set(false);
    LIVE.get()
}

/// Every box is freed exactly when its last handle and its last internal pin
/// are gone, on each path that releases a pin. A pin that is never released
/// leaks the allocation with no other visible effect, so each scenario checks
/// that this thread's allocations and deallocations balance.
#[test]
fn every_pin_release_path_frees_the_box() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    collect();

    assert_eq!(live_after(|| drop(Gc::new(7u64))), 0, "acyclic box");
    assert_eq!(live_after(|| drop(GcSlice::from([1u64, 2, 3]))), 0, "acyclic slice");
    assert_eq!(
        live_after(|| drop(Gc::try_unwrap(Gc::new(String::from("x"))).ok().unwrap())),
        0,
        "try_unwrap"
    );
    assert_eq!(
        live_after(|| {
            let n = Node::new(Role::Plain);
            drop(n.clone());
            drop(n);
            collect();
        }),
        0,
        "dead box still in the dirty buffer when a collection drains it"
    );
    assert_eq!(
        live_after(|| {
            for _ in 0..1024 {
                let n = Node::new(Role::Plain);
                drop(n.clone());
                drop(n);
            }
            collect();
        }),
        0,
        "dead boxes compacted out of the dirty buffer"
    );
    assert_eq!(
        live_after(|| {
            make_self_cycles(3);
            collect();
        }),
        0,
        "collected cycles"
    );
    assert_eq!(
        live_after(|| {
            let n = Node::new(Role::Plain);
            drop(n.clone());
            collect();
            drop(n);
        }),
        0,
        "reachable box traced by a collection"
    );

    let helper = thread::spawn(|| {
        loop {
            match HANDOFF_STAGE.load(Ordering::SeqCst) {
                TRACING => {
                    drop(HANDOFF.lock().unwrap().take());
                    HANDOFF_STAGE.store(DROPPED, Ordering::SeqCst);
                }
                EXIT => break,
                _ => thread::yield_now(),
            }
        }
    });
    assert_eq!(
        live_after(|| {
            let dropped = NODE_DROPS.load(Ordering::Relaxed);
            arm_hand_off(Role::DropLastHandleDuringTrace);
            collect();
            assert_eq!(HANDOFF_STAGE.load(Ordering::SeqCst), DROPPED);
            assert_eq!(NODE_DROPS.load(Ordering::Relaxed), dropped + 1);
        }),
        0,
        "last handle dropped while the collector was tracing the box"
    );
    assert_eq!(
        live_after(|| {
            let dropped = NODE_DROPS.load(Ordering::Relaxed);
            arm_hand_off(Role::DropLastHandleDuringTraceThenPanic);
            assert!(panic::catch_unwind(collect).is_err());
            assert_eq!(HANDOFF_STAGE.load(Ordering::SeqCst), DROPPED);
            assert_eq!(NODE_DROPS.load(Ordering::Relaxed), dropped + 1);
            collect();
        }),
        0,
        "the collector's drop of that box's value panics"
    );
    assert_eq!(
        live_after(|| {
            let dropped = NODE_DROPS.load(Ordering::Relaxed);
            make_panicking_cycle();
            arm_hand_off(Role::DropLastHandleDuringTrace);
            assert!(panic::catch_unwind(collect).is_err());
            assert_eq!(HANDOFF_STAGE.load(Ordering::SeqCst), DROPPED);
            assert_eq!(NODE_DROPS.load(Ordering::Relaxed), dropped + 3);
            collect();
        }),
        0,
        "a collected cycle's drop panics before the collector drops that box's value"
    );
    HANDOFF_STAGE.store(EXIT, Ordering::SeqCst);
    helper.join().unwrap();

    assert_eq!(
        live_after(|| {
            let acyclic = panic::catch_unwind(|| drop(Gc::new(AcyclicPanicOnDrop)));
            assert!(acyclic.is_err());
            let unique = panic::catch_unwind(|| drop(Node::new(Role::PanicOnDrop)));
            assert!(unique.is_err());
            let n = Node::new(Role::PanicOnDrop);
            drop(n.clone());
            let dirty = panic::catch_unwind(AssertUnwindSafe(move || drop(n)));
            assert!(dirty.is_err());
            collect();
        }),
        0,
        "drop of the value panics"
    );
    assert_eq!(
        live_after(|| {
            make_panicking_cycle();
            assert!(panic::catch_unwind(collect).is_err());
            collect();
        }),
        0,
        "drop of a collected cycle's value panics"
    );
}
