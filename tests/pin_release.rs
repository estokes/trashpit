//! Checks that every path that releases a box's last pin frees the box.
//!
//! The check counts this thread's allocations against its deallocations, so the
//! test has a binary to itself: a collection also frees the registry entry of
//! any other thread that has exited, which would count against this thread.
#![cfg(not(loom))]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    panic::{self, AssertUnwindSafe},
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
};
use trashpit::{Gc, GcRwLock, GcSlice, Trace, TraceResult, Visitor, collect};

struct BalanceAlloc;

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
static ALLOC: BalanceAlloc = BalanceAlloc;

unsafe impl GlobalAlloc for BalanceAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        track(1);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        track(-1);
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        track(1);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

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
