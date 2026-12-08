#![cfg(not(loom))]

use std::{
    panic::{self, AssertUnwindSafe},
    sync::{
        Arc as StdArc, Barrier, Mutex as StdMutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
};
use trashpit::{
    Gc, GcMutex, GcOnceLock, GcRwLock, GcSlice, HeaderSlice, ThinGc, Trace, TraceResult,
    Visitor, WeakGc, collect, set_collect_threshold,
};

// ---------------------------------------------------------------------------
// Test types
// ---------------------------------------------------------------------------

struct DropCounter {
    _id: usize,
    drops: StdArc<AtomicUsize>,
}

impl Drop for DropCounter {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

unsafe impl Trace for DropCounter {
    const MAY_CYCLE: bool = false;

    fn is_acyclic(&self) -> bool {
        true
    }

    fn trace(&self, _visitor: &mut Visitor<'_>) -> TraceResult {
        Ok(())
    }
}

struct RwNode {
    id: usize,
    next: GcRwLock<Option<Gc<RwNode>>>,
    drops: StdArc<AtomicUsize>,
}

impl RwNode {
    fn new(id: usize, drops: StdArc<AtomicUsize>) -> Gc<Self> {
        Gc::new(Self { id, next: GcRwLock::new(None), drops })
    }
}

impl Drop for RwNode {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

unsafe impl Trace for RwNode {
    const MAY_CYCLE: bool = true;

    fn is_acyclic(&self) -> bool {
        false
    }

    fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
        self.next.trace(visitor)
    }
}

struct MutexNode {
    next: GcMutex<Vec<Gc<MutexNode>>>,
    drops: StdArc<AtomicUsize>,
}

impl Drop for MutexNode {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

unsafe impl Trace for MutexNode {
    const MAY_CYCLE: bool = true;

    fn is_acyclic(&self) -> bool {
        false
    }

    fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
        self.next.trace(visitor)
    }
}

struct OnceNode {
    next: GcOnceLock<Gc<OnceNode>>,
    drops: StdArc<AtomicUsize>,
}

impl Drop for OnceNode {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

unsafe impl Trace for OnceNode {
    const MAY_CYCLE: bool = true;

    fn is_acyclic(&self) -> bool {
        false
    }

    fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
        self.next.trace(visitor)
    }
}

/// Dynamic acyclic/cyclic enum (models `Type` or `Value`).
#[derive(Clone)]
enum DynVal {
    Int(i64),
    Pair(Gc<DynVal>, Gc<DynVal>),
    Slice(GcSlice<DynVal>),
    Cell(Gc<GcRwLock<Option<DynVal>>>),
}

unsafe impl Trace for DynVal {
    const MAY_CYCLE: bool = true;

    fn is_acyclic(&self) -> bool {
        match self {
            DynVal::Int(_) => true,
            DynVal::Pair(a, b) => Gc::is_acyclic(a) && Gc::is_acyclic(b),
            DynVal::Slice(s) => ThinGc::is_acyclic(s),
            DynVal::Cell(_) => false,
        }
    }

    fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
        match self {
            DynVal::Int(_) => Ok(()),
            DynVal::Pair(a, b) => {
                a.trace(visitor)?;
                b.trace(visitor)
            }
            DynVal::Slice(s) => s.trace(visitor),
            DynVal::Cell(c) => c.trace(visitor),
        }
    }
}

// ---------------------------------------------------------------------------
// Basic, acyclic, cycle, and WeakGc tests
// ---------------------------------------------------------------------------

#[test]
fn acyclic_fast_path_and_refresh() {
    let drops = StdArc::new(AtomicUsize::new(0));
    let a = Gc::new(DropCounter { _id: 1, drops: drops.clone() });
    assert!(Gc::is_acyclic(&a));
    let b = a.clone();
    assert_eq!(Gc::strong_count(&a), 2);
    drop(a);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    drop(b);
    assert_eq!(drops.load(Ordering::SeqCst), 1);

    // Dynamic acyclic propagation in `DynVal`.
    let x = Gc::new(DynVal::Int(42));
    assert!(Gc::is_acyclic(&x));
    let pair = Gc::new(DynVal::Pair(x.clone(), x.clone()));
    assert!(Gc::is_acyclic(&pair));
    let slice_val = Gc::new(DynVal::Slice([DynVal::Int(1), DynVal::Int(2)].into()));
    assert!(Gc::is_acyclic(&slice_val));
    assert!(matches!(&*x, DynVal::Int(42)));

    let mut cell_pair = Gc::new(DynVal::Int(1));
    assert!(Gc::is_acyclic(&cell_pair));
    // `get_mut` conservatively clears ACYCLIC.
    {
        let r = Gc::get_mut(&mut cell_pair).unwrap();
        *r = DynVal::Cell(Gc::new(GcRwLock::new(None)));
    }
    assert!(!Gc::is_acyclic(&cell_pair));
    Gc::refresh_acyclic(&mut cell_pair);
    assert!(!Gc::is_acyclic(&cell_pair));

    // Replacing back with an acyclic value and refreshing restores ACYCLIC.
    *Gc::get_mut(&mut cell_pair).unwrap() = DynVal::Int(99);
    assert!(!Gc::is_acyclic(&cell_pair));
    Gc::refresh_acyclic(&mut cell_pair);
    assert!(Gc::is_acyclic(&cell_pair));
}

#[test]
fn rwlock_mutex_and_oncelock_cycles_collect() {
    let drops = StdArc::new(AtomicUsize::new(0));

    // 1. Self-cycle via GcRwLock
    {
        let n = RwNode::new(1, drops.clone());
        *n.next.write() = Some(n.clone());
        drop(n);
    }
    collect();
    assert_eq!(drops.load(Ordering::SeqCst), 1);

    // 2. 3-node cycle via GcRwLock
    {
        let a = RwNode::new(1, drops.clone());
        let b = RwNode::new(2, drops.clone());
        let c = RwNode::new(3, drops.clone());
        *a.next.write() = Some(b.clone());
        *b.next.write() = Some(c.clone());
        *c.next.write() = Some(a.clone());
    }
    collect();
    assert_eq!(drops.load(Ordering::SeqCst), 4);

    // 3. Cycle via GcMutex
    {
        let a =
            Gc::new(MutexNode { next: GcMutex::new(Vec::new()), drops: drops.clone() });
        let b =
            Gc::new(MutexNode { next: GcMutex::new(Vec::new()), drops: drops.clone() });
        a.next.lock().push(b.clone());
        b.next.lock().push(a.clone());
    }
    collect();
    assert_eq!(drops.load(Ordering::SeqCst), 6);

    // 4. Cycle via GcOnceLock
    {
        let a = Gc::new(OnceNode { next: GcOnceLock::new(), drops: drops.clone() });
        let b = Gc::new(OnceNode { next: GcOnceLock::new(), drops: drops.clone() });
        assert!(a.next.set(b.clone()).is_ok());
        assert!(b.next.set(a.clone()).is_ok());
        assert!(a.next.get().is_some());
    }
    collect();
    assert_eq!(drops.load(Ordering::SeqCst), 8);
}

#[test]
fn cycle_pointing_to_reachable_node_keeps_reachable_alive() {
    let drops = StdArc::new(AtomicUsize::new(0));
    let live = RwNode::new(100, drops.clone());
    {
        let a = RwNode::new(1, drops.clone());
        let b = RwNode::new(2, drops.clone());
        // Dead cycle a <-> b, with a also referencing live via DynVal pair
        *a.next.write() = Some(b.clone());
        *b.next.write() = Some(a.clone());
        let c = RwNode::new(3, drops.clone());
        *c.next.write() = Some(live.clone());
        drop(c); // non-cyclic, drops immediately
    }
    collect();
    assert_eq!(drops.load(Ordering::SeqCst), 3);
    assert_eq!(live.id, 100);
    assert_eq!(Gc::strong_count(&live), 1);
    drop(live);
    assert_eq!(drops.load(Ordering::SeqCst), 4);
}

#[test]
fn weak_gc_does_not_pin_cycle_and_expires_cleanly() {
    let drops = StdArc::new(AtomicUsize::new(0));
    let weak: WeakGc<RwNode>;
    {
        let a = RwNode::new(1, drops.clone());
        let b = RwNode::new(2, drops.clone());
        *a.next.write() = Some(b.clone());
        *b.next.write() = Some(a.clone());
        weak = Gc::downgrade(&a);
        assert_eq!(Gc::weak_count(&a), 1);
        assert!(weak.upgrade().is_some());
    }
    // Cycle still alive until collect, so weak can still upgrade before collect.
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    collect();
    assert_eq!(drops.load(Ordering::SeqCst), 2);
    assert!(weak.upgrade().is_none());
    assert_eq!(weak.strong_count(), 0);
    drop(weak);
}

#[test]
fn chunkmap_recycling_and_as_ptr_mut_provenance() {
    let drops = StdArc::new(AtomicUsize::new(0));
    let mut node = RwNode::new(10, drops.clone());
    let clone = node.clone();
    // Dropping `clone` puts `node` in this thread's local dirty buffer (weak == 2).
    drop(clone);
    // `get_mut` must clean the local dirty buffer so recycling succeeds.
    assert!(Gc::get_mut(&mut node).is_some());
    assert_eq!(Gc::weak_count(&node), 0);

    // Simulate `immutable-chunkmap`'s `Node::make_mut_ptr`: make_mut -> as_ptr -> *mut.
    #[derive(Clone)]
    struct BoxedPair(i64, Option<Gc<RwNode>>);
    unsafe impl Trace for BoxedPair {
        const MAY_CYCLE: bool = true;
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.1.trace(v)
        }
    }
    let mut p = Gc::new(BoxedPair(1, Some(node.clone())));
    let p2 = p.clone();
    let _ = Gc::make_mut(&mut p);
    assert!(!Gc::ptr_eq(&p, &p2));
    let raw = Gc::as_ptr(&p) as *mut BoxedPair;
    unsafe { (*raw).0 = 777 };
    assert_eq!(p.0, 777);
    assert_eq!(p2.0, 1);
}

#[test]
fn nested_boxed_locks_collect_cleanly() {
    struct Nested {
        outer: GcRwLock<Box<GcRwLock<Option<Gc<Nested>>>>>,
        drops: StdArc<AtomicUsize>,
    }
    impl Drop for Nested {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    unsafe impl Trace for Nested {
        const MAY_CYCLE: bool = true;
        fn is_acyclic(&self) -> bool {
            false
        }
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.outer.trace(v)
        }
    }

    let drops = StdArc::new(AtomicUsize::new(0));
    {
        let a = Gc::new(Nested {
            outer: GcRwLock::new(Box::new(GcRwLock::new(None))),
            drops: drops.clone(),
        });
        *a.outer.read().write() = Some(a.clone());
    }
    collect();
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}

#[test]
fn reentrant_collect_inside_drop_does_not_deadlock() {
    struct ReentrantDrop {
        peer: GcRwLock<Option<Gc<ReentrantDrop>>>,
        dropped: StdArc<AtomicUsize>,
    }
    impl Drop for ReentrantDrop {
        fn drop(&mut self) {
            self.dropped.fetch_add(1, Ordering::SeqCst);
            collect();
        }
    }
    unsafe impl Trace for ReentrantDrop {
        const MAY_CYCLE: bool = true;
        fn is_acyclic(&self) -> bool {
            false
        }
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.peer.trace(v)
        }
    }

    let dropped = StdArc::new(AtomicUsize::new(0));
    {
        let a = Gc::new(ReentrantDrop {
            peer: GcRwLock::new(None),
            dropped: dropped.clone(),
        });
        let b = Gc::new(ReentrantDrop {
            peer: GcRwLock::new(None),
            dropped: dropped.clone(),
        });
        *a.peer.write() = Some(b.clone());
        *b.peer.write() = Some(a.clone());
    }
    collect();
    assert_eq!(dropped.load(Ordering::SeqCst), 2);
}

#[test]
fn malicious_drop_resurrection_stays_memory_safe() {
    struct Resurrector {
        peer: GcRwLock<Option<Gc<Resurrector>>>,
        holder: GcRwLock<Option<Gc<Resurrector>>>,
    }
    struct Payload {
        target: Gc<Resurrector>,
        stash: StdArc<StdMutex<Option<Gc<Resurrector>>>>,
    }
    impl Drop for Payload {
        fn drop(&mut self) {
            *self.stash.lock().unwrap() = Some(self.target.clone());
        }
    }
    unsafe impl Trace for Payload {
        const MAY_CYCLE: bool = true;
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.target.trace(v)
        }
    }
    unsafe impl Trace for Resurrector {
        const MAY_CYCLE: bool = true;
        fn is_acyclic(&self) -> bool {
            false
        }
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.peer.trace(v)?;
            self.holder.trace(v)
        }
    }
    struct Wrapper {
        lock: GcRwLock<Option<Payload>>,
    }
    unsafe impl Trace for Wrapper {
        const MAY_CYCLE: bool = true;
        fn is_acyclic(&self) -> bool {
            false
        }
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.lock.trace(v)
        }
    }

    let stash = StdArc::new(StdMutex::new(None));
    {
        let r = Gc::new(Resurrector {
            peer: GcRwLock::new(None),
            holder: GcRwLock::new(None),
        });
        *r.peer.write() = Some(r.clone());
        let w = Gc::new(Wrapper {
            lock: GcRwLock::new(Some(Payload {
                target: r.clone(),
                stash: stash.clone(),
            })),
        });
        // Make `w` self-cyclic too so both `r` and `w` collect together.
        struct SelfWrap(GcRwLock<Option<(Gc<SelfWrap>, Gc<Wrapper>)>>);
        unsafe impl Trace for SelfWrap {
            const MAY_CYCLE: bool = true;
            fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
                self.0.trace(v)
            }
        }
        let sw = Gc::new(SelfWrap(GcRwLock::new(None)));
        *sw.0.write() = Some((sw.clone(), w));
    }
    collect();
    // Resurrected handle is memory-safe and its cleared lock returns None on `read_alive`.
    let resurrected = stash.lock().unwrap().take().unwrap();
    assert!(resurrected.peer.read_alive().is_none());
    drop(resurrected);
    collect();
}

// ---------------------------------------------------------------------------
// ThinGc alignment, panic safety, cycles, and recycling
// ---------------------------------------------------------------------------

#[repr(align(32))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct Align32(u8);
unsafe impl Trace for Align32 {
    const MAY_CYCLE: bool = false;
    fn is_acyclic(&self) -> bool {
        true
    }
    fn trace(&self, _: &mut Visitor<'_>) -> TraceResult {
        Ok(())
    }
}

#[repr(align(64))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct Align64(u16);
unsafe impl Trace for Align64 {
    const MAY_CYCLE: bool = false;
    fn is_acyclic(&self) -> bool {
        true
    }
    fn trace(&self, _: &mut Visitor<'_>) -> TraceResult {
        Ok(())
    }
}

#[test]
fn thin_gc_alignments_empty_and_zst() {
    let a =
        ThinGc::from_header_and_slice(Align32(7), &[Align64(1), Align64(2), Align64(3)]);
    assert_eq!(a.header(), &Align32(7));
    assert_eq!(a.slice(), &[Align64(1), Align64(2), Align64(3)]);
    assert!(ThinGc::is_acyclic(&a));

    let b = ThinGc::from_header_and_slice(1u8, &[Align64(9)]);
    assert_eq!(*b.header(), 1u8);
    assert_eq!(b.slice(), &[Align64(9)]);

    let empty: GcSlice<Align64> = ThinGc::from_slice(&[]);
    assert!(empty.slice().is_empty());

    let zsts: ThinGc<(), ()> = ThinGc::from_header_and_iter((), (0..10).map(|_| ()));
    assert_eq!(zsts.slice().len(), 10);

    let mut s: GcSlice<i64> = [10, 20, 30].into();
    assert_eq!(s.slice(), &[10, 20, 30]);
    let w = ThinGc::downgrade(&s);
    assert!(ThinGc::get_mut(&mut s).is_none());
    drop(w);
    let hs: &mut HeaderSlice<(), [i64]> = ThinGc::get_mut(&mut s).unwrap();
    hs.slice[1] = 99;
    assert_eq!(s.slice(), &[10, 99, 30]);
}

#[test]
fn thin_gc_panic_during_iter_cleans_up_without_leaks() {
    let drops = StdArc::new(AtomicUsize::new(0));
    let header_drops = StdArc::new(AtomicUsize::new(0));

    struct PanickingIter {
        idx: usize,
        drops: StdArc<AtomicUsize>,
    }
    impl Iterator for PanickingIter {
        type Item = DropCounter;
        fn next(&mut self) -> Option<Self::Item> {
            if self.idx == 3 {
                panic!("boom");
            }
            let id = self.idx;
            self.idx += 1;
            Some(DropCounter { _id: id, drops: self.drops.clone() })
        }
    }
    impl ExactSizeIterator for PanickingIter {
        fn len(&self) -> usize {
            5
        }
    }

    let res = panic::catch_unwind(AssertUnwindSafe(|| {
        let _ = ThinGc::from_header_and_iter(
            DropCounter { _id: 99, drops: header_drops.clone() },
            PanickingIter { idx: 0, drops: drops.clone() },
        );
    }));
    assert!(res.is_err());
    assert_eq!(header_drops.load(Ordering::SeqCst), 1);
    assert_eq!(drops.load(Ordering::SeqCst), 3);
}

#[test]
fn thin_gc_cycles_and_weak_collect() {
    struct SliceNode {
        children: GcRwLock<Option<GcSlice<Gc<SliceNode>>>>,
        drops: StdArc<AtomicUsize>,
    }
    impl Drop for SliceNode {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    unsafe impl Trace for SliceNode {
        const MAY_CYCLE: bool = true;
        fn is_acyclic(&self) -> bool {
            false
        }
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.children.trace(v)
        }
    }

    let drops = StdArc::new(AtomicUsize::new(0));
    let weak_slice;
    {
        let a =
            Gc::new(SliceNode { children: GcRwLock::new(None), drops: drops.clone() });
        let b =
            Gc::new(SliceNode { children: GcRwLock::new(None), drops: drops.clone() });
        let sa: GcSlice<Gc<SliceNode>> = [a.clone(), b.clone()].into();
        assert!(!ThinGc::is_acyclic(&sa));
        weak_slice = ThinGc::downgrade(&sa);
        *a.children.write() = Some(sa);
        *b.children.write() = Some([a.clone()].into());
    }
    collect();
    assert_eq!(drops.load(Ordering::SeqCst), 2);
    assert!(weak_slice.upgrade().is_none());
}

#[test]
fn deep_cyclic_ring_100k_collects_without_stack_overflow() {
    let drops = StdArc::new(AtomicUsize::new(0));
    const N: usize = 100_000;
    {
        let first = RwNode::new(0, drops.clone());
        let mut prev = first.clone();
        for i in 1..N {
            let cur = RwNode::new(i, drops.clone());
            *prev.next.write() = Some(cur.clone());
            prev = cur;
        }
        *prev.next.write() = Some(first);
    }
    collect();
    assert_eq!(drops.load(Ordering::SeqCst), N);
}

// ---------------------------------------------------------------------------
// Multi-threaded stress tests
// ---------------------------------------------------------------------------

#[test]
fn multithreaded_cycles_mutations_weak_and_auto_collect() {
    set_collect_threshold(128);
    let drops = StdArc::new(AtomicUsize::new(0));
    let created = StdArc::new(AtomicUsize::new(0));

    // Shared live anchor graph that MUST never have its locks cleared while threads run.
    let anchor_a = RwNode::new(1000, drops.clone());
    let anchor_b = RwNode::new(2000, drops.clone());
    created.fetch_add(2, Ordering::SeqCst);
    *anchor_a.next.write() = Some(anchor_b.clone());
    *anchor_b.next.write() = Some(anchor_a.clone());

    let done = StdArc::new(AtomicBool::new(false));
    let barrier = StdArc::new(Barrier::new(9));

    let mut handles = Vec::new();
    for tid in 0..8 {
        let drops = drops.clone();
        let created = created.clone();
        let a = anchor_a.clone();
        let b = anchor_b.clone();
        let barrier = barrier.clone();
        handles.push(thread::spawn(move || {
            barrier.wait();
            for iter in 0..400 {
                // Build a local 3-cycle + WeakGc + temporary link to shared anchors.
                let n0 = RwNode::new(tid * 1000 + iter, drops.clone());
                let n1 = RwNode::new(tid * 1000 + iter, drops.clone());
                let n2 = RwNode::new(tid * 1000 + iter, drops.clone());
                created.fetch_add(3, Ordering::SeqCst);

                *n0.next.write() = Some(n1.clone());
                *n1.next.write() = Some(n2.clone());
                *n2.next.write() = Some(n0.clone());

                let w = Gc::downgrade(&n1);

                // Exercise concurrent reads/writes on shared live anchor cycle.
                {
                    let cur = a.next.read().clone();
                    assert!(cur.is_some());
                    *a.next.write() = Some(b.clone());
                }
                {
                    let cur = b.next.read().clone();
                    assert!(cur.is_some());
                    *b.next.write() = Some(a.clone());
                }

                // Upgrade weak before dropping strongs.
                let up = w.upgrade().unwrap();
                assert!(up.next.read_alive().is_some());
                drop(up);
                drop(n0);
                drop(n1);
                drop(n2);
                if iter % 17 == 0 {
                    // May succeed or return None depending on concurrent auto-collect,
                    // but if Some, its lock MUST still be alive!
                    if let Some(live) = w.upgrade() {
                        assert!(live.next.read_alive().is_some());
                    }
                }
            }
        }));
    }

    // Dedicated collector thread hammering `collect()` concurrently.
    let collector = {
        let done = done.clone();
        let barrier = barrier.clone();
        thread::spawn(move || {
            barrier.wait();
            while !done.load(Ordering::Relaxed) {
                collect();
                thread::yield_now();
            }
        })
    };

    for h in handles {
        h.join().unwrap();
    }
    done.store(true, Ordering::Relaxed);
    collector.join().unwrap();

    // Shared anchors must still be completely intact.
    assert!(anchor_a.next.read_alive().is_some());
    assert!(anchor_b.next.read_alive().is_some());
    drop(anchor_a);
    drop(anchor_b);

    // Flush any remaining dirty entries and verify zero leaks.
    collect();
    collect();
    assert_eq!(drops.load(Ordering::SeqCst), created.load(Ordering::SeqCst));
    set_collect_threshold(16_384);
}

#[test]
fn thread_exit_delivers_dirty_cycles_without_panic_or_leak() {
    let drops = StdArc::new(AtomicUsize::new(0));
    const THREADS: usize = 64;
    let mut handles = Vec::new();
    for i in 0..THREADS {
        let drops = drops.clone();
        handles.push(thread::spawn(move || {
            let a = RwNode::new(i, drops.clone());
            let b = RwNode::new(i, drops.clone());
            *a.next.write() = Some(b.clone());
            *b.next.write() = Some(a.clone());
            // Exit thread without calling `collect()`; LocalBuffer::drop delivers.
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    collect();
    assert_eq!(drops.load(Ordering::SeqCst), THREADS * 2);
}
