#![cfg(not(loom))]

use std::{
    mem,
    panic::{self, AssertUnwindSafe},
    sync::{
        Arc as StdArc, Barrier, Mutex as StdMutex, OnceLock as StdOnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};
use trashpit::{
    Gc, GcMutex, GcOnceLock, GcRwLock, GcSlice, HeaderSlice, ThinGc, Trace, TraceResult,
    Visitor, collect, set_collect_threshold,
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
    Tracked(StdArc<AtomicUsize>, Gc<GcRwLock<Option<DynVal>>>),
}

impl Drop for DynVal {
    fn drop(&mut self) {
        if let DynVal::Tracked(drops, _) = self {
            drops.fetch_add(1, Ordering::SeqCst);
        }
    }
}

unsafe impl Trace for DynVal {
    const MAY_CYCLE: bool = true;

    fn is_acyclic(&self) -> bool {
        match self {
            DynVal::Int(_) => true,
            DynVal::Pair(a, b) => Gc::is_acyclic(a) && Gc::is_acyclic(b),
            DynVal::Slice(s) => ThinGc::is_acyclic(s),
            DynVal::Cell(_) | DynVal::Tracked(_, _) => false,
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
            DynVal::Cell(c) | DynVal::Tracked(_, c) => c.trace(visitor),
        }
    }
}

// ---------------------------------------------------------------------------
// Basic, acyclic, and cycle tests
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
fn chunkmap_recycling_and_as_ptr_mut_provenance() {
    let drops = StdArc::new(AtomicUsize::new(0));
    let mut node = RwNode::new(10, drops.clone());
    // Dropping `clone` puts `node` in this thread's local dirty buffer (`pin == 2`).
    // `get_mut` must clean the local dirty buffer so recycling succeeds without
    // calling `collect()`. Retry a few times in case a parallel test's `collect()`
    // momentarily pins `node` between `drop(clone)` and `get_mut`.
    let mut cleaned = false;
    for _ in 0..16 {
        let clone = node.clone();
        drop(clone);
        if Gc::get_mut(&mut node).is_some() {
            cleaned = true;
            break;
        }
        collect();
    }
    assert!(cleaned, "Gc::get_mut never cleaned local dirty pin");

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
    let s2 = s.clone();
    assert!(ThinGc::get_mut(&mut s).is_none());
    drop(s2);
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
fn thin_gc_cycles_collect() {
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
    {
        let a =
            Gc::new(SliceNode { children: GcRwLock::new(None), drops: drops.clone() });
        let b =
            Gc::new(SliceNode { children: GcRwLock::new(None), drops: drops.clone() });
        let sa: GcSlice<Gc<SliceNode>> = [a.clone(), b.clone()].into();
        assert!(!ThinGc::is_acyclic(&sa));
        *a.children.write() = Some(sa);
        *b.children.write() = Some([a.clone()].into());
    }
    collect();
    assert_eq!(drops.load(Ordering::SeqCst), 2);
}

#[test]
fn deep_cyclic_ring_100k_collects_without_stack_overflow() {
    let drops = StdArc::new(AtomicUsize::new(0));
    const N: usize = if cfg!(miri) { 2_000 } else { 100_000 };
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
fn multithreaded_cycles_mutations_and_auto_collect() {
    const ITERS: usize = if cfg!(miri) { 24 } else { 400 };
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
            for iter in 0..ITERS {
                // Build a local 3-cycle + exercise concurrent anchor mutations.
                let n0 = RwNode::new(tid * 1000 + iter, drops.clone());
                let n1 = RwNode::new(tid * 1000 + iter, drops.clone());
                let n2 = RwNode::new(tid * 1000 + iter, drops.clone());
                created.fetch_add(3, Ordering::SeqCst);

                *n0.next.write() = Some(n1.clone());
                *n1.next.write() = Some(n2.clone());
                *n2.next.write() = Some(n0.clone());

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

                drop(n0);
                drop(n1);
                drop(n2);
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

// ---------------------------------------------------------------------------
// Review regression tests (tp-02, tp-03, tp-08, tp-14, tp-18, tp-19, tp-20, tp-21, tc-06)
// ---------------------------------------------------------------------------

#[test]
fn forgotten_rwlock_read_guard_does_not_hang_collect() {
    #[allow(dead_code)]
    struct StaticPtr(*const RwNode);
    unsafe impl Send for StaticPtr {}
    unsafe impl Sync for StaticPtr {}

    static KEEP_ROOT: StdOnceLock<StaticPtr> = StdOnceLock::new();
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let drops = StdArc::new(AtomicUsize::new(0));
        let n = RwNode::new(1, drops.clone());
        *n.next.write() = Some(n.clone());
        // Park a pointer in a static so Miri/LSAN treat the intentionally
        // leaked-guard cycle as rooted.
        let _ = KEEP_ROOT.set(StaticPtr(Gc::as_ptr(&n)));
        mem::forget(n.next.read());
        drop(n);
        collect();
        // `Validate` must have failed `try_write()` and left the cycle alive.
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        let _ = tx.send(());
    });
    rx.recv_timeout(Duration::from_secs(5))
        .expect("collect() hung on forgotten GcRwLockReadGuard");
}

#[test]
fn collect_reclaims_garbage_from_live_idle_thread() {
    let drops = StdArc::new(AtomicUsize::new(0));
    let (ready_tx, ready_rx) = mpsc::channel();
    let (stop_tx, stop_rx) = mpsc::channel::<()>();
    let d2 = drops.clone();
    let t = thread::spawn(move || {
        let n = RwNode::new(1, d2);
        *n.next.write() = Some(n.clone());
        drop(n);
        ready_tx.send(()).unwrap();
        let _ = stop_rx.recv();
    });
    ready_rx.recv().unwrap();
    collect();
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    drop(stop_tx);
    t.join().unwrap();
}

#[test]
fn gc_oncelock_empty_cleared_cannot_resurrect_cycle_and_debug_shows_collected() {
    #[derive(Debug)]
    struct NodeWithEmptyOnce {
        peer: GcRwLock<Option<Gc<NodeWithEmptyOnce>>>,
        once: GcOnceLock<Gc<NodeWithEmptyOnce>>,
        mtx: GcMutex<Option<Gc<NodeWithEmptyOnce>>>,
    }
    unsafe impl Trace for NodeWithEmptyOnce {
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.peer.trace(v)?;
            self.once.trace(v)?;
            self.mtx.trace(v)
        }
    }
    struct Stasher {
        target: Gc<NodeWithEmptyOnce>,
        stash: StdArc<StdMutex<Option<Gc<NodeWithEmptyOnce>>>>,
    }
    impl Drop for Stasher {
        fn drop(&mut self) {
            *self.stash.lock().unwrap() = Some(self.target.clone());
        }
    }
    unsafe impl Trace for Stasher {
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.target.trace(v)
        }
    }
    struct Wrap {
        me: GcRwLock<Option<(Gc<Wrap>, Stasher)>>,
    }
    unsafe impl Trace for Wrap {
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.me.trace(v)
        }
    }

    let stash = StdArc::new(StdMutex::new(None));
    {
        let a = Gc::new(NodeWithEmptyOnce {
            peer: GcRwLock::new(None),
            once: GcOnceLock::new(),
            mtx: GcMutex::new(None),
        });
        *a.peer.write() = Some(a.clone());
        let w = Gc::new(Wrap { me: GcRwLock::new(None) });
        *w.me.write() =
            Some((w.clone(), Stasher { target: a.clone(), stash: stash.clone() }));
    }
    collect();

    let resurrected = stash.lock().unwrap().take().expect("stasher ran");
    // Empty `GcOnceLock` must be marked `ONCE_CLEARED` so it rejects resurrection writes.
    assert!(resurrected.once.set(resurrected.clone()).is_err());
    assert!(
        panic::catch_unwind(AssertUnwindSafe(|| {
            let _ = resurrected.once.get_or_init(|| resurrected.clone());
        }))
        .is_err()
    );
    assert!(format!("{:?}", resurrected.peer).contains("<collected>"));
    assert!(format!("{:?}", resurrected.mtx).contains("<collected>"));
    assert!(format!("{:?}", resurrected.once).contains("<collected>"));
    drop(resurrected);
    collect();
}

#[test]
fn locks_over_acyclic_payloads_are_acyclic_and_debug_shows_locked() {
    const {
        assert!(!<GcMutex<u64> as Trace>::MAY_CYCLE);
        assert!(!<GcRwLock<String> as Trace>::MAY_CYCLE);
        assert!(!<GcOnceLock<u64> as Trace>::MAY_CYCLE);
    }

    let gm = Gc::new(GcMutex::new(42u64));
    let gr = Gc::new(GcRwLock::new("hello".to_string()));
    let go = Gc::new(GcOnceLock::<u64>::new());
    assert!(Gc::is_acyclic(&gm));
    assert!(Gc::is_acyclic(&gr));
    assert!(Gc::is_acyclic(&go));

    let _g1 = gm.lock();
    assert!(format!("{:?}", *gm).contains("<locked>"));
    drop(_g1);
    assert!(format!("{:?}", *gm).contains("42"));

    let _g2 = gr.write();
    assert!(format!("{:?}", *gr).contains("<locked>"));
    drop(_g2);
    assert!(format!("{:?}", *gr).contains("hello"));

    assert!(go.set(99).is_ok());
    assert_eq!(go.get(), Some(&99));
    assert!(format!("{:?}", *go).contains("99"));
}

#[test]
fn set_acyclic_and_api_parity() {
    let drops = StdArc::new(AtomicUsize::new(0));
    let mut g = Gc::new(DynVal::Int(7));
    assert!(Gc::is_acyclic(&g));
    // `get_mut` clears `ACYCLIC`; `set_acyclic` restores it without scanning.
    *Gc::get_mut(&mut g).unwrap() = DynVal::Int(8);
    assert!(!Gc::is_acyclic(&g));
    unsafe { Gc::set_acyclic(&mut g, true) };
    assert!(Gc::is_acyclic(&g));

    // No-op when shared.
    let g_shared = g.clone();
    unsafe { Gc::set_acyclic(&mut g, false) };
    assert!(Gc::is_acyclic(&g));
    drop(g_shared);

    // `Gc::try_unwrap`: fails when shared, succeeds when unique (including after local drop).
    let mut node = RwNode::new(123, drops.clone());
    let shared = node.clone();
    node = Gc::try_unwrap(node).err().expect("shared Gc must not unwrap");
    drop(shared);
    // Clean any concurrent collector pin so try_unwrap succeeds deterministically.
    let mut unwrapped = None;
    for _ in 0..16 {
        match Gc::try_unwrap(node) {
            Ok(v) => {
                unwrapped = Some(v);
                break;
            }
            Err(n) => {
                node = n;
                collect();
            }
        }
    }
    let val = unwrapped.expect("unique Gc must unwrap");
    assert_eq!(val.id, 123);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    drop(val);
    assert_eq!(drops.load(Ordering::SeqCst), 1);

    // `ThinGc::make_mut`, `ThinGc::set_acyclic`, `GcSlice` Default/Index/IntoIterator.
    let empty: GcSlice<u64> = GcSlice::default();
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);

    let mut slice: GcSlice<DynVal> =
        ThinGc::from_slice(&[DynVal::Int(1), DynVal::Int(2)]);
    assert!(ThinGc::is_acyclic(&slice));
    assert_eq!(slice.len(), 2);
    assert!(matches!(slice[0], DynVal::Int(1)));
    assert_eq!(slice[0..2].len(), 2);
    let mut seen = 0usize;
    for item in &slice {
        if let DynVal::Int(_) = item {
            seen += 1;
        }
    }
    assert_eq!(seen, 2);

    let slice_clone = slice.clone();
    let m = ThinGc::make_mut(&mut slice);
    m.slice[0] = DynVal::Int(99);
    assert!(!ThinGc::ptr_eq(&slice, &slice_clone));
    assert!(!ThinGc::is_acyclic(&slice));
    unsafe { ThinGc::set_acyclic(&mut slice, true) };
    assert!(ThinGc::is_acyclic(&slice));
    assert!(matches!(slice[0], DynVal::Int(99)));
    assert!(matches!(slice_clone[0], DynVal::Int(1)));
}

#[test]
fn with_mut_acyclic_preserves_and_clears_on_cyclic_or_panic() {
    let mut g = Gc::new(DynVal::Int(1));
    assert!(Gc::is_acyclic(&g));

    // Unique mutation calling keep_acyclic preserves ACYCLIC.
    {
        let (v, guard) = Gc::get_mut_acyclic(&mut g).unwrap();
        let old = mem::replace(v, DynVal::Int(2));
        assert!(matches!(old, DynVal::Int(1)));
        unsafe { guard.keep_acyclic() };
    }
    assert!(Gc::is_acyclic(&g));

    // Shared `get_mut_acyclic` returns None; `make_mut_acyclic` clones preserving ACYCLIC.
    let snap = g.clone();
    assert!(Gc::get_mut_acyclic(&mut g).is_none());
    {
        let (v, guard) = Gc::make_mut_acyclic(&mut g);
        *v = DynVal::Int(3);
        unsafe { guard.keep_acyclic() };
    }
    assert!(Gc::is_acyclic(&g));
    assert!(Gc::is_acyclic(&snap));
    assert!(matches!(*g, DynVal::Int(3)));
    assert!(matches!(*snap, DynVal::Int(2)));
    drop(snap);

    // Dropping the guard after a shared `make_mut_acyclic` leaves the fresh
    // clone an ordinary unique, unflagged box.
    let snap = g.clone();
    {
        let (v, _guard) = Gc::make_mut_acyclic(&mut g);
        *v = DynVal::Int(4);
    }
    assert!(!Gc::ptr_eq(&g, &snap));
    assert!(!Gc::is_acyclic(&g));
    assert_eq!(Gc::strong_count(&g), 1);
    assert!(Gc::get_mut(&mut g).is_some());
    drop(snap);
    Gc::refresh_acyclic(&mut g);
    assert!(Gc::is_acyclic(&g));

    // Dropping the guard clears ACYCLIC so cycles through `g` collect.
    let drops1 = StdArc::new(AtomicUsize::new(0));
    let cell = Gc::new(GcRwLock::new(None));
    {
        let (v, _guard) = Gc::make_mut_acyclic(&mut g);
        *v = DynVal::Tracked(drops1.clone(), cell.clone());
    }
    assert!(!Gc::is_acyclic(&g));
    *cell.write() = Some(DynVal::Pair(g.clone(), g.clone()));
    drop((cell, g));
    collect();
    assert_eq!(drops1.load(Ordering::SeqCst), 1);

    // Panic before keep_acyclic clears ACYCLIC even if cyclic value was written before panic.
    let drops2 = StdArc::new(AtomicUsize::new(0));
    let mut g2 = Gc::new(DynVal::Int(7));
    assert!(Gc::is_acyclic(&g2));
    let cell2 = Gc::new(GcRwLock::new(None));
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (v, _guard) = Gc::make_mut_acyclic(&mut g2);
        *v = DynVal::Tracked(drops2.clone(), cell2.clone());
        panic!("mid-mutation panic");
    }));
    assert!(res.is_err());
    assert!(!Gc::is_acyclic(&g2));
    *cell2.write() = Some(DynVal::Pair(g2.clone(), g2.clone()));
    drop((cell2, g2));
    collect();
    assert_eq!(drops2.load(Ordering::SeqCst), 1);
}

// A collection holds a pin on every box in its graph from the moment it finds
// the box. A mutator that takes the only handle out of the parent's lock in
// that window must not see the box as uniquely owned: the collector is about
// to trace it.
#[test]
fn box_found_by_a_running_collection_is_not_unique() {
    struct Parent {
        slot: GcMutex<Option<Gc<RwNode>>>,
        armed: AtomicBool,
        gate: StdArc<(Barrier, Barrier)>,
    }

    unsafe impl Trace for Parent {
        fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult {
            let res = self.slot.trace(visitor);
            if self.armed.swap(false, Ordering::SeqCst) {
                self.gate.0.wait();
                self.gate.1.wait();
            }
            res
        }
    }

    let drops = StdArc::new(AtomicUsize::new(0));
    let gate = StdArc::new((Barrier::new(2), Barrier::new(2)));
    let parent = Gc::new(Parent {
        slot: GcMutex::new(Some(RwNode::new(1, drops.clone()))),
        armed: AtomicBool::new(true),
        gate: gate.clone(),
    });
    let mutator = thread::spawn({
        let parent = parent.clone();
        move || {
            gate.0.wait();
            let mut child = parent.slot.lock().take().unwrap();
            let unique = Gc::get_mut(&mut child).is_some();
            *parent.slot.lock() = Some(child);
            gate.1.wait();
            unique
        }
    });
    drop(parent.clone());
    collect();
    assert!(!parent.armed.load(Ordering::SeqCst), "the parent was never traced");
    assert!(
        !mutator.join().unwrap(),
        "get_mut succeeded on a box the collector had found and not yet traced"
    );
    drop(parent);
    collect();
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}

// Safe code can keep the flag on a value that reaches a lock by leaking the
// guard. The collector must then leave that box alone: a cycle through it is
// not collected, and it is freed normally once the cycle is broken by hand.
#[test]
fn leaked_acyclic_guard_keeps_the_flag_and_only_leaks() {
    let drops = StdArc::new(AtomicUsize::new(0));
    let cell = Gc::new(GcRwLock::new(None));
    let mut g = Gc::new(DynVal::Int(1));
    {
        let (v, guard) = Gc::get_mut_acyclic(&mut g).unwrap();
        *v = DynVal::Tracked(drops.clone(), cell.clone());
        mem::forget(guard);
    }
    assert!(Gc::is_acyclic(&g));
    *cell.write() = Some(DynVal::Pair(g.clone(), g.clone()));
    // Keep a raw pointer solely to verify non-collection and then break the
    // leaked cycle by hand so Miri/LSAN report zero leaks.
    let cell_ptr = Gc::as_ptr(&cell);
    drop((g, cell));
    collect();
    assert_eq!(
        drops.load(Ordering::SeqCst),
        0,
        "a cycle through a flagged box was collected"
    );
    let old = unsafe { (*cell_ptr).write().take() };
    drop(old);
    collect();
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}

#[cfg(feature = "indexmap")]
#[test]
fn indexmap_and_indexset_trace_and_cycles_collect() {
    use indexmap::{IndexMap, IndexSet};
    use std::hash::{Hash, Hasher};

    const {
        assert!(!<IndexMap<u64, String> as Trace>::MAY_CYCLE);
        assert!(!<IndexSet<u64> as Trace>::MAY_CYCLE);
        assert!(<IndexMap<u64, DynVal> as Trace>::MAY_CYCLE);
        assert!(<IndexMap<DynVal, u64> as Trace>::MAY_CYCLE);
        assert!(<IndexSet<DynVal> as Trace>::MAY_CYCLE);
    }

    // Dynamic acyclicity tracks entries in IndexMap.
    let mut m: IndexMap<i32, DynVal> = IndexMap::new();
    m.insert(1, DynVal::Int(10));
    let g_acyclic = Gc::new(m);
    assert!(Gc::is_acyclic(&g_acyclic));

    // Cycle through IndexMap values collects cleanly.
    struct MapNode {
        children: GcMutex<IndexMap<&'static str, Gc<MapNode>>>,
        drops: StdArc<AtomicUsize>,
    }
    impl Drop for MapNode {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    unsafe impl Trace for MapNode {
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.children.trace(v)
        }
    }

    let drops = StdArc::new(AtomicUsize::new(0));
    {
        let a = Gc::new(MapNode {
            children: GcMutex::new(IndexMap::new()),
            drops: drops.clone(),
        });
        let b = Gc::new(MapNode {
            children: GcMutex::new(IndexMap::new()),
            drops: drops.clone(),
        });
        a.children.lock().insert("b", b.clone());
        b.children.lock().insert("a", a.clone());
    }
    collect();
    assert_eq!(drops.load(Ordering::SeqCst), 2);

    // Cycle through IndexSet elements (and IndexMap keys) collects cleanly.
    struct SetKey {
        id: usize,
        back: GcMutex<IndexSet<Gc<SetKey>>>,
        drops: StdArc<AtomicUsize>,
    }
    impl PartialEq for SetKey {
        fn eq(&self, other: &Self) -> bool {
            self.id == other.id
        }
    }
    impl Eq for SetKey {}
    impl Hash for SetKey {
        fn hash<H: Hasher>(&self, state: &mut H) {
            self.id.hash(state);
        }
    }
    impl Drop for SetKey {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    unsafe impl Trace for SetKey {
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.back.trace(v)
        }
    }

    let set_drops = StdArc::new(AtomicUsize::new(0));
    {
        let k = Gc::new(SetKey {
            id: 1,
            back: GcMutex::new(IndexSet::new()),
            drops: set_drops.clone(),
        });
        k.back.lock().insert(k.clone());
    }
    collect();
    assert_eq!(set_drops.load(Ordering::SeqCst), 1);
}

#[test]
fn thin_gc_from_iter_inline_spill_and_panic_safety() {
    struct DropItem {
        val: usize,
        drops: StdArc<AtomicUsize>,
    }
    impl Drop for DropItem {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    unsafe impl Trace for DropItem {
        const MAY_CYCLE: bool = false;
        fn trace(&self, _: &mut Visitor<'_>) -> TraceResult {
            Ok(())
        }
    }

    // Lengths across the inline threshold (0, 1, 7, 8, 9, 20), with the length
    // hidden (`filter`, through the inline buffer) and known (straight to a
    // `Vec` past the threshold).
    for len in [0, 1, 7, 8, 9, 20] {
        for known_len in [false, true] {
            let drops = StdArc::new(AtomicUsize::new(0));
            let items = (0..len).map(|val| DropItem { val, drops: drops.clone() });
            let slice: GcSlice<DropItem> = if known_len {
                items.collect()
            } else {
                items.filter(|_| true).collect()
            };
            assert_eq!(slice.len(), len);
            for (i, item) in slice.slice().iter().enumerate() {
                assert_eq!(item.val, i);
            }
            assert_eq!(drops.load(Ordering::SeqCst), 0);
            drop(slice);
            assert_eq!(drops.load(Ordering::SeqCst), len);
        }
    }

    // Panic while filling the inline buffer and while spilling to `Vec`:
    // every already-yielded item must be dropped exactly once. `filter` hides
    // the length, which sends the iterator through the inline buffer.
    for panic_at in [0, 3, 8, 12] {
        let drops = StdArc::new(AtomicUsize::new(0));
        let d = drops.clone();
        let res = panic::catch_unwind(AssertUnwindSafe(move || {
            let _: GcSlice<DropItem> = (0..20)
                .filter(|_| true)
                .map(|i| {
                    if i == panic_at {
                        panic!("boom at {i}");
                    }
                    DropItem { val: i, drops: d.clone() }
                })
                .collect();
        }));
        assert!(res.is_err());
        assert_eq!(drops.load(Ordering::SeqCst), panic_at);
    }

    // Large element (> 96 bytes) bypasses the inline buffer.
    struct BigItem {
        _pad: [u64; 16],
        val: usize,
        drops: StdArc<AtomicUsize>,
    }
    impl Drop for BigItem {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    unsafe impl Trace for BigItem {
        const MAY_CYCLE: bool = false;
        fn trace(&self, _: &mut Visitor<'_>) -> TraceResult {
            Ok(())
        }
    }
    let drops = StdArc::new(AtomicUsize::new(0));
    let big: GcSlice<BigItem> =
        (0..4).map(|val| BigItem { _pad: [0; 16], val, drops: drops.clone() }).collect();
    assert_eq!(big.len(), 4);
    assert_eq!(big[3].val, 3);
    drop(big);
    assert_eq!(drops.load(Ordering::SeqCst), 4);
}
