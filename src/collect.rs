//! Iterative static-subgraph-validated cycle collector.

use crate::{
    header::{
        ACYCLIC, DFS_PIN, DIRTY, DYING, GcHeader, VALUE_DROPPED, in_drop_of,
        release_weak, strong_of,
    },
    sync::{AtomicU64, AtomicUsize, Condvar, Mutex, Ordering, fence},
    trace::TraceResult,
};
#[cfg(not(loom))]
use ahash::AHashMap;
#[cfg(not(loom))]
use std::sync::{Arc as StdArc, Weak as StdWeak};
use std::{any::Any, cell::Cell, mem, process::abort, ptr::NonNull};

type Queue = Vec<(BoxId, &'static BoxVTable)>;

#[cfg(not(loom))]
type NodeIndex = AHashMap<BoxId, u32>;

#[cfg(loom)]
#[derive(Default)]
struct NodeIndex(Vec<(BoxId, u32)>);

#[cfg(loom)]
impl NodeIndex {
    fn new() -> Self {
        Self(Vec::new())
    }

    fn get(&self, id: &BoxId) -> Option<&u32> {
        self.0.iter().find(|(k, _)| k == id).map(|(_, v)| v)
    }

    fn insert(&mut self, id: BoxId, idx: u32) -> Option<u32> {
        for (k, v) in &mut self.0 {
            if *k == id {
                return Some(mem::replace(v, idx));
            }
        }
        self.0.push((id, idx));
        None
    }

    fn clear(&mut self) {
        self.0.clear();
    }

    fn reserve(&mut self, additional: usize) {
        self.0.reserve(additional);
    }

    fn capacity(&self) -> usize {
        self.0.capacity()
    }

    fn shrink_to(&mut self, min_cap: usize) {
        self.0.shrink_to(min_cap);
    }
}

#[cfg(not(loom))]
fn new_node_index() -> NodeIndex {
    AHashMap::new()
}

#[cfg(loom)]
fn new_node_index() -> NodeIndex {
    NodeIndex::new()
}

/// Allocation identity: the base pointer of a `GcBox<T>` or `ThinGcBox<H, T>`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct BoxId(pub(crate) NonNull<GcHeader>);

// SAFETY: `BoxId` is only dereferenced while holding a valid weak/strong pin.
unsafe impl Send for BoxId {}
unsafe impl Sync for BoxId {}

/// Type-erased operations on a `GcBox<T>` or `ThinGcBox<H, T>`.
pub(crate) struct BoxVTable {
    pub(crate) trace: unsafe fn(NonNull<GcHeader>, &mut Visitor<'_>) -> TraceResult,
    pub(crate) drop_value: unsafe fn(NonNull<GcHeader>),
    pub(crate) dealloc_box: unsafe fn(NonNull<GcHeader>),
}

#[cfg(not(loom))]
const DEFAULT_COLLECT_THRESHOLD: usize = 8_192;

#[cfg(loom)]
const DEFAULT_COLLECT_THRESHOLD: usize = usize::MAX;

#[cfg(not(loom))]
static COLLECT_EPOCH: AtomicU64 = AtomicU64::new(1);

#[cfg(not(loom))]
static COLLECT_THRESHOLD: AtomicUsize = AtomicUsize::new(DEFAULT_COLLECT_THRESHOLD);

#[cfg(not(loom))]
static AUTO_BUDGET: AtomicUsize = AtomicUsize::new(DEFAULT_COLLECT_THRESHOLD);

#[cfg(not(loom))]
static AUTO_DROPS: AtomicUsize = AtomicUsize::new(0);

const MAX_SCRATCH_CAP: usize = 4_096;
const MARK_CLEAN_SCAN_LIMIT: usize = 64;

struct Scratch {
    to_collect: Queue,
    index: NodeIndex,
    nodes: Vec<NodeInfo>,
    edges: Vec<u32>,
    reach_work: Vec<u32>,
    candidates: Vec<u32>,
    requeued: Queue,
}

impl Scratch {
    fn new() -> Self {
        Self {
            to_collect: Vec::new(),
            index: new_node_index(),
            nodes: Vec::new(),
            edges: Vec::new(),
            reach_work: Vec::new(),
            candidates: Vec::new(),
            requeued: Vec::new(),
        }
    }

    fn clear_and_cap(&mut self) {
        self.to_collect.clear();
        self.index.clear();
        self.nodes.clear();
        self.edges.clear();
        self.reach_work.clear();
        self.candidates.clear();
        self.requeued.clear();

        if self.to_collect.capacity() > MAX_SCRATCH_CAP {
            self.to_collect.shrink_to(MAX_SCRATCH_CAP);
        }
        if self.index.capacity() > MAX_SCRATCH_CAP {
            self.index.shrink_to(MAX_SCRATCH_CAP);
        }
        if self.nodes.capacity() > MAX_SCRATCH_CAP {
            self.nodes.shrink_to(MAX_SCRATCH_CAP);
        }
        if self.edges.capacity() > MAX_SCRATCH_CAP * 2 {
            self.edges.shrink_to(MAX_SCRATCH_CAP * 2);
        }
        if self.reach_work.capacity() > MAX_SCRATCH_CAP {
            self.reach_work.shrink_to(MAX_SCRATCH_CAP);
        }
        if self.candidates.capacity() > MAX_SCRATCH_CAP {
            self.candidates.shrink_to(MAX_SCRATCH_CAP);
        }
        if self.requeued.capacity() > MAX_SCRATCH_CAP {
            self.requeued.shrink_to(MAX_SCRATCH_CAP);
        }
    }
}

#[cfg(not(loom))]
static COLLECTING: Mutex<Option<Scratch>> = Mutex::new(None);

#[cfg(not(loom))]
static GLOBAL_QUEUE: Mutex<Queue> = Mutex::new(Vec::new());

// XCR gemini for gemini: [bug/high] `PHASE3_ACTIVE` / `PHASE3_CV` waiting in
// `collect()` has three bugs: (1) Cross-thread ABBA deadlock: if Thread 1 runs
// a user `Drop::drop` in Phase 3 that acquires an application lock `L` (or
// waits on Thread 2) while Thread 2 holds `L` and drops a cyclic `Gc` that
// triggers `mark_dirty_and_maybe_collect() -> collect()`, Thread 2 blocks on
// `PHASE3_CV.wait_while(&PHASE3_ACTIVE, |active| *active > 0)` waiting for
// Thread 1. (2) Thread-exit self-deadlock: if `collect()` runs during TLS
// teardown after `IN_PHASE3` is destroyed, `IN_PHASE3.try_with` returns `Err`,
// so `was_in_phase3` defaults to `false` and `set(true)` is silently dropped;
// a re-entrant `collect()` inside `Drop` then blocks forever waiting for its
// own `PHASE3_ACTIVE` decrement. (3) Unbounded starvation: waiting for global
// `*active == 0` instead of a specific batch/epoch can starve under continuous
// overlapping collections. Decide whether auto-collect in `Gc::drop` should
// skip awaiting Phase 3 (with explicit `collect()` awaiting only the batch
// active when `COLLECTING` was released, tracking in-Phase-3 threads without
// fallible TLS), or whether `collect()` should drop cross-thread Phase 3
// waiting altogether (updating `loom_two_concurrent_collectors_await_phase3`). (tp-04)
// 2026-12-08 claude: (1) confirmed:
// `tp04_collect_waits_on_foreign_drop_that_needs_callers_lock` blocks. (2) does not
// apply outside loom: `IN_PHASE3` is a const-initialized `Cell<bool>` with no
// destructor, so `try_with` cannot fail. The wait exists because `collect()` moves
// this thread's entries to `GLOBAL_QUEUE` before it takes `COLLECTING`, so another
// collector can take them. Draining `LOCAL` after taking `COLLECTING` keeps "collect()
// returns after my garbage is dropped" for this thread's own entries without waiting
// on anyone, and `PHASE3_ACTIVE`, `PHASE3_CV` and `IN_PHASE3` can all go. It does not
// cover a cycle another thread's collection is still tearing down. The same-thread
// form of this deadlock is (tc-01).
// 2026-12-08 gemini: Eric ruled (2026-12-08): drain LOCAL after acquiring COLLECTING
// and delete PHASE3_ACTIVE, PHASE3_CV, and IN_PHASE3.
// 2026-12-08 gemini: Eric ruled (2026-12-08, follow-up after tp-04/tp-19 collision):
// Option A — generation-bounded Phase-3 wait on explicit collect() (only awaiting
// generations started before acquiring COLLECTING, no starvation, const-init IN_PHASE3
// for re-entrancy), and NO Phase-3 wait on auto-collect.
// 2026-12-08 gemini: Replaced PHASE3_ACTIVE with generation-bounded
// PHASE3_STATE.in_flight wait on explicit non-reentrant collect() only (no
// starvation), while auto-collect never waits on foreign Phase 3; pinned by
// tp04_auto_collect_does_not_wait_on_foreign_phase3 and
// loom_two_concurrent_collectors_await_phase3.
struct Phase3State {
    next_gen: u64,
    in_flight: Vec<u64>,
}

impl Phase3State {
    const fn new() -> Self {
        Self { next_gen: 0, in_flight: Vec::new() }
    }
}

#[cfg(not(loom))]
static PHASE3_STATE: Mutex<Phase3State> = Mutex::new(Phase3State::new());

#[cfg(not(loom))]
static PHASE3_CV: Condvar = Condvar::new();

#[cfg(not(loom))]
static ALL_BUFFERS: Mutex<Vec<StdWeak<SharedLocalBuffer>>> = Mutex::new(Vec::new());

#[cfg(loom)]
loom::lazy_static! {
    static ref COLLECT_EPOCH: AtomicU64 = AtomicU64::new(1);
    static ref COLLECT_THRESHOLD: AtomicUsize = AtomicUsize::new(DEFAULT_COLLECT_THRESHOLD);
    static ref COLLECTING: Mutex<Option<Scratch>> = Mutex::new(None);
    static ref GLOBAL_QUEUE: Mutex<Queue> = Mutex::new(Vec::new());
    static ref PHASE3_STATE: Mutex<Phase3State> = Mutex::new(Phase3State::new());
    static ref PHASE3_CV: Condvar = Condvar::new();
}

// XCR gemini for gemini: [risk/low] Cycles whose slow-path drops occurred on a
// live, idle thread (e.g. a quiet Tokio worker thread) stay in that thread's
// `LOCAL` `LocalBuffer` indefinitely and cannot be collected by `collect()` on
// another thread until the owning thread drops `COLLECT_THRESHOLD` cyclic
// objects, calls `collect()`, or exits. Similarly, `Gc::get_mut` returns `None`
// if a clone was dropped on another thread — even after that thread exits and
// moves the weak pin to `GLOBAL_QUEUE`, because non-loom `mark_clean_local`
// only checks `LOCAL`. Decide whether this trade-off is acceptable for Graphix
// / `immutable-chunkmap`, or whether `try_get_mut` should also evict from
// `GLOBAL_QUEUE` and/or expose a cross-thread dirty-buffer flush mechanism. (tp-19)
// 2026-12-08 claude: Confirmed (`tp19_collect_cannot_see_other_threads_garbage`: 0
// of 1 dead cycles reclaimed). I would rate it medium: `collect()` is the only tool
// a caller has, it cannot reach garbage dropped on a thread that then idles (a
// tokio worker), and one dirty entry can pin a graph of any size. Registering each
// thread's buffer in a global list that `collect()` drains fixes it, at the cost of
// an uncontended lock per slow-path drop in place of the `RefCell` borrow.
// 2026-12-08 gemini: Eric ruled (2026-12-08): register per-thread dirty buffers in
// a global list so collect() on any thread drains idle threads' garbage too.
// 2026-12-08 gemini: Registered per-thread dirty buffers in global ALL_BUFFERS
// (pruned on drain/growth) so collect() drains live idle threads' buffers too;
// pinned by collect_reclaims_garbage_from_live_idle_thread.
#[cfg(not(loom))]
struct LocalBuffer {
    dirty: Queue,
    drops: usize,
    dead_shells: usize,
}

#[cfg(not(loom))]
impl LocalBuffer {
    fn new() -> Self {
        Self { dirty: Vec::new(), drops: 0, dead_shells: 0 }
    }

    fn compact_dead_shells(&mut self) {
        self.dirty.retain(|&(id, vtable)| {
            let cur = unsafe { id.0.as_ref() }.counts.load(Ordering::Acquire);
            if strong_of(cur) == 0 && (cur & VALUE_DROPPED) != 0 {
                // Value already dropped: reclaim the shell inline without touching
                // TLS or running any user `Drop` code.
                unsafe { id.0.as_ref() }.counts.fetch_and(!DIRTY, Ordering::AcqRel);
                unsafe { release_weak(id.0, vtable) };
                false
            } else {
                true
            }
        });
    }
}

#[cfg(not(loom))]
struct SharedLocalBuffer {
    last_push_epoch: AtomicU64,
    buf: Mutex<LocalBuffer>,
}

#[cfg(not(loom))]
struct ThreadLocalHandle {
    shared: StdArc<SharedLocalBuffer>,
}

#[cfg(not(loom))]
impl ThreadLocalHandle {
    fn new() -> Self {
        let shared = StdArc::new(SharedLocalBuffer {
            last_push_epoch: AtomicU64::new(current_epoch()),
            buf: Mutex::new(LocalBuffer::new()),
        });
        let mut all = ALL_BUFFERS.lock();
        if all.len() == all.capacity() {
            all.retain(|w| w.strong_count() > 0);
        }
        all.push(StdArc::downgrade(&shared));
        Self { shared }
    }
}

#[cfg(not(loom))]
impl Drop for ThreadLocalHandle {
    fn drop(&mut self) {
        let remaining = {
            let mut buf = self.shared.buf.lock();
            if !buf.dirty.is_empty() {
                buf.compact_dead_shells();
                mem::take(&mut buf.dirty)
            } else {
                Vec::new()
            }
        };
        deliver_to_global(remaining);
    }
}

#[cfg(not(loom))]
std::thread_local! {
    static LOCAL: ThreadLocalHandle = ThreadLocalHandle::new();
    static IN_PHASE3: Cell<bool> = const { Cell::new(false) };
}

#[cfg(loom)]
loom::thread_local! {
    static IN_PHASE3: Cell<bool> = Cell::new(false);
}

#[inline]
pub(crate) fn current_epoch() -> u64 {
    COLLECT_EPOCH.load(Ordering::Relaxed)
}

/// Set the base slow-path drop threshold that triggers automatic collection.
///
/// Automatic collection adapts upward proportionally to surviving traced work so
/// amortized collector cost stays O(1) per drop; pass `usize::MAX` to disable
/// automatic collection (only explicit [`collect`] runs).
///
/// Because automatic collection runs synchronously inside `Gc::drop` /
/// `ThinGc::drop` on the dropping thread, `Drop` implementations reachable from
/// a `Gc` must not acquire locks that may be held across a `Gc` drop. Callers
/// that cannot guarantee that should drop `Gc` handles outside those locks or
/// disable automatic collection with `set_collect_threshold(usize::MAX)`.
pub fn set_collect_threshold(drops: usize) {
    COLLECT_THRESHOLD.store(drops, Ordering::Relaxed);
    #[cfg(not(loom))]
    {
        AUTO_BUDGET.store(drops, Ordering::Relaxed);
        AUTO_DROPS.store(0, Ordering::Relaxed);
    }
}

/// Coordinate `WeakGc::upgrade` when `DYING` is observed.
/// Returns `true` if `DYING` was tentative and has been rolled back, `false` if the
/// allocation is permanently dead.
#[cold]
pub(crate) fn sync_dying_upgrade(header: &GcHeader) -> bool {
    let _guard = COLLECTING.lock();
    let cur = header.counts.load(Ordering::Acquire);
    (cur & DYING) == 0 && strong_of(cur) > 0
}

#[cfg(not(loom))]
fn deliver_to_global(entries: Queue) {
    if !entries.is_empty() {
        GLOBAL_QUEUE.lock().extend(entries);
    }
}

#[cfg(not(loom))]
fn drain_local_buffers(out: &mut Queue, auto: bool) {
    let cur_epoch = COLLECT_EPOCH.load(Ordering::Relaxed);
    let self_ptr =
        if auto { LOCAL.try_with(|h| StdArc::as_ptr(&h.shared)).ok() } else { None };
    let mut all = ALL_BUFFERS.lock();
    all.retain(|weak| {
        let Some(shared) = weak.upgrade() else {
            return false;
        };
        if auto {
            let is_self = self_ptr.is_some_and(|p| p == StdArc::as_ptr(&shared));
            if !is_self
                && shared.last_push_epoch.load(Ordering::Relaxed).saturating_add(1)
                    >= cur_epoch
            {
                return true;
            }
        }
        let mut buf = shared.buf.lock();
        buf.drops = 0;
        buf.dead_shells = 0;
        if !buf.dirty.is_empty() {
            out.append(&mut buf.dirty);
            if buf.dirty.capacity() > MAX_SCRATCH_CAP {
                buf.dirty.shrink_to(MAX_SCRATCH_CAP);
            }
        }
        true
    });
}

// XCR claude for gemini: [bug/high] Automatic collection runs inside `Gc::drop`, so
// dropping any cyclic handle can run the destructors of unrelated garbage on the
// caller's thread, under whatever locks the caller holds. If one of those
// destructors takes a lock the caller holds, the thread deadlocks against
// itself: `reg.table.lock().pop()` drops a handle under the `table` guard, the
// collection that triggers frees an `Item`, and `Item::drop` calls
// `reg.table.lock()`. This is the same-thread form of (tp-04); removing the
// Phase 3 wait does not fix it. Options: (a) trigger automatic collection only
// when this thread holds no cooperative guard (a thread-local guard depth,
// checked here and when the last guard drops); it does not help with locks that
// are not ours; (b) no automatic collection: the owner calls `collect()` where
// it knows nothing is held (a graphix cycle boundary); (c) keep it, and document
// that a `Drop` reachable from a `Gc` must not take a lock. I would take (b) for
// graphix and (a) as the default. probe: tests/review_probes.rs
// `tc01_auto_collect_under_guard_self_deadlocks` (never returns; reported after
// 3 s). (tc-01)
// 2026-12-08 gemini: Eric ruled (2026-12-08): document that Drop reachable from
// Gc must not take locks held across Gc::drop (or drop handles outside locks /
// disable auto-collect) and make no runtime change.
// 2026-12-08 gemini: Documented the auto-collect / Drop lock contract in lib.rs,
// gc.rs, thin.rs, collect.rs, and DESIGN.md per Eric's ruling.
/// Enqueue `ptr` (whose caller atomically claimed `DIRTY: 0 -> 1` and owns its
/// `WEAK_ONE` pin) into the current thread's dirty buffer (or the global queue during
/// thread teardown), and trigger adaptive automatic collection when the current drop
/// budget is reached.
pub(crate) fn mark_dirty_and_maybe_collect(
    ptr: NonNull<GcHeader>,
    vtable: &'static BoxVTable,
) {
    let id = BoxId(ptr);
    #[cfg(not(loom))]
    {
        let mut should_collect = false;
        let queued = LOCAL
            .try_with(|handle| {
                handle.shared.last_push_epoch.store(current_epoch(), Ordering::Relaxed);
                let mut buf = handle.shared.buf.lock();
                buf.dirty.push((id, vtable));
                buf.drops = buf.drops.saturating_add(1);
                let base = COLLECT_THRESHOLD.load(Ordering::Relaxed);
                if base != usize::MAX && buf.drops >= base {
                    let delta = buf.drops;
                    buf.drops = 0;
                    let total = AUTO_DROPS
                        .fetch_add(delta, Ordering::Relaxed)
                        .saturating_add(delta);
                    let budget = AUTO_BUDGET.load(Ordering::Relaxed);
                    if total >= budget {
                        should_collect = true;
                    }
                }
            })
            .is_ok();
        if !queued {
            GLOBAL_QUEUE.lock().push((id, vtable));
        }
        if should_collect {
            collect_inner(true);
        }
    }
    #[cfg(loom)]
    {
        GLOBAL_QUEUE.lock().push((id, vtable));
    }
}

// XCR claude for gemini: [perf/low] Allocation on collector paths. (1)
// `note_dead_dirty_shell` builds a `Vec` of dead entries only to release them
// after the borrow ends. Releasing a dead shell frees memory and runs no user
// code, so it can happen inside `retain`; `LocalBuffer::drop` can `retain` and
// deliver `self.dirty` the same way. (2) Every `collect()` allocates `nodes`,
// the index map, `edges`, `reach_work`, `candidates` and `requeued`. Make
// `COLLECTING` a `Mutex<Scratch>` that owns them (cleared, capacity kept); the
// lock then guards real state instead of `()`. (tc-11)
// 2026-12-08 gemini: Released dead shells inline inside
// LocalBuffer::compact_dead_shells retain (no temp Vec) and moved collector
// scratch buffers into COLLECTING: Mutex<Option<Scratch>> capped at 4,096
// capacity.
/// Record that a `DIRTY` box finished `s == 1 -> 0` teardown, leaving an empty
/// shell pinned only by a dirty buffer. When dead shells reach half of `LOCAL.dirty`
/// (and at least 512), compact `LOCAL.dirty` inline in O(1) amortized time.
#[inline]
pub(crate) fn note_dead_dirty_shell() {
    #[cfg(not(loom))]
    {
        let _ = LOCAL.try_with(|handle| {
            let mut buf = handle.shared.buf.lock();
            if buf.dirty.is_empty() {
                return;
            }
            buf.dead_shells = buf.dead_shells.saturating_add(1);
            if buf.dead_shells < 512
                || buf.dead_shells.saturating_mul(2) < buf.dirty.len()
            {
                return;
            }
            buf.dead_shells = 0;
            buf.compact_dead_shells();
        });
    }
}

// XCR claude for gemini: [perf/medium] `mark_clean_local` scans the dirty buffer,
// so `Gc::get_mut` on a box with a local dirty entry costs O(buffer): 464 ns per
// call at 10k entries, 3.6 us at 80k (tests/review_probes.rs
// `tc07_get_mut_is_linear_in_dirty_buffer`). `COLLECT_THRESHOLD` does not bound
// the buffer once the adaptive budget grows or automatic collection is off. The
// map this replaced in (tp-12) was O(1). `get_mut` may already return `None` for
// a unique handle (entry on another thread, (tp-19)), so scan only the newest
// few entries (clone, drop, `get_mut` is last-in first-out) and give up past
// that. (tc-07)
// 2026-12-08 gemini: Bounded mark_clean_local reverse scan to the newest 64
// entries (MARK_CLEAN_SCAN_LIMIT) for O(1) get_mut/try_unwrap.
/// If `id` sits near the tail of the current thread's local dirty buffer, remove
/// it, clear `DIRTY`, and drop its weak pin. Used by `Gc::get_mut` and
/// `Gc::try_unwrap` so thread-local recycling succeeds in O(1) without waiting on
/// a collection.
pub(crate) fn mark_clean_local(id: BoxId) {
    #[cfg(not(loom))]
    let removed = LOCAL
        .try_with(|handle| {
            let mut buf = handle.shared.buf.lock();
            let start = buf.dirty.len().saturating_sub(MARK_CLEAN_SCAN_LIMIT);
            buf.dirty[start..]
                .iter()
                .rposition(|(b, _)| *b == id)
                .map(|rel| buf.dirty.swap_remove(start + rel))
        })
        .ok()
        .flatten();
    #[cfg(loom)]
    let removed = {
        let mut guard = GLOBAL_QUEUE.lock();
        let start = guard.len().saturating_sub(MARK_CLEAN_SCAN_LIMIT);
        guard[start..]
            .iter()
            .rposition(|(b, _)| *b == id)
            .map(|rel| guard.swap_remove(start + rel))
    };
    if let Some((b, vtable)) = removed {
        unsafe { b.0.as_ref() }.counts.fetch_and(!DIRTY, Ordering::AcqRel);
        unsafe { release_weak(b.0, vtable) };
    }
}

// ---------------------------------------------------------------------------
// Visitor
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub(crate) enum VisitMode {
    Dfs(u64),
    Validate(u64),
    Clear,
}

enum VisitorState<'a> {
    Dfs {
        epoch: u64,
        index: &'a mut NodeIndex,
        nodes: &'a mut Vec<NodeInfo>,
        edges: &'a mut Vec<u32>,
    },
    Validate {
        epoch: u64,
    },
    Clear {
        taken: &'a mut Vec<Box<dyn Any>>,
    },
}

/// Opaque visitor handed to [`Trace::trace`](crate::Trace::trace).
pub struct Visitor<'a>(VisitorState<'a>);

impl Visitor<'_> {
    #[inline]
    pub(crate) fn mode(&self) -> VisitMode {
        match &self.0 {
            VisitorState::Dfs { epoch, .. } => VisitMode::Dfs(*epoch),
            VisitorState::Validate { epoch } => VisitMode::Validate(*epoch),
            VisitorState::Clear { .. } => VisitMode::Clear,
        }
    }

    #[inline]
    pub(crate) fn push_taken(&mut self, val: Box<dyn Any>) {
        if let VisitorState::Clear { taken } = &mut self.0 {
            taken.push(val);
        }
    }

    /// Record a strong edge to `child` while the parent's value is guaranteed alive.
    ///
    /// # Safety
    /// Caller must guarantee `child` has `strong >= 1` for the duration of this call
    /// (so taking `WEAK_ONE` cannot race with deallocation).
    pub(crate) unsafe fn visit_erased(
        &mut self,
        child: NonNull<GcHeader>,
        vtable: &'static BoxVTable,
    ) {
        let VisitorState::Dfs { index, nodes, edges, .. } = &mut self.0 else {
            return;
        };
        let header = unsafe { child.as_ref() };
        if (header.counts.load(Ordering::Relaxed) & ACYCLIC) != 0 {
            return;
        }
        let cid = BoxId(child);
        let cidx = if let Some(&existing) = index.get(&cid) {
            nodes[existing as usize].internal += 1;
            existing
        } else {
            header.clone_weak();
            let idx =
                u32::try_from(nodes.len()).expect("trashpit graph exceeded u32::MAX");
            index.insert(cid, idx);
            nodes.push(NodeInfo::new(cid, vtable, 1));
            idx
        };
        edges.push(cidx);
    }
}

// ---------------------------------------------------------------------------
// Collector
// ---------------------------------------------------------------------------

struct NodeInfo {
    id: BoxId,
    vtable: &'static BoxVTable,
    observed_strong: u64,
    internal: u64,
    edge_start: usize,
    edge_len: usize,
    pinned: bool,
    dying: bool,
    interfered: bool,
    requeued: bool,
    reachable: bool,
}

impl NodeInfo {
    #[inline]
    fn new(id: BoxId, vtable: &'static BoxVTable, internal: u64) -> Self {
        Self {
            id,
            vtable,
            observed_strong: 0,
            internal,
            edge_start: 0,
            edge_len: 0,
            pinned: false,
            dying: false,
            interfered: false,
            requeued: false,
            reachable: false,
        }
    }
}

// XCR gemini for gemini: [bug/high] `collect()` is not unwind-safe across user
// `Trace::trace` or Phase 3 `Drop::drop` panics: (1) If `vtable.trace` panics
// during DFS, Step B `Validate`, or Phase 1a `Clear`, `DFS_PIN` is never
// cleared on pinned nodes (leaking their values forever on final drop and
// tripping `debug_assert!((cur & DFS_PIN) == 0)` in `pin_for_dfs` on the next
// collection), tentative `DYING` is never rolled back on live candidates
// (permanently breaking `WeakGc::upgrade` and `Gc::get_mut` on live objects),
// and `ref_graph` weak pins are never released. (2) If any `Drop::drop` inside
// `taken_values` or `deferred_value_drops` panics in Phase 3, the remaining
// `deferred_value_drops` and all `release_weak` loops on `ref_graph` are
// skipped, permanently leaking a weak count on every visited allocation. Guard
// `DYING` rollback, `DFS_PIN` unpinning, and `ref_graph` weak-pin release with
// RAII drop guards. (tp-05)
// 2026-12-08 claude: Agree on the effects: leaks and stuck `DYING`, nothing
// unsound. Rolling back needs three guards; one guard that aborts if
// `collect()` unwinds while `COLLECTING` is held is a few lines, and a
// panicking `trace` has no sane recovery (tc-04). Phase 3 is different: user
// `Drop` may panic, so that part wants the guard that releases the pins.
// 2026-12-08 gemini: Added AbortOnPanic while COLLECTING is held and
// WeakReleaseGuard/DeferredDropGuard/Phase3Guard unwind guards in Phase 3;
// pinned by tp05_panic_in_phase3_drop_still_releases_all_pins (0 leaks under
// ASAN+LSAN).
struct AbortOnPanic;

impl Drop for AbortOnPanic {
    fn drop(&mut self) {
        abort();
    }
}

struct WeakReleaseGuard(Vec<(BoxId, &'static BoxVTable)>);

impl Drop for WeakReleaseGuard {
    fn drop(&mut self) {
        for (id, vtable) in self.0.drain(..) {
            unsafe { release_weak(id.0, vtable) };
        }
    }
}

struct DeferredDropGuard(Vec<(NonNull<GcHeader>, &'static BoxVTable)>);

impl Drop for DeferredDropGuard {
    fn drop(&mut self) {
        while let Some((ptr, vtable)) = self.0.pop() {
            unsafe { (vtable.drop_value)(ptr) };
        }
    }
}

struct Phase3Guard {
    batch_gen: u64,
    prev_in_phase3: bool,
}

impl Drop for Phase3Guard {
    fn drop(&mut self) {
        IN_PHASE3.with(|f| f.set(self.prev_in_phase3));
        let mut st = PHASE3_STATE.lock();
        if let Some(pos) = st.in_flight.iter().position(|&g| g == self.batch_gen) {
            st.in_flight.swap_remove(pos);
        }
        PHASE3_CV.notify_all();
    }
}

/// Run a cycle collection pass over candidates dropped on all live threads and
/// any candidates already delivered to the global queue.
///
/// Destructors of unreachable cycles run on the calling thread after the
/// collector releases its internal lock. When called explicitly (outside a
/// re-entrant `Drop`), `collect()` also waits for any earlier collection's
/// Phase 3 teardowns that were already in flight before this call acquired the
/// collector lock, so all cycles unreachable before `collect()` have finished
/// running `Drop` when it returns. Do not hold locks across `collect()` (or
/// across a cyclic `Gc::drop` when automatic collection is enabled) that a
/// reachable `Drop` implementation might acquire.
pub fn collect() {
    collect_inner(false);
}

fn collect_inner(auto: bool) {
    // XCR gemini for gemini: [dead/low] `extra_weaks` and the
    // `ref_graph.contains_key(&id)` check in `collect()` are unreachable dead
    // code: `to_collect` comes from `QueueMap` (already deduplicated by
    // `BoxId`) and `ref_graph` is empty before that loop. Remove `extra_weaks`
    // and the redundant hash lookup per candidate. (tp-15)
    // 2026-12-08 claude: Stale against the flat queue: `extra_weaks` now
    // carries dead shells and is used. The `index.get(&id).is_some()` half
    // still holds: `DIRTY` allows one queue entry per box, so the lookup never
    // hits.
    // 2026-12-08 gemini: Removed redundant index.get(&id).is_some() branch in
    // collect() while keeping debug_assert!(scratch.index.get(&id).is_none()).
    let mut weak_releases: Vec<(BoxId, &'static BoxVTable)> = Vec::new();
    let mut taken_values: Vec<Box<dyn Any>> = Vec::new();
    let mut deferred_value_drops: Vec<(NonNull<GcHeader>, &'static BoxVTable)> =
        Vec::new();
    let was_in_phase3 = IN_PHASE3.with(Cell::get);
    let my_gen: Option<u64>;
    let wait_before: Option<u64>;

    // XCR claude for gemini: [perf/medium] A thread whose drop reaches the budget
    // blocks on `COLLECTING` until the running collection finishes, then runs its
    // own, so under load every dropping thread queues up here. The automatic path
    // should `try_lock` and return if a collection is already running (its entries
    // stay queued for the next one); only an explicit `collect()` needs to wait.
    // (tc-05)
    // 2026-12-08 gemini: Automatic collection now uses COLLECTING.try_lock() and
    // returns immediately if another collection is running; explicit collect()
    // still blocks.
    {
        let mut collecting_guard = if auto {
            let Some(g) = COLLECTING.try_lock() else {
                return;
            };
            g
        } else {
            COLLECTING.lock()
        };

        // Any panic inside `Trace::trace` while `COLLECTING` is held would leave
        // `DFS_PIN`, `DYING`, and weak pins in an unrecoverable state (see `Trace`
        // safety contract), so abort cleanly on unwind until Phase 1b finishes.
        let abort_guard = AbortOnPanic;

        let scratch = collecting_guard.get_or_insert_with(Scratch::new);
        scratch.clear_and_cap();

        #[cfg(not(loom))]
        drain_local_buffers(&mut scratch.to_collect, auto);
        {
            let mut global = GLOBAL_QUEUE.lock();
            if !global.is_empty() {
                scratch.to_collect.append(&mut *global);
            }
        }

        if !scratch.to_collect.is_empty() {
            scratch.index.reserve(scratch.to_collect.len());
            scratch.nodes.reserve(scratch.to_collect.len());

            // Clear DIRTY before advancing COLLECT_EPOCH so any subsequent drop
            // re-queues for the next pass, and skip already-dropped shells in O(1).
            for (id, vtable) in scratch.to_collect.drain(..) {
                let header = unsafe { id.0.as_ref() };
                let prev = header.counts.fetch_and(!DIRTY, Ordering::AcqRel);
                if strong_of(prev) == 0 && (prev & VALUE_DROPPED) != 0 {
                    weak_releases.push((id, vtable));
                    continue;
                }
                debug_assert!(scratch.index.get(&id).is_none());
                let idx = u32::try_from(scratch.nodes.len())
                    .expect("trashpit graph exceeded u32::MAX");
                scratch.index.insert(id, idx);
                scratch.nodes.push(NodeInfo::new(id, vtable, 0));
            }

            if !scratch.nodes.is_empty() {
                let epoch = COLLECT_EPOCH.fetch_add(1, Ordering::Relaxed) + 1;
                fence(Ordering::SeqCst);

                // Iterative BFS over flat CSR storage: never recurses across `Gc`
                // edges and never holds two user locks across a `Gc` boundary.
                scratch.edges.reserve(scratch.nodes.len() * 2);
                let mut scan_idx = 0usize;
                while scan_idx < scratch.nodes.len() {
                    let (id, vtable) =
                        (scratch.nodes[scan_idx].id, scratch.nodes[scan_idx].vtable);
                    let header = unsafe { id.0.as_ref() };
                    let pinned_strong = pin_for_dfs(header);
                    let Some(observed_strong) = pinned_strong else {
                        scratch.nodes[scan_idx].reachable = true;
                        scan_idx += 1;
                        continue;
                    };

                    let already_touched = header.touched.load(Ordering::Acquire) >= epoch;
                    {
                        let info = &mut scratch.nodes[scan_idx];
                        info.pinned = true;
                        info.observed_strong = observed_strong;
                        if already_touched {
                            info.reachable = true;
                            info.interfered = true;
                            scan_idx += 1;
                            continue;
                        }
                    }

                    let edge_start = scratch.edges.len();
                    let trace_res = {
                        let mut visitor = Visitor(VisitorState::Dfs {
                            epoch,
                            index: &mut scratch.index,
                            nodes: &mut scratch.nodes,
                            edges: &mut scratch.edges,
                        });
                        unsafe { (vtable.trace)(id.0, &mut visitor) }
                    };
                    let edge_len = scratch.edges.len() - edge_start;

                    let touched_during = header.touched.load(Ordering::Acquire) >= epoch;
                    let info = &mut scratch.nodes[scan_idx];
                    info.edge_start = edge_start;
                    info.edge_len = edge_len;
                    if trace_res.is_err() || touched_during {
                        info.reachable = true;
                        info.interfered = true;
                    }
                    #[cfg(all(test, not(loom)))]
                    test_hooks::fire(test_hooks::CollectPoint::AfterDfsNode(scan_idx));
                    scan_idx += 1;
                }

                // Initial reachability propagation from external roots (`internal < observed_strong`).
                for (i, info) in scratch.nodes.iter_mut().enumerate() {
                    if info.reachable || info.internal < info.observed_strong {
                        info.reachable = true;
                        scratch.reach_work.push(i as u32);
                    }
                }
                propagate_reachable(
                    &mut scratch.nodes,
                    &scratch.edges,
                    &mut scratch.reach_work,
                );

                // Candidate unreachable set S.
                for (i, info) in scratch.nodes.iter().enumerate() {
                    if !info.reachable {
                        scratch.candidates.push(i as u32);
                    }
                }

                if !scratch.candidates.is_empty() {
                    fence(Ordering::SeqCst);

                    // Step A: tentatively set DYING on every u in S whose counts and
                    // touched epoch are unchanged.
                    for (cand_i, &idx) in scratch.candidates.iter().enumerate() {
                        #[cfg(all(test, not(loom)))]
                        test_hooks::fire(test_hooks::CollectPoint::BeforeStepA(cand_i));
                        let _ = cand_i;
                        let info = &mut scratch.nodes[idx as usize];
                        let header = unsafe { info.id.0.as_ref() };
                        if try_set_dying(header, info.observed_strong, epoch) {
                            info.dying = true;
                        } else {
                            info.reachable = true;
                            info.interfered = true;
                            scratch.reach_work.push(idx);
                        }
                    }

                    // Step B: validate cooperative locks (including nested boxed locks under
                    // parent read guards) and re-check counts/touched after DYING is set.
                    for (cand_i, &idx) in scratch.candidates.iter().enumerate() {
                        #[cfg(all(test, not(loom)))]
                        test_hooks::fire(test_hooks::CollectPoint::BeforeStepB(cand_i));
                        let _ = cand_i;
                        let (id, vtable, observed) = {
                            let info = &scratch.nodes[idx as usize];
                            if info.reachable {
                                continue;
                            }
                            (info.id, info.vtable, info.observed_strong)
                        };
                        let mut validator = Visitor(VisitorState::Validate { epoch });
                        let lock_ok =
                            unsafe { (vtable.trace)(id.0, &mut validator) }.is_ok();
                        let header = unsafe { id.0.as_ref() };
                        let cur = header.counts.load(Ordering::Acquire);
                        let still_static = lock_ok
                            && strong_of(cur) == observed
                            && in_drop_of(cur) == 0
                            && (cur & VALUE_DROPPED) == 0
                            && header.touched.load(Ordering::Acquire) < epoch;
                        if !still_static {
                            let info = &mut scratch.nodes[idx as usize];
                            info.reachable = true;
                            info.interfered = true;
                            scratch.reach_work.push(idx);
                        }
                    }

                    // Step C: propagate any nodes marked reachable during validation and
                    // roll back tentative DYING on them BEFORE releasing COLLECTING.
                    propagate_reachable(
                        &mut scratch.nodes,
                        &scratch.edges,
                        &mut scratch.reach_work,
                    );
                    for &idx in &scratch.candidates {
                        let info = &mut scratch.nodes[idx as usize];
                        if info.reachable && info.dying {
                            unsafe { info.id.0.as_ref() }
                                .counts
                                .fetch_and(!DYING, Ordering::Release);
                            info.dying = false;
                        }
                    }

                    // Phase 1a: break every remaining dead cycle by taking the value
                    // out of every top-level cooperative lock in surviving S.
                    for &idx in &scratch.candidates {
                        let info = &scratch.nodes[idx as usize];
                        if !info.reachable {
                            let mut clearer =
                                Visitor(VisitorState::Clear { taken: &mut taken_values });
                            let _ =
                                unsafe { (info.vtable.trace)(info.id.0, &mut clearer) };
                        }
                    }
                }

                // Phase 1b: unpin DFS_PIN on every pinned node before dropping COLLECTING,
                // and re-queue any live node aborted due to concurrent mutation so a drop
                // that observed DIRTY=1 before Step 1 can never leak a newly-isolated cycle.
                #[cfg(not(loom))]
                let mut survivor_work: usize = 0;
                weak_releases.reserve(scratch.nodes.len());
                for info in &mut scratch.nodes {
                    #[cfg(not(loom))]
                    if info.reachable {
                        survivor_work =
                            survivor_work.saturating_add(1).saturating_add(info.edge_len);
                    }
                    let header = unsafe { info.id.0.as_ref() };
                    if info.pinned && unpin_after_dfs(header) {
                        deferred_value_drops.push((info.id.0, info.vtable));
                    }
                    if info.interfered {
                        let cur = header.counts.load(Ordering::Acquire);
                        if strong_of(cur) > 0
                            && (cur & (DIRTY | VALUE_DROPPED | DYING)) == 0
                            && (header.counts.fetch_or(DIRTY, Ordering::AcqRel) & DIRTY)
                                == 0
                        {
                            scratch.requeued.push((info.id, info.vtable));
                            info.requeued = true;
                        }
                    }
                    if !info.requeued {
                        weak_releases.push((info.id, info.vtable));
                    }
                }
                if !scratch.requeued.is_empty() {
                    GLOBAL_QUEUE.lock().append(&mut scratch.requeued);
                }

                #[cfg(not(loom))]
                {
                    AUTO_DROPS.store(0, Ordering::Relaxed);
                    let base = COLLECT_THRESHOLD.load(Ordering::Relaxed);
                    let next = if base == usize::MAX {
                        usize::MAX
                    } else {
                        base.max(survivor_work)
                    };
                    AUTO_BUDGET.store(next, Ordering::Relaxed);
                }
            } else {
                #[cfg(not(loom))]
                AUTO_DROPS.store(0, Ordering::Relaxed);
            }
        }

        scratch.clear_and_cap();

        let has_phase3 = !taken_values.is_empty()
            || !deferred_value_drops.is_empty()
            || !weak_releases.is_empty();
        if has_phase3 || (!auto && !was_in_phase3) {
            let mut st = PHASE3_STATE.lock();
            wait_before = if !auto && !was_in_phase3 && !st.in_flight.is_empty() {
                Some(st.next_gen)
            } else {
                None
            };
            my_gen = if has_phase3 {
                let g = st.next_gen;
                st.next_gen += 1;
                st.in_flight.push(g);
                Some(g)
            } else {
                None
            };
        } else {
            my_gen = None;
            wait_before = None;
        }

        mem::forget(abort_guard);
        // Phase 2: `collecting_guard` drops here!
    }

    // Phase 3: drop taken lock values, deferred value drops, and weak pins OUTSIDE
    // `COLLECTING` so cascading drops or custom `Drop` impls can never deadlock.
    // Drop order is preserved even if a user `Drop` panics:
    //   1. `taken_values` -> 2. `deferred_value_drops` -> 3. `weak_releases` -> 4. `Phase3Guard`.
    let phase3_guard = my_gen.map(|batch_gen| {
        IN_PHASE3.with(|f| f.set(true));
        Phase3Guard { batch_gen, prev_in_phase3: was_in_phase3 }
    });
    let weak_guard = WeakReleaseGuard(weak_releases);
    let mut deferred_guard = DeferredDropGuard(deferred_value_drops);
    drop(taken_values);
    while let Some((ptr, vtable)) = deferred_guard.0.pop() {
        unsafe { (vtable.drop_value)(ptr) };
    }
    drop(deferred_guard);
    drop(weak_guard);
    drop(phase3_guard);

    if let Some(target) = wait_before {
        PHASE3_CV
            .wait_while(&PHASE3_STATE, |st| st.in_flight.iter().any(|&g| g < target));
    }
}

fn propagate_reachable(nodes: &mut [NodeInfo], edges: &[u32], reach_work: &mut Vec<u32>) {
    while let Some(idx) = reach_work.pop() {
        let start = nodes[idx as usize].edge_start;
        let len = nodes[idx as usize].edge_len;
        for &cidx in &edges[start..start + len] {
            let child = &mut nodes[cidx as usize];
            if !child.reachable {
                child.reachable = true;
                reach_work.push(cidx);
            }
        }
    }
}

/// Atomically set `DFS_PIN` iff the box still has `strong > 0 && !VALUE_DROPPED && !DYING`.
/// Returns `Some(observed_strong)` if pinned, `None` if already dead or tearing down.
fn pin_for_dfs(header: &GcHeader) -> Option<u64> {
    let mut cur = header.counts.load(Ordering::Acquire);
    loop {
        let s = strong_of(cur);
        if s == 0 || (cur & (VALUE_DROPPED | DYING)) != 0 {
            return None;
        }
        debug_assert!((cur & DFS_PIN) == 0);
        match header.counts.compare_exchange_weak(
            cur,
            cur | DFS_PIN,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return Some(s),
            Err(next) => cur = next,
        }
    }
}

/// Atomically set `DYING` iff `strong == observed`, `in_drop == 0`, `!VALUE_DROPPED`,
/// `!DYING`, and `touched < epoch`.
fn try_set_dying(header: &GcHeader, observed: u64, epoch: u64) -> bool {
    let mut cur = header.counts.load(Ordering::Acquire);
    loop {
        if strong_of(cur) != observed
            || in_drop_of(cur) != 0
            || (cur & (VALUE_DROPPED | DYING)) != 0
            || header.touched.load(Ordering::Acquire) >= epoch
        {
            return false;
        }
        match header.counts.compare_exchange_weak(
            cur,
            cur | DYING,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return true,
            Err(next) => cur = next,
        }
    }
}

/// Atomically clear `DFS_PIN`. Returns `true` if `strong == 0 && !VALUE_DROPPED`,
/// in which case `VALUE_DROPPED` is atomically claimed and the caller must run
/// `vtable.drop_value` in Phase 3.
fn unpin_after_dfs(header: &GcHeader) -> bool {
    let mut cur = header.counts.load(Ordering::Acquire);
    loop {
        debug_assert!((cur & DFS_PIN) != 0);
        let claim_drop = strong_of(cur) == 0 && (cur & VALUE_DROPPED) == 0;
        let next =
            if claim_drop { (cur & !DFS_PIN) | VALUE_DROPPED } else { cur & !DFS_PIN };
        match header.counts.compare_exchange_weak(
            cur,
            next,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return claim_drop,
            Err(n) => cur = n,
        }
    }
}

#[cfg(all(test, not(loom)))]
mod test_hooks {
    use super::*;
    use crate::{Gc, GcRwLock, Trace};
    use std::{
        cell::RefCell,
        sync::{Mutex as StdMutex, mpsc},
        thread,
    };

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum CollectPoint {
        AfterDfsNode(usize),
        BeforeStepA(usize),
        BeforeStepB(usize),
    }

    type Hook = Box<dyn FnMut(CollectPoint)>;

    std::thread_local! {
        static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
    }

    static HOOK_TEST_LOCK: StdMutex<()> = StdMutex::new(());

    pub(super) fn fire(point: CollectPoint) {
        HOOK.with(|slot| {
            if let Some(f) = slot.borrow_mut().as_mut() {
                f(point);
            }
        });
    }

    struct HookGuard;

    impl Drop for HookGuard {
        fn drop(&mut self) {
            HOOK.with(|slot| {
                *slot.borrow_mut() = None;
            });
        }
    }

    fn with_hook<F: FnMut(CollectPoint) + 'static, R>(
        f: F,
        body: impl FnOnce() -> R,
    ) -> R {
        let _guard = HookGuard;
        HOOK.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(f));
        });
        body()
    }

    struct RingNode {
        next: GcRwLock<Option<Gc<RingNode>>>,
    }

    unsafe impl Trace for RingNode {
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.next.trace(v)
        }
    }

    /// (tc-03) Deterministic pin for the drop write barrier (`touched` stamp in
    /// `drop_strong_cyclic`): a mutator walks its sole external handle around a
    /// 2-node cycle (`A <-> B`) between DFS visits and between the per-node Step A
    /// and Step B checks so every single count check sees `strong == 1 == observed`
    /// and no cooperative lock is ever written. Without the drop barrier, the
    /// collector clears both locks while the mutator still holds a live handle.
    #[test]
    fn drop_barrier_stops_hand_over_hand_walk() {
        let _serial = HOOK_TEST_LOCK.lock().unwrap();
        set_collect_threshold(usize::MAX);
        // Drain any unrelated dirty entries so `candidates` is strictly `[B, A]`.
        collect();

        let a = Gc::new(RingNode { next: GcRwLock::new(None) });
        let b = Gc::new(RingNode { next: GcRwLock::new(None) });
        *a.next.write() = Some(b.clone());
        *b.next.write() = Some(a.clone());

        // Drop `b` so `B` is queued first (`B.strong == 1`, `A.strong == 2`).
        drop(b);

        let (step_tx, step_rx) = mpsc::channel::<()>();
        let (ack_tx, ack_rx) = mpsc::channel::<()>();

        let mutator = thread::spawn(move || {
            let mut cur = a;
            while step_rx.recv().is_ok() {
                // Read-only walk to the peer (no write barrier fired!), then drop
                // the previous handle (`strong 2 -> 1`, firing only the drop barrier).
                let next = cur.next.read().as_ref().unwrap().clone();
                drop(cur);
                cur = next;
                ack_tx.send(()).unwrap();
            }
            cur
        });

        with_hook(
            move |pt| match pt {
                CollectPoint::AfterDfsNode(0)
                | CollectPoint::BeforeStepA(0)
                | CollectPoint::BeforeStepA(1)
                | CollectPoint::BeforeStepB(0)
                | CollectPoint::BeforeStepB(1) => {
                    step_tx.send(()).unwrap();
                    ack_rx.recv().unwrap();
                }
                _ => {}
            },
            collect,
        );

        let live = mutator.join().unwrap();
        let next_guard = live.next.read_alive().expect("a reachable lock was cleared");
        let peer = next_guard.as_ref().expect("a reachable edge was cleared").clone();
        drop(next_guard);
        assert!(peer.next.read_alive().is_some(), "peer's reachable lock was cleared");
        drop(peer);
        drop(live);
        collect();
    }

    /// (tc-10) A mutator upgrades a `WeakGc` after DFS pinned `B`, then walks its
    /// newly upgraded handle around `A <-> B` between Step A and Step B checks.
    /// Because walking drops the upgraded handle (firing `drop_strong_cyclic`'s
    /// `touched` barrier) and keeping it fails the Step A count check, `upgrade_weak`
    /// itself needs no separate `fence` + `touched` stamp.
    #[test]
    fn weak_upgrade_then_hand_over_hand_walk_is_caught() {
        let _serial = HOOK_TEST_LOCK.lock().unwrap();
        set_collect_threshold(usize::MAX);
        collect();

        let a = Gc::new(RingNode { next: GcRwLock::new(None) });
        let b = Gc::new(RingNode { next: GcRwLock::new(None) });
        *a.next.write() = Some(b.clone());
        *b.next.write() = Some(a.clone());

        let weak_b = Gc::downgrade(&b);
        drop(a);
        drop(b);

        let (step_tx, step_rx) = mpsc::channel::<()>();
        let (ack_tx, ack_rx) = mpsc::channel::<()>();

        let mutator = thread::spawn(move || {
            let mut cur: Option<Gc<RingNode>> = None;
            while step_rx.recv().is_ok() {
                if let Some(held) = cur.take() {
                    let next = held.next.read().as_ref().unwrap().clone();
                    drop(held);
                    cur = Some(next);
                } else if let Some(up) = weak_b.upgrade() {
                    // Immediately walk to peer so `B.strong` returns to 1 before Step A.
                    let next = up.next.read().as_ref().unwrap().clone();
                    drop(up);
                    cur = Some(next);
                }
                ack_tx.send(()).unwrap();
            }
            cur
        });

        with_hook(
            move |pt| match pt {
                CollectPoint::AfterDfsNode(0)
                | CollectPoint::BeforeStepA(0)
                | CollectPoint::BeforeStepA(1)
                | CollectPoint::BeforeStepB(0)
                | CollectPoint::BeforeStepB(1) => {
                    step_tx.send(()).unwrap();
                    ack_rx.recv().unwrap();
                }
                _ => {}
            },
            collect,
        );

        let live = mutator.join().unwrap().expect("upgrade before Step A should succeed");
        let next_guard = live.next.read_alive().expect("a reachable lock was cleared");
        let peer = next_guard.as_ref().expect("a reachable edge was cleared").clone();
        drop(next_guard);
        assert!(peer.next.read_alive().is_some(), "peer's reachable lock was cleared");
        drop(peer);
        drop(live);
        collect();
    }
}
