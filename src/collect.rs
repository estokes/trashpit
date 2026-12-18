//! Iterative static-subgraph-validated cycle collector.

use crate::{
    header::{
        ACYCLIC, DFS_PIN, DIRTY, DYING, GcHeader, VALUE_DROPPED, in_drop_of,
        release_dirty_pin, release_pin, strong_of,
    },
    sync::{AtomicU64, AtomicUsize, Condvar, Mutex, Ordering},
    trace::TraceResult,
};
#[cfg(not(loom))]
use ahash::AHashMap;
#[cfg(not(loom))]
use std::sync::{Arc as StdArc, Weak as StdWeak, atomic::AtomicBool};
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

    fn len(&self) -> usize {
        self.0.len()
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

// SAFETY: `BoxId` is only dereferenced while holding a strong handle or a pin.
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

#[cfg(not(loom))]
const MIN_SCRATCH_CAP: usize = DEFAULT_COLLECT_THRESHOLD * 2;
#[cfg(loom)]
const MIN_SCRATCH_CAP: usize = 64;
const MARK_CLEAN_SCAN_LIMIT: usize = 64;

#[inline]
fn clear_and_shrink_vec<T>(v: &mut Vec<T>, used: usize, min_cap: usize) {
    v.clear();
    let keep = used.saturating_mul(2).max(min_cap);
    if v.capacity() > used.saturating_mul(4).max(min_cap) {
        v.shrink_to(keep);
    }
}

#[inline]
fn clear_and_shrink_index(m: &mut NodeIndex, min_cap: usize) {
    let used = m.len();
    m.clear();
    let keep = used.saturating_mul(2).max(min_cap);
    if m.capacity() > used.saturating_mul(4).max(min_cap) {
        m.shrink_to(keep);
    }
}

struct EmptyTakenBuf(Vec<Box<dyn Any>>);

// SAFETY: `EmptyTakenBuf` is always empty (`len == 0`), so it carries only a
// raw heap buffer with no `!Send` values inside.
unsafe impl Send for EmptyTakenBuf {}

impl EmptyTakenBuf {
    fn new() -> Self {
        Self(Vec::new())
    }

    fn take(&mut self) -> Vec<Box<dyn Any>> {
        mem::take(&mut self.0)
    }

    fn from_cleared(mut buf: Vec<Box<dyn Any>>, used: usize) -> Self {
        clear_and_shrink_vec(&mut buf, used, MIN_SCRATCH_CAP);
        debug_assert!(buf.is_empty());
        Self(buf)
    }

    fn capacity(&self) -> usize {
        self.0.capacity()
    }
}

struct Scratch {
    to_collect: Queue,
    index: NodeIndex,
    nodes: Vec<NodeInfo>,
    edges: Vec<u32>,
    reach_work: Vec<u32>,
    candidates: Vec<u32>,
    requeued: Queue,
    taken_values: EmptyTakenBuf,
    deferred_value_drops: Queue,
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
            taken_values: EmptyTakenBuf::new(),
            deferred_value_drops: Vec::new(),
        }
    }

    fn finish_pass(&mut self, to_collect_used: usize, requeued_used: usize) {
        let nodes_used = self.nodes.len();
        let edges_used = self.edges.len();
        let candidates_used = self.candidates.len();
        clear_and_shrink_vec(&mut self.to_collect, to_collect_used, MIN_SCRATCH_CAP);
        clear_and_shrink_index(&mut self.index, MIN_SCRATCH_CAP);
        clear_and_shrink_vec(&mut self.nodes, nodes_used, MIN_SCRATCH_CAP);
        clear_and_shrink_vec(&mut self.edges, edges_used, MIN_SCRATCH_CAP * 2);
        clear_and_shrink_vec(&mut self.reach_work, nodes_used, MIN_SCRATCH_CAP);
        clear_and_shrink_vec(&mut self.candidates, candidates_used, MIN_SCRATCH_CAP);
        clear_and_shrink_vec(&mut self.requeued, requeued_used, MIN_SCRATCH_CAP);
    }
}

#[cfg(not(loom))]
static COLLECTING: Mutex<Option<Scratch>> = Mutex::new(None);

#[cfg(not(loom))]
static GLOBAL_QUEUE: Mutex<Queue> = Mutex::new(Vec::new());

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

#[cfg(not(loom))]
struct LocalBuffer {
    dirty: Queue,
    drops: usize,
    dead_shells: usize,
    missed_collects: u8,
}

#[cfg(not(loom))]
impl LocalBuffer {
    fn new() -> Self {
        Self { dirty: Vec::new(), drops: 0, dead_shells: 0, missed_collects: 0 }
    }

    fn compact_dead_shells(&mut self) {
        self.dirty.retain(|&(id, vtable)| {
            let cur = unsafe { id.0.as_ref() }.counts.load(Ordering::Acquire);
            if strong_of(cur) == 0 && (cur & VALUE_DROPPED) != 0 {
                // Value already dropped: reclaim the shell inline without touching
                // TLS or running any user `Drop` code.
                unsafe { release_dirty_pin(id.0, vtable) };
                false
            } else {
                true
            }
        });
    }
}

#[cfg(not(loom))]
const MAX_SKIP_EPOCHS: u64 = 4;

#[cfg(not(loom))]
struct SharedLocalBuffer {
    last_push_epoch: AtomicU64,
    last_drain_epoch: AtomicU64,
    needs_drain: AtomicBool,
    buf: Mutex<LocalBuffer>,
}

#[cfg(not(loom))]
struct ThreadLocalHandle {
    shared: StdArc<SharedLocalBuffer>,
}

#[cfg(not(loom))]
impl ThreadLocalHandle {
    fn new() -> Self {
        let epoch = current_epoch();
        let shared = StdArc::new(SharedLocalBuffer {
            last_push_epoch: AtomicU64::new(epoch),
            last_drain_epoch: AtomicU64::new(epoch),
            needs_drain: AtomicBool::new(false),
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
    static IN_COLLECT: Cell<bool> = const { Cell::new(false) };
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
/// The default threshold is `8_192` cyclic drops. Automatic collection adapts
/// upward proportionally to surviving traced work so amortized collector cost
/// stays O(1) per drop; pass `usize::MAX` to disable automatic collection so
/// that only explicit [`collect`] calls run.
///
/// Because automatic collection runs synchronously inside [`Gc::drop`](crate::Gc)
/// and [`ThinGc::drop`](crate::ThinGc) on the dropping thread, `Drop`
/// implementations reachable from a `Gc` must not acquire locks that may be
/// held across a `Gc` drop. Callers that cannot guarantee that should drop
/// `Gc` handles outside those locks or disable automatic collection with
/// `set_collect_threshold(usize::MAX)`.
pub fn set_collect_threshold(drops: usize) {
    COLLECT_THRESHOLD.store(drops, Ordering::Relaxed);
    #[cfg(not(loom))]
    {
        AUTO_BUDGET.store(drops, Ordering::Relaxed);
        AUTO_DROPS.store(0, Ordering::Relaxed);
    }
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
                && !shared.needs_drain.load(Ordering::Relaxed)
                && shared.last_push_epoch.load(Ordering::Relaxed).saturating_add(1)
                    >= cur_epoch
                && cur_epoch
                    .saturating_sub(shared.last_drain_epoch.load(Ordering::Relaxed))
                    < MAX_SKIP_EPOCHS
            {
                return true;
            }
        }
        let mut buf = shared.buf.lock();
        shared.needs_drain.store(false, Ordering::Relaxed);
        shared.last_drain_epoch.store(cur_epoch, Ordering::Relaxed);
        buf.drops = 0;
        buf.dead_shells = 0;
        buf.missed_collects = 0;
        if !buf.dirty.is_empty() {
            let used = buf.dirty.len();
            out.append(&mut buf.dirty);
            let keep = used.saturating_mul(2).max(MIN_SCRATCH_CAP);
            if buf.dirty.capacity() > used.saturating_mul(4).max(MIN_SCRATCH_CAP) {
                buf.dirty.shrink_to(keep);
            }
        }
        true
    });
}

#[cfg(not(loom))]
fn record_missed_auto_collect() {
    let base = COLLECT_THRESHOLD.load(Ordering::Relaxed);
    if base == usize::MAX {
        return;
    }
    let _ = LOCAL.try_with(|h| {
        let mut buf = h.shared.buf.lock();
        if buf.dirty.len() >= base {
            buf.missed_collects = buf.missed_collects.saturating_add(1);
        }
    });
}

/// Enqueue `ptr` (whose caller atomically claimed `DIRTY: 0 -> 1` and owns its
/// `PIN_ONE`) into the current thread's dirty buffer (or the global queue during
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
        let mut block_on_collect = false;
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
                    handle.shared.needs_drain.store(true, Ordering::Relaxed);
                    let total = AUTO_DROPS
                        .fetch_add(delta, Ordering::Relaxed)
                        .saturating_add(delta);
                    let budget = AUTO_BUDGET.load(Ordering::Relaxed);
                    if total >= budget {
                        should_collect = true;
                        if buf.dirty.len() >= base && buf.missed_collects > 0 {
                            block_on_collect = true;
                        }
                    }
                }
            })
            .is_ok();
        if !queued {
            GLOBAL_QUEUE.lock().push((id, vtable));
        }
        if should_collect {
            collect_inner(CollectMode::Auto { block: block_on_collect });
        }
    }
    #[cfg(loom)]
    {
        GLOBAL_QUEUE.lock().push((id, vtable));
    }
}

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

/// If `id` sits near the tail of the current thread's local dirty buffer, remove
/// it, clear `DIRTY`, and release its pin. Used by `Gc::get_mut` and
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
        unsafe { release_dirty_pin(b.0, vtable) };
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
///
/// Implementations of [`Trace`](crate::Trace) should only forward `visitor` to
/// their child fields' `trace` methods.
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
    /// (so taking `PIN_ONE` cannot race with deallocation).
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
            header.clone_pin();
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
    interfered: bool,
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
            interfered: false,
            reachable: false,
        }
    }
}

struct AbortOnPanic;

impl Drop for AbortOnPanic {
    fn drop(&mut self) {
        abort();
    }
}

#[inline]
unsafe fn drop_deferred_value(ptr: NonNull<GcHeader>, vtable: &'static BoxVTable) {
    struct ReleasePinOnDrop(NonNull<GcHeader>, &'static BoxVTable);
    impl Drop for ReleasePinOnDrop {
        #[inline]
        fn drop(&mut self) {
            unsafe { release_pin(self.0, self.1) };
        }
    }
    let _pin = ReleasePinOnDrop(ptr, vtable);
    unsafe { (vtable.drop_value)(ptr) };
}

struct DeferredDropGuard(Queue);

impl Drop for DeferredDropGuard {
    fn drop(&mut self) {
        while let Some((id, vtable)) = self.0.pop() {
            unsafe { drop_deferred_value(id.0, vtable) };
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum CollectMode {
    Manual,
    #[cfg(not(loom))]
    Auto {
        block: bool,
    },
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
    collect_inner(CollectMode::Manual);
}

fn collect_inner(mode: CollectMode) {
    let mut taken_values: Vec<Box<dyn Any>>;
    let mut deferred_value_drops: Queue;
    let was_in_phase3 = IN_PHASE3.with(Cell::get);
    let my_gen: Option<u64>;
    let wait_before: Option<u64>;

    {
        let mut collecting_guard = match mode {
            CollectMode::Manual => COLLECTING.lock(),
            #[cfg(not(loom))]
            CollectMode::Auto { block } => {
                if IN_COLLECT.with(Cell::get) {
                    return;
                }
                if block {
                    let g = COLLECTING.lock();
                    if !LOCAL
                        .try_with(|h| h.shared.needs_drain.load(Ordering::Relaxed))
                        .unwrap_or(false)
                    {
                        return;
                    }
                    g
                } else {
                    let Some(g) = COLLECTING.try_lock() else {
                        record_missed_auto_collect();
                        return;
                    };
                    g
                }
            }
        };

        // Any panic inside `Trace::trace` while `COLLECTING` is held would leave
        // `DFS_PIN`, `DYING`, and internal pins in an unrecoverable state (see
        // `Trace` safety contract), so abort cleanly on unwind until Phase 1b finishes.
        let abort_guard = AbortOnPanic;
        #[cfg(not(loom))]
        IN_COLLECT.with(|f| f.set(true));

        let scratch = collecting_guard.get_or_insert_with(Scratch::new);
        taken_values = scratch.taken_values.take();
        deferred_value_drops = mem::take(&mut scratch.deferred_value_drops);
        deferred_value_drops.clear();
        let mut to_collect_used = 0usize;
        let mut requeued_used = 0usize;

        #[cfg(not(loom))]
        drain_local_buffers(&mut scratch.to_collect, mode != CollectMode::Manual);
        {
            let mut global = GLOBAL_QUEUE.lock();
            if !global.is_empty() {
                scratch.to_collect.append(&mut *global);
            }
        }
        #[cfg(not(loom))]
        AUTO_DROPS.store(0, Ordering::Relaxed);

        if !scratch.to_collect.is_empty() {
            to_collect_used = scratch.to_collect.len();
            scratch.index.reserve(to_collect_used);
            scratch.nodes.reserve(to_collect_used);

            // Clear DIRTY before advancing COLLECT_EPOCH so any subsequent drop
            // re-queues for the next pass, and reclaim already-dropped shells in O(1).
            for (id, vtable) in scratch.to_collect.drain(..) {
                let header = unsafe { id.0.as_ref() };
                let prev = header.counts.fetch_and(!DIRTY, Ordering::AcqRel);
                if strong_of(prev) == 0 && (prev & VALUE_DROPPED) != 0 {
                    unsafe { release_pin(id.0, vtable) };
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
                    #[cfg(test)]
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
                    // Validate cooperative locks (including nested boxed locks under
                    // parent read guards) and re-check counts/touched on every u in S.
                    for (cand_i, &idx) in scratch.candidates.iter().enumerate() {
                        #[cfg(test)]
                        test_hooks::fire(test_hooks::CollectPoint::BeforeValidate(
                            cand_i,
                        ));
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
                            && (cur & (VALUE_DROPPED | DYING)) == 0
                            && header.touched.load(Ordering::Acquire) < epoch;
                        if !still_static {
                            let info = &mut scratch.nodes[idx as usize];
                            info.reachable = true;
                            info.interfered = true;
                            scratch.reach_work.push(idx);
                        }
                    }

                    propagate_reachable(
                        &mut scratch.nodes,
                        &scratch.edges,
                        &mut scratch.reach_work,
                    );

                    // Phase 1a: every surviving candidate is permanently unreachable.
                    // Mark it `DYING` so a subsequent `collect()` cannot re-pin it
                    // while Phase 3 unwinds its strong references, then clear its
                    // top-level cooperative locks.
                    for &idx in &scratch.candidates {
                        let info = &scratch.nodes[idx as usize];
                        if !info.reachable {
                            unsafe { info.id.0.as_ref() }
                                .counts
                                .fetch_or(DYING, Ordering::Release);
                            let mut clearer =
                                Visitor(VisitorState::Clear { taken: &mut taken_values });
                            let _ =
                                unsafe { (info.vtable.trace)(info.id.0, &mut clearer) };
                        }
                    }
                }

                // Phase 1b: unpin DFS_PIN on every pinned node before dropping COLLECTING,
                // transfer deferred value drops and re-queued interfered nodes, and
                // release all remaining collector pins while `COLLECTING` is still held
                // (never runs user `Drop`, keeping `pin` strictly bounded <= 34).
                #[cfg(not(loom))]
                let mut survivor_work: usize = 0;
                for info in &scratch.nodes {
                    #[cfg(not(loom))]
                    if info.reachable {
                        survivor_work =
                            survivor_work.saturating_add(1).saturating_add(info.edge_len);
                    }
                    let header = unsafe { info.id.0.as_ref() };
                    if info.pinned && unpin_after_dfs(header) {
                        deferred_value_drops.push((info.id, info.vtable));
                        continue;
                    }
                    if info.interfered {
                        let cur = header.counts.load(Ordering::Acquire);
                        if strong_of(cur) > 0
                            && (cur & (DIRTY | VALUE_DROPPED | DYING)) == 0
                            && (header.counts.fetch_or(DIRTY, Ordering::AcqRel) & DIRTY)
                                == 0
                        {
                            scratch.requeued.push((info.id, info.vtable));
                            continue;
                        }
                    }
                    unsafe { release_pin(info.id.0, info.vtable) };
                }
                if !scratch.requeued.is_empty() {
                    requeued_used = scratch.requeued.len();
                    GLOBAL_QUEUE.lock().append(&mut scratch.requeued);
                }

                #[cfg(not(loom))]
                {
                    let base = COLLECT_THRESHOLD.load(Ordering::Relaxed);
                    let next = if base == usize::MAX {
                        usize::MAX
                    } else {
                        base.max(survivor_work)
                    };
                    AUTO_BUDGET.store(next, Ordering::Relaxed);
                }
            }
        }

        scratch.finish_pass(to_collect_used, requeued_used);

        let has_phase3 = !taken_values.is_empty() || !deferred_value_drops.is_empty();
        let is_manual = mode == CollectMode::Manual;
        if has_phase3 || (is_manual && !was_in_phase3) {
            let mut st = PHASE3_STATE.lock();
            wait_before = if is_manual && !was_in_phase3 && !st.in_flight.is_empty() {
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

        #[cfg(not(loom))]
        IN_COLLECT.with(|f| f.set(false));
        mem::forget(abort_guard);
        // Phase 2: `collecting_guard` drops here!
    }

    // Phase 3: drop taken lock values and deferred value drops OUTSIDE `COLLECTING`
    // so cascading drops or custom `Drop` impls can never deadlock.
    // Drop order is preserved even if a user `Drop` panics:
    //   1. `taken_values` -> 2. `deferred_value_drops` (each + `release_pin`) -> 3. `Phase3Guard`.
    let taken_used = taken_values.len();
    let deferred_used = deferred_value_drops.len();

    let phase3_guard = my_gen.map(|batch_gen| {
        IN_PHASE3.with(|f| f.set(true));
        Phase3Guard { batch_gen, prev_in_phase3: was_in_phase3 }
    });
    let mut deferred_guard = DeferredDropGuard(deferred_value_drops);
    taken_values.clear();
    while let Some((id, vtable)) = deferred_guard.0.pop() {
        unsafe { drop_deferred_value(id.0, vtable) };
    }
    let mut deferred_buf = mem::take(&mut deferred_guard.0);
    drop(deferred_guard);
    drop(phase3_guard);

    if taken_values.capacity() > 0 || deferred_buf.capacity() > 0 {
        let taken_buf = EmptyTakenBuf::from_cleared(taken_values, taken_used);
        clear_and_shrink_vec(&mut deferred_buf, deferred_used, MIN_SCRATCH_CAP);
        if let Some(mut guard) = COLLECTING.try_lock()
            && let Some(scratch) = guard.as_mut()
        {
            if taken_buf.capacity() > scratch.taken_values.capacity() {
                scratch.taken_values = taken_buf;
            }
            if deferred_buf.capacity() > scratch.deferred_value_drops.capacity() {
                scratch.deferred_value_drops = deferred_buf;
            }
        }
    }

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

#[cfg(test)]
mod test_hooks {
    use super::*;
    #[cfg(loom)]
    use crate::GcOnceLock;
    #[cfg(not(loom))]
    use crate::GcRwLock;
    use crate::{Gc, Trace};
    use std::cell::RefCell;
    #[cfg(not(loom))]
    use std::{
        sync::{Mutex as StdMutex, MutexGuard as StdMutexGuard, PoisonError, mpsc},
        thread,
        time::Duration,
    };

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum CollectPoint {
        AfterDfsNode(usize),
        BeforeValidate(usize),
    }

    type Hook = Box<dyn FnMut(CollectPoint)>;

    /// How long a test waits for a worker that should not be blocked.
    #[cfg(not(loom))]
    const PATIENCE: Duration = Duration::from_secs(30);

    std::thread_local! {
        static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
    }

    #[cfg(not(loom))]
    static HOOK_TEST_LOCK: StdMutex<()> = StdMutex::new(());

    #[cfg(not(loom))]
    fn serialize_hook_tests() -> StdMutexGuard<'static, ()> {
        HOOK_TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner)
    }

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

    #[cfg(not(loom))]
    struct RingNode {
        next: GcRwLock<Option<Gc<RingNode>>>,
    }

    #[cfg(not(loom))]
    unsafe impl Trace for RingNode {
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.next.trace(v)
        }
    }

    #[cfg(not(loom))]
    enum WalkStep {
        Requeue,
        Hop,
    }

    /// A mutator walks its sole external handle around a 2-node cycle
    /// (`A <-> B`) between DFS visits and before each per-node validation check,
    /// so every count check sees `strong == 1 == observed` and no cooperative
    /// lock is ever written. Each hop drops the handle it leaves; the first
    /// leaves `A` before `pin_for_dfs` reaches it, the other two leave a box
    /// that holds `DFS_PIN`.
    ///
    /// With `requeue_first`, an unrelated box is scanned first and the mutator
    /// then drops a spare handle to `A` and to `B`, so both are `DIRTY` again
    /// by the time they are pinned and every hop drops an already-queued box.
    #[cfg(not(loom))]
    fn walk_ring_during_collect(requeue_first: bool) {
        let _serial = serialize_hook_tests();
        set_collect_threshold(usize::MAX);
        // Drain any unrelated dirty entries so `candidates` is strictly `[B, A]`.
        collect();

        let a = Gc::new(RingNode { next: GcRwLock::new(None) });
        let b = Gc::new(RingNode { next: GcRwLock::new(None) });
        *a.next.write() = Some(b.clone());
        *b.next.write() = Some(a.clone());

        // Queued ahead of `B`, and still held, so it is scanned first and is
        // never a candidate.
        let lead = requeue_first.then(|| {
            let lead = Gc::new(RingNode { next: GcRwLock::new(None) });
            drop(lead.clone());
            lead
        });
        let first_ring_node = usize::from(requeue_first);

        // Drop `b` so `B` is queued before `A` (`B.strong == 1`, `A.strong == 2`).
        drop(b);

        let (step_tx, step_rx) = mpsc::channel::<WalkStep>();
        let (ack_tx, ack_rx) = mpsc::channel::<()>();

        let mutator = thread::spawn(move || {
            let mut cur = a;
            while let Ok(step) = step_rx.recv() {
                match step {
                    WalkStep::Requeue => {
                        drop(cur.clone());
                        drop(cur.next.read().as_ref().unwrap().clone());
                    }
                    WalkStep::Hop => {
                        let next = cur.next.read().as_ref().unwrap().clone();
                        drop(cur);
                        cur = next;
                    }
                }
                ack_tx.send(()).unwrap();
            }
            cur
        });

        with_hook(
            move |pt| {
                let step = match pt {
                    CollectPoint::AfterDfsNode(0) if requeue_first => WalkStep::Requeue,
                    CollectPoint::AfterDfsNode(n) if n == first_ring_node => {
                        WalkStep::Hop
                    }
                    CollectPoint::BeforeValidate(0 | 1) => WalkStep::Hop,
                    _ => return,
                };
                step_tx.send(step).unwrap();
                ack_rx.recv().unwrap();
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
        drop(lead);
        collect();
    }

    /// (tc-03) Deterministic pin for the drop barrier: a drop that leaves a box
    /// holding `DFS_PIN` must stamp `touched`. Fails with "a reachable lock was
    /// cleared" if the stamp is removed, or if the first-drop (`!DIRTY`) path
    /// of `drop_strong_cyclic` stops checking `DFS_PIN`.
    #[cfg(not(loom))]
    #[test]
    fn drop_barrier_stops_hand_over_hand_walk() {
        walk_ring_during_collect(false);
    }

    /// (tc-18) The same walk over boxes that are `DIRTY` while pinned. Fails
    /// with "a reachable lock was cleared" if the bare decrement of an
    /// already-queued box stops checking `DFS_PIN`.
    #[cfg(not(loom))]
    #[test]
    fn drop_barrier_stops_walk_over_requeued_boxes() {
        walk_ring_during_collect(true);
    }

    /// (tc-19) A box created `ACYCLIC` carries no epoch, so every path that
    /// clears the flag stamps `touched` with the current one.
    #[cfg(not(loom))]
    #[test]
    fn clearing_acyclic_stamps_touched() {
        type Slot = Gc<Option<Gc<RingNode>>>;
        let _serial = serialize_hook_tests();
        let touched = |g: &Slot| g.header().touched.load(Ordering::Relaxed);
        let new = || {
            let g: Slot = Gc::new(None);
            assert!(Gc::is_acyclic(&g));
            assert_eq!(touched(&g), 0);
            g
        };
        let assert_stamped = |g: &Slot, path: &str| {
            assert!(!Gc::is_acyclic(g), "{path} kept ACYCLIC");
            assert_eq!(touched(g), current_epoch(), "{path} did not stamp touched");
        };

        let mut g = new();
        assert!(Gc::get_mut(&mut g).is_some());
        assert_stamped(&g, "get_mut");

        let mut g = new();
        unsafe { Gc::set_acyclic(&mut g, false) };
        assert_stamped(&g, "set_acyclic");

        let mut g = new();
        drop(Gc::get_mut_acyclic(&mut g).expect("a sole handle is unique"));
        assert_stamped(&g, "AcyclicGuard from get_mut_acyclic");

        let mut g = new();
        let shared = g.clone();
        drop(Gc::make_mut_acyclic(&mut g));
        assert!(!Gc::ptr_eq(&g, &shared));
        assert_stamped(&g, "AcyclicGuard from make_mut_acyclic");
    }

    /// A strong count past 32 bits is cloned, dropped and compared in full. With
    /// `2^40 - 1` handles that do not exist added to a self-referential ring, the
    /// low half of its count equals the number of edges the collector finds, so
    /// a collection that compared only that half would clear a live ring.
    #[cfg(not(loom))]
    #[test]
    fn strong_count_past_32_bits_is_used_in_full() {
        const PHANTOM: u64 = (1 << 40) - 1;
        let _serial = serialize_hook_tests();
        set_collect_threshold(usize::MAX);

        let ring = Gc::new(RingNode { next: GcRwLock::new(None) });
        *ring.next.write() = Some(ring.clone());
        ring.header().counts.fetch_add(PHANTOM, Ordering::Relaxed);
        drop(ring.clone());
        assert_eq!(strong_of(ring.header().counts.load(Ordering::Relaxed)), PHANTOM + 2);
        collect();
        assert!(ring.next.read_alive().is_some(), "a live ring was cleared");

        ring.header().counts.fetch_sub(PHANTOM, Ordering::Relaxed);
        drop(ring);
        collect();
    }

    #[cfg(not(loom))]
    struct TwoEdges {
        a: GcRwLock<Option<Gc<TwoEdges>>>,
        b: GcRwLock<Option<Gc<TwoEdges>>>,
    }

    #[cfg(not(loom))]
    unsafe impl Trace for TwoEdges {
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.a.trace(v)?;
            self.b.trace(v)
        }
    }

    /// Tearing down a collected cycle drops handles to boxes that other handles
    /// in the cycle still hold. Those boxes are `DYING`, so the drops must not
    /// queue them for another collection.
    #[cfg(not(loom))]
    #[test]
    fn teardown_of_a_collected_cycle_queues_nothing() {
        let _serial = serialize_hook_tests();
        set_collect_threshold(usize::MAX);
        collect();

        let new = || Gc::new(TwoEdges { a: GcRwLock::new(None), b: GcRwLock::new(None) });
        let (x, y) = (new(), new());
        *x.a.write() = Some(y.clone());
        *x.b.write() = Some(y.clone());
        *y.a.write() = Some(x.clone());
        *y.b.write() = Some(x.clone());
        drop((x, y));
        collect();
        assert_eq!(LOCAL.with(|h| h.shared.buf.lock().dirty.len()), 0);
    }

    /// (tc-11) Steady-state automatic collections at `DEFAULT_COLLECT_THRESHOLD`
    /// must retain scratch, Phase 3, and dirty-buffer capacity without shrinking
    /// and reallocating on every pass, while an outlier spike shrinks back down
    /// once subsequent passes are small.
    #[cfg(not(loom))]
    #[test]
    #[cfg_attr(
        miri,
        ignore = "checks buffer capacities at the default threshold, not memory safety"
    )]
    fn scratch_buffers_reuse_capacity_at_default_threshold_and_shrink_after_spike() {
        let _serial = serialize_hook_tests();
        set_collect_threshold(DEFAULT_COLLECT_THRESHOLD);
        collect();

        let make_self_cycles = |n: usize| {
            for _ in 0..n {
                let node = Gc::new(RingNode { next: GcRwLock::new(None) });
                *node.next.write() = Some(node.clone());
                drop(node);
            }
        };

        // Warm up one default-threshold automatic collection.
        make_self_cycles(DEFAULT_COLLECT_THRESHOLD);
        collect();
        let cap_snapshot = || {
            let g = COLLECTING.lock();
            let s = g.as_ref().unwrap();
            let dirty_cap = LOCAL.with(|h| h.shared.buf.lock().dirty.capacity());
            (
                s.to_collect.capacity(),
                s.index.capacity(),
                s.nodes.capacity(),
                s.edges.capacity(),
                s.candidates.capacity(),
                dirty_cap,
                s.taken_values.capacity(),
            )
        };
        let warm = cap_snapshot();
        assert!(warm.0 >= DEFAULT_COLLECT_THRESHOLD, "to_collect shrank below threshold");
        assert!(warm.2 >= DEFAULT_COLLECT_THRESHOLD, "nodes shrank below threshold");
        assert!(warm.5 >= DEFAULT_COLLECT_THRESHOLD, "dirty shrank below threshold");
        assert!(
            warm.6 >= DEFAULT_COLLECT_THRESHOLD,
            "taken_values shrank below threshold"
        );

        // Second steady-state default-threshold batch: capacities must stay exact
        // (no shrink-then-regrow churn).
        make_self_cycles(DEFAULT_COLLECT_THRESHOLD);
        collect();
        let steady = cap_snapshot();
        assert_eq!(steady, warm, "steady-state collection churned scratch capacities");

        // Large outlier spike grows capacities; a small follow-up pass shrinks them
        // back toward `MIN_SCRATCH_CAP`.
        set_collect_threshold(usize::MAX);
        make_self_cycles(MIN_SCRATCH_CAP * 5);
        collect();
        let spiked = cap_snapshot();
        assert!(spiked.2 >= MIN_SCRATCH_CAP * 5);

        make_self_cycles(64);
        collect();
        let shrunk = cap_snapshot();
        assert!(shrunk.1 < spiked.1, "index failed to shrink after spike");
        assert!(shrunk.2 < spiked.2, "nodes failed to shrink after spike");
        assert!(shrunk.5 < spiked.5, "dirty failed to shrink after spike");
        assert!(shrunk.6 < spiked.6, "taken_values failed to shrink after spike");
        assert!(shrunk.2 >= MIN_SCRATCH_CAP);

        set_collect_threshold(DEFAULT_COLLECT_THRESHOLD);
    }

    #[cfg(not(loom))]
    #[test]
    fn auto_collect_does_not_starve_active_foreign_buffers() {
        let _serial = serialize_hook_tests();
        set_collect_threshold(usize::MAX);
        collect();

        struct CountedCycle {
            next: GcRwLock<Option<Gc<CountedCycle>>>,
            drops: StdArc<AtomicUsize>,
        }
        impl Drop for CountedCycle {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
            }
        }
        unsafe impl Trace for CountedCycle {
            fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
                self.next.trace(v)
            }
        }

        let make_cycle = |drops: &StdArc<AtomicUsize>| {
            let n =
                Gc::new(CountedCycle { next: GcRwLock::new(None), drops: drops.clone() });
            *n.next.write() = Some(n.clone());
        };

        // 1. Steady-trickle foreign thread stamping `last_push_epoch = cur_epoch`
        // before every auto-collection is still drained within `MAX_SKIP_EPOCHS`.
        let b_drops = StdArc::new(AtomicUsize::new(0));
        let a_drops = StdArc::new(AtomicUsize::new(0));
        let (step_tx, step_rx) = mpsc::channel::<usize>();
        let (ack_tx, ack_rx) = mpsc::channel::<()>();

        let worker = {
            let b_drops = b_drops.clone();
            thread::spawn(move || {
                while let Ok(count) = step_rx.recv() {
                    for _ in 0..count {
                        make_cycle(&b_drops);
                    }
                    ack_tx.send(()).unwrap();
                }
            })
        };

        // Rounds 0..MAX_SKIP_EPOCHS advance `COLLECT_EPOCH` while `worker` stamps
        // `last_push_epoch = cur_epoch` before each auto-collect. The active
        // buffer is left alone until round `MAX_SKIP_EPOCHS` (once
        // `cur_epoch - last_drain_epoch >= MAX_SKIP_EPOCHS`), when
        // `drain_local_buffers` must drain `worker`.
        let trickle_round = || {
            step_tx.send(1).unwrap();
            ack_rx.recv().unwrap();
            make_cycle(&a_drops);
            collect_inner(CollectMode::Auto { block: false });
            b_drops.load(Ordering::SeqCst)
        };
        for round in 0..MAX_SKIP_EPOCHS {
            assert_eq!(
                trickle_round(),
                0,
                "round {round}: an active foreign buffer was drained early"
            );
        }
        let drained = (MAX_SKIP_EPOCHS + 1) as usize;
        assert_eq!(
            trickle_round(),
            drained,
            "active trickle foreign buffer was starved past MAX_SKIP_EPOCHS"
        );
        // That drain restarts the count: the buffer is left alone again.
        for round in 1..MAX_SKIP_EPOCHS {
            assert_eq!(
                trickle_round(),
                drained,
                "round {round} after a drain: the buffer was drained again early"
            );
        }

        // 2. Hot foreign thread that fills a threshold batch while `COLLECTING`
        // is busy (so its own `try_lock()` fails) sets `needs_drain` and is
        // drained on the very next auto-collection in the same epoch. The
        // explicit collection first drains `worker`, so `MAX_SKIP_EPOCHS` cannot
        // be what forces that drain.
        collect();
        b_drops.store(0, Ordering::SeqCst);
        set_collect_threshold(8);
        {
            let _busy = COLLECTING.lock();
            step_tx.send(8).unwrap();
            assert!(
                ack_rx.recv_timeout(PATIENCE).is_ok(),
                "worker blocked on its first missed collection"
            );
        }
        collect_inner(CollectMode::Auto { block: false });
        assert_eq!(
            b_drops.load(Ordering::SeqCst),
            8,
            "saturated foreign buffer with needs_drain was not drained"
        );
        // The drain cleared `needs_drain`: the buffer is left alone again.
        assert_eq!(trickle_round(), 8, "needs_drain outlived the drain it asked for");

        // 3. Once `worker` has been idle for a full epoch, the next automatic
        // collection drains it without waiting for `MAX_SKIP_EPOCHS`.
        let idle_round = || {
            make_cycle(&a_drops);
            collect_inner(CollectMode::Auto { block: false });
            b_drops.load(Ordering::SeqCst)
        };
        assert_eq!(idle_round(), 8, "a buffer pushed to last epoch counts as active");
        assert_eq!(idle_round(), 9, "an idle foreign buffer was not drained");

        drop(step_tx);
        worker.join().unwrap();
        set_collect_threshold(DEFAULT_COLLECT_THRESHOLD);
        collect();
    }

    #[cfg(not(loom))]
    #[test]
    fn auto_collect_back_pressure_bounds_and_avoids_convoy() {
        let _serial = serialize_hook_tests();
        set_collect_threshold(usize::MAX);
        collect();

        struct CountedCycle {
            next: GcRwLock<Option<Gc<CountedCycle>>>,
            drops: StdArc<AtomicUsize>,
        }
        impl Drop for CountedCycle {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
            }
        }
        unsafe impl Trace for CountedCycle {
            fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
                self.next.trace(v)
            }
        }

        enum Work {
            Cycles(usize),
            DeadShells(usize),
        }

        let make_cycle = |drops: &StdArc<AtomicUsize>| {
            let n =
                Gc::new(CountedCycle { next: GcRwLock::new(None), drops: drops.clone() });
            *n.next.write() = Some(n.clone());
        };
        let make_dead_shell = |drops: &StdArc<AtomicUsize>| {
            let n =
                Gc::new(CountedCycle { next: GcRwLock::new(None), drops: drops.clone() });
            let extra = n.clone();
            drop(extra);
            drop(n);
        };

        let spawn_worker = |drops: StdArc<AtomicUsize>| {
            let (step_tx, step_rx) = mpsc::channel::<Work>();
            let (ack_tx, ack_rx) = mpsc::channel::<()>();
            let (buf_tx, buf_rx) = mpsc::channel::<StdArc<SharedLocalBuffer>>();
            let handle = thread::spawn(move || {
                buf_tx.send(LOCAL.with(|h| h.shared.clone())).unwrap();
                while let Ok(work) = step_rx.recv() {
                    match work {
                        Work::Cycles(n) => {
                            for _ in 0..n {
                                make_cycle(&drops);
                            }
                        }
                        Work::DeadShells(n) => {
                            for _ in 0..n {
                                make_dead_shell(&drops);
                            }
                        }
                    }
                    ack_tx.send(()).unwrap();
                }
            });
            let shared = buf_rx.recv().unwrap();
            (step_tx, ack_rx, shared, handle)
        };

        let w1_drops = StdArc::new(AtomicUsize::new(0));
        let w2_drops = StdArc::new(AtomicUsize::new(0));
        let (w1_tx, w1_ack, w1_buf, w1) = spawn_worker(w1_drops.clone());
        let (w2_tx, w2_ack, w2_buf, w2) = spawn_worker(w2_drops.clone());

        // 1. First missed auto-collect returns without blocking; second missed
        // batch while dirty >= base blocks on `COLLECTING`. When multiple
        // waiters are blocked, the first one to wake drains all of them and the
        // remaining waiters bail out without running a redundant collection.
        set_collect_threshold(8);
        let epoch_before = COLLECT_EPOCH.load(Ordering::SeqCst);
        {
            let _busy = COLLECTING.lock();
            w1_tx.send(Work::Cycles(8)).unwrap();
            w2_tx.send(Work::Cycles(8)).unwrap();
            assert!(
                w1_ack.recv_timeout(PATIENCE).is_ok(),
                "w1 blocked on its first miss"
            );
            assert!(
                w2_ack.recv_timeout(PATIENCE).is_ok(),
                "w2 blocked on its first miss"
            );
            assert_eq!(w1_buf.buf.lock().missed_collects, 1);
            assert_eq!(w2_buf.buf.lock().missed_collects, 1);

            w1_tx.send(Work::Cycles(8)).unwrap();
            w2_tx.send(Work::Cycles(8)).unwrap();
            let wait_queued = |shared: &StdArc<SharedLocalBuffer>| loop {
                let g = shared.buf.lock();
                if g.dirty.len() == 16 && g.drops == 0 {
                    break;
                }
                drop(g);
                thread::yield_now();
            };
            wait_queued(&w1_buf);
            wait_queued(&w2_buf);
            assert!(w1_ack.try_recv().is_err(), "w1 did not block on second miss");
            assert!(w2_ack.try_recv().is_err(), "w2 did not block on second miss");
        }
        w1_ack.recv().unwrap();
        w2_ack.recv().unwrap();
        assert_eq!(w1_drops.load(Ordering::SeqCst), 16);
        assert_eq!(w2_drops.load(Ordering::SeqCst), 16);
        assert_eq!(
            COLLECT_EPOCH.load(Ordering::SeqCst),
            epoch_before + 1,
            "the first waiter to wake did not collect for both"
        );
        for buf in [&w1_buf, &w2_buf] {
            assert_eq!(
                buf.last_drain_epoch.load(Ordering::SeqCst),
                epoch_before,
                "a waiter whose buffer was already drained collected again"
            );
        }
        assert_eq!(w1_buf.buf.lock().missed_collects, 0);
        assert_eq!(w2_buf.buf.lock().missed_collects, 0);

        // 2. Non-cyclic shared drops compacted by `note_dead_dirty_shell` keep
        // `buf.dirty.len() < base` and never escalate to blocking.
        set_collect_threshold(520);
        w1_drops.store(0, Ordering::SeqCst);
        {
            let _busy = COLLECTING.lock();
            w1_tx.send(Work::DeadShells(520 * 3)).unwrap();
            w1_ack.recv().unwrap();
            assert_eq!(w1_buf.buf.lock().missed_collects, 0);
        }
        assert_eq!(w1_drops.load(Ordering::SeqCst), 520 * 3);

        // 3. Adaptive `AUTO_BUDGET` stays respected during Phase 1: because
        // `AUTO_DROPS` is cleared right after draining (not at the end of Phase
        // 1b), drops below the live-graph budget neither escalate to blocking
        // while `COLLECTING` is held nor get discarded when Phase 1 finishes.
        set_collect_threshold(8);
        let ring: Vec<Gc<CountedCycle>> = (0..40)
            .map(|_| {
                Gc::new(CountedCycle {
                    next: GcRwLock::new(None),
                    drops: w2_drops.clone(),
                })
            })
            .collect();
        for i in 0..ring.len() {
            *ring[i].next.write() = Some(ring[(i + 1) % ring.len()].clone());
        }
        drop(ring[0].clone());
        collect();
        let budget = AUTO_BUDGET.load(Ordering::Relaxed);
        assert!(budget >= 80);

        drop(ring[0].clone());
        AUTO_DROPS.store(budget, Ordering::Relaxed);
        let fired = StdArc::new(AtomicBool::new(false));
        let (tx_hook, fired_hook, buf_hook) =
            (w1_tx.clone(), fired.clone(), w1_buf.clone());
        with_hook(
            move |pt| {
                if pt == CollectPoint::AfterDfsNode(0) {
                    tx_hook.send(Work::Cycles(8 * 3)).unwrap();
                    assert!(
                        w1_ack.recv_timeout(PATIENCE).is_ok(),
                        "w1 blocked while under the budget"
                    );
                    assert_eq!(buf_hook.buf.lock().missed_collects, 0);
                    fired_hook.store(true, Ordering::SeqCst);
                }
            },
            || collect_inner(CollectMode::Auto { block: false }),
        );
        assert!(fired.load(Ordering::SeqCst));
        assert_eq!(AUTO_DROPS.load(Ordering::Relaxed), 24);

        // 4. A collection that falls due on the collecting thread while it holds
        // `COLLECTING` neither runs nor counts as a missed collection.
        let own_buf = LOCAL.with(|h| h.shared.clone());
        drop(ring[0].clone());
        let fired = StdArc::new(AtomicBool::new(false));
        let (fired_hook, drops_hook) = (fired.clone(), w2_drops.clone());
        with_hook(
            move |pt| {
                if pt == CollectPoint::AfterDfsNode(0) {
                    let due = AUTO_BUDGET.load(Ordering::Relaxed).next_multiple_of(8);
                    for _ in 0..due {
                        make_cycle(&drops_hook);
                    }
                    fired_hook.store(true, Ordering::SeqCst);
                }
            },
            || collect_inner(CollectMode::Auto { block: false }),
        );
        assert!(fired.load(Ordering::SeqCst));
        assert_eq!(own_buf.buf.lock().missed_collects, 0);
        drop(ring);

        drop(w1_tx);
        drop(w2_tx);
        w1.join().unwrap();
        w2.join().unwrap();
        set_collect_threshold(DEFAULT_COLLECT_THRESHOLD);
        collect();
    }

    #[cfg(loom)]
    struct OnceNode {
        next: GcOnceLock<Gc<OnceNode>>,
    }

    #[cfg(loom)]
    unsafe impl Trace for OnceNode {
        fn trace(&self, v: &mut Visitor<'_>) -> TraceResult {
            self.next.trace(v)
        }
    }

    /// The walk of `walk_ring_during_collect` under loom's weak-memory model, with
    /// the schedule fixed (no preemptions) and each side kept from learning the
    /// other's state except through the `Gc` headers: the cycle is linked
    /// through `GcOnceLock` (read with no lock), and the collector's "go" and the
    /// walker's "done" each cross a `Relaxed` atomic and a relay thread that
    /// turns it into a blocking wake-up (loom makes a thread that spins on an
    /// atomic see fresh values). The walker's read of `COLLECT_EPOCH` in
    /// `drop_strong_cyclic` may then return the previous epoch, and the
    /// collector's loads of `counts` and `touched` may return stale values,
    /// unless the orderings on `counts` rule that out.
    #[cfg(loom)]
    fn loom_walk_ring_during_collect(requeue_first: bool) {
        use loom::{
            sync::{
                Arc, Notify,
                atomic::{
                    AtomicUsize,
                    Ordering::{Acquire, Relaxed, Release},
                },
            },
            thread,
        };
        const DONE: usize = usize::MAX;
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(0);
        builder.check(move || {
            let a = Gc::new(OnceNode { next: GcOnceLock::new() });
            let b = Gc::new(OnceNode { next: GcOnceLock::new() });
            assert!(a.next.set(b.clone()).is_ok());
            assert!(b.next.set(a.clone()).is_ok());
            let lead = requeue_first.then(|| {
                let lead = Gc::new(OnceNode { next: GcOnceLock::new() });
                drop(lead.clone());
                lead
            });
            let first_ring_node = usize::from(requeue_first);
            drop(b);

            let go = Arc::new(AtomicUsize::new(0));
            let cmd = Arc::new(AtomicUsize::new(0));
            let ack = Arc::new(AtomicUsize::new(0));
            let wake = Arc::new(Notify::new());
            let done = Arc::new(AtomicUsize::new(0));
            let wake_collector = Arc::new(Notify::new());

            let relay = thread::spawn({
                let (go, cmd, wake) = (go.clone(), cmd.clone(), wake.clone());
                move || {
                    let mut seen = 0;
                    while seen != DONE {
                        let g = go.load(Relaxed);
                        if g == seen {
                            thread::yield_now();
                            continue;
                        }
                        seen = g;
                        cmd.store(g, Release);
                        wake.notify();
                    }
                }
            });
            let relay_done = thread::spawn({
                let (ack, done, wake_collector) =
                    (ack.clone(), done.clone(), wake_collector.clone());
                move || {
                    let mut seen = 0;
                    while seen != DONE {
                        let g = ack.load(Relaxed);
                        if g == seen {
                            thread::yield_now();
                            continue;
                        }
                        seen = g;
                        done.store(g, Release);
                        wake_collector.notify();
                    }
                }
            });
            let walker = thread::spawn({
                let (cmd, ack, wake) = (cmd.clone(), ack.clone(), wake.clone());
                move || {
                    let mut cur = a;
                    let mut last = 0;
                    loop {
                        wake.wait();
                        let c = cmd.load(Acquire);
                        if c == DONE {
                            ack.store(DONE, Relaxed);
                            break;
                        }
                        if c == last {
                            continue;
                        }
                        last = c;
                        let peer = cur.next.get().expect("a reachable cell was cleared");
                        if requeue_first && c == 1 {
                            drop(cur.clone());
                            drop(peer.clone());
                        } else {
                            let next = peer.clone();
                            drop(cur);
                            cur = next;
                        }
                        ack.store(c, Relaxed);
                    }
                    cur
                }
            });

            let mut released = 0;
            with_hook(
                {
                    let (go, done, wake_collector) =
                        (go.clone(), done.clone(), wake_collector.clone());
                    move |pt| {
                        let step = match pt {
                            CollectPoint::AfterDfsNode(n) => n <= first_ring_node,
                            CollectPoint::BeforeValidate(n) => n <= 1,
                        };
                        if !step {
                            return;
                        }
                        released += 1;
                        go.store(released, Relaxed);
                        loop {
                            wake_collector.wait();
                            if done.load(Acquire) >= released {
                                break;
                            }
                        }
                    }
                },
                collect,
            );
            go.store(DONE, Relaxed);
            relay.join().unwrap();
            let live = walker.join().unwrap();
            relay_done.join().unwrap();
            let peer = live.next.get().expect("a reachable cell was cleared").clone();
            assert!(peer.next.get().is_some(), "peer's reachable cell was cleared");
            drop(peer);
            drop(live);
            drop(lead);
            collect();
        });
    }

    /// (tc-03, tc-14) Fails with "a reachable cell was cleared" if the
    /// `DFS_PIN` CAS of `drop_strong_cyclic` is weakened to `Release`, if the
    /// `touched` stamp is removed, if `pin_for_dfs` stops releasing, if either
    /// the `in_drop` release or the validation load of `counts` is weakened to
    /// `Relaxed`, or if the first-drop (`!DIRTY`) CAS of `drop_strong_cyclic`
    /// stops checking `DFS_PIN` or is weakened to `Relaxed`.
    /// Run with `RUSTFLAGS="--cfg loom" cargo test --release --lib`.
    #[cfg(loom)]
    #[test]
    fn loom_drop_barrier_hand_over_hand_walk() {
        loom_walk_ring_during_collect(false);
    }

    /// (tc-18) The same walk over boxes that are `DIRTY` while pinned. Fails
    /// with "a reachable cell was cleared" if the bare decrement of an
    /// already-queued box stops checking `DFS_PIN` or is weakened to `Relaxed`.
    #[cfg(loom)]
    #[test]
    fn loom_drop_barrier_walk_over_requeued_boxes() {
        loom_walk_ring_during_collect(true);
    }

    /// (tc-14) Cross-thread pass-the-baton variant of the drop-barrier Loom model:
    /// `cloner` clones the peer (`Relaxed` RMW) and hands the old handle to
    /// `dropper`, which never clones any node. Verifies that `drop_strong_cyclic`'s
    /// `AcqRel` CAS synchronizes directly with `pin_for_dfs`'s RMW release sequence
    /// on the dropped node's `counts` (with no `SeqCst` fences anywhere in the
    /// collector or `GcOnceLock`). Fails with "a reachable cell was cleared" if
    /// `drop_strong_cyclic`'s CAS is weakened from `AcqRel` to `Release`.
    #[cfg(loom)]
    #[test]
    fn loom_drop_barrier_cross_thread_handoff() {
        use loom::{
            sync::{
                Arc, Mutex, Notify,
                atomic::{
                    AtomicUsize,
                    Ordering::{Acquire, Relaxed, Release},
                },
            },
            thread,
        };
        const DONE: usize = usize::MAX;
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(0);
        builder.check(|| {
            let a = Gc::new(OnceNode { next: GcOnceLock::new() });
            let b = Gc::new(OnceNode { next: GcOnceLock::new() });
            assert!(a.next.set(b.clone()).is_ok());
            assert!(b.next.set(a.clone()).is_ok());
            drop(b);

            let go = Arc::new(AtomicUsize::new(0));
            let cmd = Arc::new(AtomicUsize::new(0));
            let ack = Arc::new(AtomicUsize::new(0));
            let wake_cloner = Arc::new(Notify::new());
            let wake_dropper = Arc::new(Notify::new());
            let handoff: Arc<Mutex<Option<(usize, Option<Gc<OnceNode>>)>>> =
                Arc::new(Mutex::new(None));

            let relay = thread::spawn({
                let (go, cmd, wake_cloner) =
                    (go.clone(), cmd.clone(), wake_cloner.clone());
                move || {
                    let mut seen = 0;
                    while seen != DONE {
                        let g = go.load(Relaxed);
                        if g == seen {
                            thread::yield_now();
                            continue;
                        }
                        seen = g;
                        cmd.store(g, Release);
                        wake_cloner.notify();
                    }
                }
            });
            let cloner = thread::spawn({
                let (cmd, wake_cloner, wake_dropper, handoff) = (
                    cmd.clone(),
                    wake_cloner.clone(),
                    wake_dropper.clone(),
                    handoff.clone(),
                );
                move || {
                    let mut cur = a;
                    let mut last = 0;
                    loop {
                        wake_cloner.wait();
                        let c = cmd.load(Acquire);
                        if c == DONE {
                            *handoff.lock().unwrap() = Some((DONE, None));
                            wake_dropper.notify();
                            break;
                        }
                        if c == last {
                            continue;
                        }
                        last = c;
                        let next =
                            cur.next.get().expect("a reachable cell was cleared").clone();
                        let old = mem::replace(&mut cur, next);
                        *handoff.lock().unwrap() = Some((c, Some(old)));
                        wake_dropper.notify();
                    }
                    cur
                }
            });
            let dropper = thread::spawn({
                let (ack, wake_dropper, handoff) =
                    (ack.clone(), wake_dropper.clone(), handoff.clone());
                move || loop {
                    wake_dropper.wait();
                    let Some((c, item)) = handoff.lock().unwrap().take() else {
                        continue;
                    };
                    if c == DONE {
                        break;
                    }
                    drop(item);
                    ack.store(c, Release);
                }
            });

            let mut released = 0;
            with_hook(
                {
                    let (go, ack) = (go.clone(), ack.clone());
                    move |pt| match pt {
                        CollectPoint::AfterDfsNode(0)
                        | CollectPoint::BeforeValidate(0)
                        | CollectPoint::BeforeValidate(1) => {
                            released += 1;
                            go.store(released, Relaxed);
                            while ack.load(Acquire) < released {
                                thread::yield_now();
                            }
                        }
                        _ => {}
                    }
                },
                collect,
            );
            go.store(DONE, Relaxed);
            relay.join().unwrap();
            let live = cloner.join().unwrap();
            dropper.join().unwrap();
            let peer = live.next.get().expect("a reachable cell was cleared").clone();
            assert!(peer.next.get().is_some(), "peer's reachable cell was cleared");
            drop(peer);
            drop(live);
            collect();
        });
    }
}
