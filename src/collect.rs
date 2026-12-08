//! Iterative static-subgraph-validated cycle collector.

use crate::{
    header::{
        ACYCLIC, DFS_PIN, DYING, GcHeader, VALUE_DROPPED, in_drop_of, release_weak,
        strong_of,
    },
    sync::{AtomicU64, AtomicUsize, Condvar, Mutex, Ordering, fence},
    trace::TraceResult,
};
#[cfg(not(loom))]
use ahash::AHashMap;
#[cfg(not(loom))]
use std::cell::RefCell;
use std::{any::Any, cell::Cell, mem, ptr::NonNull};

#[cfg(not(loom))]
type QueueMap = AHashMap<BoxId, &'static BoxVTable>;

#[cfg(loom)]
#[derive(Default)]
struct QueueMap(Vec<(BoxId, &'static BoxVTable)>);

#[cfg(loom)]
impl QueueMap {
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn insert(
        &mut self,
        id: BoxId,
        vtable: &'static BoxVTable,
    ) -> Option<&'static BoxVTable> {
        for (k, v) in &mut self.0 {
            if *k == id {
                return Some(mem::replace(v, vtable));
            }
        }
        self.0.push((id, vtable));
        None
    }

    fn remove(&mut self, id: &BoxId) -> Option<&'static BoxVTable> {
        let idx = self.0.iter().position(|(k, _)| k == id)?;
        Some(self.0.remove(idx).1)
    }

    fn into_iter(self) -> std::vec::IntoIter<(BoxId, &'static BoxVTable)> {
        self.0.into_iter()
    }
}

#[cfg(not(loom))]
type RefGraph = AHashMap<BoxId, NodeInfo>;

#[cfg(loom)]
#[derive(Default)]
struct RefGraph(Vec<(BoxId, NodeInfo)>);

#[cfg(loom)]
impl RefGraph {
    fn reserve(&mut self, additional: usize) {
        self.0.reserve(additional);
    }

    fn contains_key(&self, id: &BoxId) -> bool {
        self.0.iter().any(|(k, _)| k == id)
    }

    fn insert(&mut self, id: BoxId, val: NodeInfo) -> Option<NodeInfo> {
        for (k, v) in &mut self.0 {
            if *k == id {
                return Some(mem::replace(v, val));
            }
        }
        self.0.push((id, val));
        None
    }

    fn get_mut(&mut self, id: &BoxId) -> Option<&mut NodeInfo> {
        self.0.iter_mut().find(|(k, _)| k == id).map(|(_, v)| v)
    }

    fn iter(&self) -> impl Iterator<Item = (&BoxId, &NodeInfo)> {
        self.0.iter().map(|(k, v)| (k, v))
    }

    fn iter_mut(&mut self) -> impl Iterator<Item = (&BoxId, &mut NodeInfo)> {
        self.0.iter_mut().map(|(k, v)| (&*k, v))
    }

    fn into_iter(self) -> std::vec::IntoIter<(BoxId, NodeInfo)> {
        self.0.into_iter()
    }
}

#[cfg(loom)]
impl std::ops::Index<&BoxId> for RefGraph {
    type Output = NodeInfo;

    fn index(&self, id: &BoxId) -> &NodeInfo {
        &self.0.iter().find(|(k, _)| k == id).unwrap().1
    }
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
const DEFAULT_COLLECT_THRESHOLD: usize = 16_384;

#[cfg(loom)]
const DEFAULT_COLLECT_THRESHOLD: usize = usize::MAX;

#[cfg(not(loom))]
static COLLECT_EPOCH: AtomicU64 = AtomicU64::new(1);

#[cfg(not(loom))]
static COLLECT_THRESHOLD: AtomicUsize = AtomicUsize::new(DEFAULT_COLLECT_THRESHOLD);

#[cfg(not(loom))]
static COLLECTING: Mutex<()> = Mutex::new(());

#[cfg(not(loom))]
static GLOBAL_QUEUE: Mutex<Option<QueueMap>> = Mutex::new(None);

#[cfg(not(loom))]
static PHASE3_ACTIVE: Mutex<usize> = Mutex::new(0);

#[cfg(not(loom))]
static PHASE3_CV: Condvar = Condvar::new();

#[cfg(loom)]
loom::lazy_static! {
    static ref COLLECT_EPOCH: AtomicU64 = AtomicU64::new(1);
    static ref COLLECT_THRESHOLD: AtomicUsize = AtomicUsize::new(DEFAULT_COLLECT_THRESHOLD);
    static ref COLLECTING: Mutex<()> = Mutex::new(());
    static ref GLOBAL_QUEUE: Mutex<Option<QueueMap>> = Mutex::new(None);
    static ref PHASE3_ACTIVE: Mutex<usize> = Mutex::new(0);
    static ref PHASE3_CV: Condvar = Condvar::new();
}

#[cfg(not(loom))]
struct LocalBuffer {
    dirty: QueueMap,
    drops: usize,
}

#[cfg(not(loom))]
impl LocalBuffer {
    fn new() -> Self {
        Self { dirty: QueueMap::default(), drops: 0 }
    }
}

#[cfg(not(loom))]
impl Drop for LocalBuffer {
    fn drop(&mut self) {
        if !self.dirty.is_empty() {
            let drained = mem::take(&mut self.dirty);
            deliver_map_to_global(drained);
        }
    }
}

#[cfg(not(loom))]
std::thread_local! {
    static LOCAL: RefCell<LocalBuffer> = RefCell::new(LocalBuffer::new());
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

/// Set the per-thread slow-path drop count that triggers automatic collection.
/// Pass `usize::MAX` to disable automatic collection (only explicit [`collect`] runs).
pub fn set_collect_threshold(drops: usize) {
    COLLECT_THRESHOLD.store(drops, Ordering::Relaxed);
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
fn deliver_map_to_global(entries: QueueMap) {
    if entries.is_empty() {
        return;
    }
    let mut dupes = Vec::new();
    {
        let mut guard = GLOBAL_QUEUE.lock();
        let map = guard.get_or_insert_with(QueueMap::default);
        for (id, vtable) in entries {
            if map.insert(id, vtable).is_some() {
                dupes.push((id, vtable));
            }
        }
    }
    for (id, vtable) in dupes {
        unsafe { release_weak(id.0, vtable) };
    }
}

fn deliver_local_to_global() {
    #[cfg(not(loom))]
    {
        let drained = LOCAL
            .try_with(|cell| {
                let mut buf = cell.borrow_mut();
                buf.drops = 0;
                if buf.dirty.is_empty() { None } else { Some(mem::take(&mut buf.dirty)) }
            })
            .ok()
            .flatten();
        if let Some(map) = drained {
            deliver_map_to_global(map);
        }
    }
}

/// Record `ptr` in the current thread's dirty buffer (or the global queue during
/// thread teardown). Returns `true` if the caller's `WEAK_ONE` was transferred into
/// the buffer, or `false` if `ptr` was already buffered (caller must release its
/// `WEAK_ONE`).
pub(crate) fn mark_dirty_with_weak(
    ptr: NonNull<GcHeader>,
    vtable: &'static BoxVTable,
) -> bool {
    let id = BoxId(ptr);
    #[cfg(not(loom))]
    {
        if let Ok(inserted) = LOCAL.try_with(|cell| {
            let mut buf = cell.borrow_mut();
            buf.drops = buf.drops.saturating_add(1);
            buf.dirty.insert(id, vtable).is_none()
        }) {
            return inserted;
        }
    }
    let mut guard = GLOBAL_QUEUE.lock();
    guard.get_or_insert_with(QueueMap::default).insert(id, vtable).is_none()
}

/// If `id` sits in the current thread's local dirty buffer, remove it and drop its
/// weak pin. Used by `Gc::get_mut` and final strong drops so thread-local recycling
/// and teardown don't wait on a collection.
pub(crate) fn mark_clean_local(id: BoxId) {
    #[cfg(not(loom))]
    let removed =
        LOCAL.try_with(|cell| cell.borrow_mut().dirty.remove(&id)).ok().flatten();
    #[cfg(loom)]
    let removed = GLOBAL_QUEUE.lock().as_mut().and_then(|q| q.remove(&id));
    if let Some(vtable) = removed {
        unsafe { release_weak(id.0, vtable) };
    }
}

/// Flush local candidates and trigger a collection when the per-thread slow-path
/// drop threshold is reached.
pub(crate) fn mark_dirty_and_maybe_collect() {
    #[cfg(not(loom))]
    {
        let threshold = COLLECT_THRESHOLD.load(Ordering::Relaxed);
        if threshold == usize::MAX {
            return;
        }
        let should_collect = LOCAL
            .try_with(|cell| {
                let buf = cell.borrow();
                buf.drops >= threshold || buf.dirty.len() >= threshold
            })
            .unwrap_or(false);
        if should_collect {
            collect();
        }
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
        ref_graph: &'a mut RefGraph,
        worklist: &'a mut Vec<BoxId>,
        children: &'a mut Vec<BoxId>,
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
        let VisitorState::Dfs { ref_graph, worklist, children, .. } = &mut self.0 else {
            return;
        };
        let header = unsafe { child.as_ref() };
        if (header.counts.load(Ordering::Relaxed) & ACYCLIC) != 0 {
            return;
        }
        let cid = BoxId(child);
        children.push(cid);
        if let Some(info) = ref_graph.get_mut(&cid) {
            info.internal += 1;
        } else {
            header.clone_weak();
            ref_graph.insert(
                cid,
                NodeInfo {
                    vtable,
                    scanned: false,
                    pinned: false,
                    dying: false,
                    observed_strong: 0,
                    internal: 1,
                    children: Vec::new(),
                    reachable: false,
                },
            );
            worklist.push(cid);
        }
    }
}

// ---------------------------------------------------------------------------
// Collector
// ---------------------------------------------------------------------------

struct NodeInfo {
    vtable: &'static BoxVTable,
    scanned: bool,
    pinned: bool,
    dying: bool,
    observed_strong: u64,
    internal: u64,
    children: Vec<BoxId>,
    reachable: bool,
}

/// Run a cycle collection pass over candidates dropped on this thread and any
/// candidates already delivered to the global queue.
pub fn collect() {
    deliver_local_to_global();

    let mut ref_graph: RefGraph = RefGraph::default();
    let mut extra_weaks: Vec<(BoxId, &'static BoxVTable)> = Vec::new();
    let mut taken_values: Vec<Box<dyn Any>> = Vec::new();
    let mut deferred_value_drops: Vec<(NonNull<GcHeader>, &'static BoxVTable)> =
        Vec::new();

    let mut has_phase3 = false;
    {
        let _collecting_guard = COLLECTING.lock();

        let to_collect = {
            let mut guard = GLOBAL_QUEUE.lock();
            guard.as_mut().map(mem::take).unwrap_or_default()
        };
        if !to_collect.is_empty() {
            let epoch = COLLECT_EPOCH.fetch_add(1, Ordering::Relaxed) + 1;
            fence(Ordering::SeqCst);

            let mut worklist: Vec<BoxId> = Vec::with_capacity(to_collect.len());
            ref_graph.reserve(to_collect.len());

            for (id, vtable) in to_collect.into_iter() {
                if ref_graph.contains_key(&id) {
                    extra_weaks.push((id, vtable));
                    continue;
                }
                ref_graph.insert(
                    id,
                    NodeInfo {
                        vtable,
                        scanned: false,
                        pinned: false,
                        dying: false,
                        observed_strong: 0,
                        internal: 0,
                        children: Vec::new(),
                        reachable: false,
                    },
                );
                worklist.push(id);
            }

            // Iterative DFS: never recurses across `Gc` edges and never holds two
            // user locks across a `Gc` boundary.
            let mut cur_children: Vec<BoxId> = Vec::new();
            while let Some(id) = worklist.pop() {
                let vtable = {
                    let info = ref_graph.get_mut(&id).unwrap();
                    if info.scanned {
                        continue;
                    }
                    info.scanned = true;
                    info.vtable
                };

                let header = unsafe { id.0.as_ref() };
                let pinned_strong = pin_for_dfs(header);
                let Some(observed_strong) = pinned_strong else {
                    ref_graph.get_mut(&id).unwrap().reachable = true;
                    continue;
                };

                let already_touched = header.touched.load(Ordering::Acquire) >= epoch;
                {
                    let info = ref_graph.get_mut(&id).unwrap();
                    info.pinned = true;
                    info.observed_strong = observed_strong;
                    if already_touched {
                        info.reachable = true;
                        continue;
                    }
                }

                cur_children.clear();
                let trace_res = {
                    let mut visitor = Visitor(VisitorState::Dfs {
                        epoch,
                        ref_graph: &mut ref_graph,
                        worklist: &mut worklist,
                        children: &mut cur_children,
                    });
                    unsafe { (vtable.trace)(id.0, &mut visitor) }
                };

                let touched_during = header.touched.load(Ordering::Acquire) >= epoch;
                let info = ref_graph.get_mut(&id).unwrap();
                info.children = mem::take(&mut cur_children);
                if trace_res.is_err() || touched_during {
                    info.reachable = true;
                }
            }

            // Initial reachability propagation from external roots (`internal < observed_strong`).
            let mut reach_work: Vec<BoxId> = Vec::new();
            for (&id, info) in ref_graph.iter_mut() {
                if info.reachable || info.internal < info.observed_strong {
                    info.reachable = true;
                    reach_work.push(id);
                }
            }
            propagate_reachable(&mut ref_graph, &mut reach_work);

            // Candidate unreachable set S.
            let candidates: Vec<BoxId> = ref_graph
                .iter()
                .filter_map(|(&id, info)| (!info.reachable).then_some(id))
                .collect();

            if !candidates.is_empty() {
                fence(Ordering::SeqCst);

                // Step A: tentatively set DYING on every u in S whose counts and
                // touched epoch are unchanged.
                for &id in &candidates {
                    let info = ref_graph.get_mut(&id).unwrap();
                    let header = unsafe { id.0.as_ref() };
                    if try_set_dying(header, info.observed_strong, epoch) {
                        info.dying = true;
                    } else {
                        info.reachable = true;
                        reach_work.push(id);
                    }
                }

                // Step B: validate cooperative locks (including nested boxed locks under
                // parent read guards) and re-check counts/touched after DYING is set.
                for &id in &candidates {
                    let (vtable, observed) = {
                        let info = &ref_graph[&id];
                        if info.reachable {
                            continue;
                        }
                        (info.vtable, info.observed_strong)
                    };
                    let mut validator = Visitor(VisitorState::Validate { epoch });
                    let lock_ok = unsafe { (vtable.trace)(id.0, &mut validator) }.is_ok();
                    let header = unsafe { id.0.as_ref() };
                    let cur = header.counts.load(Ordering::Acquire);
                    let still_static = lock_ok
                        && strong_of(cur) == observed
                        && in_drop_of(cur) == 0
                        && (cur & VALUE_DROPPED) == 0
                        && header.touched.load(Ordering::Acquire) < epoch;
                    if !still_static {
                        let info = ref_graph.get_mut(&id).unwrap();
                        info.reachable = true;
                        reach_work.push(id);
                    }
                }

                // Step C: propagate any nodes marked reachable during validation and
                // roll back tentative DYING on them BEFORE releasing COLLECTING.
                propagate_reachable(&mut ref_graph, &mut reach_work);
                for &id in &candidates {
                    let info = ref_graph.get_mut(&id).unwrap();
                    if info.reachable && info.dying {
                        unsafe { id.0.as_ref() }
                            .counts
                            .fetch_and(!DYING, Ordering::Release);
                        info.dying = false;
                    }
                }

                // Phase 1a: break every remaining dead cycle by taking the Option<T>
                // out of every top-level cooperative lock in surviving S.
                for &id in &candidates {
                    let info = &ref_graph[&id];
                    if !info.reachable {
                        let mut clearer =
                            Visitor(VisitorState::Clear { taken: &mut taken_values });
                        let _ = unsafe { (info.vtable.trace)(id.0, &mut clearer) };
                    }
                }
            }

            // Phase 1b: unpin DFS_PIN on every pinned node before dropping COLLECTING.
            for (&id, info) in ref_graph.iter() {
                if info.pinned {
                    let header = unsafe { id.0.as_ref() };
                    if unpin_after_dfs(header) {
                        deferred_value_drops.push((id.0, info.vtable));
                    }
                }
            }

            // Register our Phase 3 teardown BEFORE releasing `COLLECTING` so another
            // caller whose cycles we just drained waits for their drops to complete.
            if !taken_values.is_empty() || !deferred_value_drops.is_empty() {
                *PHASE3_ACTIVE.lock() += 1;
                has_phase3 = true;
            }
        }

        // Phase 2: `_collecting_guard` drops here!
    }

    // Phase 3: drop taken lock values, deferred value drops, and weak pins OUTSIDE
    // `COLLECTING` so cascading drops or custom `Drop` impls can never deadlock.
    let was_in_phase3 = IN_PHASE3.try_with(|f| f.get()).unwrap_or(false);
    if has_phase3 {
        struct Phase3Guard {
            prev: bool,
        }
        impl Drop for Phase3Guard {
            fn drop(&mut self) {
                let _ = IN_PHASE3.try_with(|f| f.set(self.prev));
                let mut active = PHASE3_ACTIVE.lock();
                *active -= 1;
                if *active == 0 {
                    PHASE3_CV.notify_all();
                }
            }
        }
        let _ = IN_PHASE3.try_with(|f| f.set(true));
        let _phase3_guard = Phase3Guard { prev: was_in_phase3 };

        drop(taken_values);
        for (ptr, vtable) in deferred_value_drops {
            unsafe { (vtable.drop_value)(ptr) };
        }
    }
    for (id, info) in ref_graph.into_iter() {
        unsafe { release_weak(id.0, info.vtable) };
    }
    for (id, vtable) in extra_weaks {
        unsafe { release_weak(id.0, vtable) };
    }

    // Wait for any concurrent collector's Phase 3 drops to finish unless this is a
    // re-entrant `collect()` invoked from inside a `Drop` during Phase 3.
    if !was_in_phase3 {
        PHASE3_CV.wait_while(&PHASE3_ACTIVE, |active| *active > 0);
    }
}

fn propagate_reachable(ref_graph: &mut RefGraph, reach_work: &mut Vec<BoxId>) {
    while let Some(id) = reach_work.pop() {
        let children = mem::take(&mut ref_graph.get_mut(&id).unwrap().children);
        for &cid in &children {
            if let Some(cinfo) = ref_graph.get_mut(&cid)
                && !cinfo.reachable
            {
                cinfo.reachable = true;
                reach_work.push(cid);
            }
        }
        ref_graph.get_mut(&id).unwrap().children = children;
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
