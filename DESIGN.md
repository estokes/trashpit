# `trashpit` Design Specification

A lightweight, thread-safe cycle-collecting reference-counted pointer crate (`Gc<T>`, `WeakGc<T>`, `ThinGc<H, T>`, `WeakThinGc<H, T>`) with cooperative interior mutability (`GcMutex<T>`, `GcRwLock<T>`, `GcOnceLock<T>`).

Designed as a clean drop-in foundation for:
1. **`graphix-types`** (`Type`, `TVar`, `TCell`, `FnType` — replacing compile-epoch arenas)
2. **`immutable-chunkmap`** (additive `gc` feature beside `Arc` + `pool` recycling)
3. **`netidx-value`** (`ValArray`, `ValError`, `Abstract`, `Map` — preserving 16-byte `Value`)

---

## 1. Compatibility Requirements

### 1.1 `immutable-chunkmap` (`2.1.8`)

Only two files touch `Arc`/`Weak`: `src/avl.rs` and `src/chunk.rs`. Exact surface used:

| Item | Usage in `immutable-chunkmap` | `trashpit` equivalent |
|---|---|---|
| `Arc::new(v)` | `avl.rs:114, 1163`, `chunk.rs:123, 221` | `Gc::new(v)` |
| `Arc::clone(&a)` | `avl.rs:152, 159` | `Gc::clone(&a)` |
| `Arc::get_mut(&mut a)` | `avl.rs:139, 178-184, 1134`, `chunk.rs:127-148, 190-632` | `Gc::get_mut(&mut a)` |
| `Arc::make_mut(&mut a)` | `avl.rs:191`, `chunk.rs:211` | `Gc::make_mut(&mut a)` |
| `Arc::as_ptr(&a)` | `avl.rs:198, 1836` | `Gc::as_ptr(&a)` |
| `Arc::strong_count(&a)` | `avl.rs:864, 1842` | `Gc::strong_count(&a)` |
| `Arc::weak_count(&a)` | `avl.rs:871` | `Gc::weak_count(&a)` |
| `Arc::downgrade(&a)` | `avl.rs:173` | `Gc::downgrade(&a)` |
| `Weak::upgrade(&w)` | `avl.rs:221, 225` | `WeakGc::upgrade(&w)` |

Four subtle `immutable-chunkmap` requirements:

1. **Cargo additive-feature rule**: `map::Map<K: Ord + Clone, V: Clone, const SIZE: usize>` has no `Trace + Send + Sync + 'static` bounds. Adding `#[cfg(feature = "gc")]` should add `immutable_chunkmap::gc::{map, set}` beside `map`/`set` (reusing `avl.rs`/`chunk.rs` via an internal pointer alias) so enabling `gc` never breaks non-`Trace` `Map` callers in the same workspace.
2. **Miri / Stacked Borrows provenance on `Gc::as_ptr`**: `Node::make_mut_ptr` (`avl.rs:196-199`) casts `Arc::as_ptr(self.arc()) as *mut _` after `make_mut()`. `Gc::as_ptr` must project directly from `NonNull<GcBox<T>>` (full allocation provenance), never via `&*this`.
3. **`pool` recycling + `Gc::get_mut`**: `Drop` for `Node`/`Chunk` under `feature = "pool"` calls `get_mut` to recycle unique allocations into `poolshark`. `Gc::get_mut` first removes the box's entry if it is among the newest 64 in the current thread's dirty buffer (`weak: 2 -> 1`), so clone, drop, recycle succeeds for cyclic values, and conservatively clears `ACYCLIC` before returning `&mut T`. An older entry, or one a collection on any thread has taken, makes it return `None` until that entry is collected.
4. **`no_std`**: `immutable-chunkmap`'s `gc` feature may require `std` (like its `pool` and `rayon` features).

### 1.2 `netidx-value` & `graphix-types`

- **`ThinGc<H, T>`** (matching `triomphe::ThinArc<H, T>`): single 8-byte `NonNull` pointer with `HeaderSlice<H, [T]>` inline after the 16-byte `GcHeader`. Preserves `size_of::<Value>() == 16` for `ValArray` (`ThinGc<(), Value>`), and lets `Type::Set`/`Tuple`/`Variant`/`Abstract` use thin 8-byte pointers.
- **`Abstract`**: `AbstractInner` lives in `Gc<AbstractInner>`, with `AbstractVtable` taking a single concrete `fn(&Abstract, &mut Visitor<'_>) -> TraceResult` (enabled by `Visitor<'_>` being non-generic).

---

## 2. Public API Surface

```rust
pub unsafe trait Trace {
    const MAY_CYCLE: bool = true;
    fn is_acyclic(&self) -> bool { !Self::MAY_CYCLE }
    fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult;
}

pub struct Gc<T: Trace + 'static>; // `Gc::new` bounds `T: Send + Sync`
pub struct WeakGc<T: Trace + 'static>;
pub struct AcyclicGuard<'a>;       // unwind-safe exclusive guard for acyclic COW mutation
pub struct ThinGc<H: Trace + 'static, T: Trace + 'static>; // constructors bound `H: Send + Sync, T: Send + Sync`
pub struct WeakThinGc<H: Trace + 'static, T: Trace + 'static>;

// Dynamic `ACYCLIC` maintenance on `Gc<T>` (and `is_acyclic`/`set_acyclic`/`refresh_acyclic` on `ThinGc`):
//   Gc::is_acyclic(&g) -> bool
//   unsafe Gc::set_acyclic(&mut g, acyclic: bool)
//   Gc::refresh_acyclic(&mut g)
//   Gc::get_mut_acyclic(&mut g) -> Option<(&mut T, AcyclicGuard<'_>)>
//   Gc::make_mut_acyclic(&mut g) -> (&mut T, AcyclicGuard<'_>)
//   unsafe AcyclicGuard::keep_acyclic(self)

pub struct GcMutex<T: Trace>; // 24 B for 8-byte payloads (`Option<Gc<U>>`); `MAY_CYCLE = T::MAY_CYCLE`
pub struct GcRwLock<T: Trace>; // 24 B for 8-byte payloads (`Option<Gc<U>>`); `MAY_CYCLE = T::MAY_CYCLE`
pub struct GcOnceLock<T: Trace>; // 16 B for 8-byte payloads (`Gc<U>`); `MAY_CYCLE = T::MAY_CYCLE`

pub fn collect();
pub fn set_collect_threshold(drops: usize);
```

<!-- XCR claude for gemini: [doc-drift/low] Section 2 lists none of `Gc::set_acyclic`, `Gc::refresh_acyclic`, `Gc::get_mut_acyclic`, `Gc::make_mut_acyclic` or `AcyclicGuard`, and no section states the rules they rest on: the dynamic `ACYCLIC` bit changes only while the box is uniquely held (strong 1, weak 1, no pin), under a plain `Release` store; it is frozen while the box is shared; a wrong `true` leaks a cycle but is memory-safe. immutable-chunkmap's `gc` mode is built on these. (tc-16) -->
<!-- 2026-12-08 gemini: Listed the dynamic ACYCLIC API in Section 2 and documented the exclusive-ownership, Release-store, freeze-while-shared, and leak-vs-memory-safety rules in the new 'Dynamic ACYCLIC Rules' subsection. -->

### Dynamic `ACYCLIC` Rules
- `ACYCLIC` is frozen for as long as a box is shared (more than one strong handle, any `WeakGc`, dirty-buffer pin, or collector pin).
- It may only change while the box is exclusively owned (`strong == 1, weak == 1, !DIRTY, !DFS_PIN, !VALUE_DROPPED, !DYING, in_drop == 0`, established by `try_claim_unique`'s `Acquire` load after clearing any local dirty pin), written via a plain `Release` store (`counts.store(..., Release)`). Because no other thread can access the box during exclusive ownership, the `Release` store cannot lose concurrent count updates and starts a valid release sequence for subsequent RMWs.
- `Gc::get_mut` and `Gc::make_mut` conservatively clear `ACYCLIC` before returning `&mut T`. `Gc::get_mut_acyclic` and `Gc::make_mut_acyclic` instead return `(&mut T, AcyclicGuard<'_>)`, borrowing `this` exclusively for `'a` so the caller cannot clone, downgrade, or drop `this` while mutating; dropping the guard (normally or on panic unwind) clears `ACYCLIC`, while `unsafe AcyclicGuard::keep_acyclic(self)` disarms the guard with zero writes to `counts`.
- Setting `ACYCLIC = false` conservatively is always safe (it merely uses the collector's slow drop path). Falsely asserting `ACYCLIC = true` (via `set_acyclic` or `keep_acyclic`) on a box that can reach a cooperative lock will leak cycles through that box, but remains memory-safe (no UB). `immutable-chunkmap`'s `gc` mode builds its zero-write acyclic COW path on these primitives.

### Enforced `Trace` Discipline
- **`#[derive(Trace)]`** (`trashpit-derive`, enabled by default via the `derive` feature): generates `MAY_CYCLE`, `is_acyclic`, and `trace` from all non-ignored fields, rejecting unions and any non-`Trace` field. Detects direct self-recursion automatically (`MAY_CYCLE = true` to avoid `E0391`); supports `#[trace(ignore)]` on fields/variants, `#[trace(cyclic)]` / `#[trace(acyclic)]`, `#[trace(bound = "...")]`, and `#[trace(crate = ...)]`.
- Implemented for: `Gc`, `ThinGc`, `WeakGc`, `WeakThinGc`, `GcMutex`, `GcRwLock`, `GcOnceLock`, owned containers (`Box`, `Vec`, `Option`, `Result`, tuples, arrays, `HashMap`, `BTreeMap`, `AHashMap`, `AHashSet`, optional `SmallVec`/`ArrayVec`), and acyclic leaves (`bool`, integers, floats, `char`, `String`, optional `ArcStr`/`CompactString`/`Bytes`, `PhantomData`, etc., all with `MAY_CYCLE = false`).
- Explicitly **NOT** implemented for uncooperative interior mutability (`std::sync::{Mutex, RwLock, OnceLock}`, `parking_lot::{Mutex, RwLock}`, `Cell`, `RefCell`) or uncooperative shared pointers (`std::sync::Arc`, `triomphe::Arc`, `std::rc::Rc`).
- No `Gc::new_cyclic`: every cycle in safe Rust must pass through at least one cooperative lock.

---

## 3. Memory Layout & Bit Packing

### 3.1 `GcHeader` (16 bytes, 8-byte aligned)

```rust
#[repr(C)]
struct GcHeader {
    counts: AtomicU64,
    touched: AtomicU64,
}
```

Bit layout of `counts: AtomicU64`:

| Bits | Width | Field | Meaning |
|---|---|---|---|
| `0..30` | 30 | `strong` | Live `Gc`/`ThinGc` count (max ~1.07B; abort at `2^29` = 536,870,912) |
| `30..54` | 24 | `weak` | Weak count: `1` collective strong ref + user `WeakGc` + dirty buffers + collector pins (max ~16.7M; abort at `2^23` = 8,388,608) |
| `54..59` | 5 | `in_drop` | Threads actively inside slow-path `Drop` on this box (max 31; yields if saturated) |
| `59` | 1 | `DIRTY` | `1` when queued in a thread-local dirty buffer or `GLOBAL_QUEUE` with 1 `WEAK_ONE` pin |
| `60` | 1 | `DFS_PIN` | Set strictly while `COLLECTING` lock is held; delays `drop_in_place(&mut value)` during DFS |
| `61` | 1 | `VALUE_DROPPED` | Set once when `drop_in_place(&mut value)` is claimed |
| `62` | 1 | `DYING` | Set by collector during tentative/committed teardown; blocks `WeakGc::upgrade` |
| `63` | 1 | `ACYCLIC` | Static (`!T::MAY_CYCLE`) or dynamic (`value.is_acyclic()`); enables pure-`Arc` fast path |

### 3.2 `ThinGcBox` Layout

`HeaderSlice<H, T: ?Sized>` is `#[repr(C)]` (`pub header: H`, private `length: usize` with `len()`, `pub slice: T`), wrapped inside `#[repr(C)] struct ThinGcBox<H, T: ?Sized> { gc: GcHeader, data: HeaderSlice<H, T> }`. Allocation layout computes `HeaderSlice<H, [T]>` first (`pad_to_align`) and extends `Layout::new::<GcHeader>()` with it so nested alignment padding for high-alignment `H` or `T` matches Rust's `#[repr(C)]` layout identically. `ThinGc` stores the raw base pointer `NonNull<u8>` (full allocation provenance).

### 3.3 Cooperative Lock Layout

- `GcMutex<T>` and `GcRwLock<T>` (24 B for 8-byte payloads) wrap `Mutex<MaybeUninit<T>>` / `RwLock<MaybeUninit<T>>` alongside `write_epoch: AtomicU64`, using bit 63 (`CLEARED_BIT`) of `write_epoch` to record cleared state without wrapping `T` in `Option<T>`.
- `GcOnceLock<T>` (16 B for 8-byte payloads, identical to `std::sync::OnceLock`) stores `state: AtomicU8` (1 B), `init_lock: Mutex<()>` (1 B), and `value: UnsafeCell<MaybeUninit<T>>`. Because a write-once cell is monotonic (`EMPTY -> SET` only), it needs no `write_epoch`.

---

## 4. Concurrency & Soundness Protocol

All collector/mutator synchronization uses pure C++20 release-acquire ordering (no `SeqCst` fences anywhere in the crate).

- **`Deref`**: plain pointer load (0 atomics, 0 writes).
- **`Clone`**: single `counts.fetch_add(STRONG_ONE, Relaxed)` (identical to `triomphe::Arc::clone`).
- **`Drop` fast path (`!T::MAY_CYCLE` or `ACYCLIC`)**: single `counts.fetch_sub(STRONG_ONE, Release)`; if `strong == 1 && weak == 1`, `counts.load(Acquire)` + drop & dealloc immediately (with RAII unwind guards so a panicking `Drop` still deallocates/releases weak).
- **`Drop` slow path (`T::MAY_CYCLE && !ACYCLIC`)**:
  - `strong == 1`: CAS `strong: 1 -> 0`; if `!DFS_PIN`, claim `VALUE_DROPPED` and drop `value` immediately (guarded by RAII teardown), release collective `weak`, and compact dead dirty shells in O(1) amortized time.
  - `strong > 1`: CAS `cur -> (cur - STRONG_ONE + WEAK_ONE + IN_DROP_ONE) | DIRTY` (`AcqRel` — because every write to `counts` is an atomic RMW, or a `Release` store by a unique owner that has just loaded it with `Acquire` and so cannot follow a pin the collector still holds, this synchronizes directly with `pin_for_dfs`'s `AcqRel` CAS release sequence so the subsequent `COLLECT_EPOCH.load(Relaxed)` sees the new epoch), then `touched.fetch_max(COLLECT_EPOCH.load(Relaxed), Release)`. If `DIRTY` was already `1`, release `IN_DROP_ONE + WEAK_ONE` in a single atomic `fetch_sub` (skipping TLS entirely). Otherwise release `IN_DROP_ONE` and push into the thread's registered `LocalBuffer` (registered via `Weak` in `ALL_BUFFERS`, falling back to `GLOBAL_QUEUE` during thread teardown). Automatic collection uses an adaptive budget (`max(threshold, survivor_work)`) and `COLLECTING.try_lock()` without waiting on foreign Phase 3 teardowns.
- **Cooperative lock write barrier**: when `T::MAY_CYCLE` is `true`, `Drop` for `GcMutexGuard` / `GcRwLockWriteGuard` executes `write_epoch.fetch_max(COLLECT_EPOCH.load(Relaxed), Release)` **before** dropping the inner `parking_lot` guard (no fence needed because the collector acquires the same lock). When `!T::MAY_CYCLE`, cooperative locks skip locking in `trace` and skip stamping `write_epoch`. `GcOnceLock` is monotonic (`EMPTY -> SET` only) and needs no `write_epoch` barrier at all.
- **`WeakGc::upgrade`**: fast-path CAS when `strong > 0 && !DYING` (no separate `touched` stamp needed; any subsequent drop fires `drop_strong_cyclic`'s barrier). On `DYING`, acquires `COLLECTING.lock()` and re-reads `counts`: if `DYING || strong == 0`, returns `None` (permanently dead); otherwise retries (tentative `DYING` was rolled back).
- **`collect()`** (serialized by `COLLECTING: Mutex<Option<Scratch>>`, reusing all scratch and Phase-3 buffers with proportional shrinking above `MIN_SCRATCH_CAP = 2 * DEFAULT_COLLECT_THRESHOLD`; panicking `Trace::trace` aborts while `COLLECTING` is held):
  1. Drain registered `LocalBuffer`s (`ALL_BUFFERS`, pruning dead threads) and `GLOBAL_QUEUE` (explicit `collect()` drains every live thread's buffer; automatic collection drains the current thread's buffer plus any other thread's buffer idle for at least one full epoch, avoiding cross-thread stealing from active mutators); clear `DIRTY` before advancing `COLLECT_EPOCH = e`.
  2. Iterative BFS over flat CSR storage (`Vec<NodeInfo>` + `Vec<u32>` edges, O(1) Rust stack) setting `DFS_PIN` on live nodes (`AcqRel` CAS), recording `observed_strong`, `internal`, and child edges. Lock contention or `touched >= e` or `write_epoch >= e` marks `Reachable` + `interfered`.
  3. Propagate `Reachable` from roots (`internal < observed_strong`); let `S` be remaining unreachable nodes.
  4. **Post-DFS validation**:
     - Tentative `DYING`: for each `u ∈ S`, CAS `strong == observed_strong && in_drop == 0 && !VALUE_DROPPED && touched < e` -> set `DYING`.
     - Re-trace each surviving `u ∈ S` with `Validate` (using `try_lock` on `GcMutex`, `try_write` on `GcRwLock` so leaked read guards roll back cleanly, and `init_lock.try_lock` on `GcOnceLock`, including nested boxed locks), and re-check `touched < e && in_drop == 0 && strong == observed_strong`.
     - Propagate any newly `Reachable` nodes and clear `DYING` on rolled-back nodes.
     - Surviving `S` is proven 100% static throughout DFS with zero external refs and permanently blocked `WeakGc::upgrade`.
  5. **Phase 1 (holding `COLLECTING`)**: re-trace surviving `S` with `Clear` (moving values out of top-level cooperative locks into `taken_values: Vec<Box<dyn Any>>` recycled from `Scratch`, setting `CLEARED_BIT` / `ONCE_CLEARED` unconditionally). Clear `DFS_PIN` on every visited node (moving any `strong == 0 && !VALUE_DROPPED` reachable node to `deferred_value_drops` by flipping `DFS_PIN -> VALUE_DROPPED`) and re-queue `interfered` live nodes. Register this batch's Phase 3 generation in `PHASE3_STATE` (and for explicit non-reentrant `collect()`, snapshot `wait_before = next_gen`).
  6. **Phase 2**: drop `COLLECTING`.
  7. **Phase 3 (outside `COLLECTING`)**: guarded by RAII unwind guards ensuring strict order (`taken_values` -> `deferred_value_drops` -> `weak_releases` -> `Phase3Guard` unregister + `PHASE3_CV.notify_all()`), then recycling the cleared Phase-3 `Vec` capacities back to `Scratch` (`try_lock`, with `taken_values` wrapped in an always-empty `Send` holder). Explicit non-reentrant `collect()` then awaits only in-flight generations `< wait_before` (starvation-free); automatic collection never waits on foreign Phase 3. Because automatic collection runs synchronously on the dropping thread, `Drop` reachable from `Gc` must not acquire locks held across `Gc::drop` or `collect()`.
