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
3. **`pool` recycling + `Gc::get_mut`**: `Drop` for `Node`/`Chunk` under `feature = "pool"` calls `get_mut` to recycle unique allocations into `poolshark`. `Gc::get_mut` pops the entry from the current thread's local dirty buffer first (`weak: 2 -> 1`) so recycling succeeds even for cyclic values, and conservatively clears `ACYCLIC` before returning `&mut T`.
4. **`no_std`**: `immutable-chunkmap`'s `gc` feature may require `std` (like its `pool` and `rayon` features).

### 1.2 `netidx-value` & `graphix-types`

- **`ThinGc<H, T>`** (matching `triomphe::ThinArc<H, T>`): single 8-byte `NonNull` pointer with `HeaderSlice<H, [T]>` inline after the 16-byte `GcHeader`. Preserves `size_of::<Value>() == 16` for `ValArray` (`ThinGc<(), Value>`), and lets `Type::Set`/`Tuple`/`Variant`/`Abstract` use thin 8-byte pointers.
- **`Abstract`**: `AbstractInner` lives in `Gc<AbstractInner>`, with `AbstractVtable` taking a single concrete `fn(&Abstract, &mut Visitor<'_>) -> Result<(), ()>` (enabled by `Visitor<'_>` being non-generic).

---

<!-- CR gemini for gemini: [doc-drift/low] `DESIGN.md` has drifted from the implementation in several places: `Gc`/`WeakGc` do not support `?Sized` and bound `Send + Sync` on `Gc::new` rather than the struct; Section 1.2 cites `Result<(), ()>` instead of `TraceResult`; Section 4 lists `Vec<Box<dyn Send>>` instead of `Vec<Box<dyn Any>>`, `fence(Acquire)` instead of `counts.load(Acquire)` in acyclic teardown, and omits `PHASE3_ACTIVE`/`PHASE3_CV` synchronization (see (tp-04)). Sync `DESIGN.md` with the code. (tp-17) -->
<!-- 2026-12-08 claude: Also stale: the §3.1 bit table (strong is 27 bits and aborts at 2^26, weak is 27..49, in_drop 49..59, DIRTY is bit 59), and §4 step 1 does not say that other threads' buffers are not drained (tp-19). -->
## 2. Public API Surface

```rust
pub unsafe trait Trace {
    const MAY_CYCLE: bool = true;
    fn is_acyclic(&self) -> bool { !Self::MAY_CYCLE }
    fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult;
}

pub struct Gc<T: Trace + Send + Sync + ?Sized + 'static>;
pub struct WeakGc<T: Trace + Send + Sync + ?Sized + 'static>;
pub struct ThinGc<H: Trace + Send + Sync + 'static, T: Trace + Send + Sync + 'static>;
pub struct WeakThinGc<H: Trace + Send + Sync + 'static, T: Trace + Send + Sync + 'static>;

pub struct GcMutex<T: Trace + Send + 'static>;
pub struct GcRwLock<T: Trace + Send + Sync + 'static>;
pub struct GcOnceLock<T: Trace + Send + Sync + 'static>;

pub fn collect();
pub fn set_collect_threshold(drops: usize);
```

### Enforced `Trace` Discipline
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
| `0..28` | 28 | `strong` | Live `Gc`/`ThinGc` count (max 268M; abort at 134M) |
| `28..50` | 22 | `weak` | Weak count: `1` collective strong ref + `WeakGc` + dirty buffers + `ref_graph` (max 4M; abort at 2M) |
| `50..60` | 10 | `in_drop` | Threads actively inside slow-path `Drop` on this box (max 1023) |
| `60` | 1 | `DFS_PIN` | Set strictly while `COLLECTING` lock is held; delays `drop_in_place(&mut value)` during DFS |
| `61` | 1 | `VALUE_DROPPED` | Set once when `drop_in_place(&mut value)` is claimed |
| `62` | 1 | `DYING` | Set by collector during tentative/committed teardown; blocks `WeakGc::upgrade` |
| `63` | 1 | `ACYCLIC` | Static (`!T::MAY_CYCLE`) or dynamic (`value.is_acyclic()`); enables pure-`Arc` fast path |

### 3.2 `ThinGcBox` Layout

`HeaderSlice<H, T: ?Sized>` is `#[repr(C)]` (`header: H`, `length: usize`, `slice: T`), wrapped inside `#[repr(C)] struct ThinGcBox<H, T: ?Sized> { gc: GcHeader, data: HeaderSlice<H, T> }`. Allocation layout computes `HeaderSlice<H, [T]>` first (`pad_to_align`) and extends `Layout::new::<GcHeader>()` with it so nested alignment padding for high-alignment `H` or `T` matches Rust's `#[repr(C)]` layout identically. `ThinGc` stores the raw base pointer `NonNull<u8>` (full allocation provenance).

---

## 4. Concurrency & Soundness Protocol

- **`Deref`**: plain pointer load (0 atomics, 0 writes).
- **`Clone`**: single `counts.fetch_add(STRONG_ONE, Relaxed)` (identical to `triomphe::Arc::clone`).
- **`Drop` fast path (`!T::MAY_CYCLE` or `ACYCLIC`)**: single `counts.fetch_sub(STRONG_ONE, Release)`; if `strong == 1 && weak == 1 && !DFS_PIN`, `fence(Acquire)` + drop & dealloc immediately (1 atomic total).
- **`Drop` slow path (`T::MAY_CYCLE && !ACYCLIC`)**:
  - `strong == 1`: CAS `strong: 1 -> 0`; if `!DFS_PIN`, claim `VALUE_DROPPED` and drop `value` immediately (dirty buffers never retain dead payloads), remove from local dirty buffer if present, release collective `weak`, dealloc if `weak == 0`.
  - `strong > 1`: CAS `cur -> cur - STRONG_ONE + WEAK_ONE + IN_DROP_ONE` (`Release`), `fence(SeqCst)`, `touched.fetch_max(COLLECT_EPOCH.load(Relaxed), Release)` (monotonic `fetch_max`), insert into thread-local dirty buffer via `try_with` (falling back to global queue on thread exit), release `IN_DROP_ONE` (and `WEAK_ONE` if already buffered).
- **Cooperative lock write barrier**: `Drop` for `GcMutexGuard` / `GcRwLockWriteGuard` executes `fence(SeqCst)` + `write_epoch.fetch_max(COLLECT_EPOCH.load(Relaxed), Release)` **before** dropping the inner `parking_lot` guard.
- **`WeakGc::upgrade`**: fast-path CAS when `strong > 0 && !DYING` (+ `fence(SeqCst)` + `touched.fetch_max` if cyclic). On `DYING`, acquires `COLLECTING.lock()` and re-reads `counts`: if `DYING || strong == 0`, returns `None` (permanently dead); otherwise retries (tentative `DYING` was rolled back).
- **`collect()`** (serialized by `COLLECTING.lock()`):
  1. Drain local buffer + global queue; advance `COLLECT_EPOCH = e`, `fence(SeqCst)`.
  2. Iterative DFS (heap worklist, O(1) Rust stack) setting `DFS_PIN` on live nodes, recording `observed_strong`, `internal`, and child edges. `try_read()` failure or `touched >= e` or `write_epoch >= e` marks `Reachable`.
  3. Propagate `Reachable` from roots (`internal < observed_strong`); let `S` be remaining `Unknown` nodes.
  4. **Post-DFS validation (`fence(SeqCst)`)**:
     - Tentative `DYING`: for each `u ∈ S`, CAS `strong == observed_strong && in_drop == 0 && !VALUE_DROPPED && touched < e` -> set `DYING`.
     - Re-trace each surviving `u ∈ S` with `ValidateVisitor` (checking `try_read()` and `write_epoch < e` on all locks, including nested boxed locks while holding parent read guards), and re-check `touched < e && in_drop == 0 && strong == observed_strong`.
     - Propagate any newly `Reachable` nodes and clear `DYING` on rolled-back nodes.
     - Surviving `S` is proven 100% static throughout DFS with zero external refs and permanently blocked `WeakGc::upgrade`.
  5. **Phase 1 (holding `COLLECTING`)**: re-trace surviving `S` with `ClearVisitor` (`Option::take()` on top-level cooperative locks into `taken_values: Vec<Box<dyn Send>>`, without descending into taken values). Clear `DFS_PIN` on every node in `ref_graph` (moving any `strong == 0 && !VALUE_DROPPED` reachable node to `deferred_value_drops` by flipping `DFS_PIN -> VALUE_DROPPED`).
  6. **Phase 2**: drop `COLLECTING.lock()`.
  7. **Phase 3 (outside `COLLECTING`)**: drop `taken_values`, run `deferred_value_drops`, and release `ref_graph` weak pins (normal `Gc::drop` cascades `S` to 0 and deallocates cleanly with zero re-entrant deadlock).
