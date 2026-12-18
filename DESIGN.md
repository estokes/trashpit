# `trashpit` Design Specification

A lightweight, thread-safe cycle-collecting reference-counted pointer crate (`Gc<T>`, `ThinGc<H, T>`, `GcSlice<T>` — a cycle-collecting replacement for `triomphe::Arc` / `triomphe::ThinArc`) with cooperative interior mutability (`GcMutex<T>`, `GcRwLock<T>`, `GcOnceLock<T>`).

Designed as a clean drop-in foundation for:
1. **`graphix-types`** (`Type`, `TVar`, `TCell`, `FnType` — replacing compile-epoch arenas)
2. **`immutable-chunkmap`** (additive `gc` feature beside `Arc` + `pool` recycling)
3. **`netidx-value`** (`ValArray`, `ValError`, `Abstract`, `Map` — preserving 16-byte `Value`)

---

## 1. Why `trashpit` Is Different

Most Rust GC crates try to be drop-in collectors over arbitrary Rust interior mutability (`std::sync::Mutex`, `RefCell`, atomics) or recreate a managed-language tracing GC in Rust. Both approaches hit fundamental friction with Rust's ownership model:

- **Arena / branded tracing GCs** (e.g. `gc-arena`) require threading mutation/rooting tokens and invariant lifetimes through every function signature, cannot store handles freely in ordinary structs or across threads, and stop mutators at safepoints.
- **Root-tracking tracing GCs** (e.g. `rust-gc`, `boa_gc`, `shredder`) maintain external root counts or global handle tables. Every handle creation, clone, drop, or interior mutation has to synchronize with the root set; many are `!Send` (single-threaded), and most require a separate `Finalize` trait instead of ordinary Rust `Drop` because a dying object's destructor might dereference a peer that the collector has already freed.
- **Concurrent reference-counting cycle collectors over arbitrary locks** (e.g. `dumpster::sync`, concurrent Bacon-Rajan) cannot tell when a mutator rewrites an edge inside a user lock and cannot safely break a cycle at a lock boundary. Because the lock does not cooperate with the collector, they must synchronize handle operations or collection against arbitrary concurrent mutations, cannot statically or dynamically distinguish acyclic subgraphs from cyclic ones (paying collector overhead on drops that cannot cycle), and must restrict or replace ordinary `Drop` when tearing down cycles directly.

`trashpit` takes a different premise: **every cycle in safe Rust must pass through interior mutability, so `trashpit` requires all interior mutability over `Gc`/`ThinGc` *inside `Trace` types* to live in its own cooperative locks (`GcMutex`, `GcRwLock`, `GcOnceLock`).** `Trace` is intentionally *not* implemented for `std::sync::{Mutex, RwLock, OnceLock}`, `parking_lot::{Mutex, RwLock}`, `Cell`, `RefCell`, `Arc`, or `Rc`, and there is no `Gc::new_cyclic`. (Holding a `Gc<T>` inside a `std::sync::Mutex` *outside* the GC graph is completely fine — it simply acts as an external root.)

That one constraint unlocks both higher performance and stronger safety guarantees across the entire design:

### 1.1 Static and dynamic acyclicity fast paths (`Arc` speed for acyclic data)
Because every safe cycle must contain at least one cooperative lock:
- **Compile-time elimination (`Trace::MAY_CYCLE`)**: if a type cannot transitively reach a `GcMutex`, `GcRwLock`, or `GcOnceLock`, it *cannot* participate in a cycle in safe Rust. `#[derive(Trace)]` computes `const MAY_CYCLE: bool` from a type's fields; when `false`, `Gc::drop` and `ThinGc::drop` constant-fold to plain atomic reference counting with zero dirty-buffer writes, zero barriers, and zero collector involvement.
- **Runtime elimination (`ACYCLIC` header bit)**: even for cyclic-capable sum types or persistent containers (`MAY_CYCLE == true`, such as a dynamic language `Value`, an AST/type enum, or `immutable-chunkmap`'s `gc::map::Map`), instances that currently reach no locks are marked `ACYCLIC = true` in bit 63 of `counts` and take the exact same lock-free `Arc` fast path on `Clone` and `Drop`. Copy-on-write containers can even mutate uniquely owned acyclic nodes with zero header writes via `Gc::{get,make}_mut_acyclic` and `AcyclicGuard<'a>`.

### 1.2 Zero-overhead `Deref`, `Arc`-speed `Clone`, and no `SeqCst` fences
Even on cyclic graphs (`MAY_CYCLE == true && !ACYCLIC`):
- **`Deref`** is a plain pointer dereference: **0 atomics, 0 locks, 0 read barriers**.
- **`Clone`** is a single `Relaxed` `fetch_add(STRONG_ONE)` — identical to `triomphe::Arc::clone`.
- There is no global root table, no handle registration, and no `SeqCst` fence anywhere in the crate (every synchronization edge is pure release-acquire).

### 1.3 Memory-safe cycle breaking with ordinary Rust `Drop` (no `Finalize`)
Other GCs have to forbid or restrict `Drop` on cyclic types because freeing one node of a cycle leaves dangling pointers in its peers' destructors. Because every cycle in `trashpit` passes through at least one cooperative lock:
- Once a cyclic subgraph `S` is proven unreachable, the collector **never** deallocates a `GcBox` directly out from under live references. Instead, it marks `S`'s cooperative locks cleared (`CLEARED_BIT` / `ONCE_CLEARED`), moves their payloads out, releases the collector lock, and drops those payloads normally.
- Standard reference counting then tears down every allocation in `S` in valid Rust drop order, running ordinary `Drop` implementations with zero dangling pointers and zero double-frees.
- If a custom `Drop` on a dying cycle tries to access a peer's already-cleared lock, `GcMutex`/`GcRwLock`/`GcOnceLock` detect the cleared bit deterministically: `lock`/`read`/`write` panic cleanly, and `lock_alive`/`read_alive`/`write_alive` return `None`. Even a malicious `Drop` that tries to resurrect a handle cannot cause UB.

### 1.4 Provably race-free concurrent collection without stop-the-world pauses
Because edge mutations only happen under a cooperative lock's write guard:
- **Zero-extra-lock write barrier**: `GcMutexGuard::drop` and `GcRwLockWriteGuard::drop` stamp `write_epoch` *before* releasing the inner lock. Because the collector inspects the lock under `try_lock`/`try_read`/`try_write`, the lock itself provides the happens-before edge with no extra fence. `GcOnceLock` is monotonic (`EMPTY -> SET` only) and needs no write barrier at all.
- **Hand-over-hand walk defense**: a mutator walking a cycle read-only without writing any lock still drops its previous handle (`strong: 2 -> 1`). A drop that leaves a box the collector has pinned (`DFS_PIN`) fires `drop_strong_cyclic`'s `touched` stamp on the header (`AcqRel` CAS synchronized with `pin_for_dfs`). A drop that leaves a box not yet pinned needs no stamp: `pin_for_dfs` counts it when it reaches the box.
- **Two-pass static-subgraph validation (`DFS` -> `Validate`)**: the collector never blocks mutators and never takes a blocking lock on any user lock (only `try_lock`/`try_read`/`try_write`, never holding two user locks across a `Gc` edge). If a mutator touches any node or lock in a candidate subgraph — or even leaks a `GcRwLockReadGuard` — validation sees the change or contention and leaves that subgraph alive for a later pass. Because there are no user weak references to resurrect an unreachable subgraph, surviving candidates are permanently unreachable and marked `DYING` monotonically right before clearing.
- **Iterative, stack-safe collection**: DFS and validation run over flat CSR `Vec`s (`NodeInfo` + `edges`) rather than recursing on the Rust call stack, so arbitrarily deep cyclic rings collect in O(1) stack space.

### 1.5 Compile-time enforcement and compact layout
- **`#[derive(Trace)]` enforces the contract at compile time**: putting an uncooperative lock or shared pointer (`std::sync::Mutex`, `parking_lot::RwLock`, `RefCell`, `Arc`, `Rc`) inside a `Trace` type (i.e. inside a `Gc`/`ThinGc`) is a compile error rather than a silent leak or race. Fields that hold non-cyclic external state (such as a `std::sync::Mutex<Stats>` or `Arc<Config>`) can explicitly opt out with `#[trace(ignore)]` — safe even if misused (an ignored `Gc` field can at worst leak a cycle through it, never cause UB). Outside a `Gc`, storing a `Gc<T>` inside a `std::sync::Mutex` or `Arc` is safe — it is just an external root (with the usual caveat not to hold a lock across a `Gc::drop` if a reachable `Drop` might acquire that lock).
- **Pointer-sized handles with niche optimization**: `Gc<T>`, `ThinGc<H, T>`, `GcSlice<T>`, and their `Option<_>` wrappers are all 8 bytes (matching `triomphe::Arc` and `ThinArc`), with a 48-bit strong count and internal collector pins packed into a 16-byte `GcHeader`. `GcOnceLock<T>` is 16 bytes (same as `std::sync::OnceLock`), and `GcMutex<T>` / `GcRwLock<T>` are 24 bytes for 8-byte payloads (`MaybeUninit<T>` + `CLEARED_BIT` avoids `Option<T>` discriminant bloat).

### 1.6 Comparison with other Rust GC approaches

| Property | Arena / branded GC (`gc-arena`) | Root-tracking tracing GC (`rust-gc`, `shredder`) | Concurrent RC over arbitrary locks (`dumpster::sync`) | **`trashpit`** |
|---|---|---|---|---|
| `Gc<T>` size | 1 word (tied to arena lifetime) | 1–2 words | 1–2 words | **1 word (8 B, niche-optimized)** |
| `Deref` cost | Plain load (requires token) | Plain load or barrier | Plain load | **Plain load (0 atomics)** |
| `Clone` cost | Cheap copy (within arena) | Root-count / table update | Atomic + collector sync | **Single `Relaxed` `fetch_add` (`Arc` speed)** |
| Acyclic `Drop` cost | Deferred until GC cycle | Root-count update + GC | Collector slow path | **`Arc::drop` fast path (static & dynamic)** |
| Multi-threaded (`Send + Sync`) | Single-threaded arena | Usually `!Send` (or global lock) | Yes | **Yes (concurrent, lock-free mutators)** |
| Stop-the-world pauses | Yes (safepoints) | Yes | No | **No** |
| Ordinary Rust `Drop` | No (`Finalize` / restricted) | No (`Finalize`) | Restricted (cyclic teardown) | **Yes (cycles broken cleanly at locks)** |
| Arbitrary `Mutex`/`RefCell` | Allowed (within arena) | Custom `GcCell` / `GcMutex` | Allowed | **No — cooperative `GcMutex`/`GcRwLock`/`GcOnceLock` only** |

The tradeoff is explicit and intentional: you must use `GcMutex`, `GcRwLock`, or `GcOnceLock` for mutable cyclic edges instead of `std::sync::Mutex` or `RefCell`. In exchange, you get `Arc`-sized handles, `Arc`-speed `Deref`/`Clone`/acyclic-`Drop`, ordinary Rust `Drop`, concurrent non-STW collection, and compile-time enforcement of the tracing invariant.

---

## 2. Compatibility Requirements

### 2.1 `immutable-chunkmap` (`2.1.8`)

Only two files touch `Arc`/`Weak`: `src/avl.rs` and `src/chunk.rs`. Exact surface used:

| Item | Usage in `immutable-chunkmap` | `trashpit` equivalent |
|---|---|---|
| `Arc::new(v)` | `avl.rs:114, 1163`, `chunk.rs:123, 221` | `Gc::new(v)` |
| `Arc::clone(&a)` | `avl.rs:152, 159` | `Gc::clone(&a)` |
| `Arc::get_mut(&mut a)` | `avl.rs:139, 178-184, 1134`, `chunk.rs:127-148, 190-632` | `Gc::get_mut(&mut a)` |
| `Arc::make_mut(&mut a)` | `avl.rs:191`, `chunk.rs:211` | `Gc::make_mut(&mut a)` |
| `Arc::as_ptr(&a)` | `avl.rs:198, 1836` | `Gc::as_ptr(&a)` |
| `Arc::strong_count(&a)` | `avl.rs:864, 1842` | `Gc::strong_count(&a)` |

Weak references (`WeakChunkMapRef`/`WeakChunkSetRef`) remain available on `Arc` and `Rc` modes only; `gc` mode omits weak references (matching `triomphe::Arc`).

Four subtle `immutable-chunkmap` requirements:

1. **Cargo additive-feature rule**: `map::Map<K: Ord + Clone, V: Clone, const SIZE: usize>` has no `Trace + Send + Sync + 'static` bounds. Adding `#[cfg(feature = "gc")]` adds `immutable_chunkmap::gc::{map, set}` beside `map`/`set` (reusing `avl.rs`/`chunk.rs` via an internal pointer trait) so enabling `gc` never breaks non-`Trace` `Map` callers in the same workspace.
2. **Miri / Stacked Borrows provenance on `Gc::as_ptr`**: `Node::make_mut_ptr` (`avl.rs:196-199`) casts `Arc::as_ptr(self.arc()) as *mut _` after `make_mut()`. `Gc::as_ptr` must project directly from `NonNull<GcBox<T>>` (full allocation provenance), never via `&*this`.
3. **`pool` recycling + `Gc::get_mut`**: `Drop` for `Node`/`Chunk` under `feature = "pool"` calls `get_mut` to recycle unique allocations into `poolshark`. `Gc::get_mut` first removes the box's entry if it is among the newest 64 in the current thread's dirty buffer (`pin: 2 -> 1`), so clone, drop, recycle succeeds for cyclic values, and conservatively clears `ACYCLIC` before returning `&mut T`. An older entry, or one a collection on any thread has taken, makes it return `None` until that entry is collected.
4. **`no_std`**: `immutable-chunkmap`'s `gc` feature may require `std` (like its `pool` and `rayon` features).

### 2.2 `netidx-value` & `graphix-types`

- **`ThinGc<H, T>`** (matching `triomphe::ThinArc<H, T>`): single 8-byte `NonNull` pointer with `HeaderSlice<H, [T]>` inline after the 16-byte `GcHeader`. Preserves `size_of::<Value>() == 16` for `ValArray` (`ThinGc<(), Value>`), and lets `Type::Set`/`Tuple`/`Variant`/`Abstract` use thin 8-byte pointers.
- **`Abstract`**: `AbstractInner` lives in `Gc<AbstractInner>`, with `AbstractVtable` taking a single concrete `fn(&Abstract, &mut Visitor<'_>) -> TraceResult` (enabled by `Visitor<'_>` being non-generic).

---

## 3. Public API Surface

```rust
pub unsafe trait Trace {
    const MAY_CYCLE: bool = true;
    fn is_acyclic(&self) -> bool { !Self::MAY_CYCLE }
    fn trace(&self, visitor: &mut Visitor<'_>) -> TraceResult;
}

pub struct Gc<T: Trace + 'static>; // `Gc::new` bounds `T: Send + Sync`
pub struct AcyclicGuard<'a>;       // unwind-safe exclusive guard for acyclic COW mutation
pub struct ThinGc<H: Trace + 'static, T: Trace + 'static>; // constructors bound `H: Send + Sync, T: Send + Sync`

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

### Dynamic `ACYCLIC` Rules
- `ACYCLIC` is frozen for as long as a box is shared (more than one strong handle, a dirty-buffer pin, or a collector pin).
- It may only change while the box is exclusively owned (`strong == 1, pin == 1, !DIRTY, !DFS_PIN, !VALUE_DROPPED, !DYING, in_drop == 0`, established by `try_claim_unique`'s `Acquire` load after clearing any local dirty pin), written via a plain `Release` store (`counts.store(..., Release)`). Because no other thread can access the box during exclusive ownership, the `Release` store cannot lose concurrent count updates and starts a valid release sequence for subsequent RMWs. A box created `ACYCLIC` has `touched = 0`; every path that clears the flag (`GcHeader::update_acyclic_unique`) first stamps `touched` with the current epoch, as a box created cyclic is stamped.
- `Gc::get_mut` and `Gc::make_mut` conservatively clear `ACYCLIC` before returning `&mut T`. `Gc::get_mut_acyclic` and `Gc::make_mut_acyclic` instead return `(&mut T, AcyclicGuard<'_>)`, borrowing `this` exclusively for `'a` so the caller cannot clone or drop `this` while mutating; dropping the guard (normally or on panic unwind) clears `ACYCLIC`, while `unsafe AcyclicGuard::keep_acyclic(self)` disarms the guard with zero writes to `counts`.
- Setting `ACYCLIC = false` conservatively is always safe (it merely uses the collector's slow drop path). Falsely asserting `ACYCLIC = true` (via `set_acyclic`, `keep_acyclic`, or leaking an `AcyclicGuard` with `mem::forget`, which safe code can do) on a box that can reach a cooperative lock will leak cycles through that box, but remains memory-safe (no UB). `immutable-chunkmap`'s `gc` mode builds its zero-write acyclic COW path on these primitives.

### Enforced `Trace` Discipline
- **`#[derive(Trace)]`** (`trashpit-derive`, enabled by default via the `derive` feature): generates `MAY_CYCLE`, `is_acyclic`, and `trace` from all non-ignored fields, rejecting unions and any non-`Trace` field. Detects direct self-recursion automatically (`MAY_CYCLE = true` to avoid `E0391`); supports `#[trace(ignore)]` on fields/variants, `#[trace(cyclic)]` / `#[trace(acyclic)]`, `#[trace(bound = "...")]`, and `#[trace(crate = ...)]`.
- Implemented for: `Gc`, `ThinGc`, `GcMutex`, `GcRwLock`, `GcOnceLock`, owned containers (`Box`, `Vec`, `Option`, `Result`, tuples, arrays, `HashMap`, `BTreeMap`, `AHashMap`, `AHashSet`, optional `IndexMap`/`IndexSet`/`SmallVec`/`ArrayVec`), and acyclic leaves (`bool`, integers, floats, `char`, `String`, optional `ArcStr`/`CompactString`/`Bytes`, `PhantomData`, etc., all with `MAY_CYCLE = false`).
- Explicitly **NOT** implemented for uncooperative interior mutability (`std::sync::{Mutex, RwLock, OnceLock}`, `parking_lot::{Mutex, RwLock}`, `Cell`, `RefCell`) or uncooperative shared pointers (`std::sync::Arc`, `triomphe::Arc`, `std::rc::Rc`).
- No `Gc::new_cyclic`: every cycle in safe Rust must pass through at least one cooperative lock.

---

## 4. Memory Layout & Bit Packing

### 4.1 `GcHeader` (16 bytes, 8-byte aligned)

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
| `0..48` | 48 | `strong` | Live `Gc`/`ThinGc` count (max `2^48 - 1`; abort at `2^47` = 140,737,488,355,328) |
| `48..54` | 6 | `pin` | Internal lifetime pins (max 63): `1` collective strong/deferred + `<= 1` `DIRTY` + `<= 1` collector (`COLLECTING`) + `<= 31` `in_drop` = **max 34** |
| `54..59` | 5 | `in_drop` | Threads actively inside slow-path `Drop` on this box (max 31; yields if saturated) |
| `59` | 1 | `DIRTY` | `1` when queued in a thread-local dirty buffer or `GLOBAL_QUEUE` with 1 `PIN_ONE` |
| `60` | 1 | `DFS_PIN` | Set strictly while `COLLECTING` lock is held; delays `drop_in_place(&mut value)` during DFS |
| `61` | 1 | `VALUE_DROPPED` | Set once when `drop_in_place(&mut value)` is claimed |
| `62` | 1 | `DYING` | Monotonic: set once by collector on proven-dead cycle nodes before `Clear` so concurrent collections skip them while Phase 3 unwinds |
| `63` | 1 | `ACYCLIC` | Static (`!T::MAY_CYCLE`) or dynamic (`value.is_acyclic()`); enables pure-`Arc` fast path |

### 4.2 `ThinGcBox` Layout

`HeaderSlice<H, T: ?Sized>` is `#[repr(C)]` (`pub header: H`, private `length: usize` with `len()`, `pub slice: T`), wrapped inside `#[repr(C)] struct ThinGcBox<H, T: ?Sized> { gc: GcHeader, data: HeaderSlice<H, T> }`. Allocation layout computes `HeaderSlice<H, [T]>` first (`pad_to_align`) and extends `Layout::new::<GcHeader>()` with it so nested alignment padding for high-alignment `H` or `T` matches Rust's `#[repr(C)]` layout identically. `ThinGc` stores the raw base pointer `NonNull<u8>` (full allocation provenance).

### 4.3 Cooperative Lock Layout

- `GcMutex<T>` and `GcRwLock<T>` (24 B for 8-byte payloads) wrap `Mutex<MaybeUninit<T>>` / `RwLock<MaybeUninit<T>>` alongside `write_epoch: AtomicU64`, using bit 63 (`CLEARED_BIT`) of `write_epoch` to record cleared state without wrapping `T` in `Option<T>`.
- `GcOnceLock<T>` (16 B for 8-byte payloads, identical to `std::sync::OnceLock`) stores `state: AtomicU8` (1 B), `init_lock: Mutex<()>` (1 B), and `value: UnsafeCell<MaybeUninit<T>>`. Because a write-once cell is monotonic (`EMPTY -> SET` only), it needs no `write_epoch`.

---

## 5. Concurrency & Soundness Protocol

All collector/mutator synchronization uses pure C++20 release-acquire ordering (no `SeqCst` fences anywhere in the crate).

- **`Deref`**: plain pointer load (0 atomics, 0 writes).
- **`Clone`**: single `counts.fetch_add(STRONG_ONE, Relaxed)` (identical to `triomphe::Arc::clone`).
- **`Drop` fast path (`!T::MAY_CYCLE` or `ACYCLIC`)**: single `counts.fetch_sub(STRONG_ONE, Release)`; if `strong == 1`, `counts.load(Acquire)` + drop & dealloc immediately (acyclic boxes are never queued or traced, so `pin == 1` invariantly, matching `triomphe::Arc::drop`; RAII guard ensures a panicking `Drop` still deallocates).
- **`Drop` slow path (`T::MAY_CYCLE && !ACYCLIC`)**:
  - `strong == 1`: CAS `strong: 1 -> 0`; if `!DFS_PIN`, claim `VALUE_DROPPED` and drop `value` immediately (guarded by RAII teardown), release collective `pin`, and compact dead dirty shells in O(1) amortized time (`release_dirty_pin` clears `DIRTY` + `PIN_ONE` in one atomic `fetch_sub`).
  - `strong > 1 && (DYING || (!DFS_PIN && DIRTY))`: single `Release` CAS `cur -> cur - STRONG_ONE` without raising `IN_DROP_ONE`, stamping `touched`, or touching TLS.
  - `strong > 1 && !DFS_PIN && !DIRTY`: single `Release` CAS `cur -> (cur - STRONG_ONE + PIN_ONE) | DIRTY` without `IN_DROP_ONE` or `touched`, then push into the thread's registered `LocalBuffer`. Any hand-over-hand walk around a live candidate cycle must still drop a handle on a node after `pin_for_dfs` has set `DFS_PIN` (by C++20 release-acquire synchronization between `Release` drops and `AcqRel` `pin_for_dfs` + `Acquire` `Validate`), forcing the slow path's `touched` barrier on that node.
  - `strong > 1 && DFS_PIN`: CAS `cur -> (cur - STRONG_ONE + PIN_ONE + IN_DROP_ONE) | DIRTY` (`AcqRel` — because every write to `counts` is an atomic RMW, or a `Release` store by a unique owner that has just loaded it with `Acquire` and so cannot follow a pin the collector still holds, this synchronizes directly with `pin_for_dfs`'s `AcqRel` CAS release sequence so the subsequent `COLLECT_EPOCH.load(Relaxed)` sees the new epoch), then `touched.fetch_max(COLLECT_EPOCH.load(Relaxed), Release)`. If `DIRTY` was already `1`, release `IN_DROP_ONE + PIN_ONE` in a single atomic `fetch_sub` (skipping TLS entirely). Otherwise release `IN_DROP_ONE` and push into the thread's registered `LocalBuffer` (registered via `Weak` in `ALL_BUFFERS`, falling back to `GLOBAL_QUEUE` during thread teardown). Automatic collection uses an adaptive budget (`max(threshold, survivor_work)`) and never waits on foreign Phase 3 teardowns; it takes `COLLECTING.try_lock()` on a thread's first missed budget and escalates to `COLLECTING.lock()` (bailing out if another collection already drained the buffer while waiting) on a subsequent miss while the local buffer still holds at least `threshold` entries, providing bounded back-pressure without a lock convoy.
- **Cooperative lock write barrier**: when `T::MAY_CYCLE` is `true`, `Drop` for `GcMutexGuard` / `GcRwLockWriteGuard` executes `write_epoch.fetch_max(COLLECT_EPOCH.load(Relaxed), Release)` **before** dropping the inner `parking_lot` guard (no fence needed because the collector acquires the same lock). When `!T::MAY_CYCLE`, cooperative locks skip locking in `trace` and skip stamping `write_epoch`. `GcOnceLock` is monotonic (`EMPTY -> SET` only) and needs no `write_epoch` barrier at all.
- **`collect()`** (serialized by `COLLECTING: Mutex<Option<Scratch>>`, reusing all scratch and Phase-3 buffers with proportional shrinking above `MIN_SCRATCH_CAP = 2 * DEFAULT_COLLECT_THRESHOLD`; panicking `Trace::trace` aborts while `COLLECTING` is held):
  1. Drain registered `LocalBuffer`s (`ALL_BUFFERS`, pruning dead threads) and `GLOBAL_QUEUE` (explicit `collect()` drains every live thread's buffer; automatic collection drains the current thread's buffer plus any other thread's buffer that is idle for at least one full epoch, has filled a threshold batch (`needs_drain`), or has gone `MAX_SKIP_EPOCHS` without a drain, avoiding cross-thread stealing from briefly active mutators without starving hot or steady-trickle threads); clear `DIRTY` before advancing `COLLECT_EPOCH = e` (reclaiming already-dropped shells immediately via `release_pin`).
  2. Iterative BFS over flat CSR storage (`Vec<NodeInfo>` + `Vec<u32>` edges, O(1) Rust stack) setting `DFS_PIN` on live nodes (`AcqRel` CAS), recording `observed_strong`, `internal`, and child edges. Lock contention or `touched >= e` or `write_epoch >= e` marks `Reachable` + `interfered`.
  3. Propagate `Reachable` from roots (`internal < observed_strong`); let `S` be remaining unreachable nodes.
  4. **Post-DFS validation**:
     - Re-trace each `u ∈ S` with `Validate` (using `try_lock` on `GcMutex`, `try_write` on `GcRwLock` so leaked read guards abort cleanly, and `init_lock.try_lock` on `GcOnceLock`, including nested boxed locks), and re-check `strong == observed_strong && in_drop == 0 && !(VALUE_DROPPED | DYING) && touched < e`.
     - Propagate any newly `Reachable` nodes.
     - Surviving `S` is proven 100% static throughout DFS with zero external strong refs (and with no user weak handles, cannot be resurrected).
  5. **Phase 1 (holding `COLLECTING`)**:
     - Phase 1a: mark each surviving `u ∈ S` monotonically `DYING` (`fetch_or(DYING, Release)`) and re-trace with `Clear` (moving values out of top-level cooperative locks into `taken_values: Vec<Box<dyn Any>>` recycled from `Scratch`, setting `CLEARED_BIT` / `ONCE_CLEARED` unconditionally).
     - Phase 1b: unpin `DFS_PIN` on every pinned node. Each node in `scratch.nodes` disposes of its 1 collector pin in exactly one of three ways before `COLLECTING` is dropped: transferred to `deferred_value_drops` (if `strong == 0 && !VALUE_DROPPED`, flipping `DFS_PIN -> VALUE_DROPPED`), transferred to `GLOBAL_QUEUE` (`DIRTY: 0 -> 1` for `interfered` live nodes), or released immediately via `release_pin` (pure allocator free if already dropped, never running user `Drop` — keeping live `pin <= 34` strictly bounded). Register this batch's Phase 3 generation in `PHASE3_STATE` only when `taken_values` or `deferred_value_drops` is non-empty (and for explicit non-reentrant `collect()`, snapshot `wait_before = next_gen`).
  6. **Phase 2**: drop `COLLECTING`.
  7. **Phase 3 (outside `COLLECTING`)**: guarded by RAII unwind guards ensuring strict order (`taken_values` -> `deferred_value_drops` where each `drop_value` is followed by `release_pin` -> `Phase3Guard` unregister + `PHASE3_CV.notify_all()`), then recycling the cleared Phase-3 `Vec` capacities back to `Scratch` (`try_lock`, with `taken_values` wrapped in an always-empty `Send` holder). Explicit non-reentrant `collect()` then awaits only in-flight generations `< wait_before` (starvation-free); automatic collection never waits on foreign Phase 3. Because automatic collection runs synchronously on the dropping thread, `Drop` reachable from `Gc` must not acquire locks held across `Gc::drop` or `collect()`.
