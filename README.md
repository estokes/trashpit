# trashpit

Thread-safe, cycle-collecting reference-counted pointers with cooperative
interior mutability.

`trashpit` gives you `triomphe::Arc`-like shared pointers (`Gc<T>`,
`ThinGc<H, T>`, `GcSlice<T>`) paired with collector-aware locks (`GcMutex<T>`,
`GcRwLock<T>`, `GcOnceLock<T>`). Acyclic values drop immediately at `Arc` speed;
reference cycles that become unreachable are reclaimed concurrently without
stop-the-world pauses.

[API documentation on docs.rs](https://docs.rs/trashpit) · [Design document](DESIGN.md)

## Why `trashpit`?

Most Rust GC crates either thread arena/rooting tokens through every function
signature (`gc-arena`), pay root-table overhead and require a separate
`Finalize` trait instead of `Drop` (`rust-gc`, `shredder`), or try to collect
cycles across arbitrary `Mutex`/`RefCell` types where the collector cannot
observe edge writes or break cycles cleanly.

`trashpit` makes one deliberate constraint: **all interior mutability over
`Gc`/`ThinGc` inside `Trace` types must live in `trashpit`'s cooperative locks
(`GcMutex`, `GcRwLock`, `GcOnceLock`).** `Trace` is intentionally not
implemented for `std::sync::{Mutex, RwLock, OnceLock}`, `parking_lot`, `Cell`,
`RefCell`, `Arc`, or `Rc`, and there is no `Gc::new_cyclic`. (Holding a `Gc<T>`
inside a `std::sync::Mutex` or `Arc` outside the GC graph is fine — it just
acts as an external root.)

Because every cycle in safe Rust must pass through at least one cooperative
lock, `trashpit` gets speed and safety guarantees that generic collectors
cannot:

- **`Arc`-speed hot paths**: `Deref` is a plain pointer load (0 atomics),
  `Clone` is a single `Relaxed` `fetch_add`, there is no global root table and
  no `SeqCst` fence anywhere in the crate, and acyclic types or instances drop
  straight through the lock-free `Arc` fast path.
- **Ordinary Rust `Drop`, no `Finalize`**: once a cycle is proven unreachable,
  the collector clears its cooperative locks, moves their payloads out, and
  drops them outside the collector lock so normal reference counting tears down
  every allocation in valid Rust drop order — never dangling pointers, never
  UB, even if a custom `Drop` touches a peer's cleared lock (`lock` panics
  cleanly; `lock_alive` returns `None`).
- **Concurrent, non-STW collection**: each cooperative lock's write guard
  stamps `write_epoch` before unlocking (and `GcOnceLock` needs no write
  barrier at all), giving a race-free two-pass validation protocol using only
  non-blocking `try_lock`/`try_write` on user locks — mutators never pause and
  cannot deadlock the collector.
- **Compile-time enforcement**: `#[derive(Trace)]` rejects uncooperative locks
  and `Arc`/`Rc` inside `Trace` types at compile time rather than silently
  leaking or racing. Non-cyclic fields (e.g. `std::sync::Mutex<Stats>` or
  `Arc<Config>`) can explicitly opt out with `#[trace(ignore)]`, which remains
  memory-safe even if misused (at worst leaking a cycle, never UB).

See [`DESIGN.md`](DESIGN.md) for the full design rationale, comparison table,
bit layout, and concurrency protocol.

## Highlights

- **8-byte pointers with niche optimization**: `Gc<T>`, `ThinGc<H, T>`,
  `GcSlice<T>`, and their `Option<_>` wrappers are all one pointer wide, with
  no user weak references (like `triomphe::Arc` / `ThinArc`) and a 48-bit
  strong count.
- **Static and dynamic acyclicity fast paths**:
  - Types that cannot reach a cooperative lock (`Trace::MAY_CYCLE == false`)
    compile down to plain reference counting with zero collector traffic.
  - Cycle-capable types (for example, a dynamic `Value` enum or a persistent
    collection) maintain a dynamic `ACYCLIC` bit in the allocation header so
    acyclic instances still take the lock-free fast path.
  - `Gc::get_mut_acyclic` and `Gc::make_mut_acyclic` support zero-header-write
    copy-on-write mutation when the caller tracks acyclicity incrementally.
- **Single-allocation header + slice (`ThinGc<H, T>` / `GcSlice<T>`)**: stores
  the GC header, user header, slice length, and elements inline in one
  allocation behind an 8-byte pointer.
- **Concurrent, iterative cycle collection**: no stop-the-world pauses and no
  recursion across `Gc` edges (deep cyclic graphs collect without overflowing
  the stack). Collection runs automatically on an adaptive drop threshold
  (`set_collect_threshold`) or on demand via `collect`.
- **Enforced `Trace` discipline**: `#[derive(Trace)]` (enabled by default)
  rejects uncooperative interior mutability (`std::sync::Mutex`, `RefCell`, ...)
  and uncooperative shared pointers (`Arc`, `Rc`).

## Quick Start

Add `trashpit` to `Cargo.toml`:

```toml
[dependencies]
trashpit = "0.1"
```

Create a reference cycle and collect it once unreachable:

```rust
use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};
use trashpit::{Gc, GcMutex, Trace, collect};

#[derive(Trace)]
struct Node {
    name: &'static str,
    next: GcMutex<Option<Gc<Node>>>,
    #[trace(ignore)]
    drops: Arc<AtomicUsize>,
}

impl Drop for Node {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::Relaxed);
    }
}

let drops = Arc::new(AtomicUsize::new(0));
{
    let a = Gc::new(Node { name: "a", next: GcMutex::new(None), drops: drops.clone() });
    let b = Gc::new(Node { name: "b", next: GcMutex::new(Some(a.clone())), drops: drops.clone() });
    *a.next.lock() = Some(b.clone());

    assert_eq!(a.name, "a");
}

// `a` and `b` keep each other alive until cycle collection runs.
collect();
assert_eq!(drops.load(Ordering::Relaxed), 2);
```

Inline slices with `GcSlice` / `ThinGc`:

```rust
use trashpit::{GcSlice, ThinGc};

let nums: GcSlice<u64> = GcSlice::from([1, 2, 3, 4]);
assert_eq!(nums.slice(), &[1, 2, 3, 4]);

let tagged = ThinGc::from_header_and_slice("tag", &[10u32, 20, 30]);
assert_eq!(*tagged.header(), "tag");
assert_eq!(tagged.slice(), &[10, 20, 30]);
```

## Deriving `Trace`

`#[derive(Trace)]` generates `MAY_CYCLE`, `is_acyclic`, and `trace` for structs
and enums, failing to compile if any non-ignored field does not implement
`Trace`. Direct self-recursion is detected automatically.

| Attribute | Target | Effect |
| --- | --- | --- |
| `#[trace(ignore)]` | field / enum variant | Exclude from `MAY_CYCLE`, `is_acyclic`, `trace`, and generic bounds. |
| `#[trace(cyclic)]` | struct / enum | Set `MAY_CYCLE = true` directly (breaks `E0391` on mutually recursive types or type aliases). |
| `#[trace(acyclic)]` | struct / enum | Set `MAY_CYCLE = false` (still verifies every non-ignored field implements `Trace`). |
| `#[trace(bound = "...")]` | struct / enum | Replace auto-generated `Trace` bounds on generic parameters (`""` for none). |
| `#[trace(crate = path)]` | struct / enum | Override the `::trashpit` path in generated code. |

## Feature Flags

| Feature | Default | Enables |
| --- | --- | --- |
| `derive` | yes | Re-exports `#[derive(Trace)]` from `trashpit-derive`. |
| `arcstr` | no | `Trace` for `arcstr::ArcStr` and `arcstr::Substr`. |
| `arrayvec` | no | `Trace` for `arrayvec::ArrayVec` and `arrayvec::ArrayString`. |
| `bytes` | no | `Trace` for `bytes::Bytes` and `bytes::BytesMut`. |
| `compact_str` | no | `Trace` for `compact_str::CompactString`. |
| `indexmap` | no | `Trace` for `indexmap::IndexMap` and `indexmap::IndexSet`. |
| `smallvec` | no | `Trace` for `smallvec::SmallVec`. |

## Things to Know

- **Locks in `Drop` and automatic collection**: dropping a cyclic `Gc` or
  `ThinGc` can run automatic cycle collection synchronously on the dropping
  thread, which runs `Drop` on unrelated unreachable cycles. Do not hold a lock
  across a `Gc` drop if any reachable `Drop` might acquire that lock — drop
  `Gc` handles after releasing locks, or disable automatic collection with
  `trashpit::set_collect_threshold(usize::MAX)`.
- **A drop can wait for a running collection**: when a collection is already
  running on another thread and the dropping thread's own garbage keeps piling
  up, the drop waits for that collection to finish. This keeps threads from
  making garbage faster than it is collected.
- **No weak pointers**: like `triomphe::Arc`, `trashpit` omits user weak
  handles; the 48-bit strong counter aborts only at `2^47` (~140 trillion
  handles).
- **Architecture**: see [`DESIGN.md`](DESIGN.md) for the header bit layout,
  static-subgraph validation protocol, write/drop barriers, and proof sketch.

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE)
at your option.
