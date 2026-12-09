#![cfg(all(feature = "derive", not(loom)))]
#![deny(warnings)]

use std::{
    collections::{HashMap, hash_map::RandomState},
    marker::PhantomData,
    sync::{
        Arc as StdArc,
        atomic::{AtomicUsize, Ordering},
    },
};
use trashpit::{
    Gc, GcMutex, GcOnceLock, GcRwLock, GcSlice, ThinGc, Trace, collect,
    set_collect_threshold,
};

struct NotTrace(#[allow(dead_code)] u64);

#[derive(Trace)]
struct UnitStruct;

#[derive(Trace)]
struct EmptyBraced {}

#[derive(Trace)]
struct EmptyTuple();

#[derive(Trace)]
#[allow(dead_code)]
enum FieldlessEnum {
    A,
    B,
    C,
}

#[derive(Trace)]
enum NeverEnum {}

#[derive(Trace)]
struct Point {
    x: f64,
    y: f64,
}

#[derive(Trace)]
struct Pair<A, B>(A, B);

#[derive(Trace)]
enum Maybe<T> {
    None,
    Some(T),
}

#[derive(Trace)]
struct RwRing {
    #[trace(ignore)]
    drops: StdArc<AtomicUsize>,
    next: GcRwLock<Option<Gc<RwRing>>>,
}

impl Drop for RwRing {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Trace)]
struct MtxRing {
    #[trace(ignore)]
    drops: StdArc<AtomicUsize>,
    next: GcMutex<Option<Gc<MtxRing>>>,
}

impl Drop for MtxRing {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Trace)]
struct OnceRing {
    #[trace(ignore)]
    drops: StdArc<AtomicUsize>,
    next: GcOnceLock<Gc<OnceRing>>,
}

impl Drop for OnceRing {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Trace)]
struct ThinHdr {
    #[trace(ignore)]
    drops: StdArc<AtomicUsize>,
    back: GcRwLock<Option<ThinGc<ThinHdr, Option<Gc<RwRing>>>>>,
}

impl Drop for ThinHdr {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::Relaxed);
    }
}

// Mutually recursive pair: `#[trace(cyclic)]` breaks const-eval E0391 on MAY_CYCLE.
#[derive(Trace)]
#[trace(cyclic)]
struct MutA {
    #[trace(ignore)]
    drops: StdArc<AtomicUsize>,
    b: GcRwLock<Option<Gc<MutB>>>,
}

impl Drop for MutA {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Trace)]
struct MutB {
    #[trace(ignore)]
    drops: StdArc<AtomicUsize>,
    a: GcRwLock<Option<Gc<MutA>>>,
}

impl Drop for MutB {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::Relaxed);
    }
}

// Directly self-recursive acyclic enum (no locks): auto-detected MAY_CYCLE = true,
// but runtime `is_acyclic()` returns true in O(1).
#[derive(Clone, Trace)]
enum DynamicAcyclicExpr {
    Lit(i64),
    Pair(Gc<DynamicAcyclicExpr>, GcSlice<DynamicAcyclicExpr>),
}

// Same recursive shape opted into static MAY_CYCLE = false.
#[derive(Clone, Trace)]
#[trace(acyclic)]
enum StaticAcyclicExpr {
    Lit(i64),
    Pair(Gc<StaticAcyclicExpr>, GcSlice<StaticAcyclicExpr>),
}

// Dynamic is_acyclic through Vec<Gc<T>> (tc-12 example).
#[derive(Trace)]
struct Holder {
    items: Vec<Gc<DynamicAcyclicExpr>>,
}

#[derive(Trace)]
struct CyclicHolder {
    items: Vec<Gc<RwRing>>,
}

// PhantomData<T>, Option<PhantomData<T>>, and PhantomData<Self> require no Trace on T
// and do not trigger self-recursion.
#[derive(Trace)]
struct PhantomHolder<T> {
    id: u64,
    _a: PhantomData<T>,
    _b: Option<PhantomData<T>>,
    _self: PhantomData<Self>,
}

// Generic ignored field requires no Trace bound on Tag.
#[derive(Trace)]
struct Tagged<T, Tag> {
    val: T,
    #[trace(ignore)]
    _tag: Tag,
}

// Ignored tuple fields and ignored enum variants (unit, tuple, named).
#[derive(Trace)]
#[allow(dead_code)]
struct IgnoredTuple(#[trace(ignore)] NotTrace, GcRwLock<Option<Gc<IgnoredTuple>>>);

#[derive(Trace)]
#[allow(dead_code)]
enum MixedEnum {
    #[trace(ignore)]
    IgnoredUnit,
    #[trace(ignore)]
    IgnoredTuple(NotTrace, NotTrace),
    #[trace(ignore)]
    IgnoredNamed {
        a: NotTrace,
        b: NotTrace,
    },
    PartialTuple(#[trace(ignore)] NotTrace, Gc<RwRing>, #[trace(ignore)] NotTrace),
    PartialNamed {
        #[trace(ignore)]
        meta: NotTrace,
        node: Gc<RwRing>,
    },
    AllTraced {
        x: u64,
        y: Gc<RwRing>,
    },
}

// Custom bounds for HashMap hasher and associated type projections.
#[derive(Trace)]
#[trace(bound = "K: trashpit::Trace, V: trashpit::Trace")]
struct MyMap<K, V, S = RandomState> {
    inner: HashMap<K, V, S>,
}

trait Producer {
    type Item;
}

struct NonTraceProducer;
impl Producer for NonTraceProducer {
    type Item = u64;
}

#[derive(Trace)]
#[trace(bound = "A::Item: trashpit::Trace")]
struct AssocHolder<A: Producer> {
    item: A::Item,
}

#[derive(Trace)]
#[trace(bound = "")]
struct ZeroBounds<T> {
    #[trace(ignore)]
    _val: T,
}

// Const generics, lifetimes, and ?Sized DSTs.
#[derive(Trace)]
struct ConstArr<T, const N: usize> {
    arr: [T; N],
}

#[derive(Trace)]
struct Borrowed<'a, T> {
    #[allow(dead_code)]
    #[trace(ignore)]
    label: &'a str,
    val: T,
}

#[derive(Trace)]
struct DstWrapper<T: ?Sized> {
    head: u64,
    tail: T,
}

// Public struct wrapping a private generic helper must not trigger private_bounds.
#[derive(Trace)]
struct PrivateHelper<T>(T);

#[derive(Trace)]
pub struct PublicOverPrivate<T> {
    helper: PrivateHelper<T>,
}

// UFCS hygiene: inherent `trace`/`is_acyclic` methods, `visitor` field name, raw ident.
#[allow(dead_code)]
struct InherentShadow(u64);

impl InherentShadow {
    #[allow(dead_code)]
    fn trace(&self, _v: &mut trashpit::Visitor<'_>) -> trashpit::TraceResult {
        panic!("inherent trace method was called instead of Trace::trace");
    }

    #[allow(dead_code)]
    fn is_acyclic(&self) -> bool {
        panic!("inherent is_acyclic method was called instead of Trace::is_acyclic");
    }
}

unsafe impl Trace for InherentShadow {
    const MAY_CYCLE: bool = false;

    fn is_acyclic(&self) -> bool {
        true
    }

    fn trace(&self, _v: &mut trashpit::Visitor<'_>) -> trashpit::TraceResult {
        Ok(())
    }
}

#[derive(Trace)]
struct HygieneCheck {
    visitor: InherentShadow,
    r#type: u64,
}

#[derive(Trace)]
#[allow(dead_code)]
enum HygieneEnum {
    Fields { visitor: InherentShadow, r#type: u64 },
}

// Custom crate path attribute (both path and string literal forms).
mod custom_crate_path {
    use trashpit as tp;

    #[derive(tp::Trace)]
    #[trace(crate = tp)]
    pub struct ViaPath {
        pub x: u64,
    }

    #[derive(tp::Trace)]
    #[trace(crate = "tp")]
    pub struct ViaStr {
        pub y: u64,
    }
}

#[test]
fn static_may_cycle_and_acyclic_fast_paths() {
    const {
        assert!(!UnitStruct::MAY_CYCLE);
        assert!(!EmptyBraced::MAY_CYCLE);
        assert!(!EmptyTuple::MAY_CYCLE);
        assert!(!FieldlessEnum::MAY_CYCLE);
        assert!(!NeverEnum::MAY_CYCLE);
        assert!(!Point::MAY_CYCLE);
        assert!(!Pair::<u64, String>::MAY_CYCLE);
        assert!(Pair::<u64, Gc<RwRing>>::MAY_CYCLE);
        assert!(!Maybe::<u64>::MAY_CYCLE);
        assert!(Maybe::<Gc<RwRing>>::MAY_CYCLE);
        assert!(!PhantomHolder::<NotTrace>::MAY_CYCLE);
        assert!(!Tagged::<u64, NotTrace>::MAY_CYCLE);
        assert!(Tagged::<Gc<RwRing>, NotTrace>::MAY_CYCLE);
        assert!(!MyMap::<u64, String>::MAY_CYCLE);
        assert!(MyMap::<u64, Gc<RwRing>>::MAY_CYCLE);
        assert!(!AssocHolder::<NonTraceProducer>::MAY_CYCLE);
        assert!(!ZeroBounds::<NotTrace>::MAY_CYCLE);
        assert!(!ConstArr::<u64, 4>::MAY_CYCLE);
        assert!(ConstArr::<Gc<RwRing>, 2>::MAY_CYCLE);
        assert!(!Borrowed::<'static, u64>::MAY_CYCLE);
        assert!(!DstWrapper::<[u64]>::MAY_CYCLE);
        assert!(!PublicOverPrivate::<u64>::MAY_CYCLE);
        assert!(!HygieneCheck::MAY_CYCLE);
        assert!(!HygieneEnum::MAY_CYCLE);
        assert!(!custom_crate_path::ViaPath::MAY_CYCLE);
        assert!(!custom_crate_path::ViaStr::MAY_CYCLE);

        assert!(DynamicAcyclicExpr::MAY_CYCLE);
        assert!(!StaticAcyclicExpr::MAY_CYCLE);
    }

    // Dynamic `is_acyclic()` propagates O(1) through derived recursive enums & Vecs.
    let lit = Gc::new(DynamicAcyclicExpr::Lit(7));
    assert!(Gc::is_acyclic(&lit));
    let slice: GcSlice<DynamicAcyclicExpr> =
        ThinGc::from_slice(&[DynamicAcyclicExpr::Lit(1)]);
    assert!(ThinGc::is_acyclic(&slice));
    let pair = Gc::new(DynamicAcyclicExpr::Pair(lit, slice));
    assert!(Gc::is_acyclic(&pair));

    let holder = Gc::new(Holder { items: vec![pair] });
    assert!(Gc::is_acyclic(&holder));

    // CyclicHolder is acyclic when empty, cyclic once holding a cyclic RwRing.
    let empty_cyclic = Gc::new(CyclicHolder { items: Vec::new() });
    assert!(Gc::is_acyclic(&empty_cyclic));

    let drops = StdArc::new(AtomicUsize::new(0));
    let ring = Gc::new(RwRing { drops: drops.clone(), next: GcRwLock::new(None) });
    assert!(!Gc::is_acyclic(&ring));
    let full_cyclic = Gc::new(CyclicHolder { items: vec![ring] });
    assert!(!Gc::is_acyclic(&full_cyclic));
    drop(full_cyclic);
    assert_eq!(drops.load(Ordering::Relaxed), 1);

    // Static acyclic recursive enum.
    let slit = Gc::new(StaticAcyclicExpr::Lit(9));
    let sslice: GcSlice<StaticAcyclicExpr> = ThinGc::from_slice(&[]);
    let spair = Gc::new(StaticAcyclicExpr::Pair(slit, sslice));
    assert!(Gc::is_acyclic(&spair));

    // UFCS hygiene: calling `is_acyclic` and `Gc::new` never invokes inherent methods.
    let h = HygieneCheck { visitor: InherentShadow(1), r#type: 2 };
    assert!(Trace::is_acyclic(&h));
    let e = HygieneEnum::Fields { visitor: InherentShadow(3), r#type: 4 };
    assert!(Trace::is_acyclic(&e));
    let _ = PublicOverPrivate { helper: PrivateHelper(42u64) };
    let _ = custom_crate_path::ViaPath { x: 1 };
    let _ = custom_crate_path::ViaStr { y: 2 };
    let _ = UnitStruct.is_acyclic();
    let _ = EmptyBraced {}.is_acyclic();
    let _ = EmptyTuple().is_acyclic();
    let _ = FieldlessEnum::A.is_acyclic();
    let _ = Point { x: 1.0, y: 2.0 }.is_acyclic();
    let _ = Pair(1u64, "hi").is_acyclic();
    let _ = Maybe::<u64>::None.is_acyclic();
    let _ = Maybe::Some(1u64).is_acyclic();
    let _ = PhantomHolder::<NotTrace> {
        id: 1,
        _a: PhantomData,
        _b: None,
        _self: PhantomData,
    }
    .is_acyclic();
    let _ = Tagged { val: 1u64, _tag: NotTrace(2) }.is_acyclic();
    let _ = MyMap::<u64, u64> { inner: HashMap::new() }.is_acyclic();
    let _ = AssocHolder::<NonTraceProducer> { item: 5 }.is_acyclic();
    let _ = ZeroBounds { _val: NotTrace(9) }.is_acyclic();
    let _ = ConstArr { arr: [1u64, 2, 3] }.is_acyclic();
    let _ = Borrowed { label: "ok", val: 3u64 }.is_acyclic();
    let boxed_dst: Box<DstWrapper<[u64]>> =
        Box::new(DstWrapper { head: 1, tail: [2, 3] });
    assert!(boxed_dst.is_acyclic());
}

#[test]
fn derived_cycles_collect_across_all_locks_enums_and_thin_gc() {
    set_collect_threshold(usize::MAX);
    collect();

    // 1. GcRwLock self-cycle and 2-cycle.
    let rw_drops = StdArc::new(AtomicUsize::new(0));
    {
        let a = Gc::new(RwRing { drops: rw_drops.clone(), next: GcRwLock::new(None) });
        let b = Gc::new(RwRing { drops: rw_drops.clone(), next: GcRwLock::new(None) });
        *a.next.write() = Some(b.clone());
        *b.next.write() = Some(a.clone());
    }
    collect();
    assert_eq!(rw_drops.load(Ordering::Relaxed), 2);

    // 2. GcMutex cycle.
    let mtx_drops = StdArc::new(AtomicUsize::new(0));
    {
        let a = Gc::new(MtxRing { drops: mtx_drops.clone(), next: GcMutex::new(None) });
        *a.next.lock() = Some(a.clone());
    }
    collect();
    assert_eq!(mtx_drops.load(Ordering::Relaxed), 1);

    // 3. GcOnceLock cycle.
    let once_drops = StdArc::new(AtomicUsize::new(0));
    {
        let a = Gc::new(OnceRing { drops: once_drops.clone(), next: GcOnceLock::new() });
        let b = Gc::new(OnceRing { drops: once_drops.clone(), next: GcOnceLock::new() });
        assert!(a.next.set(b.clone()).is_ok());
        assert!(b.next.set(a.clone()).is_ok());
    }
    collect();
    assert_eq!(once_drops.load(Ordering::Relaxed), 2);

    // 4. Mutually recursive `#[trace(cyclic)]` cycle.
    let mut_drops = StdArc::new(AtomicUsize::new(0));
    {
        let a = Gc::new(MutA { drops: mut_drops.clone(), b: GcRwLock::new(None) });
        let b = Gc::new(MutB { drops: mut_drops.clone(), a: GcRwLock::new(None) });
        *a.b.write() = Some(b.clone());
        *b.a.write() = Some(a.clone());
    }
    collect();
    assert_eq!(mut_drops.load(Ordering::Relaxed), 2);

    // 5. ThinGc cycle with derived header.
    let thin_drops = StdArc::new(AtomicUsize::new(0));
    {
        let t = ThinGc::from_header_and_slice(
            ThinHdr { drops: thin_drops.clone(), back: GcRwLock::new(None) },
            &[None, None],
        );
        *t.header().back.write() = Some(t.clone());
    }
    collect();
    assert_eq!(thin_drops.load(Ordering::Relaxed), 1);

    // 6. Ignored tuple field & mixed enum variants inside cycles.
    {
        let t = Gc::new(IgnoredTuple(NotTrace(1), GcRwLock::new(None)));
        *t.1.write() = Some(t.clone());
    }
    let enum_drops = StdArc::new(AtomicUsize::new(0));
    {
        #[derive(Trace)]
        #[trace(cyclic)]
        struct EnumCycle {
            #[trace(ignore)]
            drops: StdArc<AtomicUsize>,
            slot: GcRwLock<EnumVariant>,
        }

        #[derive(Trace)]
        #[allow(dead_code)]
        enum EnumVariant {
            Empty,
            PartialTuple(
                #[trace(ignore)] NotTrace,
                Gc<EnumCycle>,
                #[trace(ignore)] NotTrace,
            ),
            PartialNamed {
                #[trace(ignore)]
                meta: NotTrace,
                node: Gc<EnumCycle>,
            },
            AllTraced {
                x: u64,
                y: Gc<EnumCycle>,
            },
        }

        impl Drop for EnumCycle {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::Relaxed);
            }
        }

        // Cycle through PartialTuple, PartialNamed, and AllTraced enum variants.
        let n0 = Gc::new(EnumCycle {
            drops: enum_drops.clone(),
            slot: GcRwLock::new(EnumVariant::Empty),
        });
        let n1 = Gc::new(EnumCycle {
            drops: enum_drops.clone(),
            slot: GcRwLock::new(EnumVariant::Empty),
        });
        let n2 = Gc::new(EnumCycle {
            drops: enum_drops.clone(),
            slot: GcRwLock::new(EnumVariant::Empty),
        });
        *n0.slot.write() =
            EnumVariant::PartialTuple(NotTrace(1), n1.clone(), NotTrace(2));
        *n1.slot.write() =
            EnumVariant::PartialNamed { meta: NotTrace(3), node: n2.clone() };
        *n2.slot.write() = EnumVariant::AllTraced { x: 4, y: n0.clone() };

        let r = Gc::new(RwRing { drops: enum_drops.clone(), next: GcRwLock::new(None) });
        *r.next.write() = Some(r.clone());
        let variants = [
            MixedEnum::IgnoredUnit,
            MixedEnum::IgnoredTuple(NotTrace(1), NotTrace(2)),
            MixedEnum::IgnoredNamed { a: NotTrace(3), b: NotTrace(4) },
            MixedEnum::PartialTuple(NotTrace(5), r.clone(), NotTrace(6)),
            MixedEnum::PartialNamed { meta: NotTrace(7), node: r.clone() },
            MixedEnum::AllTraced { x: 8, y: r },
        ];
        assert!(variants[0].is_acyclic());
        assert!(variants[1].is_acyclic());
        assert!(variants[2].is_acyclic());
        assert!(!variants[3].is_acyclic());
        assert!(!variants[4].is_acyclic());
        assert!(!variants[5].is_acyclic());
    }
    collect();
    assert_eq!(enum_drops.load(Ordering::Relaxed), 4);
}

struct VisitCount(&'static AtomicUsize);

unsafe impl Trace for VisitCount {
    const MAY_CYCLE: bool = true;

    fn is_acyclic(&self) -> bool {
        false
    }

    fn trace(&self, _v: &mut trashpit::Visitor<'_>) -> trashpit::TraceResult {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

#[derive(Trace)]
#[allow(dead_code)]
struct CountedStruct {
    first: VisitCount,
    #[trace(ignore)]
    ignored: VisitCount,
    middle: VisitCount,
    ring: GcMutex<Option<Gc<CountedStruct>>>,
    last: VisitCount,
    #[trace(ignore)]
    drops: &'static AtomicUsize,
}

impl Drop for CountedStruct {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Trace)]
#[allow(dead_code)]
enum CountedEnum {
    Tuple(
        VisitCount,
        #[trace(ignore)] VisitCount,
        VisitCount,
        GcMutex<Option<Gc<CountedEnum>>>,
        VisitCount,
        #[trace(ignore)] &'static AtomicUsize,
    ),
    Named {
        first: VisitCount,
        #[trace(ignore)]
        ignored: VisitCount,
        middle: VisitCount,
        ring: GcMutex<Option<Gc<CountedEnum>>>,
        last: VisitCount,
        #[trace(ignore)]
        drops: &'static AtomicUsize,
    },
}

impl Drop for CountedEnum {
    fn drop(&mut self) {
        let drops = match self {
            Self::Tuple(_, _, _, _, _, d) | Self::Named { drops: d, .. } => *d,
        };
        drops.fetch_add(1, Ordering::Relaxed);
    }
}

// The collector may trace a box more than once, so the pin is on the fields
// relative to each other: every traced field is visited, each as often as the
// others, and an ignored one never.
#[test]
fn derived_trace_visits_each_field_equally_and_ignored_fields_never() {
    static STRUCT: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
    static TUPLE: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
    static NAMED: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
    static DROPS: AtomicUsize = AtomicUsize::new(0);

    let s = Gc::new(CountedStruct {
        first: VisitCount(&STRUCT[0]),
        ignored: VisitCount(&STRUCT[1]),
        middle: VisitCount(&STRUCT[2]),
        ring: GcMutex::new(None),
        last: VisitCount(&STRUCT[3]),
        drops: &DROPS,
    });
    *s.ring.lock() = Some(s.clone());

    let t = Gc::new(CountedEnum::Tuple(
        VisitCount(&TUPLE[0]),
        VisitCount(&TUPLE[1]),
        VisitCount(&TUPLE[2]),
        GcMutex::new(None),
        VisitCount(&TUPLE[3]),
        &DROPS,
    ));
    if let CountedEnum::Tuple(_, _, _, ring, _, _) = &*t {
        *ring.lock() = Some(t.clone());
    }

    let n = Gc::new(CountedEnum::Named {
        first: VisitCount(&NAMED[0]),
        ignored: VisitCount(&NAMED[1]),
        middle: VisitCount(&NAMED[2]),
        ring: GcMutex::new(None),
        last: VisitCount(&NAMED[3]),
        drops: &DROPS,
    });
    if let CountedEnum::Named { ring, .. } = &*n {
        *ring.lock() = Some(n.clone());
    }

    drop((s, t, n));
    collect();
    assert_eq!(DROPS.load(Ordering::Relaxed), 3);

    for (name, counts) in [("struct", &STRUCT), ("tuple", &TUPLE), ("named", &NAMED)] {
        let [first, ignored, middle, last] =
            [0, 1, 2, 3].map(|i| counts[i].load(Ordering::Relaxed));
        assert!(first > 0, "{name}: no field was traced");
        assert_eq!((middle, last), (first, first), "{name}: fields visited unequally");
        assert_eq!(ignored, 0, "{name}: an ignored field was traced");
    }
}
