//! What Cranelift reuses from one function to the next, kept per thread. A [`Context`] keeps the
//! capacity of its control flow graph, dominator tree, loop analysis and register allocator
//! through [`Context::clear`], and a [`FunctionBuilderContext`] that of its SSA tables once its
//! builder finalizes: Cranelift's own advice for throughput, and what wasmtime's compiler keeps
//! one of per thread. A function then allocates only what grows past the largest one the
//! thread built before.
//!
//! Builds nest (the body of a callee built in is built while its caller is), so each is a small
//! stack of spares rather than one.
//!
//! A build runs as a job on a fiber, which can park on a query and resume on another worker
//! (AGENTS.md rule 27). LLVM takes a thread-local's address once per function, so a shelf read
//! inlined into a build took the first worker's shelf's address at the build's entry and used it
//! after the build resumed elsewhere, racing that worker's own builds: `code_refs`'s inlined
//! [`context`] read `CONTEXTS` of a thread that was taking from it, "RefCell already borrowed"
//! (fifteen's cold build bcold81, resume 9, 2026-11-28). So the shelves are read only by
//! [`take`] and [`put`], never inlined: each call looks the thread's shelf up anew.

#![forbid(unsafe_code)]

use std::{cell::RefCell, thread::LocalKey};

use cranelift_codegen::{Context, ir};
use cranelift_frontend::FunctionBuilderContext;

use crate::{Layout, debuginfo::LineRow, fragment::Relocs};

/// The most of each kind a thread keeps: deeper than this a nested build makes its own.
const KEPT: usize = 4;

/// A context whose function had more instructions than this is let go rather than kept: what
/// it grew to would be held by the thread for good.
const LARGEST: usize = super::SINGLE_PASS;

/// A kept list of relocations or line rows with room for more than this is let go rather than
/// kept, as a context of more than [`LARGEST`] instructions is.
const LARGEST_ROWS: usize = 1 << 16;

/// A thread's spares of one kind, and in tests the thread whose they are: a read of another
/// thread's shelf (its address kept across a wait) fails there, naming both.
struct Shelf<T> {
    kept: Vec<T>,
    #[cfg(test)]
    owner: Option<std::thread::ThreadId>,
}

impl<T> Shelf<T> {
    const fn new() -> Shelf<T> {
        Shelf {
            kept: Vec::new(), // alloc: none, an empty shelf
            #[cfg(test)]
            owner: None,
        }
    }

    /// In tests, that the calling thread is the shelf's: its first reader, or the one before.
    fn owned(&mut self) {
        #[cfg(test)]
        {
            let here = this_thread();
            let owner = *self.owner.get_or_insert(here);
            assert_eq!(
                owner, here,
                "a build read another thread's spares: a thread-local's address kept across a wait (rule 27)"
            );
        }
    }
}

/// The calling thread, looked up in a call of its own, so an inlined caller's kept address of
/// `std`'s thread-local cannot answer for it.
#[cfg(test)]
#[inline(never)]
fn this_thread() -> std::thread::ThreadId {
    std::thread::current().id()
}

type Key<T> = LocalKey<RefCell<Shelf<T>>>;

#[expect(
    blaze::process_static,
    reason = "per-thread spare shelves capped at KEPT of each kind, a context past LARGEST instructions or a list past LARGEST_ROWS let go"
)]
thread_local! {
    static CONTEXTS: RefCell<Shelf<Context>> = const { RefCell::new(Shelf::new()) };
    static BUILDERS: RefCell<Shelf<FunctionBuilderContext>> = const { RefCell::new(Shelf::new()) };
    static RELOCS: RefCell<Shelf<Relocs>> = const { RefCell::new(Shelf::new()) };
    static LINES: RefCell<Shelf<Vec<LineRow>>> = const { RefCell::new(Shelf::new()) };
    static LAYOUT_LISTS: RefCell<Shelf<Vec<Box<Layout>>>> = const { RefCell::new(Shelf::new()) };
    static COPIES: RefCell<Shelf<Vec<(intern::Symbol, u64)>>> = const { RefCell::new(Shelf::new()) };
}

/// A spare the calling thread kept on `shelf`, if any. Never inlined: the thread's shelf is
/// looked up at each call, so a build that waited and resumed on another worker takes from
/// that worker's (rule 27).
#[inline(never)]
fn take<T: 'static>(shelf: &'static Key<T>) -> Option<T> {
    shelf.with_borrow_mut(|shelf| {
        shelf.owned();
        shelf.kept.pop()
    })
}

/// Keeps `spare` on the calling thread's `shelf`, unless it holds [`KEPT`]. Never inlined, as
/// [`take`].
#[inline(never)]
fn put<T: 'static>(shelf: &'static Key<T>, spare: T) {
    shelf.with_borrow_mut(|shelf| {
        shelf.owned();
        if shelf.kept.len() < KEPT {
            shelf.kept.push(spare);
        }
    });
}

/// A cleared context: one the thread kept, or a new one.
pub(super) fn context() -> Context {
    take(&CONTEXTS).unwrap_or_else(Context::new)
}

/// Keeps `context` for the thread's next function, cleared.
pub(super) fn keep_context(mut context: Context) {
    if context.func.dfg.num_insts() > LARGEST {
        return;
    }
    context.clear();
    put(&CONTEXTS, context);
}

/// A builder context with nothing in it: one the thread kept, or a new one.
pub(super) fn builder() -> FunctionBuilderContext {
    take(&BUILDERS).unwrap_or_default()
}

/// Keeps `builder` for the thread's next function. It must be one a `FunctionBuilder` was
/// finalized with, which leaves it empty: one whose build failed half way is dropped instead.
pub(super) fn keep_builder(builder: FunctionBuilderContext) {
    put(&BUILDERS, builder);
}

/// An empty list of relocations: one the thread kept, or a new one. v2's emit writes a
/// function's into it ([`super::emit_lent`]) and its conversion gives it back.
pub(super) fn relocs() -> Relocs {
    take(&RELOCS).unwrap_or_default()
}

/// Keeps `relocs` for the thread's next function, emptied.
pub(super) fn keep_relocs(mut relocs: Relocs) {
    if relocs.capacity() > LARGEST_ROWS {
        return;
    }
    relocs.clear();
    put(&RELOCS, relocs);
}

/// An empty list of line rows: one the thread kept, or a new one, as [`relocs`].
pub(super) fn lines() -> Vec<LineRow> {
    take(&LINES).unwrap_or_default()
}

/// Keeps `lines` for the thread's next function, emptied.
pub(super) fn keep_lines(mut lines: Vec<LineRow>) {
    if lines.capacity() > LARGEST_ROWS {
        return;
    }
    lines.clear();
    put(&LINES, lines);
}

/// Lends `f` an empty list for [`SymbolResolver::copies`](super::SymbolResolver::copies): one
/// the thread kept, or a new one, kept again after (by the thread `f` ends on).
pub(super) fn with_copies<R>(f: impl FnOnce(&mut Vec<(intern::Symbol, u64)>) -> R) -> R {
    let mut copies = take(&COPIES).unwrap_or_default();
    copies.clear();
    let result = f(&mut copies);
    if copies.capacity() <= LARGEST_ROWS {
        copies.clear();
        put(&COPIES, copies);
    }
    result
}

/// An empty list for the variants' layouts a build makes (`KeptLayouts`): one the thread
/// kept, or a new one.
pub(super) fn layout_list() -> Vec<Box<Layout>> {
    take(&LAYOUT_LISTS).unwrap_or_default()
}

/// Keeps a build's list of variants' layouts for the thread's next build, emptied. Emptying
/// it drops the layouts, so a kept list holds none past its build.
pub(super) fn keep_layout_list(mut variants: Vec<Box<Layout>>) {
    variants.clear();
    if variants.capacity() > LARGEST_ROWS {
        return;
    }
    put(&LAYOUT_LISTS, variants);
}

/// Runs `work` on one of the thread's contexts holding `func`, then keeps the context: what v2
/// compiles a prepared function's IR with (`v2/backend.rs`), so that its register allocator,
/// dominator tree and control flow graph reuse what the thread's last compile grew them to.
pub(crate) fn with_context<T>(func: ir::Function, work: impl FnOnce(&mut Context) -> T) -> T {
    let mut context = context();
    context.func = func;
    let out = work(&mut context);
    keep_context(context);
    out
}

#[cfg(test)]
mod tests {
    use cranelift_codegen::ir::{self, InstBuilder as _, types};
    use cranelift_codegen::isa::CallConv;
    use cranelift_frontend::FunctionBuilder;

    use super::*;

    fn build(builder_ctx: &mut FunctionBuilderContext, func: &mut ir::Function, add: i64) {
        let mut builder = FunctionBuilder::new(func, builder_ctx);
        let block = builder.create_block();
        builder.append_block_params_for_function_params(block);
        builder.switch_to_block(block);
        let var = builder.declare_var(types::I64);
        let param = builder.block_params(block)[0];
        builder.def_var(var, param);
        let value = builder.use_var(var);
        let value = builder.ins().iadd_imm(value, add);
        builder.ins().return_(&[value]);
        builder.seal_all_blocks();
        builder.finalize(crate::isa_for(crate::Target::for_host()).unwrap().frontend_config());
    }

    fn signature() -> ir::Signature {
        let mut sig = ir::Signature::new(CallConv::SystemV);
        sig.params.push(ir::AbiParam::new(types::I64));
        sig.returns.push(ir::AbiParam::new(types::I64));
        sig
    }

    /// A function built with a kept builder context and in a kept context prints the same as
    /// one built fresh: nothing of the function before is left in either.
    #[test]
    fn a_kept_context_builds_what_a_fresh_one_does() {
        let fresh = {
            let mut func = ir::Function::with_name_signature(Default::default(), signature());
            build(&mut FunctionBuilderContext::new(), &mut func, 7);
            func.display().to_string()
        };
        for add in [3, 9] {
            let mut context = context();
            context.func.signature = signature();
            let mut builder_ctx = builder();
            build(&mut builder_ctx, &mut context.func, add);
            keep_builder(builder_ctx);
            keep_context(context);
        }
        let mut context = context();
        context.func.signature = signature();
        let mut builder_ctx = builder();
        build(&mut builder_ctx, &mut context.func, 7);
        assert_eq!(context.func.display().to_string(), fresh);
    }

    /// A kept context's function is a new one's, byte for byte as its stencil hashes, which is
    /// the shape of the function built in it next (`v2/shape.rs`): nothing of the function
    /// compiled in it before is left, not even what no instruction names and the IR's text
    /// leaves out. Cranelift's `DataFlowGraph::clear` kept the exception tables, so a function
    /// got another shape by what its thread compiled before (rule 21).
    #[test]
    fn a_kept_context_hashes_as_a_new_one() {
        struct Bytes(Vec<u8>); // alloc: a test's
        impl std::hash::Hasher for Bytes {
            fn finish(&self) -> u64 {
                0
            }

            fn write(&mut self, bytes: &[u8]) {
                self.0.extend_from_slice(bytes);
            }
        }
        let bytes = |func: &ir::Function| {
            let mut out = Bytes(Vec::new()); // alloc: a test's
            std::hash::Hash::hash(&func.stencil, &mut out);
            out.0
        };
        CONTEXTS.with_borrow_mut(|it| it.kept.clear());
        let mut used = context();
        used.func.signature = signature();
        build(&mut FunctionBuilderContext::new(), &mut used.func, 7);
        let dfg = &mut used.func.dfg;
        let sig = dfg.signatures.push(signature());
        let block = dfg.make_block();
        let to = dfg.block_call(block, &[]);
        dfg.exception_tables.push(ir::ExceptionTableData::new(
            sig,
            to,
            [ir::ExceptionTableItem::Default(to)],
        ));
        keep_context(used);
        let kept = context();
        assert_eq!(bytes(&kept.func), bytes(&ir::Function::new()));
    }

    #[test]
    fn a_thread_keeps_at_most_a_few() {
        for _ in 0..2 * KEPT {
            keep_context(Context::new());
            keep_builder(FunctionBuilderContext::new());
        }
        assert_eq!(CONTEXTS.with_borrow(|it| it.kept.len()), KEPT);
        assert_eq!(BUILDERS.with_borrow(|it| it.kept.len()), KEPT);
    }

    /// A kept list comes back empty with its room, and filling it again to what it held takes
    /// nothing of the global allocator.
    #[test]
    fn a_kept_list_of_rows_is_reused_whole() {
        use crate::fragment::{Reloc, RelocName};
        LINES.with_borrow_mut(|it| it.kept.clear());
        RELOCS.with_borrow_mut(|it| it.kept.clear());
        let row = |at: u32| Reloc {
            offset: at,
            kind: cranelift_codegen::binemit::Reloc::Abs8,
            name: RelocName::Func(at),
            addend: 0,
            elf_type: None,
        };
        let fill = || {
            let mut lines = lines();
            let mut relocs = relocs();
            assert!(lines.is_empty() && relocs.len() == 0);
            lines.extend((0..100).map(|offset| LineRow { offset, span: offset }));
            for at in 0..100 {
                relocs.push(row(at)).expect("a row");
            }
            let made = (lines.len(), relocs.len());
            keep_lines(lines);
            keep_relocs(relocs);
            made
        };
        let cold = fill();
        let warm =
            blaze_alloc_count::assert_at_most(0, "a warm unit's relocations and line rows", fill);
        assert_eq!(cold, warm);
        assert_eq!(warm, (100, 100));
    }

    /// A list of copies comes back with its room, and filling it again to what it held takes
    /// nothing of the global allocator.
    #[test]
    fn a_kept_list_of_copies_is_reused() {
        COPIES.with_borrow_mut(|it| it.kept.clear());
        let symbol = intern::Symbol::intern("_RNvCs1234_5crate4copy");
        let fill = |copies: &mut Vec<(intern::Symbol, u64)>| {
            copies.extend((0..64).map(|at| (symbol, at)));
            copies.len()
        };
        assert_eq!(with_copies(fill), 64);
        let held = blaze_alloc_count::assert_at_most(0, "a warm list of copies", || {
            with_copies(|copies| {
                assert!(copies.is_empty(), "a lent list is empty");
                fill(copies)
            })
        });
        assert_eq!(held, 64);
    }

    /// A build's list of variants' layouts comes back empty with its room, holding none of the
    /// layouts the build before kept, and filling it again to what it held takes nothing of
    /// the global allocator.
    #[test]
    fn a_kept_layout_list_is_reused_whole() {
        LAYOUT_LISTS.with_borrow_mut(|it| it.kept.clear());
        let dl = rustc_abi::TargetDataLayout::default();
        let scalar =
            crate::Scalar::Union { value: crate::Primitive::Int(rustc_abi::Integer::I32, true) };
        let stock = |n| -> Vec<Box<Layout>> {
            (0..n).map(|_| Box::new(Layout::scalar(&dl, scalar))).collect()
        };
        let fill = |boxes: Vec<Box<Layout>>| {
            let mut variants = layout_list();
            assert!(variants.is_empty(), "a kept list holds a layout past its build");
            variants.extend(boxes);
            let made = variants.len();
            keep_layout_list(variants);
            made
        };
        let cold = fill(stock(64));
        let warm_stock = stock(64);
        let warm =
            blaze_alloc_count::assert_at_most(0, "a warm build's layout list", || fill(warm_stock));
        assert_eq!((cold, warm), (64, 64));
        assert!(layout_list().is_empty());
    }

    #[test]
    fn with_context_holds_the_function_and_keeps_the_context() {
        CONTEXTS.with_borrow_mut(|it| it.kept.clear());
        let func = ir::Function::with_name_signature(Default::default(), signature());
        let params = with_context(func, |context| context.func.signature.params.len());
        assert_eq!(params, 1);
        assert_eq!(CONTEXTS.with_borrow(|it| it.kept.len()), 1);
        let kept = context();
        assert_eq!(kept.func.signature.params.len(), 0);
    }

    /// One function, its takes and puts written in it so the compiler may inline them and keep
    /// the shelves' addresses from the first to the last, across the wait between them, as
    /// `v2::refs::code_refs` kept `CONTEXTS`'s from its entry across its queries.
    /// Whether it resumed on another worker.
    #[inline(never)]
    fn spare_wait_spare(
        flights: &blaze_graph::pump::Flights<u32>,
        at: blaze_graph::Key,
        round: u32,
        waiting: &std::sync::atomic::AtomicUsize,
    ) -> bool {
        let before = super::this_thread();
        put(&CONTEXTS, take(&CONTEXTS).unwrap_or_else(Context::new));
        put(&BUILDERS, take(&BUILDERS).unwrap_or_default());
        put(&RELOCS, take(&RELOCS).unwrap_or_default());
        waiting.store(1, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(flights.get_or_run(at, || panic!("the client runs the key")), Ok(round));
        put(&CONTEXTS, take(&CONTEXTS).unwrap_or_else(Context::new));
        put(&BUILDERS, take(&BUILDERS).unwrap_or_default());
        put(&RELOCS, take(&RELOCS).unwrap_or_default());
        keep_context(context());
        keep_lines(lines());
        keep_layout_list(layout_list());
        with_copies(|copies| copies.len());
        super::this_thread() != before
    }

    /// Fifteen's cold build bcold81 (resume 9, 2026-11-28) died of "RefCell already borrowed"
    /// at std's `thread/local.rs:721` inside `code_refs`: [`context`] and [`keep_context`],
    /// inlined into it, read `CONTEXTS` at an address taken at its entry, and after a query
    /// parked it and it resumed on another worker that was the first worker's shelf, which
    /// that worker was taking from. Here a job on a pool of two takes and keeps a spare of
    /// every kind, waits until it may resume on the other worker, and does it again in the
    /// same function, in rounds until it moved: each read is of the shelf of the thread it runs
    /// on (`Shelf::owned`). Whether a reader that can be inlined is inlined is LLVM's call, so
    /// this test guards the readers rather than proving it: it passes with `take` and `put`
    /// marked `#[inline]` too under dev, release and dist, where they were left out of line
    /// here; the dist engine's `code_refs` is where the inlined read showed.
    #[test]
    fn a_build_resumed_on_another_worker_takes_that_workers_spares() {
        use std::{
            sync::{
                Arc,
                atomic::{AtomicUsize, Ordering},
            },
            time::Duration,
        };

        use blaze_graph::{pool::Pool, pump::Flights, spin, topology::Topology};

        const LONG: Duration = Duration::from_secs(60);
        let key = |n: u32| {
            let mut key = [0u8; 32];
            key[..4].copy_from_slice(&n.to_le_bytes());
            blaze_graph::Key(key)
        };
        let pool = Pool::new(&Topology::flat(2), false).expect("a pool of two");
        let flights = Arc::new(Flights::<u32>::new());
        let mut moved = 0;
        for round in 0..200u32 {
            if moved >= 3 {
                break;
            }
            let at = key(7_000 + round);
            let (tx, rx) = crossbeam_channel::unbounded::<std::thread::Result<bool>>();
            let waiting = Arc::new(AtomicUsize::new(0));
            let held = flights.get_or_run(at, || {
                {
                    let (flights, waiting) = (Arc::clone(&flights), Arc::clone(&waiting));
                    pool.submit(
                        None,
                        move || spare_wait_spare(&flights, at, round, &waiting),
                        move |it| _ = tx.send(it),
                    );
                }
                spin::SpinWait::within("the job to park", LONG, || {
                    waiting.load(Ordering::SeqCst) == 1 && pool.parked() == 1
                });
                // Both workers take and keep spares a while, so the parked job may resume on
                // either, and the shelf it left is in use.
                for _ in 0..2 {
                    pool.submit(
                        None,
                        || {
                            for _ in 0..20_000 {
                                keep_context(context());
                            }
                        },
                        |it| it.unwrap(),
                    );
                }
                spin::busy(Duration::from_millis(2));
                Ok(round)
            });
            assert_eq!(held, Ok(round));
            let got = rx.recv_timeout(LONG).expect("the job ends");
            let resumed_elsewhere = got.unwrap_or_else(|panic| {
                let said = panic
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| panic.downcast_ref::<&str>().copied())
                    .unwrap_or("(not text)");
                panic!("round {round}: {said}")
            });
            moved += usize::from(resumed_elsewhere);
        }
        assert!(moved > 0, "in 200 rounds the job never resumed on the other worker");
    }
}
