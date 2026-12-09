//! The MIR queries through their one driver: each owner at each stage, generic or
//! monomorphized, read through `mir_at`, `monomorphized_mir_at` and the database's `mir` and
//! `monomorphized_mir`, is the memo of the query named for that owner and stage.

use blaze_alloc_count::assert_at_most;
use hir_def::HasModule;
use hir_expand::fixture;
use hir_ty::{
    InferBodyId, ParamEnvAndCrate,
    db::{HirDatabase, InternedCoroutineId},
    mir::{MirOptLevel, MirOptions, MirOwner, MirStage},
    next_solver::{GenericArgs, StoredGenericArgs, TyKind},
    providers::{self, Kept},
    traits::StoredParamEnvAndCrate,
};
use rustc_type_ir::inherent::IntoKind;

use crate::{db::TestDB, function};

const BODIES: &str = r#"
//- minicore: sized, copy, add, fn, future
pub fn closes(a: u32) -> u32 {
    let add = |b: u32| a + b;
    add(1)
}
pub fn later() {
    let _block = async { 7u32 };
}
"#;

/// Whether two reads are of one memo: the same body, or the same error.
fn same(a: Kept<'_>, b: Kept<'_>) -> bool {
    match (a, b) {
        (Ok(a), Ok(b)) => std::ptr::eq(a, b),
        (Err(a), Err(b)) => std::ptr::eq(a, b),
        _ => false,
    }
}

/// The `async` block `def` binds to a local.
fn the_async_block<'db>(db: &'db TestDB, def: InferBodyId<'db>) -> InternedCoroutineId<'db> {
    let body = db.mir_body(def).expect("the MIR of `later`");
    body.locals
        .iter()
        .find_map(|(_, local)| match local.ty.as_ref().kind() {
            TyKind::Coroutine(id, _) => Some(id.0),
            _ => None,
        })
        .expect("a local of the `async` block's type")
}

/// The query named for `owner` at `stage`, called by name: what the driver's dispatch is
/// checked against.
fn named<'db>(db: &'db TestDB, owner: MirOwner<'db>, stage: MirStage) -> Kept<'db> {
    use MirOwner as O;
    match (stage, owner) {
        (MirStage::Built, O::Body(it)) => providers::mir_body_query(db, it),
        (MirStage::Built, O::Closure(it)) => providers::mir_body_for_closure_query(db, it),
        (MirStage::Built, O::Coroutine(it)) => providers::mir_body_for_coroutine_query(db, it),
        (MirStage::Built, O::CoroutineByMove(it)) => {
            providers::mir_body_for_coroutine_by_move_query(db, it)
        }
        (MirStage::Runtime, O::Body(it)) => providers::runtime_mir_body_query(db, it),
        (MirStage::Runtime, O::Closure(it)) => {
            providers::runtime_mir_body_for_closure_query(db, it)
        }
        (MirStage::Runtime, O::Coroutine(it)) => {
            providers::runtime_mir_body_for_coroutine_query(db, it)
        }
        (MirStage::Runtime, O::CoroutineByMove(it)) => {
            providers::runtime_mir_body_for_coroutine_by_move_query(db, it)
        }
        (MirStage::Optimized(at), O::Body(it)) => providers::optimized_mir_body_query(db, it, at),
        (MirStage::Optimized(at), O::Closure(it)) => {
            providers::optimized_mir_body_for_closure_query(db, it, at)
        }
        (MirStage::Optimized(at), O::Coroutine(it)) => {
            providers::optimized_mir_body_for_coroutine_query(db, it, at)
        }
        (MirStage::Optimized(at), O::CoroutineByMove(it)) => {
            providers::optimized_mir_body_for_coroutine_by_move_query(db, it, at)
        }
    }
}

/// The same of the monomorphized queries.
fn named_monomorphized<'db>(
    db: &'db TestDB,
    owner: MirOwner<'db>,
    stage: MirStage,
    subst: StoredGenericArgs,
    env: StoredParamEnvAndCrate,
) -> Kept<'db> {
    use MirOwner as O;
    match (stage, owner) {
        (MirStage::Built, O::Body(it)) => {
            providers::monomorphized_mir_body_query(db, it, subst, env)
        }
        (MirStage::Built, O::Closure(it)) => {
            providers::monomorphized_mir_body_for_closure_query(db, it, subst, env)
        }
        (MirStage::Built, O::Coroutine(it)) => {
            providers::monomorphized_mir_body_for_coroutine_query(db, it, subst, env)
        }
        (MirStage::Built, O::CoroutineByMove(it)) => {
            providers::monomorphized_mir_body_for_coroutine_by_move_query(db, it, subst, env)
        }
        (MirStage::Runtime, O::Body(it)) => {
            providers::monomorphized_runtime_mir_body_query(db, it, subst, env)
        }
        (MirStage::Runtime, O::Closure(it)) => {
            providers::monomorphized_runtime_mir_body_for_closure_query(db, it, subst, env)
        }
        (MirStage::Runtime, O::Coroutine(it)) => {
            providers::monomorphized_runtime_mir_body_for_coroutine_query(db, it, subst, env)
        }
        (MirStage::Runtime, O::CoroutineByMove(it)) => {
            providers::monomorphized_runtime_mir_body_for_coroutine_by_move_query(
                db, it, subst, env,
            )
        }
        (MirStage::Optimized(at), O::Body(it)) => {
            providers::monomorphized_optimized_mir_body_query(db, it, at, subst, env)
        }
        (MirStage::Optimized(at), O::Closure(it)) => {
            providers::monomorphized_optimized_mir_body_for_closure_query(db, it, at, subst, env)
        }
        (MirStage::Optimized(at), O::Coroutine(it)) => {
            providers::monomorphized_optimized_mir_body_for_coroutine_query(db, it, at, subst, env)
        }
        (MirStage::Optimized(at), O::CoroutineByMove(it)) => {
            providers::monomorphized_optimized_mir_body_for_coroutine_by_move_query(
                db, it, at, subst, env,
            )
        }
    }
}

/// The fixture's owners, with the environment of the function each is in. Not a by-move
/// coroutine: only an `async` closure called by value has one.
fn owners(db: &TestDB) -> Vec<(MirOwner<'_>, StoredParamEnvAndCrate)> {
    let env = |name: &str| {
        let func = function(db, name);
        let def: InferBodyId<'_> = func.into();
        ParamEnvAndCrate {
            param_env: db.trait_environment(def.generic_def(db)),
            krate: func.module(db).krate(db),
        }
        .store()
    };
    let closes: InferBodyId<'_> = function(db, "closes").into();
    let closure = db.mir_body(closes).expect("the MIR of `closes`").closures[0];
    let later: InferBodyId<'_> = function(db, "later").into();
    let block = the_async_block(db, later);
    vec![
        (MirOwner::Body(closes), env("closes")),
        (MirOwner::Closure(closure), env("closes")),
        (MirOwner::Body(later), env("later")),
        (MirOwner::Coroutine(block), env("later")),
    ]
}

fn stages() -> [MirStage; 4] {
    [
        MirStage::Built,
        MirStage::Runtime,
        MirStage::Optimized(MirOptions::at(MirOptLevel::Debug)),
        MirStage::Optimized(MirOptions { ub_checks: true, ..MirOptions::at(MirOptLevel::Release) }),
    ]
}

#[test]
fn every_owner_at_every_stage_is_the_memo_of_its_query() {
    let fx = fixture::db(BODIES);
    let _ = fx.only_file();
    let db = fx.into_db();
    blaze_memo::attach(&db, || {
        for (owner, _) in owners(&db) {
            for stage in stages() {
                let driven = providers::mir_at(&db, owner, stage);
                assert!(same(driven, named(&db, owner, stage)), "{owner:?} at {stage:?}");
                if let Ok(kept) = driven {
                    let asked = db.mir(owner, stage).expect("the body `mir_at` read");
                    assert!(std::ptr::eq(asked, kept), "`mir` of {owner:?} at {stage:?}");
                }
            }
        }
    });
}

#[test]
fn every_owner_at_every_stage_monomorphized_is_the_memo_of_its_query() {
    let fx = fixture::db(BODIES);
    let _ = fx.only_file();
    let db = fx.into_db();
    blaze_memo::attach(&db, || {
        let subst = || GenericArgs::empty().store();
        for (owner, env) in owners(&db) {
            for stage in stages() {
                let driven =
                    providers::monomorphized_mir_at(&db, owner, stage, subst(), env.clone());
                let by_name = named_monomorphized(&db, owner, stage, subst(), env.clone());
                assert!(same(driven, by_name), "{owner:?} at {stage:?}, monomorphized");
                if let Ok(kept) = driven {
                    let asked = db
                        .monomorphized_mir(owner, stage, subst(), env.clone())
                        .expect("the body `monomorphized_mir_at` read");
                    assert!(std::ptr::eq(asked, kept), "`monomorphized_mir` of {owner:?}");
                }
            }
        }
    });
}

#[test]
fn a_body_read_again_through_mir_allocates_nothing() {
    let fx = fixture::db(BODIES);
    let _ = fx.only_file();
    let db = fx.into_db();
    blaze_memo::attach(&db, || {
        let closes: InferBodyId<'_> = function(&db, "closes").into();
        let owner = MirOwner::Body(closes);
        let optimized = MirStage::Optimized(MirOptions::at(MirOptLevel::Release));
        db.mir(owner, optimized).expect("the optimized body of `closes`");
        let runtime = db.mir(owner, MirStage::Runtime).expect("the runtime body");
        let again = assert_at_most(0, "a memoized runtime body through `mir`", || {
            db.mir(owner, MirStage::Runtime).expect("the runtime body, again")
        });
        assert!(std::ptr::eq(runtime, again));
    });
}

/// The stage the code generator compiles, as its `compiled_mir_body`, `_for_closure` and
/// `_for_coroutine` picked it: the runtime body when the options ask for no pass and no check
/// (a coroutine's when they ask for no check, as only the checks run on one), else the body
/// optimized with them.
#[test]
fn the_compiled_stage_is_the_runtime_body_unless_more_is_asked() {
    let fx = fixture::db(BODIES);
    let _ = fx.only_file();
    let db = fx.into_db();
    blaze_memo::attach(&db, || {
        let off = MirOptions::at(MirOptLevel::Off);
        let checked = MirOptions { ub_checks: true, ..off };
        let release = MirOptions::at(MirOptLevel::Release);
        let checked_release = MirOptions { ub_checks: true, ..release };
        for (owner, _) in owners(&db) {
            let coroutine = matches!(owner, MirOwner::Coroutine(_) | MirOwner::CoroutineByMove(_));
            assert_eq!(MirStage::compiled(owner, off), MirStage::Runtime, "{owner:?}");
            assert_eq!(MirStage::compiled(owner, checked), MirStage::Optimized(checked));
            let at_release = match coroutine {
                true => MirStage::Runtime,
                false => MirStage::Optimized(release),
            };
            assert_eq!(MirStage::compiled(owner, release), at_release, "{owner:?}");
            assert_eq!(
                MirStage::compiled(owner, checked_release),
                MirStage::Optimized(checked_release)
            );
        }
    });
}

/// How many entries of the optimized body query the arenas of `db`'s snapshot hold.
fn optimized_in_arenas(db: &TestDB) -> usize {
    let memo = blaze_memo::Database::memo(db);
    memo.arenas().map(|it| memo.entries(it, providers::optimized_mir_body_query::KIND_NAME)).sum()
}

/// The invariant: a body optimized for a pass over the snapshot (`Db::in_pass`, a unit's
/// codegen) is the pass's own entry, freed with the pass: after the pass no arena holds it,
/// and the arenas hold no more bytes than before it (a second pass, once the first warmed what
/// optimizing reads of the arenas, leaves them as they were). Kept in the body's crate's arena,
/// as every body optimized for codegen was until 2026-11-22, it stayed for the daemon's life:
/// gigabytes a unit in a cold build of fifteen. The control: asked through the database
/// itself, the body is its arena's entry, and the same body.
#[test]
fn a_body_optimized_for_a_pass_is_freed_with_the_pass() {
    let fx = fixture::db(BODIES);
    let _ = fx.only_file();
    let db = fx.into_db();
    let at = MirOptions::at(MirOptLevel::Release);
    let pass = |db: &TestDB| -> (usize, usize) {
        let pass = db.in_pass();
        blaze_memo::attach(&pass, || {
            let closes: InferBodyId<'_> = function(&pass, "closes").into();
            let body = providers::optimized_mir_body_query(&pass, closes, at)
                .expect("the optimized body of `closes`");
            let kept = pass.pass().expect("a pass's database");
            assert_eq!(
                kept.entries(providers::optimized_mir_body_query::KIND_NAME),
                1,
                "the pass keeps the body it optimized"
            );
            (body.basic_blocks.len(), kept.held())
        })
    };
    let (blocks, _) = pass(&db);
    assert_eq!(optimized_in_arenas(&db), 0, "a body optimized for a pass is in an arena after it");
    let held = blaze_memo::Database::memo(&db).held();
    let (again, in_pass) = pass(&db);
    assert_eq!(again, blocks, "the body optimized again by another pass is the same");
    assert!(in_pass > 0, "the pass held what it computed");
    assert_eq!(
        blaze_memo::Database::memo(&db).held(),
        held,
        "the arenas grew by what a pass computed for itself"
    );
    assert_eq!(optimized_in_arenas(&db), 0);
    blaze_memo::attach(&db, || {
        let closes: InferBodyId<'_> = function(&db, "closes").into();
        let body = providers::optimized_mir_body_query(&db, closes, at)
            .expect("the optimized body of `closes`, through the database");
        assert_eq!(body.basic_blocks.len(), blocks, "the pass's body is the database's");
    });
    assert_eq!(optimized_in_arenas(&db), 1, "the control: through the database, its arena's");
}

/// A body whose optimizing resolves trait methods: a generic call the inliner looks through.
const SOLVES: &str = r#"
//- minicore: sized, copy, clone
pub trait Twice { fn twice(&self) -> Self; }
impl<T: Clone> Twice for T { fn twice(&self) -> T { self.clone() } }
fn pick<T: Twice>(x: &T) -> T { x.twice() }
pub fn dup(a: u32) -> u32 { pick(&a) }
"#;

/// The invariant: the trait solver's goals a pass solves (optimizing a body for codegen) are
/// cached under the pass, and let go when it drops: kept with their crate's, a codegen walk's
/// goals stayed until the build's end, the largest heap left once its bodies went with the
/// pass. The next pass gives the same body.
#[test]
fn the_goals_a_pass_solves_are_let_go_with_the_pass() {
    // With read lists kept, as a build's database keeps them: a goal is shared only with its reads.
    let fx = fixture::db_with_reads(SOLVES);
    let _ = fx.only_file();
    let db = fx.into_db();
    let at = MirOptions::at(MirOptLevel::Release);
    let mut blocks = Vec::new();
    for round in 0..2 {
        let pass = db.in_pass();
        let serial = pass.pass().expect("a pass's database").serial();
        blaze_memo::attach(&pass, || {
            let closes: InferBodyId<'_> = function(&pass, "dup").into();
            let body = providers::optimized_mir_body_query(&pass, closes, at)
                .expect("the optimized body of `dup`");
            blocks.push(body.basic_blocks.len());
        });
        // The first pass solves what the body's inference and optimizing ask; the second finds
        // the inference in its arena and may solve nothing.
        if round == 0 {
            assert!(
                hir_ty::evict::solver_caches_of_pass(serial) > 0,
                "the pass solved no goal in a cache of its own"
            );
        }
        drop(pass);
        assert_eq!(
            hir_ty::evict::solver_caches_of_pass(serial),
            0,
            "the goals the pass solved outlived it"
        );
    }
    assert_eq!(blocks[0], blocks[1]);
}

/// How many entries of the query named `kind` the arenas of `db`'s snapshot hold.
fn in_arenas(db: &TestDB, kind: &str) -> usize {
    let memo = blaze_memo::Database::memo(db);
    memo.arenas().map(|it| memo.entries(it, kind)).sum()
}

/// The invariant: what codegen asks per instance (a type's layout, and as it, the impl method a
/// call resolves to and a type's fact) is the pass's own where its arena does not hold it
/// already, and freed with the pass. Homed in the crate of the type or the method, as they
/// were until 2026-11-24, every unit's instances stayed in their crates' arenas for the build:
/// 16 GiB of arenas of crates already served from their images (turso_core 3.0 GiB: 119 k
/// layouts, 106 k impl method lookups, 160 k type facts) when fifteen's cold build was killed
/// at 84 GiB (bcold63). A second pass lays them out the same; the control: asked through the
/// database, they are arena entries.
#[test]
fn the_layouts_a_pass_asks_are_its_own() {
    let fx = fixture::db(SOLVES);
    let _ = fx.only_file();
    let db = fx.into_db();
    let layouts = hir_ty::layout::layout_of_ty_query::KIND_NAME;
    let lay_out = |db: &TestDB| -> Vec<String> {
        let dup = function(db, "dup");
        let def: InferBodyId<'_> = dup.into();
        let env = ParamEnvAndCrate {
            param_env: db.trait_environment(def.generic_def(db)),
            krate: dup.module(db).krate(db),
        }
        .store();
        let body = db.mir_body(def).expect("the MIR of `dup`");
        body.locals
            .iter()
            .map(|(_, local)| format!("{:?}", hir_ty::layout::layout_of_ty_query(db, local.ty, env).map(|it| it.size)))
            .collect()
    };
    let pass = |db: &TestDB| -> (Vec<String>, usize) {
        let pass = db.in_pass();
        blaze_memo::attach(&pass, || {
            let laid = lay_out(&pass);
            (laid, pass.pass().expect("a pass's database").entries(layouts))
        })
    };
    let (laid, in_pass) = pass(&db);
    assert!(in_pass > 0, "the pass laid out no type");
    assert_eq!(in_arenas(&db, layouts), 0, "a layout the pass asked is in an arena after it");
    let (again, _) = pass(&db);
    assert_eq!(again, laid, "another pass lays the types out the same");
    let through_db = blaze_memo::attach(&db, || lay_out(&db));
    assert_eq!(through_db, laid, "the pass's layouts are the database's");
    assert!(in_arenas(&db, layouts) > 0, "the control: through the database, its arena's");
}
