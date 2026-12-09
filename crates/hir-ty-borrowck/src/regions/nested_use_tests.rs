//! An `impl Trait + use<..>` written in a generic argument of a function's return type,
//! `-> Inv<impl Sized + use<>>`, captures only what its `use<..>` lists, as one written at the
//! top does: a lifetime it leaves out is bivariant wherever the type is related. Returned from
//! a closure given `&mut App` inside an invariant type, it was related as if it captured the
//! callee's lifetime, tying the borrow of the closure's argument to the closure's creator:
//! "lifetime may not live long enough", where rustc accepts it (fifteen-core's
//! `fifteen.update(|cx| Ok(telegram.download_files(account_id, file_ids, cx)))`, whose callee
//! returns `FuturesUnordered<impl Future + use<I>>`).

use base_db::{Db, all_crates};
use hir_def::{FunctionId, ModuleDefId, nameres::crate_def_map, signatures::FunctionSignature};
use hir_expand::fixture;

use crate::{BorrowckResult, Mode, borrowck_in_mode};

const FIXTURE: &str = r#"
//- minicore: sized, fn, phantom_data, cell
//- /main.rs edition:2024
use core::cell::Cell;
use core::marker::PhantomData;

pub struct Inv<F>(PhantomData<Cell<F>>);
pub struct App(u32);

pub fn update<T>(app: &mut App, f: impl FnOnce(&mut App) -> T) -> T {
    f(app)
}

pub fn inv<'a>(_cx: &'a App) -> Inv<impl Sized + use<>> {
    Inv(PhantomData::<Cell<u8>>)
}

pub fn bare<'a>(_cx: &'a App) -> impl Sized + use<> {
    0u8
}

pub fn nested_in_an_invariant_type(app: &mut App) {
    let _ = update(app, |cx| inv(cx));
}

pub fn at_the_top_in_an_invariant_type(app: &mut App) {
    let _ = update(app, |cx| Cell::new(bare(cx)));
}
"#;

fn function(db: &Db, name: &str) -> FunctionId {
    for &krate in all_crates(db).iter() {
        let def_map = crate_def_map(db, krate);
        for (_, module) in def_map.modules(db) {
            for def in module.scope(db).declarations() {
                if let ModuleDefId::FunctionId(it) = def
                    && FunctionSignature::of(db, it).name.as_str() == name
                {
                    return it;
                }
            }
        }
    }
    panic!("no function `{name}`")
}

fn checked(name: &str) -> [(Mode, BorrowckResult); 3] {
    let fx = fixture::db(FIXTURE);
    let _ = fx.only_file();
    let db = fx.into_db();
    blaze_memo::attach(&db, || {
        let function = function(&db, name);
        [Mode::Nll, Mode::Polonius, Mode::PoloniusFlow]
            .map(|mode| (mode, borrowck_in_mode(&db, function.into(), mode)))
    })
}

fn accepted(name: &str) {
    for (mode, result) in checked(name) {
        assert_eq!(result.not_checked, None, "`{name}` in {mode:?}");
        assert_eq!(result.skipped, None, "`{name}` in {mode:?}");
        assert!(result.diagnostics.is_empty(), "`{name}` in {mode:?}: {:?}", result.diagnostics);
    }
}

#[test]
fn an_impl_trait_in_a_generic_argument_captures_only_what_its_use_lists() {
    accepted("at_the_top_in_an_invariant_type");
    accepted("nested_in_an_invariant_type");
}
