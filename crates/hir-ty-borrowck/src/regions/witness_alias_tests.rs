//! An `async fn` that awaits a future whose `Future` impl relates its regions is `Send` as rustc
//! proves it: of the future itself, structurally. MIR lowering keeps the `.await`'s pinned
//! future as `<W<'_, '_> as IntoFuture>::IntoFuture`, and while the coroutine's witness held
//! that alias, proving `Send` of it normalized it again for the witness's placeholders, which
//! proved `W<'!1, '!2>: Future` by `impl<'a> Future for W<'a, 'a>` and so made the two
//! placeholders equal: a "higher-ranked lifetime error" at every `spawn` of the future, where
//! rustc accepts it. Fifteen's fifteen-core had eleven of them: a diesel query's
//! `.load(conn).await` is such a future (the stream it collects is mapped by a
//! `fn(TursoRow<'a>) -> ..`, which `Map: Stream` relates to the row the stream gives).

use base_db::{Db, all_crates};
use hir_def::{FunctionId, ModuleDefId, nameres::crate_def_map, signatures::FunctionSignature};
use hir_expand::fixture;

use crate::{BorrowckResult, Mode, borrowck_in_mode};

const FIXTURE: &str = r#"
//- minicore: sized, future, send, sync, pin, copy
use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll};

pub struct Equal<'a, 'b>(&'a u8, &'b u8);

impl<'a> Future for Equal<'a, 'a> {
    type Output = u8;
    fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<u8> {
        Poll::Ready(*self.0)
    }
}

pub struct Free<'a, 'b>(&'a u8, &'b u8);

impl<'a, 'b> Future for Free<'a, 'b> {
    type Output = u8;
    fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<u8> {
        Poll::Ready(*self.1)
    }
}

fn spawn<F: Future + Send + 'static>(_: F) {}

async fn awaits_equal(a: u8, b: u8) -> u8 {
    Equal(&a, &b).await
}

async fn awaits_free(a: u8, b: u8) -> u8 {
    Free(&a, &b).await
}

fn spawns_equal() {
    spawn(awaits_equal(1, 2));
}

fn spawns_free() {
    spawn(awaits_free(1, 2));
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
fn a_future_whose_future_impl_equates_its_regions_is_send_across_an_await() {
    accepted("spawns_equal");
    accepted("spawns_free");
}
