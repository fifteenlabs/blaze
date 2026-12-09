//! A pass's own table (`#[tracked(pass)]`, `blaze_memo::Pass`): what a pass asks of a `pass`
//! query is kept in the pass and freed with it; what an arena's entry or a recorder asks is
//! kept in the arena, so nothing outliving the pass names a pass entry; an entry the arena
//! holds already is the pass's answer.

#![feature(allocator_api)]

mod common;

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use blaze_memo::{Alone, Config, Database, Gid, Id, Memo, Pass, Plant, Reads, record};

use common::{CRATES, Crate, Db, LEAVES, World, new_runs, Runs};

struct TestDb {
    memo: Memo,
    pass: Option<Pass>,
    runs: Runs,
}

impl Database for TestDb {
    fn memo(&self) -> &Memo {
        &self.memo
    }

    fn pass(&self) -> Option<&Pass> {
        self.pass.as_ref()
    }
}

impl Db for TestDb {
    fn pause(&self) {}

    fn ran(&self, kind: u8, id: Gid, extra: u32) {
        *self.runs.lock().entry((kind, id, extra)).or_insert(0) += 1;
    }
}

thread_local! {
    /// Values of [`walked`] dropped on this thread: a test's own, as tests run on threads of
    /// their own (and an `Alone` flight runs every query on the asking thread).
    static DROPPED: AtomicUsize = const { AtomicUsize::new(0) };
}

fn dropped() -> usize {
    DROPPED.with(|it| it.load(Ordering::Relaxed))
}

/// A value that owns memory, as a body optimized for codegen does.
#[derive(PartialEq, Eq, Debug)]
struct Walk(Vec<u64>);

impl Drop for Walk {
    fn drop(&mut self) {
        DROPPED.with(|it| it.fetch_add(1, Ordering::Relaxed));
    }
}

const WALKED: u8 = 7;

/// A crate's leaves, owned: a `pass` query, as a codegen walk's are.
#[blaze_memo::tracked(returns(ref), owns, pass)]
fn walked(db: &dyn Db, krate: Crate) -> Walk {
    db.ran(WALKED, krate.gid(), 0);
    Walk(krate.leaves(db).iter().map(|leaf| common::value(db, *leaf)).collect())
}

/// The sum of a crate's walk: an arena's query that asks the `pass` one.
#[blaze_memo::tracked(returns(copy))]
fn walked_sum(db: &dyn Db, krate: Crate) -> u64 {
    walked(db, krate).0.iter().sum()
}

fn snapshot() -> (World, Memo) {
    let values = (0..=CRATES).map(|c| (0..LEAVES).map(|l| u64::from(c) * 10 + l as u64).collect()).collect();
    let mut world = World::new(values);
    let config =
        Config { arenas: CRATES + 1, reads: Reads::Kept, flight: Arc::new(Alone::new()), cap_bytes: u64::MAX, plant: Plant::None };
    let memo = world.first(config);
    (world, memo)
}

fn walked_in_arenas(memo: &Memo) -> usize {
    memo.arenas().map(|it| memo.entries(it, walked::KIND_NAME)).sum()
}

fn runs_of(db: &TestDb, krate: Crate) -> u32 {
    db.runs.lock().get(&(WALKED, krate.gid(), 0)).copied().unwrap_or(0)
}

/// The invariant: a `pass` query the pass asks itself (no run on the task's stack) is kept in
/// the pass, not in its key's arena, and dropping the pass drops it (its destructor runs, and
/// the arenas hold what they held before the pass). Asked again in a new pass, it runs again,
/// giving the same value.
#[test]
fn a_pass_keeps_what_it_asks_and_frees_it_when_dropped() {
    let (world, memo) = snapshot();
    let mut db = TestDb { memo, pass: None, runs: new_runs() };
    let krate = world.krate(CRATES);
    // The leaves' values in their arenas first: what a pass reads of the snapshot.
    blaze_memo::attach(&db, || common::value(&db, world.krate(CRATES).leaves(&db)[0]));
    for (round, expected_runs) in [(0, 1), (1, 2)] {
        db.pass = Some(Pass::new(&db.memo));
        let held = db.memo.held();
        let before = dropped();
        let walk = blaze_memo::attach(&db, || walked(&db, krate).0.clone());
        assert_eq!(walk, (0..LEAVES as u64).map(|l| u64::from(CRATES) * 10 + l).collect::<Vec<_>>());
        let pass = db.pass.as_ref().expect("made above");
        assert_eq!(pass.entries(walked::KIND_NAME), 1, "round {round}: the pass keeps its walk");
        assert_eq!(walked_in_arenas(&db.memo), 0, "round {round}: a pass's walk is in an arena");
        assert!(pass.held() > 0);
        if round == 1 {
            assert_eq!(db.memo.held(), held, "the arenas grew by what the pass kept for itself");
        }
        db.pass = None;
        assert_eq!(
            dropped() - before,
            1,
            "round {round}: the pass's walk was not dropped with the pass"
        );
        assert_eq!(runs_of(&db, krate), expected_runs, "each pass walks again");
    }
}

/// The invariant: an arena's entry that asks a `pass` query (its run is on the task's stack)
/// gets the entry in the query's home arena, not in the pass, so no arena's value or read list
/// names an entry the pass frees; and a pass asking it next is answered from the arena, run
/// no more. The control: asked by the pass first, it is the pass's.
#[test]
fn what_an_arena_or_a_recorder_asks_is_kept_in_the_arena() {
    let (world, memo) = snapshot();
    let mut db = TestDb { memo, pass: None, runs: new_runs() };
    db.pass = Some(Pass::new(&db.memo));
    let (first, second) = (world.krate(CRATES), world.krate(CRATES - 1));
    let pass = || db.pass.as_ref().expect("made above");
    // The control: the pass's own ask.
    blaze_memo::attach(&db, || walked(&db, first));
    assert_eq!(pass().entries(walked::KIND_NAME), 1);
    assert_eq!(walked_in_arenas(&db.memo), 0);
    // An arena's entry asking it: its home arena's.
    let sum = blaze_memo::attach(&db, || walked_sum(&db, second));
    assert_eq!(sum, (0..LEAVES as u64).map(|l| u64::from(CRATES - 1) * 10 + l).sum::<u64>());
    assert_eq!(walked_in_arenas(&db.memo), 1, "an arena's run got its walk from the pass");
    assert_eq!(pass().entries(walked::KIND_NAME), 1);
    // The pass asking it now: the arena's entry, no new run.
    blaze_memo::attach(&db, || walked(&db, second));
    assert_eq!(runs_of(&db, second), 1, "an entry the arena holds was run again in the pass");
    assert_eq!(pass().entries(walked::KIND_NAME), 1);
    // A recorder's frame (whose reads may be kept outside the memo): the arena's.
    let third = world.krate(CRATES - 2);
    let (_, rows) = record(&db.memo, || blaze_memo::attach(&db, || walked(&db, third).0.len()))
        .expect("reads kept");
    assert!(!rows.is_empty());
    assert_eq!(walked_in_arenas(&db.memo), 2, "a recorder's ask was kept in the pass");
    assert_eq!(pass().entries(walked::KIND_NAME), 1);
}

/// The invariant: without a pass, a `pass` query is any query: kept in its key's arena.
#[test]
fn without_a_pass_a_pass_query_is_its_arenas() {
    let (world, memo) = snapshot();
    let db = TestDb { memo, pass: None, runs: new_runs() };
    blaze_memo::attach(&db, || walked(&db, world.krate(1)));
    assert_eq!(walked_in_arenas(&db.memo), 1);
}
