//! A list of reads holds about its distinct rows, whatever was appended to it (2026-11-23):
//! a run's own list as rows are replayed into it many times over (a solved goal's reads at
//! each cache hit), a flat list in the making as it gathers its callees' direct lists, which
//! repeat each other's rows, and a nest of recorded pieces of work kept each (the trait
//! solver's goals, each recorded inside the goal that asked it), which keeps each row once,
//! not once per piece above it. Each case measures the global heap the work grew to with a
//! counting allocator: a list that keeps every row appended grows to tens of MiB here.

#![feature(allocator_api)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use blaze_ids::ContentId;
use blaze_mem::Tag;
use blaze_memo::{Alone, Config, Database, Fact, Memo, Plant, Read, Reads, Recorded, record, record_node, replay_recorded};

/// The system's allocator, counting the bytes live and the most that were.
struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call is the system allocator's, the counts aside.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's.
        let at = unsafe { System.alloc(layout) };
        if !at.is_null() {
            let live = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(live, Ordering::Relaxed);
        }
        at
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: the caller's.
        unsafe { System.dealloc(at, layout) }
    }

    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller's.
        let moved = unsafe { System.realloc(at, layout, size) };
        if !moved.is_null() {
            LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
            let live = LIVE.fetch_add(size, Ordering::Relaxed) + size;
            PEAK.fetch_max(live, Ordering::Relaxed);
        }
        moved
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// One case measures at a time: the counts are the process's.
static MEASURING: Mutex<()> = Mutex::new(());

/// Holds the counts for one test: each test takes it first, so no other test allocates while
/// it measures.
fn alone() -> std::sync::MutexGuard<'static, ()> {
    MEASURING.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// What `work` grew the global heap to, past what was live before it, and its value.
fn grown<T>(work: impl FnOnce() -> T) -> (usize, T) {
    let before = LIVE.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let value = work();
    (PEAK.load(Ordering::Relaxed).saturating_sub(before), value)
}

struct Db {
    memo: Memo,
}

impl Database for Db {
    fn memo(&self) -> &Memo {
        &self.memo
    }
}

fn db() -> Db {
    let mut builder = Memo::builder(Config {
        arenas: 1,
        reads: Reads::Kept,
        flight: Arc::new(Alone::new()),
        cap_bytes: u64::MAX,
        plant: Plant::None,
    });
    builder.arena(0, Tag::Query);
    Db { memo: builder.build() }
}

fn fact(n: u32) -> Fact {
    Fact {
        id: ContentId::of("blaze-memo repeated reads test fact", &n.to_le_bytes()),
        digest: ContentId::of("blaze-memo repeated reads test digest", &n.to_le_bytes()),
    }
}

/// Distinct facts a case reads.
const FACTS: u32 = 64;
/// How many times a case reads each.
const TIMES: u32 = 20_000;
/// The most a case may grow the heap: a few times the distinct rows, nowhere near the
/// `FACTS * TIMES` rows (88 MiB of `Read`s) appended.
const MOST: usize = 8 << 20;

fn read_each_many_times(db: &Db) {
    for _ in 0..TIMES {
        for n in 0..FACTS {
            blaze_memo::read(db.memo(), fact(n));
        }
    }
}

#[blaze_memo::tracked(returns(copy))]
fn replays(db: &dyn Database, salt: u32) -> u32 {
    for _ in 0..TIMES {
        for n in 0..FACTS {
            blaze_memo::read(db.memo(), fact(n));
        }
    }
    salt
}

#[blaze_memo::tracked(returns(copy))]
fn leaf(db: &dyn Database, at: u32) -> u32 {
    for n in 0..512 {
        blaze_memo::read(db.memo(), fact(n));
    }
    at
}

/// Records `work` and checks it read the facts `0..facts`, each once.
fn recorded_facts(db: &Db, facts: u32, work: impl FnOnce()) -> usize {
    let ((), rows) = record(db.memo(), work).expect("the recorder is on");
    let listed: std::collections::BTreeSet<Fact> = rows
        .iter()
        .map(|row| match row {
            Read::Input { fact, .. } => *fact,
            Read::Query { .. } => panic!("no boundary was asked, yet {row:?} is listed"),
        })
        .collect();
    assert_eq!(listed, (0..facts).map(fact).collect(), "the facts read are listed");
    assert_eq!(rows.len(), facts as usize, "each fact read listed once");
    rows.len()
}

/// The rows a recorded piece of work reads are merged as they come: 1.28 M reads of 64
/// facts keep 64 rows (and a few times as many while they come), not 1.28 M.
#[test]
fn a_recorders_list_of_one_fact_read_many_times_holds_it_about_once() {
    let _alone = alone();
    let db = db();
    let (bytes, _) = grown(|| recorded_facts(&db, FACTS, || read_each_many_times(&db)));
    assert!(bytes <= MOST, "{bytes} bytes of heap for {FACTS} facts read {TIMES} times each: at most {MOST}");
}

/// The same within a query's run, whose own list is kept with its entry.
#[test]
fn a_runs_list_of_one_fact_read_many_times_holds_it_about_once() {
    let _alone = alone();
    let db = db();
    let (bytes, _) = grown(|| recorded_facts(&db, FACTS, || _ = replays(&db, 1)));
    assert!(bytes <= MOST, "{bytes} bytes of heap for a run's {FACTS} facts read {TIMES} times each: at most {MOST}");
}

/// A flat list gathered from 4,000 entries that each read the same 512 facts merges their
/// rows as it goes: it holds 512 rows (and a few times as many), not 2 M.
#[test]
fn a_flat_list_of_entries_that_read_the_same_facts_holds_each_about_once() {
    let _alone = alone();
    const LEAVES: u32 = 4_000;
    let db = db();
    for at in 0..LEAVES {
        leaf(&db, at);
    }
    let (bytes, _) = grown(|| {
        recorded_facts(&db, 512, || {
            for at in 0..LEAVES {
                leaf(&db, at);
            }
        })
    });
    assert!(bytes <= MOST, "{bytes} bytes of heap to flatten {LEAVES} entries of the same 512 facts: at most {MOST}");
}

/// Pieces of work recorded inside each other, 200 deep, each reading 200 facts of its own and
/// each kept (as the trait solver keeps every goal it solved, with its reads): the nest keeps
/// each row once, 40,000 rows, not once per piece above it (4 M rows, 290 MB of `Read`s).
/// The outermost piece still lists every row below it, and a query's run given it many times
/// takes each row once.
#[test]
fn recorded_pieces_nested_inside_each_other_keep_each_row_once() {
    let _alone = alone();
    const DEPTH: u32 = 200;
    const OWN: u32 = 200;
    fn nest(db: &Db, depth: u32, kept: &mut Vec<Recorded>) {
        let ((), recorded) = record_node(db.memo(), || {
            for n in 0..OWN {
                blaze_memo::read(db.memo(), fact(depth * OWN + n));
            }
            if depth + 1 < DEPTH {
                nest(db, depth + 1, kept);
            }
        })
        .expect("the recorder is on");
        kept.push(recorded);
    }
    let db = db();
    let (bytes, kept) = grown(|| {
        let mut kept = Vec::new();
        nest(&db, 0, &mut kept);
        kept
    });
    let rows = (DEPTH * OWN) as usize;
    let most = 2 * rows * size_of::<Read>() + (1 << 20);
    assert!(bytes <= most, "{bytes} bytes of heap for {DEPTH} nested pieces of {OWN} rows each, all kept: at most {most}");
    let outermost = kept.last().expect("the outermost piece is kept last");
    assert_eq!(outermost.flat(db.memo()).len(), rows, "the outermost piece lists every row below it");
    let (bytes, ()) = grown(|| {
        recorded_facts(&db, DEPTH * OWN, || {
            _ = given_many_times(&db, outermost);
        });
    });
    let most = 4 * rows * size_of::<Read>() + (1 << 20);
    assert!(bytes <= most, "{bytes} bytes of heap for a run given the nest 1,000 times: at most {most}");
}

std::thread_local! {
    static GIVEN: std::cell::RefCell<Option<Recorded>> = const { std::cell::RefCell::new(None) };
}

#[blaze_memo::tracked(returns(copy))]
fn replays_given(db: &dyn Database, times: u32) -> u32 {
    let recorded = GIVEN.with_borrow(|it| it.clone().expect("a piece to replay"));
    for _ in 0..times {
        replay_recorded(db.memo(), &recorded);
    }
    times
}

fn given_many_times(db: &Db, recorded: &Recorded) -> u32 {
    GIVEN.set(Some(recorded.clone()));
    let times = replays_given(db, 1_000);
    GIVEN.set(None);
    times
}

#[blaze_memo::tracked(returns(copy))]
fn reads_one_fact(db: &dyn Database, at: u32) -> u32 {
    blaze_memo::read(db.memo(), fact(0));
    at
}

/// 5,000 recorded pieces that each ask the same 300 entries, which read one fact between
/// them, each piece kept (as a solved goal is): a piece keeps that one row, not the 300
/// entries it asked (12 MB of entry addresses in all, as the solver's caches held 9.7 GiB of
/// them 30 minutes into fifteen's cold build, bcold42).
#[test]
fn a_recorded_piece_keeps_the_rows_its_entries_read_not_the_entries() {
    let _alone = alone();
    const PIECES: u32 = 5_000;
    const ASKED: u32 = 300;
    let db = db();
    for at in 0..ASKED {
        reads_one_fact(&db, at);
    }
    let (bytes, kept) = grown(|| {
        (0..PIECES)
            .map(|_| {
                record_node(db.memo(), || {
                    for at in 0..ASKED {
                        reads_one_fact(&db, at);
                    }
                })
                .expect("the recorder is on")
                .1
            })
            .collect::<Vec<Recorded>>()
    });
    assert_eq!(kept[0].flat(db.memo()), [Read::from(fact(0))], "a piece lists the one fact its entries read");
    let most = 6 << 20;
    assert!(bytes <= most, "{bytes} bytes of heap for {PIECES} kept pieces of {ASKED} entries asked: at most {most}");
}

std::thread_local! {
    static BIG: std::cell::RefCell<Option<Recorded>> = const { std::cell::RefCell::new(None) };
}

#[blaze_memo::tracked(returns(copy))]
fn solves_through_the_big_piece(db: &dyn Database, at: u32) -> u32 {
    let recorded = BIG.with_borrow(|it| it.clone().expect("a piece to replay"));
    replay_recorded(db.memo(), &recorded);
    at
}

/// 2,000 entries whose runs were each given the same recorded piece of 2,000 rows (a solved
/// goal hit by each body that needs it): each entry's lists name the piece, they do not copy
/// its rows (2,000 x 2,000 rows, 288 MB of the arena, as borrowck's lists held 48 M rows of
/// replayed goals 7,600 units into fifteen's cold build). Each entry still lists every row.
#[test]
fn entries_given_one_recorded_piece_name_it_and_keep_its_rows_once() {
    let _alone = alone();
    const ENTRIES: u32 = 2_000;
    const ROWS: u32 = 2_000;
    let db = db();
    let ((), big) = record_node(db.memo(), || {
        for n in 0..ROWS {
            blaze_memo::read(db.memo(), fact(n));
        }
    })
    .expect("the recorder is on");
    BIG.set(Some(big));
    let before = db.memo().held();
    for at in 0..ENTRIES {
        solves_through_the_big_piece(&db, at);
    }
    let held = db.memo().held() - before;
    let most = 4 << 20;
    assert!(held <= most, "{held} bytes of arena for {ENTRIES} entries given one piece of {ROWS} rows: at most {most}");
    let ((), rows) = record(db.memo(), || _ = solves_through_the_big_piece(&db, ENTRIES - 1)).expect("on");
    assert_eq!(rows.len(), ROWS as usize, "an entry given the piece lists its rows");
    BIG.set(None);
}

/// A piece with 2,000 children that each read the same 512 facts: its flat list merges their
/// rows as it gathers them, holding about the 512 distinct ones, not the 1 M gathered (a solved
/// goal offered to the goal store took 92 MiB blocks this way in fifteen's cold build).
#[test]
fn a_flat_list_of_pieces_that_read_the_same_facts_holds_each_about_once() {
    let _alone = alone();
    const CHILDREN: u32 = 2_000;
    let db = db();
    let ((), outer) = record_node(db.memo(), || {
        for _ in 0..CHILDREN {
            record_node(db.memo(), || {
                for n in 0..512 {
                    blaze_memo::read(db.memo(), fact(n));
                }
            })
            .expect("the recorder is on");
        }
    })
    .expect("the recorder is on");
    let (bytes, rows) = grown(|| outer.flat(db.memo()));
    assert_eq!(rows.len(), 512, "each fact listed once");
    assert!(bytes <= MOST, "{bytes} bytes of heap to flatten {CHILDREN} pieces of the same 512 facts: at most {MOST}");
}

/// How many facts [`wide`] reads.
const WIDE: u32 = 1_000;

#[blaze_memo::tracked(returns(copy))]
fn wide(db: &dyn Database, at: u32) -> u32 {
    for n in 0..WIDE {
        blaze_memo::read(db.memo(), fact(n));
    }
    at
}

#[blaze_memo::tracked(returns(copy))]
fn through_wide(db: &dyn Database, at: u32) -> u32 {
    wide(db, 0) + at
}

std::thread_local! {
    static PIECES: std::cell::RefCell<Vec<Recorded>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[blaze_memo::tracked(returns(copy))]
fn solves_through_every_piece(db: &dyn Database, at: u32) -> u32 {
    PIECES.with_borrow(|pieces| {
        for piece in pieces {
            replay_recorded(db.memo(), piece);
        }
    });
    at
}

/// 2,000 recorded pieces that each ask the same two entries, which read 1,000 facts between
/// them, and read one fact of their own, each piece kept (as the trait solver keeps every goal
/// it solved, each asking the same impls of its trait): a piece names the entries' flat list,
/// made once and shared, and does not copy its 1,000 rows (2,000 x 72 KB, 144 MB; the goals of
/// fifteen's slackdb held about 100 KiB of rows each this way and grew the heap by 7 GiB in 3.5
/// minutes, bcold48). Each piece, and an entry given all of them, still lists every row once.
#[test]
fn recorded_pieces_that_ask_one_wide_entry_share_its_flat_list() {
    let _alone = alone();
    const PIECES_KEPT: u32 = 2_000;
    let db = db();
    let (bytes, kept) = grown(|| {
        (0..PIECES_KEPT)
            .map(|at| {
                record_node(db.memo(), || {
                    wide(&db, 0);
                    through_wide(&db, 1);
                    blaze_memo::read(db.memo(), fact(WIDE + at));
                })
                .expect("the recorder is on")
                .1
            })
            .collect::<Vec<Recorded>>()
    });
    let most = 6 << 20;
    assert!(
        bytes <= most,
        "{bytes} bytes of heap for {PIECES_KEPT} kept pieces asking entries of {WIDE} facts: at most {most}"
    );
    let rows = kept[7].flat(db.memo());
    let expected: Vec<Read> = {
        let mut it: Vec<Read> = (0..WIDE).chain([WIDE + 7]).map(|n| Read::from(fact(n))).collect();
        it.sort_unstable();
        it
    };
    assert_eq!(rows, expected, "a piece lists its own fact and every fact its entries read, once");
    PIECES.set(kept);
    let ((), rows) = record(db.memo(), || _ = solves_through_every_piece(&db, 0)).expect("on");
    assert_eq!(rows.len(), (WIDE + PIECES_KEPT) as usize, "an entry given every piece lists each row once");
    PIECES.set(Vec::new());
}

/// 2,000 recorded pieces that each ask an entry of their own (the first to ask it, so the piece
/// takes its rows rather than a shared list of it), each of which asks one wide entry whose
/// flat list another piece already had made: a piece names that list, and does not copy its
/// 1,000 rows (2,000 x 72 KB, 144 MB; copied, the goals' nodes held 19.8 M rows of made lists
/// in fifteen's slackdb --tests, s65). Each piece still lists every row once.
#[test]
fn a_piece_names_a_made_flat_list_its_own_entries_reach() {
    let _alone = alone();
    const PIECES_KEPT: u32 = 2_000;
    let db = db();
    // Two pieces ask `wide`: the second has its flat list made, shared.
    for _ in 0..2 {
        record_node(db.memo(), || _ = wide(&db, 0)).expect("the recorder is on");
    }
    let (bytes, kept) = grown(|| {
        (0..PIECES_KEPT)
            .map(|at| {
                record_node(db.memo(), || _ = through_wide(&db, 100 + at)).expect("the recorder is on").1
            })
            .collect::<Vec<Recorded>>()
    });
    let most = 6 << 20;
    assert!(
        bytes <= most,
        "{bytes} bytes of heap for {PIECES_KEPT} kept pieces whose own entries reach a made list of {WIDE} rows: at most {most}"
    );
    let rows = kept[7].flat(db.memo());
    let mut expected: Vec<Read> = (0..WIDE).map(|n| Read::from(fact(n))).collect();
    expected.sort_unstable();
    assert_eq!(rows, expected, "a piece lists every fact its entry reaches, once");
}
