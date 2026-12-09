//! The read recorder: what a piece of work read, at item grain, for its read list.
//!
//! Off unless the snapshot was made with [`Reads::Kept`]. On, each run gathers in its own
//! frame what it read DIRECTLY: [`Read::Input`] for an input getter (and [`read`]), and for
//! each tracked query it asked, hit or run, one row: a [`Read::Query`] when the query's kind
//! is a fact boundary ([`crate::Builder::mark_boundary`]: its own list stays behind, the
//! firewall), else a reference to the asked entry (its callee list). At the run's end both
//! are sorted and deduplicated and kept with the entry, in its arena ([`Lists`]).
//!
//! The FLAT list (every input and boundary row the value depends on, through every callee
//! down to the boundaries: what [`record`] gives and an image record files) is made on demand,
//! once per entry that something asks it of ([`flat_of`]), by a walk of the callee graph that
//! visits each entry once and stops at an entry whose flat list is made, and kept with the
//! entry. It depends on the entry alone, never on who asked first. Port decision 2
//! (2026-11-13); lists made lazy 2026-11-14 (the eager form appended each callee's whole flat
//! list at every ask, and sorted it at every run's end: name resolution of `core` spent most
//! of its 80 s there).
//!
//! Cost (rule 67): an ask, hit or run, appends one row to its asker's list (the floor: the
//! asker must name what it asked); a run sorts only its own direct rows; a flat list costs a
//! walk of its entry's closure (each entry once) and a sort, at most once per entry asked for
//! one, and its rows in the entry's arena. Off: one branch per fetch and a null word per entry.

use std::{
    alloc::{Allocator, Global},
    cmp::Ordering,
    fmt,
    hash::{Hash, Hasher},
    ptr,
    sync::atomic::{AtomicPtr, Ordering as Atomic},
};

use blaze_ids::ContentId;

use crate::{
    CycleKind, Fact, Gid, Kind, Memo, Plant, Reads,
    arena::Slot,
    task,
    trie::Head,
};

/// A query's or an input's kind, as a list row names it: copied, compared and ordered by the
/// kind's name hash then its name, so a sorted list is in the same order in every process.
#[derive(Clone, Copy)]
pub struct KindId(&'static Kind);

impl KindId {
    pub const fn of(kind: &'static Kind) -> KindId {
        KindId(kind)
    }

    /// The kind's full name: `module::f`, `module::Type::method`, or a reserved name
    /// ([`AROUND_INPUTS`], [`UNTRACKED`], [`IMAGE_FACT`]).
    pub const fn name(self) -> &'static str {
        self.0.name()
    }

    pub const fn kind(self) -> &'static Kind {
        self.0
    }
}

impl PartialEq for KindId {
    /// By name, as [`Ord`] orders (a kind's name is its full path, one per kind): the pointer
    /// first, the common case.
    fn eq(&self, other: &KindId) -> bool {
        ptr::eq(self.0, other.0) || (self.0.id() == other.0.id() && self.0.name() == other.0.name())
    }
}

impl Eq for KindId {}

impl Ord for KindId {
    fn cmp(&self, other: &KindId) -> Ordering {
        (self.0.id(), self.0.name()).cmp(&(other.0.id(), other.0.name()))
    }
}

impl PartialOrd for KindId {
    fn partial_cmp(&self, other: &KindId) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Hash for KindId {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.id().hash(state);
    }
}

impl fmt::Debug for KindId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0.name())
    }
}

/// One row of a read list.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Read {
    /// A fact read directly: an input's (its kind the input's), one read around the inputs
    /// ([`read`], kind [`AROUND_INPUTS`]), an untracked read ([`read_untracked`]), or a fact a
    /// served image entry read ([`IMAGE_FACT`]).
    Input { kind: KindId, fact: Fact },
    /// A boundary query asked: its kind and its entry's id in this snapshot (the query's key,
    /// [`crate::Memo::boundary_key`] in the generated `key_of`). Valid in this snapshot only:
    /// a persisted list holds stable facts, translated before anything is filed.
    Query { kind: KindId, key: Gid },
}

/// The kind of a fact [`read`] lists without an input of its own: a record read from the
/// store, say.
pub static AROUND_INPUTS: Kind = Kind::new("blaze_memo::read", CycleKind::Panic);
/// The kind of an untracked read ([`read_untracked`]): a classifier refuses to store a list
/// holding one, so the reader is recomputed in each snapshot and never filed.
pub static UNTRACKED: Kind = Kind::new("blaze_memo::untracked", CycleKind::Panic);
/// The kind of the facts of an entry served from the crate's own image: the record's list,
/// each an input fact or a boundary query's stable fact as the image translated it.
pub static IMAGE_FACT: Kind = Kind::new("blaze_memo::image", CycleKind::Panic);

impl From<Fact> for Read {
    fn from(fact: Fact) -> Read {
        Read::Input { kind: KindId(&AROUND_INPUTS), fact }
    }
}

impl Read {
    pub const fn kind(self) -> KindId {
        match self {
            Read::Input { kind, .. } | Read::Query { kind, .. } => kind,
        }
    }

    /// Whether this row is an untracked read.
    pub fn is_untracked(self) -> bool {
        self.kind() == KindId(&UNTRACKED)
    }
}

/// The recorder is off in this snapshot ([`Reads::Off`]): nothing was listed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RecorderOff;

impl std::fmt::Display for RecorderOff {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the read recorder is off in this snapshot (`Reads::Off`): make it with `Reads::Kept`")
    }
}

/// Lists `read` as read by the current run (for a read the memo does not see: a record read
/// from the store, say). A bare [`Fact`] is a [`Read::Input`] of kind [`AROUND_INPUTS`].
pub fn read(memo: &Memo, read: impl Into<Read>) {
    task::note_fact(memo, read.into());
}

/// Lists an untracked read, `what` naming it (`"the process environment"`): something read
/// that no input covers. Its digest is the snapshot's own, so it never matches another
/// snapshot's, and a classifier refuses to store a list holding it.
pub fn read_untracked(memo: &Memo, what: &'static str) {
    let fact = Fact {
        id: ContentId::of("blaze_memo untracked read", what.as_bytes()),
        digest: ContentId::of("blaze_memo untracked epoch", &memo.snapshot_epoch().get().to_le_bytes()),
    };
    task::note_fact(memo, Read::Input { kind: KindId(&UNTRACKED), fact });
}

/// Runs `work` with the recorder off for it: nothing it reads, asks or records reaches the
/// running query's list or any [`record`] open around it (a [`record`] inside `work` still
/// gives its own rows). For bookkeeping whose reads are no part of the running query's value:
/// a span's name, a cache filing a goal. That is the caller's promise; the memo cannot check
/// it, and a value that does depend on such a read is listed without it. Borrows of the arenas
/// `work` reads are still noted (they keep values sound, not lists right).
pub fn unrecorded<T>(memo: &Memo, work: impl FnOnce() -> T) -> T {
    if memo.reads() != Reads::Kept {
        return work();
    }
    let frame = task::Run::unrecorded(memo);
    let _pushed = task::push(&frame);
    work()
}

/// Runs `work` and gives the rows it read, sorted and deduplicated, in the global heap: its
/// flat list (every input and boundary row it depends on, directly or through any query it
/// asked, hit or run, down to the boundaries).
///
/// # Errors
///
/// [`RecorderOff`] when the snapshot keeps no read lists.
pub fn record<T>(memo: &Memo, work: impl FnOnce() -> T) -> Result<(T, Vec<Read, Global>), RecorderOff> {
    record_in(memo, Global, work)
}

/// [`record`], the list in `alloc` (the task's frame, typically).
///
/// # Errors
///
/// As [`record`].
///
/// # Panics
///
/// Where `work` read one fact with two digests, directly or through what it asked: two
/// snapshots' reads mixed.
pub fn record_in<T, A: Allocator>(
    memo: &Memo,
    alloc: A,
    work: impl FnOnce() -> T,
) -> Result<(T, Vec<Read, A>), RecorderOff> {
    let (value, recorded) = record_node(memo, work)?;
    Ok((value, recorded.flat_in(memo, alloc)))
}

/// [`record`], what `work` read kept as a [`Recorded`]: the rows it read itself and through
/// the entries it asked (down to their boundaries, as a flat list), kept compact, and the
/// [`Recorded`]s of the pieces of work recorded inside it (or replayed into it,
/// [`replay_recorded`]), each named, not copied. A piece of work recorded inside another
/// is a child of it, so a nest of recorded work (the trait solver's goals, each recorded
/// inside the goal that asked it) keeps each row once, where a flat list per piece keeps each
/// row once per piece above it. An outer query run takes its rows when given one.
///
/// # Errors
///
/// [`RecorderOff`] when the snapshot keeps no read lists.
///
/// # Panics
///
/// As [`record_in`], for the rows `work` read itself.
pub fn record_node<T>(memo: &Memo, work: impl FnOnce() -> T) -> Result<(T, Recorded), RecorderOff> {
    if memo.reads() != Reads::Kept {
        return Err(RecorderOff);
    }
    let frame = task::Run::recorder(memo);
    let pushed = task::push(&frame);
    let value = work();
    let taken = frame.take_reads();
    drop(pushed);
    let recorded = Recorded::new(memo, taken);
    // An outer run read what this work read: a recorder keeps it as a child, a query's run
    // takes its rows as though read there.
    task::give_recorded(&recorded);
    Ok((value, recorded))
}

/// Makes the running work depend on `recorded` as if it had read it: the innermost recorder
/// keeps it as a child, the innermost query's run takes its rows (once a run, however many
/// times it is given). Nothing when the snapshot keeps no read lists.
pub fn replay_recorded(memo: &Memo, recorded: &Recorded) {
    if memo.reads() != Reads::Kept {
        return;
    }
    task::give_recorded(recorded);
}

/// What a piece of work recorded with [`record_node`] read: shared, and never written after
/// it is made. Its boundary rows name entries of this snapshot by id, so it is kept only in a
/// cache a later snapshot starts over or carries with their arenas (the trait solver's).
///
/// It keeps no entry's address: an entry it asked whose flat list is a few rows
/// ([`INLINE_MOST`]) gives it those rows, as most do (a solved goal asks hundreds that read a
/// few facts between them); a larger one gives it its flat list, shared ([`SharedFlat`]):
/// made once for the entry, and named, not copied, by every piece that asks it. Copied into
/// each, the flat lists of the entries the solver's goals asked (a trait's impls, read by
/// every goal of that trait) held a solved goal at about 100 KiB of rows, and the goals of
/// fifteen's slackdb, kept by its crate's solver cache and its bodies' lists, grew the heap by
/// 7 GiB in 3.5 minutes until the cold build was killed at 84 GiB, 8,692 units (bcold48).
#[derive(Clone)]
pub struct Recorded(std::sync::Arc<Node>);

pub(crate) struct Node {
    /// The input rows the work read itself or through the small entries it asked
    /// ([`INLINE_MOST`]), sorted and deduplicated.
    inputs: Box<[Read], Global>,
    /// The same rows' boundary rows, as kind and key (16 bytes a row, not a [`Read`]'s 72).
    boundaries: Box<[Boundary], Global>,
    /// The flat lists of the other entries it asked, each shared with the entry's lists and
    /// with every other piece that asked it, by address, each once.
    entries: Box<[SharedFlat], Global>,
    /// The pieces recorded or replayed inside it, each once.
    pub(crate) children: Box<[Recorded], Global>,
    /// Whether any row of it, of an entry it asked or of its children is an untracked read.
    untracked: bool,
}

impl Node {
    /// The rows it keeps itself: the input rows, then the boundary rows, sorted. Not those of
    /// its [`Node::entries`].
    pub(crate) fn rows(&self) -> impl ExactSizeIterator<Item = Read> + '_ {
        Direct { inputs: self.inputs.iter(), boundaries: self.boundaries.iter() }
    }

    /// The flat lists of the entries it asked that it names rather than copies.
    pub(crate) fn entries(&self) -> &[SharedFlat] {
        &self.entries
    }
}

/// The most rows an entry's flat list may hold for a recorded piece that asked it to copy them
/// rather than name the list: a few rows cost about what naming it does, and merge with the
/// piece's other rows (many entries reading the same fact or two).
const INLINE_MOST: usize = 4;

impl Recorded {
    /// The node of a recorder's `taken` rows and entries and its `children`: its own flat
    /// list (what it read itself and through the entries it asked), kept compact, and its
    /// children named.
    fn new(memo: &Memo, taken: task::Taken) -> Recorded {
        let mut children = taken.nodes;
        let named = |out: &mut dyn fmt::Write| {
            let _ = out.write_str("a piece of work recorded by `blaze_memo::record`");
        };
        let mut rows = taken.reads;
        // alloc: the piece's names for the larger entries it asked, kept as long as it is
        let mut entries: Vec<SharedFlat, Global> = Vec::new_in(Global);
        // The entries whose rows it copies, walked together at the end.
        let mut copied: Vec<*const Head, Global> = Vec::new_in(Global);
        for &callee in &taken.callees {
            // SAFETY: a callee outlives every entry and run that names it ([`Lists`]); this
            // run's ends here.
            let Some(lists) = (unsafe { &*callee }).lists() else { continue };
            if lists.callees().is_empty() && lists.nodes().is_empty() && lists.direct().len() <= INLINE_MOST {
                rows.extend(lists.direct());
                continue;
            }
            // SAFETY: as above.
            let named = |out: &mut dyn fmt::Write| name_entry(unsafe { &*callee }, out);
            if lists.first_asked_by_a_piece() {
                // The first piece to ask it copies its rows: an entry one piece asks (a run's
                // own entries, recorded) is listed once either way, and a shared list would
                // be a second copy of it.
                copied.push(callee);
                continue;
            }
            let shared = lists.shared(memo, &named);
            if shared.rows().len() <= INLINE_MOST {
                rows.extend(shared.rows());
            } else {
                entries.push(shared);
            }
        }
        // What the copied entries' walk reaches that other lists keep already (a made flat list,
        // a recorded piece) is named, not copied.
        let naming = Naming { entries: &mut entries, children: &mut children };
        let rows = flatten_in(memo, rows, &copied, &[], &named, Some(naming));
        entries.sort_unstable_by_key(|it| std::sync::Arc::as_ptr(&it.0));
        entries.dedup_by_key(|it| std::sync::Arc::as_ptr(&it.0));
        children.sort_unstable_by_key(Recorded::node);
        children.dedup_by_key(|it| it.node());
        let untracked = rows.iter().any(|read| read.is_untracked())
            || entries.iter().any(|it| it.untracked)
            || children.iter().any(Recorded::is_untracked);
        let split = rows.partition_point(|read| matches!(read, Read::Input { .. }));
        // alloc: the piece's own rows, kept as long as it is (a solved goal: in the solver's
        // caches)
        let boundaries: Vec<Boundary, Global> = rows[split..]
            .iter()
            .map(|read| match *read {
                Read::Query { kind, key } => Boundary { kind, key },
                Read::Input { .. } => unreachable!("a flat list is sorted: its input rows come first"),
            })
            .collect();
        let mut inputs = rows;
        inputs.truncate(split);
        Recorded(std::sync::Arc::new(Node {
            inputs: inputs.into_boxed_slice(),
            boundaries: boundaries.into_boxed_slice(),
            entries: entries.into_boxed_slice(),
            children: children.into_boxed_slice(),
            untracked,
        }))
    }

    /// Whether it read anything untracked, itself or through a child.
    pub fn is_untracked(&self) -> bool {
        self.0.untracked
    }

    pub(crate) fn node(&self) -> *const Node {
        std::sync::Arc::as_ptr(&self.0)
    }

    /// Its flat list: every input and boundary row of it, its children and every entry they
    /// asked, transitively, sorted and deduplicated. Made each time it is asked for.
    ///
    /// # Panics
    ///
    /// Where the rows hold one fact with two digests: two snapshots' reads mixed.
    pub fn flat(&self, memo: &Memo) -> Vec<Read, Global> {
        self.flat_in(memo, Global)
    }

    /// [`Recorded::flat`], in `alloc`.
    pub fn flat_in<A: Allocator>(&self, memo: &Memo, alloc: A) -> Vec<Read, A> {
        // The nodes' rows merged as they are gathered (`flatten_in`): a solved goal's nodes
        // repeat each other's rows, and gathered whole first, one goal's offer took 92 MiB
        // blocks and the heap 2 GiB in the 20 s before fifteen's cold build was killed at
        // 84 GiB (bcold46).
        flatten_in(
            memo,
            Vec::new_in(alloc),
            &[],
            std::slice::from_ref(self),
            &|out: &mut dyn fmt::Write| {
                let _ = out.write_str("a piece of work recorded by `blaze_memo::record`");
            },
            None,
        )
    }

    /// Calls `each` with it and every node below it, each once.
    pub(crate) fn each_node(&self, each: impl FnMut(&Node)) {
        each_node_of(std::slice::from_ref(self), each);
    }

    /// The heap its own node holds (its rows and children's handles), its children's nodes
    /// aside.
    pub fn own_heap_bytes(&self) -> usize {
        size_of::<Node>()
            + size_of_val(&*self.0.inputs)
            + size_of_val(&*self.0.boundaries)
            + size_of_val(&*self.0.entries)
            + size_of_val(&*self.0.children)
    }
}

/// Calls `each` with every node of `roots` and below them, each once.
pub(crate) fn each_node_of(roots: &[Recorded], mut each: impl FnMut(&Node)) {
    let mut seen: blaze_hash::HashSet<*const Node, Global> = blaze_hash::HashSet::new_in(Global);
    let mut todo: Vec<&Recorded, Global> = Vec::new_in(Global);
    todo.extend(roots.iter());
    while let Some(at) = todo.pop() {
        if !seen.insert(at.node()) {
            continue;
        }
        each(&at.0);
        todo.extend(at.0.children.iter());
    }
}

impl fmt::Debug for Recorded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Recorded")
            .field("inputs", &self.0.inputs.len())
            .field("boundaries", &self.0.boundaries.len())
            .field("entries", &self.0.entries.len())
            .field("children", &self.0.children.len())
            .finish()
    }
}

/// By the node's address: a set of them holds each once.
impl PartialEq for Recorded {
    fn eq(&self, other: &Recorded) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Recorded {}

impl Ord for Recorded {
    fn cmp(&self, other: &Recorded) -> Ordering {
        self.node().cmp(&other.node())
    }
}

impl PartialOrd for Recorded {
    fn partial_cmp(&self, other: &Recorded) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Who made a row of [`record_readers`]: the innermost tracked query whose run read it, or the
/// recorded work itself when no tracked query was running.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Reader {
    /// The work given to [`record_readers`], outside any query it asked.
    Work,
    /// The entry of a tracked query: its kind and its key's hash (the entry's trie hash; the
    /// key itself is behind the kind's typed table, which a type-erased entry cannot print).
    /// A fixpoint member reads through its head's lists, so its rows name the member asked.
    /// `at` is the entry's place in its [`Readers`]' walk: [`Readers::chain`] gives the asks
    /// from the work down to it.
    Query { kind: KindId, key_hash: u64, at: u32 },
}

/// What [`record_readers`] gives: each row with its [`Reader`], and the walk's one buffer of
/// entries, each with the entry that asked it, from which [`Readers::chain`] reads a reader's
/// path of asks.
pub struct Readers {
    /// Sorted and deduplicated by row then reader.
    pub rows: Vec<(Read, Reader), Global>,
    /// Each entry the walk reached, once: its kind and the index of the entry it was first
    /// reached from ([`ASKED_BY_WORK`] for one the work asked).
    asked: Vec<(KindId, u32), Global>,
}

/// The asker index of an entry the recorded work asked itself.
const ASKED_BY_WORK: u32 = u32::MAX;

impl Readers {
    /// The kinds on `reader`'s path of asks, innermost (the reader) first, up to the query the
    /// work asked; empty for [`Reader::Work`]. One path where several reach the entry: the one
    /// the walk met first, each step a real ask. Bounded by the walk's entries (each reached
    /// once, its asker reached before it).
    pub fn chain(&self, reader: Reader) -> impl Iterator<Item = KindId> + '_ {
        let mut at = match reader {
            Reader::Work => ASKED_BY_WORK,
            Reader::Query { at, .. } => at,
        };
        std::iter::from_fn(move || {
            let (kind, asker) = *self.asked.get(usize::try_from(at).ok()?)?;
            at = asker;
            Some(kind)
        })
    }
}

impl fmt::Display for Reader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Reader::Work => f.write_str("the recorded work"),
            Reader::Query { kind, key_hash, .. } => write!(f, "{}(key hash {key_hash:#018x})", kind.name()),
        }
    }
}

/// [`record`], each row with its [`Reader`]: the innermost tracked query whose run read it
/// (a row merged from a callee keeps the callee, not its asker). Sorted and deduplicated by
/// row then reader, so a row two entries read appears once for each. Its rows, readers
/// dropped and deduplicated, are [`record`]'s for the same run (`tests/reads.rs`).
///
/// A debugging and test surface: [`record`] pays nothing for it. The readers are not kept at
/// each read: every entry's lists already hold the rows its own run read (its direct list),
/// so this walks the callee graph as the flat list's walk does but never takes a made flat list
/// whole (that would lose who read its rows), naming each entry's direct rows by the entry.
/// Cost: a walk of the recorded work's whole closure, each entry once, keeping one
/// `(kind, asker)` pair per entry for [`Readers::chain`].
///
/// # Errors
///
/// [`RecorderOff`] when the snapshot keeps no read lists.
///
/// # Panics
///
/// When the walk reaches `u32::MAX - 1` entries.
pub fn record_readers<T>(memo: &Memo, work: impl FnOnce() -> T) -> Result<(T, Readers), RecorderOff> {
    if memo.reads() != Reads::Kept {
        return Err(RecorderOff);
    }
    let frame = task::Run::recorder(memo);
    let pushed = task::push(&frame);
    let value = work();
    let taken = frame.take_reads();
    drop(pushed);
    let mut rows: Vec<(Read, Reader), Global> = Vec::new_in(Global);
    let mut asked: Vec<(KindId, u32), Global> = Vec::new_in(Global);
    let mut seen: blaze_hash::HashSet<*const Head, Global> = blaze_hash::HashSet::new_in(Global);
    let mut todo: Vec<(*const Head, u32), Global> = Vec::new_in(Global);
    rows.extend(taken.reads.iter().map(|read| (*read, Reader::Work)));
    todo.extend(taken.callees.iter().map(|callee| (*callee, ASKED_BY_WORK)));
    // The pieces recorded inside the work keep their rows flat: they are the work's.
    each_node_of(&taken.nodes, |node| {
        rows.extend(node.rows().map(|read| (read, Reader::Work)));
        rows.extend(node.entries().iter().flat_map(|it| it.rows().map(|read| (read, Reader::Work))));
    });
    // As in `record_node`: an outer run read what this work read.
    task::give_recorded(&Recorded::new(memo, taken));
    while let Some((entry, asker)) = todo.pop() {
        if !seen.insert(entry) {
            continue;
        }
        // SAFETY: a callee outlives every entry and run that names it ([`Lists`]).
        let head = unsafe { &*entry };
        let at = u32::try_from(asked.len())
            .ok()
            .filter(|it| *it != ASKED_BY_WORK)
            .expect("record_readers: more entries than a u32 index names");
        asked.push((KindId(head.kind), asker));
        let Some(lists) = head.lists() else { continue };
        let reader = Reader::Query { kind: KindId(head.kind), key_hash: head.hash, at };
        rows.extend(lists.direct().map(|read| (read, reader)));
        each_node_of(lists.nodes(), |node| {
            rows.extend(node.rows().map(|read| (read, reader)));
            rows.extend(node.entries().iter().flat_map(|it| it.rows().map(|read| (read, reader))));
        });
        todo.extend(lists.callees().iter().map(|callee| (*callee, at)));
    }
    rows.sort_unstable();
    rows.dedup();
    Ok((value, Readers { rows, asked }))
}

/// What one entry read, under [`Reads::Kept`]: its direct rows and the entries it asked, made
/// once with the entry in its arena (`slot`), and its flat list, made at most once, on demand
/// ([`Lists::flat`]). Never written after it is made but for `flat`, set once.
///
/// Why a callee outlives every entry naming it: a callee is an entry its asker's run looked up
/// through a fetch, which noted a borrow of the callee's arena by the run's home
/// (`task::note_read_of`; the homing check there refuses a session-homed run that reads a
/// crate's arena), or it is in the same arena. [`crate::Memo::next`] drops a changed arena and,
/// to a fixpoint, every arena that borrowed from a dropped one, so an arena that holds an entry
/// holds the arenas of everything its entries name, carried or not. An entry a predecessor
/// snapshot made in a carried arena goes to that snapshot's spill table (its borrow is not
/// noted, `Slot::borrow`) and is reachable only while that snapshot, which holds every arena
/// it names, lives. A fixpoint member shares its head's lists (its head is published first,
/// `fetch::execute`): the member read its head through the cycle's path of asks, each a noted
/// borrow, so the head's arena outlives it the same way. An arena's drop frees its lists with
/// its memory, in whatever order arenas drop, and releases its counts of their flat lists and
/// pieces, which are on the global heap and kept as long as anything names them.
pub(crate) struct Lists {
    /// The arena these lists are in: where the flat list is kept when made.
    slot: *const Slot,
    /// The direct rows that are input rows, sorted, deduplicated, each fact with one digest:
    /// the rows of the direct list before its first boundary row ([`Read`] orders every
    /// [`Read::Input`] first).
    inputs: *const [Read],
    /// The direct rows that are boundary rows, sorted and deduplicated, kept as the kind and the
    /// key alone ([`Boundary`]): 16 bytes a row, not the 72 of a [`Read`], whose size is its
    /// input row's. Most direct rows are these (187 M of 213 M rows, 12.5 of 14.3 GiB, 13
    /// minutes into fifteen's cold build, when they were [`Read`]s).
    boundaries: *const [Boundary],
    /// Each entry asked that is not a boundary, once, ordered by address (only to merge
    /// duplicates: nothing is output in this order).
    callees: *const [*const Head],
    /// The recorded pieces of work (solved goals) its run was given, each once, their rows
    /// kept with them: a box in the arena, dropped with it. Null when none.
    nodes: *const Box<[Recorded], Global>,
    /// The flat list, null until made: a [`SharedFlat`]'s pointer, whose count these lists
    /// hold one of until their arena drops; [`ASKED_ONCE`] while none is made and a recorded
    /// piece asked the entry ([`Lists::first_asked_by_a_piece`]).
    flat: AtomicPtr<Flat>,
}

/// A [`Read::Query`] row as a list keeps it.
#[derive(Clone, Copy)]
struct Boundary {
    kind: KindId,
    key: Gid,
}

impl Boundary {
    fn read(self) -> Read {
        Read::Query { kind: self.kind, key: self.key }
    }
}

/// A made flat list: on the global heap, shared by the entry's lists and by every recorded
/// piece that asked the entry ([`Node::entries`]), so it lives while any of them does. Its
/// rows as a [`Node`] keeps its own: the input rows, then the boundary rows as kind and key
/// (16 bytes a row, not a [`Read`]'s 72), which are most of a flat list's.
pub(crate) struct Flat {
    inputs: Box<[Read], Global>,
    boundaries: Box<[Boundary], Global>,
    /// Whether any row is an untracked read.
    untracked: bool,
}

impl Flat {
    /// Sorted, deduplicated `rows` as a flat list keeps them.
    fn of(rows: Vec<Read, Global>) -> Flat {
        let untracked = rows.iter().any(|read| read.is_untracked());
        let split = rows.partition_point(|read| matches!(read, Read::Input { .. }));
        // alloc: the list's boundary rows, kept as long as it is
        let boundaries: Vec<Boundary, Global> = rows[split..]
            .iter()
            .map(|read| match *read {
                Read::Query { kind, key } => Boundary { kind, key },
                Read::Input { .. } => unreachable!("a flat list is sorted: its input rows come first"),
            })
            .collect();
        let mut inputs = rows;
        inputs.truncate(split);
        Flat { inputs: inputs.into_boxed_slice(), boundaries: boundaries.into_boxed_slice(), untracked }
    }

    /// Its rows, sorted: the input rows, then the boundary rows.
    pub(crate) fn rows(&self) -> FlatRows<'_> {
        FlatRows { inputs: &self.inputs, boundaries: &self.boundaries }
    }
}

/// A flat list's rows ([`Lists::flat`], [`flat_of`]): the input rows, then the boundary rows,
/// sorted and deduplicated.
#[derive(Clone, Copy)]
pub(crate) struct FlatRows<'a> {
    inputs: &'a [Read],
    boundaries: &'a [Boundary],
}

impl<'a> FlatRows<'a> {
    pub(crate) fn len(self) -> usize {
        self.inputs.len() + self.boundaries.len()
    }

    pub(crate) fn iter(self) -> Direct<'a> {
        Direct { inputs: self.inputs.iter(), boundaries: self.boundaries.iter() }
    }
}

impl<'a> IntoIterator for FlatRows<'a> {
    type Item = Read;
    type IntoIter = Direct<'a>;

    fn into_iter(self) -> Direct<'a> {
        self.iter()
    }
}

/// What [`Lists::flat`] holds while no flat list is made and a recorded piece asked the entry:
/// never a `Flat`'s address (they are aligned).
const ASKED_ONCE: *mut Flat = ptr::without_provenance_mut(1);

/// A handle on an entry's flat list ([`Lists::shared`]).
#[derive(Clone)]
pub(crate) struct SharedFlat(std::sync::Arc<Flat>);

impl std::ops::Deref for SharedFlat {
    type Target = Flat;

    fn deref(&self) -> &Flat {
        &self.0
    }
}

impl SharedFlat {
    pub(crate) fn rows(&self) -> Direct<'_> {
        self.0.rows().iter()
    }

    fn address(&self) -> *const Flat {
        std::sync::Arc::as_ptr(&self.0)
    }
}

/// Drops the count of a [`SharedFlat`] that a [`Lists`] held, as its arena drops.
///
/// # Safety
///
/// `at` is from `Arc::into_raw` of a `Flat`, whose count is released once.
unsafe fn release_flat(at: *mut u8) {
    // SAFETY: the caller's.
    drop(unsafe { std::sync::Arc::from_raw(at.cast_const().cast::<Flat>()) });
}

impl Lists {
    /// Lists of `reads` and `callees` in `slot`'s arena (`local` its allocator), or null when
    /// both are empty.
    pub(crate) fn in_arena(
        slot: &Slot,
        local: &blaze_mem::ArenaLocal<'_>,
        reads: &[Read],
        callees: &[*const Head],
        nodes: Vec<Recorded, Global>,
    ) -> *const Lists {
        if reads.is_empty() && callees.is_empty() && nodes.is_empty() {
            return ptr::null();
        }
        let split = reads.partition_point(|read| matches!(read, Read::Input { .. }));
        let (inputs, boundaries) = reads.split_at(split);
        let inputs: *const [Read] = local.alloc_slice_copy(inputs);
        let boundaries: *const [Boundary] = local.alloc_slice_fill_with(boundaries.len(), |at| match boundaries[at] {
            Read::Query { kind, key } => Boundary { kind, key },
            Read::Input { .. } => unreachable!("a direct list is sorted: its input rows come first"),
        });
        let callees: *const [*const Head] = local.alloc_slice_copy(callees);
        let nodes: *const Box<[Recorded], Global> = if nodes.is_empty() {
            ptr::null()
        } else {
            let at: *const Box<[Recorded], Global> = local.alloc(nodes.into_boxed_slice());
            // SAFETY: just placed in `slot`'s arena, listed once, never moved out.
            unsafe { slot.drop_owned(at) };
            at
        };
        local.alloc(Lists {
            slot: ptr::from_ref(slot),
            inputs,
            boundaries,
            callees,
            nodes,
            flat: AtomicPtr::new(ptr::null_mut()),
        })
    }

    /// The recorded pieces its run was given.
    pub(crate) fn nodes(&self) -> &[Recorded] {
        // SAFETY: in `slot`'s arena with these lists, dropped only with it.
        unsafe { self.nodes.as_ref() }.map_or(&[], |it| &**it)
    }

    /// The direct rows: the input rows, then the boundary rows, sorted as the run's list was.
    pub(crate) fn direct(&self) -> impl ExactSizeIterator<Item = Read> + '_ {
        // SAFETY: made in `slot`'s arena with these lists, which live as long as it.
        let (inputs, boundaries) = unsafe { (&*self.inputs, &*self.boundaries) };
        Direct { inputs: inputs.iter(), boundaries: boundaries.iter() }
    }

    pub(crate) fn callees(&self) -> &[*const Head] {
        // SAFETY: as for `direct`.
        unsafe { &*self.callees }
    }

    fn inputs(&self) -> &[Read] {
        // SAFETY: as for `direct`.
        unsafe { &*self.inputs }
    }

    fn boundaries(&self) -> &[Boundary] {
        // SAFETY: as for `direct`.
        unsafe { &*self.boundaries }
    }

    /// The flat list if made.
    fn made(&self) -> Option<&Flat> {
        let flat = self.flat.load(Atomic::Acquire);
        // SAFETY: a published `Flat`, whose count these lists hold until their arena drops.
        (flat != ASKED_ONCE).then(|| unsafe { flat.as_ref() }).flatten()
    }

    /// Whether this is the first recorded piece to ask the entry (none made its flat list
    /// yet): it copies the rows, and the next one shares a flat list made for every piece
    /// after it ([`Lists::shared`]). So an entry k pieces ask costs at most twice its flat
    /// list and a handle a piece, never k copies of it, and one asked once is never made a
    /// list of its own.
    fn first_asked_by_a_piece(&self) -> bool {
        self.flat.compare_exchange(ptr::null_mut(), ASKED_ONCE, Atomic::AcqRel, Atomic::Acquire).is_ok()
    }

    /// The flat list: every input and boundary row of these lists and of every callee's,
    /// transitively, sorted and deduplicated; `named` names the entry for a refusal. With no
    /// callees and no pieces it is the direct list; else it is made at the first ask
    /// ([`Lists::shared`]) and kept.
    ///
    /// # Panics
    ///
    /// Where the rows hold one fact with two digests: two snapshots' reads mixed.
    pub(crate) fn flat(&self, memo: &Memo, named: &dyn Fn(&mut dyn fmt::Write)) -> FlatRows<'_> {
        if let Some(made) = self.made() {
            return made.rows();
        }
        if self.callees().is_empty() && self.boundaries().is_empty() && self.nodes().is_empty() {
            return FlatRows { inputs: self.inputs(), boundaries: &[] };
        }
        self.shared(memo, named);
        self.made().expect("`shared` publishes the flat list").rows()
    }

    /// The flat list ([`Lists::flat`]) as a handle that keeps it: made at the first ask and
    /// kept, these lists holding one count of it until their arena drops. Two tasks asking at
    /// once may both make it, and the first published is kept (the same rows: the list is a
    /// function of the entry); the other is dropped.
    ///
    /// # Panics
    ///
    /// As [`Lists::flat`].
    pub(crate) fn shared(&self, memo: &Memo, named: &dyn Fn(&mut dyn fmt::Write)) -> SharedFlat {
        let mut seen = self.flat.load(Atomic::Acquire);
        if !seen.is_null() && seen != ASKED_ONCE {
            // SAFETY: published from `Arc::into_raw`; these lists hold a count of it, so it is
            // alive while they are.
            unsafe { std::sync::Arc::increment_strong_count(seen) };
            // SAFETY: the count just taken.
            return SharedFlat(unsafe { std::sync::Arc::from_raw(seen) });
        }
        let mut rows = Vec::new_in(Global);
        rows.extend(self.direct());
        let rows = flatten_in(memo, rows, self.callees(), self.nodes(), named, None);
        let flat = std::sync::Arc::new(Flat::of(rows));
        let raw = std::sync::Arc::into_raw(flat.clone()).cast_mut();
        let published = loop {
            match self.flat.compare_exchange(seen, raw, Atomic::AcqRel, Atomic::Acquire) {
                Ok(_) => break Ok(()),
                // A piece marked it asked meanwhile: still none made.
                Err(now) if now.is_null() || now == ASKED_ONCE => seen = now,
                Err(theirs) => break Err(theirs),
            }
        };
        match published {
            Ok(()) => {
                // SAFETY: the lists' own arena, alive while the lists are.
                let slot = unsafe { &*self.slot };
                // The count `raw` holds, released once, as the arena drops.
                slot.drop_with(raw.cast(), release_flat);
                SharedFlat(flat)
            }
            Err(theirs) => {
                // SAFETY: `raw` was not published: its count is released here, once.
                unsafe { release_flat(raw.cast()) };
                // SAFETY: as for a made one above.
                unsafe { std::sync::Arc::increment_strong_count(theirs) };
                // SAFETY: the count just taken.
                SharedFlat(unsafe { std::sync::Arc::from_raw(theirs) })
            }
        }
    }
}

/// [`Lists::direct`]'s iterator.
pub(crate) struct Direct<'a> {
    inputs: std::slice::Iter<'a, Read>,
    boundaries: std::slice::Iter<'a, Boundary>,
}

impl Iterator for Direct<'_> {
    type Item = Read;

    fn next(&mut self) -> Option<Read> {
        self.inputs.next().copied().or_else(|| self.boundaries.next().map(|it| it.read()))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.inputs.len() + self.boundaries.len();
        (len, Some(len))
    }
}

impl ExactSizeIterator for Direct<'_> {}

/// The flat list of the entry `head` starts ([`Lists::flat`]); empty when it read nothing.
pub(crate) fn flat_of<'a>(memo: &Memo, head: &'a Head) -> FlatRows<'a> {
    let Some(lists) = head.lists() else { return FlatRows { inputs: &[], boundaries: &[] } };
    lists.flat(memo, &|out: &mut dyn fmt::Write| name_entry(head, out))
}

/// An entry as a refusal names it when its key's type is not known here: its kind and its
/// key's hash.
fn name_entry(head: &Head, out: &mut dyn fmt::Write) {
    let _ = write!(out, "an entry of {} (key hash {:#018x})", head.kind.name(), head.hash);
}

/// `rows` (the direct rows of whose list it is) and the direct rows of every entry reachable
/// through `callees`, each entry visited once (and none below an entry whose flat list is made:
/// that list is taken whole), sorted and deduplicated, in `rows`' allocator. The walk's own scratch (the visited set and the stack) is on the
/// global heap and freed at its end. Bounded: each entry is pushed once per row naming it and
/// expanded once.
///
/// # Panics
///
/// As [`Lists::flat`]; `named` names whose rows they are.
/// Below this many rows a flat list in the making is left as gathered until its end.
const FLAT_COMPACT_FROM: usize = 1 << 12;

/// Where a recorded piece's walk of the entries it copies ([`Recorded::new`]) names what other
/// lists keep already, rather than copying their rows: an entry's made flat list (of more than
/// [`INLINE_MOST`] rows) among the piece's entries, a recorded piece among its children. Its
/// flat list is the same: theirs are in it either way. Copied, a goal's node took in the
/// whole flat lists of entries other goals had made (19.8 M rows of 104 M in fifteen's slackdb
/// --tests, s65), each again in every goal whose copied entries reached it.
struct Naming<'a> {
    entries: &'a mut Vec<SharedFlat, Global>,
    children: &'a mut Vec<Recorded, Global>,
}

fn flatten_in<A: Allocator>(
    memo: &Memo,
    mut rows: Vec<Read, A>,
    callees: &[*const Head],
    nodes: &[Recorded],
    named: &dyn Fn(&mut dyn fmt::Write),
    mut naming: Option<Naming<'_>>,
) -> Vec<Read, A> {
    // The recorded pieces reached, from `nodes` and the entries' lists: their rows are added
    // once each, after the walk.
    let mut pieces: Vec<Recorded, Global> = Vec::new_in(Global);
    pieces.extend_from_slice(nodes);
    if !callees.is_empty() {
        let mut seen: blaze_hash::HashSet<*const Head, Global> = blaze_hash::HashSet::new_in(Global);
        let mut todo: Vec<*const Head, Global> = Vec::new_in(Global);
        todo.extend_from_slice(callees);
        // The entries' direct lists repeat each other's rows (a crate's boundaries, asked by
        // each of its callers), so the rows are merged whenever they doubled, as a run's are
        // (`task::Set`): they hold about twice the distinct rows, not every entry's list.
        let mut compact_at = rows.len().max(FLAT_COMPACT_FROM) * 2;
        while let Some(at) = todo.pop() {
            if rows.len() >= compact_at {
                rows.sort_unstable();
                rows.dedup();
                compact_at = (rows.len() * 2).max(FLAT_COMPACT_FROM);
            }
            if !seen.insert(at) {
                if memo.plant() == Plant::FlattenStopsAtRevisit {
                    break;
                }
                continue;
            }
            // SAFETY: a callee outlives every entry and run that names it ([`Lists`]).
            let head = unsafe { &*at };
            let Some(lists) = head.lists() else { continue };
            if let Some(made) = lists.made() {
                match naming.as_mut() {
                    Some(naming) if made.rows().len() > INLINE_MOST => {
                        let entry = |out: &mut dyn fmt::Write| name_entry(head, out);
                        naming.entries.push(lists.shared(memo, &entry));
                    }
                    _ => rows.extend(made.rows()),
                }
                continue;
            }
            rows.extend(lists.direct());
            todo.extend_from_slice(lists.callees());
            match naming.as_mut() {
                Some(naming) => naming.children.extend_from_slice(lists.nodes()),
                None => pieces.extend_from_slice(lists.nodes()),
            }
        }
    }
    let mut compact_at = rows.len().max(FLAT_COMPACT_FROM) * 2;
    // The entries' flat lists the pieces name, each taken once however many pieces name it.
    let mut taken: blaze_hash::HashSet<*const Flat, Global> = blaze_hash::HashSet::new_in(Global);
    each_node_of(&pieces, |node| {
        rows.extend(node.rows());
        for entry in node.entries() {
            if taken.insert(entry.address()) {
                rows.extend(entry.rows());
            }
        }
        if rows.len() >= compact_at {
            rows.sort_unstable();
            rows.dedup();
            compact_at = (rows.len() * 2).max(FLAT_COMPACT_FROM);
        }
    });
    rows.sort_unstable();
    rows.dedup();
    one_digest_each(&rows, named);
    rows
}

/// Refuses sorted, deduplicated `rows` that hold one fact (of one input kind) with two digests,
/// `named` naming whose they are: inputs are fixed for a snapshot, so that is two snapshots'
/// reads mixed. Untracked reads are exempt (each is its snapshot's own).
pub(crate) fn one_digest_each(rows: &[Read], named: &dyn Fn(&mut dyn fmt::Write)) {
    for pair in rows.windows(2) {
        if let (Read::Input { kind: a, fact: x }, Read::Input { kind: b, fact: y }) = (pair[0], pair[1])
            && a == b
            && x.id == y.id
            && a.name() != UNTRACKED.name()
        {
            let mut name = String::new();
            named(&mut name);
            panic!(
                "{name} read fact {:?} with two digests ({:?} and {:?}) in one snapshot",
                x.id, x.digest, y.digest
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use blaze_ids::ContentId;
    use blaze_mem::Tag;

    use super::{AROUND_INPUTS, Fact, KindId, Lists, Read};
    use crate::{ArenaId, CycleKind, Gid, Kind, arena::Slot, arena::with_local};

    static BOUNDARY: Kind = Kind::new("blaze_memo::record::tests::boundary", CycleKind::Panic);

    /// A made flat list keeps its boundary rows as its entry's lists do, at 16 bytes each, and
    /// gives back every row, in order. Kept as [`Read`]s (72 bytes), flat lists made for the
    /// solver's goals and the bodies they read (`Lists::shared`) held about 1 GiB of the heap
    /// fifteen's slackdb codegen grew by (s62).
    #[test]
    fn a_flat_list_keeps_its_boundary_rows_in_the_size_of_their_kind_and_key() {
        const BOUNDARIES: u32 = 10_000;
        let mut reads: Vec<Read> = (0..4_u8)
            .map(|at| {
                let fact = Fact { id: ContentId([at; 32]), digest: ContentId([at + 1; 32]) };
                Read::Input { kind: KindId(&AROUND_INPUTS), fact }
            })
            .collect();
        reads.extend((0..BOUNDARIES).map(|at| Read::Query {
            kind: KindId(&BOUNDARY),
            key: Gid::in_arena(ArenaId::new(2, 0), at),
        }));
        reads.sort_unstable();
        let flat = super::Flat::of(reads.clone());
        assert!(flat.rows().iter().eq(reads.iter().copied()), "the rows read back as given, in order");
        assert_eq!(flat.rows().len(), reads.len());
        let held = size_of_val(&*flat.inputs) + size_of_val(&*flat.boundaries);
        assert_eq!(held, BOUNDARIES as usize * 16 + 4 * size_of::<Read>());
    }

    /// A list of what a run read directly, as a codegen run's is (a few input rows, thousands of
    /// boundaries asked): kept as it was given, in order, and its boundary rows at 16 bytes each,
    /// not a [`Read`]'s 72. Kept as [`Read`]s, boundary rows were 12.5 of the 14.3 GiB the read
    /// lists held 13 minutes into fifteen's cold build.
    #[test]
    fn a_list_of_boundary_rows_keeps_each_in_the_size_of_its_kind_and_key() {
        const BOUNDARIES: u32 = 10_000;
        let slot = Slot::new(ArenaId::new(1, 0), Tag::Query, 0, 64);
        let mut reads: Vec<Read> = (0..4_u8)
            .map(|at| {
                let fact = Fact { id: ContentId([at; 32]), digest: ContentId([at + 1; 32]) };
                Read::Input { kind: KindId(&AROUND_INPUTS), fact }
            })
            .collect();
        reads.extend((0..BOUNDARIES).map(|at| Read::Query {
            kind: KindId(&BOUNDARY),
            key: Gid::in_arena(ArenaId::new(2, 0), at),
        }));
        reads.sort_unstable();
        let before = slot.allocated();
        let lists = with_local(&slot, |local| Lists::in_arena(&slot, local, &reads, &[], Vec::new_in(std::alloc::Global)));
        let taken = slot.allocated() - before;
        // SAFETY: just made in `slot`'s arena, which lives to the end of the test.
        let lists = unsafe { &*lists };
        assert!(lists.direct().eq(reads.iter().copied()), "the direct rows read back as given, in order");
        assert_eq!(lists.direct().len(), reads.len());
        let most = BOUNDARIES as usize * 16 + 4 * size_of::<Read>() + (128 << 10);
        assert!(
            taken <= most,
            "{taken} bytes of the arena for {BOUNDARIES} boundary rows and 4 input rows: at most {most}"
        );
    }
}
