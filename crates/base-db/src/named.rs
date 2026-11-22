//! Every path any source root has named, across source roots: where `Db::resolve_path` looks
//! when the anchor's own source root lacks a path. rustc reads a `#[path]` module or an `include!` anywhere on disk, while v2 gives each
//! package its own source root, so a member's `#[path = "../shared/m.rs"]` names a file of
//! another root.
//!
//! A lookup is tracked as reads of inputs, never a quiet miss and never a look at the disk:
//! - on a miss, the paths [`PathBucket`] of the path, whose content ID is of the set of paths
//!   named in it, so a lookup that found nothing runs again once a source root names the path;
//! - on a hit, the moves bucket of the path, whose content ID counts the paths of the bucket
//!   given another file, and the file's [`FileSourceRootInput`](crate::FileSourceRootInput)
//!   and its source root's file set, so the path given another file or an edit of that root
//!   (the file taken out, or given another path) reruns the reader; the file's text is read by
//!   the reader itself. A hit reads no paths bucket: a new path named anywhere moves nothing
//!   it read.
//!
//! The table behind it is [`Table`]: a lookup is acquire loads, with no lock and nothing
//! written (docs/v2/plan/design/concurrency.md). Only the setters of [`Files`](crate::Files)
//! write it, in an edit.
//!
//! The inputs are two open arenas' of their own, each borrowing only the session: the paths
//! buckets (`world::NAMED_ARENA`, [`Named::make`]), read by misses, and the moves buckets
//! (`world::NAMED_MOVES_ARENA`, [`Named::make_moves`]), read by hits. Each arena's handles are
//! kept in the snapshot's table (`Table::named_input`, `Table::moves_input`), as the crate
//! list's are, and so is the table itself (`Table::named_table`), which a hit reads with no
//! input read. A setter whose paths moved a bucket marks that bucket's arena
//! ([`Named::publish`]), which is then made again. Cost (rule 67): a path named is a table
//! insert and an `O(1)` sum; a paths bucket that moved drops the paths arena and so the misses
//! that read one (each borrowed it) and their borrowers; a moves bucket that moved, the hits.
//! Two arenas because a hit is common where a new path is cheap to name: std's `#[path]`
//! modules across roots hit, so while one arena held both, every crate (each depends on
//! `core`) was made again at each build script's `OUT_DIR`, and while the buckets were the
//! session's, every arena was.
//!
//! The table is shared by every snapshot and written in place: a reader of an older snapshot
//! that looks a path up sees the file the newest setter gave it, and the bucket its snapshot
//! has. The bucket a reader reads is its snapshot's, so a lookup that found nothing still
//! reruns at the next snapshot whose bucket moved.

use std::{
    fmt,
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
};

use crate::{FileId, VfsPath};
use blaze_ids::{ContentId, Hasher};
use blaze_memo::{Fact, Inputs};
use blaze_mem::{Frame, scratch};
use std::alloc::Global;

use crate::{Db, InputId, SourceRoot, content, table::Table, world::facts};

/// The domain of a paths bucket's fact id: of its number.
const BUCKET_FACT_DOMAIN: &str = "blaze v2 named paths bucket fact 1";

/// The domain of a moves bucket's fact id: of its number.
const MOVES_FACT_DOMAIN: &str = "blaze v2 named moves bucket fact 1";

/// A moves bucket's content ID is of how many times a path of it was given another file (8
/// bytes, little-endian).
pub const NAMED_MOVES_DOMAIN: &str = "blaze v2 named moves bucket 1";

pub(crate) const BUCKETS: usize = 64;

/// A paths bucket's content ID is of the paths named in it: how many (8 bytes,
/// little-endian), then the lane-wise wrapping sum of their [`SourceRoot::PATH_DOMAIN`] IDs as
/// four little-endian `u64`s. A function of the set alone, in any order it was named, kept in
/// `O(1)` a path. A path given another file moves its moves bucket ([`NAMED_MOVES_DOMAIN`]).
pub const NAMED_PATHS_DOMAIN: &str = "blaze v2 named paths bucket 3";

/// The paths buckets' handles, made with the named arena (`world::NAMED_ARENA`), kept in the
/// snapshot's table: what they hold is in their content IDs. Not a singleton, which the engine
/// keeps in the session arena alone.
#[blaze_memo::input(debug)]
pub(crate) struct NamedPaths {
    #[returns(ref)]
    buckets: Box<[PathBucket]>,
}

/// The moves buckets' handles, made with the moves arena (`world::NAMED_MOVES_ARENA`), kept in
/// the snapshot's table, as [`NamedPaths`] is.
#[blaze_memo::input(debug)]
pub(crate) struct NamedMoves {
    #[returns(ref)]
    buckets: Box<[PathBucket]>,
}

/// One of [`BUCKETS`], by [`bucket_of`]: its paths ([`NAMED_PATHS_DOMAIN`]) or its moves
/// ([`NAMED_MOVES_DOMAIN`]).
#[blaze_memo::input(debug)]
pub(crate) struct PathBucket {
    #[returns(copy)]
    content: InputId,
}

/// The table of every path named, shared by every snapshot (`Table::named_table`).
#[derive(Clone)]
pub(crate) struct PathTable(Arc<Table<NamedPath>>);

/// The same table, by its handle: what an input's setter compares to write nothing for an
/// equal value. What the table holds is not compared (it is in its buckets' content IDs).
impl PartialEq for PathTable {
    fn eq(&self, other: &PathTable) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl fmt::Debug for PathTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PathTable").finish_non_exhaustive()
    }
}

struct NamedPath {
    path: VfsPath,
    /// The file the path names, [`FileId::index`]: a path given another file keeps its entry.
    file: AtomicU32,
}

/// The bucket of `path`: by foldhash's fixed hasher, not by the table's keyed hash, as a
/// bucket's content is an input (the same paths must make the same buckets in every process).
/// A source that picks paths with one fixed hash only fills one bucket, which costs a sum
/// each, never a probe.
fn bucket_of(path: &VfsPath) -> usize {
    use std::hash::BuildHasher;
    (blaze_hash::FixedState.hash_one(path) >> 52) as usize % BUCKETS
}

/// The setters' side of the index, in [`Writer`](crate::files::Writer).
pub(crate) struct Named {
    table: Arc<Table<NamedPath>>,
    counts: [u64; BUCKETS],
    sums: [[u64; 4]; BUCKETS],
    moves: [u64; BUCKETS],
    /// Buckets a path of was given another file in since the last [`Named::publish`], a bit
    /// each.
    moved: u64,
    /// Paths named since the last [`Named::publish`], as their [`bucket_of`] and place in the
    /// table: hashed for the buckets in one batch there.
    pending: Vec<(usize, u32), Global>,
    /// The sums as the open edit found them ([`Named::begin`]): put back by
    /// [`Named::rollback`].
    begun: Sums,
    /// The open edit's writes of the table: a row it made, or a file it gave a row (with the
    /// file the row had).
    undo: Vec<NamedUndo, Global>,
    /// Rows made by an edit that was dropped: the table only grows, so they stay, counted in
    /// no bucket. A setter that names one's path again counts it then, as a new path
    /// ([`Named::note`]). A reader that finds one keeps its file only if its root names the
    /// file there, which no committed root does.
    ghosts: blaze_hash::HashSet<u32, Global>,
}

/// What the buckets' content IDs are made of.
#[derive(Clone, Copy)]
struct Sums {
    counts: [u64; BUCKETS],
    sums: [[u64; 4]; BUCKETS],
    moves: [u64; BUCKETS],
    moved: u64,
}

/// A write of [`Named`]'s table: see [`Named::rollback`].
enum NamedUndo {
    /// The row was made, or a ghost's path named again.
    Made(u32),
    /// The row was given another file: the one it had.
    Given(u32, u32),
}

impl Default for Named {
    fn default() -> Named {
        Named {
            // Once per database, when its `Files` is made.
            table: Arc::new_in(Table::new(1 << 22), Global),
            counts: [0; BUCKETS],
            sums: [[0; 4]; BUCKETS],
            moves: [0; BUCKETS],
            moved: 0,
            // Empty until a setter names a path; reused after.
            pending: Vec::new_in(Global),
            begun: Sums { counts: [0; BUCKETS], sums: [[0; 4]; BUCKETS], moves: [0; BUCKETS], moved: 0 },
            undo: Vec::new_in(Global),
            ghosts: blaze_hash::HashSet::new_in(Global),
        }
    }
}

impl Named {
    /// A source root names `file` at `path`: a new path, or one given another file.
    pub(crate) fn note(&mut self, path: &VfsPath, file: FileId) {
        let hash = self.table.hash(path);
        // clone: the table's one copy of a path, made once when a source root first names it.
        let make = || NamedPath { path: path.clone(), file: AtomicU32::new(file.index()) };
        let (at, inserted) = self.table.insert(hash, |it| it.path == *path, make);
        if inserted || self.ghosts.remove(&at) {
            if !inserted {
                let was = self.table.get(at).file.swap(file.index(), Ordering::Release);
                self.undo.push(NamedUndo::Given(at, was));
            }
            self.undo.push(NamedUndo::Made(at));
            self.pending.push((bucket_of(path), at));
            return;
        }
        let was = self.table.get(at).file.swap(file.index(), Ordering::Release);
        if was != file.index() {
            self.undo.push(NamedUndo::Given(at, was));
            let bucket = bucket_of(path);
            self.moves[bucket] += 1;
            self.moved |= 1 << bucket;
        }
    }

    /// Begins an edit: the sums kept for [`Named::rollback`]. A copy of 3 KiB.
    pub(crate) fn begin(&mut self) {
        self.begun = Sums { counts: self.counts, sums: self.sums, moves: self.moves, moved: self.moved };
    }

    /// Ends the open edit, its writes kept.
    pub(crate) fn forget(&mut self) {
        self.undo.clear();
    }

    /// Puts back what the open edit wrote: each row it gave a file has the one it had, each
    /// row it made is a ghost, and the sums are as it found them. O(the edit's paths).
    pub(crate) fn rollback(&mut self) {
        while let Some(undo) = self.undo.pop() {
            match undo {
                NamedUndo::Made(at) => _ = self.ghosts.insert(at),
                NamedUndo::Given(at, was) => self.table.get(at).file.store(was, Ordering::Release),
            }
        }
        let Sums { counts, sums, moves, moved } = self.begun;
        (self.counts, self.sums, self.moves, self.moved) = (counts, sums, moves, moved);
        self.pending.clear();
    }

    fn content(&self, bucket: usize) -> ContentId {
        let mut hasher = Hasher::new(NAMED_PATHS_DOMAIN);
        hasher.update(&self.counts[bucket].to_le_bytes());
        for lane in self.sums[bucket] {
            hasher.update(&lane.to_le_bytes());
        }
        hasher.finish()
    }

    fn moves_content(&self, bucket: usize) -> ContentId {
        ContentId::of(NAMED_MOVES_DOMAIN, &self.moves[bucket].to_le_bytes())
    }

    /// The table of every path named: the same one for the database's life.
    pub(crate) fn table(&self) -> PathTable {
        PathTable(Arc::clone(&self.table))
    }

    /// Brings the content IDs of the buckets that gained paths or had one given another file
    /// up to date, and says which kind moved: then that arena's inputs are to be made again
    /// ([`Named::make`], [`Named::make_moves`]). Called by every setter that sets a source
    /// root's files, after it has.
    pub(crate) fn publish(&mut self, frame: &Frame) -> Published {
        let moves = std::mem::take(&mut self.moved) != 0;
        if self.pending.is_empty() {
            return Published { paths: false, moves };
        }
        let table = &self.table;
        let mut bytes = scratch::lend_bytes();
        let mut ranges: Vec<std::ops::Range<usize>, &Frame> =
            Vec::with_capacity_in(self.pending.len(), frame);
        for &(_, at) in &self.pending {
            let start = bytes.len();
            content::path_key_into(&table.get(at).path, &mut bytes);
            ranges.push(start..bytes.len());
        }
        let ids = content::hash_ranges(SourceRoot::PATH_DOMAIN, &bytes, &ranges, frame);
        for (&(bucket, _), id) in self.pending.iter().zip(ids) {
            self.counts[bucket] += 1;
            for (lane, sum) in self.sums[bucket].iter_mut().enumerate() {
                let word: [u8; 8] = id.0[lane * 8..lane * 8 + 8].try_into().expect("8 bytes");
                *sum = sum.wrapping_add(u64::from_le_bytes(word));
            }
        }
        self.pending.clear();
        Published { paths: true, moves }
    }

    /// Makes the paths buckets in the named arena being made, each with its content ID, and the
    /// input that names them, whose handle it returns.
    pub(crate) fn make(&self, inputs: &Inputs<'_>) -> NamedPaths {
        let mut buckets = Vec::with_capacity_in(BUCKETS, Global);
        buckets.extend((0..BUCKETS).map(|bucket| {
            let content = self.content(bucket);
            let fact = Fact {
                id: ContentId::of(BUCKET_FACT_DOMAIN, &(bucket as u32).to_le_bytes()),
                digest: content,
            };
            PathBucket::new(inputs, fact, InputId(content))
        }));
        // The handles hold nothing a reader keys on but through the buckets: the input's
        // digest is of its domain alone.
        let fact = facts::singleton(NAMED_PATHS_DOMAIN, InputId(ContentId::of(NAMED_PATHS_DOMAIN, b"")));
        NamedPaths::new(inputs, fact, buckets.into_boxed_slice())
    }

    /// Makes the moves buckets in the moves arena being made, each with its content ID, and
    /// the input that names them, whose handle it returns.
    pub(crate) fn make_moves(&self, inputs: &Inputs<'_>) -> NamedMoves {
        let mut buckets = Vec::with_capacity_in(BUCKETS, Global);
        buckets.extend((0..BUCKETS).map(|bucket| {
            let content = self.moves_content(bucket);
            let fact = Fact {
                id: ContentId::of(MOVES_FACT_DOMAIN, &(bucket as u32).to_le_bytes()),
                digest: content,
            };
            PathBucket::new(inputs, fact, InputId(content))
        }));
        let fact = facts::singleton(NAMED_MOVES_DOMAIN, InputId(ContentId::of(NAMED_MOVES_DOMAIN, b"")));
        NamedMoves::new(inputs, fact, buckets.into_boxed_slice())
    }
}

/// Which of the index's arenas a [`Named::publish`] moved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Published {
    /// A paths bucket: a path named for the first time (`world::NAMED_ARENA`).
    pub(crate) paths: bool,
    /// A moves bucket: a path given another file (`world::NAMED_MOVES_ARENA`).
    pub(crate) moves: bool,
}

/// The file a source root last named at `path`, found through the index, kept only if that
/// file's source root still names it there: see the module for what each outcome reads.
pub(crate) fn lookup(db: &Db, path: &VfsPath) -> Option<FileId> {
    let snap = db.snap();
    let table = &snap.table.named_table.as_ref()?.0;
    let bucket = bucket_of(path);
    if let Some(at) = table.find(table.hash(path), |it| it.path == *path) {
        let file = FileId::from_raw(table.get(at).file.load(Ordering::Acquire));
        // The read a hit reruns on when the path is given another file.
        if let Some(moves) = snap.table.moves_input {
            let _ = moves.buckets(db)[bucket].content(db);
        }
        let there = db.source_root(db.file_source_root(file).source_root_id(db));
        if there.source_root_ref(db).file_for_path(path) == Some(&file) {
            return Some(file);
        }
    }
    // The read a miss reruns on: the path named, or a row a dropped edit made (a ghost) named
    // again.
    if let Some(named) = snap.table.named_input {
        let _ = named.buckets(db)[bucket].content(db);
    }
    None
}
