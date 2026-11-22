//! A pass's own table: where the queries marked `#[tracked(pass)]` keep what a pass over a
//! snapshot (a unit's codegen: its walk, its describes and the code built from them) computes
//! for itself, dropped whole when the pass ends.
//!
//! A snapshot's arenas live as long as the crate they are of, so whatever a codegen walk asks
//! stays for the daemon's life: every generic body optimized for codegen, every instance's walk
//! of its references, every body built to be inlined. In a cold build of fifteen those were
//! gigabytes a unit (turso_sdk_kit's walk alone held 6 to 9 GiB of heap after it ended), and
//! no later unit read most of it. A pass made with [`Pass::new`] and handed to the queries
//! through the database ([`crate::Database::pass`]) keeps such entries in an arena of its own,
//! and its owner drops it when the pass ends: every value, read list and `owns` destructor in
//! it goes at once. What the pass returns (the describes, the compiled code, the records it
//! puts) is owned and outlives it; an entry asked again after it is computed again, the same,
//! as the memo is a pure function of its snapshot.
//!
//! The rule that keeps it sound: nothing that outlives the pass may hold or name one of its
//! entries. A pass entry is made only where its asker is the pass itself: no run on the task's
//! stack (the pass's own code), or a run of another pass entry of the same pass. A run of an
//! arena's entry that asks a `pass` query, and a recorder's frame (whose reads may go into a
//! cache outside the memo, the trait solver's), gets the entry in its home arena as without a
//! pass, so no arena's value, read list or callee row points into a pass. A pass entry may
//! read and point into any arena of its snapshot: it is dropped before them, as its owner
//! holds the snapshot ([`Pass::new`]'s contract). An entry already in its home arena is
//! answered from there, never computed again in the pass.
//!
//! A pass is not a cache shared between passes: two passes running at once each compute what
//! they ask, so what one unit's walk computed is computed again by the next unit that asks it.
//! That is the price of the memory, and it is paid only for the kinds marked `pass`: values a
//! codegen pass alone reads, per instance or per body optimized for code.

use std::sync::atomic::{AtomicU64, Ordering};

use blaze_mem::Tag;

use crate::{ArenaId, MAX_ARENAS, Memo, arena::Slot};

/// The arena index a pass's table carries: one past every session's arenas ([`MAX_ARENAS`]),
/// so no arena of a snapshot has it and no key is homed there.
pub(crate) const PASS_INDEX: u32 = MAX_ARENAS;

/// Each pass's number, for its flights ([`crate::FlightKey`]): two passes running at once never
/// wait for each other's runs.
static SERIALS: AtomicU64 = AtomicU64::new(1);

/// What runs as each pass drops ([`Pass::on_drop`]).
static RELEASE: std::sync::OnceLock<fn(u64)> = std::sync::OnceLock::new();

/// The table of one pass over one snapshot. See the module's doc.
pub struct Pass {
    serial: u64,
    /// The epoch of the snapshot whose queries may fill it.
    epoch: u64,
    pub(crate) slot: Slot,
}

impl Pass {
    /// An empty pass over `memo`. Its owner keeps the snapshot alive for as long as the pass
    /// (base-db's `Db::in_pass` holds both, the pass dropped first), as a pass entry may point
    /// into any of the snapshot's arenas.
    pub fn new(memo: &Memo) -> Pass {
        let serial = SERIALS.fetch_add(1, Ordering::Relaxed);
        let capacity = u32::try_from(memo.slots.len()).expect("a session's arena indices fit a u32");
        let slot = Slot::for_pass(ArenaId::new(PASS_INDEX, 0), Tag::Query, memo.epoch(), capacity);
        Pass { serial, epoch: memo.epoch(), slot }
    }

    /// Bytes the pass's arena holds: what its drop gives back, `owns` values' heap aside.
    pub fn held(&self) -> usize {
        self.slot.held()
    }

    /// How many entries of the query named `name` ([`crate::Kind::name`]) the pass holds. For
    /// tests ("this went to the pass, not to its home").
    pub fn entries(&self, name: &str) -> usize {
        let mut count = 0;
        self.slot.trie.each(&mut |head: &crate::trie::Head| {
            if head.kind.name() == name {
                count += 1;
            }
        });
        count
    }

    /// This pass's number: unique in the process, never 0.
    pub fn serial(&self) -> u64 {
        self.serial
    }

    /// Has `release` run with each pass's number when the pass drops, after its entries: what
    /// a cache keyed by the pass's number lets go of. Once per process; a second call with
    /// another function panics.
    pub fn on_drop(release: fn(u64)) {
        let set = RELEASE.get_or_init(|| release);
        assert!(
            std::ptr::fn_addr_eq(*set, release),
            "`Pass::on_drop` was given two functions: a pass's release is one"
        );
    }

    /// Refuses a pass made over another snapshot than `memo`: its entries would have been
    /// computed from other inputs.
    #[inline]
    pub(crate) fn check(&self, memo: &Memo) {
        assert!(
            self.epoch == memo.epoch(),
            "a pass made over the snapshot of epoch {} was asked through the snapshot of epoch {}: \
             a pass serves the one snapshot it was made over",
            self.epoch,
            memo.epoch()
        );
    }
}

impl Drop for Pass {
    fn drop(&mut self) {
        if let Some(release) = RELEASE.get() {
            release(self.serial);
        }
    }
}

impl std::fmt::Debug for Pass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pass").field("serial", &self.serial).field("held", &self.held()).finish()
    }
}
