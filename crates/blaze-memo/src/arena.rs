//! One arena of a snapshot (a [`Slot`]): its memory, its table, its column of ids, the set of
//! arenas it borrowed from, and who may write to it.

use std::{
    alloc::Global,
    cell::Cell,
    ptr::{self, NonNull},
    sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering},
};

use blaze_core::lock::Lock;
use blaze_mem::{Arena, ArenaLocal, Tag, arena::BLOCK};

use crate::{
    ArenaId, SPILL,
    trie::{Head, Trie},
};

/// The column's first segment holds `1 << FIRST` ids; segment `k` holds `1 << (FIRST + k)`.
const FIRST: u32 = 6;
const SEGMENTS: usize = 26;

/// How long [`Slot::freeze`] waits out writers, in spins of a few nanoseconds each: a writer
/// holds the count across one table insert, never across a run.
const FREEZE_SPINS: u64 = 1 << 32;

/// How many partly used blocks an arena keeps for its next allocations ([`Slot::lanes`]): about
/// as many as threads allocate into one arena at once, so two rarely want one lane.
const LANES: usize = 8;

/// A block with less room than this is not kept in a lane: the next allocation would take a
/// block anyway.
const KEPT_ROOM: usize = 256;

/// One lane of [`Slot::lanes`], on a cache line of its own: a partly used block of the arena and
/// the bytes of it used (`block | used`, the block being `BLOCK`-aligned), or 0 for none.
#[repr(align(128))]
struct Lane(AtomicU64);

/// A destructor on the arena's drop list, run when the arena drops: an input's fields, an
/// `owns` value, a `keep_owned` value ([`Slot::drop_owned`], the one way onto the list).
struct InputDrop {
    at: *mut u8,
    drop: unsafe fn(*mut u8),
}

pub(crate) struct Slot {
    pub(crate) id: ArenaId,
    /// The arena's partly used blocks, each lent to one allocation at a time ([`with_local`]):
    /// whoever allocates here next bumps on in one of them, so an arena holds about one
    /// unfilled block per thread writing to it at once, however many arenas a thread moves
    /// between.
    lanes: [Lane; LANES],
    /// The epoch of the one snapshot that may write here; a predecessor that shares it writes
    /// to its spill table instead.
    epoch: AtomicU64,
    /// Writers between their epoch check and their insert's end.
    writers: AtomicU32,
    pub(crate) trie: Trie,
    /// Index `local` to its entry's head.
    segments: [AtomicPtr<AtomicPtr<Head>>; SEGMENTS],
    next_local: AtomicU32,
    /// One bit per arena index this arena's entries read from, in the arena.
    borrows: *const AtomicU64,
    /// One bit per arena index the driver declared this arena borrows from
    /// ([`crate::Inputs::borrows`]), in the arena: its direct dependencies and the session.
    declared: *const AtomicU64,
    /// The closure of `declared` over the declared sets of the arenas it names, made once when
    /// the snapshot that added this arena is built ([`Slot::close`]): the arenas a key homed
    /// here may name, and the arenas a run of an imaged query homed here may read.
    reach: *const AtomicU64,
    borrow_words: usize,
    /// Whether `reach` is made: set once, by the build of the snapshot that added the arena.
    closed: AtomicBool,
    /// The driver sealed this arena ([`crate::Inputs::seal`]): its sources are pinned. A write
    /// of its inputs names it changed like any arena, and [`crate::Memo::next`] drops it with
    /// its borrowers ([`crate::Memo::changed`]).
    sealed: AtomicBool,
    /// The driver opened this arena ([`crate::Inputs::open`]): a key homed in any arena may
    /// name its ids, each such entry borrowing it when written ([`crate::home::mark_borrows`]).
    open: AtomicBool,
    /// A pass's table ([`crate::Pass`]), no arena of a snapshot: no key is homed here, its
    /// entries may name and read any arena of its snapshot, and nothing outlives it that
    /// could name them.
    pass: bool,
    /// The inputs' destructors, filled while the snapshot is built.
    drops: Lock<Vec<InputDrop, Global>>,
    /// Declared last: dropped after every field that points into it.
    arena: Arena,
}

// SAFETY: every field written after the slot is shared is atomic or behind `drops`' lock; the
// raw pointers point into `arena`, which the slot owns.
unsafe impl Send for Slot {}
// SAFETY: as for `Send`.
unsafe impl Sync for Slot {}

impl Slot {
    /// An empty arena `id` for the snapshot of `epoch`, with a borrow set for `capacity`
    /// arena indices.
    pub(crate) fn new(id: ArenaId, tag: Tag, epoch: u64, capacity: u32) -> Slot {
        Slot::made(id, tag, epoch, capacity, false)
    }

    /// The table of a pass over the snapshot of `epoch` ([`crate::Pass`]), at `id`, an index
    /// no arena has.
    pub(crate) fn for_pass(id: ArenaId, tag: Tag, epoch: u64, capacity: u32) -> Slot {
        Slot::made(id, tag, epoch, capacity, true)
    }

    fn made(id: ArenaId, tag: Tag, epoch: u64, capacity: u32, pass: bool) -> Slot {
        let arena = Arena::new(tag);
        let borrow_words = (capacity as usize).div_ceil(64);
        let (borrows, declared, reach, block) = {
            let local = arena.local();
            let words =
                || local.alloc_slice_fill_with(borrow_words, |_| AtomicU64::new(0)).as_ptr();
            (words(), words(), words(), local.into_block())
        };
        let lanes = [const { Lane(AtomicU64::new(0)) }; LANES];
        if let Some(block) = block {
            lanes[0].0.store(kept(block), Ordering::Relaxed);
        }
        Slot {
            id,
            lanes,
            epoch: AtomicU64::new(epoch),
            writers: AtomicU32::new(0),
            trie: Trie::new(),
            segments: [const { AtomicPtr::new(ptr::null_mut()) }; SEGMENTS],
            next_local: AtomicU32::new(0),
            borrows,
            declared,
            reach,
            borrow_words,
            closed: AtomicBool::new(false),
            sealed: AtomicBool::new(false),
            open: AtomicBool::new(false),
            pass,
            drops: Lock::new("memo.arena.drops", Vec::new_in(Global)),
            arena,
        }
    }

    pub(crate) fn held(&self) -> usize {
        self.arena.held()
    }

    /// Bytes the arena's locals took in blocks and large regions.
    #[cfg(test)]
    pub(crate) fn allocated(&self) -> usize {
        self.arena.allocated()
    }

    /// A bump allocator into the arena for one [`with_local`] call: on in a block a lane keeps,
    /// trying `first` and then the others, else a new local that takes a block at its first
    /// allocation.
    fn lend(&self, first: usize) -> ArenaLocal<'_> {
        for at in 0..LANES {
            let lane = &self.lanes[(first + at) % LANES].0;
            if lane.load(Ordering::Relaxed) == 0 {
                continue;
            }
            let taken = lane.swap(0, Ordering::Acquire);
            if let Some(block) = NonNull::new((taken as usize & !(BLOCK - 1)) as *mut u8) {
                // SAFETY: a lane holds only a block a local of this arena gave up
                // (`give_back`, `new`), with its used bytes; the swap took it out, so this
                // call alone bumps in it.
                return unsafe { ArenaLocal::resume(&self.arena, block, taken as usize & (BLOCK - 1)) };
            }
        }
        self.arena.local()
    }

    /// Keeps the block `local` bumped in for the next allocation: in an empty lane, `first`
    /// first, or in place of the block with the least room when it has more. A block that loses
    /// (all lanes held, by blocks with more room) strands its tail, as a full one does.
    fn give_back(&self, first: usize, local: ArenaLocal<'_>) {
        let Some(block) = local.into_block() else { return };
        let mine = kept(block);
        if mine == 0 {
            return;
        }
        for at in 0..LANES {
            let lane = &self.lanes[(first + at) % LANES].0;
            if lane.compare_exchange(0, mine, Ordering::Release, Ordering::Relaxed).is_ok() {
                return;
            }
        }
        let lane = &self.lanes[first].0;
        let theirs = lane.load(Ordering::Relaxed);
        if theirs != 0 && room(theirs) < room(mine) {
            _ = lane.compare_exchange(theirs, mine, Ordering::AcqRel, Ordering::Relaxed);
        }
    }

    fn borrow_words(&self) -> &[AtomicU64] {
        // SAFETY: `borrow_words` words in the slot's own arena, made in `new`.
        unsafe { std::slice::from_raw_parts(self.borrows, self.borrow_words) }
    }

    fn declared_words(&self) -> &[AtomicU64] {
        // SAFETY: as for `borrow_words`.
        unsafe { std::slice::from_raw_parts(self.declared, self.borrow_words) }
    }

    fn reach_words(&self) -> &[AtomicU64] {
        // SAFETY: as for `borrow_words`.
        unsafe { std::slice::from_raw_parts(self.reach, self.borrow_words) }
    }

    /// Notes the driver's declaration that this arena's inputs and entries may name and read
    /// arena `from` (a direct dependency, or the session): a borrow, and a member of the closure
    /// [`Slot::reaches`] answers for.
    ///
    /// # Panics
    ///
    /// Where `from`'s index is not below this arena's: the driver numbers a crate's arena
    /// `1 + its topological position` (0 is the session's), so a dependency's index is always
    /// below its dependent's. This is the cheap check of that contract.
    pub(crate) fn declare(&self, from: ArenaId, epoch: u64) {
        assert!(
            from.index() < self.id.index(),
            "{:?} declared a borrow of {from:?}, whose index is not below its own: the driver \
             gives each crate the arena index 1 + its topological position (0 is the session's), \
             so a dependency comes before its dependent",
            self.id
        );
        assert!(
            !self.closed.load(Ordering::Acquire),
            "{:?} declared a borrow of {from:?} after its snapshot was built",
            self.id
        );
        let index = from.index() as usize;
        let Some(word) = self.declared_words().get(index / 64) else {
            panic!("{:?} declared {from:?}, past the session's arena indices", self.id);
        };
        word.fetch_or(1 << (index % 64), Ordering::Relaxed);
        self.borrow(from, epoch);
    }

    /// The declared indices, ascending.
    pub(crate) fn declared(&self) -> impl Iterator<Item = u32> + '_ {
        bits(self.declared_words())
    }

    /// Makes this arena's closure from its declared set and the closures of the arenas it
    /// names (each closed before it: their indices are below this one's). Once per arena.
    pub(crate) fn close<'a>(&self, of: impl Fn(u32) -> &'a Slot) {
        if self.closed.load(Ordering::Acquire) {
            return;
        }
        let reach = self.reach_words();
        for index in self.declared() {
            let dep = of(index);
            debug_assert!(dep.closed.load(Ordering::Acquire), "a dependency is closed first");
            reach[index as usize / 64].fetch_or(1 << (index % 64), Ordering::Relaxed);
            for (word, theirs) in reach.iter().zip(dep.reach_words()) {
                word.fetch_or(theirs.load(Ordering::Relaxed), Ordering::Relaxed);
            }
        }
        self.closed.store(true, Ordering::Release);
    }

    /// Whether `arena` is this arena or in its declared closure: what a key homed here may name.
    #[inline]
    pub(crate) fn reaches(&self, arena: ArenaId) -> bool {
        let index = arena.index();
        // Its own; the session's (index 0) only where declared, as any other (a settings change
        // drops the session arena, and a carried arena naming its ids would hold dead ones).
        if index == self.id.index() {
            return true;
        }
        self.reach_words()
            .get(index as usize / 64)
            .is_some_and(|word| word.load(Ordering::Relaxed) & (1 << (index % 64)) != 0)
    }

    pub(crate) fn seal(&self) {
        self.sealed.store(true, Ordering::Release);
    }

    pub(crate) fn is_sealed(&self) -> bool {
        self.sealed.load(Ordering::Acquire)
    }

    /// Opens this arena to every arena's keys ([`crate::Inputs::open`]).
    ///
    /// # Panics
    ///
    /// Where the snapshot that added it is built already.
    pub(crate) fn open(&self) {
        assert!(!self.closed.load(Ordering::Acquire), "{:?} opened after its snapshot was built", self.id);
        self.open.store(true, Ordering::Release);
    }

    pub(crate) fn is_open(&self) -> bool {
        self.open.load(Ordering::Acquire)
    }

    /// Whether this is a pass's table ([`Slot::for_pass`]).
    pub(crate) fn is_pass(&self) -> bool {
        self.pass
    }

    /// Notes that an entry of this arena read from arena `from`, for the snapshot of `epoch`.
    /// Written once per pair: a set bit is only read again.
    pub(crate) fn borrow(&self, from: ArenaId, epoch: u64) {
        if from.index() == self.id.index() || self.epoch.load(Ordering::Relaxed) != epoch {
            return;
        }
        let index = from.index() as usize;
        let words = self.borrow_words();
        let Some(word) = words.get(index / 64) else {
            panic!(
                "{:?} read {from:?}, past the {} arena indices the session was made for \
                 (`Config::arenas`)",
                self.id,
                words.len() * 64
            );
        };
        let bit = 1 << (index % 64);
        if word.load(Ordering::Relaxed) & bit == 0 {
            word.fetch_or(bit, Ordering::AcqRel);
        }
    }

    /// Whether this arena borrowed from any arena index set in `dropped`.
    pub(crate) fn borrowed_any(&self, dropped: &[u64]) -> bool {
        self.borrow_words()
            .iter()
            .zip(dropped)
            .any(|(word, dropped)| word.load(Ordering::Acquire) & dropped != 0)
    }

    pub(crate) fn writable_by(&self, epoch: u64) -> bool {
        self.epoch.load(Ordering::Acquire) == epoch
    }

    /// Runs `insert` if the snapshot of `epoch` still owns this arena: `None` when a successor
    /// took it, and the caller writes to its spill table.
    pub(crate) fn write<R>(&self, epoch: u64, insert: impl FnOnce() -> R) -> Option<R> {
        struct Out<'a>(&'a AtomicU32);
        impl Drop for Out<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        self.writers.fetch_add(1, Ordering::SeqCst);
        let _out = Out(&self.writers);
        if self.epoch.load(Ordering::SeqCst) != epoch {
            return None;
        }
        Some(insert())
    }

    /// Gives this arena to the snapshot of `epoch`: after it returns, no predecessor writes to
    /// it. Waits out the writers already past their check, each inside one insert.
    pub(crate) fn freeze(&self, epoch: u64) {
        self.epoch.store(epoch, Ordering::SeqCst);
        let mut spins = 0_u64;
        while self.writers.load(Ordering::SeqCst) != 0 {
            spins += 1;
            assert!(
                spins < FREEZE_SPINS,
                "{:?}: a writer held its insert for {FREEZE_SPINS} spins while the next snapshot \
                 was made: an insert ran user code or stopped",
                self.id
            );
            std::hint::spin_loop();
        }
    }

    /// A fresh index in this arena's column (the spill table's carry [`SPILL`]).
    pub(crate) fn reserve_local(&self, spill: bool) -> u32 {
        let local = self.next_local.fetch_add(1, Ordering::Relaxed);
        // Below `SPILL - 1`, so a spill id's local plus one still fits (`Gid`'s niche).
        assert!(local < SPILL - 1, "{:?} holds 2^31 interned values", self.id);
        if spill { local | SPILL } else { local }
    }

    /// Where `local`'s head is kept.
    fn place(&self, local: u32, make: bool) -> Option<&AtomicPtr<Head>> {
        let at = (local & !SPILL) + (1 << FIRST);
        let segment = (31 - at.leading_zeros() - FIRST) as usize;
        let offset = (at - (1 << (segment as u32 + FIRST))) as usize;
        let cell = self.segments.get(segment)?;
        let mut base = cell.load(Ordering::Acquire);
        if base.is_null() {
            if !make {
                return None;
            }
            let len = 1_usize << (segment as u32 + FIRST);
            let made = with_local(self, |local| {
                local
                    .alloc_slice_fill_with(len, |_| AtomicPtr::new(ptr::null_mut()))
                    .as_mut_ptr()
            });
            base = match cell.compare_exchange(
                ptr::null_mut(),
                made,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => made,
                Err(theirs) => theirs,
            };
        }
        // SAFETY: segment `segment` holds `1 << (segment + FIRST)` cells, `offset` below it.
        Some(unsafe { &*base.add(offset) })
    }

    /// Keeps `head` as `local`'s, before any reader can be handed `local`.
    pub(crate) fn set_local(&self, local: u32, head: &Head) {
        self.set_local_raw(local, ptr::from_ref(head).cast_mut());
    }

    /// [`Slot::set_local`] of a pointer that keeps its allocation's write permission (an
    /// input's, made from the arena's `&mut` and never reborrowed shared): what
    /// [`Slot::local_raw`] gives [`crate::Memo::input_mut`] back.
    pub(crate) fn set_local_raw(&self, local: u32, head: *mut Head) {
        let cell = self.place(local, true).expect("a column cell for every id under 2^31");
        cell.store(head, Ordering::Release);
    }

    /// The pointer `local`'s head was stored as, if it was.
    pub(crate) fn local_raw(&self, local: u32) -> Option<*mut Head> {
        let head = self.place(local, false)?.load(Ordering::Acquire);
        (!head.is_null()).then_some(head)
    }

    pub(crate) fn local(&self, local: u32) -> Option<&Head> {
        let head = self.place(local, false)?.load(Ordering::Acquire);
        // SAFETY: a stored head is published by release and lives as long as the arena.
        (!head.is_null()).then(|| unsafe { &*head })
    }

    /// Runs `drop` on `at` when the arena drops.
    pub(crate) fn drop_with(&self, at: *mut u8, drop: unsafe fn(*mut u8)) {
        self.drops.lock().push(InputDrop { at, drop });
    }

    /// Drops the `T` at `at` when the arena drops, where `T` needs it: an `owns` value
    /// (`#[tracked(owns)]`, `#[interned(owns)]`), a [`crate::keep_owned`] value, an input's
    /// fields. The one mechanism for all of them.
    ///
    /// # Safety
    ///
    /// `at` is a `T` in this arena, registered once, and never dropped or moved out otherwise.
    pub(crate) unsafe fn drop_owned<T>(&self, at: *const T) {
        if std::mem::needs_drop::<T>() {
            // SAFETY (of the destructor): called once, when the arena drops, on this value.
            unsafe fn drop_value<T>(at: *mut u8) {
                // SAFETY: the caller of `drop_owned`'s: a `T` not dropped before.
                unsafe { ptr::drop_in_place(at.cast::<T>()) };
            }
            self.drop_with(at.cast_mut().cast(), drop_value::<T>);
        }
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        // Last listed, first dropped: a value can borrow only what was made before it, so each
        // destructor runs while everything its value may borrow in this arena is undropped.
        for it in self.drops.get_mut().drain(..).rev() {
            // SAFETY: each was registered once, for fields in this arena not dropped before.
            unsafe { (it.drop)(it.at) };
        }
    }
}

/// The indices of the bits set in `words`, ascending.
fn bits(words: &[AtomicU64]) -> impl Iterator<Item = u32> + '_ {
    words.iter().enumerate().flat_map(|(at, word)| {
        let mut left = word.load(Ordering::Acquire);
        std::iter::from_fn(move || {
            if left == 0 {
                return None;
            }
            let bit = left.trailing_zeros();
            left &= left - 1;
            Some(at as u32 * 64 + bit)
        })
    })
}

/// `block` as a lane holds it ([`Lane`]), 0 when it has too little room to keep.
fn kept((block, used): (NonNull<u8>, usize)) -> u64 {
    match BLOCK - used >= KEPT_ROOM {
        true => block.as_ptr() as u64 | used as u64,
        false => 0,
    }
}

/// The room left in a block a lane holds.
fn room(lane: u64) -> usize {
    BLOCK - (lane as usize & (BLOCK - 1))
}

thread_local! {
    /// The lane this thread tries first in every arena ([`Slot::lanes`]), handed out in turn.
    static LANE: Cell<usize> = const { Cell::new(usize::MAX) };
}

static NEXT_LANE: AtomicUsize = AtomicUsize::new(0);

/// This thread's first lane. Only a hint: any lane is correct, so a fiber that moved to another
/// worker since asking still allocates soundly.
#[inline(never)]
fn first_lane() -> usize {
    LANE.with(|it| {
        if it.get() == usize::MAX {
            it.set(NEXT_LANE.fetch_add(1, Ordering::Relaxed) % LANES);
        }
        it.get()
    })
}

/// Runs `f` with a bump allocator into `slot`'s arena. `f` runs no user code (an allocation, a
/// table insert).
///
/// The allocator goes on in a partly used block the arena keeps ([`Slot::lanes`]), taken for
/// this call alone, and the block goes back after it, so the next allocation into the arena,
/// from any thread, fills it on. A block is taken from the arena only when every block it
/// keeps is lent out or full. Kept per thread instead (a thread's last few arenas, until
/// 2026-11-22), a block was taken whenever a thread came back to an arena it had moved away
/// from, and a codegen walk, whose runs move between hundreds of crates' arenas, took a 64 KiB
/// block for an allocation of a few hundred bytes: a cold build of turso_sdk_kit took 1.19 M
/// blocks, 62.9 GiB of them stranded for 9.5 GiB of values, most of it in its last crate's
/// walk.
pub(crate) fn with_local<R>(slot: &Slot, f: impl FnOnce(&ArenaLocal<'_>) -> R) -> R {
    let first = first_lane();
    let local = slot.lend(first);
    let made = f(&local);
    slot.give_back(first, local);
    made
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;

    use blaze_mem::{Tag, arena::BLOCK};

    use super::{LANES, Slot, with_local};
    use crate::ArenaId;

    fn arenas(n: u32) -> Vec<Slot> {
        (1..=n).map(|index| Slot::new(ArenaId::new(index, 0), Tag::Query, 0, 64)).collect()
    }

    /// The invariant: an arena takes a block only when every block it keeps is full or lent
    /// out, so a thread moving between many arenas, a small allocation in each in turn (a
    /// codegen walk's runs, each homed in its own crate's arena), fills one block per arena.
    /// Kept per thread for its last eight arenas, each return to an arena took a fresh block:
    /// 64 arenas visited 32 times each took 2,048 blocks (128 MiB) for 256 KiB of values.
    #[test]
    fn a_thread_moving_between_many_arenas_fills_one_block_in_each() {
        let slots = arenas(64);
        let before: Vec<usize> = slots.iter().map(|it| it.arena.allocated()).collect();
        for _ in 0..32 {
            for slot in &slots {
                with_local(slot, |local| {
                    local.alloc([0_u64; 16]);
                });
            }
        }
        for (slot, before) in slots.iter().zip(before) {
            assert_eq!(
                slot.arena.allocated() - before,
                0,
                "arena {:?} took {} bytes of blocks past the one its making took, for 32 values of \
                 128 bytes",
                slot.id,
                slot.arena.allocated() - before
            );
        }
        let taken: usize = slots.iter().map(|it| it.arena.allocated()).sum();
        assert!(taken <= slots.len() * BLOCK, "{taken} bytes of blocks for 64 arenas");
    }

    /// The control: a block is lent to one allocation at a time, so values made at once on
    /// many threads into the same arenas never overlap, and a block given back by one thread
    /// is filled on by another.
    #[test]
    fn values_made_at_once_on_many_threads_never_overlap() {
        const THREADS: usize = 2 * LANES;
        const EACH: usize = 2_000;
        let slots = arenas(3);
        let start = Barrier::new(THREADS);
        let made: Vec<Vec<(usize, usize)>> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..THREADS)
                .map(|thread| {
                    let (slots, start) = (&slots, &start);
                    scope.spawn(move || {
                        start.wait();
                        (0..EACH)
                            .map(|at| {
                                let slot = &slots[(thread + at) % slots.len()];
                                let value = with_local(slot, |local| {
                                    std::ptr::from_mut(local.alloc([thread as u64; 8]))
                                });
                                (value as usize, thread)
                            })
                            .collect()
                    })
                })
                .collect();
            workers.into_iter().map(|it| it.join().expect("a writer thread")).collect()
        });
        let mut all: Vec<(usize, usize)> = made.into_iter().flatten().collect();
        all.sort_unstable();
        for pair in all.windows(2) {
            assert!(pair[0].0 + 64 <= pair[1].0, "two values overlap: {pair:?}");
        }
        for &(at, thread) in &all {
            // SAFETY: a value made above, in an arena still alive.
            let value = unsafe { *(at as *const [u64; 8]) };
            assert_eq!(value, [thread as u64; 8], "a value written over by another thread");
        }
        let taken: usize = slots.iter().map(|it| it.arena.allocated()).sum();
        let needed = THREADS * EACH * 64;
        assert!(
            taken <= needed + slots.len() * (LANES + 1) * BLOCK,
            "{taken} bytes of blocks for {needed} bytes of values"
        );
    }
}
