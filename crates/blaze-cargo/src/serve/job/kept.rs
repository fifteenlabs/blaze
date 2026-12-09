//! The kept link images and their budget: which images [`super::Paths`] keeps between links,
//! and which it lets go once what they hold passes the budget. No IO, no clock: told what each
//! kept image weighs and when it was linked, it hands back the images to drop.
//!
//! An image is kept so the next link of its path patches it rather than laying it out whole.
//! It is a cache: what it holds is the linker's state at rest, and an image let go costs its
//! next link a layout from scratch ([`super::super::work::Linking::First`], the path every
//! first link takes), never another output. Every build script, proc macro, test and binary a
//! build links leaves one, so without a bound they grow with the build: fifteen's cold build
//! held 11.4 GiB of link images at 7,853 of 9,911 units (bcold14, 2026-11-22), most of them
//! images of build scripts and proc macros no build links again.
//!
//! Past the budget the least recently linked go first (by the link they were kept after, a
//! number given out in the order links are taken back, never an address or a map's order).
//! Two are never let go: one a run maps now (a dev executable's running program, whose patches
//! go into the memory it maps), and the one linked last, whatever it weighs: the edit loop's
//! program is relinked again and again, and is the last linked each time. When those alone
//! weigh more than the budget, every other image is let go and they stay over it, which a
//! pass says.
//!
//! This is not the memory gate deleted on 2026-11-13 (`agents/annoyances/control-stack-gone`):
//! that counted, throttled and wound tasks without freeing a byte. The budget only bounds a
//! cache, and every image it lets go is freed where it is dropped. Its size is a part of the
//! memory the daemon may hold ([`limit`]): the machine's, or less where `BLAZE_DAEMON_MEMORY_GB`
//! says so.

#![forbid(unsafe_code)]

/// The variable that lowers the memory the daemon may hold below the machine's, in whole GiB:
/// the kept link images' budget is a part of it ([`budget`]). A daemon setting
/// ([`super::super::settings::STARTED_WITH`]), read once at its start.
pub(crate) const MEMORY_VAR: &str = "BLAZE_DAEMON_MEMORY_GB";

/// The part of the daemon's memory the kept images may hold together: a 32nd (2.6 GiB of
/// 84 GiB, 4 GiB of a 128 GiB machine), as before the gate went (coord-111, 2026-11: with a
/// ninth, Link's whole share then, the kept images reached it and the footprint its cap).
pub(crate) const LIMIT_PART: u64 = 32;

/// What the kept images may hold together under a limit of `limit` bytes ([`LIMIT_PART`]).
pub(crate) const fn budget(limit: u64) -> u64 {
    limit / LIMIT_PART
}

/// The memory the daemon may hold: the machine's `machine` bytes, or `value` GiB of
/// [`MEMORY_VAR`] where it is set and less. A value that is not a whole number of GiB above
/// zero is an error naming the variable.
pub(crate) fn limit(value: Option<&str>, machine: u64) -> Result<u64, String> {
    let Some(text) = value else {
        return Ok(machine);
    };
    match text.trim().parse::<u64>() {
        Ok(gib) if gib > 0 => Ok(machine.min(gib.saturating_mul(1 << 30))),
        // alloc: an error, once a start
        _ => Err(format!("{MEMORY_VAR}={text:?}: the daemon's memory is a whole number of GiB above 0")),
    }
}

/// What the budget needs of a kept image.
pub(crate) trait Weighed {
    /// The bytes it holds while kept between links.
    fn held(&self) -> u64;
    /// Whether a run maps it now: such an image is never let go.
    fn live(&self) -> bool;
}

/// The kept images by path id, what each weighs and the order they were linked in, held to
/// the budget.
pub(crate) struct Shelf<T> {
    /// Of each path, the image kept there: moved out for the link that relinks it.
    images: Vec<Option<T>>,
    /// Of each path, its kept image's bytes as it was kept ([`Weighed::held`]); 0 when none.
    bytes: Vec<u64>,
    /// Of each path, the link its image was last kept after: the order "least recently
    /// linked" goes by. Stays as it was while the image is taken out, so an image a compile
    /// gave back without linking it keeps its place.
    linked: Vec<u64>,
    /// Whether the path's image was let go past the budget and not taken since.
    let_go: Vec<bool>,
    /// The last link number given.
    links: u64,
    /// The kept images' bytes together.
    held: u64,
    /// How many of `images` are some.
    kept: u32,
    /// What they may hold together ([`budget`]).
    budget: u64,
}

/// One image let go past the budget: its path id and the bytes it weighed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct LetGo {
    pub id: u32,
    pub bytes: u64,
}

impl<T: Weighed> Shelf<T> {
    pub(crate) fn new(budget: u64) -> Shelf<T> {
        Shelf {
            images: Vec::new(), // alloc: none until the first path
            bytes: Vec::new(),  // alloc: none until the first path
            linked: Vec::new(), // alloc: none until the first path
            let_go: Vec::new(), // alloc: none until the first path
            links: 0,
            held: 0,
            kept: 0,
            budget,
        }
    }

    /// A path interned: none kept at it.
    pub(crate) fn path(&mut self) {
        self.images.push(None);
        self.bytes.push(0);
        self.linked.push(0);
        self.let_go.push(false);
    }

    /// The image kept at `id`, moved out for a link, and whether one was let go past the
    /// budget there since the path was last taken: said once, by the first take after.
    pub(crate) fn take(&mut self, id: u32) -> (Option<T>, bool) {
        let at = id as usize;
        self.held -= std::mem::take(&mut self.bytes[at]);
        let image = self.images[at].take();
        if image.is_some() {
            self.kept -= 1;
        }
        (image, std::mem::take(&mut self.let_go[at]))
    }

    /// `image` kept at `id`, weighed as it is now: after a link of it when `relinked`, else
    /// as it was taken (a compile that gave way), keeping its place in the order. Not held to
    /// the budget here ([`Shelf::evict`]).
    pub(crate) fn keep(&mut self, id: u32, image: T) {
        self.put(id, image, true);
    }

    /// As [`Shelf::keep`], for an image a compile gave back without linking it.
    pub(crate) fn put_back(&mut self, id: u32, image: T) {
        self.put(id, image, false);
    }

    fn put(&mut self, id: u32, image: T, relinked: bool) {
        let at = id as usize;
        let bytes = image.held();
        self.held = self.held - self.bytes[at] + bytes;
        self.bytes[at] = bytes;
        if relinked {
            self.links += 1;
            self.linked[at] = self.links;
        }
        self.let_go[at] = false;
        if self.images[at].replace(image).is_none() {
            self.kept += 1;
        }
    }

    /// The kept images' bytes together.
    pub(crate) fn held(&self) -> u64 {
        self.held
    }

    /// How many images are kept.
    pub(crate) fn kept(&self) -> u32 {
        self.kept
    }

    /// What they may hold together.
    pub(crate) fn budget(&self) -> u64 {
        self.budget
    }

    /// Every kept image.
    pub(crate) fn iter(&self) -> impl Iterator<Item = &T> {
        self.images.iter().flatten()
    }

    /// Lets go of kept images, least recently linked first, never a live one nor the one
    /// linked last, until the rest fit the budget. Each one let go is dropped here, before
    /// this returns: nothing else holds a kept image. What was let go, in that order.
    pub(crate) fn evict(&mut self) -> Vec<LetGo> {
        // alloc: none while the kept images fit
        let mut gone = Vec::new();
        if self.held <= self.budget {
            return gone;
        }
        // alloc: once per pass past the budget, a row per kept image
        let mut rows: Vec<(u64, u32)> = (self.images.iter().enumerate())
            .filter(|(at, image)| {
                image.as_ref().is_some_and(|it| !it.live()) && self.linked[*at] != self.links
            })
            .map(|(at, _)| (self.linked[at], at as u32))
            .collect();
        rows.sort_unstable();
        for (_, id) in rows {
            if self.held <= self.budget {
                break;
            }
            let at = id as usize;
            let bytes = self.bytes[at];
            // Dropped here: its regions given back and its heap freed.
            drop(self.take(id));
            self.let_go[at] = true;
            gone.push(LetGo { id, bytes });
        }
        gone
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A kept image as the budget sees it: its bytes, whether a run maps it, and a count of
    /// the images alive, which an image let go leaves.
    struct Toy {
        bytes: u64,
        live: bool,
        alive: std::rc::Rc<std::cell::Cell<u32>>,
    }

    impl Drop for Toy {
        fn drop(&mut self) {
            self.alive.set(self.alive.get() - 1);
        }
    }

    impl Weighed for Toy {
        fn held(&self) -> u64 {
            self.bytes
        }
        fn live(&self) -> bool {
            self.live
        }
    }

    fn shelf(budget: u64, paths: u32) -> (Shelf<Toy>, impl Fn(u64, bool) -> Toy) {
        let alive = std::rc::Rc::new(std::cell::Cell::new(0));
        let mut shelf = Shelf::new(budget);
        for _ in 0..paths {
            shelf.path();
        }
        let toy = move |bytes, live| {
            alive.set(alive.get() + 1);
            Toy { bytes, live, alive: alive.clone() } // clone: a test's refcount
        };
        (shelf, toy)
    }

    /// The invariant: after each link's image is kept and a pass run, the kept images hold no
    /// more than the budget unless the live ones and the last linked alone do; what is let go
    /// is dropped, least recently linked first; a path let go is said once by its next take,
    /// which finds none kept (its link lays it out whole). Control: with no pass the images
    /// pile up past the budget, as they did with none (fifteen's cold build, bcold14).
    #[test]
    fn kept_link_images_stay_within_the_budget_least_recently_linked_going_first() {
        const IMAGE: u64 = 100;
        let (mut shelf, toy) = shelf(3 * IMAGE, 10);
        for id in 0..10 {
            shelf.keep(id, toy(IMAGE, false));
            let gone = shelf.evict();
            assert!(shelf.held() <= shelf.budget(), "{} after path {id}", shelf.held());
            if id >= 3 {
                assert_eq!(gone, [LetGo { id: id - 3, bytes: IMAGE }], "after path {id}");
            }
        }
        assert_eq!((shelf.kept(), shelf.held()), (3, 3 * IMAGE));
        assert_eq!(shelf.iter().count(), 3, "every image let go is dropped");

        // A relink moves an image to the back of the order; a compile that gave way keeps its
        // place.
        let (image, said) = shelf.take(7);
        assert!(!said);
        shelf.keep(7, image.unwrap());
        let (image, _) = shelf.take(8);
        shelf.put_back(8, image.unwrap());
        shelf.keep(3, toy(IMAGE, false));
        assert_eq!(shelf.evict(), [LetGo { id: 8, bytes: IMAGE }]);

        // The path let go is told so once, and finds none: its next link lays it out whole.
        let (image, said) = shelf.take(0);
        assert!(image.is_none() && said, "a path let go past the budget");
        assert!(!shelf.take(0).1, "said once");
        assert!(!shelf.take(9).1, "a path kept within the budget was not let go");

        // Control: kept with no pass, they hold what every link left.
        let (mut unbounded, toy) = self::shelf(3 * IMAGE, 10);
        for id in 0..10 {
            unbounded.keep(id, toy(IMAGE, false));
        }
        assert_eq!(unbounded.held(), 10 * IMAGE, "the pass is what bounds them");
    }

    /// A live image and the one linked last are never let go, whatever they weigh: past the
    /// budget every other goes and they stay over it.
    #[test]
    fn a_live_image_and_the_last_linked_stay_over_the_budget() {
        let (mut shelf, toy) = shelf(100, 4);
        shelf.keep(0, toy(500, true));
        shelf.keep(1, toy(50, false));
        shelf.keep(2, toy(50, false));
        shelf.keep(3, toy(900, false));
        let gone: Vec<u32> = shelf.evict().iter().map(|it| it.id).collect(); // alloc: a test's
        assert_eq!(gone, [1, 2]);
        assert_eq!((shelf.kept(), shelf.held()), (2, 1400));
        assert!(shelf.evict().is_empty(), "nothing more can go");
    }

    /// The budget is a 32nd of the daemon's memory: the machine's, or `BLAZE_DAEMON_MEMORY_GB`
    /// where that is less; a value that is not a whole number of GiB is refused, naming it.
    #[test]
    fn the_budget_is_a_32nd_of_the_daemons_memory() {
        const GIB: u64 = 1 << 30;
        let machine = 128 * GIB;
        assert_eq!(limit(None, machine), Ok(machine));
        assert_eq!(limit(Some("84"), machine), Ok(84 * GIB));
        assert_eq!(limit(Some("200"), machine), Ok(machine), "never above the machine's");
        assert_eq!(budget(84 * GIB), 84 * GIB / 32);
        for bad in ["0", "lots", "-1", "1.5"] {
            let error = limit(Some(bad), machine).unwrap_err();
            assert!(error.contains(MEMORY_VAR), "{error}");
        }
    }
}
