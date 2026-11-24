//! Which codegens of a build wait for another's: a wide unit's codegen (one with most of the
//! build below it) runs with at most [`WIDE_CODEGENS`] others of its kind, each waiting for the
//! one [`WIDE_CODEGENS`] places before it in a chain ordered by depth.
//!
//! A codegen walks what its roots reach and compiles every instance of it, the generic code of
//! each crate below it included: a unit with most of the build below it instantiates most of
//! the build. Its walk holds what it describes (optimized MIR, the trait solver's goals and
//! their records, the pass's tables) until the unit ends, 15 GiB and more for one of the
//! diesel-heavy crates of fifteen (slackdb's walk alone, s62). Those crates come last, beside
//! each other: fifteen's cold build ran out of its 84 GiB six times in a row as two or three
//! of their codegens (whatsappdb, presage-store-diesel, fifteen-services, components) added
//! 15-25 GiB within two minutes to a tail of about 60 (bcold66-70). The threads still go to
//! every other task: what is ordered is only the wide codegens among themselves, by an edge
//! of the plane, and nothing is held back for memory or measured.
//!
//! A unit is wide when its dependencies, direct or not, are at least half of the most any unit
//! of the build has, and that most is at least [`WIDE_LEAST`]: a small build orders nothing.
//! The chain's order is the units' depth (the longest path of dependencies below each), then
//! their place: a unit's dependencies are all of a lesser depth, so an edge to an earlier link
//! of the chain never closes a cycle, and the order is near the order the units come ready in.
//! Under keep-going a failed codegen leaves the wide codegens chained after it skipped, as it
//! does its own link; their checks still run.
//!
//! A wide unit's check ([`Phase::Bodies`]) is in the chain too: its check waits for the
//! codegen of the wide unit before it, and its codegen for its own check, which otherwise runs
//! beside it. The two solve and lower the same bodies, each with a working set of its own, and
//! a wide unit's check is as heavy as its codegen: fifteen's cold build was killed at 84 GiB as
//! fifteen-core's check and codegen took the footprint from 71 to 88 GiB in 30 s with nothing
//! else running (bcold72), and, with codegen after the check but checks free, as fifteen-core's
//! check ran beside the other wide units' (bcold73, 69 -> 88 GiB in 45 s). The check's answers
//! stay in the crate's arena for the codegen after it, and a check that fails open leaves the
//! codegen to run; a codegen that fails leaves the checks chained after it skipped.
//!
//! [`Phase::Bodies`]: crate::serve::work::Phase::Bodies

#![forbid(unsafe_code)]

/// The variable that sets how many wide units' codegens run at once ([`chains`]): a whole
/// number of at least one, or `off` for no limit.
pub(crate) const WIDE_CODEGENS: &str = "BLAZE_WIDE_CODEGENS";

/// [`WIDE_CODEGENS`]'s value when unset.
const WIDE_CODEGENS_AT_ONCE: usize = 1;

/// The fewest dependencies the widest unit of a build has for its wide units to be ordered: a
/// build below it (a test's, a small crate's) runs every codegen as soon as it is ready.
pub(crate) const WIDE_LEAST: u32 = 256;

/// How many wide codegens may run at once by the request's `env`: `None` for no limit.
pub(crate) fn at_once(env: &[(String, String)]) -> Result<Option<usize>, String> {
    match env.iter().rev().find(|(name, _)| name == WIDE_CODEGENS).map(|(_, value)| value.as_str()) {
        None => Ok(Some(WIDE_CODEGENS_AT_ONCE)),
        Some("off") => Ok(None),
        Some(value) => match value.parse::<usize>() {
            Ok(at_once) if at_once > 0 => Ok(Some(at_once)),
            // alloc: error path
            _ => Err(format!(
                "{WIDE_CODEGENS}={value} is not a value blaze takes: how many codegens of the units \
                 with most of the build below them run at once, a whole number of at least 1, or `off`"
            )),
        },
    }
}

/// What the wide units' codegens wait for ([`chains`]), by unit.
pub(crate) struct Chains {
    /// The unit whose codegen a unit's codegen waits for: `None` for one that is not wide,
    /// that has no codegen in the build, or that is among the first `at_once` of the chain.
    pub(crate) after: Vec<Option<u32>>,
    /// Whether a unit with a codegen in the build is wide, so its codegen waits for its check.
    pub(crate) wide: Vec<bool>,
}

/// The chains of the wide units of `deps` (each unit's dependencies, by index) of which
/// `codegen` says which have a codegen in the build, `at_once` of them running at once.
pub(crate) fn chains(deps: &[Vec<usize>], codegen: &[bool], at_once: usize) -> Chains {
    assert_eq!(deps.len(), codegen.len(), "a codegen flag a unit");
    assert!(at_once > 0, "at least one wide codegen at once");
    let units = deps.len();
    let words = units.div_ceil(64);
    // alloc: once per build, a bit a unit of each unit's dependencies, and its depth
    let mut below = vec![0u64; units * words];
    let mut depth = vec![u32::MAX; units];
    // A unit's dependencies are laid out before it, in a walk from each unit down.
    let mut stack = Vec::new(); // alloc: once per build, the walk's
    for root in 0..units {
        if depth[root] != u32::MAX {
            continue;
        }
        stack.push((root, false));
        while let Some((at, expanded)) = stack.pop() {
            if depth[at] != u32::MAX {
                continue;
            }
            if !expanded {
                stack.push((at, true));
                stack.extend(deps[at].iter().filter(|&&dep| depth[dep] == u32::MAX).map(|&dep| (dep, false)));
                continue;
            }
            let mut deepest = 0;
            for &dep in &deps[at] {
                assert!(depth[dep] != u32::MAX, "unit {at} depends on unit {dep}, which depends on it");
                deepest = deepest.max(depth[dep] + 1);
                below[at * words + dep / 64] |= 1 << (dep % 64);
                for word in 0..words {
                    let of_dep = below[dep * words + word];
                    below[at * words + word] |= of_dep;
                }
            }
            depth[at] = deepest;
        }
    }
    let counts: Vec<u32> = (0..units)
        .map(|at| below[at * words..(at + 1) * words].iter().map(|it| it.count_ones()).sum())
        .collect(); // alloc: once per build, a count a unit
    let widest = counts.iter().copied().max().unwrap_or(0);
    let mut chained = vec![None; units]; // alloc: once per build, a link a unit
    let mut is_wide = vec![false; units]; // alloc: once per build, a flag a unit
    if widest < WIDE_LEAST {
        return Chains { after: chained, wide: is_wide };
    }
    let mut wide: Vec<usize> =
        (0..units).filter(|&at| codegen[at] && counts[at] >= widest.div_ceil(2)).collect(); // alloc: once per build, the wide units
    wide.sort_by_key(|&at| (depth[at], at));
    for &at in &wide {
        is_wide[at] = true;
    }
    for (place, &at) in wide.iter().enumerate().skip(at_once) {
        chained[at] = Some(u32::try_from(wide[place - at_once]).expect("under 2^32 units"));
    }
    Chains { after: chained, wide: is_wide }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A build of `leaves` crates each on the last, and three wide crates on all of them: two
    /// side by side, and one on both.
    fn build(leaves: usize) -> Vec<Vec<usize>> {
        let mut deps: Vec<Vec<usize>> = (0..leaves).map(|at| (0..at).collect()).collect();
        let all: Vec<usize> = (0..leaves).collect();
        deps.push(all.clone());
        deps.push(all.clone());
        deps.push([all, vec![leaves, leaves + 1]].concat());
        deps
    }

    #[test]
    fn the_codegens_of_the_units_with_most_of_the_build_below_them_wait_for_each_other_in_order_of_depth() {
        let leaves = 300;
        let deps = build(leaves);
        let codegen = vec![true; deps.len()];
        let one = chains(&deps, &codegen, 1).after;
        // The leaves from the 151st on have half of the widest's 302 below them: wide, and
        // each is deeper than the one before.
        assert_eq!(one[..151], vec![None; 151][..]);
        for at in 152..leaves {
            assert_eq!(one[at], Some(at as u32 - 1), "leaf {at}");
        }
        // The two side by side are of one depth, in their order; the last is deeper.
        assert_eq!(one[leaves], Some(leaves as u32 - 1));
        assert_eq!(one[leaves + 1], Some(leaves as u32));
        assert_eq!(one[leaves + 2], Some(leaves as u32 + 1));
        let two = chains(&deps, &codegen, 2).after;
        assert_eq!(two[151], None);
        assert_eq!(two[152], None);
        assert_eq!(two[153], Some(151));
        assert_eq!(two[leaves + 1], Some(leaves as u32 - 1));
        assert_eq!(two[leaves + 2], Some(leaves as u32));
    }

    #[test]
    fn a_unit_with_no_codegen_or_a_small_build_waits_for_nothing() {
        let deps = build(300);
        let mut codegen = vec![true; deps.len()];
        codegen[300] = false;
        let Chains { after: chained, wide } = chains(&deps, &codegen, 1);
        assert!(!wide[300] && wide[301] && wide[302] && wide[151] && !wide[150]);
        assert_eq!(chained[300], None);
        assert_eq!(chained[301], Some(299), "the wide unit with no codegen is no link");
        let small = build(100);
        let small = chains(&small, &vec![true; small.len()], 1);
        assert!(small.after.iter().all(Option::is_none) && small.wide.iter().all(|it| !it));
    }

    #[test]
    fn the_variable_sets_how_many_run_at_once() {
        let env = |value: &str| vec![(WIDE_CODEGENS.to_owned(), value.to_owned())];
        assert_eq!(at_once(&[]), Ok(Some(WIDE_CODEGENS_AT_ONCE)));
        assert_eq!(at_once(&env("3")), Ok(Some(3)));
        assert_eq!(at_once(&env("off")), Ok(None));
        assert!(at_once(&env("0")).is_err());
        assert!(at_once(&env("many")).is_err());
    }
}
