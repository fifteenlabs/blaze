//! A build finished by a fresh daemon: once only wide units ([`super::wide`]) are left of a
//! build whose front end the daemon swapped mid-build, the first of them to check asks the
//! daemon to stop instead (its images written, as `blaze stop` writes them), and the client
//! asks the same build of a daemon it starts anew, which serves every finished dependency from
//! its image and checks and generates the wide units over a front end that holds nothing else.
//!
//! A swap ([`super::super::unit`]'s `Swap`) serves finished dependencies from their images and
//! renews the served crates their dependents regrew; what each drops stays behind in the
//! process (interned types of every crate lowered again, the solver's global tables), and a
//! renewal drops every workspace member that read a renewed arena, which the next unit lowers
//! again from source. Fifteen's cold build made 22 renewals, and its last wide unit's check,
//! fifteen-core's, ran over a floor of 66 GiB and was killed at 84 three times in a row at
//! 9,897 of 9,911 units (bcold72, 76, 77); the same check in a fresh daemon over the same
//! home, every finished dependency served, peaked at 75.5 GiB (bcold77's resume). What is
//! restarted for is what the process kept, never a measure of memory: the gate is the build's
//! own progress (nothing but wide units left) and the churn it went through (a swap made).
//!
//! The gate is a unit's check ([`Phase::Bodies`]) as its task starts, before it reads a thing:
//! a wide unit's check waits for the codegen of the wide unit before it, so nothing else of the
//! build runs then. The check ends failed for the plane, which skips what is after it, and the
//! loop says [`blaze_api::Response::Stopping`] to the build's client and stops the daemon; the
//! client, which heard the daemon stop while its build ran, asks the build again. A fresh
//! daemon has made no swap, so the gate stays shut for it unless it swaps in turn.
//!
//! [`Phase::Bodies`]: crate::serve::work::Phase::Bodies

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// The variable that turns the restart off (`off`); on by default.
pub(crate) const RESTART: &str = "BLAZE_RESTART_WIDE";

/// Whether the request's `env` leaves the restart on.
pub(crate) fn on(env: &[(String, String)]) -> Result<bool, String> {
    match env.iter().rev().find(|(name, _)| name == RESTART).map(|(_, value)| value.as_str()) {
        None | Some("on") => Ok(true),
        Some("off") => Ok(false),
        // alloc: error path
        Some(value) => Err(format!(
            "{RESTART}={value} is not a value blaze takes: `off` builds the wide units left of a \
             swapped build in the daemon that swapped, `on` (the default) in a fresh one"
        )),
    }
}

/// A build's gate: which units are wide, how many units that are not are still to settle, and
/// whether it has opened.
pub(crate) struct Restart {
    /// By unit, whether it is wide; empty for a build that restarts for nothing.
    wide: Box<[bool]>,
    /// The built units that are not wide and have not settled.
    narrow_left: AtomicUsize,
    /// Whether the gate opened: once a build.
    opened: AtomicBool,
}

impl Restart {
    /// A gate that never opens.
    pub(crate) fn never() -> Restart {
        Restart { wide: Box::default(), narrow_left: AtomicUsize::new(0), opened: AtomicBool::new(true) }
    }

    /// The gate of a build whose units `built` says are built and `wide` says are wide.
    pub(crate) fn of(wide: &[bool], built: impl Fn(usize) -> bool) -> Restart {
        if !wide.iter().any(|it| *it) {
            return Restart::never();
        }
        let narrow = (0..wide.len()).filter(|&at| built(at) && !wide[at]).count();
        Restart {
            wide: wide.into(), // alloc: once per build, a flag a unit
            narrow_left: AtomicUsize::new(narrow),
            opened: AtomicBool::new(false),
        }
    }

    /// On the loop: unit `unit` settled (done or failed).
    pub(crate) fn settled(&self, unit: usize) {
        if self.wide.get(unit) == Some(&false) {
            _ = self.narrow_left.fetch_update(Ordering::AcqRel, Ordering::Acquire, |it| it.checked_sub(1));
        }
    }

    /// On a worker, as unit `unit`'s check starts: whether the daemon is to stop before it,
    /// `swapped` saying whether its front end was swapped. True once at most.
    pub(crate) fn opens(&self, unit: usize, swapped: bool) -> bool {
        swapped
            && self.wide.get(unit) == Some(&true)
            && self.narrow_left.load(Ordering::Acquire) == 0
            && !self.opened.swap(true, Ordering::AcqRel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gate_opens_at_a_wide_check_once_every_other_unit_settled_after_a_swap() {
        // Units 0-2 narrow, 3 and 4 wide; unit 2 is not built (fresh).
        let gate = Restart::of(&[false, false, false, true, true], |at| at != 2);
        assert!(!gate.opens(3, true), "two narrow units left");
        gate.settled(0);
        gate.settled(3);
        assert!(!gate.opens(3, true), "one narrow unit left");
        gate.settled(1);
        assert!(!gate.opens(3, false), "no swap made");
        assert!(!gate.opens(1, true), "a narrow unit's check is no gate");
        assert!(gate.opens(4, true));
        assert!(!gate.opens(4, true), "once a build");
    }

    #[test]
    fn a_build_with_no_wide_unit_never_restarts() {
        let gate = Restart::of(&[false, false], |_| true);
        gate.settled(0);
        gate.settled(1);
        assert!(!gate.opens(0, true));
        assert!(!gate.opens(1, true));
    }

    #[test]
    fn the_variable_turns_it_off() {
        let env = |value: &str| vec![(RESTART.to_owned(), value.to_owned())];
        assert_eq!(on(&[]), Ok(true));
        assert_eq!(on(&env("off")), Ok(false));
        assert_eq!(on(&env("on")), Ok(true));
        assert!(on(&env("2")).is_err());
    }
}
