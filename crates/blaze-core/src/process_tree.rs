//! What the processes of a running program do, read from outside it: every process running a
//! program and all their descendants, and the CPU time they have used together. A build
//! script's bound (blaze-cargo's `Quiet`) reads it beside the sandbox's record of what the run
//! read: a run whose processes start and end, or use CPU, is working even when it reads nothing
//! (a CMake build whose compiles go through a compiler server, `sccache`, which reads its
//! files outside the sandbox and answers as its queue allows).

use std::path::Path;

/// One look at a program's processes: their ids, sorted, and their CPU time summed in a unit
/// of the platform's own (only compared with another look of the same platform).
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Seen {
    pub pids: Vec<u32>,
    pub cpu: u64,
}

impl Seen {
    /// Whether the processes worked between `before` and this look: one started or ended, or
    /// together they used CPU.
    pub fn worked_since(&self, before: &Seen) -> bool {
        self.cpu > before.cpu || self.pids != before.pids
    }
}

/// The processes running `program` (by their executable's path) and every descendant of
/// theirs, and their CPU time: `None` where the platform's processes are not read, or the
/// reading failed.
pub fn of_program(program: &Path) -> Option<Seen> {
    let program = std::fs::canonicalize(program).ok()?;
    let all = table()?;
    let mut roots: Vec<u32> = all
        .iter()
        .filter(|it| it.exe.as_deref() == Some(program.as_path()))
        .map(|it| it.pid)
        .collect(); // alloc: once a look, the program's own processes
    let mut pids = Vec::new(); // alloc: once a look
    while let Some(pid) = roots.pop() {
        if pids.contains(&pid) {
            continue;
        }
        pids.push(pid);
        roots.extend(all.iter().filter(|it| it.parent == pid).map(|it| it.pid));
    }
    pids.sort_unstable();
    let cpu = all.iter().filter(|it| pids.binary_search(&it.pid).is_ok()).map(|it| it.cpu).sum();
    Some(Seen { pids, cpu })
}

/// A process as [`table`] reads it.
struct Row {
    pid: u32,
    parent: u32,
    exe: Option<std::path::PathBuf>,
    cpu: u64,
}

/// Every process now, with its parent, executable and CPU time; one that ends while it is read
/// is left out.
#[cfg(target_os = "macos")]
fn table() -> Option<Vec<Row>> {
    use std::os::unix::ffi::OsStrExt as _;
    let mut pids = Vec::new(); // alloc: once a look
    crate::raw::all_pids(&mut pids).ok()?;
    let mut path = Vec::new(); // alloc: once a look, reused by every process
    let mut rows = Vec::with_capacity(pids.len()); // alloc: once a look
    for pid in pids.into_iter().filter(|it| *it > 0) {
        let Ok(parent) = crate::raw::parent(pid) else { continue };
        let exe = crate::raw::path_of(pid, &mut path)
            .ok()
            .map(|()| std::path::PathBuf::from(std::ffi::OsStr::from_bytes(&path)));
        let cpu = crate::raw::cpu_units(pid).unwrap_or(0);
        rows.push(Row {
            pid: pid.unsigned_abs(),
            parent: parent.unsigned_abs(),
            exe,
            cpu,
        });
    }
    Some(rows)
}

/// As the macOS one, from `/proc`: `stat`'s parent and clock ticks of user and system time,
/// `exe`'s link.
#[cfg(target_os = "linux")]
fn table() -> Option<Vec<Row>> {
    let mut rows = Vec::new(); // alloc: once a look
    for entry in std::fs::read_dir("/proc").ok()?.flatten() {
        let Some(pid) = entry.file_name().to_str().and_then(|it| it.parse::<u32>().ok()) else {
            continue;
        };
        let Ok(stat) = std::fs::read_to_string(entry.path().join("stat")) else { continue };
        // After the command's closing parenthesis: state, parent, ..., utime (14), stime (15).
        let Some(rest) = stat.rfind(')').map(|at| &stat[at + 1..]) else { continue };
        let fields: Vec<&str> = rest.split_whitespace().collect(); // alloc: once a process
        let (Some(parent), Some(user), Some(system)) = (
            fields.get(1).and_then(|it| it.parse::<u32>().ok()),
            fields.get(11).and_then(|it| it.parse::<u64>().ok()),
            fields.get(12).and_then(|it| it.parse::<u64>().ok()),
        ) else {
            continue;
        };
        let exe = std::fs::read_link(entry.path().join("exe")).ok();
        rows.push(Row { pid, parent, exe, cpu: user + system });
    }
    Some(rows)
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn table() -> Option<Vec<Row>> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_change_of_processes_or_more_cpu_is_work() {
        let before = Seen { pids: vec![1, 2], cpu: 10 };
        assert!(!Seen { pids: vec![1, 2], cpu: 10 }.worked_since(&before));
        assert!(Seen { pids: vec![1, 2], cpu: 11 }.worked_since(&before));
        assert!(Seen { pids: vec![1, 3], cpu: 10 }.worked_since(&before));
        assert!(Seen { pids: vec![1], cpu: 10 }.worked_since(&before));
    }

    /// The test binary's own processes: itself, found by its executable, and a child it
    /// started, found as its descendant.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn a_programs_processes_are_it_and_its_descendants() {
        let me = std::env::current_exe().expect("the test's own executable");
        let mut child = std::process::Command::new("sleep").arg("5").spawn().expect("sleep");
        let seen = of_program(&me).expect("this platform's processes are read");
        let own = std::process::id();
        assert!(seen.pids.contains(&own), "{own} in {seen:?}");
        assert!(seen.pids.contains(&child.id()), "the child {} in {seen:?}", child.id());
        let busy = (0..2_000_000u64).fold(0u64, |acc, it| acc.wrapping_add(it * it));
        assert!(busy > 0);
        let again = of_program(&me).expect("read again");
        assert!(again.cpu >= seen.cpu, "{again:?} after {seen:?}");
        _ = child.kill();
        _ = child.wait();
    }
}
