# seize

- Upstream: https://github.com/ibraheemdev/seize, crates.io `seize` 0.5.1 (sha256
  5b55fb86dfd3a2f5f76ea78310a88f96c4ea21a3031f8d212443d56123fd0521, the checksum `Cargo.lock`
  had for it; git 4e746342f6b8a383234b491d3cf4cae697fdad28).
- Licence: MIT (LICENSE).
- Left out: `Cargo.toml.orig`, `Cargo.lock`, `.github`, `.gitignore`, `rustfmt.toml`,
  `.cargo_vcs_info.json`, `.cargo-ok`; `Cargo.toml` is the published one less its generated
  header.
- Excluded from the workspace (root `Cargo.toml`), like `vendor/rustls`: its tests and benches
  need dev-dependencies blaze has no use for.

## Why

papaya's maps (`blaze_hash::SharedMap`, `SharedSet`, `SharedByHash`) protect what they read with
seize guards, and a guard is entered for the thread it runs on: `Thread::current()` reads the
thread-local `THREAD` for the thread's id, and the guard keeps that thread's reservation and
counts itself in the reservation's `guards`, a `Cell`. Upstream marks `Thread::current` `#[inline]`,
so it is inlined into every `pin()` of every map, and from there into whatever blaze function pins.
LLVM takes a thread-local's address once per function (AGENTS.md rule 27). A blaze function that
pins a map, parks its fiber, resumes on another worker and pins again enters the second guard with
the first worker's `THREAD`: that worker's id and reservation, counted in a `Cell` the worker itself
is counting in. A lost count leaves the worker's reservation while it still reads a table, the table
is reclaimed under it, and its memory is handed to the next allocation.

That is the papaya panic of the cold Fifteen build bcold9 (2026-11-22): six units failed with
`called Option::unwrap() on a None value` at papaya 0.2.5 `raw/mod.rs:2008`, `help_copy`'s
`table.next_table().unwrap()`, each in `blaze_codegen::flight::Flights`'s `running` map, and the
daemon then died of SIGSEGV. papaya sets a table's `next` once and never clears it, and
`prepare_retry_insert` had just set it, so it reads null only when the table was freed and its
memory reused (a new table is allocated zeroed). The codegen walk's `par::map` closure
(`blaze_graph::par::extend_init` of `Build::fly`, with `Flights::ask`, `prepare_one` and the pump's
waits inlined into it) loaded `THREAD`'s address once at its entry, kept it in `x28` across the
waits, and read it before each `landed` and `running` pin.

blaze's own thread-local readers are `#[inline(never)]` for this reason (`pool::local`,
`sched::host::job_here`), and the `thread_local_in_waiting_fn` lint finds a read in a function
that may park or in a callee inlined into one; a read three calls down in another crate, as this
one, is past what it sees.

## Changes

1. `Thread::current` (`src/raw/tls/thread_id.rs`) is `#[inline(never)]`, so `THREAD` is read anew
   at each call: every guard entered, every `OwnedGuard` retire and every `thread_id()` asks for
   the thread it runs on. It is the one place seize reads `THREAD` outside its slow path and the
   thread-exit destructor. Cost: one call per `pin()`.

`blaze_graph::pool`'s test
`a_job_resumed_on_another_worker_pins_a_shared_map_as_that_worker` fails without the change in a
release build (the second pin enters with the first worker's seize thread) and passes with it.

## Removal

When upstream reads `THREAD` in a function that is never inlined (report upstream), or blaze runs
no fiber that pins a map across a wait.
