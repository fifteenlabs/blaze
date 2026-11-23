//! A `staticlib`'s archive ([`crate::staticlib`]): its object read back as Mach-O arm64
//! `MH_OBJECT`, then linked into a program two ways and run, as a C build and a Rust build link
//! one: by the machine's `cc` (ld64), the way cubeb-sys' CMake build takes cubeb-coreaudio-rs',
//! and by blaze-link, beside Rust code that defines one of the archive's names itself.
//!
//! The archive's program, hand-assembled arm64: `blaze_answer` calls a local function that
//! loads 41 from a datum (a branch, a page and a page offset to local symbols) and adds 1;
//! `blaze_table` is a static holding the datum's address (an `UNSIGNED`); `blaze_tls` reads a
//! thread-local holding 5 through its descriptor (`TLVP_LOAD_*`, `__thread_vars`);
//! `blaze_via_name` jumps to `shared_name` by its name, which the archive defines (7) and the
//! program linking it defines too (9): the archive's code keeps its own.

use std::sync::Arc;

use blaze_codegen::{
    Arch, CompiledFunction, Data, Init, Linkage, RelocKind, Relocation, Static, Target, Unwind,
};
use blaze_ids::ContentId;
use blaze_items::ItemKey;
use object::read::macho::{MachHeader as _, MachOFile64};
use object::{Object as _, ObjectSymbol as _, macho};

use super::{Change, Disk, Image, Native, NativeKind, TO, contents, id, key, name, output};
use crate::output::Platform;
use crate::staticlib::{Program, archive, object};
use crate::{Format, Output, OutputKind};

fn macos(kind: OutputKind) -> Output {
    Output {
        format: Format::MachO,
        arch: Arch::Aarch64,
        kind,
        interpreter: None,
        platform: Some(Platform { platform: 1, minimum: 0x000b_0000, sdk: 0x000f_0000 }),
        triple: "aarch64-apple-darwin".into(),
        ..output(false)
    }
}

fn words(code: &[u32]) -> Vec<u8> {
    code.iter().flat_map(|it| it.to_le_bytes()).collect()
}

fn function(n: u8, code: &[u32], relocs: Vec<Relocation>) -> CompiledFunction {
    CompiledFunction {
        key: key(n),
        arch: Arch::Aarch64,
        align: 4,
        code: words(code),
        relocs: relocs.into(),
        data: Vec::new(),
        inlined: Vec::new(),
        side: None,
        unwind: None,
        lines: Vec::new(),
        coverage: None,
        profile: None,
    }
}

fn reloc(at: u32, kind: RelocKind, target: Target) -> Relocation {
    Relocation { at, kind, target, addend: 0 }
}

const STP: u32 = 0xa9bf_7bfd; // stp x29, x30, [sp, #-16]!
const MOV_FP: u32 = 0x9100_03fd; // mov x29, sp
const LDP: u32 = 0xa8c1_7bfd; // ldp x29, x30, [sp], #16
const RET: u32 = 0xd65f_03c0;

/// The archive's program: its functions, statics and names.
fn program() -> (
    Vec<Arc<CompiledFunction>>,
    Vec<Static>,
    Vec<(blaze_codegen::InstanceKey, String, Linkage)>,
    Vec<(ItemKey, ContentId, String, Linkage)>,
) {
    let datum = Data::new(4, 41u32.to_le_bytes().to_vec(), Vec::<Relocation>::new().into());
    let mut inner = function(
        1,
        &[0x9000_0008, 0xb940_0100, RET], // adrp x8, D@PAGE; ldr w0, [x8, D@PAGEOFF]; ret
        vec![
            reloc(0, RelocKind::AdrpPage21, Target::Data(datum.id)),
            reloc(4, RelocKind::PageOffset12, Target::Data(datum.id)),
        ],
    );
    inner.data.push(datum.clone());
    let mut answer = function(
        2,
        &[STP, MOV_FP, 0x9400_0000, 0x1100_0400, LDP, RET], // bl inner; add w0, w0, #1
        vec![reloc(8, RelocKind::Call26, Target::Direct(key(1)))],
    );
    answer.unwind = Some(Unwind::Dwarf {
        code_align: 4,
        data_align: -8,
        return_address: 30,
        cie: vec![0x0c, 0x1f, 0x00], // DW_CFA_def_cfa sp, 0
        fde: Vec::new(),
        personality: None,
        lsda: None,
    });
    let shared = function(3, &[0x5280_00e0, RET], Vec::new()); // mov w0, #7
    let via_name = function(
        4,
        &[0x1400_0000], // b shared_name
        vec![reloc(0, RelocKind::Call26, Target::Extern("shared_name".into()))],
    );
    let tls_item = ItemKey(id(50));
    let tls = function(
        5,
        &[
            STP,
            MOV_FP,
            0x9000_0000, // adrp x0, T@TLVPPAGE
            0xf940_0000, // ldr x0, [x0, T@TLVPPAGEOFF]
            0xf940_0008, // ldr x8, [x0]
            0xd63f_0100, // blr x8
            0xb940_0000, // ldr w0, [x0]
            LDP,
            RET,
        ],
        vec![
            reloc(8, RelocKind::TlvPage21, Target::Static { item: tls_item, instance: id(51) }),
            reloc(
                12,
                RelocKind::TlvPageOffset12,
                Target::Static { item: tls_item, instance: id(51) },
            ),
        ],
    );
    let statics = vec![
        Static {
            item: ItemKey(id(60)),
            instance: id(61),
            align: 8,
            init: Init::Bytes {
                bytes: vec![0xaa; 8],
                relocs: vec![reloc(0, RelocKind::Abs64, Target::Data(datum.id))].into(),
            },
            data: vec![datum],
            mutable: false,
            thread_local: false,
            section: None,
            imports: Vec::new(),
        },
        Static {
            item: tls_item,
            instance: id(51),
            align: 4,
            init: Init::Bytes {
                bytes: 5u32.to_le_bytes().to_vec(),
                relocs: Vec::<Relocation>::new().into(),
            },
            data: Vec::new(),
            mutable: true,
            thread_local: true,
            section: None,
            imports: Vec::new(),
        },
    ];
    let symbols = vec![
        (key(2), "blaze_answer".to_owned(), Linkage::Strong),
        (key(3), "shared_name".to_owned(), Linkage::Strong),
        (key(4), "blaze_via_name".to_owned(), Linkage::Strong),
        (key(5), "blaze_tls".to_owned(), Linkage::Strong),
    ];
    let static_symbols = vec![(ItemKey(id(60)), id(61), "blaze_table".to_owned(), Linkage::Strong)];
    let functions = [inner, answer, shared, via_name, tls].into_iter().map(Arc::new).collect();
    (functions, statics, symbols, static_symbols)
}

/// The archive of [`program`]: one member, its object.
fn archived() -> (Vec<u8>, Vec<u8>) {
    let (functions, statics, symbols, static_symbols) = program();
    let debug_names = vec![(key(1), "lib::inner".to_owned())];
    let program = Program {
        functions: &functions,
        statics: &statics,
        symbols: &symbols,
        static_symbols: &static_symbols,
        debug_names: &debug_names,
        spans: &[],
    };
    let shared = OutputKind::Shared { name: "libblaze.a".into(), exports: Vec::new() };
    let object = object(&macos(shared), &program).unwrap_or_else(|why| panic!("{why}"));
    let archive = archive(Format::MachO, &[("blaze.o", &object)]).unwrap();
    (object, archive)
}

#[test]
fn a_staticlib_is_an_archive_of_one_relocatable_object_with_its_names_weak() {
    let (bytes, archive) = archived();
    let file = MachOFile64::<object::Endianness>::parse(&bytes[..]).unwrap();
    let header = file.macho_header();
    assert_eq!(header.filetype(object::Endianness::Little), macho::MH_OBJECT);
    assert_eq!(header.cputype(object::Endianness::Little), macho::CPU_TYPE_ARM64);
    assert!(header.flags(object::Endianness::Little).0 & macho::MH_SUBSECTIONS_VIA_SYMBOLS.0 != 0);
    let global = |name: &str| {
        file.symbols()
            .find(|it| it.name() == Ok(name) && it.is_global())
            .unwrap_or_else(|| panic!("no global {name}"))
    };
    for name in ["_blaze_answer", "_shared_name", "_blaze_via_name", "_blaze_tls", "_blaze_table"] {
        let symbol = global(name);
        assert!(symbol.is_definition() && symbol.is_weak(), "{name}: {symbol:?}");
    }
    // The datum, the function code calls and the thread-local are local symbols; only the
    // loader's thunk is undefined.
    let undefined: Vec<_> =
        file.symbols().filter(|it| it.is_undefined()).map(|it| it.name().unwrap()).collect();
    assert_eq!(undefined, ["__tlv_bootstrap"]);
    assert!(file.symbols().any(|it| it.name() == Ok("_lib::inner") && it.is_local()));

    let parsed = object::read::archive::ArchiveFile::parse(&archive[..]).unwrap();
    let members: Vec<_> = parsed.members().map(|it| it.unwrap().name().to_vec()).collect();
    assert_eq!(members, [b"blaze.o".to_vec()]);
    let index: Vec<_> =
        parsed.symbols().unwrap().unwrap().map(|it| it.unwrap().name().to_vec()).collect();
    assert!(index.contains(&b"_blaze_answer".to_vec()), "{index:?}");
}

/// libSystem's functions the programs bind, as the SDK's `libSystem.tbd` exports them.
const LIBSYSTEM: &str = "--- !tapi-tbd\ntbd-version: 4\ntargets: [ arm64-macos ]\n\
                         install-name: /usr/lib/libSystem.B.dylib\nexports:\n  - targets: [ arm64-macos ]\n    \
                         symbols: [ __tlv_bootstrap ]\n...\n";

#[test]
fn a_staticlib_links_into_a_rust_program_that_defines_one_of_its_names() {
    let (_, archive) = archived();
    // `main` adds what the archive's four names give: 42 + 41 + 7 + 5 = 95 (not 97, which
    // would be the program's own `shared_name` taking the archive's call).
    let main = function(
        10,
        &[
            STP,
            0xa9bf_53f3, // stp x19, x20, [sp, #-16]!
            0x9400_0000, // bl blaze_answer
            0x2a00_03f3, // mov w19, w0
            0x9000_0008, // adrp x8, blaze_table@GOTPAGE
            0xf940_0108, // ldr x8, [x8, blaze_table@GOTPAGEOFF]
            0xf940_0108, // ldr x8, [x8]
            0xb940_0108, // ldr w8, [x8]
            0x0b08_0273, // add w19, w19, w8
            0x9400_0000, // bl blaze_via_name
            0x0b00_0273, // add w19, w19, w0
            0x9400_0000, // bl blaze_tls
            0x0b00_0260, // add w0, w19, w0
            0xa8c1_53f3, // ldp x19, x20, [sp], #16
            LDP,
            RET,
        ],
        vec![
            reloc(8, RelocKind::Call26, Target::Extern("blaze_answer".into())),
            reloc(16, RelocKind::GotPage21, Target::Extern("blaze_table".into())),
            reloc(20, RelocKind::GotPageOffset12, Target::Extern("blaze_table".into())),
            reloc(36, RelocKind::Call26, Target::Extern("blaze_via_name".into())),
            reloc(44, RelocKind::Call26, Target::Extern("blaze_tls".into())),
        ],
    );
    let own = function(11, &[0x5280_0120, RET], Vec::new()); // mov w0, #9
    let archive: Arc<[u8]> = archive.into();
    let libsystem: Arc<[u8]> = LIBSYSTEM.as_bytes().into();
    let mut image =
        Image::new(name(TO), macos(OutputKind::Executable { entry: "main".into() })).unwrap();
    let change = Change {
        added: vec![&main, &own],
        names: vec![
            ("main".to_owned(), Target::Direct(key(10))),
            ("shared_name".to_owned(), Target::Direct(key(11))),
        ],
        natives: vec![
            Native {
                id: id(100),
                name: "/x/libblaze.a",
                bytes: &archive,
                kind: NativeKind::Archive { whole: false },
                order: 0,
            },
            Native {
                id: id(101),
                name: "/sdk/usr/lib/libSystem.tbd",
                bytes: &libsystem,
                kind: NativeKind::Shared { as_needed: false },
                order: 1,
            },
        ],
        ..Change::default()
    };
    let mut disk = Disk::default();
    disk.link(&mut image, change).unwrap_or_else(|error| panic!("linking the staticlib: {error}"));
    let bytes = contents(disk.file(TO));
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return;
    }
    let dir = blaze_core::temp::TempDir::for_test("blaze-link-staticlib-rust-");
    let program = dir.join("main");
    std::fs::write(&program, &bytes).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let status = std::process::Command::new(&program).status().unwrap();
    assert_eq!(status.code(), Some(95), "{}: {status}", program.display());
}

/// The archive linked by the machine's C compiler, as a C build takes a Rust library's: ld64
/// takes the object, and the program defining `shared_name` itself is no duplicate.
#[test]
fn a_staticlib_links_into_a_c_program_with_the_machines_linker() {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return;
    }
    let (_, archive) = archived();
    let dir = blaze_core::temp::TempDir::for_test("blaze-link-staticlib-c-");
    std::fs::write(dir.join("libblaze.a"), &archive).unwrap();
    std::fs::write(
        dir.join("main.c"),
        "extern int blaze_answer(void), blaze_via_name(void), blaze_tls(void);\n\
         extern const unsigned *const blaze_table;\n\
         int shared_name(void) { return 9; }\n\
         int main(void) { return blaze_answer() + (int)*blaze_table + blaze_via_name() + blaze_tls(); }\n",
    )
    .unwrap();
    let program = dir.join("main");
    let built = std::process::Command::new("cc")
        .arg("-o")
        .arg(&program)
        .arg(dir.join("main.c"))
        .arg(dir.join("libblaze.a"))
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "cc: {}\n{}",
        built.status,
        String::from_utf8_lossy(&built.stderr)
    );
    let said = String::from_utf8_lossy(&built.stderr);
    assert!(!said.contains("warning"), "ld64 warned of the archive: {said}");
    let status = std::process::Command::new(&program).status().unwrap();
    assert_eq!(status.code(), Some(95), "{}: {status}", program.display());
}
