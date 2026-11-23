//! A library's `staticlib`: what a C build links a Rust library into its program by
//! (cubeb-sys' CMake building cubeb-coreaudio-rs).
//!
//! The program a `staticlib` holds (the library's exports, the allocator shim and what every
//! crate keeps by name, with all they reach, the standard library's code among it) is written
//! as one relocatable object ([`object`]) and archived with the members of the static
//! libraries its crates bundle ([`archive`]), as rustc's archive holds its objects and theirs.
//! The image linker is not run: nothing is placed at an address, every reference the code
//! makes stays a relocation for the linker that takes the archive.
//!
//! Every function, datum and static is a local symbol of the object, and code refers to it by
//! that symbol, never by a name the final link resolves: a Rust program linking the archive
//! has a standard library of its own, whose definitions must not take the place of this one's
//! (two allocators freeing each other's memory). The names the program defines for code
//! outside it (`#[no_mangle]`, `#[export_name]`) are global and weak: a program that defines
//! one too (the standard library's `rust_eh_personality`, its allocator's names) keeps its
//! own, and the archive's copy is no duplicate symbol. A function's name is a branch to it, an
//! atom of its own, so the linker that drops the name drops only the branch. A name the program refers to and does
//! not define is undefined, for the final link: libSystem, a C library beside it.
//!
//! Written for Mach-O arm64, the object as clang writes one: `MH_SUBSECTIONS_VIA_SYMBOLS`
//! (each piece starts at a symbol, so the linker keeps only what is reached), thread-locals as
//! `__thread_vars` descriptors over a `__thread_data`/`__thread_bss` template, call frame
//! information in `__eh_frame` with its pointers as a SUBTRACTOR of the section's start and an
//! UNSIGNED of the function. Positions (`Location` records) and composed texts are made here
//! from the span tables, as an image's link makes them ([`crate::position`]).

use std::alloc::Global;
use std::collections::BTreeMap;
use std::sync::Arc;

use blaze_codegen::{
    Arch, CompiledFunction, Data, InstanceKey, Linkage, RelocKind, Relocs, Static, Target, Unwind,
};
use blaze_format::SpanRef;
use blaze_hash::{HashMap, HashSet};
use blaze_ids::ContentId;
use blaze_items::ItemKey;
use object::write::{self, MachOBuildVersion, Mangling, SectionId, SymbolId, SymbolSection};
use object::{
    Architecture, BinaryFormat, Endianness, RelocationFlags, SectionFlags, SectionKind,
    SymbolFlags, SymbolKind, SymbolScope, macho,
};

use crate::unwind::{Field, Pointers, cie_into, fde_into};
use crate::{Format, Output, position};

/// What a `staticlib`'s object is made of: a build's code ([`blaze_codegen::driver::Built`]'s
/// lists) and the span tables it names.
pub struct Program<'a> {
    pub functions: &'a [Arc<CompiledFunction>],
    pub statics: &'a [Static],
    /// The names the program defines for code outside it, of functions and of statics.
    pub symbols: &'a [(InstanceKey, String, Linkage)],
    pub static_symbols: &'a [(ItemKey, ContentId, String, Linkage)],
    /// Each function's name as a debugger calls it, by key: its local symbol's name.
    pub debug_names: &'a [(InstanceKey, String)],
    /// Every span table the code names, by anchor ([`crate::SpanTable::encode`]'s bytes).
    pub spans: &'a [(ContentId, Vec<u8>)],
}

/// The relocatable object of `program`, for `output`'s format, CPU and platform. Mach-O arm64
/// only; a target, relocation or target of one this writer does not write is an error naming
/// it, never an object that leaves it out.
pub fn object(output: &Output, program: &Program<'_>) -> Result<Vec<u8>, String> {
    if output.format != Format::MachO || output.arch != Arch::Aarch64 {
        // alloc: an error
        return Err(format!(
            "blaze writes a staticlib's object for Mach-O arm64 (aarch64-apple-darwin) alone, \
             not for `{}` ({:?} {:?})",
            output.triple, output.format, output.arch
        ));
    }
    let mut writer = Writer::new(output, program);
    writer.place()?;
    writer.relocate()?;
    writer.unwind()?;
    writer.export()?;
    writer
        .obj
        .write()
        // alloc: an error
        .map_err(|it| format!("writing the staticlib's object: {it}"))
}

/// The archive of `members`, each a name and its bytes: an object is a member, an archive's
/// members are members each, in order. Its index is of `format`'s archive kind, as rustc's
/// (ar_archive_writer, the code rustc writes archives with).
pub fn archive(format: Format, members: &[(&str, &[u8])]) -> Result<Vec<u8>, String> {
    let kind = match format {
        Format::MachO => ar_archive_writer::ArchiveKind::Darwin,
        Format::Elf => ar_archive_writer::ArchiveKind::Gnu,
        Format::Pe => ar_archive_writer::ArchiveKind::Coff,
        // alloc: an error
        Format::Wasm => return Err("blaze writes no staticlib archive for wasm".to_owned()),
    };
    let mut flat: Vec<(String, &[u8]), Global> = Vec::with_capacity_in(members.len(), Global);
    for (name, bytes) in members {
        if !bytes.starts_with(b"!<arch>\n") {
            flat.push(((*name).to_owned(), bytes));
            continue;
        }
        let parsed = object::read::archive::ArchiveFile::parse(*bytes)
            // alloc: an error
            .map_err(|it| format!("reading the archive {name}: {it}"))?;
        for member in parsed.members() {
            // alloc: an error
            let member = member.map_err(|it| format!("reading the archive {name}: {it}"))?;
            let member_name = String::from_utf8_lossy(member.name()).into_owned();
            let data = member
                .data(*bytes)
                // alloc: an error
                .map_err(|it| format!("reading {member_name} of the archive {name}: {it}"))?;
            flat.push((member_name, data));
        }
    }
    let members: Vec<ar_archive_writer::NewArchiveMember<'_>, Global> = flat
        .into_iter()
        .map(|(name, bytes)| {
            ar_archive_writer::NewArchiveMember::new(
                bytes,
                &ar_archive_writer::DEFAULT_OBJECT_READER,
                name,
            )
        })
        .collect();
    let mut out = std::io::Cursor::new(Vec::new_in(Global));
    ar_archive_writer::write_archive_to_stream(&mut out, &members, kind, false, Some(false))
        // alloc: an error
        .map_err(|it| format!("writing the staticlib's archive: {it}"))?;
    Ok(out.into_inner())
}

/// Where a piece is: its section and its offset in it, and the local symbol at its start.
#[derive(Clone, Copy)]
struct Placed {
    section: SectionId,
    offset: u64,
    symbol: SymbolId,
}

/// A static as code refers to it: where its value is, and for a thread-local its descriptor in
/// `__thread_vars`, which code reaches it through (`TLVP_LOAD_*`).
#[derive(Clone, Copy)]
struct PlacedStatic {
    value: Placed,
    descriptor: Option<Placed>,
}

/// The sections a program's pieces go in, each made when the first piece needs it.
#[derive(Default)]
struct Sections {
    text: Option<SectionId>,
    rodata: Option<SectionId>,
    relro: Option<SectionId>,
    data: Option<SectionId>,
    bss: Option<SectionId>,
    thread_vars: Option<SectionId>,
    thread_data: Option<SectionId>,
    thread_bss: Option<SectionId>,
    eh_frame: Option<SectionId>,
    named: BTreeMap<String, (SectionId, bool)>,
}

/// Which of [`Sections`]' a piece goes in.
#[derive(Clone, Copy)]
enum In {
    Text,
    /// Read-only, holding no address: `__TEXT,__const`.
    Rodata,
    /// Read-only once the loader relocated it: `__DATA,__const`.
    RelRo,
    Data,
    Bss,
    ThreadVars,
    ThreadData,
    ThreadBss,
}

struct Writer<'p> {
    obj: write::Object<'static>,
    program: &'p Program<'p>,
    sections: Sections,
    functions: HashMap<InstanceKey, Placed, Global>,
    data: HashMap<ContentId, Placed, Global>,
    /// The data whose relocations are written: a datum is in each function that refers to it.
    relocated: HashSet<ContentId, Global>,
    statics: HashMap<(ItemKey, ContentId), PlacedStatic, Global>,
    /// Each name the program defines and the symbol code refers to it by.
    defined: HashMap<&'p str, Defined, Global>,
    undefined: HashMap<String, SymbolId, Global>,
    /// The global weak symbol of each name the program defines, by its Mach-O spelling.
    exported: HashMap<String, SymbolId, Global>,
    positions: HashMap<SpanRef, SymbolId, Global>,
    texts: HashMap<ContentId, SymbolId, Global>,
    strings: HashMap<String, SymbolId, Global>,
    /// The ids of the data that are text recipes ([`Target::Text`]): composed, never placed.
    recipes: HashMap<ContentId, &'p Data, Global>,
    tables: HashMap<ContentId, &'p [u8], Global>,
    tlv_bootstrap: Option<SymbolId>,
}

/// A name the program defines: the local symbol of its definition, and how it is defined.
#[derive(Clone, Copy)]
enum Defined {
    Function(InstanceKey, Linkage),
    Static(ItemKey, ContentId, Linkage),
}

impl<'p> Writer<'p> {
    fn new(output: &Output, program: &'p Program<'p>) -> Writer<'p> {
        let mut obj =
            write::Object::new(BinaryFormat::MachO, Architecture::Aarch64, Endianness::Little);
        // Names are written as Mach-O spells them ([`crate::macho::spelled`]), not prefixed again.
        obj.set_mangling(Mangling::None);
        obj.set_subsections_via_symbols();
        if let Some(platform) = output.platform {
            let mut version = MachOBuildVersion::default();
            version.platform = macho::Platform(platform.platform);
            version.minos = macho::Version(platform.minimum);
            version.sdk = macho::Version(platform.sdk);
            obj.set_macho_build_version(version);
        }
        let mut defined = HashMap::default();
        for (key, name, linkage) in program.symbols {
            defined.insert(name.as_str(), Defined::Function(*key, *linkage));
        }
        for (item, instance, name, linkage) in program.static_symbols {
            defined.insert(name.as_str(), Defined::Static(*item, *instance, *linkage));
        }
        let mut recipes = HashMap::default();
        let mut note = |relocs: &Relocs, data: &'p [Data]| {
            for target in relocs.targets() {
                if let Target::Text(id) = target
                    && let Some(recipe) = data.iter().find(|it| it.id == *id)
                {
                    recipes.insert(*id, recipe);
                }
            }
        };
        for function in program.functions {
            note(&function.relocs, &function.data);
            for data in &function.data {
                note(&data.relocs, &function.data);
            }
        }
        for value in program.statics {
            if let blaze_codegen::Init::Bytes { relocs, .. } = &value.init {
                note(relocs, &value.data);
            }
            for data in &value.data {
                note(&data.relocs, &value.data);
            }
        }
        let tables = program.spans.iter().map(|(anchor, bytes)| (*anchor, &bytes[..])).collect();
        Writer {
            obj,
            program,
            sections: Sections::default(),
            functions: HashMap::default(),
            data: HashMap::default(),
            relocated: HashSet::default(),
            statics: HashMap::default(),
            defined,
            undefined: HashMap::default(),
            exported: HashMap::default(),
            positions: HashMap::default(),
            texts: HashMap::default(),
            strings: HashMap::default(),
            recipes,
            tables,
            tlv_bootstrap: None,
        }
    }

    fn section(&mut self, of: In) -> SectionId {
        let (slot, segment, name, kind): (&mut Option<SectionId>, &str, &str, SectionKind) =
            match of {
                In::Text => (&mut self.sections.text, "__TEXT", "__text", SectionKind::Text),
                In::Rodata => {
                    (&mut self.sections.rodata, "__TEXT", "__const", SectionKind::ReadOnlyData)
                }
                In::RelRo => (
                    &mut self.sections.relro,
                    "__DATA",
                    "__const",
                    SectionKind::ReadOnlyDataWithRel,
                ),
                In::Data => (&mut self.sections.data, "__DATA", "__data", SectionKind::Data),
                In::Bss => {
                    (&mut self.sections.bss, "__DATA", "__bss", SectionKind::UninitializedData)
                }
                In::ThreadVars => (
                    &mut self.sections.thread_vars,
                    "__DATA",
                    "__thread_vars",
                    SectionKind::TlsVariables,
                ),
                In::ThreadData => {
                    (&mut self.sections.thread_data, "__DATA", "__thread_data", SectionKind::Tls)
                }
                In::ThreadBss => (
                    &mut self.sections.thread_bss,
                    "__DATA",
                    "__thread_bss",
                    SectionKind::UninitializedTls,
                ),
            };
        if let Some(id) = *slot {
            return id;
        }
        let id = self.obj.add_section(segment.as_bytes().to_vec(), name.as_bytes().to_vec(), kind);
        *slot = Some(id);
        id
    }

    /// The section `#[link_section = "SEGMENT,section[,type[,attributes]]"]` names, and
    /// whether it is zero-filled.
    fn named(&mut self, spec: &str) -> Result<(SectionId, bool), String> {
        if let Some(it) = self.sections.named.get(spec) {
            return Ok(*it);
        }
        let mut parts = spec.split(',').map(str::trim);
        let segment = parts.next().unwrap_or_default();
        let shape = || {
            // alloc: an error
            format!(
                "`{spec}` is not a Mach-O section: `SEGMENT,section[,type[,attributes]]`, each name \
                 of 1 to 16 bytes"
            )
        };
        let Some(section) = parts.next() else { return Err(shape()) };
        if [segment, section].iter().any(|it| it.is_empty() || it.len() > 16) {
            return Err(shape());
        }
        let mut flags = match parts.next() {
            None if section == "__mod_init_func" => macho::S_MOD_INIT_FUNC_POINTERS.to_flags().0,
            None if section == "__mod_term_func" => macho::S_MOD_TERM_FUNC_POINTERS.to_flags().0,
            None => macho::S_REGULAR.to_flags().0,
            Some(kind) => crate::macho::section_type(kind)
                // alloc: an error
                .ok_or_else(|| format!("`{spec}`: no section type `{kind}`"))?,
        };
        if let Some(attributes) = parts.next() {
            for attribute in attributes.split('+').map(str::trim) {
                flags |= crate::macho::section_attribute(attribute)
                    // alloc: an error
                    .ok_or_else(|| format!("`{spec}`: no section attribute `{attribute}`"))?;
            }
        }
        let zero = macho::SectionFlags(flags).typ() == macho::S_ZEROFILL;
        let kind = match () {
            _ if zero => SectionKind::UninitializedData,
            _ if segment == "__TEXT" => SectionKind::ReadOnlyData,
            _ => SectionKind::Data,
        };
        let id =
            self.obj.add_section(segment.as_bytes().to_vec(), section.as_bytes().to_vec(), kind);
        self.obj.section_mut(id).flags =
            SectionFlags::MachO { flags: macho::SectionFlags(flags), reserved2: 0 };
        self.sections.named.insert(spec.to_owned(), (id, zero));
        Ok((id, zero))
    }

    /// A local symbol named `name` at `offset` of `section`.
    fn local(
        &mut self,
        name: String,
        section: SectionId,
        offset: u64,
        size: u64,
        kind: SymbolKind,
    ) -> SymbolId {
        self.obj.add_symbol(write::Symbol {
            name: name.into_bytes(),
            value: offset,
            size,
            kind,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Section(section),
            flags: SymbolFlags::None,
        })
    }

    /// `bytes` placed in the section of `of`, at `align`, with a local symbol `name` at its start.
    fn put(&mut self, of: In, bytes: &[u8], align: u32, name: String, kind: SymbolKind) -> Placed {
        let section = self.section(of);
        self.put_in(section, bytes, align, name, kind)
    }

    fn put_in(
        &mut self,
        section: SectionId,
        bytes: &[u8],
        align: u32,
        name: String,
        kind: SymbolKind,
    ) -> Placed {
        let offset = self.obj.append_section_data(section, bytes, u64::from(align.max(1)));
        let symbol = self.local(name, section, offset, bytes.len() as u64, kind);
        Placed { section, offset, symbol }
    }

    fn zeroed(&mut self, of: In, size: u64, align: u32, name: String) -> Placed {
        let section = self.section(of);
        let offset = self.obj.append_section_bss(section, size, u64::from(align.max(1)));
        let symbol = self.local(name, section, offset, size, SymbolKind::Data);
        Placed { section, offset, symbol }
    }

    /// Every function, datum and static in its section, each with its local symbol.
    fn place(&mut self) -> Result<(), String> {
        let names: HashMap<InstanceKey, &str, Global> =
            self.program.debug_names.iter().map(|(key, name)| (*key, name.as_str())).collect();
        let program = self.program;
        for function in program.functions {
            if self.functions.contains_key(&function.key) {
                continue;
            }
            if function.coverage.is_some()
                || function.profile.is_some_and(|it| it.counted().is_some())
            {
                // alloc: an error
                return Err(format!(
                    "function {:?} is built with coverage or PGO instrumentation, which a staticlib \
                     does not carry",
                    function.key
                ));
            }
            // Its name as a debugger calls it, so a backtrace through the archive reads; with its
            // key after it where that is a name the program defines, which is global.
            let name = match names.get(&function.key) {
                // alloc: once per function, its local symbol's name
                Some(name) if !self.defined.contains_key(name) => format!("_{name}"),
                Some(name) => format!("_{name}.{}", function.key.0),
                None => format!("_blaze.f.{}", function.key.0),
            };
            let placed = self.put(In::Text, &function.code, function.align, name, SymbolKind::Text);
            self.functions.insert(function.key, placed);
            for data in &function.data {
                self.place_data(data)?;
            }
        }
        for value in program.statics {
            self.place_static(value)?;
            for data in &value.data {
                self.place_data(data)?;
            }
        }
        Ok(())
    }

    fn place_data(&mut self, data: &Data) -> Result<(), String> {
        if self.data.contains_key(&data.id) || self.recipes.contains_key(&data.id) {
            return Ok(());
        }
        let of = match (data.writable, data.relocs.is_empty()) {
            (true, _) => In::Data,
            (false, true) => In::Rodata,
            (false, false) => In::RelRo,
        };
        // alloc: once per datum, its local symbol's name
        let placed = self.put(
            of,
            &cleared(&data.bytes, &data.relocs),
            data.align,
            format!("_blaze.d.{}", data.id),
            SymbolKind::Data,
        );
        self.data.insert(data.id, placed);
        Ok(())
    }

    fn place_static(&mut self, value: &Static) -> Result<(), String> {
        let key = (value.item, value.instance);
        if self.statics.contains_key(&key) {
            return Ok(());
        }
        // alloc: once per static, its local symbol's name
        let name = format!("_blaze.s.{}.{}", value.item.0, value.instance);
        if value.thread_local {
            let template = match &value.init {
                blaze_codegen::Init::Bytes { bytes, relocs } => {
                    if !relocs.is_empty() {
                        // alloc: an error
                        return Err(format!(
                            "thread-local static {name} holds addresses, which a Mach-O thread-local \
                             template cannot"
                        ));
                    }
                    self.put(
                        In::ThreadData,
                        bytes,
                        value.align,
                        format!("{name}$tlv$init"),
                        SymbolKind::Data,
                    )
                }
                blaze_codegen::Init::Zeroed { size } => {
                    self.zeroed(In::ThreadBss, *size, value.align, format!("{name}$tlv$init"))
                }
            };
            // `_tlv_bootstrap`, a key the loader fills, and the template's address.
            let descriptor = self.put(In::ThreadVars, &[0; 24], 8, name, SymbolKind::Data);
            let bootstrap = self.tlv_bootstrap();
            self.unsigned(descriptor.section, descriptor.offset, bootstrap, 0)?;
            self.unsigned(descriptor.section, descriptor.offset + 16, template.symbol, 0)?;
            self.statics
                .insert(key, PlacedStatic { value: template, descriptor: Some(descriptor) });
            return Ok(());
        }
        let placed = match (&value.init, &value.section) {
            (blaze_codegen::Init::Bytes { bytes, relocs }, Some(spec)) => {
                let (section, _) = self.named(spec)?;
                self.put_in(section, &cleared(bytes, relocs), value.align, name, SymbolKind::Data)
            }
            (blaze_codegen::Init::Zeroed { size }, Some(spec)) => {
                let (section, zero) = self.named(spec)?;
                let offset = match zero {
                    true => {
                        self.obj.append_section_bss(section, *size, u64::from(value.align.max(1)))
                    }
                    false => self.obj.append_section_data(
                        section,
                        &vec![0; *size as usize],
                        u64::from(value.align.max(1)),
                    ),
                };
                let symbol = self.local(name, section, offset, *size, SymbolKind::Data);
                Placed { section, offset, symbol }
            }
            (blaze_codegen::Init::Bytes { bytes, relocs }, None) => {
                let of = match (value.mutable, relocs.is_empty()) {
                    (true, _) => In::Data,
                    (false, true) => In::Rodata,
                    (false, false) => In::RelRo,
                };
                self.put(of, &cleared(bytes, relocs), value.align, name, SymbolKind::Data)
            }
            (blaze_codegen::Init::Zeroed { size }, None) => {
                self.zeroed(In::Bss, *size, value.align, name)
            }
        };
        self.statics.insert(key, PlacedStatic { value: placed, descriptor: None });
        Ok(())
    }

    fn tlv_bootstrap(&mut self) -> SymbolId {
        if let Some(it) = self.tlv_bootstrap {
            return it;
        }
        let it = self.undefined_symbol("__tlv_bootstrap", false);
        self.tlv_bootstrap = Some(it);
        it
    }

    fn undefined_symbol(&mut self, macho_name: &str, weak: bool) -> SymbolId {
        if let Some(it) = self.undefined.get(macho_name) {
            // A name referred to strongly anywhere is a strong reference.
            if !weak {
                self.obj.symbol_mut(*it).weak = false;
            }
            return *it;
        }
        let it = self.obj.add_symbol(write::Symbol {
            name: macho_name.as_bytes().to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Unknown,
            scope: SymbolScope::Dynamic,
            weak,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        self.undefined.insert(macho_name.to_owned(), it);
        it
    }

    /// An `ARM64_RELOC_UNSIGNED` of 8 bytes at `offset` of `section` to `symbol` plus `addend`.
    fn unsigned(
        &mut self,
        section: SectionId,
        offset: u64,
        symbol: SymbolId,
        addend: i64,
    ) -> Result<(), String> {
        self.reloc(section, offset, symbol, addend, macho::ARM64_RELOC_UNSIGNED, false, 3)
    }

    #[expect(clippy::too_many_arguments, reason = "one Mach-O relocation's fields")]
    fn reloc(
        &mut self,
        section: SectionId,
        offset: u64,
        symbol: SymbolId,
        addend: i64,
        r_type: macho::RelocationType,
        r_pcrel: bool,
        r_length: u8,
    ) -> Result<(), String> {
        self.obj
            .add_relocation(
                section,
                write::Relocation {
                    offset,
                    symbol,
                    addend,
                    flags: RelocationFlags::MachO { r_type, r_pcrel, r_length },
                },
            )
            // alloc: an error
            .map_err(|it| format!("a relocation of the staticlib's object: {it}"))
    }

    /// Every relocation of the program's code, data and statics.
    fn relocate(&mut self) -> Result<(), String> {
        let program = self.program;
        for function in program.functions {
            let at = self.functions[&function.key];
            self.relocs(at, &function.relocs, Some(&function.key))?;
            for data in &function.data {
                self.data_relocs(data, Some(&function.key))?;
            }
        }
        for value in program.statics {
            let placed = self.statics[&(value.item, value.instance)];
            if let blaze_codegen::Init::Bytes { relocs, .. } = &value.init
                && !value.thread_local
            {
                self.relocs(placed.value, relocs, None)?;
            }
            for data in &value.data {
                self.data_relocs(data, None)?;
            }
        }
        Ok(())
    }

    fn data_relocs(&mut self, data: &Data, of: Option<&InstanceKey>) -> Result<(), String> {
        // A datum shared by content is relocated once, where it was placed; a recipe never is.
        let Some(at) = self.data.get(&data.id).copied() else { return Ok(()) };
        if !self.relocated.insert(data.id) {
            return Ok(());
        }
        self.relocs(at, &data.relocs, of)
    }

    fn relocs(
        &mut self,
        at: Placed,
        relocs: &Relocs,
        of: Option<&InstanceKey>,
    ) -> Result<(), String> {
        for reloc in relocs.iter() {
            let tls = matches!(reloc.kind, RelocKind::TlvPage21 | RelocKind::TlvPageOffset12);
            let symbol = self.target(reloc.target, tls, of)?;
            let offset = at.offset + u64::from(reloc.at);
            let (r_type, r_pcrel, r_length, explicit) = match reloc.kind {
                RelocKind::Abs64 => (macho::ARM64_RELOC_UNSIGNED, false, 3, false),
                RelocKind::Call26 => (macho::ARM64_RELOC_BRANCH26, true, 2, true),
                RelocKind::AdrpPage21 => (macho::ARM64_RELOC_PAGE21, true, 2, true),
                RelocKind::PageOffset12 => (macho::ARM64_RELOC_PAGEOFF12, false, 2, true),
                RelocKind::GotPage21 => (macho::ARM64_RELOC_GOT_LOAD_PAGE21, true, 2, false),
                RelocKind::GotPageOffset12 => {
                    (macho::ARM64_RELOC_GOT_LOAD_PAGEOFF12, false, 2, false)
                }
                RelocKind::TlvPage21 => (macho::ARM64_RELOC_TLVP_LOAD_PAGE21, true, 2, false),
                RelocKind::TlvPageOffset12 => {
                    (macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12, false, 2, false)
                }
                other => {
                    // alloc: an error
                    return Err(format!(
                        "{}: a {other:?} relocation, which no Mach-O arm64 object has",
                        whose(of)
                    ));
                }
            };
            // An addend of a cell's load (GOT, TLV) would be written into the instruction; one of
            // a branch or a page goes beside it (`ARM64_RELOC_ADDEND`, 24 bits signed).
            if !explicit && r_type != macho::ARM64_RELOC_UNSIGNED && reloc.addend != 0 {
                // alloc: an error
                return Err(format!(
                    "{}: a {:?} relocation with addend {}, which Mach-O cannot say",
                    whose(of),
                    reloc.kind,
                    reloc.addend
                ));
            }
            if explicit && !(-(1 << 23)..(1 << 23)).contains(&reloc.addend) {
                // alloc: an error
                return Err(format!(
                    "{}: a {:?} relocation with addend {}, past the 24 bits of ARM64_RELOC_ADDEND",
                    whose(of),
                    reloc.kind,
                    reloc.addend
                ));
            }
            self.reloc(at.section, offset, symbol, reloc.addend, r_type, r_pcrel, r_length)?;
        }
        Ok(())
    }

    /// The symbol a relocation to `target` names: the local symbol of what the program defines,
    /// an undefined one for a name it does not. `tls`: the relocation reaches a thread-local
    /// through its descriptor.
    fn target(
        &mut self,
        target: &Target,
        tls: bool,
        of: Option<&InstanceKey>,
    ) -> Result<SymbolId, String> {
        Ok(match target {
            Target::Function(key) | Target::Direct(key) => match self.functions.get(key) {
                Some(it) => it.symbol,
                // alloc: an error
                None => {
                    return Err(format!(
                        "{}: a call of {key:?}, which the program does not hold",
                        whose(of)
                    ));
                }
            },
            Target::Static { item, instance } => self.static_symbol(*item, *instance, tls, of)?,
            Target::Data(id) => match self.data.get(id) {
                Some(it) => it.symbol,
                // alloc: an error
                None => {
                    return Err(format!(
                        "{}: datum {id:?}, which no function or static holds",
                        whose(of)
                    ));
                }
            },
            Target::Extern(name) | Target::Weak(name) => {
                let weak = matches!(target, Target::Weak(_));
                match self.defined.get(name.as_str()).copied() {
                    // A name defined weakly is the final link's to resolve, as ld64 would: a
                    // strong definition elsewhere wins every reference to it.
                    Some(
                        Defined::Function(_, Linkage::Weak) | Defined::Static(_, _, Linkage::Weak),
                    ) => self.exported(name)?,
                    Some(Defined::Function(key, _)) => match self.functions.get(&key) {
                        Some(it) => it.symbol,
                        // alloc: an error
                        None => {
                            return Err(format!(
                                "`{name}` names {key:?}, which the program does not hold"
                            ));
                        }
                    },
                    Some(Defined::Static(item, instance, _)) => {
                        self.static_symbol(item, instance, tls, of)?
                    }
                    None => {
                        let (prefix, rest) = crate::macho::spelled(name);
                        // alloc: once per name, its Mach-O spelling
                        let spelled = format!("{prefix}{rest}");
                        self.undefined_symbol(&spelled, weak)
                    }
                }
            }
            Target::Position(span) => self.position(*span)?,
            Target::Text(id) => self.text(*id)?,
            Target::Coverage(_) | Target::Counter(_) | Target::ProfileCounters => {
                // alloc: an error
                return Err(format!(
                    "{}: a relocation to {target:?}, an instrumented build's, which a staticlib \
                     does not carry",
                    whose(of)
                ));
            }
        })
    }

    fn static_symbol(
        &self,
        item: ItemKey,
        instance: ContentId,
        tls: bool,
        of: Option<&InstanceKey>,
    ) -> Result<SymbolId, String> {
        let Some(placed) = self.statics.get(&(item, instance)) else {
            // alloc: an error
            return Err(format!(
                "{}: static {item:?} {instance:?}, which the program does not hold",
                whose(of)
            ));
        };
        match (placed.descriptor, tls) {
            (Some(descriptor), true) => Ok(descriptor.symbol),
            (None, false) => Ok(placed.value.symbol),
            // alloc: an error
            (Some(_), false) => Err(format!(
                "{}: thread-local static {item:?} reached at an address rather than through its descriptor",
                whose(of)
            )),
            // alloc: an error
            (None, true) => Err(format!(
                "{}: a thread-local access to static {item:?}, which is not thread-local",
                whose(of)
            )),
        }
    }

    /// The global weak symbol of name `name` the program defines ([`Writer::export`] makes each):
    /// a function's is a branch to it, a static's is at its value (or its descriptor).
    fn exported(&mut self, name: &str) -> Result<SymbolId, String> {
        let (prefix, rest) = crate::macho::spelled(name);
        // alloc: once per reference of a weakly defined name
        let spelled = format!("{prefix}{rest}");
        if let Some(it) = self.exported.get(&spelled) {
            return Ok(*it);
        }
        let (section, offset, kind) = match self.defined.get(name).copied() {
            Some(Defined::Function(key, _)) => {
                let Some(it) = self.functions.get(&key) else {
                    // alloc: an error
                    return Err(format!("`{name}` names {key:?}, which the program does not hold"));
                };
                // The name is a branch of its own to the function, an atom apart: a linker
                // that drops a weak definition beaten by another drops its atom and sends every
                // reference to that atom to the winner (ld64), and the archive's own calls are
                // to the function, which must stay its own.
                let target = it.symbol;
                let text = self.section(In::Text);
                let offset = self.obj.append_section_data(text, &0x1400_0000u32.to_le_bytes(), 4);
                self.reloc(text, offset, target, 0, macho::ARM64_RELOC_BRANCH26, true, 2)?;
                (text, offset, SymbolKind::Text)
            }
            Some(Defined::Static(item, instance, _)) => {
                let Some(it) = self.statics.get(&(item, instance)) else {
                    // alloc: an error
                    return Err(format!(
                        "`{name}` names static {item:?}, which the program does not hold"
                    ));
                };
                let placed = it.descriptor.unwrap_or(it.value);
                (placed.section, placed.offset, SymbolKind::Data)
            }
            // alloc: an error
            None => return Err(format!("`{name}` is no name the program defines")),
        };
        let symbol = self.obj.add_symbol(write::Symbol {
            // clone: the name, once per name the program defines
            name: spelled.clone().into_bytes(),
            value: offset,
            size: 0,
            kind,
            scope: SymbolScope::Dynamic,
            weak: true,
            section: SymbolSection::Section(section),
            flags: SymbolFlags::None,
        });
        self.exported.insert(spelled, symbol);
        Ok(symbol)
    }

    /// Every name the program defines, global and weak.
    fn export(&mut self) -> Result<(), String> {
        let program = self.program;
        for (_, name, _) in program.symbols {
            self.exported(name)?;
        }
        for (_, _, name, _) in program.static_symbols {
            self.exported(name)?;
        }
        Ok(())
    }

    /// The `core::panic::Location` record of `span`, from its anchor's span table.
    fn position(&mut self, span: SpanRef) -> Result<SymbolId, String> {
        if let Some(it) = self.positions.get(&span) {
            return Ok(*it);
        }
        let Some(table) = self.tables.get(&span.anchor).copied() else {
            // alloc: an error
            return Err(format!(
                "a position in {:?}, whose span table the program was not given",
                span.anchor
            ));
        };
        let (file, at) = position::position_in(table, span.index)
            // alloc: an error
            .map_err(|why| format!("span {} of {:?}: {why}", span.index, span.anchor))?;
        let string = self.string(file);
        let record = position::location(file.len(), at);
        // alloc: once per position, its local symbol's name
        let name = format!("_blaze.p.{}.{}", span.anchor, span.index);
        let placed =
            self.put(In::RelRo, &record, position::LOCATION_ALIGN as u32, name, SymbolKind::Data);
        self.unsigned(placed.section, placed.offset, string, 0)?;
        self.positions.insert(span, placed.symbol);
        Ok(placed.symbol)
    }

    /// The `&str` record of the text recipe `id` composes to: the pointer, then the length.
    fn text(&mut self, id: ContentId) -> Result<SymbolId, String> {
        if let Some(it) = self.texts.get(&id) {
            return Ok(*it);
        }
        let Some(recipe) = self.recipes.get(&id).copied() else {
            // alloc: an error
            return Err(format!("a text of recipe {id:?}, which no function or static gave"));
        };
        let tables = &self.tables;
        let file_of = |span: SpanRef| -> Result<&'p str, String> {
            let Some(table) = tables.get(&span.anchor).copied() else {
                // alloc: an error
                return Err(format!(
                    "a position in {:?}, whose span table the program was not given",
                    span.anchor
                ));
            };
            // alloc: an error
            position::position_in(table, span.index)
                .map(|it| it.0)
                .map_err(|why| format!("span {}: {why}", span.index))
        };
        let mut out = Vec::new_in(Global);
        blaze_codegen::text::compose(&recipe.bytes, recipe.relocs.view(), file_of, &mut out)
            .map_err(|it| match it {
                blaze_codegen::text::TextError::NoFile(why) => why,
                // alloc: an error
                other => format!("text recipe {id:?} does not compose: {other:?}"),
            })?;
        let text = String::from_utf8(out.to_vec())
            // alloc: an error
            .map_err(|_| format!("text recipe {id:?} composes to bytes that are not UTF-8"))?;
        let string = self.string(&text);
        let mut record = [0u8; 16];
        record[8..].copy_from_slice(&(text.len() as u64).to_le_bytes());
        // alloc: once per text, its local symbol's name
        let placed = self.put(In::RelRo, &record, 8, format!("_blaze.t.{id}"), SymbolKind::Data);
        self.unsigned(placed.section, placed.offset, string, 0)?;
        self.texts.insert(id, placed.symbol);
        Ok(placed.symbol)
    }

    /// `text`'s bytes and a NUL after them, read-only, once per text.
    fn string(&mut self, text: &str) -> SymbolId {
        if let Some(it) = self.strings.get(text) {
            return *it;
        }
        let bytes = position::file_name(text);
        let n = self.strings.len();
        // alloc: once per string, its local symbol's name
        let placed = self.put(In::Rodata, &bytes, 1, format!("_blaze.n.{n}"), SymbolKind::Data);
        self.strings.insert(text.to_owned(), placed.symbol);
        placed.symbol
    }

    /// `__eh_frame`: a CIE for each distinct one the functions' call frame information names,
    /// before the first FDE that uses it, and an FDE for each function. The pointers to the
    /// function and its LSDA are the pair clang writes (SUBTRACTOR of the section's start, then
    /// UNSIGNED of the target), the personality an `ARM64_RELOC_POINTER_TO_GOT`.
    fn unwind(&mut self) -> Result<(), String> {
        let program = self.program;
        let pointers = Pointers::of(Format::MachO);
        let mut cies: HashMap<(u32, i32, u16, &[u8], Option<SymbolId>), u64, Global> =
            HashMap::default();
        let mut bytes = Vec::new();
        for function in program.functions {
            let Some(Unwind::Dwarf {
                code_align,
                data_align,
                return_address,
                cie,
                fde,
                personality,
                lsda,
            }) = &function.unwind
            else {
                continue;
            };
            let placed = self.functions[&function.key];
            let personality = match personality {
                Some(target) => Some(self.target(target, false, Some(&function.key))?),
                None => None,
            };
            let section = self.eh_frame();
            let key = (*code_align, *data_align, *return_address, &cie[..], personality);
            let cie_at = match cies.get(&key) {
                Some(at) => *at,
                None => {
                    let fields = cie_into(
                        *code_align,
                        *data_align,
                        *return_address,
                        cie,
                        personality.is_some(),
                        pointers,
                        &mut bytes,
                    )
                    // alloc: an error
                    .map_err(|why| format!("{}: its CIE: {why}", whose(Some(&function.key))))?;
                    let at = self.obj.append_section_data(section, &bytes, 8);
                    for (field, what) in fields.iter() {
                        if let (Field::Personality, Some(routine)) = (what, personality) {
                            self.reloc(
                                section,
                                at + field,
                                routine,
                                0,
                                macho::ARM64_RELOC_POINTER_TO_GOT,
                                true,
                                2,
                            )?;
                        }
                    }
                    cies.insert(key, at);
                    at
                }
            };
            let lsda_symbol = match lsda {
                Some(id) => match self.data.get(id) {
                    Some(it) => Some(it.symbol),
                    // alloc: an error
                    None => {
                        return Err(format!(
                            "{}: its LSDA {id:?}, which it does not hold",
                            whose(Some(&function.key))
                        ));
                    }
                },
                None => None,
            };
            if lsda_symbol.is_some() && personality.is_none() {
                // alloc: an error
                return Err(format!(
                    "{}: an LSDA and no personality routine",
                    whose(Some(&function.key))
                ));
            }
            let fields = fde_into(
                function.code.len() as u64,
                fde,
                personality.is_some(),
                lsda_symbol.is_some(),
                pointers,
                &mut bytes,
            )
            // alloc: an error
            .map_err(|why| format!("{}: its FDE: {why}", whose(Some(&function.key))))?;
            let at = self.obj.append_section_data(section, &bytes, 8);
            for (field, what) in fields.iter() {
                let place = at + field;
                match what {
                    Field::CiePointer => {
                        let back = u32::try_from(place - cie_at)
                            // alloc: an error
                            .map_err(|_| "`__eh_frame` past 4 GiB".to_owned())?;
                        let data = self.obj.section_mut(section).data_mut();
                        data[place as usize..place as usize + 4]
                            .copy_from_slice(&back.to_le_bytes());
                    }
                    Field::Function => self.pc_relative(section, place, placed.symbol)?,
                    Field::Lsda => {
                        if let Some(lsda) = lsda_symbol {
                            self.pc_relative(section, place, lsda)?;
                        }
                    }
                    Field::Personality => {}
                }
            }
        }
        Ok(())
    }

    fn eh_frame(&mut self) -> SectionId {
        if let Some(it) = self.sections.eh_frame {
            return it;
        }
        let id = self.obj.add_section(
            b"__TEXT".to_vec(),
            b"__eh_frame".to_vec(),
            SectionKind::ReadOnlyData,
        );
        self.obj.section_mut(id).flags = SectionFlags::MachO {
            flags: macho::S_COALESCED
                | (macho::S_ATTR_NO_TOC
                    | macho::S_ATTR_STRIP_STATIC_SYMS
                    | macho::S_ATTR_LIVE_SUPPORT),
            reserved2: 0,
        };
        self.sections.eh_frame = Some(id);
        id
    }

    /// The 8-byte pc-relative pointer at `place` of `__eh_frame` to `symbol`: SUBTRACTOR of the
    /// section's start and UNSIGNED of `symbol`, the bytes holding the start's distance back
    /// from the place.
    fn pc_relative(
        &mut self,
        section: SectionId,
        place: u64,
        symbol: SymbolId,
    ) -> Result<(), String> {
        self.obj
            .add_relocation(
                section,
                write::Relocation {
                    offset: place,
                    symbol,
                    addend: 0,
                    flags: RelocationFlags::Generic {
                        kind: object::RelocationKind::Relative,
                        encoding: object::RelocationEncoding::Generic,
                        size: 64,
                    },
                },
            )
            // alloc: an error
            .map_err(|it| format!("a relocation of the staticlib's `__eh_frame`: {it}"))
    }
}

/// `bytes` with each 8-byte field an `Abs64` relocation fills cleared: a Mach-O `UNSIGNED`'s
/// bytes are its addend, which the relocation's own addend is then written as.
fn cleared(bytes: &[u8], relocs: &Relocs) -> Vec<u8> {
    let mut out = bytes.to_vec();
    for reloc in relocs.iter() {
        if reloc.kind == RelocKind::Abs64 {
            let at = reloc.at as usize;
            if let Some(field) = out.get_mut(at..at + 8) {
                field.fill(0);
            }
        }
    }
    out
}

/// What an error is about: the function whose code it is in, or a static's value.
fn whose(of: Option<&InstanceKey>) -> String {
    match of {
        // alloc: an error
        Some(key) => format!("function {key:?}"),
        // alloc: an error
        None => "a static".to_owned(),
    }
}
