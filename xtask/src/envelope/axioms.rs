// name: xtask/src/envelope/axioms.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Declarative `Envelope Axioms` constitution (`Human > Envelope > System`).
//!
//! Symmetric counterpart to `crates/liminal/src/axiom.rs` (`System` Lv.0): pure `const`
//! definitions with zero filesystem I/O and zero dependencies on `scanner/` or `gates/`.
//!
//! Closed five-axiom kernel (`EA-01`..`EA-05`) governing static verification over shared
//! [`crate::scanner::RustIr`]:
//! - **EA-01 (`CapabilityMonotonicity`)**: `ObservedCaps(file) ⊆ AllowedCaps(file)` with
//!   exact-span `#[cfg(test)]` removal, fail-closed syntax/delimiter balance, and banned
//!   `std`/`core` aliases or wildcards.
//! - **EA-02 (`RelativeTopology`)**: Auto-computed `Rank 0 / 1 / 2` x `AbstractionDomain` (Laws
//!   R1–R3) connected to `RustIr` token extraction.
//! - **EA-03 (`FfiPointerFlow`)**: Isolates all raw-pointer primitives in `crates/ffi` strictly
//!   to `crates/ffi/src/ffi_ptr.rs`, enforces token-based `*const -> *mut` prohibition, crate-top
//!   `#![forbid(unsafe_code)]`, and `ffi_guard`/`catch_unwind` wrapping on every
//!   `pub [unsafe] extern "C" fn` export.
//! - **EA-04 (`TransitiveTypeClosure`)**: Enforces (1) transitive `struct`+`enum` payload closure
//!   over `forbid_raw_string` security errors + `SlotHookError`, (2) secret-bearing type derive
//!   bans, Move-only `Clone` prohibition, and raw-return declassification bans on `impl Confined*`,
//!   (3) non-vacuous `impl Drop` full-capacity scrub duty on raw secret buffers and verified-wrapper
//!   discipline on composite secret types, and (4) `TelemetryScope::PublicOnly` /
//!   `PackScope::PublicOnly` and `public_*` isolation.
//! - **EA-05 (`NonVacuousProofWitness`)**: Bans bare ```` ```compile_fail ```` doctests lacking an
//!   explicit rustc error code (e.g., `,E0277`), extends excision tombstones to `eval/`/`fuzz/`
//!   and `//` comments, and enforces `src/bin/*.rs` coverage.

/// Closed identifier for the five `Envelope Axioms` (`EA-01`..`EA-05`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnvelopeAxiomId {
    /// EA-01: `ObservedCaps(file) ⊆ AllowedCaps(file)` with fail-closed `RustIr` parsing.
    Ea01CapabilityMonotonicity,
    /// EA-02: Relative Topology Laws R1–R3 (`Rank 0 / 1 / 2` x `AbstractionDomain`).
    Ea02RelativeTopology,
    /// EA-03: FFI pointer flow confinement (`crates/ffi/src/ffi_ptr.rs`) and `extern "C"` guards.
    Ea03FfiPointerFlow,
    /// EA-04: Transitive security error & secret type closure across `struct` + `enum` graphs.
    Ea04TransitiveTypeClosure,
    /// EA-05: Non-vacuous proof witnesses (pinned `compile_fail`, extended tombstones, `src/bin/*`).
    Ea05NonVacuousProofWitness,
}

/// Declarative descriptor for one `Envelope Axiom`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnvelopeAxiomSpec {
    /// Stable axiom identifier.
    pub id: EnvelopeAxiomId,
    /// Short code (`"EA-01"`, `"EA-02"`, `"EA-03"`, `"EA-04"`, `"EA-05"`).
    pub code: &'static str,
    /// Concise title.
    pub title: &'static str,
    /// Whether this axiom's static gate is actively enforced in `cargo xtask --check`.
    pub active: bool,
}

/// Canonical ledger of the five `Envelope Axioms` (`EA-01`..`EA-05`).
pub const ENVELOPE_AXIOMS: &[EnvelopeAxiomSpec] = &[
    EnvelopeAxiomSpec {
        id: EnvelopeAxiomId::Ea01CapabilityMonotonicity,
        code: "EA-01",
        title: "Capability Monotonicity & Fail-Closed RustIr",
        active: true,
    },
    EnvelopeAxiomSpec {
        id: EnvelopeAxiomId::Ea02RelativeTopology,
        code: "EA-02",
        title: "Relative Topology Laws R1-R3",
        active: true,
    },
    EnvelopeAxiomSpec {
        id: EnvelopeAxiomId::Ea03FfiPointerFlow,
        code: "EA-03",
        title: "FFI Pointer Flow Isolation & Crate-Top Forbid",
        active: true,
    },
    EnvelopeAxiomSpec {
        id: EnvelopeAxiomId::Ea04TransitiveTypeClosure,
        code: "EA-04",
        title: "Transitive Security Error & Confined Type Closure",
        active: true,
    },
    EnvelopeAxiomSpec {
        id: EnvelopeAxiomId::Ea05NonVacuousProofWitness,
        code: "EA-05",
        title: "Non-Vacuous Proof Witness & Extended Tombstone Scope",
        active: true,
    },
];

/// Crate roots banned from aliasing (`use <root> as ...;`) or wildcard-importing
/// (`use <root>::*;`) inside all `System` crate production `src/` files (Axiom EA-01).
pub const BANNED_STD_ALIAS_OR_WILDCARD_ROOTS: &[&str] = &["std", "core"];

/// Sole file inside `crates/ffi/src/` permitted to perform raw pointer dereferencing, offset
/// arithmetic, `ptr::write*`, or `slice::from_raw_parts*` inside `unsafe` blocks (Axiom EA-03).
pub const FFI_PTR_THIN_SHELL_FILE: &str = "crates/ffi/src/ffi_ptr.rs";

/// Raw-pointer operations strictly forbidden inside any `unsafe { ... }` block outside
/// [`FFI_PTR_THIN_SHELL_FILE`] in `crates/ffi/src/` (Axiom EA-03).
pub const FFI_RAW_PTR_OPS_FORBIDDEN_OUTSIDE_SHELL: &[&str] = &[
    "from_raw_parts",
    "from_raw_parts_mut",
    "write_bytes",
    "write_unaligned",
    "read_unaligned",
    "read",
    "write",
    "copy",
    "copy_nonoverlapping",
    "offset",
    "byte_offset",
    "byte_add",
    "sub",
    "byte_sub",
    "add",
    "wrapping_add",
    "wrapping_sub",
    "wrapping_offset",
    "wrapping_byte_add",
    "wrapping_byte_sub",
    "wrapping_byte_offset",
    "as_ref",
    "as_mut",
    "new_unchecked",
    "transmute",
    "transmute_copy",
    "get_unchecked",
    "get_unchecked_mut",
    "assume_init",
    "cast_mut",
];

/// Free-function / enum-variant calls permitted alongside `ffi_ptr::*` inside `unsafe { ... }`
/// blocks outside [`FFI_PTR_THIN_SHELL_FILE`] in `crates/ffi/src/` (Axiom EA-03).
pub const FFI_ALLOWED_UNSAFE_OUTSIDE_SHELL_FREE_CALLS: &[&str] = &["Ok", "Err", "Some"];

/// Method calls permitted inside `unsafe { ... }` blocks outside [`FFI_PTR_THIN_SHELL_FILE`] in
/// `crates/ffi/src/` (Axiom EA-03).
pub const FFI_ALLOWED_UNSAFE_OUTSIDE_SHELL_METHODS: &[&str] = &["get", "is_null"];

/// Explicitly locked `Rank 2` thin-shell files permitted to reference `std::os` in `System`
/// production `src/` (Axiom EA-01 Default-Deny otherwise).
pub const EA01_ALLOWED_STD_OS_SRC_FILES: &[&str] = &[
    "crates/store/src/fs_io.rs",
    "crates/store/src/path_guard.rs",
];

/// Explicitly locked `Rank 2` thin-shell files permitted to reference `std::env` in `System`
/// production `src/` (Axiom EA-01 Default-Deny otherwise).
pub const EA01_ALLOWED_STD_ENV_SRC_FILES: &[&str] = &[
    "crates/cli/src/main.rs",
    "crates/cli/src/commands.rs",
    "crates/store/src/fs_io.rs",
];

/// Approved panic-boundary wrapper function identifiers required at the root of every
/// `pub [unsafe] extern "C" fn` body in `crates/ffi/src/` (Axiom EA-03).
pub const FFI_REQUIRED_GUARD_CALLEES: &[&str] = &["ffi_guard", "ffi_guard_val", "catch_unwind"];

/// Repository directory prefixes scanned by Axiom EA-05 for bare ```` ```compile_fail ```` and
/// disallowed ```` ```ignore ```` / ```` ```no_run ```` doctests.
pub const EA05_COMPILE_FAIL_SCAN_PREFIXES: &[&str] = &[
    "crates/",
    "adapters/",
    "bridges/",
    "xtask/",
    "eval/candle_eval/",
    "fuzz/",
];

/// Files explicitly permitted to carry ```` ```ignore ```` or ```` ```no_run ```` doctests
/// (strictly empty by default under Axiom EA-05).
pub const EA05_ALLOWED_IGNORED_DOCTEST_FILES: &[&str] = &[];

// ---------------------------------------------------------------------------
// Axiom EA-04 Declarative Tables (Transitive Security Type Closure)
// ---------------------------------------------------------------------------

/// Non-enum security boundary error structs audited alongside `forbid_raw_string: true` entries
/// in [`crate::envelope::MONITORED_ERROR_ENUMS`] under Axiom EA-04-1.
pub const EA04_MONITORED_ERROR_STRUCTS: &[(&str, &str)] =
    &[("crates/host/src/pager.rs", "SlotHookError")];

/// Raw string, path, character, and heap byte-buffer type names forbidden anywhere in the
/// transitive field/variant closure of security boundary error types (Axiom EA-04-1).
pub const EA04_FORBIDDEN_ERROR_PAYLOAD_TYPES: &[&str] = &[
    "String", "PathBuf", "OsString", "Vec", "str", "char", "Path", "OsStr", "Cow", "CString",
    "CStr", "Box",
];

/// Whitelisted primitive and standard-library scalar leaf types terminating transitive closure
/// traversal under Axiom EA-04-1.
pub const EA04_ALLOWED_SCALAR_LEAF_TYPES: &[&str] = &[
    "u8",
    "u16",
    "u32",
    "u64",
    "u128",
    "usize",
    "i8",
    "i16",
    "i32",
    "i64",
    "i128",
    "isize",
    "bool",
    "f32",
    "f64",
    "Option",
    "NonZeroU8",
    "NonZeroU16",
    "NonZeroU32",
    "NonZeroU64",
    "NonZeroUsize",
    "ErrorKind",
    "PhantomData",
];

/// Secret-bearing types strictly enforced as Move-only (forbidding both `#[derive(Clone)]` and
/// manual `impl Clone`) under Axiom EA-04-2.
pub const EA04_MOVE_ONLY_SECRET_TYPES: &[&str] = &[
    "ConfinedText",
    "ConfinedAuthToken",
    "ConfinedWireBody",
    "ConfinedTurnResult",
    "BoundaryTextItem",
    "PackCandidate",
    "ScopedPackOutcome",
    "LoopbackConfinedRequest",
    "SigningKeyPair",
    "OverlayTransientState",
    "OverlayPool",
    "UpwardInterpreter",
    "StreamArbiter",
];

/// Raw-buffer secret-bearing types required to define a non-vacuous production `impl Drop` calling
/// a recognized scrub primitive in [`EA04_SCRUB_CALLEE_NAMES`] (Axiom EA-04-3).
pub const EA04_SCRUB_DROP_TYPES: &[(&str, &str)] = &[
    ("crates/host/src/overlay.rs", "OverlayTransientState"),
    ("crates/host/src/overlay.rs", "OverlayPool"),
    ("adapters/llm/src/confinement.rs", "ConfinedText"),
    ("adapters/llm/src/bridge.rs", "ShortTextEntry"),
    ("adapters/llm/src/bridge.rs", "LlmTurnInput"),
    ("adapters/llm/src/runtime_bridge/mod.rs", "SidecarTurnInput"),
    ("bridges/llama/src/wire.rs", "ConfinedAuthToken"),
    ("bridges/llama/src/wire.rs", "ConfinedWireBody"),
    ("bridges/llama/src/stream_arbiter.rs", "UpwardInterpreter"),
];

/// Composite secret wrapper types whose drop-scrubbing is delegated structurally to zeroized or
/// [`EA04_SCRUB_DROP_TYPES`] fields (verified to contain zero bare `String`/`Vec` fields,
/// Axiom EA-04-3).
pub const EA04_VERIFIED_SCRUB_WRAPPER_TYPES: &[(&str, &str)] = &[
    ("adapters/llm/src/confinement.rs", "BoundaryTextItem"),
    ("bridges/llama/src/wire.rs", "LoopbackConfinedRequest"),
    ("bridges/llama/src/client.rs", "ConfinedTurnResult"),
    ("crates/store/src/integrity.rs", "SigningKeyPair"),
    ("bridges/llama/src/stream_arbiter.rs", "StreamArbiter"),
];

/// Recognized deterministic scrubbing callee identifiers satisfying non-vacuous `impl Drop` duty
/// (empty `Drop` or `.clear()`-only fails closed under Axiom EA-04-3).
pub const EA04_SCRUB_CALLEE_NAMES: &[&str] = &[
    "scrub_bytes_in_place",
    "scrub_vec_capacity",
    "scrub_string_capacity",
    "zero_scrub",
    "zeroize",
];

/// Source directory prefixes scanned by Axiom EA-04-4 for `PublicOnly` match-arm and `public_*`
/// function body isolation.
pub const EA04_PUBLIC_ISOLATION_SRC_PREFIXES: &[&str] = &[
    "crates/host/src/",
    "adapters/llm/src/",
    "bridges/llama/src/",
];

/// Function name prefixes audited for strict `PublicOnly` isolation under Axiom EA-04-4.
pub const EA04_PUBLIC_FN_PREFIXES: &[&str] = &["public_", "pack_public_", "run_public_"];

/// Confined/local-plane state identifiers strictly forbidden inside `PublicOnly` match-arm RHS
/// expressions and [`EA04_PUBLIC_FN_PREFIXES`] function bodies (Axiom EA-04-4).
pub const EA04_PUBLIC_ONLY_FORBIDDEN_IDENTS: &[&str] = &[
    "local_plane",
    "confined_resident",
    "confined_warm",
    "overlay_pool",
    "full_map_crc32",
    "inclusive_deviation_epoch",
    "expose_confined_str",
    "expose_for_local_scope",
    "confined_latency_filter",
];
