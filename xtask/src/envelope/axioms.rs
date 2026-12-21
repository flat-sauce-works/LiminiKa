// name: xtask/src/envelope/axioms.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Declarative `Envelope Axioms` constitution (`Human > Envelope > System`).
//!
//! Symmetric counterpart to `substrate/abstraction/liminal/src/axiom.rs` (`System` Lv.0): pure
//! `const` definitions with zero filesystem I/O and zero dependencies on `scanner/` or `gates/`.
//!
//! Closed five-axiom kernel (`EA-01`..`EA-05`) governing static verification over shared
//! [`crate::scanner::RustIr`].

/// Closed identifier for the five `Envelope Axioms` (`EA-01`..`EA-05`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnvelopeAxiomId {
    /// EA-01: `ObservedCaps(file) ⊆ AllowedCaps(file)` with fail-closed `RustIr` parsing.
    Ea01CapabilityMonotonicity,
    /// EA-02: Relative Topology Laws R1-R3 (`Rank 0 / 1 / 2` x `AbstractionFamily`).
    Ea02RelativeTopology,
    /// EA-03: FFI pointer flow confinement (`substrate/interpretation/ffi/src/ffi_ptr.rs`).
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
    /// Short code (`"EA-01"`..`"EA-05"`).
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

/// Sole file inside `substrate/interpretation/ffi/src/` permitted to perform raw pointer
/// dereferencing, offset arithmetic, `ptr::write*`, or `slice::from_raw_parts*` (Axiom EA-03).
pub const FFI_PTR_THIN_SHELL_FILE: &str = "substrate/interpretation/ffi/src/ffi_ptr.rs";

/// Raw-pointer operations strictly forbidden inside any `unsafe { ... }` block outside
/// [`FFI_PTR_THIN_SHELL_FILE`] in `substrate/interpretation/ffi/src/` (Axiom EA-03).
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
/// blocks outside [`FFI_PTR_THIN_SHELL_FILE`] (Axiom EA-03).
pub const FFI_ALLOWED_UNSAFE_OUTSIDE_SHELL_FREE_CALLS: &[&str] = &["Ok", "Err", "Some"];

/// Method calls permitted inside `unsafe { ... }` blocks outside [`FFI_PTR_THIN_SHELL_FILE`]
/// (Axiom EA-03).
pub const FFI_ALLOWED_UNSAFE_OUTSIDE_SHELL_METHODS: &[&str] = &["get", "is_null"];

/// Explicitly locked `Rank 2` thin-shell files permitted to reference `std::os` in `System`
/// production `src/` (Axiom EA-01 Default-Deny otherwise).
pub const EA01_ALLOWED_STD_OS_SRC_FILES: &[&str] = &[
    "platform/fs/src/fs_io.rs",
    "platform/fs/src/path_guard.rs",
    "platform/process/src/acl.rs",
];

/// Explicitly locked `Rank 2` thin-shell files permitted to reference `std::env` in `System`
/// production `src/` (Axiom EA-01 Default-Deny otherwise).
pub const EA01_ALLOWED_STD_ENV_SRC_FILES: &[&str] = &[
    "platform/process/src/acl.rs",
    "apps/liminika/cli/src/main.rs",
];

/// Approved panic-boundary wrapper function identifiers required at the root of every
/// `pub [unsafe] extern "C" fn` body in `substrate/interpretation/ffi/src/` (Axiom EA-03).
pub const FFI_REQUIRED_GUARD_CALLEES: &[&str] = &["ffi_guard", "ffi_guard_val", "catch_unwind"];

/// Repository directory prefixes scanned by Axiom EA-05 for bare ```` ```compile_fail ```` and
/// disallowed ```` ```ignore ```` / ```` ```no_run ```` doctests.
pub const EA05_COMPILE_FAIL_SCAN_PREFIXES: &[&str] = &[
    "substrate/",
    "adapters/",
    "platform/",
    "apps/",
    "xtask/",
    "archive/eval/candle_eval/",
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
pub const EA04_MONITORED_ERROR_STRUCTS: &[(&str, &str)] = &[(
    "substrate/interpretation/runtime/src/pager.rs",
    "SlotHookError",
)];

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

/// Memory zeroization duty enforced by Axiom EA-04-3 on a confined or secret-bearing type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SecretScrubDuty {
    /// No direct raw buffer owned by this type.
    None,
    /// Must implement a non-vacuous production `impl Drop` invoking [`EA04_SCRUB_CALLEE_NAMES`].
    DropScrub(&'static str),
    /// Composite wrapper delegating scrub duty to owned zeroized / `DropScrub` fields (`0` bare
    /// `String`/`Vec` fields).
    VerifiedWrapper(&'static str),
}

/// Unified single-source-of-truth specification for secret-bearing and confined types
/// (replacing duplicated derive, move-only, drop-scrub, and wrapper tables).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConfinedSecretTypeSpec {
    /// Exact Rust struct/enum identifier.
    pub type_name: &'static str,
    /// When `true`, forbids `CONFINED_FORBIDDEN_DERIVES` (`Debug`/`Display`/`Serialize`/etc.).
    pub forbid_derives: bool,
    /// When `true`, strictly Move-only (forbids `#[derive(Clone)]` and manual `impl Clone`).
    pub move_only: bool,
    /// Required deterministic memory-scrubbing discipline on `Drop`.
    pub scrub: SecretScrubDuty,
}

/// Canonical unified table of secret-bearing types governed by Axiom EA-04 and
/// `declassify_constitution`.
pub const CONFINED_SECRET_TYPE_SPECS: &[ConfinedSecretTypeSpec] = &[
    ConfinedSecretTypeSpec {
        type_name: "DormantSpaceState",
        forbid_derives: false,
        move_only: false,
        scrub: SecretScrubDuty::DropScrub("substrate/interpretation/codec/src/state_store.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "SlotKek",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::DropScrub("substrate/interpretation/codec/src/ports.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "SlotKeyRing",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::VerifiedWrapper("substrate/interpretation/codec/src/ports.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "SealedExportLease",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::DropScrub("substrate/interpretation/codec/src/seal/mod.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "ConfinedReplaySnapshot",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::DropScrub("substrate/interpretation/codec/src/replay_codec.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "OverlayTransientState",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::DropScrub("substrate/interpretation/runtime/src/overlay.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "OverlayPool",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::DropScrub("substrate/interpretation/runtime/src/overlay.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "ConfinedShadowArena",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::DropScrub(
            "substrate/interpretation/runtime/src/shadow_tx/arena.rs",
        ),
    },
    ConfinedSecretTypeSpec {
        type_name: "ConfinedShadowTurnOutcome",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::None,
    },
    ConfinedSecretTypeSpec {
        type_name: "ConfinedRecallIndex",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::DropScrub("substrate/interpretation/runtime/src/recall.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "ConfinedRecallBatch",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::DropScrub("substrate/interpretation/runtime/src/recall.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "ConfinedTraceStore",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::DropScrub("substrate/interpretation/runtime/src/trace.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "ConfinedTraceBatch",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::DropScrub("substrate/interpretation/runtime/src/trace.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "ConfinedIngressRing",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::DropScrub("substrate/interpretation/runtime/src/trace.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "ConfinedIngressBatch",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::DropScrub("substrate/interpretation/runtime/src/trace.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "ConfinedText",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::DropScrub("adapters/llm/src/confinement.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "BoundaryTextItem",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::VerifiedWrapper("adapters/llm/src/confinement.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "PackCandidate",
        forbid_derives: false,
        move_only: true,
        scrub: SecretScrubDuty::None,
    },
    ConfinedSecretTypeSpec {
        type_name: "ScopedPackOutcome",
        forbid_derives: false,
        move_only: true,
        scrub: SecretScrubDuty::None,
    },
    ConfinedSecretTypeSpec {
        type_name: "ShortTextEntry",
        forbid_derives: true,
        move_only: false,
        scrub: SecretScrubDuty::DropScrub("adapters/llm/src/kernel_adapter.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "LlmTurnInput",
        forbid_derives: true,
        move_only: false,
        scrub: SecretScrubDuty::DropScrub("adapters/llm/src/kernel_adapter.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "SidecarTurnInput",
        forbid_derives: true,
        move_only: false,
        scrub: SecretScrubDuty::DropScrub("adapters/llm/src/runtime_adapter/mod.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "SigningKeyPair",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::VerifiedWrapper("platform/crypto/src/lib.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "ConfinedAuthToken",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::DropScrub("adapters/llm/src/wire.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "ConfinedWireBody",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::DropScrub("adapters/llm/src/wire.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "LoopbackConfinedRequest",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::VerifiedWrapper("adapters/llm/src/wire.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "ConfinedTurnResult",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::VerifiedWrapper("apps/liminika/llama/src/client.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "UpwardInterpreter",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::DropScrub("adapters/llm/src/stream_arbiter.rs"),
    },
    ConfinedSecretTypeSpec {
        type_name: "StreamArbiter",
        forbid_derives: true,
        move_only: true,
        scrub: SecretScrubDuty::VerifiedWrapper("adapters/llm/src/stream_arbiter.rs"),
    },
];

/// Recognized deterministic scrubbing callee identifiers satisfying non-vacuous `impl Drop` duty
/// (empty `Drop` or `.clear()`-only fails closed under Axiom EA-04-3).
pub const EA04_SCRUB_CALLEE_NAMES: &[&str] = &[
    "scrub_bytes_in_place",
    "scrub_bytes",
    "scrub_vec_capacity",
    "scrub_string_capacity",
    "zero_scrub",
    "zeroize",
];

/// Source directory prefixes scanned by Axiom EA-04-4 for `PublicOnly` match-arm and `public_*`
/// function body isolation.
pub const EA04_PUBLIC_ISOLATION_SRC_PREFIXES: &[&str] = &[
    "substrate/interpretation/codec/src/",
    "substrate/interpretation/runtime/src/",
    "adapters/llm/src/",
    "apps/liminika/kit/src/",
    "apps/liminika/llama/src/",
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
    "confined_shadow_arena",
    "confined_recall_index",
    "confined_trace_store",
    "confined_ingress_ring",
];
