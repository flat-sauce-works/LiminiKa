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

macro_rules! words {
    { $($w:literal),* $(,)? } => { &[$($w),*] };
}

/// Raw-pointer operations strictly forbidden inside any `unsafe { ... }` block outside
/// [`FFI_PTR_THIN_SHELL_FILE`] in `substrate/interpretation/ffi/src/` (Axiom EA-03).
pub const FFI_RAW_PTR_OPS_FORBIDDEN_OUTSIDE_SHELL: &[&str] = words! {
    "from_raw_parts", "from_raw_parts_mut", "write_bytes", "write_unaligned", "read_unaligned",
    "read", "write", "copy", "copy_nonoverlapping", "offset", "byte_offset", "byte_add", "sub",
    "byte_sub", "add", "wrapping_add", "wrapping_sub", "wrapping_offset", "wrapping_byte_add",
    "wrapping_byte_sub", "wrapping_byte_offset", "as_ref", "as_mut", "new_unchecked", "transmute",
    "transmute_copy", "get_unchecked", "get_unchecked_mut", "assume_init", "cast_mut",
};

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
    "tools/bench/",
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

/// Public parser/CLI error structs explicitly permitted to carry raw diagnostic string payloads
/// (symmetric with `allow_str` in [`crate::envelope::MONITORED_ERROR_ENUMS`]); every other
/// auto-discovered `pub struct *Error` across System crates is audited by Axiom EA-04-1.
pub const EA04_ALLOW_STR_ERROR_STRUCTS: &[(&str, &str)] =
    &[("substrate/interpretation/spec/src/parser.rs", "SpecError")];

/// Raw string, path, character, and heap byte-buffer type names forbidden anywhere in the
/// transitive field/variant closure of security boundary error types (Axiom EA-04-1).
pub const EA04_FORBIDDEN_ERROR_PAYLOAD_TYPES: &[&str] = &[
    "String", "PathBuf", "OsString", "Vec", "str", "char", "Path", "OsStr", "Cow", "CString",
    "CStr", "Box",
];

/// Whitelisted primitive and standard-library scalar leaf types terminating transitive closure
/// traversal under Axiom EA-04-1.
pub const EA04_ALLOWED_SCALAR_LEAF_TYPES: &[&str] = words! {
    "u8", "u16", "u32", "u64", "u128", "usize", "i8", "i16", "i32", "i64", "i128", "isize", "bool",
    "f32", "f64", "Option", "NonZeroU8", "NonZeroU16", "NonZeroU32", "NonZeroU64", "NonZeroUsize",
    "ErrorKind", "PhantomData",
};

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

macro_rules! secret_specs {
    { $( $kind:ident ( $($arg:expr),* $(,)? ) ; )* } => {
        &[ $( secret_specs!(@one $kind ( $($arg),* )) ),* ]
    };
    (@one drop ($name:expr, $file:expr)) => {
        ConfinedSecretTypeSpec {
            type_name: $name, forbid_derives: true, move_only: true,
            scrub: SecretScrubDuty::DropScrub($file),
        }
    };
    (@one wrap ($name:expr, $file:expr)) => {
        ConfinedSecretTypeSpec {
            type_name: $name, forbid_derives: true, move_only: true,
            scrub: SecretScrubDuty::VerifiedWrapper($file),
        }
    };
    (@one custom ($name:expr, $fd:expr, $mo:expr, $sc:expr)) => {
        ConfinedSecretTypeSpec {
            type_name: $name, forbid_derives: $fd, move_only: $mo, scrub: $sc,
        }
    };
}

/// Canonical unified table of secret-bearing types governed by Axiom EA-04 and
/// `declassify_constitution`.
pub const CONFINED_SECRET_TYPE_SPECS: &[ConfinedSecretTypeSpec] = secret_specs! {
    drop("ConfinedShadowFrame", "substrate/abstraction/liminal/src/shadow.rs");
    drop("ConfinedShadowVerdict", "substrate/abstraction/liminal/src/shadow.rs");
    custom("DormantSpaceState", false, false,
        SecretScrubDuty::DropScrub("substrate/interpretation/codec/src/state_store.rs"));
    drop("SlotKek", "substrate/interpretation/codec/src/ports.rs");
    wrap("SlotKeyRing", "substrate/interpretation/codec/src/ports.rs");
    drop("SealDek", "substrate/interpretation/codec/src/aead_seal.rs");
    drop("SealedExportLease", "substrate/interpretation/codec/src/seal/mod.rs");
    drop("ConfinedReplaySnapshot", "substrate/interpretation/codec/src/replay_codec.rs");
    drop("ConfinedRetainedSealInput", "substrate/interpretation/codec/src/retained_seal.rs");
    drop("ConfinedRecordSlot", "substrate/interpretation/codec/src/retained_seal.rs");
    drop("ConfinedRetainedNode", "substrate/interpretation/codec/src/retained_seal.rs");
    drop("ConfinedExpansionSummary", "substrate/interpretation/codec/src/retained_store.rs");
    drop("ConfinedRollupInspection", "substrate/interpretation/codec/src/confined_retained_store.rs");
    drop("ConfinedExpansionBatch", "substrate/interpretation/codec/src/confined_retained_store.rs");
    drop("ConfinedRetainedStore", "substrate/interpretation/codec/src/confined_retained_store.rs");
    drop("OverlayTransientState", "substrate/interpretation/runtime/src/overlay.rs");
    drop("OverlayPool", "substrate/interpretation/runtime/src/overlay.rs");
    drop("ConfinedShadowArena", "substrate/interpretation/runtime/src/shadow_tx/arena.rs");
    drop("ConfinedShadowTurnOutcome", "substrate/interpretation/runtime/src/shadow_tx/mod.rs");
    drop("ConfinedRecallIndex", "substrate/interpretation/runtime/src/recall.rs");
    drop("ConfinedRecallBatch", "substrate/interpretation/runtime/src/recall.rs");
    drop("ConfinedTraceStore", "substrate/interpretation/runtime/src/trace.rs");
    drop("ConfinedTraceBatch", "substrate/interpretation/runtime/src/trace.rs");
    drop("ConfinedIngressRing", "substrate/interpretation/runtime/src/trace.rs");
    drop("ConfinedIngressBatch", "substrate/interpretation/runtime/src/trace.rs");
    drop("ConfinedText", "adapters/llm/src/confinement.rs");
    wrap("BoundaryTextItem", "adapters/llm/src/confinement.rs");
    custom("PackCandidate", false, true, SecretScrubDuty::None);
    custom("ScopedPackOutcome", false, true, SecretScrubDuty::None);
    custom("ShortTextEntry", true, false,
        SecretScrubDuty::DropScrub("adapters/llm/src/kernel_adapter.rs"));
    custom("LlmTurnInput", true, false,
        SecretScrubDuty::DropScrub("adapters/llm/src/kernel_adapter.rs"));
    custom("SidecarTurnInput", true, false,
        SecretScrubDuty::DropScrub("adapters/llm/src/runtime_adapter/mod.rs"));
    wrap("SigningKeyPair", "platform/crypto/src/lib.rs");
    drop("ConfinedOutboundBearerToken", "adapters/llm/src/wire.rs");
    drop("ConfinedWireBody", "adapters/llm/src/wire.rs");
    wrap("LoopbackConfinedRequest", "adapters/llm/src/wire.rs");
    wrap("ConfinedTurnResult", "apps/liminika/llama/src/client.rs");
    drop("ConfinedSessionState", "apps/liminika/llama/src/session.rs");
    drop(
        "ConfinedUpwardInterpreter",
        "adapters/llm/src/stream_arbiter_confined.rs",
    );
    wrap(
        "ConfinedStreamArbiter",
        "adapters/llm/src/stream_arbiter_confined.rs",
    );
    drop("ConfinedShadowTree", "adapters/shadow/src/tree.rs");
    drop("ConfinedFrontier", "adapters/shadow/src/tree.rs");
    drop("ConfinedContinuationPlan", "adapters/shadow/src/decision.rs");
    drop("ConfinedSectorTree", "adapters/shadow/src/sector.rs");
    custom("ConfinedSectorView", true, true, SecretScrubDuty::None);
    drop("ConfinedFoldLog", "adapters/shadow/src/sector.rs");
    drop("ConfinedInboundBearerToken", "apps/liminika/kit/src/gateway/security.rs");
    drop("ConfinedByteBuffer", "apps/liminika/kit/src/gateway/security.rs");
    drop("ConfinedRetainedZone", "apps/liminika/kit/src/shadow/control/retained_session.rs");
};

/// Minimal audited boundary accessors permitted exclusively on non-`Confined*` secret-bearing
/// types (`(rel_path, type_name, fn_name)`). `Confined*` types receive zero entries here and are
/// governed solely by `ALLOWED_DECLASSIFY_DEFINITIONS`.
pub const EA04_AUDITED_NON_CONFINED_ACCESSORS: &[(&str, &str, &str)] = &[
    // Crate-internal AEAD key material reference inside `liminika-codec`.
    (
        "substrate/interpretation/codec/src/ports.rs",
        "SlotKek",
        "as_bytes",
    ),
    (
        "substrate/interpretation/codec/src/aead_seal.rs",
        "SealDek",
        "as_bytes",
    ),
    // Encrypted Recovery-only export ciphertext and public Pathless binding digest.
    (
        "substrate/interpretation/codec/src/seal/mod.rs",
        "SealedExportLease",
        "as_bytes",
    ),
    (
        "substrate/interpretation/codec/src/seal/mod.rs",
        "SealedExportLease",
        "space_binding_blake3",
    ),
    // Strictly public-variant projection returning `None` for `BoundaryTextItem::Confined`.
    (
        "adapters/llm/src/confinement.rs",
        "BoundaryTextItem",
        "as_public_str",
    ),
    // Scoped Zeroizing seed export callback and public verifying-key/signature trait outputs.
    ("platform/crypto/src/lib.rs", "SigningKeyPair", "save_via"),
    (
        "platform/crypto/src/lib.rs",
        "SigningKeyPair",
        "verifying_key_bytes",
    ),
    (
        "platform/crypto/src/lib.rs",
        "SigningKeyPair",
        "sign_message",
    ),
];

/// Canonical `#![no_std]` scrub primitives whose own definitions must statically contain both
/// `black_box(&mut ...)` / mutable-param barrier and a trailing `SeqCst` compiler fence.
pub const EA04_CANONICAL_SCRUB_PRIMITIVES: (&str, &[&str]) = (
    "substrate/abstraction/liminal/src/axiom.rs",
    &[
        "scrub_bytes_in_place",
        "scrub_slot_in_place",
        "scrub_slice_in_place",
        "scrub_option_in_place",
    ],
);

/// Trusted workspace RAII byte-scrubbing guard structs (`(file_rel, type_name)`) whose own
/// production `impl Drop` definitions are unconditionally audited by Axiom EA-04-3 (non-vacuous
/// scrub callee + by-value `black_box` DSE rejection) and recognized inside `VerifiedWrapper`
/// fields alongside `Zeroizing`.
pub const EA04_TRUSTED_SCRUB_GUARDS: &[(&str, &str)] = &[
    (
        "substrate/abstraction/liminal/src/axiom.rs",
        "ScrubBytesGuard",
    ),
    (
        "substrate/interpretation/codec/src/state_store.rs",
        "ScrubVecGuard",
    ),
];

/// Recognized deterministic scrubbing callee identifiers satisfying non-vacuous `impl Drop` duty
/// (empty `Drop` or `.clear()`-only fails closed under Axiom EA-04-3).
pub const EA04_SCRUB_CALLEE_NAMES: &[&str] = &[
    "scrub_bytes_in_place",
    "scrub_slot_in_place",
    "scrub_slice_in_place",
    "scrub_option_in_place",
    "scrub_bytes",
    "scrub_vec_capacity",
    "scrub_vec_full_capacity",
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
    "adapters/shadow/src/",
    "apps/liminika/cli/src/",
    "apps/liminika/kit/src/",
    "apps/liminika/llama/src/",
];

/// Function name prefixes audited for strict `PublicOnly` isolation under Axiom EA-04-4
/// (covering composite, shadow, retained, and gateway public entrypoints alongside `public_*`).
pub const EA04_PUBLIC_FN_PREFIXES: &[&str] = &[
    "public_",
    "pack_public_",
    "run_public_",
    "step_shadow_public",
    "step_public",
    "commit_public_",
    "decide_public_",
    "execute_shadow_llama_public_",
    "from_public_",
    "append_public_",
    "build_public_",
    "flush_public_",
    "expand_public_",
];

/// Confined/local-plane state identifiers strictly forbidden inside `PublicOnly` match-arm RHS
/// expressions and [`EA04_PUBLIC_FN_PREFIXES`] function bodies (Axiom EA-04-4).
pub const EA04_PUBLIC_ONLY_FORBIDDEN_IDENTS: &[&str] = words! {
    "local_plane", "confined_resident", "confined_warm", "overlay_pool", "full_map_crc32",
    "inclusive_deviation_epoch", "expose_confined_str", "expose_for_local_scope",
    "confined_latency_filter", "confined_shadow_arena", "confined_recall_index",
    "confined_trace_store", "confined_ingress_ring", "confined_sector_tree",
    "confined_fold_log", "confined_shadow_tree", "confined_frontier", "confined_zone",
    "confined_session", "confined_bearer_token", "confined_byte_buffer", "ConfinedShadowFrame",
    "ConfinedShadowVerdict", "ConfinedShadowTree", "ConfinedFrontier", "ConfinedSectorTree",
    "ConfinedFoldLog", "ConfinedContinuationPlan", "ConfinedTurnResult", "ConfinedWireBody",
    "ConfinedOutboundBearerToken", "ConfinedInboundBearerToken", "ConfinedSessionState",
    "ConfinedRetainedNode", "ConfinedExpansionBatch", "ConfinedRetainedStore",
    "confined_retained_store", "ConfinedRetainedZone", "confined_retained_zone",
    "ConfinedUpwardInterpreter", "ConfinedStreamArbiter",
};
