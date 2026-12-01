// name: xtask/src/abi_constants.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-dependency compile-time C-ABI constant parity gate between `include/liminika/lmnk_types.h`
//! and `liminika_core::abi::*`, plus a reverse-coverage guard for high-churn macro prefixes.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use liminika_core::abi;

use crate::scanner::strip_comments_preserve_lines;

/// High-churn macro prefixes in `include/liminika/lmnk_types.h` that MUST be registered in
/// [`expected_abi_constants`]. Adding a new macro under any of these prefixes without adding its
/// Rust parity entry fails `cargo xtask --check` automatically.
const COVERED_MACRO_PREFIXES: &[&str] = &[
    "LMNK_ABI_",
    "LMNK_CAP_",
    "LMNK_ERR_",
    "LMNK_CONTAINER_FLAG_",
    "LMNK_SECTION_",
    "LMNK_DAG_FLAG_",
    "LMNK_POLICY_",
    "LMNK_TURN_",
    "LMNK_DECODE_STEP_",
    "LMNK_ROPE_STEER_",
    "LMNK_RANK1_",
    "LMNK_ENVELOPE_STEP_",
    "LMNK_BOUNDARY_EMIT_",
    "LMNK_SPACE_OBS_",
    "LMNK_SPACE_STEP_",
    "LMNK_SPACE_KIND_",
    "LMNK_SPACE_RESTRICT_",
    "LMNK_SPACE_MAP_",
    "LMNK_PULSE_",
    "LMNK_CUT_",
    "LMNK_EGO_SYMMETRY_",
    "LMNK_ENVELOPE_BREACH_",
    "LMNK_ENVELOPE_LOCK_",
    "LMNK_ENVELOPE_FLAG_",
];

/// Returns the canonical `(C macro name, Rust compile-time i128 value)` parity table across all
/// six high-ROI C-ABI constant groups directly linked from `liminika_core::abi`.
pub fn expected_abi_constants() -> Vec<(&'static str, i128)> {
    vec![
        // 1. ABI version & capability flags (12)
        (
            "LMNK_ABI_VERSION_MAJOR",
            i128::from(abi::LMNK_ABI_VERSION_MAJOR),
        ),
        (
            "LMNK_ABI_VERSION_MINOR",
            i128::from(abi::LMNK_ABI_VERSION_MINOR),
        ),
        (
            "LMNK_ABI_VERSION_PATCH",
            i128::from(abi::LMNK_ABI_VERSION_PATCH),
        ),
        (
            "LMNK_ABI_VERSION_HEX",
            i128::from(abi::LMNK_ABI_VERSION_HEX),
        ),
        (
            "LMNK_ABI_COMPAT_MASK",
            i128::from(abi::LMNK_ABI_COMPAT_MASK),
        ),
        (
            "LMNK_ABI_COMPAT_VERSION_HEX",
            i128::from(abi::LMNK_ABI_COMPAT_VERSION_HEX),
        ),
        (
            "LMNK_CAP_SWAR_BASELINE",
            i128::from(abi::LMNK_CAP_SWAR_BASELINE),
        ),
        ("LMNK_CAP_SIMD_AVX2", i128::from(abi::LMNK_CAP_SIMD_AVX2)),
        ("LMNK_CAP_SIMD_NEON", i128::from(abi::LMNK_CAP_SIMD_NEON)),
        (
            "LMNK_CAP_SIMD_WASM128",
            i128::from(abi::LMNK_CAP_SIMD_WASM128),
        ),
        (
            "LMNK_CAP_ZERO_ALLOC_CORE",
            i128::from(abi::LMNK_CAP_ZERO_ALLOC_CORE),
        ),
        (
            "LMNK_CAP_INPLACE_CONTEXT_INIT",
            i128::from(abi::LMNK_CAP_INPLACE_CONTEXT_INIT),
        ),
        // 2. Status & error codes (29)
        ("LMNK_OK", i128::from(abi::LMNK_OK.code())),
        (
            "LMNK_ERR_INVALID_ARGUMENT",
            i128::from(abi::LMNK_ERR_INVALID_ARGUMENT.code()),
        ),
        (
            "LMNK_ERR_OUT_OF_MEMORY",
            i128::from(abi::LMNK_ERR_OUT_OF_MEMORY.code()),
        ),
        (
            "LMNK_ERR_BUFFER_TOO_SMALL",
            i128::from(abi::LMNK_ERR_BUFFER_TOO_SMALL.code()),
        ),
        (
            "LMNK_ERR_PANIC_CAUGHT",
            i128::from(abi::LMNK_ERR_PANIC_CAUGHT.code()),
        ),
        (
            "LMNK_ERR_NULL_POINTER",
            i128::from(abi::LMNK_ERR_NULL_POINTER.code()),
        ),
        (
            "LMNK_ERR_INVALID_STATE",
            i128::from(abi::LMNK_ERR_INVALID_STATE.code()),
        ),
        (
            "LMNK_ERR_VERSION_MISMATCH",
            i128::from(abi::LMNK_ERR_VERSION_MISMATCH.code()),
        ),
        (
            "LMNK_ERR_ALIGNMENT",
            i128::from(abi::LMNK_ERR_ALIGNMENT.code()),
        ),
        (
            "LMNK_ERR_IO_FAILURE",
            i128::from(abi::LMNK_ERR_IO_FAILURE.code()),
        ),
        (
            "LMNK_ERR_SUBSTRATE_FULL",
            i128::from(abi::LMNK_ERR_SUBSTRATE_FULL.code()),
        ),
        (
            "LMNK_ERR_NOT_IMPLEMENTED",
            i128::from(abi::LMNK_ERR_NOT_IMPLEMENTED.code()),
        ),
        (
            "LMNK_ERR_ANCHOR_NOT_FOUND",
            i128::from(abi::LMNK_ERR_ANCHOR_NOT_FOUND.code()),
        ),
        (
            "LMNK_ERR_PHASE_OVERFLOW",
            i128::from(abi::LMNK_ERR_PHASE_OVERFLOW.code()),
        ),
        (
            "LMNK_ERR_PHASE_STEP_UNDERFLOW",
            i128::from(abi::LMNK_ERR_PHASE_STEP_UNDERFLOW.code()),
        ),
        (
            "LMNK_ERR_ENTROPY_SINGULARITY",
            i128::from(abi::LMNK_ERR_ENTROPY_SINGULARITY.code()),
        ),
        (
            "LMNK_ERR_CONTAINER_CORRUPTED",
            i128::from(abi::LMNK_ERR_CONTAINER_CORRUPTED.code()),
        ),
        (
            "LMNK_ERR_STORAGE_MAP_FAILED",
            i128::from(abi::LMNK_ERR_STORAGE_MAP_FAILED.code()),
        ),
        (
            "LMNK_ERR_TOPOLOGY_MISMATCH",
            i128::from(abi::LMNK_ERR_TOPOLOGY_MISMATCH.code()),
        ),
        (
            "LMNK_ERR_SUBHEAD_ROUTING_FAILED",
            i128::from(abi::LMNK_ERR_SUBHEAD_ROUTING_FAILED.code()),
        ),
        (
            "LMNK_ERR_KV_KEYFRAME_SEEK_FAILED",
            i128::from(abi::LMNK_ERR_KV_KEYFRAME_SEEK_FAILED.code()),
        ),
        (
            "LMNK_ERR_OBSTRUCTION_UNRESOLVED",
            i128::from(abi::LMNK_ERR_OBSTRUCTION_UNRESOLVED.code()),
        ),
        (
            "LMNK_ERR_EXTENSION_NOT_LOADED",
            i128::from(abi::LMNK_ERR_EXTENSION_NOT_LOADED.code()),
        ),
        (
            "LMNK_ERR_LEDGER_FULL",
            i128::from(abi::LMNK_ERR_LEDGER_FULL.code()),
        ),
        (
            "LMNK_ERR_SPACE_MAP_INVALID",
            i128::from(abi::LMNK_ERR_SPACE_MAP_INVALID.code()),
        ),
        (
            "LMNK_ERR_EGRESS_BLOCKED",
            i128::from(abi::LMNK_ERR_EGRESS_BLOCKED.code()),
        ),
        (
            "LMNK_ERR_LOCAL_CONTAMINATION",
            i128::from(abi::LMNK_ERR_LOCAL_CONTAMINATION.code()),
        ),
        (
            "LMNK_ERR_EPHEMERAL_PERSIST_DENIED",
            i128::from(abi::LMNK_ERR_EPHEMERAL_PERSIST_DENIED.code()),
        ),
        ("LMNK_ERR_UNKNOWN", i128::from(abi::LMNK_ERR_UNKNOWN.code())),
        // 3. Magics, container geometry, flags & sections (27)
        (
            "LMNK_CONTAINER_MAGIC",
            i128::from(abi::LMNK_CONTAINER_MAGIC),
        ),
        ("LMNK_TOPOLOGY_MAGIC", i128::from(abi::LMNK_TOPOLOGY_MAGIC)),
        (
            "LMNK_PHASE_ANCHOR_MAGIC",
            i128::from(abi::LMNK_PHASE_ANCHOR_MAGIC),
        ),
        (
            "LMNK_SPACE_MAP_MAGIC",
            i128::from(abi::LMNK_SPACE_MAP_MAGIC),
        ),
        (
            "LMNK_PHASE_ANCHOR_VERSION",
            i128::from(abi::LMNK_PHASE_ANCHOR_VERSION),
        ),
        (
            "LMNK_CONTAINER_HEADER_BYTES",
            abi::LMNK_CONTAINER_HEADER_BYTES as i128,
        ),
        (
            "LMNK_SECTION_ENTRY_BYTES",
            abi::LMNK_SECTION_ENTRY_BYTES as i128,
        ),
        (
            "LMNK_MAX_CONTAINER_SECTIONS",
            abi::LMNK_MAX_CONTAINER_SECTIONS as i128,
        ),
        (
            "LMNK_MAX_CONTAINER_BYTES",
            abi::LMNK_MAX_CONTAINER_BYTES as i128,
        ),
        ("LMNK_RANK1_GAIN_UNUSED", i128::from(abi::RANK1_GAIN_UNUSED)),
        (
            "LMNK_CONTAINER_FLAG_RUNTIME_SNAPSHOT",
            i128::from(abi::LMNK_CONTAINER_FLAG_RUNTIME_SNAPSHOT),
        ),
        (
            "LMNK_CONTAINER_FLAG_COMPILED_CACHE",
            i128::from(abi::LMNK_CONTAINER_FLAG_COMPILED_CACHE),
        ),
        (
            "LMNK_CONTAINER_FLAG_PORTABLE_PACKAGE",
            i128::from(abi::LMNK_CONTAINER_FLAG_PORTABLE_PACKAGE),
        ),
        (
            "LMNK_CONTAINER_FLAG_IMMUTABLE",
            i128::from(abi::LMNK_CONTAINER_FLAG_IMMUTABLE),
        ),
        (
            "LMNK_CONTAINER_FLAG_LOCAL",
            i128::from(abi::LMNK_CONTAINER_FLAG_LOCAL),
        ),
        (
            "LMNK_CONTAINER_KNOWN_FLAGS",
            i128::from(abi::LMNK_CONTAINER_KNOWN_FLAGS),
        ),
        (
            "LMNK_SECTION_RUNTIME_SNAPSHOT",
            i128::from(abi::LMNK_SECTION_RUNTIME_SNAPSHOT),
        ),
        (
            "LMNK_SECTION_PHASE_ANCHORS",
            i128::from(abi::LMNK_SECTION_PHASE_ANCHORS),
        ),
        (
            "LMNK_SECTION_POINTER_TRAILS",
            i128::from(abi::LMNK_SECTION_POINTER_TRAILS),
        ),
        (
            "LMNK_SECTION_BLOOM_FILTER",
            i128::from(abi::LMNK_SECTION_BLOOM_FILTER),
        ),
        (
            "LMNK_SECTION_LEDGER_SLOT",
            i128::from(abi::LMNK_SECTION_LEDGER_SLOT),
        ),
        (
            "LMNK_SECTION_CAUSAL_PROVENANCE",
            i128::from(abi::LMNK_SECTION_CAUSAL_PROVENANCE),
        ),
        (
            "LMNK_SECTION_RECALL_METADATA",
            i128::from(abi::LMNK_SECTION_RECALL_METADATA),
        ),
        (
            "LMNK_SECTION_SPACE_MAP",
            i128::from(abi::LMNK_SECTION_SPACE_MAP),
        ),
        (
            "LMNK_SECTION_CONTENT_HASH",
            i128::from(abi::LMNK_SECTION_CONTENT_HASH),
        ),
        (
            "LMNK_SECTION_SIGNATURE",
            i128::from(abi::LMNK_SECTION_SIGNATURE),
        ),
        // 3b. Topology DAG flags (6)
        (
            "LMNK_DAG_FLAG_UNIDIRECTIONAL_LIMINAL_ROOT",
            i128::from(abi::LMNK_DAG_FLAG_UNIDIRECTIONAL_LIMINAL_ROOT),
        ),
        (
            "LMNK_DAG_FLAG_SPINE_EGO_ISOLATED",
            i128::from(abi::LMNK_DAG_FLAG_SPINE_EGO_ISOLATED),
        ),
        (
            "LMNK_DAG_FLAG_AXIOM_CUT_LACUNA_ORTHOGONAL",
            i128::from(abi::LMNK_DAG_FLAG_AXIOM_CUT_LACUNA_ORTHOGONAL),
        ),
        (
            "LMNK_DAG_FLAG_NO_STD_CORE",
            i128::from(abi::LMNK_DAG_FLAG_NO_STD_CORE),
        ),
        (
            "LMNK_DAG_FLAG_THREE_DRIVERS_ISOLATED",
            i128::from(abi::LMNK_DAG_FLAG_THREE_DRIVERS_ISOLATED),
        ),
        (
            "LMNK_TOPOLOGY_DAG_FLAGS_CANONICAL",
            i128::from(abi::LMNK_TOPOLOGY_DAG_FLAGS_CANONICAL),
        ),
        // 4. Versioned parameter struct option flags (24)
        (
            "LMNK_POLICY_FLAG_SPINE",
            i128::from(abi::LMNK_POLICY_FLAG_SPINE),
        ),
        (
            "LMNK_POLICY_FLAG_COMPUTE_POOL",
            i128::from(abi::LMNK_POLICY_FLAG_COMPUTE_POOL),
        ),
        (
            "LMNK_POLICY_FLAG_ENVELOPE",
            i128::from(abi::LMNK_POLICY_FLAG_ENVELOPE),
        ),
        (
            "LMNK_POLICY_FLAG_EGO",
            i128::from(abi::LMNK_POLICY_FLAG_EGO),
        ),
        (
            "LMNK_POLICY_KNOWN_FLAGS",
            i128::from(abi::LMNK_POLICY_KNOWN_FLAGS),
        ),
        (
            "LMNK_TURN_FLAG_GUARD_ACTIVE",
            i128::from(abi::LMNK_TURN_FLAG_GUARD_ACTIVE),
        ),
        (
            "LMNK_TURN_FLAG_UNOBSERVED_LOCKED",
            i128::from(abi::LMNK_TURN_FLAG_UNOBSERVED_LOCKED),
        ),
        (
            "LMNK_TURN_KNOWN_FLAGS",
            i128::from(abi::LMNK_TURN_KNOWN_FLAGS),
        ),
        (
            "LMNK_DECODE_STEP_FLAG_EXTERNAL_GUARD",
            i128::from(abi::LMNK_DECODE_STEP_FLAG_EXTERNAL_GUARD),
        ),
        (
            "LMNK_DECODE_STEP_KNOWN_FLAGS",
            i128::from(abi::LMNK_DECODE_STEP_KNOWN_FLAGS),
        ),
        (
            "LMNK_ROPE_STEER_FLAG_UNCLAMPED",
            i128::from(abi::LMNK_ROPE_STEER_FLAG_UNCLAMPED),
        ),
        (
            "LMNK_ROPE_STEER_KNOWN_FLAGS",
            i128::from(abi::LMNK_ROPE_STEER_KNOWN_FLAGS),
        ),
        (
            "LMNK_RANK1_FLAG_FUSED",
            i128::from(abi::LMNK_RANK1_FLAG_FUSED),
        ),
        (
            "LMNK_RANK1_KNOWN_FLAGS",
            i128::from(abi::LMNK_RANK1_KNOWN_FLAGS),
        ),
        (
            "LMNK_ENVELOPE_STEP_FLAG_DEFAULT_BOUNDS",
            i128::from(abi::LMNK_ENVELOPE_STEP_FLAG_DEFAULT_BOUNDS),
        ),
        (
            "LMNK_ENVELOPE_STEP_FLAG_IRREVERSIBLE_INTENT",
            i128::from(abi::LMNK_ENVELOPE_STEP_FLAG_IRREVERSIBLE_INTENT),
        ),
        (
            "LMNK_ENVELOPE_STEP_KNOWN_FLAGS",
            i128::from(abi::LMNK_ENVELOPE_STEP_KNOWN_FLAGS),
        ),
        (
            "LMNK_BOUNDARY_EMIT_KNOWN_FLAGS",
            i128::from(abi::LMNK_BOUNDARY_EMIT_KNOWN_FLAGS),
        ),
        (
            "LMNK_SPACE_OBS_FLAG_OBSERVED",
            i128::from(abi::LMNK_SPACE_OBS_FLAG_OBSERVED),
        ),
        (
            "LMNK_SPACE_OBS_KNOWN_FLAGS",
            i128::from(abi::LMNK_SPACE_OBS_KNOWN_FLAGS),
        ),
        (
            "LMNK_SPACE_STEP_FLAG_OBSERVED",
            i128::from(abi::LMNK_SPACE_STEP_FLAG_OBSERVED),
        ),
        (
            "LMNK_SPACE_STEP_FLAG_ENABLE_EGO",
            i128::from(abi::LMNK_SPACE_STEP_FLAG_ENABLE_EGO),
        ),
        (
            "LMNK_SPACE_STEP_FLAG_DEFAULT_BOUNDS",
            i128::from(abi::LMNK_SPACE_STEP_FLAG_DEFAULT_BOUNDS),
        ),
        (
            "LMNK_SPACE_STEP_KNOWN_FLAGS",
            i128::from(abi::LMNK_SPACE_STEP_KNOWN_FLAGS),
        ),
        // 5. Composite Space Map, Cut, BoundaryPulse & EgoSymmetry constants (48)
        (
            "LMNK_MAX_COMPOSITE_SPACES",
            abi::MAX_COMPOSITE_SPACES as i128,
        ),
        ("LMNK_SPACE_KIND_SOURCE", i128::from(abi::SPACE_KIND_SOURCE)),
        ("LMNK_SPACE_KIND_SINK", i128::from(abi::SPACE_KIND_SINK)),
        (
            "LMNK_SPACE_KIND_COMPOSITE",
            i128::from(abi::SPACE_KIND_COMPOSITE),
        ),
        (
            "LMNK_SPACE_KIND_EXTERNAL_IO",
            i128::from(abi::SPACE_KIND_EXTERNAL_IO),
        ),
        (
            "LMNK_SPACE_KIND_MUTABLE",
            i128::from(abi::SPACE_KIND_MUTABLE),
        ),
        ("LMNK_SPACE_KIND_NEURAL", i128::from(abi::SPACE_KIND_NEURAL)),
        (
            "LMNK_SPACE_KIND_KNOWN_MASK",
            i128::from(abi::SPACE_KIND_KNOWN_MASK),
        ),
        (
            "LMNK_SPACE_RESTRICT_LOCAL_ONLY",
            i128::from(abi::RESTRICT_LOCAL_ONLY),
        ),
        (
            "LMNK_SPACE_RESTRICT_NO_EGRESS",
            i128::from(abi::RESTRICT_NO_EGRESS),
        ),
        (
            "LMNK_SPACE_RESTRICT_IMMUTABLE",
            i128::from(abi::RESTRICT_IMMUTABLE),
        ),
        (
            "LMNK_SPACE_RESTRICT_PINNED",
            i128::from(abi::RESTRICT_PINNED),
        ),
        (
            "LMNK_SPACE_RESTRICT_EPHEMERAL",
            i128::from(abi::RESTRICT_EPHEMERAL),
        ),
        (
            "LMNK_SPACE_RESTRICT_PRIVATE_DEFAULT",
            i128::from(abi::RESTRICT_PRIVATE_DEFAULT),
        ),
        (
            "LMNK_SPACE_RESTRICT_KNOWN_MASK",
            i128::from(abi::RESTRICT_KNOWN_MASK),
        ),
        (
            "LMNK_SPACE_RESTRICT_UPWARD_TAINT_MASK",
            i128::from(abi::RESTRICT_UPWARD_TAINT_MASK),
        ),
        (
            "LMNK_SPACE_MAP_FLAG_HAS_LOCAL_OVERLAY",
            i128::from(abi::SPACE_MAP_FLAG_HAS_LOCAL_OVERLAY),
        ),
        (
            "LMNK_SPACE_MAP_FLAG_EPHEMERAL_LAUNCH",
            i128::from(abi::SPACE_MAP_FLAG_EPHEMERAL_LAUNCH),
        ),
        (
            "LMNK_SPACE_MAP_KNOWN_FLAGS",
            i128::from(abi::SPACE_MAP_KNOWN_FLAGS),
        ),
        ("LMNK_CUT_ORIGIN_NONE", i128::from(abi::CUT_ORIGIN_NONE)),
        (
            "LMNK_CUT_ORIGIN_FROM_BOUNDARY",
            i128::from(abi::CUT_ORIGIN_FROM_BOUNDARY),
        ),
        (
            "LMNK_CUT_ORIGIN_FROM_DELTA",
            i128::from(abi::CUT_ORIGIN_FROM_DELTA),
        ),
        (
            "LMNK_CUT_REGION_UNMARKED",
            i128::from(abi::CUT_REGION_UNMARKED),
        ),
        (
            "LMNK_CUT_REGION_INTERIOR",
            i128::from(abi::CUT_REGION_INTERIOR),
        ),
        ("LMNK_CUT_REGION_SHARED", i128::from(abi::CUT_REGION_SHARED)),
        (
            "LMNK_CUT_REGION_EXTERIOR",
            i128::from(abi::CUT_REGION_EXTERIOR),
        ),
        (
            "LMNK_CUT_PHASE_CUTTABLE",
            i128::from(abi::CUT_PHASE_CUTTABLE),
        ),
        ("LMNK_CUT_PHASE_ACTIVE", i128::from(abi::CUT_PHASE_ACTIVE)),
        (
            "LMNK_CUT_PHASE_GROUNDED",
            i128::from(abi::CUT_PHASE_GROUNDED),
        ),
        ("LMNK_CUT_PHASE_BOTTOM", i128::from(abi::CUT_PHASE_BOTTOM)),
        (
            "LMNK_PULSE_TRIGGER_NONE",
            i128::from(abi::PULSE_TRIGGER_NONE),
        ),
        (
            "LMNK_PULSE_TRIGGER_SYMMETRY_BREAK",
            i128::from(abi::PULSE_TRIGGER_SYMMETRY_BREAK),
        ),
        (
            "LMNK_PULSE_TRIGGER_STAGNATION",
            i128::from(abi::PULSE_TRIGGER_STAGNATION),
        ),
        (
            "LMNK_PULSE_TRIGGER_DEFICIT_BRIDGE",
            i128::from(abi::PULSE_TRIGGER_DEFICIT_BRIDGE),
        ),
        (
            "LMNK_PULSE_TRIGGER_COUNTER_BASIN",
            i128::from(abi::PULSE_TRIGGER_COUNTER_BASIN),
        ),
        (
            "LMNK_PULSE_TRIGGER_ANTI_WINDUP",
            i128::from(abi::PULSE_TRIGGER_ANTI_WINDUP),
        ),
        (
            "LMNK_PULSE_FLAG_OBSERVED",
            i128::from(abi::PULSE_FLAG_OBSERVED),
        ),
        ("LMNK_PULSE_FLAG_FAULT", i128::from(abi::PULSE_FLAG_FAULT)),
        (
            "LMNK_PULSE_FLAG_EXTERIOR_ALERT",
            i128::from(abi::PULSE_FLAG_EXTERIOR_ALERT),
        ),
        (
            "LMNK_PULSE_FLAG_STATIONARY_READY",
            i128::from(abi::PULSE_FLAG_STATIONARY_READY),
        ),
        (
            "LMNK_PULSE_FLAG_CONFLICT_UNRESOLVED",
            i128::from(abi::PULSE_FLAG_CONFLICT_UNRESOLVED),
        ),
        (
            "LMNK_PULSE_FLAG_ENVELOPE_CLIPPED",
            i128::from(abi::PULSE_FLAG_ENVELOPE_CLIPPED),
        ),
        (
            "LMNK_PULSE_FLAG_EXCESS_VETO",
            i128::from(abi::PULSE_FLAG_EXCESS_VETO),
        ),
        (
            "LMNK_PULSE_FLAG_INTERVENED",
            i128::from(abi::PULSE_FLAG_INTERVENED),
        ),
        ("LMNK_PULSE_KNOWN_FLAGS", i128::from(abi::PULSE_KNOWN_FLAGS)),
        (
            "LMNK_EGO_SYMMETRY_FLAG_ENABLED",
            i128::from(abi::EGO_SYMMETRY_FLAG_ENABLED),
        ),
        (
            "LMNK_EGO_SYMMETRY_FLAG_IGNORE_STRUCTURAL_PRIOR",
            i128::from(abi::EGO_SYMMETRY_FLAG_IGNORE_STRUCTURAL_PRIOR),
        ),
        (
            "LMNK_EGO_SYMMETRY_KNOWN_FLAGS",
            i128::from(abi::EGO_SYMMETRY_KNOWN_FLAGS),
        ),
        // 6. Envelope driver constants (15)
        (
            "LMNK_ENVELOPE_BREACH_NONE",
            i128::from(abi::ENVELOPE_BREACH_NONE),
        ),
        (
            "LMNK_ENVELOPE_BREACH_PRESSURE",
            i128::from(abi::ENVELOPE_BREACH_PRESSURE),
        ),
        (
            "LMNK_ENVELOPE_BREACH_CHATTER",
            i128::from(abi::ENVELOPE_BREACH_CHATTER),
        ),
        (
            "LMNK_ENVELOPE_BREACH_EXTERIOR",
            i128::from(abi::ENVELOPE_BREACH_EXTERIOR),
        ),
        (
            "LMNK_ENVELOPE_BREACH_UNDEFINED_FAULT",
            i128::from(abi::ENVELOPE_BREACH_UNDEFINED_FAULT),
        ),
        (
            "LMNK_ENVELOPE_BREACH_KNOWN_MASK",
            i128::from(abi::ENVELOPE_BREACH_KNOWN_MASK),
        ),
        (
            "LMNK_ENVELOPE_LOCK_UNOBSERVED",
            i128::from(abi::ENVELOPE_LOCK_UNOBSERVED),
        ),
        (
            "LMNK_ENVELOPE_LOCK_IRREVERSIBLE",
            i128::from(abi::ENVELOPE_LOCK_IRREVERSIBLE),
        ),
        (
            "LMNK_ENVELOPE_LOCK_FAULT_ISOLATED",
            i128::from(abi::ENVELOPE_LOCK_FAULT_ISOLATED),
        ),
        (
            "LMNK_ENVELOPE_LOCK_EMA_PAUSED",
            i128::from(abi::ENVELOPE_LOCK_EMA_PAUSED),
        ),
        (
            "LMNK_ENVELOPE_FLAG_CONTRACTED",
            i128::from(abi::ENVELOPE_FLAG_CONTRACTED),
        ),
        (
            "LMNK_ENVELOPE_FLAG_RECOVERY_ACTIVE",
            i128::from(abi::ENVELOPE_FLAG_RECOVERY_ACTIVE),
        ),
        (
            "LMNK_ENVELOPE_FLAG_EMA_INITIALIZED",
            i128::from(abi::ENVELOPE_FLAG_EMA_INITIALIZED),
        ),
        (
            "LMNK_ENVELOPE_FLAG_EMA_PAUSED",
            i128::from(abi::ENVELOPE_FLAG_EMA_PAUSED),
        ),
        (
            "LMNK_ENVELOPE_FLAG_KNOWN_MASK",
            i128::from(abi::ENVELOPE_FLAG_KNOWN_MASK),
        ),
    ]
}

struct ParsedHeaderDefines {
    int_values: BTreeMap<String, i128>,
    string_values: BTreeMap<String, String>,
    all_object_macros: BTreeSet<String>,
}

fn join_backslash_continuations(src: &str) -> Vec<String> {
    let mut logical = Vec::new();
    let mut current = String::new();
    for raw_line in src.lines() {
        let trimmed_end = raw_line.trim_end_matches('\r');
        if let Some(prefix) = trimmed_end.strip_suffix('\\') {
            current.push_str(prefix);
            current.push(' ');
        } else {
            current.push_str(trimmed_end);
            logical.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        logical.push(current);
    }
    logical
}

fn parse_header_defines(header_src: &str) -> ParsedHeaderDefines {
    let no_comments = strip_comments_preserve_lines(header_src);
    let mut int_values = BTreeMap::new();
    let mut string_values = BTreeMap::new();
    let mut all_object_macros = BTreeSet::new();

    for line in join_backslash_continuations(&no_comments) {
        let trimmed = line.trim_start();
        let Some(rest) = trimmed.strip_prefix("#define") else {
            continue;
        };
        if !rest.starts_with(|c: char| c.is_ascii_whitespace()) {
            continue;
        }
        let rest = rest.trim_start();
        let name_end = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(rest.len());
        if name_end == 0 {
            continue;
        }
        let name = &rest[..name_end];
        let after_name = &rest[name_end..];
        // Skip function-like macros (`#define FOO(x) ...`) where `(` immediately follows the name.
        if after_name.starts_with('(') {
            continue;
        }
        let body = after_name.trim();
        if body.is_empty() {
            continue;
        }
        all_object_macros.insert(name.to_string());

        if let Some(inner) = body.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
            string_values.insert(name.to_string(), inner.to_string());
            continue;
        }

        if let Some(val) = eval_c_int_expr(body, &int_values) {
            int_values.insert(name.to_string(), val);
        }
    }

    ParsedHeaderDefines {
        int_values,
        string_values,
        all_object_macros,
    }
}

struct ExprParser<'a> {
    src: &'a [u8],
    pos: usize,
    env: &'a BTreeMap<String, i128>,
}

impl<'a> ExprParser<'a> {
    fn new(expr: &'a str, env: &'a BTreeMap<String, i128>) -> Self {
        Self {
            src: expr.as_bytes(),
            pos: 0,
            env,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.pos).copied()
    }

    fn parse_bitor(&mut self) -> Option<i128> {
        let mut lhs = self.parse_bitand()?;
        while self.peek() == Some(b'|') {
            if self.src.get(self.pos + 1) == Some(&b'|') {
                return None;
            }
            self.pos += 1;
            let rhs = self.parse_bitand()?;
            lhs |= rhs;
        }
        Some(lhs)
    }

    fn parse_bitand(&mut self) -> Option<i128> {
        let mut lhs = self.parse_shift()?;
        while self.peek() == Some(b'&') {
            if self.src.get(self.pos + 1) == Some(&b'&') {
                return None;
            }
            self.pos += 1;
            let rhs = self.parse_shift()?;
            lhs &= rhs;
        }
        Some(lhs)
    }

    fn parse_shift(&mut self) -> Option<i128> {
        let mut lhs = self.parse_add()?;
        loop {
            self.skip_ws();
            if self.pos + 1 < self.src.len()
                && self.src[self.pos] == b'<'
                && self.src[self.pos + 1] == b'<'
            {
                self.pos += 2;
                let rhs = self.parse_add()?;
                let shift = u32::try_from(rhs).ok()?;
                lhs = lhs.checked_shl(shift)?;
            } else if self.pos + 1 < self.src.len()
                && self.src[self.pos] == b'>'
                && self.src[self.pos + 1] == b'>'
            {
                self.pos += 2;
                let rhs = self.parse_add()?;
                let shift = u32::try_from(rhs).ok()?;
                lhs = lhs.checked_shr(shift)?;
            } else {
                break;
            }
        }
        Some(lhs)
    }

    fn parse_add(&mut self) -> Option<i128> {
        let mut lhs = self.parse_mul()?;
        loop {
            match self.peek() {
                Some(b'+') => {
                    self.pos += 1;
                    lhs = lhs.checked_add(self.parse_mul()?)?;
                }
                Some(b'-') => {
                    self.pos += 1;
                    lhs = lhs.checked_sub(self.parse_mul()?)?;
                }
                _ => break,
            }
        }
        Some(lhs)
    }

    fn parse_mul(&mut self) -> Option<i128> {
        let mut lhs = self.parse_unary()?;
        while self.peek() == Some(b'*') {
            self.pos += 1;
            lhs = lhs.checked_mul(self.parse_unary()?)?;
        }
        Some(lhs)
    }

    fn try_consume_c_cast(&mut self) -> Option<&'static str> {
        let saved = self.pos;
        if self.peek() != Some(b'(') {
            return None;
        }
        self.pos += 1;
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.src.len()
            && (self.src[self.pos].is_ascii_alphanumeric() || self.src[self.pos] == b'_')
        {
            self.pos += 1;
        }
        let ty_bytes = &self.src[start..self.pos];
        let ty = match ty_bytes {
            b"lmnk_status_t" => "lmnk_status_t",
            b"uint8_t" => "uint8_t",
            b"uint16_t" => "uint16_t",
            b"uint32_t" => "uint32_t",
            b"uint64_t" => "uint64_t",
            b"int8_t" => "int8_t",
            b"int16_t" => "int16_t",
            b"int32_t" => "int32_t",
            _ => {
                self.pos = saved;
                return None;
            }
        };
        if self.peek() == Some(b')') {
            self.pos += 1;
            Some(ty)
        } else {
            self.pos = saved;
            None
        }
    }

    fn parse_unary(&mut self) -> Option<i128> {
        if let Some(cast_ty) = self.try_consume_c_cast() {
            let v = self.parse_unary()?;
            return Some(match cast_ty {
                "lmnk_status_t" | "int32_t" => i128::from(v as i32),
                "uint8_t" => i128::from(v as u8),
                "uint16_t" => i128::from(v as u16),
                "uint32_t" => i128::from(v as u32),
                "uint64_t" => i128::from(v as u64),
                "int8_t" => i128::from(v as i8),
                "int16_t" => i128::from(v as i16),
                _ => v,
            });
        }
        match self.peek()? {
            b'-' => {
                self.pos += 1;
                self.parse_unary()?.checked_neg()
            }
            b'+' => {
                self.pos += 1;
                self.parse_unary()
            }
            b'~' => {
                self.pos += 1;
                Some(!self.parse_unary()?)
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Option<i128> {
        let ch = self.peek()?;
        if ch == b'(' {
            self.pos += 1;
            let val = self.parse_bitor()?;
            if self.peek() != Some(b')') {
                return None;
            }
            self.pos += 1;
            return Some(val);
        }
        if ch.is_ascii_digit() {
            let start = self.pos;
            while self.pos < self.src.len()
                && (self.src[self.pos].is_ascii_alphanumeric() || self.src[self.pos] == b'_')
            {
                self.pos += 1;
            }
            let raw = std::str::from_utf8(&self.src[start..self.pos]).ok()?;
            let trimmed = raw.trim_end_matches(['u', 'U', 'l', 'L']);
            if let Some(hex) = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
            {
                return i128::from_str_radix(hex, 16).ok();
            }
            return trimmed.parse::<i128>().ok();
        }
        if ch.is_ascii_alphabetic() || ch == b'_' {
            let start = self.pos;
            while self.pos < self.src.len()
                && (self.src[self.pos].is_ascii_alphanumeric() || self.src[self.pos] == b'_')
            {
                self.pos += 1;
            }
            let ident = std::str::from_utf8(&self.src[start..self.pos]).ok()?;
            return self.env.get(ident).copied();
        }
        None
    }
}

fn eval_c_int_expr(expr: &str, env: &BTreeMap<String, i128>) -> Option<i128> {
    let mut parser = ExprParser::new(expr, env);
    let val = parser.parse_bitor()?;
    parser.skip_ws();
    if parser.pos == parser.src.len() {
        Some(val)
    } else {
        None
    }
}

/// Verifies C-ABI constant parity and reverse prefix coverage against raw `lmnk_types.h` source.
pub fn check_abi_constant_parity_in_source(header_src: &str, header_label: &str) -> Vec<String> {
    let parsed = parse_header_defines(header_src);
    let expected = expected_abi_constants();
    let mut violations = Vec::new();
    let mut registered_names = BTreeSet::new();

    // Verify ABI version string literal parity.
    registered_names.insert("LMNK_ABI_VERSION_STRING");
    match parsed.string_values.get("LMNK_ABI_VERSION_STRING") {
        Some(c_ver) if c_ver == abi::LMNK_ABI_VERSION_STRING => {}
        Some(c_ver) => violations.push(format!(
            "[c-abi-constant] {header_label}: `LMNK_ABI_VERSION_STRING` mismatch (C={c_ver:?}, Rust={:?})",
            abi::LMNK_ABI_VERSION_STRING
        )),
        None => violations.push(format!(
            "[c-abi-constant] {header_label}: missing `LMNK_ABI_VERSION_STRING`"
        )),
    }

    // Forward check: every expected Rust constant must exist in header and match bit-for-bit.
    for (name, rust_val) in &expected {
        if !registered_names.insert(*name) {
            violations.push(format!(
                "[c-abi-constant] duplicate entry `{name}` in xtask parity table"
            ));
        }
        match parsed.int_values.get(*name) {
            Some(c_val) if c_val == rust_val => {}
            Some(c_val) => violations.push(format!(
                "[c-abi-constant] {header_label}: `{name}` mismatch (C={c_val} / 0x{c_val:X}, Rust={rust_val} / 0x{rust_val:X})"
            )),
            None => violations.push(format!(
                "[c-abi-constant] {header_label}: missing or unparseable `#define {name}` (Rust={rust_val})"
            )),
        }
    }

    // Reverse-coverage guard: any C macro under a high-churn prefix must be registered.
    for macro_name in &parsed.all_object_macros {
        if COVERED_MACRO_PREFIXES
            .iter()
            .any(|prefix| macro_name.starts_with(prefix))
            && !registered_names.contains(macro_name.as_str())
        {
            violations.push(format!(
                "[c-abi-constant-coverage] {header_label}: `#define {macro_name}` matches a guarded prefix \
                 but is not registered in `xtask/src/abi_constants.rs`"
            ));
        }
    }

    violations
}

/// Loads `include/liminika/lmnk_types.h` under `root` and verifies full C-ABI constant parity.
pub fn check_abi_constant_parity(root: &Path) -> Vec<String> {
    let rel = "include/liminika/lmnk_types.h";
    let path = root.join(rel);
    match fs::read_to_string(&path) {
        Ok(src) => check_abi_constant_parity_in_source(&src, rel),
        Err(e) => vec![format!("[c-abi-constant] failed to read {rel}: {e}")],
    }
}
