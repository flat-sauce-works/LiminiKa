// name: xtask/src/envelope/excisions.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Declarative Two-Tier Topological Excision Ledger (`EXCISIONS`) driving:
//! 1. The 5-Clause Tombstone Gate (`Permanent <= 8`, `Migration { prune_at }`, Overdue Migration
//!    Fail under `EA-05`, No-Ghost-Path Guard, and Positive-Control Checks),
//! 2. The two-table `docs/maps/EXCISION_MAP.md` renderer (`--excision-map`), and
//! 3. The reverse-lookup CLI (`cargo xtask --why-locus <query>`).
//!
//! Pure `const` data only (`0` I/O, `0` internal dependencies outside `policy`).

use crate::envelope::policy::CONSTITUTIONAL_BANNED_VOCAB;

/// Strict upper ceiling on [`ExcisionTier::Permanent`] records in [`EXCISIONS`] (`<= 8`).
pub const MAX_PERMANENT_EXCISIONS: usize = 8;

/// Lifecycle tier governing a tombstone record under the 5-Clause Tombstone Specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExcisionTier {
    /// Permanent constitutional, security, or non-bypass invariant (`<= 8` cap).
    Permanent,
    /// Time-bounded refactoring or rename guard failing closed under `EA-05` once
    /// `workspace_version >= prune_at`.
    Migration {
        /// `(major, minor, patch)` SemVer milestone at which this guard must be pruned.
        prune_at: (u32, u32, u32),
    },
}

impl ExcisionTier {
    /// Returns `true` for permanent constitutional guards.
    pub const fn is_permanent(self) -> bool {
        matches!(self, Self::Permanent)
    }
}

/// Architectural disposition of an excised symbol, field, or module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExcisionDisposition {
    /// Permanently removed from the codebase without replacement.
    Deleted,
    /// Structurally renamed or flattened to match its single concrete responsibility.
    Renamed,
}

impl ExcisionDisposition {
    /// Human-readable label for Markdown maps and CLI output.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Deleted => "Deleted",
            Self::Renamed => "Renamed",
        }
    }
}

/// Single declarative topological excision record (3-in-1 SSOT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExcisionRecord {
    /// Stable short identifier (`P-xx`, `EXC-xx`, or `MIG-*`).
    pub id: &'static str,
    /// Lifecycle tier (`Permanent` vs `Migration { prune_at }`).
    pub tier: ExcisionTier,
    /// Topological coordinate (`Layer / Crate / Module or Struct@offset`).
    pub locus: &'static str,
    /// Exact byte range, bit index, or file/module scope affected.
    pub offset_or_scope: &'static str,
    /// Public technical milestone when this excision occurred (never internal step labels).
    pub excised_in: &'static str,
    /// Architectural disposition of the excised surface.
    pub disposition: ExcisionDisposition,
    /// Deleted repository-relative file or directory paths forbidden from reappearing in `RepoTree`.
    pub path_tombstones: &'static [&'static str],
    /// Exact Rust/C identifier tokens forbidden from reappearing in active source or C headers.
    pub ident_tombstones: &'static [&'static str],
    /// High-specificity obsolete phrases or tokens forbidden in doc comments, test names, C header
    /// comments, and non-frozen public Markdown files.
    pub doc_tombstones: &'static [&'static str],
    /// Canonical replacement locus or `None` when permanently removed.
    pub replacement: &'static str,
    /// Concise engineering rationale explaining why this surface was excised.
    pub rationale: &'static str,
    /// Live verification anchor or gate guarding against regression.
    pub guarding_anchor: &'static str,
    /// Explicit technical trigger required before considering any future reconstruction.
    pub reconstruction_trigger: &'static str,
}

macro_rules! words {
    { $($w:literal),* $(,)? } => { &[$($w),*] };
}

/// Canonical Two-Tier Topological Excision Ledger (`Permanent` constitutional records first,
/// followed by time-bounded `Migration` records).
pub const EXCISIONS: &[ExcisionRecord] = &[
    // =========================================================================
    // Permanent Constitutional & Security Non-Bypass Guards (4 / 8 cap)
    // =========================================================================
    ExcisionRecord {
        id: "P-01",
        tier: ExcisionTier::Permanent,
        locus: "Lv.2 / liminika-core / container.rs (Legacy v0.7 Framing)",
        offset_or_scope: "Legacy 0x0000_0700 header & unauthenticated section table kind/flags",
        excised_in: "v0.9.0 (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::Deleted,
        path_tombstones: &[],
        ident_tombstones: &[
            "CONTAINER_MAGIC",
            "CONTAINER_VERSION_V07",
            "LMNK_CONTAINER_MAGIC",
            "LMNK_CONTAINER_VERSION_V07",
            "LMNK_CAP_CONTAINER_V07_BLAKE3",
            "lmnk_container_header_t",
            "lmnk_section_entry_t",
        ],
        doc_tombstones: &[
            "Canonical `v0.7` section ID",
            "v0.7 section namespace",
            "CONTAINER_MAGIC",
            "CONTAINER_VERSION_V07",
            "LMNK_CAP_CONTAINER_V07_BLAKE3",
            "0x0000_0700",
            "0x00000700",
        ],
        replacement: concat!(
            "CONTAINER_SIGNATURE + Container format 0x0000_0200 with section_table_crc32 and ",
            "100% 1-bit flip rejection"
        ),
        rationale: concat!(
            "Container v0.7 left SectionEntry::{kind,flags} outside header CRC32 coverage; ",
            "unauthenticated section-table framing is permanently forbidden."
        ),
        guarding_anchor: "substrate/abstraction/core/tests/container_fault_injection.rs",
        reconstruction_trigger: "None; legacy unauthenticated section-table framing must never be reintroduced.",
    },
    ExcisionRecord {
        id: "P-02",
        tier: ExcisionTier::Permanent,
        locus: "Lv.3 / liminika-runtime / WholeView Single Observation Gateway",
        offset_or_scope: "Direct inner-field & unscoped live Mermaid observation bypass helpers",
        excised_in: "v0.9.0 (Runtime Single Gateway)",
        disposition: ExcisionDisposition::Deleted,
        path_tombstones: &[],
        ident_tombstones: &[
            "telemetry_index_mut",
            "observer_index_mut",
            "domain_map_mut",
            "render_live_domain_map_mermaid",
        ],
        doc_tombstones: &[
            "telemetry_index_mut",
            "observer_index_mut",
            "domain_map_mut",
            "render_live_domain_map_mermaid",
        ],
        replacement: concat!(
            "WholeView<'a> (TelemetryScope-enforced), WholeView::render_live_mermaid, ",
            "and BrokerRecencyView<'a>"
        ),
        rationale: concat!(
            "Direct mutable observation accessors and unscoped live Mermaid renderers bypassed ",
            "TelemetryScope::PublicOnly non-interference and are permanently forbidden."
        ),
        guarding_anchor: "substrate/interpretation/runtime/tests/whole_view_dst.rs (INV-09)",
        reconstruction_trigger: "None; all live runtime observation must traverse visibility-enforced read views.",
    },
    ExcisionRecord {
        id: "P-03",
        tier: ExcisionTier::Permanent,
        locus: "Runtime / Adapters / Apps / Two-Zone Secret Confinement & .lmnkl Binding",
        offset_or_scope: "Unscoped map/loader APIs, v2 .lmnkl decoders, mixed turn results",
        excised_in: "v0.9.0 (Two-Zone Confinement & EA-04)",
        disposition: ExcisionDisposition::Deleted,
        path_tombstones: &[],
        ident_tombstones: &[
            "SidecarTurnResult",
            "calm_bypass",
            "render_domain_map_mermaid",
            "render_static_domain_map_mermaid",
            "decode_lmnkl",
            "load_state_file",
            "deviation_window_bits",
            "active_map_crc32",
            "local_deviation_epoch",
            "build_default_llm_topology",
        ],
        doc_tombstones: &[
            "SidecarTurnResult",
            "calm_bypass",
            "render_domain_map_mermaid",
            "render_static_domain_map_mermaid",
            "decode_lmnkl(",
            "load_state_file(",
            "active_map_crc32",
            "local_deviation_epoch",
            "build_default_llm_topology",
            "TopologyAtlas::filter_spaces",
            "ObserverIndex::deviation_window_bits",
        ],
        replacement: concat!(
            "PublicTurnResult / ConfinedTurnResult, nominal_bypass, render_telemetry_map_mermaid_scoped, ",
            "decode_lmnkl_for_space_with_port / SealedSlotPipeline (Per-File Slot Seal + SpaceStateMeta v1 + ",
            "StateLoadExpectation), effective_deviation_window, map_crc32(scope), ",
            "deviation_epoch(scope), build_public_llm_topology / build_confined_llm_topology"
        ),
        rationale: concat!(
            "Excised unscoped public/confined bypasses, v2 unprotected .lmnkl loaders, and mixed ",
            "public/confined turn results so two-zone confinement boundaries remain unbypassable."
        ),
        guarding_anchor: "xtask:excisions + xtask:envelope_axioms (EA-04)",
        reconstruction_trigger: "None; scoped APIs and two-zone topologies are permanently required.",
    },
    ExcisionRecord {
        id: "P-04",
        tier: ExcisionTier::Permanent,
        locus: "Workspace / Constitutional Banned Vocabulary SSOT",
        offset_or_scope: "Single-source banned metaphors & retired terms (CONSTITUTIONAL_BANNED_VOCAB)",
        excised_in: "v0.10.0-dev (Colorless Engineering Constitution)",
        disposition: ExcisionDisposition::Deleted,
        path_tombstones: &[],
        ident_tombstones: CONSTITUTIONAL_BANNED_VOCAB,
        doc_tombstones: CONSTITUTIONAL_BANNED_VOCAB,
        replacement: "Colorless engineering terms (junction, boundary, nominal, graph, trace, runtime)",
        rationale: concat!(
            "Single-source constitutional guard blocking metaphors, companion-app bleed, and ",
            "retired vocabulary across Rust, C headers, .lmnk examples, and public docs."
        ),
        guarding_anchor: "xtask:excisions + xtask:purity + xtask:integrity_audit",
        reconstruction_trigger: "None; colorless one-concept-one-word vocabulary is permanently enforced.",
    },
    // =========================================================================
    // Time-Bounded Migration Guard: v0.10.0 Structural Reorg & Debt Removal (prune_at v1.0.0)
    // =========================================================================
    ExcisionRecord {
        id: "MIG-V10-REORG",
        tier: ExcisionTier::Migration {
            prune_at: (1, 0, 0),
        },
        locus: "Workspace / v0.10 Five-Tier Skeleton, Naming Cleanup & PendingMap Excision",
        offset_or_scope: concat!(
            "crates/bridges/tests -> substrate/platform/apps/archive, TopologyGraph, ",
            "host/bridge/store cleanup, ports.rs, PendingMap & Polarity::Predicted full removal"
        ),
        excised_in: "v0.10.0-dev (Non-Definition of Realization & Debt Removal)",
        disposition: ExcisionDisposition::Renamed,
        path_tombstones: &[
            "crates",
            "bridges",
            "tests",
            "docs/architecture",
            "substrate/abstraction/core/src/pending_map.rs",
            "substrate/interpretation/runtime/src/spec_bridge.rs",
            "substrate/interpretation/runtime/tests/host_error_matrix.rs",
            "substrate/interpretation/runtime/tests/host_integration.rs",
            "adapters/llm/src/bridge.rs",
            "adapters/llm/src/runtime_bridge",
            "adapters/llm/tests/runtime_bridge_e2e.rs",
            "apps/liminika/llama/src/host_bridge.rs",
            "apps/liminika/cli/tests/store_integration.rs",
            "apps/liminika/cli/tests/fault_injection_store.rs",
            "fuzz/fuzz_targets/bridge_llama_parser.rs",
        ],
        ident_tombstones: words! {
            "TopologyAtlas", "AtlasBlueprint", "AtlasError", "liminika_host", "liminika_store",
            "liminika_bridge_llama", "PendingMap", "PendingSlot", "PendingEntry", "PendingMatch",
            "PENDING_MAP_CAPACITY", "SECTION_KIND_PENDING_MAP", "LMNK_SECTION_PENDING_MAP",
            "LMNK_PENDING_MAP_CAPACITY", "lmnk_pending_map_step", "lmnk_pending_slot_t",
            "lmnk_pending_map_t", "lmnk_pending_map_step_params_t",
            "lmnk_pending_map_step_result_t", "LmnkPendingMapStepParams",
            "LmnkPendingMapStepResult", "LMNK_PENDING_OP_INIT", "LMNK_PENDING_OP_RETAIN",
            "LMNK_PENDING_OP_PROBE", "LMNK_PENDING_OP_DECAY", "ProvisionalLink", "SyntheticPair",
            "provisional_link_count", "synthetic_pair_count", "confine_predicted",
            "synthesize_predicted", "LENS_FLAG_EXTERIOR_AS_PREDICTED",
            "LMNK_LENS_FLAG_EXTERIOR_AS_PREDICTED", "lmnk_channel_mask_spec_t",
            "lmnk_channel_face_raw_t", "lmnk_junction_match_info_t",
            "LMNK_JUNCTION_POLARITY_EMPTY", "LMNK_JUNCTION_POLARITY_ACTUAL",
            "LMNK_JUNCTION_POLARITY_PREDICTED", "HostMeta", "SECTION_HOST_META",
            "HOST_META_FLAG_LOCAL_ONLY", "HOST_META_FLAG_SECRET_TAINTED", "HOST_META_KNOWN_FLAGS",
            "encode_host_meta", "HostTelemetrySource", "HOST_BOUND_AXES", "HOST_TRACE_CAP",
            "HOST_PENDING_CAP", "default_host_bounds", "default_host_residual", "HostPhysicalSec",
            "is_host_physical_sec", "HostPhysicalClock", "from_host_scope", "LlmKernelBridge",
            "LlmBridgeConfig", "RuntimeBridgeError", "BridgeError", "CryptoPortError",
            "NetPortError", "PackageSignaturePort", "PlatformBridge",
        },
        doc_tombstones: words! {
            "TopologyAtlas", "AtlasBlueprint", "AtlasError", "liminika-host", "liminika-store",
            "liminika-bridge-llama", "PendingMap", "PendingSlot", "lmnk_pending_map_step",
            "SECTION_KIND_PENDING_MAP", "Polarity::Predicted", "HostMeta", "HostTelemetrySource",
            "HostPhysicalClock", "LlmKernelBridge", "RuntimeBridgeError", "BridgeError",
            "CryptoPortError", "NetPortError", "PackageSignaturePort", "platform_bridge",
            "host_bridge.rs", "bridge_llama_parser.rs", "ProvisionalLink", "SyntheticPair",
            "bypass = allow", "bypass = deny", "mode = nominal",
        },
        replacement: concat!(
            "Five-tier workspace (substrate/adapters/platform/apps/archive), TopologyGraph, ",
            "SpaceStateMeta, AxisTelemetrySource, MonotonicWallClock, LlmKernelAdapter, ",
            "LlmRuntimeError, LlamaClientError, CryptoError/NetError/SignatureVerifierPort, ",
            "platform_layer, and 3-section .lmnkl without PendingMap"
        ),
        rationale: concat!(
            "Consolidated all v0.10.0 structural reorganization, legacy host/bridge/store cleanup, ",
            "and full PendingMap / Polarity::Predicted excision into one milestone-scoped guard ",
            "auto-pruned at v1.0.0."
        ),
        guarding_anchor: "xtask:excisions + xtask:dag + xtask:tree_audit + xtask:envelope_axioms",
        reconstruction_trigger: "None; speculative evaluation enters via v0.11 liminika-shadow.",
    },
    // =========================================================================
    // Time-Bounded Migration Guard: v0.11.0 Shadow Three-Mode Reorg & Naming Unification
    // =========================================================================
    ExcisionRecord {
        id: "MIG-V11-SHADOW",
        tier: ExcisionTier::Migration {
            prune_at: (1, 0, 0),
        },
        locus: "Adapters / Apps / Shadow Three-Mode Unification & Colorless Conformance Naming",
        offset_or_scope: concat!(
            "kit/src/{shadow_board,verify_chaos} -> kit/src/shadow/{control,telemetry,verify}, ",
            "cli/src/verify_chaos.rs -> verify_conformance.rs, colorless ProbeOp/VerifyFailureReport/",
            "LaneMountTable/ShadowGatewayHandler/ConfinedOutboundBearerToken/",
            "ConfinedInboundBearerToken/MemoryNdjsonTelemetrySink"
        ),
        excised_in: "v0.11.0-dev (Shadow Three-Mode & Colorless Naming Unification)",
        disposition: ExcisionDisposition::Renamed,
        path_tombstones: &[
            "apps/liminika/kit/src/verify_chaos",
            "apps/liminika/kit/src/shadow_board",
            "apps/liminika/cli/src/verify_chaos.rs",
            "apps/liminika/kit/tests/verify_chaos_controls.rs",
            "apps/liminika/kit/tests/shadow_composite_and_pure_shadow_e2e.rs",
            "substrate/interpretation/codec/src/aead_envelope.rs",
            "substrate/interpretation/codec/src/memory_seal.rs",
            "substrate/interpretation/codec/src/memory_pyramid.rs",
            "substrate/interpretation/codec/src/confined_memory_pyramid.rs",
            "substrate/interpretation/runtime/src/memory_trace.rs",
            "apps/liminika/kit/src/shadow/control/memory_session.rs",
            "apps/liminika/kit/src/shadow/verify/integrity_memory_checks.rs",
            "apps/liminika/kit/tests/memory_long_horizon_stress.rs",
            "apps/liminika/kit/src/shadow/verify/targets.rs",
            "apps/liminika/kit/tests/kit_five_facades_e2e.rs",
            "substrate/interpretation/codec/src/seal/envelope.rs",
            "substrate/abstraction/core/tests/non_llm_core.rs",
            "substrate/abstraction/kernel/tests/non_llm_domains.rs",
        ],
        ident_tombstones: words! {
            "ChaosOp", "ChaosOpKind", "DEFAULT_CHAOS_SCHEDULE_STEPS", "MAX_CHAOS_SCHEDULE_STEPS",
            "generate_chaos_schedule", "CHAOS_DOSSIER_SCHEMA_VERSION", "MAX_CHAOS_SEEDS",
            "DEFAULT_CHAOS_DDMIN_EVALS", "ChaosTargetKind", "ChaosTargetSelector",
            "ChaosDivergenceCell", "ChaosViolation", "ChaosHitCounts", "ChaosDdminSummary",
            "ChaosFailureDossier", "ChaosSuiteConfig", "ChaosSuiteReport",
            "run_chaos_for_target", "run_chaos_for_target_with_hits", "run_builtin_chaos_suite",
            "format_chaos_dossier_json", "format_chaos_suite_json", "format_chaos_suite_text",
            "VerifyChaos", "VerifyChaosOptions", "ChaosDossierDetected",
            "parse_verify_chaos_args", "cmd_verify_chaos", "verify_chaos", "shadow_board",
            "LaneMountBoard", "ConfinedAuthToken", "MemoryTelemetrySink",
            "PureShadowServeConfig", "PureShadowServeOutcome", "PureShadowGatewayHandler",
            "PureShadowHandlerConfig", "serve_pure_shadow_loopback",
            "DEFAULT_PURE_SHADOW_BIND_ADDR", "MAX_PURE_SHADOW_CONCURRENT_CONNECTIONS",
            "PURE_SHADOW_HEALTH_PATH", "PURE_SHADOW_STATE_PATH", "PURE_SHADOW_STEP_PATH",
            "PURE_SHADOW_TELEMETRY_NDJSON_PATH", "PURE_SHADOW_TELEMETRY_SSE_PATH",
            "PublicMemoryPyramid", "ConfinedMemoryPyramid", "ConfinedMemoryNode",
            "MemoryPyramidError", "MemoryNodeHeader", "MemoryRecordKind", "MemoryNodeDigest",
            "MemoryContextSlot", "ShadowMemorySession", "ConfinedMemoryZone",
            "MemoryReleaseDepth", "PublicMemoryRefRing", "LMM2_MAGIC", "LMR2_MAGIC",
            "Lmm2Header", "Lmr2Header", "LoopbackInferencePermit", "LoopbackErasePermit",
            "ConfinedBearerToken", "MAX_BEARER_TOKEN_BYTES", "DataEncryptionKey",
            "UpwardInterpreter", "ArbiterSession", "VRAM_NOMINAL_FREE_MIB",
            "VRAM_CRITICAL_FREE_MIB", "derive_vram_headroom_q7", "host_vram_used_mib",
            "host_vram_total_mib",
            "CryptoEnvelopeHeader", "CryptoEnvelopeKind", "CryptoEnvelopePolicy",
            "ValidatedCryptoEnvelope", "CryptoEnvelopeOutcome", "CRYPTO_ENVELOPE_HEADER_BYTES",
            "CRYPTO_ENVELOPE_VERSION_V1", "BLAKE3_ENVELOPE_BYTES", "encode_hash_envelope",
            "encode_signature_envelope", "classify_crypto_envelope", "MalformedEnvelope",
            "LMSL_MAX_ENVELOPE_BYTES", "LMSR_MAX_ENVELOPE_BYTES",
            "GPU_VRAM_DELTA_BYTES", "gpu_vram_delta_bytes", "vram_bound", "vram_load_q15",
        },
        doc_tombstones: words! {
            "verify_chaos", "shadow_board", "verify_chaos_controls",
            "shadow_composite_and_pure_shadow_e2e", "--chaos", "--pure-shadow",
            "PureShadowGatewayHandler", "PureShadowServeConfig", "serve_pure_shadow_loopback",
            "LaneMountBoard", "ConfinedAuthToken", "MemoryTelemetrySink",
            "ExpectedLoopbackHost::ipv4_localhost", "CHAOS_OK", "CHAOS_FAIL", "verify_chaos.rs",
            "LMM2", "LMR2", "LMNK-V2", "PublicMemoryPyramid", "ConfinedMemoryPyramid",
            "ShadowMemorySession", "memory_pyramid.rs", "aead_envelope.rs",
            "ConfinedBearerToken", "CryptoEnvelopeHeader", "seal/envelope.rs",
        },
        replacement: concat!(
            "apps/liminika/kit/src/shadow/{control,telemetry,verify}, ",
            "apps/liminika/cli/src/verify_conformance.rs (--conformance), ",
            "ProbeOp/VerifyFailureReport/LaneMountTable/ShadowGatewayHandler/ShadowServeConfig/",
            "serve_shadow_loopback/ConfinedOutboundBearerToken/ConfinedInboundBearerToken/",
            "MemoryNdjsonTelemetrySink/ExpectedLoopbackHost::ipv4_loopback, ",
            "retained_store/confined_retained_store/retained_seal/aead_seal/retained_trace/",
            "retained_session, LMSL/LMSR/LMSN, LMNK-V1-*, ",
            "LoopbackPrimaryPermit/LoopbackCleanupPermit, SealDek"
        ),
        rationale: concat!(
            "Unified Shadow into three symmetric modes (control/telemetry/verify) and replaced ",
            "metaphorical or duplicated identifiers without retaining compatibility aliases; ",
            "auto-pruned at v1.0.0."
        ),
        guarding_anchor: "xtask:excisions + xtask:purity + apps/liminika/kit/tests/verify_conformance_controls.rs",
        reconstruction_trigger: "None; colorless one-concept-one-word naming is mandatory.",
    },
];
