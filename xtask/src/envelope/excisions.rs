// name: xtask/src/envelope/excisions.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Declarative Two-Tier Topological Excision Ledger (`EXCISIONS`) driving:
//! 1. The 5-Clause Tombstone Gate (`Permanent <= 8`, `Migration { prune_at }`, Overdue Migration
//!    Fail under `EA-05`, No-Ghost-Path Guard, and Positive-Control Canaries),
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
    /// Removed from a lower layer and consolidated at a higher layer.
    Elevated,
    /// Reclaimed from a wire POD and returned to zero-enforced `reserved` bytes or bits.
    ReturnedToReserved,
    /// Structurally renamed or flattened to match its single concrete responsibility.
    Renamed,
}

impl ExcisionDisposition {
    /// Human-readable label for Markdown maps and CLI output.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Deleted => "Deleted",
            Self::Elevated => "Elevated",
            Self::ReturnedToReserved => "Returned to Reserved",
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
            "CONTAINER_SIGNATURE + Container v3 with section_table_crc32 and 100% 1-bit flip ",
            "rejection"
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
        locus: "Lv.3 / liminika-runtime / DomainWholeView Single Observation Gateway",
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
            "DomainWholeView<'a> (TelemetryScope-enforced), DomainWholeView::render_live_mermaid, ",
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
        locus: "Runtime / Adapters / Apps / Two-Zone Secret Confinement & .lmnkl v3 Binding",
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
            "PublicTurnResult / ConfinedTurnResult, nominal_bypass, render_domain_map_mermaid_scoped, ",
            "decode_lmnkl_for_space / load_state_file_for_space (SpaceStateMeta v3 + ",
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
        guarding_anchor: "xtask:excisions + xtask:purity + xtask:doc_tone",
        reconstruction_trigger: "None; colorless one-concept-one-word vocabulary is permanently enforced.",
    },
    // =========================================================================
    // Time-Bounded Migration Guards: v0.9.0 Rename / Wire Debt (prune_at v0.11.0)
    // =========================================================================
    ExcisionRecord {
        id: "EXC-01",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "Lv.0 / liminika-liminal / PortObservation@6..8",
        offset_or_scope: "bytes 6..8 (2 B), EpochLow16 type",
        excised_in: "v0.9.0 (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::ReturnedToReserved,
        path_tombstones: &[],
        ident_tombstones: &["EpochLow16", "source_epoch_low16"],
        doc_tombstones: &["EpochLow16", "source_epoch_low16"],
        replacement: "PortObservation::reserved (u16, strictly zero-enforced); age_epochs (u8)",
        rationale: concat!(
            "source_epoch_low16 was write-only across the entire workspace while age_epochs ",
            "already carried saturating relative step age."
        ),
        guarding_anchor: "xtask:wire_audit + substrate/interpretation/ffi/tests/ffi_error_matrix.rs",
        reconstruction_trigger: concat!(
            "Concrete cross-space causality protocol requiring 16-bit absolute source epoch ",
            "disambiguation beyond saturating age_epochs."
        ),
    },
    ExcisionRecord {
        id: "EXC-02",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "Lv.0 / liminika-liminal / ScopeFrame@6..8",
        offset_or_scope: "bytes 6..8 (2 B), scope_flags bit 0",
        excised_in: "v0.9.0 (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::ReturnedToReserved,
        path_tombstones: &[],
        ident_tombstones: &["SCOPE_FLAG_STRICT_READ_WRITE", "SCOPE_KNOWN_FLAGS"],
        doc_tombstones: &["SCOPE_FLAG_STRICT_READ_WRITE", "SCOPE_KNOWN_FLAGS"],
        replacement: "ScopeFrame::reserved (u16, strictly zero-enforced)",
        rationale: concat!(
            "SCOPE_FLAG_STRICT_READ_WRITE had zero production readers because read/write ",
            "confinement is enforced unconditionally."
        ),
        guarding_anchor: "xtask:wire_audit + substrate/abstraction/liminal/src/scope.rs",
        reconstruction_trigger: "Verified kernel-level scope mode requiring an explicit per-step wire flag bit.",
    },
    ExcisionRecord {
        id: "EXC-03",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "Lv.0 / liminika-liminal / BoundaryPulse@50..52 & flags",
        offset_or_scope: "bytes 50..52 (2 B), pulse_flags[12], obs_flags[6] rename",
        excised_in: "v0.9.0 (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::Elevated,
        path_tombstones: &[],
        ident_tombstones: &[
            "ensemble_k",
            "ensemble_spread_q7",
            "PULSE_FLAG_ENSEMBLE_SPLIT",
            "PORT_OBS_FLAG_ENSEMBLE_SPLIT",
            "LMNK_PULSE_FLAG_ENSEMBLE_SPLIT",
            "LMNK_PORT_OBS_FLAG_ENSEMBLE_SPLIT",
        ],
        doc_tombstones: &[
            "ensemble_k",
            "ensemble_spread_q7",
            "PULSE_FLAG_ENSEMBLE_SPLIT",
            "PORT_OBS_FLAG_ENSEMBLE_SPLIT",
        ],
        replacement: concat!(
            "BoundaryPulse::reserved[16] (@48..64), PORT_OBS_FLAG_MACRO_SPLIT, and ",
            "liminika-runtime::macro_spread_q7"
        ),
        rationale: concat!(
            "Single-lane Lv.1 arbitration never emits multi-lane width or spread; macro ",
            "competition spread belongs exclusively in Lv.3 runtime telemetry."
        ),
        guarding_anchor: "xtask:wire_audit + substrate/abstraction/liminal/src/pulse.rs",
        reconstruction_trigger: "Proven Lv.1 requirement for concurrent multi-lane execution inside a single space.",
    },
    ExcisionRecord {
        id: "EXC-04",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "Lv.0 / liminika-liminal / PolicyTag[5]",
        offset_or_scope: "PolicyTag bit 5 (0x20)",
        excised_in: "v0.9.0 (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::ReturnedToReserved,
        path_tombstones: &[],
        ident_tombstones: &[
            "POLICY_TAG_SANDBOX_ISOLATED",
            "LMNK_POLICY_TAG_SANDBOX_ISOLATED",
        ],
        doc_tombstones: &[
            "POLICY_TAG_SANDBOX_ISOLATED",
            "LMNK_POLICY_TAG_SANDBOX_ISOLATED",
        ],
        replacement: "Reserved PolicyTag bit 5; confinement uses POLICY_TAG_LOCAL_ONLY",
        rationale: concat!(
            "POLICY_TAG_SANDBOX_ISOLATED had zero kernel or runtime enforcement semantics ",
            "distinct from POLICY_TAG_LOCAL_ONLY and RESTRICT_NO_EGRESS."
        ),
        guarding_anchor: "xtask:wire_audit + xtask:c_header_parity",
        reconstruction_trigger: "Distinct kernel-enforced isolation semantics orthogonal to LOCAL_ONLY and NO_EGRESS.",
    },
    ExcisionRecord {
        id: "EXC-05",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "Lv.1 / liminika-kernel / ResourceBound@5..6",
        offset_or_scope: "byte 5 (1 B)",
        excised_in: "v0.9.0 (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::ReturnedToReserved,
        path_tombstones: &[],
        ident_tombstones: &["breach_streak"],
        doc_tombstones: &["breach_streak"],
        replacement: "ResourceBound::reserved[3] (@5..8, strictly zero-enforced)",
        rationale: concat!(
            "breach_streak was incremented on ceiling events but never consumed by any kernel, ",
            "runtime, broker, or adapter decision path."
        ),
        guarding_anchor: "xtask:wire_audit + substrate/abstraction/kernel/src/bound.rs",
        reconstruction_trigger: concat!(
            "Verified broker or kernel hysteresis law that consumes consecutive ceiling duration ",
            "directly from ResourceBound."
        ),
    },
    ExcisionRecord {
        id: "EXC-06",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "Lv.1 / liminika-kernel / KernelState@16..18",
        offset_or_scope: "bytes 16..18 (2 B)",
        excised_in: "v0.9.0 (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::ReturnedToReserved,
        path_tombstones: &[],
        ident_tombstones: &["prev_active_mask"],
        doc_tombstones: &["prev_active_mask"],
        replacement: "KernelState::reserved[4] (@16..20, strictly zero-enforced)",
        rationale: concat!(
            "prev_active_mask was written at step end and never read in nominal, dynamic, or ",
            "runtime paths."
        ),
        guarding_anchor: "xtask:wire_audit + substrate/abstraction/kernel/src/step.rs",
        reconstruction_trigger: "Stateful port-delta transition rule in Lv.1 requiring prior-step active port mask.",
    },
    ExcisionRecord {
        id: "EXC-07",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "Lv.1 / liminika-kernel / StepBudget@2..4",
        offset_or_scope: "bytes 2..4 (2 B), exhaustion bit",
        excised_in: "v0.9.0 (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::ReturnedToReserved,
        path_tombstones: &[],
        ident_tombstones: &["BUDGET_FLAG_EXHAUSTED", "BUDGET_KNOWN_FLAGS"],
        doc_tombstones: &["BUDGET_FLAG_EXHAUSTED", "StepBudget::status_flags"],
        replacement: "StepBudget::is_exhausted() derived directly from remaining == 0",
        rationale: "BUDGET_FLAG_EXHAUSTED duplicated remaining == 0 as redundant mutable state.",
        guarding_anchor: "xtask:wire_audit + substrate/abstraction/kernel/src/bound.rs",
        reconstruction_trigger: "Explicit distinction between zero-remaining budget and an aborted step cause.",
    },
    ExcisionRecord {
        id: "EXC-08",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "Lv.1 / liminika-kernel / SpaceTopology roles & flags",
        offset_or_scope: "PORT_ROLE bits 6..7, TOPOLOGY_FLAG bit 2, LANE_FLAG bit 2",
        excised_in: "v0.9.0 (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::ReturnedToReserved,
        path_tombstones: &[],
        ident_tombstones: &[
            "PORT_ROLE_HYPOTHESIS",
            "PORT_ROLE_READ_ONLY",
            "TOPOLOGY_FLAG_ALLOW_ZOOM",
            "LANE_FLAG_SPECULATIVE",
            "LMNK_PORT_ROLE_HYPOTHESIS",
            "LMNK_PORT_ROLE_READ_ONLY",
            "LMNK_TOPOLOGY_FLAG_ALLOW_ZOOM",
            "LMNK_LANE_FLAG_SPECULATIVE",
        ],
        doc_tombstones: &[
            "PORT_ROLE_HYPOTHESIS",
            "PORT_ROLE_READ_ONLY",
            "TOPOLOGY_FLAG_ALLOW_ZOOM",
            "LANE_FLAG_SPECULATIVE",
        ],
        replacement: "Reserved bit positions validated as zero by SpaceTopology::validate()",
        rationale: concat!(
            "Four unimplemented flag/role bits existed in spec and wire headers with zero ",
            "production behavior."
        ),
        guarding_anchor: "xtask:wire_audit + xtask:c_header_parity",
        reconstruction_trigger: "Concrete Lv.1/Lv.3 feature requiring a dedicated topology, port-role, or lane bit.",
    },
    ExcisionRecord {
        id: "EXC-10",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "Lv.1 / liminika-kernel / lane_select.rs",
        offset_or_scope: "ensemble.rs -> lane_select.rs (k <= 1)",
        excised_in: "v0.9.0 (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::Renamed,
        path_tombstones: &["substrate/abstraction/kernel/src/ensemble.rs"],
        ident_tombstones: &[
            "EnsembleSelection",
            "MAX_ENSEMBLE_K",
            "union_vetoed",
            "scale_width",
            "max_k",
        ],
        doc_tombstones: &[
            "multi-lane ensemble",
            "contracted ensemble width",
            "empty_ensemble_",
            "EnsembleSelection",
            "max_k:",
        ],
        replacement: "substrate/abstraction/kernel/src/lane_select.rs (LaneSelection, single best lane k <= 1)",
        rationale: concat!(
            "Multi-lane ensemble synthesis (k >= 2) caused zero-vector dilution and spurious ",
            "divergence flags; single-lane selection retains egress/local route separation."
        ),
        guarding_anchor: "xtask:excisions + substrate/abstraction/kernel/src/lane_select.rs",
        reconstruction_trigger: concat!(
            "Demonstrated multi-lane blending requirement proven superior to Lv.3 macro ",
            "arbitration."
        ),
    },
    ExcisionRecord {
        id: "EXC-11",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "Lv.2 / liminika-core / vector_scale.rs & FFI compose",
        offset_or_scope: "compose/ & ffi/src/compose.rs",
        excised_in: "v0.9.0 (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::Deleted,
        path_tombstones: &[
            "substrate/abstraction/core/src/compose",
            "substrate/interpretation/ffi/src/compose.rs",
        ],
        ident_tombstones: &[
            "compose_signed_slots_16x64",
            "ComposeRequest",
            "LmnkComposeSlotsParams",
            "lmnk_compose_slots",
            "lmnk_compose_slots_params_t",
            "lmnk_composed_vector64_t",
        ],
        doc_tombstones: &[
            "16x64 signed vector",
            "compose_signed_slots_16x64",
            "lmnk_compose_slots",
            "LmnkComposeSlotsParams",
        ],
        replacement: "substrate/abstraction/core/src/vector_scale.rs (scale_vector_64_q7, scale_authorized)",
        rationale: concat!(
            "16x64 multi-slot weighted blending was dead once Lv.1 purified to single-lane ",
            "selection; single-vector Q0.7 scaling runs in ~10 ns while preserving INV-08 ",
            "Clearance<Action> typing."
        ),
        guarding_anchor: "xtask:excisions + substrate/abstraction/core/src/vector_scale.rs",
        reconstruction_trigger: "Concrete multi-vector weighted kernel consumer verified outside adapters/projection.",
    },
    ExcisionRecord {
        id: "EXC-16",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "Lv.0..=Lv.3 / Container v3 core section IDs 4 & 5",
        offset_or_scope: "Core section IDs 4 and 5 (returned to reserved)",
        excised_in: "v0.9.0 (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::ReturnedToReserved,
        path_tombstones: &[],
        ident_tombstones: &[
            "SECTION_KIND_TOPOLOGY",
            "SECTION_KIND_VECTOR_BANK",
            "LMNK_SECTION_TOPOLOGY",
            "LMNK_SECTION_VECTOR_BANK",
        ],
        doc_tombstones: &[
            "SECTION_KIND_TOPOLOGY",
            "SECTION_KIND_VECTOR_BANK",
            "LMNK_SECTION_TOPOLOGY",
            "LMNK_SECTION_VECTOR_BANK",
        ],
        replacement: "Reserved core section IDs 4 and 5 (rejected fail-closed by is_valid_section_kind)",
        rationale: concat!(
            "Neither SECTION_KIND_TOPOLOGY nor SECTION_KIND_VECTOR_BANK had a production encoder ",
            "or decoder in Container v3; reserving IDs 4 and 5 prevents dead wire identifiers."
        ),
        guarding_anchor: "substrate/abstraction/core/src/container.rs + xtask:c_header_parity",
        reconstruction_trigger: "Production core codec requiring a dedicated binary topology or vector bank section.",
    },
    ExcisionRecord {
        id: "EXC-17",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "Lv.0 / liminika-liminal / PolicyTag[4] & Restrict[3]",
        offset_or_scope: "PolicyTag bit 4 (0x10), Restrict bit 3 (0x08), .lmnk restrict = immutable",
        excised_in: "v0.9.0 (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::ReturnedToReserved,
        path_tombstones: &[],
        ident_tombstones: &[
            "POLICY_TAG_APPROVAL_GATE",
            "RESTRICT_IMMUTABLE",
            "LMNK_POLICY_TAG_APPROVAL_GATE",
            "LMNK_RESTRICT_IMMUTABLE",
        ],
        doc_tombstones: &[
            "POLICY_TAG_APPROVAL_GATE",
            "RESTRICT_IMMUTABLE",
            "LMNK_POLICY_TAG_APPROVAL_GATE",
            "LMNK_RESTRICT_IMMUTABLE",
            "SpecRestrict::Immutable",
            "restrict = immutable",
        ],
        replacement: concat!(
            "POLICY_TAG_KNOWN_MASK (0xCF) and RESTRICT_KNOWN_MASK (0x17) enforcing bits as zero; ",
            "CONTAINER_FLAG_IMMUTABLE remains active for sealed .lmnkp assets"
        ),
        rationale: concat!(
            "Both bits had zero runtime readers and required allowlist exemptions in ",
            "CALLER_OR_SPEC_ONLY_FLAGS; excising them achieves zero unwired flag exceptions."
        ),
        guarding_anchor: "xtask:wire_audit + substrate/abstraction/liminal/src/scope.rs",
        reconstruction_trigger: "Verified Lv.1 enforcement semantics distinct from PINNED_GUARD and RESTRICT_PINNED.",
    },
    ExcisionRecord {
        id: "EXC-18",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "Lv.0..=Lv.3 / seam -> junction structural rename",
        offset_or_scope: "seam.rs -> junction.rs, C-ABI & pulse flags",
        excised_in: "v0.9.0 (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::Renamed,
        path_tombstones: &["substrate/abstraction/kernel/src/seam.rs"],
        ident_tombstones: &[
            "SeamLink",
            "SeamMode",
            "SeamPolicy",
            "SeamMatchInfo",
            "SeamResolution",
            "SeamStepContext",
            "resolve_seams",
            "resolve_seams_in_step",
            "MAX_SEAMS",
            "MAX_AUX_SEAMS",
            "SEAM_POLARITY_EMPTY",
            "SEAM_POLARITY_ACTUAL",
            "SEAM_POLARITY_PREDICTED",
            "SEAM_MATCH_FLAG_TIMELESS_LEFT",
            "SEAM_MATCH_FLAG_TIMELESS_RIGHT",
            "SEAM_MATCH_KNOWN_FLAGS",
            "PULSE_FLAG_SEAM_ACTIVE",
            "PULSE_TRIGGER_SEAM_RESOLVED",
            "LMNK_PULSE_FLAG_SEAM_ACTIVE",
            "LMNK_PULSE_TRIGGER_SEAM_RESOLVED",
            "LMNK_SEAM_POLARITY_EMPTY",
            "LMNK_SEAM_POLARITY_ACTUAL",
            "LMNK_SEAM_POLARITY_PREDICTED",
            "LMNK_SEAM_MATCH_FLAG_TIMELESS_LEFT",
            "LMNK_SEAM_MATCH_FLAG_TIMELESS_RIGHT",
            "lmnk_seam_policy_t",
            "lmnk_seam_match_info_t",
            "seam_policy",
            "seam_link_count",
            "seam_vetoed_pairs",
        ],
        doc_tombstones: &[
            "seam.rs",
            "SeamLink",
            "SeamMode",
            "SeamPolicy",
            "SeamMatchInfo",
            "SeamResolution",
            "resolve_seams",
            "PULSE_FLAG_SEAM_ACTIVE",
            "PULSE_TRIGGER_SEAM_RESOLVED",
            "lmnk_seam_policy_t",
            "lmnk_seam_match_info_t",
            "seam_policy",
            "seam_link_count",
            "seam_vetoed_pairs",
            "liminika_kernel::seam",
        ],
        replacement: concat!(
            "substrate/abstraction/kernel/src/junction.rs (JunctionLink, JunctionPolicy, ",
            "JunctionResolution)"
        ),
        rationale: concat!(
            "Replaced domain-specific metaphor 'seam' with standard boundary-control term ",
            "'junction' across Lv.0..=Lv.3 and C-ABI."
        ),
        guarding_anchor: "xtask:excisions + xtask:wire_audit + xtask:c_header_parity",
        reconstruction_trigger: "None; junction is the canonical control-engineering vocabulary.",
    },
    ExcisionRecord {
        id: "EXC-19",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "Lv.0..=Lv.3 / contact projection, ChannelFace, Unclassified rename",
        offset_or_scope: "imprint.rs -> contact.rs, CutFace/Indivisible/Resident",
        excised_in: "v0.9.0 (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::Renamed,
        path_tombstones: &["substrate/abstraction/kernel/src/imprint.rs"],
        ident_tombstones: &[
            "Indivisible",
            "CutFace",
            "CutFaceRaw",
            "CutShape",
            "CutPool",
            "ImprintedCut",
            "UnmarkedResident",
            "unmarked_resident",
            "ResidentWindow",
            "stamp_contact_channels",
            "imprint_resident",
            "imprint_contacts_scoped",
            "IMPRINT_OBSERVED",
            "IMPRINT_INTERIOR",
            "IMPRINT_EXTERIOR",
            "IMPRINT_CONFLICT",
            "IMPRINT_DEFICIT",
            "IMPRINT_CONFIDENT",
            "IMPRINT_PRESSURE",
            "IMPRINT_FRESH",
            "IMPRINT_ROLE_ANCHOR",
            "IMPRINT_ROLE_TEMPORAL",
            "IMPRINT_ROLE_RESIDUAL",
            "IMPRINT_TAG_MATCH",
            "IMPRINT_SIGNATURE_BAND_MASK",
            "IMPRINT_BAND_BASE_SHIFT",
            "LMNK_IMPRINT_OBSERVED",
            "LMNK_IMPRINT_SIGNATURE_BAND_MASK",
            "lmnk_cut_shape_t",
            "lmnk_cut_face_raw_t",
        ],
        doc_tombstones: &[
            "imprint.rs",
            "Indivisible",
            "CutFace",
            "CutFaceRaw",
            "CutShape",
            "CutPool",
            "ImprintedCut",
            "UnmarkedResident",
            "ResidentWindow",
            "stamp_contact_channels",
            "imprint_resident",
            "IMPRINT_OBSERVED",
            "IMPRINT_SIGNATURE_BAND_MASK",
            "lmnk_cut_shape_t",
            "lmnk_cut_face_raw_t",
        ],
        replacement: concat!(
            "Unclassified::classify, substrate/abstraction/kernel/src/contact.rs ",
            "(UnclassifiedInput, PortWindow, project_contact_channels, CHANNEL_BIT_*)"
        ),
        rationale: concat!(
            "Replaced opaque terms (Indivisible, CutFace, Imprint, Resident) with direct ",
            "engineering terms while preserving protected Lacuna and ContactLens identifiers."
        ),
        guarding_anchor: "xtask:excisions + xtask:wire_audit + xtask:c_header_parity",
        reconstruction_trigger: "None; colorless engineering terms are canonical.",
    },
    ExcisionRecord {
        id: "EXC-20",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "Lv.0..=Lv.3 / BOUND_FLAG_WALL -> BOUND_FLAG_CEILING",
        offset_or_scope: "ResourceBound, BoundaryPulse, BoundSummary, Broker ceiling flags",
        excised_in: "v0.9.0 (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::Renamed,
        path_tombstones: &[],
        ident_tombstones: &[
            "BOUND_FLAG_WALL",
            "PULSE_FLAG_BOUND_WALL",
            "LMNK_BOUND_FLAG_WALL",
            "LMNK_PULSE_FLAG_BOUND_WALL",
            "is_wall_or_fault",
            "any_wall_or_fault",
            "has_wall_or_fault",
            "wall_or_fault",
            "BOUND_WALL",
        ],
        doc_tombstones: &[
            "BOUND_FLAG_WALL",
            "PULSE_FLAG_BOUND_WALL",
            "LMNK_BOUND_FLAG_WALL",
            "LMNK_PULSE_FLAG_BOUND_WALL",
            "is_wall_or_fault",
            "any_wall_or_fault",
            "has_wall_or_fault",
            "wall_or_fault",
            "BOUND_WALL",
        ],
        replacement: "BOUND_FLAG_CEILING, PULSE_FLAG_BOUND_CEILING, is_ceiling_or_fault, any_ceiling_or_fault",
        rationale: "Aligned ceiling-breach status flags and broker predicates with PhysicalBoundSpec::ceiling_q15.",
        guarding_anchor: "xtask:excisions + xtask:wire_audit + xtask:c_header_parity",
        reconstruction_trigger: "None; ceiling directly mirrors ceiling_q15.",
    },
    ExcisionRecord {
        id: "EXC-21",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "Lv.2 / liminika-core / vector_scale.rs & LLM steerer",
        offset_or_scope: "compose_authorized -> scale_authorized, ComposedVector64 -> ScaledVector64",
        excised_in: "v0.9.0 (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::Renamed,
        path_tombstones: &[],
        ident_tombstones: &[
            "compose_authorized",
            "compose_authorized_vector",
            "ComposedVector64",
            "POD_SIZE_COMPOSED_VECTOR64",
        ],
        doc_tombstones: &[
            "compose_authorized",
            "compose_authorized_vector",
            "ComposedVector64",
        ],
        replacement: "scale_authorized, scale_authorized_vector, ScaledVector64 (192 B, align 64)",
        rationale: concat!(
            "Post single-lane purification, vector_scale scales one adopted vector by headroom_q7 ",
            "rather than composing multiple lane vectors."
        ),
        guarding_anchor: "xtask:excisions + substrate/abstraction/core/src/vector_scale.rs",
        reconstruction_trigger: "None; scale_authorized accurately describes the single-vector operation.",
    },
    ExcisionRecord {
        id: "EXC-22",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "Lv.0..=Lv.3 / ResidualPolicy & KernelMode::Residual",
        offset_or_scope: "ResonancePolicy, KernelMode::Echo, LatentEcho, BridgedLink",
        excised_in: "v0.9.0 (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::Renamed,
        path_tombstones: &[],
        ident_tombstones: &[
            "ResonancePolicy",
            "LmnkResonancePolicy",
            "lmnk_resonance_policy_t",
            "POD_SIZE_RESONANCE_POLICY",
            "KERNEL_MODE_ECHO",
            "LMNK_KERNEL_MODE_ECHO",
            "PULSE_TRIGGER_RESIDUAL_ECHO",
            "LMNK_PULSE_TRIGGER_RESIDUAL_ECHO",
            "LatentEcho",
            "latent_echo_count",
            "match_latent_echo",
            "BridgedLink",
            "bridged_link_count",
            "match_bridged",
            "match_bridged_with_energy",
        ],
        doc_tombstones: &[
            "ResonancePolicy",
            "LmnkResonancePolicy",
            "lmnk_resonance_policy_t",
            "KernelMode::Echo",
            "KERNEL_MODE_ECHO",
            "PULSE_TRIGGER_RESIDUAL_ECHO",
            "LatentEcho",
            "latent_echo_count",
            "match_latent_echo",
            "BridgedLink",
            "bridged_link_count",
            "match_bridged",
            "resonance policy",
        ],
        replacement: "ResidualPolicy, KernelMode::Residual, PULSE_TRIGGER_RESIDUAL_EMITTED",
        rationale: concat!(
            "Replaced acoustic/poetic terms (ResonancePolicy, Echo, LatentEcho, BridgedLink) ",
            "with explicit state-machine terminology across kernel, core, FFI, and runtime."
        ),
        guarding_anchor: "xtask:excisions + xtask:wire_audit + xtask:c_header_parity",
        reconstruction_trigger: "None; colorless state-machine names are canonical.",
    },
    ExcisionRecord {
        id: "EXC-23",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "Lv.0..=Lv.3 / horizon_map.rs & RetentionVessel excision",
        offset_or_scope: "horizon_map.rs, HorizonMap, RetentionVessel, reaped_count, born_epoch",
        excised_in: "v0.9.0 (superseded by MIG-V10-REORG)",
        disposition: ExcisionDisposition::Deleted,
        path_tombstones: &["substrate/abstraction/core/src/horizon_map.rs"],
        ident_tombstones: &[
            "HorizonMap",
            "HorizonEntry",
            "HorizonMatch",
            "HorizonSlot",
            "HORIZON_MAP_CAPACITY",
            "LMNK_HORIZON_MAP_CAPACITY",
            "SECTION_KIND_HORIZON_MAP",
            "LMNK_SECTION_HORIZON_MAP",
            "LMNK_HORIZON_OP_INIT",
            "LMNK_HORIZON_OP_RETAIN",
            "LMNK_HORIZON_OP_PROBE",
            "LMNK_HORIZON_OP_DECAY",
            "LmnkHorizonSlot",
            "LmnkHorizonMap",
            "LmnkHorizonMapStepParams",
            "LmnkHorizonMapStepResult",
            "lmnk_horizon_slot_t",
            "lmnk_horizon_map_t",
            "lmnk_horizon_map_step_params_t",
            "lmnk_horizon_map_step_result_t",
            "lmnk_horizon_map_step",
            "size_horizon_map",
            "RetentionVessel",
            "reaped_count",
            "born_epoch",
            "HORIZON_RECORD_BYTES",
        ],
        doc_tombstones: &[
            "horizon_map.rs",
            "HorizonMap",
            "HorizonEntry",
            "HorizonMatch",
            "HorizonSlot",
            "HORIZON_MAP_CAPACITY",
            "SECTION_KIND_HORIZON_MAP",
            "lmnk_horizon_map_step",
            "lmnk_horizon_map_t",
            "lmnk_horizon_slot_t",
            "size_horizon_map",
            "RetentionVessel",
            "reaped_count",
            "born_epoch",
            "HORIZON_RECORD_BYTES",
            "horizon map",
        ],
        replacement: "None (HorizonMap and its PendingMap successor were fully excised in MIG-V10-REORG)",
        rationale: concat!(
            "Legacy speculative horizon retention bank was first renamed in v0.9.0 and then ",
            "completely excised alongside Polarity::Predicted in v0.10.0-dev."
        ),
        guarding_anchor: "xtask:excisions + xtask:wire_audit + xtask:c_header_parity",
        reconstruction_trigger: "None; speculative bank retention is superseded by v0.11 ShadowDelta.",
    },
    ExcisionRecord {
        id: "EXC-24",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "Lv.0..=Lv.3 & .lmnk / evaporate -> decay, allow_zoom -> allow_unfold, NOMINAL_RETURN",
        offset_or_scope: "EnergyTrace, TraceBank, C-ABI ops, .lmnk syntax, pulse/decision return flags",
        excised_in: "v0.9.0 (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::Renamed,
        path_tombstones: &[],
        ident_tombstones: &[
            "evaporate_all",
            "trace_slots_evaporate_all",
            "LMNK_TRACE_OP_EVAPORATE",
            "EvaporationUnitSec",
            "evaporation_unit_sec",
            "parent_evap_epochs",
            "evaporation_ticks_since",
            "apply_absence_evaporation",
            "allow_zoom",
            "PULSE_FLAG_CALM_RETURN",
            "LMNK_PULSE_FLAG_CALM_RETURN",
            "LMNK_DECISION_FLAG_EARLY_CALM_RETURN",
            "early_calm_return",
        ],
        doc_tombstones: &[
            "evaporate_all",
            "LMNK_TRACE_OP_EVAPORATE",
            "EvaporationUnitSec",
            "evaporation_unit_sec",
            "parent_evap_epochs",
            "apply_absence_evaporation",
            "allow_zoom",
            "PULSE_FLAG_CALM_RETURN",
            "LMNK_PULSE_FLAG_CALM_RETURN",
            "LMNK_DECISION_FLAG_EARLY_CALM_RETURN",
            "early_calm_return",
            "absence evaporation",
            "no_evap",
        ],
        replacement: concat!(
            "decay / decay_all / LMNK_TRACE_OP_DECAY / DecayUnitSec / decay_unit_sec / ",
            "parent_decay_epochs / allow_unfold / PULSE_FLAG_NOMINAL_RETURN / early_nominal_return"
        ),
        rationale: concat!(
            "Unified thermal/visual metaphors (evaporate, allow_zoom, calm_return) under direct ",
            "discrete decay, subspace unfolding, and nominal-return control terms."
        ),
        guarding_anchor: "xtask:excisions + xtask:c_header_parity + substrate/interpretation/spec",
        reconstruction_trigger: "None; decay, allow_unfold, and nominal_return are canonical.",
    },
    ExcisionRecord {
        id: "EXC-26",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "Lv.3 / liminika-runtime / SpaceEpochHeader, cross-observer & band-match naming",
        offset_or_scope: "observer_index.rs, whole_view.rs, pager.rs, runtime.rs",
        excised_in: "v0.9.0 (Runtime Vocab Hygiene)",
        disposition: ExcisionDisposition::Renamed,
        path_tombstones: &[],
        ident_tombstones: &[
            "SpaceWorldlineHeader",
            "space_worldline",
            "restore_worldline_header",
            "is_cold_birth",
            "RESONANCE_MIN_BANDS",
            "horizontal_resonance_gap",
            "has_cross_observer_resonance",
            "macro_ensemble_spread_q7",
            "horizon_matches",
        ],
        doc_tombstones: &[
            "SpaceWorldlineHeader",
            "space_worldline",
            "restore_worldline_header",
            "is_cold_birth",
            "RESONANCE_MIN_BANDS",
            "horizontal_resonance_gap",
            "has_cross_observer_resonance",
            "macro_ensemble_spread_q7",
            "horizon_matches",
            "dormant resonance",
            "worldline clock",
            "cold-birth",
        ],
        replacement: concat!(
            "SpaceEpochHeader, space_epoch_header, restore_epoch_header, is_unstepped, ",
            "MIN_SIG_BAND_MATCHES, cross_observer_epoch_gap, has_cross_observer_overlap, ",
            "macro_spread_q7"
        ),
        rationale: concat!(
            "Unified remaining Lv.3 runtime metaphors (worldline, cold_birth, resonance, ",
            "ensemble, horizon) under colorless epoch-header and signal-matching engineering names."
        ),
        guarding_anchor: "xtask:excisions + substrate/interpretation/runtime/tests/resource_budget_checks.rs",
        reconstruction_trigger: "None; colorless runtime engineering names are canonical.",
    },
    ExcisionRecord {
        id: "EXC-27",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "Lv.3 / liminika-runtime / ResourceBroker suspend & nominal vocabulary",
        offset_or_scope: "substrate/interpretation/runtime/src/broker.rs & BrokerDomain trait",
        excised_in: "v0.9.0 (Runtime Vocab Hygiene)",
        disposition: ExcisionDisposition::Renamed,
        path_tombstones: &[],
        ident_tombstones: &[
            "PutDomainToSleep",
            "MustSleep",
            "sleep_domain",
            "is_sleeping",
            "sleep_hold",
            "UnfocusedMustSleep",
            "UnfocusedSleepHold",
            "CalmRestore",
            "calm_hold",
        ],
        doc_tombstones: &[
            "PutDomainToSleep",
            "MustSleep",
            "sleep_domain",
            "is_sleeping",
            "sleep_hold",
            "UnfocusedMustSleep",
            "UnfocusedSleepHold",
            "CalmRestore",
            "calm_hold",
            "dormant sleep",
        ],
        replacement: concat!(
            "SuspendDomain, MustSuspend, suspend_domain, is_suspended, suspend_hold, ",
            "UnfocusedMustSuspend, UnfocusedSuspendHold, NominalRestore, nominal_hold"
        ),
        rationale: concat!(
            "Distinguished broker domain suspension from OS wall-clock sleep and unified ",
            "recovery counters with NominalBaseline / NOMINAL_RETURN terminology."
        ),
        guarding_anchor: "xtask:excisions + substrate/interpretation/runtime/src/broker.rs",
        reconstruction_trigger: "None; suspend and nominal_hold are canonical.",
    },
    ExcisionRecord {
        id: "EXC-29",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "Adapter / liminika-llm / scaled vector RoPE helpers & nominal pass lane",
        offset_or_scope: "adapters/llm/src/math/rope.rs & kernel_adapter.rs",
        excised_in: "v0.9.0 (Adapter Vocab Hygiene)",
        disposition: ExcisionDisposition::Renamed,
        path_tombstones: &[],
        ident_tombstones: &[
            "composed_vector_phase_deltas_rad",
            "apply_composed_vector_rope_steering",
            "LANE_CALM_PASS",
        ],
        doc_tombstones: &[
            "composed_vector_phase_deltas_rad",
            "apply_composed_vector_rope_steering",
            "LANE_CALM_PASS",
        ],
        replacement: "scaled_vector_phase_deltas_rad, apply_scaled_vector_rope_steering, LANE_NOMINAL_PASS",
        rationale: concat!(
            "Aligned RoPE phase conversion helpers with Lv.2 ScaledVector64 and unified ",
            "the bypass lane constant with nominal-return vocabulary."
        ),
        guarding_anchor: "xtask:excisions + adapters/llm/src/math/rope.rs",
        reconstruction_trigger: "None; scaled_vector_* and LANE_NOMINAL_PASS match single-vector scaling.",
    },
    ExcisionRecord {
        id: "EXC-30",
        tier: ExcisionTier::Migration {
            prune_at: (0, 11, 0),
        },
        locus: "App / liminika-llama & adapters/llm / stream_arbiter vocabulary",
        offset_or_scope: "apps/liminika/llama/src/stream_arbiter.rs, tests/stream_arbiter_pipeline.rs",
        excised_in: "v0.9.0 (Closed-Loop Stream Arbiter)",
        disposition: ExcisionDisposition::Renamed,
        path_tombstones: &[
            "apps/liminika/llama/src/gray_box.rs",
            "apps/liminika/llama/tests/gray_box_pipeline.rs",
        ],
        ident_tombstones: &[
            "gray_box",
            "GrayBoxPipeline",
            "GrayBoxAction",
            "GrayBoxConfig",
            "GrayBoxSession",
            "GrayBoxStepOutput",
            "MAX_GRAY_BOX_REWINDS",
            "default_gray_box_topology",
            "default_gray_box_policy",
            "run_public_gray_box_turn",
            "GrayBoxEarlyAbort",
            "GrayBoxRepackTriggered",
            "GrayBoxRewindBudgetExhausted",
        ],
        doc_tombstones: &[
            "gray_box",
            "GrayBoxPipeline",
            "GrayBoxAction",
            "GrayBoxConfig",
            "GrayBoxSession",
            "MAX_GRAY_BOX_REWINDS",
            "run_public_gray_box_turn",
            "Gray-Box",
            "gray-box",
        ],
        replacement: concat!(
            "stream_arbiter, StreamArbiter, ArbiterAction, ArbiterConfig, ArbiterSession, ",
            "ArbiterStepOutput, MAX_ARBITER_REWINDS, default_stream_arbiter_topology, ",
            "default_stream_arbiter_policy, run_public_arbitrated_turn, ArbiterEarlyAbort, ",
            "ArbiterRepackTriggered, ArbiterRewindBudgetExhausted"
        ),
        rationale: concat!(
            "External inference engines remain weight-unmodified black boxes while LiminiKa runs ",
            "a 100% deterministic white-box closed-loop stream arbiter."
        ),
        guarding_anchor: "xtask:excisions + apps/liminika/llama/tests/stream_arbiter_pipeline.rs",
        reconstruction_trigger: "None; stream_arbiter and Arbiter* are canonical.",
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
        ident_tombstones: &[
            "TopologyAtlas",
            "AtlasBlueprint",
            "AtlasError",
            "liminika_host",
            "liminika_store",
            "liminika_bridge_llama",
            "PendingMap",
            "PendingSlot",
            "PendingEntry",
            "PendingMatch",
            "PENDING_MAP_CAPACITY",
            "SECTION_KIND_PENDING_MAP",
            "LMNK_SECTION_PENDING_MAP",
            "LMNK_PENDING_MAP_CAPACITY",
            "lmnk_pending_map_step",
            "lmnk_pending_slot_t",
            "lmnk_pending_map_t",
            "lmnk_pending_map_step_params_t",
            "lmnk_pending_map_step_result_t",
            "LmnkPendingMapStepParams",
            "LmnkPendingMapStepResult",
            "LMNK_PENDING_OP_INIT",
            "LMNK_PENDING_OP_RETAIN",
            "LMNK_PENDING_OP_PROBE",
            "LMNK_PENDING_OP_DECAY",
            "ProvisionalLink",
            "SyntheticPair",
            "provisional_link_count",
            "synthetic_pair_count",
            "confine_predicted",
            "synthesize_predicted",
            "LENS_FLAG_EXTERIOR_AS_PREDICTED",
            "LMNK_LENS_FLAG_EXTERIOR_AS_PREDICTED",
            "lmnk_channel_mask_spec_t",
            "lmnk_channel_face_raw_t",
            "lmnk_junction_match_info_t",
            "LMNK_JUNCTION_POLARITY_EMPTY",
            "LMNK_JUNCTION_POLARITY_ACTUAL",
            "LMNK_JUNCTION_POLARITY_PREDICTED",
            "HostMeta",
            "SECTION_HOST_META",
            "HOST_META_FLAG_LOCAL_ONLY",
            "HOST_META_FLAG_SECRET_TAINTED",
            "HOST_META_KNOWN_FLAGS",
            "encode_host_meta",
            "HostTelemetrySource",
            "HOST_BOUND_AXES",
            "HOST_TRACE_CAP",
            "HOST_PENDING_CAP",
            "default_host_bounds",
            "default_host_residual",
            "HostPhysicalSec",
            "is_host_physical_sec",
            "HostPhysicalClock",
            "from_host_scope",
            "LlmKernelBridge",
            "LlmBridgeConfig",
            "RuntimeBridgeError",
            "BridgeError",
            "CryptoPortError",
            "NetPortError",
            "PackageSignaturePort",
            "PlatformBridge",
        ],
        doc_tombstones: &[
            "TopologyAtlas",
            "AtlasBlueprint",
            "AtlasError",
            "liminika-host",
            "liminika-store",
            "liminika-bridge-llama",
            "PendingMap",
            "PendingSlot",
            "lmnk_pending_map_step",
            "SECTION_KIND_PENDING_MAP",
            "Polarity::Predicted",
            "HostMeta",
            "HostTelemetrySource",
            "HostPhysicalClock",
            "LlmKernelBridge",
            "RuntimeBridgeError",
            "BridgeError",
            "CryptoPortError",
            "NetPortError",
            "PackageSignaturePort",
            "platform_bridge",
            "host_bridge.rs",
            "bridge_llama_parser.rs",
        ],
        replacement: concat!(
            "Five-tier workspace (substrate/adapters/platform/apps/archive), TopologyGraph, ",
            "SpaceStateMeta, AxisTelemetrySource, MonotonicWallClock, LlmKernelAdapter, ",
            "LlmRuntimeError, LlamaClientError, CryptoError/NetError/SignatureVerifier, ",
            "platform_layer, and 3-section .lmnkl without PendingMap"
        ),
        rationale: concat!(
            "Consolidated all v0.10.0 structural reorganization, legacy host/bridge/store cleanup, ",
            "and full PendingMap / Polarity::Predicted excision into one milestone-scoped guard ",
            "auto-pruned at v1.0.0."
        ),
        guarding_anchor: "xtask:excisions + xtask:dag + xtask:tree_audit + xtask:envelope_axioms",
        reconstruction_trigger: "None; speculative delta tracking enters via v0.11 ShadowDelta.",
    },
];
