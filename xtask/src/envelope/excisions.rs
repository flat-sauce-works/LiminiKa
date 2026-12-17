// name: xtask/src/envelope/excisions.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Declarative Topological Excision Ledger (`EXCISIONS`) driving:
//! 1. The 3-layer Tombstone Gate (`path_tombstones`, `ident_tombstones`, `doc_tombstones`),
//! 2. The write-only `docs/maps/EXCISION_MAP.md` renderer (`--excision-map`), and
//! 3. The reverse-lookup CLI (`cargo xtask --why-locus <query>`).
//!
//! Pure `const` data only (`0` I/O, `0` internal dependencies). Public milestone strings never
//! contain internal workflow step labels.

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
    /// Stable short identifier (`EXC-xx`).
    pub id: &'static str,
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

/// Canonical Topological Excision Ledger ordered across `Lv.0..=Lv.3`, adapters, and bridges.
pub const EXCISIONS: &[ExcisionRecord] = &[
    ExcisionRecord {
        id: "EXC-01",
        locus: "Lv.0 / liminika-liminal / PortObservation@6..8",
        offset_or_scope: "bytes 6..8 (2 B), EpochLow16 type",
        excised_in: "v0.9.0-dev (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::ReturnedToReserved,
        path_tombstones: &[],
        ident_tombstones: &["EpochLow16", "source_epoch_low16"],
        doc_tombstones: &["EpochLow16", "source_epoch_low16"],
        replacement: "PortObservation::reserved (u16, strictly zero-enforced); age_epochs (u8)",
        rationale: concat!(
            "source_epoch_low16 was write-only across the entire workspace while age_epochs ",
            "already carried saturating relative step age."
        ),
        guarding_anchor: "xtask:wire_audit + crates/ffi/tests/ffi_error_matrix.rs",
        reconstruction_trigger: concat!(
            "Concrete cross-space causality protocol requiring 16-bit absolute source epoch ",
            "disambiguation beyond saturating age_epochs."
        ),
    },
    ExcisionRecord {
        id: "EXC-02",
        locus: "Lv.0 / liminika-liminal / ScopeFrame@6..8",
        offset_or_scope: "bytes 6..8 (2 B), scope_flags bit 0",
        excised_in: "v0.9.0-dev (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::ReturnedToReserved,
        path_tombstones: &[],
        ident_tombstones: &["SCOPE_FLAG_STRICT_READ_WRITE", "SCOPE_KNOWN_FLAGS"],
        doc_tombstones: &["SCOPE_FLAG_STRICT_READ_WRITE", "SCOPE_KNOWN_FLAGS"],
        replacement: "ScopeFrame::reserved (u16, strictly zero-enforced)",
        rationale: concat!(
            "SCOPE_FLAG_STRICT_READ_WRITE had zero production readers because read/write ",
            "confinement is enforced unconditionally."
        ),
        guarding_anchor: "xtask:wire_audit + crates/liminal/src/scope.rs",
        reconstruction_trigger: "Verified kernel-level scope mode requiring an explicit per-step wire flag bit.",
    },
    ExcisionRecord {
        id: "EXC-03",
        locus: "Lv.0 / liminika-liminal / BoundaryPulse@50..52 & flags",
        offset_or_scope: "bytes 50..52 (2 B), pulse_flags[12], obs_flags[6] rename",
        excised_in: "v0.9.0-dev (ABI 0x0000_0900)",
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
            "BoundaryPulse::reserved[14] (@50..64), PORT_OBS_FLAG_MACRO_SPLIT, and ",
            "crates/host::macro_spread_q7"
        ),
        rationale: concat!(
            "Single-lane Lv.1 arbitration never emits multi-lane width or spread; macro ",
            "competition spread belongs exclusively in Lv.3 host telemetry."
        ),
        guarding_anchor: "xtask:wire_audit + crates/liminal/src/pulse.rs",
        reconstruction_trigger: "Proven Lv.1 requirement for concurrent multi-lane execution inside a single space.",
    },
    ExcisionRecord {
        id: "EXC-04",
        locus: "Lv.0 / liminika-liminal / PolicyTag[5]",
        offset_or_scope: "PolicyTag bit 5 (0x20)",
        excised_in: "v0.9.0-dev (ABI 0x0000_0900)",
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
            "POLICY_TAG_SANDBOX_ISOLATED had zero kernel or host enforcement semantics distinct ",
            "from POLICY_TAG_LOCAL_ONLY and RESTRICT_NO_EGRESS."
        ),
        guarding_anchor: "xtask:wire_audit + xtask:c_header_parity",
        reconstruction_trigger: "Distinct kernel-enforced isolation semantics orthogonal to LOCAL_ONLY and NO_EGRESS.",
    },
    ExcisionRecord {
        id: "EXC-05",
        locus: "Lv.1 / liminika-kernel / ResourceBound@5..6",
        offset_or_scope: "byte 5 (1 B)",
        excised_in: "v0.9.0-dev (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::ReturnedToReserved,
        path_tombstones: &[],
        ident_tombstones: &["breach_streak"],
        doc_tombstones: &["breach_streak"],
        replacement: "ResourceBound::reserved[3] (@5..8, strictly zero-enforced)",
        rationale: concat!(
            "breach_streak was incremented on wall events but never consumed by any kernel, ",
            "host, broker, or adapter decision path."
        ),
        guarding_anchor: "xtask:wire_audit + crates/kernel/src/bound.rs",
        reconstruction_trigger: concat!(
            "Verified broker or kernel hysteresis law that consumes consecutive wall duration ",
            "directly from ResourceBound."
        ),
    },
    ExcisionRecord {
        id: "EXC-06",
        locus: "Lv.1 / liminika-kernel / KernelState@16..18",
        offset_or_scope: "bytes 16..18 (2 B)",
        excised_in: "v0.9.0-dev (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::ReturnedToReserved,
        path_tombstones: &[],
        ident_tombstones: &["prev_active_mask"],
        doc_tombstones: &["prev_active_mask"],
        replacement: "KernelState::reserved[4] (@16..20, strictly zero-enforced)",
        rationale: concat!(
            "prev_active_mask was written at step end and never read in nominal, dynamic, or ",
            "host paths."
        ),
        guarding_anchor: "xtask:wire_audit + crates/kernel/src/step.rs",
        reconstruction_trigger: "Stateful port-delta transition rule in Lv.1 requiring prior-step active port mask.",
    },
    ExcisionRecord {
        id: "EXC-07",
        locus: "Lv.1 / liminika-kernel / StepBudget@2..4",
        offset_or_scope: "bytes 2..4 (2 B), exhaustion bit",
        excised_in: "v0.9.0-dev (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::ReturnedToReserved,
        path_tombstones: &[],
        ident_tombstones: &["BUDGET_FLAG_EXHAUSTED", "BUDGET_KNOWN_FLAGS"],
        doc_tombstones: &["BUDGET_FLAG_EXHAUSTED", "StepBudget::status_flags"],
        replacement: "StepBudget::is_exhausted() derived directly from remaining == 0",
        rationale: "BUDGET_FLAG_EXHAUSTED duplicated remaining == 0 as redundant mutable state.",
        guarding_anchor: "xtask:wire_audit + crates/kernel/src/bound.rs",
        reconstruction_trigger: "Explicit distinction between zero-remaining budget and an aborted step cause.",
    },
    ExcisionRecord {
        id: "EXC-08",
        locus: "Lv.1 / liminika-kernel / SpaceTopology roles & flags",
        offset_or_scope: "PORT_ROLE bits 6..7, TOPOLOGY_FLAG bit 2, LANE_FLAG bit 2",
        excised_in: "v0.9.0-dev (ABI 0x0000_0900)",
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
        id: "EXC-09",
        locus: "Lv.1 / liminika-kernel / ContactLens & JunctionResolution",
        offset_or_scope: "lens_flags[1], match_flags[2], JunctionResolution::links",
        excised_in: "v0.9.0-dev (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::Deleted,
        path_tombstones: &[],
        ident_tombstones: &[
            "LENS_FLAG_STAMP_RESIDUAL",
            "SEAM_MATCH_FLAG_CROSS_KIND",
            "LMNK_LENS_FLAG_STAMP_RESIDUAL",
            "LMNK_SEAM_MATCH_FLAG_CROSS_KIND",
        ],
        doc_tombstones: &["LENS_FLAG_STAMP_RESIDUAL", "SEAM_MATCH_FLAG_CROSS_KIND"],
        replacement: "Zeroed reserved bits; compact JunctionResolution summary without 512 B array",
        rationale: concat!(
            "Unused lens/match flags and the 512 B JunctionResolution::links buffer bloated stack ",
            "returns while zero callers read individual link records beyond primary clearances."
        ),
        guarding_anchor: "xtask:wire_audit + crates/host/tests/resource_budget_checks.rs",
        reconstruction_trigger: concat!(
            "Verified consumer requiring full multi-link enumeration rather than top clearance ",
            "and summary counters."
        ),
    },
    ExcisionRecord {
        id: "EXC-10",
        locus: "Lv.1 / liminika-kernel / lane_select.rs",
        offset_or_scope: "crates/kernel/src/ensemble.rs -> lane_select.rs (k <= 1)",
        excised_in: "v0.9.0-dev (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::Renamed,
        path_tombstones: &["crates/kernel/src/ensemble.rs"],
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
        replacement: "crates/kernel/src/lane_select.rs (LaneSelection, single best lane k <= 1)",
        rationale: concat!(
            "Multi-lane ensemble synthesis (k >= 2) never fired intentionally in production and ",
            "caused zero-vector dilution and spurious divergence flags; single-lane selection ",
            "retains egress/local static route separation without blending."
        ),
        guarding_anchor: "xtask:excisions + crates/kernel/src/lane_select.rs",
        reconstruction_trigger: concat!(
            "Demonstrated multi-lane blending requirement proven superior to Lv.3 macro ",
            "arbitration."
        ),
    },
    ExcisionRecord {
        id: "EXC-11",
        locus: "Lv.2 / liminika-core / vector_scale.rs & FFI compose",
        offset_or_scope: "crates/core/src/compose/ & crates/ffi/src/compose.rs",
        excised_in: "v0.9.0-dev (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::Deleted,
        path_tombstones: &[
            "crates/core/src/compose",
            "crates/core/src/compose/mod.rs",
            "crates/core/src/compose/scalar.rs",
            "crates/ffi/src/compose.rs",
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
        replacement: "crates/core/src/vector_scale.rs (scale_vector_64_q7, scale_authorized)",
        rationale: concat!(
            "16x64 multi-slot weighted blending was dead once Lv.1 purified to single-lane ",
            "selection; single-vector Q0.7 scaling runs in ~10 ns while preserving INV-08 ",
            "Clearance<Action> typing."
        ),
        guarding_anchor: "xtask:excisions + crates/core/src/vector_scale.rs",
        reconstruction_trigger: "Concrete multi-vector weighted kernel consumer verified outside adapters/projection.",
    },
    ExcisionRecord {
        id: "EXC-12",
        locus: "Lv.2 / liminika-core / container.rs (v0.7 -> Container v3)",
        offset_or_scope: "Legacy 0x0000_0700 header & unverified table kind/flags",
        excised_in: "v0.9.0-dev (ABI 0x0000_0900)",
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
            "CONTAINER_SIGNATURE + CONTAINER_VERSION_V09 (0x0000_0900) with ",
            "section_table_crc32 and 100% 1-bit flip rejection"
        ),
        rationale: concat!(
            "Container v0.7 left SectionEntry::{kind,flags} outside header CRC32 coverage; ",
            "Container v3 seals the entire directory table under section_table_crc32."
        ),
        guarding_anchor: "crates/core/tests/container_fault_injection.rs",
        reconstruction_trigger: "None; legacy unauthenticated section-table framing must never be reintroduced.",
    },
    ExcisionRecord {
        id: "EXC-13",
        locus: "Lv.3 / liminika-ffi / C-ABI 0x0000_0900 surface",
        offset_or_scope: "Unreachable status code, decision ensemble fields, unused macros",
        excised_in: "v0.9.0-dev (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::Deleted,
        path_tombstones: &[],
        ident_tombstones: &[
            "LMNK_ERR_EGRESS_BLOCKED",
            "LMNK_DECISION_FLAG_UNION_VETOED",
            "lane_weights_q7",
            "target_k",
        ],
        doc_tombstones: &[
            "LMNK_ERR_EGRESS_BLOCKED",
            "LMNK_DECISION_FLAG_UNION_VETOED",
            "14 exports",
            "41 POD",
        ],
        replacement: "13 C-ABI exports, 37 zero-padding PODs, 24 B LmnkKernelStepDecision",
        rationale: concat!(
            "LMNK_ERR_EGRESS_BLOCKED was never returned by any export (egress confinement is ",
            "reported in BoundaryPulse and LmnkKernelStepDecision), and 12 config macros plus ",
            "ensemble decision fields were dead on the C-ABI boundary."
        ),
        guarding_anchor: "xtask:wire_audit + xtask:boundary_coverage + ffi/tests/test_c_abi_smoke.cpp",
        reconstruction_trigger: "New C-ABI export that legitimately fails closed with a dedicated status code.",
    },
    ExcisionRecord {
        id: "EXC-14",
        locus: "Lv.3 / liminika-host / DomainRuntime & PagedLlmRuntime gateways",
        offset_or_scope: "Direct inner-field observation bypass accessors",
        excised_in: "v0.9.0-dev (Host Single Gateway)",
        disposition: ExcisionDisposition::Deleted,
        path_tombstones: &[],
        ident_tombstones: &[
            "telemetry_index_mut",
            "observer_index_mut",
            "domain_map_mut",
        ],
        doc_tombstones: &["telemetry_index_mut", "observer_index_mut"],
        replacement: "DomainWholeView<'a> (TelemetryScope-enforced) and BrokerRecencyView<'a>",
        rationale: concat!(
            "Direct observation bypasses undermined TelemetryScope::PublicOnly non-interference ",
            "and caused Rust borrow-checker friction during broker arbitration."
        ),
        guarding_anchor: "crates/host/tests/whole_view_dst.rs (INV-09)",
        reconstruction_trigger: "None; all live runtime observation must traverse visibility-enforced read views.",
    },
    ExcisionRecord {
        id: "EXC-15",
        locus: "Lv.2 / liminika-core / AVX2 intrinsics & WorkloadMatrix",
        offset_or_scope: "crates/core/src/compose/avx2.rs & WorkloadMatrix",
        excised_in: "v0.7.0 (SWAR Core)",
        disposition: ExcisionDisposition::Deleted,
        path_tombstones: &["crates/core/src/compose/avx2.rs"],
        ident_tombstones: &["WorkloadMatrix"],
        doc_tombstones: &["WorkloadMatrix"],
        replacement: "Portable #![forbid(unsafe_code)] scalar/SWAR arithmetic in crates/core",
        rationale: concat!(
            "Hand-written AVX2 intrinsics broke #![forbid(unsafe_code)] and portable WASM/ARM ",
            "compilation while LLVM auto-vectorization matches scalar speed on 64-byte vectors."
        ),
        guarding_anchor: "xtask:unsafe_boundary + crates/core/src/vector_scale.rs",
        reconstruction_trigger: concat!(
            "Verified portable std::simd stabilization showing measurable bottleneck relief ",
            "without relaxing #![forbid(unsafe_code)]."
        ),
    },
    ExcisionRecord {
        id: "EXC-16",
        locus: "Lv.0..=Lv.3 / Container v3 core section IDs 4 & 5",
        offset_or_scope: "Core section IDs 4 and 5 (returned to reserved)",
        excised_in: "v0.9.0-dev (ABI 0x0000_0900)",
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
        guarding_anchor: "crates/core/src/container.rs + xtask:c_header_parity",
        reconstruction_trigger: "Production core codec requiring a dedicated binary topology or vector bank section.",
    },
    ExcisionRecord {
        id: "EXC-17",
        locus: "Lv.0 / liminika-liminal / PolicyTag[4] & Restrict[3]",
        offset_or_scope: "PolicyTag bit 4 (0x10), Restrict bit 3 (0x08), .lmnk restrict = immutable",
        excised_in: "v0.9.0-dev (ABI 0x0000_0900)",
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
        guarding_anchor: "xtask:wire_audit + crates/liminal/src/scope.rs",
        reconstruction_trigger: "Verified Lv.1 enforcement semantics distinct from PINNED_GUARD and RESTRICT_PINNED.",
    },
    ExcisionRecord {
        id: "EXC-18",
        locus: "Lv.0..=Lv.3 / seam -> junction structural rename",
        offset_or_scope: "crates/kernel/src/seam.rs -> junction.rs, C-ABI & pulse flags",
        excised_in: "v0.9.0-dev (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::Renamed,
        path_tombstones: &["crates/kernel/src/seam.rs"],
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
            "crates/kernel/src/junction.rs (JunctionLink, JunctionPolicy, JunctionMatchInfo, ",
            "JunctionResolution)"
        ),
        rationale: concat!(
            "Replaced domain-specific metaphor 'seam' with standard boundary-control term ",
            "'junction' across Lv.0..=Lv.3 and C-ABI 0x0000_0900."
        ),
        guarding_anchor: "xtask:excisions + xtask:wire_audit + xtask:c_header_parity",
        reconstruction_trigger: "None; junction is the canonical v0.9/v1.0 control-engineering vocabulary.",
    },
    ExcisionRecord {
        id: "EXC-19",
        locus: "Lv.0..=Lv.3 / contact projection, ChannelFace, Unclassified rename",
        offset_or_scope: "crates/kernel/src/imprint.rs -> contact.rs, CutFace/Indivisible/Resident",
        excised_in: "v0.9.0-dev (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::Renamed,
        path_tombstones: &["crates/kernel/src/imprint.rs"],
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
            "Unclassified::classify, crates/kernel/src/contact.rs (UnclassifiedInput, PortWindow, ",
            "project_contact_channels, CHANNEL_BIT_*), ChannelFace/ChannelMaskSpec/ChannelPool"
        ),
        rationale: concat!(
            "Replaced opaque terms (Indivisible, CutFace, Imprint, Resident) with direct ",
            "engineering terms while preserving protected Lacuna and ContactLens identifiers."
        ),
        guarding_anchor: "xtask:excisions + xtask:wire_audit + xtask:c_header_parity",
        reconstruction_trigger: "None; colorless engineering terms are canonical for v0.9/v1.0.",
    },
    ExcisionRecord {
        id: "EXC-20",
        locus: "Lv.0..=Lv.3 / BOUND_FLAG_WALL -> BOUND_FLAG_CEILING",
        offset_or_scope: "ResourceBound, BoundaryPulse, BoundSummary, Broker ceiling flags",
        excised_in: "v0.9.0-dev (ABI 0x0000_0900)",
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
        locus: "Lv.2 / liminika-core / vector_scale.rs & LLM steerer",
        offset_or_scope: "compose_authorized -> scale_authorized, ComposedVector64 -> ScaledVector64",
        excised_in: "v0.9.0-dev (ABI 0x0000_0900)",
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
        guarding_anchor: "xtask:excisions + crates/core/src/vector_scale.rs",
        reconstruction_trigger: "None; scale_authorized accurately describes the single-vector operation.",
    },
    ExcisionRecord {
        id: "EXC-22",
        locus: "Lv.0..=Lv.3 / ResidualPolicy, KernelMode::Residual, SyntheticPair, ProvisionalLink",
        offset_or_scope: "ResonancePolicy, KernelMode::Echo, LatentEcho, BridgedLink",
        excised_in: "v0.9.0-dev (ABI 0x0000_0900)",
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
        replacement: concat!(
            "ResidualPolicy, KernelMode::Residual, PULSE_TRIGGER_RESIDUAL_EMITTED, ",
            "SyntheticPair (synthetic_pair_count), ProvisionalLink (provisional_link_count)"
        ),
        rationale: concat!(
            "Replaced acoustic/poetic terms (ResonancePolicy, Echo, LatentEcho, BridgedLink) ",
            "with explicit state-machine terminology across kernel, core, FFI, and host."
        ),
        guarding_anchor: "xtask:excisions + xtask:wire_audit + xtask:c_header_parity",
        reconstruction_trigger: "None; colorless state-machine names are canonical for v0.9/v1.0.",
    },
    ExcisionRecord {
        id: "EXC-23",
        locus: "Lv.0..=Lv.3 / horizon_map.rs -> pending_map.rs & RetentionState",
        offset_or_scope: "crates/core/src/horizon_map.rs -> pending_map.rs, C-ABI & state_io",
        excised_in: "v0.9.0-dev (ABI 0x0000_0900)",
        disposition: ExcisionDisposition::Renamed,
        path_tombstones: &["crates/core/src/horizon_map.rs"],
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
        replacement: concat!(
            "crates/core/src/pending_map.rs (PendingMap, PendingEntry, PendingMatch, PendingSlot, ",
            "RetentionState, created_epoch, reclaimed_count, lmnk_pending_map_step)"
        ),
        rationale: concat!(
            "Replaced poetic retention/horizon terms with direct pending-state bank terminology ",
            "across Container v3, C-ABI 0x0000_0900, host, and store."
        ),
        guarding_anchor: "xtask:excisions + xtask:wire_audit + xtask:c_header_parity",
        reconstruction_trigger: "None; PendingMap and RetentionState are canonical for v0.9/v1.0.",
    },
    ExcisionRecord {
        id: "EXC-24",
        locus: "Lv.0..=Lv.3 & .lmnk / evaporate -> decay, allow_zoom -> allow_unfold, CALM_RETURN -> NOMINAL_RETURN",
        offset_or_scope: "EnergyTrace, TraceBank, C-ABI ops, .lmnk syntax, pulse/decision return flags",
        excised_in: "v0.9.0-dev (ABI 0x0000_0900)",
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
        guarding_anchor: "xtask:excisions + xtask:c_header_parity + crates/spec",
        reconstruction_trigger: "None; decay, allow_unfold, and nominal_return are canonical for v0.9/v1.0.",
    },
    ExcisionRecord {
        id: "EXC-25",
        locus: "Lv.3 / liminika-host / domain_map.rs::render_live_domain_map_mermaid",
        offset_or_scope: "Unscoped live Mermaid observation bypass helper",
        excised_in: "v0.9.0-dev (Host Single Gateway & Vocab Hygiene)",
        disposition: ExcisionDisposition::Deleted,
        path_tombstones: &[],
        ident_tombstones: &["render_live_domain_map_mermaid"],
        doc_tombstones: &["render_live_domain_map_mermaid"],
        replacement: "DomainWholeView::render_live_mermaid (TelemetryScope-enforced)",
        rationale: concat!(
            "render_live_domain_map_mermaid hardcoded TelemetryScope::LocalInclusive and ",
            "had zero callers; deleting it closes a direct bypass around DomainWholeView."
        ),
        guarding_anchor: "xtask:excisions + xtask:dead_audit + crates/host/tests/whole_view_dst.rs",
        reconstruction_trigger: "None; all live Mermaid rendering must route through DomainWholeView.",
    },
    ExcisionRecord {
        id: "EXC-26",
        locus: "Lv.3 / liminika-host / SpaceEpochHeader, cross-observer, band-match & pending_matches",
        offset_or_scope: "observer_index.rs, whole_view.rs, pager.rs, runtime.rs",
        excised_in: "v0.9.0-dev (Host Single Gateway & Vocab Hygiene)",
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
            "macro_spread_q7, pending_matches"
        ),
        rationale: concat!(
            "Unified remaining Lv.3 host metaphors (worldline, cold_birth, resonance, ",
            "ensemble, horizon) under colorless epoch-header and signal-matching engineering names."
        ),
        guarding_anchor: "xtask:excisions + crates/host/tests/resource_budget_checks.rs",
        reconstruction_trigger: "None; colorless host engineering names are canonical for v0.9/v1.0.",
    },
    ExcisionRecord {
        id: "EXC-27",
        locus: "Lv.3 / liminika-host / ResourceBroker suspend & nominal vocabulary",
        offset_or_scope: "crates/host/src/broker.rs & BrokerDomain trait",
        excised_in: "v0.9.0-dev (Host Single Gateway & Vocab Hygiene)",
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
            "calm recovery counters with NominalBaseline / NOMINAL_RETURN terminology."
        ),
        guarding_anchor: "xtask:excisions + crates/host/src/broker.rs",
        reconstruction_trigger: "None; suspend and nominal_hold are canonical for v0.9/v1.0.",
    },
    ExcisionRecord {
        id: "EXC-28",
        locus: "Lv.1..=Lv.3 & adapters / Orphaned public exports cleanup",
        offset_or_scope: "kernel, store, and llm zero-consumer pub items (Bucket 1 -> 0)",
        excised_in: "v0.9.0-dev (Host Single Gateway & Vocab Hygiene)",
        disposition: ExcisionDisposition::Deleted,
        path_tombstones: &[],
        ident_tombstones: &[
            "resolve_junctions",
            "JUNCTION_MATCH_KNOWN_FLAGS",
            "compute_sha256_bytes",
            "MIN_SCRIPT_GROUP_SAMPLES",
            "DEFAULT_SUBBAND_MASK",
            "pool_selected_layers",
        ],
        doc_tombstones: &[
            "resolve_junctions",
            "JUNCTION_MATCH_KNOWN_FLAGS",
            "compute_sha256_bytes",
            "MIN_SCRIPT_GROUP_SAMPLES",
            "DEFAULT_SUBBAND_MASK",
            "pool_selected_layers",
        ],
        replacement: concat!(
            "resolve_junctions_in_step (pub(crate)), compute_digest_bytes(HashAlgorithm::Sha256, ..), ",
            "liminika_projection::MIN_STRATUM_SAMPLES, SigMatchPolicy::default()"
        ),
        rationale: concat!(
            "All six public exports had zero production, test, doctest, or FFI consumers ",
            "(Static Bulwark 3 Bucket 1) and duplicated existing canonical internal paths."
        ),
        guarding_anchor: "xtask:dead_audit + xtask:excisions",
        reconstruction_trigger: concat!(
            "Verified external consumer requiring a standalone public API beyond step_kernel ",
            "or projection."
        ),
    },
    ExcisionRecord {
        id: "EXC-29",
        locus: "Adapter / liminika-llm / scaled vector RoPE helpers & nominal pass lane",
        offset_or_scope: "adapters/llm/src/math/rope.rs & bridge.rs",
        excised_in: "v0.9.0-dev (Host Single Gateway & Vocab Hygiene)",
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
        locus: "Realization / liminika-bridge-llama & adapters/llm / stream_arbiter vocabulary",
        offset_or_scope: "bridges/llama/src/stream_arbiter.rs, tests/stream_arbiter_pipeline.rs, DiagnosticEventCode",
        excised_in: "v0.9.0-dev (Closed-Loop Stream Arbiter & Dynamic Overlay)",
        disposition: ExcisionDisposition::Renamed,
        path_tombstones: &[
            "bridges/llama/src/gray_box.rs",
            "bridges/llama/tests/gray_box_pipeline.rs",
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
            "a 100% deterministic white-box closed-loop stream arbiter; stream_arbiter matches ",
            "colorless control-engineering vocabulary."
        ),
        guarding_anchor: "xtask:excisions + bridges/llama/tests/stream_arbiter_pipeline.rs",
        reconstruction_trigger: "None; stream_arbiter and Arbiter* are canonical for v0.9/v1.0.",
    },
    ExcisionRecord {
        id: "EXC-31",
        locus: "Lv.3 FFI & C Headers / LMNK_SHARED_EXPORTS & duplicate LmnkContainerSectionView.length",
        offset_or_scope: "ffi/include/liminika/lmnk_config.h, lmnk_types.h, crates/ffi/src/types.rs",
        excised_in: "v0.9.0-dev (Pre-1.0 Zero-Debt C-ABI 0x0000_0900 Hardening)",
        disposition: ExcisionDisposition::Deleted,
        path_tombstones: &[],
        ident_tombstones: &["LMNK_SHARED_EXPORTS"],
        doc_tombstones: &["LMNK_SHARED_EXPORTS", "LmnkContainerSectionView.length"],
        replacement: concat!(
            "LMNK_SHARED_IMPORTS (consumer import macro for cdylib), ",
            "LmnkContainerSectionView::payload_len (single canonical byte-length field)"
        ),
        rationale: concat!(
            "LMNK_SHARED_EXPORTS was dead in C headers because Rust cdylib exports symbols via ",
            "#[unsafe(no_mangle)], and LmnkContainerSectionView.length duplicated payload_len ",
            "while forcing an extra reserved word."
        ),
        guarding_anchor: "xtask:excisions + xtask:wire_audit + xtask:c_header_parity",
        reconstruction_trigger: "None; C-ABI 0x0000_0900 removes both redundancies before v1.0 freeze.",
    },
    ExcisionRecord {
        id: "EXC-32",
        locus: "Host / Store / LLM / Bridges / Unscoped APIs, v2 .lmnkl decoders, SidecarTurnResult & calm_bypass",
        offset_or_scope: "crates/{host,store}, adapters/llm, bridges/llama (Two-Zone Confinement & EA-04 Closure)",
        excised_in: "v0.9.0-dev (Full-Stack 2-Zone Secret Confinement & Envelope Axiom EA-04)",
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
            "decode_lmnkl_for_space / load_state_file_for_space (HostMeta v3 + StateLoadExpectation), ",
            "effective_deviation_window, map_crc32(scope), deviation_epoch(scope), ",
            "build_public_llm_topology / build_confined_llm_topology"
        ),
        rationale: concat!(
            "Excised unscoped public/confined bypasses, v2 unprotected .lmnkl loaders, mixed ",
            "public/confined turn results, and legacy calm_bypass naming so all visibility and ",
            "two-zone confinement boundaries are structurally unbypassable."
        ),
        guarding_anchor: "xtask:excisions + xtask:envelope_axioms (EA-04)",
        reconstruction_trigger: "None; scoped APIs and two-zone topologies are canonical for v0.9/v1.0.",
    },
    ExcisionRecord {
        id: "EXC-33",
        locus: "Workspace / TopologyGraph & Non-Definition of Realization (v0.10 Phase 1A)",
        offset_or_scope: concat!(
            "crates/ -> substrate/, bridges/ -> platform/ + apps/liminika/, ",
            "TopologyAtlas -> TopologyGraph"
        ),
        excised_in: "v0.10.0-dev (Phase 1A Structural Purification)",
        disposition: ExcisionDisposition::Renamed,
        path_tombstones: &[
            "crates/store",
            "bridges/llama/Cargo.lock",
            "docs/architecture",
            "tests/fixtures",
        ],
        ident_tombstones: &[
            "TopologyAtlas",
            "AtlasBlueprint",
            "AtlasError",
            "liminika_host",
            "liminika_store",
            "liminika_bridge_llama",
        ],
        doc_tombstones: &[
            "TopologyAtlas",
            "AtlasBlueprint",
            "AtlasError",
            "liminika-host",
            "liminika-store",
            "liminika-bridge-llama",
        ],
        replacement: concat!(
            "TopologyGraph / GraphBlueprint / GraphError in substrate/interpretation/runtime, ",
            "platform/{fs,crypto,net,process}, apps/liminika/{cli,llama}, docs/maps/"
        ),
        rationale: concat!(
            "Separated pure R0/R1 substrate and adapters (0 external deps, 0 OS I/O, WASM) from ",
            "four frozen single-capability platform layers and apps under Non-Definition of ",
            "Realization, eliminating the last Law R3 exception and retiring atlas/seam terminology."
        ),
        guarding_anchor: "xtask:excisions + xtask:dag + xtask:tree_audit",
        reconstruction_trigger: "None; unified workspace and TopologyGraph naming are canonical for v0.10/v1.0.",
    },
];
