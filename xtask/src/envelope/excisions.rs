// name: xtask/src/envelope/excisions.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Declarative Topological Excision Ledger (`EXCISIONS`) driving:
//! 1. The 3-layer Tombstone Gate (`path_tombstones`, `ident_tombstones`, `doc_tombstones`),
//! 2. The write-only `docs/architecture/EXCISION_MAP.md` renderer (`--excision-map`), and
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
    /// Stable short identifier (`EXC-01`..`EXC-15`).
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

/// Canonical Topological Excision Ledger ordered from `Lv.0` upward through `Lv.3`.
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
            "crates/host::macro_ensemble_spread_q7"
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
            "prev_active_mask was written at step end and never read in calm, dynamic, or ",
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
        guarding_anchor: "xtask:wire_audit + crates/kernel/src/budget.rs",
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
        locus: "Lv.1 / liminika-kernel / ContactLens & SeamResolution",
        offset_or_scope: "lens_flags[1], match_flags[2], SeamResolution::links",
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
        replacement: "Zeroed reserved bits; compact SeamResolution summary without 512 B array",
        rationale: concat!(
            "Unused lens/match flags and the 512 B SeamResolution::links buffer bloated stack ",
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
        replacement: "crates/core/src/vector_scale.rs (scale_vector_64_q7, compose_authorized)",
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
];
