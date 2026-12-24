// name: xtask/src/envelope/wire.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Declarative wire-POD and C-ABI structural contract ledger driving Static Wire & Layout Contracts 1 and 2
//! (`xtask/src/gates/wire_audit.rs`).
//!
//! Pure `const` definitions only (`0` I/O, `0` internal dependencies).

/// Dataflow direction of a monitored `#[repr(C)]` wire POD structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PodDirection {
    /// Caller-to-runtime input POD: every non-reserved field must have >= 1 non-write production
    /// read in `substrate/*/*/src`.
    Input,
    /// Runtime-to-caller output POD: every non-reserved field must have >= 1 production write AND
    /// >= 1 consumer read across host/adapters/FFI/Rust/C tests.
    Output,
    /// In-place state/bank POD read and mutated across turns: every non-reserved field must have
    /// >= 1 non-write production read.
    Bidirectional,
}

/// Declarative specification of one monitored `#[repr(C)]` wire POD structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MonitoredWirePod {
    /// Exact Rust struct name.
    pub rust_name: &'static str,
    /// Matching C-ABI `typedef struct` alias in `lmnk_types.h`, if exposed across C-ABI.
    pub c_typedef: Option<&'static str>,
    /// Repository-relative POSIX path declaring this Rust struct.
    pub defining_file: &'static str,
    /// Wire dataflow direction (`Input`, `Output`, or `Bidirectional`).
    pub direction: PodDirection,
    /// All non-reserved, non-`struct_size` fields that must remain actively wired.
    pub fields: &'static [&'static str],
    /// Reserved fields on `Input` / `Bidirectional` / container-header PODs requiring non-zero
    /// rejection test coverage.
    pub reserved_fields: &'static [&'static str],
}

/// Bit-flag constant prefixes audited by Wire Contract 1a for live non-definition production usage.
pub const MONITORED_FLAG_PREFIXES: &[&str] = &[
    "POLICY_TAG_",
    "RESTRICT_",
    "PORT_OBS_FLAG_",
    "PULSE_FLAG_",
    "TOPOLOGY_FLAG_",
    "PORT_ROLE_",
    "LANE_FLAG_",
    "BOUND_FLAG_",
    "LENS_FLAG_",
    "JUNCTION_MATCH_FLAG_",
    "TRACE_SLOT_FLAG_",
    "CONTAINER_FLAG_",
    "LMNK_DECISION_FLAG_",
    "SHADOW_BRANCH_FLAG_",
];

/// Bit-flag constants intentionally exposed for caller-defined TCAM clauses or `.lmnk` spec
/// declarations (checked bidirectionally: if a listed flag gains a direct runtime reader, the
/// allowlist entry fails as stale). Empty (`0` exceptions) in ABI `0x0000_0A00`.
pub const CALLER_OR_SPEC_ONLY_FLAGS: &[(&str, &str)] = &[];

/// Rust source files whose `pub const` bit-flag definitions are audited by Wire Contract 1a.
pub const WIRE_FLAG_LEDGER_FILES: &[&str] = &[
    "substrate/abstraction/liminal/src/invariants.rs",
    "substrate/abstraction/kernel/src/invariants.rs",
    "substrate/abstraction/core/src/invariants.rs",
    "substrate/interpretation/ffi/src/types.rs",
];

/// Public C-ABI types header path audited by parity, wire, and manifest SSOT pipelines.
pub const C_TYPES_HEADER_REL_PATH: &str = "ffi/include/liminika/lmnk_types.h";

/// Public C-ABI header and C++20 smoke-test paths audited by Layout Contract 2.
pub const C_ABI_HEADER_REL_PATH: &str = "ffi/include/liminika/lmnk_abi.h";

/// C++20 smoke-test path verified for 100% `sizeof`/`alignof`/`offsetof` coverage.
pub const C_ABI_SMOKE_TEST_REL_PATH: &str = "ffi/tests/test_c_abi_smoke.cpp";

/// Auto-generated static C-ABI contract IR derived strictly from C headers and layout proofs.
pub const ABI_MANIFEST_REL_PATH: &str = "ffi/abi_manifest.json";

/// Canonical list of all monitored `#[repr(C)]` wire PODs across `Lv.0..=Lv.3`.
pub const MONITORED_WIRE_PODS: &[MonitoredWirePod] = &[
    // --- Lv.0 liminika-liminal ---
    MonitoredWirePod {
        rust_name: "PolicyClause",
        c_typedef: Some("lmnk_policy_clause_t"),
        defining_file: "substrate/abstraction/liminal/src/policy.rs",
        direction: PodDirection::Input,
        fields: &["watch_mask", "bad_pattern"],
        reserved_fields: &[],
    },
    MonitoredWirePod {
        rust_name: "TagClause",
        c_typedef: Some("lmnk_tag_clause_t"),
        defining_file: "substrate/abstraction/liminal/src/policy.rs",
        direction: PodDirection::Input,
        fields: &["watch_mask", "bad_pattern"],
        reserved_fields: &[],
    },
    MonitoredWirePod {
        rust_name: "ScopeFrame",
        c_typedef: Some("lmnk_scope_frame_t"),
        defining_file: "substrate/abstraction/liminal/src/scope.rs",
        direction: PodDirection::Input,
        fields: &["focal_mask", "read_mask", "write_mask"],
        reserved_fields: &["reserved"],
    },
    MonitoredWirePod {
        rust_name: "PortObservation",
        c_typedef: Some("lmnk_port_observation_t"),
        defining_file: "substrate/abstraction/liminal/src/scope.rs",
        direction: PodDirection::Input,
        fields: &[
            "locality_sig",
            "pressure_q15",
            "lacuna_code",
            "policy_tag",
            "restrict_mask",
            "conflict_q7",
            "deficit_q7",
            "confidence_q7",
            "obs_flags",
            "age_epochs",
        ],
        reserved_fields: &["reserved"],
    },
    MonitoredWirePod {
        rust_name: "BoundaryPulse",
        c_typedef: Some("lmnk_boundary_pulse_t"),
        defining_file: "substrate/abstraction/liminal/src/pulse.rs",
        direction: PodDirection::Output,
        fields: &[
            "epoch_id",
            "locality_sig",
            "parent_delta_epochs",
            "source_port_mask",
            "selected_port_mask",
            "dropped_port_mask",
            "vetoed_clause_mask",
            "egress_blocked_mask",
            "pressure_q15",
            "pressure_delta_q15",
            "pulse_flags",
            "tension_port_mask",
            "space_tag",
            "active_lane_mask",
            "primary_lane",
            "tag_violation_mask",
            "active_tag_mask",
            "taint_restrict_mask",
            "state_code",
            "trigger_code",
            "headroom_q7",
            "deficit_q7",
            "conflict_q7",
            "residual_q7",
            "verified_link_count",
            "budget_remaining",
            "confidence_q7",
            "tension_q7",
            "tension_kind",
        ],
        reserved_fields: &["reserved"],
    },
    // --- Lv.1 liminika-kernel ---
    MonitoredWirePod {
        rust_name: "PortSpec",
        c_typedef: Some("lmnk_port_spec_t"),
        defining_file: "substrate/abstraction/kernel/src/topology.rs",
        direction: PodDirection::Input,
        fields: &["policy_tag", "restrict_mask", "role_flags"],
        reserved_fields: &["reserved"],
    },
    MonitoredWirePod {
        rust_name: "LaneSpec",
        c_typedef: Some("lmnk_lane_spec_t"),
        defining_file: "substrate/abstraction/kernel/src/topology.rs",
        direction: PodDirection::Input,
        fields: &[
            "port_mask",
            "required_mask",
            "base_priority_q7",
            "lane_flags",
        ],
        reserved_fields: &["reserved"],
    },
    MonitoredWirePod {
        rust_name: "SpaceTopology",
        c_typedef: Some("lmnk_space_topology_t"),
        defining_file: "substrate/abstraction/kernel/src/topology.rs",
        direction: PodDirection::Input,
        fields: &[
            "valid_port_mask",
            "pinned_port_mask",
            "port_count",
            "lane_count",
            "flags",
            "ports",
            "lanes",
            "policy_clauses",
            "tag_clauses",
        ],
        reserved_fields: &["reserved"],
    },
    MonitoredWirePod {
        rust_name: "PhysicalBoundSpec",
        c_typedef: Some("lmnk_physical_bound_spec_t"),
        defining_file: "substrate/abstraction/kernel/src/bound.rs",
        direction: PodDirection::Input,
        fields: &[
            "ceiling_q15",
            "floor_q15",
            "ema_shift",
            "recovery_q7",
            "min_headroom_q7",
        ],
        reserved_fields: &["reserved"],
    },
    MonitoredWirePod {
        rust_name: "ResourceBound",
        c_typedef: Some("lmnk_resource_bound_t"),
        defining_file: "substrate/abstraction/kernel/src/bound.rs",
        direction: PodDirection::Bidirectional,
        fields: &["baseline_q15", "headroom_q7", "deficit_q7", "status_flags"],
        reserved_fields: &["reserved"],
    },
    MonitoredWirePod {
        rust_name: "EnergyTrace",
        c_typedef: Some("lmnk_energy_trace_t"),
        defining_file: "substrate/abstraction/kernel/src/trace.rs",
        direction: PodDirection::Bidirectional,
        fields: &["level_q7", "floor_q7", "deposit_count", "emit_count"],
        reserved_fields: &[],
    },
    MonitoredWirePod {
        rust_name: "KernelState",
        c_typedef: Some("lmnk_kernel_state_t"),
        defining_file: "substrate/abstraction/kernel/src/step.rs",
        direction: PodDirection::Bidirectional,
        fields: &["epoch_id", "resource_bound", "residual_trace"],
        reserved_fields: &["reserved"],
    },
    MonitoredWirePod {
        rust_name: "ResidualPolicy",
        c_typedef: Some("lmnk_residual_policy_t"),
        defining_file: "substrate/abstraction/kernel/src/topology.rs",
        direction: PodDirection::Input,
        fields: &["mode", "decay_shift", "emit_cost_q7", "floor_q7"],
        reserved_fields: &[],
    },
    MonitoredWirePod {
        rust_name: "ContactLens",
        c_typedef: Some("lmnk_contact_lens_t"),
        defining_file: "substrate/abstraction/kernel/src/contact.rs",
        direction: PodDirection::Input,
        fields: &[
            "reference_sig",
            "sig_band_mask",
            "channel_mask",
            "accept_roles",
            "forbid_roles",
            "accept_tags",
            "forbid_tags",
            "lens_flags",
        ],
        reserved_fields: &["reserved"],
    },
    MonitoredWirePod {
        rust_name: "JunctionPolicy",
        c_typedef: Some("lmnk_junction_policy_t"),
        defining_file: "substrate/abstraction/kernel/src/junction.rs",
        direction: PodDirection::Input,
        fields: &["tag_clauses"],
        reserved_fields: &[],
    },
    // --- Lv.2 liminika-core ---
    MonitoredWirePod {
        rust_name: "TraceSlot",
        c_typedef: Some("lmnk_trace_slot_t"),
        defining_file: "substrate/abstraction/core/src/trace_bank.rs",
        direction: PodDirection::Bidirectional,
        fields: &[
            "id",
            "locality_sig",
            "trace",
            "policy_tag",
            "restrict_mask",
            "age_epochs",
            "flags",
        ],
        reserved_fields: &[],
    },
    MonitoredWirePod {
        rust_name: "BoundSummary",
        c_typedef: Some("lmnk_bound_summary_t"),
        defining_file: "substrate/abstraction/core/src/bound_bank.rs",
        direction: PodDirection::Output,
        fields: &[
            "min_headroom_q7",
            "max_deficit_q7",
            "bottleneck_axis",
            "any_ceiling_or_fault",
            "permit_irreversible",
        ],
        reserved_fields: &[],
    },
    MonitoredWirePod {
        rust_name: "ContainerHeader",
        c_typedef: None,
        defining_file: "substrate/abstraction/core/src/container.rs",
        direction: PodDirection::Output,
        fields: &[
            "signature",
            "version",
            "topology_crc32",
            "container_flags",
            "total_size",
            "timestamp_epoch_sec",
            "profile_kind",
            "format_minor",
            "section_count",
            "section_table_crc32",
            "header_crc32",
        ],
        reserved_fields: &["header_reserved", "reserved_future"],
    },
    MonitoredWirePod {
        rust_name: "SectionEntry",
        c_typedef: None,
        defining_file: "substrate/abstraction/core/src/container.rs",
        direction: PodDirection::Output,
        fields: &["kind", "flags", "offset", "length", "payload_crc32"],
        reserved_fields: &[],
    },
    // --- Lv.3 liminika-ffi versioned parameter & report PODs ---
    MonitoredWirePod {
        rust_name: "LmnkAbiInfo",
        c_typedef: Some("lmnk_abi_info_t"),
        defining_file: "substrate/interpretation/ffi/src/types.rs",
        direction: PodDirection::Output,
        fields: &[
            "abi_version_hex",
            "capability_flags",
            "container_signature",
            "container_version_hex",
            "size_port_observation",
            "size_boundary_pulse",
            "size_space_topology",
            "size_kernel_state",
            "size_trace_bank",
            "size_bound_bank",
            "size_rule_table",
            "size_bound_summary",
        ],
        reserved_fields: &[],
    },
    MonitoredWirePod {
        rust_name: "LmnkLacunaRuleTable",
        c_typedef: Some("lmnk_lacuna_rule_table_t"),
        defining_file: "substrate/interpretation/ffi/src/types.rs",
        direction: PodDirection::Bidirectional,
        fields: &["packed"],
        reserved_fields: &[],
    },
    MonitoredWirePod {
        rust_name: "LmnkRejectFilter",
        c_typedef: Some("lmnk_reject_filter_t"),
        defining_file: "substrate/interpretation/ffi/src/types.rs",
        direction: PodDirection::Input,
        fields: &["packed"],
        reserved_fields: &[],
    },
    MonitoredWirePod {
        rust_name: "LmnkPublicEvalParams",
        c_typedef: Some("lmnk_public_eval_params_t"),
        defining_file: "substrate/interpretation/ffi/src/types.rs",
        direction: PodDirection::Input,
        fields: &[
            "locality_sig",
            "pressure_q15",
            "load_sample_q15",
            "raw_lanes4",
            "policy_tag",
            "restrict_mask",
            "conflict_q7",
            "deficit_q7",
            "confidence_q7",
            "external_fault",
            "active_mask",
        ],
        reserved_fields: &["reserved", "reserved_tail"],
    },
    MonitoredWirePod {
        rust_name: "LmnkKernelPolicy",
        c_typedef: Some("lmnk_kernel_policy_t"),
        defining_file: "substrate/interpretation/ffi/src/types.rs",
        direction: PodDirection::Input,
        fields: &[
            "bound_spec",
            "residual",
            "contact_lens",
            "junction_policy",
            "step_budget_limit",
        ],
        reserved_fields: &["reserved", "reserved_tail"],
    },
    MonitoredWirePod {
        rust_name: "LmnkKernelStepParams",
        c_typedef: Some("lmnk_kernel_step_params_t"),
        defining_file: "substrate/interpretation/ffi/src/types.rs",
        direction: PodDirection::Input,
        fields: &[
            "scope",
            "observations",
            "load_sample_q15",
            "external_fault",
            "lane_scores_q7",
        ],
        reserved_fields: &["reserved", "reserved_tail"],
    },
    MonitoredWirePod {
        rust_name: "LmnkKernelStepDecision",
        c_typedef: Some("lmnk_kernel_step_decision_t"),
        defining_file: "substrate/interpretation/ffi/src/types.rs",
        direction: PodDirection::Output,
        fields: &[
            "resolved_port_mask",
            "dropped_port_mask",
            "egress_blocked_mask",
            "candidate_mask",
            "primary_lane",
            "active_lane_mask",
            "decision_flags",
            "emitted_residual_q7",
            "budget_remaining",
            "junction_link_count",
            "junction_vetoed_pairs",
            "action_clearance_count",
            "commit_clearance_count",
        ],
        reserved_fields: &[],
    },
    MonitoredWirePod {
        rust_name: "LmnkTraceBank",
        c_typedef: Some("lmnk_trace_bank_t"),
        defining_file: "substrate/interpretation/ffi/src/types.rs",
        direction: PodDirection::Bidirectional,
        fields: &["slots"],
        reserved_fields: &[],
    },
    MonitoredWirePod {
        rust_name: "LmnkTraceBankStepParams",
        c_typedef: Some("lmnk_trace_bank_step_params_t"),
        defining_file: "substrate/interpretation/ffi/src/types.rs",
        direction: PodDirection::Input,
        fields: &[
            "op",
            "id",
            "locality_sig",
            "sig_band_mask",
            "policy_tag",
            "restrict_mask",
            "amount_q7",
            "floor_q7",
            "threshold_q7",
            "emit_cost_q7",
            "decay_shift",
            "forbid_tags",
            "forbid_restrict",
        ],
        reserved_fields: &["reserved", "reserved_tail"],
    },
    MonitoredWirePod {
        rust_name: "LmnkTraceBankStepResult",
        c_typedef: Some("lmnk_trace_bank_step_result_t"),
        defining_file: "substrate/interpretation/ffi/src/types.rs",
        direction: PodDirection::Output,
        fields: &[
            "id",
            "slot_index",
            "active_count",
            "pinned_count",
            "reclaimed_count",
            "found",
            "emitted_q7",
            "matched_bands",
            "policy_tag",
            "restrict_mask",
        ],
        reserved_fields: &[],
    },
    MonitoredWirePod {
        rust_name: "LmnkBoundBank",
        c_typedef: Some("lmnk_bound_bank_t"),
        defining_file: "substrate/interpretation/ffi/src/types.rs",
        direction: PodDirection::Bidirectional,
        fields: &["axis_count", "specs", "bounds"],
        reserved_fields: &["reserved"],
    },
    MonitoredWirePod {
        rust_name: "LmnkBoundBankObserveParams",
        c_typedef: Some("lmnk_bound_bank_observe_params_t"),
        defining_file: "substrate/interpretation/ffi/src/types.rs",
        direction: PodDirection::Input,
        fields: &["op", "axis_count", "specs", "samples_q15", "fault_mask"],
        reserved_fields: &["reserved", "reserved_pad", "reserved_tail"],
    },
    MonitoredWirePod {
        rust_name: "LmnkSectionInput",
        c_typedef: Some("lmnk_section_input_t"),
        defining_file: "substrate/interpretation/ffi/src/types.rs",
        direction: PodDirection::Input,
        fields: &["payload", "payload_len", "kind", "flags"],
        reserved_fields: &["reserved"],
    },
    MonitoredWirePod {
        rust_name: "LmnkContainerWriteParams",
        c_typedef: Some("lmnk_container_write_params_t"),
        defining_file: "substrate/interpretation/ffi/src/types.rs",
        direction: PodDirection::Input,
        fields: &[
            "container_flags",
            "topology_crc32",
            "profile_kind",
            "format_minor",
            "timestamp_epoch_sec",
        ],
        reserved_fields: &["reserved_tail"],
    },
    MonitoredWirePod {
        rust_name: "LmnkContainerVerifyReport",
        c_typedef: Some("lmnk_container_verify_report_t"),
        defining_file: "substrate/interpretation/ffi/src/types.rs",
        direction: PodDirection::Output,
        fields: &[
            "signature",
            "version",
            "topology_crc32",
            "container_flags",
            "profile_kind",
            "format_minor",
            "total_size",
            "timestamp_epoch_sec",
            "header_crc32",
            "section_table_crc32",
            "section_count",
            "header_reserved",
            "is_local",
            "is_portable",
        ],
        reserved_fields: &[],
    },
    MonitoredWirePod {
        rust_name: "LmnkContainerSectionView",
        c_typedef: Some("lmnk_container_section_view_t"),
        defining_file: "substrate/interpretation/ffi/src/types.rs",
        direction: PodDirection::Output,
        fields: &["kind", "flags", "offset", "payload_len"],
        reserved_fields: &[],
    },
    MonitoredWirePod {
        rust_name: "LmnkShadowBranch",
        c_typedef: Some("lmnk_shadow_branch_t"),
        defining_file: "substrate/interpretation/ffi/src/types.rs",
        direction: PodDirection::Input,
        fields: &["lacuna", "flags", "cost", "branch_tag"],
        reserved_fields: &["reserved", "reserved_tail"],
    },
    MonitoredWirePod {
        rust_name: "LmnkShadowSelectParams",
        c_typedef: Some("lmnk_shadow_select_params_t"),
        defining_file: "substrate/interpretation/ffi/src/types.rs",
        direction: PodDirection::Input,
        fields: &[
            "zone_mode",
            "active_mask",
            "required_mask",
            "flags",
            "branches",
        ],
        reserved_fields: &["reserved_tail"],
    },
    MonitoredWirePod {
        rust_name: "LmnkShadowVerdict",
        c_typedef: Some("lmnk_shadow_verdict_t"),
        defining_file: "substrate/interpretation/ffi/src/types.rs",
        direction: PodDirection::Output,
        fields: &[
            "status",
            "outcome_lacuna",
            "selected_slot",
            "why_rejected_mask",
            "selected_cost",
            "selected_branch_tag",
        ],
        reserved_fields: &[],
    },
];
