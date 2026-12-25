// name: xtask/src/envelope/wire.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Declarative wire-POD and C-ABI structural contract ledger driving Static Wire & Layout Contracts
//! 1 and 2 (`xtask/src/gates/wire_audit.rs`).
//!
//! Field lists and `*reserved*` fields are auto-derived dynamically from each Rust `#[repr(C)]`
//! struct via [`crate::scanner::RustIr`] so newly added wire fields are audited automatically by
//! default with zero manual table duplication.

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
///
/// Active wire fields and `*reserved*` fields are derived directly from [`Self::defining_file`]
/// using `RustIr::extract_struct_field_names`.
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
    /// When `true`, `*reserved*` fields on this POD require non-zero rejection test coverage.
    pub check_reserved_tests: bool,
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

/// `(rust_name, field_name)` pairs whose name contains `"reserved"` yet carry live diagnostic
/// output data rather than caller-zeroed padding.
pub const LIVE_RESERVED_NAMED_OUTPUT_FIELDS: &[(&str, &str)] =
    &[("LmnkContainerVerifyReport", "header_reserved")];

macro_rules! pods {
    { $( $rust:literal, $c:expr, $file:expr, $dir:ident $(, $res:ident)? ; )* } => {
        &[ $( MonitoredWirePod {
            rust_name: $rust,
            c_typedef: $c,
            defining_file: $file,
            direction: PodDirection::$dir,
            check_reserved_tests: pods!(@res $dir $(, $res)?),
        } ),* ]
    };
    (@res Output) => { false };
    (@res Output, check_res) => { true };
    (@res Input) => { true };
    (@res Bidirectional) => { true };
}

const FFI_T: &str = "substrate/interpretation/ffi/src/types.rs";
const L_POL: &str = "substrate/abstraction/liminal/src/policy.rs";
const L_SCP: &str = "substrate/abstraction/liminal/src/scope.rs";
const K_TOP: &str = "substrate/abstraction/kernel/src/topology.rs";
const K_BND: &str = "substrate/abstraction/kernel/src/bound.rs";
const C_CNT: &str = "substrate/abstraction/core/src/container.rs";

/// Canonical list of all monitored `#[repr(C)]` wire PODs across `Lv.0..=Lv.3` (`40` structs).
pub const MONITORED_WIRE_PODS: &[MonitoredWirePod] = pods! {
    // --- Lv.0 liminika-liminal ---
    "PolicyClause", Some("lmnk_policy_clause_t"), L_POL, Input;
    "TagClause", Some("lmnk_tag_clause_t"), L_POL, Input;
    "ScopeFrame", Some("lmnk_scope_frame_t"), L_SCP, Input;
    "PortObservation", Some("lmnk_port_observation_t"), L_SCP, Input;
    "BoundaryPulse", None, "substrate/abstraction/liminal/src/pulse.rs", Output, check_res;
    // --- Lv.1 liminika-kernel ---
    "PortSpec", Some("lmnk_port_spec_t"), K_TOP, Input;
    "LaneSpec", Some("lmnk_lane_spec_t"), K_TOP, Input;
    "SpaceTopology", Some("lmnk_space_topology_t"), K_TOP, Bidirectional;
    "PhysicalBoundSpec", Some("lmnk_physical_bound_spec_t"), K_BND, Input;
    "ResourceBound", Some("lmnk_resource_bound_t"), K_BND, Bidirectional;
    "EnergyTrace", Some("lmnk_energy_trace_t"), "substrate/abstraction/kernel/src/trace.rs", Bidirectional;
    "KernelState", Some("lmnk_kernel_state_t"), "substrate/abstraction/kernel/src/step.rs", Bidirectional;
    "ResidualPolicy", None, K_TOP, Input;
    "ContactLens", Some("lmnk_contact_lens_t"), "substrate/abstraction/kernel/src/contact.rs", Input;
    "JunctionPolicy", Some("lmnk_junction_policy_t"), "substrate/abstraction/kernel/src/junction.rs", Input;
    // --- Lv.2 liminika-core ---
    "TraceSlot", Some("lmnk_trace_slot_t"), "substrate/abstraction/core/src/trace_bank.rs", Bidirectional;
    "BoundSummary", Some("lmnk_bound_summary_t"), "substrate/abstraction/core/src/bound_bank.rs", Output;
    "ContainerHeader", None, C_CNT, Output, check_res;
    "SectionEntry", None, C_CNT, Output;
    // --- Lv.3 liminika-ffi boundary & versioned parameter/report PODs ---
    "LmnkBoundaryPulse", Some("lmnk_boundary_pulse_t"), FFI_T, Output, check_res;
    "LmnkResidualPolicy", Some("lmnk_residual_policy_t"), FFI_T, Input;
    "LmnkAbiInfo", Some("lmnk_abi_info_t"), FFI_T, Output;
    "LmnkLacunaRuleTable", Some("lmnk_lacuna_rule_table_t"), FFI_T, Bidirectional;
    "LmnkRejectFilter", Some("lmnk_reject_filter_t"), FFI_T, Input;
    "LmnkPublicEvalParams", Some("lmnk_public_eval_params_t"), FFI_T, Input;
    "LmnkKernelPolicy", Some("lmnk_kernel_policy_t"), FFI_T, Input;
    "LmnkKernelStepParams", Some("lmnk_kernel_step_params_t"), FFI_T, Input;
    "LmnkKernelStepDecision", Some("lmnk_kernel_step_decision_t"), FFI_T, Output;
    "LmnkTraceBank", Some("lmnk_trace_bank_t"), FFI_T, Bidirectional;
    "LmnkTraceBankStepParams", Some("lmnk_trace_bank_step_params_t"), FFI_T, Input;
    "LmnkTraceBankStepResult", Some("lmnk_trace_bank_step_result_t"), FFI_T, Output;
    "LmnkBoundBank", Some("lmnk_bound_bank_t"), FFI_T, Bidirectional;
    "LmnkBoundBankObserveParams", Some("lmnk_bound_bank_observe_params_t"), FFI_T, Input;
    "LmnkSectionInput", Some("lmnk_section_input_t"), FFI_T, Input;
    "LmnkContainerWriteParams", Some("lmnk_container_write_params_t"), FFI_T, Input;
    "LmnkContainerVerifyReport", Some("lmnk_container_verify_report_t"), FFI_T, Output;
    "LmnkContainerSectionView", Some("lmnk_container_section_view_t"), FFI_T, Output;
    "LmnkShadowBranch", Some("lmnk_shadow_branch_t"), FFI_T, Input;
    "LmnkShadowSelectParams", Some("lmnk_shadow_select_params_t"), FFI_T, Input;
    "LmnkShadowVerdict", Some("lmnk_shadow_verdict_t"), FFI_T, Output;
};
