// name: xtask/src/envelope/invariants.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Top-level architectural invariant ledger (`INVARIANT_OBLIGATIONS`) driving `xtask` anchor
//! verification and `docs/maps/VERIFICATION_MAP.md` generation.
//!
//! Tracks the 23 load-bearing system invariants (not every individual unit test), pairing each
//! obligation with a one-line `failure_symptom` for rapid fault triage, typed verification anchors,
//! execution cadence, and an explicit 6-column coverage matrix distinguishing `COVERED`, `N/A`,
//! and `GAP` (`Lacuna`).

/// Four deterministic branches of the Verification Envelope (`Static`, `Law`, `Physical`, `Gate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EnvelopeBranch {
    /// Compile-time and static repository constitution (`xtask` DAG, purity, axioms, headers, maps).
    Static,
    /// Algebraic, differential, DST, and fuzzing laws across pure and interpreted tiers.
    Law,
    /// Memory-safety, zero-allocation, C-ABI layout, OS-boundary, and hardware budget proofs.
    Physical,
    /// Runtime, spec, package, and transport fail-closed admission and confinement gates.
    Gate,
}

impl EnvelopeBranch {
    /// Exhaustive list of the 4 deterministic Envelope branches.
    pub const ALL: [Self; 4] = [Self::Static, Self::Law, Self::Physical, Self::Gate];

    /// Short canonical display label for generated maps.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Static => "StaticEnvelope",
            Self::Law => "LawEnvelope",
            Self::Physical => "PhysicalEnvelope",
            Self::Gate => "GateEnvelope",
        }
    }

    /// Concise role summary for generated maps.
    pub const fn summary(self) -> &'static str {
        match self {
            Self::Static => "Static repository constitution, DAG, axioms, and generated maps",
            Self::Law => "Algebraic semilattice, taint differential, DST, and fuzzing laws",
            Self::Physical => {
                "Miri provenance, zero-alloc, C-ABI/CTest, OS I/O, and memory budgets"
            }
            Self::Gate => "Fail-closed spec, topology, package, overlay, and transport gates",
        }
    }
}

/// Five adjacent verification intervals on the circular epistemology ring
/// (`Human <-> Envelope <-> System(R0/R1/R2) <-> Physical`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CircularSegment {
    /// Segment 1: Human specification sovereignty, `.lmnk` canonical syntax, licensing, frozen archives.
    HumanEnvelope,
    /// Segment 2: Static envelope enforcement over System crates (`DAG`, `EA-01..05`, `forbid(unsafe_code)`).
    EnvelopeSystem,
    /// Segment 3: Pure abstraction-to-interpretation layer (`Lv.0..=Lv.2` <-> `spec`/`runtime`/`ffi`/`adapters`).
    R0R1,
    /// Segment 4: Non-Definition of Realization abstract port contracts (`R1` ports <-> `R2` projections).
    R1R2,
    /// Segment 5: Real OS, crypto, loopback socket, process, C11/C++20, and hardware boundaries.
    R2Physical,
}

impl CircularSegment {
    /// Exhaustive ordered list of all 5 adjacent circular verification segments.
    pub const ALL: [Self; 5] = [
        Self::HumanEnvelope,
        Self::EnvelopeSystem,
        Self::R0R1,
        Self::R1R2,
        Self::R2Physical,
    ];

    /// 1-based ring segment ordinal (`1..=5`).
    pub const fn ordinal(self) -> u8 {
        match self {
            Self::HumanEnvelope => 1,
            Self::EnvelopeSystem => 2,
            Self::R0R1 => 3,
            Self::R1R2 => 4,
            Self::R2Physical => 5,
        }
    }

    /// Canonical interval label for generated maps.
    pub const fn label(self) -> &'static str {
        match self {
            Self::HumanEnvelope => "Human <-> Envelope",
            Self::EnvelopeSystem => "Envelope <-> System",
            Self::R0R1 => "R0 <-> R1",
            Self::R1R2 => "R1 <-> R2",
            Self::R2Physical => "R2 <-> Physical",
        }
    }

    /// Concise description of the boundary verified by this interval.
    pub const fn summary(self) -> &'static str {
        match self {
            Self::HumanEnvelope => {
                "Human specs, licensing, frozen archives, excisions, and map fidelity"
            }
            Self::EnvelopeSystem => {
                "Workspace DAG, Law R2/R3 = 0, EA-01..05, unsafe/declassify guards"
            }
            Self::R0R1 => {
                "Lacuna/kernel/container laws, 4 root domains, non-interference, C-ABI, adapters"
            }
            Self::R1R2 => {
                "Abstract capability ports (RawSlotStore/Cipher/ACL/Blob), release, paged parity"
            }
            Self::R2Physical => {
                "Atomic FS, OS crypto, numeric loopback, System32 ACL, CTest, hardware budgets"
            }
        }
    }
}

/// Where and when an invariant obligation is verified.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionCadence {
    /// Enforced automatically on every PR/push in GitHub Actions CI.
    EveryCi,
    /// Enforced in CI plus continuous or manual fuzzing.
    CiAndFuzz,
    /// Enforced in CI for pure-CPU proofs plus manual local GPU hardware E2E verification.
    CiPlusLocalGpu,
}

impl ExecutionCadence {
    /// Human-readable Markdown badge label for this cadence.
    pub const fn label(self) -> &'static str {
        match self {
            Self::EveryCi => "Every CI",
            Self::CiAndFuzz => "CI + Fuzz",
            Self::CiPlusLocalGpu => "CI + Local GPU E2E",
        }
    }
}

/// Coverage classification for one verification dimension in the 6-column matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoverageState {
    /// Backed by at least one live, verified anchor.
    Covered,
    /// Structurally inapplicable for this invariant (e.g., Miri on `std::fs` or C-ABI on runtime).
    NotApplicable,
    /// Known verification gap (`Lacuna`) tracked explicitly for future closure.
    Gap,
}

/// Explicit 6-column verification coverage matrix for an invariant obligation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoverageMatrix {
    /// Deterministic unit or integration tests (`cargo test`).
    pub unit_integ: CoverageState,
    /// Randomized deterministic simulation tests (`whole_view_dst.rs` + shrinker).
    pub dst: CoverageState,
    /// Structure-aware or raw `cargo-fuzz` harness (`fuzz/fuzz_targets/`).
    pub fuzz: CoverageState,
    /// Strict-provenance Miri check (`liminal`/`kernel`/`core`/`ffi`).
    pub miri: CoverageState,
    /// Native C11/C++20 C-ABI header check and CTest smoke suite.
    pub c_abi: CoverageState,
    /// Static `xtask` envelope gate or GitHub Actions CI workflow gate.
    pub ci_static: CoverageState,
}

/// Typed, machine-verifiable anchor linking an invariant to a concrete repository artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerificationAnchor {
    /// Rust `#[test]` function verified by file existence, symbol match, and non-ignored status.
    RustTest {
        /// Repository-relative POSIX path to the `.rs` file.
        file: &'static str,
        /// Exact test function name (`fn <fn_name>(`).
        fn_name: &'static str,
        /// Whether `#[ignore]` is explicitly permitted on this anchor (default `false`).
        allow_ignored: bool,
    },
    /// Named static gate inside `xtask`.
    XtaskGate {
        /// Gate identifier verified against `xtask`'s registered gate set.
        gate_id: &'static str,
        /// Implementing source file for relative Markdown linking.
        file: &'static str,
    },
    /// Named CI job ID inside `.github/workflows/ci.yml`.
    CiJob {
        /// Exact YAML job key under `jobs:` in `.github/workflows/ci.yml`.
        job_id: &'static str,
    },
    /// `cargo-fuzz` target file under `fuzz/fuzz_targets/`.
    FuzzTarget {
        /// Repository-relative POSIX path to the fuzz target `.rs` file.
        file: &'static str,
    },
    /// CTest `add_test(NAME <name> ...)` target inside a `CMakeLists.txt`.
    CTest {
        /// Repository-relative POSIX path to the `CMakeLists.txt`.
        cmake_file: &'static str,
        /// Exact CTest test name.
        test_name: &'static str,
    },
    /// Local GPU/hardware E2E benchmark harness (verified for file existence; manual execution).
    LocalHardwareE2E {
        /// Repository-relative POSIX path to the harness source file.
        file: &'static str,
        /// Concise description of the hardware proof.
        proof_label: &'static str,
    },
}

const fn t(file: &'static str, fn_name: &'static str) -> VerificationAnchor {
    VerificationAnchor::RustTest {
        file,
        fn_name,
        allow_ignored: false,
    }
}
const fn g(gate_id: &'static str, file: &'static str) -> VerificationAnchor {
    VerificationAnchor::XtaskGate { gate_id, file }
}
const fn ci(job_id: &'static str) -> VerificationAnchor {
    VerificationAnchor::CiJob { job_id }
}
const fn fz(file: &'static str) -> VerificationAnchor {
    VerificationAnchor::FuzzTarget { file }
}
const fn ct(cmake_file: &'static str, test_name: &'static str) -> VerificationAnchor {
    VerificationAnchor::CTest {
        cmake_file,
        test_name,
    }
}
const fn gpu(file: &'static str, proof_label: &'static str) -> VerificationAnchor {
    VerificationAnchor::LocalHardwareE2E { file, proof_label }
}

/// One top-level architectural invariant obligation in the Static Verification Envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvariantObligation {
    /// Stable short identifier (`INV-01`..`INV-23`).
    pub id: &'static str,
    /// Stable short kebab-case ASCII slug for human readability alongside [`Self::id`].
    pub slug: &'static str,
    /// Concise title of the invariant.
    pub title: &'static str,
    /// Owning layer or scope label.
    pub scope: &'static str,
    /// Primary deterministic Envelope branch owning this invariant.
    pub branch: EnvelopeBranch,
    /// Primary adjacent circular ring segment verified by this invariant.
    pub segment: CircularSegment,
    /// One-line observable symptom when this invariant breaks (for rapid fault reverse-lookup).
    pub failure_symptom: &'static str,
    /// Execution cadence separating automated CI from manual hardware proofs.
    pub cadence: ExecutionCadence,
    /// Explicit 6-column coverage state (`COVERED` / `N/A` / `GAP`).
    pub coverage: CoverageMatrix,
    /// Typed anchors machine-checked by `xtask/src/gates/verification.rs`.
    pub anchors: &'static [VerificationAnchor],
}

const C: CoverageState = CoverageState::Covered;
const NA: CoverageState = CoverageState::NotApplicable;

macro_rules! inv {
    {
        $id:expr, $slug:expr, $title:expr, $scope:expr,
        $br:ident / $seg:ident, $cad:ident,
        [$u:expr, $d:expr, $f:expr, $m:expr, $ca:expr, $s:expr],
        $symptom:expr,
        [$($anchor:expr),* $(,)?] $(,)?
    } => {
        InvariantObligation {
            id: $id,
            slug: $slug,
            title: $title,
            scope: $scope,
            branch: EnvelopeBranch::$br,
            segment: CircularSegment::$seg,
            failure_symptom: $symptom,
            cadence: ExecutionCadence::$cad,
            coverage: CoverageMatrix {
                unit_integ: $u, dst: $d, fuzz: $f, miri: $m, c_abi: $ca, ci_static: $s,
            },
            anchors: &[$($anchor),*],
        }
    };
}

const G_DAG: &str = "xtask/src/gates/dag.rs";
const G_PASS: &str = "xtask/src/gates/passport.rs";
const G_TREE: &str = "xtask/src/gates/tree_audit.rs";
const G_WF: &str = "xtask/src/gates/workflow_audit.rs";
const G_MOD: &str = "xtask/src/gates/mod.rs";
const G_VER: &str = "xtask/src/gates/verification.rs";
const G_INT: &str = "xtask/src/gates/integrity_audit.rs";
const G_PUR: &str = "xtask/src/gates/purity.rs";
const G_AX: &str = "xtask/src/gates/axioms.rs";
const G_AX_EA04: &str = "xtask/src/gates/axioms_ea04.rs";
const G_CON: &str = "xtask/src/gates/constitution.rs";
const G_CHP: &str = "xtask/src/gates/c_header_parity.rs";
const G_WIRE: &str = "xtask/src/gates/wire_audit.rs";
const G_BC: &str = "xtask/src/gates/boundary_coverage.rs";
const G_EXC: &str = "xtask/src/gates/excisions.rs";
const G_ALW: &str = "xtask/src/gates/allowlist.rs";
const G_DEAD: &str = "xtask/src/gates/dead_audit.rs";
const F_LIM_AX: &str = "substrate/abstraction/liminal/src/axiom.rs";
const F_LIM_PU: &str = "substrate/abstraction/liminal/src/pulse.rs";
const F_KRN_ZA: &str = "substrate/abstraction/kernel/tests/zero_alloc.rs";
const F_KRN_DN: &str = "substrate/abstraction/kernel/tests/domain_neutral_scenarios.rs";
const F_KRN_TD: &str = "substrate/abstraction/kernel/tests/kernel_taint_diff.rs";
const F_COR_ZA: &str = "substrate/abstraction/core/tests/zero_alloc_and_bench.rs";
const F_COR_FI: &str = "substrate/abstraction/core/tests/container_fault_injection.rs";
const F_FFI_PA: &str = "substrate/interpretation/ffi/tests/ffi_parity_and_adversarial.rs";
const F_FFI_ZA: &str = "substrate/interpretation/ffi/tests/zero_alloc.rs";
const F_FFI_AD: &str = "substrate/interpretation/ffi/tests/ffi_abi_diff.rs";
const F_RT_ZA: &str = "substrate/interpretation/runtime/tests/zero_alloc.rs";
const F_RT_RB: &str = "substrate/interpretation/runtime/tests/resource_budget_checks.rs";
const F_RT_DST: &str = "substrate/interpretation/runtime/tests/whole_view_dst.rs";
const F_RT_NI: &str = "substrate/interpretation/runtime/tests/side_channel_non_interference.rs";
const F_RT_LC: &str = "substrate/interpretation/runtime/tests/runtime_lifecycle.rs";
const F_RT_IN: &str = "substrate/interpretation/runtime/tests/runtime_integration.rs";
const F_RT_OV: &str = "substrate/interpretation/runtime/tests/ephemeral_overlay.rs";
const F_RT_BRK: &str = "substrate/interpretation/runtime/src/broker.rs";
const F_LLM_E2E: &str = "adapters/llm/tests/runtime_adapter_e2e.rs";
const F_LLM_SB: &str = "adapters/llm/tests/slot_cache_broker_e2e.rs";
const F_LLM_SC: &str = "adapters/llm/tests/secret_confinement.rs";
const F_LLM_CT: &str = "adapters/llm/src/contour.rs";
const F_LLM_DG: &str = "adapters/llm/src/diagnostics.rs";
const F_LLM_SK: &str = "adapters/llm/src/sketcher.rs";
const F_CDC_SC: &str = "substrate/interpretation/codec/src/spec_compiler.rs";
const F_CDC_PK: &str = "substrate/interpretation/codec/src/package_tests.rs";
const F_CDC_SS: &str = "substrate/interpretation/codec/tests/slot_seal_e2e.rs";
const F_FS_SL: &str = "platform/fs/src/slot_store.rs";
const F_CRY_LB: &str = "platform/crypto/src/lib.rs";
const F_NET_EP: &str = "platform/net/src/endpoint.rs";
const F_CLI_E2E: &str = "apps/liminika/cli/tests/cli_e2e.rs";
const F_KIT_E2E: &str = "apps/liminika/kit/tests/kit_facades_e2e.rs";
const F_KIT_VC: &str = "apps/liminika/kit/tests/verify_conformance_controls.rs";
const F_LLA_FI: &str = "apps/liminika/llama/tests/fault_injection_and_confinement.rs";
const F_LLA_E2E: &str = "apps/liminika/llama/tests/e2e_adversarial_confinement.rs";
const F_LLA_SA: &str = "apps/liminika/llama/tests/stream_arbiter_pipeline.rs";
const F_LLA_LS: &str = "apps/liminika/llama/tests/loopback_socket.rs";
const F_GPU_E2E: &str = "archive/eval/candle_eval/src/bin/full_stack_e2e.rs";
const F_FFI_CMK: &str = "ffi/tests/CMakeLists.txt";

/// Top-level invariant obligation ledger (`23` obligations).
pub const INVARIANT_OBLIGATIONS: &[InvariantObligation] = &[
    inv! {
        "INV-01", "dag-zero-dep",
        "Unidirectional 5-Tier (R0/R1/R2) Workspace DAG & Core Zero-Ext Purity", "Workspace",
        Static / EnvelopeSystem, EveryCi, [C, NA, NA, NA, NA, C],
        "Core crate depends on adapter/external crate, or reverse layer edge appears in Cargo.toml/Cargo.lock.",
        [
            g("dag", G_DAG), g("passport", G_PASS), g("boundary_roles", G_DAG),
            g("relative_topology", G_DAG), g("sub_manifests", G_TREE),
            t(G_MOD, "workspace_crate_specs_have_unique_ids_and_valid_dag_references"),
            t(G_MOD, "positive_and_negative_controls_for_default_deny_capabilities_and_relative_topology"),
            t(G_PASS, "positive_and_negative_controls_for_passports_and_virtual_adapters"),
            ci("hygiene-and-arch-check"), ci("license-ip-gate"),
        ]
    },
    inv! {
        "INV-02", "permissive-no-copyleft",
        "Strict Permissive Licensing & Copyleft Prohibition", "Supply Chain",
        Static / HumanEnvelope, EveryCi, [C, NA, NA, NA, NA, C],
        "Copyleft license token, unapproved crates.io dependency, or RustSec advisory enters root or eval lockfiles.",
        [
            g("copyleft", G_VER),
            t(G_VER, "positive_control_copyleft_scanner_rejects_injected_non_permissive_keywords"),
            ci("license-ip-gate"),
        ]
    },
    inv! {
        "INV-03", "frozen-archives",
        "Frozen Archive Immutability (11 files across 5 paths)", "Repository",
        Static / HumanEnvelope, EveryCi, [C, NA, NA, NA, NA, C],
        concat!(
            "Any byte changes inside CITATION.cff, docs/paper/, archive/fixtures/, ",
            "archive/eval/benchmarks.md, or adapters/llm/src/pooling/startup_prior_probes.txt."
        ),
        [
            g("frozen_archive_integrity", G_INT), g("citation_cff_schema", G_INT),
            t(G_INT, "positive_and_negative_controls_for_frozen_sha256_vectors"),
            t(G_INT, "positive_and_negative_controls_for_citation_cff_schema"),
            ci("license-ip-gate"), ci("hygiene-and-arch-check"),
        ]
    },
    inv! {
        "INV-04", "no-std-zero-float-wasm",
        "`#![no_std]`, Zero-Float, Zero-std::fs, and 11-Crate WASM Portability", "Lv.0..=Lv.3 + Adapters + AppShell",
        Static / EnvelopeSystem, EveryCi, [C, NA, NA, NA, NA, C],
        "Float literal/type, std::fs import, or non-WASM API leaks into substrate/ or adapters/ crates.",
        [
            g("purity", G_PUR), g("default_deny_capabilities", G_DAG), g("envelope_axioms", G_AX),
            t(G_MOD, "lexical_hardening_narrows_phase_field_catches_braced_fs_and_fails_closed_on_missing_map"),
            t(G_MOD, "positive_and_negative_controls_for_boundary_role_topology_and_std_net_air_gap"),
            ci("rust-check-matrix"), ci("msrv-check"),
        ]
    },
    inv! {
        "INV-05", "forbid-unsafe-ffi-miri",
        "18/19 `#![forbid(unsafe_code)]` & Audited FFI Pointer Provenance", "Workspace + FFI",
        Physical / EnvelopeSystem, EveryCi, [C, NA, NA, C, C, C],
        "Unapproved unsafe block appears outside substrate/interpretation/ffi or FFI exhibits UB/aliasing under Miri.",
        [
            g("unsafe_boundary", G_CON), g("envelope_axioms", G_AX),
            t(G_CON, "positive_and_negative_controls_for_unsafe_constitution_and_allow_gate"),
            t(F_FFI_PA, "uninit_outputs_and_overlapping_pointers_are_sound_under_miri"),
            ci("miri"),
        ]
    },
    inv! {
        "INV-06", "wire-pod-zero-alloc",
        "Power-of-Four Wire POD Layout & Zero-Heap-Allocation Hot Path", "Lv.0..=Lv.2 + FFI",
        Physical / R0R1, EveryCi, [C, NA, NA, C, C, C],
        "BoundaryPulse/POD layout drifts or hot-path kernel/core/FFI performs any heap allocation.",
        [
            t(F_LIM_PU, "boundary_pulse_layout_has_zero_implicit_padding_and_tail_reserve"),
            t(F_KRN_ZA, "scenario_d_step_kernel_performs_strictly_zero_heap_allocations"),
            t(F_COR_ZA, "test4_lv1_to_lv2_pipeline_and_state_banks_perform_zero_heap_allocations"),
            t(F_FFI_ZA, "all_c_abi_exports_allocate_zero_bytes_on_happy_and_error_paths"),
            t(F_RT_ZA, "nominal_single_space_resident_turn_and_disabled_abort_allocate_zero_bytes"),
            t(F_RT_RB, "pod_wire_and_telemetry_size_budgets"),
        ]
    },
    inv! {
        "INV-07", "lacuna-clearance-mint",
        "Lossless Lacuna Semilattice & Affine Clearance Mint Confinement", "Lv.0..=Lv.1",
        Law / R0R1, EveryCi, [C, NA, NA, C, NA, C],
        "Lacuna folding loses exterior/fault state or Clearance::mint_verified is invoked outside axiom/junction.",
        [
            g("clearance_confinement", G_PUR),
            t(F_LIM_AX, "lacuna_fold_lossless_satisfies_bounded_join_semilattice_laws"),
            t(F_LIM_AX, "contact_proof_gating_and_downward_relaxation_preserve_invariants"),
        ]
    },
    inv! {
        "INV-08", "taint-triad-confinement",
        "Three-Way Turn-Taint Triad & Monotonic Egress Confinement", "Lv.1 + Runtime + FFI + LLM",
        Law / R0R1, CiAndFuzz, [C, C, C, C, C, C],
        "SECRET + UNTRUSTED_IN + EGRESS_SINK grants Action/Commit clearance or bypasses recall taint.",
        [
            t(F_KRN_DN, "scenario_a_system_control_secret_isolation_and_egress_guard"),
            t(F_KRN_TD, "inv08_kernel_taint_independent_reference_differential_sweep"),
            t(F_RT_DST, "dst_taint_confinement_check"),
            t(F_FFI_PA, "category7_egress_blocked_clearance_counts_stay_zero_in_ffi_decision"),
            t(F_LLM_E2E, "paged_llm_recalled_secret_memory_triggers_triad_veto_on_egress"),
            t(F_LLM_SC, "persistent_lmnkl_trace_bank_vetoes_egress_after_slot_eviction"),
            fz("fuzz/fuzz_targets/kernel_taint_diff.rs"),
        ]
    },
    inv! {
        "INV-09", "public-non-interference",
        "PublicOnly Side-Channel Non-Interference (Telemetry, Warm-Pool, WholeView)", "Lv.3 Runtime",
        Law / R0R1, EveryCi, [C, C, NA, NA, NA, C],
        "Confined/secret space churn alters any bit of PublicOnly WholeView, public_macro_epoch, or portable pulses.",
        [
            t(F_RT_NI, "static_secret_and_local_only_space_must_not_leak_to_portable_topology_view"),
            t(F_RT_NI, "public_whole_view_blocks_secret_space_inspection_and_shares_physical_axis_headroom"),
            t(F_RT_DST, "dst_non_interference_check"),
            t(F_RT_DST, "dst_non_interference_positive_control"),
            t(F_LLM_SC, "egress_blocked_outcome_metadata_paired_run_zero_leak"),
            t(F_LLM_SC, "slot_cache_partition_isolation_and_path_sanitized_errors"),
            t(F_RT_NI, "public_path_zero_touch_deterministic_iteration_invariance_0_vs_256_local_only"),
            t(F_LLM_SC, "public_sketch_index_and_packer_zero_touch_0_vs_256_confined_items"),
            t(F_KIT_VC, "pillar2_builtin_targets_hit_count_guard_proves_non_vacuous_execution"),
            t(F_KIT_VC, "upward_llama_bridge_target_hit_counts_and_suite_determinism"),
            g("declassify_constitution", G_CON),
            t(G_CON, "positive_and_negative_controls_for_declassify_constitution_and_security_errors"),
        ]
    },
    inv! {
        "INV-10", "paged-unpaged-parity",
        "Bit-Exact Paged vs Unpaged State & Epoch Parity (0.000000 Drift)", "Runtime + Platform + LLM",
        Law / R1R2, CiPlusLocalGpu, [C, C, NA, NA, NA, C],
        "Cold eviction/reload diverges from RAM LRU hit in pulses, absence ticks, epoch headers, or GPU logits.",
        [
            t(F_RT_LC, "flagless_freeze_unstepped_guard_and_ram_vs_store_reload_bit_exact_parity"),
            t(F_RT_DST, "dst_parity_verifier"),
            t(F_RT_DST, "dst_fault_injection_lru_metamorphic_cold_restart_and_hit_count_guard"),
            t(F_KIT_E2E, "real_disk_lmnkl_v1_epoch_reload_matches_ram_lru_hit_bit_exact"),
            gpu(F_GPU_E2E, "Proof 1 Paged vs Unpaged 0.000000 parity"),
        ]
    },
    inv! {
        "INV-11", "turn-rollback-atomicity",
        "Transactional Turn Rollback on Slot-Hook & Store I/O Faults", "Lv.3 Runtime",
        Gate / R1R2, EveryCi, [C, C, NA, NA, NA, C],
        "Failed turn leaves partial child epochs, clock advances, telemetry latches, or lost dirty state.",
        [
            t(F_RT_LC, "partial_sibling_failure_rolls_back_earlier_child_epochs_and_telemetry"),
            t(F_RT_IN, "pager_slot_hook_failure_rolls_back_cold_miss_and_preserves_dirty_cache_hit"),
            t(F_RT_DST, "dst_rollback_invariant_check"),
        ]
    },
    inv! {
        "INV-12", "epoch-clock-timeless",
        "Two-Axis Epoch Clocks, NTP Rollback Safety & Timeless Immutability", "Lv.3 Runtime",
        Law / R0R1, EveryCi, [C, C, NA, NA, NA, C],
        "Timeless epoch advances, backward wall-clock panics/underflows, or nominal turn double-steps local_epoch.",
        [
            t(F_RT_LC, "two_axis_clock_phase_counterexamples_and_ntp_rollback_3week_sleep"),
            t(F_RT_LC, "runtime_nominal_skips_timeless_problem_reevaluates_once_and_drives_banks_and_whole_view"),
            t(F_RT_IN, "test6_time_axis_boundary_conditions_rollback_huge_sleep_and_disabled"),
        ]
    },
    inv! {
        "INV-13", "broker-focus-quarantine",
        "Single-Broker Asymmetric Contention, Focus Floor & Bounded Quarantine", "Runtime + LLM Adapter",
        Gate / R0R1, EveryCi, [C, C, NA, NA, NA, C],
        concat!(
            "Focused accuracy floor degrades before unfocused suspend, ",
            "cross-axis thrashing occurs, or broken slot spuriously wakes."
        ),
        [
            t(F_RT_BRK, "unfocused_must_suspend_takes_priority_over_focused_elastic_eviction"),
            t(F_RT_DST, "dst_broker_protection_check"),
            t(F_LLM_SB, "broker_client_quarantined_suspend_must_not_spurious_wake_after_tick_7"),
            t(F_LLM_SB, "paged_llm_runtime_arbitrates_llm_broker_client_via_recency_view_without_borrow_conflict"),
        ]
    },
    inv! {
        "INV-14", "lmnk-detach-idempotence",
        "Canonical .lmnk Detach-Local Idempotence & public_base_crc32 Invariance", "Spec + Runtime + Fuzz",
        Gate / HumanEnvelope, CiAndFuzz, [C, NA, C, NA, NA, C],
        "Canonical re-render changes AST/CRC32 or detach_local leaks local_only nodes into portable blueprint.",
        [
            t(F_CRY_LB, "test_lmnkp_detach_local_preserves_public_base_crc32_and_seals_immutable_resources"),
            t(F_CDC_SC, "lmnk_metamorphic_canonical_and_local_order_invariance"),
            fz("fuzz/fuzz_targets/lmnk_spec.rs"), ci("spec-validation"),
        ]
    },
    inv! {
        "INV-15", "local-store-integrity",
        "Confined Local .lmnkl/.lmnkc Integrity, Symlink Rejection & Atomic Writes", "Runtime + Platform + LLM + Fuzz",
        Physical / R2Physical, CiAndFuzz, [C, NA, C, NA, NA, C],
        concat!(
            "Path traversal/symlink escapes confinement, torn write corrupts target, or ",
            "corrupt .lmnkl/.lmnkc loads without failing closed."
        ),
        [
            t(F_FS_SL, "local_state_store_cleans_stale_tmp_and_preserves_target_on_rename_error"),
            t(F_FS_SL, "corrupt_quarantine_refuses_symlink_reparse_or_directory_destination"),
            t(F_COR_FI, "lmnkc_container_torn_write_bitrot_and_zero_truncation_fail_closed"),
            t(F_CDC_SS, "lmnkl_state_store_torn_write_bitrot_and_atomic_rollback_recovery"),
            t(F_CDC_SS, "confidential_lmnkl_downgrade_barrier_integration_roundtrip"),
            fz("fuzz/fuzz_targets/lmnkl_state.rs"), fz("fuzz/fuzz_targets/lmnkc_container.rs"),
        ]
    },
    inv! {
        "INV-16", "lmnkp-package-sealing",
        "Portable .lmnkp Three-Stage Rejection & Cryptographic Sealing", "Runtime + Platform + CLI + Fuzz",
        Gate / R1R2, CiAndFuzz, [C, NA, C, NA, NA, C],
        "Local-only state smuggles into .lmnkp, ZIP flags mismatch, or tampered payload passes BLAKE3/Ed25519 verify.",
        [
            t(F_CDC_PK, "test_lmnkp_three_stage_hard_reject_and_path_guard"),
            t(F_CDC_PK, "lmnkp_package_torn_write_bitrot_and_truncation_fail_closed"),
            t(F_CLI_E2E, "cli_check_inspect_pack_verify_across_all_example_blueprints"),
            t(F_CLI_E2E, "cli_init_pack_and_verify_simulate_e2e_text_and_json"),
            t(F_CLI_E2E, "cli_verify_simulate_ddmin_shrinks_real_unfold_fault_to_minimal_counterexample"),
            t(F_CLI_E2E, "lmnkp_public_seal_rejects_host_path_fragment_and_passes_clean_package"),
            fz("fuzz/fuzz_targets/lmnkp_package.rs"), ci("spec-validation"),
        ]
    },
    inv! {
        "INV-17", "ffi-c-abi-parity",
        "C11/C++20 C-ABI (0x0000_0B00) Rust Parity & UB Freedom", "Lv.3 FFI + C/C++",
        Physical / R2Physical, CiAndFuzz, [C, NA, C, C, C, C],
        "C/C++ header layout drifts from Rust ABI, FFI decision diverges from Rust kernel, or sanitizer/CTest fails.",
        [
            g("c_header_parity", G_CHP),
            t(G_CHP, "live_c_header_matches_rust_wire_consts_1_to_1_and_catches_drift"),
            t(F_FFI_PA, "kernel_exports_match_rust_bit_exact_and_reject_adversarial_inputs"),
            g("wire_audit", G_WIRE),
            t(G_WIRE, "positive_and_negative_controls_for_layout_contract2_c_structs_layout_and_reserved"),
            t(F_FFI_AD, "inv17_ffi_c_abi_export_differential_and_adversarial_sweep"),
            fz("fuzz/fuzz_targets/ffi_abi_diff.rs"),
            ct(F_FFI_CMK, "liminika_c_abi_smoke_test"),
            ct(F_FFI_CMK, "liminika_c_abi_adversarial_test"),
            ct(F_FFI_CMK, "liminika_c_abi_shared_smoke_test"),
            ct(F_FFI_CMK, "liminika_c_abi_shared_adversarial_test"),
            ct(F_FFI_CMK, "liminika_python_ffi_adversarial_test"),
            ct("ffi/examples/CMakeLists.txt", "lmnk_minimal_kernel_example_test"),
            ci("cpp-build-matrix"), ci("miri"),
        ]
    },
    inv! {
        "INV-18", "adapter-feature-sidecar",
        "Adapter --no-default-features Isolation & .lmnkc-Free Sidecar Path", "Adapter LLM",
        Static / R0R1, EveryCi, [C, NA, NA, NA, NA, C],
        concat!(
            "Runtime/platform symbols leak into feature-off liminika-llm build ",
            "or sidecar contour requires calibration cache."
        ),
        [
            g("adapter_feature_isolation", G_DAG),
            t(F_LLM_CT, "projects_nominal_unobserved_gap_clock_drift_tensions_veto_and_egress_without_calibration"),
            t(F_LLM_E2E, "single_ssot_runtime_unifies_sidecar_contour_timeless_consultation_and_deep_steerer"),
            t(F_LLM_E2E, "sidecar_turn_runs_without_lmnkc_with_parity_taint_and_non_interference"),
            ci("rust-check-matrix"),
        ]
    },
    inv! {
        "INV-19", "zero-device-mem-ram-dedup",
        "Zero-Device-Memory Space Scaling & Shared-Model RAM Deduplication", "Runtime + LLM Adapter",
        Physical / R2Physical, CiPlusLocalGpu, [C, NA, NA, NA, NA, C],
        "Additional spaces grow GPU device-memory footprint or duplicate Arc<CalibrationProfile> profiles in RAM.",
        [
            t(F_RT_IN, "test1_4096_space_on_demand_paging_budget_and_trust_boundary"),
            t(F_LLM_SB, "shared_arc_calibration_deduplicates_model_profile_across_512_spaces"),
            t(F_RT_RB, "scale_4096_spaces_graph_and_observer_index_ram_budgets"),
            t(F_LLM_E2E, "sidecar_turn_runs_without_lmnkc_with_parity_taint_and_non_interference"),
            gpu(F_GPU_E2E, "Proof 2 flat +0 MiB GPU memory delta and 3.94x RAM dedup"),
        ]
    },
    inv! {
        "INV-20", "envelope-self-integrity",
        concat!(
            "Verification Envelope Self-Integrity ",
            "(Zero Unauthorized #[ignore] & Tool Contracts)"
        ), "Envelope (xtask + CI)",
        Static / EnvelopeSystem, EveryCi, [C, C, NA, NA, NA, C],
        "Test silently skipped via #[ignore], anchor rots, map goes stale, or CI drops cargo-deny/miri/lychee.",
        [
            g("verification_envelope", G_VER), g("envelope_axioms", G_AX),
            t(G_AX, "adversarial_positive_and_negative_controls_for_rust_ir_and_axioms_ea01_ea03_ea05"),
            t(G_AX_EA04, "adversarial_positive_and_negative_controls_for_axiom_ea04"),
            g("tree_audit", G_TREE), g("workflow_audit", G_WF), g("boundary_coverage", G_BC),
            g("excisions", G_EXC),
            g("allowlist_audit", G_ALW), g("design_rationale_freshness", G_ALW),
            t(G_ALW, "static_zero_use_enforcement_detects_unused_capabilities_and_deps_and_accepts_live_uses"),
            t(G_ALW, "semantic_exception_fk_join_rejects_ghost_symbol_and_cap_overflow"),
            t(G_ALW, "design_rationale_fk_join_catches_broken_links_and_unknown_ids_with_zero_false_positives"),
            t(G_ALW, "shadow_conformance_fk_join_catches_unknown_inv_target_and_doc_drift"),
            t(G_EXC, "positive_and_negative_controls_for_three_layer_tombstone_gate_and_why_locus"),
            t(G_WIRE, "positive_and_negative_controls_for_wire_contract1_flags_c_errs_and_pod_direction"),
            t(G_DEAD, "positive_and_negative_controls_for_three_bucket_dead_audit"),
            t(G_BC, "positive_and_negative_controls_for_error_variants_and_c_err_macros"),
            t(G_TREE, "positive_and_negative_controls_for_tree_size_ext_git_and_root_audits"),
            t(G_WF, "positive_and_negative_controls_for_workflow_step_hygiene_and_windows_shell"),
            t(F_RT_DST, "dst_shrinker_positive_control_reduces_synthetic_failure"),
            t(F_KIT_VC, "pillar1_and_pillar4_broken_target_sensitivity_1_minimality_and_sanitized_reports"),
            ci("hygiene-and-arch-check"), ci("docs-check"),
        ]
    },
    inv! {
        "INV-21", "platform-liability-confinement",
        "Isolated Platform Liability, 3-Role Topology, std::net Air-Gap & Wire Confinement", "Envelope + Platform",
        Gate / R2Physical, EveryCi, [C, NA, NA, NA, NA, C],
        concat!(
            "Unclassified sub-manifest, relaxed eval deny.toml, std::net outside platform/net, ",
            "reverse edge from substrate/adapters to platform, or secret leak over loopback wire/KV latch."
        ),
        [
            g("boundary_roles", G_DAG), g("sub_manifests", G_TREE),
            t(G_TREE, "positive_and_negative_controls_for_isolated_workspace_four_way_lockstep"),
            t(G_MOD, "positive_and_negative_controls_for_boundary_role_topology_and_std_net_air_gap"),
            t(F_NET_EP, "accepts_strict_numeric_loopback_and_rejects_dns_lan_public_and_port_zero"),
            t(F_LLA_FI, "secret_canary_zero_leak_across_wire_errors_eventsink_and_kv_taint_latch"),
            t(F_LLA_FI, "slot_pinning_openai_permanent_taint_error_hygiene_and_cross_turn_isolation"),
            t(F_LLA_E2E, "full_stack_paired_run_secret_leak_stress_zero_bit_non_interference"),
            t(F_LLM_DG, "coalescing_event_ring_enforces_zero_bit_non_interference_and_bounded_dedup"),
            ci("license-ip-gate"), ci("rust-check-matrix"),
        ]
    },
    inv! {
        "INV-22", "sidecar-ood-and-fault-resilience",
        "Sidecar OOD Rejection, HTTP/SSE/JSON Fault Injection & 3-Stage Stream Arbiter Control",
        "Adapters + App Llama + Fuzz",
        Gate / R2Physical, CiAndFuzz, [C, NA, C, NA, NA, C],
        concat!(
            "OOD query bleeds across null floor, malformed HTTP/SSE/JSON panics or accepts ",
            "truncated stream/redirect, or PublicStreamArbiter/ConfinedStreamArbiter \
             bypasses Lv.1 arbitration / guard repack."
        ),
        [
            t(F_LLM_SK, "calibrated_index_rejects_ood_at_64_anchors_and_isolates_confined_items_bit_for_bit"),
            t(F_LLA_FI, "ten_fault_injection_scenarios_and_hit_count_guards_fail_closed"),
            t(F_LLA_SA, "three_stage_stream_arbiter_elevates_low_priority_guards_over_43_competing_facts"),
            t(F_LLA_SA, "core_non_bypass_control_proves_validated_topology_and_bound_drive_arbiter_action"),
            t(F_LLA_LS, "real_loopback_socket_enforces_connection_close_utf8_redirect_erase_abort_and_deadline"),
            fz("fuzz/fuzz_targets/llama_wire_parser.rs"), ci("rust-check-matrix"),
        ]
    },
    inv! {
        "INV-23", "ephemeral-overlay-confinement",
        "Ephemeral Overlay Confinement, Two-Plane BoundaryStrain & Heartbeat-Resistant Deviation Window",
        "Lv.3 Runtime + Platform",
        Gate / R0R1, EveryCi, [C, C, NA, NA, NA, C],
        concat!(
            "Unpromoted EphemeralOverlay leaks into PublicOnly WholeView / public_macro_epoch / ",
            "TopologyGraph hashes / .lmnkp, stale generational OverlayHandle aliases a reused slot, ",
            "delete_state leaves residue, or promotion bypasses Clearance<Commit>."
        ),
        [
            t(F_RT_OV, "deviation_window_survives_100_nominal_heartbeats_and_isolates_confined_turns"),
            t(F_RT_OV, "boundary_strain_two_plane_saturation_decay_and_zero_nominal_drift"),
            t(F_RT_OV, "ephemeral_overlay_lifecycle_non_interference_delete_state_and_commit_promotion"),
            t(F_RT_OV, "ephemeral_overlay_paged_vs_unpaged_deterministic_parity"),
            t(F_RT_DST, "dst_non_interference_check"),
            t(F_RT_OV, "unpromoted_ephemeral_overlay_writes_zero_bytes_into_lmnkp_package"),
            g("boundary_coverage", G_BC), ci("rust-check-matrix"),
        ]
    },
];
