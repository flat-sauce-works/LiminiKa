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

/// Top-level invariant obligation ledger (`23` obligations).
pub const INVARIANT_OBLIGATIONS: &[InvariantObligation] = &[
    InvariantObligation {
        id: "INV-01",
        slug: "dag-zero-dep",
        title: "Unidirectional 3-Tier Workspace DAG & Core Zero-Ext Purity",
        scope: "Workspace",
        branch: EnvelopeBranch::Static,
        segment: CircularSegment::EnvelopeSystem,
        failure_symptom: concat!(
            "Core crate depends on adapter/external crate, or reverse layer edge appears in ",
            "Cargo.toml/Cargo.lock."
        ),
        cadence: ExecutionCadence::EveryCi,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::NotApplicable,
            fuzz: CoverageState::NotApplicable,
            miri: CoverageState::NotApplicable,
            c_abi: CoverageState::NotApplicable,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::XtaskGate {
                gate_id: "dag",
                file: "xtask/src/gates/dag.rs",
            },
            VerificationAnchor::XtaskGate {
                gate_id: "passport",
                file: "xtask/src/gates/passport.rs",
            },
            VerificationAnchor::XtaskGate {
                gate_id: "boundary_roles",
                file: "xtask/src/gates/dag.rs",
            },
            VerificationAnchor::XtaskGate {
                gate_id: "relative_topology",
                file: "xtask/src/gates/dag.rs",
            },
            VerificationAnchor::XtaskGate {
                gate_id: "sub_manifests",
                file: "xtask/src/gates/tree_audit.rs",
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/mod.rs",
                fn_name: "workspace_crate_specs_have_unique_ids_and_valid_dag_references",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/mod.rs",
                fn_name: "positive_and_negative_controls_for_default_deny_capabilities_and_relative_topology",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/passport.rs",
                fn_name: "positive_and_negative_controls_for_passports_and_virtual_adapters",
                allow_ignored: false,
            },
            VerificationAnchor::CiJob {
                job_id: "hygiene-and-arch-check",
            },
            VerificationAnchor::CiJob {
                job_id: "license-ip-gate",
            },
        ],
    },
    InvariantObligation {
        id: "INV-02",
        slug: "permissive-no-copyleft",
        title: "Strict Permissive Licensing & Copyleft Prohibition",
        scope: "Supply Chain",
        branch: EnvelopeBranch::Static,
        segment: CircularSegment::HumanEnvelope,
        failure_symptom: concat!(
            "Copyleft license token, unapproved crates.io dependency, or RustSec advisory ",
            "enters root or eval lockfiles."
        ),
        cadence: ExecutionCadence::EveryCi,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::NotApplicable,
            fuzz: CoverageState::NotApplicable,
            miri: CoverageState::NotApplicable,
            c_abi: CoverageState::NotApplicable,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::XtaskGate {
                gate_id: "copyleft",
                file: "xtask/src/gates/verification.rs",
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/verification.rs",
                fn_name: "positive_control_copyleft_scanner_rejects_injected_non_permissive_keywords",
                allow_ignored: false,
            },
            VerificationAnchor::CiJob {
                job_id: "license-ip-gate",
            },
        ],
    },
    InvariantObligation {
        id: "INV-03",
        slug: "frozen-archives",
        title: "Frozen Archive Immutability (11 files across 5 paths)",
        scope: "Repository",
        branch: EnvelopeBranch::Static,
        segment: CircularSegment::HumanEnvelope,
        failure_symptom: concat!(
            "Any byte changes inside CITATION.cff, docs/paper/, archive/fixtures/, ",
            "archive/eval/benchmarks.md, or adapters/llm/src/pooling/startup_prior_probes.txt."
        ),
        cadence: ExecutionCadence::EveryCi,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::NotApplicable,
            fuzz: CoverageState::NotApplicable,
            miri: CoverageState::NotApplicable,
            c_abi: CoverageState::NotApplicable,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::XtaskGate {
                gate_id: "frozen_archive_integrity",
                file: "xtask/src/gates/integrity_audit.rs",
            },
            VerificationAnchor::XtaskGate {
                gate_id: "citation_cff_schema",
                file: "xtask/src/gates/integrity_audit.rs",
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/integrity_audit.rs",
                fn_name: "positive_and_negative_controls_for_frozen_sha256_vectors",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/integrity_audit.rs",
                fn_name: "positive_and_negative_controls_for_citation_cff_schema",
                allow_ignored: false,
            },
            VerificationAnchor::CiJob {
                job_id: "license-ip-gate",
            },
            VerificationAnchor::CiJob {
                job_id: "hygiene-and-arch-check",
            },
        ],
    },
    InvariantObligation {
        id: "INV-04",
        slug: "no-std-zero-float-wasm",
        title: "`#![no_std]`, Zero-Float, Zero-std::fs, and 8-Crate WASM Portability",
        scope: "Lv.0..=Lv.3 + Adapters",
        branch: EnvelopeBranch::Static,
        segment: CircularSegment::EnvelopeSystem,
        failure_symptom: concat!(
            "Float literal/type, std::fs import, or non-WASM API leaks into substrate/ or ",
            "adapters/ crates."
        ),
        cadence: ExecutionCadence::EveryCi,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::NotApplicable,
            fuzz: CoverageState::NotApplicable,
            miri: CoverageState::NotApplicable,
            c_abi: CoverageState::NotApplicable,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::XtaskGate {
                gate_id: "purity",
                file: "xtask/src/gates/purity.rs",
            },
            VerificationAnchor::XtaskGate {
                gate_id: "default_deny_capabilities",
                file: "xtask/src/gates/dag.rs",
            },
            VerificationAnchor::XtaskGate {
                gate_id: "envelope_axioms",
                file: "xtask/src/gates/axioms.rs",
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/mod.rs",
                fn_name: "lexical_hardening_narrows_phase_field_catches_braced_fs_and_fails_closed_on_missing_map",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/mod.rs",
                fn_name: "positive_and_negative_controls_for_boundary_role_topology_and_std_net_air_gap",
                allow_ignored: false,
            },
            VerificationAnchor::CiJob {
                job_id: "rust-check-matrix",
            },
            VerificationAnchor::CiJob {
                job_id: "msrv-check",
            },
        ],
    },
    InvariantObligation {
        id: "INV-05",
        slug: "forbid-unsafe-ffi-miri",
        title: "16/17 `#![forbid(unsafe_code)]` & Audited FFI Pointer Provenance",
        scope: "Workspace + FFI",
        branch: EnvelopeBranch::Physical,
        segment: CircularSegment::EnvelopeSystem,
        failure_symptom: concat!(
            "Unapproved unsafe block appears outside substrate/interpretation/ffi or FFI exhibits UB/aliasing ",
            "under Miri."
        ),
        cadence: ExecutionCadence::EveryCi,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::NotApplicable,
            fuzz: CoverageState::NotApplicable,
            miri: CoverageState::Covered,
            c_abi: CoverageState::Covered,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::XtaskGate {
                gate_id: "unsafe_boundary",
                file: "xtask/src/gates/unsafe_constitution.rs",
            },
            VerificationAnchor::XtaskGate {
                gate_id: "envelope_axioms",
                file: "xtask/src/gates/axioms.rs",
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/unsafe_constitution.rs",
                fn_name: "positive_and_negative_controls_for_unsafe_constitution_and_allow_gate",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/ffi/tests/ffi_parity_and_adversarial.rs",
                fn_name: "uninit_outputs_and_overlapping_pointers_are_sound_under_miri",
                allow_ignored: false,
            },
            VerificationAnchor::CiJob { job_id: "miri" },
        ],
    },
    InvariantObligation {
        id: "INV-06",
        slug: "wire-pod-zero-alloc",
        title: "Power-of-Four Wire POD Layout & Zero-Heap-Allocation Hot Path",
        scope: "Lv.0..=Lv.2 + FFI",
        branch: EnvelopeBranch::Physical,
        segment: CircularSegment::R0R1,
        failure_symptom: concat!(
            "BoundaryPulse/POD layout drifts or hot-path kernel/core/FFI performs any heap ",
            "allocation."
        ),
        cadence: ExecutionCadence::EveryCi,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::NotApplicable,
            fuzz: CoverageState::NotApplicable,
            miri: CoverageState::Covered,
            c_abi: CoverageState::Covered,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::RustTest {
                file: "substrate/abstraction/liminal/src/pulse.rs",
                fn_name: "boundary_pulse_layout_has_zero_implicit_padding_and_tail_reserve",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/abstraction/kernel/tests/zero_alloc.rs",
                fn_name: "scenario_d_step_kernel_performs_strictly_zero_heap_allocations",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/abstraction/core/tests/zero_alloc_and_bench.rs",
                fn_name: "test4_lv1_to_lv2_pipeline_and_state_banks_perform_zero_heap_allocations",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/ffi/tests/zero_alloc.rs",
                fn_name: "all_c_abi_exports_allocate_zero_bytes_on_happy_and_error_paths",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/zero_alloc.rs",
                fn_name: "nominal_single_space_resident_turn_and_disabled_abort_allocate_zero_bytes",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/resource_budget_checks.rs",
                fn_name: "pod_wire_and_telemetry_size_budgets",
                allow_ignored: false,
            },
        ],
    },
    InvariantObligation {
        id: "INV-07",
        slug: "lacuna-clearance-mint",
        title: "Lossless Lacuna Semilattice & Affine Clearance Mint Confinement",
        scope: "Lv.0..=Lv.1",
        branch: EnvelopeBranch::Law,
        segment: CircularSegment::R0R1,
        failure_symptom: concat!(
            "Lacuna folding loses exterior/fault state or Clearance::mint_verified is invoked ",
            "outside axiom/junction."
        ),
        cadence: ExecutionCadence::EveryCi,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::NotApplicable,
            fuzz: CoverageState::NotApplicable,
            miri: CoverageState::Covered,
            c_abi: CoverageState::NotApplicable,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::XtaskGate {
                gate_id: "clearance_confinement",
                file: "xtask/src/gates/purity.rs",
            },
            VerificationAnchor::RustTest {
                file: "substrate/abstraction/liminal/src/axiom.rs",
                fn_name: "lacuna_fold_lossless_satisfies_bounded_join_semilattice_laws",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/abstraction/liminal/src/axiom.rs",
                fn_name: "contact_proof_gating_and_downward_relaxation_preserve_invariants",
                allow_ignored: false,
            },
        ],
    },
    InvariantObligation {
        id: "INV-08",
        slug: "taint-triad-confinement",
        title: "Three-Way Turn-Taint Triad & Monotonic Egress Confinement",
        scope: "Lv.1 + Runtime + FFI + LLM",
        branch: EnvelopeBranch::Law,
        segment: CircularSegment::R0R1,
        failure_symptom: concat!(
            "SECRET + UNTRUSTED_IN + EGRESS_SINK grants Action/Commit clearance or bypasses ",
            "recall taint."
        ),
        cadence: ExecutionCadence::CiAndFuzz,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::Covered,
            fuzz: CoverageState::Covered,
            miri: CoverageState::Covered,
            c_abi: CoverageState::Covered,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::RustTest {
                file: "substrate/abstraction/kernel/tests/non_llm_domains.rs",
                fn_name: "scenario_a_system_control_secret_isolation_and_egress_guard",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/abstraction/kernel/tests/kernel_taint_diff.rs",
                fn_name: "inv08_kernel_taint_independent_reference_differential_sweep",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/whole_view_dst.rs",
                fn_name: "dst_taint_confinement_check",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/ffi/tests/ffi_error_matrix.rs",
                fn_name: "category7_egress_blocked_clearance_counts_stay_zero_in_ffi_decision",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "adapters/llm/tests/runtime_adapter_e2e.rs",
                fn_name: "paged_llm_recalled_secret_memory_triggers_triad_veto_on_egress",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "adapters/llm/tests/secret_confinement.rs",
                fn_name: "persistent_lmnkl_trace_bank_vetoes_egress_after_slot_eviction",
                allow_ignored: false,
            },
            VerificationAnchor::FuzzTarget {
                file: "fuzz/fuzz_targets/kernel_taint_diff.rs",
            },
        ],
    },
    InvariantObligation {
        id: "INV-09",
        slug: "public-non-interference",
        title: "PublicOnly Side-Channel Non-Interference (Telemetry, Warm-Pool, WholeView)",
        scope: "Lv.3 Runtime",
        branch: EnvelopeBranch::Law,
        segment: CircularSegment::R0R1,
        failure_symptom: concat!(
            "Confined/secret space churn alters any bit of PublicOnly WholeView, ",
            "public_macro_epoch, or portable pulses."
        ),
        cadence: ExecutionCadence::EveryCi,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::Covered,
            fuzz: CoverageState::NotApplicable,
            miri: CoverageState::NotApplicable,
            c_abi: CoverageState::NotApplicable,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/side_channel_non_interference.rs",
                fn_name: "static_secret_and_local_only_space_must_not_leak_to_portable_topology_view",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/side_channel_non_interference.rs",
                fn_name: "public_whole_view_blocks_secret_space_inspection_and_shares_physical_axis_headroom",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/whole_view_dst.rs",
                fn_name: "dst_non_interference_check",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/whole_view_dst.rs",
                fn_name: "dst_non_interference_positive_control",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "adapters/llm/tests/secret_confinement.rs",
                fn_name: "egress_blocked_outcome_metadata_paired_run_zero_leak",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "adapters/llm/tests/secret_confinement.rs",
                fn_name: "slot_cache_partition_isolation_and_path_sanitized_errors",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/side_channel_non_interference.rs",
                fn_name: "public_path_zero_touch_deterministic_iteration_invariance_0_vs_256_local_only",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "adapters/llm/tests/secret_confinement.rs",
                fn_name: "public_sketch_index_and_packer_zero_touch_0_vs_256_confined_items",
                allow_ignored: false,
            },
            VerificationAnchor::XtaskGate {
                gate_id: "declassify_constitution",
                file: "xtask/src/gates/confinement_constitution.rs",
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/confinement_constitution.rs",
                fn_name: "positive_and_negative_controls_for_declassify_constitution_and_security_errors",
                allow_ignored: false,
            },
        ],
    },
    InvariantObligation {
        id: "INV-10",
        slug: "paged-unpaged-parity",
        title: "Bit-Exact Paged vs Unpaged State & Epoch Parity (0.000000 Drift)",
        scope: "Runtime + Platform + LLM",
        branch: EnvelopeBranch::Law,
        segment: CircularSegment::R1R2,
        failure_symptom: concat!(
            "Cold eviction/reload diverges from RAM LRU hit in pulses, absence ticks, ",
            "epoch headers, or GPU logits."
        ),
        cadence: ExecutionCadence::CiPlusLocalGpu,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::Covered,
            fuzz: CoverageState::NotApplicable,
            miri: CoverageState::NotApplicable,
            c_abi: CoverageState::NotApplicable,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/runtime_lifecycle.rs",
                fn_name: "flagless_freeze_unstepped_guard_and_ram_vs_store_reload_bit_exact_parity",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/whole_view_dst.rs",
                fn_name: "dst_parity_verifier",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/whole_view_dst.rs",
                fn_name: "dst_fault_injection_lru_metamorphic_cold_restart_and_hit_count_guard",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "apps/liminika/cli/tests/spec_and_package.rs",
                fn_name: "real_disk_lmnkl_v1_epoch_reload_matches_ram_lru_hit_bit_exact",
                allow_ignored: false,
            },
            VerificationAnchor::LocalHardwareE2E {
                file: "archive/eval/candle_eval/src/bin/full_stack_e2e.rs",
                proof_label: "Proof 1 Paged vs Unpaged 0.000000 parity",
            },
        ],
    },
    InvariantObligation {
        id: "INV-11",
        slug: "turn-rollback-atomicity",
        title: "Transactional Turn Rollback on Slot-Hook & Store I/O Faults",
        scope: "Lv.3 Runtime",
        branch: EnvelopeBranch::Gate,
        segment: CircularSegment::R1R2,
        failure_symptom: concat!(
            "Failed turn leaves partial child epochs, clock advances, telemetry latches, or ",
            "lost dirty state."
        ),
        cadence: ExecutionCadence::EveryCi,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::Covered,
            fuzz: CoverageState::NotApplicable,
            miri: CoverageState::NotApplicable,
            c_abi: CoverageState::NotApplicable,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/runtime_lifecycle.rs",
                fn_name: "partial_sibling_failure_rolls_back_earlier_child_epochs_and_telemetry",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/runtime_integration.rs",
                fn_name: "pager_slot_hook_failure_rolls_back_cold_miss_and_preserves_dirty_cache_hit",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/whole_view_dst.rs",
                fn_name: "dst_rollback_invariant_check",
                allow_ignored: false,
            },
        ],
    },
    InvariantObligation {
        id: "INV-12",
        slug: "epoch-clock-timeless",
        title: "Two-Axis Epoch Clocks, NTP Rollback Safety & Timeless Immutability",
        scope: "Lv.3 Runtime",
        branch: EnvelopeBranch::Law,
        segment: CircularSegment::R0R1,
        failure_symptom: concat!(
            "Timeless epoch advances, backward wall-clock panics/underflows, or nominal turn ",
            "double-steps local_epoch."
        ),
        cadence: ExecutionCadence::EveryCi,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::Covered,
            fuzz: CoverageState::NotApplicable,
            miri: CoverageState::NotApplicable,
            c_abi: CoverageState::NotApplicable,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/runtime_lifecycle.rs",
                fn_name: "two_axis_clock_phase_counterexamples_and_ntp_rollback_3week_sleep",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/runtime_lifecycle.rs",
                fn_name: "runtime_nominal_skips_timeless_problem_reevaluates_once_and_drives_banks_and_whole_view",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/runtime_integration.rs",
                fn_name: "test6_time_axis_boundary_conditions_rollback_huge_sleep_and_disabled",
                allow_ignored: false,
            },
        ],
    },
    InvariantObligation {
        id: "INV-13",
        slug: "broker-focus-quarantine",
        title: "Single-Broker Asymmetric Contention, Focus Floor & Bounded Quarantine",
        scope: "Runtime + LLM Adapter",
        branch: EnvelopeBranch::Gate,
        segment: CircularSegment::R0R1,
        failure_symptom: concat!(
            "Focused accuracy floor degrades before unfocused suspend, cross-axis thrashing ",
            "occurs, or broken slot spuriously wakes."
        ),
        cadence: ExecutionCadence::EveryCi,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::Covered,
            fuzz: CoverageState::NotApplicable,
            miri: CoverageState::NotApplicable,
            c_abi: CoverageState::NotApplicable,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/src/broker.rs",
                fn_name: "unfocused_must_suspend_takes_priority_over_focused_elastic_eviction",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/whole_view_dst.rs",
                fn_name: "dst_broker_protection_check",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "adapters/llm/tests/runtime_adapter_e2e.rs",
                fn_name: "broker_client_quarantined_suspend_must_not_spurious_wake_after_tick_7",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "adapters/llm/tests/runtime_adapter_e2e.rs",
                fn_name: "paged_llm_runtime_arbitrates_llm_broker_client_via_recency_view_without_borrow_conflict",
                allow_ignored: false,
            },
        ],
    },
    InvariantObligation {
        id: "INV-14",
        slug: "lmnk-detach-idempotence",
        title: "Canonical .lmnk Detach-Local Idempotence & public_base_crc32 Invariance",
        scope: "Spec + Runtime + Fuzz",
        branch: EnvelopeBranch::Gate,
        segment: CircularSegment::HumanEnvelope,
        failure_symptom: concat!(
            "Canonical re-render changes AST/CRC32 or detach_local leaks local_only nodes ",
            "into portable blueprint."
        ),
        cadence: ExecutionCadence::CiAndFuzz,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::NotApplicable,
            fuzz: CoverageState::Covered,
            miri: CoverageState::NotApplicable,
            c_abi: CoverageState::NotApplicable,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::RustTest {
                file: "apps/liminika/cli/tests/spec_and_package.rs",
                fn_name: "test_lmnkp_detach_local_preserves_public_base_crc32_and_seals_immutable_resources",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "apps/liminika/cli/tests/spec_and_package.rs",
                fn_name: "lmnk_metamorphic_canonical_and_local_order_invariance",
                allow_ignored: false,
            },
            VerificationAnchor::FuzzTarget {
                file: "fuzz/fuzz_targets/lmnk_spec.rs",
            },
            VerificationAnchor::CiJob {
                job_id: "spec-validation",
            },
        ],
    },
    InvariantObligation {
        id: "INV-15",
        slug: "local-store-integrity",
        title: "Confined Local .lmnkl/.lmnkc Integrity, Symlink Rejection & Atomic Writes",
        scope: "Runtime + Platform + LLM + Fuzz",
        branch: EnvelopeBranch::Physical,
        segment: CircularSegment::R2Physical,
        failure_symptom: concat!(
            "Path traversal/symlink escapes confinement, torn write corrupts target, or ",
            "corrupt .lmnkl/.lmnkc loads without failing closed."
        ),
        cadence: ExecutionCadence::CiAndFuzz,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::NotApplicable,
            fuzz: CoverageState::Covered,
            miri: CoverageState::NotApplicable,
            c_abi: CoverageState::NotApplicable,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::RustTest {
                file: "apps/liminika/cli/tests/state_persistence_e2e.rs",
                fn_name: "local_state_store_cleans_stale_tmp_and_preserves_target_on_rename_error",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "apps/liminika/cli/tests/state_persistence_e2e.rs",
                fn_name: "corrupt_quarantine_refuses_symlink_reparse_or_directory_destination",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/abstraction/core/tests/container_fault_injection.rs",
                fn_name: "lmnkc_container_torn_write_bitrot_and_zero_truncation_fail_closed",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "apps/liminika/cli/tests/state_fault_injection.rs",
                fn_name: "lmnkl_state_store_torn_write_bitrot_and_atomic_rollback_recovery",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "apps/liminika/cli/tests/state_persistence_e2e.rs",
                fn_name: "confidential_lmnkl_downgrade_barrier_integration_roundtrip",
                allow_ignored: false,
            },
            VerificationAnchor::FuzzTarget {
                file: "fuzz/fuzz_targets/lmnkl_state.rs",
            },
            VerificationAnchor::FuzzTarget {
                file: "fuzz/fuzz_targets/lmnkc_container.rs",
            },
        ],
    },
    InvariantObligation {
        id: "INV-16",
        slug: "lmnkp-package-sealing",
        title: "Portable .lmnkp Three-Stage Rejection & Cryptographic Sealing",
        scope: "Runtime + Platform + CLI + Fuzz",
        branch: EnvelopeBranch::Gate,
        segment: CircularSegment::R1R2,
        failure_symptom: concat!(
            "Local-only state smuggles into .lmnkp, ZIP flags mismatch, or tampered payload ",
            "passes BLAKE3/Ed25519 verify."
        ),
        cadence: ExecutionCadence::CiAndFuzz,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::NotApplicable,
            fuzz: CoverageState::Covered,
            miri: CoverageState::NotApplicable,
            c_abi: CoverageState::NotApplicable,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::RustTest {
                file: "apps/liminika/cli/tests/spec_and_package.rs",
                fn_name: "test_lmnkp_three_stage_hard_reject_and_path_guard",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "apps/liminika/cli/tests/state_fault_injection.rs",
                fn_name: "lmnkp_package_torn_write_bitrot_and_truncation_fail_closed",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "apps/liminika/cli/tests/cli_e2e.rs",
                fn_name: "cli_check_inspect_pack_verify_across_all_example_blueprints",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "apps/liminika/cli/tests/simulate_and_init.rs",
                fn_name: "cli_init_pack_and_verify_simulate_e2e_text_and_json",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "apps/liminika/cli/tests/simulate_and_init.rs",
                fn_name: "cli_verify_simulate_ddmin_shrinks_real_unfold_fault_to_minimal_counterexample",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "apps/liminika/cli/tests/simulate_and_init.rs",
                fn_name: "lmnkp_public_seal_rejects_host_path_fragment_and_passes_clean_package",
                allow_ignored: false,
            },
            VerificationAnchor::FuzzTarget {
                file: "fuzz/fuzz_targets/lmnkp_package.rs",
            },
            VerificationAnchor::CiJob {
                job_id: "spec-validation",
            },
        ],
    },
    InvariantObligation {
        id: "INV-17",
        slug: "ffi-c-abi-parity",
        title: "C11/C++20 C-ABI (0x0000_0A00) Rust Parity & UB Freedom",
        scope: "Lv.3 FFI + C/C++",
        branch: EnvelopeBranch::Physical,
        segment: CircularSegment::R2Physical,
        failure_symptom: concat!(
            "C/C++ header layout drifts from Rust ABI, FFI decision diverges from Rust ",
            "kernel, or sanitizer/CTest fails."
        ),
        cadence: ExecutionCadence::CiAndFuzz,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::NotApplicable,
            fuzz: CoverageState::Covered,
            miri: CoverageState::Covered,
            c_abi: CoverageState::Covered,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::XtaskGate {
                gate_id: "c_header_parity",
                file: "xtask/src/gates/c_header_parity.rs",
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/c_header_parity.rs",
                fn_name: "live_c_header_matches_rust_wire_consts_1_to_1_and_catches_drift",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/ffi/tests/ffi_parity_and_adversarial.rs",
                fn_name: "kernel_exports_match_rust_bit_exact_and_reject_adversarial_inputs",
                allow_ignored: false,
            },
            VerificationAnchor::XtaskGate {
                gate_id: "wire_audit",
                file: "xtask/src/gates/wire_audit.rs",
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/wire_audit.rs",
                fn_name: "positive_and_negative_controls_for_layout_contract2_c_structs_layout_and_reserved",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/ffi/tests/ffi_abi_diff.rs",
                fn_name: "inv17_ffi_c_abi_export_differential_and_adversarial_sweep",
                allow_ignored: false,
            },
            VerificationAnchor::FuzzTarget {
                file: "fuzz/fuzz_targets/ffi_abi_diff.rs",
            },
            VerificationAnchor::CTest {
                cmake_file: "ffi/tests/CMakeLists.txt",
                test_name: "liminika_c_abi_smoke_test",
            },
            VerificationAnchor::CTest {
                cmake_file: "ffi/tests/CMakeLists.txt",
                test_name: "liminika_c_abi_adversarial_test",
            },
            VerificationAnchor::CTest {
                cmake_file: "ffi/tests/CMakeLists.txt",
                test_name: "liminika_c_abi_shared_smoke_test",
            },
            VerificationAnchor::CTest {
                cmake_file: "ffi/tests/CMakeLists.txt",
                test_name: "liminika_c_abi_shared_adversarial_test",
            },
            VerificationAnchor::CTest {
                cmake_file: "ffi/tests/CMakeLists.txt",
                test_name: "liminika_python_ffi_adversarial_test",
            },
            VerificationAnchor::CTest {
                cmake_file: "ffi/examples/CMakeLists.txt",
                test_name: "lmnk_minimal_kernel_example_test",
            },
            VerificationAnchor::CiJob {
                job_id: "cpp-build-matrix",
            },
            VerificationAnchor::CiJob { job_id: "miri" },
        ],
    },
    InvariantObligation {
        id: "INV-18",
        slug: "adapter-feature-sidecar",
        title: "Adapter --no-default-features Isolation & .lmnkc-Free Sidecar Path",
        scope: "Adapter LLM",
        branch: EnvelopeBranch::Static,
        segment: CircularSegment::R0R1,
        failure_symptom: concat!(
            "Runtime/platform symbols leak into feature-off liminika-llm build or sidecar contour ",
            "requires calibration cache."
        ),
        cadence: ExecutionCadence::EveryCi,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::NotApplicable,
            fuzz: CoverageState::NotApplicable,
            miri: CoverageState::NotApplicable,
            c_abi: CoverageState::NotApplicable,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::XtaskGate {
                gate_id: "adapter_feature_isolation",
                file: "xtask/src/gates/dag.rs",
            },
            VerificationAnchor::RustTest {
                file: "adapters/llm/src/contour.rs",
                fn_name: "projects_nominal_unobserved_gap_clock_drift_tensions_veto_and_egress_without_calibration",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "adapters/llm/tests/runtime_adapter_e2e.rs",
                fn_name: "single_ssot_runtime_unifies_sidecar_contour_timeless_consultation_and_deep_steerer",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "adapters/llm/tests/runtime_adapter_e2e.rs",
                fn_name: "sidecar_turn_runs_without_lmnkc_with_parity_taint_and_non_interference",
                allow_ignored: false,
            },
            VerificationAnchor::CiJob {
                job_id: "rust-check-matrix",
            },
        ],
    },
    InvariantObligation {
        id: "INV-19",
        slug: "zero-vram-ram-dedup",
        title: "Zero-VRAM Space Scaling & Shared-Model RAM Deduplication",
        scope: "Runtime + LLM Adapter",
        branch: EnvelopeBranch::Physical,
        segment: CircularSegment::R2Physical,
        failure_symptom: concat!(
            "Additional spaces grow GPU device-memory footprint or duplicate ",
            "Arc<CalibrationProfile> profiles in RAM."
        ),
        cadence: ExecutionCadence::CiPlusLocalGpu,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::NotApplicable,
            fuzz: CoverageState::NotApplicable,
            miri: CoverageState::NotApplicable,
            c_abi: CoverageState::NotApplicable,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/runtime_integration.rs",
                fn_name: "test1_4096_space_on_demand_paging_budget_and_trust_boundary",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "adapters/llm/tests/runtime_adapter_e2e.rs",
                fn_name: "shared_arc_calibration_deduplicates_model_profile_across_512_spaces",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/resource_budget_checks.rs",
                fn_name: "scale_4096_spaces_graph_and_observer_index_ram_budgets",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "adapters/llm/tests/resource_budget_checks.rs",
                fn_name: "sidecar_turn_zero_lmnkc_cache_footprint_and_zero_vram_delta",
                allow_ignored: false,
            },
            VerificationAnchor::LocalHardwareE2E {
                file: "archive/eval/candle_eval/src/bin/full_stack_e2e.rs",
                proof_label: "Proof 2 flat +0 MiB GPU memory delta and 3.94x RAM dedup",
            },
        ],
    },
    InvariantObligation {
        id: "INV-20",
        slug: "envelope-self-integrity",
        title: "Verification Envelope Self-Integrity (Zero Unauthorized #[ignore] & Tool Contracts)",
        scope: "Envelope (xtask + CI)",
        branch: EnvelopeBranch::Static,
        segment: CircularSegment::EnvelopeSystem,
        failure_symptom: concat!(
            "Test silently skipped via #[ignore], anchor rots, map goes stale, or CI drops ",
            "cargo-deny/miri/lychee."
        ),
        cadence: ExecutionCadence::EveryCi,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::Covered,
            fuzz: CoverageState::NotApplicable,
            miri: CoverageState::NotApplicable,
            c_abi: CoverageState::NotApplicable,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::XtaskGate {
                gate_id: "verification_envelope",
                file: "xtask/src/gates/verification.rs",
            },
            VerificationAnchor::XtaskGate {
                gate_id: "envelope_axioms",
                file: "xtask/src/gates/axioms.rs",
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/axioms.rs",
                fn_name: "adversarial_positive_and_negative_controls_for_rust_ir_and_axioms_ea01_ea03_ea05",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/axioms.rs",
                fn_name: "adversarial_positive_and_negative_controls_for_axiom_ea04",
                allow_ignored: false,
            },
            VerificationAnchor::XtaskGate {
                gate_id: "tree_audit",
                file: "xtask/src/gates/tree_audit.rs",
            },
            VerificationAnchor::XtaskGate {
                gate_id: "boundary_coverage",
                file: "xtask/src/gates/boundary_coverage.rs",
            },
            VerificationAnchor::XtaskGate {
                gate_id: "excisions",
                file: "xtask/src/gates/excisions.rs",
            },
            VerificationAnchor::XtaskGate {
                gate_id: "allowlist_ratchet",
                file: "xtask/src/gates/allowlist.rs",
            },
            VerificationAnchor::XtaskGate {
                gate_id: "design_rationale_freshness",
                file: "xtask/src/gates/allowlist.rs",
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/allowlist.rs",
                fn_name: "static_zero_use_ratchet_detects_unused_capabilities_and_deps_and_accepts_live_uses",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/allowlist.rs",
                fn_name: "semantic_exception_fk_join_rejects_ghost_symbol_and_cap_overflow",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/allowlist.rs",
                fn_name: "design_rationale_fk_join_catches_broken_links_and_unknown_ids_with_zero_false_positives",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/excisions.rs",
                fn_name: "positive_and_negative_controls_for_three_layer_tombstone_gate_and_why_locus",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/wire_audit.rs",
                fn_name: "positive_and_negative_controls_for_wire_contract1_flags_c_errs_and_pod_direction",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/dead_audit.rs",
                fn_name: "positive_and_negative_controls_for_three_bucket_dead_audit",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/boundary_coverage.rs",
                fn_name: "positive_and_negative_controls_for_error_variants_and_c_err_macros",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/tree_audit.rs",
                fn_name: "positive_and_negative_controls_for_tree_size_ext_git_and_root_audits",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/whole_view_dst.rs",
                fn_name: "dst_shrinker_positive_control_reduces_synthetic_failure",
                allow_ignored: false,
            },
            VerificationAnchor::CiJob {
                job_id: "hygiene-and-arch-check",
            },
            VerificationAnchor::CiJob {
                job_id: "docs-check",
            },
        ],
    },
    InvariantObligation {
        id: "INV-21",
        slug: "platform-liability-confinement",
        title: "Isolated Platform Liability, 3-Role Topology, std::net Air-Gap & Wire Confinement",
        scope: "Envelope + Platform",
        branch: EnvelopeBranch::Gate,
        segment: CircularSegment::R2Physical,
        failure_symptom: concat!(
            "Unclassified sub-manifest, relaxed eval deny.toml, std::net outside platform/net, ",
            "reverse edge from substrate/adapters to platform, or secret leak over loopback wire/KV latch."
        ),
        cadence: ExecutionCadence::EveryCi,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::NotApplicable,
            fuzz: CoverageState::NotApplicable,
            miri: CoverageState::NotApplicable,
            c_abi: CoverageState::NotApplicable,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::XtaskGate {
                gate_id: "boundary_roles",
                file: "xtask/src/gates/dag.rs",
            },
            VerificationAnchor::XtaskGate {
                gate_id: "sub_manifests",
                file: "xtask/src/gates/tree_audit.rs",
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/tree_audit.rs",
                fn_name: "positive_and_negative_controls_for_isolated_workspace_four_way_lockstep",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "xtask/src/gates/mod.rs",
                fn_name: "positive_and_negative_controls_for_boundary_role_topology_and_std_net_air_gap",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "platform/net/src/endpoint.rs",
                fn_name: "accepts_strict_numeric_loopback_and_rejects_dns_lan_public_and_port_zero",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "apps/liminika/llama/tests/fault_injection_and_confinement.rs",
                fn_name: "secret_canary_zero_leak_across_wire_errors_eventsink_and_kv_taint_latch",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "apps/liminika/llama/tests/fault_injection_and_confinement.rs",
                fn_name: "slot_pinning_openai_permanent_taint_error_hygiene_and_cross_turn_isolation",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "apps/liminika/llama/tests/e2e_adversarial_confinement.rs",
                fn_name: "full_stack_paired_run_secret_leak_stress_zero_bit_non_interference",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "adapters/llm/src/diagnostics.rs",
                fn_name: "coalescing_event_ring_enforces_zero_bit_non_interference_and_bounded_dedup",
                allow_ignored: false,
            },
            VerificationAnchor::CiJob {
                job_id: "license-ip-gate",
            },
            VerificationAnchor::CiJob {
                job_id: "rust-check-matrix",
            },
        ],
    },
    InvariantObligation {
        id: "INV-22",
        slug: "sidecar-ood-and-fault-resilience",
        title: "Sidecar OOD Rejection, HTTP/SSE/JSON Fault Injection & 3-Stage Stream Arbiter Control",
        scope: "Adapters + App Llama + Fuzz",
        branch: EnvelopeBranch::Gate,
        segment: CircularSegment::R2Physical,
        failure_symptom: concat!(
            "OOD query bleeds across null floor, malformed HTTP/SSE/JSON panics or accepts ",
            "truncated stream/redirect, or StreamArbiter bypasses Lv.1 arbitration / guard repack."
        ),
        cadence: ExecutionCadence::CiAndFuzz,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::NotApplicable,
            fuzz: CoverageState::Covered,
            miri: CoverageState::NotApplicable,
            c_abi: CoverageState::NotApplicable,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::RustTest {
                file: "adapters/llm/src/sketcher.rs",
                fn_name: "calibrated_index_rejects_ood_at_64_anchors_and_isolates_confined_items_bit_for_bit",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "apps/liminika/llama/tests/fault_injection_and_confinement.rs",
                fn_name: "ten_fault_injection_scenarios_and_hit_count_guards_fail_closed",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "apps/liminika/llama/tests/stream_arbiter_pipeline.rs",
                fn_name: "three_stage_stream_arbiter_elevates_low_priority_guards_over_43_competing_facts",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "apps/liminika/llama/tests/stream_arbiter_pipeline.rs",
                fn_name: "core_non_bypass_control_proves_validated_topology_and_bound_drive_arbiter_action",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "apps/liminika/llama/tests/loopback_socket.rs",
                fn_name: "real_loopback_socket_enforces_connection_close_utf8_redirect_erase_abort_and_deadline",
                allow_ignored: false,
            },
            VerificationAnchor::FuzzTarget {
                file: "fuzz/fuzz_targets/llama_wire_parser.rs",
            },
            VerificationAnchor::CiJob {
                job_id: "rust-check-matrix",
            },
        ],
    },
    InvariantObligation {
        id: "INV-23",
        slug: "ephemeral-overlay-confinement",
        title: "Ephemeral Overlay Confinement, Two-Plane BoundaryStrain & Heartbeat-Resistant Deviation Window",
        scope: "Lv.3 Runtime + Platform",
        branch: EnvelopeBranch::Gate,
        segment: CircularSegment::R0R1,
        failure_symptom: concat!(
            "Unpromoted EphemeralOverlay leaks into PublicOnly WholeView / public_macro_epoch / ",
            "TopologyGraph hashes / .lmnkp, stale generational OverlayHandle aliases a reused slot, ",
            "delete_state leaves residue, or promotion bypasses Clearance<Commit>."
        ),
        cadence: ExecutionCadence::EveryCi,
        coverage: CoverageMatrix {
            unit_integ: CoverageState::Covered,
            dst: CoverageState::Covered,
            fuzz: CoverageState::NotApplicable,
            miri: CoverageState::NotApplicable,
            c_abi: CoverageState::NotApplicable,
            ci_static: CoverageState::Covered,
        },
        anchors: &[
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/ephemeral_overlay.rs",
                fn_name: "deviation_window_survives_100_nominal_heartbeats_and_isolates_confined_turns",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/ephemeral_overlay.rs",
                fn_name: "boundary_strain_two_plane_saturation_decay_and_zero_nominal_drift",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/ephemeral_overlay.rs",
                fn_name: "ephemeral_overlay_lifecycle_non_interference_delete_state_and_commit_promotion",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/ephemeral_overlay.rs",
                fn_name: "ephemeral_overlay_paged_vs_unpaged_deterministic_parity",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "substrate/interpretation/runtime/tests/whole_view_dst.rs",
                fn_name: "dst_non_interference_check",
                allow_ignored: false,
            },
            VerificationAnchor::RustTest {
                file: "apps/liminika/cli/tests/overlay_package_isolation.rs",
                fn_name: "unpromoted_ephemeral_overlay_writes_zero_bytes_into_lmnkp_package",
                allow_ignored: false,
            },
            VerificationAnchor::XtaskGate {
                gate_id: "boundary_coverage",
                file: "xtask/src/gates/boundary_coverage.rs",
            },
            VerificationAnchor::CiJob {
                job_id: "rust-check-matrix",
            },
        ],
    },
];
