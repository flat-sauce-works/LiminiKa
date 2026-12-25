// name: xtask/src/envelope/boundary_cells.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Curated `BoundaryCell` ledger (`BOUNDARY_CELLS`) driving paired positive/veto anchor
//! verification and `docs/maps/BOUNDARY_CELL_MAP.md` generation.
//!
//! Tracks strictly true architectural boundaries (`MIN_BOUNDARY_CELLS..=MAX_BOUNDARY_CELLS`),
//! never per-function noise. Every cell pairs a live non-ignored positive witness with a distinct
//! fail-closed veto witness verified via foreign-key JOIN in `xtask/src/gates/verification.rs`.

use crate::envelope::invariants::{CircularSegment, EnvelopeBranch};

/// Minimum number of curated boundary cells required to span the full architecture.
pub const MIN_BOUNDARY_CELLS: usize = 15;

/// Strict upper ceiling preventing function-level table bloat.
pub const MAX_BOUNDARY_CELLS: usize = 40;

/// One curated architectural boundary cell with paired positive and fail-closed veto witnesses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundaryCellSpec {
    /// Stable short identifier (`CELL-01`..`CELL-25`).
    pub id: &'static str,
    /// Stable Markdown anchor slug (`cell-...`, rendered as `#cell-...`).
    pub anchor_id: &'static str,
    /// Concise boundary title.
    pub title: &'static str,
    /// Circular ring interval where this boundary sits.
    pub segment: CircularSegment,
    /// Deterministic Envelope branch governing this cell.
    pub branch: EnvelopeBranch,
    /// Position along the `Envelope / Abstract (R0) / Interpret (R1) / Realize (R2)` axis.
    pub axis_role: &'static str,
    /// Governing root domain (`Envelope`, `State`, `Contact`, `Trace`, or `Verify`).
    pub root_domain: &'static str,
    /// Primary owning workspace crate directory or package name.
    pub owning_crate: &'static str,
    /// Compact rule-mask summary governing admission at this boundary.
    pub rule_mask: &'static str,
    /// Explicit Boundary Duality: what crosses vs what is cut off or rejected.
    pub duality: &'static str,
    /// Live non-ignored Rust `#[test]` proving the admitted/positive path `(file, fn_name)`.
    pub positive_anchor: (&'static str, &'static str),
    /// Live non-ignored Rust `#[test]` proving the fail-closed veto/rejection path `(file, fn_name)`.
    pub veto_anchor: (&'static str, &'static str),
}

/// Curated true architectural boundary cells (`36` cells across all 5 ring segments and 4 branches).
pub const BOUNDARY_CELLS: &[BoundaryCellSpec] = &[
    BoundaryCellSpec {
        id: "CELL-01",
        anchor_id: "cell-envelope-dag-axioms",
        title: "Workspace DAG & Envelope Axioms EA-01..EA-05",
        segment: CircularSegment::EnvelopeSystem,
        branch: EnvelopeBranch::Static,
        axis_role: "Envelope",
        root_domain: "Envelope",
        owning_crate: "xtask",
        rule_mask: "Law R2/R3 = 0, ZeroExt(substrate+adapters)",
        duality: concat!(
            "Admits unidirectional R0<-R1<-R2/App edges; ",
            "cuts reverse deps and unapproved std capabilities"
        ),
        positive_anchor: (
            "xtask/src/gates/mod.rs",
            "workspace_crate_specs_have_unique_ids_and_valid_dag_references",
        ),
        veto_anchor: (
            "xtask/src/gates/axioms.rs",
            "adversarial_positive_and_negative_controls_for_rust_ir_and_axioms_ea01_ea03_ea05",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-02",
        anchor_id: "cell-envelope-circular-tree",
        title: "Circular 4-Layer Path Membership & <= 4 Subdirectory Ceiling",
        segment: CircularSegment::HumanEnvelope,
        branch: EnvelopeBranch::Static,
        axis_role: "Envelope",
        root_domain: "Envelope",
        owning_crate: "xtask",
        rule_mask: "Every path in CircularLayer, subdirs <= 4",
        duality: concat!(
            "Admits deterministically classified paths within <= 4 fan-out; ",
            "rejects floating dirs and bloat"
        ),
        positive_anchor: (
            "xtask/src/gates/tree_audit.rs",
            "positive_and_negative_controls_for_circular_path_membership",
        ),
        veto_anchor: (
            "xtask/src/gates/tree_audit.rs",
            "positive_and_negative_controls_for_subdir_ceiling_and_workflow_security",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-03",
        anchor_id: "cell-envelope-excision-guard",
        title: "Five-Clause ExcisionGuard (Permanent <= 8 & EA-05 Migration Expiry)",
        segment: CircularSegment::HumanEnvelope,
        branch: EnvelopeBranch::Static,
        axis_role: "Envelope",
        root_domain: "Envelope",
        owning_crate: "xtask",
        rule_mask: "Permanent <= 8, workspace_ver < prune_at",
        duality: concat!(
            "Admits clean replacements and live tombstones; ",
            "rejects resurrected paths/idents and ghost or overdue guards"
        ),
        positive_anchor: (
            "xtask/src/gates/excisions.rs",
            "clause4_positive_control_checks_fire_for_every_permanent_excision_record",
        ),
        veto_anchor: (
            "xtask/src/gates/excisions.rs",
            "clause2_and_clause3_controls_for_overdue_migrations_permanent_cap_and_ghost_paths",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-04",
        anchor_id: "cell-envelope-unsafe-declassify",
        title: "Unsafe Air-Gap (16/17 forbid) & Declassify Constitution",
        segment: CircularSegment::EnvelopeSystem,
        branch: EnvelopeBranch::Static,
        axis_role: "Envelope",
        root_domain: "Envelope",
        owning_crate: "xtask",
        rule_mask: "forbid(unsafe_code), declassify == 5, NoStringError",
        duality: concat!(
            "Admits audited FFI thin shell and explicit declassify gate; ",
            "rejects unsafe leaks and string-bearing security errors"
        ),
        positive_anchor: (
            "xtask/src/gates/unsafe_constitution.rs",
            "positive_and_negative_controls_for_unsafe_constitution_and_allow_gate",
        ),
        veto_anchor: (
            "xtask/src/gates/confinement_constitution.rs",
            "positive_and_negative_controls_for_declassify_constitution_and_security_errors",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-05",
        anchor_id: "cell-r0-lacuna-clearance",
        title: "Acyclic 4-Value Lacuna Semilattice & Affine Clearance Mint",
        segment: CircularSegment::R0R1,
        branch: EnvelopeBranch::Law,
        axis_role: "Abstract (R0)",
        root_domain: "State",
        owning_crate: "liminika-liminal",
        rule_mask: "U < I < E < Undef (acyclic), mint_verified confined",
        duality: concat!(
            "Admits monotone lossless Lacuna joins and proven contact clearances; ",
            "rejects fault erasure or unauthorized minting"
        ),
        positive_anchor: (
            "substrate/abstraction/liminal/src/axiom.rs",
            "lacuna_fold_lossless_satisfies_bounded_join_semilattice_laws",
        ),
        veto_anchor: (
            "substrate/abstraction/liminal/src/axiom.rs",
            "contact_proof_gating_and_downward_relaxation_preserve_invariants",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-06",
        anchor_id: "cell-r0-width4-rule-table",
        title: "Universal Width-4 Frame (Lanes4 & 64 B LacunaRuleTable)",
        segment: CircularSegment::R0R1,
        branch: EnvelopeBranch::Law,
        axis_role: "Abstract (R0)",
        root_domain: "State",
        owning_crate: "liminika-liminal",
        rule_mask: "ALLOWED[max_in] = [0b0001, 0b1011, 0b1101, 0b1000], active_mask <= 0x0F",
        duality: concat!(
            "Admits position-preserving 256-state width-4 frames under active_mask and constitutional ",
            "tables; rejects inactive-lane garbage, invalid masks, and fault-masking rules"
        ),
        positive_anchor: (
            "substrate/abstraction/liminal/src/frame.rs",
            "lacuna_rule_table_enforces_four_partition_constitution_across_all_256_states",
        ),
        veto_anchor: (
            "substrate/abstraction/liminal/src/frame.rs",
            "lanes4_enforces_active_mask_boundary_cases_and_preserves_all_256_positions",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-07",
        anchor_id: "cell-r0-reject-filter-pathless",
        title: "Monotone RejectFilter & PathBound -> Pathless Boundary Stripping",
        segment: CircularSegment::R0R1,
        branch: EnvelopeBranch::Law,
        axis_role: "Abstract (R0)",
        root_domain: "Verify",
        owning_crate: "liminika-liminal",
        rule_mask: "Base o Filter >= Base, depth <= 4, strip_path()",
        duality: concat!(
            "Admits monotone tightening and explicit path stripping before physical handoff; ",
            "rejects relaxation or depth overflow"
        ),
        positive_anchor: (
            "substrate/abstraction/liminal/src/frame.rs",
            "reject_filter_laws_and_structural_diff_hold",
        ),
        veto_anchor: (
            "substrate/abstraction/liminal/src/frame.rs",
            "boundary_path_and_path_stripping_enforce_depth_cap",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-08",
        anchor_id: "cell-r0-cross-space-folding",
        title: "Cross-Space Pulse Folding & Privilege Stripping",
        segment: CircularSegment::R0R1,
        branch: EnvelopeBranch::Law,
        axis_role: "Abstract (R0)",
        root_domain: "Contact",
        owning_crate: "liminika-liminal",
        rule_mask: "strip(LOCAL_PRIVILEGE), validate(BoundaryPulse)",
        duality: concat!(
            "Admits locality signatures and active tags across legal links; ",
            "strips local privileges and rejects malformed pulses"
        ),
        positive_anchor: (
            "substrate/abstraction/liminal/src/scope.rs",
            "cross_space_folding_preserves_locality_sig_and_strips_privileges",
        ),
        veto_anchor: (
            "substrate/abstraction/liminal/src/scope.rs",
            "cross_space_folding_propagates_pulse_active_tags_and_rejects_invalid_pulses",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-09",
        anchor_id: "cell-r0-validated-topology",
        title: "Lv.1 ValidatedTopology & Zero-Reserved-Bit Admission",
        segment: CircularSegment::R0R1,
        branch: EnvelopeBranch::Gate,
        axis_role: "Abstract (R0)",
        root_domain: "State",
        owning_crate: "liminika-kernel",
        rule_mask: "ports <= 16, lanes <= 4, reserved == 0",
        duality: concat!(
            "Admits verified topology matrices into hot-path stepping; ",
            "rejects invalid masks, clauses, and nonzero reserved bytes"
        ),
        positive_anchor: (
            "substrate/abstraction/kernel/src/topology.rs",
            "topology_validation_enforces_masks_and_clauses",
        ),
        veto_anchor: (
            "substrate/abstraction/kernel/src/topology.rs",
            "validated_topology_all_six_errors_and_all_reserved_bytes_fail_closed",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-10",
        anchor_id: "cell-r0-taint-triad-kernel",
        title: "Lv.1 Three-Way Turn-Taint Triad & Egress Clearance Revocation",
        segment: CircularSegment::R0R1,
        branch: EnvelopeBranch::Law,
        axis_role: "Abstract (R0)",
        root_domain: "Contact",
        owning_crate: "liminika-kernel",
        rule_mask: "SECRET & UNTRUSTED_IN & EGRESS_SINK => Veto",
        duality: concat!(
            "Admits non-tainted or confined internal lanes; ",
            "revokes Action/Commit clearances in lockstep on tainted egress"
        ),
        positive_anchor: (
            "substrate/abstraction/kernel/tests/kernel_taint_diff.rs",
            "inv08_kernel_taint_independent_reference_differential_sweep",
        ),
        veto_anchor: (
            "substrate/abstraction/kernel/src/step.rs",
            "blocked_egress_port_revokes_clearance_counts_in_lockstep_with_pulse",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-11",
        anchor_id: "cell-r0-container-vector-scale",
        title: "Lv.2 LMNK Container Framing & Authorized Vector Scaling",
        segment: CircularSegment::R0R1,
        branch: EnvelopeBranch::Physical,
        axis_role: "Abstract (R0)",
        root_domain: "State",
        owning_crate: "liminika-core",
        rule_mask: "CRC32 exact, padding == 0, authorized(Clearance)",
        duality: concat!(
            "Admits integrity-verified containers and cleared vector updates; ",
            "rejects tampered CRC, slack bytes, or vetoed scales"
        ),
        positive_anchor: (
            "substrate/abstraction/core/src/container.rs",
            "container_roundtrip_crc_tamper_duplicate_and_local_portable_reject",
        ),
        veto_anchor: (
            "substrate/abstraction/core/src/vector_scale.rs",
            "scale_authorized_rejects_vetoed_infeasible_and_egress_blocked_decisions",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-12",
        anchor_id: "cell-r1-four-root-domains",
        title: "4 Root Domains (State/Contact/Trace/Verify) & Active-Only-Cites-Active",
        segment: CircularSegment::HumanEnvelope,
        branch: EnvelopeBranch::Gate,
        axis_role: "Interpret (R1)",
        root_domain: "Verify",
        owning_crate: "liminika-spec",
        rule_mask: "root=state, child=inherit, Active -/-> Passive",
        duality: concat!(
            "Admits Active->Active and Passive->Any observation; ",
            "rejects Active parenting or observing Passive domains"
        ),
        positive_anchor: (
            "substrate/interpretation/spec/src/lib.rs",
            "four_root_domains_inherit_render_roundtrip_and_enforce_active_only_cites_active",
        ),
        veto_anchor: (
            "substrate/interpretation/runtime/tests/runtime_error_matrix.rs",
            "four_root_domains_inherit_and_gate_active_only_cites_active",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-13",
        anchor_id: "cell-r1-spec-detach-local",
        title: ".lmnk Canonical Detach-Local & Portable/Local Partitioning",
        segment: CircularSegment::HumanEnvelope,
        branch: EnvelopeBranch::Gate,
        axis_role: "Interpret (R1)",
        root_domain: "State",
        owning_crate: "liminika-spec",
        rule_mask: "detach_local(doc) strips zone = confined, 0 float",
        duality: concat!(
            "Admits deterministic portable blueprints preserving public_base_crc32; ",
            "rejects portable child under confined parent"
        ),
        positive_anchor: (
            "substrate/interpretation/spec/src/lib.rs",
            "parses_six_orthogonal_axes_resources_and_detaches_confined_cleanly",
        ),
        veto_anchor: (
            "substrate/interpretation/spec/src/lib.rs",
            "rejects_portable_child_under_confined_parent_and_float_literals",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-14",
        anchor_id: "cell-r1-frame-boundary-release",
        title: "FrameBoundary<Src, Dst> & Residency vs Persistent Release",
        segment: CircularSegment::R1R2,
        branch: EnvelopeBranch::Gate,
        axis_role: "Interpret (R1)",
        root_domain: "State",
        owning_crate: "liminika-runtime",
        rule_mask: "Src != Dst, A::Undefined == B::Unobserved, HumanWitness",
        duality: concat!(
            "Admits cross-frame fault handoff with Suspended(FaultIsolated) latch and RAM scrub; ",
            "rejects same-frame relaxation or unwitnessed disk wipe"
        ),
        positive_anchor: (
            "substrate/interpretation/runtime/tests/runtime_error_matrix.rs",
            "residency_vs_persistent_release_frame_boundary_and_public_in_memory_facade",
        ),
        veto_anchor: (
            "substrate/interpretation/codec/src/state_store.rs",
            "dormant_space_state_zero_scrub_clears_all_confidential_fields",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-15",
        anchor_id: "cell-r1-public-non-interference",
        title: "PublicOnly WholeView 0-Bit Non-Interference & Zero-Touch",
        segment: CircularSegment::R0R1,
        branch: EnvelopeBranch::Law,
        axis_role: "Interpret (R1)",
        root_domain: "Trace",
        owning_crate: "liminika-runtime",
        rule_mask: "PublicOnly cap Confined == empty (0-bit delta)",
        duality: concat!(
            "Admits public telemetry without touching confined spaces; ",
            "rejects any bit drift in PublicOnly whole views"
        ),
        positive_anchor: (
            "substrate/interpretation/runtime/tests/side_channel_non_interference.rs",
            "public_path_zero_touch_deterministic_iteration_invariance_0_vs_256_local_only",
        ),
        veto_anchor: (
            "substrate/interpretation/runtime/tests/whole_view_dst.rs",
            "dst_non_interference_positive_control",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-16",
        anchor_id: "cell-r1-ephemeral-overlay-commit",
        title: "EphemeralOverlay Isolation & Clearance<Commit> Promotion Gate",
        segment: CircularSegment::R0R1,
        branch: EnvelopeBranch::Gate,
        axis_role: "Interpret (R1)",
        root_domain: "Trace",
        owning_crate: "liminika-runtime",
        rule_mask: "Unpromoted => 0 B in .lmnkp, Promote requires Commit",
        duality: concat!(
            "Admits isolated tentative overlays and authorized commit promotions; ",
            "rejects leakage into portable packages or stale handles"
        ),
        positive_anchor: (
            "substrate/interpretation/runtime/tests/ephemeral_overlay.rs",
            "ephemeral_overlay_lifecycle_non_interference_delete_state_and_commit_promotion",
        ),
        veto_anchor: (
            "apps/liminika/cli/tests/overlay_package_isolation.rs",
            "unpromoted_ephemeral_overlay_writes_zero_bytes_into_lmnkp_package",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-17",
        anchor_id: "cell-r1-r2-port-codecs",
        title: "R1 Per-File Slot Seal (.a/.b.lmnkl) & .lmnkp Codecs Over Copy 0-String Ports",
        segment: CircularSegment::R1R2,
        branch: EnvelopeBranch::Gate,
        axis_role: "Interpret (R1)",
        root_domain: "State",
        owning_crate: "liminika-codec",
        rule_mask: "36-state A/B LMSL Slot Seal, 3-stage .lmnkp ZIP reject",
        duality: concat!(
            "Admits authenticated A/B sealed slots and portable archives over abstract ports; ",
            "rejects KEK unwrap rollback, downgrade, smuggling, and surplus entries"
        ),
        positive_anchor: (
            "substrate/interpretation/codec/src/seal/pipeline.rs",
            "exhaustive_25_state_slot_matrix_and_unauthenticated_save_seq_rollback_defense",
        ),
        veto_anchor: (
            "substrate/interpretation/codec/src/package.rs",
            "canonical_zip_option_a1_rejects_surplus_entries_misaligned_resources_and_non_canonical_ts",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-18",
        anchor_id: "cell-ffi-prefix-compat-atomicity",
        title: "C-ABI 0x0000_0A00 Bidirectional Prefix-Compat & Error Atomicity",
        segment: CircularSegment::R2Physical,
        branch: EnvelopeBranch::Physical,
        axis_role: "Interpret (R1)",
        root_domain: "Contact",
        owning_crate: "liminika-ffi",
        rule_mask: "align <= 8, Case A/B Miri 0 UB, 0 B error delta",
        duality: concat!(
            "Admits natural-aligned POD prefix windows across DLL/caller versions; ",
            "rejects non-zero unknown tails, overlap, and partial error writes"
        ),
        positive_anchor: (
            "substrate/interpretation/ffi/src/ffi_ptr.rs",
            "synthetic_v10_to_v11_prefix_compat_case_a_and_case_b_are_sound_under_miri",
        ),
        veto_anchor: (
            "substrate/interpretation/ffi/tests/ffi_error_matrix.rs",
            "category6_ffi_error_atomicity_preserves_caller_outputs_byte_exact",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-19",
        anchor_id: "cell-ffi-public-eval-table",
        title: "C-ABI lmnk_eval_public_default & O(1) LacunaRuleTable Constitution",
        segment: CircularSegment::R0R1,
        branch: EnvelopeBranch::Physical,
        axis_role: "Interpret (R1)",
        root_domain: "Contact",
        owning_crate: "liminika-ffi",
        rule_mask: "0 alloc, 0 runtime dep, O(1) ALLOWED[max_in]",
        duality: concat!(
            "Admits valid public inputs and constitutional 64 B tables; ",
            "rejects unvalidated table corruption, secret tags, and invalid fault codes"
        ),
        positive_anchor: (
            "substrate/interpretation/ffi/tests/ffi_parity_and_adversarial.rs",
            "public_default_lacuna_table_and_prefix_compat_parity",
        ),
        veto_anchor: (
            "substrate/interpretation/ffi/tests/ffi_error_matrix.rs",
            "category9_public_eval_lacuna_table_and_prefix_compat_error_matrix",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-20",
        anchor_id: "cell-adapter-llm-confinement",
        title: "Adapter LLM ConfinedText, Zero-Touch Packer & Persistent Recall Veto",
        segment: CircularSegment::R0R1,
        branch: EnvelopeBranch::Law,
        axis_role: "Interpret (R1)",
        root_domain: "Contact",
        owning_crate: "liminika-llm",
        rule_mask: "Zero-touch(Public vs Confined), TraceBank egress veto",
        duality: concat!(
            "Admits public context packing without reading confined items; ",
            "vetoes tainted egress even after cold slot eviction"
        ),
        positive_anchor: (
            "adapters/llm/tests/secret_confinement.rs",
            "public_sketch_index_and_packer_zero_touch_0_vs_256_confined_items",
        ),
        veto_anchor: (
            "adapters/llm/tests/secret_confinement.rs",
            "persistent_lmnkl_trace_bank_vetoes_egress_after_slot_eviction",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-21",
        anchor_id: "cell-platform-fs-contract",
        title: "Platform FS RawSlotStore Parity & Symlink/Path Confinement",
        segment: CircularSegment::R1R2,
        branch: EnvelopeBranch::Physical,
        axis_role: "Realize (R2)",
        root_domain: "State",
        owning_crate: "liminika-platform-fs",
        rule_mask: "MemorySlotStore == FsSlotStore, 0 symlink escape",
        duality: concat!(
            "Admits atomic canonical slot persistence matching in-memory semantics; ",
            "rejects symlinks, junctions, ADS, and path traversal"
        ),
        positive_anchor: (
            "platform/fs/src/slot_store.rs",
            "memory_and_fs_slot_stores_satisfy_identical_raw_slot_store_contract",
        ),
        veto_anchor: (
            "platform/fs/src/path_guard.rs",
            "confined_path_rejects_symlink_or_junction_root_itself",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-22",
        anchor_id: "cell-platform-crypto-sealing",
        title: "Platform Crypto Isolated Sealing & Strict Key/Nonce Validation",
        segment: CircularSegment::R1R2,
        branch: EnvelopeBranch::Physical,
        axis_role: "Realize (R2)",
        root_domain: "Verify",
        owning_crate: "liminika-platform-crypto",
        rule_mask: "BLAKE3 + Ed25519 verify_strict, OS CSPRNG",
        duality: concat!(
            "Admits authenticated package seals and nonzero OS entropy; ",
            "rejects weak Ed25519 keys, zero seeds, and tampered payloads"
        ),
        positive_anchor: (
            "apps/liminika/cli/tests/spec_and_package.rs",
            "test_lmnkp_detach_local_preserves_public_base_crc32_and_seals_immutable_resources",
        ),
        veto_anchor: (
            "platform/crypto/src/lib.rs",
            "os_nonce_and_ed25519_verify_strict_reject_weak_keys_and_zero_seeds",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-23",
        anchor_id: "cell-platform-net-loopback",
        title: "Platform Net Strict Numeric Loopback & Mandatory Permit-Gated Connect",
        segment: CircularSegment::R2Physical,
        branch: EnvelopeBranch::Gate,
        axis_role: "Realize (R2)",
        root_domain: "Contact",
        owning_crate: "liminika-platform-net",
        rule_mask: "127.0.0.1/[::1] only, 0 unguarded connect(), EgressPermit != LoopbackConfinedPermit",
        duality: concat!(
            "Admits numeric loopback connections strictly via Clearance-minted EgressPermit or ",
            "LoopbackConfinedPermit; rejects DNS, LAN/WAN, port 0, zero CRC, and cross-zone forgery"
        ),
        positive_anchor: (
            "platform/net/src/endpoint.rs",
            "accepts_strict_numeric_loopback_and_rejects_dns_lan_public_and_port_zero",
        ),
        veto_anchor: (
            "apps/liminika/llama/tests/permit_egress_e2e.rs",
            "real_kernel_action_clearance_gates_loopback_connect_and_blocks_internal_forgery",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-24",
        anchor_id: "cell-platform-process-acl-launcher",
        title: "Platform Process System32 ACL & Clearance-Gated Verified Launcher",
        segment: CircularSegment::R2Physical,
        branch: EnvelopeBranch::Physical,
        axis_role: "Realize (R2)",
        root_domain: "Verify",
        owning_crate: "liminika-platform-process",
        rule_mask: "System32 absolute path, strict SID, Clearance<Commit> + clean JunctionMatchInfo",
        duality: concat!(
            "Admits validated owner SIDs and Lv.1 Commit-minted verified spawns; ",
            "rejects malformed SIDs, relative/symlink paths, and tainted clearances"
        ),
        positive_anchor: (
            "platform/process/src/acl.rs",
            "whoami_csv_sid_parser_handles_cp932_commas_and_rejects_malformed_sids",
        ),
        veto_anchor: (
            "apps/liminika/cli/tests/permit_enforcement_e2e.rs",
            "real_kernel_commit_clearance_enforces_taint_rejection_and_verified_spawn",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-25",
        anchor_id: "cell-app-llama-wire-arbiter",
        title: "App Llama 3-Stage StreamArbiter & Zero-Leak Wire Confinement",
        segment: CircularSegment::R2Physical,
        branch: EnvelopeBranch::Gate,
        axis_role: "Realize (R2)",
        root_domain: "Contact",
        owning_crate: "liminika-llama",
        rule_mask: "cache_prompt=false (confined), 0 canary leak",
        duality: concat!(
            "Admits Lv.1-arbitrated guard elevation over loopback streams; ",
            "rejects secret canary leakage into wire errors, EventSink, or KV latches"
        ),
        positive_anchor: (
            "apps/liminika/llama/tests/stream_arbiter_pipeline.rs",
            "three_stage_stream_arbiter_elevates_low_priority_guards_over_43_competing_facts",
        ),
        veto_anchor: (
            "apps/liminika/llama/tests/fault_injection_and_confinement.rs",
            "secret_canary_zero_leak_across_wire_errors_eventsink_and_kv_taint_latch",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-26",
        anchor_id: "cell-r1-confinement-biba-broadcast",
        title: "Runtime Confinement: Biba Integrity Pinning, BroadcastProfile & Debug Inspector",
        segment: CircularSegment::R0R1,
        branch: EnvelopeBranch::Gate,
        axis_role: "Interpret (R1)",
        root_domain: "Verify",
        owning_crate: "liminika-runtime",
        rule_mask: "Biba(RuntimeId, public_base_crc32, public_macro_epoch), BroadcastProfile 0-bit NI, release OFF",
        duality: concat!(
            "Admits matched-pin confined overlays and PublicOnly broadcast frames with 0-bit NI; ",
            "rejects cross-runtime handles, public-epoch drift, confined ops under lockout, and release debug-inspector"
        ),
        positive_anchor: (
            "substrate/interpretation/runtime/tests/confinement.rs",
            "biba_integrity_pin_blocks_cross_runtime_handles_and_public_epoch_drift",
        ),
        veto_anchor: (
            "substrate/interpretation/runtime/tests/confinement.rs",
            "broadcast_profile_enforces_irreversible_lockout_and_zero_bit_non_interference",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-27",
        anchor_id: "cell-r0-ffi-width4-shadow",
        title: "Width-4 Zone-Typed Shadow & C-ABI lmnk_shadow_select_best",
        segment: CircularSegment::R0R1,
        branch: EnvelopeBranch::Law,
        axis_role: "Abstract (R0)",
        root_domain: "Contact",
        owning_crate: "liminika-liminal",
        rule_mask: "width=4, required_mask non-fallback, Public!=Confined, min_size=80/24",
        duality: concat!(
            "Admits deterministic 4-tier total-order convergence across Public/Confined zones; ",
            "rejects zone leaks, VETOED|MASKED conflicts, inactive garbage, and mid-array truncation"
        ),
        positive_anchor: (
            "substrate/interpretation/ffi/tests/ffi_parity_and_adversarial.rs",
            "shadow_select_best_rust_ffi_parity_and_zone_isolation",
        ),
        veto_anchor: (
            "substrate/interpretation/ffi/tests/ffi_error_matrix.rs",
            "category10_shadow_select_best_error_matrix_and_atomicity",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-28",
        anchor_id: "cell-r1-shadow-cas-zero-alloc",
        title: "Runtime Tree-Borrows CAS, Nominal Zero-Alloc InlineList & Width-4 Shadow",
        segment: CircularSegment::R0R1,
        branch: EnvelopeBranch::Gate,
        axis_role: "Interpret (R1)",
        root_domain: "State",
        owning_crate: "liminika-runtime",
        rule_mask: "Reserved->Active|Disabled, 4-tuple CAS, 0 B nominal, 0 premature evict",
        duality: concat!(
            "Admits 0-alloc nominal single-space turns and single-winner width-4 Shadow commits; ",
            "rejects cross-zone arena sharing, required_mask fallback, and premature on_slot_evicted"
        ),
        positive_anchor: (
            "substrate/interpretation/runtime/tests/zero_alloc.rs",
            "nominal_single_space_resident_turn_and_disabled_abort_allocate_zero_bytes",
        ),
        veto_anchor: (
            "substrate/interpretation/runtime/tests/shadow_cas_properties.rs",
            "deferred_eviction_hook_never_fires_on_hook_sibling_or_cross_link_failure",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-29",
        anchor_id: "cell-r1-multiparent-dag-provenance-pin4",
        title: "Multi-Parent One-Way DAG, Diamond Single-Visit & Tree-Borrows ProvenancePin4",
        segment: CircularSegment::R0R1,
        branch: EnvelopeBranch::Gate,
        axis_role: "Interpret (R1)",
        root_domain: "State",
        owning_crate: "liminika-runtime",
        rule_mask: "parents <= 4, required_parent_mask non-fallback, Protected vs Frozen pin",
        duality: concat!(
            "Admits diamond-safe single-visit CSR traversal/unfold and matched-epoch provenance pins; ",
            "rejects required-parent fallback, heterogeneous domain omission, and parent drift"
        ),
        positive_anchor: (
            "substrate/interpretation/runtime/tests/multi_parent_window_recall.rs",
            "multi_parent_diamond_dag_single_visit_and_provenance_pin4_lifecycle",
        ),
        veto_anchor: (
            "substrate/interpretation/runtime/tests/multi_parent_window_recall.rs",
            "required_parent_mask_blocks_child_and_shadow_without_fallback",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-30",
        anchor_id: "cell-r1-window-frame-zone-recall",
        title: "Active/Staging +-4 WindowFrame & Zone-Separated Disposable Recall (EA-04)",
        segment: CircularSegment::R0R1,
        branch: EnvelopeBranch::Law,
        axis_role: "Interpret (R1)",
        root_domain: "Trace",
        owning_crate: "liminika-runtime",
        rule_mask: "rel_depth in -4..=4, Undefined precedes release, PublicRecall != ConfinedRecall",
        duality: concat!(
            "Admits double-buffered +-4 window focus and 0-bit NI public recall; ",
            "rejects Undefined focus release, confined recall under lockout, and cross-zone leaks"
        ),
        positive_anchor: (
            "substrate/interpretation/runtime/tests/multi_parent_window_recall.rs",
            "window_frame_double_buffer_short_circuit_and_zero_bit_non_interference",
        ),
        veto_anchor: (
            "substrate/interpretation/runtime/tests/multi_parent_window_recall.rs",
            "zone_separated_recall_ea04_scrub_and_zero_bit_non_interference",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-31",
        anchor_id: "cell-r1-trace-zone-zero-alloc",
        title: "Zone-Separated Zero-Alloc Trace Stores, IngressSkeleton Rings & Broadcast Scrub",
        segment: CircularSegment::R0R1,
        branch: EnvelopeBranch::Law,
        axis_role: "Interpret (R1)",
        root_domain: "Trace",
        owning_crate: "liminika-runtime",
        rule_mask: "64 B record, 2-zone IngressRing, Skip/Nominal 0-emit, 0 B abort, Public!=Confined",
        duality: concat!(
            "Admits 0-alloc trace/ingress recording with 0-bit paired-world NI and LMNK profile=3; ",
            "rejects SpaceId(0) ambiguity, INV-11 failed-turn records, and confined leaks under lockout"
        ),
        positive_anchor: (
            "substrate/interpretation/runtime/tests/trace_verify_replay.rs",
            "trace_zone_separation_paired_world_zero_bit_ni_and_broadcast_scrub",
        ),
        veto_anchor: (
            "substrate/interpretation/runtime/tests/trace_verify_replay.rs",
            "trace_critical_pinning_saturation_routine_coalescing_and_shadow_eval_emission",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-32",
        anchor_id: "cell-r1-verify-replay-ddmin-map",
        title: "Two-Level Ingress-Snapshot Replay (LMR2), FirstDivergenceCell & ddmin --map",
        segment: CircularSegment::R1R2,
        branch: EnvelopeBranch::Gate,
        axis_role: "Interpret (R1)",
        root_domain: "Verify",
        owning_crate: "liminika-runtime",
        rule_mask: "L1 LMNK profile=3, L2 LMR2!=LMSL, parent-slot coords, bounded ddmin --map",
        duality: concat!(
            "Admits deterministic L1/L2 replay, parent-divergence pinpointing, and 0-bit NI ddmin maps; ",
            "rejects same-KEK LMSL<->LMR2 transplants, tampered snapshots, and unbounded shrinking"
        ),
        positive_anchor: (
            "substrate/interpretation/runtime/tests/trace_verify_replay.rs",
            "verify_two_level_replay_first_divergence_parent_coord_and_lmr2_isolation",
        ),
        veto_anchor: (
            "substrate/interpretation/runtime/tests/trace_verify_replay.rs",
            "verify_ddmin_map_positive_controls_shrink_multi_parent_and_secret_egress_with_public_ni",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-33",
        anchor_id: "cell-app-kit-facades-and-llm-wire-split",
        title: "App Kit Five-Facade R2 Wiring, Zero-Forgery Clearance & Pure LLM Wire Split",
        segment: CircularSegment::R2Physical,
        branch: EnvelopeBranch::Gate,
        axis_role: "Realize (R2)",
        root_domain: "Contact",
        owning_crate: "liminika-kit",
        rule_mask: concat!(
            "0 OS-I/O in kit/src, Law R2=0, Copy KitError, ",
            "0 synthetic Clearance, LoopbackTarget==LoopbackEndpoint"
        ),
        duality: concat!(
            "Admits five real-OS facades over authentic Lv.1 clearances and pure R1 wire parsing; ",
            "rejects internal-memory clearance forgery, Slot Seal chimeras, and endpoint parser drift"
        ),
        positive_anchor: (
            "apps/liminika/kit/tests/kit_five_facades_e2e.rs",
            "facade5_local_llama_authentic_clearance_non_forgery_real_loopback_and_process_e2e",
        ),
        veto_anchor: (
            "apps/liminika/llama/tests/wire_replay.rs",
            "loopback_endpoint_and_target_have_zero_differential_interpretation",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-34",
        anchor_id: "cell-r0-affine-verified-link-clearance-seal",
        title: "Affine VerifiedLink Clearance Non-Forgery & Safe-Rust Minting Closure",
        segment: CircularSegment::R0R1,
        branch: EnvelopeBranch::Law,
        axis_role: "Abstract (R0)",
        root_domain: "Contact",
        owning_crate: "liminika-kernel",
        rule_mask: "VerifiedLink sealed, non-Copy/Clone JunctionLink, move-only mint(self)",
        duality: concat!(
            "Admits single-use Action/Commit clearances minted strictly inside step_kernel; ",
            "rejects Safe-Rust VerifiedLink forgery, replay clones, and unauthorized mint returns"
        ),
        positive_anchor: (
            "substrate/abstraction/kernel/src/junction.rs",
            "affine_verified_link_mints_action_and_commit_clearances_by_value",
        ),
        veto_anchor: (
            "xtask/src/gates/mod.rs",
            "forbid_unsafe_and_clearance_confinement_gates_work",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-35",
        anchor_id: "cell-ffi-single-ssot-abi-manifest-and-topology-finalize",
        title: "Single-SSOT C-ABI Manifest IR, 18 Exports & 8B-Aligned 13 Versioned PODs",
        segment: CircularSegment::R2Physical,
        branch: EnvelopeBranch::Physical,
        axis_role: "Interpret (R1)",
        root_domain: "Contact",
        owning_crate: "liminika-ffi",
        rule_mask: "18 exports, 36 PODs, 13 align(8) %8==0, 24 B ptr-free SectionView, 18 unsafe",
        duality: concat!(
            "Admits header-derived abi_manifest.json IR and atomic lmnk_topology_finalize; ",
            "rejects stale/malformed IR, alignment traps, and non-atomic error mutations"
        ),
        positive_anchor: (
            "xtask/src/render/abi_manifest.rs",
            "abi_manifest_single_ssot_derives_all_18_exports_and_36_pods",
        ),
        veto_anchor: (
            "xtask/src/render/abi_manifest.rs",
            "abi_manifest_freshness_catches_stale_and_malformed_json",
        ),
    },
    BoundaryCellSpec {
        id: "CELL-36",
        anchor_id: "cell-r1-axiom-crypto-framing-gate-and-v1-envelopes",
        title: "Axiom-Subordinate Crypto Framing Gate (Unclassified x Lacuna) & Self-Framed v1 Envelopes",
        segment: CircularSegment::R1R2,
        branch: EnvelopeBranch::Gate,
        axis_role: "Interpret (R1)",
        root_domain: "Verify",
        owning_crate: "liminika-codec",
        rule_mask: "8 B CryptoEnvelopeHeader, header_bytes % 8 == 0, PQ Exterior vs Undefined, key-first",
        duality: concat!(
            "Admits Interior envelopes (0xFF01/0xFF02/lmnkhash/lmnksig/LMSL/LMR2) through Clearance<Observed>; ",
            "rejects future-PQ Exterior, legacy names, fork bands, scheme downgrades, and key mismatches"
        ),
        positive_anchor: (
            "substrate/interpretation/codec/src/framing.rs",
            "crypto_envelope_gate_classifies_all_four_lacuna_states",
        ),
        veto_anchor: (
            "substrate/interpretation/codec/src/framing.rs",
            "seal_frame_gate_separates_future_pq_exterior_from_undefined_and_downgrade",
        ),
    },
];
