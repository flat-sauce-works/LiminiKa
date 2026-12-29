// name: xtask/src/envelope/boundary_cells.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Curated `BoundaryCell` ledger (`BOUNDARY_CELLS`) organized as a Prefix-Free width-4 x depth-4
//! `MacroCell` 4-Tree (`MACRO_CELLS`, up to `4^4 = 256` leaves) rooted 1:1 on the four
//! [`CircularLayer`] rings (`0 = Envelope`, `1 = System R0`, `2 = System R1`, `3 = System R2`).
//!
//! Tracks strictly true architectural boundaries (`BOUNDARY_CELL_MIN_LEAVES..=MACRO_CELL_MAX_LEAVES`),
//! never per-function noise. Leaf IDs (`CELL-01..CELL-40`) and `#cell-...` anchor slugs are
//! permanently immutable audit coordinates orthogonal to their spatial [`CellFoldPath`], so future
//! cells (`CELL-41+`) fold cleanly into any branch without renumbering existing cells.

use crate::envelope::invariants::{CircularSegment, EnvelopeBranch};
use crate::envelope::workspace::CircularLayer;

/// Minimum number of curated boundary cells required to span the full architecture.
pub const BOUNDARY_CELL_MIN_LEAVES: usize = 15;

/// Maximum branching fan-out at every internal node of the `MacroCell` 4-Tree (`0..=3`).
pub const MACRO_CELL_MAX_FANOUT: usize = 4;

/// Maximum hierarchical depth (`[layer, macro_slot, sub_slot, leaf_slot]`).
pub const MACRO_CELL_MAX_DEPTH: usize = 4;

/// Maximum leaf cells permitted by the width-4 x depth-4 `MacroCell` 4-Tree (`4^4 = 256`).
pub const MACRO_CELL_MAX_LEAVES: usize = 256;

/// Prefix-free hierarchical coordinate inside the width-4 x depth-4 `MacroCell` 4-Tree.
///
/// - `coords[0]` equals `layer.ordinal()` (`0..=3`: `Envelope`, `SystemR0`, `SystemR1`, `SystemR2`).
/// - `coords[1]` selects the owning [`MacroCellSpec`] slot under `layer` (`0..=3`).
/// - `coords[2]` (depth `>= 3`) and `coords[3]` (depth `== 4`) address leaves or folded sub-groups.
/// - Active coordinates (`0..depth`) lie in `0..=3`; unused trailing slots (`depth..4`) must be `0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CellFoldPath {
    /// Fixed-width coordinate slots (`[layer, macro_slot, slot2, slot3]`).
    pub coords: [u8; 4],
    /// Active path depth (`2..=4`).
    pub depth: u8,
}

impl CellFoldPath {
    /// Constructs a depth-3 leaf coordinate `[layer, macro_slot, leaf_slot, 0]`.
    pub const fn d3(layer: CircularLayer, macro_slot: u8, leaf_slot: u8) -> Self {
        Self {
            coords: [layer.ordinal(), macro_slot, leaf_slot, 0],
            depth: 3,
        }
    }

    /// Constructs a depth-4 folded leaf coordinate `[layer, macro_slot, sub_slot, leaf_slot]`.
    pub const fn d4(layer: CircularLayer, macro_slot: u8, sub_slot: u8, leaf_slot: u8) -> Self {
        Self {
            coords: [layer.ordinal(), macro_slot, sub_slot, leaf_slot],
            depth: 4,
        }
    }

    /// Returns the active coordinate slice (`&self.coords[..depth]`).
    pub fn active_coords(&self) -> &[u8] {
        let len = (self.depth as usize).min(MACRO_CELL_MAX_DEPTH);
        &self.coords[..len]
    }

    /// Returns `true` when `self` is a strict prefix of `other` (disallowed in a prefix-free tree).
    pub fn is_strict_prefix_of(&self, other: &Self) -> bool {
        self.depth < other.depth
            && self.active_coords() == &other.active_coords()[..self.depth as usize]
    }

    /// Formats active coordinates as dot-separated notation (e.g., `0.0.1` or `2.1.0.2`).
    pub fn display_dotted(&self) -> String {
        self.active_coords()
            .iter()
            .map(u8::to_string)
            .collect::<Vec<_>>()
            .join(".")
    }
}

/// Named depth-2 `MacroCell` cluster under one of the four [`CircularLayer`] rings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MacroCellSpec {
    /// Stable colorless short identifier (`MC-ENV-0`, `MC-R0-0`, `MC-R1-0`, `MC-R2-0`, ...).
    pub id: &'static str,
    /// Owning circular architectural layer (`coords[0]`).
    pub layer: CircularLayer,
    /// Zero-based slot index (`0..=3`) under `layer` (`coords[1]`).
    pub slot: u8,
    /// Colorless, domain-neutral title describing this architectural boundary cluster.
    pub title: &'static str,
}

/// Active depth-2 `MacroCell` registry across all 4 [`CircularLayer`] rings (`10` active
/// clusters, up to `16` depth-2 slots and `256` depth-4 leaves).
pub const MACRO_CELLS: &[MacroCellSpec] = &[
    MacroCellSpec {
        id: "MC-ENV-0",
        layer: CircularLayer::Envelope,
        slot: 0,
        title: "Static Envelope Constitution, Tree Hygiene & Excision Guards",
    },
    MacroCellSpec {
        id: "MC-R0-0",
        layer: CircularLayer::SystemR0,
        slot: 0,
        title: "R0 Liminal Semilattice, Width-4 Frame & Folding Laws",
    },
    MacroCellSpec {
        id: "MC-R0-1",
        layer: CircularLayer::SystemR0,
        slot: 1,
        title: "R0 Kernel Topology, Taint Triad & Affine Clearance",
    },
    MacroCellSpec {
        id: "MC-R0-2",
        layer: CircularLayer::SystemR0,
        slot: 2,
        title: "R0 Core Container Framing & Authorized Scaling",
    },
    MacroCellSpec {
        id: "MC-R1-0",
        layer: CircularLayer::SystemR1,
        slot: 0,
        title: "R1 Specification & Cryptographic Codec Framing",
    },
    MacroCellSpec {
        id: "MC-R1-1",
        layer: CircularLayer::SystemR1,
        slot: 1,
        title: "R1 Runtime Confinement, Transactional Execution & Replay",
    },
    MacroCellSpec {
        id: "MC-R1-2",
        layer: CircularLayer::SystemR1,
        slot: 2,
        title: "R1 C-ABI Boundary Gate, Prefix-Compat & Manifest IR",
    },
    MacroCellSpec {
        id: "MC-R1-3",
        layer: CircularLayer::SystemR1,
        slot: 3,
        title: "R1 Workload & Autonomous Search Adapters",
    },
    MacroCellSpec {
        id: "MC-R2-0",
        layer: CircularLayer::SystemR2,
        slot: 0,
        title: "R2 Platform Capability Layers (FS, Crypto, Net, Process)",
    },
    MacroCellSpec {
        id: "MC-R2-1",
        layer: CircularLayer::SystemR2,
        slot: 1,
        title: "R2 Application Shells & Composite Facades",
    },
];

/// One curated architectural boundary cell with paired positive and fail-closed veto witnesses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundaryCellSpec {
    /// Immutable short audit identifier (`CELL-01`..`CELL-N`), orthogonal to [`Self::fold_path`].
    pub id: &'static str,
    /// Immutable Markdown anchor slug (`cell-...`, rendered as `#cell-...`).
    pub anchor_id: &'static str,
    /// Concise boundary title.
    pub title: &'static str,
    /// Circular ring interval where this boundary sits.
    pub segment: CircularSegment,
    /// Deterministic Envelope branch governing this cell.
    pub branch: EnvelopeBranch,
    /// Prefix-free width-4 x depth-4 `MacroCell` tree coordinate (`coords[0] == owning layer`).
    pub fold_path: CellFoldPath,
    /// Position along the `Envelope / Abstract (R0) / Interpret (R1) / Realize (R2)` axis.
    pub axis_role: &'static str,
    /// Governing root domain (`Envelope`, `State`, `Contact`, `Trace`, or `Verify`).
    pub root_domain: &'static str,
    /// Primary owning workspace crate package name (FK-joined to [`crate::envelope::WORKSPACE_CRATES`]).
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

macro_rules! cell {
    (
        $id:expr, $anchor:expr, $title:expr,
        $seg:ident / $br:ident @ ($layer:ident, $m_slot:expr, $l_slot:expr), $axis:expr, $dom:expr,
        $krate:expr, $mask:expr, $dual:expr,
        + ($pf:expr, $pfn:expr),
        - ($vf:expr, $vfn:expr) $(,)?
    ) => {
        BoundaryCellSpec {
            id: $id,
            anchor_id: $anchor,
            title: $title,
            segment: CircularSegment::$seg,
            branch: EnvelopeBranch::$br,
            fold_path: CellFoldPath::d3(CircularLayer::$layer, $m_slot, $l_slot),
            axis_role: $axis,
            root_domain: $dom,
            owning_crate: $krate,
            rule_mask: $mask,
            duality: $dual,
            positive_anchor: ($pf, $pfn),
            veto_anchor: ($vf, $vfn),
        }
    };
    (
        $id:expr, $anchor:expr, $title:expr,
        $seg:ident / $br:ident @ ($layer:ident, $m_slot:expr, $s_slot:expr, $l_slot:expr),
        $axis:expr, $dom:expr, $krate:expr, $mask:expr, $dual:expr,
        + ($pf:expr, $pfn:expr),
        - ($vf:expr, $vfn:expr) $(,)?
    ) => {
        BoundaryCellSpec {
            id: $id,
            anchor_id: $anchor,
            title: $title,
            segment: CircularSegment::$seg,
            branch: EnvelopeBranch::$br,
            fold_path: CellFoldPath::d4(CircularLayer::$layer, $m_slot, $s_slot, $l_slot),
            axis_role: $axis,
            root_domain: $dom,
            owning_crate: $krate,
            rule_mask: $mask,
            duality: $dual,
            positive_anchor: ($pf, $pfn),
            veto_anchor: ($vf, $vfn),
        }
    };
}

const F_GATES_MOD: &str = "xtask/src/gates/mod.rs";
const F_AXIOMS: &str = "xtask/src/gates/axioms.rs";
const F_TREE: &str = "xtask/src/gates/tree_audit.rs";
const F_EXCISIONS: &str = "xtask/src/gates/excisions.rs";
const F_CONST: &str = "xtask/src/gates/constitution.rs";
const F_ABI_MAN: &str = "xtask/src/render/abi_manifest.rs";
const F_LIM_AXIOM: &str = "substrate/abstraction/liminal/src/axiom.rs";
const F_LIM_FRAME: &str = "substrate/abstraction/liminal/src/frame.rs";
const F_LIM_SCOPE: &str = "substrate/abstraction/liminal/src/scope.rs";
const F_KRN_TOPO: &str = "substrate/abstraction/kernel/src/topology.rs";
const F_KRN_JUNC: &str = "substrate/abstraction/kernel/src/junction.rs";
const F_KRN_STEP_TESTS: &str = "substrate/abstraction/kernel/src/step_tests.rs";
const F_KRN_DIFF: &str = "substrate/abstraction/kernel/tests/kernel_taint_diff.rs";
const F_CORE_CONT: &str = "substrate/abstraction/core/src/container.rs";
const F_CORE_VS: &str = "substrate/abstraction/core/src/vector_scale.rs";
const F_SPEC_LIB: &str = "substrate/interpretation/spec/src/lib.rs";
const F_CODEC_FRAM: &str = "substrate/interpretation/codec/src/framing.rs";
const F_CODEC_PKG: &str = "substrate/interpretation/codec/src/package.rs";
const F_CODEC_PIPE_TESTS: &str = "substrate/interpretation/codec/src/seal/pipeline_tests.rs";
const F_CODEC_RSEAL: &str = "substrate/interpretation/codec/src/retained_seal.rs";
const F_CODEC_SS: &str = "substrate/interpretation/codec/src/state_store.rs";
const F_RT_CHAIN: &str = "substrate/interpretation/runtime/tests/chained_segment_replay.rs";
const F_RT_ERR: &str = "substrate/interpretation/runtime/tests/runtime_error_matrix.rs";
const F_RT_NI: &str = "substrate/interpretation/runtime/tests/side_channel_non_interference.rs";
const F_RT_DST: &str = "substrate/interpretation/runtime/tests/whole_view_dst.rs";
const F_RT_OV: &str = "substrate/interpretation/runtime/tests/ephemeral_overlay.rs";
const F_RT_CONF: &str = "substrate/interpretation/runtime/tests/confinement.rs";
const F_RT_ZA: &str = "substrate/interpretation/runtime/tests/zero_alloc.rs";
const F_RT_CAS: &str = "substrate/interpretation/runtime/tests/shadow_cas_properties.rs";
const F_RT_MP: &str = "substrate/interpretation/runtime/tests/multi_parent_window_recall.rs";
const F_RT_TV: &str = "substrate/interpretation/runtime/tests/trace_verify_replay.rs";
const F_FFI_PTR: &str = "substrate/interpretation/ffi/src/ffi_ptr.rs";
const F_FFI_ERR: &str = "substrate/interpretation/ffi/tests/ffi_error_matrix.rs";
const F_FFI_PAR: &str = "substrate/interpretation/ffi/tests/ffi_parity_and_adversarial.rs";
const F_LLM_CONF: &str = "adapters/llm/tests/secret_confinement.rs";
const F_SH_MIR: &str = "adapters/shadow/tests/runtime_mirror_e2e.rs";
const F_FS_SLOT: &str = "platform/fs/src/slot_store.rs";
const F_FS_PG: &str = "platform/fs/src/path_guard.rs";
const F_CRYPTO: &str = "platform/crypto/src/lib.rs";
const F_NET_EP: &str = "platform/net/src/endpoint.rs";
const F_PROC_ACL: &str = "platform/process/src/acl.rs";
const F_CLI_OV: &str = "apps/liminika/cli/tests/overlay_package_isolation.rs";
const F_CLI_SP: &str = "apps/liminika/cli/tests/spec_and_package.rs";
const F_CLI_PERM: &str = "apps/liminika/cli/tests/permit_enforcement_e2e.rs";
const F_KIT_E2E: &str = "apps/liminika/kit/tests/kit_facades_e2e.rs";
const F_KIT_GW: &str = "apps/liminika/kit/tests/gateway_contract_and_tcp_e2e.rs";
const F_KIT_VC: &str = "apps/liminika/kit/tests/verify_conformance_controls.rs";
const F_LLAMA_PE: &str = "apps/liminika/llama/tests/permit_egress_e2e.rs";
const F_LLAMA_SA: &str = "apps/liminika/llama/tests/stream_arbiter_pipeline.rs";
const F_LLAMA_FI: &str = "apps/liminika/llama/tests/fault_injection_and_confinement.rs";
const F_LLAMA_WR: &str = "apps/liminika/llama/tests/wire_replay.rs";

/// Curated true architectural boundary cells (`40` cells across all 4 circular layers,
/// 5 ring segments, and 4 deterministic Envelope branches).
pub const BOUNDARY_CELLS: &[BoundaryCellSpec] = &[
    // --- Layer 0: Envelope (MC-ENV-0 @ 0.0) ---
    cell!(
        "CELL-01", "cell-envelope-dag-axioms",
        "Workspace DAG & Envelope Axioms EA-01..EA-05",
        EnvelopeSystem / Static @ (Envelope, 0, 0), "Envelope", "Envelope", "xtask",
        "Law R2/R3 = 0, ZeroExt(substrate+adapters)",
        "Admits unidirectional R0<-R1<-R2/App edges; cuts reverse deps and unapproved std capabilities",
        + (F_GATES_MOD, "workspace_crate_specs_have_unique_ids_and_valid_dag_references"),
        - (F_AXIOMS, "adversarial_positive_and_negative_controls_for_rust_ir_and_axioms_ea01_ea03_ea05"),
    ),
    cell!(
        "CELL-02", "cell-envelope-circular-tree",
        "Circular 4-Layer Path Membership & <= 4 Subdirectory Ceiling",
        HumanEnvelope / Static @ (Envelope, 0, 1), "Envelope", "Envelope", "xtask",
        "Every path in CircularLayer, subdirs <= 4",
        "Admits deterministically classified paths within <= 4 fan-out; rejects floating dirs and bloat",
        + (F_TREE, "positive_and_negative_controls_for_circular_path_membership"),
        - (F_TREE, "positive_and_negative_controls_for_subdir_ceiling"),
    ),
    cell!(
        "CELL-03", "cell-envelope-excision-guard",
        "Five-Clause ExcisionGuard (Permanent <= 8 & EA-05 Migration Expiry)",
        HumanEnvelope / Static @ (Envelope, 0, 2), "Envelope", "Envelope", "xtask",
        "Permanent <= 8, workspace_ver < prune_at",
        "Admits clean replacements and live tombstones; rejects resurrected paths/idents and ghost or overdue guards",
        + (F_EXCISIONS, "clause4_positive_control_checks_fire_for_every_permanent_excision_record"),
        - (F_EXCISIONS, "clause2_and_clause3_controls_for_overdue_migrations_permanent_cap_and_ghost_paths"),
    ),
    cell!(
        "CELL-04", "cell-envelope-unsafe-declassify",
        "Unsafe Air-Gap (17/18 forbid) & Declassify Constitution",
        EnvelopeSystem / Static @ (Envelope, 0, 3), "Envelope", "Envelope", "xtask",
        "forbid(unsafe_code), declassify == 5, NoStringError",
        concat!(
            "Admits audited FFI thin shell and explicit declassify gate; ",
            "rejects unsafe leaks and string-bearing security errors"
        ),
        + (F_CONST, "positive_and_negative_controls_for_unsafe_constitution_and_allow_gate"),
        - (F_CONST, "positive_and_negative_controls_for_declassify_constitution_and_security_errors"),
    ),
    // --- Layer 1: System R0 (MC-R0-0 @ 1.0, depth-4 folded 3+2; MC-R0-1 @ 1.1; MC-R0-2 @ 1.2) ---
    cell!(
        "CELL-05", "cell-r0-lacuna-clearance",
        "Acyclic 4-Value Lacuna Semilattice & Affine Clearance Mint",
        R0R1 / Law @ (SystemR0, 0, 0, 0), "Abstract (R0)", "State", "liminika-liminal",
        "U < I < E < Undef (acyclic), mint_verified confined",
        concat!(
            "Admits monotone lossless Lacuna joins and proven contact clearances; ",
            "rejects fault erasure or unauthorized minting"
        ),
        + (F_LIM_AXIOM, "lacuna_fold_lossless_satisfies_bounded_join_semilattice_laws"),
        - (F_LIM_AXIOM, "contact_proof_gating_and_downward_relaxation_preserve_invariants"),
    ),
    cell!(
        "CELL-06", "cell-r0-width4-rule-table",
        "Universal Width-4 Frame (Lanes4 & 64 B LacunaRuleTable)",
        R0R1 / Law @ (SystemR0, 0, 0, 1), "Abstract (R0)", "State", "liminika-liminal",
        "ALLOWED[max_in] = [0b0001, 0b1011, 0b1101, 0b1000], active_mask <= 0x0F",
        concat!(
            "Admits position-preserving 256-state width-4 frames under active_mask and constitutional ",
            "tables; rejects inactive-lane garbage, invalid masks, and fault-masking rules"
        ),
        + (F_LIM_FRAME, "lacuna_rule_table_enforces_four_partition_constitution_across_all_256_states"),
        - (F_LIM_FRAME, "lanes4_enforces_active_mask_boundary_cases_and_preserves_all_256_positions"),
    ),
    cell!(
        "CELL-07", "cell-r0-reject-filter-pathless",
        "Monotone RejectFilter & PathBound -> Pathless Boundary Stripping",
        R0R1 / Law @ (SystemR0, 0, 0, 2), "Abstract (R0)", "Verify", "liminika-liminal",
        "Base o Filter >= Base, depth <= 4, strip_path()",
        concat!(
            "Admits monotone tightening and explicit path stripping before physical handoff; ",
            "rejects relaxation or depth overflow"
        ),
        + (F_LIM_FRAME, "reject_filter_laws_and_structural_diff_hold"),
        - (F_LIM_FRAME, "boundary_path_and_path_stripping_enforce_depth_cap"),
    ),
    cell!(
        "CELL-08", "cell-r0-cross-space-folding",
        "Cross-Space Pulse Folding & Privilege Stripping",
        R0R1 / Law @ (SystemR0, 0, 1, 0), "Abstract (R0)", "Contact", "liminika-liminal",
        "strip(LOCAL_PRIVILEGE), validate(BoundaryPulse)",
        concat!(
            "Admits locality signatures and active tags across legal links; ",
            "strips local privileges and rejects malformed pulses"
        ),
        + (F_LIM_SCOPE, "cross_space_folding_preserves_locality_sig_and_strips_privileges"),
        - (F_LIM_SCOPE, "cross_space_folding_propagates_pulse_active_tags_and_rejects_invalid_pulses"),
    ),
    cell!(
        "CELL-09", "cell-r0-ffi-width4-shadow",
        "Width-4 Zone-Typed Shadow & C-ABI lmnk_shadow_select_best",
        R0R1 / Law @ (SystemR0, 0, 1, 1), "Abstract (R0)", "Contact", "liminika-liminal",
        "width=4, required_mask non-fallback, Public!=Confined, min_size=80/24",
        concat!(
            "Admits deterministic 4-tier total-order convergence across Public/Confined zones; ",
            "rejects zone leaks, VETOED|MASKED conflicts, inactive garbage, and mid-array truncation"
        ),
        + (F_FFI_PAR, "shadow_select_best_rust_ffi_parity_and_zone_isolation"),
        - (F_FFI_ERR, "category10_shadow_select_best_error_matrix_and_atomicity"),
    ),
    cell!(
        "CELL-10", "cell-r0-validated-topology",
        "Lv.1 ValidatedTopology & Zero-Reserved-Bit Admission",
        R0R1 / Gate @ (SystemR0, 1, 0), "Abstract (R0)", "State", "liminika-kernel",
        "ports <= 16, lanes <= 8, reserved == 0",
        concat!(
            "Admits verified topology matrices into hot-path stepping; ",
            "rejects invalid masks, clauses, and nonzero reserved bytes"
        ),
        + (F_KRN_TOPO, "topology_validation_enforces_masks_and_clauses"),
        - (F_KRN_TOPO, "validated_topology_all_six_errors_and_all_reserved_bytes_fail_closed"),
    ),
    cell!(
        "CELL-11", "cell-r0-taint-triad-kernel",
        "Lv.1 Three-Way Turn-Taint Triad & Egress Clearance Revocation",
        R0R1 / Law @ (SystemR0, 1, 1), "Abstract (R0)", "Contact", "liminika-kernel",
        "SECRET & UNTRUSTED_IN & EGRESS_SINK => Veto",
        "Admits non-tainted or confined internal lanes; revokes Action/Commit clearances in lockstep on tainted egress",
        + (F_KRN_DIFF, "inv08_kernel_taint_independent_reference_differential_sweep"),
        - (F_KRN_STEP_TESTS, "blocked_egress_port_revokes_clearance_counts_in_lockstep_with_pulse"),
    ),
    cell!(
        "CELL-12", "cell-r0-affine-verified-link-clearance-seal",
        "Affine VerifiedLink Clearance Non-Forgery & Safe-Rust Minting Closure",
        R0R1 / Law @ (SystemR0, 1, 2), "Abstract (R0)", "Contact", "liminika-kernel",
        "VerifiedLink sealed, non-Copy/Clone JunctionLink, move-only mint(self)",
        concat!(
            "Admits single-use Action/Commit clearances minted strictly inside step_kernel; ",
            "rejects Safe-Rust VerifiedLink forgery, replay clones, and unauthorized mint returns"
        ),
        + (F_KRN_JUNC, "affine_verified_link_mints_action_and_commit_clearances_by_value"),
        - (F_GATES_MOD, "forbid_unsafe_and_clearance_confinement_gates_work"),
    ),
    cell!(
        "CELL-13", "cell-r0-container-vector-scale",
        "Lv.2 LMNK Container Framing & Authorized Vector Scaling",
        R0R1 / Physical @ (SystemR0, 2, 0), "Abstract (R0)", "State", "liminika-core",
        "CRC32 exact, padding == 0, authorized(Clearance)",
        concat!(
            "Admits integrity-verified containers and cleared vector updates; ",
            "rejects tampered CRC, slack bytes, or vetoed scales"
        ),
        + (F_CORE_CONT, "container_roundtrip_crc_tamper_duplicate_and_local_portable_reject"),
        - (F_CORE_VS, "scale_authorized_rejects_vetoed_infeasible_and_egress_blocked_decisions"),
    ),
    // --- Layer 2: System R1 (MC-R1-0 @ 2.0; MC-R1-1 @ 2.1 depth-4 3+3+3; MC-R1-2 @ 2.2; MC-R1-3 @ 2.3) ---
    cell!(
        "CELL-14", "cell-r1-four-root-domains",
        "4 Root Domains (State/Contact/Trace/Verify) & Active-Only-Cites-Active",
        HumanEnvelope / Gate @ (SystemR1, 0, 0), "Interpret (R1)", "Verify", "liminika-spec",
        "root=state, child=inherit, Active -/-> Passive",
        "Admits Active->Active and Passive->Any observation; rejects Active parenting or observing Passive domains",
        + (F_SPEC_LIB, "four_root_domains_inherit_render_roundtrip_and_enforce_active_only_cites_active"),
        - (F_RT_ERR, "four_root_domains_inherit_and_gate_active_only_cites_active"),
    ),
    cell!(
        "CELL-15", "cell-r1-spec-detach-local",
        ".lmnk Canonical Detach-Local & Portable/Local Partitioning",
        HumanEnvelope / Gate @ (SystemR1, 0, 1), "Interpret (R1)", "State", "liminika-spec",
        "detach_local(doc) strips zone = confined, 0 float",
        concat!(
            "Admits deterministic portable blueprints preserving public_base_crc32; ",
            "rejects portable child under confined parent"
        ),
        + (F_SPEC_LIB, "parses_six_orthogonal_axes_resources_and_detaches_confined_cleanly"),
        - (F_SPEC_LIB, "rejects_portable_child_under_confined_parent_and_float_literals"),
    ),
    cell!(
        "CELL-16", "cell-r1-axiom-crypto-framing-gate-and-v1-frames",
        "Axiom-Subordinate Crypto Framing Gate (Unclassified x Lacuna) & Self-Framed v1 Frames",
        R1R2 / Gate @ (SystemR1, 0, 2), "Interpret (R1)", "Verify", "liminika-codec",
        "8 B CryptoFrameHeader, header_bytes % 8 == 0, PQ Exterior vs Undefined, key-first",
        concat!(
            "Admits Interior frames (0xFF01/0xFF02/lmnkhash/lmnksig/LMSL/LMSR/LMSN) via Clearance<Observed>; ",
            "rejects future-PQ Exterior, legacy names, fork bands, scheme downgrades, and key mismatches"
        ),
        + (F_CODEC_FRAM, "crypto_frame_gate_classifies_all_four_lacuna_states"),
        - (F_CODEC_FRAM, "seal_frame_gate_separates_future_pq_exterior_from_undefined_and_downgrade"),
    ),
    cell!(
        "CELL-17", "cell-r1-r2-port-codecs",
        "R1 Per-File Slot Seal (.a/.b.lmnkl) & .lmnkp Codecs Over Copy 0-String Ports",
        R1R2 / Gate @ (SystemR1, 0, 3), "Interpret (R1)", "State", "liminika-codec",
        "36-state A/B LMSL Slot Seal, 3-stage .lmnkp ZIP reject",
        concat!(
            "Admits authenticated A/B sealed slots and portable archives over abstract ports; ",
            "rejects KEK unwrap rollback, downgrade, smuggling, and surplus entries"
        ),
        + (F_CODEC_PIPE_TESTS, "exhaustive_36_state_slot_matrix_and_unauthenticated_save_seq_rollback_defense"),
        - (F_CODEC_PKG, "canonical_store_zip_rejects_surplus_entries_misaligned_resources_and_non_canonical_ts"),
    ),
    cell!(
        "CELL-18", "cell-r1-frame-boundary-release",
        "FrameBoundary<Src, Dst> & Residency vs Persistent Release",
        R1R2 / Gate @ (SystemR1, 1, 0, 0), "Interpret (R1)", "State", "liminika-runtime",
        "Src != Dst, A::Undefined == B::Unobserved, HumanWitness",
        concat!(
            "Admits cross-frame fault handoff with Suspended(FaultIsolated) latch and RAM scrub; ",
            "rejects same-frame relaxation or unwitnessed disk wipe"
        ),
        + (F_RT_ERR, "residency_vs_persistent_release_frame_boundary_and_public_in_memory_facade"),
        - (F_CODEC_SS, "dormant_space_state_zero_scrub_clears_all_confidential_fields"),
    ),
    cell!(
        "CELL-19", "cell-r1-public-non-interference",
        "PublicOnly WholeView 0-Bit Non-Interference & Zero-Touch",
        R0R1 / Law @ (SystemR1, 1, 0, 1), "Interpret (R1)", "Trace", "liminika-runtime",
        "PublicOnly cap Confined == empty (0-bit delta)",
        "Admits public telemetry without touching confined spaces; rejects any bit drift in PublicOnly whole views",
        + (F_RT_NI, "public_path_zero_touch_deterministic_iteration_invariance_0_vs_256_local_only"),
        - (F_RT_DST, "dst_non_interference_positive_control"),
    ),
    cell!(
        "CELL-20", "cell-r1-confinement-biba-broadcast",
        "Runtime Confinement: Biba Integrity Pinning, BroadcastProfile & Debug Inspector",
        R0R1 / Gate @ (SystemR1, 1, 0, 2), "Interpret (R1)", "Verify", "liminika-runtime",
        "Biba(RuntimeId, public_base_crc32, public_macro_epoch), BroadcastProfile 0-bit NI, release OFF",
        concat!(
            "Admits matched-pin confined overlays and PublicOnly broadcast frames with 0-bit NI; ",
            "rejects cross-runtime handles, public-epoch drift, confined ops under lockout, and release debug-inspector"
        ),
        + (F_RT_CONF, "biba_integrity_pin_blocks_cross_runtime_handles_and_public_epoch_drift"),
        - (F_RT_CONF, "broadcast_profile_enforces_irreversible_lockout_and_zero_bit_non_interference"),
    ),
    cell!(
        "CELL-21", "cell-r1-ephemeral-overlay-commit",
        "EphemeralOverlay Isolation & Clearance<Commit> Promotion Gate",
        R0R1 / Gate @ (SystemR1, 1, 1, 0), "Interpret (R1)", "Trace", "liminika-runtime",
        "Unpromoted => 0 B in .lmnkp, Promote requires Commit",
        concat!(
            "Admits isolated tentative overlays and authorized commit promotions; ",
            "rejects leakage into portable packages or stale handles"
        ),
        + (F_RT_OV, "ephemeral_overlay_lifecycle_non_interference_delete_state_and_commit_promotion"),
        - (F_CLI_OV, "unpromoted_ephemeral_overlay_writes_zero_bytes_into_lmnkp_package"),
    ),
    cell!(
        "CELL-22", "cell-r1-shadow-cas-zero-alloc",
        "Runtime Tree-Borrows CAS, Nominal Zero-Alloc InlineList & Width-4 Shadow",
        R0R1 / Gate @ (SystemR1, 1, 1, 1), "Interpret (R1)", "State", "liminika-runtime",
        "Reserved->Active|Disabled, 4-tuple CAS, 0 B nominal, 0 premature evict",
        concat!(
            "Admits 0-alloc nominal single-space turns and single-winner width-4 Shadow commits; ",
            "rejects cross-zone arena sharing, required_mask fallback, and premature on_slot_evicted"
        ),
        + (F_RT_ZA, "nominal_single_space_resident_turn_and_disabled_abort_allocate_zero_bytes"),
        - (F_RT_CAS, "deferred_eviction_hook_never_fires_on_hook_sibling_or_cross_link_failure"),
    ),
    cell!(
        "CELL-23", "cell-r1-multiparent-dag-provenance-pin4",
        "Multi-Parent One-Way DAG, Diamond Single-Visit & Tree-Borrows ProvenancePin4",
        R0R1 / Gate @ (SystemR1, 1, 1, 2), "Interpret (R1)", "State", "liminika-runtime",
        "parents <= 4, required_parent_mask non-fallback, Protected vs Frozen pin",
        concat!(
            "Admits diamond-safe single-visit CSR traversal/unfold and matched-epoch provenance pins; ",
            "rejects required-parent fallback, heterogeneous domain omission, and parent drift"
        ),
        + (F_RT_MP, "multi_parent_diamond_dag_single_visit_and_provenance_pin4_lifecycle"),
        - (F_RT_MP, "required_parent_mask_blocks_child_and_shadow_without_fallback"),
    ),
    cell!(
        "CELL-24", "cell-r1-window-frame-zone-recall",
        "Active/Staging +-4 WindowFrame & Zone-Separated Disposable Recall (EA-04)",
        R0R1 / Law @ (SystemR1, 1, 2, 0), "Interpret (R1)", "Trace", "liminika-runtime",
        "rel_depth in -4..=4, Undefined precedes release, PublicRecall != ConfinedRecall",
        concat!(
            "Admits double-buffered +-4 window focus and 0-bit NI public recall; ",
            "rejects Undefined focus release, confined recall under lockout, and cross-zone leaks"
        ),
        + (F_RT_MP, "window_frame_double_buffer_short_circuit_and_zero_bit_non_interference"),
        - (F_RT_MP, "zone_separated_recall_ea04_scrub_and_zero_bit_non_interference"),
    ),
    cell!(
        "CELL-25", "cell-r1-trace-zone-zero-alloc",
        "Zone-Separated Zero-Alloc Trace Stores, IngressSkeleton Rings & Broadcast Scrub",
        R0R1 / Law @ (SystemR1, 1, 2, 1), "Interpret (R1)", "Trace", "liminika-runtime",
        "64 B record, 2-zone IngressRing, Skip/Nominal 0-emit, 0 B abort, Public!=Confined",
        concat!(
            "Admits 0-alloc trace/ingress recording with 0-bit paired-world NI and LMNK profile=3; ",
            "rejects SpaceId(0) ambiguity, INV-11 failed-turn records, and confined leaks under lockout"
        ),
        + (F_RT_TV, "trace_zone_separation_paired_world_zero_bit_ni_and_broadcast_scrub"),
        - (F_RT_TV, "trace_critical_pinning_saturation_routine_coalescing_and_shadow_eval_emission"),
    ),
    cell!(
        "CELL-26", "cell-r1-verify-replay-ddmin-map",
        "Two-Level Ingress-Snapshot Replay (LMSR), FirstDivergenceCell & ddmin --map",
        R1R2 / Gate @ (SystemR1, 1, 2, 2), "Interpret (R1)", "Verify", "liminika-runtime",
        "L1 LMNK profile=3, L2 LMSR!=LMSL, parent-slot coords, bounded ddmin --map",
        concat!(
            "Admits deterministic L1/L2 replay, parent-divergence pinpointing, and 0-bit NI ddmin maps; ",
            "rejects same-KEK LMSL<->LMSR transplants, tampered snapshots, and unbounded shrinking"
        ),
        + (F_RT_TV, "verify_two_level_replay_first_divergence_parent_coord_and_lmsr_isolation"),
        - (F_RT_TV, "verify_ddmin_map_positive_controls_shrink_multi_parent_and_secret_egress_with_public_ni"),
    ),
    cell!(
        "CELL-27", "cell-ffi-prefix-compat-atomicity",
        "C-ABI 0x0000_0B00 Bidirectional Prefix-Compat & Error Atomicity",
        R2Physical / Physical @ (SystemR1, 2, 0), "Interpret (R1)", "Contact", "liminika-ffi",
        "align <= 8, Case A/B Miri 0 UB, 0 B error delta",
        concat!(
            "Admits natural-aligned POD prefix windows across DLL/caller versions; ",
            "rejects non-zero unknown tails, overlap, and partial error writes"
        ),
        + (F_FFI_PTR, "synthetic_v10_to_v11_prefix_compat_case_a_and_case_b_are_sound_under_miri"),
        - (F_FFI_ERR, "category6_ffi_error_atomicity_preserves_caller_outputs_byte_exact"),
    ),
    cell!(
        "CELL-28", "cell-ffi-public-eval-table",
        "C-ABI lmnk_eval_public_default & O(1) LacunaRuleTable Constitution",
        R0R1 / Physical @ (SystemR1, 2, 1), "Interpret (R1)", "Contact", "liminika-ffi",
        "0 alloc, 0 runtime dep, O(1) ALLOWED[max_in]",
        concat!(
            "Admits valid public inputs and constitutional 64 B tables; ",
            "rejects unvalidated table corruption, secret tags, and invalid fault codes"
        ),
        + (F_FFI_PAR, "public_default_lacuna_table_and_prefix_compat_parity"),
        - (F_FFI_ERR, "category9_public_eval_lacuna_table_and_prefix_compat_error_matrix"),
    ),
    cell!(
        "CELL-29", "cell-ffi-single-ssot-abi-manifest-and-topology-finalize",
        "Single-SSOT C-ABI Manifest IR, 18 Exports & 8B-Aligned 13 Versioned PODs",
        R2Physical / Physical @ (SystemR1, 2, 2), "Interpret (R1)", "Contact", "liminika-ffi",
        "18 exports, 36 PODs, 13 align(8) %8==0, 24 B ptr-free SectionView, 18 unsafe",
        concat!(
            "Admits header-derived abi_manifest.json IR and atomic lmnk_topology_finalize; ",
            "rejects stale/malformed IR, alignment traps, and non-atomic error mutations"
        ),
        + (F_ABI_MAN, "abi_manifest_single_ssot_derives_all_18_exports_and_36_pods"),
        - (F_ABI_MAN, "abi_manifest_freshness_catches_stale_and_malformed_json"),
    ),
    cell!(
        "CELL-30", "cell-adapter-llm-confinement",
        "Adapter LLM ConfinedText, Zero-Touch Packer & Persistent Recall Veto",
        R0R1 / Law @ (SystemR1, 3, 0), "Interpret (R1)", "Contact", "liminika-llm",
        "Zero-touch(Public vs Confined), TraceBank egress veto",
        concat!(
            "Admits public context packing without reading confined items; ",
            "vetoes tainted egress even after cold slot eviction"
        ),
        + (F_LLM_CONF, "public_sketch_index_and_packer_zero_touch_0_vs_256_confined_items"),
        - (F_LLM_CONF, "persistent_lmnkl_trace_bank_vetoes_egress_after_slot_eviction"),
    ),
    cell!(
        "CELL-31", "cell-adapter-shadow-zone-tree-and-mirror-commit",
        "Adapter Shadow Zone-Monotonic Width-4 Tree, Unobserved-Safe Budget & 0x0403 Single-Commit Mirror",
        R0R1 / Law @ (SystemR1, 3, 1), "Interpret (R1)", "Contact", "liminika-shadow",
        "0 float/ext/fs, WASM, Public!=Confined EA-04 scrub, Option<u8> telemetry, 1-commit 0x0403 NI",
        concat!(
            "Admits pure-integer width-4 x depth-4 public/confined shadow trees with lossless 0x0403 mirror replay; ",
            "rejects zone contamination, untrusted constraint handles, empty frontiers, and cross-zone commits"
        ),
        + (F_SH_MIR, "three_point_asymmetric_shadow_mirror_e2e_and_confined_zero_bit_ni"),
        - (F_SH_MIR, "runtime_bridge_fail_closed_veto_and_all_bridge_error_variants"),
    ),
    // --- Layer 3: System R2 (MC-R2-0 @ 3.0; MC-R2-1 @ 3.1) ---
    cell!(
        "CELL-32", "cell-platform-fs-contract",
        "Platform FS RawSlotStore Parity & Symlink/Path Confinement",
        R1R2 / Physical @ (SystemR2, 0, 0), "Realize (R2)", "State", "liminika-platform-fs",
        "MemorySlotStore == FsSlotStore, 0 symlink escape",
        concat!(
            "Admits atomic canonical slot persistence matching in-memory semantics; ",
            "rejects symlinks, junctions, ADS, and path traversal"
        ),
        + (F_FS_SLOT, "memory_and_fs_slot_stores_satisfy_identical_raw_slot_store_contract"),
        - (F_FS_PG, "confined_path_rejects_symlink_or_junction_root_itself"),
    ),
    cell!(
        "CELL-33", "cell-platform-crypto-sealing",
        "Platform Crypto Isolated Sealing & Strict Key/Nonce Validation",
        R1R2 / Physical @ (SystemR2, 0, 1), "Realize (R2)", "Verify", "liminika-platform-crypto",
        "BLAKE3 + Ed25519 verify_strict, OS CSPRNG",
        concat!(
            "Admits authenticated package seals and nonzero OS entropy; ",
            "rejects weak Ed25519 keys, zero seeds, and tampered payloads"
        ),
        + (F_CLI_SP, "test_lmnkp_detach_local_preserves_public_base_crc32_and_seals_immutable_resources"),
        - (F_CRYPTO, "os_nonce_and_ed25519_verify_strict_reject_weak_keys_and_zero_seeds"),
    ),
    cell!(
        "CELL-34", "cell-platform-net-loopback",
        "Platform Net Strict Numeric Loopback & Mandatory Permit-Gated Connect",
        R2Physical / Gate @ (SystemR2, 0, 2), "Realize (R2)", "Contact", "liminika-platform-net",
        "127.0.0.1/[::1] only, 0 unguarded connect(), EgressPermit != LoopbackConfinedPermit",
        concat!(
            "Admits numeric loopback connections strictly via Clearance-minted EgressPermit or ",
            "LoopbackConfinedPermit; rejects DNS, LAN/WAN, port 0, zero CRC, and cross-zone forgery"
        ),
        + (F_NET_EP, "accepts_strict_numeric_loopback_and_rejects_dns_lan_public_and_port_zero"),
        - (F_LLAMA_PE, "real_kernel_action_clearance_gates_loopback_connect_and_blocks_internal_forgery"),
    ),
    cell!(
        "CELL-35", "cell-platform-process-acl-launcher",
        "Platform Process System32 ACL & Clearance-Gated Verified Launcher",
        R2Physical / Physical @ (SystemR2, 0, 3), "Realize (R2)", "Verify", "liminika-platform-process",
        "System32 absolute path, strict SID, Clearance<Commit> + clean JunctionMatchInfo",
        concat!(
            "Admits validated owner SIDs and Lv.1 Commit-minted verified spawns; ",
            "rejects malformed SIDs, relative/symlink paths, and tainted clearances"
        ),
        + (F_PROC_ACL, "whoami_csv_sid_parser_handles_cp932_commas_and_rejects_malformed_sids"),
        - (F_CLI_PERM, "real_kernel_commit_clearance_enforces_taint_rejection_and_verified_spawn"),
    ),
    cell!(
        "CELL-36", "cell-app-kit-facades-and-llm-wire-split",
        "App Kit R2 Facade Wiring, Zero-Forgery Clearance & Pure LLM Wire Split",
        R2Physical / Gate @ (SystemR2, 1, 0), "Realize (R2)", "Contact", "liminika-kit",
        concat!(
            "0 OS-I/O in kit/src, Law R2=0, Copy KitError, ",
            "0 synthetic Clearance, LoopbackTarget==LoopbackEndpoint"
        ),
        concat!(
            "Admits real-OS facades over authentic Lv.1 clearances and pure R1 wire parsing; ",
            "rejects internal-memory clearance forgery, mixed-slot seal blends, and endpoint parser drift"
        ),
        + (F_KIT_E2E, "facade5_local_llama_authentic_clearance_non_forgery_real_loopback_and_process_e2e"),
        - (F_LLAMA_WR, "loopback_endpoint_and_target_have_zero_differential_interpretation"),
    ),
    cell!(
        "CELL-37", "cell-app-llama-wire-arbiter",
        "App Llama 3-Stage PublicStreamArbiter / ConfinedStreamArbiter & Zero-Leak Wire Confinement",
        R2Physical / Gate @ (SystemR2, 1, 1), "Realize (R2)", "Contact", "liminika-llama",
        "cache_prompt=false (confined), 0 canary leak",
        concat!(
            "Admits Lv.1-arbitrated guard elevation over loopback streams; ",
            "rejects secret canary leakage into wire errors, EventSink, or KV latches"
        ),
        + (F_LLAMA_SA, "three_stage_stream_arbiter_elevates_low_priority_guards_over_43_competing_facts"),
        - (F_LLAMA_FI, "secret_canary_zero_leak_across_wire_errors_eventsink_and_kv_taint_latch"),
    ),
    cell!(
        "CELL-38", "cell-app-kit-pluggable-gateway-boundary",
        "App Kit Pluggable Inbound Gateway, Independent Security Boundary & Loopback Listener",
        R2Physical / Gate @ (SystemR2, 1, 2), "Realize (R2)", "Contact", "liminika-kit",
        "WASM --no-default-features, 0 std::net in kit, Host/Origin/SFS/CT-Bearer pre-body, 0-thread 503",
        concat!(
            "Admits numeric-loopback Bearer-authenticated Keep-Alive/SSE across memory & TCP ports; ",
            "rejects smuggling, DNS/cross-site, Slowloris, and concurrency saturation pre-body"
        ),
        + (F_KIT_GW, "gateway_real_loopback_tcp_keepalive_sse_parity_and_clean_shutdown_e2e"),
        - (F_KIT_GW, "gateway_real_loopback_tcp_veto_smuggling_cross_site_auth_slowloris_and_saturation_e2e"),
    ),
    cell!(
        "CELL-39", "cell-app-kit-shadow-three-mode-conformance",
        "App Kit Shadow Three-Mode Composition & Dynamic Conformance Engine",
        R2Physical / Law @ (SystemR2, 1, 3), "Realize (R2)", "Verify", "liminika-kit",
        "3 modes (control/telemetry/verify), 3+1 targets, 0-bit NI, ddmin 1-minimal, 0 host path",
        concat!(
            "Admits deterministic WASM/native conformance suites across downward and upward targets; ",
            "shrinks and reports broken invariants fail-closed with zero canary or host-path leakage"
        ),
        + (F_KIT_VC, "pillar2_builtin_targets_hit_count_guard_proves_non_vacuous_execution"),
        - (F_KIT_VC, "pillar1_and_pillar4_broken_target_sensitivity_1_minimality_and_sanitized_reports"),
    ),
    cell!(
        "CELL-40", "cell-r1-folded-retained-archive-lmsn-and-0x0405-trace",
        "R1 Folded 4^d Retained Archive (.lmnkb/LMSN), 0x0405 Trace Refs & Chained Replay",
        R0R1 / Law @ (SystemR1, 1, 3, 0), "Interpret (R1)", "Trace", "liminika-runtime",
        "4^d .lmnkb + LMSN dual AAD, 0x0405 public refs, chained 0x0403 replay + 2-tier ddmin",
        concat!(
            "Admits 10,240-turn 40-segment hash-chained replay with 0x0405 refs and two-tier ddmin; ",
            "rejects 3-way LMSN/LMSL/LMSR cross-transplants, dual-AAD swaps, zero nonces, and PQ Exterior"
        ),
        + (F_RT_CHAIN, "chained_10240_turn_replay_with_0x0405_retained_refs_and_step_5000_two_level_ddmin"),
        - (F_CODEC_RSEAL, "lmsn_three_way_cross_transplant_dual_aad_nonce_downgrade_and_pq_exterior"),
    ),
];
