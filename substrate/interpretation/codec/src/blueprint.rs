// name: substrate/interpretation/codec/src/blueprint.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Static graph blueprint types, deterministic CRC32 digests, public-eligibility predicate, and
//! fail-closed [`audit_blueprint`] single-source-of-truth verifier (`0` external deps, `0 float`,
//! `0 std::fs`, `0 unsafe`, WASM-compatible).
//!
//! Decouples pure static structural auditing (`liminika-codec`, `spec -> codec`) from runtime
//! CSR execution tables (`liminika-runtime`, `codec -> runtime`) without duplicating validation or
//! digest logic.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use liminika_core::compute_crc32_ieee;
use liminika_kernel::{
    PhysicalBoundSpec, ResidualPolicy, SpaceTopology, TopologyError, ValidatedTopology,
};
use liminika_liminal::{
    CROSS_SPACE_PROPAGATED_TAG_MASK, MAX_POLICY_CLAUSES, MAX_PORTS, MAX_TAG_CLAUSES,
    POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET,
    POLICY_TAG_TAINTED_EGRESS_TRIAD_MASK, PolicyTag, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS,
    TemporalKind, propagate_upward, restrict_blocks_egress,
};

use crate::RUNTIME_BOUND_AXES;
use crate::clock::AbsenceClockMode;
use crate::path_policy::{
    PathCollisionIndex, PathGuardError, PathSyntaxReason, validate_archive_relative_path,
    validate_logical_state_locator,
};

/// Four invariant colorless root domains (`LayerDepth = 1`) partitioned into Active
/// (`State`, `Contact`) and Passive (`Trace`, `Verify`).
///
/// Enforced fail-closed by [`audit_blueprint`] (`GateEnvelope`): Active spaces may cite only
/// Active spaces via parent chains or cross-boundary links, preserving zero observer effect for
/// Passive domains.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum RootDomain {
    /// Active internal state domain (root default).
    #[default]
    State = 0,
    /// Active external contact domain (parent of external adapters).
    Contact = 1,
    /// Passive observation domain (zero observer effect).
    Trace = 2,
    /// Passive introspection domain (zero observer effect).
    Verify = 3,
}

impl RootDomain {
    /// Returns the deterministic 1-byte wire/hash discriminant (`0..=3`).
    #[inline(always)]
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Returns `true` for Active domains (`State` or `Contact`).
    #[inline(always)]
    #[must_use]
    pub const fn is_active(self) -> bool {
        matches!(self, Self::State | Self::Contact)
    }

    /// Returns `true` for Passive domains (`Trace` or `Verify`).
    #[inline(always)]
    #[must_use]
    pub const fn is_passive(self) -> bool {
        !self.is_active()
    }

    /// Returns the canonical lowercase keyword (`"state"`, `"contact"`, `"trace"`, or `"verify"`).
    #[inline(always)]
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::State => "state",
            Self::Contact => "contact",
            Self::Trace => "trace",
            Self::Verify => "verify",
        }
    }
}

impl From<liminika_spec::SpecRootDomain> for RootDomain {
    #[inline(always)]
    fn from(dom: liminika_spec::SpecRootDomain) -> Self {
        match dom {
            liminika_spec::SpecRootDomain::State => Self::State,
            liminika_spec::SpecRootDomain::Contact => Self::Contact,
            liminika_spec::SpecRootDomain::Trace => Self::Trace,
            liminika_spec::SpecRootDomain::Verify => Self::Verify,
        }
    }
}

/// Unique dense index identifying one space inside a compiled topology graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpaceId(pub u32);

impl SpaceId {
    /// Returns the dense zero-based array index of this space.
    #[inline(always)]
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Opaque handle linking a space to an external domain executor slot (e.g., an isolated adapter
/// index) without exposing any executor-specific structures inside `substrate/`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExecutorSlotId(pub u32);

/// Relative backing storage paths for a dormant space (validated through `path_policy`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageLocator {
    /// Relative POSIX path of the portable `.lmnk` boundary blueprint.
    pub blueprint_rel: String,
    /// Optional relative POSIX path of the local-only `.lmnkl` dormant state file.
    pub state_rel: Option<String>,
}

/// Declarative non-unfolding cross-boundary observation link before compiling into an
/// [`AuditedBlueprint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CrossBoundaryLinkBlueprint {
    /// Observing space index inside [`GraphBlueprint::spaces`].
    pub observer: usize,
    /// Local port slot on `observer` (`0..MAX_PORTS`) receiving the folded observation.
    pub local_port: u8,
    /// Observed target space index inside [`GraphBlueprint::spaces`] (never unfolded).
    pub target: usize,
}

/// Compiled non-unfolding cross-boundary observation link stored in CSR arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CrossBoundaryLink {
    /// Observing space identifier.
    pub observer: SpaceId,
    /// Local port slot on `observer` (`0..MAX_PORTS`).
    pub local_port: u8,
    /// Observed target space identifier consulted via its dormant `BoundaryPulse` without
    /// advancing the target's local clock.
    pub target: SpaceId,
}

/// Maximum number of direct parents permitted per space in the one-way DAG (`4`, matching
/// `Lv.0` width-4 `Lanes4` and `Shadow`).
pub const MAX_LAYER_PARENTS: usize = 4;

/// Direct parent-to-child port binding inside a [`SpaceBlueprint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ParentBinding {
    /// Parent space index inside [`GraphBlueprint::spaces`].
    pub parent: usize,
    /// Port slot index on `parent` where this child folds (`0..MAX_PORTS`).
    pub port: u8,
}

/// Declarative blueprint describing one space node before static auditing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceBlueprint {
    /// Human-readable space label (used in diagnostics and Mermaid projection).
    pub name: String,
    /// Ordered direct parent bindings (`0..=MAX_LAYER_PARENTS`, order preserved for `Lanes4` and
    /// `required_parent_mask` bits `0..3`; empty for root spaces).
    pub parents: Vec<ParentBinding>,
    /// Bitmask (`0..=0x0F`) selecting which entries in [`Self::parents`] are required guard
    /// parents (`bit i => parents[i]` is required; bits outside `0..parents.len()` fail closed).
    pub required_parent_mask: u8,
    /// Structural `PORT_ROLE_*` role bits assigned to this node.
    pub role_flags: u8,
    /// Temporal ontology of this space (`Temporal` vs `Timeless`).
    pub temporal_kind: TemporalKind,
    /// `true` when this space is strictly local-only (never exported into `.lmnkp`).
    pub is_local_only: bool,
    /// Static 4x8-bit locality signature hint for zero-unfold dormant locality matching.
    pub locality_sig_hint: u32,
    /// Optional domain classification tag stamped onto emitted `BoundaryPulse::space_tag`.
    pub space_tag: u16,
    /// Immutable flat 16-port / 8-lane topology of this space.
    pub topology: SpaceTopology,
    /// Turn-cadence physical bound specifications for [`RUNTIME_BOUND_AXES`].
    pub bound_specs: [PhysicalBoundSpec; RUNTIME_BOUND_AXES],
    /// Residual trace operating mode (`Strict` vs `Residual`) and decay parameters.
    pub residual: ResidualPolicy,
    /// Backing storage locator for `.lmnk` / `.lmnkl`.
    pub page_locator: PageLocator,
    /// Optional opaque executor slot handle.
    pub executor_slot: Option<ExecutorSlotId>,
    /// Optional per-space absence decay clock mode (`WallClockSec` strictly at
    /// `depth <= 1`; `ParentTurns` at any `Temporal` depth; disabled for `Timeless`).
    pub absence_mode: Option<AbsenceClockMode>,
    /// Optional explicit root domain (`State`, `Contact`, `Trace`, or `Verify`).
    /// When `None`, root spaces default to [`RootDomain::State`] and child spaces inherit their
    /// parent's resolved root domain.
    pub root_domain: Option<RootDomain>,
}

/// Complete declarative graph blueprint audited by [`audit_blueprint`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphBlueprint {
    /// Ordered space definitions (`0..spaces.len()`).
    pub spaces: Vec<SpaceBlueprint>,
    /// Non-unfolding cross-boundary observation links (`observer -> target`).
    pub cross_links: Vec<CrossBoundaryLinkBlueprint>,
}

/// Lean immutable registry descriptor for one audited space node.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpaceNode {
    /// Dense space identifier.
    pub id: SpaceId,
    /// Depth-1 subtree root ancestor (roots carry their own [`SpaceId`]).
    pub subtree_root: SpaceId,
    /// DAG layer depth (`0` = root, `max(parent_depths) + 1` for non-roots).
    pub depth: u8,
    /// Number of direct parents (`0..=MAX_LAYER_PARENTS`).
    pub parent_count: u8,
    /// Bitmask (`0..=0x0F`) of required guard parents aligned with `TopologyGraph::parents(id)`.
    pub required_parent_mask: u8,
    /// Structural `PORT_ROLE_*` bits.
    pub role_flags: u8,
    /// Temporal ontology of this space (`Temporal` vs `Timeless`).
    pub temporal_kind: TemporalKind,
    /// Resolved root domain (`State`, `Contact`, `Trace`, or `Verify`).
    pub root_domain: RootDomain,
    /// `true` when confined strictly to local execution and `.lmnkl` state.
    pub is_local_only: bool,
    /// Transitive upward-propagated policy tags from this space and all descendants.
    pub transitive_tags: PolicyTag,
    /// Transitive upward-propagated restriction bits from this space and all descendants.
    pub transitive_restrict: u8,
    /// Resolved absence decay clock mode enforced by depth and temporal kind.
    pub absence_mode: AbsenceClockMode,
    /// Domain classification tag stamped onto emitted `BoundaryPulse::space_tag`.
    pub space_tag: u16,
    /// 4x8-bit locality signature hint for dormant locality routing.
    pub locality_sig_hint: u32,
    /// Deterministic IEEE CRC32 over this space's canonical [`SpaceTopology`].
    pub topology_crc32: u32,
    /// Optional opaque executor slot handle.
    pub executor_slot: Option<ExecutorSlotId>,
}

/// Structured fail-closed error returned while auditing a [`GraphBlueprint`] or mutating a
/// runtime topology graph.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphError {
    /// Blueprint contained zero spaces or exceeded `u32::MAX` capacity.
    EmptyBlueprint,
    /// Space topology failed `Lv.1` [`SpaceTopology::validate`].
    InvalidTopology {
        /// Offending space index.
        space_index: usize,
        /// Underlying `Lv.1` validation error.
        error: TopologyError,
    },
    /// Physical bound specification or residual policy failed `Lv.1` validation.
    InvalidPolicy {
        /// Offending space index.
        space_index: usize,
    },
    /// Backing storage path failed `path_policy` validation.
    InvalidLocator {
        /// Offending space index.
        space_index: usize,
        /// Underlying path guard error.
        error: PathGuardError,
    },
    /// Parent reference was out of range or pointed to self.
    InvalidParent {
        /// Offending space index.
        space_index: usize,
        /// Invalid parent index.
        parent_index: usize,
    },
    /// Child attached to an out-of-range or duplicate parent port slot.
    InvalidParentPort {
        /// Offending space index.
        space_index: usize,
        /// Parent space index.
        parent_index: usize,
        /// Port slot index.
        port: u8,
    },
    /// Blueprint graph contains a cycle (must be a strict acyclic forest/DAG).
    CycleDetected,
    /// Pre-unfold transitive taint audit detected an uncontained `LOCAL_ONLY`/`SECRET+UNTRUSTED`
    /// flow directly into an `EGRESS_SINK` lane.
    IndirectEgressHazard {
        /// Parent space index where the hazard surfaced.
        parent_index: usize,
        /// Port index receiving the tainted child edge.
        port: u8,
    },
    /// Portable (`!is_local_only`) child declared under a `local_only` parent space.
    PortableUnderLocalParent {
        /// Offending portable child space index.
        space_index: usize,
        /// Local-only parent space index.
        parent_index: usize,
    },
    /// Portable (`!is_local_only`) space declared a confidential or egress-blocking port
    /// (`POLICY_TAG_SECRET`, `POLICY_TAG_LOCAL_ONLY`, `RESTRICT_LOCAL_ONLY`, or
    /// `RESTRICT_NO_EGRESS`), violating the two-zone confinement axiom.
    ConfidentialPortInPortableSpace {
        /// Offending portable space index.
        space_index: usize,
        /// Port index carrying the confidential marker.
        port: u8,
    },
    /// Structural mutation clearance carried `UNTRUSTED_IN` or `RESTRICT_EPHEMERAL`.
    UntrustedMutationClearance,
    /// Distinct [`SpaceTopology`] templates exceeded the `u16` intern table limit (`65,535`).
    TopologyTemplateOverflow,
    /// Space declared an absence clock incompatible with its tree depth (`WallClockSec` at
    /// `depth >= 2`) or temporal ontology (`Timeless` with non-disabled absence decay).
    InvalidAbsenceClock {
        /// Offending space index.
        space_index: usize,
        /// Resolved tree depth of the offending space.
        depth: u8,
    },
    /// Non-unfolding [`CrossBoundaryLinkBlueprint`] referenced an invalid space, self-link,
    /// colliding/out-of-range port, or portable-to-local observation.
    InvalidCrossLink {
        /// Observing space index.
        observer: usize,
        /// Target space index.
        target: usize,
        /// Local port slot on `observer`.
        port: u8,
    },
    /// Active space (`State` or `Contact`) attempted to attach under or observe a Passive space
    /// (`Trace` or `Verify`), violating the Active-only-cites-Active non-interference lock.
    ActiveCitesPassiveDomain {
        /// Offending Active space index.
        space_index: usize,
        /// Cited Passive parent or target space index.
        target_index: usize,
    },
    /// Space declared `required_parent_mask` bits outside its active direct parent count (`0..parents.len()`).
    InvalidRequiredParentMask {
        /// Offending space index.
        space_index: usize,
        /// Invalid `required_parent_mask` value.
        mask: u8,
    },
    /// Multi-parent space omitted explicit `root_domain` while its parents resolve to distinct
    /// root domains.
    AmbiguousInheritedDomain {
        /// Offending multi-parent space index.
        space_index: usize,
    },
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyBlueprint => f.write_str("graph blueprint must contain at least one space"),
            Self::InvalidTopology { space_index, error } => {
                write!(
                    f,
                    "space {space_index} failed topology validation: {error:?}"
                )
            }
            Self::InvalidPolicy { space_index } => {
                write!(
                    f,
                    "space {space_index} has invalid bound spec or residual policy"
                )
            }
            Self::InvalidLocator { space_index, error } => {
                write!(
                    f,
                    "space {space_index} has invalid storage locator: {error}"
                )
            }
            Self::InvalidParent {
                space_index,
                parent_index,
            } => write!(
                f,
                "space {space_index} references invalid parent {parent_index}"
            ),
            Self::InvalidParentPort {
                space_index,
                parent_index,
                port,
            } => write!(
                f,
                "space {space_index} binds invalid or duplicate port {port} on parent {parent_index}"
            ),
            Self::CycleDetected => f.write_str("graph blueprint contains a cyclic parent chain"),
            Self::IndirectEgressHazard { parent_index, port } => write!(
                f,
                "static taint audit rejected uncontained egress hazard on space {parent_index} port {port}"
            ),
            Self::PortableUnderLocalParent {
                space_index,
                parent_index,
            } => write!(
                f,
                "portable space {space_index} cannot attach under local_only parent {parent_index}"
            ),
            Self::ConfidentialPortInPortableSpace { space_index, port } => write!(
                f,
                "portable space {space_index} cannot declare confidential or egress-blocking port {port}"
            ),
            Self::UntrustedMutationClearance => {
                f.write_str("structural mutation clearance carries untrusted or ephemeral taint")
            }
            Self::TopologyTemplateOverflow => {
                f.write_str("distinct SpaceTopology templates exceeded u16 intern table limit")
            }
            Self::InvalidAbsenceClock { space_index, depth } => write!(
                f,
                "space {space_index} (depth {depth}) declared an invalid absence clock mode"
            ),
            Self::InvalidCrossLink {
                observer,
                target,
                port,
            } => write!(
                f,
                "invalid cross-boundary link from space {observer} port {port} to space {target}"
            ),
            Self::ActiveCitesPassiveDomain {
                space_index,
                target_index,
            } => write!(
                f,
                "active space {space_index} cannot cite passive space {target_index}"
            ),
            Self::InvalidRequiredParentMask { space_index, mask } => write!(
                f,
                "space {space_index} declared invalid required_parent_mask 0x{mask:02X}"
            ),
            Self::AmbiguousInheritedDomain { space_index } => write!(
                f,
                "multi-parent space {space_index} merges heterogeneous parent domains without explicit root_domain"
            ),
        }
    }
}

impl std::error::Error for GraphError {}

/// Returns `true` when a space's static graph attributes permit its telemetry to enter the
/// public visibility partition.
#[inline(always)]
#[must_use]
pub const fn is_space_public_eligible(
    is_local_only: bool,
    transitive_tags: PolicyTag,
    transitive_restrict: u8,
) -> bool {
    !is_local_only
        && !transitive_tags.has_any(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY)
        && !restrict_blocks_egress(transitive_restrict)
}

/// Computes a deterministic canonical Little-Endian IEEE 802.3 CRC32 over [`SpaceTopology`].
#[must_use]
pub fn compute_topology_crc32(topology: &SpaceTopology) -> u32 {
    let mut buf = Vec::with_capacity(216);
    buf.extend_from_slice(&topology.valid_port_mask.to_le_bytes());
    buf.extend_from_slice(&topology.pinned_port_mask.to_le_bytes());
    buf.push(topology.port_count);
    buf.push(topology.lane_count);
    buf.push(topology.flags);
    buf.push(topology.reserved);
    for port in &topology.ports {
        buf.push(port.policy_tag.raw());
        buf.push(port.restrict_mask);
        buf.push(port.role_flags);
        buf.push(port.reserved);
    }
    for lane in &topology.lanes {
        buf.extend_from_slice(&lane.port_mask.to_le_bytes());
        buf.extend_from_slice(&lane.required_mask.to_le_bytes());
        buf.push(lane.base_priority_q7);
        buf.push(lane.lane_flags);
        buf.extend_from_slice(&lane.reserved);
    }
    for clause in &topology.policy_clauses[..MAX_POLICY_CLAUSES] {
        buf.extend_from_slice(&clause.watch_mask.to_le_bytes());
        buf.extend_from_slice(&clause.bad_pattern.to_le_bytes());
    }
    for tclause in &topology.tag_clauses[..MAX_TAG_CLAUSES] {
        buf.push(tclause.watch_mask);
        buf.push(tclause.bad_pattern);
    }
    compute_crc32_ieee(&buf)
}

/// Verified structural payloads extracted from an [`AuditedBlueprint`] for runtime CSR
/// construction.
#[derive(Debug, Clone)]
pub struct AuditedBlueprintParts {
    /// CRC32 over strictly portable (`!is_local_only`) spaces.
    pub public_base_crc32: u32,
    /// Complete graph CRC32 over all spaces and cross-boundary links.
    pub full_map_crc32: u32,
    /// Verified immutable space descriptors.
    pub nodes: Box<[SpaceNode]>,
    /// Space names indexed by `SpaceId::index()`.
    pub names: Box<[String]>,
    /// Validated storage locators indexed by `SpaceId::index()`.
    pub locators: Box<[PageLocator]>,
    /// Interned deduplicated `Lv.1` validated topology templates.
    pub topology_templates: Box<[ValidatedTopology]>,
    /// Per-space index into `topology_templates`.
    pub topology_indices: Box<[u16]>,
    /// Per-space ordered direct parent `(parent_id, parent_port)` bindings (`0..=MAX_LAYER_PARENTS`).
    pub parent_bindings: Vec<Vec<(SpaceId, u8)>>,
    /// Direct child `(child_index, parent_port)` adjacency lists in blueprint declaration order.
    pub child_adj: Vec<Vec<(usize, u8)>>,
    /// Sorted cross-boundary links grouped per observer space index.
    pub links_per_observer: Vec<Vec<CrossBoundaryLink>>,
}

/// Proof-carrying result of [`audit_blueprint`]: statically verified acyclicity, port-slot
/// uniqueness, 4-root-domain Active-only-cites-Active non-interference, transitive taint audit,
/// deduplicated `ValidatedTopology` templates, and visibility-scoped CRC32 digests.
#[derive(Debug, Clone)]
pub struct AuditedBlueprint {
    parts: AuditedBlueprintParts,
}

impl AuditedBlueprint {
    /// Returns the total number of audited spaces.
    #[inline(always)]
    #[must_use]
    pub fn len(&self) -> usize {
        self.parts.nodes.len()
    }

    /// Returns `true` when zero spaces are present (always `false` for a valid audited blueprint).
    #[inline(always)]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.parts.nodes.is_empty()
    }

    /// CRC32 over strictly portable (`!is_local_only`) spaces, invariant under local-only overlays.
    #[inline(always)]
    #[must_use]
    pub const fn public_base_crc32(&self) -> u32 {
        self.parts.public_base_crc32
    }

    /// Consumes this proof-carrying blueprint and yields its verified parts for runtime CSR build.
    #[inline(always)]
    #[must_use]
    pub fn into_parts(self) -> AuditedBlueprintParts {
        self.parts
    }
}

/// Statically audits a [`GraphBlueprint`] fail-closed and produces a proof-carrying
/// [`AuditedBlueprint`].
///
/// Enforces:
/// 1. Every `SpaceTopology`, `PhysicalBoundSpec`, `ResidualPolicy`, and `PageLocator` validity.
/// 2. Unique parent-port bindings and strict acyclicity (zero cycles).
/// 3. Four root domains (`State`/`Contact`/`Trace`/`Verify`) with Active-only-cites-Active.
/// 4. Pre-unfold transitive taint audit rejecting static indirect leaks of `LOCAL_ONLY` or
///    `SECRET | UNTRUSTED_IN` into `EGRESS_SINK` lanes.
/// 5. Separated `public_base_crc32` (portable spaces only) and full `full_map_crc32` (all spaces).
///
/// # Errors
/// Returns [`GraphError`] on any structural, validation, cycle, domain, or static taint violation.
pub fn audit_blueprint(blueprint: &GraphBlueprint) -> Result<AuditedBlueprint, GraphError> {
    let n = blueprint.spaces.len();
    if n == 0 || u32::try_from(n).is_err() {
        return Err(GraphError::EmptyBlueprint);
    }

    let mut topo_crcs = Vec::with_capacity(n);
    let mut validated_topos = Vec::with_capacity(n);
    let mut bound_ports: BTreeSet<(usize, u8)> = BTreeSet::new();
    let mut state_rel_index = PathCollisionIndex::new();
    let mut adj: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n];
    let mut parent_bindings: Vec<Vec<(SpaceId, u8)>> = vec![Vec::new(); n];
    let mut indegree: Vec<usize> = vec![0; n];

    for (idx, sp) in blueprint.spaces.iter().enumerate() {
        let vtopo = match ValidatedTopology::try_new(sp.topology) {
            Ok(v) => v,
            Err(error) => {
                return Err(GraphError::InvalidTopology {
                    space_index: idx,
                    error,
                });
            }
        };
        validated_topos.push(vtopo);
        if !sp.is_local_only {
            let p_cnt = (sp.topology.port_count as usize).min(MAX_PORTS);
            for (p_idx, port) in sp.topology.ports.iter().take(p_cnt).enumerate() {
                if port
                    .policy_tag
                    .has_any(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY)
                    || restrict_blocks_egress(port.restrict_mask)
                {
                    return Err(GraphError::ConfidentialPortInPortableSpace {
                        space_index: idx,
                        port: p_idx as u8,
                    });
                }
            }
        }
        if !sp.residual.is_valid()
            || sp.bound_specs.iter().any(|b| !b.is_valid())
            || sp.topology.is_timeless_space() != (sp.temporal_kind == TemporalKind::Timeless)
        {
            return Err(GraphError::InvalidPolicy { space_index: idx });
        }
        if let Err(error) = validate_archive_relative_path(&sp.page_locator.blueprint_rel) {
            return Err(GraphError::InvalidLocator {
                space_index: idx,
                error,
            });
        }
        if let Some(ref state_rel) = sp.page_locator.state_rel {
            if let Err(error) = validate_logical_state_locator(state_rel) {
                return Err(GraphError::InvalidLocator {
                    space_index: idx,
                    error,
                });
            }
            if let Err(err) = state_rel_index.insert_unique(state_rel) {
                let mapped = match err {
                    PathGuardError::DisallowedPathSyntax(
                        PathSyntaxReason::CaseFoldingCollision,
                    ) => PathGuardError::DisallowedPathSyntax(
                        PathSyntaxReason::DuplicateStateLocator,
                    ),
                    other => other,
                };
                return Err(GraphError::InvalidLocator {
                    space_index: idx,
                    error: mapped,
                });
            }
        }
        if sp.parents.len() > MAX_LAYER_PARENTS {
            return Err(GraphError::InvalidParent {
                space_index: idx,
                parent_index: sp.parents[MAX_LAYER_PARENTS].parent,
            });
        }
        let valid_req_mask = if sp.parents.is_empty() {
            0u8
        } else {
            (1u8 << sp.parents.len()) - 1
        };
        if (sp.required_parent_mask & !valid_req_mask) != 0 {
            return Err(GraphError::InvalidRequiredParentMask {
                space_index: idx,
                mask: sp.required_parent_mask,
            });
        }
        let mut seen_parents_for_node: BTreeSet<usize> = BTreeSet::new();
        for binding in &sp.parents {
            let p_idx = binding.parent;
            if p_idx >= n || p_idx == idx || !seen_parents_for_node.insert(p_idx) {
                return Err(GraphError::InvalidParent {
                    space_index: idx,
                    parent_index: p_idx,
                });
            }
            if !sp.is_local_only && blueprint.spaces[p_idx].is_local_only {
                return Err(GraphError::PortableUnderLocalParent {
                    space_index: idx,
                    parent_index: p_idx,
                });
            }
            let p_count = blueprint.spaces[p_idx].topology.port_count;
            if binding.port as usize >= MAX_PORTS
                || binding.port >= p_count
                || !bound_ports.insert((p_idx, binding.port))
            {
                return Err(GraphError::InvalidParentPort {
                    space_index: idx,
                    parent_index: p_idx,
                    port: binding.port,
                });
            }
            adj[p_idx].push((idx, binding.port));
            parent_bindings[idx].push((SpaceId(p_idx as u32), binding.port));
            indegree[idx] += 1;
        }
        topo_crcs.push(compute_topology_crc32(&sp.topology));
    }

    // Kahn topological ordering to prove strict DAG acyclicity (roots first, leaves last).
    let mut topo_order = Vec::with_capacity(n);
    let mut queue: Vec<usize> = (0..n).filter(|&i| indegree[i] == 0).collect();
    let mut head = 0usize;
    while head < queue.len() {
        let u = queue[head];
        head += 1;
        topo_order.push(u);
        for &(v, _) in &adj[u] {
            indegree[v] -= 1;
            if indegree[v] == 0 {
                queue.push(v);
            }
        }
    }
    if topo_order.len() != n {
        return Err(GraphError::CycleDetected);
    }

    // Compute DAG layer depths (`max(parent_depths) + 1`), depth-1 subtree roots, resolved 4 root
    // domains (rejecting heterogeneous multi-parent omission and Active->Passive edges), and
    // depth/temporal absence clocks.
    let mut depths = vec![0u8; n];
    let mut subtree_roots = vec![SpaceId(0); n];
    let mut resolved_domains = vec![RootDomain::State; n];
    let mut resolved_absence = vec![AbsenceClockMode::DISABLED; n];
    for &u in &topo_order {
        let sp = &blueprint.spaces[u];
        if let Some(first_binding) = sp.parents.first() {
            let mut max_p_depth = 0u8;
            for b in &sp.parents {
                max_p_depth = max_p_depth.max(depths[b.parent]);
            }
            depths[u] = max_p_depth.saturating_add(1);
            let p0 = first_binding.parent;
            subtree_roots[u] = if depths[p0] == 0 {
                SpaceId(u as u32)
            } else {
                subtree_roots[p0]
            };
            let dom = if let Some(explicit) = sp.root_domain {
                explicit
            } else {
                let first_dom = resolved_domains[p0];
                if sp
                    .parents
                    .iter()
                    .skip(1)
                    .any(|b| resolved_domains[b.parent] != first_dom)
                {
                    return Err(GraphError::AmbiguousInheritedDomain { space_index: u });
                }
                first_dom
            };
            for b in &sp.parents {
                if dom.is_active() && resolved_domains[b.parent].is_passive() {
                    return Err(GraphError::ActiveCitesPassiveDomain {
                        space_index: u,
                        target_index: b.parent,
                    });
                }
            }
            resolved_domains[u] = dom;
        } else {
            depths[u] = 0;
            subtree_roots[u] = SpaceId(u as u32);
            resolved_domains[u] = sp.root_domain.unwrap_or(RootDomain::State);
        }
        if sp.temporal_kind == TemporalKind::Timeless {
            if sp
                .absence_mode
                .is_some_and(|m| !m.is_disabled() || m.is_wall_clock_sec())
            {
                return Err(GraphError::InvalidAbsenceClock {
                    space_index: u,
                    depth: depths[u],
                });
            }
            resolved_absence[u] = AbsenceClockMode::DISABLED;
        } else {
            if depths[u] >= 2
                && sp
                    .absence_mode
                    .is_some_and(AbsenceClockMode::is_wall_clock_sec)
            {
                return Err(GraphError::InvalidAbsenceClock {
                    space_index: u,
                    depth: depths[u],
                });
            }
            resolved_absence[u] = sp.absence_mode.unwrap_or(AbsenceClockMode::DISABLED);
        }
    }

    // Validate and group non-unfolding CrossBoundaryLink edges per observer.
    let mut links_per_observer: Vec<Vec<CrossBoundaryLink>> = vec![Vec::new(); n];
    for cl in &blueprint.cross_links {
        if cl.observer >= n || cl.target >= n || cl.observer == cl.target {
            return Err(GraphError::InvalidCrossLink {
                observer: cl.observer,
                target: cl.target,
                port: cl.local_port,
            });
        }
        let obs_sp = &blueprint.spaces[cl.observer];
        let tgt_sp = &blueprint.spaces[cl.target];
        if (cl.local_port as usize) >= MAX_PORTS
            || cl.local_port >= obs_sp.topology.port_count
            || !bound_ports.insert((cl.observer, cl.local_port))
        {
            return Err(GraphError::InvalidCrossLink {
                observer: cl.observer,
                target: cl.target,
                port: cl.local_port,
            });
        }
        if !obs_sp.is_local_only && tgt_sp.is_local_only {
            return Err(GraphError::InvalidCrossLink {
                observer: cl.observer,
                target: cl.target,
                port: cl.local_port,
            });
        }
        if resolved_domains[cl.observer].is_active() && resolved_domains[cl.target].is_passive() {
            return Err(GraphError::ActiveCitesPassiveDomain {
                space_index: cl.observer,
                target_index: cl.target,
            });
        }
        links_per_observer[cl.observer].push(CrossBoundaryLink {
            observer: SpaceId(cl.observer as u32),
            local_port: cl.local_port,
            target: SpaceId(cl.target as u32),
        });
    }
    for links in &mut links_per_observer {
        links.sort_by_key(|l| (l.local_port, l.target));
    }

    // Fixed-point transitive taint propagation across parent-child trees AND CrossBoundaryLinks.
    let mut trans_tags = vec![PolicyTag::NONE; n];
    let mut trans_restrict = vec![0u8; n];
    for u in 0..n {
        let sp = &blueprint.spaces[u];
        let mut u_tags = PolicyTag::NONE;
        let mut u_res = 0u8;
        if sp.is_local_only {
            u_tags = u_tags.union(PolicyTag::new(POLICY_TAG_LOCAL_ONLY));
            u_res = propagate_upward(u_res, RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS);
        }
        let p_cnt = (sp.topology.port_count as usize).min(MAX_PORTS);
        for port in sp.topology.ports.iter().take(p_cnt) {
            u_tags = u_tags.union(port.policy_tag);
            u_res = propagate_upward(u_res, port.restrict_mask);
        }
        trans_tags[u] = u_tags;
        trans_restrict[u] = u_res;
    }
    for _ in 0..=n {
        let mut changed = false;
        for &u in topo_order.iter().rev() {
            let mut u_tags = trans_tags[u];
            let mut u_res = trans_restrict[u];
            for &(child_idx, _) in &adj[u] {
                let prop_tags =
                    PolicyTag::new(trans_tags[child_idx].raw() & CROSS_SPACE_PROPAGATED_TAG_MASK);
                u_tags = u_tags.union(prop_tags);
                u_res = propagate_upward(u_res, trans_restrict[child_idx]);
            }
            for link in &links_per_observer[u] {
                let t_idx = link.target.index();
                let prop_tags =
                    PolicyTag::new(trans_tags[t_idx].raw() & CROSS_SPACE_PROPAGATED_TAG_MASK);
                u_tags = u_tags.union(prop_tags);
                u_res = propagate_upward(u_res, trans_restrict[t_idx]);
            }
            if u_tags != trans_tags[u] || u_res != trans_restrict[u] {
                trans_tags[u] = u_tags;
                trans_restrict[u] = u_res;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Static indirect egress hazard audit over both child ports and CrossBoundaryLink ports.
    for (u, sp) in blueprint.spaces.iter().enumerate() {
        let mut eff_port_tags = [PolicyTag::NONE; MAX_PORTS];
        let mut eff_port_res = [0u8; MAX_PORTS];
        let p_cnt = (sp.topology.port_count as usize).min(MAX_PORTS);
        for p in 0..p_cnt {
            eff_port_tags[p] = sp.topology.ports[p].policy_tag;
            eff_port_res[p] = sp.topology.ports[p].restrict_mask;
        }
        let mut audited_ports = 0u16;
        for &(child_idx, port) in &adj[u] {
            let p = port as usize;
            let prop_tags =
                PolicyTag::new(trans_tags[child_idx].raw() & CROSS_SPACE_PROPAGATED_TAG_MASK);
            eff_port_tags[p] = eff_port_tags[p].union(prop_tags);
            eff_port_res[p] = propagate_upward(eff_port_res[p], trans_restrict[child_idx]);
            audited_ports |= 1u16 << p;
        }
        for link in &links_per_observer[u] {
            let p = link.local_port as usize;
            let t_idx = link.target.index();
            let prop_tags =
                PolicyTag::new(trans_tags[t_idx].raw() & CROSS_SPACE_PROPAGATED_TAG_MASK);
            eff_port_tags[p] = eff_port_tags[p].union(prop_tags);
            eff_port_res[p] = propagate_upward(eff_port_res[p], trans_restrict[t_idx]);
            audited_ports |= 1u16 << p;
        }
        if audited_ports == 0 {
            continue;
        }
        let l_cnt = sp.topology.lane_count as usize;
        let mut scan = audited_ports;
        while scan != 0 {
            let p = scan.trailing_zeros() as usize;
            scan &= scan - 1;
            let port_bit = 1u16 << p;
            for lane in sp.topology.lanes.iter().copied().take(l_cnt) {
                if (lane.port_mask & port_bit) == 0 {
                    continue;
                }
                let mut lane_tags = PolicyTag::NONE;
                let mut lane_res = 0u8;
                for q in 0..p_cnt {
                    if ((lane.port_mask >> q) & 1) != 0 {
                        lane_tags = lane_tags.union(eff_port_tags[q]);
                        lane_res = propagate_upward(lane_res, eff_port_res[q]);
                    }
                }
                let has_egress = lane_tags.has_any(POLICY_TAG_EGRESS_SINK);
                let triad_hit = (lane_tags.raw() & POLICY_TAG_TAINTED_EGRESS_TRIAD_MASK)
                    == POLICY_TAG_TAINTED_EGRESS_TRIAD_MASK;
                if has_egress && (restrict_blocks_egress(lane_res) || triad_hit) {
                    return Err(GraphError::IndirectEgressHazard {
                        parent_index: u,
                        port: p as u8,
                    });
                }
            }
        }
    }

    let mut pub_hash_buf = Vec::new();
    let mut act_hash_buf = Vec::new();
    let total_cross_links: u32 = links_per_observer.iter().map(|v| v.len() as u32).sum();
    act_hash_buf.extend_from_slice(&(n as u32).to_le_bytes());
    act_hash_buf.extend_from_slice(&total_cross_links.to_le_bytes());
    let mut nodes = Vec::with_capacity(n);
    let mut names = Vec::with_capacity(n);
    let mut locators = Vec::with_capacity(n);
    let mut topology_templates: Vec<ValidatedTopology> = Vec::new();
    let mut topology_indices: Vec<u16> = Vec::with_capacity(n);
    let mut crc_buckets: BTreeMap<u32, Vec<u16>> = BTreeMap::new();

    for (idx, sp) in blueprint.spaces.iter().enumerate() {
        let topo_crc = topo_crcs[idx];
        let bucket = crc_buckets.entry(topo_crc).or_default();
        let tmpl_idx = if let Some(&existing) = bucket
            .iter()
            .find(|&&ti| *topology_templates[usize::from(ti)].inner() == sp.topology)
        {
            existing
        } else {
            let next_idx = u16::try_from(topology_templates.len())
                .map_err(|_| GraphError::TopologyTemplateOverflow)?;
            topology_templates.push(validated_topos[idx]);
            bucket.push(next_idx);
            next_idx
        };
        topology_indices.push(tmpl_idx);

        let parent_named_ports: Vec<(&str, u8)> = sp
            .parents
            .iter()
            .map(|b| (blueprint.spaces[b.parent].name.as_str(), b.port))
            .collect();
        let node = SpaceNode {
            id: SpaceId(idx as u32),
            subtree_root: subtree_roots[idx],
            depth: depths[idx],
            parent_count: sp.parents.len() as u8,
            required_parent_mask: sp.required_parent_mask,
            role_flags: sp.role_flags,
            temporal_kind: sp.temporal_kind,
            root_domain: resolved_domains[idx],
            is_local_only: sp.is_local_only,
            transitive_tags: trans_tags[idx],
            transitive_restrict: trans_restrict[idx],
            absence_mode: resolved_absence[idx],
            space_tag: sp.space_tag,
            locality_sig_hint: sp.locality_sig_hint,
            topology_crc32: topo_crc,
            executor_slot: sp.executor_slot,
        };
        append_active_node_digest(
            &mut act_hash_buf,
            &node,
            &sp.name,
            &parent_bindings[idx],
            &parent_named_ports,
        );
        if !sp.is_local_only {
            append_public_node_digest(&mut pub_hash_buf, &node, &sp.name, &parent_named_ports);
        }
        for link in &links_per_observer[idx] {
            let target_name = blueprint.spaces[link.target.index()].name.as_str();
            append_cross_link_digest(&mut act_hash_buf, &sp.name, link.local_port, target_name);
            if !sp.is_local_only && !blueprint.spaces[link.target.index()].is_local_only {
                append_cross_link_digest(&mut pub_hash_buf, &sp.name, link.local_port, target_name);
            }
        }
        nodes.push(node);
        names.push(sp.name.clone());
        locators.push(sp.page_locator.clone());
    }

    let public_base_crc32 = compute_crc32_ieee(&pub_hash_buf);
    let full_map_crc32 = compute_crc32_ieee(&act_hash_buf);

    Ok(AuditedBlueprint {
        parts: AuditedBlueprintParts {
            public_base_crc32,
            full_map_crc32,
            nodes: nodes.into_boxed_slice(),
            names: names.into_boxed_slice(),
            locators: locators.into_boxed_slice(),
            topology_templates: topology_templates.into_boxed_slice(),
            topology_indices: topology_indices.into_boxed_slice(),
            parent_bindings,
            child_adj: adj,
            links_per_observer,
        },
    })
}

fn append_absence_mode_digest(buf: &mut Vec<u8>, mode: AbsenceClockMode) {
    match mode {
        AbsenceClockMode::ParentTurns(n) => {
            buf.push(0);
            buf.extend_from_slice(&n.to_le_bytes());
        }
        AbsenceClockMode::WallClockSec(u) => {
            buf.push(1);
            buf.extend_from_slice(&u.to_le_bytes());
        }
    }
}

fn append_cross_link_digest(buf: &mut Vec<u8>, obs_name: &str, port: u8, target_name: &str) {
    buf.push(0xCC);
    buf.extend_from_slice(&(obs_name.len() as u32).to_le_bytes());
    buf.extend_from_slice(obs_name.as_bytes());
    buf.push(port);
    buf.extend_from_slice(&(target_name.len() as u32).to_le_bytes());
    buf.extend_from_slice(target_name.as_bytes());
}

fn append_public_node_digest(
    buf: &mut Vec<u8>,
    node: &SpaceNode,
    name: &str,
    parents: &[(&str, u8)],
) {
    buf.push(0xAA);
    buf.push(parents.len() as u8);
    for &(pn, port) in parents {
        buf.extend_from_slice(&(pn.len() as u32).to_le_bytes());
        buf.extend_from_slice(pn.as_bytes());
        buf.push(port);
    }
    buf.push(node.required_parent_mask);
    buf.push(node.role_flags);
    buf.push(node.temporal_kind.code());
    buf.push(node.root_domain.code());
    buf.extend_from_slice(&node.space_tag.to_le_bytes());
    append_absence_mode_digest(buf, node.absence_mode);
    buf.extend_from_slice(&node.locality_sig_hint.to_le_bytes());
    buf.extend_from_slice(&node.topology_crc32.to_le_bytes());
    buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
    buf.extend_from_slice(name.as_bytes());
}

fn append_active_node_digest(
    buf: &mut Vec<u8>,
    node: &SpaceNode,
    name: &str,
    parent_bindings: &[(SpaceId, u8)],
    parent_named_ports: &[(&str, u8)],
) {
    buf.push(0xAA);
    buf.extend_from_slice(&node.id.0.to_le_bytes());
    buf.push(parent_bindings.len() as u8);
    for &(pid, port) in parent_bindings {
        buf.extend_from_slice(&pid.0.to_le_bytes());
        buf.push(port);
    }
    append_public_node_digest(buf, node, name, parent_named_ports);
    buf.push(u8::from(node.is_local_only));
    buf.push(node.transitive_tags.raw());
    buf.push(node.transitive_restrict);
}

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_kernel::{LaneSpec, PortSpec, SpaceTopology};

    #[test]
    fn active_node_digest_type_tag_eliminates_space_id_0xcc_cross_link_collision() {
        let mut topo = SpaceTopology::empty();
        topo.port_count = 1;
        topo.lane_count = 1;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.lanes[0] = LaneSpec::new(1, 1, 64, 0);
        topo.recompute_masks();
        let node = SpaceNode {
            id: SpaceId(0xCC),
            subtree_root: SpaceId(0xCC),
            depth: 0,
            parent_count: 0,
            required_parent_mask: 0,
            role_flags: 0,
            temporal_kind: TemporalKind::Temporal,
            root_domain: RootDomain::State,
            is_local_only: false,
            transitive_tags: PolicyTag::NONE,
            transitive_restrict: 0,
            absence_mode: AbsenceClockMode::DISABLED,
            space_tag: 0,
            locality_sig_hint: 0,
            topology_crc32: compute_topology_crc32(&topo),
            executor_slot: None,
        };
        let mut node_buf = Vec::new();
        append_active_node_digest(&mut node_buf, &node, "s204", &[], &[]);
        let mut link_buf = Vec::new();
        append_cross_link_digest(&mut link_buf, "s204", 0, "s205");
        assert_eq!(node_buf[0], 0xAA);
        assert_eq!(link_buf[0], 0xCC);
        assert_ne!(node_buf[0], link_buf[0]);
    }

    #[test]
    fn portable_under_local_parent_rejected_at_spec_and_blueprint_layers() {
        use liminika_kernel::{
            LANE_FLAG_BYPASS_OK, PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE, PORT_ROLE_TEMPORAL,
            TOPOLOGY_FLAG_ALLOW_BYPASS,
        };
        use liminika_liminal::{POLICY_TAG_PINNED_GUARD, RESTRICT_PINNED, TagClause};
        use liminika_spec::{SpecErrorKind, parse_and_validate_lmnk};

        let bad_spec = "lmnk 1.0\nspace local_parent {\n    zone = confined\n}\n\
                        space portable_child {\n    parents = local_parent:1\n}\n";
        let err = parse_and_validate_lmnk(bad_spec).unwrap_err();
        assert_eq!(err.kind, SpecErrorKind::PortableUnderLocalParent);

        let mut topo = SpaceTopology::empty();
        topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
        topo.port_count = 2;
        topo.ports[0] = PortSpec::new(
            PolicyTag::new(POLICY_TAG_PINNED_GUARD),
            RESTRICT_PINNED,
            PORT_ROLE_ANCHOR,
        );
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
        topo.recompute_masks();
        topo.lane_count = 1;
        topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, LANE_FLAG_BYPASS_OK);
        topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

        let bp = GraphBlueprint {
            spaces: vec![
                SpaceBlueprint {
                    name: "local_p".to_string(),
                    parents: Vec::new(),
                    required_parent_mask: 0,
                    role_flags: PORT_ROLE_ANCHOR,
                    temporal_kind: TemporalKind::Temporal,
                    is_local_only: true,
                    locality_sig_hint: 0,
                    space_tag: 0,
                    topology: topo,
                    bound_specs: crate::spec_compiler::default_runtime_bounds(),
                    residual: crate::spec_compiler::default_runtime_residual(),
                    page_locator: PageLocator {
                        blueprint_rel: "local.lmnk".to_string(),
                        state_rel: None,
                    },
                    executor_slot: None,
                    absence_mode: None,
                    root_domain: None,
                },
                SpaceBlueprint {
                    name: "portable_c".to_string(),
                    parents: vec![ParentBinding { parent: 0, port: 1 }],
                    required_parent_mask: 0,
                    role_flags: PORT_ROLE_SUBSPACE,
                    temporal_kind: TemporalKind::Temporal,
                    is_local_only: false,
                    locality_sig_hint: 0,
                    space_tag: 0,
                    topology: topo,
                    bound_specs: crate::spec_compiler::default_runtime_bounds(),
                    residual: crate::spec_compiler::default_runtime_residual(),
                    page_locator: PageLocator {
                        blueprint_rel: "portable.lmnk".to_string(),
                        state_rel: None,
                    },
                    executor_slot: None,
                    absence_mode: None,
                    root_domain: None,
                },
            ],
            cross_links: Vec::new(),
        };
        assert_eq!(
            audit_blueprint(&bp).unwrap_err(),
            GraphError::PortableUnderLocalParent {
                space_index: 1,
                parent_index: 0,
            }
        );
    }
}
