// name: substrate/interpretation/runtime/src/topology_graph.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Runtime domain-agnostic metacognitive registry: immutable [`TopologyGraph`] (structural SSOT
//! sealed by visibility-scoped `public_base_crc32` and `map_crc32`) paired with a strictly
//! separated mutable [`DynamicSpaceTable`] (`64 B` dormant [`liminika_liminal::BoundaryPulse`]
//! array with O(1) turn updates).
//!
//! Structural mutations require consuming a
//! [`liminika_liminal::Clearance`]`<`[`liminika_liminal::Commit`]`, `[`liminika_kernel::JunctionMatchInfo`]`>`
//! issued solely by `Lv.1` `liminika_kernel::junction` (never forged or loosened inside host code).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use liminika_core::compute_crc32_ieee;
use liminika_kernel::{
    JunctionMatchInfo, PhysicalBoundSpec, ResidualPolicy, SpaceTopology, TopologyError,
    ValidatedTopology, ValidatedTopologyRef,
};
use liminika_liminal::{
    BoundaryPulse, CROSS_SPACE_PROPAGATED_TAG_MASK, Clearance, Commit, Lacuna, MAX_POLICY_CLAUSES,
    MAX_PORTS, MAX_TAG_CLAUSES, POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET,
    POLICY_TAG_TAINTED_EGRESS_TRIAD_MASK, PULSE_FLAG_EXTERIOR_ALERT, PULSE_FLAG_NOMINAL_RETURN,
    PULSE_FLAG_POLICY_VETO, PolicyTag, RESTRICT_EPHEMERAL, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS,
    TemporalKind, propagate_upward, restrict_blocks_egress,
};

use crate::clock::AbsenceClockMode;
use crate::domain_map::{
    DomainMapFilter, TelemetryScope, is_pulse_public_eligible, is_space_public_eligible,
    render_static_domain_map_mermaid_scoped,
};
use crate::path_policy::{
    PathGuardError, PathSyntaxReason, check_relative_path_pair_collision,
    validate_archive_relative_path,
};
use crate::telemetry::RUNTIME_BOUND_AXES;

/// Four invariant colorless root domains (`LayerDepth = 1`) partitioned into Active
/// (`State`, `Contact`) and Passive (`Trace`, `Verify`).
///
/// Enforced fail-closed by [`TopologyGraph::from_blueprint`] (`GateEnvelope`): Active spaces
/// may cite only Active spaces via parent chains or cross-boundary links, preserving zero observer
/// effect for Passive domains.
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

/// Unique dense index identifying one space inside a [`TopologyGraph`].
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
/// index) without exposing any executor-specific structures inside `liminika-runtime`.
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

/// Declarative non-unfolding cross-boundary observation link before compiling into
/// [`TopologyGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CrossBoundaryLinkBlueprint {
    /// Observing space index inside [`GraphBlueprint::spaces`].
    pub observer: usize,
    /// Local port slot on `observer` (`0..MAX_PORTS`) receiving the folded observation.
    pub local_port: u8,
    /// Observed target space index inside [`GraphBlueprint::spaces`] (never unfolded).
    pub target: usize,
}

/// Compiled non-unfolding cross-boundary observation link stored in [`TopologyGraph`] CSR arrays.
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

/// Declarative blueprint describing one space node before compiling into an immutable
/// [`TopologyGraph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceBlueprint {
    /// Human-readable space label (used in diagnostics and Mermaid projection).
    pub name: String,
    /// Parent index inside [`GraphBlueprint::spaces`] (`None` for root spaces).
    pub parent: Option<usize>,
    /// Port index on the parent space where this child folds (`0..MAX_PORTS`).
    pub parent_port: u8,
    /// Structural `PORT_ROLE_*` role bits assigned to this node.
    pub role_flags: u8,
    /// Temporal ontology of this space (`Temporal` vs `Timeless`).
    pub temporal_kind: TemporalKind,
    /// `true` when this space is strictly local-only (never exported into `.lmnkp`).
    pub is_local_only: bool,
    /// Static 4x8-bit locality signature hint for zero-unfold dormant locality matching.
    pub locality_sig_hint: u32,
    /// Optional domain classification tag stamped onto emitted `BoundaryPulse::domain_tag`.
    pub domain_tag: u16,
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

/// Complete declarative graph blueprint compiled into an immutable [`TopologyGraph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphBlueprint {
    /// Ordered space definitions (`0..spaces.len()`).
    pub spaces: Vec<SpaceBlueprint>,
    /// Non-unfolding cross-boundary observation links (`observer -> target`).
    pub cross_links: Vec<CrossBoundaryLinkBlueprint>,
}

/// Lean immutable registry descriptor for one space inside [`TopologyGraph`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpaceNode {
    /// Dense space identifier.
    pub id: SpaceId,
    /// Internal single-parent link hidden behind [`TopologyGraph::parents`] for multi-parent DAG
    /// readiness.
    pub(crate) parent: Option<SpaceId>,
    /// Depth-1 subtree root ancestor (roots carry their own [`SpaceId`]).
    pub subtree_root: SpaceId,
    /// Tree depth from root (`0` = root, `1` = direct child, `>= 2` = deeper descendant).
    pub depth: u8,
    /// Port index on parent (`0..MAX_PORTS`).
    pub parent_port: u8,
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
    /// Domain classification tag stamped onto emitted `BoundaryPulse::domain_tag`.
    pub domain_tag: u16,
    /// 4x8-bit locality signature hint for dormant locality routing.
    pub locality_sig_hint: u32,
    /// Deterministic IEEE CRC32 over this space's canonical [`SpaceTopology`].
    pub topology_crc32: u32,
    /// Deterministic IEEE CRC32 binding this space's identity (`name`, parent, `is_local_only`,
    /// canonical `state_rel`) to its `.lmnkl` v3 state file.
    pub space_binding_crc32: u32,
    /// Optional opaque executor slot handle.
    pub executor_slot: Option<ExecutorSlotId>,
}

/// Structured fail-closed error returned while constructing or mutating a [`TopologyGraph`].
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
        }
    }
}

impl std::error::Error for GraphError {}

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

/// Computes a deterministic IEEE 802.3 CRC32 binding a `.lmnkl` v3 dormant state file to one
/// specific space identity (`space_name`, `parent_name`, `is_local_only`, and canonical
/// ASCII-lowercase `state_rel`).
#[must_use]
pub fn compute_space_binding_crc32(
    space_name: &str,
    parent_name: Option<&str>,
    is_local_only: bool,
    state_rel: Option<&str>,
) -> u32 {
    let mut buf = Vec::with_capacity(64);
    buf.extend_from_slice(b"LMNKL-BIND-V3");
    buf.extend_from_slice(&(space_name.len() as u32).to_le_bytes());
    buf.extend_from_slice(space_name.as_bytes());
    let parent = parent_name.unwrap_or("");
    buf.extend_from_slice(&(parent.len() as u32).to_le_bytes());
    buf.extend_from_slice(parent.as_bytes());
    buf.push(u8::from(is_local_only));
    let rel = state_rel.unwrap_or("");
    buf.extend_from_slice(&(rel.len() as u32).to_le_bytes());
    for byte in rel.bytes() {
        buf.push(byte.to_ascii_lowercase());
    }
    compute_crc32_ieee(&buf)
}

/// Immutable RAM-resident structural registry of spaces (domain-agnostic, lock-free via `Arc`).
///
/// Mutable per-turn pulses and step counters live strictly outside this struct inside
/// [`DynamicSpaceTable`] so normal turns never rebuild or clone the structural graph.
#[derive(Debug, Clone)]
pub struct TopologyGraph {
    public_base_crc32: u32,
    full_map_crc32: u32,
    nodes: Box<[SpaceNode]>,
    /// `(offset, total_len, public_len)` into `child_ids` (`8 B`, reusing former tuple padding).
    /// Public-eligible children occupy `[offset .. offset + public_len]`.
    child_ranges: Box<[(u32, u16, u16)]>,
    child_ids: Box<[SpaceId]>,
    cross_link_ranges: Box<[(u32, u16)]>,
    cross_links: Box<[CrossBoundaryLink]>,
    subtree_ranges: Box<[(u32, u32)]>,
    /// Populated only when at least one space is non-public; `None` means `subtree_ranges` is
    /// already 100% public-eligible (zero extra RAM on pure-public graphs).
    public_subtree_ranges: Option<Box<[(u32, u32)]>>,
    dfs_order: Box<[SpaceId]>,
    /// Populated only when at least one space is non-public; `None` aliases `dfs_order`.
    public_dfs_order: Option<Box<[SpaceId]>>,
    names: Box<[String]>,
    locators: Box<[PageLocator]>,
    topology_templates: Box<[ValidatedTopology]>,
    topology_indices: Box<[u16]>,
}

impl TopologyGraph {
    /// Compiles and statically audits an [`GraphBlueprint`] into an immutable
    /// `Arc<TopologyGraph>` fail-closed.
    ///
    /// Enforces:
    /// 1. Every `SpaceTopology`, `PhysicalBoundSpec`, `ResidualPolicy`, and `PageLocator` validity.
    /// 2. Unique parent-port bindings and strict acyclicity (zero cycles).
    /// 3. Pre-unfold transitive taint audit rejecting static indirect leaks of `LOCAL_ONLY` or
    ///    `SECRET | UNTRUSTED_IN` into `EGRESS_SINK` lanes.
    /// 4. Separated `public_base_crc32` (portable spaces only) and full `map_crc32` (all spaces).
    ///
    /// # Errors
    /// Returns [`GraphError`] on any structural, validation, cycle, or static taint violation.
    pub fn from_blueprint(blueprint: &GraphBlueprint) -> Result<Arc<Self>, GraphError> {
        let n = blueprint.spaces.len();
        if n == 0 || u32::try_from(n).is_err() {
            return Err(GraphError::EmptyBlueprint);
        }

        let mut topo_crcs = Vec::with_capacity(n);
        let mut validated_topos = Vec::with_capacity(n);
        let mut bound_ports: BTreeSet<(usize, u8)> = BTreeSet::new();
        let mut seen_state_rels: Vec<&str> = Vec::new();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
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
                || sp.topology.is_timeless_domain() != (sp.temporal_kind == TemporalKind::Timeless)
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
                if let Err(error) = validate_archive_relative_path(state_rel) {
                    return Err(GraphError::InvalidLocator {
                        space_index: idx,
                        error,
                    });
                }
                for &prev in &seen_state_rels {
                    if prev == state_rel.as_str() {
                        return Err(GraphError::InvalidLocator {
                            space_index: idx,
                            error: PathGuardError::DisallowedPathSyntax(
                                PathSyntaxReason::DuplicateStateLocator,
                            ),
                        });
                    }
                    if let Err(err) = check_relative_path_pair_collision(prev, state_rel) {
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
                seen_state_rels.push(state_rel.as_str());
            }
            if let Some(p_idx) = sp.parent {
                if p_idx >= n || p_idx == idx {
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
                if sp.parent_port as usize >= MAX_PORTS
                    || sp.parent_port >= p_count
                    || !bound_ports.insert((p_idx, sp.parent_port))
                {
                    return Err(GraphError::InvalidParentPort {
                        space_index: idx,
                        parent_index: p_idx,
                        port: sp.parent_port,
                    });
                }
                adj[p_idx].push(idx);
                indegree[idx] += 1;
            }
            topo_crcs.push(compute_topology_crc32(&sp.topology));
        }

        // Kahn topological ordering to prove strict acyclicity (roots first, leaves last).
        let mut topo_order = Vec::with_capacity(n);
        let mut queue: Vec<usize> = (0..n).filter(|&i| indegree[i] == 0).collect();
        let mut head = 0usize;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            topo_order.push(u);
            for &v in &adj[u] {
                indegree[v] -= 1;
                if indegree[v] == 0 {
                    queue.push(v);
                }
            }
        }
        if topo_order.len() != n {
            return Err(GraphError::CycleDetected);
        }

        // Compute tree depths, depth-1 subtree roots, resolved 4 root domains (enforcing
        // Active-only-cites-Active on parent edges), and depth/temporal absence clocks.
        let mut depths = vec![0u8; n];
        let mut subtree_roots = vec![SpaceId(0); n];
        let mut resolved_domains = vec![RootDomain::State; n];
        let mut resolved_absence = vec![AbsenceClockMode::DISABLED; n];
        for &u in &topo_order {
            let sp = &blueprint.spaces[u];
            if let Some(p_idx) = sp.parent {
                depths[u] = depths[p_idx].saturating_add(1);
                subtree_roots[u] = if depths[p_idx] == 0 {
                    SpaceId(u as u32)
                } else {
                    subtree_roots[p_idx]
                };
                let parent_dom = resolved_domains[p_idx];
                let dom = sp.root_domain.unwrap_or(parent_dom);
                if dom.is_active() && parent_dom.is_passive() {
                    return Err(GraphError::ActiveCitesPassiveDomain {
                        space_index: u,
                        target_index: p_idx,
                    });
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

        // Validate and group non-unfolding CrossBoundaryLink edges into CSR per observer.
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
            if resolved_domains[cl.observer].is_active() && resolved_domains[cl.target].is_passive()
            {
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
                for &child_idx in &adj[u] {
                    let prop_tags = PolicyTag::new(
                        trans_tags[child_idx].raw() & CROSS_SPACE_PROPAGATED_TAG_MASK,
                    );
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
            for &child_idx in &adj[u] {
                let p = blueprint.spaces[child_idx].parent_port as usize;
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

        // Pre-classify public eligibility so CSR child slices pack public-eligible children first
        // (`[offset .. offset + public_len]`) with zero duplicate child storage.
        let is_public_flags: Vec<bool> = (0..n)
            .map(|u| {
                is_space_public_eligible(
                    blueprint.spaces[u].is_local_only,
                    trans_tags[u],
                    trans_restrict[u],
                )
            })
            .collect();
        let mut child_ranges = Vec::with_capacity(n);
        let mut child_ids = Vec::with_capacity(n);
        for children in &mut adj {
            let mut pub_first = Vec::with_capacity(children.len());
            let mut conf_rest = Vec::new();
            for &c in children.iter() {
                if is_public_flags[c] {
                    pub_first.push(c);
                } else {
                    conf_rest.push(c);
                }
            }
            let pub_len = pub_first.len() as u16;
            pub_first.extend_from_slice(&conf_rest);
            *children = pub_first;
            let offset = child_ids.len() as u32;
            let total_len = children.len() as u16;
            child_ranges.push((offset, total_len, pub_len));
            for &c in children.iter() {
                child_ids.push(SpaceId(c as u32));
            }
        }

        let mut cross_link_ranges = Vec::with_capacity(n);
        let mut cross_links = Vec::with_capacity(blueprint.cross_links.len());
        for links in &links_per_observer {
            let offset = cross_links.len() as u32;
            let len = links.len() as u16;
            cross_link_ranges.push((offset, len));
            cross_links.extend_from_slice(links);
        }

        let (subtree_ranges, dfs_order) = build_euler_subtree_csr(n, &blueprint.spaces, &adj);

        let mut pub_hash_buf = Vec::new();
        let mut act_hash_buf = Vec::new();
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

            let parent_name = sp.parent.map(|p| blueprint.spaces[p].name.as_str());
            let space_binding_crc32 = compute_space_binding_crc32(
                &sp.name,
                parent_name,
                sp.is_local_only,
                sp.page_locator.state_rel.as_deref(),
            );
            let node = SpaceNode {
                id: SpaceId(idx as u32),
                parent: sp.parent.map(|p| SpaceId(p as u32)),
                subtree_root: subtree_roots[idx],
                depth: depths[idx],
                parent_port: sp.parent_port,
                role_flags: sp.role_flags,
                temporal_kind: sp.temporal_kind,
                root_domain: resolved_domains[idx],
                is_local_only: sp.is_local_only,
                transitive_tags: trans_tags[idx],
                transitive_restrict: trans_restrict[idx],
                absence_mode: resolved_absence[idx],
                domain_tag: sp.domain_tag,
                locality_sig_hint: sp.locality_sig_hint,
                topology_crc32: topo_crc,
                space_binding_crc32,
                executor_slot: sp.executor_slot,
            };
            append_active_node_digest(&mut act_hash_buf, &node, &sp.name, parent_name);
            if !sp.is_local_only {
                append_public_node_digest(&mut pub_hash_buf, &node, &sp.name, parent_name);
            }
            for link in &links_per_observer[idx] {
                let target_name = blueprint.spaces[link.target.index()].name.as_str();
                append_cross_link_digest(&mut act_hash_buf, &sp.name, link.local_port, target_name);
                if !sp.is_local_only && !blueprint.spaces[link.target.index()].is_local_only {
                    append_cross_link_digest(
                        &mut pub_hash_buf,
                        &sp.name,
                        link.local_port,
                        target_name,
                    );
                }
            }
            nodes.push(node);
            names.push(sp.name.clone());
            locators.push(sp.page_locator.clone());
        }

        let public_base_crc32 = compute_crc32_ieee(&pub_hash_buf);
        let full_map_crc32 = compute_crc32_ieee(&act_hash_buf);

        // When every space is public-eligible, reuse `dfs_order` and `subtree_ranges` directly
        // with zero extra allocation; otherwise build prefix-mapped public CSR indices (`O(N)`
        // build, `O(1)` Zero-Touch lookup).
        let all_public = is_public_flags.iter().all(|&flag| flag);
        let (public_dfs_order, public_subtree_ranges) = if all_public {
            (None, None)
        } else {
            let mut public_prefix = Vec::with_capacity(dfs_order.len() + 1);
            let mut pub_dfs = Vec::new();
            public_prefix.push(0u32);
            for &id in &dfs_order {
                if is_public_flags[id.index()] {
                    pub_dfs.push(id);
                }
                public_prefix.push(pub_dfs.len() as u32);
            }
            let mut pub_sub = Vec::with_capacity(n);
            for &(start, len) in &subtree_ranges {
                let p_start = public_prefix[start as usize];
                let p_end = public_prefix[(start as usize) + (len as usize)];
                pub_sub.push((p_start, p_end.saturating_sub(p_start)));
            }
            (
                Some(pub_dfs.into_boxed_slice()),
                Some(pub_sub.into_boxed_slice()),
            )
        };

        Ok(Arc::new(Self {
            public_base_crc32,
            full_map_crc32,
            nodes: nodes.into_boxed_slice(),
            child_ranges: child_ranges.into_boxed_slice(),
            child_ids: child_ids.into_boxed_slice(),
            cross_link_ranges: cross_link_ranges.into_boxed_slice(),
            cross_links: cross_links.into_boxed_slice(),
            subtree_ranges: subtree_ranges.into_boxed_slice(),
            public_subtree_ranges,
            dfs_order: dfs_order.into_boxed_slice(),
            public_dfs_order,
            names: names.into_boxed_slice(),
            locators: locators.into_boxed_slice(),
            topology_templates: topology_templates.into_boxed_slice(),
            topology_indices: topology_indices.into_boxed_slice(),
        }))
    }

    /// Atomically constructs a replacement immutable `Arc<TopologyGraph>` **only** after consuming
    /// a `Lv.1`-minted [`Clearance<Commit, JunctionMatchInfo>`].
    ///
    /// Because `Clearance::mint_verified` is strictly confined to
    /// `substrate/abstraction/kernel/src/junction.rs`, no
    /// untrusted (`UNTRUSTED_IN`) or ephemeral (`RESTRICT_EPHEMERAL`) proposal can ever acquire
    /// commit clearance to mutate the live topology graph.
    ///
    /// # Errors
    /// Returns [`GraphError`] if the clearance carries unexpected taint or `next_blueprint` fails
    /// structural or static safety validation.
    pub fn commit_mutation(
        clearance: Clearance<Commit, JunctionMatchInfo>,
        next_blueprint: &GraphBlueprint,
    ) -> Result<Arc<Self>, GraphError> {
        let info = clearance.into_inner();
        if info
            .combined_tags
            .has_any(liminika_liminal::POLICY_TAG_UNTRUSTED_IN)
            || (info.combined_restrict & RESTRICT_EPHEMERAL) != 0
        {
            return Err(GraphError::UntrustedMutationClearance);
        }
        Self::from_blueprint(next_blueprint)
    }

    /// Returns total number of registered spaces.
    #[inline(always)]
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` when zero spaces are registered.
    #[inline(always)]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// CRC32 over strictly portable (`!is_local_only`) spaces, invariant under local-only overlays.
    #[inline(always)]
    #[must_use]
    pub const fn public_base_crc32(&self) -> u32 {
        self.public_base_crc32
    }

    /// Visibility-scoped structural map CRC32 (`public_base_crc32` under
    /// [`TelemetryScope::PublicOnly`]; complete graph digest under
    /// [`TelemetryScope::LocalInclusive`]).
    #[inline(always)]
    #[must_use]
    pub const fn map_crc32(&self, scope: TelemetryScope) -> u32 {
        match scope {
            TelemetryScope::PublicOnly => self.public_base_crc32,
            TelemetryScope::LocalInclusive => self.full_map_crc32,
        }
    }

    /// Borrows immutable descriptor for `id`.
    #[inline(always)]
    #[must_use]
    pub fn node(&self, id: SpaceId) -> Option<&SpaceNode> {
        self.nodes.get(id.index())
    }

    /// Returns the slice of direct parent [`SpaceId`] entries for `id` (`&[]` for root spaces).
    ///
    /// Hides single-parent vs multi-parent DAG storage details behind a uniform slice accessor.
    #[inline(always)]
    #[must_use]
    pub fn parents(&self, id: SpaceId) -> &[SpaceId] {
        self.nodes
            .get(id.index())
            .map_or(&[], |node| node.parent.as_slice())
    }

    /// Returns the structural layer depth of `id` (`0` for root spaces; `0` when `id` is absent).
    #[inline(always)]
    #[must_use]
    pub fn layer_depth(&self, id: SpaceId) -> u8 {
        self.nodes.get(id.index()).map_or(0, |node| node.depth)
    }

    /// Returns the resolved [`RootDomain`] (`State`, `Contact`, `Trace`, or `Verify`) for `id`.
    #[inline(always)]
    #[must_use]
    pub fn root_domain(&self, id: SpaceId) -> Option<RootDomain> {
        self.nodes.get(id.index()).map(|node| node.root_domain)
    }

    /// Borrows human-readable space name for `id`.
    #[inline(always)]
    #[must_use]
    pub fn name(&self, id: SpaceId) -> Option<&str> {
        self.names.get(id.index()).map(String::as_str)
    }

    /// Borrows backing [`PageLocator`] for `id`.
    #[inline(always)]
    #[must_use]
    pub fn locator(&self, id: SpaceId) -> Option<&PageLocator> {
        self.locators.get(id.index())
    }

    /// Returns the slice of direct child [`SpaceId`] entries folded into `id`.
    #[inline(always)]
    #[must_use]
    pub(crate) fn children(&self, id: SpaceId) -> &[SpaceId] {
        let Some(&(offset, total_len, _)) = self.child_ranges.get(id.index()) else {
            return &[];
        };
        let start = offset as usize;
        let end = start + (total_len as usize);
        &self.child_ids[start..end]
    }

    #[inline(always)]
    #[must_use]
    fn public_children(&self, id: SpaceId) -> &[SpaceId] {
        let Some(&(offset, _, public_len)) = self.child_ranges.get(id.index()) else {
            return &[];
        };
        let start = offset as usize;
        let end = start + (public_len as usize);
        &self.child_ids[start..end]
    }

    /// Returns the slice of non-unfolding [`CrossBoundaryLink`] entries originating from
    /// `observer`.
    #[inline(always)]
    #[must_use]
    pub fn cross_links(&self, observer: SpaceId) -> &[CrossBoundaryLink] {
        let Some(&(offset, len)) = self.cross_link_ranges.get(observer.index()) else {
            return &[];
        };
        let start = offset as usize;
        let end = start + (len as usize);
        &self.cross_links[start..end]
    }

    /// Returns the complete contiguous DFS pre-order subtree rooted at `root` in `O(1)` lookup
    /// (`O(K)` slice).
    #[inline(always)]
    #[must_use]
    pub(crate) fn subtree_members(&self, root: SpaceId) -> &[SpaceId] {
        let Some(&(offset, len)) = self.subtree_ranges.get(root.index()) else {
            return &[];
        };
        let start = offset as usize;
        let end = start + (len as usize);
        &self.dfs_order[start..end]
    }

    #[inline(always)]
    #[must_use]
    fn public_subtree_members(&self, root: SpaceId) -> &[SpaceId] {
        let (Some(ranges), Some(order)) = (&self.public_subtree_ranges, &self.public_dfs_order)
        else {
            return self.subtree_members(root);
        };
        let Some(&(offset, len)) = ranges.get(root.index()) else {
            return &[];
        };
        let start = offset as usize;
        let end = start + (len as usize);
        &order[start..end]
    }

    /// Returns the precomputed DFS pre-order slice of strictly public-eligible [`SpaceId`]
    /// entries (`O(1)` access; zero touches of `local_only` or secret-tainted spaces).
    #[inline(always)]
    #[must_use]
    pub fn public_spaces(&self) -> &[SpaceId] {
        self.public_dfs_order.as_deref().unwrap_or(&self.dfs_order)
    }

    /// Extracts space IDs matching `filter` and visibility `scope` in `O(K)` time.
    ///
    /// Under [`TelemetryScope::PublicOnly`], `All`, `Subtree`, and `BoundedSubtree` read strictly
    /// from the precomputed public CSR indices (`0` touches of `local_only` / secret spaces).
    #[must_use]
    pub fn filter_spaces_scoped(
        &self,
        filter: DomainMapFilter,
        scope: TelemetryScope,
    ) -> Vec<SpaceId> {
        self.filter_spaces_scoped_counted(filter, scope).0
    }

    /// Extracts space IDs matching `filter` and visibility `scope` together with the exact
    /// deterministic number of nodes visited during selection (for Zero-Touch non-interference
    /// verification).
    #[must_use]
    pub fn filter_spaces_scoped_counted(
        &self,
        filter: DomainMapFilter,
        scope: TelemetryScope,
    ) -> (Vec<SpaceId>, usize) {
        match scope {
            TelemetryScope::PublicOnly => match filter {
                DomainMapFilter::All => {
                    let out = self.public_spaces().to_vec();
                    let visited = out.len();
                    (out, visited)
                }
                DomainMapFilter::Subtree(root) => {
                    let out = self.public_subtree_members(root).to_vec();
                    let visited = out.len();
                    (out, visited)
                }
                DomainMapFilter::BoundedSubtree { root, max_depth } => {
                    let Some(root_node) = self.node(root) else {
                        return (Vec::new(), 0);
                    };
                    let max_abs_depth = root_node.depth.saturating_add(max_depth);
                    if is_space_public_eligible(
                        root_node.is_local_only,
                        root_node.transitive_tags,
                        root_node.transitive_restrict,
                    ) {
                        let mut out = Vec::new();
                        let mut stack = vec![root];
                        while let Some(u) = stack.pop() {
                            let Some(u_node) = self.node(u) else {
                                continue;
                            };
                            out.push(u);
                            if u_node.depth < max_abs_depth {
                                for &c in self.public_children(u).iter().rev() {
                                    stack.push(c);
                                }
                            }
                        }
                        let visited = out.len();
                        (out, visited)
                    } else {
                        let pub_sub = self.public_subtree_members(root);
                        if pub_sub.is_empty() {
                            return (Vec::new(), 0);
                        }
                        let mut out = Vec::new();
                        let mut visited = 0usize;
                        for &u in pub_sub {
                            visited += 1;
                            if self.node(u).is_some_and(|n| n.depth <= max_abs_depth) {
                                out.push(u);
                            }
                        }
                        (out, visited)
                    }
                }
            },
            TelemetryScope::LocalInclusive => {
                let out = match filter {
                    DomainMapFilter::All => self.dfs_order.to_vec(),
                    DomainMapFilter::Subtree(root) => self.subtree_members(root).to_vec(),
                    DomainMapFilter::BoundedSubtree { root, max_depth } => {
                        let Some(root_node) = self.node(root) else {
                            return (Vec::new(), 0);
                        };
                        let max_abs_depth = root_node.depth.saturating_add(max_depth);
                        let mut out = Vec::new();
                        let mut stack = vec![root];
                        while let Some(u) = stack.pop() {
                            let Some(u_node) = self.node(u) else {
                                continue;
                            };
                            out.push(u);
                            if u_node.depth < max_abs_depth {
                                for &c in self.children(u).iter().rev() {
                                    stack.push(c);
                                }
                            }
                        }
                        out
                    }
                };
                let visited = out.len();
                (out, visited)
            }
        }
    }

    /// Renders a Mode-1 static domain blueprint Mermaid `flowchart TD` diagram over `filter` and
    /// visibility `scope`.
    #[must_use]
    pub fn render_domain_map_mermaid_scoped(
        &self,
        filter: DomainMapFilter,
        scope: TelemetryScope,
    ) -> String {
        render_static_domain_map_mermaid_scoped(self, filter, scope)
    }

    /// Borrows the deduplicated shared [`SpaceTopology`] template assigned to `id`.
    #[inline(always)]
    #[must_use]
    pub fn topology(&self, id: SpaceId) -> Option<&SpaceTopology> {
        let &tmpl_idx = self.topology_indices.get(id.index())?;
        self.topology_templates
            .get(usize::from(tmpl_idx))
            .map(ValidatedTopology::inner)
    }

    /// Borrows the deduplicated pre-validated [`ValidatedTopologyRef`] proof assigned to `id`.
    #[inline(always)]
    #[must_use]
    pub fn validated_topology(&self, id: SpaceId) -> Option<ValidatedTopologyRef<'_>> {
        let &tmpl_idx = self.topology_indices.get(id.index())?;
        self.topology_templates
            .get(usize::from(tmpl_idx))
            .map(ValidatedTopology::as_ref)
    }

    /// Returns a copy of the pre-validated [`ValidatedTopology`] proof assigned to `id`.
    #[inline(always)]
    #[must_use]
    pub fn validated_topology_owned(&self, id: SpaceId) -> Option<ValidatedTopology> {
        let &tmpl_idx = self.topology_indices.get(id.index())?;
        self.topology_templates.get(usize::from(tmpl_idx)).copied()
    }

    /// Returns the number of unique deduplicated [`SpaceTopology`] templates held by this graph.
    #[inline(always)]
    #[must_use]
    pub fn topology_template_count(&self) -> usize {
        self.topology_templates.len()
    }

    /// Returns the total byte footprint of the interned [`SpaceTopology`] template table and
    /// per-space `u16` index array.
    #[inline(always)]
    #[must_use]
    pub fn topology_storage_bytes(&self) -> usize {
        std::mem::size_of_val(self.topology_templates.as_ref())
            + std::mem::size_of_val(self.topology_indices.as_ref())
    }

    /// Estimates resident RAM footprint of this immutable graph in bytes.
    #[must_use]
    pub fn estimated_ram_bytes(&self) -> usize {
        let base = std::mem::size_of_val(self.nodes.as_ref())
            + std::mem::size_of_val(self.child_ranges.as_ref())
            + std::mem::size_of_val(self.child_ids.as_ref())
            + std::mem::size_of_val(self.cross_link_ranges.as_ref())
            + std::mem::size_of_val(self.cross_links.as_ref())
            + std::mem::size_of_val(self.subtree_ranges.as_ref())
            + self
                .public_subtree_ranges
                .as_deref()
                .map_or(0, std::mem::size_of_val)
            + std::mem::size_of_val(self.dfs_order.as_ref())
            + self
                .public_dfs_order
                .as_deref()
                .map_or(0, std::mem::size_of_val)
            + std::mem::size_of_val(self.names.as_ref())
            + std::mem::size_of_val(self.locators.as_ref())
            + self.topology_storage_bytes();
        let name_bytes: usize = self.names.iter().map(String::len).sum();
        let loc_bytes: usize = self
            .locators
            .iter()
            .map(|l| l.blueprint_rel.len() + l.state_rel.as_ref().map_or(0, String::len))
            .sum();
        base + name_bytes + loc_bytes
    }

    /// Projects this immutable graph (plus optional live [`DynamicSpaceTable`] telemetry) into a
    /// visibility-scoped human-readable Mermaid `flowchart TD` diagram directly from the runtime
    /// SSOT.
    #[must_use]
    pub fn render_mermaid(
        &self,
        dynamic: Option<&DynamicSpaceTable>,
        scope: TelemetryScope,
    ) -> String {
        let mut out = String::from("flowchart TD\n");
        let selected: &[SpaceId] = match scope {
            TelemetryScope::PublicOnly => self.public_spaces(),
            TelemetryScope::LocalInclusive => &self.dfs_order,
        };
        let visible_set: BTreeSet<SpaceId> = selected.iter().copied().collect();
        for &id in selected {
            let Some(node) = self.node(id) else {
                continue;
            };
            let label = escape_mermaid_label(self.name(id).unwrap_or("space"));
            let scope_badge = if node.is_local_only {
                "LocalOnly"
            } else {
                "Portable"
            };
            let pulse = dynamic
                .and_then(|d| d.pulse(id))
                .filter(|p| scope == TelemetryScope::LocalInclusive || is_pulse_public_eligible(p));
            let state_badge = match pulse {
                None => "Dormant",
                Some(p) if p.is_fault() => "Fault",
                Some(p) if (p.pulse_flags & PULSE_FLAG_POLICY_VETO) != 0 => "Veto",
                Some(p) if (p.pulse_flags & PULSE_FLAG_NOMINAL_RETURN) != 0 => "Nominal",
                Some(p) if (p.pulse_flags & PULSE_FLAG_EXTERIOR_ALERT) != 0 => "Exterior",
                Some(p) if matches!(p.lacuna(), Lacuna::Interior) => "Interior",
                Some(_) => "Dormant",
            };
            out.push_str(&format!(
                "  S{}[\"{} [{}, {}]\"]\n",
                id.0, label, scope_badge, state_badge
            ));
        }
        for &id in selected {
            let Some(node) = self.node(id) else {
                continue;
            };
            if let Some(parent) = node.parent
                && visible_set.contains(&parent)
            {
                out.push_str(&format!(
                    "  S{} -->|\"p{} tags=0x{:02X}\"| S{}\n",
                    parent.0,
                    node.parent_port,
                    node.transitive_tags.raw(),
                    node.id.0
                ));
            }
        }
        out
    }
}

/// Escapes syntax-sensitive Mermaid/HTML characters and sanitizes control characters inside a
/// double-quoted node label in a single pass while keeping standard identifier text unchanged.
pub(crate) fn escape_mermaid_label(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            c if c.is_control() => out.push(' '),
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '#' => out.push_str("&#35;"),
            '%' => out.push_str("&#37;"),
            '`' => out.push_str("&#96;"),
            '\\' => out.push_str("&#92;"),
            '[' => out.push_str("&#91;"),
            ']' => out.push_str("&#93;"),
            '(' => out.push_str("&#40;"),
            ')' => out.push_str("&#41;"),
            '{' => out.push_str("&#123;"),
            '}' => out.push_str("&#125;"),
            ';' => out.push_str("&#59;"),
            c => out.push(c),
        }
    }
    out
}

fn build_euler_subtree_csr(
    n: usize,
    spaces: &[SpaceBlueprint],
    adj: &[Vec<usize>],
) -> (Vec<(u32, u32)>, Vec<SpaceId>) {
    let mut subtree_ranges = vec![(0u32, 0u32); n];
    let mut dfs_order = Vec::with_capacity(n);
    // Iterative DFS stack: `(node_index, is_exit_marker)`.
    let mut stack: Vec<(usize, bool)> = Vec::with_capacity(n * 2);
    for (idx, sp) in spaces.iter().enumerate().rev() {
        if sp.parent.is_none() {
            stack.push((idx, false));
        }
    }
    while let Some((u, exiting)) = stack.pop() {
        if exiting {
            let start = subtree_ranges[u].0;
            let len = (dfs_order.len() as u32).saturating_sub(start);
            subtree_ranges[u] = (start, len);
        } else {
            let start = dfs_order.len() as u32;
            subtree_ranges[u] = (start, 0);
            dfs_order.push(SpaceId(u as u32));
            stack.push((u, true));
            for &c in adj[u].iter().rev() {
                stack.push((c, false));
            }
        }
    }
    (subtree_ranges, dfs_order)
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
    parent_name: Option<&str>,
) {
    match parent_name {
        Some(pn) => {
            buf.push(1);
            buf.extend_from_slice(&(pn.len() as u32).to_le_bytes());
            buf.extend_from_slice(pn.as_bytes());
        }
        None => buf.push(0),
    }
    buf.push(node.parent_port);
    buf.push(node.role_flags);
    buf.push(node.temporal_kind.code());
    buf.push(node.root_domain.code());
    buf.extend_from_slice(&node.domain_tag.to_le_bytes());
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
    parent_name: Option<&str>,
) {
    buf.extend_from_slice(&node.id.0.to_le_bytes());
    buf.extend_from_slice(&node.parent.map_or(u32::MAX, |p| p.0).to_le_bytes());
    append_public_node_digest(buf, node, name, parent_name);
    buf.push(u8::from(node.is_local_only));
    buf.push(node.transitive_tags.raw());
    buf.push(node.transitive_restrict);
}

/// Strictly separated mutable runtime table holding dormant `64 B` [`BoundaryPulse`] summaries,
/// step counters, and dirty flags with O(1) per-turn updates (zero cloning of [`TopologyGraph`]).
#[derive(Debug, Clone)]
pub struct DynamicSpaceTable {
    pulses: Box<[BoundaryPulse]>,
    step_counts: Box<[u32]>,
    dirty: Box<[bool]>,
}

impl DynamicSpaceTable {
    /// Allocates a zeroed dormant [`DynamicSpaceTable`] sized to `graph.len()`.
    #[must_use]
    pub fn for_graph(graph: &TopologyGraph) -> Self {
        let n = graph.len();
        Self {
            pulses: vec![BoundaryPulse::zeroed(); n].into_boxed_slice(),
            step_counts: vec![0u32; n].into_boxed_slice(),
            dirty: vec![false; n].into_boxed_slice(),
        }
    }

    /// Records the latest `64 B` [`BoundaryPulse`] emitted by `id` in O(1) without touching the
    /// immutable [`TopologyGraph`].
    #[inline]
    pub fn record_pulse(&mut self, id: SpaceId, pulse: BoundaryPulse) {
        let idx = id.index();
        if idx < self.pulses.len() {
            self.pulses[idx] = pulse;
            self.step_counts[idx] = self.step_counts[idx].saturating_add(1);
            self.dirty[idx] = true;
        }
    }

    /// Seeds a dormant `64 B` [`BoundaryPulse`] from a persisted `.lmnkl` header without marking
    /// the space dirty.
    #[inline]
    pub fn seed_dormant_pulse(&mut self, id: SpaceId, pulse: BoundaryPulse) {
        let idx = id.index();
        if idx < self.pulses.len() {
            self.pulses[idx] = pulse;
            self.dirty[idx] = false;
        }
    }

    /// Borrows the latest `64 B` [`BoundaryPulse`] for `id`.
    #[inline(always)]
    #[must_use]
    pub fn pulse(&self, id: SpaceId) -> Option<&BoundaryPulse> {
        self.pulses.get(id.index())
    }

    /// Inspects the child's lossless internal [`Lacuna`] (`Interior` vs `Exterior` vs
    /// `Unobserved`) directly from its retained `64 B` [`BoundaryPulse`], without relaxing the
    /// cross-space zero-trust demotion applied by `PortObservation::from_cross_space_pulse`.
    #[inline(always)]
    #[must_use]
    pub fn space_lacuna(&self, id: SpaceId) -> Lacuna {
        self.pulse(id).map_or(Lacuna::Unobserved, |p| p.lacuna())
    }

    /// Returns the number of live steps executed by `id`.
    #[inline(always)]
    #[must_use]
    pub fn step_count(&self, id: SpaceId) -> u32 {
        self.step_counts.get(id.index()).copied().unwrap_or(0)
    }

    /// Returns `true` when `id` has unflushed runtime changes.
    #[inline(always)]
    #[must_use]
    pub fn is_dirty(&self, id: SpaceId) -> bool {
        self.dirty.get(id.index()).copied().unwrap_or(false)
    }

    /// Marks `id` clean after flushing its `.lmnkl` snapshot.
    #[inline(always)]
    pub fn clear_dirty(&mut self, id: SpaceId) {
        if let Some(slot) = self.dirty.get_mut(id.index()) {
            *slot = false;
        }
    }

    /// Restores `id`'s pulse, step counter, and dirty flag verbatim (used when rolling back a
    /// partially unfolded domain turn after a sibling/parent execution error).
    #[inline]
    pub(crate) fn restore_entry(
        &mut self,
        id: SpaceId,
        pulse: BoundaryPulse,
        step_count: u32,
        dirty: bool,
    ) {
        let idx = id.index();
        if idx < self.pulses.len() {
            self.pulses[idx] = pulse;
            self.step_counts[idx] = step_count;
            self.dirty[idx] = dirty;
        }
    }

    /// Returns the RAM footprint of this mutable pulse table in bytes (`~69 B` / space).
    #[must_use]
    pub fn estimated_ram_bytes(&self) -> usize {
        std::mem::size_of_val(self.pulses.as_ref())
            + std::mem::size_of_val(self.step_counts.as_ref())
            + std::mem::size_of_val(self.dirty.as_ref())
    }
}
