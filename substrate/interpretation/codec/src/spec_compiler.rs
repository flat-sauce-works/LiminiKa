// name: substrate/interpretation/codec/src/spec_compiler.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-duplication compiler lowering a validated structure-only [`liminika_spec::SpecDocument`]
//! (`.lmnk 1.0`) into a [`crate::GraphBlueprint`] and proof-carrying [`crate::AuditedBlueprint`].
//!
//! All structural acyclicity, port-slot uniqueness, transitive taint propagation, and static
//! indirect egress hazard auditing remain owned solely by [`crate::audit_blueprint`].

use std::collections::BTreeMap;
use std::fmt;

use crate::{
    AbsenceClockMode, AuditedBlueprint, CrossBoundaryLinkBlueprint, DecayUnitSec, GraphBlueprint,
    GraphError, PageLocator, ParentBinding, RUNTIME_BOUND_AXES, RootDomain, SpaceBlueprint,
    audit_blueprint,
};
use liminika_core::compute_crc32_ieee;
use liminika_kernel::{
    KernelMode, LANE_FLAG_BYPASS_OK, LANE_FLAG_EGRESS_PATH, LaneSpec, MAX_LANES, PORT_ROLE_ANCHOR,
    PORT_ROLE_SUBSPACE, PORT_ROLE_TIMELESS, PhysicalBoundSpec, PortSpec, ResidualPolicy,
    SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS, TOPOLOGY_FLAG_TIMELESS,
};
use liminika_liminal::{
    MAX_PORTS, POLICY_TAG_DESTRUCTIVE, POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY,
    POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, PolicyTag,
    RESTRICT_EPHEMERAL, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED, TagClause,
    TemporalKind,
};
use liminika_spec::{
    ParentPortRef, SpaceDecl, Span, SpecDocument, SpecError, SpecErrorKind, SpecKernelMode,
    SpecPolicyTag, SpecRestrict, SpecTemporalKind, parse_and_validate_lmnk,
};

// Compile-time parity between dependency-free `liminika-spec` bit mirrors and `Lv.0 liminika-liminal`.
const _: () = {
    assert!(SpecPolicyTag::Secret.bit() == POLICY_TAG_SECRET);
    assert!(SpecPolicyTag::UntrustedIn.bit() == POLICY_TAG_UNTRUSTED_IN);
    assert!(SpecPolicyTag::EgressSink.bit() == POLICY_TAG_EGRESS_SINK);
    assert!(SpecPolicyTag::Destructive.bit() == POLICY_TAG_DESTRUCTIVE);
    assert!(SpecPolicyTag::PinnedGuard.bit() == POLICY_TAG_PINNED_GUARD);
    assert!(SpecRestrict::NoEgress.bit() == RESTRICT_NO_EGRESS);
    assert!(SpecRestrict::Ephemeral.bit() == RESTRICT_EPHEMERAL);
    assert!(SpecRestrict::Pinned.bit() == RESTRICT_PINNED);
};

/// Default lane capacity budget when compiling declarative `.lmnk 1.0` lanes without tuning
/// parameters.
const DEFAULT_LANE_COST_BUDGET: u8 = 64;

/// Structured fail-closed error produced when compiling `.lmnk 1.0` into a [`GraphBlueprint`] or
/// [`AuditedBlueprint`] (carries rich human diagnostics for CLI `check`/`inspect`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpecCompileError {
    /// Lexical, syntactic, version, or structural `.lmnk 1.0` specification validation error.
    Spec(SpecError),
    /// Downstream [`audit_blueprint`] DAG or static taint audit error.
    Graph(GraphError),
    /// Space referenced an invalid or unresolvable `parents = a:port` binding.
    InvalidParentPortBinding {
        /// Space whose `parents` port binding failed resolution.
        space: String,
        /// Human-readable diagnostic message.
        detail: String,
    },
    /// Space port/lane mapping exceeded `Lv.1` fixed limits (`MAX_PORTS` / `MAX_LANES`) or lacked
    /// any non-egress port for Default-Deny lane synthesis.
    TopologyLimit {
        /// Offending space name.
        space: String,
        /// Human-readable diagnostic message.
        detail: String,
    },
}

/// Compact `Copy`, zero-`String` compilation failure summary embedded inside security-boundary
/// errors such as [`crate::LmnkPackageError`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecCompileFailure {
    /// `.lmnk 1.0` lexical, syntactic, version, or structural validation failure.
    Spec {
        /// Structured specification error category.
        kind: SpecErrorKind,
        /// One-based source line and column span.
        span: Span,
    },
    /// Downstream [`audit_blueprint`] DAG, domain, or static taint audit error.
    Graph(GraphError),
    /// Space referenced an invalid or colliding `parents = a:port` or `observes` binding.
    InvalidParentPortBinding,
    /// Space port/lane mapping exceeded `Lv.1` fixed limits or lacked a non-egress lane.
    TopologyLimit,
}

impl fmt::Display for SpecCompileFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spec { kind, span } => write!(f, "spec error at {span}: {kind:?}"),
            Self::Graph(e) => write!(f, "graph error: {e}"),
            Self::InvalidParentPortBinding => {
                write!(f, "invalid parents port or observes binding")
            }
            Self::TopologyLimit => write!(f, "space topology limit exceeded"),
        }
    }
}

impl std::error::Error for SpecCompileFailure {}

impl From<SpecError> for SpecCompileFailure {
    fn from(e: SpecError) -> Self {
        Self::Spec {
            kind: e.kind,
            span: e.span,
        }
    }
}

impl From<GraphError> for SpecCompileFailure {
    fn from(e: GraphError) -> Self {
        Self::Graph(e)
    }
}

impl From<&SpecCompileError> for SpecCompileFailure {
    fn from(e: &SpecCompileError) -> Self {
        match e {
            SpecCompileError::Spec(se) => Self::Spec {
                kind: se.kind,
                span: se.span,
            },
            SpecCompileError::Graph(ge) => Self::Graph(*ge),
            SpecCompileError::InvalidParentPortBinding { .. } => Self::InvalidParentPortBinding,
            SpecCompileError::TopologyLimit { .. } => Self::TopologyLimit,
        }
    }
}

impl From<SpecCompileError> for SpecCompileFailure {
    fn from(e: SpecCompileError) -> Self {
        Self::from(&e)
    }
}

impl fmt::Display for SpecCompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spec(e) => write!(f, "spec error: {e}"),
            Self::Graph(e) => write!(f, "graph error: {e}"),
            Self::InvalidParentPortBinding { space, detail } => {
                write!(f, "space '{space}' parent port binding error: {detail}")
            }
            Self::TopologyLimit { space, detail } => {
                write!(f, "space '{space}' topology limit error: {detail}")
            }
        }
    }
}

impl std::error::Error for SpecCompileError {}

impl From<SpecError> for SpecCompileError {
    fn from(e: SpecError) -> Self {
        Self::Spec(e)
    }
}

impl From<GraphError> for SpecCompileError {
    fn from(e: GraphError) -> Self {
        Self::Graph(e)
    }
}

/// Canonical domain-agnostic default physical bound specifications for runtime spaces.
#[must_use]
pub const fn default_runtime_bounds() -> [PhysicalBoundSpec; RUNTIME_BOUND_AXES] {
    [
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
        PhysicalBoundSpec::new(22_000, 2_000, 2, 16, 40),
    ]
}

/// Canonical domain-agnostic default residual policy (`Strict` mode, zero empirical floats).
#[must_use]
pub const fn default_runtime_residual() -> ResidualPolicy {
    ResidualPolicy::new(KernelMode::Strict, 2, 8, 0)
}

/// Derives a deterministic 32-bit `locality_sig_hint` purely from a space's own name and explicit
/// port names (independent of siblings, children, or confined subtrees).
fn derive_deterministic_sig_hint(sp: &SpaceDecl) -> u32 {
    let mut buf = Vec::with_capacity(32 + sp.name.len());
    buf.extend_from_slice(b"LMNK-V1-SIG-HINT\0");
    buf.extend_from_slice(&(sp.name.len() as u32).to_le_bytes());
    buf.extend_from_slice(sp.name.as_bytes());
    buf.extend_from_slice(&(sp.ports.len() as u32).to_le_bytes());
    for p in &sp.ports {
        buf.extend_from_slice(&(p.name.len() as u32).to_le_bytes());
        buf.extend_from_slice(p.name.as_bytes());
    }
    compute_crc32_ieee(&buf)
}

/// Compiles a validated structure-only [`SpecDocument`] into a [`GraphBlueprint`].
///
/// Each space's compiled [`SpaceTopology`] and derived `locality_sig_hint` depend strictly on that
/// space's own declaration (never on attached child nodes or siblings), and all portable child
/// `parents = a:port` and portable `observes` slots are allocated strictly before confined ones,
/// guaranteeing bit-for-bit [`AuditedBlueprint::public_base_crc32`] invariance when
/// [`SpecDocument::detach_local`] strips confined subtrees in any declaration order.
///
/// # Errors
/// Returns [`SpecCompileError`] if parent references, port slots, or lane bindings cannot be
/// mapped cleanly onto `Lv.1` fixed limits.
pub fn compile_spec_to_blueprint(
    doc: &SpecDocument,
    blueprint_rel: &str,
    default_bounds: [PhysicalBoundSpec; RUNTIME_BOUND_AXES],
    default_residual: ResidualPolicy,
) -> Result<GraphBlueprint, SpecCompileError> {
    let mut name_to_idx: BTreeMap<&str, usize> = BTreeMap::new();
    for (idx, sp) in doc.spaces.iter().enumerate() {
        name_to_idx.insert(sp.name.as_str(), idx);
    }

    // First pass: compile each space's own topology and record named port -> slot lookup tables.
    let mut compiled_topos: Vec<SpaceTopology> = Vec::with_capacity(doc.spaces.len());
    let mut port_name_maps: Vec<BTreeMap<String, u8>> = Vec::with_capacity(doc.spaces.len());
    for sp in &doc.spaces {
        let (topo, port_map) = compile_space_topology(sp)?;
        compiled_topos.push(topo);
        port_name_maps.push(port_map);
    }

    // Second pass: reserve all explicitly bound ports on parents and explicit port `observes`.
    // Track portable-only reservations separately from all reservations so `detach_local()`
    // preserves every portable space's `parents = a:port` and `observes` slot bit-for-bit.
    let mut used_public_slots: Vec<[bool; MAX_PORTS]> = vec![[false; MAX_PORTS]; doc.spaces.len()];
    let mut used_all_slots: Vec<[bool; MAX_PORTS]> = vec![[false; MAX_PORTS]; doc.spaces.len()];
    let mut cross_links: Vec<CrossBoundaryLinkBlueprint> = Vec::new();
    for (idx, sp) in doc.spaces.iter().enumerate() {
        let observer_portable = !sp.is_confined_effective();
        for p in &sp.ports {
            if let Some(ref target_name) = p.observes {
                let &t_idx = name_to_idx.get(target_name.as_str()).ok_or_else(|| {
                    SpecCompileError::InvalidParentPortBinding {
                        space: sp.name.clone(),
                        detail: format!("port '{}' observes unknown space '{target_name}'", p.name),
                    }
                })?;
                let &slot = port_name_maps[idx].get(&p.name).ok_or_else(|| {
                    SpecCompileError::TopologyLimit {
                        space: sp.name.clone(),
                        detail: format!("port '{}' missing compiled slot", p.name),
                    }
                })?;
                if (slot as usize) < MAX_PORTS {
                    used_all_slots[idx][slot as usize] = true;
                    if observer_portable && !doc.spaces[t_idx].is_confined_effective() {
                        used_public_slots[idx][slot as usize] = true;
                    }
                }
                cross_links.push(CrossBoundaryLinkBlueprint {
                    observer: idx,
                    local_port: slot,
                    target: t_idx,
                });
            }
        }
    }
    for sp in &doc.spaces {
        for parent_decl in &sp.parents {
            let parent_name = parent_decl.space.as_str();
            let &p_idx = name_to_idx.get(parent_name).ok_or_else(|| {
                SpecCompileError::InvalidParentPortBinding {
                    space: sp.name.clone(),
                    detail: format!("unknown parent space '{parent_name}'"),
                }
            })?;
            let explicit_slot = match &parent_decl.port {
                Some(ParentPortRef::Slot(s)) => Some(*s),
                Some(ParentPortRef::Named(port_name)) => Some(
                    port_name_maps[p_idx]
                        .get(port_name)
                        .copied()
                        .ok_or_else(|| SpecCompileError::InvalidParentPortBinding {
                            space: sp.name.clone(),
                            detail: format!(
                                "parent space '{parent_name}' has no port named '{port_name}'"
                            ),
                        })?,
                ),
                None => None,
            };
            if let Some(slot) = explicit_slot
                && (slot as usize) < MAX_PORTS
            {
                used_all_slots[p_idx][slot as usize] = true;
                if !sp.is_confined_effective() {
                    used_public_slots[p_idx][slot as usize] = true;
                }
            }
        }
    }

    // Third & fourth passes (portable-first across BOTH multi-parent `parents = a[:port]` bindings
    // and space-level `observes` before any confined allocation) guarantee that confined siblings
    // in any declaration order never shift or collide with portable auto-assigned slots
    // (`public_base_crc32()` invariance).
    let mut resolved_parents: Vec<Vec<ParentBinding>> = vec![Vec::new(); doc.spaces.len()];
    let mut next_public_auto_slot: Vec<u8> = vec![1u8; doc.spaces.len()];
    let mut next_local_auto_slot: Vec<u8> = vec![1u8; doc.spaces.len()];

    for pass_portable in [true, false] {
        // Assign child parent-port slots across every declared parent (`0..=4`) for this zone pass.
        for (idx, sp) in doc.spaces.iter().enumerate() {
            let is_portable = !sp.is_confined_effective();
            if is_portable != pass_portable {
                continue;
            }
            for parent_decl in &sp.parents {
                let parent_name = parent_decl.space.as_str();
                let &p_idx = name_to_idx.get(parent_name).ok_or_else(|| {
                    SpecCompileError::InvalidParentPortBinding {
                        space: sp.name.clone(),
                        detail: format!("unknown parent space '{parent_name}'"),
                    }
                })?;
                let slot = match &parent_decl.port {
                    Some(ParentPortRef::Slot(s)) => *s,
                    Some(ParentPortRef::Named(port_name)) => port_name_maps[p_idx]
                        .get(port_name)
                        .copied()
                        .ok_or_else(|| SpecCompileError::InvalidParentPortBinding {
                            space: sp.name.clone(),
                            detail: format!(
                                "parent space '{parent_name}' has no port named '{port_name}'"
                            ),
                        })?,
                    None if is_portable => {
                        let mut s = next_public_auto_slot[p_idx];
                        while (s as usize) < MAX_PORTS && used_public_slots[p_idx][s as usize] {
                            s += 1;
                        }
                        if (s as usize) >= MAX_PORTS {
                            return Err(SpecCompileError::TopologyLimit {
                                space: sp.name.clone(),
                                detail: format!(
                                    "parent space '{parent_name}' has no free parent port slot (max {MAX_PORTS})"
                                ),
                            });
                        }
                        if used_all_slots[p_idx][s as usize] {
                            return Err(SpecCompileError::InvalidParentPortBinding {
                                space: sp.name.clone(),
                                detail: format!(
                                    "auto parent port slot {s} on '{parent_name}' collides with an \
                                     explicitly pinned confined sibling (assign explicit \
                                     `parents = {parent_name}:<port>` to preserve detach_local invariance)"
                                ),
                            });
                        }
                        used_public_slots[p_idx][s as usize] = true;
                        used_all_slots[p_idx][s as usize] = true;
                        next_public_auto_slot[p_idx] = s.saturating_add(1);
                        s
                    }
                    None => {
                        let mut s = next_local_auto_slot[p_idx];
                        while (s as usize) < MAX_PORTS && used_all_slots[p_idx][s as usize] {
                            s += 1;
                        }
                        if (s as usize) >= MAX_PORTS {
                            return Err(SpecCompileError::TopologyLimit {
                                space: sp.name.clone(),
                                detail: format!(
                                    "parent space '{parent_name}' has no free parent port slot (max {MAX_PORTS})"
                                ),
                            });
                        }
                        used_all_slots[p_idx][s as usize] = true;
                        next_local_auto_slot[p_idx] = s.saturating_add(1);
                        s
                    }
                };
                resolved_parents[idx].push(ParentBinding {
                    parent: p_idx,
                    port: slot,
                });
            }
        }

        // Assign space-level `observes` links for this zone pass.
        for (idx, sp) in doc.spaces.iter().enumerate() {
            let observer_portable = !sp.is_confined_effective();
            if observer_portable != pass_portable {
                continue;
            }
            for target_name in &sp.observes {
                let &t_idx = name_to_idx.get(target_name.as_str()).ok_or_else(|| {
                    SpecCompileError::InvalidParentPortBinding {
                        space: sp.name.clone(),
                        detail: format!(
                            "space '{}' observes unknown space '{target_name}'",
                            sp.name
                        ),
                    }
                })?;
                let p_count = compiled_topos[idx].port_count as usize;
                let chosen = if observer_portable {
                    let c = (0..p_count)
                        .find(|&s| {
                            !used_public_slots[idx][s] && compiled_topos[idx].ports[s].is_timeless()
                        })
                        .or_else(|| (1..p_count).find(|&s| !used_public_slots[idx][s]))
                        .ok_or_else(|| SpecCompileError::TopologyLimit {
                            space: sp.name.clone(),
                            detail: format!(
                                "space '{}' has no free port slot for `observes = {target_name}`",
                                sp.name
                            ),
                        })?;
                    if used_all_slots[idx][c] {
                        return Err(SpecCompileError::InvalidParentPortBinding {
                            space: sp.name.clone(),
                            detail: format!(
                                "auto `observes = {target_name}` slot {c} on '{}' collides with a \
                                 confined child slot (bind `observes` to an explicit port)",
                                sp.name
                            ),
                        });
                    }
                    used_public_slots[idx][c] = true;
                    used_all_slots[idx][c] = true;
                    c
                } else {
                    let c = (0..p_count)
                        .find(|&s| {
                            !used_all_slots[idx][s] && compiled_topos[idx].ports[s].is_timeless()
                        })
                        .or_else(|| (1..p_count).find(|&s| !used_all_slots[idx][s]))
                        .ok_or_else(|| SpecCompileError::TopologyLimit {
                            space: sp.name.clone(),
                            detail: format!(
                                "space '{}' has no free port slot for `observes = {target_name}`",
                                sp.name
                            ),
                        })?;
                    used_all_slots[idx][c] = true;
                    c
                };
                cross_links.push(CrossBoundaryLinkBlueprint {
                    observer: idx,
                    local_port: chosen as u8,
                    target: t_idx,
                });
            }
        }
    }

    let mut spaces: Vec<SpaceBlueprint> = Vec::with_capacity(doc.spaces.len());
    for (idx, sp) in doc.spaces.iter().enumerate() {
        let parents = std::mem::take(&mut resolved_parents[idx]);
        let mut required_parent_mask = 0u8;
        for (bit_idx, p_decl) in sp.parents.iter().enumerate() {
            if bit_idx < crate::MAX_LAYER_PARENTS
                && sp.required_parents.iter().any(|rp| rp == &p_decl.space)
            {
                required_parent_mask |= 1u8 << bit_idx;
            }
        }

        let mut role_flags = 0u8;
        for role in &sp.roles {
            role_flags |= role.bit();
        }
        if role_flags == 0 {
            role_flags = if sp.temporal == SpecTemporalKind::Timeless {
                PORT_ROLE_TIMELESS
            } else if parents.is_empty() {
                PORT_ROLE_ANCHOR
            } else {
                PORT_ROLE_SUBSPACE
            };
        }

        let temporal_kind = match sp.temporal {
            SpecTemporalKind::Temporal => TemporalKind::Temporal,
            SpecTemporalKind::Timeless => TemporalKind::Timeless,
        };
        let absence_mode = if temporal_kind == TemporalKind::Timeless {
            None
        } else if let Some(epochs) = sp.parent_decay_epochs {
            Some(AbsenceClockMode::ParentTurns(epochs))
        } else {
            sp.cadence_sec
                .map(|sec| AbsenceClockMode::WallClockSec(DecayUnitSec::new(sec)))
        };

        let kernel_mode = match sp.mode {
            SpecKernelMode::Strict => KernelMode::Strict,
            SpecKernelMode::Residual => KernelMode::Residual,
        };
        let residual = ResidualPolicy::new(
            kernel_mode,
            default_residual.decay_shift,
            default_residual.emit_cost_q7,
            default_residual.floor_q7,
        );
        let locality_sig_hint = sp
            .sig_hint
            .unwrap_or_else(|| derive_deterministic_sig_hint(sp));

        spaces.push(SpaceBlueprint {
            name: sp.name.clone(),
            parents,
            required_parent_mask,
            role_flags,
            temporal_kind,
            is_local_only: sp.is_confined_effective(),
            locality_sig_hint,
            space_tag: 0,
            topology: compiled_topos[idx],
            bound_specs: default_bounds,
            residual,
            page_locator: PageLocator {
                blueprint_rel: blueprint_rel.to_string(),
                state_rel: sp.state_path.clone(),
            },
            executor_slot: None,
            absence_mode,
            root_domain: sp.domain.map(RootDomain::from),
        });
    }

    Ok(GraphBlueprint {
        spaces,
        cross_links,
    })
}

/// Parses, validates, compiles, and statically audits a raw `.lmnk 1.0` source string into a
/// [`SpecDocument`], [`GraphBlueprint`], and proof-carrying [`AuditedBlueprint`].
///
/// # Errors
/// Returns [`SpecCompileError`] if parsing, `.lmnk 1.0` specification validation, compilation, or
/// static [`audit_blueprint`] taint/DAG auditing fails.
pub fn compile_lmnk_source_to_audited_blueprint(
    src: &str,
    blueprint_rel: &str,
    default_bounds: [PhysicalBoundSpec; RUNTIME_BOUND_AXES],
    default_residual: ResidualPolicy,
) -> Result<(SpecDocument, GraphBlueprint, AuditedBlueprint), SpecCompileError> {
    let doc = parse_and_validate_lmnk(src)?;
    let blueprint =
        compile_spec_to_blueprint(&doc, blueprint_rel, default_bounds, default_residual)?;
    let audited = audit_blueprint(&blueprint)?;
    Ok((doc, blueprint, audited))
}

fn compile_space_topology(
    sp: &SpaceDecl,
) -> Result<(SpaceTopology, BTreeMap<String, u8>), SpecCompileError> {
    let mut topo = SpaceTopology::empty();
    if sp.bypass {
        topo.flags |= TOPOLOGY_FLAG_ALLOW_BYPASS;
    }
    if sp.temporal == SpecTemporalKind::Timeless {
        topo.flags |= TOPOLOGY_FLAG_TIMELESS;
    }

    let mut space_tags = 0u8;
    for t in &sp.tags {
        space_tags |= t.bit();
    }
    let mut space_restrict = 0u8;
    for r in &sp.restricts {
        space_restrict |= r.bit();
    }
    // `zone = confined` expands strictly to `POLICY_TAG_LOCAL_ONLY` +
    // `RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS` without auto-stamping `POLICY_TAG_SECRET`.
    if sp.is_confined_effective() {
        space_tags |= POLICY_TAG_LOCAL_ONLY;
        space_restrict |= RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
    }

    let mut port_name_map: BTreeMap<String, u8> = BTreeMap::new();

    if sp.ports.is_empty() {
        // Pure self-contained Default-Deny topology synthesis (independent of attached children so
        // `detach_local()` never alters parent `SpaceTopology` or `public_base_crc32()`):
        // - Slot 0 is strictly an internal anchor (strips `POLICY_TAG_EGRESS_SINK` so omitted-lane
        //   Default-Deny always has a non-egress internal anchor).
        // - Slots 1..MAX_PORTS are clean subspace slots carrying the space's tags/restrictions.
        topo.port_count = MAX_PORTS as u8;
        let anchor_tags = POLICY_TAG_PINNED_GUARD | (space_tags & !POLICY_TAG_EGRESS_SINK);
        topo.ports[0] = PortSpec::new(
            PolicyTag::new(anchor_tags),
            RESTRICT_PINNED | space_restrict,
            PORT_ROLE_ANCHOR,
        );
        for port in topo.ports.iter_mut().take(MAX_PORTS).skip(1) {
            *port = PortSpec::new(
                PolicyTag::new(space_tags),
                space_restrict,
                PORT_ROLE_SUBSPACE,
            );
        }
    } else {
        if sp.ports.len() > MAX_PORTS {
            return Err(SpecCompileError::TopologyLimit {
                space: sp.name.clone(),
                detail: format!(
                    "port count {} exceeds MAX_PORTS ({MAX_PORTS})",
                    sp.ports.len()
                ),
            });
        }
        let mut occupied = [false; MAX_PORTS];
        let mut resolved_slots: Vec<u8> = Vec::with_capacity(sp.ports.len());

        // First mark explicitly pinned slots.
        for p in &sp.ports {
            if let Some(s) = p.slot {
                let s_idx = s as usize;
                if s_idx >= MAX_PORTS || occupied[s_idx] {
                    return Err(SpecCompileError::TopologyLimit {
                        space: sp.name.clone(),
                        detail: format!("port '{}' slot {s} is out of range or duplicated", p.name),
                    });
                }
                occupied[s_idx] = true;
            }
        }

        // Assign sequential free slots for ports without an explicit slot index.
        let mut max_slot: u8 = 0;
        for p in &sp.ports {
            let slot = if let Some(s) = p.slot {
                s
            } else {
                let free = occupied.iter().position(|&used| !used).ok_or_else(|| {
                    SpecCompileError::TopologyLimit {
                        space: sp.name.clone(),
                        detail: format!("no free port slot left for '{}'", p.name),
                    }
                })?;
                occupied[free] = true;
                free as u8
            };
            max_slot = max_slot.max(slot);
            resolved_slots.push(slot);
            port_name_map.insert(p.name.clone(), slot);
        }

        topo.port_count = max_slot + 1;
        for slot in 0..topo.port_count {
            if !occupied[slot as usize] {
                topo.ports[slot as usize] = PortSpec::new(
                    PolicyTag::new(space_tags),
                    space_restrict,
                    PORT_ROLE_SUBSPACE,
                );
            }
        }

        for (p, slot) in sp.ports.iter().zip(resolved_slots) {
            let mut p_roles = 0u8;
            for r in &p.roles {
                p_roles |= r.bit();
            }
            if p_roles == 0 {
                p_roles = if slot == 0 {
                    PORT_ROLE_ANCHOR
                } else {
                    PORT_ROLE_SUBSPACE
                };
            }
            let mut p_tags = space_tags;
            for t in &p.tags {
                p_tags |= t.bit();
            }
            let mut p_res = space_restrict;
            for r in &p.restricts {
                p_res |= r.bit();
            }
            topo.ports[slot as usize] = PortSpec::new(PolicyTag::new(p_tags), p_res, p_roles);
        }
    }

    topo.recompute_masks();

    if sp.lanes.is_empty() {
        // Strict Default-Deny lane synthesis: exclude every `egress_sink` port and never set
        // `LANE_FLAG_EGRESS_PATH`. External egress requires an explicit `lane` opt-in.
        let mut safe_port_mask = 0u16;
        for (slot, port) in topo.ports.iter().enumerate().take(topo.port_count as usize) {
            if !port.policy_tag.has_any(POLICY_TAG_EGRESS_SINK) {
                safe_port_mask |= 1u16 << slot;
            }
        }
        if safe_port_mask == 0 {
            return Err(SpecCompileError::TopologyLimit {
                space: sp.name.clone(),
                detail: "all declared ports carry `egress_sink`; declare an explicit egress lane"
                    .to_string(),
            });
        }
        let req_mask = 1u16 << safe_port_mask.trailing_zeros();
        let lane_flags = if sp.bypass { LANE_FLAG_BYPASS_OK } else { 0 };
        topo.lane_count = 1;
        topo.lanes[0] = LaneSpec::new(
            safe_port_mask,
            req_mask,
            DEFAULT_LANE_COST_BUDGET,
            lane_flags,
        );
    } else {
        if sp.lanes.len() > MAX_LANES {
            return Err(SpecCompileError::TopologyLimit {
                space: sp.name.clone(),
                detail: format!(
                    "lane count {} exceeds MAX_LANES ({MAX_LANES})",
                    sp.lanes.len()
                ),
            });
        }
        topo.lane_count = sp.lanes.len() as u8;
        for (i, lane) in sp.lanes.iter().enumerate() {
            let mut port_mask = 0u16;
            for pname in &lane.ports {
                let &slot =
                    port_name_map
                        .get(pname)
                        .ok_or_else(|| SpecCompileError::TopologyLimit {
                            space: sp.name.clone(),
                            detail: format!(
                                "lane '{}' references unknown port '{pname}'",
                                lane.name
                            ),
                        })?;
                port_mask |= 1u16 << slot;
            }
            let mut req_mask = 0u16;
            for rname in &lane.required {
                let &slot =
                    port_name_map
                        .get(rname)
                        .ok_or_else(|| SpecCompileError::TopologyLimit {
                            space: sp.name.clone(),
                            detail: format!(
                                "lane '{}' required references unknown port '{rname}'",
                                lane.name
                            ),
                        })?;
                req_mask |= 1u16 << slot;
            }
            let mut flags = 0u8;
            if lane.bypass_ok {
                flags |= LANE_FLAG_BYPASS_OK;
            }
            if lane.egress_path {
                flags |= LANE_FLAG_EGRESS_PATH;
            }
            topo.lanes[i] = LaneSpec::new(port_mask, req_mask, DEFAULT_LANE_COST_BUDGET, flags);
        }
    }

    // Always arm the canonical tainted-egress triad across every compiled space.
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

    Ok((topo, port_name_map))
}

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_liminal::POLICY_TAG_SECRET;

    #[test]
    fn auto_parent_port_skips_explicit_slot_and_named_sibling_bindings() {
        let src = r#"
lmnk 1.0
space hub {
    role = anchor
    port p_anchor {
        slot = 0
        role = anchor
    }
    port p_first {
        slot = 1
        role = subspace
    }
    port p_named {
        slot = 2
        role = subspace
    }
    port p_auto {
        slot = 3
        role = subspace
    }
    port p_auto2 {
        slot = 4
        role = subspace
    }

    space auto_child_a {
        role = subspace
    }
}

space explicit_slot_1 {
    parents = hub:1
    role = subspace
}

space explicit_named_2 {
    parents = hub:p_named
    role = subspace
}

space auto_child_b {
    parents = hub
    role = subspace
}
"#;
        let (_doc, bp, audited) = compile_lmnk_source_to_audited_blueprint(
            src,
            "test.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .expect("compile must avoid collisions with explicit sibling bindings");
        assert!(!audited.is_empty());
        assert_eq!(audited.len(), 5);
        assert_eq!(bp.spaces[1].name, "auto_child_a");
        assert_eq!(bp.spaces[1].parents[0].port, 3);
        assert_eq!(bp.spaces[2].name, "explicit_slot_1");
        assert_eq!(bp.spaces[2].parents[0].port, 1);
        assert_eq!(bp.spaces[3].name, "explicit_named_2");
        assert_eq!(bp.spaces[3].parents[0].port, 2);
        assert_eq!(bp.spaces[4].name, "auto_child_b");
        assert_eq!(bp.spaces[4].parents[0].port, 4);
    }

    #[test]
    fn confined_before_public_omitted_ports_preserves_detach_local_crc32_and_parent_ports() {
        let confined_first = r#"
lmnk 1.0
space shared_rules {
    temporal = timeless
}
space hub {
    observes = shared_rules
    space confined_alpha {
        zone = confined
        state = "state/alpha.lmnkl"
    }
    space public_work {
        mode = residual
        bypass = false
        cadence = 10m
    }
    space confined_beta {
        zone = confined
        state = "state/beta.lmnkl"
    }
    space public_peer {}
}
"#;
        let public_only_reordered = r#"
lmnk 1.0
space shared_rules {
    temporal = timeless
}
space hub {
    observes = shared_rules
    space public_work {
        mode = residual
        bypass = false
        cadence = 10m
    }
    space public_peer {}
}
"#;
        let (full_doc, full_bp, full_audited) = compile_lmnk_source_to_audited_blueprint(
            confined_first,
            "source.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .expect("confined-first omitted-port spec must compile cleanly");

        let detached_doc = full_doc.detach_local();
        let detached_bp = compile_spec_to_blueprint(
            &detached_doc,
            "source.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .expect("detached blueprint");
        let detached_audited = audit_blueprint(&detached_bp).expect("detached audit");

        let (_po_doc, po_bp, po_audited) = compile_lmnk_source_to_audited_blueprint(
            public_only_reordered,
            "source.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .expect("public-only blueprint");

        // Stage 1: `public_base_crc32()` is bit-for-bit identical across full, detached, and
        // clean public-only declarations regardless of confined child presence or position.
        assert_eq!(
            full_audited.public_base_crc32(),
            detached_audited.public_base_crc32()
        );
        assert_eq!(
            detached_audited.public_base_crc32(),
            po_audited.public_base_crc32()
        );

        // Stage 2: public children keep identical `parent_port`, `topology`, and `sig_hint`
        // during local execution (with confined siblings) and after `detach_local()`.
        let full_work = full_bp
            .spaces
            .iter()
            .find(|s| s.name == "public_work")
            .unwrap();
        let det_work = detached_bp
            .spaces
            .iter()
            .find(|s| s.name == "public_work")
            .unwrap();
        assert_eq!(full_work.parents, det_work.parents);
        assert_eq!(full_work.parents[0].port, 1);
        assert_eq!(full_work.topology, det_work.topology);
        assert_eq!(full_work.locality_sig_hint, det_work.locality_sig_hint);
        assert_eq!(full_work.residual.mode, KernelMode::Residual);
        assert_eq!(full_work.topology.flags & TOPOLOGY_FLAG_ALLOW_BYPASS, 0);

        let full_peer = full_bp
            .spaces
            .iter()
            .find(|s| s.name == "public_peer")
            .unwrap();
        let det_peer = detached_bp
            .spaces
            .iter()
            .find(|s| s.name == "public_peer")
            .unwrap();
        assert_eq!(full_peer.parents, det_peer.parents);
        assert_eq!(full_peer.parents[0].port, 2);
        assert_eq!(po_bp.spaces[2].parents[0].port, 1);
        assert_eq!(po_bp.spaces[3].parents[0].port, 2);

        // Confined space expands strictly to `local_only | no_egress`, NEVER auto-stamping SECRET.
        let alpha = full_bp
            .spaces
            .iter()
            .find(|s| s.name == "confined_alpha")
            .unwrap();
        assert!(alpha.is_local_only);
        assert!(
            alpha.topology.ports[0]
                .policy_tag
                .has_any(POLICY_TAG_LOCAL_ONLY)
        );
        assert!(
            !alpha.topology.ports[0]
                .policy_tag
                .has_any(POLICY_TAG_SECRET)
        );
        assert_eq!(
            alpha.topology.ports[0].restrict_mask & (RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS),
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS
        );
    }

    #[test]
    fn omitted_lane_excludes_egress_sink_and_blocks_indirect_egress_hazard() {
        // Parent declares an explicit `egress_sink` port and a confined child, omitting `lane`.
        // Default-Deny auto-lane MUST exclude `egress_sink`, so audit passes without
        // `IndirectEgressHazard` and external egress remains unreachable.
        let src_explicit_ports = r#"
lmnk 1.0
space hub {
    port p_anchor { slot = 0 role = anchor tags = pinned_guard restrict = pinned }
    port p_egress { slot = 1 role = subspace tags = egress_sink }
    port p_sub { slot = 2 role = subspace }
}

space confined_child {
    parents = hub:p_sub
    zone = confined
}
"#;
        let (_doc, bp, audited) = compile_lmnk_source_to_audited_blueprint(
            src_explicit_ports,
            "egress_default_deny.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .expect("omitted lane must exclude egress_sink and pass without IndirectEgressHazard");
        assert_eq!(audited.len(), 2);
        let hub_topo = &bp.spaces[0].topology;
        assert_eq!(hub_topo.lane_count, 1);
        assert_eq!(hub_topo.lanes[0].lane_flags & LANE_FLAG_EGRESS_PATH, 0);
        assert_eq!(hub_topo.lanes[0].port_mask & (1u16 << 1), 0);
        assert_ne!(hub_topo.lanes[0].port_mask & (1u16 << 0), 0);
        assert_ne!(hub_topo.lanes[0].port_mask & (1u16 << 2), 0);

        // Space-level `tags = egress_sink` with omitted ports + omitted lanes also keeps internal
        // anchor slot 0 egress-free and blocks egress on the auto-lane.
        let src_space_egress = r#"
lmnk 1.0
space gateway_parent {
    tags = egress_sink
    space confined_child {
        zone = confined
    }
}
"#;
        let (_doc2, bp2, _aud2) = compile_lmnk_source_to_audited_blueprint(
            src_space_egress,
            "space_egress.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .expect("space-level egress_sink with omitted ports/lanes must stay Default-Deny");
        let gw_topo = &bp2.spaces[0].topology;
        assert_eq!(gw_topo.lanes[0].port_mask, 1u16);
        assert_eq!(gw_topo.lanes[0].lane_flags & LANE_FLAG_EGRESS_PATH, 0);

        // If every explicit port carries `egress_sink` and `lane` is omitted, fail closed.
        let all_egress_explicit = r#"
lmnk 1.0
space all_egress {
    port p0 { slot = 0 role = anchor tags = egress_sink }
}
"#;
        assert!(matches!(
            compile_lmnk_source_to_audited_blueprint(
                all_egress_explicit,
                "all_egress.lmnk",
                default_runtime_bounds(),
                default_runtime_residual(),
            ),
            Err(SpecCompileError::TopologyLimit { .. })
        ));
    }

    #[test]
    fn multi_parent_diamond_with_mixed_zone_confined_preserves_detach_local_crc32() {
        let mixed_diamond = r#"
lmnk 1.0
space root_state {
    domain = state
    cadence = 10m
}
space confined_local_parent {
    zone = confined
    state = "local/conf_parent.lmnkl"
}
space branch_left {
    parents = root_state
}
space branch_right {
    parents = root_state
}
space confined_early_merge {
    parents = branch_left | confined_local_parent
    required_parents = confined_local_parent
    zone = confined
    state = "local/early_merge.lmnkl"
    parent_decay_epochs = 4
}
space public_diamond_join {
    parents = branch_right | branch_left
    required_parents = branch_right
    parent_decay_epochs = 4
}
"#;
        let (full_doc, full_bp, full_audited) = compile_lmnk_source_to_audited_blueprint(
            mixed_diamond,
            "diamond.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .expect("mixed-zone multi-parent diamond must compile and audit");

        let join_sp = full_bp
            .spaces
            .iter()
            .find(|s| s.name == "public_diamond_join")
            .unwrap();
        assert_eq!(join_sp.parents.len(), 2);
        // Preserves exact `branch_right | branch_left` ordering and bit 0 required mask.
        assert_eq!(
            full_bp.spaces[join_sp.parents[0].parent].name,
            "branch_right"
        );
        assert_eq!(
            full_bp.spaces[join_sp.parents[1].parent].name,
            "branch_left"
        );
        assert_eq!(join_sp.required_parent_mask, 0b01);

        // Two-stage detach_local(): `public_base_crc32()` and portable bindings stay bit-exact.
        let detached = full_doc.detach_local();
        let det_bp = compile_spec_to_blueprint(
            &detached,
            "diamond.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .expect("detached diamond blueprint");
        let det_audited = audit_blueprint(&det_bp).expect("detached diamond audit");
        assert_eq!(
            full_audited.public_base_crc32(),
            det_audited.public_base_crc32()
        );
        let det_join = det_bp
            .spaces
            .iter()
            .find(|s| s.name == "public_diamond_join")
            .unwrap();
        assert_eq!(det_join.parents.len(), 2);
        assert_eq!(det_join.parents[0].port, join_sp.parents[0].port);
        assert_eq!(det_join.parents[1].port, join_sp.parents[1].port);
        assert_eq!(det_join.required_parent_mask, 0b01);

        // `audit_blueprint` rejects invalid required_parent_mask and heterogeneous domain omission.
        let mut bad_mask_bp = det_bp.clone();
        bad_mask_bp.spaces[3].required_parent_mask = 0b0100; // bit 2 out of range for 2 parents
        assert!(matches!(
            audit_blueprint(&bad_mask_bp),
            Err(GraphError::InvalidRequiredParentMask { .. })
        ));

        let mut ambig_bp = det_bp.clone();
        ambig_bp.spaces[1].root_domain = Some(RootDomain::State);
        ambig_bp.spaces[2].root_domain = Some(RootDomain::Contact);
        ambig_bp.spaces[3].root_domain = None;
        assert!(matches!(
            audit_blueprint(&ambig_bp),
            Err(GraphError::AmbiguousInheritedDomain { .. })
        ));
    }

    #[test]
    fn spec_compile_failure_covers_all_four_structured_variants() {
        let spec_err = compile_lmnk_source_to_audited_blueprint(
            "not valid lmnk",
            "bad.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .unwrap_err();
        let spec_fail = SpecCompileFailure::from(&spec_err);
        assert!(matches!(spec_fail, SpecCompileFailure::Spec { .. }));
        assert!(!spec_fail.to_string().is_empty());

        let port_err = compile_lmnk_source_to_audited_blueprint(
            "lmnk 1.0\nspace root {\n    port p0 { slot = 0 }\n    port p1 { slot = 1 }\n}\n\
             space secret {\n    zone = confined\n    parents = root:1\n}\n\
             space pub_child { parents = root }\n",
            "bad_port.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .unwrap_err();
        assert_eq!(
            SpecCompileFailure::from(port_err),
            SpecCompileFailure::InvalidParentPortBinding
        );

        let limit_err = compile_lmnk_source_to_audited_blueprint(
            "lmnk 1.0\nspace root {\n    port p0 { slot = 0 role = subspace tags = egress_sink }\n}\n",
            "egress_only.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .unwrap_err();
        assert_eq!(
            SpecCompileFailure::from(limit_err),
            SpecCompileFailure::TopologyLimit
        );

        let graph_err = compile_lmnk_source_to_audited_blueprint(
            "lmnk 1.0\nspace root { port p0 { slot = 0 } }\n\
             space a { parents = root:0 }\nspace b { parents = root:0 }\n",
            "dup_port.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .unwrap_err();
        assert!(matches!(
            SpecCompileFailure::from(graph_err),
            SpecCompileFailure::Graph(GraphError::InvalidParentPort { .. })
        ));
    }

    #[test]
    fn spec_compile_error_covers_all_four_variants_directly() {
        let bad_spec_err = compile_lmnk_source_to_audited_blueprint(
            "lmnk 1.0\nspace bad { role = anchor",
            "bad.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .expect_err("syntax error maps to SpecCompileError::Spec");
        assert!(matches!(bad_spec_err, SpecCompileError::Spec(_)));

        let bad_res = ResidualPolicy::new(KernelMode::Strict, 0, 8, 0);
        let graph_err = compile_lmnk_source_to_audited_blueprint(
            "lmnk 1.0\nspace root { role = anchor }\n",
            "bad_pol.lmnk",
            default_runtime_bounds(),
            bad_res,
        )
        .expect_err("invalid residual policy maps to SpecCompileError::Graph");
        assert!(matches!(graph_err, SpecCompileError::Graph(_)));

        let mut bad_parent_doc = parse_and_validate_lmnk(
            "lmnk 1.0\nspace root {\n    role = anchor\n    port p0 { slot = 0 role = anchor }\n}\n\
             space child { parents = root:p0 role = subspace }\n",
        )
        .expect("parse parent doc");
        bad_parent_doc.spaces[1].parents = vec![liminika_spec::ParentDecl {
            space: "ghost_parent".to_string(),
            port: None,
        }];
        let pp_err = compile_spec_to_blueprint(
            &bad_parent_doc,
            "pp.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .expect_err("unknown parent maps to SpecCompileError::InvalidParentPortBinding");
        assert!(matches!(
            pp_err,
            SpecCompileError::InvalidParentPortBinding { .. }
        ));

        let mut full_ports_src = String::from("lmnk 1.0\nspace root {\n    role = anchor\n");
        for i in 0..16 {
            full_ports_src.push_str(&format!("    port p{i} {{ slot = {i} role = temporal }}\n"));
        }
        full_ports_src.push_str("}\n");
        let mut full_doc = parse_and_validate_lmnk(&full_ports_src).expect("parse 16-port doc");
        let extra_port = full_doc.spaces[0].ports[0].clone();
        full_doc.spaces[0].ports.push(extra_port);
        let lim_err = compile_spec_to_blueprint(
            &full_doc,
            "limit.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .expect_err("17 ports must trigger SpecCompileError::TopologyLimit");
        assert!(matches!(lim_err, SpecCompileError::TopologyLimit { .. }));
    }

    #[test]
    fn lmnk_metamorphic_canonical_and_local_order_invariance() {
        use liminika_spec::SpecErrorKind;

        struct SplitMix(u64);
        impl SplitMix {
            fn next_u32(&mut self) -> u32 {
                self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                ((z ^ (z >> 31)) >> 32) as u32
            }
        }

        let mut rng = SplitMix(0x14_CAFE_BABE_0001);
        for seed_idx in 0..48usize {
            let local_count = ((rng.next_u32() % 3) + 2) as usize;
            let mut local_blocks: Vec<String> = Vec::with_capacity(local_count);
            for i in 0..local_count {
                let slot = 3 + i;
                let sig = 0x4000_0000u32 ^ rng.next_u32();
                local_blocks.push(format!(
                    "space local_child_{i} {{\n\
                     \x20   parents = root_{seed_idx}:{slot}\n\
                     \x20   zone = confined\n\
                     \x20   role = subspace | temporal\n\
                     \x20   state = \"state/local_{seed_idx}_{i}.lmnkl\"\n\
                     \x20   sig_hint = 0x{sig:08X}\n\
                     }}\n"
                ));
            }

            let build_doc = |blocks: &[String]| -> String {
                let mut s = format!(
                    "lmnk 1.0\n\
                     space root_{seed_idx} {{\n\
                     \x20   role = anchor\n\
                     \x20   sig_hint = 0x10203040\n\
                     \x20   port p_anchor {{ slot = 0 role = anchor tags = pinned_guard restrict = pinned }}\n\
                     \x20   port p_pub {{ slot = 1 role = subspace }}\n\
                     \x20   port p_sub2 {{ slot = 2 role = subspace }}\n"
                );
                for i in 0..blocks.len() {
                    let slot = 3 + i;
                    s.push_str(&format!(
                        "    port p_loc_{i} {{ slot = {slot} role = subspace }}\n"
                    ));
                }
                s.push_str(&format!(
                    "    lane main_lane {{ ports = p_anchor | p_pub required = p_anchor bypass_ok = true }}\n\
                     }}\n\
                     space portable_child {{\n\
                     \x20   parents = root_{seed_idx}:p_pub\n\
                     \x20   role = subspace\n\
                     \x20   sig_hint = 0x20304050\n\
                     }}\n"
                ));
                for blk in blocks {
                    s.push_str(blk);
                }
                s
            };

            let src_a = build_doc(&local_blocks);
            let doc_a = parse_and_validate_lmnk(&src_a).expect("parse original .lmnk");
            let canon_a = doc_a.render_canonical();
            let reparsed_a = parse_and_validate_lmnk(&canon_a).expect("reparse canonical");
            assert_eq!(reparsed_a.render_canonical(), canon_a);

            let mut shuffled = local_blocks.clone();
            shuffled.reverse();
            if shuffled.len() > 2 {
                shuffled.swap(0, 1);
            }
            let src_b = build_doc(&shuffled);
            let doc_b = parse_and_validate_lmnk(&src_b).expect("parse shuffled .lmnk");

            let det_a = doc_a.detach_local();
            let det_b = doc_b.detach_local();
            assert_eq!(
                det_a.render_canonical(),
                det_b.render_canonical(),
                "seed={seed_idx}: detach_local canonical render must be invariant to local_only order"
            );

            let bp_a = compile_spec_to_blueprint(
                &doc_a,
                "a.lmnk",
                default_runtime_bounds(),
                default_runtime_residual(),
            )
            .expect("compile a");
            let bp_b = compile_spec_to_blueprint(
                &doc_b,
                "b.lmnk",
                default_runtime_bounds(),
                default_runtime_residual(),
            )
            .expect("compile b");
            let bp_det = compile_spec_to_blueprint(
                &det_a,
                "det.lmnk",
                default_runtime_bounds(),
                default_runtime_residual(),
            )
            .expect("compile detached");

            let crc_a = audit_blueprint(&bp_a).unwrap().public_base_crc32();
            let crc_b = audit_blueprint(&bp_b).unwrap().public_base_crc32();
            let crc_det = audit_blueprint(&bp_det).unwrap().public_base_crc32();
            assert_eq!(
                crc_a, crc_b,
                "seed={seed_idx}: public_base_crc32 changed under local shuffle"
            );
            assert_eq!(
                crc_a, crc_det,
                "seed={seed_idx}: public_base_crc32 changed after detach_local"
            );
        }

        let corrupted_cases = [
            ("", SpecErrorKind::UnsupportedVersion),
            ("lmnk 1.0\nspace broken {", SpecErrorKind::SyntaxError),
            (
                "lmnk 1.0\nspace root { role = anchor } trailing_junk",
                SpecErrorKind::SyntaxError,
            ),
            (
                "lmnk 1.0\nspace root { role = anchor sig_hint = 0xZZZZ }",
                SpecErrorKind::LexError,
            ),
        ];
        for (bad, expected_kind) in corrupted_cases {
            assert_eq!(
                parse_and_validate_lmnk(bad).unwrap_err().kind,
                expected_kind,
                "corrupted input: {bad:?}"
            );
        }
    }
}
