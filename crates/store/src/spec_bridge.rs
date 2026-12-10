// name: crates/store/src/spec_bridge.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-duplication bridge compiling a validated structure-only [`liminika_spec::SpecDocument`]
//! into an [`liminika_host::AtlasBlueprint`] and immutable [`liminika_host::TopologyAtlas`].
//!
//! All structural acyclicity, port-slot uniqueness, transitive taint propagation, and static
//! indirect egress hazard auditing remain owned solely by
//! [`liminika_host::TopologyAtlas::from_blueprint`].

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use liminika_host::{
    AbsenceClockMode, AtlasBlueprint, AtlasError, CrossBoundaryLinkBlueprint, EvaporationUnitSec,
    HOST_BOUND_AXES, PageLocator, SpaceBlueprint, TopologyAtlas,
};
use liminika_kernel::{
    KernelMode, LANE_FLAG_BYPASS_OK, LANE_FLAG_EGRESS_PATH, LANE_FLAG_SPECULATIVE, LaneSpec,
    MAX_LANES, PORT_ROLE_ANCHOR, PORT_ROLE_HYPOTHESIS, PORT_ROLE_SUBSPACE, PORT_ROLE_TIMELESS,
    PhysicalBoundSpec, PortSpec, ResonancePolicy, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS,
    TOPOLOGY_FLAG_ALLOW_ZOOM, TOPOLOGY_FLAG_TIMELESS,
};
use liminika_liminal::{
    MAX_PORTS, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, PolicyTag, RESTRICT_LOCAL_ONLY,
    RESTRICT_NO_EGRESS, RESTRICT_PINNED, TagClause, TemporalKind,
};
use liminika_spec::{
    ParentPortRef, SpaceDecl, SpecDocument, SpecError, SpecTemporalKind, parse_and_validate_lmnk,
};

/// Default lane capacity budget when compiling declarative `.lmnk` lanes without tuning parameters.
const DEFAULT_LANE_COST_BUDGET: u8 = 64;

/// Structured fail-closed error produced when compiling `.lmnk` into an [`AtlasBlueprint`] or
/// [`TopologyAtlas`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpecCompileError {
    /// Lexical, syntactic, or structural .lmnk specification validation error.
    Spec(SpecError),
    /// Downstream [`TopologyAtlas::from_blueprint`] DAG or static taint audit error.
    Atlas(AtlasError),
    /// Space referenced an invalid or unresolvable parent port binding.
    InvalidParentPortBinding {
        /// Space whose `parent_port` failed resolution.
        space: String,
        /// Human-readable diagnostic message.
        detail: String,
    },
    /// Space port/lane mapping exceeded `Lv.1` fixed limits (`MAX_PORTS` / `MAX_LANES`).
    TopologyLimit {
        /// Offending space name.
        space: String,
        /// Human-readable diagnostic message.
        detail: String,
    },
}

impl fmt::Display for SpecCompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spec(e) => write!(f, "spec error: {e}"),
            Self::Atlas(e) => write!(f, "atlas error: {e}"),
            Self::InvalidParentPortBinding { space, detail } => {
                write!(f, "space '{space}' parent_port binding error: {detail}")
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

impl From<AtlasError> for SpecCompileError {
    fn from(e: AtlasError) -> Self {
        Self::Atlas(e)
    }
}

/// Canonical domain-agnostic default physical bound specifications for host spaces.
#[must_use]
pub const fn default_host_bounds() -> [PhysicalBoundSpec; HOST_BOUND_AXES] {
    [
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
        PhysicalBoundSpec::new(22_000, 2_000, 2, 16, 40),
    ]
}

/// Canonical domain-agnostic default resonance policy (`Strict` mode, zero empirical floats).
#[must_use]
pub const fn default_host_resonance() -> ResonancePolicy {
    ResonancePolicy::new(KernelMode::Strict, 2, 8, 0)
}

/// Compiles a validated structure-only [`SpecDocument`] into an [`AtlasBlueprint`].
///
/// Each space's compiled [`SpaceTopology`] depends strictly on that space's own declaration
/// (never on attached child nodes), guaranteeing bit-for-bit [`TopologyAtlas::public_base_crc32`]
/// invariance when [`SpecDocument::detach_local`] strips `local_only` subtrees.
///
/// # Errors
/// Returns [`SpecCompileError`] if parent references, port slots, or lane bindings cannot be
/// mapped cleanly onto `Lv.1` fixed limits.
pub fn compile_spec_to_blueprint(
    doc: &SpecDocument,
    blueprint_rel: &str,
    default_bounds: [PhysicalBoundSpec; HOST_BOUND_AXES],
    default_resonance: ResonancePolicy,
) -> Result<AtlasBlueprint, SpecCompileError> {
    let mut name_to_idx: HashMap<&str, usize> = HashMap::with_capacity(doc.spaces.len());
    for (idx, sp) in doc.spaces.iter().enumerate() {
        name_to_idx.insert(sp.name.as_str(), idx);
    }

    // First pass: compile each space's own topology and record named port -> slot lookup tables.
    let mut compiled_topos: Vec<SpaceTopology> = Vec::with_capacity(doc.spaces.len());
    let mut port_name_maps: Vec<HashMap<String, u8>> = Vec::with_capacity(doc.spaces.len());
    for sp in &doc.spaces {
        let (topo, port_map) = compile_space_topology(sp)?;
        compiled_topos.push(topo);
        port_name_maps.push(port_map);
    }

    // Second pass: pre-mark explicitly bound parent_port slots and explicit port `observes` slots
    // per space so auto-assigned siblings and space-level `observes` never collide.
    // Second pass: reserve all explicitly bound ports on parents and cross-boundary observers.
    // Track portable-only reservations separately from all reservations so `detach_local()`
    // preserves every portable space's `parent_port` and space-level `observes` slot bit-for-bit
    // (`public_base_crc32()` invariance).
    let mut used_public_slots: Vec<[bool; MAX_PORTS]> = vec![[false; MAX_PORTS]; doc.spaces.len()];
    let mut used_all_slots: Vec<[bool; MAX_PORTS]> = vec![[false; MAX_PORTS]; doc.spaces.len()];
    let mut cross_links: Vec<CrossBoundaryLinkBlueprint> = Vec::new();
    for (idx, sp) in doc.spaces.iter().enumerate() {
        let observer_portable = !sp.is_local_only_effective();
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
                    if observer_portable && !doc.spaces[t_idx].is_local_only_effective() {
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
        if let Some(ref parent_name) = sp.parent {
            let &p_idx = name_to_idx.get(parent_name.as_str()).ok_or_else(|| {
                SpecCompileError::InvalidParentPortBinding {
                    space: sp.name.clone(),
                    detail: format!("unknown parent space '{parent_name}'"),
                }
            })?;
            let explicit_slot = match &sp.parent_port {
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
                if !sp.is_local_only_effective() {
                    used_public_slots[p_idx][slot as usize] = true;
                }
            }
        }
    }

    // Third pass: resolve parent indices and deterministic `parent_port` slot bindings.
    // Assign portable spaces first using strictly `used_public_slots` so `detach_local()` can
    // never shift any portable child's `parent_port` (rejecting explicit `local_only` slots that
    // collide with a lower portable auto-assigned slot).
    let mut resolved_parents: Vec<(Option<usize>, u8)> = vec![(None, 0u8); doc.spaces.len()];
    let mut next_public_auto_slot: Vec<u8> = vec![1u8; doc.spaces.len()];
    let mut next_local_auto_slot: Vec<u8> = vec![1u8; doc.spaces.len()];

    for pass_portable in [true, false] {
        for (idx, sp) in doc.spaces.iter().enumerate() {
            let is_portable = !sp.is_local_only_effective();
            if is_portable != pass_portable {
                continue;
            }
            let Some(ref parent_name) = sp.parent else {
                resolved_parents[idx] = (None, 0u8);
                continue;
            };
            let &p_idx = name_to_idx.get(parent_name.as_str()).ok_or_else(|| {
                SpecCompileError::InvalidParentPortBinding {
                    space: sp.name.clone(),
                    detail: format!("unknown parent space '{parent_name}'"),
                }
            })?;
            let slot = match &sp.parent_port {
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
                                "parent space '{parent_name}' has no free parent_port slot (max {MAX_PORTS})"
                            ),
                        });
                    }
                    if used_all_slots[p_idx][s as usize] {
                        return Err(SpecCompileError::InvalidParentPortBinding {
                            space: sp.name.clone(),
                            detail: format!(
                                "auto parent_port slot {s} on '{parent_name}' collides with a \
                                 local_only sibling (assign explicit parent_port to preserve \
                                 detach_local invariance)"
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
                                "parent space '{parent_name}' has no free parent_port slot (max {MAX_PORTS})"
                            ),
                        });
                    }
                    used_all_slots[p_idx][s as usize] = true;
                    next_local_auto_slot[p_idx] = s.saturating_add(1);
                    s
                }
            };
            resolved_parents[idx] = (Some(p_idx), slot);
        }
    }

    let mut spaces: Vec<SpaceBlueprint> = Vec::with_capacity(doc.spaces.len());
    for (idx, sp) in doc.spaces.iter().enumerate() {
        let (parent_idx, parent_port) = resolved_parents[idx];

        let mut role_flags = 0u8;
        for role in &sp.roles {
            role_flags |= role.bit();
        }
        if role_flags == 0 {
            role_flags = if sp.kind == SpecTemporalKind::Timeless {
                PORT_ROLE_TIMELESS
            } else if parent_idx.is_none() {
                PORT_ROLE_ANCHOR
            } else if sp.allow_zoom {
                PORT_ROLE_SUBSPACE
            } else {
                PORT_ROLE_HYPOTHESIS
            };
        }

        let temporal_kind = match sp.kind {
            SpecTemporalKind::Temporal => TemporalKind::Temporal,
            SpecTemporalKind::Timeless => TemporalKind::Timeless,
        };
        let absence_mode = if temporal_kind == TemporalKind::Timeless {
            None
        } else if let Some(epochs) = sp.parent_evap_epochs {
            Some(AbsenceClockMode::ParentTurns(epochs))
        } else {
            sp.evaporation_unit_sec
                .map(|sec| AbsenceClockMode::HostPhysicalSec(EvaporationUnitSec::new(sec)))
        };

        spaces.push(SpaceBlueprint {
            name: sp.name.clone(),
            parent: parent_idx,
            parent_port,
            role_flags,
            temporal_kind,
            is_local_only: sp.is_local_only_effective(),
            locality_sig_hint: sp.sig_hint,
            domain_tag: 0,
            topology: compiled_topos[idx],
            bound_specs: default_bounds,
            resonance: default_resonance,
            page_locator: PageLocator {
                blueprint_rel: blueprint_rel.to_string(),
                state_rel: sp.state_path.clone(),
            },
            executor_slot: None,
            absence_mode,
        });
    }

    // Fourth pass: bind space-level `observes` links preferentially to free PORT_ROLE_TIMELESS
    // ports, falling back to the next free port slot. Allocate portable observers first against
    // `used_public_slots` so `detach_local()` never shifts portable link `local_port`s.
    for pass_portable in [true, false] {
        for (idx, sp) in doc.spaces.iter().enumerate() {
            let observer_portable = !sp.is_local_only_effective();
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
                                 local_only child slot (bind `observes` to an explicit port)",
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

    Ok(AtlasBlueprint {
        spaces,
        cross_links,
    })
}

/// Parses, validates, compiles, and statically audits a raw `.lmnk` source string into a
/// [`SpecDocument`], [`AtlasBlueprint`], and immutable [`TopologyAtlas`].
///
/// # Errors
/// Returns [`SpecCompileError`] if parsing, .lmnk specification validation, compilation, or static `TopologyAtlas`
/// taint/DAG auditing fails.
pub fn compile_lmnk_source_to_atlas(
    src: &str,
    blueprint_rel: &str,
    default_bounds: [PhysicalBoundSpec; HOST_BOUND_AXES],
    default_resonance: ResonancePolicy,
) -> Result<(SpecDocument, AtlasBlueprint, Arc<TopologyAtlas>), SpecCompileError> {
    let doc = parse_and_validate_lmnk(src)?;
    let blueprint =
        compile_spec_to_blueprint(&doc, blueprint_rel, default_bounds, default_resonance)?;
    let atlas = TopologyAtlas::from_blueprint(&blueprint)?;
    Ok((doc, blueprint, atlas))
}

fn compile_space_topology(
    sp: &SpaceDecl,
) -> Result<(SpaceTopology, HashMap<String, u8>), SpecCompileError> {
    let mut topo = SpaceTopology::empty();
    if sp.allow_bypass {
        topo.flags |= TOPOLOGY_FLAG_ALLOW_BYPASS;
    }
    if sp.allow_zoom {
        topo.flags |= TOPOLOGY_FLAG_ALLOW_ZOOM;
    }
    if sp.kind == SpecTemporalKind::Timeless {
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
    if sp.is_local_only_effective() {
        space_tags |= POLICY_TAG_LOCAL_ONLY;
        space_restrict |= RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
    }

    let mut port_name_map: HashMap<String, u8> = HashMap::new();

    if sp.ports.is_empty() {
        // Pure self-contained topology synthesis (independent of attached children):
        // - `allow_zoom = true` -> 16-port canonical hub (slot 0 anchor, slots 1..16 subspace)
        // - `allow_zoom = false` -> 2 + `observes.len()` leaf (slot 0 anchor, slot 1 hypothesis,
        //   slots 2..`2 + observes.len()` timeless observation ports)
        let obs_slots = sp.observes.len();
        let count: u8 = if sp.allow_zoom {
            MAX_PORTS as u8
        } else {
            let need = 2usize.saturating_add(obs_slots);
            if need > MAX_PORTS {
                return Err(SpecCompileError::TopologyLimit {
                    space: sp.name.clone(),
                    detail: format!("synthesized ports ({need}) exceed MAX_PORTS ({MAX_PORTS})"),
                });
            }
            need as u8
        };
        topo.port_count = count;
        topo.ports[0] = PortSpec::new(
            PolicyTag::new(POLICY_TAG_PINNED_GUARD | space_tags),
            RESTRICT_PINNED | space_restrict,
            PORT_ROLE_ANCHOR,
        );
        if sp.allow_zoom {
            for port in topo.ports.iter_mut().take(count as usize).skip(1) {
                *port = PortSpec::new(
                    PolicyTag::new(space_tags),
                    space_restrict,
                    PORT_ROLE_SUBSPACE,
                );
            }
        } else {
            topo.ports[1] = PortSpec::new(
                PolicyTag::new(space_tags),
                space_restrict,
                PORT_ROLE_HYPOTHESIS,
            );
            for port in topo.ports.iter_mut().take(count as usize).skip(2) {
                *port = PortSpec::new(
                    PolicyTag::new(space_tags),
                    space_restrict,
                    PORT_ROLE_TIMELESS,
                );
            }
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
        // Fill any untouched intermediate slots with clean inactive subspace slots so
        // `0..port_count` stays valid and deterministic.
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
        topo.lane_count = 1;
        let lane_flags = if sp.allow_bypass {
            LANE_FLAG_BYPASS_OK
        } else {
            0
        };
        topo.lanes[0] = LaneSpec::new(
            topo.valid_port_mask,
            1u16,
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
            if lane.speculative {
                flags |= LANE_FLAG_SPECULATIVE;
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

    #[test]
    fn auto_parent_port_skips_explicit_slot_and_named_sibling_bindings() {
        let src = r#"
space hub {
    role = anchor
    allow_zoom = true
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

    space explicit_slot_1 {
        parent_port = 1
        role = subspace
    }

    space explicit_named_2 {
        parent_port = p_named
        role = subspace
    }

    space auto_child_b {
        role = subspace
    }
}
"#;
        let (_doc, bp, atlas) = compile_lmnk_source_to_atlas(
            src,
            "test.lmnk",
            default_host_bounds(),
            default_host_resonance(),
        )
        .expect("compile must avoid collisions with explicit sibling bindings");
        assert_eq!(atlas.len(), 5);
        assert_eq!(bp.spaces[1].name, "auto_child_a");
        assert_eq!(bp.spaces[1].parent_port, 3);
        assert_eq!(bp.spaces[2].name, "explicit_slot_1");
        assert_eq!(bp.spaces[2].parent_port, 1);
        assert_eq!(bp.spaces[3].name, "explicit_named_2");
        assert_eq!(bp.spaces[3].parent_port, 2);
        assert_eq!(bp.spaces[4].name, "auto_child_b");
        assert_eq!(bp.spaces[4].parent_port, 4);
    }
}
