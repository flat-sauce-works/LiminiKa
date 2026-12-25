// name: substrate/interpretation/spec/src/validate.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Structural semantic validation for parsed `.lmnk` documents (`0` dependencies, fail-closed).
//!
//! Enforces:
//! - Non-empty space list, unique resource/space/port/lane names, valid hex digest format (`64`
//!   ASCII hex chars for BLAKE3), valid port slot bounds (`0..16`), and valid lane port references.
//! - **Critical tree integrity invariant**: a portable (`zone = public`) space can NEVER be nested
//!   under a confined parent (`SpecErrorKind::PortableUnderLocalParent`), ensuring
//!   `--detach-local` never orphans portable subtrees or alters `public_base_crc32`.
//!
//! Full DAG acyclicity and transitive egress taint auditing are delegated without duplication to
//! `liminika_codec::audit_blueprint`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::ast::{
    LMNK_SPEC_MAX_PARENTS_PER_SPACE, ParentPortRef, Span, SpecDocument, SpecPolicyTag,
    SpecPortRole, SpecRestrict, SpecRootDomain, SpecTemporalKind,
};
use crate::parser::{
    LMNK_SPEC_MAX_LANES_PER_SPACE, LMNK_SPEC_MAX_PORTS_PER_SPACE, LMNK_SPEC_MAX_SPACES, SpecError,
    SpecErrorKind,
};

/// Non-fatal advisory diagnostic category emitted by [`lint_document`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecDiagnosticKind {
    /// An `egress_path = true` lane does not require any `egress_sink` port in `required`, which
    /// can trigger false egress confinement blocks if a `residual` or confined port is added later.
    EgressLaneMissingRequiredSink,
}

/// Non-fatal advisory `.lmnk` lint diagnostic with source span and English explanation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecDiagnostic {
    /// Diagnostic category.
    pub kind: SpecDiagnosticKind,
    /// Source line/column span.
    pub span: Span,
    /// Human-readable English advisory message.
    pub message: String,
}

impl fmt::Display for SpecDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {:?}: {}", self.span, self.kind, self.message)
    }
}

/// Runs non-breaking structural lints over a validated [`SpecDocument`].
///
/// Surfaces advisory warnings (such as `egress_path = true` lanes that omit an `egress_sink` port
/// from `required`) without rejecting existing blueprints.
#[must_use]
pub fn lint_document(doc: &SpecDocument) -> Vec<SpecDiagnostic> {
    let mut diagnostics = Vec::new();
    for sp in &doc.spaces {
        let egress_ports: BTreeSet<&str> = sp
            .ports
            .iter()
            .filter(|p| p.tags.contains(&SpecPolicyTag::EgressSink))
            .map(|p| p.name.as_str())
            .collect();
        for lane in &sp.lanes {
            if lane.egress_path
                && !lane
                    .required
                    .iter()
                    .any(|rp| egress_ports.contains(rp.as_str()))
            {
                diagnostics.push(SpecDiagnostic {
                    kind: SpecDiagnosticKind::EgressLaneMissingRequiredSink,
                    span: lane.span,
                    message: format!(
                        "lane `{}` in space `{}` sets `egress_path = true` without requiring an \
                         `egress_sink` port in `required`",
                        lane.name, sp.name
                    ),
                });
            }
        }
    }
    diagnostics
}

/// Validates structural, naming, digest, cadence, and confined-zone hierarchy invariants of `doc`.
///
/// # Errors
/// Returns [`SpecError`] fail-closed on any structural or semantic violation.
pub fn validate_document(doc: &SpecDocument) -> Result<(), SpecError> {
    if doc.spaces.is_empty() {
        return Err(SpecError::new(
            SpecErrorKind::InvalidStructure,
            Span { line: 1, col: 1 },
            ".lmnk document must declare at least one `space`",
        ));
    }
    if doc.spaces.len() > LMNK_SPEC_MAX_SPACES {
        return Err(SpecError::new(
            SpecErrorKind::LimitExceeded,
            Span { line: 1, col: 1 },
            format!("space count exceeds maximum {LMNK_SPEC_MAX_SPACES}"),
        ));
    }

    // 1. Validate top-level content-addressed immutable resources.
    let mut resource_names = BTreeSet::new();
    for res in &doc.resources {
        if !resource_names.insert(res.name.as_str()) {
            return Err(SpecError::new(
                SpecErrorKind::DuplicateName,
                res.span,
                format!("duplicate resource `{}`", res.name),
            ));
        }
        if res.path.is_empty() {
            return Err(SpecError::new(
                SpecErrorKind::InvalidStructure,
                res.span,
                format!("resource `{}` path must not be empty", res.name),
            ));
        }
        let hex = res.digest.hex();
        if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(SpecError::new(
                SpecErrorKind::InvalidDigest,
                res.span,
                format!(
                    "resource `{}` {} digest must be exactly 64 hex chars",
                    res.name,
                    res.digest.keyword()
                ),
            ));
        }
    }

    // 2. Index space names and validate per-space ports, lanes, and resource references.
    let mut space_index: BTreeMap<&str, usize> = BTreeMap::new();
    let mut port_names_by_space: Vec<BTreeMap<&str, u8>> = Vec::with_capacity(doc.spaces.len());
    let mut explicit_max_slot_by_space: Vec<Option<u8>> = Vec::with_capacity(doc.spaces.len());

    for (idx, sp) in doc.spaces.iter().enumerate() {
        if space_index.insert(sp.name.as_str(), idx).is_some() {
            return Err(SpecError::new(
                SpecErrorKind::DuplicateName,
                sp.span,
                format!("duplicate space `{}`", sp.name),
            ));
        }
        if sp.roles.contains(&SpecPortRole::Temporal) && sp.roles.contains(&SpecPortRole::Timeless)
        {
            return Err(SpecError::new(
                SpecErrorKind::InvalidStructure,
                sp.span,
                format!(
                    "space `{}` cannot declare both `temporal` and `timeless` roles",
                    sp.name
                ),
            ));
        }
        if sp.ports.len() > LMNK_SPEC_MAX_PORTS_PER_SPACE {
            return Err(SpecError::new(
                SpecErrorKind::LimitExceeded,
                sp.span,
                format!(
                    "space `{}` exceeds maximum {LMNK_SPEC_MAX_PORTS_PER_SPACE} ports",
                    sp.name
                ),
            ));
        }
        if sp.lanes.len() > LMNK_SPEC_MAX_LANES_PER_SPACE {
            return Err(SpecError::new(
                SpecErrorKind::LimitExceeded,
                sp.span,
                format!(
                    "space `{}` exceeds maximum {LMNK_SPEC_MAX_LANES_PER_SPACE} lanes",
                    sp.name
                ),
            ));
        }

        for u in &sp.uses {
            if !resource_names.contains(u.as_str()) {
                return Err(SpecError::new(
                    SpecErrorKind::UnknownReference,
                    sp.span,
                    format!("space `{}` references undeclared resource `{u}`", sp.name),
                ));
            }
        }

        let mut p_names: BTreeMap<&str, u8> = BTreeMap::new();
        let mut used_slots = BTreeSet::new();
        for (port_idx, p) in sp.ports.iter().enumerate() {
            if p.roles.contains(&SpecPortRole::Temporal)
                && p.roles.contains(&SpecPortRole::Timeless)
            {
                return Err(SpecError::new(
                    SpecErrorKind::InvalidStructure,
                    p.span,
                    format!(
                        "port `{}` in space `{}` cannot declare both `temporal` and `timeless` \
                         roles",
                        p.name, sp.name
                    ),
                ));
            }
            if p_names.insert(p.name.as_str(), port_idx as u8).is_some() {
                return Err(SpecError::new(
                    SpecErrorKind::DuplicateName,
                    p.span,
                    format!("duplicate port `{}` in space `{}`", p.name, sp.name),
                ));
            }
            if let Some(slot) = p.slot {
                if (slot as usize) >= LMNK_SPEC_MAX_PORTS_PER_SPACE {
                    return Err(SpecError::new(
                        SpecErrorKind::InvalidStructure,
                        p.span,
                        format!(
                            "port `{}` slot {slot} exceeds max {}",
                            p.name,
                            LMNK_SPEC_MAX_PORTS_PER_SPACE - 1
                        ),
                    ));
                }
                if !used_slots.insert(slot) {
                    return Err(SpecError::new(
                        SpecErrorKind::DuplicateName,
                        p.span,
                        format!("duplicate port slot {slot} in space `{}`", sp.name),
                    ));
                }
            }
        }
        let mut next_auto: u8 = 0;
        for p in &sp.ports {
            if p.slot.is_none() {
                while (next_auto as usize) < LMNK_SPEC_MAX_PORTS_PER_SPACE
                    && used_slots.contains(&next_auto)
                {
                    next_auto += 1;
                }
                if (next_auto as usize) >= LMNK_SPEC_MAX_PORTS_PER_SPACE {
                    return Err(SpecError::new(
                        SpecErrorKind::InvalidStructure,
                        p.span,
                        format!(
                            "port `{}` exceeds max {} slots in space `{}`",
                            p.name, LMNK_SPEC_MAX_PORTS_PER_SPACE, sp.name
                        ),
                    ));
                }
                used_slots.insert(next_auto);
                next_auto += 1;
            }
        }
        explicit_max_slot_by_space.push(used_slots.iter().next_back().copied());

        let mut lane_names = BTreeSet::new();
        let egress_port_names: BTreeSet<&str> = sp
            .ports
            .iter()
            .filter(|p| p.tags.contains(&SpecPolicyTag::EgressSink))
            .map(|p| p.name.as_str())
            .collect();
        let space_has_residual_or_confined_port = sp.ports.iter().any(|p| {
            p.roles.contains(&SpecPortRole::Residual)
                || p.tags.contains(&SpecPolicyTag::Secret)
                || p.restricts.contains(&SpecRestrict::NoEgress)
        });
        for lane in &sp.lanes {
            if !lane_names.insert(lane.name.as_str()) {
                return Err(SpecError::new(
                    SpecErrorKind::DuplicateName,
                    lane.span,
                    format!("duplicate lane `{}` in space `{}`", lane.name, sp.name),
                ));
            }
            if lane.ports.is_empty() {
                return Err(SpecError::new(
                    SpecErrorKind::InvalidStructure,
                    lane.span,
                    format!("lane `{}` must include at least one port", lane.name),
                ));
            }
            let mut lane_port_mask: u16 = 0;
            let mut lane_has_egress_sink = false;
            for lp in &lane.ports {
                let Some(&bit_idx) = p_names.get(lp.as_str()) else {
                    return Err(SpecError::new(
                        SpecErrorKind::UnknownReference,
                        lane.span,
                        format!(
                            "lane `{}` references undeclared port `{lp}` in space `{}`",
                            lane.name, sp.name
                        ),
                    ));
                };
                lane_port_mask |= 1u16 << bit_idx;
                if egress_port_names.contains(lp.as_str()) {
                    lane_has_egress_sink = true;
                }
            }
            let mut required_has_egress_sink = false;
            for rp in &lane.required {
                let in_lane = p_names
                    .get(rp.as_str())
                    .is_some_and(|&bit_idx| (lane_port_mask & (1u16 << bit_idx)) != 0);
                if !in_lane {
                    return Err(SpecError::new(
                        SpecErrorKind::InvalidStructure,
                        lane.span,
                        format!(
                            "lane `{}` required port `{rp}` is not in lane `ports`",
                            lane.name
                        ),
                    ));
                }
                if egress_port_names.contains(rp.as_str()) {
                    required_has_egress_sink = true;
                }
            }
            if lane.egress_path && !lane_has_egress_sink {
                return Err(SpecError::new(
                    SpecErrorKind::InvalidStructure,
                    lane.span,
                    format!(
                        "lane `{}` in space `{}` sets `egress_path = true` without including an \
                         `egress_sink` port in `ports`",
                        lane.name, sp.name
                    ),
                ));
            }
            if (lane.egress_path || lane_has_egress_sink)
                && space_has_residual_or_confined_port
                && !required_has_egress_sink
            {
                return Err(SpecError::new(
                    SpecErrorKind::InvalidStructure,
                    lane.span,
                    format!(
                        "egress lane `{}` in space `{}` coexists with a `residual` or confined \
                         port and must require an `egress_sink` port in `required`",
                        lane.name, sp.name
                    ),
                ));
            }
        }

        port_names_by_space.push(p_names);
    }

    // 3. Validate multi-parent DAG references (`0..=4`), per-parent optional `:port` bindings,
    //    `required_parents` subsets, and forbid portable spaces under any confined parent.
    let mut parent_indices: Vec<Vec<usize>> = vec![Vec::new(); doc.spaces.len()];
    for (idx, sp) in doc.spaces.iter().enumerate() {
        if sp.parents.len() > LMNK_SPEC_MAX_PARENTS_PER_SPACE {
            return Err(SpecError::new(
                SpecErrorKind::LimitExceeded,
                sp.span,
                format!(
                    "space `{}` declares {} parents (max {LMNK_SPEC_MAX_PARENTS_PER_SPACE})",
                    sp.name,
                    sp.parents.len()
                ),
            ));
        }
        let mut seen_parents: BTreeSet<&str> = BTreeSet::new();
        for parent_decl in &sp.parents {
            let parent_name = parent_decl.space.as_str();
            if parent_name == sp.name.as_str() {
                return Err(SpecError::new(
                    SpecErrorKind::InvalidStructure,
                    sp.span,
                    format!("space `{}` cannot declare itself as parent", sp.name),
                ));
            }
            if !seen_parents.insert(parent_name) {
                return Err(SpecError::new(
                    SpecErrorKind::DuplicateName,
                    sp.span,
                    format!(
                        "space `{}` declares duplicate parent `{parent_name}`",
                        sp.name
                    ),
                ));
            }
            let Some(&p_idx) = space_index.get(parent_name) else {
                return Err(SpecError::new(
                    SpecErrorKind::UnknownReference,
                    sp.span,
                    format!(
                        "space `{}` references undeclared parent `{parent_name}`",
                        sp.name
                    ),
                ));
            };
            parent_indices[idx].push(p_idx);
            let parent_sp = &doc.spaces[p_idx];
            if parent_sp.is_confined_effective() && !sp.is_confined_effective() {
                return Err(SpecError::new(
                    SpecErrorKind::PortableUnderLocalParent,
                    sp.span,
                    format!(
                        "portable space `{}` cannot reside under confined parent `{parent_name}`",
                        sp.name
                    ),
                ));
            }
            if let Some(ref pp) = parent_decl.port {
                match pp {
                    ParentPortRef::Named(pname) => {
                        if !port_names_by_space[p_idx].contains_key(pname.as_str()) {
                            return Err(SpecError::new(
                                SpecErrorKind::UnknownReference,
                                sp.span,
                                format!(
                                    "space `{}` references unknown parent port `{pname}` on `{parent_name}`",
                                    sp.name
                                ),
                            ));
                        }
                    }
                    ParentPortRef::Slot(slot) => {
                        if (*slot as usize) >= LMNK_SPEC_MAX_PORTS_PER_SPACE {
                            return Err(SpecError::new(
                                SpecErrorKind::InvalidStructure,
                                sp.span,
                                format!("parent port slot {slot} out of bounds"),
                            ));
                        }
                        if let Some(parent_max) = explicit_max_slot_by_space[p_idx]
                            && *slot > parent_max
                        {
                            return Err(SpecError::new(
                                SpecErrorKind::InvalidStructure,
                                sp.span,
                                format!(
                                    "space `{}` references parent port slot {slot} exceeding \
                                     declared max slot {parent_max} on `{parent_name}`",
                                    sp.name
                                ),
                            ));
                        }
                    }
                }
            }
        }

        let mut seen_req: BTreeSet<&str> = BTreeSet::new();
        for req_name in &sp.required_parents {
            if !seen_req.insert(req_name.as_str()) {
                return Err(SpecError::new(
                    SpecErrorKind::DuplicateName,
                    sp.span,
                    format!(
                        "space `{}` declares duplicate required_parent `{req_name}`",
                        sp.name
                    ),
                ));
            }
            if !space_index.contains_key(req_name.as_str()) {
                return Err(SpecError::new(
                    SpecErrorKind::UnknownReference,
                    sp.span,
                    format!(
                        "space `{}` required_parents references undeclared space `{req_name}`",
                        sp.name
                    ),
                ));
            }
            if !seen_parents.contains(req_name.as_str()) {
                return Err(SpecError::new(
                    SpecErrorKind::InvalidStructure,
                    sp.span,
                    format!(
                        "space `{}` required_parent `{req_name}` is not a declared direct parent",
                        sp.name
                    ),
                ));
            }
        }
    }

    // 4. Validate strict DAG acyclicity via 3-color DFS (0=unvisited, 1=visiting, 2=done),
    //    compute LayerDepth = max(parent_depths) + 1, resolve 4-root-domain inheritance
    //    (rejecting heterogeneous multi-parent inheritance when `domain` is omitted), and
    //    enforce Active-only-cites-Active, depth-bounded absence clocks, and `observes` links.
    let space_count = doc.spaces.len();
    let mut color: Vec<u8> = vec![0; space_count];
    let mut topo_parents_first: Vec<usize> = Vec::with_capacity(space_count);
    for start in 0..space_count {
        if color[start] != 0 {
            continue;
        }
        let mut stack: Vec<(usize, bool)> = vec![(start, false)];
        while let Some((u, exiting)) = stack.pop() {
            if exiting {
                color[u] = 2;
                topo_parents_first.push(u);
                continue;
            }
            if color[u] == 2 {
                continue;
            }
            if color[u] == 1 {
                return Err(SpecError::new(
                    SpecErrorKind::InvalidStructure,
                    doc.spaces[u].span,
                    format!(
                        "cyclic parent chain detected involving space `{}`",
                        doc.spaces[u].name
                    ),
                ));
            }
            color[u] = 1;
            stack.push((u, true));
            for &p_idx in parent_indices[u].iter().rev() {
                if color[p_idx] == 1 {
                    return Err(SpecError::new(
                        SpecErrorKind::InvalidStructure,
                        doc.spaces[u].span,
                        format!(
                            "cyclic parent chain detected involving space `{}`",
                            doc.spaces[u].name
                        ),
                    ));
                }
                if color[p_idx] == 0 {
                    stack.push((p_idx, false));
                }
            }
        }
    }

    let mut depths: Vec<usize> = vec![0; space_count];
    let mut resolved_domains: Vec<SpecRootDomain> = vec![SpecRootDomain::State; space_count];
    for &idx in &topo_parents_first {
        let sp = &doc.spaces[idx];
        let parents = &parent_indices[idx];
        if parents.is_empty() {
            depths[idx] = 0;
            resolved_domains[idx] = sp.domain.unwrap_or(SpecRootDomain::State);
        } else {
            let mut max_p_depth = 0usize;
            for &p_idx in parents {
                max_p_depth = max_p_depth.max(depths[p_idx]);
            }
            depths[idx] = max_p_depth + 1;
            if let Some(explicit) = sp.domain {
                resolved_domains[idx] = explicit;
            } else {
                let first_dom = resolved_domains[parents[0]];
                if let Some(&mismatch_p) = parents
                    .iter()
                    .skip(1)
                    .find(|&&p_idx| resolved_domains[p_idx] != first_dom)
                {
                    return Err(SpecError::new(
                        SpecErrorKind::AmbiguousInheritedDomain,
                        sp.span,
                        format!(
                            "multi-parent space `{}` merges heterogeneous parent domains \
                             (`{}` from `{}` and `{}` from `{}`); declare an explicit `domain = ...`",
                            sp.name,
                            first_dom.keyword(),
                            doc.spaces[parents[0]].name,
                            resolved_domains[mismatch_p].keyword(),
                            doc.spaces[mismatch_p].name,
                        ),
                    ));
                }
                resolved_domains[idx] = first_dom;
            }
        }
    }

    for (idx, sp) in doc.spaces.iter().enumerate() {
        for &p_idx in &parent_indices[idx] {
            if resolved_domains[idx].is_active() && resolved_domains[p_idx].is_passive() {
                return Err(SpecError::new(
                    SpecErrorKind::InvalidStructure,
                    sp.span,
                    format!(
                        "active space `{}` (domain `{}`) cannot reside under passive parent `{}` \
                         (domain `{}`)",
                        sp.name,
                        resolved_domains[idx].keyword(),
                        doc.spaces[p_idx].name,
                        resolved_domains[p_idx].keyword()
                    ),
                ));
            }
        }

        let depth = depths[idx];
        let has_cadence = sp.cadence_sec.is_some();
        let has_parent_decay = sp.parent_decay_epochs.is_some();

        if sp.temporal == SpecTemporalKind::Timeless && (has_cadence || has_parent_decay) {
            return Err(SpecError::new(
                SpecErrorKind::InvalidStructure,
                sp.span,
                format!(
                    "timeless space `{}` cannot declare `cadence` or `parent_decay_epochs`",
                    sp.name
                ),
            ));
        }
        if has_cadence && has_parent_decay {
            return Err(SpecError::new(
                SpecErrorKind::InvalidStructure,
                sp.span,
                format!(
                    "space `{}` cannot declare both `cadence` and `parent_decay_epochs`",
                    sp.name
                ),
            ));
        }
        if depth >= 2 && has_cadence {
            return Err(SpecError::new(
                SpecErrorKind::InvalidStructure,
                sp.span,
                format!(
                    "space `{}` at depth >= 2 cannot declare `cadence`; use `parent_decay_epochs`",
                    sp.name
                ),
            ));
        }

        let mut total_observes = 0usize;
        let mut seen_observes: BTreeSet<&str> = BTreeSet::new();
        for target_name in &sp.observes {
            if !seen_observes.insert(target_name.as_str()) {
                return Err(SpecError::new(
                    SpecErrorKind::DuplicateName,
                    sp.span,
                    format!(
                        "space `{}` declares duplicate `observes` target `{target_name}`",
                        sp.name
                    ),
                ));
            }
            validate_observe_target(
                doc,
                &space_index,
                &resolved_domains,
                idx,
                target_name,
                sp.span,
            )?;
            total_observes += 1;
        }
        for p in &sp.ports {
            if let Some(ref target_name) = p.observes {
                if !seen_observes.insert(target_name.as_str()) {
                    return Err(SpecError::new(
                        SpecErrorKind::DuplicateName,
                        p.span,
                        format!(
                            "space `{}` declares duplicate `observes` target `{target_name}`",
                            sp.name
                        ),
                    ));
                }
                validate_observe_target(
                    doc,
                    &space_index,
                    &resolved_domains,
                    idx,
                    target_name,
                    p.span,
                )?;
                total_observes += 1;
            }
        }
        if total_observes > LMNK_SPEC_MAX_PORTS_PER_SPACE {
            return Err(SpecError::new(
                SpecErrorKind::LimitExceeded,
                sp.span,
                format!(
                    "space `{}` declares {total_observes} `observes` links (max {LMNK_SPEC_MAX_PORTS_PER_SPACE})",
                    sp.name
                ),
            ));
        }
    }

    Ok(())
}

fn validate_observe_target(
    doc: &SpecDocument,
    space_index: &BTreeMap<&str, usize>,
    resolved_domains: &[SpecRootDomain],
    observer_idx: usize,
    target_name: &str,
    span: Span,
) -> Result<(), SpecError> {
    let observer = &doc.spaces[observer_idx];
    if target_name == observer.name {
        return Err(SpecError::new(
            SpecErrorKind::InvalidStructure,
            span,
            format!("space `{}` cannot observe itself", observer.name),
        ));
    }
    let Some(&t_idx) = space_index.get(target_name) else {
        return Err(SpecError::new(
            SpecErrorKind::UnknownReference,
            span,
            format!(
                "space `{}` observes undeclared space `{target_name}`",
                observer.name
            ),
        ));
    };
    let target = &doc.spaces[t_idx];
    if !observer.is_confined_effective() && target.is_confined_effective() {
        return Err(SpecError::new(
            SpecErrorKind::InvalidStructure,
            span,
            format!(
                "portable space `{}` cannot observe confined space `{target_name}`",
                observer.name
            ),
        ));
    }
    if resolved_domains[observer_idx].is_active() && resolved_domains[t_idx].is_passive() {
        return Err(SpecError::new(
            SpecErrorKind::InvalidStructure,
            span,
            format!(
                "active space `{}` (domain `{}`) cannot observe passive space `{target_name}` \
                 (domain `{}`)",
                observer.name,
                resolved_domains[observer_idx].keyword(),
                resolved_domains[t_idx].keyword()
            ),
        ));
    }
    Ok(())
}
