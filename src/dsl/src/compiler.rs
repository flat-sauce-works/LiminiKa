// name: src/dsl/src/compiler.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Semantic validation and compilation summary for parsed `.lmnk` DSL programs.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::ast::{
    Declaration, PersonaDecl, SessionDecl, SpaceDecl, SpaceKind, SpaceRestrict, TargetDecl,
};
use crate::parser::{
    LMNK_DSL_MAX_DECLARATIONS, LMNK_DSL_MAX_RULES_PER_PERSONA, LMNK_DSL_MAX_SPACES_PER_MAP,
};

fn validate_safe_dsl_path(path: &str, ctx: &str) -> Result<(), String> {
    if path.trim().is_empty() {
        return Err(format!("{ctx} has an empty path"));
    }
    if path.bytes().any(|b| b < 0x20 || b == 0x7F) {
        return Err(format!(
            "{ctx} contains forbidden NUL or control characters"
        ));
    }
    if path.split(['/', '\\']).any(|seg| seg == "..") {
        return Err(format!(
            "{ctx} '{path}' contains forbidden path traversal segment '..'"
        ));
    }
    Ok(())
}

fn validate_safe_space_source_path(path: &str, space_name: &str) -> Result<(), String> {
    if path.is_empty() || path.trim().is_empty() {
        return Err(format!(
            "space '{space_name}' source path must not be empty"
        ));
    }
    if path.starts_with('/') || path.ends_with('/') {
        return Err(format!(
            "space '{space_name}' source path '{path}' must be relative without leading/trailing '/'"
        ));
    }
    if path.contains('\\') {
        return Err(format!(
            "space '{space_name}' source path '{path}' must use POSIX '/' separators"
        ));
    }
    for ch in path.chars() {
        let cp = ch as u32;
        if cp < 0x20 || cp == 0x7F || ch.is_control() {
            return Err(format!(
                "space '{space_name}' source path contains forbidden control character U+{cp:04X}"
            ));
        }
        if matches!(ch, ':' | '<' | '>' | '"' | '|' | '?' | '*') {
            return Err(format!(
                "space '{space_name}' source path contains forbidden character '{ch}'"
            ));
        }
    }
    for seg in path.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(format!(
                "space '{space_name}' source path '{path}' contains invalid segment '{seg}'"
            ));
        }
    }
    Ok(())
}

/// Canonical flattened slot inside a compiled `.lmnk` composite space plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledSpaceSlot {
    /// Canonical 0-based slot index (`0..16`).
    pub slot_idx: u8,
    /// Human-readable declared space name.
    pub name: String,
    /// 1-based parent slot index (`0` = root, `1..=16` = parent slot `+ 1`).
    pub parent_idx_plus1: u8,
    /// Tree depth (`0` for root, `parent.depth + 1` for children).
    pub depth: u8,
    /// Deduplicated canonical [`SpaceKind`] capabilities.
    pub kinds: Vec<SpaceKind>,
    /// Deduplicated effective [`SpaceRestrict`] constraints after downward monotonic inheritance.
    pub effective_restricts: Vec<SpaceRestrict>,
    /// 1-based overlay base slot (`0` = none, `1..=public_count` = public immutable base `+ 1`).
    pub overlay_base_plus1: u8,
    /// Human-readable overlay base space name when `overlay_base_plus1 != 0`.
    pub overlay_target_name: Option<String>,
    /// Optional archive-relative source path reserved for container mounting.
    pub source_path: Option<String>,
    /// Quantized Q0.7 initial coupling weight (`0..=128`; `128 = 1.0`).
    pub initial_weight_q7: u8,
}

impl CompiledSpaceSlot {
    /// Returns `true` when this slot carries `SpaceRestrict::LocalOnly`.
    #[must_use]
    pub fn is_local(&self) -> bool {
        self.effective_restricts.contains(&SpaceRestrict::LocalOnly)
    }

    /// Returns the 0-based parent slot index, or `None` for the root slot.
    #[must_use]
    pub const fn parent_slot(&self) -> Option<u8> {
        if self.parent_idx_plus1 == 0 {
            None
        } else {
            Some(self.parent_idx_plus1 - 1)
        }
    }

    /// Returns the 0-based overlay base slot index, or `None` when unset.
    #[must_use]
    pub const fn overlay_base_slot(&self) -> Option<u8> {
        if self.overlay_base_plus1 == 0 {
            None
        } else {
            Some(self.overlay_base_plus1 - 1)
        }
    }
}

/// Flattened, deterministically normalized composite space plan acting as the single source of
/// truth for both Mermaid diagram generation and core `LiminalSpaceMap` lowering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledSpacePlan {
    /// Root space identifier (`slots[0].name`).
    pub root_name: String,
    /// Total active space slot count (`1..=16`).
    pub space_count: u8,
    /// Contiguous public prefix slot count (`0..=space_count`).
    pub public_count: u8,
    /// Flattened slots ordered with public prefix `0..public_count` and local suffix `public_count..space_count`.
    pub slots: Vec<CompiledSpaceSlot>,
}

impl CompiledSpacePlan {
    /// Returns a detached copy containing only the public prefix `0..public_count`.
    ///
    /// # Errors
    /// Returns an error if `public_count == 0`.
    pub fn detach_local_slots(&self) -> Result<Self, String> {
        if self.public_count == 0 {
            return Err(format!(
                "space '{}' has no public prefix slots to detach",
                self.root_name
            ));
        }
        let pub_len = usize::from(self.public_count);
        Ok(Self {
            root_name: self.root_name.clone(),
            space_count: self.public_count,
            public_count: self.public_count,
            slots: self.slots[..pub_len].to_vec(),
        })
    }
}

struct RawSpaceNode<'a> {
    name: &'a str,
    parent_raw: Option<usize>,
    depth: u8,
    kinds: Vec<SpaceKind>,
    effective_restricts: Vec<SpaceRestrict>,
    overlay_target: Option<&'a str>,
    source_path: Option<&'a str>,
    initial_weight_q7: u8,
}

fn collect_space_tree<'a>(
    decl: &'a SpaceDecl,
    parent_raw: Option<usize>,
    depth: u8,
    parent_restricts: &BTreeSet<SpaceRestrict>,
    seen_names: &mut BTreeSet<&'a str>,
    out: &mut Vec<RawSpaceNode<'a>>,
) -> Result<(), String> {
    if out.len() >= LMNK_DSL_MAX_SPACES_PER_MAP {
        return Err(format!(
            "composite space count exceeds maximum {LMNK_DSL_MAX_SPACES_PER_MAP}"
        ));
    }
    if !seen_names.insert(decl.name.as_str()) {
        return Err(format!(
            "duplicate space name '{}' within composite space tree",
            decl.name
        ));
    }
    let kind_set: BTreeSet<SpaceKind> = decl.kinds.iter().copied().collect();
    if !decl.children.is_empty() && !kind_set.contains(&SpaceKind::Composite) {
        return Err(format!(
            "space '{}' declares child spaces without 'composite' in kind",
            decl.name
        ));
    }

    let mut eff_restricts = parent_restricts.clone();
    for &r in &decl.restricts {
        eff_restricts.insert(r);
    }
    if kind_set.contains(&SpaceKind::Mutable) && eff_restricts.contains(&SpaceRestrict::Immutable) {
        return Err(format!(
            "space '{}' cannot combine 'mutable' kind with 'immutable' restriction",
            decl.name
        ));
    }
    if let Some(ref src) = decl.source_path {
        validate_safe_space_source_path(src, &decl.name)?;
    }

    let weight = decl.weight.unwrap_or(1.0);
    if !weight.is_finite() || !(0.0..=1.0).contains(&weight) {
        return Err(format!(
            "space '{}' weight ({weight}) must be finite and in 0.0..=1.0",
            decl.name
        ));
    }
    let weight_q7 = (weight * 128.0_f32).round().clamp(0.0, 128.0) as u8;

    let my_raw = out.len();
    out.push(RawSpaceNode {
        name: decl.name.as_str(),
        parent_raw,
        depth,
        kinds: kind_set.into_iter().collect(),
        effective_restricts: eff_restricts.iter().copied().collect(),
        overlay_target: decl.overlay_target.as_deref(),
        source_path: decl.source_path.as_deref(),
        initial_weight_q7: weight_q7,
    });

    for child in &decl.children {
        collect_space_tree(
            child,
            Some(my_raw),
            depth.saturating_add(1),
            &eff_restricts,
            seen_names,
            out,
        )?;
    }
    Ok(())
}

fn compile_space_decl(root: &SpaceDecl) -> Result<CompiledSpacePlan, String> {
    let mut raw_nodes = Vec::new();
    let mut seen_names = BTreeSet::new();
    let empty_restricts = BTreeSet::new();
    collect_space_tree(
        root,
        None,
        0,
        &empty_restricts,
        &mut seen_names,
        &mut raw_nodes,
    )?;

    // Deterministic two-phase partition: public prefix `0..public_count` followed by local suffix
    // `public_count..space_count`, preserving declaration pre-order inside each partition.
    let mut ordered_raw_indices = Vec::with_capacity(raw_nodes.len());
    for (idx, node) in raw_nodes.iter().enumerate() {
        if !node.effective_restricts.contains(&SpaceRestrict::LocalOnly) {
            ordered_raw_indices.push(idx);
        }
    }
    let public_count = ordered_raw_indices.len() as u8;
    for (idx, node) in raw_nodes.iter().enumerate() {
        if node.effective_restricts.contains(&SpaceRestrict::LocalOnly) {
            ordered_raw_indices.push(idx);
        }
    }

    let mut raw_to_slot = vec![0u8; raw_nodes.len()];
    let mut name_to_slot = BTreeMap::new();
    for (slot_idx, &raw_idx) in ordered_raw_indices.iter().enumerate() {
        raw_to_slot[raw_idx] = slot_idx as u8;
        name_to_slot.insert(raw_nodes[raw_idx].name, slot_idx as u8);
    }

    let mut slots = Vec::with_capacity(raw_nodes.len());
    for (slot_idx, &raw_idx) in ordered_raw_indices.iter().enumerate() {
        let node = &raw_nodes[raw_idx];
        let parent_idx_plus1 = match node.parent_raw {
            None => 0,
            Some(p_raw) => {
                let p_slot = raw_to_slot[p_raw];
                if usize::from(p_slot) >= slot_idx {
                    return Err(format!(
                        "topological parent ordering violation for space '{}'",
                        node.name
                    ));
                }
                p_slot.saturating_add(1)
            }
        };

        let (overlay_base_plus1, overlay_target_name) = match node.overlay_target {
            None => (0, None),
            Some(target_name) => {
                let &target_slot = name_to_slot.get(target_name).ok_or_else(|| {
                    format!(
                        "space '{}' overlay references unknown space '{target_name}'",
                        node.name
                    )
                })?;
                if usize::from(target_slot) == slot_idx {
                    return Err(format!("space '{}' cannot overlay itself", node.name));
                }
                if target_slot >= public_count {
                    return Err(format!(
                        "space '{}' overlay target '{target_name}' must be a public space",
                        node.name
                    ));
                }
                let target_raw = ordered_raw_indices[usize::from(target_slot)];
                if !raw_nodes[target_raw]
                    .effective_restricts
                    .contains(&SpaceRestrict::Immutable)
                {
                    return Err(format!(
                        "space '{}' overlay target '{target_name}' must carry 'immutable'",
                        node.name
                    ));
                }
                (target_slot.saturating_add(1), Some(target_name.to_string()))
            }
        };

        slots.push(CompiledSpaceSlot {
            slot_idx: slot_idx as u8,
            name: node.name.to_string(),
            parent_idx_plus1,
            depth: node.depth,
            kinds: node.kinds.clone(),
            effective_restricts: node.effective_restricts.clone(),
            overlay_base_plus1,
            overlay_target_name,
            source_path: node.source_path.map(ToString::to_string),
            initial_weight_q7: node.initial_weight_q7,
        });
    }

    Ok(CompiledSpacePlan {
        root_name: root.name.clone(),
        space_count: slots.len() as u8,
        public_count,
        slots,
    })
}

/// Validated summary produced by compiling a `.lmnk` specification.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledDslProgram {
    /// Declared hardware targets.
    pub targets: Vec<TargetDecl>,
    /// Declared persona topologies.
    pub personas: Vec<PersonaDecl>,
    /// Declared runtime sessions.
    pub sessions: Vec<SessionDecl>,
    /// Compiled composite space plans.
    pub spaces: Vec<CompiledSpacePlan>,
}

/// Validates semantic invariants across parsed `.lmnk` declarations.
///
/// Enforces:
/// - At least one `persona`, `session`, or `space` declaration and bounded declaration/rule counts.
/// - Unique declaration names per namespace (`target`, `persona`, `session`, `space`).
/// - Sanitized path strings (no `..` traversal segments, NUL, or control bytes).
/// - Strictly positive, finite weights on all `attract` / `repel` rules and non-empty source paths.
/// - Every `session ... using <Persona>` resolves to a declared `persona` in the program.
/// - Optional `session ... on <Target>` resolves to a declared `target` in the program.
/// - Every `space` tree satisfies `1..=16` nodes, monotonic downward `restrict` inheritance,
///   public-prefix / local-suffix partitioning, and public `immutable` `overlay` targets.
///
/// # Errors
/// Returns a descriptive validation error message on semantic violations.
pub fn compile_lmnk_declarations(decls: &[Declaration]) -> Result<CompiledDslProgram, String> {
    if decls.len() > LMNK_DSL_MAX_DECLARATIONS {
        return Err(format!(
            ".lmnk declaration count ({}) exceeds maximum {LMNK_DSL_MAX_DECLARATIONS}",
            decls.len()
        ));
    }
    let mut targets = Vec::new();
    let mut personas = Vec::new();
    let mut sessions = Vec::new();
    let mut spaces = Vec::new();
    let mut seen_targets: HashSet<&str> = HashSet::new();
    let mut seen_personas: HashSet<&str> = HashSet::new();
    let mut seen_sessions: HashSet<&str> = HashSet::new();
    let mut seen_spaces: BTreeSet<&str> = BTreeSet::new();

    for d in decls {
        match d {
            Declaration::Target(t) => {
                if !seen_targets.insert(t.name.as_str()) {
                    return Err(format!("duplicate target declaration '{}'", t.name));
                }
                if !t.model_path.is_empty() {
                    validate_safe_dsl_path(&t.model_path, &format!("target '{}' model", t.name))?;
                }
                if !t.export_path.is_empty() {
                    validate_safe_dsl_path(&t.export_path, &format!("target '{}' export", t.name))?;
                }
                targets.push(t.clone());
            }
            Declaration::Persona(p) => {
                if !seen_personas.insert(p.name.as_str()) {
                    return Err(format!("duplicate persona declaration '{}'", p.name));
                }
                if let Some(ref parent) = p.parent_preset {
                    validate_safe_dsl_path(parent, &format!("persona '{}' extends", p.name))?;
                }
                if p.attractors.attract_rules.len() + p.attractors.repel_rules.len()
                    > LMNK_DSL_MAX_RULES_PER_PERSONA
                {
                    return Err(format!(
                        "persona '{}' rule count exceeds maximum {LMNK_DSL_MAX_RULES_PER_PERSONA}",
                        p.name
                    ));
                }
                for rule in &p.attractors.attract_rules {
                    validate_safe_dsl_path(
                        &rule.source_path,
                        &format!("persona '{}' attract rule", p.name),
                    )?;
                    if !rule.weight.is_finite() || rule.weight <= 0.0 {
                        return Err(format!(
                            "persona '{}' has non-positive or non-finite attract weight {}",
                            p.name, rule.weight
                        ));
                    }
                }
                for rule in &p.attractors.repel_rules {
                    if rule.target_pattern.trim().is_empty()
                        || rule.target_pattern.bytes().any(|b| b < 0x20 || b == 0x7F)
                    {
                        return Err(format!(
                            "persona '{}' has an empty or control-char repel pattern",
                            p.name
                        ));
                    }
                    if !rule.weight.is_finite() || rule.weight <= 0.0 {
                        return Err(format!(
                            "persona '{}' has non-positive or non-finite repel weight {}",
                            p.name, rule.weight
                        ));
                    }
                }
                personas.push(p.clone());
            }
            Declaration::Session(s) => {
                if !seen_sessions.insert(s.name.as_str()) {
                    return Err(format!("duplicate session declaration '{}'", s.name));
                }
                sessions.push(s.clone());
            }
            Declaration::Space(sp) => {
                if !seen_spaces.insert(sp.name.as_str()) {
                    return Err(format!("duplicate space declaration '{}'", sp.name));
                }
                spaces.push(compile_space_decl(sp)?);
            }
        }
    }

    if personas.is_empty() && sessions.is_empty() && spaces.is_empty() {
        return Err(
            "specification must declare at least one 'persona', 'session', or 'space'".to_string(),
        );
    }

    for s in &sessions {
        if !personas.iter().any(|p| p.name == s.persona_ref) {
            return Err(format!(
                "session '{}' references undeclared persona '{}'",
                s.name, s.persona_ref
            ));
        }
        if let Some(ref target_name) = s.target_ref
            && !targets.iter().any(|t| &t.name == target_name)
        {
            return Err(format!(
                "session '{}' references undeclared target '{}'",
                s.name, target_name
            ));
        }
    }

    Ok(CompiledDslProgram {
        targets,
        personas,
        sessions,
        spaces,
    })
}
