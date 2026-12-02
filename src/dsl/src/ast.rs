// name: src/dsl/src/ast.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Abstract Syntax Tree (AST) definitions for LiminiKa DSL (`.lmnk`) specifications.

/// Top-level declaration in a `.lmnk` specification.
#[derive(Debug, Clone, PartialEq)]
pub enum Declaration {
    /// Hardware target and VRAM budget declaration.
    Target(TargetDecl),
    /// Persona topology and attractor rule declaration.
    Persona(PersonaDecl),
    /// Active runtime session binding a persona and steering mode.
    Session(SessionDecl),
    /// Composite liminal space topology declaration.
    Space(SpaceDecl),
}

/// Structural capability flag declared on a `.lmnk` `space` node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SpaceKind {
    /// Space emits readings or payloads into its parent scope.
    Source,
    /// Space consumes readings or feedback from its parent scope.
    Sink,
    /// Space acts as a composite container aggregating child spaces.
    Composite,
    /// Space crosses an external I/O or network boundary.
    ExternalIo,
    /// Space permits in-place or differential state updates.
    Mutable,
    /// Space hosts a neural steering runtime.
    Neural,
}

impl SpaceKind {
    /// Returns the canonical lowercase DSL keyword for this capability.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Source => "source",
            Self::Sink => "sink",
            Self::Composite => "composite",
            Self::ExternalIo => "external_io",
            Self::Mutable => "mutable",
            Self::Neural => "neural",
        }
    }
}

/// Monotonic restriction flag declared on a `.lmnk` `space` node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SpaceRestrict {
    /// Space is strictly local and excluded from public packages.
    LocalOnly,
    /// Data tainted with this bit cannot enter external I/O sinks.
    NoEgress,
    /// Space content is immutable and rejects incoming mutations.
    Immutable,
    /// Space is host-pinned against Ego reject overrides (reject-side veto only; pull remains permitted).
    Pinned,
    /// Space and derived artifacts cannot be persisted to disk.
    Ephemeral,
}

impl SpaceRestrict {
    /// Returns the canonical lowercase DSL keyword for this restriction.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LocalOnly => "local_only",
            Self::NoEgress => "no_egress",
            Self::Immutable => "immutable",
            Self::Pinned => "pinned",
            Self::Ephemeral => "ephemeral",
        }
    }
}

/// Recursive composite `space` declaration inside a `.lmnk` specification.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SpaceDecl {
    /// Space identifier name (unique within its composite space tree).
    pub name: String,
    /// Declared structural capabilities (`kind = ...`).
    pub kinds: Vec<SpaceKind>,
    /// Declared monotonic restrictions (`restrict = ...`).
    pub restricts: Vec<SpaceRestrict>,
    /// Optional overlay base space identifier (`overlay = <space_name>`).
    pub overlay_target: Option<String>,
    /// Optional archive-relative source path (`source = "..."`) reserved for container mounting.
    pub source_path: Option<String>,
    /// Optional initial coupling weight in `[0.0, 1.0]` (defaults to `1.0`).
    pub weight: Option<f32>,
    /// Nested child space declarations.
    pub children: Vec<SpaceDecl>,
}

/// Hardware target and deployment allocation descriptor.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TargetDecl {
    /// Target identifier name.
    pub name: String,
    /// Path or URI to the base LLM weights.
    pub model_path: String,
    /// Sidecar VRAM budget in MiB.
    pub vram_budget_mb: u32,
    /// Optional export container path.
    pub export_path: String,
}

/// Persona topology, attractor dynamics, and inheritance definition.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PersonaDecl {
    /// Persona identifier name.
    pub name: String,
    /// Optional parent preset or base persona path (`extends "..."`).
    pub parent_preset: Option<String>,
    /// Positive attraction and phase-conjugate repulsion rules.
    pub attractors: AttractorsBlock,
}

/// Attractor rule block (positive attraction and phase-conjugate repulsion).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AttractorsBlock {
    /// Positive attraction rules toward fixture/document sources.
    pub attract_rules: Vec<AttractRule>,
    /// Phase-conjugate repulsion rules suppressing unwanted traits or premises.
    pub repel_rules: Vec<RepelRule>,
}

/// Positive attraction rule toward a document or fixture anchor.
#[derive(Debug, Clone, PartialEq)]
pub struct AttractRule {
    /// Source file path or identifier.
    pub source_path: String,
    /// Normalized attraction weight (`> 0.0`).
    pub weight: f32,
}

/// Phase-conjugate repulsion rule suppressing out-of-character behaviors.
#[derive(Debug, Clone, PartialEq)]
pub struct RepelRule {
    /// Pattern string to suppress.
    pub target_pattern: String,
    /// Normalized repulsion weight (`> 0.0`).
    pub weight: f32,
}

/// Runtime session binding a persona and execution mode.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SessionDecl {
    /// Session identifier name.
    pub name: String,
    /// Referenced persona name (`using <Persona>`).
    pub persona_ref: String,
    /// Optional referenced target name (`on <Target>`).
    pub target_ref: Option<String>,
    /// Session steering mode (`mode = <ident>`).
    pub mode: Option<String>,
}
