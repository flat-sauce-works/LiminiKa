// name: substrate/interpretation/spec/src/ast.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Structure-only declarative AST for `.lmnk 1.0` boundary blueprints (`0` dependencies,
//! `#![forbid(unsafe_code)]`).
//!
//! Declares strictly structural elements along six orthogonal axes:
//! - `domain = state | contact | trace | verify`
//! - `zone = public | confined`
//! - `mode = strict | residual`
//! - `bypass = true | false`
//! - `temporal = temporal | timeless`
//! - `cadence = <u32><s|m|h|d>` (plus depth >= 2 `parent_decay_epochs`)
//!
//! Plus content-addressed immutable [`ResourceDecl`] references (BLAKE3 only) and optional
//! explicit [`PortDecl`] and [`LaneDecl`] structural wiring.
//!
//! Zero floating-point weights, zero empirical tuning parameters, and zero domain-specific jargon
//! appear anywhere in this AST.

use std::collections::BTreeSet;
use std::fmt;

/// Hard upper bound on direct parent spaces declared per space (`4`, matching `MAX_LAYER_PARENTS`).
pub const LMNK_SPEC_MAX_PARENTS_PER_SPACE: usize = 4;

/// Supported `.lmnk` specification major version (`1`).
pub const LMNK_SPEC_VERSION_MAJOR: u16 = 1;

/// Supported `.lmnk` specification minor version (`0`).
pub const LMNK_SPEC_VERSION_MINOR: u16 = 0;

/// Source location (`1`-based line and column) attached to every declaration and error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    /// One-based line number.
    pub line: usize,
    /// One-based ASCII/UTF-8 column number.
    pub col: usize,
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.line, self.col)
    }
}

/// Cryptographic hash specification for immutable `.lmnk` resource references (BLAKE3 only).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpecHash {
    /// Canonical lowercase 64-hex BLAKE3 digest.
    Blake3(String),
}

impl SpecHash {
    /// Returns the keyword name (`"blake3"`).
    #[must_use]
    pub const fn keyword(&self) -> &'static str {
        match self {
            Self::Blake3(_) => "blake3",
        }
    }

    /// Returns the 64-character hexadecimal digest string.
    #[must_use]
    pub fn hex(&self) -> &str {
        match self {
            Self::Blake3(s) => s.as_str(),
        }
    }
}

/// Content-addressed immutable external resource declared at top level in `.lmnk 1.0`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceDecl {
    /// Unique identifier referenced by `uses = <name>` inside spaces.
    pub name: String,
    /// Strict POSIX relative path to the immutable asset.
    pub path: String,
    /// Required BLAKE3 content digest.
    pub digest: SpecHash,
    /// Source span of the `resource` keyword.
    pub span: Span,
}

/// Confinement zone of a space (`zone = public | confined`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SpecZone {
    /// Portable public space (`zone = public`, default).
    #[default]
    Public,
    /// Strictly local confined space (`zone = confined`, expands to `local_only | no_egress`
    /// without auto-stamping `POLICY_TAG_SECRET`; stripped by `--detach-local`).
    Confined,
}

impl SpecZone {
    /// Returns the canonical `.lmnk 1.0` keyword (`"public"` or `"confined"`).
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Public => "public",
            Self::Confined => "confined",
        }
    }
}

/// Kernel arbitration mode of a space (`mode = strict | residual`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SpecKernelMode {
    /// Strict arbitration mode (`mode = strict`, default).
    #[default]
    Strict,
    /// Residual emission arbitration mode (`mode = residual`).
    Residual,
}

impl SpecKernelMode {
    /// Returns the canonical `.lmnk 1.0` keyword (`"strict"` or `"residual"`).
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Residual => "residual",
        }
    }
}

/// Structural temporal ontology of a space mirroring `Lv.0 TemporalKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SpecTemporalKind {
    /// Concrete time-owning space (`temporal = temporal`, default).
    #[default]
    Temporal,
    /// Passive timeless abstract space (`temporal = timeless`, frozen clock and residual).
    Timeless,
}

impl SpecTemporalKind {
    /// Returns the canonical `.lmnk 1.0` keyword (`"temporal"` or `"timeless"`).
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Temporal => "temporal",
            Self::Timeless => "timeless",
        }
    }
}

/// Four invariant colorless root domains (`LayerDepth = 1`) partitioned into Active
/// (`State` / `Contact`) and Passive (`Trace` / `Verify`).
///
/// Active spaces may cite only Active spaces via parent chains or `observes` links; Passive
/// spaces observe without observer effect and are never cited by Active spaces. Security is
/// enforced by the outer `Envelope` wrapping all four root domains rather than as a sibling domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum SpecRootDomain {
    /// Active internal state domain (`domain = state`, root default).
    #[default]
    State,
    /// Active external contact domain (`domain = contact`, parent of external adapters).
    Contact,
    /// Passive observation domain (`domain = trace`, zero observer effect).
    Trace,
    /// Passive introspection domain (`domain = verify`, zero observer effect).
    Verify,
}

impl SpecRootDomain {
    /// Returns the canonical `.lmnk 1.0` keyword (`"state"`, `"contact"`, `"trace"`, or `"verify"`).
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::State => "state",
            Self::Contact => "contact",
            Self::Trace => "trace",
            Self::Verify => "verify",
        }
    }

    /// Returns `true` for Active domains (`State` or `Contact`).
    #[must_use]
    pub const fn is_active(self) -> bool {
        matches!(self, Self::State | Self::Contact)
    }

    /// Returns `true` for Passive domains (`Trace` or `Verify`).
    #[must_use]
    pub const fn is_passive(self) -> bool {
        !self.is_active()
    }
}

/// Structural port role flags mirroring `Lv.1 PORT_ROLE_*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpecPortRole {
    /// Reference anchor (`PORT_ROLE_ANCHOR`).
    Anchor,
    /// Folded child subspace (`PORT_ROLE_SUBSPACE`).
    Subspace,
    /// Externalized residual energy port (`PORT_ROLE_RESIDUAL`).
    Residual,
    /// Temporal self-history port (`PORT_ROLE_TEMPORAL`).
    Temporal,
    /// Passive timeless projection port (`PORT_ROLE_TIMELESS`).
    Timeless,
    /// Read-only prior-epoch topology self-map port (`PORT_ROLE_TOPOLOGY_VIEW`).
    TopologyView,
}

impl SpecPortRole {
    /// Returns the canonical `.lmnk 1.0` keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Anchor => "anchor",
            Self::Subspace => "subspace",
            Self::Residual => "residual",
            Self::Temporal => "temporal",
            Self::Timeless => "timeless",
            Self::TopologyView => "topology_view",
        }
    }

    /// Returns the `Lv.1` `PORT_ROLE_*` bit value.
    #[must_use]
    pub const fn bit(self) -> u8 {
        match self {
            Self::Anchor => 1 << 0,
            Self::Subspace => 1 << 1,
            Self::Residual => 1 << 2,
            Self::Temporal => 1 << 3,
            Self::Timeless => 1 << 4,
            Self::TopologyView => 1 << 5,
        }
    }
}

/// Policy tag bits mirroring `Lv.0 POLICY_TAG_*` (local confinement is expressed solely via
/// `zone = confined`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpecPolicyTag {
    /// Sensitive/confidential data (`POLICY_TAG_SECRET`, bit 0).
    Secret,
    /// Untrusted external input (`POLICY_TAG_UNTRUSTED_IN`, bit 1).
    UntrustedIn,
    /// External egress actuator/sink (`POLICY_TAG_EGRESS_SINK`, bit 2).
    EgressSink,
    /// Destructive action marker (`POLICY_TAG_DESTRUCTIVE`, bit 3).
    Destructive,
    /// Host-pinned guard anchor (`POLICY_TAG_PINNED_GUARD`, bit 6).
    PinnedGuard,
}

impl SpecPolicyTag {
    /// Returns the canonical `.lmnk 1.0` keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Secret => "secret",
            Self::UntrustedIn => "untrusted_in",
            Self::EgressSink => "egress_sink",
            Self::Destructive => "destructive",
            Self::PinnedGuard => "pinned_guard",
        }
    }

    /// Returns the `Lv.0` `POLICY_TAG_*` bit value.
    #[must_use]
    pub const fn bit(self) -> u8 {
        match self {
            Self::Secret => 1 << 0,
            Self::UntrustedIn => 1 << 1,
            Self::EgressSink => 1 << 2,
            Self::Destructive => 1 << 3,
            Self::PinnedGuard => 1 << 6,
        }
    }
}

/// Static confinement restrictions mirroring `Lv.0 RESTRICT_*` (local confinement is expressed
/// solely via `zone = confined`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpecRestrict {
    /// Never emit to egress (`RESTRICT_NO_EGRESS`, bit 1).
    NoEgress,
    /// Ephemeral non-committing state (`RESTRICT_EPHEMERAL`, bit 2).
    Ephemeral,
    /// Host-pinned immune to decay/eviction (`RESTRICT_PINNED`, bit 4; bit 3 reserved).
    Pinned,
}

impl SpecRestrict {
    /// Returns the canonical `.lmnk 1.0` keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::NoEgress => "no_egress",
            Self::Ephemeral => "ephemeral",
            Self::Pinned => "pinned",
        }
    }

    /// Returns the `Lv.0` `RESTRICT_*` bit value.
    #[must_use]
    pub const fn bit(self) -> u8 {
        match self {
            Self::NoEgress => 1 << 1,
            Self::Ephemeral => 1 << 2,
            Self::Pinned => 1 << 4,
        }
    }
}

/// Explicit port slot declaration inside a [`SpaceDecl`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortDecl {
    /// Local port identifier unique within its owning space.
    pub name: String,
    /// Optional explicit port index (`0..16`); assigned sequentially if omitted.
    pub slot: Option<u8>,
    /// Port role flags (`PORT_ROLE_*`).
    pub roles: Vec<SpecPortRole>,
    /// Policy tag flags (`POLICY_TAG_*`).
    pub tags: Vec<SpecPolicyTag>,
    /// Confinement restriction flags (`RESTRICT_*`).
    pub restricts: Vec<SpecRestrict>,
    /// Optional explicit non-unfolding cross-boundary target space observed through this port.
    pub observes: Option<String>,
    /// Source span of the `port` keyword.
    pub span: Span,
}

/// Explicit candidate routing lane declaration inside a [`SpaceDecl`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaneDecl {
    /// Local lane identifier unique within its owning space.
    pub name: String,
    /// Port names included in `port_mask`.
    pub ports: Vec<String>,
    /// Subset of `ports` strictly required for feasibility (`required_mask`).
    pub required: Vec<String>,
    /// Whether nominal stationary early-return bypass is permitted (`LANE_FLAG_BYPASS_OK`).
    pub bypass_ok: bool,
    /// Whether this lane targets an external egress path (`LANE_FLAG_EGRESS_PATH`).
    pub egress_path: bool,
    /// Source span of the `lane` keyword.
    pub span: Span,
}

/// Target parent port binding expressed by port name or explicit numeric slot (`0..16`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParentPortRef {
    /// Named port declared inside the parent space.
    Named(String),
    /// Direct numeric slot index (`0..16`).
    Slot(u8),
}

/// Direct parent binding declared in `.lmnk 1.0` (`parents = <space>[:<port>]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParentDecl {
    /// Declared parent space identifier.
    pub space: String,
    /// Optional explicit port binding on [`Self::space`] (named port or numeric slot `0..16`).
    pub port: Option<ParentPortRef>,
}

/// Declarative structure-only space node inside a `.lmnk 1.0` document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceDecl {
    /// Globally unique space identifier within the `.lmnk` document.
    pub name: String,
    /// Ordered direct parent bindings (`0..=4`; empty for root spaces; auto-populated for
    /// nested `space` blocks; declaration order is preserved for `Lanes4` and
    /// `required_parent_mask`).
    pub parents: Vec<ParentDecl>,
    /// Subset of [`Self::parents`] designated as required guard parents (`required_parents = ...`).
    pub required_parents: Vec<String>,
    /// Axis 1: optional explicit root domain (`state` / `contact` / `trace` / `verify`).
    /// When omitted, root spaces default to [`SpecRootDomain::State`] and child spaces inherit
    /// their parent's resolved root domain.
    pub domain: Option<SpecRootDomain>,
    /// Axis 2: confinement zone (`public` default, or `confined` stripped by `--detach-local`).
    pub zone: SpecZone,
    /// Axis 3: kernel arbitration mode (`strict` default, or `residual`).
    pub mode: SpecKernelMode,
    /// Axis 4: enables nominal stationary early return (`bypass = true` default).
    pub bypass: bool,
    /// Axis 5: temporal ontology of this space (`temporal` default, or `timeless`).
    pub temporal: SpecTemporalKind,
    /// Axis 6: optional discrete wall-clock cadence in seconds (`cadence = <u32><s|m|h|d>`,
    /// permitted strictly at `depth <= 1` and forbidden on `temporal = timeless` or alongside
    /// `parent_decay_epochs`).
    pub cadence_sec: Option<u32>,
    /// Optional discrete step-turn interval measured against primary parent `parents[0]`
    /// (required for absence decay at `depth >= 2`; forbidden on `temporal = timeless` or
    /// alongside `cadence`).
    pub parent_decay_epochs: Option<u32>,
    /// Structural role flags (`PORT_ROLE_*`).
    pub roles: Vec<SpecPortRole>,
    /// Space-level policy tags (`POLICY_TAG_*`).
    pub tags: Vec<SpecPolicyTag>,
    /// Space-level confinement restrictions (`RESTRICT_*`).
    pub restricts: Vec<SpecRestrict>,
    /// Optional local-only `.lmnkl` dormant state relative path.
    pub state_path: Option<String>,
    /// Optional explicit 32-bit `locality_sig` hint; derived deterministically when omitted.
    pub sig_hint: Option<u32>,
    /// Declared space-level non-unfolding cross-boundary observation targets.
    pub observes: Vec<String>,
    /// Declared top-level resource names referenced by this space.
    pub uses: Vec<String>,
    /// Explicit port declarations (`<= 16`; Default-Deny minimal topology synthesized if empty).
    pub ports: Vec<PortDecl>,
    /// Explicit lane declarations (`<= 8`; Default-Deny non-egress lane synthesized if empty).
    pub lanes: Vec<LaneDecl>,
    /// Source span of the `space` keyword.
    pub span: Span,
}

/// Validated structure-only `.lmnk 1.0` blueprint document (flattened pre-order space list +
/// resources).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecDocument {
    /// Top-level immutable resource references.
    pub resources: Vec<ResourceDecl>,
    /// Flattened hierarchy of declared spaces (parent precedes children for nested blocks).
    pub spaces: Vec<SpaceDecl>,
}

impl SpecDocument {
    /// Returns `true` when any declared space is confined (`zone = confined`, `tags = secret`,
    /// `restrict = no_egress`) or carries a `.lmnkl` `state` path.
    #[must_use]
    pub fn has_local_elements(&self) -> bool {
        self.spaces
            .iter()
            .any(|s| s.is_confined_effective() || s.state_path.is_some())
    }

    /// Returns `true` when any space or port declares `RESTRICT_EPHEMERAL`.
    #[must_use]
    pub fn has_ephemeral_elements(&self) -> bool {
        self.spaces.iter().any(|s| {
            s.restricts.contains(&SpecRestrict::Ephemeral)
                || s.ports
                    .iter()
                    .any(|p| p.restricts.contains(&SpecRestrict::Ephemeral))
        })
    }

    /// Produces a portable `.lmnk 1.0` document with all confined subtrees and local `.lmnkl`
    /// state paths detached, while preserving every portable space's exact `parent_port` and
    /// topology ordering so `AuditedBlueprint::public_base_crc32()` stays bit-for-bit identical.
    #[must_use]
    pub fn detach_local(&self) -> Self {
        let kept_names: BTreeSet<&str> = self
            .spaces
            .iter()
            .filter(|s| !s.is_confined_effective())
            .map(|s| s.name.as_str())
            .collect();
        let kept_spaces: Vec<SpaceDecl> = self
            .spaces
            .iter()
            .filter(|s| !s.is_confined_effective())
            .cloned()
            .map(|mut s| {
                s.state_path = None;
                s.parents.retain(|p| kept_names.contains(p.space.as_str()));
                s.required_parents
                    .retain(|p| kept_names.contains(p.as_str()));
                s.observes.retain(|t| kept_names.contains(t.as_str()));
                for p in &mut s.ports {
                    if let Some(ref target) = p.observes
                        && !kept_names.contains(target.as_str())
                    {
                        p.observes = None;
                    }
                }
                s
            })
            .collect();
        let used_resources: BTreeSet<&str> = kept_spaces
            .iter()
            .flat_map(|s| s.uses.iter().map(String::as_str))
            .collect();
        let kept_resources: Vec<ResourceDecl> = self
            .resources
            .iter()
            .filter(|r| used_resources.contains(r.name.as_str()))
            .cloned()
            .collect();
        Self {
            resources: kept_resources,
            spaces: kept_spaces,
        }
    }

    /// Renders this document into canonical deterministic `.lmnk 1.0` UTF-8 source text (pure LF,
    /// `cadence` normalized to `<u32>s`).
    #[must_use]
    pub fn render_canonical(&self) -> String {
        let mut out = format!("lmnk {LMNK_SPEC_VERSION_MAJOR}.{LMNK_SPEC_VERSION_MINOR}\n\n");
        for res in &self.resources {
            out.push_str(&format!("resource {} {{\n", res.name));
            out.push_str(&format!("    path = \"{}\"\n", escape_lmnk_str(&res.path)));
            out.push_str(&format!(
                "    {} = \"{}\"\n",
                res.digest.keyword(),
                res.digest.hex()
            ));
            out.push_str("}\n\n");
        }
        for sp in &self.spaces {
            out.push_str(&format!("space {} {{\n", sp.name));
            if !sp.parents.is_empty() {
                let formatted_parents: Vec<String> = sp
                    .parents
                    .iter()
                    .map(|p| match &p.port {
                        None => p.space.clone(),
                        Some(ParentPortRef::Named(n)) => format!("{}:{n}", p.space),
                        Some(ParentPortRef::Slot(i)) => format!("{}:{i}", p.space),
                    })
                    .collect();
                out.push_str(&format!(
                    "    parents = {}\n",
                    formatted_parents.join(" | ")
                ));
            }
            if !sp.required_parents.is_empty() {
                let ordered_req: Vec<&str> = sp
                    .parents
                    .iter()
                    .filter(|p| sp.required_parents.iter().any(|rp| rp == &p.space))
                    .map(|p| p.space.as_str())
                    .collect();
                if !ordered_req.is_empty() {
                    out.push_str(&format!(
                        "    required_parents = {}\n",
                        ordered_req.join(" | ")
                    ));
                }
            }
            if let Some(dom) = sp.domain {
                out.push_str(&format!("    domain = {}\n", dom.keyword()));
            }
            if sp.zone != SpecZone::Public {
                out.push_str(&format!("    zone = {}\n", sp.zone.keyword()));
            }
            if sp.mode != SpecKernelMode::Strict {
                out.push_str(&format!("    mode = {}\n", sp.mode.keyword()));
            }
            if !sp.bypass {
                out.push_str("    bypass = false\n");
            }
            if sp.temporal != SpecTemporalKind::Temporal {
                out.push_str(&format!("    temporal = {}\n", sp.temporal.keyword()));
            }
            if let Some(unit) = sp.cadence_sec {
                out.push_str(&format!("    cadence = {unit}s\n"));
            }
            if let Some(epochs) = sp.parent_decay_epochs {
                out.push_str(&format!("    parent_decay_epochs = {epochs}\n"));
            }
            if !sp.roles.is_empty() {
                let joined: Vec<&str> = sp.roles.iter().map(|r| r.keyword()).collect();
                out.push_str(&format!("    role = {}\n", joined.join(" | ")));
            }
            if !sp.tags.is_empty() {
                let joined: Vec<&str> = sp.tags.iter().map(|t| t.keyword()).collect();
                out.push_str(&format!("    tags = {}\n", joined.join(" | ")));
            }
            if !sp.restricts.is_empty() {
                let joined: Vec<&str> = sp.restricts.iter().map(|r| r.keyword()).collect();
                out.push_str(&format!("    restrict = {}\n", joined.join(" | ")));
            }
            if let Some(ref st) = sp.state_path {
                out.push_str(&format!("    state = \"{}\"\n", escape_lmnk_str(st)));
            }
            if let Some(sig) = sp.sig_hint {
                out.push_str(&format!("    sig_hint = 0x{sig:08X}\n"));
            }
            if !sp.observes.is_empty() {
                out.push_str(&format!("    observes = {}\n", sp.observes.join(" | ")));
            }
            if !sp.uses.is_empty() {
                let mut seen_uses = BTreeSet::new();
                let mut deduped = Vec::new();
                for u in &sp.uses {
                    if seen_uses.insert(u.as_str()) {
                        deduped.push(u.as_str());
                    }
                }
                out.push_str(&format!("    uses = {}\n", deduped.join(" | ")));
            }
            for p in &sp.ports {
                out.push_str(&format!("    port {} {{\n", p.name));
                if let Some(slot) = p.slot {
                    out.push_str(&format!("        slot = {slot}\n"));
                }
                if !p.roles.is_empty() {
                    let joined: Vec<&str> = p.roles.iter().map(|r| r.keyword()).collect();
                    out.push_str(&format!("        role = {}\n", joined.join(" | ")));
                }
                if !p.tags.is_empty() {
                    let joined: Vec<&str> = p.tags.iter().map(|t| t.keyword()).collect();
                    out.push_str(&format!("        tags = {}\n", joined.join(" | ")));
                }
                if !p.restricts.is_empty() {
                    let joined: Vec<&str> = p.restricts.iter().map(|r| r.keyword()).collect();
                    out.push_str(&format!("        restrict = {}\n", joined.join(" | ")));
                }
                if let Some(ref target) = p.observes {
                    out.push_str(&format!("        observes = {target}\n"));
                }
                out.push_str("    }\n");
            }
            for l in &sp.lanes {
                out.push_str(&format!("    lane {} {{\n", l.name));
                if !l.ports.is_empty() {
                    out.push_str(&format!("        ports = {}\n", l.ports.join(" | ")));
                }
                if !l.required.is_empty() {
                    out.push_str(&format!("        required = {}\n", l.required.join(" | ")));
                }
                if l.bypass_ok {
                    out.push_str("        bypass_ok = true\n");
                }
                if l.egress_path {
                    out.push_str("        egress_path = true\n");
                }
                out.push_str("    }\n");
            }
            out.push_str("}\n\n");
        }
        out
    }
}

fn escape_lmnk_str(raw: &str) -> String {
    let mut escaped = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            other => escaped.push(other),
        }
    }
    escaped
}

impl SpaceDecl {
    /// Returns `true` when this space is structurally confined (`zone = confined`, `tags = secret`,
    /// or `restrict = no_egress` on the space or any of its ports).
    #[must_use]
    pub fn is_confined_effective(&self) -> bool {
        self.zone == SpecZone::Confined
            || self.tags.contains(&SpecPolicyTag::Secret)
            || self.restricts.contains(&SpecRestrict::NoEgress)
            || self.ports.iter().any(|p| {
                p.tags.contains(&SpecPolicyTag::Secret)
                    || p.restricts.contains(&SpecRestrict::NoEgress)
            })
    }
}
