// name: adapters/shadow/src/tree.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zone-monotonic width-4 x depth-4 autonomous `Shadow` search trees ([`PublicShadowTree`] and
//! [`ConfinedShadowTree`]) with fixed-capacity boxed storage, `Lv.0` intermediate pruning,
//! irreversible `Public -> Confined` escalation, and `EA-04` full-buffer `Drop` scrubbing.
//!
//! 1. [`ConfinedShadowTree`] cannot be passed where [`PublicShadowTree`] is required (`E0308`):
//!
//! ```compile_fail,E0308
//! use liminika_liminal::ScopeMasks;
//! use liminika_shadow::{
//!     ConfinedShadowTree, ExpansionPolicy, LocalFrameSpec, ObservationSignal, PublicShadowTree,
//!     TelemetryHeadroomInput, derive_expansion_budget,
//! };
//!
//! fn needs_public(_tree: PublicShadowTree) {}
//!
//! let budget = derive_expansion_budget(
//!     &ExpansionPolicy::DEFAULT,
//!     TelemetryHeadroomInput::UNOBSERVED,
//!     true,
//! )
//! .unwrap();
//! let root = LocalFrameSpec {
//!     scope_masks: ScopeMasks { focal: 1, read: 1, write: 0 },
//!     signal: ObservationSignal::interior(0x1122_3344, 96),
//!     base_cost: 10,
//!     is_required_guard: false,
//!     is_vetoed: false,
//!     is_masked: false,
//!     weak_evidence: false,
//! };
//! let confined = ConfinedShadowTree::try_new(budget, &root, None).unwrap();
//! needs_public(confined);
//! ```
//!
//! 2. [`ConfinedShadowTree`] exposes no `Clone` or downgrade to [`PublicShadowTree`] (`E0599`):
//!
//! ```compile_fail,E0599
//! use liminika_liminal::ScopeMasks;
//! use liminika_shadow::{
//!     ConfinedShadowTree, ExpansionPolicy, LocalFrameSpec, ObservationSignal,
//!     TelemetryHeadroomInput, derive_expansion_budget,
//! };
//!
//! let budget = derive_expansion_budget(
//!     &ExpansionPolicy::DEFAULT,
//!     TelemetryHeadroomInput::UNOBSERVED,
//!     true,
//! )
//! .unwrap();
//! let root = LocalFrameSpec {
//!     scope_masks: ScopeMasks { focal: 1, read: 1, write: 0 },
//!     signal: ObservationSignal::interior(0x1122_3344, 96),
//!     base_cost: 10,
//!     is_required_guard: false,
//!     is_vetoed: false,
//!     is_masked: false,
//!     weak_evidence: false,
//! };
//! let confined = ConfinedShadowTree::try_new(budget, &root, None).unwrap();
//! let _dup = confined.clone();
//! ```

use core::fmt;

use liminika_liminal::{
    ConfinedShadowFrame, ConfinedShadowVerdict, Lacuna, PublicShadowFrame, PublicShadowVerdict,
    SHADOW_BRANCH_FLAG_CONFINED, SHADOW_BRANCH_FLAG_MASKED, SHADOW_BRANCH_FLAG_VETOED,
    SHADOW_MAX_BRANCHES, ScopeFrame, ShadowBranch, scrub_option_in_place, scrub_slice_in_place,
    scrub_slot_in_place,
};

use crate::budget::{ExpansionBudget, SlotStrategy};
use crate::error::ShadowSearchError;
use crate::lineage::{
    RouteLineage, SHADOW_TREE_MAX_NODES, SHADOW_TREE_MAX_WIDTH, SealedConstraintHandle,
};
use crate::signal::{
    ComposedLocalFrame, ContextInjectionQuery, ContextProvider, LocalFrameSpec, ObservationSignal,
};

const EMPTY_CHILD_SLOT: u16 = u16::MAX;

/// Stable compact node identifier inside a bounded shadow search tree (`0..85`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(u16);

impl NodeId {
    /// Root node identifier (`0`).
    pub const ROOT: Self = Self(0);

    /// Returns the raw zero-based index (`0..85`).
    #[inline(always)]
    #[must_use]
    pub const fn raw(self) -> u16 {
        self.0
    }
}

/// Deterministic pruning classification logged on every node in the search tree.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PruneReason {
    /// Node remains active and eligible for expansion or frontier selection.
    Active = 0,
    /// Pruned immediately due to `Lacuna::Undefined` invariant fault.
    UndefinedFault = 1,
    /// Pruned immediately due to real security veto (`SHADOW_BRANCH_FLAG_VETOED`).
    SecurityVeto = 2,
    /// Excluded as masked (`SHADOW_BRANCH_FLAG_MASKED`) without raising `Undefined`.
    MaskedExcluded = 3,
    /// Pruned during `Lv.0` width-4 evaluation or frontier selection.
    OutrankedByLv0 = 4,
    /// Stopped early due to budget cutoff.
    BudgetCutoff = 5,
}

impl PruneReason {
    /// Returns `true` iff this node is still live (not pruned or masked).
    #[inline(always)]
    #[must_use]
    pub const fn is_active(self) -> bool {
        matches!(self, Self::Active)
    }
}

/// Fixed-width node record stored inside [`PublicShadowTree`] and [`ConfinedShadowTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TreeNodeRecord {
    /// Stable node identifier.
    pub id: NodeId,
    /// Parent node identifier (`None` strictly for root).
    pub parent: Option<NodeId>,
    /// Slot index under parent (`0..=3`; `0` for root).
    pub slot_index: u8,
    /// Tree depth (`0..=4`).
    pub depth: u8,
    /// Fixed-width `Pathless` route lineage.
    pub lineage: RouteLineage,
    /// Composed 8-byte `Lv.0` [`ScopeFrame`].
    pub scope: ScopeFrame,
    /// Effective [`ObservationSignal`].
    pub signal: ObservationSignal,
    /// Classified [`Lacuna`] state.
    pub lacuna: Lacuna,
    /// Effective pure-integer cost.
    pub effective_cost: u32,
    /// Current pruning reason.
    pub prune_reason: PruneReason,
    /// Real security required-guard flag (`required_mask`).
    pub is_required_guard: bool,
    /// Real security veto flag (`SHADOW_BRANCH_FLAG_VETOED`).
    pub is_vetoed: bool,
    /// Explicit masked flag (`SHADOW_BRANCH_FLAG_MASKED`).
    pub is_masked: bool,
    /// `true` when external context was injected to resolve an `Unobserved` gap.
    pub context_injected: bool,
    /// Number of populated direct children (`0..=4`).
    pub child_count: u8,
    /// Direct child node indices (`u16::MAX` = empty slot).
    pub children: [u16; 4],
}

impl TreeNodeRecord {
    /// Returns a strictly zeroed inert node record for deterministic initialization and `EA-04`
    /// memory scrubbing.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn zeroed() -> Self {
        Self {
            id: NodeId::ROOT,
            parent: None,
            slot_index: 0,
            depth: 0,
            lineage: RouteLineage::root(0, None),
            scope: ScopeFrame::empty(),
            signal: ObservationSignal::unobserved(0),
            lacuna: Lacuna::Unobserved,
            effective_cost: 0,
            prune_reason: PruneReason::Active,
            is_required_guard: false,
            is_vetoed: false,
            is_masked: false,
            context_injected: false,
            child_count: 0,
            children: [EMPTY_CHILD_SLOT; 4],
        }
    }

    #[inline(always)]
    const fn as_lv0_branch(&self, confined_flag: u8) -> ShadowBranch {
        let mut flags = confined_flag;
        if self.is_vetoed {
            flags |= SHADOW_BRANCH_FLAG_VETOED;
        }
        if self.is_masked {
            flags |= SHADOW_BRANCH_FLAG_MASKED;
        }
        ShadowBranch {
            lacuna: self.lacuna,
            flags,
            cost: self.effective_cost,
            branch_tag: self.lineage.pack_branch_tag(),
        }
    }
}

/// Allocates the fixed 85-node pool directly on the heap (`0` stack array staging, `0` panic).
#[inline]
fn alloc_boxed_tree_nodes() -> Box<[TreeNodeRecord]> {
    vec![TreeNodeRecord::zeroed(); SHADOW_TREE_MAX_NODES].into_boxed_slice()
}

/// Deterministic `EA-04` in-place scrubber clearing every element of a slice via
/// [`scrub_slice_in_place`] (`black_box(&mut ...)` + `SeqCst` compiler fence).
#[inline]
fn zero_scrub<T: Copy>(buf: &mut [T], zero_val: T) {
    scrub_slice_in_place(buf, zero_val);
}

/// One candidate promoted into the final width-4 surviving frontier for continuation planning or
/// single-commit `Runtime` execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FrontierCandidate {
    /// Originating tree node identifier.
    pub node_id: NodeId,
    /// Fixed-width `Pathless` route lineage.
    pub lineage: RouteLineage,
    /// Packed 32-bit wire `branch_tag` (`lineage.pack_branch_tag()`).
    pub branch_tag: u32,
    /// Composed 8-byte `Lv.0` [`ScopeFrame`].
    pub scope: ScopeFrame,
    /// Effective [`ObservationSignal`].
    pub signal: ObservationSignal,
    /// Classified [`Lacuna`] state.
    pub lacuna: Lacuna,
    /// Effective pure-integer cost (lower wins).
    pub effective_cost: u32,
    /// Real security required-guard flag.
    pub is_required_guard: bool,
    /// Real security veto flag.
    pub is_vetoed: bool,
    /// Explicit masked flag.
    pub is_masked: bool,
}

impl FrontierCandidate {
    #[inline(always)]
    const fn zeroed() -> Self {
        Self {
            node_id: NodeId::ROOT,
            lineage: RouteLineage::root(0, None),
            branch_tag: 0,
            scope: ScopeFrame::empty(),
            signal: ObservationSignal::unobserved(0),
            lacuna: Lacuna::Unobserved,
            effective_cost: 0,
            is_required_guard: false,
            is_vetoed: false,
            is_masked: false,
        }
    }

    #[inline(always)]
    const fn from_node(node: &TreeNodeRecord) -> Self {
        Self {
            node_id: node.id,
            lineage: node.lineage,
            branch_tag: node.lineage.pack_branch_tag(),
            scope: node.scope,
            signal: node.signal,
            lacuna: node.lacuna,
            effective_cost: node.effective_cost,
            is_required_guard: node.is_required_guard,
            is_vetoed: node.is_vetoed,
            is_masked: node.is_masked,
        }
    }

    #[inline(always)]
    pub(crate) const fn as_lv0_branch(&self, confined_flag: u8) -> ShadowBranch {
        let mut flags = confined_flag;
        if self.is_vetoed {
            flags |= SHADOW_BRANCH_FLAG_VETOED;
        }
        if self.is_masked {
            flags |= SHADOW_BRANCH_FLAG_MASKED;
        }
        ShadowBranch {
            lacuna: self.lacuna,
            flags,
            cost: self.effective_cost,
            branch_tag: self.branch_tag,
        }
    }
}

/// Public-zone surviving frontier of at most `4` candidates ready for continuation planning or a
/// single `Runtime::step_shadow_public` commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PublicFrontier {
    slots: [Option<FrontierCandidate>; SHADOW_MAX_BRANCHES],
    required_mask: u8,
}

impl PublicFrontier {
    /// Borrows the fixed 4-slot frontier array.
    #[inline(always)]
    #[must_use]
    pub const fn slots(&self) -> &[Option<FrontierCandidate>; SHADOW_MAX_BRANCHES] {
        &self.slots
    }

    /// Returns the 4-bit active candidate mask (`0x00..=0x0F`).
    #[inline(always)]
    #[must_use]
    pub const fn active_mask(&self) -> u8 {
        let mut mask = 0u8;
        let mut i = 0usize;
        while i < SHADOW_MAX_BRANCHES {
            if self.slots[i].is_some() {
                mask |= 1u8 << i;
            }
            i += 1;
        }
        mask
    }

    /// Returns the 4-bit `required_mask` of security guard slots in this frontier.
    #[inline(always)]
    #[must_use]
    pub const fn required_mask(&self) -> u8 {
        self.required_mask
    }

    /// Returns the count of populated frontier slots (`0..=4`).
    #[inline(always)]
    #[must_use]
    pub const fn count(&self) -> u8 {
        self.active_mask().count_ones() as u8
    }

    /// Evaluates this frontier strictly through `Lv.0` [`PublicShadowFrame`].
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::ShadowFrame`] if any `Lv.0` invariant fails.
    #[inline]
    pub fn evaluate_lv0(&self) -> Result<PublicShadowVerdict, ShadowSearchError> {
        let mut branches = [ShadowBranch::inactive(); SHADOW_MAX_BRANCHES];
        for i in 0..SHADOW_MAX_BRANCHES {
            if let Some(c) = self.slots[i] {
                branches[i] = c.as_lv0_branch(0);
            }
        }
        let frame = PublicShadowFrame::try_new(branches, self.active_mask(), self.required_mask)?;
        Ok(frame.select_best())
    }
}

/// Confined-zone surviving frontier of at most `4` candidates (Move-only, redacted `Debug`,
/// `EA-04` zero-scrubbed on `Drop`, zero conversion into [`PublicFrontier`]).
pub struct ConfinedFrontier {
    slots: [Option<FrontierCandidate>; SHADOW_MAX_BRANCHES],
    required_mask: u8,
}

impl ConfinedFrontier {
    /// Borrows the fixed 4-slot confined frontier array.
    #[inline(always)]
    #[must_use]
    pub const fn slots(&self) -> &[Option<FrontierCandidate>; SHADOW_MAX_BRANCHES] {
        &self.slots
    }

    /// Returns the 4-bit active candidate mask (`0x00..=0x0F`).
    #[inline(always)]
    #[must_use]
    pub const fn active_mask(&self) -> u8 {
        let mut mask = 0u8;
        let mut i = 0usize;
        while i < SHADOW_MAX_BRANCHES {
            if self.slots[i].is_some() {
                mask |= 1u8 << i;
            }
            i += 1;
        }
        mask
    }

    /// Returns the 4-bit `required_mask` of security guard slots in this frontier.
    #[inline(always)]
    #[must_use]
    pub const fn required_mask(&self) -> u8 {
        self.required_mask
    }

    /// Returns the count of populated frontier slots (`0..=4`).
    #[inline(always)]
    #[must_use]
    pub const fn count(&self) -> u8 {
        self.active_mask().count_ones() as u8
    }

    /// Evaluates this frontier strictly through `Lv.0` [`ConfinedShadowFrame::eval_ref`] without
    /// staging a by-value frame copy and scrubs the temporary branch buffer before returning.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::ShadowFrame`] if any `Lv.0` invariant fails.
    #[inline]
    pub fn evaluate_lv0(&self) -> Result<ConfinedShadowVerdict, ShadowSearchError> {
        let mut branches = [ShadowBranch::inactive(); SHADOW_MAX_BRANCHES];
        for i in 0..SHADOW_MAX_BRANCHES {
            if let Some(c) = self.slots[i] {
                let flag = if c.signal.is_confidential() {
                    SHADOW_BRANCH_FLAG_CONFINED
                } else {
                    0
                };
                branches[i] = c.as_lv0_branch(flag);
            }
        }
        let res = ConfinedShadowFrame::eval_ref(&branches, self.active_mask(), self.required_mask)
            .map_err(ShadowSearchError::from);
        scrub_slice_in_place(&mut branches, ShadowBranch::inactive());
        res
    }
}

impl Drop for ConfinedFrontier {
    fn drop(&mut self) {
        // Overwrite the full `Some(FrontierCandidate)` payload memory first so release
        // builds cannot skip payload zeroization by clearing only the `Option` discriminant.
        zero_scrub(&mut self.slots, Some(FrontierCandidate::zeroed()));
        zero_scrub(&mut self.slots, None);
        scrub_slot_in_place(&mut self.required_mask, 0);
    }
}

impl fmt::Debug for ConfinedFrontier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedFrontier([REDACTED])")
    }
}

#[inline(always)]
const fn lacuna_rank(lacuna: Lacuna) -> u8 {
    match lacuna {
        Lacuna::Interior => 3,
        Lacuna::Exterior => 2,
        Lacuna::Unobserved => 1,
        Lacuna::Undefined => 0,
    }
}

#[inline(always)]
const fn candidate_outranks(a: &TreeNodeRecord, b: &TreeNodeRecord) -> bool {
    let ra = lacuna_rank(a.lacuna);
    let rb = lacuna_rank(b.lacuna);
    if ra != rb {
        return ra > rb;
    }
    if a.effective_cost != b.effective_cost {
        return a.effective_cost < b.effective_cost;
    }
    a.id.raw() < b.id.raw()
}

struct ExpandZoneCfg {
    budget: ExpansionBudget,
    constraint: Option<SealedConstraintHandle>,
    confined_zone: bool,
}

fn expand_child_inner(
    nodes: &mut [TreeNodeRecord],
    len: &mut u16,
    cfg: ExpandZoneCfg,
    parent: NodeId,
    slot_index: u8,
    spec: &LocalFrameSpec,
    provider: &dyn ContextProvider,
) -> Result<NodeId, ShadowSearchError> {
    let ExpandZoneCfg {
        budget,
        constraint,
        confined_zone,
    } = cfg;
    if spec.is_vetoed && spec.is_masked {
        return Err(ShadowSearchError::ShadowFrame(
            liminika_liminal::ShadowError::ConflictingBranchFlags,
        ));
    }
    if !confined_zone && spec.signal.is_confidential() {
        return Err(ShadowSearchError::ZoneContamination);
    }
    let parent_idx = parent.raw() as usize;
    if parent_idx >= (*len as usize) || slot_index >= budget.width {
        return Err(ShadowSearchError::InvalidParentNode);
    }
    let parent_rec = nodes[parent_idx];
    if !parent_rec.prune_reason.is_active() {
        return Err(ShadowSearchError::InvalidParentNode);
    }
    if parent_rec.children[slot_index as usize] != EMPTY_CHILD_SLOT {
        return Err(ShadowSearchError::InvalidParentNode);
    }
    if parent_rec.depth >= budget.depth {
        return Err(ShadowSearchError::DepthLimitReached);
    }
    if *len >= budget.max_nodes || (*len as usize) >= SHADOW_TREE_MAX_NODES {
        return Err(ShadowSearchError::NodeBudgetExhausted);
    }

    let (initial_lacuna, _) = spec.signal.classify(budget.eps_interior_q7)?;
    let injected = if initial_lacuna == Lacuna::Unobserved && !spec.is_masked && !spec.is_vetoed {
        let query = ContextInjectionQuery {
            parent_lineage: parent_rec.lineage,
            slot_index,
            locality_sig: spec.signal.locality_sig,
            scope_masks: spec.scope_masks,
            remaining_nodes: budget.max_nodes.saturating_sub(*len),
            constraint_handle_id: constraint.map_or(0, SealedConstraintHandle::handle_id),
            confined_zone,
        };
        provider.provide_context(&query)
    } else {
        None
    };

    if let Some(ctx) = injected {
        if !ctx.resolved_signal.is_structurally_valid() {
            return Err(ShadowSearchError::InvalidSignal);
        }
        if !confined_zone && ctx.resolved_signal.is_confidential() {
            return Err(ShadowSearchError::ZoneContamination);
        }
    }

    let (scope, eff_signal, effective_cost, ctx_digest) = spec.compose_with(injected);
    if !confined_zone && eff_signal.is_confidential() {
        return Err(ShadowSearchError::ZoneContamination);
    }
    let (mut lacuna, _) = eff_signal.classify(budget.eps_interior_q7)?;
    if spec.weak_evidence && lacuna.observed() {
        // Weak/ungrounded evidence demotes cleanly to Unobserved (never abuses VETOED).
        lacuna = Lacuna::Unobserved;
    }

    let lineage = parent_rec
        .lineage
        .extend(slot_index, ctx_digest, eff_signal.locality_sig)?;

    let prune_reason = if lacuna == Lacuna::Undefined {
        PruneReason::UndefinedFault
    } else if spec.is_vetoed {
        PruneReason::SecurityVeto
    } else if spec.is_masked {
        PruneReason::MaskedExcluded
    } else {
        PruneReason::Active
    };

    let child_id = NodeId(*len);
    let child_idx = *len as usize;
    nodes[child_idx] = TreeNodeRecord {
        id: child_id,
        parent: Some(parent),
        slot_index,
        depth: parent_rec.depth + 1,
        lineage,
        scope,
        signal: eff_signal,
        lacuna,
        effective_cost,
        prune_reason,
        is_required_guard: spec.is_required_guard,
        is_vetoed: spec.is_vetoed,
        is_masked: spec.is_masked,
        context_injected: ctx_digest.is_some(),
        child_count: 0,
        children: [EMPTY_CHILD_SLOT; 4],
    };
    nodes[parent_idx].children[slot_index as usize] = child_id.raw();
    nodes[parent_idx].child_count += 1;
    *len += 1;
    Ok(child_id)
}

fn extract_frontier_slots(
    nodes: &[TreeNodeRecord],
    len: u16,
    max_width: u8,
) -> ([Option<FrontierCandidate>; SHADOW_MAX_BRANCHES], u8) {
    let mut leaves: [Option<usize>; SHADOW_TREE_MAX_NODES] = [None; SHADOW_TREE_MAX_NODES];
    let mut leaf_count = 0usize;
    let mut rejected_leaves: [Option<usize>; SHADOW_TREE_MAX_NODES] = [None; SHADOW_TREE_MAX_NODES];
    let mut rejected_leaf_count = 0usize;

    // Collect terminal nodes: active/masked leaves, plus any required guard node that
    // faulted/vetoed so Lv.0 required_mask non-fallback enforcement remains airtight.
    for (i, n) in nodes.iter().enumerate().take(len as usize) {
        let is_leaf = n.child_count == 0;
        let is_rejected = matches!(
            n.prune_reason,
            PruneReason::UndefinedFault | PruneReason::SecurityVeto
        );
        let is_required_rejected = n.is_required_guard && is_rejected;
        let is_eligible_leaf = is_leaf
            && matches!(
                n.prune_reason,
                PruneReason::Active | PruneReason::MaskedExcluded
            );
        if is_eligible_leaf || is_required_rejected {
            leaves[leaf_count] = Some(i);
            leaf_count += 1;
        } else if is_leaf && is_rejected {
            rejected_leaves[rejected_leaf_count] = Some(i);
            rejected_leaf_count += 1;
        }
    }

    // If every leaf was rejected by UndefinedFault/SecurityVeto (zero active/masked
    // leaves), surface those rejected leaves rather than collapsing to an empty Skip frontier
    // with `why_rejected_mask == 0`.
    if leaf_count == 0 && rejected_leaf_count > 0 {
        leaves[..rejected_leaf_count].copy_from_slice(&rejected_leaves[..rejected_leaf_count]);
        leaf_count = rejected_leaf_count;
    }

    // Insertion-sort leaf indices deterministically: required faulted/vetoed guards first (never
    // masked guards), then active leaves by total order, then masked leaves last.
    let mut a = 1usize;
    while a < leaf_count {
        let key = leaves[a];
        let mut b = a;
        while b > 0 {
            let (Some(prev_idx), Some(key_idx)) = (leaves[b - 1], key) else {
                break;
            };
            let prev = &nodes[prev_idx];
            let curr = &nodes[key_idx];
            let curr_better = {
                let c_req_fail = curr.is_required_guard
                    && matches!(
                        curr.prune_reason,
                        PruneReason::UndefinedFault | PruneReason::SecurityVeto
                    );
                let p_req_fail = prev.is_required_guard
                    && matches!(
                        prev.prune_reason,
                        PruneReason::UndefinedFault | PruneReason::SecurityVeto
                    );
                if c_req_fail != p_req_fail {
                    c_req_fail
                } else if curr.is_masked != prev.is_masked {
                    !curr.is_masked
                } else {
                    candidate_outranks(curr, prev)
                }
            };
            if curr_better {
                leaves[b] = leaves[b - 1];
                b -= 1;
            } else {
                break;
            }
        }
        leaves[b] = key;
        a += 1;
    }

    let limit = (max_width as usize)
        .min(SHADOW_MAX_BRANCHES)
        .min(leaf_count);
    let mut slots = [None; SHADOW_MAX_BRANCHES];
    let mut required_mask = 0u8;
    for s in 0..limit {
        if let Some(idx) = leaves[s] {
            let n = &nodes[idx];
            slots[s] = Some(FrontierCandidate::from_node(n));
            if n.is_required_guard {
                required_mask |= 1u8 << s;
            }
        }
    }
    (slots, required_mask)
}

/// Public-zone bounded autonomous `Shadow` search tree (`Send + Sync`, `0` confidential state).
///
/// Rejects any confidential/local-only/no-egress signal, context frame, or constraint handle
/// fail-closed with [`ShadowSearchError::ZoneContamination`]. May escalate irreversibly into a
/// [`ConfinedShadowTree`] by value via [`Self::promote_to_confined`], scrubbing its own buffer
/// before returning.
#[derive(Debug)]
pub struct PublicShadowTree {
    nodes: Box<[TreeNodeRecord]>,
    len: u16,
    budget: ExpansionBudget,
    constraint: Option<SealedConstraintHandle>,
}

impl PublicShadowTree {
    /// Creates a new public-zone search tree rooted at `root_spec`.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::InvalidBudget`] on invalid budget,
    /// [`ShadowSearchError::ZoneContamination`] if `root_spec` or `constraint` is confidential,
    /// or [`ShadowSearchError::InvalidSignal`] on malformed signal bounds.
    pub fn try_new(
        budget: ExpansionBudget,
        root_spec: &LocalFrameSpec,
        constraint: Option<SealedConstraintHandle>,
    ) -> Result<Self, ShadowSearchError> {
        budget.validate()?;
        if root_spec.signal.is_confidential()
            || constraint.is_some_and(SealedConstraintHandle::is_confined)
        {
            return Err(ShadowSearchError::ZoneContamination);
        }
        if root_spec.is_vetoed && root_spec.is_masked {
            return Err(ShadowSearchError::ShadowFrame(
                liminika_liminal::ShadowError::ConflictingBranchFlags,
            ));
        }
        let composed =
            ComposedLocalFrame::compose_root(root_spec, constraint, budget.eps_interior_q7)?;
        let prune_reason = if composed.lacuna == Lacuna::Undefined {
            PruneReason::UndefinedFault
        } else if root_spec.is_vetoed {
            PruneReason::SecurityVeto
        } else if root_spec.is_masked {
            PruneReason::MaskedExcluded
        } else {
            PruneReason::Active
        };
        let mut nodes = alloc_boxed_tree_nodes();
        nodes[0] = TreeNodeRecord {
            id: NodeId::ROOT,
            parent: None,
            slot_index: 0,
            depth: 0,
            lineage: composed.lineage,
            scope: composed.scope,
            signal: composed.signal,
            lacuna: composed.lacuna,
            effective_cost: composed.effective_cost,
            prune_reason,
            is_required_guard: root_spec.is_required_guard,
            is_vetoed: root_spec.is_vetoed,
            is_masked: root_spec.is_masked,
            context_injected: false,
            child_count: 0,
            children: [EMPTY_CHILD_SLOT; 4],
        };
        Ok(Self {
            nodes,
            len: 1,
            budget,
            constraint,
        })
    }

    /// Returns the active [`ExpansionBudget`].
    #[inline(always)]
    #[must_use]
    pub const fn budget(&self) -> ExpansionBudget {
        self.budget
    }

    /// Returns the total number of recorded nodes (`1..=85`).
    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> u16 {
        self.len
    }

    /// Returns `true` iff this tree contains zero nodes (always `false` after construction).
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Borrows a node record by [`NodeId`].
    #[inline(always)]
    #[must_use]
    pub fn node(&self, id: NodeId) -> Option<&TreeNodeRecord> {
        let idx = id.raw() as usize;
        if idx < (self.len as usize) {
            Some(&self.nodes[idx])
        } else {
            None
        }
    }

    /// Expands one child slot (`0..budget.width`) under `parent`, invoking `provider`
    /// synchronously if the candidate classifies as [`Lacuna::Unobserved`].
    ///
    /// # Errors
    /// Returns [`ShadowSearchError`] fail-closed with zero tree mutation on zone contamination,
    /// depth/node overflow, invalid parent/slot, or malformed signal.
    pub fn expand_child(
        &mut self,
        parent: NodeId,
        slot_index: u8,
        spec: &LocalFrameSpec,
        provider: &dyn ContextProvider,
    ) -> Result<NodeId, ShadowSearchError> {
        expand_child_inner(
            &mut self.nodes,
            &mut self.len,
            ExpandZoneCfg {
                budget: self.budget,
                constraint: self.constraint,
                confined_zone: false,
            },
            parent,
            slot_index,
            spec,
            provider,
        )
    }

    /// Evaluates the direct children of `parent` via pure `Lv.0` [`PublicShadowFrame`] and marks
    /// any non-winning active children when `prune_non_winners` is `true`.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::InvalidParentNode`] if `parent` is out of bounds or
    /// [`ShadowSearchError::ShadowFrame`] on `Lv.0` validation failure.
    pub fn evaluate_children_lv0(
        &mut self,
        parent: NodeId,
        prune_non_winners: bool,
    ) -> Result<PublicShadowVerdict, ShadowSearchError> {
        let parent_idx = parent.raw() as usize;
        if parent_idx >= (self.len as usize) {
            return Err(ShadowSearchError::InvalidParentNode);
        }
        let child_slots = self.nodes[parent_idx].children;
        let mut branches = [ShadowBranch::inactive(); SHADOW_MAX_BRANCHES];
        let mut active_mask = 0u8;
        let mut required_mask = 0u8;
        for s in 0..SHADOW_MAX_BRANCHES {
            let cid = child_slots[s];
            if cid != EMPTY_CHILD_SLOT {
                let child = &self.nodes[cid as usize];
                // Never resurrect nodes already pruned by BudgetCutoff or OutrankedByLv0.
                if matches!(
                    child.prune_reason,
                    PruneReason::BudgetCutoff | PruneReason::OutrankedByLv0
                ) {
                    continue;
                }
                branches[s] = child.as_lv0_branch(0);
                active_mask |= 1u8 << s;
                if child.is_required_guard {
                    required_mask |= 1u8 << s;
                }
            }
        }
        let frame = PublicShadowFrame::try_new(branches, active_mask, required_mask)?;
        let verdict = frame.select_best();
        if prune_non_winners {
            for (s, &cid) in child_slots.iter().enumerate() {
                if cid == EMPTY_CHILD_SLOT {
                    continue;
                }
                let is_winner = verdict.selected_slot() == Some(s as u8);
                let rec = &mut self.nodes[cid as usize];
                if !is_winner && rec.prune_reason.is_active() {
                    rec.prune_reason = PruneReason::OutrankedByLv0;
                }
            }
        }
        Ok(verdict)
    }

    /// Marks an active node as pruned by budget cutoff.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::InvalidParentNode`] if `id` is out of bounds.
    pub fn mark_budget_cutoff(&mut self, id: NodeId) -> Result<(), ShadowSearchError> {
        let idx = id.raw() as usize;
        if idx >= (self.len as usize) {
            return Err(ShadowSearchError::InvalidParentNode);
        }
        if self.nodes[idx].prune_reason.is_active() {
            self.nodes[idx].prune_reason = PruneReason::BudgetCutoff;
        }
        Ok(())
    }

    /// Extracts the final surviving width-4 [`PublicFrontier`] for continuation planning or
    /// single-commit `Runtime::step_shadow_public` execution.
    #[must_use]
    pub fn extract_frontier(&self) -> PublicFrontier {
        let (slots, required_mask) =
            extract_frontier_slots(&self.nodes, self.len, self.budget.width);
        PublicFrontier {
            slots,
            required_mask,
        }
    }

    /// Scans recorded public nodes without allocation to summarize expansion, pruning, depth,
    /// external context injection, and hard veto counts for hot-path public telemetry.
    #[inline]
    #[must_use]
    pub(crate) fn scan_public_telemetry_stats(&self) -> (u16, u16, u8, bool, bool) {
        let mut pruned_nodes = 0u16;
        let mut max_depth = 0u8;
        let mut any_context_injected = false;
        let mut any_security_veto = false;
        for rec in self.nodes.iter().take(self.len as usize) {
            if !rec.prune_reason.is_active() {
                pruned_nodes = pruned_nodes.saturating_add(1);
            }
            if rec.depth > max_depth {
                max_depth = rec.depth;
            }
            if rec.context_injected {
                any_context_injected = true;
            }
            if rec.is_vetoed || rec.prune_reason == PruneReason::SecurityVeto {
                any_security_veto = true;
            }
        }
        (
            self.len,
            pruned_nodes,
            max_depth,
            any_context_injected,
            any_security_veto,
        )
    }

    /// Irreversibly escalates this public tree into a [`ConfinedShadowTree`] by value:
    /// - Consumes `self` so the public handle cannot be reused after escalation.
    /// - Downgrades the active [`ExpansionBudget`] to conservative non-cached `Confined` bounds.
    /// - Scrubs the consumed public buffer immediately after transfer.
    #[must_use]
    pub fn promote_to_confined(mut self) -> ConfinedShadowTree {
        let mut confined_nodes = alloc_boxed_tree_nodes();
        confined_nodes[..(self.len as usize)].copy_from_slice(&self.nodes[..(self.len as usize)]);
        let len = self.len;
        let mut budget = self.budget.downgrade_for_confined();
        // Keep `len <= budget.max_nodes` invariant intact while blocking further
        // expansion beyond the downgraded cap (`*len >= budget.max_nodes`).
        if len > budget.max_nodes {
            budget.max_nodes = len.min(SHADOW_TREE_MAX_NODES as u16);
        }
        let constraint = self.constraint;
        zero_scrub(&mut self.nodes, TreeNodeRecord::zeroed());
        scrub_slot_in_place(&mut self.len, 0);
        scrub_option_in_place(
            &mut self.constraint,
            SealedConstraintHandle::zeroed_for_scrub(),
        );
        ConfinedShadowTree {
            nodes: confined_nodes,
            len,
            budget,
            constraint,
        }
    }
}

/// Confined-zone bounded autonomous `Shadow` search tree (`Send + Sync`, Move-only, redacted
/// `Debug`, `EA-04` full-buffer `Drop` scrubbing, zero downgrade path to [`PublicShadowTree`]).
pub struct ConfinedShadowTree {
    nodes: Box<[TreeNodeRecord]>,
    len: u16,
    budget: ExpansionBudget,
    constraint: Option<SealedConstraintHandle>,
}

impl ConfinedShadowTree {
    /// Creates a new confined-zone search tree rooted at `root_spec`, automatically enforcing
    /// conservative `Confined` non-cached budget caps (`SharedSingleSlot`).
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::InvalidBudget`] or [`ShadowSearchError::InvalidSignal`] on
    /// malformed input.
    pub fn try_new(
        budget: ExpansionBudget,
        root_spec: &LocalFrameSpec,
        constraint: Option<SealedConstraintHandle>,
    ) -> Result<Self, ShadowSearchError> {
        budget.validate()?;
        if root_spec.is_vetoed && root_spec.is_masked {
            return Err(ShadowSearchError::ShadowFrame(
                liminika_liminal::ShadowError::ConflictingBranchFlags,
            ));
        }
        let conf_budget = if budget.confined_degraded {
            budget
        } else {
            budget.downgrade_for_confined()
        };
        conf_budget.validate()?;
        let composed =
            ComposedLocalFrame::compose_root(root_spec, constraint, conf_budget.eps_interior_q7)?;
        let prune_reason = if composed.lacuna == Lacuna::Undefined {
            PruneReason::UndefinedFault
        } else if root_spec.is_vetoed {
            PruneReason::SecurityVeto
        } else if root_spec.is_masked {
            PruneReason::MaskedExcluded
        } else {
            PruneReason::Active
        };
        let mut nodes = alloc_boxed_tree_nodes();
        nodes[0] = TreeNodeRecord {
            id: NodeId::ROOT,
            parent: None,
            slot_index: 0,
            depth: 0,
            lineage: composed.lineage,
            scope: composed.scope,
            signal: composed.signal,
            lacuna: composed.lacuna,
            effective_cost: composed.effective_cost,
            prune_reason,
            is_required_guard: root_spec.is_required_guard,
            is_vetoed: root_spec.is_vetoed,
            is_masked: root_spec.is_masked,
            context_injected: false,
            child_count: 0,
            children: [EMPTY_CHILD_SLOT; 4],
        };
        Ok(Self {
            nodes,
            len: 1,
            budget: conf_budget,
            constraint,
        })
    }

    /// Returns the active downgraded `Confined` [`ExpansionBudget`].
    #[inline(always)]
    #[must_use]
    pub const fn budget(&self) -> ExpansionBudget {
        self.budget
    }

    /// Returns the total number of recorded nodes (`1..=85`).
    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> u16 {
        self.len
    }

    /// Returns `true` iff this tree contains zero nodes.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Expands one child slot under `parent` inside the confined zone.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError`] fail-closed with zero mutation on depth/node overflow,
    /// invalid parent/slot, or malformed signal.
    pub fn expand_child(
        &mut self,
        parent: NodeId,
        slot_index: u8,
        spec: &LocalFrameSpec,
        provider: &dyn ContextProvider,
    ) -> Result<NodeId, ShadowSearchError> {
        expand_child_inner(
            &mut self.nodes,
            &mut self.len,
            ExpandZoneCfg {
                budget: self.budget,
                constraint: self.constraint,
                confined_zone: true,
            },
            parent,
            slot_index,
            spec,
            provider,
        )
    }

    /// Evaluates the direct children of `parent` strictly via `Lv.0` [`ConfinedShadowFrame`].
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::InvalidParentNode`] if `parent` is out of bounds or
    /// [`ShadowSearchError::ShadowFrame`] on `Lv.0` validation failure.
    pub fn evaluate_children_lv0(
        &mut self,
        parent: NodeId,
        prune_non_winners: bool,
    ) -> Result<ConfinedShadowVerdict, ShadowSearchError> {
        let parent_idx = parent.raw() as usize;
        if parent_idx >= (self.len as usize) {
            return Err(ShadowSearchError::InvalidParentNode);
        }
        let child_slots = self.nodes[parent_idx].children;
        let mut branches = [ShadowBranch::inactive(); SHADOW_MAX_BRANCHES];
        let mut active_mask = 0u8;
        let mut required_mask = 0u8;
        for s in 0..SHADOW_MAX_BRANCHES {
            let cid = child_slots[s];
            if cid != EMPTY_CHILD_SLOT {
                let child = &self.nodes[cid as usize];
                if matches!(
                    child.prune_reason,
                    PruneReason::BudgetCutoff | PruneReason::OutrankedByLv0
                ) {
                    continue;
                }
                let cflag = if child.signal.is_confidential() {
                    SHADOW_BRANCH_FLAG_CONFINED
                } else {
                    0
                };
                branches[s] = child.as_lv0_branch(cflag);
                active_mask |= 1u8 << s;
                if child.is_required_guard {
                    required_mask |= 1u8 << s;
                }
            }
        }
        let eval = ConfinedShadowFrame::eval_ref(&branches, active_mask, required_mask);
        scrub_slice_in_place(&mut branches, ShadowBranch::inactive());
        let verdict = eval?;
        if prune_non_winners {
            for (s, &cid) in child_slots.iter().enumerate() {
                if cid == EMPTY_CHILD_SLOT {
                    continue;
                }
                let is_winner = verdict.selected_slot() == Some(s as u8);
                let rec = &mut self.nodes[cid as usize];
                if !is_winner && rec.prune_reason.is_active() {
                    rec.prune_reason = PruneReason::OutrankedByLv0;
                }
            }
        }
        Ok(verdict)
    }

    /// Extracts the final surviving [`ConfinedFrontier`] for continuation planning or single-commit
    /// `Runtime::step_shadow_confined` execution.
    #[must_use]
    pub fn extract_frontier(&self) -> ConfinedFrontier {
        let (slots, required_mask) =
            extract_frontier_slots(&self.nodes, self.len, self.budget.width);
        ConfinedFrontier {
            slots,
            required_mask,
        }
    }

    /// Explicitly scrubs every slot in this confined tree's backing storage in place.
    #[cfg(test)]
    pub(crate) fn scrub_and_inspect_zeroed(&mut self) -> bool {
        zero_scrub(&mut self.nodes, TreeNodeRecord::zeroed());
        scrub_slot_in_place(&mut self.len, 0);
        scrub_option_in_place(
            &mut self.constraint,
            SealedConstraintHandle::zeroed_for_scrub(),
        );
        self.nodes.iter().all(|n| {
            n.signal.locality_sig == 0 && n.effective_cost == 0 && n.signal.policy_tag == 0
        })
    }
}

impl Drop for ConfinedShadowTree {
    fn drop(&mut self) {
        zero_scrub(&mut self.nodes, TreeNodeRecord::zeroed());
        scrub_slot_in_place(&mut self.len, 0);
        scrub_slot_in_place(
            &mut self.budget,
            ExpansionBudget {
                width: 0,
                depth: 0,
                max_nodes: 0,
                max_chunks: 0,
                slot_strategy: SlotStrategy::SharedSingleSlot,
                early_stop_margin: 0,
                eps_interior_q7: 0,
                confined_degraded: false,
            },
        );
        scrub_option_in_place(
            &mut self.constraint,
            SealedConstraintHandle::zeroed_for_scrub(),
        );
    }
}

impl fmt::Debug for ConfinedShadowTree {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedShadowTree([REDACTED])")
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PublicShadowTree>();
    assert_send_sync::<ConfinedShadowTree>();
    assert_send_sync::<PublicFrontier>();
    assert_send_sync::<ConfinedFrontier>();
    assert!(SHADOW_TREE_MAX_WIDTH as usize == SHADOW_MAX_BRANCHES);
};
