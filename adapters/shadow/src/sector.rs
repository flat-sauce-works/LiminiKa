// name: adapters/shadow/src/sector.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Width-4 x depth-4 `Sector` 4-Tree (maximum `4^4 = 256` leaves, fixed-capacity boxed storage)
//! and fixed-capacity `FoldRecord` rings with strict `Public` / `Confined` zone separation,
//! compile-time `InExecution` read-view immutability, `OutOfExecution`-only structural split/merge
//! (`> 4` / `<= 2`), and `EA-04` full-buffer `Drop` scrubbing (`0 float`, `0` OS I/O, WASM).
//!
//! 1. [`ConfinedSectorTree`] cannot be passed where [`PublicSectorTree`] is required (`E0308`):
//!
//! ```compile_fail,E0308
//! use liminika_shadow::{ConfinedSectorTree, PublicSectorTree};
//!
//! fn needs_public(_tree: PublicSectorTree) {}
//!
//! let confined = ConfinedSectorTree::new();
//! needs_public(confined);
//! ```
//!
//! 2. [`ConfinedSectorTree`] and [`ConfinedFoldLog`] expose no `Clone` (`E0599`):
//!
//! ```compile_fail,E0599
//! use liminika_shadow::ConfinedFoldLog;
//!
//! let log = ConfinedFoldLog::new();
//! let _dup = log.clone();
//! ```
//!
//! 3. Holding an `InExecution` read view blocks `OutOfExecution` rebalance at compile time
//!    (`E0502`):
//!
//! ```compile_fail,E0502
//! use liminika_shadow::PublicSectorTree;
//!
//! let mut tree = PublicSectorTree::new();
//! let view = tree.in_execution_view();
//! let _ = tree.rebalance_out_of_execution();
//! let _ = view.active_leaves();
//! ```

use core::fmt;

use liminika_liminal::{Lacuna, MAX_PATH_DEPTH, SHADOW_MAX_BRANCHES};

use crate::error::ShadowSearchError;
use crate::lineage::RouteLineage;

/// Branching width of every internal node in the `Sector` 4-Tree (`4`).
pub const SECTOR_MAX_WIDTH: u8 = SHADOW_MAX_BRANCHES as u8;

/// Maximum depth of the `Sector` 4-Tree (`4`, yielding at most `4^4 = 256` leaves).
pub const SECTOR_MAX_DEPTH: u8 = MAX_PATH_DEPTH as u8;

/// Total fixed node pool capacity for a full width-4 x depth-4 4-Tree (`1 + 4 + 16 + 64 + 256`).
pub const SECTOR_MAX_NODES: usize = 341;

/// Maximum entries buffered inside one leaf before `OutOfExecution` split (`8`).
pub const SECTOR_LEAF_CAP: usize = 8;

/// Entry count strictly above which a non-max-depth leaf splits during `OutOfExecution` (`> 4`).
pub const SECTOR_SPLIT_THRESHOLD: u8 = 4;

/// Combined child-leaf entry count at or below which four leaf siblings merge during
/// `OutOfExecution` (`<= 2`).
pub const SECTOR_MERGE_THRESHOLD: u8 = 2;

/// Fixed capacity of [`PublicFoldLog`] and [`ConfinedFoldLog`] rings (`32` entries).
pub const FOLD_RING_CAPACITY: usize = 32;

const EMPTY_NODE_IDX: u16 = u16::MAX;
const ROOT_NODE_IDX: usize = 0;

/// Fixed-width 4-Tree coordinate (`depth <= 4`, slot digits `0..=3`, trailing zeros enforced).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct SectorCoord {
    depth: u8,
    slots: [u8; 4],
}

impl SectorCoord {
    /// Root coordinate at depth `0`.
    pub const ROOT: Self = Self {
        depth: 0,
        slots: [0; 4],
    };

    /// Constructs a validated [`SectorCoord`], rejecting `depth > 4`, any active slot `>= 4`, or
    /// any non-zero trailing slot beyond `depth`.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::InvalidSectorCoord`] on out-of-range coordinates.
    #[inline]
    pub const fn try_new(depth: u8, slots: [u8; 4]) -> Result<Self, ShadowSearchError> {
        if depth > SECTOR_MAX_DEPTH {
            return Err(ShadowSearchError::InvalidSectorCoord);
        }
        let mut i = 0usize;
        while i < 4 {
            if i < (depth as usize) {
                if slots[i] >= SECTOR_MAX_WIDTH {
                    return Err(ShadowSearchError::InvalidSectorCoord);
                }
            } else if slots[i] != 0 {
                return Err(ShadowSearchError::InvalidSectorCoord);
            }
            i += 1;
        }
        Ok(Self { depth, slots })
    }

    /// Projects a [`RouteLineage`] losslessly into its isomorphic [`SectorCoord`].
    #[inline(always)]
    #[must_use]
    pub const fn from_lineage(lineage: RouteLineage) -> Self {
        Self {
            depth: lineage.depth(),
            slots: lineage.slots(),
        }
    }

    /// Derives a fixed-width [`SectorCoord`] of `depth` (`0..=4`) from a 32-bit key digest.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::InvalidSectorCoord`] when `depth > 4`.
    #[inline]
    pub const fn from_digest(key_digest: u32, depth: u8) -> Result<Self, ShadowSearchError> {
        if depth > SECTOR_MAX_DEPTH {
            return Err(ShadowSearchError::InvalidSectorCoord);
        }
        let mut slots = [0u8; 4];
        let mut i = 0usize;
        while i < (depth as usize) {
            slots[i] = ((key_digest >> (i * 2)) & 0x03) as u8;
            i += 1;
        }
        Ok(Self { depth, slots })
    }

    /// Appends one child slot (`0..=3`) below `self`.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::InvalidSectorCoord`] when `slot >= 4` or `depth >= 4`.
    #[inline]
    pub const fn child(mut self, slot: u8) -> Result<Self, ShadowSearchError> {
        if slot >= SECTOR_MAX_WIDTH || self.depth >= SECTOR_MAX_DEPTH {
            return Err(ShadowSearchError::InvalidSectorCoord);
        }
        self.slots[self.depth as usize] = slot;
        self.depth += 1;
        Ok(self)
    }

    /// Returns the active coordinate depth (`0..=4`).
    #[inline(always)]
    #[must_use]
    pub const fn depth(self) -> u8 {
        self.depth
    }

    /// Returns the fixed 4-slot coordinate digits (`0..=3` for `0..depth`, `0` thereafter).
    #[inline(always)]
    #[must_use]
    pub const fn slots(self) -> [u8; 4] {
        self.slots
    }

    /// Packs the 4-level slot digits into an 8-bit routing address (`2` bits per depth `0..4`).
    #[inline(always)]
    #[must_use]
    pub const fn routing_bits(self) -> u8 {
        (self.slots[0] & 0x03)
            | ((self.slots[1] & 0x03) << 2)
            | ((self.slots[2] & 0x03) << 4)
            | ((self.slots[3] & 0x03) << 6)
    }
}

/// Fixed-width leaf entry stored in a `Sector` 4-Tree (`0` raw text, 32/64-bit invariant).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SectorEntry {
    /// Fixed-width 32-bit key digest identifying this entry.
    pub key_digest: u32,
    /// Packed 8-bit 4-level routing digits (`2` bits per depth `0..4`, each digit in `0..=3`).
    pub routing_bits: u8,
    /// Pure-integer cost metric observed for this entry.
    pub cost: u32,
    /// Associated `Lv.0` [`Lacuna`] classification.
    pub lacuna: Lacuna,
    /// Monotonic logical fold epoch (`u32`).
    pub fold_epoch: u32,
}

impl SectorEntry {
    /// Zeroed inert entry for deterministic initialization and `EA-04` memory scrubbing.
    pub const ZEROED: Self = Self {
        key_digest: 0,
        routing_bits: 0,
        cost: 0,
        lacuna: Lacuna::Unobserved,
        fold_epoch: 0,
    };

    /// Constructs a [`SectorEntry`] whose 4-level routing bits are derived deterministically from
    /// `key_digest` (`key_digest as u8`).
    #[inline(always)]
    #[must_use]
    pub const fn from_digest(key_digest: u32, cost: u32, lacuna: Lacuna, fold_epoch: u32) -> Self {
        Self {
            key_digest,
            routing_bits: (key_digest & 0xFF) as u8,
            cost,
            lacuna,
            fold_epoch,
        }
    }

    #[inline(always)]
    const fn slot_at_depth(self, depth: u8) -> u8 {
        (self.routing_bits >> (depth * 2)) & 0x03
    }
}

/// Deterministic summary produced by `OutOfExecution` `Sector` 4-Tree rebalancing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SectorRebalanceReport {
    /// Number of leaf splits (`> 4` entries and `depth < 4`) executed.
    pub splits: u16,
    /// Number of sibling-quad merges (`<= 2` combined entries) executed.
    pub merges: u16,
    /// Number of depth-4 leaves currently holding `> 4` entries without exceeding the depth cap.
    pub depth_capped_leaves: u16,
    /// Active leaf count after rebalancing (`1..=256`).
    pub active_leaves: u16,
    /// Total allocated node count after rebalancing (`1..=341`).
    pub active_nodes: u16,
}

/// Read-only snapshot of a resolved leaf during `InExecution` lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SectorLeafSnapshot {
    /// Coordinate of the resolved leaf (`depth <= 4`).
    pub coord: SectorCoord,
    /// Number of populated entries in `entries[0..entry_count]` (`0..=8`).
    pub entry_count: u8,
    /// Fixed-width leaf entries (`entries[entry_count..]` are [`SectorEntry::ZEROED`]).
    pub entries: [SectorEntry; SECTOR_LEAF_CAP],
}

#[derive(Debug, Clone, Copy)]
struct SectorNode {
    in_use: bool,
    is_leaf: bool,
    coord: SectorCoord,
    children: [u16; 4],
    entry_count: u8,
    entries: [SectorEntry; SECTOR_LEAF_CAP],
}

impl SectorNode {
    const EMPTY: Self = Self {
        in_use: false,
        is_leaf: true,
        coord: SectorCoord::ROOT,
        children: [EMPTY_NODE_IDX; 4],
        entry_count: 0,
        entries: [SectorEntry::ZEROED; SECTOR_LEAF_CAP],
    };
}

fn alloc_boxed_sector_nodes() -> Box<[SectorNode]> {
    let mut boxed = vec![SectorNode::EMPTY; SECTOR_MAX_NODES].into_boxed_slice();
    boxed[ROOT_NODE_IDX].in_use = true;
    boxed[ROOT_NODE_IDX].is_leaf = true;
    boxed[ROOT_NODE_IDX].coord = SectorCoord::ROOT;
    boxed
}

#[inline]
fn zero_scrub<T: Copy>(buf: &mut [T], zero_val: T) {
    for slot in buf.iter_mut() {
        *slot = zero_val;
    }
    let _ = core::hint::black_box(buf);
}

fn find_free_node_idx(nodes: &[SectorNode]) -> Option<u16> {
    let mut i = 1usize;
    while i < nodes.len() {
        if !nodes[i].in_use {
            return Some(i as u16);
        }
        i += 1;
    }
    None
}

fn count_tree_stats(nodes: &[SectorNode]) -> (u16, u16, u16) {
    let mut active_nodes = 0u16;
    let mut active_leaves = 0u16;
    let mut depth_capped = 0u16;
    for node in nodes.iter() {
        if !node.in_use {
            continue;
        }
        active_nodes += 1;
        if node.is_leaf {
            active_leaves += 1;
            if node.coord.depth() == SECTOR_MAX_DEPTH && node.entry_count > SECTOR_SPLIT_THRESHOLD {
                depth_capped += 1;
            }
        }
    }
    (active_nodes, active_leaves, depth_capped)
}

fn resolve_leaf_index(nodes: &[SectorNode], routing_bits: u8) -> usize {
    let mut cur = ROOT_NODE_IDX;
    loop {
        let node = &nodes[cur];
        if node.is_leaf || node.coord.depth() >= SECTOR_MAX_DEPTH {
            return cur;
        }
        let slot = ((routing_bits >> (node.coord.depth() * 2)) & 0x03) as usize;
        let next = node.children[slot];
        if next == EMPTY_NODE_IDX {
            return cur;
        }
        cur = next as usize;
    }
}

fn insert_entry_inner(
    nodes: &mut [SectorNode],
    entry: SectorEntry,
) -> Result<SectorCoord, ShadowSearchError> {
    let leaf_idx = resolve_leaf_index(nodes, entry.routing_bits);
    let leaf = &mut nodes[leaf_idx];
    let count = leaf.entry_count as usize;
    if count >= SECTOR_LEAF_CAP {
        return Err(ShadowSearchError::SectorCapacityExceeded);
    }
    leaf.entries[count] = entry;
    leaf.entry_count += 1;
    Ok(leaf.coord)
}

fn insert_or_evict_oldest_inner(
    nodes: &mut [SectorNode],
    entry: SectorEntry,
) -> (SectorCoord, Option<SectorEntry>) {
    let leaf_idx = resolve_leaf_index(nodes, entry.routing_bits);
    let leaf = &mut nodes[leaf_idx];
    let count = leaf.entry_count as usize;
    if count < SECTOR_LEAF_CAP {
        leaf.entries[count] = entry;
        leaf.entry_count += 1;
        return (leaf.coord, None);
    }
    let mut oldest_idx = 0usize;
    let mut oldest_epoch = leaf.entries[0].fold_epoch;
    let mut i = 1usize;
    while i < SECTOR_LEAF_CAP {
        if leaf.entries[i].fold_epoch < oldest_epoch {
            oldest_epoch = leaf.entries[i].fold_epoch;
            oldest_idx = i;
        }
        i += 1;
    }
    let evicted = leaf.entries[oldest_idx];
    leaf.entries[oldest_idx] = entry;
    (leaf.coord, Some(evicted))
}

fn split_leaf_node(nodes: &mut [SectorNode], leaf_idx: usize) -> Result<bool, ShadowSearchError> {
    let leaf_coord = nodes[leaf_idx].coord;
    let leaf_depth = leaf_coord.depth();
    if !nodes[leaf_idx].in_use
        || !nodes[leaf_idx].is_leaf
        || nodes[leaf_idx].entry_count <= SECTOR_SPLIT_THRESHOLD
        || leaf_depth >= SECTOR_MAX_DEPTH
    {
        return Ok(false);
    }

    // Reserve 4 free child slots atomically before mutating parent.
    let mut child_ids = [EMPTY_NODE_IDX; 4];
    for slot in 0..4usize {
        let Some(idx) = find_free_node_idx(nodes) else {
            for &prev in child_ids.iter().take(slot) {
                nodes[prev as usize] = SectorNode::EMPTY;
            }
            return Err(ShadowSearchError::SectorCapacityExceeded);
        };
        let child_coord = leaf_coord.child(slot as u8)?;
        nodes[idx as usize] = SectorNode {
            in_use: true,
            is_leaf: true,
            coord: child_coord,
            children: [EMPTY_NODE_IDX; 4],
            entry_count: 0,
            entries: [SectorEntry::ZEROED; SECTOR_LEAF_CAP],
        };
        child_ids[slot] = idx;
    }

    let old_count = nodes[leaf_idx].entry_count as usize;
    let old_entries = nodes[leaf_idx].entries;
    nodes[leaf_idx].is_leaf = false;
    nodes[leaf_idx].children = child_ids;
    nodes[leaf_idx].entry_count = 0;
    nodes[leaf_idx].entries = [SectorEntry::ZEROED; SECTOR_LEAF_CAP];

    for entry in old_entries.iter().take(old_count) {
        let s = entry.slot_at_depth(leaf_depth) as usize;
        let cid = child_ids[s] as usize;
        let c_cnt = nodes[cid].entry_count as usize;
        nodes[cid].entries[c_cnt] = *entry;
        nodes[cid].entry_count += 1;
    }
    Ok(true)
}

fn merge_subtree_bottom_up(nodes: &mut [SectorNode], idx: usize) -> u16 {
    if !nodes[idx].in_use || nodes[idx].is_leaf {
        return 0;
    }
    let children = nodes[idx].children;
    let mut merges = 0u16;
    for &cid in &children {
        if cid != EMPTY_NODE_IDX {
            merges += merge_subtree_bottom_up(nodes, cid as usize);
        }
    }
    // Merge iff all 4 children are active leaves and their combined entry count is <= 2.
    let mut combined = 0u16;
    for &cid in &children {
        if cid == EMPTY_NODE_IDX {
            return merges;
        }
        let c = &nodes[cid as usize];
        if !c.in_use || !c.is_leaf {
            return merges;
        }
        combined += u16::from(c.entry_count);
    }
    if combined > u16::from(SECTOR_MERGE_THRESHOLD) {
        return merges;
    }

    let mut merged_entries = [SectorEntry::ZEROED; SECTOR_LEAF_CAP];
    let mut out_len = 0usize;
    for &cid in &children {
        let c = &nodes[cid as usize];
        for &entry in c.entries.iter().take(c.entry_count as usize) {
            merged_entries[out_len] = entry;
            out_len += 1;
        }
        nodes[cid as usize] = SectorNode::EMPTY;
    }
    nodes[idx].is_leaf = true;
    nodes[idx].children = [EMPTY_NODE_IDX; 4];
    nodes[idx].entries = merged_entries;
    nodes[idx].entry_count = out_len as u8;
    merges + 1
}

fn rebalance_out_of_execution_inner(
    nodes: &mut [SectorNode],
) -> Result<SectorRebalanceReport, ShadowSearchError> {
    let mut splits = 0u16;
    // Bounded top-down split loop (at most SECTOR_MAX_DEPTH rounds).
    for _pass in 0..SECTOR_MAX_DEPTH {
        let mut progressed = false;
        for idx in 0..SECTOR_MAX_NODES {
            if nodes[idx].in_use
                && nodes[idx].is_leaf
                && nodes[idx].entry_count > SECTOR_SPLIT_THRESHOLD
                && nodes[idx].coord.depth() < SECTOR_MAX_DEPTH
                && split_leaf_node(nodes, idx)?
            {
                splits += 1;
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
    let merges = merge_subtree_bottom_up(nodes, ROOT_NODE_IDX);
    let (active_nodes, active_leaves, depth_capped_leaves) = count_tree_stats(nodes);
    Ok(SectorRebalanceReport {
        splits,
        merges,
        depth_capped_leaves,
        active_leaves,
        active_nodes,
    })
}

fn remove_entry_inner(nodes: &mut [SectorNode], key_digest: u32) -> bool {
    for node in nodes.iter_mut() {
        if !node.in_use || !node.is_leaf {
            continue;
        }
        let count = node.entry_count as usize;
        for pos in 0..count {
            if node.entries[pos].key_digest == key_digest {
                let last = count - 1;
                node.entries[pos] = node.entries[last];
                node.entries[last] = SectorEntry::ZEROED;
                node.entry_count -= 1;
                return true;
            }
        }
    }
    false
}

/// Compile-time immutable `InExecution` read view over a [`PublicSectorTree`].
///
/// Holding this view prevents any `OutOfExecution` structural split or merge through Rust's borrow
/// rules.
#[derive(Debug, Clone, Copy)]
pub struct PublicSectorView<'a> {
    nodes: &'a [SectorNode],
}

impl<'a> PublicSectorView<'a> {
    /// Resolves the owning leaf for `coord` without mutating tree topology.
    #[inline]
    #[must_use]
    pub fn lookup_leaf(&self, coord: SectorCoord) -> SectorLeafSnapshot {
        let idx = resolve_leaf_index(self.nodes, coord.routing_bits());
        let leaf = &self.nodes[idx];
        SectorLeafSnapshot {
            coord: leaf.coord,
            entry_count: leaf.entry_count,
            entries: leaf.entries,
        }
    }

    /// Returns the number of currently active leaves (`1..=256`).
    #[inline]
    #[must_use]
    pub fn active_leaves(&self) -> u16 {
        count_tree_stats(self.nodes).1
    }

    /// Returns the total number of currently active nodes (`1..=341`).
    #[inline]
    #[must_use]
    pub fn active_nodes(&self) -> u16 {
        count_tree_stats(self.nodes).0
    }
}

/// Public-zone width-4 x depth-4 `Sector` 4-Tree (`Send + Sync`, fixed-capacity boxed storage,
/// `OutOfExecution`-only split/merge).
#[derive(Debug)]
pub struct PublicSectorTree {
    nodes: Box<[SectorNode]>,
}

impl PublicSectorTree {
    /// Allocates a new public `Sector` 4-Tree containing one empty root leaf directly on the heap.
    #[must_use]
    pub fn new() -> Self {
        Self {
            nodes: alloc_boxed_sector_nodes(),
        }
    }

    /// Borrows an immutable `InExecution` read view over this tree.
    #[inline(always)]
    #[must_use]
    pub fn in_execution_view(&self) -> PublicSectorView<'_> {
        PublicSectorView { nodes: &self.nodes }
    }

    /// Inserts a public [`SectorEntry`] into its owning leaf without mutating tree topology.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::SectorCapacityExceeded`] when the target leaf buffer (`8`) is
    /// full.
    pub fn insert_entry(&mut self, entry: SectorEntry) -> Result<SectorCoord, ShadowSearchError> {
        insert_entry_inner(&mut self.nodes, entry)
    }

    /// Inserts a public [`SectorEntry`] into its owning leaf, deterministically evicting the
    /// oldest (`lowest fold_epoch`, tie-broken by lowest slot index) entry when the leaf buffer
    /// (`8`) is full so continuous streaming callers never silently drop fresh observations
    /// (`AUD-33b`).
    #[must_use]
    pub fn insert_or_evict_oldest(
        &mut self,
        entry: SectorEntry,
    ) -> (SectorCoord, Option<SectorEntry>) {
        insert_or_evict_oldest_inner(&mut self.nodes, entry)
    }

    /// Removes the first entry matching `key_digest` (`OutOfExecution` maintenance helper).
    pub fn remove_entry_out_of_execution(&mut self, key_digest: u32) -> bool {
        remove_entry_inner(&mut self.nodes, key_digest)
    }

    /// Executes `OutOfExecution` structural rebalancing: splits leaves holding `> 4` entries
    /// (up to `depth <= 4`) and merges sibling quads whose combined entry count is `<= 2`.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::SectorCapacityExceeded`] if the 341-node pool is exhausted.
    pub fn rebalance_out_of_execution(
        &mut self,
    ) -> Result<SectorRebalanceReport, ShadowSearchError> {
        rebalance_out_of_execution_inner(&mut self.nodes)
    }
}

impl Default for PublicSectorTree {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Compile-time immutable `InExecution` read view over a [`ConfinedSectorTree`] (redacted `Debug`,
/// exposes strictly opaque coordinates and entry counts).
pub struct ConfinedSectorView<'a> {
    nodes: &'a [SectorNode],
}

impl<'a> ConfinedSectorView<'a> {
    /// Resolves the owning leaf coordinate and entry count for `coord` without leaking entries to
    /// public types.
    #[inline]
    #[must_use]
    pub fn lookup_leaf_coord_and_count(&self, coord: SectorCoord) -> (SectorCoord, u8) {
        let idx = resolve_leaf_index(self.nodes, coord.routing_bits());
        let leaf = &self.nodes[idx];
        (leaf.coord, leaf.entry_count)
    }

    /// Returns the number of currently active confined leaves (`1..=256`).
    #[inline]
    #[must_use]
    pub fn active_leaves(&self) -> u16 {
        count_tree_stats(self.nodes).1
    }
}

impl fmt::Debug for ConfinedSectorView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedSectorView([REDACTED])")
    }
}

/// Confined-zone width-4 x depth-4 `Sector` 4-Tree (`Send + Sync`, Move-only, redacted `Debug`,
/// `EA-04` full-buffer `Drop` scrubbing, opaque numeric slot coordinates `0..=3` only).
pub struct ConfinedSectorTree {
    nodes: Box<[SectorNode]>,
}

impl ConfinedSectorTree {
    /// Allocates a new confined `Sector` 4-Tree directly on the heap.
    #[must_use]
    pub fn new() -> Self {
        Self {
            nodes: alloc_boxed_sector_nodes(),
        }
    }

    /// Borrows an immutable `InExecution` confined read view.
    #[inline(always)]
    #[must_use]
    pub fn in_execution_view(&self) -> ConfinedSectorView<'_> {
        ConfinedSectorView { nodes: &self.nodes }
    }

    /// Inserts an opaque confined [`SectorEntry`] into its owning leaf.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::SectorCapacityExceeded`] when the target leaf buffer is full.
    pub fn insert_entry(&mut self, entry: SectorEntry) -> Result<SectorCoord, ShadowSearchError> {
        insert_entry_inner(&mut self.nodes, entry)
    }

    /// Inserts an opaque confined [`SectorEntry`] into its owning leaf, evicting the oldest
    /// (`lowest fold_epoch`) entry when full (`AUD-33b`, returning only `bool` evicted indicator
    /// to keep entry payloads confined).
    #[must_use]
    pub fn insert_or_evict_oldest(&mut self, entry: SectorEntry) -> (SectorCoord, bool) {
        let (coord, evicted) = insert_or_evict_oldest_inner(&mut self.nodes, entry);
        (coord, evicted.is_some())
    }

    /// Removes the first confined entry matching `key_digest` and zeroes its slot.
    pub fn remove_entry_out_of_execution(&mut self, key_digest: u32) -> bool {
        remove_entry_inner(&mut self.nodes, key_digest)
    }

    /// Executes `OutOfExecution` structural split (`> 4`) and merge (`<= 2`, scrubbing merged
    /// child slots) up to `depth <= 4`.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::SectorCapacityExceeded`] if the 341-node pool is exhausted.
    pub fn rebalance_out_of_execution(
        &mut self,
    ) -> Result<SectorRebalanceReport, ShadowSearchError> {
        rebalance_out_of_execution_inner(&mut self.nodes)
    }

    #[cfg(test)]
    pub(crate) fn scrub_and_inspect_zeroed(&mut self) -> bool {
        zero_scrub(&mut self.nodes[..], SectorNode::EMPTY);
        self.nodes
            .iter()
            .all(|n| !n.in_use && n.entry_count == 0 && n.entries[0].key_digest == 0)
    }
}

impl Default for ConfinedSectorTree {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ConfinedSectorTree {
    fn drop(&mut self) {
        zero_scrub(&mut self.nodes[..], SectorNode::EMPTY);
    }
}

impl fmt::Debug for ConfinedSectorTree {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedSectorTree([REDACTED])")
    }
}

/// Fixed-width evaluation fold record archived in [`PublicFoldLog`] or [`ConfinedFoldLog`]
/// (`0` raw text, 32/64-bit invariant).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FoldRecord {
    /// Monotonic logical turn sequence number.
    pub turn_seq: u32,
    /// Owning `Sector` 4-Tree coordinate.
    pub sector_coord: SectorCoord,
    /// Packed 32-bit `Pathless` `RouteLineage` `branch_tag`.
    pub branch_tag: u32,
    /// Resulting `Lv.0` [`Lacuna`] classification.
    pub lacuna: Lacuna,
    /// Effective pure-integer cost observed at fold time.
    pub effective_cost: u32,
    /// Observed Q0.7 friction metric (`0..=127`).
    pub friction_q7: u8,
    /// Observed Q0.7 confidence metric (`0..=128`).
    pub confidence_q7: u8,
    /// Count of peers dominated by this candidate (`0..=255`).
    pub dominated_count: u8,
}

impl FoldRecord {
    /// Zeroed inert record for ring initialization and `EA-04` scrubbing.
    pub const ZEROED: Self = Self {
        turn_seq: 0,
        sector_coord: SectorCoord::ROOT,
        branch_tag: 0,
        lacuna: Lacuna::Unobserved,
        effective_cost: 0,
        friction_q7: 0,
        confidence_q7: 0,
        dominated_count: 0,
    };
}

fn alloc_boxed_fold_ring() -> Box<[FoldRecord]> {
    vec![FoldRecord::ZEROED; FOLD_RING_CAPACITY].into_boxed_slice()
}

/// Public-zone fixed-capacity (`32`) ring buffer of [`FoldRecord`] entries (`Send + Sync`).
#[derive(Debug)]
pub struct PublicFoldLog {
    ring: Box<[FoldRecord]>,
    write_pos: u8,
    len: u8,
    total_recorded: u64,
}

impl PublicFoldLog {
    /// Creates an empty public fold ring on the heap.
    #[must_use]
    pub fn new() -> Self {
        Self {
            ring: alloc_boxed_fold_ring(),
            write_pos: 0,
            len: 0,
            total_recorded: 0,
        }
    }

    /// Appends one [`FoldRecord`], overwriting the oldest entry when full (`32`).
    pub fn push(&mut self, record: FoldRecord) {
        self.ring[self.write_pos as usize] = record;
        self.write_pos = ((self.write_pos as usize + 1) % FOLD_RING_CAPACITY) as u8;
        if (self.len as usize) < FOLD_RING_CAPACITY {
            self.len += 1;
        }
        self.total_recorded = self.total_recorded.saturating_add(1);
    }

    /// Returns the number of live entries currently retained (`0..=32`).
    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> u8 {
        self.len
    }

    /// Returns `true` when zero entries have been recorded.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the total monotonic count of pushed records including overwritten ones.
    #[inline(always)]
    #[must_use]
    pub const fn total_recorded(&self) -> u64 {
        self.total_recorded
    }

    /// Returns the most recently pushed [`FoldRecord`], if any.
    #[inline]
    #[must_use]
    pub fn latest(&self) -> Option<FoldRecord> {
        if self.len == 0 {
            return None;
        }
        let idx = if self.write_pos == 0 {
            FOLD_RING_CAPACITY - 1
        } else {
            (self.write_pos - 1) as usize
        };
        Some(self.ring[idx])
    }

    /// Copies retained entries in oldest-to-newest chronological order into `out`, returning the
    /// number of written entries (`0..=32`).
    pub fn copy_chronological(&self, out: &mut [FoldRecord; FOLD_RING_CAPACITY]) -> usize {
        let count = self.len as usize;
        let start = if count < FOLD_RING_CAPACITY {
            0
        } else {
            self.write_pos as usize
        };
        for (i, dst) in out.iter_mut().enumerate().take(count) {
            *dst = self.ring[(start + i) % FOLD_RING_CAPACITY];
        }
        count
    }

    /// Copies retained `effective_cost` samples as `i64` into `out` in chronological order for
    /// zero-allocation Tukey box-plot evaluation.
    pub fn extract_costs_i64(&self, out: &mut [i64; FOLD_RING_CAPACITY]) -> usize {
        let count = self.len as usize;
        let start = if count < FOLD_RING_CAPACITY {
            0
        } else {
            self.write_pos as usize
        };
        for (i, dst) in out.iter_mut().enumerate().take(count) {
            *dst = i64::from(self.ring[(start + i) % FOLD_RING_CAPACITY].effective_cost);
        }
        count
    }
}

impl Default for PublicFoldLog {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Confined-zone fixed-capacity (`32`) ring buffer of [`FoldRecord`] entries (`Send + Sync`,
/// Move-only, redacted `Debug`, `EA-04` full-buffer `Drop` scrubbing, zero conversion to
/// [`PublicFoldLog`]).
pub struct ConfinedFoldLog {
    ring: Box<[FoldRecord]>,
    write_pos: u8,
    len: u8,
    total_recorded: u64,
}

impl ConfinedFoldLog {
    /// Creates an empty confined fold ring on the heap.
    #[must_use]
    pub fn new() -> Self {
        Self {
            ring: alloc_boxed_fold_ring(),
            write_pos: 0,
            len: 0,
            total_recorded: 0,
        }
    }

    /// Appends one confined [`FoldRecord`], overwriting the oldest entry when full (`32`).
    pub fn push(&mut self, record: FoldRecord) {
        self.ring[self.write_pos as usize] = record;
        self.write_pos = ((self.write_pos as usize + 1) % FOLD_RING_CAPACITY) as u8;
        if (self.len as usize) < FOLD_RING_CAPACITY {
            self.len += 1;
        }
        self.total_recorded = self.total_recorded.saturating_add(1);
    }

    /// Returns the number of live confined entries currently retained (`0..=32`).
    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> u8 {
        self.len
    }

    /// Returns `true` when zero entries have been recorded.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the total monotonic count of pushed confined records.
    #[inline(always)]
    #[must_use]
    pub const fn total_recorded(&self) -> u64 {
        self.total_recorded
    }

    #[cfg(test)]
    pub(crate) fn scrub_and_inspect_zeroed(&mut self) -> bool {
        zero_scrub(&mut self.ring[..], FoldRecord::ZEROED);
        self.write_pos = 0;
        self.len = 0;
        self.total_recorded = 0;
        self.ring
            .iter()
            .all(|r| r.turn_seq == 0 && r.branch_tag == 0 && r.effective_cost == 0)
    }
}

impl Default for ConfinedFoldLog {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ConfinedFoldLog {
    fn drop(&mut self) {
        zero_scrub(&mut self.ring[..], FoldRecord::ZEROED);
        self.write_pos = 0;
        self.len = 0;
        self.total_recorded = 0;
    }
}

impl fmt::Debug for ConfinedFoldLog {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedFoldLog([REDACTED])")
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PublicSectorTree>();
    assert_send_sync::<ConfinedSectorTree>();
    assert_send_sync::<PublicFoldLog>();
    assert_send_sync::<ConfinedFoldLog>();
    assert!(SECTOR_MAX_NODES == 1 + 4 + 16 + 64 + 256);
};
