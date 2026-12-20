// name: substrate/interpretation/runtime/src/topology_graph.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Runtime domain-agnostic metacognitive registry: immutable [`TopologyGraph`] (structural SSOT
//! sealed by visibility-scoped `public_base_crc32` and `map_crc32`) paired with a strictly
//! separated mutable [`DynamicSpaceTable`] (`64 B` dormant [`liminika_liminal::BoundaryPulse`]
//! array with O(1) turn updates).
//!
//! Static blueprint auditing and digest calculation live in `liminika_codec::blueprint`
//! ([`audit_blueprint`]); this module constructs runtime CSR execution tables from a proof-carrying
//! [`AuditedBlueprint`].
//!
//! Structural mutations require consuming a
//! [`liminika_liminal::Clearance`]`<`[`liminika_liminal::Commit`]`, `[`liminika_kernel::JunctionMatchInfo`]`>`
//! issued solely by `Lv.1` `liminika_kernel::junction` (never forged or loosened inside host code).

use std::collections::BTreeSet;
use std::sync::Arc;

use liminika_codec::{
    AuditedBlueprintParts, RUNTIME_BOUND_AXES, SpecCompileError, SpecDocument,
    compile_lmnk_source_to_audited_blueprint,
};
use liminika_kernel::{
    JunctionMatchInfo, PhysicalBoundSpec, ResidualPolicy, SpaceTopology, ValidatedTopology,
    ValidatedTopologyRef,
};
use liminika_liminal::{
    BoundaryPulse, Clearance, Commit, Lacuna, PULSE_FLAG_EXTERIOR_ALERT, PULSE_FLAG_NOMINAL_RETURN,
    PULSE_FLAG_POLICY_VETO, RESTRICT_EPHEMERAL,
};

pub use liminika_codec::blueprint::{
    AuditedBlueprint, CrossBoundaryLink, CrossBoundaryLinkBlueprint, ExecutorSlotId,
    GraphBlueprint, GraphError, MAX_LAYER_PARENTS, PageLocator, ParentBinding, RootDomain,
    SpaceBlueprint, SpaceId, SpaceNode, audit_blueprint, compute_topology_crc32,
};

use crate::telemetry_map::{
    MapFilter, TelemetryScope, is_pulse_public_eligible, is_space_public_eligible,
    render_static_telemetry_map_mermaid_scoped,
};

/// Parses, validates, compiles, and builds an immutable [`TopologyGraph`] from a raw `.lmnk`
/// source string through `liminika_codec::compile_lmnk_source_to_audited_blueprint`.
///
/// # Errors
/// Returns [`SpecCompileError`] if parsing, `.lmnk` specification validation, compilation, or
/// static taint/DAG auditing fails.
pub fn compile_lmnk_source_to_graph(
    src: &str,
    blueprint_rel: &str,
    default_bounds: [PhysicalBoundSpec; RUNTIME_BOUND_AXES],
    default_residual: ResidualPolicy,
) -> Result<(SpecDocument, GraphBlueprint, Arc<TopologyGraph>), SpecCompileError> {
    let (doc, blueprint, audited) = compile_lmnk_source_to_audited_blueprint(
        src,
        blueprint_rel,
        default_bounds,
        default_residual,
    )?;
    let graph = TopologyGraph::from_audited_blueprint(audited);
    Ok((doc, blueprint, graph))
}

/// Immutable RAM-resident structural registry of spaces (domain-agnostic, lock-free via `Arc`).
///
/// Mutable per-turn pulses and step counters live strictly outside this struct inside
/// [`DynamicSpaceTable`] so normal turns never rebuild or clone the structural graph.
#[derive(Debug, Clone)]
pub struct TopologyGraph {
    public_base_crc32: u32,
    full_map_crc32: u32,
    has_multi_parent: bool,
    nodes: Box<[SpaceNode]>,
    /// Compact CSR direct-parent index `(offset, len)` into `parent_ids` and `parent_ports`.
    parent_ranges: Box<[(u32, u8)]>,
    parent_ids: Box<[SpaceId]>,
    parent_ports: Box<[u8]>,
    /// `(offset, total_len, public_len)` into `child_ids` and `child_ports` (`8 B`).
    /// Public-eligible children occupy `[offset .. offset + public_len]`.
    child_ranges: Box<[(u32, u16, u16)]>,
    child_ids: Box<[SpaceId]>,
    child_ports: Box<[u8]>,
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
    /// Builds runtime multi-parent CSR, child, cross-link, and diamond-safe DFS indices directly
    /// from a proof-carrying [`AuditedBlueprint`] produced by [`audit_blueprint`].
    #[must_use]
    pub fn from_audited_blueprint(audited: AuditedBlueprint) -> Arc<Self> {
        let AuditedBlueprintParts {
            public_base_crc32,
            full_map_crc32,
            nodes,
            names,
            locators,
            topology_templates,
            topology_indices,
            parent_bindings,
            mut child_adj,
            links_per_observer,
        } = audited.into_parts();
        let n = nodes.len();

        let has_multi_parent = parent_bindings.iter().any(|pb| pb.len() > 1);
        let total_parent_edges: usize = parent_bindings.iter().map(Vec::len).sum();
        let mut parent_ranges = Vec::with_capacity(n);
        let mut parent_ids = Vec::with_capacity(total_parent_edges);
        let mut parent_ports = Vec::with_capacity(total_parent_edges);
        for bindings in &parent_bindings {
            let offset = parent_ids.len() as u32;
            let len = bindings.len() as u8;
            parent_ranges.push((offset, len));
            for &(pid, port) in bindings {
                parent_ids.push(pid);
                parent_ports.push(port);
            }
        }

        // Pre-classify public eligibility so CSR child slices pack public-eligible children first
        // (`[offset .. offset + public_len]`) with zero duplicate child storage.
        let is_public_flags: Vec<bool> = nodes
            .iter()
            .map(|node| {
                is_space_public_eligible(
                    node.is_local_only,
                    node.transitive_tags,
                    node.transitive_restrict,
                )
            })
            .collect();
        let mut child_ranges = Vec::with_capacity(n);
        let mut child_ids = Vec::with_capacity(total_parent_edges);
        let mut child_ports = Vec::with_capacity(total_parent_edges);
        for children in &mut child_adj {
            let mut pub_first = Vec::with_capacity(children.len());
            let mut conf_rest = Vec::new();
            for &(c, port) in children.iter() {
                if is_public_flags[c] {
                    pub_first.push((c, port));
                } else {
                    conf_rest.push((c, port));
                }
            }
            let pub_len = pub_first.len() as u16;
            pub_first.extend_from_slice(&conf_rest);
            *children = pub_first;
            let offset = child_ids.len() as u32;
            let total_len = children.len() as u16;
            child_ranges.push((offset, total_len, pub_len));
            for &(c, port) in children.iter() {
                child_ids.push(SpaceId(c as u32));
                child_ports.push(port);
            }
        }

        let mut cross_link_ranges = Vec::with_capacity(n);
        let total_cross_links: usize = links_per_observer.iter().map(Vec::len).sum();
        let mut cross_links = Vec::with_capacity(total_cross_links);
        for links in &links_per_observer {
            let offset = cross_links.len() as u32;
            let len = links.len() as u16;
            cross_link_ranges.push((offset, len));
            cross_links.extend_from_slice(links);
        }

        let (subtree_ranges, dfs_order) = build_euler_subtree_csr(n, &nodes, &child_adj);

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

        Arc::new(Self {
            public_base_crc32,
            full_map_crc32,
            has_multi_parent,
            nodes,
            parent_ranges: parent_ranges.into_boxed_slice(),
            parent_ids: parent_ids.into_boxed_slice(),
            parent_ports: parent_ports.into_boxed_slice(),
            child_ranges: child_ranges.into_boxed_slice(),
            child_ids: child_ids.into_boxed_slice(),
            child_ports: child_ports.into_boxed_slice(),
            cross_link_ranges: cross_link_ranges.into_boxed_slice(),
            cross_links: cross_links.into_boxed_slice(),
            subtree_ranges: subtree_ranges.into_boxed_slice(),
            public_subtree_ranges,
            dfs_order: dfs_order.into_boxed_slice(),
            public_dfs_order,
            names,
            locators,
            topology_templates,
            topology_indices,
        })
    }

    /// Compiles and statically audits a [`GraphBlueprint`] into an immutable
    /// `Arc<TopologyGraph>` fail-closed via [`audit_blueprint`].
    ///
    /// # Errors
    /// Returns [`GraphError`] on any structural, validation, cycle, or static taint violation.
    pub fn from_blueprint(blueprint: &GraphBlueprint) -> Result<Arc<Self>, GraphError> {
        Ok(Self::from_audited_blueprint(audit_blueprint(blueprint)?))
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

    /// Returns the zero-copy CSR slice of direct parent [`SpaceId`] entries for `id` (`0..=4`,
    /// `&[]` for root spaces, declaration order preserved).
    #[inline(always)]
    #[must_use]
    pub fn parents(&self, id: SpaceId) -> &[SpaceId] {
        let Some(&(offset, len)) = self.parent_ranges.get(id.index()) else {
            return &[];
        };
        let start = offset as usize;
        let end = start + usize::from(len);
        &self.parent_ids[start..end]
    }

    /// Returns the zero-copy CSR slice of parent port indices aligned 1:1 with [`Self::parents`].
    #[inline(always)]
    #[must_use]
    pub fn parent_ports(&self, id: SpaceId) -> &[u8] {
        let Some(&(offset, len)) = self.parent_ranges.get(id.index()) else {
            return &[];
        };
        let start = offset as usize;
        let end = start + usize::from(len);
        &self.parent_ports[start..end]
    }

    /// Returns the required guard parent bitmask (`0..=0x0F`, aligned with [`Self::parents`]).
    #[inline(always)]
    #[must_use]
    pub fn required_parent_mask(&self, id: SpaceId) -> u8 {
        self.nodes
            .get(id.index())
            .map_or(0, |node| node.required_parent_mask)
    }

    /// Returns the structural DAG layer depth of `id` (`0` for root spaces; `max(parent_depths) + 1`
    /// for non-roots; `0` when `id` is absent).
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
    pub fn children(&self, id: SpaceId) -> &[SpaceId] {
        let Some(&(offset, total_len, _)) = self.child_ranges.get(id.index()) else {
            return &[];
        };
        let start = offset as usize;
        let end = start + (total_len as usize);
        &self.child_ids[start..end]
    }

    /// Returns paired zero-copy slices `(child_ids, parent_ports)` for all direct children of `id`.
    #[inline(always)]
    #[must_use]
    pub(crate) fn children_with_ports(&self, id: SpaceId) -> (&[SpaceId], &[u8]) {
        let Some(&(offset, total_len, _)) = self.child_ranges.get(id.index()) else {
            return (&[], &[]);
        };
        let start = offset as usize;
        let end = start + (total_len as usize);
        (&self.child_ids[start..end], &self.child_ports[start..end])
    }

    #[inline(always)]
    #[must_use]
    pub(crate) fn public_children(&self, id: SpaceId) -> &[SpaceId] {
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
    pub fn filter_spaces_scoped(&self, filter: MapFilter, scope: TelemetryScope) -> Vec<SpaceId> {
        self.filter_spaces_scoped_counted(filter, scope).0
    }

    /// Extracts space IDs matching `filter` and visibility `scope` together with the exact
    /// deterministic number of nodes visited during selection (for Zero-Touch non-interference
    /// verification).
    #[must_use]
    pub fn filter_spaces_scoped_counted(
        &self,
        filter: MapFilter,
        scope: TelemetryScope,
    ) -> (Vec<SpaceId>, usize) {
        match scope {
            TelemetryScope::PublicOnly => match filter {
                MapFilter::All => {
                    let out = self.public_spaces().to_vec();
                    let visited = out.len();
                    (out, visited)
                }
                MapFilter::Subtree(root) => {
                    if !self.has_multi_parent {
                        let out = self.public_subtree_members(root).to_vec();
                        let visited = out.len();
                        (out, visited)
                    } else {
                        self.dfs_subgraph_unique(root, None, true)
                    }
                }
                MapFilter::BoundedSubtree { root, max_depth } => {
                    let Some(root_node) = self.node(root) else {
                        return (Vec::new(), 0);
                    };
                    if is_space_public_eligible(
                        root_node.is_local_only,
                        root_node.transitive_tags,
                        root_node.transitive_restrict,
                    ) {
                        self.dfs_subgraph_unique(root, Some(max_depth), true)
                    } else if !self.has_multi_parent {
                        let max_abs_depth = root_node.depth.saturating_add(max_depth);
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
                    } else {
                        // By `PortableUnderLocalParent`, a non-public space has zero public descendants.
                        (Vec::new(), 0)
                    }
                }
            },
            TelemetryScope::LocalInclusive => match filter {
                MapFilter::All => {
                    let out = self.dfs_order.to_vec();
                    let visited = out.len();
                    (out, visited)
                }
                MapFilter::Subtree(root) => {
                    if !self.has_multi_parent {
                        let out = self.subtree_members(root).to_vec();
                        let visited = out.len();
                        (out, visited)
                    } else {
                        self.dfs_subgraph_unique(root, None, false)
                    }
                }
                MapFilter::BoundedSubtree { root, max_depth } => {
                    self.dfs_subgraph_unique(root, Some(max_depth), false)
                }
            },
        }
    }

    fn dfs_subgraph_unique(
        &self,
        root: SpaceId,
        max_hops: Option<u8>,
        public_only: bool,
    ) -> (Vec<SpaceId>, usize) {
        let Some(root_node) = self.node(root) else {
            return (Vec::new(), 0);
        };
        if public_only
            && !is_space_public_eligible(
                root_node.is_local_only,
                root_node.transitive_tags,
                root_node.transitive_restrict,
            )
        {
            return (Vec::new(), 0);
        }
        let mut out = Vec::new();
        let mut visited: BTreeSet<SpaceId> = BTreeSet::new();
        if let Some(limit) = max_hops {
            // Bounded hop BFS guarantees shortest-path inclusion and strictly single visitation
            // on diamond DAGs without ever touching non-public children under `PublicOnly`.
            let mut queue: Vec<(SpaceId, u8)> = vec![(root, 0)];
            visited.insert(root);
            let mut head = 0usize;
            while head < queue.len() {
                let (u, hops) = queue[head];
                head += 1;
                out.push(u);
                if hops < limit {
                    let kids = if public_only {
                        self.public_children(u)
                    } else {
                        self.children(u)
                    };
                    for &c in kids {
                        if visited.insert(c) {
                            queue.push((c, hops.saturating_add(1)));
                        }
                    }
                }
            }
        } else {
            // Unbounded deterministic DFS with `visited` deduplication (single visit per DAG node).
            let mut stack: Vec<SpaceId> = vec![root];
            while let Some(u) = stack.pop() {
                if !visited.insert(u) {
                    continue;
                }
                out.push(u);
                let kids = if public_only {
                    self.public_children(u)
                } else {
                    self.children(u)
                };
                for &c in kids.iter().rev() {
                    if !visited.contains(&c) {
                        stack.push(c);
                    }
                }
            }
        }
        let count = out.len();
        (out, count)
    }

    /// Renders a Mode-1 static domain blueprint Mermaid `flowchart TD` diagram over `filter` and
    /// visibility `scope`.
    #[must_use]
    pub fn render_telemetry_map_mermaid_scoped(
        &self,
        filter: MapFilter,
        scope: TelemetryScope,
    ) -> String {
        render_static_telemetry_map_mermaid_scoped(self, filter, scope)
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
            + std::mem::size_of_val(self.parent_ranges.as_ref())
            + std::mem::size_of_val(self.parent_ids.as_ref())
            + std::mem::size_of_val(self.parent_ports.as_ref())
            + std::mem::size_of_val(self.child_ranges.as_ref())
            + std::mem::size_of_val(self.child_ids.as_ref())
            + std::mem::size_of_val(self.child_ports.as_ref())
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
            for (&parent, &port) in self.parents(id).iter().zip(self.parent_ports(id)) {
                if visible_set.contains(&parent) {
                    out.push_str(&format!(
                        "  S{} -->|\"p{} tags=0x{:02X}\"| S{}\n",
                        parent.0,
                        port,
                        node.transitive_tags.raw(),
                        node.id.0
                    ));
                }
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
    nodes: &[SpaceNode],
    adj: &[Vec<(usize, u8)>],
) -> (Vec<(u32, u32)>, Vec<SpaceId>) {
    let mut subtree_ranges = vec![(0u32, 0u32); n];
    let mut dfs_order = Vec::with_capacity(n);
    let mut visited = vec![false; n];
    // Iterative diamond-safe DFS stack: `(node_index, is_exit_marker)`.
    // Each node is visited strictly once so `dfs_order.len() == n` even on multi-parent DAGs.
    let mut stack: Vec<(usize, bool)> = Vec::with_capacity(n * 2);
    for (idx, node) in nodes.iter().enumerate().rev() {
        if node.parent_count == 0 {
            stack.push((idx, false));
        }
    }
    while let Some((u, exiting)) = stack.pop() {
        if exiting {
            let start = subtree_ranges[u].0;
            let len = (dfs_order.len() as u32).saturating_sub(start);
            subtree_ranges[u] = (start, len);
        } else {
            if visited[u] {
                continue;
            }
            visited[u] = true;
            let start = dfs_order.len() as u32;
            subtree_ranges[u] = (start, 0);
            dfs_order.push(SpaceId(u as u32));
            stack.push((u, true));
            for &(c, _) in adj[u].iter().rev() {
                if !visited[c] {
                    stack.push((c, false));
                }
            }
        }
    }
    (subtree_ranges, dfs_order)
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
