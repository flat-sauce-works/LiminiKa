// name: substrate/interpretation/runtime/src/window_frame.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Active/Staging double-buffered `+-4` hop [`WindowFrame`] over a multi-parent DAG
//! [`TopologyGraph`] (`#![forbid(unsafe_code)]`, `0 float`, `0 std::fs`, WASM-compatible).
//!
//! Enforces three fail-closed execution invariants:
//! 1. **Double-buffer atomicity**: every focus switch builds the candidate `[-radius..=+radius]`
//!    neighborhood strictly inside `staging` and promotes via an infallible `mem::swap` into
//!    `active`. On any error or short-circuit, `active` stays bit-for-bit untouched.
//! 2. **`Undefined` / `FaultIsolated` short-circuit priority**: focus fault checks execute
//!    strictly **before** staging swap or any `Residency Release` of exited spaces.
//! 3. **Diamond-safe `PublicOnly` zero-touch**: visited-guarded deterministic BFS visits every
//!    reachable DAG node strictly once, and under [`TelemetryScope::PublicOnly`] never enqueues or
//!    inspects any confined space (`0`-bit paired-world non-interference).

use std::collections::BTreeSet;
use std::fmt;

use liminika_liminal::Lacuna;

use crate::frame_boundary::ResidencyReleaseReport;
use crate::telemetry_map::{TelemetryScope, is_space_public_eligible};
use crate::topology_graph::{DynamicSpaceTable, SpaceId, TopologyGraph};

/// Hard maximum upstream/downstream hop radius around the focal space (`4`, i.e., `-4..=+4`).
pub const WINDOW_MAX_RADIUS: u8 = 4;

/// Default bounded capacity of entries retained inside one [`WindowFrame`] buffer (`64`).
pub const WINDOW_DEFAULT_MAX_ENTRIES: usize = 64;

/// One space admitted into an active `+-4` [`WindowFrame`] (`Copy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WindowEntry {
    /// Admitted space identifier.
    pub space_id: SpaceId,
    /// Signed shortest-hop offset relative to focus (`0` = focus, `-4..=-1` = upstream ancestor,
    /// `+1..=+4` = downstream descendant).
    pub rel_depth: i8,
}

/// Fail-closed error returned when switching [`WindowFrame`] focus (`Copy`, zero raw strings).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowFocusError {
    /// Target focus space does not exist in the active [`TopologyGraph`].
    UnknownFocus(SpaceId),
    /// Target focus space is latched in `Suspended(FaultIsolated)` (short-circuited before any
    /// `Residency Release`).
    FocusFaultIsolated(SpaceId),
    /// Target focus space's latest `BoundaryPulse` is `Lacuna::Undefined` (short-circuited before
    /// any `Residency Release`).
    FocusUndefined(SpaceId),
    /// Target focus space is non-public and inaccessible under [`TelemetryScope::PublicOnly`] or
    /// irreversible broadcast lockout.
    FocusInaccessibleInScope(SpaceId),
}

impl fmt::Display for WindowFocusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnknownFocus(id) => write!(f, "unknown window focus space {}", id.0),
            Self::FocusFaultIsolated(id) => write!(
                f,
                "window focus space {} is fault-isolated; switch aborted before release",
                id.0
            ),
            Self::FocusUndefined(id) => write!(
                f,
                "window focus space {} is Undefined; switch aborted before release",
                id.0
            ),
            Self::FocusInaccessibleInScope(id) => write!(
                f,
                "window focus space {} is inaccessible in PublicOnly scope",
                id.0
            ),
        }
    }
}

impl std::error::Error for WindowFocusError {}

/// Observable summary of a committed [`WindowFrame`] focus switch and associated `Residency
/// Release` actions on spaces that exited the active `+-4` neighborhood.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowTransition {
    /// New committed focal space identifier.
    pub focus_id: SpaceId,
    /// Effective visibility scope enforced during this window build.
    pub scope: TelemetryScope,
    /// Total spaces now admitted inside the active window buffer.
    pub active_count: usize,
    /// Spaces present in the prior `active` window that fell outside the new window (`Residency
    /// Release` candidates; RAM-only scrub, disk `.lmnkl` preserved).
    pub exited_spaces: Vec<SpaceId>,
    /// Per-space [`ResidencyReleaseReport`] emitted by [`crate::Runtime::focus_window_and_release`].
    pub released_reports: Vec<ResidencyReleaseReport>,
}

/// Active/Staging double-buffered `+-4` hop window over an immutable [`TopologyGraph`].
#[derive(Debug, Clone)]
pub struct WindowFrame {
    active: Vec<WindowEntry>,
    staging: Vec<WindowEntry>,
    active_focus: Option<SpaceId>,
    max_entries: usize,
}

impl WindowFrame {
    /// Allocates an empty double-buffered [`WindowFrame`] capped at `max_entries` (`>= 1`).
    #[must_use]
    pub fn new(max_entries: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            active: Vec::new(),
            staging: Vec::new(),
            active_focus: None,
            max_entries: cap,
        }
    }

    /// Borrows the currently active `+-4` window entries.
    #[inline(always)]
    #[must_use]
    pub fn active_entries(&self) -> &[WindowEntry] {
        &self.active
    }

    /// Returns the currently committed focal space identifier (`None` before first focus).
    #[inline(always)]
    #[must_use]
    pub const fn active_focus(&self) -> Option<SpaceId> {
        self.active_focus
    }

    /// Clears both active and staging buffers (used on topology mutation or broadcast lockout).
    pub fn clear(&mut self) {
        self.active.clear();
        self.staging.clear();
        self.active_focus = None;
    }

    /// Removes `space_id` from both active and staging buffers (clearing `active_focus` when
    /// `space_id` was focused).
    pub(crate) fn remove_space(&mut self, space_id: SpaceId) {
        self.active.retain(|e| e.space_id != space_id);
        self.staging.retain(|e| e.space_id != space_id);
        if self.active_focus == Some(space_id) {
            self.active_focus = None;
        }
    }

    /// Builds a candidate `[-radius..=+radius]` neighborhood in `staging` via diamond-safe visited
    /// BFS and atomically swaps it into `active`, returning the list of spaces that exited the
    /// prior active window.
    ///
    /// Short-circuits fail-closed on `UnknownFocus`, `FocusInaccessibleInScope`,
    /// `FocusFaultIsolated`, and `FocusUndefined` strictly **before** touching `active`.
    ///
    /// # Errors
    /// Returns [`WindowFocusError`] while leaving `active` completely intact.
    pub(crate) fn stage_and_swap(
        &mut self,
        graph: &TopologyGraph,
        dynamic: &DynamicSpaceTable,
        is_fault_isolated: impl Fn(SpaceId) -> bool,
        focus_id: SpaceId,
        radius: u8,
        scope: TelemetryScope,
    ) -> Result<Vec<SpaceId>, WindowFocusError> {
        let Some(focus_node) = graph.node(focus_id) else {
            return Err(WindowFocusError::UnknownFocus(focus_id));
        };
        let public_only = scope == TelemetryScope::PublicOnly;
        if public_only
            && !is_space_public_eligible(
                focus_node.is_local_only,
                focus_node.transitive_tags,
                focus_node.transitive_restrict,
            )
        {
            return Err(WindowFocusError::FocusInaccessibleInScope(focus_id));
        }

        // Mandatory check order: fault/Undefined short-circuit MUST precede staging swap and any
        // residency release of exited spaces.
        if is_fault_isolated(focus_id) {
            return Err(WindowFocusError::FocusFaultIsolated(focus_id));
        }
        if matches!(dynamic.space_lacuna(focus_id), Lacuna::Undefined) {
            return Err(WindowFocusError::FocusUndefined(focus_id));
        }

        let eff_radius = radius.min(WINDOW_MAX_RADIUS);
        self.staging.clear();
        let mut visited: BTreeSet<SpaceId> = BTreeSet::new();
        visited.insert(focus_id);
        self.staging.push(WindowEntry {
            space_id: focus_id,
            rel_depth: 0,
        });

        // 1. Upstream BFS (`-1 ..= -eff_radius`) along multi-parent CSR edges.
        if eff_radius > 0 && self.staging.len() < self.max_entries {
            let mut up_queue: Vec<(SpaceId, u8)> = vec![(focus_id, 0)];
            let mut head = 0usize;
            while head < up_queue.len() && self.staging.len() < self.max_entries {
                let (u, dist) = up_queue[head];
                head += 1;
                if dist >= eff_radius {
                    continue;
                }
                let next_dist = dist + 1;
                for &p in graph.parents(u) {
                    if public_only {
                        let Some(pn) = graph.node(p) else {
                            continue;
                        };
                        if !is_space_public_eligible(
                            pn.is_local_only,
                            pn.transitive_tags,
                            pn.transitive_restrict,
                        ) {
                            continue;
                        }
                    }
                    if visited.insert(p) {
                        self.staging.push(WindowEntry {
                            space_id: p,
                            rel_depth: -(next_dist as i8),
                        });
                        if self.staging.len() >= self.max_entries {
                            break;
                        }
                        up_queue.push((p, next_dist));
                    }
                }
            }
        }

        // 2. Downstream BFS (`+1 ..= +eff_radius`), strictly using `public_children` under
        //    `PublicOnly` so confined children are never queued or inspected (`0`-bit NI).
        if eff_radius > 0 && self.staging.len() < self.max_entries {
            let mut down_queue: Vec<(SpaceId, u8)> = vec![(focus_id, 0)];
            let mut head = 0usize;
            while head < down_queue.len() && self.staging.len() < self.max_entries {
                let (u, dist) = down_queue[head];
                head += 1;
                if dist >= eff_radius {
                    continue;
                }
                let next_dist = dist + 1;
                let kids = if public_only {
                    graph.public_children(u)
                } else {
                    graph.children(u)
                };
                for &c in kids {
                    if visited.insert(c) {
                        self.staging.push(WindowEntry {
                            space_id: c,
                            rel_depth: next_dist as i8,
                        });
                        if self.staging.len() >= self.max_entries {
                            break;
                        }
                        down_queue.push((c, next_dist));
                    }
                }
            }
        }

        let mut exited = Vec::new();
        for prev in &self.active {
            if !visited.contains(&prev.space_id) {
                exited.push(prev.space_id);
            }
        }

        // Infallible double-buffer promotion (`Staging -> Active`).
        std::mem::swap(&mut self.active, &mut self.staging);
        self.staging.clear();
        self.active_focus = Some(focus_id);

        Ok(exited)
    }
}
