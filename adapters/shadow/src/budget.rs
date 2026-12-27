// name: adapters/shadow/src/budget.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure-integer resource-bounded expansion budget controller (`0 float`, `0` OS I/O,
//! `Unobserved`-safe `Option<u8>` telemetry handling, automatic `Confined` non-cached downgrade).

use liminika_core::BoundSummary;
use liminika_liminal::{Q7_FAULT_BIT, Q7_UNIT};

use crate::error::ShadowSearchError;
use crate::lineage::{SHADOW_TREE_MAX_DEPTH, SHADOW_TREE_MAX_NODES, SHADOW_TREE_MAX_WIDTH};

/// Memory/slot allocation posture selected for branch evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotStrategy {
    /// Low-memory single-slot sharing default (always enforced in `Confined` non-cached mode
    /// and whenever physical headroom is unobserved, moderate, or pressured).
    SharedSingleSlot,
    /// Multi-slot parallel evaluation admitted exclusively in `Public` zone when observed
    /// physical headroom exceeds `high_headroom_q7` with zero pressure or ceiling faults.
    MultiSlotParallel {
        /// Maximum concurrent evaluation slots (`2..=4`).
        max_slots: u8,
    },
}

impl SlotStrategy {
    /// Returns `true` when this slot allocation strategy admits reusing a non-empty invariant
    /// `StablePrefix` boundary across public turns.
    ///
    /// Both [`Self::SharedSingleSlot`] (single shared slot) and [`Self::MultiSlotParallel`]
    /// (parallel slot capacity under healthy observed headroom) permit `StablePrefix` sharing
    /// so mild healthy latency transitions never self-invalidate cached prefixes.
    #[inline(always)]
    #[must_use]
    pub const fn allows_shared_prefix(self) -> bool {
        match self {
            Self::SharedSingleSlot | Self::MultiSlotParallel { .. } => true,
        }
    }
}

/// Configurable pure-integer expansion policy (`0` hardcoded hardware or model tiers).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpansionPolicy {
    /// Upper width ceiling (`1..=4`).
    pub max_width: u8,
    /// Upper depth ceiling (`1..=4`).
    pub max_depth: u8,
    /// Upper total node capacity (`1..=85`).
    pub max_nodes: u16,
    /// Nominal chunk budget per branch (`>= 1`).
    pub max_chunks_per_branch: u16,
    /// Minimum integer cost gap (`runner_up - winner`) required for speculative single-branch
    /// continuation when multiple legal candidates survive.
    pub early_stop_margin: u32,
    /// Q0.7 headroom threshold (`<= 128`) above which public multi-slot parallelism is allowed.
    pub high_headroom_q7: u8,
    /// Q0.7 headroom threshold (`<= high_headroom_q7`) below which width/depth contract.
    pub tight_headroom_q7: u8,
    /// Q0.7 interior deadband (`<= 127`) separating `Lacuna::Interior` from `Lacuna::Exterior`.
    pub eps_interior_q7: u8,
}

impl ExpansionPolicy {
    /// Balanced neutral default policy (`width <= 4`, `depth <= 4`, `max_nodes <= 85`).
    pub const DEFAULT: Self = Self {
        max_width: SHADOW_TREE_MAX_WIDTH,
        max_depth: SHADOW_TREE_MAX_DEPTH,
        max_nodes: SHADOW_TREE_MAX_NODES as u16,
        max_chunks_per_branch: 16,
        early_stop_margin: 32,
        high_headroom_q7: 96,
        tight_headroom_q7: 48,
        eps_interior_q7: 16,
    };

    /// Validates all policy ceilings and threshold orderings fail-closed.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::InvalidBudget`] if any bound is out of range or inverted.
    #[inline]
    pub const fn validate(&self) -> Result<(), ShadowSearchError> {
        if self.max_width == 0
            || self.max_width > SHADOW_TREE_MAX_WIDTH
            || self.max_depth == 0
            || self.max_depth > SHADOW_TREE_MAX_DEPTH
            || self.max_nodes == 0
            || (self.max_nodes as usize) > SHADOW_TREE_MAX_NODES
            || self.max_chunks_per_branch == 0
            || self.high_headroom_q7 > Q7_UNIT
            || self.tight_headroom_q7 > self.high_headroom_q7
            || (self.eps_interior_q7 & Q7_FAULT_BIT) != 0
        {
            return Err(ShadowSearchError::InvalidBudget);
        }
        Ok(())
    }
}

impl Default for ExpansionPolicy {
    #[inline(always)]
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Optional physical headroom telemetry supplied to [`derive_expansion_budget`].
///
/// `observed_headroom_q7 == None` explicitly represents `Unobserved` telemetry and is NEVER
/// collapsed to `0` headroom.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TelemetryHeadroomInput {
    /// Tightest observed Q0.7 headroom (`0..=128`), or `None` when no axis has been observed.
    pub observed_headroom_q7: Option<u8>,
    /// `true` iff at least one observed axis is latched under hysteresis pressure.
    pub any_observed_pressure: bool,
    /// Optional folded `Lv.2` [`BoundSummary`] from a live `BoundBank`.
    pub bound_summary: Option<BoundSummary>,
}

impl TelemetryHeadroomInput {
    /// Unobserved telemetry input (leaves nominal expansion ceilings uncrushed).
    pub const UNOBSERVED: Self = Self {
        observed_headroom_q7: None,
        any_observed_pressure: false,
        bound_summary: None,
    };
}

/// Derived pure-integer discrete and physical expansion budget governing one search tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpansionBudget {
    /// Active branching width limit (`1..=4`).
    pub width: u8,
    /// Active tree depth limit (`1..=4`).
    pub depth: u8,
    /// Active total node limit (`1..=85`).
    pub max_nodes: u16,
    /// Active chunk limit per branch (`>= 1`).
    pub max_chunks: u16,
    /// Selected slot allocation strategy.
    pub slot_strategy: SlotStrategy,
    /// Minimum integer cost gap required for speculative single-branch continuation.
    pub early_stop_margin: u32,
    /// Q0.7 interior deadband (`0..=127`).
    pub eps_interior_q7: u8,
    /// `true` when conservative non-cached `Confined` downgrade was applied.
    pub confined_degraded: bool,
}

impl ExpansionBudget {
    /// Validates this derived budget against structural ceilings.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::InvalidBudget`] if any ceiling is out of range.
    #[inline]
    pub const fn validate(&self) -> Result<(), ShadowSearchError> {
        if self.width == 0
            || self.width > SHADOW_TREE_MAX_WIDTH
            || self.depth == 0
            || self.depth > SHADOW_TREE_MAX_DEPTH
            || self.max_nodes == 0
            || (self.max_nodes as usize) > SHADOW_TREE_MAX_NODES
            || self.max_chunks == 0
            || (self.eps_interior_q7 & Q7_FAULT_BIT) != 0
        {
            return Err(ShadowSearchError::InvalidBudget);
        }
        if let SlotStrategy::MultiSlotParallel { max_slots } = self.slot_strategy
            && (max_slots < 2 || max_slots > self.width)
        {
            return Err(ShadowSearchError::InvalidBudget);
        }
        // Enforce confined_degraded invariant fail-closed so manual struct literals
        // cannot bypass non-cached Confined bounds (`width <= 2`, `depth <= 2`, SharedSingleSlot).
        if self.confined_degraded
            && (self.width > 2
                || self.depth > 2
                || !matches!(self.slot_strategy, SlotStrategy::SharedSingleSlot))
        {
            return Err(ShadowSearchError::InvalidBudget);
        }
        Ok(())
    }

    /// Clamps `width` and `depth` to `(max_width, max_depth)` while keeping `slot_strategy`
    /// structurally valid (`MultiSlotParallel` downgrades to `SharedSingleSlot` when `width < 2`
    /// and clamps `max_slots <= width`).
    #[inline]
    #[must_use]
    pub const fn clamp_dimensions(mut self, max_width: u8, max_depth: u8) -> Self {
        if max_width > 0 && self.width > max_width {
            self.width = max_width;
        }
        if max_depth > 0 && self.depth > max_depth {
            self.depth = max_depth;
        }
        if let SlotStrategy::MultiSlotParallel { max_slots } = self.slot_strategy {
            if self.width < 2 {
                self.slot_strategy = SlotStrategy::SharedSingleSlot;
            } else if max_slots > self.width {
                self.slot_strategy = SlotStrategy::MultiSlotParallel {
                    max_slots: self.width,
                };
            }
        }
        self
    }

    /// Returns a conservative `Confined`-zone downgrade of `self` enforcing
    /// [`SlotStrategy::SharedSingleSlot`] and capped width/depth (`<= 2`).
    #[inline]
    #[must_use]
    pub const fn downgrade_for_confined(self) -> Self {
        let width = if self.width > 2 { 2 } else { self.width };
        let depth = if self.depth > 2 { 2 } else { self.depth };
        let cap_nodes = 1u16 + (width as u16) * (depth as u16 + 1);
        let max_nodes = if self.max_nodes > cap_nodes {
            cap_nodes
        } else {
            self.max_nodes
        };
        let half_chunks = self.max_chunks / 2;
        let max_chunks = if half_chunks == 0 { 1 } else { half_chunks };
        Self {
            width,
            depth,
            max_nodes,
            max_chunks,
            slot_strategy: SlotStrategy::SharedSingleSlot,
            early_stop_margin: self.early_stop_margin,
            eps_interior_q7: self.eps_interior_q7,
            confined_degraded: true,
        }
    }
}

/// Derives an [`ExpansionBudget`] from `policy`, `telemetry`, and `confined_zone` using strictly
/// fixed-width integer arithmetic (`0 float`).
///
/// - When `telemetry.observed_headroom_q7` is `None` and `telemetry.bound_summary` is `None`,
///   nominal `policy` width/depth/chunks are preserved with [`SlotStrategy::SharedSingleSlot`].
/// - Observed pressure, tight headroom (`<= tight_headroom_q7`), or a `BoundSummary` ceiling/fault
///   smoothly contracts width, depth, node cap, and chunks.
/// - `confined_zone == true` unconditionally forces [`SlotStrategy::SharedSingleSlot`] and
///   conservative width/depth caps (`<= 2`).
///
/// # Errors
/// Returns [`ShadowSearchError::InvalidBudget`] when `policy` fails validation or
/// `telemetry.observed_headroom_q7` exceeds `Q7_UNIT` (`128`).
pub const fn derive_expansion_budget(
    policy: &ExpansionPolicy,
    telemetry: TelemetryHeadroomInput,
    confined_zone: bool,
) -> Result<ExpansionBudget, ShadowSearchError> {
    if let Err(err) = policy.validate() {
        return Err(err);
    }
    if let Some(hr) = telemetry.observed_headroom_q7
        && hr > Q7_UNIT
    {
        return Err(ShadowSearchError::InvalidBudget);
    }
    if let Some(s) = telemetry.bound_summary
        && s.min_headroom_q7 > Q7_UNIT
    {
        return Err(ShadowSearchError::InvalidBudget);
    }

    let bound_ceiling = match telemetry.bound_summary {
        Some(s) => s.has_ceiling_or_fault(),
        None => false,
    };
    let bound_denies_irrev = match telemetry.bound_summary {
        Some(s) => !s.allows_irreversible(),
        None => false,
    };

    // Fold optional observed axis headroom with optional BoundSummary min_headroom_q7 without
    // ever fabricating a 0 reading when both are absent.
    let effective_hr: Option<u8> = match (telemetry.observed_headroom_q7, telemetry.bound_summary) {
        (Some(a), Some(s)) => {
            let b = s.min_headroom_q7;
            Some(if a <= b { a } else { b })
        }
        (Some(a), None) => Some(a),
        (None, Some(s)) => Some(s.min_headroom_q7),
        (None, None) => None,
    };

    let severe_pressure = bound_ceiling
        || match effective_hr {
            Some(hr) => hr <= (policy.tight_headroom_q7 / 2),
            None => false,
        };
    let moderate_pressure = telemetry.any_observed_pressure
        || bound_denies_irrev
        || match effective_hr {
            Some(hr) => hr <= policy.tight_headroom_q7,
            None => false,
        };

    let (mut width, mut depth, mut max_nodes, mut max_chunks) = if severe_pressure {
        let w = 1u8;
        let d = 1u8;
        let n = if policy.max_nodes > 5 {
            5
        } else {
            policy.max_nodes
        };
        let q = policy.max_chunks_per_branch / 4;
        (w, d, n, if q == 0 { 1 } else { q })
    } else if moderate_pressure {
        let w = if policy.max_width > 2 {
            2
        } else {
            policy.max_width
        };
        let d = if policy.max_depth > 2 {
            2
        } else {
            policy.max_depth
        };
        let half_n = policy.max_nodes / 2;
        let n = if half_n < 5 {
            if policy.max_nodes < 5 {
                policy.max_nodes
            } else {
                5
            }
        } else {
            half_n
        };
        let half_c = policy.max_chunks_per_branch / 2;
        (w, d, n, if half_c == 0 { 1 } else { half_c })
    } else {
        (
            policy.max_width,
            policy.max_depth,
            policy.max_nodes,
            policy.max_chunks_per_branch,
        )
    };

    let high_observed = match effective_hr {
        Some(hr) => hr >= policy.high_headroom_q7 && !moderate_pressure && !severe_pressure,
        None => false,
    };

    let mut slot_strategy = if high_observed && !confined_zone && width >= 2 {
        SlotStrategy::MultiSlotParallel { max_slots: width }
    } else {
        SlotStrategy::SharedSingleSlot
    };

    if confined_zone {
        if width > 2 {
            width = 2;
        }
        if depth > 2 {
            depth = 2;
        }
        let conf_cap = 1u16 + (width as u16) * (depth as u16 + 1);
        if max_nodes > conf_cap {
            max_nodes = conf_cap;
        }
        let half_c = max_chunks / 2;
        max_chunks = if half_c == 0 { 1 } else { half_c };
        slot_strategy = SlotStrategy::SharedSingleSlot;
    }

    Ok(ExpansionBudget {
        width,
        depth,
        max_nodes,
        max_chunks,
        slot_strategy,
        early_stop_margin: policy.early_stop_margin,
        eps_interior_q7: policy.eps_interior_q7,
        confined_degraded: confined_zone,
    })
}
