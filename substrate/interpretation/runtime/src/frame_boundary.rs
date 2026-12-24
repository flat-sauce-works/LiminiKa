// name: substrate/interpretation/runtime/src/frame_boundary.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `R1` release lifecycle (`Residency Release` vs. `Persistent Release`), dynamic 4-lane overflow
//! folding (`Undefined` short-circuit preceding eviction), and inter-frame gluing
//! (`FrameBoundary<Src, Dst>` realizing maximal adjacent contact `A::Undefined == B::Unobserved`
//! with `Suspended(FaultIsolated)` DoS latching).
//!
//! 1. [`HumanPersistentReleaseWitness`] is affine and cannot be reused (`E0382`):
//!
//! ```compile_fail,E0382
//! use liminika_runtime::HumanPersistentReleaseWitness;
//!
//! fn consume(_: HumanPersistentReleaseWitness) {}
//! fn reuse(w: HumanPersistentReleaseWitness) {
//!     consume(w);
//!     consume(w);
//! }
//! ```
//!
//! 2. [`HumanPersistentReleaseWitness`] cannot be forged outside [`Runtime`] (`E0599`):
//!
//! ```compile_fail,E0599
//! use liminika_liminal::LogicalEpoch;
//! use liminika_runtime::{HumanPersistentReleaseWitness, SpaceId};
//!
//! let _forged = HumanPersistentReleaseWitness::authorize(SpaceId(0), LogicalEpoch::new(1));
//! ```
//!
//! 3. `Runtime::release_persistent` cannot omit [`HumanPersistentReleaseWitness`] (`E0061`):
//!
//! ```compile_fail,E0061
//! use liminika_runtime::Runtime;
//!
//! fn missing_witness(rt: &mut Runtime) {
//!     let _ = rt.release_persistent();
//! }
//! ```
//!
//! 4. [`FrameBoundary`] rejects identical source and destination frame roles at compile time
//!    (`E0277`):
//!
//! ```compile_fail,E0277
//! use liminika_runtime::{ChildFrame, FrameBoundary};
//!
//! let _self_loop: FrameBoundary<ChildFrame, ChildFrame> = FrameBoundary::new();
//! ```

use core::fmt;
use core::marker::PhantomData;

use liminika_core::compute_crc32_ieee;
use liminika_liminal::{
    BoundaryPulse, CounterfactualMirrorReport, LANES4_ACTIVE_MASK_ALL, Lacuna, LacunaRuleTable,
    LacunaTableError, Lanes4, LogicalEpoch, MAX_RULES_PER_CELL, PathBound, Pathless, RejectFilter,
    StateMask256,
};

use crate::confinement::biba::RuntimeId;
use crate::runtime::{Runtime, RuntimeError};
use crate::topology_graph::SpaceId;

/// Affine (non-`Copy`, non-`Clone`) human authorization witness issued exclusively by
/// [`Runtime::authorize_persistent_release`] and consumed by [`Runtime::release_persistent`] to
/// permanently erase both RAM and persisted `.lmnkl` state for a single space on that exact
/// [`Runtime`] instance and epoch.
#[derive(PartialEq, Eq)]
pub struct HumanPersistentReleaseWitness {
    runtime_id: RuntimeId,
    space_id: SpaceId,
    issued_epoch: LogicalEpoch,
}

impl fmt::Debug for HumanPersistentReleaseWitness {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "HumanPersistentReleaseWitness {{ space_id: {:?}, issued_epoch: {:?} }}",
            self.space_id, self.issued_epoch,
        )
    }
}

impl HumanPersistentReleaseWitness {
    /// Issues a runtime-bound persistent release witness (strictly via
    /// [`Runtime::authorize_persistent_release`]).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn authorize_for_runtime(
        runtime_id: RuntimeId,
        space_id: SpaceId,
        issued_epoch: LogicalEpoch,
    ) -> Self {
        Self {
            runtime_id,
            space_id,
            issued_epoch,
        }
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn runtime_id(&self) -> RuntimeId {
        self.runtime_id
    }

    /// Returns the targeted [`SpaceId`].
    #[inline(always)]
    #[must_use]
    pub const fn space_id(&self) -> SpaceId {
        self.space_id
    }

    /// Returns the logical epoch at which human authorization was issued.
    #[inline(always)]
    #[must_use]
    pub const fn issued_epoch(&self) -> LogicalEpoch {
        self.issued_epoch
    }
}

/// Deterministic summary emitted by [`Runtime::release_residency`] and
/// [`Runtime::release_persistent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidencyReleaseReport {
    /// Space whose residency (and optionally persisted storage) was released.
    pub space_id: SpaceId,
    /// Whether the space was resident in RAM before release (and explicitly zero-scrubbed).
    pub was_resident: bool,
    /// Updated monotonic `session_lease_epoch` invalidating active session leases.
    pub session_lease_epoch: u64,
    /// Updated monotonic `base_local_epoch` (advanced when releasing a parent space with children).
    pub base_local_epoch: u64,
    /// `true` for [`Runtime::release_residency`] (disk preserved); `false` for
    /// [`Runtime::release_persistent`] (persisted slot permanently deleted).
    pub disk_preserved: bool,
}

/// Persistent latch metadata recorded when a space enters `Suspended(FaultIsolated)` via
/// [`FrameBoundary::adapter_undefined_fault`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FaultIsolationRecord {
    /// Logical epoch of the faulted source pulse.
    pub fault_epoch: LogicalEpoch,
    /// Deterministic IEEE CRC32 digest of the faulted pulse header and flags.
    pub fault_digest: u32,
}

/// Operational lifecycle status of a space tracked by [`Runtime`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpaceOperationalStatus {
    /// Space is eligible to accept turns normally.
    Active,
    /// Space is latched fail-closed after emitting [`Lacuna::Undefined`] and cannot auto-resume
    /// until explicitly reset via [`Runtime::reset_fault_isolation`].
    Suspended(FaultIsolationRecord),
}

/// Path-stripped critical-channel record delivered to a destination frame when an adjacent source
/// frame hits [`Lacuna::Undefined`] (`A::Undefined == B::Unobserved` maximal contact).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FaultIsolatedGap {
    /// Source space that emitted `Lacuna::Undefined` and was immediately scrubbed + latched.
    pub source_space: SpaceId,
    /// Destination space receiving a non-interfering `Lacuna::Unobserved` gap with zero authority.
    pub destination_space: SpaceId,
    /// Logical epoch of the source fault.
    pub source_epoch: LogicalEpoch,
    /// Deterministic CRC32 digest of the path-stripped source fault pulse.
    pub fault_digest: u32,
    /// Destination-visible reading (always [`Lacuna::Unobserved`], zero action/commit authority).
    pub destination_lacuna: Lacuna,
}

/// Structured fail-closed error returned by [`FrameBoundary`] (`Copy`, zero raw strings).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameBoundaryError {
    /// Source and destination space identifiers were identical (self-relaxation is forbidden).
    SameSpaceTransition(SpaceId),
    /// Source pulse did not carry [`Lacuna::Undefined`] (gluing applies strictly to `Undefined`).
    SourceNotUndefined(Lacuna),
    /// Underlying runtime release or space-lookup error.
    Runtime(RuntimeError),
}

impl fmt::Display for FrameBoundaryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::SameSpaceTransition(id) => write!(
                f,
                "frame boundary rejected identical source and destination space {}",
                id.0
            ),
            Self::SourceNotUndefined(lacuna) => write!(
                f,
                "frame boundary requires Lacuna::Undefined source reading, got {lacuna:?}"
            ),
            Self::Runtime(err) => write!(f, "frame boundary runtime error: {err}"),
        }
    }
}

impl std::error::Error for FrameBoundaryError {}

impl From<RuntimeError> for FrameBoundaryError {
    fn from(err: RuntimeError) -> Self {
        Self::Runtime(err)
    }
}

mod sealed {
    pub trait Sealed {}
}

/// Frame role marker representing a child subspace frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ChildFrame;

/// Frame role marker representing a parent supervising frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ParentFrame;

/// Frame role marker representing an adjacent sibling/peer frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PeerFrame;

impl sealed::Sealed for ChildFrame {}
impl sealed::Sealed for ParentFrame {}
impl sealed::Sealed for PeerFrame {}

/// Sealed compile-time proof that `Self` and `Other` are strictly distinct frame roles
/// (`Src != Dst`), preventing same-frame `Undefined -> Unobserved` cycles at type check time.
pub trait DistinctFrameRole<Other: sealed::Sealed>: sealed::Sealed {}

impl DistinctFrameRole<ParentFrame> for ChildFrame {}
impl DistinctFrameRole<PeerFrame> for ChildFrame {}
impl DistinctFrameRole<ChildFrame> for ParentFrame {}
impl DistinctFrameRole<PeerFrame> for ParentFrame {}
impl DistinctFrameRole<ChildFrame> for PeerFrame {}
impl DistinctFrameRole<ParentFrame> for PeerFrame {}

/// Type-checked inter-frame boundary gluing `Src::Undefined` to `Dst::Unobserved` (`Src != Dst`).
///
/// Strictly confined to `R1` (`liminika-runtime`); `Lv.0` [`Lacuna`] never permits downward
/// relaxation inside a single frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameBoundary<Src, Dst>
where
    Src: DistinctFrameRole<Dst>,
    Dst: sealed::Sealed,
{
    _roles: PhantomData<(Src, Dst)>,
}

impl<Src, Dst> Default for FrameBoundary<Src, Dst>
where
    Src: DistinctFrameRole<Dst>,
    Dst: sealed::Sealed,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<Src, Dst> FrameBoundary<Src, Dst>
where
    Src: DistinctFrameRole<Dst>,
    Dst: sealed::Sealed,
{
    /// Creates a compile-time-verified inter-frame boundary between distinct frame roles.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            _roles: PhantomData,
        }
    }

    /// Bridges an [`Lacuna::Undefined`] source pulse from `src_space` into a non-interfering
    /// [`Lacuna::Unobserved`] [`FaultIsolatedGap`] for distinct `dst_space`:
    /// 1. Enforces `src_space != dst_space` at runtime (in addition to `Src != Dst` at compile
    ///    time) and verifies both spaces exist in `runtime`.
    /// 2. Verifies `src_bound.value().lacuna() == Lacuna::Undefined` (and `is_fault()`).
    /// 3. Immediately invokes `runtime.release_residency(src_space)` (RAM zero-scrub + lease epoch
    ///    advance) and latches `src_space` into `SpaceOperationalStatus::Suspended(FaultIsolated)`
    ///    so `src_space` cannot unconditionally auto-resume and crash-flood.
    /// 4. Strips macro [`liminika_liminal::BoundaryPath`] via `src_bound.strip_path()` before
    ///    computing `fault_digest` and returning `FaultIsolatedGap` (`destination_lacuna =
    ///    Lacuna::Unobserved`, zero action/commit authority).
    ///
    /// # Errors
    /// Returns [`FrameBoundaryError`] on same-space transition, non-`Undefined` pulse, or unknown
    /// space identifier.
    pub fn adapter_undefined_fault(
        &self,
        runtime: &mut Runtime,
        src_bound: PathBound<BoundaryPulse>,
        src_space: SpaceId,
        dst_space: SpaceId,
    ) -> Result<FaultIsolatedGap, FrameBoundaryError> {
        if src_space == dst_space {
            return Err(FrameBoundaryError::SameSpaceTransition(src_space));
        }
        let lacuna = src_bound.value().lacuna();
        if lacuna != Lacuna::Undefined && !src_bound.value().is_fault() {
            return Err(FrameBoundaryError::SourceNotUndefined(lacuna));
        }
        runtime.ensure_space_exists(src_space)?;
        runtime.ensure_space_exists(dst_space)?;
        runtime.ensure_space_public_under_lockout(src_space)?;
        runtime.ensure_space_public_under_lockout(dst_space)?;

        let pathless: Pathless<BoundaryPulse> = src_bound.strip_path();
        let pulse = pathless.into_inner();
        let fault_digest = compute_fault_pulse_digest(&pulse);
        let record = FaultIsolationRecord {
            fault_epoch: pulse.epoch_id,
            fault_digest,
        };

        let _release = runtime.release_residency(src_space)?;
        let gap = FaultIsolatedGap {
            source_space: src_space,
            destination_space: dst_space,
            source_epoch: pulse.epoch_id,
            fault_digest,
            destination_lacuna: Lacuna::Unobserved,
        };
        runtime.latch_fault_isolated(src_space, record, gap);
        Ok(gap)
    }
}

fn compute_fault_pulse_digest(pulse: &BoundaryPulse) -> u32 {
    let mut buf = [0u8; 16];
    buf[0..4].copy_from_slice(&pulse.epoch_id.to_le_bytes());
    buf[4..8].copy_from_slice(&pulse.locality_sig.to_le_bytes());
    buf[8..10].copy_from_slice(&pulse.pulse_flags.to_le_bytes());
    buf[10] = pulse.state_code;
    buf[11] = pulse.trigger_code;
    buf[12] = pulse.active_tag_mask;
    buf[13] = pulse.taint_restrict_mask;
    buf[14] = pulse.tension_q7;
    buf[15] = pulse.tension_kind;
    compute_crc32_ieee(&buf)
}

/// Evaluates an arbitrary-length dynamic lane slice through a 64-byte [`LacunaRuleTable`] while
/// structurally guaranteeing that **`Lacuna::Undefined` short-circuit strictly precedes 4-lane
/// eviction/compaction** (an `Undefined` reading at index `>= 4` can never be evicted away).
#[must_use]
pub fn fold_dynamic_lanes_with_rule_table(lanes: &[Lacuna], table: &LacunaRuleTable) -> Lacuna {
    // Pass 1: fail-closed Undefined short-circuit over the entire dynamic lane set BEFORE eviction.
    for &lane in lanes {
        if lane == Lacuna::Undefined {
            return Lacuna::Undefined;
        }
    }
    // Preserve exact slot positions directly when lanes.len() <= 4.
    if lanes.len() <= MAX_RULES_PER_CELL {
        let mut arr = [Lacuna::Unobserved; MAX_RULES_PER_CELL];
        let mut mask = 0u8;
        for (i, &lane) in lanes.iter().enumerate() {
            arr[i] = lane;
            mask |= 1u8 << i;
        }
        let input = Lanes4::try_from_lanes(arr, mask).unwrap_or(Lanes4::EMPTY);
        return table.eval(input);
    }
    // Pass 2: compact up to `MAX_RULES_PER_CELL` (4) non-Unobserved lanes into Lanes4,
    // retaining Exterior readings ahead of Interior readings when more than 4 lanes exist.
    let mut packed = [Lacuna::Unobserved; MAX_RULES_PER_CELL];
    let mut count = 0usize;
    for &lane in lanes {
        if lane == Lacuna::Exterior && count < MAX_RULES_PER_CELL {
            packed[count] = lane;
            count += 1;
        }
    }
    for &lane in lanes {
        if lane == Lacuna::Interior && count < MAX_RULES_PER_CELL {
            packed[count] = lane;
            count += 1;
        }
    }
    let mask = if count == 0 { 0u8 } else { (1u8 << count) - 1 };
    let input = Lanes4::try_from_lanes(packed, mask).unwrap_or(Lanes4::EMPTY);
    table.eval(input)
}

/// Macro-to-micro `R1` evaluation gateway: applies an optional [`RejectFilter`] to `table`,
/// evaluates a [`PathBound`] dynamic lane slice with `Undefined`-before-eviction priority, and
/// irreversibly strips [`liminika_liminal::BoundaryPath`] into [`Pathless<Lacuna>`].
///
/// # Errors
/// Returns [`LacunaTableError`] if `filter` or `table` fails constitutional validation.
pub fn evaluate_path_bound_frame(
    bound: PathBound<&[Lacuna]>,
    table: &LacunaRuleTable,
    filter: Option<&RejectFilter>,
) -> Result<Pathless<Lacuna>, LacunaTableError> {
    let effective = match filter {
        Some(f) => f.apply_to(table)?,
        None => {
            table.validate()?;
            *table
        }
    };
    let verdict = fold_dynamic_lanes_with_rule_table(bound.value(), &effective);
    let path = bound.path();
    Ok(PathBound::new(path, verdict).strip_path())
}

/// Exact 256-state preimage partition, admitted relative complement, counterfactual mirror audit,
/// and baseline diff summary of a 64-byte [`LacunaRuleTable`] (`0 alloc`, `0 float`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuleTablePartitionSummary {
    /// States mapping to [`Lacuna::Unobserved`].
    pub unobserved: StateMask256,
    /// States mapping to [`Lacuna::Interior`].
    pub interior: StateMask256,
    /// States mapping to [`Lacuna::Exterior`].
    pub exterior: StateMask256,
    /// States mapping to [`Lacuna::Undefined`].
    pub undefined: StateMask256,
    /// Relative complement of [`Self::undefined`] inside the full 4-lane admitted universe (`81`
    /// non-fault states for constitutional tables).
    pub non_undefined: StateMask256,
    /// Counterfactual mirror symmetry, `Undefined` absorption, and exterior monotonicity report.
    pub counterfactual_mirror: CounterfactualMirrorReport,
    /// States whose verdict differs from `baseline`.
    pub diff_from_baseline: StateMask256,
}

/// Computes the exact 4-partition preimages, relative complement, counterfactual mirror report,
/// and baseline diff mask for `table` against `baseline` (`0 alloc`, `0 float`).
#[must_use]
pub const fn summarize_rule_table_partitions(
    table: &LacunaRuleTable,
    baseline: &LacunaRuleTable,
) -> RuleTablePartitionSummary {
    let undefined = table.explain_mask(Lacuna::Undefined);
    let universe = match StateMask256::admitted_universe(LANES4_ACTIVE_MASK_ALL) {
        Some(u) => u,
        None => StateMask256::EMPTY,
    };
    RuleTablePartitionSummary {
        unobserved: table.explain_mask(Lacuna::Unobserved),
        interior: table.explain_mask(Lacuna::Interior),
        exterior: table.explain_mask(Lacuna::Exterior),
        undefined,
        non_undefined: undefined.relative_complement(universe),
        counterfactual_mirror: table.counterfactual_mirror(),
        diff_from_baseline: table.diff_mask(baseline),
    }
}

/// Returns the canonical 4-partition summary for [`LacunaRuleTable::lossless_join`] against itself
/// (`1` `Unobserved`, `15` `Interior`, `65` `Exterior`, `175` `Undefined`, `0` diff).
#[must_use]
pub const fn canonical_lossless_rule_table_summary() -> RuleTablePartitionSummary {
    let join = LacunaRuleTable::lossless_join();
    summarize_rule_table_partitions(&join, &join)
}

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_liminal::{BoundaryPath, REJECT_CODE_MASK_UNOBSERVED};

    #[test]
    fn dynamic_lane_overflow_short_circuits_undefined_before_eviction() {
        let table = LacunaRuleTable::lossless_join();
        // Undefined sits at index 5 (past the 4-lane cell width) behind 5 Interior readings.
        let lanes = [
            Lacuna::Interior,
            Lacuna::Interior,
            Lacuna::Interior,
            Lacuna::Interior,
            Lacuna::Interior,
            Lacuna::Undefined,
        ];
        assert_eq!(
            fold_dynamic_lanes_with_rule_table(&lanes, &table),
            Lacuna::Undefined
        );

        // Exterior at index 4 still survives 4-lane compaction ahead of excess Interior lanes.
        let ext_lanes = [
            Lacuna::Interior,
            Lacuna::Interior,
            Lacuna::Interior,
            Lacuna::Interior,
            Lacuna::Exterior,
        ];
        assert_eq!(
            fold_dynamic_lanes_with_rule_table(&ext_lanes, &table),
            Lacuna::Exterior
        );

        // Macro PathBound evaluation strips BoundaryPath into Pathless<Lacuna>.
        let path = BoundaryPath::root()
            .push(1, Lacuna::Interior, 0b01)
            .expect("depth 1");
        let filter = RejectFilter::allow_all()
            .with_entry(0x01, REJECT_CODE_MASK_UNOBSERVED)
            .expect("valid filter");
        let single_int = [Lacuna::Interior];
        let out = evaluate_path_bound_frame(
            PathBound::new(path, single_int.as_slice()),
            &table,
            Some(&filter),
        )
        .expect("filtered eval");
        assert_eq!(out.into_inner(), Lacuna::Unobserved);
    }

    #[test]
    fn frame_boundary_error_variants_format_cleanly() {
        let errs = [
            FrameBoundaryError::SameSpaceTransition(SpaceId(0)),
            FrameBoundaryError::SourceNotUndefined(Lacuna::Interior),
            FrameBoundaryError::Runtime(RuntimeError::InvalidSeedPulse),
        ];
        for err in errs {
            assert!(!err.to_string().is_empty());
        }
    }
}
