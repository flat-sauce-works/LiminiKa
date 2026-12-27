// name: substrate/interpretation/runtime/src/overlay.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bounded `local_only` ephemeral overlay pool ([`OverlayPool`]) layered over an immutable
//! [`crate::TopologyGraph`] (`0 unsafe`, `0 float`, `0 std::fs`, `0 std::net`, WASM-compatible).
//!
//! Enforces `INV-23` (`ephemeral-overlay-confinement`) by construction:
//! - **Independent generational handle**: [`OverlayHandle`] is structurally distinct from
//!   [`SpaceId`] so overlay handles can never alias public `SpaceId` slots or leak into
//!   `TopologyGraph` / `PublicOnly` projections.
//! - **Strict `local_only` boundary**: spawning is rejected fail-closed ([`OverlayError::NotLocalOnly`])
//!   unless the anchor space in [`crate::TopologyGraph`] is statically `is_local_only == true` and
//!   local-plane [`crate::BoundaryStrain`] meets the configured threshold.
//! - **Immutable graph & `t - 1` `observes` boundary**: overlays never mutate [`crate::TopologyGraph`]
//!   (`public_base_crc32` and `map_crc32` stay bit-exact) and read cross-space context
//!   strictly from the committed prior-epoch (`t - 1`) `LocalInclusive` telemetry latch.
//! - **Zero disk persistence & zero-residue `delete_state`**: unpromoted overlays never write to
//!   [`crate::SpaceStateStore`] or `.lmnkl`. Explicit disposal or
//!   [`liminika_kernel::EnergyTrace`] decay to `0` scrubs every transient state struct
//!   (`KernelState`, `TraceBank`, `BoundBank`, `BoundaryPulse`, `EnergyTrace`) with
//!   `core::hint::black_box`, releases the slot, and advances the slot's monotonic generation so
//!   prior handles fail closed with [`OverlayError::StaleHandle`].
//! - **Quarantined `Clearance<Commit>` promotion**: promotion requires consuming an affine,
//!   epoch-bound `Lv.1`
//!   [`liminika_liminal::Clearance`]`<`[`liminika_liminal::Commit`]`, `[`liminika_kernel::JunctionMatchInfo`]`>`
//!   carrying zero `UNTRUSTED_IN` and zero `RESTRICT_EPHEMERAL`, and keeps the promoted record
//!   strictly `local_only`.

use core::hint::black_box;
use std::fmt;

use liminika_core::{BoundBank, TraceBank, TraceDeposit};
use liminika_kernel::{
    ContactLens, EnergyTrace, JunctionMatchInfo, JunctionPolicy, KernelInput, KernelPolicy,
    KernelState, PhysicalBoundSpec, ResidualPolicy, ValidatedTopologyRef, step_kernel_validated,
};
use liminika_liminal::{
    BoundaryPulse, Clearance, Commit, LogicalEpoch, MAX_PORTS, POLICY_TAG_LOCAL_ONLY,
    POLICY_TAG_UNTRUSTED_IN, PULSE_FLAG_OBSERVED, PolicyTag, PortObservation, Q7_MAX, Q15_UNIT,
    RESTRICT_EPHEMERAL, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, scrub_bytes_in_place,
};

use crate::confinement::{BibaIntegrityPin, ProvenanceMismatch, ProvenancePin4, ProvenanceStatus};
use crate::state_store::RUNTIME_TRACE_CAP;
use crate::telemetry::{AxisTelemetrySource, RUNTIME_BOUND_AXES};
use crate::telemetry_map::{BOUNDARY_STRAIN_OVERLAY_THRESHOLD, BoundaryStrain};
use crate::topology_graph::{SpaceId, TopologyGraph};

/// Maximum concurrent `local_only` ephemeral overlays permitted inside one [`OverlayPool`] (`16`).
pub const MAX_EPHEMERAL_OVERLAYS: usize = 16;

/// Hard upper bound on retained [`PromotedOverlayRecord`] entries inside one [`OverlayPool`]
/// (`64`, ring-evicting the oldest record on overflow to guarantee bounded RAM across 100k+ turns).
pub const MAX_PROMOTED_OVERLAY_RECORDS: usize = 64;

/// Default initial [`EnergyTrace`] level assigned to a newly spawned ephemeral overlay (`64`).
pub const DEFAULT_OVERLAY_ENERGY_Q7: u8 = 64;

/// Default non-stalling [`EnergyTrace`] decay shift for ephemeral overlays (`2`).
pub const DEFAULT_OVERLAY_DECAY_SHIFT: u8 = 2;

/// Independent generational handle identifying a `local_only` ephemeral overlay.
///
/// Structurally disjoint from [`SpaceId`]: passing an [`OverlayHandle`] to any [`TopologyGraph`]
/// or [`crate::Runtime`] API expecting a [`SpaceId`] is rejected at compile time:
///
/// ```compile_fail,E0308
/// use liminika_runtime::{OverlayHandle, TopologyGraph};
///
/// fn reject_overlay_handle_as_space_id(graph: &TopologyGraph, handle: OverlayHandle) {
///     let _ = graph.node(handle);
/// }
/// ```
///
/// Promotion into the local-only promoted ledger strictly requires an affine
/// `Clearance<Commit, JunctionMatchInfo>` (never `Clearance<Action, _>`):
///
/// ```compile_fail,E0308
/// use liminika_runtime::{Runtime, OverlayHandle};
/// use liminika_kernel::JunctionMatchInfo;
/// use liminika_liminal::{Action, Clearance, LogicalEpoch};
///
/// fn reject_action_clearance_for_overlay_promotion(
///     rt: &mut Runtime,
///     handle: OverlayHandle,
///     action: Clearance<Action, JunctionMatchInfo>,
/// ) {
///     let _ = rt.promote_ephemeral_overlay(handle, action, LogicalEpoch::new(1));
/// }
/// ```
///
/// Basic spawn request construction:
///
/// ```
/// use liminika_runtime::{
///     BOUNDARY_STRAIN_OVERLAY_THRESHOLD, MAX_EPHEMERAL_OVERLAYS, OverlaySpawnRequest, SpaceId,
/// };
///
/// let req = OverlaySpawnRequest::for_local_space(SpaceId(0), 0x1234_5678);
/// assert_eq!(req.anchor_space, SpaceId(0));
/// assert_eq!(req.min_strain_threshold, BOUNDARY_STRAIN_OVERLAY_THRESHOLD);
/// assert!(MAX_EPHEMERAL_OVERLAYS >= 1);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OverlayHandle {
    slot: u16,
    generation: u32,
    biba_pin: BibaIntegrityPin,
}

impl OverlayHandle {
    #[inline(always)]
    pub(crate) const fn new(slot: u16, generation: u32, biba_pin: BibaIntegrityPin) -> Self {
        Self {
            slot,
            generation,
            biba_pin,
        }
    }

    /// Returns the bounded slot index inside [`OverlayPool`] (`0..capacity`).
    #[inline(always)]
    #[must_use]
    pub const fn slot_index(self) -> u16 {
        self.slot
    }

    /// Returns the monotonic slot generation (`>= 1`).
    #[inline(always)]
    #[must_use]
    pub const fn generation(self) -> u32 {
        self.generation
    }

    /// Returns the orthogonal [`BibaIntegrityPin`] (`public_base_crc32`, `base_macro_epoch`)
    /// stamped onto this overlay at spawn time.
    #[inline(always)]
    #[must_use]
    pub const fn biba_pin(self) -> BibaIntegrityPin {
        self.biba_pin
    }
}

/// Structured fail-closed error returned by [`OverlayPool`] and [`crate::Runtime`] overlay
/// lifecycle APIs (`Copy`, zero raw strings).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlayError {
    /// Target anchor space does not exist in the immutable [`TopologyGraph`].
    UnknownAnchorSpace(SpaceId),
    /// Overlay creation is strictly confined to `local_only` spaces; public anchors are rejected.
    NotLocalOnly(SpaceId),
    /// Local-plane [`BoundaryStrain`] has not reached the required spawn threshold.
    StrainBelowThreshold {
        /// Observed local-plane strain level.
        current: u16,
        /// Minimum strain level required to authorize overlay creation.
        required: u16,
    },
    /// Bounded [`OverlayPool`] capacity (`<= MAX_EPHEMERAL_OVERLAYS`) is full.
    PoolCapacityExhausted {
        /// Configured bounded slot capacity.
        capacity: usize,
    },
    /// Handle references an out-of-range, empty, discarded, expired, or generation-mismatched slot.
    StaleHandle(OverlayHandle),
    /// Promotion rejected because the `Clearance<Commit, JunctionMatchInfo>` failed epoch binding,
    /// taint quarantine (`UNTRUSTED_IN` / `RESTRICT_EPHEMERAL`), or anchor confinement checks.
    InvalidPromotionClearance,
    /// Overlay energy reached `0` before promotion and was cleared fail-closed.
    OverlayDecayed(OverlayHandle),
    /// Anchor space is currently fault-isolated (`Suspended(FaultIsolated)`) and refuses overlay
    /// spawn, stepping, or promotion fail-closed.
    AnchorFaultIsolated(SpaceId),
    /// Handle was minted by a different [`crate::Runtime`] instance (cross-runtime injection
    /// rejected fail-closed via non-public `RuntimeId`, even across identical blueprints).
    RuntimeMismatch,
    /// Handle or slot [`BibaIntegrityPin`] disagreed with the runtime's
    /// `(public_base_crc32, public_macro_epoch)` (public-plane drift or graph mismatch).
    IntegrityPinMismatch {
        /// Expected `public_base_crc32` recorded in the overlay handle or slot.
        expected_crc32: u32,
        /// Observed `public_base_crc32` on the target runtime.
        observed_crc32: u32,
        /// Expected `public_macro_epoch` recorded in the overlay handle or slot.
        expected_macro_epoch: u32,
        /// Observed `public_macro_epoch` on the target runtime.
        observed_macro_epoch: u32,
    },
    /// A `Frozen` or `Reserved` direct parent of the overlay anchor advanced externally or faulted,
    /// disabling the overlay fail-closed.
    ProvenanceDisabled(ProvenanceMismatch),
    /// A `Protected` (required-guard) direct parent of the overlay anchor advanced externally or
    /// entered `Suspended(FaultIsolated)`.
    ProtectedParentViolation(ProvenanceMismatch),
    /// Irreversible `PublicOnly` broadcast lockout is active; all confined overlay operations are
    /// denied fail-closed.
    BroadcastLockoutActive,
}

impl fmt::Display for OverlayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnknownAnchorSpace(id) => {
                write!(f, "unknown overlay anchor space {}", id.0)
            }
            Self::NotLocalOnly(id) => {
                write!(
                    f,
                    "space {} is not local_only; ephemeral overlay denied",
                    id.0
                )
            }
            Self::StrainBelowThreshold { current, required } => write!(
                f,
                "local boundary strain {current} is below required overlay threshold {required}"
            ),
            Self::PoolCapacityExhausted { capacity } => {
                write!(f, "ephemeral overlay pool exhausted (capacity {capacity})")
            }
            Self::StaleHandle(handle) => write!(
                f,
                "stale ephemeral overlay handle (slot {}, gen {})",
                handle.slot, handle.generation
            ),
            Self::InvalidPromotionClearance => f.write_str(
                "overlay promotion clearance failed epoch binding or confinement quarantine",
            ),
            Self::OverlayDecayed(handle) => write!(
                f,
                "ephemeral overlay decayed before promotion (slot {}, gen {})",
                handle.slot, handle.generation
            ),
            Self::AnchorFaultIsolated(id) => write!(
                f,
                "overlay anchor space {} is fault-isolated; overlay operation denied",
                id.0
            ),
            Self::RuntimeMismatch => f.write_str(
                "overlay handle belongs to a different runtime instance; cross-runtime injection denied",
            ),
            Self::IntegrityPinMismatch {
                expected_crc32,
                observed_crc32,
                expected_macro_epoch,
                observed_macro_epoch,
            } => write!(
                f,
                "overlay Biba integrity pin mismatch (expected crc=0x{expected_crc32:08X}/ep={expected_macro_epoch}, \
                 observed crc=0x{observed_crc32:08X}/ep={observed_macro_epoch})",
            ),
            Self::ProvenanceDisabled(m) => write!(
                f,
                "overlay disabled by parent {} (slot {}) drift (pinned={}, observed={})",
                m.parent_id.0, m.parent_slot, m.pinned_epoch, m.observed_epoch
            ),
            Self::ProtectedParentViolation(m) => write!(
                f,
                "overlay protected parent {} (slot {}) violation (pinned={}, observed={})",
                m.parent_id.0, m.parent_slot, m.pinned_epoch, m.observed_epoch
            ),
            Self::BroadcastLockoutActive => f.write_str(
                "public-only broadcast lockout is active; confined overlay operation denied",
            ),
        }
    }
}

impl std::error::Error for OverlayError {}

/// Declarative spawn parameters for creating a `local_only` ephemeral overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverlaySpawnRequest {
    /// Existing `local_only` anchor space inside [`TopologyGraph`].
    pub anchor_space: SpaceId,
    /// Minimum local-plane [`BoundaryStrain::level`] required to spawn (`0` allows test spawning).
    pub min_strain_threshold: u16,
    /// Initial [`EnergyTrace`] level in Q0.7 (`1..=127`).
    pub initial_energy_q7: u8,
    /// Non-stalling [`EnergyTrace`] decay shift (`0..=7`).
    pub decay_shift: u8,
    /// 4x8-bit locality signature hint stamped onto the transient overlay.
    pub locality_sig: u32,
}

impl OverlaySpawnRequest {
    /// Builds a default `local_only` overlay spawn request requiring
    /// [`BOUNDARY_STRAIN_OVERLAY_THRESHOLD`].
    #[inline(always)]
    #[must_use]
    pub const fn for_local_space(anchor_space: SpaceId, locality_sig: u32) -> Self {
        Self {
            anchor_space,
            min_strain_threshold: BOUNDARY_STRAIN_OVERLAY_THRESHOLD,
            initial_energy_q7: DEFAULT_OVERLAY_ENERGY_Q7,
            decay_shift: DEFAULT_OVERLAY_DECAY_SHIFT,
            locality_sig,
        }
    }
}

/// Observable result of stepping one active `local_only` ephemeral overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverlayStepOutcome {
    /// Handle of the stepped overlay (stale immediately when [`Self::expired`] is `true`).
    pub handle: OverlayHandle,
    /// Resulting `64 B` [`BoundaryPulse`] emitted strictly inside the transient overlay.
    pub pulse: BoundaryPulse,
    /// Remaining [`EnergyTrace`] level in Q0.7 after this step's decay (`0` if expired).
    pub remaining_energy_q7: u8,
    /// Prior-epoch (`t - 1`) `LocalInclusive` telemetry epoch observed during this step.
    pub observed_prior_epoch: LogicalEpoch,
    /// `true` when decay reached `0` and `delete_state` scrubbed and released the slot.
    pub expired: bool,
}

/// Read-only snapshot of an active `local_only` ephemeral overlay exposed strictly under
/// [`crate::TelemetryScope::LocalInclusive`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverlaySnapshot {
    /// Active generational handle.
    pub handle: OverlayHandle,
    /// `local_only` anchor space inside [`TopologyGraph`].
    pub anchor_space: SpaceId,
    /// Remaining [`EnergyTrace`] level in Q0.7 (`1..=127`).
    pub energy_q7: u8,
    /// Cumulative overlay step turns executed.
    pub step_count: u32,
    /// Active overlay locality signature.
    pub locality_sig: u32,
    /// Latest committed `t - 1` epoch observed via the read-only `observes` boundary.
    pub observed_prior_epoch: LogicalEpoch,
    /// Latest transient `64 B` [`BoundaryPulse`].
    pub last_pulse: BoundaryPulse,
}

/// Immutable record of an ephemeral overlay promoted via `Clearance<Commit, JunctionMatchInfo>`.
///
/// Strictly confined to the local-only ledger (`is_local_only == true` and
/// `RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS`), never entering `PublicOnly` views or `.lmnkp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromotedOverlayRecord {
    /// `local_only` anchor space inside [`TopologyGraph`].
    pub anchor_space: SpaceId,
    /// Locality signature preserved from the promoted overlay.
    pub locality_sig: u32,
    /// Local macro epoch at which the `Clearance<Commit>` promotion succeeded.
    pub promoted_at_epoch: LogicalEpoch,
    /// Always `true` (promotion never elevates a `local_only` overlay to portable/public scope).
    pub is_local_only: bool,
    /// Monotonic upward confinement mask (`RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS`).
    pub restrict_mask: u8,
    /// Total overlay steps completed prior to promotion.
    pub step_count: u32,
    /// Final `64 B` [`BoundaryPulse`] before promotion consumption.
    pub last_pulse: BoundaryPulse,
}

/// Bounded summary of [`OverlayPool`] state exposed strictly under
/// [`crate::TelemetryScope::LocalInclusive`] (`None` under `PublicOnly`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverlayPoolSummary {
    /// Currently live unpromoted overlays.
    pub active_count: usize,
    /// Hard slot capacity (`<= MAX_EPHEMERAL_OVERLAYS`).
    pub capacity: usize,
    /// Total overlays promoted via verified `Clearance<Commit>`.
    pub promoted_count: usize,
    /// Cumulative overlays scrubbed and released via `delete_state`.
    pub deleted_count: u64,
    /// Cumulative overlays automatically scrubbed upon `EnergyTrace` decay to `0`.
    pub expired_count: u64,
}

struct OverlayTransientState {
    anchor_space: SpaceId,
    biba_pin: BibaIntegrityPin,
    energy: EnergyTrace,
    decay_shift: u8,
    kernel_state: KernelState,
    trace_bank: TraceBank<RUNTIME_TRACE_CAP>,
    bound_bank: BoundBank<RUNTIME_BOUND_AXES>,
    last_pulse: BoundaryPulse,
    observed_prior_epoch: LogicalEpoch,
    step_count: u32,
    locality_sig: u32,
}

impl OverlayTransientState {
    fn new(
        anchor_space: SpaceId,
        biba_pin: BibaIntegrityPin,
        bound_bank: BoundBank<RUNTIME_BOUND_AXES>,
        initial_energy_q7: u8,
        decay_shift: u8,
        locality_sig: u32,
        observed_prior_epoch: LogicalEpoch,
    ) -> Self {
        let clamped_energy = initial_energy_q7.clamp(1, Q7_MAX);
        Self {
            anchor_space,
            biba_pin,
            // Floor is strictly 0 so unpromoted overlays always decay cleanly to empty.
            energy: EnergyTrace::new(clamped_energy, 0),
            decay_shift: decay_shift.min(7),
            kernel_state: KernelState::new(0, 0),
            trace_bank: TraceBank::empty(),
            bound_bank,
            last_pulse: BoundaryPulse::zeroed(),
            observed_prior_epoch,
            step_count: 0,
            locality_sig,
        }
    }

    /// Explicitly overwrites every transient state bank, pulse, and scalar with zero/empty values
    /// through `core::hint::black_box` and `scrub_bytes_in_place` so discarded or expired overlays
    /// leave zero RAM residue.
    fn zero_scrub(&mut self) {
        self.anchor_space = SpaceId(0);
        self.biba_pin = BibaIntegrityPin::zeroed();
        self.energy = EnergyTrace::empty();
        self.decay_shift = 0;
        self.kernel_state = KernelState::new(0, 0);
        self.trace_bank = TraceBank::empty();
        if let Some(clean) = BoundBank::new(
            [PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40); RUNTIME_BOUND_AXES],
            [0; RUNTIME_BOUND_AXES],
        ) {
            self.bound_bank = clean;
        }
        self.last_pulse = BoundaryPulse::zeroed();
        self.observed_prior_epoch = LogicalEpoch::ZERO;
        self.step_count = 0;
        self.locality_sig = 0;
        let _ = black_box(&self.anchor_space);
        let _ = black_box(&self.biba_pin);
        let _ = black_box(&self.energy);
        let _ = black_box(&self.kernel_state);
        let _ = black_box(&self.bound_bank);
        let _ = black_box(&self.last_pulse);
        let _ = black_box(&self.trace_bank);
        let _ = black_box(&self.observed_prior_epoch);
        let _ = black_box(&self.step_count);
        let _ = black_box(&self.locality_sig);
        let mut barrier = [0u8; 8];
        scrub_bytes_in_place(&mut barrier);
    }
}

impl Drop for OverlayTransientState {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

struct OverlaySlot {
    generation: u32,
    state: Option<OverlayTransientState>,
}

impl OverlaySlot {
    const fn empty() -> Self {
        Self {
            generation: 1,
            state: None,
        }
    }

    fn delete_state(&mut self) -> bool {
        if let Some(st) = self.state.as_mut() {
            st.zero_scrub();
        }
        if let Some(st) = self.state.take() {
            drop(st);
            self.generation = next_generation(self.generation);
            true
        } else {
            false
        }
    }
}

#[inline(always)]
const fn next_generation(current: u32) -> u32 {
    let next = current.wrapping_add(1);
    if next == 0 { 1 } else { next }
}

pub(crate) struct OverlayStepParams<'a> {
    pub(crate) topology: ValidatedTopologyRef<'a>,
    pub(crate) bound_specs: [PhysicalBoundSpec; RUNTIME_BOUND_AXES],
    pub(crate) residual: ResidualPolicy,
    pub(crate) space_tag: u16,
    pub(crate) base_input: &'a KernelInput,
    pub(crate) telemetry: &'a dyn AxisTelemetrySource,
    pub(crate) prior_view_obs: PortObservation,
    pub(crate) prior_epoch: LogicalEpoch,
}

/// Bounded RAM-only pool of `local_only` ephemeral overlays (`0` disk writes, `0` public leakage).
pub struct OverlayPool {
    slots: Box<[OverlaySlot]>,
    active_count: usize,
    promoted: Vec<PromotedOverlayRecord>,
    deleted_count: u64,
    expired_count: u64,
}

impl fmt::Debug for OverlayPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "OverlayPool {{ capacity: {}, active_count: {}, promoted_count: {}, \
             deleted_count: {}, expired_count: {} }}",
            self.slots.len(),
            self.active_count,
            self.promoted.len(),
            self.deleted_count,
            self.expired_count,
        )
    }
}

impl OverlayPool {
    fn scrub_promoted_records(&mut self) {
        for rec in &mut self.promoted {
            *rec = PromotedOverlayRecord {
                anchor_space: SpaceId(0),
                locality_sig: 0,
                promoted_at_epoch: LogicalEpoch::ZERO,
                is_local_only: true,
                restrict_mask: 0,
                step_count: 0,
                last_pulse: BoundaryPulse::zeroed(),
            };
        }
        let _ = black_box(self.promoted.as_slice());
        self.promoted.clear();
        let mut barrier = [0u8; 8];
        scrub_bytes_in_place(&mut barrier);
    }
}

impl Drop for OverlayPool {
    fn drop(&mut self) {
        for slot in self.slots.iter_mut() {
            let _ = slot.delete_state();
        }
        self.scrub_promoted_records();
        let mut barrier = [0u8; 8];
        scrub_bytes_in_place(&mut barrier);
    }
}

fn verify_overlay_pin(
    pin: ProvenancePin4,
    current_base: ProvenancePin4,
    observe_parent: &mut impl FnMut(SpaceId) -> (u32, bool),
) -> Result<(), OverlayError> {
    match pin.verify_for_runtime(
        current_base.runtime_id(),
        current_base.public_base_crc32(),
        current_base.public_macro_epoch(),
        observe_parent,
    ) {
        ProvenanceStatus::Valid => Ok(()),
        ProvenanceStatus::RuntimeMismatch => Err(OverlayError::RuntimeMismatch),
        ProvenanceStatus::Disabled(mismatch) => Err(OverlayError::ProvenanceDisabled(mismatch)),
        ProvenanceStatus::ProtectedViolation(mismatch) => {
            Err(OverlayError::ProtectedParentViolation(mismatch))
        }
        ProvenanceStatus::BaseDrift {
            expected_crc32,
            observed_crc32,
            expected_macro_epoch,
            observed_macro_epoch,
        } => Err(OverlayError::IntegrityPinMismatch {
            expected_crc32,
            observed_crc32,
            expected_macro_epoch,
            observed_macro_epoch,
        }),
    }
}

pub(crate) struct OverlayPromoteParams {
    pub(crate) handle: OverlayHandle,
    pub(crate) current_base: ProvenancePin4,
    pub(crate) clearance: Clearance<Commit, JunctionMatchInfo>,
    pub(crate) expected_epoch: LogicalEpoch,
    pub(crate) current_macro_epoch: LogicalEpoch,
}

impl OverlayPool {
    /// Allocates a clean bounded [`OverlayPool`] with `capacity` clamped to
    /// `1..=MAX_EPHEMERAL_OVERLAYS`.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.clamp(1, MAX_EPHEMERAL_OVERLAYS);
        let slots: Vec<OverlaySlot> = (0..cap).map(|_| OverlaySlot::empty()).collect();
        Self {
            slots: slots.into_boxed_slice(),
            active_count: 0,
            promoted: Vec::new(),
            deleted_count: 0,
            expired_count: 0,
        }
    }

    /// Returns a compact summary of live, promoted, deleted, and expired overlay counts.
    #[inline]
    #[must_use]
    pub(crate) fn summary(&self) -> OverlayPoolSummary {
        OverlayPoolSummary {
            active_count: self.active_count,
            capacity: self.slots.len(),
            promoted_count: self.promoted.len(),
            deleted_count: self.deleted_count,
            expired_count: self.expired_count,
        }
    }

    /// Returns a read-only [`OverlaySnapshot`] when `handle` is live, generation-matched, and
    /// carries the slot's [`BibaIntegrityPin`].
    #[must_use]
    pub(crate) fn snapshot(&self, handle: OverlayHandle) -> Option<OverlaySnapshot> {
        let slot = self.slots.get(usize::from(handle.slot))?;
        if slot.generation != handle.generation {
            return None;
        }
        let st = slot.state.as_ref()?;
        if st.biba_pin != handle.biba_pin {
            return None;
        }
        Some(OverlaySnapshot {
            handle,
            anchor_space: st.anchor_space,
            energy_q7: st.energy.level_q7,
            step_count: st.step_count,
            locality_sig: st.locality_sig,
            observed_prior_epoch: st.observed_prior_epoch,
            last_pulse: st.last_pulse,
        })
    }

    /// Returns the slice of `local_only` records promoted via verified `Clearance<Commit>`.
    #[inline]
    #[must_use]
    pub(crate) fn promoted_records(&self) -> &[PromotedOverlayRecord] {
        &self.promoted
    }

    /// Returns `true` if any slot currently retains live transient overlay state in RAM.
    #[must_use]
    pub(crate) fn has_transient_residue(&self) -> bool {
        self.slots.iter().any(|s| s.state.is_some())
    }

    pub(crate) fn spawn(
        &mut self,
        graph: &TopologyGraph,
        local_strain: BoundaryStrain,
        bound_specs: [PhysicalBoundSpec; RUNTIME_BOUND_AXES],
        prior_epoch: LogicalEpoch,
        biba_pin: BibaIntegrityPin,
        req: OverlaySpawnRequest,
    ) -> Result<OverlayHandle, OverlayError> {
        let Some(node) = graph.node(req.anchor_space) else {
            return Err(OverlayError::UnknownAnchorSpace(req.anchor_space));
        };
        if !node.is_local_only {
            return Err(OverlayError::NotLocalOnly(req.anchor_space));
        }
        if !local_strain.exceeds_threshold(req.min_strain_threshold) {
            return Err(OverlayError::StrainBelowThreshold {
                current: local_strain.level,
                required: req.min_strain_threshold,
            });
        }
        let Some(bound_bank) = BoundBank::new(bound_specs, [0; RUNTIME_BOUND_AXES]) else {
            return Err(OverlayError::UnknownAnchorSpace(req.anchor_space));
        };
        let Some((slot_idx, slot)) = self
            .slots
            .iter_mut()
            .enumerate()
            .find(|(_, s)| s.state.is_none())
        else {
            return Err(OverlayError::PoolCapacityExhausted {
                capacity: self.slots.len(),
            });
        };

        let handle = OverlayHandle::new(slot_idx as u16, slot.generation, biba_pin);
        slot.state = Some(OverlayTransientState::new(
            req.anchor_space,
            biba_pin,
            bound_bank,
            req.initial_energy_q7,
            req.decay_shift,
            req.locality_sig,
            prior_epoch,
        ));
        self.active_count = self.active_count.saturating_add(1);
        Ok(handle)
    }

    pub(crate) fn anchor_of(
        &self,
        handle: OverlayHandle,
        current_base: ProvenancePin4,
        mut observe_parent: impl FnMut(SpaceId) -> (u32, bool),
    ) -> Result<SpaceId, OverlayError> {
        verify_overlay_pin(handle.biba_pin, current_base, &mut observe_parent)?;
        let slot = self
            .slots
            .get(usize::from(handle.slot))
            .ok_or(OverlayError::StaleHandle(handle))?;
        if slot.generation != handle.generation {
            return Err(OverlayError::StaleHandle(handle));
        }
        let st = slot
            .state
            .as_ref()
            .ok_or(OverlayError::StaleHandle(handle))?;
        verify_overlay_pin(st.biba_pin, current_base, &mut observe_parent)?;
        Ok(st.anchor_space)
    }

    pub(crate) fn step_overlay(
        &mut self,
        handle: OverlayHandle,
        current_base: ProvenancePin4,
        mut observe_parent: impl FnMut(SpaceId) -> (u32, bool),
        params: OverlayStepParams<'_>,
    ) -> Result<OverlayStepOutcome, OverlayError> {
        verify_overlay_pin(handle.biba_pin, current_base, &mut observe_parent)?;
        let slot = self
            .slots
            .get_mut(usize::from(handle.slot))
            .ok_or(OverlayError::StaleHandle(handle))?;
        if slot.generation != handle.generation {
            return Err(OverlayError::StaleHandle(handle));
        }
        let st = slot
            .state
            .as_mut()
            .ok_or(OverlayError::StaleHandle(handle))?;
        verify_overlay_pin(st.biba_pin, current_base, &mut observe_parent)?;

        let loads = params.telemetry.sample_q15();
        let faults = params.telemetry.faults();
        let summary = st.bound_bank.observe_all(&loads, &faults);
        let bn_idx = (summary.bottleneck_axis as usize).min(params.bound_specs.len() - 1);
        let bn_load = loads[bn_idx].min(Q15_UNIT);

        let mut live_input = *params.base_input;
        live_input.load_sample_q15 = live_input.load_sample_q15.max(bn_load).min(Q15_UNIT);
        live_input.external_fault = live_input.external_fault || faults[0] || faults[1];

        // Strictly inject committed prior-epoch (`t - 1`) `observes` summary into any
        // `PORT_ROLE_TOPOLOGY_VIEW` port without mutating `TopologyGraph` or public telemetry.
        let topo_inner = params.topology.inner();
        let p_limit = (topo_inner.port_count as usize).min(MAX_PORTS);
        for p in 0..p_limit {
            if topo_inner.ports[p].is_topology_view() {
                live_input.observations[p] = params.prior_view_obs;
                if params.prior_view_obs.lacuna().observed() {
                    live_input.scope.read_mask |= 1u16 << p;
                }
            }
        }

        let policy = KernelPolicy {
            bound_spec: params.bound_specs[bn_idx],
            residual: params.residual,
            contact_lens: ContactLens::open(st.locality_sig, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 8,
        };
        let mut decision =
            step_kernel_validated(params.topology, &policy, &mut st.kernel_state, &live_input);
        decision.pulse.space_tag = params.space_tag;
        decision.pulse.active_tag_mask |= POLICY_TAG_LOCAL_ONLY;
        decision.pulse.taint_restrict_mask |= RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;

        let _ = st.trace_bank.decay_all(params.residual.decay_shift);
        if !decision.pulse.is_fault()
            && (decision.pulse.pulse_flags & PULSE_FLAG_OBSERVED) != 0
            && decision.pulse.locality_sig != 0
        {
            let dep_amount = decision
                .pulse
                .confidence_q7
                .max(decision.emitted_residual_q7)
                .min(Q7_MAX);
            if dep_amount > 0 {
                let _ = st.trace_bank.deposit(TraceDeposit {
                    id: decision.pulse.locality_sig,
                    locality_sig: decision.pulse.locality_sig,
                    policy_tag: PolicyTag::new(decision.pulse.active_tag_mask),
                    restrict_mask: decision.pulse.taint_restrict_mask,
                    amount_q7: dep_amount,
                    floor_q7: 0,
                });
            }
        }

        st.last_pulse = decision.pulse;
        st.observed_prior_epoch = params.prior_epoch;
        st.step_count = st.step_count.saturating_add(1);
        if decision.pulse.locality_sig != 0 {
            st.locality_sig = decision.pulse.locality_sig;
        }
        st.energy.decay(st.decay_shift, 0);

        let pulse = st.last_pulse;
        let remaining_energy_q7 = st.energy.level_q7;
        let expired = st.energy.level_q7 == 0;
        if expired && slot.delete_state() {
            self.active_count = self.active_count.saturating_sub(1);
            self.deleted_count = self.deleted_count.saturating_add(1);
            self.expired_count = self.expired_count.saturating_add(1);
        }

        Ok(OverlayStepOutcome {
            handle,
            pulse,
            remaining_energy_q7,
            observed_prior_epoch: params.prior_epoch,
            expired,
        })
    }

    pub(crate) fn decay_all(&mut self) -> usize {
        let mut expired_now = 0usize;
        for slot in self.slots.iter_mut() {
            let should_delete = if let Some(st) = slot.state.as_mut() {
                let _ = st.trace_bank.decay_all(st.decay_shift);
                st.energy.decay(st.decay_shift, 0);
                st.energy.level_q7 == 0
            } else {
                false
            };
            if should_delete && slot.delete_state() {
                self.active_count = self.active_count.saturating_sub(1);
                self.deleted_count = self.deleted_count.saturating_add(1);
                self.expired_count = self.expired_count.saturating_add(1);
                expired_now += 1;
            }
        }
        expired_now
    }

    pub(crate) fn delete_state(
        &mut self,
        handle: OverlayHandle,
        current_pin: BibaIntegrityPin,
    ) -> Result<(), OverlayError> {
        if handle.biba_pin.runtime_id() != current_pin.runtime_id() {
            return Err(OverlayError::RuntimeMismatch);
        }
        if !handle.biba_pin.matches_graph(current_pin) {
            return Err(OverlayError::IntegrityPinMismatch {
                expected_crc32: handle.biba_pin.public_base_crc32(),
                observed_crc32: current_pin.public_base_crc32(),
                expected_macro_epoch: handle.biba_pin.public_macro_epoch(),
                observed_macro_epoch: current_pin.public_macro_epoch(),
            });
        }
        let slot = self
            .slots
            .get_mut(usize::from(handle.slot))
            .ok_or(OverlayError::StaleHandle(handle))?;
        if slot.generation != handle.generation || slot.state.is_none() {
            return Err(OverlayError::StaleHandle(handle));
        }
        if let Some(st) = slot.state.as_ref()
            && st.biba_pin != handle.biba_pin
        {
            return Err(OverlayError::IntegrityPinMismatch {
                expected_crc32: handle.biba_pin.public_base_crc32(),
                observed_crc32: st.biba_pin.public_base_crc32(),
                expected_macro_epoch: handle.biba_pin.public_macro_epoch(),
                observed_macro_epoch: st.biba_pin.public_macro_epoch(),
            });
        }
        if slot.delete_state() {
            self.active_count = self.active_count.saturating_sub(1);
            self.deleted_count = self.deleted_count.saturating_add(1);
        }
        Ok(())
    }

    pub(crate) fn clear_all(&mut self) {
        for slot in self.slots.iter_mut() {
            if slot.delete_state() {
                self.active_count = self.active_count.saturating_sub(1);
                self.deleted_count = self.deleted_count.saturating_add(1);
            }
        }
        self.scrub_promoted_records();
    }

    /// Zero-scrubs and evicts all live transient overlays and promoted records anchored on
    /// `anchor_space` (invoked during `Runtime::release_persistent`).
    pub(crate) fn evict_for_anchor(&mut self, anchor_space: SpaceId) {
        for slot in self.slots.iter_mut() {
            let matches_anchor = slot
                .state
                .as_ref()
                .is_some_and(|st| st.anchor_space == anchor_space);
            if matches_anchor && slot.delete_state() {
                self.active_count = self.active_count.saturating_sub(1);
                self.deleted_count = self.deleted_count.saturating_add(1);
            }
        }
        let mut scrubbed = false;
        for rec in &mut self.promoted {
            if rec.anchor_space == anchor_space {
                *rec = PromotedOverlayRecord {
                    anchor_space: SpaceId(0),
                    locality_sig: 0,
                    promoted_at_epoch: LogicalEpoch::ZERO,
                    is_local_only: true,
                    restrict_mask: 0,
                    step_count: 0,
                    last_pulse: BoundaryPulse::zeroed(),
                };
                scrubbed = true;
            }
        }
        if scrubbed {
            let _ = black_box(self.promoted.as_slice());
            self.promoted.retain(|rec| {
                !(rec.anchor_space == SpaceId(0)
                    && rec.locality_sig == 0
                    && rec.promoted_at_epoch == LogicalEpoch::ZERO
                    && rec.restrict_mask == 0
                    && rec.step_count == 0)
            });
            let mut barrier = [0u8; 8];
            scrub_bytes_in_place(&mut barrier);
        }
    }

    pub(crate) fn promote(
        &mut self,
        graph: &TopologyGraph,
        params: OverlayPromoteParams,
        mut observe_parent: impl FnMut(SpaceId) -> (u32, bool),
    ) -> Result<PromotedOverlayRecord, OverlayError> {
        let OverlayPromoteParams {
            handle,
            current_base,
            clearance,
            expected_epoch,
            current_macro_epoch,
        } = params;
        verify_overlay_pin(handle.biba_pin, current_base, &mut observe_parent)?;
        let slot_idx = usize::from(handle.slot);
        let slot = self
            .slots
            .get(slot_idx)
            .ok_or(OverlayError::StaleHandle(handle))?;
        if slot.generation != handle.generation {
            return Err(OverlayError::StaleHandle(handle));
        }
        let st = slot
            .state
            .as_ref()
            .ok_or(OverlayError::StaleHandle(handle))?;
        verify_overlay_pin(st.biba_pin, current_base, &mut observe_parent)?;
        if st.energy.level_q7 == 0 {
            return Err(OverlayError::OverlayDecayed(handle));
        }

        // Verify epoch-bound non-replay, confinement, and absence of untrusted/ephemeral taint
        // atomically BEFORE mutating any overlay slot state.
        let bound_ok = expected_epoch != LogicalEpoch::ZERO
            && expected_epoch == current_macro_epoch
            && clearance.bound_epoch() == Some(expected_epoch);
        let info = clearance.as_ref();
        let taint_ok = !info.combined_tags.has_any(POLICY_TAG_UNTRUSTED_IN)
            && (info.combined_restrict & RESTRICT_EPHEMERAL) == 0;
        let anchor_local_ok = graph
            .node(st.anchor_space)
            .is_some_and(|node| node.is_local_only);

        if !bound_ok || !taint_ok || !anchor_local_ok {
            return Err(OverlayError::InvalidPromotionClearance);
        }

        let _consumed_info = clearance.into_inner();
        let record = PromotedOverlayRecord {
            anchor_space: st.anchor_space,
            locality_sig: st.locality_sig,
            promoted_at_epoch: current_macro_epoch,
            is_local_only: true,
            restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            step_count: st.step_count,
            last_pulse: st.last_pulse,
        };

        // Consume and scrub transient state on promotion so the handle becomes stale immediately.
        if self.slots[slot_idx].delete_state() {
            self.active_count = self.active_count.saturating_sub(1);
            self.deleted_count = self.deleted_count.saturating_add(1);
        }
        if self.promoted.len() >= MAX_PROMOTED_OVERLAY_RECORDS {
            let _ = self.promoted.remove(0);
        }
        self.promoted.push(record);
        Ok(record)
    }

    #[cfg(test)]
    pub(crate) fn force_zero_energy_for_test(&mut self, handle: OverlayHandle) {
        if let Some(slot) = self.slots.get_mut(usize::from(handle.slot))
            && slot.generation == handle.generation
            && let Some(st) = slot.state.as_mut()
        {
            st.energy = EnergyTrace::empty();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::{AbsenceClockMode, DecayUnitSec};
    use crate::topology_graph::{GraphBlueprint, PageLocator, SpaceBlueprint};
    use liminika_kernel::{
        ContactLens, KernelInput, KernelMode, KernelPolicy, KernelState, LANE_FLAG_BYPASS_OK,
        LaneSpec, PORT_ROLE_ANCHOR, PortSpec, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS,
        step_kernel,
    };
    use liminika_liminal::{
        LACUNA_CODE_EXTERIOR, POLICY_TAG_PINNED_GUARD, PortObservation, Q7_MAX, RESTRICT_PINNED,
        ScopeFrame, ScopeMasks, TemporalKind,
    };

    fn step_commit_clearance_at(epoch: LogicalEpoch) -> Clearance<Commit, JunctionMatchInfo> {
        let mut topo = SpaceTopology::empty();
        topo.port_count = 2;
        topo.lane_count = 1;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, RESTRICT_PINNED, PORT_ROLE_ANCHOR);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.lanes[0] = LaneSpec::new(0b11, 0b10, 64, LANE_FLAG_BYPASS_OK);
        topo.recompute_masks();
        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 8, 0),
            contact_lens: ContactLens::open(0x1122_3344, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 8,
        };
        let mut state = KernelState::new(0, 0);
        state.epoch_id = LogicalEpoch::new(epoch.raw().wrapping_sub(1));
        let mut input = KernelInput::empty();
        input.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b11,
            read: 0b11,
            write: 0,
        });
        input.observations[0] = PortObservation {
            locality_sig: 0x1122_3344,
            lacuna_code: LACUNA_CODE_EXTERIOR,
            conflict_q7: 64,
            confidence_q7: Q7_MAX,
            ..PortObservation::unobserved()
        };
        input.observations[1] = PortObservation {
            locality_sig: 0x1122_3344,
            lacuna_code: LACUNA_CODE_EXTERIOR,
            conflict_q7: 64,
            confidence_q7: Q7_MAX,
            ..PortObservation::unobserved()
        };
        step_kernel(&topo, &policy, &mut state, &input)
            .take_commit_clearance()
            .expect("commit clearance")
    }

    fn local_only_graph() -> std::sync::Arc<TopologyGraph> {
        let mut topo = SpaceTopology::empty();
        topo.port_count = 2;
        topo.lane_count = 1;
        topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
        topo.ports[0] = PortSpec::new(
            PolicyTag::new(POLICY_TAG_PINNED_GUARD),
            RESTRICT_PINNED,
            PORT_ROLE_ANCHOR,
        );
        topo.ports[1] = PortSpec::new(
            PolicyTag::new(POLICY_TAG_LOCAL_ONLY),
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            0,
        );
        topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, LANE_FLAG_BYPASS_OK);
        topo.recompute_masks();
        let bounds = [
            PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40),
            PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40),
        ];
        let bp = GraphBlueprint {
            spaces: vec![SpaceBlueprint {
                name: "local_confined".to_string(),
                parents: Vec::new(),
                required_parent_mask: 0,
                role_flags: PORT_ROLE_ANCHOR,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: true,
                locality_sig_hint: 0xAABB_CCDD,
                space_tag: 7,
                topology: topo,
                bound_specs: bounds,
                residual: ResidualPolicy::new(KernelMode::Strict, 2, 8, 0),
                page_locator: PageLocator {
                    blueprint_rel: "local.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: None,
                absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::DISABLED)),
                root_domain: None,
            }],
            cross_links: Vec::new(),
        };
        TopologyGraph::from_blueprint(&bp).expect("valid local graph")
    }

    #[test]
    fn decayed_overlay_rejects_promotion_with_overlay_decayed_error() {
        let graph = local_only_graph();
        let bounds = [
            PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40),
            PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40),
        ];
        let mut pool = OverlayPool::new(2);
        let strain = BoundaryStrain {
            level: 512,
            consecutive_deviation_turns: 4,
            consecutive_nominal_turns: 0,
            total_deviation_events: 4,
        };
        let rid = crate::confinement::biba::RuntimeId::next();
        let pin = BibaIntegrityPin::capture(rid, graph.public_base_crc32(), 1);
        let handle = pool
            .spawn(
                &graph,
                strain,
                bounds,
                LogicalEpoch::new(1),
                pin,
                OverlaySpawnRequest::for_local_space(SpaceId(0), 0x1122_3344),
            )
            .expect("spawn overlay");
        pool.force_zero_energy_for_test(handle);

        let commit = step_commit_clearance_at(LogicalEpoch::new(1));

        let err = pool
            .promote(
                &graph,
                OverlayPromoteParams {
                    handle,
                    current_base: pin,
                    clearance: commit,
                    expected_epoch: LogicalEpoch::new(1),
                    current_macro_epoch: LogicalEpoch::new(1),
                },
                |_| (0, false),
            )
            .expect_err("zero-energy overlay must reject promotion");
        assert_eq!(err, OverlayError::OverlayDecayed(handle));
        assert!(err.to_string().contains("decayed"));
    }

    #[test]
    fn promoted_overlay_ledger_is_ring_bounded_at_max_promoted_records() {
        let graph = local_only_graph();
        let bounds = [
            PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40),
            PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40),
        ];
        let mut pool = OverlayPool::new(2);
        let strain = BoundaryStrain {
            level: 512,
            consecutive_deviation_turns: 4,
            consecutive_nominal_turns: 0,
            total_deviation_events: 4,
        };
        let total_promotions = MAX_PROMOTED_OVERLAY_RECORDS + 36;
        let rid = crate::confinement::biba::RuntimeId::next();
        for step in 1..=(total_promotions as u32) {
            let epoch = LogicalEpoch::new(step);
            let pin = BibaIntegrityPin::capture(rid, graph.public_base_crc32(), step);
            let h = pool
                .spawn(
                    &graph,
                    strain,
                    bounds,
                    epoch,
                    pin,
                    OverlaySpawnRequest::for_local_space(SpaceId(0), 0x1000_0000 | step),
                )
                .expect("spawn overlay");
            let commit = step_commit_clearance_at(epoch);
            let _ = pool
                .promote(
                    &graph,
                    OverlayPromoteParams {
                        handle: h,
                        current_base: pin,
                        clearance: commit,
                        expected_epoch: epoch,
                        current_macro_epoch: epoch,
                    },
                    |_| (0, false),
                )
                .expect("promote overlay");
        }
        assert_eq!(pool.promoted_records().len(), MAX_PROMOTED_OVERLAY_RECORDS);
        assert_eq!(pool.summary().promoted_count, MAX_PROMOTED_OVERLAY_RECORDS);
        assert_eq!(
            pool.promoted_records().last().unwrap().promoted_at_epoch,
            LogicalEpoch::new(total_promotions as u32)
        );
        assert_eq!(
            pool.promoted_records().first().unwrap().promoted_at_epoch,
            LogicalEpoch::new((total_promotions - MAX_PROMOTED_OVERLAY_RECORDS + 1) as u32)
        );
    }
}
