// name: substrate/interpretation/runtime/src/state_store.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure in-memory persistence boundary (`0` external deps, `0` `std::fs`, WASM-compatible).
//!
//! Defines [`HostMeta`], [`DormantSpaceState`] (with safe wall-clock absence decay),
//! [`PersistenceMode`], [`StateStoreError`], the [`SpaceStateStore`] storage boundary trait, and
//! [`NoopStateStore`] for volatile / WASM / in-memory execution.
//!
//! Cold filesystem `.lmnkl` persistence, `.corrupt` quarantine, and cryptographic sealing live
//! strictly outside `liminika-runtime` in `platform/fs` and `platform/crypto`.

use std::fmt;

use liminika_core::{BoundBank, PendingMap, TraceBank};
use liminika_kernel::KernelState;
use liminika_liminal::{
    BoundaryPulse, LogicalEpoch, PENDING_MAP_CAPACITY, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET,
    PolicyTag, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, TRACE_BANK_CAPACITY,
    restrict_blocks_egress, scrub_bytes_in_place,
};

use crate::clock::{AbsenceClockMode, DecayUnitSec, WallClockSec};
use crate::path_policy::{PathGuardError, validate_archive_relative_path};
use crate::telemetry::HOST_BOUND_AXES;

/// Host custom section ID `0x0100`: `.lmnkl` host metadata and dormant `64 B` [`BoundaryPulse`].
pub const SECTION_HOST_META: u16 = 0x0100;

/// Current `.lmnkl` host metadata schema version (`3`, `112 B` with `origin_flags` and
/// `space_binding_crc32`).
pub const LMNKL_SCHEMA_VERSION: u32 = 3;

/// `HostMeta::origin_flags` bit `0`: space originated from a `local_only` space (irreversible).
pub const HOST_META_FLAG_LOCAL_ONLY: u32 = 1 << 0;

/// `HostMeta::origin_flags` bit `1`: monotonic latch set permanently once any confidential input,
/// pulse, trace, or pending entry has been recorded on this state snapshot.
pub const HOST_META_FLAG_EVER_CONFIDENTIAL: u32 = 1 << 1;

/// Known valid bitmask for [`HostMeta::origin_flags`] (bits `2..31` fail closed if non-zero).
pub const HOST_META_KNOWN_FLAGS: u32 = HOST_META_FLAG_LOCAL_ONLY | HOST_META_FLAG_EVER_CONFIDENTIAL;

/// Default stack capacity of [`TraceBank`] persisted inside `.lmnkl` (`TRACE_BANK_CAPACITY = 16`).
pub const HOST_TRACE_CAP: usize = TRACE_BANK_CAPACITY;

/// Default stack capacity of [`PendingMap`] persisted inside `.lmnkl` (`PENDING_MAP_CAPACITY = 16`).
pub const HOST_PENDING_CAP: usize = PENDING_MAP_CAPACITY;

/// Upper cap on absence decay ticks applied on reload (`255`).
pub const MAX_ABSENCE_TICKS: u32 = 255;

/// Overwrites every byte of `buf` with zero in place through the `R1` runtime boundary
/// (`0 unsafe`, `0 alloc`, preserving Law R2 for `platform/*` thin shells).
#[inline]
pub fn scrub_bytes(buf: &mut [u8]) {
    scrub_bytes_in_place(buf);
}

/// Overwrites the full allocated capacity of `buf` (`0..buf.capacity()`) with zeroes via
/// [`liminika_liminal::scrub_bytes_in_place`] (`0 unsafe`) and clears its length.
///
/// ```
/// use liminika_runtime::scrub_vec_capacity;
///
/// let mut buf = Vec::with_capacity(32);
/// buf.extend_from_slice(b"ephemeral-secret");
/// scrub_vec_capacity(&mut buf);
/// assert!(buf.is_empty());
/// ```
pub fn scrub_vec_capacity(buf: &mut Vec<u8>) {
    let cap = buf.capacity();
    if cap > 0 {
        buf.resize(cap, 0);
        scrub_bytes_in_place(buf.as_mut_slice());
    }
    buf.clear();
}

/// Overwrites the full allocated capacity of `s` with zeroes via [`scrub_vec_capacity`] without
/// `unsafe` (`core::mem::take` into owned bytes).
///
/// ```
/// use liminika_runtime::scrub_string_capacity;
///
/// let mut secret = String::with_capacity(64);
/// secret.push_str("local-confined-buffer");
/// scrub_string_capacity(&mut secret);
/// assert!(secret.is_empty());
/// ```
pub fn scrub_string_capacity(s: &mut String) {
    let mut bytes = core::mem::take(s).into_bytes();
    scrub_vec_capacity(&mut bytes);
}

/// Host-only metadata stored in section `0x0100` of a `.lmnkl` v3 local state container (`112 B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMeta {
    /// Host metadata schema version ([`LMNKL_SCHEMA_VERSION`] = `3`).
    pub schema_version: u32,
    /// Logical epoch identifier mirrored from [`KernelState::epoch_id`].
    pub logical_epoch_id: LogicalEpoch,
    /// Host wall-clock timestamp in Unix seconds when this state was last active.
    pub last_active_unix_sec: WallClockSec,
    /// Seconds per absence decay tick (`DecayUnitSec::DISABLED` disables decay).
    pub decay_unit_sec: DecayUnitSec,
    /// Bound `SpaceTopology` IEEE CRC32 verified fail-closed on reload.
    pub topology_crc32: u32,
    /// Parent space's `local_epoch` observed at this space's prior active cut (flagless freeze).
    pub last_seen_parent_epoch: LogicalEpoch,
    /// Recent 32-parent-turn co-activity bitmask persisted across process restarts.
    pub phase_window_bits: u32,
    /// Monotonic origin and confidentiality latch flags ([`HOST_META_FLAG_LOCAL_ONLY`] and
    /// [`HOST_META_FLAG_EVER_CONFIDENTIAL`]; unknown bits rejected fail-closed).
    pub origin_flags: u32,
    /// Structural space-identity binding CRC32 over `(LMNKL-BIND-V3, space_name, parent_name,
    /// is_local_only, ascii_lowercase(state_rel))` defeating cross-space `.lmnkl` swaps.
    pub space_binding_crc32: u32,
    /// Latest dormant `64 B` [`BoundaryPulse`] for zero-unfold startup seeding.
    pub last_pulse: BoundaryPulse,
}

/// Complete persisted four-section dormant state for one space.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DormantSpaceState {
    /// Host metadata and dormant `BoundaryPulse`.
    pub meta: HostMeta,
    /// `Lv.1` persistent cross-turn kernel state.
    pub kernel_state: KernelState,
    /// `Lv.2` long-term consumptive decay memory bank.
    pub trace_bank: TraceBank<HOST_TRACE_CAP>,
    /// `Lv.2` multi-axis physical resource bound bank.
    pub bound_bank: BoundBank<HOST_BOUND_AXES>,
    /// `Lv.2` cross-turn unresolved `Predicted` hypothesis map.
    pub pending_map: PendingMap<HOST_PENDING_CAP>,
}

impl DormantSpaceState {
    /// Overwrites every member of this dormant snapshot with zeroed defaults and passes the result
    /// through [`core::hint::black_box`] to discourage dead-store elimination (`0 unsafe`).
    pub fn zero_scrub(&mut self) {
        self.meta = HostMeta {
            schema_version: 0,
            logical_epoch_id: LogicalEpoch::ZERO,
            last_active_unix_sec: WallClockSec::new(0),
            decay_unit_sec: DecayUnitSec::DISABLED,
            topology_crc32: 0,
            last_seen_parent_epoch: LogicalEpoch::ZERO,
            phase_window_bits: 0,
            origin_flags: 0,
            space_binding_crc32: 0,
            last_pulse: BoundaryPulse::zeroed(),
        };
        self.kernel_state = KernelState::default();
        self.trace_bank = TraceBank::empty();
        if let Some(zeroed_bounds) = BoundBank::new(
            [liminika_kernel::PhysicalBoundSpec::new(1, 0, 1, 1, 1); HOST_BOUND_AXES],
            [0; HOST_BOUND_AXES],
        ) {
            self.bound_bank = zeroed_bounds;
        }
        self.pending_map = PendingMap::empty();
        let _ = core::hint::black_box(&mut self.meta);
        let _ = core::hint::black_box(&mut self.kernel_state);
        let _ = core::hint::black_box(&mut self.trace_bank);
        let _ = core::hint::black_box(&mut self.bound_bank);
        let _ = core::hint::black_box(&mut self.pending_map);
    }

    /// Applies `ticks` (capped at [`MAX_ABSENCE_TICKS`]) of absence decay across
    /// [`TraceBank`], [`PendingMap`], and [`KernelState::residual_trace`], returning the exact
    /// tick count applied (`0..=255`).
    ///
    /// `RESTRICT_PINNED` slots inside [`TraceBank`] remain immune to decay.
    pub fn apply_absence_ticks(
        &mut self,
        ticks: u32,
        decay_shift: u8,
        residual_floor_q7: u8,
    ) -> u32 {
        let clamped = ticks.min(MAX_ABSENCE_TICKS);
        for _ in 0..clamped {
            let _ = self.trace_bank.decay_all(decay_shift);
            let _ = self.pending_map.tick_decay(decay_shift);
            self.kernel_state
                .residual_trace
                .decay(decay_shift, residual_floor_q7);
        }
        clamped
    }

    /// Unified RAM/disk absence catch-up governed by [`AbsenceClockMode`], returning the number
    /// of decay ticks applied (`0..=255`).
    ///
    /// - Unstepped spaces (`meta.logical_epoch_id == LogicalEpoch::ZERO`) always apply `0` ticks.
    /// - [`AbsenceClockMode::HostPhysicalSec`] uses depth-0 host physical seconds (NTP-safe).
    /// - [`AbsenceClockMode::ParentTurns`] uses discrete elapsed parent step turns.
    /// - `RESTRICT_PINNED` slots inside [`TraceBank`] remain immune to decay.
    pub fn apply_absence_for_mode(
        &mut self,
        mode: AbsenceClockMode,
        now_unix_sec: WallClockSec,
        parent_delta_epochs: u32,
        decay_shift: u8,
        residual_floor_q7: u8,
    ) -> u32 {
        if self.meta.logical_epoch_id == LogicalEpoch::ZERO || mode.is_disabled() {
            return 0;
        }
        let ticks = match mode {
            AbsenceClockMode::HostPhysicalSec(_) => mode.physical_sec_ticks(
                now_unix_sec,
                self.meta.last_active_unix_sec,
                MAX_ABSENCE_TICKS,
            ),
            AbsenceClockMode::ParentTurns(_) => {
                mode.parent_turn_ticks(parent_delta_epochs, MAX_ABSENCE_TICKS)
            }
        };
        let applied = self.apply_absence_ticks(ticks, decay_shift, residual_floor_q7);
        if applied > 0 && mode.is_host_physical_sec() {
            self.meta.last_active_unix_sec =
                self.meta.last_active_unix_sec.high_water(now_unix_sec);
        }
        applied
    }

    /// Applies wall-clock absence decay safely (`now.saturating_sub(last_active_unix_sec)`),
    /// returning the number of logical decay ticks applied (`0..=255`).
    ///
    /// - Clock rollback (`now < last_active_unix_sec`) yields `0` ticks (safe fail-closed).
    /// - `decay_unit_sec == 0` yields `0` ticks (deterministic test mode).
    /// - `RESTRICT_PINNED` slots inside [`TraceBank`] remain immune to decay.
    pub fn apply_absence_decay(
        &mut self,
        now_unix_sec: WallClockSec,
        decay_shift: u8,
        residual_floor_q7: u8,
    ) -> u32 {
        let ticks = now_unix_sec.decay_ticks_since(
            self.meta.last_active_unix_sec,
            self.meta.decay_unit_sec,
            MAX_ABSENCE_TICKS,
        );
        let applied = self.apply_absence_ticks(ticks, decay_shift, residual_floor_q7);
        if applied > 0 {
            self.meta.last_active_unix_sec =
                self.meta.last_active_unix_sec.high_water(now_unix_sec);
        }
        applied
    }

    /// Returns `true` when this dormant snapshot carries any persisted confidential or
    /// `local_only` marker (`HOST_META_FLAG_LOCAL_ONLY`, `HOST_META_FLAG_EVER_CONFIDENTIAL`,
    /// `POLICY_TAG_SECRET`, `POLICY_TAG_LOCAL_ONLY`, `RESTRICT_LOCAL_ONLY`, or
    /// `RESTRICT_NO_EGRESS`) inside `meta`, `meta.last_pulse`, occupied `trace_bank` slots, or
    /// active `pending_map` entries.
    #[must_use]
    pub fn has_confidential_markers(&self) -> bool {
        const CONF_TAGS: u8 = POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
        const CONF_RESTRICT: u8 = RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;

        if (self.meta.origin_flags & (HOST_META_FLAG_LOCAL_ONLY | HOST_META_FLAG_EVER_CONFIDENTIAL))
            != 0
        {
            return true;
        }
        let pulse = &self.meta.last_pulse;
        if PolicyTag::new(pulse.active_tag_mask).has_any(CONF_TAGS)
            || restrict_blocks_egress(pulse.taint_restrict_mask)
            || (pulse.taint_restrict_mask & CONF_RESTRICT) != 0
        {
            return true;
        }
        for idx in 0..HOST_TRACE_CAP {
            if let Some(slot) = self.trace_bank.get(idx)
                && slot.is_occupied()
                && (slot.policy_tag.has_any(CONF_TAGS)
                    || restrict_blocks_egress(slot.restrict_mask)
                    || (slot.restrict_mask & CONF_RESTRICT) != 0)
            {
                return true;
            }
        }
        // Every `Predicted` entry in `PendingMap` unconditionally carries `POLICY_TAG_LOCAL_ONLY |
        // RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS | RESTRICT_EPHEMERAL` from `Lv.1`
        // `confine_predicted()` to prevent speculative egress; only `POLICY_TAG_SECRET` indicates
        // secret content inside a `PendingMap` entry (while `local_only` spaces always set
        // `HOST_META_FLAG_LOCAL_ONLY` in `meta.origin_flags`).
        for idx in 0..HOST_PENDING_CAP {
            if let Some(entry) = self.pending_map.get(idx)
                && entry.face.raw().policy_tag.has_any(POLICY_TAG_SECRET)
            {
                return true;
            }
        }
        false
    }
}

/// Persistence policy controlling whether a [`SpaceStateStore`] may write dormant state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PersistenceMode {
    /// Normal persistent mode allowing state saves and reloads.
    Persistent,
    /// Strictly volatile mode: any save attempt fails with
    /// [`StateStoreError::EphemeralPersistDenied`].
    Ephemeral,
}

/// Expected space-binding and confinement metadata enforced fail-closed when loading `.lmnkl` v3.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateLoadExpectation {
    /// Expected `SpaceTopology` IEEE CRC32.
    pub topology_crc32: u32,
    /// Expected space-identity binding CRC32 (`compute_space_binding_crc32`).
    pub space_binding_crc32: u32,
    /// Static confinement zone of the target space (`false` rejects any confidential/local state).
    pub is_local_only: bool,
}

/// Structured fail-closed verification failure category reported by [`StateStoreError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateVerificationFailure {
    /// Underlying `Lv.2` container header, section directory, or CRC32 check failed.
    ContainerCorrupted,
    /// Cryptographic digest or Ed25519 signature policy check failed.
    IntegrityFailed,
    /// Container lacked mandatory `CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_SNAPSHOT` flags.
    MissingLocalSnapshotFlags,
    /// Host metadata schema version disagreed with [`LMNKL_SCHEMA_VERSION`] (`3`).
    UnsupportedSchema,
    /// Persisted `topology_crc32` disagreed with the active blueprint topology.
    TopologyCrcMismatch,
    /// Persisted `space_binding_crc32` disagreed with the target space identity.
    SpaceBindingCrcMismatch,
    /// Attempted to downgrade-load a `local_only` or ever-confidential snapshot into a public space.
    ConfidentialDowngradeDenied,
    /// Unknown `origin_flags` bits or non-zero reserved bytes were present in `HostMeta` v3.
    ReservedBitsNonZero,
    /// Required section was absent, truncated, or failed `Lv.1`/`Lv.2` SSOT restore invariants.
    InvalidSectionPayload,
}

impl fmt::Display for StateVerificationFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::ContainerCorrupted => "container framing or CRC32 check failed",
            Self::IntegrityFailed => "cryptographic integrity policy verification failed",
            Self::MissingLocalSnapshotFlags => {
                "container missing CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_SNAPSHOT"
            }
            Self::UnsupportedSchema => "unsupported .lmnkl schema version",
            Self::TopologyCrcMismatch => "topology_crc32 mismatch",
            Self::SpaceBindingCrcMismatch => "space_binding_crc32 mismatch",
            Self::ConfidentialDowngradeDenied => {
                "confidential or local_only snapshot cannot downgrade-load into a public space"
            }
            Self::ReservedBitsNonZero => "non-zero reserved bytes or unknown origin_flags bits",
            Self::InvalidSectionPayload => "invalid or truncated .lmnkl section payload",
        };
        f.write_str(msg)
    }
}

/// Structured fail-closed error returned across the [`SpaceStateStore`] boundary.
///
/// Strictly `Copy` and free of raw strings (`NoRawStringInSecurityError` / `Envelope Axiom EA-04`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateStoreError {
    /// Attempted to persist state while configured in [`PersistenceMode::Ephemeral`].
    EphemeralPersistDenied,
    /// Relative path failed `path_policy` or confined path guard validation.
    PathGuard(PathGuardError),
    /// Persisted state failed integrity, topology/binding CRC32, schema, or confinement checks.
    VerificationFailed(StateVerificationFailure),
    /// Backing storage OS I/O error kind (zero raw path text).
    Io(std::io::ErrorKind),
}

impl fmt::Display for StateStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EphemeralPersistDenied => f.write_str("persistence denied in ephemeral mode"),
            Self::PathGuard(e) => write!(f, "path guard error: {e}"),
            Self::VerificationFailed(reason) => {
                write!(f, "persisted state verification failed: {reason}")
            }
            Self::Io(kind) => write!(f, "state store I/O error ({kind:?})"),
        }
    }
}

impl std::error::Error for StateStoreError {}

impl From<PathGuardError> for StateStoreError {
    fn from(e: PathGuardError) -> Self {
        Self::PathGuard(e)
    }
}

/// Abstract cold-storage boundary consumed by [`crate::pager::PageManager`].
///
/// Decouples the pure in-memory paging engine (`liminika-runtime`) from filesystem I/O and
/// cryptographic sealing (`platform/fs` + `platform/crypto`) so hot/warm execution stays
/// `0`-dependency and WASM-compatible.
pub trait SpaceStateStore {
    /// Returns the configured [`PersistenceMode`].
    fn mode(&self) -> PersistenceMode;

    /// Loads and verifies dormant space state for `rel_path` against `expect`.
    ///
    /// Returns `Ok(None)` when no persisted state exists yet for `rel_path`.
    ///
    /// # Errors
    /// Returns [`StateStoreError`] on invalid relative path, I/O error, or verification/confinement
    /// failure.
    fn load_state(
        &self,
        rel_path: &str,
        expect: StateLoadExpectation,
    ) -> Result<Option<DormantSpaceState>, StateStoreError>;

    /// Persists `state` at `rel_path`.
    ///
    /// # Errors
    /// Returns [`StateStoreError::EphemeralPersistDenied`] in ephemeral mode, or path/I/O errors.
    fn save_state(&self, rel_path: &str, state: &DormantSpaceState) -> Result<(), StateStoreError>;
}

/// Strictly volatile [`SpaceStateStore`] backed by zero filesystem I/O.
///
/// Always reports [`PersistenceMode::Ephemeral`], returns `Ok(None)` on valid relative paths
/// during loads, and rejects every save with [`StateStoreError::EphemeralPersistDenied`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NoopStateStore;

impl NoopStateStore {
    /// Creates a new volatile [`NoopStateStore`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl SpaceStateStore for NoopStateStore {
    #[inline(always)]
    fn mode(&self) -> PersistenceMode {
        PersistenceMode::Ephemeral
    }

    fn load_state(
        &self,
        rel_path: &str,
        _expect: StateLoadExpectation,
    ) -> Result<Option<DormantSpaceState>, StateStoreError> {
        validate_archive_relative_path(rel_path)?;
        Ok(None)
    }

    fn save_state(
        &self,
        _rel_path: &str,
        _state: &DormantSpaceState,
    ) -> Result<(), StateStoreError> {
        Err(StateStoreError::EphemeralPersistDenied)
    }
}

impl Drop for DormantSpaceState {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_core::TraceDeposit;
    use liminika_kernel::PhysicalBoundSpec;

    #[test]
    fn dormant_space_state_zero_scrub_clears_all_confidential_fields() {
        let mut pulse = BoundaryPulse::zeroed();
        pulse.epoch_id = LogicalEpoch::new(42);
        pulse.active_tag_mask = POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
        let mut trace_bank = TraceBank::empty();
        let _ = trace_bank.deposit(TraceDeposit {
            id: 1,
            locality_sig: 0xDEAD_BEEF,
            amount_q7: 90,
            floor_q7: 0,
            policy_tag: PolicyTag::new(POLICY_TAG_SECRET),
            restrict_mask: RESTRICT_LOCAL_ONLY,
        });
        let mut state = DormantSpaceState {
            meta: HostMeta {
                schema_version: LMNKL_SCHEMA_VERSION,
                logical_epoch_id: LogicalEpoch::new(42),
                last_active_unix_sec: WallClockSec::new(1_700_000_000),
                decay_unit_sec: DecayUnitSec::new(60),
                topology_crc32: 0x1234_5678,
                last_seen_parent_epoch: LogicalEpoch::new(7),
                phase_window_bits: 0xFFFF,
                origin_flags: HOST_META_FLAG_LOCAL_ONLY | HOST_META_FLAG_EVER_CONFIDENTIAL,
                space_binding_crc32: 0x8765_4321,
                last_pulse: pulse,
            },
            kernel_state: KernelState::new(12_000, 10),
            trace_bank,
            bound_bank: BoundBank::new(
                [PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40); HOST_BOUND_AXES],
                [5_000; HOST_BOUND_AXES],
            )
            .expect("valid bound specs"),
            pending_map: PendingMap::empty(),
        };
        assert!(state.has_confidential_markers());
        state.zero_scrub();
        assert!(!state.has_confidential_markers());
        assert_eq!(state.meta.origin_flags, 0);
        assert_eq!(state.meta.topology_crc32, 0);
        assert_eq!(state.meta.space_binding_crc32, 0);
        assert_eq!(state.meta.last_pulse, BoundaryPulse::zeroed());
        assert_eq!(state.trace_bank.active_count(), 0);
    }
}
