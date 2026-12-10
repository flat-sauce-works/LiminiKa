// name: crates/host/src/state_store.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure in-memory persistence boundary (`0` external deps, `0` `std::fs`, WASM-compatible).
//!
//! Defines [`HostMeta`], [`DormantSpaceState`] (with safe wall-clock absence evaporation),
//! [`PersistenceMode`], [`StateStoreError`], the [`SpaceStateStore`] storage boundary trait, and
//! [`NoopStateStore`] for volatile / WASM / in-memory execution.
//!
//! Cold filesystem `.lmnkl` persistence, `.corrupt` quarantine, and cryptographic sealing live
//! strictly outside `liminika-host` in `liminika-store::LocalStateStore`.

use std::fmt;

use liminika_core::{BoundBank, HorizonMap, TraceBank};
use liminika_kernel::KernelState;
use liminika_liminal::{BoundaryPulse, HORIZON_MAP_CAPACITY, LogicalEpoch, TRACE_BANK_CAPACITY};

use crate::clock::{AbsenceClockMode, EvaporationUnitSec, WallClockSec};
use crate::path_policy::{PathGuardError, validate_archive_relative_path};
use crate::telemetry::HOST_BOUND_AXES;

/// Host custom section ID `0x0100`: `.lmnkl` host metadata and dormant `64 B` [`BoundaryPulse`].
pub const SECTION_HOST_META: u16 = 0x0100;

/// Current `.lmnkl` host metadata schema version (`2`).
pub const LMNKL_SCHEMA_VERSION: u32 = 2;

/// Default stack capacity of [`TraceBank`] persisted inside `.lmnkl` (`TRACE_BANK_CAPACITY = 16`).
pub const HOST_TRACE_CAP: usize = TRACE_BANK_CAPACITY;

/// Default stack capacity of [`HorizonMap`] persisted inside `.lmnkl` (`HORIZON_MAP_CAPACITY = 16`).
pub const HOST_HORIZON_CAP: usize = HORIZON_MAP_CAPACITY;

/// Upper cap on absence evaporation ticks applied on reload (`255`).
pub const MAX_ABSENCE_TICKS: u32 = 255;

/// Host-only metadata stored in section `0x0100` of a `.lmnkl` local state container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMeta {
    /// Host metadata schema version ([`LMNKL_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Logical epoch identifier mirrored from [`KernelState::epoch_id`].
    pub logical_epoch_id: LogicalEpoch,
    /// Host wall-clock timestamp in Unix seconds when this state was last active.
    pub last_active_unix_sec: WallClockSec,
    /// Seconds per absence evaporation tick (`EvaporationUnitSec::DISABLED` disables evaporation).
    pub evaporation_unit_sec: EvaporationUnitSec,
    /// Bound `SpaceTopology` IEEE CRC32 verified fail-closed on reload.
    pub topology_crc32: u32,
    /// Parent space's `local_epoch` observed at this space's prior active cut (flagless freeze).
    pub last_seen_parent_epoch: LogicalEpoch,
    /// Recent 32-parent-turn co-activity bitmask persisted across process restarts.
    pub phase_window_bits: u32,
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
    pub horizon_map: HorizonMap<HOST_HORIZON_CAP>,
}

impl DormantSpaceState {
    /// Applies `ticks` (capped at [`MAX_ABSENCE_TICKS`]) of absence evaporation across
    /// [`TraceBank`], [`HorizonMap`], and [`KernelState::residual_trace`], returning the exact
    /// tick count applied (`0..=255`).
    ///
    /// `RESTRICT_PINNED` slots inside [`TraceBank`] remain immune to evaporation.
    pub fn apply_absence_ticks(
        &mut self,
        ticks: u32,
        decay_shift: u8,
        residual_floor_q7: u8,
    ) -> u32 {
        let clamped = ticks.min(MAX_ABSENCE_TICKS);
        for _ in 0..clamped {
            let _ = self.trace_bank.evaporate_all(decay_shift);
            let _ = self.horizon_map.tick_decay(decay_shift);
            self.kernel_state
                .residual_trace
                .evaporate(decay_shift, residual_floor_q7);
        }
        clamped
    }

    /// Unified RAM/disk absence catch-up governed by [`AbsenceClockMode`], returning the number
    /// of evaporation ticks applied (`0..=255`).
    ///
    /// - Cold-birth spaces (`meta.logical_epoch_id == LogicalEpoch::ZERO`) always apply `0` ticks.
    /// - [`AbsenceClockMode::HostPhysicalSec`] uses depth-0 host physical seconds (NTP-safe).
    /// - [`AbsenceClockMode::ParentTurns`] uses discrete elapsed parent cut turns.
    /// - `RESTRICT_PINNED` slots inside [`TraceBank`] remain immune to evaporation.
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

    /// Applies wall-clock absence evaporation safely (`now.saturating_sub(last_active_unix_sec)`),
    /// returning the number of logical evaporation ticks applied (`0..=255`).
    ///
    /// - Clock rollback (`now < last_active_unix_sec`) yields `0` ticks (safe fail-closed).
    /// - `evaporation_unit_sec == 0` yields `0` ticks (deterministic test mode).
    /// - `RESTRICT_PINNED` slots inside [`TraceBank`] remain immune to evaporation.
    pub fn apply_absence_evaporation(
        &mut self,
        now_unix_sec: WallClockSec,
        decay_shift: u8,
        residual_floor_q7: u8,
    ) -> u32 {
        let ticks = now_unix_sec.evaporation_ticks_since(
            self.meta.last_active_unix_sec,
            self.meta.evaporation_unit_sec,
            MAX_ABSENCE_TICKS,
        );
        let applied = self.apply_absence_ticks(ticks, decay_shift, residual_floor_q7);
        if applied > 0 {
            self.meta.last_active_unix_sec =
                self.meta.last_active_unix_sec.high_water(now_unix_sec);
        }
        applied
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

/// Structured fail-closed error returned across the [`SpaceStateStore`] boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateStoreError {
    /// Attempted to persist state while configured in [`PersistenceMode::Ephemeral`].
    EphemeralPersistDenied,
    /// Relative path failed `path_policy` or confined path guard validation.
    PathGuard(PathGuardError),
    /// Persisted state failed integrity, topology CRC32, schema, or state-bank invariant checks.
    VerificationFailed(String),
    /// Backing storage I/O error.
    Io(String),
}

impl fmt::Display for StateStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EphemeralPersistDenied => f.write_str("persistence denied in ephemeral mode"),
            Self::PathGuard(e) => write!(f, "path guard error: {e}"),
            Self::VerificationFailed(msg) => {
                write!(f, "persisted state verification failed: {msg}")
            }
            Self::Io(msg) => write!(f, "state store I/O error: {msg}"),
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
/// Decouples the pure in-memory paging engine (`liminika-host`) from filesystem I/O and
/// cryptographic sealing (`liminika-store::LocalStateStore`) so hot/warm execution stays
/// `0`-dependency and WASM-compatible.
pub trait SpaceStateStore {
    /// Returns the configured [`PersistenceMode`].
    fn mode(&self) -> PersistenceMode;

    /// Loads and verifies dormant space state for `rel_path`.
    ///
    /// Returns `Ok(None)` when no persisted state exists yet for `rel_path`.
    ///
    /// # Errors
    /// Returns [`StateStoreError`] on invalid relative path, I/O error, or verification failure.
    fn load_state(
        &self,
        rel_path: &str,
        expected_topology_crc32: u32,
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
        _expected_topology_crc32: u32,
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
