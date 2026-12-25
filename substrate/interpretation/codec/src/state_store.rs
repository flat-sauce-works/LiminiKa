// name: substrate/interpretation/codec/src/state_store.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure in-memory persistence boundary (`0` external deps, `0` `std::fs`, WASM-compatible).
//!
//! Defines [`SpaceStateMeta`], [`DormantSpaceState`] (with safe wall-clock absence decay),
//! [`PersistenceMode`], [`StateStoreError`], the [`SpaceStateStore`] storage boundary trait, and
//! [`NoopStateStore`] for volatile / WASM / in-memory execution.
//!
//! Cold filesystem `.lmnkl` persistence, `.corrupt` quarantine, and cryptographic sealing live
//! strictly outside `liminika-runtime` in `platform/fs` and `platform/crypto`.

use std::fmt;

use liminika_core::{BoundBank, TraceBank};
use liminika_kernel::KernelState;
use liminika_liminal::{
    BoundaryPulse, LogicalEpoch, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, PolicyTag,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, TRACE_BANK_CAPACITY, restrict_blocks_egress,
    scrub_bytes_in_place,
};

use crate::RUNTIME_BOUND_AXES;
use crate::blueprint::{MAX_LAYER_PARENTS, RootDomain};
use crate::clock::{AbsenceClockMode, DecayUnitSec, WallClockSec};
use crate::path_policy::{PathGuardError, validate_logical_state_locator};

/// `.lmnkl` section ID `0x0100`: `64 B` space state metadata header (`SpaceStateMeta`).
pub const SECTION_SPACE_STATE_META: u16 = 0x0100;

/// `.lmnkl` section ID `0x0101`: `64 B` dormant [`BoundaryPulse`] for zero-unfold startup seeding.
pub const SECTION_DORMANT_PULSE: u16 = 0x0101;

/// Current `.lmnkl` inner space state metadata schema version (`1`: naturally 8-byte-aligned
/// `64 B` `SpaceStateMeta` at `0x0100` with `last_seen_parent_epochs: [u32; 4]`,
/// `bound_axis_count: u8`, and `15 B` zero-reserved tail + `64 B` `BoundaryPulse` at `0x0101`,
/// sealed inside an authenticated `LMSL` Per-File Slot Seal envelope).
pub const LMNKL_SCHEMA_VERSION: u32 = 1;

/// `SpaceStateMeta::origin_flags` bit `0`: space originated from a `local_only` space
/// (irreversible).
pub const STATE_META_FLAG_LOCAL_ONLY: u32 = 1 << 0;

/// `SpaceStateMeta::origin_flags` bit `1`: monotonic latch set permanently once any confidential
/// input, pulse, or trace entry has been recorded on this state snapshot.
pub const STATE_META_FLAG_EVER_CONFIDENTIAL: u32 = 1 << 1;

/// Known valid bitmask for [`SpaceStateMeta::origin_flags`] (bits `2..31` fail closed if
/// non-zero).
pub const STATE_META_KNOWN_FLAGS: u32 =
    STATE_META_FLAG_LOCAL_ONLY | STATE_META_FLAG_EVER_CONFIDENTIAL;

/// Default stack capacity of [`TraceBank`] persisted inside `.lmnkl` (`TRACE_BANK_CAPACITY = 16`).
pub const RUNTIME_TRACE_CAP: usize = TRACE_BANK_CAPACITY;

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
/// use liminika_codec::scrub_vec_capacity;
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
/// use liminika_codec::scrub_string_capacity;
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

/// Zero-`unsafe` RAII guard wrapping an owned `Vec<u8>` that unconditionally scrubs its full
/// allocated capacity (`0..cap`) on drop unless explicitly moved out via [`Self::into_inner`].
pub(crate) struct ScrubVecGuard(Vec<u8>);

impl ScrubVecGuard {
    #[inline]
    pub(crate) fn new(buf: Vec<u8>) -> Self {
        Self(buf)
    }

    #[inline]
    pub(crate) fn from_slice(src: &[u8]) -> Self {
        Self(src.to_vec())
    }

    #[inline]
    pub(crate) fn zeroed(len: usize) -> Self {
        Self(vec![0u8; len])
    }

    /// Consumes the guard and transfers ownership of the inner `Vec<u8>` without scrubbing
    /// (caller assumes responsibility for scrubbing via an owning `Drop` type).
    #[inline]
    pub(crate) fn into_inner(mut self) -> Vec<u8> {
        core::mem::take(&mut self.0)
    }
}

impl core::ops::Deref for ScrubVecGuard {
    type Target = Vec<u8>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl core::ops::DerefMut for ScrubVecGuard {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Drop for ScrubVecGuard {
    fn drop(&mut self) {
        scrub_vec_capacity(&mut self.0);
    }
}

/// Zero-`unsafe` RAII guard wrapping a fixed-size `[u8; N]` stack buffer that unconditionally
/// zeroes every byte on drop.
pub(crate) struct ScrubBytesGuard<const N: usize>([u8; N]);

impl<const N: usize> ScrubBytesGuard<N> {
    #[inline]
    pub(crate) const fn new(bytes: [u8; N]) -> Self {
        Self(bytes)
    }

    #[inline]
    pub(crate) const fn zeroed() -> Self {
        Self([0u8; N])
    }

    #[inline]
    pub(crate) const fn as_slice(&self) -> &[u8; N] {
        &self.0
    }

    #[inline]
    pub(crate) const fn as_mut_array(&mut self) -> &mut [u8; N] {
        &mut self.0
    }
}

impl<const N: usize> Drop for ScrubBytesGuard<N> {
    fn drop(&mut self) {
        scrub_bytes(&mut self.0);
    }
}

/// Space state metadata stored in section `0x0100` (`64 B`, `schema_version = 1`) paired with
/// `0x0101` dormant `BoundaryPulse` (`64 B`) inside a `.lmnkl` local state container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpaceStateMeta {
    /// Space state metadata schema version ([`LMNKL_SCHEMA_VERSION`] = `1`).
    pub schema_version: u32,
    /// Logical epoch identifier mirrored from [`KernelState::epoch_id`].
    pub logical_epoch_id: LogicalEpoch,
    /// Wall-clock timestamp in Unix seconds when this state was last active (sole SSOT; outer
    /// container header `timestamp_epoch_sec` stays `0` and outer `LMSL` header carries zero wall
    /// clock).
    pub last_active_unix_sec: WallClockSec,
    /// Seconds per absence decay tick (`DecayUnitSec::DISABLED` disables decay).
    pub decay_unit_sec: DecayUnitSec,
    /// Bound `SpaceTopology` IEEE CRC32 verified fail-closed inside the encrypted inner container.
    pub topology_crc32: u32,
    /// Recent 32-parent-turn co-activity bitmask persisted across process restarts.
    pub phase_window_bits: u32,
    /// Monotonic origin and confidentiality latch flags ([`STATE_META_FLAG_LOCAL_ONLY`] and
    /// [`STATE_META_FLAG_EVER_CONFIDENTIAL`]; unknown bits rejected fail-closed).
    pub origin_flags: u32,
    /// Direct parent spaces' `local_epoch` values observed at this space's prior active cut
    /// (`parents[0..4]`; unused slots `parent_count..4` MUST remain `LogicalEpoch::ZERO`).
    pub last_seen_parent_epochs: [LogicalEpoch; MAX_LAYER_PARENTS],
    /// Number of physical bound axes encoded in `SECTION_KIND_BOUND_BANK` (`1..=8`).
    pub bound_axis_count: u8,
    /// Latest dormant `64 B` [`BoundaryPulse`] persisted in section `0x0101`.
    pub last_pulse: BoundaryPulse,
}

/// Complete persisted three-section dormant state for one space (`KernelState`, `TraceBank`,
/// `BoundBank`) paired with `0x0100` [`SpaceStateMeta`].
///
/// Implements a manually redacted [`fmt::Debug`] so formatting a dormant state snapshot never
/// exposes confidential kernel, trace, or pulse internals.
#[derive(Clone, PartialEq, Eq)]
pub struct DormantSpaceState {
    /// Space state metadata and dormant `BoundaryPulse`.
    pub meta: SpaceStateMeta,
    /// `Lv.1` persistent cross-turn kernel state.
    pub kernel_state: KernelState,
    /// `Lv.2` long-term consumptive decay memory bank.
    pub trace_bank: TraceBank<RUNTIME_TRACE_CAP>,
    /// `Lv.2` multi-axis physical resource bound bank.
    pub bound_bank: BoundBank<RUNTIME_BOUND_AXES>,
}

impl fmt::Debug for DormantSpaceState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("DormantSpaceState([REDACTED])")
    }
}

impl DormantSpaceState {
    /// Overwrites every member of this dormant snapshot with zeroed defaults and passes the result
    /// through [`core::hint::black_box`] to discourage dead-store elimination (`0 unsafe`).
    pub fn zero_scrub(&mut self) {
        self.meta = SpaceStateMeta {
            schema_version: 0,
            logical_epoch_id: LogicalEpoch::ZERO,
            last_active_unix_sec: WallClockSec::new(0),
            decay_unit_sec: DecayUnitSec::DISABLED,
            topology_crc32: 0,
            phase_window_bits: 0,
            origin_flags: 0,
            last_seen_parent_epochs: [LogicalEpoch::ZERO; MAX_LAYER_PARENTS],
            bound_axis_count: 0,
            last_pulse: BoundaryPulse::zeroed(),
        };
        self.kernel_state = KernelState::default();
        self.trace_bank = TraceBank::empty();
        if let Some(zeroed_bounds) = BoundBank::new(
            [liminika_kernel::PhysicalBoundSpec::new(1, 0, 1, 1, 1); RUNTIME_BOUND_AXES],
            [0; RUNTIME_BOUND_AXES],
        ) {
            self.bound_bank = zeroed_bounds;
        }
        let _ = core::hint::black_box(&mut self.meta);
        let _ = core::hint::black_box(&mut self.kernel_state);
        let _ = core::hint::black_box(&mut self.trace_bank);
        let _ = core::hint::black_box(&mut self.bound_bank);
    }

    /// Applies `ticks` (capped at [`MAX_ABSENCE_TICKS`]) of absence decay across
    /// [`TraceBank`] and [`KernelState::residual_trace`], returning the exact tick count applied
    /// (`0..=255`).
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
    /// - [`AbsenceClockMode::WallClockSec`] uses depth-0 physical wall-clock seconds (NTP-safe).
    /// - [`AbsenceClockMode::ParentTurns`] uses discrete elapsed turns of the primary temporal
    ///   parent (`parents[0]` under the `v1.0` contract; all `0..4` parent epochs are preserved
    ///   independently in `meta.last_seen_parent_epochs` for `ProvenancePin4`).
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
        let ticks = mode.elapsed_ticks(
            now_unix_sec,
            self.meta.last_active_unix_sec,
            parent_delta_epochs,
            MAX_ABSENCE_TICKS,
        );
        let applied = self.apply_absence_ticks(ticks, decay_shift, residual_floor_q7);
        if applied > 0 && mode.is_wall_clock_sec() {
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
    /// `local_only` marker (`STATE_META_FLAG_LOCAL_ONLY`, `STATE_META_FLAG_EVER_CONFIDENTIAL`,
    /// `POLICY_TAG_SECRET`, `POLICY_TAG_LOCAL_ONLY`, `RESTRICT_LOCAL_ONLY`, or
    /// `RESTRICT_NO_EGRESS`) inside `meta`, `meta.last_pulse`, or occupied `trace_bank` slots.
    #[must_use]
    pub fn has_confidential_markers(&self) -> bool {
        const CONF_TAGS: u8 = POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
        const CONF_RESTRICT: u8 = RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;

        if (self.meta.origin_flags
            & (STATE_META_FLAG_LOCAL_ONLY | STATE_META_FLAG_EVER_CONFIDENTIAL))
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
        for idx in 0..RUNTIME_TRACE_CAP {
            if let Some(slot) = self.trace_bank.get(idx)
                && slot.is_occupied()
                && (slot.policy_tag.has_any(CONF_TAGS)
                    || restrict_blocks_egress(slot.restrict_mask)
                    || (slot.restrict_mask & CONF_RESTRICT) != 0)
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

/// Pathless logical space identity hashed with BLAKE3 (`LMNK-V1-SPACE-BIND\0`) into Per-File
/// Slot Seal headers and AADs (strictly excludes host paths, `state_rel`, `topology_crc32`, and
/// wall-clock timestamps).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpaceBindingSpec<'a> {
    /// Blueprint scope identifier (e.g., canonical `blueprint_rel`).
    pub blueprint_scope: &'a str,
    /// Space name within the blueprint.
    pub space_name: &'a str,
    /// Resolved 4-root-domain classification (`State` / `Contact` / `Trace` / `Verify`).
    pub domain: RootDomain,
    /// Static confinement zone (`false` = `public`, `true` = `confined`).
    pub is_local_only: bool,
}

/// Expected space-binding and confinement metadata enforced fail-closed when loading `.lmnkl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateLoadExpectation {
    /// Expected `SpaceTopology` IEEE CRC32 verified inside the decrypted inner `LMNK` container.
    pub topology_crc32: u32,
    /// Expected Pathless BLAKE3 space-identity binding (`compute_space_binding_blake3`).
    pub space_binding_blake3: [u8; 32],
    /// Static confinement zone of the target space (`false` rejects any confidential/local state).
    pub is_local_only: bool,
    /// Number of direct parents (`0..=4`); slots `parent_count..4` in
    /// [`SpaceStateMeta::last_seen_parent_epochs`] MUST be zero.
    pub parent_count: u8,
}

/// Structured fail-closed verification failure category reported by [`StateStoreError`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateVerificationFailure {
    /// Underlying `Lv.2` container header, section directory, or CRC32 check failed.
    ContainerCorrupted,
    /// Cryptographic digest or Ed25519 signature policy check failed.
    IntegrityFailed,
    /// Container lacked mandatory `CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_SNAPSHOT` flags.
    MissingLocalSnapshotFlags,
    /// Space state metadata schema version disagreed with [`LMNKL_SCHEMA_VERSION`].
    UnsupportedSchema,
    /// Persisted `topology_crc32` disagreed with the active blueprint topology.
    TopologyCrcMismatch,
    /// Persisted `space_binding_blake3` disagreed with the target space identity.
    SpaceBindingMismatch,
    /// Attempted to downgrade-load a `local_only` or ever-confidential snapshot into a public space.
    ConfidentialDowngradeDenied,
    /// Unknown `origin_flags` bits or non-zero reserved bytes were present in `SpaceStateMeta`.
    ReservedBitsNonZero,
    /// Required section was absent, truncated, or failed `Lv.1`/`Lv.2` SSOT restore invariants.
    InvalidSectionPayload,
    /// Per-File Slot Seal `KeyWrap` unwrap failed (unconditionally fail-closed against rollback).
    KeyUnwrapFailed,
    /// Observed `save_seq` regressed below the process-local monotonic high-water mark.
    RollbackDetected,
    /// Outer Slot Seal envelope failed structural, slot-ID, scheme, or AEAD verification.
    SlotIntegrityUndefined,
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
            Self::SpaceBindingMismatch => "space_binding_blake3 mismatch",
            Self::ConfidentialDowngradeDenied => {
                "confidential or local_only snapshot cannot downgrade-load into a public space"
            }
            Self::ReservedBitsNonZero => "non-zero reserved bytes or unknown origin_flags bits",
            Self::InvalidSectionPayload => "invalid or truncated .lmnkl section payload",
            Self::KeyUnwrapFailed => "slot seal KEK unwrap failed",
            Self::RollbackDetected => "slot seal save_seq rollback detected",
            Self::SlotIntegrityUndefined => "slot seal envelope or A/B pair integrity undefined",
        };
        f.write_str(msg)
    }
}

/// Structured fail-closed error returned across the [`SpaceStateStore`] boundary.
///
/// Strictly `Copy` and free of raw strings (`NoRawStringInSecurityError` / `Envelope Axiom EA-04`).
#[non_exhaustive]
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

/// Abstract cold-storage boundary consumed by `liminika_runtime::PageManager`.
///
/// Decouples the pure in-memory paging engine (`liminika-runtime`) from filesystem I/O and
/// cryptographic sealing (`platform/fs` + `platform/crypto`) so hot/warm execution stays
/// `0`-dependency and WASM-compatible.
pub trait SpaceStateStore: Send + Sync {
    /// Returns the configured [`PersistenceMode`].
    fn mode(&self) -> PersistenceMode;

    /// Computes the deterministic Pathless 32-byte `space_binding_blake3` for `spec`.
    fn compute_space_binding(&self, spec: SpaceBindingSpec<'_>) -> [u8; 32];

    /// Loads and verifies dormant space state for logical `rel_path` against `expect`.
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

    /// Persists `state` at logical `rel_path` bound cryptographically to `space_binding_blake3`.
    ///
    /// # Errors
    /// Returns [`StateStoreError::EphemeralPersistDenied`] in ephemeral mode, or path/I/O errors.
    fn save_state(
        &self,
        rel_path: &str,
        space_binding_blake3: [u8; 32],
        state: &DormantSpaceState,
    ) -> Result<(), StateStoreError>;

    /// Permanently removes persisted state at logical `rel_path` (all physical slots and `.corrupt`
    /// artifacts; idempotent when absent).
    ///
    /// # Errors
    /// Returns [`StateStoreError`] on invalid relative path or backing-store I/O failure.
    fn delete_state(&self, rel_path: &str) -> Result<(), StateStoreError> {
        validate_logical_state_locator(rel_path)?;
        Ok(())
    }
}

impl<T: SpaceStateStore + ?Sized> SpaceStateStore for std::sync::Arc<T> {
    #[inline(always)]
    fn mode(&self) -> PersistenceMode {
        (**self).mode()
    }

    #[inline(always)]
    fn compute_space_binding(&self, spec: SpaceBindingSpec<'_>) -> [u8; 32] {
        (**self).compute_space_binding(spec)
    }

    #[inline(always)]
    fn load_state(
        &self,
        rel_path: &str,
        expect: StateLoadExpectation,
    ) -> Result<Option<DormantSpaceState>, StateStoreError> {
        (**self).load_state(rel_path, expect)
    }

    #[inline(always)]
    fn save_state(
        &self,
        rel_path: &str,
        space_binding_blake3: [u8; 32],
        state: &DormantSpaceState,
    ) -> Result<(), StateStoreError> {
        (**self).save_state(rel_path, space_binding_blake3, state)
    }

    #[inline(always)]
    fn delete_state(&self, rel_path: &str) -> Result<(), StateStoreError> {
        (**self).delete_state(rel_path)
    }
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

    #[inline(always)]
    fn compute_space_binding(&self, _spec: SpaceBindingSpec<'_>) -> [u8; 32] {
        [0u8; 32]
    }

    fn load_state(
        &self,
        rel_path: &str,
        _expect: StateLoadExpectation,
    ) -> Result<Option<DormantSpaceState>, StateStoreError> {
        validate_logical_state_locator(rel_path)?;
        Ok(None)
    }

    fn save_state(
        &self,
        _rel_path: &str,
        _space_binding_blake3: [u8; 32],
        _state: &DormantSpaceState,
    ) -> Result<(), StateStoreError> {
        Err(StateStoreError::EphemeralPersistDenied)
    }

    fn delete_state(&self, rel_path: &str) -> Result<(), StateStoreError> {
        validate_logical_state_locator(rel_path)?;
        Ok(())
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
            meta: SpaceStateMeta {
                schema_version: LMNKL_SCHEMA_VERSION,
                logical_epoch_id: LogicalEpoch::new(42),
                last_active_unix_sec: WallClockSec::new(1_700_000_000),
                decay_unit_sec: DecayUnitSec::new(60),
                topology_crc32: 0x1234_5678,
                phase_window_bits: 0xFFFF,
                origin_flags: STATE_META_FLAG_LOCAL_ONLY | STATE_META_FLAG_EVER_CONFIDENTIAL,
                last_seen_parent_epochs: [
                    LogicalEpoch::new(7),
                    LogicalEpoch::ZERO,
                    LogicalEpoch::ZERO,
                    LogicalEpoch::ZERO,
                ],
                bound_axis_count: RUNTIME_BOUND_AXES as u8,
                last_pulse: pulse,
            },
            kernel_state: KernelState::new(12_000, 10),
            trace_bank,
            bound_bank: BoundBank::new(
                [PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40); RUNTIME_BOUND_AXES],
                [5_000; RUNTIME_BOUND_AXES],
            )
            .expect("valid bound specs"),
        };
        assert!(state.has_confidential_markers());
        let dbg_out = format!("{state:?}");
        assert_eq!(dbg_out, "DormantSpaceState([REDACTED])");
        assert!(!dbg_out.contains("1234"));
        assert!(!dbg_out.contains("DEAD"));
        assert!(!dbg_out.contains("1700000000"));
        state.zero_scrub();
        assert!(!state.has_confidential_markers());
        assert_eq!(state.meta.origin_flags, 0);
        assert_eq!(state.meta.topology_crc32, 0);
        assert_eq!(state.meta.last_pulse, BoundaryPulse::zeroed());
        assert_eq!(state.trace_bank.active_count(), 0);
    }

    #[test]
    fn state_verification_failure_all_variants_format_and_wrap_cleanly() {
        let all = [
            StateVerificationFailure::ContainerCorrupted,
            StateVerificationFailure::IntegrityFailed,
            StateVerificationFailure::MissingLocalSnapshotFlags,
            StateVerificationFailure::UnsupportedSchema,
            StateVerificationFailure::TopologyCrcMismatch,
            StateVerificationFailure::SpaceBindingMismatch,
            StateVerificationFailure::ConfidentialDowngradeDenied,
            StateVerificationFailure::ReservedBitsNonZero,
            StateVerificationFailure::InvalidSectionPayload,
            StateVerificationFailure::KeyUnwrapFailed,
            StateVerificationFailure::RollbackDetected,
            StateVerificationFailure::SlotIntegrityUndefined,
        ];
        for reason in all {
            let err = StateStoreError::VerificationFailed(reason);
            assert!(!reason.to_string().is_empty());
            assert!(err.to_string().contains(&reason.to_string()));
        }
    }
}
