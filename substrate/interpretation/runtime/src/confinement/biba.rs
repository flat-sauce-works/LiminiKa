// name: substrate/interpretation/runtime/src/confinement/biba.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Tree-Borrows-inspired width-4 provenance and orthogonal Biba integrity pinning
//! ([`ProvenancePin4`], aliased as [`BibaIntegrityPin`]) (`#![forbid(unsafe_code)]`, `0 float`,
//! `0 alloc`, `Copy`, WASM-compatible).
//!
//! Unifies two orthogonal integrity defenses in one single-source-of-truth value type:
//! 1. **Base public-plane Biba integrity**: stamps `(public_base_crc32, base_macro_epoch)` so
//!    cross-runtime handles (`public_base_crc32` mismatch) and stale public-plane drift
//!    (`base_macro_epoch` advance) fail closed with [`ProvenanceStatus::BaseDrift`].
//! 2. **Width-4 multi-parent Tree-Borrows provenance**: records up to `4` direct parent epochs
//!    tagged with [`ProvenanceAccessMode`] (`Frozen`, `Reserved`, or `Protected`):
//!    - External mutation or `FaultIsolated` on a `Protected` (required-guard) parent yields
//!      [`ProvenanceStatus::ProtectedViolation`] carrying a fixed-width `Copy`
//!      [`ProvenanceMismatch`] witness for causal replay and `ddmin`.
//!    - External mutation or `FaultIsolated` on a `Frozen` or `Reserved` parent yields
//!      [`ProvenanceStatus::Disabled`] carrying [`ProvenanceMismatch`].

use crate::topology_graph::{MAX_LAYER_PARENTS, SpaceId};

/// Tree-Borrows-inspired access mode attached to each pinned parent provenance slot (`Copy`, `u8`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProvenanceAccessMode {
    /// Shared read dependency; external parent mutation disables the pinned state.
    Frozen = 0,
    /// Speculative reservation dependency; external parent mutation disables the reservation.
    Reserved = 1,
    /// Required-guard parent protection; external mutation or fault isolation triggers a
    /// fail-closed protection violation rather than silent disablement.
    Protected = 2,
}

/// One pinned direct-parent provenance slot (`Copy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ParentPinSlot {
    /// Pinned direct parent space identifier (`SpaceId(0)` when inactive).
    pub space_id: SpaceId,
    /// Parent's committed `local_epoch` captured when the pin was stamped (`0` when inactive).
    pub pinned_epoch: u32,
    /// Tree-Borrows access mode governing invalidation semantics (`Frozen` when inactive).
    pub mode: ProvenanceAccessMode,
}

impl ParentPinSlot {
    /// Returns a strictly zeroed inactive parent provenance slot.
    #[inline(always)]
    #[must_use]
    pub const fn inactive() -> Self {
        Self {
            space_id: SpaceId(0),
            pinned_epoch: 0,
            mode: ProvenanceAccessMode::Frozen,
        }
    }

    /// Returns `true` iff every member of this slot is strictly zeroed / inactive.
    #[inline(always)]
    #[must_use]
    pub const fn is_zeroed(self) -> bool {
        self.space_id.0 == 0
            && self.pinned_epoch == 0
            && matches!(self.mode, ProvenanceAccessMode::Frozen)
    }
}

/// Fixed-width `Copy`, zero-`String` causal mismatch witness emitted when a pinned parent
/// advances externally or enters `Suspended(FaultIsolated)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProvenanceMismatch {
    /// Direct parent slot index (`0..4`) aligned with `TopologyGraph::parents(id)`.
    pub parent_slot: u8,
    /// Direct parent space identifier whose epoch or fault state diverged.
    pub parent_id: SpaceId,
    /// Parent `local_epoch` stamped when the pin was captured.
    pub pinned_epoch: u32,
    /// Live parent `local_epoch` observed at verification time.
    pub observed_epoch: u32,
    /// Tree-Borrows access mode of the diverged parent slot.
    pub mode: ProvenanceAccessMode,
}

/// Deterministic `O(1)` verification outcome returned by [`ProvenancePin4::verify`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProvenanceStatus {
    /// Owning graph digest, public macro epoch, and all active parent slots match.
    Valid,
    /// A `Frozen` or `Reserved` parent changed externally; dependent state is disabled.
    Disabled(ProvenanceMismatch),
    /// A `Protected` (required-guard) parent changed externally or entered `FaultIsolated`.
    ProtectedViolation(ProvenanceMismatch),
    /// Owning runtime `public_base_crc32` or public-plane `base_macro_epoch` drifted.
    BaseDrift {
        /// Expected `public_base_crc32` stamped into the pin.
        expected_crc32: u32,
        /// Live `public_base_crc32` of the runtime graph.
        observed_crc32: u32,
        /// Expected `public_macro_epoch` stamped into the pin.
        expected_macro_epoch: u32,
        /// Live `public_macro_epoch` of the runtime.
        observed_macro_epoch: u32,
    },
}

/// Unified width-4 Tree-Borrows provenance and orthogonal Biba integrity pin (`Copy`, `0 unsafe`,
/// `0 float`, `0 alloc`, zero raw strings).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProvenancePin4 {
    /// Immutable `public_base_crc32` of the owning [`crate::TopologyGraph`] at pin time.
    pub public_base_crc32: u32,
    /// Completed `TelemetryScope::PublicOnly` macro epoch at pin time.
    pub base_macro_epoch: u32,
    /// Active parent bitmask (`0..=0x0F`); inactive slots are strictly zeroed.
    pub active_mask: u8,
    /// Fixed width-4 parent provenance slots aligned with `TopologyGraph::parents(id)`.
    pub slots: [ParentPinSlot; MAX_LAYER_PARENTS],
}

/// Single-SSOT alias preserving orthogonal Biba integrity pin terminology over [`ProvenancePin4`].
pub type BibaIntegrityPin = ProvenancePin4;

impl ProvenancePin4 {
    /// Captures a root-level Biba integrity pin with zero active parent slots (`active_mask == 0`).
    #[inline(always)]
    #[must_use]
    pub const fn capture(public_base_crc32: u32, base_macro_epoch: u32) -> Self {
        Self {
            public_base_crc32,
            base_macro_epoch,
            active_mask: 0,
            slots: [ParentPinSlot::inactive(); MAX_LAYER_PARENTS],
        }
    }

    /// Validates and constructs a width-4 [`ProvenancePin4`], rejecting `active_mask > 0x0F` or
    /// any non-zero inactive slot fail-closed.
    #[must_use]
    pub const fn try_new(
        public_base_crc32: u32,
        base_macro_epoch: u32,
        active_mask: u8,
        slots: [ParentPinSlot; MAX_LAYER_PARENTS],
    ) -> Option<Self> {
        if (active_mask & !0x0F) != 0 {
            return None;
        }
        let mut i = 0usize;
        while i < MAX_LAYER_PARENTS {
            if ((active_mask >> i) & 1) == 0 && !slots[i].is_zeroed() {
                return None;
            }
            i += 1;
        }
        Some(Self {
            public_base_crc32,
            base_macro_epoch,
            active_mask,
            slots,
        })
    }

    /// Returns `true` iff both `public_base_crc32` and `base_macro_epoch` match `current` exactly.
    #[inline(always)]
    #[must_use]
    pub const fn matches_runtime(self, current: Self) -> bool {
        self.public_base_crc32 == current.public_base_crc32
            && self.base_macro_epoch == current.base_macro_epoch
    }

    /// Returns `true` iff the owning graph's `public_base_crc32` matches `current` (used to reject
    /// foreign-runtime handles even during explicit cleanup after epoch drift).
    #[inline(always)]
    #[must_use]
    pub const fn matches_graph(self, current: Self) -> bool {
        self.public_base_crc32 == current.public_base_crc32
    }

    /// Verifies this pin in strict `O(1)` fail-closed priority order:
    /// 1. Foreign runtime (`public_base_crc32 != observed_crc32`) -> [`ProvenanceStatus::BaseDrift`].
    /// 2. Any active `Protected` parent whose epoch drifted or is `fault_isolated` ->
    ///    [`ProvenanceStatus::ProtectedViolation`].
    /// 3. Any active `Frozen`/`Reserved` parent whose epoch drifted or is `fault_isolated` ->
    ///    [`ProvenanceStatus::Disabled`].
    /// 4. Public-plane macro epoch advance (`base_macro_epoch != observed_macro_epoch`) ->
    ///    [`ProvenanceStatus::BaseDrift`].
    /// 5. Otherwise -> [`ProvenanceStatus::Valid`].
    #[must_use]
    pub fn verify(
        self,
        observed_crc32: u32,
        observed_macro_epoch: u32,
        mut observe_parent: impl FnMut(SpaceId) -> (u32, bool),
    ) -> ProvenanceStatus {
        if self.public_base_crc32 != observed_crc32 {
            return ProvenanceStatus::BaseDrift {
                expected_crc32: self.public_base_crc32,
                observed_crc32,
                expected_macro_epoch: self.base_macro_epoch,
                observed_macro_epoch,
            };
        }

        let mut first_disabled: Option<ProvenanceMismatch> = None;
        for i in 0..MAX_LAYER_PARENTS {
            if ((self.active_mask >> i) & 1) == 0 {
                continue;
            }
            let slot = self.slots[i];
            let (obs_epoch, is_fault_isolated) = observe_parent(slot.space_id);
            if is_fault_isolated || obs_epoch != slot.pinned_epoch {
                let mismatch = ProvenanceMismatch {
                    parent_slot: i as u8,
                    parent_id: slot.space_id,
                    pinned_epoch: slot.pinned_epoch,
                    observed_epoch: obs_epoch,
                    mode: slot.mode,
                };
                if matches!(slot.mode, ProvenanceAccessMode::Protected) {
                    return ProvenanceStatus::ProtectedViolation(mismatch);
                }
                if first_disabled.is_none() {
                    first_disabled = Some(mismatch);
                }
            }
        }

        if let Some(mismatch) = first_disabled {
            return ProvenanceStatus::Disabled(mismatch);
        }

        if self.base_macro_epoch != observed_macro_epoch {
            return ProvenanceStatus::BaseDrift {
                expected_crc32: self.public_base_crc32,
                observed_crc32,
                expected_macro_epoch: self.base_macro_epoch,
                observed_macro_epoch,
            };
        }

        ProvenanceStatus::Valid
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provenance_pin4_rejects_bad_mask_nonzero_inactive_and_enforces_priority_order() {
        let mut slots = [ParentPinSlot::inactive(); MAX_LAYER_PARENTS];
        slots[0] = ParentPinSlot {
            space_id: SpaceId(1),
            pinned_epoch: 5,
            mode: ProvenanceAccessMode::Frozen,
        };
        slots[1] = ParentPinSlot {
            space_id: SpaceId(2),
            pinned_epoch: 9,
            mode: ProvenanceAccessMode::Protected,
        };

        // Invalid mask > 0x0F rejected.
        assert!(ProvenancePin4::try_new(0xAA, 10, 0x10, slots).is_none());
        // Non-zero inactive slot 1 when active_mask = 0b01 rejected.
        assert!(ProvenancePin4::try_new(0xAA, 10, 0b01, slots).is_none());

        let pin = ProvenancePin4::try_new(0xAA, 10, 0b11, slots).expect("valid pin");

        // 1. Exact match => Valid.
        let status = pin.verify(0xAA, 10, |id| match id.0 {
            1 => (5, false),
            2 => (9, false),
            _ => (0, false),
        });
        assert_eq!(status, ProvenanceStatus::Valid);

        // 2. Foreign CRC takes precedence over everything => BaseDrift.
        let foreign = pin.verify(0xBB, 10, |_| (99, true));
        assert_eq!(
            foreign,
            ProvenanceStatus::BaseDrift {
                expected_crc32: 0xAA,
                observed_crc32: 0xBB,
                expected_macro_epoch: 10,
                observed_macro_epoch: 10,
            }
        );

        // 3. Protected parent violation takes precedence over Frozen disablement and epoch drift.
        let prot = pin.verify(0xAA, 11, |id| match id.0 {
            1 => (6, false),
            2 => (9, true),
            _ => (0, false),
        });
        assert_eq!(
            prot,
            ProvenanceStatus::ProtectedViolation(ProvenanceMismatch {
                parent_slot: 1,
                parent_id: SpaceId(2),
                pinned_epoch: 9,
                observed_epoch: 9,
                mode: ProvenanceAccessMode::Protected,
            })
        );

        // 4. Frozen parent drift => Disabled.
        let dis = pin.verify(0xAA, 11, |id| match id.0 {
            1 => (6, false),
            2 => (9, false),
            _ => (0, false),
        });
        assert_eq!(
            dis,
            ProvenanceStatus::Disabled(ProvenanceMismatch {
                parent_slot: 0,
                parent_id: SpaceId(1),
                pinned_epoch: 5,
                observed_epoch: 6,
                mode: ProvenanceAccessMode::Frozen,
            })
        );

        // 5. Unrelated public macro epoch drift => BaseDrift.
        let drift = pin.verify(0xAA, 12, |id| match id.0 {
            1 => (5, false),
            2 => (9, false),
            _ => (0, false),
        });
        assert_eq!(
            drift,
            ProvenanceStatus::BaseDrift {
                expected_crc32: 0xAA,
                observed_crc32: 0xAA,
                expected_macro_epoch: 10,
                observed_macro_epoch: 12,
            }
        );
    }
}
