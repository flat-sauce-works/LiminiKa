// name: substrate/interpretation/runtime/src/confinement/biba.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Tree-Borrows-inspired width-4 provenance and orthogonal Biba integrity pinning
//! ([`ProvenancePin4`], aliased as [`BibaIntegrityPin`]) (`#![forbid(unsafe_code)]`, `0 float`,
//! `0 alloc`, `Copy`, WASM-compatible).
//!
//! Unifies two orthogonal integrity defenses in one single-source-of-truth value type:
//! 1. **Base public-plane Biba integrity**: stamps `(runtime_id, public_base_crc32,
//!    public_macro_epoch)` so cross-runtime handles (even across distinct [`crate::Runtime`]
//!    instances built from identical blueprints) and stale public-plane drift fail closed with
//!    [`ProvenanceStatus::BaseDrift`].
//! 2. **Width-4 multi-parent Tree-Borrows provenance**: records up to `4` direct parent epochs
//!    tagged with [`ProvenanceAccessMode`] (`Frozen`, `Reserved`, or `Protected`):
//!    - External mutation or `FaultIsolated` on a `Protected` (required-guard) parent yields
//!      [`ProvenanceStatus::ProtectedViolation`] carrying a fixed-width `Copy`
//!      [`ProvenanceMismatch`] witness for causal replay and `ddmin`.
//!    - External mutation or `FaultIsolated` on a `Frozen` or `Reserved` parent yields
//!      [`ProvenanceStatus::Disabled`] carrying [`ProvenanceMismatch`].
//!
//! All [`ProvenancePin4`] and [`ParentPinSlot`] members are strictly private; external crates
//! cannot forge pins via struct literals (`E0451`) or direct constructors (`E0599`):
//!
//! ```compile_fail,E0451
//! use liminika_runtime::{ParentPinSlot, ProvenanceAccessMode, ProvenancePin4, SpaceId};
//!
//! let _forged = ProvenancePin4 {
//!     public_base_crc32: 0,
//!     public_macro_epoch: 0,
//!     active_mask: 0,
//!     slots: [ParentPinSlot {
//!         space_id: SpaceId(0),
//!         pinned_epoch: 0,
//!         mode: ProvenanceAccessMode::Frozen,
//!     }; 4],
//! };
//! ```
//!
//! ```compile_fail,E0599
//! use liminika_runtime::ProvenancePin4;
//!
//! let _forged = ProvenancePin4::capture(0x1234_5678, 0);
//! ```

use core::fmt;
use core::num::NonZeroU64;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::topology_graph::{MAX_LAYER_PARENTS, SpaceId};

static NEXT_RUNTIME_ID: AtomicU64 = AtomicU64::new(1);

/// Process-local monotonic non-zero runtime instance tag (`0` exposure in public outputs or
/// `Debug` formatting; strictly for fail-closed cross-runtime witness/handle rejection).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct RuntimeId(NonZeroU64);

impl RuntimeId {
    /// Allocates a fresh process-local non-zero [`RuntimeId`] (`0 unwrap`, `wasm32`-safe).
    #[inline]
    #[must_use]
    pub(crate) fn next() -> Self {
        loop {
            let raw = NEXT_RUNTIME_ID.fetch_add(1, Ordering::Relaxed);
            if let Some(nz) = NonZeroU64::new(raw) {
                return Self(nz);
            }
        }
    }
}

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

/// One pinned direct-parent provenance slot (`Copy`, private members; inspect via read-only
/// accessors).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ParentPinSlot {
    space_id: SpaceId,
    pinned_epoch: u32,
    mode: ProvenanceAccessMode,
}

impl ParentPinSlot {
    /// Constructs a pinned parent provenance slot (crate-private).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn new(
        space_id: SpaceId,
        pinned_epoch: u32,
        mode: ProvenanceAccessMode,
    ) -> Self {
        Self {
            space_id,
            pinned_epoch,
            mode,
        }
    }

    /// Returns a strictly zeroed inactive parent provenance slot (crate-private).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn inactive() -> Self {
        Self {
            space_id: SpaceId(0),
            pinned_epoch: 0,
            mode: ProvenanceAccessMode::Frozen,
        }
    }

    /// Returns the pinned direct parent [`SpaceId`] (`SpaceId(0)` when inactive).
    #[inline(always)]
    #[must_use]
    pub const fn space_id(self) -> SpaceId {
        self.space_id
    }

    /// Returns the parent's committed `local_epoch` stamped at pin time (`0` when inactive).
    #[inline(always)]
    #[must_use]
    pub const fn pinned_epoch(self) -> u32 {
        self.pinned_epoch
    }

    /// Returns the Tree-Borrows [`ProvenanceAccessMode`] governing invalidation semantics.
    #[inline(always)]
    #[must_use]
    pub const fn mode(self) -> ProvenanceAccessMode {
        self.mode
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
    /// Owning runtime, graph digest, public macro epoch, and all active parent slots match.
    Valid,
    /// A `Frozen` or `Reserved` parent changed externally; dependent state is disabled.
    Disabled(ProvenanceMismatch),
    /// A `Protected` (required-guard) parent changed externally or entered `FaultIsolated`.
    ProtectedViolation(ProvenanceMismatch),
    /// Owning runtime identity, `public_base_crc32`, or `public_macro_epoch` drifted.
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
/// `0 float`, `0 alloc`, zero raw strings, private members).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProvenancePin4 {
    runtime_id: Option<RuntimeId>,
    public_base_crc32: u32,
    public_macro_epoch: u32,
    active_mask: u8,
    slots: [ParentPinSlot; MAX_LAYER_PARENTS],
}

impl fmt::Debug for ProvenancePin4 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Never expose process-local `runtime_id` in public Debug output.
        write!(
            f,
            "ProvenancePin4 {{ public_base_crc32: {}, public_macro_epoch: {}, \
             active_mask: {}, slots: {:?} }}",
            self.public_base_crc32, self.public_macro_epoch, self.active_mask, self.slots,
        )
    }
}

/// Single-SSOT alias preserving orthogonal Biba integrity pin terminology over [`ProvenancePin4`].
pub type BibaIntegrityPin = ProvenancePin4;

impl ProvenancePin4 {
    /// Returns a strictly zeroed inert sentinel (`runtime_id == None`, fails closed against every
    /// live runtime; strictly for `zero_scrub` use).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn zeroed() -> Self {
        Self {
            runtime_id: None,
            public_base_crc32: 0,
            public_macro_epoch: 0,
            active_mask: 0,
            slots: [ParentPinSlot::inactive(); MAX_LAYER_PARENTS],
        }
    }

    /// Captures a root-level Biba integrity pin bound to `runtime_id` with zero active parent
    /// slots (`active_mask == 0`).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn capture(
        runtime_id: RuntimeId,
        public_base_crc32: u32,
        public_macro_epoch: u32,
    ) -> Self {
        Self {
            runtime_id: Some(runtime_id),
            public_base_crc32,
            public_macro_epoch,
            active_mask: 0,
            slots: [ParentPinSlot::inactive(); MAX_LAYER_PARENTS],
        }
    }

    /// Validates and constructs a width-4 [`ProvenancePin4`] bound to `runtime_id`, rejecting
    /// `active_mask > 0x0F` or any non-zero inactive slot fail-closed.
    #[must_use]
    pub(crate) const fn try_new(
        runtime_id: RuntimeId,
        public_base_crc32: u32,
        public_macro_epoch: u32,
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
            runtime_id: Some(runtime_id),
            public_base_crc32,
            public_macro_epoch,
            active_mask,
            slots,
        })
    }

    /// Returns the immutable `public_base_crc32` stamped when this pin was captured.
    #[inline(always)]
    #[must_use]
    pub const fn public_base_crc32(self) -> u32 {
        self.public_base_crc32
    }

    /// Returns the completed `TelemetryScope::PublicOnly` macro epoch stamped at pin time.
    #[inline(always)]
    #[must_use]
    pub const fn public_macro_epoch(self) -> u32 {
        self.public_macro_epoch
    }

    /// Returns the 4-bit active parent bitmask (`0..=0x0F`).
    #[inline(always)]
    #[must_use]
    pub const fn active_mask(self) -> u8 {
        self.active_mask
    }

    /// Borrows all 4 direct-parent provenance slots aligned with `TopologyGraph::parents(id)`.
    #[inline(always)]
    #[must_use]
    pub const fn slots(&self) -> &[ParentPinSlot; MAX_LAYER_PARENTS] {
        &self.slots
    }

    /// Returns the direct-parent provenance slot at `index` (`0..4`), or `None` if out of range.
    #[inline(always)]
    #[must_use]
    pub const fn slot(self, index: usize) -> Option<ParentPinSlot> {
        if index < MAX_LAYER_PARENTS {
            Some(self.slots[index])
        } else {
            None
        }
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn runtime_id(self) -> Option<RuntimeId> {
        self.runtime_id
    }

    /// Returns `true` iff the owning `runtime_id` and graph `public_base_crc32` match `current`
    /// (used to reject foreign-runtime handles even during explicit cleanup after epoch drift).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn matches_graph(self, current: Self) -> bool {
        match (self.runtime_id, current.runtime_id) {
            (Some(a), Some(b)) => {
                a.0.get() == b.0.get() && self.public_base_crc32 == current.public_base_crc32
            }
            _ => false,
        }
    }

    /// Verifies this pin against an explicit owning `expected_runtime_id`, graph CRC, and public
    /// macro epoch in strict `O(1)` fail-closed priority order.
    #[must_use]
    pub(crate) fn verify_for_runtime(
        self,
        expected_runtime_id: Option<RuntimeId>,
        observed_crc32: u32,
        observed_macro_epoch: u32,
        observe_parent: impl FnMut(SpaceId) -> (u32, bool),
    ) -> ProvenanceStatus {
        let same_runtime = match (self.runtime_id, expected_runtime_id) {
            (Some(a), Some(b)) => a.0.get() == b.0.get(),
            _ => false,
        };
        if !same_runtime {
            return ProvenanceStatus::BaseDrift {
                expected_crc32: self.public_base_crc32,
                observed_crc32,
                expected_macro_epoch: self.public_macro_epoch,
                observed_macro_epoch,
            };
        }
        self.verify(observed_crc32, observed_macro_epoch, observe_parent)
    }

    /// Verifies this pin in strict `O(1)` fail-closed priority order:
    /// 1. Scrubbed sentinel (`runtime_id == None`) or foreign graph (`public_base_crc32 !=
    ///    observed_crc32`) -> [`ProvenanceStatus::BaseDrift`].
    /// 2. Any active `Protected` parent whose epoch drifted or is `fault_isolated` ->
    ///    [`ProvenanceStatus::ProtectedViolation`].
    /// 3. Any active `Frozen`/`Reserved` parent whose epoch drifted or is `fault_isolated` ->
    ///    [`ProvenanceStatus::Disabled`].
    /// 4. Public-plane macro epoch advance (`public_macro_epoch != observed_macro_epoch`) ->
    ///    [`ProvenanceStatus::BaseDrift`].
    /// 5. Otherwise -> [`ProvenanceStatus::Valid`].
    #[must_use]
    pub fn verify(
        self,
        observed_crc32: u32,
        observed_macro_epoch: u32,
        mut observe_parent: impl FnMut(SpaceId) -> (u32, bool),
    ) -> ProvenanceStatus {
        if self.runtime_id.is_none() || self.public_base_crc32 != observed_crc32 {
            return ProvenanceStatus::BaseDrift {
                expected_crc32: self.public_base_crc32,
                observed_crc32,
                expected_macro_epoch: self.public_macro_epoch,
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

        if self.public_macro_epoch != observed_macro_epoch {
            return ProvenanceStatus::BaseDrift {
                expected_crc32: self.public_base_crc32,
                observed_crc32,
                expected_macro_epoch: self.public_macro_epoch,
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
        let rid_a = RuntimeId::next();
        let rid_b = RuntimeId::next();
        assert!(rid_a != rid_b);

        let mut slots = [ParentPinSlot::inactive(); MAX_LAYER_PARENTS];
        slots[0] = ParentPinSlot::new(SpaceId(1), 5, ProvenanceAccessMode::Frozen);
        slots[1] = ParentPinSlot::new(SpaceId(2), 9, ProvenanceAccessMode::Protected);

        // Invalid mask > 0x0F rejected.
        assert!(ProvenancePin4::try_new(rid_a, 0xAA, 10, 0x10, slots).is_none());
        // Non-zero inactive slot 1 when active_mask = 0b01 rejected.
        assert!(ProvenancePin4::try_new(rid_a, 0xAA, 10, 0b01, slots).is_none());

        let pin = ProvenancePin4::try_new(rid_a, 0xAA, 10, 0b11, slots).expect("valid pin");
        assert_eq!(pin.public_base_crc32(), 0xAA);
        assert_eq!(pin.public_macro_epoch(), 10);
        assert_eq!(pin.active_mask(), 0b11);
        assert_eq!(pin.slot(0).expect("slot 0").space_id(), SpaceId(1));
        assert_eq!(pin.slot(0).expect("slot 0").pinned_epoch(), 5);
        assert_eq!(
            pin.slot(0).expect("slot 0").mode(),
            ProvenanceAccessMode::Frozen
        );
        assert!(pin.slot(4).is_none());

        // Debug must never expose runtime_id digits.
        let dbg = format!("{pin:?}");
        assert!(!dbg.contains("runtime_id"));

        // 0. Distinct RuntimeId with identical CRC and epoch fails closed => BaseDrift.
        assert_eq!(
            pin.verify_for_runtime(Some(rid_b), 0xAA, 10, |id| match id.0 {
                1 => (5, false),
                2 => (9, false),
                _ => (0, false),
            }),
            ProvenanceStatus::BaseDrift {
                expected_crc32: 0xAA,
                observed_crc32: 0xAA,
                expected_macro_epoch: 10,
                observed_macro_epoch: 10,
            }
        );

        // 1. Exact match => Valid.
        let status = pin.verify_for_runtime(Some(rid_a), 0xAA, 10, |id| match id.0 {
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
