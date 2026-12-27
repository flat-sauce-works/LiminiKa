// name: substrate/abstraction/kernel/src/topology.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Flat 16-port / 8-lane immutable spatial topology ([`SpaceTopology`]), port/lane descriptors,
//! and minimal [`ResidualPolicy`] (`0 alloc`, `0 float`, zero parent index).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use core::fmt;
use core::mem::{align_of, size_of};

use liminika_liminal::{
    MAX_POLICY_CLAUSES, MAX_PORTS, MAX_TAG_CLAUSES, POLICY_TAG_KNOWN_MASK, PolicyClause, PolicyTag,
    Q7_MAX, RESTRICT_KNOWN_MASK, RESTRICT_PINNED, TagClause,
};

use crate::invariants::{
    DECAY_SHIFT_MAX, KERNEL_MODE_RESIDUAL, KERNEL_MODE_STRICT, LANE_KNOWN_FLAGS, LANE_RESERVED_LEN,
    MAX_LANES, POD_SIZE_KERNEL_MODE, POD_SIZE_LANE_SPEC, POD_SIZE_PORT_SPEC,
    POD_SIZE_RESIDUAL_POLICY, POD_SIZE_SPACE_TOPOLOGY, POD_SIZE_TOPOLOGY_ERROR, PORT_ROLE_ANCHOR,
    PORT_ROLE_KNOWN_MASK, PORT_ROLE_RESIDUAL, PORT_ROLE_TEMPORAL, PORT_ROLE_TIMELESS,
    PORT_ROLE_TOPOLOGY_VIEW, TOPOLOGY_ERR_INVALID_CLAUSE, TOPOLOGY_ERR_INVALID_LANE_MASK,
    TOPOLOGY_ERR_LANE_COUNT, TOPOLOGY_ERR_PINNED_MISMATCH, TOPOLOGY_ERR_PORT_COUNT,
    TOPOLOGY_ERR_UNKNOWN_FLAGS, TOPOLOGY_FLAG_TIMELESS, TOPOLOGY_KNOWN_FLAGS,
};

/// Operating mode governing residual trace emission across turns.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum KernelMode {
    /// Strict isolation mode: residual energy trace decays silently without residual emission.
    #[default]
    Strict = KERNEL_MODE_STRICT,
    /// Continuous residual mode: consumptive residual energy may emit when above floor and budget allows.
    Residual = KERNEL_MODE_RESIDUAL,
}

/// Minimal 4-byte (`#[repr(C)]`, zero implicit padding) residual policy governing [`crate::trace::EnergyTrace`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResidualPolicy {
    /// Operating mode (`Strict` vs `Residual`).
    pub mode: KernelMode,
    /// Integer decay right-shift (`1..=7`; guaranteed `-1 LSB` step).
    pub decay_shift: u8,
    /// Minimum Q0.7 energy consumed on each residual emission (`1..=127`).
    pub emit_cost_q7: u8,
    /// Protected lower energy floor in Q0.7 (`0..=127`).
    pub floor_q7: u8,
}

impl ResidualPolicy {
    /// Constructs a validated [`ResidualPolicy`].
    #[inline(always)]
    #[must_use]
    pub const fn new(mode: KernelMode, decay_shift: u8, emit_cost_q7: u8, floor_q7: u8) -> Self {
        Self {
            mode,
            decay_shift,
            emit_cost_q7,
            floor_q7,
        }
    }

    /// Returns `true` when all parameters lie within exact structural integer bounds.
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        (self.decay_shift >= 1)
            & (self.decay_shift <= DECAY_SHIFT_MAX)
            & (self.emit_cost_q7 >= 1)
            & (self.emit_cost_q7 <= Q7_MAX)
            & (self.floor_q7 <= Q7_MAX)
    }
}

/// Validation error returned by [`SpaceTopology::validate`].
#[non_exhaustive]
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TopologyError {
    /// `port_count` exceeded `MAX_PORTS` or disagreed with `valid_port_mask`.
    InvalidPortCount = TOPOLOGY_ERR_PORT_COUNT,
    /// `lane_count` exceeded `MAX_LANES`.
    InvalidLaneCount = TOPOLOGY_ERR_LANE_COUNT,
    /// Unknown flag, role, reserved, or restriction bit was set.
    UnknownFlags = TOPOLOGY_ERR_UNKNOWN_FLAGS,
    /// A TCAM clause had pattern bits outside its `watch_mask`.
    InvalidClause = TOPOLOGY_ERR_INVALID_CLAUSE,
    /// A lane referenced ports outside `valid_port_mask` or `required_mask` outside `port_mask`.
    InvalidLaneMask = TOPOLOGY_ERR_INVALID_LANE_MASK,
    /// `pinned_port_mask` disagreed with port-level `RESTRICT_PINNED` declarations.
    PinnedMaskMismatch = TOPOLOGY_ERR_PINNED_MISMATCH,
}

impl fmt::Display for TopologyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match *self {
            Self::InvalidPortCount => {
                "topology port_count exceeded MAX_PORTS or mismatched valid_port_mask"
            }
            Self::InvalidLaneCount => "topology lane_count exceeded MAX_LANES",
            Self::UnknownFlags => {
                "topology carries unknown flag, role, restriction, or non-zero reserved bits"
            }
            Self::InvalidClause => "topology policy or tag TCAM clause is invalid",
            Self::InvalidLaneMask => {
                "topology lane mask references invalid ports or required_mask outside port_mask"
            }
            Self::PinnedMaskMismatch => {
                "topology pinned_port_mask disagreed with port RESTRICT_PINNED flags"
            }
        };
        f.write_str(msg)
    }
}

impl core::error::Error for TopologyError {}

/// Compact 4-byte (`#[repr(C)]`) immutable descriptor for one port in a 16-port flat topology.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PortSpec {
    /// Static 8-bit [`PolicyTag`] bitset attached to this port.
    pub policy_tag: PolicyTag,
    /// Static 4-bit `RESTRICT_*` confinement mask.
    pub restrict_mask: u8,
    /// Bitwise OR of `PORT_ROLE_*` structural roles.
    pub role_flags: u8,
    /// Explicit zero-initialized reserved byte.
    pub reserved: u8,
}

impl PortSpec {
    /// Returns an empty inert [`PortSpec`].
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            policy_tag: PolicyTag::NONE,
            restrict_mask: 0,
            role_flags: 0,
            reserved: 0,
        }
    }

    /// Constructs a [`PortSpec`] from explicit policy tags, restrictions, and roles.
    #[inline(always)]
    #[must_use]
    pub const fn new(policy_tag: PolicyTag, restrict_mask: u8, role_flags: u8) -> Self {
        Self {
            policy_tag,
            restrict_mask,
            role_flags,
            reserved: 0,
        }
    }

    /// Returns `true` when this port carries `RESTRICT_PINNED`.
    #[inline(always)]
    #[must_use]
    pub const fn is_pinned(self) -> bool {
        (self.restrict_mask & RESTRICT_PINNED) != 0
    }

    /// Returns `true` when this port acts as a grounded self-anchor.
    #[inline(always)]
    #[must_use]
    pub const fn is_anchor(self) -> bool {
        (self.role_flags & PORT_ROLE_ANCHOR) != 0
    }

    /// Returns `true` when this port carries externalized residual energy (`PORT_ROLE_RESIDUAL`).
    #[inline(always)]
    #[must_use]
    pub const fn is_residual(self) -> bool {
        (self.role_flags & PORT_ROLE_RESIDUAL) != 0
    }

    /// Returns `true` when this port represents temporal self-history (`PORT_ROLE_TEMPORAL`).
    #[inline(always)]
    #[must_use]
    pub const fn is_temporal(self) -> bool {
        (self.role_flags & PORT_ROLE_TEMPORAL) != 0
    }

    /// Returns `true` when this port represents a passive clockless abstract source
    /// (`PORT_ROLE_TIMELESS`).
    #[inline(always)]
    #[must_use]
    pub const fn is_timeless(self) -> bool {
        (self.role_flags & PORT_ROLE_TIMELESS) != 0
    }

    /// Returns `true` when this port delivers read-only topology-view telemetry
    /// (`PORT_ROLE_TOPOLOGY_VIEW`).
    #[inline(always)]
    #[must_use]
    pub const fn is_topology_view(self) -> bool {
        (self.role_flags & PORT_ROLE_TOPOLOGY_VIEW) != 0
    }
}

/// Compact 8-byte (`#[repr(C)]`) immutable descriptor for one candidate routing lane across 16 ports.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct LaneSpec {
    /// Candidate 16-port wiring mask proposed by this lane.
    pub port_mask: u16,
    /// Subset of `port_mask` strictly required for lane feasibility.
    pub required_mask: u16,
    /// Static priority bias in Q0.7 (`0..=127`).
    pub base_priority_q7: u8,
    /// Bitwise OR of `LANE_FLAG_*` flags.
    pub lane_flags: u8,
    /// Explicit zero-initialized reserved bytes.
    pub reserved: [u8; LANE_RESERVED_LEN],
}

impl LaneSpec {
    /// Returns an inert empty [`LaneSpec`].
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            port_mask: 0,
            required_mask: 0,
            base_priority_q7: 0,
            lane_flags: 0,
            reserved: [0; LANE_RESERVED_LEN],
        }
    }

    /// Constructs a [`LaneSpec`] with explicit port wiring, required subset, priority, and flags.
    #[inline(always)]
    #[must_use]
    pub const fn new(
        port_mask: u16,
        required_mask: u16,
        base_priority_q7: u8,
        lane_flags: u8,
    ) -> Self {
        Self {
            port_mask,
            required_mask,
            base_priority_q7,
            lane_flags,
            reserved: [0; LANE_RESERVED_LEN],
        }
    }
}

/// Flat 16-port / 8-lane immutable spatial topology descriptor (`0 alloc`, zero parent index).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpaceTopology {
    /// Bitmask of populated port indices (`bit i == 1` iff `i < port_count`).
    pub valid_port_mask: u16,
    /// Bitmask of host-pinned ports (`RESTRICT_PINNED`).
    pub pinned_port_mask: u16,
    /// Number of populated ports (`0..=16`).
    pub port_count: u8,
    /// Number of populated candidate routing lanes (`0..=8`).
    pub lane_count: u8,
    /// Bitwise OR of `TOPOLOGY_FLAG_*` flags.
    pub flags: u8,
    /// Explicit zero-initialized alignment byte.
    pub reserved: u8,
    /// Static descriptors for all 16 port slots.
    pub ports: [PortSpec; MAX_PORTS],
    /// Static descriptors for all 8 candidate routing lanes.
    pub lanes: [LaneSpec; MAX_LANES],
    /// Stage-1 member-mask TCAM policy clauses (`16`).
    pub policy_clauses: [PolicyClause; MAX_POLICY_CLAUSES],
    /// Stage-2 tag-union TCAM policy clauses (`8`).
    pub tag_clauses: [TagClause; MAX_TAG_CLAUSES],
}

impl SpaceTopology {
    /// Returns an empty topology with zero ports, zero lanes, and disabled clauses.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            valid_port_mask: 0,
            pinned_port_mask: 0,
            port_count: 0,
            lane_count: 0,
            flags: 0,
            reserved: 0,
            ports: [PortSpec::empty(); MAX_PORTS],
            lanes: [LaneSpec::empty(); MAX_LANES],
            policy_clauses: [PolicyClause::disabled(); MAX_POLICY_CLAUSES],
            tag_clauses: [TagClause::disabled(); MAX_TAG_CLAUSES],
        }
    }

    /// Returns `true` when this space operates as a clockless `Timeless` domain
    /// (`TOPOLOGY_FLAG_TIMELESS`).
    #[inline(always)]
    #[must_use]
    pub const fn is_timeless_space(&self) -> bool {
        (self.flags & TOPOLOGY_FLAG_TIMELESS) != 0
    }

    /// Computes `valid_port_mask` and `pinned_port_mask` deterministically from `ports[0..port_count]`.
    #[inline]
    pub const fn recompute_masks(&mut self) {
        let count = if (self.port_count as usize) > MAX_PORTS {
            MAX_PORTS
        } else {
            self.port_count as usize
        };
        let mut valid = 0u16;
        let mut pinned = 0u16;
        let mut i = 0usize;
        while i < count {
            let bit = 1u16 << i;
            valid |= bit;
            if self.ports[i].is_pinned() {
                pinned |= bit;
            }
            i += 1;
        }
        self.valid_port_mask = valid;
        self.pinned_port_mask = pinned;
    }

    /// Validates all structural, flag, mask, and TCAM clause invariants fail-closed.
    ///
    /// # Errors
    /// Returns [`TopologyError`] when any structural, flag, mask, or clause invariant fails.
    #[inline]
    pub const fn validate(&self) -> Result<(), TopologyError> {
        let p_cnt = self.port_count as usize;
        if p_cnt > MAX_PORTS {
            return Err(TopologyError::InvalidPortCount);
        }
        if (self.lane_count as usize) > MAX_LANES {
            return Err(TopologyError::InvalidLaneCount);
        }
        if (self.flags & !TOPOLOGY_KNOWN_FLAGS) != 0 || self.reserved != 0 {
            return Err(TopologyError::UnknownFlags);
        }

        let mut expected_valid = 0u16;
        let mut expected_pinned = 0u16;
        let mut i = 0usize;
        while i < p_cnt {
            let p = self.ports[i];
            if (p.policy_tag.raw() & !POLICY_TAG_KNOWN_MASK) != 0
                || (p.restrict_mask & !RESTRICT_KNOWN_MASK) != 0
                || (p.role_flags & !PORT_ROLE_KNOWN_MASK) != 0
                || p.reserved != 0
                || (p.is_temporal() && p.is_timeless())
            {
                return Err(TopologyError::UnknownFlags);
            }
            let bit = 1u16 << i;
            expected_valid |= bit;
            if p.is_pinned() {
                expected_pinned |= bit;
            }
            i += 1;
        }
        let mut dirty_ports = 0u8;
        while i < MAX_PORTS {
            let p = self.ports[i];
            dirty_ports |= p.policy_tag.raw() | p.restrict_mask | p.role_flags | p.reserved;
            i += 1;
        }
        if dirty_ports != 0 {
            return Err(TopologyError::UnknownFlags);
        }
        if self.valid_port_mask != expected_valid {
            return Err(TopologyError::InvalidPortCount);
        }
        if self.pinned_port_mask != expected_pinned {
            return Err(TopologyError::PinnedMaskMismatch);
        }

        let mut l = 0usize;
        while l < (self.lane_count as usize) {
            let lane = self.lanes[l];
            if (lane.lane_flags & !LANE_KNOWN_FLAGS) != 0
                || lane.base_priority_q7 > Q7_MAX
                || lane.reserved[0] != 0
                || lane.reserved[1] != 0
            {
                return Err(TopologyError::UnknownFlags);
            }
            if (lane.port_mask & !self.valid_port_mask) != 0
                || (lane.required_mask & !lane.port_mask) != 0
            {
                return Err(TopologyError::InvalidLaneMask);
            }
            l += 1;
        }
        let mut dirty_lanes = 0u16;
        while l < MAX_LANES {
            let lane = self.lanes[l];
            dirty_lanes |= lane.port_mask
                | lane.required_mask
                | ((lane.base_priority_q7 | lane.lane_flags | lane.reserved[0] | lane.reserved[1])
                    as u16);
            l += 1;
        }
        if dirty_lanes != 0 {
            return Err(TopologyError::UnknownFlags);
        }

        let mut c = 0usize;
        while c < MAX_POLICY_CLAUSES {
            let clause = self.policy_clauses[c];
            if !clause.is_valid() || (clause.watch_mask & !self.valid_port_mask) != 0 {
                return Err(TopologyError::InvalidClause);
            }
            c += 1;
        }
        let mut t = 0usize;
        while t < MAX_TAG_CLAUSES {
            if !self.tag_clauses[t].is_valid() {
                return Err(TopologyError::InvalidClause);
            }
            t += 1;
        }
        Ok(())
    }
}

/// Owned type-level proof that a [`SpaceTopology`] passed [`SpaceTopology::validate`].
///
/// Immutable after construction so long-lived hosts (`TopologyGraph` / `Runtime`) can
/// validate each topology once at load time and call [`crate::step_kernel_validated`] without
/// repeating per-step validation.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValidatedTopology(SpaceTopology);

/// Zero-copy borrowed type-level proof that a `&'a SpaceTopology` passed
/// [`SpaceTopology::validate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValidatedTopologyRef<'a>(&'a SpaceTopology);

impl ValidatedTopology {
    /// Validates `topology` fail-closed and wraps it in a [`ValidatedTopology`] proof handle.
    ///
    /// # Errors
    /// Returns [`TopologyError`] when `topology` fails [`SpaceTopology::validate`].
    #[inline]
    pub const fn try_new(topology: SpaceTopology) -> Result<Self, TopologyError> {
        match topology.validate() {
            Ok(()) => Ok(Self(topology)),
            Err(err) => Err(err),
        }
    }

    /// Borrows this owned proof as a zero-copy [`ValidatedTopologyRef`].
    #[inline(always)]
    #[must_use]
    pub const fn as_ref(&self) -> ValidatedTopologyRef<'_> {
        ValidatedTopologyRef(&self.0)
    }

    /// Borrows the underlying validated [`SpaceTopology`].
    #[inline(always)]
    #[must_use]
    pub const fn inner(&self) -> &SpaceTopology {
        &self.0
    }

    /// Consumes the proof wrapper and returns the inner [`SpaceTopology`].
    #[inline(always)]
    #[must_use]
    pub const fn into_inner(self) -> SpaceTopology {
        self.0
    }
}

impl<'a> ValidatedTopologyRef<'a> {
    /// Validates a borrowed [`SpaceTopology`] fail-closed and returns a zero-copy proof handle.
    ///
    /// # Errors
    /// Returns [`TopologyError`] when `topology` fails [`SpaceTopology::validate`].
    #[inline]
    pub const fn try_from_ref(topology: &'a SpaceTopology) -> Result<Self, TopologyError> {
        match topology.validate() {
            Ok(()) => Ok(Self(topology)),
            Err(err) => Err(err),
        }
    }

    /// Borrows the underlying validated [`SpaceTopology`].
    #[inline(always)]
    #[must_use]
    pub const fn inner(self) -> &'a SpaceTopology {
        self.0
    }
}

const _: () = {
    assert!(size_of::<KernelMode>() == POD_SIZE_KERNEL_MODE);
    assert!(align_of::<KernelMode>() == POD_SIZE_KERNEL_MODE);
    assert!(size_of::<TopologyError>() == POD_SIZE_TOPOLOGY_ERROR);
    assert!(align_of::<TopologyError>() == POD_SIZE_TOPOLOGY_ERROR);
    assert!(size_of::<PortSpec>() == POD_SIZE_PORT_SPEC);
    assert!(size_of::<LaneSpec>() == POD_SIZE_LANE_SPEC);
    assert!(size_of::<ResidualPolicy>() == POD_SIZE_RESIDUAL_POLICY);
    assert!(size_of::<SpaceTopology>() == POD_SIZE_SPACE_TOPOLOGY);
    assert!(size_of::<ValidatedTopology>() == POD_SIZE_SPACE_TOPOLOGY);
};

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_liminal::POLICY_TAG_PINNED_GUARD;

    #[test]
    fn topology_validation_enforces_masks_and_clauses() {
        let mut topo = SpaceTopology::empty();
        topo.port_count = 2;
        topo.ports[0] = PortSpec::new(
            PolicyTag::new(POLICY_TAG_PINNED_GUARD),
            RESTRICT_PINNED,
            PORT_ROLE_ANCHOR,
        );
        topo.ports[1] = PortSpec::empty();
        topo.recompute_masks();
        topo.lane_count = 1;
        topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, 0);
        assert!(topo.validate().is_ok());

        topo.lanes[0].port_mask = 0b100;
        assert_eq!(topo.validate(), Err(TopologyError::InvalidLaneMask));
    }

    #[test]
    fn topology_and_port_spec_layout_offsets_match_abi() {
        use core::mem::offset_of;
        assert_eq!(offset_of!(PortSpec, policy_tag), 0);
        assert_eq!(offset_of!(PortSpec, restrict_mask), 1);
        assert_eq!(offset_of!(PortSpec, role_flags), 2);
        assert_eq!(offset_of!(PortSpec, reserved), 3);
        assert_eq!(offset_of!(SpaceTopology, valid_port_mask), 0);
        assert_eq!(offset_of!(SpaceTopology, ports), 8);
        assert_eq!(offset_of!(SpaceTopology, lanes), 72);
        assert_eq!(offset_of!(SpaceTopology, policy_clauses), 136);
        assert_eq!(offset_of!(SpaceTopology, tag_clauses), 200);
    }

    #[test]
    fn validated_topology_all_six_errors_and_all_reserved_bytes_fail_closed() {
        let mut base = SpaceTopology::empty();
        base.port_count = 2;
        base.ports[0] = PortSpec::new(
            PolicyTag::new(POLICY_TAG_PINNED_GUARD),
            RESTRICT_PINNED,
            PORT_ROLE_ANCHOR,
        );
        base.ports[1] = PortSpec::empty();
        base.recompute_masks();
        base.lane_count = 1;
        base.lanes[0] = LaneSpec::new(0b11, 0b01, 64, 0);

        let vt = ValidatedTopology::try_new(base).expect("valid topology");
        assert_eq!(*vt.inner(), base);
        assert_eq!(*vt.as_ref().inner(), base);
        assert_eq!(vt.into_inner(), base);
        let vref = ValidatedTopologyRef::try_from_ref(&base).expect("valid topology ref");
        assert_eq!(*vref.inner(), base);

        // 1. InvalidPortCount (overflow count and valid_port_mask mismatch)
        let mut bad_pc = base;
        bad_pc.port_count = (MAX_PORTS as u8) + 1;
        assert_eq!(
            ValidatedTopology::try_new(bad_pc),
            Err(TopologyError::InvalidPortCount)
        );
        let mut bad_mask = base;
        bad_mask.valid_port_mask = 0b111;
        assert_eq!(
            ValidatedTopology::try_new(bad_mask),
            Err(TopologyError::InvalidPortCount)
        );
        // 2. InvalidLaneCount
        let mut bad_lc = base;
        bad_lc.lane_count = (MAX_LANES as u8) + 1;
        assert_eq!(
            ValidatedTopology::try_new(bad_lc),
            Err(TopologyError::InvalidLaneCount)
        );
        // 3. UnknownFlags (SpaceTopology::reserved, active & tail PortSpec/LaneSpec reserved)
        let mut bad_top_res = base;
        bad_top_res.reserved = 1;
        assert_eq!(
            ValidatedTopologyRef::try_from_ref(&bad_top_res),
            Err(TopologyError::UnknownFlags)
        );
        for port_idx in [0usize, 1, MAX_PORTS - 1] {
            let mut bad_port_res = base;
            bad_port_res.ports[port_idx].reserved = 1;
            assert_eq!(
                ValidatedTopology::try_new(bad_port_res),
                Err(TopologyError::UnknownFlags)
            );
        }
        for lane_idx in [0usize, MAX_LANES - 1] {
            for byte_idx in 0..LANE_RESERVED_LEN {
                let mut bad_lane_res = base;
                bad_lane_res.lanes[lane_idx].reserved[byte_idx] = 1;
                assert_eq!(
                    ValidatedTopology::try_new(bad_lane_res),
                    Err(TopologyError::UnknownFlags)
                );
            }
        }
        // 4. InvalidClause
        let mut bad_clause = base;
        bad_clause.policy_clauses[0] = PolicyClause {
            watch_mask: 0,
            bad_pattern: 1,
        };
        assert_eq!(
            ValidatedTopology::try_new(bad_clause),
            Err(TopologyError::InvalidClause)
        );
        // 5. InvalidLaneMask
        let mut bad_lane = base;
        bad_lane.lanes[0].required_mask = 0b100;
        assert_eq!(
            ValidatedTopology::try_new(bad_lane),
            Err(TopologyError::InvalidLaneMask)
        );
        // 6. PinnedMaskMismatch
        let mut bad_pin = base;
        bad_pin.pinned_port_mask = 0;
        assert_eq!(
            ValidatedTopology::try_new(bad_pin),
            Err(TopologyError::PinnedMaskMismatch)
        );
    }
}
