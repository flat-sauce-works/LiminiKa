// name: substrate/interpretation/codec/src/trace_shadow_codec.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `R1` lossless width-4 public shadow ingress wire codec (`SECTION_TRACE_SHADOW_INGRESS =
//! 0x0403`, `0 unsafe`, `0 float`, `0 std::fs`, `0` external deps, WASM-compatible).
//!
//! Pairs each [`IngressEventKind::PublicShadow`] header in `0x0402` with a naturally 8-byte-aligned
//! `1,216 B` [`ShadowIngressSkeletonEntry`] in `0x0403` by strict 1:1 monotonic `step_index`
//! bijection, guaranteeing zero loss of public candidate inputs and zero desynchronization across
//! ring wrap-around or `ddmin` subset shrinking.

use core::mem::{align_of, offset_of, size_of};

use liminika_kernel::KernelInput;
use liminika_liminal::{
    AgeEpochs, LACUNA_CODE_UNDEFINED, MAX_LANES, MAX_PORTS, POLICY_TAG_KNOWN_MASK,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, PORT_OBS_FLAG_FAULT, PORT_OBS_KNOWN_FLAGS,
    PortObservation, Q7_MAX, Q7_UNIT, Q15_UNIT, RESTRICT_KNOWN_MASK, SHADOW_MAX_BRANCHES,
    ScopeFrame, ScopeMasks, restrict_blocks_egress,
};

use crate::RUNTIME_BOUND_AXES;
use crate::trace_codec::{
    IngressEventKind, IngressSkeletonEntry, Level1TraceBundle, TraceCodecError,
};

/// Layer-local `Trace` section ID `0x0403`: packed `K * 1,216 B` [`ShadowIngressSkeletonEntry`]
/// array carrying lossless public inputs for width-4 `step_shadow_public` replay (omitted when
/// `K == 0` for byte-identical compatibility with `0x0400..=0x0402` containers).
pub const SECTION_TRACE_SHADOW_INGRESS: u16 = 0x0403;

/// Exact wire byte size of [`ShadowBranchSkeleton`] (`296 B`, naturally 8-byte aligned).
pub const SHADOW_BRANCH_SKELETON_BYTES: usize = 296;

/// Exact wire byte size of [`ShadowIngressSkeletonEntry`] (`1,216 B`, 64 B multiple, `align(8)`).
pub const SHADOW_INGRESS_SKELETON_ENTRY_BYTES: usize = 1_216;

/// `ShadowBranchSkeleton::branch_flags` bit `0`: candidate branch is masked (`Unobserved`).
pub const SHADOW_BRANCH_SKELETON_FLAG_MASKED: u8 = 1 << 0;

const PORT_OBS_WIRE_BYTES: usize = 16;

/// Naturally 8-byte-aligned `296 B` lossless public wire representation of one candidate branch
/// supplied to `Runtime::step_shadow_public` (`Copy`, zero implicit padding, zero confidential
/// tags/restrictions permitted).
#[repr(C, align(8))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShadowBranchSkeleton {
    /// Target public space identifier (`@0..4`).
    pub focus_id: u32,
    /// Query 4x8-bit locality signature (`@4..8`).
    pub query_sig: u32,
    /// Pure integer evaluation cost forwarded to `Lv.0` `ShadowBranch::cost` (`@8..12`).
    pub cost: u32,
    /// Pathless opaque branch tag forwarded to `Lv.0` `ShadowBranch::branch_tag` (`@12..16`).
    pub branch_tag: u32,
    /// `ScopeFrame::focal_mask` (`@16..18`).
    pub focal_mask: u16,
    /// `ScopeFrame::read_mask` (`@18..20`).
    pub read_mask: u16,
    /// `ScopeFrame::write_mask` (`@20..22`).
    pub write_mask: u16,
    /// `KernelInput::load_sample_q15` (`0..=32768`, `@22..24`).
    pub load_sample_q15: u16,
    /// `KernelInput::lane_scores_q7` (`0..=127` per lane, `@24..32`).
    pub lane_scores_q7: [u8; MAX_LANES],
    /// Candidate flags (`0` or `SHADOW_BRANCH_SKELETON_FLAG_MASKED`, `@32`).
    pub branch_flags: u8,
    /// `KernelInput::external_fault` (`0` = false, `1` = true, `@33`).
    pub external_fault: u8,
    /// Explicit zero-enforced forward-extension reserve (`[0; 6]`, `@34..40`).
    pub reserved: [u8; 6],
    /// Exact per-port `16 B` observations (`16 * 16 B = 256 B`, `@40..296`).
    pub observations: [PortObservation; MAX_PORTS],
}

const _: () = {
    assert!(size_of::<ShadowBranchSkeleton>() == SHADOW_BRANCH_SKELETON_BYTES);
    assert!(align_of::<ShadowBranchSkeleton>() == 8);
    assert!(offset_of!(ShadowBranchSkeleton, focus_id) == 0);
    assert!(offset_of!(ShadowBranchSkeleton, query_sig) == 4);
    assert!(offset_of!(ShadowBranchSkeleton, cost) == 8);
    assert!(offset_of!(ShadowBranchSkeleton, branch_tag) == 12);
    assert!(offset_of!(ShadowBranchSkeleton, focal_mask) == 16);
    assert!(offset_of!(ShadowBranchSkeleton, read_mask) == 18);
    assert!(offset_of!(ShadowBranchSkeleton, write_mask) == 20);
    assert!(offset_of!(ShadowBranchSkeleton, load_sample_q15) == 22);
    assert!(offset_of!(ShadowBranchSkeleton, lane_scores_q7) == 24);
    assert!(offset_of!(ShadowBranchSkeleton, branch_flags) == 32);
    assert!(offset_of!(ShadowBranchSkeleton, external_fault) == 33);
    assert!(offset_of!(ShadowBranchSkeleton, reserved) == 34);
    assert!(offset_of!(ShadowBranchSkeleton, observations) == 40);
};

#[inline(always)]
const fn is_public_port_observation(obs: PortObservation) -> bool {
    obs.is_wire_valid()
        && (obs.policy_tag & (POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY)) == 0
        && !restrict_blocks_egress(obs.restrict_mask)
}

/// Canonicalizes a public [`PortObservation`] onto wire-valid bounds while strictly preserving
/// every live [`PortObservation::is_fault`] trigger and `lacuna().observed()` semantics.
///
/// Wire-valid observations are returned verbatim. Wire-invalid observations (which always satisfy
/// [`PortObservation::is_fault`]) are promoted to wire-valid fault observations by latching
/// [`PORT_OBS_FLAG_FAULT`] while clamping out-of-range fixed-point members and masking unknown bits.
#[inline(always)]
#[must_use]
pub const fn canonicalize_public_observation(obs: PortObservation) -> PortObservation {
    if obs.is_wire_valid() {
        return obs;
    }
    let lacuna = if obs.lacuna_code > LACUNA_CODE_UNDEFINED {
        LACUNA_CODE_UNDEFINED
    } else {
        obs.lacuna_code
    };
    let pressure = if obs.pressure_q15 > Q15_UNIT {
        Q15_UNIT
    } else {
        obs.pressure_q15
    };
    let conflict = if obs.conflict_q7 > Q7_MAX {
        Q7_MAX
    } else {
        obs.conflict_q7
    };
    let deficit = if obs.deficit_q7 > Q7_UNIT {
        Q7_UNIT
    } else {
        obs.deficit_q7
    };
    let confidence = if obs.confidence_q7 > Q7_UNIT {
        Q7_UNIT
    } else {
        obs.confidence_q7
    };
    PortObservation {
        locality_sig: obs.locality_sig,
        pressure_q15: pressure,
        reserved: 0,
        lacuna_code: lacuna,
        policy_tag: obs.policy_tag & POLICY_TAG_KNOWN_MASK,
        restrict_mask: obs.restrict_mask & RESTRICT_KNOWN_MASK,
        conflict_q7: conflict,
        deficit_q7: deficit,
        confidence_q7: confidence,
        obs_flags: (obs.obs_flags & PORT_OBS_KNOWN_FLAGS) | PORT_OBS_FLAG_FAULT,
        age_epochs: obs.age_epochs,
    }
}

fn write_port_obs(out: &mut [u8], obs: &PortObservation) {
    out[0..4].copy_from_slice(&obs.locality_sig.to_le_bytes());
    out[4..6].copy_from_slice(&obs.pressure_q15.to_le_bytes());
    out[6..8].copy_from_slice(&obs.reserved.to_le_bytes());
    out[8] = obs.lacuna_code;
    out[9] = obs.policy_tag;
    out[10] = obs.restrict_mask;
    out[11] = obs.conflict_q7;
    out[12] = obs.deficit_q7;
    out[13] = obs.confidence_q7;
    out[14] = obs.obs_flags;
    out[15] = obs.age_epochs.raw();
}

fn read_port_obs(raw: &[u8]) -> PortObservation {
    PortObservation {
        locality_sig: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
        pressure_q15: u16::from_le_bytes([raw[4], raw[5]]),
        reserved: u16::from_le_bytes([raw[6], raw[7]]),
        lacuna_code: raw[8],
        policy_tag: raw[9],
        restrict_mask: raw[10],
        conflict_q7: raw[11],
        deficit_q7: raw[12],
        confidence_q7: raw[13],
        obs_flags: raw[14],
        age_epochs: AgeEpochs::new(raw[15]),
    }
}

impl ShadowBranchSkeleton {
    /// Returns an all-zero inactive branch slot (mandatory for every unset bit in `active_mask`).
    #[inline(always)]
    #[must_use]
    pub const fn inactive() -> Self {
        Self {
            focus_id: 0,
            query_sig: 0,
            cost: 0,
            branch_tag: 0,
            focal_mask: 0,
            read_mask: 0,
            write_mask: 0,
            load_sample_q15: 0,
            lane_scores_q7: [0u8; MAX_LANES],
            branch_flags: 0,
            external_fault: 0,
            reserved: [0u8; 6],
            observations: [PortObservation::unobserved(); MAX_PORTS],
        }
    }

    /// Captures one active public candidate branch from its live `Lv.1` [`KernelInput`], zeroing
    /// inactive port slots so unreferenced ports never enter the public Level-1 container.
    #[must_use]
    pub fn from_public_branch_input(
        focus_id: u32,
        query_sig: u32,
        cost: u32,
        branch_tag: u32,
        masked: bool,
        input: &KernelInput,
    ) -> Self {
        let mut lane_scores_q7 = [0u8; MAX_LANES];
        let mut lane = 0usize;
        while lane < MAX_LANES {
            lane_scores_q7[lane] = input.lane_scores_q7[lane].min(Q7_MAX);
            lane += 1;
        }
        let mut observations = [PortObservation::unobserved(); MAX_PORTS];
        let active_ports = input.scope.active_mask();
        let mut p = 0usize;
        while p < MAX_PORTS {
            if ((active_ports >> p) & 1) != 0 {
                observations[p] = canonicalize_public_observation(input.observations[p]);
            }
            p += 1;
        }
        Self {
            focus_id,
            query_sig,
            cost,
            branch_tag,
            focal_mask: input.scope.focal_mask,
            read_mask: input.scope.read_mask,
            write_mask: input.scope.write_mask,
            load_sample_q15: input.load_sample_q15.min(Q15_UNIT),
            lane_scores_q7,
            branch_flags: if masked {
                SHADOW_BRANCH_SKELETON_FLAG_MASKED
            } else {
                0
            },
            external_fault: u8::from(input.external_fault || input.scope.reserved != 0),
            reserved: [0u8; 6],
            observations,
        }
    }

    /// Returns `true` when this branch slot carries [`SHADOW_BRANCH_SKELETON_FLAG_MASKED`].
    #[inline(always)]
    #[must_use]
    pub const fn is_masked(&self) -> bool {
        (self.branch_flags & SHADOW_BRANCH_SKELETON_FLAG_MASKED) != 0
    }

    /// Reconstructs the exact `Lv.1` [`KernelInput`] carried by this branch skeleton.
    #[must_use]
    pub const fn to_kernel_input(&self) -> KernelInput {
        KernelInput {
            scope: ScopeFrame::from_masks(ScopeMasks {
                focal: self.focal_mask,
                read: self.read_mask,
                write: self.write_mask,
            }),
            observations: self.observations,
            load_sample_q15: self.load_sample_q15,
            external_fault: self.external_fault != 0,
            lane_scores_q7: self.lane_scores_q7,
        }
    }

    /// Validates all wire bounds, reserved zeros, and strict public-only cleanliness fail-closed.
    ///
    /// # Errors
    /// Returns [`TraceCodecError::MalformedRecord`] if any flag, fixed-point value, reserved byte,
    /// or confidential/local-only/egress-blocking observation violates Level-1 public invariants.
    pub const fn validate(&self) -> Result<(), TraceCodecError> {
        if (self.branch_flags & !SHADOW_BRANCH_SKELETON_FLAG_MASKED) != 0
            || self.external_fault > 1
            || self.load_sample_q15 > Q15_UNIT
            || self.reserved[0] != 0
            || self.reserved[1] != 0
            || self.reserved[2] != 0
            || self.reserved[3] != 0
            || self.reserved[4] != 0
            || self.reserved[5] != 0
        {
            return Err(TraceCodecError::MalformedRecord);
        }
        let mut lane = 0usize;
        while lane < MAX_LANES {
            if self.lane_scores_q7[lane] > Q7_MAX {
                return Err(TraceCodecError::MalformedRecord);
            }
            lane += 1;
        }
        let mut p = 0usize;
        while p < MAX_PORTS {
            if !is_public_port_observation(self.observations[p]) {
                return Err(TraceCodecError::MalformedRecord);
            }
            p += 1;
        }
        Ok(())
    }

    /// Serializes this branch skeleton into canonical `296 B` little-endian bytes.
    fn write_le_bytes(&self, out: &mut [u8]) {
        out[0..4].copy_from_slice(&self.focus_id.to_le_bytes());
        out[4..8].copy_from_slice(&self.query_sig.to_le_bytes());
        out[8..12].copy_from_slice(&self.cost.to_le_bytes());
        out[12..16].copy_from_slice(&self.branch_tag.to_le_bytes());
        out[16..18].copy_from_slice(&self.focal_mask.to_le_bytes());
        out[18..20].copy_from_slice(&self.read_mask.to_le_bytes());
        out[20..22].copy_from_slice(&self.write_mask.to_le_bytes());
        out[22..24].copy_from_slice(&self.load_sample_q15.to_le_bytes());
        out[24..32].copy_from_slice(&self.lane_scores_q7);
        out[32] = self.branch_flags;
        out[33] = self.external_fault;
        out[34..40].copy_from_slice(&self.reserved);
        for (p, obs) in self.observations.iter().enumerate() {
            let off = 40 + p * PORT_OBS_WIRE_BYTES;
            write_port_obs(&mut out[off..off + PORT_OBS_WIRE_BYTES], obs);
        }
    }

    fn read_le_bytes(raw: &[u8]) -> Self {
        let mut lane_scores_q7 = [0u8; MAX_LANES];
        lane_scores_q7.copy_from_slice(&raw[24..32]);
        let mut reserved = [0u8; 6];
        reserved.copy_from_slice(&raw[34..40]);
        let mut observations = [PortObservation::unobserved(); MAX_PORTS];
        for (p, dst) in observations.iter_mut().enumerate() {
            let off = 40 + p * PORT_OBS_WIRE_BYTES;
            *dst = read_port_obs(&raw[off..off + PORT_OBS_WIRE_BYTES]);
        }
        Self {
            focus_id: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            query_sig: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            cost: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
            branch_tag: u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
            focal_mask: u16::from_le_bytes([raw[16], raw[17]]),
            read_mask: u16::from_le_bytes([raw[18], raw[19]]),
            write_mask: u16::from_le_bytes([raw[20], raw[21]]),
            load_sample_q15: u16::from_le_bytes([raw[22], raw[23]]),
            lane_scores_q7,
            branch_flags: raw[32],
            external_fault: raw[33],
            reserved,
            observations,
        }
    }
}

/// Naturally 8-byte-aligned `1,216 B` Level-1 width-4 public shadow ingress entry carried inside
/// `SECTION_TRACE_SHADOW_INGRESS` (`0x0403`).
///
/// Linked 1:1 to its companion [`IngressSkeletonEntry`] (`event_kind == PublicShadow`) in `0x0402`
/// by exact `(step_index, now_unix_sec, hop_budget)` parity so neither ring wrap-around nor
/// `ddmin` subset shrinking can ever misassociate branches.
#[repr(C, align(8))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShadowIngressSkeletonEntry {
    /// Monotonic public ingress sequence index matching `0x0402` (`@0..8`).
    pub step_index: u64,
    /// Deterministic wall-clock timestamp in UNIX seconds matching `0x0402` (`@8..16`).
    pub now_unix_sec: u64,
    /// Exact count of active candidate branches (`1..=4`, must equal `active_mask.count_ones()`,
    /// `@16`).
    pub branch_count: u8,
    /// 4-bit active branch bitmask (`0x01..=0x0F`, `@17`).
    pub active_mask: u8,
    /// 4-bit required guard branch bitmask (must be a subset of `active_mask`, `@18`).
    pub required_mask: u8,
    /// Initial recursive hop budget (`0..=16`, matching `0x0402`, `@19`).
    pub hop_budget: u8,
    /// Physical telemetry Q0.15 load samples observed at turn entry (`0..=32768`, `@20..24`).
    pub telemetry_loads_q15: [u16; RUNTIME_BOUND_AXES],
    /// 2-bit physical telemetry fault latch mask (`0x00..=0x03`, `@24`).
    pub telemetry_fault_mask: u8,
    /// Reserved flags byte (`0`, `@25`).
    pub flags: u8,
    /// Explicit zero-enforced forward-extension reserve (`[0; 6]`, `@26..32`).
    pub reserved: [u8; 6],
    /// Up to 4 public candidate branches; unset `active_mask` slots must equal
    /// [`ShadowBranchSkeleton::inactive`] (`@32..1216`).
    pub branches: [ShadowBranchSkeleton; SHADOW_MAX_BRANCHES],
}

const _: () = {
    assert!(size_of::<ShadowIngressSkeletonEntry>() == SHADOW_INGRESS_SKELETON_ENTRY_BYTES);
    assert!(align_of::<ShadowIngressSkeletonEntry>() == 8);
    assert!(offset_of!(ShadowIngressSkeletonEntry, step_index) == 0);
    assert!(offset_of!(ShadowIngressSkeletonEntry, now_unix_sec) == 8);
    assert!(offset_of!(ShadowIngressSkeletonEntry, branch_count) == 16);
    assert!(offset_of!(ShadowIngressSkeletonEntry, active_mask) == 17);
    assert!(offset_of!(ShadowIngressSkeletonEntry, required_mask) == 18);
    assert!(offset_of!(ShadowIngressSkeletonEntry, hop_budget) == 19);
    assert!(offset_of!(ShadowIngressSkeletonEntry, telemetry_loads_q15) == 20);
    assert!(offset_of!(ShadowIngressSkeletonEntry, telemetry_fault_mask) == 24);
    assert!(offset_of!(ShadowIngressSkeletonEntry, flags) == 25);
    assert!(offset_of!(ShadowIngressSkeletonEntry, reserved) == 26);
    assert!(offset_of!(ShadowIngressSkeletonEntry, branches) == 32);
};

impl ShadowIngressSkeletonEntry {
    /// Returns a canonical zero-baseline placeholder suitable for fixed-capacity ring
    /// pre-allocation (`branch_count = 0`, never valid on the wire until populated).
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            step_index: 0,
            now_unix_sec: 0,
            branch_count: 0,
            active_mask: 0,
            required_mask: 0,
            hop_budget: 1,
            telemetry_loads_q15: [0; RUNTIME_BOUND_AXES],
            telemetry_fault_mask: 0,
            flags: 0,
            reserved: [0u8; 6],
            branches: [ShadowBranchSkeleton::inactive(); SHADOW_MAX_BRANCHES],
        }
    }

    /// Validates all header bounds, `branch_count` / `active_mask` / `required_mask` consistency,
    /// inactive-slot all-zero enforcement, and public cleanliness of every active branch.
    ///
    /// # Errors
    /// Returns [`TraceCodecError::MalformedRecord`] if any invariant is violated.
    pub fn validate(&self) -> Result<(), TraceCodecError> {
        if self.branch_count == 0
            || usize::from(self.branch_count) > SHADOW_MAX_BRANCHES
            || self.active_mask == 0
            || (self.active_mask & !0x0F) != 0
            || self.active_mask.count_ones() as u8 != self.branch_count
            || (self.required_mask & !self.active_mask) != 0
            || self.hop_budget > 16
            || self.telemetry_loads_q15[0] > Q15_UNIT
            || self.telemetry_loads_q15[1] > Q15_UNIT
            || (self.telemetry_fault_mask & !0x03) != 0
            || self.flags != 0
            || self.reserved != [0u8; 6]
        {
            return Err(TraceCodecError::MalformedRecord);
        }
        let inactive = ShadowBranchSkeleton::inactive();
        for i in 0..SHADOW_MAX_BRANCHES {
            if ((self.active_mask >> i) & 1) == 0 {
                if self.branches[i] != inactive {
                    return Err(TraceCodecError::MalformedRecord);
                }
            } else {
                self.branches[i].validate()?;
            }
        }
        Ok(())
    }

    /// Serializes this validated entry into canonical `1,216 B` little-endian bytes.
    ///
    /// # Errors
    /// Returns [`TraceCodecError::MalformedRecord`] when validation fails.
    pub fn to_le_bytes(
        &self,
    ) -> Result<[u8; SHADOW_INGRESS_SKELETON_ENTRY_BYTES], TraceCodecError> {
        self.validate()?;
        let mut out = [0u8; SHADOW_INGRESS_SKELETON_ENTRY_BYTES];
        out[0..8].copy_from_slice(&self.step_index.to_le_bytes());
        out[8..16].copy_from_slice(&self.now_unix_sec.to_le_bytes());
        out[16] = self.branch_count;
        out[17] = self.active_mask;
        out[18] = self.required_mask;
        out[19] = self.hop_budget;
        out[20..22].copy_from_slice(&self.telemetry_loads_q15[0].to_le_bytes());
        out[22..24].copy_from_slice(&self.telemetry_loads_q15[1].to_le_bytes());
        out[24] = self.telemetry_fault_mask;
        out[25] = self.flags;
        out[26..32].copy_from_slice(&self.reserved);
        for (i, branch) in self.branches.iter().enumerate() {
            let off = 32 + i * SHADOW_BRANCH_SKELETON_BYTES;
            branch.write_le_bytes(&mut out[off..off + SHADOW_BRANCH_SKELETON_BYTES]);
        }
        Ok(out)
    }

    /// Parses and fail-closed validates `1,216 B` little-endian bytes.
    ///
    /// # Errors
    /// Returns [`TraceCodecError::MalformedRecord`] on length mismatch or invariant violation.
    pub fn from_le_bytes(raw: &[u8]) -> Result<Self, TraceCodecError> {
        if raw.len() != SHADOW_INGRESS_SKELETON_ENTRY_BYTES {
            return Err(TraceCodecError::MalformedRecord);
        }
        let mut reserved = [0u8; 6];
        reserved.copy_from_slice(&raw[26..32]);
        let mut branches = [ShadowBranchSkeleton::inactive(); SHADOW_MAX_BRANCHES];
        for (i, dst) in branches.iter_mut().enumerate() {
            let off = 32 + i * SHADOW_BRANCH_SKELETON_BYTES;
            *dst =
                ShadowBranchSkeleton::read_le_bytes(&raw[off..off + SHADOW_BRANCH_SKELETON_BYTES]);
        }
        let entry = Self {
            step_index: u64::from_le_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ]),
            now_unix_sec: u64::from_le_bytes([
                raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            ]),
            branch_count: raw[16],
            active_mask: raw[17],
            required_mask: raw[18],
            hop_budget: raw[19],
            telemetry_loads_q15: [
                u16::from_le_bytes([raw[20], raw[21]]),
                u16::from_le_bytes([raw[22], raw[23]]),
            ],
            telemetry_fault_mask: raw[24],
            flags: raw[25],
            reserved,
            branches,
        };
        entry.validate()?;
        Ok(entry)
    }
}

/// Complete public Level-1 trace bundle pairing the base `0x0400..=0x0402` [`Level1TraceBundle`]
/// with its optional `0x0403` width-4 public shadow ingress entries and zero-backward-compatible
/// `TraceHeader` metadata (`@36..40` `decay_unit_sec`, `@40` `header_flags`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Level1ShadowTraceBundle {
    /// Base Level-1 trace bundle (`0x0400` header, `0x0401` records, `0x0402` ingress).
    pub base: Level1TraceBundle,
    /// Ordered `0x0403` width-4 public shadow ingress entries in strict 1:1 `step_index`
    /// correspondence with `IngressEventKind::PublicShadow` entries in `base.ingress`.
    pub shadow_ingress: Vec<ShadowIngressSkeletonEntry>,
    /// Runtime wall-clock absence decay unit in seconds (`0` = `DecayUnitSec::DISABLED`).
    pub decay_unit_sec: u32,
    /// `TraceHeader` `@40` bitmask (`TRACE_HEADER_FLAG_INGRESS_WRAPPED` when ring wrapped; `0`
    /// when history is complete from genesis).
    pub header_flags: u8,
}

/// Enforces strict 1:1 ordered `(step_index, now_unix_sec, hop_budget)` bijection between
/// `IngressEventKind::PublicShadow` entries in `0x0402` and `0x0403` entries.
pub(crate) fn validate_shadow_ingress_bijection(
    ingress: &[IngressSkeletonEntry],
    shadow_ingress: &[ShadowIngressSkeletonEntry],
) -> Result<(), TraceCodecError> {
    let mut sh_idx = 0usize;
    let mut prev_shadow_step: Option<u64> = None;
    for ing in ingress {
        if ing.event_kind != IngressEventKind::PublicShadow {
            continue;
        }
        let Some(sh) = shadow_ingress.get(sh_idx) else {
            return Err(TraceCodecError::MalformedRecord);
        };
        if let Some(prev) = prev_shadow_step
            && sh.step_index <= prev
        {
            return Err(TraceCodecError::MalformedRecord);
        }
        if ing.step_index != sh.step_index
            || ing.now_unix_sec != sh.now_unix_sec
            || ing.hop_budget != sh.hop_budget
        {
            return Err(TraceCodecError::MalformedRecord);
        }
        prev_shadow_step = Some(sh.step_index);
        sh_idx += 1;
    }
    if sh_idx != shadow_ingress.len() {
        return Err(TraceCodecError::MalformedRecord);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ports::{CryptoError, HashAlgorithm, StateSealCipher};
    use crate::trace_codec::{
        decode_level1_shadow_trace_container, decode_level1_trace_container,
        encode_level1_shadow_trace_container, encode_level1_trace_container,
    };
    use liminika_liminal::{
        LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, PORT_OBS_FLAG_FAULT, RESTRICT_LOCAL_ONLY,
        RESTRICT_NO_EGRESS,
    };

    struct UnitDigestCipher;

    impl StateSealCipher for UnitDigestCipher {
        fn digest(&self, algo: HashAlgorithm, data: &[u8]) -> [u8; 32] {
            self.digest_chunks(algo, &[data])
        }

        fn digest_chunks(&self, _alg: HashAlgorithm, chunks: &[&[u8]]) -> [u8; 32] {
            let mut out = [0u8; 32];
            for (lane, dst) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let mut h =
                    0x517c_c1b7_2722_0a95u64.wrapping_add((lane as u64).wrapping_mul(0x9e37_79b9));
                for c in chunks {
                    for &b in *c {
                        h ^= u64::from(b);
                        h = h.wrapping_mul(0x0000_0100_0000_01B3);
                    }
                    h ^= c.len() as u64;
                }
                dst.copy_from_slice(&h.to_le_bytes());
            }
            out
        }

        fn seal_aead_in_place(
            &self,
            _key: &[u8; 32],
            _nonce: &[u8; 24],
            _aad: &[u8],
            _buffer: &mut [u8],
        ) -> Result<[u8; 16], CryptoError> {
            Err(CryptoError::AeadAuthFailed)
        }

        fn open_aead_in_place(
            &self,
            _key: &[u8; 32],
            _nonce: &[u8; 24],
            _aad: &[u8],
            _buffer: &mut [u8],
            _tag: &[u8; 16],
        ) -> Result<(), CryptoError> {
            Err(CryptoError::AeadAuthFailed)
        }
    }

    fn sample_valid_shadow_entry(step_index: u64) -> ShadowIngressSkeletonEntry {
        let mut inp0 = KernelInput::empty();
        inp0.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b0001,
            read: 0b0010,
            write: 0b0100,
        });
        inp0.observations[0].locality_sig = 0x1020_3040;
        inp0.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
        inp0.observations[0].confidence_q7 = 100;
        inp0.load_sample_q15 = 1_024;

        let mut inp1 = KernelInput::empty();
        inp1.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b1000,
            read: 0b0100,
            write: 0b0010,
        });
        inp1.observations[1].locality_sig = 0x5060_7080;
        inp1.observations[1].lacuna_code = LACUNA_CODE_EXTERIOR;
        inp1.observations[1].conflict_q7 = 48;
        inp1.observations[1].confidence_q7 = 120;
        inp1.observations[1].obs_flags = PORT_OBS_FLAG_FAULT;
        inp1.external_fault = true;
        inp1.lane_scores_q7[0] = 64;

        let mut entry = ShadowIngressSkeletonEntry::empty();
        entry.step_index = step_index;
        entry.now_unix_sec = 1_770_000_010 + step_index;
        entry.branch_count = 2;
        entry.active_mask = 0b0101;
        entry.required_mask = 0b0001;
        entry.hop_budget = 6;
        entry.telemetry_loads_q15 = [1_024, 2_048];
        entry.telemetry_fault_mask = 0b01;
        entry.branches[0] =
            ShadowBranchSkeleton::from_public_branch_input(0, 0x1020_3040, 10, 100, false, &inp0);
        entry.branches[2] =
            ShadowBranchSkeleton::from_public_branch_input(2, 0x5060_7080, 20, 200, true, &inp1);
        entry
    }

    #[test]
    fn shadow_ingress_entry_roundtrips_and_enforces_all_fail_closed_invariants() {
        let valid = sample_valid_shadow_entry(3);
        let raw = valid.to_le_bytes().expect("encode valid shadow entry");
        let dec = ShadowIngressSkeletonEntry::from_le_bytes(&raw).expect("decode valid");
        assert_eq!(dec, valid);
        let dec_in0 = dec.branches[0].to_kernel_input();
        assert_eq!(dec_in0.load_sample_q15, 1_024);
        assert_eq!(
            dec_in0.scope,
            ScopeFrame::from_masks(ScopeMasks {
                focal: 0b0001,
                read: 0b0010,
                write: 0b0100,
            })
        );
        let dec_in2 = dec.branches[2].to_kernel_input();
        assert_eq!(
            dec_in2.scope,
            ScopeFrame::from_masks(ScopeMasks {
                focal: 0b1000,
                read: 0b0100,
                write: 0b0010,
            })
        );
        assert!(dec.branches[2].is_masked());
        assert!(dec_in2.external_fault);

        // hop_budget == 0 is valid (cutoff boundary); hop_budget == 17 fails closed.
        let mut zero_hop = valid;
        zero_hop.hop_budget = 0;
        let zero_raw = zero_hop.to_le_bytes().expect("hop_budget=0 must encode");
        assert_eq!(
            ShadowIngressSkeletonEntry::from_le_bytes(&zero_raw).expect("hop_budget=0 decode"),
            zero_hop
        );
        let mut bad_hop = valid;
        bad_hop.hop_budget = 17;
        assert_eq!(bad_hop.validate(), Err(TraceCodecError::MalformedRecord));

        // Non-wire-valid fault observations preserve is_fault() after canonicalization and never
        // degrade into healthy observations.
        let mut base_ok = PortObservation::unobserved();
        base_ok.lacuna_code = LACUNA_CODE_INTERIOR;
        base_ok.confidence_q7 = 100;
        let fault_variants = [
            PortObservation {
                reserved: 1,
                ..base_ok
            },
            PortObservation {
                pressure_q15: Q15_UNIT + 1,
                ..base_ok
            },
            PortObservation {
                conflict_q7: 0x80,
                ..base_ok
            },
            PortObservation {
                deficit_q7: Q7_UNIT + 1,
                ..base_ok
            },
            PortObservation {
                confidence_q7: Q7_UNIT + 1,
                ..base_ok
            },
            PortObservation {
                obs_flags: 0x80,
                ..base_ok
            },
            PortObservation {
                policy_tag: 1 << 6,
                ..base_ok
            },
            PortObservation {
                restrict_mask: 0x80,
                ..base_ok
            },
            PortObservation {
                lacuna_code: 4,
                ..base_ok
            },
        ];
        for raw_fault in fault_variants {
            assert!(raw_fault.is_fault());
            let canon = canonicalize_public_observation(raw_fault);
            assert!(canon.is_wire_valid());
            assert!(canon.is_fault());
            assert_eq!(canon.lacuna().observed(), raw_fault.lacuna().observed());
        }

        // Truncated or oversized slices fail closed.
        assert_eq!(
            ShadowIngressSkeletonEntry::from_le_bytes(&raw[..raw.len() - 1]),
            Err(TraceCodecError::MalformedRecord)
        );
        let mut extra = raw.to_vec();
        extra.push(0);
        assert_eq!(
            ShadowIngressSkeletonEntry::from_le_bytes(&extra),
            Err(TraceCodecError::MalformedRecord)
        );

        // branch_count == 0, > 4, or mismatching active_mask popcount fail closed.
        let mut bad = valid;
        bad.branch_count = 0;
        bad.active_mask = 0;
        bad.required_mask = 0;
        assert_eq!(bad.validate(), Err(TraceCodecError::MalformedRecord));

        let mut bad_gt4 = valid;
        bad_gt4.branch_count = 5;
        assert_eq!(bad_gt4.validate(), Err(TraceCodecError::MalformedRecord));

        let mut bad_mask_hi = valid;
        bad_mask_hi.active_mask = 0x15;
        assert_eq!(
            bad_mask_hi.validate(),
            Err(TraceCodecError::MalformedRecord)
        );

        let mut bad_req = valid;
        bad_req.required_mask = 0b0010; // not a subset of active_mask 0b0101
        assert_eq!(bad_req.validate(), Err(TraceCodecError::MalformedRecord));

        // Non-zero garbage in an inactive branch slot fails closed.
        let mut bad_inactive = valid;
        bad_inactive.branches[1].cost = 1;
        assert_eq!(
            bad_inactive.validate(),
            Err(TraceCodecError::MalformedRecord)
        );

        // Non-zero reserved bytes, flags, or invalid telemetry bounds fail closed.
        let mut bad_res = valid;
        bad_res.reserved[5] = 1;
        assert_eq!(bad_res.validate(), Err(TraceCodecError::MalformedRecord));
        let mut bad_flags = valid;
        bad_flags.flags = 1;
        assert_eq!(bad_flags.validate(), Err(TraceCodecError::MalformedRecord));
        let mut bad_tel = valid;
        bad_tel.telemetry_fault_mask = 0b100;
        assert_eq!(bad_tel.validate(), Err(TraceCodecError::MalformedRecord));
        let mut bad_branch_flag = valid;
        bad_branch_flag.branches[0].branch_flags = 0x02;
        assert_eq!(
            bad_branch_flag.validate(),
            Err(TraceCodecError::MalformedRecord)
        );

        // Confidential / SECRET / LOCAL_ONLY / NO_EGRESS flags fail closed in active branches.
        for (tag, restrict) in [
            (POLICY_TAG_SECRET, 0u8),
            (POLICY_TAG_LOCAL_ONLY, 0u8),
            (0u8, RESTRICT_LOCAL_ONLY),
            (0u8, RESTRICT_NO_EGRESS),
        ] {
            let mut leaked = valid;
            leaked.branches[0].observations[0].policy_tag |= tag;
            leaked.branches[0].observations[0].restrict_mask |= restrict;
            assert_eq!(leaked.validate(), Err(TraceCodecError::MalformedRecord));
        }
    }

    #[test]
    fn level1_shadow_container_roundtrips_bijection_and_preserves_legacy_compatibility() {
        let cipher = UnitDigestCipher;
        let nom = IngressSkeletonEntry {
            step_index: 0,
            now_unix_sec: 1_770_000_005,
            space_id: 0,
            query_sig: 0x1111_2222,
            event_kind: IngressEventKind::PublicNominal,
            conflict_q7: 0,
            hop_budget: 6,
            flags: 0,
            reserved_u32: 0,
        };
        // 1. Legacy 0x0400..=0x0402 byte-identical compatibility when shadow_ingress is empty.
        let legacy_base = Level1TraceBundle {
            public_base_crc32: 0x1234_5678,
            critical_overflow_count: 0,
            routine_coalesced_count: 0,
            records: Vec::new(),
            ingress: vec![nom],
        };
        let legacy_bytes = encode_level1_trace_container(&legacy_base, &cipher).expect("legacy");
        let via_shadow_api = encode_level1_shadow_trace_container(
            &Level1ShadowTraceBundle {
                base: legacy_base.clone(),
                shadow_ingress: Vec::new(),
                decay_unit_sec: 0,
                header_flags: 0,
            },
            &cipher,
        )
        .expect("empty shadow api");
        assert_eq!(legacy_bytes, via_shadow_api);
        let (dec_legacy, _) = decode_level1_trace_container(&legacy_bytes, &cipher).expect("dec");
        assert_eq!(dec_legacy, legacy_base);
        let (dec_full, _) =
            decode_level1_shadow_trace_container(&legacy_bytes, &cipher).expect("dec full");
        assert_eq!(dec_full.base, legacy_base);
        assert!(dec_full.shadow_ingress.is_empty());
        assert_eq!(dec_full.decay_unit_sec, 0);
        assert_eq!(dec_full.header_flags, 0);

        // 2. Full 0x0400..=0x0403 shadow bundle round-trip (with decay_unit_sec & wrap flag) +
        //    legacy decoder fail-closed rejection.
        let sh = sample_valid_shadow_entry(1);
        let sh_ing = IngressSkeletonEntry {
            step_index: 1,
            now_unix_sec: sh.now_unix_sec,
            space_id: 0,
            query_sig: 0x1020_3040,
            event_kind: IngressEventKind::PublicShadow,
            conflict_q7: 48,
            hop_budget: sh.hop_budget,
            flags: 0,
            reserved_u32: 0,
        };
        let full_bundle = Level1ShadowTraceBundle {
            base: Level1TraceBundle {
                public_base_crc32: 0x1234_5678,
                critical_overflow_count: 0,
                routine_coalesced_count: 0,
                records: Vec::new(),
                ingress: vec![nom, sh_ing],
            },
            shadow_ingress: vec![sh],
            decay_unit_sec: 60,
            header_flags: crate::trace_codec::TRACE_HEADER_FLAG_INGRESS_WRAPPED,
        };
        let encoded = encode_level1_shadow_trace_container(&full_bundle, &cipher).expect("enc");
        let (decoded, _) =
            decode_level1_shadow_trace_container(&encoded, &cipher).expect("dec full");
        assert_eq!(decoded, full_bundle);
        assert_eq!(
            decode_level1_trace_container(&encoded, &cipher).unwrap_err(),
            TraceCodecError::InvalidContainer
        );

        // 3. Unknown header_flags, missing 0x0403, orphan 0x0403, and mismatched step_index fail.
        let mut bad_flags = full_bundle.clone();
        bad_flags.header_flags = 0x02;
        assert_eq!(
            encode_level1_shadow_trace_container(&bad_flags, &cipher).unwrap_err(),
            TraceCodecError::InvalidContainer
        );
        assert_eq!(
            encode_level1_trace_container(&full_bundle.base, &cipher).unwrap_err(),
            TraceCodecError::MalformedRecord
        );
        let orphan_bundle = Level1ShadowTraceBundle {
            base: legacy_base,
            shadow_ingress: vec![sh],
            decay_unit_sec: 0,
            header_flags: 0,
        };
        assert_eq!(
            encode_level1_shadow_trace_container(&orphan_bundle, &cipher).unwrap_err(),
            TraceCodecError::MalformedRecord
        );
        let mut wrong_step = full_bundle;
        wrong_step.shadow_ingress[0].step_index = 99;
        assert_eq!(
            encode_level1_shadow_trace_container(&wrong_step, &cipher).unwrap_err(),
            TraceCodecError::MalformedRecord
        );
    }
}
