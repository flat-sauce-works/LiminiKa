// name: crates/kernel/src/invariants.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single ledger of irreducible mathematical, structural, bit-width, and discrete safety
//! invariants for `liminika-kernel` (`Lv.1`).
//!
//! Zero empirical tuning thresholds, zero PRNG constants, and zero implicit half-shift heuristics
//! appear anywhere in this ledger.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use liminika_liminal::MAX_PORTS;
pub use liminika_liminal::{
    FULL_CHANNEL_MASK, FULL_SIG_MASK, MAX_ENSEMBLE_K, MAX_LANES, MIN_OVERLAP_BITS, NO_LANE_SELECTED,
};

// ===================================================================
// 1. Structural Capacities & Discrete Safety Invariants
// ===================================================================

/// Maximum extra synthesized or residual descriptors alongside the `MAX_PORTS` port slots (`4`).
pub const MAX_AUX_SEAMS: usize = 4;

/// Fixed stack capacity of [`crate::seam::CutPool`] (`MAX_PORTS + MAX_AUX_SEAMS = 20`).
pub const MAX_SEAMS: usize = MAX_PORTS + MAX_AUX_SEAMS;

/// Fixed stack capacity of recorded seam links resolved in one turn (`32`).
pub const MAX_SEAM_LINKS: usize = 32;

/// Reserved synthetic domain identifier for an emitted residual energy trace (`0x00FF`).
pub const RESIDUAL_DOMAIN_ID: u16 = 0x00FF;

/// High-bit tag applied to synthesized `LatentEcho` descriptors so they never alias physical ports.
pub const SYNTH_DOMAIN_BIT: u16 = 1 << 15;

/// Number of 8-bit locality signature bands packed inside a 32-bit `locality_sig` (`4`).
pub const SIG_BAND_COUNT: usize = 4;

/// Bit width of one 8-bit locality signature band (`8` bits).
pub const SIG_BAND_BITS: u32 = 8;

/// Total bit width of a 32-bit `locality_sig` (`4 * 8 = 32` bits).
pub const LOCALITY_SIG_BITS: usize = 32;

/// Minimum simultaneous `Timeless` projections required to observe `InterTimeless` mismatch (`2`).
pub const MIN_INTER_TIMELESS_COUNT: u32 = 2;

/// Minimum simultaneously adopted lanes required for non-zero ensemble divergence (`2`).
pub const MIN_SPLIT_LANES: u8 = 2;

/// Exact observation count for the O(1) pairwise weighted-majority signature short-circuit (`2`).
pub const PAIR_OBSERVATION_COUNT: u8 = 2;

/// Bit shift placing the focal-port priority flag above per-port Q0.7 weight keys (`16`).
pub const FOCAL_TIE_KEY_SHIFT: u32 = 16;

/// Bitmask extracting one 8-bit locality signature band (`0xFF`).
pub const SIG_BAND_MASK: u32 = 0xFF;

/// Starting bit index inside the 16-bit local imprint face for the 4 locality bands (`12..16`).
pub const IMPRINT_BAND_BASE_SHIFT: u32 = 12;

/// Bit shift mapping Q0.15 pressure excess (`32768`) onto Q0.7 scale (`128`: `32768 / 128 = 2^8`).
pub const Q15_TO_Q7_SHIFT: u32 = 8;

/// Maximum valid integer EMA shift (`6`, corresponding to `1/64` step weight).
pub const EMA_SHIFT_MAX: u8 = 6;

/// Maximum valid integer decay shift for Q0.7 evaporation (`7`, matching `Q7_SHIFT`).
pub const DECAY_SHIFT_MAX: u8 = 7;

/// Maximum valid age half-life shift (`6`, half-life up to `64` epochs).
pub const HALF_LIFE_SHIFT_MAX: u8 = 6;

/// Halving count at which any Q0.7 value (`<= 128`) strictly reaches zero (`128 >> 8 == 0`).
pub const HALVING_ZERO_CAP: u32 = 8;

// ===================================================================
// 2. Topology, Port Role, Lane & Mode Flags
// ===================================================================

/// Topology flag bit `0`: enables lazy fractal zoom-in hints on subspace ports (`0x01`).
pub const TOPOLOGY_FLAG_ALLOW_ZOOM: u8 = 1 << 0;

/// Topology flag bit `1`: allows calm stationary early return inside `step_kernel` (`0x02`).
pub const TOPOLOGY_FLAG_ALLOW_BYPASS: u8 = 1 << 1;

/// Topology flag bit `2`: marks this space as a clockless `Timeless` domain (`0x04`).
pub const TOPOLOGY_FLAG_TIMELESS: u8 = 1 << 2;

/// Bitmask of all defined `TOPOLOGY_FLAG_*` bits (`0x07`).
pub const TOPOLOGY_KNOWN_FLAGS: u8 =
    TOPOLOGY_FLAG_ALLOW_ZOOM | TOPOLOGY_FLAG_ALLOW_BYPASS | TOPOLOGY_FLAG_TIMELESS;

/// Port role bit `0`: reference anchor port of the space (`0x01`).
pub const PORT_ROLE_ANCHOR: u8 = 1 << 0;

/// Port role bit `1`: unverified external signal or hypothesis port (`0x02`).
pub const PORT_ROLE_HYPOTHESIS: u8 = 1 << 1;

/// Port role bit `2`: folded child space eligible for fractal zoom-in (`0x04`).
pub const PORT_ROLE_SUBSPACE: u8 = 1 << 2;

/// Port role bit `3`: read-only observation port (`0x08`).
pub const PORT_ROLE_READ_ONLY: u8 = 1 << 3;

/// Port role bit `4`: externalized residual energy port (never self-deposits, `0x10`).
pub const PORT_ROLE_RESIDUAL: u8 = 1 << 4;

/// Port role bit `5`: temporal self-history observation port (`0x20`).
pub const PORT_ROLE_TEMPORAL: u8 = 1 << 5;

/// Port role bit `6`: passive clockless abstract port (`0x40`).
pub const PORT_ROLE_TIMELESS: u8 = 1 << 6;

/// Port role bit `7`: read-only topology-view telemetry port (`0x80`).
pub const PORT_ROLE_TOPOLOGY_VIEW: u8 = 1 << 7;

/// Bitmask of all defined `PORT_ROLE_*` bits (`0xFF`).
pub const PORT_ROLE_KNOWN_MASK: u8 = PORT_ROLE_ANCHOR
    | PORT_ROLE_HYPOTHESIS
    | PORT_ROLE_SUBSPACE
    | PORT_ROLE_READ_ONLY
    | PORT_ROLE_RESIDUAL
    | PORT_ROLE_TEMPORAL
    | PORT_ROLE_TIMELESS
    | PORT_ROLE_TOPOLOGY_VIEW;

/// Lane flag bit `0`: lane represents an exploratory speculative branch (`0x01`).
pub const LANE_FLAG_SPECULATIVE: u8 = 1 << 0;

/// Lane flag bit `1`: lane is eligible for calm stationary early return (`0x02`).
pub const LANE_FLAG_BYPASS_OK: u8 = 1 << 1;

/// Lane flag bit `2`: lane targets an external egress path (`0x04`).
pub const LANE_FLAG_EGRESS_PATH: u8 = 1 << 2;

/// Bitmask of all defined `LANE_FLAG_*` bits (`0x07`).
pub const LANE_KNOWN_FLAGS: u8 =
    LANE_FLAG_SPECULATIVE | LANE_FLAG_BYPASS_OK | LANE_FLAG_EGRESS_PATH;

/// `KernelMode` discriminant `0`: strict isolation mode (zero residual echo emission).
pub const KERNEL_MODE_STRICT: u8 = 0;

/// `KernelMode` discriminant `1`: continuous resonance mode (consumptive residual echo enabled).
pub const KERNEL_MODE_ECHO: u8 = 1;

/// `TopologyError` discriminant `1`: port count out of range or mismatched with `valid_port_mask`.
pub const TOPOLOGY_ERR_PORT_COUNT: u8 = 1;

/// `TopologyError` discriminant `2`: lane count exceeded `MAX_LANES`.
pub const TOPOLOGY_ERR_LANE_COUNT: u8 = 2;

/// `TopologyError` discriminant `3`: unknown flag, role, reserved, or restriction bit set.
pub const TOPOLOGY_ERR_UNKNOWN_FLAGS: u8 = 3;

/// `TopologyError` discriminant `4`: invalid TCAM clause (`bad_pattern` outside `watch_mask`).
pub const TOPOLOGY_ERR_INVALID_CLAUSE: u8 = 4;

/// `TopologyError` discriminant `5`: lane mask referenced invalid ports or required outside mask.
pub const TOPOLOGY_ERR_INVALID_LANE_MASK: u8 = 5;

/// `TopologyError` discriminant `6`: `pinned_port_mask` disagreed with port `RESTRICT_PINNED`.
pub const TOPOLOGY_ERR_PINNED_MISMATCH: u8 = 6;

// ===================================================================
// 3. Bound, Budget, Imprint & Seam Flags
// ===================================================================

/// Bound status bit `0`: latest load sample exceeded `ceiling_q15` (`0x01`).
pub const BOUND_FLAG_WALL: u8 = 1 << 0;

/// Bound status bit `1`: latest load sample fell below `floor_q15` (`0x02`).
pub const BOUND_FLAG_FLOOR: u8 = 1 << 1;

/// Bound status bit `2`: external fault latched fail-closed (`0x04`).
pub const BOUND_FLAG_FAULT: u8 = 1 << 2;

/// Bitmask of all defined `BOUND_FLAG_*` status bits (`0x07`).
pub const BOUND_KNOWN_FLAGS: u8 = BOUND_FLAG_WALL | BOUND_FLAG_FLOOR | BOUND_FLAG_FAULT;

/// Budget status bit `0`: discrete `StepBudget` limit was reached (`0x01`).
pub const BUDGET_FLAG_EXHAUSTED: u8 = 1 << 0;

/// Local imprint bit `0`: resident is observed (`Interior | Exterior`, `0x0001`).
pub const IMPRINT_OBSERVED: u16 = 1 << 0;

/// Local imprint bit `1`: resident reads inside the interior deadband (`Lacuna::Interior`, `0x0002`).
pub const IMPRINT_INTERIOR: u16 = 1 << 1;

/// Local imprint bit `2`: resident is exterior difference (`Lacuna::Exterior`, `0x0004`).
pub const IMPRINT_EXTERIOR: u16 = 1 << 2;

/// Local imprint bit `3`: resident carries positive conflict excess (`conflict_q7 > 0`, `0x0008`).
pub const IMPRINT_CONFLICT: u16 = 1 << 3;

/// Local imprint bit `4`: resident carries positive deficit excess (`deficit_q7 > 0`, `0x0010`).
pub const IMPRINT_DEFICIT: u16 = 1 << 4;

/// Local imprint bit `5`: resident carries positive confidence (`confidence_q7 > 0`, `0x0020`).
pub const IMPRINT_CONFIDENT: u16 = 1 << 5;

/// Local imprint bit `6`: resident carries positive pressure excess (`pressure_q15 > 0`, `0x0040`).
pub const IMPRINT_PRESSURE: u16 = 1 << 6;

/// Local imprint bit `7`: resident is fresh from the current step (`age_epochs == 0`, `0x0080`).
pub const IMPRINT_FRESH: u16 = 1 << 7;

/// Local imprint bit `8`: resident carries `PORT_ROLE_ANCHOR` (`0x0100`).
pub const IMPRINT_ROLE_ANCHOR: u16 = 1 << 8;

/// Local imprint bit `9`: resident carries `PORT_ROLE_TEMPORAL` (`0x0200`).
pub const IMPRINT_ROLE_TEMPORAL: u16 = 1 << 9;

/// Local imprint bit `10`: resident carries `PORT_ROLE_RESIDUAL` (`0x0400`).
pub const IMPRINT_ROLE_RESIDUAL: u16 = 1 << 10;

/// Local imprint bit `11`: resident tags match `lens.accept_tags` (`0x0800`).
pub const IMPRINT_TAG_MATCH: u16 = 1 << 11;

/// Local imprint bits `12..16`: 4 independent 8-bit `locality_sig` band matches (`0xF000`).
pub const IMPRINT_SIGNATURE_BAND_MASK: u16 = 0xF000;

/// Lens flag bit `0`: allow imprinting `EnergyTrace` as a confined `Predicted` cut (`0x01`).
pub const LENS_FLAG_STAMP_RESIDUAL: u8 = 1 << 0;

/// Lens flag bit `1`: demote `Lacuna::Exterior` non-egress residents to `Predicted` (`0x02`).
pub const LENS_FLAG_EXTERIOR_AS_PREDICTED: u8 = 1 << 1;

/// Bitmask of all defined `LENS_FLAG_*` bits (`0x03`).
pub const LENS_KNOWN_FLAGS: u8 = LENS_FLAG_STAMP_RESIDUAL | LENS_FLAG_EXTERIOR_AS_PREDICTED;

/// Seam polarity discriminant `0`: empty slot.
pub const SEAM_POLARITY_EMPTY: u8 = 0;

/// Seam polarity discriminant `1`: confirmed physical observation (`Actual`).
pub const SEAM_POLARITY_ACTUAL: u8 = 1;

/// Seam polarity discriminant `2`: virtual projection or hypothesis (`Predicted`).
pub const SEAM_POLARITY_PREDICTED: u8 = 2;

/// Seam match flag bit `0`: coupled pair crossed `Temporal` vs `Timeless` kinds (`0x01`).
pub const SEAM_MATCH_FLAG_CROSS_KIND: u8 = 1 << 0;

/// Seam match flag bit `1`: left descriptor originated from a `Timeless` kind (`0x02`).
pub const SEAM_MATCH_FLAG_TIMELESS_LEFT: u8 = 1 << 1;

/// Seam match flag bit `2`: right descriptor originated from a `Timeless` kind (`0x04`).
pub const SEAM_MATCH_FLAG_TIMELESS_RIGHT: u8 = 1 << 2;

/// Bitmask of all defined `SEAM_MATCH_FLAG_*` bits (`0x07`).
pub const SEAM_MATCH_KNOWN_FLAGS: u8 =
    SEAM_MATCH_FLAG_CROSS_KIND | SEAM_MATCH_FLAG_TIMELESS_LEFT | SEAM_MATCH_FLAG_TIMELESS_RIGHT;

/// Reserved tail byte count inside 8-byte `LaneSpec` (`2` bytes).
pub const LANE_RESERVED_LEN: usize = 2;

/// Reserved tail byte count inside 8-byte `ResourceBound` (`2` bytes).
pub const RESOURCE_BOUND_RESERVED_LEN: usize = 2;

/// Reserved tail byte count inside 8-byte `CutShape` (`3` bytes).
pub const CUT_SHAPE_RESERVED_LEN: usize = 3;

/// Exact byte size of `KernelMode` (`1` byte, `#[repr(u8)]`).
pub const POD_SIZE_KERNEL_MODE: usize = 1;

/// Exact byte size of `TopologyError` (`1` byte, `#[repr(u8)]`).
pub const POD_SIZE_TOPOLOGY_ERROR: usize = 1;

/// Exact byte size of `PortSpec` (`4` bytes).
pub const POD_SIZE_PORT_SPEC: usize = 4;

/// Exact byte size of `LaneSpec` (`8` bytes).
pub const POD_SIZE_LANE_SPEC: usize = 8;

/// Exact byte size of `ResonancePolicy` (`4` bytes).
pub const POD_SIZE_RESONANCE_POLICY: usize = 4;

/// Exact byte size of `SpaceTopology` (`216` bytes, `#[repr(C)]`, zero implicit padding).
pub const POD_SIZE_SPACE_TOPOLOGY: usize = 216;

/// Exact byte size of `PhysicalBoundSpec` (`8` bytes).
pub const POD_SIZE_PHYSICAL_BOUND_SPEC: usize = 8;

/// Exact byte size of `ResourceBound` (`8` bytes).
pub const POD_SIZE_RESOURCE_BOUND: usize = 8;

/// Exact byte size of `StepBudget` (`4` bytes).
pub const POD_SIZE_STEP_BUDGET: usize = 4;

/// Exact byte size of `EnergyTrace` (`4` bytes).
pub const POD_SIZE_ENERGY_TRACE: usize = 4;

/// Exact byte size of `ResidentWindow` (`24` bytes).
pub const POD_SIZE_RESIDENT_WINDOW: usize = 24;

/// Exact byte size of `ContactLens` (`16` bytes).
pub const POD_SIZE_CONTACT_LENS: usize = 16;

/// Exact byte size of `CutShape` (`8` bytes).
pub const POD_SIZE_CUT_SHAPE: usize = 8;

/// Exact byte size of `CutFaceRaw` (`20` bytes).
pub const POD_SIZE_CUT_FACE_RAW: usize = 20;

/// Exact byte size of `SeamPolicy` (`16` bytes, `MAX_TAG_CLAUSES * 2`).
pub const POD_SIZE_SEAM_POLICY: usize = 16;

/// Exact byte size of `SeamMatchInfo` (`16` bytes).
pub const POD_SIZE_SEAM_MATCH_INFO: usize = 16;

/// Exact byte size of `KernelState` (`20` bytes).
pub const POD_SIZE_KERNEL_STATE: usize = 20;

/// Bit `14` on synthesized `CutFaceRaw::channel_id` marking higher-order (`>= 2`-hop) lineage.
pub const SYNTH_CHANNEL_HIGHER_ORDER_BIT: u16 = 1 << 14;

/// Bit shift placing the left 4-bit physical port index inside a 1-hop synthesized channel ID.
pub const SYNTH_CHANNEL_PAIR_SHIFT: u32 = 4;

/// Four-bit mask extracting a physical port index (`0..16`) from a 1-hop synthesized channel ID.
pub const SYNTH_CHANNEL_PORT_NIBBLE_MASK: u16 = 0x000F;

/// Fourteen-bit payload mask for higher-order synthesized channel hashes.
pub const SYNTH_CHANNEL_HASH_MASK: u16 = 0x3FFF;

/// Left-channel odd multiplier for higher-order synthesized channel ID mixing.
pub const SYNTH_CHANNEL_HASH_MUL_LEFT: u16 = 31;

/// Right-channel odd multiplier for higher-order synthesized channel ID mixing.
pub const SYNTH_CHANNEL_HASH_MUL_RIGHT: u16 = 17;
