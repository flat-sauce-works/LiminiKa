// name: src/core/src/drivers/ego/symmetry.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic Ego symmetry-breaking and anti-mean center repulsion over flattened composite
//! spaces ([`LiminalSpaceMap`]) and unified 64-byte [`BoundaryPulse`] boards (`0 alloc`, `0 fdiv`).
//!
//! Strictly isolated from sibling Lv.3 drivers (`spine`, `envelope`): never self-censors
//! `RESTRICT_PINNED` targets so `Envelope` (`apply_envelope_clip`) remains the sole authority
//! enforcing pin floors and `envelope_vetoed_mask`.

#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::missing_safety_doc)]
#![warn(clippy::missing_errors_doc)]

use core::mem::{align_of, offset_of, size_of};

use crate::foundation::Pod;
use crate::liminal::{
    BoundaryPulse, DeltaDigestDomain, DomainDigest, EgoRescopeRequest, LiminalSpaceMap,
    MAX_COMPOSITE_SPACES, PULSE_TRIGGER_SYMMETRY_BREAK, RESTRICT_IMMUTABLE, SPACE_KIND_EXTERNAL_IO,
};

/// Config flag bit `0`: enables deterministic Ego symmetry breaking on unresolved conflicts.
pub const EGO_SYMMETRY_FLAG_ENABLED: u8 = 1 << 0;
/// Config flag bit `1`: ignores structural node priors so exact-tie `ego_seed_hash` drives selection.
pub const EGO_SYMMETRY_FLAG_IGNORE_STRUCTURAL_PRIOR: u8 = 1 << 1;
/// Bitmask of all defined `EGO_SYMMETRY_FLAG_*` bits (`0x03`).
pub const EGO_SYMMETRY_KNOWN_FLAGS: u8 =
    EGO_SYMMETRY_FLAG_ENABLED | EGO_SYMMETRY_FLAG_IGNORE_STRUCTURAL_PRIOR;

/// Default structural priority bonus for `RESTRICT_IMMUTABLE` sources (`64`).
pub const DEFAULT_EGO_IMMUTABLE_BONUS_Q7: u8 = 64;
/// Default structural priority penalty for `SPACE_KIND_EXTERNAL_IO` boundaries (`48`).
pub const DEFAULT_EGO_EXTERNAL_IO_PENALTY_Q7: u8 = 48;

/// Portable 16-byte (`#[repr(C, align(16))]`, zero implicit padding) configuration descriptor
/// governing Ego composite-space symmetry breaking and anti-mean repulsion.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EgoSymmetryConfig {
    /// Deterministic seed fingerprint for exact-tie anti-mean symmetry breaking (`offset 0..4`).
    pub ego_seed_hash: u32,
    /// Requested intervention amplitude in Q0.7 (`0..=127`, `offset 4`).
    pub requested_scale_q7: u8,
    /// Anti-mean center repulsion magnitude in Q0.7 (`0..=127`, `offset 5`).
    pub repulse_center_q7: u8,
    /// Minimum conflict delta in Q0.7 required to trigger symmetry breaking (`offset 6`).
    pub min_conflict_delta_q7: u8,
    /// Bitwise OR of `EGO_SYMMETRY_FLAG_*` flags (`offset 7`).
    pub config_flags: u8,
    /// Structural priority bonus applied to `RESTRICT_IMMUTABLE` candidate slots (`offset 8`).
    pub immutable_bonus_q7: u8,
    /// Structural priority penalty applied to `SPACE_KIND_EXTERNAL_IO` candidate slots (`offset 9`).
    pub external_io_penalty_q7: u8,
    /// Explicit zero-initialized extension padding (`offset 10..16`).
    pub reserved: [u8; 6],
}

const _: () = {
    assert!(size_of::<EgoSymmetryConfig>() == 16);
    assert!(align_of::<EgoSymmetryConfig>() == 16);
    assert!(offset_of!(EgoSymmetryConfig, ego_seed_hash) == 0);
    assert!(offset_of!(EgoSymmetryConfig, requested_scale_q7) == 4);
    assert!(offset_of!(EgoSymmetryConfig, repulse_center_q7) == 5);
    assert!(offset_of!(EgoSymmetryConfig, min_conflict_delta_q7) == 6);
    assert!(offset_of!(EgoSymmetryConfig, config_flags) == 7);
    assert!(offset_of!(EgoSymmetryConfig, immutable_bonus_q7) == 8);
    assert!(offset_of!(EgoSymmetryConfig, external_io_penalty_q7) == 9);
    assert!(offset_of!(EgoSymmetryConfig, reserved) == 10);
};

// SAFETY: `EgoSymmetryConfig` is `#[repr(C, align(16))]`, exact size 16 bytes with zero padding.
unsafe impl Pod for EgoSymmetryConfig {}

impl Default for EgoSymmetryConfig {
    #[inline(always)]
    fn default() -> Self {
        Self::disabled()
    }
}

impl EgoSymmetryConfig {
    /// Constructs a disabled all-zero-action [`EgoSymmetryConfig`].
    #[inline(always)]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            ego_seed_hash: 0,
            requested_scale_q7: 0,
            repulse_center_q7: 0,
            min_conflict_delta_q7: 0,
            config_flags: 0,
            immutable_bonus_q7: DEFAULT_EGO_IMMUTABLE_BONUS_Q7,
            external_io_penalty_q7: DEFAULT_EGO_EXTERNAL_IO_PENALTY_Q7,
            reserved: [0; 6],
        }
    }

    /// Constructs an active deterministic [`EgoSymmetryConfig`] from `ego_seed_hash` and
    /// `requested_scale_q7` (`0..=127`).
    #[inline(always)]
    #[must_use]
    pub const fn enabled(ego_seed_hash: u32, requested_scale_q7: u8) -> Self {
        let clamped_scale = if requested_scale_q7 > 127 {
            127
        } else {
            requested_scale_q7
        };
        Self {
            ego_seed_hash,
            requested_scale_q7: clamped_scale,
            repulse_center_q7: 64,
            min_conflict_delta_q7: 1,
            config_flags: EGO_SYMMETRY_FLAG_ENABLED,
            immutable_bonus_q7: DEFAULT_EGO_IMMUTABLE_BONUS_Q7,
            external_io_penalty_q7: DEFAULT_EGO_EXTERNAL_IO_PENALTY_Q7,
            reserved: [0; 6],
        }
    }

    /// Returns `true` when Ego symmetry breaking is enabled with positive requested scale.
    #[inline(always)]
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        (self.config_flags & EGO_SYMMETRY_FLAG_ENABLED) != 0 && self.requested_scale_q7 > 0
    }
}

/// Deterministic 32-bit avalanche mixer (Murmur3 fmix32) for exact-tie symmetry breaking.
#[inline(always)]
#[must_use]
const fn mix_tie_hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    x = x.wrapping_mul(0xC2B2_AE35);
    x ^ (x >> 16)
}

/// Computes a pure domain-agnostic Ego [`EgoRescopeRequest`] over conflicting candidate slots in
/// `conflict_pulse.source_space_mask` without inspecting slot names or self-censoring
/// `RESTRICT_PINNED` targets (`0 alloc`, `0 fdiv`).
///
/// Ranking order across candidate slots (`candidates.count_ones() >= 2`):
/// 1. **Tier 1 (Structural Prior)**: `2 * initial_weight_q7 + immutable_bonus - external_io_penalty - (pressure_q15 >> 10)`.
/// 2. **Tier 2 (Deterministic Anti-Mean Tie-Break)**: `mix_tie_hash_u32(ego_seed_hash ^ active_map_crc32 ^ spine_state_crc32 ^ slot_salt)`.
#[inline]
#[must_use]
pub fn propose_symmetry_break(
    map: &LiminalSpaceMap,
    slot_pulses: &[BoundaryPulse; MAX_COMPOSITE_SPACES],
    conflict_pulse: &BoundaryPulse,
    cfg: &EgoSymmetryConfig,
    delta_digest: DomainDigest<DeltaDigestDomain>,
) -> Option<EgoRescopeRequest> {
    if !cfg.is_enabled() {
        return None;
    }
    let count = usize::from(map.space_count).min(MAX_COMPOSITE_SPACES);
    if count < 2 {
        return None;
    }
    let valid_mask: u16 = if count >= 16 {
        0xFFFF
    } else {
        (1u16 << count) - 1
    };
    let candidates = conflict_pulse.source_space_mask & valid_mask;
    if candidates.count_ones() < 2 {
        return None;
    }

    let ignore_prior = (cfg.config_flags & EGO_SYMMETRY_FLAG_IGNORE_STRUCTURAL_PRIOR) != 0;
    let seed_base = cfg.ego_seed_hash.wrapping_mul(0x9E37_79B1)
        ^ map.active_map_crc32
        ^ conflict_pulse.spine_state_crc32;

    let mut best_slot: usize = MAX_COMPOSITE_SPACES;
    let mut best_struct: i32 = i32::MIN;
    let mut best_tie: u32 = 0;
    let mut top_struct_ties: u8 = 0;

    let mut i = 0usize;
    while i < count {
        if (candidates & (1u16 << i)) != 0 {
            let node = map.nodes[i];
            let s_struct = if ignore_prior {
                0
            } else {
                let w_score = i32::from(node.initial_weight_q7) * 2;
                let imm_bonus = if (node.restrict_mask & RESTRICT_IMMUTABLE) != 0 {
                    i32::from(cfg.immutable_bonus_q7)
                } else {
                    0
                };
                let ext_pen = if (node.kind_flags & SPACE_KIND_EXTERNAL_IO) != 0 {
                    i32::from(cfg.external_io_penalty_q7)
                } else {
                    0
                };
                let press_pen = i32::from(slot_pulses[i].pressure_q15 >> 10);
                w_score + imm_bonus - ext_pen - press_pen
            };

            let slot_salt = ((i as u32) + 1).wrapping_mul(0x9E37_79B9);
            let tie_key = mix_tie_hash_u32(seed_base ^ slot_salt);

            if best_slot == MAX_COMPOSITE_SPACES || s_struct > best_struct {
                best_slot = i;
                best_struct = s_struct;
                best_tie = tie_key;
                top_struct_ties = 1;
            } else if s_struct == best_struct {
                top_struct_ties = top_struct_ties.saturating_add(1);
                if tie_key > best_tie {
                    best_slot = i;
                    best_tie = tie_key;
                }
            }
        }
        i += 1;
    }

    if best_slot >= count {
        return None;
    }

    let pull_space_mask = 1u16 << best_slot;
    let reject_space_mask = candidates & !pull_space_mask;
    let base_repulse = cfg.repulse_center_q7.min(127);
    let repulse_center_q7 = if top_struct_ties > 1 && base_repulse == 0 {
        1
    } else {
        base_repulse
    };

    Some(EgoRescopeRequest {
        pull_space_mask,
        reject_space_mask,
        repulse_center_q7,
        requested_scale_q7: cfg.requested_scale_q7.min(127),
        trigger_code: PULSE_TRIGGER_SYMMETRY_BREAK,
        ego_seed_hash: cfg.ego_seed_hash,
        delta_digest,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::liminal::{
        CoreTopologyDigestDomain, RESTRICT_PINNED, SPACE_KIND_COMPOSITE, SPACE_KIND_SINK,
        SPACE_KIND_SOURCE, SpaceNodeDesc,
    };

    fn test_topo_digest() -> DomainDigest<CoreTopologyDigestDomain> {
        DomainDigest::new(0xFCB1_0184).unwrap()
    }

    fn test_delta_digest() -> DomainDigest<DeltaDigestDomain> {
        DomainDigest::new(0xCAFE_BABE).unwrap()
    }

    #[test]
    fn test_structural_asymmetry_prefers_immutable_over_external_io_without_self_censoring_pin() {
        // Equal weights (`128`), slot 1 immutable, slot 2 external_io + PINNED.
        // Ego must still propose rejecting slot 2 (non-self-censorship); Envelope enforces pin veto.
        let nodes = [
            SpaceNodeDesc::new_root(SPACE_KIND_COMPOSITE | SPACE_KIND_SOURCE, 0, 128),
            SpaceNodeDesc::new_child(0, 1, SPACE_KIND_SOURCE, RESTRICT_IMMUTABLE, 0, 128),
            SpaceNodeDesc::new_child(
                0,
                1,
                SPACE_KIND_EXTERNAL_IO | SPACE_KIND_SOURCE | SPACE_KIND_SINK,
                RESTRICT_PINNED,
                0,
                128,
            ),
        ];
        let mut map = LiminalSpaceMap::from_nodes(test_topo_digest(), 0, &nodes).unwrap();
        map.active_map_crc32 = 0x1111_2222;

        let pulses = [BoundaryPulse::zeroed(); MAX_COMPOSITE_SPACES];
        let conflict = BoundaryPulse {
            active_map_crc32: map.active_map_crc32,
            spine_state_crc32: 0x3333_4444,
            source_space_mask: (1 << 1) | (1 << 2),
            ..BoundaryPulse::zeroed()
        };
        let cfg = EgoSymmetryConfig::enabled(0xA11C_E505, 96);
        let req = propose_symmetry_break(&map, &pulses, &conflict, &cfg, test_delta_digest())
            .expect("must break conflict");

        assert_eq!(req.pull_space_mask, 1 << 1);
        assert_eq!(req.reject_space_mask, 1 << 2);
        assert_eq!(req.requested_scale_q7, 96);
        assert_eq!(req.trigger_code, PULSE_TRIGGER_SYMMETRY_BREAK);
    }

    #[test]
    fn test_exact_symmetry_flips_deterministically_with_ego_seed_hash() {
        // Two completely identical peer slots (same kind, restrict, weight, pressure).
        let nodes = [
            SpaceNodeDesc::new_root(SPACE_KIND_COMPOSITE | SPACE_KIND_SOURCE, 0, 128),
            SpaceNodeDesc::new_child(0, 1, SPACE_KIND_SOURCE, RESTRICT_IMMUTABLE, 0, 128),
            SpaceNodeDesc::new_child(0, 1, SPACE_KIND_SOURCE, RESTRICT_IMMUTABLE, 0, 128),
        ];
        let mut map = LiminalSpaceMap::from_nodes(test_topo_digest(), 0, &nodes).unwrap();
        map.active_map_crc32 = 0x5555_6666;
        let pulses = [BoundaryPulse::zeroed(); MAX_COMPOSITE_SPACES];
        let conflict = BoundaryPulse {
            active_map_crc32: map.active_map_crc32,
            spine_state_crc32: 0x7777_8888,
            source_space_mask: (1 << 1) | (1 << 2),
            ..BoundaryPulse::zeroed()
        };

        let mut saw_slot1_win = false;
        let mut saw_slot2_win = false;
        for seed in 1u32..=32 {
            let cfg = EgoSymmetryConfig::enabled(seed, 80);
            let r1 = propose_symmetry_break(&map, &pulses, &conflict, &cfg, test_delta_digest())
                .unwrap();
            let r2 = propose_symmetry_break(&map, &pulses, &conflict, &cfg, test_delta_digest())
                .unwrap();
            // Same seed is 100% deterministic.
            assert_eq!(r1, r2);
            assert!(r1.repulse_center_q7 > 0);
            if r1.pull_space_mask == (1 << 1) && r1.reject_space_mask == (1 << 2) {
                saw_slot1_win = true;
            } else if r1.pull_space_mask == (1 << 2) && r1.reject_space_mask == (1 << 1) {
                saw_slot2_win = true;
            }
        }
        // Varying `ego_seed_hash` deterministically flips the winner across identical slots.
        assert!(saw_slot1_win && saw_slot2_win);
    }
}
