// name: src/core/src/runtime/space_map.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Level 4 IEEE 802.3 CRC32 stamping and verification for [`LiminalSpaceMap`] and replay
//! digests for [`crate::liminal::BoundaryPulse`], keeping Level 0 (`liminal`) strictly
//! independent of Level 1 (`foundation::lut_crc32`).

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![warn(clippy::missing_errors_doc)]

use crate::foundation::compute_crc32_ieee;
use crate::liminal::{
    ActiveMapDigestDomain, CoreTopologyDigestDomain, DeltaDigestDomain, DomainDigest,
    LiminalSpaceMap, PublicBaseDigestDomain, SPACE_MAP_ACTIVE_PAYLOAD_MAX_BYTES,
    SPACE_MAP_PUBLIC_PREFIX_MAX_BYTES, SpaceMapError, SpineStateDigestDomain,
};
use crate::runtime::topology::CORE_TOPOLOGY;

/// Returns the domain-typed [`CoreTopologyDigestDomain`] for the active [`CORE_TOPOLOGY`].
#[inline(always)]
#[must_use]
pub const fn canonical_core_topology_digest() -> DomainDigest<CoreTopologyDigestDomain> {
    DomainDigest::from_computed_crc32(CORE_TOPOLOGY.topology_crc32)
}

/// Computes the normalized non-zero `public_base_crc32` strictly over the public prefix of `map`.
#[inline]
#[must_use]
pub fn compute_public_base_crc32(map: &LiminalSpaceMap) -> DomainDigest<PublicBaseDigestDomain> {
    let mut buf = [0u8; SPACE_MAP_PUBLIC_PREFIX_MAX_BYTES];
    let len = map.write_public_base_le_bytes(&mut buf);
    DomainDigest::from_computed_crc32(compute_crc32_ieee(&buf[..len]))
}

/// Computes the normalized non-zero `active_map_crc32` over the full active header and slots.
#[inline]
#[must_use]
pub fn compute_active_map_crc32(map: &LiminalSpaceMap) -> DomainDigest<ActiveMapDigestDomain> {
    let mut buf = [0u8; SPACE_MAP_ACTIVE_PAYLOAD_MAX_BYTES];
    let len = map.write_active_map_le_bytes(&mut buf);
    DomainDigest::from_computed_crc32(compute_crc32_ieee(&buf[..len]))
}

/// Validates structural invariants of `map` and stamps both `public_base_crc32` and
/// `active_map_crc32` in canonical order (`public_base_crc32` first because `active_map_crc32`
/// covers `public_base_crc32`).
///
/// # Errors
/// Returns [`SpaceMapError`] if `map` fails [`LiminalSpaceMap::validate_structure`].
#[inline]
pub fn stamp_space_map_crc32(
    map: &mut LiminalSpaceMap,
) -> Result<
    (
        DomainDigest<PublicBaseDigestDomain>,
        DomainDigest<ActiveMapDigestDomain>,
    ),
    SpaceMapError,
> {
    map.validate_structure()?;
    let public_digest = compute_public_base_crc32(map);
    map.public_base_crc32 = public_digest.raw();
    let active_digest = compute_active_map_crc32(map);
    map.active_map_crc32 = active_digest.raw();
    Ok((public_digest, active_digest))
}

/// Validates structural invariants and verifies that both `public_base_crc32` and
/// `active_map_crc32` are non-zero and match recomputed canonical checksums.
///
/// # Errors
/// Returns [`SpaceMapError::UnstampedDigest`] when either CRC32 is `0`,
/// [`SpaceMapError::DigestMismatch`] on checksum mismatch, or any structural [`SpaceMapError`].
#[inline]
pub fn verify_space_map_crc32(
    map: &LiminalSpaceMap,
) -> Result<
    (
        DomainDigest<PublicBaseDigestDomain>,
        DomainDigest<ActiveMapDigestDomain>,
    ),
    SpaceMapError,
> {
    map.validate_structure()?;
    let Some(stored_public) = map.public_base_digest() else {
        return Err(SpaceMapError::UnstampedDigest);
    };
    let Some(stored_active) = map.active_map_digest() else {
        return Err(SpaceMapError::UnstampedDigest);
    };
    let expected_public = compute_public_base_crc32(map);
    if stored_public != expected_public {
        return Err(SpaceMapError::DigestMismatch);
    }
    let expected_active = compute_active_map_crc32(map);
    if stored_active != expected_active {
        return Err(SpaceMapError::DigestMismatch);
    }
    Ok((stored_public, stored_active))
}

/// Computes a normalized non-zero [`SpineStateDigestDomain`] over canonical Spine state bytes.
#[inline]
#[must_use]
pub fn compute_spine_state_digest(bytes: &[u8]) -> DomainDigest<SpineStateDigestDomain> {
    DomainDigest::from_computed_crc32(compute_crc32_ieee(bytes))
}

/// Computes a normalized non-zero [`DeltaDigestDomain`] over canonical delta payload bytes.
#[inline]
#[must_use]
pub fn compute_delta_digest(bytes: &[u8]) -> DomainDigest<DeltaDigestDomain> {
    DomainDigest::from_computed_crc32(compute_crc32_ieee(bytes))
}

#[cfg(test)]
mod tests {
    use core::mem::{align_of, offset_of, size_of};

    use super::*;
    use crate::foundation::Pod;
    use crate::liminal::{
        AttributionTag, BoundaryPulse, CUT_ORIGIN_FROM_BOUNDARY, CUT_ORIGIN_FROM_DELTA,
        CUT_PHASE_ACTIVE, CUT_REGION_EXTERIOR, CUT_REGION_UNMARKED, DeclaredRestrict,
        EffectiveRestrict, EgoRescopeRequest, PULSE_FLAG_CONFLICT_UNRESOLVED,
        PULSE_FLAG_ENVELOPE_CLIPPED, PULSE_FLAG_EXCESS_VETO, PULSE_FLAG_EXTERIOR_ALERT,
        PULSE_FLAG_INTERVENED, PULSE_FLAG_OBSERVED, PULSE_TRIGGER_SYMMETRY_BREAK,
        RESTRICT_EPHEMERAL, RESTRICT_IMMUTABLE, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS,
        RESTRICT_PINNED, RESTRICT_PRIVATE_DEFAULT, SPACE_KIND_COMPOSITE, SPACE_KIND_EXTERNAL_IO,
        SPACE_KIND_MUTABLE, SPACE_KIND_NEURAL, SPACE_KIND_SINK, SPACE_KIND_SOURCE,
        SPACE_MAP_FLAG_EPHEMERAL_LAUNCH, SPACE_MAP_FLAG_HAS_LOCAL_OVERLAY, ScopedCut,
        SpaceNodeDesc, TaintRestrict, apply_envelope_clip, evaluate_spine_boundary,
        project_pulse_for_external_io, propose_ego_rescope, unpack_cut_origin, unpack_cut_phase,
        unpack_cut_region,
    };

    /// Builds the canonical 5-node composite map:
    /// - `0`: `answer` (composite root, public)
    /// - `1`: `llm` (neural source+sink, public)
    /// - `2`: `history_base` (`.lmnkd`, immutable + pinned, public)
    /// - `3`: `web_search` (external I/O source+sink, public)
    /// - `4`: `history_local` (`.lmnkl`, mutable private overlay over slot `2`, local suffix)
    fn build_canonical_five_node_map() -> LiminalSpaceMap {
        let nodes = [
            SpaceNodeDesc::new_root(
                SPACE_KIND_COMPOSITE | SPACE_KIND_SOURCE | SPACE_KIND_SINK,
                0,
                128,
            ),
            SpaceNodeDesc::new_child(
                0,
                1,
                SPACE_KIND_NEURAL | SPACE_KIND_SOURCE | SPACE_KIND_SINK,
                0,
                0,
                128,
            ),
            SpaceNodeDesc::new_child(
                0,
                1,
                SPACE_KIND_SOURCE,
                RESTRICT_IMMUTABLE | RESTRICT_PINNED,
                0,
                128,
            ),
            SpaceNodeDesc::new_child(
                0,
                1,
                SPACE_KIND_EXTERNAL_IO | SPACE_KIND_SOURCE | SPACE_KIND_SINK,
                0,
                0,
                96,
            ),
            SpaceNodeDesc::new_private_child(
                0,
                1,
                SPACE_KIND_SOURCE | SPACE_KIND_SINK | SPACE_KIND_MUTABLE,
                0,
                3, // 1-based reference to slot 2 (`history_base`)
                128,
            ),
        ];
        let mut map =
            LiminalSpaceMap::from_nodes(canonical_core_topology_digest(), 0, &nodes).unwrap();
        let (pub_d, act_d) = stamp_space_map_crc32(&mut map).unwrap();
        assert_eq!(map.public_base_crc32, pub_d.raw());
        assert_eq!(map.active_map_crc32, act_d.raw());
        map
    }

    #[test]
    fn test_layout_pod_and_all_zero_fail_closed() {
        assert_eq!(size_of::<SpaceNodeDesc>(), 6);
        assert_eq!(align_of::<SpaceNodeDesc>(), 1);
        assert_eq!(size_of::<LiminalSpaceMap>(), 128);
        assert_eq!(align_of::<LiminalSpaceMap>(), 64);
        assert_eq!(offset_of!(LiminalSpaceMap, nodes), 32);

        assert_eq!(size_of::<BoundaryPulse>(), 64);
        assert_eq!(align_of::<BoundaryPulse>(), 64);
        assert_eq!(offset_of!(BoundaryPulse, pressure_delta_q15), 26);
        assert_eq!(offset_of!(BoundaryPulse, partition), 32);
        assert_eq!(offset_of!(BoundaryPulse, cut_state_code), 48);
        assert_eq!(offset_of!(BoundaryPulse, reserved), 62);

        let zero_map = LiminalSpaceMap::zeroed();
        assert_eq!(
            zero_map.validate_structure(),
            Err(SpaceMapError::InvalidMagic)
        );
        assert_eq!(
            verify_space_map_crc32(&zero_map),
            Err(SpaceMapError::InvalidMagic)
        );
        assert_eq!(zero_map.as_bytes().len(), 128);

        let zero_pulse = BoundaryPulse::zeroed();
        assert!(zero_pulse.is_inert());
        assert_eq!(zero_pulse.taint_restrict().raw(), 0);
        assert_eq!(zero_pulse.active_map_digest(), None);
        assert_eq!(zero_pulse.as_bytes().len(), 64);

        fn assert_pod<T: Pod>() {}
        assert_pod::<SpaceNodeDesc>();
        assert_pod::<LiminalSpaceMap>();
        assert_pod::<BoundaryPulse>();
    }

    #[test]
    fn test_flat_tree_prefix_suffix_and_conflict_validation() {
        let map = build_canonical_five_node_map();
        assert_eq!(map.space_count, 5);
        assert_eq!(map.public_count, 4);
        assert_eq!(map.pinned_space_mask, 1 << 2);
        assert_eq!(map.local_space_mask, 1 << 4);
        assert_eq!(map.map_flags, SPACE_MAP_FLAG_HAS_LOCAL_OVERLAY);
        assert!(verify_space_map_crc32(&map).is_ok());

        // 1. Cycle / parent_idx >= self_idx rejected.
        let mut bad_order = map;
        bad_order.nodes[1].parent_idx_plus1 = 3; // slot 1 pointing to slot 2
        assert_eq!(
            bad_order.validate_structure(),
            Err(SpaceMapError::InvalidParentOrder)
        );

        // 2. Local slot placed before a public slot rejected.
        let bad_prefix_nodes = [
            SpaceNodeDesc::new_root(SPACE_KIND_COMPOSITE, 0, 128),
            SpaceNodeDesc::new_private_child(
                0,
                1,
                SPACE_KIND_SOURCE | SPACE_KIND_MUTABLE,
                0,
                0,
                128,
            ),
            SpaceNodeDesc::new_child(0, 1, SPACE_KIND_SOURCE, 0, 0, 128),
        ];
        assert_eq!(
            LiminalSpaceMap::from_nodes(canonical_core_topology_digest(), 0, &bad_prefix_nodes),
            Err(SpaceMapError::PublicPrefixViolation)
        );

        // 3. Overlay pointing to non-IMMUTABLE public slot (slot 1 `llm`) rejected.
        let mut bad_overlay = map;
        bad_overlay.nodes[4].overlay_base_plus1 = 2; // slot 1 is not IMMUTABLE
        assert_eq!(
            bad_overlay.validate_structure(),
            Err(SpaceMapError::InvalidOverlayTarget)
        );

        // 4. MUTABLE + IMMUTABLE conflict rejected.
        let mut mut_imm = map;
        mut_imm.nodes[4].restrict_mask |= RESTRICT_IMMUTABLE;
        assert_eq!(
            mut_imm.validate_structure(),
            Err(SpaceMapError::MutableImmutableConflict)
        );

        // 5. Unknown restriction/kind bits rejected.
        let mut bad_bits = map;
        bad_bits.nodes[1].kind_flags |= 0x80;
        assert_eq!(
            bad_bits.validate_structure(),
            Err(SpaceMapError::UnknownFlags)
        );

        // 6. Non-zero trailing unused slot rejected.
        let mut bad_tail = map;
        bad_tail.nodes[5].initial_weight_q7 = 1;
        assert_eq!(
            bad_tail.validate_structure(),
            Err(SpaceMapError::NonZeroTrailingSlot)
        );
    }

    #[test]
    fn test_monotonic_downward_restrict_inheritance_and_negative_relaxation() {
        // Explicit relaxation attempt in downward inheritance is rejected.
        let parent_eff = EffectiveRestrict::new(RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS).unwrap();
        let child_decl = DeclaredRestrict::new(RESTRICT_EPHEMERAL).unwrap();
        assert_eq!(
            EffectiveRestrict::inherit_downward(parent_eff, child_decl, RESTRICT_LOCAL_ONLY),
            Err(SpaceMapError::RestrictRelaxation)
        );

        // Valid monotonic OR inheritance preserves parent bits and adds child bits.
        let inherited = EffectiveRestrict::inherit_downward(parent_eff, child_decl, 0).unwrap();
        assert_eq!(
            inherited.raw(),
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS | RESTRICT_EPHEMERAL
        );

        // Flat map validation rejects a child that omits a parent's restriction bit.
        let relaxed_nodes = [
            SpaceNodeDesc::new_root(
                SPACE_KIND_COMPOSITE,
                RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
                128,
            ),
            SpaceNodeDesc::new_child(0, 1, SPACE_KIND_SOURCE, RESTRICT_LOCAL_ONLY, 0, 128),
        ];
        assert_eq!(
            LiminalSpaceMap::from_nodes(canonical_core_topology_digest(), 0, &relaxed_nodes),
            Err(SpaceMapError::RestrictRelaxation)
        );
    }

    #[test]
    fn test_upward_taint_isolation_no_egress_and_indirect_side_channel_block() {
        let map = build_canonical_five_node_map();
        let mut answer_pulse = BoundaryPulse::zeroed();
        answer_pulse.active_map_crc32 = map.active_map_crc32;
        answer_pulse.pulse_flags = PULSE_FLAG_OBSERVED;

        // Propagate immutable + pinned child (`history_base`, slot 2): must NOT taint upward.
        let base_eff = map.effective_restrict_at(2).unwrap();
        assert!(base_eff.contains(RESTRICT_IMMUTABLE | RESTRICT_PINNED));
        answer_pulse.propagate_child_taint(base_eff, TaintRestrict::empty());
        assert_eq!(answer_pulse.taint_restrict().raw(), 0);

        // Before local child folds in, clean `answer` pulse passes external I/O aperture.
        assert!(project_pulse_for_external_io(&map, 0, answer_pulse).is_some());

        // Local child (`history_local`, slot 4) is always invisible (`Unmarked`) to external I/O.
        let local_pulse = BoundaryPulse {
            pulse_flags: PULSE_FLAG_OBSERVED,
            taint_restrict_mask: RESTRICT_PRIVATE_DEFAULT,
            ..BoundaryPulse::zeroed()
        };
        assert!(project_pulse_for_external_io(&map, 4, local_pulse).is_none());

        // Propagate local child taint upward into `answer` pulse.
        let local_eff = map.effective_restrict_at(4).unwrap();
        answer_pulse.propagate_child_taint(local_eff, local_pulse.taint_restrict());
        assert!(answer_pulse.taint_restrict().contains(RESTRICT_LOCAL_ONLY));
        assert!(answer_pulse.taint_restrict().blocks_external_egress());

        // Static map slots `llm` (1) and `web_search` (3) remain completely untainted.
        assert!(
            !map.effective_restrict_at(1)
                .unwrap()
                .contains(RESTRICT_LOCAL_ONLY)
        );
        assert!(
            !map.effective_restrict_at(3)
                .unwrap()
                .contains(RESTRICT_NO_EGRESS)
        );
        assert!(map.nodes[3].is_external_sink());

        // Indirect side-channel protection: even though `answer` is in `0..public_count`, its
        // `NO_EGRESS`-tainted pulse is dropped to `None` (`Unmarked`) at external I/O aperture.
        assert!(project_pulse_for_external_io(&map, 0, answer_pulse).is_none());
    }

    #[test]
    fn test_detachable_private_space_and_ephemeral_public_base_crc32_invariance() {
        let attached = build_canonical_five_node_map();
        let (pub_attached, act_attached) = verify_space_map_crc32(&attached).unwrap();

        // Detach `history_local` (slot 4) -> pure 4-node public skeleton.
        let mut detached = attached.detach_local_spaces().unwrap();
        assert_eq!(detached.space_count, 4);
        assert_eq!(detached.public_count, 4);
        assert_eq!(detached.local_space_mask, 0);
        let (pub_detached, act_detached) = stamp_space_map_crc32(&mut detached).unwrap();
        assert!(verify_space_map_crc32(&detached).is_ok());

        // Ephemeral launch over the attached map.
        let mut ephemeral = attached.with_ephemeral_launch();
        assert_eq!(ephemeral.active_map_crc32, 0);
        assert_eq!(
            verify_space_map_crc32(&ephemeral),
            Err(SpaceMapError::UnstampedDigest)
        );
        let (pub_ephemeral, act_ephemeral) = stamp_space_map_crc32(&mut ephemeral).unwrap();
        assert!(verify_space_map_crc32(&ephemeral).is_ok());

        // `public_base_crc32` is 100% bit-identical across all three modes.
        assert_eq!(pub_attached, pub_detached);
        assert_eq!(pub_attached, pub_ephemeral);

        // `active_map_crc32` uniquely distinguishes each active configuration.
        assert_ne!(act_attached, act_detached);
        assert_ne!(act_attached, act_ephemeral);
        assert_ne!(act_detached, act_ephemeral);
    }

    #[test]
    fn test_ephemeral_launch_floor_inheritance_preserves_public_nodes() {
        let attached = build_canonical_five_node_map();
        let mut ephemeral = attached.with_ephemeral_launch();
        let (pub_e, act_e) = stamp_space_map_crc32(&mut ephemeral).unwrap();
        assert_eq!(ephemeral.public_base_crc32, pub_e.raw());
        assert_eq!(ephemeral.active_map_crc32, act_e.raw());

        assert_ne!(ephemeral.map_flags & SPACE_MAP_FLAG_EPHEMERAL_LAUNCH, 0);
        assert_ne!(ephemeral.root_restrict_floor & RESTRICT_EPHEMERAL, 0);

        // Every active slot (including `history_local` slot 4) inherits `RESTRICT_EPHEMERAL`.
        for slot in 0..(ephemeral.space_count as usize) {
            let eff = ephemeral.effective_restrict_at(slot).unwrap();
            assert!(eff.contains(RESTRICT_EPHEMERAL));
        }

        // Underlying `nodes[0..public_count]` are completely unmodified.
        assert_eq!(
            attached.nodes[..attached.public_count as usize],
            ephemeral.nodes[..ephemeral.public_count as usize]
        );
    }

    #[test]
    fn test_symbolic_demo_mode1_pure_spine_conflict_and_ood() {
        let map = build_canonical_five_node_map();
        let base_pulse = BoundaryPulse {
            epoch_id: 1,
            active_map_crc32: map.active_map_crc32,
            spine_state_crc32: compute_spine_state_digest(b"db=10h|web=9h").raw(),
            source_space_mask: (1 << 2) | (1 << 3),
            pressure_q15: 24_576,
            pressure_delta_q15: 6_400,
            ..BoundaryPulse::zeroed()
        };

        // Symmetric conflict (DB 10h vs Web 9h): Exterior (`BoundaryViolation`), not Grounded.
        match evaluate_spine_boundary(base_pulse, true, 96, 12) {
            ScopedCut::Exterior(violation) => {
                let p = violation.as_ref();
                assert_ne!(p.pulse_flags & PULSE_FLAG_CONFLICT_UNRESOLVED, 0);
                assert_ne!(p.pulse_flags & PULSE_FLAG_EXTERIOR_ALERT, 0);
                assert_eq!(
                    unpack_cut_origin(p.cut_state_code),
                    CUT_ORIGIN_FROM_BOUNDARY
                );
                assert_eq!(unpack_cut_region(p.cut_state_code), CUT_REGION_EXTERIOR);
                assert_eq!(p.attribution_tag, AttributionTag::LIMINAL_SYSTEM.raw());
            }
            _ => panic!("expected BoundaryViolation Exterior on symmetric conflict"),
        }

        // OOD non-observation: cleanly classified as `Unmarked`.
        match evaluate_spine_boundary(base_pulse, false, 0, 12) {
            ScopedCut::Unmarked(unmarked) => {
                let p = unmarked.as_ref();
                assert_eq!(p.pulse_flags & PULSE_FLAG_OBSERVED, 0);
                assert_eq!(unpack_cut_region(p.cut_state_code), CUT_REGION_UNMARKED);
            }
            _ => panic!("expected Unmarked on OOD non-observation"),
        }
    }

    #[test]
    fn test_symbolic_demo_mode2_ego_rescope_and_deterministic_replay() {
        let map = build_canonical_five_node_map();
        let spine_digest = compute_spine_state_digest(b"db=10h|web=9h");
        let delta_digest = compute_delta_digest(b"pull=db|reject=web|repulse_center=64");
        let base_pulse = BoundaryPulse {
            epoch_id: 7,
            active_map_crc32: map.active_map_crc32,
            spine_state_crc32: spine_digest.raw(),
            source_space_mask: (1 << 2) | (1 << 3),
            pressure_q15: 24_576,
            pressure_delta_q15: 4_096,
            ..BoundaryPulse::zeroed()
        };

        let run_once = || {
            let conflict = match evaluate_spine_boundary(base_pulse, true, 96, 12) {
                ScopedCut::Exterior(v) => v.into_active(),
                _ => panic!("expected Exterior conflict"),
            };
            let req = EgoRescopeRequest {
                pull_space_mask: 1 << 2,   // pull DB (`history_base`)
                reject_space_mask: 1 << 3, // reject Web (`web_search`)
                repulse_center_q7: 64,
                requested_scale_q7: 80,
                trigger_code: PULSE_TRIGGER_SYMMETRY_BREAK,
                ego_seed_hash: 0xA11C_E505,
                delta_digest,
            };
            propose_ego_rescope(conflict, req).into_active()
        };

        let active_a = run_once();
        let active_b = run_once();
        let p = active_a.as_ref();

        // Bit-identical replay across all digests and masks.
        assert_eq!(active_a.into_inner(), active_b.into_inner());
        assert_eq!(p.attribution_tag, AttributionTag::LIMINAL_EGO.raw());
        assert_eq!(p.pull_space_mask, 1 << 2);
        assert_eq!(p.reject_space_mask, 1 << 3);
        assert_eq!(unpack_cut_origin(p.cut_state_code), CUT_ORIGIN_FROM_DELTA);
        assert_eq!(unpack_cut_region(p.cut_state_code), CUT_REGION_EXTERIOR);
        assert_eq!(unpack_cut_phase(p.cut_state_code), CUT_PHASE_ACTIVE);
        assert_ne!(p.pulse_flags & PULSE_FLAG_INTERVENED, 0);
        // Rejected `web_search` remains explicitly `Exterior`, never spoofed as `Unmarked`.
        assert_ne!(p.pulse_flags & PULSE_FLAG_EXTERIOR_ALERT, 0);
        assert_eq!(p.spine_state_digest(), Some(spine_digest));
        assert_eq!(p.delta_digest(), Some(delta_digest));
    }

    #[test]
    fn test_symbolic_demo_mode3_envelope_clip_and_pinned_veto() {
        let map = build_canonical_five_node_map();
        let base_pulse = BoundaryPulse {
            epoch_id: 9,
            active_map_crc32: map.active_map_crc32,
            spine_state_crc32: compute_spine_state_digest(b"overload").raw(),
            source_space_mask: (1 << 2) | (1 << 3),
            pressure_q15: 31_000,
            pressure_delta_q15: 9_000,
            ..BoundaryPulse::zeroed()
        };

        let conflict = match evaluate_spine_boundary(base_pulse, true, 110, 12) {
            ScopedCut::Exterior(v) => v.into_active(),
            _ => panic!("expected Exterior conflict"),
        };

        // Ego attempts to reject pinned slot 2 (`history_base`) AND unpinned slot 3 (`web_search`)
        // with excessive scale `120` while Envelope caps scale to `24`.
        let proposal = propose_ego_rescope(
            conflict,
            EgoRescopeRequest {
                pull_space_mask: 1 << 1,
                reject_space_mask: (1 << 2) | (1 << 3),
                repulse_center_q7: 96,
                requested_scale_q7: 120,
                trigger_code: PULSE_TRIGGER_SYMMETRY_BREAK,
                ego_seed_hash: 0xDEAD_BEEF,
                delta_digest: compute_delta_digest(b"attempt_pinned_reject"),
            },
        );
        let clamped = apply_envelope_clip(&map, proposal, 24);
        let p = clamped.as_ref();

        // Slot 2 (`RESTRICT_PINNED`) is vetoed; unpinned slot 3 stays rejected.
        assert_eq!(p.envelope_vetoed_mask, 1 << 2);
        assert_eq!(p.reject_space_mask, 1 << 3);
        assert_eq!(p.pull_space_mask, 1 << 1);
        assert_eq!(p.requested_scale_q7, 120);
        assert_eq!(p.applied_scale_q7, 24);
        assert!(p.applied_scale_q7 < p.requested_scale_q7);
        assert_ne!(p.pulse_flags & PULSE_FLAG_ENVELOPE_CLIPPED, 0);
        assert_ne!(p.pulse_flags & PULSE_FLAG_EXCESS_VETO, 0);
    }
}
