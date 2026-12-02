// name: src/core/src/runtime/tests/gateway_and_horizon.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Gateway orchestration, KV cache, and latent horizon tests.

use super::*;

#[test]
fn epistemic_horizon_separates_liminal_from_internal_conflict_branchlessly() {
    let f0 = ObjectiveFact::new([0i8; MAX_ATTENTION_HEADS], 1.5, 0x0001_0000, 101);
    let f1 = ObjectiveFact::new([20i8; MAX_ATTENTION_HEADS], 1.5, 0x0002_0000, 102);
    let nodes = [f0, f1];

    let mut coupling = RelativeCouplingMatrix::<2>::new();
    coupling.set_symmetric(0, 1, -120);

    // 1. Inside memory horizon and aligned with perspective #0 -> KnownCoherent.
    let q_coherent = [0u64; NUM_STIGMERGIC_GRANULES];
    let (frame_coh, horizon_coh) = ObjectiveFact::synthesize_slice_relative_gateway(
        &nodes,
        coupling.row(0),
        &q_coherent,
        0.35,
    );
    assert_eq!(horizon_coh.regime(), EpistemicRegime::KnownCoherent);
    assert_eq!(horizon_coh.horizon_gate, 1.0);
    assert_eq!(horizon_coh.dominant_anchor_id, 101);
    assert!(frame_coh.effective_energy > 0.5);
    assert!(!frame_coh.is_repulsed());

    // 2. Inside memory horizon yet matching opposing node #1 from perspective #0 -> InternalConflict.
    let q_conflict = load_q7_words_64(&[20i8; MAX_ATTENTION_HEADS]);
    let (frame_conf, horizon_conf) = ObjectiveFact::synthesize_slice_relative_gateway(
        &nodes,
        coupling.row(0),
        &q_conflict,
        0.35,
    );
    assert_eq!(horizon_conf.regime(), EpistemicRegime::InternalConflict);
    assert_eq!(horizon_conf.horizon_gate, 1.0);
    assert_eq!(horizon_conf.opposing_anchor_id, 102);
    assert!(frame_conf.is_repulsed());
    assert!(frame_conf.effective_energy > 0.0);

    // 3. Outside carved memory cut (orthogonal to all memory nodes) -> Liminal zeroes output cleanly.
    let q_outside = load_q7_words_64(&[-64i8; MAX_ATTENTION_HEADS]);
    let (frame_liminal, horizon_liminal) =
        ObjectiveFact::synthesize_slice_relative_gateway(&nodes, coupling.row(0), &q_outside, 0.35);
    assert_eq!(horizon_liminal.regime(), EpistemicRegime::Liminal);
    assert_eq!(horizon_liminal.horizon_gate, 0.0);
    assert_eq!(frame_liminal.effective_energy, 0.0);
    assert_eq!(
        frame_liminal.phase_words_ref(),
        &[0u64; NUM_STIGMERGIC_GRANULES]
    );
    assert_eq!(frame_liminal.mean_phase_tag_q7, 0);
}

#[test]
fn relative_coupling_flips_repulsion_by_active_perspective_across_ten_nodes() {
    let mut nodes = [PhaseAnchorRecord::new_empty(0, ATTRACTOR_SLOT_KNOWLEDGE, 0); 10];
    let mut idx = 0usize;
    while idx < nodes.len() {
        let mut rec = PhaseAnchorRecord::new_empty(
            (idx as u32) + 1,
            ATTRACTOR_SLOT_KNOWLEDGE,
            0x0010_0000 + ((idx as u64) << 12),
        );
        let q7 = ((idx as i32) * 24 - 108) as i8;
        rec.phase_profile = [q7; MAX_ATTENTION_HEADS];
        rec.sample_count = 8;
        rec.phase_gravity_mass = 1.25;
        rec.stamp_crc32();
        nodes[idx] = rec;
        idx += 1;
    }

    // 10-node relative graph: when belonging to node #2, node #1 is mutually opposing (and vice versa).
    let mut matrix = RelativeCouplingMatrix::<10>::new();
    matrix.reinforce_relation_branchless(1, 2, true, 120);
    assert_eq!(matrix.row(2)[1], -120);
    assert_eq!(matrix.row(1)[2], -120);
    assert_eq!(matrix.row(2)[2], 127);

    let q_node1 = load_q7_words_64(&nodes[1].phase_profile);
    let q_node2 = load_q7_words_64(&nodes[2].phase_profile);

    // Perspective #2 treats node #1 as opposing (`ACTION_MODE_PHASE_REPULSE`), while #2 itself stays attractive.
    let (frame_from_2_on_1, hor_2_on_1) =
        PhaseAnchorRecord::synthesize_slice_relative_gateway(&nodes, matrix.row(2), &q_node1, 0.40);
    assert_eq!(hor_2_on_1.regime(), EpistemicRegime::InternalConflict);
    assert_eq!(hor_2_on_1.opposing_anchor_id, nodes[1].anchor_id);
    assert_ne!(
        frame_from_2_on_1.action_mode_flags & ACTION_MODE_PHASE_REPULSE,
        0
    );

    // Switching active perspective to #1 flips roles with zero code change: #1 becomes coherent, #2 opposes.
    let (frame_from_1_on_1, hor_1_on_1) =
        PhaseAnchorRecord::synthesize_slice_relative_gateway(&nodes, matrix.row(1), &q_node1, 0.40);
    assert_eq!(hor_1_on_1.regime(), EpistemicRegime::KnownCoherent);
    assert_eq!(hor_1_on_1.dominant_anchor_id, nodes[1].anchor_id);
    assert_eq!(
        frame_from_1_on_1.action_mode_flags & ACTION_MODE_PHASE_REPULSE,
        0
    );

    let (frame_from_1_on_2, hor_1_on_2) =
        PhaseAnchorRecord::synthesize_slice_relative_gateway(&nodes, matrix.row(1), &q_node2, 0.40);
    assert_eq!(hor_1_on_2.regime(), EpistemicRegime::InternalConflict);
    assert_eq!(hor_1_on_2.opposing_anchor_id, nodes[2].anchor_id);
    assert_ne!(
        frame_from_1_on_2.action_mode_flags & ACTION_MODE_PHASE_REPULSE,
        0
    );
}

#[test]
fn liminal_supertrait_aperture_shifting_and_mermaid_self_introspection() {
    // 1. Verify type-level cognitive aperture and unobserved lacuna complement hierarchy.
    assert_eq!(
        <SystemConstraint<()> as SystemConstraintSignal>::SYSTEM_APERTURE_MASK,
        THRESHOLD_SYSTEM_CONSTRAINT
    );
    assert_eq!(
        <SystemConstraint<()> as SystemConstraintSignal>::SYSTEM_UNOBSERVED_LACUNA_MASK,
        !THRESHOLD_SYSTEM_CONSTRAINT
    );
    assert_eq!(
        <ObjectiveFact<[i8; MAX_ATTENTION_HEADS]> as ObjectiveFactSignal>::FACT_APERTURE_MASK,
        THRESHOLD_OBJECTIVE_FACT
    );
    assert_eq!(
        <ObjectiveFact<[i8; MAX_ATTENTION_HEADS]> as ObjectiveFactSignal>::FACT_UNOBSERVED_LACUNA_MASK,
        !THRESHOLD_OBJECTIVE_FACT
    );
    assert_eq!(
        <SubjectivePersona<[i8; MAX_ATTENTION_HEADS]> as SubjectivePersonaSignal>::PERSONA_APERTURE_MASK,
        THRESHOLD_SUBJECTIVE_PERSONA
    );
    assert_eq!(
        <SubjectivePersona<[i8; MAX_ATTENTION_HEADS]> as SubjectivePersonaSignal>::PERSONA_UNOBSERVED_LACUNA_MASK,
        !THRESHOLD_SUBJECTIVE_PERSONA
    );
    assert_eq!(
        <ContradictionGuard as ContradictionGuardSignal>::GUARD_APERTURE_MASK,
        THRESHOLD_CONTRADICTION_GUARD
    );
    assert_eq!(
        <ContradictionGuard as ContradictionGuardSignal>::GUARD_UNOBSERVED_LACUNA_MASK,
        !THRESHOLD_CONTRADICTION_GUARD
    );
    assert_eq!(
        <EpistemicHorizonReading as ManifoldGatewaySignal>::GATEWAY_APERTURE_MASK,
        THRESHOLD_MANIFOLD_GATEWAY
    );
    assert_eq!(
        <EpistemicHorizonReading as ManifoldGatewaySignal>::GATEWAY_UNOBSERVED_LACUNA_MASK,
        !THRESHOLD_MANIFOLD_GATEWAY
    );
    assert_eq!(
        <crate::stigmergy::substrate::StigmergicSubstrate as StigmergicSubstrateOps>::HUB_APERTURE_MASK,
        THRESHOLD_STIGMERGY_WIDE
    );
    assert_eq!(
        <crate::stigmergy::substrate::StigmergicSubstrate as StigmergicSubstrateOps>::HUB_UNOBSERVED_LACUNA_MASK,
        !THRESHOLD_STIGMERGY_WIDE
    );

    let substrate = crate::stigmergy::substrate::StigmergicSubstrate::default();
    let (cog_bits, ext_bits) = substrate.inspect_substrate_horizon_partition(0x8000_0003);
    assert_eq!(cog_bits, 0x0000_0003);
    assert_eq!(ext_bits, 0x8000_0000);

    // 2. Verify LiminalThresholdState shifts Persona toward Liminal under DecomposePeel + InternalConflict
    //    while widening ObjectiveFact and ContradictionGuard.
    let mut field = LiminalThresholdState::new();
    let init_f1 = field.threshold_floor_q7[1];
    let init_p2 = field.threshold_floor_q7[2];
    let init_g3 = field.threshold_floor_q7[3];
    let init_gain_f1 = field.aperture_gain_q7[1];
    let init_gain_g3 = field.aperture_gain_q7[3];

    let mut peel_ledger = CognitiveTrajectoryLedger::default();
    for _ in 0..4 {
        peel_ledger.push_step(CognitiveStepOp::pack(
            StigmergicScaleGranularity::CellTrail,
            CognitiveOpKind::DecomposePeel,
            6,
        ));
    }
    let conflict_horizon = EpistemicHorizonReading {
        total_memory_support: 1.5,
        peak_positive_affinity: 0.75,
        internal_conflict_energy: 0.90,
        horizon_gate: 1.0,
        conflict_severity: 0.78,
        dominant_anchor_id: 1,
        opposing_anchor_id: 2,
        regime_code: EpistemicRegime::InternalConflict as u8,
        reserved_align: [0; 3],
    };
    field.adapt_from_circuit_branchless(&peel_ledger, &conflict_horizon);
    assert!(field.threshold_floor_q7[2] > init_p2);
    assert!(field.threshold_floor_q7[1] < init_f1);
    assert!(field.threshold_floor_q7[3] < init_g3);
    assert!(field.aperture_gain_q7[1] > init_gain_f1);
    assert!(field.aperture_gain_q7[3] > init_gain_g3);
    assert_eq!(field.adaptation_epochs, 1);

    // 3. Verify SynthesizeFuse widens RelativeCoupling under coherent horizon.
    let init_rel6 = field.threshold_floor_q7[6];
    let mut fuse_ledger = CognitiveTrajectoryLedger::default();
    for _ in 0..4 {
        fuse_ledger.push_step(CognitiveStepOp::pack(
            StigmergicScaleGranularity::MacroCoalition,
            CognitiveOpKind::SynthesizeFuse,
            6,
        ));
    }
    let coherent_horizon = EpistemicHorizonReading {
        total_memory_support: 1.8,
        peak_positive_affinity: 0.92,
        internal_conflict_energy: 0.0,
        horizon_gate: 1.0,
        conflict_severity: 0.0,
        dominant_anchor_id: 1,
        opposing_anchor_id: 0,
        regime_code: EpistemicRegime::KnownCoherent as u8,
        reserved_align: [0; 3],
    };
    field.adapt_from_circuit_branchless(&fuse_ledger, &coherent_horizon);
    assert!(field.threshold_floor_q7[6] < init_rel6);
    assert_eq!(field.adaptation_epochs, 2);

    // 4. Verify zero-alloc #![no_std] Mermaid flowchart generation captures live state cleanly.
    let snap = LiminalTopologyTelemetrySnapshot::capture(&field, &conflict_horizon, 4, 1);
    let mut primitives = CorePrimitiveState::new();
    primitives.liminal = field;
    let empty_overlap = OverlapDiscoveryReport::default();
    let mut buf = [0u8; 2048];
    let len = snap.format_core_topology_mermaid(&primitives, None, &empty_overlap, &mut buf);
    let diagram = core::str::from_utf8(&buf[..len]).expect("valid utf8 mermaid");
    assert!(diagram.starts_with("flowchart TD\n"));
    assert!(diagram.contains("Liminal"));
    assert!(diagram.contains("ManifoldGatewaySignal"));
    assert!(diagram.contains("L2_Substrate"));
    assert!(diagram.contains("Anchors:4"));
    assert!(diagram.contains("Daughters:1"));
}

#[test]
fn fractal_relative_node_self_similarity_across_trail_anchor_and_nested_arrays() {
    let mut t0 = PointerTrail {
        target_anchor_id: 10,
        stigmergic_density: 1.5,
        ..Default::default()
    };
    t0.accumulated_phase_delta = [0i8; MAX_ATTENTION_HEADS];

    let mut t1 = PointerTrail {
        target_anchor_id: 20,
        stigmergic_density: 2.0,
        ..Default::default()
    };
    t1.accumulated_phase_delta = [48i8; MAX_ATTENTION_HEADS];

    // Fixed-size array [Trail; 2] and nested [[Trail; 2]; 2] act as self-similar RelativeAttractorNodes.
    let pair_a = [t0, t0];
    let pair_b = [t1, t1];
    let nested = [pair_a, pair_b];
    assert!(nested.relative_energy() > 6.5);
    assert_eq!(nested[1].relative_anchor_id(), 20);

    let mut coupling = RelativeCouplingMatrix::<2>::new();
    coupling.set_symmetric(0, 1, -120);
    let q_t1 = load_q7_words_64(&t1.accumulated_phase_delta);
    let (frame_nested, horizon_nested) = <[PointerTrail; 2]>::synthesize_slice_relative_gateway(
        &nested,
        coupling.row(0),
        &q_t1,
        0.35,
    );
    assert_eq!(horizon_nested.regime(), EpistemicRegime::InternalConflict);
    assert_eq!(horizon_nested.opposing_anchor_id, 20);
    assert!(frame_nested.is_repulsed());

    // Heterogeneous pair (ObjectiveFact, SubjectivePersona) implements RelativeAttractorNode directly.
    let fact = ObjectiveFact::new([0i8; MAX_ATTENTION_HEADS], 1.2, 0x0010_0000, 31);
    let persona = SubjectivePersona::new([12i8; MAX_ATTENTION_HEADS], 2.5, 0x0020_0000, 32);
    let hetero = (fact, persona);
    assert!((hetero.relative_energy() - 3.7).abs() < 1e-5);
    assert_eq!(hetero.relative_anchor_id(), 32);
}

#[test]
fn stigmergic_overlap_discovery_and_core_stack_feedback() {
    // Two attractors with mixed per-granule profiles:
    // - Granules 0..4 share phase `16` -> overlap core (`overlap == 2`)
    // - Granule 4 covers only node A (`24`) -> overlap fringe (`overlap == 1`)
    // - Granules 5..8 are orthogonal (`-100` vs `+100`), leaving a window around `0..100`
    let mut phases_a = [16i8; MAX_ATTENTION_HEADS];
    let mut phases_b = [16i8; MAX_ATTENTION_HEADS];
    for h in 32..40 {
        phases_a[h] = 24;
        phases_b[h] = -96;
    }
    for h in 40..64 {
        phases_a[h] = -100;
        phases_b[h] = 100;
    }
    let nodes = [
        ObjectiveFact::new(phases_a, 1.5, 0x1000, 101),
        ObjectiveFact::new(phases_b, 1.4, 0x2000, 102),
    ];

    let mut q_phases = [16i8; MAX_ATTENTION_HEADS];
    q_phases[32..40].fill(24);
    q_phases[40..64].fill(0);
    let query_w = load_q7_words_64(&q_phases);

    // Approximation noise pushes granule 6 (heads 48..56) to `40` outside both attractors (`-100`, `+100`)
    let mut drifted_phases = q_phases;
    drifted_phases[48..56].fill(40);
    let drifted_w = load_q7_words_64(&drifted_phases);

    let overlap =
        ObjectiveFact::<[PhaseQ7; MAX_ATTENTION_HEADS]>::evaluate_slice_overlap_and_discovery(
            &nodes, &query_w, &drifted_w, 0.70, 16,
        );
    assert_eq!(overlap.overlap_core_mask & 0x0F, 0x0F);
    assert_eq!(overlap.overlap_fringe_mask & (1 << 4), 1 << 4);
    assert_ne!(overlap.lacuna_exterior_mask & (1 << 6), 0);
    assert_eq!(overlap.discovery_triggered, 1);
    assert_ne!(overlap.discovery_excursion_mask & (1 << 6), 0);
    assert_eq!(overlap.discovery_granule_idx, 6);
    assert!(overlap.overlap_core_energy > overlap.overlap_fringe_energy);

    // Autonomous Core Primitive co-adaptation: Layer 1 noise discovery widens Layer 0 Fact aperture
    let mut primitives = CorePrimitiveState::new();
    let init_threshold_floor_fact = primitives.liminal.threshold_floor_q7[1];
    let init_tol_g0 = primitives.stigmergy.granule_noise_tolerance_q7[0];
    let ledger = CognitiveTrajectoryLedger::default();
    let horizon = EpistemicHorizonReading {
        total_memory_support: 1.5,
        peak_positive_affinity: 0.85,
        internal_conflict_energy: 0.0,
        horizon_gate: 1.0,
        conflict_severity: 0.0,
        dominant_anchor_id: 101,
        opposing_anchor_id: 0,
        regime_code: EpistemicRegime::KnownCoherent as u8,
        reserved_align: [0; 3],
    };
    primitives.adapt_layers_branchless(&ledger, &horizon, &overlap);
    assert!(primitives.liminal.threshold_floor_q7[1] < init_threshold_floor_fact);
    assert!(primitives.stigmergy.granule_noise_tolerance_q7[0] > init_tol_g0);
    assert_eq!(primitives.stigmergy.overlap_mask, overlap.overlap_core_mask);

    // Exploratory attractor birth annexes the exterior granule out of Liminal
    let mut c0 = PhaseAnchorRecord::default();
    let _ = c0.absorb_gateway_frame(&nodes[0].synthesize_gateway_frame());
    let mut c1 = PhaseAnchorRecord::default();
    let _ = c1.absorb_gateway_frame(&nodes[1].synthesize_gateway_frame());
    let mut anchors = [c0, c1, PhaseAnchorRecord::default()];
    let mut trail = PointerTrail::default();
    let (slot_idx, spawned_aid, did_nucleate) =
        PhaseAnchorRecord::nucleate_discovered_anchor_from_lacuna_64(
            &mut anchors,
            &overlap,
            &drifted_w,
            901,
            Some(&mut trail),
        );
    assert!(did_nucleate);
    assert_eq!(slot_idx, 2);
    assert_eq!(spawned_aid, 901);
    assert!(anchors[2].verify_integrity());

    let post_overlap = evaluate_stigmergic_overlap_and_discovery_words_64(
        &anchors, &query_w, &drifted_w, 0.70, 16,
    );
    // Granule 6 is no longer in the unobserved exterior because Anchor 2 now covers it.
    assert_eq!(post_overlap.lacuna_exterior_mask & (1 << 6), 0);

    // Verify zero-alloc Core Primitive Mermaid output
    let snap = LiminalTopologyTelemetrySnapshot::capture(&primitives.liminal, &horizon, 3, 1);
    let mut mermaid_buf = [0u8; 2048];
    let len = snap.format_core_topology_mermaid(&primitives, None, &overlap, &mut mermaid_buf);
    let txt = core::str::from_utf8(&mermaid_buf[..len]).expect("valid utf8 mermaid");
    assert!(txt.contains("Liminal"));
    assert!(txt.contains("StigmergicGranuleState"));
    assert!(txt.contains("Cross-Layer Feedback"));
}

#[test]
fn liminal_boundary_delta_and_ego_symmetry_driver() {
    // 1. Temporal boundary velocity, stationary fast-skip, outward expansion, and chatter detection
    let mut prev_l0 = LiminalThresholdState::new();
    let cur_same = prev_l0;
    let delta0 = LiminalBoundaryDelta::compute_branchless(
        &prev_l0,
        &cur_same,
        0b0000_0011,
        0b0000_0011,
        &LiminalBoundaryDelta::default(),
    );
    assert_eq!(delta0.kinetic_energy_q7, 0);
    assert_eq!(delta0.stationary_shortcut_ready, 1);
    assert_eq!(delta0.chattering_channel_mask, 0);

    let mut cur_expand = prev_l0;
    cur_expand.threshold_floor_q7[2] = cur_expand.threshold_floor_q7[2].saturating_sub(6);
    cur_expand.threshold_floor_q7[6] = cur_expand.threshold_floor_q7[6].saturating_sub(6);
    let delta1 = LiminalBoundaryDelta::compute_branchless(
        &prev_l0,
        &cur_expand,
        0b0000_0011,
        0b0000_0111,
        &delta0,
    );
    assert_eq!(delta1.stationary_shortcut_ready, 0);
    assert_eq!(delta1.expansion_dominant, 1);
    assert_eq!(delta1.granule_transition_mask, 0b0000_0100);
    assert_eq!(delta1.channel_floor_velocity_q7[2], -6);

    // Reverse sign on channel 2 -> chattering bit (1 << 2)
    prev_l0 = cur_expand;
    cur_expand.threshold_floor_q7[2] = cur_expand.threshold_floor_q7[2].saturating_add(5);
    let delta2 = LiminalBoundaryDelta::compute_branchless(
        &prev_l0,
        &cur_expand,
        0b0000_0111,
        0b0000_0111,
        &delta1,
    );
    assert_ne!(delta2.chattering_channel_mask & (1 << 2), 0);
    assert_eq!(delta2.phase_transition_pulse, 0);
    assert_eq!(delta2.chatter_potential_u8, 16);

    // Sustained multi-channel chattering integrates to fire a phase-transition pulse, then resets.
    let mut prev_osc = cur_expand;
    let mut d_osc = delta2;
    let mut fired_step = None;
    for step in 0..8 {
        let mut next_osc = prev_osc;
        let sign = if step % 2 == 0 { -6i8 } else { 6i8 };
        for floor in &mut next_osc.threshold_floor_q7[..4] {
            *floor = floor.saturating_add_signed(sign);
        }
        d_osc = LiminalBoundaryDelta::compute_branchless(
            &prev_osc,
            &next_osc,
            0b0000_0111,
            0b0000_0111,
            &d_osc,
        );
        prev_osc = next_osc;
        if d_osc.phase_transition_pulse != 0 {
            fired_step = Some(step);
            break;
        }
    }
    assert!(fired_step.is_some());
    let d_reset = LiminalBoundaryDelta::compute_branchless(
        &prev_osc,
        &prev_osc,
        0b0000_0111,
        0b0000_0111,
        &d_osc,
    );
    assert_eq!(d_reset.phase_transition_pulse, 0);
    assert_eq!(d_reset.chatter_potential_u8, 0);

    // 2. Permanent EgoSymmetryConfig deterministic seed & Mermaid introspection.
    let ego_off = EgoSymmetryConfig::disabled();
    assert!(!ego_off.is_enabled());
    let ego_a = EgoSymmetryConfig::enabled(0x1111_2222, 96);
    let ego_b = EgoSymmetryConfig::enabled(0x3333_4444, 96);
    assert!(ego_a.is_enabled());
    assert_ne!(ego_a.ego_seed_hash, ego_b.ego_seed_hash);

    let primitives = CorePrimitiveState::new();
    let overlap = OverlapDiscoveryReport {
        overlap_core_mask: 0x0F,
        lacuna_exterior_mask: 0xF0,
        ..Default::default()
    };
    let horizon = EpistemicHorizonReading {
        total_memory_support: 2.0,
        peak_positive_affinity: 0.9,
        horizon_gate: 1.0,
        dominant_anchor_id: 77,
        regime_code: EpistemicRegime::KnownCoherent as u8,
        ..Default::default()
    };
    let snap = LiminalTopologyTelemetrySnapshot::capture(&primitives.liminal, &horizon, 4, 1);
    let mut buf = [0u8; 2048];
    let len = snap.format_core_topology_mermaid(&primitives, Some(&ego_a), &overlap, &mut buf);
    let txt = core::str::from_utf8(&buf[..len]).expect("valid utf8 mermaid");
    assert!(txt.contains("Liminal"));
    assert!(txt.contains("StigmergicGranuleState"));
    assert!(txt.contains("EgoSymmetryConfig"));
}

#[test]
fn dynamic_trait_aperture_routing_and_fragmented_micro_ensemble() {
    let mut primitives = CorePrimitiveState::new();
    primitives.liminal.threshold_floor_q7[1] = 20;
    primitives.liminal.threshold_floor_q7[2] = 96;
    primitives.stigmergy.granule_pheromone_q7 = [56, 56, 56, 56, 12, 12, 12, 12];

    let fact = ObjectiveFact::new([24i8; MAX_ATTENTION_HEADS], 2.5, 0, 10);
    let persona = SubjectivePersona::new([-24i8; MAX_ATTENTION_HEADS], 2.0, 0, 20);

    let (fact_mask, _, _) = fact.resolve_dynamic_core_aperture(&primitives);
    let (pers_mask_narrow, _, _) = persona.resolve_dynamic_core_aperture(&primitives);
    assert_eq!(fact_mask, 0xFF);
    assert_eq!(pers_mask_narrow, 0x0F);

    // Lowering the Persona threshold floor widens Persona's dynamic cognitive aperture to all 8 granules.
    primitives.liminal.threshold_floor_q7[2] = 20;
    let (pers_mask_wide, _, _) = persona.resolve_dynamic_core_aperture(&primitives);
    assert_eq!(pers_mask_wide, 0xFF);

    let delta = LiminalBoundaryDelta::default();
    let horizon = EpistemicHorizonReading {
        total_memory_support: 1.5,
        horizon_gate: 1.0,
        regime_code: EpistemicRegime::KnownCoherent as u8,
        ..Default::default()
    };
    let overlap = OverlapDiscoveryReport {
        overlap_core_mask: 0x0F,
        ..Default::default()
    };
    let (paired, paired_w) =
        fact.combine_pair_with_core_layers(&persona, &primitives, &delta, &horizon, &overlap);
    assert!(paired.effective_energy > 0.0);
    assert_ne!(paired_w, [0u64; NUM_STIGMERGIC_GRANULES]);

    // Fragmented Micro-Ensemble: 4 fragments agree 4:0 on granules 0..6 and split 2:2 on granules 6..8.
    let mut p0 = [28i8; MAX_ATTENTION_HEADS];
    let mut p1 = [28i8; MAX_ATTENTION_HEADS];
    let mut p2 = [28i8; MAX_ATTENTION_HEADS];
    let mut p3 = [28i8; MAX_ATTENTION_HEADS];
    for h in 48..64 {
        p0[h] = 36;
        p1[h] = 36;
        p2[h] = -36;
        p3[h] = -36;
    }
    let frags = [
        ObjectiveFact::new(p0, 2.0, 0, 1),
        ObjectiveFact::new(p1, 2.0, 0, 2),
        ObjectiveFact::new(p2, 2.0, 0, 3),
        ObjectiveFact::new(p3, 2.0, 0, 4),
    ];

    let ens_primitives = CorePrimitiveState::new();
    let (ens_f, _, ens_rep) = ObjectiveFact::synthesize_fragment_ensemble_with_core_layers(
        &frags,
        &ens_primitives,
        &delta,
        &horizon,
        &overlap,
    );
    assert_eq!(ens_rep.active_fragment_count, 4);
    assert_eq!(ens_rep.quorum_agreed_granule_mask, 0x3F);
    assert_eq!(ens_rep.split_contested_granule_mask, 0xC0);
    assert_eq!(ens_rep.ego_tiebreak_granule_mask, 0x00);
    assert!(ens_rep.ensemble_diversity_gain > 1.0);
    assert!(ens_f.effective_energy > 0.0);
}
