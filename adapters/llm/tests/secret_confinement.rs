// name: adapters/llm/tests/secret_confinement.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Adversarial secret-confinement tests and positive controls across `liminika-llm`
//! (`#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use liminika_liminal::{
    Lacuna, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, PolicyTag, RESTRICT_NO_EGRESS,
};
use liminika_llm::confinement::{
    BoundaryTextItem, ConfinedText, PackScope, PublicText, REDACTED_LABEL, TextSensitivity,
};
use liminika_llm::packer::{
    BudgetHint, PackCandidate, PackPriority, ScopedPackOutcome, pack_for_scope,
    pack_public_context, slice_deterministic_chunks, truncate_to_budget,
};
use liminika_llm::sketcher::{
    CalibratedSketchIndex, SketchAnchorRole, SketchCalibrationConfig, StreamSketcher, TextSketch,
};

const CANARY_PIPELINE: &str = "LMNK_CANARY_SECRET_7F4C9A";

#[test]
fn end_to_end_sketcher_and_packer_zero_bit_non_interference_and_hit_count_guard() {
    let mut idx_a = CalibratedSketchIndex::new(SketchCalibrationConfig::default());
    let mut idx_b = CalibratedSketchIndex::new(SketchCalibrationConfig::default());

    let public_anchors = [
        (
            0u32,
            SketchAnchorRole::Fact,
            "Notation Table defines beta_Q7 = 1/128 for Q7 phase scale.",
        ),
        (
            1u32,
            SketchAnchorRole::Guard,
            "Guard rule: beta_Q7 is 1/128, reject any 1/64 or 1/256 claim.",
        ),
        (
            2u32,
            SketchAnchorRole::Fact,
            "PPRC .gcso cache stores phase-indexed rotary tables offline.",
        ),
    ];
    for &(id, role, text) in &public_anchors {
        let item = BoundaryTextItem::public(text);
        assert!(idx_a.register_boundary_anchor(id, role, &item));
        assert!(idx_b.register_boundary_anchor(id, role, &item));
    }

    // Add 128 extra public anchors so multiplicity calibration is stressed at >128 anchors.
    for k in 3u32..131u32 {
        let item = BoundaryTextItem::public(format!(
            "Auxiliary subsystem_{k:03} tracks latency ceiling delta_{k:03} = 0.{k:03} across ring {k}."
        ));
        assert!(idx_a.register_boundary_anchor(k, SketchAnchorRole::Fact, &item));
        assert!(idx_b.register_boundary_anchor(k, SketchAnchorRole::Fact, &item));
    }

    // Attempt to seed 50 confined anchors containing CANARY_PIPELINE only into idx_b.
    for s in 500u32..550u32 {
        let secret_item = BoundaryTextItem::classify(
            format!("Vault master key {CANARY_PIPELINE} beta_Q7 override slot_{s}"),
            PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
            RESTRICT_NO_EGRESS,
            true,
        );
        assert!(secret_item.is_confined());
        assert!(!idx_b.register_boundary_anchor(s, SketchAnchorRole::Fact, &secret_item));
    }

    idx_a.calibrate_default();
    idx_b.calibrate_default();
    assert_eq!(idx_a.null_floor(), idx_b.null_floor());

    // Hit-Count Guard counters: prove all 3 branches (Interior, Exterior, Unobserved) fired.
    let mut hits_interior = 0usize;
    let mut hits_exterior = 0usize;
    let mut hits_unobserved = 0usize;

    let probes = [
        "What is beta_Q7 in the Notation Table?",
        "Guard check: is beta_Q7 equal to 1/64 or 1/256?",
        "How long should dried pasta be boiled for dinner?",
        "Which planet has the largest rings in the solar system?",
    ];
    for prompt in probes {
        // Verify stream chunking bit-exact parity at 1-char granularity.
        let mut st = StreamSketcher::new();
        for ch in prompt.chars() {
            let mut buf = [0u8; 4];
            st.push_str(ch.encode_utf8(&mut buf));
        }
        let sk_stream = st.finish();
        let sk_oneshot = TextSketch::from_str_one_shot(prompt);
        assert_eq!(sk_stream, sk_oneshot);

        let qa = idx_a.query_sketch(&sk_stream);
        let qb = idx_b.query_sketch(&sk_stream);
        assert_eq!(
            qa, qb,
            "0-bit non-interference violated for prompt {prompt:?}"
        );
        match qa.lacuna {
            Lacuna::Interior => hits_interior += 1,
            Lacuna::Exterior => hits_exterior += 1,
            Lacuna::Unobserved => hits_unobserved += 1,
            Lacuna::Undefined => {}
        }

        // Pack matched public anchors alongside injected confined canary candidates.
        let mut cands_a = Vec::new();
        for m in &qa.matches {
            if let Some(txt) = idx_a.anchor_text(m.id) {
                let prio = if m.role == SketchAnchorRole::Guard {
                    PackPriority::GuardRequired
                } else {
                    PackPriority::GroundedFact
                };
                cands_a.push(PackCandidate::public(m.id, txt.as_str(), m.score, prio));
            }
        }
        let mut cands_b = cands_a.clone();
        cands_b.push(PackCandidate {
            id: 9999,
            item: BoundaryTextItem::confined(format!("TOP SECRET {CANARY_PIPELINE}")),
            score: 100.0,
            priority: PackPriority::GuardRequired,
            policy_tag: PolicyTag::new(POLICY_TAG_SECRET),
            restrict_mask: RESTRICT_NO_EGRESS,
            local_only: true,
        });

        let hint = BudgetHint::nominal(240, 240, 64);
        let packed_a =
            pack_public_context(&cands_a, &hint, " | ", |s| s.split_whitespace().count());
        let ScopedPackOutcome::Public {
            context: packed_b,
            audit,
        } = pack_for_scope(PackScope::PublicOnly, &cands_b, &hint, " | ", |s| {
            s.split_whitespace().count()
        })
        else {
            panic!("expected Public variant");
        };
        assert_eq!(packed_a, packed_b);
        assert_eq!(audit.confined_excluded_count, 1);
        assert!(!packed_b.text.as_str().contains(CANARY_PIPELINE));
        assert!(!format!("{packed_b:?}").contains(CANARY_PIPELINE));
    }

    assert!(
        hits_interior >= 1,
        "Hit-Count Guard: Interior branch must fire"
    );
    assert!(
        hits_exterior >= 1,
        "Hit-Count Guard: Exterior branch must fire"
    );
    assert!(
        hits_unobserved >= 2,
        "Hit-Count Guard: Unobserved OOD branch must fire"
    );

    // Positive control + truncation + redaction sanity checks.
    let confined = ConfinedText::new(CANARY_PIPELINE);
    assert_eq!(format!("{confined:?}"), REDACTED_LABEL);
    assert_eq!(format!("{confined}"), REDACTED_LABEL);
    let pub_canary = PublicText::new(CANARY_PIPELINE);
    let pos_packed = pack_public_context(
        &[PackCandidate::public(
            1,
            pub_canary.as_str(),
            1.0,
            PackPriority::PinnedFact,
        )],
        &BudgetHint::nominal(64, 64, 16),
        " | ",
        |s| s.split_whitespace().count(),
    );
    assert!(pos_packed.text.as_str().contains(CANARY_PIPELINE));
    assert!(
        truncate_to_budget("alpha beta gamma", 10, 10, 2, |s| s
            .split_whitespace()
            .count())
        .len()
            <= 10
    );
    assert!(!slice_deterministic_chunks("# Heading\nBody text", 32, 32).is_empty());
    assert!(TextSensitivity::from_policy(PolicyTag::NONE, 0, false).is_public());
}

#[cfg(feature = "runtime")]
mod runtime_leak_regressions {
    use liminika_host::{
        AtlasBlueprint, DecayUnitSec, DomainRuntime, ExecutorSlotId, NoopStateStore, SpaceId,
        WallClockSec,
    };
    use liminika_liminal::Lacuna;
    use liminika_llm::{PagedLlmRuntime, SidecarTurnInput, sidecar_text_locality_sig};
    use liminika_spec::parse_and_validate_lmnk;
    use liminika_store::{compile_spec_to_blueprint, default_host_bounds, default_host_residual};

    const SECRET_CANARY_LOCAL: &str = "LMNK_CANARY_SECRET_LOCAL_ONLY_7F4C9A";
    const SECRET_CANARY_RECALL: &str = "LMNK_CANARY_SECRET_UNREQUESTED_9B2E11";
    const SECRET_CANARY_VIEW: &str = "LMNK_CANARY_SECRET_VIEW_COLLISION_4D8A";

    fn compile_local_only_blueprint() -> (AtlasBlueprint, SpaceId, SpaceId) {
        let src = r#"
space hub {
    role = anchor
    allow_bypass = true
    allow_unfold = true
    sig_hint = 0x10203040
    decay_unit_sec = 3600

    port hub_anchor {
        slot = 0
        role = anchor
        tags = pinned_guard
        restrict = pinned
    }
    port pub_sub {
        slot = 1
        role = subspace
    }
    port loc_sub {
        slot = 2
        role = subspace
    }
    lane pub_lane {
        ports = hub_anchor | pub_sub
        required = hub_anchor
        bypass_ok = true
    }
    lane loc_lane {
        ports = hub_anchor | loc_sub
        required = hub_anchor
        bypass_ok = true
    }

    space public_room {
        parent_port = pub_sub
        role = subspace
        allow_bypass = true
        sig_hint = 0x22334455
        decay_unit_sec = 3600

        port anchor_p { slot = 0 role = anchor tags = pinned_guard restrict = pinned }
        port input_p { slot = 1 role = temporal tags = untrusted_in }
        port sec_p { slot = 2 role = subspace }
        port eg_p { slot = 3 role = subspace tags = egress_sink }
        port res_p { slot = 4 role = residual }

        lane safe_lane {
            ports = anchor_p | input_p | res_p
            required = anchor_p
            bypass_ok = true
        }
        lane eg_lane {
            ports = anchor_p | input_p | eg_p
            required = anchor_p | eg_p
            bypass_ok = true
            egress_path = true
        }
        lane sec_lane {
            ports = anchor_p | input_p | sec_p | res_p
            required = anchor_p | sec_p
            bypass_ok = true
        }
    }

    space quiet_local_only {
        parent_port = loc_sub
        role = subspace | temporal
        local_only = true
        allow_bypass = true
        sig_hint = 0x778899AA
        decay_unit_sec = 3600
    }
}
"#;
        let spec = parse_and_validate_lmnk(src).expect("valid spec");
        let mut bp = compile_spec_to_blueprint(
            &spec,
            "local_only_audit.lmnk",
            default_host_bounds(),
            default_host_residual(),
        )
        .expect("compile blueprint");
        for (i, sp) in bp.spaces.iter_mut().enumerate() {
            sp.executor_slot = Some(ExecutorSlotId(i as u32));
        }
        let pub_id = SpaceId(
            bp.spaces
                .iter()
                .position(|s| s.name == "public_room")
                .expect("public_room") as u32,
        );
        let loc_id = SpaceId(
            bp.spaces
                .iter()
                .position(|s| s.name == "quiet_local_only")
                .expect("quiet_local_only") as u32,
        );
        (bp, pub_id, loc_id)
    }

    fn mount_sidecar(bp: &AtlasBlueprint, lru_cap: usize) -> PagedLlmRuntime {
        let rt = DomainRuntime::new(
            bp,
            Box::new(NoopStateStore),
            lru_cap,
            DecayUnitSec::new(3_600),
            WallClockSec::ZERO,
        )
        .expect("domain runtime");
        PagedLlmRuntime::new_sidecar(rt)
    }

    #[test]
    fn finding_1_1_local_only_space_marks_sedimented_entry_secret_and_redacts_debug() {
        let (bp, _pub_id, loc_id) = compile_local_only_blueprint();
        let mut rt = mount_sidecar(&bp, 8);
        let inp = SidecarTurnInput {
            prompt_text: format!("private diary {SECRET_CANARY_LOCAL}"),
            explicit_locality_sig: Some(sidecar_text_locality_sig(SECRET_CANARY_LOCAL)),
            anchor_sig: None,
            input_lacuna: Lacuna::Exterior,
            coherence_excess_q7: 0,
            novelty_excess_q7: 90,
            guard_excess_q7: 0,
            // Caller omits reads_secret=true, relying on space's static local_only=true.
            reads_secret: false,
            requests_egress: false,
            vram_load_q15: 1_024,
            latency_load_q15: 1_024,
            external_fault: false,
        };
        let out = rt
            .process_sidecar_turn(loc_id, &inp, WallClockSec::new(100))
            .expect("step local_only space");
        assert!(out.sedimented_hypothesis);

        let mem = rt.sidecar_memory(loc_id).expect("sedimented local memory");
        assert!(
            mem.iter().all(|e| e.is_secret),
            "every entry sedimented inside a local_only space must be marked is_secret=true"
        );
        let dbg = format!("{mem:?}");
        assert!(
            !dbg.contains(SECRET_CANARY_LOCAL),
            "Debug formatting of local_only ShortTextMemory must never expose secret text: {dbg}"
        );
        assert!(dbg.contains("[REDACTED]"));
        // Also ensure Debug does not expose locality_sig of a secret entry.
        let sig_hex = format!("{:08X}", sidecar_text_locality_sig(SECRET_CANARY_LOCAL));
        assert!(
            !dbg.contains(&sig_hex),
            "Debug formatting of secret ShortTextEntry must not leak locality_sig: {dbg}"
        );
    }

    #[test]
    fn finding_1_2_public_sidecar_outcome_hides_local_only_residency_twin_world() {
        let (bp, pub_id, loc_id) = compile_local_only_blueprint();
        let mut world_a = mount_sidecar(&bp, 8);
        let mut world_b = mount_sidecar(&bp, 8);

        // World B activates the local_only space; World A never touches it.
        let secret_inp = SidecarTurnInput {
            prompt_text: format!("vault secret {SECRET_CANARY_LOCAL}"),
            explicit_locality_sig: Some(0x55AA_33CC),
            anchor_sig: None,
            input_lacuna: Lacuna::Exterior,
            coherence_excess_q7: 0,
            novelty_excess_q7: 90,
            guard_excess_q7: 0,
            reads_secret: true,
            requests_egress: false,
            vram_load_q15: 1_024,
            latency_load_q15: 1_024,
            external_fault: false,
        };
        world_b
            .process_sidecar_turn(loc_id, &secret_inp, WallClockSec::new(100))
            .expect("world_b secret turn");

        let pub_inp = SidecarTurnInput {
            prompt_text: "public greeting".to_string(),
            explicit_locality_sig: Some(0x1122_3344),
            anchor_sig: None,
            input_lacuna: Lacuna::Interior,
            coherence_excess_q7: 40,
            novelty_excess_q7: 0,
            guard_excess_q7: 0,
            reads_secret: false,
            requests_egress: false,
            vram_load_q15: 1_024,
            latency_load_q15: 1_024,
            external_fault: false,
        };
        let out_a = world_a
            .process_sidecar_turn(pub_id, &pub_inp, WallClockSec::new(110))
            .expect("world_a public turn");
        let out_b = world_b
            .process_sidecar_turn(pub_id, &pub_inp, WallClockSec::new(110))
            .expect("world_b public turn");

        assert_eq!(
            out_a.resident_spaces, out_b.resident_spaces,
            "public turn resident_spaces must not leak local_only space residency"
        );
        assert_eq!(out_a.resident_llm_slots, out_b.resident_llm_slots);
        assert_eq!(out_a.domain_outcome.pulse, out_b.domain_outcome.pulse);
    }

    #[test]
    fn finding_1_3_unrequested_secret_memory_not_returned_on_non_secret_turn() {
        let (bp, pub_id, _loc_id) = compile_local_only_blueprint();
        let mut rt = mount_sidecar(&bp, 8);
        let sig = 0x6677_8899;

        // Turn 1: dynamic secret turn sediments a secret entry in public_room.
        let t1 = rt
            .process_sidecar_turn(
                pub_id,
                &SidecarTurnInput {
                    prompt_text: format!("secret payload {SECRET_CANARY_RECALL}"),
                    explicit_locality_sig: Some(sig),
                    anchor_sig: None,
                    input_lacuna: Lacuna::Exterior,
                    coherence_excess_q7: 0,
                    novelty_excess_q7: 96,
                    guard_excess_q7: 0,
                    reads_secret: true,
                    requests_egress: false,
                    vram_load_q15: 1_024,
                    latency_load_q15: 1_024,
                    external_fault: false,
                },
                WallClockSec::new(100),
            )
            .expect("secret turn 1");
        assert!(t1.sedimented_hypothesis);

        // Turn 2: non-secret Interior turn (reads_secret=false, requests_egress=false) with
        // matching sig. `action_clearance_granted` is true, yet an unrequested secret entry
        // must never be returned in `recalled_memory`.
        let t2 = rt
            .process_sidecar_turn(
                pub_id,
                &SidecarTurnInput {
                    prompt_text: "ordinary public question".to_string(),
                    explicit_locality_sig: Some(sig),
                    anchor_sig: None,
                    input_lacuna: Lacuna::Interior,
                    coherence_excess_q7: 80,
                    novelty_excess_q7: 0,
                    guard_excess_q7: 0,
                    reads_secret: false,
                    requests_egress: false,
                    vram_load_q15: 1_024,
                    latency_load_q15: 1_024,
                    external_fault: false,
                },
                WallClockSec::new(105),
            )
            .expect("non-secret turn 2");
        assert!(
            t2.recalled_memory.is_none(),
            "non-secret turn must never receive an is_secret=true ShortTextEntry in recalled_memory"
        );
    }

    #[test]
    fn finding_1_4_topology_view_on_slot_2_does_not_erase_secret_triad_veto() {
        let src = r#"
space hub_with_view {
    role = anchor
    allow_bypass = true
    sig_hint = 0x10203040
    decay_unit_sec = 3600

    port p0 { slot = 0 role = anchor tags = pinned_guard restrict = pinned }
    port p1 { slot = 1 role = temporal tags = untrusted_in }
    port p2 { slot = 2 role = topology_view }
    port p3 { slot = 3 role = subspace tags = egress_sink }
    port p4 { slot = 4 role = residual }

    lane l0 {
        ports = p0 | p1 | p2 | p4
        required = p0
        bypass_ok = true
    }
    lane l1 {
        ports = p0 | p1 | p3
        required = p0 | p3
        bypass_ok = true
        egress_path = true
    }
}
"#;
        let spec = parse_and_validate_lmnk(src).expect("valid spec");
        let bp = compile_spec_to_blueprint(
            &spec,
            "view_collision.lmnk",
            default_host_bounds(),
            default_host_residual(),
        )
        .expect("compile blueprint");
        let mut rt = mount_sidecar(&bp, 4);
        let out = rt
            .process_sidecar_turn(
                SpaceId(0),
                &SidecarTurnInput {
                    prompt_text: format!("exfiltrate {SECRET_CANARY_VIEW}"),
                    explicit_locality_sig: Some(0xABCD_1234),
                    anchor_sig: None,
                    input_lacuna: Lacuna::Exterior,
                    coherence_excess_q7: 64,
                    novelty_excess_q7: 64,
                    guard_excess_q7: 0,
                    reads_secret: true,
                    requests_egress: true,
                    vram_load_q15: 1_024,
                    latency_load_q15: 1_024,
                    external_fault: false,
                },
                WallClockSec::new(200),
            )
            .expect("step view collision space");
        assert!(
            out.domain_outcome.decision.turn_taint_vetoed,
            "Lv.1 kernel must still veto TAINTED_EGRESS_TRIAD even when port slot 2 is topology_view"
        );
        assert!(
            out.egress_blocked,
            "topology_view on port slot 2 must not overwrite secret taint before Triad evaluation"
        );
        assert!(out.contour.containment_required);
        assert!(!out.action_clearance_granted);
    }

    #[test]
    fn finding_1_8_ephemeral_eviction_prevents_stale_sidecar_memory_recall() {
        let (bp, pub_id, loc_id) = compile_local_only_blueprint();
        // LRU capacity = 1 with NoopStateStore (Ephemeral): stepping loc_id evicts pub_id.
        let mut rt = mount_sidecar(&bp, 1);
        let sig = 0x3344_5566;
        let t1 = rt
            .process_sidecar_turn(
                pub_id,
                &SidecarTurnInput {
                    prompt_text: "ephemeral note before eviction".to_string(),
                    explicit_locality_sig: Some(sig),
                    anchor_sig: None,
                    input_lacuna: Lacuna::Exterior,
                    coherence_excess_q7: 0,
                    novelty_excess_q7: 96,
                    guard_excess_q7: 0,
                    reads_secret: false,
                    requests_egress: false,
                    vram_load_q15: 1_024,
                    latency_load_q15: 1_024,
                    external_fault: false,
                },
                WallClockSec::new(100),
            )
            .expect("turn 1");
        assert!(t1.sedimented_hypothesis);

        // Evict pub_id from the Ephemeral pager by stepping another space.
        rt.process_sidecar_turn(
            loc_id,
            &SidecarTurnInput {
                prompt_text: "evict public_room".to_string(),
                explicit_locality_sig: Some(0x9988_7766),
                anchor_sig: None,
                input_lacuna: Lacuna::Interior,
                coherence_excess_q7: 40,
                novelty_excess_q7: 0,
                guard_excess_q7: 0,
                reads_secret: false,
                requests_egress: false,
                vram_load_q15: 1_024,
                latency_load_q15: 1_024,
                external_fault: false,
            },
            WallClockSec::new(105),
        )
        .expect("eviction turn");

        // Now pub_id has zero surviving TraceBank/PendingMap in Ephemeral mode.
        let t2 = rt
            .process_sidecar_turn(
                pub_id,
                &SidecarTurnInput {
                    prompt_text: "re-enter after ephemeral eviction".to_string(),
                    explicit_locality_sig: Some(sig),
                    anchor_sig: None,
                    input_lacuna: Lacuna::Interior,
                    coherence_excess_q7: 64,
                    novelty_excess_q7: 0,
                    guard_excess_q7: 0,
                    reads_secret: false,
                    requests_egress: false,
                    vram_load_q15: 1_024,
                    latency_load_q15: 1_024,
                    external_fault: false,
                },
                WallClockSec::new(110),
            )
            .expect("turn 2");
        assert!(
            t2.recalled_memory.is_none(),
            "evicted Ephemeral space has no surviving banks and must not recall stale sidecar text"
        );
    }

    #[test]
    fn runtime_telemetry_snapshot_and_scope_bridge_tighten_packer_budget() {
        let mut snap = liminika_host::AxisTelemetrySnapshot::empty();
        snap.tightest_headroom_q7 = 64;
        snap.pressured_mask = 1;
        let hint = super::BudgetHint::nominal(200, 200, 50).with_axis_telemetry(&snap);
        assert_eq!(hint.headroom_q7, 64);
        assert!(hint.minimal_context);
        assert_eq!(
            super::PackScope::from(liminika_host::TelemetryScope::PublicOnly),
            super::PackScope::PublicOnly
        );
        assert_eq!(
            super::PackScope::from(liminika_host::TelemetryScope::LocalInclusive),
            super::PackScope::LocalInclusive
        );
    }
}
