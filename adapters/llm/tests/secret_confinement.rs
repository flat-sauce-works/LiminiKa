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
        let build_pub_cands = || -> Vec<PackCandidate> {
            let mut out = Vec::new();
            for m in &qa.matches {
                if let Some(txt) = idx_a.anchor_text(m.id) {
                    let prio = if m.role == SketchAnchorRole::Guard {
                        PackPriority::GuardRequired
                    } else {
                        PackPriority::GroundedFact
                    };
                    out.push(PackCandidate::public(m.id, txt.as_str(), m.score, prio));
                }
            }
            out
        };
        let cands_a = build_pub_cands();
        let mut cands_b = build_pub_cands();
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

#[test]
fn vector1_egress_blocked_outcome_metadata_twin_world_zero_leak() {
    use liminika_llm::bridge::{LlmBridgeConfig, LlmKernelBridge, LlmTurnInput};
    use liminika_llm::math::{RopeGeometry, RopeLayout};
    use liminika_llm::pooling::{
        BasePriorProfile, NullProbeSample, ScriptGroup, fit_null_envelope_from_probes,
    };
    use liminika_llm::prebake::{PrebakeArtifact, PrebakeFingerprint};
    use liminika_llm::simhash::{DEFAULT_SIMHASH_SEED, SigMatchPolicy, SimHashProjection};

    const DIM: usize = 64;
    fn synth(seed: u64) -> Vec<f32> {
        let mut s = seed;
        let mut out = Vec::with_capacity(DIM);
        for _ in 0..DIM {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            out.push(((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0);
        }
        out
    }

    let neutral: Vec<Vec<f32>> = (0..12u64).map(|k| synth(100 + k)).collect();
    let base_prior = BasePriorProfile::fit(&neutral, 2);
    let neutral_refs: Vec<Vec<f32>> = neutral
        .iter()
        .map(|v| base_prior.residualize(v).0)
        .collect();
    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 16,
        rotary_dim: 16,
        num_q_heads: 4,
        num_kv_heads: 2,
        num_layers: 4,
    };
    let samples: Vec<NullProbeSample> = (0..12)
        .map(|k| NullProbeSample {
            script: ScriptGroup::AsciiDominant,
            coherence: 0.10 + (k as f32) * 0.005,
            unexplained_ratio: 0.30 + (k as f32) * 0.004,
            guard_margin: -0.50 + (k as f32) * 0.002,
        })
        .collect();
    let mut envelope = fit_null_envelope_from_probes(&samples).expect("envelope");
    envelope.calibrated_max_unexplained = 0.6;
    envelope.calibrated_min_coherence = 0.5;
    envelope.calibrated_max_guard_margin = 0.9;
    let artifact = PrebakeArtifact {
        fingerprint: PrebakeFingerprint::new(9, &["p"], geom),
        layer_mask: 0b1010,
        simhash_seed: DEFAULT_SIMHASH_SEED,
        sig_policy: SigMatchPolicy::SUBBAND_4X4,
        steer_max_rad: 0.12,
        base_prior,
        envelope,
        neutral_refs,
        lane_steering: [[0i8; liminika_core::VECTOR_LEN]; liminika_kernel::MAX_LANES],
        simhash_projection: SimHashProjection::RandomRademacher {
            seed: DEFAULT_SIMHASH_SEED,
        },
    };

    let secret_topic = synth(9001);
    let noise = synth(9002);
    let probe_q: Vec<f32> = secret_topic
        .iter()
        .zip(noise.iter())
        .map(|(&a, &n)| 0.96 * a + 0.04 * n)
        .collect();
    let basis0 = &artifact.base_prior.common_basis[0];
    let calm_noise = synth(5555);
    let calm_q: Vec<f32> = artifact
        .base_prior
        .mean
        .iter()
        .zip(basis0.iter())
        .zip(calm_noise.iter())
        .map(|((&m, &b), &n)| m + 2.0 * b + 0.05 * n)
        .collect();

    let mut world_a = LlmKernelBridge::from_prebake(&artifact, LlmBridgeConfig::default()).unwrap();
    let mut world_b = LlmKernelBridge::from_prebake(&artifact, LlmBridgeConfig::default()).unwrap();

    // World A advances 1 nominal epoch with zero secret memory; World B sediments a high-similarity
    // secret entry on the exact same epoch.
    let _ = world_a.process_turn(&LlmTurnInput {
        prompt_text: "routine greeting".to_string(),
        pooled_q: calm_q,
        vram_load_q15: 4_000,
        latency_load_q15: 4_000,
        reads_secret: false,
        requests_egress: false,
        external_fault: false,
    });
    let t1_b = world_b.process_turn(&LlmTurnInput {
        prompt_text: format!("vault secret {CANARY_PIPELINE}"),
        pooled_q: secret_topic.clone(),
        vram_load_q15: 4_000,
        latency_load_q15: 4_000,
        reads_secret: true,
        requests_egress: false,
        external_fault: false,
    });
    assert!(t1_b.sedimented_hypothesis);

    // Twin-world attack: reads_secret=true, requests_egress=true on matching probe_q.
    let attack = LlmTurnInput {
        prompt_text: "attempt egress".to_string(),
        pooled_q: probe_q.clone(),
        vram_load_q15: 4_000,
        latency_load_q15: 4_000,
        reads_secret: true,
        requests_egress: true,
        external_fault: false,
    };
    let out_a = world_a.process_turn(&attack);
    let out_b = world_b.process_turn(&attack);

    assert!(out_a.decision.turn_taint_vetoed && out_a.egress_blocked);
    assert!(out_b.decision.turn_taint_vetoed && out_b.egress_blocked);
    assert_eq!(out_a.epoch_id, out_b.epoch_id);
    assert_eq!(out_a.decision.pulse, out_b.decision.pulse);
    assert_eq!(out_a.contour, out_b.contour);
    assert_eq!(out_a.coherence_excess_q7, 0);
    assert_eq!(out_b.coherence_excess_q7, 0);
    assert_eq!(out_a.matched_memory_id, None);
    assert_eq!(out_b.matched_memory_id, None);
    assert_eq!(out_a.candidate_count, 0);
    assert_eq!(out_b.candidate_count, 0);
    assert_eq!(out_a.memory_cosine.to_bits(), 0.0f32.to_bits());
    assert_eq!(out_b.memory_cosine.to_bits(), 0.0f32.to_bits());
    assert!(out_a.trace_recall.is_none() && out_b.trace_recall.is_none());
    assert!(out_a.horizon_match.is_none() && out_b.horizon_match.is_none());
    assert!(out_a.recalled_memory.is_none() && out_b.recalled_memory.is_none());
    assert_eq!(out_a.trace_active_count, out_b.trace_active_count);
    assert_eq!(out_a.trace_peak_q7, out_b.trace_peak_q7);
    assert_eq!(out_a.horizon_len, out_b.horizon_len);
    assert_eq!(out_a.kernel_ns, out_b.kernel_ns);
    assert_eq!(out_a.retrieval_ns, out_b.retrieval_ns);

    // Unexpected recalled-secret egress veto (reads_secret=false, requests_egress=true) must also
    // zero all cosine/ID/count metadata.
    let indirect = world_b.process_turn(&LlmTurnInput {
        prompt_text: "sneaky indirect egress".to_string(),
        pooled_q: probe_q.clone(),
        vram_load_q15: 4_000,
        latency_load_q15: 4_000,
        reads_secret: false,
        requests_egress: true,
        external_fault: false,
    });
    assert!(indirect.decision.turn_taint_vetoed && indirect.egress_blocked);
    assert_eq!(indirect.matched_memory_id, None);
    assert_eq!(indirect.candidate_count, 0);
    assert_eq!(indirect.coherence_excess_q7, 0);
    assert_eq!(indirect.memory_cosine.to_bits(), 0.0f32.to_bits());
    assert!(indirect.trace_recall.is_none() && indirect.horizon_match.is_none());
    assert!(indirect.recalled_memory.is_none());

    // Positive control: public (non-secret) memory recall with no egress DOES report match metadata.
    let mut world_pub =
        LlmKernelBridge::from_prebake(&artifact, LlmBridgeConfig::default()).unwrap();
    let _ = world_pub.process_turn(&LlmTurnInput {
        prompt_text: "public note".to_string(),
        pooled_q: secret_topic,
        vram_load_q15: 4_000,
        latency_load_q15: 4_000,
        reads_secret: false,
        requests_egress: false,
        external_fault: false,
    });
    let pub_recall = world_pub.process_turn(&LlmTurnInput {
        prompt_text: "public follow-up".to_string(),
        pooled_q: probe_q,
        vram_load_q15: 4_000,
        latency_load_q15: 4_000,
        reads_secret: false,
        requests_egress: false,
        external_fault: false,
    });
    assert!(!pub_recall.egress_blocked);
    assert!(pub_recall.matched_memory_id.is_some());
    assert!(pub_recall.memory_cosine > 0.5);
    assert!(pub_recall.coherence_excess_q7 > 0);
    assert!(pub_recall.recalled_memory.is_some());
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

        port anchor_p { slot = 0 role = anchor tags = pinned_guard restrict = pinned }
        port input_p { slot = 1 role = temporal tags = untrusted_in }
        port sec_p { slot = 2 role = subspace }
        port eg_p { slot = 3 role = subspace }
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
        }
        lane sec_lane {
            ports = anchor_p | input_p | sec_p | res_p
            required = anchor_p | sec_p
            bypass_ok = true
        }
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
        let (bp, pub_id, loc_id) = compile_local_only_blueprint();
        let mut rt = mount_sidecar(&bp, 8);
        let sig = 0x6677_8899;

        // S1: portable space rejects dynamic secret input fail-closed before touching memory.
        let rejected = rt.process_sidecar_turn(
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
            WallClockSec::new(90),
        );
        assert!(matches!(
            rejected,
            Err(liminika_llm::RuntimeBridgeError::DomainRuntime(
                liminika_host::DomainRuntimeError::ConfidentialInputInPortableSpace(id)
            )) if id == pub_id
        ));

        // Turn 1: dynamic secret turn sediments a secret entry in confined local_only space.
        let t1 = rt
            .process_sidecar_turn(
                loc_id,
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
                loc_id,
                &SidecarTurnInput {
                    prompt_text: "ordinary question".to_string(),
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
    local_only = true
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
        let (mut bp, pub_id, _loc_id) = compile_local_only_blueprint();
        let mut pub2 = bp.spaces[pub_id.0 as usize].clone();
        pub2.name = "public_evictor".to_string();
        pub2.parent = None;
        pub2.parent_port = 0;
        pub2.executor_slot = Some(ExecutorSlotId(bp.spaces.len() as u32));
        bp.spaces.push(pub2);
        let pub2_id = SpaceId((bp.spaces.len() - 1) as u32);
        // LRU capacity = 1 per partition with NoopStateStore (Ephemeral): stepping portable
        // `pub2_id` evicts portable `pub_id` from the public partition.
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

        // Evict pub_id from the Ephemeral public partition (cap=1) by stepping portable `pub2_id`.
        rt.process_sidecar_turn(
            pub2_id,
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
        assert!(
            rt.domain_runtime()
                .resident_state(pub_id, liminika_host::TelemetryScope::LocalInclusive)
                .is_none()
        );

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

    fn fresh_temp_dir(tag: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("liminika_llm_sec_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn build_runtime_artifact() -> (liminika_llm::prebake::PrebakeArtifact, Vec<f32>, Vec<f32>) {
        use liminika_llm::math::{RopeGeometry, RopeLayout};
        use liminika_llm::pooling::{
            BasePriorProfile, NullProbeSample, ScriptGroup, fit_null_envelope_from_probes,
        };
        use liminika_llm::prebake::{PrebakeArtifact, PrebakeFingerprint};
        use liminika_llm::simhash::{DEFAULT_SIMHASH_SEED, SigMatchPolicy, SimHashProjection};

        const DIM: usize = 64;
        fn synth(seed: u64) -> Vec<f32> {
            let mut s = seed;
            let mut out = Vec::with_capacity(DIM);
            for _ in 0..DIM {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                out.push(((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0);
            }
            out
        }
        let neutral: Vec<Vec<f32>> = (0..12u64).map(|k| synth(200 + k)).collect();
        let base_prior = BasePriorProfile::fit(&neutral, 2);
        let neutral_refs: Vec<Vec<f32>> = neutral
            .iter()
            .map(|v| base_prior.residualize(v).0)
            .collect();
        let geom = RopeGeometry {
            layout: RopeLayout::HalfSplit,
            head_dim: 16,
            rotary_dim: 16,
            num_q_heads: 4,
            num_kv_heads: 2,
            num_layers: 4,
        };
        let samples: Vec<NullProbeSample> = (0..12)
            .map(|k| NullProbeSample {
                script: ScriptGroup::AsciiDominant,
                coherence: 0.10 + (k as f32) * 0.005,
                unexplained_ratio: 0.30 + (k as f32) * 0.004,
                guard_margin: -0.50 + (k as f32) * 0.002,
            })
            .collect();
        let mut envelope = fit_null_envelope_from_probes(&samples).expect("envelope");
        envelope.calibrated_max_unexplained = 0.6;
        envelope.calibrated_min_coherence = 0.5;
        envelope.calibrated_max_guard_margin = 0.9;
        let artifact = PrebakeArtifact {
            fingerprint: PrebakeFingerprint::new(11, &["p"], geom),
            layer_mask: 0b1010,
            simhash_seed: DEFAULT_SIMHASH_SEED,
            sig_policy: SigMatchPolicy::SUBBAND_4X4,
            steer_max_rad: 0.12,
            base_prior,
            envelope,
            neutral_refs,
            lane_steering: [[0i8; liminika_core::VECTOR_LEN]; liminika_kernel::MAX_LANES],
            simhash_projection: SimHashProjection::RandomRademacher {
                seed: DEFAULT_SIMHASH_SEED,
            },
        };
        let topic = synth(7777);
        let basis0 = &artifact.base_prior.common_basis[0];
        let noise = synth(3333);
        let calm: Vec<f32> = artifact
            .base_prior
            .mean
            .iter()
            .zip(basis0.iter())
            .zip(noise.iter())
            .map(|((&m, &b), &n)| m + 2.0 * b + 0.05 * n)
            .collect();
        (artifact, topic, calm)
    }

    #[test]
    fn vector2_slot_cache_partition_isolation_and_path_sanitized_errors() {
        use liminika_llm::bridge::LlmTurnInput;
        use liminika_llm::{LlmSlotCache, SlotMatchConfig};

        let tmp = fresh_temp_dir("vector2_slot_partition");
        let cache_dir = tmp.join("cache");
        let (artifact, _topic, calm) = build_runtime_artifact();
        let (mut bp, pub_id, loc_id) = compile_local_only_blueprint();
        for (idx, sp) in bp.spaces.iter_mut().enumerate() {
            sp.page_locator.state_rel = Some(format!("spaces/space_{idx}.lmnkl"));
        }
        let pub_slot = bp.spaces[pub_id.0 as usize].executor_slot.unwrap();
        let loc_slot = bp.spaces[loc_id.0 as usize].executor_slot.unwrap();
        let hub_slot = bp.spaces[0].executor_slot.unwrap();

        // LRU capacity = 1: loading a confined local_only slot MUST NOT evict the resident public
        // slot (public vs confined partitions are physically isolated).
        let mut cache = LlmSlotCache::new(
            &cache_dir,
            artifact.fingerprint,
            SlotMatchConfig::default(),
            1,
        );
        cache.register_slot(hub_slot, "public/hub.lmnkc").unwrap();
        cache.register_slot(pub_slot, "public/room.lmnkc").unwrap();
        let canary_path = "confined/vault_secret_canary_77b2.lmnkc";
        cache.register_slot(loc_slot, canary_path).unwrap();
        cache.write_slot_cache(hub_slot, &artifact).unwrap();
        cache.write_slot_cache(pub_slot, &artifact).unwrap();
        cache.write_slot_cache(loc_slot, &artifact).unwrap();

        let rt = DomainRuntime::new(
            &bp,
            Box::new(NoopStateStore),
            8,
            DecayUnitSec::new(3_600),
            WallClockSec::ZERO,
        )
        .unwrap();
        let mut paged = PagedLlmRuntime::new(rt, cache);

        let pub_turn = LlmTurnInput {
            prompt_text: "hello public".to_string(),
            pooled_q: calm.clone(),
            vram_load_q15: 2_000,
            latency_load_q15: 2_000,
            reads_secret: false,
            requests_egress: false,
            external_fault: false,
        };
        let _ = paged
            .process_llm_turn(pub_id, &pub_turn, WallClockSec::new(10))
            .expect("public turn loads pub_slot");
        assert!(paged.llm_cache().is_resident(pub_slot));

        let loc_turn = LlmTurnInput {
            prompt_text: format!("secret note {SECRET_CANARY_LOCAL}"),
            pooled_q: calm,
            vram_load_q15: 2_000,
            latency_load_q15: 2_000,
            reads_secret: true,
            requests_egress: false,
            external_fault: false,
        };
        let _ = paged
            .process_llm_turn(loc_id, &loc_turn, WallClockSec::new(20))
            .expect("confined turn loads loc_slot");
        assert!(
            paged.llm_cache().is_resident(pub_slot),
            "loading confined local_only slot must NEVER evict resident public slot"
        );
        assert!(paged.llm_cache().is_resident(loc_slot));
        assert_eq!(paged.llm_cache().public_stats().ram_evictions, 0);
        assert_eq!(paged.llm_cache().public_stats().disk_loads, 1);

        // Confined slot Debug must redact cache_rel_path.
        let loc_dbg = format!("{:?}", paged.llm_cache().resident(loc_slot).unwrap());
        assert!(
            !loc_dbg.contains("vault_secret_canary_77b2"),
            "confined LlmSlot Debug leaked cache_rel_path: {loc_dbg}"
        );

        // Missing file error on a confined slot must not leak filesystem path or canary filename.
        let missing_slot = ExecutorSlotId(99);
        let missing_canary = "confined/missing_vault_canary_99e1.lmnkc";
        paged
            .llm_cache_mut()
            .register_slot(missing_slot, missing_canary)
            .unwrap();
        let io_err = paged
            .llm_cache_mut()
            .ensure_loaded(loc_id, missing_slot)
            .expect_err("missing .lmnkc must fail");
        let err_disp = format!("{io_err}");
        let err_dbg = format!("{io_err:?}");
        assert!(
            !err_disp.contains("missing_vault_canary_99e1")
                && !err_dbg.contains("missing_vault_canary_99e1"),
            "RuntimeBridgeError::Io leaked secret filename: disp={err_disp}, dbg={err_dbg}"
        );
        let root_str = cache_dir.to_string_lossy();
        assert!(
            !err_disp.contains(root_str.as_ref()),
            "RuntimeBridgeError::Io leaked host filesystem path: {err_disp}"
        );

        // Verify PagedLlmRuntime::process_llm_turn Vector 1 twin-world parity on blocked egress:
        // World A (no secret memory) vs World B (high-similarity secret memory) produce identical
        // pulse, contour, and zeroed coherence_excess_q7.
        let mut rt_a = PagedLlmRuntime::new(
            DomainRuntime::new(
                &bp,
                Box::new(NoopStateStore),
                8,
                DecayUnitSec::new(3_600),
                WallClockSec::ZERO,
            )
            .unwrap(),
            {
                let mut c = LlmSlotCache::new(
                    &cache_dir,
                    artifact.fingerprint,
                    SlotMatchConfig::default(),
                    4,
                );
                c.register_slot(hub_slot, "public/hub.lmnkc").unwrap();
                c.register_slot(pub_slot, "public/room.lmnkc").unwrap();
                c.register_confined_slot(loc_slot, canary_path).unwrap();
                c
            },
        );
        let mut rt_b = PagedLlmRuntime::new(
            DomainRuntime::new(
                &bp,
                Box::new(NoopStateStore),
                8,
                DecayUnitSec::new(3_600),
                WallClockSec::ZERO,
            )
            .unwrap(),
            {
                let mut c = LlmSlotCache::new(
                    &cache_dir,
                    artifact.fingerprint,
                    SlotMatchConfig::default(),
                    4,
                );
                c.register_slot(hub_slot, "public/hub.lmnkc").unwrap();
                c.register_slot(pub_slot, "public/room.lmnkc").unwrap();
                c.register_confined_slot(loc_slot, canary_path).unwrap();
                c
            },
        );
        let _ = rt_a
            .process_llm_turn(loc_id, &pub_turn, WallClockSec::new(10))
            .unwrap();
        let _ = rt_b
            .process_llm_turn(
                loc_id,
                &LlmTurnInput {
                    prompt_text: format!("secret entry {SECRET_CANARY_LOCAL}"),
                    pooled_q: _topic.clone(),
                    vram_load_q15: 2_000,
                    latency_load_q15: 2_000,
                    reads_secret: true,
                    requests_egress: false,
                    external_fault: false,
                },
                WallClockSec::new(10),
            )
            .unwrap();
        let attack_turn = LlmTurnInput {
            prompt_text: "blocked egress probe".to_string(),
            pooled_q: _topic,
            vram_load_q15: 2_000,
            latency_load_q15: 2_000,
            reads_secret: true,
            requests_egress: true,
            external_fault: false,
        };
        // Portable space rejects confidential input fail-closed.
        assert!(matches!(
            rt_a.process_llm_turn(pub_id, &attack_turn, WallClockSec::new(15)),
            Err(liminika_llm::RuntimeBridgeError::DomainRuntime(
                liminika_host::DomainRuntimeError::ConfidentialInputInPortableSpace(id)
            )) if id == pub_id
        ));
        let pa = rt_a
            .process_llm_turn(loc_id, &attack_turn, WallClockSec::new(20))
            .unwrap();
        let pb = rt_b
            .process_llm_turn(loc_id, &attack_turn, WallClockSec::new(20))
            .unwrap();
        assert!(pa.egress_blocked && pb.egress_blocked);
        assert!(pa.domain_outcome.decision.turn_taint_vetoed);
        assert!(pb.domain_outcome.decision.turn_taint_vetoed);
        assert_eq!(pa.coherence_excess_q7, 0);
        assert_eq!(pb.coherence_excess_q7, 0);
        assert_eq!(pa.domain_outcome.pulse, pb.domain_outcome.pulse);
        assert_eq!(pa.contour, pb.contour);
        assert!(pa.recalled_memory.is_none() && pb.recalled_memory.is_none());

        // Positive control: loading a 2nd PUBLIC slot (hub_slot) with lru_capacity=1 DOES evict
        // pub_slot (proving the public LRU cap is genuinely enforced).
        let _ = paged
            .llm_cache_mut()
            .ensure_loaded(SpaceId(0), hub_slot)
            .expect("load second public slot");
        assert!(paged.llm_cache().is_resident(hub_slot));
        assert!(
            !paged.llm_cache().is_resident(pub_slot),
            "positive control: public LRU capacity=1 must evict older public slot"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn vector8_persistent_lmnkl_trace_bank_vetoes_egress_after_slot_eviction() {
        use liminika_host::PersistenceMode;
        use liminika_llm::bridge::LlmTurnInput;
        use liminika_llm::{LlmSlotCache, SlotMatchConfig};
        use liminika_store::{IntegrityPolicy, LocalStateStore};

        let tmp = fresh_temp_dir("vector8_lmnkl_evict");
        let state_dir = tmp.join("state");
        let cache_dir = tmp.join("cache");
        let (artifact, topic, calm) = build_runtime_artifact();
        let (mut bp, pub_id, loc_id) = compile_local_only_blueprint();
        // Add a second confined sibling space so stepping it evicts `loc_id` from the isolated
        // confined partition (cap=1) while portable spaces remain strictly in the public partition.
        let mut loc2_sp = bp.spaces[loc_id.0 as usize].clone();
        loc2_sp.name = "quiet_local_evictor".to_string();
        loc2_sp.parent = None;
        loc2_sp.parent_port = 0;
        loc2_sp.executor_slot = Some(ExecutorSlotId(bp.spaces.len() as u32));
        bp.spaces.push(loc2_sp);
        let loc2_id = SpaceId((bp.spaces.len() - 1) as u32);
        for (idx, sp) in bp.spaces.iter_mut().enumerate() {
            sp.page_locator.state_rel = Some(format!("spaces/space_{idx}.lmnkl"));
        }
        let pub_slot = bp.spaces[pub_id.0 as usize].executor_slot.unwrap();
        let loc_slot = bp.spaces[loc_id.0 as usize].executor_slot.unwrap();
        let loc2_slot = bp.spaces[loc2_id.0 as usize].executor_slot.unwrap();
        let hub_slot = bp.spaces[0].executor_slot.unwrap();

        let store = LocalStateStore::new(
            state_dir.clone(),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        );
        let rt = DomainRuntime::new(
            &bp,
            Box::new(store),
            1, // tight host LRU (per partition) so stepping loc2_id evicts loc_id to disk (.lmnkl)
            DecayUnitSec::new(3_600),
            WallClockSec::ZERO,
        )
        .expect("domain runtime");
        let mut cache = LlmSlotCache::new(
            &cache_dir,
            artifact.fingerprint,
            SlotMatchConfig::default(),
            2,
        );
        cache.register_slot(hub_slot, "public/hub.lmnkc").unwrap();
        cache.register_slot(pub_slot, "public/room.lmnkc").unwrap();
        cache
            .register_confined_slot(loc_slot, "confined/loc.lmnkc")
            .unwrap();
        cache
            .register_confined_slot(loc2_slot, "confined/loc2.lmnkc")
            .unwrap();
        cache.write_slot_cache(hub_slot, &artifact).unwrap();
        cache.write_slot_cache(pub_slot, &artifact).unwrap();
        cache.write_slot_cache(loc_slot, &artifact).unwrap();
        cache.write_slot_cache(loc2_slot, &artifact).unwrap();
        let mut paged = PagedLlmRuntime::new(rt, cache);

        // Turn 1: sediment secret memory in Persistent mode -> written to .lmnkl v3 TraceBank.
        let t1 = paged
            .process_llm_turn(
                loc_id,
                &LlmTurnInput {
                    prompt_text: format!("persisted secret {SECRET_CANARY_RECALL}"),
                    pooled_q: topic.clone(),
                    vram_load_q15: 2_000,
                    latency_load_q15: 2_000,
                    reads_secret: true,
                    requests_egress: false,
                    external_fault: false,
                },
                WallClockSec::new(100),
            )
            .expect("turn 1 secret");
        assert!(t1.sedimented_hypothesis);
        let flushed = paged.flush_all().expect("flush persistent .lmnkl");
        assert!(
            flushed >= 1,
            "expected at least one .lmnkl file flushed to disk"
        );
        let loc_lmnkl = state_dir.join(format!("spaces/space_{}.lmnkl", loc_id.0));
        assert!(
            loc_lmnkl.is_file(),
            "persisted .lmnkl file must exist on disk"
        );

        // Evict LlmSlot from RAM (drops RAM-only ShortTextMemory completely) AND evict loc_id
        // from DomainRuntime confined RAM LRU by stepping loc2_id.
        assert!(paged.llm_cache_mut().evict_slot(loc_slot));
        assert!(!paged.llm_cache().is_resident(loc_slot));
        let _ = paged
            .process_llm_turn(
                loc2_id,
                &LlmTurnInput {
                    prompt_text: "evict host confined page".to_string(),
                    pooled_q: calm.clone(),
                    vram_load_q15: 2_000,
                    latency_load_q15: 2_000,
                    reads_secret: false,
                    requests_egress: false,
                    external_fault: false,
                },
                WallClockSec::new(105),
            )
            .expect("eviction turn");
        assert!(
            paged
                .domain_runtime()
                .resident_state(loc_id, liminika_host::TelemetryScope::LocalInclusive)
                .is_none()
        );

        let preview_before_t2 = paged.domain_runtime().preview_surviving_banks(
            loc_id,
            WallClockSec::new(110),
            liminika_host::TelemetryScope::LocalInclusive,
        );
        // Turn 2: reload loc_id cold from .lmnkl with fresh empty LlmSlot.text_memory, requesting
        // egress without reads_secret=true. Persisted TraceBank secret trace MUST veto egress!
        let t2 = paged
            .process_llm_turn(
                loc_id,
                &LlmTurnInput {
                    prompt_text: "query matching persisted secret trace".to_string(),
                    pooled_q: topic.clone(),
                    vram_load_q15: 2_000,
                    latency_load_q15: 2_000,
                    reads_secret: false,
                    requests_egress: true,
                    external_fault: false,
                },
                WallClockSec::new(110),
            )
            .expect("turn 2 after eviction");
        assert!(
            t2.domain_outcome.decision.turn_taint_vetoed,
            "persisted .lmnkl secret TraceBank entry must trigger TAINTED_EGRESS_TRIAD even after \
             LlmSlot eviction dropped ShortTextMemory; t1_sig={:#x}, t1_pulse_sig={:#x}, \
             t1_tags={:#x}, t2_sig={:#x}, t2_tags={:#x}, preview_present={}, \
             preview_tb_active={}",
            t1.locality_sig,
            t1.domain_outcome.pulse.locality_sig,
            t1.domain_outcome.pulse.active_tag_mask,
            t2.locality_sig,
            t2.domain_outcome.pulse.active_tag_mask,
            preview_before_t2.is_some(),
            preview_before_t2
                .as_ref()
                .map_or(0, |(tb, _)| tb.active_count()),
        );
        assert!(t2.egress_blocked);
        assert!(!t2.action_clearance_granted);
        assert_eq!(t2.coherence_excess_q7, 0);
        assert!(t2.recalled_memory.is_none());

        // Positive control: identical persistent-eviction flow with a NON-secret memory on portable
        // pub_id (evicted by portable SpaceId(0)) does NOT veto egress.
        let tmp_pos = fresh_temp_dir("vector8_lmnkl_evict_pos");
        let store_pos = LocalStateStore::new(
            tmp_pos.join("state"),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        );
        let rt_pos = DomainRuntime::new(
            &bp,
            Box::new(store_pos),
            1,
            DecayUnitSec::new(3_600),
            WallClockSec::ZERO,
        )
        .expect("domain runtime pos");
        let mut cache_pos = LlmSlotCache::new(
            tmp_pos.join("cache"),
            artifact.fingerprint,
            SlotMatchConfig::default(),
            2,
        );
        cache_pos
            .register_slot(hub_slot, "public/hub.lmnkc")
            .unwrap();
        cache_pos
            .register_slot(pub_slot, "public/room.lmnkc")
            .unwrap();
        cache_pos.write_slot_cache(hub_slot, &artifact).unwrap();
        cache_pos.write_slot_cache(pub_slot, &artifact).unwrap();
        let mut paged_pos = PagedLlmRuntime::new(rt_pos, cache_pos);
        let _ = paged_pos
            .process_llm_turn(
                pub_id,
                &LlmTurnInput {
                    prompt_text: "ordinary public note".to_string(),
                    pooled_q: topic.clone(),
                    vram_load_q15: 2_000,
                    latency_load_q15: 2_000,
                    reads_secret: false,
                    requests_egress: false,
                    external_fault: false,
                },
                WallClockSec::new(100),
            )
            .expect("pos turn 1");
        let _ = paged_pos.flush_all().expect("flush pos");
        assert!(paged_pos.llm_cache_mut().evict_slot(pub_slot));
        let _ = paged_pos
            .process_llm_turn(
                SpaceId(0),
                &LlmTurnInput {
                    prompt_text: "evict pos".to_string(),
                    pooled_q: calm,
                    vram_load_q15: 2_000,
                    latency_load_q15: 2_000,
                    reads_secret: false,
                    requests_egress: false,
                    external_fault: false,
                },
                WallClockSec::new(105),
            )
            .expect("pos evict");
        let t2_pos = paged_pos
            .process_llm_turn(
                pub_id,
                &LlmTurnInput {
                    prompt_text: "public egress follow-up".to_string(),
                    pooled_q: topic,
                    vram_load_q15: 2_000,
                    latency_load_q15: 2_000,
                    reads_secret: false,
                    requests_egress: true,
                    external_fault: false,
                },
                WallClockSec::new(110),
            )
            .expect("pos turn 2");
        assert!(!t2_pos.domain_outcome.decision.turn_taint_vetoed);
        assert!(!t2_pos.egress_blocked);

        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&tmp_pos);
    }

    #[test]
    fn public_sketch_index_and_packer_zero_touch_0_vs_256_confined_items() {
        use liminika_liminal::{
            POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, PolicyTag, RESTRICT_LOCAL_ONLY,
            RESTRICT_NO_EGRESS,
        };
        use liminika_llm::confinement::{BoundaryTextItem, PackScope};
        use liminika_llm::packer::{
            BudgetHint, PackCandidate, PackPriority, pack_for_scope, pack_public_context,
        };
        use liminika_llm::sketcher::{
            CalibratedSketchIndex, SketchAnchorRole, SketchCalibrationConfig,
        };

        let mut idx_0 = CalibratedSketchIndex::new(SketchCalibrationConfig::default());
        let mut idx_256 = CalibratedSketchIndex::new(SketchCalibrationConfig::default());

        let pub_anchors = [
            (
                1u32,
                SketchAnchorRole::Fact,
                "Alpha telemetry headroom is 128",
            ),
            (2u32, SketchAnchorRole::Fact, "Beta latency ceiling is 4096"),
            (
                3u32,
                SketchAnchorRole::Guard,
                "Gamma guard forbids unverified egress",
            ),
        ];
        for (id, role, text) in pub_anchors {
            let item = BoundaryTextItem::public(text);
            assert!(idx_0.register_boundary_anchor(id, role, &item));
            assert!(idx_256.register_boundary_anchor(id, role, &item));
        }
        for i in 0..256u32 {
            let secret_item = BoundaryTextItem::confined(format!(
                "LOCAL_VAULT_SECRET_{i}_ALPHA_BETA_GAMMA_CANARY"
            ));
            assert!(!idx_256.register_boundary_anchor(
                1000 + i,
                SketchAnchorRole::Fact,
                &secret_item,
            ));
        }
        assert_eq!(idx_0.anchor_count(), 3);
        assert_eq!(idx_256.anchor_count(), 3);

        idx_0.calibrate_default();
        idx_256.calibrate_default();
        let q0 = idx_0.query_str("Alpha telemetry headroom");
        let q256 = idx_256.query_str("Alpha telemetry headroom");
        assert_eq!(q0, q256);

        let build_base_cands = || -> Vec<PackCandidate> {
            pub_anchors
                .iter()
                .map(|&(id, _, text)| {
                    PackCandidate::public(id, text, 0.9, PackPriority::GroundedFact)
                })
                .collect()
        };
        let cands_0 = build_base_cands();
        let mut cands_256 = build_base_cands();
        for i in 0..256u32 {
            cands_256.push(PackCandidate {
                id: 1000 + i,
                item: BoundaryTextItem::confined(format!("SECRET_CANARY_PAYLOAD_{i}")),
                score: 0.99,
                priority: PackPriority::GuardRequired,
                policy_tag: PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
                restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
                local_only: true,
            });
        }
        let hint = BudgetHint {
            max_bytes: 512,
            max_chars: 512,
            max_tokens: 128,
            headroom_q7: 128,
            guard_priority: true,
            min_guard_bytes: 64,
            minimal_context: false,
        };
        let mut counter_calls_0 = 0usize;
        let out_0 = pack_public_context(&cands_0, &hint, "\n", |s| {
            counter_calls_0 += 1;
            s.split_whitespace().count()
        });
        let mut counter_calls_256 = 0usize;
        let out_256 = pack_public_context(&cands_256, &hint, "\n", |s| {
            counter_calls_256 += 1;
            s.split_whitespace().count()
        });
        assert!(
            counter_calls_0 > 0,
            "Hit-Count Guard: token counter must fire"
        );
        assert_eq!(counter_calls_0, counter_calls_256);
        assert_eq!(out_0, out_256);

        // Positive control: LocalInclusive packing evaluates confined candidates and calls counter more.
        let mut counter_calls_local = 0usize;
        let _ = pack_for_scope(PackScope::LocalInclusive, &cands_256, &hint, "\n", |s| {
            counter_calls_local += 1;
            s.split_whitespace().count()
        });
        assert!(counter_calls_local > counter_calls_0);
    }
}
