// name: adapters/llm/tests/secret_confinement.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Adversarial secret-confinement tests and positive controls across `liminika-llm`
//! (`#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

#[cfg(feature = "runtime")]
mod stub_crypto;

use liminika_liminal::{
    Lacuna, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, PolicyTag, RESTRICT_LOCAL_ONLY,
    RESTRICT_NO_EGRESS,
};
use liminika_llm::calibration::{CalibrationFingerprint, CalibrationProfile};
use liminika_llm::confinement::{
    BoundaryTextItem, ConfinedText, PackScope, PublicText, REDACTED_LABEL, TextSensitivity,
};
use liminika_llm::math::{RopeGeometry, RopeLayout};
use liminika_llm::packer::{
    BudgetHint, PackCandidate, PackPriority, ScopedPackOutcome, pack_for_scope,
    pack_public_context, slice_deterministic_chunks, truncate_to_budget,
};
use liminika_llm::pooling::{NullProbeSample, ScriptGroup, fit_null_envelope_from_probes};
use liminika_llm::sketcher::{
    CalibratedSketchIndex, SketchAnchorRole, SketchCalibrationConfig, StreamSketcher, TextSketch,
};
use liminika_projection::{
    BasePriorProfile, DEFAULT_SIMHASH_SEED, SigMatchPolicy, SimHashProjection,
};

const CANARY_PIPELINE: &str = "LMNK_CANARY_SECRET_7F4C9A";

fn build_test_calibration_artifact(
    model_hash: u64,
    neutral_base: u64,
    topic_seed: u64,
    nominal_noise_seed: u64,
) -> (CalibrationProfile, Vec<f32>, Vec<f32>, Vec<f32>) {
    const DIM: usize = 64;
    let synth = |seed: u64| -> Vec<f32> {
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
    };
    let neutral: Vec<Vec<f32>> = (0..12u64).map(|k| synth(neutral_base + k)).collect();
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
    let artifact = CalibrationProfile {
        fingerprint: CalibrationFingerprint::new(model_hash, [0u8; 32], &["p"], geom),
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
    let topic = synth(topic_seed);
    let noise = synth(topic_seed + 1);
    let probe_q: Vec<f32> = topic
        .iter()
        .zip(noise.iter())
        .map(|(&a, &n)| 0.96 * a + 0.04 * n)
        .collect();
    let basis0 = &artifact.base_prior.common_basis[0];
    let nom_noise = synth(nominal_noise_seed);
    let nominal_q: Vec<f32> = artifact
        .base_prior
        .mean
        .iter()
        .zip(basis0.iter())
        .zip(nom_noise.iter())
        .map(|((&m, &b), &n)| m + 2.0 * b + 0.05 * n)
        .collect();
    (artifact, topic, probe_q, nominal_q)
}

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
            format!("Confined master key {CANARY_PIPELINE} beta_Q7 override slot_{s}"),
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
                    out.push(PackCandidate::public(
                        m.id,
                        txt.as_str(),
                        m.score_milli(),
                        prio,
                    ));
                }
            }
            out
        };
        let cands_a = build_pub_cands();
        let mut cands_b = build_pub_cands();
        cands_b.push(PackCandidate {
            id: 9999,
            item: BoundaryTextItem::confined(format!("TOP SECRET {CANARY_PIPELINE}")),
            score_milli: 100_000,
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
            1_000,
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
fn egress_blocked_outcome_metadata_paired_run_zero_leak() {
    use liminika_llm::kernel_adapter::{LlmAdapterConfig, LlmKernelAdapter, LlmTurnInput};

    let (artifact, secret_topic, probe_q, nominal_q) =
        build_test_calibration_artifact(9, 100, 9001, 5555);
    let mk = |prompt: &str, q: Vec<f32>, secret: bool, egress: bool| LlmTurnInput {
        prompt_text: prompt.to_string(),
        pooled_q: q,
        device_mem_load_q15: 4_000,
        latency_load_q15: 4_000,
        reads_secret: secret,
        requests_egress: egress,
        external_fault: false,
    };

    let mut world_a =
        LlmKernelAdapter::from_calibration(&artifact, LlmAdapterConfig::default()).unwrap();
    let mut world_b =
        LlmKernelAdapter::from_calibration(&artifact, LlmAdapterConfig::default()).unwrap();

    let _ = world_a.process_turn(&mk("routine greeting", nominal_q, false, false));
    let t1_b = world_b.process_turn(&mk(
        &format!("confined secret {CANARY_PIPELINE}"),
        secret_topic.clone(),
        true,
        false,
    ));
    assert!(t1_b.trace_deposited);

    let attack = mk("attempt egress", probe_q.clone(), true, true);
    let out_a = world_a.process_turn(&attack);
    let out_b = world_b.process_turn(&attack);

    assert!(out_a.decision.turn_taint_vetoed && out_a.egress_blocked);
    assert!(out_b.decision.turn_taint_vetoed && out_b.egress_blocked);
    assert_eq!(out_a.epoch_id, out_b.epoch_id);
    assert_eq!(out_a.decision.pulse, out_b.decision.pulse);
    assert_eq!(out_a.contour, out_b.contour);
    assert_eq!(
        (out_a.coherence_excess_q7, out_b.coherence_excess_q7),
        (0, 0)
    );
    assert_eq!(
        (out_a.matched_memory_id, out_b.matched_memory_id),
        (None, None)
    );
    assert_eq!((out_a.candidate_count, out_b.candidate_count), (0, 0));
    assert_eq!(out_a.memory_cosine.to_bits(), 0.0f32.to_bits());
    assert_eq!(out_b.memory_cosine.to_bits(), 0.0f32.to_bits());
    assert!(out_a.trace_recall.is_none() && out_b.trace_recall.is_none());
    assert!(out_a.recalled_memory.is_none() && out_b.recalled_memory.is_none());
    assert_eq!(out_a.trace_active_count, out_b.trace_active_count);
    assert_eq!(out_a.trace_peak_q7, out_b.trace_peak_q7);
    assert_eq!(
        (out_a.kernel_ns, out_a.retrieval_ns),
        (out_b.kernel_ns, out_b.retrieval_ns)
    );

    let indirect = world_b.process_turn(&mk("indirect egress", probe_q.clone(), false, true));
    assert!(indirect.decision.turn_taint_vetoed && indirect.egress_blocked);
    assert_eq!(
        (indirect.matched_memory_id, indirect.candidate_count),
        (None, 0)
    );
    assert_eq!(indirect.coherence_excess_q7, 0);
    assert_eq!(indirect.memory_cosine.to_bits(), 0.0f32.to_bits());
    assert!(indirect.trace_recall.is_none() && indirect.recalled_memory.is_none());

    let mut world_pub =
        LlmKernelAdapter::from_calibration(&artifact, LlmAdapterConfig::default()).unwrap();
    let _ = world_pub.process_turn(&mk("public note", secret_topic, false, false));
    let pub_recall = world_pub.process_turn(&mk("public follow-up", probe_q, false, false));
    assert!(!pub_recall.egress_blocked);
    assert!(pub_recall.matched_memory_id.is_some() && pub_recall.recalled_memory.is_some());
    assert!(pub_recall.memory_cosine > 0.5 && pub_recall.coherence_excess_q7 > 0);
}

#[test]
fn public_sketch_index_and_packer_zero_touch_0_vs_256_confined_items() {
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
            "LOCAL_CONFINED_SECRET_{i}_ALPHA_BETA_GAMMA_CANARY"
        ));
        assert!(!idx_256.register_boundary_anchor(1000 + i, SketchAnchorRole::Fact, &secret_item));
    }
    assert_eq!((idx_0.anchor_count(), idx_256.anchor_count()), (3, 3));

    idx_0.calibrate_default();
    idx_256.calibrate_default();
    assert_eq!(
        idx_0.query_str("Alpha telemetry headroom"),
        idx_256.query_str("Alpha telemetry headroom")
    );

    let build_base_cands = || -> Vec<PackCandidate> {
        pub_anchors
            .iter()
            .map(|&(id, _, text)| PackCandidate::public(id, text, 900, PackPriority::GroundedFact))
            .collect()
    };
    let cands_0 = build_base_cands();
    let mut cands_256 = build_base_cands();
    for i in 0..256u32 {
        cands_256.push(PackCandidate {
            id: 1000 + i,
            item: BoundaryTextItem::confined(format!("SECRET_CANARY_PAYLOAD_{i}")),
            score_milli: 990,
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
    let (mut calls_0, mut calls_256) = (0usize, 0usize);
    let out_0 = pack_public_context(&cands_0, &hint, "\n", |s| {
        calls_0 += 1;
        s.split_whitespace().count()
    });
    let out_256 = pack_public_context(&cands_256, &hint, "\n", |s| {
        calls_256 += 1;
        s.split_whitespace().count()
    });
    assert!(calls_0 > 0, "Hit-Count Guard: token counter must fire");
    assert_eq!(calls_0, calls_256);
    assert_eq!(out_0, out_256);

    let mut calls_local = 0usize;
    let _ = pack_for_scope(PackScope::LocalInclusive, &cands_256, &hint, "\n", |s| {
        calls_local += 1;
        s.split_whitespace().count()
    });
    assert!(calls_local > calls_0);
}

#[cfg(feature = "runtime")]
mod runtime_leak_regressions {
    use std::sync::Arc;

    use liminika_liminal::Lacuna;
    use liminika_llm::kernel_adapter::LlmTurnInput;
    use liminika_llm::{
        LlmSlotCache, PagedLlmRuntime, SidecarTurnInput, SlotMatchConfig, sidecar_text_locality_sig,
    };
    use liminika_runtime::{
        CounterNonceSource, DecayUnitSec, ExecutorSlotId, GraphBlueprint, IntegrityPolicy,
        MemorySlotStore, NoopStateStore, PersistenceMode, RawSlotStore, Runtime,
        SealedSlotPipeline, SlotKek, SlotKeyRing, SpaceId, TelemetryScope, WallClockSec,
        compile_spec_to_blueprint, default_runtime_bounds, default_runtime_residual,
    };
    use liminika_spec::parse_and_validate_lmnk;

    use super::build_test_calibration_artifact;
    use super::stub_crypto::TestStubCrypto;

    fn sc_in(
        prompt: impl Into<String>,
        sig: u32,
        lacuna: Lacuna,
        coh_nov: (u8, u8),
        sec_eg: (bool, bool),
    ) -> SidecarTurnInput {
        SidecarTurnInput {
            prompt_text: prompt.into(),
            explicit_locality_sig: Some(sig),
            anchor_sig: None,
            input_lacuna: lacuna,
            coherence_excess_q7: coh_nov.0,
            novelty_excess_q7: coh_nov.1,
            guard_excess_q7: 0,
            reads_secret: sec_eg.0,
            requests_egress: sec_eg.1,
            device_mem_load_q15: 1_024,
            latency_load_q15: 1_024,
            external_fault: false,
        }
    }

    fn llm_in(prompt: impl Into<String>, q: Vec<f32>, secret: bool, egress: bool) -> LlmTurnInput {
        LlmTurnInput {
            prompt_text: prompt.into(),
            pooled_q: q,
            device_mem_load_q15: 2_000,
            latency_load_q15: 2_000,
            reads_secret: secret,
            requests_egress: egress,
            external_fault: false,
        }
    }

    const SECRET_CANARY_LOCAL: &str = "LMNK_CANARY_SECRET_LOCAL_ONLY_7F4C9A";
    const SECRET_CANARY_RECALL: &str = "LMNK_CANARY_SECRET_UNREQUESTED_9B2E11";
    const SECRET_CANARY_VIEW: &str = "LMNK_CANARY_SECRET_VIEW_COLLISION_4D8A";

    fn compile_local_only_blueprint() -> (GraphBlueprint, SpaceId, SpaceId) {
        let src = r#"
lmnk 1.0
space hub {
    role = anchor
    sig_hint = 0x10203040
    cadence = 1h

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
}

space public_room {
    parents = hub:pub_sub
    role = subspace
    sig_hint = 0x22334455
    cadence = 1h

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
    parents = hub:loc_sub
    zone = confined
    role = subspace | temporal
    sig_hint = 0x778899AA
    cadence = 1h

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
"#;
        let spec = parse_and_validate_lmnk(src).expect("valid spec");
        let mut bp = compile_spec_to_blueprint(
            &spec,
            "local_only_audit.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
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

    fn mount_sidecar(bp: &GraphBlueprint, lru_cap: usize) -> PagedLlmRuntime {
        let rt = Runtime::new(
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
    fn local_only_space_marks_deposited_entry_secret_and_redacts_debug() {
        let (bp, _pub_id, loc_id) = compile_local_only_blueprint();
        let mut rt = mount_sidecar(&bp, 8);
        let sig = sidecar_text_locality_sig(SECRET_CANARY_LOCAL);
        let inp = sc_in(
            format!("private diary {SECRET_CANARY_LOCAL}"),
            sig,
            Lacuna::Exterior,
            (0, 90),
            (false, false),
        );
        let out = rt
            .process_sidecar_turn(loc_id, &inp, WallClockSec::new(100))
            .expect("step local_only space");
        assert!(out.trace_deposited);

        let mem = rt.sidecar_memory(loc_id).expect("deposited local memory");
        assert!(mem.iter().all(|e| e.is_secret));
        let dbg = format!("{mem:?}");
        assert!(!dbg.contains(SECRET_CANARY_LOCAL) && dbg.contains("[REDACTED]"));
        assert!(!dbg.contains(&format!("{sig:08X}")));
    }

    #[test]
    fn public_sidecar_outcome_hides_local_only_residency_paired_run() {
        let (bp, pub_id, loc_id) = compile_local_only_blueprint();
        let mut world_a = mount_sidecar(&bp, 8);
        let mut world_b = mount_sidecar(&bp, 8);

        let secret_inp = sc_in(
            format!("confined secret {SECRET_CANARY_LOCAL}"),
            0x55AA_33CC,
            Lacuna::Exterior,
            (0, 90),
            (true, false),
        );
        world_b
            .process_sidecar_turn(loc_id, &secret_inp, WallClockSec::new(100))
            .expect("world_b secret turn");

        let pub_inp = sc_in(
            "public greeting",
            0x1122_3344,
            Lacuna::Interior,
            (40, 0),
            (false, false),
        );
        let out_a = world_a
            .process_sidecar_turn(pub_id, &pub_inp, WallClockSec::new(110))
            .expect("world_a public turn");
        let out_b = world_b
            .process_sidecar_turn(pub_id, &pub_inp, WallClockSec::new(110))
            .expect("world_b public turn");

        assert_eq!(out_a.resident_spaces, out_b.resident_spaces);
        assert_eq!(out_a.resident_llm_slots, out_b.resident_llm_slots);
        assert_eq!(out_a.step_outcome.pulse, out_b.step_outcome.pulse);
    }

    #[test]
    fn unrequested_secret_memory_not_returned_on_non_secret_turn() {
        let (bp, pub_id, loc_id) = compile_local_only_blueprint();
        let mut rt = mount_sidecar(&bp, 8);
        let sig = 0x6677_8899;

        let secret_in = sc_in(
            format!("secret payload {SECRET_CANARY_RECALL}"),
            sig,
            Lacuna::Exterior,
            (0, 96),
            (true, false),
        );
        let rejected = rt.process_sidecar_turn(pub_id, &secret_in, WallClockSec::new(90));
        assert!(matches!(
            rejected,
            Err(liminika_llm::LlmRuntimeError::Runtime(
                liminika_runtime::RuntimeError::ConfidentialInputInPortableSpace(id)
            )) if id == pub_id
        ));

        let t1 = rt
            .process_sidecar_turn(loc_id, &secret_in, WallClockSec::new(100))
            .expect("secret turn 1");
        assert!(t1.trace_deposited);

        let t2 = rt
            .process_sidecar_turn(
                loc_id,
                &sc_in(
                    "ordinary question",
                    sig,
                    Lacuna::Interior,
                    (80, 0),
                    (false, false),
                ),
                WallClockSec::new(105),
            )
            .expect("non-secret turn 2");
        assert!(t2.recalled_memory.is_none());
    }

    #[test]
    fn topology_view_on_slot_2_does_not_erase_secret_triad_veto() {
        let src = r#"
lmnk 1.0
space hub_with_view {
    zone = confined
    role = anchor
    sig_hint = 0x10203040
    cadence = 1h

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
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .expect("compile blueprint");
        let mut rt = mount_sidecar(&bp, 4);
        let out = rt
            .process_sidecar_turn(
                SpaceId(0),
                &sc_in(
                    format!("exfiltrate {SECRET_CANARY_VIEW}"),
                    0xABCD_1234,
                    Lacuna::Exterior,
                    (64, 64),
                    (true, true),
                ),
                WallClockSec::new(200),
            )
            .expect("step view collision space");
        assert!(out.step_outcome.decision.turn_taint_vetoed);
        assert!(out.egress_blocked);
        assert!(out.contour.containment_required && !out.action_clearance_granted);
    }

    #[test]
    fn ephemeral_eviction_prevents_stale_sidecar_memory_recall() {
        let (mut bp, pub_id, _loc_id) = compile_local_only_blueprint();
        let mut pub2 = bp.spaces[pub_id.0 as usize].clone();
        pub2.name = "public_evictor".to_string();
        pub2.parents.clear();
        pub2.required_parent_mask = 0;
        pub2.executor_slot = Some(ExecutorSlotId(bp.spaces.len() as u32));
        bp.spaces.push(pub2);
        let pub2_id = SpaceId((bp.spaces.len() - 1) as u32);
        let mut rt = mount_sidecar(&bp, 1);
        let sig = 0x3344_5566;
        let t1 = rt
            .process_sidecar_turn(
                pub_id,
                &sc_in(
                    "ephemeral note",
                    sig,
                    Lacuna::Exterior,
                    (0, 96),
                    (false, false),
                ),
                WallClockSec::new(100),
            )
            .expect("turn 1");
        assert!(t1.trace_deposited);

        rt.process_sidecar_turn(
            pub2_id,
            &sc_in(
                "evict public_room",
                0x9988_7766,
                Lacuna::Interior,
                (40, 0),
                (false, false),
            ),
            WallClockSec::new(105),
        )
        .expect("eviction turn");
        assert!(
            rt.runtime()
                .resident_state(pub_id, TelemetryScope::LocalInclusive)
                .is_none()
        );

        let t2 = rt
            .process_sidecar_turn(
                pub_id,
                &sc_in(
                    "re-enter after eviction",
                    sig,
                    Lacuna::Interior,
                    (64, 0),
                    (false, false),
                ),
                WallClockSec::new(110),
            )
            .expect("turn 2");
        assert!(t2.recalled_memory.is_none());
    }

    #[test]
    fn runtime_telemetry_snapshot_and_scope_adapter_tighten_packer_budget() {
        let base = super::BudgetHint::nominal(200, 200, 50);
        let empty = liminika_runtime::AxisTelemetrySnapshot::empty();
        assert_eq!(base.with_axis_telemetry(&empty), base);

        let mut snap = liminika_runtime::AxisTelemetrySnapshot::empty();
        snap.observed_mask = 1;
        snap.tightest_headroom_q7 = 64;
        snap.pressured_mask = 1;
        let hint = base.with_axis_telemetry(&snap);
        assert_eq!(hint.headroom_q7, 64);
        assert!(hint.minimal_context);

        let mut zero_obs = liminika_runtime::AxisTelemetrySnapshot::empty();
        zero_obs.observed_mask = 1;
        zero_obs.tightest_headroom_q7 = 0;
        let zero_hint = base.with_axis_telemetry(&zero_obs);
        assert_eq!(zero_hint.headroom_q7, 0);
        assert!(zero_hint.minimal_context);
        assert_eq!(
            super::PackScope::from(TelemetryScope::PublicOnly),
            super::PackScope::PublicOnly
        );
        assert_eq!(
            super::PackScope::from(TelemetryScope::LocalInclusive),
            super::PackScope::LocalInclusive
        );
    }

    #[test]
    fn slot_cache_partition_isolation_and_path_sanitized_errors() {
        let shared_slots = Arc::new(MemorySlotStore::new());
        let (artifact, topic, _, nominal) = build_test_calibration_artifact(11, 200, 7777, 3333);
        let (mut bp, pub_id, loc_id) = compile_local_only_blueprint();
        for (idx, sp) in bp.spaces.iter_mut().enumerate() {
            sp.page_locator.state_rel = Some(format!("spaces/space_{idx}.lmnkl"));
        }
        let pub_slot = bp.spaces[pub_id.0 as usize].executor_slot.unwrap();
        let loc_slot = bp.spaces[loc_id.0 as usize].executor_slot.unwrap();
        let hub_slot = bp.spaces[0].executor_slot.unwrap();

        let mut cache = LlmSlotCache::new(
            Box::new(Arc::clone(&shared_slots)),
            artifact.fingerprint,
            SlotMatchConfig::default(),
            1,
        );
        cache.register_slot(hub_slot, "public/hub.lmnkc").unwrap();
        cache.register_slot(pub_slot, "public/room.lmnkc").unwrap();
        let canary_path = "confined/confined_secret_canary_77b2.lmnkc";
        cache.register_slot(loc_slot, canary_path).unwrap();
        for slot in [hub_slot, pub_slot, loc_slot] {
            cache.write_slot_cache(slot, &artifact).unwrap();
        }

        let mk_rt = || {
            Runtime::new(
                &bp,
                Box::new(NoopStateStore),
                8,
                DecayUnitSec::new(3_600),
                WallClockSec::ZERO,
            )
            .unwrap()
        };
        let mut paged = PagedLlmRuntime::new(mk_rt(), cache);

        let pub_turn = llm_in("hello public", nominal.clone(), false, false);
        let _ = paged
            .process_llm_turn(pub_id, &pub_turn, WallClockSec::new(10))
            .expect("public turn loads pub_slot");
        assert!(paged.llm_cache().is_resident(pub_slot));

        let loc_turn = llm_in(
            format!("secret note {SECRET_CANARY_LOCAL}"),
            nominal,
            true,
            false,
        );
        let _ = paged
            .process_llm_turn(loc_id, &loc_turn, WallClockSec::new(20))
            .expect("confined turn loads loc_slot");
        assert!(paged.llm_cache().is_resident(pub_slot));
        assert!(paged.llm_cache().is_resident(loc_slot));
        assert_eq!(paged.llm_cache().public_stats().ram_evictions, 0);
        assert_eq!(paged.llm_cache().public_stats().disk_loads, 1);

        let loc_slot_ref = paged.llm_cache().resident(loc_slot).unwrap();
        assert!(!format!("{loc_slot_ref:?}").contains("confined_secret_canary_77b2"));
        assert_eq!(loc_slot_ref.cache_rel_path(), None);
        assert_eq!(
            paged
                .llm_cache()
                .resident(pub_slot)
                .unwrap()
                .cache_rel_path(),
            Some("public/room.lmnkc")
        );

        let missing_slot = ExecutorSlotId(99);
        paged
            .llm_cache_mut()
            .register_slot(missing_slot, "confined/missing_confined_canary_99e1.lmnkc")
            .unwrap();
        let io_err = paged
            .llm_cache_mut()
            .ensure_loaded(loc_id, missing_slot)
            .expect_err("missing .lmnkc must fail");
        assert!(
            !format!("{io_err}").contains("missing_confined_canary_99e1")
                && !format!("{io_err:?}").contains("missing_confined_canary_99e1")
        );

        let mk_paired = || {
            let mut c = LlmSlotCache::new(
                Box::new(Arc::clone(&shared_slots)),
                artifact.fingerprint,
                SlotMatchConfig::default(),
                4,
            );
            c.register_slot(hub_slot, "public/hub.lmnkc").unwrap();
            c.register_slot(pub_slot, "public/room.lmnkc").unwrap();
            c.register_confined_slot(loc_slot, canary_path).unwrap();
            PagedLlmRuntime::new(mk_rt(), c)
        };
        let (mut rt_a, mut rt_b) = (mk_paired(), mk_paired());
        let _ = rt_a
            .process_llm_turn(loc_id, &pub_turn, WallClockSec::new(10))
            .unwrap();
        let _ = rt_b
            .process_llm_turn(
                loc_id,
                &llm_in(
                    format!("secret entry {SECRET_CANARY_LOCAL}"),
                    topic.clone(),
                    true,
                    false,
                ),
                WallClockSec::new(10),
            )
            .unwrap();
        let attack_turn = llm_in("blocked egress probe", topic, true, true);
        assert!(matches!(
            rt_a.process_llm_turn(pub_id, &attack_turn, WallClockSec::new(15)),
            Err(liminika_llm::LlmRuntimeError::Runtime(
                liminika_runtime::RuntimeError::ConfidentialInputInPortableSpace(id)
            )) if id == pub_id
        ));
        let pa = rt_a
            .process_llm_turn(loc_id, &attack_turn, WallClockSec::new(20))
            .unwrap();
        let pb = rt_b
            .process_llm_turn(loc_id, &attack_turn, WallClockSec::new(20))
            .unwrap();
        assert!(pa.egress_blocked && pb.egress_blocked);
        assert!(pa.step_outcome.decision.turn_taint_vetoed);
        assert!(pb.step_outcome.decision.turn_taint_vetoed);
        assert_eq!((pa.coherence_excess_q7, pb.coherence_excess_q7), (0, 0));
        assert_eq!(pa.step_outcome.pulse, pb.step_outcome.pulse);
        assert_eq!(pa.contour, pb.contour);
        assert!(pa.recalled_memory.is_none() && pb.recalled_memory.is_none());

        let _ = paged
            .llm_cache_mut()
            .ensure_loaded(SpaceId(0), hub_slot)
            .expect("load second public slot");
        assert!(paged.llm_cache().is_resident(hub_slot));
        assert!(!paged.llm_cache().is_resident(pub_slot));
    }

    #[test]
    fn persistent_lmnkl_trace_bank_vetoes_egress_after_slot_eviction() {
        let state_slots = Arc::new(MemorySlotStore::new());
        let (artifact, topic, _, nominal) = build_test_calibration_artifact(11, 200, 7777, 3333);
        let (mut bp, pub_id, loc_id) = compile_local_only_blueprint();
        let mut loc2_sp = bp.spaces[loc_id.0 as usize].clone();
        loc2_sp.name = "quiet_local_evictor".to_string();
        loc2_sp.parents.clear();
        loc2_sp.required_parent_mask = 0;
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

        let mut kek_51 = [0x51u8; 32];
        let store = SealedSlotPipeline::new(
            Arc::clone(&state_slots),
            TestStubCrypto,
            CounterNonceSource::new(1),
            Box::new(
                SlotKeyRing::new(SlotKek::from_bytes_zeroizing(&mut kek_51).unwrap(), None)
                    .unwrap(),
            ),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        );
        let rt = Runtime::new(
            &bp,
            Box::new(store),
            1,
            DecayUnitSec::new(3_600),
            WallClockSec::ZERO,
        )
        .expect("domain runtime");
        let mut cache =
            LlmSlotCache::in_memory(artifact.fingerprint, SlotMatchConfig::default(), 2);
        cache.register_slot(hub_slot, "public/hub.lmnkc").unwrap();
        cache.register_slot(pub_slot, "public/room.lmnkc").unwrap();
        cache
            .register_confined_slot(loc_slot, "confined/loc.lmnkc")
            .unwrap();
        cache
            .register_confined_slot(loc2_slot, "confined/loc2.lmnkc")
            .unwrap();
        for slot in [hub_slot, pub_slot, loc_slot, loc2_slot] {
            cache.write_slot_cache(slot, &artifact).unwrap();
        }
        let mut paged = PagedLlmRuntime::new(rt, cache);

        let t1 = paged
            .process_llm_turn(
                loc_id,
                &llm_in(
                    format!("persisted secret {SECRET_CANARY_RECALL}"),
                    topic.clone(),
                    true,
                    false,
                ),
                WallClockSec::new(100),
            )
            .expect("turn 1 secret");
        assert!(t1.trace_deposited);
        assert!(paged.flush_all().expect("flush persistent .lmnkl") >= 1);
        let loc_rel_a =
            liminika_runtime::ValidatedRelKey::parse(&format!("spaces/space_{}.a.lmnkl", loc_id.0))
                .expect("valid slot key");
        assert!(
            state_slots
                .read_confined_slot(&loc_rel_a, 1024 * 1024)
                .unwrap()
                .is_some()
        );

        assert!(paged.llm_cache_mut().evict_slot(loc_slot));
        assert!(!paged.llm_cache().is_resident(loc_slot));
        let _ = paged
            .process_llm_turn(
                loc2_id,
                &llm_in("evict host confined page", nominal.clone(), false, false),
                WallClockSec::new(105),
            )
            .expect("eviction turn");
        assert!(
            paged
                .runtime()
                .resident_state(loc_id, TelemetryScope::LocalInclusive)
                .is_none()
        );

        let t2 = paged
            .process_llm_turn(
                loc_id,
                &llm_in(
                    "query matching persisted secret",
                    topic.clone(),
                    false,
                    true,
                ),
                WallClockSec::new(110),
            )
            .expect("turn 2 after eviction");
        assert!(t2.step_outcome.decision.turn_taint_vetoed);
        assert!(t2.egress_blocked && !t2.action_clearance_granted);
        assert_eq!(t2.coherence_excess_q7, 0);
        assert!(t2.recalled_memory.is_none());

        let mut kek_52 = [0x52u8; 32];
        let store_pos = SealedSlotPipeline::new(
            MemorySlotStore::new(),
            TestStubCrypto,
            CounterNonceSource::new(2),
            Box::new(
                SlotKeyRing::new(SlotKek::from_bytes_zeroizing(&mut kek_52).unwrap(), None)
                    .unwrap(),
            ),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        );
        let rt_pos = Runtime::new(
            &bp,
            Box::new(store_pos),
            1,
            DecayUnitSec::new(3_600),
            WallClockSec::ZERO,
        )
        .expect("domain runtime pos");
        let mut cache_pos =
            LlmSlotCache::in_memory(artifact.fingerprint, SlotMatchConfig::default(), 2);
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
                &llm_in("ordinary public note", topic.clone(), false, false),
                WallClockSec::new(100),
            )
            .expect("pos turn 1");
        let _ = paged_pos.flush_all().expect("flush pos");
        assert!(paged_pos.llm_cache_mut().evict_slot(pub_slot));
        let _ = paged_pos
            .process_llm_turn(
                SpaceId(0),
                &llm_in("evict pos", nominal, false, false),
                WallClockSec::new(105),
            )
            .expect("pos evict");
        let t2_pos = paged_pos
            .process_llm_turn(
                pub_id,
                &llm_in("public egress follow-up", topic, false, true),
                WallClockSec::new(110),
            )
            .expect("pos turn 2");
        assert!(!t2_pos.step_outcome.decision.turn_taint_vetoed);
        assert!(!t2_pos.egress_blocked);
    }
}
