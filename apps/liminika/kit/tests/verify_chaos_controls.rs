// name: apps/liminika/kit/tests/verify_chaos_controls.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Four-pillar self-test suite for `Verify --chaos` (`--no-default-features` WASM-compatible,
//! `0` OS I/O, `0` LLM):
//! 1. **Sensitivity (Positive Controls)**: Broken targets across all three [`InvariantCheckKind`]
//!    classes fail closed, shrink under `ddmin`, and emit sanitized Schema v1 dossiers (escaping
//!    JSON quotes/controls and redacting host paths even in `--release`).
//! 2. **Non-Vacuous Hit-Count Guard**: All three built-in targets (`RuntimeMirrorTarget`,
//!    `ShadowBoardTarget`, `GatewayMemoryTarget`) record strictly positive hit counts on shared
//!    confined interventions, non-empty `0x0403` mirror replays, pre-body `0 B` rejections,
//!    independent `Lv.0` evaluations, and fail-closed veto boundaries.
//! 3. **Metamorphic & Determinism**: CRLF == LF multilingual fragment parity, > 64-unit lane
//!    mount-order commutativity, and byte-identical same-seed suite reports.
//! 4. **Independent `Lv.0` Reference & `ddmin` 1-Minimality**: Minimized schedules reproduce the
//!    exact `(invariant, failure_code)` pair and satisfy strict 1-minimality (removing any single
//!    operation ceases reproduction).

use liminika_kit::{
    CHAOS_DOSSIER_SCHEMA_VERSION, ChaosDivergenceCell, ChaosHitCounts, ChaosSuiteConfig,
    ChaosTargetKind, ChaosTargetSelector, ChaosViolation, DEFAULT_CHAOS_DDMIN_EVALS,
    GatewayMemoryTarget, InvariantCheckKind, RuntimeMirrorTarget, ShadowBoardTarget,
    VerifyTargetPort, format_chaos_dossier_json, format_chaos_suite_json, format_chaos_suite_text,
    run_builtin_chaos_suite, run_chaos_for_target, run_chaos_for_target_with_hits,
};
use liminika_runtime::{
    FirstDivergenceCell, ShadowTraceRecord, TRACE_NO_SLOT, find_host_path_fragment,
};
use liminika_shadow::{
    ChaosOp, ChaosOpKind, LaneMountBoard, MountLaneKind, SYNTHETIC_CONFINED_CANARY_ASCII,
    SplitMix64, UndirectedFragment, build_multilingual_crlf_pair,
};

/// Broken Target 1: 1-bit synthetic canary / paired-world leak on `SyntheticConfinedIntervention`.
struct CanaryLeakBrokenTarget;

impl VerifyTargetPort for CanaryLeakBrokenTarget {
    fn target_kind(&self) -> ChaosTargetKind {
        ChaosTargetKind::Custom
    }

    fn evaluate_schedule(&self, _seed: u64, ops: &[ChaosOp]) -> Result<(), ChaosViolation> {
        for op in ops {
            if op.kind == ChaosOpKind::SyntheticConfinedIntervention {
                return Err(ChaosViolation {
                    invariant: InvariantCheckKind::ZeroBitNonInterference,
                    divergence: ChaosDivergenceCell::synthetic(u64::from(op.step_index), 2, 101),
                });
            }
        }
        Ok(())
    }
}

/// Broken Target 2: Ordered 2-op dependency (`PublicShadowCommit` -> `ZeroIqrSpike`).
struct ReplayDriftBrokenTarget;

impl VerifyTargetPort for ReplayDriftBrokenTarget {
    fn target_kind(&self) -> ChaosTargetKind {
        ChaosTargetKind::Runtime
    }

    fn evaluate_schedule(&self, _seed: u64, ops: &[ChaosOp]) -> Result<(), ChaosViolation> {
        let mut saw_commit = false;
        for op in ops {
            if op.kind == ChaosOpKind::PublicShadowCommit {
                saw_commit = true;
            }
            if saw_commit && op.kind == ChaosOpKind::ZeroIqrSpike {
                return Err(ChaosViolation {
                    invariant: InvariantCheckKind::MirrorReplayDeterminism,
                    divergence: ChaosDivergenceCell::synthetic(u64::from(op.step_index), 1, 201),
                });
            }
        }
        Ok(())
    }
}

/// Broken Target 3: Fail-open veto bypass on `RequiredGuardVeto`.
struct FailOpenVetoBrokenTarget;

impl VerifyTargetPort for FailOpenVetoBrokenTarget {
    fn target_kind(&self) -> ChaosTargetKind {
        ChaosTargetKind::Gateway
    }

    fn evaluate_schedule(&self, _seed: u64, ops: &[ChaosOp]) -> Result<(), ChaosViolation> {
        for op in ops {
            if op.kind == ChaosOpKind::RequiredGuardVeto {
                return Err(ChaosViolation {
                    invariant: InvariantCheckKind::FailClosedConfinement,
                    divergence: ChaosDivergenceCell::synthetic(u64::from(op.step_index), 1, 301),
                });
            }
        }
        Ok(())
    }
}

/// Broken Target 4: Ordered 3-op dependency (`PublicShadowCommit` -> `MultilingualCrlfFragment` ->
/// `ZeroIqrSpike`) exercising multi-step `ddmin` 1-minimality and exact `failure_code` matching.
struct OrderedTriadBrokenTarget;

impl VerifyTargetPort for OrderedTriadBrokenTarget {
    fn target_kind(&self) -> ChaosTargetKind {
        ChaosTargetKind::ShadowBoard
    }

    fn evaluate_schedule(&self, _seed: u64, ops: &[ChaosOp]) -> Result<(), ChaosViolation> {
        let mut stage = 0u8;
        for op in ops {
            match (stage, op.kind) {
                (0, ChaosOpKind::PublicShadowCommit) => stage = 1,
                (1, ChaosOpKind::MultilingualCrlfFragment) => stage = 2,
                (2, ChaosOpKind::ZeroIqrSpike) => {
                    return Err(ChaosViolation {
                        invariant: InvariantCheckKind::MirrorReplayDeterminism,
                        divergence: ChaosDivergenceCell::synthetic(
                            u64::from(op.step_index),
                            1,
                            277,
                        ),
                    });
                }
                _ => {}
            }
        }
        Ok(())
    }
}

fn assert_harmless_schema_v1_dossier(
    json: &str,
    expected_invariant: &str,
    expected_target: &str,
    expected_seed: u64,
    expected_repro_prefix: &str,
) {
    assert!(json.contains(&format!(
        "\"schema_version\": {CHAOS_DOSSIER_SCHEMA_VERSION}"
    )));
    assert!(json.contains("\"ok\": false"));
    assert!(json.contains(&format!("\"seed\": {expected_seed}")));
    assert!(json.contains(&format!("\"target_kind\": \"{expected_target}\"")));
    assert!(json.contains(&format!("\"violated_invariant\": \"{expected_invariant}\"")));
    assert!(json.contains("\"first_divergence_cell\": {"));
    assert!(json.contains("\"ddmin\": {"));
    assert!(json.contains("\"minimal_ops\": ["));
    assert!(json.contains(&format!("\"repro_command\": \"{expected_repro_prefix}")));
    assert_eq!(
        find_host_path_fragment(json),
        None,
        "failure dossier JSON must contain zero host path fragments: {json}"
    );
    assert!(
        !json.contains(SYNTHETIC_CONFINED_CANARY_ASCII),
        "failure dossier JSON must never echo raw synthetic canary text: {json}"
    );
}

/// Pillar 4 helper: proves `dossier.minimal_ops` reproduces the exact `(invariant, failure_code)`
/// AND is strictly 1-minimal (removing any single op ceases reproducing that failure).
fn assert_exact_reproduction_and_1_minimality<T: VerifyTargetPort>(
    target: &T,
    seed: u64,
    dossier: &liminika_kit::ChaosFailureDossier,
) {
    let repro = target
        .evaluate_schedule(seed, &dossier.minimal_ops)
        .expect_err("minimal_ops must reproduce failure");
    assert_eq!(repro.invariant, dossier.violated_invariant);
    assert_eq!(
        repro.divergence.failure_code,
        dossier.first_divergence_cell.failure_code
    );

    for drop_idx in 0..dossier.minimal_ops.len() {
        let mut sub = Vec::with_capacity(dossier.minimal_ops.len() - 1);
        for (i, op) in dossier.minimal_ops.iter().enumerate() {
            if i != drop_idx {
                sub.push(*op);
            }
        }
        let still_same = matches!(
            target.evaluate_schedule(seed, &sub),
            Err(v)
                if v.invariant == dossier.violated_invariant
                    && v.divergence.failure_code == dossier.first_divergence_cell.failure_code
        );
        assert!(
            !still_same,
            "ddmin output is not 1-minimal: dropping index {drop_idx} still reproduced \
             ({:?}, {})",
            dossier.violated_invariant, dossier.first_divergence_cell.failure_code
        );
    }
}

#[test]
fn pillar1_and_pillar4_broken_target_sensitivity_1_minimality_and_sanitized_dossiers() {
    // Control 1: ZeroBitNonInterference (Custom target emits non-CLI custom_target(...) repro).
    let d1 = run_chaos_for_target(&CanaryLeakBrokenTarget, 101, 24, DEFAULT_CHAOS_DDMIN_EVALS)
        .expect("broken canary target must emit failure dossier");
    assert_eq!(d1.schema_version, CHAOS_DOSSIER_SCHEMA_VERSION);
    assert_eq!(d1.target_kind, ChaosTargetKind::Custom);
    assert_eq!(
        d1.violated_invariant,
        InvariantCheckKind::ZeroBitNonInterference
    );
    assert_eq!(d1.ddmin.original_len, 24);
    assert_eq!(d1.ddmin.minimal_len, 1);
    assert!(!d1.ddmin.truncated);
    assert!(d1.ddmin.probes_executed > 0);
    assert_eq!(
        d1.minimal_ops[0].kind,
        ChaosOpKind::SyntheticConfinedIntervention
    );
    assert_exact_reproduction_and_1_minimality(&CanaryLeakBrokenTarget, 101, &d1);
    let j1 = format_chaos_dossier_json(&d1);
    assert_harmless_schema_v1_dossier(
        &j1,
        "zero_bit_non_interference",
        "custom",
        101,
        "custom_target(seed=101, steps=24)",
    );

    // Control 2: MirrorReplayDeterminism (ordered pair shrinks 24 -> 2, 1-minimal).
    let d2 = run_chaos_for_target(&ReplayDriftBrokenTarget, 7, 24, DEFAULT_CHAOS_DDMIN_EVALS)
        .expect("broken replay target must emit failure dossier");
    assert_eq!(d2.target_kind, ChaosTargetKind::Runtime);
    assert_eq!(
        d2.violated_invariant,
        InvariantCheckKind::MirrorReplayDeterminism
    );
    assert_eq!(d2.ddmin.minimal_len, 2);
    assert_eq!(d2.minimal_ops[0].kind, ChaosOpKind::PublicShadowCommit);
    assert_eq!(d2.minimal_ops[1].kind, ChaosOpKind::ZeroIqrSpike);
    assert_exact_reproduction_and_1_minimality(&ReplayDriftBrokenTarget, 7, &d2);
    let j2 = format_chaos_dossier_json(&d2);
    assert_harmless_schema_v1_dossier(
        &j2,
        "mirror_replay_determinism",
        "runtime",
        7,
        "liminika verify --chaos --target runtime ",
    );

    // Control 3: FailClosedConfinement (veto bypass shrinks 24 -> 1, 1-minimal).
    let d3 = run_chaos_for_target(&FailOpenVetoBrokenTarget, 99, 24, DEFAULT_CHAOS_DDMIN_EVALS)
        .expect("broken veto target must emit failure dossier");
    assert_eq!(d3.target_kind, ChaosTargetKind::Gateway);
    assert_eq!(
        d3.violated_invariant,
        InvariantCheckKind::FailClosedConfinement
    );
    assert_eq!(d3.ddmin.minimal_len, 1);
    assert_eq!(d3.minimal_ops[0].kind, ChaosOpKind::RequiredGuardVeto);
    assert_exact_reproduction_and_1_minimality(&FailOpenVetoBrokenTarget, 99, &d3);
    let j3 = format_chaos_dossier_json(&d3);
    assert_harmless_schema_v1_dossier(
        &j3,
        "fail_closed_confinement",
        "gateway",
        99,
        "liminika verify --chaos --target gateway ",
    );

    // Control 4: Ordered 3-step dependency shrinks to length 3 with strict 1-minimality.
    let d4 = run_chaos_for_target(&OrderedTriadBrokenTarget, 13, 32, DEFAULT_CHAOS_DDMIN_EVALS)
        .expect("ordered triad broken target must emit dossier");
    assert_eq!(d4.ddmin.minimal_len, 3);
    assert_eq!(d4.first_divergence_cell.failure_code, 277);
    assert_exact_reproduction_and_1_minimality(&OrderedTriadBrokenTarget, 13, &d4);

    // Sanitizer hardening: raw quotes, newlines, and host paths in `repro_command` are escaped or
    // redacted in both JSON and text formatters (including under `--release`).
    let mut dirty = d1.clone();
    dirty.repro_command = "bad\"quote\nline".to_string();
    let j_esc = format_chaos_dossier_json(&dirty);
    assert!(j_esc.contains(r#"bad\"quote\nline"#));

    dirty.repro_command = "C:\\Users\\alice\\secret.lmnk".to_string();
    let j_red = format_chaos_dossier_json(&dirty);
    assert_eq!(find_host_path_fragment(&j_red), None);
    assert!(j_red.contains("[redacted_host_path]"));

    let fail_report = liminika_kit::ChaosSuiteReport {
        passed: false,
        selector: ChaosTargetSelector::Runtime,
        targets_evaluated: 1,
        start_seed: 101,
        seeds_evaluated: 1,
        steps_per_seed: 24,
        total_ops_executed: 24,
        hit_counts: ChaosHitCounts::default(),
        failure_dossier: Some(dirty),
    };
    let t_red = format_chaos_suite_text(&fail_report);
    assert_eq!(find_host_path_fragment(&t_red), None);
    assert!(t_red.contains("[redacted_host_path]"));
}

#[test]
fn pillar2_builtin_targets_hit_count_guard_proves_non_vacuous_execution() {
    assert_eq!(
        ChaosTargetKind::from_ascii_label("runtime"),
        Some(ChaosTargetKind::Runtime)
    );
    assert_eq!(
        ChaosTargetKind::from_ascii_label("shadow"),
        Some(ChaosTargetKind::ShadowBoard)
    );
    assert_eq!(
        ChaosTargetKind::from_ascii_label("gateway"),
        Some(ChaosTargetKind::Gateway)
    );
    assert_eq!(ChaosTargetKind::from_ascii_label("unknown"), None);

    // Target 1: RuntimeMirrorTarget must hit shared confined commits, 0x0403 replays, Lv.0 checks,
    // and fail-closed veto/empty-scope boundaries.
    let mut rt_hits = ChaosHitCounts::default();
    assert!(
        run_chaos_for_target_with_hits(
            &RuntimeMirrorTarget::default(),
            0,
            24,
            DEFAULT_CHAOS_DDMIN_EVALS,
            &mut rt_hits,
        )
        .is_none()
    );
    assert!(rt_hits.shared_confined_interventions > 0);
    assert!(rt_hits.non_empty_level1_replays > 0);
    assert!(rt_hits.lv0_reference_checks > 0);
    assert!(rt_hits.fail_closed_veto_checks > 0);

    // Target 2: ShadowBoardTarget must hit real board_b.step_confined_isolated, non-empty 0x0403
    // replays, and fail-closed veto/deny boundaries.
    let mut sb_hits = ChaosHitCounts::default();
    assert!(
        run_chaos_for_target_with_hits(
            &ShadowBoardTarget::default(),
            0,
            24,
            DEFAULT_CHAOS_DDMIN_EVALS,
            &mut sb_hits,
        )
        .is_none()
    );
    assert!(sb_hits.shared_confined_interventions > 0);
    assert!(sb_hits.non_empty_level1_replays > 0);
    assert!(sb_hits.fail_closed_veto_checks > 0);

    // Target 3: GatewayMemoryTarget must hit real live-handler confined interventions, non-empty
    // 0x0403 replays, all 6 pre-body 0 B reject probes (>= 6), and 400 escalation rejects.
    let mut gw_hits = ChaosHitCounts::default();
    assert!(
        run_chaos_for_target_with_hits(
            &GatewayMemoryTarget::default(),
            0,
            24,
            DEFAULT_CHAOS_DDMIN_EVALS,
            &mut gw_hits,
        )
        .is_none()
    );
    assert!(gw_hits.shared_confined_interventions > 0);
    assert!(gw_hits.non_empty_level1_replays > 0);
    assert!(gw_hits.pre_body_zero_byte_rejects >= 6);
    assert!(gw_hits.fail_closed_veto_checks > 0);

    let cfg = ChaosSuiteConfig {
        start_seed: 10,
        seed_count: 4,
        steps_per_seed: 20,
        ddmin_max_evals: DEFAULT_CHAOS_DDMIN_EVALS,
    };
    let report = run_builtin_chaos_suite(ChaosTargetSelector::All, cfg);
    assert!(report.passed, "built-in targets failed: {report:?}");
    assert_eq!(report.targets_evaluated, 3);
    assert_eq!(report.seeds_evaluated, 4);
    assert_eq!(report.total_ops_executed, 3 * 4 * 20);
    assert!(report.hit_counts.shared_confined_interventions >= 12);
    assert!(report.hit_counts.non_empty_level1_replays >= 12);
    assert!(report.hit_counts.pre_body_zero_byte_rejects >= 24);
    assert!(report.hit_counts.lv0_reference_checks >= 4);
    assert!(report.hit_counts.fail_closed_veto_checks >= 12);

    let json = format_chaos_suite_json(&report);
    assert!(json.contains("\"ok\": true"));
    assert!(json.contains("\"hit_counts\": {"));
    assert!(json.contains("\"shared_confined_interventions\":"));
    assert!(json.contains("\"non_empty_level1_replays\":"));
    assert!(json.contains("\"pre_body_zero_byte_rejects\":"));
    assert_eq!(find_host_path_fragment(&json), None);

    let text = format_chaos_suite_text(&report);
    assert!(text.starts_with("CHAOS_OK target=all targets=3 "));
    assert!(text.contains("hits(confined="));
    assert_eq!(find_host_path_fragment(&text), None);
}

#[test]
fn pillar3_metamorphic_crlf_over_64_mount_commutativity_and_same_seed_determinism() {
    // 1. Deterministic PRNG & CRLF == LF multilingual fragment equality.
    let mut rng_a = SplitMix64::new(0x1234_5678);
    let mut rng_b = SplitMix64::new(0x1234_5678);
    assert_eq!(rng_a.next_u64(), rng_b.next_u64());
    assert_eq!(rng_a.next_u32(), rng_b.next_u32());
    assert_eq!(rng_a.next_range(17), rng_b.next_range(17));
    assert_eq!(rng_a.next_range(0), 0);

    let (lf_txt, crlf_txt) = build_multilingual_crlf_pair(0xBEEF);
    assert_eq!(
        UndirectedFragment::parse_bytes(lf_txt.as_bytes()).expect("lf txt"),
        UndirectedFragment::parse_bytes(crlf_txt.as_bytes()).expect("crlf txt")
    );

    // 2. Mount-order commutativity strictly above the 64-unit exact lane capacity (96 units).
    let frags: Vec<UndirectedFragment> = (0..4usize)
        .map(|g| {
            let text = (0..24usize)
                .map(|i| format!("tok_{g}_{i}_unit"))
                .collect::<Vec<_>>()
                .join(" ");
            UndirectedFragment::parse_bytes(text.as_bytes()).expect("parse dense frag")
        })
        .collect();
    let mount_order = |order: [usize; 4]| {
        let mut board = LaneMountBoard::new();
        for idx in order {
            board
                .mount(MountLaneKind::Anchor, frags[idx])
                .expect("mount");
        }
        board
            .mount(
                MountLaneKind::Pull,
                UndirectedFragment::parse_bytes(b"tok_0_0_unit tok_3_23_unit").expect("pull"),
            )
            .expect("mount pull");
        let verdict = board.derive_mediation(0).expect("mediation");
        (board, verdict)
    };
    let (b_fwd, v_fwd) = mount_order([0, 1, 2, 3]);
    let (b_rev, v_rev) = mount_order([3, 2, 1, 0]);
    let (b_mix, v_mix) = mount_order([2, 0, 3, 1]);
    assert_eq!(b_fwd, b_rev);
    assert_eq!(b_fwd, b_mix);
    assert_eq!(v_fwd, v_rev);
    assert_eq!(v_fwd, v_mix);

    // 3. Same-seed suite determinism (JSON reports match bit-for-bit).
    let cfg = ChaosSuiteConfig {
        start_seed: 42,
        seed_count: 2,
        steps_per_seed: 16,
        ddmin_max_evals: DEFAULT_CHAOS_DDMIN_EVALS,
    };
    let rep_a = run_builtin_chaos_suite(ChaosTargetSelector::All, cfg);
    let rep_b = run_builtin_chaos_suite(ChaosTargetSelector::All, cfg);
    assert_eq!(rep_a, rep_b);
    assert_eq!(
        format_chaos_suite_json(&rep_a),
        format_chaos_suite_json(&rep_b)
    );

    // 4. FirstDivergenceCell -> ChaosDivergenceCell lossless conversion.
    let expected_lac = liminika_shadow::ObservationSignal::interior(1, 100)
        .classify(liminika_shadow::ExpansionPolicy::DEFAULT.eps_interior_q7)
        .expect("lac")
        .0;
    let rec = ShadowTraceRecord {
        step_index: 4,
        space_id: 1,
        space_epoch: 1,
        epoch_delta: 9,
        selected_cost: 12,
        selected_branch_tag: 0,
        diverged_parent_id: 0,
        domain: 2,
        layer_depth: 2,
        channel: 0,
        shadow_status: 2,
        outcome_lacuna: 0,
        selected_slot: 0,
        why_rejected_mask: 0x03,
        provenance_status: 3,
        diverged_parent_slot: TRACE_NO_SLOT,
        trace_flags: 0,
        primary_facet: 0,
        facet_mask: 0,
        reserved: [0; 20],
    };
    let sample_cell = FirstDivergenceCell::from_trace_record(expected_lac, &rec);
    let converted = ChaosDivergenceCell::from_first_divergence_cell(sample_cell, 201);
    assert_eq!(converted.domain_label(), "trace");
    assert_eq!(converted.provenance_label(), "base_drift");
    assert_eq!(converted.why_rejected_mask, 0x03);
}
