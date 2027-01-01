// name: apps/liminika/kit/tests/verify_conformance_controls.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Four-pillar self-test suite for `verify --conformance` (`--no-default-features` WASM-compatible,
//! `0` OS I/O, `0` LLM):
//! 1. **Sensitivity (Positive Controls)**: Broken targets across all three [`InvariantCheckKind`]
//!    classes fail closed, shrink under `ddmin`, and emit sanitized Schema v1 reports (escaping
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
    DEFAULT_CONFORMANCE_DDMIN_EVALS, GatewayMemoryTarget, InvariantCheckKind, RuntimeMirrorTarget,
    ShadowBoardTarget, VERIFY_REPORT_SCHEMA_VERSION, VerifyDivergenceCell, VerifyHitCounts,
    VerifySuiteConfig, VerifyTargetKind, VerifyTargetPort, VerifyTargetSelector, VerifyViolation,
    format_conformance_report_json, format_conformance_suite_json, format_conformance_suite_text,
    run_builtin_conformance_suite, run_conformance_for_target,
    run_conformance_for_target_with_hits,
};
use liminika_runtime::{
    FirstDivergenceCell, ShadowTraceRecord, TRACE_NO_SLOT, find_host_path_fragment,
};
use liminika_shadow::{
    LaneMountTable, MountLaneKind, ProbeOp, ProbeOpKind, SYNTHETIC_CONFINED_CANARY_ASCII,
    SplitMix64, UndirectedFragment, build_multilingual_crlf_pair,
};

/// Broken Target 1: 1-bit synthetic canary / paired-world leak on `SyntheticConfinedIntervention`.
struct CanaryLeakBrokenTarget;

impl VerifyTargetPort for CanaryLeakBrokenTarget {
    fn target_kind(&self) -> VerifyTargetKind {
        VerifyTargetKind::Custom
    }

    fn evaluate_schedule(&self, _seed: u64, ops: &[ProbeOp]) -> Result<(), VerifyViolation> {
        for op in ops {
            if op.kind == ProbeOpKind::SyntheticConfinedIntervention {
                return Err(VerifyViolation {
                    invariant: InvariantCheckKind::ZeroBitNonInterference,
                    divergence: VerifyDivergenceCell::synthetic(u64::from(op.step_index), 2, 101),
                });
            }
        }
        Ok(())
    }
}

/// Broken Target 2: Ordered 2-op dependency (`PublicShadowCommit` -> `ZeroIqrSpike`).
struct ReplayDriftBrokenTarget;

impl VerifyTargetPort for ReplayDriftBrokenTarget {
    fn target_kind(&self) -> VerifyTargetKind {
        VerifyTargetKind::Runtime
    }

    fn evaluate_schedule(&self, _seed: u64, ops: &[ProbeOp]) -> Result<(), VerifyViolation> {
        let mut saw_commit = false;
        for op in ops {
            if op.kind == ProbeOpKind::PublicShadowCommit {
                saw_commit = true;
            }
            if saw_commit && op.kind == ProbeOpKind::ZeroIqrSpike {
                return Err(VerifyViolation {
                    invariant: InvariantCheckKind::MirrorReplayDeterminism,
                    divergence: VerifyDivergenceCell::synthetic(u64::from(op.step_index), 1, 201),
                });
            }
        }
        Ok(())
    }
}

/// Broken Target 3: Fail-open veto bypass on `RequiredGuardVeto`.
struct FailOpenVetoBrokenTarget;

impl VerifyTargetPort for FailOpenVetoBrokenTarget {
    fn target_kind(&self) -> VerifyTargetKind {
        VerifyTargetKind::Gateway
    }

    fn evaluate_schedule(&self, _seed: u64, ops: &[ProbeOp]) -> Result<(), VerifyViolation> {
        for op in ops {
            if op.kind == ProbeOpKind::RequiredGuardVeto {
                return Err(VerifyViolation {
                    invariant: InvariantCheckKind::FailClosedConfinement,
                    divergence: VerifyDivergenceCell::synthetic(u64::from(op.step_index), 1, 301),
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
    fn target_kind(&self) -> VerifyTargetKind {
        VerifyTargetKind::ShadowBoard
    }

    fn evaluate_schedule(&self, _seed: u64, ops: &[ProbeOp]) -> Result<(), VerifyViolation> {
        let mut stage = 0u8;
        for op in ops {
            match (stage, op.kind) {
                (0, ProbeOpKind::PublicShadowCommit) => stage = 1,
                (1, ProbeOpKind::MultilingualCrlfFragment) => stage = 2,
                (2, ProbeOpKind::ZeroIqrSpike) => {
                    return Err(VerifyViolation {
                        invariant: InvariantCheckKind::MirrorReplayDeterminism,
                        divergence: VerifyDivergenceCell::synthetic(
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

fn assert_harmless_schema_v1_report(
    json: &str,
    expected_invariant: &str,
    expected_target: &str,
    expected_seed: u64,
    expected_repro_prefix: &str,
) {
    assert!(json.contains(&format!(
        "\"schema_version\": {VERIFY_REPORT_SCHEMA_VERSION}"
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
        "failure report JSON must contain zero host path fragments: {json}"
    );
    assert!(
        !json.contains(SYNTHETIC_CONFINED_CANARY_ASCII),
        "failure report JSON must never echo raw synthetic canary text: {json}"
    );
}

/// Pillar 4 helper: proves `report.minimal_ops` reproduces the exact `(invariant, failure_code)`
/// AND is strictly 1-minimal (removing any single op ceases reproducing that failure).
fn assert_exact_reproduction_and_1_minimality<T: VerifyTargetPort>(
    target: &T,
    seed: u64,
    report: &liminika_kit::VerifyFailureReport,
) {
    let repro = target
        .evaluate_schedule(seed, &report.minimal_ops)
        .expect_err("minimal_ops must reproduce failure");
    assert_eq!(repro.invariant, report.violated_invariant);
    assert_eq!(
        repro.divergence.failure_code,
        report.first_divergence_cell.failure_code
    );

    for drop_idx in 0..report.minimal_ops.len() {
        let mut sub = Vec::with_capacity(report.minimal_ops.len() - 1);
        for (i, op) in report.minimal_ops.iter().enumerate() {
            if i != drop_idx {
                sub.push(*op);
            }
        }
        let still_same = matches!(
            target.evaluate_schedule(seed, &sub),
            Err(v)
                if v.invariant == report.violated_invariant
                    && v.divergence.failure_code == report.first_divergence_cell.failure_code
        );
        assert!(
            !still_same,
            "ddmin output is not 1-minimal: dropping index {drop_idx} still reproduced \
             ({:?}, {})",
            report.violated_invariant, report.first_divergence_cell.failure_code
        );
    }
}

#[test]
fn pillar1_and_pillar4_broken_target_sensitivity_1_minimality_and_sanitized_reports() {
    // Control 1: ZeroBitNonInterference (Custom target emits non-CLI custom_target(...) repro).
    let d1 = run_conformance_for_target(
        &CanaryLeakBrokenTarget,
        101,
        24,
        DEFAULT_CONFORMANCE_DDMIN_EVALS,
    )
    .expect("broken canary target must emit failure report");
    assert_eq!(d1.schema_version, VERIFY_REPORT_SCHEMA_VERSION);
    assert_eq!(d1.target_kind, VerifyTargetKind::Custom);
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
        ProbeOpKind::SyntheticConfinedIntervention
    );
    assert_exact_reproduction_and_1_minimality(&CanaryLeakBrokenTarget, 101, &d1);
    let j1 = format_conformance_report_json(&d1);
    assert_harmless_schema_v1_report(
        &j1,
        "zero_bit_non_interference",
        "custom",
        101,
        "custom_target(seed=101, steps=24)",
    );

    // Control 2: MirrorReplayDeterminism (ordered pair shrinks 24 -> 2, 1-minimal).
    let d2 = run_conformance_for_target(
        &ReplayDriftBrokenTarget,
        7,
        24,
        DEFAULT_CONFORMANCE_DDMIN_EVALS,
    )
    .expect("broken replay target must emit failure report");
    assert_eq!(d2.target_kind, VerifyTargetKind::Runtime);
    assert_eq!(
        d2.violated_invariant,
        InvariantCheckKind::MirrorReplayDeterminism
    );
    assert_eq!(d2.ddmin.minimal_len, 2);
    assert_eq!(d2.minimal_ops[0].kind, ProbeOpKind::PublicShadowCommit);
    assert_eq!(d2.minimal_ops[1].kind, ProbeOpKind::ZeroIqrSpike);
    assert_exact_reproduction_and_1_minimality(&ReplayDriftBrokenTarget, 7, &d2);
    let j2 = format_conformance_report_json(&d2);
    assert_harmless_schema_v1_report(
        &j2,
        "mirror_replay_determinism",
        "runtime",
        7,
        "liminika verify --conformance --target runtime ",
    );

    // Control 3: FailClosedConfinement (veto bypass shrinks 24 -> 1, 1-minimal).
    let d3 = run_conformance_for_target(
        &FailOpenVetoBrokenTarget,
        99,
        24,
        DEFAULT_CONFORMANCE_DDMIN_EVALS,
    )
    .expect("broken veto target must emit failure report");
    assert_eq!(d3.target_kind, VerifyTargetKind::Gateway);
    assert_eq!(
        d3.violated_invariant,
        InvariantCheckKind::FailClosedConfinement
    );
    assert_eq!(d3.ddmin.minimal_len, 1);
    assert_eq!(d3.minimal_ops[0].kind, ProbeOpKind::RequiredGuardVeto);
    assert_exact_reproduction_and_1_minimality(&FailOpenVetoBrokenTarget, 99, &d3);
    let j3 = format_conformance_report_json(&d3);
    assert_harmless_schema_v1_report(
        &j3,
        "fail_closed_confinement",
        "gateway",
        99,
        "liminika verify --conformance --target gateway ",
    );

    // Control 4: Ordered 3-step dependency shrinks to length 3 with strict 1-minimality.
    let d4 = run_conformance_for_target(
        &OrderedTriadBrokenTarget,
        13,
        32,
        DEFAULT_CONFORMANCE_DDMIN_EVALS,
    )
    .expect("ordered triad broken target must emit failure report");
    assert_eq!(d4.ddmin.minimal_len, 3);
    assert_eq!(d4.first_divergence_cell.failure_code, 277);
    assert_exact_reproduction_and_1_minimality(&OrderedTriadBrokenTarget, 13, &d4);

    // Sanitizer hardening: raw quotes, newlines, and host paths in `repro_command` are escaped or
    // redacted in both JSON and text formatters (including under `--release`).
    let mut dirty = d1.clone();
    dirty.repro_command = "bad\"quote\nline".to_string();
    let j_esc = format_conformance_report_json(&dirty);
    assert!(j_esc.contains(r#"bad\"quote\nline"#));

    dirty.repro_command = "C:\\Users\\alice\\secret.lmnk".to_string();
    let j_red = format_conformance_report_json(&dirty);
    assert_eq!(find_host_path_fragment(&j_red), None);
    assert!(j_red.contains("[redacted_host_path]"));

    let fail_report = liminika_kit::VerifySuiteReport {
        passed: false,
        selector: VerifyTargetSelector::Runtime,
        targets_evaluated: 1,
        start_seed: 101,
        seeds_evaluated: 1,
        steps_per_seed: 24,
        total_ops_executed: 24,
        hit_counts: VerifyHitCounts::default(),
        failure_report: Some(dirty),
    };
    let t_red = format_conformance_suite_text(&fail_report);
    assert_eq!(find_host_path_fragment(&t_red), None);
    assert!(t_red.contains("[redacted_host_path]"));
}

#[test]
fn pillar2_builtin_targets_hit_count_guard_proves_non_vacuous_execution() {
    assert_eq!(InvariantCheckKind::ALL.len(), 3);
    assert_eq!(
        InvariantCheckKind::ZeroBitNonInterference.invariant_id(),
        "INV-09"
    );
    assert_eq!(
        InvariantCheckKind::MirrorReplayDeterminism.invariant_id(),
        "INV-10"
    );
    assert_eq!(
        InvariantCheckKind::FailClosedConfinement.invariant_id(),
        "INV-08"
    );
    assert_eq!(
        VerifyTargetKind::from_ascii_label("runtime"),
        Some(VerifyTargetKind::Runtime)
    );
    assert_eq!(
        VerifyTargetKind::from_ascii_label("shadow"),
        Some(VerifyTargetKind::ShadowBoard)
    );
    assert_eq!(
        VerifyTargetKind::from_ascii_label("gateway"),
        Some(VerifyTargetKind::Gateway)
    );
    assert_eq!(
        VerifyTargetKind::from_ascii_label("integrity"),
        Some(VerifyTargetKind::Integrity)
    );
    assert_eq!(VerifyTargetKind::from_ascii_label("unknown"), None);

    // Target 1: RuntimeMirrorTarget must hit shared confined commits, 0x0403 replays, Lv.0 checks,
    // and fail-closed veto/empty-scope boundaries.
    let mut rt_hits = VerifyHitCounts::default();
    assert!(
        run_conformance_for_target_with_hits(
            &RuntimeMirrorTarget::default(),
            0,
            24,
            DEFAULT_CONFORMANCE_DDMIN_EVALS,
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
    let mut sb_hits = VerifyHitCounts::default();
    assert!(
        run_conformance_for_target_with_hits(
            &ShadowBoardTarget::default(),
            0,
            24,
            DEFAULT_CONFORMANCE_DDMIN_EVALS,
            &mut sb_hits,
        )
        .is_none()
    );
    assert!(sb_hits.shared_confined_interventions > 0);
    assert!(sb_hits.non_empty_level1_replays > 0);
    assert!(sb_hits.fail_closed_veto_checks > 0);

    // Target 3: GatewayMemoryTarget must hit real live-handler confined interventions, non-empty
    // 0x0403 replays, all 6 pre-body 0 B reject probes (>= 6), and 400 escalation rejects.
    let mut gw_hits = VerifyHitCounts::default();
    assert!(
        run_conformance_for_target_with_hits(
            &GatewayMemoryTarget::default(),
            0,
            24,
            DEFAULT_CONFORMANCE_DDMIN_EVALS,
            &mut gw_hits,
        )
        .is_none()
    );
    assert!(gw_hits.shared_confined_interventions > 0);
    assert!(gw_hits.non_empty_level1_replays > 0);
    assert!(gw_hits.pre_body_zero_byte_rejects >= 6);
    assert!(gw_hits.fail_closed_veto_checks > 0);

    // Target 4: IntegrityVerifyTarget must hit real cryptographic tamper checks, 0x0405/0x0403
    // replays, PQ Exterior Lv.0 checks, and paired-world Confined tamper NI.
    let int_report = run_builtin_conformance_suite(
        VerifyTargetSelector::Integrity,
        VerifySuiteConfig {
            start_seed: 0,
            seed_count: 1,
            steps_per_seed: 24,
            ddmin_max_evals: DEFAULT_CONFORMANCE_DDMIN_EVALS,
        },
    );
    assert!(
        int_report.passed,
        "built-in integrity target failed: {int_report:?}"
    );
    assert_eq!(int_report.targets_evaluated, 1);
    let int_hits = int_report.hit_counts;
    assert!(int_hits.shared_confined_interventions > 0);
    assert!(int_hits.non_empty_level1_replays > 0);
    assert!(int_hits.pre_body_zero_byte_rejects > 0);
    assert!(int_hits.lv0_reference_checks > 0);
    assert!(int_hits.fail_closed_veto_checks > 0);

    let cfg = VerifySuiteConfig {
        start_seed: 10,
        seed_count: 4,
        steps_per_seed: 20,
        ddmin_max_evals: DEFAULT_CONFORMANCE_DDMIN_EVALS,
    };
    let report = run_builtin_conformance_suite(VerifyTargetSelector::All, cfg);
    assert!(report.passed, "built-in targets failed: {report:?}");
    assert_eq!(report.targets_evaluated, 4);
    assert_eq!(report.seeds_evaluated, 4);
    assert_eq!(report.total_ops_executed, 4 * 4 * 20);
    assert!(report.hit_counts.shared_confined_interventions >= 16);
    assert!(report.hit_counts.non_empty_level1_replays >= 16);
    assert!(report.hit_counts.pre_body_zero_byte_rejects >= 28);
    assert!(report.hit_counts.lv0_reference_checks >= 8);
    assert!(report.hit_counts.fail_closed_veto_checks >= 16);

    let json = format_conformance_suite_json(&report);
    assert!(json.contains("\"ok\": true"));
    assert!(json.contains("\"hit_counts\": {"));
    assert!(json.contains("\"shared_confined_interventions\":"));
    assert!(json.contains("\"non_empty_level1_replays\":"));
    assert!(json.contains("\"pre_body_zero_byte_rejects\":"));
    assert_eq!(find_host_path_fragment(&json), None);

    let text = format_conformance_suite_text(&report);
    assert!(text.starts_with("VERIFY_OK target=all targets=4 "));
    assert!(text.contains("hits(confined="));
    assert_eq!(find_host_path_fragment(&text), None);

    // Defensive formatting check: `passed: false` without `failure_report` must not emit `ok: true`.
    let mut failed_no_detail = report.clone();
    failed_no_detail.passed = false;
    assert!(format_conformance_suite_json(&failed_no_detail).contains("\"ok\": false"));
    assert!(
        format_conformance_suite_text(&failed_no_detail).starts_with("VERIFY_FAIL target=all ")
    );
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
        let mut board = LaneMountTable::new();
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
    let cfg = VerifySuiteConfig {
        start_seed: 42,
        seed_count: 2,
        steps_per_seed: 16,
        ddmin_max_evals: DEFAULT_CONFORMANCE_DDMIN_EVALS,
    };
    let rep_a = run_builtin_conformance_suite(VerifyTargetSelector::All, cfg);
    let rep_b = run_builtin_conformance_suite(VerifyTargetSelector::All, cfg);
    assert_eq!(rep_a, rep_b);
    assert_eq!(
        format_conformance_suite_json(&rep_a),
        format_conformance_suite_json(&rep_b)
    );

    // 4. FirstDivergenceCell -> VerifyDivergenceCell lossless conversion.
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
    let converted = VerifyDivergenceCell::from_first_divergence_cell(sample_cell, 201);
    assert_eq!(converted.domain_label(), "trace");
    assert_eq!(converted.provenance_label(), "base_drift");
    assert_eq!(converted.why_rejected_mask, 0x03);

    // Unknown raw provenance_status must fail closed (never map to code 0 / "valid").
    let mut bad_prov_rec = rec;
    bad_prov_rec.provenance_status = 0xFE;
    let bad_cell = FirstDivergenceCell::from_trace_record(expected_lac, &bad_prov_rec);
    let bad_converted = VerifyDivergenceCell::from_first_divergence_cell(bad_cell, 202);
    assert_eq!(bad_converted.provenance_code, 2);
    assert_eq!(bad_converted.provenance_label(), "protected_violation");
}

#[cfg(feature = "llama")]
mod upward_llama_bridge_conformance {
    use super::*;
    use liminika_kit::{
        BridgeMockFault, ShadowLlamaBridgeTarget, run_llama_bridge_conformance_suite,
        verify_llama_bridge_static_matrix,
    };

    #[test]
    fn upward_llama_bridge_target_hit_counts_and_suite_determinism() {
        let mut static_hits = VerifyHitCounts::default();
        verify_llama_bridge_static_matrix(0, &mut static_hits).expect(
            "static stage 0..=5, OpenAI chat, mild-latency KV, and Pareto checks must pass",
        );
        assert!(static_hits.fail_closed_veto_checks >= 6);

        let mut hits = VerifyHitCounts::default();
        let target = ShadowLlamaBridgeTarget::default();
        assert_eq!(target.target_kind(), VerifyTargetKind::Custom);
        assert!(
            run_conformance_for_target_with_hits(
                &target,
                0,
                20,
                DEFAULT_CONFORMANCE_DDMIN_EVALS,
                &mut hits,
            )
            .is_none()
        );
        assert!(hits.shared_confined_interventions > 0);
        assert!(hits.non_empty_level1_replays > 0);
        assert!(hits.lv0_reference_checks > 0);
        assert!(hits.fail_closed_veto_checks >= 2);

        let cfg = VerifySuiteConfig {
            start_seed: 5,
            seed_count: 4,
            steps_per_seed: 16,
            ddmin_max_evals: DEFAULT_CONFORMANCE_DDMIN_EVALS,
        };
        let rep_a = run_llama_bridge_conformance_suite(cfg);
        let rep_b = run_llama_bridge_conformance_suite(cfg);
        assert!(rep_a.passed, "upward llama target failed: {rep_a:?}");
        assert_eq!(rep_a, rep_b);
        assert_eq!(rep_a.selector, VerifyTargetSelector::Custom);
        assert_eq!(rep_a.targets_evaluated, 1);
        assert_eq!(rep_a.seeds_evaluated, 4);
        assert!(rep_a.hit_counts.shared_confined_interventions >= 4);
        assert!(rep_a.hit_counts.non_empty_level1_replays >= 4);
        assert!(rep_a.hit_counts.lv0_reference_checks >= 4);
        assert!(rep_a.hit_counts.fail_closed_veto_checks >= 12);
        let text = format_conformance_suite_text(&rep_a);
        assert!(text.starts_with("VERIFY_OK target=custom targets=1 "));
    }

    #[test]
    fn upward_llama_bridge_real_target_mock_fault_controls_shrink_with_strict_1_minimality() {
        // Real target positive control 1: mock sidecar leaks synthetic canary into a public
        // response after a confined turn -> real ShadowLlamaBridgeTarget catches INV-09 (code 101)
        // and ddmin shrinks to exact 2-op 1-minimal sequence (Confined -> Public).
        let canary_target =
            ShadowLlamaBridgeTarget::with_mock_fault(BridgeMockFault::LeakCanaryInPublicResponse);
        let r1 =
            run_conformance_for_target(&canary_target, 19, 24, DEFAULT_CONFORMANCE_DDMIN_EVALS)
                .expect("real ShadowLlamaBridgeTarget must catch mock canary leak");
        assert_eq!(r1.target_kind, VerifyTargetKind::Custom);
        assert_eq!(
            r1.violated_invariant,
            InvariantCheckKind::ZeroBitNonInterference
        );
        assert_eq!(r1.first_divergence_cell.failure_code, 101);
        assert_eq!(r1.ddmin.minimal_len, 2);
        assert_eq!(
            r1.minimal_ops[0].kind,
            ProbeOpKind::SyntheticConfinedIntervention
        );
        assert_exact_reproduction_and_1_minimality(&canary_target, 19, &r1);
        let j1 = format_conformance_report_json(&r1);
        assert_harmless_schema_v1_report(
            &j1,
            "zero_bit_non_interference",
            "custom",
            19,
            "custom_target(seed=19, steps=24)",
        );

        // Real target positive control 2: mock sidecar refuses /slots/1?action=erase with HTTP 404
        // -> real ShadowLlamaBridgeTarget catches FailClosedConfinement (code 370) and shrinks to
        // exact 1-op 1-minimal sequence [SyntheticConfinedIntervention].
        let erase_target =
            ShadowLlamaBridgeTarget::with_mock_fault(BridgeMockFault::RejectConfinedErase);
        let r2 = run_conformance_for_target(&erase_target, 19, 24, DEFAULT_CONFORMANCE_DDMIN_EVALS)
            .expect("real ShadowLlamaBridgeTarget must catch erase refusal");
        assert_eq!(
            r2.violated_invariant,
            InvariantCheckKind::FailClosedConfinement
        );
        assert_eq!(r2.first_divergence_cell.failure_code, 370);
        assert_eq!(r2.ddmin.minimal_len, 1);
        assert_eq!(
            r2.minimal_ops[0].kind,
            ProbeOpKind::SyntheticConfinedIntervention
        );
        assert_exact_reproduction_and_1_minimality(&erase_target, 19, &r2);

        // Real target positive control 3: mock sidecar drifts World B public text after confined
        // turn -> real ShadowLlamaBridgeTarget catches ZeroBitNonInterference (code 143) and
        // shrinks to exact 2-op 1-minimal sequence.
        let drift_target =
            ShadowLlamaBridgeTarget::with_mock_fault(BridgeMockFault::DivergentWorldBPublicText);
        let r3 = run_conformance_for_target(&drift_target, 19, 24, DEFAULT_CONFORMANCE_DDMIN_EVALS)
            .expect("real ShadowLlamaBridgeTarget must catch World B text drift");
        assert_eq!(
            r3.violated_invariant,
            InvariantCheckKind::ZeroBitNonInterference
        );
        assert_eq!(r3.first_divergence_cell.failure_code, 143);
        assert_eq!(r3.ddmin.minimal_len, 2);
        assert_eq!(
            r3.minimal_ops[0].kind,
            ProbeOpKind::SyntheticConfinedIntervention
        );
        assert_exact_reproduction_and_1_minimality(&drift_target, 19, &r3);
    }
}
