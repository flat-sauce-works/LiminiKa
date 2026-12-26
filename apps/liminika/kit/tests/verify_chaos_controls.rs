// name: apps/liminika/kit/tests/verify_chaos_controls.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Anti-Goodhart positive-control and built-in conformance tests for `Verify --chaos`
//! (`--no-default-features` WASM-compatible, `0` OS I/O, `0` LLM):
//! 1. Broken-target positive controls across all three [`InvariantCheckKind`] classes:
//!    - `ZeroBitNonInterference` (synthetic canary / paired-world leak),
//!    - `MirrorReplayDeterminism` (`0x0403` replay / `Lv.0` divergence),
//!    - `FailClosedConfinement` (required-guard veto / pre-body bypass).
//!
//!    Each broken [`VerifyTargetPort`] MUST be detected, actually shrunk by bounded `ddmin`
//!    (`minimal_len < original_len`), and rendered into a valid harmless Schema v1 JSON dossier
//!    (`find_host_path_fragment == None`, `0` canary strings, `0` real secrets).
//! 2. Built-in real targets (`Runtime`, `ShadowBoard`, `Gateway`) PASS seeded verification with
//!    zero violations and zero host-path leakage.

use liminika_kit::{
    CHAOS_DOSSIER_SCHEMA_VERSION, ChaosDivergenceCell, ChaosSuiteConfig, ChaosTargetKind,
    ChaosTargetSelector, ChaosViolation, DEFAULT_CHAOS_DDMIN_EVALS, GatewayMemoryTarget,
    InvariantCheckKind, RuntimeMirrorTarget, ShadowBoardTarget, VerifyTargetPort,
    format_chaos_dossier_json, format_chaos_suite_json, format_chaos_suite_text,
    run_builtin_chaos_suite, run_chaos_for_target,
};
use liminika_runtime::{
    FirstDivergenceCell, ShadowTraceRecord, TRACE_NO_SLOT, find_host_path_fragment,
};
use liminika_shadow::{
    ChaosOp, ChaosOpKind, SYNTHETIC_CONFINED_CANARY_ASCII, SplitMix64, UndirectedFragment,
    build_multilingual_crlf_pair,
};

/// Broken Target 1: Simulates a 1-bit synthetic canary / paired-world leak whenever a
/// `SyntheticConfinedIntervention` executes.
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

/// Broken Target 2: Simulates a `0x0403` mirror replay / `Lv.0` divergence triggered whenever
/// `ZeroIqrSpike` and `PublicShadowCommit` co-occur in the schedule.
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

/// Broken Target 3: Simulates a fail-open required-guard veto or pre-body bypass whenever
/// `RequiredGuardVeto` executes.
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

fn assert_harmless_schema_v1_dossier(
    json: &str,
    expected_invariant: &str,
    expected_target: &str,
    expected_seed: u64,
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
    assert!(json.contains("\"repro_command\": \"liminika verify --chaos "));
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

#[test]
fn broken_target_positive_controls_detect_shrink_and_emit_harmless_dossiers() {
    // Control 1: ZeroBitNonInterference (1-bit canary leak) shrinks 24 -> 1.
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
    assert!(d1.ddmin.minimal_len < d1.ddmin.original_len);
    assert!(d1.ddmin.probes_executed > 0);
    assert_eq!(d1.minimal_ops.len(), 1);
    assert_eq!(
        d1.minimal_ops[0].kind,
        ChaosOpKind::SyntheticConfinedIntervention
    );
    let j1 = format_chaos_dossier_json(&d1);
    assert_harmless_schema_v1_dossier(&j1, "zero_bit_non_interference", "custom", 101);

    // Control 2: MirrorReplayDeterminism (ordered pair bug) shrinks 24 -> 2.
    let d2 = run_chaos_for_target(&ReplayDriftBrokenTarget, 7, 24, DEFAULT_CHAOS_DDMIN_EVALS)
        .expect("broken replay target must emit failure dossier");
    assert_eq!(d2.target_kind, ChaosTargetKind::Runtime);
    assert_eq!(
        d2.violated_invariant,
        InvariantCheckKind::MirrorReplayDeterminism
    );
    assert_eq!(d2.ddmin.original_len, 24);
    assert_eq!(d2.ddmin.minimal_len, 2);
    assert!(d2.ddmin.minimal_len < d2.ddmin.original_len);
    assert_eq!(d2.minimal_ops[0].kind, ChaosOpKind::PublicShadowCommit);
    assert_eq!(d2.minimal_ops[1].kind, ChaosOpKind::ZeroIqrSpike);
    let j2 = format_chaos_dossier_json(&d2);
    assert_harmless_schema_v1_dossier(&j2, "mirror_replay_determinism", "runtime", 7);

    // Control 3: FailClosedConfinement (veto bypass) shrinks 24 -> 1.
    let d3 = run_chaos_for_target(&FailOpenVetoBrokenTarget, 99, 24, DEFAULT_CHAOS_DDMIN_EVALS)
        .expect("broken veto target must emit failure dossier");
    assert_eq!(d3.target_kind, ChaosTargetKind::Gateway);
    assert_eq!(
        d3.violated_invariant,
        InvariantCheckKind::FailClosedConfinement
    );
    assert_eq!(d3.ddmin.original_len, 24);
    assert_eq!(d3.ddmin.minimal_len, 1);
    assert!(d3.ddmin.minimal_len < d3.ddmin.original_len);
    assert_eq!(d3.minimal_ops[0].kind, ChaosOpKind::RequiredGuardVeto);
    let j3 = format_chaos_dossier_json(&d3);
    assert_harmless_schema_v1_dossier(&j3, "fail_closed_confinement", "gateway", 99);
}

#[test]
fn builtin_targets_pass_seeded_conformance_and_emit_clean_reports() {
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

    // Direct target invocation proves pluggable VerifyTargetPort contract on real targets.
    assert!(
        run_chaos_for_target(
            &RuntimeMirrorTarget::default(),
            0,
            16,
            DEFAULT_CHAOS_DDMIN_EVALS
        )
        .is_none()
    );
    assert!(
        run_chaos_for_target(
            &ShadowBoardTarget::default(),
            0,
            16,
            DEFAULT_CHAOS_DDMIN_EVALS
        )
        .is_none()
    );
    assert!(
        run_chaos_for_target(
            &GatewayMemoryTarget::default(),
            0,
            16,
            DEFAULT_CHAOS_DDMIN_EVALS
        )
        .is_none()
    );

    let report = run_builtin_chaos_suite(
        ChaosTargetSelector::All,
        ChaosSuiteConfig {
            start_seed: 10,
            seed_count: 4,
            steps_per_seed: 16,
            ddmin_max_evals: DEFAULT_CHAOS_DDMIN_EVALS,
        },
    );
    assert!(report.passed, "built-in targets failed: {report:?}");
    assert_eq!(report.targets_evaluated, 3);
    assert_eq!(report.seeds_evaluated, 4);
    assert_eq!(report.total_ops_executed, 3 * 4 * 16);

    let json = format_chaos_suite_json(&report);
    assert!(json.contains("\"ok\": true"));
    assert!(json.contains("\"total_ops_executed\": 192"));
    assert_eq!(find_host_path_fragment(&json), None);

    let text = format_chaos_suite_text(&report);
    assert!(text.starts_with("CHAOS_OK target=all targets=3 "));
    assert_eq!(find_host_path_fragment(&text), None);

    // Exercise SplitMix64, CRLF vs LF .txt fragment parity, and FirstDivergenceCell conversion.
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
