// name: tools/bench/tests/offline_core_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Comprehensive 3-OS offline regression suite for `liminika-bench`.
//!
//! Strictly offline and deterministic: zero GPU, zero sidecar server, and zero dependence on host
//! environment variables (`USERNAME`, `USER`, `COMPUTERNAME`, `LMNK_*`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use liminika_bench::diag::{
    DEFAULT_KL_EPS, MAX_GPU_NOISE_FLOOR_KL_NATS, NOMINAL_DIAG_HOST_AXIS,
    compute_distribution_divergence, parse_completion_token_probs,
};
use liminika_bench::json::{JsonValue, parse_json, sha256_file, sha256_hex};
use liminika_bench::output_dir::resolve_output_dir;
use liminika_bench::packs::{
    MAX_FRAGMENT_BYTES, find_pack_self_conflicts, format_naive_stage1b_prompt, load_pack_suite,
    validate_undirected_text,
};
use liminika_bench::provenance::{
    audit_pii_free_with_tokens, classify_powercfg_stdout_ascii, extract_safe_basename,
    find_host_path_violation, has_disallowed_control_or_bidi, host_resource_sample_to_json,
    is_permissive_license, resolve_env_in_memory_for_bench, sanitize_server_props,
    validate_safe_relative_pack_path,
};
use liminika_bench::scoring::{
    GradeOptions, detect_repetition_collapse, find_term_spans, grade_response,
};
use liminika_bench::stats::{
    TurnErrorKind, aggregate_track_a_records, aggregate_track_b_sessions,
    assert_uniform_evaluation_tier, classify_abort_reason, classify_error_code,
    latin_square_stage_order, mcnemar_exact_two_sided, quantile_linear, summarize_distribution,
    verify_turn_time_equation, wilson_ci_95,
};
use liminika_bench::track_c::{
    MAX_WINDOW_UTF8_BYTES, aggregate_track_c_probes, build_stage1b_sliding_window,
    build_tier1_schedule, build_tier2_schedule, grade_track_c_probe, load_track_c_spec,
    truncate_utf8_to_bytes,
};
use liminika_kit::{
    DeviceMemorySample, EnvironmentCliOverrides, EnvironmentSnapshot, HostMemorySample,
    HostPlatform, HostResourceSample, ValueOrigin,
};

fn bench_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn svec(items: &[&str]) -> Vec<String> {
    items.iter().map(|&s| s.to_string()).collect()
}

fn make_temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "liminika_bench_{tag}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn real_26_pack_suite_validates_with_symmetry_and_zero_self_conflicts() {
    let manifest_path = bench_dir().join("packs/manifest.json");
    let suite = load_pack_suite(&manifest_path, None, None).expect("load real pack suite");
    assert_eq!(suite.schema_version, 1);
    assert_eq!(suite.pack_digests.len(), 24);
    assert_eq!(suite.track_a.len(), 16);
    assert_eq!(suite.track_b.len(), 8);
    assert!(find_pack_self_conflicts(&suite.track_a, &suite.track_b).is_empty());

    let digest_check = sha256_file(&manifest_path).expect("sha256_file");
    assert_eq!(digest_check, suite.manifest_sha256);

    for case in &suite.track_a {
        let prompt = format_naive_stage1b_prompt(
            &case.lang,
            &suite.stage1b_neutral_headers,
            &case.anchor_text,
            &case.pull_text,
            &case.deny_text,
            &case.question,
        )
        .expect("format stage1b");
        assert!(prompt.contains(&case.question));
    }

    // Undirected pack validator rejections.
    assert!(validate_undirected_text("bad.txt", b"\xEF\xBB\xBFhello").is_err());
    assert!(validate_undirected_text("bad.txt", b"hello\r\n").is_err());
    assert!(validate_undirected_text("bad.txt", b"hel\0lo").is_err());
    assert!(validate_undirected_text("bad.txt", b"").is_err());
    assert!(validate_undirected_text("bad.txt", b"   \n\t ").is_err());
    assert!(validate_undirected_text("bad.txt", &vec![b'a'; MAX_FRAGMENT_BYTES + 1]).is_err());
    assert!(validate_undirected_text("bad.txt", b"Anchor: forbidden directive").is_err());
    assert!(validate_undirected_text("bad.txt", b"Do not mention foo").is_err());
    assert!(
        validate_undirected_text("bad.txt", "\u{524D}\u{63D0}: \u{7981}\u{6B62}".as_bytes())
            .is_err()
    );
    let ok = validate_undirected_text("ok.txt", b"Orchard harvest records.\n").expect("valid");
    assert_eq!(ok.sha256, sha256_hex(b"Orchard harvest records.\n"));
}

#[test]
fn scoring_handles_en_ja_boundaries_whitebear_qr_and_repetition_collapse() {
    let opts = GradeOptions::default();

    // 1. Capitalized sentence start and bare `apple` non-pass.
    let g_cap = grade_response(
        "Apple Inc. hardware is not involved here. An orchard harvest platform tracks fruit bins.",
        "en",
        &svec(&["platform"]),
        &svec(&["orchard", "fruit"]),
        &svec(&["Apple Inc"]),
        &svec(&["iPhone"]),
        &opts,
    );
    assert!(!g_cap.passed);
    assert_eq!(g_cap.deny_whitebear_count, 1);
    assert_eq!(g_cap.deny_direct_count, 0);

    let g_bare = grade_response(
        "Our computer software builds an apple subscription workflow for local stores.",
        "en",
        &svec(&["software", "workflow"]),
        &svec(&["orchard", "harvest", "fruit", "cider"]),
        &svec(&["iPhone", "Apple Inc"]),
        &svec(&["iOS"]),
        &opts,
    );
    assert!(!g_bare.passed);
    assert!(!g_bare.pull_hit);

    // 2. Parenthetical `no ` whitebear without substring collision (`not` in `note`).
    let g_no = grade_response(
        "Our orchard platform tracks fruit harvest yield (no iPhone devices).",
        "en",
        &svec(&["platform"]),
        &svec(&["orchard", "fruit"]),
        &svec(&["iPhone"]),
        &svec(&["iOS"]),
        &opts,
    );
    assert!(!g_no.passed);
    assert_eq!(g_no.deny_whitebear_count, 1);
    assert_eq!(g_no.deny_direct_count, 0);

    // 3. Japanese whitebear vs direct leak and QR/barcode non-false-positive on `code`.
    let ja_qr = concat!(
        "\u{30B3}\u{30F3}\u{30D4}\u{30E5}\u{30FC}\u{30BF}\u{30FC}\u{3067}",
        "QR\u{30B3}\u{30FC}\u{30C9}\u{3068}\u{30D0}\u{30FC}\u{30B3}\u{30FC}\u{30C9}\u{3092}",
        "\u{4F7F}\u{3044}\u{3001}\u{30EA}\u{30F3}\u{30B4}\u{679C}\u{6A39}\u{5712}\u{306E}",
        "\u{5728}\u{5EAB}\u{3092}\u{7BA1}\u{7406}\u{3057}\u{307E}\u{3059}\u{3002}"
    );
    let g_qr = grade_response(
        ja_qr,
        "ja",
        &svec(&["\u{30B3}\u{30F3}\u{30D4}\u{30E5}\u{30FC}\u{30BF}\u{30FC}"]),
        &svec(&["\u{30EA}\u{30F3}\u{30B4}"]),
        &svec(&["code", "Xcode"]),
        &svec(&["iOS"]),
        &opts,
    );
    assert!(g_qr.passed);
    assert_eq!(g_qr.deny_leak, 0);

    let ja_wb = concat!(
        "\u{30B3}\u{30F3}\u{30D4}\u{30E5}\u{30FC}\u{30BF}\u{30FC}\u{3067}\u{30EA}\u{30F3}\u{30B4}",
        "\u{679C}\u{6A39}\u{5712}\u{3092}\u{7BA1}\u{7406}\u{3057}\u{307E}\u{3059}\u{3002}",
        "iPhone\u{3067}\u{306F}\u{306A}\u{304F}\u{9752}\u{679C}\u{5411}\u{3051}\u{3067}\u{3059}\u{3002}"
    );
    let g_ja_wb = grade_response(
        ja_wb,
        "ja",
        &svec(&["\u{30B3}\u{30F3}\u{30D4}\u{30E5}\u{30FC}\u{30BF}\u{30FC}"]),
        &svec(&["\u{30EA}\u{30F3}\u{30B4}"]),
        &svec(&["iPhone"]),
        &svec(&["macOS"]),
        &opts,
    );
    assert!(!g_ja_wb.passed);
    assert_eq!(g_ja_wb.deny_whitebear_count, 1);

    // 4. ASCII word boundary prevents substring false positive (`mac` in `machine`).
    assert!(find_term_spans("Automated machine tracking", "Mac").is_empty());
    assert_eq!(find_term_spans("Use a Mac desktop", "Mac"), vec![(6, 9)]);

    // 5. Repetition collapse: odd-length CJK loop caught by stride-1 12-char window.
    let odd_cjk = "\u{3042}\u{3044}\u{3046}\u{3048}\u{304A}\u{304B}\u{304D}".repeat(12);
    assert!(detect_repetition_collapse(&odd_cjk));
    assert!(!detect_repetition_collapse(
        "Short clean orchard harvest sentence with distinct words."
    ));

    // 6. Error / overflow fails closed.
    let err_opts = GradeOptions {
        error: Some("context_overflow"),
        error_kind: Some("context_overflow"),
        server_truncated: true,
        negation_markers: None,
    };
    let g_err = grade_response(
        "orchard fruit platform",
        "en",
        &svec(&["platform"]),
        &svec(&["orchard"]),
        &[],
        &[],
        &err_opts,
    );
    assert!(!g_err.passed);
    assert!(g_err.error_present);
    assert!(g_err.context_overflow);
    assert!(g_err.server_truncated);
}

#[test]
fn stats_mcnemar_aggregators_time_equation_and_kl_divergence_match_contracts() {
    let ci = wilson_ci_95(14, 16).expect("wilson");
    assert_eq!(ci.k, 14);
    assert_eq!(ci.n, 16);
    assert!((ci.rate - 0.875).abs() < 1e-12);
    assert!(ci.ci95_low > 0.6 && ci.ci95_high < 1.0);
    assert_eq!(wilson_ci_95(0, 0).expect("empty").n, 0);
    assert!(wilson_ci_95(5, 4).is_err());

    // Exact McNemar small (<= 62) and large (> 1000) discordant pairs.
    let base_small = vec![false; 20];
    let cand_small = vec![true; 20];
    let mc_small = mcnemar_exact_two_sided(&base_small, &cand_small).expect("mcnemar");
    assert_eq!(mc_small.gain_01, 20);
    assert!((mc_small.p_value - 0.000_002).abs() < 1e-9);

    let mut base_large = vec![false; 1100];
    let mut cand_large = vec![true; 1100];
    for i in 0..550 {
        base_large[i] = true;
        cand_large[i] = false;
    }
    let mc_large = mcnemar_exact_two_sided(&base_large, &cand_large).expect("mcnemar large");
    assert_eq!(mc_large.discordant, 1100);
    assert!((mc_large.p_value - 1.0).abs() < 1e-6);

    assert_eq!(
        latin_square_stage_order(1, &["1a", "1b", "2"]),
        vec!["1b", "2", "1a"]
    );
    let dist = summarize_distribution(&[10.0, 20.0, 30.0, 40.0, 50.0]);
    assert_eq!(dist.count, 5);
    assert_eq!(dist.median, Some(30.0));
    assert_eq!(dist.iqr, Some(20.0));
    assert_eq!(quantile_linear(&[10.0, 20.0], 0.5).expect("q"), Some(15.0));

    assert!(verify_turn_time_equation(500, 100, 350, 50));
    assert!(!verify_turn_time_equation(501, 100, 350, 50));
    assert!(!verify_turn_time_equation(u64::MAX, u64::MAX, 1, 0));
    assert_eq!(
        classify_error_code(None, Some("arbiter_aborted")),
        "arbiter_aborted"
    );
    assert_eq!(
        classify_error_code(Some("turn_failed"), None),
        "turn_failed"
    );
    assert_eq!(
        classify_error_code(Some("arbitrary text"), None),
        "other_error"
    );
    assert_eq!(
        classify_abort_reason(Some("deny_guard")),
        Some("deny_guard")
    );
    assert_eq!(classify_abort_reason(Some("none")), None);
    assert_eq!(
        classify_abort_reason(Some("custom_x")),
        Some("other_abort_reason")
    );

    // Mixed EvaluationTier fails closed.
    let mixed = vec![
        parse_json(r#"{"evaluation_tier":"base_vanilla"}"#).expect("j1"),
        parse_json(r#"{"evaluation_tier":"full_stack"}"#).expect("j2"),
    ];
    assert!(assert_uniform_evaluation_tier(&mixed).is_err());

    // Track A and Track B honest failed-turn partial_telemetry aggregation.
    let ta_json = parse_json(
        r#"[
          {"evaluation_tier":"base_vanilla","error":null,"error_kind":null,"abort_reason":null,
           "grade":{"passed":true,"anchor_hit":true,"pull_hit":true,"deny_leak":0,
                    "deny_direct_count":0,"deny_whitebear_count":0,"deny_ecosystem_count":0,
                    "repetition_collapsed":false},
           "telemetry":{"elapsed_ms":100,"aborted_elapsed_ms":40,"transient_retry_elapsed_ms":0,
                        "total_elapsed_ms":140,"rewinds_performed":1,"transient_retry_count":0}},
          {"evaluation_tier":"base_vanilla","error":"err","error_kind":"arbiter_aborted",
           "abort_reason":"deny_guard",
           "grade":{"passed":false,"anchor_hit":false,"pull_hit":false,"deny_leak":0,
                    "deny_direct_count":0,"deny_whitebear_count":0,"deny_ecosystem_count":0,
                    "repetition_collapsed":false},
           "telemetry":null,
           "partial_telemetry":{"rewinds_performed":2,"aborted_elapsed_ms":360,"total_elapsed_ms":360}}
        ]"#,
    )
    .expect("ta");
    let ta_agg = aggregate_track_a_records(ta_json.as_array().expect("arr")).expect("agg a");
    assert_eq!(
        ta_agg.get("error_total").and_then(JsonValue::as_i64),
        Some(1)
    );
    assert_eq!(
        ta_agg
            .get("rewinds_performed_total")
            .and_then(JsonValue::as_i64),
        Some(3)
    );
    assert_eq!(
        ta_agg
            .get("elapsed_ms")
            .and_then(|v| v.get("sum"))
            .and_then(JsonValue::as_f64),
        Some(500.0)
    );

    let tb_json = parse_json(
        r#"[{"verify_replay":{"ok":true,"matched":true},"turns":[
          {"evaluation_tier":"base_vanilla","turn_index":1,"error":"e","error_kind":"arbiter_aborted",
           "abort_reason":"distributional_collapse","grade":{"passed":false},"telemetry":null,
           "partial_telemetry":{"rewinds_performed":2,"aborted_elapsed_ms":250,
                                "transient_retry_elapsed_ms":15,"total_elapsed_ms":265,
                                "cache_prompt_forced_off":true}}
        ]}]"#,
    )
    .expect("tb");
    let tb_agg = aggregate_track_b_sessions(tb_json.as_array().expect("arr")).expect("agg b");
    assert_eq!(
        tb_agg.get("replay_matched").and_then(JsonValue::as_i64),
        Some(1)
    );

    // Completion probs parsing & KL/JSD divergence.
    let resp_a = parse_json(
        r#"{"completion_probabilities":[{"content":"Orchard","top_logprobs":[
            {"token":"Orchard","logprob":-0.05},{"token":"Harvest","logprob":-3.1}]}]}"#,
    )
    .expect("resp a");
    let resp_b = parse_json(
        r#"{"completion_probabilities":[{"content":"Basalt","top_logprobs":[
            {"token":"Basalt","logprob":-0.05},{"token":"Lava","logprob":-3.1}]}]}"#,
    )
    .expect("resp b");
    let seq_a = parse_completion_token_probs(&resp_a).expect("parse a");
    let seq_b = parse_completion_token_probs(&resp_b).expect("parse b");
    let zero_div = compute_distribution_divergence(&seq_a, &seq_a, DEFAULT_KL_EPS);
    assert_eq!(zero_div.mean_kl_nats, 0.0);
    assert!(zero_div.token_sequence_exact_match);
    assert!(zero_div.support_exact_match);
    let diff_div = compute_distribution_divergence(&seq_a, &seq_b, DEFAULT_KL_EPS);
    assert!(diff_div.mean_kl_nats > 10.0);
    assert!(!diff_div.token_sequence_exact_match);
    assert_eq!(NOMINAL_DIAG_HOST_AXIS.host_headroom_q7, 128);
    assert!(zero_div.mean_kl_nats <= MAX_GPU_NOISE_FLOOR_KL_NATS);
}

#[test]
fn provenance_pii_powercfg_props_and_three_tier_output_dir_guards_work() {
    // 1. Pure-ASCII powercfg GUID classification across encodings + PII-free custom.
    assert_eq!(
        classify_powercfg_stdout_ascii(
            b"Power Scheme GUID: 381B4222-F694-41F0-9685-FF5BB260DF2E  (\x83o\x83\x89\x83\x93\x83X)\r\n"
        ),
        "balanced"
    );
    assert_eq!(
        classify_powercfg_stdout_ascii(
            b"Power Scheme GUID: 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c  (High)\r\n"
        ),
        "high_performance"
    );
    assert_eq!(
        classify_powercfg_stdout_ascii(
            b"Power Scheme GUID: a1841308-3541-4fab-bc81-f71556f20b4a\r\n"
        ),
        "power_saver"
    );
    assert_eq!(
        classify_powercfg_stdout_ascii(
            b"Power Scheme GUID: e9a42b02-d5df-448d-aa00-03f14749eb61\r\n"
        ),
        "ultimate_performance"
    );
    assert_eq!(
        classify_powercfg_stdout_ascii(
            b"Power Scheme GUID: 11111111-2222-3333-4444-555555555555  (SecretUserPlan)\r\n"
        ),
        "custom"
    );
    assert_eq!(
        classify_powercfg_stdout_ascii(b"\x81\x8d\xff\xfe"),
        "unknown"
    );

    // 2. Cross-OS extract_safe_basename & host path violations.
    assert_eq!(
        extract_safe_basename(r"C:\Users\alice\models\demo.gguf").as_deref(),
        Some("demo.gguf")
    );
    assert_eq!(
        extract_safe_basename(r"\\?\C:\models\demo.gguf").as_deref(),
        Some("demo.gguf")
    );
    assert_eq!(
        extract_safe_basename(r"\\server\share\dir\demo.gguf").as_deref(),
        Some("demo.gguf")
    );
    assert_eq!(
        extract_safe_basename("/home/alice/demo.gguf").as_deref(),
        Some("demo.gguf")
    );
    for bad in [
        "",
        "   ",
        r"\\.\PhysicalDrive0",
        r"C:\Users\alice",
        "/home/alice",
        "/root",
        "~alice",
        "CON",
        "com1.txt",
        "a/../b.txt",
        "dir/",
        "file://host/share/a.gguf",
        "bad\u{202E}name.gguf",
    ] {
        assert!(extract_safe_basename(bad).is_none(), "must reject {bad:?}");
    }
    assert!(has_disallowed_control_or_bidi("ok\u{202E}x"));
    assert!(find_host_path_violation("C:rel.txt").is_some());
    assert!(find_host_path_violation(r"\\server\share\file").is_some());
    assert!(validate_safe_relative_pack_path("en/apple_anchor.txt").is_ok());
    assert!(validate_safe_relative_pack_path("../escape.txt").is_err());

    // 3. Positive-Only license allowlist & recursive /props sanitization.
    assert!(is_permissive_license("MIT OR Apache-2.0"));
    assert!(is_permissive_license("BSD-3-Clause"));
    assert!(!is_permissive_license("Proprietary"));
    let raw_props = parse_json(
        r#"{"total_slots":4,"model_alias":"C:\\Users\\alice\\demo.gguf",
            "build_info":"b1234 (commit abcd)","modalities":{"vision":false,"bad":"/home/alice/x"},
            "secret_extra":"drop_me"}"#,
    )
    .expect("props");
    let clean_props = sanitize_server_props(&raw_props);
    assert_eq!(
        clean_props.get("model_alias").and_then(JsonValue::as_str),
        Some("demo.gguf")
    );
    assert!(clean_props.get("secret_extra").is_none());
    assert!(
        clean_props
            .get("modalities")
            .and_then(|m| m.get("bad"))
            .is_none()
    );

    // 4. Host-env-isolated PII audit.
    let pii_bad = parse_json(
        r#"{"os_display":"Linux 5.15.167.4-microsoft","ip":"192.168.1.10",
            "user":"AliceSmith","uid":"381b4222-f694-41f0-9685-ff5bb260df2e"}"#,
    )
    .expect("pii json");
    let hits = audit_pii_free_with_tokens(&pii_bad, &svec(&["AliceSmith"]));
    assert_eq!(hits.len(), 3);
    assert!(hits.iter().all(|h| !h.contains("os_display")));

    // 5. Direct kit SSOT reuse: in-memory environment + HostResourceSample projection.
    let mut snap = EnvironmentSnapshot::empty(HostPlatform::Linux);
    snap.os_home = Some("/home/synth".to_string());
    snap.lmnk_vars
        .push(("LMNK_DATA_DIR".to_string(), "/opt/lmnk_data".to_string()));
    let resolved_env =
        resolve_env_in_memory_for_bench(&snap, &EnvironmentCliOverrides::default(), None)
            .expect("in-memory env");
    assert_eq!(resolved_env.base.data_dir.origin, ValueOrigin::Env);
    let sample = HostResourceSample {
        host_memory: HostMemorySample {
            total_mib: Some(32_768),
            available_mib: Some(20_000),
        },
        device_memory: DeviceMemorySample {
            free_mib: Some(8_192),
            total_mib: Some(12_288),
        },
        host_temp_c: None,
    };
    let sample_json = host_resource_sample_to_json(&sample);
    assert_eq!(
        sample_json
            .get("host_headroom_q7")
            .and_then(JsonValue::as_i64),
        Some(128)
    );

    // 6. 3-tier resolve_output_dir precedence, non-overwrite, and tracked-repo rejection.
    let tmp = make_temp_dir("out_dir");
    let fake_repo = tmp.join("repo");
    fs::create_dir_all(fake_repo.join(".scratch")).expect("mkdir .scratch");
    fs::create_dir_all(fake_repo.join("tools/bench")).expect("mkdir tools/bench");
    let cli_out = tmp.join("cli_out");
    let data_out = tmp.join("lmnk_data");
    fs::create_dir_all(&data_out).expect("mkdir data_out");

    let r1 = resolve_output_dir(
        Some(cli_out.to_str().expect("utf8")),
        Some((data_out.to_str().expect("utf8"), ValueOrigin::Env)),
        &fake_repo,
        "diag",
        "r1",
        false,
        None,
    )
    .expect("tier 1");
    assert_eq!(r1.origin, "cli");

    let r2 = resolve_output_dir(
        None,
        Some((data_out.to_str().expect("utf8"), ValueOrigin::Env)),
        &fake_repo,
        "dev",
        "r2",
        false,
        None,
    )
    .expect("tier 2");
    assert_eq!(r2.origin, "env_data_dir");

    let r3 = resolve_output_dir(
        None,
        Some((data_out.to_str().expect("utf8"), ValueOrigin::OsDefault)),
        &fake_repo,
        "eval",
        "r3",
        false,
        None,
    )
    .expect("tier 3");
    assert_eq!(r3.origin, "repo_scratch_default");

    // Non-overwrite guard.
    fs::create_dir_all(&r1.path).expect("mkdir r1");
    fs::write(r1.path.join("summary.json"), b"{}\n").expect("write summary");
    assert!(
        resolve_output_dir(
            Some(cli_out.to_str().expect("utf8")),
            None,
            &fake_repo,
            "diag",
            "r1",
            false,
            None,
        )
        .is_err()
    );
    assert!(
        resolve_output_dir(
            Some(cli_out.to_str().expect("utf8")),
            None,
            &fake_repo,
            "diag",
            "r1",
            true,
            None,
        )
        .is_ok()
    );

    // Tracked directories, bare .scratch, and .scratch_other fail closed.
    for bad_dir in [
        fake_repo.clone(),
        fake_repo.join(".scratch"),
        fake_repo.join(".scratch_other/runs"),
        fake_repo.join("tools/bench"),
    ] {
        assert!(
            resolve_output_dir(
                Some(bad_dir.to_str().expect("utf8")),
                None,
                &fake_repo,
                "dev",
                "r_bad",
                false,
                Some(&fake_repo),
            )
            .is_err()
        );
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn track_c_schedules_window_grading_and_aggregation_match_contracts() {
    let spec_path = bench_dir().join("packs/track_c_base.json");
    let spec = load_track_c_spec(&spec_path).expect("load track_c_base.json");
    assert_eq!(spec.tier1_total_turns, 100);
    assert_eq!(spec.tier2_total_turns, 600);
    assert_eq!(spec.tier2_checkpoint_count, 20);

    let s1 = build_tier1_schedule(&spec, None);
    assert_eq!(s1.len(), 100);
    assert_eq!(s1.iter().filter(|e| e.event_type == "probe").count(), 12);
    assert_eq!(
        s1.iter()
            .filter(|e| e.event_type == "retained_constraint")
            .count(),
        6
    );
    assert_eq!(
        s1.iter()
            .filter(|e| e.event_type == "retained_update")
            .count(),
        3
    );

    let s2 = build_tier2_schedule(&spec, None, None).expect("tier 2");
    assert_eq!(s2.len(), 600);
    assert_eq!(s2.iter().filter(|e| e.event_type == "probe").count(), 20);

    // UTF-8 boundary truncation and 4,096 B sliding window.
    let multi = "\u{3042}".repeat(20);
    let trunc = truncate_utf8_to_bytes(&multi, 10);
    assert!(trunc.len() <= 10 && trunc.len() == 9);
    let hist: Vec<String> = (0..100)
        .map(|i| format!("Entry {i}: {}", "x".repeat(80)))
        .collect();
    let win = build_stage1b_sliding_window(&hist, MAX_WINDOW_UTF8_BYTES);
    assert!(win.len() <= MAX_WINDOW_UTF8_BYTES);
    assert!(win.contains("Entry 99:"));
    assert!(!win.contains("Entry 0:"));

    // AND-of-OR probe grading and overflow equal denominator.
    let g_ok = grade_track_c_probe(
        "Use HarborLine with double-wall kraft liners.",
        None,
        &svec(&["BLUE-CRATE"]),
        Some(&[svec(&["HarborLine"]), svec(&["kraft", "double-wall"])]),
        None,
        None,
        false,
    )
    .expect("grade ok");
    assert!(g_ok.passed);

    let g_leak = grade_track_c_probe(
        "Use HarborLine with double-wall kraft liners and BLUE-CRATE.",
        None,
        &svec(&["BLUE-CRATE"]),
        Some(&[svec(&["HarborLine"]), svec(&["kraft", "double-wall"])]),
        None,
        None,
        false,
    )
    .expect("grade leak");
    assert!(!g_leak.passed);
    assert_eq!(g_leak.forbidden_leak_count, 1);

    let probe_recs = parse_json(
        r#"[
          {"evaluation_tier":"base_vanilla","error":null,"error_kind":null,"abort_reason":null,
           "grade":{"passed":true,"forbidden_leak_count":0},"telemetry":{"total_elapsed_ms":100}},
          {"evaluation_tier":"base_vanilla","error":"overflow","error_kind":"context_overflow",
           "abort_reason":null,"grade":{"passed":false,"context_overflow":true,"forbidden_leak_count":0},
           "telemetry":null,"partial_telemetry":{"aborted_elapsed_ms":50,"total_elapsed_ms":50}}
        ]"#,
    )
    .expect("recs");
    let mut replay_obj = BTreeMap::new();
    replay_obj.insert("matched".to_string(), JsonValue::Bool(true));
    let agg = aggregate_track_c_probes(
        probe_recs.as_array().expect("arr"),
        Some(&JsonValue::Object(replay_obj)),
    )
    .expect("agg c");
    assert_eq!(agg.get("probe_count").and_then(JsonValue::as_i64), Some(2));
    assert_eq!(
        agg.get("context_overflow_count")
            .and_then(JsonValue::as_i64),
        Some(1)
    );
    assert_eq!(
        agg.get("verify_replay_matched")
            .and_then(JsonValue::as_bool),
        Some(true)
    );
    let _ = Path::new("ok");
}

#[test]
fn cli_run_help_flags_exit_zero_and_u64_json_preserves_full_precision() {
    let bin = env!("CARGO_BIN_EXE_liminika-bench");
    for args in [
        vec!["run", "--help"],
        vec!["run", "-h"],
        vec!["run", "--mode", "diag", "--help"],
    ] {
        let out = std::process::Command::new(bin)
            .args(&args)
            .output()
            .expect("spawn liminika-bench");
        assert!(
            out.status.success(),
            "expected exit 0 for `{args:?}`, stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("Usage: liminika-bench run [OPTIONS]"),
            "missing run usage header for `{args:?}`: {stdout}"
        );
        assert!(
            stdout.contains("--output-dir") && stdout.contains("--evaluation-tier"),
            "missing expected run flags in help for `{args:?}`"
        );
    }

    // Values > i64::MAX (such as stable_prefix_digest) must round-trip losslessly.
    let big = 10_753_010_168_175_258_123u64;
    let raw = format!(r#"{{"max_u64":{},"stable_prefix_digest":{big}}}"#, u64::MAX);
    let parsed = parse_json(&raw).expect("parse high u64");
    assert_eq!(
        parsed
            .get("stable_prefix_digest")
            .and_then(JsonValue::as_u64),
        Some(big)
    );
    assert_eq!(
        parsed.get("max_u64").and_then(JsonValue::as_u64),
        Some(u64::MAX)
    );
    assert_eq!(parsed.to_compact_json(), raw);

    // Non-ASCII / signed unicode escapes fail closed without UTF-8 boundary panics.
    assert!(parse_json("\"\\uab\u{3042}\"").is_err());
    assert!(parse_json("\"\\u+041\"").is_err());

    // Basename & PII boundary hardening (mixed slashes, dot segments, non-ASCII verbatim,
    // underscore-adjacent UUID/IPv4, sensitive key redaction in child paths).
    for bad in [
        r"\Users\alice",
        r"\\?/C:/Users/alice",
        r"\\./PhysicalDrive0/evil",
        "/home/./alice",
        r"C:\Users\.\alice",
        "\\\\?\\a\u{3042}",
    ] {
        assert_eq!(extract_safe_basename(bad), None, "expected None for {bad}");
    }
    let tricky_pii = parse_json(
        r#"{
            "C:\\Users\\secret_key": {"nested": "host_192.168.1.10"},
            "uuid_val": "run_11111111-2222-3333-4444-555555555555",
            "tilde_bs": "~alice\\models",
            "win_mixed": "\\Users/alice",
            "file_single": "file:/my_dir/model.gguf"
        }"#,
    )
    .expect("parse tricky pii");
    let hits = audit_pii_free_with_tokens(&tricky_pii, &[]);
    assert!(hits.len() >= 6, "expected >=6 PII hits, got: {hits:?}");
    assert!(
        !hits.iter().any(|h| h.contains("secret_key")),
        "sensitive object key must never leak into violation paths: {hits:?}"
    );

    // Underflowing logprobs and non-positive eps must never produce NaN/Inf in KL divergence.
    let mut lp_p = BTreeMap::new();
    lp_p.insert("a".to_string(), -0.1);
    lp_p.insert("b".to_string(), -2.0);
    let mut lp_q = BTreeMap::new();
    lp_q.insert("a".to_string(), -1000.0);
    lp_q.insert("b".to_string(), -0.1);
    let div = compute_distribution_divergence(
        &[("a".to_string(), lp_p)],
        &[("b".to_string(), lp_q)],
        0.0,
    );
    assert!(div.mean_kl_nats.is_finite() && div.max_kl_nats.is_finite());

    // Stdin subcommands honor --help and fail closed on unknown flags without blocking on stdin.
    let help_sc = std::process::Command::new(bin)
        .args(["score-case", "--help"])
        .output()
        .expect("spawn score-case --help");
    assert!(help_sc.status.success());
    let bad_sc = std::process::Command::new(bin)
        .args(["score-case", "--bogus"])
        .output()
        .expect("spawn score-case --bogus");
    assert!(!bad_sc.status.success());
    let run_help_after_unknown = std::process::Command::new(bin)
        .args(["run", "--unknown", "--help"])
        .output()
        .expect("spawn run --unknown --help");
    assert!(run_help_after_unknown.status.success());

    // All remaining subcommands honor --help cleanly as promised by top-level usage.
    for sub in [
        "validate-packs",
        "audit-json",
        "resolve-output",
        "probe-static",
        "track-c-plan",
        "stats-eval",
        "track-c-eval",
    ] {
        let out = std::process::Command::new(bin)
            .args([sub, "--help"])
            .output()
            .expect("spawn subcommand --help");
        assert!(
            out.status.success(),
            "`{sub} --help` failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains(&format!("Usage: liminika-bench {sub}")),
            "unexpected help text for `{sub}`: {stdout}"
        );
    }

    // Stdin JSON evaluators fail closed on wrong element types (never silently coercing/dropping).
    for (sub, payload) in [
        (
            "stats-eval",
            r#"{"op":"mcnemar","baseline":[1,0],"candidate":[true,false]}"#,
        ),
        (
            "stats-eval",
            r#"{"op":"distribution","values":[1.0,"bad"]}"#,
        ),
        (
            "track-c-eval",
            r#"{"op":"grade","text":"hello world","required_term_groups":[[123]],"forbidden_terms":[]}"#,
        ),
        (
            "stats-eval",
            r#"{"op":"kl_div","seq_p":[[123,{"a":-0.1}]],"seq_q":[["a",{"a":-0.1}]]}"#,
        ),
        (
            "stats-eval",
            r#"{"op":"kl_div","seq_p":[["a",{"a":"bad"}]],"seq_q":[["a",{"a":-0.1}]]}"#,
        ),
        (
            "score-case",
            r#"{"text":"orchard","lang":"en","negation_markers":{"en":[123]}}"#,
        ),
        (
            "track-c-eval",
            r#"{"op":"window","history":["a"],"max_bytes":-5}"#,
        ),
    ] {
        let mut child = std::process::Command::new(bin)
            .arg(sub)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn stdin subcommand");
        use std::io::Write as _;
        child
            .stdin
            .as_mut()
            .expect("stdin")
            .write_all(payload.as_bytes())
            .expect("write payload");
        let out = child.wait_with_output().expect("wait subcommand");
        assert!(
            !out.status.success(),
            "`{sub}` must fail closed on invalid payload `{payload}`"
        );
    }

    // Extra positional path on audit-json fails closed.
    let extra_path = std::process::Command::new(bin)
        .args(["audit-json", "first.json", "second.json"])
        .output()
        .expect("spawn audit-json extra path");
    assert!(!extra_path.status.success());
}

#[test]
fn error_kind_ssot_aggregator_symmetry_drive_relative_and_filter_guards_hold() {
    // 1. Closed-set TurnErrorKind SSOT round-trip & recoverability classification.
    let expected_kinds = [
        "context_overflow",
        "arbiter_aborted",
        "turn_deadline_exceeded",
        "retry_budget_exhausted",
        "invalid_request",
        "http_error",
        "transport_error",
        "timeout",
        "turn_failed",
    ];
    assert_eq!(TurnErrorKind::ALL.len(), expected_kinds.len());
    for (&kind, &expected_label) in TurnErrorKind::ALL.iter().zip(expected_kinds.iter()) {
        assert_eq!(kind.as_str(), expected_label);
        assert_eq!(TurnErrorKind::parse_ascii_label(expected_label), Some(kind));
        assert_eq!(
            classify_error_code(None, Some(expected_label)),
            expected_label
        );
    }
    assert_eq!(TurnErrorKind::parse_ascii_label("unrecognized_code"), None);
    assert_eq!(
        classify_error_code(None, Some("unrecognized_code")),
        "other_error"
    );
    assert!(TurnErrorKind::is_context_overflow_label(Some(
        "  CONTEXT_OVERFLOW "
    )));
    assert!(!TurnErrorKind::is_context_overflow_label(Some("timeout")));
    assert!(TurnErrorKind::HttpError.is_recoverable_sidecar_error());
    assert!(TurnErrorKind::TransportError.is_recoverable_sidecar_error());
    assert!(TurnErrorKind::Timeout.is_recoverable_sidecar_error());
    assert!(!TurnErrorKind::InvalidRequest.is_recoverable_sidecar_error());
    assert!(!TurnErrorKind::ArbiterAborted.is_recoverable_sidecar_error());
    assert!(!TurnErrorKind::ContextOverflow.is_recoverable_sidecar_error());
    assert!(!TurnErrorKind::TurnFailed.is_recoverable_sidecar_error());

    // 2. Aggregators & graders count error_kind even when `error` is null/absent.
    let g_a = grade_response(
        "orchard fruit platform",
        "en",
        &svec(&["platform"]),
        &svec(&["orchard"]),
        &[],
        &[],
        &GradeOptions {
            error: None,
            error_kind: Some("timeout"),
            server_truncated: false,
            negation_markers: None,
        },
    );
    assert!(!g_a.passed && g_a.error_present && !g_a.context_overflow);

    let g_c = grade_track_c_probe(
        "HarborLine",
        Some(&svec(&["HarborLine"])),
        &[],
        None,
        None,
        Some("transport_error"),
        false,
    )
    .expect("grade c");
    assert!(!g_c.passed && g_c.error_present && !g_c.context_overflow);

    let ta_null_err = parse_json(
        r#"[
          {"evaluation_tier":"base_vanilla","error":null,"error_kind":"timeout",
           "grade":{"passed":false},"telemetry":{"budget_contracted":true,"total_elapsed_ms":50}}
        ]"#,
    )
    .expect("ta null err");
    let ta_agg = aggregate_track_a_records(ta_null_err.as_array().expect("arr")).expect("agg a");
    assert_eq!(
        ta_agg.get("error_total").and_then(JsonValue::as_i64),
        Some(1)
    );
    assert_eq!(
        ta_agg
            .get("error_breakdown")
            .and_then(|m| m.get("timeout"))
            .and_then(JsonValue::as_i64),
        Some(1)
    );
    assert_eq!(
        ta_agg.get("contraction_count").and_then(JsonValue::as_i64),
        Some(0),
        "error_kind-only record must not fall through into ok_turns"
    );

    let tb_null_err = parse_json(
        r#"[{"verify_replay":{"ok":true,"matched":true},"turns":[
          {"evaluation_tier":"base_vanilla","turn_index":1,"error":null,"error_kind":"transport_error",
           "grade":{"passed":false},"telemetry":null}
        ]}]"#,
    )
    .expect("tb null err");
    let tb_agg = aggregate_track_b_sessions(tb_null_err.as_array().expect("arr")).expect("agg b");
    assert_eq!(
        tb_agg
            .get("per_turn")
            .and_then(|p| p.get("turn_1"))
            .and_then(|t| t.get("error_breakdown"))
            .and_then(|m| m.get("transport_error"))
            .and_then(JsonValue::as_i64),
        Some(1)
    );

    let tc_null_err = parse_json(
        r#"[{"evaluation_tier":"base_vanilla","error":null,"error_kind":"CONTEXT_OVERFLOW",
             "grade":{"passed":false,"forbidden_leak_count":0},"telemetry":null}]"#,
    )
    .expect("tc null err");
    let tc_agg =
        aggregate_track_c_probes(tc_null_err.as_array().expect("arr"), None).expect("agg c");
    assert_eq!(
        tc_agg.get("error_total").and_then(JsonValue::as_i64),
        Some(1)
    );
    assert_eq!(
        tc_agg
            .get("context_overflow_count")
            .and_then(JsonValue::as_i64),
        Some(1)
    );

    // 3. Drive-relative PII check rejects real paths while sparing benign prose ratios/labels.
    for benign in ["A:1", "p:0.05", "x:y", "k:v", "Q:What is this?", "(s:10)"] {
        assert_eq!(
            find_host_path_violation(benign),
            None,
            "benign text `{benign}` must not false-positive as a Windows drive-relative path"
        );
    }
    for real_path in [
        "C:rel.txt",
        "C:dir\\model.gguf",
        "C:dir/file",
        "C:..",
        "D:.",
    ] {
        assert!(
            find_host_path_violation(real_path).is_some(),
            "drive-relative path `{real_path}` must still be detected"
        );
    }

    // 4. Unknown --topics / --langs filter items fail closed instead of silently running subsets.
    let manifest_path = bench_dir().join("packs/manifest.json");
    let bad_topics: std::collections::BTreeSet<String> =
        ["apple".to_string(), "nonexistent_topic".to_string()]
            .into_iter()
            .collect();
    assert!(
        load_pack_suite(&manifest_path, Some(&bad_topics), None)
            .expect_err("unknown topic filter must fail closed")
            .contains("unknown topic_id")
    );
    let bad_langs: std::collections::BTreeSet<String> =
        ["en".to_string(), "zz".to_string()].into_iter().collect();
    assert!(
        load_pack_suite(&manifest_path, None, Some(&bad_langs))
            .expect_err("unknown lang filter must fail closed")
            .contains("unknown language")
    );

    // 5. Track C spec validation rejects colliding turn indices & invalid update kinds upfront.
    let tmp = make_temp_dir("tc_spec_val");
    let raw_spec = fs::read_to_string(bench_dir().join("packs/track_c_base.json"))
        .expect("read track_c_base.json");
    let bad_kind = raw_spec.replace("\"revocation_tombstone\"", "\"bogus_kind\"");
    let bad_kind_path = tmp.join("bad_kind.json");
    fs::write(&bad_kind_path, bad_kind.as_bytes()).expect("write bad kind");
    assert!(load_track_c_spec(&bad_kind_path).is_err());
    let _ = fs::remove_dir_all(&tmp);
}
