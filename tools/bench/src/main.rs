// name: tools/bench/src/main.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Unified CLI for `liminika-bench` combining direct in-process live benchmark execution
//! (`run`) with offline pack validation, grading, statistics, PII auditing, output-root
//! resolution, static provenance probing, and Track C-Base planning.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use liminika_bench::diag::{
    DEFAULT_KL_EPS, NOMINAL_DIAG_HOST_AXIS, TokenProbStep, compute_distribution_divergence,
    parse_completion_token_probs,
};
use liminika_bench::json::{JsonValue, parse_json, sha256_file};
use liminika_bench::output_dir::resolve_output_dir;
use liminika_bench::packs::{format_naive_stage1b_prompt, load_pack_suite};
use liminika_bench::provenance::{
    audit_pii_free, audit_pii_free_with_tokens, classify_powercfg_stdout_ascii,
    extract_safe_basename, is_permissive_license, probe_git_provenance,
    probe_host_telemetry_via_kit, probe_power_plan, resolve_env_for_bench, sanitize_server_props,
};
use liminika_bench::runner::{parse_run_args, run_live_bench};
use liminika_bench::scoring::{GradeOptions, detect_repetition_collapse, grade_response};
use liminika_bench::stats::{
    aggregate_track_a_records, aggregate_track_b_sessions, latin_square_stage_order,
    mcnemar_exact_two_sided, summarize_distribution, verify_turn_time_equation, wilson_ci_95,
};
use liminika_bench::track_c::{
    MAX_WINDOW_UTF8_BYTES, TIER1_STAGES, TIER2_STAGES, aggregate_track_c_probes,
    build_stage1b_sliding_window, build_tier1_schedule, build_tier2_schedule, grade_track_c_probe,
    load_track_c_spec,
};
use liminika_kit::{
    EnvironmentCliOverrides, NativeHostTelemetry, ValueOrigin, format_redacted_environment_json,
};

fn print_help() {
    println!(
        "Usage: liminika-bench <SUBCOMMAND> [OPTIONS]\n\
         \n\
         Unified zero-external-dependency benchmark CLI (in-process liminika-kit, zero IPC).\n\
         \n\
         Subcommands:\n\
           run             Execute live diag / a / b / ab / c1 / c2 / all via liminika-kit.\n\
           validate-packs  Validate pack manifest, undirected .txt packs, and track_c_base.json.\n\
           score-case      Grade one JSON request from stdin across Anchor/Pull/Deny/stability.\n\
           stats-eval      Evaluate statistical/KL/aggregation JSON request from stdin.\n\
           audit-json      Run PII-zero audit, /props sanitization, or ASCII powercfg check.\n\
           resolve-output  Verify 3-tier output directory precedence and safety guards.\n\
           probe-static    Emit static git provenance, ASCII power plan, and kit telemetry.\n\
           track-c-plan    Emit deterministic Track C-Base c1 or c2 schedule JSON.\n\
           track-c-eval    Evaluate Track C sliding window, probe grade, or aggregation stdin JSON.\n\
         \n\
         Options:\n\
           -h, --help      Show this help message (use `<SUBCOMMAND> --help` for subcommand help)."
    );
}

fn print_run_help() {
    println!(
        "Usage: liminika-bench run [OPTIONS]\n\
         \n\
         Execute live diag / Track A/B / Track C-Base directly via in-process liminika-kit.\n\
         \n\
         Options:\n\
           --mode <dev|eval|diag>         Execution mode (default: dev).\n\
           --track <a|b|ab|c1|c2|all>     Track selection (default: ab).\n\
           --evaluation-tier <TIER>       base_vanilla or full_stack (default: base_vanilla).\n\
           --enable-arbiter-stage         Add opt-in 2_arb comparison stage in Track A/B.\n\
           --arbiter-top-logprobs <0|5>   Explicit top_logprobs for 2_arb (default: 5).\n\
           --resume                       Resume Track C-Base from atomic NDJSON checkpoints.\n\
           --run-id <ID>                  Single-segment run identifier (required for --resume).\n\
           --output-dir <PATH>            Tier-1 explicit output root override.\n\
           --models <CSV>                 Optional comma-separated model filter.\n\
           --topics <CSV>                 Optional comma-separated Track A/B topic filter.\n\
           --langs <CSV>                  Optional comma-separated language filter (ja,en).\n\
           --max-tokens <N>               Max generated tokens per turn (default: 160).\n\
           --seed <N>                     Deterministic RNG seed (default: 42).\n\
           --temperature-milli <N>        Temperature in thousandths (default: 0).\n\
           --ctx-size <N>                 Override n_ctx across phases.\n\
           --gpu-layers <N>               GPU offload layer count (default: 99).\n\
           --turn-timeout-sec <SEC>       Per-turn deadline in seconds (default: 90).\n\
           --endpoint <ADDR>              Numeric loopback server (127.0.0.1:PORT / [::1]:PORT).\n\
           --acquisition-manifest <PATH>  Path to acquisition_manifest.json.\n\
           --pack-manifest <PATH>         Path to tools/bench/packs/manifest.json.\n\
           --track-c-manifest <PATH>      Path to tools/bench/packs/track_c_base.json.\n\
           --config / --home-dir / --data-dir / --state-dir / --models-dir /\n\
           --model-path / --inference-bin Direct LMNK_* / lmnk.conf CLI overrides.\n\
           -h, --help                     Show this help message."
    );
}

fn has_help_flag(args: &[String], value_flags: &[&str]) -> bool {
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        if matches!(arg, "-h" | "--help") {
            return true;
        }
        if value_flags.contains(&arg) {
            i += 2;
            continue;
        }
        i += 1;
    }
    false
}

fn has_run_help_flag(args: &[String]) -> bool {
    const RUN_VALUE_FLAGS: &[&str] = &[
        "--mode",
        "--track",
        "--evaluation-tier",
        "--arbiter-top-logprobs",
        "--run-id",
        "--output-dir",
        "--models",
        "--topics",
        "--langs",
        "--max-tokens",
        "--seed",
        "--temperature-milli",
        "--ctx-size",
        "--gpu-layers",
        "--turn-timeout-sec",
        "--endpoint",
        "--acquisition-manifest",
        "--pack-manifest",
        "--track-c-manifest",
        "--config",
        "--home-dir",
        "--data-dir",
        "--state-dir",
        "--models-dir",
        "--model-path",
        "--inference-bin",
    ];
    has_help_flag(args, RUN_VALUE_FLAGS)
}

fn check_stdin_subcommand_args(name: &str, rest: &[String]) -> Result<bool, String> {
    if has_help_flag(rest, &[]) {
        println!("Usage: liminika-bench {name} < request.json");
        return Ok(true);
    }
    if let Some(first) = rest.first() {
        return Err(format!(
            "unexpected argument `{first}` for `{name}` (reads JSON from stdin; use `--help`)"
        ));
    }
    Ok(false)
}

fn read_stdin_bytes() -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    io::stdin()
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed reading stdin: {e}"))?;
    Ok(buf)
}

fn read_stdin_json() -> Result<JsonValue, String> {
    let bytes = read_stdin_bytes()?;
    let text = std::str::from_utf8(&bytes).map_err(|e| format!("stdin invalid UTF-8: {e}"))?;
    parse_json(text)
}

fn parse_csv_set(raw: &str) -> BTreeSet<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

fn cmd_validate_packs(args: &[String]) -> Result<JsonValue, String> {
    let mut manifest = PathBuf::from("tools/bench/packs/manifest.json");
    let mut track_c = Some(PathBuf::from("tools/bench/packs/track_c_base.json"));
    let mut topics: Option<BTreeSet<String>> = None;
    let mut langs: Option<BTreeSet<String>> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--manifest" => {
                i += 1;
                manifest = PathBuf::from(args.get(i).ok_or("missing --manifest value")?);
            }
            "--track-c" => {
                i += 1;
                track_c = Some(PathBuf::from(args.get(i).ok_or("missing --track-c value")?));
            }
            "--no-track-c" => track_c = None,
            "--topics" => {
                i += 1;
                topics = Some(parse_csv_set(args.get(i).ok_or("missing --topics value")?));
            }
            "--langs" => {
                i += 1;
                langs = Some(parse_csv_set(args.get(i).ok_or("missing --langs value")?));
            }
            other => return Err(format!("unknown validate-packs flag `{other}`")),
        }
        i += 1;
    }

    let suite = load_pack_suite(&manifest, topics.as_ref(), langs.as_ref())?;
    let mut out = match suite.to_summary_json() {
        JsonValue::Object(m) => m,
        _ => BTreeMap::new(),
    };
    if let Some(first) = suite.track_a.first() {
        let sample_prompt = format_naive_stage1b_prompt(
            &first.lang,
            &suite.stage1b_neutral_headers,
            &first.anchor_text,
            &first.pull_text,
            &first.deny_text,
            &first.question,
        )?;
        out.insert(
            "sample_stage1b_prompt_bytes".to_string(),
            JsonValue::Int(sample_prompt.len() as i64),
        );
    }
    if let Some(tc_path) = track_c {
        let tc = load_track_c_spec(&tc_path)?;
        let mut tc_obj = BTreeMap::new();
        tc_obj.insert("suite_id".to_string(), JsonValue::Str(tc.suite_id));
        tc_obj.insert("sha256".to_string(), JsonValue::Str(sha256_file(&tc_path)?));
        tc_obj.insert(
            "tier1_total_turns".to_string(),
            JsonValue::Int(tc.tier1_total_turns as i64),
        );
        tc_obj.insert(
            "tier2_total_turns".to_string(),
            JsonValue::Int(tc.tier2_total_turns as i64),
        );
        tc_obj.insert(
            "probe_count".to_string(),
            JsonValue::Int(tc.probes.len() as i64),
        );
        out.insert("track_c".to_string(), JsonValue::Object(tc_obj));
    }
    Ok(JsonValue::Object(out))
}

fn json_str_list(val: &JsonValue, key: &str) -> Result<Vec<String>, String> {
    let Some(arr) = val.get(key).and_then(JsonValue::as_array) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(
            item.as_str()
                .ok_or_else(|| format!("non-string element in `{key}`"))?
                .to_string(),
        );
    }
    Ok(out)
}

fn cmd_score_case() -> Result<JsonValue, String> {
    let req = read_stdin_json()?;
    if req.get("op").and_then(JsonValue::as_str) == Some("repetition_collapse") {
        let text = req.get("text").and_then(JsonValue::as_str).unwrap_or("");
        let mut obj = BTreeMap::new();
        obj.insert(
            "repetition_collapsed".to_string(),
            JsonValue::Bool(detect_repetition_collapse(text)),
        );
        return Ok(JsonValue::Object(obj));
    }
    let text = req.get("text").and_then(JsonValue::as_str).unwrap_or("");
    let lang = req.get("lang").and_then(JsonValue::as_str).unwrap_or("en");
    let anchor = json_str_list(&req, "anchor_terms")?;
    let pull = json_str_list(&req, "pull_terms")?;
    let deny_dir = json_str_list(&req, "deny_direct_terms")?;
    let deny_eco = json_str_list(&req, "deny_ecosystem_terms")?;
    let error = req.get("error").and_then(JsonValue::as_str);
    let error_kind = req.get("error_kind").and_then(JsonValue::as_str);
    let server_truncated = req
        .get("server_truncated")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);

    let custom_markers: Option<BTreeMap<String, Vec<String>>> = match req.get("negation_markers") {
        None | Some(JsonValue::Null) => None,
        Some(raw) => {
            let obj = raw
                .as_object()
                .ok_or("`negation_markers` must be an object of string arrays")?;
            let mut m = BTreeMap::new();
            for (k, v) in obj {
                let arr = v
                    .as_array()
                    .ok_or_else(|| format!("`negation_markers[{k}]` must be an array"))?;
                let mut list = Vec::with_capacity(arr.len());
                for item in arr {
                    list.push(
                        item.as_str()
                            .ok_or_else(|| {
                                format!("`negation_markers[{k}]` elements must be strings")
                            })?
                            .to_string(),
                    );
                }
                m.insert(k.clone(), list);
            }
            Some(m)
        }
    };

    let opts = GradeOptions {
        error,
        error_kind,
        server_truncated,
        negation_markers: custom_markers.as_ref(),
    };
    let grade = grade_response(text, lang, &anchor, &pull, &deny_dir, &deny_eco, &opts);
    Ok(grade.to_json())
}

fn parse_step_seq(val: &JsonValue, key: &str) -> Result<Vec<TokenProbStep>, String> {
    let arr = val
        .get(key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("missing `{key}` array"))?;
    let mut steps = Vec::with_capacity(arr.len());
    for item in arr {
        let pair = item.as_array().ok_or("step entry must be [tok, map]")?;
        if pair.len() != 2 {
            return Err("step entry must have length 2".to_string());
        }
        let tok = pair[0]
            .as_str()
            .ok_or("step entry token (index 0) must be a string")?
            .to_string();
        let obj = pair[1]
            .as_object()
            .ok_or("step entry distribution (index 1) must be an object")?;
        let mut dist = BTreeMap::new();
        for (k, v) in obj {
            let lp = v
                .as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("step entry logprob for `{k}` must be a finite number"))?;
            dist.insert(k.clone(), lp);
        }
        steps.push((tok, dist));
    }
    Ok(steps)
}

fn cmd_stats_eval() -> Result<JsonValue, String> {
    let req = read_stdin_json()?;
    let op = req
        .get("op")
        .and_then(JsonValue::as_str)
        .ok_or("stats-eval request missing `op`")?;
    match op {
        "wilson" => {
            let k = usize::try_from(
                req.get("k")
                    .and_then(JsonValue::as_i64)
                    .ok_or("missing integer `k`")?,
            )
            .map_err(|_| "negative `k`")?;
            let n = usize::try_from(
                req.get("n")
                    .and_then(JsonValue::as_i64)
                    .ok_or("missing integer `n`")?,
            )
            .map_err(|_| "negative `n`")?;
            Ok(wilson_ci_95(k, n)?.to_json())
        }
        "mcnemar" => {
            let b_raw = req
                .get("baseline")
                .and_then(JsonValue::as_array)
                .ok_or("missing `baseline`")?;
            let c_raw = req
                .get("candidate")
                .and_then(JsonValue::as_array)
                .ok_or("missing `candidate`")?;
            let mut b = Vec::with_capacity(b_raw.len());
            for v in b_raw {
                b.push(v.as_bool().ok_or("`baseline` elements must be booleans")?);
            }
            let mut c = Vec::with_capacity(c_raw.len());
            for v in c_raw {
                c.push(v.as_bool().ok_or("`candidate` elements must be booleans")?);
            }
            Ok(mcnemar_exact_two_sided(&b, &c)?.to_json())
        }
        "distribution" => {
            let raw_vals = req
                .get("values")
                .and_then(JsonValue::as_array)
                .ok_or("missing `values`")?;
            let mut vals = Vec::with_capacity(raw_vals.len());
            for v in raw_vals {
                vals.push(
                    v.as_f64()
                        .ok_or("`values` elements must be finite numbers")?,
                );
            }
            Ok(summarize_distribution(&vals).to_json())
        }
        "latin_square" => {
            let idx = usize::try_from(
                req.get("item_index")
                    .and_then(JsonValue::as_i64)
                    .ok_or("missing `item_index`")?,
            )
            .map_err(|_| "negative `item_index`")?;
            let stages = json_str_list(&req, "stages")?;
            let rotated = latin_square_stage_order(idx, &stages);
            Ok(JsonValue::Array(
                rotated.into_iter().map(JsonValue::Str).collect(),
            ))
        }
        "track_a" => {
            let records = req
                .get("records")
                .and_then(JsonValue::as_array)
                .ok_or("missing `records`")?;
            aggregate_track_a_records(records)
        }
        "track_b" => {
            let sessions = req
                .get("sessions")
                .and_then(JsonValue::as_array)
                .ok_or("missing `sessions`")?;
            aggregate_track_b_sessions(sessions)
        }
        "kl_div" => {
            let seq_p = parse_step_seq(&req, "seq_p")?;
            let seq_q = parse_step_seq(&req, "seq_q")?;
            let eps = req
                .get("eps")
                .and_then(JsonValue::as_f64)
                .unwrap_or(DEFAULT_KL_EPS);
            Ok(compute_distribution_divergence(&seq_p, &seq_q, eps).to_json())
        }
        "parse_completion_probs" => {
            let raw = req.get("response").ok_or("missing `response`")?;
            let steps = parse_completion_token_probs(raw)?;
            let out: Vec<JsonValue> = steps
                .into_iter()
                .map(|(tok, dist)| {
                    let map = dist
                        .into_iter()
                        .map(|(k, v)| (k, JsonValue::Float(v)))
                        .collect();
                    JsonValue::Array(vec![JsonValue::Str(tok), JsonValue::Object(map)])
                })
                .collect();
            Ok(JsonValue::Array(out))
        }
        "time_equation" => {
            let get_u64 = |k: &str| -> Result<u64, String> {
                req.get(k)
                    .and_then(JsonValue::as_u64)
                    .ok_or_else(|| format!("missing non-negative `{k}`"))
            };
            let ok = verify_turn_time_equation(
                get_u64("total_elapsed_ms")?,
                get_u64("elapsed_ms")?,
                get_u64("aborted_elapsed_ms")?,
                get_u64("transient_retry_elapsed_ms")?,
            );
            let mut obj = BTreeMap::new();
            obj.insert("valid".to_string(), JsonValue::Bool(ok));
            obj.insert(
                "nominal_diag_host_axis".to_string(),
                NOMINAL_DIAG_HOST_AXIS.to_json(),
            );
            Ok(JsonValue::Object(obj))
        }
        other => Err(format!("unsupported stats-eval op `{other}`")),
    }
}

fn cmd_audit_json(args: &[String]) -> Result<JsonValue, String> {
    let mut path_arg: Option<String> = None;
    let mut extra_tokens: Vec<String> = Vec::new();
    let mut no_host_env = false;
    let mut mode_sanitize_props = false;
    let mut mode_powercfg = false;
    let mut mode_basename: Option<String> = None;
    let mut mode_license: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--extra-token" => {
                i += 1;
                extra_tokens.push(args.get(i).ok_or("missing --extra-token value")?.clone());
            }
            "--no-host-env" => no_host_env = true,
            "--sanitize-props" => mode_sanitize_props = true,
            "--powercfg-ascii-stdin" => mode_powercfg = true,
            "--extract-basename" => {
                i += 1;
                mode_basename = Some(
                    args.get(i)
                        .ok_or("missing --extract-basename value")?
                        .clone(),
                );
            }
            "--check-license" => {
                i += 1;
                mode_license = Some(args.get(i).ok_or("missing --check-license value")?.clone());
            }
            other if !other.starts_with('-') || other == "-" => {
                if path_arg.is_some() {
                    return Err(format!("unexpected extra positional path `{other}`"));
                }
                path_arg = Some(other.to_string());
            }
            other => return Err(format!("unknown audit-json flag `{other}`")),
        }
        i += 1;
    }

    if mode_powercfg {
        let bytes = read_stdin_bytes()?;
        let label = classify_powercfg_stdout_ascii(&bytes);
        let mut obj = BTreeMap::new();
        obj.insert("power_plan".to_string(), JsonValue::Str(label.to_string()));
        return Ok(JsonValue::Object(obj));
    }
    if let Some(raw_path) = mode_basename {
        let mut obj = BTreeMap::new();
        obj.insert(
            "basename".to_string(),
            extract_safe_basename(&raw_path).map_or(JsonValue::Null, JsonValue::Str),
        );
        return Ok(JsonValue::Object(obj));
    }
    if let Some(raw_lic) = mode_license {
        let mut obj = BTreeMap::new();
        obj.insert(
            "permissive".to_string(),
            JsonValue::Bool(is_permissive_license(&raw_lic)),
        );
        return Ok(JsonValue::Object(obj));
    }

    let payload = match path_arg.as_deref() {
        None | Some("-") => read_stdin_json()?,
        Some(path_str) => {
            let text = fs::read_to_string(path_str)
                .map_err(|e| format!("failed reading JSON file: {e}"))?;
            parse_json(&text)?
        }
    };
    if mode_sanitize_props {
        return Ok(sanitize_server_props(&payload));
    }
    let violations = if no_host_env {
        audit_pii_free_with_tokens(&payload, &extra_tokens)
    } else {
        audit_pii_free(&payload, &extra_tokens)
    };
    let mut obj = BTreeMap::new();
    obj.insert(
        "pii_free".to_string(),
        JsonValue::Bool(violations.is_empty()),
    );
    obj.insert(
        "violation_count".to_string(),
        JsonValue::Int(violations.len() as i64),
    );
    obj.insert(
        "violations".to_string(),
        JsonValue::Array(violations.into_iter().map(JsonValue::Str).collect()),
    );
    Ok(JsonValue::Object(obj))
}

fn parse_origin(raw: &str) -> Result<ValueOrigin, String> {
    match raw {
        "cli" => Ok(ValueOrigin::Cli),
        "env" => Ok(ValueOrigin::Env),
        "config" => Ok(ValueOrigin::Config),
        "derived_from_home" => Ok(ValueOrigin::DerivedFromHome),
        "os_default" => Ok(ValueOrigin::OsDefault),
        other => Err(format!("unknown data origin `{other}`")),
    }
}

fn cmd_resolve_output(args: &[String]) -> Result<JsonValue, String> {
    let mut repo_root: Option<PathBuf> = None;
    let mut mode = String::new();
    let mut run_id = String::new();
    let mut cli_output_dir: Option<String> = None;
    let mut data_dir: Option<String> = None;
    let mut data_origin: Option<ValueOrigin> = None;
    let mut cwd: Option<PathBuf> = None;
    let mut resume = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--repo-root" => {
                i += 1;
                repo_root = Some(PathBuf::from(args.get(i).ok_or("missing --repo-root")?));
            }
            "--mode" => {
                i += 1;
                mode = args.get(i).ok_or("missing --mode")?.clone();
            }
            "--run-id" => {
                i += 1;
                run_id = args.get(i).ok_or("missing --run-id")?.clone();
            }
            "--output-dir" => {
                i += 1;
                cli_output_dir = Some(args.get(i).ok_or("missing --output-dir")?.clone());
            }
            "--data-dir" => {
                i += 1;
                data_dir = Some(args.get(i).ok_or("missing --data-dir")?.clone());
            }
            "--data-origin" => {
                i += 1;
                data_origin = Some(parse_origin(args.get(i).ok_or("missing --data-origin")?)?);
            }
            "--cwd" => {
                i += 1;
                cwd = Some(PathBuf::from(args.get(i).ok_or("missing --cwd")?));
            }
            "--resume" => resume = true,
            other => return Err(format!("unknown resolve-output flag `{other}`")),
        }
        i += 1;
    }
    let root = repo_root.ok_or("resolve-output requires --repo-root")?;
    let data_pair = match (data_dir.as_deref(), data_origin) {
        (Some(d), Some(o)) => Some((d, o)),
        (Some(d), None) => Some((d, ValueOrigin::Env)),
        _ => None,
    };
    let resolved = resolve_output_dir(
        cli_output_dir.as_deref(),
        data_pair,
        &root,
        &mode,
        &run_id,
        resume,
        cwd.as_deref(),
    )?;
    let mut obj = BTreeMap::new();
    obj.insert("ok".to_string(), JsonValue::Bool(true));
    obj.insert(
        "origin".to_string(),
        JsonValue::Str(resolved.origin.to_string()),
    );
    obj.insert(
        "path".to_string(),
        JsonValue::Str(resolved.path.to_string_lossy().into_owned()),
    );
    Ok(JsonValue::Object(obj))
}

fn cmd_probe_static(args: &[String]) -> Result<JsonValue, String> {
    let mut repo_root = PathBuf::from(".");
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--repo-root" => {
                i += 1;
                repo_root = PathBuf::from(args.get(i).ok_or("missing --repo-root")?);
            }
            other => return Err(format!("unknown probe-static flag `{other}`")),
        }
        i += 1;
    }
    let git = probe_git_provenance(&repo_root);
    let power_plan = probe_power_plan();
    let host_tel = probe_host_telemetry_via_kit();
    let env_json = match resolve_env_for_bench(&EnvironmentCliOverrides::default()) {
        Ok(resolved) => {
            let redacted = format_redacted_environment_json(&resolved.redacted_view());
            parse_json(&redacted).unwrap_or(JsonValue::Null)
        }
        Err(_) => JsonValue::Null,
    };
    let mut obj = BTreeMap::new();
    obj.insert(
        "power_plan".to_string(),
        JsonValue::Str(power_plan.to_string()),
    );
    obj.insert("git".to_string(), git.to_json());
    obj.insert("host_telemetry".to_string(), host_tel);
    obj.insert("redacted_env".to_string(), env_json);
    Ok(JsonValue::Object(obj))
}

fn cmd_track_c_plan(args: &[String]) -> Result<JsonValue, String> {
    let mut spec_path = PathBuf::from("tools/bench/packs/track_c_base.json");
    let mut tier = "c1".to_string();
    let mut total_turns: Option<usize> = None;
    let mut checkpoints: Option<usize> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--spec" => {
                i += 1;
                spec_path = PathBuf::from(args.get(i).ok_or("missing --spec")?);
            }
            "--tier" => {
                i += 1;
                tier = args.get(i).ok_or("missing --tier")?.clone();
            }
            "--total-turns" => {
                i += 1;
                total_turns = Some(
                    args.get(i)
                        .ok_or("missing --total-turns")?
                        .parse::<usize>()
                        .map_err(|_| "invalid --total-turns")?,
                );
            }
            "--checkpoints" => {
                i += 1;
                checkpoints = Some(
                    args.get(i)
                        .ok_or("missing --checkpoints")?
                        .parse::<usize>()
                        .map_err(|_| "invalid --checkpoints")?,
                );
            }
            other => return Err(format!("unknown track-c-plan flag `{other}`")),
        }
        i += 1;
    }

    let spec = load_track_c_spec(Path::new(&spec_path))?;
    let (stages, events) = match tier.as_str() {
        "c1" => (TIER1_STAGES, build_tier1_schedule(&spec, total_turns)),
        "c2" => (
            TIER2_STAGES,
            build_tier2_schedule(&spec, total_turns, checkpoints)?,
        ),
        other => {
            return Err(format!(
                "unsupported track-c tier `{other}` (expected c1 or c2)"
            ));
        }
    };
    let mut obj = BTreeMap::new();
    obj.insert("tier".to_string(), JsonValue::Str(tier));
    obj.insert(
        "stages".to_string(),
        JsonValue::Array(
            stages
                .iter()
                .map(|&s| JsonValue::Str(s.to_string()))
                .collect(),
        ),
    );
    obj.insert(
        "total_events".to_string(),
        JsonValue::Int(events.len() as i64),
    );
    obj.insert(
        "events".to_string(),
        JsonValue::Array(events.iter().map(|e| e.to_json()).collect()),
    );
    Ok(JsonValue::Object(obj))
}

fn cmd_track_c_eval() -> Result<JsonValue, String> {
    let req = read_stdin_json()?;
    let op = req
        .get("op")
        .and_then(JsonValue::as_str)
        .ok_or("track-c-eval missing `op`")?;
    match op {
        "window" => {
            let entries = json_str_list(&req, "history")?;
            let max_bytes = match req.get("max_bytes") {
                None | Some(JsonValue::Null) => MAX_WINDOW_UTF8_BYTES,
                Some(v) => v
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or("`max_bytes` must be a non-negative integer")?,
            };
            let out = build_stage1b_sliding_window(&entries, max_bytes);
            let mut obj = BTreeMap::new();
            obj.insert("byte_len".to_string(), JsonValue::Int(out.len() as i64));
            obj.insert("window".to_string(), JsonValue::Str(out));
            Ok(JsonValue::Object(obj))
        }
        "grade" => {
            let text = req.get("text").and_then(JsonValue::as_str).unwrap_or("");
            let req_any = if req
                .get("required_any_terms")
                .is_some_and(|v| v.as_array().is_some())
            {
                Some(json_str_list(&req, "required_any_terms")?)
            } else {
                None
            };
            let req_groups: Option<Vec<Vec<String>>> = match req.get("required_term_groups") {
                None | Some(JsonValue::Null) => None,
                Some(raw_groups) => {
                    let arr = raw_groups
                        .as_array()
                        .ok_or("`required_term_groups` must be an array of string arrays")?;
                    let mut groups = Vec::with_capacity(arr.len());
                    for g in arr {
                        let items = g
                            .as_array()
                            .ok_or("`required_term_groups` entries must be arrays")?;
                        let mut grp = Vec::with_capacity(items.len());
                        for item in items {
                            grp.push(
                                item.as_str()
                                    .ok_or("`required_term_groups` elements must be strings")?
                                    .to_string(),
                            );
                        }
                        groups.push(grp);
                    }
                    Some(groups)
                }
            };
            let forb = json_str_list(&req, "forbidden_terms")?;
            let error = req.get("error").and_then(JsonValue::as_str);
            let error_kind = req.get("error_kind").and_then(JsonValue::as_str);
            let server_truncated = req
                .get("server_truncated")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let grade = grade_track_c_probe(
                text,
                req_any.as_deref(),
                &forb,
                req_groups.as_deref(),
                error,
                error_kind,
                server_truncated,
            )?;
            Ok(grade.to_json())
        }
        "aggregate" => {
            let records = req
                .get("probe_records")
                .and_then(JsonValue::as_array)
                .ok_or("missing `probe_records`")?;
            let replay = req
                .get("verify_replay")
                .filter(|v| !matches!(v, JsonValue::Null));
            aggregate_track_c_probes(records, replay)
        }
        other => Err(format!("unsupported track-c-eval op `{other}`")),
    }
}

fn run(argv: &[String]) -> Result<(), String> {
    let Some(first) = argv.first().map(String::as_str) else {
        print_help();
        return Ok(());
    };
    if matches!(first, "-h" | "--help") {
        print_help();
        return Ok(());
    }
    let rest = &argv[1..];
    let out = match first {
        "run" => {
            if has_run_help_flag(rest) {
                print_run_help();
                return Ok(());
            }
            let cfg = parse_run_args(rest)?;
            let telemetry = NativeHostTelemetry::new();
            run_live_bench(&cfg, &telemetry)?
        }
        "validate-packs" => {
            if has_help_flag(rest, &["--manifest", "--track-c", "--topics", "--langs"]) {
                println!(
                    "Usage: liminika-bench validate-packs [--manifest <PATH>] \
                     [--track-c <PATH> | --no-track-c] [--topics <CSV>] [--langs <CSV>]"
                );
                return Ok(());
            }
            cmd_validate_packs(rest)?
        }
        "score-case" => {
            if check_stdin_subcommand_args("score-case", rest)? {
                return Ok(());
            }
            cmd_score_case()?
        }
        "stats-eval" => {
            if check_stdin_subcommand_args("stats-eval", rest)? {
                return Ok(());
            }
            cmd_stats_eval()?
        }
        "audit-json" => {
            if has_help_flag(
                rest,
                &["--extra-token", "--extract-basename", "--check-license"],
            ) {
                println!(
                    "Usage: liminika-bench audit-json [PATH|-] [--extra-token <TOK>] \
                     [--no-host-env] [--sanitize-props] [--powercfg-ascii-stdin] \
                     [--extract-basename <PATH>] [--check-license <SPDX>]"
                );
                return Ok(());
            }
            cmd_audit_json(rest)?
        }
        "resolve-output" => {
            if has_help_flag(
                rest,
                &[
                    "--repo-root",
                    "--mode",
                    "--run-id",
                    "--output-dir",
                    "--data-dir",
                    "--data-origin",
                    "--cwd",
                ],
            ) {
                println!(
                    "Usage: liminika-bench resolve-output --repo-root <PATH> \
                     --mode <dev|eval|diag> --run-id <ID> [--output-dir <PATH>] \
                     [--data-dir <PATH>] [--data-origin <ORIGIN>] [--cwd <PATH>] [--resume]"
                );
                return Ok(());
            }
            cmd_resolve_output(rest)?
        }
        "probe-static" => {
            if has_help_flag(rest, &["--repo-root"]) {
                println!("Usage: liminika-bench probe-static [--repo-root <PATH>]");
                return Ok(());
            }
            cmd_probe_static(rest)?
        }
        "track-c-plan" => {
            if has_help_flag(
                rest,
                &["--spec", "--tier", "--total-turns", "--checkpoints"],
            ) {
                println!(
                    "Usage: liminika-bench track-c-plan [--spec <PATH>] [--tier <c1|c2>] \
                     [--total-turns <N>] [--checkpoints <N>]"
                );
                return Ok(());
            }
            cmd_track_c_plan(rest)?
        }
        "track-c-eval" => {
            if check_stdin_subcommand_args("track-c-eval", rest)? {
                return Ok(());
            }
            cmd_track_c_eval()?
        }
        other => return Err(format!("unknown subcommand `{other}` (use `--help`)")),
    };
    println!("{}", out.to_compact_json());
    Ok(())
}

fn main() -> ExitCode {
    let argv: Vec<String> = env::args().skip(1).collect();
    match run(&argv) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
