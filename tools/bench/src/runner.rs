// name: tools/bench/src/runner.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Unified live benchmark orchestrator (`diag`, `a`/`b`/`ab`, `c1`, `c2`, `all`) driving
//! `liminika-kit` directly in-process with zero IPC, zero external dependencies, 3-tier output
//! directory guards, and fail-closed PII-zero artifact writing.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use liminika_kit::{
    HostTelemetryPort, ShadowAblationStage, ValueOrigin, format_redacted_environment_json,
};

use crate::json::{JsonValue, parse_json};
use crate::live_ab::{
    AbRunParams, TRACK_A_BASE_STAGES, TRACK_B_BASE_STAGES, build_render_compatible_table,
    collect_ab_failure_diagnostics, run_track_a_for_model, run_track_b_for_model, run_warmup,
    summarize_ab_results,
};
use crate::live_diag::{run_inv09_kl_diag, run_lacuna_unobserved_diag};
use crate::live_track_c::{TrackCStageParams, run_track_c_stage, write_bytes_atomic};
use crate::output_dir::resolve_output_dir;
use crate::packs::load_pack_suite;
use crate::provenance::{
    audit_pii_free, extract_safe_basename, find_host_path_violation, probe_git_provenance,
    probe_power_plan, resolve_env_for_bench,
};
use crate::runner_config::{
    BENCH_SCHEMA_VERSION, ModelRunTarget, default_inference_bin_rel, extract_props_n_ctx,
    find_repo_root, host_sample_to_json, load_managed_targets, parse_csv_filter,
    plan_server_phases, resolve_path_relative_to_repo, utc_now_iso, utc_run_id,
};
pub use crate::runner_config::{LiveRunConfig, parse_run_args, validate_run_config};
use crate::session::{
    DirectBenchSession, DirectSessionConfig, compute_timeout_contract, run_sandbox_self_check,
    sample_live_host_axis,
};
use crate::sidecar::{LoopbackEndpoint, ManagedSidecarConfig, SidecarHandle, probe_engine_version};
use crate::stats::round_digits;
use crate::track_c::{
    TIER1_STAGES, TIER2_STAGES, build_tier1_schedule, build_tier2_schedule, load_track_c_spec,
};

fn audit_and_write_json(
    path: &Path,
    payload: &JsonValue,
    extra_pii_tokens: &[String],
    label: &str,
) -> Result<(), String> {
    let hits = audit_pii_free(payload, extra_pii_tokens);
    if !hits.is_empty() {
        return Err(format!("PII audit failed on {label}: {}", hits[0]));
    }
    let text = format!("{}\n", payload.to_pretty_json());
    write_bytes_atomic(path, text.as_bytes())
}

fn audit_and_write_ndjson(
    path: &Path,
    records: &[JsonValue],
    extra_pii_tokens: &[String],
    label: &str,
) -> Result<(), String> {
    let mut out = String::new();
    for rec in records {
        let hits = audit_pii_free(rec, extra_pii_tokens);
        if !hits.is_empty() {
            return Err(format!("PII audit failed on {label}: {}", hits[0]));
        }
        out.push_str(&rec.to_compact_json());
        out.push('\n');
    }
    write_bytes_atomic(path, out.as_bytes())
}

/// Executes the full live benchmark or diagnostic pipeline directly in-process via `liminika-kit`.
///
/// # Errors
/// Fails closed on invalid CLI combinations, dirty `eval` git state, non-loopback endpoints,
/// missing models/binaries, overwrite/symlink violations, or PII audit violations.
pub fn run_live_bench(
    cfg: &LiveRunConfig,
    telemetry_port: &dyn HostTelemetryPort,
) -> Result<JsonValue, String> {
    let eval_tier = validate_run_config(cfg)?;
    let repo_root = find_repo_root(cfg.repo_root_override.as_deref())?;
    let git_info = probe_git_provenance(&repo_root);
    if cfg.mode == "eval" && git_info.git_dirty {
        return Err("eval mode requires a clean git working tree".to_string());
    }

    let resolved_env = resolve_env_for_bench(&cfg.env_overrides)
        .map_err(|e| format!("environment resolution failed: {e:?}"))?;
    let redacted_env_view = parse_json(&format_redacted_environment_json(
        &resolved_env.redacted_view(),
    ))?;

    let selected_models = parse_csv_filter(cfg.models.as_deref(), "--models")?;
    let selected_topics = parse_csv_filter(cfg.topics.as_deref(), "--topics")?;
    let selected_langs = parse_csv_filter(cfg.langs.as_deref(), "--langs")?;

    let external_endpoint = match cfg.endpoint.as_deref() {
        Some(raw) => Some(LoopbackEndpoint::parse(raw)?),
        None => None,
    };

    let (inference_bin_opt, engine_provenance, models) = if external_endpoint.is_some() {
        let aliases: Vec<String> = match selected_models {
            Some(set) => set.into_iter().collect(),
            None => vec!["external_local".to_string()],
        };
        let targets = aliases
            .into_iter()
            .map(|alias| {
                let mut prov = BTreeMap::new();
                prov.insert("model_id".to_string(), JsonValue::Str(alias.clone()));
                prov.insert(
                    "source".to_string(),
                    JsonValue::Str("external_loopback".to_string()),
                );
                ModelRunTarget {
                    model_id: alias,
                    model_file: None,
                    provenance: JsonValue::Object(prov),
                }
            })
            .collect();
        let mut eng = BTreeMap::new();
        eng.insert(
            "mode".to_string(),
            JsonValue::Str("external_loopback".to_string()),
        );
        eng.insert(
            "execution_bridge".to_string(),
            JsonValue::Str("in_process_liminika_kit".to_string()),
        );
        (None, JsonValue::Object(eng), targets)
    } else {
        let models_origin = resolved_env.inference.models_dir.origin;
        let models_exists = resolved_env.inference.models_dir.exists;
        let explicit_model = resolved_env
            .inference
            .model_path
            .as_ref()
            .map(|s| PathBuf::from(&s.path));
        let eff_models_dir =
            if models_origin == ValueOrigin::OsDefault && models_exists == Some(false) {
                Some(repo_root.join("apps").join("liminika").join("models"))
            } else if models_exists == Some(true)
                || (explicit_model.is_some()
                    && models_exists == Some(false)
                    && matches!(
                        models_origin,
                        ValueOrigin::DerivedFromHome | ValueOrigin::OsDefault
                    ))
            {
                Some(PathBuf::from(&resolved_env.inference.models_dir.path))
            } else {
                return Err("models_dir not found under configured LMNK_* origin".to_string());
            };

        let home_configured = resolved_env.base.home_dir.is_some();
        let eff_inf_bin = if let Some(ref slot) = resolved_env.inference.inference_bin {
            PathBuf::from(&slot.path)
        } else if !home_configured {
            repo_root.join(default_inference_bin_rel())
        } else {
            return Err(
                "inference_bin unset under isolated LMNK_HOME (set --inference-bin or LMNK_INFERENCE_BIN)"
                    .to_string(),
            );
        };
        let inf_name = extract_safe_basename(&eff_inf_bin.to_string_lossy())
            .unwrap_or_else(|| "<inference_bin>".to_string());
        if !eff_inf_bin.is_file() {
            return Err(format!("inference server binary missing: {inf_name}"));
        }

        let acq_path = resolve_path_relative_to_repo(&repo_root, &cfg.acquisition_manifest);
        let (eng_meta, targets) = load_managed_targets(
            &acq_path,
            eff_models_dir.as_deref(),
            explicit_model.as_deref(),
            selected_models.as_ref(),
        )?;
        let mut eng = BTreeMap::new();
        for k in ["repo", "release_tag", "license"] {
            eng.insert(
                k.to_string(),
                eng_meta.get(k).cloned().unwrap_or(JsonValue::Null),
            );
        }
        eng.insert(
            "version_output_live".to_string(),
            JsonValue::Str(probe_engine_version(&eff_inf_bin)),
        );
        eng.insert(
            "execution_bridge".to_string(),
            JsonValue::Str("in_process_liminika_kit".to_string()),
        );
        if let Some(arr) = eng_meta
            .get("extracted_binaries")
            .and_then(JsonValue::as_array)
        {
            let mut safe_bins = Vec::new();
            for item in arr {
                let raw_p = item.get("path").and_then(JsonValue::as_str).unwrap_or("");
                let safe_p = if find_host_path_violation(raw_p).is_none()
                    && !raw_p.starts_with('/')
                    && !raw_p.starts_with('\\')
                {
                    raw_p.replace('\\', "/")
                } else {
                    extract_safe_basename(raw_p).unwrap_or_else(|| "<binary>".to_string())
                };
                let mut bm = BTreeMap::new();
                bm.insert("path".to_string(), JsonValue::Str(safe_p));
                bm.insert(
                    "size_bytes".to_string(),
                    item.get("size_bytes").cloned().unwrap_or(JsonValue::Null),
                );
                bm.insert(
                    "sha256".to_string(),
                    item.get("sha256").cloned().unwrap_or(JsonValue::Null),
                );
                safe_bins.push(JsonValue::Object(bm));
            }
            eng.insert(
                "extracted_binaries".to_string(),
                JsonValue::Array(safe_bins),
            );
        }
        (Some(eff_inf_bin), JsonValue::Object(eng), targets)
    };

    let need_a = cfg.mode != "diag" && matches!(cfg.track.as_str(), "a" | "ab" | "all");
    let need_b = cfg.mode != "diag" && matches!(cfg.track.as_str(), "b" | "ab" | "all");
    let need_c1 = cfg.mode != "diag" && matches!(cfg.track.as_str(), "c1" | "all");
    let need_c2 = cfg.mode != "diag" && matches!(cfg.track.as_str(), "c2" | "all");

    let pack_path = resolve_path_relative_to_repo(&repo_root, &cfg.pack_manifest);
    let tc_path = resolve_path_relative_to_repo(&repo_root, &cfg.track_c_manifest);
    let suite = if need_a || need_b {
        Some(load_pack_suite(
            &pack_path,
            selected_topics.as_ref(),
            selected_langs.as_ref(),
        )?)
    } else {
        None
    };
    let tc_spec = if need_c1 || need_c2 {
        Some(load_track_c_spec(&tc_path)?)
    } else {
        None
    };
    let (server_phases, mut effective_ctx_by_track) = plan_server_phases(
        &cfg.mode,
        &cfg.track,
        cfg.ctx_size,
        tc_spec.as_ref(),
        external_endpoint.is_some(),
    );

    let run_id = cfg.run_id.clone().unwrap_or_else(|| utc_run_id(&cfg.mode));
    let data_slot = (
        resolved_env.base.data_dir.path.as_str(),
        resolved_env.base.data_dir.origin,
    );
    let resolved_out = resolve_output_dir(
        cfg.output_dir.as_deref(),
        Some(data_slot),
        &repo_root,
        &cfg.mode,
        &run_id,
        cfg.resume,
        None,
    )?;

    let (idle_sample, _) = sample_live_host_axis(telemetry_port);
    let mut host_env = BTreeMap::new();
    host_env.insert(
        "os".to_string(),
        JsonValue::Str(env::consts::OS.to_string()),
    );
    host_env.insert(
        "arch".to_string(),
        JsonValue::Str(env::consts::ARCH.to_string()),
    );
    host_env.insert(
        "power_plan".to_string(),
        JsonValue::Str(probe_power_plan().to_string()),
    );
    host_env.insert(
        "resources_idle".to_string(),
        host_sample_to_json(&idle_sample),
    );
    let host_env_json = JsonValue::Object(host_env);

    let pack_provenance = suite.as_ref().map(|s| {
        let mut pm = BTreeMap::new();
        pm.insert("suite_id".to_string(), JsonValue::Str(s.suite_id.clone()));
        let rel_label = pack_path
            .strip_prefix(&repo_root)
            .ok()
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .or_else(|| extract_safe_basename(&pack_path.to_string_lossy()))
            .unwrap_or_else(|| "manifest.json".to_string());
        pm.insert("manifest_path".to_string(), JsonValue::Str(rel_label));
        pm.insert(
            "manifest_sha256".to_string(),
            JsonValue::Str(s.manifest_sha256.clone()),
        );
        let digests = s
            .pack_digests
            .iter()
            .map(|(k, v)| (k.clone(), JsonValue::Str(v.clone())))
            .collect();
        let bytes = s
            .pack_bytes
            .iter()
            .map(|(k, v)| (k.clone(), JsonValue::Int(*v as i64)))
            .collect();
        pm.insert("pack_digests".to_string(), JsonValue::Object(digests));
        pm.insert("pack_bytes".to_string(), JsonValue::Object(bytes));
        JsonValue::Object(pm)
    });

    let mut preflight_obj = BTreeMap::new();
    preflight_obj.insert("run_id".to_string(), JsonValue::Str(run_id.clone()));
    preflight_obj.insert(
        "git_branch".to_string(),
        JsonValue::Str(git_info.git_branch.clone()),
    );
    preflight_obj.insert("host_environment".to_string(), host_env_json.clone());
    preflight_obj.insert(
        "environment_resolution".to_string(),
        redacted_env_view.clone(),
    );
    preflight_obj.insert("engine_provenance".to_string(), engine_provenance.clone());
    preflight_obj.insert(
        "pack_provenance".to_string(),
        pack_provenance.clone().unwrap_or(JsonValue::Null),
    );
    let preflight_hits = audit_pii_free(&JsonValue::Object(preflight_obj), &cfg.extra_pii_tokens);
    if !preflight_hits.is_empty() {
        return Err(format!(
            "Preflight PII audit failed before workload launch: {}",
            preflight_hits[0]
        ));
    }

    fs::create_dir_all(&resolved_out.path)
        .map_err(|e| format!("failed creating output run directory: {e}"))?;

    let (turn_deadline_ms, read_timeout_ms) = compute_timeout_contract(cfg.turn_timeout_sec)?;
    let mut track_a_stages: Vec<String> = TRACK_A_BASE_STAGES
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let mut track_b_stages: Vec<String> = TRACK_B_BASE_STAGES
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    if cfg.enable_arbiter_stage {
        track_a_stages.push("2_arb".to_string());
        track_b_stages.push("2_arb".to_string());
    }

    let started_utc = utc_now_iso();
    let wall_start = Instant::now();
    let mut summary_models: BTreeMap<String, JsonValue> = BTreeMap::new();
    let mut diagnostics_by_model: BTreeMap<String, JsonValue> = BTreeMap::new();
    let mut all_ndjson: Vec<JsonValue> = Vec::new();
    let mut observed_external_ctx: Option<Option<u32>> = None;

    for model_target in &models {
        let model_id = &model_target.model_id;
        let (sample_before, _) = sample_live_host_axis(telemetry_port);
        let model_wall_start = Instant::now();
        let mut model_ndjson: Vec<JsonValue> = Vec::new();
        let mut model_metrics: BTreeMap<String, JsonValue> = BTreeMap::new();
        let mut phase_records: Vec<JsonValue> = Vec::new();
        let mut first_flags: Vec<String> = Vec::new();
        let mut first_props = JsonValue::Object(BTreeMap::new());
        let mut first_warmup = JsonValue::Object(BTreeMap::new());
        let mut first_sample_after = sample_before;
        let mut diag_payload: Option<JsonValue> = None;

        for (phase_idx, phase) in server_phases.iter().enumerate() {
            let (mut sidecar, effective_phase_ctx) = if let Some(ref ep) = external_endpoint {
                let sc = SidecarHandle::connect_external(ep.clone(), read_timeout_ms)?;
                let observed_ctx = extract_props_n_ctx(sc.sanitized_props());
                if let (Some(explicit_ctx), Some(obs_ctx)) = (cfg.ctx_size, observed_ctx)
                    && explicit_ctx != obs_ctx
                {
                    return Err(format!(
                        "external endpoint /props n_ctx ({obs_ctx}) mismatches explicit --ctx-size ({explicit_ctx})"
                    ));
                }
                let eff_ctx = observed_ctx.or(cfg.ctx_size);
                if let Some(prev_ctx) = observed_external_ctx
                    && prev_ctx != eff_ctx
                {
                    return Err(format!(
                        "external endpoint /props n_ctx changed across models ({prev_ctx:?} -> {eff_ctx:?})"
                    ));
                }
                observed_external_ctx = Some(eff_ctx);
                for tk in &phase.tracks {
                    effective_ctx_by_track.insert(tk.clone(), eff_ctx);
                }
                (sc, eff_ctx)
            } else {
                let inf_bin = inference_bin_opt
                    .as_ref()
                    .ok_or_else(|| "missing managed inference binary".to_string())?;
                let mfile = model_target
                    .model_file
                    .as_ref()
                    .ok_or_else(|| "missing managed model file".to_string())?;
                let managed_ctx = phase
                    .ctx_size
                    .ok_or_else(|| "missing managed phase ctx_size".to_string())?;
                let suffix = if server_phases.len() == 1 {
                    String::new()
                } else {
                    format!("_{}", phase.label.replace('+', "_"))
                };
                let sc = SidecarHandle::start_managed(ManagedSidecarConfig {
                    inference_bin: inf_bin.clone(),
                    model_path: mfile.clone(),
                    model_alias: model_id.clone(),
                    log_path: resolved_out
                        .path
                        .join(format!("{model_id}{suffix}_llama_server.log")),
                    ctx_size: managed_ctx,
                    n_gpu_layers: cfg.gpu_layers,
                    parallel: 1,
                    startup_timeout_ms: 120_000,
                    custom_args: None,
                })?;
                (sc, Some(managed_ctx))
            };

            let (sample_after, warm_axis) = sample_live_host_axis(telemetry_port);
            let (self_ok, _) = run_sandbox_self_check()?;
            if !self_ok {
                return Err("in-process sandbox self_check failed".to_string());
            }

            let session_cfg = DirectSessionConfig {
                endpoint: sidecar.endpoint().clone(),
                ablation_stage: ShadowAblationStage::FramePartition,
                attach_runtime: true,
                evaluation_tier: eval_tier,
                enable_arbiter: cfg.enable_arbiter_stage
                    && cfg.mode != "diag"
                    && (phase.run_a || phase.run_b),
                connect_timeout_ms: 5_000,
                read_timeout_ms,
                turn_deadline_ms,
            };
            let mut session = DirectBenchSession::open(&session_cfg)?;
            let warmup_info = run_warmup(
                &mut session,
                model_id,
                warm_axis,
                cfg.seed,
                cfg.temperature_milli,
            )?;

            if phase_idx == 0 {
                first_flags = sidecar.normalized_launch_flags().to_vec();
                first_props = sidecar.sanitized_props().clone();
                first_warmup = warmup_info.clone();
                first_sample_after = sample_after;
            }
            let mut p_rec = BTreeMap::new();
            p_rec.insert("phase".to_string(), JsonValue::Str(phase.label.clone()));
            p_rec.insert(
                "ctx_size".to_string(),
                effective_phase_ctx.map_or(JsonValue::Null, |v| JsonValue::Int(i64::from(v))),
            );
            p_rec.insert(
                "server_launch_flags".to_string(),
                JsonValue::Array(
                    sidecar
                        .normalized_launch_flags()
                        .iter()
                        .cloned()
                        .map(JsonValue::Str)
                        .collect(),
                ),
            );
            p_rec.insert("warmup".to_string(), warmup_info);
            phase_records.push(JsonValue::Object(p_rec));

            if cfg.mode == "diag" {
                let lacuna_diag = run_lacuna_unobserved_diag(
                    &mut session,
                    model_id,
                    warm_axis.as_ref(),
                    cfg.seed,
                    32,
                )?;
                let inv09_diag = run_inv09_kl_diag(
                    &mut session,
                    sidecar.endpoint(),
                    model_id,
                    cfg.seed,
                    10,
                    32,
                    Duration::from_millis(read_timeout_ms),
                )?;
                let all_passed = lacuna_diag.get("passed").and_then(JsonValue::as_bool)
                    == Some(true)
                    && inv09_diag.get("passed").and_then(JsonValue::as_bool) == Some(true);
                let mut d_obj = BTreeMap::new();
                d_obj.insert("lacuna_unobserved".to_string(), lacuna_diag);
                d_obj.insert("inv09_kl".to_string(), inv09_diag);
                d_obj.insert("all_passed".to_string(), JsonValue::Bool(all_passed));
                diag_payload = Some(JsonValue::Object(d_obj));
                continue;
            }

            if (phase.run_a || phase.run_b)
                && let Some(ref pack_suite) = suite
            {
                let ab_params = AbRunParams {
                    model_alias: model_id.clone(),
                    evaluation_tier: cfg.evaluation_tier.clone(),
                    max_tokens: cfg.max_tokens,
                    seed: cfg.seed,
                    temperature_milli: cfg.temperature_milli,
                    arbiter_top_logprobs: cfg.arbiter_top_logprobs,
                };
                let track_a_res = if phase.run_a {
                    Some(run_track_a_for_model(
                        &mut session,
                        pack_suite,
                        &track_a_stages,
                        &ab_params,
                        telemetry_port,
                        &mut model_ndjson,
                    )?)
                } else {
                    None
                };
                let track_b_res = if phase.run_b {
                    Some(run_track_b_for_model(
                        &mut session,
                        pack_suite,
                        &track_b_stages,
                        &ab_params,
                        telemetry_port,
                        &mut model_ndjson,
                    )?)
                } else {
                    None
                };

                let mut raw_turns = BTreeMap::new();
                raw_turns.insert("model_id".to_string(), JsonValue::Str(model_id.clone()));
                raw_turns.insert(
                    "evaluation_tier".to_string(),
                    JsonValue::Str(cfg.evaluation_tier.clone()),
                );
                if let Some(ref ta) = track_a_res {
                    raw_turns.insert("track_a".to_string(), JsonValue::Array(ta.clone()));
                }
                if let Some(ref tb) = track_b_res {
                    let tb_json = tb
                        .iter()
                        .map(|(k, v)| (k.clone(), JsonValue::Array(v.clone())))
                        .collect();
                    raw_turns.insert("track_b".to_string(), JsonValue::Object(tb_json));
                }
                audit_and_write_json(
                    &resolved_out.path.join(format!("{model_id}_raw_turns.json")),
                    &JsonValue::Object(raw_turns),
                    &cfg.extra_pii_tokens,
                    "raw_turns.json",
                )?;

                let ab_metrics = summarize_ab_results(
                    track_a_res.as_deref(),
                    track_b_res.as_ref(),
                    &track_a_stages,
                )?;
                model_metrics.extend(ab_metrics);
                diagnostics_by_model.insert(
                    model_id.clone(),
                    collect_ab_failure_diagnostics(
                        model_id,
                        track_a_res.as_deref(),
                        track_b_res.as_ref(),
                    ),
                );
            }

            if (phase.run_c1 || phase.run_c2)
                && let Some(ref spec) = tc_spec
            {
                let mut recover = |sess: &mut DirectBenchSession| -> Result<(), String> {
                    sidecar.restart_once()?;
                    let mut next_cfg = session_cfg.clone();
                    next_cfg.endpoint = sidecar.endpoint().clone();
                    *sess = DirectBenchSession::open(&next_cfg)?;
                    sess.reset_and_erase_slot0()
                };
                if phase.run_c1 {
                    let sched = build_tier1_schedule(spec, None);
                    let mut c1_map = BTreeMap::new();
                    for &stg in TIER1_STAGES {
                        let c_params = TrackCStageParams {
                            tier_name: "tier1_100t".to_string(),
                            stage: stg.to_string(),
                            system_prompt: spec.system_prompt.clone(),
                            model_alias: model_id.clone(),
                            max_tokens: spec.tier1_max_tokens as u32,
                            seed: cfg.seed,
                            temperature_milli: cfg.temperature_milli,
                            evaluation_tier: cfg.evaluation_tier.clone(),
                            ctx_size: effective_phase_ctx,
                            resume: cfg.resume,
                            flush_every_turns: 8,
                            enforce_pii_audit: true,
                            extra_pii_tokens: cfg.extra_pii_tokens.clone(),
                        };
                        let res = run_track_c_stage(
                            &mut session,
                            &sched,
                            &resolved_out
                                .path
                                .join(format!("track_c_t1_{model_id}_{stg}.ndjson")),
                            &c_params,
                            telemetry_port,
                            Some(&mut recover),
                        )?;
                        c1_map.insert(
                            stg.to_string(),
                            res.get("summary").cloned().unwrap_or(JsonValue::Null),
                        );
                    }
                    model_metrics.insert("track_c_tier1".to_string(), JsonValue::Object(c1_map));
                }
                if phase.run_c2 {
                    let sched = build_tier2_schedule(spec, None, None)?;
                    let mut c2_map = BTreeMap::new();
                    for &stg in TIER2_STAGES {
                        let c_params = TrackCStageParams {
                            tier_name: "tier2_replay".to_string(),
                            stage: stg.to_string(),
                            system_prompt: spec.system_prompt.clone(),
                            model_alias: model_id.clone(),
                            max_tokens: spec.tier2_max_tokens as u32,
                            seed: cfg.seed,
                            temperature_milli: cfg.temperature_milli,
                            evaluation_tier: cfg.evaluation_tier.clone(),
                            ctx_size: effective_phase_ctx,
                            resume: cfg.resume,
                            flush_every_turns: spec.tier2_flush_every_turns,
                            enforce_pii_audit: true,
                            extra_pii_tokens: cfg.extra_pii_tokens.clone(),
                        };
                        let res = run_track_c_stage(
                            &mut session,
                            &sched,
                            &resolved_out
                                .path
                                .join(format!("track_c_t2_{model_id}_{stg}.ndjson")),
                            &c_params,
                            telemetry_port,
                            Some(&mut recover),
                        )?;
                        c2_map.insert(
                            stg.to_string(),
                            res.get("summary").cloned().unwrap_or(JsonValue::Null),
                        );
                    }
                    model_metrics.insert("track_c_tier2".to_string(), JsonValue::Object(c2_map));
                }
            }
        }

        if !model_ndjson.is_empty() {
            audit_and_write_ndjson(
                &resolved_out
                    .path
                    .join(format!("{model_id}_telemetry.ndjson")),
                &model_ndjson,
                &cfg.extra_pii_tokens,
                "model_telemetry.ndjson",
            )?;
            all_ndjson.extend(model_ndjson);
        }
        let (sample_after_unload, _) = sample_live_host_axis(telemetry_port);

        let mut ms = BTreeMap::new();
        ms.insert(
            "model_provenance".to_string(),
            model_target.provenance.clone(),
        );
        ms.insert(
            "server_launch_flags".to_string(),
            JsonValue::Array(first_flags.into_iter().map(JsonValue::Str).collect()),
        );
        ms.insert("server_phases".to_string(), JsonValue::Array(phase_records));
        ms.insert("server_props".to_string(), first_props);
        ms.insert("self_check_ok".to_string(), JsonValue::Bool(true));
        ms.insert("warmup".to_string(), first_warmup);
        ms.insert(
            "wall_time_sec".to_string(),
            JsonValue::Float(round_digits(model_wall_start.elapsed().as_secs_f64(), 3)),
        );
        if cfg.mode == "diag" {
            ms.insert(
                "diagnostics".to_string(),
                diag_payload.unwrap_or(JsonValue::Null),
            );
        } else {
            ms.insert(
                "resources_before_load".to_string(),
                host_sample_to_json(&sample_before),
            );
            ms.insert(
                "resources_after_load".to_string(),
                host_sample_to_json(&first_sample_after),
            );
            ms.insert(
                "resources_after_unload".to_string(),
                host_sample_to_json(&sample_after_unload),
            );
            ms.insert("metrics".to_string(), JsonValue::Object(model_metrics));
        }
        summary_models.insert(model_id.clone(), JsonValue::Object(ms));
    }

    let all_ctx_known =
        !effective_ctx_by_track.is_empty() && effective_ctx_by_track.values().all(Option::is_some);
    let unique_ctx: BTreeSet<u32> = effective_ctx_by_track.values().filter_map(|&v| v).collect();
    let ctx_scalar = if all_ctx_known && unique_ctx.len() == 1 {
        unique_ctx
            .iter()
            .next()
            .map(|&v| JsonValue::Int(i64::from(v)))
    } else {
        None
    };
    let ctx_map_json: BTreeMap<String, JsonValue> = effective_ctx_by_track
        .iter()
        .map(|(k, &v)| {
            (
                k.clone(),
                v.map_or(JsonValue::Null, |c| JsonValue::Int(i64::from(c))),
            )
        })
        .collect();
    let mut effective_max_tokens_by_track: BTreeMap<String, u32> = BTreeMap::new();
    for tk in effective_ctx_by_track.keys() {
        let mt = match tk.as_str() {
            "diag" => 32u32,
            "c1" => tc_spec
                .as_ref()
                .map_or(cfg.max_tokens, |s| s.tier1_max_tokens as u32),
            "c2" => tc_spec
                .as_ref()
                .map_or(cfg.max_tokens, |s| s.tier2_max_tokens as u32),
            _ => cfg.max_tokens,
        };
        effective_max_tokens_by_track.insert(tk.clone(), mt);
    }
    let unique_mt: BTreeSet<u32> = effective_max_tokens_by_track.values().copied().collect();
    let max_tokens_scalar = if unique_mt.len() == 1 {
        unique_mt
            .iter()
            .next()
            .map(|&v| JsonValue::Int(i64::from(v)))
    } else {
        None
    };
    let mt_map_json: BTreeMap<String, JsonValue> = effective_max_tokens_by_track
        .iter()
        .map(|(k, &v)| (k.clone(), JsonValue::Int(i64::from(v))))
        .collect();
    let dialect_label = if cfg.mode == "diag" {
        "openai_chat+native_completion"
    } else {
        "openai_chat"
    };
    let mut dec_cfg = BTreeMap::new();
    dec_cfg.insert(
        "dialect".to_string(),
        JsonValue::Str(dialect_label.to_string()),
    );
    dec_cfg.insert(
        "temperature_milli".to_string(),
        JsonValue::Int(i64::from(cfg.temperature_milli)),
    );
    dec_cfg.insert("seed".to_string(), JsonValue::Int(i64::from(cfg.seed)));
    dec_cfg.insert(
        "max_tokens".to_string(),
        max_tokens_scalar.unwrap_or(JsonValue::Null),
    );
    dec_cfg.insert(
        "effective_max_tokens_by_track".to_string(),
        JsonValue::Object(mt_map_json),
    );
    dec_cfg.insert(
        "ctx_size".to_string(),
        ctx_scalar.unwrap_or(JsonValue::Null),
    );
    dec_cfg.insert(
        "effective_ctx_by_track".to_string(),
        JsonValue::Object(ctx_map_json),
    );
    dec_cfg.insert(
        "n_gpu_layers".to_string(),
        if external_endpoint.is_some() {
            JsonValue::Null
        } else {
            JsonValue::Int(i64::from(cfg.gpu_layers))
        },
    );
    dec_cfg.insert(
        "enable_arbiter_stage".to_string(),
        JsonValue::Bool(cfg.enable_arbiter_stage),
    );
    dec_cfg.insert(
        "arbiter_top_logprobs".to_string(),
        JsonValue::Int(i64::from(cfg.arbiter_top_logprobs)),
    );
    dec_cfg.insert(
        "track_a_stages".to_string(),
        JsonValue::Array(track_a_stages.iter().cloned().map(JsonValue::Str).collect()),
    );
    dec_cfg.insert(
        "track_b_stages".to_string(),
        JsonValue::Array(track_b_stages.iter().cloned().map(JsonValue::Str).collect()),
    );

    let (columns, rows) = build_render_compatible_table(&summary_models, &track_a_stages);
    let total_wall = round_digits(wall_start.elapsed().as_secs_f64(), 3);
    let mut summary = BTreeMap::new();
    summary.insert(
        "schema_version".to_string(),
        JsonValue::Int(BENCH_SCHEMA_VERSION),
    );
    summary.insert("id".to_string(), JsonValue::Str(format!("bench_{run_id}")));
    summary.insert(
        "title".to_string(),
        JsonValue::Str("Shadow Evaluation Benchmark".to_string()),
    );
    summary.insert("run_id".to_string(), JsonValue::Str(run_id.clone()));
    summary.insert("mode".to_string(), JsonValue::Str(cfg.mode.clone()));
    summary.insert("track".to_string(), JsonValue::Str(cfg.track.clone()));
    summary.insert(
        "evaluation_tier".to_string(),
        JsonValue::Str(cfg.evaluation_tier.clone()),
    );
    summary.insert(
        "output_root_origin".to_string(),
        JsonValue::Str(resolved_out.origin.to_string()),
    );
    summary.insert("started_utc".to_string(), JsonValue::Str(started_utc));
    summary.insert("finished_utc".to_string(), JsonValue::Str(utc_now_iso()));
    summary.insert(
        "total_wall_time_sec".to_string(),
        JsonValue::Float(total_wall),
    );
    summary.insert(
        "git_commit".to_string(),
        JsonValue::Str(git_info.git_commit),
    );
    summary.insert(
        "git_branch".to_string(),
        JsonValue::Str(git_info.git_branch),
    );
    summary.insert("git_dirty".to_string(), JsonValue::Bool(git_info.git_dirty));
    summary.insert("host_environment".to_string(), host_env_json);
    summary.insert("environment_resolution".to_string(), redacted_env_view);
    summary.insert("engine_provenance".to_string(), engine_provenance);
    summary.insert(
        "pack_provenance".to_string(),
        pack_provenance.unwrap_or(JsonValue::Null),
    );
    summary.insert("decoding_config".to_string(), JsonValue::Object(dec_cfg));
    summary.insert("columns".to_string(), JsonValue::Array(columns));
    summary.insert("rows".to_string(), JsonValue::Array(rows));
    summary.insert(
        "models".to_string(),
        JsonValue::Object(summary_models.clone()),
    );

    audit_and_write_json(
        &resolved_out.path.join("summary.json"),
        &JsonValue::Object(summary),
        &cfg.extra_pii_tokens,
        "summary.json",
    )?;
    let diag_all_passed = cfg.mode != "diag"
        || (!summary_models.is_empty()
            && summary_models.values().all(|m| {
                m.get("diagnostics")
                    .and_then(|d| d.get("all_passed"))
                    .and_then(JsonValue::as_bool)
                    == Some(true)
            }));
    if !diagnostics_by_model.is_empty() {
        audit_and_write_json(
            &resolved_out.path.join("diagnostics.json"),
            &JsonValue::Object(diagnostics_by_model),
            &cfg.extra_pii_tokens,
            "diagnostics.json",
        )?;
    }
    if !all_ndjson.is_empty() {
        audit_and_write_ndjson(
            &resolved_out.path.join("unified_telemetry.ndjson"),
            &all_ndjson,
            &cfg.extra_pii_tokens,
            "unified_telemetry.ndjson",
        )?;
    }

    let out_label = resolved_out
        .path
        .strip_prefix(&repo_root)
        .ok()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|| format!("<{}>/{}/{run_id}", resolved_out.origin, cfg.mode));

    let mut receipt = BTreeMap::new();
    receipt.insert("ok".to_string(), JsonValue::Bool(diag_all_passed));
    if cfg.mode == "diag" {
        receipt.insert("all_passed".to_string(), JsonValue::Bool(diag_all_passed));
    }
    receipt.insert("run_id".to_string(), JsonValue::Str(run_id));
    receipt.insert("mode".to_string(), JsonValue::Str(cfg.mode.clone()));
    receipt.insert("track".to_string(), JsonValue::Str(cfg.track.clone()));
    receipt.insert(
        "output_root_origin".to_string(),
        JsonValue::Str(resolved_out.origin.to_string()),
    );
    receipt.insert("out_dir_rel".to_string(), JsonValue::Str(out_label));
    receipt.insert(
        "models_completed".to_string(),
        JsonValue::Array(summary_models.keys().cloned().map(JsonValue::Str).collect()),
    );
    receipt.insert(
        "total_wall_time_sec".to_string(),
        JsonValue::Float(total_wall),
    );
    receipt.insert("pii_violations".to_string(), JsonValue::Int(0));
    if !diag_all_passed {
        return Err("one or more diagnostics failed (see summary.json)".to_string());
    }
    Ok(JsonValue::Object(receipt))
}
