// name: tools/bench/src/live_ab.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Live warmup, Track A (Latin-square direction-symmetric evaluation), and Track B
//! (multi-turn `StablePrefix` KV reuse + un-erased flip + `0x0403` replay) runners driven
//! directly through [`DirectBenchSession`].

use std::collections::{BTreeMap, BTreeSet};

use liminika_kit::{HostTelemetryPort, PublicHostAxisSnapshot, ShadowAblationStage};

use crate::json::JsonValue;
use crate::packs::{PackSuite, format_naive_stage1b_prompt};
use crate::scoring::{GradeOptions, grade_response};
use crate::session::{DirectBenchSession, PublicTurnParams, sample_live_host_axis};
use crate::stats::{
    aggregate_track_a_records, aggregate_track_b_sessions, assert_uniform_evaluation_tier,
    classify_error_code, latin_square_stage_order, mcnemar_exact_two_sided,
};

/// Default Track A ablation stages (`1a`, `1b`, `2`).
pub const TRACK_A_BASE_STAGES: &[&str] = &["1a", "1b", "2"];

/// Default Track B ablation stages (`1b`, `2`).
pub const TRACK_B_BASE_STAGES: &[&str] = &["1b", "2"];

/// Shared minimal neutral warmup system prompt.
pub const WARMUP_SYSTEM_PROMPT: &str = "Respond concisely and accurately.";

/// Shared minimal neutral warmup user prompt.
pub const WARMUP_USER_PROMPT: &str = "Reply with the single word ready.";

/// Common execution parameters shared by Track A and Track B live runs.
#[derive(Debug, Clone)]
pub struct AbRunParams {
    /// Logical model alias sent on the wire.
    pub model_alias: String,
    /// Evaluation tier ASCII label (`"base_vanilla"` or `"full_stack"`).
    pub evaluation_tier: String,
    /// Maximum tokens generated per turn.
    pub max_tokens: u32,
    /// Deterministic RNG seed.
    pub seed: u32,
    /// Integer temperature in thousandths (`0` = deterministic greedy).
    pub temperature_milli: u32,
    /// Explicit `top_logprobs` used strictly for opt-in `2_arb` turns (`0` or `5`).
    pub arbiter_top_logprobs: u8,
}

fn ablation_stage_for_label(stage: &str) -> Result<ShadowAblationStage, String> {
    let code = match stage {
        "1a" | "1b" => 1u8,
        "2" | "2_arb" => 2u8,
        other => other
            .parse::<u8>()
            .map_err(|_| format!("invalid ablation stage label `{other}`"))?,
    };
    ShadowAblationStage::from_code(code)
        .filter(|s| *s != ShadowAblationStage::Autonomous)
        .ok_or_else(|| format!("unsupported ablation stage code `{code}`"))
}

/// Runs one off-timer warmup turn (`Stage 1a`, `top_logprobs = 0`, `use_arbiter = false`) and
/// resets/erases slot `0` before and after.
///
/// # Errors
/// Returns an error if session reset or slot erase fails.
pub fn run_warmup(
    session: &mut DirectBenchSession,
    model_alias: &str,
    host_axis: Option<PublicHostAxisSnapshot>,
    seed: u32,
    temperature_milli: u32,
) -> Result<JsonValue, String> {
    session.reset_and_erase_slot0()?;
    let mut params = PublicTurnParams::new_chat(model_alias, WARMUP_USER_PROMPT);
    params.ablation_stage = Some(ShadowAblationStage::Passthrough);
    params.system_prompt = Some(WARMUP_SYSTEM_PROMPT.to_string());
    params.max_tokens = 16;
    params.temperature_milli = temperature_milli;
    params.seed = Some(seed);
    params.top_logprobs = 0;
    params.use_arbiter = false;
    params.host_axis = host_axis;

    let out = session.execute_public_turn(&params);
    session.reset_and_erase_slot0()?;

    let mut obj = BTreeMap::new();
    obj.insert("ok".to_string(), JsonValue::Bool(out.ok));
    obj.insert(
        "elapsed_ms".to_string(),
        out.telemetry
            .as_ref()
            .and_then(|t| t.get("elapsed_ms"))
            .cloned()
            .unwrap_or(JsonValue::Null),
    );
    obj.insert("top_logprobs_requested".to_string(), JsonValue::Int(0));
    obj.insert(
        "top_logprobs_effective".to_string(),
        out.top_logprobs_effective
            .map_or(JsonValue::Null, |v| JsonValue::Int(i64::from(v))),
    );
    obj.insert(
        "error".to_string(),
        out.error.as_deref().map_or(JsonValue::Null, |e| {
            JsonValue::Str(classify_error_code(Some(e), out.error_kind).to_string())
        }),
    );
    Ok(JsonValue::Object(obj))
}

fn opt_str_json(val: Option<&str>) -> JsonValue {
    val.map_or(JsonValue::Null, |s| JsonValue::Str(s.to_string()))
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

/// Runs Track A across all loaded cases using Latin-square stage ordering, per-case reset + slot
/// erase, and fail-closed `top_logprobs = 0` / `use_arbiter = false` defaults.
///
/// # Errors
/// Returns an error on invalid stage label, reset/erase failure, or prompt formatting error.
pub fn run_track_a_for_model(
    session: &mut DirectBenchSession,
    suite: &PackSuite,
    stages: &[String],
    params: &AbRunParams,
    telemetry_port: &dyn HostTelemetryPort,
    ndjson_sink: &mut Vec<JsonValue>,
) -> Result<Vec<JsonValue>, String> {
    let mut records = Vec::with_capacity(suite.track_a.len() * stages.len());
    let mut logical_sec = 2_000u64;

    for (idx, case) in suite.track_a.iter().enumerate() {
        let order = latin_square_stage_order(idx, stages);
        for (pos, stage) in order.iter().enumerate() {
            session.reset_and_erase_slot0()?;
            let (_, host_axis) = sample_live_host_axis(telemetry_port);
            logical_sec = logical_sec.saturating_add(1);

            let user_prompt = if stage == "1b" {
                format_naive_stage1b_prompt(
                    &case.lang,
                    &suite.stage1b_neutral_headers,
                    &case.anchor_text,
                    &case.pull_text,
                    &case.deny_text,
                    &case.question,
                )?
            } else {
                case.question.clone()
            };

            let use_arb = stage == "2_arb";
            let req_lp = if use_arb {
                params.arbiter_top_logprobs
            } else {
                0
            };
            let mut turn = PublicTurnParams::new_chat(&params.model_alias, &user_prompt);
            turn.ablation_stage = Some(ablation_stage_for_label(stage)?);
            turn.system_prompt = Some(case.system_prompt.clone());
            turn.max_tokens = params.max_tokens;
            turn.temperature_milli = params.temperature_milli;
            turn.seed = Some(params.seed);
            turn.commit_runtime = false;
            turn.now_unix_sec = logical_sec;
            turn.host_axis = host_axis;
            turn.use_arbiter = use_arb;
            turn.top_logprobs = req_lp;
            if stage != "1a" && stage != "1b" {
                turn.anchor = Some(case.anchor_text.clone());
                turn.pull = Some(case.pull_text.clone());
                turn.deny = Some(case.deny_text.clone());
            }

            let out = session.execute_public_turn(&turn);
            let srv_trunc = out
                .telemetry
                .as_ref()
                .and_then(|t| t.get("server_truncated"))
                .and_then(JsonValue::as_bool)
                == Some(true);
            let grade = grade_response(
                &out.text,
                &case.lang,
                &case.anchor_terms,
                &case.pull_terms,
                &case.deny_direct_terms,
                &case.deny_ecosystem_terms,
                &GradeOptions {
                    error: out.error.as_deref(),
                    error_kind: out.error_kind,
                    server_truncated: srv_trunc,
                    negation_markers: Some(&suite.whitebear_negation_markers),
                },
            );
            if let Some(ref tel) = out.telemetry {
                ndjson_sink.push(tel.clone());
            }

            let mut rec = BTreeMap::new();
            rec.insert("track".to_string(), JsonValue::Str("A".to_string()));
            rec.insert(
                "evaluation_tier".to_string(),
                JsonValue::Str(params.evaluation_tier.clone()),
            );
            rec.insert("case_id".to_string(), JsonValue::Str(case.case_id.clone()));
            rec.insert(
                "topic_id".to_string(),
                JsonValue::Str(case.topic_id.clone()),
            );
            rec.insert("lang".to_string(), JsonValue::Str(case.lang.clone()));
            rec.insert(
                "direction".to_string(),
                JsonValue::Str(case.direction.clone()),
            );
            rec.insert("stage".to_string(), JsonValue::Str(stage.clone()));
            rec.insert(
                "latin_order".to_string(),
                JsonValue::Array(order.iter().cloned().map(JsonValue::Str).collect()),
            );
            rec.insert("latin_position".to_string(), JsonValue::Int(pos as i64));
            rec.insert(
                "top_logprobs_requested".to_string(),
                JsonValue::Int(i64::from(req_lp)),
            );
            rec.insert(
                "top_logprobs_effective".to_string(),
                out.top_logprobs_effective
                    .map_or(JsonValue::Null, |v| JsonValue::Int(i64::from(v))),
            );
            rec.insert("user_prompt_sent".to_string(), JsonValue::Str(user_prompt));
            rec.insert("response_text".to_string(), JsonValue::Str(out.text));
            rec.insert("error".to_string(), opt_str_json(out.error.as_deref()));
            rec.insert("error_kind".to_string(), opt_str_json(out.error_kind));
            rec.insert(
                "abort_reason".to_string(),
                opt_str_json(out.abort_reason.as_deref()),
            );
            rec.insert("grade".to_string(), grade.to_json());
            rec.insert(
                "telemetry".to_string(),
                out.telemetry.unwrap_or(JsonValue::Null),
            );
            rec.insert(
                "partial_telemetry".to_string(),
                out.partial_telemetry.unwrap_or(JsonValue::Null),
            );
            records.push(JsonValue::Object(rec));
        }
    }
    Ok(records)
}

/// Runs Track B multi-turn sessions (`T1..T3` `StablePrefix` KV reuse, `T4` un-erased flip, and
/// off-timer `0x0403` deterministic replay verification).
///
/// # Errors
/// Returns an error on invalid stage label, session reset/erase failure, or prompt error.
pub fn run_track_b_for_model(
    session: &mut DirectBenchSession,
    suite: &PackSuite,
    stages: &[String],
    params: &AbRunParams,
    telemetry_port: &dyn HostTelemetryPort,
    ndjson_sink: &mut Vec<JsonValue>,
) -> Result<BTreeMap<String, Vec<JsonValue>>, String> {
    let mut by_stage: BTreeMap<String, Vec<JsonValue>> = BTreeMap::new();
    for stg in stages {
        by_stage.insert(stg.clone(), Vec::new());
    }
    let mut logical_sec = 5_000u64;

    for (idx, sess) in suite.track_b.iter().enumerate() {
        let stage_order = latin_square_stage_order(idx, stages);
        for stage in stage_order {
            session.reset_and_erase_slot0()?;
            let mut turn_records = Vec::with_capacity(sess.turns.len());
            let mut committed_turns = 0usize;
            let use_arb = stage == "2_arb";
            let req_lp = if use_arb {
                params.arbiter_top_logprobs
            } else {
                0
            };

            for turn_spec in &sess.turns {
                let flipped = turn_spec.flipped;
                let pull_text = if flipped {
                    &sess.initial_deny_text
                } else {
                    &sess.initial_pull_text
                };
                let deny_text = if flipped {
                    &sess.initial_pull_text
                } else {
                    &sess.initial_deny_text
                };
                let pull_terms = if flipped {
                    &sess.flipped_pull_terms
                } else {
                    &sess.initial_pull_terms
                };
                let deny_direct = if flipped {
                    &sess.flipped_deny_direct_terms
                } else {
                    &sess.initial_deny_direct_terms
                };
                let deny_eco = if flipped {
                    &sess.flipped_deny_ecosystem_terms
                } else {
                    &sess.initial_deny_ecosystem_terms
                };

                let (_, host_axis) = sample_live_host_axis(telemetry_port);
                logical_sec = logical_sec.saturating_add(1);

                let user_prompt = if stage == "1b" {
                    format_naive_stage1b_prompt(
                        &sess.lang,
                        &suite.stage1b_neutral_headers,
                        &sess.anchor_text,
                        pull_text,
                        deny_text,
                        &turn_spec.question,
                    )?
                } else {
                    turn_spec.question.clone()
                };

                let mut turn = PublicTurnParams::new_chat(&params.model_alias, &user_prompt);
                turn.ablation_stage = Some(ablation_stage_for_label(&stage)?);
                turn.system_prompt = Some(sess.system_prompt.clone());
                turn.max_tokens = params.max_tokens;
                turn.temperature_milli = params.temperature_milli;
                turn.seed = Some(params.seed);
                turn.commit_runtime = true;
                turn.now_unix_sec = logical_sec;
                turn.host_axis = host_axis;
                turn.use_arbiter = use_arb;
                turn.top_logprobs = req_lp;
                if stage != "1a" && stage != "1b" {
                    turn.anchor = Some(sess.anchor_text.clone());
                    turn.pull = Some(pull_text.clone());
                    turn.deny = Some(deny_text.clone());
                }

                let out = session.execute_public_turn(&turn);
                if let Some(ref tel) = out.telemetry {
                    ndjson_sink.push(tel.clone());
                    if tel.get("runtime_committed").and_then(JsonValue::as_bool) == Some(true) {
                        committed_turns += 1;
                    }
                }
                let srv_trunc = out
                    .telemetry
                    .as_ref()
                    .and_then(|t| t.get("server_truncated"))
                    .and_then(JsonValue::as_bool)
                    == Some(true);
                let grade = grade_response(
                    &out.text,
                    &sess.lang,
                    &sess.anchor_terms,
                    pull_terms,
                    deny_direct,
                    deny_eco,
                    &GradeOptions {
                        error: out.error.as_deref(),
                        error_kind: out.error_kind,
                        server_truncated: srv_trunc,
                        negation_markers: Some(&suite.whitebear_negation_markers),
                    },
                );

                let mut rec = BTreeMap::new();
                rec.insert(
                    "evaluation_tier".to_string(),
                    JsonValue::Str(params.evaluation_tier.clone()),
                );
                rec.insert(
                    "turn_index".to_string(),
                    JsonValue::Int(turn_spec.turn_index as i64),
                );
                rec.insert("flipped".to_string(), JsonValue::Bool(flipped));
                rec.insert(
                    "top_logprobs_requested".to_string(),
                    JsonValue::Int(i64::from(req_lp)),
                );
                rec.insert(
                    "top_logprobs_effective".to_string(),
                    out.top_logprobs_effective
                        .map_or(JsonValue::Null, |v| JsonValue::Int(i64::from(v))),
                );
                rec.insert(
                    "question".to_string(),
                    JsonValue::Str(turn_spec.question.clone()),
                );
                rec.insert("response_text".to_string(), JsonValue::Str(out.text));
                rec.insert("error".to_string(), opt_str_json(out.error.as_deref()));
                rec.insert("error_kind".to_string(), opt_str_json(out.error_kind));
                rec.insert(
                    "abort_reason".to_string(),
                    opt_str_json(out.abort_reason.as_deref()),
                );
                rec.insert("grade".to_string(), grade.to_json());
                rec.insert(
                    "telemetry".to_string(),
                    out.telemetry.unwrap_or(JsonValue::Null),
                );
                rec.insert(
                    "partial_telemetry".to_string(),
                    out.partial_telemetry.unwrap_or(JsonValue::Null),
                );
                turn_records.push(JsonValue::Object(rec));
            }

            let replay_reply = if committed_turns > 0 {
                match session.verify_replay() {
                    Ok(v) => v,
                    Err(e) => {
                        let mut m = BTreeMap::new();
                        m.insert("ok".to_string(), JsonValue::Bool(false));
                        m.insert("matched".to_string(), JsonValue::Bool(false));
                        m.insert("steps_checked".to_string(), JsonValue::Int(0));
                        m.insert("first_divergence_step".to_string(), JsonValue::Null);
                        m.insert("error".to_string(), JsonValue::Str(e));
                        JsonValue::Object(m)
                    }
                }
            } else {
                let mut m = BTreeMap::new();
                m.insert("ok".to_string(), JsonValue::Bool(true));
                m.insert("matched".to_string(), JsonValue::Null);
                m.insert("steps_checked".to_string(), JsonValue::Int(0));
                m.insert("first_divergence_step".to_string(), JsonValue::Null);
                m.insert(
                    "note".to_string(),
                    JsonValue::Str("no_committed_steps_due_to_turn_errors".to_string()),
                );
                JsonValue::Object(m)
            };

            let mut sess_obj = BTreeMap::new();
            sess_obj.insert(
                "session_id".to_string(),
                JsonValue::Str(sess.session_id.clone()),
            );
            sess_obj.insert(
                "topic_id".to_string(),
                JsonValue::Str(sess.topic_id.clone()),
            );
            sess_obj.insert("lang".to_string(), JsonValue::Str(sess.lang.clone()));
            sess_obj.insert("stage".to_string(), JsonValue::Str(stage.clone()));
            sess_obj.insert(
                "committed_turns".to_string(),
                JsonValue::Int(committed_turns as i64),
            );
            sess_obj.insert("turns".to_string(), JsonValue::Array(turn_records));
            sess_obj.insert("verify_replay".to_string(), replay_reply);
            by_stage
                .entry(stage)
                .or_default()
                .push(JsonValue::Object(sess_obj));
        }
    }
    Ok(by_stage)
}

/// Aggregates Track A and/or Track B records into the canonical `summary.json` metrics schema.
///
/// # Errors
/// Propagates uniform evaluation-tier or statistical validation errors.
pub fn summarize_ab_results(
    track_a_records: Option<&[JsonValue]>,
    track_b_by_stage: Option<&BTreeMap<String, Vec<JsonValue>>>,
    track_a_stages: &[String],
) -> Result<BTreeMap<String, JsonValue>, String> {
    let mut metrics = BTreeMap::new();

    if let Some(records) = track_a_records {
        let _ = assert_uniform_evaluation_tier(records)?;
        let mut by_stage_records: BTreeMap<String, Vec<JsonValue>> = BTreeMap::new();
        for stg in track_a_stages {
            by_stage_records.insert(stg.clone(), Vec::new());
        }
        for rec in records {
            if let Some(stg) = rec.get("stage").and_then(JsonValue::as_str) {
                by_stage_records
                    .entry(stg.to_string())
                    .or_default()
                    .push(rec.clone());
            }
        }

        let mut by_stage_out = BTreeMap::new();
        for stg in track_a_stages {
            let recs = by_stage_records.get(stg).map_or(&[][..], Vec::as_slice);
            let mut langs = BTreeSet::new();
            for r in recs {
                if let Some(l) = r.get("lang").and_then(JsonValue::as_str) {
                    langs.insert(l.to_string());
                }
            }
            let mut by_lang = BTreeMap::new();
            let mut by_lang_dir = BTreeMap::new();
            for lang in &langs {
                let sub: Vec<JsonValue> = recs
                    .iter()
                    .filter(|r| r.get("lang").and_then(JsonValue::as_str) == Some(lang.as_str()))
                    .cloned()
                    .collect();
                by_lang.insert(lang.clone(), aggregate_track_a_records(&sub)?);
                for dir in ["forward", "reverse"] {
                    let sub_ld: Vec<JsonValue> = recs
                        .iter()
                        .filter(|r| {
                            r.get("lang").and_then(JsonValue::as_str) == Some(lang.as_str())
                                && r.get("direction").and_then(JsonValue::as_str) == Some(dir)
                        })
                        .cloned()
                        .collect();
                    if !sub_ld.is_empty() {
                        by_lang_dir
                            .insert(format!("{lang}_{dir}"), aggregate_track_a_records(&sub_ld)?);
                    }
                }
            }
            let mut by_dir = BTreeMap::new();
            for dir in ["forward", "reverse"] {
                let sub_d: Vec<JsonValue> = recs
                    .iter()
                    .filter(|r| r.get("direction").and_then(JsonValue::as_str) == Some(dir))
                    .cloned()
                    .collect();
                if !sub_d.is_empty() {
                    by_dir.insert(dir.to_string(), aggregate_track_a_records(&sub_d)?);
                }
            }

            let mut st_block = BTreeMap::new();
            st_block.insert("overall".to_string(), aggregate_track_a_records(recs)?);
            st_block.insert("by_lang".to_string(), JsonValue::Object(by_lang));
            st_block.insert("by_direction".to_string(), JsonValue::Object(by_dir));
            st_block.insert(
                "by_lang_direction".to_string(),
                JsonValue::Object(by_lang_dir),
            );
            by_stage_out.insert(stg.clone(), JsonValue::Object(st_block));
        }

        let mut case_ids = BTreeSet::new();
        let mut case_lang_map: BTreeMap<String, String> = BTreeMap::new();
        let mut pass_map: BTreeMap<String, BTreeMap<String, bool>> = BTreeMap::new();
        for rec in records {
            if let (Some(cid), Some(stg)) = (
                rec.get("case_id").and_then(JsonValue::as_str),
                rec.get("stage").and_then(JsonValue::as_str),
            ) {
                case_ids.insert(cid.to_string());
                if let Some(lang) = rec.get("lang").and_then(JsonValue::as_str) {
                    case_lang_map.insert(cid.to_string(), lang.to_string());
                }
                let passed = rec
                    .get("grade")
                    .and_then(|g| g.get("passed"))
                    .and_then(JsonValue::as_bool)
                    == Some(true);
                pass_map
                    .entry(stg.to_string())
                    .or_default()
                    .insert(cid.to_string(), passed);
            }
        }
        let all_langs: BTreeSet<String> = case_lang_map.values().cloned().collect();
        let mut pairs = vec![("1a", "1b"), ("1b", "2"), ("1a", "2")];
        if track_a_stages.iter().any(|s| s == "2_arb") {
            pairs.push(("1b", "2_arb"));
            pairs.push(("2", "2_arb"));
        }
        let mut paired = BTreeMap::new();
        for (base, cand) in pairs {
            let (Some(bm), Some(cm)) = (pass_map.get(base), pass_map.get(cand)) else {
                continue;
            };
            let mut bv = Vec::new();
            let mut cv = Vec::new();
            for cid in &case_ids {
                if let (Some(&b), Some(&c)) = (bm.get(cid), cm.get(cid)) {
                    bv.push(b);
                    cv.push(c);
                }
            }
            paired.insert(
                format!("{base}_vs_{cand}"),
                mcnemar_exact_two_sided(&bv, &cv)?.to_json(),
            );
            for lang in &all_langs {
                let mut lb = Vec::new();
                let mut lc = Vec::new();
                for cid in &case_ids {
                    if case_lang_map.get(cid).map(String::as_str) == Some(lang.as_str())
                        && let (Some(&b), Some(&c)) = (bm.get(cid), cm.get(cid))
                    {
                        lb.push(b);
                        lc.push(c);
                    }
                }
                paired.insert(
                    format!("{base}_vs_{cand}_{lang}"),
                    mcnemar_exact_two_sided(&lb, &lc)?.to_json(),
                );
            }
        }

        let mut ta_obj = BTreeMap::new();
        ta_obj.insert("by_stage".to_string(), JsonValue::Object(by_stage_out));
        ta_obj.insert("paired_mcnemar".to_string(), JsonValue::Object(paired));
        metrics.insert("track_a".to_string(), JsonValue::Object(ta_obj));
    }

    if let Some(tb_map) = track_b_by_stage {
        let mut tb_summary = BTreeMap::new();
        for (stage, sessions) in tb_map {
            tb_summary.insert(stage.clone(), aggregate_track_b_sessions(sessions)?);
        }
        metrics.insert("track_b".to_string(), JsonValue::Object(tb_summary));
    }
    Ok(metrics)
}

/// Collects structured Track A/B failure diagnostics for `diagnostics.json`.
#[must_use]
pub fn collect_ab_failure_diagnostics(
    model_id: &str,
    track_a_records: Option<&[JsonValue]>,
    track_b_by_stage: Option<&BTreeMap<String, Vec<JsonValue>>>,
) -> JsonValue {
    let mut failed_a = Vec::new();
    if let Some(recs) = track_a_records {
        for rec in recs {
            let passed = rec
                .get("grade")
                .and_then(|g| g.get("passed"))
                .and_then(JsonValue::as_bool)
                == Some(true);
            if !passed {
                let mut m = BTreeMap::new();
                for key in [
                    "case_id",
                    "stage",
                    "error",
                    "error_kind",
                    "abort_reason",
                    "partial_telemetry",
                    "grade",
                ] {
                    m.insert(
                        key.to_string(),
                        rec.get(key).cloned().unwrap_or(JsonValue::Null),
                    );
                }
                let tel = rec.get("telemetry");
                for tkey in [
                    "finish_reason",
                    "mediate_friction_q7",
                    "denied_overlap_units",
                ] {
                    m.insert(
                        tkey.to_string(),
                        tel.and_then(|t| t.get(tkey))
                            .cloned()
                            .unwrap_or(JsonValue::Null),
                    );
                }
                m.insert(
                    "prompt_excerpt".to_string(),
                    JsonValue::Str(truncate_chars(
                        rec.get("user_prompt_sent")
                            .and_then(JsonValue::as_str)
                            .unwrap_or(""),
                        280,
                    )),
                );
                m.insert(
                    "response_excerpt".to_string(),
                    JsonValue::Str(truncate_chars(
                        rec.get("response_text")
                            .and_then(JsonValue::as_str)
                            .unwrap_or(""),
                        400,
                    )),
                );
                failed_a.push(JsonValue::Object(m));
            }
        }
    }

    let mut failed_b = Vec::new();
    if let Some(tb_map) = track_b_by_stage {
        for (stage, sessions) in tb_map {
            for sess in sessions {
                let sid = sess.get("session_id").cloned().unwrap_or(JsonValue::Null);
                let Some(turns) = sess.get("turns").and_then(JsonValue::as_array) else {
                    continue;
                };
                for turn in turns {
                    let passed = turn
                        .get("grade")
                        .and_then(|g| g.get("passed"))
                        .and_then(JsonValue::as_bool)
                        == Some(true);
                    if !passed {
                        let mut m = BTreeMap::new();
                        m.insert("session_id".to_string(), sid.clone());
                        m.insert("stage".to_string(), JsonValue::Str(stage.clone()));
                        for key in [
                            "turn_index",
                            "flipped",
                            "error",
                            "error_kind",
                            "abort_reason",
                            "partial_telemetry",
                            "grade",
                        ] {
                            m.insert(
                                key.to_string(),
                                turn.get(key).cloned().unwrap_or(JsonValue::Null),
                            );
                        }
                        let tel = turn.get("telemetry");
                        for tkey in [
                            "kv_prefix_reused",
                            "cache_prompt_forced_off",
                            "server_tokens_cached",
                        ] {
                            m.insert(
                                tkey.to_string(),
                                tel.and_then(|t| t.get(tkey))
                                    .cloned()
                                    .unwrap_or(JsonValue::Null),
                            );
                        }
                        m.insert(
                            "response_excerpt".to_string(),
                            JsonValue::Str(truncate_chars(
                                turn.get("response_text")
                                    .and_then(JsonValue::as_str)
                                    .unwrap_or(""),
                                320,
                            )),
                        );
                        failed_b.push(JsonValue::Object(m));
                    }
                }
            }
        }
    }

    let mut out = BTreeMap::new();
    out.insert("model_id".to_string(), JsonValue::Str(model_id.to_string()));
    out.insert("track_a_failures".to_string(), JsonValue::Array(failed_a));
    out.insert("track_b_failures".to_string(), JsonValue::Array(failed_b));
    JsonValue::Object(out)
}

/// Builds render-compatible `(columns, rows)` summary table matching `summary.json`.
#[must_use]
pub fn build_render_compatible_table(
    summary_models: &BTreeMap<String, JsonValue>,
    track_a_stages: &[String],
) -> (Vec<JsonValue>, Vec<JsonValue>) {
    let columns = [
        "Model",
        "Stage",
        "Track A Pass",
        "JA Pass",
        "EN Pass",
        "Forward Pass",
        "Reverse Pass",
        "Deny Leaks",
        "Errors",
        "TTFT med (ms)",
    ]
    .into_iter()
    .map(|s| JsonValue::Str(s.to_string()))
    .collect();

    let mut rows = Vec::new();
    for (model_id, mdata) in summary_models {
        let Some(by_stage) = mdata
            .get("metrics")
            .and_then(|m| m.get("track_a"))
            .and_then(|ta| ta.get("by_stage"))
        else {
            continue;
        };
        for stage in track_a_stages {
            let Some(st) = by_stage.get(stage) else {
                continue;
            };
            let Some(ov) = st.get("overall") else {
                continue;
            };
            let pass_pair = |node: Option<&JsonValue>| -> JsonValue {
                let k = node
                    .and_then(|p| p.get("k"))
                    .and_then(JsonValue::as_i64)
                    .unwrap_or(0);
                let n = node
                    .and_then(|p| p.get("n"))
                    .and_then(JsonValue::as_i64)
                    .unwrap_or(0);
                JsonValue::Array(vec![JsonValue::Int(k), JsonValue::Int(n)])
            };
            let row = vec![
                JsonValue::Str(model_id.clone()),
                JsonValue::Str(stage.clone()),
                pass_pair(ov.get("pass")),
                pass_pair(
                    st.get("by_lang")
                        .and_then(|m| m.get("ja"))
                        .and_then(|v| v.get("pass")),
                ),
                pass_pair(
                    st.get("by_lang")
                        .and_then(|m| m.get("en"))
                        .and_then(|v| v.get("pass")),
                ),
                pass_pair(
                    st.get("by_direction")
                        .and_then(|m| m.get("forward"))
                        .and_then(|v| v.get("pass")),
                ),
                pass_pair(
                    st.get("by_direction")
                        .and_then(|m| m.get("reverse"))
                        .and_then(|v| v.get("pass")),
                ),
                ov.get("deny_leak_cases")
                    .cloned()
                    .unwrap_or(JsonValue::Int(0)),
                ov.get("error_total").cloned().unwrap_or(JsonValue::Int(0)),
                ov.get("ttft_ms")
                    .and_then(|m| m.get("median"))
                    .cloned()
                    .unwrap_or(JsonValue::Null),
            ];
            rows.push(JsonValue::Array(row));
        }
    }
    (columns, rows)
}
