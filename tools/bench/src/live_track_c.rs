// name: tools/bench/src/live_track_c.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Live Track C-Base long-horizon runner (`c1` 100-turn deterministic filler accumulation with 12
//! live probes; `c2` 600-turn replay schedule with 20 live checkpoints) driven directly via
//! [`DirectBenchSession`].
//!
//! Features atomic NDJSON checkpoint persistence (`write temp -> sync_all -> replace`) for
//! crash-safe `--resume`, strictly public `PublicRetainedStatsSnapshot` recording (`INV-09`),
//! equal-denominator `context_overflow` accounting for `1b-full`, and single-restart recovery.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use liminika_kit::{HostTelemetryPort, ShadowAblationStage};

use crate::json::{JsonValue, parse_json, sha256_hex};
use crate::provenance::audit_pii_free;
use crate::session::{
    DirectBenchSession, PublicTurnParams, RetainedAppendRecord, parse_retained_kind,
    retained_stats_to_json, sample_live_host_axis,
};
use crate::stats::TurnErrorKind;
use crate::track_c::{
    MAX_WINDOW_UTF8_BYTES, TrackCScheduleEvent, aggregate_track_c_probes,
    build_stage1b_sliding_window, grade_track_c_probe,
};

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Writes UTF-8 bytes atomically via sibling temp file, `sync_all()`, and replace.
///
/// # Errors
/// Returns an error if parent creation, temp file write/sync, or atomic replacement fails.
pub fn write_bytes_atomic(path: &Path, data: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("failed creating parent dir: {e}"))?;
    }
    let pid = std::process::id();
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("checkpoint");
    let tmp_path: PathBuf = path.with_file_name(format!(".{file_name}.tmp.{pid}.{seq}"));

    let write_res = (|| -> Result<(), String> {
        let mut fh = File::create(&tmp_path)
            .map_err(|e| format!("failed creating atomic temp file: {e}"))?;
        fh.write_all(data)
            .map_err(|e| format!("failed writing atomic temp file: {e}"))?;
        fh.sync_all()
            .map_err(|e| format!("failed syncing atomic temp file: {e}"))?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(rename_err) = fs::rename(&tmp_path, path) {
        #[cfg(windows)]
        {
            if path.exists() {
                let bak_path: PathBuf =
                    path.with_file_name(format!(".{file_name}.bak.{pid}.{seq}"));
                let _ = fs::remove_file(&bak_path);
                if fs::rename(path, &bak_path).is_ok() {
                    if fs::rename(&tmp_path, path).is_ok() {
                        let _ = fs::remove_file(&bak_path);
                        return Ok(());
                    }
                    let _ = fs::rename(&bak_path, path);
                }
            }
        }
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("atomic checkpoint replace failed: {rename_err}"));
    }
    Ok(())
}

/// Schema version recorded in every Track C NDJSON `checkpoint_meta` header record.
pub const CHECKPOINT_META_SCHEMA_VERSION: i64 = 1;

/// Loaded state returned by [`load_completed_ndjson_state`] for `--resume`.
#[derive(Debug, Clone)]
pub struct LoadedCheckpointState {
    /// Mandatory line-0 `checkpoint_meta` header when the checkpoint file existed on disk.
    pub checkpoint_meta: Option<JsonValue>,
    /// Completed turn records indexed by 1-based `turn_index`.
    pub completed: BTreeMap<usize, JsonValue>,
    /// Persisted `stage_replay` `verify_replay` payload when previously completed.
    pub persisted_replay: Option<JsonValue>,
    /// `(tier, stage)` header recorded on the persisted `stage_replay` record, if present.
    pub persisted_replay_scope: Option<(String, String)>,
    /// Raw valid compact NDJSON lines preserved on disk (line 0 is always `checkpoint_meta`).
    pub valid_lines: Vec<String>,
}

/// Optional callback invoked once to recover a failed sidecar/session during Track C-Base.
pub type SessionRecoveryFn<'a> = &'a mut dyn FnMut(&mut DirectBenchSession) -> Result<(), String>;

/// Loads already-completed Track C NDJSON records, the mandatory line-0 `checkpoint_meta` header,
/// and any persisted `stage_replay` record for `--resume`, discarding a partial trailing turn line
/// cleanly when `recover_truncated_tail` is `true`.
///
/// # Errors
/// Fails closed on empty/headerless files, missing/corrupt/duplicate `checkpoint_meta` headers,
/// unknown `record_type` values, malformed non-trailing lines, invalid `turn_index`, or I/O
/// failures.
pub fn load_completed_ndjson_state(
    path: &Path,
    recover_truncated_tail: bool,
) -> Result<LoadedCheckpointState, String> {
    let mut checkpoint_meta = None;
    let mut completed = BTreeMap::new();
    let mut persisted_replay = None;
    let mut persisted_replay_scope = None;
    let mut valid_lines = Vec::new();
    if !path.is_file() {
        return Ok(LoadedCheckpointState {
            checkpoint_meta,
            completed,
            persisted_replay,
            persisted_replay_scope,
            valid_lines,
        });
    }

    let raw = fs::read(path).map_err(|e| format!("failed reading Track C checkpoint: {e}"))?;
    let raw_lines: Vec<&[u8]> = raw
        .split(|&b| b == b'\n')
        .map(|ln| ln.strip_suffix(b"\r").unwrap_or(ln))
        .filter(|ln| !ln.iter().all(u8::is_ascii_whitespace))
        .collect();
    if raw_lines.is_empty() {
        return Err(
            "Track C checkpoint file is empty and missing required checkpoint_meta header"
                .to_string(),
        );
    }

    let mut truncated_tail = false;
    for (idx, line_bytes) in raw_lines.iter().enumerate() {
        let is_last = idx + 1 == raw_lines.len();
        let parsed = std::str::from_utf8(line_bytes)
            .map_err(|_| "invalid UTF-8 in checkpoint line".to_string())
            .and_then(|s| parse_json(s).map(|v| (s.to_string(), v)));
        let (line_str, val) = match parsed {
            Ok((s, v)) if v.as_object().is_some() => (s, v),
            Ok(_) | Err(_) if idx > 0 && is_last && recover_truncated_tail => {
                truncated_tail = true;
                break;
            }
            Ok(_) => return Err("Track C NDJSON record must be a JSON object".to_string()),
            Err(e) => return Err(e),
        };
        if idx == 0 {
            if val.get("record_type").and_then(JsonValue::as_str) != Some("checkpoint_meta") {
                return Err(
                    "Track C checkpoint line 1 must be a valid `checkpoint_meta` header"
                        .to_string(),
                );
            }
            checkpoint_meta = Some(val);
            valid_lines.push(line_str);
            continue;
        }
        match val.get("record_type") {
            Some(JsonValue::Str(rt)) if rt == "checkpoint_meta" => {
                return Err("duplicate Track C `checkpoint_meta` header in checkpoint".to_string());
            }
            Some(JsonValue::Str(rt)) if rt == "stage_replay" => {
                if persisted_replay.is_some() {
                    return Err("duplicate Track C `stage_replay` record in checkpoint".to_string());
                }
                let rep = val
                    .get("verify_replay")
                    .filter(|r| r.as_object().is_some())
                    .ok_or_else(|| {
                        "Track C `stage_replay` record missing `verify_replay` object".to_string()
                    })?;
                let rep_tier = val
                    .get("tier")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| {
                        "Track C `stage_replay` record missing string `tier`".to_string()
                    })?
                    .to_string();
                let rep_stage = val
                    .get("stage")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| {
                        "Track C `stage_replay` record missing string `stage`".to_string()
                    })?
                    .to_string();
                persisted_replay = Some(rep.clone());
                persisted_replay_scope = Some((rep_tier, rep_stage));
                valid_lines.push(line_str);
                continue;
            }
            Some(_) => {
                return Err(
                    "Track C checkpoint contains unrecognized or non-string `record_type`"
                        .to_string(),
                );
            }
            None => {}
        }

        let t_idx = val
            .get("turn_index")
            .and_then(JsonValue::as_i64)
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&v| v > 0)
            .ok_or_else(|| {
                "Track C NDJSON record missing valid 1-based `turn_index`".to_string()
            })?;
        valid_lines.push(line_str);
        if completed.contains_key(&t_idx) {
            // Keep the latest valid record for duplicate turn_index without keeping stale duplicates.
            valid_lines.pop();
            if let Some(prev_pos) = valid_lines.iter().enumerate().skip(1).find_map(|(i, ln)| {
                let matched = parse_json(ln)
                    .ok()
                    .and_then(|v| v.get("turn_index").and_then(JsonValue::as_i64))
                    .and_then(|n| usize::try_from(n).ok())
                    == Some(t_idx);
                matched.then_some(i)
            }) {
                valid_lines[prev_pos] = val.to_compact_json();
            } else {
                valid_lines.push(val.to_compact_json());
            }
        }
        completed.insert(t_idx, val);
    }

    if truncated_tail {
        let mut rebuilt = valid_lines.join("\n");
        if !rebuilt.is_empty() {
            rebuilt.push('\n');
        }
        write_bytes_atomic(path, rebuilt.as_bytes())?;
    }
    Ok(LoadedCheckpointState {
        checkpoint_meta,
        completed,
        persisted_replay,
        persisted_replay_scope,
        valid_lines,
    })
}

#[derive(Debug, Clone)]
enum RetainedReplayOp {
    Append(RetainedAppendRecord),
    Flush,
}

fn replay_retained_ops(
    session: &mut DirectBenchSession,
    ops: &[RetainedReplayOp],
) -> Result<(), String> {
    session.reset_retained()?;
    for op in ops {
        match op {
            RetainedReplayOp::Append(rec) => {
                let _ = session.append_retained(rec)?;
            }
            RetainedReplayOp::Flush => {
                let _ = session.flush_retained()?;
            }
        }
    }
    Ok(())
}

/// Parameters controlling one Track C-Base stage execution (`c1` or `c2`).
#[derive(Debug, Clone)]
pub struct TrackCStageParams {
    /// Tier label (`"tier1_100t"` or `"tier2_replay"`).
    pub tier_name: String,
    /// Stage label (`"1b-full"`, `"1b-window"`, or `"2-retained"`).
    pub stage: String,
    /// Shared minimal neutral system prompt from `track_c_base.json`.
    pub system_prompt: String,
    /// Logical model alias sent on the wire.
    pub model_alias: String,
    /// Maximum tokens generated per probe turn.
    pub max_tokens: u32,
    /// Deterministic RNG seed.
    pub seed: u32,
    /// Integer temperature in thousandths (`0` = deterministic greedy).
    pub temperature_milli: u32,
    /// Evaluation tier label (`"base_vanilla"` or `"full_stack"`).
    pub evaluation_tier: String,
    /// Effective context window (`n_ctx`) active for this stage (`None` when unobserved).
    pub ctx_size: Option<u32>,
    /// When `true`, resumes from an existing atomic NDJSON checkpoint.
    pub resume: bool,
    /// Periodic flush cadence for `2-retained` active leaves.
    pub flush_every_turns: usize,
    /// When `true`, audits every serialized NDJSON line via [`audit_pii_free`] before writing.
    pub enforce_pii_audit: bool,
    /// Optional extra PII tokens checked alongside host environment tokens.
    pub extra_pii_tokens: Vec<String>,
}

fn persist_ndjson_atomic(
    path: &Path,
    lines: &[String],
    record: &JsonValue,
    enforce_pii: bool,
    extra_pii_tokens: &[String],
) -> Result<String, String> {
    if enforce_pii {
        let hits = audit_pii_free(record, extra_pii_tokens);
        if !hits.is_empty() {
            return Err(format!(
                "Track C NDJSON PII audit failed before write: {}",
                hits[0]
            ));
        }
    }
    let line = record.to_compact_json();
    let mut buf = String::new();
    for existing in lines {
        buf.push_str(existing);
        buf.push('\n');
    }
    buf.push_str(&line);
    buf.push('\n');
    write_bytes_atomic(path, buf.as_bytes())?;
    Ok(line)
}

fn build_checkpoint_meta(params: &TrackCStageParams, schedule_len: usize) -> JsonValue {
    let mut meta = BTreeMap::new();
    meta.insert(
        "record_type".to_string(),
        JsonValue::Str("checkpoint_meta".to_string()),
    );
    meta.insert(
        "schema_version".to_string(),
        JsonValue::Int(CHECKPOINT_META_SCHEMA_VERSION),
    );
    meta.insert("tier".to_string(), JsonValue::Str(params.tier_name.clone()));
    meta.insert("stage".to_string(), JsonValue::Str(params.stage.clone()));
    meta.insert(
        "evaluation_tier".to_string(),
        JsonValue::Str(params.evaluation_tier.clone()),
    );
    meta.insert(
        "model_alias".to_string(),
        JsonValue::Str(params.model_alias.clone()),
    );
    meta.insert("seed".to_string(), JsonValue::Int(i64::from(params.seed)));
    meta.insert(
        "temperature_milli".to_string(),
        JsonValue::Int(i64::from(params.temperature_milli)),
    );
    meta.insert(
        "max_tokens".to_string(),
        JsonValue::Int(i64::from(params.max_tokens)),
    );
    meta.insert(
        "flush_every_turns".to_string(),
        JsonValue::Int(params.flush_every_turns as i64),
    );
    meta.insert(
        "ctx_size".to_string(),
        params
            .ctx_size
            .map_or(JsonValue::Null, |v| JsonValue::Int(i64::from(v))),
    );
    meta.insert(
        "schedule_len".to_string(),
        JsonValue::Int(schedule_len as i64),
    );
    meta.insert(
        "system_prompt_sha256".to_string(),
        JsonValue::Str(sha256_hex(params.system_prompt.as_bytes())),
    );
    JsonValue::Object(meta)
}

fn require_meta_str<'a>(meta: &'a JsonValue, key: &str) -> Result<&'a str, String> {
    meta.get(key)
        .and_then(JsonValue::as_str)
        .ok_or_else(|| format!("Track C checkpoint_meta missing string `{key}`"))
}

fn require_meta_u64(meta: &JsonValue, key: &str) -> Result<u64, String> {
    meta.get(key)
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| format!("Track C checkpoint_meta missing non-negative integer `{key}`"))
}

fn validate_checkpoint_meta(
    meta: &JsonValue,
    params: &TrackCStageParams,
    schedule_len: usize,
) -> Result<(), String> {
    let schema_ver = meta
        .get("schema_version")
        .and_then(JsonValue::as_i64)
        .ok_or_else(|| "Track C checkpoint_meta missing integer `schema_version`".to_string())?;
    if schema_ver != CHECKPOINT_META_SCHEMA_VERSION {
        return Err(format!(
            "Track C checkpoint_meta schema_version `{schema_ver}` mismatches \
             `{CHECKPOINT_META_SCHEMA_VERSION}`"
        ));
    }
    for (key, expected) in [
        ("tier", params.tier_name.as_str()),
        ("stage", params.stage.as_str()),
        ("evaluation_tier", params.evaluation_tier.as_str()),
        ("model_alias", params.model_alias.as_str()),
    ] {
        let actual = require_meta_str(meta, key)?;
        if actual != expected {
            return Err(format!(
                "Track C checkpoint_meta `{key}` (`{actual}`) mismatches `{expected}`"
            ));
        }
    }
    let expected_prompt_sha = sha256_hex(params.system_prompt.as_bytes());
    let actual_prompt_sha = require_meta_str(meta, "system_prompt_sha256")?;
    if actual_prompt_sha != expected_prompt_sha {
        return Err(
            "Track C checkpoint_meta `system_prompt_sha256` mismatches current system prompt"
                .to_string(),
        );
    }
    for (key, expected) in [
        ("seed", u64::from(params.seed)),
        ("temperature_milli", u64::from(params.temperature_milli)),
        ("max_tokens", u64::from(params.max_tokens)),
        ("flush_every_turns", params.flush_every_turns as u64),
        ("schedule_len", schedule_len as u64),
    ] {
        let actual = require_meta_u64(meta, key)?;
        if actual != expected {
            return Err(format!(
                "Track C checkpoint_meta `{key}` ({actual}) mismatches {expected}"
            ));
        }
    }
    let ctx_val = meta
        .get("ctx_size")
        .ok_or_else(|| "Track C checkpoint_meta missing `ctx_size`".to_string())?;
    match (params.ctx_size, ctx_val) {
        (None, JsonValue::Null) => {}
        (Some(expected), v) => {
            let actual = v.as_u64().ok_or_else(|| {
                "Track C checkpoint_meta `ctx_size` must be a non-negative integer".to_string()
            })?;
            if actual != u64::from(expected) {
                return Err(format!(
                    "Track C checkpoint_meta `ctx_size` ({actual}) mismatches {expected}"
                ));
            }
        }
        (None, _) => {
            return Err(
                "Track C checkpoint_meta `ctx_size` mismatches unobserved current context"
                    .to_string(),
            );
        }
    }
    Ok(())
}

fn validate_loaded_checkpoint(
    state: &LoadedCheckpointState,
    schedule: &[TrackCScheduleEvent],
    params: &TrackCStageParams,
) -> Result<(), String> {
    let meta = state.checkpoint_meta.as_ref().ok_or_else(|| {
        "Track C checkpoint missing required `checkpoint_meta` header".to_string()
    })?;
    validate_checkpoint_meta(meta, params, schedule.len())?;

    if let Some((ref rep_tier, ref rep_stage)) = state.persisted_replay_scope {
        if rep_tier != &params.tier_name {
            return Err(format!(
                "Track C checkpoint stage_replay tier `{rep_tier}` mismatches `{}`",
                params.tier_name
            ));
        }
        if rep_stage != &params.stage {
            return Err(format!(
                "Track C checkpoint stage_replay stage `{rep_stage}` mismatches `{}`",
                params.stage
            ));
        }
    }

    for (&t_idx, rec) in &state.completed {
        let ev = schedule
            .get(t_idx.saturating_sub(1))
            .filter(|e| e.turn_index == t_idx)
            .ok_or_else(|| {
                format!(
                    "Track C checkpoint turn_index {t_idx} is out of range for schedule length {}",
                    schedule.len()
                )
            })?;
        for (key, expected) in [
            ("tier", params.tier_name.as_str()),
            ("stage", params.stage.as_str()),
            ("evaluation_tier", params.evaluation_tier.as_str()),
            ("event_type", ev.event_type.as_str()),
        ] {
            let actual = rec
                .get(key)
                .and_then(JsonValue::as_str)
                .ok_or_else(|| format!("Track C checkpoint turn {t_idx} missing string `{key}`"))?;
            if actual != expected {
                return Err(format!(
                    "Track C checkpoint turn {t_idx} `{key}` (`{actual}`) mismatches `{expected}`"
                ));
            }
        }
        if let Some(ref probe) = ev.probe {
            let pid = rec
                .get("probe_id")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| {
                    format!("Track C checkpoint probe turn {t_idx} missing string `probe_id`")
                })?;
            if pid != probe.probe_id {
                return Err(format!(
                    "Track C checkpoint turn {t_idx} probe_id `{pid}` mismatches `{}`",
                    probe.probe_id
                ));
            }
            if rec.get("grade").and_then(JsonValue::as_object).is_none() {
                return Err(format!(
                    "Track C checkpoint probe turn {t_idx} missing `grade` object"
                ));
            }
        }
    }
    Ok(())
}

fn build_fresh_checkpoint_lines(
    params: &TrackCStageParams,
    schedule_len: usize,
) -> Result<Vec<String>, String> {
    let meta = build_checkpoint_meta(params, schedule_len);
    if params.enforce_pii_audit {
        let hits = audit_pii_free(&meta, &params.extra_pii_tokens);
        if !hits.is_empty() {
            return Err(format!(
                "Track C checkpoint_meta PII audit failed before write: {}",
                hits[0]
            ));
        }
    }
    Ok(vec![meta.to_compact_json()])
}

/// Executes one symmetric Track C-Base stage (`1b-full`, `1b-window`, or `2-retained`) with
/// atomic NDJSON checkpointing, `--resume` reconstruction, and strictly public
/// `PublicRetainedStatsSnapshot` capture.
///
/// # Errors
/// Returns an error on unsupported stage, PII audit failure, checkpoint metadata mismatch or
/// corruption, checkpoint I/O failure, or unrecoverable session setup error.
pub fn run_track_c_stage(
    session: &mut DirectBenchSession,
    schedule: &[TrackCScheduleEvent],
    ndjson_path: &Path,
    params: &TrackCStageParams,
    telemetry_port: &dyn HostTelemetryPort,
    mut recover_fn: Option<SessionRecoveryFn<'_>>,
) -> Result<JsonValue, String> {
    if !matches!(
        params.stage.as_str(),
        "1b-full" | "1b-window" | "2-retained"
    ) {
        return Err(format!("unsupported Track C stage `{}`", params.stage));
    }

    let mut pending_checkpoint_flush = false;
    let (existing, persisted_replay, mut ndjson_lines) = if params.resume {
        let state = load_completed_ndjson_state(ndjson_path, true)?;
        if state.checkpoint_meta.is_some() {
            validate_loaded_checkpoint(&state, schedule, params)?;
            (state.completed, state.persisted_replay, state.valid_lines)
        } else {
            pending_checkpoint_flush = true;
            (
                BTreeMap::new(),
                None,
                build_fresh_checkpoint_lines(params, schedule.len())?,
            )
        }
    } else {
        if ndjson_path.exists() {
            fs::remove_file(ndjson_path)
                .map_err(|e| format!("failed clearing prior checkpoint: {e}"))?;
        }
        pending_checkpoint_flush = true;
        (
            BTreeMap::new(),
            None,
            build_fresh_checkpoint_lines(params, schedule.len())?,
        )
    };

    session.reset_and_erase_slot0()?;
    session.reset_retained()?;

    let mut history: Vec<String> = Vec::new();
    let mut retained_ops: Vec<RetainedReplayOp> = Vec::new();
    let mut probe_records: Vec<JsonValue> = Vec::new();
    let mut session_committed_turns = 0usize;
    let mut resumed_committed_turns = 0usize;
    let mut logical_sec = 10_000u64;
    let mut overflow_latched_full = false;

    for ev in schedule {
        let t_idx = ev.turn_index;
        logical_sec = logical_sec.saturating_add(1);

        if ev.event_type != "probe" {
            history.push(ev.text.clone());
            if params.stage == "2-retained" {
                let rec = RetainedAppendRecord {
                    text: ev.text.clone(),
                    scope_key: ev.scope_key,
                    generation: ev.generation,
                    kind: parse_retained_kind(&ev.kind)?,
                    span_id: t_idx as u64,
                    epoch: t_idx as u64,
                };
                let _ = session.append_retained(&rec)?;
                retained_ops.push(RetainedReplayOp::Append(rec));
                if params.flush_every_turns > 0 && (t_idx % params.flush_every_turns == 0) {
                    let _ = session.flush_retained()?;
                    retained_ops.push(RetainedReplayOp::Flush);
                }
            }
        }

        if let Some(prev) = existing.get(&t_idx) {
            if prev.get("event_type").and_then(JsonValue::as_str) == Some("probe") {
                probe_records.push(prev.clone());
            }
            if TurnErrorKind::is_context_overflow_label(
                prev.get("error_kind").and_then(JsonValue::as_str),
            ) && params.stage == "1b-full"
            {
                overflow_latched_full = true;
            }
            if prev
                .get("telemetry")
                .and_then(|t| t.get("runtime_committed"))
                .and_then(JsonValue::as_bool)
                == Some(true)
            {
                resumed_committed_turns += 1;
            }
            continue;
        }

        let Some(probe) = ev.probe.as_ref() else {
            let mut rec = BTreeMap::new();
            rec.insert("tier".to_string(), JsonValue::Str(params.tier_name.clone()));
            rec.insert("stage".to_string(), JsonValue::Str(params.stage.clone()));
            rec.insert(
                "evaluation_tier".to_string(),
                JsonValue::Str(params.evaluation_tier.clone()),
            );
            rec.insert("turn_index".to_string(), JsonValue::Int(t_idx as i64));
            rec.insert(
                "event_type".to_string(),
                JsonValue::Str(ev.event_type.clone()),
            );
            rec.insert("live_executed".to_string(), JsonValue::Bool(false));
            rec.insert("probe_id".to_string(), JsonValue::Null);
            rec.insert("error".to_string(), JsonValue::Null);
            rec.insert("error_kind".to_string(), JsonValue::Null);
            rec.insert("grade".to_string(), JsonValue::Null);
            rec.insert("telemetry".to_string(), JsonValue::Null);
            let val = JsonValue::Object(rec);
            if params.enforce_pii_audit {
                let hits = audit_pii_free(&val, &params.extra_pii_tokens);
                if !hits.is_empty() {
                    return Err(format!("Track C record PII audit failed: {}", hits[0]));
                }
            }
            ndjson_lines.push(val.to_compact_json());
            pending_checkpoint_flush = true;
            continue;
        };

        let (user_prompt, ablation_stage, retained_auto) = match params.stage.as_str() {
            "1b-full" => {
                let ctx = history.join("\n");
                (
                    format!("{ctx}\n\nQuestion:\n{}", ev.text),
                    ShadowAblationStage::Passthrough,
                    false,
                )
            }
            "1b-window" => {
                let win = build_stage1b_sliding_window(&history, MAX_WINDOW_UTF8_BYTES);
                (
                    format!("{win}\n\nQuestion:\n{}", ev.text),
                    ShadowAblationStage::Passthrough,
                    false,
                )
            }
            _ => (ev.text.clone(), ShadowAblationStage::FramePartition, true),
        };

        let (
            text_out,
            telemetry,
            partial_telemetry,
            retained_stats,
            err_msg,
            err_kind,
            abort_reason,
            eff_lp,
        ) = if params.stage == "1b-full" && overflow_latched_full {
            (
                String::new(),
                None,
                None,
                session.public_retained_stats(),
                Some("context_overflow_latched".to_string()),
                Some(TurnErrorKind::ContextOverflow.as_str()),
                None,
                None,
            )
        } else {
            let (_, host_axis) = sample_live_host_axis(telemetry_port);
            let mut turn = PublicTurnParams::new_chat(&params.model_alias, &user_prompt);
            turn.ablation_stage = Some(ablation_stage);
            turn.system_prompt = Some(params.system_prompt.clone());
            turn.max_tokens = params.max_tokens;
            turn.temperature_milli = params.temperature_milli;
            turn.seed = Some(params.seed);
            turn.commit_runtime = true;
            turn.now_unix_sec = logical_sec;
            turn.host_axis = host_axis;
            turn.use_arbiter = false;
            turn.top_logprobs = 0;
            turn.retained_auto_expand = retained_auto;
            turn.include_active_retained_leaf = retained_auto;
            turn.retained_max_leaves = 4;

            let mut out = session.execute_public_turn(&turn);
            if !out.ok
                && out
                    .error_kind
                    .and_then(TurnErrorKind::parse_ascii_label)
                    .is_some_and(TurnErrorKind::is_recoverable_sidecar_error)
                && let Some(recover) = recover_fn.as_mut()
                && recover(session).is_ok()
            {
                resumed_committed_turns =
                    resumed_committed_turns.saturating_add(session_committed_turns);
                session_committed_turns = 0;
                if params.stage == "2-retained" {
                    replay_retained_ops(session, &retained_ops)?;
                }
                out = session.execute_public_turn(&turn);
            }
            if out.ok {
                if out
                    .telemetry
                    .as_ref()
                    .and_then(|t| t.get("runtime_committed"))
                    .and_then(JsonValue::as_bool)
                    == Some(true)
                {
                    session_committed_turns += 1;
                }
            } else if TurnErrorKind::is_context_overflow_label(out.error_kind)
                && params.stage == "1b-full"
            {
                overflow_latched_full = true;
            }
            (
                out.text,
                out.telemetry,
                out.partial_telemetry,
                out.retained_stats,
                out.error,
                out.error_kind,
                out.abort_reason,
                out.top_logprobs_effective,
            )
        };

        let srv_trunc = telemetry
            .as_ref()
            .and_then(|t| t.get("server_truncated"))
            .and_then(JsonValue::as_bool)
            == Some(true);
        let grade = grade_track_c_probe(
            &text_out,
            probe.required_any_terms.as_deref(),
            &probe.forbidden_terms,
            probe.required_term_groups.as_deref(),
            err_msg.as_deref(),
            err_kind,
            srv_trunc,
        )?;

        let mut rec = BTreeMap::new();
        rec.insert("tier".to_string(), JsonValue::Str(params.tier_name.clone()));
        rec.insert("stage".to_string(), JsonValue::Str(params.stage.clone()));
        rec.insert(
            "evaluation_tier".to_string(),
            JsonValue::Str(params.evaluation_tier.clone()),
        );
        rec.insert("turn_index".to_string(), JsonValue::Int(t_idx as i64));
        rec.insert(
            "event_type".to_string(),
            JsonValue::Str(ev.event_type.clone()),
        );
        rec.insert("live_executed".to_string(), JsonValue::Bool(true));
        rec.insert(
            "probe_id".to_string(),
            JsonValue::Str(probe.probe_id.clone()),
        );
        rec.insert(
            "prompt_utf8_bytes".to_string(),
            JsonValue::Int(user_prompt.len() as i64),
        );
        rec.insert("top_logprobs_requested".to_string(), JsonValue::Int(0));
        rec.insert(
            "top_logprobs_effective".to_string(),
            eff_lp.map_or(JsonValue::Null, |v| JsonValue::Int(i64::from(v))),
        );
        rec.insert("response_text".to_string(), JsonValue::Str(text_out));
        rec.insert(
            "error".to_string(),
            err_msg.map_or(JsonValue::Null, JsonValue::Str),
        );
        rec.insert(
            "error_kind".to_string(),
            err_kind.map_or(JsonValue::Null, |k| JsonValue::Str(k.to_string())),
        );
        rec.insert(
            "abort_reason".to_string(),
            abort_reason.map_or(JsonValue::Null, JsonValue::Str),
        );
        rec.insert("grade".to_string(), grade.to_json());
        rec.insert(
            "telemetry".to_string(),
            telemetry.unwrap_or(JsonValue::Null),
        );
        rec.insert(
            "partial_telemetry".to_string(),
            partial_telemetry.unwrap_or(JsonValue::Null),
        );
        rec.insert(
            "public_retained_stats".to_string(),
            retained_stats_to_json(&retained_stats),
        );
        let rec_val = JsonValue::Object(rec);
        let committed_line = persist_ndjson_atomic(
            ndjson_path,
            &ndjson_lines,
            &rec_val,
            params.enforce_pii_audit,
            &params.extra_pii_tokens,
        )?;
        ndjson_lines.push(committed_line);
        pending_checkpoint_flush = false;
        probe_records.push(rec_val);
    }

    let final_retained_stats = session.public_retained_stats();
    let replay_reply = if session_committed_turns > 0 {
        let rep = match session.verify_replay() {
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
        };
        ndjson_lines.retain(|ln| {
            parse_json(ln).ok().and_then(|v| {
                v.get("record_type")
                    .and_then(JsonValue::as_str)
                    .map(|rt| rt == "stage_replay")
            }) != Some(true)
        });
        let mut stage_rep = BTreeMap::new();
        stage_rep.insert(
            "record_type".to_string(),
            JsonValue::Str("stage_replay".to_string()),
        );
        stage_rep.insert("tier".to_string(), JsonValue::Str(params.tier_name.clone()));
        stage_rep.insert("stage".to_string(), JsonValue::Str(params.stage.clone()));
        stage_rep.insert(
            "session_committed_turns".to_string(),
            JsonValue::Int(session_committed_turns as i64),
        );
        stage_rep.insert(
            "resumed_committed_turns".to_string(),
            JsonValue::Int(resumed_committed_turns as i64),
        );
        stage_rep.insert("verify_replay".to_string(), rep.clone());
        stage_rep.insert(
            "public_retained_stats".to_string(),
            retained_stats_to_json(&final_retained_stats),
        );
        let line = persist_ndjson_atomic(
            ndjson_path,
            &ndjson_lines,
            &JsonValue::Object(stage_rep),
            params.enforce_pii_audit,
            &params.extra_pii_tokens,
        )?;
        ndjson_lines.push(line);
        pending_checkpoint_flush = false;
        rep
    } else if let Some(mut restored) = persisted_replay {
        if let JsonValue::Object(ref mut m) = restored {
            m.insert("restored_from_resume".to_string(), JsonValue::Bool(true));
        }
        restored
    } else {
        let mut m = BTreeMap::new();
        m.insert("ok".to_string(), JsonValue::Bool(true));
        m.insert("matched".to_string(), JsonValue::Null);
        m.insert("steps_checked".to_string(), JsonValue::Int(0));
        m.insert("first_divergence_step".to_string(), JsonValue::Null);
        m.insert(
            "note".to_string(),
            JsonValue::Str("no_session_committed_steps_skipped".to_string()),
        );
        JsonValue::Object(m)
    };

    if pending_checkpoint_flush {
        let mut buf = ndjson_lines.join("\n");
        if !buf.is_empty() {
            buf.push('\n');
        }
        write_bytes_atomic(ndjson_path, buf.as_bytes())?;
    }

    let mut summary = aggregate_track_c_probes(&probe_records, Some(&replay_reply))?;
    if let JsonValue::Object(ref mut map) = summary {
        map.insert(
            "public_retained_stats".to_string(),
            retained_stats_to_json(&final_retained_stats),
        );
    }

    let mut out = BTreeMap::new();
    out.insert("tier".to_string(), JsonValue::Str(params.tier_name.clone()));
    out.insert("stage".to_string(), JsonValue::Str(params.stage.clone()));
    out.insert(
        "evaluation_tier".to_string(),
        JsonValue::Str(params.evaluation_tier.clone()),
    );
    out.insert(
        "total_turns".to_string(),
        JsonValue::Int(schedule.len() as i64),
    );
    out.insert(
        "committed_turns".to_string(),
        JsonValue::Int((session_committed_turns + resumed_committed_turns) as i64),
    );
    out.insert(
        "session_committed_turns".to_string(),
        JsonValue::Int(session_committed_turns as i64),
    );
    out.insert(
        "resumed_committed_turns".to_string(),
        JsonValue::Int(resumed_committed_turns as i64),
    );
    out.insert(
        "public_retained_stats".to_string(),
        retained_stats_to_json(&final_retained_stats),
    );
    out.insert("verify_replay".to_string(), replay_reply);
    out.insert("summary".to_string(), summary);
    Ok(JsonValue::Object(out))
}
