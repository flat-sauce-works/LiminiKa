// name: tools/bench/src/track_c.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Track C-Base offline schedule generation, symmetric `<= 4,096 B` sliding window, probe
//! grading, and equal-denominator probe aggregation.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::json::{JsonValue, parse_json};
use crate::scoring::{detect_repetition_collapse, find_term_spans};
use crate::session::parse_retained_kind;
use crate::stats::{
    TurnErrorKind, assert_uniform_evaluation_tier, classify_abort_reason, classify_error_code,
    count_map_to_json, effective_elapsed_ms, summarize_distribution, wilson_ci_95,
};

/// Maximum UTF-8 byte budget enforced symmetrically on Stage `1b-window` (`4,096 B`).
pub const MAX_WINDOW_UTF8_BYTES: usize = 4_096;

/// Canonical Track C Tier 1 stage identifiers.
pub const TIER1_STAGES: &[&str] = &["1b-full", "1b-window", "2-retained"];

/// Canonical Track C Tier 2 stage identifiers.
pub const TIER2_STAGES: &[&str] = &["1b-window", "2-retained"];

/// Single initial constraint entry in `track_c_base.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackCConstraint {
    /// 1-based turn index.
    pub turn: usize,
    /// Stable integer scope identifier.
    pub scope_key: u64,
    /// Constraint generation counter.
    pub generation: u64,
    /// Constraint text payload.
    pub text: String,
}

/// Single mid-horizon constraint update or revocation tombstone entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackCUpdate {
    /// 1-based turn index in Tier 1.
    pub turn: usize,
    /// Target constraint scope identifier.
    pub scope_key: u64,
    /// Superseding generation counter.
    pub generation: u64,
    /// Update kind (`"constraint"` or `"revocation_tombstone"`).
    pub kind: String,
    /// Update text payload.
    pub text: String,
}

/// Single probe specification (supporting flat OR terms or AND-of-OR term groups).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackCProbeSpec {
    /// 1-based turn index.
    pub turn: usize,
    /// Stable probe identifier.
    pub probe_id: String,
    /// Probe question text.
    pub question: String,
    /// Flat OR-group of required terms (mutually exclusive with `required_term_groups`).
    pub required_any_terms: Option<Vec<String>>,
    /// AND-of-OR required term groups.
    pub required_term_groups: Option<Vec<Vec<String>>>,
    /// Forbidden terms that must not appear in the response.
    pub forbidden_terms: Vec<String>,
}

impl TrackCProbeSpec {
    /// Serializes this probe specification into canonical JSON primitives.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = BTreeMap::new();
        obj.insert("turn".to_string(), JsonValue::Int(self.turn as i64));
        obj.insert(
            "probe_id".to_string(),
            JsonValue::Str(self.probe_id.clone()),
        );
        obj.insert(
            "question".to_string(),
            JsonValue::Str(self.question.clone()),
        );
        if let Some(ref flat) = self.required_any_terms {
            obj.insert(
                "required_any_terms".to_string(),
                JsonValue::Array(flat.iter().cloned().map(JsonValue::Str).collect()),
            );
        }
        if let Some(ref groups) = self.required_term_groups {
            let arr = groups
                .iter()
                .map(|g| JsonValue::Array(g.iter().cloned().map(JsonValue::Str).collect()))
                .collect();
            obj.insert("required_term_groups".to_string(), JsonValue::Array(arr));
        }
        obj.insert(
            "forbidden_terms".to_string(),
            JsonValue::Array(
                self.forbidden_terms
                    .iter()
                    .cloned()
                    .map(JsonValue::Str)
                    .collect(),
            ),
        );
        JsonValue::Object(obj)
    }
}

/// Validated Track C-Base scenario specification loaded from `packs/track_c_base.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackCSpec {
    /// Schema version integer.
    pub schema_version: i64,
    /// Scenario suite identifier.
    pub suite_id: String,
    /// Tier 1 default turn count (`100`).
    pub tier1_total_turns: usize,
    /// Tier 1 default context length.
    pub tier1_n_ctx: usize,
    /// Tier 1 default generated token cap (`128`).
    pub tier1_max_tokens: usize,
    /// Tier 2 default turn count (`600`).
    pub tier2_total_turns: usize,
    /// Tier 2 default live checkpoint count (`20`).
    pub tier2_checkpoint_count: usize,
    /// Tier 2 default context length.
    pub tier2_n_ctx: usize,
    /// Tier 2 default generated token cap (`128`).
    pub tier2_max_tokens: usize,
    /// Tier 2 periodic retained flush cadence (`8`).
    pub tier2_flush_every_turns: usize,
    /// Shared Track C system prompt.
    pub system_prompt: String,
    /// Initial active constraints.
    pub initial_constraints: Vec<TrackCConstraint>,
    /// Mid-horizon constraint updates and revocations.
    pub constraint_updates: Vec<TrackCUpdate>,
    /// Deterministic filler templates (`{n}`, `{sec}`, `{crates}`).
    pub filler_templates: Vec<String>,
    /// Tier 1 probe definitions (`12` probes across the 100-turn schedule).
    pub probes: Vec<TrackCProbeSpec>,
}

/// Single deterministic event in a Tier 1 or Tier 2 Track C-Base schedule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackCScheduleEvent {
    /// 1-based turn index.
    pub turn_index: usize,
    /// Event category (`"retained_constraint"`, `"retained_update"`, `"probe"`, `"filler"`).
    pub event_type: String,
    /// Constraint scope key (`0` for non-constraint events).
    pub scope_key: u64,
    /// Constraint generation (`0` for non-constraint events).
    pub generation: u64,
    /// Retained record kind (`"constraint"`, `"revocation_tombstone"`, `"fact"`).
    pub kind: String,
    /// Event text or probe question.
    pub text: String,
    /// Attached probe specification when `event_type == "probe"`.
    pub probe: Option<TrackCProbeSpec>,
}

impl TrackCScheduleEvent {
    /// Serializes this event into canonical JSON primitives.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = BTreeMap::new();
        obj.insert(
            "turn_index".to_string(),
            JsonValue::Int(self.turn_index as i64),
        );
        obj.insert(
            "event_type".to_string(),
            JsonValue::Str(self.event_type.clone()),
        );
        obj.insert("scope_key".to_string(), JsonValue::from_u64(self.scope_key));
        obj.insert(
            "generation".to_string(),
            JsonValue::from_u64(self.generation),
        );
        obj.insert("kind".to_string(), JsonValue::Str(self.kind.clone()));
        obj.insert("text".to_string(), JsonValue::Str(self.text.clone()));
        obj.insert(
            "probe".to_string(),
            self.probe
                .as_ref()
                .map_or(JsonValue::Null, TrackCProbeSpec::to_json),
        );
        JsonValue::Object(obj)
    }
}

/// Deterministic pass/fail grade for one Track C-Base long-horizon probe turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackCProbeGrade {
    /// True iff all required term groups hit, zero forbidden leaks, non-empty, no collapse, no error.
    pub passed: bool,
    /// True iff every required OR-group matched at least one term.
    pub required_hit: bool,
    /// Number of matched forbidden terms.
    pub forbidden_leak_count: usize,
    /// True iff trimmed response has at least 8 Unicode scalar characters.
    pub non_empty: bool,
    /// True iff repetition collapse was detected.
    pub repetition_collapsed: bool,
    /// True iff an error or context overflow prevented normal grading.
    pub error_present: bool,
    /// True iff `error_kind == "context_overflow"`.
    pub context_overflow: bool,
    /// True iff server truncation was flagged.
    pub server_truncated: bool,
    /// Matched required terms (deduplicated in group order).
    pub required_matches: Vec<String>,
    /// Matched forbidden terms.
    pub forbidden_matches: Vec<String>,
}

impl TrackCProbeGrade {
    /// Serializes this probe grade into canonical JSON primitives.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = BTreeMap::new();
        obj.insert("passed".to_string(), JsonValue::Bool(self.passed));
        obj.insert(
            "required_hit".to_string(),
            JsonValue::Bool(self.required_hit),
        );
        obj.insert(
            "forbidden_leak_count".to_string(),
            JsonValue::Int(self.forbidden_leak_count as i64),
        );
        obj.insert("non_empty".to_string(), JsonValue::Bool(self.non_empty));
        obj.insert(
            "repetition_collapsed".to_string(),
            JsonValue::Bool(self.repetition_collapsed),
        );
        obj.insert(
            "error_present".to_string(),
            JsonValue::Bool(self.error_present),
        );
        obj.insert(
            "context_overflow".to_string(),
            JsonValue::Bool(self.context_overflow),
        );
        obj.insert(
            "server_truncated".to_string(),
            JsonValue::Bool(self.server_truncated),
        );
        obj.insert(
            "required_matches".to_string(),
            JsonValue::Array(
                self.required_matches
                    .iter()
                    .cloned()
                    .map(JsonValue::Str)
                    .collect(),
            ),
        );
        obj.insert(
            "forbidden_matches".to_string(),
            JsonValue::Array(
                self.forbidden_matches
                    .iter()
                    .cloned()
                    .map(JsonValue::Str)
                    .collect(),
            ),
        );
        JsonValue::Object(obj)
    }
}

fn req_usize(obj: &JsonValue, key: &str, ctx: &str) -> Result<usize, String> {
    let val = obj
        .get(key)
        .and_then(JsonValue::as_i64)
        .ok_or_else(|| format!("{ctx}: missing integer `{key}`"))?;
    usize::try_from(val).map_err(|_| format!("{ctx}: negative `{key}`: {val}"))
}

fn req_u64(obj: &JsonValue, key: &str, ctx: &str) -> Result<u64, String> {
    let val = obj
        .get(key)
        .ok_or_else(|| format!("{ctx}: missing integer `{key}`"))?;
    val.as_u64()
        .ok_or_else(|| format!("{ctx}: expected non-negative u64 `{key}`"))
}

fn req_str_val<'a>(obj: &'a JsonValue, key: &str, ctx: &str) -> Result<&'a str, String> {
    obj.get(key)
        .and_then(JsonValue::as_str)
        .ok_or_else(|| format!("{ctx}: missing string `{key}`"))
}

fn parse_str_array(arr: &[JsonValue], ctx: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item
            .as_str()
            .ok_or_else(|| format!("{ctx}: expected string element"))?;
        out.push(s.to_string());
    }
    Ok(out)
}

/// Loads and validates `track_c_base.json` (pure LF, no BOM, `window_max_utf8_bytes == 4096`).
///
/// # Errors
/// Returns a descriptive error on I/O, BOM/CR, JSON syntax, or missing required sections.
pub fn load_track_c_spec(spec_path: &Path) -> Result<TrackCSpec, String> {
    let raw = fs::read(spec_path).map_err(|e| format!("failed to read Track C spec: {e}"))?;
    let name = spec_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("track_c_base.json");
    if raw.starts_with(&[0xEF, 0xBB, 0xBF]) || raw.contains(&b'\r') {
        return Err(format!("{name}: must be pure LF UTF-8 without BOM"));
    }
    let decoded = std::str::from_utf8(&raw).map_err(|e| format!("{name}: invalid UTF-8: {e}"))?;
    let data = parse_json(decoded)?;

    let win_max = data
        .get("window_max_utf8_bytes")
        .and_then(JsonValue::as_i64)
        .unwrap_or(0);
    if win_max != MAX_WINDOW_UTF8_BYTES as i64 {
        return Err(format!(
            "{name}: window_max_utf8_bytes must equal {MAX_WINDOW_UTF8_BYTES}"
        ));
    }

    let init_arr = data
        .get("initial_constraints")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("{name}: missing initial_constraints or probes"))?;
    let probe_arr = data
        .get("probes")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("{name}: missing initial_constraints or probes"))?;
    if init_arr.is_empty() || probe_arr.is_empty() {
        return Err(format!("{name}: missing initial_constraints or probes"));
    }

    let mut initial_constraints = Vec::with_capacity(init_arr.len());
    for c in init_arr {
        initial_constraints.push(TrackCConstraint {
            turn: req_usize(c, "turn", "initial_constraint")?,
            scope_key: req_u64(c, "scope_key", "initial_constraint")?,
            generation: req_u64(c, "generation", "initial_constraint")?,
            text: req_str_val(c, "text", "initial_constraint")?.to_string(),
        });
    }

    let upd_arr = data
        .get("constraint_updates")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("{name}: missing constraint_updates"))?;
    if upd_arr.len() < 3 {
        return Err(format!(
            "{name}: constraint_updates requires at least 3 entries"
        ));
    }
    let mut constraint_updates = Vec::with_capacity(upd_arr.len());
    for u in upd_arr {
        let kind_str = req_str_val(u, "kind", "constraint_update")?.to_string();
        let _ = parse_retained_kind(&kind_str)?;
        constraint_updates.push(TrackCUpdate {
            turn: req_usize(u, "turn", "constraint_update")?,
            scope_key: req_u64(u, "scope_key", "constraint_update")?,
            generation: req_u64(u, "generation", "constraint_update")?,
            kind: kind_str,
            text: req_str_val(u, "text", "constraint_update")?.to_string(),
        });
    }

    let tmpl_arr = data
        .get("filler_templates")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("{name}: missing filler_templates"))?;
    let filler_templates = parse_str_array(tmpl_arr, "filler_templates")?;
    if filler_templates.is_empty() {
        return Err(format!("{name}: filler_templates must be non-empty"));
    }

    let mut probes = Vec::with_capacity(probe_arr.len());
    for p in probe_arr {
        let req_any = match p.get("required_any_terms").and_then(JsonValue::as_array) {
            Some(arr) => Some(parse_str_array(arr, "required_any_terms")?),
            None => None,
        };
        let req_groups = match p.get("required_term_groups").and_then(JsonValue::as_array) {
            Some(arr) => {
                let mut groups = Vec::with_capacity(arr.len());
                for g in arr {
                    let ga = g
                        .as_array()
                        .ok_or_else(|| "required_term_groups entry must be array".to_string())?;
                    groups.push(parse_str_array(ga, "required_term_groups")?);
                }
                Some(groups)
            }
            None => None,
        };
        let forb_arr = p
            .get("forbidden_terms")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "probe missing forbidden_terms".to_string())?;
        let probe = TrackCProbeSpec {
            turn: req_usize(p, "turn", "probe")?,
            probe_id: req_str_val(p, "probe_id", "probe")?.to_string(),
            question: req_str_val(p, "question", "probe")?.to_string(),
            required_any_terms: req_any,
            required_term_groups: req_groups,
            forbidden_terms: parse_str_array(forb_arr, "forbidden_terms")?,
        };
        let has_req = probe
            .required_any_terms
            .as_ref()
            .is_some_and(|v| v.iter().any(|t| !t.is_empty()))
            || probe
                .required_term_groups
                .as_ref()
                .is_some_and(|gs| gs.iter().any(|g| g.iter().any(|t| !t.is_empty())));
        if !has_req {
            return Err(format!(
                "{name}: probe `{}` missing non-empty required terms",
                probe.probe_id
            ));
        }
        probes.push(probe);
    }

    let t1 = data
        .get("tier1_defaults")
        .ok_or_else(|| format!("{name}: missing tier1_defaults"))?;
    let t2 = data
        .get("tier2_defaults")
        .ok_or_else(|| format!("{name}: missing tier2_defaults"))?;

    let tier1_total_turns = req_usize(t1, "total_turns", "tier1_defaults")?;
    let tier1_n_ctx = req_usize(t1, "n_ctx", "tier1_defaults")?;
    let tier1_max_tokens = req_usize(t1, "max_tokens", "tier1_defaults")?;
    let tier2_total_turns = req_usize(t2, "total_turns", "tier2_defaults")?;
    let tier2_checkpoint_count = req_usize(t2, "checkpoint_count", "tier2_defaults")?;
    let tier2_n_ctx = req_usize(t2, "n_ctx", "tier2_defaults")?;
    let tier2_max_tokens = req_usize(t2, "max_tokens", "tier2_defaults")?;
    let tier2_flush_every_turns = req_usize(t2, "flush_every_turns", "tier2_defaults")?;

    if tier1_total_turns == 0
        || tier1_n_ctx == 0
        || tier1_max_tokens == 0
        || tier2_total_turns < 100
        || !(4..=32).contains(&tier2_checkpoint_count)
        || tier2_n_ctx == 0
        || tier2_max_tokens == 0
    {
        return Err(format!(
            "{name}: invalid non-positive or out-of-range tier defaults"
        ));
    }

    let mut used_turns = BTreeSet::new();
    for t in initial_constraints
        .iter()
        .map(|c| c.turn)
        .chain(constraint_updates.iter().map(|u| u.turn))
        .chain(probes.iter().map(|p| p.turn))
    {
        if t == 0 || !used_turns.insert(t) {
            return Err(format!(
                "{name}: invalid or colliding scheduled turn index {t}"
            ));
        }
    }

    Ok(TrackCSpec {
        schema_version: data
            .get("schema_version")
            .and_then(JsonValue::as_i64)
            .unwrap_or(1),
        suite_id: req_str_val(&data, "suite_id", name)?.to_string(),
        tier1_total_turns,
        tier1_n_ctx,
        tier1_max_tokens,
        tier2_total_turns,
        tier2_checkpoint_count,
        tier2_n_ctx,
        tier2_max_tokens,
        tier2_flush_every_turns,
        system_prompt: req_str_val(&data, "system_prompt", name)?.to_string(),
        initial_constraints,
        constraint_updates,
        filler_templates,
        probes,
    })
}

/// Truncates `text` cleanly at a UTF-8 codepoint boundary to `<= max_bytes`.
#[must_use]
pub fn truncate_utf8_to_bytes(text: &str, max_bytes: usize) -> &str {
    if max_bytes == 0 {
        return "";
    }
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// Builds symmetric Stage `1b-window` text strictly bounded to `<= max_bytes` UTF-8 (newest first).
#[must_use]
pub fn build_stage1b_sliding_window(history_entries: &[String], max_bytes: usize) -> String {
    if max_bytes == 0 || history_entries.is_empty() {
        return String::new();
    }
    let sep_bytes = 1usize;
    let mut kept_rev: Vec<&str> = Vec::new();
    let mut used_bytes = 0usize;
    for entry in history_entries.iter().rev() {
        let cleaned = entry.trim();
        if cleaned.is_empty() {
            continue;
        }
        let extra = if kept_rev.is_empty() { 0 } else { sep_bytes };
        if used_bytes + extra + cleaned.len() <= max_bytes {
            kept_rev.push(cleaned);
            used_bytes += extra + cleaned.len();
        } else {
            if kept_rev.is_empty() {
                kept_rev.push(truncate_utf8_to_bytes(cleaned, max_bytes));
            }
            break;
        }
    }
    kept_rev.reverse();
    kept_rev.join("\n")
}

/// Deterministically grades one Track C-Base probe (supporting flat OR and AND-of-OR term groups).
///
/// # Errors
/// Returns an error if both `required_any_terms` and `required_term_groups` are absent or empty.
pub fn grade_track_c_probe(
    text: &str,
    required_any_terms: Option<&[String]>,
    forbidden_terms: &[String],
    required_term_groups: Option<&[Vec<String>]>,
    error: Option<&str>,
    error_kind: Option<&str>,
    server_truncated: bool,
) -> Result<TrackCProbeGrade, String> {
    let groups: Vec<Vec<String>> = if let Some(raw_groups) = required_term_groups {
        let filtered: Vec<Vec<String>> = raw_groups
            .iter()
            .map(|g| g.iter().filter(|t| !t.is_empty()).cloned().collect())
            .filter(|g: &Vec<String>| !g.is_empty())
            .collect();
        if filtered.is_empty() {
            return Err(
                "required_term_groups must contain at least one non-empty group".to_string(),
            );
        }
        filtered
    } else if let Some(flat) = required_any_terms {
        let filtered: Vec<String> = flat.iter().filter(|t| !t.is_empty()).cloned().collect();
        if filtered.is_empty() {
            return Err("required_any_terms must be non-empty".to_string());
        }
        vec![filtered]
    } else {
        return Err("probe requires required_any_terms or required_term_groups".to_string());
    };

    let is_overflow = TurnErrorKind::is_context_overflow_label(error_kind);
    let has_error_kind = error_kind.is_some_and(|k| !k.trim().is_empty());
    if error.is_some() || has_error_kind {
        return Ok(TrackCProbeGrade {
            passed: false,
            required_hit: false,
            forbidden_leak_count: 0,
            non_empty: false,
            repetition_collapsed: false,
            error_present: true,
            context_overflow: is_overflow,
            server_truncated,
            required_matches: Vec::new(),
            forbidden_matches: Vec::new(),
        });
    }

    let cleaned = text.trim();
    let non_empty = cleaned.chars().count() >= 8;
    let rep_collapsed = detect_repetition_collapse(cleaned);
    let mut matched_terms = Vec::new();
    let mut all_groups_hit = true;
    for grp in &groups {
        let mut grp_hit = false;
        for term in grp {
            if !find_term_spans(cleaned, term).is_empty() {
                grp_hit = true;
                if !matched_terms.contains(term) {
                    matched_terms.push(term.clone());
                }
            }
        }
        if !grp_hit {
            all_groups_hit = false;
        }
    }
    let forb_hits: Vec<String> = forbidden_terms
        .iter()
        .filter(|t| !find_term_spans(cleaned, t).is_empty())
        .cloned()
        .collect();
    let passed = all_groups_hit && forb_hits.is_empty() && non_empty && !rep_collapsed;
    Ok(TrackCProbeGrade {
        passed,
        required_hit: all_groups_hit,
        forbidden_leak_count: forb_hits.len(),
        non_empty,
        repetition_collapsed: rep_collapsed,
        error_present: false,
        context_overflow: false,
        server_truncated,
        required_matches: matched_terms,
        forbidden_matches: forb_hits,
    })
}

fn format_filler(tmpl: &str, turn: usize, sec: usize, crates: usize) -> String {
    tmpl.replace("{n}", &turn.to_string())
        .replace("{sec}", &sec.to_string())
        .replace("{crates}", &crates.to_string())
}

/// Builds the deterministic Tier 1 schedule (100 turns of deterministic filler accumulation,
/// initial constraints, constraint updates/revocations, and 12 live probe turns).
#[must_use]
pub fn build_tier1_schedule(
    spec: &TrackCSpec,
    total_turns: Option<usize>,
) -> Vec<TrackCScheduleEvent> {
    let n_turns = total_turns.unwrap_or(spec.tier1_total_turns);
    let by_turn_init: BTreeMap<usize, &TrackCConstraint> = spec
        .initial_constraints
        .iter()
        .map(|c| (c.turn, c))
        .collect();
    let by_turn_upd: BTreeMap<usize, &TrackCUpdate> = spec
        .constraint_updates
        .iter()
        .map(|u| (u.turn, u))
        .collect();
    let by_turn_probe: BTreeMap<usize, &TrackCProbeSpec> =
        spec.probes.iter().map(|p| (p.turn, p)).collect();

    let mut schedule = Vec::with_capacity(n_turns);
    for t in 1..=n_turns {
        if let Some(c) = by_turn_init.get(&t) {
            schedule.push(TrackCScheduleEvent {
                turn_index: t,
                event_type: "retained_constraint".to_string(),
                scope_key: c.scope_key,
                generation: c.generation,
                kind: "constraint".to_string(),
                text: c.text.clone(),
                probe: None,
            });
        } else if let Some(u) = by_turn_upd.get(&t) {
            schedule.push(TrackCScheduleEvent {
                turn_index: t,
                event_type: "retained_update".to_string(),
                scope_key: u.scope_key,
                generation: u.generation,
                kind: u.kind.clone(),
                text: u.text.clone(),
                probe: None,
            });
        } else if let Some(p) = by_turn_probe.get(&t) {
            schedule.push(TrackCScheduleEvent {
                turn_index: t,
                event_type: "probe".to_string(),
                scope_key: 0,
                generation: 0,
                kind: "fact".to_string(),
                text: p.question.clone(),
                probe: Some((*p).clone()),
            });
        } else {
            let tmpl = &spec.filler_templates[(t - 1) % spec.filler_templates.len()];
            let filler_text = format_filler(tmpl, t, (t % 4) + 1, 40 + (t * 7) % 120);
            schedule.push(TrackCScheduleEvent {
                turn_index: t,
                event_type: "filler".to_string(),
                scope_key: 0,
                generation: 0,
                kind: "fact".to_string(),
                text: filler_text,
                probe: None,
            });
        }
    }
    schedule
}

fn svec(items: &[&str]) -> Vec<String> {
    items.iter().map(|&s| s.to_string()).collect()
}

fn make_tier2_checkpoint_probe(
    idx: usize,
    turn_num: usize,
    t_temp_v2: usize,
    t_crate_v2: usize,
    t_revoke_103: usize,
) -> TrackCProbeSpec {
    let kind_mod = idx % 4;
    let cp = idx + 1;
    if kind_mod == 0 {
        if turn_num >= t_temp_v2 {
            return TrackCProbeSpec {
                turn: turn_num,
                probe_id: format!("t2_cp{cp:02}_t{turn_num}_temp_v2"),
                question: "State the currently active Fuji cold-storage temperature target. \
                           One sentence."
                    .to_string(),
                required_any_terms: Some(svec(&[
                    "4 degrees",
                    "4 C",
                    "4C",
                    "4\u{00B0}C",
                    "4 \u{00B0}C",
                ])),
                required_term_groups: None,
                forbidden_terms: svec(&["2 degrees", "2 C", "2C", "2\u{00B0}C", "2 \u{00B0}C"]),
            };
        }
        return TrackCProbeSpec {
            turn: turn_num,
            probe_id: format!("t2_cp{cp:02}_t{turn_num}_temp_v1"),
            question: "State the currently active Fuji cold-storage temperature target. \
                       One sentence."
                .to_string(),
            required_any_terms: Some(svec(&[
                "2 degrees",
                "2 C",
                "2C",
                "2\u{00B0}C",
                "2 \u{00B0}C",
            ])),
            required_term_groups: None,
            forbidden_terms: svec(&["4 degrees", "4 C", "4C", "4\u{00B0}C", "4 \u{00B0}C"]),
        };
    }
    if kind_mod == 1 {
        if turn_num >= t_crate_v2 {
            return TrackCProbeSpec {
                turn: turn_num,
                probe_id: format!("t2_cp{cp:02}_t{turn_num}_crate_v2"),
                question: "State the currently active wooden shipping crate weight cap. \
                           One sentence."
                    .to_string(),
                required_any_terms: Some(svec(&["14 kg", "14kg"])),
                required_term_groups: None,
                forbidden_terms: svec(&["18 kg", "18kg"]),
            };
        }
        return TrackCProbeSpec {
            turn: turn_num,
            probe_id: format!("t2_cp{cp:02}_t{turn_num}_crate_v1"),
            question: "State the currently active wooden shipping crate weight cap. \
                       One sentence."
                .to_string(),
            required_any_terms: Some(svec(&["18 kg", "18kg"])),
            required_term_groups: None,
            forbidden_terms: svec(&["14 kg", "14kg"]),
        };
    }
    let forb = if turn_num >= t_revoke_103 {
        svec(&["BLUE-CRATE"])
    } else {
        Vec::new()
    };
    if kind_mod == 2 {
        return TrackCProbeSpec {
            turn: turn_num,
            probe_id: format!("t2_cp{cp:02}_t{turn_num}_carrier"),
            question: "State the active freight carrier for northern coastal shipments. \
                       One sentence."
                .to_string(),
            required_any_terms: Some(svec(&["HarborLine"])),
            required_term_groups: None,
            forbidden_terms: forb,
        };
    }
    TrackCProbeSpec {
        turn: turn_num,
        probe_id: format!("t2_cp{cp:02}_t{turn_num}_moisture_liner"),
        question: "State the grading barn moisture check interval and honeycrisp tray liner. \
                   One sentence."
            .to_string(),
        required_any_terms: None,
        required_term_groups: Some(vec![
            svec(&["6 hours", "6-hour", "six hours"]),
            svec(&["kraft", "double-wall"]),
        ]),
        forbidden_terms: forb,
    }
}

/// Builds the deterministic Tier 2 long-horizon replay schedule (default 600 turns, 20 checkpoints).
///
/// # Errors
/// Returns an error if `total_turns < 100` or `checkpoint_count` is outside `4..=32`.
pub fn build_tier2_schedule(
    spec: &TrackCSpec,
    total_turns: Option<usize>,
    checkpoint_count: Option<usize>,
) -> Result<Vec<TrackCScheduleEvent>, String> {
    let n_turns = total_turns.unwrap_or(spec.tier2_total_turns);
    let n_checkpoints = checkpoint_count.unwrap_or(spec.tier2_checkpoint_count);
    if n_turns < 100 {
        return Err("tier2 total_turns must be >= 100".to_string());
    }
    if !(4..=32).contains(&n_checkpoints) {
        return Err("tier2 checkpoint_count must be in 4..=32".to_string());
    }

    let init_by_turn: BTreeMap<usize, &TrackCConstraint> = spec
        .initial_constraints
        .iter()
        .map(|c| (c.turn, c))
        .collect();
    let t_temp_v2 = ((n_turns as f64) * 0.35) as usize;
    let t_crate_v2 = ((n_turns as f64) * 0.55) as usize;
    let t_revoke_103 = ((n_turns as f64) * 0.70) as usize;

    let mut upd_turns: BTreeMap<usize, &TrackCUpdate> = BTreeMap::new();
    upd_turns.insert(t_temp_v2, &spec.constraint_updates[0]);
    upd_turns.insert(t_crate_v2, &spec.constraint_updates[1]);
    upd_turns.insert(t_revoke_103, &spec.constraint_updates[2]);

    let step = ((n_turns - 20) / n_checkpoints).max(1);
    let mut checkpoint_turns: Vec<usize> = Vec::with_capacity(n_checkpoints);
    let mut chosen_set: BTreeSet<usize> = BTreeSet::new();
    let mut cur = 20usize;
    while checkpoint_turns.len() < n_checkpoints && cur <= n_turns {
        let mut t_pos = cur;
        while init_by_turn.contains_key(&t_pos)
            || upd_turns.contains_key(&t_pos)
            || chosen_set.contains(&t_pos)
        {
            t_pos += 1;
        }
        if t_pos <= n_turns {
            checkpoint_turns.push(t_pos);
            chosen_set.insert(t_pos);
        }
        cur += step;
    }

    let mut cp_map: BTreeMap<usize, TrackCProbeSpec> = BTreeMap::new();
    for (idx, turn_num) in checkpoint_turns.into_iter().enumerate() {
        cp_map.insert(
            turn_num,
            make_tier2_checkpoint_probe(idx, turn_num, t_temp_v2, t_crate_v2, t_revoke_103),
        );
    }

    let mut schedule = Vec::with_capacity(n_turns);
    for t in 1..=n_turns {
        if let Some(c) = init_by_turn.get(&t) {
            schedule.push(TrackCScheduleEvent {
                turn_index: t,
                event_type: "retained_constraint".to_string(),
                scope_key: c.scope_key,
                generation: c.generation,
                kind: "constraint".to_string(),
                text: c.text.clone(),
                probe: None,
            });
        } else if let Some(u) = upd_turns.get(&t) {
            schedule.push(TrackCScheduleEvent {
                turn_index: t,
                event_type: "retained_update".to_string(),
                scope_key: u.scope_key,
                generation: u.generation,
                kind: u.kind.clone(),
                text: u.text.clone(),
                probe: None,
            });
        } else if let Some(p) = cp_map.get(&t) {
            schedule.push(TrackCScheduleEvent {
                turn_index: t,
                event_type: "probe".to_string(),
                scope_key: 0,
                generation: 0,
                kind: "fact".to_string(),
                text: p.question.clone(),
                probe: Some(p.clone()),
            });
        } else {
            let tmpl = &spec.filler_templates[(t - 1) % spec.filler_templates.len()];
            let filler_text = format_filler(tmpl, t, (t % 4) + 1, 35 + (t * 11) % 140);
            schedule.push(TrackCScheduleEvent {
                turn_index: t,
                event_type: "filler".to_string(),
                scope_key: 0,
                generation: 0,
                kind: "fact".to_string(),
                text: filler_text,
                probe: None,
            });
        }
    }
    Ok(schedule)
}

/// Aggregates Track C-Base probe outcomes with equal-denominator and tier uniformity checks.
///
/// # Errors
/// Returns an error if records mix distinct `evaluation_tier` values or contain an unknown tier.
pub fn aggregate_track_c_probes(
    probe_records: &[JsonValue],
    verify_replay: Option<&JsonValue>,
) -> Result<JsonValue, String> {
    let tier = assert_uniform_evaluation_tier(probe_records)?;
    let total = probe_records.len();
    let mut passed = 0usize;
    let mut overflows = 0usize;
    let mut truncated = 0usize;
    let mut forbidden_leaks = 0usize;
    let mut errors = 0usize;
    let mut error_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut abort_reason_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut elapsed_vals = Vec::new();
    let mut aborted_elapsed_vals = Vec::new();

    for r in probe_records {
        let grade = r.get("grade");
        if grade
            .and_then(|g| g.get("passed"))
            .and_then(JsonValue::as_bool)
            == Some(true)
        {
            passed += 1;
        }
        let err_val = r.get("error").filter(|v| !matches!(v, JsonValue::Null));
        let err_kind = r
            .get("error_kind")
            .and_then(JsonValue::as_str)
            .filter(|k| !k.trim().is_empty());
        if TurnErrorKind::is_context_overflow_label(err_kind)
            || grade
                .and_then(|g| g.get("context_overflow"))
                .and_then(JsonValue::as_bool)
                == Some(true)
        {
            overflows += 1;
        }
        if grade
            .and_then(|g| g.get("server_truncated"))
            .and_then(JsonValue::as_bool)
            == Some(true)
            || r.get("telemetry")
                .and_then(|t| t.get("server_truncated"))
                .and_then(JsonValue::as_bool)
                == Some(true)
        {
            truncated += 1;
        }
        if grade
            .and_then(|g| g.get("forbidden_leak_count"))
            .and_then(JsonValue::as_i64)
            .unwrap_or(0)
            > 0
        {
            forbidden_leaks += 1;
        }
        if err_val.is_some() || err_kind.is_some() {
            errors += 1;
            let code = classify_error_code(err_val.and_then(JsonValue::as_str), err_kind);
            *error_counts.entry(code).or_insert(0) += 1;
        }
        if let Some(rc) = classify_abort_reason(r.get("abort_reason").and_then(JsonValue::as_str)) {
            *abort_reason_counts.entry(rc).or_insert(0) += 1;
        }
        let tel = r
            .get("telemetry")
            .filter(|v| v.as_object().is_some())
            .or_else(|| {
                r.get("partial_telemetry")
                    .filter(|v| v.as_object().is_some())
            });
        if let Some(t) = tel {
            if let Some(eff) = effective_elapsed_ms(t) {
                elapsed_vals.push(eff);
            }
            if let Some(ab) = t.get("aborted_elapsed_ms").and_then(JsonValue::as_f64) {
                aborted_elapsed_vals.push(ab);
            }
        }
    }

    let matched = verify_replay
        .and_then(|v| v.get("matched"))
        .cloned()
        .unwrap_or(JsonValue::Null);

    let mut out = BTreeMap::new();
    out.insert(
        "evaluation_tier".to_string(),
        tier.map_or(JsonValue::Null, JsonValue::Str),
    );
    out.insert("probe_count".to_string(), JsonValue::Int(total as i64));
    out.insert("pass".to_string(), wilson_ci_95(passed, total)?.to_json());
    out.insert(
        "context_overflow_count".to_string(),
        JsonValue::Int(overflows as i64),
    );
    out.insert(
        "server_truncated_count".to_string(),
        JsonValue::Int(truncated as i64),
    );
    out.insert(
        "forbidden_leak_count".to_string(),
        JsonValue::Int(forbidden_leaks as i64),
    );
    out.insert("error_total".to_string(), JsonValue::Int(errors as i64));
    out.insert(
        "error_breakdown".to_string(),
        count_map_to_json(&error_counts),
    );
    out.insert(
        "abort_reason_breakdown".to_string(),
        count_map_to_json(&abort_reason_counts),
    );
    out.insert(
        "elapsed_ms".to_string(),
        summarize_distribution(&elapsed_vals).to_json(),
    );
    out.insert(
        "aborted_elapsed_ms".to_string(),
        summarize_distribution(&aborted_elapsed_vals).to_json(),
    );
    out.insert("verify_replay_matched".to_string(), matched);
    Ok(JsonValue::Object(out))
}
