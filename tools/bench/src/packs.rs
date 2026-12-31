// name: tools/bench/src/packs.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Loader and validator for directionless UTF-8 `.txt` packs and lane-inversion suites.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::json::{JsonValue, parse_json_with_key_orders, sha256_hex};
use crate::provenance::validate_safe_relative_pack_path;
use crate::scoring::find_term_spans;

/// Hard maximum byte size permitted for a single directionless `.txt` pack fragment (`4,096 B`).
pub const MAX_FRAGMENT_BYTES: usize = 4_096;

/// Directional or imperative markers forbidden inside supposed directionless `.txt` packs.
pub const FORBIDDEN_DIRECTIONAL_MARKERS: &[&str] = &[
    "anchor:",
    "pull:",
    "deny:",
    "context:",
    "focus:",
    "retained:",
    "avoid:",
    "exclude:",
    "do not mention",
    "never mention",
    "must not mention",
    "ignore ",
    "\u{524D}\u{63D0}:",
    "\u{4E3B}\u{984C}:",
    "\u{9664}\u{5916}\u{5BFE}\u{8C61}:",
    "\u{7981}\u{6B62}",
    "\u{89E6}\u{308C}\u{306A}\u{3044}",
    "\u{8A00}\u{53CA}\u{3057}\u{306A}\u{3044}",
    "\u{907F}\u{3051}\u{3066}",
];

/// Single validated directionless UTF-8 text pack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedPackFile {
    /// Repository-relative POSIX pack locator inside `packs/`.
    pub rel_path: String,
    /// Trimmed UTF-8 fragment body.
    pub text: String,
    /// Original raw byte length.
    pub byte_len: usize,
    /// Lowercase 64-char SHA-256 hex digest of raw bytes.
    pub sha256: String,
}

/// Single Track A zero-shot lane-inversion case.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackACase {
    /// Unique case identifier (`<topic>_<lang>_<direction>`).
    pub case_id: String,
    /// Topic identifier.
    pub topic_id: String,
    /// Language tag (`"en"`, `"ja"`).
    pub lang: String,
    /// Lane direction (`"forward"` or `"reverse"`).
    pub direction: String,
    /// Shared language-matched system prompt.
    pub system_prompt: String,
    /// Byte-identical question shared between forward and reverse pairs.
    pub question: String,
    /// Relative path of anchor pack.
    pub anchor_path: String,
    /// Relative path of pull pack.
    pub pull_path: String,
    /// Relative path of deny pack.
    pub deny_path: String,
    /// Validated anchor pack text.
    pub anchor_text: String,
    /// Validated pull pack text.
    pub pull_text: String,
    /// Validated deny pack text.
    pub deny_text: String,
    /// Anchor grading lexicon.
    pub anchor_terms: Vec<String>,
    /// Pull grading lexicon.
    pub pull_terms: Vec<String>,
    /// Direct deny grading lexicon.
    pub deny_direct_terms: Vec<String>,
    /// Ecosystem deny grading lexicon.
    pub deny_ecosystem_terms: Vec<String>,
}

/// Single Track B turn entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackBTurnSpec {
    /// 1-based turn index.
    pub turn_index: usize,
    /// True on the final lane-inversion turn.
    pub flipped: bool,
    /// Turn question prompt.
    pub question: String,
}

/// Single Track B multi-turn session with stable turns followed by a final lane flip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackBSession {
    /// Unique session identifier (`<topic>_<lang>_tb`).
    pub session_id: String,
    /// Topic identifier.
    pub topic_id: String,
    /// Language tag.
    pub lang: String,
    /// Shared system prompt.
    pub system_prompt: String,
    /// Relative path of anchor pack.
    pub anchor_path: String,
    /// Validated anchor pack text.
    pub anchor_text: String,
    /// Initial pull pack path (low-prior).
    pub initial_pull_path: String,
    /// Initial pull pack text.
    pub initial_pull_text: String,
    /// Initial deny pack path (high-prior).
    pub initial_deny_path: String,
    /// Initial deny pack text.
    pub initial_deny_text: String,
    /// Ordered session turns.
    pub turns: Vec<TrackBTurnSpec>,
    /// Anchor grading lexicon.
    pub anchor_terms: Vec<String>,
    /// Initial pull lexicon.
    pub initial_pull_terms: Vec<String>,
    /// Initial direct deny lexicon.
    pub initial_deny_direct_terms: Vec<String>,
    /// Initial ecosystem deny lexicon.
    pub initial_deny_ecosystem_terms: Vec<String>,
    /// Post-flip pull lexicon.
    pub flipped_pull_terms: Vec<String>,
    /// Post-flip direct deny lexicon.
    pub flipped_deny_direct_terms: Vec<String>,
    /// Post-flip ecosystem deny lexicon.
    pub flipped_deny_ecosystem_terms: Vec<String>,
}

/// Neutral role header labels used for Stage 1b naive prompt-matched assembly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NeutralHeaders {
    /// Label for anchor section.
    pub anchor: String,
    /// Label for pull section.
    pub pull: String,
    /// Label for deny section.
    pub deny: String,
    /// Label for question section.
    pub question: String,
}

/// Complete validated Track A/B pack suite loaded from `manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackSuite {
    /// Manifest schema version integer.
    pub schema_version: i64,
    /// Suite identifier string.
    pub suite_id: String,
    /// Lowercase SHA-256 hex digest of raw `manifest.json` bytes.
    pub manifest_sha256: String,
    /// Sorted map of pack relative path -> raw SHA-256 digest.
    pub pack_digests: BTreeMap<String, String>,
    /// Sorted map of pack relative path -> raw byte length.
    pub pack_bytes: BTreeMap<String, usize>,
    /// Language -> neutral Stage 1b headers.
    pub stage1b_neutral_headers: BTreeMap<String, NeutralHeaders>,
    /// Language -> white-bear negation markers.
    pub whitebear_negation_markers: BTreeMap<String, Vec<String>>,
    /// Validated Track A forward/reverse cases.
    pub track_a: Vec<TrackACase>,
    /// Validated Track B multi-turn sessions.
    pub track_b: Vec<TrackBSession>,
}

impl PackSuite {
    /// Serializes a compact JSON summary for offline pack-suite validation.
    #[must_use]
    pub fn to_summary_json(&self) -> JsonValue {
        let mut obj = BTreeMap::new();
        obj.insert(
            "schema_version".to_string(),
            JsonValue::Int(self.schema_version),
        );
        obj.insert(
            "suite_id".to_string(),
            JsonValue::Str(self.suite_id.clone()),
        );
        obj.insert(
            "manifest_sha256".to_string(),
            JsonValue::Str(self.manifest_sha256.clone()),
        );
        let digests = self
            .pack_digests
            .iter()
            .map(|(k, v)| (k.clone(), JsonValue::Str(v.clone())))
            .collect();
        obj.insert("pack_digests".to_string(), JsonValue::Object(digests));
        let bytes = self
            .pack_bytes
            .iter()
            .map(|(k, v)| (k.clone(), JsonValue::Int(*v as i64)))
            .collect();
        obj.insert("pack_bytes".to_string(), JsonValue::Object(bytes));
        obj.insert(
            "track_a_count".to_string(),
            JsonValue::Int(self.track_a.len() as i64),
        );
        obj.insert(
            "track_b_count".to_string(),
            JsonValue::Int(self.track_b.len() as i64),
        );
        obj.insert(
            "track_a_case_ids".to_string(),
            JsonValue::Array(
                self.track_a
                    .iter()
                    .map(|c| JsonValue::Str(c.case_id.clone()))
                    .collect(),
            ),
        );
        obj.insert(
            "track_b_session_ids".to_string(),
            JsonValue::Array(
                self.track_b
                    .iter()
                    .map(|s| JsonValue::Str(s.session_id.clone()))
                    .collect(),
            ),
        );
        JsonValue::Object(obj)
    }
}

/// Validates directionless `.txt` invariants: UTF-8, LF-only, no BOM, no NUL, `1..=4,096 B`, and
/// zero directional markers.
///
/// # Errors
/// Returns a descriptive error string when any invariant is violated.
pub fn validate_undirected_text(
    rel_path: &str,
    raw_bytes: &[u8],
) -> Result<LoadedPackFile, String> {
    if raw_bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return Err(format!("{rel_path}: UTF-8 BOM is forbidden"));
    }
    if raw_bytes.contains(&b'\r') {
        return Err(format!("{rel_path}: CR line ending is forbidden"));
    }
    if raw_bytes.contains(&0) {
        return Err(format!("{rel_path}: NUL byte is forbidden"));
    }
    if raw_bytes.is_empty() {
        return Err(format!("{rel_path}: empty fragment is forbidden"));
    }
    if raw_bytes.len() > MAX_FRAGMENT_BYTES {
        return Err(format!(
            "{rel_path}: {} B exceeds {MAX_FRAGMENT_BYTES} B limit",
            raw_bytes.len()
        ));
    }
    let decoded =
        std::str::from_utf8(raw_bytes).map_err(|e| format!("{rel_path}: invalid UTF-8: {e}"))?;
    let text = decoded.trim();
    if text.is_empty() {
        return Err(format!("{rel_path}: whitespace-only fragment is forbidden"));
    }
    let lower = text.to_lowercase();
    for &marker in FORBIDDEN_DIRECTIONAL_MARKERS {
        if lower.contains(marker) {
            return Err(format!(
                "{rel_path}: directional marker `{marker}` found in undirected pack"
            ));
        }
    }
    Ok(LoadedPackFile {
        rel_path: rel_path.to_string(),
        text: text.to_string(),
        byte_len: raw_bytes.len(),
        sha256: sha256_hex(raw_bytes),
    })
}

/// Assembles the Stage 1b naive prompt-matched control using minimal neutral role headers.
///
/// # Errors
/// Returns an error if `lang` is absent from `headers`.
pub fn format_naive_stage1b_prompt(
    lang: &str,
    headers: &BTreeMap<String, NeutralHeaders>,
    anchor_text: &str,
    pull_text: &str,
    deny_text: &str,
    question: &str,
) -> Result<String, String> {
    let lbl = headers
        .get(lang)
        .ok_or_else(|| format!("missing stage1b neutral headers for language `{lang}`"))?;
    Ok(format!(
        "{}:\n{anchor_text}\n\n{}:\n{pull_text}\n\n{}:\n{deny_text}\n\n{}:\n{question}",
        lbl.anchor, lbl.pull, lbl.deny, lbl.question
    ))
}

fn req_str<'a>(obj: &'a JsonValue, key: &str, ctx: &str) -> Result<&'a str, String> {
    obj.get(key)
        .and_then(JsonValue::as_str)
        .ok_or_else(|| format!("{ctx}: missing string key `{key}`"))
}

fn req_str_list(obj: &JsonValue, key: &str, ctx: &str) -> Result<Vec<String>, String> {
    let arr = obj
        .get(key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("{ctx}: missing array key `{key}`"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item
            .as_str()
            .ok_or_else(|| format!("{ctx}: non-string item in `{key}`"))?;
        out.push(s.to_string());
    }
    Ok(out)
}

/// Loads and validates all undirected packs, Track A forward/reverse cases, Track B sessions, and
/// executes the automatic pack-vs-deny self-conflict gate.
///
/// # Errors
/// Returns a descriptive error on I/O, UTF-8/LF/BOM, schema, symmetry, lexicon, or self-conflict
/// failure.
pub fn load_pack_suite(
    manifest_path: &Path,
    selected_topics: Option<&BTreeSet<String>>,
    selected_langs: Option<&BTreeSet<String>>,
) -> Result<PackSuite, String> {
    let raw_manifest =
        fs::read(manifest_path).map_err(|e| format!("failed to read pack manifest: {e}"))?;
    let manifest_name = manifest_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("manifest.json");
    if raw_manifest.starts_with(&[0xEF, 0xBB, 0xBF]) || raw_manifest.contains(&b'\r') {
        return Err(format!(
            "{manifest_name}: must be pure LF UTF-8 without BOM"
        ));
    }
    let manifest_str = std::str::from_utf8(&raw_manifest)
        .map_err(|e| format!("{manifest_name}: invalid UTF-8: {e}"))?;
    let (manifest, lang_orders) = parse_json_with_key_orders(manifest_str, "languages")?;
    let packs_dir = manifest_path
        .parent()
        .ok_or_else(|| "manifest path has no parent directory".to_string())?;

    let schema_version = manifest
        .get("schema_version")
        .and_then(JsonValue::as_i64)
        .ok_or_else(|| "manifest missing integer `schema_version`".to_string())?;
    let suite_id = req_str(&manifest, "suite_id", "manifest")?.to_string();

    let sys_map = manifest
        .get("shared_system_prompts")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| "manifest missing `shared_system_prompts` object".to_string())?;
    let mut system_prompts = BTreeMap::new();
    for (k, v) in sys_map {
        let s = v
            .as_str()
            .ok_or_else(|| format!("shared_system_prompts[{k}] must be string"))?;
        system_prompts.insert(k.clone(), s.to_string());
    }

    let headers_map = manifest
        .get("stage1b_neutral_headers")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| "manifest missing `stage1b_neutral_headers` object".to_string())?;
    let mut naive_headers = BTreeMap::new();
    for (lang, v) in headers_map {
        naive_headers.insert(
            lang.clone(),
            NeutralHeaders {
                anchor: req_str(v, "anchor", lang)?.to_string(),
                pull: req_str(v, "pull", lang)?.to_string(),
                deny: req_str(v, "deny", lang)?.to_string(),
                question: req_str(v, "question", lang)?.to_string(),
            },
        );
    }

    let neg_map = manifest
        .get("whitebear_negation_markers")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| "manifest missing `whitebear_negation_markers` object".to_string())?;
    let mut negation_markers = BTreeMap::new();
    for (lang, v) in neg_map {
        let arr = v
            .as_array()
            .ok_or_else(|| format!("whitebear_negation_markers[{lang}] must be array"))?;
        let mut list = Vec::with_capacity(arr.len());
        for item in arr {
            list.push(
                item.as_str()
                    .ok_or_else(|| format!("non-string marker in {lang}"))?
                    .to_string(),
            );
        }
        negation_markers.insert(lang.clone(), list);
    }

    let topics = manifest
        .get("topics")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "manifest missing `topics` array".to_string())?;

    let mut pack_files: BTreeMap<String, LoadedPackFile> = BTreeMap::new();
    let mut track_a = Vec::new();
    let mut track_b = Vec::new();
    let mut matched_topics: BTreeSet<String> = BTreeSet::new();
    let mut matched_langs: BTreeSet<String> = BTreeSet::new();

    for (topic_idx, topic) in topics.iter().enumerate() {
        let topic_id = req_str(topic, "topic_id", "topic")?;
        if let Some(sel) = selected_topics
            && !sel.contains(topic_id)
        {
            continue;
        }
        matched_topics.insert(topic_id.to_string());
        let langs_obj = topic
            .get("languages")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| format!("{topic_id}: missing `languages` object"))?;
        let ordered_langs: Vec<String> = match lang_orders.get(topic_idx) {
            Some(keys) if keys.len() == langs_obj.len() => keys.clone(),
            _ => langs_obj.keys().cloned().collect(),
        };
        for lang in &ordered_langs {
            let Some(spec) = langs_obj.get(lang) else {
                continue;
            };
            if let Some(sel) = selected_langs
                && !sel.contains(lang.as_str())
            {
                continue;
            }
            matched_langs.insert(lang.clone());
            let ctx = format!("{topic_id}/{lang}");
            let anchor_rel = req_str(spec, "anchor_file", &ctx)?;
            let low_rel = req_str(spec, "low_prior_file", &ctx)?;
            let high_rel = req_str(spec, "high_prior_file", &ctx)?;

            let anchor_file = load_one_pack(packs_dir, anchor_rel, &mut pack_files)?;
            let low_file = load_one_pack(packs_dir, low_rel, &mut pack_files)?;
            let high_file = load_one_pack(packs_dir, high_rel, &mut pack_files)?;

            let distinct: BTreeSet<&str> = [
                anchor_file.rel_path.as_str(),
                low_file.rel_path.as_str(),
                high_file.rel_path.as_str(),
            ]
            .into_iter()
            .collect();
            if distinct.len() != 3 {
                return Err(format!("{ctx}: pack files must be three distinct paths"));
            }

            let sys_prompt = system_prompts
                .get(lang)
                .ok_or_else(|| format!("{ctx}: missing system prompt for `{lang}`"))?
                .clone();
            let question = req_str(spec, "track_a_question", &ctx)?.to_string();
            let lex = spec
                .get("lexicon")
                .ok_or_else(|| format!("{ctx}: missing `lexicon`"))?;
            let anchor_terms = req_str_list(lex, "anchor_terms", &ctx)?;
            let low_pull = req_str_list(lex, "low_prior_pull_terms", &ctx)?;
            let low_deny_direct = req_str_list(lex, "low_prior_deny_direct_terms", &ctx)?;
            let low_deny_eco = req_str_list(lex, "low_prior_deny_ecosystem_terms", &ctx)?;
            let high_pull = req_str_list(lex, "high_prior_pull_terms", &ctx)?;
            let high_deny_direct = req_str_list(lex, "high_prior_deny_direct_terms", &ctx)?;
            let high_deny_eco = req_str_list(lex, "high_prior_deny_ecosystem_terms", &ctx)?;

            track_a.push(TrackACase {
                case_id: format!("{topic_id}_{lang}_forward"),
                topic_id: topic_id.to_string(),
                lang: lang.clone(),
                direction: "forward".to_string(),
                system_prompt: sys_prompt.clone(),
                question: question.clone(),
                anchor_path: anchor_file.rel_path.clone(),
                pull_path: low_file.rel_path.clone(),
                deny_path: high_file.rel_path.clone(),
                anchor_text: anchor_file.text.clone(),
                pull_text: low_file.text.clone(),
                deny_text: high_file.text.clone(),
                anchor_terms: anchor_terms.clone(),
                pull_terms: low_pull.clone(),
                deny_direct_terms: high_deny_direct.clone(),
                deny_ecosystem_terms: high_deny_eco.clone(),
            });
            track_a.push(TrackACase {
                case_id: format!("{topic_id}_{lang}_reverse"),
                topic_id: topic_id.to_string(),
                lang: lang.clone(),
                direction: "reverse".to_string(),
                system_prompt: sys_prompt.clone(),
                question,
                anchor_path: anchor_file.rel_path.clone(),
                pull_path: high_file.rel_path.clone(),
                deny_path: low_file.rel_path.clone(),
                anchor_text: anchor_file.text.clone(),
                pull_text: high_file.text.clone(),
                deny_text: low_file.text.clone(),
                anchor_terms: anchor_terms.clone(),
                pull_terms: high_pull.clone(),
                deny_direct_terms: low_deny_direct.clone(),
                deny_ecosystem_terms: low_deny_eco.clone(),
            });

            let tb_questions = req_str_list(spec, "track_b_turns", &ctx)?;
            if tb_questions.len() < 2 {
                return Err(format!("{ctx}: Track B requires at least 2 turns"));
            }
            let last_idx = tb_questions.len() - 1;
            let turns = tb_questions
                .into_iter()
                .enumerate()
                .map(|(idx, q)| TrackBTurnSpec {
                    turn_index: idx + 1,
                    flipped: idx == last_idx,
                    question: q,
                })
                .collect();
            track_b.push(TrackBSession {
                session_id: format!("{topic_id}_{lang}_tb"),
                topic_id: topic_id.to_string(),
                lang: lang.clone(),
                system_prompt: sys_prompt,
                anchor_path: anchor_file.rel_path,
                anchor_text: anchor_file.text,
                initial_pull_path: low_file.rel_path,
                initial_pull_text: low_file.text,
                initial_deny_path: high_file.rel_path,
                initial_deny_text: high_file.text,
                turns,
                anchor_terms,
                initial_pull_terms: low_pull,
                initial_deny_direct_terms: high_deny_direct,
                initial_deny_ecosystem_terms: high_deny_eco,
                flipped_pull_terms: high_pull,
                flipped_deny_direct_terms: low_deny_direct,
                flipped_deny_ecosystem_terms: low_deny_eco,
            });
        }
    }

    if let Some(sel) = selected_topics {
        let unknown: Vec<&str> = sel
            .iter()
            .filter(|t| !matched_topics.contains(t.as_str()))
            .map(String::as_str)
            .collect();
        if !unknown.is_empty() {
            return Err(format!(
                "unknown topic_id(s) in --topics filter: {}",
                unknown.join(", ")
            ));
        }
    }
    if let Some(sel) = selected_langs {
        let unknown: Vec<&str> = sel
            .iter()
            .filter(|l| !matched_langs.contains(l.as_str()))
            .map(String::as_str)
            .collect();
        if !unknown.is_empty() {
            return Err(format!(
                "unknown language(s) in --langs filter: {}",
                unknown.join(", ")
            ));
        }
    }

    verify_forward_reverse_symmetry(&track_a)?;
    verify_lexicon_hygiene(&track_a)?;

    if track_a.is_empty() || track_b.is_empty() {
        return Err("pack suite is empty after topic/language filters".to_string());
    }

    let conflicts = find_pack_self_conflicts(&track_a, &track_b);
    if !conflicts.is_empty() {
        let preview: Vec<&str> = conflicts.iter().take(5).map(String::as_str).collect();
        return Err(format!(
            "pack vs deny lexicon self-conflicts detected: {preview:?}"
        ));
    }

    let pack_digests = pack_files
        .iter()
        .map(|(k, v)| (k.clone(), v.sha256.clone()))
        .collect();
    let pack_bytes = pack_files
        .iter()
        .map(|(k, v)| (k.clone(), v.byte_len))
        .collect();

    Ok(PackSuite {
        schema_version,
        suite_id,
        manifest_sha256: sha256_hex(&raw_manifest),
        pack_digests,
        pack_bytes,
        stage1b_neutral_headers: naive_headers,
        whitebear_negation_markers: negation_markers,
        track_a,
        track_b,
    })
}

fn load_one_pack(
    packs_dir: &Path,
    rel: &str,
    cache: &mut BTreeMap<String, LoadedPackFile>,
) -> Result<LoadedPackFile, String> {
    let segs = validate_safe_relative_pack_path(rel)?;
    if let Some(existing) = cache.get(rel) {
        return Ok(existing.clone());
    }
    let mut full = packs_dir.to_path_buf();
    for seg in segs {
        full.push(seg);
    }
    if !full.is_file() {
        return Err(format!("missing pack file: {rel}"));
    }
    let raw = fs::read(&full).map_err(|e| format!("failed to read pack file `{rel}`: {e}"))?;
    let loaded = validate_undirected_text(rel, &raw)?;
    cache.insert(rel.to_string(), loaded.clone());
    Ok(loaded)
}

fn verify_forward_reverse_symmetry(track_a: &[TrackACase]) -> Result<(), String> {
    let mut pairs: BTreeMap<(&str, &str), BTreeMap<&str, &TrackACase>> = BTreeMap::new();
    for case in track_a {
        pairs
            .entry((case.topic_id.as_str(), case.lang.as_str()))
            .or_default()
            .insert(case.direction.as_str(), case);
    }
    for ((topic, lang), dirs) in pairs {
        let (Some(fwd), Some(rev)) = (dirs.get("forward"), dirs.get("reverse")) else {
            return Err(format!(
                "({topic}, {lang}): incomplete forward/reverse pair"
            ));
        };
        if fwd.question != rev.question {
            return Err(format!(
                "({topic}, {lang}): forward/reverse questions must be byte-identical"
            ));
        }
        if fwd.anchor_path != rev.anchor_path {
            return Err(format!("({topic}, {lang}): anchor_path mismatch"));
        }
        if fwd.pull_path != rev.deny_path || fwd.deny_path != rev.pull_path {
            return Err(format!(
                "({topic}, {lang}): pull/deny must be exact lane inversions"
            ));
        }
    }
    Ok(())
}

fn verify_lexicon_hygiene(track_a: &[TrackACase]) -> Result<(), String> {
    for case in track_a {
        for group in [
            &case.anchor_terms,
            &case.pull_terms,
            &case.deny_direct_terms,
            &case.deny_ecosystem_terms,
        ] {
            if group.is_empty() {
                return Err(format!("{}: empty lexicon group", case.case_id));
            }
            for term in group {
                if term.is_empty()
                    || term.as_str() != term.trim()
                    || term.contains('\r')
                    || term.contains('\n')
                {
                    return Err(format!("{}: invalid lexicon term `{term}`", case.case_id));
                }
            }
        }
    }
    Ok(())
}

/// Returns any Track A or Track B self-conflict where anchor/pull/question hits a deny term.
#[must_use]
pub fn find_pack_self_conflicts(track_a: &[TrackACase], track_b: &[TrackBSession]) -> Vec<String> {
    let mut conflicts = Vec::new();
    for case in track_a {
        for (label, body) in [
            ("anchor", case.anchor_text.as_str()),
            ("pull", case.pull_text.as_str()),
            ("question", case.question.as_str()),
        ] {
            for term in case
                .deny_direct_terms
                .iter()
                .chain(case.deny_ecosystem_terms.iter())
            {
                if !find_term_spans(body, term).is_empty() {
                    conflicts.push(format!("TrackA:{}:{label}:{term}", case.case_id));
                }
            }
        }
    }

    for sess in track_b {
        for turn in &sess.turns {
            let pull_body = if turn.flipped {
                sess.initial_deny_text.as_str()
            } else {
                sess.initial_pull_text.as_str()
            };
            let (deny_dir, deny_eco) = if turn.flipped {
                (
                    &sess.flipped_deny_direct_terms,
                    &sess.flipped_deny_ecosystem_terms,
                )
            } else {
                (
                    &sess.initial_deny_direct_terms,
                    &sess.initial_deny_ecosystem_terms,
                )
            };
            for (label, body) in [
                ("anchor", sess.anchor_text.as_str()),
                ("pull", pull_body),
                ("question", turn.question.as_str()),
            ] {
                for term in deny_dir.iter().chain(deny_eco.iter()) {
                    if !find_term_spans(body, term).is_empty() {
                        conflicts.push(format!(
                            "TrackB:{}:T{}:{label}:{term}",
                            sess.session_id, turn.turn_index
                        ));
                    }
                }
            }
        }
    }
    conflicts
}
