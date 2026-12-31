// name: tools/bench/src/runner_config.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Configuration parsing, flag validation, server phase planning, managed acquisition manifest
//! loading, and UTC/resource formatting helpers for [`crate::runner`].

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use liminika_kit::{EnvironmentCliOverrides, EvaluationTier, HostResourceSample};

use crate::json::{JsonValue, parse_json};
use crate::provenance::{extract_safe_basename, is_permissive_license};
use crate::session::compute_timeout_contract;
use crate::sidecar::LoopbackEndpoint;
use crate::track_c::TrackCSpec;

pub(crate) const BENCH_SCHEMA_VERSION: i64 = 1;
pub(crate) const DEFAULT_CTX_SIZE: u32 = 8_192;
pub(crate) const DEFAULT_MAX_TOKENS: u32 = 160;
pub(crate) const DEFAULT_SEED: u32 = 42;
pub(crate) const DEFAULT_TEMP_MILLI: u32 = 0;
pub(crate) const DEFAULT_GPU_LAYERS: u32 = 99;
pub(crate) const DEFAULT_TURN_TIMEOUT_SEC: f64 = 90.0;

/// Typed configuration for `liminika-bench run`.
#[derive(Debug, Clone)]
pub struct LiveRunConfig {
    /// Execution mode (`"dev"`, `"eval"`, or `"diag"`).
    pub mode: String,
    /// Track selection (`"a"`, `"b"`, `"ab"`, `"c1"`, `"c2"`, or `"all"`).
    pub track: String,
    /// Evaluation tier (`"base_vanilla"` or `"full_stack"`).
    pub evaluation_tier: String,
    /// When `true`, adds the opt-in `2_arb` arbiter comparison stage in Track A/B.
    pub enable_arbiter_stage: bool,
    /// Explicit `top_logprobs` used strictly for `2_arb` (`0` or `5`).
    pub arbiter_top_logprobs: u8,
    /// When `true`, resumes Track C-Base stages from atomic NDJSON checkpoints.
    pub resume: bool,
    /// Explicit single-segment run identifier (required when `resume == true`).
    pub run_id: Option<String>,
    /// Explicit output root override (`--output-dir`).
    pub output_dir: Option<String>,
    /// Optional comma-separated model filter (or logical alias list under `--endpoint`).
    pub models: Option<String>,
    /// Optional comma-separated topic filter for Track A/B.
    pub topics: Option<String>,
    /// Optional comma-separated language filter (`ja,en`) for Track A/B.
    pub langs: Option<String>,
    /// Maximum output tokens per turn.
    pub max_tokens: u32,
    /// Deterministic RNG seed.
    pub seed: u32,
    /// Integer temperature in thousandths.
    pub temperature_milli: u32,
    /// Optional explicit `n_ctx` override across all phases.
    pub ctx_size: Option<u32>,
    /// GPU layer offload count passed to managed sidecar launches.
    pub gpu_layers: u32,
    /// Per-turn deadline in seconds.
    pub turn_timeout_sec: f64,
    /// Path (relative to repo root or absolute) to `acquisition_manifest.json`.
    pub acquisition_manifest: PathBuf,
    /// Path (relative to repo root or absolute) to `tools/bench/packs/manifest.json`.
    pub pack_manifest: PathBuf,
    /// Path (relative to repo root or absolute) to `tools/bench/packs/track_c_base.json`.
    pub track_c_manifest: PathBuf,
    /// Optional already-running strict numeric loopback endpoint (`127.0.0.1:PORT` / `[::1]:PORT`).
    pub endpoint: Option<String>,
    /// Direct `LMNK_*` / `lmnk.conf` CLI overrides forwarded to `liminika-kit::environment`.
    pub env_overrides: EnvironmentCliOverrides,
    /// Optional repository root override (primarily for deterministic integration tests).
    pub repo_root_override: Option<PathBuf>,
    /// Optional extra sensitive tokens checked by `audit_pii_free` alongside host env tokens.
    pub extra_pii_tokens: Vec<String>,
}

impl Default for LiveRunConfig {
    fn default() -> Self {
        Self {
            mode: "dev".to_string(),
            track: "ab".to_string(),
            evaluation_tier: "base_vanilla".to_string(),
            enable_arbiter_stage: false,
            arbiter_top_logprobs: 5,
            resume: false,
            run_id: None,
            output_dir: None,
            models: None,
            topics: None,
            langs: None,
            max_tokens: DEFAULT_MAX_TOKENS,
            seed: DEFAULT_SEED,
            temperature_milli: DEFAULT_TEMP_MILLI,
            ctx_size: None,
            gpu_layers: DEFAULT_GPU_LAYERS,
            turn_timeout_sec: DEFAULT_TURN_TIMEOUT_SEC,
            acquisition_manifest: PathBuf::from(".scratch/tools/acquisition_manifest.json"),
            pack_manifest: PathBuf::from("tools/bench/packs/manifest.json"),
            track_c_manifest: PathBuf::from("tools/bench/packs/track_c_base.json"),
            endpoint: None,
            env_overrides: EnvironmentCliOverrides::default(),
            repo_root_override: None,
            extra_pii_tokens: Vec::new(),
        }
    }
}

/// Parses CLI flags for `liminika-bench run` fail-closed.
///
/// # Errors
/// Returns an error on unknown flags, missing values, or invalid numeric arguments.
pub fn parse_run_args(args: &[String]) -> Result<LiveRunConfig, String> {
    let mut cfg = LiveRunConfig::default();
    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: &mut usize, name: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for `{name}`"))
        };
        match flag {
            "--mode" => cfg.mode = next_val(&mut i, flag)?,
            "--track" => cfg.track = next_val(&mut i, flag)?,
            "--evaluation-tier" => cfg.evaluation_tier = next_val(&mut i, flag)?,
            "--enable-arbiter-stage" => cfg.enable_arbiter_stage = true,
            "--arbiter-top-logprobs" => {
                cfg.arbiter_top_logprobs = next_val(&mut i, flag)?
                    .parse::<u8>()
                    .map_err(|_| "invalid --arbiter-top-logprobs".to_string())?;
            }
            "--resume" => cfg.resume = true,
            "--run-id" => cfg.run_id = Some(next_val(&mut i, flag)?),
            "--output-dir" => cfg.output_dir = Some(next_val(&mut i, flag)?),
            "--models" => cfg.models = Some(next_val(&mut i, flag)?),
            "--topics" => cfg.topics = Some(next_val(&mut i, flag)?),
            "--langs" => cfg.langs = Some(next_val(&mut i, flag)?),
            "--max-tokens" => {
                cfg.max_tokens = next_val(&mut i, flag)?
                    .parse::<u32>()
                    .map_err(|_| "invalid --max-tokens".to_string())?;
            }
            "--seed" => {
                cfg.seed = next_val(&mut i, flag)?
                    .parse::<u32>()
                    .map_err(|_| "invalid --seed".to_string())?;
            }
            "--temperature-milli" => {
                cfg.temperature_milli = next_val(&mut i, flag)?
                    .parse::<u32>()
                    .map_err(|_| "invalid --temperature-milli".to_string())?;
            }
            "--ctx-size" => {
                cfg.ctx_size = Some(
                    next_val(&mut i, flag)?
                        .parse::<u32>()
                        .map_err(|_| "invalid --ctx-size".to_string())?,
                );
            }
            "--gpu-layers" => {
                cfg.gpu_layers = next_val(&mut i, flag)?
                    .parse::<u32>()
                    .map_err(|_| "invalid --gpu-layers".to_string())?;
            }
            "--turn-timeout-sec" => {
                cfg.turn_timeout_sec = next_val(&mut i, flag)?
                    .parse::<f64>()
                    .map_err(|_| "invalid --turn-timeout-sec".to_string())?;
            }
            "--acquisition-manifest" => {
                cfg.acquisition_manifest = PathBuf::from(next_val(&mut i, flag)?);
            }
            "--pack-manifest" => cfg.pack_manifest = PathBuf::from(next_val(&mut i, flag)?),
            "--track-c-manifest" => cfg.track_c_manifest = PathBuf::from(next_val(&mut i, flag)?),
            "--endpoint" => cfg.endpoint = Some(next_val(&mut i, flag)?),
            "--config" => cfg.env_overrides.config_path = Some(next_val(&mut i, flag)?),
            "--home-dir" => cfg.env_overrides.home_dir = Some(next_val(&mut i, flag)?),
            "--data-dir" => cfg.env_overrides.data_dir = Some(next_val(&mut i, flag)?),
            "--state-dir" => cfg.env_overrides.state_dir = Some(next_val(&mut i, flag)?),
            "--models-dir" => cfg.env_overrides.models_dir = Some(next_val(&mut i, flag)?),
            "--model-path" => cfg.env_overrides.model_path = Some(next_val(&mut i, flag)?),
            "--inference-bin" => cfg.env_overrides.inference_bin = Some(next_val(&mut i, flag)?),
            other => return Err(format!("unknown run flag `{other}`")),
        }
        i += 1;
    }
    Ok(cfg)
}

pub(crate) fn parse_csv_filter(
    raw: Option<&str>,
    flag_name: &str,
) -> Result<Option<BTreeSet<String>>, String> {
    let Some(text) = raw else {
        return Ok(None);
    };
    let set: BTreeSet<String> = text
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    if set.is_empty() {
        return Err(format!(
            "{flag_name} must contain at least one non-empty item"
        ));
    }
    Ok(Some(set))
}

const MAX_TEMPERATURE_MILLI: u32 = 2_000;

fn validate_safe_model_id(model_id: &str, source: &str) -> Result<(), String> {
    if extract_safe_basename(model_id).as_deref() != Some(model_id)
        || model_id.contains('/')
        || model_id.contains('\\')
    {
        return Err(format!(
            "{source} model_id must be a single safe filename segment without separators"
        ));
    }
    Ok(())
}

/// Validates CLI flag combinations fail-closed before launching any sidecar or workload.
///
/// # Errors
/// Returns an error on unsupported modes/tracks/tiers, contradictory flags, unsafe identifiers,
/// out-of-range numeric bounds, or invalid endpoints.
pub fn validate_run_config(cfg: &LiveRunConfig) -> Result<EvaluationTier, String> {
    if !matches!(cfg.mode.as_str(), "dev" | "eval" | "diag") {
        return Err(format!("unsupported --mode `{}`", cfg.mode));
    }
    if !matches!(cfg.track.as_str(), "a" | "b" | "ab" | "c1" | "c2" | "all") {
        return Err(format!("unsupported --track `{}`", cfg.track));
    }
    let tier = EvaluationTier::parse_ascii_label(&cfg.evaluation_tier)
        .ok_or_else(|| format!("unsupported --evaluation-tier `{}`", cfg.evaluation_tier))?;
    if !matches!(cfg.arbiter_top_logprobs, 0 | 5) {
        return Err("--arbiter-top-logprobs must be 0 or 5".to_string());
    }
    if cfg.temperature_milli > MAX_TEMPERATURE_MILLI {
        return Err(format!(
            "--temperature-milli must be <= {MAX_TEMPERATURE_MILLI}"
        ));
    }
    if cfg.mode == "diag" && cfg.temperature_milli != 0 {
        return Err("--mode diag requires deterministic greedy --temperature-milli 0".to_string());
    }
    if cfg.env_overrides.model_path.is_some() && cfg.models.is_some() {
        return Err("--model-path and --models cannot be combined".to_string());
    }
    if cfg.resume {
        if cfg.run_id.is_none() {
            return Err("--resume requires an explicit --run-id".to_string());
        }
        if cfg.mode == "diag" || !matches!(cfg.track.as_str(), "c1" | "c2") {
            return Err(
                "--resume is supported strictly for Track C-Base (--track c1 or c2 in dev/eval)"
                    .to_string(),
            );
        }
    }
    if let Some(ref rid) = cfg.run_id
        && (extract_safe_basename(rid).as_deref() != Some(rid.as_str())
            || rid.contains('/')
            || rid.contains('\\'))
    {
        return Err(
            "--run-id must be a single safe filename segment without separators".to_string(),
        );
    }
    if cfg.ctx_size == Some(0) {
        return Err("--ctx-size must be > 0".to_string());
    }
    if cfg.max_tokens == 0 {
        return Err("--max-tokens must be > 0".to_string());
    }
    let _ = compute_timeout_contract(cfg.turn_timeout_sec)?;
    if let Some(models) = parse_csv_filter(cfg.models.as_deref(), "--models")? {
        for m in &models {
            validate_safe_model_id(m, "--models")?;
        }
    }
    let _ = parse_csv_filter(cfg.topics.as_deref(), "--topics")?;
    let _ = parse_csv_filter(cfg.langs.as_deref(), "--langs")?;
    if let Some(ref ep) = cfg.endpoint {
        let _ = LoopbackEndpoint::parse(ep)?;
    }
    Ok(tier)
}

pub(crate) fn find_repo_root(override_root: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(root) = override_root {
        return Ok(root.to_path_buf());
    }
    let cwd = env::current_dir().map_err(|e| format!("failed querying cwd: {e}"))?;
    for anc in cwd.ancestors() {
        if anc.join("Cargo.toml").is_file() && anc.join("tools").join("bench").is_dir() {
            return Ok(anc.to_path_buf());
        }
    }
    Err("unable to locate LiminiKa repository root".to_string())
}

fn unix_secs_to_utc_parts(secs: u64) -> (i64, u32, u32, u32, u32, u32) {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = (rem / 3_600) as u32;
    let min = ((rem % 3_600) / 60) as u32;
    let sec = (rem % 60) as u32;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let year = y + i64::from(m <= 2);
    (year, m, d, hour, min, sec)
}

pub(crate) fn utc_now_iso() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let (y, mo, d, h, mi, s) = unix_secs_to_utc_parts(secs);
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}Z")
}

pub(crate) fn utc_run_id(mode: &str) -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let (y, mo, d, h, mi, s) = unix_secs_to_utc_parts(secs);
    format!("{mode}_{y:04}{mo:02}{d:02}T{h:02}{mi:02}{s:02}Z")
}

pub(crate) fn host_sample_to_json(sample: &HostResourceSample) -> JsonValue {
    let mut mem = BTreeMap::new();
    mem.insert(
        "total_mib".to_string(),
        sample
            .host_memory
            .total_mib
            .map_or(JsonValue::Null, |v| JsonValue::Int(v as i64)),
    );
    mem.insert(
        "available_mib".to_string(),
        sample
            .host_memory
            .available_mib
            .map_or(JsonValue::Null, |v| JsonValue::Int(v as i64)),
    );
    mem.insert(
        "used_mib".to_string(),
        sample
            .host_memory
            .used_mib()
            .map_or(JsonValue::Null, |v| JsonValue::Int(v as i64)),
    );

    let mut dev = BTreeMap::new();
    dev.insert(
        "free_mib".to_string(),
        sample
            .device_memory
            .free_mib
            .map_or(JsonValue::Null, |v| JsonValue::Int(v as i64)),
    );
    dev.insert(
        "total_mib".to_string(),
        sample
            .device_memory
            .total_mib
            .map_or(JsonValue::Null, |v| JsonValue::Int(v as i64)),
    );
    dev.insert(
        "used_mib".to_string(),
        sample
            .device_memory
            .used_mib()
            .map_or(JsonValue::Null, |v| JsonValue::Int(v as i64)),
    );
    dev.insert(
        "headroom_q7".to_string(),
        sample
            .device_mem_headroom_q7()
            .map_or(JsonValue::Null, |v| JsonValue::Int(i64::from(v))),
    );

    let mut out = BTreeMap::new();
    out.insert("host_memory".to_string(), JsonValue::Object(mem));
    out.insert("device_memory".to_string(), JsonValue::Object(dev));
    out.insert(
        "host_temp_c".to_string(),
        sample
            .host_temp_c
            .map_or(JsonValue::Null, |v| JsonValue::Int(i64::from(v))),
    );
    JsonValue::Object(out)
}

#[derive(Debug, Clone)]
pub(crate) struct ServerPhasePlan {
    pub(crate) label: String,
    pub(crate) tracks: Vec<String>,
    pub(crate) ctx_size: Option<u32>,
    pub(crate) run_a: bool,
    pub(crate) run_b: bool,
    pub(crate) run_c1: bool,
    pub(crate) run_c2: bool,
}

pub(crate) fn extract_props_n_ctx(props: &JsonValue) -> Option<u32> {
    let raw = props
        .get("default_generation_settings")
        .and_then(|d| d.get("n_ctx"))
        .and_then(JsonValue::as_u64)?;
    let ctx = u32::try_from(raw).ok()?;
    (ctx > 0).then_some(ctx)
}

fn resolve_track_ctx(track: &str, cli_ctx: Option<u32>, tc_spec: Option<&TrackCSpec>) -> u32 {
    if let Some(c) = cli_ctx {
        return c;
    }
    match (track, tc_spec) {
        ("c1", Some(spec)) => spec.tier1_n_ctx as u32,
        ("c2", Some(spec)) => spec.tier2_n_ctx as u32,
        _ => DEFAULT_CTX_SIZE,
    }
}

pub(crate) fn plan_server_phases(
    mode: &str,
    track: &str,
    cli_ctx: Option<u32>,
    tc_spec: Option<&TrackCSpec>,
    is_external_endpoint: bool,
) -> (Vec<ServerPhasePlan>, BTreeMap<String, Option<u32>>) {
    let mut ctx_map: BTreeMap<String, Option<u32>> = BTreeMap::new();
    if mode == "diag" {
        let ctx = if is_external_endpoint {
            cli_ctx
        } else {
            Some(resolve_track_ctx("diag", cli_ctx, tc_spec))
        };
        ctx_map.insert("diag".to_string(), ctx);
        return (
            vec![ServerPhasePlan {
                label: "diag".to_string(),
                tracks: vec!["diag".to_string()],
                ctx_size: ctx,
                run_a: false,
                run_b: false,
                run_c1: false,
                run_c2: false,
            }],
            ctx_map,
        );
    }

    let mut wanted = Vec::new();
    match track {
        "a" => wanted.push("a"),
        "b" => wanted.push("b"),
        "ab" => wanted.push("ab"),
        "c1" => wanted.push("c1"),
        "c2" => wanted.push("c2"),
        _ => {
            wanted.push("ab");
            wanted.push("c1");
            wanted.push("c2");
        }
    }

    if is_external_endpoint {
        for &tk in &wanted {
            ctx_map.insert(tk.to_string(), cli_ctx);
        }
        let phase = ServerPhasePlan {
            label: wanted.join("+"),
            tracks: wanted.iter().map(|&s| s.to_string()).collect(),
            ctx_size: cli_ctx,
            run_a: wanted.iter().any(|&tk| matches!(tk, "a" | "ab")),
            run_b: wanted.iter().any(|&tk| matches!(tk, "b" | "ab")),
            run_c1: wanted.contains(&"c1"),
            run_c2: wanted.contains(&"c2"),
        };
        return (vec![phase], ctx_map);
    }

    let mut phases: Vec<ServerPhasePlan> = Vec::new();
    for tk in wanted {
        let ctx = resolve_track_ctx(tk, cli_ctx, tc_spec);
        ctx_map.insert(tk.to_string(), Some(ctx));
        let run_a = matches!(tk, "a" | "ab");
        let run_b = matches!(tk, "b" | "ab");
        let run_c1 = tk == "c1";
        let run_c2 = tk == "c2";
        if let Some(last) = phases.last_mut()
            && last.ctx_size == Some(ctx)
        {
            last.label = format!("{}+{tk}", last.label);
            last.tracks.push(tk.to_string());
            last.run_a |= run_a;
            last.run_b |= run_b;
            last.run_c1 |= run_c1;
            last.run_c2 |= run_c2;
        } else {
            phases.push(ServerPhasePlan {
                label: tk.to_string(),
                tracks: vec![tk.to_string()],
                ctx_size: Some(ctx),
                run_a,
                run_b,
                run_c1,
                run_c2,
            });
        }
    }
    (phases, ctx_map)
}

#[derive(Debug, Clone)]
pub(crate) struct ModelRunTarget {
    pub(crate) model_id: String,
    pub(crate) model_file: Option<PathBuf>,
    pub(crate) provenance: JsonValue,
}

pub(crate) fn resolve_path_relative_to_repo(repo_root: &Path, p: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        repo_root.join(p)
    }
}

pub(crate) fn default_inference_bin_rel() -> &'static str {
    if cfg!(windows) {
        ".scratch/tools/llama-cpp/llama-server.exe"
    } else {
        ".scratch/tools/llama-cpp/llama-server"
    }
}

pub(crate) fn load_managed_targets(
    acq_path: &Path,
    models_dir: Option<&Path>,
    explicit_model_path: Option<&Path>,
    selected_models: Option<&BTreeSet<String>>,
) -> Result<(JsonValue, Vec<ModelRunTarget>), String> {
    let raw = fs::read_to_string(acq_path)
        .map_err(|e| format!("failed reading acquisition manifest: {e}"))?;
    let data = parse_json(&raw)?;
    let engine = data
        .get("engine")
        .ok_or_else(|| "acquisition manifest missing `engine`".to_string())?;
    let eng_lic = engine
        .get("license")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    if !is_permissive_license(eng_lic) {
        return Err(format!(
            "engine license not in Positive-Only allowlist: {eng_lic}"
        ));
    }

    let entries = data
        .get("models")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "acquisition manifest missing `models` array".to_string())?;

    let build_target = |entry: &JsonValue, file_path: PathBuf| -> Result<ModelRunTarget, String> {
        let model_id = entry
            .get("model_id")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| "acquisition model entry missing `model_id`".to_string())?
            .to_string();
        validate_safe_model_id(&model_id, "acquisition manifest")?;
        let lic = entry
            .get("license")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        if !is_permissive_license(lic) {
            return Err(format!("model `{model_id}` license is not permissive"));
        }
        let mut prov = BTreeMap::new();
        for key in [
            "model_id",
            "repo",
            "base_model",
            "revision",
            "license",
            "size_bytes",
            "sha256",
        ] {
            prov.insert(
                key.to_string(),
                entry.get(key).cloned().unwrap_or(JsonValue::Null),
            );
        }
        let fname = extract_safe_basename(&file_path.to_string_lossy())
            .unwrap_or_else(|| "<model>".to_string());
        prov.insert("model_filename".to_string(), JsonValue::Str(fname));
        Ok(ModelRunTarget {
            model_id,
            model_file: Some(file_path),
            provenance: JsonValue::Object(prov),
        })
    };

    let mut targets = Vec::new();
    if let Some(explicit) = explicit_model_path {
        let explicit_name =
            extract_safe_basename(&explicit.to_string_lossy()).ok_or_else(|| {
                "explicit --model-path must terminate in a valid filename".to_string()
            })?;
        if !explicit.is_file() {
            return Err(format!("explicit model file missing: {explicit_name}"));
        }
        let matched = entries
            .iter()
            .find(|e| {
                e.get("path")
                    .and_then(JsonValue::as_str)
                    .and_then(extract_safe_basename)
                    .as_deref()
                    == Some(explicit_name.as_str())
            })
            .ok_or_else(|| {
                format!(
                    "explicit model `{explicit_name}` is not registered in acquisition_manifest.json"
                )
            })?;
        targets.push(build_target(matched, explicit.to_path_buf())?);
    } else {
        let mdir = models_dir
            .ok_or_else(|| "models_dir is required when --model-path is not set".to_string())?;
        let mut matched_ids = BTreeSet::new();
        for entry in entries {
            let mid = entry
                .get("model_id")
                .and_then(JsonValue::as_str)
                .unwrap_or("unknown");
            if let Some(filter) = selected_models
                && !filter.contains(mid)
            {
                continue;
            }
            matched_ids.insert(mid.to_string());
            let entry_name = entry
                .get("path")
                .and_then(JsonValue::as_str)
                .and_then(extract_safe_basename)
                .ok_or_else(|| format!("invalid model path in manifest for `{mid}`"))?;
            let full = mdir.join(&entry_name);
            if !full.is_file() {
                return Err(format!(
                    "model file missing in resolved models_dir: {entry_name}"
                ));
            }
            targets.push(build_target(entry, full)?);
        }
        if let Some(filter) = selected_models {
            let unknown: Vec<&str> = filter
                .iter()
                .filter(|id| !matched_ids.contains(id.as_str()))
                .map(String::as_str)
                .collect();
            if !unknown.is_empty() {
                return Err(format!(
                    "unknown model_id(s) in --models filter: {}",
                    unknown.join(", ")
                ));
            }
        }
        if targets.is_empty() {
            return Err("no models selected from acquisition manifest".to_string());
        }
    }
    Ok((engine.clone(), targets))
}
