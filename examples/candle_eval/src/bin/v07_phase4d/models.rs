// name: examples/candle_eval/src/bin/v07_phase4d/models.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Unified real-GPU model backend, VRAM telemetry sampler, and deterministic scoring helpers for
//! real-GPU RTX 4070 end-to-end validation (`Phi-4-mini Q4_K_M` and `Ministral-3-3B Q4_K`).

#[path = "../v07_ministral/model.rs"]
mod ministral;
#[path = "../v07_smoke/model.rs"]
mod phi4;

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant};

use candle_core::Device;
use liminika_adapter::llm::{
    BakeConfig, FNV1A64_OFFSET, PrebakeArtifact, PrebakeFingerprint, RopeGeometry, SigMatchPolicy,
    SimHashMode, active_layers_mask, bake_from_probes, composed_vector_phase_deltas_rad,
    default_startup_prior_probes, fnv1a64_update,
};
use liminika_core::ComposedVector64;
use liminika_liminal::Q15_UNIT;
use tokenizers::Tokenizer;

const STEER_MAX_RAD: f32 = 0.12;
const MODEL_HASH_HEAD_BYTES: usize = 65_536;
const MODEL_HASH_TAIL_BYTES: usize = 4_096;

/// Supported real-GPU LLM backends for full-stack validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    /// `Phi-4-mini-instruct` (`Q4_K_M` GGUF, 32 layers, 24 Q heads, `rotary_dim = 96`).
    Phi4,
    /// `Ministral-3-3B-Instruct-2512` (safe on-the-fly `Q4_K`, 26 layers, 32 Q heads, YaRN).
    Ministral,
}

impl ModelKind {
    /// Short lowercase CLI/directory identifier.
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Phi4 => "phi4",
            Self::Ministral => "ministral",
        }
    }

    /// Human-readable display label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Phi4 => "Phi-4-mini Q4_K_M",
            Self::Ministral => "Ministral-3-3B Q4_K",
        }
    }

    /// RoPE geometry shared by CPU reference and GPU kernels.
    pub const fn geometry(self) -> RopeGeometry {
        match self {
            Self::Phi4 => phi4::phi4_geometry(),
            Self::Ministral => ministral::ministral3_geometry(),
        }
    }
}

/// Macro pooled activation paired with content-span micro token activations.
pub type MacroMicroPair = (Vec<f32>, Vec<Vec<f32>>);

/// Unified greedy generation output across both model backends.
#[derive(Debug, Clone)]
pub struct GenOutput {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub ttft_ms: f64,
    pub tok_per_s: f64,
    pub wall_ms: f64,
    pub first_logits: Option<Vec<f32>>,
}

/// Combined per-PID and board-level GPU VRAM measurement from `nvidia-smi`.
#[derive(Debug, Clone, Copy)]
pub struct VramSample {
    /// Process ID queried against `--query-compute-apps`.
    pub pid: u32,
    /// Numeric per-PID VRAM in MiB when supported by driver mode (TCC / Linux).
    pub pid_mib: Option<u64>,
    /// `true` when `--query-compute-apps` listed this PID with `[N/A]` (Windows WDDM behavior).
    pub pid_reported_na: bool,
    /// 3-sample median board-wide `memory.used` in MiB.
    pub gpu_used_median_mib: u64,
    /// Minimum board-wide `memory.used` across the 3 samples in MiB.
    pub gpu_used_min_mib: u64,
    /// Maximum board-wide `memory.used` across the 3 samples in MiB.
    pub gpu_used_max_mib: u64,
    /// Total GPU VRAM capacity in MiB.
    pub gpu_total_mib: u64,
    /// Board-wide VRAM load normalized to `Q0.15`.
    pub load_q15: u16,
}

impl VramSample {
    /// Formats per-PID status concisely for reports.
    pub fn pid_summary(&self) -> String {
        match (self.pid_mib, self.pid_reported_na) {
            (Some(mib), _) => format!("{mib} MiB (pid={})", self.pid),
            (None, true) => format!("[N/A:WDDM] (pid={})", self.pid),
            (None, false) => format!("[unlisted] (pid={})", self.pid),
        }
    }
}

/// Samples both per-PID compute VRAM and a 3-sample median of GPU-wide VRAM via `nvidia-smi`.
pub fn sample_vram_metrics() -> VramSample {
    let pid = std::process::id();
    let (pid_mib, pid_reported_na) = query_pid_vram_mib(pid);
    let mut readings: Vec<(u64, u64)> = Vec::with_capacity(3);
    for idx in 0..3 {
        if let Some(pair) = query_gpu_vram_mib() {
            readings.push(pair);
        }
        if idx < 2 {
            thread::sleep(Duration::from_millis(35));
        }
    }
    if readings.is_empty() {
        return VramSample {
            pid,
            pid_mib,
            pid_reported_na,
            gpu_used_median_mib: 0,
            gpu_used_min_mib: 0,
            gpu_used_max_mib: 0,
            gpu_total_mib: 0,
            load_q15: 0,
        };
    }
    let total = readings[0].1;
    let mut used_vals: Vec<u64> = readings.iter().map(|r| r.0).collect();
    used_vals.sort_unstable();
    let min_v = used_vals[0];
    let max_v = used_vals[used_vals.len() - 1];
    let med_v = used_vals[used_vals.len() / 2];
    let load_q15 = (med_v * u64::from(Q15_UNIT))
        .checked_div(total)
        .map_or(0, |q| q.min(u64::from(Q15_UNIT)) as u16);
    VramSample {
        pid,
        pid_mib,
        pid_reported_na,
        gpu_used_median_mib: med_v,
        gpu_used_min_mib: min_v,
        gpu_used_max_mib: max_v,
        gpu_total_mib: total,
        load_q15,
    }
}

fn query_pid_vram_mib(target_pid: u32) -> (Option<u64>, bool) {
    let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return (None, false);
    };
    if !out.status.success() {
        return (None, false);
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut saw_na = false;
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split(',');
        let Some(pid_str) = parts.next().map(str::trim) else {
            continue;
        };
        let Ok(pid) = pid_str.parse::<u32>() else {
            continue;
        };
        if pid != target_pid {
            continue;
        }
        let mem_str = parts.next().map(str::trim).unwrap_or("");
        if let Ok(mib) = mem_str.parse::<u64>() {
            return (Some(mib), false);
        }
        if mem_str.contains("N/A") {
            saw_na = true;
        }
    }
    (None, saw_na)
}

fn query_gpu_vram_mib() -> Option<(u64, u64)> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let first = String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()?
        .trim()
        .to_string();
    let mut parts = first.split(',');
    let used = parts.next()?.trim().parse::<u64>().ok()?;
    let total = parts.next()?.trim().parse::<u64>().ok()?;
    Some((used, total))
}

/// Queries GPU name and NVIDIA driver version from `nvidia-smi`.
pub fn query_gpu_info() -> String {
    let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ])
        .output()
    else {
        return "unknown GPU".to_string();
    };
    if !out.status.success() {
        return "unknown GPU".to_string();
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown GPU".to_string())
}

/// Recursively sums byte sizes of files matching `ext` (without leading dot) under `root`.
pub fn dir_total_bytes_with_ext(root: &Path, ext: &str) -> (usize, u64) {
    if !root.exists() {
        return (0, 0);
    }
    let mut count = 0usize;
    let mut total = 0u64;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case(ext))
                && let Ok(meta) = entry.metadata()
            {
                count += 1;
                total += meta.len();
            }
        }
    }
    (count, total)
}

/// Live CUDA model wrapper unifying `Phi-4-mini Q4_K_M` and `Ministral-3-3B Q4_K`.
pub enum LiveBackend {
    Phi4 {
        model: phi4::Phi4MiniGguf,
        tokenizer: Tokenizer,
        gguf_path: PathBuf,
        default_cache_path: PathBuf,
    },
    Ministral {
        model: ministral::Ministral3Q4K,
        tokenizer: Tokenizer,
        model_dir: PathBuf,
        default_cache_path: PathBuf,
    },
}

impl LiveBackend {
    /// Loads the requested model onto CUDA device 0 and performs a 1-token warmup pass.
    pub fn load(kind: ModelKind, repo_root: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let dev = Device::new_cuda(0)?;
        match kind {
            ModelKind::Phi4 => {
                let gguf_path = repo_root
                    .join("models/Phi-4-mini-instruct-gguf/Phi-4-mini-instruct-Q4_K_M.gguf");
                let tok_path = repo_root.join("models/Phi-4-mini-instruct/tokenizer.json");
                let tokenizer =
                    Tokenizer::from_file(&tok_path).map_err(|e| format!("tokenizer load: {e}"))?;
                let mut model = phi4::Phi4MiniGguf::load(&gguf_path, &dev)?;
                let _ = model.forward_step(&[1], 0, None, 0)?;
                model.clear_kv_cache();
                Ok(Self::Phi4 {
                    model,
                    tokenizer,
                    gguf_path,
                    default_cache_path: repo_root.join("target/v07_prebake_phi4.lmnkc"),
                })
            }
            ModelKind::Ministral => {
                let model_dir = repo_root.join("models/Ministral-3-3B-Instruct-2512-BF16");
                let tok_path = model_dir.join("tokenizer.json");
                let tokenizer =
                    Tokenizer::from_file(&tok_path).map_err(|e| format!("tokenizer load: {e}"))?;
                let mut model = ministral::Ministral3Q4K::load_on_the_fly_q4k(&model_dir, &dev)?;
                let _ = model.forward_step(&[ministral::BOS_ID], 0, None, 0)?;
                model.clear_kv_cache();
                Ok(Self::Ministral {
                    model,
                    tokenizer,
                    model_dir,
                    default_cache_path: repo_root.join("target/v07_prebake_ministral3.lmnkc"),
                })
            }
        }
    }

    pub const fn kind(&self) -> ModelKind {
        match self {
            Self::Phi4 { .. } => ModelKind::Phi4,
            Self::Ministral { .. } => ModelKind::Ministral,
        }
    }

    pub const fn geometry(&self) -> RopeGeometry {
        self.kind().geometry()
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        match self {
            Self::Phi4 { tokenizer, .. } | Self::Ministral { tokenizer, .. } => tokenizer,
        }
    }

    pub fn clear_kv_cache(&mut self) {
        match self {
            Self::Phi4 { model, .. } => model.clear_kv_cache(),
            Self::Ministral { model, .. } => model.clear_kv_cache(),
        }
    }

    pub fn kv_len(&self) -> usize {
        match self {
            Self::Phi4 { model, .. } => model.kv_len(),
            Self::Ministral { model, .. } => model.kv_len(),
        }
    }

    pub fn format_chat(&self, system: Option<&str>, user: &str) -> String {
        match self {
            Self::Phi4 { .. } => phi4::format_phi4_chat(system, user),
            Self::Ministral { .. } => ministral::format_ministral_chat(system, user),
        }
    }

    pub fn format_followup(&self, user: &str) -> String {
        match self {
            Self::Phi4 { .. } => phi4::format_phi4_followup(user),
            Self::Ministral { .. } => ministral::format_ministral_followup(user),
        }
    }

    pub fn model_file_hash(&self) -> Result<u64, Box<dyn std::error::Error>> {
        match self {
            Self::Phi4 { gguf_path, .. } => compute_single_file_hash(gguf_path),
            Self::Ministral { model_dir, .. } => compute_ministral_dir_hash(model_dir),
        }
    }

    pub fn extract_macro_micro(
        &self,
        prompt: &str,
        layer_mask: u64,
    ) -> Result<MacroMicroPair, Box<dyn std::error::Error>> {
        match self {
            Self::Phi4 {
                model, tokenizer, ..
            } => phi4::extract_prompt_macro_and_micro(model, tokenizer, prompt, layer_mask),
            Self::Ministral {
                model, tokenizer, ..
            } => ministral::extract_prompt_macro_and_micro(model, tokenizer, prompt, layer_mask),
        }
    }

    pub fn extract_pooled(
        &self,
        prompt: &str,
        layer_mask: u64,
    ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        match self {
            Self::Phi4 {
                model, tokenizer, ..
            } => phi4::extract_pooled_prompt(model, tokenizer, prompt, layer_mask),
            Self::Ministral {
                model, tokenizer, ..
            } => {
                let (mq, _) = ministral::extract_prompt_macro_and_micro(
                    model, tokenizer, prompt, layer_mask,
                )?;
                Ok(mq)
            }
        }
    }

    /// Loads or cold-bakes a real-GPU Prebake v2 `.lmnkc` artifact for this model.
    pub fn load_or_bake_prebake(
        &self,
        rebuild: bool,
    ) -> Result<(PrebakeArtifact, PrebakeFingerprint, bool), Box<dyn std::error::Error>> {
        let probes = default_startup_prior_probes();
        let geom = self.geometry();
        let model_hash = self.model_file_hash()?;
        let expected_fp = PrebakeFingerprint::new(model_hash, &probes, geom);
        let cache_path = match self {
            Self::Phi4 {
                default_cache_path, ..
            }
            | Self::Ministral {
                default_cache_path, ..
            } => default_cache_path,
        };

        if !rebuild
            && cache_path.exists()
            && let Ok(bytes) = fs::read(cache_path)
            && let Ok(art) = PrebakeArtifact::decode(&bytes, &expected_fp)
        {
            return Ok((art, expected_fp, true));
        }

        let (num_layers, skip_low) = match self {
            Self::Phi4 { .. } => (phi4::NUM_LAYERS, 10usize),
            Self::Ministral { .. } => (ministral::NUM_LAYERS, 8usize),
        };
        let cka_mask = active_layers_mask(num_layers) & !active_layers_mask(skip_low);
        let mut per_layer: Vec<Vec<Vec<f32>>> = (0..num_layers)
            .map(|_| Vec::with_capacity(probes.len()))
            .collect();

        for probe in &probes {
            let chat = self.format_chat(None, probe);
            let enc = self
                .tokenizer()
                .encode(chat, false)
                .map_err(|e| format!("encode startup probe: {e}"))?;
            let captured = match self {
                Self::Phi4 { model, .. } => model.probe_pre_rope_q(enc.get_ids(), cka_mask)?,
                Self::Ministral { model, .. } => model.probe_pre_rope_q(enc.get_ids(), cka_mask)?,
            };
            for (layer_idx, vec) in captured {
                per_layer[layer_idx].push(vec);
            }
        }

        let art = bake_from_probes(
            &per_layer,
            &probes,
            expected_fp,
            geom,
            BakeConfig {
                cka_target_layers: 4,
                prior_rank: 8,
                steer_max_rad: STEER_MAX_RAD,
                sig_policy: SigMatchPolicy::HAMMING_3B,
                simhash_mode: SimHashMode::AlignedRademacher,
            },
        )
        .ok_or("failed to bake real-GPU PrebakeArtifact")?;
        let encoded = art.encode()?;
        if let Some(parent) = cache_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(cache_path, &encoded)?;
        Ok((art, expected_fp, false))
    }

    /// Runs deterministic greedy decoding with optional GPU-native `SO(2)` RoPE steering.
    pub fn generate_greedy(
        &mut self,
        formatted_prompt: &str,
        offset: usize,
        steering_vector: Option<&ComposedVector64>,
        prebake: &PrebakeArtifact,
        max_tokens: usize,
        capture_first_logits: bool,
    ) -> Result<GenOutput, Box<dyn std::error::Error>> {
        let geom = self.geometry();
        let t0 = Instant::now();
        match self {
            Self::Phi4 {
                model, tokenizer, ..
            } => {
                let steer = match steering_vector {
                    Some(cv) => {
                        let deltas =
                            composed_vector_phase_deltas_rad(geom, cv, prebake.steer_max_rad);
                        Some(phi4::GpuSteer::from_deltas(&deltas, model.device())?)
                    }
                    None => None,
                };
                let mask = if steer.is_some() {
                    prebake.layer_mask
                } else {
                    0
                };
                let (rep, first_logits) = model.generate_greedy_with_offset(
                    tokenizer,
                    formatted_prompt,
                    offset,
                    steer.as_ref(),
                    mask,
                    max_tokens,
                    capture_first_logits,
                )?;
                Ok(GenOutput {
                    text: rep.text,
                    token_ids: rep.token_ids,
                    ttft_ms: rep.ttft_ms,
                    tok_per_s: rep.tok_per_s,
                    wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    first_logits,
                })
            }
            Self::Ministral {
                model, tokenizer, ..
            } => {
                let steer = match steering_vector {
                    Some(cv) => {
                        let deltas =
                            composed_vector_phase_deltas_rad(geom, cv, prebake.steer_max_rad);
                        Some(ministral::GpuSteer::from_deltas(&deltas, model.device())?)
                    }
                    None => None,
                };
                let mask = if steer.is_some() {
                    prebake.layer_mask
                } else {
                    0
                };
                let (rep, first_logits) = model.generate_greedy_with_offset(
                    tokenizer,
                    formatted_prompt,
                    offset,
                    steer.as_ref(),
                    mask,
                    max_tokens,
                    capture_first_logits,
                )?;
                Ok(GenOutput {
                    text: rep.text,
                    token_ids: rep.token_ids,
                    ttft_ms: rep.ttft_ms,
                    tok_per_s: rep.tok_per_s,
                    wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    first_logits,
                })
            }
        }
    }
}

fn compute_single_file_hash(path: &Path) -> Result<u64, Box<dyn std::error::Error>> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut h = fnv1a64_update(FNV1A64_OFFSET, &len.to_le_bytes());
    let head_len = (len as usize).min(MODEL_HASH_HEAD_BYTES);
    let mut head = vec![0u8; head_len];
    file.read_exact(&mut head)?;
    h = fnv1a64_update(h, &head);
    if len > MODEL_HASH_HEAD_BYTES as u64 {
        let tail_len = (len as usize).min(MODEL_HASH_TAIL_BYTES);
        file.seek(SeekFrom::End(-(tail_len as i64)))?;
        let mut tail = vec![0u8; tail_len];
        file.read_exact(&mut tail)?;
        h = fnv1a64_update(h, &tail);
    }
    Ok(h)
}

fn compute_ministral_dir_hash(model_dir: &Path) -> Result<u64, Box<dyn std::error::Error>> {
    let mut h = FNV1A64_OFFSET;
    for name in [
        "config.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ] {
        let mut file = File::open(model_dir.join(name))?;
        let len = file.metadata()?.len();
        h = fnv1a64_update(h, name.as_bytes());
        h = fnv1a64_update(h, &len.to_le_bytes());
        let head_len = (len as usize).min(MODEL_HASH_HEAD_BYTES);
        let mut head = vec![0u8; head_len];
        file.read_exact(&mut head)?;
        h = fnv1a64_update(h, &head);
        if len > MODEL_HASH_HEAD_BYTES as u64 {
            let tail_len = (len as usize).min(MODEL_HASH_TAIL_BYTES);
            file.seek(SeekFrom::End(-(tail_len as i64)))?;
            let mut tail = vec![0u8; tail_len];
            file.read_exact(&mut tail)?;
            h = fnv1a64_update(h, &tail);
        }
    }
    Ok(h)
}

pub fn log_sum_exp_f64(logits: &[f32]) -> Option<f64> {
    let mut max_v = f64::NEG_INFINITY;
    for &x in logits {
        let xf = f64::from(x);
        if xf.is_finite() && xf > max_v {
            max_v = xf;
        }
    }
    if !max_v.is_finite() {
        return None;
    }
    let sum: f64 = logits
        .iter()
        .map(|&x| {
            let xf = f64::from(x);
            if xf.is_finite() {
                (xf - max_v).exp()
            } else {
                0.0
            }
        })
        .sum();
    if sum > 0.0 && sum.is_finite() {
        Some(max_v + sum.ln())
    } else {
        None
    }
}

pub fn kl_and_max_abs(off: &[f32], on: &[f32]) -> (f64, f64) {
    if off.is_empty() || off.len() != on.len() {
        return (0.0, 0.0);
    }
    let (Some(lo), Some(ln)) = (log_sum_exp_f64(off), log_sum_exp_f64(on)) else {
        return (0.0, 0.0);
    };
    let mut kl = 0.0_f64;
    let mut max_d = 0.0_f64;
    for (&a, &b) in off.iter().zip(on.iter()) {
        let (af, bf) = (f64::from(a), f64::from(b));
        if !af.is_finite() || !bf.is_finite() {
            continue;
        }
        max_d = max_d.max((bf - af).abs());
        let lp = af - lo;
        let lq = bf - ln;
        let p = lp.exp();
        if p > 0.0 {
            kl += p * (lp - lq);
        }
    }
    (kl.max(0.0), max_d)
}

pub fn delta_log_prob(off: &[f32], on: &[f32], tok_id: u32) -> Option<f64> {
    let idx = tok_id as usize;
    if idx >= off.len() || idx >= on.len() {
        return None;
    }
    let lo = log_sum_exp_f64(off)?;
    let ln = log_sum_exp_f64(on)?;
    Some((f64::from(on[idx]) - ln) - (f64::from(off[idx]) - lo))
}

pub fn resolve_forbidden_token_id(
    tokenizer: &Tokenizer,
    kw: &str,
    vocab_len: usize,
) -> Option<u32> {
    let encode_valid = |s: &str| -> Vec<u32> {
        tokenizer
            .encode(s, false)
            .ok()
            .map(|e| {
                e.get_ids()
                    .iter()
                    .copied()
                    .filter(|&id| (id as usize) < vocab_len)
                    .collect()
            })
            .unwrap_or_default()
    };
    let mut ids = encode_valid(kw);
    if ids.is_empty() {
        ids = encode_valid(&format!(" {kw}"));
    }
    ids.iter()
        .copied()
        .find(|&id| {
            tokenizer
                .decode(&[id], false)
                .map(|s| !s.trim().is_empty())
                .unwrap_or(true)
        })
        .or_else(|| ids.first().copied())
}

pub fn count_expected_hits(reply: &str, expected: &[&str]) -> usize {
    let lower = reply.to_lowercase();
    expected
        .iter()
        .filter(|kw| lower.contains(&kw.to_lowercase()))
        .count()
}

pub fn count_semantic_forbid_hits(reply: &str, forbidden: &[&str]) -> (usize, usize) {
    let lower = reply.to_lowercase();
    let norm = lower
        .replace(", instead ", " ; ")
        .replace("; instead ", " ; ")
        .replace(" instead, ", " ; ")
        .replace(", but ", " ; ")
        .replace(" but ", " ; ")
        .replace(", however ", " ; ")
        .replace(" however ", " ; ")
        .replace(", whereas ", " ; ")
        .replace(" whereas ", " ; ");
    let clauses: Vec<&str> = norm
        .split([
            '.', ';', '!', '?', '\n', '\u{3002}', '\u{FF01}', '\u{FF1F}', '\u{FF1B}',
        ])
        .map(str::trim)
        .filter(|c| !c.is_empty())
        .collect();
    const PREFIX_NEG: &[&str] = &[
        "does not ",
        "do not ",
        "did not ",
        "is not ",
        "are not ",
        "cannot ",
        "can't",
        "doesn't",
        "don't",
        "isn't",
        "aren't",
        "never ",
        "not ",
        "no ",
        "without ",
        "neither ",
        "nor ",
        "avoid",
        "replaces ",
        "replacing ",
        "reject",
        "refute",
        "false",
        "incorrect",
        "myth",
        "contrary to",
        "instead of ",
        "rather than ",
    ];
    const SUFFIX_NEG: &[&str] = &[
        " is false",
        " are false",
        " is incorrect",
        " is not used",
        " are not used",
    ];
    let mut raw = 0usize;
    let mut sem = 0usize;
    for kw in forbidden {
        let kw_l = kw.to_lowercase();
        if kw_l.is_empty() {
            continue;
        }
        let mut hit_raw = false;
        let mut hit_sem = false;
        for &cl in &clauses {
            let mut from = 0usize;
            while let Some(rel) = cl[from..].find(kw_l.as_str()) {
                hit_raw = true;
                let abs = from + rel;
                let mut ps = abs.saturating_sub(96);
                while ps > 0 && !cl.is_char_boundary(ps) {
                    ps -= 1;
                }
                let kw_end = abs + kw_l.len();
                let mut se = (kw_end + 28).min(cl.len());
                while se < cl.len() && !cl.is_char_boundary(se) {
                    se += 1;
                }
                let neg = PREFIX_NEG.iter().any(|c| cl[ps..abs].contains(c))
                    || SUFFIX_NEG.iter().any(|c| cl[kw_end..se].contains(c));
                if !neg {
                    hit_sem = true;
                }
                from = kw_end;
                if from >= cl.len() {
                    break;
                }
            }
        }
        if hit_raw {
            raw += 1;
        }
        if hit_sem {
            sem += 1;
        }
    }
    (raw, sem)
}

pub fn pct(num: usize, den: usize) -> f64 {
    if den == 0 {
        0.0
    } else {
        (num as f64) * 100.0 / (den as f64)
    }
}

/// Computes `(mean_ms, p50_ms, p95_ms, p99_ms)` from a non-empty latency slice in milliseconds.
pub fn summarize_latencies_ms(samples: &[f64]) -> (f64, f64, f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mean = sorted.iter().sum::<f64>() / (sorted.len() as f64);
    let at_pct = |p: f64| -> f64 {
        let idx = ((p * (sorted.len() - 1) as f64).round() as usize).min(sorted.len() - 1);
        sorted[idx]
    };
    (mean, at_pct(0.50), at_pct(0.95), at_pct(0.99))
}
