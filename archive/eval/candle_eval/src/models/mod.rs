// name: archive/eval/candle_eval/src/models/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Concrete local LLM backends (`Phi-4-mini Q4_K_M` and `Ministral-3-3B Q4_K`) with 8K+ sequence
//! support, chunked prefill (`PREFILL_CHUNK = 512`), configurable `F16`/`F32` KV cache, and
//! empirical prefill/KV parity verification (`#![forbid(unsafe_code)]`).

/// `Ministral-3` engine (3B on-the-fly `Q4_K`; dynamic `Mistral3Spec`).
pub mod ministral;
/// Dynamic metadata-driven `mistral3` GGUF loader (`Ministral-3-8B` / `Ministral-3-14B`).
pub mod mistral3_gguf;
/// `Phi-4-mini-instruct` GGUF (`Q4_K_M`) backend.
pub mod phi4;

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_core::{DType, Device, Result as CResult, Tensor};
use liminika_core::ScaledVector64;
use liminika_llm::projection::{SigMatchPolicy, SimHashMode, active_stages_mask};
use liminika_llm::{
    CalibrationConfig, CalibrationFingerprint, CalibrationProfile, RopeGeometry,
    calibrate_from_probes_with_layer_mask, default_startup_prior_probes,
    scaled_vector_phase_deltas_rad,
};
use liminika_platform_crypto::compute_blake3_bytes;
use tokenizers::Tokenizer;

use crate::metrics::kl_and_max_abs;
use crate::telemetry::{compute_ministral_dir_hash, compute_single_file_hash};

/// Computes the canonical 32-byte BLAKE3 identity digest of a loaded HuggingFace [`Tokenizer`].
///
/// # Errors
/// Returns an error if the tokenizer fails to serialize to canonical JSON.
pub fn compute_tokenizer_hash(
    tokenizer: &Tokenizer,
) -> Result<[u8; 32], Box<dyn std::error::Error>> {
    let serialized = tokenizer
        .to_string(false)
        .map_err(|e| format!("serialize tokenizer for fingerprint: {e}"))?;
    Ok(compute_blake3_bytes(serialized.as_bytes()))
}

/// Default maximum context length (`8,192` tokens).
pub const DEFAULT_MAX_SEQ_LEN: usize = 8_192;
/// Default prefill chunk size (`512` tokens) preventing `[1, H, seq, seq]` OOM at 4K-8K.
pub const DEFAULT_PREFILL_CHUNK: usize = 512;
/// Default steering rotation cap in radians (`0.12 rad`).
pub const DEFAULT_STEER_MAX_RAD: f32 = 0.12;

/// KV cache storage precision (`F16` default halves persistent KV device memory; attention math stays `F32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDType {
    /// Store cached K/V tensors in IEEE 754 `f16`, upcasting per-layer during attention.
    F16,
    /// Store cached K/V tensors in full `f32`.
    F32,
}

impl KvDType {
    /// Parses `"f16"` or `"f32"` (case-insensitive).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "f16" | "fp16" | "half" => Some(Self::F16),
            "f32" | "fp32" | "float" => Some(Self::F32),
            _ => None,
        }
    }

    /// Lowercase canonical string label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::F32 => "f32",
        }
    }

    /// Corresponding Candle [`DType`].
    #[must_use]
    pub const fn candle_dtype(self) -> DType {
        match self {
            Self::F16 => DType::F16,
            Self::F32 => DType::F32,
        }
    }
}

/// Concrete runtime configuration for local Candle evaluation loaders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelConfig {
    /// Maximum supported sequence length (`>= 8192` by default).
    pub max_seq_len: usize,
    /// Prefill chunk size (`512` by default).
    pub prefill_chunk: usize,
    /// Persistent KV cache storage dtype (`F16` by default).
    pub kv_dtype: KvDType,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            max_seq_len: DEFAULT_MAX_SEQ_LEN,
            prefill_chunk: DEFAULT_PREFILL_CHUNK,
            kv_dtype: KvDType::F16,
        }
    }
}

impl ModelConfig {
    /// Clamps zero sizes to valid non-zero minimums.
    #[must_use]
    pub const fn validated(self) -> Self {
        Self {
            max_seq_len: if self.max_seq_len == 0 {
                DEFAULT_MAX_SEQ_LEN
            } else {
                self.max_seq_len
            },
            prefill_chunk: if self.prefill_chunk == 0 {
                DEFAULT_PREFILL_CHUNK
            } else {
                self.prefill_chunk
            },
            kv_dtype: self.kv_dtype,
        }
    }
}

/// RoPE pair layout of llama.cpp-converted `mistral3` GGUF `Q`/`K` rows. Verified empirically per
/// load by [`mistral3_gguf::Mistral3Gguf::detect_rope_layout`] (next-token NLL of a fixed
/// sentence); this constant is only the static default used for geometry fingerprints.
pub const GGUF_ROPE_LAYOUT: liminika_llm::RopeLayout = liminika_llm::RopeLayout::Interleaved;

/// Result of [`load_mistral3_gguf_engine`]: engine, tokenizer, GGUF path, header summary, and the
/// empirical RoPE layout probe `(layout, nll_half_split, nll_interleaved)`.
pub type Mistral3GgufLoad = (
    ministral::Ministral3Q4K,
    Tokenizer,
    PathBuf,
    mistral3_gguf::Mistral3Gguf,
    (liminika_llm::RopeLayout, f64, f64),
);

/// Loads an official `Ministral-3` GGUF (`Ministral14b` / `Ministral8b`) onto `dev`, selects the
/// RoPE pair layout by next-token NLL, and runs a 1-token warmup.
///
/// # Errors
/// Returns an error if `kind` is not GGUF-backed, files are missing, or loading/inference fails.
pub fn load_mistral3_gguf_engine(
    kind: ModelKind,
    repo_root: &Path,
    dev: &Device,
    config: ModelConfig,
) -> Result<Mistral3GgufLoad, Box<dyn std::error::Error>> {
    let (dir, file) = match kind {
        ModelKind::Ministral14b => (
            "Ministral-3-14B-Instruct-2512-GGUF",
            "Ministral-3-14B-Instruct-2512-Q4_K_M.gguf",
        ),
        ModelKind::Ministral8b => (
            "Ministral-3-8B-Instruct-2512-GGUF",
            "Ministral-3-8B-Instruct-2512-Q4_K_M.gguf",
        ),
        other => return Err(format!("{} is not a GGUF-backed kind", other.slug()).into()),
    };
    let models = crate::models_dir(repo_root)?;
    let gguf_path = models.join(dir).join(file);
    let tok_path = models.join(dir).join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| format!("tokenizer load: {e}"))?;
    let (mut model, header) =
        mistral3_gguf::Mistral3Gguf::load(&gguf_path, dev, config, GGUF_ROPE_LAYOUT)?;
    let mut probe_ids = vec![ministral::BOS_ID];
    let enc = tokenizer
        .encode(
            "The quick brown fox jumps over the lazy dog. Paris is the capital of France.",
            false,
        )
        .map_err(|e| format!("tokenize rope probe: {e}"))?;
    probe_ids.extend_from_slice(enc.get_ids());
    let rope_probe = mistral3_gguf::Mistral3Gguf::detect_rope_layout(&mut model, &probe_ids)?;
    let _ = model.forward_step(&[ministral::BOS_ID], 0, None, 0)?;
    model.clear_kv_cache();
    Ok((model, tokenizer, gguf_path, header, rope_probe))
}

/// Supported real-GPU LLM backends (concrete enum; zero blanket traits).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    /// `Phi-4-mini-instruct` (`Q4_K_M` GGUF, 32 layers, 24 Q heads, `rotary_dim = 96`, LongRoPE).
    Phi4,
    /// `Ministral-3-3B-Instruct-2512` (safe on-the-fly `Q4_K`, 26 layers, 32 Q heads, YaRN).
    Ministral,
    /// `Ministral-3-14B-Instruct-2512` official GGUF `Q4_K_M` (40 layers, `rope_theta = 1e9`).
    Ministral14b,
    /// `Ministral-3-8B-Instruct-2512` official GGUF `Q4_K_M` (34 layers; 14B fallback).
    Ministral8b,
}

impl ModelKind {
    /// Parses CLI model names (`phi4`, `ministral`, etc.).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "phi4" | "phi-4" | "phi4-mini" => Some(Self::Phi4),
            "ministral" | "ministral3" | "ministral-3-3b" | "ministral3b" => Some(Self::Ministral),
            "ministral14b" | "ministral-3-14b" | "ministral-14b" => Some(Self::Ministral14b),
            "ministral8b" | "ministral-3-8b" | "ministral-8b" => Some(Self::Ministral8b),
            _ => None,
        }
    }

    /// Short lowercase CLI/directory identifier.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Phi4 => "phi4",
            Self::Ministral => "ministral",
            Self::Ministral14b => "ministral14b",
            Self::Ministral8b => "ministral8b",
        }
    }

    /// Human-readable display label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Phi4 => "Phi-4-mini Q4_K_M",
            Self::Ministral => "Ministral-3-3B Q4_K",
            Self::Ministral14b => "Ministral-3-14B Q4_K_M",
            Self::Ministral8b => "Ministral-3-8B Q4_K_M",
        }
    }

    /// Static default architecture for GGUF-backed Ministral kinds (`None` for other kinds).
    #[must_use]
    pub const fn gguf_default_spec(self) -> Option<ministral::Mistral3Spec> {
        let base = ministral::Mistral3Spec::ministral_3b();
        match self {
            Self::Ministral14b => Some(ministral::Mistral3Spec {
                num_layers: 40,
                hidden_size: 5_120,
                intermediate_size: 16_384,
                rope_theta: 1.0e9,
                rope_layout: GGUF_ROPE_LAYOUT,
                ..base
            }),
            Self::Ministral8b => Some(ministral::Mistral3Spec {
                num_layers: 34,
                hidden_size: 4_096,
                intermediate_size: 14_336,
                rope_layout: GGUF_ROPE_LAYOUT,
                ..base
            }),
            Self::Phi4 | Self::Ministral => None,
        }
    }

    /// RoPE geometry shared by CPU reference and GPU kernels.
    #[must_use]
    pub const fn geometry(self) -> RopeGeometry {
        match self {
            Self::Phi4 => phi4::phi4_geometry(),
            Self::Ministral => ministral::ministral3_geometry(),
            Self::Ministral14b | Self::Ministral8b => match self.gguf_default_spec() {
                Some(spec) => spec.geometry(),
                None => ministral::ministral3_geometry(),
            },
        }
    }
}

/// Deterministic greedy generation report returned by individual model loaders.
#[derive(Debug, Clone)]
pub struct GenReport {
    /// Decoded generated text.
    pub text: String,
    /// Generated token IDs.
    pub token_ids: Vec<u32>,
    /// Time to first token in milliseconds.
    pub ttft_ms: f64,
    /// Steady-state decode speed in tokens/second.
    pub tok_per_s: f64,
}

/// Unified greedy generation output across both model backends.
#[derive(Debug, Clone)]
pub struct GenOutput {
    /// Decoded generated text.
    pub text: String,
    /// Generated token IDs.
    pub token_ids: Vec<u32>,
    /// Time to first token in milliseconds.
    pub ttft_ms: f64,
    /// Steady-state decode speed in tokens/second.
    pub tok_per_s: f64,
    /// Total wall-clock generation latency in milliseconds.
    pub wall_ms: f64,
    /// Optional first-prefill full vocabulary logits.
    pub first_logits: Option<Vec<f32>>,
}

/// Macro pooled activation paired with content-span micro token activations.
pub type MacroMicroPair = (Vec<f32>, Vec<Vec<f32>>);
/// Fallible return type for macro+micro prompt extraction.
pub type MacroMicroResult = Result<MacroMicroPair, Box<dyn std::error::Error>>;

/// Empirical parity report comparing single-pass vs chunked prefill and `F32` vs `F16` KV cache.
#[derive(Debug, Clone, Copy, Default)]
pub struct PrefillParityReport {
    /// Prompt token count used for the chunked-prefill test (`> prefill_chunk`).
    pub chunk_test_tokens: usize,
    /// Chunk size tested against unchunked single-pass prefill.
    pub tested_chunk_size: usize,
    /// `KL(single_pass_f32 || chunked_f32)`.
    pub chunk_vs_single_kl: f64,
    /// Maximum absolute first-token logit difference (`single_pass_f32` vs `chunked_f32`).
    pub chunk_vs_single_max_abs_dlogit: f64,
    /// Whether greedy argmax first token matched between single-pass and chunked prefill.
    pub chunk_vs_single_greedy_match: bool,
    /// Number of short probes evaluated for `F32` vs `F16` KV cache parity.
    pub kv_parity_probes: usize,
    /// Mean `KL(f32_kv || f16_kv)` across the short probes.
    pub f32_vs_f16_mean_kl: f64,
    /// Maximum `KL(f32_kv || f16_kv)` across the short probes.
    pub f32_vs_f16_max_kl: f64,
    /// Maximum absolute first-token logit difference (`f32_kv` vs `f16_kv`).
    pub f32_vs_f16_max_abs_dlogit: f64,
    /// Count of probes with identical greedy first token (`f32_kv == f16_kv`).
    pub f32_vs_f16_first_tok_matches: usize,
    /// Count of probes with identical full greedy continuation (`16` tokens, `f32_kv == f16_kv`).
    pub f32_vs_f16_full_seq_matches: usize,
}

/// Per-layer mean-pooled pre-RoPE query activations `[(layer, [num_heads * head_dim])]`.
pub type LayerProbesResult = Result<Vec<(usize, Vec<f32>)>, Box<dyn std::error::Error>>;

/// Concrete live CUDA/CPU model wrapper unifying `Phi-4-mini` and `Ministral-3` backends.
pub enum LiveBackend {
    /// `Phi-4-mini-instruct` GGUF (`Q4_K_M`).
    Phi4 {
        /// Loaded `Phi-4-mini` engine.
        model: phi4::Phi4MiniGguf,
        /// Hugging Face tokenizer.
        tokenizer: Tokenizer,
        /// GGUF weight file path.
        gguf_path: PathBuf,
        /// Default `.lmnkc` calibration cache path.
        default_cache_path: PathBuf,
    },
    /// `Ministral-3-3B-Instruct-2512` (`Q4_K` on-the-fly).
    Ministral {
        /// Loaded `Ministral-3-3B` engine.
        model: ministral::Ministral3Q4K,
        /// Hugging Face tokenizer.
        tokenizer: Tokenizer,
        /// Model directory containing safetensors shards.
        model_dir: PathBuf,
        /// Default `.lmnkc` calibration cache path.
        default_cache_path: PathBuf,
    },
    /// Official `mistral3` GGUF (`Ministral-3-14B` / `Ministral-3-8B`, `Q4_K_M`).
    Mistral3Gguf {
        /// Which GGUF-backed kind was loaded.
        kind: ModelKind,
        /// Loaded engine (dynamic architecture).
        model: ministral::Ministral3Q4K,
        /// Hugging Face tokenizer.
        tokenizer: Tokenizer,
        /// GGUF weight file path.
        gguf_path: PathBuf,
        /// Default `.lmnkc` calibration cache path.
        default_cache_path: PathBuf,
        /// Parsed GGUF header summary.
        header: Box<mistral3_gguf::Mistral3Gguf>,
        /// Empirical RoPE layout probe `(layout, nll_half_split, nll_interleaved)`.
        rope_probe: (liminika_llm::RopeLayout, f64, f64),
    },
}

impl LiveBackend {
    /// Loads the requested model onto CUDA device 0 using [`ModelConfig::default`] and runs a
    /// 1-token warmup pass.
    ///
    /// # Errors
    /// Returns an error if CUDA initialization, tokenizer loading, or weight loading fails.
    pub fn load(kind: ModelKind, repo_root: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        Self::load_with_config(kind, repo_root, ModelConfig::default())
    }

    /// Loads the requested model onto CUDA device 0 with an explicit [`ModelConfig`].
    ///
    /// # Errors
    /// Returns an error if CUDA initialization, tokenizer loading, or weight loading fails.
    pub fn load_with_config(
        kind: ModelKind,
        repo_root: &Path,
        config: ModelConfig,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let dev = Device::new_cuda(0)?;
        let models = crate::models_dir(repo_root)?;
        match kind {
            ModelKind::Phi4 => {
                let gguf_path =
                    models.join("Phi-4-mini-instruct-gguf/Phi-4-mini-instruct-Q4_K_M.gguf");
                let tok_path = models.join("Phi-4-mini-instruct/tokenizer.json");
                let tokenizer =
                    Tokenizer::from_file(&tok_path).map_err(|e| format!("tokenizer load: {e}"))?;
                let mut model = phi4::Phi4MiniGguf::load_with_config(&gguf_path, &dev, config)?;
                let _ = model.forward_step(&[1], 0, None, 0)?;
                model.clear_kv_cache();
                Ok(Self::Phi4 {
                    model,
                    tokenizer,
                    gguf_path,
                    default_cache_path: repo_root.join("target/calibration_phi4.lmnkc"),
                })
            }
            ModelKind::Ministral => {
                let model_dir = models.join("Ministral-3-3B-Instruct-2512-BF16");
                let tok_path = model_dir.join("tokenizer.json");
                let tokenizer =
                    Tokenizer::from_file(&tok_path).map_err(|e| format!("tokenizer load: {e}"))?;
                let mut model = ministral::Ministral3Q4K::load_on_the_fly_q4k_with_config(
                    &model_dir, &dev, config,
                )?;
                let _ = model.forward_step(&[ministral::BOS_ID], 0, None, 0)?;
                model.clear_kv_cache();
                Ok(Self::Ministral {
                    model,
                    tokenizer,
                    model_dir,
                    default_cache_path: repo_root.join("target/calibration_ministral3.lmnkc"),
                })
            }
            ModelKind::Ministral14b | ModelKind::Ministral8b => {
                let (model, tokenizer, gguf_path, header, rope_probe) =
                    load_mistral3_gguf_engine(kind, repo_root, &dev, config)?;
                Ok(Self::Mistral3Gguf {
                    kind,
                    model,
                    tokenizer,
                    gguf_path,
                    default_cache_path: repo_root
                        .join(format!("target/calibration_{}.lmnkc", kind.slug())),
                    header: Box::new(header),
                    rope_probe,
                })
            }
        }
    }

    /// Returns the loaded [`ModelKind`].
    #[must_use]
    pub const fn kind(&self) -> ModelKind {
        match self {
            Self::Phi4 { .. } => ModelKind::Phi4,
            Self::Ministral { .. } => ModelKind::Ministral,
            Self::Mistral3Gguf { kind, .. } => *kind,
        }
    }

    /// Returns the active [`ModelConfig`].
    #[must_use]
    pub const fn config(&self) -> ModelConfig {
        match self {
            Self::Phi4 { model, .. } => model.config(),
            Self::Ministral { model, .. } | Self::Mistral3Gguf { model, .. } => model.config(),
        }
    }

    /// Switches KV cache storage precision (`F16` / `F32`) and clears cached KV states.
    pub fn set_kv_dtype(&mut self, kv_dtype: KvDType) {
        match self {
            Self::Phi4 { model, .. } => model.set_kv_dtype(kv_dtype),
            Self::Ministral { model, .. } | Self::Mistral3Gguf { model, .. } => {
                model.set_kv_dtype(kv_dtype);
            }
        }
    }

    /// Switches prefill chunk size (`512` normal, `usize::MAX` for single-pass comparison).
    pub fn set_prefill_chunk(&mut self, chunk: usize) {
        match self {
            Self::Phi4 { model, .. } => model.set_prefill_chunk(chunk),
            Self::Ministral { model, .. } | Self::Mistral3Gguf { model, .. } => {
                model.set_prefill_chunk(chunk);
            }
        }
    }

    /// Returns the RoPE geometry of the active model.
    #[must_use]
    pub const fn geometry(&self) -> RopeGeometry {
        match self {
            Self::Mistral3Gguf { model, .. } => model.spec().geometry(),
            _ => self.kind().geometry(),
        }
    }

    /// Borrows the active tokenizer.
    #[must_use]
    pub fn tokenizer(&self) -> &Tokenizer {
        match self {
            Self::Phi4 { tokenizer, .. }
            | Self::Ministral { tokenizer, .. }
            | Self::Mistral3Gguf { tokenizer, .. } => tokenizer,
        }
    }

    /// Counts tokens produced by the active tokenizer for `text` (`add_special_tokens = false`).
    ///
    /// # Errors
    /// Returns an error if tokenization fails.
    pub fn count_tokens(&self, text: &str) -> Result<usize, Box<dyn std::error::Error>> {
        let enc = self
            .tokenizer()
            .encode(text, false)
            .map_err(|e| format!("tokenize count failed: {e}"))?;
        Ok(enc.get_ids().len())
    }

    /// Clears cached KV tensors across all layers.
    pub fn clear_kv_cache(&mut self) {
        match self {
            Self::Phi4 { model, .. } => model.clear_kv_cache(),
            Self::Ministral { model, .. } | Self::Mistral3Gguf { model, .. } => {
                model.clear_kv_cache();
            }
        }
    }

    /// Current cached KV sequence length.
    #[must_use]
    pub fn kv_len(&self) -> usize {
        match self {
            Self::Phi4 { model, .. } => model.kv_len(),
            Self::Ministral { model, .. } | Self::Mistral3Gguf { model, .. } => model.kv_len(),
        }
    }

    /// Formats a first-turn chat prompt using the active model's native chat template.
    #[must_use]
    pub fn format_chat(&self, system: Option<&str>, user: &str) -> String {
        match self {
            Self::Phi4 { .. } => phi4::format_phi4_chat(system, user),
            Self::Ministral { .. } | Self::Mistral3Gguf { .. } => {
                ministral::format_ministral_chat(system, user)
            }
        }
    }

    /// Formats a follow-up turn appended to an active persistent KV cache.
    #[must_use]
    pub fn format_followup(&self, user: &str) -> String {
        match self {
            Self::Phi4 { .. } => phi4::format_phi4_followup(user),
            Self::Ministral { .. } | Self::Mistral3Gguf { .. } => {
                ministral::format_ministral_followup(user)
            }
        }
    }

    /// Computes the deterministic 64-bit model file fingerprint.
    ///
    /// # Errors
    /// Returns an error if model files cannot be read.
    pub fn model_file_hash(&self) -> Result<u64, Box<dyn std::error::Error>> {
        match self {
            Self::Phi4 { gguf_path, .. } | Self::Mistral3Gguf { gguf_path, .. } => {
                compute_single_file_hash(gguf_path)
            }
            Self::Ministral { model_dir, .. } => compute_ministral_dir_hash(model_dir),
        }
    }

    /// Extracts macro pooled and content-span micro token pre-RoPE query activations.
    ///
    /// # Errors
    /// Returns an error on tokenization or probing failure.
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
            }
            | Self::Mistral3Gguf {
                model, tokenizer, ..
            } => ministral::extract_prompt_macro_and_micro(model, tokenizer, prompt, layer_mask),
        }
    }

    /// Extracts mean-pooled pre-RoPE query activation on `layer_mask`.
    ///
    /// # Errors
    /// Returns an error on tokenization or probing failure.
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
            }
            | Self::Mistral3Gguf {
                model, tokenizer, ..
            } => {
                let chat = ministral::format_ministral_chat(None, prompt);
                let enc = tokenizer
                    .encode(chat, false)
                    .map_err(|e| format!("encode prompt: {e}"))?;
                let captured = model.probe_pre_rope_q(enc.get_ids(), layer_mask)?;
                Ok(mean_pool_layers_dim(
                    &captured,
                    layer_mask,
                    model.spec().q_dim(),
                ))
            }
        }
    }

    /// Loads or cold-calibrates a real-GPU Calibration v2 `.lmnkc` artifact for this model.
    ///
    /// # Errors
    /// Returns an error if probing, baking, encoding, or writing cache files fails.
    pub fn load_or_calibrate(
        &self,
        rebuild: bool,
    ) -> Result<(CalibrationProfile, CalibrationFingerprint, bool), Box<dyn std::error::Error>>
    {
        self.load_or_calibrate_with_mask(rebuild, None)
    }

    /// Extracts per-layer mean-pooled pre-RoPE query activations `[(layer, [num_heads*head_dim])]`
    /// for every layer in `layer_mask` (`F32`, chat-formatted prompt, no steering).
    ///
    /// # Errors
    /// Returns an error on tokenization or probing failure.
    pub fn probe_per_layer(&self, prompt: &str, layer_mask: u64) -> LayerProbesResult {
        let chat = self.format_chat(None, prompt);
        let enc = self
            .tokenizer()
            .encode(chat, false)
            .map_err(|e| format!("encode prompt: {e}"))?;
        Ok(match self {
            Self::Phi4 { model, .. } => model.probe_pre_rope_q(enc.get_ids(), layer_mask)?,
            Self::Ministral { model, .. } | Self::Mistral3Gguf { model, .. } => {
                model.probe_pre_rope_q(enc.get_ids(), layer_mask)?
            }
        })
    }

    /// Number of transformer layers of the active model.
    #[must_use]
    pub const fn num_layers(&self) -> usize {
        match self {
            Self::Phi4 { .. } => phi4::NUM_LAYERS,
            Self::Ministral { .. } => ministral::NUM_LAYERS,
            Self::Mistral3Gguf { model, .. } => model.spec().num_layers,
        }
    }

    /// Like [`Self::load_or_calibrate`] but optionally forces the steering layer bitmask
    /// (`Some(mask)`). A forced mask always calibrates fresh in memory and never reads or overwrites
    /// the default on-disk `.lmnkc` cache (the cache fingerprint does not encode the mask).
    ///
    /// # Errors
    /// Returns an error if probing, baking, encoding, or writing cache files fails.
    pub fn load_or_calibrate_with_mask(
        &self,
        rebuild: bool,
        layer_mask_override: Option<u64>,
    ) -> Result<(CalibrationProfile, CalibrationFingerprint, bool), Box<dyn std::error::Error>>
    {
        let probes = default_startup_prior_probes();
        let geom = self.geometry();
        let model_hash = self.model_file_hash()?;
        let tokenizer_hash = compute_tokenizer_hash(self.tokenizer())?;
        let expected_fp = CalibrationFingerprint::new(model_hash, tokenizer_hash, &probes, geom);
        let cache_path = match self {
            Self::Phi4 {
                default_cache_path, ..
            }
            | Self::Ministral {
                default_cache_path, ..
            }
            | Self::Mistral3Gguf {
                default_cache_path, ..
            } => default_cache_path,
        };

        if !rebuild
            && layer_mask_override.is_none()
            && cache_path.exists()
            && let Ok(bytes) = fs::read(cache_path)
            && let Ok(art) = CalibrationProfile::decode(&bytes, &expected_fp)
        {
            return Ok((art, expected_fp, true));
        }

        let (num_layers, skip_low) = match self {
            Self::Phi4 { .. } => (phi4::NUM_LAYERS, 10usize),
            Self::Ministral { .. } => (ministral::NUM_LAYERS, 8usize),
            Self::Mistral3Gguf { model, .. } => {
                let nl = model.spec().num_layers;
                (nl, (nl * 3).div_ceil(10))
            }
        };
        let mut cka_mask = active_stages_mask(num_layers) & !active_stages_mask(skip_low);
        if let Some(forced) = layer_mask_override {
            cka_mask |= forced & active_stages_mask(num_layers);
        }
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
                Self::Ministral { model, .. } | Self::Mistral3Gguf { model, .. } => {
                    model.probe_pre_rope_q(enc.get_ids(), cka_mask)?
                }
            };
            for (layer_idx, vec) in captured {
                per_layer[layer_idx].push(vec);
            }
        }

        let art = calibrate_from_probes_with_layer_mask(
            &per_layer,
            &probes,
            expected_fp,
            geom,
            CalibrationConfig {
                cka_target_layers: 4,
                prior_rank: 8,
                steer_max_rad: DEFAULT_STEER_MAX_RAD,
                sig_policy: SigMatchPolicy::HAMMING_32,
                simhash_mode: SimHashMode::AlignedRademacher,
            },
            layer_mask_override,
        )
        .ok_or("failed to calibrate real-GPU CalibrationProfile")?;
        if layer_mask_override.is_some() {
            return Ok((art, expected_fp, false));
        }
        let encoded = art.encode()?;
        if let Some(parent) = cache_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(cache_path, &encoded)?;
        Ok((art, expected_fp, false))
    }

    /// Runs deterministic greedy decoding with optional GPU-native `SO(2)` RoPE steering.
    ///
    /// # Errors
    /// Returns an error on tokenization, sequence overflow, or device failure.
    pub fn generate_greedy(
        &mut self,
        formatted_prompt: &str,
        offset: usize,
        steering_vector: Option<&ScaledVector64>,
        calibration: Option<&CalibrationProfile>,
        max_tokens: usize,
        capture_first_logits: bool,
    ) -> Result<GenOutput, Box<dyn std::error::Error>> {
        let geom = self.geometry();
        let t0 = Instant::now();
        match self {
            Self::Phi4 {
                model, tokenizer, ..
            } => {
                let (steer, mask) = match (steering_vector, calibration) {
                    (Some(cv), Some(pb)) => {
                        let deltas = scaled_vector_phase_deltas_rad(geom, cv, pb.steer_max_rad);
                        (
                            Some(phi4::GpuSteer::from_deltas(&deltas, model.device())?),
                            pb.layer_mask,
                        )
                    }
                    _ => (None, 0),
                };
                let steer_arg = steer.as_ref().map(|s| (s, mask));
                let (rep, first_logits) = model.generate_greedy_with_offset(
                    tokenizer,
                    formatted_prompt,
                    offset,
                    steer_arg,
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
            }
            | Self::Mistral3Gguf {
                model, tokenizer, ..
            } => {
                let (steer, mask) = match (steering_vector, calibration) {
                    (Some(cv), Some(pb)) => {
                        let deltas = scaled_vector_phase_deltas_rad(geom, cv, pb.steer_max_rad);
                        (
                            Some(ministral::GpuSteer::from_deltas(&deltas, model.device())?),
                            pb.layer_mask,
                        )
                    }
                    _ => (None, 0),
                };
                let steer_arg = steer.as_ref().map(|s| (s, mask));
                let (rep, first_logits) = model.generate_greedy_with_offset(
                    tokenizer,
                    formatted_prompt,
                    offset,
                    steer_arg,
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

    /// Empirically measures (a) single-pass vs chunked prefill parity on `chunk_prompt` (expected
    /// `> prefill_chunk` tokens so chunk boundaries are genuinely exercised) and (b) `F32` KV vs
    /// `F16` KV cache parity across `short_prompts`, restoring the original [`ModelConfig`].
    ///
    /// # Errors
    /// Returns an error on inference failure.
    pub fn measure_prefill_and_kv_parity(
        &mut self,
        chunk_prompt: &str,
        short_prompts: &[&str],
    ) -> Result<PrefillParityReport, Box<dyn std::error::Error>> {
        let orig_cfg = self.config();
        let chunk_chat = self.format_chat(None, chunk_prompt);
        let chunk_toks = self.count_tokens(&chunk_chat)?;

        // (a) Single-pass F32 vs chunked F32 on a >512-token prompt.
        self.set_kv_dtype(KvDType::F32);
        self.set_prefill_chunk(usize::MAX);
        self.clear_kv_cache();
        let single_out = self.generate_greedy(&chunk_chat, 0, None, None, 1, true)?;
        self.clear_kv_cache();

        self.set_prefill_chunk(orig_cfg.prefill_chunk);
        let chunked_out = self.generate_greedy(&chunk_chat, 0, None, None, 1, true)?;
        self.clear_kv_cache();

        let (chunk_kl, chunk_max_d) = match (
            single_out.first_logits.as_deref(),
            chunked_out.first_logits.as_deref(),
        ) {
            (Some(a), Some(b)) => kl_and_max_abs(a, b),
            _ => (0.0, 0.0),
        };
        let chunk_match = single_out.token_ids.first() == chunked_out.token_ids.first();

        // (b) F32 KV vs F16 KV across short probes (16 greedy decode steps each).
        let mut kl_sum = 0.0_f64;
        let mut max_kl = 0.0_f64;
        let mut max_d = 0.0_f64;
        let mut first_matches = 0usize;
        let mut seq_matches = 0usize;

        for &prompt in short_prompts {
            let chat = self.format_chat(None, prompt);
            self.set_kv_dtype(KvDType::F32);
            self.clear_kv_cache();
            let f32_out = self.generate_greedy(&chat, 0, None, None, 16, true)?;
            self.clear_kv_cache();

            self.set_kv_dtype(KvDType::F16);
            self.clear_kv_cache();
            let f16_out = self.generate_greedy(&chat, 0, None, None, 16, true)?;
            self.clear_kv_cache();

            if let (Some(a), Some(b)) = (
                f32_out.first_logits.as_deref(),
                f16_out.first_logits.as_deref(),
            ) {
                let (kl, md) = kl_and_max_abs(a, b);
                kl_sum += kl;
                max_kl = max_kl.max(kl);
                max_d = max_d.max(md);
            }
            if f32_out.token_ids.first() == f16_out.token_ids.first() {
                first_matches += 1;
            }
            if f32_out.token_ids == f16_out.token_ids {
                seq_matches += 1;
            }
        }

        // Restore original config cleanly.
        self.set_kv_dtype(orig_cfg.kv_dtype);
        self.set_prefill_chunk(orig_cfg.prefill_chunk);
        self.clear_kv_cache();

        let n = short_prompts.len().max(1) as f64;
        Ok(PrefillParityReport {
            chunk_test_tokens: chunk_toks,
            tested_chunk_size: orig_cfg.prefill_chunk,
            chunk_vs_single_kl: chunk_kl,
            chunk_vs_single_max_abs_dlogit: chunk_max_d,
            chunk_vs_single_greedy_match: chunk_match,
            kv_parity_probes: short_prompts.len(),
            f32_vs_f16_mean_kl: kl_sum / n,
            f32_vs_f16_max_kl: max_kl,
            f32_vs_f16_max_abs_dlogit: max_d,
            f32_vs_f16_first_tok_matches: first_matches,
            f32_vs_f16_full_seq_matches: seq_matches,
        })
    }
}

/// Expands grouped-query KV heads `[B, n_kv, S, D]` -> `[B, n_kv * n_rep, S, D]`.
///
/// # Errors
/// Returns a Candle error on invalid tensor rank or reshape failure.
pub fn repeat_kv(x: Tensor, n_rep: usize) -> CResult<Tensor> {
    if n_rep == 1 {
        return Ok(x);
    }
    let (b, n_kv, s, d) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((b, n_kv, n_rep, s, d))?
        .reshape((b, n_kv * n_rep, s, d))
}

/// Builds an additive causal attention mask `[1, 1, seq_len, offset + seq_len]` (`0.0` allowed,
/// `-inf` masked) supporting both initial (`offset == 0`) and chunked (`offset > 0`) prefill.
///
/// # Errors
/// Returns a Candle error if device allocation fails.
pub fn build_causal_mask(seq_len: usize, offset: usize, dev: &Device) -> CResult<Tensor> {
    let total = offset + seq_len;
    let mut data = Vec::with_capacity(seq_len * total);
    for i in 0..seq_len {
        let pos = offset + i;
        for j in 0..total {
            data.push(if j <= pos { 0.0_f32 } else { f32::NEG_INFINITY });
        }
    }
    Tensor::from_vec(data, (1, 1, seq_len, total), dev)
}

/// Mean-pools per-layer `[dim]` vectors over layers selected by `selected_mask`.
#[must_use]
pub fn mean_pool_layers_dim(
    captured: &[(usize, Vec<f32>)],
    selected_mask: u64,
    dim: usize,
) -> Vec<f32> {
    let mut acc = vec![0.0_f64; dim];
    let mut count = 0usize;
    for (idx, vec) in captured {
        if ((selected_mask >> *idx) & 1) != 0 && vec.len() == dim {
            for (a, &v) in acc.iter_mut().zip(vec.iter()) {
                *a += f64::from(v);
            }
            count += 1;
        }
    }
    if count == 0 {
        return vec![0.0_f32; dim];
    }
    let inv = 1.0 / (count as f64);
    acc.into_iter().map(|s| (s * inv) as f32).collect()
}

/// Averages per-token activations across `selected_mask` layers, returning `(macro_q, micro_tokens)`.
#[must_use]
pub fn pool_macro_and_micro_tokens(
    captured: &[(usize, Vec<Vec<f32>>)],
    seq_len: usize,
    selected_mask: u64,
    dim: usize,
    prefix_len: usize,
    suffix_len: usize,
) -> MacroMicroPair {
    let mut layer_avg: Vec<Vec<f64>> = (0..seq_len).map(|_| vec![0.0_f64; dim]).collect();
    let mut layer_count = 0usize;
    for (idx, per_tok) in captured {
        if ((selected_mask >> *idx) & 1) != 0 && per_tok.len() == seq_len {
            for (dst, src) in layer_avg.iter_mut().zip(per_tok.iter()) {
                for (a, &v) in dst.iter_mut().zip(src.iter()) {
                    *a += f64::from(v);
                }
            }
            layer_count += 1;
        }
    }
    if layer_count == 0 || seq_len == 0 {
        return (vec![0.0_f32; dim], Vec::new());
    }
    let inv_l = 1.0 / (layer_count as f64);
    let all_tokens: Vec<Vec<f32>> = layer_avg
        .into_iter()
        .map(|row| row.into_iter().map(|s| (s * inv_l) as f32).collect())
        .collect();

    let mut macro_acc = vec![0.0_f64; dim];
    for tok in &all_tokens {
        for (a, &v) in macro_acc.iter_mut().zip(tok.iter()) {
            *a += f64::from(v);
        }
    }
    let inv_s = 1.0 / (seq_len as f64);
    let macro_q: Vec<f32> = macro_acc.into_iter().map(|s| (s * inv_s) as f32).collect();

    let content_start = prefix_len.min(seq_len);
    let content_end = seq_len.saturating_sub(suffix_len).max(content_start);
    let micro_tokens = if content_end > content_start {
        all_tokens[content_start..content_end].to_vec()
    } else {
        all_tokens
    };
    (macro_q, micro_tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunked_causal_mask_matches_full_causal_mask_slices() {
        let full = build_causal_mask(6, 0, &Device::Cpu)
            .expect("full mask")
            .squeeze(0)
            .expect("sq0")
            .squeeze(0)
            .expect("sq1")
            .to_vec2::<f32>()
            .expect("vec2");
        let chunk2 = build_causal_mask(3, 3, &Device::Cpu)
            .expect("chunk2 mask")
            .squeeze(0)
            .expect("sq0")
            .squeeze(0)
            .expect("sq1")
            .to_vec2::<f32>()
            .expect("vec2");
        for row in 0..3 {
            assert_eq!(chunk2[row], full[row + 3]);
        }
    }

    #[test]
    fn kv_dtype_and_model_config_defaults_meet_8k_f16_spec() {
        let cfg = ModelConfig::default();
        assert!(cfg.max_seq_len >= 8_192);
        assert_eq!(cfg.prefill_chunk, 512);
        assert_eq!(cfg.kv_dtype, KvDType::F16);
        assert_eq!(KvDType::parse("F16"), Some(KvDType::F16));
        assert_eq!(KvDType::parse("f32"), Some(KvDType::F32));
        assert_eq!(KvDType::parse("bf16"), None);
    }
}
