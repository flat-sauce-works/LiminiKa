// name: archive/eval/candle_eval/src/models/mistral3_gguf.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Dynamic metadata-driven `mistral3` GGUF loader (`Ministral-3-8B` / `Ministral-3-14B`
//! `Q4_K_M`). Every architecture parameter (layers, widths, heads, `rope.freq_base`, YaRN,
//! query temperature, tied embeddings) is read from the GGUF header instead of hardcoded, and
//! `token_embd.weight` stays in CPU RAM so only the quantized body and `output.weight` occupy
//! device memory (`#![forbid(unsafe_code)]`).

use std::fs::File;
use std::path::Path;

use candle_core::quantized::{QMatMul, gguf_file};
use candle_core::{Device, Tensor};
use candle_nn::{Embedding, RmsNorm};
use liminika_llm::RopeLayout;

use super::ModelConfig;
use super::ministral::{Ministral3Q4K, MinistralLayer, Mistral3Spec};

/// Parsed `mistral3` GGUF header summary plus the derived [`Mistral3Spec`].
#[derive(Debug, Clone, PartialEq)]
pub struct Mistral3Gguf {
    /// `general.architecture` (must be `mistral3`).
    pub architecture: String,
    /// Derived dynamic architecture parameters.
    pub spec: Mistral3Spec,
    /// `true` when the file has no `output.weight` (head tied to `token_embd.weight`).
    pub tie_word_embeddings: bool,
    /// `{arch}.context_length` declared by the file.
    pub context_length: u64,
    /// `general.file_type` (`15` = `Q4_K_M`).
    pub file_type: u32,
    /// Total tensor count of the file.
    pub tensor_count: usize,
    /// `{arch}.rope.scaling.type` (expected `yarn`).
    pub rope_scaling_type: String,
    /// `{arch}.rope.scaling.yarn_log_multiplier` when present.
    pub yarn_log_multiplier: Option<f64>,
}

fn md_f64(ct: &gguf_file::Content, key: &str) -> Result<f64, String> {
    let v = ct
        .metadata
        .get(key)
        .ok_or_else(|| format!("missing GGUF metadata '{key}'"))?;
    v.to_f32()
        .map(f64::from)
        .or_else(|_| v.to_f64())
        .map_err(|e| format!("GGUF metadata '{key}' is not a float: {e}"))
}

fn md_usize(ct: &gguf_file::Content, key: &str) -> Result<usize, String> {
    let v = ct
        .metadata
        .get(key)
        .ok_or_else(|| format!("missing GGUF metadata '{key}'"))?;
    if let Ok(x) = v.to_u32() {
        return Ok(x as usize);
    }
    v.to_u64()
        .map(|x| x as usize)
        .map_err(|e| format!("GGUF metadata '{key}' is not an unsigned integer: {e}"))
}

impl Mistral3Gguf {
    /// Parses and validates the GGUF header of a `mistral3` model.
    ///
    /// `rope_layout` is the pair layout of the stored `Q`/`K` rows (see
    /// [`Self::detect_rope_layout`]).
    ///
    /// # Errors
    /// Returns a message if the architecture is not `mistral3`, a required key is missing, or the
    /// derived geometry is unsupported.
    pub fn from_content(ct: &gguf_file::Content, rope_layout: RopeLayout) -> Result<Self, String> {
        let architecture = ct
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok().cloned())
            .ok_or("missing general.architecture")?;
        if architecture != "mistral3" {
            return Err(format!(
                "unsupported GGUF architecture '{architecture}' (expected mistral3)"
            ));
        }
        let a = architecture.as_str();
        let key = |suffix: &str| format!("{a}.{suffix}");
        let num_layers = md_usize(ct, &key("block_count"))?;
        let hidden_size = md_usize(ct, &key("embedding_length"))?;
        let intermediate_size = md_usize(ct, &key("feed_forward_length"))?;
        let num_heads = md_usize(ct, &key("attention.head_count"))?;
        let num_kv_heads = md_usize(ct, &key("attention.head_count_kv"))?;
        let head_dim = md_usize(ct, &key("attention.key_length"))?;
        let rope_dim = md_usize(ct, &key("rope.dimension_count"))?;
        if rope_dim != head_dim {
            return Err(format!(
                "partial rotary (rope.dimension_count {rope_dim} != head_dim {head_dim}) is unsupported"
            ));
        }
        let rope_theta = md_f64(ct, &key("rope.freq_base"))?;
        let rms_eps = md_f64(ct, &key("attention.layer_norm_rms_epsilon"))?;
        let rope_scaling_type = ct
            .metadata
            .get(&key("rope.scaling.type"))
            .and_then(|v| v.to_string().ok().cloned())
            .unwrap_or_default();
        if rope_scaling_type != "yarn" {
            return Err(format!(
                "unsupported rope scaling '{rope_scaling_type}' (expected yarn)"
            ));
        }
        let yarn_factor = md_f64(ct, &key("rope.scaling.factor"))?;
        let yarn_beta_fast = md_f64(ct, &key("rope.scaling.yarn_beta_fast"))?;
        let yarn_beta_slow = md_f64(ct, &key("rope.scaling.yarn_beta_slow"))?;
        let yarn_orig_max_pos = md_usize(ct, &key("rope.scaling.original_context_length"))?;
        let llama4_beta = md_f64(ct, &key("attention.temperature_scale")).unwrap_or(0.0);
        let yarn_log_multiplier = md_f64(ct, &key("rope.scaling.yarn_log_multiplier")).ok();
        let context_length = ct
            .metadata
            .get(&key("context_length"))
            .and_then(|v| v.to_u64().ok().or_else(|| v.to_u32().ok().map(u64::from)))
            .unwrap_or(0);
        let file_type = ct
            .metadata
            .get("general.file_type")
            .and_then(|v| v.to_u32().ok())
            .unwrap_or(0);
        let spec = Mistral3Spec {
            num_layers,
            hidden_size,
            intermediate_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            yarn_factor,
            yarn_orig_max_pos,
            yarn_beta_fast,
            yarn_beta_slow,
            rms_eps,
            llama4_beta,
            rope_layout,
        };
        spec.validate()?;
        Ok(Self {
            architecture,
            spec,
            tie_word_embeddings: !ct.tensor_infos.contains_key("output.weight"),
            context_length,
            file_type,
            tensor_count: ct.tensor_infos.len(),
            rope_scaling_type,
            yarn_log_multiplier,
        })
    }

    /// Reads only the GGUF header of `gguf_path` (no tensor data).
    ///
    /// # Errors
    /// Returns an error if the file cannot be opened or parsed, or the header is unsupported.
    pub fn read_header(
        gguf_path: &Path,
        rope_layout: RopeLayout,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let mut file = File::open(gguf_path)?;
        let ct = gguf_file::Content::read(&mut file)?;
        Ok(Self::from_content(&ct, rope_layout)?)
    }

    /// Loads a `mistral3` GGUF onto `dev` with `token_embd.weight` held dequantized in CPU RAM.
    ///
    /// # Errors
    /// Returns an error if the header is unsupported, a tensor is missing, or device allocation
    /// fails.
    pub fn load(
        gguf_path: &Path,
        dev: &Device,
        config: ModelConfig,
        rope_layout: RopeLayout,
    ) -> Result<(Ministral3Q4K, Self), Box<dyn std::error::Error>> {
        let mut file = File::open(gguf_path)?;
        let ct = gguf_file::Content::read(&mut file)?;
        let meta = Self::from_content(&ct, rope_layout)?;
        let spec = meta.spec;

        let embed_w = ct
            .tensor(&mut file, "token_embd.weight", &Device::Cpu)?
            .dequantize(&Device::Cpu)?;
        let embed_cpu = Embedding::new(embed_w, spec.hidden_size);
        let head_key = if meta.tie_word_embeddings {
            "token_embd.weight"
        } else {
            "output.weight"
        };
        let lm_head = QMatMul::from_qtensor(ct.tensor(&mut file, head_key, dev)?)?;

        let norm = |file: &mut File, name: &str| -> Result<RmsNorm, Box<dyn std::error::Error>> {
            let w: Tensor = ct.tensor(file, name, dev)?.dequantize(dev)?;
            Ok(RmsNorm::new(w, spec.rms_eps))
        };
        let output_norm = norm(&mut file, "output_norm.weight")?;

        let mut layers = Vec::with_capacity(spec.num_layers);
        for i in 0..spec.num_layers {
            let p = format!("blk.{i}");
            let attn_norm = norm(&mut file, &format!("{p}.attn_norm.weight"))?;
            let ffn_norm = norm(&mut file, &format!("{p}.ffn_norm.weight"))?;
            let mut qm = |suffix: &str| -> Result<QMatMul, Box<dyn std::error::Error>> {
                Ok(QMatMul::from_qtensor(ct.tensor(
                    &mut file,
                    &format!("{p}.{suffix}.weight"),
                    dev,
                )?)?)
            };
            let q_proj = qm("attn_q")?;
            let k_proj = qm("attn_k")?;
            let v_proj = qm("attn_v")?;
            let o_proj = qm("attn_output")?;
            let gate_proj = qm("ffn_gate")?;
            let up_proj = qm("ffn_up")?;
            let down_proj = qm("ffn_down")?;
            layers.push(MinistralLayer {
                attn_norm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                ffn_norm,
                gate_proj,
                up_proj,
                down_proj,
                kv_cache: None,
            });
        }
        let model =
            Ministral3Q4K::from_parts(spec, embed_cpu, layers, output_norm, lm_head, dev, config)?;
        Ok((model, meta))
    }

    /// Chooses between `HalfSplit` and `Interleaved` RoPE pairing by the next-token negative
    /// log-likelihood of a fixed neutral sentence (lower is correct). Returns
    /// `(layout, nll_half_split, nll_interleaved)` and leaves the model set to the winner.
    ///
    /// # Errors
    /// Returns an error on tokenization or inference failure.
    pub fn detect_rope_layout(
        model: &mut Ministral3Q4K,
        ids: &[u32],
    ) -> Result<(RopeLayout, f64, f64), Box<dyn std::error::Error>> {
        model.set_rope_layout(RopeLayout::HalfSplit)?;
        let nll_half = model.sentence_nll(ids)?;
        model.set_rope_layout(RopeLayout::Interleaved)?;
        let nll_inter = model.sentence_nll(ids)?;
        let winner = if nll_inter < nll_half {
            RopeLayout::Interleaved
        } else {
            RopeLayout::HalfSplit
        };
        model.set_rope_layout(winner)?;
        Ok((winner, nll_half, nll_inter))
    }
}
