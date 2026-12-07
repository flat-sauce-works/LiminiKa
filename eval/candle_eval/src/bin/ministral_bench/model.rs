// name: eval/candle_eval/src/bin/ministral_bench/model.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Self-contained `Ministral-3-3B-Instruct-2512` safe BF16->`Q4_K` CUDA inference with YaRN RoPE,
//! pre-RoPE macro/micro query activation probes, and zero-round-trip GPU-native RoPE steering
//! (`#![forbid(unsafe_code)]`).

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{D, DType, Device, IndexOp, Module, Result as CResult, Tensor};
use candle_nn::{Embedding, RmsNorm};
use liminika_llm::{RopeGeometry, RopeLayout};
use tokenizers::Tokenizer;

pub const NUM_LAYERS: usize = 26;
pub const HIDDEN_SIZE: usize = 3072;
pub const NUM_HEADS: usize = 32;
pub const NUM_KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const ROTARY_DIM: usize = 128;
pub const ROPE_THETA: f64 = 1_000_000.0;
pub const YARN_FACTOR: f64 = 16.0;
pub const YARN_ORIG_MAX_POS: usize = 16_384;
pub const YARN_BETA_FAST: f64 = 32.0;
pub const YARN_BETA_SLOW: f64 = 1.0;
pub const RMS_EPS: f64 = 1e-5;
pub const MAX_SEQ_LEN: usize = 2048;
pub const BOS_ID: u32 = 1;
pub const EOS_ID: u32 = 2;

/// Immutable `Ministral-3-3B` RoPE geometry shared by CPU reference and GPU kernels.
pub const fn ministral3_geometry() -> RopeGeometry {
    RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: HEAD_DIM,
        rotary_dim: ROTARY_DIM,
        num_q_heads: NUM_HEADS,
        num_kv_heads: NUM_KV_HEADS,
        num_layers: NUM_LAYERS,
    }
}

/// Per-head phase steering tables resident on the GPU (`[1, heads, 1, rotary_dim / 2]`, `f32`).
pub struct GpuSteer {
    cos: Tensor,
    sin: Tensor,
}

impl GpuSteer {
    /// Builds device-resident `cos(theta_h)` / `sin(theta_h)` broadcast tables from per-head angles.
    pub fn from_deltas(deltas_rad: &[f32], dev: &Device) -> CResult<Self> {
        let half = ROTARY_DIM / 2;
        let mut cos_v = Vec::with_capacity(NUM_HEADS * half);
        let mut sin_v = Vec::with_capacity(NUM_HEADS * half);
        for h in 0..NUM_HEADS {
            let theta = deltas_rad.get(h).copied().unwrap_or(0.0);
            let (s, c) = theta.sin_cos();
            for _ in 0..half {
                cos_v.push(c);
                sin_v.push(s);
            }
        }
        let cos = Tensor::from_vec(cos_v, (1, NUM_HEADS, 1, half), dev)?;
        let sin = Tensor::from_vec(sin_v, (1, NUM_HEADS, 1, half), dev)?;
        Ok(Self { cos, sin })
    }

    fn rotate_halves(&self, x1: &Tensor, x2: &Tensor) -> CResult<(Tensor, Tensor)> {
        let r1 = (x1.broadcast_mul(&self.cos)? - x2.broadcast_mul(&self.sin)?)?;
        let r2 = (x1.broadcast_mul(&self.sin)? + x2.broadcast_mul(&self.cos)?)?;
        Ok((r1, r2))
    }
}

/// YaRN RoPE cache matching Hugging Face `_compute_yarn_parameters` for `Ministral-3-3B`.
pub struct YarnRotaryTable {
    cos: Tensor,
    sin: Tensor,
}

impl YarnRotaryTable {
    pub fn new(dev: &Device) -> CResult<Self> {
        let half = ROTARY_DIM / 2;
        let dim_f = ROTARY_DIM as f64;
        let orig_max = YARN_ORIG_MAX_POS as f64;
        let find_corr = |num_rot: f64| -> f64 {
            (dim_f * (orig_max / (num_rot * 2.0 * std::f64::consts::PI)).ln())
                / (2.0 * ROPE_THETA.ln())
        };
        let low = find_corr(YARN_BETA_FAST).floor().max(0.0);
        let high = find_corr(YARN_BETA_SLOW)
            .ceil()
            .min((ROTARY_DIM - 1) as f64);
        let span = (high - low).max(1e-3);

        let mut inv_freq = Vec::with_capacity(half);
        for i in 0..half {
            let base = 1.0_f64 / ROPE_THETA.powf((2 * i) as f64 / dim_f);
            let inv_interp = base / YARN_FACTOR;
            let ramp = (((i as f64) - low) / span).clamp(0.0, 1.0);
            let extrap = 1.0 - ramp;
            inv_freq.push((inv_interp * (1.0 - extrap) + base * extrap) as f32);
        }

        let mut cos_vals = Vec::with_capacity(MAX_SEQ_LEN * half);
        let mut sin_vals = Vec::with_capacity(MAX_SEQ_LEN * half);
        for pos in 0..MAX_SEQ_LEN {
            let p = pos as f32;
            for &f in &inv_freq {
                let angle = p * f;
                cos_vals.push(angle.cos());
                sin_vals.push(angle.sin());
            }
        }
        let cos = Tensor::from_vec(cos_vals, (MAX_SEQ_LEN, half), dev)?;
        let sin = Tensor::from_vec(sin_vals, (MAX_SEQ_LEN, half), dev)?;
        Ok(Self { cos, sin })
    }

    /// Applies full-rotary `HalfSplit` YaRN RoPE on `[1, heads, seq_len, 128]`, optionally fusing
    /// GPU-native per-head `SO(2)` steering rotation.
    pub fn apply(&self, x: &Tensor, offset: usize, steer: Option<&GpuSteer>) -> CResult<Tensor> {
        let (_b, _h, seq_len, _d) = x.dims4()?;
        let half = ROTARY_DIM / 2;
        let x1 = x.narrow(D::Minus1, 0, half)?;
        let x2 = x.narrow(D::Minus1, half, half)?;

        let cos = self
            .cos
            .narrow(0, offset, seq_len)?
            .unsqueeze(0)?
            .unsqueeze(0)?;
        let sin = self
            .sin
            .narrow(0, offset, seq_len)?
            .unsqueeze(0)?
            .unsqueeze(0)?;

        let r1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
        let r2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;
        let (r1, r2) = match steer {
            Some(s) => s.rotate_halves(&r1, &r2)?,
            None => (r1, r2),
        };
        Tensor::cat(&[&r1, &r2], D::Minus1)
    }
}

struct MinistralLayer {
    attn_norm: RmsNorm,
    q_proj: QMatMul,
    k_proj: QMatMul,
    v_proj: QMatMul,
    o_proj: QMatMul,
    ffn_norm: RmsNorm,
    gate_proj: QMatMul,
    up_proj: QMatMul,
    down_proj: QMatMul,
    kv_cache: Option<(Tensor, Tensor)>,
}

pub struct Ministral3Q4K {
    embed_cpu: Embedding,
    layers: Vec<MinistralLayer>,
    output_norm: RmsNorm,
    lm_head: QMatMul,
    rope: YarnRotaryTable,
    device: Device,
}

/// Return type of [`Ministral3Q4K::generate_greedy_with_offset`].
pub type GenWithLogitsResult = Result<(GenReport, Option<Vec<f32>>), Box<dyn std::error::Error>>;

/// Deterministic greedy generation report.
pub struct GenReport {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub ttft_ms: f64,
    pub tok_per_s: f64,
}

fn quantize_q4k(
    tensors: &mut HashMap<String, Tensor>,
    key: &str,
    dev: &Device,
) -> Result<QMatMul, Box<dyn std::error::Error>> {
    let w = tensors
        .remove(key)
        .ok_or_else(|| format!("missing tensor '{key}'"))?
        .to_dtype(DType::F32)?
        .to_device(dev)?;
    let qt = QTensor::quantize(&w, GgmlDType::Q4K)?;
    Ok(QMatMul::from_qtensor(qt)?)
}

fn load_rms(
    tensors: &mut HashMap<String, Tensor>,
    key: &str,
    dev: &Device,
) -> Result<RmsNorm, Box<dyn std::error::Error>> {
    let w = tensors
        .remove(key)
        .ok_or_else(|| format!("missing norm tensor '{key}'"))?
        .to_dtype(DType::F32)?
        .to_device(dev)?;
    Ok(RmsNorm::new(w, RMS_EPS))
}

impl Ministral3Q4K {
    /// Safely loads `Ministral-3-3B-Instruct-2512` safetensors shards (`0 unsafe`) and quantizes
    /// only the `language_model.model.*` text backbone on-the-fly to `Q4_K` on `dev`.
    pub fn load_on_the_fly_q4k(
        model_dir: &Path,
        dev: &Device,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let shard_names = [
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ];
        let mut lm_tensors: HashMap<String, Tensor> = HashMap::new();
        for name in shard_names {
            let shard_path = model_dir.join(name);
            let loaded = candle_core::safetensors::load(&shard_path, &Device::Cpu)?;
            for (k, v) in loaded {
                if k.starts_with("language_model.model.") {
                    lm_tensors.insert(k, v);
                }
            }
        }

        let embed_w = lm_tensors
            .remove("language_model.model.embed_tokens.weight")
            .ok_or("missing language_model.model.embed_tokens.weight")?
            .to_dtype(DType::F32)?;
        let embed_gpu = embed_w.to_device(dev)?;
        let lm_head = QMatMul::from_qtensor(QTensor::quantize(&embed_gpu, GgmlDType::Q4K)?)?;
        drop(embed_gpu);
        let embed_cpu = Embedding::new(embed_w, HIDDEN_SIZE);

        let output_norm = load_rms(&mut lm_tensors, "language_model.model.norm.weight", dev)?;

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for i in 0..NUM_LAYERS {
            let p = format!("language_model.model.layers.{i}");
            let attn_norm = load_rms(&mut lm_tensors, &format!("{p}.input_layernorm.weight"), dev)?;
            let ffn_norm = load_rms(
                &mut lm_tensors,
                &format!("{p}.post_attention_layernorm.weight"),
                dev,
            )?;
            let q_proj = quantize_q4k(
                &mut lm_tensors,
                &format!("{p}.self_attn.q_proj.weight"),
                dev,
            )?;
            let k_proj = quantize_q4k(
                &mut lm_tensors,
                &format!("{p}.self_attn.k_proj.weight"),
                dev,
            )?;
            let v_proj = quantize_q4k(
                &mut lm_tensors,
                &format!("{p}.self_attn.v_proj.weight"),
                dev,
            )?;
            let o_proj = quantize_q4k(
                &mut lm_tensors,
                &format!("{p}.self_attn.o_proj.weight"),
                dev,
            )?;
            let gate_proj =
                quantize_q4k(&mut lm_tensors, &format!("{p}.mlp.gate_proj.weight"), dev)?;
            let up_proj = quantize_q4k(&mut lm_tensors, &format!("{p}.mlp.up_proj.weight"), dev)?;
            let down_proj =
                quantize_q4k(&mut lm_tensors, &format!("{p}.mlp.down_proj.weight"), dev)?;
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

        let rope = YarnRotaryTable::new(dev)?;
        Ok(Self {
            embed_cpu,
            layers,
            output_norm,
            lm_head,
            rope,
            device: dev.clone(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn clear_kv_cache(&mut self) {
        for layer in &mut self.layers {
            layer.kv_cache = None;
        }
    }

    pub fn kv_len(&self) -> usize {
        self.layers
            .first()
            .and_then(|l| l.kv_cache.as_ref())
            .and_then(|(k, _)| k.dim(2).ok())
            .unwrap_or(0)
    }

    /// Runs one isolated prefill probe returning mean-pooled pre-RoPE query activations
    /// `[NUM_HEADS * ROTARY_DIM]` for every layer in `layer_mask`.
    pub fn probe_pre_rope_q(
        &self,
        tokens: &[u32],
        layer_mask: u64,
    ) -> CResult<Vec<(usize, Vec<f32>)>> {
        let seq_len = tokens.len();
        let ids_cpu = Tensor::new(tokens, &Device::Cpu)?.unsqueeze(0)?;
        let mut h = self.embed_cpu.forward(&ids_cpu)?.to_device(&self.device)?;

        let q_dim = NUM_HEADS * HEAD_DIM;
        let scale = 1.0 / (HEAD_DIM as f64).sqrt();
        let mask = if seq_len > 1 {
            Some(build_causal_mask(seq_len, 0, &self.device)?)
        } else {
            None
        };

        let mut captured = Vec::new();
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let norm_h = layer.attn_norm.forward(&h)?;
            let q = layer
                .q_proj
                .forward(&norm_h)?
                .reshape((1, seq_len, NUM_HEADS, HEAD_DIM))?
                .transpose(1, 2)?
                .contiguous()?;
            let k = layer
                .k_proj
                .forward(&norm_h)?
                .reshape((1, seq_len, NUM_KV_HEADS, HEAD_DIM))?
                .transpose(1, 2)?
                .contiguous()?;
            let v = layer
                .v_proj
                .forward(&norm_h)?
                .reshape((1, seq_len, NUM_KV_HEADS, HEAD_DIM))?
                .transpose(1, 2)?
                .contiguous()?;

            if ((layer_mask >> l_idx) & 1) != 0 {
                let pooled = q
                    .mean(2)?
                    .squeeze(0)?
                    .flatten_all()?
                    .to_dtype(DType::F32)?
                    .to_vec1::<f32>()?;
                captured.push((l_idx, pooled));
            }

            let q = self.rope.apply(&q, 0, None)?;
            let k = self.rope.apply(&k, 0, None)?;
            let k = repeat_kv(k, NUM_HEADS / NUM_KV_HEADS)?;
            let v = repeat_kv(v, NUM_HEADS / NUM_KV_HEADS)?;

            let mut att = (q
                .contiguous()?
                .matmul(&k.transpose(D::Minus2, D::Minus1)?.contiguous()?)?
                * scale)?;
            if let Some(ref m) = mask {
                att = att.broadcast_add(m)?;
            }
            let probs = candle_nn::ops::softmax_last_dim(&att)?;
            let ctx = probs
                .matmul(&v.contiguous()?)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((1, seq_len, q_dim))?;
            h = (h + layer.o_proj.forward(&ctx)?)?;

            let norm_mlp = layer.ffn_norm.forward(&h)?;
            let gate = layer.gate_proj.forward(&norm_mlp)?;
            let up = layer.up_proj.forward(&norm_mlp)?;
            let mlp_out = layer
                .down_proj
                .forward(&(candle_nn::ops::silu(&gate)? * up)?)?;
            h = (h + mlp_out)?;
        }
        Ok(captured)
    }

    /// Runs one isolated prefill probe returning per-token pre-RoPE query activations
    /// `[seq_len][NUM_HEADS * ROTARY_DIM]` for every layer in `layer_mask`.
    pub fn probe_pre_rope_q_tokens(
        &self,
        tokens: &[u32],
        layer_mask: u64,
    ) -> CResult<Vec<(usize, Vec<Vec<f32>>)>> {
        let seq_len = tokens.len();
        let dim = NUM_HEADS * ROTARY_DIM;
        let ids_cpu = Tensor::new(tokens, &Device::Cpu)?.unsqueeze(0)?;
        let mut h = self.embed_cpu.forward(&ids_cpu)?.to_device(&self.device)?;

        let q_dim = NUM_HEADS * HEAD_DIM;
        let scale = 1.0 / (HEAD_DIM as f64).sqrt();
        let mask = if seq_len > 1 {
            Some(build_causal_mask(seq_len, 0, &self.device)?)
        } else {
            None
        };

        let mut captured = Vec::new();
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let norm_h = layer.attn_norm.forward(&h)?;
            let q = layer
                .q_proj
                .forward(&norm_h)?
                .reshape((1, seq_len, NUM_HEADS, HEAD_DIM))?
                .transpose(1, 2)?
                .contiguous()?;
            let k = layer
                .k_proj
                .forward(&norm_h)?
                .reshape((1, seq_len, NUM_KV_HEADS, HEAD_DIM))?
                .transpose(1, 2)?
                .contiguous()?;
            let v = layer
                .v_proj
                .forward(&norm_h)?
                .reshape((1, seq_len, NUM_KV_HEADS, HEAD_DIM))?
                .transpose(1, 2)?
                .contiguous()?;

            if ((layer_mask >> l_idx) & 1) != 0 {
                let flat = q
                    .squeeze(0)?
                    .transpose(0, 1)?
                    .contiguous()?
                    .flatten_all()?
                    .to_dtype(DType::F32)?
                    .to_vec1::<f32>()?;
                let mut per_tok = Vec::with_capacity(seq_len);
                for t in 0..seq_len {
                    per_tok.push(flat[t * dim..(t + 1) * dim].to_vec());
                }
                captured.push((l_idx, per_tok));
            }

            let q = self.rope.apply(&q, 0, None)?;
            let k = self.rope.apply(&k, 0, None)?;
            let k = repeat_kv(k, NUM_HEADS / NUM_KV_HEADS)?;
            let v = repeat_kv(v, NUM_HEADS / NUM_KV_HEADS)?;

            let mut att = (q
                .contiguous()?
                .matmul(&k.transpose(D::Minus2, D::Minus1)?.contiguous()?)?
                * scale)?;
            if let Some(ref m) = mask {
                att = att.broadcast_add(m)?;
            }
            let probs = candle_nn::ops::softmax_last_dim(&att)?;
            let ctx = probs
                .matmul(&v.contiguous()?)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((1, seq_len, q_dim))?;
            h = (h + layer.o_proj.forward(&ctx)?)?;

            let norm_mlp = layer.ffn_norm.forward(&h)?;
            let gate = layer.gate_proj.forward(&norm_mlp)?;
            let up = layer.up_proj.forward(&norm_mlp)?;
            let mlp_out = layer
                .down_proj
                .forward(&(candle_nn::ops::silu(&gate)? * up)?)?;
            h = (h + mlp_out)?;
        }
        Ok(captured)
    }

    /// Runs one autoregressive step, optionally returning full `f32` logits for KL / `delta_log_prob`.
    pub fn forward_step_with_logits(
        &mut self,
        tokens: &[u32],
        offset: usize,
        steer: Option<&GpuSteer>,
        steer_layer_mask: u64,
        capture_logits: bool,
    ) -> CResult<(u32, Option<Vec<f32>>)> {
        let seq_len = tokens.len();
        let ids_cpu = Tensor::new(tokens, &Device::Cpu)?.unsqueeze(0)?;
        let mut h = self.embed_cpu.forward(&ids_cpu)?.to_device(&self.device)?;

        let q_dim = NUM_HEADS * HEAD_DIM;
        let scale = 1.0 / (HEAD_DIM as f64).sqrt();
        let mask = if seq_len > 1 {
            Some(build_causal_mask(seq_len, offset, &self.device)?)
        } else {
            None
        };

        for (l_idx, layer) in self.layers.iter_mut().enumerate() {
            let norm_h = layer.attn_norm.forward(&h)?;
            let q = layer
                .q_proj
                .forward(&norm_h)?
                .reshape((1, seq_len, NUM_HEADS, HEAD_DIM))?
                .transpose(1, 2)?
                .contiguous()?;
            let k = layer
                .k_proj
                .forward(&norm_h)?
                .reshape((1, seq_len, NUM_KV_HEADS, HEAD_DIM))?
                .transpose(1, 2)?
                .contiguous()?;
            let v = layer
                .v_proj
                .forward(&norm_h)?
                .reshape((1, seq_len, NUM_KV_HEADS, HEAD_DIM))?
                .transpose(1, 2)?
                .contiguous()?;

            let layer_steer = match steer {
                Some(s) if ((steer_layer_mask >> l_idx) & 1) != 0 => Some(s),
                _ => None,
            };
            let q = self.rope.apply(&q, offset, layer_steer)?;
            let k = self.rope.apply(&k, offset, None)?;

            let (k_all, v_all) = match &layer.kv_cache {
                Some((pk, pv)) => (Tensor::cat(&[pk, &k], 2)?, Tensor::cat(&[pv, &v], 2)?),
                None => (k, v),
            };
            layer.kv_cache = Some((k_all.clone(), v_all.clone()));

            let k_rep = repeat_kv(k_all, NUM_HEADS / NUM_KV_HEADS)?;
            let v_rep = repeat_kv(v_all, NUM_HEADS / NUM_KV_HEADS)?;

            let mut att = (q
                .contiguous()?
                .matmul(&k_rep.transpose(D::Minus2, D::Minus1)?.contiguous()?)?
                * scale)?;
            if let Some(ref m) = mask {
                att = att.broadcast_add(m)?;
            }
            let probs = candle_nn::ops::softmax_last_dim(&att)?;
            let ctx = probs
                .matmul(&v_rep.contiguous()?)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((1, seq_len, q_dim))?;
            h = (h + layer.o_proj.forward(&ctx)?)?;

            let norm_mlp = layer.ffn_norm.forward(&h)?;
            let gate = layer.gate_proj.forward(&norm_mlp)?;
            let up = layer.up_proj.forward(&norm_mlp)?;
            let mlp_out = layer
                .down_proj
                .forward(&(candle_nn::ops::silu(&gate)? * up)?)?;
            h = (h + mlp_out)?;
        }

        let last_h = h.i((0, seq_len - 1, ..))?.unsqueeze(0)?;
        let norm_last = self.output_norm.forward(&last_h)?;
        let logits_f32 = self
            .lm_head
            .forward(&norm_last)?
            .squeeze(0)?
            .to_dtype(DType::F32)?;
        let next_tok = logits_f32.argmax(0)?.to_scalar::<u32>()?;
        let captured = if capture_logits {
            Some(logits_f32.to_vec1::<f32>()?)
        } else {
            None
        };
        Ok((next_tok, captured))
    }

    pub fn forward_step(
        &mut self,
        tokens: &[u32],
        offset: usize,
        steer: Option<&GpuSteer>,
        steer_layer_mask: u64,
    ) -> CResult<u32> {
        Ok(self
            .forward_step_with_logits(tokens, offset, steer, steer_layer_mask, false)?
            .0)
    }

    /// Deterministic greedy decoding starting at `offset` (persistent KV when `offset > 0`).
    pub fn generate_greedy_with_offset(
        &mut self,
        tokenizer: &Tokenizer,
        prompt: &str,
        offset: usize,
        steer: Option<(&GpuSteer, u64)>,
        max_tokens: usize,
        capture_first_logits: bool,
    ) -> GenWithLogitsResult {
        let (steer_ref, steer_layer_mask) = match steer {
            Some((s, mask)) => (Some(s), mask),
            None => (None, 0),
        };
        if offset == 0 {
            self.clear_kv_cache();
        }
        let enc = tokenizer
            .encode(prompt, false)
            .map_err(|e| format!("tokenize failed: {e}"))?;
        let prompt_ids: Vec<u32> = enc.get_ids().to_vec();

        let t_start = Instant::now();
        let (mut next_tok, first_logits) = self.forward_step_with_logits(
            &prompt_ids,
            offset,
            steer_ref,
            steer_layer_mask,
            capture_first_logits,
        )?;
        let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;

        let mut generated = Vec::with_capacity(max_tokens);
        let mut pos = offset + prompt_ids.len();
        let t_decode = Instant::now();
        while generated.len() < max_tokens && next_tok != EOS_ID {
            generated.push(next_tok);
            if generated.len() >= max_tokens {
                break;
            }
            next_tok = self.forward_step(&[next_tok], pos, steer_ref, steer_layer_mask)?;
            pos += 1;
        }
        let decode_s = t_decode.elapsed().as_secs_f64();
        let decode_toks = generated.len().saturating_sub(1);
        let tok_per_s = if decode_s > 1e-6 && decode_toks > 0 {
            (decode_toks as f64) / decode_s
        } else {
            0.0
        };
        let text = tokenizer
            .decode(&generated, true)
            .map_err(|e| format!("decode failed: {e}"))?;
        Ok((
            GenReport {
                text,
                token_ids: generated,
                ttft_ms,
                tok_per_s,
            },
            first_logits,
        ))
    }
}

fn repeat_kv(x: Tensor, n_rep: usize) -> CResult<Tensor> {
    if n_rep == 1 {
        return Ok(x);
    }
    let (b, n_kv, s, d) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((b, n_kv, n_rep, s, d))?
        .reshape((b, n_kv * n_rep, s, d))
}

fn build_causal_mask(seq_len: usize, offset: usize, dev: &Device) -> CResult<Tensor> {
    let total = offset + seq_len;
    let mut data = Vec::with_capacity(seq_len * total);
    for i in 0..seq_len {
        let pos = offset + i;
        for j in 0..total {
            data.push(if j <= pos { 0.0f32 } else { f32::NEG_INFINITY });
        }
    }
    Tensor::from_vec(data, (1, 1, seq_len, total), dev)
}

/// Formats a `Ministral-3` first turn (`<s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][INST]...[/INST]`).
pub fn format_ministral_chat(system: Option<&str>, user: &str) -> String {
    match system {
        Some(sys) => format!("<s>[SYSTEM_PROMPT]{sys}[/SYSTEM_PROMPT][INST]{user}[/INST]"),
        None => format!("<s>[INST]{user}[/INST]"),
    }
}

/// Formats a `Ministral-3` follow-up turn appended onto an active persistent KV cache.
pub fn format_ministral_followup(user: &str) -> String {
    format!("</s>[INST]{user}[/INST]")
}

/// Macro pooled vector paired with content-span micro token vectors.
pub type MacroMicroResult = Result<(Vec<f32>, Vec<Vec<f32>>), Box<dyn std::error::Error>>;

/// Extracts macro pooled activation and content-span micro token activations (excluding `<s>[INST]`
/// attention-sink prefix and `[/INST]` suffix) in a single prefill pass.
pub fn extract_prompt_macro_and_micro(
    model: &Ministral3Q4K,
    tokenizer: &Tokenizer,
    prompt_text: &str,
    selected_mask: u64,
) -> MacroMicroResult {
    let dim = NUM_HEADS * ROTARY_DIM;
    let chat = format_ministral_chat(None, prompt_text);
    let enc = tokenizer
        .encode(chat, false)
        .map_err(|e| format!("encode prompt: {e}"))?;
    let ids = enc.get_ids();
    let prefix_len = tokenizer
        .encode("<s>[INST]", false)
        .map(|e| e.get_ids().len())
        .unwrap_or(2);
    let suffix_len = tokenizer
        .encode("[/INST]", false)
        .map(|e| e.get_ids().len())
        .unwrap_or(1);

    let captured = model.probe_pre_rope_q_tokens(ids, selected_mask)?;
    let seq_len = ids.len();
    let mut layer_avg: Vec<Vec<f64>> = (0..seq_len).map(|_| vec![0.0_f64; dim]).collect();
    let mut layer_count = 0usize;
    for (idx, per_tok) in &captured {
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
        return Ok((vec![0.0_f32; dim], Vec::new()));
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
    Ok((macro_q, micro_tokens))
}
