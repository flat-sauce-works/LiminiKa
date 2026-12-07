// name: eval/candle_eval/src/bin/gpu_smoke/model.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Self-contained `Phi-4-mini` GGUF (`Q4_K_M`) CUDA inference with pre-RoPE activation probes and a
//! zero-round-trip GPU-native RoPE phase steering path (`#![forbid(unsafe_code)]`).

use std::fs::File;
use std::path::Path;
use std::time::Instant;

use candle_core::quantized::{QMatMul, gguf_file};
use candle_core::{D, DType, Device, IndexOp, Module, Result as CResult, Tensor};
use candle_nn::{Embedding, RmsNorm};
use liminika_llm::{RopeGeometry, RopeLayout};
use tokenizers::Tokenizer;

pub const NUM_LAYERS: usize = 32;
pub const HIDDEN_SIZE: usize = 3072;
pub const INTERMEDIATE_SIZE: usize = 8192;
pub const NUM_HEADS: usize = 24;
pub const NUM_KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const ROTARY_DIM: usize = 96;
pub const ROPE_THETA: f64 = 10_000.0;
pub const RMS_EPS: f64 = 1e-5;
pub const MAX_SEQ_LEN: usize = 2048;
pub const EOS_END: u32 = 200_020;
pub const EOS_EOT: u32 = 199_999;

/// Immutable `Phi-4-mini` RoPE geometry shared by CPU reference and GPU kernels.
pub const fn phi4_geometry() -> RopeGeometry {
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
///
/// Uploaded exactly once per turn; every decode step then reuses the same device tensors, so
/// steering adds zero host-device transfers on the decode hot path.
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

    /// Rotates the two `HalfSplit` halves `(x1, x2)` of `[1, heads, seq, half]` by per-head angles.
    fn rotate_halves(&self, x1: &Tensor, x2: &Tensor) -> CResult<(Tensor, Tensor)> {
        let r1 = (x1.broadcast_mul(&self.cos)? - x2.broadcast_mul(&self.sin)?)?;
        let r2 = (x1.broadcast_mul(&self.sin)? + x2.broadcast_mul(&self.cos)?)?;
        Ok((r1, r2))
    }

    /// Applies the steering rotation to a full `[1, heads, seq, head_dim]` tensor (rotary channels
    /// only; pass-through channels are untouched). Used by the numerical parity harness.
    #[allow(dead_code)]
    pub fn apply_to_q(&self, q: &Tensor) -> CResult<Tensor> {
        let half = ROTARY_DIM / 2;
        let x1 = q.narrow(D::Minus1, 0, half)?;
        let x2 = q.narrow(D::Minus1, half, half)?;
        let x_pass = q.narrow(D::Minus1, ROTARY_DIM, HEAD_DIM - ROTARY_DIM)?;
        let (r1, r2) = self.rotate_halves(&x1, &x2)?;
        Tensor::cat(&[&r1, &r2, &x_pass], D::Minus1)
    }
}

pub struct RotaryTable {
    cos: Tensor,
    sin: Tensor,
}

impl RotaryTable {
    pub fn new(dev: &Device) -> CResult<Self> {
        let half = ROTARY_DIM / 2;
        let mut inv_freq = Vec::with_capacity(half);
        for i in 0..half {
            let exp = (2 * i) as f64 / (ROTARY_DIM as f64);
            inv_freq.push((1.0 / ROPE_THETA.powf(exp)) as f32);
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

    /// Applies `HalfSplit` RoPE on `[1, heads, seq_len, head_dim]` (first `ROTARY_DIM` channels),
    /// optionally fusing the per-head GPU phase steering rotation into the same pass.
    ///
    /// Per-pair `SO(2)` rotations commute, so rotating after RoPE is mathematically identical to
    /// the pre-RoPE CPU reference (verified numerically by the parity harness).
    pub fn apply(&self, x: &Tensor, offset: usize, steer: Option<&GpuSteer>) -> CResult<Tensor> {
        let (_b, _h, seq_len, _d) = x.dims4()?;
        let half = ROTARY_DIM / 2;
        let x1 = x.narrow(D::Minus1, 0, half)?;
        let x2 = x.narrow(D::Minus1, half, half)?;
        let x_pass = x.narrow(D::Minus1, ROTARY_DIM, HEAD_DIM - ROTARY_DIM)?;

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
        Tensor::cat(&[&r1, &r2, &x_pass], D::Minus1)
    }
}

struct GgufLayer {
    attn_norm: RmsNorm,
    attn_qkv: QMatMul,
    attn_output: QMatMul,
    ffn_norm: RmsNorm,
    ffn_up: QMatMul,
    ffn_down: QMatMul,
    kv_cache: Option<(Tensor, Tensor)>,
}

pub struct Phi4MiniGguf {
    embed_cpu: Embedding,
    layers: Vec<GgufLayer>,
    output_norm: RmsNorm,
    lm_head: QMatMul,
    rope: RotaryTable,
    device: Device,
}

/// Return type of [`Phi4MiniGguf::generate_greedy_with_offset`].
#[allow(dead_code)]
pub type GenWithLogitsResult = Result<(GenReport, Option<Vec<f32>>), Box<dyn std::error::Error>>;

/// Deterministic greedy generation report.
pub struct GenReport {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub ttft_ms: f64,
    pub tok_per_s: f64,
}

impl Phi4MiniGguf {
    pub fn load(gguf_path: &Path, dev: &Device) -> Result<Self, Box<dyn std::error::Error>> {
        let mut file = File::open(gguf_path)?;
        let ct = gguf_file::Content::read(&mut file)?;

        let tok_embd_qt = ct.tensor(&mut file, "token_embd.weight", dev)?;
        let tok_embd_cpu = ct
            .tensor(&mut file, "token_embd.weight", &Device::Cpu)?
            .dequantize(&Device::Cpu)?;
        let embed_cpu = Embedding::new(tok_embd_cpu, HIDDEN_SIZE);
        let lm_head = QMatMul::from_qtensor(tok_embd_qt)?;

        let out_norm_w = ct
            .tensor(&mut file, "output_norm.weight", dev)?
            .dequantize(dev)?;
        let output_norm = RmsNorm::new(out_norm_w, RMS_EPS);

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for i in 0..NUM_LAYERS {
            let p = format!("blk.{i}");
            let attn_norm_w = ct
                .tensor(&mut file, &format!("{p}.attn_norm.weight"), dev)?
                .dequantize(dev)?;
            let ffn_norm_w = ct
                .tensor(&mut file, &format!("{p}.ffn_norm.weight"), dev)?
                .dequantize(dev)?;
            let attn_qkv = QMatMul::from_qtensor(ct.tensor(
                &mut file,
                &format!("{p}.attn_qkv.weight"),
                dev,
            )?)?;
            let attn_output = QMatMul::from_qtensor(ct.tensor(
                &mut file,
                &format!("{p}.attn_output.weight"),
                dev,
            )?)?;
            let ffn_up =
                QMatMul::from_qtensor(ct.tensor(&mut file, &format!("{p}.ffn_up.weight"), dev)?)?;
            let ffn_down = QMatMul::from_qtensor(ct.tensor(
                &mut file,
                &format!("{p}.ffn_down.weight"),
                dev,
            )?)?;
            layers.push(GgufLayer {
                attn_norm: RmsNorm::new(attn_norm_w, RMS_EPS),
                attn_qkv,
                attn_output,
                ffn_norm: RmsNorm::new(ffn_norm_w, RMS_EPS),
                ffn_up,
                ffn_down,
                kv_cache: None,
            });
        }

        let rope = RotaryTable::new(dev)?;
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

    #[allow(dead_code)]
    pub fn rope(&self) -> &RotaryTable {
        &self.rope
    }

    pub fn clear_kv_cache(&mut self) {
        for layer in &mut self.layers {
            layer.kv_cache = None;
        }
    }

    /// Runs one isolated prefill probe returning per-token pre-RoPE query activations
    /// `[seq_len][NUM_HEADS * ROTARY_DIM]` for every layer in `layer_mask`.
    #[allow(dead_code)]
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
        let kv_dim = NUM_KV_HEADS * HEAD_DIM;
        let scale = 1.0 / (HEAD_DIM as f64).sqrt();
        let mask = if seq_len > 1 {
            Some(build_causal_mask(seq_len, 0, &self.device)?)
        } else {
            None
        };

        let mut captured = Vec::new();
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let norm_h = layer.attn_norm.forward(&h)?;
            let qkv = layer.attn_qkv.forward(&norm_h)?;
            let q = qkv
                .narrow(D::Minus1, 0, q_dim)?
                .reshape((1, seq_len, NUM_HEADS, HEAD_DIM))?
                .transpose(1, 2)?
                .contiguous()?;
            let k = qkv
                .narrow(D::Minus1, q_dim, kv_dim)?
                .reshape((1, seq_len, NUM_KV_HEADS, HEAD_DIM))?
                .transpose(1, 2)?
                .contiguous()?;
            let v = qkv
                .narrow(D::Minus1, q_dim + kv_dim, kv_dim)?
                .reshape((1, seq_len, NUM_KV_HEADS, HEAD_DIM))?
                .transpose(1, 2)?
                .contiguous()?;

            if ((layer_mask >> l_idx) & 1) != 0 {
                // Shape `[1, heads, seq_len, rotary_dim]` -> `[seq_len, heads * rotary_dim]`.
                let flat = q
                    .narrow(D::Minus1, 0, ROTARY_DIM)?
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
            h = (h + layer.attn_output.forward(&ctx)?)?;

            let norm_mlp = layer.ffn_norm.forward(&h)?;
            let gate_up = layer.ffn_up.forward(&norm_mlp)?;
            let gate = gate_up.narrow(D::Minus1, 0, INTERMEDIATE_SIZE)?;
            let up = gate_up.narrow(D::Minus1, INTERMEDIATE_SIZE, INTERMEDIATE_SIZE)?;
            let mlp_out = layer
                .ffn_down
                .forward(&(candle_nn::ops::silu(&gate)? * up)?)?;
            h = (h + mlp_out)?;
        }

        Ok(captured)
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
        let kv_dim = NUM_KV_HEADS * HEAD_DIM;
        let scale = 1.0 / (HEAD_DIM as f64).sqrt();
        let mask = if seq_len > 1 {
            Some(build_causal_mask(seq_len, 0, &self.device)?)
        } else {
            None
        };

        let mut captured = Vec::new();
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let norm_h = layer.attn_norm.forward(&h)?;
            let qkv = layer.attn_qkv.forward(&norm_h)?;
            let q = qkv
                .narrow(D::Minus1, 0, q_dim)?
                .reshape((1, seq_len, NUM_HEADS, HEAD_DIM))?
                .transpose(1, 2)?
                .contiguous()?;
            let k = qkv
                .narrow(D::Minus1, q_dim, kv_dim)?
                .reshape((1, seq_len, NUM_KV_HEADS, HEAD_DIM))?
                .transpose(1, 2)?
                .contiguous()?;
            let v = qkv
                .narrow(D::Minus1, q_dim + kv_dim, kv_dim)?
                .reshape((1, seq_len, NUM_KV_HEADS, HEAD_DIM))?
                .transpose(1, 2)?
                .contiguous()?;

            if ((layer_mask >> l_idx) & 1) != 0 {
                let pooled = q
                    .narrow(D::Minus1, 0, ROTARY_DIM)?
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
            h = (h + layer.attn_output.forward(&ctx)?)?;

            let norm_mlp = layer.ffn_norm.forward(&h)?;
            let gate_up = layer.ffn_up.forward(&norm_mlp)?;
            let gate = gate_up.narrow(D::Minus1, 0, INTERMEDIATE_SIZE)?;
            let up = gate_up.narrow(D::Minus1, INTERMEDIATE_SIZE, INTERMEDIATE_SIZE)?;
            let mlp_out = layer
                .ffn_down
                .forward(&(candle_nn::ops::silu(&gate)? * up)?)?;
            h = (h + mlp_out)?;
        }

        Ok(captured)
    }

    /// Current cached KV sequence length (`0` when empty).
    #[allow(dead_code)]
    pub fn kv_len(&self) -> usize {
        self.layers
            .first()
            .and_then(|l| l.kv_cache.as_ref())
            .and_then(|(k, _)| k.dim(2).ok())
            .unwrap_or(0)
    }

    /// Runs one autoregressive step (prefill or single-token decode), optionally returning the
    /// full `f32` logit vector of the last position (for exact KL / delta-log-prob benchmarks).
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
        let kv_dim = NUM_KV_HEADS * HEAD_DIM;
        let scale = 1.0 / (HEAD_DIM as f64).sqrt();
        let mask = if seq_len > 1 {
            Some(build_causal_mask(seq_len, offset, &self.device)?)
        } else {
            None
        };

        for (l_idx, layer) in self.layers.iter_mut().enumerate() {
            let norm_h = layer.attn_norm.forward(&h)?;
            let qkv = layer.attn_qkv.forward(&norm_h)?;
            let q = qkv
                .narrow(D::Minus1, 0, q_dim)?
                .reshape((1, seq_len, NUM_HEADS, HEAD_DIM))?
                .transpose(1, 2)?
                .contiguous()?;
            let k = qkv
                .narrow(D::Minus1, q_dim, kv_dim)?
                .reshape((1, seq_len, NUM_KV_HEADS, HEAD_DIM))?
                .transpose(1, 2)?
                .contiguous()?;
            let v = qkv
                .narrow(D::Minus1, q_dim + kv_dim, kv_dim)?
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
            h = (h + layer.attn_output.forward(&ctx)?)?;

            let norm_mlp = layer.ffn_norm.forward(&h)?;
            let gate_up = layer.ffn_up.forward(&norm_mlp)?;
            let gate = gate_up.narrow(D::Minus1, 0, INTERMEDIATE_SIZE)?;
            let up = gate_up.narrow(D::Minus1, INTERMEDIATE_SIZE, INTERMEDIATE_SIZE)?;
            let mlp_out = layer
                .ffn_down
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

    /// Runs one autoregressive step (prefill or single-token decode). Steering rotations are applied
    /// entirely on-device on `steer_layer_mask` layers (zero host transfers).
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

    /// Deterministic greedy decoding starting at `offset` (preserving persistent KV cache when
    /// `offset > 0`), optionally capturing first-prefill logits for exact KL / `delta_log_prob`.
    #[allow(dead_code)]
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
        while generated.len() < max_tokens && next_tok != EOS_END && next_tok != EOS_EOT {
            generated.push(next_tok);
            if generated.len() >= max_tokens {
                break;
            }
            next_tok = self.forward_step(&[next_tok], pos, steer_ref, steer_layer_mask)?;
            pos += 1;
        }
        // In persistent-KV multi-turn mode, append `<|end|>` to KV so the next turn sees a clean
        // turn boundary.
        if offset > 0 || self.kv_len() > 0 {
            let _ = self.forward_step(&[EOS_END], pos, None, 0);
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

    /// Deterministic greedy decoding (argmax) with identical inputs across experimental arms.
    #[allow(dead_code)]
    pub fn generate_greedy(
        &mut self,
        tokenizer: &Tokenizer,
        prompt: &str,
        steer: Option<&GpuSteer>,
        steer_layer_mask: u64,
        max_tokens: usize,
    ) -> Result<GenReport, Box<dyn std::error::Error>> {
        self.clear_kv_cache();
        let (rep, _) = self.generate_greedy_with_offset(
            tokenizer,
            prompt,
            0,
            steer.map(|s| (s, steer_layer_mask)),
            max_tokens,
            false,
        )?;
        Ok(rep)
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

/// Formats a Phi-4 follow-up turn appended onto an active persistent KV cache.
#[allow(dead_code)]
pub fn format_phi4_followup(user: &str) -> String {
    format!("<|user|>{user}<|end|><|assistant|>")
}

/// Formats a Phi-4 chat prompt (`<|system|>`, `<|user|>`, `<|assistant|>`).
pub fn format_phi4_chat(system: Option<&str>, user: &str) -> String {
    let mut s = String::new();
    if let Some(sys) = system {
        s.push_str("<|system|>");
        s.push_str(sys);
        s.push_str("<|end|>");
    }
    s.push_str("<|user|>");
    s.push_str(user);
    s.push_str("<|end|><|assistant|>");
    s
}

/// Mean-pools captured per-layer activations over layers selected by `selected_mask`.
pub fn mean_pool_layers(captured: &[(usize, Vec<f32>)], selected_mask: u64) -> Vec<f32> {
    let dim = NUM_HEADS * ROTARY_DIM;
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

/// Macro pooled vector paired with content-span micro token vectors.
#[allow(dead_code)]
pub type MacroMicroResult = Result<(Vec<f32>, Vec<Vec<f32>>), Box<dyn std::error::Error>>;

/// Extracts both the macro pooled pre-RoPE query activation (identical to [`extract_pooled_prompt`])
/// and the content-span micro per-token activations (averaged across `selected_mask` layers,
/// excluding the leading `<|user|>` attention sink and trailing `<|end|><|assistant|>` wrapper).
#[allow(dead_code)]
pub fn extract_prompt_macro_and_micro(
    model: &Phi4MiniGguf,
    tokenizer: &Tokenizer,
    prompt_text: &str,
    selected_mask: u64,
) -> MacroMicroResult {
    let dim = NUM_HEADS * ROTARY_DIM;
    let chat = format_phi4_chat(None, prompt_text);
    let enc = tokenizer
        .encode(chat, false)
        .map_err(|e| format!("encode prompt: {e}"))?;
    let ids = enc.get_ids();
    let prefix_len = tokenizer
        .encode("<|user|>", false)
        .map(|e| e.get_ids().len())
        .unwrap_or(1);
    let suffix_len = tokenizer
        .encode("<|end|><|assistant|>", false)
        .map(|e| e.get_ids().len())
        .unwrap_or(2);

    let captured = model.probe_pre_rope_q_tokens(ids, selected_mask)?;
    let seq_len = ids.len();
    let mut layer_avg_tokens: Vec<Vec<f64>> = (0..seq_len).map(|_| vec![0.0_f64; dim]).collect();
    let mut layer_count = 0usize;
    for (idx, per_tok) in &captured {
        if ((selected_mask >> *idx) & 1) != 0 && per_tok.len() == seq_len {
            for (dst, src) in layer_avg_tokens.iter_mut().zip(per_tok.iter()) {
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
    let all_tokens: Vec<Vec<f32>> = layer_avg_tokens
        .into_iter()
        .map(|row| row.into_iter().map(|s| (s * inv_l) as f32).collect())
        .collect();

    // Macro pooled vector over all tokens (exact parity with `extract_pooled_prompt`).
    let mut macro_acc = vec![0.0_f64; dim];
    for tok in &all_tokens {
        for (a, &v) in macro_acc.iter_mut().zip(tok.iter()) {
            *a += f64::from(v);
        }
    }
    let inv_s = 1.0 / (seq_len as f64);
    let macro_q: Vec<f32> = macro_acc.into_iter().map(|s| (s * inv_s) as f32).collect();

    // Content-span micro tokens (excluding `<|user|>` sink and `<|end|><|assistant|>` wrapper).
    let content_start = prefix_len.min(seq_len);
    let content_end = seq_len.saturating_sub(suffix_len).max(content_start);
    let micro_tokens = if content_end > content_start {
        all_tokens[content_start..content_end].to_vec()
    } else {
        all_tokens
    };
    Ok((macro_q, micro_tokens))
}

/// Extracts the pooled pre-RoPE query activation of a user prompt on the selected layers.
pub fn extract_pooled_prompt(
    model: &Phi4MiniGguf,
    tokenizer: &Tokenizer,
    prompt_text: &str,
    selected_mask: u64,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let chat = format_phi4_chat(None, prompt_text);
    let enc = tokenizer
        .encode(chat, false)
        .map_err(|e| format!("encode prompt: {e}"))?;
    let captured = model.probe_pre_rope_q(enc.get_ids(), selected_mask)?;
    Ok(mean_pool_layers(&captured, selected_mask))
}
