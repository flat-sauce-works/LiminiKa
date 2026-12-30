// name: archive/eval/candle_eval/src/models/phi4.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Phi-4-mini` GGUF (`Q4_K_M`) CUDA/CPU inference with LongRoPE (`<= 4096` short vs `> 4096`
//! long factors), chunked prefill (`PREFILL_CHUNK = 512`), configurable `F16`/`F32` KV cache,
//! pre-RoPE activation probes, and GPU-native RoPE phase steering (`#![forbid(unsafe_code)]`).

use std::fs::File;
use std::path::Path;
use std::time::Instant;

use candle_core::quantized::{QMatMul, gguf_file};
use candle_core::{D, DType, Device, Error as CError, IndexOp, Module, Result as CResult, Tensor};
use candle_nn::{Embedding, RmsNorm};
use liminika_llm::{RopeGeometry, RopeLayout};
use tokenizers::Tokenizer;

use super::{
    DEFAULT_MAX_SEQ_LEN, GenReport, KvDType, MacroMicroResult, ModelConfig, build_causal_mask,
    repeat_kv,
};

/// Number of transformer blocks in `Phi-4-mini`.
pub const NUM_LAYERS: usize = 32;
/// Hidden dimension of `Phi-4-mini`.
pub const HIDDEN_SIZE: usize = 3072;
/// MLP intermediate dimension of `Phi-4-mini`.
pub const INTERMEDIATE_SIZE: usize = 8192;
/// Number of query attention heads.
pub const NUM_HEADS: usize = 24;
/// Number of grouped-query KV heads.
pub const NUM_KV_HEADS: usize = 8;
/// Dimension per attention head.
pub const HEAD_DIM: usize = 128;
/// Partial rotary dimension (`0.75 * 128 = 96`).
pub const ROTARY_DIM: usize = 96;
/// Base RoPE theta for `Phi-4-mini`.
pub const ROPE_THETA: f64 = 10_000.0;
/// Pretraining context cutoff where `Phi-4-mini` switches from `short_factor` to `long_factor`.
pub const ORIGINAL_MAX_POS: usize = 4096;
/// RMSNorm epsilon.
pub const RMS_EPS: f64 = 1e-5;
/// Default maximum supported sequence length (`8,192`).
pub const MAX_SEQ_LEN: usize = DEFAULT_MAX_SEQ_LEN;
/// Chat turn `<|end|>` token ID.
pub const EOS_END: u32 = 200_020;
/// End-of-text `<|endoftext|>` token ID.
pub const EOS_EOT: u32 = 199_999;

/// Standard LongRoPE attention scaling factor for `Phi-4-mini`
/// (`sqrt(1 + ln(131072 / 4096) / ln(4096)) = 1.1902381`, matching `phi3.rope.scaling.attn_factor`).
const PHI4_LONGROPE_DEFAULT_ATTN_FACTOR: f64 = 1.190_238_071_423_808_3;

/// Exact 48 `rope_scaling.long_factor` entries from `models/Phi-4-mini-instruct/config.json`
/// (`ROTARY_DIM / 2 = 48`). Applied when a sequence exceeds `ORIGINAL_MAX_POS` (`4,096`).
const PHI4_LONGROPE_LONG_FACTORS: [f64; ROTARY_DIM / 2] = [
    1.0,
    1.118_320_672,
    1.250_641_126,
    1.398_617_824,
    1.564_103_225,
    1.749_168_97,
    1.956_131_817,
    2.187_582_649,
    2.446_418_898,
    2.735_880_826,
    3.059_592_084,
    3.421_605_075,
    3.826_451_687,
    4.279_200_023,
    4.785_517_845,
    5.351_743_533,
    5.984_965_424,
    6.693_110_555,
    7.485_043_894,
    8.370_679_318,
    9.361_103_72,
    10.468_715_8,
    11.707_381_29,
    13.092_606_51,
    14.641_732_52,
    16.374_152_15,
    18.311_552_83,
    20.478_188_07,
    22.901_181_05,
    25.610_864_18,
    28.641_158_84,
    32.03,
    32.1,
    32.13,
    32.23,
    32.6,
    32.61,
    32.64,
    32.66,
    32.7,
    32.71,
    32.93,
    32.97,
    33.28,
    33.49,
    33.5,
    44.16,
    47.77,
];

/// Immutable `Phi-4-mini` RoPE geometry shared by CPU reference and GPU kernels.
#[must_use]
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
pub struct GpuSteer {
    cos: Tensor,
    sin: Tensor,
}

impl GpuSteer {
    /// Builds device-resident `cos(theta_h)` / `sin(theta_h)` broadcast tables from per-head angles.
    ///
    /// # Errors
    /// Returns a Candle error if device tensor allocation fails.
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

    /// Applies the steering rotation to a full `[1, heads, seq, head_dim]` tensor (rotary channels
    /// only; pass-through channels are untouched).
    ///
    /// # Errors
    /// Returns a Candle error if tensor shapes are incompatible.
    pub fn apply_to_q(&self, q: &Tensor) -> CResult<Tensor> {
        let half = ROTARY_DIM / 2;
        let x1 = q.narrow(D::Minus1, 0, half)?;
        let x2 = q.narrow(D::Minus1, half, half)?;
        let x_pass = q.narrow(D::Minus1, ROTARY_DIM, HEAD_DIM - ROTARY_DIM)?;
        let (r1, r2) = self.rotate_halves(&x1, &x2)?;
        Tensor::cat(&[&r1, &r2, &x_pass], D::Minus1)
    }
}

/// Dual-regime `Phi-4-mini` LongRoPE cache (`short` for `<= 4096`, `long` for `> 4096`).
pub struct RotaryTable {
    short_cos: Tensor,
    short_sin: Tensor,
    long_cos: Option<Tensor>,
    long_sin: Option<Tensor>,
    max_seq_len: usize,
}

impl RotaryTable {
    /// Builds rotary tables up to `max_seq_len` on `dev`.
    ///
    /// # Errors
    /// Returns a Candle error if device tensor allocation fails.
    pub fn new(max_seq_len: usize, long_attn_factor: f64, dev: &Device) -> CResult<Self> {
        let short_len = max_seq_len.min(ORIGINAL_MAX_POS);
        let (short_cos, short_sin) = build_phi4_tables(short_len, None, 1.0, dev)?;
        let (long_cos, long_sin) = if max_seq_len > ORIGINAL_MAX_POS {
            let (lc, ls) = build_phi4_tables(
                max_seq_len,
                Some(&PHI4_LONGROPE_LONG_FACTORS),
                long_attn_factor,
                dev,
            )?;
            (Some(lc), Some(ls))
        } else {
            (None, None)
        };
        Ok(Self {
            short_cos,
            short_sin,
            long_cos,
            long_sin,
            max_seq_len,
        })
    }

    /// Applies `HalfSplit` RoPE on `[1, heads, seq_len, head_dim]` using the standard short table
    /// (preserving short-context parity for `offset + seq_len <= 4096`).
    ///
    /// # Errors
    /// Returns a Candle error if `offset + seq_len` exceeds the active table capacity.
    pub fn apply(&self, x: &Tensor, offset: usize, steer: Option<&GpuSteer>) -> CResult<Tensor> {
        self.apply_with_regime(x, offset, steer, false)
    }

    /// Applies `HalfSplit` RoPE selecting either the `short` or `long` LongRoPE frequency table.
    ///
    /// # Errors
    /// Returns a Candle error if `offset + seq_len` exceeds `max_seq_len`.
    pub fn apply_with_regime(
        &self,
        x: &Tensor,
        offset: usize,
        steer: Option<&GpuSteer>,
        use_long: bool,
    ) -> CResult<Tensor> {
        let (_b, _h, seq_len, _d) = x.dims4()?;
        if offset + seq_len > self.max_seq_len {
            return Err(CError::Msg(format!(
                "Phi-4 RoPE position {} exceeds configured max_seq_len {}",
                offset + seq_len,
                self.max_seq_len
            )));
        }
        let (cos_tbl, sin_tbl) = if use_long || offset + seq_len > ORIGINAL_MAX_POS {
            match (&self.long_cos, &self.long_sin) {
                (Some(c), Some(s)) => (c, s),
                _ => (&self.short_cos, &self.short_sin),
            }
        } else {
            (&self.short_cos, &self.short_sin)
        };

        let half = ROTARY_DIM / 2;
        let x1 = x.narrow(D::Minus1, 0, half)?;
        let x2 = x.narrow(D::Minus1, half, half)?;
        let x_pass = x.narrow(D::Minus1, ROTARY_DIM, HEAD_DIM - ROTARY_DIM)?;

        let cos = cos_tbl
            .narrow(0, offset, seq_len)?
            .unsqueeze(0)?
            .unsqueeze(0)?;
        let sin = sin_tbl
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

fn build_phi4_tables(
    len: usize,
    factors: Option<&[f64; ROTARY_DIM / 2]>,
    attn_scale: f64,
    dev: &Device,
) -> CResult<(Tensor, Tensor)> {
    let half = ROTARY_DIM / 2;
    let mut inv_freq = Vec::with_capacity(half);
    for i in 0..half {
        let exp = (2 * i) as f64 / (ROTARY_DIM as f64);
        let factor = factors.map_or(1.0, |f| f[i]);
        inv_freq.push((1.0 / (factor * ROPE_THETA.powf(exp))) as f32);
    }
    let scale = attn_scale as f32;
    let mut cos_vals = Vec::with_capacity(len * half);
    let mut sin_vals = Vec::with_capacity(len * half);
    for pos in 0..len {
        let p = pos as f32;
        for &f in &inv_freq {
            let angle = p * f;
            cos_vals.push(angle.cos() * scale);
            sin_vals.push(angle.sin() * scale);
        }
    }
    let cos = Tensor::from_vec(cos_vals, (len, half), dev)?;
    let sin = Tensor::from_vec(sin_vals, (len, half), dev)?;
    Ok((cos, sin))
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

/// `Phi-4-mini` GGUF (`Q4_K_M`) inference engine with chunked prefill and `F16`/`F32` KV cache.
pub struct Phi4MiniGguf {
    embed_cpu: Embedding,
    layers: Vec<GgufLayer>,
    output_norm: RmsNorm,
    lm_head: QMatMul,
    rope: RotaryTable,
    device: Device,
    config: ModelConfig,
    active_long_rope: bool,
}

/// Return type of [`Phi4MiniGguf::generate_greedy_with_offset`].
pub type GenWithLogitsResult = Result<(GenReport, Option<Vec<f32>>), Box<dyn std::error::Error>>;

impl Phi4MiniGguf {
    /// Loads `Phi-4-mini` GGUF using [`ModelConfig::default`] (`max_seq_len = 8192`,
    /// `prefill_chunk = 512`, `kv_dtype = F16`).
    ///
    /// # Errors
    /// Returns an error if GGUF tensors cannot be opened or allocated on `dev`.
    pub fn load(gguf_path: &Path, dev: &Device) -> Result<Self, Box<dyn std::error::Error>> {
        Self::load_with_config(gguf_path, dev, ModelConfig::default())
    }

    /// Loads `Phi-4-mini` GGUF with an explicit [`ModelConfig`].
    ///
    /// # Errors
    /// Returns an error if config is invalid or GGUF loading fails.
    pub fn load_with_config(
        gguf_path: &Path,
        dev: &Device,
        config: ModelConfig,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let config = config.validated();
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

        let long_attn_factor = ct
            .metadata
            .get("phi3.rope.scaling.attn_factor")
            .and_then(|v| v.to_f32().ok())
            .map(f64::from)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(PHI4_LONGROPE_DEFAULT_ATTN_FACTOR);
        let rope = RotaryTable::new(config.max_seq_len, long_attn_factor, dev)?;
        Ok(Self {
            embed_cpu,
            layers,
            output_norm,
            lm_head,
            rope,
            device: dev.clone(),
            config,
            active_long_rope: false,
        })
    }

    /// Borrows the active execution device.
    #[must_use]
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Borrows the active [`RotaryTable`] (used by CPU/GPU RoPE parity harnesses).
    #[must_use]
    pub fn rope(&self) -> &RotaryTable {
        &self.rope
    }

    /// Returns the active [`ModelConfig`].
    #[must_use]
    pub const fn config(&self) -> ModelConfig {
        self.config
    }

    /// Updates KV cache storage precision (`F16` or `F32`) and clears existing KV tensors.
    pub fn set_kv_dtype(&mut self, kv_dtype: KvDType) {
        if self.config.kv_dtype != kv_dtype {
            self.config.kv_dtype = kv_dtype;
            self.clear_kv_cache();
        }
    }

    /// Updates the prefill chunk size (e.g., `512` normal or `usize::MAX` for single-pass parity).
    pub fn set_prefill_chunk(&mut self, chunk: usize) {
        self.config.prefill_chunk = chunk.max(1);
    }

    /// Clears all per-layer KV caches and resets LongRoPE regime selection.
    pub fn clear_kv_cache(&mut self) {
        for layer in &mut self.layers {
            layer.kv_cache = None;
        }
        self.active_long_rope = false;
    }

    /// Declares expected total sequence length before starting a sequence (`offset == 0`) so
    /// LongRoPE (`> 4096`) stays consistent across every chunk and decode token.
    pub fn prepare_rope_for_len(&mut self, expected_total_len: usize) {
        if self.kv_len() == 0 {
            self.active_long_rope = expected_total_len > ORIGINAL_MAX_POS;
        }
    }

    /// Current cached KV sequence length (`0` when empty).
    #[must_use]
    pub fn kv_len(&self) -> usize {
        self.layers
            .first()
            .and_then(|l| l.kv_cache.as_ref())
            .and_then(|(k, _)| k.dim(2).ok())
            .unwrap_or(0)
    }

    /// Runs one isolated prefill probe returning per-token pre-RoPE query activations
    /// `[seq_len][NUM_HEADS * ROTARY_DIM]` for every layer in `layer_mask`.
    ///
    /// Uses chunked local KV caches when `tokens.len() > prefill_chunk` so long prompts never OOM
    /// and never mutate `self.layers[i].kv_cache`.
    ///
    /// # Errors
    /// Returns a Candle error on device/shape failure or sequence overflow.
    pub fn probe_pre_rope_q_tokens(
        &self,
        tokens: &[u32],
        layer_mask: u64,
    ) -> CResult<Vec<(usize, Vec<Vec<f32>>)>> {
        let total_len = tokens.len();
        if total_len == 0 {
            return Ok(Vec::new());
        }
        if total_len > self.config.max_seq_len {
            return Err(CError::Msg(format!(
                "probe_pre_rope_q_tokens length {total_len} exceeds max_seq_len {}",
                self.config.max_seq_len
            )));
        }
        let dim = NUM_HEADS * ROTARY_DIM;
        let q_dim = NUM_HEADS * HEAD_DIM;
        let kv_dim = NUM_KV_HEADS * HEAD_DIM;
        let scale = 1.0 / (HEAD_DIM as f64).sqrt();
        let use_long = total_len > ORIGINAL_MAX_POS;
        let chunk_sz = self.config.prefill_chunk.max(1);
        let kv_dtype = self.config.kv_dtype.candle_dtype();

        let mut per_layer_out: Vec<Option<Vec<Vec<f32>>>> = (0..NUM_LAYERS)
            .map(|l| {
                if ((layer_mask >> l) & 1) != 0 {
                    Some(Vec::with_capacity(total_len))
                } else {
                    None
                }
            })
            .collect();
        let mut local_kv: Vec<Option<(Tensor, Tensor)>> = (0..NUM_LAYERS).map(|_| None).collect();

        let mut start = 0usize;
        while start < total_len {
            let end = (start + chunk_sz).min(total_len);
            let chunk = &tokens[start..end];
            let seq_len = chunk.len();
            let ids_cpu = Tensor::new(chunk, &Device::Cpu)?.unsqueeze(0)?;
            let mut h = self.embed_cpu.forward(&ids_cpu)?.to_device(&self.device)?;
            let mask = if seq_len > 1 {
                Some(build_causal_mask(seq_len, start, &self.device)?)
            } else {
                None
            };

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

                if let Some(dst) = per_layer_out[l_idx].as_mut() {
                    let flat = q
                        .narrow(D::Minus1, 0, ROTARY_DIM)?
                        .squeeze(0)?
                        .transpose(0, 1)?
                        .contiguous()?
                        .flatten_all()?
                        .to_dtype(DType::F32)?
                        .to_vec1::<f32>()?;
                    for t in 0..seq_len {
                        dst.push(flat[t * dim..(t + 1) * dim].to_vec());
                    }
                }

                let q = self.rope.apply_with_regime(&q, start, None, use_long)?;
                let k = self.rope.apply_with_regime(&k, start, None, use_long)?;
                let k_store = k.to_dtype(kv_dtype)?;
                let v_store = v.to_dtype(kv_dtype)?;

                let (k_all, v_all) = if end < total_len || start > 0 {
                    let (ka, va) = match &local_kv[l_idx] {
                        Some((pk, pv)) => (
                            Tensor::cat(&[pk, &k_store], 2)?,
                            Tensor::cat(&[pv, &v_store], 2)?,
                        ),
                        None => (k_store, v_store),
                    };
                    if end < total_len {
                        local_kv[l_idx] = Some((ka.clone(), va.clone()));
                    } else {
                        local_kv[l_idx] = None;
                    }
                    (ka.to_dtype(DType::F32)?, va.to_dtype(DType::F32)?)
                } else {
                    (k, v)
                };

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
            start = end;
        }

        let mut captured = Vec::new();
        for (l_idx, slot) in per_layer_out.into_iter().enumerate() {
            if let Some(per_tok) = slot {
                captured.push((l_idx, per_tok));
            }
        }
        Ok(captured)
    }

    /// Runs one isolated prefill probe returning mean-pooled pre-RoPE query activations
    /// `[NUM_HEADS * ROTARY_DIM]` for every layer in `layer_mask`.
    ///
    /// # Errors
    /// Returns a Candle error on device/shape failure or sequence overflow.
    pub fn probe_pre_rope_q(
        &self,
        tokens: &[u32],
        layer_mask: u64,
    ) -> CResult<Vec<(usize, Vec<f32>)>> {
        let total_len = tokens.len();
        if total_len == 0 {
            return Ok(Vec::new());
        }
        if total_len > self.config.max_seq_len {
            return Err(CError::Msg(format!(
                "probe_pre_rope_q length {total_len} exceeds max_seq_len {}",
                self.config.max_seq_len
            )));
        }
        let dim = NUM_HEADS * ROTARY_DIM;
        let q_dim = NUM_HEADS * HEAD_DIM;
        let kv_dim = NUM_KV_HEADS * HEAD_DIM;
        let scale = 1.0 / (HEAD_DIM as f64).sqrt();
        let use_long = total_len > ORIGINAL_MAX_POS;
        let chunk_sz = self.config.prefill_chunk.max(1);
        let kv_dtype = self.config.kv_dtype.candle_dtype();

        let mut sums: Vec<Option<Vec<f64>>> = (0..NUM_LAYERS)
            .map(|l| {
                if ((layer_mask >> l) & 1) != 0 {
                    Some(vec![0.0_f64; dim])
                } else {
                    None
                }
            })
            .collect();
        let mut local_kv: Vec<Option<(Tensor, Tensor)>> = (0..NUM_LAYERS).map(|_| None).collect();

        let mut start = 0usize;
        while start < total_len {
            let end = (start + chunk_sz).min(total_len);
            let chunk = &tokens[start..end];
            let seq_len = chunk.len();
            let ids_cpu = Tensor::new(chunk, &Device::Cpu)?.unsqueeze(0)?;
            let mut h = self.embed_cpu.forward(&ids_cpu)?.to_device(&self.device)?;
            let mask = if seq_len > 1 {
                Some(build_causal_mask(seq_len, start, &self.device)?)
            } else {
                None
            };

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

                if let Some(acc) = sums[l_idx].as_mut() {
                    let chunk_sum = q
                        .narrow(D::Minus1, 0, ROTARY_DIM)?
                        .sum(2)?
                        .squeeze(0)?
                        .flatten_all()?
                        .to_dtype(DType::F32)?
                        .to_vec1::<f32>()?;
                    for (a, &v) in acc.iter_mut().zip(chunk_sum.iter()) {
                        *a += f64::from(v);
                    }
                }

                let q = self.rope.apply_with_regime(&q, start, None, use_long)?;
                let k = self.rope.apply_with_regime(&k, start, None, use_long)?;
                let k_store = k.to_dtype(kv_dtype)?;
                let v_store = v.to_dtype(kv_dtype)?;

                let (k_all, v_all) = if end < total_len || start > 0 {
                    let (ka, va) = match &local_kv[l_idx] {
                        Some((pk, pv)) => (
                            Tensor::cat(&[pk, &k_store], 2)?,
                            Tensor::cat(&[pv, &v_store], 2)?,
                        ),
                        None => (k_store, v_store),
                    };
                    if end < total_len {
                        local_kv[l_idx] = Some((ka.clone(), va.clone()));
                    } else {
                        local_kv[l_idx] = None;
                    }
                    (ka.to_dtype(DType::F32)?, va.to_dtype(DType::F32)?)
                } else {
                    (k, v)
                };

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
            start = end;
        }

        let inv = 1.0 / (total_len as f64);
        let mut captured = Vec::new();
        for (l_idx, slot) in sums.into_iter().enumerate() {
            if let Some(acc) = slot {
                captured.push((l_idx, acc.into_iter().map(|x| (x * inv) as f32).collect()));
            }
        }
        Ok(captured)
    }

    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        offset: usize,
        steer: Option<&GpuSteer>,
        steer_layer_mask: u64,
        compute_logits: bool,
        capture_logits: bool,
    ) -> CResult<Option<(u32, Option<Vec<f32>>)>> {
        let seq_len = tokens.len();
        let ids_cpu = Tensor::new(tokens, &Device::Cpu)?.unsqueeze(0)?;
        let mut h = self.embed_cpu.forward(&ids_cpu)?.to_device(&self.device)?;

        let q_dim = NUM_HEADS * HEAD_DIM;
        let kv_dim = NUM_KV_HEADS * HEAD_DIM;
        let scale = 1.0 / (HEAD_DIM as f64).sqrt();
        let kv_dtype = self.config.kv_dtype.candle_dtype();
        let use_long = self.active_long_rope || (offset + seq_len > ORIGINAL_MAX_POS);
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
            let q = self
                .rope
                .apply_with_regime(&q, offset, layer_steer, use_long)?;
            let k = self.rope.apply_with_regime(&k, offset, None, use_long)?;

            let k_store = if k.dtype() == kv_dtype {
                k
            } else {
                k.to_dtype(kv_dtype)?
            };
            let v_store = if v.dtype() == kv_dtype {
                v
            } else {
                v.to_dtype(kv_dtype)?
            };

            let (k_all, v_all) = match &layer.kv_cache {
                Some((pk, pv)) => (
                    Tensor::cat(&[pk, &k_store], 2)?,
                    Tensor::cat(&[pv, &v_store], 2)?,
                ),
                None => (k_store, v_store),
            };
            layer.kv_cache = Some((k_all.clone(), v_all.clone()));

            // Upcast only the current layer's KV cache to F32 for full-precision attention math.
            let k_f32 = if k_all.dtype() == DType::F32 {
                k_all
            } else {
                k_all.to_dtype(DType::F32)?
            };
            let v_f32 = if v_all.dtype() == DType::F32 {
                v_all
            } else {
                v_all.to_dtype(DType::F32)?
            };

            let k_rep = repeat_kv(k_f32, NUM_HEADS / NUM_KV_HEADS)?;
            let v_rep = repeat_kv(v_f32, NUM_HEADS / NUM_KV_HEADS)?;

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

        if !compute_logits {
            return Ok(None);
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
        Ok(Some((next_tok, captured)))
    }

    /// Runs one autoregressive step (chunked prefill or single-token decode), optionally returning
    /// the full `f32` logit vector of the last position.
    ///
    /// # Errors
    /// Returns a Candle error if `tokens` is empty or `offset + tokens.len() > max_seq_len`.
    pub fn forward_step_with_logits(
        &mut self,
        tokens: &[u32],
        offset: usize,
        steer: Option<&GpuSteer>,
        steer_layer_mask: u64,
        capture_logits: bool,
    ) -> CResult<(u32, Option<Vec<f32>>)> {
        if tokens.is_empty() {
            return Err(CError::Msg(
                "forward_step_with_logits received empty tokens".into(),
            ));
        }
        let end_pos = offset + tokens.len();
        if end_pos > self.config.max_seq_len {
            return Err(CError::Msg(format!(
                "Phi-4 sequence length {end_pos} exceeds configured max_seq_len {}",
                self.config.max_seq_len
            )));
        }
        if offset == 0 && end_pos > ORIGINAL_MAX_POS {
            self.active_long_rope = true;
        }

        let chunk_sz = self.config.prefill_chunk.max(1);
        let mut start = 0usize;
        while start < tokens.len() {
            let end = (start + chunk_sz).min(tokens.len());
            let is_last = end == tokens.len();
            if let Some(res) = self.forward_chunk(
                &tokens[start..end],
                offset + start,
                steer,
                steer_layer_mask,
                is_last,
                capture_logits && is_last,
            )? {
                return Ok(res);
            }
            start = end;
        }
        Err(CError::Msg(
            "forward_step_with_logits ended without final chunk".into(),
        ))
    }

    /// Runs one autoregressive step without copying the logit vector to host RAM.
    ///
    /// # Errors
    /// Returns a Candle error on forward-pass failure.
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

    /// Deterministic greedy decoding starting at `offset` (persistent KV when `offset > 0`),
    /// optionally capturing first-prefill logits for exact KL / `delta_log_prob`.
    ///
    /// # Errors
    /// Returns an error on tokenization, sequence overflow, or device failure.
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
        if offset == 0 {
            self.prepare_rope_for_len(prompt_ids.len() + max_tokens + 1);
        }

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
            if generated.len() >= max_tokens || pos >= self.config.max_seq_len {
                break;
            }
            next_tok = self.forward_step(&[next_tok], pos, steer_ref, steer_layer_mask)?;
            pos += 1;
        }
        if (offset > 0 || self.kv_len() > 0) && pos < self.config.max_seq_len {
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

    /// Deterministic greedy decoding starting from a fresh KV cache.
    ///
    /// # Errors
    /// Returns an error on tokenization or inference failure.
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

/// Formats a Phi-4 follow-up turn appended onto an active persistent KV cache.
#[must_use]
pub fn format_phi4_followup(user: &str) -> String {
    format!("<|user|>{user}<|end|><|assistant|>")
}

/// Formats a Phi-4 chat prompt (`<|system|>`, `<|user|>`, `<|assistant|>`).
#[must_use]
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
#[must_use]
pub fn mean_pool_layers(captured: &[(usize, Vec<f32>)], selected_mask: u64) -> Vec<f32> {
    super::mean_pool_layers_dim(captured, selected_mask, NUM_HEADS * ROTARY_DIM)
}

/// Extracts both the macro pooled pre-RoPE query activation and content-span micro token
/// activations (excluding `<|user|>` and `<|end|><|assistant|>` wrapper tokens).
///
/// # Errors
/// Returns an error on tokenization or model probing failure.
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
    Ok(super::pool_macro_and_micro_tokens(
        &captured,
        ids.len(),
        selected_mask,
        dim,
        prefix_len,
        suffix_len,
    ))
}

/// Extracts the pooled pre-RoPE query activation of a user prompt on the selected layers.
///
/// # Errors
/// Returns an error on tokenization or model probing failure.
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
