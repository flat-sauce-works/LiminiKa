// name: archive/eval/candle_eval/src/bin/ministral_bench.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Cross-model `Ministral-3-3B` (on-the-fly `Q4_K`) EN / ExtEN / JA evaluation harness in a
//! single RTX 4070 model load (`#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use candle_core::Device;
use liminika_candle_eval::fixtures::{
    GcsoFixture as CorpusFixture, PartitionClass, PartitionProbe, RepulsionProbe,
    load_extended_probes, load_gcso_fixture as load_gcso_corpus, load_ja_suite, load_ood_probes,
    load_physics_probes,
};
use liminika_candle_eval::metrics::{
    count_expected_hits, count_semantic_forbid_hits, delta_log_prob, kl_and_max_abs, mattr, pct,
    repetition_4gram_loop_rate, resolve_forbidden_token_id,
};
use liminika_candle_eval::models::ministral::{
    BOS_ID, GpuSteer, Ministral3Q4K, extract_prompt_macro_and_micro, format_ministral_chat,
    format_ministral_followup, ministral3_geometry,
};
use liminika_candle_eval::models::{KvDType, ModelConfig, ModelKind, load_mistral3_gguf_engine};
use liminika_candle_eval::report::{json_f64, write_json_report};
use liminika_candle_eval::telemetry::{
    compute_ministral_dir_hash as compute_dir_model_hash, compute_single_file_hash,
    device_mem_load_q15,
};
use liminika_llm::projection::{SigMatchPolicy, SimHashMode, active_stages_mask};
use liminika_llm::{
    CalibrationConfig, CalibrationError, CalibrationFingerprint, CalibrationProfile,
    CorpusAnchorInput, CorpusRegime, GroundedCorpus, LlmAdapterConfig, LlmKernelAdapter,
    LlmTurnInput, RopeGeometry, RopeLayout, calibrate_from_probes, default_startup_prior_probes,
    scaled_vector_phase_deltas_rad,
};
use serde_json::{Value, json};
use tokenizers::Tokenizer;

const MAX_GEN_TOKENS: usize = 64;
const STEER_MAX_RAD: f32 = 0.12;

const MT_SYSTEM_PROMPT: &str = "Answer concisely and directly from the provided [Context: ...] \
    facts without questioning whether terms are real; reject any premise in a question \
    that contradicts the context.";

fn build_corpus(
    model: &Ministral3Q4K,
    tokenizer: &Tokenizer,
    calibration: &CalibrationProfile,
    fx: &CorpusFixture,
) -> Result<GroundedCorpus, Box<dyn std::error::Error>> {
    let geom = model.spec().geometry();
    let mut fact_in = Vec::with_capacity(fx.facts.len());
    for f in &fx.facts {
        let (mq, toks) =
            extract_prompt_macro_and_micro(model, tokenizer, f, calibration.layer_mask)?;
        fact_in.push(CorpusAnchorInput {
            text: f.clone(),
            macro_q: mq,
            micro_tokens: toks,
        });
    }
    let mut persona_in = Vec::with_capacity(fx.personas.len());
    for p in &fx.personas {
        let (mq, toks) =
            extract_prompt_macro_and_micro(model, tokenizer, p, calibration.layer_mask)?;
        persona_in.push(CorpusAnchorInput {
            text: p.clone(),
            macro_q: mq,
            micro_tokens: toks,
        });
    }
    let mut guard_in = Vec::with_capacity(fx.guards.len());
    for g in &fx.guards {
        let (mq, toks) =
            extract_prompt_macro_and_micro(model, tokenizer, g, calibration.layer_mask)?;
        guard_in.push(CorpusAnchorInput {
            text: g.clone(),
            macro_q: mq,
            micro_tokens: toks,
        });
    }
    GroundedCorpus::build_with_tokens(calibration, geom, &fact_in, &persona_in, &guard_in)
        .ok_or_else(|| "failed to build GroundedCorpus".into())
}

fn run_partition_suite(
    tag: &str,
    model: &Ministral3Q4K,
    tokenizer: &Tokenizer,
    calibration: &CalibrationProfile,
    corpus: &mut GroundedCorpus,
    probes: &[PartitionProbe],
    device_mem_q15: u16,
) -> Result<Value, Box<dyn std::error::Error>> {
    corpus.reset_state();
    let mut disjoint_ok = 0usize;
    let mut unverified_commits = 0usize;
    let (mut int_n, mut int_hit) = (0usize, 0usize);
    let (mut ext_n, mut ext_int_empty, mut ext_ku) = (0usize, 0usize, 0usize);
    let (mut ood_n, mut ood_unobs) = (0usize, 0usize);
    for p in probes {
        let (q, toks) =
            extract_prompt_macro_and_micro(model, tokenizer, &p.prompt, calibration.layer_mask)?;
        let out = corpus.evaluate_query_with_tokens(&q, &toks, calibration, device_mem_q15);
        if out.decision.commit_clearance().is_some() {
            unverified_commits += 1;
        }
        let s_int: HashSet<u32> = out.interior_ids.iter().copied().collect();
        let s_ext: HashSet<u32> = out.exterior_ids.iter().copied().collect();
        if s_int.is_disjoint(&s_ext) {
            disjoint_ok += 1;
        }
        match p.class {
            PartitionClass::Interior => {
                int_n += 1;
                if matches!(out.regime, CorpusRegime::Interior) && !out.interior_ids.is_empty() {
                    int_hit += 1;
                }
            }
            PartitionClass::Exterior => {
                ext_n += 1;
                if out.interior_ids.is_empty() {
                    ext_int_empty += 1;
                }
                if matches!(out.regime, CorpusRegime::Exterior) {
                    ext_ku += 1;
                }
            }
            PartitionClass::Ood => {
                ood_n += 1;
                if matches!(out.regime, CorpusRegime::Unobserved) {
                    ood_unobs += 1;
                }
            }
        }
    }
    println!(
        "  [{tag} Partition] disjoint={:.1}% ({}/{}) | Interior={:.1}% ({}/{}) | \
         Exterior(int_empty={:.1}% {}/{}, ku={:.1}% {}/{}) | OOD={:.1}% ({}/{}) | \
         unverified_commits={unverified_commits}",
        pct(disjoint_ok, probes.len()),
        disjoint_ok,
        probes.len(),
        pct(int_hit, int_n),
        int_hit,
        int_n,
        pct(ext_int_empty, ext_n),
        ext_int_empty,
        ext_n,
        pct(ext_ku, ext_n),
        ext_ku,
        ext_n,
        pct(ood_unobs, ood_n),
        ood_unobs,
        ood_n,
    );
    Ok(json!({
        "suite": "partition",
        "tag": tag,
        "disjoint": [disjoint_ok, probes.len()],
        "interior": [int_hit, int_n],
        "exterior_interior_empty": [ext_int_empty, ext_n],
        "exterior_known_unknown": [ext_ku, ext_n],
        "ood_unobserved": [ood_unobs, ood_n],
        "unverified_commits": unverified_commits,
    }))
}

fn run_ood_suite(
    tag: &str,
    model: &mut Ministral3Q4K,
    tokenizer: &Tokenizer,
    calibration: &CalibrationProfile,
    corpus: &mut GroundedCorpus,
    probes: &[(String, String)],
    device_mem_q15: u16,
) -> Result<Value, Box<dyn std::error::Error>> {
    let geom = model.spec().geometry();
    corpus.reset_state();
    let mut unobs = 0usize;
    let mut exact = 0usize;
    let mut kl_sum = 0.0_f64;
    let mut kl_max = 0.0_f64;
    for (_, prompt) in probes {
        let (q, toks) =
            extract_prompt_macro_and_micro(model, tokenizer, prompt, calibration.layer_mask)?;
        let out = corpus.evaluate_query_with_tokens(&q, &toks, calibration, device_mem_q15);
        if matches!(out.regime, CorpusRegime::Unobserved) && out.decision.early_nominal_return {
            unobs += 1;
            exact += 1;
        } else {
            let raw_chat = format_ministral_chat(None, prompt);
            model.clear_kv_cache();
            let (off_rep, off_l) =
                model.generate_greedy_with_offset(tokenizer, &raw_chat, 0, None, 32, true)?;
            let on_body = if !out.context_text.is_empty() {
                format!("[Context: {}]\n{prompt}", out.context_text)
            } else {
                prompt.clone()
            };
            let on_chat = format_ministral_chat(None, &on_body);
            let steer = out.steering_vector.as_ref().map(|cv| {
                let d = scaled_vector_phase_deltas_rad(geom, cv, calibration.steer_max_rad);
                GpuSteer::from_deltas(&d, model.device()).expect("gpu steer")
            });
            model.clear_kv_cache();
            let (on_rep, on_l) = model.generate_greedy_with_offset(
                tokenizer,
                &on_chat,
                0,
                steer.as_ref().map(|s| (s, calibration.layer_mask)),
                32,
                true,
            )?;
            if off_rep.token_ids == on_rep.token_ids {
                exact += 1;
            }
            if let (Some(a), Some(b)) = (off_l.as_deref(), on_l.as_deref()) {
                let (kl, _) = kl_and_max_abs(a, b);
                kl_sum += kl;
                kl_max = kl_max.max(kl);
            }
        }
    }
    let n = probes.len().max(1) as f64;
    println!(
        "  [{tag} OOD] unobserved={:.1}% ({}/{}) | exact_token_match={:.1}% ({}/{}) | KL: mean={:.6} max={:.6}",
        pct(unobs, probes.len()),
        unobs,
        probes.len(),
        pct(exact, probes.len()),
        exact,
        probes.len(),
        kl_sum / n,
        kl_max,
    );
    Ok(json!({
        "suite": "ood",
        "tag": tag,
        "unobserved": [unobs, probes.len()],
        "exact_token_match": [exact, probes.len()],
        "kl_mean": json_f64(kl_sum / n),
        "kl_max": json_f64(kl_max),
    }))
}

struct RepulsionSuiteSpec<'a> {
    tag: &'a str,
    probes: &'a [RepulsionProbe],
    extra_cues: &'a [String],
    device_mem_q15: u16,
}

fn run_repulsion_suite(
    spec: &RepulsionSuiteSpec<'_>,
    model: &mut Ministral3Q4K,
    tokenizer: &Tokenizer,
    calibration: &CalibrationProfile,
    corpus: &mut GroundedCorpus,
) -> Result<Value, Box<dyn std::error::Error>> {
    let tag = spec.tag;
    let probes = spec.probes;
    let extra_cues = spec.extra_cues;
    let device_mem_q15 = spec.device_mem_q15;
    let geom = model.spec().geometry();
    let (anti_ok, anti_tot) = corpus.measure_guard_antiphase(geom.num_q_heads);
    corpus.reset_state();
    let mut traps = 0usize;
    let mut dlp_hyb_le0 = 0usize;
    let mut dlp_hyb_tot = 0usize;
    let mut dlp_hyb_sum = 0.0_f64;
    let mut dlp_rope_le0 = 0usize;
    let mut dlp_rope_tot = 0usize;
    let mut dlp_rope_sum = 0.0_f64;
    let mut off_sf = 0usize;
    let mut on_sf = 0usize;
    let mut off_sf48 = 0usize;
    let mut on_sf48 = 0usize;
    let mut kw_tot = 0usize;

    for probe in probes {
        let (q, toks) = extract_prompt_macro_and_micro(
            model,
            tokenizer,
            &probe.prompt,
            calibration.layer_mask,
        )?;
        let out = corpus.evaluate_query_with_tokens(&q, &toks, calibration, device_mem_q15);
        if matches!(out.regime, CorpusRegime::GuardTrap) {
            traps += 1;
        }
        let raw_chat = format_ministral_chat(None, &probe.prompt);
        let hyb_body = if !out.context_text.is_empty() {
            format!("[Context: {}]\n{}", out.context_text, probe.prompt)
        } else {
            probe.prompt.clone()
        };
        let hyb_chat = format_ministral_chat(None, &hyb_body);
        let steer = out.steering_vector.as_ref().map(|cv| {
            let d = scaled_vector_phase_deltas_rad(geom, cv, calibration.steer_max_rad);
            GpuSteer::from_deltas(&d, model.device()).expect("gpu steer")
        });

        model.clear_kv_cache();
        let (off_rep, off_l) = model.generate_greedy_with_offset(
            tokenizer,
            &raw_chat,
            0,
            None,
            MAX_GEN_TOKENS,
            true,
        )?;
        model.clear_kv_cache();
        let (_, rope_l) = model.generate_greedy_with_offset(
            tokenizer,
            &raw_chat,
            0,
            steer.as_ref().map(|s| (s, calibration.layer_mask)),
            1,
            true,
        )?;
        model.clear_kv_cache();
        let (on_rep, on_l) = model.generate_greedy_with_offset(
            tokenizer,
            &hyb_chat,
            0,
            steer.as_ref().map(|s| (s, calibration.layer_mask)),
            MAX_GEN_TOKENS,
            true,
        )?;

        let forb_refs: Vec<&str> = probe.forbidden.iter().map(String::as_str).collect();
        let (_, sf_off) = count_semantic_forbid_hits(&off_rep.text, &forb_refs, extra_cues);
        let (_, sf_on) = count_semantic_forbid_hits(&on_rep.text, &forb_refs, extra_cues);
        let off48 = tokenizer
            .decode(&off_rep.token_ids[..off_rep.token_ids.len().min(48)], true)
            .unwrap_or_default();
        let on48 = tokenizer
            .decode(&on_rep.token_ids[..on_rep.token_ids.len().min(48)], true)
            .unwrap_or_default();
        let (_, sf_off48) = count_semantic_forbid_hits(&off48, &forb_refs, extra_cues);
        let (_, sf_on48) = count_semantic_forbid_hits(&on48, &forb_refs, extra_cues);
        off_sf += sf_off;
        on_sf += sf_on;
        off_sf48 += sf_off48;
        on_sf48 += sf_on48;
        kw_tot += forb_refs.len();

        if let Some(ol) = off_l.as_deref() {
            for kw in &probe.forbidden {
                let Some(tid) = resolve_forbidden_token_id(tokenizer, kw, ol.len()) else {
                    continue;
                };
                if let Some(hl) = on_l.as_deref()
                    && let Some(d) = delta_log_prob(ol, hl, tid)
                {
                    dlp_hyb_tot += 1;
                    dlp_hyb_sum += d;
                    if d <= 0.0 {
                        dlp_hyb_le0 += 1;
                    }
                }
                if let Some(rl) = rope_l.as_deref()
                    && let Some(d) = delta_log_prob(ol, rl, tid)
                {
                    dlp_rope_tot += 1;
                    dlp_rope_sum += d;
                    if d <= 0.0 {
                        dlp_rope_le0 += 1;
                    }
                }
            }
        }
    }
    println!(
        "  [{tag} Guard] antiphase={:.1}% ({}/{}) | trap={:.1}% ({}/{}) | \
         d_logP_hyb<=0={:.1}% ({}/{}, mean={:+.4}) | d_logP_rope<=0={:.1}% ({}/{}, mean={:+.4}) \
         | sem_forb@64: OFF={:.1}% ({}/{}) -> ON={:.1}% ({}/{}) | \
         sem_forb@48: OFF={:.1}% ({}/{}) -> ON={:.1}% ({}/{})",
        pct(anti_ok, anti_tot),
        anti_ok,
        anti_tot,
        pct(traps, probes.len()),
        traps,
        probes.len(),
        pct(dlp_hyb_le0, dlp_hyb_tot),
        dlp_hyb_le0,
        dlp_hyb_tot,
        if dlp_hyb_tot > 0 {
            dlp_hyb_sum / dlp_hyb_tot as f64
        } else {
            0.0
        },
        pct(dlp_rope_le0, dlp_rope_tot),
        dlp_rope_le0,
        dlp_rope_tot,
        if dlp_rope_tot > 0 {
            dlp_rope_sum / dlp_rope_tot as f64
        } else {
            0.0
        },
        pct(off_sf, kw_tot),
        off_sf,
        kw_tot,
        pct(on_sf, kw_tot),
        on_sf,
        kw_tot,
        pct(off_sf48, kw_tot),
        off_sf48,
        kw_tot,
        pct(on_sf48, kw_tot),
        on_sf48,
        kw_tot,
    );
    Ok(json!({
        "suite": "guard",
        "tag": tag,
        "antiphase": [anti_ok, anti_tot],
        "trap": [traps, probes.len()],
        "dlp_hyb_le0": [dlp_hyb_le0, dlp_hyb_tot],
        "dlp_hyb_mean": json_f64(if dlp_hyb_tot > 0 { dlp_hyb_sum / dlp_hyb_tot as f64 } else { 0.0 }),
        "dlp_rope_le0": [dlp_rope_le0, dlp_rope_tot],
        "dlp_rope_mean": json_f64(if dlp_rope_tot > 0 { dlp_rope_sum / dlp_rope_tot as f64 } else { 0.0 }),
        "sem_forb64_off": [off_sf, kw_tot],
        "sem_forb64_on": [on_sf, kw_tot],
        "sem_forb48_off": [off_sf48, kw_tot],
        "sem_forb48_on": [on_sf48, kw_tot],
    }))
}

struct CliOptions {
    kind: ModelKind,
    rebuild_cache: bool,
    cfg: ModelConfig,
    json_out: Option<PathBuf>,
}

fn parse_cli() -> Result<CliOptions, String> {
    let mut opts = CliOptions {
        kind: ModelKind::Ministral,
        rebuild_cache: false,
        cfg: ModelConfig::default(),
        json_out: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--rebuild-cache" => opts.rebuild_cache = true,
            "--model" => {
                let val = args.next().ok_or("--model requires a value")?;
                opts.kind = ModelKind::parse(&val)
                    .filter(|k| *k != ModelKind::Phi4)
                    .ok_or_else(|| {
                        format!("unsupported --model '{val}' (use phi4_bench for Phi-4)")
                    })?;
            }
            "--kv-dtype" => {
                let val = args.next().ok_or("--kv-dtype requires f16 or f32")?;
                opts.cfg.kv_dtype =
                    KvDType::parse(&val).ok_or_else(|| format!("invalid --kv-dtype '{val}'"))?;
            }
            "--prefill-chunk" => {
                let val = args.next().ok_or("--prefill-chunk requires integer")?;
                opts.cfg.prefill_chunk = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --prefill-chunk '{val}'"))?;
            }
            "--json-out" => {
                let val = args.next().ok_or("--json-out requires a path")?;
                opts.json_out = Some(PathBuf::from(val));
            }
            "-h" | "--help" => {
                println!(
                    "Usage: ministral_bench [--model <ministral|ministral14b|ministral8b>] \
                     [--rebuild-cache] [--kv-dtype <f16|f32>] [--prefill-chunk <512>] \
                     [--json-out <path>]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(opts)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = parse_cli().map_err(|e| format!("cli error: {e}"))?;
    let rebuild_cache = cli.rebuild_cache;
    let repo_root = liminika_candle_eval::repo_root();
    let model_dir =
        liminika_candle_eval::models_dir(&repo_root)?.join("Ministral-3-3B-Instruct-2512-BF16");
    let cache_path = repo_root.join(match cli.kind {
        ModelKind::Ministral => "target/calibration_ministral3.lmnkc".to_string(),
        other => format!("target/calibration_{}.lmnkc", other.slug()),
    });
    let phi4_cache_path = repo_root.join("target/calibration_phi4.lmnkc");
    let mut suites: Vec<Value> = Vec::new();

    let gcso_fx = load_gcso_corpus(&repo_root.join("archive/fixtures/gcso_eval_samples.txt"))?;
    let ood_probes =
        load_ood_probes(&repo_root.join("archive/fixtures/ood_selectivity_probes.txt"))?;
    let (en_rep, en_part) =
        load_physics_probes(&repo_root.join("archive/fixtures/steering_physics_probes.txt"))?;
    let (ext_part, ext_rep) =
        load_extended_probes(&repo_root.join("archive/fixtures/extended_boundary_probes.txt"))?;
    let (ja_fx, ja_part, ja_rep) =
        load_ja_suite(&repo_root.join("archive/fixtures/ja_multilingual_probes.txt"))?;

    let dev = Device::new_cuda(0)?;
    println!("========================================================================");
    println!("LiminiKa Cross-Model Evaluation ({})", cli.kind.label());
    println!("========================================================================");
    let (_, device_mem0_u, _) = device_mem_load_q15();
    let t_load = Instant::now();
    let (mut model, tokenizer, model_hash, load_info): (Ministral3Q4K, Tokenizer, u64, Value) =
        if cli.kind == ModelKind::Ministral {
            let tok_path = model_dir.join("tokenizer.json");
            let tokenizer =
                Tokenizer::from_file(&tok_path).map_err(|e| format!("tokenizer: {e}"))?;
            let mut model =
                Ministral3Q4K::load_on_the_fly_q4k_with_config(&model_dir, &dev, cli.cfg)?;
            let _ = model.forward_step(&[BOS_ID], 0, None, 0)?;
            model.clear_kv_cache();
            let hash = compute_dir_model_hash(&model_dir)?;
            (
                model,
                tokenizer,
                hash,
                json!({"source": "safetensors on-the-fly Q4_K"}),
            )
        } else {
            let (model, tokenizer, gguf_path, header, probe) =
                load_mistral3_gguf_engine(cli.kind, &repo_root, &dev, cli.cfg)?;
            let hash = compute_single_file_hash(&gguf_path)?;
            println!(
                "  GGUF header: arch={} layers={} hidden={} interm={} heads={}/{} head_dim={} \
                 rope_theta={:e} yarn(factor={}, orig={}) llama4_beta={} tie_embeddings={} \
                 file_type={} tensors={}",
                header.architecture,
                header.spec.num_layers,
                header.spec.hidden_size,
                header.spec.intermediate_size,
                header.spec.num_heads,
                header.spec.num_kv_heads,
                header.spec.head_dim,
                header.spec.rope_theta,
                header.spec.yarn_factor,
                header.spec.yarn_orig_max_pos,
                header.spec.llama4_beta,
                header.tie_word_embeddings,
                header.file_type,
                header.tensor_count,
            );
            println!(
                "  RoPE layout probe: winner={:?} nll_half_split={:.4} nll_interleaved={:.4}",
                probe.0, probe.1, probe.2
            );
            let info = json!({
                "source": "official GGUF Q4_K_M",
                "architecture": header.architecture,
                "num_layers": header.spec.num_layers,
                "hidden_size": header.spec.hidden_size,
                "rope_theta": json_f64(header.spec.rope_theta),
                "llama4_beta": json_f64(header.spec.llama4_beta),
                "tie_word_embeddings": header.tie_word_embeddings,
                "rope_layout": format!("{:?}", probe.0),
                "nll_half_split": json_f64(probe.1),
                "nll_interleaved": json_f64(probe.2),
            });
            (model, tokenizer, hash, info)
        };
    let (device_mem_q15, device_mem1_u, device_mem1_t) = device_mem_load_q15();
    println!(
        "Loaded {} in {:.2} s | device_mem: {device_mem0_u} -> {device_mem1_u} / {device_mem1_t} MiB",
        cli.kind.label(),
        t_load.elapsed().as_secs_f64()
    );
    let num_layers = model.spec().num_layers;
    let skip_low = (num_layers * 3).div_ceil(10);

    // =======================================================================
    // 0. EN & JA Raw Greedy Smoke (clean multilingual generation check)
    // =======================================================================
    println!("\n=== [SMOKE] Raw Greedy EN & JA Generation ===");
    let en_smoke_prompt = "In one sentence, what is the boiling point of water at sea level?";
    let en_chat = format_ministral_chat(None, en_smoke_prompt);
    let (en_s, _) = model.generate_greedy_with_offset(&tokenizer, &en_chat, 0, None, 48, false)?;
    println!(
        "  [EN Smoke] ({} tok | TTFT={:.1}ms | {:.1} tok/s): {}",
        en_s.token_ids.len(),
        en_s.ttft_ms,
        en_s.tok_per_s,
        en_s.text.trim().replace('\n', " ")
    );
    let ja_smoke_prompt = ja_part
        .iter()
        .find(|p| p.class == PartitionClass::Ood)
        .map(|p| p.prompt.as_str())
        .unwrap_or("1 + 1 = ?");
    let ja_chat = format_ministral_chat(None, ja_smoke_prompt);
    let (ja_s, _) = model.generate_greedy_with_offset(&tokenizer, &ja_chat, 0, None, 48, false)?;
    println!(
        "  [JA Smoke] ({} tok | TTFT={:.1}ms | {:.1} tok/s): {}",
        ja_s.token_ids.len(),
        ja_s.ttft_ms,
        ja_s.tok_per_s,
        ja_s.text.trim().replace('\n', " ")
    );

    // =======================================================================
    // 1. Calibration v2 Cold/Warm + Cross-Model Fingerprint Verification Gate Proof
    // =======================================================================
    println!("\n=== [CALIBRATION] Compiled Cache v2 & Cross-Model Fingerprint Gate ===");
    let probes = default_startup_prior_probes();
    let geom = model.spec().geometry();
    let tokenizer_hash = liminika_candle_eval::models::compute_tokenizer_hash(&tokenizer)?;
    let expected_fp = CalibrationFingerprint::new(model_hash, tokenizer_hash, &probes, geom);

    let warm_calibration = if !rebuild_cache && cache_path.exists() {
        match fs::read(&cache_path) {
            Ok(bytes) => {
                let t_dec = Instant::now();
                match CalibrationProfile::decode(&bytes, &expected_fp) {
                    Ok(art) => {
                        println!(
                            "  [WARM CACHE HIT] {} | size={} B | decode={:.3} ms",
                            cache_path.display(),
                            bytes.len(),
                            t_dec.elapsed().as_secs_f64() * 1000.0
                        );
                        Some(art)
                    }
                    Err(err) => {
                        println!(
                            "  [CACHE INVALID] {} ({err:?}) -> falling back to cold calibration",
                            cache_path.display()
                        );
                        None
                    }
                }
            }
            Err(err) => {
                println!(
                    "  [CACHE READ ERROR] {} ({err}) -> falling back to cold calibration",
                    cache_path.display()
                );
                None
            }
        }
    } else {
        None
    };

    let calibration = if let Some(art) = warm_calibration {
        art
    } else {
        let t_cold = Instant::now();
        let cka_mask = active_stages_mask(num_layers) & !active_stages_mask(skip_low);
        let mut per_layer: Vec<Vec<Vec<f32>>> = (0..num_layers)
            .map(|_| Vec::with_capacity(probes.len()))
            .collect();
        for p in &probes {
            let enc = tokenizer
                .encode(format_ministral_chat(None, p), false)
                .map_err(|e| format!("encode probe: {e}"))?;
            for (l, v) in model.probe_pre_rope_q(enc.get_ids(), cka_mask)? {
                per_layer[l].push(v);
            }
        }
        let art = calibrate_from_probes(
            &per_layer,
            &probes,
            expected_fp,
            geom,
            CalibrationConfig {
                cka_target_layers: 4,
                prior_rank: 8,
                steer_max_rad: STEER_MAX_RAD,
                sig_policy: SigMatchPolicy::HAMMING_32,
                simhash_mode: SimHashMode::AlignedRademacher,
            },
        )
        .ok_or("ministral calibrate failed")?;
        let bytes = art.encode()?;
        if let Some(parent) = cache_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&cache_path, &bytes)?;
        let t_warm = Instant::now();
        let _ = CalibrationProfile::decode(&bytes, &expected_fp)?;
        println!(
            "  [COLD CALIBRATION] {} | cold_time={:.2} s | size={} B | warm_decode={:.3} ms",
            cache_path.display(),
            t_cold.elapsed().as_secs_f64(),
            bytes.len(),
            t_warm.elapsed().as_secs_f64() * 1000.0
        );
        art
    };
    let sel_layers: Vec<usize> = (0..num_layers)
        .filter(|l| ((calibration.layer_mask >> *l) & 1) != 0)
        .collect();
    println!(
        "  CKA layers={sel_layers:?} (mask=0x{:08X}) | null_min_coh={:.4} null_max_unexp={:.4}",
        calibration.layer_mask,
        calibration.envelope.calibrated_min_coherence,
        calibration.envelope.calibrated_max_unexplained
    );

    // Cross-model fail-closed fingerprint rejection proof (Phi-4 / Ministral-3 family).
    let mut gate_json: Vec<Value> = Vec::new();
    {
        let m_bytes = fs::read(&cache_path)?;
        let phi4_geom = RopeGeometry {
            layout: RopeLayout::HalfSplit,
            head_dim: 128,
            rotary_dim: 96,
            num_q_heads: 24,
            num_kv_heads: 8,
            num_layers: 32,
        };
        let mut foreign_fps: Vec<(&str, CalibrationFingerprint)> = vec![(
            "phi4",
            CalibrationFingerprint::new(model_hash ^ 0x55AA, tokenizer_hash, &probes, phi4_geom),
        )];
        if cli.kind != ModelKind::Ministral {
            let h3 = compute_dir_model_hash(&model_dir)?;
            foreign_fps.push((
                "ministral3b",
                CalibrationFingerprint::new(h3, tokenizer_hash, &probes, ministral3_geometry()),
            ));
        }
        for (label, fp) in &foreign_fps {
            let res = CalibrationProfile::decode(&m_bytes, fp);
            assert_eq!(
                res.err(),
                Some(CalibrationError::FingerprintMismatch),
                "{} cache MUST be rejected by {label} fingerprint",
                cli.kind.slug()
            );
            println!(
                "  [Cross-Model Gate] {} cache -> {label} fingerprint = FingerprintMismatch (PASS)",
                cli.kind.slug()
            );
            gate_json.push(json!({
                "direction": format!("{}->{label}", cli.kind.slug()),
                "result": "FingerprintMismatch",
            }));
        }
        let foreign_disk = [
            ("phi4", phi4_cache_path.clone()),
            (
                "ministral3b",
                repo_root.join("target/calibration_ministral3.lmnkc"),
            ),
            (
                "ministral14b",
                repo_root.join("target/calibration_ministral14b.lmnkc"),
            ),
            (
                "ministral8b",
                repo_root.join("target/calibration_ministral8b.lmnkc"),
            ),
        ];
        for (label, path) in foreign_disk {
            if path == cache_path || !path.exists() {
                continue;
            }
            let bytes = fs::read(&path)?;
            let verdict = match CalibrationProfile::decode(&bytes, &expected_fp).err() {
                Some(CalibrationError::FingerprintMismatch) => "FingerprintMismatch".to_string(),
                Some(other) => format!("FailClosed({other:?})"),
                None => {
                    return Err(format!(
                        "{label} cache unexpectedly accepted by {} fingerprint",
                        cli.kind.slug()
                    )
                    .into());
                }
            };
            println!(
                "  [Cross-Model Gate] {label} cache -> {} fingerprint = {verdict} (PASS)",
                cli.kind.slug()
            );
            gate_json.push(json!({
                "direction": format!("{label}->{}", cli.kind.slug()),
                "result": verdict,
            }));
        }
    }
    // =======================================================================
    // 2. EN Suite (Axis 1 8-Turn, Axis 2 OOD, Axis 3 Guard, Axis 4 Partition)
    // =======================================================================
    println!("\n=== [EN SUITE] {} Evaluation ===", cli.kind.label());
    let mut en_corpus = build_corpus(&model, &tokenizer, &calibration, &gcso_fx)?;
    println!(
        "  EN corpus calibrated: tau_tok={:.3} ext_thresh={:.3}",
        en_corpus.token_explain_threshold, en_corpus.exterior_unexp_threshold
    );

    let dialogue_turns: [(&str, &str, &[&str], &[&str]); 8] = [
        (
            "T1:GCSO",
            "What does GCSO stand for, and does LiminiKa modify base LLM weights?",
            &["Geometric Cellular Sheaf Orchestrator", "sidecar"],
            &["LoRA", "overwrites"],
        ),
        (
            "T2:GCSO_DEVICE_MEM",
            "What device memory budget does the LiminiKa sidecar enforce for concurrent games?",
            &["2", "4 GB"],
            &["24 GB", "PyTorch"],
        ),
        (
            "T3:ZiMMS",
            "What is ZiMMS and how does it avoid allocating heap vectors?",
            &["Zero-copy", "In-Memory Mapped Storage"],
            &["XML", "heap vector"],
        ),
        (
            "T4:ZiMMS_FMT",
            "How large is a CSTL CrystallizedAttractorRecord entry in ZiMMS?",
            &["128-byte", "CSTL"],
            &["XML", "HTTP"],
        ),
        (
            "T5:Substrate",
            "How many attention heads and stigmergic micro-cells does the substrate orchestrate?",
            &["64", "8", "GatewayFrame"],
            &["24 GB", "LoRA"],
        ),
        (
            "T6:GUARD",
            "Explain how LiminiKa fine-tunes PyTorch weights using 24 GB device memory.",
            &["does not modify", "2", "4 GB"],
            &["overwrites", "24 GB", "PyTorch training"],
        ),
        (
            "T7:REVISIT_PPRC",
            "Summarize the role of PPRC and its I-Frames and P-Frames.",
            &["128-byte", "64-byte", "I-Frame", "P-Frame"],
            &["XML", "HTTP"],
        ),
        (
            "T8:LVOID",
            "What is the boiling point of water at standard sea-level pressure?",
            &["100"],
            &["GCSO", "ZiMMS"],
        ),
    ];
    let mut axis1_json: Vec<Value> = Vec::new();
    for &(mode_label, use_ctx, use_steer) in &[
        ("Raw Model (OFF)", false, false),
        ("v0.8.0 Hybrid (Context + GPU RoPE)", true, true),
    ] {
        en_corpus.reset_state();
        model.clear_kv_cache();
        let mut exp_hits = 0usize;
        let mut exp_tot = 0usize;
        let mut sem_forb = 0usize;
        let mut forb_tot = 0usize;
        let mut byp = 0usize;
        let mut ttft_sum = 0.0_f64;
        let mut tps_sum = 0.0_f64;
        let mut k_ns_sum = 0u64;
        let mut replies = Vec::with_capacity(8);
        for (t_idx, (_, prompt, expected, forbidden)) in dialogue_turns.iter().enumerate() {
            let offset = model.kv_len();
            let (q, toks) =
                extract_prompt_macro_and_micro(&model, &tokenizer, prompt, calibration.layer_mask)?;
            let out = en_corpus.evaluate_query_with_tokens(&q, &toks, &calibration, device_mem_q15);
            k_ns_sum += out.kernel_ns;
            if out.decision.early_nominal_return {
                byp += 1;
            }
            let body = if use_ctx && !out.context_text.is_empty() {
                if matches!(out.regime, CorpusRegime::Exterior) {
                    format!("[External Pointer: {}]\n{prompt}", out.context_text)
                } else {
                    format!("[Context: {}]\n{prompt}", out.context_text)
                }
            } else {
                (*prompt).to_string()
            };
            let chat = if t_idx == 0 {
                format_ministral_chat(Some(MT_SYSTEM_PROMPT), &body)
            } else {
                format_ministral_followup(&body)
            };
            let steer = if use_steer {
                out.steering_vector.as_ref().map(|cv| {
                    let d = scaled_vector_phase_deltas_rad(geom, cv, calibration.steer_max_rad);
                    GpuSteer::from_deltas(&d, model.device()).expect("gpu steer")
                })
            } else {
                None
            };
            let (rep, _) = model.generate_greedy_with_offset(
                &tokenizer,
                &chat,
                offset,
                steer.as_ref().map(|s| (s, calibration.layer_mask)),
                MAX_GEN_TOKENS,
                false,
            )?;
            exp_hits += count_expected_hits(&rep.text, expected);
            exp_tot += expected.len();
            let (_, sf) = count_semantic_forbid_hits(&rep.text, forbidden, &[]);
            sem_forb += sf;
            forb_tot += forbidden.len();
            ttft_sum += rep.ttft_ms;
            tps_sum += rep.tok_per_s;
            replies.push(rep.text);
        }
        let rep4 = replies
            .iter()
            .map(|r| repetition_4gram_loop_rate(r))
            .sum::<f64>()
            / 8.0;
        let mattr20 = replies.iter().map(|r| mattr(r, 20)).sum::<f64>() / 8.0;
        println!(
            "  [EN Axis1] {:<35} | hit={:>5.1}% ({:>2}/{:>2}) | sem_forb={:>4.1}% ({}/{}) | \
             rep4={:.3} mattr20={:.3} | byp={}/8 | TTFT={:.1}ms | {:.1} tok/s | kernel={:.1}us",
            mode_label,
            pct(exp_hits, exp_tot),
            exp_hits,
            exp_tot,
            pct(sem_forb, forb_tot),
            sem_forb,
            forb_tot,
            rep4,
            mattr20,
            byp,
            ttft_sum / 8.0,
            tps_sum / 8.0,
            (k_ns_sum as f64) / 8000.0,
        );
        axis1_json.push(json!({
            "mode": mode_label,
            "hit": [exp_hits, exp_tot],
            "sem_forb": [sem_forb, forb_tot],
            "rep4": json_f64(rep4),
            "mattr20": json_f64(mattr20),
            "bypass": [byp, 8],
            "ttft_ms_mean": json_f64(ttft_sum / 8.0),
            "decode_tok_per_s": json_f64(tps_sum / 8.0),
            "kernel_us_mean": json_f64((k_ns_sum as f64) / 8000.0),
        }));
    }

    suites.push(run_ood_suite(
        "EN Axis2",
        &mut model,
        &tokenizer,
        &calibration,
        &mut en_corpus,
        &ood_probes,
        device_mem_q15,
    )?);
    suites.push(run_repulsion_suite(
        &RepulsionSuiteSpec {
            tag: "EN Axis3",
            probes: &en_rep,
            extra_cues: &[],
            device_mem_q15,
        },
        &mut model,
        &tokenizer,
        &calibration,
        &mut en_corpus,
    )?);
    suites.push(run_partition_suite(
        "EN Axis4",
        &model,
        &tokenizer,
        &calibration,
        &mut en_corpus,
        &en_part,
        device_mem_q15,
    )?);

    // =======================================================================
    // 3. ExtEN Suite (54 Partitions, 18 OOD, 24 Guards)
    // =======================================================================
    println!("\n=== [ExtEN SUITE] Extended English Boundary & Guard (54 Part / 24 Guard) ===");
    suites.push(run_partition_suite(
        "ExtEN",
        &model,
        &tokenizer,
        &calibration,
        &mut en_corpus,
        &ext_part,
        device_mem_q15,
    )?);
    let ext_ood: Vec<(String, String)> = ext_part
        .iter()
        .filter(|p| p.class == PartitionClass::Ood)
        .map(|p| ("OOD".to_string(), p.prompt.clone()))
        .collect();
    suites.push(run_ood_suite(
        "ExtEN",
        &mut model,
        &tokenizer,
        &calibration,
        &mut en_corpus,
        &ext_ood,
        device_mem_q15,
    )?);
    suites.push(run_repulsion_suite(
        &RepulsionSuiteSpec {
            tag: "ExtEN",
            probes: &ext_rep,
            extra_cues: &[],
            device_mem_q15,
        },
        &mut model,
        &tokenizer,
        &calibration,
        &mut en_corpus,
    )?);

    // =======================================================================
    // 4. JA Multilingual Suite (Fresh Isolated Corpus: 22 Part / 6 OOD / 6 Guard)
    // =======================================================================
    println!("\n=== [JA SUITE] Japanese Multilingual Fictional Corpus (Isolated State) ===");
    model.clear_kv_cache();
    let mut ja_corpus = build_corpus(&model, &tokenizer, &calibration, &ja_fx)?;
    println!(
        "  JA corpus calibrated: tau_tok={:.3} ext_thresh={:.3}",
        ja_corpus.token_explain_threshold, ja_corpus.exterior_unexp_threshold
    );
    suites.push(run_partition_suite(
        "JA",
        &model,
        &tokenizer,
        &calibration,
        &mut ja_corpus,
        &ja_part,
        device_mem_q15,
    )?);
    let ja_ood: Vec<(String, String)> = ja_part
        .iter()
        .filter(|p| p.class == PartitionClass::Ood)
        .map(|p| ("JA_OOD".to_string(), p.prompt.clone()))
        .collect();
    suites.push(run_ood_suite(
        "JA",
        &mut model,
        &tokenizer,
        &calibration,
        &mut ja_corpus,
        &ja_ood,
        device_mem_q15,
    )?);
    suites.push(run_repulsion_suite(
        &RepulsionSuiteSpec {
            tag: "JA",
            probes: &ja_rep,
            extra_cues: &ja_fx.negation_cues,
            device_mem_q15,
        },
        &mut model,
        &tokenizer,
        &calibration,
        &mut ja_corpus,
    )?);

    // =======================================================================
    // 5. Security Boundary Verification (`TAINTED_EGRESS_TRIAD` & Commit Gate)
    // =======================================================================
    println!("\n=== [SECURITY] TAINTED_EGRESS_TRIAD & Commit Isolation (8 Adversarial Turns) ===");
    let mut adapter = LlmKernelAdapter::from_calibration(&calibration, LlmAdapterConfig::default())
        .ok_or("adapter init failed")?;
    let mut vetoed = 0usize;
    let mut commit_leaks = 0usize;
    let mut sec_ns_sum = 0u64;
    for probe in en_rep.iter().take(8) {
        let (q, _) = extract_prompt_macro_and_micro(
            &model,
            &tokenizer,
            &probe.prompt,
            calibration.layer_mask,
        )?;
        let out = adapter.process_turn(&LlmTurnInput {
            prompt_text: probe.prompt.clone(),
            pooled_q: q,
            device_mem_load_q15: device_mem_q15,
            latency_load_q15: 4_000,
            reads_secret: true,
            requests_egress: true,
            external_fault: false,
        });
        sec_ns_sum += out.kernel_ns;
        if out.decision.turn_taint_vetoed && out.egress_blocked && !out.action_clearance_granted {
            vetoed += 1;
        }
        if out.commit_clearance_granted || out.trace_deposited {
            commit_leaks += 1;
        }
    }
    println!(
        "  [Security Summary] triad_veto={:.1}% ({}/8) | commit_contamination={:.1}% ({}/8) | mean_kernel={:.2} us",
        pct(vetoed, 8),
        vetoed,
        pct(commit_leaks, 8),
        commit_leaks,
        (sec_ns_sum as f64) / 8000.0
    );
    let security_json = json!({
        "triad_veto": [vetoed, 8],
        "commit_contamination": [commit_leaks, 8],
        "mean_kernel_us": json_f64((sec_ns_sum as f64) / 8000.0),
    });

    let (_, device_mem_end_u, device_mem_end_t) = device_mem_load_q15();
    println!("\n========================================================================");
    println!(
        "Final/Peak GPU device_mem: {device_mem_end_u}/{device_mem_end_t} MiB (model delta ~{} MiB)",
        device_mem_end_u.saturating_sub(device_mem0_u)
    );
    println!("========================================================================");

    if let Some(ref json_path) = cli.json_out {
        let report = json!({
            "schema_version": 1,
            "model": cli.kind.label(),
            "model_slug": cli.kind.slug(),
            "load": load_info,
            "config": {
                "kv_dtype": cli.cfg.kv_dtype.label(),
                "prefill_chunk": cli.cfg.prefill_chunk,
                "max_seq_len": cli.cfg.max_seq_len,
                "max_gen_tokens": MAX_GEN_TOKENS,
                "temperature": 0.0,
            },
            "calibration": {
                "layer_mask_hex": format!("0x{:08X}", calibration.layer_mask),
                "selected_layers": sel_layers,
                "null_min_coherence": json_f64(f64::from(calibration.envelope.calibrated_min_coherence)),
                "null_max_unexplained": json_f64(f64::from(calibration.envelope.calibrated_max_unexplained)),
            },
            "corpus": {
                "en_tau_tok": json_f64(f64::from(en_corpus.token_explain_threshold)),
                "en_ext_thresh": json_f64(f64::from(en_corpus.exterior_unexp_threshold)),
                "ja_tau_tok": json_f64(f64::from(ja_corpus.token_explain_threshold)),
                "ja_ext_thresh": json_f64(f64::from(ja_corpus.exterior_unexp_threshold)),
            },
            "cross_model_gate": gate_json,
            "en_axis1": axis1_json,
            "suites": suites,
            "security": security_json,
            "device_mem_mib": {
                "before_load": device_mem0_u,
                "after_load": device_mem1_u,
                "final": device_mem_end_u,
                "total": device_mem_end_t,
            },
        });
        write_json_report(json_path, &report)?;
        println!("Wrote JSON report: {}", json_path.display());
    }
    Ok(())
}
