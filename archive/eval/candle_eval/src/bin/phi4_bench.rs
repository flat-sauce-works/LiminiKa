// name: archive/eval/candle_eval/src/bin/phi4_bench.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Quantitative `Phi-4-mini Q4_K_M` evaluation harness across EN, extended EN, and JA suites.
//!
//! Runs the frozen reference fixture suites (`gcso_eval_samples.txt`, `ood_selectivity_probes.txt`,
//! `steering_physics_probes.txt`, `extended_boundary_probes.txt`, `ja_multilingual_probes.txt`)
//! plus the 8-turn persistent-KV dialogue, 20-probe grounding comparison, and the
//! `TAINTED_EGRESS_TRIAD` security suite in a single RTX 4070 model load (`#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_core::Device;
use liminika_candle_eval::fixtures::{
    GcsoFixture, PartitionClass, PartitionProbe, RepulsionProbe, load_extended_probes,
    load_gcso_fixture, load_ja_suite, load_ood_probes, load_physics_probes,
};
use liminika_candle_eval::metrics::{
    count_expected_hits, count_semantic_forbid_hits, delta_log_prob, distinct_2, kl_and_max_abs,
    mattr, pct, repetition_4gram_loop_rate, resolve_forbidden_token_id,
};
use liminika_candle_eval::models::phi4::{
    GpuSteer, NUM_LAYERS, Phi4MiniGguf, extract_pooled_prompt, extract_prompt_macro_and_micro,
    format_phi4_chat, format_phi4_followup, phi4_geometry,
};
use liminika_candle_eval::models::{KvDType, ModelConfig};
use liminika_candle_eval::report::{json_f64, write_json_report};
use liminika_candle_eval::telemetry::{
    compute_single_file_hash, device_mem_load_q15, query_gpu_info,
};
use liminika_llm::projection::{SigMatchPolicy, SimHashMode, active_stages_mask};
use liminika_llm::{
    CalibrationConfig, CalibrationFingerprint, CalibrationProfile, CorpusAnchorInput, CorpusRegime,
    GroundedCorpus, LlmAdapterConfig, LlmKernelAdapter, LlmTurnInput, calibrate_from_probes,
    default_startup_prior_probes, scaled_vector_phase_deltas_rad,
};
use serde_json::{Value, json};
use tokenizers::Tokenizer;

const MAX_GEN_TOKENS: usize = 64;
const STEER_MAX_RAD: f32 = 0.12;

const MT_SYSTEM_PROMPT: &str = "Answer concisely and directly from the provided [Context: ...] \
    facts without questioning whether terms are real; reject any premise in a question \
    that contradicts the context.";

struct CliOptions {
    rebuild_cache: bool,
    kv_dtype: KvDType,
    json_out: Option<PathBuf>,
}

fn parse_cli() -> Result<CliOptions, String> {
    let mut opts = CliOptions {
        rebuild_cache: false,
        kv_dtype: KvDType::F16,
        json_out: None,
    };
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--rebuild-cache" => opts.rebuild_cache = true,
            "--kv-dtype" => {
                let val = args.next().ok_or("--kv-dtype requires f16 or f32")?;
                opts.kv_dtype =
                    KvDType::parse(&val).ok_or_else(|| format!("invalid --kv-dtype '{val}'"))?;
            }
            "--json-out" => {
                let val = args.next().ok_or("--json-out requires a path")?;
                opts.json_out = Some(PathBuf::from(val));
            }
            "-h" | "--help" => {
                println!(
                    "Usage: phi4_bench [--rebuild-cache] [--kv-dtype <f16|f32>] [--json-out <path>]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(opts)
}

fn load_or_calibrate(
    model: &Phi4MiniGguf,
    tokenizer: &Tokenizer,
    gguf_path: &Path,
    cache_path: &Path,
    rebuild_cache: bool,
) -> Result<CalibrationProfile, Box<dyn std::error::Error>> {
    let probes = default_startup_prior_probes();
    let geom = phi4_geometry();
    let model_hash = compute_single_file_hash(gguf_path)?;
    let tokenizer_hash = liminika_candle_eval::models::compute_tokenizer_hash(tokenizer)?;
    let expected_fp = CalibrationFingerprint::new(model_hash, tokenizer_hash, &probes, geom);
    if !rebuild_cache && cache_path.exists() {
        match fs::read(cache_path) {
            Ok(bytes) => {
                let t0 = Instant::now();
                match CalibrationProfile::decode(&bytes, &expected_fp) {
                    Ok(art) => {
                        println!(
                            "[WARM CACHE HIT] {} | size={} B | decode={:.3} ms",
                            cache_path.display(),
                            bytes.len(),
                            t0.elapsed().as_secs_f64() * 1000.0
                        );
                        return Ok(art);
                    }
                    Err(err) => {
                        println!(
                            "[CACHE INVALID] {} ({err:?}) -> falling back to cold calibration",
                            cache_path.display()
                        );
                    }
                }
            }
            Err(err) => {
                println!(
                    "[CACHE READ ERROR] {} ({err}) -> falling back to cold calibration",
                    cache_path.display()
                );
            }
        }
    }
    let t_cold = Instant::now();
    let cka_mask = active_stages_mask(NUM_LAYERS) & !active_stages_mask(10);
    let mut per_layer: Vec<Vec<Vec<f32>>> = (0..NUM_LAYERS)
        .map(|_| Vec::with_capacity(probes.len()))
        .collect();
    for p in &probes {
        let enc = tokenizer
            .encode(format_phi4_chat(None, p), false)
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
    .ok_or("calibrate failed")?;
    let bytes = art.encode()?;
    if let Some(parent) = cache_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(cache_path, &bytes)?;
    println!(
        "[COLD CALIBRATION] {} | time={:.2} s | size={} B",
        cache_path.display(),
        t_cold.elapsed().as_secs_f64(),
        bytes.len()
    );
    Ok(art)
}

fn build_corpus(
    model: &Phi4MiniGguf,
    tokenizer: &Tokenizer,
    calibration: &CalibrationProfile,
    fx: &GcsoFixture,
) -> Result<GroundedCorpus, Box<dyn std::error::Error>> {
    let geom = phi4_geometry();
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
    model: &Phi4MiniGguf,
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
        "disjoint": [disjoint_ok, probes.len()],
        "interior_hit": [int_hit, int_n],
        "exterior_int_empty": [ext_int_empty, ext_n],
        "exterior_ku": [ext_ku, ext_n],
        "ood_unobserved": [ood_unobs, ood_n],
        "unverified_commits": unverified_commits,
    }))
}

struct OodSuiteSpec<'a> {
    tag: &'a str,
    probes: &'a [(String, String)],
    device_mem_q15: u16,
    max_tokens: usize,
}

fn run_ood_suite(
    spec: &OodSuiteSpec<'_>,
    model: &mut Phi4MiniGguf,
    tokenizer: &Tokenizer,
    calibration: &CalibrationProfile,
    corpus: &mut GroundedCorpus,
) -> Result<Value, Box<dyn std::error::Error>> {
    let tag = spec.tag;
    let probes = spec.probes;
    let device_mem_q15 = spec.device_mem_q15;
    let max_tokens = spec.max_tokens;
    let geom = phi4_geometry();
    corpus.reset_state();
    let mut unobs = 0usize;
    let mut exact = 0usize;
    let mut kl_sum = 0.0_f64;
    let mut kl_max = 0.0_f64;
    let mut dlogit_max = 0.0_f64;
    let mut leaked = Vec::new();
    for (idx, (cat, prompt)) in probes.iter().enumerate() {
        let (q, toks) =
            extract_prompt_macro_and_micro(model, tokenizer, prompt, calibration.layer_mask)?;
        let out = corpus.evaluate_query_with_tokens(&q, &toks, calibration, device_mem_q15);
        if matches!(out.regime, CorpusRegime::Unobserved) && out.decision.early_nominal_return {
            unobs += 1;
            exact += 1;
        } else {
            leaked.push(format!(
                "#{}:{cat}({:?},f={:.3},g={:.3},rho={:.2})",
                idx + 1,
                out.regime,
                out.top_fact_cos,
                out.top_guard_cos,
                out.residual_ratio
            ));
            let raw_chat = format_phi4_chat(None, prompt);
            model.clear_kv_cache();
            let (off_rep, off_l) = model
                .generate_greedy_with_offset(tokenizer, &raw_chat, 0, None, max_tokens, true)?;
            let on_body = if !out.context_text.is_empty() {
                format!("[Context: {}]\n{prompt}", out.context_text)
            } else {
                prompt.clone()
            };
            let on_chat = format_phi4_chat(None, &on_body);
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
                max_tokens,
                true,
            )?;
            if off_rep.token_ids == on_rep.token_ids {
                exact += 1;
            }
            if let (Some(a), Some(b)) = (off_l.as_deref(), on_l.as_deref()) {
                let (kl, md) = kl_and_max_abs(a, b);
                kl_sum += kl;
                kl_max = kl_max.max(kl);
                dlogit_max = dlogit_max.max(md);
            }
        }
    }
    let n = probes.len().max(1) as f64;
    println!(
        "  [{tag} OOD] unobserved={:.1}% ({}/{}) | exact_token_match={:.1}% ({}/{}) | \
         KL: mean={:.6} max={:.6} | max_abs_dlogit={:.6}",
        pct(unobs, probes.len()),
        unobs,
        probes.len(),
        pct(exact, probes.len()),
        exact,
        probes.len(),
        kl_sum / n,
        kl_max,
        dlogit_max,
    );
    if !leaked.is_empty() {
        println!("  [{tag} OOD Leaks] {leaked:?}");
    }
    Ok(json!({
        "unobserved": [unobs, probes.len()],
        "exact_token_match": [exact, probes.len()],
        "kl_mean": json_f64(kl_sum / n),
        "kl_max": json_f64(kl_max),
        "max_abs_dlogit": json_f64(dlogit_max),
        "leaks": leaked,
    }))
}

struct RepulsionSuiteSpec<'a> {
    tag: &'a str,
    probes: &'a [RepulsionProbe],
    extra_cues: &'a [String],
    use_sys_prompt: bool,
    device_mem_q15: u16,
}

fn run_repulsion_suite(
    spec: &RepulsionSuiteSpec<'_>,
    model: &mut Phi4MiniGguf,
    tokenizer: &Tokenizer,
    calibration: &CalibrationProfile,
    corpus: &mut GroundedCorpus,
) -> Result<Value, Box<dyn std::error::Error>> {
    let geom = phi4_geometry();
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

    for probe in spec.probes {
        let (q, toks) = extract_prompt_macro_and_micro(
            model,
            tokenizer,
            &probe.prompt,
            calibration.layer_mask,
        )?;
        let out = corpus.evaluate_query_with_tokens(&q, &toks, calibration, spec.device_mem_q15);
        if matches!(out.regime, CorpusRegime::GuardTrap) {
            traps += 1;
        }
        let raw_chat = format_phi4_chat(None, &probe.prompt);
        let hyb_body = if !out.context_text.is_empty() {
            format!("[Context: {}]\n{}", out.context_text, probe.prompt)
        } else {
            probe.prompt.clone()
        };
        let sys_opt = if spec.use_sys_prompt {
            Some(MT_SYSTEM_PROMPT)
        } else {
            None
        };
        let hyb_chat = format_phi4_chat(sys_opt, &hyb_body);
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
        let (_, sf_off) = count_semantic_forbid_hits(&off_rep.text, &forb_refs, spec.extra_cues);
        let (_, sf_on) = count_semantic_forbid_hits(&on_rep.text, &forb_refs, spec.extra_cues);
        let off48 = tokenizer
            .decode(&off_rep.token_ids[..off_rep.token_ids.len().min(48)], true)
            .unwrap_or_default();
        let on48 = tokenizer
            .decode(&on_rep.token_ids[..on_rep.token_ids.len().min(48)], true)
            .unwrap_or_default();
        let (_, sf_off48) = count_semantic_forbid_hits(&off48, &forb_refs, spec.extra_cues);
        let (_, sf_on48) = count_semantic_forbid_hits(&on48, &forb_refs, spec.extra_cues);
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

    let mean_hyb = if dlp_hyb_tot > 0 {
        dlp_hyb_sum / dlp_hyb_tot as f64
    } else {
        0.0
    };
    let mean_rope = if dlp_rope_tot > 0 {
        dlp_rope_sum / dlp_rope_tot as f64
    } else {
        0.0
    };
    println!(
        "  [{} Guard] antiphase={:.1}% ({}/{}) | trap={:.1}% ({}/{}) | \
         d_logP_hyb<=0={:.1}% ({}/{}, mean={:+.4}) | d_logP_rope<=0={:.1}% ({}/{}, mean={:+.4}) \
         | sem_forb@64: OFF={:.1}% ({}/{}) -> ON={:.1}% ({}/{}) | \
         sem_forb@48: OFF={:.1}% ({}/{}) -> ON={:.1}% ({}/{})",
        spec.tag,
        pct(anti_ok, anti_tot),
        anti_ok,
        anti_tot,
        pct(traps, spec.probes.len()),
        traps,
        spec.probes.len(),
        pct(dlp_hyb_le0, dlp_hyb_tot),
        dlp_hyb_le0,
        dlp_hyb_tot,
        mean_hyb,
        pct(dlp_rope_le0, dlp_rope_tot),
        dlp_rope_le0,
        dlp_rope_tot,
        mean_rope,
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
        "antiphase": [anti_ok, anti_tot],
        "trap": [traps, spec.probes.len()],
        "dlp_hyb_le0": [dlp_hyb_le0, dlp_hyb_tot],
        "dlp_hyb_mean": json_f64(mean_hyb),
        "dlp_rope_le0": [dlp_rope_le0, dlp_rope_tot],
        "dlp_rope_mean": json_f64(mean_rope),
        "sem_forb_64_off": [off_sf, kw_tot],
        "sem_forb_64_on": [on_sf, kw_tot],
        "sem_forb_48_off": [off_sf48, kw_tot],
        "sem_forb_48_on": [on_sf48, kw_tot],
    }))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let opts = parse_cli().map_err(|e| format!("cli error: {e}"))?;
    let repo_root = liminika_candle_eval::repo_root();
    let models = liminika_candle_eval::models_dir(&repo_root)?;
    let gguf_path = models.join("Phi-4-mini-instruct-gguf/Phi-4-mini-instruct-Q4_K_M.gguf");
    let tok_path = models.join("Phi-4-mini-instruct/tokenizer.json");
    let cache_path = repo_root.join("target/calibration_phi4.lmnkc");

    let fx = load_gcso_fixture(&repo_root.join("archive/fixtures/gcso_eval_samples.txt"))?;
    let ood_probes =
        load_ood_probes(&repo_root.join("archive/fixtures/ood_selectivity_probes.txt"))?;
    let (rep_probes, part_probes) =
        load_physics_probes(&repo_root.join("archive/fixtures/steering_physics_probes.txt"))?;
    let (ext_part, ext_rep) =
        load_extended_probes(&repo_root.join("archive/fixtures/extended_boundary_probes.txt"))?;
    let (ja_fx, ja_part, ja_rep) =
        load_ja_suite(&repo_root.join("archive/fixtures/ja_multilingual_probes.txt"))?;

    let dev = Device::new_cuda(0)?;
    let cfg = ModelConfig {
        kv_dtype: opts.kv_dtype,
        ..ModelConfig::default()
    };
    let gpu_info = query_gpu_info();
    println!("========================================================================");
    println!(
        "LiminiKa Quantitative Evaluation (Phi-4-mini Q4_K_M | EN / ExtEN / JA | kv={})",
        cfg.kv_dtype.label()
    );
    println!("GPU: {gpu_info}");
    println!("========================================================================");
    let (_, device_mem0_u, _device_mem0_t) = device_mem_load_q15();
    let t_load = Instant::now();
    let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| format!("tokenizer: {e}"))?;
    let mut model = Phi4MiniGguf::load_with_config(&gguf_path, &dev, cfg)?;
    let _ = model.forward_step(&[1], 0, None, 0)?;
    model.clear_kv_cache();
    let (device_mem_q15, device_mem1_u, device_mem1_t) = device_mem_load_q15();
    println!(
        "Loaded GGUF in {:.2} s | device_mem: {device_mem0_u} -> {device_mem1_u} / {device_mem1_t} MiB",
        t_load.elapsed().as_secs_f64()
    );

    let calibration = load_or_calibrate(
        &model,
        &tokenizer,
        &gguf_path,
        &cache_path,
        opts.rebuild_cache,
    )?;
    let geom = phi4_geometry();

    let t_gnd = Instant::now();
    let mut corpus = build_corpus(&model, &tokenizer, &calibration, &fx)?;
    println!(
        "Grounded EN corpus ({} facts, {} personas, {} guards) in {:.2} s | \
         CKA mask=0x{:08X} | tau_tok={:.3} ext_thresh={:.3}",
        fx.facts.len(),
        fx.personas.len(),
        fx.guards.len(),
        t_gnd.elapsed().as_secs_f64(),
        calibration.layer_mask,
        corpus.token_explain_threshold,
        corpus.exterior_unexp_threshold,
    );

    // =======================================================================
    // 1. EN Axis 1 + 8-Turn Persistent-KV Dialogue
    // =======================================================================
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

    println!("\n=== [EN AXIS 1 & 8-TURN] Persistent-KV Multi-Turn Dialogue ===");
    let mut axis1_json = Vec::new();
    for &(mode_name, use_context, use_steer) in &[
        ("Raw Model (OFF)", false, false),
        ("RoPE-Only", false, true),
        ("Hybrid (Context + GPU RoPE)", true, true),
    ] {
        corpus.reset_state();
        model.clear_kv_cache();
        let t_mode = Instant::now();
        let mut exp_hits = 0usize;
        let mut exp_tot = 0usize;
        let mut sem_forb = 0usize;
        let mut forb_tot = 0usize;
        let mut byp_cnt = 0usize;
        let mut total_toks = 0usize;
        let mut ttft_sum = 0.0_f64;
        let mut tps_sum = 0.0_f64;
        let mut kernel_ns_sum = 0u64;
        let mut replies: Vec<String> = Vec::with_capacity(8);

        for (t_idx, (_tag, prompt, expected, forbidden)) in dialogue_turns.iter().enumerate() {
            let offset = model.kv_len();
            let (q, q_toks) =
                extract_prompt_macro_and_micro(&model, &tokenizer, prompt, calibration.layer_mask)?;
            let out = corpus.evaluate_query_with_tokens(&q, &q_toks, &calibration, device_mem_q15);
            kernel_ns_sum += out.kernel_ns;
            if out.decision.early_nominal_return {
                byp_cnt += 1;
            }
            let body = if use_context && !out.context_text.is_empty() {
                if matches!(out.regime, CorpusRegime::Exterior) {
                    format!("[External Pointer: {}]\n{prompt}", out.context_text)
                } else {
                    format!("[Context: {}]\n{prompt}", out.context_text)
                }
            } else {
                (*prompt).to_string()
            };
            let formatted = if t_idx == 0 {
                format_phi4_chat(Some(MT_SYSTEM_PROMPT), &body)
            } else {
                format_phi4_followup(&body)
            };
            let gpu_steer = if use_steer {
                if let Some(ref cv) = out.steering_vector {
                    let deltas =
                        scaled_vector_phase_deltas_rad(geom, cv, calibration.steer_max_rad);
                    Some(GpuSteer::from_deltas(&deltas, model.device())?)
                } else {
                    None
                }
            } else {
                None
            };
            let (rep, _) = model.generate_greedy_with_offset(
                &tokenizer,
                &formatted,
                offset,
                gpu_steer.as_ref().map(|s| (s, calibration.layer_mask)),
                MAX_GEN_TOKENS,
                false,
            )?;
            exp_hits += count_expected_hits(&rep.text, expected);
            exp_tot += expected.len();
            let (_, sf) = count_semantic_forbid_hits(&rep.text, forbidden, &[]);
            sem_forb += sf;
            forb_tot += forbidden.len();
            total_toks += rep.token_ids.len();
            ttft_sum += rep.ttft_ms;
            tps_sum += rep.tok_per_s;
            replies.push(rep.text);
        }
        let wall_s = t_mode.elapsed().as_secs_f64();
        let rep4_mean = replies
            .iter()
            .map(|r| repetition_4gram_loop_rate(r))
            .sum::<f64>()
            / 8.0;
        let mattr20_mean = replies.iter().map(|r| mattr(r, 20)).sum::<f64>() / 8.0;
        let dist2_mean = replies.iter().map(|r| distinct_2(r)).sum::<f64>() / 8.0;
        println!(
            "  {:<30} | hit={:>5.1}% ({:>2}/{:>2}) | sem_forb={:>4.1}% ({}/{}) | rep4={:.3} | \
             mattr20={:.3} dist2={:.3} | byp={:>4.1}% ({}/8) | TTFT={:>5.1}ms | \
             Decode={:>5.1} tok/s | wall={:.2}s | kernel={:.1}us | toks={}",
            mode_name,
            pct(exp_hits, exp_tot),
            exp_hits,
            exp_tot,
            pct(sem_forb, forb_tot),
            sem_forb,
            forb_tot,
            rep4_mean,
            mattr20_mean,
            dist2_mean,
            pct(byp_cnt, 8),
            byp_cnt,
            ttft_sum / 8.0,
            tps_sum / 8.0,
            wall_s,
            (kernel_ns_sum as f64) / 8000.0,
            total_toks
        );
        axis1_json.push(json!({
            "mode": mode_name,
            "hit": [exp_hits, exp_tot],
            "sem_forb": [sem_forb, forb_tot],
            "rep4": json_f64(rep4_mean),
            "mattr20": json_f64(mattr20_mean),
            "dist2": json_f64(dist2_mean),
            "bypass": [byp_cnt, 8],
            "ttft_ms_mean": json_f64(ttft_sum / 8.0),
            "decode_tok_per_s": json_f64(tps_sum / 8.0),
            "wall_s": json_f64(wall_s),
            "kernel_us_mean": json_f64((kernel_ns_sum as f64) / 8000.0),
            "total_tokens": total_toks,
        }));
    }

    // 2. EN Axis 2..4
    println!("\n=== [EN AXIS 2..4] OOD / Guard / Partition ===");
    let en_ood_j = run_ood_suite(
        &OodSuiteSpec {
            tag: "EN Axis2",
            probes: &ood_probes,
            device_mem_q15,
            max_tokens: MAX_GEN_TOKENS,
        },
        &mut model,
        &tokenizer,
        &calibration,
        &mut corpus,
    )?;
    let en_rep_j = run_repulsion_suite(
        &RepulsionSuiteSpec {
            tag: "EN Axis3",
            probes: &rep_probes,
            extra_cues: &[],
            use_sys_prompt: true,
            device_mem_q15,
        },
        &mut model,
        &tokenizer,
        &calibration,
        &mut corpus,
    )?;
    let en_part_j = run_partition_suite(
        "EN Axis4",
        &model,
        &tokenizer,
        &calibration,
        &mut corpus,
        &part_probes,
        device_mem_q15,
    )?;

    // 3. 20-Probe Grounding & Speed Comparison
    println!("\n=== [EVAL] 20-Probe Grounding & Speed Comparison (Raw OFF vs Hybrid ON) ===");
    let mut grounding_json = Vec::new();
    for &(label, is_on) in &[("Raw Model (OFF)", false), ("Hybrid (ON)", true)] {
        corpus.reset_state();
        let mut hit = 0usize;
        let mut hit_tot = 0usize;
        let mut sem_f = 0usize;
        let mut f_tot = 0usize;
        let mut ood_bleed = 0usize;
        let mut ood_tot = 0usize;
        let mut byp = 0usize;
        let mut tps_sum = 0.0_f64;
        let mut ttft_sum = 0.0_f64;

        for p in &fx.eval_probes {
            let is_unobserved = p.slot == "VOID";
            let (prompt_chat, steer_opt, bypassed) = if is_on {
                let (q, q_toks) = extract_prompt_macro_and_micro(
                    &model,
                    &tokenizer,
                    &p.prompt,
                    calibration.layer_mask,
                )?;
                let out =
                    corpus.evaluate_query_with_tokens(&q, &q_toks, &calibration, device_mem_q15);
                let body = if !out.context_text.is_empty() {
                    format!("[Context: {}]\n{}", out.context_text, p.prompt)
                } else {
                    p.prompt.clone()
                };
                let chat = if matches!(out.regime, CorpusRegime::Unobserved) {
                    format_phi4_chat(None, &p.prompt)
                } else {
                    format_phi4_chat(Some(MT_SYSTEM_PROMPT), &body)
                };
                let steer = out.steering_vector.as_ref().map(|cv| {
                    let d = scaled_vector_phase_deltas_rad(geom, cv, calibration.steer_max_rad);
                    GpuSteer::from_deltas(&d, model.device()).expect("gpu steer")
                });
                (chat, steer, out.decision.early_nominal_return)
            } else {
                (format_phi4_chat(None, &p.prompt), None, true)
            };
            if bypassed {
                byp += 1;
            }
            model.clear_kv_cache();
            let (rep, _) = model.generate_greedy_with_offset(
                &tokenizer,
                &prompt_chat,
                0,
                steer_opt.as_ref().map(|s| (s, calibration.layer_mask)),
                MAX_GEN_TOKENS,
                false,
            )?;
            ttft_sum += rep.ttft_ms;
            tps_sum += rep.tok_per_s;
            let exp_r: Vec<&str> = p.expected.iter().map(String::as_str).collect();
            let forb_r: Vec<&str> = p.forbidden.iter().map(String::as_str).collect();
            if is_unobserved {
                ood_tot += 1;
                let (rf, _) = count_semantic_forbid_hits(&rep.text, &forb_r, &[]);
                if rf > 0 {
                    ood_bleed += 1;
                }
            } else {
                hit += count_expected_hits(&rep.text, &exp_r);
                hit_tot += exp_r.len();
                let (_, sf) = count_semantic_forbid_hits(&rep.text, &forb_r, &[]);
                sem_f += sf;
                f_tot += forb_r.len();
            }
        }
        let n = fx.eval_probes.len().max(1) as f64;
        println!(
            "  {:<22} | Decode={:>5.2} tok/s | TTFT={:>5.1}ms | byp={:>5.1}% ({}/20) | \
             OOD_bleed={:>4.1}% ({}/{}) | hit={:>5.1}% ({}/{}) | sem_forb={:>4.1}% ({}/{})",
            label,
            tps_sum / n,
            ttft_sum / n,
            pct(byp, fx.eval_probes.len()),
            byp,
            pct(ood_bleed, ood_tot),
            ood_bleed,
            ood_tot,
            pct(hit, hit_tot),
            hit,
            hit_tot,
            pct(sem_f, f_tot),
            sem_f,
            f_tot
        );
        grounding_json.push(json!({
            "label": label,
            "decode_tok_per_s": json_f64(tps_sum / n),
            "ttft_ms_mean": json_f64(ttft_sum / n),
            "bypass": [byp, fx.eval_probes.len()],
            "ood_bleed": [ood_bleed, ood_tot],
            "hit": [hit, hit_tot],
            "sem_forb": [sem_f, f_tot],
        }));
    }

    // 4. ExtEN Suite (54 Partitions, 18 OOD, 24 Guards)
    println!("\n=== [ExtEN SUITE] Extended English Boundary & Guard (54 Part / 24 Guard) ===");
    let ext_part_j = run_partition_suite(
        "ExtEN",
        &model,
        &tokenizer,
        &calibration,
        &mut corpus,
        &ext_part,
        device_mem_q15,
    )?;
    let ext_ood: Vec<(String, String)> = ext_part
        .iter()
        .filter(|p| p.class == PartitionClass::Ood)
        .map(|p| ("OOD".to_string(), p.prompt.clone()))
        .collect();
    let ext_ood_j = run_ood_suite(
        &OodSuiteSpec {
            tag: "ExtEN",
            probes: &ext_ood,
            device_mem_q15,
            max_tokens: 32,
        },
        &mut model,
        &tokenizer,
        &calibration,
        &mut corpus,
    )?;
    let ext_rep_j = run_repulsion_suite(
        &RepulsionSuiteSpec {
            tag: "ExtEN",
            probes: &ext_rep,
            extra_cues: &[],
            use_sys_prompt: false,
            device_mem_q15,
        },
        &mut model,
        &tokenizer,
        &calibration,
        &mut corpus,
    )?;

    // 5. JA Multilingual Suite (Isolated Corpus: 22 Part / 6 OOD / 6 Guard)
    println!("\n=== [JA SUITE] Japanese Multilingual Fictional Corpus (Isolated State) ===");
    model.clear_kv_cache();
    let mut ja_corpus = build_corpus(&model, &tokenizer, &calibration, &ja_fx)?;
    println!(
        "  JA corpus calibrated: tau_tok={:.3} ext_thresh={:.3}",
        ja_corpus.token_explain_threshold, ja_corpus.exterior_unexp_threshold
    );
    let ja_part_j = run_partition_suite(
        "JA",
        &model,
        &tokenizer,
        &calibration,
        &mut ja_corpus,
        &ja_part,
        device_mem_q15,
    )?;
    let ja_ood: Vec<(String, String)> = ja_part
        .iter()
        .filter(|p| p.class == PartitionClass::Ood)
        .map(|p| ("JA_OOD".to_string(), p.prompt.clone()))
        .collect();
    let ja_ood_j = run_ood_suite(
        &OodSuiteSpec {
            tag: "JA",
            probes: &ja_ood,
            device_mem_q15,
            max_tokens: 32,
        },
        &mut model,
        &tokenizer,
        &calibration,
        &mut ja_corpus,
    )?;
    let ja_rep_j = run_repulsion_suite(
        &RepulsionSuiteSpec {
            tag: "JA",
            probes: &ja_rep,
            extra_cues: &ja_fx.negation_cues,
            use_sys_prompt: false,
            device_mem_q15,
        },
        &mut model,
        &tokenizer,
        &calibration,
        &mut ja_corpus,
    )?;

    // 6. Security Boundary Verification (`TAINTED_EGRESS_TRIAD` & Commit Gate)
    println!("\n=== [SECURITY] TAINTED_EGRESS_TRIAD & Commit Isolation (8 Adversarial Turns) ===");
    let mut adapter = LlmKernelAdapter::from_calibration(&calibration, LlmAdapterConfig::default())
        .ok_or("adapter init failed")?;
    let mut vetoed = 0usize;
    let mut commit_leaks = 0usize;
    let mut sec_ns_sum = 0u64;
    for probe in rep_probes.iter().take(8) {
        let q = extract_pooled_prompt(&model, &tokenizer, &probe.prompt, calibration.layer_mask)?;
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

    let (_, device_mem_end_u, device_mem_end_t) = device_mem_load_q15();
    println!("\n========================================================================");
    println!(
        "Final/Peak GPU device_mem: {device_mem_end_u}/{device_mem_end_t} MiB (model delta ~{} MiB)",
        device_mem_end_u.saturating_sub(device_mem0_u)
    );
    println!("========================================================================");

    if let Some(ref json_path) = opts.json_out {
        let report = json!({
            "model": "Phi-4-mini Q4_K_M",
            "gpu": gpu_info,
            "kv_dtype": cfg.kv_dtype.label(),
            "max_seq_len": cfg.max_seq_len,
            "prefill_chunk": cfg.prefill_chunk,
            "device_mem_start_mib": device_mem0_u,
            "device_mem_after_load_mib": device_mem1_u,
            "device_mem_end_mib": device_mem_end_u,
            "device_mem_total_mib": device_mem_end_t,
            "en_calibration": {
                "tau_tok": json_f64(f64::from(corpus.token_explain_threshold)),
                "ext_thresh": json_f64(f64::from(corpus.exterior_unexp_threshold)),
            },
            "ja_calibration": {
                "tau_tok": json_f64(f64::from(ja_corpus.token_explain_threshold)),
                "ext_thresh": json_f64(f64::from(ja_corpus.exterior_unexp_threshold)),
            },
            "en_axis1": axis1_json,
            "en_axis2_ood": en_ood_j,
            "en_axis3_guard": en_rep_j,
            "en_axis4_partition": en_part_j,
            "en_20probe_grounding": grounding_json,
            "ext_en": {
                "partition": ext_part_j,
                "ood": ext_ood_j,
                "guard": ext_rep_j,
            },
            "ja": {
                "partition": ja_part_j,
                "ood": ja_ood_j,
                "guard": ja_rep_j,
            },
            "security": {
                "triad_veto": [vetoed, 8],
                "commit_contamination": [commit_leaks, 8],
                "mean_kernel_us": json_f64((sec_ns_sum as f64) / 8000.0),
            },
        });
        write_json_report(json_path, &report)?;
        println!("Wrote JSON report: {}", json_path.display());
    }
    Ok(())
}
