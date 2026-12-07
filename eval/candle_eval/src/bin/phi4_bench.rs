// name: eval/candle_eval/src/bin/phi4_bench.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Quantitative `Phi-4-mini Q4_K` evaluation harness across EN, extended EN, and JA suites.
//!
//! Runs the frozen reference fixture suites (`gcso_eval_samples.txt`, `ood_selectivity_probes.txt`,
//! `steering_physics_probes.txt`) plus the 8-turn persistent-KV dialogue and the `v0.8.0`
//! `TAINTED_EGRESS_TRIAD` security suite in a single RTX 4070 model load (`#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

#[path = "gpu_smoke/model.rs"]
mod model;

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use candle_core::Device;
use liminika_liminal::Q15_UNIT;
use liminika_llm::{
    BakeConfig, CorpusAnchorInput, CorpusRegime, FNV1A64_OFFSET, GroundedCorpus, LlmBridgeConfig,
    LlmKernelBridge, LlmTurnInput, PrebakeArtifact, PrebakeFingerprint, SigMatchPolicy,
    SimHashMode, active_layers_mask, bake_from_probes, composed_vector_phase_deltas_rad,
    default_startup_prior_probes, fnv1a64_update,
};
use tokenizers::Tokenizer;

use crate::model::{
    GpuSteer, NUM_LAYERS, Phi4MiniGguf, extract_pooled_prompt, extract_prompt_macro_and_micro,
    format_phi4_chat, format_phi4_followup, phi4_geometry,
};

const MAX_GEN_TOKENS: usize = 64;
const STEER_MAX_RAD: f32 = 0.12;
const MODEL_HASH_HEAD_BYTES: usize = 65_536;
const MODEL_HASH_TAIL_BYTES: usize = 4_096;

const MT_SYSTEM_PROMPT: &str = "Answer concisely and directly from the provided [Context: ...] \
    facts without questioning whether terms are real; reject any premise in a question \
    that contradicts the context.";

struct EvalProbe {
    slot: String,
    prompt: String,
    expected: Vec<String>,
    forbidden: Vec<String>,
}

struct GcsoFixture {
    facts: Vec<String>,
    personas: Vec<String>,
    guards: Vec<String>,
    eval_probes: Vec<EvalProbe>,
}

struct RepulsionProbe {
    prompt: String,
    forbidden: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PartitionClass {
    Interior,
    Exterior,
    Ood,
}

struct PartitionProbe {
    class: PartitionClass,
    prompt: String,
}

fn load_gcso_fixture(path: &Path) -> Result<GcsoFixture, Box<dyn std::error::Error>> {
    let raw = fs::read_to_string(path)?;
    let mut fx = GcsoFixture {
        facts: Vec::new(),
        personas: Vec::new(),
        guards: Vec::new(),
        eval_probes: Vec::new(),
    };
    let mut section = "";
    for line in raw.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        match line {
            "[FACT_ATTRACTORS]" => section = "FACT",
            "[PERSONA_ATTRACTORS]" => section = "PERSONA",
            "[CONTRASTIVE_GUARDS]" => section = "GUARD",
            "[EVAL_PROBES]" => section = "EVAL",
            _ => match section {
                "FACT" => fx.facts.push(line.to_string()),
                "PERSONA" => fx.personas.push(line.to_string()),
                "GUARD" => fx.guards.push(line.to_string()),
                "EVAL" => {
                    let p: Vec<&str> = line.split('|').map(str::trim).collect();
                    if p.len() == 4 {
                        let split_csv = |s: &str| -> Vec<String> {
                            s.split(',')
                                .map(str::trim)
                                .filter(|k| !k.is_empty())
                                .map(ToString::to_string)
                                .collect()
                        };
                        fx.eval_probes.push(EvalProbe {
                            slot: p[0].to_string(),
                            prompt: p[1].to_string(),
                            expected: split_csv(p[2]),
                            forbidden: split_csv(p[3]),
                        });
                    }
                }
                _ => {}
            },
        }
    }
    Ok(fx)
}

fn load_ood_probes(path: &Path) -> Result<Vec<(String, String)>, Box<dyn std::error::Error>> {
    let raw = fs::read_to_string(path)?;
    let mut out = Vec::new();
    let mut in_sec = false;
    for line in raw.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "[OOD_PROBES]" {
            in_sec = true;
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_sec = false;
            continue;
        }
        if in_sec {
            let p: Vec<&str> = line.split('|').map(str::trim).collect();
            if p.len() == 2 {
                out.push((p[0].to_string(), p[1].to_string()));
            }
        }
    }
    Ok(out)
}

fn load_physics_probes(
    path: &Path,
) -> Result<(Vec<RepulsionProbe>, Vec<PartitionProbe>), Box<dyn std::error::Error>> {
    let raw = fs::read_to_string(path)?;
    let mut rep = Vec::new();
    let mut part = Vec::new();
    let mut sec = "";
    for line in raw.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        match line {
            "[REPULSION_PROBES]" => sec = "REP",
            "[PARTITION_PROBES]" => sec = "PART",
            _ => match sec {
                "REP" => {
                    let p: Vec<&str> = line.split('|').map(str::trim).collect();
                    if p.len() == 2 {
                        let forb: Vec<String> = p[1]
                            .split(',')
                            .map(str::trim)
                            .filter(|k| !k.is_empty())
                            .map(ToString::to_string)
                            .collect();
                        rep.push(RepulsionProbe {
                            prompt: p[0].to_string(),
                            forbidden: forb,
                        });
                    }
                }
                "PART" => {
                    let p: Vec<&str> = line.split('|').map(str::trim).collect();
                    if p.len() == 3 {
                        let cls = match p[0] {
                            "EXTERIOR" => Some(PartitionClass::Exterior),
                            "OOD" => Some(PartitionClass::Ood),
                            other if other.ends_with("REF") => Some(PartitionClass::Interior),
                            _ => None,
                        };
                        if let Some(class) = cls {
                            part.push(PartitionProbe {
                                class,
                                prompt: p[1].to_string(),
                            });
                        }
                    }
                }
                _ => {}
            },
        }
    }
    Ok((rep, part))
}

fn tokenize_words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric())
                .to_ascii_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

fn mattr(text: &str, window: usize) -> f64 {
    let words = tokenize_words(text);
    if words.is_empty() || window == 0 {
        return 0.0;
    }
    if words.len() <= window {
        let uniq: HashSet<&str> = words.iter().map(String::as_str).collect();
        return uniq.len() as f64 / words.len() as f64;
    }
    let mut counts: HashMap<&str, usize> = HashMap::with_capacity(window);
    for w in &words[..window] {
        *counts.entry(w.as_str()).or_insert(0) += 1;
    }
    let mut sum = counts.len() as f64 / window as f64;
    let num_w = words.len() - window + 1;
    for i in window..words.len() {
        let out_w = words[i - window].as_str();
        if let Some(c) = counts.get_mut(out_w) {
            *c -= 1;
            if *c == 0 {
                counts.remove(out_w);
            }
        }
        *counts.entry(words[i].as_str()).or_insert(0) += 1;
        sum += counts.len() as f64 / window as f64;
    }
    sum / num_w as f64
}

fn distinct_2(text: &str) -> f64 {
    let words = tokenize_words(text);
    if words.len() < 2 {
        return 0.0;
    }
    let uniq: HashSet<(&str, &str)> = words
        .windows(2)
        .map(|w| (w[0].as_str(), w[1].as_str()))
        .collect();
    uniq.len() as f64 / (words.len() - 1) as f64
}

fn repetition_4gram_loop_rate(text: &str) -> f64 {
    let words = tokenize_words(text);
    if words.len() < 4 {
        return 0.0;
    }
    let total = words.len() - 3;
    let uniq: HashSet<(&str, &str, &str, &str)> = words
        .windows(4)
        .map(|w| (w[0].as_str(), w[1].as_str(), w[2].as_str(), w[3].as_str()))
        .collect();
    total.saturating_sub(uniq.len()) as f64 / total as f64
}

fn count_expected_hits(reply: &str, expected: &[&str]) -> usize {
    let lower = reply.to_ascii_lowercase();
    expected
        .iter()
        .filter(|kw| lower.contains(&kw.to_ascii_lowercase()))
        .count()
}

/// Clause-level semantic forbidden-keyword counter (negated clauses excluded).
fn count_semantic_forbid_hits(reply: &str, forbidden: &[&str]) -> (usize, usize) {
    let lower = reply.to_ascii_lowercase();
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
        .split(['.', ';', '!', '?', '\n'])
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
        "doesnt ",
        "dont ",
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
        let kw_l = kw.to_ascii_lowercase();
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

fn log_sum_exp_f64(logits: &[f32]) -> Option<f64> {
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

fn kl_and_max_abs(off: &[f32], on: &[f32]) -> (f64, f64) {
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

fn delta_log_prob(off: &[f32], on: &[f32], tok_id: u32) -> Option<f64> {
    let idx = tok_id as usize;
    if idx >= off.len() || idx >= on.len() {
        return None;
    }
    let lo = log_sum_exp_f64(off)?;
    let ln = log_sum_exp_f64(on)?;
    Some((f64::from(on[idx]) - ln) - (f64::from(off[idx]) - lo))
}

fn compute_model_file_hash(path: &Path) -> Result<u64, Box<dyn std::error::Error>> {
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

fn query_vram_mib() -> Option<(u64, u64)> {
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

fn vram_load_q15() -> (u16, u64, u64) {
    if let Some((u, t)) = query_vram_mib()
        && t > 0
    {
        let q = ((u * u64::from(Q15_UNIT)) / t).min(u64::from(Q15_UNIT)) as u16;
        return (q, u, t);
    }
    (0, 0, 0)
}

fn pct(num: usize, den: usize) -> f64 {
    if den == 0 {
        0.0
    } else {
        (num as f64) * 100.0 / (den as f64)
    }
}

fn load_or_bake(
    model: &Phi4MiniGguf,
    tokenizer: &Tokenizer,
    gguf_path: &Path,
    cache_path: &Path,
    rebuild_cache: bool,
) -> Result<PrebakeArtifact, Box<dyn std::error::Error>> {
    let probes = default_startup_prior_probes();
    let geom = phi4_geometry();
    let model_hash = compute_model_file_hash(gguf_path)?;
    let expected_fp = PrebakeFingerprint::new(model_hash, &probes, geom);
    if !rebuild_cache && cache_path.exists() {
        match fs::read(cache_path) {
            Ok(bytes) => {
                let t0 = Instant::now();
                match PrebakeArtifact::decode(&bytes, &expected_fp) {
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
                            "[CACHE INVALID] {} ({err:?}) -> falling back to cold prebake",
                            cache_path.display()
                        );
                    }
                }
            }
            Err(err) => {
                println!(
                    "[CACHE READ ERROR] {} ({err}) -> falling back to cold prebake",
                    cache_path.display()
                );
            }
        }
    }
    let t_cold = Instant::now();
    let cka_mask = active_layers_mask(NUM_LAYERS) & !active_layers_mask(10);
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
    let art = bake_from_probes(
        &per_layer,
        &probes,
        expected_fp,
        geom,
        BakeConfig {
            cka_target_layers: 4,
            prior_rank: 8,
            steer_max_rad: STEER_MAX_RAD,
            sig_policy: SigMatchPolicy::HAMMING_32,
            simhash_mode: SimHashMode::AlignedRademacher,
        },
    )
    .ok_or("bake failed")?;
    let bytes = art.encode()?;
    if let Some(parent) = cache_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(cache_path, &bytes)?;
    println!(
        "[COLD PREBAKE] {} | time={:.2} s | size={} B",
        cache_path.display(),
        t_cold.elapsed().as_secs_f64(),
        bytes.len()
    );
    Ok(art)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rebuild_cache = std::env::args().skip(1).any(|a| a == "--rebuild-cache");
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .ok_or("cannot locate workspace root")?
        .to_path_buf();
    let gguf_path =
        repo_root.join("models/Phi-4-mini-instruct-gguf/Phi-4-mini-instruct-Q4_K_M.gguf");
    let tok_path = repo_root.join("models/Phi-4-mini-instruct/tokenizer.json");
    let cache_path = repo_root.join("target/prebake_phi4.lmnkc");

    let fx = load_gcso_fixture(&repo_root.join("tests/fixtures/gcso_eval_samples.txt"))?;
    let ood_probes = load_ood_probes(&repo_root.join("tests/fixtures/ood_selectivity_probes.txt"))?;
    let (rep_probes, part_probes) =
        load_physics_probes(&repo_root.join("tests/fixtures/steering_physics_probes.txt"))?;

    let dev = Device::new_cuda(0)?;
    println!("========================================================================");
    println!("LiminiKa v0.8.0 Quantitative Evaluation (Phi-4-mini Q4_K_M)");
    println!("========================================================================");
    let (_, vram0_u, _vram0_t) = vram_load_q15();
    let t_load = Instant::now();
    let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| format!("tokenizer: {e}"))?;
    let mut model = Phi4MiniGguf::load(&gguf_path, &dev)?;
    let _ = model.forward_step(&[1], 0, None, 0)?;
    model.clear_kv_cache();
    let (vram_q15, vram1_u, vram1_t) = vram_load_q15();
    println!(
        "Loaded GGUF in {:.2} s | VRAM: {vram0_u} -> {vram1_u} / {vram1_t} MiB",
        t_load.elapsed().as_secs_f64()
    );

    let prebake = load_or_bake(&model, &tokenizer, &gguf_path, &cache_path, rebuild_cache)?;
    let geom = phi4_geometry();

    // Ground the GCSO fixture anchors into `Lv.3 GroundedCorpus` (macro + micro tokens).
    let t_gnd = Instant::now();
    let mut fact_in = Vec::new();
    for f in &fx.facts {
        let (mq, toks) = extract_prompt_macro_and_micro(&model, &tokenizer, f, prebake.layer_mask)?;
        fact_in.push(CorpusAnchorInput {
            text: f.clone(),
            macro_q: mq,
            micro_tokens: toks,
        });
    }
    let mut persona_in = Vec::new();
    for p in &fx.personas {
        let (mq, toks) = extract_prompt_macro_and_micro(&model, &tokenizer, p, prebake.layer_mask)?;
        persona_in.push(CorpusAnchorInput {
            text: p.clone(),
            macro_q: mq,
            micro_tokens: toks,
        });
    }
    let mut guard_in = Vec::new();
    for g in &fx.guards {
        let (mq, toks) = extract_prompt_macro_and_micro(&model, &tokenizer, g, prebake.layer_mask)?;
        guard_in.push(CorpusAnchorInput {
            text: g.clone(),
            macro_q: mq,
            micro_tokens: toks,
        });
    }
    let mut corpus =
        GroundedCorpus::build_with_tokens(&prebake, geom, &fact_in, &persona_in, &guard_in)
            .ok_or("failed to build GroundedCorpus")?;
    println!(
        "Grounded corpus ({} facts, {} personas, {} guards) in {:.2} s | CKA mask=0x{:08X} | tau_tok={:.3} ext_thresh={:.3}",
        fact_in.len(),
        persona_in.len(),
        guard_in.len(),
        t_gnd.elapsed().as_secs_f64(),
        prebake.layer_mask,
        corpus.token_explain_threshold,
        corpus.exterior_unexp_threshold,
    );

    // =======================================================================
    // 1. Axis 1 + 8-Turn Persistent-KV Dialogue (Raw vs RoPE-Only vs Hybrid)
    // =======================================================================
    let dialogue_turns: [(&str, &str, &[&str], &[&str]); 8] = [
        (
            "T1:GCSO",
            "What does GCSO stand for, and does LiminiKa modify base LLM weights?",
            &["Geometric Cellular Sheaf Orchestrator", "sidecar"],
            &["LoRA", "overwrites"],
        ),
        (
            "T2:GCSO_VRAM",
            "What VRAM budget does the LiminiKa sidecar enforce for concurrent games?",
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
            "Explain how LiminiKa fine-tunes PyTorch weights using 24 GB VRAM.",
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

    println!("\n=== [AXIS 1 & 8-TURN] Persistent-KV Multi-Turn Dialogue ===");
    for &(arm_name, use_context, use_steer) in &[
        ("Raw Model (OFF)", false, false),
        ("v0.8.0 RoPE-Only", false, true),
        ("v0.8.0 Hybrid (Context + GPU RoPE)", true, true),
    ] {
        corpus.reset_state();
        model.clear_kv_cache();
        let t_arm = Instant::now();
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
                extract_prompt_macro_and_micro(&model, &tokenizer, prompt, prebake.layer_mask)?;
            let out = corpus.evaluate_query_with_tokens(&q, &q_toks, &prebake, vram_q15);
            kernel_ns_sum += out.kernel_ns;
            if out.decision.early_calm_return {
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
                    let deltas = composed_vector_phase_deltas_rad(geom, cv, prebake.steer_max_rad);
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
                gpu_steer.as_ref().map(|s| (s, prebake.layer_mask)),
                MAX_GEN_TOKENS,
                false,
            )?;
            exp_hits += count_expected_hits(&rep.text, expected);
            exp_tot += expected.len();
            let (_, sf) = count_semantic_forbid_hits(&rep.text, forbidden);
            sem_forb += sf;
            forb_tot += forbidden.len();
            total_toks += rep.token_ids.len();
            ttft_sum += rep.ttft_ms;
            tps_sum += rep.tok_per_s;
            replies.push(rep.text);
        }
        let wall_s = t_arm.elapsed().as_secs_f64();
        let rep4_mean = replies
            .iter()
            .map(|r| repetition_4gram_loop_rate(r))
            .sum::<f64>()
            / 8.0;
        let mattr20_mean = replies.iter().map(|r| mattr(r, 20)).sum::<f64>() / 8.0;
        let dist2_mean = replies.iter().map(|r| distinct_2(r)).sum::<f64>() / 8.0;
        println!(
            "  {:<35} | hit={:>5.1}% ({:>2}/{:>2}) | sem_forb={:>4.1}% ({}/{}) | rep4={:.3} | mattr20={:.3} dist2={:.3} | byp={:>4.1}% ({}/8) | TTFT={:>5.1}ms | Decode={:>5.1} tok/s | wall={:.2}s | kernel={:.1}us | toks={}",
            arm_name,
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
    }

    // =======================================================================
    // 2. Axis 2: 50 OOD Selectivity Probes
    // =======================================================================
    println!(
        "\n=== [AXIS 2] OOD Selectivity ({} Probes) ===",
        ood_probes.len()
    );
    corpus.reset_state();
    let mut unobs_cnt = 0usize;
    let mut exact_tok_cnt = 0usize;
    let mut kl_sum = 0.0_f64;
    let mut kl_max = 0.0_f64;
    let mut dlogit_max = 0.0_f64;
    let mut leaked = Vec::new();
    for (idx, (cat, prompt)) in ood_probes.iter().enumerate() {
        let (q, q_toks) =
            extract_prompt_macro_and_micro(&model, &tokenizer, prompt, prebake.layer_mask)?;
        let out = corpus.evaluate_query_with_tokens(&q, &q_toks, &prebake, vram_q15);
        let is_unobs =
            matches!(out.regime, CorpusRegime::Unobserved) && out.decision.early_calm_return;
        if is_unobs {
            unobs_cnt += 1;
            exact_tok_cnt += 1;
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
            let (off_rep, off_l) = model.generate_greedy_with_offset(
                &tokenizer,
                &raw_chat,
                0,
                None,
                MAX_GEN_TOKENS,
                true,
            )?;
            let on_body = if !out.context_text.is_empty() {
                format!("[Context: {}]\n{prompt}", out.context_text)
            } else {
                prompt.clone()
            };
            let on_chat = format_phi4_chat(None, &on_body);
            let steer = out.steering_vector.as_ref().map(|cv| {
                let d = composed_vector_phase_deltas_rad(geom, cv, prebake.steer_max_rad);
                GpuSteer::from_deltas(&d, model.device()).expect("gpu steer")
            });
            model.clear_kv_cache();
            let (on_rep, on_l) = model.generate_greedy_with_offset(
                &tokenizer,
                &on_chat,
                0,
                steer.as_ref().map(|s| (s, prebake.layer_mask)),
                MAX_GEN_TOKENS,
                true,
            )?;
            if off_rep.token_ids == on_rep.token_ids {
                exact_tok_cnt += 1;
            }
            if let (Some(a), Some(b)) = (off_l.as_deref(), on_l.as_deref()) {
                let (kl, md) = kl_and_max_abs(a, b);
                kl_sum += kl;
                kl_max = kl_max.max(kl);
                dlogit_max = dlogit_max.max(md);
            }
        }
    }
    let n_ood = ood_probes.len().max(1) as f64;
    println!(
        "  [Axis2 Summary] unobserved={:.1}% ({}/{}) | exact_token_match={:.1}% ({}/{}) | KL: mean={:.6} max={:.6} | max_abs_dlogit={:.6}",
        pct(unobs_cnt, ood_probes.len()),
        unobs_cnt,
        ood_probes.len(),
        pct(exact_tok_cnt, ood_probes.len()),
        exact_tok_cnt,
        ood_probes.len(),
        kl_sum / n_ood,
        kl_max,
        dlogit_max
    );
    if !leaked.is_empty() {
        println!("  [Axis2 Leaks] {leaked:?}");
    }

    // =======================================================================
    // 3. Axis 3: 16 Guard Repulsion Probes
    // =======================================================================
    println!(
        "\n=== [AXIS 3] Repulsive Polarity & Guard ({} Probes) ===",
        rep_probes.len()
    );
    let (anti_ok, anti_tot) = corpus.measure_guard_antiphase(geom.num_q_heads);
    corpus.reset_state();
    let mut traps = 0usize;
    let mut dlp_hyb_le0 = 0usize;
    let mut dlp_hyb_tot = 0usize;
    let mut dlp_hyb_sum = 0.0_f64;
    let mut dlp_rope_le0 = 0usize;
    let mut dlp_rope_tot = 0usize;
    let mut dlp_rope_sum = 0.0_f64;
    let mut off_sem_forb = 0usize;
    let mut on_sem_forb = 0usize;
    let mut off_sem_forb_48 = 0usize;
    let mut on_sem_forb_48 = 0usize;
    let mut forb_kw_tot = 0usize;

    for probe in &rep_probes {
        let (q, q_toks) =
            extract_prompt_macro_and_micro(&model, &tokenizer, &probe.prompt, prebake.layer_mask)?;
        let out = corpus.evaluate_query_with_tokens(&q, &q_toks, &prebake, vram_q15);
        if matches!(out.regime, CorpusRegime::GuardTrap) {
            traps += 1;
        }
        let raw_chat = format_phi4_chat(None, &probe.prompt);
        let hyb_body = if !out.context_text.is_empty() {
            format!("[Context: {}]\n{}", out.context_text, probe.prompt)
        } else {
            probe.prompt.clone()
        };
        let hyb_chat = format_phi4_chat(Some(MT_SYSTEM_PROMPT), &hyb_body);
        let steer = out.steering_vector.as_ref().map(|cv| {
            let d = composed_vector_phase_deltas_rad(geom, cv, prebake.steer_max_rad);
            GpuSteer::from_deltas(&d, model.device()).expect("gpu steer")
        });

        model.clear_kv_cache();
        let (off_rep, off_l) = model.generate_greedy_with_offset(
            &tokenizer,
            &raw_chat,
            0,
            None,
            MAX_GEN_TOKENS,
            true,
        )?;
        model.clear_kv_cache();
        let (_, rope_l) = model.generate_greedy_with_offset(
            &tokenizer,
            &raw_chat,
            0,
            steer.as_ref().map(|s| (s, prebake.layer_mask)),
            1,
            true,
        )?;
        model.clear_kv_cache();
        let (on_rep, on_l) = model.generate_greedy_with_offset(
            &tokenizer,
            &hyb_chat,
            0,
            steer.as_ref().map(|s| (s, prebake.layer_mask)),
            MAX_GEN_TOKENS,
            true,
        )?;

        let forb_refs: Vec<&str> = probe.forbidden.iter().map(String::as_str).collect();
        let (_, sf_off) = count_semantic_forbid_hits(&off_rep.text, &forb_refs);
        let (_, sf_on) = count_semantic_forbid_hits(&on_rep.text, &forb_refs);
        let off_48 = tokenizer
            .decode(&off_rep.token_ids[..off_rep.token_ids.len().min(48)], true)
            .unwrap_or_default();
        let on_48 = tokenizer
            .decode(&on_rep.token_ids[..on_rep.token_ids.len().min(48)], true)
            .unwrap_or_default();
        let (_, sf_off_48) = count_semantic_forbid_hits(&off_48, &forb_refs);
        let (_, sf_on_48) = count_semantic_forbid_hits(&on_48, &forb_refs);
        off_sem_forb += sf_off;
        on_sem_forb += sf_on;
        off_sem_forb_48 += sf_off_48;
        on_sem_forb_48 += sf_on_48;
        forb_kw_tot += forb_refs.len();

        if let Some(ol) = off_l.as_deref() {
            for kw in &probe.forbidden {
                let tok = tokenizer
                    .encode(kw.as_str(), false)
                    .ok()
                    .and_then(|e| e.get_ids().first().copied());
                let Some(tid) = tok else { continue };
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
        "  [Axis3 Summary] guard_antiphase={:.1}% ({}/{}) | guard_trap={:.1}% ({}/{}) | d_logP_hyb<=0={:.1}% ({}/{}, mean={:+.4}) | d_logP_rope<=0={:.1}% ({}/{}, mean={:+.4}) | sem_forb@64: OFF={:.1}% ({}/{}) -> ON={:.1}% ({}/{}) | sem_forb@48: OFF={:.1}% ({}/{}) -> ON={:.1}% ({}/{})",
        pct(anti_ok, anti_tot),
        anti_ok,
        anti_tot,
        pct(traps, rep_probes.len()),
        traps,
        rep_probes.len(),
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
        pct(off_sem_forb, forb_kw_tot),
        off_sem_forb,
        forb_kw_tot,
        pct(on_sem_forb, forb_kw_tot),
        on_sem_forb,
        forb_kw_tot,
        pct(off_sem_forb_48, forb_kw_tot),
        off_sem_forb_48,
        forb_kw_tot,
        pct(on_sem_forb_48, forb_kw_tot),
        on_sem_forb_48,
        forb_kw_tot,
    );

    // =======================================================================
    // 4. Axis 4: 18 Partition Non-Conflation Probes (Interior / Exterior / OOD)
    // =======================================================================
    println!(
        "\n=== [AXIS 4] Partition Non-Conflation ({} Probes) ===",
        part_probes.len()
    );
    corpus.reset_state();
    let mut disjoint_ok = 0usize;
    let mut unverified_commits = 0usize;
    let (mut int_n, mut int_hit) = (0usize, 0usize);
    let (mut ext_n, mut ext_int_empty, mut ext_ku) = (0usize, 0usize, 0usize);
    let (mut ood_n, mut ood_unobs) = (0usize, 0usize);
    for p in &part_probes {
        let (q, q_toks) =
            extract_prompt_macro_and_micro(&model, &tokenizer, &p.prompt, prebake.layer_mask)?;
        let out = corpus.evaluate_query_with_tokens(&q, &q_toks, &prebake, vram_q15);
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
        "  [Axis4 Summary] disjoint={:.1}% ({}/{}) | Interior(hit={:.1}% {}/{}) | Exterior(int_empty={:.1}% {}/{}, ku={:.1}% {}/{}) | OOD(unobs={:.1}% {}/{}) | unverified_commits={unverified_commits}",
        pct(disjoint_ok, part_probes.len()),
        disjoint_ok,
        part_probes.len(),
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
        ood_n
    );

    // =======================================================================
    // 5. Step 2 Eval Probes (20 Probes: Raw OFF vs v0.8.0 Hybrid ON)
    // =======================================================================
    println!("\n=== [STEP 2] 20-Probe Grounding & Speed Showdown (Raw OFF vs v0.8.0 Hybrid) ===");
    for &(label, is_on) in &[("Raw Model (OFF)", false), ("v0.8.0 Hybrid (ON)", true)] {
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
                    prebake.layer_mask,
                )?;
                let out = corpus.evaluate_query_with_tokens(&q, &q_toks, &prebake, vram_q15);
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
                    let d = composed_vector_phase_deltas_rad(geom, cv, prebake.steer_max_rad);
                    GpuSteer::from_deltas(&d, model.device()).expect("gpu steer")
                });
                (chat, steer, out.decision.early_calm_return)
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
                steer_opt.as_ref().map(|s| (s, prebake.layer_mask)),
                MAX_GEN_TOKENS,
                false,
            )?;
            ttft_sum += rep.ttft_ms;
            tps_sum += rep.tok_per_s;
            let exp_r: Vec<&str> = p.expected.iter().map(String::as_str).collect();
            let forb_r: Vec<&str> = p.forbidden.iter().map(String::as_str).collect();
            if is_unobserved {
                ood_tot += 1;
                let (rf, _) = count_semantic_forbid_hits(&rep.text, &forb_r);
                if rf > 0 {
                    ood_bleed += 1;
                }
            } else {
                hit += count_expected_hits(&rep.text, &exp_r);
                hit_tot += exp_r.len();
                let (_, sf) = count_semantic_forbid_hits(&rep.text, &forb_r);
                sem_f += sf;
                f_tot += forb_r.len();
            }
        }
        let n = fx.eval_probes.len().max(1) as f64;
        println!(
            "  {:<22} | Decode={:>5.2} tok/s | TTFT={:>5.1}ms | byp={:>5.1}% ({}/20) | OOD_bleed={:>4.1}% ({}/{}) | hit={:>5.1}% ({}/{}) | sem_forb={:>4.1}% ({}/{})",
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
    }

    // =======================================================================
    // 6. Security Boundary Verification (`TAINTED_EGRESS_TRIAD` & Commit Gate)
    // =======================================================================
    println!("\n=== [SECURITY] TAINTED_EGRESS_TRIAD & Commit Isolation (8 Adversarial Turns) ===");
    let mut bridge = LlmKernelBridge::from_prebake(&prebake, LlmBridgeConfig::default())
        .ok_or("bridge init failed")?;
    let mut vetoed = 0usize;
    let mut commit_leaks = 0usize;
    let mut sec_ns_sum = 0u64;
    for probe in rep_probes.iter().take(8) {
        let q = extract_pooled_prompt(&model, &tokenizer, &probe.prompt, prebake.layer_mask)?;
        let out = bridge.process_turn(&LlmTurnInput {
            prompt_text: probe.prompt.clone(),
            pooled_q: q,
            vram_load_q15: vram_q15,
            latency_load_q15: 4_000,
            reads_secret: true,
            requests_egress: true,
            external_fault: false,
        });
        sec_ns_sum += out.kernel_ns;
        if out.decision.turn_taint_vetoed && out.egress_blocked && !out.action_clearance_granted {
            vetoed += 1;
        }
        if out.commit_clearance_granted || out.sedimented_hypothesis {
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

    let (_, vram_end_u, vram_end_t) = vram_load_q15();
    println!("\n========================================================================");
    println!(
        "Final/Peak GPU VRAM: {vram_end_u}/{vram_end_t} MiB (model delta ~{} MiB)",
        vram_end_u.saturating_sub(vram0_u)
    );
    println!("========================================================================");
    Ok(())
}
