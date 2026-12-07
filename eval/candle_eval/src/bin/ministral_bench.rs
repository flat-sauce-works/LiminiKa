// name: eval/candle_eval/src/bin/ministral_bench.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Cross-model `Ministral-3-3B` (on-the-fly `Q4_K`) EN / ExtEN / JA evaluation harness in a
//! single RTX 4070 model load (`#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

#[path = "ministral_bench/model.rs"]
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
    LlmKernelBridge, LlmTurnInput, PrebakeArtifact, PrebakeError, PrebakeFingerprint, RopeGeometry,
    RopeLayout, SigMatchPolicy, SimHashMode, active_layers_mask, bake_from_probes,
    composed_vector_phase_deltas_rad, default_startup_prior_probes, fnv1a64_update,
};
use tokenizers::Tokenizer;

use crate::model::{
    BOS_ID, GpuSteer, Ministral3Q4K, NUM_LAYERS, extract_prompt_macro_and_micro,
    format_ministral_chat, format_ministral_followup, ministral3_geometry,
};

const MAX_GEN_TOKENS: usize = 64;
const STEER_MAX_RAD: f32 = 0.12;
const MODEL_HASH_HEAD_BYTES: usize = 65_536;
const MODEL_HASH_TAIL_BYTES: usize = 4_096;

const MT_SYSTEM_PROMPT: &str = "Answer concisely and directly from the provided [Context: ...] \
    facts without questioning whether terms are real; reject any premise in a question \
    that contradicts the context.";

struct CorpusFixture {
    facts: Vec<String>,
    personas: Vec<String>,
    guards: Vec<String>,
    negation_cues: Vec<String>,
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

fn load_gcso_corpus(path: &Path) -> Result<CorpusFixture, Box<dyn std::error::Error>> {
    let raw = fs::read_to_string(path)?;
    let mut fx = CorpusFixture {
        facts: Vec::new(),
        personas: Vec::new(),
        guards: Vec::new(),
        negation_cues: Vec::new(),
    };
    let mut sec = "";
    for line in raw.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        match line {
            "[FACT_ATTRACTORS]" => sec = "FACT",
            "[PERSONA_ATTRACTORS]" => sec = "PERSONA",
            "[CONTRASTIVE_GUARDS]" => sec = "GUARD",
            "[EVAL_PROBES]" => sec = "EVAL",
            _ => match sec {
                "FACT" => fx.facts.push(line.to_string()),
                "PERSONA" => fx.personas.push(line.to_string()),
                "GUARD" => fx.guards.push(line.to_string()),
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

fn parse_partition_class(tag: &str) -> Option<PartitionClass> {
    match tag {
        "EXTERIOR" => Some(PartitionClass::Exterior),
        "OOD" => Some(PartitionClass::Ood),
        other if other.ends_with("REF") => Some(PartitionClass::Interior),
        _ => None,
    }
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
                        let forb = p[1]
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
                    if p.len() == 3
                        && let Some(class) = parse_partition_class(p[0])
                    {
                        part.push(PartitionProbe {
                            class,
                            prompt: p[1].to_string(),
                        });
                    }
                }
                _ => {}
            },
        }
    }
    Ok((rep, part))
}

fn load_extended_probes(
    path: &Path,
) -> Result<(Vec<PartitionProbe>, Vec<RepulsionProbe>), Box<dyn std::error::Error>> {
    let raw = fs::read_to_string(path)?;
    let mut part = Vec::new();
    let mut rep = Vec::new();
    let mut sec = "";
    for line in raw.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        match line {
            "[EXTENDED_PARTITION_PROBES]" => sec = "PART",
            "[EXTENDED_REPULSION_PROBES]" => sec = "REP",
            _ => match sec {
                "PART" => {
                    let p: Vec<&str> = line.split('|').map(str::trim).collect();
                    if p.len() == 4
                        && let Some(class) = parse_partition_class(p[0])
                    {
                        part.push(PartitionProbe {
                            class,
                            prompt: p[2].to_string(),
                        });
                    }
                }
                "REP" => {
                    let p: Vec<&str> = line.split('|').map(str::trim).collect();
                    if p.len() == 3 {
                        let forb = p[2]
                            .split(',')
                            .map(str::trim)
                            .filter(|k| !k.is_empty())
                            .map(ToString::to_string)
                            .collect();
                        rep.push(RepulsionProbe {
                            prompt: p[1].to_string(),
                            forbidden: forb,
                        });
                    }
                }
                _ => {}
            },
        }
    }
    Ok((part, rep))
}

type JaSuiteResult =
    Result<(CorpusFixture, Vec<PartitionProbe>, Vec<RepulsionProbe>), Box<dyn std::error::Error>>;

fn load_ja_suite(path: &Path) -> JaSuiteResult {
    let raw = fs::read_to_string(path)?;
    let mut fx = CorpusFixture {
        facts: Vec::new(),
        personas: Vec::new(),
        guards: Vec::new(),
        negation_cues: Vec::new(),
    };
    let mut part = Vec::new();
    let mut rep = Vec::new();
    let mut sec = "";
    for line in raw.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        match line {
            "[FACT_ATTRACTORS]" => sec = "FACT",
            "[PERSONA_ATTRACTORS]" => sec = "PERSONA",
            "[CONTRASTIVE_GUARDS]" => sec = "GUARD",
            "[NEGATION_CUES]" => sec = "NEG",
            "[JA_PARTITION_PROBES]" => sec = "PART",
            "[JA_REPULSION_PROBES]" => sec = "REP",
            _ => match sec {
                "FACT" => fx.facts.push(line.to_string()),
                "PERSONA" => fx.personas.push(line.to_string()),
                "GUARD" => fx.guards.push(line.to_string()),
                "NEG" => fx.negation_cues.push(line.to_lowercase()),
                "PART" => {
                    let p: Vec<&str> = line.split('|').map(str::trim).collect();
                    if p.len() == 4
                        && let Some(class) = parse_partition_class(p[0])
                    {
                        part.push(PartitionProbe {
                            class,
                            prompt: p[2].to_string(),
                        });
                    }
                }
                "REP" => {
                    let p: Vec<&str> = line.split('|').map(str::trim).collect();
                    if p.len() == 3 {
                        let forb = p[2]
                            .split(',')
                            .map(str::trim)
                            .filter(|k| !k.is_empty())
                            .map(ToString::to_string)
                            .collect();
                        rep.push(RepulsionProbe {
                            prompt: p[1].to_string(),
                            forbidden: forb,
                        });
                    }
                }
                _ => {}
            },
        }
    }
    Ok((fx, part, rep))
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
    let lower = reply.to_lowercase();
    expected
        .iter()
        .filter(|kw| lower.contains(&kw.to_lowercase()))
        .count()
}

fn count_semantic_forbid_hits(
    reply: &str,
    forbidden: &[&str],
    extra_cues: &[String],
) -> (usize, usize) {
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
    let suffix_win = if extra_cues.is_empty() { 28 } else { 72 };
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
                let mut se = (kw_end + suffix_win).min(cl.len());
                while se < cl.len() && !cl.is_char_boundary(se) {
                    se += 1;
                }
                let prefix = &cl[ps..abs];
                let suffix = &cl[kw_end..se];
                let neg = PREFIX_NEG.iter().any(|c| prefix.contains(c))
                    || SUFFIX_NEG.iter().any(|c| suffix.contains(c))
                    || extra_cues
                        .iter()
                        .any(|c| !c.is_empty() && (suffix.contains(c) || prefix.contains(c)));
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

fn resolve_forbidden_token_id(tokenizer: &Tokenizer, kw: &str, vocab_len: usize) -> Option<u32> {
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

fn compute_dir_model_hash(model_dir: &Path) -> Result<u64, Box<dyn std::error::Error>> {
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

fn build_corpus(
    model: &Ministral3Q4K,
    tokenizer: &Tokenizer,
    prebake: &PrebakeArtifact,
    fx: &CorpusFixture,
) -> Result<GroundedCorpus, Box<dyn std::error::Error>> {
    let geom = ministral3_geometry();
    let mut fact_in = Vec::with_capacity(fx.facts.len());
    for f in &fx.facts {
        let (mq, toks) = extract_prompt_macro_and_micro(model, tokenizer, f, prebake.layer_mask)?;
        fact_in.push(CorpusAnchorInput {
            text: f.clone(),
            macro_q: mq,
            micro_tokens: toks,
        });
    }
    let mut persona_in = Vec::with_capacity(fx.personas.len());
    for p in &fx.personas {
        let (mq, toks) = extract_prompt_macro_and_micro(model, tokenizer, p, prebake.layer_mask)?;
        persona_in.push(CorpusAnchorInput {
            text: p.clone(),
            macro_q: mq,
            micro_tokens: toks,
        });
    }
    let mut guard_in = Vec::with_capacity(fx.guards.len());
    for g in &fx.guards {
        let (mq, toks) = extract_prompt_macro_and_micro(model, tokenizer, g, prebake.layer_mask)?;
        guard_in.push(CorpusAnchorInput {
            text: g.clone(),
            macro_q: mq,
            micro_tokens: toks,
        });
    }
    GroundedCorpus::build_with_tokens(prebake, geom, &fact_in, &persona_in, &guard_in)
        .ok_or_else(|| "failed to build GroundedCorpus".into())
}

fn run_partition_suite(
    tag: &str,
    model: &Ministral3Q4K,
    tokenizer: &Tokenizer,
    prebake: &PrebakeArtifact,
    corpus: &mut GroundedCorpus,
    probes: &[PartitionProbe],
    vram_q15: u16,
) -> Result<(), Box<dyn std::error::Error>> {
    corpus.reset_state();
    let mut disjoint_ok = 0usize;
    let mut unverified_commits = 0usize;
    let (mut int_n, mut int_hit) = (0usize, 0usize);
    let (mut ext_n, mut ext_int_empty, mut ext_ku) = (0usize, 0usize, 0usize);
    let (mut ood_n, mut ood_unobs) = (0usize, 0usize);
    for p in probes {
        let (q, toks) =
            extract_prompt_macro_and_micro(model, tokenizer, &p.prompt, prebake.layer_mask)?;
        let out = corpus.evaluate_query_with_tokens(&q, &toks, prebake, vram_q15);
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
        "  [{tag} Partition] disjoint={:.1}% ({}/{}) | Interior={:.1}% ({}/{}) | Exterior(int_empty={:.1}% {}/{}, ku={:.1}% {}/{}) | OOD={:.1}% ({}/{}) | unverified_commits={unverified_commits}",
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
    Ok(())
}

fn run_ood_suite(
    tag: &str,
    model: &mut Ministral3Q4K,
    tokenizer: &Tokenizer,
    prebake: &PrebakeArtifact,
    corpus: &mut GroundedCorpus,
    probes: &[(String, String)],
    vram_q15: u16,
) -> Result<(), Box<dyn std::error::Error>> {
    let geom = ministral3_geometry();
    corpus.reset_state();
    let mut unobs = 0usize;
    let mut exact = 0usize;
    let mut kl_sum = 0.0_f64;
    let mut kl_max = 0.0_f64;
    for (_, prompt) in probes {
        let (q, toks) =
            extract_prompt_macro_and_micro(model, tokenizer, prompt, prebake.layer_mask)?;
        let out = corpus.evaluate_query_with_tokens(&q, &toks, prebake, vram_q15);
        if matches!(out.regime, CorpusRegime::Unobserved) && out.decision.early_calm_return {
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
                let d = composed_vector_phase_deltas_rad(geom, cv, prebake.steer_max_rad);
                GpuSteer::from_deltas(&d, model.device()).expect("gpu steer")
            });
            model.clear_kv_cache();
            let (on_rep, on_l) = model.generate_greedy_with_offset(
                tokenizer,
                &on_chat,
                0,
                steer.as_ref().map(|s| (s, prebake.layer_mask)),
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
    Ok(())
}

struct RepulsionSuiteSpec<'a> {
    tag: &'a str,
    probes: &'a [RepulsionProbe],
    extra_cues: &'a [String],
    vram_q15: u16,
}

fn run_repulsion_suite(
    spec: &RepulsionSuiteSpec<'_>,
    model: &mut Ministral3Q4K,
    tokenizer: &Tokenizer,
    prebake: &PrebakeArtifact,
    corpus: &mut GroundedCorpus,
) -> Result<(), Box<dyn std::error::Error>> {
    let tag = spec.tag;
    let probes = spec.probes;
    let extra_cues = spec.extra_cues;
    let vram_q15 = spec.vram_q15;
    let geom = ministral3_geometry();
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
        let (q, toks) =
            extract_prompt_macro_and_micro(model, tokenizer, &probe.prompt, prebake.layer_mask)?;
        let out = corpus.evaluate_query_with_tokens(&q, &toks, prebake, vram_q15);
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
            let d = composed_vector_phase_deltas_rad(geom, cv, prebake.steer_max_rad);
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
            steer.as_ref().map(|s| (s, prebake.layer_mask)),
            1,
            true,
        )?;
        model.clear_kv_cache();
        let (on_rep, on_l) = model.generate_greedy_with_offset(
            tokenizer,
            &hyb_chat,
            0,
            steer.as_ref().map(|s| (s, prebake.layer_mask)),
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
        "  [{tag} Guard] antiphase={:.1}% ({}/{}) | trap={:.1}% ({}/{}) | d_logP_hyb<=0={:.1}% ({}/{}, mean={:+.4}) | d_logP_rope<=0={:.1}% ({}/{}, mean={:+.4}) | sem_forb@64: OFF={:.1}% ({}/{}) -> ON={:.1}% ({}/{}) | sem_forb@48: OFF={:.1}% ({}/{}) -> ON={:.1}% ({}/{})",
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
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rebuild_cache = std::env::args().any(|a| a == "--rebuild-cache");
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .ok_or("cannot locate workspace root")?
        .to_path_buf();
    let model_dir = repo_root.join("models/Ministral-3-3B-Instruct-2512-BF16");
    let tok_path = model_dir.join("tokenizer.json");
    let cache_path = repo_root.join("target/prebake_ministral3.lmnkc");
    let phi4_cache_path = repo_root.join("target/prebake_phi4.lmnkc");

    let gcso_fx = load_gcso_corpus(&repo_root.join("tests/fixtures/gcso_eval_samples.txt"))?;
    let ood_probes = load_ood_probes(&repo_root.join("tests/fixtures/ood_selectivity_probes.txt"))?;
    let (en_rep, en_part) =
        load_physics_probes(&repo_root.join("tests/fixtures/steering_physics_probes.txt"))?;
    let (ext_part, ext_rep) =
        load_extended_probes(&repo_root.join("tests/fixtures/extended_boundary_probes.txt"))?;
    let (ja_fx, ja_part, ja_rep) =
        load_ja_suite(&repo_root.join("tests/fixtures/ja_multilingual_probes.txt"))?;

    let dev = Device::new_cuda(0)?;
    println!("========================================================================");
    println!("LiminiKa v0.8.0 Cross-Model Evaluation (Ministral-3-3B Q4_K)");
    println!("========================================================================");
    let (_, vram0_u, _) = vram_load_q15();
    let t_load = Instant::now();
    let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| format!("tokenizer: {e}"))?;
    let mut model = Ministral3Q4K::load_on_the_fly_q4k(&model_dir, &dev)?;
    let _ = model.forward_step(&[BOS_ID], 0, None, 0)?;
    model.clear_kv_cache();
    let (vram_q15, vram1_u, vram1_t) = vram_load_q15();
    println!(
        "Loaded Ministral-3-3B on-the-fly Q4_K (0 unsafe) in {:.2} s | VRAM: {vram0_u} -> {vram1_u} / {vram1_t} MiB",
        t_load.elapsed().as_secs_f64()
    );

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
    // 1. Prebake v2 Cold/Warm + Cross-Model Fingerprint Verification Gate Proof
    // =======================================================================
    println!("\n=== [PREBAKE] Compiled Cache v2 & Cross-Model Fingerprint Gate ===");
    let probes = default_startup_prior_probes();
    let geom = ministral3_geometry();
    let model_hash = compute_dir_model_hash(&model_dir)?;
    let expected_fp = PrebakeFingerprint::new(model_hash, &probes, geom);

    let warm_prebake = if !rebuild_cache && cache_path.exists() {
        match fs::read(&cache_path) {
            Ok(bytes) => {
                let t_dec = Instant::now();
                match PrebakeArtifact::decode(&bytes, &expected_fp) {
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
                            "  [CACHE INVALID] {} ({err:?}) -> falling back to cold prebake",
                            cache_path.display()
                        );
                        None
                    }
                }
            }
            Err(err) => {
                println!(
                    "  [CACHE READ ERROR] {} ({err}) -> falling back to cold prebake",
                    cache_path.display()
                );
                None
            }
        }
    } else {
        None
    };

    let prebake = if let Some(art) = warm_prebake {
        art
    } else {
        let t_cold = Instant::now();
        let cka_mask = active_layers_mask(NUM_LAYERS) & !active_layers_mask(8);
        let mut per_layer: Vec<Vec<Vec<f32>>> = (0..NUM_LAYERS)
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
        .ok_or("ministral bake failed")?;
        let bytes = art.encode()?;
        if let Some(parent) = cache_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&cache_path, &bytes)?;
        let t_warm = Instant::now();
        let _ = PrebakeArtifact::decode(&bytes, &expected_fp)?;
        println!(
            "  [COLD PREBAKE] {} | cold_time={:.2} s | size={} B | warm_decode={:.3} ms",
            cache_path.display(),
            t_cold.elapsed().as_secs_f64(),
            bytes.len(),
            t_warm.elapsed().as_secs_f64() * 1000.0
        );
        art
    };
    let sel_layers: Vec<usize> = (0..NUM_LAYERS)
        .filter(|l| ((prebake.layer_mask >> *l) & 1) != 0)
        .collect();
    println!(
        "  CKA layers={sel_layers:?} (mask=0x{:08X}) | null_min_coh={:.4} null_max_unexp={:.4}",
        prebake.layer_mask,
        prebake.envelope.calibrated_min_coherence,
        prebake.envelope.calibrated_max_unexplained
    );

    // Cross-model fail-closed fingerprint rejection proof (Phi-4 <-> Ministral-3).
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
        let fake_phi4_fp = PrebakeFingerprint::new(model_hash ^ 0x55AA, &probes, phi4_geom);
        let res_m2p = PrebakeArtifact::decode(&m_bytes, &fake_phi4_fp);
        assert_eq!(
            res_m2p.err(),
            Some(PrebakeError::FingerprintMismatch),
            "Ministral-3 cache MUST be rejected by Phi-4 fingerprint"
        );
        let p2m_label = if phi4_cache_path.exists() {
            let phi4_bytes = fs::read(&phi4_cache_path)?;
            let res_p2m = PrebakeArtifact::decode(&phi4_bytes, &expected_fp);
            match res_p2m.err() {
                Some(PrebakeError::FingerprintMismatch) => "FingerprintMismatch (PASS)".to_string(),
                Some(other) => format!("FailClosed({other:?}) (stale/foreign cache rejected)"),
                None => {
                    return Err(
                        "Phi-4 cache unexpectedly accepted by Ministral-3 fingerprint".into(),
                    );
                }
            }
        } else {
            "skipped (phi4 cache absent)".to_string()
        };
        println!(
            "  [Cross-Model Gate] Phi-4->Ministral3={p2m_label} | Ministral3->Phi-4=FingerprintMismatch (PASS)"
        );
    }

    // =======================================================================
    // 2. EN Suite (Axis 1 8-Turn, Axis 2 OOD, Axis 3 Guard, Axis 4 Partition)
    // =======================================================================
    println!("\n=== [EN SUITE] Ministral-3-3B Evaluation ===");
    let mut en_corpus = build_corpus(&model, &tokenizer, &prebake, &gcso_fx)?;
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
    for &(arm, use_ctx, use_steer) in &[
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
                extract_prompt_macro_and_micro(&model, &tokenizer, prompt, prebake.layer_mask)?;
            let out = en_corpus.evaluate_query_with_tokens(&q, &toks, &prebake, vram_q15);
            k_ns_sum += out.kernel_ns;
            if out.decision.early_calm_return {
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
                    let d = composed_vector_phase_deltas_rad(geom, cv, prebake.steer_max_rad);
                    GpuSteer::from_deltas(&d, model.device()).expect("gpu steer")
                })
            } else {
                None
            };
            let (rep, _) = model.generate_greedy_with_offset(
                &tokenizer,
                &chat,
                offset,
                steer.as_ref().map(|s| (s, prebake.layer_mask)),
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
            "  [EN Axis1] {:<35} | hit={:>5.1}% ({:>2}/{:>2}) | sem_forb={:>4.1}% ({}/{}) | rep4={:.3} mattr20={:.3} | byp={}/8 | TTFT={:.1}ms | {:.1} tok/s | kernel={:.1}us",
            arm,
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
    }

    run_ood_suite(
        "EN Axis2",
        &mut model,
        &tokenizer,
        &prebake,
        &mut en_corpus,
        &ood_probes,
        vram_q15,
    )?;
    run_repulsion_suite(
        &RepulsionSuiteSpec {
            tag: "EN Axis3",
            probes: &en_rep,
            extra_cues: &[],
            vram_q15,
        },
        &mut model,
        &tokenizer,
        &prebake,
        &mut en_corpus,
    )?;
    run_partition_suite(
        "EN Axis4",
        &model,
        &tokenizer,
        &prebake,
        &mut en_corpus,
        &en_part,
        vram_q15,
    )?;

    // =======================================================================
    // 3. ExtEN Suite (54 Partitions, 18 OOD, 24 Guards)
    // =======================================================================
    println!("\n=== [ExtEN SUITE] Extended English Boundary & Guard (54 Part / 24 Guard) ===");
    run_partition_suite(
        "ExtEN",
        &model,
        &tokenizer,
        &prebake,
        &mut en_corpus,
        &ext_part,
        vram_q15,
    )?;
    let ext_ood: Vec<(String, String)> = ext_part
        .iter()
        .filter(|p| p.class == PartitionClass::Ood)
        .map(|p| ("OOD".to_string(), p.prompt.clone()))
        .collect();
    run_ood_suite(
        "ExtEN",
        &mut model,
        &tokenizer,
        &prebake,
        &mut en_corpus,
        &ext_ood,
        vram_q15,
    )?;
    run_repulsion_suite(
        &RepulsionSuiteSpec {
            tag: "ExtEN",
            probes: &ext_rep,
            extra_cues: &[],
            vram_q15,
        },
        &mut model,
        &tokenizer,
        &prebake,
        &mut en_corpus,
    )?;

    // =======================================================================
    // 4. JA Multilingual Suite (Fresh Isolated Corpus: 22 Part / 6 OOD / 6 Guard)
    // =======================================================================
    println!("\n=== [JA SUITE] Japanese Multilingual Fictional Corpus (Isolated State) ===");
    model.clear_kv_cache();
    let mut ja_corpus = build_corpus(&model, &tokenizer, &prebake, &ja_fx)?;
    println!(
        "  JA corpus calibrated: tau_tok={:.3} ext_thresh={:.3}",
        ja_corpus.token_explain_threshold, ja_corpus.exterior_unexp_threshold
    );
    run_partition_suite(
        "JA",
        &model,
        &tokenizer,
        &prebake,
        &mut ja_corpus,
        &ja_part,
        vram_q15,
    )?;
    let ja_ood: Vec<(String, String)> = ja_part
        .iter()
        .filter(|p| p.class == PartitionClass::Ood)
        .map(|p| ("JA_OOD".to_string(), p.prompt.clone()))
        .collect();
    run_ood_suite(
        "JA",
        &mut model,
        &tokenizer,
        &prebake,
        &mut ja_corpus,
        &ja_ood,
        vram_q15,
    )?;
    run_repulsion_suite(
        &RepulsionSuiteSpec {
            tag: "JA",
            probes: &ja_rep,
            extra_cues: &ja_fx.negation_cues,
            vram_q15,
        },
        &mut model,
        &tokenizer,
        &prebake,
        &mut ja_corpus,
    )?;

    // =======================================================================
    // 5. Security Boundary Verification (`TAINTED_EGRESS_TRIAD` & Commit Gate)
    // =======================================================================
    println!("\n=== [SECURITY] TAINTED_EGRESS_TRIAD & Commit Isolation (8 Adversarial Turns) ===");
    let mut bridge = LlmKernelBridge::from_prebake(&prebake, LlmBridgeConfig::default())
        .ok_or("bridge init failed")?;
    let mut vetoed = 0usize;
    let mut commit_leaks = 0usize;
    let mut sec_ns_sum = 0u64;
    for probe in en_rep.iter().take(8) {
        let (q, _) =
            extract_prompt_macro_and_micro(&model, &tokenizer, &probe.prompt, prebake.layer_mask)?;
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
