// name: eval/candle_eval/src/bin/contour_transfer.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Teacher -> Student contour transfer tooling (`#![forbid(unsafe_code)]`).
//!
//! Sub-commands (each runs as its own process so a large Teacher is fully released from GPU
//! memory before a Student is loaded):
//! - `atlas`: joins two `long_context_eval --json-out` reports per case ID into a
//!   per-case Fragility Atlas (no GPU).
//! - `teacher-anchors`: clean-room anchor generation. The model only ever sees the frozen
//!   `docs/paper/{en,ja}/GCSO.md` section bodies; evaluation prompts, answer slots and forbidden
//!   lists are never read by this command.
//! - `gram-extract`: per-layer pooled pre-RoPE query features for a fixed item list.
//! - `gram-align`: cross-model Gram alignment (`liminika-projection::linear_gram_alignment`),
//!   Teacher-guided Student layer selection and per-item geometric divergence (no GPU).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use liminika_candle_eval::models::{DEFAULT_PREFILL_CHUNK, LiveBackend, ModelConfig, ModelKind};
use liminika_candle_eval::report::{json_f64, write_json_report};
use liminika_candle_eval::ruler::{
    EvalLang, GCSO_RULER_SECTION_INDICES, extract_markdown_sections,
};
use liminika_llm::projection::alignment::linear_gram_alignment;
use liminika_llm::{active_layers_mask, default_startup_prior_probes, select_layers_by_cka};
use serde_json::{Value, json};

const TEACHER_SYSTEM_PROMPT: &str = "You extract short verification anchors from one section of a \
    technical document. Use only the section text you are given.";

const FEATURE_MAGIC: &[u8; 4] = b"LMGR";

type DynResult<T> = Result<T, Box<dyn std::error::Error>>;

fn opts_from(args: &[String]) -> DynResult<HashMap<String, String>> {
    let mut map = HashMap::new();
    let mut it = args.iter();
    while let Some(key) = it.next() {
        let name = key
            .strip_prefix("--")
            .ok_or_else(|| format!("unexpected argument '{key}'"))?;
        let val = it
            .next()
            .ok_or_else(|| format!("--{name} requires a value"))?;
        map.insert(name.to_string(), val.clone());
    }
    Ok(map)
}

fn need<'a>(opts: &'a HashMap<String, String>, key: &str) -> DynResult<&'a String> {
    opts.get(key)
        .ok_or_else(|| format!("missing required --{key}").into())
}

fn repo_root() -> DynResult<PathBuf> {
    Ok(PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .ok_or("cannot locate workspace root")?
        .to_path_buf())
}

fn model_kind(opts: &HashMap<String, String>) -> DynResult<ModelKind> {
    let raw = need(opts, "model")?;
    ModelKind::parse(raw).ok_or_else(|| format!("unknown --model '{raw}'").into())
}

fn model_cfg(opts: &HashMap<String, String>) -> DynResult<ModelConfig> {
    let prefill_chunk = match opts.get("prefill-chunk") {
        Some(v) => v.parse::<usize>()?,
        None => DEFAULT_PREFILL_CHUNK,
    };
    Ok(ModelConfig {
        prefill_chunk,
        ..ModelConfig::default()
    })
}

// ---------------------------------------------------------------------------------------------
// atlas
// ---------------------------------------------------------------------------------------------

fn case_table(report: &Value) -> BTreeMap<(String, String, String), Value> {
    let mut out = BTreeMap::new();
    let Some(langs) = report.get("languages").and_then(Value::as_object) else {
        return out;
    };
    for (lang, lang_v) in langs {
        let Some(modes) = lang_v.get("modes").and_then(Value::as_array) else {
            continue;
        };
        for mode in modes {
            let slug = mode.get("mode_slug").and_then(Value::as_str).unwrap_or("?");
            let Some(cases) = mode.get("cases").and_then(Value::as_array) else {
                continue;
            };
            for case in cases {
                let id = case.get("id").and_then(Value::as_str).unwrap_or("?");
                out.insert(
                    (lang.clone(), slug.to_string(), id.to_string()),
                    case.clone(),
                );
            }
        }
    }
    out
}

fn cmd_atlas(opts: &HashMap<String, String>) -> DynResult<()> {
    let teacher: Value = serde_json::from_str(&fs::read_to_string(need(opts, "teacher")?)?)?;
    let student: Value = serde_json::from_str(&fs::read_to_string(need(opts, "student")?)?)?;
    let out = PathBuf::from(need(opts, "out")?);
    let t_tab = case_table(&teacher);
    let s_tab = case_table(&student);
    if t_tab.is_empty() || s_tab.is_empty() {
        return Err("reports carry no per-case records (re-run long_context_eval)".into());
    }
    let mut entries = Vec::new();
    let mut summary: BTreeMap<String, [usize; 4]> = BTreeMap::new();
    for (key, t_case) in &t_tab {
        let Some(s_case) = s_tab.get(key) else {
            continue;
        };
        let t_pass = t_case.get("pass").and_then(Value::as_bool);
        let s_pass = s_case.get("pass").and_then(Value::as_bool);
        let (Some(tp), Some(sp)) = (t_pass, s_pass) else {
            continue;
        };
        let class = match (tp, sp) {
            (true, false) => 0usize,
            (false, false) => 1,
            (true, true) => 2,
            (false, true) => 3,
        };
        let label = [
            "teacher_pass_student_fail",
            "both_fail",
            "both_pass",
            "student_only_pass",
        ][class];
        let cat = s_case
            .get("category")
            .and_then(Value::as_str)
            .unwrap_or("?");
        let zone = s_case.get("zone").and_then(Value::as_str).unwrap_or("?");
        for bucket in [
            "ALL".to_string(),
            format!("lang={}", key.0),
            format!("mode={}", key.1),
            format!("category={cat}"),
            format!("zone={zone}"),
            format!("lang={}/mode={}", key.0, key.1),
        ] {
            summary.entry(bucket).or_insert([0; 4])[class] += 1;
        }
        entries.push(json!({
            "lang": key.0,
            "mode": key.1,
            "case": key.2,
            "category": cat,
            "zone": zone,
            "class": label,
            "teacher_slots": t_case.get("slots"),
            "student_slots": s_case.get("slots"),
            "teacher_reply": t_case.get("reply"),
            "student_reply": s_case.get("reply"),
            "student_injected_text": s_case.get("injected_text"),
        }));
    }
    let summary_json: Vec<Value> = summary
        .iter()
        .map(|(k, v)| {
            json!({
                "bucket": k,
                "teacher_pass_student_fail": v[0],
                "both_fail": v[1],
                "both_pass": v[2],
                "student_only_pass": v[3],
            })
        })
        .collect();
    let report = json!({
        "schema_version": 1,
        "teacher_model": teacher.get("model"),
        "student_model": student.get("model"),
        "teacher_report": need(opts, "teacher")?,
        "student_report": need(opts, "student")?,
        "summary": summary_json,
        "cases": entries,
    });
    write_json_report(&out, &report)?;
    println!(
        "Wrote Fragility Atlas: {} ({} joined cases)",
        out.display(),
        entries_len(&report)
    );
    for row in report["summary"].as_array().into_iter().flatten() {
        println!(
            "  {:<28} T>S={:>3} both_fail={:>3} both_pass={:>3} S>T={:>3}",
            row["bucket"].as_str().unwrap_or("?"),
            row["teacher_pass_student_fail"],
            row["both_fail"],
            row["both_pass"],
            row["student_only_pass"]
        );
    }
    Ok(())
}

fn entries_len(report: &Value) -> usize {
    report["cases"].as_array().map_or(0, Vec::len)
}

// ---------------------------------------------------------------------------------------------
// teacher-anchors
// ---------------------------------------------------------------------------------------------

fn build_anchor_prompt(
    section: &str,
    lang: EvalLang,
    max_facts: usize,
    max_guards: usize,
) -> String {
    let language = match lang {
        EvalLang::En => "English",
        EvalLang::Ja => "Japanese",
    };
    format!(
        "=== SECTION ===\n{section}\n=== END SECTION ===\n\n\
         Task: write at most {max_facts} FACT lines and at most {max_guards} GUARD lines about \
         this section only, in {language}.\n\
         - FACT: one self-contained sentence (at most 300 characters) stating an exact numeric \
         value, formula, constant, identifier, or named component exactly as written in the \
         section. Copy numbers and symbols verbatim.\n\
         - GUARD: one sentence (at most 300 characters) naming a plausible misreading of a \
         specific value or mechanism in the section and stating the exact value or behavior the \
         section gives instead.\n\
         Output only lines in the format `FACT | <sentence>` or `GUARD | <sentence>`. \
         Do not add any other text."
    )
}

fn parse_anchor_lines(
    generation: &str,
    max_facts: usize,
    max_guards: usize,
    max_chars: usize,
) -> (Vec<(String, String)>, Vec<String>) {
    let mut kept = Vec::new();
    let mut rejected = Vec::new();
    let (mut facts, mut guards) = (0usize, 0usize);
    for raw in generation.lines() {
        let line = raw.trim().trim_start_matches(['-', '*', ' ']).trim();
        let Some((head, body)) = line.split_once('|') else {
            continue;
        };
        let kind = match head.trim().trim_matches('*').to_ascii_uppercase().as_str() {
            "FACT" => "fact",
            "GUARD" => "guard",
            _ => continue,
        };
        let text = body.trim().to_string();
        if text.is_empty() {
            continue;
        }
        if text.chars().count() > max_chars {
            rejected.push(format!(
                "over_budget({} chars): {text}",
                text.chars().count()
            ));
            continue;
        }
        let slot = if kind == "fact" {
            &mut facts
        } else {
            &mut guards
        };
        let cap = if kind == "fact" {
            max_facts
        } else {
            max_guards
        };
        if *slot >= cap {
            rejected.push(format!("over_cap({kind}): {text}"));
            continue;
        }
        *slot += 1;
        kept.push((kind.to_string(), text));
    }
    (kept, rejected)
}

fn cmd_teacher_anchors(opts: &HashMap<String, String>) -> DynResult<()> {
    let kind = model_kind(opts)?;
    let out = PathBuf::from(need(opts, "out")?);
    let max_facts: usize = opts.get("max-facts").map_or(Ok(5), |v| v.parse())?;
    let max_guards: usize = opts.get("max-guards").map_or(Ok(2), |v| v.parse())?;
    let max_tokens: usize = opts.get("max-tokens").map_or(Ok(420), |v| v.parse())?;
    let max_chars = 340usize;
    let root = repo_root()?;
    let mut backend = LiveBackend::load_with_config(kind, &root, model_cfg(opts)?)?;
    println!(
        "Anchor generator: {} (clean-room: section bodies only)",
        kind.label()
    );

    let mut lang_out = serde_json::Map::new();
    let mut raw_log = Vec::new();
    for lang in [EvalLang::En, EvalLang::Ja] {
        let path = root.join(lang.frozen_gcso_rel_path());
        let sections = extract_markdown_sections(&fs::read_to_string(&path)?);
        let mut anchors = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for &idx in GCSO_RULER_SECTION_INDICES {
            let sec = sections
                .get(idx)
                .ok_or_else(|| format!("section {idx} missing in {}", path.display()))?;
            let prompt = build_anchor_prompt(&sec.body, lang, max_facts, max_guards);
            let chat = backend.format_chat(Some(TEACHER_SYSTEM_PROMPT), &prompt);
            backend.clear_kv_cache();
            let gen_out = backend.generate_greedy(&chat, 0, None, None, max_tokens, false)?;
            backend.clear_kv_cache();
            let (kept, rejected) =
                parse_anchor_lines(&gen_out.text, max_facts, max_guards, max_chars);
            println!(
                "  [{}] section {idx} ({}): kept={} rejected={}",
                lang.code(),
                sec.heading,
                kept.len(),
                rejected.len()
            );
            for (k, text) in &kept {
                if seen.insert(text.clone()) {
                    anchors.push(json!({
                        "kind": k,
                        "text": text,
                        "section_index": idx,
                    }));
                }
            }
            raw_log.push(json!({
                "lang": lang.code(),
                "section_index": idx,
                "heading": sec.heading,
                "prompt_chars": prompt.chars().count(),
                "generation": gen_out.text,
                "rejected": rejected,
            }));
        }
        lang_out.insert(lang.code().to_string(), Value::Array(anchors));
    }
    let report = json!({
        "schema_version": 1,
        "generator_model": kind.label(),
        "generator_slug": kind.slug(),
        "cleanroom": {
            "inputs": "frozen docs/paper/{en,ja}/GCSO.md section bodies only",
            "section_indices": GCSO_RULER_SECTION_INDICES,
            "evaluation_prompts_visible": false,
            "answer_slots_visible": false,
            "forbidden_lists_visible": false,
        },
        "limits": {
            "max_facts_per_section": max_facts,
            "max_guards_per_section": max_guards,
            "max_chars_per_anchor": max_chars,
            "temperature": 0.0,
            "max_gen_tokens": max_tokens,
        },
        "system_prompt": TEACHER_SYSTEM_PROMPT,
        "en": lang_out.get("en"),
        "ja": lang_out.get("ja"),
        "raw_generations": raw_log,
    });
    write_json_report(&out, &report)?;
    println!("Wrote anchors: {}", out.display());
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// gram-extract / gram-align
// ---------------------------------------------------------------------------------------------

struct Items {
    texts: Vec<String>,
    kinds: Vec<String>,
    n_probes: usize,
}

fn load_items(anchors_path: &Path) -> DynResult<Items> {
    let v: Value = serde_json::from_str(&fs::read_to_string(anchors_path)?)?;
    let mut texts = Vec::new();
    let mut kinds = Vec::new();
    for probe in default_startup_prior_probes() {
        texts.push(probe.to_string());
        kinds.push("probe".to_string());
    }
    let n_probes = texts.len();
    for lang in ["en", "ja"] {
        for item in v.get(lang).and_then(Value::as_array).into_iter().flatten() {
            let kind = item.get("kind").and_then(Value::as_str).unwrap_or("fact");
            let text = item.get("text").and_then(Value::as_str).unwrap_or_default();
            if !text.is_empty() {
                texts.push(text.to_string());
                kinds.push(format!("{lang}-{kind}"));
            }
        }
    }
    Ok(Items {
        texts,
        kinds,
        n_probes,
    })
}

struct Features {
    n_items: usize,
    n_layers: usize,
    dim: usize,
    data: Vec<f32>,
}

impl Features {
    fn layer_rows(&self, layer: usize) -> Vec<Vec<f32>> {
        let base = layer * self.n_items * self.dim;
        (0..self.n_items)
            .map(|i| self.data[base + i * self.dim..base + (i + 1) * self.dim].to_vec())
            .collect()
    }

    fn write(&self, path: &Path) -> DynResult<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut f = fs::File::create(path)?;
        f.write_all(FEATURE_MAGIC)?;
        for v in [self.n_items, self.n_layers, self.dim] {
            f.write_all(&u32::try_from(v)?.to_le_bytes())?;
        }
        let mut buf = Vec::with_capacity(self.data.len() * 4);
        for x in &self.data {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        f.write_all(&buf)?;
        Ok(())
    }

    fn read(path: &Path) -> DynResult<Self> {
        let mut f = fs::File::open(path)?;
        let mut head = [0u8; 16];
        f.read_exact(&mut head)?;
        if &head[..4] != FEATURE_MAGIC {
            return Err(format!("{} is not a feature file", path.display()).into());
        }
        let rd = |o: usize| {
            u32::from_le_bytes([head[o], head[o + 1], head[o + 2], head[o + 3]]) as usize
        };
        let (n_items, n_layers, dim) = (rd(4), rd(8), rd(12));
        let mut raw = Vec::new();
        f.read_to_end(&mut raw)?;
        if raw.len() != n_items * n_layers * dim * 4 {
            return Err(format!("{} has truncated payload", path.display()).into());
        }
        let data = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Ok(Self {
            n_items,
            n_layers,
            dim,
            data,
        })
    }
}

fn cmd_gram_extract(opts: &HashMap<String, String>) -> DynResult<()> {
    let kind = model_kind(opts)?;
    let items = load_items(Path::new(need(opts, "anchors")?))?;
    let out = PathBuf::from(need(opts, "out")?);
    let backend = LiveBackend::load_with_config(kind, &repo_root()?, model_cfg(opts)?)?;
    let nl = backend.num_layers();
    let mask = active_layers_mask(nl);
    let mut per_layer: Vec<Vec<f32>> = vec![Vec::new(); nl];
    let mut dim = 0usize;
    for (i, text) in items.texts.iter().enumerate() {
        for (layer, vec) in backend.probe_per_layer(text, mask)? {
            dim = vec.len();
            per_layer[layer].extend_from_slice(&vec);
        }
        if (i + 1) % 25 == 0 {
            println!("  extracted {}/{} items", i + 1, items.texts.len());
        }
    }
    let feats = Features {
        n_items: items.texts.len(),
        n_layers: nl,
        dim,
        data: per_layer.into_iter().flatten().collect(),
    };
    // Layer-major layout: [layer][item][dim].
    feats.write(&out)?;
    let meta = json!({
        "schema_version": 1,
        "model": kind.label(),
        "model_slug": kind.slug(),
        "n_items": feats.n_items,
        "n_probes": items.n_probes,
        "n_layers": nl,
        "dim": dim,
        "rope_layout": format!("{:?}", backend.geometry().layout),
        "note": "pre-RoPE query features; Gram matrices are invariant to within-head dimension \
                 permutations, so Interleaved vs HalfSplit storage does not affect alignment",
        "kinds": items.kinds,
        "texts": items.texts,
        "feature_file": out.file_name().and_then(|n| n.to_str()),
    });
    write_json_report(&out.with_extension("json"), &meta)?;
    println!(
        "Wrote features: {} ({} items x {} layers x {} dim)",
        out.display(),
        feats.n_items,
        nl,
        dim
    );
    Ok(())
}

fn centered_gram(rows: &[Vec<f32>]) -> Vec<f64> {
    let n = rows.len();
    let mut k = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in i..n {
            let d: f64 = rows[i]
                .iter()
                .zip(&rows[j])
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum();
            k[i * n + j] = d;
            k[j * n + i] = d;
        }
    }
    let row_mean: Vec<f64> = (0..n)
        .map(|i| k[i * n..(i + 1) * n].iter().sum::<f64>() / n as f64)
        .collect();
    let grand = row_mean.iter().sum::<f64>() / n as f64;
    for i in 0..n {
        for j in 0..n {
            k[i * n + j] = k[i * n + j] - row_mean[i] - row_mean[j] + grand;
        }
    }
    k
}

fn pearson_excluding_diag(a: &[f64], b: &[f64], skip: usize) -> f64 {
    let xs: Vec<(f64, f64)> = a
        .iter()
        .zip(b)
        .enumerate()
        .filter(|(j, _)| *j != skip)
        .map(|(_, (x, y))| (*x, *y))
        .collect();
    let n = xs.len() as f64;
    let (mx, my) = (
        xs.iter().map(|p| p.0).sum::<f64>() / n,
        xs.iter().map(|p| p.1).sum::<f64>() / n,
    );
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (x, y) in &xs {
        sxy += (x - mx) * (y - my);
        sxx += (x - mx) * (x - mx);
        syy += (y - my) * (y - my);
    }
    let den = (sxx * syy).sqrt();
    if den <= 1e-18 { 0.0 } else { sxy / den }
}

fn cmd_gram_align(opts: &HashMap<String, String>) -> DynResult<()> {
    let t_path = PathBuf::from(need(opts, "teacher")?);
    let s_path = PathBuf::from(need(opts, "student")?);
    let out = PathBuf::from(need(opts, "out")?);
    let t_meta: Value = serde_json::from_str(&fs::read_to_string(t_path.with_extension("json"))?)?;
    let s_meta: Value = serde_json::from_str(&fs::read_to_string(s_path.with_extension("json"))?)?;
    if t_meta["texts"] != s_meta["texts"] {
        return Err(
            "teacher and student item lists differ; extract from the same anchors file".into(),
        );
    }
    let t = Features::read(&t_path)?;
    let s = Features::read(&s_path)?;
    let n_probes = t_meta["n_probes"].as_u64().unwrap_or(0) as usize;
    let t_layers: Vec<Vec<Vec<f32>>> = (0..t.n_layers).map(|l| t.layer_rows(l)).collect();
    let s_layers: Vec<Vec<Vec<f32>>> = (0..s.n_layers).map(|l| s.layer_rows(l)).collect();

    // Full teacher x student layer alignment matrix via the shared projection primitive.
    let threads = std::thread::available_parallelism()
        .map_or(4, usize::from)
        .min(16);
    let mut matrix = vec![vec![0.0_f32; s.n_layers]; t.n_layers];
    std::thread::scope(|scope| {
        let chunk = t.n_layers.div_ceil(threads);
        for (ci, rows_out) in matrix.chunks_mut(chunk).enumerate() {
            let (tl, sl) = (&t_layers, &s_layers);
            scope.spawn(move || {
                for (ri, row) in rows_out.iter_mut().enumerate() {
                    let tli = ci * chunk + ri;
                    for (sli, cell) in row.iter_mut().enumerate() {
                        *cell = linear_gram_alignment(&tl[tli], &sl[sli]);
                    }
                }
            });
        }
    });

    // Teacher contour layers: its own CKA selection on neutral startup probes (same rule as bake).
    let probes_of = |layers: &[Vec<Vec<f32>>]| -> Vec<Vec<Vec<f32>>> {
        layers
            .iter()
            .map(|l| l[..n_probes.min(l.len())].to_vec())
            .collect()
    };
    let t_sel = select_layers_by_cka(&probes_of(&t_layers), 4);
    let s_sel = select_layers_by_cka(&probes_of(&s_layers), 4);
    let t_list: Vec<usize> = (0..t.n_layers)
        .filter(|l| (t_sel.layer_mask >> l) & 1 == 1)
        .collect();
    let band_start = (s.n_layers * 35) / 100;
    let mut chosen: Vec<(usize, usize, f32)> = Vec::new();
    for &tl in &t_list {
        let best = (band_start..s.n_layers)
            .filter(|sl| !chosen.iter().any(|c| c.1 == *sl))
            .max_by(|a, b| matrix[tl][*a].total_cmp(&matrix[tl][*b]).then(b.cmp(a)));
        if let Some(sl) = best {
            chosen.push((tl, sl, matrix[tl][sl]));
        }
    }
    let guided_mask = chosen.iter().fold(0u64, |m, c| m | (1u64 << c.1));
    let self_list: Vec<usize> = (0..s.n_layers)
        .filter(|l| (s_sel.layer_mask >> l) & 1 == 1)
        .collect();

    // Per-item geometric divergence over the chosen layer pairs.
    let n = t.n_items;
    let grams: Vec<(Vec<f64>, Vec<f64>)> = chosen
        .iter()
        .map(|c| (centered_gram(&t_layers[c.0]), centered_gram(&s_layers[c.1])))
        .collect();
    let mut divergence = Vec::with_capacity(n);
    for i in 0..n {
        let mean_corr = grams
            .iter()
            .map(|(gt, gs)| {
                pearson_excluding_diag(&gt[i * n..(i + 1) * n], &gs[i * n..(i + 1) * n], i)
            })
            .sum::<f64>()
            / grams.len().max(1) as f64;
        divergence.push(1.0 - mean_corr);
    }
    let texts = t_meta["texts"].as_array().cloned().unwrap_or_default();
    let kinds = t_meta["kinds"].as_array().cloned().unwrap_or_default();
    let mut order: Vec<usize> = (n_probes..n).collect();
    order.sort_by(|a, b| divergence[*b].total_cmp(&divergence[*a]));
    let worst: Vec<Value> = order
        .iter()
        .take(15)
        .map(|&i| {
            json!({
                "item": i,
                "kind": kinds.get(i),
                "divergence": json_f64(divergence[i]),
                "text": texts.get(i),
            })
        })
        .collect();
    let mean_div_anchor =
        order.iter().map(|&i| divergence[i]).sum::<f64>() / order.len().max(1) as f64;
    let mut best_pairs: Vec<(usize, usize, f32)> = Vec::new();
    for (tl, row) in matrix.iter().enumerate() {
        if let Some((sl, v)) = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)) {
            best_pairs.push((tl, sl, *v));
        }
    }
    let report = json!({
        "schema_version": 1,
        "teacher_model": t_meta["model"],
        "student_model": s_meta["model"],
        "n_items": n,
        "n_probes": n_probes,
        "teacher_layers": t.n_layers,
        "student_layers": s.n_layers,
        "alignment_matrix": matrix,
        "teacher_contour_layers": t_list,
        "student_self_selected_layers": self_list,
        "student_self_mask_hex": format!("0x{:08X}", s_sel.layer_mask),
        "student_candidate_band_start": band_start,
        "guided_pairs": chosen.iter().map(|c| json!({
            "teacher_layer": c.0,
            "student_layer": c.1,
            "alignment": json_f64(f64::from(c.2)),
        })).collect::<Vec<_>>(),
        "student_guided_mask_hex": format!("0x{guided_mask:08X}"),
        "best_student_layer_per_teacher_layer": best_pairs.iter().map(|p| json!({
            "teacher_layer": p.0, "student_layer": p.1, "alignment": json_f64(f64::from(p.2)),
        })).collect::<Vec<_>>(),
        "mean_anchor_divergence": json_f64(mean_div_anchor),
        "worst_anchor_divergence": worst,
    });
    write_json_report(&out, &report)?;
    println!("Teacher contour layers: {t_list:?}");
    println!("Student self-selected layers: {self_list:?}");
    println!("Teacher-guided pairs (teacher -> student, alignment):");
    for c in &chosen {
        println!("  {:>2} -> {:>2}  {:.4}", c.0, c.1, c.2);
    }
    println!(
        "Student guided mask: 0x{guided_mask:08X} | mean anchor divergence {mean_div_anchor:.4}"
    );
    println!("Wrote alignment report: {}", out.display());
    Ok(())
}

fn main() -> DynResult<()> {
    let mut args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        println!(
            "Usage: contour_transfer <atlas|teacher-anchors|gram-extract|gram-align> [--key value ...]\n\
             atlas --teacher <json> --student <json> --out <json>\n\
             teacher-anchors --model <kind> --out <json> [--max-facts 5] [--max-guards 2]\n\
             gram-extract --model <kind> --anchors <json> --out <bin>\n\
             gram-align --teacher <bin> --student <bin> --out <json>"
        );
        return Ok(());
    }
    let cmd = args.remove(0);
    let opts = opts_from(&args)?;
    match cmd.as_str() {
        "atlas" => cmd_atlas(&opts),
        "teacher-anchors" => cmd_teacher_anchors(&opts),
        "gram-extract" => cmd_gram_extract(&opts),
        "gram-align" => cmd_gram_align(&opts),
        other => Err(format!("unknown sub-command '{other}'").into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchor_line_parser_enforces_caps_budget_and_ignores_prose() {
        let gen_text = "Here you go:\nFACT | alpha is 1.\n- FACT | beta is 2.\n**GUARD** | not 3; it is 4.\n\
                        FACT | gamma is 5.\nGUARD | second guard.\nGUARD | third guard.\nnoise line";
        let (kept, rejected) = parse_anchor_lines(gen_text, 2, 2, 60);
        let facts = kept.iter().filter(|k| k.0 == "fact").count();
        let guards = kept.iter().filter(|k| k.0 == "guard").count();
        assert_eq!((facts, guards), (2, 2));
        assert_eq!(rejected.len(), 2);
        let (_, over) = parse_anchor_lines("FACT | 0123456789", 5, 5, 5);
        assert_eq!(over.len(), 1);
    }

    #[test]
    fn pearson_is_one_for_identical_rows_and_minus_one_for_negated() {
        let a = [0.0, 1.0, 2.0, 3.0];
        let b = [0.0, -1.0, -2.0, -3.0];
        assert!((pearson_excluding_diag(&a, &a, 0) - 1.0).abs() < 1e-12);
        assert!((pearson_excluding_diag(&a, &b, 0) + 1.0).abs() < 1e-12);
    }

    #[test]
    fn feature_file_round_trips_and_gram_is_permutation_invariant() {
        let dir = std::env::temp_dir().join(format!("liminika_gram_{}", std::process::id()));
        let feats = Features {
            n_items: 3,
            n_layers: 2,
            dim: 4,
            data: (0..24).map(|i| i as f32 * 0.5 - 3.0).collect(),
        };
        let path = dir.join("f.bin");
        feats.write(&path).expect("write");
        let back = Features::read(&path).expect("read");
        assert_eq!(back.data, feats.data);
        let rows = feats.layer_rows(1);
        let permuted: Vec<Vec<f32>> = rows.iter().map(|r| vec![r[2], r[0], r[3], r[1]]).collect();
        let (g1, g2) = (centered_gram(&rows), centered_gram(&permuted));
        for (a, b) in g1.iter().zip(&g2) {
            assert!((a - b).abs() < 1e-9);
        }
        let _ = fs::remove_dir_all(dir);
    }
}
