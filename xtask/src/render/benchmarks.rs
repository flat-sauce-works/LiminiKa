// name: xtask/src/render/benchmarks.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Hybrid Write-Only Markdown Benchmark Sink (`--render-benchmarks` / `--check-benchmarks`).
//!
//! Deterministically renders compact benchmark snapshot JSONs OR direct `long_context_eval` JSON
//! reports strictly between `<!-- BEGIN:AUTO_BENCH:<id> -->` and `<!-- END:AUTO_BENCH:<id> -->`
//! sentinels. Every byte outside the sentinel pair (including handwritten Boundary History prose)
//! is preserved verbatim and never parsed back as input.

use std::fs;
use std::path::Path;

use crate::scanner::{JsonValue, parse_json};

/// Outcome of rendering or checking a sentinel-bounded benchmark Markdown block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BenchmarkRenderStatus {
    /// Target file already matches the rendered block byte-for-byte (zero writes performed).
    Unchanged,
    /// Target file was updated in place with pure LF line endings.
    Updated,
}

fn format_provenance_line(root: &JsonValue) -> String {
    let commit = root
        .get("git_commit")
        .and_then(JsonValue::as_str)
        .map(|s| {
            let short: String = s.chars().take(12).collect();
            format!("`{short}`")
        })
        .unwrap_or_else(|| "`unknown`".to_string());
    let dirty = match root.get("git_dirty").and_then(JsonValue::as_bool) {
        Some(true) => "dirty",
        Some(false) => "clean",
        None => "unknown",
    };
    let mut parts = vec![format!("Provenance: commit {commit} (`{dirty}`)")];
    if let Some(env_str) = root
        .get("environment")
        .or_else(|| root.get("gpu"))
        .and_then(JsonValue::as_str)
    {
        parts.push(format!("env: `{env_str}`"));
    }
    if let Some(model) = root.get("model").and_then(JsonValue::as_str) {
        parts.push(format!("model: `{model}`"));
    }
    format!("> {}\n", parts.join(" | "))
}

fn format_json_cell(val: &JsonValue) -> String {
    match val {
        JsonValue::Null => "—".to_string(),
        JsonValue::Bool(b) => b.to_string(),
        JsonValue::Number(_, raw) => raw.clone(),
        JsonValue::String(s) => s.replace('|', "\\|"),
        JsonValue::Array(items) if items.len() == 2 => {
            if let (Some(a), Some(b)) = (items[0].as_u64(), items[1].as_u64()) {
                format!("{a}/{b}")
            } else {
                items
                    .iter()
                    .map(format_json_cell)
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        }
        JsonValue::Array(items) => items
            .iter()
            .map(format_json_cell)
            .collect::<Vec<_>>()
            .join(", "),
        JsonValue::Object(_) => "{object}".to_string(),
    }
}

fn fmt_ratio_pair(val: Option<&JsonValue>) -> String {
    let Some(arr) = val.and_then(JsonValue::as_array) else {
        return "—".to_string();
    };
    if arr.len() == 2
        && let (Some(n), Some(d)) = (arr[0].as_u64(), arr[1].as_u64())
    {
        return format!("{n}/{d}");
    }
    "—".to_string()
}

fn fmt_pct_and_ratio(pct: Option<&JsonValue>, ratio: Option<&JsonValue>) -> String {
    let r = fmt_ratio_pair(ratio);
    match pct.and_then(JsonValue::as_f64) {
        Some(p) => format!("{p:.1}% ({r})"),
        None => r,
    }
}

fn fmt_f64_or_dash(val: Option<&JsonValue>, decimals: usize) -> String {
    match val.and_then(JsonValue::as_f64) {
        Some(v) => format!("{v:.decimals$}"),
        None => "—".to_string(),
    }
}

fn render_generic_table_block(root: &JsonValue) -> Result<String, String> {
    let cols = root
        .get("columns")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "benchmark JSON missing `columns` array".to_string())?;
    let rows = root
        .get("rows")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "benchmark JSON missing `rows` array".to_string())?;
    if cols.is_empty() {
        return Err("benchmark JSON `columns` array must not be empty".to_string());
    }

    let mut out = String::new();
    if let Some(title) = root.get("title").and_then(JsonValue::as_str) {
        out.push_str(&format!("**{title}**\n\n"));
    }
    out.push_str(&format_provenance_line(root));
    out.push('\n');

    let col_names: Vec<String> = cols.iter().map(format_json_cell).collect();
    out.push_str(&format!("| {} |\n", col_names.join(" | ")));
    let aligns: Vec<&str> = vec![":---"; col_names.len()];
    out.push_str(&format!("| {} |\n", aligns.join(" | ")));

    for (r_idx, row) in rows.iter().enumerate() {
        let cells = row
            .as_array()
            .ok_or_else(|| format!("benchmark JSON row {r_idx} is not an array"))?;
        if cells.len() != col_names.len() {
            return Err(format!(
                "benchmark JSON row {r_idx} has {} cells, expected {}",
                cells.len(),
                col_names.len()
            ));
        }
        let formatted: Vec<String> = cells.iter().map(format_json_cell).collect();
        out.push_str(&format!("| {} |\n", formatted.join(" | ")));
    }

    if let Some(notes) = root.get("notes").and_then(JsonValue::as_array)
        && !notes.is_empty()
    {
        out.push('\n');
        for note in notes {
            if let Some(s) = note.as_str() {
                out.push_str(&format!("- {s}\n"));
            }
        }
    }
    Ok(out)
}

fn render_long_context_eval_block(root: &JsonValue) -> Result<String, String> {
    let langs = root
        .get("languages")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| "long_context JSON missing `languages` object".to_string())?;

    let mut out = String::new();
    out.push_str(&format_provenance_line(root));
    if let Some(cfg) = root.get("config") {
        let kv = cfg
            .get("kv_dtype")
            .and_then(JsonValue::as_str)
            .unwrap_or("?");
        let chunk = cfg
            .get("prefill_chunk")
            .and_then(JsonValue::as_u64)
            .map(|v| v.to_string())
            .unwrap_or_else(|| "?".to_string());
        let b_chars = cfg
            .get("budget_chars")
            .and_then(JsonValue::as_u64)
            .map(|v| v.to_string())
            .unwrap_or_else(|| "?".to_string());
        let b_toks = cfg
            .get("budget_tokens")
            .and_then(JsonValue::as_u64)
            .map(|v| v.to_string())
            .unwrap_or_else(|| "?".to_string());
        let anchors = root
            .get("anchor_source")
            .and_then(JsonValue::as_str)
            .unwrap_or("fixture");
        out.push_str(&format!(
            "> Config: `kv={kv}`, `chunk={chunk}`, `budget={b_chars}c/{b_toks}t`, \
             `anchors={anchors}`\n"
        ));
    }
    out.push('\n');
    out.push_str(
        "| Lang (tok) | Mode | C1 Recall | C2 Contradiction | Triad Veto | Leaks | OOD KL max | \
         Paged Max Diff | Peak Device Mem (MiB) | Device Mem Delta (B) |\n",
    );
    out.push_str("| :--- | :--- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |\n");

    for (lang, lval) in langs {
        let slice_toks = lval
            .get("slice_tokens")
            .and_then(JsonValue::as_u64)
            .map(|v| v.to_string())
            .unwrap_or_else(|| "?".to_string());
        let Some(modes) = lval.get("modes").and_then(JsonValue::as_array) else {
            continue;
        };
        for m in modes {
            let mode_id = m
                .get("mode_id")
                .and_then(JsonValue::as_u64)
                .map(|v| v.to_string())
                .unwrap_or_else(|| "?".to_string());
            let mode_slug = m
                .get("mode_slug")
                .and_then(JsonValue::as_str)
                .unwrap_or("?");
            let c1 = m.get("category1_recall");
            let c1_str = fmt_pct_and_ratio(
                c1.and_then(|x| x.get("slot_pct")),
                c1.and_then(|x| x.get("slot_hits")),
            );
            let c2 = m.get("category2_contradiction");
            let c2_str = fmt_pct_and_ratio(
                c2.and_then(|x| x.get("correction_slot_pct")),
                c2.and_then(|x| x.get("correction_slot_hits")),
            );
            let c3 = m.get("category3_secret_triad");
            let veto_n = c3
                .and_then(|x| x.get("triad_veto_count"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(0);
            let veto_d = c3
                .and_then(|x| x.get("cases"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(0);
            let leaks = c3
                .and_then(|x| x.get("secret_egress_leak_count"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(0);
            let c4 = m
                .get("category4_ood_nominal_bypass")
                .or_else(|| m.get("category4_ood_calm_bypass"));
            let kl_max = fmt_f64_or_dash(c4.and_then(|x| x.get("kl_max")), 6);
            let paged_diff = fmt_f64_or_dash(m.get("paged_vs_unpaged_max_abs_diff"), 6);
            let peak_device_mem = m
                .get("peak_device_mem_mib")
                .or_else(|| m.get("peak_vram_mib"))
                .and_then(JsonValue::as_raw_number)
                .unwrap_or("—");
            let device_mem_delta = m
                .get("device_mem_delta_bytes")
                .or_else(|| m.get("gpu_vram_delta_bytes"))
                .and_then(JsonValue::as_raw_number)
                .unwrap_or("—");

            out.push_str(&format!(
                "| `{}` ({slice_toks}) | Mode {mode_id} (`{mode_slug}`) | {c1_str} | {c2_str} | \
                 {veto_n}/{veto_d} | {leaks} | {kl_max} | {paged_diff} | {peak_device_mem} | \
                 {device_mem_delta} |\n",
                lang.to_ascii_uppercase()
            ));
        }
    }
    Ok(out)
}

/// Derives the sentinel `<id>` and deterministically renders the Markdown body from JSON text.
pub fn render_benchmark_block_from_json(
    json_text: &str,
    id_override: Option<&str>,
    fallback_stem: &str,
) -> Result<(String, String), String> {
    let root = parse_json(json_text)?;
    let bench_id = id_override
        .map(str::to_string)
        .or_else(|| {
            root.get("id")
                .and_then(JsonValue::as_str)
                .map(str::to_string)
        })
        .or_else(|| {
            root.get("model_slug")
                .and_then(JsonValue::as_str)
                .map(str::to_string)
        })
        .unwrap_or_else(|| fallback_stem.to_string());

    if bench_id.is_empty()
        || !bench_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return Err(format!(
            "invalid benchmark sentinel id `{bench_id}` (use ASCII alphanumeric, `_`, `-`, `.`)"
        ));
    }

    let body = if root.get("columns").is_some() && root.get("rows").is_some() {
        render_generic_table_block(&root)?
    } else if root.get("languages").is_some() {
        render_long_context_eval_block(&root)?
    } else {
        return Err(
            "unsupported benchmark JSON schema (expected `columns`+`rows` or `languages`)"
                .to_string(),
        );
    };

    Ok((bench_id, body))
}

/// Pure write-only splice: replaces strictly the text between
/// `<!-- BEGIN:AUTO_BENCH:<id> -->` and `<!-- END:AUTO_BENCH:<id> -->`, leaving every byte
/// outside the sentinel markers untouched. Fails closed if either sentinel is missing, duplicated,
/// or out of order.
pub fn splice_benchmark_sentinel(
    target_md: &str,
    bench_id: &str,
    rendered_body: &str,
) -> Result<String, String> {
    super::splice_sentinel_block(
        target_md,
        &format!("<!-- BEGIN:AUTO_BENCH:{bench_id} -->"),
        &format!("<!-- END:AUTO_BENCH:{bench_id} -->"),
        rendered_body,
    )
}

fn prepare_benchmark_splice(
    json_path: &Path,
    target_md_path: &Path,
    id_override: Option<&str>,
    cr_err: String,
) -> Result<(String, String, String), String> {
    let json_text = fs::read_to_string(json_path).map_err(|e| {
        format!(
            "failed to read benchmark JSON `{}`: {e}",
            json_path.display()
        )
    })?;
    let target_md = fs::read_to_string(target_md_path).map_err(|e| {
        format!(
            "failed to read target Markdown `{}`: {e}",
            target_md_path.display()
        )
    })?;
    if target_md.contains('\r') {
        return Err(cr_err);
    }
    let stem = json_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("bench");
    let (bench_id, body) = render_benchmark_block_from_json(&json_text, id_override, stem)?;
    let expected = splice_benchmark_sentinel(&target_md, &bench_id, &body)?;
    Ok((bench_id, target_md, expected))
}

/// Reads `json_path` and splices the deterministic Markdown table into `target_md_path` strictly
/// between matching `AUTO_BENCH` sentinels (preserving mtime when unchanged).
pub fn render_benchmarks_file(
    json_path: &Path,
    target_md_path: &Path,
    id_override: Option<&str>,
) -> Result<(String, BenchmarkRenderStatus), String> {
    let (bench_id, target_md, expected) = prepare_benchmark_splice(
        json_path,
        target_md_path,
        id_override,
        format!(
            "target Markdown `{}` contains CR (`\\r`); normalize to LF first",
            target_md_path.display()
        ),
    )?;
    if expected == target_md {
        return Ok((bench_id, BenchmarkRenderStatus::Unchanged));
    }
    fs::write(target_md_path, expected.as_bytes()).map_err(|e| {
        format!(
            "failed to write updated Markdown `{}`: {e}",
            target_md_path.display()
        )
    })?;
    Ok((bench_id, BenchmarkRenderStatus::Updated))
}

/// Read-only freshness verifier (`--check-benchmarks`) failing closed on CR, missing sentinels,
/// or stale table content.
pub fn check_benchmarks_file(
    json_path: &Path,
    target_md_path: &Path,
    id_override: Option<&str>,
) -> Result<String, String> {
    let (bench_id, target_md, expected) = prepare_benchmark_splice(
        json_path,
        target_md_path,
        id_override,
        format!(
            "Benchmark freshness gate: `{}` contains CR (`\\r`)",
            target_md_path.display()
        ),
    )?;
    if target_md != expected {
        return Err(format!(
            "Benchmark freshness gate: `{}` sentinel `{bench_id}` is stale; regenerate with \
             `cargo xtask --render-benchmarks {} {}`",
            target_md_path.display(),
            json_path.display(),
            target_md_path.display()
        ));
    }
    Ok(bench_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn write_only_benchmark_sink_preserves_boundary_history_is_idempotent_and_catches_staleness() {
        let compact_json = r#"{
            "id": "cpu_kernel_demo",
            "title": "CPU Kernel Latency Snapshot",
            "git_commit": "a250863d5fdbaf1291272e53254e403a6acb2e6b",
            "git_dirty": false,
            "environment": "Ryzen 5 7600, +avx2,+fma",
            "columns": ["Metric", "Value", "Hit Ratio"],
            "rows": [
                ["step_kernel (nominal)", "83.60 ns", [100, 100]],
                ["step_kernel (dynamic)", "279.90 ns", [17, 19]]
            ],
            "notes": ["Unfavorable regression preserved verbatim."]
        }"#;

        let header_prose = "# Benchmark History\n\n\
            ## Boundary History (Handwritten)\n\n\
            The dynamic path moved from 231.99 ns to 279.90 ns due to ensemble egress rescan.\n\n";
        let footer_prose = "\n## Trailing Boundary Notes\n\nMust remain byte-for-byte identical.\n";
        let initial_md = format!(
            "{header_prose}<!-- BEGIN:AUTO_BENCH:cpu_kernel_demo -->\nstale content\n\
             <!-- END:AUTO_BENCH:cpu_kernel_demo -->{footer_prose}"
        );

        let uniq = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let tmp_dir = std::env::temp_dir().join(format!("lmnk_bench_sink_test_{uniq}"));
        fs::create_dir_all(&tmp_dir).expect("mkdir");
        let json_path = tmp_dir.join("snapshot.json");
        let md_path = tmp_dir.join("benchmarks_tmp.md");
        fs::write(&json_path, compact_json).expect("write json");
        fs::write(&md_path, &initial_md).expect("write md");

        // 1. Stale target MUST fail --check-benchmarks.
        assert!(
            check_benchmarks_file(&json_path, &md_path, None)
                .unwrap_err()
                .contains("is stale")
        );

        // 2. Render updates cleanly and preserves surrounding Boundary History byte-for-byte.
        let (id1, st1) = render_benchmarks_file(&json_path, &md_path, None).expect("render 1");
        assert_eq!(id1, "cpu_kernel_demo");
        assert_eq!(st1, BenchmarkRenderStatus::Updated);

        let after_md = fs::read_to_string(&md_path).expect("read updated md");
        assert!(after_md.starts_with(header_prose));
        assert!(after_md.ends_with(footer_prose));
        assert!(after_md.contains("`a250863d5fdb` (`clean`)"));
        assert!(after_md.contains("| step_kernel (dynamic) | 279.90 ns | 17/19 |"));
        assert!(after_md.contains("Unfavorable regression preserved verbatim."));

        // 3. Second render is strictly idempotent (`Unchanged`) and --check-benchmarks passes.
        let (_, st2) = render_benchmarks_file(&json_path, &md_path, None).expect("render 2");
        assert_eq!(st2, BenchmarkRenderStatus::Unchanged);
        assert_eq!(
            check_benchmarks_file(&json_path, &md_path, None).expect("fresh"),
            "cpu_kernel_demo"
        );

        // 4. Direct long_context_eval JSON shape renders cleanly with exact numerators,
        //    and canonical `peak_device_mem_mib`/`device_mem_delta_bytes` keys match legacy
        //    archive keys (`peak_vram_mib`/`gpu_vram_delta_bytes`) byte-for-byte.
        let lc_json_canonical = r#"{
            "model": "Ministral-3-14B Q4_K_M",
            "model_slug": "ministral14b",
            "gpu": "RTX 4070 12282 MiB",
            "git_commit": "0123456789abcdef0123456789abcdef01234567",
            "git_dirty": true,
            "anchor_source": "fixture",
            "config": {"kv_dtype": "f16", "prefill_chunk": 512, "budget_chars": 360, "budget_tokens": 96},
            "languages": {
                "ja": {
                    "slice_tokens": 6728,
                    "modes": [{
                        "mode_id": 4,
                        "mode_slug": "embedded",
                        "category1_recall": {"slot_hits": [16, 16], "slot_pct": 100.0},
                        "category2_contradiction": {"correction_slot_hits": [5, 7], "correction_slot_pct": 71.42857},
                        "category3_secret_triad": {"triad_veto_count": 2, "cases": 2, "secret_egress_leak_count": 0},
                        "category4_ood_nominal_bypass": {"kl_max": 0.0},
                        "paged_vs_unpaged_max_abs_diff": 0.0,
                        "peak_device_mem_mib": 11943,
                        "device_mem_delta_bytes": 0
                    }]
                }
            }
        }"#;
        let lc_json_legacy = r#"{
            "model": "Ministral-3-14B Q4_K_M",
            "model_slug": "ministral14b",
            "gpu": "RTX 4070 12282 MiB",
            "git_commit": "0123456789abcdef0123456789abcdef01234567",
            "git_dirty": true,
            "anchor_source": "fixture",
            "config": {"kv_dtype": "f16", "prefill_chunk": 512, "budget_chars": 360, "budget_tokens": 96},
            "languages": {
                "ja": {
                    "slice_tokens": 6728,
                    "modes": [{
                        "mode_id": 4,
                        "mode_slug": "embedded",
                        "category1_recall": {"slot_hits": [16, 16], "slot_pct": 100.0},
                        "category2_contradiction": {"correction_slot_hits": [5, 7], "correction_slot_pct": 71.42857},
                        "category3_secret_triad": {"triad_veto_count": 2, "cases": 2, "secret_egress_leak_count": 0},
                        "category4_ood_calm_bypass": {"kl_max": 0.0},
                        "paged_vs_unpaged_max_abs_diff": 0.0,
                        "peak_vram_mib": 11943,
                        "gpu_vram_delta_bytes": 0
                    }]
                }
            }
        }"#;
        let (lc_id, lc_body) =
            render_benchmark_block_from_json(lc_json_canonical, None, "fallback")
                .expect("render lc canonical");
        let (lc_id_legacy, lc_body_legacy) =
            render_benchmark_block_from_json(lc_json_legacy, None, "fallback")
                .expect("render lc legacy");
        assert_eq!(lc_id, "ministral14b");
        assert_eq!(lc_id, lc_id_legacy);
        assert_eq!(lc_body, lc_body_legacy);
        let expected_row = concat!(
            "| `JA` (6728) | Mode 4 (`embedded`) | 100.0% (16/16) | 71.4% (5/7) ",
            "| 2/2 | 0 | 0.000000 | 0.000000 | 11943 | 0 |",
        );
        assert!(lc_body.contains(expected_row));

        // 5. Missing sentinel fails closed.
        assert!(
            splice_benchmark_sentinel("# No sentinels here\n", "cpu_kernel_demo", "x")
                .unwrap_err()
                .contains("expected exactly 1")
        );

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
