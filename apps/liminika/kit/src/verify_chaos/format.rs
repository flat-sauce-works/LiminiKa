// name: apps/liminika/kit/src/verify_chaos/format.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-dependency Schema v1 JSON and text formatters for `Verify --chaos` reports and failure
//! dossiers (`0` arbitrary user strings, `0` host paths, `0` real secrets, `0` raw confined
//! payloads, WASM-compatible).

use core::fmt::Write as _;

use liminika_runtime::{escape_json, find_host_path_fragment};

use crate::verify_chaos::{ChaosFailureDossier, ChaosSuiteReport};

fn sanitize_repro_for_json(raw: &str) -> String {
    if find_host_path_fragment(raw).is_some() {
        return "[redacted_host_path]".to_string();
    }
    escape_json(raw)
}

fn sanitize_repro_for_text(raw: &str) -> String {
    if find_host_path_fragment(raw).is_some() {
        return "[redacted_host_path]".to_string();
    }
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_control() || ch == '"' || ch == '\\' {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    out
}

/// Renders one [`ChaosFailureDossier`] as canonical RFC 8259 Schema v1 JSON composed exclusively
/// of fixed-width integers, booleans, static ASCII enum labels, and a validated ASCII reproduction
/// command (`0` host paths, `0` secret payloads).
#[must_use]
pub fn format_chaos_dossier_json(dossier: &ChaosFailureDossier) -> String {
    let cell = dossier.first_divergence_cell;
    let mut out = String::with_capacity(512);
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "  \"schema_version\": {},", dossier.schema_version);
    let _ = writeln!(out, "  \"ok\": false,");
    let _ = writeln!(out, "  \"seed\": {},", dossier.seed);
    let _ = writeln!(
        out,
        "  \"target_kind\": \"{}\",",
        dossier.target_kind.as_ascii_label()
    );
    let _ = writeln!(
        out,
        "  \"violated_invariant\": \"{}\",",
        dossier.violated_invariant.as_ascii_label()
    );
    let _ = writeln!(
        out,
        concat!(
            "  \"first_divergence_cell\": {{",
            "\"step_index\": {}, \"space_id\": {}, \"domain\": \"{}\", ",
            "\"layer_depth\": {}, \"epoch_delta\": {}, \"why_rejected_mask\": {}, ",
            "\"provenance_status\": \"{}\", \"diverged_parent_slot\": {}, ",
            "\"diverged_parent_id\": {}, \"failure_code\": {}}},",
        ),
        cell.step_index,
        cell.space_id,
        cell.domain_label(),
        cell.layer_depth,
        cell.epoch_delta,
        cell.why_rejected_mask,
        cell.provenance_label(),
        cell.diverged_parent_slot,
        cell.diverged_parent_id,
        cell.failure_code,
    );
    let _ = writeln!(
        out,
        concat!(
            "  \"ddmin\": {{\"original_len\": {}, \"minimal_len\": {}, ",
            "\"probes_executed\": {}, \"truncated\": {}}},",
        ),
        dossier.ddmin.original_len,
        dossier.ddmin.minimal_len,
        dossier.ddmin.probes_executed,
        dossier.ddmin.truncated,
    );
    out.push_str("  \"minimal_ops\": [");
    if !dossier.minimal_ops.is_empty() {
        out.push('\n');
        for (idx, op) in dossier.minimal_ops.iter().enumerate() {
            let comma = if idx + 1 < dossier.minimal_ops.len() {
                ","
            } else {
                ""
            };
            let _ = writeln!(
                out,
                concat!(
                    "    {{\"step_index\": {}, \"op_kind\": \"{}\", ",
                    "\"ablation_code\": {}, \"scope_bits\": {}, \"hop_budget\": {}}}{}"
                ),
                op.step_index,
                op.kind.as_ascii_label(),
                op.ablation_code,
                op.scope_bits,
                op.hop_budget,
                comma,
            );
        }
        out.push_str("  ],\n");
    } else {
        out.push_str("],\n");
    }
    let safe_repro = sanitize_repro_for_json(&dossier.repro_command);
    let _ = writeln!(out, "  \"repro_command\": \"{safe_repro}\"");
    out.push('}');
    out
}

/// Renders a complete [`ChaosSuiteReport`] as canonical RFC 8259 JSON (`0` host paths).
///
/// When `report.passed == false`, embeds the full Schema v1 [`ChaosFailureDossier`] object under
/// top-level schema keys so downstream tooling can consume failures without ad-hoc parsing.
#[must_use]
pub fn format_chaos_suite_json(report: &ChaosSuiteReport) -> String {
    if let Some(dossier) = &report.failure_dossier {
        return format_chaos_dossier_json(dossier);
    }
    let hits = report.hit_counts;
    format!(
        concat!(
            "{{\n",
            "  \"schema_version\": {},\n",
            "  \"ok\": true,\n",
            "  \"command\": \"verify_chaos\",\n",
            "  \"target\": \"{}\",\n",
            "  \"targets_evaluated\": {},\n",
            "  \"start_seed\": {},\n",
            "  \"seeds_evaluated\": {},\n",
            "  \"steps_per_seed\": {},\n",
            "  \"total_ops_executed\": {},\n",
            "  \"hit_counts\": {{\n",
            "    \"shared_confined_interventions\": {},\n",
            "    \"non_empty_level1_replays\": {},\n",
            "    \"pre_body_zero_byte_rejects\": {},\n",
            "    \"lv0_reference_checks\": {},\n",
            "    \"fail_closed_veto_checks\": {}\n",
            "  }}\n",
            "}}"
        ),
        crate::verify_chaos::CHAOS_DOSSIER_SCHEMA_VERSION,
        report.selector.as_ascii_label(),
        report.targets_evaluated,
        report.start_seed,
        report.seeds_evaluated,
        report.steps_per_seed,
        report.total_ops_executed,
        hits.shared_confined_interventions,
        hits.non_empty_level1_replays,
        hits.pre_body_zero_byte_rejects,
        hits.lv0_reference_checks,
        hits.fail_closed_veto_checks,
    )
}

/// Renders a deterministic human-readable single-summary text report for `liminika verify --chaos`.
#[must_use]
pub fn format_chaos_suite_text(report: &ChaosSuiteReport) -> String {
    if let Some(dossier) = &report.failure_dossier {
        let cell = dossier.first_divergence_cell;
        let safe_repro = sanitize_repro_for_text(&dossier.repro_command);
        return format!(
            concat!(
                "CHAOS_FAIL target={} seed={} invariant={} failure_code={} ",
                "step={} space={} ddmin={}/{} probes={} truncated={} repro=\"{}\""
            ),
            dossier.target_kind.as_ascii_label(),
            dossier.seed,
            dossier.violated_invariant.as_ascii_label(),
            cell.failure_code,
            cell.step_index,
            cell.space_id,
            dossier.ddmin.minimal_len,
            dossier.ddmin.original_len,
            dossier.ddmin.probes_executed,
            dossier.ddmin.truncated,
            safe_repro,
        );
    }
    let hits = report.hit_counts;
    format!(
        concat!(
            "CHAOS_OK target={} targets={} start_seed={} seeds={} steps_per_seed={} ",
            "total_ops={} hits(confined={},replays={},prebody={},lv0={},veto={})"
        ),
        report.selector.as_ascii_label(),
        report.targets_evaluated,
        report.start_seed,
        report.seeds_evaluated,
        report.steps_per_seed,
        report.total_ops_executed,
        hits.shared_confined_interventions,
        hits.non_empty_level1_replays,
        hits.pre_body_zero_byte_rejects,
        hits.lv0_reference_checks,
        hits.fail_closed_veto_checks,
    )
}
