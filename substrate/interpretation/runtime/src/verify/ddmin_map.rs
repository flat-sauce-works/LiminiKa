// name: substrate/interpretation/runtime/src/verify/ddmin_map.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bounded single-run `ddmin --map` counterexample minimizer and dual-format renderers
//! (`0 unsafe`, `0 float`, `0 std::fs`, `0` external JSON crates, WASM-compatible):
//! 1. **Structured coordinate JSON** (`Domain x LayerDepth x epoch_delta x why_rejected_mask x
//!    provenance_status x diverged_parent_slot x diverged_parent_id`; zero host paths, zero
//!    secret payloads).
//! 2. **Layered Mermaid / terminal DAG map** highlighting [`FirstDivergenceCell`] and
//!    `ProvenancePin4` parent-conflict edges while enforcing `TelemetryScope::PublicOnly`
//!    `0`-bit non-interference.

use std::fmt::Write as _;

use liminika_codec::{
    DigestPort, GraphBlueprint, Level1ShadowTraceBundle, RootDomain, ShadowTraceRecord,
    TRACE_NO_SLOT, TraceProvenanceStatus,
};
use liminika_liminal::{Lacuna, ShadowStatus};

/// Current structured `ddmin --map` JSON schema version (`1`).
pub const DDMIN_MAP_JSON_SCHEMA_VERSION: u32 = 1;

const fn root_domain_label(domain: RootDomain) -> &'static str {
    match domain {
        RootDomain::State => "state",
        RootDomain::Contact => "contact",
        RootDomain::Trace => "trace",
        RootDomain::Verify => "verify",
    }
}

const fn lacuna_label(lacuna: Lacuna) -> &'static str {
    match lacuna {
        Lacuna::Unobserved => "unobserved",
        Lacuna::Interior => "interior",
        Lacuna::Exterior => "exterior",
        Lacuna::Undefined => "undefined",
    }
}

const fn shadow_status_label(status: ShadowStatus) -> &'static str {
    match status {
        ShadowStatus::Skip => "skip",
        ShadowStatus::Nominal => "nominal",
        ShadowStatus::Evaluated => "evaluated",
        ShadowStatus::Undefined => "undefined",
    }
}

const fn provenance_status_label(status: TraceProvenanceStatus) -> &'static str {
    match status {
        TraceProvenanceStatus::Valid => "valid",
        TraceProvenanceStatus::Disabled => "disabled",
        TraceProvenanceStatus::ProtectedViolation => "protected_violation",
        TraceProvenanceStatus::BaseDrift => "base_drift",
    }
}

fn node_is_visible(graph: &TopologyGraph, sid: SpaceId, scope: TelemetryScope) -> bool {
    let Some(node) = graph.node(sid) else {
        return false;
    };
    scope == TelemetryScope::LocalInclusive
        || is_space_public_eligible(
            node.is_local_only,
            node.transitive_tags,
            node.transitive_restrict,
        )
}

fn sanitize_cell_for_scope(
    graph: &TopologyGraph,
    cell: FirstDivergenceCell,
    scope: TelemetryScope,
) -> Option<FirstDivergenceCell> {
    if !node_is_visible(graph, SpaceId(cell.space_id), scope) {
        return None;
    }
    let mut sanitized = cell;
    if scope == TelemetryScope::PublicOnly
        && sanitized.diverged_parent_slot <= 3
        && !node_is_visible(graph, SpaceId(sanitized.diverged_parent_id), scope)
    {
        sanitized.diverged_parent_slot = TRACE_NO_SLOT;
        sanitized.diverged_parent_id = 0;
    }
    Some(sanitized)
}

use crate::runtime::RuntimeError;
use crate::telemetry_map::{TelemetryScope, is_space_public_eligible};
use crate::topology_graph::{SpaceId, TopologyGraph};
use crate::verify::{
    DerivationStep, FirstDivergenceCell, Level1ReplayStep, SimulationReport, VerifyError,
    decode_and_verify_segment_chain, escape_json, replay_level1_steps_internal,
    replay_step_segments_continuous,
};

/// Hard upper bound on input events accepted by bounded single-run `ddmin --map`.
pub const MAX_DDMIN_STEPS: usize = 256;

/// Hard upper bound on chained segments accepted by two-level `ddmin` (`64 * 256 = 16,384` steps).
pub const MAX_DDMIN_SEGMENTS: usize = 64;

/// Hard upper bound on predicate evaluations performed by bounded `ddmin` shrinking.
pub const MAX_DDMIN_EVALUATIONS: usize = 256;

/// Bounded single-run `ddmin` shrinking report with anti-DoS truncation telemetry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DdminRunReport<E> {
    /// Original event slice length (after capping to `max_steps`).
    pub original_len: usize,
    /// Minimized reproducing subsequence.
    pub minimal_events: Vec<E>,
    /// Total predicate probes executed during shrinking.
    pub probes_executed: u32,
    /// `true` iff shrinking stopped early because `max_steps` or `max_evals` ceiling was hit.
    pub truncated: bool,
}

/// Classical bounded Delta-Debugging (`ddmin`) shrinker returning full anti-DoS probe telemetry
/// (`probes_executed`, `truncated`).
#[must_use]
pub fn ddmin_minimize_bounded<E: Clone, F>(
    events: &[E],
    max_steps: usize,
    max_evals: usize,
    mut fails: F,
) -> DdminRunReport<E>
where
    F: FnMut(&[E]) -> bool,
{
    let step_cap = max_steps.min(MAX_DDMIN_STEPS);
    let step_truncated = events.len() > step_cap;
    let capped = &events[..events.len().min(step_cap)];
    let mut current: Vec<E> = capped.to_vec();
    if current.len() <= 1 || max_evals == 0 {
        return DdminRunReport {
            original_len: capped.len(),
            minimal_events: current,
            probes_executed: 0,
            truncated: step_truncated || (capped.len() > 1 && max_evals == 0),
        };
    }

    let mut evals = 0usize;
    let mut n = 2usize;
    let mut converged = false;

    while current.len() >= 2 && evals < max_evals {
        let len = current.len();
        let chunk_size = len.div_ceil(n);
        let chunk_count = len.div_ceil(chunk_size);
        let mut reduced = false;

        // Pass 1: try each individual chunk.
        let mut start = 0usize;
        while start < len && evals < max_evals {
            let end = (start + chunk_size).min(len);
            let candidate = &current[start..end];
            if !candidate.is_empty() && candidate.len() < len {
                evals += 1;
                if fails(candidate) {
                    current = candidate.to_vec();
                    n = 2;
                    reduced = true;
                    break;
                }
            }
            start = end;
        }
        if reduced {
            continue;
        }
        if start < len {
            break;
        }

        // Pass 2: try each complement (removing one chunk). When `chunk_count <= 2` (including
        // `n == 2` and ceiling-rounded 2-chunk splits like `len == 4, n == 3`), the complements
        // are identical to Pass 1's individual chunks in reverse order, so skip to avoid
        // redundant duplicate probes while preserving 1-minimality.
        if chunk_count > 2 {
            start = 0;
            while start < len && evals < max_evals {
                let end = (start + chunk_size).min(len);
                let mut complement = Vec::with_capacity(len.saturating_sub(end - start));
                complement.extend_from_slice(&current[..start]);
                complement.extend_from_slice(&current[end..]);
                if !complement.is_empty() && complement.len() < len {
                    evals += 1;
                    if fails(&complement) {
                        current = complement;
                        n = n.saturating_sub(1).max(2);
                        reduced = true;
                        break;
                    }
                }
                start = end;
            }
            if reduced {
                continue;
            }
            if start < len {
                break;
            }
        }

        if n >= len {
            converged = true;
            break;
        }
        n = (n.saturating_mul(2)).min(len);
    }

    if current.len() <= 1 {
        converged = true;
    }

    DdminRunReport {
        original_len: capped.len(),
        minimal_events: current,
        probes_executed: evals.min(u32::MAX as usize) as u32,
        truncated: step_truncated || !converged,
    }
}

/// Classical bounded Delta-Debugging (`ddmin`) shrinker returning `(minimized_events, evals)`.
#[must_use]
pub fn ddmin_minimize<E: Clone, F>(events: &[E], max_evals: usize, fails: F) -> (Vec<E>, usize)
where
    F: FnMut(&[E]) -> bool,
{
    let rep = ddmin_minimize_bounded(events, MAX_DDMIN_STEPS, max_evals, fails);
    (rep.minimal_events, rep.probes_executed as usize)
}

/// Runs bounded single-run `ddmin` shrinking directly over a decoded Level-1 trace bundle
/// (supporting both single-space `0x0402` and width-4 `PublicShadow` `0x0403` turns without
/// breaking `step_index` linkage).
///
/// Each probe replays the candidate [`Level1ReplayStep`] subsequence on a fresh isolated
/// [`crate::Runtime`] and evaluates `predicate(&replayed_records, &derivations)`.
///
/// # Errors
/// Returns [`VerifyError`] on empty ingress, topology CRC32 mismatch, or malformed `0x0402`<->
/// `0x0403` pairing.
pub fn ddmin_minimize_level1_trace<F>(
    bp: &GraphBlueprint,
    bundle: &Level1ShadowTraceBundle,
    max_evals: usize,
    mut predicate: F,
) -> Result<DdminRunReport<Level1ReplayStep>, VerifyError>
where
    F: FnMut(&[ShadowTraceRecord], &[DerivationStep]) -> bool,
{
    if bundle.base.ingress.is_empty() {
        return Err(VerifyError::EmptyIngress);
    }
    let graph = TopologyGraph::from_blueprint(bp).map_err(RuntimeError::from)?;
    let observed_crc = graph.public_base_crc32();
    if bundle.base.public_base_crc32 != observed_crc {
        return Err(VerifyError::TopologyBaseMismatch {
            expected_crc32: bundle.base.public_base_crc32,
            observed_crc32: observed_crc,
        });
    }
    let steps = Level1ReplayStep::from_bundle(bundle)?;
    let decay_unit = crate::clock::DecayUnitSec::new(bundle.decay_unit_sec);
    Ok(ddmin_minimize_bounded(
        &steps,
        MAX_DDMIN_STEPS,
        max_evals.min(MAX_DDMIN_EVALUATIONS),
        |sub| match replay_level1_steps_internal(bp, sub, decay_unit) {
            Ok((records, derivations)) => predicate(&records, &derivations),
            Err(_) => false,
        },
    ))
}

/// Report emitted by two-level chained-segment `ddmin` shrinking ([`ddmin_minimize_level1_segments`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TwoLevelDdminReport {
    /// Total number of chained segments supplied before Stage 1 coarse shrinking.
    pub original_segment_count: usize,
    /// Total number of steps across all supplied segments before shrinking.
    pub original_total_steps: usize,
    /// Stage 1 minimal failing segment indices (subset of `0..original_segment_count`).
    pub minimal_segment_indices: Vec<usize>,
    /// Stage 2 fine-minimized failing [`Level1ReplayStep`] sequence (`1`-minimal within the
    /// failing segment window).
    pub minimal_steps: Vec<Level1ReplayStep>,
    /// Predicate probes executed during Stage 1 coarse segment shrinking.
    pub stage1_probes: u32,
    /// Predicate probes executed during Stage 2 fine step shrinking.
    pub stage2_probes: u32,
    /// `true` iff either Stage 1 or Stage 2 hit its evaluation or size ceiling before converging.
    pub truncated: bool,
}

/// Runs two-level bounded `ddmin` shrinking over hash-chained 256-slot Level-1 segments so
/// failures occurring beyond `MAX_DDMIN_STEPS = 256` (e.g., at step `600` inside a `1,024`-turn
/// trace) shrink cleanly to a `1`-minimal reproducing step sequence:
/// 1. **Stage 1 (Coarse Segment Shrinking)**: shrinks segment indices `0..segments.len()`
///    (up to `MAX_DDMIN_SEGMENTS = 64`) to the minimal failing segment subset.
/// 2. **Stage 2 (Fine Step Shrinking)**: shrinks the steps inside the failing segment window
///    (`<= 256` steps) to a `1`-minimal [`Level1ReplayStep`] sequence using `lru_capacity`.
///
/// # Errors
/// Returns [`VerifyError`] if segment decoding, hash-chain continuity, topology CRC32, or
/// `lru_capacity` validation fails.
pub fn ddmin_minimize_level1_segments<F>(
    bp: &GraphBlueprint,
    segments: &[&[u8]],
    lru_capacity: usize,
    max_evals_per_stage: usize,
    digest_port: &dyn DigestPort,
    mut predicate: F,
) -> Result<TwoLevelDdminReport, VerifyError>
where
    F: FnMut(&[ShadowTraceRecord], &[DerivationStep]) -> bool,
{
    if lru_capacity == 0 {
        return Err(VerifyError::SegmentChainBroken);
    }
    let (_crc, decay_unit, decoded) = decode_and_verify_segment_chain(bp, segments, digest_port)?;
    let original_segment_count = decoded.len();
    let original_total_steps: usize = decoded.iter().map(|s| s.steps.len()).sum();
    let eval_cap = max_evals_per_stage.min(MAX_DDMIN_EVALUATIONS);

    let seg_indices: Vec<usize> = (0..original_segment_count).collect();
    let stage1 = ddmin_minimize_bounded(
        &seg_indices,
        MAX_DDMIN_SEGMENTS,
        eval_cap,
        |candidate_indices| {
            let slices: Vec<&[Level1ReplayStep]> = candidate_indices
                .iter()
                .map(|&idx| decoded[idx].steps.as_slice())
                .collect();
            match replay_step_segments_continuous(bp, &slices, decay_unit, lru_capacity) {
                Ok((records, derivations)) => predicate(&records, &derivations),
                Err(_) => false,
            }
        },
    );

    let minimal_segment_indices = stage1.minimal_events;
    let combined_len: usize = minimal_segment_indices
        .iter()
        .map(|&idx| decoded[idx].steps.len())
        .sum();

    let (minimal_steps, stage2_probes, stage2_truncated) = if combined_len <= MAX_DDMIN_STEPS {
        let mut combined_steps = Vec::with_capacity(combined_len);
        for &idx in &minimal_segment_indices {
            combined_steps.extend_from_slice(&decoded[idx].steps);
        }
        let stage2 = ddmin_minimize_bounded(&combined_steps, MAX_DDMIN_STEPS, eval_cap, |sub| {
            let slices = [sub];
            match replay_step_segments_continuous(bp, &slices, decay_unit, lru_capacity) {
                Ok((records, derivations)) => predicate(&records, &derivations),
                Err(_) => false,
            }
        });
        (
            stage2.minimal_events,
            stage2.probes_executed,
            stage2.truncated,
        )
    } else {
        // Multi-segment cross-dependency exceeding 256 total steps: hold prefix segments fixed
        // and shrink the final failing segment's <= 256 steps.
        let (&tail_idx, prefix_indices) = minimal_segment_indices
            .split_last()
            .ok_or(VerifyError::EmptyIngress)?;
        let tail_steps = &decoded[tail_idx].steps;
        let stage2 = ddmin_minimize_bounded(tail_steps, MAX_DDMIN_STEPS, eval_cap, |sub_tail| {
            let mut slices: Vec<&[Level1ReplayStep]> = Vec::with_capacity(prefix_indices.len() + 1);
            for &idx in prefix_indices {
                slices.push(decoded[idx].steps.as_slice());
            }
            slices.push(sub_tail);
            match replay_step_segments_continuous(bp, &slices, decay_unit, lru_capacity) {
                Ok((records, derivations)) => predicate(&records, &derivations),
                Err(_) => false,
            }
        });
        let mut full_minimal = Vec::new();
        for &idx in prefix_indices {
            full_minimal.extend_from_slice(&decoded[idx].steps);
        }
        full_minimal.extend(stage2.minimal_events);
        (full_minimal, stage2.probes_executed, stage2.truncated)
    };

    Ok(TwoLevelDdminReport {
        original_segment_count,
        original_total_steps,
        minimal_segment_indices,
        minimal_steps,
        stage1_probes: stage1.probes_executed,
        stage2_probes,
        truncated: stage1.truncated || stage2_truncated,
    })
}

fn write_first_divergence_json(out: &mut String, cell: &FirstDivergenceCell, indent: &str) {
    out.push_str("{\n");
    let _ = writeln!(out, "{indent}  \"step_index\": {},", cell.step_index);
    let _ = writeln!(out, "{indent}  \"space_id\": {},", cell.space_id);
    let _ = writeln!(
        out,
        "{indent}  \"domain\": \"{}\",",
        root_domain_label(cell.domain)
    );
    let _ = writeln!(out, "{indent}  \"layer_depth\": {},", cell.layer_depth);
    let _ = writeln!(out, "{indent}  \"epoch_delta\": {},", cell.epoch_delta);
    let _ = writeln!(
        out,
        "{indent}  \"expected_lacuna\": \"{}\",",
        lacuna_label(cell.expected_lacuna)
    );
    let _ = writeln!(
        out,
        "{indent}  \"observed_lacuna\": \"{}\",",
        lacuna_label(cell.observed_lacuna)
    );
    let _ = writeln!(
        out,
        "{indent}  \"shadow_status\": \"{}\",",
        shadow_status_label(cell.shadow_status)
    );
    let _ = writeln!(
        out,
        "{indent}  \"trace_flags\": \"0x{:02x}\",",
        cell.trace_flags
    );
    let _ = writeln!(
        out,
        "{indent}  \"primary_facet\": \"{}\",",
        cell.primary_facet.root_label()
    );
    let _ = writeln!(
        out,
        "{indent}  \"primary_facet_raw\": \"0x{:02x}\",",
        cell.primary_facet.raw()
    );
    let _ = writeln!(
        out,
        "{indent}  \"facet_mask\": \"0x{:02x}\",",
        cell.facet_mask
    );
    let _ = writeln!(
        out,
        "{indent}  \"why_rejected_mask\": \"0x{:02x}\",",
        cell.why_rejected_mask
    );
    let _ = writeln!(
        out,
        "{indent}  \"provenance_status\": \"{}\",",
        provenance_status_label(cell.provenance_status)
    );
    if cell.diverged_parent_slot <= 3 {
        let _ = writeln!(
            out,
            "{indent}  \"diverged_parent_slot\": {},",
            cell.diverged_parent_slot
        );
        let _ = writeln!(
            out,
            "{indent}  \"diverged_parent_id\": {}",
            cell.diverged_parent_id
        );
    } else {
        let _ = writeln!(out, "{indent}  \"diverged_parent_slot\": null,");
        let _ = writeln!(out, "{indent}  \"diverged_parent_id\": null");
    }
    let _ = write!(out, "{indent}}}");
}

/// Renders structured `ddmin --map` coordinate JSON v1 (`0` external JSON crates, `0 B` host
/// paths, `0`-bit confined non-interference under [`TelemetryScope::PublicOnly`]).
#[must_use]
pub fn format_ddmin_map_json(
    label: &str,
    graph: &TopologyGraph,
    report: &SimulationReport,
    scope: TelemetryScope,
) -> String {
    let visible_cell = report
        .first_divergence_cell
        .and_then(|c| sanitize_cell_for_scope(graph, c, scope));
    let visible_minimal: Vec<_> = report
        .minimal_counterexample
        .iter()
        .copied()
        .filter(|ev| {
            scope == TelemetryScope::LocalInclusive
                || (ev.kind.is_public_baseline()
                    && node_is_visible(graph, SpaceId(ev.space_index as u32), scope))
        })
        .collect();
    let (visible_passed, visible_steps, visible_orig_len, visible_probes, visible_truncated) =
        match scope {
            TelemetryScope::LocalInclusive => (
                report.passed,
                report.steps_executed,
                report.original_trace_len,
                report.ddmin_evaluations,
                report.ddmin_truncated,
            ),
            TelemetryScope::PublicOnly => {
                // Strictly derive all emitted telemetry from public-visible events and cells so
                // confined-space ddmin probe counts and truncation flags leak 0 bits.
                let has_public_failure = visible_cell.is_some() || !visible_minimal.is_empty();
                (
                    report.passed || !has_public_failure,
                    report.public_steps_executed,
                    report.public_steps_executed,
                    0,
                    false,
                )
            }
        };

    let mut out = String::with_capacity(1024);
    out.push_str("{\n");
    let _ = writeln!(
        out,
        "  \"schema_version\": {},",
        DDMIN_MAP_JSON_SCHEMA_VERSION
    );
    let _ = writeln!(out, "  \"run_mode\": \"single\",");
    let _ = writeln!(out, "  \"target\": \"{}\",", escape_json(label));
    let _ = writeln!(out, "  \"passed\": {visible_passed},");
    let _ = writeln!(
        out,
        "  \"public_base_crc32\": \"0x{:08x}\",",
        report.public_base_crc32
    );
    let _ = writeln!(
        out,
        "  \"scope\": \"{}\",",
        match scope {
            TelemetryScope::PublicOnly => "public_only",
            TelemetryScope::LocalInclusive => "local_inclusive",
        }
    );
    let _ = writeln!(out, "  \"steps_executed\": {visible_steps},");
    let _ = writeln!(out, "  \"ddmin\": {{");
    let _ = writeln!(out, "    \"original_len\": {visible_orig_len},");
    let _ = writeln!(out, "    \"minimal_len\": {},", visible_minimal.len());
    let _ = writeln!(out, "    \"probes_executed\": {visible_probes},");
    let _ = writeln!(out, "    \"truncated\": {visible_truncated},");
    out.push_str("    \"minimal_events\": [");
    if !visible_minimal.is_empty() {
        out.push('\n');
        for (i, ev) in visible_minimal.iter().enumerate() {
            let comma = if i + 1 < visible_minimal.len() {
                ","
            } else {
                ""
            };
            let _ = writeln!(
                out,
                "      {{\"step_index\": {}, \"space_id\": {}, \"kind\": \"{}\", \
                 \"conflict_q7\": {}}}{comma}",
                ev.step_index,
                ev.space_index,
                ev.kind.as_str(),
                ev.conflict_q7,
            );
        }
        out.push_str("    ]\n");
    } else {
        out.push_str("]\n");
    }
    out.push_str("  },\n");

    match visible_cell {
        Some(ref cell) => {
            out.push_str("  \"first_divergence_cell\": ");
            write_first_divergence_json(&mut out, cell, "  ");
            out.push_str(",\n");
        }
        None => out.push_str("  \"first_divergence_cell\": null,\n"),
    }

    let mut visible_nodes: Vec<usize> = Vec::new();
    for idx in 0..graph.len() {
        let sid = SpaceId(idx as u32);
        if node_is_visible(graph, sid, scope) {
            visible_nodes.push(idx);
        }
    }

    out.push_str("  \"nodes\": [");
    if !visible_nodes.is_empty() {
        out.push('\n');
        for (pos, &idx) in visible_nodes.iter().enumerate() {
            let sid = SpaceId(idx as u32);
            if let Some(node) = graph.node(sid) {
                let name = graph.name(sid).unwrap_or("space");
                let zone = if node.is_local_only {
                    "confined"
                } else {
                    "public"
                };
                let parents_json: Vec<String> = graph
                    .parents(sid)
                    .iter()
                    .zip(graph.parent_ports(sid))
                    .filter(|(p, _)| node_is_visible(graph, **p, scope))
                    .map(|(p, port)| format!("{{\"space_id\": {}, \"port\": {port}}}", p.0))
                    .collect();
                let comma = if pos + 1 < visible_nodes.len() {
                    ","
                } else {
                    ""
                };
                let _ = writeln!(
                    out,
                    "    {{\"space_id\": {}, \"name\": \"{}\", \"domain\": \"{}\", \
                     \"layer_depth\": {}, \"zone\": \"{zone}\", \"parents\": [{}], \
                     \"required_parent_mask\": \"0x{:02x}\"}}{comma}",
                    idx,
                    escape_json(name),
                    root_domain_label(node.root_domain),
                    node.depth,
                    parents_json.join(", "),
                    graph.required_parent_mask(sid),
                );
            }
        }
        out.push_str("  ]\n");
    } else {
        out.push_str("]\n");
    }
    out.push('}');
    out
}

fn mermaid_safe_label(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.') {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    out
}

/// Renders a layered Mermaid (`flowchart TD`) verification map with terminal summary header,
/// highlighting [`FirstDivergenceCell`] and `ProvenancePin4` parent-conflict edges while strictly
/// omitting confined nodes under [`TelemetryScope::PublicOnly`].
#[must_use]
pub fn format_ddmin_map_mermaid(
    graph: &TopologyGraph,
    report: &SimulationReport,
    scope: TelemetryScope,
) -> String {
    let mut out = String::with_capacity(512);
    let visible_cell = report
        .first_divergence_cell
        .and_then(|c| sanitize_cell_for_scope(graph, c, scope));
    let visible_minimal_len = report
        .minimal_counterexample
        .iter()
        .filter(|ev| {
            scope == TelemetryScope::LocalInclusive
                || (ev.kind.is_public_baseline()
                    && node_is_visible(graph, SpaceId(ev.space_index as u32), scope))
        })
        .count();
    let (visible_passed, visible_orig_len, visible_probes, visible_truncated) = match scope {
        TelemetryScope::LocalInclusive => (
            report.passed,
            report.original_trace_len,
            report.ddmin_evaluations,
            report.ddmin_truncated,
        ),
        TelemetryScope::PublicOnly => {
            // Strictly omit combined ddmin probe counts and truncation flags under PublicOnly
            // so confined-space presence leaks 0 bits.
            let has_pub_fail = visible_cell.is_some() || visible_minimal_len > 0;
            (
                report.passed || !has_pub_fail,
                report.public_steps_executed,
                0,
                false,
            )
        }
    };

    out.push_str("flowchart TD\n");
    let _ = writeln!(
        out,
        "    %% verify_map passed={visible_passed} public_base_crc32=0x{:08X} \
         ddmin={visible_minimal_len}/{visible_orig_len} probes={visible_probes} \
         truncated={visible_truncated}",
        report.public_base_crc32,
    );

    let mut visible = vec![false; graph.len()];
    for (idx, vis) in visible.iter_mut().enumerate() {
        let sid = SpaceId(idx as u32);
        if let Some(node) = graph.node(sid) {
            let is_pub = is_space_public_eligible(
                node.is_local_only,
                node.transitive_tags,
                node.transitive_restrict,
            );
            if scope == TelemetryScope::LocalInclusive || is_pub {
                *vis = true;
                let safe_name = mermaid_safe_label(graph.name(sid).unwrap_or("space"));
                let marker = if visible_cell.is_some_and(|c| c.space_id == idx as u32) {
                    " [FIRST_DIVERGENCE]"
                } else {
                    ""
                };
                let _ = writeln!(
                    out,
                    "    S{idx}[\"S{idx} {safe_name} ({} d={}){marker}\"]",
                    root_domain_label(node.root_domain),
                    node.depth,
                );
            }
        }
    }

    for (idx, &is_vis) in visible.iter().enumerate() {
        if !is_vis {
            continue;
        }
        let sid = SpaceId(idx as u32);
        let req_mask = graph.required_parent_mask(sid);
        for (slot, (&pid, &port)) in graph
            .parents(sid)
            .iter()
            .zip(graph.parent_ports(sid))
            .enumerate()
        {
            let p_idx = pid.0 as usize;
            if p_idx >= visible.len() || !visible[p_idx] {
                continue;
            }
            let is_conflict_edge = visible_cell.is_some_and(|c| {
                c.space_id == idx as u32
                    && c.diverged_parent_slot != TRACE_NO_SLOT
                    && usize::from(c.diverged_parent_slot) == slot
                    && c.diverged_parent_id == pid.0
            });
            if is_conflict_edge {
                let _ = writeln!(
                    out,
                    "    S{p_idx} -.->|\"PROVENANCE_CONFLICT slot={slot} port={port}\"| S{idx}"
                );
            } else if ((req_mask >> slot) & 1) != 0 {
                let _ = writeln!(out, "    S{p_idx} ==>|\"req p{port}\"| S{idx}");
            } else {
                let _ = writeln!(out, "    S{p_idx} -->|\"p{port}\"| S{idx}");
            }
        }
    }

    if let Some(cell) = visible_cell {
        let _ = writeln!(
            out,
            "    classDef divergence fill:#fdd,stroke:#b00,stroke-width:2px"
        );
        let _ = writeln!(out, "    class S{} divergence", cell.space_id);
        let _ = writeln!(
            out,
            "    %% first_divergence step={} space=S{} domain={} depth={} provenance={} \
             parent_slot={} parent_id={}",
            cell.step_index,
            cell.space_id,
            root_domain_label(cell.domain),
            cell.layer_depth,
            provenance_status_label(cell.provenance_status),
            cell.diverged_parent_slot,
            cell.diverged_parent_id,
        );
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ddmin_minimize_bounded_marks_truncated_when_max_evals_exhausts_mid_pass() {
        // Exhausting max_evals during Pass 1 while n == len must report truncated = true.
        let rep1 = ddmin_minimize_bounded(&[1u32, 2], 16, 1, |sub| sub.contains(&2));
        assert_eq!(rep1.minimal_events, vec![1, 2]);
        assert_eq!(rep1.probes_executed, 1);
        assert!(rep1.truncated);

        // Exhausting max_evals mid-Pass 2 while n == len on a 3-element slice (n=2 uses 2 Pass-1
        // probes; n=3 uses 3 Pass-1 probes + 1 Pass-2 probe before hitting max_evals=6) must
        // report truncated = true.
        let rep2 = ddmin_minimize_bounded(&[1u32, 2, 3], 16, 6, |sub| sub.len() == 3);
        assert_eq!(rep2.minimal_events, vec![1, 2, 3]);
        assert_eq!(rep2.probes_executed, 6);
        assert!(rep2.truncated);

        // On a 2-element slice, n == 2 skips duplicate Pass-2 complements and converges in 2 probes.
        let rep3 = ddmin_minimize_bounded(&[1u32, 2], 16, 2, |sub| sub.len() == 2);
        assert_eq!(rep3.minimal_events, vec![1, 2]);
        assert_eq!(rep3.probes_executed, 2);
        assert!(!rep3.truncated);

        // Completing both Pass 1 and Pass 2 at exact budget boundary on 3 elements (2 + 3 + 3 = 8)
        // genuinely converges.
        let rep3_full = ddmin_minimize_bounded(&[1u32, 2, 3], 16, 8, |sub| sub.len() == 3);
        assert_eq!(rep3_full.minimal_events, vec![1, 2, 3]);
        assert_eq!(rep3_full.probes_executed, 8);
        assert!(!rep3_full.truncated);

        // Exhausting max_evals on a 4-element slice before reaching n == len reports truncated.
        let rep4 = ddmin_minimize_bounded(&[1u32, 2, 3, 4], 16, 2, |sub| sub.contains(&4));
        assert!(rep4.truncated);
        assert_eq!(rep4.probes_executed, 2);
    }

    #[test]
    fn ddmin_minimize_bounded_skips_duplicate_two_chunk_complements_and_preserves_1_minimality() {
        // 1. Exact n == 2 probe sequence on len == 2: strictly [[1], [2]], zero duplicates.
        let mut seen_two: Vec<Vec<u32>> = Vec::new();
        let rep_two = ddmin_minimize_bounded(&[1u32, 2], 16, 64, |sub| {
            seen_two.push(sub.to_vec());
            sub.contains(&1) && sub.contains(&2)
        });
        assert_eq!(rep_two.minimal_events, vec![1, 2]);
        assert_eq!(rep_two.probes_executed, 2);
        assert!(!rep_two.truncated);
        assert_eq!(seen_two, vec![vec![1], vec![2]]);

        // 2. Exact n == 2 + n == 4 probe sequence on len == 4 when all 4 elements are required:
        //    zero duplicate probes anywhere in the run.
        let mut seen_four: Vec<Vec<u32>> = Vec::new();
        let rep_four = ddmin_minimize_bounded(&[1u32, 2, 3, 4], 16, 64, |sub| {
            seen_four.push(sub.to_vec());
            sub.len() == 4
        });
        assert_eq!(rep_four.minimal_events, vec![1, 2, 3, 4]);
        assert!(!rep_four.truncated);
        for (i, probe) in seen_four.iter().enumerate() {
            assert!(
                !seen_four[..i].contains(probe),
                "duplicate probe {probe:?} found in trace {seen_four:?}"
            );
        }

        // 3. Exhaustive 1-minimality across lengths 2..=12 for every pair and triple witness.
        for len in 2usize..=12 {
            let input: Vec<u32> = (0..len as u32).collect();
            for a in 0..len as u32 {
                for b in (a + 1)..len as u32 {
                    let rep = ddmin_minimize_bounded(&input, 64, 256, |sub| {
                        sub.contains(&a) && sub.contains(&b)
                    });
                    assert!(!rep.truncated);
                    assert_eq!(rep.minimal_events, vec![a, b]);
                }
            }
        }
        // Verify 3-element interaction requiring Pass 2 complement reductions (len = 9).
        let input9: Vec<u32> = (0..9).collect();
        let rep3 = ddmin_minimize_bounded(&input9, 64, 256, |sub| {
            sub.contains(&1) && sub.contains(&4) && sub.contains(&8)
        });
        assert!(!rep3.truncated);
        assert_eq!(rep3.minimal_events, vec![1, 4, 8]);
        // Confirm strict 1-minimality: removing any single element clears the failure.
        for idx in 0..rep3.minimal_events.len() {
            let mut reduced = rep3.minimal_events.clone();
            reduced.remove(idx);
            assert!(!(reduced.contains(&1) && reduced.contains(&4) && reduced.contains(&8)));
        }
    }
}
