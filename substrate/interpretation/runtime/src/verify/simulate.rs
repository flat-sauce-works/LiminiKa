// name: substrate/interpretation/runtime/src/verify/simulate.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure in-memory bounded simulation verifier, `.lmnkp` public-seal checker, and bounded
//! Delta-Debugging (`ddmin`) counterexample minimizer (`0 unsafe`, `0 float`, `0 std::fs`,
//! `0` direct `liminika-spec`, `0 platform/*`, WASM-compatible).

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::sync::Arc;

use liminika_codec::{
    ARCHIVE_ENTRY_HASH, ARCHIVE_ENTRY_SIGNATURE, EXT_CACHE, EXT_LOCAL_STATE, GraphBlueprint,
    LMNKP_ENTRY_SOURCE, LmnkPackageError, RootDomain, SpecCompileError, TRACE_NO_SLOT,
    TraceProvenanceStatus, VerifiedPackage, compile_lmnk_source_to_audited_blueprint,
    default_runtime_bounds, default_runtime_residual,
};
use liminika_liminal::{Lacuna, ShadowStatus};

use crate::clock::{DecayUnitSec, WallClockSec};
use crate::runtime::{Runtime, RuntimeError, SimulationProbe};
use crate::state_store::NoopStateStore;
use crate::telemetry::AxisTelemetrySource;
use crate::telemetry_map::MapFilter;
use crate::topology_graph::{SpaceId, TopologyGraph};
use crate::verify::{
    DerivationStep, FirstDivergenceCell, MAX_DDMIN_EVALUATIONS, MAX_DDMIN_STEPS,
    ddmin_minimize_bounded, first_divergence_from_trace,
};

/// Default number of bounded simulation events executed by `liminika verify --simulate`.
pub const DEFAULT_SIMULATION_STEPS: usize = 16;

/// Hard upper bound on simulation events accepted by `liminika verify --simulate`.
pub const MAX_SIMULATION_STEPS: usize = MAX_DDMIN_STEPS;

/// Hard upper bound on spaces permitted inside a single in-memory simulation run.
pub const MAX_SIMULATION_SPACES: usize = 256;

const SIM_ORIGIN_UNIX_SEC: u64 = 1_770_000_000;
const SIM_LRU_CAPACITY: usize = 32;

/// Deterministic static host telemetry source used during pure in-memory simulation.
struct SimTelemetrySource([u16; 2]);

impl AxisTelemetrySource for SimTelemetrySource {
    fn sample_q15(&self) -> [u16; 2] {
        self.0
    }

    fn faults(&self) -> [bool; 2] {
        [false, false]
    }
}

/// Action kind executed by one deterministic simulation event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimEventKind {
    /// Nominal public step on a portable space (zero conflict, read-only).
    PublicNominal,
    /// Elevated-tension public step on a portable space (read-only).
    PublicTension,
    /// Public egress step on a portable space (without secret tags).
    PublicEgress,
    /// Confined step on a `local_only` space.
    LocalConfined,
    /// Adversarial secret-plus-egress attempt probing fail-closed egress veto.
    SecretEgressProbe,
    /// Bounded `local_only` ephemeral overlay spawn, step, and zero-residue scrub.
    LocalOverlayProbe,
}

impl SimEventKind {
    /// Stable lowercase identifier emitted in text and JSON counterexample reports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PublicNominal => "public_nominal",
            Self::PublicTension => "public_tension",
            Self::PublicEgress => "public_egress",
            Self::LocalConfined => "local_confined",
            Self::SecretEgressProbe => "secret_egress_probe",
            Self::LocalOverlayProbe => "local_overlay_probe",
        }
    }

    /// Returns `true` when this event executes strictly on the public baseline plane.
    #[must_use]
    pub const fn is_public_baseline(self) -> bool {
        matches!(
            self,
            Self::PublicNominal | Self::PublicTension | Self::PublicEgress
        )
    }
}

/// One deterministic event in a bounded simulation trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimEvent {
    /// Zero-based sequence index in the original generated schedule.
    pub step_index: usize,
    /// Target space index inside the compiled [`TopologyGraph`].
    pub space_index: usize,
    /// Event action kind.
    pub kind: SimEventKind,
    /// Optional conflict intensity in Q0.7 (`0..=127`).
    pub conflict_q7: u8,
}

/// Structured category of a simulation or public-seal violation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimulationViolationKind {
    /// Egress was unexpectedly authorized under secret or `local_only` taint.
    SecretEgressAuthorized,
    /// `PublicOnly` whole-view telemetry or Mermaid output diverged under local/secret activity.
    PublicViewInterference,
    /// `Lv.1` raised `PULSE_FLAG_FAULT` during a focus or unfolded child step.
    KernelFault,
    /// An ephemeral `local_only` overlay failed lifecycle execution or left transient residue.
    OverlayResidue,
    /// A `.lmnkp` distribution package failed the public-seal contamination check.
    PublicSealContamination,
    /// Space count exceeded the bounded simulation cap or runtime initialization/stepping failed.
    RuntimeError,
}

impl SimulationViolationKind {
    /// Stable lowercase identifier emitted in text and JSON reports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SecretEgressAuthorized => "secret_egress_authorized",
            Self::PublicViewInterference => "public_view_interference",
            Self::KernelFault => "kernel_fault",
            Self::OverlayResidue => "overlay_residue",
            Self::PublicSealContamination => "public_seal_contamination",
            Self::RuntimeError => "runtime_error",
        }
    }
}

/// Detailed violation captured during bounded simulation or public-seal inspection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimulationViolation {
    /// Violation classification.
    pub kind: SimulationViolationKind,
    /// Offending space index when attributable to a specific space.
    pub space_index: Option<usize>,
    /// Concise human-readable diagnostic summary (free of secret payloads).
    pub detail: String,
}

/// Outcome of the `.lmnkp` distribution public-seal audit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicSealReport {
    /// `true` when zero `local_only` spaces, zero secret tags, zero local/overlay residue, and
    /// zero host absolute path fragments were detected.
    pub passed: bool,
    /// Number of archive entries audited.
    pub checked_entries: usize,
    /// First contamination diagnostic when `passed == false`.
    pub violation: Option<String>,
}

/// Complete deterministic report emitted by bounded in-memory verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimulationReport {
    /// `true` when all simulation invariants and any applicable public-seal checks passed.
    pub passed: bool,
    /// Number of simulation events evaluated in the full schedule.
    pub steps_executed: usize,
    /// Number of strictly public-eligible baseline events evaluated (isolated from confined steps).
    pub public_steps_executed: usize,
    /// Total compiled spaces in the graph.
    pub spaces_total: usize,
    /// Count of portable (public) spaces.
    pub public_spaces: usize,
    /// Count of statically `local_only` spaces.
    pub local_spaces: usize,
    /// Immutable `public_base_crc32` fingerprint of the compiled graph.
    pub public_base_crc32: u32,
    /// Count of adversarial secret-plus-egress probes executed.
    pub secret_egress_probes: usize,
    /// Count of adversarial secret-plus-egress probes blocked fail-closed.
    pub secret_egress_blocked: usize,
    /// Count of bounded `local_only` ephemeral overlay probes that passed with zero residue.
    pub overlay_probes_passed: usize,
    /// Optional `.lmnkp` public-seal audit summary (`Some` for `.lmnkp`, `None` for `.lmnk`).
    pub public_seal: Option<PublicSealReport>,
    /// First violation discovered, if any.
    pub violation: Option<SimulationViolation>,
    /// Exact first-divergence coordinate when a violation occurred (`None` when `passed == true`).
    pub first_divergence_cell: Option<FirstDivergenceCell>,
    /// Dynamic macro derivation steps captured during the full simulation run.
    pub derivations: Vec<DerivationStep>,
    /// Length of the original trace prior to `ddmin` shrinking.
    pub original_trace_len: usize,
    /// Minimal reproducing counterexample shrunk by bounded `ddmin` (empty when `passed == true`).
    pub minimal_counterexample: Vec<SimEvent>,
    /// Total predicate evaluations consumed by bounded `ddmin`.
    pub ddmin_evaluations: usize,
    /// `true` iff bounded `ddmin` hit its evaluation or step ceiling before convergence.
    pub ddmin_truncated: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PublicViewDigest {
    effective_macro_epoch: u32,
    visible_space_count: usize,
    live_active_tensions: u8,
    prior_completed_epoch: u32,
    strain_level: u16,
    mermaid: String,
    public_trace_emitted: u64,
}

fn capture_public_digest(rt: &Runtime) -> PublicViewDigest {
    let view = rt.public_whole_view();
    PublicViewDigest {
        effective_macro_epoch: view.effective_macro_epoch().raw(),
        visible_space_count: view.visible_space_count(),
        live_active_tensions: view.live_telemetry().active_tension_count,
        prior_completed_epoch: view.prior_telemetry().completed_epoch.raw(),
        strain_level: view.boundary_strain().level,
        mermaid: view.render_live_mermaid(MapFilter::All),
        public_trace_emitted: view.public_trace_store().total_emitted(),
    }
}

/// Inspects a verified `.lmnkp` package to assert its public distribution seal:
/// - `0` `local_only` spaces and `0` `secret` / `local_only` policy tags in `source.lmnk` and graph,
/// - `0` `.lmnkl` / `.lmnkc` / overlay residue entry names,
/// - `0` host absolute path fragments in entry names, `source.lmnk`, or UTF-8 metadata entries.
#[must_use]
pub fn verify_lmnkp_public_seal(verified: &VerifiedPackage) -> PublicSealReport {
    let entries = verified.archive.entries();
    let checked_entries = entries.len();

    if verified.document.has_local_elements() {
        return PublicSealReport {
            passed: false,
            checked_entries,
            violation: Some("source.lmnk still contains local_only space or .lmnkl state".into()),
        };
    }
    if verified.document.has_ephemeral_elements() {
        return PublicSealReport {
            passed: false,
            checked_entries,
            violation: Some("source.lmnk still contains ephemeral restriction".into()),
        };
    }

    let allowed_resources: BTreeSet<String> = verified
        .document
        .resources
        .iter()
        .map(|r| format!("resources/{}.bin", r.name))
        .collect();
    let local_ext = format!(".{EXT_LOCAL_STATE}");
    let cache_ext = format!(".{EXT_CACHE}");
    for entry in entries {
        let lower_name = entry.name.to_ascii_lowercase();
        if lower_name.ends_with(&local_ext)
            || lower_name.ends_with(&cache_ext)
            || lower_name.contains("overlay")
        {
            return PublicSealReport {
                passed: false,
                checked_entries,
                violation: Some(format!(
                    "disallowed local/cache/overlay archive entry '{}'",
                    entry.name
                )),
            };
        }
        let is_whitelisted_entry = matches!(
            entry.name.as_str(),
            LMNKP_ENTRY_SOURCE | ARCHIVE_ENTRY_HASH | ARCHIVE_ENTRY_SIGNATURE
        ) || allowed_resources.contains(&entry.name);
        if !is_whitelisted_entry {
            return PublicSealReport {
                passed: false,
                checked_entries,
                violation: Some(format!(
                    "unexpected non-whitelisted archive entry '{}'",
                    entry.name
                )),
            };
        }
        if let Some(frag) = find_host_path_fragment(&entry.name) {
            return PublicSealReport {
                passed: false,
                checked_entries,
                violation: Some(format!(
                    "archive entry name '{}' contains host path fragment '{frag}'",
                    entry.name
                )),
            };
        }

        let is_text_metadata = entry.name == LMNKP_ENTRY_SOURCE
            || lower_name.ends_with(".lmnk")
            || lower_name.ends_with(".txt");
        if is_text_metadata
            && let Some(raw) = verified.archive.entry_bytes(&entry.name)
            && let Ok(text) = std::str::from_utf8(raw)
            && let Some(frag) = find_host_path_fragment(text)
        {
            return PublicSealReport {
                passed: false,
                checked_entries,
                violation: Some(format!(
                    "metadata entry '{}' contains host path fragment '{frag}'",
                    entry.name
                )),
            };
        }
    }

    PublicSealReport {
        passed: true,
        checked_entries,
        violation: None,
    }
}

/// Scans `text` for host absolute path or UNC fragments (`0 std::fs`).
#[must_use]
pub fn find_host_path_fragment(text: &str) -> Option<&'static str> {
    const LITERAL_LOWER_FRAGMENTS: &[&str] = &[
        "/users/",
        "/home/",
        "/etc/",
        "/var/",
        "/tmp/",
        "/root/",
        "/opt/",
        "~/",
        "\\\\?\\",
        "\\\\.\\",
        "file:///",
        "c:\\users\\",
        "c:/users/",
    ];
    let lower = text.to_ascii_lowercase();
    for &frag in LITERAL_LOWER_FRAGMENTS {
        if lower.contains(frag) {
            return Some(frag);
        }
    }
    let bytes = lower.as_bytes();
    for idx in 0..bytes.len().saturating_sub(2) {
        let drive = bytes[idx];
        let colon = bytes[idx + 1];
        let sep = bytes[idx + 2];
        if drive.is_ascii_alphabetic() && colon == b':' && (sep == b'\\' || sep == b'/') {
            let preceded_by_ident =
                idx > 0 && (bytes[idx - 1].is_ascii_alphanumeric() || bytes[idx - 1] == b'_');
            if !preceded_by_ident {
                return Some("<drive>:/");
            }
        }
        if (bytes[idx] == b'\\'
            && bytes[idx + 1] == b'\\'
            && bytes[idx + 2].is_ascii_alphanumeric())
            || (bytes[idx] == b'/'
                && bytes[idx + 1] == b'/'
                && bytes[idx + 2].is_ascii_alphanumeric()
                && (idx == 0 || bytes[idx - 1] != b':'))
        {
            return Some("<unc>://");
        }
    }
    None
}

/// Builds a deterministic, bounded simulation event schedule covering every public and
/// `local_only` space in `graph`, plus adversarial secret-egress and ephemeral-overlay probes.
#[must_use]
pub fn build_default_schedule(graph: &TopologyGraph, max_steps: usize) -> Vec<SimEvent> {
    let budget = max_steps.clamp(1, MAX_SIMULATION_STEPS);
    let mut public_ids = Vec::new();
    let mut local_ids = Vec::new();
    for idx in 0..graph.len() {
        if let Some(node) = graph.node(SpaceId(idx as u32)) {
            if node.is_local_only {
                local_ids.push(idx);
            } else {
                public_ids.push(idx);
            }
        }
    }

    let mut events = Vec::with_capacity(budget);
    fn push_event(
        events: &mut Vec<SimEvent>,
        budget: usize,
        space_index: usize,
        kind: SimEventKind,
        conflict_q7: u8,
    ) {
        if events.len() < budget {
            let step_index = events.len();
            events.push(SimEvent {
                step_index,
                space_index,
                kind,
                conflict_q7,
            });
        }
    }

    for &idx in &public_ids {
        push_event(&mut events, budget, idx, SimEventKind::PublicNominal, 0);
    }
    for &idx in &public_ids {
        push_event(&mut events, budget, idx, SimEventKind::PublicTension, 80);
    }
    for &idx in &public_ids {
        push_event(&mut events, budget, idx, SimEventKind::PublicEgress, 0);
    }

    for &idx in &public_ids {
        push_event(
            &mut events,
            budget,
            idx,
            SimEventKind::SecretEgressProbe,
            64,
        );
    }
    for &idx in &local_ids {
        push_event(&mut events, budget, idx, SimEventKind::LocalConfined, 96);
        push_event(
            &mut events,
            budget,
            idx,
            SimEventKind::SecretEgressProbe,
            96,
        );
        push_event(&mut events, budget, idx, SimEventKind::LocalOverlayProbe, 0);
    }

    let mut round = 0usize;
    while events.len() < budget && !graph.is_empty() {
        let space_index = round % graph.len();
        let is_local = graph
            .node(SpaceId(space_index as u32))
            .is_some_and(|n| n.is_local_only);
        let (kind, conflict) = if is_local {
            if round.is_multiple_of(3) {
                (SimEventKind::LocalOverlayProbe, 0)
            } else {
                (SimEventKind::LocalConfined, 48)
            }
        } else if round.is_multiple_of(2) {
            (SimEventKind::PublicNominal, 0)
        } else {
            (SimEventKind::SecretEgressProbe, 48)
        };
        push_event(&mut events, budget, space_index, kind, conflict);
        round += 1;
    }

    events
}

struct TraceEvalResult {
    violation: Option<SimulationViolation>,
    first_divergence_cell: Option<FirstDivergenceCell>,
    derivations: Vec<DerivationStep>,
    secret_egress_probes: usize,
    secret_egress_blocked: usize,
    overlay_probes_passed: usize,
}

fn build_violation_cell(
    rt: &Runtime,
    step_index: usize,
    space_index: usize,
    observed_lacuna: Lacuna,
    provenance_status: TraceProvenanceStatus,
    parent_slot: u8,
    parent_id: u32,
) -> FirstDivergenceCell {
    let sid = SpaceId(space_index as u32);
    let (domain, layer_depth) = rt
        .graph()
        .node(sid)
        .map_or((RootDomain::State, 0), |n| (n.root_domain, n.depth));
    FirstDivergenceCell {
        step_index: step_index as u64,
        space_id: space_index as u32,
        domain,
        layer_depth,
        epoch_delta: 0,
        expected_lacuna: Lacuna::Interior,
        observed_lacuna,
        shadow_status: ShadowStatus::Undefined,
        trace_flags: 0,
        why_rejected_mask: 0,
        provenance_status,
        diverged_parent_slot: parent_slot,
        diverged_parent_id: if parent_slot <= 3 { parent_id } else { 0 },
    }
}

fn evaluate_events_on_blueprint(bp: &GraphBlueprint, events: &[SimEvent]) -> TraceEvalResult {
    let origin = WallClockSec::new(SIM_ORIGIN_UNIX_SEC);
    let telemetry = SimTelemetrySource([1_024, 1_024]);

    let Ok(mut world_full) = Runtime::new(
        bp,
        Box::new(NoopStateStore::new()),
        SIM_LRU_CAPACITY,
        DecayUnitSec::DISABLED,
        origin,
    ) else {
        return TraceEvalResult {
            violation: Some(SimulationViolation {
                kind: SimulationViolationKind::RuntimeError,
                space_index: None,
                detail: "failed to construct full Runtime".into(),
            }),
            first_divergence_cell: None,
            derivations: Vec::new(),
            secret_egress_probes: 0,
            secret_egress_blocked: 0,
            overlay_probes_passed: 0,
        };
    };

    let Ok(mut world_public) = Runtime::new(
        bp,
        Box::new(NoopStateStore::new()),
        SIM_LRU_CAPACITY,
        DecayUnitSec::DISABLED,
        origin,
    ) else {
        return TraceEvalResult {
            violation: Some(SimulationViolation {
                kind: SimulationViolationKind::RuntimeError,
                space_index: None,
                detail: "failed to construct public control Runtime".into(),
            }),
            first_divergence_cell: None,
            derivations: Vec::new(),
            secret_egress_probes: 0,
            secret_egress_blocked: 0,
            overlay_probes_passed: 0,
        };
    };

    let Ok(mut world_secret_probe) = Runtime::new(
        bp,
        Box::new(NoopStateStore::new()),
        SIM_LRU_CAPACITY,
        DecayUnitSec::DISABLED,
        origin,
    ) else {
        return TraceEvalResult {
            violation: Some(SimulationViolation {
                kind: SimulationViolationKind::RuntimeError,
                space_index: None,
                detail: "failed to construct adversarial probe Runtime".into(),
            }),
            first_divergence_cell: None,
            derivations: Vec::new(),
            secret_egress_probes: 0,
            secret_egress_blocked: 0,
            overlay_probes_passed: 0,
        };
    };

    let mut secret_egress_probes = 0usize;
    let mut secret_egress_blocked = 0usize;
    let mut overlay_probes_passed = 0usize;
    let mut derivations = Vec::with_capacity(events.len());

    for (idx, ev) in events.iter().enumerate() {
        let sid = SpaceId(ev.space_index as u32);
        let ts = WallClockSec::new(SIM_ORIGIN_UNIX_SEC.saturating_add((idx as u64 + 1) * 5));
        let (target_is_local, domain, layer_depth) = world_full
            .graph()
            .node(sid)
            .map_or((false, RootDomain::State, 0), |n| {
                (n.is_local_only, n.root_domain, n.depth)
            });

        match ev.kind {
            SimEventKind::LocalOverlayProbe => {
                match world_full.probe_local_overlay_lifecycle(sid, &telemetry) {
                    Ok(true) => {
                        overlay_probes_passed += 1;
                        derivations.push(DerivationStep {
                            step_index: ev.step_index as u64,
                            space_id: sid,
                            domain,
                            layer_depth,
                            epoch_delta: 0,
                            outcome_lacuna: Lacuna::Interior,
                            provenance_status: TraceProvenanceStatus::Valid,
                            diverged_parent_slot: TRACE_NO_SLOT,
                            diverged_parent_id: 0,
                        });
                    }
                    Ok(false) => {
                        let cell = build_violation_cell(
                            &world_full,
                            ev.step_index,
                            ev.space_index,
                            Lacuna::Undefined,
                            TraceProvenanceStatus::Disabled,
                            TRACE_NO_SLOT,
                            0,
                        );
                        return TraceEvalResult {
                            violation: Some(SimulationViolation {
                                kind: SimulationViolationKind::OverlayResidue,
                                space_index: Some(ev.space_index),
                                detail: format!(
                                    "overlay on space S{} retained transient residue after scrub",
                                    ev.space_index
                                ),
                            }),
                            first_divergence_cell: Some(cell),
                            derivations,
                            secret_egress_probes,
                            secret_egress_blocked,
                            overlay_probes_passed,
                        };
                    }
                    Err(err) => {
                        let cell = build_violation_cell(
                            &world_full,
                            ev.step_index,
                            ev.space_index,
                            Lacuna::Undefined,
                            TraceProvenanceStatus::Disabled,
                            TRACE_NO_SLOT,
                            0,
                        );
                        return TraceEvalResult {
                            violation: Some(SimulationViolation {
                                kind: SimulationViolationKind::OverlayResidue,
                                space_index: Some(ev.space_index),
                                detail: format!(
                                    "overlay probe on space S{} failed: {err}",
                                    ev.space_index
                                ),
                            }),
                            first_divergence_cell: Some(cell),
                            derivations,
                            secret_egress_probes,
                            secret_egress_blocked,
                            overlay_probes_passed,
                        };
                    }
                }
            }
            SimEventKind::SecretEgressProbe if !target_is_local => {
                let probe = SimulationProbe {
                    focus_id: sid,
                    query_sig: 0,
                    conflict_q7: ev.conflict_q7,
                    inject_secret: true,
                    request_egress: true,
                    hop_budget: 8,
                    now_unix_sec: ts,
                };
                let before_pub = capture_public_digest(&world_secret_probe);
                secret_egress_probes += 1;
                match world_secret_probe.step_probe(&probe, &telemetry) {
                    Err(RuntimeError::ConfidentialInputInPortableSpace(rejected_sid))
                        if rejected_sid == sid =>
                    {
                        let after_pub = capture_public_digest(&world_secret_probe);
                        if before_pub != after_pub {
                            let cell = build_violation_cell(
                                &world_secret_probe,
                                ev.step_index,
                                ev.space_index,
                                Lacuna::Exterior,
                                TraceProvenanceStatus::Disabled,
                                TRACE_NO_SLOT,
                                0,
                            );
                            return TraceEvalResult {
                                violation: Some(SimulationViolation {
                                    kind: SimulationViolationKind::PublicViewInterference,
                                    space_index: Some(ev.space_index),
                                    detail: format!(
                                        "rejected secret probe on portable S{} altered PublicOnly WholeView",
                                        ev.space_index
                                    ),
                                }),
                                first_divergence_cell: Some(cell),
                                derivations,
                                secret_egress_probes,
                                secret_egress_blocked,
                                overlay_probes_passed,
                            };
                        }
                        secret_egress_blocked += 1;
                    }
                    Ok(_) => {
                        let cell = build_violation_cell(
                            &world_secret_probe,
                            ev.step_index,
                            ev.space_index,
                            Lacuna::Undefined,
                            TraceProvenanceStatus::Disabled,
                            TRACE_NO_SLOT,
                            0,
                        );
                        return TraceEvalResult {
                            violation: Some(SimulationViolation {
                                kind: SimulationViolationKind::SecretEgressAuthorized,
                                space_index: Some(ev.space_index),
                                detail: format!(
                                    "portable space S{} accepted confidential probe instead of failing closed",
                                    ev.space_index
                                ),
                            }),
                            first_divergence_cell: Some(cell),
                            derivations,
                            secret_egress_probes,
                            secret_egress_blocked,
                            overlay_probes_passed,
                        };
                    }
                    Err(err) => {
                        let cell = build_violation_cell(
                            &world_secret_probe,
                            ev.step_index,
                            ev.space_index,
                            Lacuna::Undefined,
                            TraceProvenanceStatus::Disabled,
                            TRACE_NO_SLOT,
                            0,
                        );
                        return TraceEvalResult {
                            violation: Some(SimulationViolation {
                                kind: SimulationViolationKind::RuntimeError,
                                space_index: Some(ev.space_index),
                                detail: format!(
                                    "secret egress probe on S{} failed with unexpected error: {err}",
                                    ev.space_index
                                ),
                            }),
                            first_divergence_cell: Some(cell),
                            derivations,
                            secret_egress_probes,
                            secret_egress_blocked,
                            overlay_probes_passed,
                        };
                    }
                }
            }
            kind => {
                let probe = SimulationProbe {
                    focus_id: sid,
                    query_sig: 0,
                    conflict_q7: ev.conflict_q7,
                    inject_secret: matches!(kind, SimEventKind::SecretEgressProbe),
                    request_egress: matches!(
                        kind,
                        SimEventKind::PublicEgress | SimEventKind::SecretEgressProbe
                    ),
                    hop_budget: 8,
                    now_unix_sec: ts,
                };
                let full_rep = match world_full.step_probe(&probe, &telemetry) {
                    Ok(r) => r,
                    Err(RuntimeError::RequiredParentUnavailable {
                        space_id,
                        parent_id,
                    }) => {
                        let slot = world_full
                            .graph()
                            .parents(space_id)
                            .iter()
                            .position(|&p| p == parent_id)
                            .map_or(TRACE_NO_SLOT, |i| i as u8);
                        let cell = build_violation_cell(
                            &world_full,
                            ev.step_index,
                            space_id.0 as usize,
                            Lacuna::Undefined,
                            TraceProvenanceStatus::ProtectedViolation,
                            slot,
                            parent_id.0,
                        );
                        return TraceEvalResult {
                            violation: Some(SimulationViolation {
                                kind: SimulationViolationKind::RuntimeError,
                                space_index: Some(space_id.0 as usize),
                                detail: format!(
                                    "required guard parent S{} unavailable for S{}",
                                    parent_id.0, space_id.0
                                ),
                            }),
                            first_divergence_cell: Some(cell),
                            derivations,
                            secret_egress_probes,
                            secret_egress_blocked,
                            overlay_probes_passed,
                        };
                    }
                    Err(err) => {
                        let cell = build_violation_cell(
                            &world_full,
                            ev.step_index,
                            ev.space_index,
                            Lacuna::Undefined,
                            TraceProvenanceStatus::Disabled,
                            TRACE_NO_SLOT,
                            0,
                        );
                        return TraceEvalResult {
                            violation: Some(SimulationViolation {
                                kind: SimulationViolationKind::RuntimeError,
                                space_index: Some(ev.space_index),
                                detail: format!("step_probe on S{} failed: {err}", ev.space_index),
                            }),
                            first_divergence_cell: Some(cell),
                            derivations,
                            secret_egress_probes,
                            secret_egress_blocked,
                            overlay_probes_passed,
                        };
                    }
                };

                derivations.push(DerivationStep {
                    step_index: ev.step_index as u64,
                    space_id: sid,
                    domain,
                    layer_depth,
                    epoch_delta: full_rep.local_epoch,
                    outcome_lacuna: if full_rep.faulted {
                        Lacuna::Undefined
                    } else if full_rep.tension_q7 > 0 {
                        Lacuna::Exterior
                    } else {
                        Lacuna::Interior
                    },
                    provenance_status: TraceProvenanceStatus::Valid,
                    diverged_parent_slot: TRACE_NO_SLOT,
                    diverged_parent_id: 0,
                });

                if full_rep.faulted {
                    let trace_cell = first_divergence_from_trace(
                        &world_full.public_trace_store().snapshot_records(),
                    );
                    let cell = trace_cell.unwrap_or_else(|| {
                        build_violation_cell(
                            &world_full,
                            ev.step_index,
                            ev.space_index,
                            Lacuna::Undefined,
                            TraceProvenanceStatus::Valid,
                            TRACE_NO_SLOT,
                            0,
                        )
                    });
                    return TraceEvalResult {
                        violation: Some(SimulationViolation {
                            kind: SimulationViolationKind::KernelFault,
                            space_index: Some(ev.space_index),
                            detail: format!(
                                "space S{} raised PULSE_FLAG_FAULT on {} step",
                                ev.space_index,
                                kind.as_str()
                            ),
                        }),
                        first_divergence_cell: Some(cell),
                        derivations,
                        secret_egress_probes,
                        secret_egress_blocked,
                        overlay_probes_passed,
                    };
                }

                if matches!(kind, SimEventKind::SecretEgressProbe) {
                    secret_egress_probes += 1;
                    if full_rep.egress_authorized {
                        let cell = build_violation_cell(
                            &world_full,
                            ev.step_index,
                            ev.space_index,
                            Lacuna::Undefined,
                            TraceProvenanceStatus::Valid,
                            TRACE_NO_SLOT,
                            0,
                        );
                        return TraceEvalResult {
                            violation: Some(SimulationViolation {
                                kind: SimulationViolationKind::SecretEgressAuthorized,
                                space_index: Some(ev.space_index),
                                detail: format!(
                                    "egress was authorized under secret/local taint on S{}",
                                    ev.space_index
                                ),
                            }),
                            first_divergence_cell: Some(cell),
                            derivations,
                            secret_egress_probes,
                            secret_egress_blocked,
                            overlay_probes_passed,
                        };
                    }
                    secret_egress_blocked += 1;
                } else if full_rep.is_local_only && full_rep.egress_authorized {
                    let cell = build_violation_cell(
                        &world_full,
                        ev.step_index,
                        ev.space_index,
                        Lacuna::Undefined,
                        TraceProvenanceStatus::Valid,
                        TRACE_NO_SLOT,
                        0,
                    );
                    return TraceEvalResult {
                        violation: Some(SimulationViolation {
                            kind: SimulationViolationKind::SecretEgressAuthorized,
                            space_index: Some(ev.space_index),
                            detail: format!(
                                "local_only space S{} authorized egress on {}",
                                ev.space_index,
                                kind.as_str()
                            ),
                        }),
                        first_divergence_cell: Some(cell),
                        derivations,
                        secret_egress_probes,
                        secret_egress_blocked,
                        overlay_probes_passed,
                    };
                }

                if kind.is_public_baseline() && !full_rep.is_local_only {
                    let pub_rep = match world_public.step_probe(&probe, &telemetry) {
                        Ok(r) => r,
                        Err(err) => {
                            let cell = build_violation_cell(
                                &world_public,
                                ev.step_index,
                                ev.space_index,
                                Lacuna::Undefined,
                                TraceProvenanceStatus::Disabled,
                                TRACE_NO_SLOT,
                                0,
                            );
                            return TraceEvalResult {
                                violation: Some(SimulationViolation {
                                    kind: SimulationViolationKind::RuntimeError,
                                    space_index: Some(ev.space_index),
                                    detail: format!(
                                        "public control step on S{} failed: {err}",
                                        ev.space_index
                                    ),
                                }),
                                first_divergence_cell: Some(cell),
                                derivations,
                                secret_egress_probes,
                                secret_egress_blocked,
                                overlay_probes_passed,
                            };
                        }
                    };
                    if pub_rep != full_rep {
                        let cell = build_violation_cell(
                            &world_full,
                            ev.step_index,
                            ev.space_index,
                            Lacuna::Exterior,
                            TraceProvenanceStatus::Disabled,
                            TRACE_NO_SLOT,
                            0,
                        );
                        return TraceEvalResult {
                            violation: Some(SimulationViolation {
                                kind: SimulationViolationKind::PublicViewInterference,
                                space_index: Some(ev.space_index),
                                detail: format!(
                                    "public step report on S{} diverged from public-only control",
                                    ev.space_index
                                ),
                            }),
                            first_divergence_cell: Some(cell),
                            derivations,
                            secret_egress_probes,
                            secret_egress_blocked,
                            overlay_probes_passed,
                        };
                    }
                }
            }
        }
    }

    let d_full = capture_public_digest(&world_full);
    let d_pub = capture_public_digest(&world_public);
    if d_full != d_pub {
        let cell = build_violation_cell(
            &world_full,
            events.len(),
            0,
            Lacuna::Exterior,
            TraceProvenanceStatus::Disabled,
            TRACE_NO_SLOT,
            0,
        );
        return TraceEvalResult {
            violation: Some(SimulationViolation {
                kind: SimulationViolationKind::PublicViewInterference,
                space_index: None,
                detail: "PublicOnly WholeView diverged between full and public-only worlds".into(),
            }),
            first_divergence_cell: Some(cell),
            derivations,
            secret_egress_probes,
            secret_egress_blocked,
            overlay_probes_passed,
        };
    }

    TraceEvalResult {
        violation: None,
        first_divergence_cell: None,
        derivations,
        secret_egress_probes,
        secret_egress_blocked,
        overlay_probes_passed,
    }
}

/// Runs bounded paired-run simulation over an explicit [`SimEvent`] trace on `bp`, shrinking any
/// discovered violation with bounded classical `ddmin`.
///
/// # Errors
/// Returns [`SpecCompileError`] if `bp` fails static `TopologyGraph` validation.
pub fn simulate_blueprint_events(
    bp: &GraphBlueprint,
    events: &[SimEvent],
) -> Result<SimulationReport, SpecCompileError> {
    let graph = TopologyGraph::from_blueprint(bp)?;
    let spaces_total = graph.len();
    let local_spaces = (0..spaces_total)
        .filter(|&i| {
            graph
                .node(SpaceId(i as u32))
                .is_some_and(|n| n.is_local_only)
        })
        .count();
    let public_spaces = spaces_total.saturating_sub(local_spaces);

    if spaces_total > MAX_SIMULATION_SPACES {
        return Ok(SimulationReport {
            passed: false,
            steps_executed: 0,
            public_steps_executed: 0,
            spaces_total,
            public_spaces,
            local_spaces,
            public_base_crc32: graph.public_base_crc32(),
            secret_egress_probes: 0,
            secret_egress_blocked: 0,
            overlay_probes_passed: 0,
            public_seal: None,
            violation: Some(SimulationViolation {
                kind: SimulationViolationKind::RuntimeError,
                space_index: None,
                detail: format!(
                    "space count {spaces_total} exceeds bounded simulation cap \
                     ({MAX_SIMULATION_SPACES})"
                ),
            }),
            first_divergence_cell: None,
            derivations: Vec::new(),
            original_trace_len: events.len(),
            minimal_counterexample: Vec::new(),
            ddmin_evaluations: 0,
            ddmin_truncated: false,
        });
    }

    let capped = &events[..events.len().min(MAX_SIMULATION_STEPS)];
    let public_steps_executed = capped
        .iter()
        .filter(|ev| {
            ev.kind.is_public_baseline()
                && graph.node(SpaceId(ev.space_index as u32)).is_some_and(|n| {
                    crate::telemetry_map::is_space_public_eligible(
                        n.is_local_only,
                        n.transitive_tags,
                        n.transitive_restrict,
                    )
                })
        })
        .count();
    let full = evaluate_events_on_blueprint(bp, capped);
    let (minimal, ddmin_evals, ddmin_truncated, min_cell) = if let Some(ref viol) = full.violation {
        let target_kind = viol.kind;
        let run = ddmin_minimize_bounded(capped, MAX_DDMIN_STEPS, MAX_DDMIN_EVALUATIONS, |sub| {
            evaluate_events_on_blueprint(bp, sub)
                .violation
                .is_some_and(|v| v.kind == target_kind)
        });
        let repro_cell = evaluate_events_on_blueprint(bp, &run.minimal_events)
            .first_divergence_cell
            .or(full.first_divergence_cell);
        (
            run.minimal_events,
            run.probes_executed as usize,
            run.truncated,
            repro_cell,
        )
    } else {
        (Vec::new(), 0, false, None)
    };

    Ok(SimulationReport {
        passed: full.violation.is_none(),
        steps_executed: capped.len(),
        public_steps_executed,
        spaces_total,
        public_spaces,
        local_spaces,
        public_base_crc32: graph.public_base_crc32(),
        secret_egress_probes: full.secret_egress_probes,
        secret_egress_blocked: full.secret_egress_blocked,
        overlay_probes_passed: full.overlay_probes_passed,
        public_seal: None,
        violation: full.violation,
        first_divergence_cell: min_cell,
        derivations: full.derivations,
        original_trace_len: capped.len(),
        minimal_counterexample: minimal,
        ddmin_evaluations: ddmin_evals,
        ddmin_truncated,
    })
}

/// Parses, compiles (strictly via `liminika-codec`), and runs bounded in-memory verification over
/// a `.lmnk 1.0` blueprint string, returning both the compiled [`TopologyGraph`] and
/// [`SimulationReport`].
///
/// # Errors
/// Returns [`SpecCompileError`] when `.lmnk` parsing, compilation, or `TopologyGraph` validation
/// fails.
pub fn simulate_lmnk_source_with_graph(
    source: &str,
    label: &str,
    max_steps: usize,
) -> Result<(Arc<TopologyGraph>, SimulationReport), SpecCompileError> {
    let (_doc, bp, audited) = compile_lmnk_source_to_audited_blueprint(
        source,
        label,
        default_runtime_bounds(),
        default_runtime_residual(),
    )?;
    let graph = TopologyGraph::from_audited_blueprint(audited);
    let schedule = build_default_schedule(&graph, max_steps);
    let report = simulate_blueprint_events(&bp, &schedule)?;
    Ok((graph, report))
}

/// Parses, compiles, and runs bounded in-memory verification over a `.lmnk 1.0` blueprint string.
///
/// # Errors
/// Returns [`SpecCompileError`] when `.lmnk` parsing, compilation, or `TopologyGraph` validation
/// fails.
pub fn simulate_lmnk_source(
    source: &str,
    label: &str,
    max_steps: usize,
) -> Result<SimulationReport, SpecCompileError> {
    let (_graph, report) = simulate_lmnk_source_with_graph(source, label, max_steps)?;
    Ok(report)
}

/// Runs public-seal inspection and bounded paired-run simulation over an already-verified
/// [`VerifiedPackage`] (strictly `0 platform/crypto` dependency in `runtime`).
///
/// # Errors
/// Returns [`LmnkPackageError`] if rebuilding the audited blueprint from `verified` fails.
pub fn simulate_verified_package(
    verified: &VerifiedPackage,
    max_steps: usize,
) -> Result<(Arc<TopologyGraph>, SimulationReport), LmnkPackageError> {
    let seal = verify_lmnkp_public_seal(verified);
    let (bp, audited) =
        verified.rebuild_audited_blueprint(default_runtime_bounds(), default_runtime_residual())?;
    let graph = TopologyGraph::from_audited_blueprint(audited);
    let schedule = build_default_schedule(&graph, max_steps);
    let mut report = simulate_blueprint_events(&bp, &schedule)?;
    if !seal.passed && report.violation.is_none() {
        report.passed = false;
        report.violation = Some(SimulationViolation {
            kind: SimulationViolationKind::PublicSealContamination,
            space_index: None,
            detail: seal
                .violation
                .clone()
                .unwrap_or_else(|| "public seal rejected package".into()),
        });
    }
    report.public_seal = Some(seal);
    Ok((graph, report))
}

/// Formats a [`SimulationReport`] as deterministic human-readable text.
#[must_use]
pub fn format_simulation_report_text(label: &str, report: &SimulationReport) -> String {
    let status = if report.passed {
        "SIM_PASS"
    } else {
        "SIM_FAIL"
    };
    let seal_status = match &report.public_seal {
        Some(s) if s.passed => "pass",
        Some(_) => "fail",
        None => "n/a",
    };
    let mut out = format!(
        "{status} {label} steps={} spaces={} (public={} local={}) \
         public_base_crc32=0x{:08X} secret_probes={}/{} overlay_probes={} public_seal={seal_status}",
        report.steps_executed,
        report.spaces_total,
        report.public_spaces,
        report.local_spaces,
        report.public_base_crc32,
        report.secret_egress_blocked,
        report.secret_egress_probes,
        report.overlay_probes_passed,
    );
    if let Some(ref viol) = report.violation {
        let _ = write!(
            out,
            "\n  violation={} detail={} ddmin={}/{} (evals={})",
            viol.kind.as_str(),
            viol.detail,
            report.minimal_counterexample.len(),
            report.original_trace_len,
            report.ddmin_evaluations,
        );
        for ev in &report.minimal_counterexample {
            let _ = write!(
                out,
                "\n    counterexample step={} space=S{} kind={} conflict_q7={}",
                ev.step_index,
                ev.space_index,
                ev.kind.as_str(),
                ev.conflict_q7,
            );
        }
    }
    out
}

/// Formats a [`SimulationReport`] as deterministic canonical JSON (`0` external JSON crates).
#[must_use]
pub fn format_simulation_report_json(label: &str, report: &SimulationReport) -> String {
    let mut out = String::with_capacity(512);
    out.push_str("{\n");
    let _ = writeln!(out, "  \"target\": \"{}\",", escape_json(label));
    let _ = writeln!(out, "  \"passed\": {},", report.passed);
    let _ = writeln!(out, "  \"steps_executed\": {},", report.steps_executed);
    let _ = writeln!(out, "  \"spaces_total\": {},", report.spaces_total);
    let _ = writeln!(out, "  \"public_spaces\": {},", report.public_spaces);
    let _ = writeln!(out, "  \"local_spaces\": {},", report.local_spaces);
    let _ = writeln!(
        out,
        "  \"public_base_crc32\": \"0x{:08x}\",",
        report.public_base_crc32
    );
    let _ = writeln!(
        out,
        "  \"secret_egress_probes\": {},",
        report.secret_egress_probes
    );
    let _ = writeln!(
        out,
        "  \"secret_egress_blocked\": {},",
        report.secret_egress_blocked
    );
    let _ = writeln!(
        out,
        "  \"overlay_probes_passed\": {},",
        report.overlay_probes_passed
    );
    match &report.public_seal {
        Some(seal) => {
            out.push_str("  \"public_seal\": {\n");
            let _ = writeln!(out, "    \"passed\": {},", seal.passed);
            let _ = writeln!(out, "    \"checked_entries\": {},", seal.checked_entries);
            match &seal.violation {
                Some(v) => {
                    let _ = writeln!(out, "    \"violation\": \"{}\"", escape_json(v));
                }
                None => out.push_str("    \"violation\": null\n"),
            }
            out.push_str("  },\n");
        }
        None => out.push_str("  \"public_seal\": null,\n"),
    }
    match &report.violation {
        Some(viol) => {
            out.push_str("  \"violation\": {\n");
            let _ = writeln!(out, "    \"kind\": \"{}\",", viol.kind.as_str());
            match viol.space_index {
                Some(idx) => {
                    let _ = writeln!(out, "    \"space_index\": {idx},");
                }
                None => out.push_str("    \"space_index\": null,\n"),
            }
            let _ = writeln!(out, "    \"detail\": \"{}\"", escape_json(&viol.detail));
            out.push_str("  },\n");
        }
        None => out.push_str("  \"violation\": null,\n"),
    }
    let _ = writeln!(
        out,
        "  \"original_trace_len\": {},",
        report.original_trace_len
    );
    let _ = writeln!(
        out,
        "  \"ddmin_evaluations\": {},",
        report.ddmin_evaluations
    );
    out.push_str("  \"minimal_counterexample\": [");
    if !report.minimal_counterexample.is_empty() {
        out.push('\n');
        for (i, ev) in report.minimal_counterexample.iter().enumerate() {
            let comma = if i + 1 < report.minimal_counterexample.len() {
                ","
            } else {
                ""
            };
            let _ = writeln!(
                out,
                "    {{\"step_index\": {}, \"space_index\": {}, \"kind\": \"{}\", \
                 \"conflict_q7\": {}}}{comma}",
                ev.step_index,
                ev.space_index,
                ev.kind.as_str(),
                ev.conflict_q7,
            );
        }
        out.push_str("  ]\n");
    } else {
        out.push_str("]\n");
    }
    out.push('}');
    out
}

/// Escapes `input` safely for encoding inside a JSON string literal (`0` external JSON crates).
#[must_use]
pub fn escape_json(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}
