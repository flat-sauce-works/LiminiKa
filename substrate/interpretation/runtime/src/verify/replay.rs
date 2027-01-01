// name: substrate/interpretation/runtime/src/verify/replay.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Two-level deterministic `Ingress-Snapshot` Replay engine (`0 unsafe`, `0 float`, `0 std::fs`,
//! WASM-compatible):
//! - **Level 1 (Skeleton Replay)**: decodes BLAKE3-sealed `LMNK` (`CONTAINER_PROFILE_TRACE = 3`)
//!   trace + ingress skeleton containers (`0x0400..=0x0402` and optional `0x0403` width-4 public
//!   shadow ingress), replays offline over an isolated in-memory [`crate::Runtime`] covering both
//!   single-space `step_space`/`step_probe` and width-4 `step_shadow_public` (`Active` and
//!   `Disabled`), proves bit-exact determinism (`INV-10`), and pinpoints
//!   [`crate::FirstDivergenceCell`] including `ProvenancePin4` parent-divergence coordinates
//!   without decrypting Level-2 payloads.
//! - **Level 2 (Opt-In `LMSR` AEAD Replay)**: verifies Level-1 binding and decrypts the matching
//!   independent-signature `LMSR` snapshot from [`liminika_codec::LocalBlobStore`] under
//!   [`liminika_codec::SlotKek`], returning an `EA-04` move-only drop-scrubbing
//!   [`liminika_codec::ConfinedReplaySnapshot`].

use liminika_codec::{
    AeadCipherPort, BaseArtifactPolicy, ConfinedReplaySnapshot, DigestPort, GraphBlueprint,
    IngressEventKind, IngressSkeletonEntry, Level1ChainedSegmentBundle, Level1ShadowTraceBundle,
    Level1TraceBundle, LocalBlobStore, MAX_LEVEL1_INGRESS_ENTRIES, PUBLIC_RETAINED_LEAF_MAX_BYTES,
    RejectAllSignatureVerifier, RootDomain, ShadowIngressSkeletonEntry, ShadowTraceRecord,
    SignatureVerifierPort, TRACE_FLAG_CUTOFF, TRACE_FLAG_EGRESS_BLOCKED, TRACE_FLAG_FAULT_ISOLATED,
    TRACE_FLAG_REQUIRED_PARENT_UNAVAILABLE, TRACE_HEADER_FLAG_INGRESS_WRAPPED,
    TRACE_HEADER_FLAG_RETAINED_REFS_SATURATED, TRACE_NO_SLOT, TraceCodecError,
    TraceProvenanceStatus, decode_level1_chained_segment_container,
    decode_level1_shadow_trace_container, decode_public_retained_node_lmnkb,
    load_level2_replay_blob, public_retained_blob_key, root_domain_from_code,
    shadow_status_from_code,
};
use liminika_kernel::{KernelInput, StepBudget};
use liminika_liminal::{Lacuna, SHADOW_MAX_BRANCHES, ShadowStatus};

use crate::clock::{DecayUnitSec, WallClockSec};
use crate::runtime::{Runtime, RuntimeError, SimulationProbe};
use crate::shadow_tx::{ShadowBranchRequest, ShadowStepRequest};
use crate::state_store::NoopStateStore;
use crate::telemetry::StaticTelemetrySource;
use crate::topology_graph::{SpaceId, TopologyGraph};
use crate::verify::{DerivationStep, FirstDivergenceCell, VerifyError};

const REPLAY_LRU_CAPACITY: usize = 32;

/// Outcome of a deterministic Level-1 skeleton replay run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Level1ReplayReport {
    /// `true` iff every replayed [`ShadowTraceRecord`] matched the baseline container bit-for-bit,
    /// the recorded ingress history was complete from genesis (`!ingress_history_wrapped`), and no
    /// `CriticalChannel` overflow or `RoutineChannel` coalescing discrepancy occurred.
    pub deterministic_match: bool,
    /// `true` iff the source `TraceHeader` signaled `TRACE_HEADER_FLAG_INGRESS_WRAPPED`, meaning
    /// earliest ingress steps were evicted by ring wrap-around before export.
    pub ingress_history_wrapped: bool,
    /// `true` iff either baseline or replay saturated `CriticalChannel` (`> 32` critical records),
    /// preventing complete bit-exact verification of dropped critical records (fail-closed).
    pub critical_overflow_detected: bool,
    /// Verified structural `public_base_crc32` of the replayed topology.
    pub public_base_crc32: u32,
    /// Authenticated BLAKE3 digest of the Level-1 `LMNK` trace container.
    pub level1_blake3: [u8; 32],
    /// Number of [`IngressSkeletonEntry`] steps replayed.
    pub steps_replayed: usize,
    /// Replayed public-zone [`ShadowTraceRecord`] sequence.
    pub replayed_records: Vec<ShadowTraceRecord>,
    /// Dynamic macro [`DerivationStep`] ancestry captured during replay.
    pub derivations: Vec<DerivationStep>,
    /// First divergence coordinate between baseline and replayed records (or first anomalous
    /// parent provenance cell when comparing against a clean baseline).
    pub first_divergence: Option<FirstDivergenceCell>,
}

/// Outcome of a continuous multi-segment hash-chained Level-1 replay run across `N` segments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainedSegmentReplayReport {
    /// `true` iff every segment matched bit-for-bit over one continuous [`Runtime`] with zero
    /// ring wrap, zero `CriticalChannel` overflow, and zero `RoutineChannel` coalescing loss.
    pub deterministic_match: bool,
    /// Total number of chained segments verified and replayed.
    pub segments_replayed: usize,
    /// Total number of ingress steps replayed across all segments.
    pub total_steps_replayed: usize,
    /// Explicit `lru_capacity` used on the continuous replay [`Runtime`].
    pub lru_capacity: usize,
    /// `true` iff any segment signaled `TRACE_HEADER_FLAG_INGRESS_WRAPPED`.
    pub ingress_history_wrapped: bool,
    /// `true` iff any baseline or replayed segment saturated `CriticalChannel`.
    pub critical_overflow_detected: bool,
    /// `true` iff any baseline or replayed segment dropped `RoutineChannel` records.
    pub routine_coalescing_detected: bool,
    /// `true` iff any segment signaled `TRACE_HEADER_FLAG_RETAINED_REFS_SATURATED` (fail-closed).
    pub retained_ref_overflow_detected: bool,
    /// Total valid `0x0405` public retained references verified across all segments.
    pub retained_refs_verified: usize,
    /// Verified structural `public_base_crc32` common across all segments.
    pub public_base_crc32: u32,
    /// Canonical `0xFF01` BLAKE3 digest of the final segment in the chain.
    pub final_segment_blake3: [u8; 32],
    /// Verified per-segment canonical `0xFF01` BLAKE3 digests in sequential order.
    pub segment_digests: Vec<[u8; 32]>,
    /// First diverging segment index, if any.
    pub first_diverging_segment: Option<usize>,
    /// First divergence coordinate across all replayed segments, if any.
    pub first_divergence: Option<FirstDivergenceCell>,
}

/// Compares `expected` against `observed` trace records in `O(T)` time and returns the exact
/// [`FirstDivergenceCell`] at the first index where records differ (or where lengths diverge).
#[must_use]
pub fn find_first_divergence_cell(
    expected: &[ShadowTraceRecord],
    observed: &[ShadowTraceRecord],
) -> Option<FirstDivergenceCell> {
    let common = expected.len().min(observed.len());
    for i in 0..common {
        if expected[i] != observed[i] {
            let exp_lac = Lacuna::from_code(expected[i].outcome_lacuna);
            return Some(FirstDivergenceCell::from_trace_record(
                exp_lac,
                &observed[i],
            ));
        }
    }
    if observed.len() > expected.len() {
        return Some(FirstDivergenceCell::from_trace_record(
            Lacuna::Interior,
            &observed[common],
        ));
    }
    if expected.len() > observed.len() {
        let missing = &expected[common];
        let exp_lac = Lacuna::from_code(missing.outcome_lacuna);
        let mut cell = FirstDivergenceCell::from_trace_record(exp_lac, missing);
        cell.observed_lacuna = Lacuna::Unobserved;
        return Some(cell);
    }
    None
}

/// Scans a single trace record slice and returns the first anomalous [`FirstDivergenceCell`]
/// (fault, `Undefined`, provenance mismatch, required parent unavailable, egress veto, or cutoff).
#[must_use]
pub fn first_divergence_from_trace(records: &[ShadowTraceRecord]) -> Option<FirstDivergenceCell> {
    const CRITICAL_FLAGS: u8 = TRACE_FLAG_FAULT_ISOLATED
        | TRACE_FLAG_REQUIRED_PARENT_UNAVAILABLE
        | TRACE_FLAG_EGRESS_BLOCKED
        | TRACE_FLAG_CUTOFF;
    for rec in records {
        let is_anomalous = shadow_status_from_code(rec.shadow_status)
            .unwrap_or(ShadowStatus::Undefined)
            == ShadowStatus::Undefined
            || Lacuna::from_code(rec.outcome_lacuna) == Lacuna::Undefined
            || TraceProvenanceStatus::from_code(rec.provenance_status)
                != Some(TraceProvenanceStatus::Valid)
            || root_domain_from_code(rec.domain).is_none()
            || (rec.trace_flags & CRITICAL_FLAGS) != 0;
        if is_anomalous {
            return Some(FirstDivergenceCell::from_trace_record(
                Lacuna::Interior,
                rec,
            ));
        }
    }
    None
}

fn execute_ingress_entry(
    rt: &mut Runtime,
    entry: &IngressSkeletonEntry,
    telemetry: &StaticTelemetrySource,
) -> DerivationStep {
    let sid = SpaceId(entry.space_id);
    let (domain, layer_depth) = rt
        .graph()
        .node(sid)
        .map_or((RootDomain::State, 0), |n| (n.root_domain, n.depth));
    let probe = SimulationProbe {
        focus_id: sid,
        query_sig: entry.query_sig,
        conflict_q7: entry.conflict_q7,
        inject_secret: entry.event_kind == IngressEventKind::SecretEgressProbe,
        request_egress: matches!(
            entry.event_kind,
            IngressEventKind::PublicEgress | IngressEventKind::SecretEgressProbe
        ),
        hop_budget: entry.hop_budget,
        now_unix_sec: WallClockSec::new(entry.now_unix_sec),
    };
    match rt.step_probe(&probe, telemetry) {
        Ok(rep) => {
            let lac = if rep.faulted {
                Lacuna::Undefined
            } else if rep.tension_q7 > 0 {
                Lacuna::Exterior
            } else {
                Lacuna::Interior
            };
            DerivationStep {
                step_index: entry.step_index,
                space_id: sid,
                domain,
                layer_depth,
                epoch_delta: rep.local_epoch,
                outcome_lacuna: lac,
                provenance_status: TraceProvenanceStatus::Valid,
                diverged_parent_slot: TRACE_NO_SLOT,
                diverged_parent_id: 0,
            }
        }
        Err(RuntimeError::RequiredParentUnavailable {
            space_id,
            parent_id,
        }) => {
            let slot = rt
                .graph()
                .parents(space_id)
                .iter()
                .position(|&p| p == parent_id)
                .map_or(TRACE_NO_SLOT, |i| i as u8);
            let pid = if slot <= 3 { parent_id.0 } else { 0 };
            DerivationStep {
                step_index: entry.step_index,
                space_id,
                domain,
                layer_depth,
                epoch_delta: 0,
                outcome_lacuna: Lacuna::Undefined,
                provenance_status: TraceProvenanceStatus::ProtectedViolation,
                diverged_parent_slot: slot,
                diverged_parent_id: pid,
            }
        }
        Err(_) => DerivationStep {
            step_index: entry.step_index,
            space_id: sid,
            domain,
            layer_depth,
            epoch_delta: 0,
            outcome_lacuna: Lacuna::Undefined,
            provenance_status: TraceProvenanceStatus::Disabled,
            diverged_parent_slot: TRACE_NO_SLOT,
            diverged_parent_id: 0,
        },
    }
}

/// Self-contained replayable Level-1 step pairing a `32 B` [`IngressSkeletonEntry`] (`0x0402`)
/// with its optional `1,216 B` [`ShadowIngressSkeletonEntry`] (`0x0403`) so subset shrinking
/// (`ddmin`) preserves strict `0x0402`<->`0x0403` `step_index` bijection across arbitrary subsets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Level1ReplayStep {
    /// Core `32 B` Level-1 ingress skeleton entry (`0x0402`).
    pub ingress: IngressSkeletonEntry,
    /// Paired `1,216 B` width-4 public shadow payload (`0x0403`), `Some` iff
    /// `ingress.event_kind == IngressEventKind::PublicShadow`.
    pub shadow: Option<ShadowIngressSkeletonEntry>,
}

impl Level1ReplayStep {
    /// Pairs `bundle.base.ingress` (`0x0402`) with `bundle.shadow_ingress` (`0x0403`) in strict
    /// 1:1 `step_index` order, failing closed on any missing, orphaned, or mismatched payload.
    ///
    /// # Errors
    /// Returns [`VerifyError::TraceCodec`] (`MalformedRecord`) on any linkage mismatch.
    pub fn from_bundle(bundle: &Level1ShadowTraceBundle) -> Result<Vec<Self>, VerifyError> {
        let mut out = Vec::with_capacity(bundle.base.ingress.len());
        let mut sh_idx = 0usize;
        for &ing in &bundle.base.ingress {
            if ing.event_kind == IngressEventKind::PublicShadow {
                let Some(&sh) = bundle.shadow_ingress.get(sh_idx) else {
                    return Err(VerifyError::TraceCodec(TraceCodecError::MalformedRecord));
                };
                if ing.step_index != sh.step_index
                    || ing.now_unix_sec != sh.now_unix_sec
                    || ing.hop_budget != sh.hop_budget
                {
                    return Err(VerifyError::TraceCodec(TraceCodecError::MalformedRecord));
                }
                sh_idx += 1;
                out.push(Self {
                    ingress: ing,
                    shadow: Some(sh),
                });
            } else {
                out.push(Self {
                    ingress: ing,
                    shadow: None,
                });
            }
        }
        if sh_idx != bundle.shadow_ingress.len() {
            return Err(VerifyError::TraceCodec(TraceCodecError::MalformedRecord));
        }
        Ok(out)
    }

    /// Reassembles a sealable [`Level1ShadowTraceBundle`] from an arbitrary ordered subset of
    /// [`Level1ReplayStep`]s (preserving strict `0x0402`<->`0x0403` `step_index` linkage and
    /// `decay_unit_sec`).
    #[must_use]
    pub fn to_shadow_bundle(
        public_base_crc32: u32,
        decay_unit_sec: DecayUnitSec,
        records: Vec<ShadowTraceRecord>,
        steps: &[Self],
    ) -> Level1ShadowTraceBundle {
        let mut ingress = Vec::with_capacity(steps.len());
        let mut shadow_ingress = Vec::new();
        for step in steps {
            ingress.push(step.ingress);
            if let Some(sh) = step.shadow {
                shadow_ingress.push(sh);
            }
        }
        Level1ShadowTraceBundle {
            base: Level1TraceBundle {
                public_base_crc32,
                critical_overflow_count: 0,
                routine_coalesced_count: 0,
                records,
                ingress,
            },
            shadow_ingress,
            decay_unit_sec: decay_unit_sec.raw(),
            header_flags: 0,
        }
    }
}

fn execute_shadow_ingress_step(
    rt: &mut Runtime,
    step_index: u64,
    sh: &ShadowIngressSkeletonEntry,
) -> DerivationStep {
    let mut branch_inputs = [KernelInput::empty(); SHADOW_MAX_BRANCHES];
    for (i, dst) in branch_inputs.iter_mut().enumerate() {
        if ((sh.active_mask >> i) & 1) != 0 {
            *dst = sh.branches[i].to_kernel_input();
        }
    }
    let mut branches: [Option<ShadowBranchRequest<'_>>; SHADOW_MAX_BRANCHES] =
        [None, None, None, None];
    for i in 0..SHADOW_MAX_BRANCHES {
        if ((sh.active_mask >> i) & 1) != 0 {
            let b = &sh.branches[i];
            branches[i] = Some(ShadowBranchRequest {
                focus_id: SpaceId(b.focus_id),
                base_input: &branch_inputs[i],
                query_sig: b.query_sig,
                cost: b.cost,
                branch_tag: b.branch_tag,
                masked: b.is_masked(),
            });
        }
    }
    let shadow_tel = StaticTelemetrySource::with_faults(
        sh.telemetry_loads_q15,
        [
            (sh.telemetry_fault_mask & 0b01) != 0,
            (sh.telemetry_fault_mask & 0b10) != 0,
        ],
    );
    let mut hop_budget = StepBudget::new(sh.hop_budget);
    let first_idx = (sh.active_mask.trailing_zeros() as usize).min(SHADOW_MAX_BRANCHES - 1);
    let fallback_sid = SpaceId(sh.branches[first_idx].focus_id);
    let res = rt.step_shadow_public(
        ShadowStepRequest {
            branches,
            required_mask: sh.required_mask,
            telemetry: &shadow_tel,
            hop_budget: &mut hop_budget,
            now_unix_sec: WallClockSec::new(sh.now_unix_sec),
        },
        None,
    );
    let node_meta = |sid: SpaceId| {
        rt.graph()
            .node(sid)
            .map_or((RootDomain::State, 0), |n| (n.root_domain, n.depth))
    };

    match res {
        Ok(out) => {
            let target_sid = out.verdict.selected_slot().map_or(fallback_sid, |slot| {
                SpaceId(sh.branches[slot as usize].focus_id)
            });
            let (domain, layer_depth) = node_meta(target_sid);
            let epoch_delta = out
                .committed_outcome
                .as_ref()
                .map_or(0, |c| c.pulse.epoch_id.raw());
            DerivationStep {
                step_index,
                space_id: target_sid,
                domain,
                layer_depth,
                epoch_delta,
                outcome_lacuna: out.verdict.outcome_lacuna(),
                provenance_status: TraceProvenanceStatus::Valid,
                diverged_parent_slot: TRACE_NO_SLOT,
                diverged_parent_id: 0,
            }
        }
        Err(RuntimeError::RequiredParentUnavailable {
            space_id,
            parent_id,
        }) => {
            let (domain, layer_depth) = node_meta(space_id);
            let slot = rt
                .graph()
                .parents(space_id)
                .iter()
                .position(|&p| p == parent_id)
                .map_or(TRACE_NO_SLOT, |i| i as u8);
            let pid = if slot <= 3 { parent_id.0 } else { 0 };
            DerivationStep {
                step_index,
                space_id,
                domain,
                layer_depth,
                epoch_delta: 0,
                outcome_lacuna: Lacuna::Undefined,
                provenance_status: TraceProvenanceStatus::ProtectedViolation,
                diverged_parent_slot: slot,
                diverged_parent_id: pid,
            }
        }
        Err(_) => {
            let (domain, layer_depth) = node_meta(fallback_sid);
            DerivationStep {
                step_index,
                space_id: fallback_sid,
                domain,
                layer_depth,
                epoch_delta: 0,
                outcome_lacuna: Lacuna::Undefined,
                provenance_status: TraceProvenanceStatus::Disabled,
                diverged_parent_slot: TRACE_NO_SLOT,
                diverged_parent_id: 0,
            }
        }
    }
}

fn execute_replay_step(
    rt: &mut Runtime,
    step: &Level1ReplayStep,
    telemetry: &StaticTelemetrySource,
) -> DerivationStep {
    if step.ingress.event_kind == IngressEventKind::PublicShadow
        && let Some(sh) = step.shadow.as_ref()
    {
        return execute_shadow_ingress_step(rt, step.ingress.step_index, sh);
    }
    execute_ingress_entry(rt, &step.ingress, telemetry)
}

pub(crate) struct ReplayStepsOutput {
    pub(crate) records: Vec<ShadowTraceRecord>,
    pub(crate) derivations: Vec<DerivationStep>,
    pub(crate) critical_overflow_count: u64,
    pub(crate) routine_coalesced_count: u64,
}

pub(crate) fn replay_level1_steps_internal(
    bp: &GraphBlueprint,
    steps: &[Level1ReplayStep],
    decay_unit_sec: DecayUnitSec,
) -> Result<(Vec<ShadowTraceRecord>, Vec<DerivationStep>), VerifyError> {
    let out = replay_level1_steps_with_lru(bp, steps, decay_unit_sec, REPLAY_LRU_CAPACITY)?;
    Ok((out.records, out.derivations))
}

pub(crate) fn replay_level1_steps_with_lru(
    bp: &GraphBlueprint,
    steps: &[Level1ReplayStep],
    decay_unit_sec: DecayUnitSec,
    lru_capacity: usize,
) -> Result<ReplayStepsOutput, VerifyError> {
    if steps.is_empty() {
        return Err(VerifyError::EmptyIngress);
    }
    if steps.len() > MAX_LEVEL1_INGRESS_ENTRIES {
        return Err(VerifyError::StepLimitExceeded);
    }
    if lru_capacity == 0 {
        return Err(VerifyError::SegmentChainBroken);
    }
    let origin = WallClockSec::new(steps[0].ingress.now_unix_sec.saturating_sub(5));
    let mut rt = Runtime::new(
        bp,
        Box::new(NoopStateStore::new()),
        lru_capacity,
        decay_unit_sec,
        origin,
    )?;
    let telemetry = StaticTelemetrySource::new([1_024, 1_024]);
    let mut derivations = Vec::with_capacity(steps.len());
    for step in steps {
        derivations.push(execute_replay_step(&mut rt, step, &telemetry));
    }
    Ok(ReplayStepsOutput {
        records: rt.public_trace_store().snapshot_records(),
        derivations,
        critical_overflow_count: rt.public_trace_store().critical_overflow_count(),
        routine_coalesced_count: rt.public_trace_store().routine_coalesced_count(),
    })
}

pub(crate) fn replay_step_segments_continuous(
    bp: &GraphBlueprint,
    segment_steps: &[&[Level1ReplayStep]],
    decay_unit_sec: DecayUnitSec,
    lru_capacity: usize,
) -> Result<(Vec<ShadowTraceRecord>, Vec<DerivationStep>), VerifyError> {
    let first_step = segment_steps
        .iter()
        .find_map(|seg| seg.first())
        .ok_or(VerifyError::EmptyIngress)?;
    if lru_capacity == 0 {
        return Err(VerifyError::SegmentChainBroken);
    }
    let origin = WallClockSec::new(first_step.ingress.now_unix_sec.saturating_sub(5));
    let mut rt = Runtime::new(
        bp,
        Box::new(NoopStateStore::new()),
        lru_capacity,
        decay_unit_sec,
        origin,
    )?;
    let telemetry = StaticTelemetrySource::new([1_024, 1_024]);
    let mut all_records = Vec::new();
    let mut all_derivations = Vec::new();
    for seg in segment_steps {
        for step in *seg {
            all_derivations.push(execute_replay_step(&mut rt, step, &telemetry));
        }
        all_records.extend(rt.public_trace_store().snapshot_records());
        rt.clear_public_segment_window_for_replay();
    }
    Ok((all_records, all_derivations))
}

/// Decodes a BLAKE3-sealed Level-1 `LMNK` (`CONTAINER_PROFILE_TRACE = 3`) container and replays
/// its ingress skeleton (`0x0402` and optional `0x0403` width-4 public shadow ingress)
/// deterministically offline over `bp` using the default replay LRU capacity (`32`).
///
/// # Errors
/// Returns [`VerifyError`] on integrity/container failure, `public_base_crc32` mismatch, empty
/// ingress, step ceiling overflow, or runtime construction error.
pub fn replay_level1_skeleton(
    bp: &GraphBlueprint,
    l1_bytes: &[u8],
    digest_port: &dyn DigestPort,
) -> Result<Level1ReplayReport, VerifyError> {
    replay_level1_skeleton_with_lru(bp, l1_bytes, REPLAY_LRU_CAPACITY, digest_port)
}

/// Decodes a BLAKE3-sealed Level-1 `LMNK` (`CONTAINER_PROFILE_TRACE = 3`) container and replays
/// its ingress skeleton offline over `bp` with an explicit `lru_capacity`.
///
/// Fails closed (`deterministic_match = false`, `critical_overflow_detected = true`) whenever
/// either baseline or replay saturates `CriticalChannel` (`> 32` critical records), sealing the
/// silent drop blind spot.
///
/// # Errors
/// Returns [`VerifyError`] on integrity/container failure, invalid `lru_capacity`,
/// `public_base_crc32` mismatch, empty ingress, step ceiling overflow, or runtime error.
pub fn replay_level1_skeleton_with_lru(
    bp: &GraphBlueprint,
    l1_bytes: &[u8],
    lru_capacity: usize,
    digest_port: &dyn DigestPort,
) -> Result<Level1ReplayReport, VerifyError> {
    let (bundle, l1_digest) =
        decode_level1_shadow_trace_container(l1_bytes, digest_port).map_err(|e| match e {
            TraceCodecError::LimitExceeded => VerifyError::StepLimitExceeded,
            other => VerifyError::TraceCodec(other),
        })?;
    if bundle.base.ingress.is_empty() {
        return Err(VerifyError::EmptyIngress);
    }
    if bundle.base.ingress.len() > MAX_LEVEL1_INGRESS_ENTRIES {
        return Err(VerifyError::StepLimitExceeded);
    }

    let graph = TopologyGraph::from_blueprint(bp).map_err(RuntimeError::from)?;
    let observed_crc = graph.public_base_crc32();
    if bundle.base.public_base_crc32 != observed_crc {
        return Err(VerifyError::TopologyBaseMismatch {
            expected_crc32: bundle.base.public_base_crc32,
            observed_crc32: observed_crc,
        });
    }

    let steps = Level1ReplayStep::from_bundle(&bundle)?;
    let decay_unit = DecayUnitSec::new(bundle.decay_unit_sec);
    let ingress_history_wrapped = (bundle.header_flags & TRACE_HEADER_FLAG_INGRESS_WRAPPED) != 0;
    let run = replay_level1_steps_with_lru(bp, &steps, decay_unit, lru_capacity)?;
    let first_divergence = find_first_divergence_cell(&bundle.base.records, &run.records);
    let critical_overflow_detected =
        bundle.base.critical_overflow_count > 0 || run.critical_overflow_count > 0;
    let routine_count_mismatch = bundle.base.routine_coalesced_count != run.routine_coalesced_count;
    let deterministic_match = first_divergence.is_none()
        && !ingress_history_wrapped
        && !critical_overflow_detected
        && !routine_count_mismatch;

    Ok(Level1ReplayReport {
        deterministic_match,
        ingress_history_wrapped,
        critical_overflow_detected,
        public_base_crc32: observed_crc,
        level1_blake3: l1_digest,
        steps_replayed: steps.len(),
        replayed_records: run.records,
        derivations: run.derivations,
        first_divergence,
    })
}

pub(crate) struct DecodedChainedSegment {
    pub(crate) bundle: Level1ChainedSegmentBundle,
    pub(crate) steps: Vec<Level1ReplayStep>,
    pub(crate) digest: [u8; 32],
}

pub(crate) fn decode_and_verify_segment_chain(
    bp: &GraphBlueprint,
    segments: &[&[u8]],
    digest_port: &dyn DigestPort,
) -> Result<(u32, DecayUnitSec, Vec<DecodedChainedSegment>), VerifyError> {
    if segments.is_empty() {
        return Err(VerifyError::EmptyIngress);
    }
    let graph = TopologyGraph::from_blueprint(bp).map_err(RuntimeError::from)?;
    let observed_crc = graph.public_base_crc32();

    let mut decoded = Vec::with_capacity(segments.len());
    let mut expected_step = 0u64;
    let mut prev_digest = [0u8; 32];
    let mut expected_decay: Option<u32> = None;

    for (idx, seg_bytes) in segments.iter().enumerate() {
        let (bundle, seg_digest) = decode_level1_chained_segment_container(seg_bytes, digest_port)
            .map_err(|e| match e {
                TraceCodecError::LimitExceeded => VerifyError::StepLimitExceeded,
                other => VerifyError::TraceCodec(other),
            })?;
        if bundle.shadow.base.ingress.is_empty() {
            return Err(VerifyError::EmptyIngress);
        }
        if bundle.shadow.base.public_base_crc32 != observed_crc {
            return Err(VerifyError::TopologyBaseMismatch {
                expected_crc32: bundle.shadow.base.public_base_crc32,
                observed_crc32: observed_crc,
            });
        }
        let expected_seg_idx = u32::try_from(idx).map_err(|_| VerifyError::SegmentChainBroken)?;
        if bundle.chain.segment_index != expected_seg_idx
            || bundle.chain.start_step_index != expected_step
            || bundle.chain.prev_segment_blake3 != prev_digest
        {
            return Err(VerifyError::SegmentChainBroken);
        }
        match expected_decay {
            None => expected_decay = Some(bundle.shadow.decay_unit_sec),
            Some(d) if d == bundle.shadow.decay_unit_sec => {}
            Some(_) => return Err(VerifyError::SegmentChainBroken),
        }

        let steps = Level1ReplayStep::from_bundle(&bundle.shadow)?;
        for (local_i, step) in steps.iter().enumerate() {
            let want_step = expected_step
                .checked_add(local_i as u64)
                .ok_or(VerifyError::SegmentChainBroken)?;
            if step.ingress.step_index != want_step {
                return Err(VerifyError::SegmentChainBroken);
            }
        }
        let seg_end_step = expected_step
            .checked_add(steps.len() as u64)
            .ok_or(VerifyError::SegmentChainBroken)?;
        for rref in &bundle.retained_refs {
            if rref.step_index < expected_step || rref.step_index > seg_end_step {
                return Err(VerifyError::SegmentChainBroken);
            }
        }
        expected_step = seg_end_step;
        prev_digest = seg_digest;
        decoded.push(DecodedChainedSegment {
            bundle,
            steps,
            digest: seg_digest,
        });
    }

    Ok((
        observed_crc,
        DecayUnitSec::new(expected_decay.unwrap_or(0)),
        decoded,
    ))
}

/// Verifies hash-chain continuity across `segments` (`0x0400..=0x0404`, `0xFF01`) and replays the
/// entire multi-segment sequence continuously over a single [`Runtime`] configured with explicit
/// `lru_capacity`.
///
/// Fails closed on any segment tamper, missing segment, reorder, truncation, `start_step_index`
/// discontinuity, `prev_segment_blake3` mismatch, `public_base_crc32` mismatch, `lru_capacity == 0`,
/// ingress wrap, `CriticalChannel` saturation, or `RoutineChannel` coalescing loss.
///
/// # Errors
/// Returns [`VerifyError`] on decode, chain continuity, topology mismatch, or runtime error.
pub fn replay_level1_segments(
    bp: &GraphBlueprint,
    segments: &[&[u8]],
    lru_capacity: usize,
    digest_port: &dyn DigestPort,
) -> Result<ChainedSegmentReplayReport, VerifyError> {
    if lru_capacity == 0 {
        return Err(VerifyError::SegmentChainBroken);
    }
    let (observed_crc, decay_unit, decoded) =
        decode_and_verify_segment_chain(bp, segments, digest_port)?;
    replay_decoded_segments(bp, observed_crc, decay_unit, lru_capacity, &decoded)
}

fn replay_decoded_segments(
    bp: &GraphBlueprint,
    observed_crc: u32,
    decay_unit: DecayUnitSec,
    lru_capacity: usize,
    decoded: &[DecodedChainedSegment],
) -> Result<ChainedSegmentReplayReport, VerifyError> {
    let first_step = decoded
        .first()
        .and_then(|s| s.steps.first())
        .ok_or(VerifyError::EmptyIngress)?;
    let origin = WallClockSec::new(first_step.ingress.now_unix_sec.saturating_sub(5));
    let mut rt = Runtime::new(
        bp,
        Box::new(NoopStateStore::new()),
        lru_capacity,
        decay_unit,
        origin,
    )?;
    let telemetry = StaticTelemetrySource::new([1_024, 1_024]);

    let mut total_steps = 0usize;
    let mut total_ret_refs = 0usize;
    let mut any_wrapped = false;
    let mut any_crit_ovf = false;
    let mut any_rout_coal = false;
    let mut any_ret_ref_ovf = false;
    let mut first_divergence: Option<FirstDivergenceCell> = None;
    let mut first_diverging_segment: Option<usize> = None;
    let mut segment_digests = Vec::with_capacity(decoded.len());

    for (seg_idx, seg) in decoded.iter().enumerate() {
        segment_digests.push(seg.digest);
        for step in &seg.steps {
            let _ = execute_replay_step(&mut rt, step, &telemetry);
        }
        total_steps = total_steps.saturating_add(seg.steps.len());
        total_ret_refs = total_ret_refs.saturating_add(seg.bundle.retained_refs.len());

        let replayed_records = rt.public_trace_store().snapshot_records();
        let replayed_crit_ovf = rt.public_trace_store().critical_overflow_count();
        let replayed_rout_coal = rt.public_trace_store().routine_coalesced_count();

        let seg_wrapped = (seg.bundle.shadow.header_flags & TRACE_HEADER_FLAG_INGRESS_WRAPPED) != 0;
        let seg_ret_ovf =
            (seg.bundle.shadow.header_flags & TRACE_HEADER_FLAG_RETAINED_REFS_SATURATED) != 0;
        let seg_crit_ovf =
            seg.bundle.shadow.base.critical_overflow_count > 0 || replayed_crit_ovf > 0;
        let seg_rout_coal = seg.bundle.shadow.base.routine_coalesced_count > 0
            || replayed_rout_coal > 0
            || seg.bundle.shadow.base.routine_coalesced_count != replayed_rout_coal;

        any_wrapped |= seg_wrapped;
        any_crit_ovf |= seg_crit_ovf;
        any_rout_coal |= seg_rout_coal;
        any_ret_ref_ovf |= seg_ret_ovf;

        if first_divergence.is_none()
            && let Some(cell) =
                find_first_divergence_cell(&seg.bundle.shadow.base.records, &replayed_records)
        {
            first_divergence = Some(cell);
            first_diverging_segment = Some(seg_idx);
        }

        rt.clear_public_segment_window_for_replay();
    }

    let final_segment_blake3 = segment_digests.last().copied().unwrap_or([0u8; 32]);
    let deterministic_match = first_divergence.is_none()
        && !any_wrapped
        && !any_crit_ovf
        && !any_rout_coal
        && !any_ret_ref_ovf;

    Ok(ChainedSegmentReplayReport {
        deterministic_match,
        segments_replayed: decoded.len(),
        total_steps_replayed: total_steps,
        lru_capacity,
        ingress_history_wrapped: any_wrapped,
        critical_overflow_detected: any_crit_ovf,
        routine_coalescing_detected: any_rout_coal,
        retained_ref_overflow_detected: any_ret_ref_ovf,
        retained_refs_verified: total_ret_refs,
        public_base_crc32: observed_crc,
        final_segment_blake3,
        segment_digests,
        first_diverging_segment,
        first_divergence,
    })
}

/// Verifies hash-chain continuity across `segments` in a single pass, replays every step over a
/// single continuous [`Runtime`], and cryptographically verifies every `0x0405`
/// [`liminika_codec::TraceRetainedRefEntry`] against cold `.lmnkb` blobs stored in `blob_store`
/// (`domain_tag` + `0xFF01` BLAKE3 + optional `0xFF02` signature match, preserving
/// [`liminika_codec::RetainedStoreError`] `Lacuna::Exterior` vs `Lacuna::Undefined` semantics via
/// [`VerifyError::RetainedNode`]).
///
/// # Errors
/// Returns [`VerifyError`] on chain/replay error, missing cold `.lmnkb` blob, unknown future PQ
/// scheme (`Lacuna::Exterior`), tampered node, or `domain_tag` / BLAKE3 digest mismatch.
pub fn replay_level1_segments_with_retained_store(
    bp: &GraphBlueprint,
    segments: &[&[u8]],
    lru_capacity: usize,
    blob_store: &dyn LocalBlobStore,
    base_policy: &BaseArtifactPolicy,
    digest_port: &dyn DigestPort,
    sig_port: Option<&dyn SignatureVerifierPort>,
) -> Result<ChainedSegmentReplayReport, VerifyError> {
    if lru_capacity == 0 {
        return Err(VerifyError::SegmentChainBroken);
    }
    let (observed_crc, decay_unit, decoded) =
        decode_and_verify_segment_chain(bp, segments, digest_port)?;
    let report = replay_decoded_segments(bp, observed_crc, decay_unit, lru_capacity, &decoded)?;
    let fallback_sig = RejectAllSignatureVerifier;
    let verifier = sig_port.unwrap_or(&fallback_sig);

    for seg in &decoded {
        for rref in &seg.bundle.retained_refs {
            let key = public_retained_blob_key(&rref.node_blake3);
            let Some(raw) = blob_store
                .get_blob(&key, PUBLIC_RETAINED_LEAF_MAX_BYTES as u64)
                .map_err(|e| VerifyError::TraceCodec(TraceCodecError::Storage(e)))?
            else {
                return Err(VerifyError::TraceCodec(TraceCodecError::MissingBlob));
            };
            decode_public_retained_node_lmnkb(
                &raw,
                rref.domain_tag,
                Some(&rref.node_blake3),
                base_policy,
                digest_port,
                verifier,
            )
            .map_err(VerifyError::RetainedNode)?;
        }
    }
    Ok(report)
}

/// Runs Level-1 skeleton replay and verifies + decrypts the opt-in bound Level-2 `LMSR` AEAD
/// snapshot stored under `blob_key` in `blob_store` using `keys`.
///
/// Returns both the public [`Level1ReplayReport`] and the `EA-04` move-only drop-scrubbing
/// [`ConfinedReplaySnapshot`].
///
/// # Errors
/// Returns [`VerifyError`] on Level-1 failure, missing/corrupt Level-2 blob, wrong key-wrap
/// provider, cross-format `LMSL` input, or `(public_base_crc32, level1_blake3)` binding mismatch.
pub fn replay_level2_sealed_snapshot<C>(
    bp: &GraphBlueprint,
    l1_bytes: &[u8],
    blob_store: &dyn LocalBlobStore,
    blob_key: &str,
    keys: &dyn liminika_codec::DekWrapPort,
    crypto: &C,
) -> Result<(Level1ReplayReport, ConfinedReplaySnapshot), VerifyError>
where
    C: DigestPort + AeadCipherPort,
{
    let l1_report = replay_level1_skeleton(bp, l1_bytes, crypto)?;
    let snap = load_level2_replay_blob(
        blob_store,
        blob_key,
        l1_report.public_base_crc32,
        l1_report.level1_blake3,
        keys,
        crypto,
    )
    .map_err(|e| match e {
        liminika_codec::TraceCodecError::BindingMismatch => VerifyError::Level2BindingMismatch,
        other => VerifyError::TraceCodec(other),
    })?;
    Ok((l1_report, snap))
}

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_codec::{
        CoreCryptoError, HashScheme, PageLocator, SpaceBlueprint,
        encode_level1_shadow_trace_container,
    };
    use liminika_kernel::{
        KernelMode, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec,
        ResidualPolicy, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS,
    };
    use liminika_liminal::{
        LACUNA_CODE_INTERIOR, PORT_OBS_FLAG_VETOED, PolicyTag, PublicShadowFrame,
        SHADOW_BRANCH_FLAG_VETOED, ScopeFrame, ScopeMasks, ShadowBranch, TemporalKind,
    };

    struct UnitReplayCipher;

    impl DigestPort for UnitReplayCipher {
        fn digest_chunks(
            &self,
            scheme: HashScheme,
            chunks: &[&[u8]],
            out: &mut [u8],
        ) -> Result<usize, CoreCryptoError> {
            let need = scheme.digest_len();
            if out.len() < need {
                return Err(CoreCryptoError::BufferTooSmall);
            }
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for chunk in chunks {
                for &b in *chunk {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(0x0000_0100_0000_01B3);
                }
            }
            for (i, w) in out[..32].as_chunks_mut::<8>().0.iter_mut().enumerate() {
                w.copy_from_slice(&h.wrapping_add(i as u64).to_le_bytes());
            }
            Ok(need)
        }
    }

    fn minimal_public_blueprint() -> GraphBlueprint {
        let mut topo = SpaceTopology::empty();
        topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
        topo.port_count = 2;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
        topo.recompute_masks();
        topo.lane_count = 1;
        topo.lanes[0] = LaneSpec::new(0b0011, 0b0001, 64, LANE_FLAG_BYPASS_OK);
        GraphBlueprint {
            spaces: vec![SpaceBlueprint {
                name: "pub_root".to_string(),
                parents: Vec::new(),
                required_parent_mask: 0,
                role_flags: PORT_ROLE_ANCHOR,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0x1111_2222,
                space_tag: 1,
                topology: topo,
                bound_specs: [PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40); 2],
                residual: ResidualPolicy::new(KernelMode::Residual, 1, 8, 0),
                page_locator: PageLocator {
                    blueprint_rel: "pub_root.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: None,
                absence_mode: None,
                root_domain: None,
            }],
            cross_links: Vec::new(),
        }
    }

    #[test]
    fn port_obs_flag_vetoed_fails_closed_across_live_replay_and_lv0() {
        let bp = minimal_public_blueprint();
        let origin = WallClockSec::new(1_770_000_000);
        let tel = StaticTelemetrySource::new([1_024, 1_024]);
        let cipher = UnitReplayCipher;
        let mut rt = Runtime::new(
            &bp,
            Box::new(NoopStateStore::new()),
            16,
            DecayUnitSec::DISABLED,
            origin,
        )
        .expect("rt");
        let mut veto_in = KernelInput::empty();
        veto_in.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b0001,
            read: 0b0001,
            write: 0,
        });
        veto_in.observations[0].locality_sig = 0x1111_2222;
        veto_in.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
        veto_in.observations[0].confidence_q7 = 100;
        veto_in.observations[0].obs_flags = PORT_OBS_FLAG_VETOED;

        let mut clean_in = veto_in;
        clean_in.observations[0].obs_flags = 0;

        let mut hb = StepBudget::new(6);
        let out = rt
            .step_shadow_public(
                ShadowStepRequest {
                    branches: [
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(0),
                            base_input: &veto_in,
                            query_sig: 0x1111_2222,
                            cost: 5,
                            branch_tag: 0xA001,
                            masked: false,
                        }),
                        Some(ShadowBranchRequest {
                            focus_id: SpaceId(0),
                            base_input: &clean_in,
                            query_sig: 0x1111_2222,
                            cost: 10,
                            branch_tag: 0xA002,
                            masked: false,
                        }),
                        None,
                        None,
                    ],
                    required_mask: 0b0001,
                    telemetry: &tel,
                    hop_budget: &mut hb,
                    now_unix_sec: origin.saturating_add_sec(10),
                },
                None,
            )
            .expect("vetoed required branch step");
        let lv0_ref = PublicShadowFrame::try_new(
            [
                ShadowBranch {
                    lacuna: Lacuna::Interior,
                    flags: SHADOW_BRANCH_FLAG_VETOED,
                    cost: 5,
                    branch_tag: 0xA001,
                },
                ShadowBranch {
                    lacuna: Lacuna::Interior,
                    flags: 0,
                    cost: 10,
                    branch_tag: 0xA002,
                },
                ShadowBranch::inactive(),
                ShadowBranch::inactive(),
            ],
            0b0011,
            0b0001,
        )
        .expect("lv0 ref")
        .select_best();
        assert_eq!(out.lifecycle, crate::TxLifecycleState::Disabled);
        assert!(out.committed_outcome.is_none());
        assert_eq!(out.verdict.status(), ShadowStatus::Undefined);
        assert_eq!(out.verdict.status(), lv0_ref.status());
        assert_eq!(out.verdict.selected_slot(), None);
        assert_eq!(out.verdict.why_rejected_mask(), lv0_ref.why_rejected_mask());

        let bundle = rt.to_level1_shadow_trace_bundle();
        let raw = encode_level1_shadow_trace_container(&bundle, &cipher).expect("encode");
        let rep = replay_level1_skeleton(&bp, &raw, &cipher).expect("replay");
        assert!(rep.deterministic_match);
        assert!(!rep.ingress_history_wrapped);
        assert_eq!(rep.replayed_records, bundle.base.records);
    }

    #[test]
    fn decay_unit_sec_and_ingress_wrap_flag_roundtrip_and_replay() {
        let bp = minimal_public_blueprint();
        let origin = WallClockSec::new(1_770_000_000);
        let tel = StaticTelemetrySource::new([1_024, 1_024]);
        let cipher = UnitReplayCipher;

        // 1. Non-zero DecayUnitSec(60) across multi-step absence gap replays bit-for-bit.
        let mut rt = Runtime::new(
            &bp,
            Box::new(NoopStateStore::new()),
            16,
            DecayUnitSec::new(60),
            origin,
        )
        .expect("rt decay");
        let mut ext_in = KernelInput::empty();
        ext_in.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b0001,
            read: 0b0001,
            write: 0,
        });
        ext_in.observations[0].locality_sig = 0x1111_2222;
        ext_in.observations[0].lacuna_code = liminika_liminal::LACUNA_CODE_EXTERIOR;
        ext_in.observations[0].conflict_q7 = 48;
        ext_in.observations[0].confidence_q7 = 100;

        for dt in [10u64, 600, 1_800] {
            let mut hb = StepBudget::new(6);
            let _ = rt
                .step_shadow_public(
                    ShadowStepRequest {
                        branches: [
                            Some(ShadowBranchRequest {
                                focus_id: SpaceId(0),
                                base_input: &ext_in,
                                query_sig: 0x1111_2222,
                                cost: 8,
                                branch_tag: dt as u32,
                                masked: false,
                            }),
                            None,
                            None,
                            None,
                        ],
                        required_mask: 0,
                        telemetry: &tel,
                        hop_budget: &mut hb,
                        now_unix_sec: origin.saturating_add_sec(dt),
                    },
                    None,
                )
                .expect("decay shadow step");
        }
        let bundle = rt.to_level1_shadow_trace_bundle();
        assert_eq!(bundle.decay_unit_sec, 60);
        assert_eq!(bundle.header_flags, 0);
        let raw = encode_level1_shadow_trace_container(&bundle, &cipher).expect("encode decay");
        let rep = replay_level1_skeleton(&bp, &raw, &cipher).expect("replay decay");
        assert!(rep.deterministic_match);
        assert!(!rep.ingress_history_wrapped);
        assert_eq!(rep.replayed_records, bundle.base.records);

        // 2. Ring wrap-around (> 256 steps) latches TRACE_HEADER_FLAG_INGRESS_WRAPPED and prevents
        //    false deterministic_match claims during genesis replay.
        let mut rt_wrap = Runtime::new(
            &bp,
            Box::new(NoopStateStore::new()),
            16,
            DecayUnitSec::DISABLED,
            origin,
        )
        .expect("rt wrap");
        let total_steps = crate::trace::INGRESS_RING_DEFAULT_CAPACITY + 5;
        for i in 0..total_steps {
            let mut hb = StepBudget::new(4);
            let _ = rt_wrap
                .step_shadow_public(
                    ShadowStepRequest {
                        branches: [
                            Some(ShadowBranchRequest {
                                focus_id: SpaceId(0),
                                base_input: &ext_in,
                                query_sig: 0x1111_2222,
                                cost: 8,
                                branch_tag: i as u32,
                                masked: false,
                            }),
                            None,
                            None,
                            None,
                        ],
                        required_mask: 0,
                        telemetry: &tel,
                        hop_budget: &mut hb,
                        now_unix_sec: origin.saturating_add_sec(5 + i as u64),
                    },
                    None,
                )
                .expect("wrap step");
        }
        let wrap_bundle = rt_wrap.to_level1_shadow_trace_bundle();
        assert_ne!(
            wrap_bundle.header_flags & TRACE_HEADER_FLAG_INGRESS_WRAPPED,
            0
        );
        let wrap_raw =
            encode_level1_shadow_trace_container(&wrap_bundle, &cipher).expect("encode wrap");
        let wrap_rep = replay_level1_skeleton(&bp, &wrap_raw, &cipher).expect("replay wrap");
        assert!(wrap_rep.ingress_history_wrapped);
        assert!(!wrap_rep.deterministic_match);
    }
}
