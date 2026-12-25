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
//! - **Level 2 (Opt-In `LMR2` AEAD Replay)**: verifies Level-1 binding and decrypts the matching
//!   independent-signature `LMR2` snapshot from [`liminika_codec::LocalBlobStore`] under
//!   [`liminika_codec::SlotKek`], returning an `EA-04` move-only drop-scrubbing
//!   [`liminika_codec::ConfinedReplaySnapshot`].

use liminika_codec::{
    ConfinedReplaySnapshot, GraphBlueprint, IngressEventKind, IngressSkeletonEntry,
    Level1ShadowTraceBundle, Level1TraceBundle, LocalBlobStore, MAX_LEVEL1_INGRESS_ENTRIES,
    RootDomain, ShadowIngressSkeletonEntry, ShadowTraceRecord, SlotKek, StateSealCipher,
    TRACE_FLAG_CUTOFF, TRACE_FLAG_EGRESS_BLOCKED, TRACE_FLAG_FAULT_ISOLATED,
    TRACE_FLAG_REQUIRED_PARENT_UNAVAILABLE, TRACE_NO_SLOT, TraceCodecError, TraceProvenanceStatus,
    decode_level1_shadow_trace_container, load_level2_replay_blob,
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
    /// `true` iff every replayed [`ShadowTraceRecord`] matched the baseline container bit-for-bit.
    pub deterministic_match: bool,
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
        let is_anomalous = rec.shadow_status == ShadowStatus::Undefined.code()
            || rec.outcome_lacuna == Lacuna::Undefined.code()
            || rec.provenance_status != TraceProvenanceStatus::Valid.code()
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
    /// [`Level1ReplayStep`]s (preserving strict `0x0402`<->`0x0403` `step_index` linkage).
    #[must_use]
    pub fn to_shadow_bundle(
        public_base_crc32: u32,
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

pub(crate) fn replay_level1_steps_internal(
    bp: &GraphBlueprint,
    steps: &[Level1ReplayStep],
) -> Result<(Vec<ShadowTraceRecord>, Vec<DerivationStep>), VerifyError> {
    if steps.is_empty() {
        return Err(VerifyError::EmptyIngress);
    }
    if steps.len() > MAX_LEVEL1_INGRESS_ENTRIES {
        return Err(VerifyError::StepLimitExceeded);
    }
    let origin = WallClockSec::new(steps[0].ingress.now_unix_sec.saturating_sub(5));
    let mut rt = Runtime::new(
        bp,
        Box::new(NoopStateStore::new()),
        REPLAY_LRU_CAPACITY,
        DecayUnitSec::DISABLED,
        origin,
    )?;
    let telemetry = StaticTelemetrySource::new([1_024, 1_024]);
    let mut derivations = Vec::with_capacity(steps.len());
    for step in steps {
        derivations.push(execute_replay_step(&mut rt, step, &telemetry));
    }
    Ok((rt.public_trace_store().snapshot_records(), derivations))
}

/// Decodes a BLAKE3-sealed Level-1 `LMNK` (`CONTAINER_PROFILE_TRACE = 3`) container and replays
/// its ingress skeleton (`0x0402` and optional `0x0403` width-4 public shadow ingress)
/// deterministically offline over `bp`.
///
/// # Errors
/// Returns [`VerifyError`] on integrity/container failure, `public_base_crc32` mismatch, empty
/// ingress, step ceiling overflow, or runtime construction error.
pub fn replay_level1_skeleton(
    bp: &GraphBlueprint,
    l1_bytes: &[u8],
    cipher: &dyn StateSealCipher,
) -> Result<Level1ReplayReport, VerifyError> {
    let (bundle, l1_digest) =
        decode_level1_shadow_trace_container(l1_bytes, cipher).map_err(|e| match e {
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
    let (replayed_records, derivations) = replay_level1_steps_internal(bp, &steps)?;
    let first_divergence = find_first_divergence_cell(&bundle.base.records, &replayed_records);
    let deterministic_match = first_divergence.is_none();

    Ok(Level1ReplayReport {
        deterministic_match,
        public_base_crc32: observed_crc,
        level1_blake3: l1_digest,
        steps_replayed: steps.len(),
        replayed_records,
        derivations,
        first_divergence,
    })
}

/// Runs Level-1 skeleton replay and verifies + decrypts the opt-in bound Level-2 `LMR2` AEAD
/// snapshot stored under `blob_key` in `blob_store` using `kek`.
///
/// Returns both the public [`Level1ReplayReport`] and the `EA-04` move-only drop-scrubbing
/// [`ConfinedReplaySnapshot`].
///
/// # Errors
/// Returns [`VerifyError`] on Level-1 failure, missing/corrupt Level-2 blob, wrong `SlotKek`,
/// cross-format `LMSL` input, or `(public_base_crc32, level1_blake3)` binding mismatch.
pub fn replay_level2_sealed_snapshot(
    bp: &GraphBlueprint,
    l1_bytes: &[u8],
    blob_store: &dyn LocalBlobStore,
    blob_key: &str,
    kek: &SlotKek,
    cipher: &dyn StateSealCipher,
) -> Result<(Level1ReplayReport, ConfinedReplaySnapshot), VerifyError> {
    let l1_report = replay_level1_skeleton(bp, l1_bytes, cipher)?;
    let snap = load_level2_replay_blob(
        blob_store,
        blob_key,
        l1_report.public_base_crc32,
        l1_report.level1_blake3,
        kek,
        cipher,
    )
    .map_err(|e| match e {
        liminika_codec::TraceCodecError::BindingMismatch => VerifyError::Level2BindingMismatch,
        other => VerifyError::TraceCodec(other),
    })?;
    Ok((l1_report, snap))
}
