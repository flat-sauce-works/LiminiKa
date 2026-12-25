// name: substrate/interpretation/runtime/src/verify/replay.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Two-level deterministic `Ingress-Snapshot` Replay engine (`0 unsafe`, `0 float`, `0 std::fs`,
//! WASM-compatible):
//! - **Level 1 (Skeleton Replay)**: decodes BLAKE3-sealed `LMNK` (`CONTAINER_PROFILE_TRACE = 3`)
//!   trace + ingress skeleton containers, replays offline over an isolated in-memory
//!   [`crate::Runtime`], proves bit-exact determinism (`INV-10`), and pinpoints
//!   [`crate::FirstDivergenceCell`] including `ProvenancePin4` parent-divergence coordinates
//!   without decrypting Level-2 payloads. Current Level-1 Skeleton Replay scope covers single-space
//!   `step_space` / `step_probe` ingress sequences; multi-branch shadow and residency-release
//!   replay extensions are planned for `v1.1+`.
//! - **Level 2 (Opt-In `LMR2` AEAD Replay)**: verifies Level-1 binding and decrypts the matching
//!   independent-signature `LMR2` snapshot from [`liminika_codec::LocalBlobStore`] under
//!   [`liminika_codec::SlotKek`], returning an `EA-04` move-only drop-scrubbing
//!   [`liminika_codec::ConfinedReplaySnapshot`].

use liminika_codec::{
    ConfinedReplaySnapshot, GraphBlueprint, IngressEventKind, IngressSkeletonEntry, LocalBlobStore,
    MAX_LEVEL1_INGRESS_ENTRIES, RootDomain, ShadowTraceRecord, SlotKek, StateSealCipher,
    TRACE_FLAG_CUTOFF, TRACE_FLAG_EGRESS_BLOCKED, TRACE_FLAG_FAULT_ISOLATED,
    TRACE_FLAG_REQUIRED_PARENT_UNAVAILABLE, TRACE_NO_SLOT, TraceProvenanceStatus,
    decode_level1_trace_container, load_level2_replay_blob,
};
use liminika_liminal::{Lacuna, ShadowStatus};

use crate::clock::{DecayUnitSec, WallClockSec};
use crate::runtime::{Runtime, RuntimeError, SimulationProbe};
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

/// Decodes a BLAKE3-sealed Level-1 `LMNK` (`CONTAINER_PROFILE_TRACE = 3`) container and replays
/// its ingress skeleton deterministically offline over `bp`.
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
        decode_level1_trace_container(l1_bytes, cipher).map_err(|e| match e {
            liminika_codec::TraceCodecError::LimitExceeded => VerifyError::StepLimitExceeded,
            other => VerifyError::TraceCodec(other),
        })?;
    if bundle.ingress.is_empty() {
        return Err(VerifyError::EmptyIngress);
    }
    if bundle.ingress.len() > MAX_LEVEL1_INGRESS_ENTRIES {
        return Err(VerifyError::StepLimitExceeded);
    }

    let graph = TopologyGraph::from_blueprint(bp).map_err(RuntimeError::from)?;
    let observed_crc = graph.public_base_crc32();
    if bundle.public_base_crc32 != observed_crc {
        return Err(VerifyError::TopologyBaseMismatch {
            expected_crc32: bundle.public_base_crc32,
            observed_crc32: observed_crc,
        });
    }

    let origin = WallClockSec::new(bundle.ingress[0].now_unix_sec.saturating_sub(5));
    let mut rt = Runtime::new(
        bp,
        Box::new(NoopStateStore::new()),
        REPLAY_LRU_CAPACITY,
        DecayUnitSec::DISABLED,
        origin,
    )?;
    let telemetry = StaticTelemetrySource::new([1_024, 1_024]);

    let mut derivations = Vec::with_capacity(bundle.ingress.len());
    for entry in &bundle.ingress {
        derivations.push(execute_ingress_entry(&mut rt, entry, &telemetry));
    }

    let replayed_records = rt.public_trace_store().snapshot_records();
    let first_divergence = find_first_divergence_cell(&bundle.records, &replayed_records);
    let deterministic_match = first_divergence.is_none();

    Ok(Level1ReplayReport {
        deterministic_match,
        public_base_crc32: observed_crc,
        level1_blake3: l1_digest,
        steps_replayed: bundle.ingress.len(),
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
