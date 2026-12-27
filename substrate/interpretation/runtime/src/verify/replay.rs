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
    TRACE_FLAG_REQUIRED_PARENT_UNAVAILABLE, TRACE_HEADER_FLAG_INGRESS_WRAPPED, TRACE_NO_SLOT,
    TraceCodecError, TraceProvenanceStatus, decode_level1_shadow_trace_container,
    load_level2_replay_blob, root_domain_from_code, shadow_status_from_code,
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
    /// `true` iff every replayed [`ShadowTraceRecord`] matched the baseline container bit-for-bit
    /// and the recorded ingress history was complete from genesis (`!ingress_history_wrapped`).
    pub deterministic_match: bool,
    /// `true` iff the source `TraceHeader` signaled `TRACE_HEADER_FLAG_INGRESS_WRAPPED`, meaning
    /// earliest ingress steps were evicted by ring wrap-around before export.
    pub ingress_history_wrapped: bool,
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

pub(crate) fn replay_level1_steps_internal(
    bp: &GraphBlueprint,
    steps: &[Level1ReplayStep],
    decay_unit_sec: DecayUnitSec,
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
        decay_unit_sec,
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
    let decay_unit = DecayUnitSec::new(bundle.decay_unit_sec);
    let ingress_history_wrapped = (bundle.header_flags & TRACE_HEADER_FLAG_INGRESS_WRAPPED) != 0;
    let (replayed_records, derivations) = replay_level1_steps_internal(bp, &steps, decay_unit)?;
    let first_divergence = find_first_divergence_cell(&bundle.base.records, &replayed_records);
    let deterministic_match = first_divergence.is_none() && !ingress_history_wrapped;

    Ok(Level1ReplayReport {
        deterministic_match,
        ingress_history_wrapped,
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

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_codec::{
        CryptoError, HashAlgorithm, PageLocator, SpaceBlueprint,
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

    impl StateSealCipher for UnitReplayCipher {
        fn digest(&self, algo: HashAlgorithm, data: &[u8]) -> [u8; 32] {
            self.digest_chunks(algo, &[data])
        }

        fn digest_chunks(&self, _alg: HashAlgorithm, chunks: &[&[u8]]) -> [u8; 32] {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for chunk in chunks {
                for &b in *chunk {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(0x0000_0100_0000_01B3);
                }
            }
            let mut out = [0u8; 32];
            for (i, w) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                w.copy_from_slice(&h.wrapping_add(i as u64).to_le_bytes());
            }
            out
        }

        fn seal_aead_in_place(
            &self,
            _key: &[u8; 32],
            _nonce: &[u8; 24],
            _aad: &[u8],
            _buffer: &mut [u8],
        ) -> Result<[u8; 16], CryptoError> {
            Err(CryptoError::AeadAuthFailed)
        }

        fn open_aead_in_place(
            &self,
            _key: &[u8; 32],
            _nonce: &[u8; 24],
            _aad: &[u8],
            _buffer: &mut [u8],
            _tag: &[u8; 16],
        ) -> Result<(), CryptoError> {
            Err(CryptoError::AeadAuthFailed)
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
