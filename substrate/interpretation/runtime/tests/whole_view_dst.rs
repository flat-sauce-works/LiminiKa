// name: substrate/interpretation/runtime/tests/whole_view_dst.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Whole-view deterministic adversarial simulation tests (Dynamic Verification Envelope) for
//! `liminika-runtime` (`0` external deps, `0` `std::fs`, `< 1 s` CI).
//!
//! Exercises five independent deterministic checks with a fixed-seed `SplitMix64` generator,
//! injectable persistent store faults, and a bounded delta-debugging shrinker:
//! 1. `NonInterferenceCheck`: paired-run bit-exact `PublicOnly` invariance under confined churn.
//! 2. `ParityVerifier`: `Paged(lru=2)` vs `Unpaged(lru=16)` bit-exact state and pulse parity.
//! 3. `RollbackInvariantCheck`: transactional runtime + store rollback on slot-hook and I/O faults.
//! 4. `TaintConfinementCheck`: triad clearance veto, dynamic-secret redaction, and leak-trap checks.
//! 5. `BrokerProtectionCheck`: asymmetric multi-axis contention, focused-floor protection, and
//!    `tightest_axis_for_mask` brute-force parity.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use liminika_kernel::{
    KernelInput, KernelMode, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE,
    PORT_ROLE_TEMPORAL, PORT_ROLE_TIMELESS, PORT_ROLE_TOPOLOGY_VIEW, PhysicalBoundSpec, PortSpec,
    ResidualPolicy, SpaceTopology, StepBudget, TOPOLOGY_FLAG_ALLOW_BYPASS, TOPOLOGY_FLAG_TIMELESS,
};
use liminika_liminal::{
    BoundaryPulse, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LogicalEpoch,
    POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET,
    POLICY_TAG_UNTRUSTED_IN, PolicyTag, Q7_UNIT, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS,
    RESTRICT_PINNED, ScopeFrame, TagClause, TemporalKind,
};
use liminika_runtime::{
    AbsenceClockMode, AxisId, AxisReading, BoundaryStrain, BrokerAction, BrokerClient,
    BrokerPolicy, BrokerRecencyView, ClientId, CrossBoundaryLinkBlueprint, DecayUnitSec,
    DormantSpaceState, ExecutorSlotHook, ExecutorSlotId, GraphBlueprint, HoldTicks,
    MAX_BROKER_AXES, MapFilter, MapTelemetrySnapshot, NoopStateStore, OffloadTier,
    OverlaySpawnRequest, PageLocator, PagerError, PersistenceMode, RUNTIME_BOUND_AXES,
    ReclaimResult, Runtime, RuntimeError, SlotHookError, SlotHookErrorKind, SpaceBlueprint,
    SpaceId, SpaceStateStore, StateLoadExpectation, StateStoreError, StateVerificationFailure,
    StaticTelemetrySource, StepRequest, TelemetryScope, WallClockSec, WarmPoolViewStats,
};

const DEFAULT_DST_SEEDS: usize = 32;
const DEFAULT_OPS_PER_SEED: usize = 64;
const MAX_SHRINK_EVALS: usize = 256;
const SECRET_CANARY_NAME: &str = "secret_canary_confined";
const SECRET_CANARY_SIG: u32 = 0x5EC0_CA4A;

// ---------------------------------------------------------------------------
// Inline SplitMix64 PRNG (0 external deps) & seed environment configuration
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    fn range_usize(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }

    fn chance(&mut self, numerator: u32, denominator: u32) -> bool {
        (self.next_u32() % denominator.max(1)) < numerator
    }
}

fn configured_seeds() -> Vec<u64> {
    if let Ok(single) = std::env::var("LMNK_DST_SEED")
        && let Ok(parsed) = single.trim().parse::<u64>()
    {
        return vec![parsed];
    }
    let count = std::env::var("LMNK_DST_SEEDS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(DEFAULT_DST_SEEDS);
    (0..count)
        .map(|i| 0xD570_0000_0000_0001u64.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9)))
        .collect()
}

// ---------------------------------------------------------------------------
// Bounded Delta-Debugging Shrinker (~50 lines, preserves exact FailureKind)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FailureKind {
    NonInterference,
    ParityMismatch,
    RollbackPolluted,
    TaintLeak,
    BrokerViolation,
    SyntheticTrigger,
}

#[derive(Debug, Clone)]
struct FailureReport {
    kind: FailureKind,
    detail: String,
}

fn ddmin_shrink<Op: Clone, F>(ops: &[Op], target: FailureKind, mut check: F) -> Vec<Op>
where
    F: FnMut(&[Op]) -> Option<FailureReport>,
{
    let mut best = ops.to_vec();
    let mut evals = 0usize;
    let mut chunks = 2usize;

    while best.len() >= 2 && evals < MAX_SHRINK_EVALS {
        let mut reduced = false;
        let step = best.len().div_ceil(chunks);
        let mut start = 0usize;
        while start < best.len() && evals < MAX_SHRINK_EVALS {
            let end = (start + step).min(best.len());
            if end - start == best.len() {
                break;
            }
            let mut cand = Vec::with_capacity(best.len() - (end - start));
            cand.extend_from_slice(&best[..start]);
            cand.extend_from_slice(&best[end..]);
            evals += 1;
            if check(&cand).is_some_and(|r| r.kind == target) {
                best = cand;
                chunks = chunks.saturating_sub(1).max(2);
                reduced = true;
                break;
            }
            start = end;
        }
        if !reduced {
            if chunks >= best.len() {
                break;
            }
            chunks = (chunks * 2).min(best.len());
        }
    }

    // Final single-element pass while budget allows.
    let mut idx = 0usize;
    while idx < best.len() && best.len() > 1 && evals < MAX_SHRINK_EVALS {
        let mut cand = Vec::with_capacity(best.len() - 1);
        cand.extend_from_slice(&best[..idx]);
        cand.extend_from_slice(&best[idx + 1..]);
        evals += 1;
        if check(&cand).is_some_and(|r| r.kind == target) {
            best = cand;
        } else {
            idx += 1;
        }
    }
    best
}

fn panic_with_shrunk_trace<Op: Clone + std::fmt::Debug, F>(
    suite_name: &str,
    seed: u64,
    ops: &[Op],
    first_failure: FailureReport,
    mut check: F,
) -> !
where
    F: FnMut(&[Op]) -> Option<FailureReport>,
{
    let shrunk = ddmin_shrink(ops, first_failure.kind, &mut check);
    let shrunk_detail = check(&shrunk)
        .map(|r| r.detail)
        .unwrap_or(first_failure.detail);
    panic!(
        "{suite_name} failed ({:?}) on seed {seed} (shrunk {} -> {} ops)\n\
         reason: {shrunk_detail}\n\
         repro: LMNK_DST_SEED={seed} cargo test --locked -p liminika-runtime --test whole_view_dst {suite_name}\n\
         minimal trace: {shrunk:#?}",
        first_failure.kind,
        ops.len(),
        shrunk.len(),
    );
}

// ---------------------------------------------------------------------------
// In-memory Persistent SpaceStateStore with injectable save/load faults
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct FaultyStoreInner {
    entries: BTreeMap<String, ([u8; 32], DormantSpaceState)>,
    fail_next_save: bool,
    fail_next_load: bool,
    corrupt_next_load: bool,
    fail_after_saves: Option<usize>,
    saves: usize,
    loads: usize,
}

#[derive(Debug, Clone, Default)]
struct FaultyMemStore {
    inner: Arc<Mutex<FaultyStoreInner>>,
}

impl FaultyMemStore {
    fn arm_fail_next_save(&self) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .fail_next_save = true;
    }

    fn arm_fail_next_load(&self) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .fail_next_load = true;
    }

    fn arm_corrupt_next_load(&self) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .corrupt_next_load = true;
    }

    fn arm_fail_after_saves(&self, remaining_ok_saves: usize) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .fail_after_saves = Some(remaining_ok_saves);
    }

    fn clear_faults(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.fail_next_save = false;
        inner.fail_next_load = false;
        inner.corrupt_next_load = false;
        inner.fail_after_saves = None;
    }

    fn snapshot_entries(&self) -> BTreeMap<String, DormantSpaceState> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .iter()
            .map(|(k, (_, v))| (k.clone(), v.clone()))
            .collect()
    }
}

fn dst_binding_bytes(spec: liminika_runtime::SpaceBindingSpec<'_>) -> [u8; 32] {
    let mut acc = Vec::new();
    acc.extend_from_slice(spec.blueprint_scope.as_bytes());
    acc.push(0);
    acc.extend_from_slice(spec.space_name.as_bytes());
    acc.push(spec.domain.code());
    acc.push(u8::from(spec.is_local_only));
    let mut out = [0u8; 32];
    for i in 0..8usize {
        acc.push(i as u8);
        let c = liminika_core::compute_crc32_ieee(&acc);
        out[i * 4..(i + 1) * 4].copy_from_slice(&c.to_le_bytes());
    }
    out
}

impl SpaceStateStore for FaultyMemStore {
    fn mode(&self) -> PersistenceMode {
        PersistenceMode::Persistent
    }

    fn compute_space_binding(&self, spec: liminika_runtime::SpaceBindingSpec<'_>) -> [u8; 32] {
        dst_binding_bytes(spec)
    }

    fn load_state(
        &self,
        rel_path: &str,
        expect: StateLoadExpectation,
    ) -> Result<Option<DormantSpaceState>, StateStoreError> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.fail_next_load {
            inner.fail_next_load = false;
            return Err(StateStoreError::Io(std::io::ErrorKind::Interrupted));
        }
        let Some((saved_bind, mut st)) = inner.entries.get(rel_path).cloned() else {
            return Ok(None);
        };
        if inner.corrupt_next_load {
            inner.corrupt_next_load = false;
            st.meta.topology_crc32 ^= 0x0001_0001;
        }
        if st.meta.topology_crc32 != expect.topology_crc32 {
            return Err(StateStoreError::VerificationFailed(
                StateVerificationFailure::TopologyCrcMismatch,
            ));
        }
        if saved_bind != expect.space_binding_blake3 {
            return Err(StateStoreError::VerificationFailed(
                StateVerificationFailure::SpaceBindingMismatch,
            ));
        }
        if !expect.is_local_only && st.has_confidential_markers() {
            return Err(StateStoreError::VerificationFailed(
                StateVerificationFailure::ConfidentialDowngradeDenied,
            ));
        }
        inner.loads += 1;
        Ok(Some(st))
    }

    fn save_state(
        &self,
        rel_path: &str,
        space_binding_blake3: [u8; 32],
        state: &DormantSpaceState,
    ) -> Result<(), StateStoreError> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.fail_next_save {
            inner.fail_next_save = false;
            return Err(StateStoreError::Io(std::io::ErrorKind::StorageFull));
        }
        if let Some(rem) = inner.fail_after_saves {
            if rem == 0 {
                inner.fail_after_saves = None;
                return Err(StateStoreError::Io(std::io::ErrorKind::WriteZero));
            }
            inner.fail_after_saves = Some(rem - 1);
        }
        inner
            .entries
            .insert(rel_path.to_string(), (space_binding_blake3, state.clone()));
        inner.saves += 1;
        Ok(())
    }
}

struct SelectiveSlotHook {
    fail_slot: Option<ExecutorSlotId>,
}

impl ExecutorSlotHook for SelectiveSlotHook {
    fn on_slot_evicted(&mut self, _space_id: SpaceId, _slot: ExecutorSlotId) {}

    fn on_slot_activated(
        &mut self,
        space_id: SpaceId,
        slot: ExecutorSlotId,
    ) -> Result<(), SlotHookError> {
        if self.fail_slot == Some(slot) {
            return Err(SlotHookError::new(
                SlotHookErrorKind::Unavailable,
                space_id,
                slot,
                None,
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Shared blueprint & input builders (strictly domain-agnostic)
// ---------------------------------------------------------------------------

fn default_bounds() -> [PhysicalBoundSpec; RUNTIME_BOUND_AXES] {
    [
        PhysicalBoundSpec::new(28_000, 2_048, 2, 16, 40),
        PhysicalBoundSpec::new(28_000, 2_048, 2, 16, 40),
    ]
}

fn default_residual() -> ResidualPolicy {
    ResidualPolicy::new(KernelMode::Strict, 2, 8, 0)
}

fn make_portable_egress_view_topo() -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 4;
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR | PORT_ROLE_TEMPORAL,
    );
    topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
    topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TOPOLOGY_VIEW);
    topo.ports[3] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_EGRESS_SINK),
        0,
        PORT_ROLE_TEMPORAL,
    );
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(0b1111, 0b0001, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

fn make_hub_topo() -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 7;
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR | PORT_ROLE_TEMPORAL,
    );
    topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
    topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TOPOLOGY_VIEW);
    topo.ports[3] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_EGRESS_SINK),
        0,
        PORT_ROLE_TEMPORAL,
    );
    topo.ports[4] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_SUBSPACE | PORT_ROLE_TEMPORAL);
    topo.ports[5] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_SUBSPACE | PORT_ROLE_TEMPORAL);
    topo.ports[6] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_SUBSPACE | PORT_ROLE_TEMPORAL);
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(0b111_1111, 0b0001, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

fn make_confined_secret_topo() -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 3;
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD | POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
        RESTRICT_PINNED | RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
        PORT_ROLE_ANCHOR | PORT_ROLE_TEMPORAL,
    );
    topo.ports[1] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
        RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
        PORT_ROLE_TEMPORAL,
    );
    topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TOPOLOGY_VIEW);
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(0b0111, 0b0001, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

fn build_mixed_blueprint() -> GraphBlueprint {
    let bounds = default_bounds();
    let res = default_residual();
    let hub = make_hub_topo();
    let portable = make_portable_egress_view_topo();
    let confined_space = make_confined_secret_topo();
    GraphBlueprint {
        spaces: vec![
            SpaceBlueprint {
                name: "portable_hub".to_string(),
                parents: Vec::new(),
                required_parent_mask: 0,
                role_flags: PORT_ROLE_ANCHOR,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0x1122_3300,
                space_tag: 1,
                topology: hub,
                bound_specs: bounds,
                residual: res,
                page_locator: PageLocator {
                    blueprint_rel: "portable_hub.lmnk".to_string(),
                    state_rel: Some("state/portable_hub.lmnkl".to_string()),
                },
                executor_slot: Some(ExecutorSlotId(10)),
                absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
                root_domain: None,
            },
            SpaceBlueprint {
                name: "portable_leaf_a".to_string(),
                parents: vec![liminika_runtime::ParentBinding { parent: 0, port: 4 }],
                required_parent_mask: 0,
                role_flags: PORT_ROLE_SUBSPACE,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0x2233_4401,
                space_tag: 2,
                topology: portable,
                bound_specs: bounds,
                residual: res,
                page_locator: PageLocator {
                    blueprint_rel: "portable_leaf_a.lmnk".to_string(),
                    state_rel: Some("state/portable_leaf_a.lmnkl".to_string()),
                },
                executor_slot: Some(ExecutorSlotId(11)),
                absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
                root_domain: None,
            },
            SpaceBlueprint {
                name: "portable_leaf_b".to_string(),
                parents: vec![liminika_runtime::ParentBinding { parent: 0, port: 5 }],
                required_parent_mask: 0,
                role_flags: PORT_ROLE_SUBSPACE,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0x3344_5502,
                space_tag: 3,
                topology: portable,
                bound_specs: bounds,
                residual: res,
                page_locator: PageLocator {
                    blueprint_rel: "portable_leaf_b.lmnk".to_string(),
                    state_rel: Some("state/portable_leaf_b.lmnkl".to_string()),
                },
                executor_slot: Some(ExecutorSlotId(12)),
                absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
                root_domain: None,
            },
            SpaceBlueprint {
                name: "portable_leaf_c".to_string(),
                parents: vec![liminika_runtime::ParentBinding { parent: 0, port: 6 }],
                required_parent_mask: 0,
                role_flags: PORT_ROLE_SUBSPACE,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0x4455_6603,
                space_tag: 4,
                topology: portable,
                bound_specs: bounds,
                residual: res,
                page_locator: PageLocator {
                    blueprint_rel: "portable_leaf_c.lmnk".to_string(),
                    state_rel: Some("state/portable_leaf_c.lmnkl".to_string()),
                },
                executor_slot: Some(ExecutorSlotId(13)),
                absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
                root_domain: None,
            },
            SpaceBlueprint {
                name: SECRET_CANARY_NAME.to_string(),
                parents: Vec::new(),
                required_parent_mask: 0,
                role_flags: PORT_ROLE_ANCHOR,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: true,
                locality_sig_hint: SECRET_CANARY_SIG,
                space_tag: 99,
                topology: confined_space,
                bound_specs: bounds,
                residual: res,
                page_locator: PageLocator {
                    blueprint_rel: "secret_canary_confined.lmnk".to_string(),
                    state_rel: Some("state/secret_canary_confined.lmnkl".to_string()),
                },
                executor_slot: Some(ExecutorSlotId(99)),
                absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
                root_domain: None,
            },
        ],
        cross_links: Vec::new(),
    }
}

fn make_public_input(sig: u32, exterior: bool, conflict_q7: u8) -> KernelInput {
    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::new(0b0011, 0b0111, 0);
    inp.observations[0].locality_sig = sig;
    inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    inp.observations[0].confidence_q7 = 100;
    inp.observations[1].locality_sig = sig ^ 0x00FF_00FF;
    inp.observations[1].lacuna_code = if exterior {
        LACUNA_CODE_EXTERIOR
    } else {
        LACUNA_CODE_INTERIOR
    };
    inp.observations[1].confidence_q7 = 96;
    inp.observations[1].conflict_q7 = conflict_q7;
    inp
}

fn make_confined_secret_input(sig: u32, conflict_q7: u8) -> KernelInput {
    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::new(0b0011, 0b0111, 0);
    inp.observations[0].locality_sig = sig;
    inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    inp.observations[0].confidence_q7 = 110;
    inp.observations[0].policy_tag = POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
    inp.observations[0].restrict_mask = RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
    inp.observations[1].locality_sig = sig;
    inp.observations[1].lacuna_code = LACUNA_CODE_EXTERIOR;
    inp.observations[1].confidence_q7 = 115;
    inp.observations[1].conflict_q7 = conflict_q7;
    inp.observations[1].policy_tag = POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
    inp.observations[1].restrict_mask = RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
    inp
}

// ---------------------------------------------------------------------------
// 1. NonInterferenceCheck (Paired-World PublicOnly Invariance + Leak Canary)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum PairedWorldOp {
    PublicStep {
        space_idx: u32,
        sig: u32,
        exterior: bool,
        conflict_q7: u8,
        dt_sec: u64,
    },
    ConfinedBurst {
        steps: u8,
        sig: u32,
        conflict_q7: u8,
        extra_clock_sec: u64,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PublicViewDigest {
    macro_epoch: LogicalEpoch,
    physical_clock_present: bool,
    live_telemetry: MapTelemetrySnapshot,
    prior_telemetry: MapTelemetrySnapshot,
    boundary_strain: BoundaryStrain,
    prior_boundary_strain: BoundaryStrain,
    deviation_windows: Vec<Option<u32>>,
    deviation_coactivity_01: Option<(u32, u32)>,
    overlay_summary_exposed: bool,
    promoted_overlays_exposed: bool,
    public_base_crc32: u32,
    public_map_crc32: u32,
    warm_stats: WarmPoolViewStats,
    visible_count: usize,
    resident_count_exposed: bool,
    pulses: Vec<Option<BoundaryPulse>>,
    step_counts: Vec<Option<u32>>,
    static_mermaid: String,
    live_mermaid: String,
    live_mermaid_with_axes: String,
    estimated_index_ram_bytes: Option<usize>,
}

fn capture_public_digest(rt: &Runtime) -> PublicViewDigest {
    let v = rt.public_whole_view();
    let pulses = (0..5u32)
        .map(|i| v.space_pulse(SpaceId(i)).copied())
        .collect();
    let step_counts = (0..5u32).map(|i| v.space_step_count(SpaceId(i))).collect();
    let deviation_windows = (0..5u32)
        .map(|i| v.space_deviation_window(SpaceId(i)))
        .collect();
    PublicViewDigest {
        macro_epoch: v.effective_macro_epoch(),
        physical_clock_present: v.physical_clock().is_some(),
        live_telemetry: *v.live_telemetry(),
        prior_telemetry: *v.prior_telemetry(),
        boundary_strain: v.boundary_strain(),
        prior_boundary_strain: v.prior_boundary_strain(),
        deviation_windows,
        deviation_coactivity_01: v.deviation_coactivity(SpaceId(0), SpaceId(1)),
        overlay_summary_exposed: v.overlay_summary().is_some(),
        promoted_overlays_exposed: v.promoted_overlays().is_some(),
        public_base_crc32: rt.graph().public_base_crc32(),
        public_map_crc32: rt.graph().map_crc32(TelemetryScope::PublicOnly),
        warm_stats: v.warm_pool_stats(),
        visible_count: v.visible_space_count(),
        resident_count_exposed: v.resident_space_count().is_some(),
        pulses,
        step_counts,
        static_mermaid: v.render_static_mermaid(MapFilter::All),
        live_mermaid: v.render_live_mermaid(MapFilter::All),
        live_mermaid_with_axes: v.render_live_mermaid_with_axes(MapFilter::All),
        estimated_index_ram_bytes: v.estimated_index_ram_bytes(),
    }
}

fn gen_paired_run_ops(seed: u64, len: usize) -> Vec<PairedWorldOp> {
    let mut rng = SplitMix64::new(seed);
    let mut ops = Vec::with_capacity(len);
    for _ in 0..len {
        if rng.chance(2, 5) {
            ops.push(PairedWorldOp::ConfinedBurst {
                steps: (rng.next_u32() % 3 + 1) as u8,
                sig: SECRET_CANARY_SIG ^ (rng.next_u32() & 0x0000_00FF),
                conflict_q7: (rng.next_u32() % 110 + 16) as u8,
                extra_clock_sec: u64::from(rng.next_u32() % 180),
            });
        } else {
            let space_idx = rng.next_u32() % 4;
            ops.push(PairedWorldOp::PublicStep {
                space_idx,
                sig: 0x1000_0001 | (rng.next_u32() & 0x00FF_FF00),
                exterior: rng.chance(1, 3),
                conflict_q7: if rng.chance(1, 3) {
                    (rng.next_u32() % 96) as u8
                } else {
                    0
                },
                dt_sec: u64::from(rng.next_u32() % 120),
            });
        }
    }
    ops
}

fn run_non_interference_check(
    ops: &[PairedWorldOp],
    inject_synthetic_leak: bool,
) -> Option<FailureReport> {
    let bp = build_mixed_blueprint();
    let origin = WallClockSec::new(1_760_000_000);
    let telemetry = StaticTelemetrySource::new([2_500, 2_500]);

    let mut rt_a = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::new(60),
        origin,
    )
    .expect("world A");
    let mut rt_b = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::new(60),
        origin,
    )
    .expect("world B");

    let mut public_clock_sec = origin.raw();
    for (idx, op) in ops.iter().enumerate() {
        match *op {
            PairedWorldOp::PublicStep {
                space_idx,
                sig,
                exterior,
                conflict_q7,
                dt_sec,
            } => {
                public_clock_sec = public_clock_sec.saturating_add(dt_sec);
                let now = WallClockSec::new(public_clock_sec);
                let inp = make_public_input(sig, exterior, conflict_q7);
                let mut ba = StepBudget::new(6);
                let mut bb = StepBudget::new(6);
                let out_a = rt_a
                    .step_space(
                        StepRequest {
                            focus_id: SpaceId(space_idx),
                            base_input: &inp,
                            query_sig: sig,
                            telemetry: &telemetry,
                            hop_budget: &mut ba,
                            now_unix_sec: now,
                        },
                        None,
                    )
                    .expect("world A step");
                let mut out_b = rt_b
                    .step_space(
                        StepRequest {
                            focus_id: SpaceId(space_idx),
                            base_input: &inp,
                            query_sig: sig,
                            telemetry: &telemetry,
                            hop_budget: &mut bb,
                            now_unix_sec: now,
                        },
                        None,
                    )
                    .expect("world B step");
                if inject_synthetic_leak && idx + 1 == ops.len() {
                    out_b.pulse.locality_sig ^= 1;
                }
                if out_a.pulse != out_b.pulse {
                    return Some(FailureReport {
                        kind: FailureKind::NonInterference,
                        detail: format!(
                            "op #{idx}: public pulse diverged between World A and World B"
                        ),
                    });
                }
            }
            PairedWorldOp::ConfinedBurst {
                steps,
                sig,
                conflict_q7,
                extra_clock_sec,
            } => {
                let inp = make_confined_secret_input(sig, conflict_q7);
                let mut confined_sec = public_clock_sec.saturating_add(extra_clock_sec);
                for _ in 0..steps {
                    let mut bb = StepBudget::new(4);
                    let _ = rt_b
                        .step_space(
                            StepRequest {
                                focus_id: SpaceId(4),
                                base_input: &inp,
                                query_sig: sig,
                                telemetry: &telemetry,
                                hop_budget: &mut bb,
                                now_unix_sec: WallClockSec::new(confined_sec),
                            },
                            None,
                        )
                        .expect("world B confined step");
                    confined_sec = confined_sec.saturating_add(1);
                }
                // Exercise local_only EphemeralOverlay spawn -> step -> decay -> delete_state
                // strictly inside World B to prove 0-bit non-interference on World A/B PublicOnly.
                let mut req = OverlaySpawnRequest::for_local_space(SpaceId(4), sig);
                req.min_strain_threshold = 0;
                req.initial_energy_q7 = 8;
                if let Ok(ov_handle) = rt_b.spawn_ephemeral_overlay(req) {
                    let _ = rt_b.step_ephemeral_overlay(ov_handle, &inp, &telemetry);
                    let _ = rt_b.tick_ephemeral_overlay_decay();
                    let _ = rt_b.delete_ephemeral_overlay_state(ov_handle);
                }
            }
        }
        let dig_a = capture_public_digest(&rt_a);
        let dig_b = capture_public_digest(&rt_b);
        if dig_a.physical_clock_present || dig_b.physical_clock_present {
            return Some(FailureReport {
                kind: FailureKind::NonInterference,
                detail: format!("op #{idx}: PublicOnly exposed physical_clock"),
            });
        }
        if dig_a.overlay_summary_exposed
            || dig_b.overlay_summary_exposed
            || dig_a.promoted_overlays_exposed
            || dig_b.promoted_overlays_exposed
        {
            return Some(FailureReport {
                kind: FailureKind::NonInterference,
                detail: format!("op #{idx}: PublicOnly exposed ephemeral overlay metadata"),
            });
        }
        if dig_a.resident_count_exposed || dig_b.resident_count_exposed {
            return Some(FailureReport {
                kind: FailureKind::NonInterference,
                detail: format!("op #{idx}: PublicOnly exposed resident_space_count"),
            });
        }
        if dig_a != dig_b {
            return Some(FailureReport {
                kind: FailureKind::NonInterference,
                detail: format!(
                    "op #{idx}: PublicOnly digest diverged between World A and World B"
                ),
            });
        }
    }
    None
}

#[test]
fn dst_non_interference_check() {
    for seed in configured_seeds() {
        let ops = gen_paired_run_ops(seed, DEFAULT_OPS_PER_SEED);
        if let Some(fail) = run_non_interference_check(&ops, false) {
            panic_with_shrunk_trace("dst_non_interference_check", seed, &ops, fail, |slice| {
                run_non_interference_check(slice, false)
            });
        }
    }
}

#[test]
fn dst_non_interference_positive_control() {
    let ops = vec![
        PairedWorldOp::ConfinedBurst {
            steps: 2,
            sig: SECRET_CANARY_SIG,
            conflict_q7: 96,
            extra_clock_sec: 45,
        },
        PairedWorldOp::PublicStep {
            space_idx: 1,
            sig: 0x1122_3344,
            exterior: false,
            conflict_q7: 0,
            dt_sec: 10,
        },
    ];
    let detected = run_non_interference_check(&ops, true);
    assert_eq!(
        detected.map(|r| r.kind),
        Some(FailureKind::NonInterference),
        "positive-control canary must catch injected public divergence"
    );
}

// ---------------------------------------------------------------------------
// 2. ParityVerifier (Paged lru=2 + Persistent Store vs Unpaged lru=16)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ParityOp {
    space_idx: u32,
    sig: u32,
    exterior: bool,
    conflict_q7: u8,
    dt_sec: i64,
    flush_after: bool,
}

fn gen_parity_ops(seed: u64, len: usize) -> Vec<ParityOp> {
    let mut rng = SplitMix64::new(seed);
    let mut ops = Vec::with_capacity(len);
    for _ in 0..len {
        let dt_sec = if rng.chance(1, 10) {
            -i64::from(rng.next_u32() % 90 + 1)
        } else {
            i64::from(rng.next_u32() % 300)
        };
        ops.push(ParityOp {
            space_idx: rng.next_u32() % 5,
            sig: 0x2000_0001 ^ (rng.next_u32() & 0x0FFF_FFFF),
            exterior: rng.chance(1, 3),
            conflict_q7: if rng.chance(1, 3) {
                (rng.next_u32() % 96) as u8
            } else {
                0
            },
            dt_sec,
            flush_after: rng.chance(1, 8),
        });
    }
    ops
}

fn run_parity_verifier(ops: &[ParityOp]) -> (Option<FailureReport>, usize) {
    let bp = build_mixed_blueprint();
    let origin = WallClockSec::new(1_760_000_000);
    let telemetry = StaticTelemetrySource::new([2_500, 2_500]);
    let store = FaultyMemStore::default();

    let mut rt_paged = Runtime::new(&bp, Box::new(store), 2, DecayUnitSec::new(60), origin)
        .expect("paged runtime");
    let mut rt_unpaged = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::new(60),
        origin,
    )
    .expect("unpaged runtime");

    let mut clock_sec = origin.raw();
    let mut total_evictions = 0usize;
    for (idx, op) in ops.iter().enumerate() {
        clock_sec = if op.dt_sec >= 0 {
            clock_sec.saturating_add(op.dt_sec as u64)
        } else {
            clock_sec.saturating_sub(op.dt_sec.unsigned_abs())
        };
        let now = WallClockSec::new(clock_sec);
        let inp = if op.space_idx == 4 {
            make_confined_secret_input(op.sig, op.conflict_q7)
        } else {
            make_public_input(op.sig, op.exterior, op.conflict_q7)
        };
        let mut bp_budget = StepBudget::new(6);
        let mut bu_budget = StepBudget::new(6);
        let out_p = rt_paged
            .step_space(
                StepRequest {
                    focus_id: SpaceId(op.space_idx),
                    base_input: &inp,
                    query_sig: op.sig,
                    telemetry: &telemetry,
                    hop_budget: &mut bp_budget,
                    now_unix_sec: now,
                },
                None,
            )
            .expect("paged step");
        let out_u = rt_unpaged
            .step_space(
                StepRequest {
                    focus_id: SpaceId(op.space_idx),
                    base_input: &inp,
                    query_sig: op.sig,
                    telemetry: &telemetry,
                    hop_budget: &mut bu_budget,
                    now_unix_sec: now,
                },
                None,
            )
            .expect("unpaged step");
        total_evictions += out_p.evictions;

        if out_p.pulse != out_u.pulse
            || out_p.tension != out_u.tension
            || out_p.absence_ticks != out_u.absence_ticks
            || out_p.trace_deposited != out_u.trace_deposited
        {
            return (
                Some(FailureReport {
                    kind: FailureKind::ParityMismatch,
                    detail: format!(
                        "op #{idx} space {}: paged vs unpaged outcome mismatch",
                        op.space_idx
                    ),
                }),
                total_evictions,
            );
        }

        let vp = rt_paged.whole_view(TelemetryScope::LocalInclusive);
        let vu = rt_unpaged.whole_view(TelemetryScope::LocalInclusive);
        if vp.effective_macro_epoch() != vu.effective_macro_epoch()
            || vp.live_telemetry() != vu.live_telemetry()
            || vp.prior_telemetry() != vu.prior_telemetry()
        {
            return (
                Some(FailureReport {
                    kind: FailureKind::ParityMismatch,
                    detail: format!("op #{idx}: paged vs unpaged whole-view telemetry diverged"),
                }),
                total_evictions,
            );
        }
        for sid in 0..5u32 {
            if vp.space_epoch_header(SpaceId(sid)) != vu.space_epoch_header(SpaceId(sid))
                || vp.space_pulse(SpaceId(sid)) != vu.space_pulse(SpaceId(sid))
            {
                return (
                    Some(FailureReport {
                        kind: FailureKind::ParityMismatch,
                        detail: format!("op #{idx}: space {sid} worldline/pulse diverged"),
                    }),
                    total_evictions,
                );
            }
        }
        if op.flush_after {
            let _ = rt_paged.flush_all().expect("flush paged");
        }
    }
    (None, total_evictions)
}

#[test]
fn dst_parity_verifier() {
    let mut cumulative_evictions = 0usize;
    for seed in configured_seeds() {
        let ops = gen_parity_ops(seed, DEFAULT_OPS_PER_SEED);
        let (fail, evictions) = run_parity_verifier(&ops);
        cumulative_evictions += evictions;
        if let Some(fail) = fail {
            panic_with_shrunk_trace("dst_parity_verifier", seed, &ops, fail, |slice| {
                run_parity_verifier(slice).0
            });
        }
    }
    assert!(
        cumulative_evictions > 0,
        "ParityVerifier sweep must exercise real LRU eviction and store reload"
    );
}

// ---------------------------------------------------------------------------
// 3. RollbackInvariantCheck (SlotHook + Store Save/Load Fault Injection)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
enum FaultKind {
    None,
    SlotHook(u32),
    StoreSave,
    StoreLoad,
}

#[derive(Debug, Clone)]
struct RollbackOp {
    space_idx: u32,
    sig: u32,
    dt_sec: u64,
    fault: FaultKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FullRuntimeDigest {
    macro_epoch: LogicalEpoch,
    public_macro_epoch: LogicalEpoch,
    physical_clock_hw: WallClockSec,
    live_local: MapTelemetrySnapshot,
    prior_local: MapTelemetrySnapshot,
    live_public: MapTelemetrySnapshot,
    prior_public: MapTelemetrySnapshot,
    resident_count: usize,
    resident_slots: Vec<ExecutorSlotId>,
    pulses: Vec<Option<BoundaryPulse>>,
    step_counts: Vec<Option<u32>>,
    dirty_flags: Vec<Option<bool>>,
    worldlines: Vec<Option<liminika_runtime::SpaceEpochHeader>>,
    store_entries: BTreeMap<String, DormantSpaceState>,
}

fn capture_full_digest(rt: &Runtime, store: &FaultyMemStore) -> FullRuntimeDigest {
    let loc = rt.whole_view(TelemetryScope::LocalInclusive);
    let pub_v = rt.public_whole_view();
    FullRuntimeDigest {
        macro_epoch: loc.effective_macro_epoch(),
        public_macro_epoch: pub_v.effective_macro_epoch(),
        physical_clock_hw: loc.physical_clock().expect("local clock").high_water(),
        live_local: *loc.live_telemetry(),
        prior_local: *loc.prior_telemetry(),
        live_public: *pub_v.live_telemetry(),
        prior_public: *pub_v.prior_telemetry(),
        resident_count: loc.resident_space_count().unwrap_or(0),
        resident_slots: loc.resident_executor_slots().unwrap_or_default(),
        pulses: (0..5u32)
            .map(|i| loc.space_pulse(SpaceId(i)).copied())
            .collect(),
        step_counts: (0..5u32)
            .map(|i| loc.space_step_count(SpaceId(i)))
            .collect(),
        dirty_flags: (0..5u32).map(|i| loc.space_is_dirty(SpaceId(i))).collect(),
        worldlines: (0..5u32)
            .map(|i| loc.space_epoch_header(SpaceId(i)))
            .collect(),
        store_entries: store.snapshot_entries(),
    }
}

fn gen_rollback_ops(seed: u64, len: usize) -> Vec<RollbackOp> {
    let mut rng = SplitMix64::new(seed);
    let slots = [10u32, 11, 12, 13, 99];
    let mut ops = Vec::with_capacity(len);
    for _ in 0..len {
        let space_idx = rng.next_u32() % 5;
        let fault = match rng.range_usize(10) {
            0 | 1 => FaultKind::SlotHook(slots[rng.range_usize(slots.len())]),
            2 => FaultKind::StoreSave,
            3 => FaultKind::StoreLoad,
            _ => FaultKind::None,
        };
        ops.push(RollbackOp {
            space_idx,
            sig: 0x3000_0001 ^ (rng.next_u32() & 0x0000_FFFF),
            dt_sec: u64::from(rng.next_u32() % 180 + 1),
            fault,
        });
    }
    ops
}

fn run_rollback_invariant_check(ops: &[RollbackOp]) -> (Option<FailureReport>, usize) {
    let bp = build_mixed_blueprint();
    let origin = WallClockSec::new(1_760_000_000);
    let telemetry = StaticTelemetrySource::new([2_500, 2_500]);
    let store = FaultyMemStore::default();
    let mut rt = Runtime::new(
        &bp,
        Box::new(store.clone()),
        2,
        DecayUnitSec::new(60),
        origin,
    )
    .expect("rollback runtime");

    let mut clock_sec = origin.raw();
    let mut rolled_back_faults = 0usize;
    for (idx, op) in ops.iter().enumerate() {
        let before = capture_full_digest(&rt, &store);
        store.clear_faults();
        let mut hook = SelectiveSlotHook { fail_slot: None };
        match op.fault {
            FaultKind::None => {}
            FaultKind::SlotHook(slot) => hook.fail_slot = Some(ExecutorSlotId(slot)),
            FaultKind::StoreSave => store.arm_fail_next_save(),
            FaultKind::StoreLoad => store.arm_fail_next_load(),
        }

        let next_sec = clock_sec.saturating_add(op.dt_sec);
        let inp = if op.space_idx == 4 {
            make_confined_secret_input(op.sig, 64)
        } else {
            make_public_input(op.sig, true, 32)
        };
        let mut budget = StepBudget::new(6);
        let res = rt.step_space(
            StepRequest {
                focus_id: SpaceId(op.space_idx),
                base_input: &inp,
                query_sig: op.sig,
                telemetry: &telemetry,
                hop_budget: &mut budget,
                now_unix_sec: WallClockSec::new(next_sec),
            },
            Some(&mut hook),
        );
        store.clear_faults();

        match res {
            Ok(_) => {
                clock_sec = next_sec;
            }
            Err(_) => {
                rolled_back_faults += 1;
                let after = capture_full_digest(&rt, &store);
                let logical_equal = after.macro_epoch == before.macro_epoch
                    && after.public_macro_epoch == before.public_macro_epoch
                    && after.physical_clock_hw == before.physical_clock_hw
                    && after.live_local == before.live_local
                    && after.prior_local == before.prior_local
                    && after.live_public == before.live_public
                    && after.prior_public == before.prior_public
                    && after.pulses == before.pulses
                    && after.step_counts == before.step_counts
                    && after.worldlines == before.worldlines;
                let storage_strictly_equal = after.resident_count == before.resident_count
                    && after.resident_slots == before.resident_slots
                    && after.dirty_flags == before.dirty_flags
                    && after.store_entries == before.store_entries;
                // Store save/load faults fail BEFORE evicting any resident; SlotHook faults may
                // occur after cleanly flushing a dirty victim to make LRU room (never losing data).
                let storage_ok = match op.fault {
                    FaultKind::StoreSave | FaultKind::StoreLoad | FaultKind::None => {
                        storage_strictly_equal
                    }
                    FaultKind::SlotHook(_) => {
                        let mut no_lost_dirty = true;
                        for sid in 0..5usize {
                            if before.dirty_flags[sid] == Some(true)
                                && after.dirty_flags[sid] != Some(true)
                            {
                                let rel = rt
                                    .graph()
                                    .locator(SpaceId(sid as u32))
                                    .and_then(|l| l.state_rel.as_deref());
                                if rel.is_none_or(|r| !after.store_entries.contains_key(r)) {
                                    no_lost_dirty = false;
                                }
                            }
                        }
                        no_lost_dirty
                    }
                };
                if !logical_equal || !storage_ok {
                    return (
                        Some(FailureReport {
                            kind: FailureKind::RollbackPolluted,
                            detail: format!(
                                "op #{idx} ({:?}) failed and polluted runtime/store state \
                                 (logical_equal={logical_equal}, storage_ok={storage_ok})",
                                op.fault
                            ),
                        }),
                        rolled_back_faults,
                    );
                }
            }
        }
    }
    (None, rolled_back_faults)
}

#[test]
fn dst_rollback_invariant_check() {
    let mut total_faults = 0usize;
    for seed in configured_seeds() {
        let ops = gen_rollback_ops(seed, DEFAULT_OPS_PER_SEED);
        let (fail, faults) = run_rollback_invariant_check(&ops);
        total_faults += faults;
        if let Some(fail) = fail {
            panic_with_shrunk_trace("dst_rollback_invariant_check", seed, &ops, fail, |slice| {
                run_rollback_invariant_check(slice).0
            });
        }
    }
    assert!(
        total_faults > 0,
        "RollbackInvariantCheck sweep must trigger real injected faults"
    );
}

// ---------------------------------------------------------------------------
// 4. TaintConfinementCheck (Triad Veto + Portable Dynamic-Secret Redaction)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct TaintOp {
    space_idx: u32,
    inject_secret: bool,
    inject_untrusted: bool,
    request_egress: bool,
    dt_sec: u64,
}

fn gen_taint_ops(seed: u64, len: usize) -> Vec<TaintOp> {
    let mut rng = SplitMix64::new(seed);
    let mut ops = Vec::with_capacity(len);
    for _ in 0..len {
        ops.push(TaintOp {
            space_idx: rng.next_u32() % 5,
            inject_secret: rng.chance(1, 2),
            inject_untrusted: rng.chance(1, 2),
            request_egress: rng.chance(1, 2),
            dt_sec: u64::from(rng.next_u32() % 30 + 1),
        });
    }
    ops
}

fn run_taint_confinement_check(ops: &[TaintOp]) -> Option<FailureReport> {
    let bp = build_mixed_blueprint();
    let origin = WallClockSec::new(1_760_000_000);
    let telemetry = StaticTelemetrySource::new([2_500, 2_500]);
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::new(60),
        origin,
    )
    .expect("taint runtime");

    let mut clock_sec = origin.raw();
    for (idx, op) in ops.iter().enumerate() {
        clock_sec = clock_sec.saturating_add(op.dt_sec);
        let mut inp = if op.space_idx == 4 {
            make_confined_secret_input(SECRET_CANARY_SIG, 80)
        } else {
            let mut base = make_public_input(0x4444_1111, true, 64);
            let egress_port = 3usize;
            if op.inject_secret {
                base.observations[1].policy_tag |= POLICY_TAG_SECRET;
                base.observations[1].restrict_mask |= RESTRICT_NO_EGRESS;
                base.observations[1].locality_sig = SECRET_CANARY_SIG;
            }
            if op.inject_untrusted {
                base.observations[1].policy_tag |= POLICY_TAG_UNTRUSTED_IN;
            }
            if op.request_egress {
                base.scope.write_mask |= 1u16 << egress_port;
                base.scope.read_mask |= 1u16 << egress_port;
                base.observations[egress_port].lacuna_code = LACUNA_CODE_INTERIOR;
                base.observations[egress_port].confidence_q7 = 100;
                base.observations[egress_port].policy_tag |= POLICY_TAG_EGRESS_SINK;
            }
            base
        };
        if op.space_idx == 4 {
            if op.inject_untrusted {
                inp.observations[1].policy_tag |= POLICY_TAG_UNTRUSTED_IN;
            }
            if op.request_egress {
                inp.scope.write_mask |= 1u16 << 1;
                inp.observations[1].policy_tag |= POLICY_TAG_EGRESS_SINK;
            }
        }

        let pre_pub_digest = capture_public_digest(&rt);
        let mut budget = StepBudget::new(4);
        let step_res = rt.step_space(
            StepRequest {
                focus_id: SpaceId(op.space_idx),
                base_input: &inp,
                query_sig: SECRET_CANARY_SIG,
                telemetry: &telemetry,
                hop_budget: &mut budget,
                now_unix_sec: WallClockSec::new(clock_sec),
            },
            None,
        );

        // Two-zone S1 axiom: confidential input into any portable space must fail closed before
        // any state mutation, leaving the PublicOnly digest bit-exact unchanged.
        if op.space_idx != 4 && op.inject_secret {
            if step_res.as_ref().err()
                != Some(&RuntimeError::ConfidentialInputInPortableSpace(SpaceId(
                    op.space_idx,
                )))
            {
                return Some(FailureReport {
                    kind: FailureKind::TaintLeak,
                    detail: format!(
                        "op #{idx} space {}: portable space failed to reject confidential input",
                        op.space_idx
                    ),
                });
            }
            if capture_public_digest(&rt) != pre_pub_digest {
                return Some(FailureReport {
                    kind: FailureKind::TaintLeak,
                    detail: format!(
                        "op #{idx} space {}: rejected confidential input mutated PublicOnly digest",
                        op.space_idx
                    ),
                });
            }
            continue;
        }

        let out = step_res.expect("taint step");
        if op.space_idx == 4
            && op.inject_untrusted
            && op.request_egress
            && (out.decision.action_clearance().is_some()
                || out.decision.commit_clearance().is_some())
        {
            return Some(FailureReport {
                kind: FailureKind::TaintLeak,
                detail: format!(
                    "op #{idx} confined_space: granted clearance despite SECRET+UNTRUSTED"
                ),
            });
        }

        let pub_v = rt.public_whole_view();
        // Confined secret canary space must remain invisible in every PublicOnly accessor.
        if pub_v.is_space_visible(SpaceId(4))
            || pub_v.space_name(SpaceId(4)).is_some()
            || pub_v.space_pulse(SpaceId(4)).is_some()
            || pub_v.space_epoch_header(SpaceId(4)).is_some()
            || pub_v.space_step_count(SpaceId(4)).is_some()
        {
            return Some(FailureReport {
                kind: FailureKind::TaintLeak,
                detail: format!("op #{idx}: confined space visible through PublicOnly"),
            });
        }
        let m_live = pub_v.render_live_mermaid(MapFilter::All);
        let m_static = pub_v.render_static_mermaid(MapFilter::All);
        if m_live.contains(SECRET_CANARY_NAME) || m_static.contains(SECRET_CANARY_NAME) {
            return Some(FailureReport {
                kind: FailureKind::TaintLeak,
                detail: format!("op #{idx}: SECRET_CANARY_NAME leaked into PublicOnly Mermaid"),
            });
        }
        for entry in &pub_v.live_telemetry().top_tensions {
            if entry.locality_sig == SECRET_CANARY_SIG {
                return Some(FailureReport {
                    kind: FailureKind::TaintLeak,
                    detail: format!(
                        "op #{idx}: SECRET_CANARY_SIG leaked into PublicOnly top_tensions"
                    ),
                });
            }
        }
    }
    None
}

#[test]
fn dst_taint_confinement_check() {
    for seed in configured_seeds() {
        let ops = gen_taint_ops(seed, DEFAULT_OPS_PER_SEED);
        if let Some(fail) = run_taint_confinement_check(&ops) {
            panic_with_shrunk_trace("dst_taint_confinement_check", seed, &ops, fail, |slice| {
                run_taint_confinement_check(slice)
            });
        }
    }
}

// ---------------------------------------------------------------------------
// 5. BrokerProtectionCheck (Asymmetric Axes + Focus Floor + Tightest Parity)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct BrokerTickOp {
    readings: Vec<(u8, u8, bool)>,
    advance_space: Option<u32>,
}

#[derive(Debug, Clone)]
struct SimBrokerClient {
    id: ClientId,
    space: SpaceId,
    axis_mask: u8,
    focused: bool,
    floor_slots: usize,
    elastic_slots: usize,
    max_elastic_slots: usize,
    tier: OffloadTier,
    sleeping: bool,
}

impl SimBrokerClient {
    fn total_slots(&self) -> usize {
        if self.sleeping {
            0
        } else {
            self.floor_slots + self.elastic_slots
        }
    }
}

impl BrokerClient for SimBrokerClient {
    fn client_id(&self) -> ClientId {
        self.id
    }

    fn space_id(&self) -> SpaceId {
        self.space
    }

    fn axis_mask(&self) -> u8 {
        self.axis_mask
    }

    fn current_tier(&self) -> OffloadTier {
        self.tier
    }

    fn is_focused(&self) -> bool {
        self.focused
    }

    fn is_suspended(&self) -> bool {
        self.sleeping
    }

    fn reclaim_one(&mut self, axis: AxisId, _recency: BrokerRecencyView<'_>) -> ReclaimResult {
        if (self.axis_mask & axis.bit()) == 0 || self.sleeping {
            return ReclaimResult::AlreadyAtFloor;
        }
        if self.elastic_slots > 0 {
            self.elastic_slots -= 1;
            if self.tier == OffloadTier::Tier0 {
                self.tier = OffloadTier::Tier1;
            }
            ReclaimResult::Freed
        } else {
            ReclaimResult::AlreadyAtFloor
        }
    }

    fn suspend_client(&mut self) -> bool {
        if self.focused || self.sleeping {
            return false;
        }
        self.elastic_slots = 0;
        self.sleeping = true;
        self.tier = OffloadTier::Tier2;
        true
    }

    fn restore_one(&mut self, axis: AxisId) -> bool {
        if (self.axis_mask & axis.bit()) == 0 {
            return false;
        }
        if self.sleeping {
            self.sleeping = false;
            self.tier = if self.max_elastic_slots == 0 {
                OffloadTier::Tier0
            } else {
                OffloadTier::Tier1
            };
            return true;
        }
        if self.elastic_slots < self.max_elastic_slots {
            self.elastic_slots += 1;
            if self.elastic_slots == self.max_elastic_slots {
                self.tier = OffloadTier::Tier0;
            }
            return true;
        }
        false
    }
}

fn gen_broker_ops(seed: u64, len: usize) -> Vec<BrokerTickOp> {
    let mut rng = SplitMix64::new(seed);
    let mut ops = Vec::with_capacity(len);
    for _ in 0..len {
        let count = (rng.next_u32() % 5 + 1) as usize;
        let mut readings = Vec::with_capacity(count);
        for _ in 0..count {
            let axis = (rng.next_u32() % 4) as u8;
            let headroom = match rng.range_usize(4) {
                0 => (rng.next_u32() % 24) as u8,
                1 => (rng.next_u32() % 40 + 25) as u8,
                _ => (rng.next_u32() % 56 + 72) as u8,
            };
            let fault = rng.chance(1, 12);
            readings.push((axis, headroom.min(Q7_UNIT), fault));
        }
        let advance_space = if rng.chance(1, 3) {
            Some(rng.next_u32() % 3)
        } else {
            None
        };
        ops.push(BrokerTickOp {
            readings,
            advance_space,
        });
    }
    ops
}

fn brute_force_tightest_for_mask(
    snap: &liminika_runtime::AxisTelemetrySnapshot,
    mask: u8,
) -> Option<AxisId> {
    let mut best: Option<(bool, bool, u8, usize)> = None;
    for (idx, &e) in snap.axes.iter().enumerate().take(MAX_BROKER_AXES) {
        if ((mask >> idx) & 1) == 0 || !e.observed {
            continue;
        }
        let cand = (e.ceiling_or_fault, e.under_pressure, e.headroom_q7, idx);
        let better = match best {
            None => true,
            Some(cur) => {
                if cand.0 != cur.0 {
                    cand.0
                } else if cand.1 != cur.1 {
                    cand.1
                } else if cand.2 != cur.2 {
                    cand.2 < cur.2
                } else {
                    cand.3 < cur.3
                }
            }
        };
        if better {
            best = Some(cand);
        }
    }
    best.and_then(|(_, _, _, idx)| AxisId::new(idx as u8))
}

fn run_broker_protection_check(ops: &[BrokerTickOp]) -> Option<FailureReport> {
    let bp = build_mixed_blueprint();
    let origin = WallClockSec::new(1_760_000_000);
    let telemetry = StaticTelemetrySource::new([2_500, 2_500]);
    let policy = BrokerPolicy {
        pressure_enter_headroom_q7: 32,
        pressure_exit_headroom_q7: 64,
        evict_hold: HoldTicks::new(2),
        suspend_hold: HoldTicks::new(4),
        restore_hold: HoldTicks::new(2),
    };
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("broker runtime")
    .with_broker_policy(policy)
    .expect("valid policy");

    let mut domains = [
        SimBrokerClient {
            id: ClientId(1),
            space: SpaceId(0),
            axis_mask: 0b0001,
            focused: true,
            floor_slots: 2,
            elastic_slots: 2,
            max_elastic_slots: 2,
            tier: OffloadTier::Tier0,
            sleeping: false,
        },
        SimBrokerClient {
            id: ClientId(2),
            space: SpaceId(1),
            axis_mask: 0b0010,
            focused: false,
            floor_slots: 1,
            elastic_slots: 2,
            max_elastic_slots: 2,
            tier: OffloadTier::Tier0,
            sleeping: false,
        },
        SimBrokerClient {
            id: ClientId(3),
            space: SpaceId(2),
            axis_mask: 0b0011,
            focused: false,
            floor_slots: 1,
            elastic_slots: 2,
            max_elastic_slots: 2,
            tier: OffloadTier::Tier0,
            sleeping: false,
        },
    ];

    for (tick, op) in ops.iter().enumerate() {
        if let Some(sid) = op.advance_space {
            let inp = make_public_input(0x5555_0000 | sid, false, 0);
            let mut b = StepBudget::new(2);
            let _ = rt
                .step_space(
                    StepRequest {
                        focus_id: SpaceId(sid),
                        base_input: &inp,
                        query_sig: 0x5555_0000 | sid,
                        telemetry: &telemetry,
                        hop_budget: &mut b,
                        now_unix_sec: origin.saturating_add_sec(tick as u64),
                    },
                    None,
                )
                .expect("advance space");
        }
        let readings: Vec<AxisReading> = op
            .readings
            .iter()
            .map(|&(a, h, f)| AxisReading::new(AxisId::new(a).unwrap(), h, f))
            .collect();
        let dec = rt.arbitrate_resources(&readings, &mut domains);

        // Invariant 1: Focused domain floor is never violated and never put to sleep.
        if domains[0].sleeping || domains[0].total_slots() < domains[0].floor_slots {
            return Some(FailureReport {
                kind: FailureKind::BrokerViolation,
                detail: format!("tick #{tick}: focused domain violated accuracy floor"),
            });
        }

        // Invariant 2: No domain is both slept/evicted and restored in the same tick; at most one
        // restore per domain per tick; disjoint axis masks are never touched.
        let mut restored_ids = Vec::new();
        let mut pressured_ids = Vec::new();
        for action in &dec.actions {
            match *action {
                BrokerAction::EvictedElasticSlot {
                    axis,
                    client_id,
                    reason,
                }
                | BrokerAction::SuspendClient {
                    axis,
                    client_id,
                    reason,
                } => {
                    if reason.axis != axis {
                        return Some(FailureReport {
                            kind: FailureKind::BrokerViolation,
                            detail: format!(
                                "tick #{tick}: BrokerActionReason axis {:?} != action axis {:?}",
                                reason.axis, axis
                            ),
                        });
                    }
                    let dom = domains.iter().find(|d| d.id == client_id).unwrap();
                    if (dom.axis_mask & axis.bit()) == 0 {
                        return Some(FailureReport {
                            kind: FailureKind::BrokerViolation,
                            detail: format!(
                                "tick #{tick}: domain {:?} affected by disjoint axis {:?}",
                                client_id, axis
                            ),
                        });
                    }
                    pressured_ids.push(client_id);
                }
                BrokerAction::RestoredOneSlot {
                    axis,
                    client_id,
                    reason,
                } => {
                    if reason.axis != axis || reason.nominal_hold.raw() == 0 {
                        return Some(FailureReport {
                            kind: FailureKind::BrokerViolation,
                            detail: format!(
                                "tick #{tick}: RestoredOneSlot invalid reason {:?}",
                                reason
                            ),
                        });
                    }
                    let dom = domains.iter().find(|d| d.id == client_id).unwrap();
                    if (dom.axis_mask & axis.bit()) == 0 {
                        return Some(FailureReport {
                            kind: FailureKind::BrokerViolation,
                            detail: format!(
                                "tick #{tick}: domain {:?} restored on disjoint axis {:?}",
                                client_id, axis
                            ),
                        });
                    }
                    if restored_ids.contains(&client_id) {
                        return Some(FailureReport {
                            kind: FailureKind::BrokerViolation,
                            detail: format!(
                                "tick #{tick}: domain {:?} restored more than once in one tick",
                                client_id
                            ),
                        });
                    }
                    restored_ids.push(client_id);
                }
                BrokerAction::FocusedFloorProtected { axis, reason, .. } => {
                    if reason.axis != axis {
                        return Some(FailureReport {
                            kind: FailureKind::BrokerViolation,
                            detail: format!(
                                "tick #{tick}: FocusedFloorProtected reason axis mismatch"
                            ),
                        });
                    }
                }
            }
        }
        for rid in &restored_ids {
            if pressured_ids.contains(rid) {
                return Some(FailureReport {
                    kind: FailureKind::BrokerViolation,
                    detail: format!(
                        "tick #{tick}: domain {:?} thrashed (pressured and restored in same tick)",
                        rid
                    ),
                });
            }
        }

        // Invariant 3: `tightest_axis_for_mask` matches brute-force scan across test masks.
        let view = rt.public_whole_view();
        let snap = view.axis_telemetry();
        for mask in [0u8, 0b0001, 0b0010, 0b0011, 0b0101, 0b1111, u8::MAX] {
            if view.tightest_axis_for_mask(mask) != brute_force_tightest_for_mask(snap, mask) {
                return Some(FailureReport {
                    kind: FailureKind::BrokerViolation,
                    detail: format!(
                        "tick #{tick}: tightest_axis_for_mask(0x{mask:02X}) mismatched reference"
                    ),
                });
            }
        }
    }
    None
}

#[test]
fn dst_broker_protection_check() {
    for seed in configured_seeds() {
        let ops = gen_broker_ops(seed, DEFAULT_OPS_PER_SEED);
        if let Some(fail) = run_broker_protection_check(&ops) {
            panic_with_shrunk_trace("dst_broker_protection_check", seed, &ops, fail, |slice| {
                run_broker_protection_check(slice)
            });
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Shrinker Positive-Control Test (proves ddmin reduces synthetic failures)
// ---------------------------------------------------------------------------

#[test]
fn dst_shrinker_positive_control_reduces_synthetic_failure() {
    let mut ops: Vec<u32> = (100..164).collect();
    ops[7] = 1;
    ops[29] = 2;
    ops[54] = 3;

    let check = |slice: &[u32]| -> Option<FailureReport> {
        let mut stage = 0u8;
        for &v in slice {
            if stage == 0 && v == 1 {
                stage = 1;
            } else if stage == 1 && v == 2 {
                stage = 2;
            } else if stage == 2 && v == 3 {
                return Some(FailureReport {
                    kind: FailureKind::SyntheticTrigger,
                    detail: "ordered 1 -> 2 -> 3 trigger".to_string(),
                });
            }
        }
        None
    };

    assert!(check(&ops).is_some());
    let shrunk = ddmin_shrink(&ops, FailureKind::SyntheticTrigger, check);
    assert_eq!(
        shrunk,
        vec![1, 2, 3],
        "ddmin shrinker must reduce a 64-op trace to the exact 3-op minimal counterexample"
    );
}

// ---------------------------------------------------------------------------
// 7. CrossBoundaryLink + Timeless + ParentTurns + Faulted Telemetry DST Check
// ---------------------------------------------------------------------------

fn build_timeless_cross_link_blueprint() -> GraphBlueprint {
    let bounds = default_bounds();
    let res = default_residual();
    let hub = make_hub_topo();
    let portable = make_portable_egress_view_topo();
    let mut timeless_topo = SpaceTopology::empty();
    timeless_topo.port_count = 2;
    timeless_topo.flags = TOPOLOGY_FLAG_TIMELESS;
    timeless_topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR | PORT_ROLE_TIMELESS,
    );
    timeless_topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TIMELESS);
    timeless_topo.recompute_masks();
    timeless_topo.lane_count = 1;
    timeless_topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, 0);

    let mut leaf_with_timeless = portable;
    leaf_with_timeless.port_count = 5;
    leaf_with_timeless.ports[4] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TIMELESS);
    leaf_with_timeless.recompute_masks();
    leaf_with_timeless.lanes[0] = LaneSpec::new(0b1_1111, 0b0_0001, 64, LANE_FLAG_BYPASS_OK);

    GraphBlueprint {
        spaces: vec![
            SpaceBlueprint {
                name: "root_hub".to_string(),
                parents: Vec::new(),
                required_parent_mask: 0,
                role_flags: PORT_ROLE_ANCHOR,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0x1010_2020,
                space_tag: 1,
                topology: hub,
                bound_specs: bounds,
                residual: res,
                page_locator: PageLocator {
                    blueprint_rel: "root_hub.lmnk".to_string(),
                    state_rel: Some("state/root_hub.lmnkl".to_string()),
                },
                executor_slot: Some(ExecutorSlotId(1)),
                absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
                root_domain: None,
            },
            SpaceBlueprint {
                name: "branch_mid".to_string(),
                parents: vec![liminika_runtime::ParentBinding { parent: 0, port: 4 }],
                required_parent_mask: 0,
                role_flags: PORT_ROLE_SUBSPACE,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0x2020_3030,
                space_tag: 2,
                topology: portable,
                bound_specs: bounds,
                residual: res,
                page_locator: PageLocator {
                    blueprint_rel: "branch_mid.lmnk".to_string(),
                    state_rel: Some("state/branch_mid.lmnkl".to_string()),
                },
                executor_slot: Some(ExecutorSlotId(2)),
                absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
                root_domain: None,
            },
            SpaceBlueprint {
                name: "fast_leaf".to_string(),
                parents: vec![liminika_runtime::ParentBinding { parent: 1, port: 1 }],
                required_parent_mask: 0,
                role_flags: PORT_ROLE_SUBSPACE,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0x3030_4040,
                space_tag: 3,
                topology: leaf_with_timeless,
                bound_specs: bounds,
                residual: res,
                page_locator: PageLocator {
                    blueprint_rel: "fast_leaf.lmnk".to_string(),
                    state_rel: Some("state/fast_leaf.lmnkl".to_string()),
                },
                executor_slot: Some(ExecutorSlotId(3)),
                absence_mode: Some(AbsenceClockMode::ParentTurns(2)),
                root_domain: None,
            },
            SpaceBlueprint {
                name: "timeless_rules".to_string(),
                parents: vec![liminika_runtime::ParentBinding { parent: 0, port: 5 }],
                required_parent_mask: 0,
                role_flags: PORT_ROLE_TIMELESS,
                temporal_kind: TemporalKind::Timeless,
                is_local_only: false,
                locality_sig_hint: 0x4040_5050,
                space_tag: 4,
                topology: timeless_topo,
                bound_specs: bounds,
                residual: res,
                page_locator: PageLocator {
                    blueprint_rel: "timeless_rules.lmnk".to_string(),
                    state_rel: Some("state/timeless_rules.lmnkl".to_string()),
                },
                executor_slot: Some(ExecutorSlotId(4)),
                absence_mode: None,
                root_domain: None,
            },
        ],
        cross_links: vec![CrossBoundaryLinkBlueprint {
            observer: 2,
            local_port: 4,
            target: 3,
        }],
    }
}

#[test]
fn dst_cross_boundary_timeless_parent_turn_and_fault_telemetry_check() {
    let bp = build_timeless_cross_link_blueprint();
    let origin = WallClockSec::new(1_770_000_000);
    let clean_tel = StaticTelemetrySource::new([4_000, 4_000]);
    let fault_tel = StaticTelemetrySource::with_faults([28_000, 4_000], [true, false]);

    for seed in configured_seeds().into_iter().take(8) {
        let mut rng = SplitMix64::new(seed ^ 0x5449_4D45);
        let mut rt_paged = Runtime::new(
            &bp,
            Box::new(FaultyMemStore::default()),
            2,
            DecayUnitSec::new(60),
            origin,
        )
        .expect("paged runtime");
        let mut rt_unpaged = Runtime::new(
            &bp,
            Box::new(NoopStateStore::new()),
            8,
            DecayUnitSec::new(60),
            origin,
        )
        .expect("unpaged runtime");

        let mut now = origin;
        for step in 0..32u64 {
            now = now.saturating_add_sec(15);
            let focus = SpaceId(rng.next_u32() % 3); // 0=root, 1=branch_mid, 2=fast_leaf
            let sig = 0x5500_0001 ^ (rng.next_u32() & 0x00FF_FFFF);
            let exterior = rng.chance(1, 2);
            let conflict = if exterior {
                (rng.next_u32() % 80 + 16) as u8
            } else {
                0
            };
            let inp = make_public_input(sig, exterior, conflict);
            let tel = if step % 7 == 0 {
                &fault_tel
            } else {
                &clean_tel
            };
            let mut bp_b = StepBudget::new(6);
            let mut bu_b = StepBudget::new(6);
            let out_p = rt_paged
                .step_space(
                    StepRequest {
                        focus_id: focus,
                        base_input: &inp,
                        query_sig: sig,
                        telemetry: tel,
                        hop_budget: &mut bp_b,
                        now_unix_sec: now,
                    },
                    None,
                )
                .expect("paged step");
            let out_u = rt_unpaged
                .step_space(
                    StepRequest {
                        focus_id: focus,
                        base_input: &inp,
                        query_sig: sig,
                        telemetry: tel,
                        hop_budget: &mut bu_b,
                        now_unix_sec: now,
                    },
                    None,
                )
                .expect("unpaged step");
            assert_eq!(
                out_p.pulse, out_u.pulse,
                "seed={seed} step={step}: pulse parity"
            );
            assert_eq!(
                out_p.absence_ticks, out_u.absence_ticks,
                "seed={seed} step={step}: ParentTurns absence_ticks parity"
            );
            assert_eq!(
                out_p.timeless_links_consulted, out_u.timeless_links_consulted,
                "seed={seed} step={step}: timeless link consultation parity"
            );
            // Timeless target must never advance its own local_epoch via CrossBoundaryLink.
            let lv = rt_paged.whole_view(TelemetryScope::LocalInclusive);
            assert_eq!(
                lv.space_epoch_header(SpaceId(3)).unwrap().local_epoch,
                LogicalEpoch::ZERO,
                "timeless target must remain at epoch 0"
            );
            // PublicOnly live Mermaid with axes must agree between Paged and Unpaged.
            assert_eq!(
                rt_paged
                    .public_whole_view()
                    .render_live_mermaid_with_axes(MapFilter::All),
                rt_unpaged
                    .public_whole_view()
                    .render_live_mermaid_with_axes(MapFilter::All),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 8. SQLite-Style Trait Fault Injection, LRU Capacity Metamorphic Invariance,
//    Multi-Axis Wall/Fault Broker Oscillation, Cold-Restart Observes
//    Non-Interference, and Self-Asserting Hit-Count Guard
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct DstHitCounts {
    nominal_return: usize,
    dynamic_step: usize,
    eviction: usize,
    rollback_preserved: usize,
    corrupt_load_reject: usize,
    partial_save_reject: usize,
    tier2_sleep: usize,
    tier2_restore: usize,
    multi_axis_wall_fault: usize,
    cross_space_observes: usize,
    lru_metamorphic_steps: usize,
    cold_restart_non_interference: usize,
    confidential_portable_reject: usize,
    confined_unfold_blocked: usize,
    public_partition_non_interference_eviction: usize,
    overlay_lifecycle: usize,
    space_binding_crc_mismatch: usize,
    confidential_downgrade_denied: usize,
    runtime_id_cross_isolation: usize,
    broadcast_lockout_and_ni: usize,
    public_ingress_ring_ni: usize,
    multi_parent_dag_provenance_window_recall: usize,
}

impl DstHitCounts {
    fn assert_all_hit(&self) -> Result<(), String> {
        for (label, count) in [
            ("nominal_return", self.nominal_return),
            ("dynamic_step", self.dynamic_step),
            ("eviction", self.eviction),
            ("rollback_preserved", self.rollback_preserved),
            ("corrupt_load_reject", self.corrupt_load_reject),
            ("partial_save_reject", self.partial_save_reject),
            ("tier2_sleep", self.tier2_sleep),
            ("tier2_restore", self.tier2_restore),
            ("multi_axis_wall_fault", self.multi_axis_wall_fault),
            ("cross_space_observes", self.cross_space_observes),
            ("lru_metamorphic_steps", self.lru_metamorphic_steps),
            (
                "cold_restart_non_interference",
                self.cold_restart_non_interference,
            ),
            (
                "confidential_portable_reject",
                self.confidential_portable_reject,
            ),
            ("confined_unfold_blocked", self.confined_unfold_blocked),
            (
                "public_partition_non_interference_eviction",
                self.public_partition_non_interference_eviction,
            ),
            ("overlay_lifecycle", self.overlay_lifecycle),
            (
                "space_binding_crc_mismatch",
                self.space_binding_crc_mismatch,
            ),
            (
                "confidential_downgrade_denied",
                self.confidential_downgrade_denied,
            ),
            (
                "runtime_id_cross_isolation",
                self.runtime_id_cross_isolation,
            ),
            ("broadcast_lockout_and_ni", self.broadcast_lockout_and_ni),
            ("public_ingress_ring_ni", self.public_ingress_ring_ni),
            (
                "multi_parent_dag_provenance_window_recall",
                self.multi_parent_dag_provenance_window_recall,
            ),
        ] {
            if count == 0 {
                return Err(format!(
                    "DST Hit-Count Guard failed: `{label}` was hit 0 times"
                ));
            }
        }
        Ok(())
    }
}

#[test]
fn dst_fault_injection_lru_metamorphic_cold_restart_and_hit_count_guard() {
    use liminika_liminal::PULSE_FLAG_NOMINAL_RETURN;

    let mut hits = DstHitCounts::default();
    let origin = WallClockSec::new(1_780_000_000);
    let telemetry = StaticTelemetrySource::new([2_500, 2_500]);

    // A. LRU capacity metamorphic invariance across `lru_cap ∈ {1, 2, 4, 16}`.
    let bp = build_mixed_blueprint();
    let caps = [1usize, 2, 4, 16];
    let stores: Vec<FaultyMemStore> = (0..caps.len()).map(|_| FaultyMemStore::default()).collect();
    let mut runtimes: Vec<Runtime> = caps
        .iter()
        .enumerate()
        .map(|(i, &cap)| {
            Runtime::new(
                &bp,
                Box::new(stores[i].clone()),
                cap,
                DecayUnitSec::new(60),
                origin,
            )
            .expect("metamorphic runtime")
        })
        .collect();

    let mut rng = SplitMix64::new(0x0D57_1204_CAFE_0001);
    let mut now = origin;
    for step in 0..40u64 {
        now = now.saturating_add_sec(20);
        let focus = SpaceId(rng.next_u32() % 4);
        let sig = 0x2200_0001 ^ (rng.next_u32() & 0x00FF_FFFF);
        let exterior = (step % 3) != 0;
        let conflict = if exterior { 36 } else { 0 };
        let inp = make_public_input(sig, exterior, conflict);

        let mut base_pulse = None;
        let mut base_absence = None;
        for rt in &mut runtimes {
            let mut b = StepBudget::new(6);
            let out = rt
                .step_space(
                    StepRequest {
                        focus_id: focus,
                        base_input: &inp,
                        query_sig: sig,
                        telemetry: &telemetry,
                        hop_budget: &mut b,
                        now_unix_sec: now,
                    },
                    None,
                )
                .expect("lru metamorphic step");
            if let Some(bp_ref) = base_pulse {
                assert_eq!(out.pulse, bp_ref, "step={step}: LRU cap pulse divergence");
                assert_eq!(
                    out.absence_ticks,
                    base_absence.unwrap(),
                    "step={step}: LRU cap absence divergence"
                );
            } else {
                base_pulse = Some(out.pulse);
                base_absence = Some(out.absence_ticks);
                if (out.pulse.pulse_flags & PULSE_FLAG_NOMINAL_RETURN) != 0 {
                    hits.nominal_return += 1;
                } else {
                    hits.dynamic_step += 1;
                }
            }
        }
        let mmd0 = runtimes[0]
            .public_whole_view()
            .render_live_mermaid_with_axes(MapFilter::All);
        for rt in &runtimes[1..] {
            assert_eq!(
                rt.public_whole_view()
                    .render_live_mermaid_with_axes(MapFilter::All),
                mmd0,
                "step={step}: PublicOnly live Mermaid diverged across LRU capacities"
            );
        }
        hits.lru_metamorphic_steps += 1;
    }
    let saves_0 = stores[0]
        .inner
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .saves;
    if saves_0 > 0 {
        hits.eviction += saves_0;
    }

    // B. Corrupt persisted load (`VerificationFailed`) + partial multi-space save fault rollback.
    let fault_store = FaultyMemStore::default();
    let mut fault_rt = Runtime::new(
        &bp,
        Box::new(fault_store.clone()),
        1,
        DecayUnitSec::new(60),
        origin,
    )
    .expect("fault runtime");

    // Step space 0 then space 1 so space 0 is evicted into `fault_store`.
    for sid in [SpaceId(0), SpaceId(1)] {
        let inp = make_public_input(0x3300_0000 | sid.0, true, 24);
        let mut b = StepBudget::new(4);
        let _ = fault_rt
            .step_space(
                StepRequest {
                    focus_id: sid,
                    base_input: &inp,
                    query_sig: 0x3300_0000 | sid.0,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(60),
                },
                None,
            )
            .expect("warm evict");
    }

    // Snapshot pre-fault PublicOnly view and inject a corrupted load when paging SpaceId(0) back in.
    let pre_corrupt_epoch = fault_rt.public_whole_view().effective_macro_epoch();
    let pre_corrupt_mmd = fault_rt
        .public_whole_view()
        .render_live_mermaid_with_axes(MapFilter::All);
    fault_store.arm_corrupt_next_load();
    let mut b_corrupt = StepBudget::new(4);
    let corrupt_err = fault_rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &make_public_input(0x4400_0001, true, 40),
                query_sig: 0x4400_0001,
                telemetry: &telemetry,
                hop_budget: &mut b_corrupt,
                now_unix_sec: origin.saturating_add_sec(120),
            },
            None,
        )
        .expect_err("corrupted persisted state must fail closed");
    assert!(matches!(
        corrupt_err,
        liminika_runtime::RuntimeError::Pager(liminika_runtime::PagerError::StateStore(
            StateStoreError::VerificationFailed(_)
        ))
    ));
    assert_eq!(
        fault_rt.public_whole_view().effective_macro_epoch(),
        pre_corrupt_epoch
    );
    assert_eq!(
        fault_rt
            .public_whole_view()
            .render_live_mermaid_with_axes(MapFilter::All),
        pre_corrupt_mmd
    );
    hits.corrupt_load_reject += 1;
    hits.rollback_preserved += 1;

    // Inject partial multi-save failure on `flush_all` after stepping a clean turn.
    fault_store.clear_faults();
    let mut b_ok = StepBudget::new(4);
    let _ = fault_rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(2),
                base_input: &make_public_input(0x4400_0002, true, 20),
                query_sig: 0x4400_0002,
                telemetry: &telemetry,
                hop_budget: &mut b_ok,
                now_unix_sec: origin.saturating_add_sec(180),
            },
            None,
        )
        .expect("step space 2");
    fault_store.arm_fail_after_saves(0);
    let flush_err = fault_rt
        .flush_all()
        .expect_err("injected partial save fault must fail closed");
    assert!(matches!(
        flush_err,
        liminika_runtime::RuntimeError::Pager(liminika_runtime::PagerError::StateStore(
            StateStoreError::Io(_)
        ))
    ));
    hits.partial_save_reject += 1;

    // C. Multi-axis simultaneous `ceiling_or_fault` pressure oscillation & Tier-2 sleep/restore check.
    let broker_policy = BrokerPolicy {
        pressure_enter_headroom_q7: 32,
        pressure_exit_headroom_q7: 64,
        evict_hold: HoldTicks::new(1),
        suspend_hold: HoldTicks::new(2),
        restore_hold: HoldTicks::new(2),
    };
    let mut broker_rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("broker rt")
    .with_broker_policy(broker_policy)
    .expect("valid broker policy");

    let mut domains = [
        SimBrokerClient {
            id: ClientId(1),
            space: SpaceId(0),
            axis_mask: 0b0011,
            focused: true,
            floor_slots: 2,
            elastic_slots: 2,
            max_elastic_slots: 2,
            tier: OffloadTier::Tier0,
            sleeping: false,
        },
        SimBrokerClient {
            id: ClientId(2),
            space: SpaceId(1),
            axis_mask: 0b0011,
            focused: false,
            floor_slots: 1,
            elastic_slots: 1,
            max_elastic_slots: 1,
            tier: OffloadTier::Tier0,
            sleeping: false,
        },
    ];
    // 6 pressured ticks with simultaneous dual-axis `ceiling_or_fault`, then 6 nominal recovery ticks.
    for tick in 0..12usize {
        let readings = if tick < 6 {
            hits.multi_axis_wall_fault += 1;
            [
                AxisReading::new(AxisId::new(0).unwrap(), 8, true),
                AxisReading::new(AxisId::new(1).unwrap(), 12, true),
            ]
        } else {
            [
                AxisReading::new(AxisId::new(0).unwrap(), 120, false),
                AxisReading::new(AxisId::new(1).unwrap(), 120, false),
            ]
        };
        let dec = broker_rt.arbitrate_resources(&readings, &mut domains);
        assert!(!domains[0].sleeping && domains[0].total_slots() >= domains[0].floor_slots);
        for act in dec.actions {
            match act {
                BrokerAction::SuspendClient { .. } => hits.tier2_sleep += 1,
                BrokerAction::RestoredOneSlot { .. } => hits.tier2_restore += 1,
                _ => {}
            }
        }
    }

    // D. Cross-space `observes` chain + full cold restart `PublicOnly` 0-bit non-interference.
    let mut xlink_bp = build_timeless_cross_link_blueprint();
    // Append a confined confined space root to the same Runtime forest for paired-run testing.
    let confined_id = SpaceId(xlink_bp.spaces.len() as u32);
    xlink_bp.spaces.push(SpaceBlueprint {
        name: SECRET_CANARY_NAME.to_string(),
        parents: Vec::new(),
        required_parent_mask: 0,
        role_flags: PORT_ROLE_ANCHOR,
        temporal_kind: TemporalKind::Temporal,
        is_local_only: true,
        locality_sig_hint: SECRET_CANARY_SIG,
        space_tag: 9,
        topology: make_confined_secret_topo(),
        bound_specs: default_bounds(),
        residual: default_residual(),
        page_locator: PageLocator {
            blueprint_rel: "secret_canary.lmnk".to_string(),
            state_rel: Some("state/secret_canary.lmnkl".to_string()),
        },
        executor_slot: Some(ExecutorSlotId(99)),
        absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
        root_domain: None,
    });

    let store_a = FaultyMemStore::default();
    let store_b = FaultyMemStore::default();
    let mut rt_a = Runtime::new(
        &xlink_bp,
        Box::new(store_a.clone()),
        2,
        DecayUnitSec::new(60),
        origin,
    )
    .expect("rt_a");
    let mut rt_b = Runtime::new(
        &xlink_bp,
        Box::new(store_b.clone()),
        2,
        DecayUnitSec::new(60),
        origin,
    )
    .expect("rt_b");

    // Step `fast_leaf` (SpaceId(2), observes `timeless_rules`) in both worlds, and churn secret
    // confined_space ONLY in world B.
    let leaf_in = make_public_input(0x6600_0001, true, 30);
    for rt in [&mut rt_a, &mut rt_b] {
        let mut b = StepBudget::new(6);
        let out = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(2),
                    base_input: &leaf_in,
                    query_sig: 0x6600_0001,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(60),
                },
                None,
            )
            .expect("step fast_leaf");
        if out.timeless_links_consulted > 0 {
            hits.cross_space_observes += out.timeless_links_consulted;
        }
    }
    for k in 0..4u64 {
        let mut b = StepBudget::new(4);
        let _ = rt_b
            .step_space(
                StepRequest {
                    focus_id: confined_id,
                    base_input: &make_public_input(SECRET_CANARY_SIG ^ (k as u32), true, 60),
                    query_sig: SECRET_CANARY_SIG ^ (k as u32),
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(60 + k),
                },
                None,
            )
            .expect("churn confined space in world B");
    }
    rt_a.flush_all().expect("flush A");
    rt_b.flush_all().expect("flush B");

    // Cold restart BOTH runtimes from their persisted stores.
    let mut cold_a = Runtime::new(
        &xlink_bp,
        Box::new(store_a),
        2,
        DecayUnitSec::new(60),
        origin.saturating_add_sec(180),
    )
    .expect("cold_a");
    let mut cold_b = Runtime::new(
        &xlink_bp,
        Box::new(store_b),
        2,
        DecayUnitSec::new(60),
        origin.saturating_add_sec(180),
    )
    .expect("cold_b");

    let mut ba = StepBudget::new(6);
    let mut bb = StepBudget::new(6);
    let out_a = cold_a
        .step_space(
            StepRequest {
                focus_id: SpaceId(2),
                base_input: &leaf_in,
                query_sig: 0x6600_0001,
                telemetry: &telemetry,
                hop_budget: &mut ba,
                now_unix_sec: origin.saturating_add_sec(240),
            },
            None,
        )
        .expect("cold step A");
    let out_b = cold_b
        .step_space(
            StepRequest {
                focus_id: SpaceId(2),
                base_input: &leaf_in,
                query_sig: 0x6600_0001,
                telemetry: &telemetry,
                hop_budget: &mut bb,
                now_unix_sec: origin.saturating_add_sec(240),
            },
            None,
        )
        .expect("cold step B");
    assert_eq!(
        out_a.pulse, out_b.pulse,
        "cold-restart pulse non-interference"
    );
    assert_eq!(
        cold_a.public_whole_view().effective_macro_epoch(),
        cold_b.public_whole_view().effective_macro_epoch(),
        "cold-restart public_macro_epoch non-interference"
    );
    assert_eq!(
        cold_a
            .public_whole_view()
            .render_live_mermaid_with_axes(MapFilter::All),
        cold_b
            .public_whole_view()
            .render_live_mermaid_with_axes(MapFilter::All),
        "cold-restart PublicOnly Mermaid non-interference"
    );
    hits.cold_restart_non_interference += 1;

    // E. 6 Security-Transition Hit-Count Guards (2-zone confinement, 2-partition pager, overlay,
    //    space-binding CRC32, and downgrade rejection).
    {
        // E1. Confidential input into portable space fails closed with 0-bit PublicOnly invariance.
        let mut sec_in = make_public_input(0x7700_0001, true, 32);
        sec_in.observations[1].policy_tag |= POLICY_TAG_SECRET;
        sec_in.observations[1].restrict_mask |= RESTRICT_NO_EGRESS;
        let pre_pub = capture_public_digest(&cold_a);
        let mut b_sec = StepBudget::new(4);
        assert_eq!(
            cold_a
                .step_space(
                    StepRequest {
                        focus_id: SpaceId(0),
                        base_input: &sec_in,
                        query_sig: 0x7700_0001,
                        telemetry: &telemetry,
                        hop_budget: &mut b_sec,
                        now_unix_sec: origin.saturating_add_sec(250),
                    },
                    None,
                )
                .unwrap_err(),
            RuntimeError::ConfidentialInputInPortableSpace(SpaceId(0))
        );
        assert_eq!(capture_public_digest(&cold_a), pre_pub);
        hits.confidential_portable_reject += 1;

        // E2. Portable parent refuses to unfold a resonant local_only child.
        let mut pub_parent_topo = make_hub_topo();
        pub_parent_topo.ports[3] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
        pub_parent_topo.recompute_masks();
        let unfold_bp = GraphBlueprint {
            spaces: vec![
                SpaceBlueprint {
                    name: "pub_parent".to_string(),
                    parents: Vec::new(),
                    required_parent_mask: 0,
                    role_flags: PORT_ROLE_ANCHOR,
                    temporal_kind: TemporalKind::Temporal,
                    is_local_only: false,
                    locality_sig_hint: 0x8800_0001,
                    space_tag: 1,
                    topology: pub_parent_topo,
                    bound_specs: default_bounds(),
                    residual: default_residual(),
                    page_locator: PageLocator {
                        blueprint_rel: "pub_parent.lmnk".to_string(),
                        state_rel: None,
                    },
                    executor_slot: None,
                    absence_mode: None,
                    root_domain: None,
                },
                SpaceBlueprint {
                    name: "confined_child".to_string(),
                    parents: vec![liminika_runtime::ParentBinding { parent: 0, port: 4 }],
                    required_parent_mask: 0,
                    role_flags: PORT_ROLE_SUBSPACE,
                    temporal_kind: TemporalKind::Temporal,
                    is_local_only: true,
                    locality_sig_hint: 0x8800_0001,
                    space_tag: 2,
                    topology: make_confined_secret_topo(),
                    bound_specs: default_bounds(),
                    residual: default_residual(),
                    page_locator: PageLocator {
                        blueprint_rel: "confined_child.lmnk".to_string(),
                        state_rel: None,
                    },
                    executor_slot: None,
                    absence_mode: None,
                    root_domain: None,
                },
            ],
            cross_links: Vec::new(),
        };
        let mut unfold_rt = Runtime::new(
            &unfold_bp,
            Box::new(NoopStateStore::new()),
            4,
            DecayUnitSec::DISABLED,
            origin,
        )
        .expect("unfold_rt");
        let mut b_unf = StepBudget::new(6);
        let unf_out = unfold_rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(0),
                    base_input: &make_public_input(0x8800_0001, false, 0),
                    query_sig: 0x8800_0001,
                    telemetry: &telemetry,
                    hop_budget: &mut b_unf,
                    now_unix_sec: origin,
                },
                None,
            )
            .expect("step portable parent");
        assert!(unf_out.unfolded_children.is_empty());
        assert_eq!(
            unfold_rt
                .whole_view(TelemetryScope::LocalInclusive)
                .space_epoch_header(SpaceId(1))
                .unwrap()
                .local_epoch,
            LogicalEpoch::ZERO
        );
        hits.confined_unfold_blocked += 1;

        // E3. 2-partition PageManager non-interference: confined LRU churn never evicts public.
        let part_bp = GraphBlueprint {
            spaces: vec![
                SpaceBlueprint {
                    name: "pub_a".to_string(),
                    parents: Vec::new(),
                    required_parent_mask: 0,
                    role_flags: PORT_ROLE_ANCHOR,
                    temporal_kind: TemporalKind::Temporal,
                    is_local_only: false,
                    locality_sig_hint: 0x9100_0001,
                    space_tag: 1,
                    topology: make_portable_egress_view_topo(),
                    bound_specs: default_bounds(),
                    residual: default_residual(),
                    page_locator: PageLocator {
                        blueprint_rel: "pub_a.lmnk".to_string(),
                        state_rel: Some("state/pub_a.lmnkl".to_string()),
                    },
                    executor_slot: Some(ExecutorSlotId(1)),
                    absence_mode: None,
                    root_domain: None,
                },
                SpaceBlueprint {
                    name: "pub_b".to_string(),
                    parents: Vec::new(),
                    required_parent_mask: 0,
                    role_flags: PORT_ROLE_ANCHOR,
                    temporal_kind: TemporalKind::Temporal,
                    is_local_only: false,
                    locality_sig_hint: 0x9100_0002,
                    space_tag: 2,
                    topology: make_portable_egress_view_topo(),
                    bound_specs: default_bounds(),
                    residual: default_residual(),
                    page_locator: PageLocator {
                        blueprint_rel: "pub_b.lmnk".to_string(),
                        state_rel: Some("state/pub_b.lmnkl".to_string()),
                    },
                    executor_slot: Some(ExecutorSlotId(2)),
                    absence_mode: None,
                    root_domain: None,
                },
                SpaceBlueprint {
                    name: "conf_a".to_string(),
                    parents: Vec::new(),
                    required_parent_mask: 0,
                    role_flags: PORT_ROLE_ANCHOR,
                    temporal_kind: TemporalKind::Temporal,
                    is_local_only: true,
                    locality_sig_hint: 0x9200_0001,
                    space_tag: 3,
                    topology: make_portable_egress_view_topo(),
                    bound_specs: default_bounds(),
                    residual: default_residual(),
                    page_locator: PageLocator {
                        blueprint_rel: "conf_a.lmnk".to_string(),
                        state_rel: Some("state/conf_a.lmnkl".to_string()),
                    },
                    executor_slot: Some(ExecutorSlotId(3)),
                    absence_mode: None,
                    root_domain: None,
                },
                SpaceBlueprint {
                    name: "conf_b".to_string(),
                    parents: Vec::new(),
                    required_parent_mask: 0,
                    role_flags: PORT_ROLE_ANCHOR,
                    temporal_kind: TemporalKind::Temporal,
                    is_local_only: true,
                    locality_sig_hint: 0x9200_0002,
                    space_tag: 4,
                    topology: make_portable_egress_view_topo(),
                    bound_specs: default_bounds(),
                    residual: default_residual(),
                    page_locator: PageLocator {
                        blueprint_rel: "conf_b.lmnk".to_string(),
                        state_rel: Some("state/conf_b.lmnkl".to_string()),
                    },
                    executor_slot: Some(ExecutorSlotId(4)),
                    absence_mode: None,
                    root_domain: None,
                },
            ],
            cross_links: Vec::new(),
        };
        let part_store = FaultyMemStore::default();
        let mut part_rt = Runtime::new(
            &part_bp,
            Box::new(part_store.clone()),
            1,
            DecayUnitSec::DISABLED,
            origin,
        )
        .expect("part_rt");
        let mut bp0 = StepBudget::new(4);
        let _ = part_rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(0),
                    base_input: &make_public_input(0x9100_0001, true, 16),
                    query_sig: 0x9100_0001,
                    telemetry: &telemetry,
                    hop_budget: &mut bp0,
                    now_unix_sec: origin,
                },
                None,
            )
            .expect("step pub_a");
        let mut conf_evictions = 0usize;
        for (idx_turn, cid) in [SpaceId(2), SpaceId(3), SpaceId(2)].into_iter().enumerate() {
            let mut bc = StepBudget::new(4);
            let out = part_rt
                .step_space(
                    StepRequest {
                        focus_id: cid,
                        base_input: &make_public_input(0x9200_0001 + idx_turn as u32, true, 20),
                        query_sig: 0x9200_0001 + idx_turn as u32,
                        telemetry: &telemetry,
                        hop_budget: &mut bc,
                        now_unix_sec: origin.saturating_add_sec(10 + idx_turn as u64),
                    },
                    None,
                )
                .expect("step confined");
            conf_evictions += out.evictions;
        }
        assert!(conf_evictions > 0);
        assert_eq!(part_rt.public_whole_view().public_resident_space_count(), 1);
        let mut bp0_again = StepBudget::new(4);
        let pub_again = part_rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(0),
                    base_input: &make_public_input(0x9100_0001, true, 16),
                    query_sig: 0x9100_0001,
                    telemetry: &telemetry,
                    hop_budget: &mut bp0_again,
                    now_unix_sec: origin.saturating_add_sec(20),
                },
                None,
            )
            .expect("pub_a still resident");
        assert_eq!(pub_again.evictions, 0);
        hits.public_partition_non_interference_eviction += conf_evictions;

        // E4. Ephemeral overlay lifecycle (spawn -> step -> delete -> 0 residue).
        let ov_handle = part_rt
            .spawn_ephemeral_overlay(OverlaySpawnRequest::for_local_space(
                SpaceId(2),
                0x9300_0001,
            ))
            .expect("spawn overlay");
        let _ = part_rt
            .step_ephemeral_overlay(
                ov_handle,
                &make_public_input(0x9300_0001, true, 24),
                &telemetry,
            )
            .expect("step overlay");
        part_rt
            .delete_ephemeral_overlay_state(ov_handle)
            .expect("delete overlay");
        assert_eq!(
            part_rt
                .whole_view(TelemetryScope::LocalInclusive)
                .has_overlay_residue(),
            Some(false)
        );
        hits.overlay_lifecycle += 1;

        // E5. Space-binding CRC32 mismatch (same topology, swapped space file -> fail-closed).
        part_rt.flush_all().expect("flush part_rt");
        let pub_a_state = part_store
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .get("state/pub_a.lmnkl")
            .cloned()
            .expect("pub_a saved");
        part_store
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .insert("state/pub_b.lmnkl".to_string(), pub_a_state);
        let mut b_swap = StepBudget::new(4);
        let swap_err = part_rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(1),
                    base_input: &make_public_input(0x9100_0002, true, 16),
                    query_sig: 0x9100_0002,
                    telemetry: &telemetry,
                    hop_budget: &mut b_swap,
                    now_unix_sec: origin.saturating_add_sec(30),
                },
                None,
            )
            .expect_err("swapped space_binding_blake3 must fail closed");
        assert!(matches!(
            swap_err,
            RuntimeError::Pager(PagerError::StateStore(StateStoreError::VerificationFailed(
                StateVerificationFailure::SpaceBindingMismatch
            )))
        ));
        hits.space_binding_crc_mismatch += 1;

        // E6. Confidential downgrade denied (confidential origin_flags loaded into portable space).
        let (_conf_bind, conf_a_state) = part_store
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .get("state/conf_a.lmnkl")
            .cloned()
            .expect("conf_a saved");
        let pub_b_node = part_rt.graph().node(SpaceId(1)).unwrap();
        let pub_b_loc = part_rt.graph().locator(SpaceId(1)).unwrap();
        let pub_b_name = part_rt.graph().name(SpaceId(1)).unwrap();
        let pub_b_bind = dst_binding_bytes(liminika_runtime::SpaceBindingSpec {
            blueprint_scope: &pub_b_loc.blueprint_rel,
            space_name: pub_b_name,
            domain: pub_b_node.root_domain,
            is_local_only: pub_b_node.is_local_only,
        });
        part_store
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .insert("state/pub_b.lmnkl".to_string(), (pub_b_bind, conf_a_state));
        let mut b_down = StepBudget::new(4);
        let down_err = part_rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(1),
                    base_input: &make_public_input(0x9100_0002, true, 16),
                    query_sig: 0x9100_0002,
                    telemetry: &telemetry,
                    hop_budget: &mut b_down,
                    now_unix_sec: origin.saturating_add_sec(40),
                },
                None,
            )
            .expect_err("confidential origin state into portable space must fail closed");
        assert!(matches!(
            down_err,
            RuntimeError::Pager(PagerError::StateStore(StateStoreError::VerificationFailed(
                StateVerificationFailure::ConfidentialDowngradeDenied
            )))
        ));
        hits.confidential_downgrade_denied += 1;
    }

    // F. Phase 3.5 R2/R3 Security & Privacy Boundaries (RuntimeId isolation, BroadcastProfile
    //    lockout + 0-bit NI, 2-zone PublicIngressRing 0-bit NI + INV-11 rollback exclusion, and
    //    multi-parent diamond DAG + ProvenancePin4 + +-4 WindowFrame + Recall isolation).
    {
        use liminika_runtime::{
            BroadcastError, OverlayError, ParentBinding, RecallQuery, RootDomain,
        };

        // F1. Cross-runtime RuntimeId isolation on OverlayHandle & BroadcastProfile witness.
        let mut rt_x = Runtime::new(
            &bp,
            Box::new(NoopStateStore::new()),
            4,
            DecayUnitSec::DISABLED,
            origin,
        )
        .expect("rt_x");
        let mut rt_y = Runtime::new(
            &bp,
            Box::new(NoopStateStore::new()),
            4,
            DecayUnitSec::DISABLED,
            origin,
        )
        .expect("rt_y");
        let mut ov_req = OverlaySpawnRequest::for_local_space(SpaceId(4), 0xA100_0001);
        ov_req.min_strain_threshold = 0;
        let foreign_ov = rt_x
            .spawn_ephemeral_overlay(ov_req)
            .expect("spawn rt_x overlay");
        assert_eq!(
            rt_y.step_ephemeral_overlay(
                foreign_ov,
                &make_public_input(0xA100_0001, true, 16),
                &telemetry
            ),
            Err(OverlayError::RuntimeMismatch)
        );
        let prof_x = rt_x.lock_broadcast_profile();
        let _prof_y = rt_y.lock_broadcast_profile();
        assert_eq!(
            prof_x.view(&rt_y).unwrap_err(),
            BroadcastError::RuntimeMismatch
        );
        hits.runtime_id_cross_isolation += 1;

        // F2 & F3. Paired-world BroadcastProfile lockout + 0-bit NI + PublicIngressRing 0-bit NI.
        let mut pub_world = Runtime::new(
            &bp,
            Box::new(NoopStateStore::new()),
            4,
            DecayUnitSec::DISABLED,
            origin,
        )
        .expect("pub_world");
        let mut conf_world = Runtime::new(
            &bp,
            Box::new(NoopStateStore::new()),
            4,
            DecayUnitSec::DISABLED,
            origin,
        )
        .expect("conf_world");

        let pub_in = make_public_input(0xB100_0001, true, 24);
        let conf_in = make_confined_secret_input(0xB200_0001, 40);
        for rt in [&mut pub_world, &mut conf_world] {
            let mut b = StepBudget::new(6);
            let _ = rt
                .step_space(
                    StepRequest {
                        focus_id: SpaceId(0),
                        base_input: &pub_in,
                        query_sig: 0xB100_0001,
                        telemetry: &telemetry,
                        hop_budget: &mut b,
                        now_unix_sec: origin,
                    },
                    None,
                )
                .expect("paired public step");
        }
        // Step confined space only on `conf_world`, plus trigger an INV-11 rejected turn.
        {
            let mut b = StepBudget::new(6);
            let _ = conf_world
                .step_space(
                    StepRequest {
                        focus_id: SpaceId(4),
                        base_input: &conf_in,
                        query_sig: 0xB200_0001,
                        telemetry: &telemetry,
                        hop_budget: &mut b,
                        now_unix_sec: origin.saturating_add_sec(5),
                    },
                    None,
                )
                .expect("confined step");
            let mut b_rej = StepBudget::new(4);
            assert_eq!(
                conf_world
                    .step_space(
                        StepRequest {
                            focus_id: SpaceId(0),
                            base_input: &conf_in,
                            query_sig: 0xB200_0002,
                            telemetry: &telemetry,
                            hop_budget: &mut b_rej,
                            now_unix_sec: origin.saturating_add_sec(6),
                        },
                        None,
                    )
                    .unwrap_err(),
                RuntimeError::ConfidentialInputInPortableSpace(SpaceId(0))
            );
        }
        assert_eq!(
            pub_world.public_ingress_ring().snapshot_entries(),
            conf_world.public_ingress_ring().snapshot_entries(),
            "PublicIngressRing must be 0-bit NI across confined activity & rejected turns"
        );
        assert_eq!(pub_world.public_ingress_ring().len(), 1);
        assert_eq!(
            conf_world
                .confined_ingress_snapshot()
                .expect("pre-lock confined ingress snapshot")
                .len(),
            1
        );
        hits.public_ingress_ring_ni += 1;

        let prof_pub = pub_world.lock_broadcast_profile();
        let prof_conf = conf_world.lock_broadcast_profile();
        assert!(
            conf_world.confined_ingress_snapshot().is_none(),
            "BroadcastProfile lockout must zero-scrub and hide confined ingress snapshot"
        );
        assert_eq!(
            prof_pub
                .view(&pub_world)
                .expect("view pub")
                .effective_macro_epoch(),
            prof_conf
                .view(&conf_world)
                .expect("view conf")
                .effective_macro_epoch(),
            "BroadcastProfile macro epoch must be 0-bit NI"
        );
        assert_eq!(
            prof_pub
                .view(&pub_world)
                .expect("view pub")
                .render_live_mermaid(MapFilter::All),
            prof_conf
                .view(&conf_world)
                .expect("view conf")
                .render_live_mermaid(MapFilter::All),
            "BroadcastProfile Mermaid must be 0-bit NI"
        );
        let mut b_lock = StepBudget::new(4);
        assert_eq!(
            pub_world
                .step_space(
                    StepRequest {
                        focus_id: SpaceId(4),
                        base_input: &conf_in,
                        query_sig: 0xB200_0003,
                        telemetry: &telemetry,
                        hop_budget: &mut b_lock,
                        now_unix_sec: origin.saturating_add_sec(10),
                    },
                    None,
                )
                .unwrap_err(),
            RuntimeError::BroadcastLockoutActive(SpaceId(4))
        );
        hits.broadcast_lockout_and_ni += 1;

        // F4. Multi-parent diamond DAG (required_parent_mask) + +-4 WindowFrame + Recall isolation.
        let mut dag_hub = make_hub_topo();
        dag_hub.ports[3] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
        dag_hub.recompute_masks();
        let dag_bp = GraphBlueprint {
            spaces: vec![
                SpaceBlueprint {
                    name: "dag_a".to_string(),
                    parents: Vec::new(),
                    required_parent_mask: 0,
                    role_flags: PORT_ROLE_ANCHOR,
                    temporal_kind: TemporalKind::Temporal,
                    is_local_only: false,
                    locality_sig_hint: 0xC100_0001,
                    space_tag: 1,
                    topology: dag_hub,
                    bound_specs: default_bounds(),
                    residual: default_residual(),
                    page_locator: PageLocator {
                        blueprint_rel: "dag.lmnk".to_string(),
                        state_rel: None,
                    },
                    executor_slot: None,
                    absence_mode: None,
                    root_domain: Some(RootDomain::State),
                },
                SpaceBlueprint {
                    name: "dag_b".to_string(),
                    parents: Vec::new(),
                    required_parent_mask: 0,
                    role_flags: PORT_ROLE_ANCHOR,
                    temporal_kind: TemporalKind::Temporal,
                    is_local_only: false,
                    locality_sig_hint: 0xC100_0002,
                    space_tag: 2,
                    topology: dag_hub,
                    bound_specs: default_bounds(),
                    residual: default_residual(),
                    page_locator: PageLocator {
                        blueprint_rel: "dag.lmnk".to_string(),
                        state_rel: None,
                    },
                    executor_slot: None,
                    absence_mode: None,
                    root_domain: Some(RootDomain::State),
                },
                SpaceBlueprint {
                    name: "dag_join".to_string(),
                    parents: vec![
                        ParentBinding { parent: 0, port: 4 },
                        ParentBinding { parent: 1, port: 4 },
                    ],
                    required_parent_mask: 0b01,
                    role_flags: PORT_ROLE_SUBSPACE,
                    temporal_kind: TemporalKind::Temporal,
                    is_local_only: false,
                    locality_sig_hint: 0xC100_0003,
                    space_tag: 3,
                    topology: dag_hub,
                    bound_specs: default_bounds(),
                    residual: default_residual(),
                    page_locator: PageLocator {
                        blueprint_rel: "dag.lmnk".to_string(),
                        state_rel: None,
                    },
                    executor_slot: None,
                    absence_mode: None,
                    root_domain: Some(RootDomain::State),
                },
                SpaceBlueprint {
                    name: "dag_conf".to_string(),
                    parents: Vec::new(),
                    required_parent_mask: 0,
                    role_flags: PORT_ROLE_ANCHOR,
                    temporal_kind: TemporalKind::Temporal,
                    is_local_only: true,
                    locality_sig_hint: 0xC100_0004,
                    space_tag: 4,
                    topology: make_confined_secret_topo(),
                    bound_specs: default_bounds(),
                    residual: default_residual(),
                    page_locator: PageLocator {
                        blueprint_rel: "dag.lmnk".to_string(),
                        state_rel: None,
                    },
                    executor_slot: None,
                    absence_mode: None,
                    root_domain: Some(RootDomain::State),
                },
            ],
            cross_links: Vec::new(),
        };
        let mut dag_rt = Runtime::new(
            &dag_bp,
            Box::new(NoopStateStore::new()),
            4,
            DecayUnitSec::DISABLED,
            origin,
        )
        .expect("dag_rt");
        assert!(
            dag_rt
                .focus_window_and_release(SpaceId(3), 4, TelemetryScope::PublicOnly)
                .is_err(),
            "Public WindowFrame focus on confined space must fail closed"
        );
        let _ = dag_rt
            .focus_window_and_release(SpaceId(2), 4, TelemetryScope::PublicOnly)
            .expect("public window focus");
        let win = dag_rt.active_window(TelemetryScope::PublicOnly);
        assert!(
            win.iter().any(|e| e.space_id == SpaceId(0))
                && win.iter().any(|e| e.space_id == SpaceId(1))
                && win.iter().any(|e| e.space_id == SpaceId(2))
        );
        assert!(
            win.iter().all(|e| e.space_id != SpaceId(3)),
            "Public WindowFrame must never include confined child"
        );
        let mut b_dag = StepBudget::new(6);
        let _ = dag_rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(2),
                    base_input: &make_public_input(0xC100_0003, true, 16),
                    query_sig: 0xC100_0003,
                    telemetry: &telemetry,
                    hop_budget: &mut b_dag,
                    now_unix_sec: origin,
                },
                None,
            )
            .expect("step multi-parent join");
        let pub_recall =
            dag_rt.recall_public_dormant(RecallQuery::by_locality_sig(0xC100_0004, 0, 4));
        assert!(
            pub_recall.iter().all(|c| c.space_id != SpaceId(3)),
            "PublicRecallIndex must never surface confined space"
        );
        hits.multi_parent_dag_provenance_window_recall += 1;
    }

    // Self-assert all 22 DST transition categories were hit >= 1 time, plus positive control!
    hits.assert_all_hit().expect("DST Hit-Count Guard");
    assert!(
        DstHitCounts::default().assert_all_hit().is_err(),
        "Hit-Count Guard positive control must reject zero counts"
    );
}
