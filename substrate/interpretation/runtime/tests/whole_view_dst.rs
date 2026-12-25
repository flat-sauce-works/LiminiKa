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

mod common;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use common::{binding_bytes, default_residual, interior_input, space_bp, step_rt};
use liminika_kernel::{
    KernelInput, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE,
    PORT_ROLE_TEMPORAL, PORT_ROLE_TIMELESS, PORT_ROLE_TOPOLOGY_VIEW, PhysicalBoundSpec, PortSpec,
    SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS, TOPOLOGY_FLAG_TIMELESS,
};
use liminika_liminal::{
    BoundaryPulse, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LogicalEpoch,
    POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET,
    POLICY_TAG_UNTRUSTED_IN, PULSE_FLAG_NOMINAL_RETURN, PolicyTag, Q7_UNIT, RESTRICT_LOCAL_ONLY,
    RESTRICT_NO_EGRESS, RESTRICT_PINNED, ScopeFrame, TagClause, TemporalKind,
};
use liminika_runtime::{
    AbsenceClockMode, AxisId, AxisReading, AxisTelemetrySnapshot, BoundaryStrain, BroadcastError,
    BrokerAction, BrokerClient, BrokerPolicy, BrokerRecencyView, ClientId,
    CrossBoundaryLinkBlueprint, DecayUnitSec, DormantSpaceState, ExecutorSlotHook, ExecutorSlotId,
    GraphBlueprint, HoldTicks, MAX_BROKER_AXES, MapFilter, MapTelemetrySnapshot, NoopStateStore,
    OffloadTier, OverlayError, OverlaySpawnRequest, PagerError, ParentBinding, PersistenceMode,
    RUNTIME_BOUND_AXES, RecallQuery, ReclaimResult, RootDomain, Runtime, RuntimeError,
    SlotHookError, SlotHookErrorKind, SpaceBindingSpec, SpaceBlueprint, SpaceEpochHeader, SpaceId,
    SpaceStateStore, StateLoadExpectation, StateStoreError, StateVerificationFailure,
    StaticTelemetrySource, TelemetryScope, WallClockSec, WarmPoolViewStats,
};

const DEFAULT_DST_SEEDS: usize = 32;
const DEFAULT_OPS_PER_SEED: usize = 64;
const MAX_SHRINK_EVALS: usize = 256;
const SECRET_CANARY_NAME: &str = "secret_canary_confined";
const SECRET_CANARY_SIG: u32 = 0x5EC0_CA4A;

// ---------------------------------------------------------------------------
// Inline SplitMix64 PRNG (0 external deps) & bounded ddmin shrinker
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

fn fail(kind: FailureKind, detail: String) -> Option<FailureReport> {
    Some(FailureReport { kind, detail })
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

fn run_dst_seeds<Op: Clone + std::fmt::Debug>(
    suite_name: &str,
    gen_ops: impl Fn(u64, usize) -> Vec<Op>,
    mut check: impl FnMut(&[Op]) -> Option<FailureReport>,
) {
    for seed in configured_seeds() {
        let ops = gen_ops(seed, DEFAULT_OPS_PER_SEED);
        if let Some(first) = check(&ops) {
            let shrunk = ddmin_shrink(&ops, first.kind, &mut check);
            let detail = check(&shrunk).map(|r| r.detail).unwrap_or(first.detail);
            panic!(
                "{suite_name} failed ({:?}) on seed {seed} (shrunk {} -> {} ops)\n\
                 reason: {detail}\n\
                 repro: LMNK_DST_SEED={seed} cargo test --locked -p liminika-runtime \
                 --test whole_view_dst {suite_name}\n\
                 minimal trace: {shrunk:#?}",
                first.kind,
                ops.len(),
                shrunk.len(),
            );
        }
    }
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
    fn lock_inner(&self) -> std::sync::MutexGuard<'_, FaultyStoreInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn arm(&self, save: bool, load: bool, corrupt: bool, after: Option<usize>) {
        let mut g = self.lock_inner();
        g.fail_next_save = save;
        g.fail_next_load = load;
        g.corrupt_next_load = corrupt;
        g.fail_after_saves = after;
    }
    fn snapshot_entries(&self) -> BTreeMap<String, DormantSpaceState> {
        self.lock_inner()
            .entries
            .iter()
            .map(|(k, (_, v))| (k.clone(), v.clone()))
            .collect()
    }
}

impl SpaceStateStore for FaultyMemStore {
    fn mode(&self) -> PersistenceMode {
        PersistenceMode::Persistent
    }
    fn compute_space_binding(&self, spec: SpaceBindingSpec<'_>) -> [u8; 32] {
        binding_bytes(spec)
    }
    fn load_state(
        &self,
        rel_path: &str,
        expect: StateLoadExpectation,
    ) -> Result<Option<DormantSpaceState>, StateStoreError> {
        let mut g = self.lock_inner();
        if g.fail_next_load {
            g.fail_next_load = false;
            return Err(StateStoreError::Io(std::io::ErrorKind::Interrupted));
        }
        let Some((saved_bind, mut st)) = g.entries.get(rel_path).cloned() else {
            return Ok(None);
        };
        if g.corrupt_next_load {
            g.corrupt_next_load = false;
            st.meta.topology_crc32 ^= 0x0001_0001;
        }
        let verif = if st.meta.topology_crc32 != expect.topology_crc32 {
            Some(StateVerificationFailure::TopologyCrcMismatch)
        } else if saved_bind != expect.space_binding_blake3 {
            Some(StateVerificationFailure::SpaceBindingMismatch)
        } else if !expect.is_local_only && st.has_confidential_markers() {
            Some(StateVerificationFailure::ConfidentialDowngradeDenied)
        } else {
            None
        };
        if let Some(v) = verif {
            return Err(StateStoreError::VerificationFailed(v));
        }
        g.loads += 1;
        Ok(Some(st))
    }

    fn save_state(
        &self,
        rel_path: &str,
        bind: [u8; 32],
        state: &DormantSpaceState,
    ) -> Result<(), StateStoreError> {
        let mut g = self.lock_inner();
        if g.fail_next_save {
            g.fail_next_save = false;
            return Err(StateStoreError::Io(std::io::ErrorKind::StorageFull));
        }
        if let Some(rem) = g.fail_after_saves {
            if rem == 0 {
                g.fail_after_saves = None;
                return Err(StateStoreError::Io(std::io::ErrorKind::WriteZero));
            }
            g.fail_after_saves = Some(rem - 1);
        }
        g.entries
            .insert(rel_path.to_string(), (bind, state.clone()));
        g.saves += 1;
        Ok(())
    }
}

struct SelectiveSlotHook {
    fail_slot: Option<ExecutorSlotId>,
}

impl ExecutorSlotHook for SelectiveSlotHook {
    fn on_slot_evicted(&mut self, _: SpaceId, _: ExecutorSlotId) {}
    fn on_slot_activated(
        &mut self,
        sid: SpaceId,
        slot: ExecutorSlotId,
    ) -> Result<(), SlotHookError> {
        if self.fail_slot == Some(slot) {
            return Err(SlotHookError::new(
                SlotHookErrorKind::Unavailable,
                sid,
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

fn dst_bounds() -> [PhysicalBoundSpec; RUNTIME_BOUND_AXES] {
    let b = PhysicalBoundSpec::new(28_000, 2_048, 2, 16, 40);
    [b, b]
}

fn map5<T>(mut f: impl FnMut(SpaceId) -> T) -> Vec<T> {
    (0..5u32).map(|i| f(SpaceId(i))).collect()
}

fn dstep(
    rt: &mut Runtime,
    fb: (u32, u8),
    inp: &KernelInput,
    sig: u32,
    now: WallClockSec,
) -> Result<liminika_runtime::StepOutcome, RuntimeError> {
    let tel = StaticTelemetrySource::new([2_500, 2_500]);
    step_rt(rt, fb, inp, sig, &tel, now, None)
}

fn dstep_pub(
    rt: &mut Runtime,
    f: u32,
    sig: u32,
    conf: u8,
    now: WallClockSec,
) -> Result<liminika_runtime::StepOutcome, RuntimeError> {
    dstep(rt, (f, 6), &make_public_input(sig, true, conf), sig, now)
}

fn mmd_axes(rt: &Runtime) -> String {
    rt.public_whole_view()
        .render_live_mermaid_with_axes(MapFilter::All)
}

fn dst_space(
    name: &str,
    parent: Option<(usize, u8)>,
    topology: SpaceTopology,
    sig: u32,
    tag: u16,
    slot: Option<u32>,
) -> SpaceBlueprint {
    let mut s = space_bp(name, parent, topology, dst_bounds());
    s.locality_sig_hint = sig;
    s.space_tag = tag;
    s.residual = default_residual();
    s.page_locator.state_rel = Some(format!("state/{name}.lmnkl"));
    s.executor_slot = slot.map(ExecutorSlotId);
    s.absence_mode = Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60)));
    s
}

fn eph_rt(bp: &GraphBlueprint, lru: usize, decay: DecayUnitSec, origin: WallClockSec) -> Runtime {
    Runtime::new(bp, Box::new(NoopStateStore::new()), lru, decay, origin).expect("ephemeral rt")
}

fn mem_rt(
    bp: &GraphBlueprint,
    store: FaultyMemStore,
    lru: usize,
    decay: DecayUnitSec,
    origin: WallClockSec,
) -> Runtime {
    Runtime::new(bp, Box::new(store), lru, decay, origin).expect("persistent rt")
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
    let mut topo = make_portable_egress_view_topo();
    topo.port_count = 7;
    for slot in topo.ports.iter_mut().take(7).skip(4) {
        *slot = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_SUBSPACE | PORT_ROLE_TEMPORAL);
    }
    topo.recompute_masks();
    topo.lanes[0] = LaneSpec::new(0b111_1111, 0b0001, 64, LANE_FLAG_BYPASS_OK);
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
    let (hub, pt) = (make_hub_topo(), make_portable_egress_view_topo());
    let mut confined = dst_space(
        SECRET_CANARY_NAME,
        None,
        make_confined_secret_topo(),
        SECRET_CANARY_SIG,
        99,
        Some(99),
    );
    confined.is_local_only = true;
    GraphBlueprint {
        spaces: vec![
            dst_space("portable_hub", None, hub, 0x1122_3300, 1, Some(10)),
            dst_space(
                "portable_leaf_a",
                Some((0, 4)),
                pt,
                0x2233_4401,
                2,
                Some(11),
            ),
            dst_space(
                "portable_leaf_b",
                Some((0, 5)),
                pt,
                0x3344_5502,
                3,
                Some(12),
            ),
            dst_space(
                "portable_leaf_c",
                Some((0, 6)),
                pt,
                0x4455_6603,
                4,
                Some(13),
            ),
            confined,
        ],
        cross_links: Vec::new(),
    }
}

fn make_public_input(sig: u32, exterior: bool, conflict_q7: u8) -> KernelInput {
    let mut inp = interior_input(sig);
    inp.scope = ScopeFrame::new(0b0011, 0b0111, 0);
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
    let mut inp = interior_input(sig);
    inp.scope = ScopeFrame::new(0b0011, 0b0111, 0);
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
    PublicStep(u32, u32, bool, u8, u64),
    ConfinedBurst(u8, u32, u8, u64),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PublicViewDigest {
    macro_epoch: LogicalEpoch,
    forbidden_exposed: bool,
    live_telemetry: MapTelemetrySnapshot,
    prior_telemetry: MapTelemetrySnapshot,
    boundary_strain: BoundaryStrain,
    prior_boundary_strain: BoundaryStrain,
    deviation_windows: Vec<Option<u32>>,
    deviation_coactivity_01: Option<(u32, u32)>,
    public_base_crc32: u32,
    public_map_crc32: u32,
    warm_stats: WarmPoolViewStats,
    visible_count: usize,
    pulses: Vec<Option<BoundaryPulse>>,
    step_counts: Vec<Option<u32>>,
    static_mermaid: String,
    live_mermaid: String,
    live_mermaid_with_axes: String,
    estimated_index_ram_bytes: Option<usize>,
}

fn capture_public_digest(rt: &Runtime) -> PublicViewDigest {
    let v = rt.public_whole_view();
    PublicViewDigest {
        macro_epoch: v.effective_macro_epoch(),
        forbidden_exposed: v.physical_clock().is_some()
            || v.overlay_summary().is_some()
            || v.promoted_overlays().is_some()
            || v.resident_space_count().is_some(),
        live_telemetry: *v.live_telemetry(),
        prior_telemetry: *v.prior_telemetry(),
        boundary_strain: v.boundary_strain(),
        prior_boundary_strain: v.prior_boundary_strain(),
        deviation_windows: map5(|id| v.space_deviation_window(id)),
        deviation_coactivity_01: v.deviation_coactivity(SpaceId(0), SpaceId(1)),
        public_base_crc32: rt.graph().public_base_crc32(),
        public_map_crc32: rt.graph().map_crc32(TelemetryScope::PublicOnly),
        warm_stats: v.warm_pool_stats(),
        visible_count: v.visible_space_count(),
        pulses: map5(|id| v.space_pulse(id).copied()),
        step_counts: map5(|id| v.space_step_count(id)),
        static_mermaid: v.render_static_mermaid(MapFilter::All),
        live_mermaid: v.render_live_mermaid(MapFilter::All),
        live_mermaid_with_axes: v.render_live_mermaid_with_axes(MapFilter::All),
        estimated_index_ram_bytes: v.estimated_index_ram_bytes(),
    }
}

fn gen_paired_run_ops(seed: u64, len: usize) -> Vec<PairedWorldOp> {
    let mut rng = SplitMix64::new(seed);
    (0..len)
        .map(|_| {
            if rng.chance(2, 5) {
                PairedWorldOp::ConfinedBurst(
                    (rng.next_u32() % 3 + 1) as u8,
                    SECRET_CANARY_SIG ^ (rng.next_u32() & 0x0000_00FF),
                    (rng.next_u32() % 110 + 16) as u8,
                    u64::from(rng.next_u32() % 180),
                )
            } else {
                let conf = if rng.chance(1, 3) {
                    (rng.next_u32() % 96) as u8
                } else {
                    0
                };
                PairedWorldOp::PublicStep(
                    rng.next_u32() % 4,
                    0x1000_0001 | (rng.next_u32() & 0x00FF_FF00),
                    rng.chance(1, 3),
                    conf,
                    u64::from(rng.next_u32() % 120),
                )
            }
        })
        .collect()
}

fn run_non_interference_check(
    ops: &[PairedWorldOp],
    inject_synthetic_leak: bool,
) -> Option<FailureReport> {
    let bp = build_mixed_blueprint();
    let origin = WallClockSec::new(1_760_000_000);
    let tel = StaticTelemetrySource::new([2_500, 2_500]);
    let mut rt_a = eph_rt(&bp, 16, DecayUnitSec::new(60), origin);
    let mut rt_b = eph_rt(&bp, 16, DecayUnitSec::new(60), origin);

    let mut pub_sec = origin.raw();
    for (idx, op) in ops.iter().enumerate() {
        match *op {
            PairedWorldOp::PublicStep(space_idx, sig, exterior, conflict_q7, dt_sec) => {
                pub_sec = pub_sec.saturating_add(dt_sec);
                let now = WallClockSec::new(pub_sec);
                let inp = make_public_input(sig, exterior, conflict_q7);
                let out_a = dstep(&mut rt_a, (space_idx, 6), &inp, sig, now).expect("A");
                let mut out_b = dstep(&mut rt_b, (space_idx, 6), &inp, sig, now).expect("B");
                if inject_synthetic_leak && idx + 1 == ops.len() {
                    out_b.pulse.locality_sig ^= 1;
                }
                if out_a.pulse != out_b.pulse {
                    return fail(FailureKind::NonInterference, format!("op #{idx}: pulse"));
                }
            }
            PairedWorldOp::ConfinedBurst(steps, sig, conflict_q7, extra_clock_sec) => {
                let inp = make_confined_secret_input(sig, conflict_q7);
                let mut csec = pub_sec.saturating_add(extra_clock_sec);
                for _ in 0..steps {
                    let _ =
                        dstep(&mut rt_b, (4, 4), &inp, sig, WallClockSec::new(csec)).expect("B");
                    csec = csec.saturating_add(1);
                }
                let mut req = OverlaySpawnRequest::for_local_space(SpaceId(4), sig);
                req.min_strain_threshold = 0;
                req.initial_energy_q7 = 8;
                if let Ok(ov) = rt_b.spawn_ephemeral_overlay(req) {
                    let _ = rt_b.step_ephemeral_overlay(ov, &inp, &tel);
                    let _ = rt_b.tick_ephemeral_overlay_decay();
                    let _ = rt_b.delete_ephemeral_overlay_state(ov);
                }
            }
        }
        let (a, b) = (capture_public_digest(&rt_a), capture_public_digest(&rt_b));
        if a.forbidden_exposed || b.forbidden_exposed || a != b {
            return fail(
                FailureKind::NonInterference,
                format!("op #{idx}: PublicOnly exposure or divergence"),
            );
        }
    }
    None
}

#[test]
fn dst_non_interference_check() {
    run_dst_seeds("dst_non_interference_check", gen_paired_run_ops, |ops| {
        run_non_interference_check(ops, false)
    });
}

#[test]
fn dst_non_interference_positive_control() {
    let ops = vec![
        PairedWorldOp::ConfinedBurst(2, SECRET_CANARY_SIG, 96, 45),
        PairedWorldOp::PublicStep(1, 0x1122_3344, false, 0, 10),
    ];
    assert_eq!(
        run_non_interference_check(&ops, true).map(|r| r.kind),
        Some(FailureKind::NonInterference)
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
    (0..len)
        .map(|_| ParityOp {
            space_idx: rng.next_u32() % 5,
            sig: 0x2000_0001 ^ (rng.next_u32() & 0x0FFF_FFFF),
            exterior: rng.chance(1, 3),
            conflict_q7: if rng.chance(1, 3) {
                (rng.next_u32() % 96) as u8
            } else {
                0
            },
            dt_sec: if rng.chance(1, 10) {
                -i64::from(rng.next_u32() % 90 + 1)
            } else {
                i64::from(rng.next_u32() % 300)
            },
            flush_after: rng.chance(1, 8),
        })
        .collect()
}

fn run_parity_verifier(ops: &[ParityOp]) -> (Option<FailureReport>, usize) {
    let bp = build_mixed_blueprint();
    let origin = WallClockSec::new(1_760_000_000);
    let mut rt_p = mem_rt(
        &bp,
        FaultyMemStore::default(),
        2,
        DecayUnitSec::new(60),
        origin,
    );
    let mut rt_u = eph_rt(&bp, 16, DecayUnitSec::new(60), origin);

    let (mut clock_sec, mut evictions) = (origin.raw(), 0usize);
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
        let out_p = dstep(&mut rt_p, (op.space_idx, 6), &inp, op.sig, now).expect("paged");
        let out_u = dstep(&mut rt_u, (op.space_idx, 6), &inp, op.sig, now).expect("unpaged");
        evictions += out_p.evictions;

        let p_key = (
            out_p.pulse,
            out_p.tension,
            out_p.absence_ticks,
            out_p.trace_deposited,
        );
        let u_key = (
            out_u.pulse,
            out_u.tension,
            out_u.absence_ticks,
            out_u.trace_deposited,
        );
        if p_key != u_key {
            return (
                fail(FailureKind::ParityMismatch, format!("op #{idx}: outcome")),
                evictions,
            );
        }
        let vp = rt_p.whole_view(TelemetryScope::LocalInclusive);
        let vu = rt_u.whole_view(TelemetryScope::LocalInclusive);
        let tel_eq = vp.effective_macro_epoch() == vu.effective_macro_epoch()
            && vp.live_telemetry() == vu.live_telemetry()
            && vp.prior_telemetry() == vu.prior_telemetry();
        let spaces_eq = (0..5u32).all(|sid| {
            let id = SpaceId(sid);
            vp.space_epoch_header(id) == vu.space_epoch_header(id)
                && vp.space_pulse(id) == vu.space_pulse(id)
        });
        if !tel_eq || !spaces_eq {
            return (
                fail(FailureKind::ParityMismatch, format!("op #{idx}: view")),
                evictions,
            );
        }
        if op.flush_after {
            let _ = rt_p.flush_all().expect("flush paged");
        }
    }
    (None, evictions)
}

#[test]
fn dst_parity_verifier() {
    let mut cumulative_evictions = 0usize;
    run_dst_seeds("dst_parity_verifier", gen_parity_ops, |ops| {
        let (f, evictions) = run_parity_verifier(ops);
        cumulative_evictions += evictions;
        f
    });
    assert!(cumulative_evictions > 0);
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
    worldlines: Vec<Option<SpaceEpochHeader>>,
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
        pulses: map5(|id| loc.space_pulse(id).copied()),
        step_counts: map5(|id| loc.space_step_count(id)),
        dirty_flags: map5(|id| loc.space_is_dirty(id)),
        worldlines: map5(|id| loc.space_epoch_header(id)),
        store_entries: store.snapshot_entries(),
    }
}

fn gen_rollback_ops(seed: u64, len: usize) -> Vec<RollbackOp> {
    let mut rng = SplitMix64::new(seed);
    let slots = [10u32, 11, 12, 13, 99];
    (0..len)
        .map(|_| RollbackOp {
            space_idx: rng.next_u32() % 5,
            sig: 0x3000_0001 ^ (rng.next_u32() & 0x0000_FFFF),
            dt_sec: u64::from(rng.next_u32() % 180 + 1),
            fault: match rng.range_usize(10) {
                0 | 1 => FaultKind::SlotHook(slots[rng.range_usize(slots.len())]),
                2 => FaultKind::StoreSave,
                3 => FaultKind::StoreLoad,
                _ => FaultKind::None,
            },
        })
        .collect()
}

fn run_rollback_invariant_check(ops: &[RollbackOp]) -> (Option<FailureReport>, usize) {
    let bp = build_mixed_blueprint();
    let origin = WallClockSec::new(1_760_000_000);
    let tel = StaticTelemetrySource::new([2_500, 2_500]);
    let store = FaultyMemStore::default();
    let mut rt = mem_rt(&bp, store.clone(), 2, DecayUnitSec::new(60), origin);

    let (mut clock_sec, mut rolled_back_faults) = (origin.raw(), 0usize);
    for (idx, op) in ops.iter().enumerate() {
        let before = capture_full_digest(&rt, &store);
        store.arm(false, false, false, None);
        let mut hook = SelectiveSlotHook { fail_slot: None };
        match op.fault {
            FaultKind::None => {}
            FaultKind::SlotHook(slot) => hook.fail_slot = Some(ExecutorSlotId(slot)),
            FaultKind::StoreSave => store.arm(true, false, false, None),
            FaultKind::StoreLoad => store.arm(false, true, false, None),
        }
        let next_sec = clock_sec.saturating_add(op.dt_sec);
        let inp = if op.space_idx == 4 {
            make_confined_secret_input(op.sig, 64)
        } else {
            make_public_input(op.sig, true, 32)
        };
        let res = step_rt(
            &mut rt,
            (op.space_idx, 6),
            &inp,
            op.sig,
            &tel,
            WallClockSec::new(next_sec),
            Some(&mut hook),
        );
        store.arm(false, false, false, None);

        match res {
            Ok(_) => clock_sec = next_sec,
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
                let storage_ok = match op.fault {
                    FaultKind::StoreSave | FaultKind::StoreLoad | FaultKind::None => {
                        after.resident_count == before.resident_count
                            && after.resident_slots == before.resident_slots
                            && after.dirty_flags == before.dirty_flags
                            && after.store_entries == before.store_entries
                    }
                    FaultKind::SlotHook(_) => (0..5usize).all(|sid| {
                        !(before.dirty_flags[sid] == Some(true)
                            && after.dirty_flags[sid] != Some(true)
                            && rt
                                .graph()
                                .locator(SpaceId(sid as u32))
                                .and_then(|l| l.state_rel.as_deref())
                                .is_none_or(|r| !after.store_entries.contains_key(r)))
                    }),
                };
                if !logical_equal || !storage_ok {
                    return (
                        fail(
                            FailureKind::RollbackPolluted,
                            format!(
                                "op #{idx} ({:?}) polluted ({logical_equal}/{storage_ok})",
                                op.fault
                            ),
                        ),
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
    run_dst_seeds("dst_rollback_invariant_check", gen_rollback_ops, |ops| {
        let (f, faults) = run_rollback_invariant_check(ops);
        total_faults += faults;
        f
    });
    assert!(total_faults > 0);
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
    (0..len)
        .map(|_| TaintOp {
            space_idx: rng.next_u32() % 5,
            inject_secret: rng.chance(1, 2),
            inject_untrusted: rng.chance(1, 2),
            request_egress: rng.chance(1, 2),
            dt_sec: u64::from(rng.next_u32() % 30 + 1),
        })
        .collect()
}

fn run_taint_confinement_check(ops: &[TaintOp]) -> Option<FailureReport> {
    let bp = build_mixed_blueprint();
    let origin = WallClockSec::new(1_760_000_000);
    let mut rt = eph_rt(&bp, 16, DecayUnitSec::new(60), origin);

    let mut clock_sec = origin.raw();
    for (idx, op) in ops.iter().enumerate() {
        clock_sec = clock_sec.saturating_add(op.dt_sec);
        let inp = if op.space_idx == 4 {
            let mut c = make_confined_secret_input(SECRET_CANARY_SIG, 80);
            if op.inject_untrusted {
                c.observations[1].policy_tag |= POLICY_TAG_UNTRUSTED_IN;
            }
            if op.request_egress {
                c.scope.write_mask |= 1u16 << 1;
                c.observations[1].policy_tag |= POLICY_TAG_EGRESS_SINK;
            }
            c
        } else {
            let mut b = make_public_input(0x4444_1111, true, 64);
            if op.inject_secret {
                b.observations[1].policy_tag |= POLICY_TAG_SECRET;
                b.observations[1].restrict_mask |= RESTRICT_NO_EGRESS;
                b.observations[1].locality_sig = SECRET_CANARY_SIG;
            }
            if op.inject_untrusted {
                b.observations[1].policy_tag |= POLICY_TAG_UNTRUSTED_IN;
            }
            if op.request_egress {
                b.scope.write_mask |= 1u16 << 3;
                b.scope.read_mask |= 1u16 << 3;
                b.observations[3].lacuna_code = LACUNA_CODE_INTERIOR;
                b.observations[3].confidence_q7 = 100;
                b.observations[3].policy_tag |= POLICY_TAG_EGRESS_SINK;
            }
            b
        };

        let pre_pub = capture_public_digest(&rt);
        let res = dstep(
            &mut rt,
            (op.space_idx, 4),
            &inp,
            SECRET_CANARY_SIG,
            WallClockSec::new(clock_sec),
        );

        if op.space_idx != 4 && op.inject_secret {
            let exp = RuntimeError::ConfidentialInputInPortableSpace(SpaceId(op.space_idx));
            if res.as_ref().err() != Some(&exp) || capture_public_digest(&rt) != pre_pub {
                return fail(
                    FailureKind::TaintLeak,
                    format!("op #{idx}: portable secret"),
                );
            }
            continue;
        }
        let out = res.expect("taint step");
        let bad_clear = op.space_idx == 4
            && op.inject_untrusted
            && op.request_egress
            && (out.decision.action_clearance().is_some()
                || out.decision.commit_clearance().is_some());
        if bad_clear {
            return fail(
                FailureKind::TaintLeak,
                format!("op #{idx}: triad clearance"),
            );
        }

        let pv = rt.public_whole_view();
        let c4 = SpaceId(4);
        let leaked = pv.is_space_visible(c4)
            || pv.space_name(c4).is_some()
            || pv.space_pulse(c4).is_some()
            || pv.space_epoch_header(c4).is_some()
            || pv.space_step_count(c4).is_some()
            || pv
                .render_live_mermaid(MapFilter::All)
                .contains(SECRET_CANARY_NAME)
            || pv
                .render_static_mermaid(MapFilter::All)
                .contains(SECRET_CANARY_NAME)
            || pv
                .live_telemetry()
                .top_tensions
                .iter()
                .any(|e| e.locality_sig == SECRET_CANARY_SIG);
        if leaked {
            return fail(
                FailureKind::TaintLeak,
                format!("op #{idx}: confined leaked"),
            );
        }
    }
    None
}

#[test]
fn dst_taint_confinement_check() {
    run_dst_seeds(
        "dst_taint_confinement_check",
        gen_taint_ops,
        run_taint_confinement_check,
    );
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
    fn new(id: u32, space: u32, axis_mask: u8, focused: bool, slots: (usize, usize)) -> Self {
        Self {
            id: ClientId(id),
            space: SpaceId(space),
            axis_mask,
            focused,
            floor_slots: slots.0,
            elastic_slots: slots.1,
            max_elastic_slots: slots.1,
            tier: OffloadTier::Tier0,
            sleeping: false,
        }
    }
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
    fn reclaim_one(&mut self, axis: AxisId, _: BrokerRecencyView<'_>) -> ReclaimResult {
        if (self.axis_mask & axis.bit()) == 0 || self.sleeping || self.elastic_slots == 0 {
            return ReclaimResult::AlreadyAtFloor;
        }
        self.elastic_slots -= 1;
        if self.tier == OffloadTier::Tier0 {
            self.tier = OffloadTier::Tier1;
        }
        ReclaimResult::Freed
    }
    fn suspend_client(&mut self) -> bool {
        if self.focused || self.sleeping {
            return false;
        }
        (self.elastic_slots, self.sleeping, self.tier) = (0, true, OffloadTier::Tier2);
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
    (0..len)
        .map(|_| {
            let count = (rng.next_u32() % 5 + 1) as usize;
            let readings = (0..count)
                .map(|_| {
                    let axis = (rng.next_u32() % 4) as u8;
                    let headroom = match rng.range_usize(4) {
                        0 => (rng.next_u32() % 24) as u8,
                        1 => (rng.next_u32() % 40 + 25) as u8,
                        _ => (rng.next_u32() % 56 + 72) as u8,
                    };
                    (axis, headroom.min(Q7_UNIT), rng.chance(1, 12))
                })
                .collect();
            BrokerTickOp {
                readings,
                advance_space: rng.chance(1, 3).then(|| rng.next_u32() % 3),
            }
        })
        .collect()
}

fn brute_force_tightest_for_mask(snap: &AxisTelemetrySnapshot, mask: u8) -> Option<AxisId> {
    let mut best: Option<(bool, bool, u8, usize)> = None;
    for (idx, &e) in snap.axes.iter().enumerate().take(MAX_BROKER_AXES) {
        if ((mask >> idx) & 1) == 0 || !e.observed {
            continue;
        }
        let cand = (e.ceiling_or_fault, e.under_pressure, e.headroom_q7, idx);
        let better = match best {
            None => true,
            Some(cur) => (cand.0, cand.1, !cand.2, !cand.3) > (cur.0, cur.1, !cur.2, !cur.3),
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
    let mut rt = eph_rt(&bp, 16, DecayUnitSec::DISABLED, origin)
        .with_broker_policy(BrokerPolicy {
            pressure_enter_headroom_q7: 32,
            pressure_exit_headroom_q7: 64,
            evict_hold: HoldTicks::new(2),
            suspend_hold: HoldTicks::new(4),
            restore_hold: HoldTicks::new(2),
        })
        .expect("valid policy");

    let mut domains = [
        SimBrokerClient::new(1, 0, 0b0001, true, (2, 2)),
        SimBrokerClient::new(2, 1, 0b0010, false, (1, 2)),
        SimBrokerClient::new(3, 2, 0b0011, false, (1, 2)),
    ];

    for (tick, op) in ops.iter().enumerate() {
        if let Some(sid) = op.advance_space {
            let sig = 0x5555_0000 | sid;
            let now = origin.saturating_add_sec(tick as u64);
            let _ = dstep(
                &mut rt,
                (sid, 2),
                &make_public_input(sig, false, 0),
                sig,
                now,
            )
            .expect("advance");
        }
        let readings: Vec<AxisReading> = op
            .readings
            .iter()
            .map(|&(a, h, f)| AxisReading::new(AxisId::new(a).unwrap(), h, f))
            .collect();
        let dec = rt.arbitrate_resources(&readings, &mut domains);

        if domains[0].sleeping || domains[0].total_slots() < domains[0].floor_slots {
            return fail(FailureKind::BrokerViolation, format!("tick #{tick}: floor"));
        }

        let (mut restored, mut pressured) = (Vec::new(), Vec::new());
        for action in &dec.actions {
            let (axis, cid, reason) = (action.axis(), action.client_id(), action.reason());
            let dom = domains.iter().find(|d| d.id == cid).unwrap();
            if reason.axis != axis {
                return fail(
                    FailureKind::BrokerViolation,
                    format!("tick #{tick}: reason"),
                );
            }
            match *action {
                BrokerAction::EvictedElasticSlot { .. } | BrokerAction::SuspendClient { .. } => {
                    if (dom.axis_mask & axis.bit()) == 0 {
                        return fail(FailureKind::BrokerViolation, format!("tick #{tick}: axis"));
                    }
                    pressured.push(cid);
                }
                BrokerAction::RestoredOneSlot { .. } => {
                    if reason.nominal_hold.raw() == 0
                        || (dom.axis_mask & axis.bit()) == 0
                        || restored.contains(&cid)
                    {
                        return fail(
                            FailureKind::BrokerViolation,
                            format!("tick #{tick}: restore"),
                        );
                    }
                    restored.push(cid);
                }
                BrokerAction::FocusedFloorProtected { .. } => {}
            }
        }
        if restored.iter().any(|rid| pressured.contains(rid)) {
            return fail(
                FailureKind::BrokerViolation,
                format!("tick #{tick}: thrash"),
            );
        }

        let view = rt.public_whole_view();
        let snap = view.axis_telemetry();
        for mask in [0u8, 0b0001, 0b0010, 0b0011, 0b0101, 0b1111, u8::MAX] {
            if view.tightest_axis_for_mask(mask) != brute_force_tightest_for_mask(snap, mask) {
                return fail(
                    FailureKind::BrokerViolation,
                    format!("tick #{tick}: tightest(0x{mask:02X})"),
                );
            }
        }
    }
    None
}

#[test]
fn dst_broker_protection_check() {
    run_dst_seeds(
        "dst_broker_protection_check",
        gen_broker_ops,
        run_broker_protection_check,
    );
}

// ---------------------------------------------------------------------------
// 6. Shrinker Positive-Control Test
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
            if (stage == 0 && v == 1) || (stage == 1 && v == 2) {
                stage += 1;
            } else if stage == 2 && v == 3 {
                return fail(
                    FailureKind::SyntheticTrigger,
                    "ordered 1 -> 2 -> 3".to_string(),
                );
            }
        }
        None
    };
    assert!(check(&ops).is_some());
    assert_eq!(
        ddmin_shrink(&ops, FailureKind::SyntheticTrigger, check),
        vec![1, 2, 3]
    );
}

// ---------------------------------------------------------------------------
// 7. CrossBoundaryLink + Timeless + ParentTurns + Faulted Telemetry DST Check
// ---------------------------------------------------------------------------

fn build_timeless_cross_link_blueprint() -> GraphBlueprint {
    let (hub, portable) = (make_hub_topo(), make_portable_egress_view_topo());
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

    let mut leaf_tl = portable;
    leaf_tl.port_count = 5;
    leaf_tl.ports[4] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TIMELESS);
    leaf_tl.recompute_masks();
    leaf_tl.lanes[0] = LaneSpec::new(0b1_1111, 0b0_0001, 64, LANE_FLAG_BYPASS_OK);

    let mut fast_leaf = dst_space("fast_leaf", Some((1, 1)), leaf_tl, 0x3030_4040, 3, Some(3));
    fast_leaf.absence_mode = Some(AbsenceClockMode::ParentTurns(2));
    let mut tl_rules = dst_space(
        "timeless_rules",
        Some((0, 5)),
        timeless_topo,
        0x4040_5050,
        4,
        Some(4),
    );
    tl_rules.role_flags = PORT_ROLE_TIMELESS;
    tl_rules.temporal_kind = TemporalKind::Timeless;
    tl_rules.absence_mode = None;

    GraphBlueprint {
        spaces: vec![
            dst_space("root_hub", None, hub, 0x1010_2020, 1, Some(1)),
            dst_space(
                "branch_mid",
                Some((0, 4)),
                portable,
                0x2020_3030,
                2,
                Some(2),
            ),
            fast_leaf,
            tl_rules,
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
        let mut rt_p = mem_rt(
            &bp,
            FaultyMemStore::default(),
            2,
            DecayUnitSec::new(60),
            origin,
        );
        let mut rt_u = eph_rt(&bp, 8, DecayUnitSec::new(60), origin);

        let mut now = origin;
        for step in 0..32u64 {
            now = now.saturating_add_sec(15);
            let focus = rng.next_u32() % 3;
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
            let out_p = step_rt(&mut rt_p, (focus, 6), &inp, sig, tel, now, None).expect("paged");
            let out_u = step_rt(&mut rt_u, (focus, 6), &inp, sig, tel, now, None).expect("unpaged");
            let key = |o: &liminika_runtime::StepOutcome| {
                (o.pulse, o.absence_ticks, o.timeless_links_consulted)
            };
            assert_eq!(key(&out_p), key(&out_u), "seed={seed} step={step}: parity");
            assert_eq!(
                rt_p.whole_view(TelemetryScope::LocalInclusive)
                    .space_epoch_header(SpaceId(3))
                    .unwrap()
                    .local_epoch,
                LogicalEpoch::ZERO
            );
            assert_eq!(mmd_axes(&rt_p), mmd_axes(&rt_u));
        }
    }
}

// ---------------------------------------------------------------------------
// 8. 22-Category Hit-Count Guard, LRU Metamorphic Invariance & Cold-Restart NI
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
#[repr(usize)]
enum HitCat {
    NominalReturn = 0,
    DynamicStep,
    Eviction,
    RollbackPreserved,
    CorruptLoadReject,
    PartialSaveReject,
    Tier2Sleep,
    Tier2Restore,
    MultiAxisWallFault,
    CrossSpaceObserves,
    LruMetamorphicSteps,
    ColdRestartNonInterference,
    ConfidentialPortableReject,
    ConfinedUnfoldBlocked,
    PublicPartitionNiEviction,
    OverlayLifecycle,
    SpaceBindingCrcMismatch,
    ConfidentialDowngradeDenied,
    RuntimeIdCrossIsolation,
    BroadcastLockoutAndNi,
    PublicIngressRingNi,
    MultiParentDagProvenanceWindowRecall,
}

#[derive(Debug, Default)]
struct DstHitCounts([usize; 22]);

impl DstHitCounts {
    fn hit(&mut self, cat: HitCat, n: usize) {
        self.0[cat as usize] += n;
    }

    fn assert_all_hit(&self) -> Result<(), String> {
        for (idx, &count) in self.0.iter().enumerate() {
            if count == 0 {
                return Err(format!(
                    "DST Hit-Count Guard failed: cat #{idx} hit 0 times"
                ));
            }
        }
        Ok(())
    }
}

#[test]
fn dst_fault_injection_lru_metamorphic_cold_restart_and_hit_count_guard() {
    let mut hits = DstHitCounts::default();
    let origin = WallClockSec::new(1_780_000_000);
    let t = |s: u64| origin.saturating_add_sec(s);
    let telemetry = StaticTelemetrySource::new([2_500, 2_500]);

    // A. LRU capacity metamorphic invariance across `lru_cap ∈ {1, 2, 4, 16}`.
    let bp = build_mixed_blueprint();
    let caps = [1usize, 2, 4, 16];
    let stores: Vec<FaultyMemStore> = (0..caps.len()).map(|_| FaultyMemStore::default()).collect();
    let mut rts: Vec<Runtime> = caps
        .iter()
        .enumerate()
        .map(|(i, &cap)| mem_rt(&bp, stores[i].clone(), cap, DecayUnitSec::new(60), origin))
        .collect();

    let mut rng = SplitMix64::new(0x0D57_1204_CAFE_0001);
    let mut now = origin;
    for step in 0..40u64 {
        now = now.saturating_add_sec(20);
        let focus = rng.next_u32() % 4;
        let sig = 0x2200_0001 ^ (rng.next_u32() & 0x00FF_FFFF);
        let exterior = (step % 3) != 0;
        let inp = make_public_input(sig, exterior, if exterior { 36 } else { 0 });

        let mut base = None;
        for rt in &mut rts {
            let out = dstep(rt, (focus, 6), &inp, sig, now).expect("lru step");
            if let Some(b) = base {
                assert_eq!((out.pulse, out.absence_ticks), b, "step={step}: LRU diff");
            } else {
                base = Some((out.pulse, out.absence_ticks));
                let cat = if (out.pulse.pulse_flags & PULSE_FLAG_NOMINAL_RETURN) != 0 {
                    HitCat::NominalReturn
                } else {
                    HitCat::DynamicStep
                };
                hits.hit(cat, 1);
            }
        }
        let mmd0 = mmd_axes(&rts[0]);
        for rt in &rts[1..] {
            assert_eq!(mmd_axes(rt), mmd0);
        }
        hits.hit(HitCat::LruMetamorphicSteps, 1);
    }
    hits.hit(HitCat::Eviction, stores[0].lock_inner().saves);

    // B. Corrupt persisted load (`VerificationFailed`) + partial save fault rollback.
    let assert_verif = |res: Result<liminika_runtime::StepOutcome, RuntimeError>,
                        want: Option<StateVerificationFailure>| {
        match res.unwrap_err() {
            RuntimeError::Pager(PagerError::StateStore(StateStoreError::VerificationFailed(g))) => {
                if let Some(exp) = want {
                    assert_eq!(g, exp);
                }
            }
            other => panic!("expected VerificationFailed({want:?}), got {other:?}"),
        }
    };
    let fstore = FaultyMemStore::default();
    let mut frt = mem_rt(&bp, fstore.clone(), 1, DecayUnitSec::new(60), origin);
    for sid in [0u32, 1] {
        let _ = dstep_pub(&mut frt, sid, 0x3300_0000 | sid, 24, t(60)).unwrap();
    }
    let pre = (
        frt.public_whole_view().effective_macro_epoch(),
        mmd_axes(&frt),
    );
    fstore.arm(false, false, true, None);
    assert_verif(dstep_pub(&mut frt, 0, 0x4400_0001, 40, t(120)), None);
    assert_eq!(
        (
            frt.public_whole_view().effective_macro_epoch(),
            mmd_axes(&frt)
        ),
        pre
    );
    hits.hit(HitCat::CorruptLoadReject, 1);
    hits.hit(HitCat::RollbackPreserved, 1);

    fstore.arm(false, false, false, None);
    let _ = dstep_pub(&mut frt, 2, 0x4400_0002, 20, t(180)).unwrap();
    fstore.arm(false, false, false, Some(0));
    assert!(matches!(
        frt.flush_all().unwrap_err(),
        RuntimeError::Pager(PagerError::StateStore(StateStoreError::Io(_)))
    ));
    hits.hit(HitCat::PartialSaveReject, 1);

    // C. Multi-axis simultaneous `ceiling_or_fault` pressure oscillation & Tier-2 sleep/restore.
    let mut brt = eph_rt(&bp, 8, DecayUnitSec::DISABLED, origin)
        .with_broker_policy(BrokerPolicy {
            pressure_enter_headroom_q7: 32,
            pressure_exit_headroom_q7: 64,
            evict_hold: HoldTicks::new(1),
            suspend_hold: HoldTicks::new(2),
            restore_hold: HoldTicks::new(2),
        })
        .expect("valid broker policy");
    let mut domains = [
        SimBrokerClient::new(1, 0, 0b0011, true, (2, 2)),
        SimBrokerClient::new(2, 1, 0b0011, false, (1, 1)),
    ];
    let (a0, a1) = (AxisId::new(0).unwrap(), AxisId::new(1).unwrap());
    for tick in 0..12usize {
        let (h0, h1, f) = if tick < 6 {
            hits.hit(HitCat::MultiAxisWallFault, 1);
            (8, 12, true)
        } else {
            (120, 120, false)
        };
        let readings = [AxisReading::new(a0, h0, f), AxisReading::new(a1, h1, f)];
        let dec = brt.arbitrate_resources(&readings, &mut domains);
        assert!(!domains[0].sleeping && domains[0].total_slots() >= domains[0].floor_slots);
        for act in dec.actions {
            match act {
                BrokerAction::SuspendClient { .. } => hits.hit(HitCat::Tier2Sleep, 1),
                BrokerAction::RestoredOneSlot { .. } => hits.hit(HitCat::Tier2Restore, 1),
                _ => {}
            }
        }
    }

    // D. Cross-space `observes` chain + full cold restart `PublicOnly` 0-bit non-interference.
    let mut xlink_bp = build_timeless_cross_link_blueprint();
    let confined_idx = xlink_bp.spaces.len() as u32;
    let mut c_sp = dst_space(
        SECRET_CANARY_NAME,
        None,
        make_confined_secret_topo(),
        SECRET_CANARY_SIG,
        9,
        Some(99),
    );
    c_sp.is_local_only = true;
    xlink_bp.spaces.push(c_sp);

    let (store_a, store_b) = (FaultyMemStore::default(), FaultyMemStore::default());
    let mut rt_a = mem_rt(&xlink_bp, store_a.clone(), 2, DecayUnitSec::new(60), origin);
    let mut rt_b = mem_rt(&xlink_bp, store_b.clone(), 2, DecayUnitSec::new(60), origin);
    let leaf_in = make_public_input(0x6600_0001, true, 30);
    for rt in [&mut rt_a, &mut rt_b] {
        let out = dstep(rt, (2, 6), &leaf_in, 0x6600_0001, t(60)).unwrap();
        hits.hit(HitCat::CrossSpaceObserves, out.timeless_links_consulted);
    }
    for k in 0..4u64 {
        let sig = SECRET_CANARY_SIG ^ (k as u32);
        let _ = dstep_pub(&mut rt_b, confined_idx, sig, 60, t(60 + k)).unwrap();
    }
    rt_a.flush_all().unwrap();
    rt_b.flush_all().unwrap();

    let mut cold_a = mem_rt(&xlink_bp, store_a, 2, DecayUnitSec::new(60), t(180));
    let mut cold_b = mem_rt(&xlink_bp, store_b, 2, DecayUnitSec::new(60), t(180));
    let out_a = dstep(&mut cold_a, (2, 6), &leaf_in, 0x6600_0001, t(240)).unwrap();
    let out_b = dstep(&mut cold_b, (2, 6), &leaf_in, 0x6600_0001, t(240)).unwrap();
    assert_eq!(out_a.pulse, out_b.pulse);
    assert_eq!(
        cold_a.public_whole_view().effective_macro_epoch(),
        cold_b.public_whole_view().effective_macro_epoch()
    );
    assert_eq!(mmd_axes(&cold_a), mmd_axes(&cold_b));
    hits.hit(HitCat::ColdRestartNonInterference, 1);

    // E1..E6: Security-Transition Hit-Count Guards.
    {
        let mut sec_in = make_public_input(0x7700_0001, true, 32);
        sec_in.observations[1].policy_tag |= POLICY_TAG_SECRET;
        sec_in.observations[1].restrict_mask |= RESTRICT_NO_EGRESS;
        let pre_pub = capture_public_digest(&cold_a);
        assert_eq!(
            dstep(&mut cold_a, (0, 6), &sec_in, 0x7700_0001, t(250)).unwrap_err(),
            RuntimeError::ConfidentialInputInPortableSpace(SpaceId(0))
        );
        assert_eq!(capture_public_digest(&cold_a), pre_pub);
        hits.hit(HitCat::ConfidentialPortableReject, 1);

        let mut pub_parent_topo = make_hub_topo();
        pub_parent_topo.ports[3] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
        pub_parent_topo.recompute_masks();
        let mut p_par = dst_space("pub_parent", None, pub_parent_topo, 0x8800_0001, 1, None);
        (p_par.page_locator.state_rel, p_par.absence_mode) = (None, None);
        let mut c_child = dst_space(
            "confined_child",
            Some((0, 4)),
            make_confined_secret_topo(),
            0x8800_0001,
            2,
            None,
        );
        (
            c_child.is_local_only,
            c_child.page_locator.state_rel,
            c_child.absence_mode,
        ) = (true, None, None);
        let u_bp = GraphBlueprint {
            spaces: vec![p_par, c_child],
            cross_links: Vec::new(),
        };
        let mut unfold_rt = eph_rt(&u_bp, 4, DecayUnitSec::DISABLED, origin);
        let unf = dstep(
            &mut unfold_rt,
            (0, 6),
            &make_public_input(0x8800_0001, false, 0),
            0x8800_0001,
            origin,
        )
        .unwrap();
        assert!(unf.unfolded_children.is_empty());
        assert_eq!(
            unfold_rt
                .whole_view(TelemetryScope::LocalInclusive)
                .space_epoch_header(SpaceId(1))
                .unwrap()
                .local_epoch,
            LogicalEpoch::ZERO
        );
        hits.hit(HitCat::ConfinedUnfoldBlocked, 1);

        let pt = make_portable_egress_view_topo();
        let mk_p = |name: &str, sig: u32, tag: u16, slot: u32, local: bool| {
            let mut s = dst_space(name, None, pt, sig, tag, Some(slot));
            (s.is_local_only, s.absence_mode) = (local, None);
            s
        };
        let part_bp = GraphBlueprint {
            spaces: vec![
                mk_p("pub_a", 0x9100_0001, 1, 1, false),
                mk_p("pub_b", 0x9100_0002, 2, 2, false),
                mk_p("conf_a", 0x9200_0001, 3, 3, true),
                mk_p("conf_b", 0x9200_0002, 4, 4, true),
            ],
            cross_links: Vec::new(),
        };
        let pstore = FaultyMemStore::default();
        let mut prt = mem_rt(&part_bp, pstore.clone(), 1, DecayUnitSec::DISABLED, origin);
        let _ = dstep_pub(&mut prt, 0, 0x9100_0001, 16, origin).unwrap();
        let mut conf_evictions = 0usize;
        for (k, cid) in [2u32, 3, 2].into_iter().enumerate() {
            let sig = 0x9200_0001 + k as u32;
            conf_evictions += dstep_pub(&mut prt, cid, sig, 20, t(10 + k as u64))
                .unwrap()
                .evictions;
        }
        assert!(conf_evictions > 0 && prt.public_whole_view().public_resident_space_count() == 1);
        assert_eq!(
            dstep_pub(&mut prt, 0, 0x9100_0001, 16, t(20))
                .unwrap()
                .evictions,
            0
        );
        hits.hit(HitCat::PublicPartitionNiEviction, conf_evictions);

        let ov_req = OverlaySpawnRequest::for_local_space(SpaceId(2), 0x9300_0001);
        let ov = prt.spawn_ephemeral_overlay(ov_req).unwrap();
        let ov_in = make_public_input(0x9300_0001, true, 24);
        let _ = prt.step_ephemeral_overlay(ov, &ov_in, &telemetry).unwrap();
        prt.delete_ephemeral_overlay_state(ov).unwrap();
        assert_eq!(
            prt.whole_view(TelemetryScope::LocalInclusive)
                .has_overlay_residue(),
            Some(false)
        );
        hits.hit(HitCat::OverlayLifecycle, 1);

        prt.flush_all().unwrap();
        let pub_a = pstore.lock_inner().entries["state/pub_a.lmnkl"].clone();
        pstore
            .lock_inner()
            .entries
            .insert("state/pub_b.lmnkl".to_string(), pub_a);
        assert_verif(
            dstep_pub(&mut prt, 1, 0x9100_0002, 16, t(30)),
            Some(StateVerificationFailure::SpaceBindingMismatch),
        );
        hits.hit(HitCat::SpaceBindingCrcMismatch, 1);

        let (_, conf_a) = pstore.lock_inner().entries["state/conf_a.lmnkl"].clone();
        let n1 = prt.graph().node(SpaceId(1)).unwrap();
        let b1 = binding_bytes(SpaceBindingSpec {
            blueprint_scope: &prt.graph().locator(SpaceId(1)).unwrap().blueprint_rel,
            space_name: prt.graph().name(SpaceId(1)).unwrap(),
            domain: n1.root_domain,
            is_local_only: n1.is_local_only,
        });
        pstore
            .lock_inner()
            .entries
            .insert("state/pub_b.lmnkl".to_string(), (b1, conf_a));
        assert_verif(
            dstep_pub(&mut prt, 1, 0x9100_0002, 16, t(40)),
            Some(StateVerificationFailure::ConfidentialDowngradeDenied),
        );
        hits.hit(HitCat::ConfidentialDowngradeDenied, 1);
    }

    // F1..F4: RuntimeId isolation, BroadcastProfile lockout + 0-bit NI, PublicIngressRing NI,
    // and multi-parent diamond DAG + WindowFrame + Recall isolation.
    {
        let mut rt_x = eph_rt(&bp, 4, DecayUnitSec::DISABLED, origin);
        let mut rt_y = eph_rt(&bp, 4, DecayUnitSec::DISABLED, origin);
        let mut ov_req = OverlaySpawnRequest::for_local_space(SpaceId(4), 0xA100_0001);
        ov_req.min_strain_threshold = 0;
        let foreign_ov = rt_x.spawn_ephemeral_overlay(ov_req).unwrap();
        let ov_in = make_public_input(0xA100_0001, true, 16);
        assert_eq!(
            rt_y.step_ephemeral_overlay(foreign_ov, &ov_in, &telemetry),
            Err(OverlayError::RuntimeMismatch)
        );
        let (prof_x, _prof_y) = (rt_x.lock_broadcast_profile(), rt_y.lock_broadcast_profile());
        assert_eq!(
            prof_x.view(&rt_y).unwrap_err(),
            BroadcastError::RuntimeMismatch
        );
        hits.hit(HitCat::RuntimeIdCrossIsolation, 1);

        let mut pub_w = eph_rt(&bp, 4, DecayUnitSec::DISABLED, origin);
        let mut conf_w = eph_rt(&bp, 4, DecayUnitSec::DISABLED, origin);
        let pub_in = make_public_input(0xB100_0001, true, 24);
        let conf_in = make_confined_secret_input(0xB200_0001, 40);
        for rt in [&mut pub_w, &mut conf_w] {
            let _ = dstep(rt, (0, 6), &pub_in, 0xB100_0001, origin).unwrap();
        }
        let _ = dstep(&mut conf_w, (4, 6), &conf_in, 0xB200_0001, t(5)).unwrap();
        assert_eq!(
            dstep(&mut conf_w, (0, 6), &conf_in, 0xB200_0002, t(6)).unwrap_err(),
            RuntimeError::ConfidentialInputInPortableSpace(SpaceId(0))
        );
        assert_eq!(
            pub_w.public_ingress_ring().snapshot_entries(),
            conf_w.public_ingress_ring().snapshot_entries()
        );
        assert_eq!(
            (
                pub_w.public_ingress_ring().len(),
                conf_w.confined_ingress_snapshot().unwrap().len(),
            ),
            (1, 1)
        );
        hits.hit(HitCat::PublicIngressRingNi, 1);

        let (prof_pub, prof_conf) = (
            pub_w.lock_broadcast_profile(),
            conf_w.lock_broadcast_profile(),
        );
        assert!(conf_w.confined_ingress_snapshot().is_none());
        let (vp, vc) = (
            prof_pub.view(&pub_w).unwrap(),
            prof_conf.view(&conf_w).unwrap(),
        );
        assert_eq!(vp.effective_macro_epoch(), vc.effective_macro_epoch());
        assert_eq!(
            vp.render_live_mermaid(MapFilter::All),
            vc.render_live_mermaid(MapFilter::All)
        );
        assert_eq!(
            dstep(&mut pub_w, (4, 6), &conf_in, 0xB200_0003, t(10)).unwrap_err(),
            RuntimeError::BroadcastLockoutActive(SpaceId(4))
        );
        hits.hit(HitCat::BroadcastLockoutAndNi, 1);

        let mut dag_hub = make_hub_topo();
        dag_hub.ports[3] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
        dag_hub.recompute_masks();
        let mk_dag = |name: &str, sig: u32, tag: u16, topo: SpaceTopology, local: bool| {
            let mut s = dst_space(name, None, topo, sig, tag, None);
            s.is_local_only = local;
            s.page_locator.blueprint_rel = "dag.lmnk".to_string();
            s.page_locator.state_rel = None;
            s.absence_mode = None;
            s.root_domain = Some(RootDomain::State);
            s
        };
        let mut join = mk_dag("dag_join", 0xC100_0003, 3, dag_hub, false);
        join.parents = vec![
            ParentBinding { parent: 0, port: 4 },
            ParentBinding { parent: 1, port: 4 },
        ];
        (join.required_parent_mask, join.role_flags) = (0b01, PORT_ROLE_SUBSPACE);
        let dag_bp = GraphBlueprint {
            spaces: vec![
                mk_dag("dag_a", 0xC100_0001, 1, dag_hub, false),
                mk_dag("dag_b", 0xC100_0002, 2, dag_hub, false),
                join,
                mk_dag(
                    "dag_conf",
                    0xC100_0004,
                    4,
                    make_confined_secret_topo(),
                    true,
                ),
            ],
            cross_links: Vec::new(),
        };
        let mut dag_rt = eph_rt(&dag_bp, 4, DecayUnitSec::DISABLED, origin);
        let pub_sc = TelemetryScope::PublicOnly;
        assert!(
            dag_rt
                .focus_window_and_release(SpaceId(3), 4, pub_sc)
                .is_err()
        );
        let _ = dag_rt
            .focus_window_and_release(SpaceId(2), 4, pub_sc)
            .unwrap();
        let win = dag_rt.active_window(pub_sc);
        assert!(
            [0, 1, 2]
                .into_iter()
                .all(|i| win.iter().any(|e| e.space_id == SpaceId(i)))
                && win.iter().all(|e| e.space_id != SpaceId(3))
        );
        let _ = dstep_pub(&mut dag_rt, 2, 0xC100_0003, 16, origin).unwrap();
        let q = RecallQuery::by_locality_sig(0xC100_0004, 0, 4);
        assert!(
            dag_rt
                .recall_public_dormant(q)
                .iter()
                .all(|c| c.space_id != SpaceId(3))
        );
        hits.hit(HitCat::MultiParentDagProvenanceWindowRecall, 1);
    }

    hits.assert_all_hit().expect("DST Hit-Count Guard");
    assert!(DstHitCounts::default().assert_all_hit().is_err());
}
