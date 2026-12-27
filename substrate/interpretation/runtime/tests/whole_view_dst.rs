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

use common::{
    TestMemStore, binding_bytes, default_residual, eph_rt, interior_input, mem_rt, space_bp,
    step_rt,
};
use liminika_kernel::{
    KernelInput, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE,
    PORT_ROLE_TEMPORAL, PORT_ROLE_TIMELESS, PORT_ROLE_TOPOLOGY_VIEW, PhysicalBoundSpec, PortSpec,
    SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS, TOPOLOGY_FLAG_TIMELESS,
};
use liminika_liminal::{
    BoundaryPulse, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LogicalEpoch,
    POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET,
    POLICY_TAG_UNTRUSTED_IN, PULSE_FLAG_NOMINAL_RETURN, PolicyTag, Q7_UNIT, RESTRICT_LOCAL_ONLY,
    RESTRICT_NO_EGRESS, RESTRICT_PINNED, ScopeFrame, ScopeMasks, TagClause, TemporalKind,
};
use liminika_runtime::{
    AbsenceClockMode, AxisId, AxisReading, AxisTelemetrySnapshot, BoundaryStrain, BroadcastError,
    BrokerAction, BrokerClient, BrokerPolicy, BrokerRecencyView, ClientId,
    CrossBoundaryLinkBlueprint, DecayUnitSec, DormantSpaceState, ExecutorSlotHook, ExecutorSlotId,
    GraphBlueprint, HoldTicks, MAX_BROKER_AXES, MapFilter, MapTelemetrySnapshot, OffloadTier,
    OverlayError, OverlaySpawnRequest, PagerError, ParentBinding, RUNTIME_BOUND_AXES, RecallQuery,
    ReclaimResult, RootDomain, Runtime, RuntimeError, SlotHookError, SlotHookErrorKind,
    SpaceBindingSpec, SpaceBlueprint, SpaceEpochHeader, SpaceId, StateStoreError,
    StateVerificationFailure, StaticTelemetrySource, TelemetryScope, WallClockSec,
    WarmPoolViewStats, WindowFocusError,
};

const DEFAULT_DST_SEEDS: usize = 32;
const DEFAULT_OPS_PER_SEED: usize = 64;
const MAX_SHRINK_EVALS: usize = 256;
const SECRET_CANARY_NAME: &str = "secret_canary_confined";
const SECRET_CANARY_SIG: u32 = 0x5EC0_CA4A;

// === Inline SplitMix64 PRNG (0 external deps) & bounded ddmin shrinker ===

#[derive(Debug, Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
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
    fn chance(&mut self, num: u32, den: u32) -> bool {
        (self.next_u32() % den.max(1)) < num
    }
}

fn configured_seeds() -> Vec<u64> {
    if let Ok(s) = std::env::var("LMNK_DST_SEED")
        && let Ok(parsed) = s.trim().parse::<u64>()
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
    let (mut best, mut evals, mut chunks) = (ops.to_vec(), 0usize, 2usize);
    while best.len() >= 2 && evals < MAX_SHRINK_EVALS {
        let (mut reduced, step, mut start) = (false, best.len().div_ceil(chunks), 0usize);
        while start < best.len() && evals < MAX_SHRINK_EVALS {
            let end = (start + step).min(best.len());
            if end - start == best.len() {
                break;
            }
            let cand: Vec<Op> = best[..start].iter().chain(&best[end..]).cloned().collect();
            evals += 1;
            if check(&cand).is_some_and(|r| r.kind == target) {
                (best, chunks, reduced) = (cand, chunks.saturating_sub(1).max(2), true);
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
        let cand: Vec<Op> = best[..idx]
            .iter()
            .chain(&best[idx + 1..])
            .cloned()
            .collect();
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
                "{suite_name} failed ({:?}) on seed {seed} (shrunk {} -> {} ops): {detail}\n\
                 repro: LMNK_DST_SEED={seed} cargo test --locked -p liminika-runtime \
                 --test whole_view_dst {suite_name}\ntrace: {shrunk:#?}",
                first.kind,
                ops.len(),
                shrunk.len(),
            );
        }
    }
}

// === In-memory Persistent SpaceStateStore with injectable save/load faults ===

fn arm_store(store: &TestMemStore, save: bool, load: bool, corrupt: bool, after: Option<usize>) {
    let mut g = store.lock();
    g.fail_next_save = save;
    g.fail_next_load = load;
    g.corrupt_next_load = corrupt;
    g.fail_after_saves = after;
}

fn snapshot_store(store: &TestMemStore) -> BTreeMap<String, DormantSpaceState> {
    store
        .lock()
        .entries
        .iter()
        .map(|(k, (_, v))| (k.clone(), v.clone()))
        .collect()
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

// === Shared blueprint & input builders (strictly domain-agnostic) ===

const ANC_TMP: u8 = PORT_ROLE_ANCHOR | PORT_ROLE_TEMPORAL;
const SEC_TAG: u8 = POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
const SEC_RES: u8 = RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;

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
    dstep(rt, (f, 6), &pub_in(sig, true, conf), sig, now)
}

fn mmd_axes(rt: &Runtime) -> String {
    rt.public_whole_view()
        .render_live_mermaid_with_axes(MapFilter::All)
}

fn dst_space(
    name: &str,
    parent: Option<(usize, u8)>,
    topology: SpaceTopology,
    meta: (u32, u16, Option<u32>),
) -> SpaceBlueprint {
    let b = PhysicalBoundSpec::new(28_000, 2_048, 2, 16, 40);
    let mut s = space_bp(name, parent, topology, [b; RUNTIME_BOUND_AXES]);
    (s.locality_sig_hint, s.space_tag, s.residual) = (meta.0, meta.1, default_residual());
    s.page_locator.state_rel = Some(format!("state/{name}.lmnkl"));
    s.executor_slot = meta.2.map(ExecutorSlotId);
    s.absence_mode = Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60)));
    s
}

fn build_topo(flags: u8, ports: &[PortSpec], lane_flags: u8, with_triad: bool) -> SpaceTopology {
    let mut t = SpaceTopology::empty();
    (t.flags, t.port_count, t.lane_count) = (flags, ports.len() as u8, 1);
    t.ports[..ports.len()].copy_from_slice(ports);
    t.recompute_masks();
    t.lanes[0] = LaneSpec::new(t.valid_port_mask, 0b0001, 64, lane_flags);
    if with_triad {
        t.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    }
    t
}

fn port(tag: u8, res: u8, role: u8) -> PortSpec {
    PortSpec::new(PolicyTag::new(tag), res, role)
}

fn make_portable_egress_view_topo() -> SpaceTopology {
    let ps = [
        port(POLICY_TAG_PINNED_GUARD, RESTRICT_PINNED, ANC_TMP),
        port(0, 0, PORT_ROLE_TEMPORAL),
        port(0, 0, PORT_ROLE_TOPOLOGY_VIEW),
        port(POLICY_TAG_EGRESS_SINK, 0, PORT_ROLE_TEMPORAL),
    ];
    build_topo(TOPOLOGY_FLAG_ALLOW_BYPASS, &ps, LANE_FLAG_BYPASS_OK, true)
}

fn make_hub_topo() -> SpaceTopology {
    let mut topo = make_portable_egress_view_topo();
    topo.port_count = 7;
    for slot in topo.ports.iter_mut().take(7).skip(4) {
        *slot = port(0, 0, PORT_ROLE_SUBSPACE | PORT_ROLE_TEMPORAL);
    }
    topo.recompute_masks();
    topo.lanes[0] = LaneSpec::new(0b111_1111, 0b0001, 64, LANE_FLAG_BYPASS_OK);
    topo
}

fn make_confined_secret_topo() -> SpaceTopology {
    let ps = [
        port(
            POLICY_TAG_PINNED_GUARD | SEC_TAG,
            RESTRICT_PINNED | SEC_RES,
            ANC_TMP,
        ),
        port(SEC_TAG, SEC_RES, PORT_ROLE_TEMPORAL),
        port(0, 0, PORT_ROLE_TOPOLOGY_VIEW),
    ];
    build_topo(TOPOLOGY_FLAG_ALLOW_BYPASS, &ps, LANE_FLAG_BYPASS_OK, true)
}

fn build_mixed_blueprint() -> GraphBlueprint {
    let (hub, pt, ct) = (
        make_hub_topo(),
        make_portable_egress_view_topo(),
        make_confined_secret_topo(),
    );
    let mut confined = dst_space(
        SECRET_CANARY_NAME,
        None,
        ct,
        (SECRET_CANARY_SIG, 99, Some(99)),
    );
    confined.is_local_only = true;
    let mut spaces = vec![dst_space(
        "portable_hub",
        None,
        hub,
        (0x1122_3300, 1, Some(10)),
    )];
    for (n, p, sig, tag, slot) in [
        ("portable_leaf_a", 4, 0x2233_4401, 2, 11),
        ("portable_leaf_b", 5, 0x3344_5502, 3, 12),
        ("portable_leaf_c", 6, 0x4455_6603, 4, 13),
    ] {
        spaces.push(dst_space(n, Some((0, p)), pt, (sig, tag, Some(slot))));
    }
    spaces.push(confined);
    bp_of(spaces)
}

fn pub_in(sig: u32, exterior: bool, conflict_q7: u8) -> KernelInput {
    let mut inp = interior_input(sig);
    inp.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b0011,
        read: 0b0111,
        write: 0,
    });
    let o1 = &mut inp.observations[1];
    o1.locality_sig = sig ^ 0x00FF_00FF;
    o1.lacuna_code = [LACUNA_CODE_INTERIOR, LACUNA_CODE_EXTERIOR][usize::from(exterior)];
    (o1.confidence_q7, o1.conflict_q7) = (96, conflict_q7);
    inp
}

fn conf_in(sig: u32, conflict_q7: u8) -> KernelInput {
    let mut inp = interior_input(sig);
    inp.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b0011,
        read: 0b0111,
        write: 0,
    });
    let (o0, rest) = inp.observations.split_first_mut().unwrap();
    (o0.confidence_q7, o0.policy_tag, o0.restrict_mask) = (110, SEC_TAG, SEC_RES);
    let o1 = &mut rest[0];
    (
        o1.locality_sig,
        o1.lacuna_code,
        o1.confidence_q7,
        o1.conflict_q7,
    ) = (sig, LACUNA_CODE_EXTERIOR, 115, conflict_q7);
    (o1.policy_tag, o1.restrict_mask) = (SEC_TAG, SEC_RES);
    inp
}

// === 1. NonInterferenceCheck (Paired-World PublicOnly Invariance + Leak Canary) ===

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
    let mut r = SplitMix64::new(seed);
    (0..len)
        .map(|_| {
            if r.chance(2, 5) {
                let (s, sig, c, dt) = (
                    (r.next_u32() % 3 + 1) as u8,
                    SECRET_CANARY_SIG ^ (r.next_u32() & 0xFF),
                    (r.next_u32() % 110 + 16) as u8,
                    u64::from(r.next_u32() % 180),
                );
                PairedWorldOp::ConfinedBurst(s, sig, c, dt)
            } else {
                let c = if r.chance(1, 3) {
                    (r.next_u32() % 96) as u8
                } else {
                    0
                };
                PairedWorldOp::PublicStep(
                    r.next_u32() % 4,
                    0x1000_0001 | (r.next_u32() & 0x00FF_FF00),
                    r.chance(1, 3),
                    c,
                    u64::from(r.next_u32() % 120),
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
                let inp = pub_in(sig, exterior, conflict_q7);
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
                let inp = conf_in(sig, conflict_q7);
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

// === 2. ParityVerifier (Paged lru=2 + Persistent Store vs Unpaged lru=16) ===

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
    let (bp, origin, d60) = (
        build_mixed_blueprint(),
        WallClockSec::new(1_760_000_000),
        DecayUnitSec::new(60),
    );
    let mut rt_p = mem_rt(&bp, TestMemStore::default(), 2, d60, origin);
    let mut rt_u = eph_rt(&bp, 16, d60, origin);
    let (mut clock_sec, mut evictions, loc) =
        (origin.raw(), 0usize, TelemetryScope::LocalInclusive);
    for (idx, op) in ops.iter().enumerate() {
        clock_sec = if op.dt_sec >= 0 {
            clock_sec.saturating_add(op.dt_sec as u64)
        } else {
            clock_sec.saturating_sub(op.dt_sec.unsigned_abs())
        };
        let now = WallClockSec::new(clock_sec);
        let inp = if op.space_idx == 4 {
            conf_in(op.sig, op.conflict_q7)
        } else {
            pub_in(op.sig, op.exterior, op.conflict_q7)
        };
        let out_p = dstep(&mut rt_p, (op.space_idx, 6), &inp, op.sig, now).expect("paged");
        let out_u = dstep(&mut rt_u, (op.space_idx, 6), &inp, op.sig, now).expect("unpaged");
        evictions += out_p.evictions;
        let same_out = out_p.pulse == out_u.pulse
            && out_p.tension == out_u.tension
            && out_p.absence_ticks == out_u.absence_ticks
            && out_p.trace_deposited == out_u.trace_deposited;
        if !same_out {
            return (
                fail(FailureKind::ParityMismatch, format!("op #{idx}: out")),
                evictions,
            );
        }
        let (vp, vu) = (rt_p.whole_view(loc), rt_u.whole_view(loc));
        let ok = vp.effective_macro_epoch() == vu.effective_macro_epoch()
            && vp.live_telemetry() == vu.live_telemetry()
            && vp.prior_telemetry() == vu.prior_telemetry()
            && (0..5u32).all(|sid| {
                let id = SpaceId(sid);
                vp.space_epoch_header(id) == vu.space_epoch_header(id)
                    && vp.space_pulse(id) == vu.space_pulse(id)
            });
        if !ok {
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

// === 3. RollbackInvariantCheck (SlotHook + Store Save/Load Fault Injection) ===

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
struct LogicalDigest {
    macro_epoch: LogicalEpoch,
    public_macro_epoch: LogicalEpoch,
    physical_clock_hw: WallClockSec,
    live_local: MapTelemetrySnapshot,
    prior_local: MapTelemetrySnapshot,
    live_public: MapTelemetrySnapshot,
    prior_public: MapTelemetrySnapshot,
    pulses: Vec<Option<BoundaryPulse>>,
    step_counts: Vec<Option<u32>>,
    worldlines: Vec<Option<SpaceEpochHeader>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct StorageDigest {
    resident_count: usize,
    resident_slots: Vec<ExecutorSlotId>,
    dirty_flags: Vec<Option<bool>>,
    store_entries: BTreeMap<String, DormantSpaceState>,
}

fn capture_full_digest(rt: &Runtime, store: &TestMemStore) -> (LogicalDigest, StorageDigest) {
    let (loc, pub_v) = (
        rt.whole_view(TelemetryScope::LocalInclusive),
        rt.public_whole_view(),
    );
    (
        LogicalDigest {
            macro_epoch: loc.effective_macro_epoch(),
            public_macro_epoch: pub_v.effective_macro_epoch(),
            physical_clock_hw: loc.physical_clock().expect("local clock").high_water(),
            live_local: *loc.live_telemetry(),
            prior_local: *loc.prior_telemetry(),
            live_public: *pub_v.live_telemetry(),
            prior_public: *pub_v.prior_telemetry(),
            pulses: map5(|id| loc.space_pulse(id).copied()),
            step_counts: map5(|id| loc.space_step_count(id)),
            worldlines: map5(|id| loc.space_epoch_header(id)),
        },
        StorageDigest {
            resident_count: loc.resident_space_count().unwrap_or(0),
            resident_slots: loc.resident_executor_slots().unwrap_or_default(),
            dirty_flags: map5(|id| loc.space_is_dirty(id)),
            store_entries: snapshot_store(store),
        },
    )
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
    let (bp, origin) = (build_mixed_blueprint(), WallClockSec::new(1_760_000_000));
    let (tel, store) = (
        StaticTelemetrySource::new([2_500, 2_500]),
        TestMemStore::default(),
    );
    let mut rt = mem_rt(&bp, store.clone(), 2, DecayUnitSec::new(60), origin);
    let (mut clock_sec, mut rolled_back_faults) = (origin.raw(), 0usize);
    for (idx, op) in ops.iter().enumerate() {
        let before = capture_full_digest(&rt, &store);
        arm_store(&store, false, false, false, None);
        let mut hook = SelectiveSlotHook { fail_slot: None };
        match op.fault {
            FaultKind::None => {}
            FaultKind::SlotHook(slot) => hook.fail_slot = Some(ExecutorSlotId(slot)),
            FaultKind::StoreSave => arm_store(&store, true, false, false, None),
            FaultKind::StoreLoad => arm_store(&store, false, true, false, None),
        }
        let next_sec = clock_sec.saturating_add(op.dt_sec);
        let inp = if op.space_idx == 4 {
            conf_in(op.sig, 64)
        } else {
            pub_in(op.sig, true, 32)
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
        arm_store(&store, false, false, false, None);
        match res {
            Ok(_) => clock_sec = next_sec,
            Err(_) => {
                rolled_back_faults += 1;
                let (a_log, a_st) = capture_full_digest(&rt, &store);
                let st_ok = match op.fault {
                    FaultKind::SlotHook(_) => (0..5usize).all(|sid| {
                        !(before.1.dirty_flags[sid] == Some(true)
                            && a_st.dirty_flags[sid] != Some(true)
                            && rt
                                .graph()
                                .locator(SpaceId(sid as u32))
                                .and_then(|l| l.state_rel.as_deref())
                                .is_none_or(|r| !a_st.store_entries.contains_key(r)))
                    }),
                    _ => a_st == before.1,
                };
                if a_log != before.0 || !st_ok {
                    return (
                        fail(
                            FailureKind::RollbackPolluted,
                            format!("op #{idx} ({:?}) polluted", op.fault),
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

// === 4. TaintConfinementCheck (Triad Veto + Portable Dynamic-Secret Redaction) ===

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
    let origin = WallClockSec::new(1_760_000_000);
    let mut rt = eph_rt(&build_mixed_blueprint(), 16, DecayUnitSec::new(60), origin);
    let mut clock_sec = origin.raw();
    for (idx, op) in ops.iter().enumerate() {
        clock_sec = clock_sec.saturating_add(op.dt_sec);
        let inp = if op.space_idx == 4 {
            let mut c = conf_in(SECRET_CANARY_SIG, 80);
            if op.inject_untrusted {
                c.observations[1].policy_tag |= POLICY_TAG_UNTRUSTED_IN;
            }
            if op.request_egress {
                c.scope.write_mask |= 1u16 << 1;
                c.observations[1].policy_tag |= POLICY_TAG_EGRESS_SINK;
            }
            c
        } else {
            let mut b = pub_in(0x4444_1111, true, 64);
            if op.inject_secret {
                b.observations[1].policy_tag |= POLICY_TAG_SECRET;
                b.observations[1].restrict_mask |= RESTRICT_NO_EGRESS;
                b.observations[1].locality_sig = SECRET_CANARY_SIG;
            }
            if op.inject_untrusted {
                b.observations[1].policy_tag |= POLICY_TAG_UNTRUSTED_IN;
            }
            if op.request_egress {
                (b.scope.write_mask, b.scope.read_mask) =
                    (b.scope.write_mask | 8, b.scope.read_mask | 8);
                let o3 = &mut b.observations[3];
                (o3.lacuna_code, o3.confidence_q7) = (LACUNA_CODE_INTERIOR, 100);
                o3.policy_tag |= POLICY_TAG_EGRESS_SINK;
            }
            b
        };
        let pre_pub = capture_public_digest(&rt);
        let now = WallClockSec::new(clock_sec);
        let res = dstep(&mut rt, (op.space_idx, 4), &inp, SECRET_CANARY_SIG, now);
        let tl = |m: &str| fail(FailureKind::TaintLeak, format!("op #{idx}: {m}"));
        if op.space_idx != 4 && op.inject_secret {
            let exp = RuntimeError::ConfidentialInputInPortableSpace(SpaceId(op.space_idx));
            if res.as_ref().err() != Some(&exp) || capture_public_digest(&rt) != pre_pub {
                return tl("portable secret");
            }
            continue;
        }
        let out = res.expect("taint step");
        let veto_miss = op.space_idx == 4
            && op.inject_untrusted
            && op.request_egress
            && (out.decision.action_clearance().is_some()
                || out.decision.commit_clearance().is_some());
        if veto_miss {
            return tl("triad clearance");
        }
        let (pv, c4) = (rt.public_whole_view(), SpaceId(4));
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
            return tl("confined leaked");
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

// === 5. BrokerProtectionCheck (Asymmetric Axes + Focus Floor + Tightest Parity) ===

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
    floor: usize,
    elastic: usize,
    max_elastic: usize,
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
            floor: slots.0,
            elastic: slots.1,
            max_elastic: slots.1,
            tier: OffloadTier::Tier0,
            sleeping: false,
        }
    }
    fn total_slots(&self) -> usize {
        if self.sleeping {
            0
        } else {
            self.floor + self.elastic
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
        if (self.axis_mask & axis.bit()) == 0 || self.sleeping || self.elastic == 0 {
            return ReclaimResult::AlreadyAtFloor;
        }
        self.elastic -= 1;
        if self.tier == OffloadTier::Tier0 {
            self.tier = OffloadTier::Tier1;
        }
        ReclaimResult::Freed
    }
    fn suspend_client(&mut self) -> bool {
        if self.focused || self.sleeping {
            return false;
        }
        (self.elastic, self.sleeping, self.tier) = (0, true, OffloadTier::Tier2);
        true
    }
    fn restore_one(&mut self, axis: AxisId) -> bool {
        if (self.axis_mask & axis.bit()) == 0 {
            return false;
        }
        if self.sleeping {
            self.sleeping = false;
            self.tier = if self.max_elastic == 0 {
                OffloadTier::Tier0
            } else {
                OffloadTier::Tier1
            };
            return true;
        }
        if self.elastic < self.max_elastic {
            self.elastic += 1;
            if self.elastic == self.max_elastic {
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
    snap.axes
        .iter()
        .enumerate()
        .take(MAX_BROKER_AXES)
        .filter(|&(i, e)| ((mask >> i) & 1) != 0 && e.observed)
        .max_by_key(|&(i, e)| (e.ceiling_or_fault, e.under_pressure, !e.headroom_q7, !i))
        .and_then(|(i, _)| AxisId::new(i as u8))
}

fn mk_broker_rt(bp: &GraphBlueprint, origin: WallClockSec, ev: u32, su: u32) -> Runtime {
    eph_rt(bp, 16, DecayUnitSec::DISABLED, origin)
        .with_broker_policy(BrokerPolicy {
            pressure_enter_headroom_q7: 32,
            pressure_exit_headroom_q7: 64,
            evict_hold: HoldTicks::new(ev),
            suspend_hold: HoldTicks::new(su),
            restore_hold: HoldTicks::new(2),
        })
        .expect("valid policy")
}

fn run_broker_protection_check(ops: &[BrokerTickOp]) -> Option<FailureReport> {
    let origin = WallClockSec::new(1_760_000_000);
    let mut rt = mk_broker_rt(&build_mixed_blueprint(), origin, 2, 4);
    let mut domains = [
        SimBrokerClient::new(1, 0, 0b0001, true, (2, 2)),
        SimBrokerClient::new(2, 1, 0b0010, false, (1, 2)),
        SimBrokerClient::new(3, 2, 0b0011, false, (1, 2)),
    ];
    for (tick, op) in ops.iter().enumerate() {
        let bv = |msg: &str| fail(FailureKind::BrokerViolation, format!("tick #{tick}: {msg}"));
        if let Some(sid) = op.advance_space {
            let sig = 0x5555_0000 | sid;
            let now = origin.saturating_add_sec(tick as u64);
            let _ = dstep(&mut rt, (sid, 2), &pub_in(sig, false, 0), sig, now).expect("adv");
        }
        let readings: Vec<AxisReading> = op
            .readings
            .iter()
            .map(|&(a, h, f)| AxisReading::new(AxisId::new(a).unwrap(), h, f))
            .collect();
        let dec = rt.arbitrate_resources(&readings, &mut domains);
        if domains[0].sleeping || domains[0].total_slots() < domains[0].floor {
            return bv("floor");
        }
        let (mut restored, mut pressured) = (Vec::new(), Vec::new());
        for action in &dec.actions {
            let (axis, cid, reason) = (action.axis(), action.client_id(), action.reason());
            let dom = domains.iter().find(|d| d.id == cid).unwrap();
            if reason.axis != axis {
                return bv("reason");
            }
            match *action {
                BrokerAction::EvictedElasticSlot { .. } | BrokerAction::SuspendClient { .. } => {
                    if (dom.axis_mask & axis.bit()) == 0 {
                        return bv("axis");
                    }
                    pressured.push(cid);
                }
                BrokerAction::RestoredOneSlot { .. } => {
                    if reason.nominal_hold.raw() == 0
                        || (dom.axis_mask & axis.bit()) == 0
                        || restored.contains(&cid)
                    {
                        return bv("restore");
                    }
                    restored.push(cid);
                }
                BrokerAction::FocusedFloorProtected { .. } => {}
            }
        }
        if restored.iter().any(|rid| pressured.contains(rid)) {
            return bv("thrash");
        }
        let view = rt.public_whole_view();
        let snap = view.axis_telemetry();
        for mask in [0u8, 0b0001, 0b0010, 0b0011, 0b0101, 0b1111, u8::MAX] {
            if view.tightest_axis_for_mask(mask) != brute_force_tightest_for_mask(snap, mask) {
                return bv("tightest");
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

#[test]
fn dst_shrinker_positive_control_reduces_synthetic_failure() {
    let mut ops: Vec<u32> = (100..164).collect();
    (ops[7], ops[29], ops[54]) = (1, 2, 3);
    let check = |slice: &[u32]| -> Option<FailureReport> {
        let mut stage = 0u8;
        for &v in slice {
            if (stage == 0 && v == 1) || (stage == 1 && v == 2) {
                stage += 1;
            } else if stage == 2 && v == 3 {
                return fail(FailureKind::SyntheticTrigger, "1 -> 2 -> 3".to_string());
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

// === 7. CrossBoundaryLink + Timeless + ParentTurns + Faulted Telemetry DST Check ===

fn build_timeless_cross_link_blueprint() -> GraphBlueprint {
    let (hub, portable) = (make_hub_topo(), make_portable_egress_view_topo());
    let ps = [
        port(
            POLICY_TAG_PINNED_GUARD,
            RESTRICT_PINNED,
            PORT_ROLE_ANCHOR | PORT_ROLE_TIMELESS,
        ),
        port(0, 0, PORT_ROLE_TIMELESS),
    ];
    let timeless_topo = build_topo(TOPOLOGY_FLAG_TIMELESS, &ps, 0, false);
    let mut leaf_tl = portable;
    (leaf_tl.port_count, leaf_tl.ports[4]) = (5, port(0, 0, PORT_ROLE_TIMELESS));
    leaf_tl.recompute_masks();
    leaf_tl.lanes[0] = LaneSpec::new(0b1_1111, 0b0_0001, 64, LANE_FLAG_BYPASS_OK);

    let mut fast_leaf = dst_space(
        "fast_leaf",
        Some((1, 1)),
        leaf_tl,
        (0x3030_4040, 3, Some(3)),
    );
    fast_leaf.absence_mode = Some(AbsenceClockMode::ParentTurns(2));
    let mut tl_rules = dst_space(
        "timeless_rules",
        Some((0, 5)),
        timeless_topo,
        (0x4040_5050, 4, Some(4)),
    );
    (
        tl_rules.role_flags,
        tl_rules.temporal_kind,
        tl_rules.absence_mode,
    ) = (PORT_ROLE_TIMELESS, TemporalKind::Timeless, None);

    GraphBlueprint {
        spaces: vec![
            dst_space("root_hub", None, hub, (0x1010_2020, 1, Some(1))),
            dst_space(
                "branch_mid",
                Some((0, 4)),
                portable,
                (0x2020_3030, 2, Some(2)),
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
    let (bp, origin, d60) = (
        build_timeless_cross_link_blueprint(),
        WallClockSec::new(1_770_000_000),
        DecayUnitSec::new(60),
    );
    let clean_tel = StaticTelemetrySource::new([4_000, 4_000]);
    let fault_tel = StaticTelemetrySource::with_faults([28_000, 4_000], [true, false]);
    for seed in configured_seeds().into_iter().take(8) {
        let mut rng = SplitMix64::new(seed ^ 0x5449_4D45);
        let (mut rt_p, mut rt_u, mut now) = (
            mem_rt(&bp, TestMemStore::default(), 2, d60, origin),
            eph_rt(&bp, 8, d60, origin),
            origin,
        );
        for step in 0..32u64 {
            now = now.saturating_add_sec(15);
            let (focus, sig, ext) = (
                rng.next_u32() % 3,
                0x5500_0001 ^ (rng.next_u32() & 0x00FF_FFFF),
                rng.chance(1, 2),
            );
            let conf = if ext {
                (rng.next_u32() % 80 + 16) as u8
            } else {
                0
            };
            let inp = pub_in(sig, ext, conf);
            let tel = [&clean_tel, &fault_tel][usize::from(step % 7 == 0)];
            let p = step_rt(&mut rt_p, (focus, 6), &inp, sig, tel, now, None).expect("paged");
            let u = step_rt(&mut rt_u, (focus, 6), &inp, sig, tel, now, None).expect("unpaged");
            assert_eq!(
                (p.pulse, p.absence_ticks, p.timeless_links_consulted),
                (u.pulse, u.absence_ticks, u.timeless_links_consulted)
            );
            let ep3 = rt_p
                .whole_view(TelemetryScope::LocalInclusive)
                .space_epoch_header(SpaceId(3));
            assert_eq!(ep3.unwrap().local_epoch, LogicalEpoch::ZERO);
            assert_eq!(mmd_axes(&rt_p), mmd_axes(&rt_u));
        }
    }
}

// === 8. 22-Category Hit-Count Guard, LRU Metamorphic Invariance & Cold-Restart NI ===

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
        self.0
            .iter()
            .enumerate()
            .find(|&(_, &c)| c == 0)
            .map_or(Ok(()), |(i, _)| Err(format!("DST Hit-Count cat #{i} = 0")))
    }
}

fn check_verif(
    res: Result<liminika_runtime::StepOutcome, RuntimeError>,
    want: Option<StateVerificationFailure>,
) {
    match res.unwrap_err() {
        RuntimeError::Pager(PagerError::StateStore(StateStoreError::VerificationFailed(g))) => {
            if let Some(exp) = want {
                assert_eq!(g, exp);
            }
        }
        other => panic!("expected VerificationFailed({want:?}), got {other:?}"),
    }
}

fn bp_of(spaces: Vec<SpaceBlueprint>) -> GraphBlueprint {
    GraphBlueprint {
        spaces,
        cross_links: Vec::new(),
    }
}

fn mk_eph(
    n: &str,
    p: Option<(usize, u8)>,
    topo: SpaceTopology,
    sig: u32,
    tag: u16,
    loc: bool,
) -> SpaceBlueprint {
    let mut s = dst_space(n, p, topo, (sig, tag, None));
    (s.is_local_only, s.page_locator.state_rel, s.absence_mode) = (loc, None, None);
    s
}

fn p_ep(rt: &Runtime) -> LogicalEpoch {
    rt.public_whole_view().effective_macro_epoch()
}

#[test]
fn dst_fault_injection_lru_metamorphic_cold_restart_and_hit_count_guard() {
    use HitCat::*;
    let (mut hits, origin, d60, dis) = (
        DstHitCounts::default(),
        WallClockSec::new(1_780_000_000),
        DecayUnitSec::new(60),
        DecayUnitSec::DISABLED,
    );
    let (pub_sc, loc_sc) = (TelemetryScope::PublicOnly, TelemetryScope::LocalInclusive);
    let t = |s: u64| origin.saturating_add_sec(s);
    let telemetry = StaticTelemetrySource::new([2_500, 2_500]);
    let spub = |rt: &mut Runtime, f, sig, c, s| dstep_pub(rt, f, sig, c, t(s));
    let eph4 = |b: &GraphBlueprint| eph_rt(b, 4, dis, origin);
    let mmd = |rt: &Runtime| rt.public_whole_view().render_live_mermaid(MapFilter::All);
    let loc_ep = |rt: &Runtime, id| {
        rt.whole_view(loc_sc)
            .space_epoch_header(SpaceId(id))
            .unwrap()
            .local_epoch
    };

    // A. LRU capacity metamorphic invariance across `lru_cap ∈ {1, 2, 4, 16}`.
    let bp = build_mixed_blueprint();
    let mut rts: Vec<Runtime> = [1, 2, 4, 16]
        .into_iter()
        .map(|c| mem_rt(&bp, TestMemStore::default(), c, d60, origin))
        .collect();
    let (mut rng, mut now) = (SplitMix64::new(0x0D57_1204_CAFE_0001), origin);
    for step in 0..40u64 {
        now = now.saturating_add_sec(20);
        let (focus, sig, ext) = (
            rng.next_u32() % 4,
            0x2200_0001 ^ (rng.next_u32() & 0x00FF_FFFF),
            (step % 3) != 0,
        );
        let inp = pub_in(sig, ext, if ext { 36 } else { 0 });
        let mut base = None;
        for (i, rt) in rts.iter_mut().enumerate() {
            let out = dstep(rt, (focus, 6), &inp, sig, now).expect("lru step");
            if i == 0 {
                hits.hit(Eviction, out.evictions);
            }
            if let Some(b) = base {
                assert_eq!((out.pulse, out.absence_ticks), b);
            } else {
                base = Some((out.pulse, out.absence_ticks));
                let nom = (out.pulse.pulse_flags & PULSE_FLAG_NOMINAL_RETURN) != 0;
                hits.hit(if nom { NominalReturn } else { DynamicStep }, 1);
            }
        }
        let mmd0 = mmd_axes(&rts[0]);
        assert!(rts[1..].iter().all(|rt| mmd_axes(rt) == mmd0));
        hits.hit(LruMetamorphicSteps, 1);
    }

    // B. Corrupt persisted load (`VerificationFailed`) + partial save fault rollback.
    let fstore = TestMemStore::default();
    let mut frt = mem_rt(&bp, fstore.clone(), 1, d60, origin);
    for sid in [0u32, 1] {
        let _ = spub(&mut frt, sid, 0x3300_0000 | sid, 24, 60).unwrap();
    }
    let pre = (p_ep(&frt), mmd_axes(&frt));
    arm_store(&fstore, false, false, true, None);
    check_verif(spub(&mut frt, 0, 0x4400_0001, 40, 120), None);
    assert_eq!((p_ep(&frt), mmd_axes(&frt)), pre);
    hits.hit(CorruptLoadReject, 1);
    hits.hit(RollbackPreserved, 1);

    arm_store(&fstore, false, false, false, None);
    let _ = spub(&mut frt, 2, 0x4400_0002, 20, 180).unwrap();
    arm_store(&fstore, false, false, false, Some(0));
    assert!(matches!(
        frt.flush_all().unwrap_err(),
        RuntimeError::Pager(PagerError::StateStore(StateStoreError::Io(_)))
    ));
    hits.hit(PartialSaveReject, 1);

    // C. Multi-axis simultaneous `ceiling_or_fault` pressure oscillation & Tier-2 sleep/restore.
    let mut brt = mk_broker_rt(&bp, origin, 1, 2);
    let mut domains = [
        SimBrokerClient::new(1, 0, 0b0011, true, (2, 2)),
        SimBrokerClient::new(2, 1, 0b0011, false, (1, 1)),
    ];
    let (a0, a1) = (AxisId::new(0).unwrap(), AxisId::new(1).unwrap());
    for tick in 0..12usize {
        let (h0, h1, f) = if tick < 6 {
            hits.hit(MultiAxisWallFault, 1);
            (8, 12, true)
        } else {
            (120, 120, false)
        };
        let dec = brt.arbitrate_resources(
            &[AxisReading::new(a0, h0, f), AxisReading::new(a1, h1, f)],
            &mut domains,
        );
        assert!(!domains[0].sleeping && domains[0].total_slots() >= domains[0].floor);
        for act in dec.actions {
            match act {
                BrokerAction::SuspendClient { .. } => hits.hit(Tier2Sleep, 1),
                BrokerAction::RestoredOneSlot { .. } => hits.hit(Tier2Restore, 1),
                _ => {}
            }
        }
    }

    // D. Cross-space `observes` chain + full cold restart `PublicOnly` 0-bit non-interference.
    let mut xbp = build_timeless_cross_link_blueprint();
    let c_idx = xbp.spaces.len() as u32;
    let ctopo = make_confined_secret_topo();
    let mut c_sp = dst_space(
        SECRET_CANARY_NAME,
        None,
        ctopo,
        (SECRET_CANARY_SIG, 9, Some(99)),
    );
    c_sp.is_local_only = true;
    xbp.spaces.push(c_sp);
    let (st_a, st_b) = (TestMemStore::default(), TestMemStore::default());
    let leaf_in = pub_in(0x6600_0001, true, 30);
    let (mut rt_a, mut rt_b) = (
        mem_rt(&xbp, st_a.clone(), 2, d60, origin),
        mem_rt(&xbp, st_b.clone(), 2, d60, origin),
    );
    for rt in [&mut rt_a, &mut rt_b] {
        let o = dstep(rt, (2, 6), &leaf_in, 0x6600_0001, t(60)).unwrap();
        hits.hit(CrossSpaceObserves, o.timeless_links_consulted);
    }
    for k in 0..4u64 {
        let _ = spub(&mut rt_b, c_idx, SECRET_CANARY_SIG ^ (k as u32), 60, 60 + k).unwrap();
    }
    rt_a.flush_all().unwrap();
    rt_b.flush_all().unwrap();
    let (mut cold_a, mut cold_b) = (
        mem_rt(&xbp, st_a, 2, d60, t(180)),
        mem_rt(&xbp, st_b, 2, d60, t(180)),
    );
    let (oa, ob) = (
        dstep(&mut cold_a, (2, 6), &leaf_in, 0x6600_0001, t(240)).unwrap(),
        dstep(&mut cold_b, (2, 6), &leaf_in, 0x6600_0001, t(240)).unwrap(),
    );
    assert_eq!(
        (oa.pulse, p_ep(&cold_a), mmd_axes(&cold_a)),
        (ob.pulse, p_ep(&cold_b), mmd_axes(&cold_b))
    );
    hits.hit(ColdRestartNonInterference, 1);

    // E1..E6: Security-Transition Hit-Count Guards.
    let mut sec_in = pub_in(0x7700_0001, true, 32);
    sec_in.observations[1].policy_tag = POLICY_TAG_SECRET;
    sec_in.observations[1].restrict_mask = RESTRICT_NO_EGRESS;
    let pre_pub = capture_public_digest(&cold_a);
    assert_eq!(
        dstep(&mut cold_a, (0, 6), &sec_in, 0x7700_0001, t(250)).unwrap_err(),
        RuntimeError::ConfidentialInputInPortableSpace(SpaceId(0))
    );
    assert_eq!(capture_public_digest(&cold_a), pre_pub);
    hits.hit(ConfidentialPortableReject, 1);

    let mut hub_t = make_hub_topo();
    hub_t.ports[3] = port(0, 0, PORT_ROLE_TEMPORAL);
    hub_t.recompute_masks();
    let u_bp = bp_of(vec![
        mk_eph("pub_parent", None, hub_t, 0x8800_0001, 1, false),
        mk_eph("confined_child", Some((0, 4)), ctopo, 0x8800_0001, 2, true),
    ]);
    let mut unfold_rt = eph4(&u_bp);
    let pin_u = pub_in(0x8800_0001, false, 0);
    let unf = dstep(&mut unfold_rt, (0, 6), &pin_u, 0x8800_0001, origin).unwrap();
    assert!(unf.unfolded_children.is_empty() && loc_ep(&unfold_rt, 1) == LogicalEpoch::ZERO);
    hits.hit(ConfinedUnfoldBlocked, 1);

    let pt = make_portable_egress_view_topo();
    let part_bp = bp_of(
        [
            ("pub_a", 0x9100_0001, 1u16, 1u32, false),
            ("pub_b", 0x9100_0002, 2, 2, false),
            ("conf_a", 0x9200_0001, 3, 3, true),
            ("conf_b", 0x9200_0002, 4, 4, true),
        ]
        .into_iter()
        .map(|(n, sig, tag, slot, local)| {
            let mut s = dst_space(n, None, pt, (sig, tag, Some(slot)));
            (s.is_local_only, s.absence_mode) = (local, None);
            s
        })
        .collect(),
    );
    let pstore = TestMemStore::default();
    let mut prt = mem_rt(&part_bp, pstore.clone(), 1, dis, origin);
    let _ = spub(&mut prt, 0, 0x9100_0001, 16, 0).unwrap();
    let conf_ev: usize = [2u32, 3, 2]
        .into_iter()
        .enumerate()
        .map(|(k, c)| {
            spub(&mut prt, c, 0x9200_0001 + k as u32, 20, 10 + k as u64)
                .unwrap()
                .evictions
        })
        .sum();
    assert!(conf_ev > 0 && prt.public_whole_view().public_resident_space_count() == 1);
    assert_eq!(spub(&mut prt, 0, 0x9100_0001, 16, 20).unwrap().evictions, 0);
    hits.hit(PublicPartitionNiEviction, conf_ev);

    let req2 = OverlaySpawnRequest::for_local_space(SpaceId(2), 0x9300_0001);
    let ov = prt.spawn_ephemeral_overlay(req2).unwrap();
    let _ = prt
        .step_ephemeral_overlay(ov, &pub_in(0x9300_0001, true, 24), &telemetry)
        .unwrap();
    prt.delete_ephemeral_overlay_state(ov).unwrap();
    assert_eq!(prt.whole_view(loc_sc).has_overlay_residue(), Some(false));
    hits.hit(OverlayLifecycle, 1);

    prt.flush_all().unwrap();
    let pub_a = pstore.lock().entries["state/pub_a.lmnkl"].clone();
    pstore
        .lock()
        .entries
        .insert("state/pub_b.lmnkl".to_string(), pub_a);
    check_verif(
        spub(&mut prt, 1, 0x9100_0002, 16, 30),
        Some(StateVerificationFailure::SpaceBindingMismatch),
    );
    hits.hit(SpaceBindingCrcMismatch, 1);

    let (_, conf_a) = pstore.lock().entries["state/conf_a.lmnkl"].clone();
    let n1 = prt.graph().node(SpaceId(1)).unwrap();
    let b1 = binding_bytes(SpaceBindingSpec {
        blueprint_scope: &prt.graph().locator(SpaceId(1)).unwrap().blueprint_rel,
        space_name: prt.graph().name(SpaceId(1)).unwrap(),
        domain: n1.root_domain,
        is_local_only: n1.is_local_only,
    });
    pstore
        .lock()
        .entries
        .insert("state/pub_b.lmnkl".to_string(), (b1, conf_a));
    check_verif(
        spub(&mut prt, 1, 0x9100_0002, 16, 40),
        Some(StateVerificationFailure::ConfidentialDowngradeDenied),
    );
    hits.hit(ConfidentialDowngradeDenied, 1);

    // F1..F4: RuntimeId isolation, PublicIngressRing NI, BroadcastProfile lockout, and multi-parent DAG.
    let (mut rt_x, mut rt_y) = (eph4(&bp), eph4(&bp));
    let mut ov_req = OverlaySpawnRequest::for_local_space(SpaceId(4), 0xA100_0001);
    ov_req.min_strain_threshold = 0;
    let foreign_ov = rt_x.spawn_ephemeral_overlay(ov_req).unwrap();
    assert_eq!(
        rt_y.step_ephemeral_overlay(foreign_ov, &pub_in(0xA100_0001, true, 16), &telemetry),
        Err(OverlayError::RuntimeMismatch)
    );
    let (prof_x, _) = (rt_x.lock_broadcast_profile(), rt_y.lock_broadcast_profile());
    assert_eq!(
        prof_x.view(&rt_y).unwrap_err(),
        BroadcastError::RuntimeMismatch
    );
    hits.hit(RuntimeIdCrossIsolation, 1);

    let (mut pub_w, mut conf_w) = (eph4(&bp), eph4(&bp));
    let (p_in, c_in) = (pub_in(0xB100_0001, true, 24), conf_in(0xB200_0001, 40));
    for rt in [&mut pub_w, &mut conf_w] {
        let _ = dstep(rt, (0, 6), &p_in, 0xB100_0001, origin).unwrap();
    }
    let _ = dstep(&mut conf_w, (4, 6), &c_in, 0xB200_0001, t(5)).unwrap();
    assert_eq!(
        dstep(&mut conf_w, (0, 6), &c_in, 0xB200_0002, t(6)).unwrap_err(),
        RuntimeError::ConfidentialInputInPortableSpace(SpaceId(0))
    );
    assert_eq!(
        pub_w.public_ingress_ring().snapshot_entries(),
        conf_w.public_ingress_ring().snapshot_entries()
    );
    assert_eq!(pub_w.public_ingress_ring().len(), 1);
    assert_eq!(conf_w.confined_ingress_snapshot().unwrap().len(), 1);
    hits.hit(PublicIngressRingNi, 1);

    let (ppub, pconf) = (
        pub_w.lock_broadcast_profile(),
        conf_w.lock_broadcast_profile(),
    );
    assert!(conf_w.confined_ingress_snapshot().is_none());
    let (vp, vc) = (ppub.view(&pub_w).unwrap(), pconf.view(&conf_w).unwrap());
    assert_eq!(
        (vp.effective_macro_epoch(), mmd(&pub_w)),
        (vc.effective_macro_epoch(), mmd(&conf_w))
    );
    assert_eq!(
        vp.render_live_mermaid(MapFilter::All),
        vc.render_live_mermaid(MapFilter::All)
    );
    assert_eq!(
        dstep(&mut pub_w, (4, 6), &c_in, 0xB200_0003, t(10)).unwrap_err(),
        RuntimeError::BroadcastLockoutActive(SpaceId(4))
    );
    hits.hit(BroadcastLockoutAndNi, 1);

    let mk_dag = |n: &str, sig, tag, topo, local| {
        let mut s = mk_eph(n, None, topo, sig, tag, local);
        (s.page_locator.blueprint_rel, s.root_domain) =
            ("dag.lmnk".to_string(), Some(RootDomain::State));
        s
    };
    let mut join = mk_dag("dag_join", 0xC100_0003, 3, hub_t, false);
    join.parents = vec![
        ParentBinding { parent: 0, port: 4 },
        ParentBinding { parent: 1, port: 4 },
    ];
    (join.required_parent_mask, join.role_flags) = (0b01, PORT_ROLE_SUBSPACE);
    let dag_bp = bp_of(vec![
        mk_dag("dag_a", 0xC100_0001, 1, hub_t, false),
        mk_dag("dag_b", 0xC100_0002, 2, hub_t, false),
        join,
        mk_dag("dag_conf", 0xC100_0004, 4, ctopo, true),
    ]);
    let mut dag_rt = eph4(&dag_bp);
    assert_eq!(
        dag_rt
            .focus_window_and_release(SpaceId(3), 4, pub_sc)
            .unwrap_err(),
        WindowFocusError::FocusInaccessibleInScope(SpaceId(3))
    );
    let _ = dag_rt
        .focus_window_and_release(SpaceId(2), 4, pub_sc)
        .unwrap();
    let win = dag_rt.active_window(pub_sc);
    assert!(
        [0, 1, 2]
            .into_iter()
            .all(|i| win.iter().any(|e| e.space_id == SpaceId(i)))
    );
    assert!(win.iter().all(|e| e.space_id != SpaceId(3)));
    let _ = spub(&mut dag_rt, 2, 0xC100_0003, 16, 0).unwrap();
    let rec = dag_rt.recall_public_dormant(RecallQuery::by_locality_sig(0xC100_0004, 0, 4));
    assert!(rec.iter().all(|c| c.space_id != SpaceId(3)));
    hits.hit(MultiParentDagProvenanceWindowRecall, 1);

    hits.assert_all_hit().expect("DST Hit-Count Guard");
    assert!(DstHitCounts::default().assert_all_hit().is_err());
}
