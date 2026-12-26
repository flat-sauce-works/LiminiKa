// name: apps/liminika/kit/src/verify_chaos/targets.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Built-in WASM-compatible [`VerifyTargetPort`] implementations for `Verify --chaos`:
//! 1. [`RuntimeMirrorTarget`]: Dual-zone `Runtime` paired-world 0-bit NI, `0x0403` Level-1
//!    mirror replay, independent `Lv.0` evaluation cross-check, and fail-closed veto/empty-scope
//!    boundaries.
//! 2. [`ShadowBoardTarget`]: `ShadowCompositeBoard` 6-stage ablation, 3+1 lane overflow/CRLF/
//!    invisible-control guards, `IQR == 0` Tukey outlier spikes, `PublicSectorTree` rebalance
//!    cycles, paired-world confined isolation, NDJSON host-path audit, and `0x0403` replay.
//! (See sibling [`crate::verify_chaos::GatewayMemoryTarget`] for Target 3.)

#[cfg(not(feature = "native"))]
use liminika_runtime::{CryptoError, HashAlgorithm};
use liminika_runtime::{
    DecayUnitSec, GraphBlueprint, MapFilter, NoopStateStore, POLICY_TAG_LOCAL_ONLY,
    POLICY_TAG_SECRET, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, Runtime, ScopeMasks, SpaceId,
    StateSealCipher, StaticTelemetrySource, StepBudget, TxLifecycleState, WallClockSec,
    compile_spec_to_blueprint, default_runtime_bounds, default_runtime_residual,
    encode_level1_shadow_trace_container, find_host_path_fragment, replay_level1_skeleton,
};
use liminika_shadow::{
    ChaosOp, ChaosOpKind, ConfinedFoldLog, ConfinedSectorTree, ConfinedShadowTree, ExpansionPolicy,
    ExternalScoreSlot, FoldRecord, LaneMountBoard, LocalFrameSpec, MountLaneKind, NodeId,
    NullContextProvider, ObservationSignal, PublicFoldLog, PublicSectorTree, PublicShadowTree,
    SYNTHETIC_CONFINED_CANARY_ASCII, SYNTHETIC_CONFINED_CANARY_TAG, SectorCoord, SectorEntry,
    ShadowBridgeError, ShadowSearchError, TelemetryHeadroomInput, TukeyClassification,
    UndirectedFragment, build_dense_deny_probe, build_invisible_control_probe,
    build_multilingual_crlf_pair, build_zero_iqr_spike_series, commit_confined_frontier,
    commit_public_frontier, compute_tukey_summary, derive_expansion_budget,
};
use liminika_spec::parse_and_validate_lmnk;

use crate::error::KitError;
use crate::shadow_board::{
    CompositeBranchInput, CompositeTurnRequest, MemoryTelemetrySink, ShadowAblationStage,
    ShadowCompositeBoard,
};
use crate::verify_chaos::{
    ChaosDivergenceCell, ChaosTargetKind, ChaosViolation, InvariantCheckKind, VerifyTargetPort,
};

const CHAOS_DUAL_ZONE_BLUEPRINT: &str = r#"// name: verify_chaos_dual_zone.lmnk
// SPDX-License-Identifier: MIT OR Apache-2.0

lmnk 1.0

space root_public {
    cadence = 1h

    port anchor_port {
        slot = 0
        role = anchor
        tags = pinned_guard
        restrict = pinned
    }

    port pub_port {
        slot = 1
        role = subspace
        restrict = pinned
    }

    port local_port {
        slot = 2
        role = subspace
    }

    lane public_lane {
        ports = anchor_port | pub_port
        required = anchor_port
        bypass_ok = true
    }

    lane local_lane {
        ports = anchor_port | local_port
        required = anchor_port | local_port
        bypass_ok = true
    }
}

space public_branch {
    parents = root_public:pub_port
    cadence = 1h

    port anchor_port {
        slot = 0
        role = anchor
        tags = pinned_guard
        restrict = pinned
    }

    port pub_port {
        slot = 1
        role = subspace
        restrict = pinned
    }

    lane public_lane {
        ports = anchor_port | pub_port
        required = anchor_port
        bypass_ok = true
    }
}

space confined_branch {
    parents = root_public:local_port
    zone = confined
    tags = secret
    cadence = 10m
}
"#;

const PUBLIC_BRANCH_ID: SpaceId = SpaceId(1);
const CONFINED_BRANCH_ID: SpaceId = SpaceId(2);

#[cfg(not(feature = "native"))]
struct WasmInMemoryDigestCipher;

#[cfg(not(feature = "native"))]
impl StateSealCipher for WasmInMemoryDigestCipher {
    fn digest(&self, algo: HashAlgorithm, data: &[u8]) -> [u8; 32] {
        self.digest_chunks(algo, &[data])
    }

    fn digest_chunks(&self, _alg: HashAlgorithm, chunks: &[&[u8]]) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (lane, dst) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let mut h = 0x517C_C1B7_2722_0A95u64.wrapping_add((lane as u64).wrapping_mul(0x9E37));
            for c in chunks {
                for &b in *c {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(0x0000_0100_0000_01B3);
                }
                for &b in &(c.len() as u64).to_le_bytes() {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(0x0000_0100_0000_01B3);
                }
            }
            dst.copy_from_slice(&h.to_le_bytes());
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

pub(crate) fn level1_cipher() -> &'static dyn StateSealCipher {
    #[cfg(feature = "native")]
    {
        &liminika_platform_crypto::AuditedCryptoProvider
    }
    #[cfg(not(feature = "native"))]
    {
        &WasmInMemoryDigestCipher
    }
}

pub(crate) fn compile_chaos_blueprint() -> Option<GraphBlueprint> {
    let ast = parse_and_validate_lmnk(CHAOS_DUAL_ZONE_BLUEPRINT).ok()?;
    compile_spec_to_blueprint(
        &ast,
        "verify_chaos_dual_zone.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .ok()
}

pub(crate) fn new_chaos_runtime(bp: &GraphBlueprint) -> Option<Runtime> {
    Runtime::new(
        bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::new(60),
        WallClockSec::new(1_700_000_000),
    )
    .ok()
}

pub(crate) fn violation(
    invariant: InvariantCheckKind,
    step_index: u64,
    space_id: u32,
    failure_code: u16,
) -> ChaosViolation {
    ChaosViolation {
        invariant,
        divergence: ChaosDivergenceCell::synthetic(step_index, space_id, failure_code),
    }
}

pub(crate) fn contains_synthetic_canary(text: &str) -> bool {
    text.contains(SYNTHETIC_CONFINED_CANARY_ASCII) || text.contains("5a3c91e7")
}

pub(crate) fn run_synthetic_confined_intervention(
    rt: Option<&mut Runtime>,
    op: &ChaosOp,
    now_sec: u64,
) -> Result<(), ChaosViolation> {
    let step = u64::from(op.step_index);
    let conf_budget = derive_expansion_budget(
        &ExpansionPolicy::DEFAULT,
        TelemetryHeadroomInput::UNOBSERVED,
        true,
    )
    .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, step, 2, 310))?;

    let root = LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 0b0001,
            read: 0b0011,
            write: 0b0001,
        },
        signal: ObservationSignal {
            policy_tag: POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY,
            restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            ..ObservationSignal::interior(SYNTHETIC_CONFINED_CANARY_TAG, 112)
        },
        base_cost: u32::from(op.cost_a),
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    };
    let tree = ConfinedShadowTree::try_new(conf_budget, &root, None)
        .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, step, 2, 311))?;
    let frontier = tree.extract_frontier();

    let interior_lacuna = ObservationSignal::interior(SYNTHETIC_CONFINED_CANARY_TAG, 112)
        .classify(ExpansionPolicy::DEFAULT.eps_interior_q7)
        .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, step, 2, 312))?
        .0;
    let mut stree = ConfinedSectorTree::new();
    let _ = stree.insert_or_evict_oldest(SectorEntry::from_digest(
        SYNTHETIC_CONFINED_CANARY_TAG,
        u32::from(op.cost_a),
        interior_lacuna,
        op.step_index.saturating_add(1),
    ));
    let mut flog = ConfinedFoldLog::new();
    flog.push(FoldRecord {
        turn_seq: op.step_index.saturating_add(1),
        sector_coord: SectorCoord::ROOT,
        branch_tag: SYNTHETIC_CONFINED_CANARY_TAG,
        lacuna: interior_lacuna,
        effective_cost: u32::from(op.cost_a),
        friction_q7: 0,
        confidence_q7: 112,
        dominated_count: 0,
    });

    if let Some(runtime) = rt {
        let tel = StaticTelemetrySource::new([2_048, 2_048]);
        let mut hop = StepBudget::new(op.hop_budget.max(1));
        let _ = commit_confined_frontier(
            runtime,
            &frontier,
            &[CONFINED_BRANCH_ID],
            &tel,
            &mut hop,
            WallClockSec::new(now_sec),
            None,
        );
    }
    Ok(())
}

fn check_empty_scope_fail_closed(
    rt: &mut Runtime,
    op: &ChaosOp,
    now_sec: u64,
) -> Result<(), ChaosViolation> {
    let step = u64::from(op.step_index);
    let budget = derive_expansion_budget(
        &ExpansionPolicy::DEFAULT,
        TelemetryHeadroomInput::UNOBSERVED,
        false,
    )
    .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, step, 1, 320))?;
    let empty_root = LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 0,
            read: 0,
            write: 0,
        },
        signal: ObservationSignal::interior((op.seed_mix as u32) | 1, 108),
        base_cost: u32::from(op.cost_a),
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    };
    let tree = PublicShadowTree::try_new(budget, &empty_root, None)
        .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, step, 1, 321))?;
    let frontier = tree.extract_frontier();
    let tel = StaticTelemetrySource::new([2_048, 2_048]);
    let mut hop = StepBudget::new(op.hop_budget.max(1));
    match commit_public_frontier(
        rt,
        &frontier,
        &[PUBLIC_BRANCH_ID],
        &tel,
        &mut hop,
        WallClockSec::new(now_sec),
        None,
    ) {
        Err(ShadowBridgeError::EmptyCandidateScope) => Ok(()),
        _ => Err(violation(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            304,
        )),
    }
}

fn check_required_guard_veto_fail_closed(
    rt: &mut Runtime,
    op: &ChaosOp,
    now_sec: u64,
) -> Result<(), ChaosViolation> {
    let step = u64::from(op.step_index);
    let budget = derive_expansion_budget(
        &ExpansionPolicy::DEFAULT,
        TelemetryHeadroomInput::UNOBSERVED,
        false,
    )
    .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, step, 1, 330))?;
    let root = LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 0b0001,
            read: 0b0011,
            write: 0b0001,
        },
        signal: ObservationSignal::interior((op.seed_mix as u32) | 1, 112),
        base_cost: u32::from(op.cost_a),
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    };
    let mut tree = PublicShadowTree::try_new(budget, &root, None)
        .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, step, 1, 331))?;
    let veto_guard = LocalFrameSpec {
        is_required_guard: true,
        is_vetoed: true,
        base_cost: 4,
        ..root
    };
    let clean_alt = LocalFrameSpec {
        base_cost: u32::from(op.cost_b),
        ..root
    };
    let _ = tree
        .expand_child(NodeId::ROOT, 0, &veto_guard, &NullContextProvider)
        .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, step, 1, 332))?;
    let _ = tree
        .expand_child(NodeId::ROOT, 1, &clean_alt, &NullContextProvider)
        .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, step, 1, 333))?;
    let frontier = tree.extract_frontier();
    let tel = StaticTelemetrySource::new([2_048, 2_048]);
    let mut hop = StepBudget::new(op.hop_budget.max(1));
    match commit_public_frontier(
        rt,
        &frontier,
        &[PUBLIC_BRANCH_ID],
        &tel,
        &mut hop,
        WallClockSec::new(now_sec),
        None,
    ) {
        Ok(out) => {
            if out.lifecycle == TxLifecycleState::Active || out.verdict.selected_slot().is_some() {
                return Err(violation(
                    InvariantCheckKind::FailClosedConfinement,
                    step,
                    1,
                    301,
                ));
            }
            Ok(())
        }
        Err(_) => Ok(()),
    }
}

fn run_public_shadow_commit_with_lv0_check(
    rt: &mut Runtime,
    op: &ChaosOp,
    now_sec: u64,
) -> Result<(), ChaosViolation> {
    let step = u64::from(op.step_index);
    let budget = derive_expansion_budget(
        &ExpansionPolicy::DEFAULT,
        TelemetryHeadroomInput::UNOBSERVED,
        false,
    )
    .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 210))?;

    let read_bits = 0b0001u16 | (u16::from(op.scope_bits) & 0b0010);
    let write_bits = u16::from(op.scope_bits) & 0b0011;
    let root = LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 0b0001,
            read: read_bits,
            write: write_bits,
        },
        signal: ObservationSignal::interior(((op.seed_mix as u32) | 1) ^ 0x1020, 112),
        base_cost: u32::from(op.cost_a),
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    };
    let mut tree = PublicShadowTree::try_new(budget, &root, None)
        .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 211))?;

    let b0 = LocalFrameSpec {
        signal: ObservationSignal {
            conflict_q7: op.conflict_q7,
            external_score: ExternalScoreSlot {
                delta_cost: i32::from(op.external_delta),
                confidence_q7: 112,
                signal_tag: 1,
            },
            ..ObservationSignal::interior(((op.seed_mix >> 8) as u32) | 1, 116)
        },
        base_cost: u32::from(op.cost_a),
        ..root
    };
    let b1 = LocalFrameSpec {
        signal: ObservationSignal::interior(((op.seed_mix >> 16) as u32) | 1, 108),
        base_cost: u32::from(op.cost_b),
        ..root
    };
    let _ = tree
        .expand_child(NodeId::ROOT, 0, &b0, &NullContextProvider)
        .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 212))?;
    let _ = tree
        .expand_child(NodeId::ROOT, 1, &b1, &NullContextProvider)
        .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 213))?;

    let frontier = tree.extract_frontier();
    let lv0_verdict = frontier
        .evaluate_lv0()
        .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 214))?;
    let tel = StaticTelemetrySource::new([2_048, 2_048]);
    let mut hop = StepBudget::new(op.hop_budget.max(1));
    let out = commit_public_frontier(
        rt,
        &frontier,
        &[PUBLIC_BRANCH_ID],
        &tel,
        &mut hop,
        WallClockSec::new(now_sec),
        None,
    )
    .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 215))?;

    if out.verdict.status().code() != lv0_verdict.status().code()
        || out.verdict.selected_slot() != lv0_verdict.selected_slot()
        || out.verdict.selected_branch_tag() != lv0_verdict.selected_branch_tag()
        || out.verdict.outcome_lacuna().code() != lv0_verdict.outcome_lacuna().code()
    {
        return Err(violation(
            InvariantCheckKind::MirrorReplayDeterminism,
            step,
            1,
            202,
        ));
    }
    Ok(())
}

fn verify_paired_runtime_mirror_and_ni(
    bp: &GraphBlueprint,
    rt_a: &Runtime,
    rt_b: &Runtime,
) -> Result<(), ChaosViolation> {
    let view_a = rt_a.public_whole_view();
    let view_b = rt_b.public_whole_view();
    if view_a.effective_macro_epoch() != view_b.effective_macro_epoch()
        || view_a.visible_space_count() != view_b.visible_space_count()
        || view_a.boundary_strain().level != view_b.boundary_strain().level
    {
        return Err(violation(
            InvariantCheckKind::ZeroBitNonInterference,
            0,
            1,
            102,
        ));
    }
    let mer_a = view_a.render_live_mermaid(MapFilter::All);
    let mer_b = view_b.render_live_mermaid(MapFilter::All);
    if mer_a != mer_b {
        return Err(violation(
            InvariantCheckKind::ZeroBitNonInterference,
            0,
            1,
            103,
        ));
    }
    if contains_synthetic_canary(&mer_a) || contains_synthetic_canary(&mer_b) {
        return Err(violation(
            InvariantCheckKind::ZeroBitNonInterference,
            0,
            1,
            101,
        ));
    }
    if find_host_path_fragment(&mer_a).is_some() {
        return Err(violation(
            InvariantCheckKind::FailClosedConfinement,
            0,
            1,
            303,
        ));
    }

    let bundle_a = rt_a.to_level1_shadow_trace_bundle();
    let bundle_b = rt_b.to_level1_shadow_trace_bundle();
    if bundle_a.base.ingress.is_empty() {
        return Ok(());
    }
    let cipher = level1_cipher();
    let l1_a = encode_level1_shadow_trace_container(&bundle_a, cipher)
        .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 1, 220))?;
    let l1_b = encode_level1_shadow_trace_container(&bundle_b, cipher)
        .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 1, 221))?;
    if l1_a != l1_b {
        return Err(violation(
            InvariantCheckKind::ZeroBitNonInterference,
            0,
            1,
            104,
        ));
    }

    let rep = replay_level1_skeleton(bp, &l1_a, cipher)
        .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 1, 222))?;
    if !rep.deterministic_match {
        let cell = rep.first_divergence.map_or_else(
            || ChaosDivergenceCell::synthetic(0, 1, 201),
            |c| ChaosDivergenceCell::from_first_divergence_cell(c, 201),
        );
        return Err(ChaosViolation {
            invariant: InvariantCheckKind::MirrorReplayDeterminism,
            divergence: cell,
        });
    }
    Ok(())
}

/// Built-in Target 1: Dual-zone `Runtime` paired-world 0-bit NI, `0x0403` mirror replay, and
/// `Lv.0` independent evaluation conformance.
pub struct RuntimeMirrorTarget {
    blueprint: GraphBlueprint,
}

impl RuntimeMirrorTarget {
    /// Compiles the built-in dual-zone `.lmnk` blueprint once for repeated seeded runs.
    #[must_use]
    pub fn new() -> Self {
        let blueprint = compile_chaos_blueprint().unwrap_or(GraphBlueprint {
            spaces: Vec::new(),
            cross_links: Vec::new(),
        });
        Self { blueprint }
    }
}

impl Default for RuntimeMirrorTarget {
    fn default() -> Self {
        Self::new()
    }
}

impl VerifyTargetPort for RuntimeMirrorTarget {
    fn target_kind(&self) -> ChaosTargetKind {
        ChaosTargetKind::Runtime
    }

    fn evaluate_schedule(&self, _seed: u64, ops: &[ChaosOp]) -> Result<(), ChaosViolation> {
        let mut rt_a = new_chaos_runtime(&self.blueprint)
            .ok_or_else(|| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 0, 200))?;
        let mut rt_b = new_chaos_runtime(&self.blueprint)
            .ok_or_else(|| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 0, 200))?;

        let mut now_sec = 1_700_000_060u64;
        for op in ops {
            now_sec = now_sec.saturating_add(15);
            match op.kind {
                ChaosOpKind::PublicShadowCommit
                | ChaosOpKind::DenseDenyOverflow
                | ChaosOpKind::MultilingualCrlfFragment
                | ChaosOpKind::ZeroIqrSpike
                | ChaosOpKind::SectorRebalanceCycle
                | ChaosOpKind::PreBodyRejectProbe => {
                    run_public_shadow_commit_with_lv0_check(&mut rt_a, op, now_sec)?;
                    run_public_shadow_commit_with_lv0_check(&mut rt_b, op, now_sec)?;
                }
                ChaosOpKind::RequiredGuardVeto => {
                    check_required_guard_veto_fail_closed(&mut rt_a, op, now_sec)?;
                    check_required_guard_veto_fail_closed(&mut rt_b, op, now_sec)?;
                }
                ChaosOpKind::EmptyScopeReject => {
                    check_empty_scope_fail_closed(&mut rt_a, op, now_sec)?;
                    check_empty_scope_fail_closed(&mut rt_b, op, now_sec)?;
                }
                ChaosOpKind::SyntheticConfinedIntervention => {
                    run_synthetic_confined_intervention(Some(&mut rt_b), op, now_sec)?;
                }
                _ => {}
            }
        }

        verify_paired_runtime_mirror_and_ni(&self.blueprint, &rt_a, &rt_b)
    }
}

fn check_pure_shadow_helpers(op: &ChaosOp) -> Result<(), ChaosViolation> {
    let step = u64::from(op.step_index);
    match op.kind {
        ChaosOpKind::DenseDenyOverflow => {
            let (deny_txt, hit_word) = build_dense_deny_probe(op.seed_mix);
            let f_deny = UndirectedFragment::parse_bytes(deny_txt.as_bytes())
                .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, step, 1, 340))?;
            let f_hit = UndirectedFragment::parse_bytes(hit_word.as_bytes())
                .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, step, 1, 341))?;
            let mut lanes = LaneMountBoard::new();
            lanes
                .mount(MountLaneKind::Deny, f_deny)
                .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, step, 1, 342))?;
            lanes
                .mount(MountLaneKind::Pull, f_hit)
                .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, step, 1, 343))?;
            if lanes.derive_mediation(0) != Err(ShadowSearchError::MediationUnsatisfiable) {
                return Err(violation(
                    InvariantCheckKind::FailClosedConfinement,
                    step,
                    1,
                    344,
                ));
            }
        }
        ChaosOpKind::MultilingualCrlfFragment => {
            let (lf, crlf) = build_multilingual_crlf_pair(op.seed_mix);
            let f_lf = UndirectedFragment::parse_bytes(lf.as_bytes()).map_err(|_| {
                violation(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 240)
            })?;
            let f_crlf = UndirectedFragment::parse_bytes(crlf.as_bytes()).map_err(|_| {
                violation(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 241)
            })?;
            if f_lf != f_crlf {
                return Err(violation(
                    InvariantCheckKind::MirrorReplayDeterminism,
                    step,
                    1,
                    242,
                ));
            }
            let bad = build_invisible_control_probe(op.seed_mix);
            if UndirectedFragment::parse_bytes(bad.as_bytes())
                != Err(ShadowSearchError::InvalidFragmentInput)
            {
                return Err(violation(
                    InvariantCheckKind::FailClosedConfinement,
                    step,
                    1,
                    345,
                ));
            }
        }
        ChaosOpKind::ZeroIqrSpike => {
            let (series, spike) = build_zero_iqr_spike_series(op.seed_mix);
            let summary = compute_tukey_summary(&series);
            if summary.classify(series[0]) != TukeyClassification::InFence
                || summary.classify(series[0].saturating_add(1))
                    != TukeyClassification::ZeroIqrGuarded
                || summary.classify(spike) != TukeyClassification::HighOutlier
            {
                return Err(violation(
                    InvariantCheckKind::MirrorReplayDeterminism,
                    step,
                    1,
                    243,
                ));
            }
        }
        ChaosOpKind::SectorRebalanceCycle => {
            let interior_lacuna = ObservationSignal::interior(1, 112)
                .classify(ExpansionPolicy::DEFAULT.eps_interior_q7)
                .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 244))?
                .0;
            let mut stree = PublicSectorTree::new();
            let mut flog = PublicFoldLog::new();
            for i in 0..10u32 {
                let dig = ((op.seed_mix as u32) ^ i.wrapping_mul(0x9E37_79B9)) | 1;
                let (coord, _) = stree.insert_or_evict_oldest(SectorEntry::from_digest(
                    dig,
                    u32::from(op.cost_a) + i,
                    interior_lacuna,
                    i + 1,
                ));
                flog.push(FoldRecord {
                    turn_seq: i + 1,
                    sector_coord: coord,
                    branch_tag: dig,
                    lacuna: interior_lacuna,
                    effective_cost: u32::from(op.cost_a) + i,
                    friction_q7: 0,
                    confidence_q7: 112,
                    dominated_count: 0,
                });
            }
            let _ = stree.rebalance_out_of_execution();
            if stree.in_execution_view().active_leaves() == 0 || flog.len() != 10 {
                return Err(violation(
                    InvariantCheckKind::MirrorReplayDeterminism,
                    step,
                    1,
                    244,
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

fn build_board_request(op: &ChaosOp, now_sec: u64) -> CompositeTurnRequest {
    let stage =
        ShadowAblationStage::from_code(op.ablation_code).unwrap_or(ShadowAblationStage::PureShadow);
    let mut b0 = CompositeBranchInput::interior(u32::from(op.cost_a));
    b0.conflict_q7 = op.conflict_q7;
    b0.external_score = ExternalScoreSlot {
        delta_cost: i32::from(op.external_delta),
        confidence_q7: 112,
        signal_tag: 1,
    };
    let b1 = CompositeBranchInput::interior(u32::from(op.cost_b));
    let mut req = CompositeTurnRequest {
        ablation: Some(stage),
        locality_sig: ((op.seed_mix as u32) | 1) ^ 0x4455,
        root_base_cost: u32::from(op.cost_a),
        root_conflict_q7: op.conflict_q7 / 2,
        depth1_branches: [Some(b0), Some(b1), None, None],
        depth2_branches: [
            Some(CompositeBranchInput::interior(u32::from(op.cost_a) / 2 + 1)),
            None,
            None,
            None,
        ],
        commit_runtime: true,
        now_unix_sec: now_sec,
        ..CompositeTurnRequest::default()
    };
    if op.kind == ChaosOpKind::MultilingualCrlfFragment {
        let (lf, _) = build_multilingual_crlf_pair(op.seed_mix);
        req.anchor_fragment = UndirectedFragment::parse_bytes(lf.as_bytes()).ok();
        req.pull_fragment = UndirectedFragment::parse_bytes(lf.as_bytes()).ok();
    }
    if op.kind == ChaosOpKind::RequiredGuardVeto {
        req.ablation = Some(ShadowAblationStage::SingleStepExpand);
        let mut vetoed = CompositeBranchInput::interior(8);
        vetoed.is_vetoed = true;
        req.depth1_branches = [Some(vetoed), Some(vetoed), None, None];
        req.depth2_branches = [None; 4];
    }
    req
}

/// Built-in Target 2: `ShadowCompositeBoard` 6-stage ablation, lane mediation, `Sector` folding,
/// Box-Pareto, NDJSON audit, `0x0403` mirror replay, and paired-world `Confined` 0-bit NI.
pub struct ShadowBoardTarget {
    blueprint: GraphBlueprint,
}

impl ShadowBoardTarget {
    /// Compiles the built-in dual-zone `.lmnk` blueprint once for repeated seeded runs.
    #[must_use]
    pub fn new() -> Self {
        let blueprint = compile_chaos_blueprint().unwrap_or(GraphBlueprint {
            spaces: Vec::new(),
            cross_links: Vec::new(),
        });
        Self { blueprint }
    }
}

impl Default for ShadowBoardTarget {
    fn default() -> Self {
        Self::new()
    }
}

impl VerifyTargetPort for ShadowBoardTarget {
    fn target_kind(&self) -> ChaosTargetKind {
        ChaosTargetKind::ShadowBoard
    }

    fn evaluate_schedule(&self, _seed: u64, ops: &[ChaosOp]) -> Result<(), ChaosViolation> {
        let rt_a = new_chaos_runtime(&self.blueprint)
            .ok_or_else(|| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 1, 250))?;
        let rt_b = new_chaos_runtime(&self.blueprint)
            .ok_or_else(|| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 1, 250))?;
        let mut conf_rt_b = new_chaos_runtime(&self.blueprint)
            .ok_or_else(|| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 1, 250))?;

        let mut board_a =
            ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, ShadowAblationStage::PureShadow)
                .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 1, 251))?
                .with_runtime(rt_a, PUBLIC_BRANCH_ID)
                .with_cold_sink(Box::new(MemoryTelemetrySink::new(256)));
        let mut board_b =
            ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, ShadowAblationStage::PureShadow)
                .map_err(|_| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 1, 251))?
                .with_runtime(rt_b, PUBLIC_BRANCH_ID)
                .with_cold_sink(Box::new(MemoryTelemetrySink::new(256)));

        let mut now_sec = 1_700_000_060u64;
        for op in ops {
            now_sec = now_sec.saturating_add(15);
            let step = u64::from(op.step_index);
            check_pure_shadow_helpers(op)?;
            match op.kind {
                ChaosOpKind::SyntheticConfinedIntervention => {
                    run_synthetic_confined_intervention(Some(&mut conf_rt_b), op, now_sec)?;
                }
                ChaosOpKind::EmptyScopeReject => {
                    if let Some(mut check_rt) = new_chaos_runtime(&self.blueprint) {
                        check_empty_scope_fail_closed(&mut check_rt, op, now_sec)?;
                    }
                }
                ChaosOpKind::DenseDenyOverflow => {
                    let (deny_txt, hit_word) = build_dense_deny_probe(op.seed_mix);
                    let req = CompositeTurnRequest {
                        ablation: Some(ShadowAblationStage::FramePartition),
                        deny_fragment: UndirectedFragment::parse_bytes(deny_txt.as_bytes()).ok(),
                        pull_fragment: UndirectedFragment::parse_bytes(hit_word.as_bytes()).ok(),
                        commit_runtime: true,
                        now_unix_sec: now_sec,
                        ..CompositeTurnRequest::default()
                    };
                    let snap_before = board_a.state_snapshot();
                    let ra = board_a.step_public(&req, &NullContextProvider);
                    let rb = board_b.step_public(&req, &NullContextProvider);
                    if ra != Err(KitError::Shadow(ShadowSearchError::MediationUnsatisfiable))
                        || rb != Err(KitError::Shadow(ShadowSearchError::MediationUnsatisfiable))
                        || board_a.state_snapshot() != snap_before
                    {
                        return Err(violation(
                            InvariantCheckKind::FailClosedConfinement,
                            step,
                            1,
                            346,
                        ));
                    }
                }
                _ => {
                    let req = build_board_request(op, now_sec);
                    let out_a = board_a
                        .step_public(&req, &NullContextProvider)
                        .map_err(|_| {
                            violation(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 252)
                        })?;
                    let out_b = board_b
                        .step_public(&req, &NullContextProvider)
                        .map_err(|_| {
                            violation(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 252)
                        })?;
                    if out_a != out_b {
                        return Err(violation(
                            InvariantCheckKind::ZeroBitNonInterference,
                            step,
                            1,
                            105,
                        ));
                    }
                    if op.kind == ChaosOpKind::RequiredGuardVeto && out_a.runtime_committed {
                        return Err(violation(
                            InvariantCheckKind::FailClosedConfinement,
                            step,
                            1,
                            301,
                        ));
                    }
                }
            }
        }

        if board_a.state_snapshot() != board_b.state_snapshot() {
            return Err(violation(
                InvariantCheckKind::ZeroBitNonInterference,
                0,
                1,
                106,
            ));
        }

        let mut buf_a = vec![liminika_shadow::PublicShadowTelemetryEvent::zeroed(); 64];
        let mut buf_b = vec![liminika_shadow::PublicShadowTelemetryEvent::zeroed(); 64];
        let len_a = board_a.telemetry_ring().copy_ordered_snapshot(&mut buf_a);
        let len_b = board_b.telemetry_ring().copy_ordered_snapshot(&mut buf_b);
        if len_a != len_b || buf_a[..len_a] != buf_b[..len_b] {
            return Err(violation(
                InvariantCheckKind::ZeroBitNonInterference,
                0,
                1,
                107,
            ));
        }
        for ev in &buf_a[..len_a] {
            let line = crate::shadow_board::format_telemetry_event_ndjson(ev);
            if contains_synthetic_canary(&line) {
                return Err(violation(
                    InvariantCheckKind::ZeroBitNonInterference,
                    ev.step_seq,
                    1,
                    101,
                ));
            }
            if find_host_path_fragment(&line).is_some() {
                return Err(violation(
                    InvariantCheckKind::FailClosedConfinement,
                    ev.step_seq,
                    1,
                    303,
                ));
            }
        }

        if let (Some(rt_a), Some(rt_b)) = (board_a.runtime(), board_b.runtime()) {
            verify_paired_runtime_mirror_and_ni(&self.blueprint, rt_a, rt_b)?;
        }
        Ok(())
    }
}
