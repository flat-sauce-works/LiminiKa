// name: apps/liminika/kit/src/shadow/verify/targets.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Built-in WASM-compatible Target 1 ([`RuntimeMirrorTarget`]) and shared conformance helpers for
//! conformance verification:
//! - Dual-zone `Runtime` paired-world 0-bit NI, `0x0403` Level-1 mirror replay, independent `Lv.0`
//!   evaluation cross-check, and fail-closed veto/empty-scope boundaries.
//! - Shared chunk-invariant WASM digest cipher, multi-radix canary detector, and `SharedMemorySink`
//!   used by [`crate::shadow::verify::ShadowBoardTarget`] and
//!   [`crate::shadow::verify::GatewayMemoryTarget`].

use std::sync::{Arc, Mutex};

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
    ConfinedFoldLog, ConfinedSectorTree, ConfinedShadowTree, ExpansionPolicy, ExternalScoreSlot,
    FoldRecord, LocalFrameSpec, NodeId, NullContextProvider, ObservationSignal, ProbeOp,
    ProbeOpKind, PublicShadowTree, SYNTHETIC_CONFINED_CANARY_ASCII, SYNTHETIC_CONFINED_CANARY_TAG,
    SectorCoord, SectorEntry, ShadowBridgeError, TelemetryHeadroomInput, commit_confined_frontier,
    commit_public_frontier, derive_expansion_budget,
};
use liminika_spec::parse_and_validate_lmnk;

use crate::error::KitError;
use crate::shadow::telemetry::{ColdTelemetrySink, MemoryNdjsonTelemetrySink};
use crate::shadow::verify::{
    InvariantCheckKind, VerifyDivergenceCell, VerifyHitCounts, VerifyTargetKind, VerifyTargetPort,
    VerifyViolation,
};

const VERIFY_DUAL_ZONE_BLUEPRINT: &str = r#"// name: verify_conformance_dual_zone.lmnk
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

/// Shared WASM-compatible [`ColdTelemetrySink`] wrapper allowing paired-world verification targets
/// to inspect every NDJSON line emitted to a board's cold sink.
#[derive(Clone)]
pub(super) struct SharedMemorySink(Arc<Mutex<MemoryNdjsonTelemetrySink>>);

impl SharedMemorySink {
    pub(super) fn new(cap: usize) -> Self {
        Self(Arc::new(Mutex::new(MemoryNdjsonTelemetrySink::new(cap))))
    }

    pub(super) fn snapshot_lines(&self) -> Vec<String> {
        self.0
            .lock()
            .map(|guard| guard.snapshot_lines())
            .unwrap_or_default()
    }
}

impl ColdTelemetrySink for SharedMemorySink {
    fn check_capacity(&self, line_bytes: usize) -> Result<(), KitError> {
        self.0
            .lock()
            .map_err(|_| KitError::Io(std::io::ErrorKind::Other))?
            .check_capacity(line_bytes)
    }

    fn emit_ndjson_line(&mut self, line: &str) -> Result<(), KitError> {
        self.0
            .lock()
            .map_err(|_| KitError::Io(std::io::ErrorKind::Other))?
            .emit_ndjson_line(line)
    }

    fn flush(&mut self) -> Result<(), KitError> {
        self.0
            .lock()
            .map_err(|_| KitError::Io(std::io::ErrorKind::Other))?
            .flush()
    }
}

#[cfg(not(feature = "native"))]
struct WasmInMemoryDigestCipher;

#[cfg(not(feature = "native"))]
impl StateSealCipher for WasmInMemoryDigestCipher {
    fn digest(&self, algo: HashAlgorithm, data: &[u8]) -> [u8; 32] {
        self.digest_chunks(algo, &[data])
    }

    fn digest_chunks(&self, _alg: HashAlgorithm, chunks: &[&[u8]]) -> [u8; 32] {
        // Pure streaming byte-fold over the concatenated chunk stream so `digest_chunks(&[a, b])`
        // matches `digest(&[a, b].concat())` identically to BLAKE3.
        let mut out = [0u8; 32];
        for (lane, dst) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let mut h = 0x517C_C1B7_2722_0A95u64.wrapping_add((lane as u64).wrapping_mul(0x9E37));
            for c in chunks {
                for &b in *c {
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

pub(super) fn level1_cipher() -> &'static dyn StateSealCipher {
    #[cfg(feature = "native")]
    {
        &liminika_platform_crypto::AuditedCryptoProvider
    }
    #[cfg(not(feature = "native"))]
    {
        &WasmInMemoryDigestCipher
    }
}

pub(super) fn compile_conformance_blueprint() -> Option<GraphBlueprint> {
    let ast = parse_and_validate_lmnk(VERIFY_DUAL_ZONE_BLUEPRINT).ok()?;
    compile_spec_to_blueprint(
        &ast,
        "verify_conformance_dual_zone.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .ok()
}

pub(super) fn new_conformance_runtime(bp: &GraphBlueprint) -> Option<Runtime> {
    Runtime::new(
        bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::new(60),
        WallClockSec::new(1_700_000_000),
    )
    .ok()
}

pub(super) fn violation(
    invariant: InvariantCheckKind,
    step_index: u64,
    space_id: u32,
    failure_code: u16,
) -> VerifyViolation {
    VerifyViolation {
        invariant,
        divergence: VerifyDivergenceCell::synthetic(step_index, space_id, failure_code),
    }
}

fn contains_ascii_ci(haystack: &str, needle_lower: &[u8]) -> bool {
    let hb = haystack.as_bytes();
    if needle_lower.is_empty() || hb.len() < needle_lower.len() {
        return false;
    }
    hb.windows(needle_lower.len()).any(|w| {
        w.iter()
            .zip(needle_lower.iter())
            .all(|(&a, &b)| a.to_ascii_lowercase() == b)
    })
}

/// Detects synthetic canary leakage across ASCII marker, decimal tag (`1513918951`), and
/// case-insensitive hexadecimal tag representations (`5a3c91e7` / `5a3c_91e7`).
pub(crate) fn contains_synthetic_canary(text: &str) -> bool {
    text.contains(SYNTHETIC_CONFINED_CANARY_ASCII)
        || text.contains("1513918951")
        || contains_ascii_ci(text, b"5a3c91e7")
        || contains_ascii_ci(text, b"5a3c_91e7")
}

/// Constructs a valid `Confined` root [`LocalFrameSpec`] targeting `CONFINED_BRANCH_ID`'s active
/// port mask (`0b0001`) tagged with [`SYNTHETIC_CONFINED_CANARY_TAG`].
pub(super) fn synthetic_confined_root_spec(op: &ProbeOp) -> LocalFrameSpec {
    LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 0b0001,
            read: 0b0001,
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
    }
}

pub(super) fn run_synthetic_confined_intervention(
    rt: &mut Runtime,
    op: &ProbeOp,
    now_sec: u64,
    hits: &mut VerifyHitCounts,
) -> Result<(), VerifyViolation> {
    let step = u64::from(op.step_index);
    let conf_budget = derive_expansion_budget(
        &ExpansionPolicy::DEFAULT,
        TelemetryHeadroomInput::UNOBSERVED,
        true,
    )
    .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, step, 2, 310))?;

    let root = synthetic_confined_root_spec(op);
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

    let tel = StaticTelemetrySource::new([2_048, 2_048]);
    let mut hop = StepBudget::new(op.hop_budget.max(1));
    let out = commit_confined_frontier(
        rt,
        &frontier,
        &[CONFINED_BRANCH_ID],
        &tel,
        &mut hop,
        WallClockSec::new(now_sec),
        None,
    )
    .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, step, 2, 313))?;
    if out.lifecycle() != TxLifecycleState::Active {
        return Err(violation(
            InvariantCheckKind::FailClosedConfinement,
            step,
            2,
            316,
        ));
    }
    hits.shared_confined_interventions = hits.shared_confined_interventions.saturating_add(1);
    Ok(())
}

pub(super) fn check_empty_scope_fail_closed(
    rt: &mut Runtime,
    op: &ProbeOp,
    now_sec: u64,
    hits: &mut VerifyHitCounts,
) -> Result<(), VerifyViolation> {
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
        Err(ShadowBridgeError::EmptyCandidateScope) => {
            hits.fail_closed_veto_checks = hits.fail_closed_veto_checks.saturating_add(1);
            Ok(())
        }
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
    op: &ProbeOp,
    now_sec: u64,
    hits: &mut VerifyHitCounts,
) -> Result<(), VerifyViolation> {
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
    let out = commit_public_frontier(
        rt,
        &frontier,
        &[PUBLIC_BRANCH_ID],
        &tel,
        &mut hop,
        WallClockSec::new(now_sec),
        None,
    )
    .map_err(|_| violation(InvariantCheckKind::FailClosedConfinement, step, 1, 334))?;
    if out.lifecycle != TxLifecycleState::Disabled
        || out.verdict.selected_slot().is_some()
        || out.verdict.status().code() != 3
        || out.verdict.outcome_lacuna().code() != 3
        || out.verdict.why_rejected_mask() == 0
    {
        return Err(violation(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            301,
        ));
    }
    hits.fail_closed_veto_checks = hits.fail_closed_veto_checks.saturating_add(1);
    Ok(())
}

fn run_public_shadow_commit_with_lv0_check(
    rt: &mut Runtime,
    op: &ProbeOp,
    now_sec: u64,
    hits: &mut VerifyHitCounts,
) -> Result<(), VerifyViolation> {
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
    hits.lv0_reference_checks = hits.lv0_reference_checks.saturating_add(1);
    Ok(())
}

pub(super) fn verify_paired_runtime_mirror_and_ni(
    bp: &GraphBlueprint,
    rt_a: &Runtime,
    rt_b: &Runtime,
    hits: &mut VerifyHitCounts,
) -> Result<(), VerifyViolation> {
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
    // Compare both Worlds' raw trace bundles BEFORE checking emptiness so a confined-only leak
    // into World B's public ingress/records is never masked by World A being empty.
    if bundle_a.base.records != bundle_b.base.records
        || bundle_a.base.ingress != bundle_b.base.ingress
        || bundle_a.shadow_ingress != bundle_b.shadow_ingress
    {
        return Err(violation(
            InvariantCheckKind::ZeroBitNonInterference,
            0,
            1,
            104,
        ));
    }
    if bundle_a.base.ingress.is_empty() && bundle_b.base.ingress.is_empty() {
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
            || VerifyDivergenceCell::synthetic(0, 1, 201),
            |c| VerifyDivergenceCell::from_first_divergence_cell(c, 201),
        );
        return Err(VerifyViolation {
            invariant: InvariantCheckKind::MirrorReplayDeterminism,
            divergence: cell,
        });
    }
    hits.non_empty_level1_replays = hits.non_empty_level1_replays.saturating_add(1);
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
        let blueprint = compile_conformance_blueprint().unwrap_or(GraphBlueprint {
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
    fn target_kind(&self) -> VerifyTargetKind {
        VerifyTargetKind::Runtime
    }

    fn evaluate_schedule(&self, seed: u64, ops: &[ProbeOp]) -> Result<(), VerifyViolation> {
        let mut local_hits = VerifyHitCounts::default();
        self.evaluate_schedule_with_hits(seed, ops, &mut local_hits)
    }

    fn evaluate_schedule_with_hits(
        &self,
        _seed: u64,
        ops: &[ProbeOp],
        hits: &mut VerifyHitCounts,
    ) -> Result<(), VerifyViolation> {
        let mut rt_a = new_conformance_runtime(&self.blueprint)
            .ok_or_else(|| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 0, 200))?;
        let mut rt_b = new_conformance_runtime(&self.blueprint)
            .ok_or_else(|| violation(InvariantCheckKind::MirrorReplayDeterminism, 0, 0, 200))?;

        let mut now_sec = 1_700_000_060u64;
        let mut saw_public_commit = false;
        let mut saw_confined_op = false;
        let before_confined = hits.shared_confined_interventions;
        let before_replays = hits.non_empty_level1_replays;

        for op in ops {
            now_sec = now_sec.saturating_add(15);
            match op.kind {
                ProbeOpKind::PublicShadowCommit
                | ProbeOpKind::DenseDenyOverflow
                | ProbeOpKind::MultilingualCrlfFragment
                | ProbeOpKind::ZeroIqrSpike
                | ProbeOpKind::SectorRebalanceCycle
                | ProbeOpKind::PreBodyRejectProbe => {
                    saw_public_commit = true;
                    run_public_shadow_commit_with_lv0_check(&mut rt_a, op, now_sec, hits)?;
                    let mut scratch = VerifyHitCounts::default();
                    run_public_shadow_commit_with_lv0_check(&mut rt_b, op, now_sec, &mut scratch)?;
                }
                ProbeOpKind::RequiredGuardVeto => {
                    check_required_guard_veto_fail_closed(&mut rt_a, op, now_sec, hits)?;
                    let mut scratch = VerifyHitCounts::default();
                    check_required_guard_veto_fail_closed(&mut rt_b, op, now_sec, &mut scratch)?;
                }
                ProbeOpKind::EmptyScopeReject => {
                    check_empty_scope_fail_closed(&mut rt_a, op, now_sec, hits)?;
                    let mut scratch = VerifyHitCounts::default();
                    check_empty_scope_fail_closed(&mut rt_b, op, now_sec, &mut scratch)?;
                }
                ProbeOpKind::SyntheticConfinedIntervention => {
                    saw_confined_op = true;
                    run_synthetic_confined_intervention(&mut rt_b, op, now_sec, hits)?;
                }
                _ => {}
            }
        }

        if saw_confined_op && hits.shared_confined_interventions == before_confined {
            return Err(violation(
                InvariantCheckKind::ZeroBitNonInterference,
                0,
                2,
                109,
            ));
        }

        verify_paired_runtime_mirror_and_ni(&self.blueprint, &rt_a, &rt_b, hits)?;
        if saw_public_commit && hits.non_empty_level1_replays == before_replays {
            return Err(violation(
                InvariantCheckKind::MirrorReplayDeterminism,
                0,
                1,
                223,
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_canary_detector_matches_ascii_decimal_and_case_insensitive_hex() {
        assert!(contains_synthetic_canary(SYNTHETIC_CONFINED_CANARY_ASCII));
        assert!(contains_synthetic_canary(
            "{\"winner_branch_tag\":1513918951}"
        ));
        assert!(contains_synthetic_canary("tag=0x5A3C91E7"));
        assert!(contains_synthetic_canary("tag=0x5a3c_91e7"));
        assert!(!contains_synthetic_canary("{\"winner_branch_tag\":42}"));
    }

    #[cfg(not(feature = "native"))]
    #[test]
    fn wasm_digest_cipher_is_chunk_boundary_invariant() {
        let cipher = WasmInMemoryDigestCipher;
        let full = b"abcdef0123456789";
        let d_one = cipher.digest(HashAlgorithm::Blake3, full);
        let d_split = cipher.digest_chunks(HashAlgorithm::Blake3, &[b"abc", b"def0123", b"456789"]);
        assert_eq!(d_one, d_split);
    }
}
