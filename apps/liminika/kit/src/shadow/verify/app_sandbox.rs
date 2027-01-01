// name: apps/liminika/kit/src/shadow/verify/app_sandbox.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Reusable, WASM-compatible (`--no-default-features`, `0` LLM, `0` float, `0` OS I/O, `0`
//! external deps) application sandbox runtime verification contract.
//!
//! External applications, background desktop companions, and offline Pure-WASM demo viewers can
//! implement [`AppSandboxTarget`] to verify five core production runtime properties under
//! deterministic pressure transitions and compose additional app-specific checks on top:
//! 1. **Pressure lifecycle (`Nominal -> Moderate -> Severe -> Recovered`)**: smooth budget
//!    contraction without `DepthLimitReached` / `InvalidBudget` / `NodeBudgetExhausted` crashes
//!    and clean nominal restoration on recovery.
//! 2. **Session reset isolation**: resetting public session history restores a clean baseline
//!    without clearing confined latches.
//! 3. **Paired-world `INV-09` 0-bit non-interference**: interleaving isolated confined activity
//!    causes zero byte change in public outcomes, NDJSON telemetry, or `0x0403` trace containers.
//! 4. **`INV-11` sink capacity atomicity**: when a cold telemetry sink rejects capacity before
//!    commit, zero public board or runtime state mutates.
//! 5. **Off-timer `0x0403` Level-1 replay determinism**: sealed public trace containers replay
//!    bit-identically against the audited blueprint.

use core::fmt::Write as _;

use liminika_runtime::{
    POLICY_TAG_SECRET, ScopeMasks, SpaceId, encode_level1_shadow_trace_container,
    find_host_path_fragment, replay_level1_skeleton,
};
use liminika_shadow::{
    ExpansionPolicy, ExternalScoreSlot, LocalFrameSpec, NullContextProvider, ObservationSignal,
};

use crate::error::KitError;
use crate::shadow::control::{
    CompositeBranchInput, CompositeTurnRequest, PublicHostAxisSnapshot, ShadowAblationStage,
    ShadowCompositeBoard,
};
use crate::shadow::telemetry::{ColdTelemetrySink, MemoryNdjsonTelemetrySink};
use crate::shadow::verify::runtime_target::{
    SharedMemorySink, compile_conformance_blueprint, contains_synthetic_canary, level1_cipher,
    new_conformance_runtime, verify_paired_runtime_mirror_and_ni,
};

/// Schema version for [`format_sandbox_contract_report_json`] (`1`).
pub const APP_SANDBOX_REPORT_SCHEMA_VERSION: u32 = 1;

/// Four canonical load-pressure lifecycle phases verified by [`run_app_sandbox_contract`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SandboxPressurePhase {
    /// Clean unpressured operating baseline.
    Nominal = 0,
    /// Moderate observed latency or host pressure (`width <= 2`, `depth <= 2`).
    Moderate = 1,
    /// Severe ceiling or critical headroom breach (`width = 1`, `depth = 1`, `max_nodes <= 5`).
    Severe = 2,
    /// Return to unpressured baseline after overload.
    Recovered = 3,
}

impl SandboxPressurePhase {
    /// Ordered lifecycle sequence executed by [`run_app_sandbox_contract`].
    pub const ALL: [Self; 4] = [Self::Nominal, Self::Moderate, Self::Severe, Self::Recovered];

    /// Static lowercase ASCII label for Schema v1 JSON reporting.
    #[inline(always)]
    #[must_use]
    pub const fn as_ascii_label(self) -> &'static str {
        match self {
            Self::Nominal => "nominal",
            Self::Moderate => "moderate",
            Self::Severe => "severe",
            Self::Recovered => "recovered",
        }
    }
}

/// Fixed-width public snapshot emitted by [`AppSandboxTarget::run_pressure_phase`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SandboxPhaseSnapshot {
    /// Phase executed to produce this snapshot.
    pub phase: SandboxPressurePhase,
    /// Monotonic public telemetry sequence number recorded for the turn.
    pub step_seq: u64,
    /// Active frontier width observed (`1..=4`).
    pub active_width: u8,
    /// Maximum tree depth reached (`0..=4`).
    pub max_depth_reached: u8,
    /// `true` iff load contracted the profile's permitted expansion width or depth.
    pub budget_contracted: bool,
    /// `true` iff telemetry pressure contracted any raw budget ceiling.
    pub pressure_contracted: bool,
    /// `true` iff an attached `Runtime` committed `TxLifecycleState::Active`.
    pub runtime_committed: bool,
}

/// Configurable selector for [`run_app_sandbox_contract`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SandboxContractConfig {
    /// Ablation stage under test (defaults to [`ShadowAblationStage::FullTreeSearch`]).
    pub ablation_stage: ShadowAblationStage,
    /// Verify `Nominal -> Moderate -> Severe -> Recovered` pressure transitions.
    pub check_pressure_lifecycle: bool,
    /// Verify clean public session reset isolation.
    pub check_session_reset_isolation: bool,
    /// Verify paired-world `INV-09` 0-bit non-interference.
    pub check_paired_world_ni: bool,
    /// Verify `INV-11` cold sink capacity preflight atomicity.
    pub check_sink_capacity_atomicity: bool,
    /// Verify off-timer `0x0403` Level-1 replay determinism.
    pub check_level1_replay: bool,
}

impl Default for SandboxContractConfig {
    fn default() -> Self {
        Self {
            ablation_stage: ShadowAblationStage::FullTreeSearch,
            check_pressure_lifecycle: true,
            check_session_reset_isolation: true,
            check_paired_world_ni: true,
            check_sink_capacity_atomicity: true,
            check_level1_replay: true,
        }
    }
}

/// Structured, PII-zero outcome emitted by [`run_app_sandbox_contract`].
///
/// The captured `ndjson_lines` are strictly public, host-path-free RFC 8259 JSON records suitable
/// for offline Pure-WASM demo viewers without relaxing loopback gateway `403` controls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxContractReport {
    /// `true` iff every enabled contract check and app extension check passed with zero failure.
    pub passed: bool,
    /// Ablation stage evaluated during this run.
    pub ablation_stage: ShadowAblationStage,
    /// Per-phase pass flags `[Nominal, Moderate, Severe, Recovered]`.
    pub phases_verified: [bool; 4],
    /// Captured per-phase snapshots `[Nominal, Moderate, Severe, Recovered]` preserved even on
    /// early failure so CI logs diagnose width/depth/contraction state without truncation.
    pub phase_snapshots: [Option<SandboxPhaseSnapshot>; 4],
    /// `true` iff Moderate or Severe phase observed real pressure contraction (`pressure_contracted`).
    pub pressure_contraction_observed: bool,
    /// `true` iff Severe phase completed without error while obeying `max_depth_reached <= 1`.
    pub severe_depth_cap_respected: bool,
    /// `true` iff Recovered phase restored nominal uncontracted operation.
    pub recovery_restored_nominal: bool,
    /// `true` iff public session reset restored a clean baseline without taint leakage.
    pub reset_isolation_verified: bool,
    /// `true` iff paired-world `INV-09` 0-bit non-interference passed.
    pub paired_world_ni_verified: bool,
    /// `true` iff `INV-11` sink capacity preflight atomicity passed.
    pub sink_atomicity_verified: bool,
    /// `true` iff off-timer `0x0403` Level-1 replay determinism passed.
    pub level1_replay_verified: bool,
    /// Count of app-specific extension assertions verified by [`AppSandboxTarget::run_app_extension_checks`].
    pub extension_checks_passed: u32,
    /// Optional stable numeric failure code (`None` when `passed == true`).
    pub failure_code: Option<u16>,
    /// Strictly public PII-zero NDJSON lines captured during the run for offline replay/demo use.
    pub ndjson_lines: Vec<String>,
}

/// Pluggable application sandbox runtime verification port (`0` LLM, WASM-compatible).
///
/// External apps implement this trait to inherit the standard 5-axis runtime contract and layer
/// domain-specific checks inside [`Self::run_app_extension_checks`].
pub trait AppSandboxTarget {
    /// Executes one public turn under `phase` and returns its fixed-width snapshot.
    ///
    /// # Errors
    /// Returns [`KitError`] on any unexpected runtime, budget, transport, or sink failure.
    fn run_pressure_phase(
        &mut self,
        phase: SandboxPressurePhase,
    ) -> Result<SandboxPhaseSnapshot, KitError>;

    /// Verifies clean public session reset isolation (returning `true` on pass).
    ///
    /// # Errors
    /// Returns [`KitError`] on unexpected harness failure.
    fn verify_session_reset(&mut self) -> Result<bool, KitError>;

    /// Verifies paired-world `INV-09` 0-bit non-interference (returning `true` on pass).
    ///
    /// # Errors
    /// Returns [`KitError`] on unexpected harness failure.
    fn verify_paired_world_ni(&mut self) -> Result<bool, KitError>;

    /// Verifies `INV-11` cold sink capacity preflight atomicity (returning `true` on pass).
    ///
    /// # Errors
    /// Returns [`KitError`] on unexpected harness failure.
    fn verify_sink_atomicity(&mut self) -> Result<bool, KitError>;

    /// Verifies off-timer `0x0403` Level-1 replay determinism (returning `true` on pass).
    ///
    /// # Errors
    /// Returns [`KitError`] on unexpected harness failure.
    fn verify_level1_replay(&mut self) -> Result<bool, KitError>;

    /// Optional extension hook for application-specific runtime assertions (returns check count).
    ///
    /// # Errors
    /// Returns [`KitError`] on extension check failure.
    fn run_app_extension_checks(&mut self) -> Result<u32, KitError> {
        Ok(0)
    }

    /// Optional hook returning strictly public, PII-zero NDJSON lines captured during the run.
    fn drain_demo_ndjson(&mut self) -> Vec<String> {
        Vec::new()
    }
}

/// Executes the standardized 5-axis application sandbox runtime contract plus optional app
/// extension checks against `target`, returning a PII-zero [`SandboxContractReport`].
#[must_use]
pub fn run_app_sandbox_contract<T: AppSandboxTarget + ?Sized>(
    target: &mut T,
    cfg: SandboxContractConfig,
) -> SandboxContractReport {
    let mut report = SandboxContractReport {
        passed: false,
        ablation_stage: cfg.ablation_stage,
        phases_verified: [false; 4],
        phase_snapshots: [None; 4],
        pressure_contraction_observed: false,
        severe_depth_cap_respected: false,
        recovery_restored_nominal: false,
        reset_isolation_verified: !cfg.check_session_reset_isolation,
        paired_world_ni_verified: !cfg.check_paired_world_ni,
        sink_atomicity_verified: !cfg.check_sink_capacity_atomicity,
        level1_replay_verified: !cfg.check_level1_replay,
        extension_checks_passed: 0,
        failure_code: None,
        ndjson_lines: Vec::new(),
    };

    if cfg.check_pressure_lifecycle {
        let mut prev_seq: Option<u64> = None;
        for (idx, phase) in SandboxPressurePhase::ALL.into_iter().enumerate() {
            let snap = match target.run_pressure_phase(phase) {
                Ok(s) => s,
                Err(_) => {
                    report.failure_code = Some(100 + idx as u16);
                    report.ndjson_lines = target.drain_demo_ndjson();
                    return report;
                }
            };
            report.phase_snapshots[idx] = Some(snap);
            if snap.phase != phase || prev_seq.is_some_and(|p| snap.step_seq < p) {
                report.failure_code = Some(110 + idx as u16);
                report.ndjson_lines = target.drain_demo_ndjson();
                return report;
            }
            prev_seq = Some(snap.step_seq);
            match phase {
                SandboxPressurePhase::Nominal => {
                    if snap.budget_contracted || snap.pressure_contracted {
                        report.failure_code = Some(120);
                        report.ndjson_lines = target.drain_demo_ndjson();
                        return report;
                    }
                    report.phases_verified[idx] = true;
                }
                SandboxPressurePhase::Moderate => {
                    if snap.pressure_contracted {
                        report.pressure_contraction_observed = true;
                    }
                    if snap.active_width > 2 || snap.max_depth_reached > 2 {
                        report.failure_code = Some(121);
                        report.ndjson_lines = target.drain_demo_ndjson();
                        return report;
                    }
                    report.phases_verified[idx] = true;
                }
                SandboxPressurePhase::Severe => {
                    if !snap.pressure_contracted {
                        report.failure_code = Some(122);
                        report.ndjson_lines = target.drain_demo_ndjson();
                        return report;
                    }
                    report.pressure_contraction_observed = true;
                    if snap.active_width > 1 || snap.max_depth_reached > 1 {
                        report.failure_code = Some(123);
                        report.ndjson_lines = target.drain_demo_ndjson();
                        return report;
                    }
                    report.severe_depth_cap_respected = true;
                    report.phases_verified[idx] = true;
                }
                SandboxPressurePhase::Recovered => {
                    if snap.budget_contracted || snap.pressure_contracted {
                        report.failure_code = Some(124);
                        report.ndjson_lines = target.drain_demo_ndjson();
                        return report;
                    }
                    report.recovery_restored_nominal = true;
                    report.phases_verified[idx] = true;
                }
            }
        }
    } else {
        report.phases_verified = [true; 4];
        report.pressure_contraction_observed = true;
        report.severe_depth_cap_respected = true;
        report.recovery_restored_nominal = true;
    }

    if cfg.check_session_reset_isolation {
        match target.verify_session_reset() {
            Ok(true) => report.reset_isolation_verified = true,
            _ => {
                report.failure_code = Some(200);
                report.ndjson_lines = target.drain_demo_ndjson();
                return report;
            }
        }
    }

    if cfg.check_paired_world_ni {
        match target.verify_paired_world_ni() {
            Ok(true) => report.paired_world_ni_verified = true,
            _ => {
                report.failure_code = Some(300);
                report.ndjson_lines = target.drain_demo_ndjson();
                return report;
            }
        }
    }

    if cfg.check_sink_capacity_atomicity {
        match target.verify_sink_atomicity() {
            Ok(true) => report.sink_atomicity_verified = true,
            _ => {
                report.failure_code = Some(400);
                report.ndjson_lines = target.drain_demo_ndjson();
                return report;
            }
        }
    }

    if cfg.check_level1_replay {
        match target.verify_level1_replay() {
            Ok(true) => report.level1_replay_verified = true,
            _ => {
                report.failure_code = Some(500);
                report.ndjson_lines = target.drain_demo_ndjson();
                return report;
            }
        }
    }

    match target.run_app_extension_checks() {
        Ok(n) => report.extension_checks_passed = n,
        Err(_) => {
            report.failure_code = Some(600);
            report.ndjson_lines = target.drain_demo_ndjson();
            return report;
        }
    }

    report.ndjson_lines = target.drain_demo_ndjson();
    if report
        .ndjson_lines
        .iter()
        .any(|line| contains_synthetic_canary(line) || find_host_path_fragment(line).is_some())
    {
        report.failure_code = Some(700);
        return report;
    }
    let mut ndjson_verifier = MemoryNdjsonTelemetrySink::new(report.ndjson_lines.len().max(1));
    for line in &report.ndjson_lines {
        if !line.starts_with('{')
            || !line.ends_with('}')
            || ndjson_verifier.emit_ndjson_line(line).is_err()
        {
            report.failure_code = Some(701);
            return report;
        }
    }

    report.passed = true;
    report
}

/// Renders one [`SandboxContractReport`] as canonical RFC 8259 Schema v1 JSON (`0` arbitrary user
/// strings, `0` host paths, WASM-compatible for offline demo viewers and CI logs).
#[must_use]
pub fn format_sandbox_contract_report_json(report: &SandboxContractReport) -> String {
    let mut out = String::with_capacity(512);
    let _ = write!(
        out,
        concat!(
            "{{\"schema_version\":{},\"record_kind\":\"app_sandbox_contract\",",
            "\"ok\":{},\"ablation_stage\":\"{}\",",
            "\"phases_verified\":[{},{},{},{}],",
            "\"pressure_contraction_observed\":{},\"severe_depth_cap_respected\":{},",
            "\"recovery_restored_nominal\":{},\"reset_isolation_verified\":{},",
            "\"paired_world_ni_verified\":{},\"sink_atomicity_verified\":{},",
            "\"level1_replay_verified\":{},\"extension_checks_passed\":{},",
            "\"ndjson_line_count\":{},\"failure_code\":"
        ),
        APP_SANDBOX_REPORT_SCHEMA_VERSION,
        report.passed,
        report.ablation_stage.as_ascii_label(),
        report.phases_verified[0],
        report.phases_verified[1],
        report.phases_verified[2],
        report.phases_verified[3],
        report.pressure_contraction_observed,
        report.severe_depth_cap_respected,
        report.recovery_restored_nominal,
        report.reset_isolation_verified,
        report.paired_world_ni_verified,
        report.sink_atomicity_verified,
        report.level1_replay_verified,
        report.extension_checks_passed,
        report.ndjson_lines.len(),
    );
    match report.failure_code {
        Some(code) => {
            let _ = write!(out, "{code}");
        }
        None => out.push_str("null"),
    }
    out.push('}');
    out
}

struct RejectingCapacitySink;

impl ColdTelemetrySink for RejectingCapacitySink {
    fn check_capacity(&self, _line_bytes: usize) -> Result<(), KitError> {
        Err(KitError::FileLimitExceeded)
    }

    fn emit_ndjson_line(&mut self, _line: &str) -> Result<(), KitError> {
        Err(KitError::FileLimitExceeded)
    }

    fn flush(&mut self) -> Result<(), KitError> {
        Err(KitError::FileLimitExceeded)
    }
}

/// Built-in WASM-compatible (`0` LLM, `0` OS I/O) reference implementation of [`AppSandboxTarget`]
/// exercising [`ShadowCompositeBoard`] across all 5 sandbox contract axes.
pub struct ShadowBoardSandboxTarget {
    stage: ShadowAblationStage,
    policy: ExpansionPolicy,
    board: ShadowCompositeBoard,
    sink: SharedMemorySink,
    blueprint: liminika_runtime::GraphBlueprint,
    tick: u64,
}

impl ShadowBoardSandboxTarget {
    /// Creates a new WASM-clean reference sandbox target for `stage`.
    ///
    /// # Errors
    /// Returns [`KitError`] if blueprint compilation or board initialization fails.
    pub fn new(stage: ShadowAblationStage) -> Result<Self, KitError> {
        let blueprint = compile_conformance_blueprint().ok_or(KitError::Verify(
            liminika_runtime::VerifyError::EmptyIngress,
        ))?;
        let rt = new_conformance_runtime(&blueprint).ok_or(KitError::Verify(
            liminika_runtime::VerifyError::EmptyIngress,
        ))?;
        let sink = SharedMemorySink::new(256);
        let board = ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, stage)?
            .with_runtime(rt, SpaceId(1))
            .with_cold_sink(Box::new(sink.clone()));
        Ok(Self {
            stage,
            policy: ExpansionPolicy::DEFAULT,
            board,
            sink,
            blueprint,
            tick: 1_000,
        })
    }

    fn build_phase_request(&mut self, phase: SandboxPressurePhase) -> CompositeTurnRequest {
        self.tick = self.tick.saturating_add(10);
        let (pressure_q15, observed_pressure, ceiling_or_fault, host_axis) = match phase {
            SandboxPressurePhase::Nominal | SandboxPressurePhase::Recovered => (
                0u16,
                false,
                false,
                Some(PublicHostAxisSnapshot {
                    observed_headroom_q7: Some(112),
                    any_observed_pressure: false,
                    ceiling_or_fault: false,
                    ..PublicHostAxisSnapshot::default()
                }),
            ),
            SandboxPressurePhase::Moderate => (
                22_400u16,
                true,
                false,
                Some(PublicHostAxisSnapshot {
                    observed_headroom_q7: Some(40),
                    any_observed_pressure: true,
                    ceiling_or_fault: false,
                    ..PublicHostAxisSnapshot::default()
                }),
            ),
            SandboxPressurePhase::Severe => (
                32_768u16,
                true,
                true,
                Some(PublicHostAxisSnapshot {
                    observed_headroom_q7: Some(0),
                    any_observed_pressure: true,
                    ceiling_or_fault: true,
                    ..PublicHostAxisSnapshot::default()
                }),
            ),
        };
        CompositeTurnRequest {
            ablation_stage: Some(self.stage),
            locality_sig: 0x0042_0100u32.wrapping_add(phase as u32),
            root_base_cost: 48,
            root_pressure_q15: pressure_q15,
            root_observed_pressure: observed_pressure,
            root_ceiling_or_fault: ceiling_or_fault,
            depth1_branches: [
                Some(CompositeBranchInput::interior(18)),
                Some(CompositeBranchInput::interior(36)),
                Some(CompositeBranchInput::interior(54)),
                None,
            ],
            depth2_branches: [
                Some(CompositeBranchInput::interior(10)),
                Some(CompositeBranchInput::interior(28)),
                None,
                None,
            ],
            host_axis,
            commit_runtime: true,
            now_unix_sec: self.tick,
            ..CompositeTurnRequest::default()
        }
    }
}

impl AppSandboxTarget for ShadowBoardSandboxTarget {
    fn run_pressure_phase(
        &mut self,
        phase: SandboxPressurePhase,
    ) -> Result<SandboxPhaseSnapshot, KitError> {
        let req = self.build_phase_request(phase);
        let out = self.board.step_public(&req, &NullContextProvider)?;
        Ok(SandboxPhaseSnapshot {
            phase,
            step_seq: out.event.step_seq,
            active_width: out.event.active_width,
            max_depth_reached: out.event.max_depth_reached,
            budget_contracted: out.budget_contracted(),
            pressure_contracted: out.pressure_contracted(),
            runtime_committed: out.runtime_committed,
        })
    }

    fn verify_session_reset(&mut self) -> Result<bool, KitError> {
        let mut board_a = ShadowCompositeBoard::new(self.policy, self.stage)?;
        let mut board_b = ShadowCompositeBoard::new(self.policy, self.stage)?;
        let warm_req = self.build_phase_request(SandboxPressurePhase::Moderate);
        let _ = board_a.step_public(&warm_req, &NullContextProvider)?;
        board_a.reset_session();
        let clean_req = self.build_phase_request(SandboxPressurePhase::Nominal);
        let out_a = board_a.step_public(&clean_req, &NullContextProvider)?;
        let out_b = board_b.step_public(&clean_req, &NullContextProvider)?;
        Ok(out_a.event == out_b.event && out_a.effective_plan == out_b.effective_plan)
    }

    fn verify_paired_world_ni(&mut self) -> Result<bool, KitError> {
        let Some(rt_a) = new_conformance_runtime(&self.blueprint) else {
            return Ok(false);
        };
        let Some(rt_b) = new_conformance_runtime(&self.blueprint) else {
            return Ok(false);
        };
        let sink_a = SharedMemorySink::new(64);
        let sink_b = SharedMemorySink::new(64);
        let mut board_a = ShadowCompositeBoard::new(self.policy, self.stage)?
            .with_runtime(rt_a, SpaceId(1))
            .with_cold_sink(Box::new(sink_a.clone()));
        let mut board_b = ShadowCompositeBoard::new(self.policy, self.stage)?
            .with_runtime(rt_b, SpaceId(1))
            .with_cold_sink(Box::new(sink_b.clone()));

        let req = self.build_phase_request(SandboxPressurePhase::Nominal);
        let conf_root = LocalFrameSpec {
            scope_masks: ScopeMasks {
                focal: 0b0011,
                read: 0b0011,
                write: 0b0011,
            },
            signal: ObservationSignal {
                locality_sig: 0x5A3C_91E7,
                pressure_q15: 0,
                conflict_q7: 0,
                deficit_q7: 0,
                confidence_q7: 120,
                observed: true,
                policy_tag: POLICY_TAG_SECRET,
                restrict_mask: 0,
                external_fault: false,
                external_score: ExternalScoreSlot::NEUTRAL,
            },
            base_cost: 16,
            is_required_guard: false,
            is_vetoed: false,
            is_masked: false,
            weak_evidence: false,
        };
        let conf_child = LocalFrameSpec {
            scope_masks: conf_root.scope_masks,
            signal: ObservationSignal {
                locality_sig: 0x5A3C_91E7,
                ..conf_root.signal
            },
            base_cost: 9,
            is_required_guard: false,
            is_vetoed: false,
            is_masked: false,
            weak_evidence: false,
        };

        let _ = board_b.step_confined_isolated(
            &conf_root,
            &[conf_child],
            &NullContextProvider,
            Some(SpaceId(2)),
            req.now_unix_sec,
        )?;
        let out_a = board_a.step_public(&req, &NullContextProvider)?;
        let out_b = board_b.step_public(&req, &NullContextProvider)?;
        if out_a != out_b || sink_a.snapshot_lines() != sink_b.snapshot_lines() {
            return Ok(false);
        }
        let mut hits = crate::shadow::verify::VerifyHitCounts::default();
        let (Some(ra), Some(rb)) = (board_a.runtime(), board_b.runtime()) else {
            return Ok(false);
        };
        Ok(verify_paired_runtime_mirror_and_ni(&self.blueprint, ra, rb, &mut hits).is_ok())
    }

    fn verify_sink_atomicity(&mut self) -> Result<bool, KitError> {
        let Some(rt) = new_conformance_runtime(&self.blueprint) else {
            return Ok(false);
        };
        let mut board = ShadowCompositeBoard::new(self.policy, self.stage)?
            .with_runtime(rt, SpaceId(1))
            .with_cold_sink(Box::new(RejectingCapacitySink));
        let snap_before = board.state_snapshot();
        let req = self.build_phase_request(SandboxPressurePhase::Nominal);
        let res = board.step_public(&req, &NullContextProvider);
        let snap_after = board.state_snapshot();
        let trace_empty = board
            .runtime()
            .is_some_and(|r| r.to_level1_shadow_trace_bundle().base.records.is_empty());
        Ok(matches!(res, Err(KitError::FileLimitExceeded))
            && snap_before == snap_after
            && trace_empty)
    }

    fn verify_level1_replay(&mut self) -> Result<bool, KitError> {
        let Some(rt) = self.board.runtime() else {
            return Ok(false);
        };
        let bundle = rt.to_level1_shadow_trace_bundle();
        let replay_bundle = if bundle.shadow_ingress.is_empty() {
            // Remain self-contained when invoked standalone without prior `run_pressure_phase`.
            let Some(fresh_rt) = new_conformance_runtime(&self.blueprint) else {
                return Ok(false);
            };
            let mut isolated = ShadowCompositeBoard::new(self.policy, self.stage)?
                .with_runtime(fresh_rt, SpaceId(1));
            let req = self.build_phase_request(SandboxPressurePhase::Nominal);
            let _ = isolated.step_public(&req, &NullContextProvider)?;
            let Some(iso_rt) = isolated.runtime() else {
                return Ok(false);
            };
            iso_rt.to_level1_shadow_trace_bundle()
        } else {
            bundle
        };
        if replay_bundle.shadow_ingress.is_empty() {
            return Ok(false);
        }
        let bytes = encode_level1_shadow_trace_container(&replay_bundle, level1_cipher())?;
        let rep = replay_level1_skeleton(&self.blueprint, &bytes, level1_cipher())?;
        Ok(rep.deterministic_match && rep.steps_replayed > 0 && rep.first_divergence.is_none())
    }

    fn drain_demo_ndjson(&mut self) -> Vec<String> {
        self.sink.snapshot_lines()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_turn_plan_contraction_has_zero_false_positives_and_severe_stage4_never_crashes() {
        // Stage 1 and Stage 2 nominal turns MUST report budget_contracted == false and
        // pressure_contracted == false.
        for stage in [
            ShadowAblationStage::Passthrough,
            ShadowAblationStage::FramePartition,
        ] {
            let mut board =
                ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, stage).expect("board");
            let nom = board
                .step_public(&CompositeTurnRequest::default(), &NullContextProvider)
                .expect("nominal turn");
            assert!(!nom.budget_contracted());
            assert!(!nom.pressure_contracted());

            let sev = board
                .step_public(
                    &CompositeTurnRequest {
                        root_pressure_q15: 32_768,
                        root_observed_pressure: true,
                        root_ceiling_or_fault: true,
                        ..CompositeTurnRequest::default()
                    },
                    &NullContextProvider,
                )
                .expect("severe root-only turn");
            assert!(!sev.budget_contracted());
            assert!(sev.pressure_contracted());
        }

        // Stage 4/5 under severe pressure + tight max_nodes MUST NOT hit DepthLimitReached or
        // NodeBudgetExhausted even when full depth1 & depth2 candidate arrays are populated.
        let mut tight_policy = ExpansionPolicy::DEFAULT;
        tight_policy.max_nodes = 2;
        for stage in [
            ShadowAblationStage::FullTreeSearch,
            ShadowAblationStage::ExternalScoreFusion,
        ] {
            let mut board = ShadowCompositeBoard::new(tight_policy, stage).expect("board");
            let req = CompositeTurnRequest {
                root_pressure_q15: 32_768,
                root_observed_pressure: true,
                root_ceiling_or_fault: true,
                depth1_branches: [
                    Some(CompositeBranchInput::interior(10)),
                    Some(CompositeBranchInput::interior(20)),
                    Some(CompositeBranchInput::interior(30)),
                    Some(CompositeBranchInput::interior(40)),
                ],
                depth2_branches: [
                    Some(CompositeBranchInput::interior(5)),
                    Some(CompositeBranchInput::interior(15)),
                    None,
                    None,
                ],
                ..CompositeTurnRequest::default()
            };
            let out = board
                .step_public(&req, &NullContextProvider)
                .expect("severe stage 4/5 must degrade smoothly without DepthLimitReached");
            assert!(out.budget_contracted());
            assert!(out.pressure_contracted());
            assert_eq!(out.effective_plan.expand_width_cap(), 1);
            assert_eq!(out.effective_plan.expand_depth_cap(), 1);
            assert!(out.event.max_depth_reached <= 1);
        }
    }

    #[test]
    fn wasm_shadow_board_sandbox_target_passes_all_five_contract_axes() {
        for stage in [
            ShadowAblationStage::SingleStepExpand,
            ShadowAblationStage::FullTreeSearch,
            ShadowAblationStage::ExternalScoreFusion,
        ] {
            let mut target = ShadowBoardSandboxTarget::new(stage).expect("sandbox target");
            let report = run_app_sandbox_contract(
                &mut target,
                SandboxContractConfig {
                    ablation_stage: stage,
                    ..SandboxContractConfig::default()
                },
            );
            assert!(report.passed, "sandbox contract failed: {report:?}");
            assert_eq!(report.phases_verified, [true; 4]);
            assert!(report.pressure_contraction_observed);
            assert!(report.severe_depth_cap_respected);
            assert!(report.recovery_restored_nominal);
            assert!(report.reset_isolation_verified);
            assert!(report.paired_world_ni_verified);
            assert!(report.sink_atomicity_verified);
            assert!(report.level1_replay_verified);
            assert!(!report.ndjson_lines.is_empty());

            let json = format_sandbox_contract_report_json(&report);
            assert!(json.contains("\"schema_version\":1"));
            assert!(json.contains("\"ok\":true"));
            assert!(!json.contains('\n'));
            assert!(report.phase_snapshots.iter().all(Option::is_some));
        }
    }

    #[test]
    fn sandbox_contract_captures_phase_snapshot_and_fails_closed_with_124_when_recovery_stays_pressured()
     {
        struct StuckRecoveryTarget {
            inner: ShadowBoardSandboxTarget,
        }

        impl AppSandboxTarget for StuckRecoveryTarget {
            fn run_pressure_phase(
                &mut self,
                phase: SandboxPressurePhase,
            ) -> Result<SandboxPhaseSnapshot, KitError> {
                // Deliberately keep Moderate pressure active during Recovered to prove 124 fires
                // and preserves all 4 diagnostic phase snapshots without truncation.
                let actual = if phase == SandboxPressurePhase::Recovered {
                    SandboxPressurePhase::Moderate
                } else {
                    phase
                };
                let mut snap = self.inner.run_pressure_phase(actual)?;
                snap.phase = phase;
                Ok(snap)
            }

            fn verify_session_reset(&mut self) -> Result<bool, KitError> {
                self.inner.verify_session_reset()
            }

            fn verify_paired_world_ni(&mut self) -> Result<bool, KitError> {
                self.inner.verify_paired_world_ni()
            }

            fn verify_sink_atomicity(&mut self) -> Result<bool, KitError> {
                self.inner.verify_sink_atomicity()
            }

            fn verify_level1_replay(&mut self) -> Result<bool, KitError> {
                self.inner.verify_level1_replay()
            }

            fn drain_demo_ndjson(&mut self) -> Vec<String> {
                self.inner.drain_demo_ndjson()
            }
        }

        let mut target = StuckRecoveryTarget {
            inner: ShadowBoardSandboxTarget::new(ShadowAblationStage::FullTreeSearch)
                .expect("sandbox target"),
        };
        let report = run_app_sandbox_contract(&mut target, SandboxContractConfig::default());
        assert!(!report.passed);
        assert_eq!(report.failure_code, Some(124));
        assert_eq!(report.phases_verified, [true, true, true, false]);
        let rec_snap = report.phase_snapshots[3].expect("recovered snapshot preserved on failure");
        assert!(rec_snap.pressure_contracted);
        assert!(rec_snap.budget_contracted);
    }

    #[test]
    fn sandbox_contract_fails_closed_on_malformed_ndjson_and_supports_standalone_replay() {
        struct BadNdjsonTarget {
            inner: ShadowBoardSandboxTarget,
            injected_line: String,
        }

        impl AppSandboxTarget for BadNdjsonTarget {
            fn run_pressure_phase(
                &mut self,
                phase: SandboxPressurePhase,
            ) -> Result<SandboxPhaseSnapshot, KitError> {
                self.inner.run_pressure_phase(phase)
            }
            fn verify_session_reset(&mut self) -> Result<bool, KitError> {
                self.inner.verify_session_reset()
            }
            fn verify_paired_world_ni(&mut self) -> Result<bool, KitError> {
                self.inner.verify_paired_world_ni()
            }
            fn verify_sink_atomicity(&mut self) -> Result<bool, KitError> {
                self.inner.verify_sink_atomicity()
            }
            fn verify_level1_replay(&mut self) -> Result<bool, KitError> {
                self.inner.verify_level1_replay()
            }
            fn drain_demo_ndjson(&mut self) -> Vec<String> {
                vec![self.injected_line.clone()]
            }
        }

        for malformed in [
            "{\"ok\":true}\n{\"injected\":1}",
            "",
            "not-a-json-object",
            "{\"ctrl\":\"\x07\"}",
        ] {
            let mut bad = BadNdjsonTarget {
                inner: ShadowBoardSandboxTarget::new(ShadowAblationStage::FullTreeSearch)
                    .expect("sandbox"),
                injected_line: malformed.to_string(),
            };
            let rep = run_app_sandbox_contract(&mut bad, SandboxContractConfig::default());
            assert!(
                !rep.passed && rep.failure_code == Some(701),
                "malformed NDJSON {malformed:?} must fail closed with 701, got {rep:?}"
            );
        }

        let mut leak = BadNdjsonTarget {
            inner: ShadowBoardSandboxTarget::new(ShadowAblationStage::FullTreeSearch)
                .expect("sandbox"),
            injected_line: "{\"path\":\"C:\\\\Users\\\\demo\"}".to_string(),
        };
        let leak_rep = run_app_sandbox_contract(&mut leak, SandboxContractConfig::default());
        assert!(!leak_rep.passed && leak_rep.failure_code == Some(700));

        // Standalone `verify_level1_replay` must pass even when `check_pressure_lifecycle == false`.
        let mut standalone =
            ShadowBoardSandboxTarget::new(ShadowAblationStage::FullTreeSearch).expect("sandbox");
        let rep = run_app_sandbox_contract(
            &mut standalone,
            SandboxContractConfig {
                check_pressure_lifecycle: false,
                check_session_reset_isolation: false,
                check_paired_world_ni: false,
                check_sink_capacity_atomicity: false,
                check_level1_replay: true,
                ..SandboxContractConfig::default()
            },
        );
        assert!(rep.passed, "standalone replay must pass: {rep:?}");
        assert!(rep.level1_replay_verified);
    }
}
