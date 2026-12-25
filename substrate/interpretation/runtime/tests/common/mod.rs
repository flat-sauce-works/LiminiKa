// name: substrate/interpretation/runtime/tests/common/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared pure in-memory helpers used by `runtime_integration`, `runtime_lifecycle`, and
//! `whole_view_dst` integration tests (every item is consumed by all three binaries).

use liminika_kernel::{
    KernelInput, KernelMode, PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE, PhysicalBoundSpec,
    ResidualPolicy, SpaceTopology, StepBudget,
};
use liminika_liminal::{LACUNA_CODE_INTERIOR, ScopeFrame, TemporalKind};
use liminika_runtime::{
    AxisTelemetrySource, ExecutorSlotHook, PageLocator, ParentBinding, RUNTIME_BOUND_AXES, Runtime,
    RuntimeError, SpaceBindingSpec, SpaceBlueprint, SpaceId, StepOutcome, StepRequest,
    WallClockSec,
};

pub fn default_residual() -> ResidualPolicy {
    ResidualPolicy::new(KernelMode::Strict, 2, 8, 0)
}

pub fn binding_bytes(spec: SpaceBindingSpec<'_>) -> [u8; 32] {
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

pub fn space_bp(
    name: &str,
    parent: Option<(usize, u8)>,
    topology: SpaceTopology,
    bound_specs: [PhysicalBoundSpec; RUNTIME_BOUND_AXES],
) -> SpaceBlueprint {
    SpaceBlueprint {
        name: name.to_string(),
        parents: parent
            .map(|(p, port)| vec![ParentBinding { parent: p, port }])
            .unwrap_or_default(),
        required_parent_mask: 0,
        role_flags: if parent.is_none() {
            PORT_ROLE_ANCHOR
        } else {
            PORT_ROLE_SUBSPACE
        },
        temporal_kind: TemporalKind::Temporal,
        is_local_only: false,
        locality_sig_hint: 0x1122_3344,
        space_tag: 0,
        topology,
        bound_specs,
        residual: default_residual(),
        page_locator: PageLocator {
            blueprint_rel: format!("{name}.lmnk"),
            state_rel: None,
        },
        executor_slot: None,
        absence_mode: None,
        root_domain: None,
    }
}

pub fn interior_input(sig: u32) -> KernelInput {
    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::new(0b01, 0b01, 0);
    input.observations[0].locality_sig = sig;
    input.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    input.observations[0].confidence_q7 = 100;
    input
}

pub fn step_rt(
    rt: &mut Runtime,
    focus_budget: (u32, u8),
    input: &KernelInput,
    sig: u32,
    telemetry: &dyn AxisTelemetrySource,
    now: WallClockSec,
    hook: Option<&mut dyn ExecutorSlotHook>,
) -> Result<StepOutcome, RuntimeError> {
    let mut budget = StepBudget::new(focus_budget.1);
    rt.step_space(
        StepRequest {
            focus_id: SpaceId(focus_budget.0),
            base_input: input,
            query_sig: sig,
            telemetry,
            hop_budget: &mut budget,
            now_unix_sec: now,
        },
        hook,
    )
}
