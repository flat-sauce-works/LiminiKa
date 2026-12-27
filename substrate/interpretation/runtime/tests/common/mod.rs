// name: substrate/interpretation/runtime/tests/common/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared pure in-memory helpers used by `runtime_integration`, `runtime_lifecycle`, and
//! `whole_view_dst` integration tests (every item is consumed by all three binaries).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use liminika_kernel::{
    KernelInput, KernelMode, PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE, PhysicalBoundSpec,
    ResidualPolicy, SpaceTopology, StepBudget,
};
use liminika_liminal::{LACUNA_CODE_INTERIOR, ScopeFrame, ScopeMasks, TemporalKind};
use liminika_runtime::{
    AxisTelemetrySource, DecayUnitSec, DormantSpaceState, ExecutorSlotHook, GraphBlueprint,
    NoopStateStore, PageLocator, ParentBinding, PersistenceMode, RUNTIME_BOUND_AXES, Runtime,
    RuntimeError, SpaceBindingSpec, SpaceBlueprint, SpaceId, SpaceStateStore, StateLoadExpectation,
    StateStoreError, StateVerificationFailure, StepOutcome, StepRequest, WallClockSec,
    validate_archive_relative_path,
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

#[derive(Debug, Default)]
pub struct TestMemStoreInner {
    pub entries: BTreeMap<String, ([u8; 32], DormantSpaceState)>,
    pub fail_save: bool,
    pub fail_next_save: bool,
    pub fail_next_load: bool,
    pub corrupt_next_load: bool,
    pub corrupt_load_rel: Option<String>,
    pub fail_after_saves: Option<usize>,
    pub fail_delete: bool,
}

#[derive(Debug, Clone, Default)]
pub struct TestMemStore {
    inner: Arc<Mutex<TestMemStoreInner>>,
}

impl TestMemStore {
    pub fn lock(&self) -> MutexGuard<'_, TestMemStoreInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl SpaceStateStore for TestMemStore {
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
        validate_archive_relative_path(rel_path)?;
        let mut g = self.lock();
        if g.fail_next_load {
            g.fail_next_load = false;
            return Err(StateStoreError::Io(std::io::ErrorKind::Interrupted));
        }
        if g.corrupt_load_rel.as_deref() == Some(rel_path) {
            return Err(StateStoreError::VerificationFailed(
                StateVerificationFailure::ContainerCorrupted,
            ));
        }
        let Some((saved_bind, mut state)) = g.entries.get(rel_path).cloned() else {
            return Ok(None);
        };
        if g.corrupt_next_load {
            g.corrupt_next_load = false;
            state.meta.topology_crc32 ^= 0x0001_0001;
        }
        if state.meta.topology_crc32 != expect.topology_crc32 {
            return Err(StateStoreError::VerificationFailed(
                StateVerificationFailure::TopologyCrcMismatch,
            ));
        }
        if saved_bind != expect.space_binding_blake3 {
            return Err(StateStoreError::VerificationFailed(
                StateVerificationFailure::SpaceBindingMismatch,
            ));
        }
        if !expect.is_local_only && state.has_confidential_markers() {
            return Err(StateStoreError::VerificationFailed(
                StateVerificationFailure::ConfidentialDowngradeDenied,
            ));
        }
        Ok(Some(state))
    }

    fn save_state(
        &self,
        rel_path: &str,
        space_binding_blake3: [u8; 32],
        state: &DormantSpaceState,
    ) -> Result<(), StateStoreError> {
        validate_archive_relative_path(rel_path)?;
        let mut g = self.lock();
        if g.fail_save {
            return Err(StateStoreError::Io(std::io::ErrorKind::StorageFull));
        }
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
            .insert(rel_path.to_string(), (space_binding_blake3, state.clone()));
        Ok(())
    }

    fn delete_state(&self, rel_path: &str) -> Result<(), StateStoreError> {
        validate_archive_relative_path(rel_path)?;
        let mut g = self.lock();
        if g.fail_delete {
            return Err(StateStoreError::Io(std::io::ErrorKind::PermissionDenied));
        }
        g.entries.remove(rel_path);
        Ok(())
    }
}

pub fn eph_rt(
    bp: &GraphBlueprint,
    lru: usize,
    decay: DecayUnitSec,
    origin: WallClockSec,
) -> Runtime {
    Runtime::new(bp, Box::new(NoopStateStore::new()), lru, decay, origin).expect("ephemeral rt")
}

pub fn mem_rt(
    bp: &GraphBlueprint,
    store: impl SpaceStateStore + 'static,
    lru: usize,
    decay: DecayUnitSec,
    origin: WallClockSec,
) -> Runtime {
    Runtime::new(bp, Box::new(store), lru, decay, origin).expect("persistent rt")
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
    input.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b01,
        read: 0b01,
        write: 0,
    });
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
