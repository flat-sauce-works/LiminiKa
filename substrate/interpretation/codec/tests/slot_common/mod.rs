// name: substrate/interpretation/codec/tests/slot_common/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared `LMSL` [`SealedSlotPipeline`] constructors and canonical [`DormantSpaceState`] fixtures
//! reused by `crash_at_every_step_vfs`, `dek_wrap_port_contract`, and `slot_seal_e2e`
//! (`0 unsafe`, `0 #[allow]`, WASM-compatible).

use liminika_codec::{
    CounterNonceSource, DecayUnitSec, DekWrapPort, DormantSpaceState, IntegrityPolicy,
    LMNKL_SCHEMA_VERSION, PersistenceMode, RUNTIME_BOUND_AXES, RUNTIME_TRACE_CAP, RawSlotStore,
    STATE_META_FLAG_EVER_CONFIDENTIAL, STATE_META_FLAG_LOCAL_ONLY, SealedSlotPipeline, SlotKeyRing,
    SpaceStateMeta, StateLoadExpectation, WallClockSec,
};
use liminika_core::{BoundBank, TraceBank};
use liminika_kernel::{KernelState, PhysicalBoundSpec};
use liminika_liminal::{BoundaryPulse, LogicalEpoch};

use crate::crypto_common::{TestAuthCrypto, make_kek};

/// Canonical test [`SealedSlotPipeline`] backed by [`TestAuthCrypto`] and [`CounterNonceSource`].
pub type TestPipe<St> = SealedSlotPipeline<St, TestAuthCrypto, CounterNonceSource>;

/// Builds a deterministic confined [`DormantSpaceState`] bound to `(topo_crc, epoch)`.
pub fn make_state(topo_crc: u32, epoch: u32) -> DormantSpaceState {
    let mut ks = KernelState::new(4_000, 0);
    ks.epoch_id = LogicalEpoch::new(epoch);
    let mut pulse = BoundaryPulse::zeroed();
    pulse.epoch_id = LogicalEpoch::new(epoch);
    let bounds = [
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
        PhysicalBoundSpec::new(22_000, 2_000, 2, 16, 40),
    ];
    DormantSpaceState {
        meta: SpaceStateMeta {
            schema_version: LMNKL_SCHEMA_VERSION,
            logical_epoch_id: LogicalEpoch::new(epoch),
            last_active_unix_sec: WallClockSec::new(1_700_000_000 + u64::from(epoch)),
            decay_unit_sec: DecayUnitSec::new(60),
            topology_crc32: topo_crc,
            phase_window_bits: 0,
            origin_flags: STATE_META_FLAG_LOCAL_ONLY | STATE_META_FLAG_EVER_CONFIDENTIAL,
            last_seen_parent_epochs: [LogicalEpoch::ZERO; 4],
            bound_axis_count: RUNTIME_BOUND_AXES as u8,
            last_pulse: pulse,
        },
        kernel_state: ks,
        trace_bank: TraceBank::<RUNTIME_TRACE_CAP>::empty(),
        bound_bank: BoundBank::new(bounds, [4_000, 4_000]).expect("bounds"),
    }
}

/// Builds a local scheme-`1` [`SlotKeyRing`] from primary and optional recovery seed bytes.
pub fn mk_ring(primary: u8, recovery: Option<u8>) -> SlotKeyRing {
    SlotKeyRing::new(make_kek(primary), recovery.map(make_kek)).expect("keyring")
}

/// Builds a persistent [`TestPipe`] over `store`, `nonce`, and `keys`.
pub fn mk_pipe<St: RawSlotStore>(
    store: St,
    nonce: u64,
    keys: Box<dyn DekWrapPort>,
) -> TestPipe<St> {
    SealedSlotPipeline::new(
        store,
        TestAuthCrypto,
        CounterNonceSource::new(nonce),
        keys,
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireContentHash,
    )
}

/// Builds a local-only root [`StateLoadExpectation`] for `(crc, bind)`.
pub fn mk_exp(crc: u32, bind: [u8; 32]) -> StateLoadExpectation {
    StateLoadExpectation {
        topology_crc32: crc,
        space_binding_blake3: bind,
        is_local_only: true,
        parent_count: 0,
    }
}
