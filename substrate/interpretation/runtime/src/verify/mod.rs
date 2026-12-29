// name: substrate/interpretation/runtime/src/verify/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `R1` `Verify` root-domain engine (`#![forbid(unsafe_code)]`, `0 float`, `0 std::fs`,
//! `0` direct `liminika-spec` / `0 platform/*` deps, WASM-compatible):
//! - [`DerivationStep`]: dynamic macro execution provenance strictly separated from static
//!   `BoundaryPath` (never hashed into `public_base_crc32` or `space_binding_blake3`).
//! - [`FirstDivergenceCell`]: `Copy`, zero-`String` deterministic first-divergence coordinate
//!   binding `Domain x LayerDepth x epoch_delta x why_rejected_mask x provenance_status x
//!   diverged_parent_slot x diverged_parent_id`.
//! - [`replay`]: two-level deterministic `Ingress-Snapshot` Replay (Level-1 `LMNK`
//!   `CONTAINER_PROFILE_TRACE = 3` skeleton + opt-in Level-2 `LMSR` AEAD sealed snapshot over
//!   [`crate::LocalBlobStore`]).
//! - [`ddmin_map`]: bounded single-run `ddmin --map` shrinker (`MAX_DDMIN_STEPS`,
//!   `MAX_DDMIN_EVALUATIONS`, `probes_executed`, `truncated`) with structured coordinate JSON and
//!   layered Mermaid/terminal DAG renderers.
//! - [`simulate`]: pure in-memory paired-run simulation verifier and `.lmnkp` public-seal checker.

use std::fmt;

use liminika_codec::{
    RootDomain, ShadowTraceRecord, TRACE_NO_SLOT, TraceCodecError, TraceProvenanceStatus,
    root_domain_from_code, shadow_status_from_code,
};
use liminika_liminal::{BoundaryFacet, Lacuna, ShadowStatus};

use crate::runtime::RuntimeError;
use crate::topology_graph::SpaceId;

/// Bounded single-run `ddmin --map` shrinker and structured coordinate JSON / Mermaid renderers.
pub mod ddmin_map;
/// Two-level deterministic `Ingress-Snapshot` Replay and `FirstDivergenceCell` pinpointing.
pub mod replay;
/// Pure in-memory paired-run simulation verifier and `.lmnkp` public-seal checker.
pub mod simulate;

pub use self::ddmin_map::*;
pub use self::replay::*;
pub use self::simulate::*;

/// Dynamic macro derivation step recorded solely inside the `Verify` engine (`Copy`).
///
/// Strictly separated from static `BoundaryPath` so dynamic replay/diagnostic ancestry never
/// contaminates `public_base_crc32`, `space_binding_blake3`, `.lmnkl`, `.lmnkp`, or C-ABI PODs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DerivationStep {
    /// Zero-based replay or simulation step index.
    pub step_index: u64,
    /// Target space evaluated at this step.
    pub space_id: SpaceId,
    /// Root domain of the evaluated space.
    pub domain: RootDomain,
    /// Topological DAG layer depth of the evaluated space.
    pub layer_depth: u8,
    /// Elapsed parent/macro epoch delta observed at this step.
    pub epoch_delta: u32,
    /// Resulting four-state `Lacuna` outcome.
    pub outcome_lacuna: Lacuna,
    /// Provenance status observed at this step (`Valid`, `Disabled`, `ProtectedViolation`, `BaseDrift`).
    pub provenance_status: TraceProvenanceStatus,
    /// Diverged parent slot (`0..=3`, or `0xFF` when none).
    pub diverged_parent_slot: u8,
    /// Diverged parent space identifier (`0` mandatory whenever `diverged_parent_slot == 0xFF`).
    pub diverged_parent_id: u32,
}

/// Exact coordinate of the first divergence cell discovered during Replay or `ddmin --map`
/// (`Copy`, zero `String` payloads).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FirstDivergenceCell {
    /// Sequence index where the first divergence or violation occurred.
    pub step_index: u64,
    /// Target space identifier at the divergence point.
    pub space_id: u32,
    /// Root domain of the diverging space.
    pub domain: RootDomain,
    /// DAG topological layer depth of the diverging space.
    pub layer_depth: u8,
    /// Elapsed epoch delta at the divergence point.
    pub epoch_delta: u32,
    /// Expected `Lacuna` classification (`Interior`/`Exterior`/`Unobserved`/`Undefined`).
    pub expected_lacuna: Lacuna,
    /// Observed `Lacuna` classification.
    pub observed_lacuna: Lacuna,
    /// Observed `Lv.0` [`ShadowStatus`] at the divergence point.
    pub shadow_status: ShadowStatus,
    /// Bitwise OR of `TRACE_FLAG_*` bits observed at the divergence point (`0..=0x1F`).
    pub trace_flags: u8,
    /// Prefix-ordered primary [`BoundaryFacet`] classified at the divergence point.
    pub primary_facet: BoundaryFacet,
    /// 4-bit root-facet presence bitmask (`0..=0x0F`).
    pub facet_mask: u8,
    /// Lower 4-bit mask of rejected/vetoed/masked `Shadow` branch slots (`0..=0x0F`).
    pub why_rejected_mask: u8,
    /// `ProvenancePin4` verification status at the divergence point.
    pub provenance_status: TraceProvenanceStatus,
    /// Diverged parent slot index (`0..=3` or `0xFF` when none).
    pub diverged_parent_slot: u8,
    /// Diverged parent space identifier (`0` mandatory whenever `diverged_parent_slot == 0xFF`).
    pub diverged_parent_id: u32,
}

impl FirstDivergenceCell {
    /// Builds a [`FirstDivergenceCell`] directly from a [`ShadowTraceRecord`] and an expected
    /// `Lacuna` value.
    ///
    /// Unknown raw codes fail closed (`Lacuna::Undefined`, `ShadowStatus::Undefined`, and
    /// `TraceProvenanceStatus::ProtectedViolation`) so unvalidated records never collapse into
    /// `Valid`.
    #[must_use]
    pub fn from_trace_record(expected_lacuna: Lacuna, observed: &ShadowTraceRecord) -> Self {
        let domain = root_domain_from_code(observed.domain).unwrap_or(RootDomain::State);
        let observed_lacuna = Lacuna::from_code(observed.outcome_lacuna);
        let shadow_status =
            shadow_status_from_code(observed.shadow_status).unwrap_or(ShadowStatus::Undefined);
        let provenance_status = TraceProvenanceStatus::from_code(observed.provenance_status)
            .unwrap_or(TraceProvenanceStatus::ProtectedViolation);
        let (slot, pid) = if observed.diverged_parent_slot <= 3 {
            (observed.diverged_parent_slot, observed.diverged_parent_id)
        } else {
            (TRACE_NO_SLOT, 0)
        };
        let (primary_facet, facet_mask) =
            BoundaryFacet::validate_pair(observed.primary_facet, observed.facet_mask)
                .unwrap_or((BoundaryFacet::NONE, 0));
        Self {
            step_index: observed.step_index,
            space_id: observed.space_id,
            domain,
            layer_depth: observed.layer_depth,
            epoch_delta: observed.epoch_delta,
            expected_lacuna,
            observed_lacuna,
            shadow_status,
            trace_flags: observed.trace_flags,
            primary_facet,
            facet_mask,
            why_rejected_mask: observed.why_rejected_mask & 0x0F,
            provenance_status,
            diverged_parent_slot: slot,
            diverged_parent_id: pid,
        }
    }
}

/// Structured fail-closed error returned by the `Verify` Replay engine (`Copy`, zero `String`,
/// audited under `EA-04-1`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyError {
    /// Level-1 or Level-2 trace/replay codec error.
    TraceCodec(TraceCodecError),
    /// Runtime instantiation or execution error during replay.
    Runtime(RuntimeError),
    /// Supplied topology `public_base_crc32` disagreed with the Level-1 trace container.
    TopologyBaseMismatch {
        /// `public_base_crc32` encoded inside the trace container.
        expected_crc32: u32,
        /// `public_base_crc32` of the compiled blueprint being replayed.
        observed_crc32: u32,
    },
    /// Level-2 `LMSR` snapshot did not match the Level-1 container digest or topology CRC32.
    Level2BindingMismatch,
    /// Cold `0x0405` retained node verification failed (preserving `Lacuna::Exterior` vs
    /// `Lacuna::Undefined` classification from [`liminika_codec::RetainedStoreError`]).
    RetainedNode(liminika_codec::RetainedStoreError),
    /// Requested replay step sequence exceeded bounded replay ceiling.
    StepLimitExceeded,
    /// Replay container carried zero ingress skeleton entries.
    EmptyIngress,
    /// Chained Level-1 segments violated sequential index, step continuity, `decay_unit_sec`
    /// consistency, `lru_capacity`, or `prev_segment_blake3` hash-chain linkage.
    SegmentChainBroken,
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::TraceCodec(e) => write!(f, "verify trace codec error: {e}"),
            Self::Runtime(e) => write!(f, "verify runtime error: {e}"),
            Self::TopologyBaseMismatch {
                expected_crc32,
                observed_crc32,
            } => write!(
                f,
                "verify topology public_base_crc32 mismatch (expected 0x{expected_crc32:08X}, \
                 observed 0x{observed_crc32:08X})"
            ),
            Self::Level2BindingMismatch => {
                f.write_str("verify Level-2 replay snapshot binding mismatch")
            }
            Self::RetainedNode(e) => write!(f, "verify cold retained node error: {e}"),
            Self::StepLimitExceeded => f.write_str("verify replay step ceiling exceeded"),
            Self::EmptyIngress => f.write_str("verify Level-1 replay bundle has empty ingress"),
            Self::SegmentChainBroken => {
                f.write_str("verify chained Level-1 segment sequence or hash-chain linkage broken")
            }
        }
    }
}

impl std::error::Error for VerifyError {}

impl From<TraceCodecError> for VerifyError {
    fn from(e: TraceCodecError) -> Self {
        Self::TraceCodec(e)
    }
}

impl From<RuntimeError> for VerifyError {
    fn from(e: RuntimeError) -> Self {
        Self::Runtime(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nominal_trace_record() -> ShadowTraceRecord {
        ShadowTraceRecord {
            step_index: 7,
            space_id: 2,
            space_epoch: 1,
            epoch_delta: 0,
            selected_cost: 0,
            selected_branch_tag: 0,
            diverged_parent_id: 0,
            domain: RootDomain::State.code(),
            layer_depth: 1,
            channel: 0,
            shadow_status: ShadowStatus::Nominal.code(),
            outcome_lacuna: Lacuna::Interior.code(),
            selected_slot: TRACE_NO_SLOT,
            why_rejected_mask: 0,
            provenance_status: TraceProvenanceStatus::Valid.code(),
            diverged_parent_slot: TRACE_NO_SLOT,
            trace_flags: 0,
            primary_facet: BoundaryFacet::NONE.raw(),
            facet_mask: 0,
            reserved: [0u8; 20],
        }
    }

    #[test]
    fn from_trace_record_and_scan_fail_closed_on_unknown_raw_codes() {
        for (raw, expected) in [
            (0u8, TraceProvenanceStatus::Valid),
            (1u8, TraceProvenanceStatus::Disabled),
            (2u8, TraceProvenanceStatus::ProtectedViolation),
            (3u8, TraceProvenanceStatus::BaseDrift),
        ] {
            let mut rec = nominal_trace_record();
            rec.provenance_status = raw;
            let cell = FirstDivergenceCell::from_trace_record(Lacuna::Interior, &rec);
            assert_eq!(cell.provenance_status, expected);
        }

        // Unknown provenance codes must never collapse to `Valid`.
        for raw in [4u8, 99u8, u8::MAX] {
            let mut rec = nominal_trace_record();
            rec.provenance_status = raw;
            let cell = FirstDivergenceCell::from_trace_record(Lacuna::Interior, &rec);
            assert_eq!(
                cell.provenance_status,
                TraceProvenanceStatus::ProtectedViolation
            );
            let scanned = first_divergence_from_trace(&[rec])
                .expect("unknown provenance_status must be flagged as anomalous");
            assert_eq!(
                scanned.provenance_status,
                TraceProvenanceStatus::ProtectedViolation
            );
        }

        // Unknown outcome_lacuna, shadow_status, and domain codes fail closed in scan & decode.
        let mut bad_lac = nominal_trace_record();
        bad_lac.outcome_lacuna = 4;
        let lac_cell = first_divergence_from_trace(&[bad_lac])
            .expect("unknown outcome_lacuna must be flagged as anomalous");
        assert_eq!(lac_cell.observed_lacuna, Lacuna::Undefined);

        let mut bad_shadow = nominal_trace_record();
        bad_shadow.shadow_status = 4;
        let sh_cell = first_divergence_from_trace(&[bad_shadow])
            .expect("unknown shadow_status must be flagged as anomalous");
        assert_eq!(sh_cell.shadow_status, ShadowStatus::Undefined);

        let mut bad_domain = nominal_trace_record();
        bad_domain.domain = 9;
        assert!(
            first_divergence_from_trace(&[bad_domain]).is_some(),
            "unknown domain code must be flagged as anomalous"
        );
    }
}
