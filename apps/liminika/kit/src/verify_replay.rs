// name: apps/liminika/kit/src/verify_replay.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bounded in-memory simulation, Level-1 `LMNK` (`profile = 3`) and opt-in Level-2
//! `LMR2` AEAD Replay (`feature = "native"`), and single-run `ddmin --map` diagnostics
//! (`0 std::fs`, `0 unsafe`, renderers WASM-compatible).

#[cfg(feature = "native")]
use std::path::Path;
#[cfg(feature = "native")]
use std::sync::Arc;

#[cfg(feature = "native")]
use liminika_platform_crypto::{AuditedCryptoProvider, OsNonceSource};
#[cfg(feature = "native")]
use liminika_platform_fs::FsSlotStore;
#[cfg(feature = "native")]
use liminika_runtime::{
    ConfinedReplaySnapshot, GraphBlueprint, IntegrityPolicy, Level1ReplayReport,
    Level2ReplayPayload, Runtime, SlotKek, VerifiedPackage, encode_level1_shadow_trace_container,
    replay_level1_skeleton, replay_level2_sealed_snapshot, simulate_lmnk_source_with_graph,
    simulate_verified_package, store_level2_replay_blob, verify_lmnkp_bytes_with_port,
};
use liminika_runtime::{
    SimulationReport, TelemetryScope, TopologyGraph, format_ddmin_map_json,
    format_ddmin_map_mermaid,
};

#[cfg(feature = "native")]
use crate::error::KitError;
#[cfg(feature = "native")]
use crate::session::{
    blueprint_rel_label, load_verifying_key_file, read_lmnk_file, read_lmnkp_file,
    sanitized_logical_name,
};

/// Result of running bounded in-memory simulation on a `.lmnk 1.0` blueprint file.
#[cfg(feature = "native")]
#[derive(Debug)]
pub struct SimulatedBlueprintOutcome {
    /// Sanitized host-path-free blueprint label.
    pub target_label: String,
    /// Audited CSR [`TopologyGraph`].
    pub graph: Arc<TopologyGraph>,
    /// Bounded paired-run [`SimulationReport`].
    pub report: SimulationReport,
}

/// Result of running bounded in-memory simulation on an authenticated `.lmnkp` package file.
#[cfg(feature = "native")]
#[derive(Debug)]
pub struct SimulatedPackageOutcome {
    /// Sanitized host-path-free package label.
    pub target_label: String,
    /// Authenticated [`VerifiedPackage`].
    pub verified: VerifiedPackage,
    /// Audited CSR [`TopologyGraph`].
    pub graph: Arc<TopologyGraph>,
    /// Bounded paired-run [`SimulationReport`].
    pub report: SimulationReport,
}

/// Reads and runs bounded in-memory simulation on a `.lmnk 1.0` blueprint file.
///
/// # Errors
/// Returns [`KitError`] on path guard, file I/O, UTF-8, compilation, or simulation setup failure.
#[cfg(feature = "native")]
pub fn simulate_blueprint_file(
    input: &Path,
    steps: usize,
) -> Result<SimulatedBlueprintOutcome, KitError> {
    let raw = read_lmnk_file(input)?;
    let target_label = blueprint_rel_label(input);
    let (graph, report) = simulate_lmnk_source_with_graph(&raw, &target_label, steps)?;
    Ok(SimulatedBlueprintOutcome {
        target_label,
        graph,
        report,
    })
}

/// Verifies a `.lmnkp` package file fail-closed and runs bounded in-memory simulation plus
/// public-seal verification over its audited blueprint.
///
/// # Errors
/// Returns [`KitError`] on path guard, key loading, package verification, or simulation failure.
#[cfg(feature = "native")]
pub fn simulate_package_file(
    input: &Path,
    pubkey_path: Option<&Path>,
    steps: usize,
) -> Result<SimulatedPackageOutcome, KitError> {
    let bytes = read_lmnkp_file(input)?;
    let policy = match pubkey_path {
        Some(pk_path) => IntegrityPolicy::RequireSignature(load_verifying_key_file(pk_path)?),
        None => IntegrityPolicy::RequireContentHash,
    };
    let verified = verify_lmnkp_bytes_with_port(
        &bytes,
        &policy,
        &AuditedCryptoProvider,
        &AuditedCryptoProvider,
    )?;
    let (graph, report) = simulate_verified_package(&verified, steps)?;
    Ok(SimulatedPackageOutcome {
        target_label: sanitized_logical_name(input, "package.lmnkp"),
        verified,
        graph,
        report,
    })
}

/// Captures the public-zone trace store and automatically recorded public ingress skeleton ring
/// (including optional `0x0403` width-4 public shadow ingress) from `runtime` and encodes a
/// BLAKE3-sealed Level-1 `LMNK` (`CONTAINER_PROFILE_TRACE = 3`) container without requiring
/// callers to assemble ingress vectors manually.
///
/// # Errors
/// Returns [`KitError::TraceCodec`] if record ceilings or wire validation fail.
#[cfg(feature = "native")]
pub fn seal_level1_trace_from_runtime(runtime: &Runtime) -> Result<Vec<u8>, KitError> {
    let bundle = runtime.to_level1_shadow_trace_bundle();
    Ok(encode_level1_shadow_trace_container(
        &bundle,
        &AuditedCryptoProvider,
    )?)
}

/// Decodes a BLAKE3-sealed Level-1 `LMNK` (`profile = 3`) container and runs deterministic
/// offline skeleton Replay against `blueprint`.
///
/// # Errors
/// Returns [`KitError::Verify`] on container corruption, `public_base_crc32` mismatch, or replay
/// failure.
#[cfg(feature = "native")]
pub fn replay_level1_container(
    blueprint: &GraphBlueprint,
    l1_bytes: &[u8],
) -> Result<Level1ReplayReport, KitError> {
    Ok(replay_level1_skeleton(
        blueprint,
        l1_bytes,
        &AuditedCryptoProvider,
    )?)
}

/// Runs an `OutOfExecution` Level-1 `0x0403` trace seal and deterministic skeleton replay
/// verification directly over `runtime` against `blueprint`.
///
/// Intended for off-timer post-run verification after `commit_runtime: true` turns complete so
/// verification stays strictly off timed execution paths.
///
/// # Errors
/// Returns [`KitError::TraceCodec`] or [`KitError::Verify`] if sealing or replay fails.
#[cfg(feature = "native")]
pub fn verify_runtime_level1_replay(
    blueprint: &GraphBlueprint,
    runtime: &Runtime,
) -> Result<Level1ReplayReport, KitError> {
    let l1_bytes = seal_level1_trace_from_runtime(runtime)?;
    replay_level1_container(blueprint, &l1_bytes)
}

/// Runs an `OutOfExecution` Level-1 `0x0403` trace seal and deterministic skeleton replay
/// verification over the [`Runtime`] attached to `board` against `blueprint`.
///
/// # Errors
/// Returns [`KitError::Verify`] (`EmptyIngress`) if no [`Runtime`] is attached to `board` or if
/// replay fails, or [`KitError::TraceCodec`] if sealing fails.
#[cfg(feature = "native")]
pub fn verify_board_level1_replay(
    blueprint: &GraphBlueprint,
    board: &crate::shadow::ShadowCompositeBoard,
) -> Result<Level1ReplayReport, KitError> {
    let rt = board.runtime().ok_or(KitError::Verify(
        liminika_runtime::VerifyError::EmptyIngress,
    ))?;
    verify_runtime_level1_replay(blueprint, rt)
}

/// Seals and persists an opt-in Level-2 `LMR2` two-tier DEK-wrap AEAD replay snapshot into a
/// confined [`FsSlotStore`] via `AuditedCryptoProvider` and `OsNonceSource`.
///
/// # Errors
/// Returns [`KitError::TraceCodec`] on sealing, `PathGuard`, ACL, or storage failure.
#[cfg(feature = "native")]
pub fn store_level2_snapshot(
    store: &FsSlotStore,
    blob_key: &str,
    payload: &Level2ReplayPayload<'_>,
    kek: &SlotKek,
) -> Result<usize, KitError> {
    Ok(store_level2_replay_blob(
        store,
        blob_key,
        payload,
        kek,
        &AuditedCryptoProvider,
        &OsNonceSource::new(),
    )?)
}

/// Runs Level-1 skeleton Replay and verifies + decrypts the bound opt-in Level-2 `LMR2` AEAD
/// snapshot stored in `store` under `blob_key`.
///
/// # Errors
/// Returns [`KitError::Verify`] on Level-1 failure, missing/corrupt Level-2 blob, wrong `SlotKek`,
/// cross-format `LMSL` input, or `(public_base_crc32, level1_blake3)` mismatch.
#[cfg(feature = "native")]
pub fn replay_level2_snapshot(
    blueprint: &GraphBlueprint,
    l1_bytes: &[u8],
    store: &FsSlotStore,
    blob_key: &str,
    kek: &SlotKek,
) -> Result<(Level1ReplayReport, ConfinedReplaySnapshot), KitError> {
    Ok(replay_level2_sealed_snapshot(
        blueprint,
        l1_bytes,
        store,
        blob_key,
        kek,
        &AuditedCryptoProvider,
    )?)
}

/// Renders bounded single-run `ddmin --map` coordinate JSON (`0` host paths).
#[must_use]
pub fn render_ddmin_map_json(
    target_label: &str,
    graph: &TopologyGraph,
    report: &SimulationReport,
    scope: TelemetryScope,
) -> String {
    format_ddmin_map_json(target_label, graph, report, scope)
}

/// Renders bounded single-run `ddmin --map` layered Mermaid DAG output.
#[must_use]
pub fn render_ddmin_map_mermaid(
    graph: &TopologyGraph,
    report: &SimulationReport,
    scope: TelemetryScope,
) -> String {
    format_ddmin_map_mermaid(graph, report, scope)
}
