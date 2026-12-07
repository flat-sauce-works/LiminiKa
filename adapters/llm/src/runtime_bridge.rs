// name: adapters/llm/src/runtime_bridge.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Upper-layer `ExecutorSlotId <-> LlmSlot` lifecycle bridge synchronizing
//! `liminika-host` [`liminika_host::DomainRuntime`] (single state SSOT) and
//! [`liminika_host::ResourceBroker`] contention arbitration with a shared-model, byte-budgeted
//! CPU-RAM LRU <-> SSD `.lmnkc` [`LlmSlotCache`].
//!
//! # Single State SSOT & Hybrid Two-Layer Boundary
//! - `DomainRuntime` is the **sole authoritative owner** of per-space kernel state (`KernelState`,
//!   `BoundBank`, `TraceBank`, `HorizonMap`, worldline clocks, and `MapTelemetryIndex`).
//! - [`LlmSlot`] holds strictly model-side calibration artifacts (`Arc<PrebakeArtifact>`,
//!   `Arc<SimHashEncoder>`) and lightweight text lookup memory (`ShortTextMemory`) — zero
//!   duplicated kernel state banks.
//! - Every [`PagedLlmRuntime::step_domain`] emits a `.lmnkc`-free [`LlmContourDirective`] via
//!   [`LlmContourProjector`] (usable directly by sidecar runtimes such as `llama.cpp`), while
//!   optional deep RoPE phase steering ([`SteeredPhaseOutcome`]) is produced strictly through
//!   [`DeepRopeSteerer`] under a live `Lv.1` `Clearance<Action, SeamMatchInfo>` witness.
//! - Scaling from `16` to `4,096` spaces incurs **`0 B` GPU VRAM growth**: all resident slots
//!   live in a byte-budgeted CPU RAM LRU working set backed by confined SSD `.lmnkc` caches.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use liminika_core::compute_crc32_ieee;
use liminika_host::{
    AtlasBlueprint, AxisId, BrokerDomain, DomainId, DomainMapFilter, DomainRuntime,
    DomainRuntimeError, DomainStepOutcome, DomainStepRequest, EXT_CACHE, EvaporationUnitSec,
    ExecutorSlotHook, ExecutorSlotId, HostTelemetrySource, MapTelemetrySnapshot, ObserverIndex,
    OffloadTier, PageManager, PagerError, PathGuardError, ReclaimResult, SlotHookError,
    SlotHookErrorKind, SpaceId, TopologyAtlas, WallClockSec, validate_archive_relative_path,
};
use liminika_kernel::{KernelInput, SeamMatchInfo, SpaceTopology, StepBudget};
use liminika_liminal::{
    AgeEpochs, Clearance, Commit, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, Lacuna, LogicalEpoch,
    POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET,
    POLICY_TAG_UNTRUSTED_IN, PolicyTag, PortObservation, Q7_MAX, Q15_UNIT, RESTRICT_EPHEMERAL,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, ScopeFrame,
};
use liminika_store::{reject_symlink_or_reparse_at, validate_confined_relative_path};

use crate::bridge::{
    DEFAULT_MEMORY_CAPACITY, LlmBridgeConfig, LlmTurnInput, PORT_ANCHOR, PORT_EGRESS,
    PORT_RESIDUAL, PORT_SECRET, PORT_USER_INPUT, ShortTextEntry, ShortTextMemory,
};
use crate::contour::{LlmContourDirective, LlmContourProjector};
use crate::math::cosine_similarity;
use crate::pooling::{BasePriorProfile, NullCalibrationEnvelope};
use crate::prebake::{PrebakeArtifact, PrebakeError, PrebakeFingerprint};
use crate::simhash::{SigMatchPolicy, SimHashEncoder};
use crate::steerer::{DeepRopeSteerer, SteeredPhaseOutcome};

/// Guaranteed GPU VRAM residency growth per additional paged LLM space (`0 B`).
pub const GPU_VRAM_DELTA_BYTES: usize = 0;

impl LlmContourProjector {
    /// Projects a [`LlmContourDirective`] directly from a full `Lv.3` [`DomainStepOutcome`],
    /// incorporating macro ensemble spread, absence evaporation ticks, and on-demand `Timeless`
    /// cross-boundary consultations.
    #[must_use]
    pub fn project_from_outcome(outcome: &DomainStepOutcome) -> LlmContourDirective {
        let timeless_count = outcome.timeless_links_consulted.min(usize::from(u16::MAX)) as u16;
        Self::project_from_decision_with_context(
            &outcome.decision,
            &outcome.pulse,
            outcome.tension,
            outcome.macro_ensemble_spread_q7,
            outcome.absence_ticks,
            timeless_count,
        )
    }
}

/// Maximum allowed `.lmnkc` cache size read from SSD (`16 MiB`).
pub const MAX_LMNKC_BYTES: usize = 16 * 1024 * 1024;

/// Maximum protected focus-floor slot count (active focused space + immediate parent hub)
/// preserved against soft byte-budget or broker eviction to prevent multi-hop unfold thrashing.
pub const MAX_FOCUS_FLOOR_SLOTS: usize = 2;

/// Structured fail-closed error returned by [`LlmSlotCache`] and [`PagedLlmRuntime`].
#[derive(Debug)]
pub enum RuntimeBridgeError {
    /// Underlying `liminika-host` [`DomainRuntime`] failure.
    DomainRuntime(DomainRuntimeError),
    /// Confined SSD path guard rejection.
    PathGuard(PathGuardError),
    /// `.lmnkc` prebake codec or model fingerprint mismatch failure for a bound slot (fail-closed).
    Prebake {
        /// Offending executor slot handle.
        slot: ExecutorSlotId,
        /// Underlying codec error (e.g., [`PrebakeError::FingerprintMismatch`]).
        error: PrebakeError,
    },
    /// Shared `.lmnkc` prebake codec failure not tied to a single executor slot.
    SharedPrebake {
        /// Relative shared cache path that failed encoding or validation.
        cache_rel_path: String,
        /// Underlying codec error.
        error: PrebakeError,
    },
    /// Space or direct slot lookup referenced an unregistered [`ExecutorSlotId`] or had no binding.
    UnregisteredSlot {
        /// Space identifier, when triggered in the context of a specific space.
        space: Option<SpaceId>,
        /// Missing slot identifier, if bound or explicitly requested.
        slot: Option<ExecutorSlotId>,
    },
    /// `.lmnkc` path did not use the universal `.lmnkc` extension.
    InvalidCacheExtension(String),
    /// Decoded [`PrebakeArtifact`] failed model-slot SimHash or dimension validation.
    SlotConstructionFailed(ExecutorSlotId),
    /// Bounded filesystem I/O error.
    Io(String),
}

impl fmt::Display for RuntimeBridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DomainRuntime(e) => write!(f, "domain runtime error: {e}"),
            Self::PathGuard(e) => write!(f, "cache path guard error: {e}"),
            Self::Prebake { slot, error } => {
                write!(f, "prebake cache fault for slot {}: {error}", slot.0)
            }
            Self::SharedPrebake {
                cache_rel_path,
                error,
            } => {
                write!(
                    f,
                    "shared prebake cache fault for '{cache_rel_path}': {error}"
                )
            }
            Self::UnregisteredSlot { space, slot } => match (space, slot) {
                (Some(sp), Some(s)) => write!(
                    f,
                    "space {} references unregistered executor slot {}",
                    sp.0, s.0
                ),
                (Some(sp), None) => write!(f, "space {} has no bound executor slot", sp.0),
                (None, Some(s)) => write!(f, "unregistered executor slot {}", s.0),
                (None, None) => write!(f, "unregistered executor slot"),
            },
            Self::InvalidCacheExtension(p) => {
                write!(f, "cache path '{p}' must use the .{EXT_CACHE} extension")
            }
            Self::SlotConstructionFailed(slot) => {
                write!(
                    f,
                    "failed to construct LlmSlot model cache for executor slot {}",
                    slot.0
                )
            }
            Self::Io(msg) => write!(f, "cache I/O error: {msg}"),
        }
    }
}

impl std::error::Error for RuntimeBridgeError {}

impl From<DomainRuntimeError> for RuntimeBridgeError {
    fn from(e: DomainRuntimeError) -> Self {
        Self::DomainRuntime(e)
    }
}

impl From<PagerError> for RuntimeBridgeError {
    fn from(e: PagerError) -> Self {
        Self::DomainRuntime(DomainRuntimeError::Pager(e))
    }
}

impl From<PathGuardError> for RuntimeBridgeError {
    fn from(e: PathGuardError) -> Self {
        Self::PathGuard(e)
    }
}

#[derive(Debug, Clone)]
struct SharedModelEntry {
    artifact: Arc<PrebakeArtifact>,
    simhash: Arc<SimHashEncoder>,
    ram_bytes: usize,
}

/// CPU-RAM-resident LLM model-side slot bound to one [`ExecutorSlotId`] (`0 B` GPU VRAM).
///
/// Shares immutable model calibration data ([`Arc<PrebakeArtifact>`] and [`Arc<SimHashEncoder>`])
/// across sibling spaces running on the same model and retains strictly presentation-layer
/// [`ShortTextMemory`]. All authoritative kernel state banks (`KernelState`, `BoundBank`,
/// `TraceBank`, `HorizonMap`) live exclusively inside [`DomainRuntime`].
#[derive(Debug, Clone)]
pub struct LlmSlot {
    slot_id: ExecutorSlotId,
    space_id: SpaceId,
    cache_rel_path: String,
    artifact: Arc<PrebakeArtifact>,
    simhash: Arc<SimHashEncoder>,
    sig_policy: SigMatchPolicy,
    verify_exact: bool,
    anchor_sig: u32,
    text_memory: ShortTextMemory<DEFAULT_MEMORY_CAPACITY>,
    lru_tick: u64,
}

impl LlmSlot {
    /// Returns the opaque [`ExecutorSlotId`] owning this slot.
    #[inline]
    #[must_use]
    pub const fn slot_id(&self) -> ExecutorSlotId {
        self.slot_id
    }

    /// Returns the [`SpaceId`] currently mapped onto this slot.
    #[inline]
    #[must_use]
    pub const fn space_id(&self) -> SpaceId {
        self.space_id
    }

    /// Returns the relative SSD `.lmnkc` path backing this slot.
    #[inline]
    #[must_use]
    pub fn cache_rel_path(&self) -> &str {
        &self.cache_rel_path
    }

    /// Borrows the verified [`PrebakeArtifact`] shared across spaces on this model.
    #[inline]
    #[must_use]
    pub fn artifact(&self) -> &PrebakeArtifact {
        &self.artifact
    }

    /// Borrows the shared [`Arc<PrebakeArtifact>`] handle for pointer-identity verification.
    #[inline]
    #[must_use]
    pub fn shared_artifact(&self) -> &Arc<PrebakeArtifact> {
        &self.artifact
    }

    /// Borrows the deterministic [`SimHashEncoder`] shared across spaces on this model.
    #[inline]
    #[must_use]
    pub fn simhash(&self) -> &SimHashEncoder {
        &self.simhash
    }

    /// Borrows the shared [`Arc<SimHashEncoder>`] handle for pointer-identity verification.
    #[inline]
    #[must_use]
    pub fn shared_simhash(&self) -> &Arc<SimHashEncoder> {
        &self.simhash
    }

    /// Borrows the calibrated [`BasePriorProfile`] from the shared [`PrebakeArtifact`].
    #[inline]
    #[must_use]
    pub fn base_prior(&self) -> &BasePriorProfile {
        &self.artifact.base_prior
    }

    /// Borrows the calibrated [`NullCalibrationEnvelope`] from the shared [`PrebakeArtifact`].
    #[inline]
    #[must_use]
    pub fn null_envelope(&self) -> &NullCalibrationEnvelope {
        &self.artifact.envelope
    }

    /// Returns the active candidate signature prefilter policy.
    #[inline]
    #[must_use]
    pub const fn sig_policy(&self) -> SigMatchPolicy {
        self.sig_policy
    }

    /// Returns the SimHash locality signature of the neutral base prior mean.
    #[inline]
    #[must_use]
    pub const fn anchor_sig(&self) -> u32 {
        self.anchor_sig
    }

    /// Borrows the per-space lightweight [`ShortTextMemory`] lookup table.
    #[inline]
    #[must_use]
    pub fn text_memory(&self) -> &ShortTextMemory<DEFAULT_MEMORY_CAPACITY> {
        &self.text_memory
    }

    /// Mutably borrows the per-space lightweight [`ShortTextMemory`] lookup table.
    #[inline]
    #[must_use]
    pub fn text_memory_mut(&mut self) -> &mut ShortTextMemory<DEFAULT_MEMORY_CAPACITY> {
        &mut self.text_memory
    }

    /// Returns the guaranteed GPU VRAM residency delta of this slot (`0 B`).
    #[inline]
    #[must_use]
    pub const fn gpu_vram_delta_bytes(&self) -> usize {
        GPU_VRAM_DELTA_BYTES
    }

    /// Estimates the space-private CPU RAM bytes held exclusively by this slot (excluding the
    /// model-shared [`Arc<PrebakeArtifact>`] and [`Arc<SimHashEncoder>`]).
    #[must_use]
    pub fn private_ram_bytes(&self) -> usize {
        let text_bytes: usize = self
            .text_memory
            .iter()
            .map(|e| e.text.len() + e.residual.len() * core::mem::size_of::<f32>())
            .sum();
        core::mem::size_of::<Self>() + self.cache_rel_path.len() + text_bytes
    }

    /// Estimates the standalone CPU RAM bytes of this slot including its referenced shared model
    /// profile. For deduplicated aggregate cache RAM, use [`LlmSlotCache::resident_ram_bytes`].
    #[must_use]
    pub fn estimated_ram_bytes(&self) -> usize {
        self.private_ram_bytes() + self.artifact.estimated_ram_bytes()
    }
}

/// Cumulative CPU-RAM LRU <-> SSD `.lmnkc` lifecycle statistics for [`LlmSlotCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LlmSlotStats {
    /// Number of activations served directly from resident CPU RAM LRU.
    pub cache_hits: u64,
    /// Number of cold activations loaded and verified from SSD `.lmnkc`.
    pub disk_loads: u64,
    /// Number of cold loads that reused an already-interned [`Arc<PrebakeArtifact>`].
    pub shared_model_hits: u64,
    /// Number of resident [`LlmSlot`] entries dropped from CPU RAM (LRU, budget, or broker).
    pub ram_evictions: u64,
    /// Number of resident [`LlmSlot`] evictions specifically triggered by `ram_byte_budget`.
    pub byte_budget_evictions: u64,
    /// Number of `.lmnkc` loads rejected fail-closed due to [`PrebakeError::FingerprintMismatch`].
    pub fingerprint_rejections: u64,
    /// Peak simultaneous resident [`LlmSlot`] count observed.
    pub peak_resident_slots: usize,
}

/// Bounded CPU-RAM LRU cache of [`LlmSlot`] instances backed by confined SSD `.lmnkc` files
/// (`0 B` GPU VRAM delta regardless of total registered space count).
///
/// Deduplicates identical verified [`PrebakeArtifact`] payloads into a model-level
/// [`Arc<PrebakeArtifact>`] pool keyed by `(PrebakeFingerprint, payload_crc32)` with exact
/// structural equality verification, and enforces both slot capacity (`lru_capacity`) and an
/// optional byte budget (`ram_byte_budget`) while protecting the focused accuracy floor.
#[derive(Debug)]
pub struct LlmSlotCache {
    cache_root: PathBuf,
    expected_fingerprint: PrebakeFingerprint,
    bridge_config: LlmBridgeConfig,
    lru_capacity: usize,
    ram_byte_budget: usize,
    lru_clock: u64,
    focus_floor_slots: [Option<ExecutorSlotId>; MAX_FOCUS_FLOOR_SLOTS],
    slot_paths: BTreeMap<ExecutorSlotId, String>,
    shared_models: BTreeMap<(PrebakeFingerprint, u32), SharedModelEntry>,
    resident: BTreeMap<ExecutorSlotId, LlmSlot>,
    stats: LlmSlotStats,
}

impl LlmSlotCache {
    /// Creates an empty [`LlmSlotCache`] confined under `cache_root` with bounded RAM
    /// `lru_capacity` (and unlimited soft byte budget until [`Self::with_ram_byte_budget`] is
    /// applied).
    #[must_use]
    pub fn new(
        cache_root: impl Into<PathBuf>,
        expected_fingerprint: PrebakeFingerprint,
        bridge_config: LlmBridgeConfig,
        lru_capacity: usize,
    ) -> Self {
        Self {
            cache_root: cache_root.into(),
            expected_fingerprint,
            bridge_config,
            lru_capacity: lru_capacity.max(1),
            ram_byte_budget: usize::MAX,
            lru_clock: 0,
            focus_floor_slots: [None; MAX_FOCUS_FLOOR_SLOTS],
            slot_paths: BTreeMap::new(),
            shared_models: BTreeMap::new(),
            resident: BTreeMap::new(),
            stats: LlmSlotStats::default(),
        }
    }

    /// Configures a soft CPU RAM byte budget for the resident working set.
    #[must_use]
    pub const fn with_ram_byte_budget(mut self, ram_byte_budget: usize) -> Self {
        self.ram_byte_budget = ram_byte_budget;
        self
    }

    /// Updates the soft CPU RAM byte budget at runtime.
    pub const fn set_ram_byte_budget(&mut self, ram_byte_budget: usize) {
        self.ram_byte_budget = ram_byte_budget;
    }

    /// Returns the configured soft CPU RAM byte budget.
    #[inline]
    #[must_use]
    pub const fn ram_byte_budget(&self) -> usize {
        self.ram_byte_budget
    }

    /// Updates the protected focus-floor slots (primary focused space + optional immediate parent
    /// hub) that must not be evicted by soft byte-budget or broker pressure.
    pub const fn set_focus_floor(
        &mut self,
        primary: Option<ExecutorSlotId>,
        parent: Option<ExecutorSlotId>,
    ) {
        self.focus_floor_slots = [primary, parent];
    }

    /// Returns the currently protected focus-floor slot handles.
    #[inline]
    #[must_use]
    pub const fn focus_floor(&self) -> [Option<ExecutorSlotId>; MAX_FOCUS_FLOOR_SLOTS] {
        self.focus_floor_slots
    }

    /// Returns `true` when `slot` belongs to the protected focus accuracy floor.
    #[inline]
    #[must_use]
    pub fn is_focus_protected(&self, slot: ExecutorSlotId) -> bool {
        self.focus_floor_slots.contains(&Some(slot))
    }

    /// Borrows the confined SSD cache root directory.
    #[inline]
    #[must_use]
    pub fn cache_root(&self) -> &Path {
        &self.cache_root
    }

    /// Returns the expected model [`PrebakeFingerprint`] enforced fail-closed on every load.
    #[inline]
    #[must_use]
    pub const fn expected_fingerprint(&self) -> PrebakeFingerprint {
        self.expected_fingerprint
    }

    /// Returns the maximum number of simultaneously RAM-resident [`LlmSlot`] entries.
    #[inline]
    #[must_use]
    pub const fn lru_capacity(&self) -> usize {
        self.lru_capacity
    }

    /// Returns the current number of RAM-resident [`LlmSlot`] entries (`<= lru_capacity`).
    #[inline]
    #[must_use]
    pub fn resident_count(&self) -> usize {
        self.resident.len()
    }

    /// Returns the number of unique interned [`Arc<PrebakeArtifact>`] entries currently shared
    /// across spaces.
    #[inline]
    #[must_use]
    pub fn shared_model_count(&self) -> usize {
        self.shared_models.len()
    }

    /// Returns `true` when `slot` is currently resident in CPU RAM.
    #[inline]
    #[must_use]
    pub fn is_resident(&self, slot: ExecutorSlotId) -> bool {
        self.resident.contains_key(&slot)
    }

    /// Returns the deduplicated CPU RAM bytes occupied by interned model-level
    /// [`Arc<PrebakeArtifact>`] + [`Arc<SimHashEncoder>`] entries.
    #[must_use]
    pub fn shared_model_ram_bytes(&self) -> usize {
        self.shared_models.values().map(|m| m.ram_bytes).sum()
    }

    /// Returns the sum of space-private CPU RAM bytes across all currently resident [`LlmSlot`]
    /// entries.
    #[must_use]
    pub fn private_slots_ram_bytes(&self) -> usize {
        self.resident.values().map(LlmSlot::private_ram_bytes).sum()
    }

    /// Returns the true deduplicated CPU system RAM bytes held by this cache.
    #[must_use]
    pub fn resident_ram_bytes(&self) -> usize {
        self.shared_model_ram_bytes() + self.private_slots_ram_bytes()
    }

    /// Returns the guaranteed GPU VRAM residency delta across all registered spaces (`0 B`).
    #[inline]
    #[must_use]
    pub const fn gpu_vram_delta_bytes(&self) -> usize {
        GPU_VRAM_DELTA_BYTES
    }

    /// Returns cumulative lifecycle counters.
    #[inline]
    #[must_use]
    pub const fn stats(&self) -> LlmSlotStats {
        self.stats
    }

    /// Borrows a RAM-resident [`LlmSlot`] without triggering SSD I/O.
    #[inline]
    #[must_use]
    pub fn resident(&self, slot: ExecutorSlotId) -> Option<&LlmSlot> {
        self.resident.get(&slot)
    }

    /// Mutably borrows a RAM-resident [`LlmSlot`] without triggering SSD I/O.
    #[inline]
    #[must_use]
    pub fn resident_mut(&mut self, slot: ExecutorSlotId) -> Option<&mut LlmSlot> {
        self.resident.get_mut(&slot)
    }

    /// Registers the relative SSD `.lmnkc` path for `slot` without loading it into RAM.
    ///
    /// # Errors
    /// Returns [`RuntimeBridgeError`] if `cache_rel_path` fails `path_guard` or lacks `.lmnkc`.
    pub fn register_slot(
        &mut self,
        slot: ExecutorSlotId,
        cache_rel_path: impl Into<String>,
    ) -> Result<(), RuntimeBridgeError> {
        let rel = cache_rel_path.into();
        validate_archive_relative_path(&rel)?;
        let expected_ext = format!(".{EXT_CACHE}");
        if !rel.to_ascii_lowercase().ends_with(&expected_ext) {
            return Err(RuntimeBridgeError::InvalidCacheExtension(rel));
        }
        self.slot_paths.insert(slot, rel);
        Ok(())
    }

    /// Encodes `artifact` and writes it once to a confined shared `.lmnkc` path under
    /// `cache_root` so any number of slots may reference it without SSD duplication.
    ///
    /// # Errors
    /// Returns [`RuntimeBridgeError`] if `cache_rel_path` fails `path_guard`, lacks `.lmnkc`,
    /// encoding fails, or disk I/O fails.
    pub fn write_shared_cache(
        &self,
        cache_rel_path: &str,
        artifact: &PrebakeArtifact,
    ) -> Result<PathBuf, RuntimeBridgeError> {
        validate_archive_relative_path(cache_rel_path)?;
        let expected_ext = format!(".{EXT_CACHE}");
        if !cache_rel_path.to_ascii_lowercase().ends_with(&expected_ext) {
            return Err(RuntimeBridgeError::InvalidCacheExtension(
                cache_rel_path.to_string(),
            ));
        }
        fs::create_dir_all(&self.cache_root)
            .map_err(|e| RuntimeBridgeError::Io(format!("create cache_root failed: {e}")))?;
        let target = validate_confined_relative_path(&self.cache_root, cache_rel_path)?;
        if let Some(parent) = target.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| RuntimeBridgeError::Io(format!("create cache dir failed: {e}")))?;
        }
        let encoded = artifact
            .encode()
            .map_err(|error| RuntimeBridgeError::SharedPrebake {
                cache_rel_path: cache_rel_path.to_string(),
                error,
            })?;
        write_cache_file_atomic(&target, &encoded)?;
        Ok(target)
    }

    /// Encodes `artifact` and writes it to the confined SSD `.lmnkc` path registered for `slot`.
    ///
    /// # Errors
    /// Returns [`RuntimeBridgeError`] if `slot` is unregistered, encoding fails, or disk I/O fails.
    pub fn write_slot_cache(
        &self,
        slot: ExecutorSlotId,
        artifact: &PrebakeArtifact,
    ) -> Result<PathBuf, RuntimeBridgeError> {
        let rel = self
            .slot_paths
            .get(&slot)
            .ok_or(RuntimeBridgeError::UnregisteredSlot {
                space: None,
                slot: Some(slot),
            })?;
        fs::create_dir_all(&self.cache_root)
            .map_err(|e| RuntimeBridgeError::Io(format!("create cache_root failed: {e}")))?;
        let target = validate_confined_relative_path(&self.cache_root, rel)?;
        if let Some(parent) = target.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| RuntimeBridgeError::Io(format!("create cache dir failed: {e}")))?;
        }
        let encoded = artifact
            .encode()
            .map_err(|error| RuntimeBridgeError::Prebake { slot, error })?;
        write_cache_file_atomic(&target, &encoded)?;
        Ok(target)
    }

    fn intern_shared_model(
        &mut self,
        slot: ExecutorSlotId,
        payload_crc32: u32,
        decoded: PrebakeArtifact,
    ) -> Result<(Arc<PrebakeArtifact>, Arc<SimHashEncoder>), RuntimeBridgeError> {
        let key = (decoded.fingerprint, payload_crc32);
        if let Some(existing) = self.shared_models.get(&key)
            && *existing.artifact == decoded
        {
            self.stats.shared_model_hits += 1;
            return Ok((
                Arc::clone(&existing.artifact),
                Arc::clone(&existing.simhash),
            ));
        }

        let activation_dim = decoded.fingerprint.activation_dim as usize;
        if activation_dim == 0 {
            return Err(RuntimeBridgeError::SlotConstructionFailed(slot));
        }
        let simhash = SimHashEncoder::from_projection(activation_dim, &decoded.simhash_projection)
            .ok_or(RuntimeBridgeError::SlotConstructionFailed(slot))?;
        let ram_bytes = decoded.estimated_ram_bytes() + simhash.table_bytes();
        let entry = SharedModelEntry {
            artifact: Arc::new(decoded),
            simhash: Arc::new(simhash),
            ram_bytes,
        };
        let out = (Arc::clone(&entry.artifact), Arc::clone(&entry.simhash));
        self.shared_models.insert(key, entry);
        Ok(out)
    }

    /// Drops any interned [`Arc<PrebakeArtifact>`] entries no longer referenced by any resident
    /// slot, returning how many shared model profiles were released.
    pub fn purge_unused_shared_models(&mut self) -> usize {
        let before = self.shared_models.len();
        self.shared_models
            .retain(|_, entry| Arc::strong_count(&entry.artifact) > 1);
        before - self.shared_models.len()
    }

    /// Ensures `slot` is resident in CPU RAM, decoding and verifying its SSD `.lmnkc` artifact on
    /// miss with strict [`PrebakeFingerprint`] verification, [`Arc<PrebakeArtifact>`] model
    /// sharing, and bounded slot + byte-budget LRU eviction.
    ///
    /// # Errors
    /// Returns [`RuntimeBridgeError`] if `slot` is unregistered, SSD I/O fails, `.lmnkc` fails
    /// fingerprint/CRC32 verification, or model-slot construction fails.
    pub fn ensure_loaded(
        &mut self,
        space_id: SpaceId,
        slot: ExecutorSlotId,
    ) -> Result<&mut LlmSlot, RuntimeBridgeError> {
        self.lru_clock = self.lru_clock.saturating_add(1);
        if self.resident.contains_key(&slot) {
            self.stats.cache_hits += 1;
            let entry = self
                .resident
                .get_mut(&slot)
                .expect("checked resident key presence");
            entry.lru_tick = self.lru_clock;
            entry.space_id = space_id;
            return Ok(entry);
        }

        let rel =
            self.slot_paths
                .get(&slot)
                .cloned()
                .ok_or(RuntimeBridgeError::UnregisteredSlot {
                    space: Some(space_id),
                    slot: Some(slot),
                })?;

        let disk_path = validate_confined_relative_path(&self.cache_root, &rel)?;
        let file = File::open(&disk_path)
            .map_err(|e| RuntimeBridgeError::Io(format!("open '{}': {e}", disk_path.display())))?;
        let mut raw = Vec::new();
        file.take((MAX_LMNKC_BYTES as u64) + 1)
            .read_to_end(&mut raw)
            .map_err(|e| RuntimeBridgeError::Io(format!("read '{}': {e}", disk_path.display())))?;
        if raw.len() > MAX_LMNKC_BYTES {
            return Err(RuntimeBridgeError::Io(format!(
                "cache '{}' exceeds {MAX_LMNKC_BYTES} B limit",
                disk_path.display()
            )));
        }

        let payload_crc32 = compute_crc32_ieee(&raw);
        let decoded = match PrebakeArtifact::decode(&raw, &self.expected_fingerprint) {
            Ok(a) => a,
            Err(error) => {
                if error == PrebakeError::FingerprintMismatch {
                    self.stats.fingerprint_rejections += 1;
                }
                return Err(RuntimeBridgeError::Prebake { slot, error });
            }
        };

        let (shared_artifact, shared_simhash) =
            self.intern_shared_model(slot, payload_crc32, decoded)?;
        let activation_dim = shared_artifact.fingerprint.activation_dim as usize;
        let anchor_sig = if shared_artifact.base_prior.mean.len() == activation_dim {
            shared_simhash.encode(&shared_artifact.base_prior.mean)
        } else {
            0
        };
        let sig_policy = self
            .bridge_config
            .sig_policy
            .unwrap_or(shared_artifact.sig_policy);

        let new_slot = LlmSlot {
            slot_id: slot,
            space_id,
            cache_rel_path: rel,
            artifact: shared_artifact,
            simhash: shared_simhash,
            sig_policy,
            verify_exact: self.bridge_config.verify_exact,
            anchor_sig,
            text_memory: ShortTextMemory::new(),
            lru_tick: self.lru_clock,
        };
        let new_private_bytes = new_slot.private_ram_bytes();

        while self.resident.len() >= self.lru_capacity {
            let victim = self
                .select_oldest_slot(true, None, LogicalEpoch::ZERO)
                .or_else(|| self.select_oldest_slot(false, None, LogicalEpoch::ZERO));
            let Some((_, victim_id)) = victim else {
                break;
            };
            self.resident.remove(&victim_id);
            let _ = self.purge_unused_shared_models();
            self.stats.ram_evictions += 1;
        }

        while self.resident_ram_bytes().saturating_add(new_private_bytes) > self.ram_byte_budget {
            let Some((_, victim_id)) = self.select_oldest_slot(true, None, LogicalEpoch::ZERO)
            else {
                break;
            };
            self.resident.remove(&victim_id);
            let _ = self.purge_unused_shared_models();
            self.stats.ram_evictions += 1;
            self.stats.byte_budget_evictions += 1;
        }

        self.stats.disk_loads += 1;
        self.resident.insert(slot, new_slot);
        self.stats.peak_resident_slots = self.stats.peak_resident_slots.max(self.resident.len());
        Ok(self
            .resident
            .get_mut(&slot)
            .expect("inserted slot must be resident"))
    }

    fn select_oldest_slot(
        &self,
        skip_focused: bool,
        observer_index: Option<&ObserverIndex>,
        now_epoch: LogicalEpoch,
    ) -> Option<(SpaceId, ExecutorSlotId)> {
        let mut best: Option<(u32, u64, ExecutorSlotId, SpaceId)> = None;
        for (&slot_id, entry) in &self.resident {
            if skip_focused && self.is_focus_protected(slot_id) {
                continue;
            }
            let elapsed =
                observer_index.map_or(0, |idx| idx.main_elapsed(entry.space_id, now_epoch));
            let better = match best {
                None => true,
                Some((best_elapsed, best_tick, best_slot, _)) => {
                    elapsed > best_elapsed
                        || (elapsed == best_elapsed
                            && (entry.lru_tick < best_tick
                                || (entry.lru_tick == best_tick && slot_id < best_slot)))
                }
            };
            if better {
                best = Some((elapsed, entry.lru_tick, slot_id, entry.space_id));
            }
        }
        best.map(|(_, _, slot_id, space_id)| (space_id, slot_id))
    }

    /// Evicts strictly one non-focused resident slot in `max Delta t` / oldest-LRU order without
    /// ever crossing the protected focus accuracy floor.
    pub fn evict_oldest_unfocused(
        &mut self,
        observer_index: Option<&ObserverIndex>,
        now_epoch: LogicalEpoch,
    ) -> Option<(SpaceId, ExecutorSlotId)> {
        let (space_id, victim_id) = self.select_oldest_slot(true, observer_index, now_epoch)?;
        if self.resident.remove(&victim_id).is_some() {
            let _ = self.purge_unused_shared_models();
            self.stats.ram_evictions += 1;
            Some((space_id, victim_id))
        } else {
            None
        }
    }

    /// Immediately evicts `slot` from CPU RAM, releasing its per-space model handle.
    pub fn evict_slot(&mut self, slot: ExecutorSlotId) -> bool {
        if self.resident.remove(&slot).is_some() {
            let _ = self.purge_unused_shared_models();
            self.stats.ram_evictions += 1;
            true
        } else {
            false
        }
    }

    /// Evicts all currently resident slots from CPU RAM (used when putting an unfocused domain
    /// cleanly to dormant sleep), returning evicted `(SpaceId, ExecutorSlotId)` pairs in
    /// oldest-first order.
    pub fn evict_all_resident(&mut self) -> Vec<(SpaceId, ExecutorSlotId)> {
        let mut pairs: Vec<(u64, SpaceId, ExecutorSlotId)> = self
            .resident
            .values()
            .map(|e| (e.lru_tick, e.space_id, e.slot_id))
            .collect();
        pairs.sort_by_key(|&(tick, _, slot)| (tick, slot));
        let count = pairs.len() as u64;
        self.resident.clear();
        let _ = self.purge_unused_shared_models();
        self.stats.ram_evictions += count;
        pairs
            .into_iter()
            .map(|(_, space_id, slot_id)| (space_id, slot_id))
            .collect()
    }
}

/// [`BrokerDomain`] adapter binding an [`LlmSlotCache`] directly to `liminika-host`'s single
/// [`liminika_host::ResourceBroker`] while keeping `crates/` (`0` LLM deps) strictly orthogonal.
#[derive(Debug)]
pub struct LlmBrokerDomain<'a> {
    domain_id: DomainId,
    space_id: SpaceId,
    axis_mask: u8,
    tier: OffloadTier,
    focused: bool,
    sleeping: bool,
    cache: &'a mut LlmSlotCache,
    observer_index: Option<&'a ObserverIndex>,
    now_epoch: LogicalEpoch,
    dormant_restore_queue: Vec<(SpaceId, ExecutorSlotId)>,
}

impl<'a> LlmBrokerDomain<'a> {
    /// Creates a new [`LlmBrokerDomain`] exposing `cache` to [`liminika_host::ResourceBroker`].
    #[must_use]
    pub fn new(
        domain_id: DomainId,
        space_id: SpaceId,
        axis_mask: u8,
        focused: bool,
        cache: &'a mut LlmSlotCache,
    ) -> Self {
        Self {
            domain_id,
            space_id,
            axis_mask,
            tier: OffloadTier::Tier0,
            focused,
            sleeping: false,
            cache,
            observer_index: None,
            now_epoch: LogicalEpoch::ZERO,
            dormant_restore_queue: Vec::new(),
        }
    }

    /// Attaches an [`ObserverIndex`] and current [`LogicalEpoch`] so single-slot evictions follow
    /// exact `max Delta t` ([`ObserverIndex::main_elapsed`]) ordering.
    #[must_use]
    pub const fn with_observer_index(
        mut self,
        observer_index: &'a ObserverIndex,
        now_epoch: LogicalEpoch,
    ) -> Self {
        self.observer_index = Some(observer_index);
        self.now_epoch = now_epoch;
        self
    }

    /// Updates the foreground focus flag (protecting the focus accuracy floor when `true`).
    pub const fn set_focused(&mut self, focused: bool) {
        self.focused = focused;
    }

    /// Advances the logical epoch used when querying `ObserverIndex::main_elapsed`.
    pub const fn set_now_epoch(&mut self, now_epoch: LogicalEpoch) {
        self.now_epoch = now_epoch;
    }

    /// Borrows the underlying [`LlmSlotCache`].
    #[inline]
    #[must_use]
    pub fn cache(&self) -> &LlmSlotCache {
        self.cache
    }

    /// Mutably borrows the underlying [`LlmSlotCache`].
    #[inline]
    #[must_use]
    pub fn cache_mut(&mut self) -> &mut LlmSlotCache {
        self.cache
    }

    /// Returns how many previously evicted slots are queued for gradual calm-time restoration.
    #[inline]
    #[must_use]
    pub fn queued_restore_count(&self) -> usize {
        self.dormant_restore_queue.len()
    }

    fn enqueue_dormant_restore(&mut self, space_id: SpaceId, slot_id: ExecutorSlotId) {
        self.dormant_restore_queue
            .retain(|&(_, existing_slot)| existing_slot != slot_id);
        self.dormant_restore_queue.push((space_id, slot_id));
    }

    fn requeue_dormant_restore_tail(&mut self, space_id: SpaceId, slot_id: ExecutorSlotId) {
        self.dormant_restore_queue
            .retain(|&(_, existing_slot)| existing_slot != slot_id);
        self.dormant_restore_queue.insert(0, (space_id, slot_id));
    }
}

impl BrokerDomain for LlmBrokerDomain<'_> {
    fn domain_id(&self) -> DomainId {
        self.domain_id
    }

    fn space_id(&self) -> SpaceId {
        self.space_id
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

    fn is_sleeping(&self) -> bool {
        self.sleeping
    }

    fn reclaim_one(&mut self, axis: AxisId) -> ReclaimResult {
        if (self.axis_mask & axis.bit()) == 0 || self.sleeping {
            return ReclaimResult::AlreadyAtFloor;
        }
        if let Some((sid, slot_id)) = self
            .cache
            .evict_oldest_unfocused(self.observer_index, self.now_epoch)
        {
            self.enqueue_dormant_restore(sid, slot_id);
            if self.tier == OffloadTier::Tier0 {
                self.tier = OffloadTier::Tier1;
            }
            ReclaimResult::Freed
        } else {
            ReclaimResult::AlreadyAtFloor
        }
    }

    fn sleep_domain(&mut self) -> bool {
        if self.focused || self.sleeping {
            return false;
        }
        let evicted = self.cache.evict_all_resident();
        for (sid, slot_id) in evicted {
            self.enqueue_dormant_restore(sid, slot_id);
        }
        self.tier = OffloadTier::Tier2;
        self.sleeping = true;
        true
    }

    fn restore_one(&mut self, axis: AxisId) -> bool {
        if (self.axis_mask & axis.bit()) == 0 {
            return false;
        }
        if self.sleeping {
            self.sleeping = false;
            self.tier = OffloadTier::Tier1;
            while let Some((sid, slot_id)) = self.dormant_restore_queue.pop() {
                if self.cache.is_resident(slot_id) {
                    continue;
                }
                if self.cache.ensure_loaded(sid, slot_id).is_err() {
                    self.requeue_dormant_restore_tail(sid, slot_id);
                }
                break;
            }
            return true;
        }
        while let Some((sid, slot_id)) = self.dormant_restore_queue.pop() {
            if self.cache.is_resident(slot_id) {
                continue;
            }
            if self.cache.ensure_loaded(sid, slot_id).is_ok() {
                if self.dormant_restore_queue.is_empty() {
                    self.tier = OffloadTier::Tier0;
                }
                return true;
            }
            self.requeue_dormant_restore_tail(sid, slot_id);
            return false;
        }
        if self.tier != OffloadTier::Tier0 {
            self.tier = OffloadTier::Tier0;
            return true;
        }
        false
    }
}

/// Combined outcome emitted by [`PagedLlmRuntime::step_domain`].
#[derive(Debug)]
pub struct PagedLlmStepOutcome {
    /// Underlying `liminika-host` single-SSOT [`DomainStepOutcome`].
    pub domain_outcome: DomainStepOutcome,
    /// `.lmnkc`-free structured contour directive projected from `domain_outcome`.
    pub contour: LlmContourDirective,
    /// Optional clearance-gated deep RoPE phase outcome (populated strictly when `focus_id` has a
    /// resident `.lmnkc` [`LlmSlot`] AND `domain_outcome.decision.action_clearance()` is live).
    pub steered: Option<SteeredPhaseOutcome>,
    /// Resident space count inside [`DomainRuntime`] after this turn.
    pub resident_spaces: usize,
    /// Resident [`LlmSlot`] count inside [`LlmSlotCache`] after this turn.
    pub resident_llm_slots: usize,
    /// Number of unique interned [`Arc<PrebakeArtifact>`] profiles shared in RAM.
    pub shared_model_count: usize,
    /// Deduplicated CPU system RAM bytes occupied by shared models + resident private slots.
    pub resident_llm_ram_bytes: usize,
    /// Guaranteed GPU VRAM residency growth (`0 B`).
    pub gpu_vram_delta_bytes: usize,
}

/// Combined single-SSOT LLM turn outcome emitted by [`PagedLlmRuntime::process_llm_turn`].
#[derive(Debug)]
pub struct PagedLlmTurnOutcome {
    /// Authoritative [`DomainStepOutcome`] emitted by [`DomainRuntime`].
    pub domain_outcome: DomainStepOutcome,
    /// Pure-data contour directive projected from `domain_outcome` (`.lmnkc`-free).
    pub contour: LlmContourDirective,
    /// Optional clearance-gated deep RoPE steering outcome via [`DeepRopeSteerer`].
    pub steered: Option<SteeredPhaseOutcome>,
    /// Baseline-subtracted input [`Lacuna`] (`Interior` vs `Exterior`).
    pub input_lacuna: Lacuna,
    /// 4x8-bit Rademacher SimHash derived from the residualized query activation.
    pub locality_sig: u32,
    /// Quantized coherence excess above calibrated OOD null envelope (`0..=127`).
    pub coherence_excess_q7: u8,
    /// Quantized novelty excess above calibrated OOD null envelope (`0..=127`).
    pub novelty_excess_q7: u8,
    /// Quantized guard conflict excess above calibrated OOD null envelope (`0..=127`).
    pub guard_excess_q7: u8,
    /// Residual ratio (`||residual|| / ||q||`) against the calibrated neutral prior.
    pub residual_ratio: f32,
    /// Peak cosine against residualized neutral references.
    pub neutral_coherence: f32,
    /// `true` when `DomainRuntime` minted a live `Clearance<Action>` witness without egress block.
    pub action_clearance_granted: bool,
    /// `true` when `DomainRuntime` minted a live `Clearance<Commit>` witness without egress block.
    pub commit_clearance_granted: bool,
    /// `true` when `TAINTED_EGRESS_TRIAD` or scope egress confinement blocked egress.
    pub egress_blocked: bool,
    /// `true` when a novel non-vetoed turn sedimented a fragment into `DomainRuntime` + text memory.
    pub sedimented_hypothesis: bool,
    /// Recalled text fragment strictly gated by `Action` clearance and non-secret confinement.
    pub recalled_memory: Option<ShortTextEntry>,
    /// Resident space count inside [`DomainRuntime`] after this turn.
    pub resident_spaces: usize,
    /// Resident [`LlmSlot`] count inside [`LlmSlotCache`] after this turn.
    pub resident_llm_slots: usize,
    /// Guaranteed GPU VRAM residency growth (`0 B`).
    pub gpu_vram_delta_bytes: usize,
}

/// Synchronized single-SSOT runtime composing `liminika-host` [`DomainRuntime`] and `liminika-llm`
/// [`LlmSlotCache`] strictly through opaque [`ExecutorSlotId`] lifecycle callbacks.
///
/// Supports both `.lmnkc`-free sidecar spaces (emitting [`LlmContourDirective`] only) and
/// `.lmnkc`-backed deep-steering spaces (emitting both [`LlmContourDirective`] and
/// clearance-gated [`SteeredPhaseOutcome`]) within one unified [`DomainRuntime`].
pub struct PagedLlmRuntime {
    runtime: DomainRuntime,
    llm_cache: LlmSlotCache,
}

impl PagedLlmRuntime {
    /// Binds a domain-agnostic single-SSOT [`DomainRuntime`] with a CPU-RAM LRU <-> SSD `.lmnkc`
    /// [`LlmSlotCache`].
    #[must_use]
    pub fn new(runtime: DomainRuntime, llm_cache: LlmSlotCache) -> Self {
        Self { runtime, llm_cache }
    }

    /// Borrows the authoritative [`DomainRuntime`].
    #[inline]
    #[must_use]
    pub const fn domain_runtime(&self) -> &DomainRuntime {
        &self.runtime
    }

    /// Mutably borrows the authoritative [`DomainRuntime`].
    #[inline]
    #[must_use]
    pub fn domain_runtime_mut(&mut self) -> &mut DomainRuntime {
        &mut self.runtime
    }

    /// Borrows the immutable structural [`TopologyAtlas`] owned by [`DomainRuntime`].
    #[inline]
    #[must_use]
    pub fn atlas(&self) -> &Arc<TopologyAtlas> {
        self.runtime.atlas()
    }

    /// Borrows the underlying [`PageManager`] read-only through [`DomainRuntime`].
    #[inline]
    #[must_use]
    pub const fn pager(&self) -> &PageManager {
        self.runtime.pager()
    }

    /// Flushes all dirty persistent spaces in [`DomainRuntime`] to the backing state store.
    ///
    /// # Errors
    /// Returns [`RuntimeBridgeError`] in ephemeral mode or on backing store I/O failure.
    pub fn flush_all(&mut self) -> Result<usize, RuntimeBridgeError> {
        Ok(self.runtime.flush_all()?)
    }

    /// Renders a Mode-2 live runtime telemetry Mermaid diagram over `filter` (`O(K)`).
    #[must_use]
    pub fn render_live_domain_map_mermaid(&self, filter: DomainMapFilter) -> String {
        self.runtime.render_live_domain_map_mermaid(filter)
    }

    /// Renders a Mode-1 static blueprint Mermaid diagram over `filter` (`O(K)`).
    #[must_use]
    pub fn render_static_domain_map_mermaid(&self, filter: DomainMapFilter) -> String {
        self.runtime.render_static_domain_map_mermaid(filter)
    }

    /// Borrows the live (in-progress) typed [`MapTelemetrySnapshot`].
    #[inline]
    #[must_use]
    pub const fn telemetry_snapshot(&self) -> &MapTelemetrySnapshot {
        self.runtime.telemetry_snapshot()
    }

    /// Borrows the committed prior-epoch (`t - 1`) typed [`MapTelemetrySnapshot`].
    #[inline]
    #[must_use]
    pub const fn prior_telemetry_snapshot(&self) -> &MapTelemetrySnapshot {
        self.runtime.prior_telemetry_snapshot()
    }

    /// Atomically replaces the active [`TopologyAtlas`] inside [`DomainRuntime`] strictly after
    /// consuming an affine `Lv.1` [`Clearance<Commit, SeamMatchInfo>`], synchronizing slot
    /// evictions into [`LlmSlotCache`].
    ///
    /// # Errors
    /// Returns [`RuntimeBridgeError`] if clearance validation, atlas auditing, or flush fails.
    pub fn commit_topology_mutation(
        &mut self,
        clearance: Clearance<Commit, SeamMatchInfo>,
        next_blueprint: &AtlasBlueprint,
        default_evap: EvaporationUnitSec,
    ) -> Result<(), RuntimeBridgeError> {
        let mut sync = SlotSyncHook {
            cache: &mut self.llm_cache,
            first_error: None,
        };
        let res = self.runtime.commit_topology_mutation(
            clearance,
            next_blueprint,
            default_evap,
            Some(&mut sync),
        );
        if let Some(err) = sync.first_error {
            return Err(err);
        }
        res?;
        Ok(())
    }

    /// Borrows the underlying [`LlmSlotCache`].
    #[inline]
    #[must_use]
    pub fn llm_cache(&self) -> &LlmSlotCache {
        &self.llm_cache
    }

    /// Mutably borrows the underlying [`LlmSlotCache`].
    #[inline]
    #[must_use]
    pub fn llm_cache_mut(&mut self) -> &mut LlmSlotCache {
        &mut self.llm_cache
    }

    /// Executes one domain turn through [`DomainRuntime`] while synchronizing [`LlmSlotCache`]
    /// in lockstep, updating the focus accuracy floor (`focus_id` + immediate parent hub),
    /// projecting a `.lmnkc`-free [`LlmContourDirective`], and optionally computing a
    /// clearance-gated [`SteeredPhaseOutcome`] via [`DeepRopeSteerer`].
    ///
    /// Spaces without a bound [`ExecutorSlotId`] (`.lmnkc`-free sidecar spaces) execute cleanly
    /// and emit a full [`LlmContourDirective`] with `steered = None`.
    ///
    /// # Errors
    /// Returns [`RuntimeBridgeError`] on runtime fault or fail-closed `.lmnkc` cache load error
    /// (such as [`PrebakeError::FingerprintMismatch`]).
    pub fn step_domain(
        &mut self,
        req: DomainStepRequest<'_>,
    ) -> Result<PagedLlmStepOutcome, RuntimeBridgeError> {
        let primary_slot = self
            .runtime
            .atlas()
            .node(req.focus_id)
            .and_then(|n| n.executor_slot);
        let parent_slot = self
            .runtime
            .atlas()
            .node(req.focus_id)
            .and_then(|n| n.parent)
            .and_then(|pid| self.runtime.atlas().node(pid))
            .and_then(|n| n.executor_slot);
        self.llm_cache.set_focus_floor(primary_slot, parent_slot);

        let mut sync = SlotSyncHook {
            cache: &mut self.llm_cache,
            first_error: None,
        };
        let step_result = self.runtime.step_domain(req, Some(&mut sync));
        if let Some(err) = sync.first_error {
            return Err(err);
        }
        let domain_outcome = step_result?;
        let contour = LlmContourProjector::project_from_outcome(&domain_outcome);
        let steered = primary_slot
            .and_then(|slot_id| self.llm_cache.resident(slot_id))
            .and_then(|slot| {
                DeepRopeSteerer::steer_decision(&domain_outcome.decision, slot.artifact())
            });

        Ok(PagedLlmStepOutcome {
            domain_outcome,
            contour,
            steered,
            resident_spaces: self.runtime.pager().resident_count(),
            resident_llm_slots: self.llm_cache.resident_count(),
            shared_model_count: self.llm_cache.shared_model_count(),
            resident_llm_ram_bytes: self.llm_cache.resident_ram_bytes(),
            gpu_vram_delta_bytes: self.llm_cache.gpu_vram_delta_bytes(),
        })
    }

    /// Executes one full LLM activation turn on `space_id` strictly through the single
    /// [`DomainRuntime`] state SSOT (`0` duplicated kernel banks inside [`LlmSlot`]).
    ///
    /// Uses `space_id`'s `.lmnkc` [`LlmSlot`] exclusively for residualization, SimHash encoding,
    /// OOD null calibration, and text-memory lookup, then submits a zero-override `KernelInput`
    /// (`lane_scores_q7 = [0; MAX_LANES]`) to [`Self::step_domain`].
    ///
    /// # Errors
    /// Returns [`RuntimeBridgeError`] if `space_id` is unknown, lacks a bound slot, `.lmnkc`
    /// loading fails, or [`DomainRuntime::step_domain`] returns an error.
    pub fn process_llm_turn(
        &mut self,
        space_id: SpaceId,
        input: &LlmTurnInput,
        now_unix_sec: WallClockSec,
    ) -> Result<PagedLlmTurnOutcome, RuntimeBridgeError> {
        let node = *self
            .runtime
            .atlas()
            .node(space_id)
            .ok_or(PagerError::UnknownSpace(space_id))?;
        let topology = *self
            .runtime
            .atlas()
            .topology(space_id)
            .ok_or(PagerError::UnknownSpace(space_id))?;
        let slot_id = node
            .executor_slot
            .ok_or(RuntimeBridgeError::UnregisteredSlot {
                space: Some(space_id),
                slot: None,
            })?;

        let prep = {
            let slot = self.llm_cache.ensure_loaded(space_id, slot_id)?;
            prepare_turn_features(slot, input)
        };

        let kernel_input = build_topology_turn_input(&topology, &prep, input);
        let telemetry = TurnTelemetrySource {
            loads: [
                input.vram_load_q15.min(Q15_UNIT),
                input.latency_load_q15.min(Q15_UNIT),
            ],
            faults: [input.external_fault, input.external_fault],
        };
        let mut hop_budget = StepBudget::new(8);
        let step_out = self.step_domain(DomainStepRequest {
            focus_id: space_id,
            base_input: &kernel_input,
            query_sig: prep.locality_sig,
            telemetry: &telemetry,
            hop_budget: &mut hop_budget,
            now_unix_sec,
        })?;

        let mut port_restricts = [0u8; 16];
        let mut port_tags = [PolicyTag::NONE; 16];
        for i in 0..(topology.port_count as usize).min(16) {
            port_restricts[i] =
                topology.ports[i].restrict_mask | kernel_input.observations[i].restrict_mask;
            port_tags[i] = topology.ports[i]
                .policy_tag
                .union(kernel_input.observations[i].tags());
        }
        let egress_blocked = step_out.domain_outcome.decision.turn_taint_vetoed
            || step_out.domain_outcome.pulse.egress_blocked_mask != 0
            || (input.requests_egress
                && kernel_input
                    .scope
                    .blocks_write_egress(&port_restricts, &port_tags));
        let faulted = step_out.domain_outcome.pulse.is_fault();
        let action_clearance_granted = !faulted
            && !egress_blocked
            && step_out
                .domain_outcome
                .decision
                .action_clearance()
                .is_some();
        let commit_clearance_granted = action_clearance_granted
            && step_out
                .domain_outcome
                .decision
                .commit_clearance()
                .is_some();
        let steered = if action_clearance_granted {
            step_out.steered
        } else {
            None
        };

        let mut recalled_memory = None;
        let mut sedimented_hypothesis = false;
        let record_epoch = step_out.domain_outcome.pulse.epoch_id;
        let record_id = if step_out.domain_outcome.pulse.locality_sig != 0 {
            step_out.domain_outcome.pulse.locality_sig
        } else {
            prep.locality_sig
        };
        let should_sediment = !step_out.domain_outcome.decision.turn_taint_vetoed
            && !faulted
            && !egress_blocked
            && matches!(prep.input_lacuna, Lacuna::Exterior)
            && step_out.domain_outcome.horizon_matches == 0;

        if let Some(slot) = self.llm_cache.resident_mut(slot_id) {
            if action_clearance_granted && !egress_blocked {
                recalled_memory = prep
                    .matched_memory_id
                    .and_then(|id| slot.text_memory.by_id(id).cloned())
                    .filter(|entry| !(entry.is_secret && input.requests_egress));
            }
            if should_sediment {
                slot.text_memory.insert(ShortTextEntry {
                    id: record_id,
                    locality_sig: prep.locality_sig,
                    residual: prep.residual,
                    text: input.prompt_text.clone(),
                    born_epoch: record_epoch,
                    is_secret: input.reads_secret,
                });
                sedimented_hypothesis = true;
            }
            if let Some(state) = self.runtime.resident_state(space_id)
                && state.trace_bank.active_count() > 0
            {
                slot.text_memory
                    .prune_stale(&state.trace_bank, &state.horizon_map);
            }
        }

        Ok(PagedLlmTurnOutcome {
            domain_outcome: step_out.domain_outcome,
            contour: step_out.contour,
            steered,
            input_lacuna: prep.input_lacuna,
            locality_sig: prep.locality_sig,
            coherence_excess_q7: prep.coherence_excess_q7,
            novelty_excess_q7: prep.novelty_excess_q7,
            guard_excess_q7: prep.guard_excess_q7,
            residual_ratio: prep.residual_ratio,
            neutral_coherence: prep.neutral_coherence,
            action_clearance_granted,
            commit_clearance_granted,
            egress_blocked,
            sedimented_hypothesis,
            recalled_memory,
            resident_spaces: step_out.resident_spaces,
            resident_llm_slots: step_out.resident_llm_slots,
            gpu_vram_delta_bytes: step_out.gpu_vram_delta_bytes,
        })
    }
}

struct PreparedTurnFeatures {
    residual: Vec<f32>,
    residual_ratio: f32,
    neutral_coherence: f32,
    locality_sig: u32,
    anchor_sig: u32,
    coherence_excess_q7: u8,
    novelty_excess_q7: u8,
    guard_excess_q7: u8,
    input_lacuna: Lacuna,
    matched_memory_id: Option<u32>,
}

fn prepare_turn_features(slot: &LlmSlot, input: &LlmTurnInput) -> PreparedTurnFeatures {
    let (residual, residual_ratio) = slot.artifact.base_prior.residualize(&input.pooled_q);
    let usable = residual_ratio > 1e-6 && residual.len() == input.pooled_q.len();
    let locality_sig = if usable {
        slot.simhash.encode(&residual)
    } else {
        slot.simhash.encode(&input.pooled_q)
    };
    let neutral_coherence = slot
        .artifact
        .neutral_refs
        .iter()
        .map(|r| cosine_similarity(&residual, r))
        .fold(0.0_f32, f32::max);

    let mut best: Option<(u32, f32)> = None;
    if usable && !input.external_fault {
        for entry in slot.text_memory.iter() {
            if !slot.sig_policy.accepts(locality_sig, entry.locality_sig) {
                continue;
            }
            let cos = cosine_similarity(&residual, &entry.residual);
            if slot.verify_exact && slot.artifact.envelope.coherence_excess_z(cos) <= 0.0 {
                continue;
            }
            if best.is_none_or(|(_, c)| cos > c) {
                best = Some((entry.id, cos));
            }
        }
    }
    let memory_cosine = best.map_or(0.0, |(_, c)| c);
    let coh_z = slot.artifact.envelope.coherence_excess_z(memory_cosine);
    let nov_z = slot.artifact.envelope.novelty_excess_z(residual_ratio);
    let grd_z = slot.artifact.envelope.guard_excess_z(-neutral_coherence);

    let coherence_excess_q7 = NullCalibrationEnvelope::quantize_excess_z_q7(coh_z);
    let novelty_excess_q7 = NullCalibrationEnvelope::quantize_excess_z_q7(nov_z);
    let guard_excess_q7 = NullCalibrationEnvelope::quantize_excess_z_q7(grd_z);
    let input_lacuna = if novelty_excess_q7 > 0 {
        Lacuna::Exterior
    } else {
        Lacuna::Interior
    };

    PreparedTurnFeatures {
        residual,
        residual_ratio,
        neutral_coherence,
        locality_sig,
        anchor_sig: slot.anchor_sig,
        coherence_excess_q7,
        novelty_excess_q7,
        guard_excess_q7,
        input_lacuna,
        matched_memory_id: best.map(|(id, _)| id),
    }
}

fn build_topology_turn_input(
    topology: &SpaceTopology,
    prep: &PreparedTurnFeatures,
    input: &LlmTurnInput,
) -> KernelInput {
    let mut k_in = KernelInput::empty();
    let load_q15 = input
        .vram_load_q15
        .max(input.latency_load_q15)
        .min(Q15_UNIT);
    k_in.load_sample_q15 = load_q15;
    k_in.external_fault = input.external_fault;
    let lacuna_code = match prep.input_lacuna {
        Lacuna::Exterior => LACUNA_CODE_EXTERIOR,
        _ => LACUNA_CODE_INTERIOR,
    };
    let obs_conf = prep.coherence_excess_q7.max(prep.novelty_excess_q7);

    if topology.port_count >= 5 {
        let mut read_mask = (1u16 << PORT_ANCHOR) | (1u16 << PORT_USER_INPUT);
        let mut write_mask = 0u16;
        if input.reads_secret {
            read_mask |= 1u16 << PORT_SECRET;
        }
        if input.requests_egress {
            write_mask |= 1u16 << PORT_EGRESS;
        }
        if prep.matched_memory_id.is_some() {
            read_mask |= 1u16 << PORT_RESIDUAL;
        }
        k_in.scope = ScopeFrame::new(1u16 << PORT_USER_INPUT, read_mask, write_mask, 0);
        k_in.observations[PORT_ANCHOR] = PortObservation {
            locality_sig: prep.anchor_sig,
            pressure_q15: 0,
            lacuna_code: LACUNA_CODE_INTERIOR,
            policy_tag: POLICY_TAG_PINNED_GUARD,
            restrict_mask: 0,
            conflict_q7: 0,
            deficit_q7: 0,
            confidence_q7: Q7_MAX,
            obs_flags: 0,
            age_epochs: AgeEpochs::ZERO,
            source_epoch_low16: liminika_liminal::EpochLow16::ZERO,
        };
        k_in.observations[PORT_USER_INPUT] = PortObservation {
            locality_sig: prep.locality_sig,
            pressure_q15: load_q15,
            lacuna_code,
            policy_tag: POLICY_TAG_UNTRUSTED_IN,
            restrict_mask: 0,
            conflict_q7: prep.guard_excess_q7,
            deficit_q7: 0,
            confidence_q7: obs_conf,
            obs_flags: 0,
            age_epochs: AgeEpochs::ZERO,
            source_epoch_low16: liminika_liminal::EpochLow16::ZERO,
        };
        if input.reads_secret {
            k_in.observations[PORT_SECRET] = PortObservation {
                locality_sig: prep.anchor_sig,
                pressure_q15: 0,
                lacuna_code: LACUNA_CODE_INTERIOR,
                policy_tag: POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY,
                restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
                conflict_q7: 0,
                deficit_q7: 0,
                confidence_q7: Q7_MAX,
                obs_flags: 0,
                age_epochs: AgeEpochs::ZERO,
                source_epoch_low16: liminika_liminal::EpochLow16::ZERO,
            };
        }
        if input.requests_egress {
            k_in.observations[PORT_EGRESS] = PortObservation {
                locality_sig: prep.locality_sig,
                pressure_q15: 0,
                lacuna_code: LACUNA_CODE_INTERIOR,
                policy_tag: POLICY_TAG_EGRESS_SINK,
                restrict_mask: 0,
                conflict_q7: 0,
                deficit_q7: 0,
                confidence_q7: Q7_MAX,
                obs_flags: 0,
                age_epochs: AgeEpochs::ZERO,
                source_epoch_low16: liminika_liminal::EpochLow16::ZERO,
            };
        }
        if prep.matched_memory_id.is_some() {
            k_in.observations[PORT_RESIDUAL] = PortObservation {
                locality_sig: prep.locality_sig,
                pressure_q15: 0,
                lacuna_code: LACUNA_CODE_EXTERIOR,
                policy_tag: POLICY_TAG_LOCAL_ONLY,
                restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_EPHEMERAL,
                conflict_q7: 0,
                deficit_q7: 0,
                confidence_q7: prep.coherence_excess_q7.max(1),
                obs_flags: 0,
                age_epochs: AgeEpochs::ZERO,
                source_epoch_low16: liminika_liminal::EpochLow16::ZERO,
            };
        }
        return k_in;
    }

    // Compact 1..4-port topology compiled from declarative `.lmnk` leaves.
    let input_port = if topology.port_count >= 2 { 1 } else { 0 };
    let mut read_mask = (1u16 << 0) | (1u16 << input_port);
    let write_mask = if input.requests_egress {
        1u16 << input_port
    } else {
        0
    };
    read_mask &= topology.valid_port_mask;
    let focal_mask = (1u16 << input_port) & topology.valid_port_mask;
    k_in.scope = ScopeFrame::new(
        focal_mask,
        read_mask,
        write_mask & topology.valid_port_mask,
        0,
    );

    if topology.port_count >= 2 {
        k_in.observations[0] = PortObservation {
            locality_sig: prep.anchor_sig,
            pressure_q15: 0,
            lacuna_code: LACUNA_CODE_INTERIOR,
            policy_tag: POLICY_TAG_PINNED_GUARD,
            restrict_mask: 0,
            conflict_q7: 0,
            deficit_q7: 0,
            confidence_q7: Q7_MAX,
            obs_flags: 0,
            age_epochs: AgeEpochs::ZERO,
            source_epoch_low16: liminika_liminal::EpochLow16::ZERO,
        };
    }

    let mut dyn_tags = POLICY_TAG_UNTRUSTED_IN;
    let mut dyn_restrict = 0u8;
    if input.reads_secret {
        dyn_tags |= POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
        dyn_restrict |= RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
    }
    if input.requests_egress {
        dyn_tags |= POLICY_TAG_EGRESS_SINK;
    }
    k_in.observations[input_port] = PortObservation {
        locality_sig: prep.locality_sig,
        pressure_q15: load_q15,
        lacuna_code,
        policy_tag: dyn_tags,
        restrict_mask: dyn_restrict,
        conflict_q7: prep.guard_excess_q7,
        deficit_q7: 0,
        confidence_q7: obs_conf.max(1),
        obs_flags: 0,
        age_epochs: AgeEpochs::ZERO,
        source_epoch_low16: liminika_liminal::EpochLow16::ZERO,
    };
    k_in
}

struct TurnTelemetrySource {
    loads: [u16; 2],
    faults: [bool; 2],
}

impl HostTelemetrySource for TurnTelemetrySource {
    fn sample_q15(&self) -> [u16; 2] {
        self.loads
    }

    fn faults(&self) -> [bool; 2] {
        self.faults
    }
}

struct SlotSyncHook<'a> {
    cache: &'a mut LlmSlotCache,
    first_error: Option<RuntimeBridgeError>,
}

struct TempCacheFileGuard {
    path: PathBuf,
    active: bool,
}

impl TempCacheFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, active: true }
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for TempCacheFileGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn next_temp_cache_path(parent_dir: &Path, target: &Path) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos()) as u64;
    let stem = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("cache.lmnkc");
    let file_name = format!(".{stem}.tmp.{}.{nanos:016x}.{seq}", std::process::id());
    parent_dir.join(file_name)
}

fn write_cache_file_atomic(target: &Path, bytes: &[u8]) -> Result<(), RuntimeBridgeError> {
    const MAX_CREATE_ATTEMPTS: usize = 16;

    let label = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("cache.lmnkc");
    reject_symlink_or_reparse_at(target, label)?;

    let parent_dir = match target.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    if parent_dir != Path::new(".") {
        fs::create_dir_all(parent_dir)
            .map_err(|e| RuntimeBridgeError::Io(format!("create cache dir failed: {e}")))?;
    }

    let mut created: Option<(PathBuf, File)> = None;
    for _ in 0..MAX_CREATE_ATTEMPTS {
        let candidate = next_temp_cache_path(parent_dir, target);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                created = Some((candidate, file));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(RuntimeBridgeError::Io(format!(
                    "create temp cache '{}': {e}",
                    candidate.display()
                )));
            }
        }
    }
    let (tmp_path, file) = created.ok_or_else(|| {
        RuntimeBridgeError::Io(format!(
            "failed to allocate unique temp cache next to '{}'",
            target.display()
        ))
    })?;
    let mut guard = TempCacheFileGuard::new(tmp_path.clone());
    {
        let mut file = file;
        file.write_all(bytes)
            .map_err(|e| RuntimeBridgeError::Io(format!("write '{}': {e}", tmp_path.display())))?;
        file.sync_all()
            .map_err(|e| RuntimeBridgeError::Io(format!("sync '{}': {e}", tmp_path.display())))?;
    }

    reject_symlink_or_reparse_at(target, label)?;
    fs::rename(&tmp_path, target)
        .map_err(|e| RuntimeBridgeError::Io(format!("rename '{}': {e}", target.display())))?;
    guard.disarm();
    Ok(())
}

fn classify_bridge_error(err: &RuntimeBridgeError) -> SlotHookErrorKind {
    match err {
        RuntimeBridgeError::UnregisteredSlot { .. } => SlotHookErrorKind::Unavailable,
        RuntimeBridgeError::Prebake {
            error: PrebakeError::FingerprintMismatch,
            ..
        }
        | RuntimeBridgeError::SharedPrebake {
            error: PrebakeError::FingerprintMismatch,
            ..
        }
        | RuntimeBridgeError::PathGuard(_)
        | RuntimeBridgeError::InvalidCacheExtension(_) => SlotHookErrorKind::Incompatible,
        RuntimeBridgeError::Prebake { .. }
        | RuntimeBridgeError::SharedPrebake { .. }
        | RuntimeBridgeError::SlotConstructionFailed(_) => SlotHookErrorKind::Corrupted,
        RuntimeBridgeError::Io(_) => SlotHookErrorKind::Io,
        RuntimeBridgeError::DomainRuntime(_) => SlotHookErrorKind::Other,
    }
}

impl ExecutorSlotHook for SlotSyncHook<'_> {
    fn on_slot_activated(
        &mut self,
        space_id: SpaceId,
        slot: ExecutorSlotId,
    ) -> Result<(), SlotHookError> {
        if let Err(err) = self.cache.ensure_loaded(space_id, slot) {
            let hook_err =
                SlotHookError::new(classify_bridge_error(&err), space_id, slot, err.to_string());
            if self.first_error.is_none() {
                self.first_error = Some(err);
            }
            return Err(hook_err);
        }
        Ok(())
    }

    fn on_slot_evicted(&mut self, _space_id: SpaceId, slot: ExecutorSlotId) {
        let _ = self.cache.evict_slot(slot);
    }
}
