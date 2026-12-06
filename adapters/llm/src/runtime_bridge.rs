// name: adapters/llm/src/runtime_bridge.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Upper-layer `ExecutorSlotId <-> LlmSlot` lifecycle bridge synchronizing
//! `liminika-host` [`liminika_host::PageManager`] paging and [`liminika_host::ResourceBroker`]
//! contention arbitration with a shared-model, byte-budgeted CPU-RAM LRU <-> SSD `.lmnkc`
//! [`LlmSlotCache`].
//!
//! # Hardware Trade-Off Invariant
//! - `crates/` (`liminika-host`, `liminika-store`, `liminika-spec`) remains strictly
//!   domain-agnostic (`0` LLM dependencies) while `liminika-llm` rides cleanly above `crates/`
//!   (and builds with `0` host/store deps under `--no-default-features`).
//! - Model-level immutable calibration data ([`crate::prebake::PrebakeArtifact`] and
//!   [`crate::simhash::SimHashEncoder`]) are shared behind [`std::sync::Arc`] across all
//!   spaces running on the same model (`< 1 MiB` constant footprint even at `4,096` spaces), while
//!   per-space state (`LlmKernelBridge` state banks and `ShortTextMemory`) stays strictly isolated.
//! - Scaling from `16` to `4,096` spaces incurs **`0 B` GPU VRAM growth**: all resident slots
//!   live in a byte-budgeted CPU RAM LRU working set backed by confined SSD `.lmnkc` caches.
//! - Focused accuracy floor (active space + immediate parent hub) is never evicted to satisfy a
//!   soft byte cap or contention pressure; evicted non-focused slots reload from SSD `.lmnkc`
//!   with bit-exact parity and fail-closed
//!   [`crate::prebake::PrebakeError::FingerprintMismatch`] protection.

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
    AxisId, BrokerDomain, DomainId, EXT_CACHE, ExecutorSlotHook, ExecutorSlotId, ObserverIndex,
    OffloadTier, PageManager, PagedStepReport, PagedStepRequest, PagerError, PathGuardError,
    ReclaimResult, SlotHookError, SlotHookErrorKind, SpaceId, validate_archive_relative_path,
};
use liminika_liminal::LogicalEpoch;
use liminika_store::{reject_symlink_or_reparse_at, validate_confined_relative_path};

use crate::bridge::{LlmBridgeConfig, LlmKernelBridge, LlmTurnInput, LlmTurnOutcome};
use crate::prebake::{PrebakeArtifact, PrebakeError, PrebakeFingerprint};
use crate::simhash::SimHashEncoder;

/// Guaranteed GPU VRAM residency growth per additional paged LLM space (`0 B`).
pub const GPU_VRAM_DELTA_BYTES: usize = 0;

/// Maximum allowed `.lmnkc` cache size read from SSD (`16 MiB`).
pub const MAX_LMNKC_BYTES: usize = 16 * 1024 * 1024;

/// Maximum protected focus-floor slot count (active focused space + immediate parent hub)
/// preserved against soft byte-budget or broker eviction to prevent multi-hop unfold thrashing.
pub const MAX_FOCUS_FLOOR_SLOTS: usize = 2;

/// Structured fail-closed error returned by [`LlmSlotCache`] and [`PagedLlmRuntime`].
#[derive(Debug)]
pub enum RuntimeBridgeError {
    /// Underlying `liminika-host` [`PageManager`] failure.
    Pager(PagerError),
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
    /// Decoded [`PrebakeArtifact`] failed [`LlmKernelBridge::from_shared_prebake`] validation.
    BridgeConstructionFailed(ExecutorSlotId),
    /// Bounded filesystem I/O error.
    Io(String),
}

impl fmt::Display for RuntimeBridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pager(e) => write!(f, "pager error: {e}"),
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
            Self::BridgeConstructionFailed(slot) => {
                write!(
                    f,
                    "failed to construct LlmKernelBridge for executor slot {}",
                    slot.0
                )
            }
            Self::Io(msg) => write!(f, "cache I/O error: {msg}"),
        }
    }
}

impl std::error::Error for RuntimeBridgeError {}

impl From<PagerError> for RuntimeBridgeError {
    fn from(e: PagerError) -> Self {
        Self::Pager(e)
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

/// CPU-RAM-resident LLM executor slot bound to one [`ExecutorSlotId`] (`0 B` GPU VRAM).
///
/// Shares its immutable model [`Arc<PrebakeArtifact>`] and [`Arc<SimHashEncoder>`] with sibling
/// spaces on the same model while owning strictly private per-space kernel and memory state.
#[derive(Debug, Clone)]
pub struct LlmSlot {
    slot_id: ExecutorSlotId,
    space_id: SpaceId,
    cache_rel_path: String,
    artifact: Arc<PrebakeArtifact>,
    bridge: LlmKernelBridge,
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

    /// Borrows the live [`LlmKernelBridge`] backed by this slot's SimHash and calibration state.
    #[inline]
    #[must_use]
    pub fn bridge(&self) -> &LlmKernelBridge {
        &self.bridge
    }

    /// Mutably borrows the live [`LlmKernelBridge`] to execute a turn.
    #[inline]
    #[must_use]
    pub fn bridge_mut(&mut self) -> &mut LlmKernelBridge {
        &mut self.bridge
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
        let extra_struct =
            std::mem::size_of::<Self>().saturating_sub(std::mem::size_of::<LlmKernelBridge>());
        extra_struct + self.cache_rel_path.len() + self.bridge.private_ram_bytes()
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
    ///
    /// Non-focused slots are evicted one at a time in oldest-first order whenever inserting a
    /// cold slot would exceed `ram_byte_budget`. Focused accuracy-floor slots are never evicted
    /// solely to satisfy a tight byte budget.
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
    /// [`Arc<PrebakeArtifact>`] + [`Arc<SimHashEncoder>`] entries (counted strictly once per
    /// unique model calibration).
    #[must_use]
    pub fn shared_model_ram_bytes(&self) -> usize {
        self.shared_models.values().map(|m| m.ram_bytes).sum()
    }

    /// Returns the sum of space-private CPU RAM bytes across all currently resident [`LlmSlot`]
    /// entries (excluding model-shared [`Arc<PrebakeArtifact>`] storage).
    #[must_use]
    pub fn private_slots_ram_bytes(&self) -> usize {
        self.resident.values().map(LlmSlot::private_ram_bytes).sum()
    }

    /// Returns the true deduplicated CPU system RAM bytes held by this cache (shared model
    /// profiles counted strictly once + sum of resident space-private slot bytes).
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
    /// Multiple slots on the same model may legally point to the same shared `.lmnkc` file on
    /// disk so SSD storage stays constant (`1` file per model) alongside `Arc<PrebakeArtifact>`
    /// sharing in RAM.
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

    /// Interns a decoded [`PrebakeArtifact`] in the model-level [`Arc`] pool, reusing an existing
    /// entry whenever `(fingerprint, payload_crc32)` and exact structural equality match.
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
        let simhash = SimHashEncoder::from_projection(activation_dim, &decoded.simhash_projection)
            .ok_or(RuntimeBridgeError::BridgeConstructionFailed(slot))?;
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
    /// fingerprint/CRC32 verification, or bridge construction fails.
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

        let Some(bridge) = LlmKernelBridge::from_shared_prebake(
            Arc::clone(&shared_artifact),
            shared_simhash,
            self.bridge_config,
        ) else {
            drop(shared_artifact);
            let _ = self.purge_unused_shared_models();
            return Err(RuntimeBridgeError::BridgeConstructionFailed(slot));
        };

        let new_slot = LlmSlot {
            slot_id: slot,
            space_id,
            cache_rel_path: rel,
            artifact: shared_artifact,
            bridge,
            lru_tick: self.lru_clock,
        };
        let new_private_bytes = new_slot.private_ram_bytes();

        // 1. Enforce slot capacity strictly before inserting (prefer non-focused oldest first).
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

        // 2. Enforce soft byte budget one non-focused slot at a time; never evict focus floor.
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

    /// Selects the single oldest resident slot.
    ///
    /// When `skip_focused` is `true`, slots in [`Self::focus_floor`] are strictly excluded.
    /// When `observer_index` is supplied, ordering prioritizes maximum `Delta t`
    /// ([`ObserverIndex::main_elapsed`]) descending, tie-broken by oldest `lru_tick` ascending,
    /// then `ExecutorSlotId` ascending.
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

    /// Immediately evicts `slot` from CPU RAM, releasing its per-space bridge state.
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

    /// Pushes `(space_id, slot_id)` to the back of the LIFO restore queue while deduplicating any
    /// prior entry for `slot_id`.
    fn enqueue_dormant_restore(&mut self, space_id: SpaceId, slot_id: ExecutorSlotId) {
        self.dormant_restore_queue
            .retain(|&(_, existing_slot)| existing_slot != slot_id);
        self.dormant_restore_queue.push((space_id, slot_id));
    }

    /// Re-queues a failed restore entry at the oldest position (`index 0`) of the LIFO restore
    /// queue so subsequent `restore_one` calls try other healthy slots instead of livelocking.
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

/// Combined outcome emitted by [`PagedLlmRuntime::step_space`].
#[derive(Debug, Clone)]
pub struct PagedLlmStepOutcome {
    /// Underlying `liminika-host` paged hierarchical turn report.
    pub pager_report: PagedStepReport,
    /// Resident space count inside [`PageManager`] after this turn.
    pub resident_pager_spaces: usize,
    /// Resident [`LlmSlot`] count inside [`LlmSlotCache`] after this turn.
    pub resident_llm_slots: usize,
    /// Number of unique interned [`Arc<PrebakeArtifact>`] profiles shared in RAM.
    pub shared_model_count: usize,
    /// Deduplicated CPU system RAM bytes occupied by shared models + resident private slots.
    pub resident_llm_ram_bytes: usize,
    /// Guaranteed GPU VRAM residency growth (`0 B`).
    pub gpu_vram_delta_bytes: usize,
}

/// Synchronized runtime composing `liminika-host` [`PageManager`] and `liminika-llm`
/// [`LlmSlotCache`] strictly through opaque [`ExecutorSlotId`] lifecycle callbacks.
pub struct PagedLlmRuntime {
    pager: PageManager,
    llm_cache: LlmSlotCache,
}

impl PagedLlmRuntime {
    /// Binds a domain-agnostic [`PageManager`] with a CPU-RAM LRU <-> SSD `.lmnkc`
    /// [`LlmSlotCache`].
    #[must_use]
    pub fn new(pager: PageManager, llm_cache: LlmSlotCache) -> Self {
        Self { pager, llm_cache }
    }

    /// Borrows the underlying [`PageManager`].
    #[inline]
    #[must_use]
    pub fn pager(&self) -> &PageManager {
        &self.pager
    }

    /// Mutably borrows the underlying [`PageManager`].
    #[inline]
    #[must_use]
    pub fn pager_mut(&mut self) -> &mut PageManager {
        &mut self.pager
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

    /// Executes one paged hierarchical turn while synchronously keeping [`LlmSlotCache`] in
    /// lockstep with [`PageManager`] page-ins and LRU evictions, and updating the protected
    /// focus accuracy floor (`root_id` + immediate parent hub).
    ///
    /// # Errors
    /// Returns [`RuntimeBridgeError`] on pager fault or fail-closed `.lmnkc` cache load error
    /// (such as [`PrebakeError::FingerprintMismatch`]).
    pub fn step_space(
        &mut self,
        req: PagedStepRequest<'_>,
    ) -> Result<PagedLlmStepOutcome, RuntimeBridgeError> {
        let primary_slot = self
            .pager
            .atlas()
            .node(req.root_id)
            .and_then(|n| n.executor_slot);
        let parent_slot = self
            .pager
            .atlas()
            .node(req.root_id)
            .and_then(|n| n.parent)
            .and_then(|pid| self.pager.atlas().node(pid))
            .and_then(|n| n.executor_slot);
        self.llm_cache.set_focus_floor(primary_slot, parent_slot);

        let mut sync = SlotSyncHook {
            cache: &mut self.llm_cache,
            first_error: None,
        };
        let step_result = self.pager.step_space_with_hook(req, Some(&mut sync));
        if let Some(err) = sync.first_error {
            return Err(err);
        }
        let pager_report = step_result?;

        Ok(PagedLlmStepOutcome {
            pager_report,
            resident_pager_spaces: self.pager.resident_count(),
            resident_llm_slots: self.llm_cache.resident_count(),
            shared_model_count: self.llm_cache.shared_model_count(),
            resident_llm_ram_bytes: self.llm_cache.resident_ram_bytes(),
            gpu_vram_delta_bytes: self.llm_cache.gpu_vram_delta_bytes(),
        })
    }

    /// Runs a single LLM turn on `space_id`'s bound [`LlmSlot`], loading its `.lmnkc` on demand
    /// if not currently resident in CPU RAM.
    ///
    /// # Errors
    /// Returns [`RuntimeBridgeError`] if `space_id` lacks a bound slot or `.lmnkc` decoding fails.
    pub fn run_llm_turn(
        &mut self,
        space_id: SpaceId,
        input: &LlmTurnInput,
    ) -> Result<LlmTurnOutcome, RuntimeBridgeError> {
        let slot = self
            .pager
            .atlas()
            .node(space_id)
            .and_then(|n| n.executor_slot)
            .ok_or(RuntimeBridgeError::UnregisteredSlot {
                space: Some(space_id),
                slot: None,
            })?;
        let resident = self.llm_cache.ensure_loaded(space_id, slot)?;
        Ok(resident.bridge_mut().process_turn(input))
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
    let file_name = format!(".{stem}.tmp.{}.{nanos:016x}.{seq}", std::process::id(),);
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
        | RuntimeBridgeError::BridgeConstructionFailed(_) => SlotHookErrorKind::Corrupted,
        RuntimeBridgeError::Io(_) => SlotHookErrorKind::Io,
        RuntimeBridgeError::Pager(_) => SlotHookErrorKind::Other,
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
