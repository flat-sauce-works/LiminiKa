// name: adapters/llm/src/runtime_bridge/slot_cache.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bounded CPU-RAM LRU cache ([`LlmSlotCache`]) of [`LlmSlot`] handles backed by confined SSD
//! `.lmnkc` calibration caches (`0 B` GPU VRAM delta across space scaling).

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use liminika_core::compute_crc32_ieee;
use liminika_host::{
    BrokerRecencyView, EXT_CACHE, ExecutorSlotId, SpaceId, validate_archive_relative_path,
};
use liminika_store::{reject_symlink_or_reparse_at, validate_confined_relative_path};

use crate::bridge::{DEFAULT_MEMORY_CAPACITY, LlmBridgeConfig, ShortTextMemory};
use crate::pooling::{BasePriorProfile, NullCalibrationEnvelope};
use crate::prebake::{PREBAKE_SCHEMA_VERSION, PrebakeArtifact, PrebakeError, PrebakeFingerprint};
use crate::simhash::{SigMatchPolicy, SimHashEncoder};

use super::{GPU_VRAM_DELTA_BYTES, MAX_FOCUS_FLOOR_SLOTS, MAX_LMNKC_BYTES, RuntimeBridgeError};

/// Explicit candidate-matching configuration for [`LlmSlotCache`].
///
/// Carries strictly the two matching parameters actually consumed by [`LlmSlot`] lookup (avoiding
/// silently ignored members from [`LlmBridgeConfig`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotMatchConfig {
    /// Optional override for the prebaked candidate signature prefilter policy (`None` keeps the
    /// policy stored inside each verified `.lmnkc` artifact).
    pub sig_policy: Option<SigMatchPolicy>,
    /// `true` requires a candidate to also pass exact cosine verification above the calibrated
    /// null envelope before recall.
    pub verify_exact: bool,
}

impl Default for SlotMatchConfig {
    #[inline]
    fn default() -> Self {
        Self {
            sig_policy: None,
            verify_exact: true,
        }
    }
}

impl From<&LlmBridgeConfig> for SlotMatchConfig {
    #[inline]
    fn from(cfg: &LlmBridgeConfig) -> Self {
        Self {
            sig_policy: cfg.sig_policy,
            verify_exact: cfg.verify_exact,
        }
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
/// `TraceBank`, `PendingMap`) live exclusively inside [`liminika_host::DomainRuntime`].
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

    #[inline]
    pub(super) const fn verify_exact(&self) -> bool {
        self.verify_exact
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

    /// Estimates space-private CPU RAM bytes excluding secret text payload lengths so public
    /// diagnostics cannot measure confidential prompt sizes.
    pub(crate) fn private_ram_bytes_public(&self) -> usize {
        let text_bytes: usize = self
            .text_memory
            .iter()
            .map(|e| {
                let txt = if e.is_secret { 0 } else { e.text.len() };
                txt + e.residual.len() * core::mem::size_of::<f32>()
            })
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
    match_config: SlotMatchConfig,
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
        match_config: SlotMatchConfig,
        lru_capacity: usize,
    ) -> Self {
        Self {
            cache_root: cache_root.into(),
            expected_fingerprint,
            match_config,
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

    /// Creates an empty `.lmnkc`-free sidecar cache with zero registered slots and zero disk I/O.
    #[must_use]
    pub fn empty_sidecar() -> Self {
        Self::new(
            PathBuf::new(),
            PrebakeFingerprint {
                model_hash: 0,
                probe_set_hash: 0,
                activation_dim: 0,
                num_layers: 0,
                num_q_heads: 0,
                rotary_dim: 0,
                schema_version: PREBAKE_SCHEMA_VERSION,
            },
            SlotMatchConfig::default(),
            1,
        )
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

    /// Returns `(public_resident_slot_count, public_resident_ram_bytes)` excluding any slot
    /// mapped to a confined (`local_only` / `SECRET`) space and excluding secret text lengths.
    pub(crate) fn public_resident_metrics(
        &self,
        is_confined: impl Fn(SpaceId) -> bool,
    ) -> (usize, usize) {
        let mut count = 0usize;
        let mut priv_bytes = 0usize;
        let mut seen_model_keys = std::collections::BTreeSet::new();
        let mut shared_bytes = 0usize;
        for slot in self.resident.values() {
            if is_confined(slot.space_id) {
                continue;
            }
            count += 1;
            priv_bytes += slot.private_ram_bytes_public();
            for (&key, entry) in &self.shared_models {
                if Arc::ptr_eq(&entry.artifact, &slot.artifact) {
                    if seen_model_keys.insert(key) {
                        shared_bytes += entry.ram_bytes;
                    }
                    break;
                }
            }
        }
        (count, shared_bytes + priv_bytes)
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

    pub(super) fn touch_lru(&mut self, space_id: SpaceId, slot: ExecutorSlotId) {
        self.lru_clock = self.lru_clock.saturating_add(1);
        if let Some(entry) = self.resident.get_mut(&slot) {
            entry.lru_tick = self.lru_clock;
            entry.space_id = space_id;
        }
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
            if let Some(entry) = self.resident.get_mut(&slot) {
                entry.lru_tick = self.lru_clock;
                entry.space_id = space_id;
                return Ok(entry);
            }
            return Err(RuntimeBridgeError::SlotConstructionFailed(slot));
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
            .match_config
            .sig_policy
            .unwrap_or(shared_artifact.sig_policy);

        let new_slot = LlmSlot {
            slot_id: slot,
            space_id,
            cache_rel_path: rel,
            artifact: shared_artifact,
            simhash: shared_simhash,
            sig_policy,
            verify_exact: self.match_config.verify_exact,
            anchor_sig,
            text_memory: ShortTextMemory::new(),
            lru_tick: self.lru_clock,
        };
        let new_private_bytes = new_slot.private_ram_bytes();

        while self.resident.len() >= self.lru_capacity {
            let victim = self
                .select_oldest_slot(true, None)
                .or_else(|| self.select_oldest_slot(false, None));
            let Some((_, victim_id)) = victim else {
                break;
            };
            self.resident.remove(&victim_id);
            let _ = self.purge_unused_shared_models();
            self.stats.ram_evictions += 1;
        }

        while self.resident_ram_bytes().saturating_add(new_private_bytes) > self.ram_byte_budget {
            let Some((_, victim_id)) = self.select_oldest_slot(true, None) else {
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
        self.resident
            .get_mut(&slot)
            .ok_or(RuntimeBridgeError::SlotConstructionFailed(slot))
    }

    fn select_oldest_slot(
        &self,
        skip_focused: bool,
        recency: Option<BrokerRecencyView<'_>>,
    ) -> Option<(SpaceId, ExecutorSlotId)> {
        let mut best: Option<(u32, u64, ExecutorSlotId, SpaceId)> = None;
        for (&slot_id, entry) in &self.resident {
            if skip_focused && self.is_focus_protected(slot_id) {
                continue;
            }
            let elapsed = recency.map_or(0, |view| view.main_elapsed(entry.space_id));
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
        recency: Option<BrokerRecencyView<'_>>,
    ) -> Option<(SpaceId, ExecutorSlotId)> {
        let (space_id, victim_id) = self.select_oldest_slot(true, recency)?;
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
    /// cleanly to dormant suspension), returning evicted `(SpaceId, ExecutorSlotId)` pairs in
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
    rename_cache_with_retry(&tmp_path, target)
        .map_err(|e| RuntimeBridgeError::Io(format!("rename '{}': {e}", target.display())))?;
    guard.disarm();
    Ok(())
}

fn rename_cache_with_retry(from: &Path, to: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        const MAX_ATTEMPTS: usize = 5;
        const ERROR_SHARING_VIOLATION: i32 = 32;
        const ERROR_LOCK_VIOLATION: i32 = 33;
        let mut last_err = None;
        for attempt in 0..MAX_ATTEMPTS {
            match fs::rename(from, to) {
                Ok(()) => return Ok(()),
                Err(e)
                    if (e.kind() == std::io::ErrorKind::PermissionDenied
                        || matches!(
                            e.raw_os_error(),
                            Some(ERROR_SHARING_VIOLATION | ERROR_LOCK_VIOLATION)
                        ))
                        && attempt + 1 < MAX_ATTEMPTS =>
                {
                    last_err = Some(e);
                    std::thread::sleep(std::time::Duration::from_millis((attempt as u64 + 1) * 5));
                }
                Err(e) => return Err(e),
            }
        }
        Err(last_err.unwrap_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "rename retry exhausted",
            )
        }))
    }
    #[cfg(not(windows))]
    {
        fs::rename(from, to)
    }
}
