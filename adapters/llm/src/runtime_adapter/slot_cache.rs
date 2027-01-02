// name: adapters/llm/src/runtime_adapter/slot_cache.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bounded CPU-RAM LRU cache ([`LlmSlotCache`]) of [`LlmSlot`] handles backed by an abstract
//! [`liminika_runtime::RawSlotStore`] (`.lmnkc` calibration caches, `0 B` device-memory delta across
//! space scaling, `0 std::fs`, WASM-compatible).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use liminika_core::compute_crc32_ieee;
use liminika_runtime::{
    BrokerRecencyView, EXT_CACHE, ExecutorSlotId, MemorySlotStore, RawSlotStore, SpaceId,
    StorageError, validate_archive_relative_path,
};

use liminika_projection::base_prior::BasePriorProfile;
use liminika_projection::null_calibration::NullCalibrationEnvelope;
use liminika_projection::simhash::{SigMatchPolicy, SimHashEncoder};

use crate::calibration::{
    CALIBRATION_SCHEMA_VERSION, CalibrationError, CalibrationFingerprint, CalibrationProfile,
};
use crate::confinement::REDACTED_LABEL;
use crate::kernel_adapter::{DEFAULT_MEMORY_CAPACITY, LlmAdapterConfig, ShortTextMemory};

use super::{DEVICE_MEM_DELTA_BYTES, LlmRuntimeError, MAX_FOCUS_FLOOR_SLOTS, MAX_LMNKC_BYTES};

/// Explicit candidate-matching configuration for [`LlmSlotCache`].
///
/// Carries strictly the two matching parameters actually consumed by [`LlmSlot`] lookup (avoiding
/// silently ignored members from [`LlmAdapterConfig`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotMatchConfig {
    /// Optional override for the calibrated candidate signature prefilter policy (`None` keeps the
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

impl From<&LlmAdapterConfig> for SlotMatchConfig {
    #[inline]
    fn from(cfg: &LlmAdapterConfig) -> Self {
        Self {
            sig_policy: cfg.sig_policy,
            verify_exact: cfg.verify_exact,
        }
    }
}

#[derive(Debug, Clone)]
struct SharedModelEntry {
    artifact: Arc<CalibrationProfile>,
    simhash: Arc<SimHashEncoder>,
    ram_bytes: usize,
}

/// CPU-RAM-resident LLM model-side slot bound to one [`ExecutorSlotId`] (`0 B` device memory).
///
/// Shares immutable model calibration data ([`Arc<CalibrationProfile>`] and [`Arc<SimHashEncoder>`])
/// across sibling spaces running on the same model and retains strictly presentation-layer
/// [`ShortTextMemory`]. All authoritative kernel state banks (`KernelState`, `BoundBank`,
/// `TraceBank`) live exclusively inside [`liminika_runtime::Runtime`].
///
/// Custom [`fmt::Debug`] formatting replaces `cache_rel_path` with `"[REDACTED]"` whenever
/// [`Self::is_confined`] is `true` so debug output never exposes confidential cache paths.
/// Intentionally non-`Clone` so secret [`ShortTextMemory`] entries cannot be implicitly duplicated.
pub struct LlmSlot {
    slot_id: ExecutorSlotId,
    space_id: SpaceId,
    cache_rel_path: String,
    is_confined: bool,
    artifact: Arc<CalibrationProfile>,
    simhash: Arc<SimHashEncoder>,
    sig_policy: SigMatchPolicy,
    verify_exact: bool,
    anchor_sig: u32,
    text_memory: ShortTextMemory<DEFAULT_MEMORY_CAPACITY>,
    lru_tick: u64,
}

impl fmt::Debug for LlmSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shown_path: &str = if self.is_confined {
            REDACTED_LABEL
        } else {
            &self.cache_rel_path
        };
        write!(
            f,
            "LlmSlot {{ slot_id: {:?}, space_id: {:?}, cache_rel_path: {:?}, is_confined: {}, \
             sig_policy: {:?}, verify_exact: {}, anchor_sig: {:?}, text_memory: {:?}, \
             lru_tick: {} }}",
            self.slot_id,
            self.space_id,
            shown_path,
            self.is_confined,
            self.sig_policy,
            self.verify_exact,
            self.anchor_sig,
            self.text_memory,
            self.lru_tick
        )
    }
}

impl LlmSlot {
    /// Returns the opaque [`ExecutorSlotId`] owning this slot.
    #[inline]
    #[must_use]
    pub const fn slot_id(&self) -> ExecutorSlotId {
        self.slot_id
    }

    /// Returns `true` when this slot belongs to the isolated confined (`local_only`/`SECRET`)
    /// cache partition.
    #[inline]
    #[must_use]
    pub const fn is_confined(&self) -> bool {
        self.is_confined
    }

    /// Returns the [`SpaceId`] currently mapped onto this slot.
    #[inline]
    #[must_use]
    pub const fn space_id(&self) -> SpaceId {
        self.space_id
    }

    /// Returns the relative SSD `.lmnkc` path backing this slot when the slot is public, or
    /// `None` when [`Self::is_confined`] is `true` so confidential cache paths are never exposed.
    #[inline]
    #[must_use]
    pub fn cache_rel_path(&self) -> Option<&str> {
        if self.is_confined {
            None
        } else {
            Some(&self.cache_rel_path)
        }
    }

    /// Borrows the verified [`CalibrationProfile`] shared across spaces on this model.
    #[inline]
    #[must_use]
    pub fn artifact(&self) -> &CalibrationProfile {
        &self.artifact
    }

    /// Borrows the shared [`Arc<CalibrationProfile>`] handle for pointer-identity verification.
    #[inline]
    #[must_use]
    pub fn shared_artifact(&self) -> &Arc<CalibrationProfile> {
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

    /// Borrows the calibrated [`BasePriorProfile`] from the shared [`CalibrationProfile`].
    #[inline]
    #[must_use]
    pub fn base_prior(&self) -> &BasePriorProfile {
        &self.artifact.base_prior
    }

    /// Borrows the calibrated [`NullCalibrationEnvelope`] from the shared [`CalibrationProfile`].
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

    /// Returns the guaranteed device-memory residency delta of this slot (`0 B`).
    #[inline]
    #[must_use]
    pub const fn device_mem_delta_bytes(&self) -> usize {
        DEVICE_MEM_DELTA_BYTES
    }

    /// Estimates the space-private CPU RAM bytes held exclusively by this slot (excluding the
    /// model-shared [`Arc<CalibrationProfile>`] and [`Arc<SimHashEncoder>`]).
    #[must_use]
    pub fn private_ram_bytes(&self) -> usize {
        let text_bytes: usize = self
            .text_memory
            .iter()
            .map(|e| e.text.len() + e.residual.len() * core::mem::size_of::<f32>())
            .sum();
        core::mem::size_of::<Self>() + self.cache_rel_path.len() + text_bytes
    }

    /// Estimates space-private CPU RAM bytes excluding confined slots and secret text/residual
    /// payload lengths so public diagnostics cannot measure confidential prompt sizes (`0`-bit
    /// non-interference).
    pub(crate) fn private_ram_bytes_public(&self) -> usize {
        if self.is_confined {
            return 0;
        }
        let text_bytes: usize = self
            .text_memory
            .iter()
            .map(|e| {
                if e.is_secret {
                    0
                } else {
                    e.text.len() + e.residual.len() * core::mem::size_of::<f32>()
                }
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
    /// Number of cold loads that reused an already-interned [`Arc<CalibrationProfile>`].
    pub shared_model_hits: u64,
    /// Number of resident [`LlmSlot`] entries dropped from CPU RAM (LRU, budget, or broker).
    pub ram_evictions: u64,
    /// Number of resident [`LlmSlot`] evictions specifically triggered by `ram_byte_budget`.
    pub byte_budget_evictions: u64,
    /// Number of `.lmnkc` loads rejected fail-closed due to [`CalibrationError::FingerprintMismatch`].
    pub fingerprint_rejections: u64,
    /// Peak simultaneous resident [`LlmSlot`] count observed.
    pub peak_resident_slots: usize,
}

/// Bounded CPU-RAM LRU cache of [`LlmSlot`] instances backed by confined SSD `.lmnkc` files
/// (`0 B` device-memory delta regardless of total registered space count).
///
/// Deduplicates identical verified [`CalibrationProfile`] payloads into a model-level
/// [`Arc<CalibrationProfile>`] pool keyed by `(CalibrationFingerprint, payload_crc32)` with exact
/// structural equality verification, and enforces per-partition (`public` vs `confined`) slot
/// capacity (`lru_capacity`) and soft byte budgets (`ram_byte_budget`) so confidential space
/// activity can never evict public slots or perturb public LRU ordering.
pub struct LlmSlotCache {
    slot_store: Box<dyn RawSlotStore>,
    expected_fingerprint: CalibrationFingerprint,
    match_config: SlotMatchConfig,
    lru_capacity: usize,
    ram_byte_budget: usize,
    public_lru_clock: u64,
    confined_lru_clock: u64,
    focus_floor_slots: [Option<ExecutorSlotId>; MAX_FOCUS_FLOOR_SLOTS],
    slot_paths: BTreeMap<ExecutorSlotId, String>,
    confined_slots: BTreeSet<ExecutorSlotId>,
    shared_models: BTreeMap<(CalibrationFingerprint, u32), SharedModelEntry>,
    resident: BTreeMap<ExecutorSlotId, LlmSlot>,
    stats: LlmSlotStats,
    public_stats: LlmSlotStats,
}

impl fmt::Debug for LlmSlotCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "LlmSlotCache {{ expected_fingerprint: {:?}, match_config: {:?}, lru_capacity: {}, \
             ram_byte_budget: {:?}, registered_slots: {}, shared_models: {}, resident_slots: {}, \
             public_stats: {:?} }}",
            self.expected_fingerprint,
            self.match_config,
            self.lru_capacity,
            self.ram_byte_budget,
            self.slot_paths.len(),
            self.shared_models.len(),
            self.resident.len(),
            self.public_stats
        )
    }
}

impl LlmSlotCache {
    /// Creates an empty [`LlmSlotCache`] backed by an injected [`RawSlotStore`] with bounded
    /// per-partition RAM `lru_capacity` (and unlimited soft byte budget until
    /// [`Self::with_ram_byte_budget`] is applied).
    #[must_use]
    pub fn new(
        slot_store: Box<dyn RawSlotStore>,
        expected_fingerprint: CalibrationFingerprint,
        match_config: SlotMatchConfig,
        lru_capacity: usize,
    ) -> Self {
        Self {
            slot_store,
            expected_fingerprint,
            match_config,
            lru_capacity: lru_capacity.max(1),
            ram_byte_budget: usize::MAX,
            public_lru_clock: 0,
            confined_lru_clock: 0,
            focus_floor_slots: [None; MAX_FOCUS_FLOOR_SLOTS],
            slot_paths: BTreeMap::new(),
            confined_slots: BTreeSet::new(),
            shared_models: BTreeMap::new(),
            resident: BTreeMap::new(),
            stats: LlmSlotStats::default(),
            public_stats: LlmSlotStats::default(),
        }
    }

    /// Creates a pure in-memory [`LlmSlotCache`] backed by [`MemorySlotStore`] (`0 std::fs`,
    /// WASM-compatible).
    #[must_use]
    pub fn in_memory(
        expected_fingerprint: CalibrationFingerprint,
        match_config: SlotMatchConfig,
        lru_capacity: usize,
    ) -> Self {
        Self::new(
            Box::new(MemorySlotStore::new()),
            expected_fingerprint,
            match_config,
            lru_capacity,
        )
    }

    /// Creates an empty `.lmnkc`-free sidecar cache with zero registered slots and zero disk I/O.
    #[must_use]
    pub fn empty_sidecar() -> Self {
        Self::in_memory(
            CalibrationFingerprint {
                model_hash: 0,
                tokenizer_hash: [0u8; 32],
                probe_set_hash: 0,
                activation_dim: 0,
                num_layers: 0,
                num_q_heads: 0,
                rotary_dim: 0,
                schema_version: CALIBRATION_SCHEMA_VERSION,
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

    /// Borrows the underlying [`RawSlotStore`] backing this cache.
    #[inline]
    #[must_use]
    pub fn slot_store(&self) -> &dyn RawSlotStore {
        self.slot_store.as_ref()
    }

    /// Returns the expected model [`CalibrationFingerprint`] enforced fail-closed on every load.
    #[inline]
    #[must_use]
    pub const fn expected_fingerprint(&self) -> CalibrationFingerprint {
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

    /// Returns the number of unique interned [`Arc<CalibrationProfile>`] entries currently shared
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
    /// [`Arc<CalibrationProfile>`] + [`Arc<SimHashEncoder>`] entries.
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

    /// Returns `(public_resident_slot_count, public_resident_ram_bytes, public_shared_models)`
    /// excluding any slot mapped to a confined (`local_only` / `SECRET`) space and excluding
    /// secret text lengths.
    pub(crate) fn public_resident_metrics(
        &self,
        is_confined: impl Fn(SpaceId) -> bool,
    ) -> (usize, usize, usize) {
        let mut count = 0usize;
        let mut priv_bytes = 0usize;
        let mut seen_model_keys = BTreeSet::new();
        let mut shared_bytes = 0usize;
        for slot in self.resident.values() {
            if slot.is_confined || is_confined(slot.space_id) {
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
        (count, shared_bytes + priv_bytes, seen_model_keys.len())
    }

    /// Returns the guaranteed device-memory residency delta across all registered spaces (`0 B`).
    #[inline]
    #[must_use]
    pub const fn device_mem_delta_bytes(&self) -> usize {
        DEVICE_MEM_DELTA_BYTES
    }

    /// Returns cumulative lifecycle counters across both partitions.
    #[inline]
    #[must_use]
    pub const fn stats(&self) -> LlmSlotStats {
        self.stats
    }

    /// Returns strictly public-partition lifecycle counters (0-bit non-interference with confined
    /// slot loads and evictions).
    #[inline]
    #[must_use]
    pub const fn public_stats(&self) -> LlmSlotStats {
        self.public_stats
    }

    /// Marks `slot` as belonging to the confined (`local_only` / `SECRET`) LRU partition.
    pub fn mark_slot_confined(&mut self, slot: ExecutorSlotId, confined: bool) {
        if confined {
            self.confined_slots.insert(slot);
        } else {
            self.confined_slots.remove(&slot);
        }
        if let Some(entry) = self.resident.get_mut(&slot) {
            entry.is_confined = confined;
        }
    }

    /// Returns `true` when `slot` is assigned to the confined cache partition.
    #[inline]
    #[must_use]
    pub fn is_slot_confined(&self, slot: ExecutorSlotId) -> bool {
        self.confined_slots.contains(&slot)
            || self.resident.get(&slot).is_some_and(|s| s.is_confined)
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

    fn next_partition_clock(&mut self, is_confined: bool) -> u64 {
        let clock = if is_confined {
            &mut self.confined_lru_clock
        } else {
            &mut self.public_lru_clock
        };
        *clock = clock.saturating_add(1);
        *clock
    }

    fn partition_resident_count(&self, is_confined: bool) -> usize {
        self.resident
            .values()
            .filter(|s| s.is_confined == is_confined)
            .count()
    }

    fn partition_ram_bytes(&self, is_confined: bool) -> usize {
        let mut priv_bytes = 0usize;
        let mut seen_models = BTreeSet::new();
        let mut shared_bytes = 0usize;
        for slot in self.resident.values() {
            if slot.is_confined != is_confined {
                continue;
            }
            priv_bytes += slot.private_ram_bytes();
            for (&key, entry) in &self.shared_models {
                if Arc::ptr_eq(&entry.artifact, &slot.artifact) {
                    if seen_models.insert(key) {
                        shared_bytes += entry.ram_bytes;
                    }
                    break;
                }
            }
        }
        shared_bytes + priv_bytes
    }

    pub(super) fn touch_lru(&mut self, space_id: SpaceId, slot: ExecutorSlotId) {
        let is_confined = self.is_slot_confined(slot);
        let tick = self.next_partition_clock(is_confined);
        if let Some(entry) = self.resident.get_mut(&slot) {
            entry.lru_tick = tick;
            entry.space_id = space_id;
            entry.is_confined = is_confined;
        }
    }

    /// Registers the relative SSD `.lmnkc` path for `slot` without loading it into RAM.
    ///
    /// # Errors
    /// Returns [`LlmRuntimeError`] if `cache_rel_path` fails `path_guard` or lacks `.lmnkc`.
    pub fn register_slot(
        &mut self,
        slot: ExecutorSlotId,
        cache_rel_path: impl Into<String>,
    ) -> Result<(), LlmRuntimeError> {
        let rel = cache_rel_path.into();
        validate_archive_relative_path(&rel)?;
        let expected_ext = format!(".{EXT_CACHE}");
        if !rel.to_ascii_lowercase().ends_with(&expected_ext) {
            return Err(LlmRuntimeError::InvalidCacheExtension);
        }
        self.slot_paths.insert(slot, rel);
        Ok(())
    }

    /// Registers a confined (`local_only` / `SECRET`) slot whose LRU residency and byte budget are
    /// physically partitioned from public slots.
    ///
    /// # Errors
    /// Returns [`LlmRuntimeError`] if `cache_rel_path` fails `path_guard` or lacks `.lmnkc`.
    pub fn register_confined_slot(
        &mut self,
        slot: ExecutorSlotId,
        cache_rel_path: impl Into<String>,
    ) -> Result<(), LlmRuntimeError> {
        self.register_slot(slot, cache_rel_path)?;
        self.confined_slots.insert(slot);
        Ok(())
    }

    /// Encodes `artifact` and writes it once to a confined shared `.lmnkc` slot so any number of
    /// slots may reference it without backing-store duplication.
    ///
    /// # Errors
    /// Returns [`LlmRuntimeError`] if `cache_rel_path` fails `path_guard`, lacks `.lmnkc`,
    /// encoding fails, or slot-store I/O fails.
    pub fn write_shared_cache(
        &self,
        cache_rel_path: &str,
        artifact: &CalibrationProfile,
    ) -> Result<(), LlmRuntimeError> {
        validate_archive_relative_path(cache_rel_path)?;
        let expected_ext = format!(".{EXT_CACHE}");
        if !cache_rel_path.to_ascii_lowercase().ends_with(&expected_ext) {
            return Err(LlmRuntimeError::InvalidCacheExtension);
        }
        let rel_key = liminika_runtime::ValidatedRelKey::parse(cache_rel_path)
            .map_err(|e| map_storage_err(StorageError::from(e), None))?;
        let encoded = artifact
            .encode()
            .map_err(|error| LlmRuntimeError::SharedCalibration { error })?;
        self.slot_store
            .write_confined_slot_atomic(&rel_key, &encoded)
            .map_err(|e| map_storage_err(e, None))
    }

    /// Encodes `artifact` and writes it to the confined `.lmnkc` slot registered for `slot`
    /// under unconditional owner-only ACL enforcement (`RawSlotStore` contract).
    ///
    /// # Errors
    /// Returns [`LlmRuntimeError`] if `slot` is unregistered, encoding fails, or I/O fails.
    pub fn write_slot_cache(
        &self,
        slot: ExecutorSlotId,
        artifact: &CalibrationProfile,
    ) -> Result<(), LlmRuntimeError> {
        let rel = self
            .slot_paths
            .get(&slot)
            .ok_or(LlmRuntimeError::UnregisteredSlot {
                space: None,
                slot: Some(slot),
            })?;
        let rel_key = liminika_runtime::ValidatedRelKey::parse(rel)
            .map_err(|e| map_storage_err(StorageError::from(e), Some(slot)))?;
        let encoded = artifact
            .encode()
            .map_err(|error| LlmRuntimeError::Calibration { slot, error })?;
        self.slot_store
            .write_confined_slot_atomic(&rel_key, &encoded)
            .map_err(|e| map_storage_err(e, Some(slot)))
    }

    fn intern_shared_model(
        &mut self,
        slot: ExecutorSlotId,
        payload_crc32: u32,
        decoded: CalibrationProfile,
    ) -> Result<(Arc<CalibrationProfile>, Arc<SimHashEncoder>), LlmRuntimeError> {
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
            return Err(LlmRuntimeError::SlotConstructionFailed(slot));
        }
        let simhash = SimHashEncoder::from_projection(activation_dim, &decoded.simhash_projection)
            .ok_or(LlmRuntimeError::SlotConstructionFailed(slot))?;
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

    /// Drops any interned [`Arc<CalibrationProfile>`] entries no longer referenced by any resident
    /// slot, returning how many shared model profiles were released.
    pub fn purge_unused_shared_models(&mut self) -> usize {
        let before = self.shared_models.len();
        self.shared_models
            .retain(|_, entry| Arc::strong_count(&entry.artifact) > 1);
        before - self.shared_models.len()
    }

    /// Ensures `slot` is resident in CPU RAM using its registered partition (`public` vs
    /// `confined`).
    ///
    /// # Errors
    /// Returns [`LlmRuntimeError`] if `slot` is unregistered, SSD I/O fails, `.lmnkc` fails
    /// fingerprint/CRC32 verification, or model-slot construction fails.
    pub fn ensure_loaded(
        &mut self,
        space_id: SpaceId,
        slot: ExecutorSlotId,
    ) -> Result<&mut LlmSlot, LlmRuntimeError> {
        let is_confined = self.is_slot_confined(slot);
        self.ensure_loaded_scoped(space_id, slot, is_confined)
    }

    /// Ensures `slot` is resident in CPU RAM inside its explicit visibility partition
    /// (`is_confined == false` -> public partition; `is_confined == true` -> confined partition).
    ///
    /// Confined loads strictly count and evict within the confined partition and never evict a
    /// resident public slot or perturb `public_stats()`.
    ///
    /// # Errors
    /// Returns [`LlmRuntimeError`] (with sanitized path-free I/O diagnostics) if `slot` is
    /// unregistered, SSD I/O fails, `.lmnkc` fails fingerprint/CRC32 verification, or model-slot
    /// construction fails.
    pub fn ensure_loaded_scoped(
        &mut self,
        space_id: SpaceId,
        slot: ExecutorSlotId,
        is_confined: bool,
    ) -> Result<&mut LlmSlot, LlmRuntimeError> {
        let effective_confined = is_confined || self.confined_slots.contains(&slot);
        if effective_confined {
            self.confined_slots.insert(slot);
        }
        let lru_tick = self.next_partition_clock(effective_confined);
        if self.resident.contains_key(&slot) {
            self.stats.cache_hits += 1;
            if !effective_confined {
                self.public_stats.cache_hits += 1;
            }
            if let Some(entry) = self.resident.get_mut(&slot) {
                entry.lru_tick = lru_tick;
                entry.space_id = space_id;
                entry.is_confined = effective_confined;
                return Ok(entry);
            }
            return Err(LlmRuntimeError::SlotConstructionFailed(slot));
        }

        let rel = self
            .slot_paths
            .get(&slot)
            .cloned()
            .ok_or(LlmRuntimeError::UnregisteredSlot {
                space: Some(space_id),
                slot: Some(slot),
            })?;

        let rel_key = liminika_runtime::ValidatedRelKey::parse(&rel)
            .map_err(|e| map_storage_err(StorageError::from(e), Some(slot)))?;
        let raw = self
            .slot_store
            .read_confined_slot(&rel_key, MAX_LMNKC_BYTES as u64)
            .map_err(|e| map_storage_err(e, Some(slot)))?
            .ok_or(LlmRuntimeError::Io {
                kind: std::io::ErrorKind::NotFound,
                slot: Some(slot),
            })?;
        if raw.len() > MAX_LMNKC_BYTES {
            return Err(map_storage_err(StorageError::LimitExceeded, Some(slot)));
        }

        let payload_crc32 = compute_crc32_ieee(&raw);
        let decoded = match CalibrationProfile::decode(&raw, &self.expected_fingerprint) {
            Ok(a) => a,
            Err(error) => {
                if error == CalibrationError::FingerprintMismatch {
                    self.stats.fingerprint_rejections += 1;
                    if !effective_confined {
                        self.public_stats.fingerprint_rejections += 1;
                    }
                }
                return Err(LlmRuntimeError::Calibration { slot, error });
            }
        };

        let shared_hits_before = self.stats.shared_model_hits;
        let (shared_artifact, shared_simhash) =
            self.intern_shared_model(slot, payload_crc32, decoded)?;
        if !effective_confined && self.stats.shared_model_hits > shared_hits_before {
            self.public_stats.shared_model_hits += 1;
        }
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
            is_confined: effective_confined,
            artifact: shared_artifact,
            simhash: shared_simhash,
            sig_policy,
            verify_exact: self.match_config.verify_exact,
            anchor_sig,
            text_memory: ShortTextMemory::new(),
            lru_tick,
        };
        let new_private_bytes = new_slot.private_ram_bytes();

        while self.partition_resident_count(effective_confined) >= self.lru_capacity {
            let victim = self
                .select_oldest_slot_in_partition(Some(effective_confined), true, None)
                .or_else(|| {
                    self.select_oldest_slot_in_partition(Some(effective_confined), false, None)
                });
            let Some((_, victim_id)) = victim else {
                break;
            };
            self.resident.remove(&victim_id);
            let _ = self.purge_unused_shared_models();
            self.stats.ram_evictions += 1;
            if !effective_confined {
                self.public_stats.ram_evictions += 1;
            }
        }

        while self
            .partition_ram_bytes(effective_confined)
            .saturating_add(new_private_bytes)
            > self.ram_byte_budget
        {
            let Some((_, victim_id)) =
                self.select_oldest_slot_in_partition(Some(effective_confined), true, None)
            else {
                break;
            };
            self.resident.remove(&victim_id);
            let _ = self.purge_unused_shared_models();
            self.stats.ram_evictions += 1;
            self.stats.byte_budget_evictions += 1;
            if !effective_confined {
                self.public_stats.ram_evictions += 1;
                self.public_stats.byte_budget_evictions += 1;
            }
        }

        self.stats.disk_loads += 1;
        self.resident.insert(slot, new_slot);
        self.stats.peak_resident_slots = self.stats.peak_resident_slots.max(self.resident.len());
        if !effective_confined {
            self.public_stats.disk_loads += 1;
            let pub_count = self.partition_resident_count(false);
            self.public_stats.peak_resident_slots =
                self.public_stats.peak_resident_slots.max(pub_count);
        }
        self.resident
            .get_mut(&slot)
            .ok_or(LlmRuntimeError::SlotConstructionFailed(slot))
    }

    fn select_oldest_slot_in_partition(
        &self,
        partition_confined: Option<bool>,
        skip_focused: bool,
        recency: Option<BrokerRecencyView<'_>>,
    ) -> Option<(SpaceId, ExecutorSlotId)> {
        let mut best: Option<(u32, u64, ExecutorSlotId, SpaceId)> = None;
        for (&slot_id, entry) in &self.resident {
            if let Some(target_confined) = partition_confined
                && entry.is_confined != target_confined
            {
                continue;
            }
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
        let (space_id, victim_id) = self.select_oldest_slot_in_partition(None, true, recency)?;
        if let Some(removed) = self.resident.remove(&victim_id) {
            let is_confined = removed.is_confined;
            drop(removed);
            let _ = self.purge_unused_shared_models();
            self.stats.ram_evictions += 1;
            if !is_confined {
                self.public_stats.ram_evictions += 1;
            }
            Some((space_id, victim_id))
        } else {
            None
        }
    }

    /// Immediately evicts `slot` from CPU RAM, releasing its per-space model handle.
    pub fn evict_slot(&mut self, slot: ExecutorSlotId) -> bool {
        if let Some(removed) = self.resident.remove(&slot) {
            let is_confined = removed.is_confined;
            drop(removed);
            let _ = self.purge_unused_shared_models();
            self.stats.ram_evictions += 1;
            if !is_confined {
                self.public_stats.ram_evictions += 1;
            }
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
        let public_count = self.resident.values().filter(|e| !e.is_confined).count() as u64;
        pairs.sort_by_key(|&(tick, _, slot)| (tick, slot));
        let count = pairs.len() as u64;
        self.resident.clear();
        let _ = self.purge_unused_shared_models();
        self.stats.ram_evictions += count;
        self.public_stats.ram_evictions += public_count;
        pairs
            .into_iter()
            .map(|(_, space_id, slot_id)| (space_id, slot_id))
            .collect()
    }
}

fn map_storage_err(err: StorageError, slot: Option<ExecutorSlotId>) -> LlmRuntimeError {
    match err {
        StorageError::PathGuard(pg) => LlmRuntimeError::PathGuard(pg),
        StorageError::AlreadyExists => LlmRuntimeError::Io {
            kind: std::io::ErrorKind::AlreadyExists,
            slot,
        },
        StorageError::LimitExceeded | StorageError::IntegrityUndefined(_) => LlmRuntimeError::Io {
            kind: std::io::ErrorKind::InvalidData,
            slot,
        },
        StorageError::EphemeralPersistDenied | StorageError::Acl(_) => LlmRuntimeError::Io {
            kind: std::io::ErrorKind::PermissionDenied,
            slot,
        },
        StorageError::TransientIo(kind) => LlmRuntimeError::Io { kind, slot },
        _ => LlmRuntimeError::Io {
            kind: std::io::ErrorKind::Other,
            slot,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{CalibrationConfig, calibrate_from_probes};
    use crate::kernel_adapter::ShortTextEntry;
    use crate::math::{RopeGeometry, RopeLayout};
    use liminika_liminal::LogicalEpoch;

    #[test]
    fn private_ram_bytes_public_excludes_confined_slots_and_secret_residuals() {
        let probes: Vec<Vec<f32>> = (0..16)
            .map(|i| {
                let mut v = vec![0.0f32; 8];
                v[i % 8] = 1.0 + (i as f32) * 0.05;
                v[(i + 3) % 8] = -0.3;
                v
            })
            .collect();
        let texts: Vec<&str> = (0..16).map(|_| "neutral calibration probe").collect();
        let geom = RopeGeometry {
            layout: RopeLayout::HalfSplit,
            head_dim: 8,
            rotary_dim: 8,
            num_q_heads: 1,
            num_kv_heads: 1,
            num_layers: 1,
        };
        let fp = CalibrationFingerprint::new(0xAA, [0u8; 32], &texts, geom);
        let profile =
            calibrate_from_probes(&[probes], &texts, fp, geom, CalibrationConfig::default())
                .expect("calibrate");
        let sig_policy = profile.sig_policy;
        let simhash = Arc::new(
            SimHashEncoder::from_projection(8, &profile.simhash_projection).expect("simhash"),
        );
        let art = Arc::new(profile);

        let mut pub_slot = LlmSlot {
            slot_id: ExecutorSlotId(1),
            space_id: SpaceId(0),
            cache_rel_path: "public/a.lmnkc".to_string(),
            is_confined: false,
            artifact: Arc::clone(&art),
            simhash: Arc::clone(&simhash),
            sig_policy,
            verify_exact: true,
            anchor_sig: 0,
            text_memory: ShortTextMemory::new(),
            lru_tick: 1,
        };
        let baseline = pub_slot.private_ram_bytes_public();
        pub_slot.text_memory.insert(ShortTextEntry {
            id: 1,
            locality_sig: 0x11,
            residual: vec![1.0f32; 64],
            text: "SECRET_PROMPT_PAYLOAD".to_string(),
            created_epoch: LogicalEpoch::new(1),
            is_secret: true,
        });
        assert_eq!(
            pub_slot.private_ram_bytes_public(),
            baseline,
            "secret entry text and residual vector lengths must contribute 0 bytes to public RAM metric"
        );
        assert_eq!(pub_slot.cache_rel_path(), Some("public/a.lmnkc"));

        let confined_slot = LlmSlot {
            slot_id: ExecutorSlotId(2),
            space_id: SpaceId(1),
            cache_rel_path: "confined/very_long_secret_space_name.lmnkc".to_string(),
            is_confined: true,
            artifact: art,
            simhash,
            sig_policy,
            verify_exact: true,
            anchor_sig: 0,
            text_memory: ShortTextMemory::new(),
            lru_tick: 2,
        };
        assert_eq!(confined_slot.private_ram_bytes_public(), 0);
        assert_eq!(confined_slot.cache_rel_path(), None);
    }

    #[test]
    fn lmnkc_cache_writes_route_confined_and_shared_slots_through_validated_rel_keys() {
        struct RecordingKeyStore {
            inner: MemorySlotStore,
            written_keys: Arc<std::sync::Mutex<Vec<String>>>,
        }

        impl RawSlotStore for RecordingKeyStore {
            fn read_confined_slot(
                &self,
                rel_key: &liminika_runtime::ValidatedRelKey,
                max_bytes: u64,
            ) -> Result<Option<Vec<u8>>, StorageError> {
                self.inner.read_confined_slot(rel_key, max_bytes)
            }

            fn write_confined_slot_atomic(
                &self,
                rel_key: &liminika_runtime::ValidatedRelKey,
                bytes: &[u8],
            ) -> Result<(), StorageError> {
                self.written_keys
                    .lock()
                    .unwrap()
                    .push(rel_key.as_str().to_string());
                self.inner.write_confined_slot_atomic(rel_key, bytes)
            }

            fn write_confined_slot_create_new(
                &self,
                rel_key: &liminika_runtime::ValidatedRelKey,
                bytes: &[u8],
            ) -> Result<(), StorageError> {
                self.inner.write_confined_slot_create_new(rel_key, bytes)
            }

            fn quarantine_corrupt(&self, rel_key: &liminika_runtime::ValidatedRelKey) {
                self.inner.quarantine_corrupt(rel_key);
            }

            fn delete_slot(
                &self,
                rel_key: &liminika_runtime::ValidatedRelKey,
            ) -> Result<(), StorageError> {
                self.inner.delete_slot(rel_key)
            }

            fn sweep_orphan_temps(
                &self,
                rel_key: &liminika_runtime::ValidatedRelKey,
            ) -> Result<usize, StorageError> {
                self.inner.sweep_orphan_temps(rel_key)
            }
        }

        let probes: Vec<Vec<f32>> = (0..16)
            .map(|i| {
                let mut v = vec![0.0f32; 8];
                v[i % 8] = 1.0 + (i as f32) * 0.05;
                v[(i + 3) % 8] = -0.3;
                v
            })
            .collect();
        let texts: Vec<&str> = (0..16).map(|_| "neutral calibration probe").collect();
        let geom = RopeGeometry {
            layout: RopeLayout::HalfSplit,
            head_dim: 8,
            rotary_dim: 8,
            num_q_heads: 1,
            num_kv_heads: 1,
            num_layers: 1,
        };
        let fp = CalibrationFingerprint::new(0xBB, [0u8; 32], &texts, geom);
        let profile =
            calibrate_from_probes(&[probes], &texts, fp, geom, CalibrationConfig::default())
                .expect("calibrate");
        let written = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut cache = LlmSlotCache::new(
            Box::new(RecordingKeyStore {
                inner: MemorySlotStore::new(),
                written_keys: Arc::clone(&written),
            }),
            fp,
            SlotMatchConfig::default(),
            4,
        );
        cache
            .register_confined_slot(ExecutorSlotId(1), "confined/space.lmnkc")
            .expect("register confined");
        cache
            .write_slot_cache(ExecutorSlotId(1), &profile)
            .expect("write confined lmnkc");
        cache
            .write_shared_cache("shared/model.lmnkc", &profile)
            .expect("write shared lmnkc");

        let recorded = written.lock().unwrap().clone();
        assert_eq!(
            recorded,
            vec![
                "confined/space.lmnkc".to_string(),
                "shared/model.lmnkc".to_string(),
            ]
        );
        let loaded = cache
            .ensure_loaded(SpaceId(1), ExecutorSlotId(1))
            .expect("reload confined lmnkc");
        assert!(loaded.is_confined());
    }

    #[test]
    fn oversized_raw_slot_store_return_fails_closed_with_io_invalid_data_before_decode() {
        struct OversizedKeyStore;

        impl RawSlotStore for OversizedKeyStore {
            fn read_confined_slot(
                &self,
                _rel_key: &liminika_runtime::ValidatedRelKey,
                _max_bytes: u64,
            ) -> Result<Option<Vec<u8>>, StorageError> {
                Ok(Some(vec![0x5Au8; MAX_LMNKC_BYTES + 16]))
            }

            fn write_confined_slot_atomic(
                &self,
                _rel_key: &liminika_runtime::ValidatedRelKey,
                _bytes: &[u8],
            ) -> Result<(), StorageError> {
                Ok(())
            }

            fn write_confined_slot_create_new(
                &self,
                _rel_key: &liminika_runtime::ValidatedRelKey,
                _bytes: &[u8],
            ) -> Result<(), StorageError> {
                Ok(())
            }

            fn quarantine_corrupt(&self, _rel_key: &liminika_runtime::ValidatedRelKey) {}

            fn delete_slot(
                &self,
                _rel_key: &liminika_runtime::ValidatedRelKey,
            ) -> Result<(), StorageError> {
                Ok(())
            }

            fn sweep_orphan_temps(
                &self,
                _rel_key: &liminika_runtime::ValidatedRelKey,
            ) -> Result<usize, StorageError> {
                Ok(0)
            }
        }

        let geom = RopeGeometry {
            layout: RopeLayout::HalfSplit,
            head_dim: 8,
            rotary_dim: 8,
            num_q_heads: 1,
            num_kv_heads: 1,
            num_layers: 1,
        };
        let fp = CalibrationFingerprint::new(0xBC, [0u8; 32], &["probe"], geom);
        let mut cache = LlmSlotCache::new(
            Box::new(OversizedKeyStore),
            fp,
            SlotMatchConfig::default(),
            4,
        );
        cache
            .register_confined_slot(ExecutorSlotId(1), "confined/oversized.lmnkc")
            .expect("register");
        let err = cache
            .ensure_loaded(SpaceId(1), ExecutorSlotId(1))
            .expect_err("oversized slot store return must fail closed");
        assert!(matches!(
            err,
            LlmRuntimeError::Io {
                kind: std::io::ErrorKind::InvalidData,
                slot: Some(ExecutorSlotId(1)),
            }
        ));
    }
}
