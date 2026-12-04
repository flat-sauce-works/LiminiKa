// name: src/cli/src/runtime_bridge.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Upper-layer `ExecutorSlotId <-> LlmSlot` lifecycle bridge synchronizing
//! `liminika-host` [`liminika_host::PageManager`] paging with a CPU-RAM LRU <-> SSD `.lmnkc`
//! [`LlmSlotCache`].
//!
//! # Hardware Trade-Off Invariant
//! - `liminika-host` remains strictly domain-agnostic (`0` LLM dependencies) and
//!   `liminika-adapter` remains strictly host-isolated (`0` external deps, `0` host deps).
//! - Scaling from `16` to `4,096` spaces incurs **`0 B` GPU VRAM growth**: all per-space
//!   calibration priors, `AlignedRademacher` SimHash tables, and short-term memory stay in a
//!   bounded CPU RAM LRU working set backed by confined SSD `.lmnkc` caches.
//! - Evicted spaces reload from SSD `.lmnkc` with zero accuracy degradation and fail-closed
//!   [`liminika_adapter::llm::PrebakeError::FingerprintMismatch`] protection across model changes.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use liminika_adapter::llm::{
    LlmBridgeConfig, LlmKernelBridge, LlmTurnInput, LlmTurnOutcome, PrebakeArtifact, PrebakeError,
    PrebakeFingerprint, SimHashProjection,
};
use liminika_host::{
    EXT_CACHE, ExecutorSlotHook, ExecutorSlotId, PageManager, PagedStepReport, PagedStepRequest,
    PagerError, PathGuardError, SpaceId, validate_archive_relative_path,
    validate_confined_relative_path,
};

/// Guaranteed GPU VRAM residency growth per additional paged LLM space (`0 B`).
pub const GPU_VRAM_DELTA_BYTES: usize = 0;

/// Maximum allowed `.lmnkc` cache size read from SSD (`16 MiB`).
pub const MAX_LMNKC_BYTES: usize = 16 * 1024 * 1024;

/// Structured fail-closed error returned by [`LlmSlotCache`] and [`PagedLlmRuntime`].
#[derive(Debug)]
pub enum RuntimeBridgeError {
    /// Underlying `liminika-host` [`PageManager`] failure.
    Pager(PagerError),
    /// Confined SSD path guard rejection.
    PathGuard(PathGuardError),
    /// `.lmnkc` prebake codec or model fingerprint mismatch failure (fail-closed).
    Prebake {
        /// Offending executor slot handle.
        slot: ExecutorSlotId,
        /// Underlying codec error (e.g., [`PrebakeError::FingerprintMismatch`]).
        error: PrebakeError,
    },
    /// Space referenced an unregistered [`ExecutorSlotId`] or had no slot binding.
    UnregisteredSlot {
        /// Space identifier.
        space: SpaceId,
        /// Missing slot identifier, if bound.
        slot: Option<ExecutorSlotId>,
    },
    /// `.lmnkc` path did not use the universal `.lmnkc` extension.
    InvalidCacheExtension(String),
    /// Decoded [`PrebakeArtifact`] failed [`LlmKernelBridge::from_prebake`] validation.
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
            Self::UnregisteredSlot { space, slot } => match slot {
                Some(s) => write!(
                    f,
                    "space {} references unregistered executor slot {}",
                    space.0, s.0
                ),
                None => write!(f, "space {} has no bound executor slot", space.0),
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

/// CPU-RAM-resident LLM executor slot bound to one [`ExecutorSlotId`] (`0 B` GPU VRAM).
#[derive(Debug, Clone)]
pub struct LlmSlot {
    slot_id: ExecutorSlotId,
    space_id: SpaceId,
    cache_rel_path: String,
    artifact: PrebakeArtifact,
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

    /// Borrows the verified [`PrebakeArtifact`] loaded from SSD `.lmnkc`.
    #[inline]
    #[must_use]
    pub fn artifact(&self) -> &PrebakeArtifact {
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

    /// Estimates the CPU system RAM bytes held by this resident slot (prior, neutral refs,
    /// SimHash projection, and short text memory).
    #[must_use]
    pub fn estimated_ram_bytes(&self) -> usize {
        let prior_bytes = self.artifact.base_prior.mean.len() * std::mem::size_of::<f32>()
            + self
                .artifact
                .base_prior
                .common_basis
                .iter()
                .map(|b| b.len() * std::mem::size_of::<f32>())
                .sum::<usize>();
        let refs_bytes: usize = self
            .artifact
            .neutral_refs
            .iter()
            .map(|r| r.len() * std::mem::size_of::<f32>())
            .sum();
        let simhash_bytes = match &self.artifact.simhash_projection {
            SimHashProjection::RandomRademacher { .. } => std::mem::size_of::<u64>(),
            SimHashProjection::AlignedRademacher { packed_signs } => {
                packed_signs.len() * std::mem::size_of::<u32>()
            }
            SimHashProjection::ContinuousOrthogonal { axes } => axes
                .iter()
                .map(|a| a.len() * std::mem::size_of::<f32>())
                .sum(),
        };
        let text_bytes: usize = self
            .bridge
            .text_memory()
            .iter()
            .map(|e| e.text.len() + e.residual.len() * std::mem::size_of::<f32>())
            .sum();
        std::mem::size_of::<Self>()
            + self.cache_rel_path.len()
            + prior_bytes
            + refs_bytes
            + simhash_bytes
            + text_bytes
    }
}

/// Cumulative CPU-RAM LRU <-> SSD `.lmnkc` lifecycle statistics for [`LlmSlotCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LlmSlotStats {
    /// Number of activations served directly from resident CPU RAM LRU.
    pub cache_hits: u64,
    /// Number of cold activations loaded and decoded from SSD `.lmnkc`.
    pub disk_loads: u64,
    /// Number of resident [`LlmSlot`] entries dropped from CPU RAM (LRU or pager eviction).
    pub ram_evictions: u64,
    /// Number of `.lmnkc` loads rejected fail-closed due to [`PrebakeError::FingerprintMismatch`].
    pub fingerprint_rejections: u64,
    /// Peak simultaneous resident [`LlmSlot`] count observed.
    pub peak_resident_slots: usize,
}

/// Bounded CPU-RAM LRU cache of [`LlmSlot`] instances backed by confined SSD `.lmnkc` files
/// (`0 B` GPU VRAM delta regardless of total registered space count).
#[derive(Debug)]
pub struct LlmSlotCache {
    cache_root: PathBuf,
    expected_fingerprint: PrebakeFingerprint,
    bridge_config: LlmBridgeConfig,
    lru_capacity: usize,
    lru_clock: u64,
    slot_paths: BTreeMap<ExecutorSlotId, String>,
    resident: BTreeMap<ExecutorSlotId, LlmSlot>,
    stats: LlmSlotStats,
}

impl LlmSlotCache {
    /// Creates an empty [`LlmSlotCache`] confined under `cache_root` with bounded RAM `lru_capacity`.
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
            lru_clock: 0,
            slot_paths: BTreeMap::new(),
            resident: BTreeMap::new(),
            stats: LlmSlotStats::default(),
        }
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

    /// Returns `true` when `slot` is currently resident in CPU RAM.
    #[inline]
    #[must_use]
    pub fn is_resident(&self, slot: ExecutorSlotId) -> bool {
        self.resident.contains_key(&slot)
    }

    /// Returns the total CPU system RAM estimated across all currently resident slots.
    #[must_use]
    pub fn resident_ram_bytes(&self) -> usize {
        self.resident
            .values()
            .map(LlmSlot::estimated_ram_bytes)
            .sum()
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
    pub fn get_resident(&self, slot: ExecutorSlotId) -> Option<&LlmSlot> {
        self.resident.get(&slot)
    }

    /// Mutably borrows a RAM-resident [`LlmSlot`] without triggering SSD I/O.
    #[inline]
    #[must_use]
    pub fn get_resident_mut(&mut self, slot: ExecutorSlotId) -> Option<&mut LlmSlot> {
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
                space: SpaceId(0),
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
        fs::write(&target, encoded)
            .map_err(|e| RuntimeBridgeError::Io(format!("write '{}': {e}", target.display())))?;
        Ok(target)
    }

    /// Ensures `slot` is resident in CPU RAM, decoding its SSD `.lmnkc` artifact on miss with
    /// strict [`PrebakeFingerprint`] verification and bounded LRU eviction.
    ///
    /// # Errors
    /// Returns [`RuntimeBridgeError`] if `slot` is unregistered, SSD I/O fails, `.lmnkc` fails
    /// fingerprint/CRC32 verification, or bridge construction fails.
    pub fn ensure_loaded(
        &mut self,
        space_id: SpaceId,
        slot: ExecutorSlotId,
    ) -> Result<&mut LlmSlot, RuntimeBridgeError> {
        self.lru_clock = self.lru_clock.wrapping_add(1);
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
                    space: space_id,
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

        let artifact = match PrebakeArtifact::decode(&raw, &self.expected_fingerprint) {
            Ok(a) => a,
            Err(error) => {
                if error == PrebakeError::FingerprintMismatch {
                    self.stats.fingerprint_rejections += 1;
                }
                return Err(RuntimeBridgeError::Prebake { slot, error });
            }
        };

        let bridge = LlmKernelBridge::from_prebake(&artifact, self.bridge_config)
            .ok_or(RuntimeBridgeError::BridgeConstructionFailed(slot))?;

        // Evict least-recently-used RAM slot strictly before inserting if already at cap.
        while self.resident.len() >= self.lru_capacity {
            let victim = self
                .resident
                .iter()
                .min_by_key(|(_, entry)| entry.lru_tick)
                .map(|(&k, _)| k);
            let Some(victim_id) = victim else {
                break;
            };
            self.resident.remove(&victim_id);
            self.stats.ram_evictions += 1;
        }

        self.stats.disk_loads += 1;
        self.resident.insert(
            slot,
            LlmSlot {
                slot_id: slot,
                space_id,
                cache_rel_path: rel,
                artifact,
                bridge,
                lru_tick: self.lru_clock,
            },
        );
        self.stats.peak_resident_slots = self.stats.peak_resident_slots.max(self.resident.len());
        Ok(self
            .resident
            .get_mut(&slot)
            .expect("inserted slot must be resident"))
    }

    /// Immediately evicts `slot` from CPU RAM, releasing its decoded artifact and bridge state.
    pub fn evict_slot(&mut self, slot: ExecutorSlotId) -> bool {
        if self.resident.remove(&slot).is_some() {
            self.stats.ram_evictions += 1;
            true
        } else {
            false
        }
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
    /// Estimated CPU system RAM bytes occupied by resident [`LlmSlot`] entries.
    pub resident_llm_ram_bytes: usize,
    /// Guaranteed GPU VRAM residency growth (`0 B`).
    pub gpu_vram_delta_bytes: usize,
}

/// Synchronized runtime composing `liminika-host` [`PageManager`] and `liminika-adapter`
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
    /// lockstep with [`PageManager`] page-ins and LRU evictions.
    ///
    /// # Errors
    /// Returns [`RuntimeBridgeError`] on pager fault or fail-closed `.lmnkc` cache load error
    /// (such as [`PrebakeError::FingerprintMismatch`]).
    pub fn step_space(
        &mut self,
        req: PagedStepRequest<'_>,
    ) -> Result<PagedLlmStepOutcome, RuntimeBridgeError> {
        let mut sync = SlotSyncHook {
            cache: &mut self.llm_cache,
            first_error: None,
        };
        let pager_report = self.pager.step_space_with_hook(req, Some(&mut sync))?;
        if let Some(err) = sync.first_error {
            return Err(err);
        }

        Ok(PagedLlmStepOutcome {
            pager_report,
            resident_pager_spaces: self.pager.resident_count(),
            resident_llm_slots: self.llm_cache.resident_count(),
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
                space: space_id,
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

impl ExecutorSlotHook for SlotSyncHook<'_> {
    fn on_slot_activated(&mut self, space_id: SpaceId, slot: ExecutorSlotId) {
        if self.first_error.is_some() {
            return;
        }
        if let Err(err) = self.cache.ensure_loaded(space_id, slot) {
            self.first_error = Some(err);
        }
    }

    fn on_slot_evicted(&mut self, _space_id: SpaceId, slot: ExecutorSlotId) {
        let _ = self.cache.evict_slot(slot);
    }
}
