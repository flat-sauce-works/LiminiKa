// name: src/adapter/src/host/space_runtime.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic composite space host runtime ([`HostSpaceRuntime`]) lowering `.lmnk`
//! [`CompiledSpacePlan`] declarations into stamped 128-byte [`LiminalSpaceMap`] descriptors and
//! driving the `#![no_std]` 16-slot [`CompositeSpaceBoard`] without LLM vocabulary or coupling.

use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use liminika_core::drivers::{DistortionTension, EgoSymmetryConfig, EnvelopeBounds, EnvelopeState};
use liminika_core::foundation::{ComposedPhaseDeltas64, Pod};
use liminika_core::liminal::{
    BoundaryPulse, LMNK_ERR_EPHEMERAL_PERSIST_DENIED, LMNK_ERR_LOCAL_CONTAMINATION,
    LiminalSpaceMap, MAX_ATTENTION_HEADS, MAX_COMPOSITE_SPACES, PhaseQ7, RESTRICT_EPHEMERAL,
    RESTRICT_IMMUTABLE, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED,
    SPACE_KIND_COMPOSITE, SPACE_KIND_EXTERNAL_IO, SPACE_KIND_MUTABLE, SPACE_KIND_NEURAL,
    SPACE_KIND_SINK, SPACE_KIND_SOURCE, SPACE_MAP_FLAG_EPHEMERAL_LAUNCH, SpaceMapError,
    SpaceNodeDesc,
};
use liminika_core::runtime::{
    CompositeSpaceBoard, CompositeStepInput, LMNK_CONTAINER_FLAG_COMPILED_CACHE,
    LMNK_CONTAINER_FLAG_IMMUTABLE, LMNK_CONTAINER_FLAG_LOCAL, LMNK_CONTAINER_FLAG_PORTABLE_PACKAGE,
    LMNK_CONTAINER_FLAG_RUNTIME_SNAPSHOT, LMNK_MAX_CONTAINER_BYTES, LMNK_SECTION_SPACE_MAP,
    LmnkContainerView, LmnkSectionInput, canonical_core_topology_digest,
    required_container_byte_len, stamp_space_map_crc32, write_container_sections_to_bytes,
};
use liminika_dsl::{
    CompiledSpacePlan, SpaceKind, SpaceMapDigestFooter, SpaceRestrict, parse_and_validate_lmnk,
    render_space_plan_mermaid,
};

use crate::host::path_guard::{
    PathGuardError, validate_archive_relative_path, validate_local_output_path,
};

/// Canonical artifact classification across the five LiminiKa file extensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpaceArtifactKind {
    /// Immutable base data container (`.lmnkd`: `IMMUTABLE & !LOCAL`, bound to `public_base_crc32`).
    ImmutableData,
    /// Compiled runtime cache or equilibrium container (`.lmnkc`: `COMPILED_CACHE | RUNTIME_SNAPSHOT`).
    CompiledCache,
    /// Local private differential overlay container (`.lmnkl`: `LOCAL & !PORTABLE_PACKAGE & !IMMUTABLE`).
    LocalOverlay,
    /// Portable Store-only PKZIP distribution package (`.lmnkp`: public-only, double-rejects local).
    PortablePackage,
}

impl SpaceArtifactKind {
    /// Infers the [`SpaceArtifactKind`] from a filesystem path's extension (case-insensitive).
    #[must_use]
    pub fn from_path_extension(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?;
        if ext.eq_ignore_ascii_case("lmnkd") {
            Some(Self::ImmutableData)
        } else if ext.eq_ignore_ascii_case("lmnkc") {
            Some(Self::CompiledCache)
        } else if ext.eq_ignore_ascii_case("lmnkl") {
            Some(Self::LocalOverlay)
        } else if ext.eq_ignore_ascii_case("lmnkp") {
            Some(Self::PortablePackage)
        } else {
            None
        }
    }

    /// Returns the canonical lowercase file extension string without leading dot.
    #[must_use]
    pub const fn extension_str(self) -> &'static str {
        match self {
            Self::ImmutableData => "lmnkd",
            Self::CompiledCache => "lmnkc",
            Self::LocalOverlay => "lmnkl",
            Self::PortablePackage => "lmnkp",
        }
    }
}

/// Structured error returned by [`HostSpaceRuntime`] compilation, stepping, and persistence checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceRuntimeError {
    /// `.lmnk` syntax or semantic validation failure.
    DslError(String),
    /// `.lmnk` input contained no `space` declaration.
    MissingSpaceDeclaration,
    /// Declared `source` path failed strict OS-independent archive path sanitization.
    InvalidSourcePath(PathGuardError),
    /// Core `LiminalSpaceMap` or `CompositeSpaceBoard` validation failure.
    SpaceMap(SpaceMapError),
    /// Requested slot name does not exist in the active composite space map.
    UnknownSlotName(String),
    /// Supplied `EnvelopeBounds` failed invariant validation.
    InvalidEnvelopeBounds,
    /// Persistence or snapshot export denied because `RESTRICT_EPHEMERAL` is active.
    EphemeralPersistenceDenied,
    /// Local-only slot or binary `LOCAL` flag rejected in a public or portable scope.
    LocalContamination(String),
    /// Unified `.lmnkc` container failed binary structure, flag, or extension policy validation.
    ContainerPolicyViolation(String),
    /// Filesystem I/O or output path validation error.
    Io(String),
}

impl fmt::Display for SpaceRuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DslError(msg) => write!(f, "DSL space error: {msg}"),
            Self::MissingSpaceDeclaration => {
                f.write_str("input .lmnk specification contains no 'space' declaration")
            }
            Self::InvalidSourcePath(e) => write!(f, "invalid space source path: {e}"),
            Self::SpaceMap(e) => write!(f, "core space map error: {e:?}"),
            Self::UnknownSlotName(name) => write!(f, "unknown composite space slot '{name}'"),
            Self::InvalidEnvelopeBounds => f.write_str("invalid envelope bounds"),
            Self::EphemeralPersistenceDenied => {
                f.write_str("persistence denied: RESTRICT_EPHEMERAL is active")
            }
            Self::LocalContamination(msg) => write!(f, "local contamination rejected: {msg}"),
            Self::ContainerPolicyViolation(msg) => {
                write!(f, "container policy violation: {msg}")
            }
            Self::Io(msg) => write!(f, "space runtime I/O error: {msg}"),
        }
    }
}

impl std::error::Error for SpaceRuntimeError {}

/// Validates that a parsed unified `.lmnkc` container obeys the fail-closed extension × binary-flag
/// × CRC32-domain invariants for `kind`, returning the verified [`LiminalSpaceMap`] if present.
///
/// # Errors
/// Returns [`SpaceRuntimeError::LocalContamination`] or
/// [`SpaceRuntimeError::ContainerPolicyViolation`] on any policy mismatch.
pub fn validate_container_extension_policy(
    kind: SpaceArtifactKind,
    view: &LmnkContainerView<'_>,
) -> Result<Option<LiminalSpaceMap>, SpaceRuntimeError> {
    let flags = view.header().container_flags;
    let map_opt = view.read_space_map();
    let has_local_map = map_opt.is_some_and(|m| m.local_space_mask != 0);

    match kind {
        SpaceArtifactKind::ImmutableData => {
            if (flags & LMNK_CONTAINER_FLAG_LOCAL) != 0 || has_local_map {
                return Err(SpaceRuntimeError::LocalContamination(
                    ".lmnkd immutable data container cannot carry LOCAL flag or local spaces"
                        .to_string(),
                ));
            }
            if (flags & LMNK_CONTAINER_FLAG_IMMUTABLE) == 0 {
                return Err(SpaceRuntimeError::ContainerPolicyViolation(
                    ".lmnkd container missing required LMNK_CONTAINER_FLAG_IMMUTABLE".to_string(),
                ));
            }
            if let Some(map) = map_opt
                && (map.public_count != map.space_count || map.public_base_crc32 == 0)
            {
                return Err(SpaceRuntimeError::ContainerPolicyViolation(
                    ".lmnkd SpaceMap must be public-only (public_count == space_count) with stamped public_base_crc32"
                        .to_string(),
                ));
            }
        }
        SpaceArtifactKind::LocalOverlay => {
            if (flags & LMNK_CONTAINER_FLAG_LOCAL) == 0 {
                return Err(SpaceRuntimeError::ContainerPolicyViolation(
                    ".lmnkl local overlay container missing required LMNK_CONTAINER_FLAG_LOCAL"
                        .to_string(),
                ));
            }
            if (flags & (LMNK_CONTAINER_FLAG_PORTABLE_PACKAGE | LMNK_CONTAINER_FLAG_IMMUTABLE)) != 0
            {
                return Err(SpaceRuntimeError::ContainerPolicyViolation(
                    ".lmnkl local overlay container cannot set PORTABLE_PACKAGE or IMMUTABLE"
                        .to_string(),
                ));
            }
        }
        SpaceArtifactKind::CompiledCache => {
            let valid_cache_role = (flags
                & (LMNK_CONTAINER_FLAG_COMPILED_CACHE | LMNK_CONTAINER_FLAG_RUNTIME_SNAPSHOT))
                != 0;
            if !valid_cache_role {
                return Err(SpaceRuntimeError::ContainerPolicyViolation(
                    ".lmnkc container missing COMPILED_CACHE or RUNTIME_SNAPSHOT flag".to_string(),
                ));
            }
            if has_local_map && (flags & LMNK_CONTAINER_FLAG_LOCAL) == 0 {
                return Err(SpaceRuntimeError::LocalContamination(
                    ".lmnkc container with local spaces requires LMNK_CONTAINER_FLAG_LOCAL"
                        .to_string(),
                ));
            }
        }
        SpaceArtifactKind::PortablePackage => {
            if (flags & LMNK_CONTAINER_FLAG_LOCAL) != 0 || has_local_map {
                return Err(SpaceRuntimeError::LocalContamination(
                    "portable package cannot embed LOCAL container or local spaces".to_string(),
                ));
            }
        }
    }

    Ok(map_opt)
}

/// Lowers typed DSL [`SpaceKind`] flags into core `SPACE_KIND_*` bitmask (single point of truth).
#[inline]
#[must_use]
pub fn lower_space_kind_flags(kinds: &[SpaceKind]) -> u8 {
    let mut bits = 0u8;
    for &k in kinds {
        bits |= match k {
            SpaceKind::Source => SPACE_KIND_SOURCE,
            SpaceKind::Sink => SPACE_KIND_SINK,
            SpaceKind::Composite => SPACE_KIND_COMPOSITE,
            SpaceKind::ExternalIo => SPACE_KIND_EXTERNAL_IO,
            SpaceKind::Mutable => SPACE_KIND_MUTABLE,
            SpaceKind::Neural => SPACE_KIND_NEURAL,
        };
    }
    bits
}

/// Lowers typed DSL [`SpaceRestrict`] flags into core 5-bit `RESTRICT_*` bitmask (single point of truth).
#[inline]
#[must_use]
pub fn lower_space_restrict_mask(restricts: &[SpaceRestrict]) -> u8 {
    let mut bits = 0u8;
    for &r in restricts {
        bits |= match r {
            SpaceRestrict::LocalOnly => RESTRICT_LOCAL_ONLY,
            SpaceRestrict::NoEgress => RESTRICT_NO_EGRESS,
            SpaceRestrict::Immutable => RESTRICT_IMMUTABLE,
            SpaceRestrict::Pinned => RESTRICT_PINNED,
            SpaceRestrict::Ephemeral => RESTRICT_EPHEMERAL,
        };
    }
    bits
}

/// Lowers a validated [`CompiledSpacePlan`] into a stamped 128-byte [`LiminalSpaceMap`],
/// verifying every declared `source_path` against [`validate_archive_relative_path`].
///
/// # Errors
/// Returns [`SpaceRuntimeError::InvalidSourcePath`] or [`SpaceRuntimeError::SpaceMap`].
pub fn compile_space_plan_to_map(
    plan: &CompiledSpacePlan,
) -> Result<LiminalSpaceMap, SpaceRuntimeError> {
    let mut nodes = Vec::with_capacity(plan.slots.len());
    for slot in &plan.slots {
        if let Some(ref src) = slot.source_path {
            validate_archive_relative_path(src).map_err(SpaceRuntimeError::InvalidSourcePath)?;
        }
        nodes.push(SpaceNodeDesc {
            parent_idx_plus1: slot.parent_idx_plus1,
            depth: slot.depth,
            kind_flags: lower_space_kind_flags(&slot.kinds),
            restrict_mask: lower_space_restrict_mask(&slot.effective_restricts),
            overlay_base_plus1: slot.overlay_base_plus1,
            initial_weight_q7: slot.initial_weight_q7,
        });
    }
    let mut map = LiminalSpaceMap::from_nodes(canonical_core_topology_digest(), 0, &nodes)
        .map_err(SpaceRuntimeError::SpaceMap)?;
    let _ = stamp_space_map_crc32(&mut map).map_err(SpaceRuntimeError::SpaceMap)?;
    Ok(map)
}

/// Canonical domain-agnostic host runtime wrapping the `#![no_std]` 16-slot
/// [`CompositeSpaceBoard`], `EnvelopeState`, human-readable slot labels, ephemeral persistence
/// guards, replay auditing, and Mermaid SSOT rendering.
#[derive(Debug, Clone)]
pub struct HostSpaceRuntime {
    plan: CompiledSpacePlan,
    board: CompositeSpaceBoard,
    envelope_bounds: EnvelopeBounds,
    envelope_state: EnvelopeState,
    distortion_tension: DistortionTension,
    detached_local: bool,
}

impl HostSpaceRuntime {
    /// Parses a `.lmnk` specification string, selects its first `space` declaration, lowers it
    /// into a stamped 128-byte [`LiminalSpaceMap`], and initializes a [`CompositeSpaceBoard`].
    ///
    /// # Errors
    /// Returns [`SpaceRuntimeError`] if parsing, path sanitization, or map stamping fails.
    pub fn from_dsl_str(src: &str) -> Result<Self, SpaceRuntimeError> {
        let program = parse_and_validate_lmnk(src).map_err(SpaceRuntimeError::DslError)?;
        let plan = program
            .spaces
            .into_iter()
            .next()
            .ok_or(SpaceRuntimeError::MissingSpaceDeclaration)?;
        Self::from_space_plan(plan)
    }

    /// Initializes a [`HostSpaceRuntime`] directly from a validated [`CompiledSpacePlan`].
    ///
    /// # Errors
    /// Returns [`SpaceRuntimeError`] on source-path rejection or map validation failure.
    pub fn from_space_plan(plan: CompiledSpacePlan) -> Result<Self, SpaceRuntimeError> {
        let map = compile_space_plan_to_map(&plan)?;
        let board =
            CompositeSpaceBoard::from_stamped_map(map).map_err(SpaceRuntimeError::SpaceMap)?;
        Ok(Self {
            plan,
            board,
            envelope_bounds: EnvelopeBounds::new(),
            envelope_state: EnvelopeState::new(),
            distortion_tension: DistortionTension::default(),
            detached_local: false,
        })
    }

    /// Returns a cloned runtime launched in non-persistent ephemeral mode (`RESTRICT_EPHEMERAL`
    /// applied to `root_restrict_floor`, re-stamped with invariant `public_base_crc32`).
    ///
    /// # Errors
    /// Returns [`SpaceRuntimeError::SpaceMap`] if stamping fails.
    pub fn with_ephemeral_launch(&self) -> Result<Self, SpaceRuntimeError> {
        let mut map = self.board.map.with_ephemeral_launch();
        let _ = stamp_space_map_crc32(&mut map).map_err(SpaceRuntimeError::SpaceMap)?;
        let board =
            CompositeSpaceBoard::from_stamped_map(map).map_err(SpaceRuntimeError::SpaceMap)?;
        Ok(Self {
            plan: self.plan.clone(),
            board,
            envelope_bounds: self.envelope_bounds,
            envelope_state: EnvelopeState::new(),
            distortion_tension: DistortionTension::default(),
            detached_local: self.detached_local,
        })
    }

    /// Returns a cloned runtime with all `RESTRICT_LOCAL_ONLY` suffix spaces detached, preserving
    /// bit-identical `public_base_crc32` while recomputing `active_map_crc32`.
    ///
    /// # Errors
    /// Returns [`SpaceRuntimeError`] if `public_count == 0` or map stamping fails.
    pub fn detach_local_spaces(&self) -> Result<Self, SpaceRuntimeError> {
        let detached_plan = self
            .plan
            .detach_local_slots()
            .map_err(SpaceRuntimeError::DslError)?;
        let mut map = self
            .board
            .map
            .detach_local_spaces()
            .map_err(SpaceRuntimeError::SpaceMap)?;
        let _ = stamp_space_map_crc32(&mut map).map_err(SpaceRuntimeError::SpaceMap)?;
        let board =
            CompositeSpaceBoard::from_stamped_map(map).map_err(SpaceRuntimeError::SpaceMap)?;
        Ok(Self {
            plan: detached_plan,
            board,
            envelope_bounds: self.envelope_bounds,
            envelope_state: EnvelopeState::new(),
            distortion_tension: DistortionTension::default(),
            detached_local: true,
        })
    }

    /// Returns a cloned runtime with `RESTRICT_PINNED` monotonically added to `slot_name` (and any
    /// descendants) and both CRC32 digests re-stamped.
    ///
    /// # Errors
    /// Returns [`SpaceRuntimeError::UnknownSlotName`] if `slot_name` is not found.
    pub fn with_slot_pinned(&self, slot_name: &str) -> Result<Self, SpaceRuntimeError> {
        let target_idx = self
            .slot_index_by_name(slot_name)
            .ok_or_else(|| SpaceRuntimeError::UnknownSlotName(slot_name.to_string()))?;
        let mut pinned_plan = self.plan.clone();
        let mut pinned_indices = vec![false; pinned_plan.slots.len()];
        pinned_indices[target_idx] = true;
        for idx in (target_idx + 1)..pinned_plan.slots.len() {
            if let Some(p) = pinned_plan.slots[idx].parent_slot()
                && pinned_indices[usize::from(p)]
            {
                pinned_indices[idx] = true;
            }
        }
        for (idx, is_pinned) in pinned_indices.into_iter().enumerate() {
            if is_pinned
                && !pinned_plan.slots[idx]
                    .effective_restricts
                    .contains(&SpaceRestrict::Pinned)
            {
                pinned_plan.slots[idx]
                    .effective_restricts
                    .push(SpaceRestrict::Pinned);
                pinned_plan.slots[idx].effective_restricts.sort();
            }
        }
        let mut map = compile_space_plan_to_map(&pinned_plan)?;
        if self.is_ephemeral_launch() {
            map = map.with_ephemeral_launch();
            let _ = stamp_space_map_crc32(&mut map).map_err(SpaceRuntimeError::SpaceMap)?;
        }
        let board =
            CompositeSpaceBoard::from_stamped_map(map).map_err(SpaceRuntimeError::SpaceMap)?;
        Ok(Self {
            plan: pinned_plan,
            board,
            envelope_bounds: self.envelope_bounds,
            envelope_state: EnvelopeState::new(),
            distortion_tension: DistortionTension::default(),
            detached_local: self.detached_local,
        })
    }

    /// Returns the compiled `.lmnk` space plan.
    #[inline]
    #[must_use]
    pub const fn plan(&self) -> &CompiledSpacePlan {
        &self.plan
    }

    /// Returns the stamped 128-byte [`LiminalSpaceMap`].
    #[inline]
    #[must_use]
    pub const fn map(&self) -> &LiminalSpaceMap {
        &self.board.map
    }

    /// Returns a read-only reference to the `1,152`-byte [`CompositeSpaceBoard`].
    #[inline]
    #[must_use]
    pub const fn board(&self) -> &CompositeSpaceBoard {
        &self.board
    }

    /// Returns the active [`EnvelopeBounds`].
    #[inline]
    #[must_use]
    pub const fn envelope_bounds(&self) -> &EnvelopeBounds {
        &self.envelope_bounds
    }

    /// Returns the live [`EnvelopeState`].
    #[inline]
    #[must_use]
    pub const fn envelope_state(&self) -> &EnvelopeState {
        &self.envelope_state
    }

    /// Returns the live [`DistortionTension`] controller mediating Ego/Envelope homeostasis.
    #[inline]
    #[must_use]
    pub const fn distortion_tension(&self) -> &DistortionTension {
        &self.distortion_tension
    }

    /// Updates [`EnvelopeBounds`] after validating numeric invariants.
    ///
    /// # Errors
    /// Returns [`SpaceRuntimeError::InvalidEnvelopeBounds`] if `bounds.validate_invariants()` fails.
    pub fn set_envelope_bounds(&mut self, bounds: EnvelopeBounds) -> Result<(), SpaceRuntimeError> {
        if !bounds.validate_invariants() {
            return Err(SpaceRuntimeError::InvalidEnvelopeBounds);
        }
        self.envelope_bounds = bounds;
        Ok(())
    }

    /// Resets transient pulse slots, `EnvelopeState`, and `DistortionTension` while preserving
    /// permanent pin floors.
    pub fn reset_board_and_envelope(&mut self) {
        self.board.reset_pulses();
        self.envelope_state.reset_preserving_pin_floor();
        self.distortion_tension = DistortionTension::default();
    }

    /// Resolves a slot index (`0..space_count`) by its declared `.lmnk` name.
    #[must_use]
    pub fn slot_index_by_name(&self, name: &str) -> Option<usize> {
        self.plan
            .slots
            .iter()
            .find(|s| s.name == name)
            .map(|s| usize::from(s.slot_idx))
    }

    /// Resolves a declared `.lmnk` name by slot index.
    #[must_use]
    pub fn slot_name(&self, slot_idx: usize) -> Option<&str> {
        self.plan.slots.get(slot_idx).map(|s| s.name.as_str())
    }

    /// Returns `true` when this runtime carries `RESTRICT_EPHEMERAL` on `root_restrict_floor`.
    #[inline]
    #[must_use]
    pub const fn is_ephemeral_launch(&self) -> bool {
        (self.board.map.root_restrict_floor & RESTRICT_EPHEMERAL) != 0
            || (self.board.map.map_flags & SPACE_MAP_FLAG_EPHEMERAL_LAUNCH) != 0
    }

    /// Records a single slot observation on the shared board and propagates upward taint.
    ///
    /// # Errors
    /// Returns [`SpaceRuntimeError::SpaceMap`] on invalid slot index or corrupted map.
    pub fn record_slot_observation(
        &mut self,
        slot_idx: usize,
        pressure_q15: u16,
        pressure_delta_q15: i16,
        chatter_q7: u8,
        observed: bool,
        epoch_id: u32,
    ) -> Result<BoundaryPulse, SpaceRuntimeError> {
        self.board
            .record_slot_observation(
                slot_idx,
                pressure_q15,
                pressure_delta_q15,
                chatter_q7,
                observed,
                epoch_id,
            )
            .map_err(SpaceRuntimeError::SpaceMap)
    }

    /// Executes one full Lv.4 composite arbitration step on the shared board.
    ///
    /// # Errors
    /// Returns [`SpaceRuntimeError::SpaceMap`] on invalid slot or corrupted map.
    pub fn step_composite(
        &mut self,
        input: &CompositeStepInput,
        ego_cfg: Option<&EgoSymmetryConfig>,
    ) -> Result<BoundaryPulse, SpaceRuntimeError> {
        self.board
            .evaluate_composite_step(
                input,
                ego_cfg,
                &self.envelope_bounds,
                &mut self.envelope_state,
                Some(&mut self.distortion_tension),
            )
            .map_err(SpaceRuntimeError::SpaceMap)
    }

    /// Projects slot `slot_idx`'s pulse through an external I/O aperture, blocking local suffix
    /// slots, static `RESTRICT_NO_EGRESS` slots, and `NO_EGRESS`-tainted public parent pulses.
    #[inline]
    #[must_use]
    pub const fn project_external_io(&self, slot_idx: usize) -> Option<BoundaryPulse> {
        self.board.project_external_io(slot_idx)
    }

    /// Computes the deterministic IEEE 802.3 CRC32 over all `1,152` bytes of the active board.
    #[inline]
    #[must_use]
    pub fn replay_audit_crc32(&self) -> u32 {
        self.board.board_replay_crc32()
    }

    /// Composes per-slot 64-lane Q7 phase profiles according to a resolved [`BoundaryPulse`]
    /// using non-saturating, source-weight-normalized signed arithmetic (`0 alloc`, `0 fdiv`),
    /// returning both Q7 and sub-LSB Q15 deltas in [`ComposedPhaseDeltas64`].
    #[inline]
    #[must_use]
    pub fn compose_pulse_phase_deltas_64(
        &self,
        pulse: &BoundaryPulse,
        slot_profiles: &[[PhaseQ7; MAX_ATTENTION_HEADS]; MAX_COMPOSITE_SPACES],
    ) -> ComposedPhaseDeltas64 {
        self.board
            .compose_pulse_phase_deltas_64(pulse, slot_profiles)
    }

    /// Returns `true` when any `RESTRICT_LOCAL_ONLY` suffix slot is attached.
    #[inline]
    #[must_use]
    pub const fn has_local_spaces(&self) -> bool {
        self.board.map.local_space_mask != 0
    }

    /// Verifies that no `RESTRICT_EPHEMERAL` floor, slot restriction, or pulse taint is active.
    ///
    /// # Errors
    /// Returns [`SpaceRuntimeError::EphemeralPersistenceDenied`] when ephemeral mode is active.
    pub fn ensure_persistable(&self) -> Result<(), SpaceRuntimeError> {
        if self.is_ephemeral_launch() {
            return Err(SpaceRuntimeError::EphemeralPersistenceDenied);
        }
        let count = usize::from(self.board.map.space_count).min(MAX_COMPOSITE_SPACES);
        for slot in 0..count {
            if let Some(eff) = self.board.map.effective_restrict_at(slot)
                && eff.contains(RESTRICT_EPHEMERAL)
            {
                return Err(SpaceRuntimeError::EphemeralPersistenceDenied);
            }
            if self.board.pulses[slot]
                .taint_restrict()
                .contains(RESTRICT_EPHEMERAL)
            {
                return Err(SpaceRuntimeError::EphemeralPersistenceDenied);
            }
        }
        Ok(())
    }

    /// Exports the raw `1,152`-byte board snapshot for persistence, failing closed whenever
    /// `RESTRICT_EPHEMERAL` is active on the root floor or any active pulse slot.
    ///
    /// # Errors
    /// Returns [`SpaceRuntimeError::EphemeralPersistenceDenied`] if `RESTRICT_EPHEMERAL` is active.
    pub fn export_board_snapshot_bytes(&self) -> Result<Vec<u8>, SpaceRuntimeError> {
        self.ensure_persistable()?;
        Ok(self.board.as_bytes().to_vec())
    }

    /// Renders a canonical, self-contained public-only `.lmnk` source specification strictly from
    /// the detached public prefix (`0..public_count`), guaranteeing zero bits of local slot names,
    /// local source paths, or local overlay declarations leak into portable `.lmnkp` packages.
    ///
    /// # Errors
    /// Returns [`SpaceRuntimeError::EphemeralPersistenceDenied`] if any public slot is ephemeral,
    /// or [`SpaceRuntimeError::DslError`] if detachment fails.
    pub fn render_public_dsl_source(&self) -> Result<String, SpaceRuntimeError> {
        let detached = self.detach_local_spaces()?;
        detached.ensure_persistable()?;
        Ok(render_space_plan_dsl_recursive(&detached.plan, 0, 0))
    }

    /// Serializes this runtime's [`LiminalSpaceMap`] (plus optional extra sections) into a unified
    /// 64B-aligned `.lmnkc`/`.lmnkd`/`.lmnkl` container enforcing extension × flag × ephemeral rules.
    ///
    /// # Errors
    /// Returns [`SpaceRuntimeError::EphemeralPersistenceDenied`],
    /// [`SpaceRuntimeError::LocalContamination`], or
    /// [`SpaceRuntimeError::ContainerPolicyViolation`].
    pub fn to_space_container_bytes(
        &self,
        kind: SpaceArtifactKind,
        portable_flag: bool,
        timestamp_epoch_sec: u64,
        extra_sections: &[LmnkSectionInput<'_>],
    ) -> Result<Vec<u8>, SpaceRuntimeError> {
        self.ensure_persistable()?;
        let has_local = self.has_local_spaces();
        let container_flags = match kind {
            SpaceArtifactKind::ImmutableData => {
                if has_local {
                    return Err(SpaceRuntimeError::LocalContamination(
                        "cannot emit .lmnkd while local spaces are attached; call detach_local_spaces() first"
                            .to_string(),
                    ));
                }
                if portable_flag {
                    LMNK_CONTAINER_FLAG_IMMUTABLE | LMNK_CONTAINER_FLAG_PORTABLE_PACKAGE
                } else {
                    LMNK_CONTAINER_FLAG_IMMUTABLE
                }
            }
            SpaceArtifactKind::LocalOverlay => {
                if portable_flag {
                    return Err(SpaceRuntimeError::LocalContamination(
                        "cannot set PORTABLE_PACKAGE on .lmnkl local overlay container".to_string(),
                    ));
                }
                LMNK_CONTAINER_FLAG_LOCAL
            }
            SpaceArtifactKind::CompiledCache => {
                if has_local && portable_flag {
                    return Err(SpaceRuntimeError::LocalContamination(
                        "cannot mark a local-attached .lmnkc container as PORTABLE_PACKAGE"
                            .to_string(),
                    ));
                }
                let mut f = LMNK_CONTAINER_FLAG_COMPILED_CACHE;
                if has_local {
                    f |= LMNK_CONTAINER_FLAG_LOCAL;
                }
                if portable_flag {
                    f |= LMNK_CONTAINER_FLAG_PORTABLE_PACKAGE;
                }
                f
            }
            SpaceArtifactKind::PortablePackage => {
                return Err(SpaceRuntimeError::ContainerPolicyViolation(
                    "use LmnkPackageBuilder for .lmnkp outer archives".to_string(),
                ));
            }
        };

        let mut sections = Vec::with_capacity(1 + extra_sections.len());
        sections.push(LmnkSectionInput {
            kind: LMNK_SECTION_SPACE_MAP,
            flags: 0,
            payload: self.board.map.as_bytes(),
        });
        sections.extend_from_slice(extra_sections);

        let req = required_container_byte_len(&sections).map_err(|status| {
            SpaceRuntimeError::ContainerPolicyViolation(format!(
                "container sizing failed: {} ({})",
                status.as_str(),
                status.code()
            ))
        })?;
        let mut out = vec![0_u8; req];
        let written = write_container_sections_to_bytes(
            container_flags,
            timestamp_epoch_sec,
            &sections,
            &mut out,
        )
        .map_err(|status| {
            if status == LMNK_ERR_EPHEMERAL_PERSIST_DENIED {
                SpaceRuntimeError::EphemeralPersistenceDenied
            } else if status == LMNK_ERR_LOCAL_CONTAMINATION {
                SpaceRuntimeError::LocalContamination(format!(
                    "core rejected local container flags ({})",
                    status.as_str()
                ))
            } else {
                SpaceRuntimeError::ContainerPolicyViolation(format!(
                    "container write failed: {} ({})",
                    status.as_str(),
                    status.code()
                ))
            }
        })?;
        out.truncate(written);
        Ok(out)
    }

    /// Writes a space container to `path` after enforcing Track B output path sanitization and
    /// extension × binary-flag × ephemeral invariants.
    ///
    /// # Errors
    /// Returns [`SpaceRuntimeError`] on unsafe path, ephemeral restriction, policy violation, or I/O.
    pub fn save_space_container_to_path(
        &self,
        path: impl AsRef<Path>,
        kind: SpaceArtifactKind,
        portable_flag: bool,
        timestamp_epoch_sec: u64,
        extra_sections: &[LmnkSectionInput<'_>],
    ) -> Result<usize, SpaceRuntimeError> {
        let p = path.as_ref();
        validate_local_output_path(p).map_err(|e| {
            SpaceRuntimeError::Io(format!("unsafe output path {}: {e}", p.display()))
        })?;
        let bytes = self.to_space_container_bytes(
            kind,
            portable_flag,
            timestamp_epoch_sec,
            extra_sections,
        )?;
        if let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| {
                SpaceRuntimeError::Io(format!(
                    "failed to create directory {}: {e}",
                    parent.display()
                ))
            })?;
        }
        std::fs::write(p, &bytes)
            .map_err(|e| SpaceRuntimeError::Io(format!("failed to write {}: {e}", p.display())))?;
        Ok(bytes.len())
    }

    /// Loads and validates a bounded unified container (`.lmnkd`/`.lmnkc`/`.lmnkl`) from `path`
    /// and enforces its extension × binary-flag × CRC32-domain policy.
    ///
    /// # Errors
    /// Returns [`SpaceRuntimeError`] on I/O, cap overflow, container corruption, or policy mismatch.
    pub fn load_space_map_from_container_path(
        path: impl AsRef<Path>,
        kind: SpaceArtifactKind,
    ) -> Result<Option<LiminalSpaceMap>, SpaceRuntimeError> {
        let p = path.as_ref();
        let file = File::open(p)
            .map_err(|e| SpaceRuntimeError::Io(format!("failed to open {}: {e}", p.display())))?;
        let meta_len = file
            .metadata()
            .map_err(|e| SpaceRuntimeError::Io(format!("failed to stat {}: {e}", p.display())))?
            .len();
        if meta_len > LMNK_MAX_CONTAINER_BYTES as u64 {
            return Err(SpaceRuntimeError::ContainerPolicyViolation(format!(
                "container {} ({meta_len} B) exceeds cap {LMNK_MAX_CONTAINER_BYTES}",
                p.display()
            )));
        }
        let mut bytes = Vec::with_capacity((meta_len as usize).min(LMNK_MAX_CONTAINER_BYTES));
        file.take((LMNK_MAX_CONTAINER_BYTES as u64).saturating_add(1))
            .read_to_end(&mut bytes)
            .map_err(|e| SpaceRuntimeError::Io(format!("failed to read {}: {e}", p.display())))?;
        if bytes.len() > LMNK_MAX_CONTAINER_BYTES {
            return Err(SpaceRuntimeError::ContainerPolicyViolation(format!(
                "container {} exceeds cap {LMNK_MAX_CONTAINER_BYTES}",
                p.display()
            )));
        }
        let view = LmnkContainerView::parse(&bytes).map_err(|status| {
            if status == LMNK_ERR_EPHEMERAL_PERSIST_DENIED {
                SpaceRuntimeError::EphemeralPersistenceDenied
            } else if status == LMNK_ERR_LOCAL_CONTAMINATION {
                SpaceRuntimeError::LocalContamination(format!(
                    "container {} failed local gate: {}",
                    p.display(),
                    status.as_str()
                ))
            } else {
                SpaceRuntimeError::ContainerPolicyViolation(format!(
                    "container {} parse failed: {} ({})",
                    p.display(),
                    status.as_str(),
                    status.code()
                ))
            }
        })?;
        validate_container_extension_policy(kind, &view)
    }

    /// Renders the single-source-of-truth Mermaid `flowchart TD` diagram stamped with live
    /// `public_base_crc32` and `active_map_crc32` digests.
    #[must_use]
    pub fn render_mermaid(&self) -> String {
        render_space_plan_mermaid(
            &self.plan,
            Some(SpaceMapDigestFooter {
                public_base_crc32: self.board.map.public_base_crc32,
                active_map_crc32: self.board.map.active_map_crc32,
                ephemeral_launch: self.is_ephemeral_launch(),
                detached_local: self.detached_local,
            }),
        )
    }
}

fn render_space_plan_dsl_recursive(
    plan: &CompiledSpacePlan,
    slot_idx: usize,
    indent: usize,
) -> String {
    use std::fmt::Write as _;
    let pad = " ".repeat(indent);
    let inner = " ".repeat(indent + 4);
    let slot = &plan.slots[slot_idx];
    let mut out = String::new();
    let _ = writeln!(out, "{pad}space {} {{", slot.name);
    if !slot.kinds.is_empty() {
        let joined = slot
            .kinds
            .iter()
            .map(|k| k.as_str())
            .collect::<Vec<_>>()
            .join(" | ");
        let _ = writeln!(out, "{inner}kind = {joined}");
    }
    if !slot.effective_restricts.is_empty() {
        let joined = slot
            .effective_restricts
            .iter()
            .map(|r| r.as_str())
            .collect::<Vec<_>>()
            .join(" | ");
        let _ = writeln!(out, "{inner}restrict = {joined}");
    }
    if slot.initial_weight_q7 != 128 {
        let weight_f32 = f32::from(slot.initial_weight_q7) / 128.0_f32;
        let _ = writeln!(out, "{inner}weight = {weight_f32:.6}");
    }
    if let Some(ref target) = slot.overlay_target_name {
        let _ = writeln!(out, "{inner}overlay = {target}");
    }
    if let Some(ref src) = slot.source_path {
        let _ = writeln!(out, "{inner}source = \"{src}\"");
    }
    for child in &plan.slots {
        if child.parent_slot().map(usize::from) == Some(slot_idx) {
            out.push_str(&render_space_plan_dsl_recursive(
                plan,
                usize::from(child.slot_idx),
                indent + 4,
            ));
        }
    }
    let _ = writeln!(out, "{pad}}}");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_core::liminal::{
        PULSE_FLAG_CONFLICT_UNRESOLVED, PULSE_FLAG_ENVELOPE_CLIPPED, PULSE_FLAG_EXCESS_VETO,
        PULSE_FLAG_INTERVENED,
    };

    const DEMO_LMNK: &str = include_str!("../../../../examples/dsl/composite_demo.lmnk");

    #[test]
    fn test_host_space_runtime_lowers_demo_detaches_ephemeral_and_blocks_side_channel() {
        let mut attached = HostSpaceRuntime::from_dsl_str(DEMO_LMNK).expect("load composite_demo");
        assert_eq!(attached.map().space_count, 5);
        assert_eq!(attached.map().public_count, 4);
        assert_eq!(attached.slot_index_by_name("answer"), Some(0));
        assert_eq!(attached.slot_index_by_name("llm"), Some(1));
        assert_eq!(attached.slot_index_by_name("db_fact"), Some(2));
        assert_eq!(attached.slot_index_by_name("web_search"), Some(3));
        assert_eq!(attached.slot_index_by_name("history_local"), Some(4));

        // Detach local + ephemeral launch preserve `public_base_crc32` bit-identically.
        let detached = attached.detach_local_spaces().expect("detach local");
        let ephemeral = attached.with_ephemeral_launch().expect("ephemeral");
        assert_eq!(
            attached.map().public_base_crc32,
            detached.map().public_base_crc32
        );
        assert_eq!(
            attached.map().public_base_crc32,
            ephemeral.map().public_base_crc32
        );
        assert_ne!(
            attached.map().active_map_crc32,
            detached.map().active_map_crc32
        );
        assert_ne!(
            attached.map().active_map_crc32,
            ephemeral.map().active_map_crc32
        );
        assert_ne!(
            detached.map().active_map_crc32,
            ephemeral.map().active_map_crc32
        );

        // Ephemeral launch denies board snapshot persistence fail-closed.
        assert_eq!(
            ephemeral.export_board_snapshot_bytes(),
            Err(SpaceRuntimeError::EphemeralPersistenceDenied)
        );
        assert_eq!(attached.export_board_snapshot_bytes().unwrap().len(), 1_152);

        // Mode 1 -> Mode 2 -> Mode 3a pinned veto & indirect side-channel egress block.
        let input = CompositeStepInput {
            parent_slot: 0,
            source_space_mask: (1 << 2) | (1 << 3),
            observed: true,
            conflict_delta_q7: 96,
            eps_self_q7: 12,
            pressure_q15: 12_000,
            pressure_delta_q15: 256,
            chatter_q7: 6,
            epoch_id: 1,
        };
        let p_m1 = attached.step_composite(&input, None).unwrap();
        assert_ne!(p_m1.pulse_flags & PULSE_FLAG_CONFLICT_UNRESOLVED, 0);

        let ego = EgoSymmetryConfig::enabled(0xA11C_E505, 96);
        let p_m2 = attached.step_composite(&input, Some(&ego)).unwrap();
        assert_ne!(p_m2.pulse_flags & PULSE_FLAG_INTERVENED, 0);
        assert_eq!(p_m2.pull_space_mask, 1 << 2);
        assert_eq!(p_m2.reject_space_mask, 1 << 3);
        assert!(attached.project_external_io(0).is_some());

        // Local observation taints `answer` (slot 0) with `NO_EGRESS`, blocking external aperture.
        let _ = attached
            .record_slot_observation(4, 9_000, 0, 2, true, 2)
            .unwrap();
        assert!(attached.project_external_io(4).is_none());
        assert!(attached.project_external_io(0).is_none());

        // Mode 3a: pinning `web_search` vetoes Ego reject via Envelope.
        let mut pinned = attached.with_slot_pinned("web_search").expect("pin web");
        let p_m3a = pinned.step_composite(&input, Some(&ego)).unwrap();
        assert_eq!(p_m3a.envelope_vetoed_mask, 1 << 3);
        assert_eq!(p_m3a.reject_space_mask, 0);
        assert_ne!(p_m3a.pulse_flags & PULSE_FLAG_ENVELOPE_CLIPPED, 0);
        assert_ne!(p_m3a.pulse_flags & PULSE_FLAG_EXCESS_VETO, 0);

        let mmd = attached.render_mermaid();
        assert!(mmd.contains("flowchart TD"));
        assert!(mmd.contains(&format!("0x{:08X}", attached.map().public_base_crc32)));
    }

    #[test]
    fn test_host_space_runtime_enforces_path_guard_on_reserved_windows_device_names() {
        let bad = "space root { kind = source source = \"facts/CON.lmnkd\" }";
        let err = HostSpaceRuntime::from_dsl_str(bad).unwrap_err();
        assert!(matches!(err, SpaceRuntimeError::InvalidSourcePath(_)));
    }
}
