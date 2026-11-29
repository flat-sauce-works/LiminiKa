// name: src/core/src/liminal/composite.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Flat composite-space descriptor ([`LiminalSpaceMap`], 128 B), node descriptors
//! ([`SpaceNodeDesc`], 6 B), monotonic 5-bit restriction algebra, and zero-cost domain-typed
//! digest wrappers bridging out-of-scope raw POD storage into Rust domain interpretation.
//!
//! Strictly `#![forbid(unsafe_code)]`, depending only on Rust `core` and Lv.0 `liminal` modules.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use core::marker::PhantomData;
use core::mem::{align_of, offset_of, size_of};

use crate::liminal::axiom::AbstractDomain;
use crate::liminal::constants::LMNK_ABI_COMPAT_VERSION_HEX;

// ===================================================================
// 1. Canonical Constants, Kind Bits & Monotonic Restriction Bits
// ===================================================================

/// Binary magic identifier for [`LiminalSpaceMap`] (`0x504D_534C` = ASCII `"LSMP"`).
pub const LMNK_SPACE_MAP_MAGIC: u32 = 0x504D_534C;

/// Fixed slot capacity of a flattened composite [`LiminalSpaceMap`] (`16`).
pub const MAX_COMPOSITE_SPACES: usize = 16;

/// Maximum serialized byte length of the `public_base_crc32` input prefix (`19 + 16 * 6 = 115`).
pub const SPACE_MAP_PUBLIC_PREFIX_MAX_BYTES: usize = 19 + MAX_COMPOSITE_SPACES * 6;

/// Maximum serialized byte length of the `active_map_crc32` input payload (`28 + 16 * 6 = 124`).
pub const SPACE_MAP_ACTIVE_PAYLOAD_MAX_BYTES: usize = 28 + MAX_COMPOSITE_SPACES * 6;

/// Space kind bit `0`: space emits readings or payloads into its parent scope.
pub const SPACE_KIND_SOURCE: u8 = 1 << 0;
/// Space kind bit `1`: space consumes readings or feedback from its parent scope.
pub const SPACE_KIND_SINK: u8 = 1 << 1;
/// Space kind bit `2`: space acts as a composite container aggregating child spaces.
pub const SPACE_KIND_COMPOSITE: u8 = 1 << 2;
/// Space kind bit `3`: space crosses an external I/O or network boundary.
pub const SPACE_KIND_EXTERNAL_IO: u8 = 1 << 3;
/// Space kind bit `4`: space permits in-place or differential state updates.
pub const SPACE_KIND_MUTABLE: u8 = 1 << 4;
/// Space kind bit `5`: space hosts a neural steering runtime rather than a lightweight site.
pub const SPACE_KIND_NEURAL: u8 = 1 << 5;
/// Bitmask of all defined `SPACE_KIND_*` flags (`0x3F`).
pub const SPACE_KIND_KNOWN_MASK: u8 = SPACE_KIND_SOURCE
    | SPACE_KIND_SINK
    | SPACE_KIND_COMPOSITE
    | SPACE_KIND_EXTERNAL_IO
    | SPACE_KIND_MUTABLE
    | SPACE_KIND_NEURAL;

/// Monotonic restriction bit `0`: space is strictly local and excluded from public packages.
pub const RESTRICT_LOCAL_ONLY: u8 = 1 << 0;
/// Monotonic restriction bit `1`: data tainted with this bit cannot enter external I/O sinks.
pub const RESTRICT_NO_EGRESS: u8 = 1 << 1;
/// Monotonic restriction bit `2`: space content is immutable and rejects incoming mutations.
pub const RESTRICT_IMMUTABLE: u8 = 1 << 2;
/// Monotonic restriction bit `3`: space is host-pinned against Ego pull/reject overrides.
pub const RESTRICT_PINNED: u8 = 1 << 3;
/// Monotonic restriction bit `4`: space and derived artifacts cannot be persisted to disk.
pub const RESTRICT_EPHEMERAL: u8 = 1 << 4;
/// Default restriction pair applied to private local spaces (`LOCAL_ONLY | NO_EGRESS`).
pub const RESTRICT_PRIVATE_DEFAULT: u8 = RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
/// Bitmask of all defined `RESTRICT_*` bits (`0x1F`).
pub const RESTRICT_KNOWN_MASK: u8 = RESTRICT_LOCAL_ONLY
    | RESTRICT_NO_EGRESS
    | RESTRICT_IMMUTABLE
    | RESTRICT_PINNED
    | RESTRICT_EPHEMERAL;
/// Subset of `RESTRICT_*` bits that propagate upward along runtime dataflow taint.
///
/// `RESTRICT_IMMUTABLE` and `RESTRICT_PINNED` intentionally never taint upward so that an
/// immutable source or pinned guard does not freeze or lock its enclosing composite space.
pub const RESTRICT_UPWARD_TAINT_MASK: u8 =
    RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS | RESTRICT_EPHEMERAL;

/// Map header flag bit `0`: at least one `RESTRICT_LOCAL_ONLY` space is attached.
pub const SPACE_MAP_FLAG_HAS_LOCAL_OVERLAY: u8 = 1 << 0;
/// Map header flag bit `1`: runtime launch applied root `RESTRICT_EPHEMERAL` floor.
pub const SPACE_MAP_FLAG_EPHEMERAL_LAUNCH: u8 = 1 << 1;
/// Bitmask of all defined `SPACE_MAP_FLAG_*` bits (`0x03`).
pub const SPACE_MAP_KNOWN_FLAGS: u8 =
    SPACE_MAP_FLAG_HAS_LOCAL_OVERLAY | SPACE_MAP_FLAG_EPHEMERAL_LAUNCH;

// ===================================================================
// 2. Domain-Typed Zero-Cost Wrappers (`AbstractDomain`)
// ===================================================================

/// Domain marker for core 5-layer DAG topology digests (`CORE_TOPOLOGY.topology_crc32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct CoreTopologyDigestDomain;

impl AbstractDomain for CoreTopologyDigestDomain {
    const DOMAIN_ID: &'static str = "liminal.digest.core_topology";
}

/// Domain marker for public composite-skeleton digests (`public_base_crc32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PublicBaseDigestDomain;

impl AbstractDomain for PublicBaseDigestDomain {
    const DOMAIN_ID: &'static str = "liminal.digest.public_base";
}

/// Domain marker for active runtime composite digests (`active_map_crc32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ActiveMapDigestDomain;

impl AbstractDomain for ActiveMapDigestDomain {
    const DOMAIN_ID: &'static str = "liminal.digest.active_map";
}

/// Domain marker for pre-intervention Spine state digests (`spine_state_crc32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SpineStateDigestDomain;

impl AbstractDomain for SpineStateDigestDomain {
    const DOMAIN_ID: &'static str = "liminal.digest.spine_state";
}

/// Domain marker for applied intervention delta digests (`delta_digest_crc32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct DeltaDigestDomain;

impl AbstractDomain for DeltaDigestDomain {
    const DOMAIN_ID: &'static str = "liminal.digest.delta";
}

/// Zero-cost `#[repr(transparent)]` CRC32 digest bound to a concrete [`AbstractDomain`] marker,
/// preventing cross-domain confusion between topology, public-base, active-map, spine-state, and
/// delta checksums at compile time.
///
/// ```compile_fail,E0308
/// use liminika_core::liminal::{
///     ActiveMapDigestDomain, DomainDigest, PublicBaseDigestDomain,
/// };
///
/// fn require_public(_: DomainDigest<PublicBaseDigestDomain>) {}
///
/// let active = DomainDigest::<ActiveMapDigestDomain>::new(0x1234_5678).unwrap();
/// require_public(active);
/// ```
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DomainDigest<D: AbstractDomain> {
    raw: u32,
    _domain: PhantomData<D>,
}

impl<D: AbstractDomain> AbstractDomain for DomainDigest<D> {
    const DOMAIN_ID: &'static str = D::DOMAIN_ID;
}

impl<D: AbstractDomain> DomainDigest<D> {
    /// Constructs a stamped non-zero [`DomainDigest<D>`], returning `None` for the `0` sentinel.
    #[inline(always)]
    #[must_use]
    pub const fn new(raw: u32) -> Option<Self> {
        if raw == 0 {
            None
        } else {
            Some(Self {
                raw,
                _domain: PhantomData,
            })
        }
    }

    /// Normalizes a computed CRC32 into a non-zero [`DomainDigest<D>`] (`0` maps to `1`).
    #[inline(always)]
    #[must_use]
    pub const fn from_computed_crc32(crc: u32) -> Self {
        let normalized = if crc == 0 { 1 } else { crc };
        Self {
            raw: normalized,
            _domain: PhantomData,
        }
    }

    /// Returns the underlying raw `u32` CRC32 value.
    #[inline(always)]
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.raw
    }
}

/// Static pre-inheritance restriction mask declared for a single space node.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct DeclaredRestrict(u8);

impl AbstractDomain for DeclaredRestrict {
    const DOMAIN_ID: &'static str = "liminal.restrict.declared";
}

impl DeclaredRestrict {
    /// Constructs a validated [`DeclaredRestrict`], rejecting any undefined bits.
    ///
    /// # Errors
    /// Returns [`SpaceMapError::UnknownFlags`] if `bits` contains bits outside
    /// [`RESTRICT_KNOWN_MASK`].
    #[inline(always)]
    pub const fn new(bits: u8) -> Result<Self, SpaceMapError> {
        if (bits & !RESTRICT_KNOWN_MASK) != 0 {
            Err(SpaceMapError::UnknownFlags)
        } else {
            Ok(Self(bits))
        }
    }

    /// Returns the raw 5-bit restriction bitmask.
    #[inline(always)]
    #[must_use]
    pub const fn raw(self) -> u8 {
        self.0
    }
}

/// Static effective restriction mask after downward monotonic inheritance (`|=`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct EffectiveRestrict(u8);

impl AbstractDomain for EffectiveRestrict {
    const DOMAIN_ID: &'static str = "liminal.restrict.effective";
}

impl EffectiveRestrict {
    /// Constructs a validated [`EffectiveRestrict`], rejecting any undefined bits.
    ///
    /// # Errors
    /// Returns [`SpaceMapError::UnknownFlags`] if `bits` contains bits outside
    /// [`RESTRICT_KNOWN_MASK`].
    #[inline(always)]
    pub const fn new(bits: u8) -> Result<Self, SpaceMapError> {
        if (bits & !RESTRICT_KNOWN_MASK) != 0 {
            Err(SpaceMapError::UnknownFlags)
        } else {
            Ok(Self(bits))
        }
    }

    /// Monotonically inherits restrictions from `parent` onto `child` via bitwise OR (`|=`),
    /// rejecting any attempt in `explicit_clear_mask` to relax a restriction already held by `parent`.
    ///
    /// # Errors
    /// Returns [`SpaceMapError::RestrictRelaxation`] if `explicit_clear_mask` attempts to clear
    /// any bit set in `parent`.
    #[inline(always)]
    pub const fn inherit_downward(
        parent: Self,
        child: DeclaredRestrict,
        explicit_clear_mask: u8,
    ) -> Result<Self, SpaceMapError> {
        if (explicit_clear_mask & parent.0) != 0 {
            return Err(SpaceMapError::RestrictRelaxation);
        }
        Ok(Self(parent.0 | child.0))
    }

    /// Verifies that a child's effective mask does not relax any restriction held by `parent`.
    ///
    /// # Errors
    /// Returns [`SpaceMapError::RestrictRelaxation`] if `(child.raw() & parent.raw()) != parent.raw()`.
    #[inline(always)]
    pub const fn verify_monotonic_child(parent: Self, child: Self) -> Result<(), SpaceMapError> {
        if (child.0 & parent.0) != parent.0 {
            Err(SpaceMapError::RestrictRelaxation)
        } else {
            Ok(())
        }
    }

    /// Adds a runtime root restriction floor monotonically (`|=`).
    #[inline(always)]
    #[must_use]
    pub const fn with_floor(self, floor: u8) -> Self {
        Self(self.0 | (floor & RESTRICT_KNOWN_MASK))
    }

    /// Returns `true` when all bits in `flag` are active.
    #[inline(always)]
    #[must_use]
    pub const fn contains(self, flag: u8) -> bool {
        (self.0 & flag) == flag
    }

    /// Returns the raw 5-bit effective restriction bitmask.
    #[inline(always)]
    #[must_use]
    pub const fn raw(self) -> u8 {
        self.0
    }
}

/// Runtime dataflow taint restriction mask (`LOCAL_ONLY | NO_EGRESS | EPHEMERAL` only).
///
/// Strictly separated from static [`EffectiveRestrict`] so runtime upward taint never mutates
/// static map descriptors and never propagates `IMMUTABLE` or `PINNED` upward.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TaintRestrict(u8);

impl AbstractDomain for TaintRestrict {
    const DOMAIN_ID: &'static str = "liminal.restrict.taint";
}

impl TaintRestrict {
    /// Constructs an empty zero-taint mask.
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self(0)
    }

    /// Projects only upward-taintable bits (`LOCAL_ONLY | NO_EGRESS | EPHEMERAL`) from a raw mask.
    #[inline(always)]
    #[must_use]
    pub const fn from_raw_masked(bits: u8) -> Self {
        Self(bits & RESTRICT_UPWARD_TAINT_MASK)
    }

    /// Projects upward-taintable bits from a static [`EffectiveRestrict`].
    #[inline(always)]
    #[must_use]
    pub const fn from_effective(effective: EffectiveRestrict) -> Self {
        Self(effective.0 & RESTRICT_UPWARD_TAINT_MASK)
    }

    /// Propagates child taint monotonically into `self` via bitwise OR (`|=`).
    #[inline(always)]
    #[must_use]
    pub const fn propagate_upward(self, child: Self) -> Self {
        Self((self.0 | child.0) & RESTRICT_UPWARD_TAINT_MASK)
    }

    /// Returns `true` when external I/O egress is blocked (`RESTRICT_NO_EGRESS` active).
    #[inline(always)]
    #[must_use]
    pub const fn blocks_external_egress(self) -> bool {
        (self.0 & RESTRICT_NO_EGRESS) != 0
    }

    /// Returns `true` when all bits in `flag` are present in this taint mask.
    #[inline(always)]
    #[must_use]
    pub const fn contains(self, flag: u8) -> bool {
        (self.0 & flag) == flag
    }

    /// Returns the raw masked taint bits.
    #[inline(always)]
    #[must_use]
    pub const fn raw(self) -> u8 {
        self.0
    }
}

// ===================================================================
// 3. Validation Error Taxonomy
// ===================================================================

/// Fail-closed validation error returned when constructing or verifying a [`LiminalSpaceMap`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpaceMapError {
    /// Header magic does not equal [`LMNK_SPACE_MAP_MAGIC`].
    InvalidMagic = 1,
    /// Header ABI version does not match [`LMNK_ABI_COMPAT_VERSION_HEX`].
    InvalidAbiVersion = 2,
    /// `space_count` is `0` or exceeds [`MAX_COMPOSITE_SPACES`].
    InvalidSpaceCount = 3,
    /// `public_count` exceeds `space_count`.
    InvalidPublicCount = 4,
    /// Header or node contains undefined flag or restriction bits.
    UnknownFlags = 5,
    /// Node `initial_weight_q7` exceeds `128`.
    InvalidWeight = 6,
    /// Slot `0` does not have `parent_idx_plus1 == 0` and `depth == 0`, or a non-root slot has `0`.
    InvalidRootOrParent = 7,
    /// Topological ordering violated (`parent_idx_plus1 > self_idx`).
    InvalidParentOrder = 8,
    /// Node `depth` does not equal `parent.depth + 1`.
    InvalidDepth = 9,
    /// Unused slot `space_count..16` contains non-zero bytes.
    NonZeroTrailingSlot = 10,
    /// Public prefix slot `0..public_count` carries `RESTRICT_LOCAL_ONLY`.
    PublicPrefixViolation = 11,
    /// Local suffix slot `public_count..space_count` lacks `RESTRICT_LOCAL_ONLY`.
    LocalSuffixViolation = 12,
    /// Child node relaxes one or more `RESTRICT_*` bits held by its parent.
    RestrictRelaxation = 13,
    /// Node sets both `SPACE_KIND_MUTABLE` and `RESTRICT_IMMUTABLE`.
    MutableImmutableConflict = 14,
    /// `overlay_base_plus1` references an out-of-range, local, or non-`RESTRICT_IMMUTABLE` slot.
    InvalidOverlayTarget = 15,
    /// Precomputed `pinned_space_mask`, `local_space_mask`, or `map_flags` disagrees with nodes.
    MaskMismatch = 16,
    /// Required CRC32 digest field is zero (unstamped).
    UnstampedDigest = 17,
    /// Stored CRC32 digest does not match the recomputed canonical checksum.
    DigestMismatch = 18,
}

// ===================================================================
// 4. Out-of-Scope Raw Physical PODs (`SpaceNodeDesc` 6 B, `LiminalSpaceMap` 128 B)
// ===================================================================

/// Compact 6-byte (`#[repr(C)]`, `align(1)`, zero padding) descriptor for one slot inside a
/// flattened composite [`LiminalSpaceMap`].
///
/// Uses 1-based indices (`parent_idx_plus1`, `overlay_base_plus1`) so that `0` denotes "none"
/// and all-zero memory after `zeroize_in_place` never aliases slot `0`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SpaceNodeDesc {
    /// 1-based parent slot index (`0` = root slot `0`; `1..=16` = parent slot index `+ 1`).
    pub parent_idx_plus1: u8,
    /// Tree depth (`0` for root, `parent.depth + 1` for child slots).
    pub depth: u8,
    /// Bitwise OR of `SPACE_KIND_*` structural capabilities.
    pub kind_flags: u8,
    /// Static downward-inherited `RESTRICT_*` bitmask (5-bit OR-only).
    pub restrict_mask: u8,
    /// 1-based target `.lmnkd` base slot (`0` = none or whole-parent overlay when parent exists;
    /// `1..=public_count` = specific `RESTRICT_IMMUTABLE` public slot `+ 1`).
    pub overlay_base_plus1: u8,
    /// Initial Q0.7 coupling weight (`0..=128`; `128 = 1.0`).
    pub initial_weight_q7: u8,
}

impl SpaceNodeDesc {
    /// Returns an all-zero unused [`SpaceNodeDesc`].
    #[inline(always)]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            parent_idx_plus1: 0,
            depth: 0,
            kind_flags: 0,
            restrict_mask: 0,
            overlay_base_plus1: 0,
            initial_weight_q7: 0,
        }
    }

    /// Constructs a root composite [`SpaceNodeDesc`] (`parent_idx_plus1 = 0`, `depth = 0`).
    #[inline(always)]
    #[must_use]
    pub const fn new_root(kind_flags: u8, restrict_mask: u8, initial_weight_q7: u8) -> Self {
        Self {
            parent_idx_plus1: 0,
            depth: 0,
            kind_flags,
            restrict_mask,
            overlay_base_plus1: 0,
            initial_weight_q7,
        }
    }

    /// Constructs a child [`SpaceNodeDesc`] under `parent_slot` (`0..15`).
    #[inline(always)]
    #[must_use]
    pub const fn new_child(
        parent_slot: u8,
        depth: u8,
        kind_flags: u8,
        restrict_mask: u8,
        overlay_base_plus1: u8,
        initial_weight_q7: u8,
    ) -> Self {
        Self {
            parent_idx_plus1: parent_slot.saturating_add(1),
            depth,
            kind_flags,
            restrict_mask,
            overlay_base_plus1,
            initial_weight_q7,
        }
    }

    /// Constructs a private local child [`SpaceNodeDesc`] automatically enforcing
    /// [`RESTRICT_PRIVATE_DEFAULT`] (`RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS`).
    #[inline(always)]
    #[must_use]
    pub const fn new_private_child(
        parent_slot: u8,
        depth: u8,
        kind_flags: u8,
        extra_restrict_mask: u8,
        overlay_base_plus1: u8,
        initial_weight_q7: u8,
    ) -> Self {
        Self::new_child(
            parent_slot,
            depth,
            kind_flags,
            RESTRICT_PRIVATE_DEFAULT | extra_restrict_mask,
            overlay_base_plus1,
            initial_weight_q7,
        )
    }

    /// Returns `true` when all 6 bytes are zero.
    #[inline(always)]
    #[must_use]
    pub const fn is_all_zero(&self) -> bool {
        (self.parent_idx_plus1
            | self.depth
            | self.kind_flags
            | self.restrict_mask
            | self.overlay_base_plus1
            | self.initial_weight_q7)
            == 0
    }

    /// Returns `true` when this node is an external I/O sink (`EXTERNAL_IO | SINK`).
    #[inline(always)]
    #[must_use]
    pub const fn is_external_sink(&self) -> bool {
        const MASK: u8 = SPACE_KIND_EXTERNAL_IO | SPACE_KIND_SINK;
        (self.kind_flags & MASK) == MASK
    }

    /// Returns the 0-based parent slot index, or `None` for the root slot.
    #[inline(always)]
    #[must_use]
    pub const fn parent_slot(&self) -> Option<usize> {
        if self.parent_idx_plus1 == 0 {
            None
        } else {
            Some((self.parent_idx_plus1 - 1) as usize)
        }
    }

    /// Returns the 0-based immutable overlay base slot, or `None` for no specific base.
    #[inline(always)]
    #[must_use]
    pub const fn overlay_base_slot(&self) -> Option<usize> {
        if self.overlay_base_plus1 == 0 {
            None
        } else {
            Some((self.overlay_base_plus1 - 1) as usize)
        }
    }

    /// Returns `true` when this child acts as a whole-parent overlay (`overlay_base_plus1 == 0`
    /// with a parent slot present).
    #[inline(always)]
    #[must_use]
    pub const fn is_whole_parent_overlay(&self) -> bool {
        self.parent_idx_plus1 != 0 && self.overlay_base_plus1 == 0
    }
}

/// Portable 128-byte (`#[repr(C, align(64))]`, 2 cache lines, zero implicit padding) flattened
/// composite-space topology descriptor acting as the shared stigmergic terrain SSOT.
///
/// Public spaces occupy the contiguous prefix `0..public_count` and local spaces occupy the
/// suffix `public_count..space_count`, guaranteeing `public_base_crc32` invariance across
/// private-space attach/detach and ephemeral launches.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LiminalSpaceMap {
    /// Structure magic identifier ([`LMNK_SPACE_MAP_MAGIC`] = `"LSMP"`, `offset 0..4`).
    pub magic: u32,
    /// `MAJOR.MINOR` ABI compatibility prefix ([`LMNK_ABI_COMPAT_VERSION_HEX`], `offset 4..8`).
    pub abi_version: u32,
    /// Bound `CORE_TOPOLOGY.topology_crc32` fingerprint (`offset 8..12`).
    pub core_topology_crc32: u32,
    /// Optional parent composite map CRC32 for multi-level nesting (`0` when root, `offset 12..16`).
    pub parent_map_crc32: u32,
    /// IEEE 802.3 CRC32 over the public prefix `0..public_count` (`0` = unstamped, `offset 16..20`).
    pub public_base_crc32: u32,
    /// IEEE 802.3 CRC32 over the full active map including local/ephemeral header (`offset 20..24`).
    pub active_map_crc32: u32,
    /// Active space count (`1..=16`, `offset 24`).
    pub space_count: u8,
    /// Contiguous public prefix count (`0..=space_count`, `offset 25`).
    pub public_count: u8,
    /// Runtime root restriction floor OR-ed onto every slot query (`offset 26`).
    pub root_restrict_floor: u8,
    /// Header status flags (`SPACE_MAP_FLAG_*`, `offset 27`).
    pub map_flags: u8,
    /// Precomputed 16-slot bitmask of slots carrying `RESTRICT_PINNED` (`offset 28..30`).
    pub pinned_space_mask: u16,
    /// Precomputed 16-slot bitmask of slots carrying `RESTRICT_LOCAL_ONLY` (`offset 30..32`).
    pub local_space_mask: u16,
    /// Flattened topological node array (`16 x 6 B = 96 B`, `offset 32..128`).
    pub nodes: [SpaceNodeDesc; MAX_COMPOSITE_SPACES],
}

impl Default for LiminalSpaceMap {
    #[inline(always)]
    fn default() -> Self {
        Self::zeroed()
    }
}

impl LiminalSpaceMap {
    /// Returns an all-zero [`LiminalSpaceMap`] that always fails [`Self::validate_structure`].
    #[inline(always)]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            magic: 0,
            abi_version: 0,
            core_topology_crc32: 0,
            parent_map_crc32: 0,
            public_base_crc32: 0,
            active_map_crc32: 0,
            space_count: 0,
            public_count: 0,
            root_restrict_floor: 0,
            map_flags: 0,
            pinned_space_mask: 0,
            local_space_mask: 0,
            nodes: [SpaceNodeDesc::zeroed(); MAX_COMPOSITE_SPACES],
        }
    }

    /// Builds and structurally validates a [`LiminalSpaceMap`] from pre-ordered node descriptors
    /// (public prefix `0..public_count`, local suffix `public_count..len`).
    ///
    /// Digest fields (`public_base_crc32` and `active_map_crc32`) are initialized to `0` and must
    /// be stamped by the Lv.4 CRC helper before runtime verification.
    ///
    /// # Errors
    /// Returns a [`SpaceMapError`] if counts, topological ordering, prefix/suffix partitioning,
    /// monotonic downward restrictions, mutable/immutable exclusivity, or overlay targets fail.
    pub fn from_nodes(
        core_topology_digest: DomainDigest<CoreTopologyDigestDomain>,
        parent_map_crc32: u32,
        input_nodes: &[SpaceNodeDesc],
    ) -> Result<Self, SpaceMapError> {
        let len = input_nodes.len();
        if len == 0 || len > MAX_COMPOSITE_SPACES {
            return Err(SpaceMapError::InvalidSpaceCount);
        }

        let mut nodes = [SpaceNodeDesc::zeroed(); MAX_COMPOSITE_SPACES];
        let mut public_count: u8 = 0;
        let mut seen_local = false;
        let mut pinned_mask: u16 = 0;
        let mut local_mask: u16 = 0;

        let mut i = 0usize;
        while i < len {
            let n = input_nodes[i];
            nodes[i] = n;
            let is_local = (n.restrict_mask & RESTRICT_LOCAL_ONLY) != 0;
            if is_local {
                seen_local = true;
                local_mask |= 1u16 << i;
            } else {
                if seen_local {
                    return Err(SpaceMapError::PublicPrefixViolation);
                }
                public_count += 1;
            }
            if (n.restrict_mask & RESTRICT_PINNED) != 0 {
                pinned_mask |= 1u16 << i;
            }
            i += 1;
        }

        let map_flags = if local_mask != 0 {
            SPACE_MAP_FLAG_HAS_LOCAL_OVERLAY
        } else {
            0
        };

        let map = Self {
            magic: LMNK_SPACE_MAP_MAGIC,
            abi_version: LMNK_ABI_COMPAT_VERSION_HEX,
            core_topology_crc32: core_topology_digest.raw(),
            parent_map_crc32,
            public_base_crc32: 0,
            active_map_crc32: 0,
            space_count: len as u8,
            public_count,
            root_restrict_floor: 0,
            map_flags,
            pinned_space_mask: pinned_mask,
            local_space_mask: local_mask,
            nodes,
        };
        map.validate_structure()?;
        Ok(map)
    }

    /// Validates all structural, topological, prefix/suffix, and monotonic restriction invariants
    /// without checking CRC32 values (`0 alloc`, `const`-compatible logic).
    ///
    /// # Errors
    /// Returns the first failing [`SpaceMapError`] variant in fail-closed order.
    pub const fn validate_structure(&self) -> Result<(), SpaceMapError> {
        if self.magic != LMNK_SPACE_MAP_MAGIC {
            return Err(SpaceMapError::InvalidMagic);
        }
        if self.abi_version != LMNK_ABI_COMPAT_VERSION_HEX {
            return Err(SpaceMapError::InvalidAbiVersion);
        }
        if self.space_count == 0 || (self.space_count as usize) > MAX_COMPOSITE_SPACES {
            return Err(SpaceMapError::InvalidSpaceCount);
        }
        if self.public_count > self.space_count {
            return Err(SpaceMapError::InvalidPublicCount);
        }
        if (self.root_restrict_floor & !RESTRICT_KNOWN_MASK) != 0
            || (self.map_flags & !SPACE_MAP_KNOWN_FLAGS) != 0
        {
            return Err(SpaceMapError::UnknownFlags);
        }

        let count = self.space_count as usize;
        let pub_count = self.public_count as usize;
        let mut expected_pinned: u16 = 0;
        let mut expected_local: u16 = 0;

        let mut i = 0usize;
        while i < count {
            let n = self.nodes[i];
            if (n.kind_flags & !SPACE_KIND_KNOWN_MASK) != 0
                || (n.restrict_mask & !RESTRICT_KNOWN_MASK) != 0
            {
                return Err(SpaceMapError::UnknownFlags);
            }
            if n.initial_weight_q7 > 128 {
                return Err(SpaceMapError::InvalidWeight);
            }
            if (n.kind_flags & SPACE_KIND_MUTABLE) != 0
                && (n.restrict_mask & RESTRICT_IMMUTABLE) != 0
            {
                return Err(SpaceMapError::MutableImmutableConflict);
            }

            if i == 0 {
                if n.parent_idx_plus1 != 0 || n.depth != 0 {
                    return Err(SpaceMapError::InvalidRootOrParent);
                }
            } else {
                if n.parent_idx_plus1 == 0 {
                    return Err(SpaceMapError::InvalidRootOrParent);
                }
                let parent_idx = (n.parent_idx_plus1 - 1) as usize;
                if parent_idx >= i {
                    return Err(SpaceMapError::InvalidParentOrder);
                }
                let parent = self.nodes[parent_idx];
                if n.depth != parent.depth.saturating_add(1) {
                    return Err(SpaceMapError::InvalidDepth);
                }
                if (n.restrict_mask & parent.restrict_mask) != parent.restrict_mask {
                    return Err(SpaceMapError::RestrictRelaxation);
                }
            }

            let is_local = (n.restrict_mask & RESTRICT_LOCAL_ONLY) != 0;
            if i < pub_count {
                if is_local {
                    return Err(SpaceMapError::PublicPrefixViolation);
                }
            } else if !is_local {
                return Err(SpaceMapError::LocalSuffixViolation);
            }

            if n.overlay_base_plus1 != 0 {
                let target_idx = (n.overlay_base_plus1 - 1) as usize;
                if target_idx >= pub_count || target_idx == i {
                    return Err(SpaceMapError::InvalidOverlayTarget);
                }
                if (self.nodes[target_idx].restrict_mask & RESTRICT_IMMUTABLE) == 0 {
                    return Err(SpaceMapError::InvalidOverlayTarget);
                }
            }

            if (n.restrict_mask & RESTRICT_PINNED) != 0 {
                expected_pinned |= 1u16 << i;
            }
            if is_local {
                expected_local |= 1u16 << i;
            }
            i += 1;
        }

        while i < MAX_COMPOSITE_SPACES {
            if !self.nodes[i].is_all_zero() {
                return Err(SpaceMapError::NonZeroTrailingSlot);
            }
            i += 1;
        }

        let expect_local_flag = if expected_local != 0 {
            SPACE_MAP_FLAG_HAS_LOCAL_OVERLAY
        } else {
            0
        };
        let expect_eph_flag = if (self.root_restrict_floor & RESTRICT_EPHEMERAL) != 0 {
            SPACE_MAP_FLAG_EPHEMERAL_LAUNCH
        } else {
            0
        };
        if self.pinned_space_mask != expected_pinned
            || self.local_space_mask != expected_local
            || (self.map_flags & SPACE_MAP_FLAG_HAS_LOCAL_OVERLAY) != expect_local_flag
            || (self.map_flags & SPACE_MAP_FLAG_EPHEMERAL_LAUNCH) != expect_eph_flag
        {
            return Err(SpaceMapError::MaskMismatch);
        }

        Ok(())
    }

    /// Returns a copy configured for non-persistent ephemeral launch by monotonically OR-ing
    /// [`RESTRICT_EPHEMERAL`] onto `root_restrict_floor` without modifying `nodes[..]`.
    ///
    /// Resets `active_map_crc32` to `0` so the Lv.4 CRC helper re-stamps it while keeping
    /// `public_base_crc32` completely invariant.
    #[inline(always)]
    #[must_use]
    pub const fn with_ephemeral_launch(mut self) -> Self {
        self.root_restrict_floor |= RESTRICT_EPHEMERAL;
        self.map_flags |= SPACE_MAP_FLAG_EPHEMERAL_LAUNCH;
        self.active_map_crc32 = 0;
        self
    }

    /// Detaches all `RESTRICT_LOCAL_ONLY` suffix spaces (`public_count..space_count`), yielding a
    /// pure public-skeleton map ready for public package distribution.
    ///
    /// Resets `active_map_crc32` to `0` for re-stamping while leaving `nodes[0..public_count]`
    /// and `public_base_crc32` untouched.
    ///
    /// # Errors
    /// Returns [`SpaceMapError`] if `self` is structurally invalid or has `public_count == 0`.
    pub const fn detach_local_spaces(&self) -> Result<Self, SpaceMapError> {
        if let Err(e) = self.validate_structure() {
            return Err(e);
        }
        if self.public_count == 0 {
            return Err(SpaceMapError::InvalidSpaceCount);
        }
        let mut out = *self;
        let pub_count = self.public_count as usize;
        let mut i = pub_count;
        while i < MAX_COMPOSITE_SPACES {
            out.nodes[i] = SpaceNodeDesc::zeroed();
            i += 1;
        }
        out.space_count = self.public_count;
        out.pinned_space_mask = self.pinned_space_mask & self.public_slot_mask();
        out.local_space_mask = 0;
        out.map_flags &= !SPACE_MAP_FLAG_HAS_LOCAL_OVERLAY;
        out.active_map_crc32 = 0;
        Ok(out)
    }

    /// Returns the bitmask covering all public slots `0..public_count`.
    #[inline(always)]
    #[must_use]
    pub const fn public_slot_mask(&self) -> u16 {
        if self.public_count >= 16 {
            0xFFFF
        } else {
            (1u16 << self.public_count) - 1
        }
    }

    /// Returns the effective 16-slot pinned mask including `root_restrict_floor`.
    #[inline(always)]
    #[must_use]
    pub const fn effective_pinned_mask(&self) -> u16 {
        if (self.root_restrict_floor & RESTRICT_PINNED) != 0 {
            if self.space_count >= 16 {
                0xFFFF
            } else {
                (1u16 << self.space_count) - 1
            }
        } else {
            self.pinned_space_mask
        }
    }

    /// Returns the effective restriction mask for `slot`, combining static node restrictions with
    /// `root_restrict_floor` via bitwise OR (`|=`).
    #[inline(always)]
    #[must_use]
    pub const fn effective_restrict_at(&self, slot: usize) -> Option<EffectiveRestrict> {
        if slot >= (self.space_count as usize) {
            return None;
        }
        Some(EffectiveRestrict(
            (self.nodes[slot].restrict_mask | self.root_restrict_floor) & RESTRICT_KNOWN_MASK,
        ))
    }

    /// Returns `true` when `slot` lies strictly within the public prefix `0..public_count`.
    #[inline(always)]
    #[must_use]
    pub const fn is_slot_public(&self, slot: usize) -> bool {
        slot < (self.public_count as usize)
    }

    /// Returns the domain-typed core topology digest if non-zero.
    #[inline(always)]
    #[must_use]
    pub const fn core_topology_digest(&self) -> Option<DomainDigest<CoreTopologyDigestDomain>> {
        DomainDigest::new(self.core_topology_crc32)
    }

    /// Returns the domain-typed public-base digest if stamped (`!= 0`).
    #[inline(always)]
    #[must_use]
    pub const fn public_base_digest(&self) -> Option<DomainDigest<PublicBaseDigestDomain>> {
        DomainDigest::new(self.public_base_crc32)
    }

    /// Returns the domain-typed active-map digest if stamped (`!= 0`).
    #[inline(always)]
    #[must_use]
    pub const fn active_map_digest(&self) -> Option<DomainDigest<ActiveMapDigestDomain>> {
        DomainDigest::new(self.active_map_crc32)
    }

    /// Writes the canonical Little-Endian bytes covered by `public_base_crc32` into `out` and
    /// returns the byte length written (`19 + 6 * public_count`).
    ///
    /// Strictly covers `[magic, abi_version, core_topology_crc32, parent_map_crc32, public_count,
    /// pinned_space_mask & public_slot_mask, nodes[0..public_count]]`.
    #[must_use]
    pub const fn write_public_base_le_bytes(
        &self,
        out: &mut [u8; SPACE_MAP_PUBLIC_PREFIX_MAX_BYTES],
    ) -> usize {
        let m = self.magic.to_le_bytes();
        let v = self.abi_version.to_le_bytes();
        let t = self.core_topology_crc32.to_le_bytes();
        let p = self.parent_map_crc32.to_le_bytes();
        let pub_pinned = (self.pinned_space_mask & self.public_slot_mask()).to_le_bytes();

        out[0] = m[0];
        out[1] = m[1];
        out[2] = m[2];
        out[3] = m[3];
        out[4] = v[0];
        out[5] = v[1];
        out[6] = v[2];
        out[7] = v[3];
        out[8] = t[0];
        out[9] = t[1];
        out[10] = t[2];
        out[11] = t[3];
        out[12] = p[0];
        out[13] = p[1];
        out[14] = p[2];
        out[15] = p[3];
        out[16] = self.public_count;
        out[17] = pub_pinned[0];
        out[18] = pub_pinned[1];

        let mut pos = 19usize;
        let pub_count = if (self.public_count as usize) <= MAX_COMPOSITE_SPACES {
            self.public_count as usize
        } else {
            MAX_COMPOSITE_SPACES
        };
        let mut i = 0usize;
        while i < pub_count {
            let n = self.nodes[i];
            out[pos] = n.parent_idx_plus1;
            out[pos + 1] = n.depth;
            out[pos + 2] = n.kind_flags;
            out[pos + 3] = n.restrict_mask;
            out[pos + 4] = n.overlay_base_plus1;
            out[pos + 5] = n.initial_weight_q7;
            pos += 6;
            i += 1;
        }
        pos
    }

    /// Writes the canonical Little-Endian bytes covered by `active_map_crc32` into `out` and
    /// returns the byte length written (`28 + 6 * space_count`).
    ///
    /// Covers every header field except `active_map_crc32` itself, followed by `nodes[0..space_count]`.
    #[must_use]
    pub const fn write_active_map_le_bytes(
        &self,
        out: &mut [u8; SPACE_MAP_ACTIVE_PAYLOAD_MAX_BYTES],
    ) -> usize {
        let m = self.magic.to_le_bytes();
        let v = self.abi_version.to_le_bytes();
        let t = self.core_topology_crc32.to_le_bytes();
        let p = self.parent_map_crc32.to_le_bytes();
        let pb = self.public_base_crc32.to_le_bytes();
        let pin = self.pinned_space_mask.to_le_bytes();
        let loc = self.local_space_mask.to_le_bytes();

        out[0] = m[0];
        out[1] = m[1];
        out[2] = m[2];
        out[3] = m[3];
        out[4] = v[0];
        out[5] = v[1];
        out[6] = v[2];
        out[7] = v[3];
        out[8] = t[0];
        out[9] = t[1];
        out[10] = t[2];
        out[11] = t[3];
        out[12] = p[0];
        out[13] = p[1];
        out[14] = p[2];
        out[15] = p[3];
        out[16] = pb[0];
        out[17] = pb[1];
        out[18] = pb[2];
        out[19] = pb[3];
        out[20] = self.space_count;
        out[21] = self.public_count;
        out[22] = self.root_restrict_floor;
        out[23] = self.map_flags;
        out[24] = pin[0];
        out[25] = pin[1];
        out[26] = loc[0];
        out[27] = loc[1];

        let mut pos = 28usize;
        let count = if (self.space_count as usize) <= MAX_COMPOSITE_SPACES {
            self.space_count as usize
        } else {
            MAX_COMPOSITE_SPACES
        };
        let mut i = 0usize;
        while i < count {
            let n = self.nodes[i];
            out[pos] = n.parent_idx_plus1;
            out[pos + 1] = n.depth;
            out[pos + 2] = n.kind_flags;
            out[pos + 3] = n.restrict_mask;
            out[pos + 4] = n.overlay_base_plus1;
            out[pos + 5] = n.initial_weight_q7;
            pos += 6;
            i += 1;
        }
        pos
    }
}

const _: () = {
    assert!(size_of::<SpaceNodeDesc>() == 6);
    assert!(align_of::<SpaceNodeDesc>() == 1);
    assert!(offset_of!(SpaceNodeDesc, parent_idx_plus1) == 0);
    assert!(offset_of!(SpaceNodeDesc, depth) == 1);
    assert!(offset_of!(SpaceNodeDesc, kind_flags) == 2);
    assert!(offset_of!(SpaceNodeDesc, restrict_mask) == 3);
    assert!(offset_of!(SpaceNodeDesc, overlay_base_plus1) == 4);
    assert!(offset_of!(SpaceNodeDesc, initial_weight_q7) == 5);

    assert!(size_of::<LiminalSpaceMap>() == 128);
    assert!(align_of::<LiminalSpaceMap>() == 64);
    assert!(offset_of!(LiminalSpaceMap, magic) == 0);
    assert!(offset_of!(LiminalSpaceMap, abi_version) == 4);
    assert!(offset_of!(LiminalSpaceMap, core_topology_crc32) == 8);
    assert!(offset_of!(LiminalSpaceMap, parent_map_crc32) == 12);
    assert!(offset_of!(LiminalSpaceMap, public_base_crc32) == 16);
    assert!(offset_of!(LiminalSpaceMap, active_map_crc32) == 20);
    assert!(offset_of!(LiminalSpaceMap, space_count) == 24);
    assert!(offset_of!(LiminalSpaceMap, public_count) == 25);
    assert!(offset_of!(LiminalSpaceMap, root_restrict_floor) == 26);
    assert!(offset_of!(LiminalSpaceMap, map_flags) == 27);
    assert!(offset_of!(LiminalSpaceMap, pinned_space_mask) == 28);
    assert!(offset_of!(LiminalSpaceMap, local_space_mask) == 30);
    assert!(offset_of!(LiminalSpaceMap, nodes) == 32);

    assert!(size_of::<DomainDigest<PublicBaseDigestDomain>>() == 4);
    assert!(size_of::<DeclaredRestrict>() == 1);
    assert!(size_of::<EffectiveRestrict>() == 1);
    assert!(size_of::<TaintRestrict>() == 1);
};
