// name: adapters/shadow/src/lineage.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fixed-width `Pathless` route lineage (`u32`-packable, 32/64-bit invariant) and sealed optional
//! initial constraint handle (`0` raw text, `0` untrusted construction).
//!
//! 1. External callers cannot forge [`SealedConstraintHandle`] via struct literal (`E0451`):
//!
//! ```compile_fail,E0451
//! use liminika_shadow::SealedConstraintHandle;
//!
//! let _forged = SealedConstraintHandle {
//!     handle_id: 1,
//!     scope_digest: 0,
//!     policy_tag: 0,
//! };
//! ```

use liminika_liminal::{
    BoundaryPath, Lacuna, MAX_PATH_DEPTH, POLICY_TAG_KNOWN_MASK, POLICY_TAG_LOCAL_ONLY,
    POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, PathBound, Pathless, SHADOW_MAX_BRANCHES,
};

use crate::error::ShadowSearchError;

/// Maximum branching fan-out per node in the autonomous shadow search tree (`4`).
pub const SHADOW_TREE_MAX_WIDTH: u8 = SHADOW_MAX_BRANCHES as u8;

/// Maximum expansion depth in the autonomous shadow search tree (`4`).
pub const SHADOW_TREE_MAX_DEPTH: u8 = MAX_PATH_DEPTH as u8;

/// Maximum bounded node capacity in one search tree (`1 + 4 + 16 + 64 = 85`).
pub const SHADOW_TREE_MAX_NODES: usize = 85;

const FNV_OFFSET_32: u32 = 0x811C_9DC5;
const FNV_PRIME_32: u32 = 0x0100_0193;

/// Deterministic fixed-width 16-bit provenance fold (`0` `usize` width dependence).
#[inline]
#[must_use]
pub(crate) const fn fold_origin_digest16(
    prev: u16,
    slot_index: u8,
    context_digest: u32,
    locality_sig: u32,
) -> u16 {
    let mut h = FNV_OFFSET_32 ^ (prev as u32);
    h = h.wrapping_mul(FNV_PRIME_32) ^ (slot_index as u32);
    h = h.wrapping_mul(FNV_PRIME_32) ^ context_digest;
    h = h.wrapping_mul(FNV_PRIME_32) ^ locality_sig;
    ((h >> 16) ^ (h & 0xFFFF)) as u16
}

/// Compact fixed-width route lineage tracking parent slot history (`depth <= 4`), per-depth
/// external context injection markers, optional initial constraint activation, and a 16-bit
/// folded provenance digest.
///
/// Packs losslessly into a single `u32` `Pathless` `branch_tag` for `Lv.0` `ShadowBranch` and
/// `0x0403` replay records with identical bit layout on 32-bit WASM and 64-bit native targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct RouteLineage {
    depth: u8,
    slots: [u8; 4],
    context_injected_mask: u8,
    constraint_active: bool,
    origin_digest16: u16,
}

impl RouteLineage {
    /// Constructs the depth-0 root lineage from an initial locality signature and optional
    /// sealed constraint handle.
    #[inline]
    #[must_use]
    pub const fn root(locality_sig: u32, constraint: Option<SealedConstraintHandle>) -> Self {
        let (constraint_active, seed_digest) = match constraint {
            Some(handle) => (true, handle.scope_digest),
            None => (false, 0),
        };
        let origin_digest16 = fold_origin_digest16(0, 0, seed_digest, locality_sig);
        Self {
            depth: 0,
            slots: [0; 4],
            context_injected_mask: 0,
            constraint_active,
            origin_digest16,
        }
    }

    /// Extends this lineage by one child slot (`0..=3`), optionally marking external context
    /// injection at the new depth and folding its `Pathless` digest.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::DepthLimitReached`] when `depth >= 4` or
    /// [`ShadowSearchError::InvalidParentNode`] when `slot_index >= 4`.
    #[inline]
    pub const fn extend(
        mut self,
        slot_index: u8,
        context_digest: Option<u32>,
        locality_sig: u32,
    ) -> Result<Self, ShadowSearchError> {
        if slot_index >= SHADOW_TREE_MAX_WIDTH {
            return Err(ShadowSearchError::InvalidParentNode);
        }
        if self.depth >= SHADOW_TREE_MAX_DEPTH {
            return Err(ShadowSearchError::DepthLimitReached);
        }
        let idx = self.depth as usize;
        self.slots[idx] = slot_index;
        let injected_digest = match context_digest {
            Some(d) => {
                self.context_injected_mask |= 1u8 << self.depth;
                d
            }
            None => 0,
        };
        self.depth += 1;
        self.origin_digest16 = fold_origin_digest16(
            self.origin_digest16,
            slot_index,
            injected_digest,
            locality_sig,
        );
        Ok(self)
    }

    /// Returns the active tree depth (`0..=4`).
    #[inline(always)]
    #[must_use]
    pub const fn depth(self) -> u8 {
        self.depth
    }

    /// Returns the fixed 4-slot history array (trailing slots beyond `depth` are strictly `0`).
    #[inline(always)]
    #[must_use]
    pub const fn slots(self) -> [u8; 4] {
        self.slots
    }

    /// Returns the 4-bit mask indicating at which expansion depths external context was injected.
    #[inline(always)]
    #[must_use]
    pub const fn context_injected_mask(self) -> u8 {
        self.context_injected_mask
    }

    /// Returns `true` when an optional [`SealedConstraintHandle`] was active at root creation.
    #[inline(always)]
    #[must_use]
    pub const fn is_constraint_active(self) -> bool {
        self.constraint_active
    }

    /// Returns the folded 16-bit provenance digest (`0` `usize` width dependence).
    #[inline(always)]
    #[must_use]
    pub const fn origin_digest16(self) -> u16 {
        self.origin_digest16
    }

    /// Packs this lineage deterministically into a `u32` wire `branch_tag`:
    /// - bits `0..=7`: four 2-bit slot indices (`slots[0..4]`)
    /// - bits `8..=10`: `depth` (`0..=4`)
    /// - bits `11..=14`: `context_injected_mask` (`0..=0x0F`)
    /// - bit `15`: `constraint_active` (`0` or `1`)
    /// - bits `16..=31`: `origin_digest16`
    #[inline(always)]
    #[must_use]
    pub const fn pack_branch_tag(self) -> u32 {
        let slot_bits = ((self.slots[0] & 0x03) as u32)
            | (((self.slots[1] & 0x03) as u32) << 2)
            | (((self.slots[2] & 0x03) as u32) << 4)
            | (((self.slots[3] & 0x03) as u32) << 6);
        let depth_bits = ((self.depth & 0x07) as u32) << 8;
        let ctx_bits = ((self.context_injected_mask & 0x0F) as u32) << 11;
        let constraint_bit = (self.constraint_active as u32) << 15;
        let digest_bits = (self.origin_digest16 as u32) << 16;
        slot_bits | depth_bits | ctx_bits | constraint_bit | digest_bits
    }

    /// Unpacks a `u32` `branch_tag`, failing closed (`None`) if `depth > 4` or any inactive
    /// trailing slot or context bit above `depth` is non-zero.
    #[inline]
    #[must_use]
    pub const fn unpack_branch_tag(tag: u32) -> Option<Self> {
        let depth = ((tag >> 8) & 0x07) as u8;
        if depth > SHADOW_TREE_MAX_DEPTH {
            return None;
        }
        let slots = [
            (tag & 0x03) as u8,
            ((tag >> 2) & 0x03) as u8,
            ((tag >> 4) & 0x03) as u8,
            ((tag >> 6) & 0x03) as u8,
        ];
        let context_injected_mask = ((tag >> 11) & 0x0F) as u8;
        let mut i = depth as usize;
        while i < 4 {
            if slots[i] != 0 || ((context_injected_mask >> i) & 1) != 0 {
                return None;
            }
            i += 1;
        }
        let constraint_active = ((tag >> 15) & 1) != 0;
        let origin_digest16 = (tag >> 16) as u16;
        Some(Self {
            depth,
            slots,
            context_injected_mask,
            constraint_active,
            origin_digest16,
        })
    }

    /// Projects this lineage into an `Lv.0` [`BoundaryPath`] and irreversibly strips it via
    /// [`PathBound::strip_path`] to yield a [`Pathless`] wire `branch_tag`.
    #[inline]
    #[must_use]
    pub fn into_pathless_tag(self, lacuna: Lacuna, scope_bits: u16) -> Pathless<u32> {
        let mut path = BoundaryPath::root();
        let mut i = 0usize;
        while i < (self.depth as usize) {
            let seg =
                u16::from(self.slots[i]) | (u16::from((self.context_injected_mask >> i) & 1) << 8);
            if let Some(next) = path.push(seg, lacuna, scope_bits) {
                path = next;
            }
            i += 1;
        }
        PathBound::new(path, self.pack_branch_tag()).strip_path()
    }
}

/// Opaque, sealed optional initial constraint handle carrying strictly fixed-width provenance
/// identifiers (`0` raw text, `0` domain-specific semantics).
///
/// Constructible exclusively through [`Self::try_mint_internal`], which rejects `handle_id == 0`,
/// unknown policy tag bits, and `POLICY_TAG_UNTRUSTED_IN` fail-closed. Passing `None` to tree
/// constructors bypasses initial constraints cleanly with zero overhead.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SealedConstraintHandle {
    handle_id: u64,
    scope_digest: u32,
    policy_tag: u8,
}

impl SealedConstraintHandle {
    /// Zeroed inert handle used strictly for deterministic `EA-04` `Option` payload scrubbing on
    /// [`crate::ConfinedShadowTree::drop`].
    #[inline(always)]
    #[must_use]
    pub(crate) const fn zeroed_for_scrub() -> Self {
        Self {
            handle_id: 0,
            scope_digest: 0,
            policy_tag: 0,
        }
    }

    /// Mints an opaque initial constraint handle strictly from a trusted internal origin.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::UntrustedConstraintSource`] if `handle_id == 0`,
    /// `source_policy_tag` sets unknown upper bits, or `source_policy_tag` carries
    /// `POLICY_TAG_UNTRUSTED_IN`.
    #[inline]
    pub const fn try_mint_internal(
        handle_id: u64,
        scope_digest: u32,
        source_policy_tag: u8,
    ) -> Result<Self, ShadowSearchError> {
        if handle_id == 0
            || (source_policy_tag & !POLICY_TAG_KNOWN_MASK) != 0
            || (source_policy_tag & POLICY_TAG_UNTRUSTED_IN) != 0
        {
            return Err(ShadowSearchError::UntrustedConstraintSource);
        }
        Ok(Self {
            handle_id,
            scope_digest,
            policy_tag: source_policy_tag,
        })
    }

    /// Returns the opaque non-zero handle identifier.
    #[inline(always)]
    #[must_use]
    pub const fn handle_id(self) -> u64 {
        self.handle_id
    }

    /// Returns the opaque 32-bit scope provenance digest.
    #[inline(always)]
    #[must_use]
    pub const fn scope_digest(self) -> u32 {
        self.scope_digest
    }

    /// Returns the validated policy tag bitmask carried by this handle.
    #[inline(always)]
    #[must_use]
    pub const fn policy_tag(self) -> u8 {
        self.policy_tag
    }

    /// Returns `true` when this handle carries `POLICY_TAG_SECRET` or `POLICY_TAG_LOCAL_ONLY`
    /// and is therefore restricted to [`crate::ConfinedShadowTree`].
    #[inline(always)]
    #[must_use]
    pub const fn is_confined(self) -> bool {
        (self.policy_tag & (POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY)) != 0
    }
}
