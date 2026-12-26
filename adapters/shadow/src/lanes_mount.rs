// name: adapters/shadow/src/lanes_mount.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Undirected in-memory UTF-8 text fragment ingestion (`&[u8]`, `zero_fs`, `0` custom extensions,
//! `0` raw byte retention in public records), 3-lane directional mounting (`Anchor` / `Pull` /
//! `Deny`), automatic derivation of the 4th lane (`Mediate`), bounded recursion (`<= 1`),
//! `Unsatisfiable` circuit breaker, and lossless projection onto `Lv.0` [`Lanes4`].

use liminika_liminal::{Lacuna, Lanes4, Q7_MAX, Q7_UNIT};

use crate::error::ShadowSearchError;
use crate::signal::ObservationSignal;

/// Hard maximum byte length for a single undirected UTF-8 fragment (`4,096 B`).
pub const MAX_FRAGMENT_BYTES: usize = 4_096;

/// Maximum undirected fragments mountable onto each of the three mountable lanes (`8`).
pub const MAX_MOUNT_FRAGMENTS_PER_LANE: usize = 8;

/// Maximum exact 64-bit unit digests retained per undirected fragment (`32`).
pub const FRAGMENT_EXACT_UNIT_CAP: usize = 32;

/// Maximum exact 64-bit unit digests aggregated per lane on a [`LaneMountBoard`] (`64`).
pub const LANE_EXACT_UNIT_CAP: usize = 64;

/// Hard recursion ceiling for automatic lane mediation (`<= 1`).
pub const MAX_MEDIATION_RECURSION: u8 = 1;

const FNV_OFFSET_64: u64 = 0xCBF2_9CE4_8422_2325;
const FNV_PRIME_64: u64 = 0x0000_0100_0000_01B3;

#[inline]
fn fnv1a_64_bytes(seed: u64, bytes: &[u8]) -> u64 {
    let mut h = seed;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME_64);
    }
    h
}

#[inline]
fn fnv1a_64_casefold_ascii(bytes: &[u8]) -> u64 {
    let mut h = FNV_OFFSET_64;
    for &b in bytes {
        let folded = b.to_ascii_lowercase();
        h ^= u64::from(folded);
        h = h.wrapping_mul(FNV_PRIME_64);
    }
    h
}

#[inline(always)]
const fn is_forbidden_bidi_or_bom(ch: char) -> bool {
    matches!(
        ch as u32,
        0x0080..=0x009F
            | 0x061C
            | 0x200E..=0x200F
            | 0x202A..=0x202E
            | 0x2066..=0x2069
            | 0xFEFF
    )
}

#[inline(always)]
const fn is_ascii_del_or_disallowed_ctrl(b: u8) -> bool {
    (b < 0x20 && b != b'\n' && b != b'\r' && b != b'\t') || b == 0x7F
}

#[inline(always)]
fn set_overflow_bit(bits: &mut [u64; 4], digest: u64) {
    let idx = (digest as usize) & 0xFF;
    bits[idx >> 6] |= 1u64 << (idx & 63);
}

#[inline(always)]
const fn popcount_256(bits: [u64; 4]) -> u16 {
    (bits[0].count_ones() + bits[1].count_ones() + bits[2].count_ones() + bits[3].count_ones())
        as u16
}

#[inline(always)]
const fn bits_and(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    [a[0] & b[0], a[1] & b[1], a[2] & b[2], a[3] & b[3]]
}

#[inline(always)]
const fn bits_and_not(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    [a[0] & !b[0], a[1] & !b[1], a[2] & !b[2], a[3] & !b[3]]
}

#[inline(always)]
const fn bits_or(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    [a[0] | b[0], a[1] | b[1], a[2] | b[2], a[3] | b[3]]
}

fn insert_sorted_unique<const N: usize>(
    arr: &mut [u64; N],
    len: &mut u8,
    overflow: &mut [u64; 4],
    val: u64,
) {
    let cur = *len as usize;
    let slice = &arr[..cur];
    match slice.binary_search(&val) {
        Ok(_) => {}
        Err(pos) => {
            if cur < N {
                let mut idx = cur;
                while idx > pos {
                    arr[idx] = arr[idx - 1];
                    idx -= 1;
                }
                arr[pos] = val;
                *len += 1;
            } else {
                set_overflow_bit(overflow, val);
            }
        }
    }
}

/// Directionless, raw-byte-free projection of a validated UTF-8 fragment (`&[u8]`).
///
/// Carries zero inherent `Anchor`, `Pull`, or `Deny` label; its behavioral orientation is
/// determined strictly when mounted into a [`MountLaneKind`] slot on [`LaneMountBoard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UndirectedFragment {
    content_digest64: u64,
    locality_sig: u32,
    byte_len: u16,
    unit_count: u16,
    exact_len: u8,
    exact_units: [u64; FRAGMENT_EXACT_UNIT_CAP],
    overflow_bits: [u64; 4],
}

impl UndirectedFragment {
    /// Validates raw UTF-8 bytes fail-closed and projects them into a directionless fixed-width
    /// digest and unit-set fingerprint without retaining raw bytes.
    ///
    /// Rejects empty/whitespace-only inputs, inputs exceeding [`MAX_FRAGMENT_BYTES`] (`4,096 B`),
    /// invalid UTF-8, NUL bytes, disallowed ASCII/C1 control characters, Unicode BiDi override
    /// controls, and BOM codepoints.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::InvalidFragmentInput`] on any ingress violation.
    pub fn parse_bytes(raw: &[u8]) -> Result<Self, ShadowSearchError> {
        if raw.is_empty() || raw.len() > MAX_FRAGMENT_BYTES {
            return Err(ShadowSearchError::InvalidFragmentInput);
        }
        for &b in raw {
            if b == 0 || is_ascii_del_or_disallowed_ctrl(b) {
                return Err(ShadowSearchError::InvalidFragmentInput);
            }
        }
        let Ok(text) = core::str::from_utf8(raw) else {
            return Err(ShadowSearchError::InvalidFragmentInput);
        };
        for ch in text.chars() {
            if is_forbidden_bidi_or_bom(ch) {
                return Err(ShadowSearchError::InvalidFragmentInput);
            }
        }

        let mut exact_units = [0u64; FRAGMENT_EXACT_UNIT_CAP];
        let mut exact_len = 0u8;
        let mut overflow_bits = [0u64; 4];
        let mut unit_count = 0u16;

        for span in text.split(|c: char| {
            c.is_whitespace() || matches!(c, ',' | ';' | ':' | '.' | '(' | ')' | '[' | ']')
        }) {
            if span.is_empty() {
                continue;
            }
            unit_count = unit_count.saturating_add(1);
            let h = fnv1a_64_casefold_ascii(span.as_bytes());
            insert_sorted_unique(&mut exact_units, &mut exact_len, &mut overflow_bits, h);
        }
        if unit_count == 0 {
            return Err(ShadowSearchError::InvalidFragmentInput);
        }

        let content_digest64 = fnv1a_64_bytes(FNV_OFFSET_64, raw);
        let locality_sig = ((content_digest64 >> 32) ^ (content_digest64 & 0xFFFF_FFFF)) as u32;
        Ok(Self {
            content_digest64,
            locality_sig,
            byte_len: raw.len() as u16,
            unit_count,
            exact_len,
            exact_units,
            overflow_bits,
        })
    }

    /// Returns the deterministic 64-bit FNV-1a digest of the validated UTF-8 bytes.
    #[inline(always)]
    #[must_use]
    pub const fn content_digest64(self) -> u64 {
        self.content_digest64
    }

    /// Returns the folded 32-bit locality signature.
    #[inline(always)]
    #[must_use]
    pub const fn locality_sig(self) -> u32 {
        self.locality_sig
    }

    /// Returns the validated source byte length (`1..=4096`).
    #[inline(always)]
    #[must_use]
    pub const fn byte_len(self) -> u16 {
        self.byte_len
    }

    /// Returns the count of parsed non-whitespace units (`>= 1`).
    #[inline(always)]
    #[must_use]
    pub const fn unit_count(self) -> u16 {
        self.unit_count
    }
}

/// Externally mountable directional lanes (`Anchor` / `Pull` / `Deny`).
///
/// The fourth lane ([`EffectiveLaneKind::Mediate`]) is intentionally absent from this enum so it
/// can never be injected externally and is always derived automatically.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MountLaneKind {
    /// Immutable baseline anchor lane (slot `0`).
    Anchor = 0,
    /// Directional pull/intent lane (slot `1`).
    Pull = 1,
    /// Highest-priority hard pruning constraint lane (slot `2`; never softened).
    Deny = 2,
}

/// Complete 4-lane coordinate mapping 1:1 onto `Lv.0` [`Lanes4`] slots `0..=3`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EffectiveLaneKind {
    /// Mounted baseline anchor lane (slot `0`).
    Anchor = 0,
    /// Mounted directional pull lane (slot `1`).
    Pull = 1,
    /// Mounted hard deny constraint lane (slot `2`).
    Deny = 2,
    /// Automatically derived friction mediation lane (slot `3`).
    Mediate = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LaneFeatureSet {
    fragment_count: u8,
    exact_len: u8,
    exact_units: [u64; LANE_EXACT_UNIT_CAP],
    overflow_bits: [u64; 4],
    combined_digest64: u64,
}

impl LaneFeatureSet {
    const EMPTY: Self = Self {
        fragment_count: 0,
        exact_len: 0,
        exact_units: [0u64; LANE_EXACT_UNIT_CAP],
        overflow_bits: [0u64; 4],
        combined_digest64: FNV_OFFSET_64,
    };

    fn is_mounted(&self) -> bool {
        self.fragment_count > 0
    }

    fn total_feature_mass(&self) -> u16 {
        u16::from(self.exact_len) + popcount_256(self.overflow_bits)
    }

    fn contains_exact(&self, h: u64) -> bool {
        self.exact_units[..(self.exact_len as usize)]
            .binary_search(&h)
            .is_ok()
    }

    fn mount(&mut self, frag: UndirectedFragment) -> Result<(), ShadowSearchError> {
        if usize::from(self.fragment_count) >= MAX_MOUNT_FRAGMENTS_PER_LANE {
            return Err(ShadowSearchError::NodeBudgetExhausted);
        }
        self.fragment_count += 1;
        self.combined_digest64 =
            fnv1a_64_bytes(self.combined_digest64, &frag.content_digest64.to_le_bytes());
        for &h in frag.exact_units.iter().take(frag.exact_len as usize) {
            insert_sorted_unique(
                &mut self.exact_units,
                &mut self.exact_len,
                &mut self.overflow_bits,
                h,
            );
        }
        self.overflow_bits = bits_or(self.overflow_bits, frag.overflow_bits);
        Ok(())
    }

    fn difference(&self, sub: &Self) -> Self {
        let mut out = Self::EMPTY;
        out.fragment_count = self.fragment_count;
        for &h in self.exact_units.iter().take(self.exact_len as usize) {
            if !sub.contains_exact(h) {
                insert_sorted_unique(
                    &mut out.exact_units,
                    &mut out.exact_len,
                    &mut out.overflow_bits,
                    h,
                );
            }
        }
        out.overflow_bits = bits_or(
            out.overflow_bits,
            bits_and_not(self.overflow_bits, sub.overflow_bits),
        );
        out
    }

    fn intersection(&self, other: &Self) -> Self {
        let mut out = Self::EMPTY;
        for &h in self.exact_units.iter().take(self.exact_len as usize) {
            if other.contains_exact(h) {
                insert_sorted_unique(
                    &mut out.exact_units,
                    &mut out.exact_len,
                    &mut out.overflow_bits,
                    h,
                );
            }
        }
        out.overflow_bits = bits_or(
            out.overflow_bits,
            bits_and(self.overflow_bits, other.overflow_bits),
        );
        out
    }

    fn union(&self, other: &Self) -> Self {
        let mut out = *self;
        for &h in other.exact_units.iter().take(other.exact_len as usize) {
            insert_sorted_unique(
                &mut out.exact_units,
                &mut out.exact_len,
                &mut out.overflow_bits,
                h,
            );
        }
        out.overflow_bits = bits_or(out.overflow_bits, other.overflow_bits);
        out
    }
}

/// Deterministic output of automatic 4th-lane (`Mediate`) derivation projected onto `Lv.0`
/// [`Lanes4`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MediationVerdict {
    /// Lossless `Lv.0` width-4 lane state `[Anchor, Pull, Deny, Mediate]`.
    pub lanes4: Lanes4,
    /// Active 4-bit lane mask (`bit 0=Anchor, 1=Pull, 2=Deny, 3=Mediate`).
    pub active_mask: u8,
    /// Derived `Lacuna` state of slot 3 (`Mediate`).
    pub mediate_lacuna: Lacuna,
    /// Pure-integer Q0.7 friction ratio (`0..=127`) measuring misalignment against admissible
    /// `Anchor \ Deny`.
    pub friction_q7: u8,
    /// Feature units in `Pull ∩ Deny` pruned by hard constraints.
    pub denied_overlap_units: u16,
    /// Feature units in `(Pull \ Deny) \ (Anchor \ Deny)` drifting outside admissible anchor.
    pub outside_anchor_units: u16,
    /// Feature units remaining in admissible `Pull \ Deny`.
    pub surviving_pull_units: u16,
    /// Mediation recursion step at which this verdict was produced (`0` or `1`).
    pub recursion_depth: u8,
    /// Deterministic folded 32-bit locality signature across mounted lanes.
    pub locality_sig: u32,
}

impl MediationVerdict {
    /// Projects this 3+1 lane mediation verdict into a public [`ObservationSignal`] suitable for
    /// [`crate::PublicShadowTree`] admission and `0x0403` replay.
    #[inline]
    #[must_use]
    pub const fn to_observation_signal(self, confidence_q7: u8) -> ObservationSignal {
        let conf = if confidence_q7 > Q7_UNIT {
            Q7_UNIT
        } else {
            confidence_q7
        };
        let observed = self.active_mask != 0 && !matches!(self.mediate_lacuna, Lacuna::Unobserved);
        ObservationSignal {
            locality_sig: self.locality_sig,
            pressure_q15: 0,
            conflict_q7: self.friction_q7,
            deficit_q7: 0,
            confidence_q7: conf,
            observed,
            policy_tag: 0,
            restrict_mask: 0,
            external_fault: matches!(self.mediate_lacuna, Lacuna::Undefined),
            external_score: crate::signal::ExternalScoreSlot::NEUTRAL,
        }
    }
}

/// Three-lane mounting board (`Anchor`, `Pull`, `Deny`) with automatic 4th-lane (`Mediate`)
/// derivation (`0` raw text, `0` OS I/O, `Send + Sync`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaneMountBoard {
    anchor: LaneFeatureSet,
    pull: LaneFeatureSet,
    deny: LaneFeatureSet,
}

impl LaneMountBoard {
    /// Creates an empty mounting board with zero fragments across all three lanes.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            anchor: LaneFeatureSet::EMPTY,
            pull: LaneFeatureSet::EMPTY,
            deny: LaneFeatureSet::EMPTY,
        }
    }

    /// Mounts a validated directionless [`UndirectedFragment`] onto `lane` (`Anchor`, `Pull`, or
    /// `Deny`).
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::NodeBudgetExhausted`] when `lane` already holds
    /// [`MAX_MOUNT_FRAGMENTS_PER_LANE`] (`8`) fragments.
    pub fn mount(
        &mut self,
        lane: MountLaneKind,
        fragment: UndirectedFragment,
    ) -> Result<(), ShadowSearchError> {
        match lane {
            MountLaneKind::Anchor => self.anchor.mount(fragment),
            MountLaneKind::Pull => self.pull.mount(fragment),
            MountLaneKind::Deny => self.deny.mount(fragment),
        }
    }

    /// Returns the number of fragments currently mounted on `lane` (`0..=8`).
    #[inline(always)]
    #[must_use]
    pub const fn mounted_count(&self, lane: MountLaneKind) -> u8 {
        match lane {
            MountLaneKind::Anchor => self.anchor.fragment_count,
            MountLaneKind::Pull => self.pull.fragment_count,
            MountLaneKind::Deny => self.deny.fragment_count,
        }
    }

    /// Automatically derives the 4th lane (`Mediate`) from the colorless intersection/difference
    /// of mounted `Anchor`, `Pull`, and `Deny` sets, projecting all 4 slots into `Lv.0`
    /// [`Lanes4`].
    ///
    /// - Enforces hard recursion cap (`recursion_depth <= 1`).
    /// - Enforces fail-closed [`ShadowSearchError::MediationUnsatisfiable`] when `Deny` leaves
    ///   zero admissible `Pull` or zero admissible `Anchor` features.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::MediationRecursionExceeded`] when `recursion_depth > 1`, or
    /// [`ShadowSearchError::MediationUnsatisfiable`] on hard contradiction.
    pub fn derive_mediation(
        &self,
        recursion_depth: u8,
    ) -> Result<MediationVerdict, ShadowSearchError> {
        if recursion_depth > MAX_MEDIATION_RECURSION {
            return Err(ShadowSearchError::MediationRecursionExceeded);
        }

        let admissible_anchor = self.anchor.difference(&self.deny);
        let anchor_denied_overlap = self.anchor.intersection(&self.deny);
        let surviving_pull = self.pull.difference(&self.deny);
        let pull_denied_overlap = self.pull.intersection(&self.deny);

        if self.anchor.is_mounted() && admissible_anchor.total_feature_mass() == 0 {
            return Err(ShadowSearchError::MediationUnsatisfiable);
        }
        if self.pull.is_mounted() && surviving_pull.total_feature_mass() == 0 {
            return Err(ShadowSearchError::MediationUnsatisfiable);
        }

        let pull_outside_anchor = if self.anchor.is_mounted() {
            surviving_pull.difference(&admissible_anchor)
        } else {
            LaneFeatureSet::EMPTY
        };
        let mediate_friction_set = pull_denied_overlap.union(&pull_outside_anchor);

        let denied_overlap_units = pull_denied_overlap.total_feature_mass();
        let outside_anchor_units = pull_outside_anchor.total_feature_mass();
        let surviving_pull_units = surviving_pull.total_feature_mass();
        let mediate_mass = mediate_friction_set.total_feature_mass();

        let friction_q7 = if self.pull.is_mounted() {
            let pull_total = self.pull.total_feature_mass();
            if pull_total == 0 {
                0
            } else {
                let scaled = (u32::from(mediate_mass) * u32::from(Q7_MAX)) / u32::from(pull_total);
                let clamped = if scaled > u32::from(Q7_MAX) {
                    u32::from(Q7_MAX)
                } else {
                    scaled
                };
                // Any non-zero misalignment reports friction >= 1 so Exterior is never rounded to 0.
                if mediate_mass > 0 && clamped == 0 {
                    1
                } else {
                    clamped as u8
                }
            }
        } else {
            0
        };

        let anchor_lacuna = if !self.anchor.is_mounted() {
            Lacuna::Unobserved
        } else if anchor_denied_overlap.total_feature_mass() > 0 {
            Lacuna::Exterior
        } else {
            Lacuna::Interior
        };

        let pull_lacuna = if !self.pull.is_mounted() {
            Lacuna::Unobserved
        } else if mediate_mass > 0 {
            Lacuna::Exterior
        } else {
            Lacuna::Interior
        };

        let deny_lacuna = if !self.deny.is_mounted() {
            Lacuna::Unobserved
        } else if anchor_denied_overlap.total_feature_mass() > 0 || denied_overlap_units > 0 {
            Lacuna::Exterior
        } else {
            Lacuna::Interior
        };

        let mediate_lacuna = if !self.pull.is_mounted() {
            Lacuna::Unobserved
        } else if mediate_mass > 0 {
            Lacuna::Exterior
        } else if self.anchor.is_mounted() || self.deny.is_mounted() {
            Lacuna::Interior
        } else {
            Lacuna::Unobserved
        };

        let mut active_mask = 0u8;
        if self.anchor.is_mounted() {
            active_mask |= 1u8 << (EffectiveLaneKind::Anchor as u8);
        }
        if self.pull.is_mounted() {
            active_mask |= 1u8 << (EffectiveLaneKind::Pull as u8);
        }
        if self.deny.is_mounted() {
            active_mask |= 1u8 << (EffectiveLaneKind::Deny as u8);
        }
        if mediate_lacuna != Lacuna::Unobserved {
            active_mask |= 1u8 << (EffectiveLaneKind::Mediate as u8);
        }

        let lanes4 = match Lanes4::try_from_lanes(
            [anchor_lacuna, pull_lacuna, deny_lacuna, mediate_lacuna],
            active_mask,
        ) {
            Ok(l) => l,
            Err(_) => return Err(ShadowSearchError::InvalidSignal),
        };

        let mut sig_h = FNV_OFFSET_64;
        sig_h = fnv1a_64_bytes(sig_h, &self.anchor.combined_digest64.to_le_bytes());
        sig_h = fnv1a_64_bytes(sig_h, &self.pull.combined_digest64.to_le_bytes());
        sig_h = fnv1a_64_bytes(sig_h, &self.deny.combined_digest64.to_le_bytes());
        sig_h = fnv1a_64_bytes(sig_h, &[lanes4.raw(), recursion_depth]);
        let locality_sig = ((sig_h >> 32) ^ (sig_h & 0xFFFF_FFFF)) as u32;

        Ok(MediationVerdict {
            lanes4,
            active_mask,
            mediate_lacuna,
            friction_q7,
            denied_overlap_units,
            outside_anchor_units,
            surviving_pull_units,
            recursion_depth,
            locality_sig,
        })
    }

    /// Performs at most one bounded mediation refinement pass (`recursion_depth = 1`), trimming
    /// denied overlap out of `Pull` without ever softening `Deny`.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::MediationUnsatisfiable`] if trimming leaves zero surviving
    /// `Pull` or admissible `Anchor` features.
    pub fn refine_once(&self) -> Result<MediationVerdict, ShadowSearchError> {
        let mut refined = *self;
        refined.pull = self.pull.difference(&self.deny);
        refined.derive_mediation(MAX_MEDIATION_RECURSION)
    }
}

impl Default for LaneMountBoard {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<UndirectedFragment>();
    assert_send_sync::<LaneMountBoard>();
    assert_send_sync::<MediationVerdict>();
};
