// name: src/liminal/src/partition.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! [`EpistemicRegime`] classification and branchless 16-byte 4-state [`LacunaPartition8`]
//! ($S \cap O \setminus \bot$, $S \setminus O \setminus \bot$, $O \setminus S \setminus \bot$,
//! $\overline{S \cup O} \setminus \bot$, $\bot$) aligned with [`BitCut8`] and [`Lacuna`].

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use core::mem::{align_of, size_of};

use crate::axiom::Lacuna;
use crate::bitcut::BitCut8;
use crate::invariants::{
    GRANULE_COUNT, GRANULE_INDEX_MASK, GRANULE_P_SHIFT, INV_GRANULE_COUNT_Q7,
    LACUNA_PARTITION_FLAG_HAS_UNDEFINED_BOTTOM, LACUNA_PARTITION_FLAG_SANDBOX_ELIGIBLE,
    LACUNA_PARTITION_FLAG_SELF_ALIGNED, LACUNA_PARTITION_FLAG_UNOBSERVED_APERTURE_ZERO,
    MIN_UNBRIDGED_EXTERIOR_GRANULES, POD_SIZE_LACUNA_PARTITION8, Q7_FAULT_BIT, Q7_MAX, Q7_SHIFT,
    Q7_UNIT, REGIME_CODE_INTERNAL_CONFLICT, REGIME_CODE_KNOWN_COHERENT, REGIME_CODE_LIMINAL,
    SENSITIVITY_SHIFT, SPREAD_MASK_1, SPREAD_MASK_2, SPREAD_MASK_4, SPREAD_SHIFT_2, SPREAD_SHIFT_4,
    TWO_BIT_MASK,
};
use crate::select::{branchless_max_u8, branchless_select_u8};

/// Epistemic regime classification separating internal conflict from unobserved exterior regions.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpistemicRegime {
    /// Observation falls within settled support with coherent dominant alignment ($H^0$).
    KnownCoherent = REGIME_CODE_KNOWN_COHERENT,
    /// Observation falls within settled support with competing opposing modes ($H^1 \neq 0$).
    InternalConflict = REGIME_CODE_INTERNAL_CONFLICT,
    /// Observation lies outside settled support (boundary between settled state and unobserved).
    Liminal = REGIME_CODE_LIMINAL,
}

impl EpistemicRegime {
    /// Decodes a compact `u8` regime code into [`EpistemicRegime`].
    #[inline(always)]
    #[must_use]
    pub const fn from_code(code: u8) -> Self {
        match code {
            REGIME_CODE_INTERNAL_CONFLICT => Self::InternalConflict,
            REGIME_CODE_LIMINAL => Self::Liminal,
            _ => Self::KnownCoherent,
        }
    }
}

/// Spreads the 8 bits of `m` into even bit positions of a `u16` without loops or branches.
#[inline(always)]
#[must_use]
const fn spread_bits_u8_to_u16(m: u8) -> u16 {
    let mut x = m as u16;
    x = (x | (x << SPREAD_SHIFT_4)) & SPREAD_MASK_4;
    x = (x | (x << SPREAD_SHIFT_2)) & SPREAD_MASK_2;
    x = (x | (x << 1)) & SPREAD_MASK_1;
    x
}

/// Packs disjoint 8-bit region masks into 8x 2-bit [`Lacuna`] codes.
#[inline(always)]
#[must_use]
const fn pack_lacuna_codes_u16(self_ref_mask: u8, exterior_mask: u8, undefined_mask: u8) -> u16 {
    let lo_bits = self_ref_mask | undefined_mask;
    let hi_bits = exterior_mask | undefined_mask;
    spread_bits_u8_to_u16(lo_bits) | (spread_bits_u8_to_u16(hi_bits) << 1)
}

/// Branchless 16-byte (`#[repr(C, align(16))]`, zero implicit padding) 8-granule boundary partition
/// encoding the 5 mutually disjoint regions (`self_ref`, `interior`, `exterior`, `unobserved`,
/// `undefined`) together with their packed 2-bit [`Lacuna`] truth table.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LacunaPartition8 {
    /// 8-granule active self-support bitmask $S$.
    pub self_mask: u8,
    /// 8-granule noise-filtered external bitmask $O$ (`self_ref_mask | exterior_mask`).
    pub observed_mask: u8,
    /// $S \cap O \setminus \bot$: observed self-reference bridge granules (`SelfRef`).
    pub self_ref_mask: u8,
    /// $S \setminus O \setminus \bot$: protected self-specific interior granules (`Unobserved`).
    pub interior_mask: u8,
    /// Validated $O \setminus S \setminus \bot$: exterior observations (`Exterior`).
    pub exterior_mask: u8,
    /// $\overline{S \cup O} \setminus \bot$: blindspot and rejected isolated single-granule noise.
    pub unobserved_mask: u8,
    /// $\bot$: fault granules (`Undefined`).
    pub undefined_mask: u8,
    /// Number of $S \cap O \setminus \bot$ bridge granules (`popcnt(self_ref_mask)`).
    pub bridge_count: u8,
    /// Branchless $4p(1-p)$ boundary sensitivity in Q0.7 (`0..=127`, `0 fdiv`).
    pub boundary_sensitivity_q7: u8,
    /// Peak excess concentration in Q0.7 (`0..=127`) across validated exterior granules.
    pub exterior_concentration_q7: u8,
    /// Mean excess Q0.7 density across validated exterior granules.
    pub exterior_density_q7: u8,
    /// Bitmask of `LACUNA_PARTITION_FLAG_*` summary flags.
    pub partition_flags: u8,
    /// Packed 2-bit [`Lacuna`] codes across all 8 granules (lane `g` at bits `2g..=2g+1`).
    pub packed_lacuna_u16: u16,
    /// Dominant [`Lacuna`] discriminant by priority `Undefined > Exterior > SelfRef > Unobserved`.
    pub dominant_lacuna: u8,
    /// Explicit zero-initialized reserved byte for 16-byte alignment.
    pub reserved: u8,
}

const _: () = {
    assert!(size_of::<LacunaPartition8>() == POD_SIZE_LACUNA_PARTITION8);
    assert!(align_of::<LacunaPartition8>() == POD_SIZE_LACUNA_PARTITION8);
};

impl LacunaPartition8 {
    /// Returns an all-zero unobserved partition.
    #[inline(always)]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            self_mask: 0,
            observed_mask: 0,
            self_ref_mask: 0,
            interior_mask: 0,
            exterior_mask: 0,
            unobserved_mask: 0,
            undefined_mask: 0,
            bridge_count: 0,
            boundary_sensitivity_q7: 0,
            exterior_concentration_q7: 0,
            exterior_density_q7: 0,
            partition_flags: 0,
            packed_lacuna_u16: 0,
            dominant_lacuna: 0,
            reserved: 0,
        }
    }

    /// Returns `true` when zero-aperture non-observation holds.
    #[inline(always)]
    #[must_use]
    pub const fn is_unobserved_aperture_zero(&self) -> bool {
        (self.partition_flags & LACUNA_PARTITION_FLAG_UNOBSERVED_APERTURE_ZERO) != 0
    }

    /// Returns `true` when shared bridge support exists with zero exterior gap and zero faults.
    #[inline(always)]
    #[must_use]
    pub const fn is_self_aligned(&self) -> bool {
        (self.partition_flags & LACUNA_PARTITION_FLAG_SELF_ALIGNED) != 0
    }

    /// Returns `true` when validated exterior granules are present.
    #[inline(always)]
    #[must_use]
    pub const fn has_exterior_gap(&self) -> bool {
        self.exterior_mask != 0
    }

    /// Returns `true` when self-exclusive interior granules are present.
    #[inline(always)]
    #[must_use]
    pub const fn has_interior_excess(&self) -> bool {
        self.interior_mask != 0
    }

    /// Returns `true` when any granule encountered a fault ($\bot$).
    #[inline(always)]
    #[must_use]
    pub const fn has_undefined_bottom(&self) -> bool {
        self.undefined_mask != 0
    }

    /// Returns `true` when exterior granules require isolated sandbox staging.
    #[inline(always)]
    #[must_use]
    pub const fn is_sandbox_eligible(&self) -> bool {
        (self.partition_flags & LACUNA_PARTITION_FLAG_SANDBOX_ELIGIBLE) != 0
    }

    /// Decodes the [`Lacuna`] state for granule lane `g` (`0..8`) from `packed_lacuna_u16`.
    #[inline(always)]
    #[must_use]
    pub const fn lane_lacuna(&self, g: usize) -> Lacuna {
        let shift = (g & GRANULE_INDEX_MASK) << 1;
        Lacuna::from_code(((self.packed_lacuna_u16 >> shift) as u8) & TWO_BIT_MASK)
    }

    /// Decodes `dominant_lacuna` into [`Lacuna`].
    #[inline(always)]
    #[must_use]
    pub const fn dominant(&self) -> Lacuna {
        Lacuna::from_code(self.dominant_lacuna)
    }

    /// Returns the raw 4-quadrant atomic [`BitCut8`] refinement of `(self_mask, observed_mask)`
    /// restricted to the fault-free universe `!undefined_mask`.
    #[inline(always)]
    #[must_use]
    pub const fn quadrant_cuts(&self) -> (BitCut8, BitCut8) {
        BitCut8::split(!self.undefined_mask, self.self_mask).refine(self.observed_mask)
    }
}

/// Evaluates the branchless [`LacunaPartition8`] truth table with explicit `fault_mask` (`0 alloc`,
/// `0 fdiv`, `0` data-dependent branches).
///
/// Unbridged `O \ S` (`bridge_count == 0`) requires at least [`MIN_UNBRIDGED_EXTERIOR_GRANULES`]
/// active exterior granules and `exterior_concentration_q7 >= concentration_floor_q7`; otherwise
/// isolated single-granule noise drops into `unobserved_mask`.
#[inline]
#[must_use]
pub const fn evaluate_lacuna_partition_with_faults_branchless(
    self_mask: u8,
    other_granule_density_q7: &[u8; GRANULE_COUNT],
    granule_noise_tolerance_q7: &[u8; GRANULE_COUNT],
    concentration_floor_q7: u8,
    fault_mask: u8,
) -> LacunaPartition8 {
    let mut undefined_mask = 0u8;
    let mut raw_other_mask = 0u8;
    let mut g = 0usize;
    while g < GRANULE_COUNT {
        let bit = 1u8 << g;
        let q7_fault =
            ((other_granule_density_q7[g] | granule_noise_tolerance_q7[g]) & Q7_FAULT_BIT) != 0;
        let is_fault = (((fault_mask >> g) & 1) != 0) | q7_fault;
        let above = (!is_fault) & (other_granule_density_q7[g] > granule_noise_tolerance_q7[g]);
        undefined_mask |= branchless_select_u8(is_fault, bit, 0);
        raw_other_mask |= branchless_select_u8(above, bit, 0);
        g += 1;
    }

    let defined_universe = !undefined_mask;
    let self_cut = BitCut8::split(defined_universe, self_mask);
    let raw_other_cut = BitCut8::split(defined_universe, raw_other_mask);
    let self_ref_mask = self_cut.intersect(raw_other_cut);
    let interior_mask = self_cut.excess_over(raw_other_cut);
    let raw_ext_mask = raw_other_cut.excess_over(self_cut);
    let bridge_count = self_ref_mask.count_ones() as u8;
    let ext_cnt = raw_ext_mask.count_ones() as u8;

    let mut peak_excess = 0u8;
    let mut sum_excess = 0u16;
    let mut g2 = 0usize;
    while g2 < GRANULE_COUNT {
        let in_ext = ((raw_ext_mask >> g2) & 1) != 0;
        let ex = other_granule_density_q7[g2].saturating_sub(granule_noise_tolerance_q7[g2]);
        let eff_ex = branchless_select_u8(in_ext, ex, 0);
        peak_excess = branchless_max_u8(eff_ex, peak_excess);
        sum_excess = sum_excess.wrapping_add(eff_ex as u16);
        g2 += 1;
    }

    let max_idx = GRANULE_COUNT as u8;
    let ext_idx = if ext_cnt > max_idx { max_idx } else { ext_cnt } as usize;
    let mean_raw = (sum_excess * INV_GRANULE_COUNT_Q7[ext_idx]) >> Q7_SHIFT;
    let mean_ext_excess = if mean_raw > (Q7_MAX as u16) {
        Q7_MAX
    } else {
        mean_raw as u8
    };

    let peak_q7 = if peak_excess > Q7_MAX {
        Q7_MAX
    } else {
        peak_excess
    };
    let exterior_concentration_q7 = branchless_select_u8(
        (bridge_count >= 1) | (ext_cnt >= MIN_UNBRIDGED_EXTERIOR_GRANULES),
        peak_q7,
        0,
    );

    let ext_valid = (raw_ext_mask != 0)
        & ((bridge_count >= 1) | (exterior_concentration_q7 >= concentration_floor_q7));
    let exterior_mask = branchless_select_u8(ext_valid, raw_ext_mask, 0);
    let exterior_density_q7 = branchless_select_u8(ext_valid, mean_ext_excess, 0);
    let observed_mask = self_ref_mask | exterior_mask;

    let observed_cut = BitCut8::split(defined_universe, observed_mask);
    let unobserved_mask = self_cut.blindspot_mask(observed_cut);

    let q7_unit_u32 = Q7_UNIT as u32;
    let active_other_cnt = observed_mask.count_ones();
    let p_raw = active_other_cnt << GRANULE_P_SHIFT;
    let p_q7 = if p_raw > q7_unit_u32 {
        q7_unit_u32
    } else {
        p_raw
    };
    let sens_raw = (p_q7.saturating_mul(q7_unit_u32.saturating_sub(p_q7))) >> SENSITIVITY_SHIFT;
    let boundary_sensitivity_q7 = if sens_raw > (Q7_MAX as u32) {
        Q7_MAX
    } else {
        sens_raw as u8
    };

    let sandbox_eligible = exterior_mask != 0;
    let unobserved_aperture_zero =
        (self_ref_mask == 0) & (exterior_mask == 0) & (undefined_mask == 0);
    let has_undefined = undefined_mask != 0;
    let self_aligned = (self_ref_mask != 0) & (exterior_mask == 0) & (undefined_mask == 0);

    let partition_flags =
        branchless_select_u8(sandbox_eligible, LACUNA_PARTITION_FLAG_SANDBOX_ELIGIBLE, 0)
            | branchless_select_u8(
                unobserved_aperture_zero,
                LACUNA_PARTITION_FLAG_UNOBSERVED_APERTURE_ZERO,
                0,
            )
            | branchless_select_u8(has_undefined, LACUNA_PARTITION_FLAG_HAS_UNDEFINED_BOTTOM, 0)
            | branchless_select_u8(self_aligned, LACUNA_PARTITION_FLAG_SELF_ALIGNED, 0);

    let packed_lacuna_u16 = pack_lacuna_codes_u16(self_ref_mask, exterior_mask, undefined_mask);

    let mut dominant_lacuna = Lacuna::Unobserved.code();
    dominant_lacuna =
        branchless_select_u8(self_ref_mask != 0, Lacuna::SelfRef.code(), dominant_lacuna);
    dominant_lacuna =
        branchless_select_u8(exterior_mask != 0, Lacuna::Exterior.code(), dominant_lacuna);
    dominant_lacuna =
        branchless_select_u8(has_undefined, Lacuna::Undefined.code(), dominant_lacuna);

    LacunaPartition8 {
        self_mask,
        observed_mask,
        self_ref_mask,
        interior_mask,
        exterior_mask,
        unobserved_mask,
        undefined_mask,
        bridge_count,
        boundary_sensitivity_q7,
        exterior_concentration_q7,
        exterior_density_q7,
        partition_flags,
        packed_lacuna_u16,
        dominant_lacuna,
        reserved: 0,
    }
}

/// Evaluates [`LacunaPartition8`] with `fault_mask = 0`, automatically classifying any Q0.7
/// `bit 7 != 0` input entry into `undefined_mask`.
#[inline]
#[must_use]
pub const fn evaluate_lacuna_partition_branchless(
    self_mask: u8,
    other_granule_density_q7: &[u8; GRANULE_COUNT],
    granule_noise_tolerance_q7: &[u8; GRANULE_COUNT],
    concentration_floor_q7: u8,
) -> LacunaPartition8 {
    evaluate_lacuna_partition_with_faults_branchless(
        self_mask,
        other_granule_density_q7,
        granule_noise_tolerance_q7,
        concentration_floor_q7,
        0,
    )
}

#[cfg(test)]
mod tests {
    use core::mem::offset_of;

    use super::*;

    #[test]
    fn partition_layout_and_disjoint_cover_invariants() {
        assert_eq!(offset_of!(LacunaPartition8, self_mask), 0);
        assert_eq!(offset_of!(LacunaPartition8, packed_lacuna_u16), 12);
        assert_eq!(offset_of!(LacunaPartition8, dominant_lacuna), 14);
        assert_eq!(offset_of!(LacunaPartition8, reserved), 15);

        let noise_tol = [10u8; GRANULE_COUNT];
        let mut single_noise = [0u8; GRANULE_COUNT];
        single_noise[5] = 28;
        let lp_noise = evaluate_lacuna_partition_branchless(0x03, &single_noise, &noise_tol, 1);
        assert_eq!(lp_noise.exterior_mask, 0);
        assert_eq!(lp_noise.interior_mask, 0x03);
        assert!(lp_noise.is_unobserved_aperture_zero());

        let bridged = [80, 72, 0, 0, 92, 88, 0, 0];
        let lp_ext = evaluate_lacuna_partition_branchless(0x07, &bridged, &noise_tol, 1);
        assert_eq!(lp_ext.self_ref_mask, 0x03);
        assert_eq!(lp_ext.interior_mask, 0x04);
        assert_eq!(lp_ext.exterior_mask, 0x30);
        assert_eq!(lp_ext.bridge_count, 2);
        assert!(lp_ext.is_sandbox_eligible());
        assert_eq!(lp_ext.dominant(), Lacuna::Exterior);
        assert_eq!(lp_ext.lane_lacuna(0), Lacuna::SelfRef);
        assert_eq!(lp_ext.lane_lacuna(2), Lacuna::Unobserved);
        assert_eq!(lp_ext.lane_lacuna(4), Lacuna::Exterior);
        assert_eq!(
            lp_ext.self_ref_mask
                | lp_ext.interior_mask
                | lp_ext.exterior_mask
                | lp_ext.unobserved_mask
                | lp_ext.undefined_mask,
            0xFF
        );
    }
}
