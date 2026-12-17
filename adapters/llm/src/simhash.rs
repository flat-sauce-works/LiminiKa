// name: adapters/llm/src/simhash.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Re-exports of deterministic 4x8-bit Rademacher and orthogonal SimHash encoders from
//! `liminika-projection` (`0` external deps, `0` `unsafe`).

pub use liminika_projection::simhash::{
    DEFAULT_SIMHASH_SEED, FULL_SIMHASH_BAND_MASK, RademacherSimHash, SIMHASH_BAND_COUNT,
    SIMHASH_BITS, SigMatchPolicy, SimHashEncoder, SimHashMode, SimHashProjection,
    build_orthogonal_simhash_axes, pack_axes_to_rademacher_signs,
};
