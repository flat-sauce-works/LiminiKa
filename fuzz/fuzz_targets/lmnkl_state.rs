// name: fuzz/fuzz_targets/lmnkl_state.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

#![no_main]

use libfuzzer_sys::fuzz_target;
use liminika_host::{IntegrityPolicy, decode_lmnkl};

fuzz_target!(|data: &[u8]| {
    let _ = decode_lmnkl(data, IntegrityPolicy::AllowUnsigned);
    let _ = decode_lmnkl(data, IntegrityPolicy::RequireContentHash);
});
