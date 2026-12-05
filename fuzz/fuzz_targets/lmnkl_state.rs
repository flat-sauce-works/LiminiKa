// name: fuzz/fuzz_targets/lmnkl_state.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

#![no_main]

use libfuzzer_sys::fuzz_target;
use liminika_store::{IntegrityPolicy, decode_lmnkl};

fuzz_target!(|data: &[u8]| {
    let expected_crc = if data.len() >= 4 {
        u32::from_le_bytes([data[0], data[1], data[2], data[3]])
    } else {
        0
    };
    let _ = decode_lmnkl(data, expected_crc, &IntegrityPolicy::AllowUnsigned);
    let _ = decode_lmnkl(data, expected_crc, &IntegrityPolicy::RequireContentHash);
});
