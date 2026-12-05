// name: fuzz/fuzz_targets/lmnkp_package.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

#![no_main]

use libfuzzer_sys::fuzz_target;
use liminika_host::{IntegrityPolicy, validate_archive_relative_path, verify_lmnkp};

fuzz_target!(|data: &[u8]| {
    let _ = verify_lmnkp(data.to_vec(), &IntegrityPolicy::AllowUnsigned);
    let _ = verify_lmnkp(data.to_vec(), &IntegrityPolicy::RequireContentHash);
    if let Ok(path) = core::str::from_utf8(data) {
        let _ = validate_archive_relative_path(path);
    }
});
