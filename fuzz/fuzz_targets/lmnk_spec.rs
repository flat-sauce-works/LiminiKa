// name: fuzz/fuzz_targets/lmnk_spec.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

#![no_main]

use libfuzzer_sys::fuzz_target;
use liminika_host::TopologyAtlas;
use liminika_spec::parse_and_validate_lmnk;
use liminika_store::{compile_spec_to_blueprint, default_host_bounds, default_host_resonance};

fuzz_target!(|data: &[u8]| {
    if let Ok(text) = core::str::from_utf8(data)
        && let Ok(doc) = parse_and_validate_lmnk(text)
    {
        let detached = doc.detach_local();
        let rendered = detached.render_canonical();
        let _ = parse_and_validate_lmnk(&rendered);

        if let Ok(bp) = compile_spec_to_blueprint(
            &doc,
            "fuzz.lmnk",
            default_host_bounds(),
            default_host_resonance(),
        ) {
            let _ = TopologyAtlas::from_blueprint(&bp);
        }
        if let Ok(detached_bp) = compile_spec_to_blueprint(
            &detached,
            "fuzz.lmnk",
            default_host_bounds(),
            default_host_resonance(),
        ) {
            let _ = TopologyAtlas::from_blueprint(&detached_bp);
        }
    }
});
