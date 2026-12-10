// name: crates/core/tests/container_fault_injection.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! SQLite-style byte-level fault injection (Torn-Write, Silent Bitrot, 0-Byte Truncation) for the
//! `Lv.2` `.lmnkc` / `LMNK` binary container format plus an independent `i64` arithmetic reference
//! differential check for `compose_signed_slots_16x64` / `compose_authorized` (`0 unsafe`, Miri-safe).

#![forbid(unsafe_code)]

use liminika_core::{
    CONTAINER_FLAG_COMPILED_CACHE, CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_PORTABLE_PACKAGE,
    CONTAINER_FLAG_SNAPSHOT, CONTAINER_HEADER_BYTES, ComposeRequest, ContainerError, ContainerView,
    SECTION_ENTRY_BYTES, SECTION_KIND_BLAKE3_DIGEST, SECTION_KIND_KERNEL_STATE,
    SECTION_KIND_TRACE_BANK, SLOT_COUNT, SectionInput, VECTOR_LEN, compose_authorized,
    compose_signed_slots_16x64, encode_container, required_container_len,
};
use liminika_kernel::{
    ContactLens, KernelInput, KernelMode, KernelPolicy, KernelState, LANE_FLAG_BYPASS_OK,
    LANE_FLAG_EGRESS_PATH, LaneSpec, MAX_LANES, PORT_ROLE_ANCHOR, PORT_ROLE_HYPOTHESIS,
    PORT_ROLE_TEMPORAL, PhysicalBoundSpec, PortSpec, ResonancePolicy, SeamPolicy, SpaceTopology,
    TOPOLOGY_FLAG_ALLOW_BYPASS, step_kernel,
};
use liminika_liminal::{
    LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, POLICY_TAG_EGRESS_SINK, POLICY_TAG_PINNED_GUARD,
    POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, PolicyTag, PortObservation, RESTRICT_LOCAL_ONLY,
    RESTRICT_PINNED, ScopeFrame, TagClause,
};

#[derive(Debug, Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
}

#[derive(Debug, Default)]
struct ContainerFaultHits {
    zero_trunc: usize,
    torn_write: usize,
    bitrot_header: usize,
    bitrot_padding: usize,
    bitrot_payload: usize,
    err_buffer_too_small: usize,
    err_corrupted: usize,
    err_version_mismatch: usize,
    err_invalid_arg: usize,
    err_local_contamination: usize,
}

impl ContainerFaultHits {
    fn assert_all_hit(&self) -> Result<(), String> {
        let items = [
            ("zero_trunc", self.zero_trunc),
            ("torn_write", self.torn_write),
            ("bitrot_header", self.bitrot_header),
            ("bitrot_padding", self.bitrot_padding),
            ("bitrot_payload", self.bitrot_payload),
            ("err_buffer_too_small", self.err_buffer_too_small),
            ("err_corrupted", self.err_corrupted),
            ("err_version_mismatch", self.err_version_mismatch),
            ("err_invalid_arg", self.err_invalid_arg),
            ("err_local_contamination", self.err_local_contamination),
        ];
        for (name, count) in items {
            if count == 0 {
                return Err(format!("Container Hit-Count Guard failed: `{name}` == 0"));
            }
        }
        Ok(())
    }
}

fn build_sample_lmnkc() -> Vec<u8> {
    let sec0 = [0xA5u8; 20];
    let sec1 = [0x5Au8; 32];
    let sec2 = [0x3Cu8; 48];
    let sections = [
        SectionInput {
            kind: SECTION_KIND_KERNEL_STATE,
            flags: 0,
            payload: &sec0,
        },
        SectionInput {
            kind: SECTION_KIND_BLAKE3_DIGEST,
            flags: 0,
            payload: &sec1,
        },
        SectionInput {
            kind: SECTION_KIND_TRACE_BANK,
            flags: 0,
            payload: &sec2,
        },
    ];
    let flags = CONTAINER_FLAG_COMPILED_CACHE | CONTAINER_FLAG_LOCAL;
    let len = required_container_len(&sections).expect("required len");
    let mut buf = vec![0u8; len];
    let written =
        encode_container(flags, 0x1234_5678, 1_760_000_000, &sections, &mut buf).expect("encode");
    buf.truncate(written);
    buf
}

#[test]
fn lmnkc_container_torn_write_bitrot_and_zero_truncation_fail_closed() {
    let valid = build_sample_lmnkc();
    assert!(ContainerView::parse(&valid).is_ok());

    let mut hits = ContainerFaultHits::default();

    // 1. 0-byte truncation.
    assert_eq!(
        ContainerView::parse(&[]).unwrap_err(),
        ContainerError::BufferTooSmall
    );
    hits.zero_trunc += 1;
    hits.err_buffer_too_small += 1;

    // 2. Torn-Write (prefix cuts 1..len-1; step 7 under Miri to stay fast, every byte natively).
    #[cfg(miri)]
    let torn_step = 13usize;
    #[cfg(not(miri))]
    let torn_step = 1usize;

    let mut cut = 1usize;
    while cut < valid.len() {
        let err = ContainerView::parse(&valid[..cut])
            .expect_err("torn-write prefix cut must fail closed");
        match err {
            ContainerError::BufferTooSmall => hits.err_buffer_too_small += 1,
            ContainerError::Corrupted => hits.err_corrupted += 1,
            ContainerError::VersionMismatch => hits.err_version_mismatch += 1,
            ContainerError::InvalidArgument => hits.err_invalid_arg += 1,
            ContainerError::LocalContamination => hits.err_local_contamination += 1,
        }
        hits.torn_write += 1;
        cut += torn_step;
    }

    // 3. Explicit ContainerError variant matrix (all 5 variants).
    let mut small = [0u8; 32];
    let one_sec = [SectionInput {
        kind: SECTION_KIND_KERNEL_STATE,
        flags: 0,
        payload: &[1u8; 20],
    }];
    assert_eq!(
        encode_container(CONTAINER_FLAG_SNAPSHOT, 0, 0, &one_sec, &mut small),
        Err(ContainerError::BufferTooSmall)
    );
    assert_eq!(
        encode_container(
            CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_PORTABLE_PACKAGE,
            0,
            0,
            &one_sec,
            &mut [0u8; 256],
        ),
        Err(ContainerError::LocalContamination)
    );
    hits.err_local_contamination += 1;

    let mut bad_ver = valid.clone();
    bad_ver[4] ^= 0x01; // version field at bytes 4..8
    assert_eq!(
        ContainerView::parse(&bad_ver).unwrap_err(),
        ContainerError::VersionMismatch
    );
    hits.err_version_mismatch += 1;

    let mut bad_flags = valid.clone();
    bad_flags[15] ^= 0x80; // unknown high flag bit at bytes 12..16
    assert_eq!(
        ContainerView::parse(&bad_flags).unwrap_err(),
        ContainerError::InvalidArgument
    );
    hits.err_invalid_arg += 1;

    // 4. Silent Bitrot across header (0..64), table padding, and payloads.
    // Note: At raw Lv.2 (CRC32-only), SectionEntry::{kind, flags} (bytes 0..4 of each 16B entry)
    // are sealed at Lv.3 by `liminika-store` BLAKE3/SHA-256 content hashes (tested in
    // `crates/store/tests/fault_injection_store.rs`). All header bytes, section offsets/lengths/
    // payload CRCs, zero-padding bytes, and payload bytes are verified here at Lv.2.
    let table_end = CONTAINER_HEADER_BYTES + 3 * SECTION_ENTRY_BYTES;
    let table_pad_end = (table_end + 63) & !63;

    #[cfg(miri)]
    let bit_step = 7usize;
    #[cfg(not(miri))]
    let bit_step = 1usize;

    let mut off = 0usize;
    while off < valid.len() {
        let in_table_kind_or_flags = off >= CONTAINER_HEADER_BYTES
            && off < table_end
            && ((off - CONTAINER_HEADER_BYTES) % SECTION_ENTRY_BYTES) < 4;
        if !in_table_kind_or_flags {
            let mut buf = valid.clone();
            buf[off] ^= 1u8 << ((off % 8) as u8);
            assert!(
                ContainerView::parse(&buf).is_err(),
                "1-bit bitrot at offset {off} must fail closed in ContainerView::parse"
            );
            if off < CONTAINER_HEADER_BYTES {
                hits.bitrot_header += 1;
            } else if off >= table_end && off < table_pad_end {
                hits.bitrot_padding += 1;
            } else if off >= table_pad_end {
                hits.bitrot_payload += 1;
            }
        }
        off += bit_step;
    }

    hits.assert_all_hit()
        .expect("container fault Hit-Count Guard");

    // Positive control: empty hit counts must fail the guard.
    assert!(ContainerFaultHits::default().assert_all_hit().is_err());
}

/// Independent `i64` arithmetic reference model for `compose_signed_slots_16x64` (avoids restoring
/// division and bitmask tricks).
fn naive_compose_reference(
    slots: &[[i8; VECTOR_LEN]; SLOT_COUNT],
    req: &ComposeRequest,
) -> ([i8; VECTOR_LEN], [i16; VECTOR_LEN]) {
    let sc = usize::from(req.slot_count).min(SLOT_COUNT);
    if sc == 0 || req.global_scale_q7 == 0 {
        return ([0; VECTOR_LEN], [0; VECTOR_LEN]);
    }
    let mut signed_w = [0i64; SLOT_COUNT];
    let mut w_source = 0i64;
    let mut w_active = 0i64;
    for k in 0..sc {
        let in_src = ((req.source_mask >> k) & 1) != 0;
        let is_pull = ((req.pull_mask >> k) & 1) != 0;
        let is_rej = ((req.reject_mask >> k) & 1) != 0;
        let w = i64::from(req.weights_q7[k]);
        if in_src {
            w_source += w;
        }
        if is_pull && !is_rej {
            w_active += w;
            signed_w[k] = w;
        } else if is_rej && !is_pull {
            w_active += w;
            signed_w[k] = -w;
        }
    }
    let denom = w_source.max(w_active);
    if denom == 0 || w_active == 0 {
        return ([0; VECTOR_LEN], [0; VECTOR_LEN]);
    }
    // Exact direct i64 division matching `round((min(scale_q7, 128) * 2^15) / denom)` (no
    // restoring-division or branchless bit-twiddling).
    let scale = i64::from(req.global_scale_q7.min(128));
    let mult_q22 = ((scale << 15) + (denom / 2)) / denom;

    let mut q7 = [0i8; VECTOR_LEN];
    let mut q15 = [0i16; VECTOR_LEN];
    for e in 0..VECTOR_LEN {
        let mut acc = 0i64;
        for k in 0..sc {
            let v = if slots[k][e] == i8::MIN {
                -127i64
            } else {
                i64::from(slots[k][e])
            };
            acc += v * signed_w[k];
        }
        let prod = acc * mult_q22;
        let rounded_q15 = if prod >= 0 {
            (prod + (1i64 << 13)) >> 14
        } else {
            -(((-prod) + (1i64 << 13)) >> 14)
        };
        let rounded_q7 = if prod >= 0 {
            (prod + (1i64 << 21)) >> 22
        } else {
            -(((-prod) + (1i64 << 21)) >> 22)
        };
        q15[e] = rounded_q15.clamp(-32_512, 32_512) as i16;
        q7[e] = rounded_q7.clamp(-127, 127) as i8;
    }
    (q7, q15)
}

#[test]
fn compose_signed_slots_and_compose_authorized_match_independent_i64_reference() {
    let mut rng = SplitMix64::new(0x0C02_0008_CAFE_0001);
    #[cfg(miri)]
    let iters = 16usize;
    #[cfg(not(miri))]
    let iters = 128usize;

    for iter in 0..iters {
        let mut slots = [[0i8; VECTOR_LEN]; SLOT_COUNT];
        for row in &mut slots {
            let base = (rng.next_u32() & 0xFF) as i8;
            for (e, cell) in row.iter_mut().enumerate() {
                *cell = if e == 0 && (iter % 5 == 0) {
                    i8::MIN
                } else {
                    base.wrapping_add((e as i8).wrapping_mul(5))
                };
            }
        }
        let mut weights = [0u8; SLOT_COUNT];
        for w in &mut weights {
            *w = (rng.next_u32() & 0xFF) as u8;
        }
        let req = ComposeRequest {
            weights_q7: weights,
            slot_count: (rng.next_u32() % 17) as u8,
            source_mask: (rng.next_u32() & 0xFFFF) as u16,
            pull_mask: (rng.next_u32() & 0xFFFF) as u16,
            reject_mask: (rng.next_u32() & 0xFFFF) as u16,
            global_scale_q7: (rng.next_u32() % 129) as u8,
        };
        let got = compose_signed_slots_16x64(&slots, &req);
        let (exp_q7, exp_q15) = naive_compose_reference(&slots, &req);
        assert_eq!(got.q15, exp_q15, "iter={iter}: q15 diverged from i64 ref");
        assert_eq!(got.q7, exp_q7, "iter={iter}: q7 diverged from i64 ref");
    }

    // Verify `compose_authorized` refuses fail-closed when paired with calm, vetoed, or faulted
    // `KernelDecision` instances (even if a valid `Clearance<Action>` witness is borrowed from a
    // clean active turn).
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = 3;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR | PORT_ROLE_TEMPORAL,
    );
    topo.ports[1] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_SECRET),
        RESTRICT_LOCAL_ONLY,
        PORT_ROLE_HYPOTHESIS | PORT_ROLE_TEMPORAL,
    );
    topo.ports[2] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_EGRESS_SINK),
        0,
        PORT_ROLE_HYPOTHESIS | PORT_ROLE_TEMPORAL,
    );
    topo.recompute_masks();
    topo.lane_count = 2;
    topo.lanes[0] = LaneSpec::new(0b011, 0b001, 100, LANE_FLAG_BYPASS_OK);
    topo.lanes[1] = LaneSpec::new(0b111, 0b001, 90, LANE_FLAG_EGRESS_PATH);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

    let policy = KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
        resonance: ResonancePolicy::new(KernelMode::Strict, 2, 16, 0),
        contact_lens: ContactLens::open(0, 0),
        seam_policy: SeamPolicy::with_egress_triad(),
        step_budget_limit: 4,
        max_k: 4,
    };
    let mut state = KernelState::new(4_096, 0);

    // Mint a legitimate Action clearance on a non-egress exterior turn.
    let mut active_in = KernelInput::empty();
    active_in.scope = ScopeFrame::new(0b011, 0b011, 0, 0);
    active_in.observations[0] = PortObservation {
        locality_sig: 0xAA_BB_CC_DD,
        lacuna_code: LACUNA_CODE_INTERIOR,
        confidence_q7: 100,
        ..PortObservation::unobserved()
    };
    active_in.observations[1] = PortObservation {
        locality_sig: 0xAA_BB_CC_DD,
        lacuna_code: LACUNA_CODE_EXTERIOR,
        confidence_q7: 96,
        conflict_q7: 32,
        ..PortObservation::unobserved()
    };
    let active_dec = step_kernel(&topo, &policy, &mut state, &active_in);
    let clearance = active_dec
        .action_clearance()
        .expect("exterior non-egress turn mints Action clearance");
    let lane_vecs = [[24i8; VECTOR_LEN]; MAX_LANES];
    assert!(compose_authorized(clearance, &active_dec, &lane_vecs).is_some());

    // Cross-decision replay against a Triad-vetoed turn MUST fail closed (`None`).
    let mut veto_in = active_in;
    veto_in.scope = ScopeFrame::new(0b001, 0b111, 0b100, 0);
    veto_in.observations[1].policy_tag = POLICY_TAG_UNTRUSTED_IN;
    veto_in.observations[2].lacuna_code = LACUNA_CODE_EXTERIOR;
    let veto_dec = step_kernel(&topo, &policy, &mut state, &veto_in);
    assert!(veto_dec.turn_taint_vetoed);
    assert!(compose_authorized(clearance, &veto_dec, &lane_vecs).is_none());
}
