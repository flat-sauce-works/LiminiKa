// name: substrate/abstraction/core/tests/container_fault_injection.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! SQLite-style byte-level fault injection (Torn-Write, Silent Bitrot, 0-Byte Truncation) for the
//! `Lv.2` `.lmnkc` / `LMNK` Container (`0x0000_0200`) format plus an independent `i64`
//! arithmetic reference differential check for `scale_vector_64_q7` / `scale_authorized`
//! (`0 unsafe`, Miri-safe).

#![forbid(unsafe_code)]

use liminika_core::{
    CONTAINER_FLAG_COMPILED_CACHE, CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_PORTABLE_PACKAGE,
    CONTAINER_FLAG_SNAPSHOT, CONTAINER_HEADER_BYTES, CONTAINER_HEADER_CRC_SPAN,
    CONTAINER_PROFILE_CACHE, CONTAINER_PROFILE_FORK_MIN, CONTAINER_PROFILE_STATE,
    CONTAINER_PROFILE_TRACE, CONTAINER_RESERVED_LEN, ContainerError, ContainerView,
    HDR_OFF_FORMAT_MINOR, HDR_OFF_HEADER_CRC32, HDR_OFF_HEADER_RESERVED, HDR_OFF_PROFILE_KIND,
    HDR_OFF_RESERVED, HDR_OFF_SECTION_COUNT, HDR_OFF_SECTION_TABLE_CRC32, MAX_CONTAINER_SECTIONS,
    SEC_OFF_FLAGS, SECTION_ENTRY_BYTES, SECTION_KIND_CONTENT_HASH, SECTION_KIND_KERNEL_STATE,
    SECTION_KIND_TRACE_BANK, SectionInput, VECTOR_LEN, compute_crc32_ieee, encode_container,
    encode_container_with_len, required_container_len, scale_authorized, scale_vector_64_q7,
};
use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
    LANE_FLAG_BYPASS_OK, LANE_FLAG_EGRESS_PATH, LaneSpec, MAX_LANES, PORT_ROLE_ANCHOR,
    PORT_ROLE_TEMPORAL, PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology,
    TOPOLOGY_FLAG_ALLOW_BYPASS, step_kernel,
};
use liminika_liminal::{
    LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, POLICY_TAG_EGRESS_SINK, POLICY_TAG_PINNED_GUARD,
    POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, PolicyTag, PortObservation, RESTRICT_LOCAL_ONLY,
    RESTRICT_PINNED, ScopeFrame, ScopeMasks, TagClause,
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
    bitrot_section_table: usize,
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
            ("bitrot_section_table", self.bitrot_section_table),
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
            kind: SECTION_KIND_TRACE_BANK,
            flags: 0,
            payload: &sec2,
        },
        SectionInput {
            kind: SECTION_KIND_KERNEL_STATE,
            flags: 0,
            payload: &sec0,
        },
        SectionInput {
            kind: SECTION_KIND_CONTENT_HASH,
            flags: 0,
            payload: &sec1,
        },
    ];
    let flags = CONTAINER_FLAG_COMPILED_CACHE | CONTAINER_FLAG_LOCAL;
    let len = required_container_len(&sections).expect("required len");
    let mut buf = vec![0u8; len];
    let written = encode_container(
        CONTAINER_PROFILE_CACHE,
        flags,
        0x1234_5678,
        1_760_000_000,
        &sections,
        &mut buf,
    )
    .expect("encode");
    buf.truncate(written);
    buf
}

#[test]
fn lmnkc_container_torn_write_bitrot_and_zero_truncation_fail_closed() {
    let valid = build_sample_lmnkc();
    let parsed = ContainerView::parse(&valid).expect("valid sample container");
    for (kind, expected_len) in [
        (SECTION_KIND_KERNEL_STATE, 20usize),
        (SECTION_KIND_CONTENT_HASH, 32usize),
        (SECTION_KIND_TRACE_BANK, 48usize),
    ] {
        let (entry, payload) = parsed.find_section(kind).expect("section present");
        assert_eq!(entry.length as usize, expected_len);
        assert_eq!(payload.len(), expected_len);
    }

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
            _ => unreachable!("unexpected future ContainerError variant"),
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
        encode_container(
            CONTAINER_PROFILE_STATE,
            CONTAINER_FLAG_SNAPSHOT,
            0,
            0,
            &one_sec,
            &mut small
        ),
        Err(ContainerError::BufferTooSmall)
    );
    assert_eq!(
        encode_container(
            CONTAINER_PROFILE_STATE,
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

    // 4. Exhaustive 100% Silent Bitrot across EVERY byte of the LMNK container (header 0..64,
    //    section table entries including `kind` and `flags` via `section_table_crc32`, table
    //    padding, and all payload bytes).
    let table_end = CONTAINER_HEADER_BYTES + 3 * SECTION_ENTRY_BYTES;
    let table_pad_end = (table_end + 63) & !63;

    #[cfg(miri)]
    let bit_step = 7usize;
    #[cfg(not(miri))]
    let bit_step = 1usize;

    let mut off = 0usize;
    while off < valid.len() {
        let mut buf = valid.clone();
        buf[off] ^= 1u8 << ((off % 8) as u8);
        assert!(
            ContainerView::parse(&buf).is_err(),
            "1-bit bitrot at offset {off} must fail closed in ContainerView::parse"
        );
        if off < CONTAINER_HEADER_BYTES {
            hits.bitrot_header += 1;
        } else if off < table_end {
            hits.bitrot_section_table += 1;
        } else if off < table_pad_end {
            hits.bitrot_padding += 1;
        } else {
            hits.bitrot_payload += 1;
        }
        off += bit_step;
    }

    hits.assert_all_hit()
        .expect("container fault Hit-Count Guard");

    // Positive control: empty hit counts must fail the guard.
    assert!(ContainerFaultHits::default().assert_all_hit().is_err());
}

/// Independent `i64` arithmetic reference model for `scale_vector_64_q7`.
fn naive_scale_reference(
    vec_q7: &[i8; VECTOR_LEN],
    scale_q7: u8,
) -> ([i8; VECTOR_LEN], [i16; VECTOR_LEN]) {
    let scale = i64::from(scale_q7.min(128));
    if scale == 0 {
        return ([0; VECTOR_LEN], [0; VECTOR_LEN]);
    }
    let mut q7 = [0i8; VECTOR_LEN];
    let mut q15 = [0i16; VECTOR_LEN];
    for e in 0..VECTOR_LEN {
        let v = if vec_q7[e] == i8::MIN {
            -127i64
        } else {
            i64::from(vec_q7[e])
        };
        let prod = v * scale;
        q15[e] = (prod << 1).clamp(-32_512, 32_512) as i16;
        let rounded_q7 = if prod >= 0 {
            (prod + 64) >> 7
        } else {
            -(((-prod) + 64) >> 7)
        };
        q7[e] = rounded_q7.clamp(-127, 127) as i8;
    }
    (q7, q15)
}

#[test]
fn scale_vector_and_scale_authorized_match_independent_i64_reference() {
    let mut rng = SplitMix64::new(0x0C02_0008_CAFE_0001);
    #[cfg(miri)]
    let iters = 32usize;
    #[cfg(not(miri))]
    let iters = 256usize;

    for iter in 0..iters {
        let mut vec_q7 = [0i8; VECTOR_LEN];
        let base = (rng.next_u32() & 0xFF) as i8;
        for (e, cell) in vec_q7.iter_mut().enumerate() {
            *cell = if e == 0 && (iter % 5 == 0) {
                i8::MIN
            } else {
                base.wrapping_add((e as i8).wrapping_mul(5))
            };
        }
        let scale_q7 = (rng.next_u32() % 200) as u8;
        let got = scale_vector_64_q7(&vec_q7, scale_q7);
        let (exp_q7, exp_q15) = naive_scale_reference(&vec_q7, scale_q7);
        assert_eq!(got.q15, exp_q15, "iter={iter}: q15 diverged from i64 ref");
        assert_eq!(got.q7, exp_q7, "iter={iter}: q7 diverged from i64 ref");
    }

    // Verify `scale_authorized` refuses fail-closed when paired with nominal, vetoed, or faulted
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
        PORT_ROLE_TEMPORAL,
    );
    topo.ports[2] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_EGRESS_SINK),
        0,
        PORT_ROLE_TEMPORAL,
    );
    topo.recompute_masks();
    topo.lane_count = 2;
    topo.lanes[0] = LaneSpec::new(0b011, 0b001, 100, LANE_FLAG_BYPASS_OK);
    topo.lanes[1] = LaneSpec::new(0b111, 0b001, 90, LANE_FLAG_EGRESS_PATH);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

    let policy = KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
        residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
        contact_lens: ContactLens::open(0, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 4,
    };
    let mut state = KernelState::new(4_096, 0);

    // Mint a legitimate Action clearance on a non-egress exterior turn.
    let mut active_in = KernelInput::empty();
    active_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b011,
        read: 0b011,
        write: 0,
    });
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
    let composed = scale_authorized(clearance, &active_dec, &lane_vecs)
        .expect("clean active turn composes authorized vector");
    let expected = scale_vector_64_q7(
        &lane_vecs[usize::from(active_dec.lane.primary_lane)],
        active_dec.pulse.headroom_q7,
    );
    assert_eq!(composed.q7, expected.q7);
    assert_eq!(composed.q15, expected.q15);
    assert_eq!(composed.q7, [24i8; VECTOR_LEN]);
    assert_eq!(composed.q15, [6144i16; VECTOR_LEN]);

    // Cross-decision replay against a Triad-vetoed turn MUST fail closed (`None`).
    let mut veto_in = active_in;
    veto_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b001,
        read: 0b111,
        write: 0b100,
    });
    veto_in.observations[1].policy_tag = POLICY_TAG_UNTRUSTED_IN;
    veto_in.observations[2].lacuna_code = LACUNA_CODE_EXTERIOR;
    let veto_dec = step_kernel(&topo, &policy, &mut state, &veto_in);
    assert!(veto_dec.turn_taint_vetoed);
    assert!(scale_authorized(clearance, &veto_dec, &lane_vecs).is_none());
}

#[test]
fn container_section_boundaries_profile_minor_reserved_and_encode_with_len_atomicity() {
    fn recompute_header_crc(buf: &mut [u8]) {
        let crc = compute_crc32_ieee(&buf[..CONTAINER_HEADER_CRC_SPAN]);
        buf[HDR_OFF_HEADER_CRC32..HDR_OFF_HEADER_CRC32 + 4].copy_from_slice(&crc.to_le_bytes());
    }

    // 1. section_count == 0 full encode -> parse round-trip (`section_table_crc32 == 0`).
    let empty_len = required_container_len(&[]).unwrap();
    assert_eq!(empty_len, CONTAINER_HEADER_BYTES);
    let mut empty_buf = vec![0u8; empty_len];
    let empty_written = encode_container(
        CONTAINER_PROFILE_STATE,
        CONTAINER_FLAG_SNAPSHOT,
        0x1122_3344,
        99,
        &[],
        &mut empty_buf,
    )
    .unwrap();
    assert_eq!(empty_written, CONTAINER_HEADER_BYTES);
    let empty_view = ContainerView::parse(&empty_buf).unwrap();
    assert_eq!(empty_view.header().section_count, 0);
    assert_eq!(empty_view.header().section_table_crc32, 0);
    assert_eq!(empty_view.header().profile_kind, CONTAINER_PROFILE_STATE);
    assert_eq!(empty_view.header().format_minor, 0);
    assert_eq!(empty_view.header().header_reserved, 0);
    assert_eq!(
        empty_view.header().total_size,
        CONTAINER_HEADER_BYTES as u64
    );

    // Trace profile (3) and fork-extension profile band (0x8000) succeed cleanly.
    let mut trace_buf = vec![0u8; empty_len];
    let trace_written = encode_container(
        CONTAINER_PROFILE_TRACE,
        CONTAINER_FLAG_SNAPSHOT,
        0,
        0,
        &[],
        &mut trace_buf,
    )
    .unwrap();
    assert_eq!(trace_written, CONTAINER_HEADER_BYTES);
    assert_eq!(
        ContainerView::parse(&trace_buf)
            .unwrap()
            .header()
            .profile_kind,
        CONTAINER_PROFILE_TRACE
    );

    let mut fork_buf = vec![0u8; empty_len];
    let fork_written = encode_container(
        CONTAINER_PROFILE_FORK_MIN,
        CONTAINER_FLAG_SNAPSHOT,
        0,
        0,
        &[],
        &mut fork_buf,
    )
    .unwrap();
    assert_eq!(fork_written, CONTAINER_HEADER_BYTES);
    assert_eq!(
        ContainerView::parse(&fork_buf)
            .unwrap()
            .header()
            .profile_kind,
        CONTAINER_PROFILE_FORK_MIN
    );

    // 2. section_count == MAX_CONTAINER_SECTIONS (32) round-trip + 33 rejected fail-closed.
    let payloads = [[0x42u8; 8]; 33];
    let mut secs32: Vec<SectionInput<'_>> = Vec::with_capacity(MAX_CONTAINER_SECTIONS as usize);
    for (idx, payload) in payloads
        .iter()
        .take(MAX_CONTAINER_SECTIONS as usize)
        .enumerate()
    {
        secs32.push(SectionInput {
            kind: 0x0100 + (idx as u16),
            flags: 0,
            payload,
        });
    }
    let len32 = required_container_len(&secs32).unwrap();
    let mut buf32 = vec![0u8; len32];
    let w32 = encode_container(
        CONTAINER_PROFILE_STATE,
        CONTAINER_FLAG_SNAPSHOT,
        0xABCD,
        123,
        &secs32,
        &mut buf32,
    )
    .unwrap();
    assert_eq!(w32, len32);
    let view32 = ContainerView::parse(&buf32).unwrap();
    assert_eq!(view32.header().section_count, MAX_CONTAINER_SECTIONS);
    assert_ne!(view32.header().section_table_crc32, 0);

    let mut secs33 = secs32.clone();
    secs33.push(SectionInput {
        kind: 0x0400,
        flags: 0,
        payload: &payloads[32],
    });
    assert_eq!(
        required_container_len(&secs33),
        Err(ContainerError::InvalidArgument)
    );
    assert_eq!(
        encode_container(
            CONTAINER_PROFILE_STATE,
            CONTAINER_FLAG_SNAPSHOT,
            0,
            0,
            &secs33,
            &mut vec![0u8; 4096]
        ),
        Err(ContainerError::InvalidArgument)
    );
    assert_eq!(
        encode_container_with_len(
            CONTAINER_PROFILE_STATE,
            CONTAINER_FLAG_SNAPSHOT,
            0,
            0,
            &secs33,
            4096,
            &mut vec![0u8; 4096]
        ),
        Err(ContainerError::InvalidArgument)
    );
    let mut bad_count_hdr = buf32.clone();
    let too_many = (MAX_CONTAINER_SECTIONS + 1).to_le_bytes();
    bad_count_hdr[HDR_OFF_SECTION_COUNT..HDR_OFF_SECTION_COUNT + 2].copy_from_slice(&too_many);
    recompute_header_crc(&mut bad_count_hdr);
    assert_eq!(
        ContainerView::parse(&bad_count_hdr).unwrap_err(),
        ContainerError::Corrupted
    );

    // 3. All 16 bytes of `reserved_future` (@44..60) rejected even when `header_crc32` is valid.
    let valid = build_sample_lmnkc();
    for idx in 0..CONTAINER_RESERVED_LEN {
        let mut tampered = valid.clone();
        tampered[HDR_OFF_RESERVED + idx] = 0x01;
        recompute_header_crc(&mut tampered);
        assert_eq!(
            ContainerView::parse(&tampered).unwrap_err(),
            ContainerError::Corrupted,
            "reserved_future[{idx}] with valid header_crc32 must fail closed"
        );
    }

    // 4. Isolated `section_table_crc32` mismatch with recomputed valid `header_crc32` fails closed.
    let mut bad_tbl_crc = valid.clone();
    bad_tbl_crc[HDR_OFF_SECTION_TABLE_CRC32] ^= 0x01;
    recompute_header_crc(&mut bad_tbl_crc);
    assert_eq!(
        ContainerView::parse(&bad_tbl_crc).unwrap_err(),
        ContainerError::Corrupted
    );

    // 5. Direct `encode_container_with_len` P0 regression: invalid/empty/duplicate sections and
    //    mismatched `total_len` fail closed with ZERO mutation of `out_buf`.
    let sentinel = [0xA5u8; 512];
    let good_sec = [SectionInput {
        kind: SECTION_KIND_KERNEL_STATE,
        flags: 0,
        payload: &[1u8; 20],
    }];
    let good_len = required_container_len(&good_sec).unwrap();

    for (label, secs, total_len) in [
        (
            "empty payload",
            vec![SectionInput {
                kind: SECTION_KIND_KERNEL_STATE,
                flags: 0,
                payload: &[],
            }],
            good_len,
        ),
        (
            "disallowed kind",
            vec![SectionInput {
                kind: 0x00FF,
                flags: 0,
                payload: &[1u8; 8],
            }],
            good_len,
        ),
        (
            "duplicate kind",
            vec![good_sec[0], good_sec[0]],
            good_len + 64,
        ),
        (
            "mismatched smaller total_len",
            good_sec.to_vec(),
            good_len - 64,
        ),
        (
            "mismatched larger total_len",
            good_sec.to_vec(),
            good_len + 64,
        ),
    ] {
        let mut buf = sentinel;
        assert_eq!(
            encode_container_with_len(
                CONTAINER_PROFILE_STATE,
                CONTAINER_FLAG_SNAPSHOT,
                0,
                0,
                &secs,
                total_len,
                &mut buf
            ),
            Err(ContainerError::InvalidArgument),
            "encode_container_with_len must fail closed on `{label}`"
        );
        assert_eq!(
            buf, sentinel,
            "encode_container_with_len mutated out_buf on `{label}` error"
        );
    }

    // 6. Direct `ContainerHeader` field mutations (`reserved_future`, `header_reserved`,
    //    `profile_kind = 0`, `format_minor = 1`) and non-zero `SectionEntry::flags` fail closed.
    let mut hdr_bytes = [0u8; 64];
    hdr_bytes.copy_from_slice(&valid[..64]);
    let mut hdr = liminika_core::ContainerHeader::from_le_bytes(&hdr_bytes).expect("valid hdr");
    hdr.reserved_future[0] = 0x01;
    let mut tampered_struct = valid.clone();
    tampered_struct[..64].copy_from_slice(&hdr.to_le_bytes());
    recompute_header_crc(&mut tampered_struct);
    assert_eq!(
        ContainerView::parse(&tampered_struct).unwrap_err(),
        ContainerError::Corrupted
    );

    let mut hdr_res = liminika_core::ContainerHeader::from_le_bytes(&hdr_bytes).expect("valid hdr");
    hdr_res.header_reserved = 1;
    let mut tampered_hres = valid.clone();
    tampered_hres[..64].copy_from_slice(&hdr_res.to_le_bytes());
    recompute_header_crc(&mut tampered_hres);
    assert_eq!(
        ContainerView::parse(&tampered_hres).unwrap_err(),
        ContainerError::Corrupted
    );

    for (off, val, expected) in [
        (HDR_OFF_PROFILE_KIND, 0u16, ContainerError::Corrupted),
        (HDR_OFF_FORMAT_MINOR, 1u16, ContainerError::VersionMismatch),
        (
            HDR_OFF_HEADER_RESERVED,
            0x00FFu16,
            ContainerError::Corrupted,
        ),
    ] {
        let mut m = valid.clone();
        m[off..off + 2].copy_from_slice(&val.to_le_bytes());
        recompute_header_crc(&mut m);
        assert_eq!(ContainerView::parse(&m).unwrap_err(), expected);
    }

    let mut bad_flags_sec = valid.clone();
    bad_flags_sec[CONTAINER_HEADER_BYTES + SEC_OFF_FLAGS] = 1;
    let table_end = CONTAINER_HEADER_BYTES + 3 * SECTION_ENTRY_BYTES;
    let tbl_crc = compute_crc32_ieee(&bad_flags_sec[CONTAINER_HEADER_BYTES..table_end]);
    bad_flags_sec[HDR_OFF_SECTION_TABLE_CRC32..HDR_OFF_SECTION_TABLE_CRC32 + 4]
        .copy_from_slice(&tbl_crc.to_le_bytes());
    recompute_header_crc(&mut bad_flags_sec);
    assert_eq!(
        ContainerView::parse(&bad_flags_sec).unwrap_err(),
        ContainerError::InvalidArgument
    );
}
