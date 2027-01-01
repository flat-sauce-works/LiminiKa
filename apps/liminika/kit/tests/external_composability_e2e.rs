// name: apps/liminika/kit/tests/external_composability_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! End-to-end external composability contract suite (`0 unsafe`, `0 #[allow]`):
//! 1. External KV/DB persistence (`RawSlotStore` + `LocalBlobStore` over `ValidatedRelKey` with
//!    inherited default `sweep_orphan_temps` -> `Ok(0)`) wired into WASM-compatible `kit`
//!    persistent sessions, Level-1/Level-2 replay, and `.lmnkp` public seal verification.
//! 2. External HTTP router composition via `InboundSecurityPolicy` -> `AuthorizedShadowRequest`
//!    -> `ShadowGatewayHandler::dispatch_authorized`, `parse_public_step_json`, mandatory
//!    security headers, finite SSE frame rendering, and `InboundGatewayPort::request_drain_shutdown`
//!    with pre-built `ShadowCompositeBoard` injection.
//! 3. External `StreamTransport` composition over pure `R1` `LoopbackEndpoint` without
//!    `TcpLoopbackTransport`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use liminika_kit::{
    AuthorizedShadowRequest, ConfinedInboundBearerToken, ExpectedLoopbackHost, GatewayError,
    HttpMethod, InboundRequestMeta, InboundSecurityPolicy, MANDATORY_SECURITY_HEADERS,
    MemoryGatewayPort, PersistentRuntimeOptions, SHADOW_HEALTH_PATH, SHADOW_STATE_PATH,
    SHADOW_STEP_PATH, SHADOW_TELEMETRY_NDJSON_PATH, SHADOW_TELEMETRY_SSE_PATH, SecurityReject,
    ShadowAblationStage, ShadowCompositeBoard, ShadowDispatchBody, ShadowGatewayHandler,
    ShadowHandlerConfig, ShadowPortServeConfig, ShadowSseEvent,
    open_persistent_runtime_session_with_ports, parse_public_step_json,
    replay_level2_snapshot_with_ports, serve_shadow_on_port_sequential,
    store_level2_snapshot_with_ports, validate_inbound_target, validate_loopback_bind_addr,
    verify_board_level1_replay_with_port, verify_package_public_seal_bytes_with_ports,
};
use liminika_runtime::{
    AeadCipherPort, AeadScheme, AgeEpochs, CoreCryptoError, CounterNonceSource, DecayUnitSec,
    DigestPort, HashScheme, IntegrityPolicy, KernelInput, LACUNA_CODE_EXTERIOR,
    Level2ReplayPayload, LocalBlobStore, LoopbackEndpoint, PortObservation, Q7_MAX, RawSlotStore,
    Runtime, ScopeFrame, ScopeMasks, SigScheme, SignatureVerifierPort, SlotKek, SlotKeyRing,
    SpaceId, StaticTelemetrySource, StepBudget, StepRequest, StorageError, ValidatedRelKey,
    WallClockSec, compile_spec_to_blueprint, default_runtime_bounds, default_runtime_residual,
    pack_lmnk_with_loader_and_port, scrub_bytes,
};
use liminika_shadow::{ExpansionPolicy, NullContextProvider};
use liminika_spec::parse_and_validate_lmnk;

/// Minimal external KV/DB store demonstrating that non-FS backends take pre-validated
/// [`ValidatedRelKey`]s and inherit the default `sweep_orphan_temps -> Ok(0)` implementation.
#[derive(Default)]
struct ExternalKvStore {
    entries: Mutex<BTreeMap<ValidatedRelKey, Vec<u8>>>,
}

impl RawSlotStore for ExternalKvStore {
    fn read_confined_slot(
        &self,
        rel_key: &ValidatedRelKey,
        max_bytes: u64,
    ) -> Result<Option<Vec<u8>>, StorageError> {
        let g = self
            .entries
            .lock()
            .map_err(|_| StorageError::TransientIo(std::io::ErrorKind::Other))?;
        let Some(buf) = g.get(rel_key) else {
            return Ok(None);
        };
        if (buf.len() as u64) > max_bytes {
            return Err(StorageError::LimitExceeded);
        }
        Ok(Some(buf.clone()))
    }

    fn write_confined_slot_atomic(
        &self,
        rel_key: &ValidatedRelKey,
        bytes: &[u8],
    ) -> Result<(), StorageError> {
        let mut g = self
            .entries
            .lock()
            .map_err(|_| StorageError::TransientIo(std::io::ErrorKind::Other))?;
        g.insert(rel_key.clone(), bytes.to_vec());
        Ok(())
    }

    fn write_confined_slot_create_new(
        &self,
        rel_key: &ValidatedRelKey,
        bytes: &[u8],
    ) -> Result<(), StorageError> {
        let mut g = self
            .entries
            .lock()
            .map_err(|_| StorageError::TransientIo(std::io::ErrorKind::Other))?;
        if g.contains_key(rel_key) {
            return Err(StorageError::AlreadyExists);
        }
        g.insert(rel_key.clone(), bytes.to_vec());
        Ok(())
    }

    fn quarantine_corrupt(&self, rel_key: &ValidatedRelKey) {
        if let Ok(mut g) = self.entries.lock() {
            g.remove(rel_key);
        }
    }

    fn delete_slot(&self, rel_key: &ValidatedRelKey) -> Result<(), StorageError> {
        let mut g = self
            .entries
            .lock()
            .map_err(|_| StorageError::TransientIo(std::io::ErrorKind::Other))?;
        g.remove(rel_key);
        Ok(())
    }
}

impl LocalBlobStore for ExternalKvStore {
    fn put_blob(&self, key: &ValidatedRelKey, bytes: &[u8]) -> Result<(), StorageError> {
        self.write_confined_slot_atomic(key, bytes)
    }

    fn get_blob(
        &self,
        key: &ValidatedRelKey,
        max_bytes: u64,
    ) -> Result<Option<Vec<u8>>, StorageError> {
        self.read_confined_slot(key, max_bytes)
    }

    fn delete_blob(&self, key: &ValidatedRelKey) -> Result<(), StorageError> {
        self.delete_slot(key)
    }
}

#[derive(Clone, Copy)]
struct DeterministicPortCrypto;

fn fnv_mix(seed: u64, data: &[u8]) -> u64 {
    let mut h = seed ^ 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

impl DeterministicPortCrypto {
    fn digest_32(chunks: &[&[u8]]) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (lane, dst) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let mut h = 0x517c_c1b7_2722_0a95u64.wrapping_add((lane as u64).wrapping_mul(0x9e37));
            for c in chunks {
                h = fnv_mix(h, c);
                h = fnv_mix(h, &(c.len() as u64).to_le_bytes());
            }
            dst.copy_from_slice(&h.to_le_bytes());
        }
        out
    }
}

impl DigestPort for DeterministicPortCrypto {
    fn digest_chunks(
        &self,
        scheme: HashScheme,
        chunks: &[&[u8]],
        out: &mut [u8],
    ) -> Result<usize, CoreCryptoError> {
        let need = scheme.digest_len();
        if out.len() < need {
            return Err(CoreCryptoError::BufferTooSmall);
        }
        out[..32].copy_from_slice(&Self::digest_32(chunks));
        Ok(need)
    }
}

impl SignatureVerifierPort for DeterministicPortCrypto {
    fn validate_public_key(
        &self,
        scheme: SigScheme,
        public_key: &[u8],
    ) -> Result<(), CoreCryptoError> {
        if public_key.len() == scheme.public_key_len() {
            Ok(())
        } else {
            Err(CoreCryptoError::InvalidKey)
        }
    }

    fn verify_strict(
        &self,
        _scheme: SigScheme,
        _public_key: &[u8],
        _message: &[u8],
        _signature: &[u8],
    ) -> Result<(), CoreCryptoError> {
        Err(CoreCryptoError::SignatureVerificationFailed)
    }
}

impl AeadCipherPort for DeterministicPortCrypto {
    fn seal_in_place(
        &self,
        scheme: AeadScheme,
        key: &[u8],
        nonce: &[u8],
        aad: &[u8],
        buffer: &mut [u8],
        tag_out: &mut [u8],
    ) -> Result<usize, CoreCryptoError> {
        if key.len() != scheme.key_len() {
            return Err(CoreCryptoError::InvalidKey);
        }
        if nonce.len() != scheme.nonce_len() || nonce.iter().all(|&b| b == 0) {
            return Err(CoreCryptoError::InvalidNonce);
        }
        if tag_out.len() < scheme.tag_len() {
            return Err(CoreCryptoError::BufferTooSmall);
        }
        let ks = Self::digest_32(&[b"KS", key, nonce]);
        for (i, b) in buffer.iter_mut().enumerate() {
            *b ^= ks[i % 32] ^ ((i.wrapping_mul(17)) as u8);
        }
        let mac = Self::digest_32(&[b"MAC", key, nonce, aad, buffer]);
        tag_out[..16].copy_from_slice(&mac[..16]);
        Ok(16)
    }

    fn open_in_place(
        &self,
        scheme: AeadScheme,
        key: &[u8],
        nonce: &[u8],
        aad: &[u8],
        buffer: &mut [u8],
        tag: &[u8],
    ) -> Result<(), CoreCryptoError> {
        if key.len() != scheme.key_len() {
            return Err(CoreCryptoError::InvalidKey);
        }
        if nonce.len() != scheme.nonce_len() || nonce.iter().all(|&b| b == 0) {
            return Err(CoreCryptoError::InvalidNonce);
        }
        if tag.len() != scheme.tag_len() {
            return Err(CoreCryptoError::InvalidLength);
        }
        let mac = Self::digest_32(&[b"MAC", key, nonce, aad, buffer]);
        if mac[..16] != *tag {
            scrub_bytes(buffer);
            return Err(CoreCryptoError::AuthenticationFailed);
        }
        let ks = Self::digest_32(&[b"KS", key, nonce]);
        for (i, b) in buffer.iter_mut().enumerate() {
            *b ^= ks[i % 32] ^ ((i.wrapping_mul(17)) as u8);
        }
        Ok(())
    }
}

const COMP_SPEC: &str = r#"lmnk 1.0

space ext_root {
    cadence = 1h

    port anchor_port {
        slot = 0
        role = anchor
        tags = pinned_guard
        restrict = pinned
    }

    port pub_port {
        slot = 1
        role = subspace
        restrict = pinned
    }

    port egress_port {
        slot = 2
        role = subspace
        tags = egress_sink
    }

    port local_port {
        slot = 3
        role = subspace
    }

    lane public_egress_lane {
        ports = anchor_port | pub_port | egress_port
        required = anchor_port | egress_port
        bypass_ok = true
        egress_path = true
    }

    lane local_lane {
        ports = anchor_port | pub_port | local_port
        required = anchor_port
        bypass_ok = true
    }
}

space public_branch {
    parents = ext_root:pub_port
    restrict = pinned
    cadence = 1d
}

space confined_leaf {
    parents = ext_root:local_port
    zone = confined
    tags = secret
    state = "spaces/confined_leaf.lmnkl"
    cadence = 10m
}
"#;

fn sample_blueprint() -> liminika_runtime::GraphBlueprint {
    let doc = parse_and_validate_lmnk(COMP_SPEC).expect("parse spec");
    compile_spec_to_blueprint(
        &doc,
        "external.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("compile blueprint")
}

fn make_kek(byte: u8) -> SlotKek {
    let mut raw = [byte; 32];
    SlotKek::from_bytes_zeroizing(&mut raw).expect("valid kek")
}

fn step_space_clean(
    rt: &mut Runtime,
    focus_id: SpaceId,
    read_mask: u16,
    write_mask: u16,
    now_sec: u64,
) -> liminika_runtime::StepOutcome {
    let node = *rt.graph().node(focus_id).expect("space node");
    let sig = node.locality_sig_hint;
    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: read_mask,
        read: read_mask,
        write: write_mask,
    });
    for obs in input.observations.iter_mut().take(3) {
        *obs = PortObservation {
            locality_sig: sig,
            pressure_q15: 0,
            lacuna_code: LACUNA_CODE_EXTERIOR,
            policy_tag: 0,
            restrict_mask: 0,
            conflict_q7: 64,
            deficit_q7: 0,
            confidence_q7: Q7_MAX,
            obs_flags: 0,
            age_epochs: AgeEpochs::ZERO,
            reserved: 0,
        };
    }
    let telemetry = StaticTelemetrySource::new([1_024, 1_024]);
    let mut budget = StepBudget::new(8);
    rt.step_space(
        StepRequest {
            focus_id,
            base_input: &input,
            query_sig: sig,
            telemetry: &telemetry,
            hop_budget: &mut budget,
            now_unix_sec: WallClockSec::new(now_sec),
        },
        None,
    )
    .expect("step_space")
}

#[test]
fn scenario1_external_kv_persistence_and_wasm_generic_kit_facades_e2e() {
    let bp = sample_blueprint();
    let kv = Arc::new(ExternalKvStore::default());
    let sample_key = ValidatedRelKey::parse("spaces/confined_leaf.a.lmnkl").expect("valid key");
    assert_eq!(
        kv.sweep_orphan_temps(&sample_key).expect("default sweep"),
        0
    );

    let ring = SlotKeyRing::new(make_kek(0x41), Some(make_kek(0x42))).expect("ring");
    let (mut rt, pipe) = open_persistent_runtime_session_with_ports(
        &bp,
        Arc::clone(&kv),
        DeterministicPortCrypto,
        CounterNonceSource::new(77),
        ring,
        PersistentRuntimeOptions::new(8, DecayUnitSec::new(60), WallClockSec::new(1_000)),
    )
    .expect("open generic persistent session");

    let _ = step_space_clean(&mut rt, SpaceId(2), 0b0001, 0, 1_005);
    assert!(rt.flush_all().expect("flush into custom KV") >= 1);
    assert!(
        kv.read_confined_slot(&sample_key, 1_048_576)
            .expect("read KV")
            .is_some()
    );
    assert!(
        pipe.raw_store()
            .read_confined_slot(&sample_key, 1_048_576)
            .is_ok()
    );

    // Board Level-1 replay and Level-2 LMSR round-trip over Arc<ExternalKvStore> without platform/*.
    let mut board =
        ShadowCompositeBoard::new(ExpansionPolicy::default(), ShadowAblationStage::Autonomous)
            .expect("board")
            .with_runtime(rt, SpaceId(1));
    let step_req = parse_public_step_json(br#"{"commit_runtime":true,"now_unix_sec":1010}"#)
        .expect("parse public step");
    let _ = board
        .step_public(&step_req, &NullContextProvider)
        .expect("step public");
    let l1_report =
        verify_board_level1_replay_with_port(&bp, &board, &DeterministicPortCrypto).expect("l1");
    assert!(l1_report.deterministic_match);

    let l1_bytes = liminika_kit::seal_level1_trace_from_runtime_with_port(
        board.runtime().expect("attached runtime"),
        &DeterministicPortCrypto,
    )
    .expect("seal l1");
    let l2_kek = make_kek(0x5A);
    let l2_payload = Level2ReplayPayload {
        public_base_crc32: l1_report.public_base_crc32,
        level1_blake3: l1_report.level1_blake3,
        confined_records: &[],
        opaque_payload: b"external-kv-l2-snapshot",
    };
    let written = store_level2_snapshot_with_ports(
        &kv,
        "replay/ext_kv.lmsr",
        &l2_payload,
        &l2_kek,
        &DeterministicPortCrypto,
        &CounterNonceSource::new(88),
    )
    .expect("store l2 in custom KV");
    assert!(written > 0);
    let (l2_l1, snap) = replay_level2_snapshot_with_ports(
        &bp,
        &l1_bytes,
        &kv,
        "replay/ext_kv.lmsr",
        &l2_kek,
        &DeterministicPortCrypto,
    )
    .expect("replay l2 from custom KV");
    assert!(l2_l1.deterministic_match);
    assert_eq!(snap.opaque_payload_len(), b"external-kv-l2-snapshot".len());

    // Portable `.lmnkp` public seal verification over generic crypto ports (WASM-compatible).
    let pkg = pack_lmnk_with_loader_and_port(
        COMP_SPEC,
        true,
        HashScheme::Blake3,
        &DeterministicPortCrypto,
        None,
        |_, _, _| Err(liminika_runtime::LmnkPackageError::Io),
    )
    .expect("pack portable package");
    let seal_report = verify_package_public_seal_bytes_with_ports(
        &pkg,
        &IntegrityPolicy::RequireContentHash,
        &DeterministicPortCrypto,
        &DeterministicPortCrypto,
    )
    .expect("verify public seal with ports");
    assert!(seal_report.passed);

    #[cfg(feature = "native")]
    {
        // Native convenience wrappers also accept any LocalBlobStore (not just FsSlotStore).
        let native_l1 = liminika_kit::seal_level1_trace_from_runtime(
            board.runtime().expect("attached runtime"),
        )
        .expect("native l1");
        let native_rt_rep = liminika_kit::verify_runtime_level1_replay(
            &bp,
            board.runtime().expect("attached runtime"),
        )
        .expect("native runtime l1 replay");
        assert!(native_rt_rep.deterministic_match);
        let native_rep = liminika_kit::replay_level1_container(&bp, &native_l1).expect("rep");
        let native_l2 = Level2ReplayPayload {
            public_base_crc32: native_rep.public_base_crc32,
            level1_blake3: native_rep.level1_blake3,
            confined_records: &[],
            opaque_payload: b"native-over-custom-kv",
        };
        let n_written = liminika_kit::store_level2_snapshot(
            kv.as_ref(),
            "replay/native_kv.lmsr",
            &native_l2,
            &l2_kek,
        )
        .expect("native store_level2_snapshot on custom KV");
        assert!(n_written > 0);
        let (_, n_snap) = liminika_kit::replay_level2_snapshot(
            &bp,
            &native_l1,
            kv.as_ref(),
            "replay/native_kv.lmsr",
            &l2_kek,
        )
        .expect("native replay_level2_snapshot on custom KV");
        assert_eq!(n_snap.opaque_payload_len(), b"native-over-custom-kv".len());
    }
}

#[test]
fn scenario2_external_http_sync_dispatch_mandatory_headers_and_drain_shutdown_e2e() {
    let ep = LoopbackEndpoint::parse_numeric_loopback("127.0.0.1:18787").expect("ep");
    let host = ExpectedLoopbackHost::from_loopback_endpoint(ep).expect("host");
    assert_eq!(host.into_loopback_endpoint(), ep);
    validate_loopback_bind_addr("127.0.0.1:0").expect("ephemeral bind addr valid");
    assert!(validate_loopback_bind_addr("localhost:8080").is_err());

    let tok = ConfinedInboundBearerToken::from_str_checked("ext-router-token-77").expect("tok");
    let policy = InboundSecurityPolicy::new(host, tok, 256).expect("policy");

    // Pre-body rejection contract (401 exposes WWW-Authenticate: Bearer; 403/413 omit it).
    let unauth_meta = InboundRequestMeta {
        host: Some("127.0.0.1:18787"),
        has_origin: false,
        sec_fetch_site: Some("none"),
        authorization: Some("Bearer wrong"),
        content_length: 0,
    };
    let rej = policy.authorize_request(&unauth_meta).unwrap_err();
    assert_eq!(rej, SecurityReject::Unauthorized);
    assert_eq!(rej.www_authenticate(), Some("Bearer"));
    assert_eq!(SecurityReject::ForbiddenHost.www_authenticate(), None);

    let ok_meta = InboundRequestMeta {
        host: Some("127.0.0.1:18787"),
        has_origin: false,
        sec_fetch_site: Some("none"),
        authorization: Some("Bearer ext-router-token-77"),
        content_length: 32,
    };
    let guard = policy.authorize_request(&ok_meta).expect("authorized");
    assert_eq!(guard.max_body_bytes(), 256);

    // AuthorizedShadowRequest fail-closed target, GET-body, and oversized-body checks.
    assert_eq!(
        validate_inbound_target("//evil"),
        Err(GatewayError::MalformedRequest)
    );
    assert_eq!(
        AuthorizedShadowRequest::new(guard, HttpMethod::Get, SHADOW_HEALTH_PATH, b"body")
            .unwrap_err(),
        GatewayError::MalformedRequest
    );
    assert_eq!(
        AuthorizedShadowRequest::new(guard, HttpMethod::Post, SHADOW_STEP_PATH, &[b' '; 257])
            .unwrap_err(),
        GatewayError::Security(SecurityReject::PayloadTooLarge)
    );

    let board =
        ShadowCompositeBoard::new(ExpansionPolicy::default(), ShadowAblationStage::Autonomous)
            .expect("board");
    let handler = ShadowGatewayHandler::new(board, ShadowHandlerConfig::conservative());

    // 1. Health + State + Step + NDJSON + Finite SSE all prepend MANDATORY_SECURITY_HEADERS.
    let health_req =
        AuthorizedShadowRequest::new(guard, HttpMethod::Get, SHADOW_HEALTH_PATH, b"").expect("req");
    assert_eq!(health_req.method(), HttpMethod::Get);
    assert_eq!(health_req.target(), SHADOW_HEALTH_PATH);
    assert!(health_req.body().is_empty());
    let health_resp = handler.dispatch_authorized(&health_req).expect("health");
    assert_eq!(health_resp.status(), 200);
    assert_eq!(health_resp.reason(), "OK");
    assert_eq!(health_resp.content_type(), "application/json");
    assert!(!health_resp.force_close());
    let headers: Vec<_> = health_resp.headers().collect();
    assert_eq!(&headers[..2], MANDATORY_SECURITY_HEADERS);
    assert_eq!(headers[2], ("X-Gateway-Mode", "shadow"));

    let step_body = br#"{"locality_sig":42,"root_base_cost":100}"#;
    let parsed = parse_public_step_json(step_body).expect("public parse");
    assert!(parsed.untrusted_ingress);
    assert_eq!(
        parse_public_step_json(br#"{"confined_secret":"forbidden"}"#).unwrap_err(),
        GatewayError::MalformedRequest
    );
    let step_req =
        AuthorizedShadowRequest::new(guard, HttpMethod::Post, SHADOW_STEP_PATH, step_body)
            .expect("step req");
    let step_resp = handler.dispatch_authorized(&step_req).expect("step");
    assert_eq!(step_resp.status(), 200);
    assert!(matches!(step_resp.into_body(), ShadowDispatchBody::Bytes(b) if !b.is_empty()));

    let state_req =
        AuthorizedShadowRequest::new(guard, HttpMethod::Get, SHADOW_STATE_PATH, b"").expect("st");
    assert_eq!(
        handler.dispatch_authorized(&state_req).unwrap().status(),
        200
    );

    let ndjson_req =
        AuthorizedShadowRequest::new(guard, HttpMethod::Get, SHADOW_TELEMETRY_NDJSON_PATH, b"")
            .expect("ndjson");
    assert_eq!(
        handler.dispatch_authorized(&ndjson_req).unwrap().status(),
        200
    );

    let sse_req =
        AuthorizedShadowRequest::new(guard, HttpMethod::Get, SHADOW_TELEMETRY_SSE_PATH, b"")
            .expect("sse");
    let sse_resp = handler.dispatch_authorized(&sse_req).expect("sse resp");
    assert_eq!(sse_resp.status(), 200);
    assert!(sse_resp.force_close());
    let sse_headers: Vec<_> = sse_resp.headers().collect();
    assert_eq!(&sse_headers[..2], MANDATORY_SECURITY_HEADERS);
    let ShadowDispatchBody::SseSnapshot(events) = sse_resp.into_body() else {
        panic!("expected finite SseSnapshot");
    };
    assert_eq!(events.len(), 2);
    let wire_0 = events[0].format_wire_frame().expect("format frame 0");
    let wire_end = events[1].format_wire_frame().expect("format end frame");
    assert!(wire_0.starts_with("event: shadow_telemetry\nid: 0\ndata: "));
    assert!(wire_end.starts_with("event: snapshot_end\ndata: "));
    let bad_ev = ShadowSseEvent {
        event: Some("bad\nevent"),
        id: None,
        data: "ok".to_string(),
    };
    assert_eq!(
        bad_ev.format_wire_frame().unwrap_err(),
        GatewayError::HeaderInjection
    );

    // 2. Pluggable InboundGatewayPort + pre-built board + request_drain_shutdown().
    let port = Arc::new(MemoryGatewayPort::new(host));
    let raw_get = concat!(
        "GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1:18787\r\n",
        "Authorization: Bearer ext-router-token-77\r\n\r\n",
    );
    let handle = port.push_raw_connection(raw_get.as_bytes().to_vec());
    let prebuilt_board =
        ShadowCompositeBoard::new(ExpansionPolicy::default(), ShadowAblationStage::Autonomous)
            .expect("prebuilt board");
    let tok_seq = ConfinedInboundBearerToken::from_str_checked("ext-router-token-77").expect("tok");
    let port_cfg = ShadowPortServeConfig {
        max_requests: Some(1),
        ..ShadowPortServeConfig::default()
    };
    let outcome = serve_shadow_on_port_sequential(
        Arc::clone(&port),
        prebuilt_board,
        tok_seq,
        port_cfg,
        |bound| {
            assert_eq!(bound, host);
            Ok(())
        },
    )
    .expect("serve sequential on custom port");
    assert_eq!(outcome.stats.requests_handled, 1);
    assert!(port.is_drain_shutdown());
    assert!(
        handle
            .response_text()
            .contains("X-Content-Type-Options: nosniff")
    );

    #[cfg(not(target_arch = "wasm32"))]
    {
        let port_t = Arc::new(MemoryGatewayPort::new(host));
        let h_t = port_t.push_raw_connection(raw_get.as_bytes().to_vec());
        let b_t =
            ShadowCompositeBoard::new(ExpansionPolicy::default(), ShadowAblationStage::Autonomous)
                .expect("b_t");
        let tok_t =
            ConfinedInboundBearerToken::from_str_checked("ext-router-token-77").expect("tok");
        let out_t =
            liminika_kit::serve_shadow_on_port(Arc::clone(&port_t), b_t, tok_t, port_cfg, |_| {
                Ok(())
            })
            .expect("serve threaded on custom port");
        assert_eq!(out_t.stats.requests_handled, 1);
        assert!(port_t.is_drain_shutdown());
        assert!(h_t.response_text().contains("HTTP/1.1 200 OK"));
    }

    #[cfg(feature = "serve")]
    {
        let b_l =
            ShadowCompositeBoard::new(ExpansionPolicy::default(), ShadowAblationStage::Autonomous)
                .expect("b_l");
        let tok_l =
            ConfinedInboundBearerToken::from_str_checked("ext-router-token-77").expect("tok");
        let cfg_l = liminika_kit::ShadowServeConfig::conservative();
        let err = liminika_kit::serve_shadow_loopback_with_board(
            "127.0.0.1:0",
            b_l,
            tok_l,
            cfg_l,
            |_bound| Err(liminika_kit::KitError::Gateway(GatewayError::InvalidConfig)),
        )
        .unwrap_err();
        assert_eq!(
            err,
            liminika_kit::KitError::Gateway(GatewayError::InvalidConfig)
        );
    }
}

#[cfg(feature = "llm")]
#[test]
fn scenario3_custom_stream_transport_without_platform_net_e2e() {
    use liminika_kit::{
        execute_confined_loopback_turn, execute_public_loopback_turn,
        open_llama_client_with_transport,
    };
    use liminika_llama::{
        FinishReason, LlamaClientError, LoopbackConfinedRequest, PublicCompletionRequest,
        SidecarClientConfig, SsePostParams, StreamCompletionSummary, StreamControl,
        StreamTransport, TokenEvent, TransportTurnTiming, WireDialect,
    };
    use liminika_llm::confinement::{ConfinedText, PublicText};
    use liminika_llm::diagnostics::{EventSink, SanitizedEvent};
    use liminika_llm::wire_error::LoopbackTarget;
    use liminika_runtime::{AxisId, EgressPermit, LoopbackCleanupPermit, NoopStateStore};

    struct CustomInMemoryTransport {
        erases: u32,
    }

    impl StreamTransport for CustomInMemoryTransport {
        fn execute_sse_post(
            &mut self,
            params: SsePostParams<'_>,
            on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
        ) -> Result<TransportTurnTiming, LlamaClientError> {
            assert_eq!(params.endpoint.port(), 18_888);
            let mut ev = TokenEvent::default();
            ev.text = "external-transport-ok".to_string();
            ev.finish_reason = Some(FinishReason::Stop);
            ev.id_slot = Some(0);
            let _ = on_event(ev)?;
            Ok(TransportTurnTiming {
                stream: StreamCompletionSummary {
                    status: 200,
                    events_emitted: 1,
                    body_bytes: 32,
                    aborted_early: false,
                    saw_terminal_marker: true,
                    observed_id_slot: Some(0),
                    id_slot_consistent: true,
                },
                ttft_ms: Some(1),
                mean_itl_ms: None,
                elapsed_ms: 2,
            })
        }

        fn post_slot_erase(
            &mut self,
            endpoint: LoopbackEndpoint,
            _slot_id: u32,
            _auth: Option<&liminika_llama::ConfinedOutboundBearerToken>,
            _permit: LoopbackCleanupPermit,
        ) -> Result<u16, LlamaClientError> {
            assert_eq!(endpoint.port(), 18_888);
            self.erases += 1;
            Ok(200)
        }

        fn post_public_slot_erase(
            &mut self,
            endpoint: LoopbackEndpoint,
            _slot_id: u32,
            _auth: Option<&liminika_llama::ConfinedOutboundBearerToken>,
            _permit: EgressPermit,
        ) -> Result<u16, LlamaClientError> {
            assert_eq!(endpoint.port(), 18_888);
            Ok(200)
        }
    }

    struct CountingSink(usize);
    impl EventSink for CountingSink {
        fn record(&mut self, _event: SanitizedEvent) {
            self.0 += 1;
        }
    }

    let bp = sample_blueprint();
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::new(60),
        WallClockSec::new(2_000),
    )
    .expect("rt");
    let crc = rt.graph().public_base_crc32();

    let mut pub_outcome = step_space_clean(&mut rt, SpaceId(0), 0b0111, 0b0100, 2_005);
    let pub_clearance = pub_outcome
        .decision
        .take_action_clearance()
        .expect("public action clearance");

    let mut conf_outcome = step_space_clean(&mut rt, SpaceId(2), 0b0111, 0b0001, 2_010);
    let conf_clearance = conf_outcome
        .decision
        .take_action_clearance()
        .expect("confined action clearance");

    let mut client = open_llama_client_with_transport(
        CustomInMemoryTransport { erases: 0 },
        SidecarClientConfig::new(AxisId::new(0).expect("axis 0")),
        None,
    );
    let target = LoopbackTarget::ipv4_loopback(18_888).expect("target");
    let pub_req = PublicCompletionRequest::new(
        target,
        WireDialect::NativeCompletion,
        PublicText::new("local-model"),
        PublicText::new("hello"),
    );
    let mut sink = CountingSink(0);
    let pub_res =
        execute_public_loopback_turn(&mut client, &pub_req, pub_clearance, crc, &mut sink)
            .expect("public turn over custom transport");
    assert_eq!(pub_res.text, "external-transport-ok");

    let mut conf_req = LoopbackConfinedRequest::new(
        target,
        WireDialect::NativeCompletion,
        PublicText::new("local-model"),
        ConfinedText::new("secret-payload"),
    );
    conf_req.dedicated_slot_id = Some(0);
    let conf_res =
        execute_confined_loopback_turn(&mut client, &conf_req, conf_clearance, crc, &mut sink)
            .expect("confined turn over custom transport");
    assert_eq!(conf_res.attempts, 1);
    assert!(!client.is_kv_tainted());
    assert!(sink.0 > 0);
}

// ============================================================================
// Scenario 4 (WASM-Compatible): Non-Exposed Envelope DekWrapPort x Custom
// Storage across slot_seal / session / verify_replay / ConfinedRetainedStore /
// ShadowRetainedSession + INV-09 2-World 0-Bit NI + Post-Lockout Cold Purge
// ============================================================================

struct ExternalOpaqueKeyWrapPort {
    primary: [u8; 32],
    recovery: [u8; 32],
    primary_len: usize,
    recovery_len: usize,
}

impl ExternalOpaqueKeyWrapPort {
    fn new(p: u8, r: u8, primary_len: usize, recovery_len: usize) -> Self {
        Self {
            primary: [p; 32],
            recovery: [r; 32],
            primary_len,
            recovery_len,
        }
    }
}

impl liminika_runtime::DekWrapPort for ExternalOpaqueKeyWrapPort {
    fn supports_role(&self, _role: liminika_runtime::WrapKeyRole) -> bool {
        true
    }

    fn wrap_dek(
        &self,
        dek: &liminika_runtime::SealDek,
        context: &liminika_runtime::DekWrapContext,
        aead: &dyn AeadCipherPort,
        nonce_source: &dyn liminika_runtime::TempNonceSource,
    ) -> Result<liminika_runtime::WrappedDek, liminika_runtime::DekWrapError> {
        let (secret, out_len) = match context.role() {
            liminika_runtime::WrapKeyRole::Primary => (&self.primary, self.primary_len),
            liminika_runtime::WrapKeyRole::Recovery => (&self.recovery, self.recovery_len),
        };
        let nonce = nonce_source.next_nonce_24()?;
        let mut ct = *dek.as_bytes();
        let mut tag = [0u8; 16];
        aead.seal_in_place(
            liminika_runtime::AeadScheme::XChaCha20Poly1305,
            secret,
            &nonce,
            context.canonical_aad(),
            &mut ct,
            &mut tag,
        )
        .map_err(|e| liminika_runtime::DekWrapError::Crypto(e.into()))?;
        let mut buf = vec![0x3Cu8; out_len];
        buf[0..24].copy_from_slice(&nonce);
        buf[24..56].copy_from_slice(&ct);
        buf[56..72].copy_from_slice(&tag);
        liminika_runtime::WrappedDek::try_new(buf)
    }

    fn unwrap_dek(
        &self,
        wrapped: &liminika_runtime::WrappedDek,
        context: &liminika_runtime::DekWrapContext,
        aead: &dyn AeadCipherPort,
    ) -> Result<liminika_runtime::SealDek, liminika_runtime::DekWrapError> {
        let secret = match context.role() {
            liminika_runtime::WrapKeyRole::Primary => &self.primary,
            liminika_runtime::WrapKeyRole::Recovery => &self.recovery,
        };
        let raw = wrapped.as_bytes();
        if raw.len() < 72 {
            return Err(liminika_runtime::DekWrapError::InvalidWrappedDek);
        }
        let mut pt = [0u8; 32];
        pt.copy_from_slice(&raw[24..56]);
        if aead
            .open_in_place(
                liminika_runtime::AeadScheme::XChaCha20Poly1305,
                secret,
                &raw[0..24],
                context.canonical_aad(),
                &mut pt,
                &raw[56..72],
            )
            .is_err()
        {
            liminika_runtime::scrub_bytes(&mut pt);
            return Err(liminika_runtime::DekWrapError::AuthenticationFailed);
        }
        liminika_runtime::SealDek::from_bytes_zeroizing(&mut pt)
            .map_err(|_| liminika_runtime::DekWrapError::AuthenticationFailed)
    }
}

#[test]
fn scenario4_external_non_exposed_key_wrap_port_over_custom_storage_wasm_compatible() {
    use liminika_kit::{
        RetainedReleaseDepth, ShadowRetainedSession, open_sealed_pipeline_with_ports,
        seal_level1_trace_from_runtime_with_port,
    };
    use liminika_runtime::{
        BaseArtifactPolicy, ConfinedRetainedStore, PersistenceMode, PublicRetainedStore,
        RetainedRecordInput, RetainedRecordKind, RetainedStoreConfig, RootDomain,
        SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305, compute_space_binding_blake3,
        derive_physical_slot_paths,
    };

    let bp = sample_blueprint();
    let crypto = DeterministicPortCrypto;
    let nonces = CounterNonceSource::new(0x4400_1000);
    // Asymmetric non-8B-aligned opaque wrapped DEK lengths (77 B primary, 99 B recovery).
    let wrap_port = Arc::new(ExternalOpaqueKeyWrapPort::new(0x61, 0x62, 77, 99));

    // 1. slot_seal + persistent runtime session over custom RawSlotStore + non-exposed DekWrapPort.
    let slot_store = Arc::new(ExternalKvStore::default());
    let standalone_pipe = open_sealed_pipeline_with_ports(
        Arc::clone(&slot_store),
        crypto,
        CounterNonceSource::new(0x4400_1500),
        Arc::clone(&wrap_port),
        PersistenceMode::Persistent,
        IntegrityPolicy::RequireContentHash,
    );
    assert_eq!(standalone_pipe.mode(), PersistenceMode::Persistent);

    let (mut rt, pipeline) = open_persistent_runtime_session_with_ports(
        &bp,
        Arc::clone(&slot_store),
        crypto,
        CounterNonceSource::new(0x4400_2000),
        Arc::clone(&wrap_port),
        PersistentRuntimeOptions::new(4, DecayUnitSec::new(60), WallClockSec::new(3_000)),
    )
    .expect("open persistent runtime session with external DekWrapPort");
    let _ = step_space_clean(&mut rt, SpaceId(0), 0b0111, 0b0100, 3_010);
    let _ = step_space_clean(&mut rt, SpaceId(2), 0b0111, 0b0001, 3_020);
    assert!(rt.flush_all().expect("flush scheme-2 slots") >= 1);

    // Verify stored `.a.lmnkl` uses variable-length scheme 2.
    let (slot_a, _) = derive_physical_slot_paths("spaces/confined_leaf.lmnkl").expect("paths");
    let slot_a_key = ValidatedRelKey::parse(&slot_a).expect("key a");
    let raw_slot = slot_store
        .read_confined_slot(&slot_a_key, u64::MAX)
        .expect("read slot")
        .expect("slot present");
    assert_eq!(
        liminika_runtime::LmslHeader::decode(&raw_slot)
            .expect("lmsl header")
            .seal_scheme_id,
        SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305
    );

    // 2. Level-1 & Level-2 LMSR replay over custom LocalBlobStore + non-exposed DekWrapPort.
    let mut replay_board =
        ShadowCompositeBoard::new(ExpansionPolicy::default(), ShadowAblationStage::Autonomous)
            .expect("replay board")
            .with_runtime(rt, SpaceId(1));
    let step_req = parse_public_step_json(br#"{"commit_runtime":true,"now_unix_sec":3030}"#)
        .expect("parse public step");
    let _ = replay_board
        .step_public(&step_req, &NullContextProvider)
        .expect("step public");
    let l1_check = verify_board_level1_replay_with_port(&bp, &replay_board, &crypto).expect("l1");
    assert!(l1_check.deterministic_match);

    let blob_store = ExternalKvStore::default();
    let l1_bytes = seal_level1_trace_from_runtime_with_port(
        replay_board.runtime().expect("attached runtime"),
        &crypto,
    )
    .expect("seal l1");
    let l2_payload = Level2ReplayPayload {
        public_base_crc32: l1_check.public_base_crc32,
        level1_blake3: l1_check.level1_blake3,
        confined_records: &[],
        opaque_payload: b"scenario4-confined-replay",
    };
    let l2_len = store_level2_snapshot_with_ports(
        &blob_store,
        "replay/s4.lmsr",
        &l2_payload,
        &*wrap_port,
        &crypto,
        &nonces,
    )
    .expect("store scheme-2 l2");
    assert!(l2_len >= 4096);
    let (l1_rep, l2_snap) = replay_level2_snapshot_with_ports(
        &bp,
        &l1_bytes,
        &blob_store,
        "replay/s4.lmsr",
        &*wrap_port,
        &crypto,
    )
    .expect("replay scheme-2 l2");
    assert_eq!(l1_rep.public_base_crc32, l1_check.public_base_crc32);
    assert!(l2_snap.verify_level1_blake3(&l1_check.level1_blake3));

    // 3. VA-4 Paired-world 0-bit NI + canary zero-exposure + Depth-3 purge after broadcast lockout.
    const CANARY: &[u8] = b"CANARY-SCENARIO4-CONFINED-TOKEN-9942";
    let cfg = RetainedStoreConfig {
        leaf_record_capacity: 2,
        max_expand_nodes_per_turn: 4,
        max_expand_bytes_per_turn: 16_384,
        max_stored_nodes: 64,
    };
    let bind = compute_space_binding_blake3(&crypto, "s4_bp", "secret", RootDomain::State, true);

    let store_world_a = ExternalKvStore::default();
    let store_world_b = ExternalKvStore::default();
    let mut sess_a = ShadowRetainedSession::new(
        ShadowCompositeBoard::new(
            ExpansionPolicy::default(),
            ShadowAblationStage::FramePartition,
        )
        .expect("board a"),
        PublicRetainedStore::new(0x0401, 0x1122, "MIT", "s4", cfg).expect("pub a"),
        None,
    );
    let mut sess_b = ShadowRetainedSession::new(
        ShadowCompositeBoard::new(
            ExpansionPolicy::default(),
            ShadowAblationStage::FramePartition,
        )
        .expect("board b"),
        PublicRetainedStore::new(0x0401, 0x1122, "MIT", "s4", cfg).expect("pub b"),
        Some(ConfinedRetainedStore::new(0x0501, bind, cfg).expect("conf b")),
    );

    let mut pub_refs_a = Vec::new();
    let mut pub_refs_b = Vec::new();
    for i in 0u64..4 {
        let pub_body = format!("public-fact-{i}");
        let rec_in = RetainedRecordInput {
            span_id: i + 1,
            epoch: i + 1,
            scope_key: 0,
            generation: 1,
            kind: RetainedRecordKind::Fact,
            payload: pub_body.as_bytes(),
        };
        pub_refs_a.extend(
            sess_a
                .append_public_retained_record(rec_in, &store_world_a, &crypto, None)
                .expect("pub a append"),
        );
        pub_refs_b.extend(
            sess_b
                .append_public_retained_record(rec_in, &store_world_b, &crypto, None)
                .expect("pub b append"),
        );
        sess_b
            .append_confined_retained_record(
                RetainedRecordInput {
                    span_id: 100 + i,
                    epoch: i + 1,
                    scope_key: 9,
                    generation: i + 1,
                    kind: RetainedRecordKind::Fact,
                    payload: CANARY,
                },
                &store_world_b,
                &*wrap_port,
                &crypto,
                &crypto,
                &nonces,
            )
            .expect("conf b append");
    }
    let _ = sess_b
        .flush_confined_retained_leaf(&store_world_b, &*wrap_port, &crypto, &crypto, &nonces)
        .expect("flush conf");

    // Public outputs and stats across World A vs World B are 100% bit-identical (INV-09 0-bit NI).
    assert_eq!(pub_refs_a, pub_refs_b);
    assert_eq!(
        sess_a.public_retained_stats(),
        sess_b.public_retained_stats()
    );

    // Canary plaintext never appears in any persisted blob in World B.
    let world_b_blobs = store_world_b.entries.lock().expect("lock blobs");
    assert!(world_b_blobs.len() >= 4);
    for raw in world_b_blobs.values() {
        assert!(
            !raw.windows(CANARY.len()).any(|w| w == CANARY),
            "confined canary plaintext must never appear in persisted cold blobs"
        );
    }
    drop(world_b_blobs);

    // Expand scheme-2 confined leaf before lockout, then prove post-lockout Depth-3 purge deletes
    // all cold LMSN blobs with zero orphans (secondary bug regression).
    let conf_leaf0 = sess_b
        .confined_zone()
        .expect("zone")
        .leaf_digest_at(0)
        .expect("leaf 0");
    let exp_batch = sess_b
        .expand_confined_retained_nodes(
            &[conf_leaf0.0],
            &store_world_b,
            &*wrap_port,
            &crypto,
            &crypto,
        )
        .expect("expand scheme-2 confined leaf");
    assert_eq!(exp_batch.len(), 1);
    assert_eq!(exp_batch.summary().active_records, 2);

    let _ = sess_b.lock_broadcast_irreversible();
    assert!(sess_b.is_broadcast_locked());
    assert!(!sess_b.has_confined_zone());
    let deleted = sess_b
        .release_confined_retained(
            0,
            0,
            RetainedReleaseDepth::ColdBlobDeleteAndScrub,
            Some(&store_world_b),
        )
        .expect("post-lockout Depth-3 purge must delete cold LMSN blobs without orphans");
    assert!(deleted >= 2);
    // Public retained expansion remains healthy after confined lockout + purge.
    let pub_leaf = pub_refs_b[0].node_blake3;
    assert!(
        sess_b
            .expand_public_retained_for_ir(
                &[pub_leaf],
                false,
                &store_world_b,
                &BaseArtifactPolicy::RequireContentHash,
                &crypto,
                &crypto,
            )
            .is_ok()
    );
    pipeline
        .persistent_release_space("spaces/confined_leaf.lmnkl")
        .expect("release");
}

#[test]
fn scenario5_persistent_runtime_options_enforce_min_scheme_and_signature_policy_wasm_e2e() {
    use liminika_kit::{IntegrityTargetBackend, KitError, WasmDeterministicCryptoBackend};
    use liminika_runtime::{
        IntegrityError, SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305, SigScheme, SlotSealError,
        VerifyingPublicKey,
    };

    let bp = sample_blueprint();
    let backend = WasmDeterministicCryptoBackend::new();
    let sk_valid = backend
        .signing_key_for_seed(0x51A0_0001)
        .expect("valid signing key");
    let vk_valid = VerifyingPublicKey::from_scheme_slice_with_port(
        SigScheme::Ed25519,
        sk_valid.verifying_key_bytes(),
        &backend,
    )
    .expect("valid verifying key");
    let sk_wrong = backend
        .signing_key_for_seed(0x51A0_0002)
        .expect("wrong signing key");

    // Non-downgrade guards reject AllowUnsigned and min_seal_scheme == 0 fail-closed.
    assert_eq!(
        PersistentRuntimeOptions::new(4, DecayUnitSec::new(60), WallClockSec::new(4_000))
            .with_integrity_policy(IntegrityPolicy::AllowUnsigned)
            .err(),
        Some(KitError::Integrity(IntegrityError::PolicyRequirementUnmet))
    );
    assert_eq!(
        PersistentRuntimeOptions::new(4, DecayUnitSec::new(60), WallClockSec::new(4_000))
            .with_min_seal_scheme(0)
            .err(),
        Some(KitError::SlotSeal(SlotSealError::UnsupportedSealScheme(0)))
    );

    // Scheme-2 signed persistence via PersistentRuntimeOptions (0 OS I/O, WASM-compatible).
    let store = Arc::new(ExternalKvStore::default());
    let wrap_port = Arc::new(ExternalOpaqueKeyWrapPort::new(0x55, 0x56, 77, 99));
    let opts = PersistentRuntimeOptions::new(4, DecayUnitSec::new(60), WallClockSec::new(4_000))
        .with_integrity_policy(IntegrityPolicy::RequireSignature(vk_valid.clone()))
        .expect("RequireSignature accepted")
        .with_signing_key(sk_valid)
        .with_min_seal_scheme(SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305)
        .expect("min scheme 2 accepted");
    assert_eq!(
        opts.min_seal_scheme(),
        SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305
    );
    assert!(opts.has_signing_key());
    assert_eq!(
        opts.integrity_policy(),
        &IntegrityPolicy::RequireSignature(vk_valid.clone())
    );

    let (mut rt_s2, _pipe_s2) = open_persistent_runtime_session_with_ports(
        &bp,
        Arc::clone(&store),
        backend,
        CounterNonceSource::new(0x5500_0001),
        Arc::clone(&wrap_port),
        opts,
    )
    .expect("open scheme-2 signed session");
    let _ = step_space_clean(&mut rt_s2, SpaceId(2), 0b0111, 0b0001, 4_010);
    assert!(rt_s2.flush_all().expect("flush signed scheme-2 slot") >= 1);

    // Reopen fresh Runtime over the same store with RequireSignature(vk_valid) + min_seal_scheme=2.
    let opts_reopen =
        PersistentRuntimeOptions::new(4, DecayUnitSec::new(60), WallClockSec::new(4_050))
            .with_integrity_policy(IntegrityPolicy::RequireSignature(vk_valid.clone()))
            .expect("RequireSignature")
            .with_min_seal_scheme(SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305)
            .expect("min scheme 2");
    let (mut rt_reopen, _pipe_reopen) = open_persistent_runtime_session_with_ports(
        &bp,
        Arc::clone(&store),
        backend,
        CounterNonceSource::new(0x5500_0050),
        Arc::clone(&wrap_port),
        opts_reopen,
    )
    .expect("reopen signed scheme-2 session");
    let _ = step_space_clean(&mut rt_reopen, SpaceId(2), 0b0111, 0b0001, 4_060);

    // Scheme-1 / wrong-signer slot must fail closed when reloaded under RequireSignature +
    // min_seal_scheme = 2.
    let store_s1 = Arc::new(ExternalKvStore::default());
    let (mut rt_s1, _pipe_s1) = open_persistent_runtime_session_with_ports(
        &bp,
        Arc::clone(&store_s1),
        backend,
        CounterNonceSource::new(0x5500_0100),
        SlotKeyRing::new(make_kek(0x51), Some(make_kek(0x52))).expect("ring"),
        PersistentRuntimeOptions::new(4, DecayUnitSec::new(60), WallClockSec::new(4_100))
            .with_signing_key(sk_wrong),
    )
    .expect("open scheme-1 session");
    let _ = step_space_clean(&mut rt_s1, SpaceId(2), 0b0111, 0b0001, 4_110);
    assert!(rt_s1.flush_all().expect("flush scheme-1 slot") >= 1);

    let opts_strict_s2 =
        PersistentRuntimeOptions::new(4, DecayUnitSec::new(60), WallClockSec::new(4_200))
            .with_integrity_policy(IntegrityPolicy::RequireSignature(vk_valid))
            .expect("RequireSignature")
            .with_min_seal_scheme(SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305)
            .expect("min scheme 2");
    let (mut rt_strict, _pipe_strict) = open_persistent_runtime_session_with_ports(
        &bp,
        Arc::clone(&store_s1),
        backend,
        CounterNonceSource::new(0x5500_0200),
        SlotKeyRing::new(make_kek(0x51), Some(make_kek(0x52))).expect("ring 2"),
        opts_strict_s2,
    )
    .expect("open strict verifier session");
    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b0111,
        read: 0b0111,
        write: 0b0001,
    });
    let telemetry = StaticTelemetrySource::new([1_024, 1_024]);
    let mut budget = StepBudget::new(8);
    let err = rt_strict
        .step_space(
            StepRequest {
                focus_id: SpaceId(2),
                base_input: &input,
                query_sig: 1,
                telemetry: &telemetry,
                hop_budget: &mut budget,
                now_unix_sec: WallClockSec::new(4_210),
            },
            None,
        )
        .expect_err("scheme-1 / wrong-signature slot must fail closed under strict policy");
    assert!(matches!(err, liminika_runtime::RuntimeError::Pager(_)));
}

#[cfg(feature = "llm")]
#[test]
fn scenario6_pure_wasm_llm_lowering_deny_terms_and_standard_openai_inv09_e2e() {
    use liminika_kit::{
        KitError, PublicMediationInput, PublicMediationIr, ShadowLaneFragment,
        ShadowLlamaConfinedInput, ShadowLlamaTurnInput, collect_public_deny_terms,
        execute_confined_loopback_turn, execute_shadow_llama_confined_turn,
        execute_shadow_llama_public_turn, open_llama_client_with_transport,
    };
    use liminika_llama::{
        FinishReason, LlamaClientError, LoopbackConfinedRequest, PublicCompletionRequest,
        SidecarClientConfig, SsePostParams, StreamCompletionSummary, StreamControl,
        StreamTransport, TokenEvent, TransportTurnTiming, WireDialect,
    };
    use liminika_llm::confinement::{ConfinedText, PublicText};
    use liminika_llm::diagnostics::CoalescingEventRing;
    use liminika_llm::wire_error::LoopbackTarget;
    use liminika_runtime::{AxisId, EgressPermit, LoopbackCleanupPermit, NoopStateStore};
    use liminika_shadow::{LocalFrameSpec, NullContextProvider, ObservationSignal};

    struct StandardOpenAiMockTransport {
        captured_bodies: Vec<String>,
        erase_calls: usize,
    }

    impl StreamTransport for StandardOpenAiMockTransport {
        fn execute_sse_post(
            &mut self,
            params: SsePostParams<'_>,
            on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
        ) -> Result<TransportTurnTiming, LlamaClientError> {
            assert_eq!(params.path, "/v1/chat/completions");
            assert_eq!(params.dialect, WireDialect::OpenAiChatCompletionsStandard);
            self.captured_bodies
                .push(String::from_utf8(params.body.to_vec()).expect("utf8 json"));
            let mut ev = TokenEvent::default();
            ev.text = "clean standard reply".to_string();
            ev.finish_reason = Some(FinishReason::Stop);
            let _ = on_event(ev)?;
            Ok(TransportTurnTiming {
                stream: StreamCompletionSummary {
                    status: 200,
                    events_emitted: 1,
                    body_bytes: 64,
                    aborted_early: false,
                    saw_terminal_marker: true,
                    observed_id_slot: None,
                    id_slot_consistent: true,
                },
                ttft_ms: Some(4),
                mean_itl_ms: Some(1),
                elapsed_ms: 8,
            })
        }

        fn post_slot_erase(
            &mut self,
            _endpoint: liminika_runtime::LoopbackEndpoint,
            _slot_id: u32,
            _auth: Option<&liminika_llm::wire::ConfinedOutboundBearerToken>,
            _permit: LoopbackCleanupPermit,
        ) -> Result<u16, LlamaClientError> {
            self.erase_calls += 1;
            Ok(200)
        }

        fn post_public_slot_erase(
            &mut self,
            _endpoint: liminika_runtime::LoopbackEndpoint,
            _slot_id: u32,
            _auth: Option<&liminika_llm::wire::ConfinedOutboundBearerToken>,
            _permit: EgressPermit,
        ) -> Result<u16, LlamaClientError> {
            self.erase_calls += 1;
            Ok(200)
        }
    }

    // 1. Public API `collect_public_deny_terms` + `PublicMediationIr::lower_for_llm` under pure
    //    WASM `feature = "llm"` (0 OS I/O, 0 platform/*).
    let mut board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FramePartition,
    )
    .expect("board");
    let anchor = ShadowLaneFragment::parse_public("Keep maritime safety focus").expect("anchor");
    let pull = ShadowLaneFragment::parse_public("Summarize harbor beacon rules").expect("pull");
    let deny =
        ShadowLaneFragment::parse_public("COBALT-99, maritime, forbidden_vendor").expect("deny");
    let req_step = liminika_kit::CompositeTurnRequest {
        ablation_stage: Some(ShadowAblationStage::FramePartition),
        anchor_fragment: Some(anchor.fragment()),
        pull_fragment: Some(pull.fragment()),
        deny_fragment: Some(deny.fragment()),
        now_unix_sec: 5_000,
        ..liminika_kit::CompositeTurnRequest::default()
    };
    let shadow_out = board
        .step_public(&req_step, &NullContextProvider)
        .expect("step public");
    let ir = PublicMediationIr::build(
        &PublicMediationInput {
            base_system: Some("System base"),
            mounted_anchors: &[],
            mounted_pulls: &[],
            mounted_denies: &[],
            anchor: Some(&anchor),
            pull: Some(&pull),
            deny: Some(&deny),
            depth1_branch_contexts: [None, None, None, None],
            depth2_branch_contexts: [None, None, None, None],
            retained_slots: &[],
        },
        &shadow_out,
    );
    let deny_terms = collect_public_deny_terms(&ir);
    assert!(deny_terms.iter().any(|t| t == "COBALT-99"));
    assert!(deny_terms.iter().any(|t| t == "forbidden_vendor"));
    assert!(
        !deny_terms
            .iter()
            .any(|t| t.eq_ignore_ascii_case("maritime")),
        "admissible Anchor term `maritime` must be set-differenced out"
    );
    let lowered = ir.lower_for_llm();
    assert!(lowered.stable_prefix.contains("Anchor:"));
    assert!(lowered.dynamic_tail.contains("Focus:"));

    // 2. Standard OpenAI public turn via Shadow x Llama bridge emits 0 server-specific keys,
    //    and Confined turns + slot erase fail closed BEFORE any transport I/O.
    let bp = sample_blueprint();
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::new(60),
        WallClockSec::new(5_000),
    )
    .expect("rt");
    let crc = rt.graph().public_base_crc32();
    let target = LoopbackTarget::ipv4_loopback(8080).expect("target");
    let transport = StandardOpenAiMockTransport {
        captured_bodies: Vec::new(),
        erase_calls: 0,
    };
    let mut client = open_llama_client_with_transport(
        transport,
        SidecarClientConfig::for_standard_openai(AxisId::new(0).expect("axis 0")),
        None,
    );
    let mut sink = CoalescingEventRing::<16>::new();

    // Confined turns rejected pre-I/O through both direct facade and Shadow x Llama bridge.
    let mut conf_req = LoopbackConfinedRequest::new(
        target,
        WireDialect::OpenAiChatCompletionsStandard,
        PublicText::new("std-model"),
        ConfinedText::new("CONFIDENTIAL-STD-CANARY"),
    );
    conf_req.allow_unverified_openai_dialect = true;
    let conf_cl = step_space_clean(&mut rt, SpaceId(2), 0b0111, 0b0001, 5_005)
        .decision
        .take_action_clearance()
        .expect("conf clearance");
    assert_eq!(
        execute_confined_loopback_turn(&mut client, &conf_req, conf_cl, crc, &mut sink)
            .unwrap_err(),
        KitError::Llama(LlamaClientError::ConfinedDialectUnsupported)
    );
    let conf_cl2 = step_space_clean(&mut rt, SpaceId(2), 0b0111, 0b0001, 5_006)
        .decision
        .take_action_clearance()
        .expect("conf clearance 2");
    let root_spec = LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 1,
            read: 1,
            write: 0,
        },
        signal: ObservationSignal::unobserved(0x1234),
        base_cost: 4,
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    };
    assert_eq!(
        execute_shadow_llama_confined_turn(
            &mut board,
            &mut client,
            ShadowLlamaConfinedInput {
                root_spec: &root_spec,
                children: &[],
                request: &conf_req,
                commit_target: None,
                now_unix_sec: 5_006,
            },
            &NullContextProvider,
            conf_cl2,
            crc,
            &mut sink,
        )
        .unwrap_err(),
        KitError::Llama(LlamaClientError::ConfinedDialectUnsupported)
    );
    assert!(client.transport().captured_bodies.is_empty());
    assert_eq!(client.transport().erase_calls, 0);
    assert!(!client.is_kv_tainted());

    // Public turn through Shadow x Llama bridge in standard OpenAI mode succeeds with 0 extensions.
    let pub_cl = step_space_clean(&mut rt, SpaceId(0), 0b0111, 0b0100, 5_010)
        .decision
        .take_action_clearance()
        .expect("pub clearance");
    let mut turn_in = ShadowLlamaTurnInput::new(PublicCompletionRequest::new(
        target,
        WireDialect::OpenAiChatCompletionsStandard,
        PublicText::new("std-model"),
        PublicText::new("Describe beacon rules"),
    ));
    turn_in.anchor = Some(anchor);
    turn_in.pull = Some(pull);
    turn_in.deny = Some(deny);
    let out = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &turn_in,
        &NullContextProvider,
        pub_cl,
        crc,
        &mut sink,
    )
    .expect("public turn over standard OpenAI dialect");
    assert_eq!(out.inference.text, "clean standard reply");
    assert!(!out.inference.kv_prefix_reused);
    assert_eq!(client.transport().captured_bodies.len(), 1);
    let body = &client.transport().captured_bodies[0];
    for forbidden in [
        "\"cache_prompt\"",
        "\"id_slot\"",
        "\"grammar\"",
        "\"n_keep\"",
        "\"n_probs\"",
    ] {
        assert!(
            !body.contains(forbidden),
            "unexpected {forbidden} in {body}"
        );
    }
}
