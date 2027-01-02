// name: apps/liminika/kit/tests/host_telemetry_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! End-to-end verification of the unified host physical telemetry port (`HostTelemetryPort`,
//! `NativeHostTelemetry`, `OverrideHostTelemetry`) and strictly public `4^d` retained statistics
//! (`PublicRetainedStatsSnapshot` + `UnifiedLlamaTurnTelemetry`) across portable, `native`, and
//! `llama` feature profiles (`INV-09` paired-world non-interference, `Lacuna::Unobserved`, zero
//! hardware-specific assumptions).

use liminika_kit::{
    CompositeTurnRequest, DeviceMemorySample, HostMemorySample, HostResourceSample,
    HostTelemetryPort, OverrideHostTelemetry, PublicRetainedStatsSnapshot, ShadowAblationStage,
    ShadowCompositeBoard, ShadowRetainedSession, StaticHostTelemetry, UnobservedHostTelemetry,
    WasmDeterministicCryptoBackend, derive_device_mem_headroom_q7,
};
use liminika_runtime::{
    BaseArtifactPolicy, ConfinedRetainedStore, CounterNonceSource, DecayUnitSec, MemoryBlobStore,
    NoopStateStore, PublicRetainedStore, RetainedRecordInput, RetainedRecordKind,
    RetainedStoreConfig, Runtime, SlotKek, SpaceId, WallClockSec, compile_spec_to_blueprint,
    default_runtime_bounds, default_runtime_residual,
};
use liminika_shadow::{ExpansionPolicy, NullContextProvider};
use liminika_spec::parse_and_validate_lmnk;

#[test]
fn host_telemetry_port_handles_unobserved_partial_override_and_board_projection() {
    let unobserved = UnobservedHostTelemetry::new();
    let empty_axis = unobserved.sample_public_host_axis();
    assert_eq!(empty_axis.observed_headroom_q7, None);
    assert_eq!(empty_axis.effective_headroom_q7(), None);
    assert!(!empty_axis.has_control_signal());

    // External host injects Windows-style RAM + low free device memory onto an unobserved base.
    let ram = HostMemorySample::new(Some(32_768), Some(12_288)).expect("valid ram");
    let tight_dev = DeviceMemorySample::new(Some(768), Some(12_282)).expect("valid tight dev");
    let injected = OverrideHostTelemetry::wrap(unobserved)
        .with_host_memory(ram)
        .with_device_memory(tight_dev)
        .with_host_temp_c(Some(61));
    let sample = injected.sample_host_resources();
    assert_eq!(sample.host_memory.used_mib(), Some(20_480));
    assert_eq!(sample.device_memory.used_mib(), Some(11_514));
    assert_eq!(
        sample.device_mem_headroom_q7(),
        Some(derive_device_mem_headroom_q7(768, 12_282))
    );

    let axis = injected.sample_public_host_axis();
    assert_eq!(axis.ram_total_mib, Some(32_768));
    assert_eq!(axis.ram_used_mib, Some(20_480));
    assert_eq!(axis.device_mem_total_mib, Some(12_282));
    assert_eq!(axis.device_mem_used_mib, Some(11_514));
    assert_eq!(axis.host_temp_c, Some(61));

    let mut board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FullTreeSearch,
    )
    .expect("board");
    let contracted = board
        .step_public(
            &CompositeTurnRequest {
                ablation_stage: Some(ShadowAblationStage::FullTreeSearch),
                host_axis: Some(axis),
                ..CompositeTurnRequest::default()
            },
            &NullContextProvider,
        )
        .expect("contracted turn");
    assert!(contracted.pressure_contracted());
    assert!(contracted.budget_contracted());
    assert!(contracted.effective_plan.expand_width_cap() < 4);

    // Static port rejects inconsistent samples fail-closed.
    let invalid = HostResourceSample {
        host_memory: HostMemorySample {
            total_mib: Some(4_096),
            available_mib: Some(8_192),
        },
        device_memory: DeviceMemorySample::UNOBSERVED,
        host_temp_c: None,
    };
    assert!(StaticHostTelemetry::new(invalid).is_err());
    assert!(OverrideHostTelemetry::new(unobserved, invalid).is_err());
    let normalized = StaticHostTelemetry::from_normalized(invalid);
    assert!(normalized.sample_host_resources().is_unobserved());
}

#[test]
fn custom_host_telemetry_port_unnormalized_and_overflow_samples_fail_closed() {
    struct RawHostPort(HostResourceSample);

    impl HostTelemetryPort for RawHostPort {
        fn sample_host_resources(&self) -> HostResourceSample {
            self.0
        }
    }

    // 1. Adversarial unnormalized / zero-total / available>total / free>total samples bypass
    //    constructors via a custom HostTelemetryPort -> sample_public_host_axis() MUST fail closed
    //    to Lacuna::Unobserved (None) without panicking or dividing by zero.
    let invalid_samples = [
        HostResourceSample {
            host_memory: HostMemorySample {
                total_mib: Some(0),
                available_mib: Some(0),
            },
            device_memory: DeviceMemorySample {
                free_mib: Some(0),
                total_mib: Some(0),
            },
            host_temp_c: None,
        },
        HostResourceSample {
            host_memory: HostMemorySample {
                total_mib: Some(0),
                available_mib: Some(1),
            },
            device_memory: DeviceMemorySample {
                free_mib: Some(1),
                total_mib: Some(0),
            },
            host_temp_c: Some(55),
        },
        HostResourceSample {
            host_memory: HostMemorySample {
                total_mib: Some(100),
                available_mib: Some(101),
            },
            device_memory: DeviceMemorySample {
                free_mib: Some(200),
                total_mib: Some(100),
            },
            host_temp_c: None,
        },
        HostResourceSample {
            host_memory: HostMemorySample {
                total_mib: Some(u64::MAX - 1),
                available_mib: Some(u64::MAX),
            },
            device_memory: DeviceMemorySample {
                free_mib: Some(u64::MAX),
                total_mib: Some(u64::MAX - 1),
            },
            host_temp_c: None,
        },
    ];
    let mut board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FullTreeSearch,
    )
    .expect("board");
    for sample in invalid_samples {
        let port = RawHostPort(sample);
        let axis = port.sample_public_host_axis();
        assert!(axis.validate().is_ok());
        assert_eq!(axis.ram_total_mib, None);
        assert_eq!(axis.ram_used_mib, None);
        assert_eq!(axis.device_mem_total_mib, None);
        assert_eq!(axis.device_mem_used_mib, None);
        assert_eq!(axis.observed_headroom_q7, None);
        assert_eq!(axis.effective_headroom_q7(), None);
        assert!(!axis.has_control_signal());
        let step = board
            .step_public(
                &CompositeTurnRequest {
                    ablation_stage: Some(ShadowAblationStage::FullTreeSearch),
                    host_axis: Some(axis),
                    ..CompositeTurnRequest::default()
                },
                &NullContextProvider,
            )
            .expect("board handles unobserved fallback");
        assert!(!step.pressure_contracted());
        assert_eq!(step.effective_plan.expand_width_cap(), 4);
    }

    // 2. u64::MAX and tiny-total boundary cases never panic, never overflow, and keep MiB fields
    //    safely None when exceeding u32::MAX while computing bounded Q0.7 headroom (0..=128).
    for (free, total, expected_hr) in [
        (0u64, 1u64, 0u8),
        (1, 1, 128),
        (0, u64::MAX, 0),
        (
            1_024,
            u64::MAX,
            derive_device_mem_headroom_q7(1_024, u32::MAX),
        ),
        (u64::MAX, u64::MAX, 128),
    ] {
        let port = RawHostPort(HostResourceSample {
            host_memory: HostMemorySample {
                total_mib: Some(u64::MAX),
                available_mib: Some(free),
            },
            device_memory: DeviceMemorySample {
                free_mib: Some(free),
                total_mib: Some(total),
            },
            host_temp_c: None,
        });
        let axis = port.sample_public_host_axis();
        assert!(axis.validate().is_ok());
        assert_eq!(axis.ram_total_mib, None);
        assert_eq!(axis.ram_used_mib, None);
        assert_eq!(axis.observed_headroom_q7, Some(expected_hr));
        assert!(expected_hr <= 128);
        if total > u64::from(u32::MAX) {
            assert_eq!(axis.device_mem_total_mib, None);
            assert_eq!(axis.device_mem_used_mib, None);
        } else {
            assert_eq!(axis.device_mem_total_mib, Some(total as u32));
        }
    }

    // 3. Mixed valid + invalid axes isolate faults per axis: invalid host_memory collapses to
    //    None WITHOUT erasing valid device_memory headroom, and OverrideHostTelemetry normalizes.
    let mixed = RawHostPort(HostResourceSample {
        host_memory: HostMemorySample {
            total_mib: Some(512),
            available_mib: Some(1_024),
        },
        device_memory: DeviceMemorySample {
            free_mib: Some(600),
            total_mib: Some(8_192),
        },
        host_temp_c: Some(72),
    });
    let mixed_axis = mixed.sample_public_host_axis();
    assert_eq!(mixed_axis.ram_total_mib, None);
    assert_eq!(mixed_axis.ram_used_mib, None);
    assert_eq!(mixed_axis.device_mem_total_mib, Some(8_192));
    assert_eq!(mixed_axis.device_mem_used_mib, Some(7_592));
    assert_eq!(
        mixed_axis.observed_headroom_q7,
        Some(derive_device_mem_headroom_q7(600, 8_192))
    );
    assert_eq!(mixed_axis.host_temp_c, Some(72));

    let wrapped = OverrideHostTelemetry::wrap(mixed).with_host_memory(HostMemorySample {
        total_mib: Some(16_384),
        available_mib: Some(4_096),
    });
    let wrapped_axis = wrapped.sample_public_host_axis();
    assert_eq!(wrapped_axis.ram_total_mib, Some(16_384));
    assert_eq!(wrapped_axis.ram_used_mib, Some(12_288));
    assert_eq!(wrapped_axis.device_mem_total_mib, Some(8_192));
}

#[test]
fn public_retained_stats_snapshot_tracks_4d_rollups_and_isolates_confined_zone_inv09() {
    let backend = WasmDeterministicCryptoBackend;
    let store = MemoryBlobStore::new();
    let nonces = CounterNonceSource::new(0xA1B2_C3D4);
    let mut raw_kek = [0x33u8; 32];
    let kek = SlotKek::from_bytes_zeroizing(&mut raw_kek).expect("kek");
    let cfg = RetainedStoreConfig {
        leaf_record_capacity: 4,
        max_expand_nodes_per_turn: 4,
        max_expand_bytes_per_turn: 64 * 1024,
        max_stored_nodes: 512,
    };

    let ast = parse_and_validate_lmnk("lmnk 1.0\nspace root {}\n").expect("ast");
    let bp = compile_spec_to_blueprint(
        &ast,
        "retained_stats_e2e.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("bp");
    let rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        WallClockSec::new(1_000),
    )
    .expect("rt");
    let board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FramePartition,
    )
    .expect("board")
    .with_runtime(rt, SpaceId(0));
    let pub_ret = PublicRetainedStore::new(
        0x0707,
        0x1122_3344,
        "MIT OR Apache-2.0",
        "retained-stats-test",
        cfg,
    )
    .expect("pub retained");
    let conf_ret = ConfinedRetainedStore::new(0x0808, [0x44u8; 32], cfg).expect("conf retained");
    let mut session = ShadowRetainedSession::new(board, pub_ret, Some(conf_ret));

    // Append 69 public records (17 flushed leaves -> 4 depth-1 + 1 depth-2 = 22 stored nodes,
    // 1 buffered active leaf record, 2 active constraints + 1 revoked constraint).
    for seq in 1..=69u64 {
        let (scope_key, generation, kind, body): (u64, u64, RetainedRecordKind, String) = match seq
        {
            1 => (10, 1, RetainedRecordKind::Constraint, "rule_alpha".into()),
            2 => (
                20,
                1,
                RetainedRecordKind::Constraint,
                "rule_beta_old".into(),
            ),
            50 => (
                20,
                2,
                RetainedRecordKind::RevocationTombstone,
                String::new(),
            ),
            69 => (30, 1, RetainedRecordKind::Constraint, "rule_gamma".into()),
            _ => (0, 0, RetainedRecordKind::Fact, format!("fact_{seq:03}")),
        };
        let _ = session
            .append_public_retained_record(
                RetainedRecordInput {
                    span_id: seq,
                    epoch: seq,
                    scope_key,
                    generation,
                    kind,
                    payload: body.as_bytes(),
                },
                &store,
                &backend,
                None,
            )
            .expect("append public");
    }

    let base_stats = session.public_retained_stats();
    assert_eq!(base_stats.total_nodes_stored, 22);
    assert_eq!(base_stats.cold_leaf_count, 17);
    assert_eq!(base_stats.folded_rollup_nodes, 5);
    assert_eq!(base_stats.active_leaf_records, 1);
    assert_eq!(base_stats.total_records_appended, 69);
    assert_eq!(base_stats.max_active_depth, 2);
    assert_eq!(base_stats.frontier_ref_count, 2);
    assert_eq!(base_stats.active_constraint_scopes, 2);
    assert_eq!(base_stats.turn_expanded_nodes, 0);
    assert_eq!(base_stats.turn_admitted_slots, 0);
    assert_eq!(base_stats.turn_filtered_out_records, 0);

    let exp = session
        .expand_public_retained_autonomous(
            4,
            true,
            &store,
            &BaseArtifactPolicy::RequireContentHash,
            &backend,
            &backend,
        )
        .expect("autonomous expand");
    let expanded_stats = base_stats.with_public_expansion(&exp, exp.slots.len());
    assert_eq!(
        usize::from(expanded_stats.turn_expanded_nodes),
        exp.expansion.expanded_node_refs.len()
    );
    assert_eq!(
        usize::from(expanded_stats.turn_admitted_slots),
        exp.slots.len()
    );
    assert_eq!(
        expanded_stats.turn_filtered_out_records as usize,
        exp.expansion.filtered_out_count
    );
    assert!(expanded_stats.turn_filtered_out_records >= 1);

    // INV-09 paired-world non-interference: mutating ConfinedRetainedZone MUST change 0 bits of
    // PublicRetainedStatsSnapshot.
    for i in 1..=16u64 {
        let _ = session
            .append_confined_retained_record(
                RetainedRecordInput {
                    span_id: 1_000 + i,
                    epoch: 1_000 + i,
                    scope_key: 99,
                    generation: i,
                    kind: RetainedRecordKind::Constraint,
                    payload: b"confined_secret_record",
                },
                &store,
                &kek,
                &backend,
                &backend,
                &nonces,
            )
            .expect("append confined");
    }
    let after_confined: PublicRetainedStatsSnapshot = session.public_retained_stats();
    assert_eq!(after_confined, base_stats);

    // Reopening from persisted frontier digests + watermark checkpoint into a fresh session
    // preserves 4^d cold tree statistics (nodes, leaves, rollups, depth, frontier, cold records).
    session
        .persist_public_retained_watermarks_checkpoint(&store, &backend, None)
        .expect("persist watermarks");
    let mut frontier_digests: Vec<[u8; 32]> = Vec::new();
    for depth in 0..=session.public_retained().max_active_depth() {
        for r in session.public_retained().frontier_at_depth(depth) {
            frontier_digests.push(r.node_blake3);
        }
    }
    assert_eq!(frontier_digests.len(), 2);
    let reopen_board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FramePartition,
    )
    .expect("reopen board");
    let reopen_pub = PublicRetainedStore::new(
        0x0707,
        0x1122_3344,
        "MIT OR Apache-2.0",
        "retained-stats-reopen",
        cfg,
    )
    .expect("reopen pub");
    let mut reopened = ShadowRetainedSession::new(reopen_board, reopen_pub, None);
    let reopened_scopes = reopened
        .reopen_public_retained_from_digests(
            &frontier_digests,
            &store,
            &BaseArtifactPolicy::RequireContentHash,
            &backend,
            &backend,
        )
        .expect("reopen digests");
    // Scope 10 is in cold leaf 1 (surviving), scope 20 was revoked at seq 50, scope 30 is in the
    // un-flushed active leaf -> 1 surviving cold active constraint scope after cold reopen.
    assert_eq!(reopened_scopes, 1);
    let reopened_stats = reopened.public_retained_stats();
    assert_eq!(reopened_stats.total_nodes_stored, 22);
    assert_eq!(reopened_stats.cold_leaf_count, 17);
    assert_eq!(reopened_stats.folded_rollup_nodes, 5);
    assert_eq!(reopened_stats.active_leaf_records, 0);
    assert_eq!(reopened_stats.total_records_appended, 68);
    assert_eq!(reopened_stats.frontier_ref_count, 2);
    assert_eq!(reopened_stats.max_active_depth, 2);
    assert_eq!(reopened_stats.active_constraint_scopes, 1);
}

#[cfg(feature = "native")]
#[test]
fn native_host_telemetry_probe_is_panic_free_and_composable_with_override() {
    use liminika_kit::NativeHostTelemetry;

    let native = NativeHostTelemetry::new();
    let sample = native.sample_host_resources();
    assert!(sample.validate().is_ok());
    if let Some(total) = sample.host_memory.total_mib {
        assert!(total > 0);
        if let Some(avail) = sample.host_memory.available_mib {
            assert!(avail <= total);
        }
    }
    if let Some(total) = sample.device_memory.total_mib {
        assert!(total > 0);
        if let Some(free) = sample.device_memory.free_mib {
            assert!(free <= total);
            let hr = sample.device_mem_headroom_q7().expect("derived headroom");
            assert!(hr <= 128);
        }
    }
    #[cfg(windows)]
    assert_eq!(sample.host_memory, HostMemorySample::UNOBSERVED);

    let axis = native.sample_public_host_axis();
    assert!(axis.validate().is_ok());

    // 1. Deterministic override composition (zero live-probe volatility): verifies exact
    // device-memory preservation when overlaying an external host memory sample.
    let ram_override = HostMemorySample::new(Some(65_536), Some(40_960)).expect("ram override");
    let static_base = StaticHostTelemetry::new(sample).expect("validated sample");
    let static_merged = OverrideHostTelemetry::wrap(static_base)
        .with_host_memory(ram_override)
        .sample_host_resources();
    assert_eq!(static_merged.host_memory, ram_override);
    assert_eq!(static_merged.device_memory, sample.device_memory);

    // 2. Live override composition over NativeHostTelemetry: verifies panic-free execution,
    // invariant validity, host memory replacement, and static total device memory consistency
    // without asserting bit-equality on volatile free device memory across back-to-back probes.
    let wrapped = OverrideHostTelemetry::wrap(native).with_host_memory(ram_override);
    let merged = wrapped.sample_host_resources();
    assert!(merged.validate().is_ok());
    assert_eq!(merged.host_memory, ram_override);
    if sample.device_memory.total_mib.is_some() && merged.device_memory.total_mib.is_some() {
        assert_eq!(
            merged.device_memory.total_mib,
            sample.device_memory.total_mib
        );
    }
}

#[cfg(feature = "llm")]
#[test]
fn unified_llama_turn_telemetry_emits_4d_retained_stats_and_null_when_unobserved() {
    use std::collections::VecDeque;

    use liminika_kit::{
        EvaluationTier, ShadowLlamaCallContext, ShadowLlamaTurnInput, UnifiedLlamaTurnTelemetry,
        execute_shadow_llama_public_retained_turn, format_unified_llama_turn_ndjson,
    };
    use liminika_llama::{
        LlamaClientError, LlamaSidecarClient, LoopbackTarget, SidecarClientConfig, SsePostParams,
        StreamTransport, TransportTurnTiming,
    };
    use liminika_llm::confinement::PublicText;
    use liminika_llm::diagnostics::CoalescingEventRing;
    use liminika_llm::http::{StreamCompletionSummary, StreamControl};
    use liminika_llm::json_stream::TokenEvent;
    use liminika_runtime::{
        AgeEpochs, AxisId, EgressPermit, KernelInput, LACUNA_CODE_EXTERIOR, LoopbackCleanupPermit,
        LoopbackEndpoint, PortObservation, Q7_MAX, ScopeFrame, ScopeMasks, StaticTelemetrySource,
        StepBudget, StepRequest,
    };

    struct OneShotMockTransport {
        responses: VecDeque<String>,
    }

    impl StreamTransport for OneShotMockTransport {
        fn execute_sse_post(
            &mut self,
            _params: SsePostParams<'_>,
            on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
        ) -> Result<TransportTurnTiming, LlamaClientError> {
            let text = self
                .responses
                .pop_front()
                .unwrap_or_else(|| "ok".to_string());
            let body_bytes = text.len();
            let mut ev = TokenEvent::default();
            ev.text = text;
            ev.id_slot = Some(0);
            let _ = on_event(ev)?;
            let mut done = TokenEvent::default();
            done.is_done_marker = true;
            done.id_slot = Some(0);
            let _ = on_event(done)?;
            Ok(TransportTurnTiming {
                stream: StreamCompletionSummary {
                    status: 200,
                    events_emitted: 1,
                    body_bytes,
                    aborted_early: false,
                    saw_terminal_marker: true,
                    observed_id_slot: Some(0),
                    id_slot_consistent: true,
                },
                ttft_ms: Some(2),
                mean_itl_ms: Some(1),
                elapsed_ms: 5,
            })
        }

        fn post_slot_erase(
            &mut self,
            _endpoint: LoopbackEndpoint,
            _slot_id: u32,
            _auth: Option<&liminika_llm::wire::ConfinedOutboundBearerToken>,
            _permit: LoopbackCleanupPermit,
        ) -> Result<u16, LlamaClientError> {
            Ok(200)
        }

        fn post_public_slot_erase(
            &mut self,
            _endpoint: LoopbackEndpoint,
            _slot_id: u32,
            _auth: Option<&liminika_llm::wire::ConfinedOutboundBearerToken>,
            _permit: EgressPermit,
        ) -> Result<u16, LlamaClientError> {
            Ok(200)
        }
    }
    let backend = WasmDeterministicCryptoBackend;
    let store = MemoryBlobStore::new();
    let nonces = CounterNonceSource::new(99);
    let mut raw_kek = [0x66u8; 32];
    let kek = SlotKek::from_bytes_zeroizing(&mut raw_kek).expect("kek");
    let cfg = RetainedStoreConfig {
        leaf_record_capacity: 4,
        max_expand_nodes_per_turn: 4,
        max_expand_bytes_per_turn: 64 * 1024,
        max_stored_nodes: 256,
    };

    let ast = parse_and_validate_lmnk("lmnk 1.0\nspace root {}\n").expect("ast");
    let bp = compile_spec_to_blueprint(
        &ast,
        "telemetry_retained_ndjson.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("bp");
    let mut mint_rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        WallClockSec::new(1_000),
    )
    .expect("mint rt");
    let node = *mint_rt.graph().node(SpaceId(0)).expect("root node");
    let mut k_in = KernelInput::empty();
    k_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b0111,
        read: 0b0111,
        write: 0b0111,
    });
    for obs in k_in.observations.iter_mut().take(3) {
        *obs = PortObservation {
            locality_sig: node.locality_sig_hint,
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
    let tel_src = StaticTelemetrySource::new([1_024, 1_024]);
    let mut budget = StepBudget::new(8);
    let mut step_out = mint_rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &k_in,
                query_sig: node.locality_sig_hint,
                telemetry: &tel_src,
                hop_budget: &mut budget,
                now_unix_sec: WallClockSec::new(1_001),
            },
            None,
        )
        .expect("mint step");
    let clearance = step_out
        .decision
        .junctions
        .primary_action_clearance
        .take()
        .expect("clearance");

    let board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FramePartition,
    )
    .expect("board");
    let pub_ret = PublicRetainedStore::new(
        0x0909,
        node.topology_crc32,
        "MIT OR Apache-2.0",
        "ndjson-retained-test",
        cfg,
    )
    .expect("pub ret");
    let conf_ret = ConfinedRetainedStore::new(0x0A0A, [0x99u8; 32], cfg).expect("conf ret");
    let mut session = ShadowRetainedSession::new(board, pub_ret, Some(conf_ret));

    // Append 16 records -> 4 leaves -> 1 depth-1 rollup (5 total stored nodes, max_depth = 1).
    for seq in 1..=16u64 {
        let (scope, kind, body) = if seq == 1 {
            (7u64, RetainedRecordKind::Constraint, "keep_rule_7")
        } else {
            (0u64, RetainedRecordKind::Fact, "neutral_fact")
        };
        let _ = session
            .append_public_retained_record(
                RetainedRecordInput {
                    span_id: seq,
                    epoch: seq,
                    scope_key: scope,
                    generation: 1,
                    kind,
                    payload: body.as_bytes(),
                },
                &store,
                &backend,
                None,
            )
            .expect("append");
    }

    let exp = session
        .expand_public_retained_autonomous(
            2,
            false,
            &store,
            &BaseArtifactPolicy::RequireContentHash,
            &backend,
            &backend,
        )
        .expect("expand");
    let stats_before_confined = session
        .public_retained_stats()
        .with_public_expansion(&exp, exp.slots.len());

    let mut client = LlamaSidecarClient::new(
        OneShotMockTransport {
            responses: VecDeque::from(["grounded".to_string()]),
        },
        SidecarClientConfig::new(AxisId::new(0).expect("axis")),
    );
    let mut llm_sink = CoalescingEventRing::<32>::new();
    let mut turn_in = ShadowLlamaTurnInput::new_chat(
        LoopbackTarget::ipv4_loopback(8080).expect("target"),
        PublicText::new("local"),
        PublicText::new("check retained stats"),
    );
    turn_in.ablation_stage = Some(ShadowAblationStage::FramePartition);
    turn_in.retained_slots = exp.slots.clone();
    let outcome = execute_shadow_llama_public_retained_turn(
        &mut session,
        &mut client,
        None,
        &turn_in,
        ShadowLlamaCallContext {
            provider: &NullContextProvider,
            clearance,
            topology_crc32: node.topology_crc32,
        },
        &mut llm_sink,
    )
    .expect("public turn");

    // 1. Omitted retained_stats renders explicit null on every retained_* key.
    let without_stats = format_unified_llama_turn_ndjson(
        &UnifiedLlamaTurnTelemetry::new(&outcome).with_evaluation_tier(EvaluationTier::BaseVanilla),
    );
    assert!(without_stats.contains("\"retained_total_nodes_stored\":null"));
    assert!(without_stats.contains("\"retained_cold_leaf_count\":null"));
    assert!(without_stats.contains("\"retained_folded_rollup_nodes\":null"));
    assert!(without_stats.contains("\"retained_max_active_depth\":null"));
    assert!(without_stats.contains("\"retained_turn_admitted_slots\":null"));

    // 2. Populated retained_stats renders exact 4^d counters.
    let with_stats = format_unified_llama_turn_ndjson(
        &UnifiedLlamaTurnTelemetry::new(&outcome)
            .with_evaluation_tier(EvaluationTier::BaseVanilla)
            .with_retained_stats(&stats_before_confined),
    );
    assert!(with_stats.contains("\"retained_total_nodes_stored\":5"));
    assert!(with_stats.contains("\"retained_cold_leaf_count\":4"));
    assert!(with_stats.contains("\"retained_folded_rollup_nodes\":1"));
    assert!(with_stats.contains("\"retained_active_leaf_records\":0"));
    assert!(with_stats.contains("\"retained_total_records_appended\":16"));
    assert!(with_stats.contains("\"retained_frontier_ref_count\":1"));
    assert!(with_stats.contains("\"retained_max_active_depth\":1"));
    assert!(with_stats.contains("\"retained_active_constraint_scopes\":1"));
    assert!(with_stats.contains("\"retained_turn_expanded_nodes\":2"));
    assert!(with_stats.contains("\"retained_turn_admitted_slots\":8"));
    assert!(with_stats.contains("\"retained_turn_filtered_out_records\":0"));

    // 3. INV-09: adding confined nodes leaves public retained telemetry bit-for-bit identical.
    for i in 1..=8u64 {
        let _ = session
            .append_confined_retained_record(
                RetainedRecordInput {
                    span_id: 500 + i,
                    epoch: 500 + i,
                    scope_key: 55,
                    generation: i,
                    kind: RetainedRecordKind::Constraint,
                    payload: b"secret_confined_payload",
                },
                &store,
                &kek,
                &backend,
                &backend,
                &nonces,
            )
            .expect("append confined");
    }
    let stats_after_confined = session
        .public_retained_stats()
        .with_public_expansion(&exp, stats_before_confined.turn_admitted_slots as usize);
    let with_stats_after = format_unified_llama_turn_ndjson(
        &UnifiedLlamaTurnTelemetry::new(&outcome)
            .with_evaluation_tier(EvaluationTier::BaseVanilla)
            .with_retained_stats(&stats_after_confined),
    );
    assert_eq!(with_stats_after, with_stats);
}
