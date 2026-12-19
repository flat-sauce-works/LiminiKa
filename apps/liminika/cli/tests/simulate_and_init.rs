// name: apps/liminika/cli/tests/simulate_and_init.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! End-to-end tests for `liminika init`, `liminika verify --simulate [--steps N] [--json]`,
//! bounded `ddmin` counterexample shrinking, and `.lmnkp` public-seal verification.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use liminika_cli::{
    SimEvent, SimEventKind, SimulationViolationKind, ddmin_minimize, format_simulation_report_json,
    format_simulation_report_text, simulate_blueprint_events, simulate_lmnk_source,
    verify_lmnkp_public_seal_bytes,
};
use liminika_platform_crypto::{AuditedCryptoProvider, pack_lmnk_bytes_to_lmnkp};
use liminika_runtime::{
    HashAlgorithm, IntegrityPolicy, LMNKP_ENTRY_MANIFEST, LMNKP_ENTRY_SOURCE, LmnkPackageBuilder,
    compile_lmnk_source_to_graph, compile_spec_to_blueprint, default_runtime_bounds,
    default_runtime_residual,
};
use liminika_spec::parse_and_validate_lmnk;

static SIM_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_liminika")
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
        .expect("apps/liminika/cli resides three levels below workspace root")
        .to_path_buf()
}

fn fresh_temp_dir(label: &str) -> PathBuf {
    let seq = SIM_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("liminika_cli_sim_{label}_{pid}_{seq}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn run_bin(args: &[&str]) -> Output {
    Command::new(bin_path())
        .args(args)
        .output()
        .expect("spawn liminika binary")
}

#[test]
fn cli_init_pack_and_verify_simulate_e2e_text_and_json() {
    let tmp = fresh_temp_dir("init_sim");
    let starter = tmp.join("my_agent.lmnk");
    let pkg = tmp.join("my_agent.lmnkp");

    // 1. `liminika init` creates a valid starter .lmnk and refuses overwrite without --force.
    let init_ok = run_bin(&["init", starter.to_str().unwrap()]);
    assert!(
        init_ok.status.success(),
        "init failed: {}",
        String::from_utf8_lossy(&init_ok.stderr)
    );
    let init_out = String::from_utf8(init_ok.stdout).unwrap();
    assert!(init_out.contains("INITIALIZED "));
    assert!(init_out.contains("spaces=3"));

    let init_refuse = run_bin(&["init", starter.to_str().unwrap()]);
    assert!(
        !init_refuse.status.success(),
        "init without --force must refuse overwriting existing file"
    );

    let init_force = run_bin(&["init", starter.to_str().unwrap(), "--force"]);
    assert!(
        init_force.status.success(),
        "init --force failed: {}",
        String::from_utf8_lossy(&init_force.stderr)
    );

    // 2. `liminika verify <starter.lmnk> --simulate` passes in text and JSON modes.
    let sim_txt = run_bin(&[
        "verify",
        starter.to_str().unwrap(),
        "--simulate",
        "--steps",
        "24",
    ]);
    assert!(
        sim_txt.status.success(),
        "verify --simulate on starter.lmnk failed: {}",
        String::from_utf8_lossy(&sim_txt.stderr)
    );
    let txt_out = String::from_utf8(sim_txt.stdout).unwrap();
    assert!(txt_out.contains("SIM_PASS "));
    assert!(txt_out.contains("spaces=3 (public=2 local=1)"));
    assert!(txt_out.contains("overlay_probes="));

    let sim_json = run_bin(&[
        "verify",
        starter.to_str().unwrap(),
        "--simulate",
        "--steps",
        "20",
        "--json",
    ]);
    assert!(
        sim_json.status.success(),
        "verify --simulate --json on starter.lmnk failed: {}",
        String::from_utf8_lossy(&sim_json.stderr)
    );
    let json_out = String::from_utf8(sim_json.stdout).unwrap();
    assert!(json_out.contains("\"passed\": true"));
    assert!(json_out.contains("\"public_spaces\": 2"));
    assert!(json_out.contains("\"local_spaces\": 1"));
    assert!(json_out.contains("\"minimal_counterexample\": []"));

    // 3. Pack starter with --detach-local and verify .lmnkp with --simulate (public seal + sim).
    let pack = run_bin(&[
        "pack",
        starter.to_str().unwrap(),
        "--out",
        pkg.to_str().unwrap(),
        "--detach-local",
    ]);
    assert!(
        pack.status.success(),
        "pack --detach-local failed: {}",
        String::from_utf8_lossy(&pack.stderr)
    );

    let pkg_sim = run_bin(&["verify", pkg.to_str().unwrap(), "--simulate", "--json"]);
    assert!(
        pkg_sim.status.success(),
        "verify --simulate on .lmnkp failed: {}",
        String::from_utf8_lossy(&pkg_sim.stderr)
    );
    let pkg_json = String::from_utf8(pkg_sim.stdout).unwrap();
    assert!(pkg_json.contains("\"passed\": true"));
    assert!(pkg_json.contains("\"local_spaces\": 0"));
    assert!(pkg_json.contains("\"public_seal\": {"));
    assert!(pkg_json.contains("\"violation\": null"));

    // 4. All repository example .lmnk blueprints pass bounded simulation cleanly.
    let root = repo_root();
    for rel in [
        "examples/spec/composite_demo.lmnk",
        "examples/spec/dialogue_space.lmnk",
        "examples/spec/hierarchy_timescale.lmnk",
    ] {
        let p = root.join(rel);
        let res = run_bin(&["verify", p.to_str().unwrap(), "--simulate", "--steps", "20"]);
        assert!(
            res.status.success(),
            "verify --simulate failed for {rel}: stdout={} stderr={}",
            String::from_utf8_lossy(&res.stdout),
            String::from_utf8_lossy(&res.stderr)
        );
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_verify_simulate_ddmin_shrinks_real_unfold_fault_to_minimal_counterexample() {
    let tmp = fresh_temp_dir("ddmin_fault");
    let fault_lmnk = tmp.join("unfold_fault.lmnk");

    // Parent has 4 ports (egress_sink at slot 2) and allow_unfold = true.
    // Resonant child shares sig_hint = 0x10203040 with parent, but has only 2 ports.
    // When parent executes a PublicEgress or SecretEgressProbe (write_mask = 0b0100), unfolding
    // forwards bit 2 to the 2-port child, which fails closed with PULSE_FLAG_FAULT.
    let faulty_spec = "// name: unfold_fault.lmnk\n\
// SPDX-License-Identifier: MIT OR Apache-2.0\n\
\n\
space parent_hub {\n\
    role = anchor\n\
    allow_bypass = true\n\
    allow_unfold = true\n\
    sig_hint = 0x10203040\n\
\n\
    port p0 { slot = 0 role = anchor tags = pinned_guard restrict = pinned }\n\
    port p1 { slot = 1 role = subspace }\n\
    port p2 { slot = 2 role = subspace tags = egress_sink }\n\
    port p3 { slot = 3 role = subspace }\n\
\n\
    lane egress_lane {\n\
        ports = p0 | p1 | p2\n\
        required = p0\n\
        bypass_ok = true\n\
        egress_path = true\n\
    }\n\
\n\
    space narrow_child {\n\
        parent_port = p1\n\
        role = subspace | temporal\n\
        allow_bypass = true\n\
        sig_hint = 0x10203040\n\
    }\n\
}\n";
    fs::write(&fault_lmnk, faulty_spec).expect("write faulty lmnk");

    // 1. CLI binary returns non-zero exit code and emits shrunk JSON counterexample.
    let res = run_bin(&[
        "verify",
        fault_lmnk.to_str().unwrap(),
        "--simulate",
        "--steps",
        "16",
        "--json",
    ]);
    assert_eq!(
        res.status.code(),
        Some(3),
        "verify --simulate MUST fail with exit code 3 on resonant narrower child scope fault"
    );
    let stdout = String::from_utf8(res.stdout).unwrap();
    assert!(stdout.contains("\"passed\": false"));
    assert!(stdout.contains("\"kind\": \"kernel_fault\""));
    assert!(stdout.contains("\"original_trace_len\": 16"));

    // 2. Library-level verification proves ddmin strictly shrinks 16 -> 1 and minimal reproduces.
    let report = simulate_lmnk_source(faulty_spec, "unfold_fault.lmnk", 16).expect("compile");
    assert!(!report.passed);
    assert_eq!(report.original_trace_len, 16);
    assert_eq!(
        report.violation.as_ref().map(|v| v.kind),
        Some(SimulationViolationKind::KernelFault)
    );
    assert!(
        !report.minimal_counterexample.is_empty()
            && report.minimal_counterexample.len() < report.original_trace_len,
        "ddmin must strictly shrink failing trace ({} -> {})",
        report.original_trace_len,
        report.minimal_counterexample.len()
    );
    assert_eq!(report.minimal_counterexample.len(), 1);
    assert!(report.ddmin_evaluations > 0);

    // Re-executing the shrunk 1-event counterexample reproduces the exact KernelFault.
    let doc = parse_and_validate_lmnk(faulty_spec).unwrap();
    let bp = compile_spec_to_blueprint(
        &doc,
        "unfold_fault.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .unwrap();
    let repro = simulate_blueprint_events(&bp, &report.minimal_counterexample).unwrap();
    assert!(!repro.passed);
    assert_eq!(
        repro.violation.as_ref().map(|v| v.kind),
        Some(SimulationViolationKind::KernelFault)
    );

    // Verify both text and JSON formatters render counterexamples cleanly.
    let txt = format_simulation_report_text("unfold_fault.lmnk", &report);
    assert!(txt.contains("SIM_FAIL"));
    assert!(txt.contains("counterexample step="));
    let js = format_simulation_report_json("unfold_fault.lmnk", &report);
    assert!(js.contains("\"minimal_counterexample\": ["));

    // 3. Direct compound-fault ddmin proof: 24-element trace requiring BOTH index 7 and index 19
    //    shrinks deterministically to exact length 2.
    let trace: Vec<SimEvent> = (0..24)
        .map(|i| SimEvent {
            step_index: i,
            space_index: i % 3,
            kind: SimEventKind::PublicNominal,
            conflict_q7: 0,
        })
        .collect();
    let (shrunk, evals) = ddmin_minimize(&trace, 256, |sub| {
        sub.iter().any(|e| e.step_index == 7) && sub.iter().any(|e| e.step_index == 19)
    });
    assert!(evals > 0);
    assert_eq!(shrunk.len(), 2);
    assert_eq!(shrunk[0].step_index, 7);
    assert_eq!(shrunk[1].step_index, 19);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn lmnkp_public_seal_rejects_host_path_fragment_and_passes_clean_package() {
    let tmp = fresh_temp_dir("public_seal");
    let clean_spec = "// name: clean.lmnk\n// SPDX-License-Identifier: MIT OR Apache-2.0\n\
                      space pub_root { role = anchor allow_bypass = true }\n";

    // Positive control: clean in-memory packed .lmnkp passes public seal cleanly.
    let clean_bytes = pack_lmnk_bytes_to_lmnkp(clean_spec, &[], false, HashAlgorithm::Blake3, None)
        .expect("pack clean bytes");
    let clean_seal =
        verify_lmnkp_public_seal_bytes(&clean_bytes, &IntegrityPolicy::RequireContentHash)
            .expect("verify clean bytes");
    assert!(clean_seal.passed);
    assert!(clean_seal.violation.is_none());
    assert!(clean_seal.checked_entries >= 3);

    // Negative control: contaminated .lmnkp carrying a host absolute path inside raw source.lmnk
    // comments passes raw ZIP/manifest/hash integrity but MUST be rejected by public-seal
    // verification & CLI.
    let tainted_spec = "// name: clean.lmnk\n\
                        // SPDX-License-Identifier: MIT OR Apache-2.0\n\
                        // leaked host hint: C:\\Users\\alice\\confined_private\n\
                        space pub_root { role = anchor allow_bypass = true }\n";
    let (_, _, clean_graph) = compile_lmnk_source_to_graph(
        tainted_spec,
        LMNKP_ENTRY_SOURCE,
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("compile tainted spec");
    let canonical_manifest = format!(
        "{{\n  \"format\": \"lmnkp\",\n  \"format_version\": 2,\n  \
         \"public_base_crc32\": \"0x{:08x}\",\n  \"space_count\": 1,\n  \
         \"resource_count\": 0,\n  \"hash_algorithm\": \"blake3\",\n  \
         \"source_entry\": \"source.lmnk\"\n}}\n",
        clean_graph.public_base_crc32(),
    );
    let mut builder = LmnkPackageBuilder::new();
    builder
        .add_entry(LMNKP_ENTRY_MANIFEST, canonical_manifest.into_bytes(), false)
        .expect("add manifest");
    builder
        .add_entry(LMNKP_ENTRY_SOURCE, tainted_spec.as_bytes().to_vec(), false)
        .expect("add source");
    let tainted_bytes = builder
        .build_sealed_with_port(HashAlgorithm::Blake3, &AuditedCryptoProvider, None)
        .expect("build tainted package");

    let tainted_seal =
        verify_lmnkp_public_seal_bytes(&tainted_bytes, &IntegrityPolicy::RequireContentHash)
            .expect("package integrity ok before seal");
    assert!(!tainted_seal.passed);
    assert!(
        tainted_seal
            .violation
            .as_deref()
            .is_some_and(|v| v.contains("host path fragment"))
    );

    let tainted_path = tmp.join("tainted_seal.lmnkp");
    fs::write(&tainted_path, &tainted_bytes).expect("write tainted pkg");
    let cli_res = run_bin(&[
        "verify",
        tainted_path.to_str().unwrap(),
        "--simulate",
        "--json",
    ]);
    assert_eq!(
        cli_res.status.code(),
        Some(3),
        "CLI verify --simulate MUST reject .lmnkp failing public seal with exit code 3"
    );
    let cli_json = String::from_utf8(cli_res.stdout).unwrap();
    assert!(cli_json.contains("\"passed\": false"));
    assert!(cli_json.contains("\"kind\": \"public_seal_contamination\""));

    // 3. Entry-name whitelist rejects arbitrary unpermitted entries in a public .lmnkp.
    let (_, _, pub_graph) = compile_lmnk_source_to_graph(
        clean_spec,
        LMNKP_ENTRY_SOURCE,
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("compile clean spec");
    let clean_manifest = format!(
        "{{\n  \"format\": \"lmnkp\",\n  \"format_version\": 2,\n  \
         \"public_base_crc32\": \"0x{:08x}\",\n  \"space_count\": 1,\n  \
         \"resource_count\": 0,\n  \"hash_algorithm\": \"blake3\",\n  \
         \"source_entry\": \"source.lmnk\"\n}}\n",
        pub_graph.public_base_crc32(),
    );
    let mut extra_builder = LmnkPackageBuilder::new();
    extra_builder
        .add_entry(
            LMNKP_ENTRY_MANIFEST,
            clean_manifest.as_bytes().to_vec(),
            false,
        )
        .expect("manifest");
    extra_builder
        .add_entry(LMNKP_ENTRY_SOURCE, clean_spec.as_bytes().to_vec(), false)
        .expect("source");
    extra_builder
        .add_entry("notes/extra_blob.txt", b"unexpected".to_vec(), false)
        .expect("extra entry");
    let extra_bytes = extra_builder
        .build_sealed_with_port(HashAlgorithm::Blake3, &AuditedCryptoProvider, None)
        .expect("build extra pkg");
    let extra_res =
        verify_lmnkp_public_seal_bytes(&extra_bytes, &IntegrityPolicy::RequireContentHash);
    assert!(
        extra_res.is_err() || !extra_res.as_ref().unwrap().passed,
        "undeclared surplus entry must fail package/public-seal verification"
    );

    // 4. Case-insensitive Windows drive, UNC, and Unix root host path fragments are all rejected.
    for frag in [
        "c:\\users\\bob\\confined",
        "\\\\fileserver\\share\\secret",
        "/etc/passwd",
        "/var/private/state",
    ] {
        let spec = format!(
            "// name: clean.lmnk\n// SPDX-License-Identifier: MIT OR Apache-2.0\n\
             // hint: {frag}\nspace pub_root {{ role = anchor allow_bypass = true }}\n"
        );
        let mut b = LmnkPackageBuilder::new();
        b.add_entry(
            LMNKP_ENTRY_MANIFEST,
            clean_manifest.as_bytes().to_vec(),
            false,
        )
        .expect("manifest");
        b.add_entry(LMNKP_ENTRY_SOURCE, spec.into_bytes(), false)
            .expect("source");
        let pkg = b
            .build_sealed_with_port(HashAlgorithm::Blake3, &AuditedCryptoProvider, None)
            .expect("build");
        let seal = verify_lmnkp_public_seal_bytes(&pkg, &IntegrityPolicy::RequireContentHash)
            .expect("seal check");
        assert!(
            !seal.passed,
            "host path fragment `{frag}` must fail public seal"
        );
    }

    // 5. Manifest carrying confidential marker (`"secret"` / `"no_egress"`) is rejected.
    let secret_manifest = format!(
        "{{\n  \"format\": \"lmnkp\",\n  \"format_version\": 2,\n  \
         \"public_base_crc32\": \"0x{:08x}\",\n  \"space_count\": 1,\n  \
         \"resource_count\": 0,\n  \"hash_algorithm\": \"blake3\",\n  \
         \"source_entry\": \"source.lmnk\",\n  \"tag\": \"secret\"\n}}\n",
        pub_graph.public_base_crc32(),
    );
    let mut m_builder = LmnkPackageBuilder::new();
    m_builder
        .add_entry(LMNKP_ENTRY_MANIFEST, secret_manifest.into_bytes(), false)
        .expect("manifest");
    m_builder
        .add_entry(LMNKP_ENTRY_SOURCE, clean_spec.as_bytes().to_vec(), false)
        .expect("source");
    let m_pkg = m_builder
        .build_sealed_with_port(HashAlgorithm::Blake3, &AuditedCryptoProvider, None)
        .expect("build");
    let m_res = verify_lmnkp_public_seal_bytes(&m_pkg, &IntegrityPolicy::RequireContentHash);
    assert!(
        m_res.is_err() || !m_res.as_ref().unwrap().passed,
        "manifest carrying confidential marker must fail verification"
    );

    let _ = fs::remove_dir_all(&tmp);
}
