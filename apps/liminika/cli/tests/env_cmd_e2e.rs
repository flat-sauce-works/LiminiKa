// name: apps/liminika/cli/tests/env_cmd_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! End-to-end process tests for `liminika env [--config <path>] [--home-dir <path>] [--json]`.

use std::collections::hash_map::RandomState;
use std::fs;
use std::hash::BuildHasher as _;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use liminika_runtime::find_host_path_fragment;

static SEQ: AtomicU64 = AtomicU64::new(0);

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_liminika")
}

fn fresh_dir(label: &str) -> PathBuf {
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let salt = RandomState::new().hash_one((pid, seq, std::thread::current().id(), label));
    let dir = std::env::temp_dir().join(format!("liminika_env_e2e_{label}_{pid}_{seq}_{salt:x}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn base_cmd() -> Command {
    let mut cmd = Command::new(bin_path());
    cmd.env_clear();
    #[cfg(windows)]
    {
        for key in ["SystemRoot", "WINDIR", "PATH"] {
            if let Some(val) = std::env::var_os(key) {
                cmd.env(key, val);
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Some(val) = std::env::var_os("PATH") {
            cmd.env("PATH", val);
        }
    }
    cmd
}

fn assert_code(label: &str, out: &Output, expected: i32) {
    assert_eq!(
        out.status.code(),
        Some(expected),
        "{label} expected exit {expected}, got {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
fn liminika_env_self_contained_home_single_conf_and_secret_rejection() {
    let root = fresh_dir("main");
    let home = root.join("secret_host_workspace");
    let data = root.join("data_store");
    let state = root.join("state_store");
    fs::create_dir_all(&home).expect("create home");
    fs::create_dir_all(&data).expect("create data");
    fs::create_dir_all(&state).expect("create state");

    // 1. Self-contained LMNK_HOME (zero HOME / LOCALAPPDATA) + LMNK_DIFF_SEED non-collision.
    let out_json = base_cmd()
        .env("LMNK_HOME", &home)
        .env("LMNK_DIFF_SEED", "777")
        .args(["env", "--json"])
        .output()
        .expect("run liminika env --json");
    assert_code("env --json self-contained", &out_json, 0);
    let stdout = String::from_utf8(out_json.stdout).expect("utf8 stdout");
    assert!(stdout.contains("\"ok\":true"));
    assert!(stdout.contains("\"command\":\"env\""));
    assert!(stdout.contains("\"origin\":\"derived_from_home\""));
    assert!(stdout.contains("\"<config_file>\""));
    assert!(stdout.contains("\"<dir>\""));
    assert!(stdout.contains("\"LMNK_DIFF_SEED\""));
    assert!(!stdout.contains("777"));
    assert!(!stdout.contains("secret_host_workspace"));
    assert!(find_host_path_fragment(&stdout).is_none());

    // 2. Single lmnk.conf containing Layer 2 keys succeeds cleanly in liminika env (0-LLM CLI).
    let conf = home.join("lmnk.conf");
    let model_file = root.join("sample.bin");
    let engine_file = root.join("engine.bin");
    fs::write(&model_file, b"m").expect("write model stub");
    fs::write(&engine_file, b"e").expect("write engine stub");
    fs::write(
        &conf,
        format!(
            "format_version = 1\n\
             data_dir = {}\n\
             state_dir = {}\n\
             models_dir = {}\n\
             model_path = {}\n\
             inference_bin = {}\n",
            data.to_str().expect("utf8"),
            state.to_str().expect("utf8"),
            data.to_str().expect("utf8"),
            model_file.to_str().expect("utf8"),
            engine_file.to_str().expect("utf8"),
        ),
    )
    .expect("write lmnk.conf");

    let out_conf = base_cmd()
        .current_dir(&home)
        .args(["env", "--config", "lmnk.conf", "--json"])
        .output()
        .expect("run liminika env --config relative");
    assert_code("env --config relative with Layer 2 keys", &out_conf, 0);
    let conf_stdout = String::from_utf8(out_conf.stdout).expect("utf8");
    assert!(conf_stdout.contains("\"origin\":\"cli\""));
    assert!(conf_stdout.contains("\"exists\":true"));
    assert!(!conf_stdout.contains("secret_host_workspace"));
    assert!(find_host_path_fragment(&conf_stdout).is_none());

    // 3. Relative CLI path with `..` fails closed (exit 3).
    let out_parent = base_cmd()
        .current_dir(&home)
        .args(["env", "--config", "sub/../lmnk.conf", "--json"])
        .output()
        .expect("run liminika env --config with ..");
    assert_code("env --config parent traversal rejected", &out_parent, 3);

    // 3b. Typo key inside lmnk.conf fails closed (exit 3).
    let bad_conf = home.join("bad.conf");
    fs::write(&bad_conf, "format_version = 1\ntypo_dir = /opt/x\n").expect("write bad.conf");
    let out_typo = base_cmd()
        .current_dir(&home)
        .args(["env", "--config", "bad.conf", "--json"])
        .output()
        .expect("run liminika env --config bad.conf");
    assert_code("env --config typo key rejected", &out_typo, 3);

    // 4. Secret key LMNK_API_KEY fails closed with non-zero exit (exit 3) and zero secret echo.
    let out_secret = base_cmd()
        .env("LMNK_HOME", &home)
        .env("LMNK_API_KEY", "SUPER_SECRET_VALUE_DO_NOT_ECHO")
        .args(["env", "--json"])
        .output()
        .expect("run liminika env with LMNK_API_KEY");
    assert_code("env LMNK_API_KEY rejected", &out_secret, 3);
    let sec_stdout = String::from_utf8_lossy(&out_secret.stdout);
    let sec_stderr = String::from_utf8_lossy(&out_secret.stderr);
    assert!(!sec_stdout.contains("SUPER_SECRET_VALUE_DO_NOT_ECHO"));
    assert!(!sec_stderr.contains("SUPER_SECRET_VALUE_DO_NOT_ECHO"));

    // 5. Text output mode emits redacted summary without host paths.
    let out_text = base_cmd()
        .env("LMNK_HOME", &home)
        .args(["env"])
        .output()
        .expect("run liminika env text");
    assert_code("env text", &out_text, 0);
    let text_stdout = String::from_utf8(out_text.stdout).expect("utf8");
    assert!(text_stdout.contains("ENVIRONMENT platform="));
    assert!(!text_stdout.contains("secret_host_workspace"));
    assert!(find_host_path_fragment(&text_stdout).is_none());

    // 6. Backward-compatible `run_cli_args` entrypoint remains live and functional.
    let mut ver_out = Vec::new();
    liminika_cli::run_cli_args(["--version"], &mut ver_out).expect("run_cli_args --version");
    assert!(
        String::from_utf8(ver_out)
            .expect("utf8")
            .starts_with("liminika ")
    );

    let _ = fs::remove_dir_all(&root);
}
