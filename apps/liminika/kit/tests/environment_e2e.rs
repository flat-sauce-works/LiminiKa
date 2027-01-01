// name: apps/liminika/kit/tests/environment_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! End-to-end and cross-OS matrix verification for [`liminika_kit::environment`].
//!
//! Covers Layer 1 (`BaseEnvironment`) and Layer 2 (`InferenceEnvironment`), 3-OS host path syntax
//! validation and OS defaults, `LMNK_HOME` isolation, minimal containers without OS base vars,
//! single `lmnk.conf` compatibility across profiles, secret-key rejection, `LMNK_DIFF_SEED`
//! non-collision, `unknown_env_keys`, two-tier symlink policy, exhaustive `EnvironmentError`
//! variant firing, and PII-zero `RedactedEnvironmentView` serialization.

use liminika_kit::{
    ENVIRONMENT_CONFIG_FILENAME, ENVIRONMENT_CONFIG_FORMAT_VERSION, EnvironmentCliOverrides,
    EnvironmentError, EnvironmentSlot, EnvironmentSnapshot, HostPlatform, KitError,
    LMNK_ENV_PREFIX, MAX_ENVIRONMENT_CONFIG_BYTES, MAX_HOST_PATH_BYTES, ValueOrigin,
    absolutize_cli_path, format_redacted_environment_json, format_redacted_environment_text,
    is_forbidden_secret_key, resolve_base_environment_in_memory, validate_host_path,
};
use liminika_runtime::{PathGuardError, PathSyntaxReason, find_host_path_fragment};

#[test]
fn three_os_defaults_and_syntax_parity_cover_windows_linux_and_macos() {
    assert_eq!(ENVIRONMENT_CONFIG_FORMAT_VERSION, 1);
    assert_eq!(ENVIRONMENT_CONFIG_FILENAME, "lmnk.conf");
    assert_eq!(LMNK_ENV_PREFIX, "LMNK_");

    // Windows OS defaults + long verbatim paths, spaces, Unicode, parens, `#`, trailing dir slash.
    let mut win_snap = EnvironmentSnapshot::empty(HostPlatform::Windows);
    win_snap.os_local_app_data = Some(r"C:\Users\dev\AppData\Local".to_string());
    let win_base =
        resolve_base_environment_in_memory(&win_snap, &EnvironmentCliOverrides::default(), None)
            .expect("windows default base");
    assert_eq!(
        win_base.config_path.path,
        r"C:\Users\dev\AppData\Local\LiminiKa\lmnk.conf"
    );
    assert_eq!(win_base.config_path.origin, ValueOrigin::OsDefault);
    assert!(win_base.home_dir.is_none());
    assert_eq!(
        win_base.data_dir.path,
        r"C:\Users\dev\AppData\Local\LiminiKa\data"
    );
    assert_eq!(
        win_base.state_dir.path,
        r"C:\Users\dev\AppData\Local\LiminiKa\state"
    );
    let win_view = win_base.redacted_view();
    let win_json = format_redacted_environment_json(&win_view);
    let win_text = format_redacted_environment_text(&win_view);
    assert!(find_host_path_fragment(&win_json).is_none());
    assert!(find_host_path_fragment(&win_text).is_none());
    assert!(win_json.contains("\"<config_file>\""));
    assert!(win_text.contains("ENVIRONMENT platform=windows"));

    for good_win_dir in [
        r"C:\",
        r"D:\models\",
        r"C:\Program Files (x86)\work#1\data",
        r"\\?\D:\long_root\sub_dir",
        "D:\\users\\\u{592A}\u{90CE}\\models\\",
    ] {
        assert_eq!(
            validate_host_path(
                good_win_dir,
                HostPlatform::Windows,
                EnvironmentSlot::DataDir
            ),
            Ok(()),
            "expected valid Windows dir: {good_win_dir}"
        );
    }
    assert!(matches!(
        validate_host_path(
            r"D:\models\",
            HostPlatform::Windows,
            EnvironmentSlot::ConfigPath
        ),
        Err(EnvironmentError::InvalidPath {
            slot: EnvironmentSlot::ConfigPath,
            reason: PathGuardError::MissingFileName,
        })
    ));

    // Linux XDG overrides vs HOME fallbacks.
    let mut linux_home_snap = EnvironmentSnapshot::empty(HostPlatform::Linux);
    linux_home_snap.os_home = Some("/home/builder".to_string());
    let linux_home = resolve_base_environment_in_memory(
        &linux_home_snap,
        &EnvironmentCliOverrides::default(),
        None,
    )
    .expect("linux HOME defaults");
    assert_eq!(
        linux_home.config_path.path,
        "/home/builder/.config/liminika/lmnk.conf"
    );
    assert_eq!(
        linux_home.data_dir.path,
        "/home/builder/.local/share/liminika"
    );
    assert_eq!(
        linux_home.state_dir.path,
        "/home/builder/.local/state/liminika"
    );

    let mut linux_xdg_snap = EnvironmentSnapshot::empty(HostPlatform::Linux);
    linux_xdg_snap.os_xdg_config_home = Some("/etc/xdg_custom".to_string());
    linux_xdg_snap.os_xdg_data_home = Some("/srv/xdg_data".to_string());
    linux_xdg_snap.os_xdg_state_home = Some("/var/xdg_state".to_string());
    let linux_xdg = resolve_base_environment_in_memory(
        &linux_xdg_snap,
        &EnvironmentCliOverrides::default(),
        None,
    )
    .expect("linux XDG defaults");
    assert_eq!(
        linux_xdg.config_path.path,
        "/etc/xdg_custom/liminika/lmnk.conf"
    );
    assert_eq!(linux_xdg.data_dir.path, "/srv/xdg_data/liminika");
    assert_eq!(linux_xdg.state_dir.path, "/var/xdg_state/liminika");

    // macOS defaults.
    let mut mac_snap = EnvironmentSnapshot::empty(HostPlatform::MacOs);
    mac_snap.os_home = Some("/Users/dev".to_string());
    let mac =
        resolve_base_environment_in_memory(&mac_snap, &EnvironmentCliOverrides::default(), None)
            .expect("macOS defaults");
    assert_eq!(
        mac.config_path.path,
        "/Users/dev/Library/Application Support/LiminiKa/lmnk.conf"
    );
    assert_eq!(
        mac.data_dir.path,
        "/Users/dev/Library/Application Support/LiminiKa/data"
    );
    assert_eq!(
        mac.state_dir.path,
        "/Users/dev/Library/Application Support/LiminiKa/state"
    );

    assert_eq!(
        validate_host_path("/srv/a/../b", HostPlatform::Linux, EnvironmentSlot::DataDir),
        Err(EnvironmentError::InvalidPath {
            slot: EnvironmentSlot::DataDir,
            reason: PathGuardError::DisallowedPathSyntax(PathSyntaxReason::ParentTraversalInRoot),
        })
    );

    // Reject hazards on all 3 platforms (UNC, device, drive-relative, `..`, reserved names, length).
    for (platform, bad) in [
        (HostPlatform::Windows, r"\\server\share\dir"),
        (HostPlatform::Windows, r"//server/share/dir"),
        (HostPlatform::Windows, r"\\.\C:\dir"),
        (HostPlatform::Windows, r"\\?\UNC\server\share\dir"),
        (HostPlatform::Windows, r"\\?\C:/dir"),
        (HostPlatform::Windows, r"\\?\C:\sub/dir"),
        (HostPlatform::Windows, r"C:relative\dir"),
        (HostPlatform::Windows, r"C:\a\..\b"),
        (HostPlatform::Windows, r"C:\a\CON\b"),
        (HostPlatform::Windows, r"C:\a\trailing."),
        (HostPlatform::Windows, "C:\\a\\bad\u{202E}dir"),
        (HostPlatform::Linux, "/srv/a/../b"),
        (HostPlatform::Linux, "/srv/./b"),
        (HostPlatform::Linux, "//server/share"),
        (HostPlatform::Linux, r"/srv/bad\slash"),
        (HostPlatform::MacOs, "/Users/dev/NUL"),
    ] {
        assert!(
            matches!(
                validate_host_path(bad, platform, EnvironmentSlot::DataDir),
                Err(EnvironmentError::InvalidPath { .. })
            ),
            "expected InvalidPath for ({platform:?}, {bad:?})"
        );
    }

    let oversize = format!("/{}", "a".repeat(MAX_HOST_PATH_BYTES + 1));
    assert!(matches!(
        validate_host_path(&oversize, HostPlatform::Linux, EnvironmentSlot::DataDir),
        Err(EnvironmentError::InvalidPath {
            reason: PathGuardError::LengthExceeded { .. },
            ..
        })
    ));

    // Relative paths fail closed with RelativePathNotAllowed.
    assert_eq!(
        validate_host_path(
            "relative/dir",
            HostPlatform::Linux,
            EnvironmentSlot::DataDir
        ),
        Err(EnvironmentError::RelativePathNotAllowed(
            EnvironmentSlot::DataDir
        ))
    );
    assert_eq!(
        validate_host_path(
            r"relative\dir",
            HostPlatform::Windows,
            EnvironmentSlot::DataDir
        ),
        Err(EnvironmentError::RelativePathNotAllowed(
            EnvironmentSlot::DataDir
        ))
    );
}

#[test]
fn home_isolation_minimal_container_precedence_and_secret_key_rules() {
    // Minimal container: ZERO HOME / LOCALAPPDATA / XDG_* -> OsDefault fails closed.
    let empty_linux = EnvironmentSnapshot::empty(HostPlatform::Linux);
    assert_eq!(
        resolve_base_environment_in_memory(&empty_linux, &EnvironmentCliOverrides::default(), None),
        Err(EnvironmentError::MissingOsBaseDir(
            EnvironmentSlot::ConfigPath
        ))
    );

    // Same minimal container succeeds when LMNK_HOME is set; config_path derives from LMNK_HOME.
    let mut home_snap = EnvironmentSnapshot::empty(HostPlatform::Linux);
    home_snap
        .lmnk_vars
        .push(("LMNK_HOME".to_string(), "/opt/isolated_home".to_string()));
    home_snap
        .lmnk_vars
        .push(("LMNK_DATA_DIR".to_string(), "/opt/env_data".to_string()));
    home_snap
        .lmnk_vars
        .push(("LMNK_DIFF_SEED".to_string(), "1337".to_string()));
    home_snap
        .lmnk_vars
        .push(("LMNK_CUSTOM_OPT".to_string(), "/opt/custom".to_string()));
    home_snap.lmnk_vars.push((
        "LMNK_FFI_LIB".to_string(),
        "/opt/ffi/libliminika_ffi.so".to_string(),
    ));
    home_snap.lmnk_vars.push((
        "LMNK_ABI_MANIFEST".to_string(),
        "/opt/ffi/abi_manifest.json".to_string(),
    ));
    // Layer 2 keys are recognized as known even when resolving Layer 1 only.
    home_snap
        .lmnk_vars
        .push(("LMNK_MODELS_DIR".to_string(), "/opt/models".to_string()));

    let cfg = b"format_version = 1\n\
                data_dir = /opt/cfg_data\n\
                state_dir = /opt/cfg_state\n\
                models_dir = /opt/cfg_models\n\
                model_path = /opt/cfg_models/a.gguf\n\
                inference_bin = /opt/bin/engine\n";
    let cli = EnvironmentCliOverrides {
        state_dir: Some("/opt/cli_state".to_string()),
        ..EnvironmentCliOverrides::default()
    };
    let resolved = resolve_base_environment_in_memory(&home_snap, &cli, Some(cfg))
        .expect("precedence Cli > Env > Config > DerivedFromHome");
    assert_eq!(resolved.config_path.path, "/opt/isolated_home/lmnk.conf");
    assert_eq!(resolved.config_path.origin, ValueOrigin::DerivedFromHome);
    assert_eq!(
        resolved.home_dir.as_ref().map(|e| e.origin),
        Some(ValueOrigin::Env)
    );
    assert_eq!(resolved.data_dir.path, "/opt/env_data");
    assert_eq!(resolved.data_dir.origin, ValueOrigin::Env);
    assert_eq!(resolved.state_dir.path, "/opt/cli_state");
    assert_eq!(resolved.state_dir.origin, ValueOrigin::Cli);
    assert_eq!(
        resolved.unknown_env_keys,
        vec![
            "LMNK_ABI_MANIFEST",
            "LMNK_CUSTOM_OPT",
            "LMNK_DIFF_SEED",
            "LMNK_FFI_LIB",
        ]
    );
    let home_redacted_json = format_redacted_environment_json(&resolved.redacted_view());
    assert!(home_redacted_json.contains("\"LMNK_FFI_LIB\""));
    assert!(home_redacted_json.contains("\"LMNK_ABI_MANIFEST\""));
    assert!(!home_redacted_json.contains("/opt/ffi/"));

    // Config `home_dir` single-pass (never re-reads config) and overrides OsDefault for data/state.
    let mut cfg_only_snap = EnvironmentSnapshot::empty(HostPlatform::Linux);
    cfg_only_snap.lmnk_vars.push((
        "LMNK_CONFIG".to_string(),
        "/opt/conf/custom.conf".to_string(),
    ));
    let single_pass_cfg = b"format_version = 1\nhome_dir = /opt/from_cfg_home\n";
    let sp = resolve_base_environment_in_memory(
        &cfg_only_snap,
        &EnvironmentCliOverrides::default(),
        Some(single_pass_cfg),
    )
    .expect("single-pass config home_dir in minimal container");
    assert_eq!(sp.config_path.path, "/opt/conf/custom.conf");
    assert_eq!(sp.config_path.origin, ValueOrigin::Env);
    assert_eq!(
        sp.home_dir.as_ref().map(|e| (e.path.as_str(), e.origin)),
        Some(("/opt/from_cfg_home", ValueOrigin::Config))
    );
    assert_eq!(sp.data_dir.path, "/opt/from_cfg_home/data");
    assert_eq!(sp.data_dir.origin, ValueOrigin::DerivedFromHome);

    // Secret-key patterns rejected across LMNK_* and lmnk.conf; non-secret LMNK_* keys allowed.
    assert!(!is_forbidden_secret_key("LMNK_DIFF_SEED"));
    assert!(!is_forbidden_secret_key("LMNK_FFI_LIB"));
    assert!(!is_forbidden_secret_key("LMNK_ABI_MANIFEST"));
    for secret_key in [
        "LMNK_API_KEY",
        "LMNK_AUTH_TOKEN",
        "LMNK_SHARED_SECRET",
        "LMNK_DB_PASSWORD",
        "LMNK_GATEWAY_BEARER",
        "LMNK_CLOUD_CREDENTIAL",
        "LMNK_SLOT_KEK",
        "LMNK_SEAL_DEK",
        "LMNK_SIGN_PRIVKEY",
        "LMNK_KEY_PASSPHRASE",
    ] {
        assert!(is_forbidden_secret_key(secret_key));
        let mut bad_snap = EnvironmentSnapshot::empty(HostPlatform::Linux);
        bad_snap
            .lmnk_vars
            .push(("LMNK_HOME".to_string(), "/opt/box".to_string()));
        bad_snap
            .lmnk_vars
            .push((secret_key.to_string(), "never_allow".to_string()));
        assert_eq!(
            resolve_base_environment_in_memory(
                &bad_snap,
                &EnvironmentCliOverrides::default(),
                None
            ),
            Err(EnvironmentError::ForbiddenSecretKey)
        );
    }

    // lmnk.conf failure matrix: BOM, oversize, missing format_version, config_path, unknown,
    // duplicate, empty, secret key, malformed line.
    let mut base_snap = EnvironmentSnapshot::empty(HostPlatform::Linux);
    base_snap
        .lmnk_vars
        .push(("LMNK_HOME".to_string(), "/opt/box".to_string()));

    let bom_cfg = b"\xEF\xBB\xBFformat_version = 1\n";
    assert_eq!(
        resolve_base_environment_in_memory(
            &base_snap,
            &EnvironmentCliOverrides::default(),
            Some(bom_cfg)
        ),
        Err(EnvironmentError::MalformedConfig { line: 1 })
    );
    let huge_cfg = vec![b'#'; MAX_ENVIRONMENT_CONFIG_BYTES + 1];
    assert_eq!(
        resolve_base_environment_in_memory(
            &base_snap,
            &EnvironmentCliOverrides::default(),
            Some(&huge_cfg)
        ),
        Err(EnvironmentError::ConfigLimitExceeded)
    );
    assert_eq!(
        resolve_base_environment_in_memory(
            &base_snap,
            &EnvironmentCliOverrides::default(),
            Some(b"data_dir = /opt/d\n")
        ),
        Err(EnvironmentError::UnsupportedFormatVersion)
    );
    assert_eq!(
        resolve_base_environment_in_memory(
            &base_snap,
            &EnvironmentCliOverrides::default(),
            Some(b"format_version = 2\n")
        ),
        Err(EnvironmentError::UnsupportedFormatVersion)
    );
    for non_canonical in [
        b"format_version = +1\n".as_slice(),
        b"format_version = 0001\n",
    ] {
        assert_eq!(
            resolve_base_environment_in_memory(
                &base_snap,
                &EnvironmentCliOverrides::default(),
                Some(non_canonical)
            ),
            Err(EnvironmentError::UnsupportedFormatVersion)
        );
    }
    assert_eq!(
        resolve_base_environment_in_memory(
            &base_snap,
            &EnvironmentCliOverrides::default(),
            Some(b"format_version = 1\nconfig_path = /opt/other.conf\n")
        ),
        Err(EnvironmentError::UnknownConfigKey { line: 2 })
    );
    assert_eq!(
        resolve_base_environment_in_memory(
            &base_snap,
            &EnvironmentCliOverrides::default(),
            Some(b"format_version = 1\ntypo_dir = /opt/x\n")
        ),
        Err(EnvironmentError::UnknownConfigKey { line: 2 })
    );
    assert_eq!(
        resolve_base_environment_in_memory(
            &base_snap,
            &EnvironmentCliOverrides::default(),
            Some(b"format_version = 1\ndata_dir = /opt/a\nDATA_DIR = /opt/b\n")
        ),
        Err(EnvironmentError::DuplicateKey)
    );
    assert_eq!(
        resolve_base_environment_in_memory(
            &base_snap,
            &EnvironmentCliOverrides::default(),
            Some(b"format_version = 1\ndata_dir =\n")
        ),
        Err(EnvironmentError::EmptyValue(EnvironmentSlot::DataDir))
    );
    assert_eq!(
        resolve_base_environment_in_memory(
            &base_snap,
            &EnvironmentCliOverrides::default(),
            Some(b"format_version = 1\napi_key = leaked\n")
        ),
        Err(EnvironmentError::ForbiddenSecretKey)
    );
    assert_eq!(
        resolve_base_environment_in_memory(
            &base_snap,
            &EnvironmentCliOverrides::default(),
            Some(b"format_version = 1\nmissing_equals_sign\n")
        ),
        Err(EnvironmentError::MalformedConfig { line: 2 })
    );

    // InvalidUtf8, DuplicateKey (env case collision), EmptyValue (env).
    let mut bad_utf8 = EnvironmentSnapshot::empty(HostPlatform::Linux);
    bad_utf8.has_invalid_utf8_lmnk_var = true;
    assert_eq!(
        resolve_base_environment_in_memory(&bad_utf8, &EnvironmentCliOverrides::default(), None),
        Err(EnvironmentError::InvalidUtf8)
    );
    let mut dup_env = EnvironmentSnapshot::empty(HostPlatform::Linux);
    dup_env
        .lmnk_vars
        .push(("LMNK_HOME".to_string(), "/opt/a".to_string()));
    dup_env
        .lmnk_vars
        .push(("lmnk_home".to_string(), "/opt/b".to_string()));
    assert_eq!(
        resolve_base_environment_in_memory(&dup_env, &EnvironmentCliOverrides::default(), None),
        Err(EnvironmentError::DuplicateKey)
    );
    let mut empty_env = EnvironmentSnapshot::empty(HostPlatform::Linux);
    empty_env
        .lmnk_vars
        .push(("LMNK_MODELS_DIR".to_string(), "   ".to_string()));
    assert_eq!(
        resolve_base_environment_in_memory(&empty_env, &EnvironmentCliOverrides::default(), None),
        Err(EnvironmentError::EmptyValue(EnvironmentSlot::ModelsDir))
    );
}

#[cfg(feature = "llama")]
#[test]
fn layer2_inference_resolution_artifact_helper_and_redaction_are_pii_free() {
    let mut snap = EnvironmentSnapshot::empty(HostPlatform::Linux);
    snap.lmnk_vars
        .push(("LMNK_HOME".to_string(), "/home/secret_user/box".to_string()));
    snap.lmnk_vars.push((
        "LMNK_MODEL_PATH".to_string(),
        "/home/secret_user/weights/demo_model.gguf".to_string(),
    ));
    snap.lmnk_vars.push((
        "LMNK_INFERENCE_BIN".to_string(),
        "/home/secret_user/tools/engine_bin".to_string(),
    ));
    let full = liminika_kit::resolve_environment_in_memory(
        &snap,
        &EnvironmentCliOverrides::default(),
        None,
    )
    .expect("resolve full layer 1+2 in memory");
    assert_eq!(
        full.inference.models_dir.path,
        "/home/secret_user/box/models"
    );
    assert_eq!(
        full.inference.models_dir.origin,
        ValueOrigin::DerivedFromHome
    );
    assert_eq!(
        full.inference.model_path.as_ref().map(|e| e.path.as_str()),
        Some("/home/secret_user/weights/demo_model.gguf")
    );
    assert_eq!(
        full.inference
            .inference_bin
            .as_ref()
            .map(|e| e.path.as_str()),
        Some("/home/secret_user/tools/engine_bin")
    );

    // Redacted view exposes strictly zero host paths and only safe basenames for model/bin.
    let view = full.redacted_view();
    let json = format_redacted_environment_json(&view);
    let text = format_redacted_environment_text(&view);
    for rendered in [&json, &text] {
        assert!(!rendered.contains("secret_user"));
        assert!(!rendered.contains("/home/"));
        assert!(find_host_path_fragment(rendered).is_none());
        assert!(rendered.contains("demo_model.gguf"));
        assert!(rendered.contains("engine_bin"));
        assert!(rendered.contains("<config_file>"));
        assert!(rendered.contains("<dir>"));
    }

    // Independent model_path vs models_dir + pure artifact join helper.
    let joined = liminika_kit::resolve_model_artifact_under_dir(
        "/opt/weights",
        "family/sample.gguf",
        HostPlatform::Linux,
    )
    .expect("valid relative artifact");
    assert_eq!(joined, "/opt/weights/family/sample.gguf");
    for bad_rel in [
        "",
        "../escape.gguf",
        "/abs.gguf",
        r"sub\file.gguf",
        "CON.gguf",
    ] {
        assert!(
            matches!(
                liminika_kit::resolve_model_artifact_under_dir(
                    "/opt/weights",
                    bad_rel,
                    HostPlatform::Linux,
                ),
                Err(EnvironmentError::InvalidRelativeArtifact(_))
            ),
            "expected InvalidRelativeArtifact for {bad_rel:?}"
        );
    }
}

#[cfg(feature = "native")]
#[test]
fn native_fs_probing_enforces_explicit_existence_kind_and_two_tier_symlinks() {
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let base =
        std::env::temp_dir().join(format!("liminika_env_e2e_{}_{nanos}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let home = base.join("home_box");
    let real_data = base.join("real_data");
    let real_state = base.join("real_state");
    fs::create_dir_all(&home).expect("create home");
    fs::create_dir_all(&real_data).expect("create real_data");
    fs::create_dir_all(&real_state).expect("create real_state");

    let home_str = home.to_str().expect("utf8").to_string();
    let mut snap = EnvironmentSnapshot::empty(HostPlatform::current());
    snap.lmnk_vars
        .push(("LMNK_HOME".to_string(), home_str.clone()));

    // DerivedFromHome missing data/state/lmnk.conf succeeds read-only with exists=Some(false).
    let resolved =
        liminika_kit::resolve_base_environment(&snap, &EnvironmentCliOverrides::default())
            .expect("derived missing dirs allowed read-only");
    assert_eq!(resolved.config_path.exists, Some(false));
    assert_eq!(resolved.data_dir.exists, Some(false));
    assert_eq!(resolved.state_dir.exists, Some(false));
    assert!(!home.join("data").exists());
    assert!(!home.join("state").exists());

    // Explicit missing path fails closed with MissingExplicitPath.
    let missing_data = base.join("missing_data");
    let cli_missing = EnvironmentCliOverrides {
        data_dir: Some(missing_data.to_str().expect("utf8").to_string()),
        ..EnvironmentCliOverrides::default()
    };
    assert_eq!(
        liminika_kit::resolve_base_environment(&snap, &cli_missing),
        Err(EnvironmentError::MissingExplicitPath(
            EnvironmentSlot::DataDir
        ))
    );

    // WrongPathKind: file where directory is expected.
    let file_as_dir = base.join("not_a_dir.txt");
    fs::write(&file_as_dir, b"x").expect("write file");
    let cli_wrong_kind = EnvironmentCliOverrides {
        data_dir: Some(file_as_dir.to_str().expect("utf8").to_string()),
        ..EnvironmentCliOverrides::default()
    };
    assert_eq!(
        liminika_kit::resolve_base_environment(&snap, &cli_wrong_kind),
        Err(EnvironmentError::WrongPathKind(EnvironmentSlot::DataDir))
    );

    // Explicit lmnk.conf read from disk via platform/fs::read_bounded_file.
    let conf_file = home.join("lmnk.conf");
    fs::write(
        &conf_file,
        format!(
            "format_version = 1\ndata_dir = {}\nstate_dir = {}\n",
            real_data.to_str().expect("utf8"),
            real_state.to_str().expect("utf8")
        ),
    )
    .expect("write lmnk.conf");
    let from_disk =
        liminika_kit::resolve_base_environment(&snap, &EnvironmentCliOverrides::default())
            .expect("resolve from disk lmnk.conf");
    assert_eq!(from_disk.config_path.exists, Some(true));
    assert_eq!(from_disk.data_dir.exists, Some(true));
    assert_eq!(from_disk.state_dir.exists, Some(true));

    // Two-tier symlink/junction test: data_dir allows valid link; state_dir rejects link.
    let link_data = base.join("link_data");
    let link_state = base.join("link_state");
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&real_data, &link_data).expect("symlink data");
        std::os::unix::fs::symlink(&real_state, &link_state).expect("symlink state");
    }
    #[cfg(windows)]
    {
        let out_data = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &link_data.to_string_lossy(),
                &real_data.to_string_lossy(),
            ])
            .output()
            .expect("invoke cmd mklink /J for data_dir");
        assert!(
            out_data.status.success(),
            "mklink /J for data_dir must succeed without admin: {:?}",
            String::from_utf8_lossy(&out_data.stderr)
        );
        let out_state = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &link_state.to_string_lossy(),
                &real_state.to_string_lossy(),
            ])
            .output()
            .expect("invoke cmd mklink /J for state_dir");
        assert!(
            out_state.status.success(),
            "mklink /J for state_dir must succeed without admin: {:?}",
            String::from_utf8_lossy(&out_state.stderr)
        );
    }

    #[cfg(any(unix, windows))]
    {
        let cli_link_data = EnvironmentCliOverrides {
            data_dir: Some(link_data.to_str().expect("utf8").to_string()),
            ..EnvironmentCliOverrides::default()
        };
        let ok_link = liminika_kit::resolve_base_environment(&snap, &cli_link_data)
            .expect("valid symlink/junction data_dir allowed");
        assert_eq!(ok_link.data_dir.exists, Some(true));

        let cli_link_state = EnvironmentCliOverrides {
            state_dir: Some(link_state.to_str().expect("utf8").to_string()),
            ..EnvironmentCliOverrides::default()
        };
        assert_eq!(
            liminika_kit::resolve_base_environment(&snap, &cli_link_state),
            Err(EnvironmentError::SymlinkPolicyViolation(
                EnvironmentSlot::StateDir
            ))
        );
        let _ = fs::remove_dir(&link_data);
        let _ = fs::remove_dir(&link_state);
    }

    // Exercise native Layer 1+2 `resolve_environment` with real files on disk.
    #[cfg(feature = "llama")]
    {
        let model_stub = base.join("sample_model.gguf");
        let bin_stub = base.join("inference_engine.exe");
        fs::write(&model_stub, b"gguf").expect("write model stub");
        fs::write(&bin_stub, b"exe").expect("write bin stub");
        let cli_full = EnvironmentCliOverrides {
            models_dir: Some(real_data.to_str().expect("utf8").to_string()),
            model_path: Some(model_stub.to_str().expect("utf8").to_string()),
            inference_bin: Some(bin_stub.to_str().expect("utf8").to_string()),
            ..EnvironmentCliOverrides::default()
        };
        let full_disk = liminika_kit::resolve_environment(&snap, &cli_full)
            .expect("native Layer 1+2 resolve_environment");
        assert_eq!(full_disk.inference.models_dir.exists, Some(true));
        assert_eq!(
            full_disk
                .inference
                .model_path
                .as_ref()
                .and_then(|e| e.exists),
            Some(true)
        );
        assert_eq!(
            full_disk
                .inference
                .inference_bin
                .as_ref()
                .and_then(|e| e.exists),
            Some(true)
        );
    }

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn all_environment_error_variants_format_without_host_paths_and_wrap_into_kit_error() {
    let variants = [
        EnvironmentError::InvalidUtf8,
        EnvironmentError::ForbiddenSecretKey,
        EnvironmentError::DuplicateKey,
        EnvironmentError::EmptyValue(EnvironmentSlot::DataDir),
        EnvironmentError::ConfigLimitExceeded,
        EnvironmentError::MalformedConfig { line: 3 },
        EnvironmentError::UnsupportedFormatVersion,
        EnvironmentError::UnknownConfigKey { line: 4 },
        EnvironmentError::InvalidPath {
            slot: EnvironmentSlot::StateDir,
            reason: PathGuardError::MissingFileName,
        },
        EnvironmentError::RelativePathNotAllowed(EnvironmentSlot::HomeDir),
        EnvironmentError::MissingOsBaseDir(EnvironmentSlot::ConfigPath),
        EnvironmentError::MissingExplicitPath(EnvironmentSlot::ModelsDir),
        EnvironmentError::WrongPathKind(EnvironmentSlot::ModelPath),
        EnvironmentError::SymlinkPolicyViolation(EnvironmentSlot::InferenceBin),
        EnvironmentError::ConfigIo(std::io::ErrorKind::PermissionDenied),
        EnvironmentError::InvalidRelativeArtifact(PathGuardError::EmptyPath),
    ];
    for err in variants {
        let kit_err = KitError::from(err);
        assert_eq!(kit_err, KitError::Environment(err));
        let rendered = kit_err.to_string();
        assert!(!rendered.is_empty());
        assert!(find_host_path_fragment(&rendered).is_none());
    }

    // Exercise absolutize_cli_path for Windows and Linux relative CLI inputs.
    assert_eq!(
        absolutize_cli_path(
            r"conf\lmnk.conf",
            Some(r"D:\workspace"),
            HostPlatform::Windows,
            EnvironmentSlot::ConfigPath,
        ),
        Ok(r"D:\workspace\conf\lmnk.conf".to_string())
    );

    // Real production path for KitError::Environment via resolve_base_environment_in_memory.
    let mut bad_snap = EnvironmentSnapshot::empty(HostPlatform::current());
    bad_snap
        .lmnk_vars
        .push(("LMNK_BEARER_TOKEN".to_string(), "forbidden".to_string()));
    assert_eq!(
        liminika_kit::resolve_base_environment_in_memory(
            &bad_snap,
            &EnvironmentCliOverrides::default(),
            None,
        )
        .map_err(KitError::from),
        Err(KitError::Environment(EnvironmentError::ForbiddenSecretKey))
    );
}

#[cfg(feature = "llama")]
#[test]
fn manually_constructed_resolved_environment_redacts_trailing_sep_unc_drive_and_control_paths() {
    use liminika_kit::{
        BaseEnvironment, InferenceEnvironment, ResolvedEnvironment, ResolvedPathEntry,
    };

    let make_env = |model_path: &str, bin_path: &str, unknown_keys: Vec<String>| {
        let mk = |p: &str| ResolvedPathEntry {
            path: p.to_string(),
            origin: ValueOrigin::Cli,
            exists: None,
        };
        ResolvedEnvironment {
            base: BaseEnvironment {
                platform: HostPlatform::Windows,
                config_path: mk(r"C:\Users\alice\lmnk.conf"),
                home_dir: Some(mk(r"C:\Users\alice")),
                data_dir: mk(r"C:\Users\alice\data"),
                state_dir: mk(r"C:\Users\alice\state"),
                unknown_env_keys: unknown_keys,
            },
            inference: InferenceEnvironment {
                models_dir: mk(r"C:\Users\alice\models"),
                model_path: Some(mk(model_path)),
                inference_bin: Some(mk(bin_path)),
            },
        }
    };

    // Unsafe manually constructed paths must all fail closed to "<file>".
    for unsafe_path in [
        "",
        "   ",
        r"C:\Users\alice\",
        "/home/alice/",
        r"\\server\share",
        "//server/share",
        r"\\?\UNC\server\share",
        r"\\?\UNC\server\share\",
        r"\\.\PhysicalDrive0",
        "//./COM1",
        "C:",
        r"\\?\C:",
        r"\\?\C:\",
        r"\\?\C:\Users\alice",
        r"C:\Users\alice",
        "/home/alice",
        "/Users/alice",
        "/root",
        "~alice",
        ".",
        "..",
        r"C:\models\..\secret.gguf",
        "file:///etc/passwd",
        "C:\\models\\bad\0name.gguf",
        "C:\\models\\bad\u{202E}name.gguf",
        "C:\\models\\CON.gguf",
    ] {
        let env = make_env(unsafe_path, unsafe_path, vec![]);
        let view = env.redacted_view();
        let inf = view.inference.as_ref().expect("inference view");
        assert_eq!(
            inf.model_path.logical_label, "<file>",
            "unsafe model_path `{unsafe_path}` must fail closed"
        );
        assert_eq!(
            inf.inference_bin.logical_label, "<file>",
            "unsafe inference_bin `{unsafe_path}` must fail closed"
        );
        let json = format_redacted_environment_json(&view);
        assert!(
            find_host_path_fragment(&json).is_none(),
            "redacted JSON leaked host path for `{unsafe_path}`: {json}"
        );
    }

    // Valid file paths (Windows, POSIX, verbatim, UNC with file) extract safe basename only.
    for (valid_path, expected) in [
        (r"C:\Users\alice\models\model.gguf", "model.gguf"),
        ("/home/alice/models/model.gguf", "model.gguf"),
        (r"\\?\C:\Users\alice\models\model.gguf", "model.gguf"),
        (r"\\server\share\weights\model.gguf", "model.gguf"),
        (r"\\?\UNC\server\share\weights\model.gguf", "model.gguf"),
        (r"C:\tools\bin\runner.exe", "runner.exe"),
    ] {
        let env = make_env(valid_path, valid_path, vec!["LMNK_CUSTOM_FLAG".to_string()]);
        let view = env.redacted_view();
        let inf = view.inference.as_ref().expect("inference view");
        assert_eq!(inf.model_path.logical_label, expected);
        assert_eq!(inf.inference_bin.logical_label, expected);
        assert_eq!(view.unknown_env_keys, vec!["LMNK_CUSTOM_FLAG"]);
    }

    // Manually injected non-LMNK, secret, or host-path entries in unknown_env_keys fail closed.
    let bad_keys_env = make_env(
        r"C:\models\ok.gguf",
        r"C:\bin\ok.exe",
        vec![
            "LMNK_SAFE_TAG".to_string(),
            "LMNK_API_TOKEN".to_string(),
            r"C:\Users\alice\secret".to_string(),
            "UNRELATED_KEY".to_string(),
        ],
    );
    let bad_keys_view = bad_keys_env.redacted_view();
    assert_eq!(
        bad_keys_view.unknown_env_keys,
        vec![
            "LMNK_SAFE_TAG",
            "<redacted_key>",
            "<redacted_key>",
            "<redacted_key>",
        ]
    );
}
