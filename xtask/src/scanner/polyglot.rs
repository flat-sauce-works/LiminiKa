// name: xtask/src/scanner/polyglot.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Generic, zero-dependency scanner for non-Rust executable code placement (`ffi/`-only boundary),
//! `ffi/bindings/` leaf-unit discovery (flat `<lang>/` and `4^d` folded `<axis>/<lang>/`),
//! 3-bucket classification, and public `LMNK_*` environment variable surface extraction.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::scanner::RepoTree;

/// Three-bucket classification for files inside a single `ffi/bindings/` leaf unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolyglotBucket {
    /// Bucket 1: thin-terminal production execution code (capped per unit).
    Production,
    /// Bucket 2: build manifests, ABI headers, examples, and documentation.
    ManifestHeaderOrExample,
    /// Bucket 3: adversarial and conformance test suites.
    Test,
}

/// Summary of one discovered language binding leaf unit under `ffi/bindings/`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolyglotBindingUnit {
    /// Unit root path (e.g., `ffi/bindings/python` or `ffi/bindings/script/python`).
    pub root: String,
    /// Layout label (`"flat"` or `"4^d folded (<axis>)"`).
    pub layout: String,
    /// `true` when placed under one of the 4 canonical fold axes.
    pub is_folded: bool,
    /// Bucket 1 production executable files `(rel_path, line_count)`.
    pub prod_files: Vec<(String, usize)>,
    /// Bucket 2 manifests, headers, examples, and docs.
    pub manifest_header_example_files: Vec<String>,
    /// Bucket 3 test executable files `(rel_path, line_count)`.
    pub test_files: Vec<(String, usize)>,
}

/// Aggregate file/line counts for the native C/C++ surface under `ffi/{include,examples,tests}`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct FfiCAbiSurface {
    /// Header files under `ffi/include/`.
    pub include_files: usize,
    /// Total lines across `ffi/include/` headers.
    pub include_lines: usize,
    /// C/C++ example files under `ffi/examples/`.
    pub example_files: usize,
    /// Total lines across `ffi/examples/` C/C++ files.
    pub example_lines: usize,
    /// C/C++ test files under `ffi/tests/`.
    pub test_files: usize,
    /// Total lines across `ffi/tests/` C/C++ files.
    pub test_lines: usize,
}

/// Complete polyglot terminal scan report across the non-ignored repository tree.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PolyglotScanReport {
    /// Non-Rust executable code files located outside `ffi/` (by extension).
    pub outside_ffi_code: Vec<String>,
    /// Non-Rust files outside `ffi/` carrying a `#!` shebang header.
    pub outside_ffi_shebang: Vec<String>,
    /// Misplaced executable files inside `ffi/` (e.g., `ffi/stray.py`, `ffi/include/bad.py`).
    pub misplaced_ffi_code: Vec<String>,
    /// Native C/C++ header, example, and test surface under `ffi/`.
    pub ffi_c_surface: FfiCAbiSurface,
    /// Discovered language leaf units under `ffi/bindings/`, sorted by root path.
    pub binding_units: Vec<PolyglotBindingUnit>,
    /// Non-binary files that could not be read from disk during scanning.
    pub unreadable_files: Vec<String>,
}

/// Extracted public environment variable entry for single-SSOT architecture map rendering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicEnvVarEntry {
    /// Exact environment variable identifier (e.g., `"LMNK_HOME"`, `"LMNK_FFI_LIB"`).
    pub env_var: String,
    /// Surface category (`"Layer 1 (Base)"`, `"Layer 2 (Inference)"`, or `"FFI Binding / CTest"`).
    pub surface: String,
    /// Corresponding `lmnk.conf` key or `"— (not in lmnk.conf)"`.
    pub config_key: String,
    /// Primary source file where the variable is parsed or read.
    pub source_file: String,
}

fn file_ext_lower(rel: &str) -> Option<String> {
    let base = rel.rsplit('/').next().unwrap_or(rel);
    let (_, ext) = base.rsplit_once('.')?;
    Some(ext.to_ascii_lowercase())
}

fn is_test_filename(file_name: &str) -> bool {
    let lower = file_name.to_ascii_lowercase();
    if lower.starts_with("test_") {
        return true;
    }
    let stem = lower.rsplit_once('.').map_or(lower.as_str(), |(s, _)| s);
    stem.ends_with("_test")
        || stem.ends_with(".test")
        || stem.ends_with(".spec")
        || stem.ends_with("_spec")
}

/// Classifies a file relative to a `ffi/bindings/` leaf unit root into Bucket 1/2/3.
pub fn classify_unit_bucket(
    rel_in_unit: &str,
    is_code_ext: bool,
    is_header_ext: bool,
) -> PolyglotBucket {
    if !is_code_ext
        || is_header_ext
        || rel_in_unit.starts_with("examples/")
        || rel_in_unit.starts_with("example/")
    {
        return PolyglotBucket::ManifestHeaderOrExample;
    }
    let file_name = rel_in_unit.rsplit('/').next().unwrap_or(rel_in_unit);
    if rel_in_unit.starts_with("tests/")
        || rel_in_unit.starts_with("test/")
        || is_test_filename(file_name)
    {
        PolyglotBucket::Test
    } else {
        PolyglotBucket::Production
    }
}

/// Resolves a path beneath `ffi/bindings/` into `(unit_root, layout, is_folded, rel_in_unit)`,
/// returning `None` if the path sits directly at `ffi/bindings/<file>` or
/// `ffi/bindings/<axis>/<file>` rather than inside a language leaf unit.
pub fn resolve_binding_leaf_unit(
    rel_under_bindings: &str,
    fold_axes: &[&str],
) -> Option<(String, String, bool, String)> {
    let segs: Vec<&str> = rel_under_bindings.split('/').collect();
    if segs.len() < 2 {
        return None;
    }
    let first = segs[0];
    if fold_axes.contains(&first) {
        if segs.len() < 3 {
            return None;
        }
        let root = format!("ffi/bindings/{}/{}", segs[0], segs[1]);
        let layout = format!("4^d folded ({first})");
        let rel_in_unit = segs[2..].join("/");
        Some((root, layout, true, rel_in_unit))
    } else {
        let root = format!("ffi/bindings/{first}");
        let rel_in_unit = segs[1..].join("/");
        Some((root, "flat".to_string(), false, rel_in_unit))
    }
}

fn has_shebang_prefix(bytes: &[u8]) -> bool {
    let body = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    body.starts_with(b"#!")
}

fn count_lines_and_shebang(path: &Path) -> Result<(usize, bool), String> {
    let bytes = fs::read(path).map_err(|e| format!("read failed: {e}"))?;
    let has_shebang = has_shebang_prefix(&bytes);
    let lines = match std::str::from_utf8(&bytes) {
        Ok(text) => text.lines().count(),
        Err(_) => bytes.iter().filter(|&&b| b == b'\n').count(),
    };
    Ok((lines, has_shebang))
}

/// Scans `tree` against the `ffi/`-only polyglot terminal layout without importing `crate::envelope`.
pub fn scan_polyglot_terminals(
    repo_root: &Path,
    tree: &RepoTree,
    code_exts: &[&str],
    c_header_exts: &[&str],
    c_cpp_code_exts: &[&str],
    binary_exts: &[&str],
    fold_axes: &[&str],
) -> PolyglotScanReport {
    let mut report = PolyglotScanReport::default();
    let mut units: BTreeMap<String, PolyglotBindingUnit> = BTreeMap::new();

    for file in &tree.files {
        let rel = file.rel.as_str();
        let ext = file_ext_lower(rel);
        let is_code = ext.as_deref().is_some_and(|e| code_exts.contains(&e));
        let is_c_header = ext.as_deref().is_some_and(|e| c_header_exts.contains(&e));
        let is_c_cpp = ext.as_deref().is_some_and(|e| c_cpp_code_exts.contains(&e));
        let is_binary = ext.as_deref().is_some_and(|e| binary_exts.contains(&e));

        if !rel.starts_with("ffi/") {
            if is_code {
                report.outside_ffi_code.push(rel.to_string());
                continue;
            }
            if ext.as_deref() == Some("rs") || is_binary {
                continue;
            }
            match fs::read(repo_root.join(rel)) {
                Ok(bytes) => {
                    if has_shebang_prefix(&bytes) {
                        report.outside_ffi_shebang.push(rel.to_string());
                    }
                }
                Err(_) => report.unreadable_files.push(rel.to_string()),
            }
            continue;
        }

        if let Some(under_bindings) = rel.strip_prefix("ffi/bindings/") {
            match resolve_binding_leaf_unit(under_bindings, fold_axes) {
                Some((root, layout, is_folded, rel_in_unit)) => {
                    let bucket = classify_unit_bucket(&rel_in_unit, is_code, is_c_header);
                    let entry = units
                        .entry(root.clone())
                        .or_insert_with(|| PolyglotBindingUnit {
                            root,
                            layout,
                            is_folded,
                            prod_files: Vec::new(),
                            manifest_header_example_files: Vec::new(),
                            test_files: Vec::new(),
                        });
                    match bucket {
                        PolyglotBucket::Production => {
                            match count_lines_and_shebang(&repo_root.join(rel)) {
                                Ok((lines, _)) => entry.prod_files.push((rel.to_string(), lines)),
                                Err(_) => report.unreadable_files.push(rel.to_string()),
                            }
                        }
                        PolyglotBucket::Test => {
                            match count_lines_and_shebang(&repo_root.join(rel)) {
                                Ok((lines, _)) => entry.test_files.push((rel.to_string(), lines)),
                                Err(_) => report.unreadable_files.push(rel.to_string()),
                            }
                        }
                        PolyglotBucket::ManifestHeaderOrExample => {
                            if !is_binary {
                                match fs::read(repo_root.join(rel)) {
                                    Ok(bytes) if has_shebang_prefix(&bytes) => {
                                        report.misplaced_ffi_code.push(rel.to_string());
                                        continue;
                                    }
                                    Ok(_) => {}
                                    Err(_) => {
                                        report.unreadable_files.push(rel.to_string());
                                        continue;
                                    }
                                }
                            }
                            entry.manifest_header_example_files.push(rel.to_string());
                        }
                    }
                }
                None => {
                    if is_code {
                        report.misplaced_ffi_code.push(rel.to_string());
                    } else if !is_binary {
                        match fs::read(repo_root.join(rel)) {
                            Ok(bytes) if has_shebang_prefix(&bytes) => {
                                report.misplaced_ffi_code.push(rel.to_string());
                            }
                            Ok(_) => {}
                            Err(_) => report.unreadable_files.push(rel.to_string()),
                        }
                    }
                }
            }
            continue;
        }

        if rel.starts_with("ffi/include/") {
            if is_c_header {
                match count_lines_and_shebang(&repo_root.join(rel)) {
                    Ok((lines, _)) => {
                        report.ffi_c_surface.include_files += 1;
                        report.ffi_c_surface.include_lines += lines;
                    }
                    Err(_) => report.unreadable_files.push(rel.to_string()),
                }
            } else if is_code {
                report.misplaced_ffi_code.push(rel.to_string());
            } else if !is_binary {
                match fs::read(repo_root.join(rel)) {
                    Ok(bytes) if has_shebang_prefix(&bytes) => {
                        report.misplaced_ffi_code.push(rel.to_string());
                    }
                    Ok(_) => {}
                    Err(_) => report.unreadable_files.push(rel.to_string()),
                }
            }
            continue;
        }

        if rel.starts_with("ffi/examples/") {
            if is_c_cpp {
                match count_lines_and_shebang(&repo_root.join(rel)) {
                    Ok((lines, _)) => {
                        report.ffi_c_surface.example_files += 1;
                        report.ffi_c_surface.example_lines += lines;
                    }
                    Err(_) => report.unreadable_files.push(rel.to_string()),
                }
            } else if is_code {
                report.misplaced_ffi_code.push(rel.to_string());
            } else if !is_binary {
                match fs::read(repo_root.join(rel)) {
                    Ok(bytes) if has_shebang_prefix(&bytes) => {
                        report.misplaced_ffi_code.push(rel.to_string());
                    }
                    Ok(_) => {}
                    Err(_) => report.unreadable_files.push(rel.to_string()),
                }
            }
            continue;
        }

        if rel.starts_with("ffi/tests/") {
            if is_c_cpp {
                match count_lines_and_shebang(&repo_root.join(rel)) {
                    Ok((lines, _)) => {
                        report.ffi_c_surface.test_files += 1;
                        report.ffi_c_surface.test_lines += lines;
                    }
                    Err(_) => report.unreadable_files.push(rel.to_string()),
                }
            } else if is_code {
                report.misplaced_ffi_code.push(rel.to_string());
            } else if !is_binary {
                match fs::read(repo_root.join(rel)) {
                    Ok(bytes) if has_shebang_prefix(&bytes) => {
                        report.misplaced_ffi_code.push(rel.to_string());
                    }
                    Ok(_) => {}
                    Err(_) => report.unreadable_files.push(rel.to_string()),
                }
            }
            continue;
        }

        // Direct `ffi/<file>` or unauthorized `ffi/<other>/...`: only non-executable files
        // (e.g., `ffi/CMakeLists.txt`, `ffi/abi_manifest.json`) are permitted.
        if is_code {
            report.misplaced_ffi_code.push(rel.to_string());
        } else if !is_binary {
            match fs::read(repo_root.join(rel)) {
                Ok(bytes) if has_shebang_prefix(&bytes) => {
                    report.misplaced_ffi_code.push(rel.to_string());
                }
                Ok(_) => {}
                Err(_) => report.unreadable_files.push(rel.to_string()),
            }
        }
    }

    report.binding_units = units.into_values().collect();
    report
}

fn slice_fn_body<'a>(source: &'a str, fn_sig_needle: &str) -> Option<&'a str> {
    let start = source.find(fn_sig_needle)?;
    let tail = &source[start..];
    let after = &tail[fn_sig_needle.len()..];
    let next_fn = [after.find("\nfn "), after.find("\npub ")]
        .into_iter()
        .flatten()
        .min();
    let end = next_fn.map_or(tail.len(), |idx| fn_sig_needle.len() + idx);
    Some(&tail[..end])
}

fn extract_quoted_lmnk_keys_in_fn(source: &str, fn_sig_needle: &str) -> Vec<String> {
    let Some(body) = slice_fn_body(source, fn_sig_needle) else {
        return Vec::new();
    };
    let mut keys = Vec::new();
    for line in body.lines() {
        let code = line.split("//").next().unwrap_or(line);
        let mut rest = code;
        while let Some(pos) = rest.find("\"LMNK_") {
            let after = &rest[pos + "\"LMNK_".len()..];
            if let Some((suffix, tail)) = after.split_once('"') {
                let full = format!("LMNK_{suffix}");
                if !suffix.is_empty()
                    && full
                        .bytes()
                        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
                    && !keys.contains(&full)
                {
                    keys.push(full);
                }
                rest = tail;
            } else {
                break;
            }
        }
    }
    keys
}

fn extract_config_keys_in_fn(source: &str, fn_sig_needle: &str) -> BTreeSet<String> {
    let Some(body) = slice_fn_body(source, fn_sig_needle) else {
        return BTreeSet::new();
    };
    let mut keys = BTreeSet::new();
    for line in body.lines() {
        let trimmed = line.trim();
        if let Some(after) = trimmed.strip_prefix('"')
            && let Some((k, rest)) = after.split_once("\" =>")
            && rest.contains("EnvironmentSlot::")
        {
            keys.insert(k.to_string());
        }
    }
    keys
}

fn extract_ffi_env_vars_from_text(text: &str, out: &mut BTreeSet<String>) {
    for raw_line in text.lines() {
        let trimmed = raw_line.trim_start();
        if trimmed.starts_with('#') || trimmed.starts_with("//") {
            continue;
        }
        let active = raw_line.split('#').next().unwrap_or(raw_line);
        for needle in ["environ.get(\"", "environ.get('", "\"LMNK_"] {
            let mut rest = active;
            while let Some(pos) = rest.find(needle) {
                let after = &rest[pos + needle.len()..];
                let key: String = after
                    .chars()
                    .take_while(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == '_')
                    .collect();
                let candidate = if needle == "\"LMNK_" {
                    format!("LMNK_{key}")
                } else {
                    key
                };
                if (candidate.starts_with("LMNK_FFI_") || candidate == "LMNK_ABI_MANIFEST")
                    && candidate.len() > "LMNK_".len()
                {
                    out.insert(candidate);
                }
                rest = after;
            }
        }
    }
}

fn collect_ffi_binding_sources(root: &Path, dir: &Path, out: &mut Vec<String>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<std::path::PathBuf> =
        entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
    paths.sort();
    for path in paths {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with('.') || name == "__pycache__" || name == "tests" {
            continue;
        }
        if path.is_dir() {
            collect_ffi_binding_sources(root, &path, out);
        } else if path.is_file()
            && !name.ends_with(".md")
            && let Ok(rel) = path.strip_prefix(root)
        {
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
    }
}

/// Extracts the public `LMNK_*` environment variable surface from primary source files
/// (`apps/liminika/kit/src/environment_parse.rs`, non-test `ffi/bindings/` sources, and
/// `ffi/tests/CMakeLists.txt`).
pub fn scan_public_env_var_surface(repo_root: &Path) -> Vec<PublicEnvVarEntry> {
    let mut entries = Vec::new();
    let env_parse_rel = "apps/liminika/kit/src/environment_parse.rs";
    if let Ok(src) = fs::read_to_string(repo_root.join(env_parse_rel)) {
        let cfg_keys = extract_config_keys_in_fn(&src, "fn parse_config_bytes(");
        let env_keys = extract_quoted_lmnk_keys_in_fn(&src, "fn parse_lmnk_env_vars(");
        for key in env_keys {
            let (surface, cfg_candidate) = match key.as_str() {
                "LMNK_CONFIG" => ("Layer 1 (Base)", None),
                "LMNK_HOME" => ("Layer 1 (Base)", Some("home_dir")),
                "LMNK_DATA_DIR" => ("Layer 1 (Base)", Some("data_dir")),
                "LMNK_STATE_DIR" => ("Layer 1 (Base)", Some("state_dir")),
                "LMNK_MODELS_DIR" => ("Layer 2 (Inference)", Some("models_dir")),
                "LMNK_MODEL_PATH" => ("Layer 2 (Inference)", Some("model_path")),
                "LMNK_INFERENCE_BIN" => ("Layer 2 (Inference)", Some("inference_bin")),
                _ => ("Layer 1/2 (Resolver)", None),
            };
            let config_key = match cfg_candidate {
                Some(k) if cfg_keys.contains(k) => format!("`{k}`"),
                _ => "forbidden in `lmnk.conf`".to_string(),
            };
            entries.push(PublicEnvVarEntry {
                env_var: key,
                surface: surface.to_string(),
                config_key,
                source_file: env_parse_rel.to_string(),
            });
        }
    }

    let mut ffi_sources = Vec::new();
    collect_ffi_binding_sources(
        repo_root,
        &repo_root.join("ffi").join("bindings"),
        &mut ffi_sources,
    );
    ffi_sources.push("ffi/tests/CMakeLists.txt".to_string());
    let mut ffi_vars: BTreeMap<String, String> = BTreeMap::new();
    for ffi_rel in ffi_sources {
        if let Ok(text) = fs::read_to_string(repo_root.join(&ffi_rel)) {
            let mut found = BTreeSet::new();
            extract_ffi_env_vars_from_text(&text, &mut found);
            for var in found {
                ffi_vars.entry(var).or_insert_with(|| ffi_rel.clone());
            }
        }
    }
    for (var, source_file) in ffi_vars {
        entries.push(PublicEnvVarEntry {
            env_var: var,
            surface: "FFI Binding / CTest".to_string(),
            config_key: "— (outside `lmnk.conf`)".to_string(),
            source_file,
        });
    }
    entries
}
