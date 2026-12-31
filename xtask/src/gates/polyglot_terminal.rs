// name: xtask/src/gates/polyglot_terminal.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Rust-First single polyglot terminal gate (`ffi/`-only boundary).
//!
//! Mechanically enforces:
//! 1. **Domain isolation**: strictly `0` non-Rust executable code files (by extension or `#!`
//!    shebang) outside `ffi/`.
//! 2. **`ffi/` internal placement purity**: non-Rust code inside `ffi/` lives strictly in
//!    `ffi/include/` (C/C++ headers), `ffi/examples/` (C/C++ examples), `ffi/tests/` (C/C++
//!    tests), or `ffi/bindings/` leaf units.
//! 3. **`ffi/bindings/` leaf-unit 3-bucket enforcement** (supporting both flat `<lang>/` and
//!    `4^d` folded `{native,vm,script,wasm}/<lang>/` without mis-splitting internal packages):
//!    - Bucket 1 (production thin terminal): `<= 4` files/unit, `<= 2,000` lines/file,
//!      `<= 2,400` total lines/unit, pure LF, no BOM, zero host physical probes / OS-dependent
//!      basename helpers, zero forbidden Python OS/net/locale imports, and zero call-bearing or
//!      assignment-bearing Python `assert` statements that vanish under `python -O`.
//!    - Bucket 2 (build manifests, ABI headers, examples, docs): exempt from Bucket 1 caps.
//!    - Bucket 3 (adversarial/conformance tests): `<= 2,000` lines/file, pure LF, no BOM.

use std::fs;
use std::path::Path;

use crate::envelope::{
    BINARY_OR_NON_LF_EXTS, FFI_C_CPP_CODE_EXTS, FFI_C_HEADER_EXTS, MAX_POLYGLOT_FILE_LINES,
    MAX_POLYGLOT_PROD_FILES_PER_UNIT, MAX_POLYGLOT_PROD_TOTAL_LINES_PER_UNIT, POLYGLOT_CODE_EXTS,
    POLYGLOT_FOLD_AXES, POLYGLOT_FORBIDDEN_HOST_PROBE_TOKENS, POLYGLOT_PYTHON_FORBIDDEN_IMPORTS,
};
use crate::scanner::{RepoTree, scan_polyglot_terminals};

fn find_unescaped_triple(s: &str, delim: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let d_bytes = delim.as_bytes();
    let mut i = 0usize;
    while i + 3 <= bytes.len() {
        if bytes[i] == b'\\' {
            let next_len = s[i + 1..].chars().next().map_or(0, char::len_utf8);
            i += 1 + next_len;
            continue;
        }
        if &bytes[i..i + 3] == d_bytes {
            return Some(i);
        }
        let ch_len = s[i..].chars().next().map_or(1, char::len_utf8);
        i += ch_len;
    }
    None
}

fn strip_python_docstrings_and_comments(source: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut in_docstring: Option<&str> = None;

    for (idx, raw) in source.lines().enumerate() {
        let lineno = idx + 1;
        let mut line = raw;
        if let Some(delim) = in_docstring {
            if let Some(pos) = find_unescaped_triple(line, delim) {
                line = &line[pos + 3..];
                in_docstring = None;
            } else {
                continue;
            }
        }
        let mut active = String::with_capacity(line.len());
        let bytes = line.as_bytes();
        let mut i = 0usize;
        let mut in_single = false;
        let mut in_double = false;
        while i < bytes.len() {
            if !in_single && !in_double {
                let triple = if line[i..].starts_with("\"\"\"") {
                    Some("\"\"\"")
                } else if line[i..].starts_with("'''") {
                    Some("'''")
                } else {
                    None
                };
                if let Some(delim) = triple {
                    // Strip standalone docstrings only; keep value expressions (`x = """..."""`)
                    // so host-probe scanning catches triple-quoted string payloads.
                    if active.trim().is_empty() {
                        if let Some(close) = find_unescaped_triple(&line[i + 3..], delim) {
                            i += 6 + close;
                            continue;
                        }
                        in_docstring = Some(delim);
                        break;
                    }
                    active.push_str(delim);
                    i += 3;
                    continue;
                }
                if bytes[i] == b'#' {
                    break;
                }
            }
            let b = bytes[i];
            if in_single || in_double {
                if b == b'\\' && i + 1 < bytes.len() {
                    active.push('\\');
                    if let Some(esc_ch) = line[i + 1..].chars().next() {
                        active.push(esc_ch);
                        i += 1 + esc_ch.len_utf8();
                    } else {
                        i += 1;
                    }
                    continue;
                }
                if (in_single && b == b'\'') || (in_double && b == b'"') {
                    in_single = false;
                    in_double = false;
                }
            } else if b == b'\'' {
                in_single = true;
            } else if b == b'"' {
                in_double = true;
            }
            let ch = line[i..].chars().next().unwrap_or(' ');
            active.push(ch);
            i += ch.len_utf8();
        }
        if !active.trim().is_empty() {
            out.push((lineno, active));
        }
    }
    out
}

fn strip_python_quoted_literals(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut quote: Option<u8> = None;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == b'\\' && i + 1 < bytes.len() {
                let next_len = line[i + 1..].chars().next().map_or(0, char::len_utf8);
                i += 1 + next_len;
                continue;
            }
            if b == q {
                quote = None;
            }
            let ch_len = line[i..].chars().next().map_or(1, char::len_utf8);
            i += ch_len;
            continue;
        }
        if b == b'\'' || b == b'"' {
            quote = Some(b);
            out.push(' ');
            i += 1;
            continue;
        }
        let ch = line[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn strip_kw_ws<'a>(s: &'a str, kw: &str) -> Option<&'a str> {
    let rest = s.strip_prefix(kw)?;
    let first = rest.chars().next()?;
    first.is_ascii_whitespace().then(|| rest.trim_start())
}

fn check_python_statement(rel: &str, lineno: usize, stmt: &str, violations: &mut Vec<String>) {
    let trimmed = stmt.trim();
    if trimmed.is_empty() {
        return;
    }
    if let Some(rest) = strip_kw_ws(trimmed, "import") {
        for part in rest.split(',') {
            let root = part
                .trim()
                .split(|c: char| c.is_ascii_whitespace() || c == '.')
                .next()
                .unwrap_or("");
            if POLYGLOT_PYTHON_FORBIDDEN_IMPORTS.contains(&root) {
                violations.push(format!(
                    "Polyglot terminal gate: {rel}:{lineno}: forbidden thin-terminal Python \
                     import `{root}`"
                ));
            }
        }
    } else if let Some(rest) = strip_kw_ws(trimmed, "from") {
        let root = rest
            .split(|c: char| c.is_ascii_whitespace() || c == '.')
            .next()
            .unwrap_or("");
        if POLYGLOT_PYTHON_FORBIDDEN_IMPORTS.contains(&root) {
            violations.push(format!(
                "Polyglot terminal gate: {rel}:{lineno}: forbidden thin-terminal Python \
                 import `{root}`"
            ));
        }
    }
    if trimmed.contains("__import__(") {
        violations.push(format!(
            "Polyglot terminal gate: {rel}:{lineno}: dynamic `__import__` is forbidden in thin \
             binding production code"
        ));
    }
    let after_assert = strip_kw_ws(trimmed, "assert").or_else(|| {
        trimmed
            .strip_prefix("assert(")
            .map(|_| &trimmed["assert".len()..])
    });
    if let Some(rest) = after_assert
        && (rest.contains('(') || rest.contains(":="))
    {
        violations.push(format!(
            "Polyglot terminal gate: {rel}:{lineno}: call- or assignment-bearing production \
             `assert` is forbidden (silently stripped under `python -O`; raise an explicit \
             exception instead)"
        ));
    }
}

fn check_python_code_line(rel: &str, lineno: usize, line: &str, violations: &mut Vec<String>) {
    let stripped = strip_python_quoted_literals(line);
    for semi_part in stripped.split(';') {
        check_python_statement(rel, lineno, semi_part, violations);
        if let Some((_, inline_suite)) = semi_part.split_once(':')
            && !inline_suite.trim().is_empty()
        {
            check_python_statement(rel, lineno, inline_suite, violations);
        }
    }
}

/// Audits a single Bucket 1 production file inside `ffi/bindings/` for LF/BOM hygiene,
/// forbidden host physical probes / OS-dependent basenames, and Python thin-terminal defects.
pub fn audit_polyglot_prod_source(rel: &str, bytes: &[u8]) -> Vec<String> {
    let mut violations = Vec::new();
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        violations.push(format!(
            "Polyglot terminal gate: {rel}: UTF-8 BOM is forbidden"
        ));
    }
    let Ok(source) = std::str::from_utf8(bytes) else {
        violations.push(format!(
            "Polyglot terminal gate: {rel}: file is not valid UTF-8"
        ));
        return violations;
    };
    if source.contains('\r') {
        violations.push(format!(
            "Polyglot terminal gate: {rel}: CR (`\\r`) is forbidden (use pure LF)"
        ));
    }

    let rel_lower = rel.to_ascii_lowercase();
    let is_python = rel_lower.ends_with(".py") || rel_lower.ends_with(".pyw");
    let active_lines: Vec<(usize, String)> = if is_python {
        strip_python_docstrings_and_comments(source)
    } else {
        source
            .lines()
            .enumerate()
            .filter_map(|(idx, raw)| {
                let code = raw.split("//").next().unwrap_or(raw).trim();
                (!code.is_empty()).then(|| (idx + 1, code.to_string()))
            })
            .collect()
    };

    for (lineno, line) in &active_lines {
        let lower = line.to_ascii_lowercase();
        for &tok in POLYGLOT_FORBIDDEN_HOST_PROBE_TOKENS {
            if lower.contains(tok) {
                violations.push(format!(
                    "Polyglot terminal gate: {rel}:{lineno}: forbidden host-probe or \
                     OS-dependent basename token `{tok}` in thin binding production code"
                ));
            }
        }
        if is_python {
            check_python_code_line(rel, *lineno, line, &mut violations);
        }
    }
    violations
}

fn audit_polyglot_test_hygiene(rel: &str, bytes: &[u8]) -> Vec<String> {
    let mut violations = Vec::new();
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        violations.push(format!(
            "Polyglot terminal gate: {rel}: UTF-8 BOM is forbidden"
        ));
    }
    match std::str::from_utf8(bytes) {
        Ok(text) => {
            if text.contains('\r') {
                violations.push(format!(
                    "Polyglot terminal gate: {rel}: CR (`\\r`) is forbidden (use pure LF)"
                ));
            }
        }
        Err(_) => violations.push(format!(
            "Polyglot terminal gate: {rel}: test file is not valid UTF-8"
        )),
    }
    violations
}

/// Runs the `ffi/`-only single polyglot terminal gate across the scanned [`RepoTree`].
pub fn check_polyglot_terminal_boundary(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let report = scan_polyglot_terminals(
        repo_root,
        tree,
        POLYGLOT_CODE_EXTS,
        FFI_C_HEADER_EXTS,
        FFI_C_CPP_CODE_EXTS,
        BINARY_OR_NON_LF_EXTS,
        POLYGLOT_FOLD_AXES,
    );
    let mut violations = Vec::new();

    for rel in &report.unreadable_files {
        violations.push(format!(
            "Polyglot terminal gate: failed to read tracked file `{rel}`"
        ));
    }
    for rel in &report.outside_ffi_code {
        violations.push(format!(
            "Polyglot terminal gate: non-Rust executable file `{rel}` is forbidden outside \
             `ffi/` (Rust-First boundary)"
        ));
    }
    for rel in &report.outside_ffi_shebang {
        violations.push(format!(
            "Polyglot terminal gate: shebang (`#!`) executable script `{rel}` is forbidden \
             outside `ffi/` (Rust-First boundary)"
        ));
    }
    for rel in &report.misplaced_ffi_code {
        violations.push(format!(
            "Polyglot terminal gate: misplaced non-Rust code `{rel}` inside `ffi/` (place \
             bindings under `ffi/bindings/<lang>/` or `ffi/bindings/{{native,vm,script,wasm}}/\
             <lang>/`, and C/C++ under `ffi/{{include,examples,tests}}/`)"
        ));
    }

    let has_folded = report.binding_units.iter().any(|u| u.is_folded);
    let has_flat = report.binding_units.iter().any(|u| !u.is_folded);
    if has_folded && has_flat {
        violations.push(
            "Polyglot terminal gate: `ffi/bindings/` must not mix flat `<lang>/` units with \
             `4^d` folded `{native,vm,script,wasm}/<lang>/` units"
                .to_string(),
        );
    }

    for unit in &report.binding_units {
        if unit.prod_files.len() > MAX_POLYGLOT_PROD_FILES_PER_UNIT {
            violations.push(format!(
                "Polyglot terminal gate ({}): {} production files exceed Width-4 cap <= \
                 {MAX_POLYGLOT_PROD_FILES_PER_UNIT}",
                unit.root,
                unit.prod_files.len()
            ));
        }
        let mut prod_total = 0usize;
        for (rel, lines) in &unit.prod_files {
            prod_total += *lines;
            if *lines > MAX_POLYGLOT_FILE_LINES {
                violations.push(format!(
                    "Polyglot terminal gate ({}): `{rel}` has {lines} lines (ceiling <= \
                     {MAX_POLYGLOT_FILE_LINES})",
                    unit.root
                ));
            }
            match fs::read(repo_root.join(rel)) {
                Ok(bytes) => violations.extend(audit_polyglot_prod_source(rel, &bytes)),
                Err(e) => violations.push(format!(
                    "Polyglot terminal gate ({}): failed reading `{rel}`: {e}",
                    unit.root
                )),
            }
        }
        if prod_total > MAX_POLYGLOT_PROD_TOTAL_LINES_PER_UNIT {
            violations.push(format!(
                "Polyglot terminal gate ({}): total production lines {prod_total} exceed \
                 calibrated thin-terminal ceiling <= {MAX_POLYGLOT_PROD_TOTAL_LINES_PER_UNIT}",
                unit.root
            ));
        }
        for (rel, lines) in &unit.test_files {
            if *lines > MAX_POLYGLOT_FILE_LINES {
                violations.push(format!(
                    "Polyglot terminal gate ({}): test file `{rel}` has {lines} lines \
                     (ceiling <= {MAX_POLYGLOT_FILE_LINES})",
                    unit.root
                ));
            }
            match fs::read(repo_root.join(rel)) {
                Ok(bytes) => violations.extend(audit_polyglot_test_hygiene(rel, &bytes)),
                Err(e) => violations.push(format!(
                    "Polyglot terminal gate ({}): failed reading `{rel}`: {e}",
                    unit.root
                )),
            }
        }
    }

    violations
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;
    use crate::scanner::RepoFile;

    fn make_temp_dir(label: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "liminika_polyglot_{label}_{}_{nanos}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir temp dir");
        dir
    }

    fn write_rel(root: &Path, rel: &str, bytes: &[u8]) -> RepoFile {
        let full = root.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("mkdir parent");
        }
        fs::write(&full, bytes).expect("write fixture");
        RepoFile {
            rel: rel.to_string(),
            size_bytes: bytes.len() as u64,
        }
    }

    #[test]
    fn live_repo_passes_polyglot_terminal_boundary_with_zero_outside_ffi() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let tree = RepoTree::scan(root).expect("scan repo");
        let hits = check_polyglot_terminal_boundary(root, &tree);
        assert!(
            hits.is_empty(),
            "live repo failed polyglot terminal gate: {hits:?}"
        );
    }

    #[test]
    fn rejects_non_rust_code_and_shebang_scripts_outside_ffi_without_false_positives() {
        let tmp = make_temp_dir("outside");
        let files = vec![
            write_rel(&tmp, "Cargo.toml", b"[workspace]\n"),
            write_rel(&tmp, "docs/guide.md", b"# Guide\n"),
            write_rel(&tmp, "tools/bench/packs/manifest.json", b"{}\n"),
            write_rel(
                &tmp,
                "substrate/abstraction/liminal/src/lib.rs",
                b"#![no_std]\npub fn ok() {}\n",
            ),
            write_rel(&tmp, "tools/bench/stray_helper.py", b"print('bad')\n"),
            write_rel(&tmp, "tools/helper", b"#!/usr/bin/env python3\nprint(1)\n"),
            write_rel(&tmp, "ffi/stray.py", b"x = 1\n"),
            write_rel(&tmp, "ffi/include/bad.py", b"x = 1\n"),
            write_rel(&tmp, "ffi/bindings/stray.py", b"x = 1\n"),
        ];
        let tree = RepoTree::from_parts(files, 128, true);
        let hits = check_polyglot_terminal_boundary(&tmp, &tree);
        let _ = fs::remove_dir_all(&tmp);

        for needle in [
            "tools/bench/stray_helper.py",
            "shebang (`#!`) executable script `tools/helper`",
            "misplaced non-Rust code `ffi/stray.py`",
            "misplaced non-Rust code `ffi/include/bad.py`",
            "misplaced non-Rust code `ffi/bindings/stray.py`",
        ] {
            assert!(
                hits.iter().any(|h| h.contains(needle)),
                "expected hit containing `{needle}`, got: {hits:?}"
            );
        }
        for clean in [
            "Cargo.toml",
            "docs/guide.md",
            "manifest.json",
            "substrate/abstraction/liminal/src/lib.rs",
        ] {
            assert!(
                !hits.iter().any(|h| h.contains(clean)),
                "unexpected false positive on `{clean}`: {hits:?}"
            );
        }
    }

    #[test]
    fn leaf_units_support_flat_and_folded_4d_layouts_without_mis_splitting_internal_packages() {
        let tmp = make_temp_dir("folded");
        let files = vec![
            write_rel(
                &tmp,
                "ffi/bindings/script/python/liminika_ffi/__init__.py",
                b"from . import _abi\n",
            ),
            write_rel(
                &tmp,
                "ffi/bindings/script/python/liminika_ffi/_abi.py",
                b"import ctypes\n",
            ),
            write_rel(
                &tmp,
                "ffi/bindings/script/python/tests/test_adversarial.py",
                b"import unittest\n",
            ),
            write_rel(
                &tmp,
                "ffi/bindings/native/zig/src/binding.zig",
                b"pub const V: u32 = 1;\n",
            ),
            write_rel(&tmp, "ffi/bindings/native/zig/build.zig.zon", b".{}\n"),
        ];
        let tree = RepoTree::from_parts(files, 128, true);
        let report = scan_polyglot_terminals(
            &tmp,
            &tree,
            POLYGLOT_CODE_EXTS,
            FFI_C_HEADER_EXTS,
            FFI_C_CPP_CODE_EXTS,
            BINARY_OR_NON_LF_EXTS,
            POLYGLOT_FOLD_AXES,
        );
        assert_eq!(report.binding_units.len(), 2);
        let py = report
            .binding_units
            .iter()
            .find(|u| u.root == "ffi/bindings/script/python")
            .expect("folded python unit");
        assert_eq!(py.prod_files.len(), 2);
        assert_eq!(py.test_files.len(), 1);
        assert!(check_polyglot_terminal_boundary(&tmp, &tree).is_empty());

        // Mixing flat and folded layouts fails closed.
        let mut mixed_files = tree.files.clone();
        mixed_files.push(write_rel(
            &tmp,
            "ffi/bindings/ruby/lib.rb",
            b"module M; end\n",
        ));
        let mixed_tree = RepoTree::from_parts(mixed_files, 200, true);
        let mixed_hits = check_polyglot_terminal_boundary(&tmp, &mixed_tree);
        assert!(
            mixed_hits
                .iter()
                .any(|h| h.contains("must not mix flat `<lang>/` units")),
            "expected mixed-layout rejection, got: {mixed_hits:?}"
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn enforces_bucket_caps_and_thin_terminal_defect_class_bans() {
        let tmp = make_temp_dir("caps");
        let files = vec![
            write_rel(&tmp, "ffi/bindings/python/pkg/a.py", b"x = 1\n"),
            write_rel(&tmp, "ffi/bindings/python/pkg/b.py", b"x = 2\n"),
            write_rel(&tmp, "ffi/bindings/python/pkg/c.py", b"x = 3\n"),
            write_rel(&tmp, "ffi/bindings/python/pkg/d.py", b"x = 4\n"),
            write_rel(&tmp, "ffi/bindings/python/pkg/e.py", b"x = 5\n"),
        ];
        let tree = RepoTree::from_parts(files, 128, true);
        let cap_hits = check_polyglot_terminal_boundary(&tmp, &tree);
        assert!(
            cap_hits
                .iter()
                .any(|h| h.contains("5 production files exceed Width-4 cap")),
            "expected >4 prod file rejection, got: {cap_hits:?}"
        );
        let _ = fs::remove_dir_all(&tmp);

        let bad_py = concat!(
            "import subprocess\n",
            "from locale import getpreferredencoding\n",
            "def f(x, p):\n",
            "    _ = os.path.basename(p)\n",
            "    _ = 'powercfg'\n",
            "    assert check_valid(x)\n",
            "    assert (y := compute())\n",
        );
        let src_hits =
            audit_polyglot_prod_source("ffi/bindings/python/pkg/bad.py", bad_py.as_bytes());
        for needle in [
            "import `subprocess`",
            "import `locale`",
            "os.path.basename",
            "powercfg",
            "production `assert`",
        ] {
            assert!(
                src_hits.iter().any(|h| h.contains(needle)),
                "expected hit `{needle}`, got: {src_hits:?}"
            );
        }

        // Pure mypy narrowing assert (even with parenthesized message string) and UTF-8 escapes
        // inside strings must NOT panic or false-positive.
        let clean_py = concat!(
            "\"\"\"Never use subprocess, locale, or powercfg here.\"\"\"\n",
            "# os.path.basename is avoided\n",
            "import ctypes\n",
            "def ok(sec_array):\n",
            "    s = \"\\\u{2014}\"\n",
            "    assert sec_array is not None, \"invalid (null)\"\n",
            "    return sec_array, s\n",
        );
        assert!(
            audit_polyglot_prod_source("ffi/bindings/python/pkg/ok.py", clean_py.as_bytes())
                .is_empty()
        );

        // Adversarial bypass controls: uppercase .PY, chained/tab/inline imports, __import__,
        // assert(...), and triple-quoted value expressions carrying host-probe tokens.
        let bypass_py = concat!(
            "x = 1; import subprocess\n",
            "if True: import\timportlib\n",
            "m = __import__('socket')\n",
            "cmd = \"\"\"powercfg\"\"\"\n",
            "assert(check_valid(x))\n",
        );
        let bypass_hits =
            audit_polyglot_prod_source("ffi/bindings/python/pkg/BAD.PY", bypass_py.as_bytes());
        for needle in [
            "import `subprocess`",
            "import `importlib`",
            "__import__",
            "powercfg",
            "production `assert`",
        ] {
            assert!(
                bypass_hits.iter().any(|h| h.contains(needle)),
                "expected bypass hit `{needle}`, got: {bypass_hits:?}"
            );
        }
    }
}
