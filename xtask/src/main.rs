// name: xtask/src/main.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-dependency Rust `xtask` CLI for LiminiKa `v0.7` architecture verification, single-ledger
//! `invariants.rs` magic-number prohibition, domain-agnostic purity gates, and repository hygiene.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod cpp_check;
mod fix;
mod scanner;
mod v07_gates;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use crate::cpp_check::CppCheckMode;
use crate::fix::FixMode;

#[derive(Default)]
struct CliArgs {
    check: bool,
    check_cpp: Option<CppCheckMode>,
    fix: bool,
    hotspots: bool,
    mermaid_workspace: bool,
    output: Option<PathBuf>,
    help: bool,
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask crate must reside directly under workspace root")
        .to_path_buf()
}

fn print_help() {
    println!(
        "Usage: cargo xtask [OPTIONS]\n\
         \n\
         Verify LiminiKa v0.7 unidirectional layer DAG, single-ledger invariants.rs magic-number\n\
         prohibition, #![no_std]/zero-float/domain-agnostic purity gates, and repository hygiene.\n\
         \n\
         Options:\n\
           --check              Verify active v0.7 crates (liminal, kernel, core, adapter, xtask) (default).\n\
           --check-cpp[=MODE]   Optional read-only C11/C++20 syntax check (`native` or `wsl`).\n\
           --fix                Normalize LF line endings, two-line SPDX headers, and formatting\n\
                                (combine with `--check` for read-only LF & header verification).\n\
           --hotspots           Print active v0.7 production LOC per file.\n\
           --mermaid-workspace  Emit Mermaid flowchart TD of active v0.7 workspace crates.\n\
           --output <PATH>      Optional output path for `--mermaid-workspace`.\n\
           -h, --help           Show this help message."
    );
}

fn parse_args<I: IntoIterator<Item = String>>(iter: I) -> Result<CliArgs, String> {
    let mut args = CliArgs::default();
    let mut it = iter.into_iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--check" => args.check = true,
            "--fix" => args.fix = true,
            "--check-cpp" | "--check-cpp=native" => args.check_cpp = Some(CppCheckMode::Native),
            "--check-cpp=wsl" => args.check_cpp = Some(CppCheckMode::Wsl),
            s if s.starts_with("--check-cpp=") => {
                return Err(format!(
                    "invalid value for `--check-cpp`: `{s}` (expected `--check-cpp` or `--check-cpp=wsl`)"
                ));
            }
            "--hotspots" => args.hotspots = true,
            "--mermaid-workspace" => args.mermaid_workspace = true,
            "--output" => {
                let Some(path) = it.next() else {
                    return Err("missing value for `--output`".to_string());
                };
                args.output = Some(PathBuf::from(path));
            }
            "-h" | "--help" => args.help = true,
            other => return Err(format!("unknown argument `{other}` (use `--help`)")),
        }
    }
    if !args.help
        && !(args.check
            || args.fix
            || args.check_cpp.is_some()
            || args.hotspots
            || args.mermaid_workspace)
    {
        args.check = true;
    }
    Ok(args)
}

fn emit_diagram(
    content: &str,
    output_path: Option<&Path>,
    label: &str,
    printed_any: bool,
) -> Result<bool, String> {
    if let Some(path) = output_path {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("create dir failed: {e}"))?;
        }
        fs::write(path, content.as_bytes()).map_err(|e| format!("write failed: {e}"))?;
        println!(
            "\nWrote {label} to {}",
            path.to_string_lossy().replace('\\', "/")
        );
        return Ok(printed_any);
    }
    if printed_any {
        println!();
    }
    print!("{content}");
    Ok(true)
}

fn main() -> ExitCode {
    let args = match parse_args(env::args().skip(1)) {
        Ok(parsed) => parsed,
        Err(msg) => {
            eprintln!("Error: {msg}");
            return ExitCode::from(2);
        }
    };
    if args.help {
        print_help();
        return ExitCode::SUCCESS;
    }

    let root = repo_root();
    let mut exit_code = ExitCode::SUCCESS;
    let mut printed_any = false;

    if args.fix {
        let mode = if args.check {
            FixMode::Check
        } else {
            FixMode::Apply
        };
        match fix::run_fix(&root, mode) {
            Ok(summary) => {
                if mode == FixMode::Check && !summary.violations.is_empty() {
                    exit_code = ExitCode::FAILURE;
                }
            }
            Err(err) => {
                eprintln!("Error: {err}");
                exit_code = ExitCode::FAILURE;
            }
        }
        printed_any = true;
    }

    if args.check && !args.fix {
        let violations = v07_gates::run_v07_checks(&root);
        if !violations.is_empty() {
            println!("Error: v0.7 architecture, purity, invariants ledger, or hygiene violation:");
            for v in violations {
                println!("  {v}");
            }
            exit_code = ExitCode::FAILURE;
        } else {
            println!(
                "All v0.7 DAG, zero-external-dep, #![no_std]/zero-float/domain-agnostic purity, \
                 single-ledger invariants.rs magic-number, and file hygiene gates passed \
                 (0 violations)."
            );
        }
        printed_any = true;
    }

    if let Some(cpp_mode) = args.check_cpp {
        if printed_any {
            println!();
        }
        if let Err(err) = cpp_check::run_cpp_checks(&root, cpp_mode) {
            eprintln!("Error: {err}");
            exit_code = ExitCode::FAILURE;
        }
        printed_any = true;
    }

    if args.hotspots {
        if printed_any {
            println!();
        }
        print!("{}", v07_gates::format_v07_hotspots(&root));
        printed_any = true;
    }

    if args.mermaid_workspace {
        let is_markdown = args
            .output
            .as_deref()
            .and_then(|p| p.extension().and_then(|e| e.to_str()))
            .is_some_and(|ext| ext.eq_ignore_ascii_case("md"));
        let rendered = if is_markdown {
            v07_gates::render_v07_architecture_map_md(&root)
        } else {
            v07_gates::render_v07_mermaid_workspace(&root)
        };
        if let Err(e) = emit_diagram(
            &rendered,
            args.output.as_deref(),
            "workspace Mermaid diagram",
            printed_any,
        ) {
            eprintln!("Error: {e}");
            return ExitCode::FAILURE;
        }
    }

    exit_code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scanner_handles_c_strings_raw_strings_nested_comments_and_lifetimes() {
        let src = r####"
// line comment with UTF-8 em-dash — /* unmatched and "quote"
/* outer /* nested */ still comment */
pub fn demo<'a, 'static_like>(x: &'a str) -> (&'static std::ffi::CStr, char) {
    let _c = c"hello \"world\" // not comment";
    let _cr = cr#"raw c string /* not comment */ "#;
    let _br = br##"raw byte #""# string"##;
    let _ch = '\n';
    let _bch = b'x';
    (c"ok", 'a')
}
"####;
        let no_comments = scanner::strip_comments_preserve_lines(src);
        assert!(!no_comments.contains("nested"));
        assert!(no_comments.contains("c\"hello"));
        assert!(no_comments.contains("cr#\"raw c string"));

        let no_literals = scanner::strip_literals_preserve_lines(&no_comments);
        assert!(!no_literals.contains("not comment"));
        assert!(no_literals.contains("'a"));
        assert!(no_literals.contains("'static"));
        assert_eq!(src.lines().count(), no_literals.lines().count());
    }

    #[test]
    fn scanner_blanks_cfg_test_modules_and_strips_attributes_preserving_lines() {
        let src = concat!(
            "#[repr(C, align(64))]\n",
            "pub struct Demo(u8);\n",
            "#[cfg(test)]\n",
            "mod tests {\n",
            "    const MAGIC: u8 = 42;\n",
            "}\n",
            "fn prod_b() {}\n",
        );
        let stripped = scanner::extract_non_test_code(src);
        let no_attrs = scanner::strip_attributes_preserve_lines(&stripped);
        assert!(no_attrs.contains("Demo"));
        assert!(no_attrs.contains("prod_b"));
        assert!(!no_attrs.contains("64"));
        assert!(!no_attrs.contains("42"));
        assert_eq!(src.lines().count(), no_attrs.lines().count());
    }

    #[test]
    fn parse_args_handles_v07_flags() {
        let def = parse_args(Vec::<String>::new()).unwrap();
        assert!(def.check);
        assert!(def.check_cpp.is_none());

        let fix_check = parse_args(vec!["--fix".to_string(), "--check".to_string()]).unwrap();
        assert!(fix_check.fix);
        assert!(fix_check.check);

        let hotspots = parse_args(vec!["--hotspots".to_string()]).unwrap();
        assert!(hotspots.hotspots);
        assert!(!hotspots.check);

        assert!(parse_args(vec!["--check-cpp=bogus".to_string()]).is_err());
    }
}
