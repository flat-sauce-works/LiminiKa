// name: apps/liminika/cli/src/parse.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-external-dependency CLI argument parser (`0 std::fs`, `0 std::env`, `0 unsafe`).

use std::path::PathBuf;

use liminika_runtime::{
    DEFAULT_SIMULATION_STEPS, EXT_BLUEPRINT, EXT_PACKAGE, HashScheme, MAX_SIMULATION_STEPS,
};

use crate::commands::{CliCommand, CliError};
use crate::env_cmd::parse_env_args;
use crate::serve::parse_serve_args;
use crate::verify_conformance::parse_verify_conformance_args;

/// Parses an iterator of CLI argument strings (excluding `argv[0]`) into a [`CliCommand`].
///
/// # Errors
/// Returns [`CliError::Usage`] on unknown commands, unknown flags, or missing required values.
pub fn parse_cli_args<I, S>(args: I) -> Result<CliCommand, CliError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut it = args.into_iter().map(|s| s.as_ref().to_string());
    let Some(cmd) = it.next() else {
        return Ok(CliCommand::Help);
    };

    match cmd.as_str() {
        "-h" | "--help" | "help" => Ok(CliCommand::Help),
        "-V" | "--version" | "version" => Ok(CliCommand::Version),
        "check" => parse_check_args(&mut it),
        "pack" => parse_pack_args(&mut it),
        "verify" => parse_verify_args(&mut it),
        "inspect" => parse_inspect_args(&mut it),
        "keygen" => parse_keygen_args(&mut it),
        "init" => parse_init_args(&mut it),
        "hash" => parse_hash_args(&mut it),
        "env" => parse_env_args(&mut it),
        "serve" => parse_serve_args(&mut it),
        other => Err(CliError::Usage(format!(
            "unknown subcommand '{other}' (run `liminika --help`)"
        ))),
    }
}

fn parse_check_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut input: Option<PathBuf> = None;
    let mut detach_local = false;
    let mut json = false;
    for arg in it.by_ref() {
        match arg.as_str() {
            "--detach-local" => {
                if detach_local {
                    return Err(CliError::Usage(
                        "duplicate `--detach-local` flag on `check`".to_string(),
                    ));
                }
                detach_local = true;
            }
            "--json" => {
                if json {
                    return Err(CliError::Usage(
                        "duplicate `--json` flag on `check`".to_string(),
                    ));
                }
                json = true;
            }
            "-h" | "--help" => return Ok(CliCommand::Help),
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{s}' for `check`")));
            }
            path => {
                if input.is_some() {
                    return Err(CliError::Usage(format!(
                        "`check` accepts exactly one <file.{EXT_BLUEPRINT}> argument"
                    )));
                }
                input = Some(PathBuf::from(path));
            }
        }
    }
    let Some(input) = input else {
        return Err(CliError::Usage(format!(
            "liminika check <file.{EXT_BLUEPRINT}> [--detach-local] [--json]"
        )));
    };
    Ok(CliCommand::Check {
        input,
        detach_local,
        json,
    })
}

fn parse_pack_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut detach_local = false;
    let mut hash: Option<HashScheme> = None;
    let mut sign_key: Option<PathBuf> = None;
    let mut asset_root: Option<PathBuf> = None;
    let mut json = false;

    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--out" | "-o" => {
                if output.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--out` flag on `pack`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage(format!("missing value for `--out <out.{EXT_PACKAGE}>`"))
                })?;
                output = Some(PathBuf::from(val));
            }
            "--detach-local" => {
                if detach_local {
                    return Err(CliError::Usage(
                        "duplicate `--detach-local` flag on `pack`".to_string(),
                    ));
                }
                detach_local = true;
            }
            "--hash" => {
                if hash.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--hash` flag on `pack`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--hash blake3`".to_string())
                })?;
                hash = Some(parse_hash_scheme(&val)?);
            }
            "--sign-key" => {
                if sign_key.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--sign-key` flag on `pack`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--sign-key <key>`".to_string())
                })?;
                sign_key = Some(PathBuf::from(val));
            }
            "--asset-root" => {
                if asset_root.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--asset-root` flag on `pack`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--asset-root <dir>`".to_string())
                })?;
                asset_root = Some(PathBuf::from(val));
            }
            "--json" => {
                if json {
                    return Err(CliError::Usage(
                        "duplicate `--json` flag on `pack`".to_string(),
                    ));
                }
                json = true;
            }
            "-h" | "--help" => return Ok(CliCommand::Help),
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{s}' for `pack`")));
            }
            path => {
                if input.is_some() {
                    return Err(CliError::Usage(format!(
                        "`pack` accepts one positional <file.{EXT_BLUEPRINT}>; \
                         use `--out <out.{EXT_PACKAGE}>`"
                    )));
                }
                input = Some(PathBuf::from(path));
            }
        }
    }

    let (Some(input), Some(output)) = (input, output) else {
        return Err(CliError::Usage(format!(
            "liminika pack <file.{EXT_BLUEPRINT}> --out <out.{EXT_PACKAGE}> [--detach-local] \
             [--hash blake3] [--sign-key <key>] [--asset-root <dir>] [--json]"
        )));
    };
    Ok(CliCommand::Pack {
        input,
        output,
        detach_local,
        hash: hash.unwrap_or_default(),
        sign_key,
        asset_root,
        json,
    })
}

fn has_verify_conformance_flag(raw_args: &[String]) -> bool {
    let mut idx = 0usize;
    while idx < raw_args.len() {
        match raw_args[idx].as_str() {
            "--conformance" => return true,
            "--pubkey" | "--steps" | "--target" | "--seed" | "--seeds" => {
                idx += 2;
            }
            _ => {
                idx += 1;
            }
        }
    }
    false
}

fn parse_verify_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let raw_args: Vec<String> = it.collect();
    if has_verify_conformance_flag(&raw_args) {
        return parse_verify_conformance_args(&raw_args);
    }
    let mut it = raw_args.into_iter();
    let mut input: Option<PathBuf> = None;
    let mut pubkey: Option<PathBuf> = None;
    let mut simulate = false;
    let mut map = false;
    let mut steps = DEFAULT_SIMULATION_STEPS;
    let mut steps_explicit = false;
    let mut json = false;

    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--pubkey" => {
                if pubkey.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--pubkey` flag on `verify`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--pubkey <pub>`".to_string())
                })?;
                pubkey = Some(PathBuf::from(val));
            }
            "--simulate" => {
                if simulate {
                    return Err(CliError::Usage(
                        "duplicate `--simulate` flag on `verify`".to_string(),
                    ));
                }
                simulate = true;
            }
            "--map" => {
                if map {
                    return Err(CliError::Usage(
                        "duplicate `--map` flag on `verify`".to_string(),
                    ));
                }
                map = true;
            }
            "--steps" => {
                if steps_explicit {
                    return Err(CliError::Usage(
                        "duplicate `--steps` flag on `verify`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--steps <N>`".to_string())
                })?;
                let parsed = val.parse::<usize>().map_err(|_| {
                    CliError::Usage(format!(
                        "invalid `--steps` value '{val}' (expected integer 1..={MAX_SIMULATION_STEPS})"
                    ))
                })?;
                if parsed == 0 || parsed > MAX_SIMULATION_STEPS {
                    return Err(CliError::Usage(format!(
                        "`--steps` value {parsed} out of range (expected 1..={MAX_SIMULATION_STEPS})"
                    )));
                }
                steps = parsed;
                steps_explicit = true;
            }
            "--json" => {
                if json {
                    return Err(CliError::Usage(
                        "duplicate `--json` flag on `verify`".to_string(),
                    ));
                }
                json = true;
            }
            "-h" | "--help" => return Ok(CliCommand::Help),
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{s}' for `verify`")));
            }
            path => {
                if input.is_some() {
                    return Err(CliError::Usage(format!(
                        "`verify` accepts exactly one <file.{EXT_PACKAGE}|file.{EXT_BLUEPRINT}> \
                         argument"
                    )));
                }
                input = Some(PathBuf::from(path));
            }
        }
    }

    let Some(input) = input else {
        return Err(CliError::Usage(format!(
            "liminika verify <file.{EXT_PACKAGE}|file.{EXT_BLUEPRINT}> [--pubkey <pub>] \
             [--simulate] [--map] [--steps N] [--json]"
        )));
    };
    if steps_explicit && !simulate {
        return Err(CliError::Usage(
            "`--steps` requires `--simulate` on `verify`".to_string(),
        ));
    }
    if map && !simulate {
        return Err(CliError::Usage(
            "`--map` requires `--simulate` on `verify`".to_string(),
        ));
    }
    Ok(CliCommand::Verify {
        input,
        pubkey,
        simulate,
        map,
        steps,
        json,
    })
}

fn parse_init_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut output: Option<PathBuf> = None;
    let mut force = false;
    let mut json = false;

    for arg in it.by_ref() {
        match arg.as_str() {
            "--force" => {
                if force {
                    return Err(CliError::Usage(
                        "duplicate `--force` flag on `init`".to_string(),
                    ));
                }
                force = true;
            }
            "--json" => {
                if json {
                    return Err(CliError::Usage(
                        "duplicate `--json` flag on `init`".to_string(),
                    ));
                }
                json = true;
            }
            "-h" | "--help" => return Ok(CliCommand::Help),
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{s}' for `init`")));
            }
            path => {
                if output.is_some() {
                    return Err(CliError::Usage(format!(
                        "`init` accepts exactly one <out.{EXT_BLUEPRINT}> argument"
                    )));
                }
                output = Some(PathBuf::from(path));
            }
        }
    }

    let Some(output) = output else {
        return Err(CliError::Usage(format!(
            "liminika init <out.{EXT_BLUEPRINT}> [--force] [--json]"
        )));
    };
    Ok(CliCommand::Init {
        output,
        force,
        json,
    })
}

fn parse_hash_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut input: Option<PathBuf> = None;
    let mut json = false;
    for arg in it.by_ref() {
        match arg.as_str() {
            "--json" => {
                if json {
                    return Err(CliError::Usage(
                        "duplicate `--json` flag on `hash`".to_string(),
                    ));
                }
                json = true;
            }
            "-h" | "--help" => return Ok(CliCommand::Help),
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{s}' for `hash`")));
            }
            path => {
                if input.is_some() {
                    return Err(CliError::Usage(
                        "`hash` accepts exactly one <file> argument".to_string(),
                    ));
                }
                input = Some(PathBuf::from(path));
            }
        }
    }
    let Some(input) = input else {
        return Err(CliError::Usage("liminika hash <file> [--json]".to_string()));
    };
    Ok(CliCommand::Hash { input, json })
}

fn parse_inspect_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut input: Option<PathBuf> = None;
    let mut mermaid = false;
    let mut detach_local = false;
    let mut json = false;

    for arg in it.by_ref() {
        match arg.as_str() {
            "--mermaid" => {
                if mermaid {
                    return Err(CliError::Usage(
                        "duplicate `--mermaid` flag on `inspect`".to_string(),
                    ));
                }
                mermaid = true;
            }
            "--detach-local" => {
                if detach_local {
                    return Err(CliError::Usage(
                        "duplicate `--detach-local` flag on `inspect`".to_string(),
                    ));
                }
                detach_local = true;
            }
            "--json" => {
                if json {
                    return Err(CliError::Usage(
                        "duplicate `--json` flag on `inspect`".to_string(),
                    ));
                }
                json = true;
            }
            "-h" | "--help" => return Ok(CliCommand::Help),
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{s}' for `inspect`")));
            }
            path => {
                if input.is_some() {
                    return Err(CliError::Usage(format!(
                        "`inspect` accepts exactly one <file.{EXT_BLUEPRINT}> argument"
                    )));
                }
                input = Some(PathBuf::from(path));
            }
        }
    }

    let Some(input) = input else {
        return Err(CliError::Usage(format!(
            "liminika inspect <file.{EXT_BLUEPRINT}> [--mermaid] [--detach-local] [--json]"
        )));
    };
    Ok(CliCommand::Inspect {
        input,
        mermaid,
        detach_local,
        json,
    })
}

fn parse_keygen_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut secret_out: Option<PathBuf> = None;
    let mut public_out: Option<PathBuf> = None;
    let mut force = false;
    let mut json = false;
    let mut positional: Vec<PathBuf> = Vec::new();

    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--secret" => {
                if secret_out.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--secret` flag on `keygen`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--secret <secret.key>`".to_string())
                })?;
                secret_out = Some(PathBuf::from(val));
            }
            "--public" => {
                if public_out.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--public` flag on `keygen`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--public <public.pub>`".to_string())
                })?;
                public_out = Some(PathBuf::from(val));
            }
            "--force" => {
                if force {
                    return Err(CliError::Usage(
                        "duplicate `--force` flag on `keygen`".to_string(),
                    ));
                }
                force = true;
            }
            "--json" => {
                if json {
                    return Err(CliError::Usage(
                        "duplicate `--json` flag on `keygen`".to_string(),
                    ));
                }
                json = true;
            }
            "-h" | "--help" => return Ok(CliCommand::Help),
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{s}' for `keygen`")));
            }
            path => positional.push(PathBuf::from(path)),
        }
    }

    if secret_out.is_none() && public_out.is_none() && positional.len() == 2 {
        secret_out = Some(positional[0].clone());
        public_out = Some(positional[1].clone());
    } else if !positional.is_empty() {
        return Err(CliError::Usage(
            "liminika keygen --secret <secret.key> --public <public.pub> [--force] [--json]"
                .to_string(),
        ));
    }

    let (Some(secret_out), Some(public_out)) = (secret_out, public_out) else {
        return Err(CliError::Usage(
            "liminika keygen --secret <secret.key> --public <public.pub> [--force] [--json]"
                .to_string(),
        ));
    };
    if secret_out == public_out {
        return Err(CliError::Usage(
            "`--secret` and `--public` must refer to distinct paths".to_string(),
        ));
    }
    Ok(CliCommand::Keygen {
        secret_out,
        public_out,
        force,
        json,
    })
}

fn parse_hash_scheme(raw: &str) -> Result<HashScheme, CliError> {
    match raw.to_ascii_lowercase().as_str() {
        "blake3" => Ok(HashScheme::Blake3),
        other => Err(CliError::Usage(format!(
            "unsupported hash scheme '{other}' (expected `blake3`)"
        ))),
    }
}
