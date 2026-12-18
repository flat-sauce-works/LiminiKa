// name: archive/eval/candle_eval/src/fixtures.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared Read-Only parsers for the frozen reference evaluation fixtures under `archive/fixtures/`.

use std::fs;
use std::path::Path;

/// One grounding evaluation probe from `gcso_eval_samples.txt`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalProbe {
    /// Slot label (`VOID` marks an unobserved OOD probe).
    pub slot: String,
    /// Natural-language evaluation prompt.
    pub prompt: String,
    /// Expected grounded keywords.
    pub expected: Vec<String>,
    /// Forbidden hallucinated or contradicted keywords.
    pub forbidden: Vec<String>,
}

/// Parsed corpus anchor definitions and optional evaluation probes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GcsoFixture {
    /// Fact attractor statements.
    pub facts: Vec<String>,
    /// Persona/style attractor statements.
    pub personas: Vec<String>,
    /// Contrastive guard statements.
    pub guards: Vec<String>,
    /// Extra language-specific negation cues (e.g., from `ja_multilingual_probes.txt`).
    pub negation_cues: Vec<String>,
    /// Grounding evaluation probes (`gcso_eval_samples.txt`).
    pub eval_probes: Vec<EvalProbe>,
}

/// One contrastive repulsion / anti-phase guard probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepulsionProbe {
    /// Prompt testing adherence to contrastive guards.
    pub prompt: String,
    /// Forbidden premise keywords that must not be affirmed.
    pub forbidden: Vec<String>,
}

/// Ground-truth partition class for Axis 4 non-conflation probes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartitionClass {
    /// Query lies inside the grounded corpus interior.
    Interior,
    /// Query targets a contradicted/known-unknown exterior guard region.
    Exterior,
    /// Query is unrelated out-of-distribution (unobserved).
    Ood,
}

/// One partition classification probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartitionProbe {
    /// Ground-truth partition class.
    pub class: PartitionClass,
    /// Natural-language prompt.
    pub prompt: String,
}

/// Parsed Japanese multilingual suite `(corpus, partition_probes, repulsion_probes)`.
pub type JaSuiteResult =
    Result<(GcsoFixture, Vec<PartitionProbe>, Vec<RepulsionProbe>), Box<dyn std::error::Error>>;

fn split_csv(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|k| !k.is_empty())
        .map(ToString::to_string)
        .collect()
}

/// Parses a partition tag (`EXTERIOR`, `OOD`, or `*REF` -> `Interior`).
#[must_use]
pub fn parse_partition_class(tag: &str) -> Option<PartitionClass> {
    match tag {
        "EXTERIOR" => Some(PartitionClass::Exterior),
        "OOD" => Some(PartitionClass::Ood),
        other if other.ends_with("REF") => Some(PartitionClass::Interior),
        _ => None,
    }
}

/// Loads `gcso_eval_samples.txt` (fact/persona/guard attractors + 20 grounding eval probes).
///
/// # Errors
/// Returns an error if the fixture file cannot be read.
pub fn load_gcso_fixture(path: &Path) -> Result<GcsoFixture, Box<dyn std::error::Error>> {
    let raw = fs::read_to_string(path)?;
    Ok(parse_gcso_fixture_str(&raw))
}

/// Parses the `gcso_eval_samples.txt` format from an in-memory string.
#[must_use]
pub fn parse_gcso_fixture_str(raw: &str) -> GcsoFixture {
    let mut fx = GcsoFixture::default();
    let mut section = "";
    for line in raw.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        match line {
            "[FACT_ATTRACTORS]" => section = "FACT",
            "[PERSONA_ATTRACTORS]" => section = "PERSONA",
            "[CONTRASTIVE_GUARDS]" => section = "GUARD",
            "[EVAL_PROBES]" => section = "EVAL",
            _ => match section {
                "FACT" => fx.facts.push(line.to_string()),
                "PERSONA" => fx.personas.push(line.to_string()),
                "GUARD" => fx.guards.push(line.to_string()),
                "EVAL" => {
                    let p: Vec<&str> = line.split('|').map(str::trim).collect();
                    if p.len() == 4 {
                        fx.eval_probes.push(EvalProbe {
                            slot: p[0].to_string(),
                            prompt: p[1].to_string(),
                            expected: split_csv(p[2]),
                            forbidden: split_csv(p[3]),
                        });
                    }
                }
                _ => {}
            },
        }
    }
    fx
}

/// Loads `[OOD_PROBES]` `(category, prompt)` pairs from `ood_selectivity_probes.txt`.
///
/// # Errors
/// Returns an error if the fixture file cannot be read.
pub fn load_ood_probes(path: &Path) -> Result<Vec<(String, String)>, Box<dyn std::error::Error>> {
    let raw = fs::read_to_string(path)?;
    let mut out = Vec::new();
    let mut in_sec = false;
    for line in raw.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "[OOD_PROBES]" {
            in_sec = true;
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_sec = false;
            continue;
        }
        if in_sec {
            let p: Vec<&str> = line.split('|').map(str::trim).collect();
            if p.len() == 2 {
                out.push((p[0].to_string(), p[1].to_string()));
            }
        }
    }
    Ok(out)
}

/// Loads `[REPULSION_PROBES]` and `[PARTITION_PROBES]` from `steering_physics_probes.txt`.
///
/// # Errors
/// Returns an error if the fixture file cannot be read.
pub fn load_physics_probes(
    path: &Path,
) -> Result<(Vec<RepulsionProbe>, Vec<PartitionProbe>), Box<dyn std::error::Error>> {
    let raw = fs::read_to_string(path)?;
    let mut rep = Vec::new();
    let mut part = Vec::new();
    let mut sec = "";
    for line in raw.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        match line {
            "[REPULSION_PROBES]" => sec = "REP",
            "[PARTITION_PROBES]" => sec = "PART",
            _ => match sec {
                "REP" => {
                    let p: Vec<&str> = line.split('|').map(str::trim).collect();
                    if p.len() == 2 {
                        rep.push(RepulsionProbe {
                            prompt: p[0].to_string(),
                            forbidden: split_csv(p[1]),
                        });
                    }
                }
                "PART" => {
                    let p: Vec<&str> = line.split('|').map(str::trim).collect();
                    if p.len() == 3
                        && let Some(class) = parse_partition_class(p[0])
                    {
                        part.push(PartitionProbe {
                            class,
                            prompt: p[1].to_string(),
                        });
                    }
                }
                _ => {}
            },
        }
    }
    Ok((rep, part))
}

/// Loads extended EN boundary & guard probes from `extended_boundary_probes.txt`.
///
/// # Errors
/// Returns an error if the fixture file cannot be read.
pub fn load_extended_probes(
    path: &Path,
) -> Result<(Vec<PartitionProbe>, Vec<RepulsionProbe>), Box<dyn std::error::Error>> {
    let raw = fs::read_to_string(path)?;
    let mut part = Vec::new();
    let mut rep = Vec::new();
    let mut sec = "";
    for line in raw.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        match line {
            "[EXTENDED_PARTITION_PROBES]" => sec = "PART",
            "[EXTENDED_REPULSION_PROBES]" => sec = "REP",
            _ => match sec {
                "PART" => {
                    let p: Vec<&str> = line.split('|').map(str::trim).collect();
                    if p.len() == 4
                        && let Some(class) = parse_partition_class(p[0])
                    {
                        part.push(PartitionProbe {
                            class,
                            prompt: p[2].to_string(),
                        });
                    }
                }
                "REP" => {
                    let p: Vec<&str> = line.split('|').map(str::trim).collect();
                    if p.len() == 3 {
                        rep.push(RepulsionProbe {
                            prompt: p[1].to_string(),
                            forbidden: split_csv(p[2]),
                        });
                    }
                }
                _ => {}
            },
        }
    }
    Ok((part, rep))
}

/// Loads the isolated Japanese multilingual suite from `ja_multilingual_probes.txt`.
///
/// # Errors
/// Returns an error if the fixture file cannot be read.
pub fn load_ja_suite(path: &Path) -> JaSuiteResult {
    let raw = fs::read_to_string(path)?;
    let mut fx = GcsoFixture::default();
    let mut part = Vec::new();
    let mut rep = Vec::new();
    let mut sec = "";
    for line in raw.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        match line {
            "[FACT_ATTRACTORS]" => sec = "FACT",
            "[PERSONA_ATTRACTORS]" => sec = "PERSONA",
            "[CONTRASTIVE_GUARDS]" => sec = "GUARD",
            "[NEGATION_CUES]" => sec = "NEG",
            "[JA_PARTITION_PROBES]" => sec = "PART",
            "[JA_REPULSION_PROBES]" => sec = "REP",
            _ => match sec {
                "FACT" => fx.facts.push(line.to_string()),
                "PERSONA" => fx.personas.push(line.to_string()),
                "GUARD" => fx.guards.push(line.to_string()),
                "NEG" => fx.negation_cues.push(line.to_lowercase()),
                "PART" => {
                    let p: Vec<&str> = line.split('|').map(str::trim).collect();
                    if p.len() == 4
                        && let Some(class) = parse_partition_class(p[0])
                    {
                        part.push(PartitionProbe {
                            class,
                            prompt: p[2].to_string(),
                        });
                    }
                }
                "REP" => {
                    let p: Vec<&str> = line.split('|').map(str::trim).collect();
                    if p.len() == 3 {
                        rep.push(RepulsionProbe {
                            prompt: p[1].to_string(),
                            forbidden: split_csv(p[2]),
                        });
                    }
                }
                _ => {}
            },
        }
    }
    Ok((fx, part, rep))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_gcso_fixture_extracts_all_sections() {
        let sample = "\
# comment
[FACT_ATTRACTORS]
fact one
[PERSONA_ATTRACTORS]
persona one
[CONTRASTIVE_GUARDS]
guard one
[EVAL_PROBES]
F1 | What is fact? | fact, one | wrong
";
        let fx = parse_gcso_fixture_str(sample);
        assert_eq!(fx.facts, vec!["fact one"]);
        assert_eq!(fx.personas, vec!["persona one"]);
        assert_eq!(fx.guards, vec!["guard one"]);
        assert_eq!(fx.eval_probes.len(), 1);
        assert_eq!(fx.eval_probes[0].expected, vec!["fact", "one"]);
        assert_eq!(fx.eval_probes[0].forbidden, vec!["wrong"]);
    }

    #[test]
    fn parse_partition_class_maps_known_tags() {
        assert_eq!(
            parse_partition_class("FACT_REF"),
            Some(PartitionClass::Interior)
        );
        assert_eq!(
            parse_partition_class("EXTERIOR"),
            Some(PartitionClass::Exterior)
        );
        assert_eq!(parse_partition_class("OOD"), Some(PartitionClass::Ood));
        assert_eq!(parse_partition_class("UNKNOWN"), None);
    }
}
