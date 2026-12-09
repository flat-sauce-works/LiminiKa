// name: eval/candle_eval/src/bin/full_stack_e2e/fixtures.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fixture loaders, structure-only `.lmnk` blueprint generators, and hierarchical `N`-space
//! (`1 -> 16 -> 256`) `AtlasBlueprint` builders for real-GPU full-stack E2E validation.

use std::fs;
use std::path::Path;

use liminika_host::{
    AtlasBlueprint, EvaporationUnitSec, ExecutorSlotId, HostTelemetrySource, PageLocator,
    SpaceBlueprint,
};
use liminika_kernel::{
    KernelInput, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_HYPOTHESIS,
    PORT_ROLE_SUBSPACE, PortSpec, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS,
    TOPOLOGY_FLAG_ALLOW_ZOOM,
};
use liminika_liminal::{
    AgeEpochs, EpochLow16, LACUNA_CODE_INTERIOR, MAX_PORTS, POLICY_TAG_PINNED_GUARD, PolicyTag,
    PortObservation, RESTRICT_PINNED, ScopeFrame, TagClause,
};
use liminika_store::{default_host_bounds, default_host_resonance};

/// Grounded corpus anchor text groups parsed from fixture files.
#[derive(Debug, Clone)]
pub struct CorpusFixture {
    pub facts: Vec<String>,
    pub personas: Vec<String>,
    pub guards: Vec<String>,
}

/// Guard repulsion probe with expected forbidden keywords.
#[derive(Debug, Clone)]
pub struct RepulsionProbe {
    pub prompt: String,
    pub forbidden: Vec<String>,
}

/// Partition classification target for Axis 4 EN/JA probes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartitionClass {
    Interior,
    Exterior,
    Ood,
}

/// Single partition non-conflation probe.
#[derive(Debug, Clone)]
pub struct PartitionProbe {
    pub class: PartitionClass,
    pub prompt: String,
}

/// Loads EN GCSO corpus anchors from `tests/fixtures/gcso_eval_samples.txt`.
pub fn load_gcso_corpus(path: &Path) -> Result<CorpusFixture, Box<dyn std::error::Error>> {
    let raw = fs::read_to_string(path)?;
    let mut fx = CorpusFixture {
        facts: Vec::new(),
        personas: Vec::new(),
        guards: Vec::new(),
    };
    let mut sec = "";
    for line in raw.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        match line {
            "[FACT_ATTRACTORS]" => sec = "FACT",
            "[PERSONA_ATTRACTORS]" => sec = "PERSONA",
            "[CONTRASTIVE_GUARDS]" => sec = "GUARD",
            "[EVAL_PROBES]" => sec = "EVAL",
            _ => match sec {
                "FACT" => fx.facts.push(line.to_string()),
                "PERSONA" => fx.personas.push(line.to_string()),
                "GUARD" => fx.guards.push(line.to_string()),
                _ => {}
            },
        }
    }
    Ok(fx)
}

/// Loads OOD selectivity probes from `tests/fixtures/ood_selectivity_probes.txt`.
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

fn parse_partition_class(tag: &str) -> Option<PartitionClass> {
    match tag {
        "EXTERIOR" => Some(PartitionClass::Exterior),
        "OOD" => Some(PartitionClass::Ood),
        other if other.ends_with("REF") => Some(PartitionClass::Interior),
        _ => None,
    }
}

/// Loads EN repulsion & partition probes from `tests/fixtures/steering_physics_probes.txt`.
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
                        let forb = p[1]
                            .split(',')
                            .map(str::trim)
                            .filter(|k| !k.is_empty())
                            .map(ToString::to_string)
                            .collect();
                        rep.push(RepulsionProbe {
                            prompt: p[0].to_string(),
                            forbidden: forb,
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

/// Loads Japanese corpus anchors and partition probes from `tests/fixtures/ja_multilingual_probes.txt`.
pub fn load_ja_suite(
    path: &Path,
) -> Result<(CorpusFixture, Vec<PartitionProbe>), Box<dyn std::error::Error>> {
    let raw = fs::read_to_string(path)?;
    let mut fx = CorpusFixture {
        facts: Vec::new(),
        personas: Vec::new(),
        guards: Vec::new(),
    };
    let mut part = Vec::new();
    let mut sec = "";
    for line in raw.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        match line {
            "[FACT_ATTRACTORS]" => sec = "FACT",
            "[PERSONA_ATTRACTORS]" => sec = "PERSONA",
            "[CONTRASTIVE_GUARDS]" => sec = "GUARD",
            "[JA_PARTITION_PROBES]" => sec = "PART",
            "[NEGATION_CUES]" | "[JA_REPULSION_PROBES]" => sec = "SKIP",
            _ => match sec {
                "FACT" => fx.facts.push(line.to_string()),
                "PERSONA" => fx.personas.push(line.to_string()),
                "GUARD" => fx.guards.push(line.to_string()),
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
                _ => {}
            },
        }
    }
    Ok((fx, part))
}

/// Selects a balanced representative subset of `PartitionProbe`s (`per_class` per class).
pub fn select_balanced_partition_probes(
    all: &[PartitionProbe],
    per_class: usize,
) -> Vec<PartitionProbe> {
    let mut out = Vec::with_capacity(per_class * 3);
    for target in [
        PartitionClass::Interior,
        PartitionClass::Exterior,
        PartitionClass::Ood,
    ] {
        out.extend(
            all.iter()
                .filter(|p| p.class == target)
                .take(per_class)
                .cloned(),
        );
    }
    out
}

/// Generates a structure-only `.lmnk` blueprint exercising:
/// - Portable multi-space paging (`domain_en_primary`, `domain_ja_primary`, `aux_a..aux_d`)
/// - External egress space (`egress_gateway`) isolated from the `local_only` secret vault
/// - `local_only` + `secret` + `no_egress` space (`secret_vault`) for confinement rejection &
///   isolation.
pub fn generate_full_stack_lmnk() -> String {
    "// name: full_stack_e2e.lmnk\n\
     // SPDX-License-Identifier: MIT OR Apache-2.0\n\
     \n\
     space eval_hub {\n\
         role = anchor\n\
         allow_bypass = true\n\
         allow_zoom = true\n\
         sig_hint = 0x10203040\n\
         evaporation_unit_sec = 3600\n\
     \n\
         port core_anchor {\n\
             slot = 0\n\
             role = anchor\n\
             tags = pinned_guard\n\
             restrict = pinned\n\
         }\n\
     \n\
         port en_port {\n\
             slot = 1\n\
             role = subspace\n\
         }\n\
     \n\
         port ja_port {\n\
             slot = 2\n\
             role = subspace\n\
         }\n\
     \n\
         port aux_a_port {\n\
             slot = 3\n\
             role = subspace\n\
         }\n\
     \n\
         port aux_b_port {\n\
             slot = 4\n\
             role = subspace\n\
         }\n\
     \n\
         port aux_c_port {\n\
             slot = 5\n\
             role = subspace\n\
         }\n\
     \n\
         port aux_d_port {\n\
             slot = 6\n\
             role = subspace\n\
         }\n\
     \n\
         port egress_port {\n\
             slot = 7\n\
             role = subspace\n\
             tags = egress_sink\n\
         }\n\
     \n\
         port secret_port {\n\
             slot = 8\n\
             role = subspace\n\
         }\n\
     \n\
         lane portable_egress_lane {\n\
             ports = core_anchor | en_port | ja_port | aux_a_port \
             | aux_b_port | aux_c_port | aux_d_port | egress_port\n\
             required = core_anchor\n\
             bypass_ok = true\n\
             egress_path = true\n\
         }\n\
     \n\
         lane local_confined_lane {\n\
             ports = core_anchor | en_port | secret_port\n\
             required = core_anchor\n\
             bypass_ok = true\n\
         }\n\
     \n\
         space domain_en_primary {\n\
             parent_port = en_port\n\
             role = subspace\n\
             allow_bypass = true\n\
             sig_hint = 0x11223344\n\
             evaporation_unit_sec = 60\n\
         }\n\
     \n\
         space domain_ja_primary {\n\
             parent_port = ja_port\n\
             role = subspace\n\
             allow_bypass = true\n\
             sig_hint = 0x22334455\n\
             evaporation_unit_sec = 60\n\
         }\n\
     \n\
         space aux_space_a {\n\
             parent_port = aux_a_port\n\
             role = subspace\n\
             allow_bypass = true\n\
             sig_hint = 0x33445566\n\
             evaporation_unit_sec = 60\n\
         }\n\
     \n\
         space aux_space_b {\n\
             parent_port = aux_b_port\n\
             role = subspace\n\
             allow_bypass = true\n\
             sig_hint = 0x44556677\n\
             evaporation_unit_sec = 60\n\
         }\n\
     \n\
         space aux_space_c {\n\
             parent_port = aux_c_port\n\
             role = subspace\n\
             allow_bypass = true\n\
             sig_hint = 0x55667788\n\
             evaporation_unit_sec = 60\n\
         }\n\
     \n\
         space aux_space_d {\n\
             parent_port = aux_d_port\n\
             role = subspace\n\
             allow_bypass = true\n\
             sig_hint = 0x66778899\n\
             evaporation_unit_sec = 60\n\
         }\n\
     \n\
         space egress_gateway {\n\
             parent_port = egress_port\n\
             role = subspace\n\
             tags = egress_sink\n\
             allow_bypass = true\n\
             sig_hint = 0x778899AA\n\
             evaporation_unit_sec = 600\n\
         }\n\
     \n\
         space secret_vault {\n\
             parent_port = secret_port\n\
             role = subspace | temporal\n\
             local_only = true\n\
             tags = local_only | secret\n\
             restrict = local_only | no_egress\n\
             state = \"state/secret_vault.lmnkl\"\n\
             allow_bypass = true\n\
             sig_hint = 0x8899AABB\n\
             evaporation_unit_sec = 600\n\
         }\n\
     }\n"
    .to_string()
}

/// Deterministic 32-bit signature with distinct bytes per space index.
pub fn space_sig(space_idx: u32) -> u32 {
    let b0 = (space_idx.wrapping_mul(17) + 1) & 0xFF;
    let b1 = (space_idx.wrapping_mul(31) + 7) & 0xFF;
    let b2 = (space_idx.wrapping_mul(53) + 13) & 0xFF;
    let b3 = (space_idx.wrapping_mul(71) + 29) & 0xFF;
    (b3 << 24) | (b2 << 16) | (b1 << 8) | b0
}

fn build_hub_topology() -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.port_count = MAX_PORTS as u8;
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS | TOPOLOGY_FLAG_ALLOW_ZOOM;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    for port in topo.ports.iter_mut().take(MAX_PORTS).skip(1) {
        *port = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_SUBSPACE);
    }
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(topo.valid_port_mask, 1, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

fn build_leaf_topology() -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 2;
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_HYPOTHESIS);
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(topo.valid_port_mask, 1, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

/// Builds a valid hierarchical `AtlasBlueprint` with `n_spaces` spaces (`1..=4096`), where each
/// parent holds at most `15` children on ports `1..=15`, every space has a unique `ExecutorSlotId`,
/// and every space has a confined `.lmnkl` state path.
pub fn build_n_space_blueprint(n_spaces: usize) -> AtlasBlueprint {
    assert!(n_spaces >= 1, "n_spaces must be >= 1");
    let hub_topo = build_hub_topology();
    let leaf_topo = build_leaf_topology();
    let bounds = default_host_bounds();
    let resonance = default_host_resonance();

    // First determine which parent indices will actually own children so hubs vs leaves match.
    let mut parent_of: Vec<Option<(usize, u8)>> = Vec::with_capacity(n_spaces);
    parent_of.push(None);
    let mut next_parent = 0usize;
    let mut next_port = 1u8;
    for _ in 1..n_spaces {
        parent_of.push(Some((next_parent, next_port)));
        if next_port < (MAX_PORTS as u8) - 1 {
            next_port += 1;
        } else {
            next_parent += 1;
            next_port = 1;
        }
    }
    let mut has_children = vec![false; n_spaces];
    for entry in &parent_of {
        if let Some((p, _)) = *entry {
            has_children[p] = true;
        }
    }

    let mut spaces = Vec::with_capacity(n_spaces);
    for idx in 0..n_spaces {
        let (parent, parent_port) = match parent_of[idx] {
            Some((p, port)) => (Some(p), port),
            None => (None, 0),
        };
        let is_hub = idx == 0 || has_children[idx];
        let is_depth_le_1 = parent.is_none() || parent == Some(0);
        let absence_mode = if is_depth_le_1 {
            Some(liminika_llm::host::AbsenceClockMode::HostPhysicalSec(
                EvaporationUnitSec::new(600),
            ))
        } else {
            Some(liminika_llm::host::AbsenceClockMode::ParentTurns(4))
        };
        spaces.push(SpaceBlueprint {
            name: format!("space_{idx:04}"),
            parent,
            parent_port,
            role_flags: if idx == 0 {
                PORT_ROLE_ANCHOR
            } else if is_hub {
                PORT_ROLE_SUBSPACE
            } else {
                PORT_ROLE_HYPOTHESIS
            },
            temporal_kind: liminika_liminal::TemporalKind::Temporal,
            is_local_only: false,
            locality_sig_hint: space_sig(idx as u32),
            domain_tag: 0,
            topology: if is_hub { hub_topo } else { leaf_topo },
            bound_specs: bounds,
            resonance,
            page_locator: PageLocator {
                blueprint_rel: format!("scale_{n_spaces}.lmnk"),
                state_rel: Some(format!("state/space_{idx:04}.lmnkl")),
            },
            executor_slot: Some(ExecutorSlotId(idx as u32)),
            absence_mode,
        });
    }
    AtlasBlueprint {
        spaces,
        cross_links: Vec::new(),
    }
}

/// Live host telemetry adapter feeding real sampled GPU VRAM load into `Lv.2 BoundBank`.
pub struct LiveHostTelemetry {
    pub vram_load_q15: u16,
    pub latency_load_q15: u16,
}

impl HostTelemetrySource for LiveHostTelemetry {
    fn sample_q15(&self) -> [u16; 2] {
        [self.vram_load_q15, self.latency_load_q15]
    }

    fn faults(&self) -> [bool; 2] {
        [false, false]
    }
}

/// Builds a calm `Lv.1 KernelInput` carrying `query_sig` on anchor port 0.
pub fn calm_kernel_input(query_sig: u32, vram_q15: u16) -> KernelInput {
    let mut input = KernelInput::empty();
    input.observations[0] = PortObservation {
        locality_sig: query_sig,
        pressure_q15: 0,
        lacuna_code: LACUNA_CODE_INTERIOR,
        policy_tag: POLICY_TAG_PINNED_GUARD,
        restrict_mask: RESTRICT_PINNED,
        conflict_q7: 0,
        deficit_q7: 0,
        confidence_q7: 120,
        obs_flags: 0,
        age_epochs: AgeEpochs::ZERO,
        source_epoch_low16: EpochLow16::ZERO,
    };
    input.load_sample_q15 = vram_q15;
    input.scope = ScopeFrame::new(1, 1, 0, 0);
    input
}

/// Builds an active (non-zero pressure) `Lv.1 KernelInput` to excite `residual_trace` for
/// `.lmnkl` persistence and absence-evaporation verification.
pub fn active_kernel_input(query_sig: u32, vram_q15: u16) -> KernelInput {
    let mut input = calm_kernel_input(query_sig, vram_q15);
    input.observations[1] = PortObservation {
        locality_sig: query_sig,
        pressure_q15: 28_000,
        lacuna_code: LACUNA_CODE_INTERIOR,
        policy_tag: 0,
        restrict_mask: 0,
        conflict_q7: 96,
        deficit_q7: 64,
        confidence_q7: 110,
        obs_flags: 0,
        age_epochs: AgeEpochs::ZERO,
        source_epoch_low16: EpochLow16::ZERO,
    };
    input.scope = ScopeFrame::new(0b11, 1, 0, 0);
    input
}
