// name: src/dsl/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Declarative DSL frontend crate (`.lmnk`) for LiminiKa.

pub mod ast;
pub mod compiler;
pub mod mermaid;
pub mod parser;

pub use ast::{
    AttractRule, AttractorsBlock, Declaration, PersonaDecl, RepelRule, SessionDecl, SpaceDecl,
    SpaceKind, SpaceRestrict, TargetDecl,
};
pub use compiler::{
    CompiledDslProgram, CompiledSpacePlan, CompiledSpaceSlot, compile_lmnk_declarations,
};
pub use mermaid::{SpaceMapDigestFooter, render_space_plan_mermaid};
pub use parser::{
    LMNK_DSL_MAX_DECLARATIONS, LMNK_DSL_MAX_INPUT_BYTES, LMNK_DSL_MAX_RULES_PER_PERSONA,
    LMNK_DSL_MAX_SPACE_DEPTH, LMNK_DSL_MAX_SPACES_PER_MAP, LMNK_DSL_MAX_TOKENS, parse_lmnk_program,
};

/// Returns the `liminika-dsl` crate version string from `Cargo.toml`.
#[must_use]
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Parses and semantically validates a `.lmnk` specification string.
///
/// # Errors
/// Returns a syntax or semantic validation error description.
pub fn parse_and_validate_lmnk(input: &str) -> Result<CompiledDslProgram, String> {
    let decls = parse_lmnk_program(input)?;
    compile_lmnk_declarations(&decls)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_version() {
        assert_eq!(version(), env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn parses_and_validates_poc_lmnk() {
        let poc = include_str!("../../../examples/dsl/limina_poc.lmnk");
        let program = parse_and_validate_lmnk(poc).expect("limina_poc.lmnk should validate");
        assert_eq!(program.personas.len(), 1);
        assert_eq!(program.personas[0].name, "Limina");
        assert_eq!(
            program.personas[0].parent_preset.as_deref(),
            Some("presets/persona/limina_base")
        );
        assert_eq!(program.personas[0].attractors.attract_rules.len(), 1);
        assert_eq!(program.sessions.len(), 1);
        assert_eq!(program.sessions[0].name, "DesktopAssistant");
        assert_eq!(program.sessions[0].persona_ref, "Limina");
        assert_eq!(
            program.sessions[0].mode.as_deref(),
            Some("creative_exploration")
        );
    }

    #[test]
    fn rejects_undeclared_persona_reference() {
        let bad = "session S using MissingPersona { mode = strict }";
        let err = parse_and_validate_lmnk(bad).unwrap_err();
        assert!(err.contains("MissingPersona"));
    }

    #[test]
    fn rejects_adversarial_dsl_inputs_and_resource_limits() {
        // 1-4. Large resource-cap stress inputs (1 MiB / 65k tokens / 1k rules) are slow under
        // the Miri interpreter and contain zero `unsafe`, so skip them under `cfg(miri)`.
        #[cfg(not(miri))]
        {
            // 1. Oversized input (> 1 MiB)
            let huge = " ".repeat(LMNK_DSL_MAX_INPUT_BYTES + 1);
            assert!(parse_and_validate_lmnk(&huge).is_err());

            // 2. Token limit (> 65,536)
            let too_many_toks = "{ ".repeat(LMNK_DSL_MAX_TOKENS + 1);
            assert!(parse_and_validate_lmnk(&too_many_toks).is_err());

            // 3. Declaration limit (> 256)
            let mut many_decls = String::new();
            for i in 0..=LMNK_DSL_MAX_DECLARATIONS {
                many_decls.push_str(&format!("persona P{i} {{ }}\n"));
            }
            assert!(parse_and_validate_lmnk(&many_decls).is_err());

            // 4. Rule limit per persona (> 1,024)
            let mut many_rules = String::from("persona Flood {\n  attractors {\n");
            for i in 0..=LMNK_DSL_MAX_RULES_PER_PERSONA {
                many_rules.push_str(&format!("    attract \"presets/r{i}.lmnk\" @ 0.5\n"));
            }
            many_rules.push_str("  }\n}\n");
            assert!(parse_and_validate_lmnk(&many_rules).is_err());
        }

        // 5. NUL and ASCII control chars inside string literals
        assert!(parse_and_validate_lmnk("persona P extends \"presets/a\0b\" { }").is_err());
        assert!(
            parse_and_validate_lmnk(
                "persona P { attractors { attract \"presets/\x1b[31m\" @ 0.5 } }"
            )
            .is_err()
        );

        // 6. Non-finite scientific-notation floats (1e50) and invalid vram_budget_mb
        assert!(
            parse_and_validate_lmnk("persona P { attractors { attract \"a.lmnk\" @ 1e50 } }")
                .is_err()
        );
        assert!(
            parse_and_validate_lmnk(
                "persona P {}\ntarget T { vram_budget_mb = 1.5 }\nsession S using P on T { }"
            )
            .is_err()
        );
        assert!(
            parse_and_validate_lmnk(
                "persona P {}\ntarget T { vram_budget_mb = 0 }\nsession S using P on T { }"
            )
            .is_err()
        );
        assert!(
            parse_and_validate_lmnk(
                "persona P {}\ntarget T { vram_budget_mb = 65537 }\nsession S using P on T { }"
            )
            .is_err()
        );

        // 7. Path traversal '..' across source_path, parent_preset, model_path, export_path
        assert!(
            parse_and_validate_lmnk(
                "persona P { attractors { attract \"../../etc/passwd\" @ 0.5 } }"
            )
            .is_err()
        );
        assert!(parse_and_validate_lmnk("persona P extends \"../secret\" { }").is_err());
        assert!(
            parse_and_validate_lmnk("persona P {}\ntarget T { model = \"models/../escape.gguf\" }")
                .is_err()
        );
        assert!(
            parse_and_validate_lmnk(
                "persona P {}\ntarget T { export = \"out\\\\..\\\\escape.lmnkc\" }"
            )
            .is_err()
        );

        // 8. Duplicate declaration names, duplicate fields, and target-only (empty persona/session)
        assert!(parse_and_validate_lmnk("persona P {}\npersona P {}").is_err());
        assert!(
            parse_and_validate_lmnk("persona P {}\nsession S using P {}\nsession S using P {}")
                .is_err()
        );
        assert!(parse_and_validate_lmnk("persona P { attractors {} attractors {} }").is_err());
        assert!(
            parse_and_validate_lmnk("persona P {}\nsession S using P { mode = a mode = b }")
                .is_err()
        );
        assert!(
            parse_and_validate_lmnk(
                "persona P {}\ntarget T { vram_budget_mb = 512 vram_budget_mb = 1024 }"
            )
            .is_err()
        );
        assert!(parse_and_validate_lmnk("target Solo { vram_budget_mb = 1024 }").is_err());
    }

    #[test]
    fn deterministic_xorshift64_1200_mutations_never_panic_on_poc_lmnk() {
        let base = include_str!("../../../examples/dsl/limina_poc.lmnk");
        assert!(parse_and_validate_lmnk(base).is_ok());

        let mut seed = 0xD51F_0200_9876_5432_u64;
        let mut next_u64 = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let base_bytes = base.as_bytes();
        let trials: usize = if cfg!(miri) { 64 } else { 1200 };
        let min_rejected: usize = if cfg!(miri) { 20 } else { 500 };
        let mut rejected_count = 0usize;
        for trial in 0..trials {
            let mut mutated = base_bytes.to_vec();
            match trial % 4 {
                0 => {
                    let idx = (next_u64() as usize) % mutated.len();
                    mutated[idx] ^= 1u8 << ((next_u64() as u8) & 7);
                }
                1 => {
                    for _ in 0..3 {
                        let idx = (next_u64() as usize) % mutated.len();
                        mutated[idx] = (next_u64() as u8) & 0x7F;
                    }
                }
                2 => {
                    let trunc = (next_u64() as usize) % mutated.len();
                    mutated.truncate(trunc);
                }
                _ => {
                    let idx = (next_u64() as usize) % mutated.len();
                    mutated.insert(idx, 0);
                }
            }
            if let Ok(as_str) = std::str::from_utf8(&mutated) {
                if parse_and_validate_lmnk(as_str).is_err() {
                    rejected_count += 1;
                }
            } else {
                rejected_count += 1;
            }
        }
        assert!(rejected_count >= min_rejected);
    }

    #[test]
    fn parses_and_normalizes_composite_demo_space_and_renders_mermaid() {
        let src = include_str!("../../../examples/dsl/composite_demo.lmnk");
        let prog = parse_and_validate_lmnk(src).expect("composite_demo.lmnk should validate");
        assert_eq!(prog.spaces.len(), 1);
        let plan = &prog.spaces[0];
        assert_eq!(plan.root_name, "answer");
        assert_eq!(plan.space_count, 5);
        assert_eq!(plan.public_count, 4);
        assert_eq!(plan.slots[0].name, "answer");
        assert_eq!(plan.slots[1].name, "llm");
        assert_eq!(plan.slots[2].name, "db_fact");
        assert_eq!(plan.slots[3].name, "web_search");
        assert_eq!(plan.slots[4].name, "history_local");
        assert_eq!(plan.slots[2].initial_weight_q7, 128);
        assert_eq!(plan.slots[3].initial_weight_q7, 128);
        assert!(plan.slots[4].is_local());
        assert!(
            plan.slots[4]
                .effective_restricts
                .contains(&SpaceRestrict::NoEgress)
        );
        assert_eq!(plan.slots[4].overlay_base_plus1, 3);
        assert_eq!(
            plan.slots[4].overlay_target_name.as_deref(),
            Some("db_fact")
        );

        let diagram = render_space_plan_mermaid(
            plan,
            Some(SpaceMapDigestFooter {
                public_base_crc32: 0x1122_3344,
                active_map_crc32: 0x5566_7788,
                ephemeral_launch: false,
                detached_local: false,
            }),
        );
        assert!(diagram.contains("flowchart TD"));
        assert!(diagram.contains("subgraph PUBLIC"));
        assert!(diagram.contains("subgraph LOCAL"));
        assert!(diagram.contains("S4 -. \"overlay\" .-> S2"));
        assert!(diagram.contains("public_base_crc32=0x11223344"));

        let detached = plan.detach_local_slots().expect("detach local");
        assert_eq!(detached.space_count, 4);
        assert_eq!(detached.public_count, 4);
    }

    #[test]
    fn normalizes_interleaved_local_and_public_children_and_validates_constraints() {
        // Local child declared BEFORE public child must be canonically sorted to local suffix
        // while keeping valid parent/overlay indices and downward restrict inheritance.
        let interleaved = r#"
            space root {
                kind = composite | source
                space priv_box {
                    kind = composite | mutable | source
                    restrict = private
                    overlay = base_facts
                    source = "local/user_overlay.lmnkl"
                    space priv_leaf {
                        kind = source
                        restrict = ephemeral
                    }
                }
                space base_facts {
                    kind = source
                    restrict = immutable | pinned
                    source = "facts/base.lmnkd"
                    weight = 0.5
                }
            }
        "#;
        let prog =
            parse_and_validate_lmnk(interleaved).expect("interleaved space should normalize");
        let plan = &prog.spaces[0];
        assert_eq!(plan.space_count, 4);
        assert_eq!(plan.public_count, 2);
        assert_eq!(plan.slots[0].name, "root");
        assert_eq!(plan.slots[1].name, "base_facts");
        assert_eq!(plan.slots[1].initial_weight_q7, 64);
        assert_eq!(plan.slots[2].name, "priv_box");
        assert_eq!(plan.slots[2].overlay_base_plus1, 2); // slot 1 (`base_facts`) + 1
        assert_eq!(plan.slots[3].name, "priv_leaf");
        assert_eq!(plan.slots[3].parent_idx_plus1, 3); // slot 2 (`priv_box`) + 1
        // Monotonic downward inheritance: `priv_leaf` inherits `local_only | no_egress` + `ephemeral`.
        assert!(
            plan.slots[3]
                .effective_restricts
                .contains(&SpaceRestrict::LocalOnly)
        );
        assert!(
            plan.slots[3]
                .effective_restricts
                .contains(&SpaceRestrict::NoEgress)
        );
        assert!(
            plan.slots[3]
                .effective_restricts
                .contains(&SpaceRestrict::Ephemeral)
        );

        // Rejects: mutable + immutable conflict
        assert!(
            parse_and_validate_lmnk("space r { kind = mutable | source restrict = immutable }")
                .is_err()
        );
        // Rejects: overlay targeting non-immutable public space
        assert!(
            parse_and_validate_lmnk(
                "space r { kind = composite space a { kind = source } space b { kind = source overlay = a } }"
            )
            .is_err()
        );
        // Rejects: overlay targeting self or local space
        assert!(
            parse_and_validate_lmnk(
                "space r { kind = composite space a { kind = source restrict = immutable overlay = a } }"
            )
            .is_err()
        );
        assert!(
            parse_and_validate_lmnk(
                "space r { kind = composite space a { kind = source restrict = private | immutable } space b { kind = source overlay = a } }"
            )
            .is_err()
        );
        // Rejects: child without parent `composite` kind
        assert!(
            parse_and_validate_lmnk("space r { kind = source space c { kind = source } }").is_err()
        );
        // Rejects: unsafe source paths (absolute, traversal, backslash, control)
        assert!(
            parse_and_validate_lmnk("space r { kind = source source = \"/abs/path.lmnkd\" }")
                .is_err()
        );
        assert!(
            parse_and_validate_lmnk("space r { kind = source source = \"../escape.lmnkd\" }")
                .is_err()
        );
        assert!(
            parse_and_validate_lmnk("space r { kind = source source = \"a\\\\b.lmnkd\" }").is_err()
        );
        assert!(
            parse_and_validate_lmnk("space r { kind = source source = \"C:ads.lmnkd\" }").is_err()
        );
        // Rejects: out-of-range weight and > 16 spaces
        assert!(parse_and_validate_lmnk("space r { kind = source weight = 1.5 }").is_err());
        assert!(parse_and_validate_lmnk("space r { kind = source weight = -0.1 }").is_err());
        let mut too_many = String::from("space r { kind = composite\n");
        for i in 0..16 {
            too_many.push_str(&format!("  space c{i} {{ kind = source }}\n"));
        }
        too_many.push_str("}\n");
        assert!(parse_and_validate_lmnk(&too_many).is_err());
    }
}
