// name: src/dsl/src/mermaid.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single-source-of-truth Mermaid `flowchart TD` renderer for compiled `.lmnk` composite space plans.

use crate::compiler::{CompiledSpacePlan, CompiledSpaceSlot};

/// Optional stamped runtime digest metadata appended to rendered space-map Mermaid output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpaceMapDigestFooter {
    /// Public skeleton CRC32 (`public_base_crc32`).
    pub public_base_crc32: u32,
    /// Full active runtime map CRC32 (`active_map_crc32`).
    pub active_map_crc32: u32,
    /// True when the active map was launched with root `RESTRICT_EPHEMERAL`.
    pub ephemeral_launch: bool,
    /// True when local suffix spaces were detached.
    pub detached_local: bool,
}

fn format_slot_label(slot: &CompiledSpaceSlot) -> String {
    let kinds = if slot.kinds.is_empty() {
        "none".to_string()
    } else {
        slot.kinds
            .iter()
            .map(|k| k.as_str())
            .collect::<Vec<_>>()
            .join("|")
    };
    let restricts = if slot.effective_restricts.is_empty() {
        "none".to_string()
    } else {
        slot.effective_restricts
            .iter()
            .map(|r| r.as_str())
            .collect::<Vec<_>>()
            .join("|")
    };
    format!(
        "[{}] {} | kind:{} | restrict:{} | w:{}/128",
        slot.slot_idx, slot.name, kinds, restricts, slot.initial_weight_q7
    )
}

/// Renders a canonical Mermaid `flowchart TD` diagram directly from a normalized
/// [`CompiledSpacePlan`], preserving exact slot indices (`0..public_count` public prefix,
/// `public_count..space_count` local suffix), parent-child edges, and overlay edges.
#[must_use]
pub fn render_space_plan_mermaid(
    plan: &CompiledSpacePlan,
    footer: Option<SpaceMapDigestFooter>,
) -> String {
    let mut lines = Vec::new();
    lines.push("flowchart TD".to_string());
    if let Some(f) = footer {
        lines.push(format!(
            "    %% SpaceMap root={} slots={} public={} public_base_crc32=0x{:08X} active_map_crc32=0x{:08X} ephemeral={} detached_local={}",
            plan.root_name,
            plan.space_count,
            plan.public_count,
            f.public_base_crc32,
            f.active_map_crc32,
            f.ephemeral_launch,
            f.detached_local
        ));
    }

    let pub_count = usize::from(plan.public_count);
    let total = plan.slots.len();

    if pub_count > 0 {
        lines.push(format!(
            "    subgraph PUBLIC[\"Public Prefix (0..{})\"]",
            plan.public_count
        ));
        for slot in &plan.slots[..pub_count.min(total)] {
            lines.push(format!(
                "        S{}[\"{}\"]",
                slot.slot_idx,
                format_slot_label(slot)
            ));
        }
        lines.push("    end".to_string());
    }

    if pub_count < total {
        lines.push(format!(
            "    subgraph LOCAL[\"Local Suffix ({}..{})\"]",
            plan.public_count, plan.space_count
        ));
        for slot in &plan.slots[pub_count..total] {
            lines.push(format!(
                "        S{}[\"{}\"]",
                slot.slot_idx,
                format_slot_label(slot)
            ));
        }
        lines.push("    end".to_string());
    }

    for slot in &plan.slots {
        if let Some(parent_idx) = slot.parent_slot() {
            lines.push(format!("    S{} --> S{}", parent_idx, slot.slot_idx));
        }
    }

    for slot in &plan.slots {
        if let Some(base_idx) = slot.overlay_base_slot() {
            lines.push(format!(
                "    S{} -. \"overlay\" .-> S{}",
                slot.slot_idx, base_idx
            ));
        }
    }

    lines.push(String::new());
    lines.join("\n")
}
