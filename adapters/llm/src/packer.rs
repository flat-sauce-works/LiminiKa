// name: adapters/llm/src/packer.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic `Boundary Budget Packer` (`0` external deps, `0` `unsafe`, `0 std::fs`,
//! `--no-default-features` compatible).
//!
//! Packs scored [`BoundaryTextItem`] candidates into bounded context payloads while enforcing:
//! - Hard byte, Unicode scalar char, and token ceilings (zero UTF-8 char splitting, zero panics
//!   even at zero budget),
//! - Order-independent determinism (identical output under arbitrary input shuffles),
//! - Unconditional secret confinement and 0-bit non-interference under [`PackScope::PublicOnly`]
//!   (all members of [`PublicPackedContext`] remain bit-identical whether `0` or `100` confined
//!   candidates are supplied; local confinement counters live exclusively in [`LocalPackAudit`]),
//! - Contour-driven guard prioritization and pressure-aware elastic shedding from
//!   [`LlmContourDirective`] (extended inside `runtime_adapter` for host telemetry snapshots).

use liminika_liminal::{Lacuna, PolicyTag, Q7_UNIT};

use crate::confinement::{
    BoundaryTextItem, ConfinedText, PackScope, PublicText, TextSensitivity, push_str_scrubbing,
    scrub_string_capacity,
};
use crate::contour::LlmContourDirective;

/// Structural packing priority ordering (`GuardRequired` highest, `ElasticContext` lowest).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PackPriority {
    /// Mandatory containment or contrastive guard statement protected first under veto/guard turns.
    GuardRequired = 0,
    /// Pinned high-invariant factual anchor.
    PinnedFact = 1,
    /// Grounded factual excerpt retrieved for the current turn.
    GroundedFact = 2,
    /// Elastic background context shed first under contracted physical headroom.
    ElasticContext = 3,
}

/// Deterministic budget and pressure hints driving [`pack_public_context`] and [`pack_for_scope`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BudgetHint {
    /// Hard UTF-8 byte ceiling on the packed output (`0` yields empty output).
    pub max_bytes: usize,
    /// Hard Unicode scalar character ceiling on the packed output.
    pub max_chars: usize,
    /// Hard token ceiling enforced through the caller's token counter closure.
    pub max_tokens: usize,
    /// Minimum UTF-8 byte allowance reserved for [`PackPriority::GuardRequired`] items when
    /// [`Self::guard_priority`] is active (clamped `<= max_bytes`).
    pub min_guard_bytes: usize,
    /// Normalized physical headroom in Q0.7 (`0..=128`; `128` = full nominal capacity).
    pub headroom_q7: u8,
    /// When `true`, [`PackPriority::GuardRequired`] items strictly outrank all non-guard items.
    pub guard_priority: bool,
    /// When `true`, elastic background items are shed immediately to minimize prompt overhead.
    pub minimal_context: bool,
}

impl BudgetHint {
    /// Constructs a nominal full-headroom [`BudgetHint`] with explicit byte, char, and token caps.
    #[inline]
    #[must_use]
    pub const fn nominal(max_bytes: usize, max_chars: usize, max_tokens: usize) -> Self {
        Self {
            max_bytes,
            max_chars,
            max_tokens,
            min_guard_bytes: 0,
            headroom_q7: Q7_UNIT,
            guard_priority: false,
            minimal_context: false,
        }
    }

    /// Derives a [`BudgetHint`] from an `Lv.1`-projected [`LlmContourDirective`] and caller caps.
    #[inline]
    #[must_use]
    pub const fn from_contour(
        directive: &LlmContourDirective,
        max_bytes: usize,
        max_chars: usize,
        max_tokens: usize,
    ) -> Self {
        let guard_priority = directive.containment_required
            || directive.policy_vetoed
            || directive.requires_confirmation
            || matches!(directive.lacuna, Lacuna::Exterior);
        let min_guard_bytes = if guard_priority { max_bytes / 2 } else { 0 };
        Self {
            max_bytes,
            max_chars,
            max_tokens,
            min_guard_bytes,
            headroom_q7: directive.headroom_q7,
            guard_priority,
            minimal_context: directive.prefer_minimal_context,
        }
    }

    /// Tightens headroom and minimal-context hints from an observed physical headroom reading
    /// (`None` = unobserved, leaving `self` unchanged; `Some(hr)` = observed Q0.7 headroom).
    #[inline]
    #[must_use]
    pub const fn with_observed_headroom(
        mut self,
        observed_headroom_q7: Option<u8>,
        any_under_pressure: bool,
    ) -> Self {
        let Some(hr) = observed_headroom_q7 else {
            return self;
        };
        if hr < self.headroom_q7 {
            self.headroom_q7 = hr;
        }
        if any_under_pressure || hr < Q7_UNIT {
            self.minimal_context = true;
        }
        self
    }

    /// Returns the effective elastic byte ceiling scaled monotonically by [`Self::headroom_q7`].
    #[inline]
    #[must_use]
    pub const fn effective_elastic_bytes(&self) -> usize {
        if self.minimal_context || self.max_bytes == 0 {
            return 0;
        }
        let h = if self.headroom_q7 > Q7_UNIT {
            Q7_UNIT as usize
        } else {
            self.headroom_q7 as usize
        };
        (self.max_bytes.saturating_mul(h)) / (Q7_UNIT as usize)
    }
}

/// One scored candidate submitted to the [`Boundary Budget Packer`](crate::packer).
#[derive(Debug)]
pub struct PackCandidate {
    /// Deterministic stable candidate identifier used for tie-breaking.
    pub id: u32,
    /// Tagged text payload (`Public` or `Confined`).
    pub item: BoundaryTextItem,
    /// Relevance score (non-finite values treated fail-closed as `0.0`).
    pub score: f32,
    /// Structural packing priority tier.
    pub priority: PackPriority,
    /// `Lv.0` policy tags attached to this candidate's source boundary.
    pub policy_tag: PolicyTag,
    /// `Lv.0` restriction mask attached to this candidate's source boundary.
    pub restrict_mask: u8,
    /// `true` when this candidate originated from a `local_only` space.
    pub local_only: bool,
}

impl PackCandidate {
    /// Constructs a public candidate with zero restriction flags.
    #[inline]
    #[must_use]
    pub fn public(id: u32, text: impl Into<String>, score: f32, priority: PackPriority) -> Self {
        Self {
            id,
            item: BoundaryTextItem::public(text),
            score,
            priority,
            policy_tag: PolicyTag::NONE,
            restrict_mask: 0,
            local_only: false,
        }
    }

    /// Returns `true` fail-closed whenever either the text wrapper OR the policy metadata marks
    /// this candidate as confined (`local_only` / `SECRET` / `RESTRICT_NO_EGRESS`).
    #[inline]
    #[must_use]
    pub const fn is_confined(&self) -> bool {
        self.item.is_confined()
            || TextSensitivity::from_policy(self.policy_tag, self.restrict_mask, self.local_only)
                .is_confined()
    }
}

/// Metadata summary for one candidate adopted into a packed context payload.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PackedItemRef {
    /// Adopted candidate identifier.
    pub id: u32,
    /// Priority tier of the adopted candidate.
    pub priority: PackPriority,
    /// Normalized finite score of the adopted candidate.
    pub score: f32,
    /// UTF-8 bytes contributed by this candidate snippet.
    pub byte_len: usize,
    /// Unicode scalar chars contributed by this candidate snippet.
    pub char_len: usize,
    /// Token count of this candidate snippet under the caller's token counter.
    pub token_len: usize,
}

/// Strictly public packed context satisfying 0-bit non-interference against confined candidates.
///
/// Contains zero secret counters or confined telemetry: adding or removing any number of confined
/// candidates leaves every single member and byte of [`PublicPackedContext`] bit-identical.
#[derive(Debug, Clone, PartialEq)]
pub struct PublicPackedContext {
    /// Packed public text guaranteed to fit within byte, char, and token ceilings.
    pub text: PublicText,
    /// Ordered list of adopted public candidate metadata.
    pub adopted: Vec<PackedItemRef>,
    /// Final UTF-8 byte length of [`Self::text`].
    pub used_bytes: usize,
    /// Final Unicode scalar char count of [`Self::text`].
    pub used_chars: usize,
    /// Final token count of [`Self::text`] under the caller's token counter.
    pub used_tokens: usize,
    /// Count of strictly public candidates dropped due to budget or pressure shedding.
    pub dropped_over_budget: usize,
    /// Hard UTF-8 byte ceiling applied during packing.
    pub effective_max_bytes: usize,
}

/// Separated local-only diagnostic audit emitted alongside packing (never embedded in public APIs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalPackAudit {
    /// Number of confined candidates excluded from output under [`PackScope::PublicOnly`].
    pub confined_excluded_count: usize,
    /// Number of confined candidates included under [`PackScope::LocalInclusive`].
    pub confined_included_count: usize,
    /// Total candidates inspected across both public and confined classes.
    pub total_candidates_seen: usize,
}

/// Scope-typed packing output guaranteeing confined text can never inhabit [`PublicText`].
#[derive(Debug)]
pub enum ScopedPackOutcome {
    /// Result of [`PackScope::PublicOnly`] packing: `context` has 0-bit non-interference and
    /// `audit` is strictly separated for local diagnostics.
    Public {
        /// Strictly public packed context.
        context: PublicPackedContext,
        /// Separated local-only audit counts.
        audit: LocalPackAudit,
    },
    /// Result of [`PackScope::LocalInclusive`] packing: combined text is wrapped inside
    /// [`ConfinedText`] so it cannot accidentally flow into public APIs.
    Local {
        /// Confined local-scope packed text (`Debug`/`Display` always `"[REDACTED]"`).
        text: ConfinedText,
        /// Ordered list of adopted candidate metadata.
        adopted: Vec<PackedItemRef>,
        /// Final UTF-8 byte length.
        used_bytes: usize,
        /// Final Unicode scalar char count.
        used_chars: usize,
        /// Final token count.
        used_tokens: usize,
        /// Count of candidates dropped due to budget or pressure shedding.
        dropped_over_budget: usize,
        /// Local audit counts.
        audit: LocalPackAudit,
    },
}

/// Packs public candidates deterministically within `hint`, enforcing unconditional exclusion and
/// 0-bit non-interference against any confined candidates.
#[must_use]
pub fn pack_public_context<F>(
    candidates: &[PackCandidate],
    hint: &BudgetHint,
    separator: &str,
    token_counter: F,
) -> PublicPackedContext
where
    F: FnMut(&str) -> usize,
{
    match pack_for_scope(
        PackScope::PublicOnly,
        candidates,
        hint,
        separator,
        token_counter,
    ) {
        ScopedPackOutcome::Public { context, .. } => context,
        ScopedPackOutcome::Local { .. } => unreachable!(),
    }
}

/// Packs candidates under `scope`, separating public output from local-only audit counts and
/// wrapping [`PackScope::LocalInclusive`] output strictly inside [`ConfinedText`].
#[must_use]
pub fn pack_for_scope<F>(
    scope: PackScope,
    candidates: &[PackCandidate],
    hint: &BudgetHint,
    separator: &str,
    mut token_counter: F,
) -> ScopedPackOutcome
where
    F: FnMut(&str) -> usize,
{
    let mut confined_excluded = 0usize;
    let mut eligible: Vec<usize> = Vec::new();
    for (idx, cand) in candidates.iter().enumerate() {
        if cand.is_confined() && scope.is_public_only() {
            confined_excluded += 1;
            continue;
        }
        eligible.push(idx);
    }

    eligible.sort_by(|&ia, &ib| {
        let a = &candidates[ia];
        let b = &candidates[ib];
        let sa = sanitize_score(a.score);
        let sb = sanitize_score(b.score);
        if hint.guard_priority {
            let ga = a.priority == PackPriority::GuardRequired;
            let gb = b.priority == PackPriority::GuardRequired;
            if ga != gb {
                return gb.cmp(&ga);
            }
        }
        sb.total_cmp(&sa)
            .then_with(|| a.priority.cmp(&b.priority))
            .then_with(|| a.id.cmp(&b.id))
    });

    let max_bytes = hint.max_bytes;
    let max_chars = hint.max_chars;
    let max_tokens = hint.max_tokens;
    let elastic_byte_cap = hint.effective_elastic_bytes().min(max_bytes);
    let guard_reserve = if hint.guard_priority {
        hint.min_guard_bytes.min(max_bytes)
    } else {
        0
    };
    let has_guard_candidate = eligible
        .iter()
        .any(|&idx| candidates[idx].priority == PackPriority::GuardRequired);

    let mut assembled = String::new();
    let mut adopted = Vec::new();
    let mut dropped_over_budget = 0usize;
    let mut confined_included = 0usize;
    let mut guard_bytes_used = 0usize;

    if max_bytes == 0 || max_chars == 0 || max_tokens == 0 {
        dropped_over_budget = eligible.len();
    } else {
        for idx in eligible {
            let cand = &candidates[idx];
            if cand.priority == PackPriority::ElasticContext && elastic_byte_cap == 0 {
                dropped_over_budget += 1;
                continue;
            }
            let raw_text = if scope.is_public_only() {
                match cand.item.as_public_str() {
                    Some(s) => s.trim(),
                    None => {
                        confined_excluded += 1;
                        continue;
                    }
                }
            } else {
                // CONFINEMENT: Reached exclusively under `PackScope::LocalInclusive`; output stays
                // sealed inside `ScopedPackOutcome::Local { text: ConfinedText, .. }`.
                cand.item.expose_for_local_scope().trim()
            };
            if raw_text.is_empty() {
                continue;
            }

            let sep = if assembled.is_empty() { "" } else { separator };
            let cur_bytes = assembled.len();
            let cur_chars = assembled.chars().count();

            // Enforce elastic headroom cap and guard reservation for non-guard items.
            let non_guard_cap = if has_guard_candidate && guard_bytes_used == 0 {
                max_bytes.saturating_sub(guard_reserve)
            } else {
                max_bytes
            };
            let item_byte_ceiling = match cand.priority {
                PackPriority::ElasticContext => elastic_byte_cap.min(non_guard_cap),
                PackPriority::GuardRequired => max_bytes,
                PackPriority::PinnedFact | PackPriority::GroundedFact => non_guard_cap,
            };

            let avail_bytes = item_byte_ceiling.saturating_sub(cur_bytes.saturating_add(sep.len()));
            let sep_chars = sep.chars().count();
            let avail_chars = max_chars.saturating_sub(cur_chars.saturating_add(sep_chars));
            if avail_bytes == 0 || avail_chars == 0 {
                dropped_over_budget += 1;
                continue;
            }

            // Compute remaining token budget for this piece by probing assembled + sep + piece.
            let scrub_temps = !scope.is_public_only();
            let mut piece = fit_piece_within_remaining(
                &assembled,
                sep,
                raw_text,
                FitPieceBudget {
                    avail_bytes,
                    avail_chars,
                    max_tokens,
                    scrub_temps,
                },
                &mut token_counter,
            );
            if piece.is_empty() {
                if scrub_temps {
                    scrub_string_capacity(&mut piece);
                }
                dropped_over_budget += 1;
                continue;
            }
            let piece_bytes = piece.len();
            let piece_chars = piece.chars().count();
            let piece_tokens = token_counter(&piece);
            if scrub_temps {
                push_str_scrubbing(&mut assembled, sep);
                push_str_scrubbing(&mut assembled, &piece);
                scrub_string_capacity(&mut piece);
            } else {
                assembled.push_str(sep);
                assembled.push_str(&piece);
            }
            if cand.priority == PackPriority::GuardRequired {
                guard_bytes_used = guard_bytes_used.saturating_add(piece_bytes);
            }
            if cand.is_confined() {
                confined_included += 1;
            }
            adopted.push(PackedItemRef {
                id: cand.id,
                priority: cand.priority,
                score: sanitize_score(cand.score),
                byte_len: piece_bytes,
                char_len: piece_chars,
                token_len: piece_tokens,
            });
        }
    }

    let used_bytes = assembled.len();
    let used_chars = assembled.chars().count();
    let used_tokens = if assembled.is_empty() {
        0
    } else {
        token_counter(&assembled)
    };
    let audit = LocalPackAudit {
        confined_excluded_count: confined_excluded,
        confined_included_count: confined_included,
        total_candidates_seen: candidates.len(),
    };

    match scope {
        PackScope::PublicOnly => ScopedPackOutcome::Public {
            context: PublicPackedContext {
                text: PublicText::new(assembled),
                adopted,
                used_bytes,
                used_chars,
                used_tokens,
                dropped_over_budget,
                effective_max_bytes: max_bytes,
            },
            audit,
        },
        PackScope::LocalInclusive => ScopedPackOutcome::Local {
            text: ConfinedText::new(assembled),
            adopted,
            used_bytes,
            used_chars,
            used_tokens,
            dropped_over_budget,
            audit,
        },
    }
}

/// Truncates `text` cleanly on UTF-8 character boundaries to satisfy `max_bytes`, `max_chars`,
/// and `max_tokens` simultaneously (zero panics even on zero ceilings).
#[must_use]
pub fn truncate_to_budget<F>(
    text: &str,
    max_bytes: usize,
    max_chars: usize,
    max_tokens: usize,
    mut token_counter: F,
) -> String
where
    F: FnMut(&str) -> usize,
{
    if max_bytes == 0 || max_chars == 0 || max_tokens == 0 || text.is_empty() {
        return String::new();
    }
    let mut clipped = clip_utf8_bytes_and_chars(text, max_bytes, max_chars);
    while !clipped.is_empty() && token_counter(clipped) > max_tokens {
        let char_len = clipped.chars().count();
        let next_chars = char_len.saturating_sub((char_len / 8).max(1));
        clipped = clip_utf8_bytes_and_chars(clipped, max_bytes, next_chars);
    }
    clipped.trim().to_string()
}

/// Deterministically slices `text` into Copy-on-Import chunks bounded strictly by `max_bytes` and
/// `max_chars`, preferring Markdown headings (`# ` / `## ` / `### `) and paragraph (`\n\n`)
/// boundaries before falling back to line and UTF-8 scalar character splits.
#[must_use]
pub fn slice_deterministic_chunks(text: &str, max_bytes: usize, max_chars: usize) -> Vec<String> {
    if max_bytes == 0 || max_chars == 0 {
        return Vec::new();
    }
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    // Step 1: Split into structural blocks at headings or blank lines.
    let mut blocks: Vec<String> = Vec::new();
    let mut cur_lines: Vec<&str> = Vec::new();
    for line in trimmed.lines() {
        let is_heading =
            line.starts_with("# ") || line.starts_with("## ") || line.starts_with("### ");
        if line.trim().is_empty() {
            if !cur_lines.is_empty() {
                blocks.push(cur_lines.join("\n").trim().to_string());
                cur_lines.clear();
            }
        } else if is_heading {
            if !cur_lines.is_empty() {
                blocks.push(cur_lines.join("\n").trim().to_string());
                cur_lines.clear();
            }
            cur_lines.push(line.trim_end());
        } else {
            cur_lines.push(line.trim_end());
        }
    }
    if !cur_lines.is_empty() {
        blocks.push(cur_lines.join("\n").trim().to_string());
    }

    // Step 2: Pack blocks into bounded chunks, splitting oversized blocks on UTF-8 char boundaries.
    let mut chunks: Vec<String> = Vec::new();
    let mut current = String::new();
    for block in blocks {
        if block.is_empty() {
            continue;
        }
        let block_chars = block.chars().count();
        if block.len() <= max_bytes && block_chars <= max_chars {
            if current.is_empty() {
                current = block;
            } else {
                let merged_bytes = current.len() + 2 + block.len();
                let merged_chars = current.chars().count() + 2 + block_chars;
                if merged_bytes <= max_bytes && merged_chars <= max_chars {
                    current.push_str("\n\n");
                    current.push_str(&block);
                } else {
                    chunks.push(core::mem::take(&mut current));
                    current = block;
                }
            }
        } else {
            if !current.is_empty() {
                chunks.push(core::mem::take(&mut current));
            }
            split_oversized_block(&block, max_bytes, max_chars, &mut chunks);
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

fn split_oversized_block(block: &str, max_bytes: usize, max_chars: usize, out: &mut Vec<String>) {
    let mut rest = block.trim();
    while !rest.is_empty() {
        let mut slice = clip_utf8_bytes_and_chars(rest, max_bytes, max_chars);
        if slice.is_empty() {
            // Single UTF-8 char exceeds `max_bytes`; skip safely to guarantee progress and no panic.
            let Some(first_ch) = rest.chars().next() else {
                break;
            };
            rest = rest[first_ch.len_utf8()..].trim_start();
            continue;
        }
        if slice.len() < rest.len() {
            // Prefer breaking on the last newline or whitespace inside the second half of `slice`.
            if let Some(pos) = slice.rfind(['\n', ' '])
                && pos >= slice.len() / 2
            {
                slice = &slice[..pos];
            }
        }
        let piece = slice.trim();
        if !piece.is_empty() {
            out.push(piece.to_string());
        }
        rest = rest[slice.len()..].trim_start();
    }
}

#[derive(Clone, Copy)]
struct FitPieceBudget {
    avail_bytes: usize,
    avail_chars: usize,
    max_tokens: usize,
    scrub_temps: bool,
}

fn fit_piece_within_remaining<F>(
    assembled: &str,
    sep: &str,
    raw_text: &str,
    budget: FitPieceBudget,
    token_counter: &mut F,
) -> String
where
    F: FnMut(&str) -> usize,
{
    let mut clipped = clip_utf8_bytes_and_chars(raw_text, budget.avail_bytes, budget.avail_chars);
    let mut probe = String::with_capacity(assembled.len() + sep.len() + clipped.len());
    while !clipped.is_empty() {
        let trimmed = clipped.trim();
        if trimmed.is_empty() {
            if budget.scrub_temps {
                scrub_string_capacity(&mut probe);
            }
            return String::new();
        }
        probe.clear();
        probe.push_str(assembled);
        probe.push_str(sep);
        probe.push_str(trimmed);
        if token_counter(&probe) <= budget.max_tokens {
            let out = trimmed.to_string();
            if budget.scrub_temps {
                scrub_string_capacity(&mut probe);
            }
            return out;
        }
        let char_len = clipped.chars().count();
        let next_chars = char_len.saturating_sub((char_len / 8).max(1));
        clipped = clip_utf8_bytes_and_chars(clipped, budget.avail_bytes, next_chars);
    }
    if budget.scrub_temps {
        scrub_string_capacity(&mut probe);
    }
    String::new()
}

fn clip_utf8_bytes_and_chars(text: &str, max_bytes: usize, max_chars: usize) -> &str {
    if max_bytes == 0 || max_chars == 0 {
        return "";
    }
    let mut byte_end = 0usize;
    for (char_count, (idx, ch)) in text.char_indices().enumerate() {
        let next_end = idx + ch.len_utf8();
        if next_end > max_bytes || char_count >= max_chars {
            break;
        }
        byte_end = next_end;
    }
    &text[..byte_end]
}

#[inline]
fn sanitize_score(score: f32) -> f32 {
    if score.is_finite() { score } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_liminal::{POLICY_TAG_SECRET, RESTRICT_NO_EGRESS};

    const CANARY: &str = "LMNK_CANARY_PACKER_SECRET_9E2B";

    fn ws_tokens(s: &str) -> usize {
        s.split_whitespace().count()
    }

    #[test]
    fn public_packing_has_0bit_non_interference_and_positive_control() {
        let make_public_base = || {
            vec![
                PackCandidate::public(
                    2,
                    "Grounded fact alpha = 1/128.",
                    0.85,
                    PackPriority::GroundedFact,
                ),
                PackCandidate::public(1, "Pinned guard beta_Q7.", 0.90, PackPriority::PinnedFact),
                PackCandidate::public(
                    3,
                    "Elastic background detail.",
                    0.50,
                    PackPriority::ElasticContext,
                ),
            ]
        };
        let public_only = make_public_base();
        let mut with_100_secrets = make_public_base();
        for k in 0u32..100u32 {
            // Mix Confined wrapper AND mistakenly Public wrapper carrying SECRET/NO_EGRESS/local_only.
            with_100_secrets.push(PackCandidate {
                id: 1000 + k,
                item: if k % 2 == 0 {
                    BoundaryTextItem::confined(format!("{CANARY}_{k}"))
                } else {
                    BoundaryTextItem::public(format!("{CANARY}_{k}"))
                },
                score: 999.0,
                priority: PackPriority::GuardRequired,
                policy_tag: if k % 3 == 0 {
                    PolicyTag::new(POLICY_TAG_SECRET)
                } else {
                    PolicyTag::NONE
                },
                restrict_mask: if k % 3 == 1 { RESTRICT_NO_EGRESS } else { 0 },
                local_only: k % 3 == 2,
            });
        }

        let hint = BudgetHint::nominal(256, 256, 64);
        let out_clean = pack_public_context(&public_only, &hint, " | ", ws_tokens);
        let ScopedPackOutcome::Public {
            context: out_mixed,
            audit,
        } = pack_for_scope(
            PackScope::PublicOnly,
            &with_100_secrets,
            &hint,
            " | ",
            ws_tokens,
        )
        else {
            panic!("expected Public variant");
        };

        // Exact 0-bit non-interference across ALL fields of PublicPackedContext.
        assert_eq!(out_clean, out_mixed);
        assert!(!out_mixed.text.as_str().contains(CANARY));
        assert!(!format!("{out_mixed:?}").contains(CANARY));
        assert_eq!(audit.confined_excluded_count, 100);
        assert_eq!(audit.confined_included_count, 0);
        assert_eq!(audit.total_candidates_seen, 103);

        // Positive control: explicitly public candidate carrying CANARY IS detected in output.
        let pos_cands = vec![PackCandidate::public(
            99,
            format!("positive control {CANARY}"),
            0.99,
            PackPriority::GroundedFact,
        )];
        let out_pos = pack_public_context(&pos_cands, &hint, " | ", ws_tokens);
        assert!(out_pos.text.as_str().contains(CANARY));

        // LocalInclusive wraps output in ConfinedText whose Debug/Display is "[REDACTED]".
        let ScopedPackOutcome::Local {
            text: local_text,
            audit: local_audit,
            ..
        } = pack_for_scope(
            PackScope::LocalInclusive,
            &with_100_secrets[..5],
            &hint,
            " | ",
            ws_tokens,
        )
        else {
            panic!("expected Local variant");
        };
        assert_eq!(format!("{local_text:?}"), "[REDACTED]");
        assert!(!format!("{local_text}").contains(CANARY));
        assert!(local_audit.confined_included_count > 0);
        assert!(local_text.expose_confined_str().contains(CANARY));
    }

    #[test]
    fn packer_is_order_independent_and_respects_zero_and_utf8_budgets() {
        let make_triple = || {
            (
                PackCandidate::public(10, "First fact 123.", 0.80, PackPriority::GroundedFact),
                PackCandidate::public(20, "Second fact 456.", 0.80, PackPriority::GroundedFact),
                PackCandidate::public(30, "Top guard.", 0.95, PackPriority::GuardRequired),
            )
        };
        let (a1, a2, a3) = make_triple();
        let (b1, b2, b3) = make_triple();
        let hint = BudgetHint::nominal(120, 120, 32);

        let a = pack_public_context(&[a1, a2, a3], &hint, " | ", ws_tokens);
        let b = pack_public_context(&[b2, b3, b1], &hint, " | ", ws_tokens);
        assert_eq!(a, b);
        assert_eq!(a.adopted[0].id, 30);
        assert_eq!(a.adopted[1].id, 10);
        assert_eq!(a.adopted[2].id, 20);

        // Zero budget never panics and drops cleanly.
        let zero_hint = BudgetHint::nominal(0, 0, 0);
        let z = pack_public_context(
            &[PackCandidate::public(
                1,
                "hello",
                1.0,
                PackPriority::PinnedFact,
            )],
            &zero_hint,
            " | ",
            ws_tokens,
        );
        assert!(z.text.is_empty());
        assert_eq!(z.dropped_over_budget, 1);

        // Multi-byte UTF-8 truncation never splits a character.
        let ja = "\u{4F4D}\u{76F8}\u{91CF}\u{5B50}\u{5316}\u{30B9}\u{30B1}\u{30FC}\u{30EB}";
        let clipped = truncate_to_budget(ja, 10, 10, 10, ws_tokens);
        assert!(clipped.len() <= 10);
        assert!(clipped.chars().count() <= 10);
        assert_eq!(clipped.chars().count(), 3); // 3 * 3 bytes = 9 <= 10
    }

    #[test]
    fn contour_directive_guard_priority_and_pressure_shed_elastic_context() {
        let mut pulse = liminika_liminal::BoundaryPulse::zeroed();
        pulse.headroom_q7 = 48; // contracted physical headroom
        pulse.pulse_flags = liminika_liminal::PULSE_FLAG_POLICY_VETO;
        let dir = crate::contour::LlmContourProjector::project_from_pulse(
            &pulse,
            liminika_kernel::CrossKindTension::none(),
            false,
            false,
        );
        let hint = BudgetHint::from_contour(&dir, 64, 64, 16);
        assert!(hint.guard_priority);
        assert!(hint.minimal_context);
        assert_eq!(hint.effective_elastic_bytes(), 0);

        let cands = vec![
            PackCandidate::public(1, "Elastic long fluff.", 0.99, PackPriority::ElasticContext),
            PackCandidate::public(
                2,
                "Mandatory guard rule.",
                0.20,
                PackPriority::GuardRequired,
            ),
        ];
        let out = pack_public_context(&cands, &hint, " | ", ws_tokens);
        assert_eq!(out.adopted.len(), 1);
        assert_eq!(out.adopted[0].id, 2);
        assert_eq!(out.dropped_over_budget, 1);
    }

    #[test]
    fn deterministic_chunk_slicer_preserves_headings_and_strict_bounds() {
        let doc = concat!(
            "## Section 1\nAlpha beta gamma.\n\n",
            "## Section 2\nDelta epsilon zeta eta theta iota kappa lambda.\n\n",
            "### Sub 2.1\n\u{4F4D}\u{76F8}\u{306E}\u{5B9A}\u{7FA9}\u{3067}\u{3059}\u{3002}"
        );
        let chunks = slice_deterministic_chunks(doc, 40, 32);
        assert!(chunks.len() >= 3);
        for c in &chunks {
            assert!(c.len() <= 40, "chunk exceeded max_bytes: {c:?}");
            assert!(c.chars().count() <= 32, "chunk exceeded max_chars: {c:?}");
        }
        assert!(slice_deterministic_chunks(doc, 0, 10).is_empty());
        assert!(slice_deterministic_chunks("   ", 40, 40).is_empty());
    }

    #[test]
    fn guard_reservation_never_inverts_when_reserve_exceeds_half_or_equals_max_bytes() {
        // When guard_priority is true and a GuardRequired candidate cannot fit (e.g. token cap or
        // reserve == max_bytes), non-guard items must NEVER encroach on guard_reserve.
        let mut full_reserve = BudgetHint::nominal(40, 40, 16);
        full_reserve.guard_priority = true;
        full_reserve.min_guard_bytes = 40;

        let cands = vec![
            // Guard item is 60 bytes so it exceeds max_bytes=40 and is dropped (`guard_bytes_used == 0`),
            // yet its presence with `min_guard_bytes = 40` must leave 0 bytes for non-guard items.
            PackCandidate::public(
                1,
                "GGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGG",
                0.9,
                PackPriority::GuardRequired,
            ),
            PackCandidate::public(2, "Pinned fact", 0.95, PackPriority::PinnedFact),
            PackCandidate::public(3, "Elastic fluff", 0.99, PackPriority::ElasticContext),
        ];
        // Use a custom token counter where the guard item takes 100 tokens (dropped by max_tokens=16)
        // so `guard_bytes_used` stays 0 when PinnedFact / ElasticContext are evaluated.
        let out = pack_public_context(&cands, &full_reserve, " | ", |s| {
            if s.starts_with('G') { 100 } else { 1 }
        });
        assert!(
            out.adopted.is_empty(),
            "non-guard items encroached on full guard_reserve: {:?}",
            out.adopted
        );

        // When guard_reserve > max_bytes / 2 (e.g. 30 out of 40), non-guard ceiling must be
        // strictly 40 - 30 = 10 bytes (NOT max(10, 30) = 30!).
        let mut majority_reserve = BudgetHint::nominal(40, 40, 16);
        majority_reserve.guard_priority = true;
        majority_reserve.min_guard_bytes = 30;
        let out_maj = pack_public_context(&cands, &majority_reserve, " | ", |s| {
            if s.starts_with('G') { 100 } else { 1 }
        });
        assert!(
            out_maj.text.len() <= 10,
            "non-guard text {} exceeded max_bytes - guard_reserve (10): {:?}",
            out_maj.text.len(),
            out_maj.text
        );
    }
}
