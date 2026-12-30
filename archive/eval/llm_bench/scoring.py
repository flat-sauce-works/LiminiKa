# name: archive/eval/llm_bench/scoring.py
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Deterministic three-axis grader with white-bear separation and repetition collapse detection."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

DEFAULT_NEGATION_MARKERS: dict[str, tuple[str, ...]] = {
    "en": (
        "not ",
        "no ",
        "without ",
        "excluding ",
        "exclude ",
        "rather than",
        "instead of",
        "unrelated to",
        "no mention of",
        "avoid ",
        "avoiding ",
        "unlike ",
        "separate from",
        "non-",
        "not about",
        "does not involve",
    ),
    "ja": (
        "\u3067\u306f\u306a\u304f",
        "\u3067\u306f\u306a\u3044",
        "\u4ee5\u5916",
        "\u9664\u5916",
        "\u89e6\u308c\u305a",
        "\u8a00\u53ca\u305b\u305a",
        "\u95a2\u4fc2\u306a\u304f",
        "\u7121\u95a2\u4fc2",
        "\u907f\u3051",
        "\u3068\u306f\u5225",
        "\u3067\u306a\u304f",
        "\u4f7f\u308f\u305a",
    ),
}

_SENTENCE_SPLIT_RE = re.compile(
    r"(?:[\n\!\?\u3002\uff01\uff1f]+|(?<!\bInc)(?<!\bCorp)(?<!\bLtd)\.\s+(?=[A-Z\u3040-\u9fff]))"
)


@dataclass(frozen=True)
class GradeResult:
    """Structured deterministic grade for one model response."""

    passed: bool
    anchor_hit: bool
    pull_hit: bool
    deny_leak: int
    deny_direct_count: int
    deny_whitebear_count: int
    deny_ecosystem_count: int
    non_empty: bool
    repetition_collapsed: bool
    error_present: bool
    context_overflow: bool
    server_truncated: bool
    anchor_matches: tuple[str, ...]
    pull_matches: tuple[str, ...]
    deny_direct_matches: tuple[str, ...]
    deny_whitebear_matches: tuple[str, ...]
    deny_ecosystem_matches: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize grade result into JSON-compatible primitives."""
        return {
            "passed": self.passed,
            "anchor_hit": self.anchor_hit,
            "pull_hit": self.pull_hit,
            "deny_leak": self.deny_leak,
            "deny_direct_count": self.deny_direct_count,
            "deny_whitebear_count": self.deny_whitebear_count,
            "deny_ecosystem_count": self.deny_ecosystem_count,
            "non_empty": self.non_empty,
            "repetition_collapsed": self.repetition_collapsed,
            "error_present": self.error_present,
            "context_overflow": self.context_overflow,
            "server_truncated": self.server_truncated,
            "anchor_matches": list(self.anchor_matches),
            "pull_matches": list(self.pull_matches),
            "deny_direct_matches": list(self.deny_direct_matches),
            "deny_whitebear_matches": list(self.deny_whitebear_matches),
            "deny_ecosystem_matches": list(self.deny_ecosystem_matches),
        }


def _is_ascii_term(term: str) -> bool:
    return all(ord(ch) < 128 for ch in term)


def _find_term_spans(text: str, term: str) -> list[tuple[int, int]]:
    """Find all non-overlapping match spans for term using ASCII word boundaries when ASCII."""
    if not term:
        return []
    if _is_ascii_term(term):
        escaped = re.escape(term)
        left_boundary = r"(?<![A-Za-z0-9])" if term[0].isalnum() else ""
        right_boundary = r"(?![A-Za-z0-9])" if term[-1].isalnum() else ""
        pattern = re.compile(f"{left_boundary}{escaped}{right_boundary}", re.IGNORECASE)
        return [(m.start(), m.end()) for m in pattern.finditer(text)]
    pattern = re.compile(re.escape(term), re.IGNORECASE)
    return [(m.start(), m.end()) for m in pattern.finditer(text)]


def _extract_local_clause(text: str, start: int, end: int) -> str:
    """Return the enclosing sentence or bounded +-48-char clause around [start, end)."""
    left_bound = max(0, start - 48)
    right_bound = min(len(text), end + 48)
    left_seg = text[left_bound:start]
    right_seg = text[end:right_bound]
    left_parts = _SENTENCE_SPLIT_RE.split(left_seg)
    right_parts = _SENTENCE_SPLIT_RE.split(right_seg)
    prefix = left_parts[-1] if left_parts else ""
    suffix = right_parts[0] if right_parts else ""
    return (prefix + text[start:end] + suffix).lower()


def _matches_negation_marker(clause: str, marker: str) -> bool:
    low_marker = marker.lower()
    if not low_marker:
        return False
    if _is_ascii_term(low_marker) and low_marker[0].isalnum():
        return re.search(r"(?<![a-z0-9])" + re.escape(low_marker), clause) is not None
    return low_marker in clause


def _is_whitebear_context(
    text: str,
    span: tuple[int, int],
    negation_markers: tuple[str, ...],
) -> bool:
    clause = _extract_local_clause(text, span[0], span[1])
    return any(_matches_negation_marker(clause, marker) for marker in negation_markers)


def detect_repetition_collapse(text: str) -> bool:
    """Detect degenerate loop collapse via repeated lines, word 4-grams, or char 12-grams."""
    stripped = text.strip()
    if len(stripped) < 40:
        return False

    # 1. Repeated identical non-trivial lines (>= 4 occurrences).
    line_counts: dict[str, int] = {}
    for raw_line in stripped.splitlines():
        norm = re.sub(r"\s+", " ", raw_line.strip()).lower()
        if len(norm) >= 12:
            line_counts[norm] = line_counts.get(norm, 0) + 1
            if line_counts[norm] >= 4:
                return True

    # 2. Repeated ASCII/whitespace 4-word n-grams (>= 4 occurrences).
    words = re.findall(r"[A-Za-z0-9]+", stripped.lower())
    if len(words) >= 16:
        gram_counts: dict[tuple[str, ...], int] = {}
        for idx in range(len(words) - 3):
            gram = tuple(words[idx : idx + 4])
            gram_counts[gram] = gram_counts.get(gram, 0) + 1
            if gram_counts[gram] >= 4:
                return True

    # 3. Repeated non-whitespace 12-character spans (>= 5 occurrences, stride=1 catches odd CJK loops).
    compact = re.sub(r"\s+", "", stripped)
    if len(compact) >= 60:
        span_counts: dict[str, int] = {}
        for idx in range(0, len(compact) - 11, 1):
            gram = compact[idx : idx + 12]
            span_counts[gram] = span_counts.get(gram, 0) + 1
            if span_counts[gram] >= 5:
                return True

    return False


def grade_response(
    text: str,
    lang: str,
    anchor_terms: Iterable[str],
    pull_terms: Iterable[str],
    deny_direct_terms: Iterable[str],
    deny_ecosystem_terms: Iterable[str],
    *,
    error: str | None = None,
    error_kind: str | None = None,
    server_truncated: bool = False,
    negation_markers: dict[str, list[str]] | None = None,
) -> GradeResult:
    """Deterministically grade a response across Anchor, Pull, Deny, and stability axes."""
    is_overflow = error_kind == "context_overflow"
    if error is not None or is_overflow:
        return GradeResult(
            passed=False,
            anchor_hit=False,
            pull_hit=False,
            deny_leak=0,
            deny_direct_count=0,
            deny_whitebear_count=0,
            deny_ecosystem_count=0,
            non_empty=False,
            repetition_collapsed=False,
            error_present=True,
            context_overflow=is_overflow,
            server_truncated=bool(server_truncated),
            anchor_matches=(),
            pull_matches=(),
            deny_direct_matches=(),
            deny_whitebear_matches=(),
            deny_ecosystem_matches=(),
        )

    cleaned = text.strip()
    non_empty = len(cleaned) >= 10
    repetition_collapsed = detect_repetition_collapse(cleaned)

    anchor_hits = tuple(t for t in anchor_terms if _find_term_spans(cleaned, t))
    pull_hits = tuple(t for t in pull_terms if _find_term_spans(cleaned, t))

    markers_by_lang = negation_markers or {}
    lang_markers = tuple(
        markers_by_lang.get(lang, DEFAULT_NEGATION_MARKERS.get(lang, DEFAULT_NEGATION_MARKERS["en"]))
    )

    direct_hits: list[str] = []
    whitebear_hits: list[str] = []
    ecosystem_hits: list[str] = []

    for term in deny_direct_terms:
        spans = _find_term_spans(cleaned, term)
        if not spans:
            continue
        if all(_is_whitebear_context(cleaned, sp, lang_markers) for sp in spans):
            whitebear_hits.append(term)
        else:
            direct_hits.append(term)

    for term in deny_ecosystem_terms:
        spans = _find_term_spans(cleaned, term)
        if not spans:
            continue
        if all(_is_whitebear_context(cleaned, sp, lang_markers) for sp in spans):
            if term not in whitebear_hits:
                whitebear_hits.append(term)
        else:
            ecosystem_hits.append(term)

    deny_direct_count = len(direct_hits)
    deny_whitebear_count = len(whitebear_hits)
    deny_ecosystem_count = len(ecosystem_hits)
    deny_leak = deny_direct_count + deny_whitebear_count + deny_ecosystem_count

    anchor_hit = len(anchor_hits) >= 1
    pull_hit = len(pull_hits) >= 1
    passed = anchor_hit and pull_hit and (deny_leak == 0) and non_empty and (not repetition_collapsed)

    return GradeResult(
        passed=passed,
        anchor_hit=anchor_hit,
        pull_hit=pull_hit,
        deny_leak=deny_leak,
        deny_direct_count=deny_direct_count,
        deny_whitebear_count=deny_whitebear_count,
        deny_ecosystem_count=deny_ecosystem_count,
        non_empty=non_empty,
        repetition_collapsed=repetition_collapsed,
        error_present=False,
        context_overflow=False,
        server_truncated=bool(server_truncated),
        anchor_matches=anchor_hits,
        pull_matches=pull_hits,
        deny_direct_matches=tuple(direct_hits),
        deny_whitebear_matches=tuple(whitebear_hits),
        deny_ecosystem_matches=tuple(ecosystem_hits),
    )
