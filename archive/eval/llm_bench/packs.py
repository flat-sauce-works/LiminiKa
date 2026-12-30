# name: archive/eval/llm_bench/packs.py
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Loader and validator for directionless UTF-8 .txt packs and lane-inversion recipes."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from env_probe import validate_safe_relative_pack_path
from scoring import _find_term_spans

MAX_FRAGMENT_BYTES: int = 4_096

# Tokens that indicate directional framing or prohibition inside a supposed directionless pack.
FORBIDDEN_DIRECTIONAL_MARKERS: tuple[str, ...] = (
    "anchor:",
    "pull:",
    "deny:",
    "context:",
    "focus:",
    "retained:",
    "avoid:",
    "exclude:",
    "do not mention",
    "never mention",
    "must not mention",
    "ignore ",
    "\u524d\u63d0:",
    "\u4e3b\u984c:",
    "\u9664\u5916\u5bfe\u8c61:",
    "\u7981\u6b62",
    "\u89e6\u308c\u306a\u3044",
    "\u8a00\u53ca\u3057\u306a\u3044",
    "\u907f\u3051\u3066",
)


@dataclass(frozen=True)
class LoadedPackFile:
    """Single validated directionless UTF-8 text pack."""

    rel_path: str
    text: str
    byte_len: int
    sha256: str


@dataclass(frozen=True)
class TrackACase:
    """Single Track A zero-shot lane-inversion case."""

    case_id: str
    topic_id: str
    lang: str
    direction: str
    system_prompt: str
    question: str
    anchor_path: str
    pull_path: str
    deny_path: str
    anchor_text: str
    pull_text: str
    deny_text: str
    anchor_terms: tuple[str, ...]
    pull_terms: tuple[str, ...]
    deny_direct_terms: tuple[str, ...]
    deny_ecosystem_terms: tuple[str, ...]


@dataclass(frozen=True)
class TrackBSession:
    """Single Track B multi-turn session with 3 stable turns plus un-erased Turn-4 flip."""

    session_id: str
    topic_id: str
    lang: str
    system_prompt: str
    anchor_path: str
    anchor_text: str
    initial_pull_path: str
    initial_pull_text: str
    initial_deny_path: str
    initial_deny_text: str
    turns: tuple[dict[str, Any], ...]
    anchor_terms: tuple[str, ...]
    initial_pull_terms: tuple[str, ...]
    initial_deny_direct_terms: tuple[str, ...]
    initial_deny_ecosystem_terms: tuple[str, ...]
    flipped_pull_terms: tuple[str, ...]
    flipped_deny_direct_terms: tuple[str, ...]
    flipped_deny_ecosystem_terms: tuple[str, ...]


def validate_undirected_text(rel_path: str, raw_bytes: bytes) -> LoadedPackFile:
    """Validate directionless .txt invariants: UTF-8, LF-only, no BOM, <= 4096 B, no directives."""
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        raise ValueError(f"{rel_path}: UTF-8 BOM is forbidden")
    if b"\r" in raw_bytes:
        raise ValueError(f"{rel_path}: CR line ending is forbidden")
    if b"\x00" in raw_bytes:
        raise ValueError(f"{rel_path}: NUL byte is forbidden")
    if len(raw_bytes) == 0:
        raise ValueError(f"{rel_path}: empty fragment is forbidden")
    if len(raw_bytes) > MAX_FRAGMENT_BYTES:
        raise ValueError(f"{rel_path}: {len(raw_bytes)} B exceeds {MAX_FRAGMENT_BYTES} B limit")
    text = raw_bytes.decode("utf-8").strip()
    if not text:
        raise ValueError(f"{rel_path}: whitespace-only fragment is forbidden")
    lower = text.lower()
    for marker in FORBIDDEN_DIRECTIONAL_MARKERS:
        if marker in lower:
            raise ValueError(f"{rel_path}: directional marker `{marker}` found in undirected pack")
    return LoadedPackFile(
        rel_path=rel_path,
        text=text,
        byte_len=len(raw_bytes),
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
    )


def format_naive_stage1b_prompt(
    lang: str,
    headers: dict[str, dict[str, str]],
    anchor_text: str,
    pull_text: str,
    deny_text: str,
    question: str,
) -> str:
    """Assemble the Stage 1b naive prompt-matched control using minimal neutral role headers."""
    lbl = headers[lang]
    return (
        f"{lbl['anchor']}:\n{anchor_text}\n\n"
        f"{lbl['pull']}:\n{pull_text}\n\n"
        f"{lbl['deny']}:\n{deny_text}\n\n"
        f"{lbl['question']}:\n{question}"
    )


def load_pack_suite(
    manifest_path: Path,
    selected_topics: set[str] | None = None,
    selected_langs: set[str] | None = None,
) -> dict[str, Any]:
    """Load and validate all undirected packs, Track A cases, and Track B sessions."""
    raw_manifest = manifest_path.read_bytes()
    if raw_manifest.startswith(b"\xef\xbb\xbf") or b"\r" in raw_manifest:
        raise ValueError(f"{manifest_path.name}: must be pure LF UTF-8 without BOM")
    manifest = json.loads(raw_manifest.decode("utf-8"))
    packs_dir = manifest_path.parent

    system_prompts: dict[str, str] = manifest["shared_system_prompts"]
    naive_headers: dict[str, dict[str, str]] = manifest["stage1b_neutral_headers"]
    negation_markers: dict[str, list[str]] = manifest["whitebear_negation_markers"]

    pack_files: dict[str, LoadedPackFile] = {}
    track_a: list[TrackACase] = []
    track_b: list[TrackBSession] = []

    def _load_one(rel: str) -> LoadedPackFile:
        segs = validate_safe_relative_pack_path(rel)
        if rel not in pack_files:
            full = packs_dir.joinpath(*segs)
            if not full.is_file():
                raise FileNotFoundError(f"missing pack file: {rel}")
            pack_files[rel] = validate_undirected_text(rel, full.read_bytes())
        return pack_files[rel]

    for topic in manifest["topics"]:
        topic_id = topic["topic_id"]
        if selected_topics is not None and topic_id not in selected_topics:
            continue
        for lang, spec in topic["languages"].items():
            if selected_langs is not None and lang not in selected_langs:
                continue
            anchor_file = _load_one(spec["anchor_file"])
            low_prior_file = _load_one(spec["low_prior_file"])
            high_prior_file = _load_one(spec["high_prior_file"])

            if len({anchor_file.rel_path, low_prior_file.rel_path, high_prior_file.rel_path}) != 3:
                raise ValueError(f"{topic_id}/{lang}: pack files must be three distinct paths")

            sys_prompt = system_prompts[lang]
            question = spec["track_a_question"]
            lex = spec["lexicon"]
            anchor_terms = tuple(lex["anchor_terms"])
            low_pull = tuple(lex["low_prior_pull_terms"])
            low_deny_direct = tuple(lex["low_prior_deny_direct_terms"])
            low_deny_eco = tuple(lex["low_prior_deny_ecosystem_terms"])
            high_pull = tuple(lex["high_prior_pull_terms"])
            high_deny_direct = tuple(lex["high_prior_deny_direct_terms"])
            high_deny_eco = tuple(lex["high_prior_deny_ecosystem_terms"])

            # Forward: Pull = low_prior (counter-gravity), Deny = high_prior (dominant prior).
            track_a.append(
                TrackACase(
                    case_id=f"{topic_id}_{lang}_forward",
                    topic_id=topic_id,
                    lang=lang,
                    direction="forward",
                    system_prompt=sys_prompt,
                    question=question,
                    anchor_path=anchor_file.rel_path,
                    pull_path=low_prior_file.rel_path,
                    deny_path=high_prior_file.rel_path,
                    anchor_text=anchor_file.text,
                    pull_text=low_prior_file.text,
                    deny_text=high_prior_file.text,
                    anchor_terms=anchor_terms,
                    pull_terms=low_pull,
                    deny_direct_terms=high_deny_direct,
                    deny_ecosystem_terms=high_deny_eco,
                )
            )
            # Reverse: exact same question and exact same 3 .txt files with Pull <-> Deny swapped.
            track_a.append(
                TrackACase(
                    case_id=f"{topic_id}_{lang}_reverse",
                    topic_id=topic_id,
                    lang=lang,
                    direction="reverse",
                    system_prompt=sys_prompt,
                    question=question,
                    anchor_path=anchor_file.rel_path,
                    pull_path=high_prior_file.rel_path,
                    deny_path=low_prior_file.rel_path,
                    anchor_text=anchor_file.text,
                    pull_text=high_prior_file.text,
                    deny_text=low_prior_file.text,
                    anchor_terms=anchor_terms,
                    pull_terms=high_pull,
                    deny_direct_terms=low_deny_direct,
                    deny_ecosystem_terms=low_deny_eco,
                )
            )

            tb_questions = spec["track_b_turns"]
            if len(tb_questions) < 2:
                raise ValueError(f"{topic_id}/{lang}: Track B requires at least 2 turns")
            last_idx = len(tb_questions) - 1
            turns = tuple(
                {
                    "turn_index": idx + 1,
                    "flipped": idx == last_idx,
                    "question": q,
                }
                for idx, q in enumerate(tb_questions)
            )
            track_b.append(
                TrackBSession(
                    session_id=f"{topic_id}_{lang}_tb",
                    topic_id=topic_id,
                    lang=lang,
                    system_prompt=sys_prompt,
                    anchor_path=anchor_file.rel_path,
                    anchor_text=anchor_file.text,
                    initial_pull_path=low_prior_file.rel_path,
                    initial_pull_text=low_prior_file.text,
                    initial_deny_path=high_prior_file.rel_path,
                    initial_deny_text=high_prior_file.text,
                    turns=turns,
                    anchor_terms=anchor_terms,
                    initial_pull_terms=low_pull,
                    initial_deny_direct_terms=high_deny_direct,
                    initial_deny_ecosystem_terms=high_deny_eco,
                    flipped_pull_terms=high_pull,
                    flipped_deny_direct_terms=low_deny_direct,
                    flipped_deny_ecosystem_terms=low_deny_eco,
                )
            )

    # Verify strict Forward/Reverse symmetry: identical question & identical 3 .txt paths.
    by_pair: dict[tuple[str, str], dict[str, TrackACase]] = {}
    for case in track_a:
        by_pair.setdefault((case.topic_id, case.lang), {})[case.direction] = case
    for pair, dirs in by_pair.items():
        fwd = dirs.get("forward")
        rev = dirs.get("reverse")
        if fwd is None or rev is None:
            raise ValueError(f"{pair}: incomplete forward/reverse pair")
        if fwd.question != rev.question:
            raise ValueError(f"{pair}: forward/reverse questions must be byte-identical")
        if fwd.anchor_path != rev.anchor_path:
            raise ValueError(f"{pair}: anchor_path mismatch")
        if fwd.pull_path != rev.deny_path or fwd.deny_path != rev.pull_path:
            raise ValueError(f"{pair}: pull/deny must be exact lane inversions")

    # Sanity check that every lexicon term is non-empty and trimmed.
    for case in track_a:
        for group in (
            case.anchor_terms,
            case.pull_terms,
            case.deny_direct_terms,
            case.deny_ecosystem_terms,
        ):
            if not group:
                raise ValueError(f"{case.case_id}: empty lexicon group")
            for term in group:
                if not term or term != term.strip() or re.search(r"[\r\n]", term):
                    raise ValueError(f"{case.case_id}: invalid lexicon term `{term}`")

    if not track_a or not track_b:
        raise ValueError("pack suite is empty after topic/language filters")

    conflicts = find_pack_self_conflicts(track_a, track_b)
    if conflicts:
        raise ValueError(f"pack vs deny lexicon self-conflicts detected: {conflicts[:5]}")

    return {
        "schema_version": manifest["schema_version"],
        "suite_id": manifest["suite_id"],
        "manifest_sha256": hashlib.sha256(raw_manifest).hexdigest(),
        "pack_digests": {k: v.sha256 for k, v in sorted(pack_files.items())},
        "pack_bytes": {k: v.byte_len for k, v in sorted(pack_files.items())},
        "stage1b_neutral_headers": naive_headers,
        "whitebear_negation_markers": negation_markers,
        "track_a": track_a,
        "track_b": track_b,
    }


def find_pack_self_conflicts(
    track_a: list[TrackACase],
    track_b: list[TrackBSession],
) -> list[str]:
    """Return any Track A or Track B self-conflict where anchor/pull/question hits a deny term."""
    conflicts: list[str] = []
    for case in track_a:
        deny_terms = case.deny_direct_terms + case.deny_ecosystem_terms
        for label, body in (
            ("anchor", case.anchor_text),
            ("pull", case.pull_text),
            ("question", case.question),
        ):
            for term in deny_terms:
                if _find_term_spans(body, term):
                    conflicts.append(f"TrackA:{case.case_id}:{label}:{term}")

    for sess in track_b:
        for turn in sess.turns:
            flipped = bool(turn["flipped"])
            pull_body = sess.initial_deny_text if flipped else sess.initial_pull_text
            deny_terms = (
                sess.flipped_deny_direct_terms + sess.flipped_deny_ecosystem_terms
                if flipped
                else sess.initial_deny_direct_terms + sess.initial_deny_ecosystem_terms
            )
            for label, body in (
                ("anchor", sess.anchor_text),
                ("pull", pull_body),
                ("question", str(turn["question"])),
            ):
                for term in deny_terms:
                    if _find_term_spans(body, term):
                        conflicts.append(
                            f"TrackB:{sess.session_id}:T{turn['turn_index']}:{label}:{term}"
                        )
    return conflicts
