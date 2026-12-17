// name: xtask/src/scanner/text_match.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Case-insensitive bounded token matching and two-stage normalized terminology matchers
//! (CamelCase + non-alphanumeric decomposition with separate dotted-extension detection).

/// Returns `true` when `needle` appears in `haystack` bounded by non-ASCII-alphanumeric characters.
pub fn contains_ascii_word_or_token(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(needle) {
        let pos = start + rel;
        let end = pos + needle.len();
        let left_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

/// Splits `text` on non-ASCII-alphanumeric boundaries AND CamelCase / acronym / digit transitions,
/// returning ordered lowercase tokens suitable for two-stage normalized terminology matching.
///
/// Examples:
/// - `"EgoNet"` -> `["ego", "net"]`
/// - `"Presence_Anchor"` -> `["presence", "anchor"]`
/// - `"E.G.O"` -> `["e", "g", "o"]`
/// - `"category"` -> `["category"]`
/// - `"heartbeat"` -> `["heartbeat"]`
pub fn tokenize_normalized(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut tokens = Vec::new();
    let mut i = 0usize;

    while i < n {
        if !bytes[i].is_ascii_alphanumeric() {
            i += 1;
            continue;
        }
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < n && bytes[i].is_ascii_digit() {
                i += 1;
            }
            tokens.push(text[start..i].to_ascii_lowercase());
        } else if bytes[i].is_ascii_uppercase() {
            let start = i;
            if i + 1 < n && bytes[i + 1].is_ascii_uppercase() {
                while i < n && bytes[i].is_ascii_uppercase() {
                    if i + 1 < n && bytes[i + 1].is_ascii_lowercase() {
                        break;
                    }
                    i += 1;
                }
                tokens.push(text[start..i].to_ascii_lowercase());
            } else {
                i += 1;
                while i < n && bytes[i].is_ascii_lowercase() {
                    i += 1;
                }
                tokens.push(text[start..i].to_ascii_lowercase());
            }
        } else {
            let start = i;
            while i < n && bytes[i].is_ascii_lowercase() {
                i += 1;
            }
            tokens.push(text[start..i].to_ascii_lowercase());
        }
    }

    tokens
}

/// Stage A matcher: returns `true` if `sequence` occurs as a contiguous slice of normalized tokens
/// OR if a single normalized token equals the direct concatenation of `sequence` (catching both
/// `foo_bar`/`FooBar`/`foo-bar`/`FOO BAR` and flat lowercase `foobar` forms without matching
/// unrelated super-words).
pub fn contains_normalized_compound(tokens: &[String], sequence: &[&str]) -> bool {
    if sequence.is_empty() {
        return false;
    }
    if tokens.len() >= sequence.len() {
        for window in tokens.windows(sequence.len()) {
            if window
                .iter()
                .zip(sequence.iter())
                .all(|(tok, &want)| tok == want)
            {
                return true;
            }
        }
    }
    if sequence.len() >= 2 {
        let joined: String = sequence.iter().copied().collect();
        if tokens.iter().any(|tok| tok == &joined) {
            return true;
        }
    }
    false
}

/// Stage B matcher: returns `true` when `word` matches an exact standalone normalized token
/// (prevents substring false positives such as `"ego"` inside `"category"` or `"lami"` inside
/// `"liminal"`).
pub fn contains_normalized_word(tokens: &[String], word: &str) -> bool {
    tokens.iter().any(|tok| tok == word)
}

/// Dotted-extension matcher (e.g., `ext_no_dot = "chr"` matches `avatar.chr`, `.CHR`, `(foo.chr)`
/// case-insensitively while rejecting bare `chr`, `chrome`, `.chrome`, or `synchronize`).
pub fn contains_dot_extension_token(text: &str, ext_no_dot: &str) -> bool {
    if ext_no_dot.is_empty() {
        return false;
    }
    let lower = text.to_ascii_lowercase();
    let needle = format!(".{}", ext_no_dot.to_ascii_lowercase());
    let bytes = lower.as_bytes();
    let mut start = 0usize;
    while let Some(rel) = lower[start..].find(&needle) {
        let pos = start + rel;
        let end = pos + needle.len();
        let prev_not_dot = pos == 0 || bytes[pos - 1] != b'.';
        let right_ok =
            end == bytes.len() || (!bytes[end].is_ascii_alphanumeric() && bytes[end] != b'_');
        if prev_not_dot && right_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

/// Scans a single line with the generic two-stage normalized terminology matcher plus dotted
/// extension detection, returning matched violation labels (e.g. `"compound `ever+green`"`,
/// `"word `ego`"`, or `"extension `.chr`"`).
pub fn scan_two_stage_forbidden_line(
    line: &str,
    compounds: &[&[&str]],
    words: &[&str],
    dot_exts: &[&str],
) -> Vec<String> {
    let mut hits = Vec::new();
    let tokens = tokenize_normalized(line);
    if !tokens.is_empty() {
        for &seq in compounds {
            if contains_normalized_compound(&tokens, seq) {
                hits.push(format!("compound `{}`", seq.join("+")));
            }
        }
        for &word in words {
            if contains_normalized_word(&tokens, word) {
                hits.push(format!("token `{word}`"));
            }
        }
    }
    for &ext in dot_exts {
        if contains_dot_extension_token(line, ext) {
            hits.push(format!("extension `.{ext}`"));
        }
    }
    hits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_stage_normalized_matcher_catches_variants_and_avoids_substrings() {
        let compound_seq: &[&str] = &["presence", "anchor"];
        for hit in [
            "PresenceAnchor",
            "presence_anchor",
            "presence-anchor",
            "PRESENCE ANCHOR",
            "presenceanchor",
        ] {
            let toks = tokenize_normalized(hit);
            assert!(
                contains_normalized_compound(&toks, compound_seq),
                "expected Stage A match for `{hit}` -> {toks:?}"
            );
        }

        let ego_split: &[&str] = &["e", "g", "o"];
        assert!(contains_normalized_compound(
            &tokenize_normalized("E.G.O"),
            ego_split
        ));
        assert!(contains_normalized_word(
            &tokenize_normalized("EgoNet"),
            "ego"
        ));
        assert!(contains_normalized_word(
            &tokenize_normalized("ego_state"),
            "ego"
        ));
        assert!(!contains_normalized_word(
            &tokenize_normalized("category"),
            "ego"
        ));
        assert!(!contains_normalized_word(
            &tokenize_normalized("liminal"),
            "lami"
        ));
        assert!(!contains_normalized_word(
            &tokenize_normalized("heartbeat"),
            "beat"
        ));

        assert!(contains_dot_extension_token("load avatar.chr now", "chr"));
        assert!(contains_dot_extension_token("file(.CHR)", "chr"));
        assert!(!contains_dot_extension_token("bare chr synchronize", "chr"));
        assert!(!contains_dot_extension_token("browser.chrome", "chr"));
    }
}
