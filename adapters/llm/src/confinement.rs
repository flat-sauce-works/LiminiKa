// name: adapters/llm/src/confinement.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Type-level secret text confinement (`0` external deps, `0` `unsafe`, `0 std::fs`,
//! `--no-default-features` compatible).
//!
//! Enforces strict 0-bit non-interference between public and confined (`local_only` / `SECRET` /
//! `RESTRICT_NO_EGRESS`) text at compile time:
//! - [`ConfinedText`] intentionally omits `Deref<Target = str>`, `AsRef<str>`, and `Into<String>`.
//! - Both [`core::fmt::Debug`] and [`core::fmt::Display`] on [`ConfinedText`] emit the constant literal
//!   `"[REDACTED]"` with zero payload text, zero byte length, and zero hash digest (preventing
//!   length side-channels and dictionary hash probes).
//! - [`PackScope`] separates public-only projections from local-inclusive diagnostics without
//!   requiring `liminika-runtime` under `--no-default-features`.

use core::fmt;

use liminika_liminal::{
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, PolicyTag, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS,
    restrict_blocks_egress, scrub_bytes_in_place,
};

/// Constant redaction marker emitted for all confined text formatting (zero length/hash leakage).
pub const REDACTED_LABEL: &str = "[REDACTED]";

/// Overwrites every allocated byte of `buf` up to `buf.capacity()` (`0 unsafe`), clears its
/// length, and prevents dead-store elimination via `liminika_liminal::scrub_bytes_in_place`.
///
/// ```
/// use liminika_llm::confinement::scrub_vec_capacity;
///
/// let mut v = Vec::with_capacity(32);
/// v.extend_from_slice(b"secret-payload");
/// scrub_vec_capacity(&mut v);
/// assert!(v.is_empty());
/// ```
pub fn scrub_vec_capacity(buf: &mut Vec<u8>) {
    let cap = buf.capacity();
    if cap > 0 {
        buf.resize(cap, 0);
        scrub_bytes_in_place(buf.as_mut_slice());
    }
    buf.clear();
}

/// Overwrites every allocated byte of `s` up to `s.capacity()` (`0 unsafe`), clears its length,
/// and prevents dead-store elimination via `liminika_liminal::scrub_bytes_in_place`.
///
/// ```
/// use liminika_llm::confinement::scrub_string_capacity;
///
/// let mut s = String::with_capacity(32);
/// s.push_str("secret-token");
/// scrub_string_capacity(&mut s);
/// assert!(s.is_empty());
/// ```
pub fn scrub_string_capacity(s: &mut String) {
    let mut bytes = core::mem::take(s).into_bytes();
    scrub_vec_capacity(&mut bytes);
}

/// Overwrites every allocated `f32` element of `buf` up to `buf.capacity()` (`0 unsafe`), clears
/// its length, and prevents dead-store elimination via `core::hint::black_box` and a `SeqCst`
/// compiler fence.
///
/// Confined to `adapters/llm` so pure integer `substrate/` crates remain strictly `zero_float`.
pub(crate) fn scrub_f32_vec_capacity(buf: &mut Vec<f32>) {
    let cap = buf.capacity();
    if cap > 0 {
        buf.resize(cap, 0.0);
        liminika_liminal::scrub_slice_in_place(buf.as_mut_slice(), 0.0);
    }
    buf.clear();
}

/// Zero-`unsafe` RAII guard owning a potentially confidential `Vec<f32>` residual/activation
/// vector and scrubbing its full allocation capacity on `Drop` unless transferred via
/// [`Self::into_vec`].
pub(crate) struct ScrubF32VecGuard(Vec<f32>);

impl ScrubF32VecGuard {
    /// Wraps `buf` so every non-depositing or error exit path scrubs its full capacity.
    #[inline]
    pub(crate) const fn new(buf: Vec<f32>) -> Self {
        Self(buf)
    }

    /// Borrows the underlying `f32` slice.
    #[inline]
    pub(crate) fn as_slice(&self) -> &[f32] {
        &self.0
    }

    /// Transfers ownership of the inner `Vec<f32>` without scrubbing (for example into a
    /// drop-scrubbing [`crate::ShortTextEntry`]).
    #[inline]
    pub(crate) fn into_vec(mut self) -> Vec<f32> {
        core::mem::take(&mut self.0)
    }
}

impl core::ops::Deref for ScrubF32VecGuard {
    type Target = [f32];

    #[inline]
    fn deref(&self) -> &[f32] {
        &self.0
    }
}

impl Drop for ScrubF32VecGuard {
    fn drop(&mut self) {
        scrub_f32_vec_capacity(&mut self.0);
    }
}

/// Appends `src` to `buf` with `0` heap reallocations and `0` scrubbing while within existing
/// capacity; when growth is required, allocates a doubling-capacity replacement buffer (`O(N)`
/// amortized, avoiding `O(N^2)` copies) and scrubs the entire prior allocation via
/// [`scrub_vec_capacity`] before freeing it (`0 unsafe`).
pub(crate) fn extend_vec_scrubbing(buf: &mut Vec<u8>, src: &[u8]) {
    if src.is_empty() {
        return;
    }
    let needed = buf.len().saturating_add(src.len());
    if needed <= buf.capacity() {
        buf.extend_from_slice(src);
        return;
    }
    let next_cap = buf.capacity().saturating_mul(2).max(needed).max(16);
    let mut next = Vec::with_capacity(next_cap);
    next.extend_from_slice(buf);
    next.extend_from_slice(src);
    let mut old = core::mem::replace(buf, next);
    scrub_vec_capacity(&mut old);
}

/// Appends `src` to `dst` with `0` heap reallocations and `0` scrubbing while within existing
/// capacity; when growth is required, allocates a doubling-capacity replacement `String` (`O(N)`
/// amortized) and scrubs the entire prior allocation via [`scrub_string_capacity`] before freeing
/// it (`0 unsafe`).
pub(crate) fn push_str_scrubbing(dst: &mut String, src: &str) {
    if src.is_empty() {
        return;
    }
    let needed = dst.len().saturating_add(src.len());
    if needed <= dst.capacity() {
        dst.push_str(src);
        return;
    }
    let next_cap = dst.capacity().saturating_mul(2).max(needed).max(16);
    let mut next = String::with_capacity(next_cap);
    next.push_str(dst);
    next.push_str(src);
    let mut old = core::mem::replace(dst, next);
    scrub_string_capacity(&mut old);
}

/// Classification separating public text from confined (`local_only` / `SECRET` / `NO_EGRESS`) text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TextSensitivity {
    /// Text permitted in public prompt packing, public calibration, and public diagnostics.
    Public,
    /// Text bound to a `local_only`, `SECRET`, or `RESTRICT_NO_EGRESS` boundary.
    Confined,
}

impl TextSensitivity {
    /// Classifies sensitivity fail-closed from `Lv.0` policy tags, restriction mask, and static
    /// `local_only` confinement.
    #[inline]
    #[must_use]
    pub const fn from_policy(policy_tag: PolicyTag, restrict_mask: u8, local_only: bool) -> Self {
        if local_only
            || policy_tag.has_any(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY)
            || restrict_blocks_egress(restrict_mask)
            || (restrict_mask & (RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS)) != 0
        {
            Self::Confined
        } else {
            Self::Public
        }
    }

    /// Returns `true` when this classification is [`Self::Confined`].
    #[inline]
    #[must_use]
    pub const fn is_confined(self) -> bool {
        matches!(self, Self::Confined)
    }

    /// Returns `true` when this classification is [`Self::Public`].
    #[inline]
    #[must_use]
    pub const fn is_public(self) -> bool {
        matches!(self, Self::Public)
    }
}

/// Visibility scope governing pure-adapter text sketching and budget packing.
///
/// Mirrors `liminika_runtime::TelemetryScope` without depending on `liminika-runtime` under
/// `--no-default-features`. When the `runtime` feature is active, `From<TelemetryScope>` bridges
/// the two cleanly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PackScope {
    /// Strictly excludes all confined (`local_only` / `SECRET` / `RESTRICT_NO_EGRESS`) items with
    /// 0-bit non-interference across output payloads, counters, and calibration statistics.
    PublicOnly,
    /// Local-only diagnostic/assembly scope permitting explicitly audited access to confined items
    /// strictly inside local boundaries (never for external egress).
    LocalInclusive,
}

impl PackScope {
    /// Returns `true` when this scope allows only public items.
    #[inline]
    #[must_use]
    pub const fn is_public_only(self) -> bool {
        matches!(self, Self::PublicOnly)
    }
}

/// Explicitly public text permitted to flow into public sketchers, public prompt packers, and logs.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PublicText(String);

impl PublicText {
    /// Wraps explicitly public text.
    #[inline]
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self(text.into())
    }

    /// Borrows the underlying public string slice.
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Consumes the wrapper and returns the inner public [`String`].
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> String {
        self.0
    }

    /// Returns the UTF-8 byte length of this public text.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` when this public text is empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl AsRef<str> for PublicText {
    #[inline]
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for PublicText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PublicText({:?})", self.0)
    }
}

impl fmt::Display for PublicText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Type-level confined text wrapper for `local_only`, `SECRET`, and `RESTRICT_NO_EGRESS` payloads.
///
/// Intentionally omits `Deref<Target = str>`, `AsRef<str>`, and `Into<String>` so confined text
/// cannot accidentally flow into public APIs or implicit string coercions. Both [`core::fmt::Debug`]
/// and [`core::fmt::Display`] always emit the constant literal `"[REDACTED]"` with zero payload
/// length or hash disclosure.
///
/// # Compile-Time Confinement Proofs
///
/// A [`ConfinedText`] cannot be passed where [`PublicText`] is required:
///
/// ```compile_fail,E0308
/// use liminika_llm::confinement::{ConfinedText, PublicText};
///
/// fn send_public(_msg: PublicText) {}
///
/// let secret = ConfinedText::new("confined-token");
/// send_public(secret);
/// ```
///
/// A [`ConfinedText`] cannot implicitly coerce or borrow as `&str` (`Deref`/`AsRef<str>` omitted):
///
/// ```compile_fail,E0308
/// use liminika_llm::confinement::ConfinedText;
///
/// fn log_slice(_s: &str) {}
///
/// let secret = ConfinedText::new("confined-token");
/// log_slice(&secret);
/// ```
///
/// [`ConfinedText`] is strictly Move-only (`Clone` is intentionally omitted so confined payloads
/// cannot be silently duplicated across heap buffers):
///
/// ```compile_fail,E0599
/// use liminika_llm::confinement::ConfinedText;
///
/// let secret = ConfinedText::new("confined-token");
/// let _dup = secret.clone();
/// ```
///
/// Constant-output redaction hides both content and length:
///
/// ```
/// use liminika_llm::confinement::{ConfinedText, REDACTED_LABEL};
///
/// let short = ConfinedText::new("a");
/// let long = ConfinedText::new("very-long-confidential-payload-1234567890");
/// assert_eq!(format!("{short:?}"), REDACTED_LABEL);
/// assert_eq!(format!("{long:?}"), REDACTED_LABEL);
/// assert_eq!(format!("{short}"), REDACTED_LABEL);
/// assert_eq!(format!("{long}"), REDACTED_LABEL);
/// ```
pub struct ConfinedText(String);

impl Drop for ConfinedText {
    fn drop(&mut self) {
        scrub_string_capacity(&mut self.0);
    }
}

impl ConfinedText {
    /// Creates an empty [`ConfinedText`] buffer for direct drop-scrubbed streaming accumulation.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self(String::new())
    }

    /// Wraps confidential or `local_only` text inside the confined boundary type.
    #[inline]
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self(text.into())
    }

    /// Appends `fragment` directly into this confined buffer while scrubbing any superseded heap
    /// allocation on growth (`0 unsafe`, zero bare `String` intermediate on caller side).
    #[inline]
    pub fn push_str_scrubbing(&mut self, fragment: &str) {
        push_str_scrubbing(&mut self.0, fragment);
    }

    /// Returns the UTF-8 byte length of this confined buffer for crate-internal watermark math.
    #[inline]
    pub(crate) fn byte_len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` when this confined buffer is empty.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Scrubs the full allocated capacity and resets this confined buffer to empty.
    #[inline]
    pub(crate) fn clear_scrubbing(&mut self) {
        scrub_string_capacity(&mut self.0);
    }

    /// Moves all bytes from `other` into `self` with scrubbing growth and scrubs `other`.
    pub(crate) fn append_confined_scrubbing(&mut self, other: &mut Self) {
        if !other.0.is_empty() {
            push_str_scrubbing(&mut self.0, &other.0);
            scrub_string_capacity(&mut other.0);
        }
    }

    /// Moves a UTF-8 char-boundary prefix of at most `max_prefix_bytes` from `self` into `dst`,
    /// scrubbing any superseded heap allocation on growth or compaction.
    pub(crate) fn drain_prefix_into(&mut self, dst: &mut Self, max_prefix_bytes: usize) {
        if max_prefix_bytes == 0 || self.0.is_empty() {
            return;
        }
        let mut split = max_prefix_bytes.min(self.0.len());
        while split > 0 && !self.0.is_char_boundary(split) {
            split -= 1;
        }
        if split == 0 {
            return;
        }
        if split == self.0.len() {
            push_str_scrubbing(&mut dst.0, &self.0);
            scrub_string_capacity(&mut self.0);
            return;
        }
        push_str_scrubbing(&mut dst.0, &self.0[..split]);
        let mut remainder = String::with_capacity(self.0.len() - split);
        remainder.push_str(&self.0[split..]);
        let mut old = core::mem::replace(&mut self.0, remainder);
        scrub_string_capacity(&mut old);
    }

    /// Copies the UTF-8 char-boundary tail of `self` (up to `dst.len()` bytes) into `dst`
    /// without returning any raw string slice.
    pub(crate) fn copy_utf8_tail_into(&self, dst: &mut [u8]) -> usize {
        if self.0.is_empty() || dst.is_empty() {
            return 0;
        }
        let mut start = self.0.len().saturating_sub(dst.len());
        while start < self.0.len() && !self.0.is_char_boundary(start) {
            start += 1;
        }
        let tail = &self.0.as_bytes()[start..];
        let copy_len = tail.len().min(dst.len());
        dst[..copy_len].copy_from_slice(&tail[..copy_len]);
        copy_len
    }

    /// Explicitly audited local-only read accessor for confined text.
    ///
    /// Callers must guarantee the returned slice never leaves local boundaries, never enters
    /// public calibration statistics, and never reaches external egress sinks.
    #[inline]
    #[must_use]
    pub fn expose_confined_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for ConfinedText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(REDACTED_LABEL)
    }
}

impl fmt::Display for ConfinedText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(REDACTED_LABEL)
    }
}

/// Tagged text item preserving compile-time separation between [`PublicText`] and [`ConfinedText`].
///
/// Move-only because the [`Self::Confined`] variant holds a Move-only [`ConfinedText`].
pub enum BoundaryTextItem {
    /// Publicly shareable text.
    Public(PublicText),
    /// Confined (`local_only` / `SECRET` / `RESTRICT_NO_EGRESS`) text.
    Confined(ConfinedText),
}

impl BoundaryTextItem {
    /// Constructs a [`Self::Public`] item.
    #[inline]
    #[must_use]
    pub fn public(text: impl Into<String>) -> Self {
        Self::Public(PublicText::new(text))
    }

    /// Constructs a [`Self::Confined`] item.
    #[inline]
    #[must_use]
    pub fn confined(text: impl Into<String>) -> Self {
        Self::Confined(ConfinedText::new(text))
    }

    /// Classifies `text` fail-closed into [`Self::Public`] or [`Self::Confined`] using `Lv.0`
    /// policy metadata.
    #[inline]
    #[must_use]
    pub fn classify(
        text: impl Into<String>,
        policy_tag: PolicyTag,
        restrict_mask: u8,
        local_only: bool,
    ) -> Self {
        match TextSensitivity::from_policy(policy_tag, restrict_mask, local_only) {
            TextSensitivity::Public => Self::public(text),
            TextSensitivity::Confined => Self::confined(text),
        }
    }

    /// Returns the sensitivity classification of this item.
    #[inline]
    #[must_use]
    pub const fn sensitivity(&self) -> TextSensitivity {
        match self {
            Self::Public(_) => TextSensitivity::Public,
            Self::Confined(_) => TextSensitivity::Confined,
        }
    }

    /// Returns `true` when this item is confined.
    #[inline]
    #[must_use]
    pub const fn is_confined(&self) -> bool {
        matches!(self, Self::Confined(_))
    }

    /// Returns `Some(&str)` strictly for [`Self::Public`] items; always returns `None` for
    /// [`Self::Confined`] items.
    #[inline]
    #[must_use]
    pub fn as_public_str(&self) -> Option<&str> {
        match self {
            Self::Public(p) => Some(p.as_str()),
            Self::Confined(_) => None,
        }
    }

    /// Returns `Some(&PublicText)` strictly for [`Self::Public`] items.
    #[inline]
    #[must_use]
    pub fn as_public(&self) -> Option<&PublicText> {
        match self {
            Self::Public(p) => Some(p),
            Self::Confined(_) => None,
        }
    }

    /// Audited local-scope accessor returning the underlying slice for both variants strictly
    /// inside [`PackScope::LocalInclusive`] operations.
    #[inline]
    #[must_use]
    pub fn expose_for_local_scope(&self) -> &str {
        match self {
            Self::Public(p) => p.as_str(),
            // CONFINEMENT: Local-scope forwarding strictly gated for `PackScope::LocalInclusive`.
            Self::Confined(c) => c.expose_confined_str(),
        }
    }
}

impl fmt::Debug for BoundaryTextItem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Public(p) => write!(f, "Public({p:?})"),
            Self::Confined(_) => write!(f, "Confined({REDACTED_LABEL:?})"),
        }
    }
}

impl fmt::Display for BoundaryTextItem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Public(p) => f.write_str(p.as_str()),
            Self::Confined(_) => f.write_str(REDACTED_LABEL),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CANARY: &str = "LMNK_CANARY_SECRET_7F4C9A";

    #[test]
    fn confined_text_debug_and_display_are_constant_length_and_redacted() {
        let short = ConfinedText::new("x");
        let canary = ConfinedText::new(format!("master key = {CANARY} padding padding padding"));
        assert_eq!(format!("{short:?}"), REDACTED_LABEL);
        assert_eq!(format!("{canary:?}"), REDACTED_LABEL);
        assert_eq!(format!("{short}"), REDACTED_LABEL);
        assert_eq!(format!("{canary}"), REDACTED_LABEL);
        assert_eq!(format!("{short:?}").len(), format!("{canary:?}").len());
        assert!(!format!("{canary:?}").contains(CANARY));
        assert!(canary.expose_confined_str().contains(CANARY));
    }

    #[test]
    fn boundary_text_item_policy_classification_and_positive_control() {
        let pub_item = BoundaryTextItem::classify(
            format!("positive control {CANARY}"),
            PolicyTag::NONE,
            0,
            false,
        );
        assert!(!pub_item.is_confined());
        assert!(pub_item.sensitivity().is_public());
        // Positive control: explicitly public item surfaces the canary so leak detectors prove live.
        assert!(pub_item.as_public_str().is_some_and(|s| s.contains(CANARY)));
        assert!(format!("{pub_item:?}").contains(CANARY));
        assert!(format!("{pub_item}").contains(CANARY));

        let confined_cases = [
            BoundaryTextItem::classify(CANARY, PolicyTag::new(POLICY_TAG_SECRET), 0, false),
            BoundaryTextItem::classify(CANARY, PolicyTag::new(POLICY_TAG_LOCAL_ONLY), 0, false),
            BoundaryTextItem::classify(CANARY, PolicyTag::NONE, RESTRICT_LOCAL_ONLY, false),
            BoundaryTextItem::classify(CANARY, PolicyTag::NONE, RESTRICT_NO_EGRESS, false),
            BoundaryTextItem::classify(CANARY, PolicyTag::NONE, 0, true),
        ];
        for item in &confined_cases {
            assert!(item.is_confined());
            assert!(item.sensitivity().is_confined());
            assert!(item.as_public_str().is_none());
            assert!(item.as_public().is_none());
            assert!(!format!("{item:?}").contains(CANARY));
            assert!(!format!("{item}").contains(CANARY));
            assert_eq!(format!("{item}"), REDACTED_LABEL);
            assert!(item.expose_for_local_scope().contains(CANARY));
        }
    }

    #[test]
    fn public_text_roundtrip_and_pack_scope() {
        let pt = PublicText::new("alpha");
        assert_eq!(pt.as_str(), "alpha");
        assert_eq!(pt.as_ref(), "alpha");
        assert_eq!(pt.len(), 5);
        assert!(!pt.is_empty());
        assert_eq!(format!("{pt}"), "alpha");
        assert_eq!(pt.into_inner(), "alpha");
        assert!(PackScope::PublicOnly.is_public_only());
        assert!(!PackScope::LocalInclusive.is_public_only());
    }

    #[test]
    fn scrubbing_append_helpers_preserve_fast_path_and_doubling_growth() {
        let mut buf = Vec::with_capacity(16);
        let ptr0 = buf.as_ptr();
        extend_vec_scrubbing(&mut buf, b"hello");
        assert_eq!(
            buf.as_ptr(),
            ptr0,
            "within-capacity append must not reallocate"
        );
        assert_eq!(buf.as_slice(), b"hello");

        extend_vec_scrubbing(&mut buf, b"-0123456789ABCDEF");
        assert!(buf.capacity() >= 32, "growth must double prior capacity");
        assert_eq!(buf.as_slice(), b"hello-0123456789ABCDEF");
        let cap_after_grow = buf.capacity();
        let ptr1 = buf.as_ptr();
        extend_vec_scrubbing(&mut buf, b"!");
        assert_eq!(buf.as_ptr(), ptr1);
        assert_eq!(buf.capacity(), cap_after_grow);
        scrub_vec_capacity(&mut buf);

        let mut s = String::with_capacity(16);
        let sp0 = s.as_ptr();
        push_str_scrubbing(&mut s, "secret");
        assert_eq!(
            s.as_ptr(),
            sp0,
            "within-capacity push_str must not reallocate"
        );
        push_str_scrubbing(&mut s, "-0123456789ABCDEF");
        assert!(
            s.capacity() >= 32,
            "String growth must double prior capacity"
        );
        assert_eq!(s.as_str(), "secret-0123456789ABCDEF");
        scrub_string_capacity(&mut s);

        let mut fbuf = Vec::with_capacity(16);
        fbuf.extend_from_slice(&[1.25_f32, -2.5, 3.75, 4.5]);
        scrub_f32_vec_capacity(&mut fbuf);
        assert!(fbuf.is_empty());

        let guard = ScrubF32VecGuard::new(vec![0.5_f32, -0.25, 0.75]);
        assert_eq!(guard.len(), 3);
        let moved = guard.into_vec();
        assert_eq!(moved, vec![0.5_f32, -0.25, 0.75]);
        drop(ScrubF32VecGuard::new(moved));
    }
}
