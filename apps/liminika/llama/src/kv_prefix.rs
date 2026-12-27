// name: apps/liminika/llama/src/kv_prefix.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure integer Public-only 1-slot `StablePrefix` KV-cache sharing state machine (`0` float,
//! `0 unsafe`, `0 std::net`, `0` external deps).
//!
//! Tracks strictly public `StablePrefix` boundary digests against a single shared server KV slot:
//! - Cold state primes `id_slot` and `cache_prompt: true` (plus `n_keep` on native `/completion`;
//!   `n_keep` stays `None` on `/v1/chat/completions`).
//! - Matching `(dialect, stable_prefix_digest, shared_slot_id)` (plus `n_keep` on native
//!   `/completion`) reuses the slot (`kv_prefix_reused = true`).
//! - Mismatched digest, dialect, or slot safely resets slot reuse (`cache_prompt: false`,
//!   `n_keep: None`) and clears tracked state.
//! - Any confined turn calls [`crate::LlamaSidecarClient::invalidate_public_prefix_cache`]
//!   internally before I/O so `Confined -> Public` prefix reuse is structurally impossible even
//!   after `/slots/{id}?action=erase`.

use liminika_llm::wire::PublicCompletionRequest;
use liminika_llm::wire_error::WireDialect;

use crate::error::LlamaClientError;

/// Public-only 1-slot `StablePrefix` KV-cache sharing hint attached to a `/completion` or
/// `/v1/chat/completions` public request (`Copy`, `0` secret material).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PublicStablePrefixHint {
    /// Non-zero 64-bit digest identifying the invariant public `StablePrefix` boundary.
    pub stable_prefix_digest: u64,
    /// Non-negative `n_keep` token budget preserving `StablePrefix` in KV cache on native
    /// `/completion` (ignored and omitted on `/v1/chat/completions`).
    pub n_keep: u32,
    /// Dedicated shared public server KV slot identifier (typically `0`).
    pub shared_slot_id: u32,
}

impl PublicStablePrefixHint {
    /// Validates and constructs a [`PublicStablePrefixHint`].
    ///
    /// # Errors
    /// Returns [`LlamaClientError::InvalidRequest`] when `stable_prefix_digest == 0`.
    #[inline]
    pub const fn new(
        stable_prefix_digest: u64,
        n_keep: u32,
        shared_slot_id: u32,
    ) -> Result<Self, LlamaClientError> {
        if stable_prefix_digest == 0 {
            return Err(LlamaClientError::InvalidRequest);
        }
        Ok(Self {
            stable_prefix_digest,
            n_keep,
            shared_slot_id,
        })
    }
}

/// Prepared public completion request annotated with KV-prefix sharing decisions.
pub(crate) struct PreparedPublicPrefixRequest {
    pub(crate) request: PublicCompletionRequest,
    pub(crate) force_no_cache: bool,
    pub(crate) kv_prefix_reused: bool,
    pub(crate) commit_on_success: Option<PublicStablePrefixHint>,
}

/// Client-side state machine governing Public-only 1-slot `StablePrefix` KV sharing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct PublicKvPrefixState {
    active_dialect: Option<WireDialect>,
    active_slot_id: Option<u32>,
    active_digest: Option<u64>,
    active_n_keep: u32,
}

impl PublicKvPrefixState {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            active_dialect: None,
            active_slot_id: None,
            active_digest: None,
            active_n_keep: 0,
        }
    }

    #[inline]
    pub(crate) const fn active_digest(&self) -> Option<u64> {
        self.active_digest
    }

    #[inline]
    pub(crate) const fn active_slot_id(&self) -> Option<u32> {
        self.active_slot_id
    }

    /// Immediately clears all public prefix tracking state (mandatory on every confined turn,
    /// mismatch reset, or server slot mismatch).
    #[inline]
    pub(crate) fn invalidate(&mut self) {
        self.active_dialect = None;
        self.active_slot_id = None;
        self.active_digest = None;
        self.active_n_keep = 0;
    }

    /// Derives the outgoing request parameters (`id_slot`, `cache_prompt`, `n_keep`) for a public
    /// turn given `hint` and the client's `kv_tainted` latch.
    pub(crate) fn prepare_public_request(
        &mut self,
        base: &PublicCompletionRequest,
        hint: Option<PublicStablePrefixHint>,
        kv_tainted: bool,
    ) -> Result<PreparedPublicPrefixRequest, LlamaClientError> {
        let Some(h) = hint else {
            // Unhinted public turns (e.g. Stage 1 Passthrough or raw turns) may overwrite server
            // KV cache outside prefix tracking; invalidate fail-closed.
            self.invalidate();
            return Ok(PreparedPublicPrefixRequest {
                request: base.clone(),
                force_no_cache: kv_tainted,
                kv_prefix_reused: false,
                commit_on_success: None,
            });
        };
        if h.stable_prefix_digest == 0 {
            return Err(LlamaClientError::InvalidRequest);
        }
        if base.dialect == WireDialect::OpenAiChatCompletions
            && (base.n_keep.is_some() || base.guided_prefill.is_some())
        {
            return Err(LlamaClientError::InvalidRequest);
        }

        let is_native = base.dialect == WireDialect::NativeCompletion;
        let effective_n_keep = if is_native { Some(h.n_keep) } else { None };
        let normalized_hint = PublicStablePrefixHint {
            n_keep: if is_native { h.n_keep } else { 0 },
            ..h
        };

        let mut req = base.clone();
        if kv_tainted || !base.cache_prompt {
            self.invalidate();
            req.n_keep = None;
            return Ok(PreparedPublicPrefixRequest {
                request: req,
                force_no_cache: true,
                kv_prefix_reused: false,
                commit_on_success: None,
            });
        }

        match (self.active_dialect, self.active_digest, self.active_slot_id) {
            (Some(prev_dial), Some(prev_d), Some(prev_s))
                if prev_dial == base.dialect
                    && prev_d == normalized_hint.stable_prefix_digest
                    && prev_s == normalized_hint.shared_slot_id
                    && self.active_n_keep == normalized_hint.n_keep =>
            {
                req.slot_id = Some(normalized_hint.shared_slot_id);
                req.cache_prompt = true;
                req.n_keep = effective_n_keep;
                Ok(PreparedPublicPrefixRequest {
                    request: req,
                    force_no_cache: false,
                    kv_prefix_reused: true,
                    commit_on_success: Some(normalized_hint),
                })
            }
            (_, Some(_), _) => {
                // Mismatched dialect, digest, n_keep, or shared slot: reset slot reuse fail-closed.
                self.invalidate();
                req.slot_id = Some(normalized_hint.shared_slot_id);
                req.cache_prompt = false;
                req.n_keep = None;
                Ok(PreparedPublicPrefixRequest {
                    request: req,
                    force_no_cache: true,
                    kv_prefix_reused: false,
                    commit_on_success: None,
                })
            }
            (_, None, _) => {
                // Cold slot: prime `id_slot` and `cache_prompt: true` (plus `n_keep` on native).
                req.slot_id = Some(normalized_hint.shared_slot_id);
                req.cache_prompt = true;
                req.n_keep = effective_n_keep;
                Ok(PreparedPublicPrefixRequest {
                    request: req,
                    force_no_cache: false,
                    kv_prefix_reused: false,
                    commit_on_success: Some(normalized_hint),
                })
            }
        }
    }

    /// Commits or invalidates tracked prefix state after a public turn completes.
    pub(crate) fn commit_public_turn(
        &mut self,
        dialect: WireDialect,
        committed: Option<PublicStablePrefixHint>,
        observed_slot: Option<u32>,
        slot_consistent: bool,
        kv_tainted: bool,
    ) {
        if kv_tainted || !slot_consistent {
            self.invalidate();
            return;
        }
        if let Some(h) = committed {
            // Fail closed whenever the server omits `id_slot`, returns only `-1`, or reports a
            // different slot than requested.
            if observed_slot != Some(h.shared_slot_id) {
                self.invalidate();
                return;
            }
            self.active_dialect = Some(dialect);
            self.active_slot_id = Some(h.shared_slot_id);
            self.active_digest = Some(h.stable_prefix_digest);
            self.active_n_keep = h.n_keep;
        }
    }
}

#[cfg(test)]
mod tests {
    use liminika_llm::confinement::PublicText;
    use liminika_llm::wire_error::LoopbackTarget;

    use super::*;

    fn base_native_req() -> PublicCompletionRequest {
        let target = LoopbackTarget::ipv4_loopback(8080).expect("target");
        PublicCompletionRequest::new(
            target,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            PublicText::new("prompt"),
        )
    }

    #[test]
    fn prefix_state_machine_primes_reuses_resets_and_invalidates_fail_closed() {
        assert_eq!(
            PublicStablePrefixHint::new(0, 16, 0),
            Err(LlamaClientError::InvalidRequest)
        );
        let hint_a = PublicStablePrefixHint::new(0xAAAA_1111, 48, 0).expect("hint a");
        let hint_b = PublicStablePrefixHint::new(0xBBBB_2222, 64, 0).expect("hint b");
        let base = base_native_req();
        let mut st = PublicKvPrefixState::new();

        // 1. Cold prime -> cache_prompt:true, n_keep:48, kv_prefix_reused:false.
        let p1 = st
            .prepare_public_request(&base, Some(hint_a), false)
            .expect("prime");
        assert!(!p1.force_no_cache);
        assert!(!p1.kv_prefix_reused);
        assert_eq!(p1.request.slot_id, Some(0));
        assert_eq!(p1.request.n_keep, Some(48));
        st.commit_public_turn(
            WireDialect::NativeCompletion,
            p1.commit_on_success,
            Some(0),
            true,
            false,
        );
        assert_eq!(st.active_digest(), Some(0xAAAA_1111));
        assert_eq!(st.active_slot_id(), Some(0));
        assert_eq!(st.active_n_keep, 48);

        // 2. Same digest -> HIT (kv_prefix_reused:true).
        let p2 = st
            .prepare_public_request(&base, Some(hint_a), false)
            .expect("hit");
        assert!(!p2.force_no_cache);
        assert!(p2.kv_prefix_reused);
        assert_eq!(p2.request.n_keep, Some(48));
        st.commit_public_turn(
            WireDialect::NativeCompletion,
            p2.commit_on_success,
            Some(0),
            true,
            false,
        );

        // 3. Mismatched digest -> safe reset (cache_prompt:false, n_keep:None, state cleared).
        let p3 = st
            .prepare_public_request(&base, Some(hint_b), false)
            .expect("mismatch");
        assert!(p3.force_no_cache);
        assert!(!p3.kv_prefix_reused);
        assert!(!p3.request.cache_prompt);
        assert_eq!(p3.request.n_keep, None);
        assert_eq!(st.active_digest(), None);

        // 4. Confined taint forces cache off and clears state.
        let p4 = st
            .prepare_public_request(&base, Some(hint_b), true)
            .expect("tainted");
        assert!(p4.force_no_cache);
        assert!(!p4.kv_prefix_reused);
        assert_eq!(p4.request.n_keep, None);

        // 5. Server slot drift or omitted/unassigned `id_slot` invalidates state fail-closed.
        let p5 = st
            .prepare_public_request(&base, Some(hint_b), false)
            .expect("prime b");
        st.commit_public_turn(
            WireDialect::NativeCompletion,
            p5.commit_on_success,
            Some(3),
            true,
            false,
        );
        assert_eq!(st.active_digest(), None);

        let p5b = st
            .prepare_public_request(&base, Some(hint_b), false)
            .expect("prime b none slot");
        st.commit_public_turn(
            WireDialect::NativeCompletion,
            p5b.commit_on_success,
            None,
            true,
            false,
        );
        assert_eq!(st.active_digest(), None);

        // 5c. Matching digest with altered `n_keep` or unhinted turn (`None`) resets fail-closed.
        let p5c = st
            .prepare_public_request(&base, Some(hint_b), false)
            .expect("prime b ok");
        st.commit_public_turn(
            WireDialect::NativeCompletion,
            p5c.commit_on_success,
            Some(0),
            true,
            false,
        );
        assert_eq!(st.active_digest(), Some(0xBBBB_2222));
        let hint_b_alt_nkeep = PublicStablePrefixHint::new(0xBBBB_2222, 96, 0).expect("alt nkeep");
        let p5d = st
            .prepare_public_request(&base, Some(hint_b_alt_nkeep), false)
            .expect("nkeep mismatch resets");
        assert!(p5d.force_no_cache);
        assert!(!p5d.kv_prefix_reused);
        assert_eq!(st.active_digest(), None);

        let p5e = st
            .prepare_public_request(&base, Some(hint_b), false)
            .expect("reprime b");
        st.commit_public_turn(
            WireDialect::NativeCompletion,
            p5e.commit_on_success,
            Some(0),
            true,
            false,
        );
        let p5f = st
            .prepare_public_request(&base, None, false)
            .expect("none hint invalidates");
        assert!(!p5f.kv_prefix_reused);
        assert_eq!(st.active_digest(), None);

        // 6. OpenAI `/v1/chat/completions` dialect supports `cache_prompt` + `id_slot` with
        //    `n_keep == None`, hits on repeat when server echoes `id_slot`, resets on dialect
        //    switch, and rejects explicit `n_keep` fail-closed.
        let oai = PublicCompletionRequest::new(
            LoopbackTarget::ipv4_loopback(8080).expect("target"),
            WireDialect::OpenAiChatCompletions,
            PublicText::new("local"),
            PublicText::new("prompt"),
        );
        let p6a = st
            .prepare_public_request(&oai, Some(hint_a), false)
            .expect("oai prime");
        assert!(!p6a.force_no_cache);
        assert!(!p6a.kv_prefix_reused);
        assert!(p6a.request.cache_prompt);
        assert_eq!(p6a.request.slot_id, Some(0));
        assert_eq!(p6a.request.n_keep, None);
        st.commit_public_turn(
            WireDialect::OpenAiChatCompletions,
            p6a.commit_on_success,
            Some(0),
            true,
            false,
        );
        assert_eq!(st.active_digest(), Some(0xAAAA_1111));

        let p6b = st
            .prepare_public_request(&oai, Some(hint_a), false)
            .expect("oai reuse");
        assert!(p6b.kv_prefix_reused);
        assert_eq!(p6b.request.n_keep, None);
        assert_eq!(p6b.request.slot_id, Some(0));

        // Switching from OpenAI back to Native with the same digest must reset fail-closed
        // because chat-template wrapping alters the server KV prefix bytes.
        let p6c = st
            .prepare_public_request(&base, Some(hint_a), false)
            .expect("dialect switch resets");
        assert!(p6c.force_no_cache);
        assert!(!p6c.kv_prefix_reused);
        assert_eq!(st.active_digest(), None);

        // Server omitting `id_slot` on OpenAI SSE fails closed without falsely latching reuse.
        let p6d = st
            .prepare_public_request(&oai, Some(hint_a), false)
            .expect("oai re-prime");
        st.commit_public_turn(
            WireDialect::OpenAiChatCompletions,
            p6d.commit_on_success,
            None,
            true,
            false,
        );
        assert_eq!(st.active_digest(), None);

        // Explicit `n_keep` on OpenAI request is rejected fail-closed.
        let mut oai_bad = oai;
        oai_bad.n_keep = Some(16);
        assert_eq!(
            st.prepare_public_request(&oai_bad, Some(hint_a), false)
                .err(),
            Some(LlamaClientError::InvalidRequest)
        );
    }
}
