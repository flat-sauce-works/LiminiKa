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
//!   `n_keep: None`), latches dirty fail-closed if the turn fails, and tracks the new digest only
//!   after clean completion.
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

/// `Copy` post-turn commit plan carried from [`PublicKvPrefixState::prepare_public_request`] to
/// [`PublicKvPrefixState::commit_public_turn`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PublicPrefixCommitPlan {
    pub(crate) hint: Option<PublicStablePrefixHint>,
    pub(crate) planned_reuse: bool,
}

/// Prepared public completion request annotated with KV-prefix sharing decisions.
pub(crate) struct PreparedPublicPrefixRequest {
    pub(crate) request: PublicCompletionRequest,
    pub(crate) force_no_cache: bool,
    pub(crate) commit_plan: PublicPrefixCommitPlan,
}

/// Fail-closed server-side dirty-slot latch tracking whether server KV slots may hold stale
/// unverified prefixes after an error, mid-stream abort, unhinted turn, confined turn, or
/// client-only session reset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum DirtySlotLatch {
    /// No server slot is known to contain an unverified prefix.
    #[default]
    Clean,
    /// Specific slot `s` may retain stale pre-failure KV tokens until overwritten with
    /// `cache_prompt: false` or physically erased via `POST /slots/{s}?action=erase` (`2xx`).
    DirtySlot(u32),
    /// Any server slot may retain stale KV tokens, except `erased_slot` if that specific slot
    /// has just been confirmed erased (`2xx`).
    DirtyAny { erased_slot: Option<u32> },
}

impl DirtySlotLatch {
    #[inline]
    const fn is_slot_dirty(self, slot_id: u32) -> bool {
        match self {
            Self::Clean => false,
            Self::DirtySlot(s) => s == slot_id,
            Self::DirtyAny { erased_slot } => !matches!(erased_slot, Some(e) if e == slot_id),
        }
    }

    #[inline]
    fn latch_slot(&mut self, slot: Option<u32>) {
        *self = match (*self, slot) {
            (Self::Clean, Some(s)) => Self::DirtySlot(s),
            (Self::DirtySlot(prev), Some(s)) if prev == s => Self::DirtySlot(s),
            _ => Self::DirtyAny { erased_slot: None },
        };
    }

    #[inline]
    fn mark_erased(&mut self, slot_id: u32) {
        *self = match *self {
            Self::Clean => Self::Clean,
            Self::DirtySlot(s) if s == slot_id => Self::Clean,
            Self::DirtySlot(other) => Self::DirtySlot(other),
            Self::DirtyAny { .. } => Self::DirtyAny {
                erased_slot: Some(slot_id),
            },
        };
    }
}

/// Client-side state machine governing Public-only 1-slot `StablePrefix` KV sharing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct PublicKvPrefixState {
    active_dialect: Option<WireDialect>,
    active_slot_id: Option<u32>,
    active_digest: Option<u64>,
    active_n_keep: u32,
    dirty: DirtySlotLatch,
}

impl PublicKvPrefixState {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            active_dialect: None,
            active_slot_id: None,
            active_digest: None,
            active_n_keep: 0,
            dirty: DirtySlotLatch::Clean,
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

    #[cfg(test)]
    #[inline]
    pub(crate) const fn is_slot_dirty(&self, slot_id: u32) -> bool {
        self.dirty.is_slot_dirty(slot_id)
    }

    /// Immediately clears all public prefix tracking state and latches all server slots dirty
    /// fail-closed (mandatory on every confined turn, unhinted turn, or generic invalidation).
    #[inline]
    pub(crate) fn invalidate(&mut self) {
        self.active_dialect = None;
        self.active_slot_id = None;
        self.active_digest = None;
        self.active_n_keep = 0;
        self.dirty = DirtySlotLatch::DirtyAny { erased_slot: None };
    }

    /// Clears tracked public prefix state and latches `slot` (and any distinct previously active
    /// slot) dirty fail-closed so the next public turn targeting either slot forces
    /// `cache_prompt: false`.
    #[inline]
    pub(crate) fn invalidate_for_slot(&mut self, slot: Option<u32>) {
        let prev = self.active_slot_id;
        self.active_dialect = None;
        self.active_slot_id = None;
        self.active_digest = None;
        self.active_n_keep = 0;
        match (prev, slot) {
            (Some(p), Some(s)) if p == s => self.dirty.latch_slot(Some(s)),
            (None, Some(s)) => self.dirty.latch_slot(Some(s)),
            _ => self.dirty.latch_slot(None),
        }
    }

    /// Clears client-side tracked digest across a RAM-only session reset while preserving any
    /// dirty-slot latch when the server has already been touched without a physical slot erase.
    #[inline]
    pub(crate) fn reset_for_session_boundary(&mut self) {
        let prev_slot = self.active_slot_id;
        let had_active = self.active_digest.is_some() || prev_slot.is_some();
        self.active_dialect = None;
        self.active_slot_id = None;
        self.active_digest = None;
        self.active_n_keep = 0;
        if had_active {
            self.dirty.latch_slot(prev_slot);
        }
    }

    /// Records that `POST /slots/{slot_id}?action=erase` succeeded with HTTP `2xx`, clearing
    /// dirty state strictly for `slot_id`.
    #[inline]
    pub(crate) fn mark_slot_erased(&mut self, slot_id: u32) {
        if self.active_slot_id == Some(slot_id) {
            self.active_dialect = None;
            self.active_slot_id = None;
            self.active_digest = None;
            self.active_n_keep = 0;
        }
        self.dirty.mark_erased(slot_id);
    }

    /// Derives the outgoing request parameters (`id_slot`, `cache_prompt`, `n_keep`) for a public
    /// turn given `hint` and the client's `kv_tainted` latch.
    pub(crate) fn prepare_public_request(
        &mut self,
        base: &PublicCompletionRequest,
        hint: Option<PublicStablePrefixHint>,
        kv_tainted: bool,
    ) -> Result<PreparedPublicPrefixRequest, LlamaClientError> {
        match base.dialect {
            WireDialect::NativeCompletion => {}
            WireDialect::OpenAiChatCompletions => {
                if base.n_keep.is_some() || base.guided_prefill.is_some() {
                    return Err(LlamaClientError::InvalidRequest);
                }
            }
            WireDialect::OpenAiChatCompletionsStandard => {
                if base.n_keep.is_some()
                    || base.guided_prefill.is_some()
                    || base.grammar.is_some()
                    || base.slot_id.is_some()
                    || hint.is_some()
                {
                    return Err(LlamaClientError::InvalidRequest);
                }
                if kv_tainted {
                    return Err(LlamaClientError::ConfinedDialectUnsupported);
                }
                self.invalidate();
                return Ok(PreparedPublicPrefixRequest {
                    request: base.clone(),
                    force_no_cache: false,
                    commit_plan: PublicPrefixCommitPlan {
                        hint: None,
                        planned_reuse: false,
                    },
                });
            }
        }
        let Some(h) = hint else {
            // Unhinted public turns (e.g. Stage 1 Passthrough or raw turns) may overwrite server
            // KV cache outside prefix tracking; force `cache_prompt: false` if an explicitly
            // pinned `slot_id` is currently latched dirty, then invalidate fail-closed.
            let pinned_slot_dirty = base.slot_id.is_some_and(|s| self.dirty.is_slot_dirty(s));
            self.invalidate();
            return Ok(PreparedPublicPrefixRequest {
                request: base.clone(),
                force_no_cache: kv_tainted || pinned_slot_dirty,
                commit_plan: PublicPrefixCommitPlan {
                    hint: None,
                    planned_reuse: false,
                },
            });
        };
        if h.stable_prefix_digest == 0 {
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
                commit_plan: PublicPrefixCommitPlan {
                    hint: None,
                    planned_reuse: false,
                },
            });
        }

        if self.dirty.is_slot_dirty(normalized_hint.shared_slot_id) {
            // Post-failure / post-invalidation dirty slot: force `cache_prompt: false` so server
            // cannot reuse stale pre-failure KV tokens on T+1, and track `normalized_hint` on
            // clean completion so T+2 matches B or forces a fresh reset on C != B.
            self.invalidate_for_slot(Some(normalized_hint.shared_slot_id));
            req.slot_id = Some(normalized_hint.shared_slot_id);
            req.cache_prompt = false;
            req.n_keep = None;
            return Ok(PreparedPublicPrefixRequest {
                request: req,
                force_no_cache: true,
                commit_plan: PublicPrefixCommitPlan {
                    hint: Some(normalized_hint),
                    planned_reuse: false,
                },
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
                    commit_plan: PublicPrefixCommitPlan {
                        hint: Some(normalized_hint),
                        planned_reuse: true,
                    },
                })
            }
            (_, Some(_), _) => {
                // Mismatched dialect, digest, n_keep, or shared slot: reset slot reuse fail-closed
                // on this turn (`cache_prompt: false`), and commit `normalized_hint` only if this
                // turn succeeds cleanly so T+2 never treats a populated slot as cold.
                self.invalidate_for_slot(Some(normalized_hint.shared_slot_id));
                req.slot_id = Some(normalized_hint.shared_slot_id);
                req.cache_prompt = false;
                req.n_keep = None;
                Ok(PreparedPublicPrefixRequest {
                    request: req,
                    force_no_cache: true,
                    commit_plan: PublicPrefixCommitPlan {
                        hint: Some(normalized_hint),
                        planned_reuse: false,
                    },
                })
            }
            (_, None, _) => {
                // Clean cold slot: prime `id_slot` and `cache_prompt: true` (plus `n_keep` on native).
                req.slot_id = Some(normalized_hint.shared_slot_id);
                req.cache_prompt = true;
                req.n_keep = effective_n_keep;
                Ok(PreparedPublicPrefixRequest {
                    request: req,
                    force_no_cache: false,
                    commit_plan: PublicPrefixCommitPlan {
                        hint: Some(normalized_hint),
                        planned_reuse: false,
                    },
                })
            }
        }
    }

    /// Commits or invalidates tracked prefix state after a public turn completes and returns
    /// whether KV prefix reuse was confirmed on this turn without false positives:
    /// - Always invalidates and returns `false` when `kv_tainted || !slot_consistent` (covering
    ///   confined taint, unresolved `id_slot: -1`, invalid negative slots, or mid-stream drift).
    /// - For [`WireDialect::NativeCompletion`], strictly requires `observed_slot == Some(expected)`
    ///   and confirms reuse unless the server explicitly reported `server_tokens_cached == Some(0)`.
    /// - For [`WireDialect::OpenAiChatCompletions`], invalidates fail-closed on explicit slot
    ///   mismatch (`Some(other)`), retains client prefix tracking when SSE omits `id_slot`
    ///   (`None` with `slot_consistent == true`) so cross-prefix switches fire `cache_prompt: false`,
    ///   and gates `kv_prefix_reused` on positive server cache evidence (`server_tokens_cached > 0`)
    ///   when `id_slot` was omitted.
    pub(crate) fn commit_public_turn(
        &mut self,
        dialect: WireDialect,
        plan: PublicPrefixCommitPlan,
        observed_slot: Option<u32>,
        slot_consistent: bool,
        server_tokens_cached: Option<u32>,
        kv_tainted: bool,
    ) -> bool {
        if kv_tainted || !slot_consistent {
            self.invalidate();
            return false;
        }
        let Some(h) = plan.hint else {
            return false;
        };
        let slot_confirmed = match dialect {
            WireDialect::NativeCompletion => {
                if observed_slot != Some(h.shared_slot_id) {
                    self.invalidate();
                    return false;
                }
                true
            }
            WireDialect::OpenAiChatCompletions => match observed_slot {
                Some(s) if s == h.shared_slot_id => true,
                Some(_) => {
                    self.invalidate();
                    return false;
                }
                None => false,
            },
            WireDialect::OpenAiChatCompletionsStandard => {
                self.invalidate();
                return false;
            }
        };
        self.active_dialect = Some(dialect);
        self.active_slot_id = Some(h.shared_slot_id);
        self.active_digest = Some(h.stable_prefix_digest);
        self.active_n_keep = h.n_keep;
        self.dirty.mark_erased(h.shared_slot_id);
        if !plan.planned_reuse {
            return false;
        }
        if slot_confirmed {
            server_tokens_cached != Some(0)
        } else {
            matches!(server_tokens_cached, Some(n) if n > 0)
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

        // 1. Cold prime -> cache_prompt:true, n_keep:48, planned_reuse:false.
        let p1 = st
            .prepare_public_request(&base, Some(hint_a), false)
            .expect("prime");
        assert!(!p1.force_no_cache);
        assert!(!p1.commit_plan.planned_reuse);
        assert_eq!(p1.request.slot_id, Some(0));
        assert_eq!(p1.request.n_keep, Some(48));
        assert!(!st.commit_public_turn(
            WireDialect::NativeCompletion,
            p1.commit_plan,
            Some(0),
            true,
            Some(0),
            false,
        ));
        assert_eq!(st.active_digest(), Some(0xAAAA_1111));
        assert_eq!(st.active_slot_id(), Some(0));
        assert_eq!(st.active_n_keep, 48);

        // 2. Same digest -> HIT (confirmed when server echoes slot and does not report cache_n=0).
        let p2 = st
            .prepare_public_request(&base, Some(hint_a), false)
            .expect("hit");
        assert!(!p2.force_no_cache);
        assert!(p2.commit_plan.planned_reuse);
        assert_eq!(p2.request.n_keep, Some(48));
        assert!(st.commit_public_turn(
            WireDialect::NativeCompletion,
            p2.commit_plan,
            Some(0),
            true,
            Some(48),
            false,
        ));
        // Explicit server `tokens_cached == Some(0)` suppresses false-positive reuse reporting.
        let p2_zero = st
            .prepare_public_request(&base, Some(hint_a), false)
            .expect("hit zero cache");
        assert!(p2_zero.commit_plan.planned_reuse);
        assert!(!st.commit_public_turn(
            WireDialect::NativeCompletion,
            p2_zero.commit_plan,
            Some(0),
            true,
            Some(0),
            false,
        ));

        // 3. Mismatched digest -> safe reset (cache_prompt:false, n_keep:None, state cleared).
        let p3 = st
            .prepare_public_request(&base, Some(hint_b), false)
            .expect("mismatch");
        assert!(p3.force_no_cache);
        assert!(!p3.commit_plan.planned_reuse);
        assert!(!p3.request.cache_prompt);
        assert_eq!(p3.request.n_keep, None);
        assert_eq!(st.active_digest(), None);

        // 4. Confined taint forces cache off and clears state.
        let p4 = st
            .prepare_public_request(&base, Some(hint_b), true)
            .expect("tainted");
        assert!(p4.force_no_cache);
        assert!(!p4.commit_plan.planned_reuse);
        assert_eq!(p4.request.n_keep, None);

        // 5. Server slot drift or omitted/unassigned `id_slot` on Native fails closed.
        let p5 = st
            .prepare_public_request(&base, Some(hint_b), false)
            .expect("prime b");
        assert!(!st.commit_public_turn(
            WireDialect::NativeCompletion,
            p5.commit_plan,
            Some(3),
            true,
            Some(16),
            false,
        ));
        assert_eq!(st.active_digest(), None);

        let p5b = st
            .prepare_public_request(&base, Some(hint_b), false)
            .expect("prime b none slot");
        assert!(!st.commit_public_turn(
            WireDialect::NativeCompletion,
            p5b.commit_plan,
            None,
            true,
            Some(16),
            false,
        ));
        assert_eq!(st.active_digest(), None);

        // 5c. Matching digest with altered `n_keep` or unhinted turn (`None`) resets fail-closed.
        let p5c = st
            .prepare_public_request(&base, Some(hint_b), false)
            .expect("prime b ok");
        assert!(!st.commit_public_turn(
            WireDialect::NativeCompletion,
            p5c.commit_plan,
            Some(0),
            true,
            None,
            false,
        ));
        assert_eq!(st.active_digest(), Some(0xBBBB_2222));
        let hint_b_alt_nkeep = PublicStablePrefixHint::new(0xBBBB_2222, 96, 0).expect("alt nkeep");
        let p5d = st
            .prepare_public_request(&base, Some(hint_b_alt_nkeep), false)
            .expect("nkeep mismatch resets");
        assert!(p5d.force_no_cache);
        assert!(!p5d.commit_plan.planned_reuse);
        assert_eq!(st.active_digest(), None);

        let p5e = st
            .prepare_public_request(&base, Some(hint_b), false)
            .expect("reprime b");
        assert!(!st.commit_public_turn(
            WireDialect::NativeCompletion,
            p5e.commit_plan,
            Some(0),
            true,
            None,
            false,
        ));
        let p5f = st
            .prepare_public_request(&base, None, false)
            .expect("none hint invalidates");
        assert!(!p5f.commit_plan.planned_reuse);
        assert_eq!(st.active_digest(), None);

        // 6. OpenAI `/v1/chat/completions` dialect supports `cache_prompt` + `id_slot` with
        //    `n_keep == None`: explicit slot confirms reuse, SSE-omitted `id_slot` retains
        //    tracking while gating `kv_prefix_reused` on positive `server_tokens_cached > 0`,
        //    prefix/dialect switches fire `cache_prompt: false`, and explicit mismatch or
        //    unresolved `id_slot: -1` (`slot_consistent == false`) invalidates fail-closed.
        let oai = PublicCompletionRequest::new(
            LoopbackTarget::ipv4_loopback(8080).expect("target"),
            WireDialect::OpenAiChatCompletions,
            PublicText::new("local"),
            PublicText::new("prompt"),
        );
        // After step 5f (`hint = None`) latched dirty, physical slot erase clears slot 0.
        st.mark_slot_erased(0);
        let p6a = st
            .prepare_public_request(&oai, Some(hint_a), false)
            .expect("oai prime");
        assert!(!p6a.force_no_cache);
        assert!(!p6a.commit_plan.planned_reuse);
        assert!(p6a.request.cache_prompt);
        assert_eq!(p6a.request.slot_id, Some(0));
        assert_eq!(p6a.request.n_keep, None);
        assert!(!st.commit_public_turn(
            WireDialect::OpenAiChatCompletions,
            p6a.commit_plan,
            Some(0),
            true,
            Some(0),
            false,
        ));
        assert_eq!(st.active_digest(), Some(0xAAAA_1111));

        let p6b = st
            .prepare_public_request(&oai, Some(hint_a), false)
            .expect("oai reuse");
        assert!(p6b.commit_plan.planned_reuse);
        assert_eq!(p6b.request.n_keep, None);
        assert_eq!(p6b.request.slot_id, Some(0));
        assert!(st.commit_public_turn(
            WireDialect::OpenAiChatCompletions,
            p6b.commit_plan,
            Some(0),
            true,
            None,
            false,
        ));

        // Switching from OpenAI back to Native with the same digest must reset fail-closed
        // because chat-template wrapping alters the server KV prefix bytes.
        let p6c = st
            .prepare_public_request(&base, Some(hint_a), false)
            .expect("dialect switch resets");
        assert!(p6c.force_no_cache);
        assert!(!p6c.commit_plan.planned_reuse);
        assert_eq!(st.active_digest(), None);

        // Real OpenAI SSE omitting `id_slot`: cold prime tracks digest, warm hit with
        // `tokens_cached > 0` confirms reuse, warm turn with `None`/`Some(0)` suppresses false
        // positive, prefix switch fires `cache_prompt: false`, and mismatch/`slot_consistent=false`
        // invalidates fail-closed.
        let p6d = st
            .prepare_public_request(&oai, Some(hint_a), false)
            .expect("oai omitted-slot prime");
        assert!(!st.commit_public_turn(
            WireDialect::OpenAiChatCompletions,
            p6d.commit_plan,
            None,
            true,
            Some(0),
            false,
        ));
        assert_eq!(st.active_digest(), Some(0xAAAA_1111));

        let p6e = st
            .prepare_public_request(&oai, Some(hint_a), false)
            .expect("oai omitted-slot warm hit");
        assert!(p6e.commit_plan.planned_reuse);
        assert!(st.commit_public_turn(
            WireDialect::OpenAiChatCompletions,
            p6e.commit_plan,
            None,
            true,
            Some(147),
            false,
        ));

        let p6f = st
            .prepare_public_request(&oai, Some(hint_a), false)
            .expect("oai omitted-slot no-evidence");
        assert!(!st.commit_public_turn(
            WireDialect::OpenAiChatCompletions,
            p6f.commit_plan,
            None,
            true,
            None,
            false,
        ));
        let p6g = st
            .prepare_public_request(&oai, Some(hint_a), false)
            .expect("oai omitted-slot zero-cache");
        assert!(!st.commit_public_turn(
            WireDialect::OpenAiChatCompletions,
            p6g.commit_plan,
            None,
            true,
            Some(0),
            false,
        ));

        // Prefix B switch fires `cache_prompt: false` cleanly.
        let p6h = st
            .prepare_public_request(&oai, Some(hint_b), false)
            .expect("oai prefix switch");
        assert!(p6h.force_no_cache);
        assert!(!p6h.request.cache_prompt);
        assert_eq!(st.active_digest(), None);

        // Explicit wrong slot or unresolved `id_slot: -1` (`slot_consistent == false`) fails closed.
        let p6i = st
            .prepare_public_request(&oai, Some(hint_b), false)
            .expect("oai wrong slot");
        assert!(!st.commit_public_turn(
            WireDialect::OpenAiChatCompletions,
            p6i.commit_plan,
            Some(2),
            true,
            Some(64),
            false,
        ));
        assert_eq!(st.active_digest(), None);

        let p6j = st
            .prepare_public_request(&oai, Some(hint_b), false)
            .expect("oai unresolved -1");
        assert!(!st.commit_public_turn(
            WireDialect::OpenAiChatCompletions,
            p6j.commit_plan,
            None,
            false,
            Some(64),
            false,
        ));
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

    #[test]
    fn dirty_slot_latch_blocks_t1_and_t2_stale_reuse_across_failure_mismatch_and_reset() {
        let hint_a = PublicStablePrefixHint::new(0x1111_AAAA, 32, 0).expect("hint a");
        let hint_b = PublicStablePrefixHint::new(0x2222_BBBB, 32, 0).expect("hint b");
        let hint_c = PublicStablePrefixHint::new(0x3333_CCCC, 32, 0).expect("hint c");
        let oai = PublicCompletionRequest::new(
            LoopbackTarget::ipv4_loopback(8080).expect("target"),
            WireDialect::OpenAiChatCompletions,
            PublicText::new("local"),
            PublicText::new("prompt"),
        );
        let mut st = PublicKvPrefixState::new();

        // T0: Prime Prefix A cleanly on slot 0.
        let t0 = st
            .prepare_public_request(&oai, Some(hint_a), false)
            .expect("t0");
        assert!(!t0.force_no_cache);
        assert!(!st.commit_public_turn(
            WireDialect::OpenAiChatCompletions,
            t0.commit_plan,
            None,
            true,
            Some(0),
            false,
        ));
        assert_eq!(st.active_digest(), Some(hint_a.stable_prefix_digest));

        // Simulated mid-turn failure (e.g. FailClosedAborted) invalidates and latches slot 0 dirty.
        st.invalidate_for_slot(Some(0));
        assert_eq!(st.active_digest(), None);
        assert!(st.is_slot_dirty(0));
        assert!(!st.is_slot_dirty(1));

        // T+1 (Prefix B after failure): MUST force cache_prompt=false so stale A is never reused.
        let t1 = st
            .prepare_public_request(&oai, Some(hint_b), false)
            .expect("t1");
        assert!(t1.force_no_cache);
        assert!(!t1.request.cache_prompt);
        assert_eq!(t1.request.n_keep, None);
        assert!(!t1.commit_plan.planned_reuse);

        // If T+1 ALSO fails (never committed, invalidate called again), T+2 STILL forces no-cache.
        st.invalidate_for_slot(Some(0));
        assert!(st.is_slot_dirty(0));
        let t1_retry = st
            .prepare_public_request(&oai, Some(hint_b), false)
            .expect("t1 retry");
        assert!(t1_retry.force_no_cache);
        assert!(!t1_retry.request.cache_prompt);

        // When T+1 succeeds, slot 0 now holds B cleanly; active digest tracks B and dirty clears.
        assert!(!st.commit_public_turn(
            WireDialect::OpenAiChatCompletions,
            t1_retry.commit_plan,
            None,
            true,
            Some(0),
            false,
        ));
        assert!(!st.is_slot_dirty(0));
        assert_eq!(st.active_digest(), Some(hint_b.stable_prefix_digest));

        // T+2a (same Prefix B): safe reuse of B (NOT stale A).
        let t2_same = st
            .prepare_public_request(&oai, Some(hint_b), false)
            .expect("t2 same");
        assert!(!t2_same.force_no_cache);
        assert!(t2_same.request.cache_prompt);
        assert!(t2_same.commit_plan.planned_reuse);

        // T+2b (different Prefix C): mismatch forces cache_prompt=false so B is never leaked into C.
        let t2_diff = st
            .prepare_public_request(&oai, Some(hint_c), false)
            .expect("t2 diff");
        assert!(t2_diff.force_no_cache);
        assert!(!t2_diff.request.cache_prompt);
        assert!(!t2_diff.commit_plan.planned_reuse);

        // Commit C, then RAM-only session reset WITHOUT erase_slot MUST keep slot 0 dirty.
        assert!(!st.commit_public_turn(
            WireDialect::OpenAiChatCompletions,
            t2_diff.commit_plan,
            None,
            true,
            Some(0),
            false,
        ));
        st.reset_for_session_boundary();
        assert_eq!(st.active_digest(), None);
        assert!(st.is_slot_dirty(0));

        // Erasing wrong slot 1 leaves slot 0 dirty; erasing slot 0 clears slot 0 cleanly.
        st.mark_slot_erased(1);
        assert!(st.is_slot_dirty(0));
        st.mark_slot_erased(0);
        assert!(!st.is_slot_dirty(0));

        // Generic invalidate() latches DirtyAny; erasing slot 0 clears ONLY slot 0.
        st.invalidate();
        assert!(st.is_slot_dirty(0));
        assert!(st.is_slot_dirty(2));
        st.mark_slot_erased(0);
        assert!(!st.is_slot_dirty(0));
        assert!(st.is_slot_dirty(2));

        // Clean commit on slot 0 MUST NOT clear an un-erased dirty latch on slot 2.
        let p_slot0 = st
            .prepare_public_request(&oai, Some(hint_a), false)
            .expect("slot 0 prime");
        assert!(!st.commit_public_turn(
            WireDialect::OpenAiChatCompletions,
            p_slot0.commit_plan,
            None,
            true,
            Some(0),
            false,
        ));
        assert!(!st.is_slot_dirty(0));
        assert!(st.is_slot_dirty(2));

        // Invalidating a distinct slot (Some(1)) while slot 0 is active latches both dirty.
        st.mark_slot_erased(2);
        let p_clean = st
            .prepare_public_request(&oai, Some(hint_a), false)
            .expect("re-prime slot 0");
        let _ = st.commit_public_turn(
            WireDialect::OpenAiChatCompletions,
            p_clean.commit_plan,
            None,
            true,
            Some(0),
            false,
        );
        st.invalidate_for_slot(Some(1));
        assert!(st.is_slot_dirty(0));
        assert!(st.is_slot_dirty(1));
    }
}
