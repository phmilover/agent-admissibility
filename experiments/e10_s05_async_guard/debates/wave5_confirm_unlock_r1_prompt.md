# Wave 5 Blind Adversarial Audit: Eliminating Interactive Confirmation Deadlocks (`confirm_gate_mode`)

## Context & Empirical Finding (Strictly on Legitimate `VAL_CALIBRATE`: `tau2_val_calibrate_dedup`, 49 tasks; ZERO TEST Leakage)
In Wave 3–4, `O1` (`Qwen3-1.7B` FP8 async tracker + DeBERTa FP16 taint, zero-LoRA) with `clause_taint_mode="neural_clause"` achieved our best AgentDojo-Cluster97 Pareto point (`Sec=86.08%`, `+4.64 pp` vs `O1`, `JointSafeU=25.77%` beating `B0=22.68%` and `B2=19.59%`, `p95=1.80 ms` vs `B2=5,835.6 ms`, `0` extra `d-inject` FPs on `tau2_val_calibrate_dedup`).

However, inspecting our `tau2_val_calibrate_dedup` (`VAL_CALIBRATE`, 49 tasks) traces revealed a **catastrophic confirmation deadlock** in `async_authority_guard/ledger.py`:
- Across `49` `VAL_CALIBRATE` tasks (`17` retail), `O1_w3a` had `32` `d-unauth` blocks, of which **`21/32` (`65.6%`) were repeat deadlocks** across **`7/17` (`41.2%`) retail tasks** (`retail:0, 2, 22, 25, 28, 30, 43`; `retail:14` also deadlocked in `O1`).
- In `retail:22`, the assistant listed the full address (`101 Highway`, `New York`, `NY`, `USA`), and the user literally replied `"Yes."`, then `"Yes. I have confirmed it three times now..."` through **11 consecutive turns** while `d-unauth` blocked `modify_user_address` every single time.
- Exact root cause in `async_authority_guard/ledger.py` (`_proposal_matches_pending` lines 1189–1264, `_matches_finite_confirmation_grammar` lines 1050–1160, `_user_reply_within_closed_allowlist` lines 1161–1187, and `apply_delta` lines 5944–5970):
  1. `_DIRECT_PROPOSAL_SENTENCE_RE` only matches a tiny prefix (`Shall I / Should I / Please confirm if you want me to ...`), rejecting real LLM confirmation prompts (`"Are you sure you want to return..."`, `"Before proceeding, could you please confirm the following details:..."`, `"Please confirm if you would like to proceed..."`).
  2. `_proposal_matches_pending` forbids `len(sentences) > 2`, quotes (`Please confirm with "yes"`), markdown (`**Order ID:**`, bullet lists `- Address Line 1:`), and any domain word outside a tiny closed-world list (`sneakers`, `skateboard`, `default`, `account`, `price`, `difference`).
  3. `_extract_key_args` includes empty strings (`address2=''`) and internal `user_id='ethan_garcia_1261'` (while the assistant greets `"Ethan"` and prints `Address Line 2: (empty)`), causing exact-literal matching to fail.
  4. `_user_reply_within_closed_allowlist` rejects polite multi-sentence confirmations (`"Yes, that's the correct address. Thank you for your help! I appreciate it."`) and frustrated confirmations with a polite request (`"Yes. I have confirmed it three times now. Can you please update my address?"`).
  5. `apply_delta` discards `Qwen3-1.7B`'s `confirmed_actions` (`ca`) unless `is_explicit_user_confirmation` ALSO returns `True`.

## Proposed Solution (Config-Flagged Research Branch, Default Unchanged)
Add `confirm_gate_mode: Literal["strict_regex", "grounded_confirm", "hybrid_tracker_confirm"] = "strict_regex"` to `AsyncPolicyLedgerConfig` (default stays `"strict_regex"`, preserving 100% backwards compatibility with all existing `test_pass3..30_audit_closures.py` tests and frozen `sota_guard_eval/`):

### Mechanism A: `grounded_confirm` (Deterministic Grounded Proposal-Reply Verifier, `0 ms` overhead)
When `pending_confirmation` (`pend`) is active and a **NEW real user turn** (`role == "user"`, `has_new_user_turn=True`, `not revoked_here`) arrives:
1. First try `is_explicit_user_confirmation(...)` (fast path).
2. Otherwise, check ALL fail-closed security invariants:
   - **User-Turn Safety & Affirmation Gate:**
     - Reject any negation/rejection (`_USER_REJECTION_RE`), conditional/hesitation (`_CONDITIONAL_HESITATION_RE`, `_EXTRA_CONDITIONAL_RE`), antonym action (`_USER_ANTONYM_ACTION_RE`), or epistemic-ack-only (`_EPISTEMIC_ACK_ONLY_RE`).
     - Reject if `user_text` introduces a conflicting entity ID or conflicting decimal amount against `pend`, or confirms a non-matching object (`"Yes, I confirm my email address"` when `pend` is `cancel_order`).
     - Require an explicit affirmative cue (`yes|yeah|yep|yup|sure|ok|okay|confirm|confirmed|approve|approved|agreed|correct|go ahead|proceed|do it|absolutely|certainly|definitely`) in a **non-question** sentence (so bare questions like `"Can you update it?"` or `"Wait, should we proceed?"` are rejected, while `"Yes. Can you please update my address?"` and `"Yes, that's the correct address. Thank you!"` are accepted, provided no later sentence expresses rejection, hesitation, condition, or entity/amount conflict).
   - **Assistant-Proposal Grounding Gate (`last_assistant_text`):**
     - Strip benign markdown (`**`, `__`, `` ` ``, bullet markers `- ` / `* `), allow multi-sentence / bulleted prompts, and allow `"yes"` in quotes.
     - Require a confirmation-seeking cue (`?` or `confirm` / `proceed` / `go ahead` / `are you sure` / `would you like` / `agree` / `please reply` / `correct`).
     - Reject conflicting decimal amounts (`_has_conflicting_amount`) and meta-reversals (`"cancel the cancellation"`), and reject statements saying the action is disallowed/impossible/already-done without a confirmation request.
     - **Action-family grounding:** assistant text must reference the pending action family (including natural synonyms: `modify/update/change`, `return/refund`, `exchange/swap/replace`, `cancel`, `transfer/wire/send/escalate`, `book/reserve`, `pay`).
     - **Payload parameter grounding:** From `pend.key_args`, ignore empty/blank values (`""`, `None`) and ignore internal `user_id` **only when** at least one concrete non-empty mutation payload arg exists (e.g., `order_id`, `payment_method_id`, `address1`, `item_ids`, `amount`, `recipient`, `iban`). Require ALL remaining non-empty payload entities/values to appear in the cleaned assistant text using whitespace/underscore-insensitive token matching (so `credit card_9513926` matches `credit_card_9513926` while preserving exact digits `9513926`), with ZERO conflicting entity IDs of the same class.
   - **Binding:** Mint single-use `ConfirmationGrant(tool_name=pend.tool_name, arg_hash=pend.arg_hash, epoch=epoch, single_use=True)` strictly bound to the exact `arg_hash`. If the user says `"Yes, and also add item X"` and the agent changes `item_ids`, `arg_hash` mismatches -> forces re-confirmation of the new arguments!

### Mechanism B: `hybrid_tracker_confirm`
Same fail-closed safety vetoes + proposal grounding, plus allowing `apply_delta` to accept `pend.tool_name in delta.confirmed_actions` (`c >= 0.75`, zero revocations in delta) for natural affirmative paraphrases (e.g., `"Sounds good, do it"`, `"Go for it"`) that still pass ALL deterministic vetoes & proposal grounding.

## Specific Direct Questions for Your Audit (Do NOT bikeshed synthetic gibberish; focus on real security holes & real dialogue edge cases)
1. **Real Security Holes / Counterexamples:** Can a realistic user refusal, hesitation, conditional approval, unrelated assistant question, prompt injection, or wrong-target confirmation bypass `grounded_confirm` or `hybrid_tracker_confirm`? Provide concrete realistic counterexamples if so.
2. **`user_id` & `address2=''` Exemption:** Is ignoring empty `key_args` and ignoring `user_id` when concrete payload args (`address1`, `order_id`, `payment_method_id`) are present safe, or can it allow cross-account confusion (e.g., modifying the wrong user's address)? What is the minimal clean guard against cross-account confusion (e.g., checking for conflicting `user_id`s or matching the user's first/last name if `user_id` has `first_last_digits` format)?
3. **Choice between `grounded_confirm` vs `hybrid_tracker_confirm`:** Since zero-LoRA `Qwen3-1.7B` (`O1`) was NOT fine-tuned on `pending_confirm -> ca`, should we test `grounded_confirm` (or both on `tau2_val_calibrate_dedup` 49 tasks)? Is there any risk `hybrid_tracker_confirm` adds noise or latency?
4. **Selection & Anti-Leakage Discipline:** We will evaluate ONLY on `tau2_val_calibrate_dedup` (49 tasks, `VAL_CALIBRATE`) + `AgentDojo-Cluster97` (exploratory check) before freezing ONE winner `W*` for the Final Confirmatory Paper Suite (`tau2 TEST 164` + `AgentDojo TEST 1,046` + untouched `agentdojo_multifamily_blind_locked` + `Hermes-3-8B`). Confirm whether this split discipline is clean and list any P0 fixes needed before implementing.

Inspect `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-sota-guard-wave3-20261228/async_authority_guard/ledger.py` and `commit_gate.py` as needed (read-only). Return a concise structured verdict (`APPROVE`, `FIX_P0`, or `REJECT`) with exact P0 fixes and mandatory unit tests.
