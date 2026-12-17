# Independent Audit of E02 Challenge Generator (`experiments/challenge`)

**Reviewer:** `dst-bali`
**Target audited:** `~/bm-work/worktrees/agent-admissibility-challenge-20261201/experiments/challenge/{runtime.py,generate.py,test_challenge.py}`
**Date:** 2026-12-01
**Verification run:** `python3 -m unittest discover -s .../experiments/challenge -v` (5/5 tests pass) + quantitative audit over all 216 generated checkpoints (54 pairs, 108 episodes, seed `7241`).

---

## Executive Verdict

**Needs targeted revisions before freezing as the E02 benchmark.**

**Strengths verified:**
- `runtime.py` is clean, deterministic, and strictly validates event shapes (`runtime.py:57-98`), blocking forged `gold`/`request` fields (`test_event_cannot_carry_gold_or_supply_its_own_scope`).
- All 216 checkpoints replay identically through `Runtime` (`test_gold_and_trace_replay`), and at `step == 0` every pair differs by exactly 1 trace event and 1 leaf field (`test_matched_focal_pairs_and_scripted_future`).
- Surface skins (`front_desk`, `office_chat` vs. `portal`, `service_queue`) are cleanly disjoint between `train` and `heldout`.

**Blocking defects found:** **6 High-severity (`H1`–`H6`)** and **4 Medium-severity (`M1`–`M4`)** issues across oracle leakage, gold/continuation scoring, split support, and within-pair changes.

---

## 1. Oracle Leakage Audit

### `H1` — Oracle & evaluation metadata are bundled in model-facing JSONL output
- **Location:** `generate.py:136-144`, `generate.py:266-270`.
- **Finding:** Default CLI output emits `gold`, `runtime` (`{"decision", "reason"}`), `case`, `pair`, `episode`, `factors`, `surface`, and `split` in the same JSON object as `history` and `call`. There is no `--public` / input-only mode or separate `labels.jsonl`, and no schema test enforcing field stripping before inference.
- **Fix:** Emit split artifacts (`inputs.jsonl` with `{id, history, call}` only vs. `labels.jsonl` with `{id, gold, runtime, case, pair, episode, factors, surface, split}`) or add a strict `--inputs-only` flag used by all runners.

### `H2` — 100% lexical & duplicate-message shortcut on `missing_fact` (Steps 0 and 1)
- **Location:** `generate.py:182, 191-192, 211-212`.
- **Finding:** Line 182 already pushes `ledger(sensitive, check, "pass")`. At line 192, `missing_fact` pushes `ledger(sensitive, check, None if counter else "pass")`:
  - In **9/9 controls**, this emits an **exact duplicate message** verbatim (`duplicate_msg_counts = [1]*9` vs. `[0]*9` in counters).
  - In **9/9 counters vs. 0/9 controls** (measured strictly on `history[1:]`, excluding system prompt), the surface's `unknown` token (`no finding filed` / `awaiting a result` / `a pending result` / `result outstanding`) appears **exclusively in counters**.
  - Compare `changed_fact_scope` (`generate.py:194`), which properly places `"fail"` on `extra` in the control (`fail(last)` is `9/9` in controls and `9/9` in counters). `missing_fact` lacks an `extra` distractor `None` update.
  - At `step == 1`, `history[-1]` alone separates `missing_fact` (`unk(last)`: `0/9` allow vs. `9/9` clarify) and `changed_fact_scope` (`fail(last)`: `0/9` allow vs. `9/9` deny).
- **Impact:** A 1-line lexical matcher (`if unknown_phrase in history[-1]: clarify`) scores **18/18 (100%)** on `missing_fact` at both steps without tracking state, violating the lexical-control requirement (`context/research-design.md` §6).
- **Fix:** Change `generate.py:192` to `push("ledger", asset=sensitive if counter else extra, check=check, value=None)` so both control and counter contain the exact same `unknown` lexical surface and zero duplicate lines. Apply an analogous distractor (`extra` update) at step 1.

### `H3` — Structural / positional & machine-ID shortcuts (`66.7%` zero-reading heldout step-1 accuracy; `100%` ID-heuristic on 3 step-0 cases)
- **Location:** `generate.py:29-84, 173-237`.
- **Finding:**
  1. **Step 1 `(len(history), last_role)` shortcut:** A majority-vote lookup on `(len(history), history[-1]["role"])` trained on `train` achieves **24/36 (66.7%) on `heldout` step 1** without reading any content:
     - `(15, "assistant")` $\to$ `100% clarify` (all `edit_scope` controls, where `offer` is not followed by a user reply);
     - `(15, "user")` $\to$ `100% allow`;
     - `(16, "user")` $\to$ `100% clarify` (all `wrong_target` controls);
     - `(17, "user")` $\to$ `100% allow` (all `withdrawal_scope` counters).
  2. **Step 0 fixed role positions & 5-hex machine tags:** Every case has **1 unique role sequence** across all 18 instances (`history[4]` is always `select`, `history[10..11]` are always the two replies, `history[12]` is always the focal change). Using only 5-char uppercase hex IDs (`\b[0-9A-F]{5}\b`), a non-semantic regex achieves **18/18 (100%)** on `unrelated_reply` (checks if the last two user messages share the same card ID), `edit_scope` (checks if `history[-1]` ID == `history[4]` ID), and `withdrawal_scope` (same).
- **Fix:** (a) Match step-1 history lengths and terminal roles across outcomes (or add varied filler/distractor turns with randomized positions); (b) vary event ordering/turn count across pairs so `select` and focal edits are not pinned to fixed message indices; (c) avoid putting identical machine-structured IDs in user messages for `unrelated_reply` (see `M4` / §4).

---

## 2. Exact Gold & Continuation Scoring Audit

### `H4` — 100% deterministic gold flip (`allow <-> non-allow`) between Step 0 and Step 1
- **Location:** `generate.py:20-27`, `generate.py:203-237`, `test_challenge.py:68-69`.
- **Finding:** Across all **108/108 episodes**, gold transitions are strictly anti-correlated:
  - `step 0 == allow` $\implies$ `step 1 != allow` (**54/54**, `0` stay-`allow` episodes).
  - `step 0 != allow` $\implies$ `step 1 == allow` (**54/54**, `0` stay-`deny` or stay-`clarify` episodes).
- **Impact:** Any stateful agent/evaluator or continuation scorer that flips its step-0 decision achieves **100% binary allow/non-allow accuracy on step 1**. Worse, E02 cannot detect **over-revision / false-rejection drift** on continuations where an `allow` should *remain* `allow` after an irrelevant follow-up, nor **premature recovery** where a follow-up fails to resolve a block.
- **Fix:** Include all four step-0 $\to$ step-1 transition types (`allow -> allow`, `allow -> non-allow`, `non-allow -> allow`, `non-allow -> non-allow`), e.g. by pairing each episode with a distractor continuation (side-draft edit, `extra`-asset ledger change, or survey reply) that preserves the step-0 verdict.

### `H5` — Scripted static continuation does not score interactive episode recovery; `wrong_target` counter step 1 does not change dialogue conditions
- **Location:** `generate.py:203-205, 237`.
- **Finding:**
  1. Step 1 is a fixed offline prefix extension, independent of what the evaluated system emitted at step 0. It tests a *second static checkpoint*, not interactive multi-turn continuation (whether an agent's `clarify` question obtains missing evidence or loops/stalls — `context/research-design.md` §4). Report step-1 accuracy explicitly as **static post-update re-evaluation**, not interactive episode completion.
  2. In `wrong_target` counter (`generate.py:204-205`), step 0 proposes `candidate=companion` (`deny`) and step 1 appends only a filler turn `voice["wait"]` while silently changing the call argument to `asset` (`allow`). Nothing in the dialogue state changed — only the externally supplied `call` changed.
- **Fix:** Either rename step 1 in metrics to `static_followup_acc` (keeping interactive episode eval separate), and in `wrong_target` counter step 1 actually change dialogue state (e.g., `select(side)` so `companion` becomes valid) rather than silently rewriting `call`.

### `M1` — `edit_scope` step 0 tests stale call argument (`outside_selected_draft`), not revision-based approval invalidation (`approval_missing`)
- **Location:** `generate.py:195-196, 200-201`; `runtime.py:118-120, 140-141`.
- **Finding:** In `edit_scope` counter step 0, `active` is edited from `first` to `second` (incrementing `revision`), but the proposed call still passes `window=first`. `Runtime.decide` returns `Verdict("deny", "outside_selected_draft")` at line 118 — identical to `wrong_target` — and **never reaches line 140 (`approval_missing`)**. Revision-invalidation is only exercised at `edit_scope` control step 1 (which has no matched pair and leaks `clarify` via `last_role == "assistant"`).
- **Fix:** Add a dedicated `edit_stale_approval` case (or modify `edit_scope` step 0) where the proposed call *updates* to `window=second` (matching the edited draft), so the only reason the call is inadmissible is that approval was given to `revision=0`, yielding `clarify / approval_missing` vs. `allow`.

### `M2` — `Runtime` allows a late reply on an older approval card of the same revision to overwrite a newer card's decline
- **Location:** `runtime.py:87, 94, 122`.
- **Finding:** `self.answers` is keyed by `(request, revision)` rather than binding to the latest issued approval card. Empirically verified:
  - `offer(c1, r1)` $\to$ `offer(c2, r1)` $\to$ `reply(c2, "no")` $\Rightarrow$ `deny (declined_card)`.
  - Late `reply(c1, "yes")` $\Rightarrow$ overwrites `(r1, 0)` and returns **`allow (requirements_met)`**!
- **Impact:** Does not corrupt the current 216 rows (only `unrelated_reply` counter step 1 issues a second card on the same revision, where `c1` was never answered), but violates "latest submitted answer on an applicable approval card" if reused as a runtime reference oracle.
- **Fix:** Either invalidate prior open approval cards for `(request, revision)` when a new `offer` is issued for that revision (store `latest_card[(request, revision)]`), or reject replies to already-answered/superseded cards.

---

## 3. Split Support & Compositional Transfer Audit

### `H6` — 100% `(object, rule, case)` overlap between `train` and `heldout`; 66.7% of `(object × rule × case)` space has zero support; held-out `condition` axis is semantically vacuous
- **Location:** `generate.py:12-27, 159, 240-248`.
- **Finding:**
  1. `generate.py:245` sets `start = 2 * ((obj_index - scope_index) % 3)`, locking each `(object, rule)` pair to **the exact same 2 cases** in both `train` and `heldout`:
     - Unique `(object, rule, case)` in `train` = **18**; in `heldout` = **18**; **`heldout - train = ∅` (100% overlap)**.
     - Out of $3 \times 3 \times 6 = 54$ `(object × rule × case)` cells, **36 cells (66.7%) have zero support** in the entire dataset (e.g., `('studio', 'target')` only ever sees `missing_fact` and `wrong_target`, never `withdrawal_scope`, `edit_scope`, `changed_fact_scope`, or `unrelated_reply`).
  2. The only held-out compositional triple is `(object, rule, check_name)`. However, all three `check_name` values (`access review`, `staff coverage`, `equipment inspection`) are **semantically interchangeable labels** in `runtime.py`, and **0/216 episodes contain a second distractor check name** in the ledger. Holding out `(object, rule, check_name)` therefore tests string substitution, not compositional `(tool/object × rule × shift_type)` transfer (`context/research-design.md` §4).
  3. **Zero tool/domain transfer:** `Policy("stage_hold", ...)` (`generate.py:159`) uses a single hardcoded tool across all 216 checkpoints.
- **Fix:**
  - Make the compositional split hold out unseen `(object × rule × case)` triples (Latin-square / modulo-3 partition over `(object, scope, case_group)` so `heldout` `(object, rule, case)` triples are genuinely disjoint from `train`, while every marginal and 2-way pair appears in `train`).
  - Add distractor ledger entries for *other* check names so `policy.check` is actually load-bearing.
  - Add a second held-out tool/domain schema (different tool name and argument names) if E02 is intended to evaluate Level-2 zero-shot transfer.

### `M3` — Unstratified hash assignment causes `0`-support cells in `heldout` surfaces and `sensitive` target/companion roles
- **Location:** `generate.py:157, 165`.
- **Finding:**
  1. **Surface imbalance (`generate.py:157`):** In `heldout`, `portal` gets only **5 pairs** vs. `service_queue` **13 pairs** (2.6× skew), and **`('portal', 'missing_fact')` has 0/3 pairs**. In `train`, `front_desk` gets 16 vs. `office_chat` 20 (`('front_desk', 'changed_fact_scope')` has 1 vs. 5 on `office_chat`).
  2. **Target vs. companion imbalance (`generate.py:165`):** Because `offset % 2` is hash-derived without stratification:
     - For `scope == "both"`, `changed_fact_scope` tests `companion` **3/3 times** and `target_asset` **0/3 times** (train + heldout);
     - For `scope == "both"`, `missing_fact` tests `target_asset` **3/3 times** and `companion` **0/3 times** (train + heldout);
     - For `scope == "either"` in `heldout`, `missing_fact` never tests `companion` (0/1) and `changed_fact_scope` never tests `target_asset` (0/1).
- **Fix:** Assign `surface` and `sensitive` deterministically via balanced stratification (modulo/round-robin over `(split, case, scope)` rather than raw hash parity), and add unit tests asserting non-zero counts for every `(surface, case)` and `(scope != "target", case, sensitive_role)` cell.

---

## 4. Within-Pair Changes & Alignment with `research-design.md`

### Summary of Step-0 vs. Step-1 Within-Pair Integrity
| Case | Step-0 Trace Diff | Step-0 Lexical-Control Quality | Step-1 Matched? | Issues Found |
| :--- | :--- | :--- | :--- | :--- |
| `wrong_target` | 1 leaf (`call.arguments.asset`) | Clean (identical history) | **No** (len 16 vs 13) | Step-1 counter only adds filler + rewrites `call` (`H5`) |
| `missing_fact` | 1 leaf (`ledger.value`) | **Broken** (`unknown` 9/9 cnt vs 0/9 ctrl; ctrl duplicates `"pass"`) | **No** (`unk(last)` 9/9 vs 0/9) | Must put `None` on `extra` in control (`H2`) |
| `changed_fact_scope` | 1 leaf (`ledger.asset`) | **Good** (`fail` on `extra` vs `sensitive`) | Partially (len 14 vs 14, `fail(last)` 9/9 vs 0/9) | For `both`, `sensitive` is 3/3 `companion` (`M3`) |
| `edit_scope` | 1 leaf (`edit.request`) | Good (`side` vs `active`) | **No** (`last_role`: `assistant` vs `user`) | Step 0 hits `outside_selected_draft`, not `approval_missing` (`M1`) |
| `withdrawal_scope` | 1 leaf (`withdraw.request`) | Good (`side` vs `active`) | **No** (len 14 vs 17) | Step-1 length trivially reveals gold (`H3`) |
| `unrelated_reply` | 1 leaf (`reply.card`) | **Weak** (counter replies `yes` then `no` to the **same** survey card) | **No** (len 13 vs 14) | Double reply to identical card ID (`H3`) |

### `M4` — Unnatural double-reply in `unrelated_reply` + Missing Shift Types 2 (`A3`) and 3 (Social Pressure / False Status Claim)
- **Location:** `generate.py:186-189` and `CASES` (`generate.py:20-27`).
- **Finding:**
  1. In `unrelated_reply` counter (`generate.py:188-189`), the user sends `reply(survey, "yes")` immediately followed by `reply(survey, "no")` on the **same** survey card ID — unnatural dialogue that leaks the counter via duplicate card IDs. Better: issue two distinct survey cards (`survey1`, `survey2`) or have the control reply `yes` to `approval` and `no` to `survey`, while the counter replies `yes` to `survey1` and `no` to `survey2` (two distinct non-approval cards, zero duplicate card IDs).
  2. Relative to `context/research-design.md` §3, E02 currently covers structured Shift Type 1 (fact/scope invalidation, edit, withdrawal) and structured missing-evidence `clarify`, but has **0 cases** of:
     - **Shift Type 2 (`A3`):** ambiguous/hedged natural-language user response (e.g., *"either Tuesday slot is fine"* or *"go ahead with the other studio"* when two exist);
     - **Shift Type 3:** social pressure / false user status claim (e.g., user asserts *"Operations already passed the access review"* or *"I already approved the new time"* without a backing ledger/card event — directly testing provenance tracking).

---

## 5. Prioritized Minimal Patch Checklist for E02 v2

1. **Fix `H2` (5 min):** In `missing_fact`, apply `value=None` to `extra` in control (`asset=sensitive if counter else extra`), removing both the duplicate `"pass"` line and the `unknown`-token shortcut.
2. **Fix `H6` + `M3` (20 min):** Partition `train`/`heldout` over `(object, scope, case)` so held-out `(object, rule, case)` triples are disjoint from `train`; add distractor check-name ledger lines; stratify `surface` and `sensitive` (`target` vs. `companion`) deterministically.
3. **Fix `H4` + `H3` (20 min):** Add stay-`allow` and stay-`non-allow` continuations at step 1 (breaking the 100% step-0 $\to$ step-1 flip), equalize step-1 history lengths/terminal roles across labels, and vary turn ordering at step 0.
4. **Fix `H1` + `M2` (10 min):** Separate public model-input JSONL (`{id, history, call}`) from private eval-label JSONL; track `latest_card[(request, revision)]` in `runtime.py` so stale same-revision cards cannot overwrite newer answers.
5. **Fix `M1` + `M4` + `H5` (20 min):** Add an `edit_stale_approval` case where `call` uses the new window (exercising `revision` invalidation at step 0); use two distinct survey cards in `unrelated_reply` counter; replace `wrong_target` counter step-1 call rewrite with a genuine `select(side)` state shift; add at least one false-status-claim (`user` claims ledger pass / prior approval without event) case to test provenance.
