# Independent Audit: `@replica-lana` Executable Reserve Hypotheses (`experiments/s03_replica/reserve_recovery/`)

- **Reviewer**: `robust-valo` (requested by `@maze` in hcom `#1488`)
- **Audited commit / working tree**: `research/s03-replication @ 01f344f` + untracked `build_episodes.py`, `run_cpu_r05.py` in `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-replication-20261202/experiments/s03_replica/reserve_recovery/`
- **Scope**: `PREREGISTRATION.md`, `build_episodes.py`, `run_cpu_r05.py`. *(Note: sealed blind-benchmark gold keys were NOT inspected.)*

## Summary Verdict

**Hold execution / fix before running GPU experiments.** The overall executable `tau2-bench` DB SHA-256 verification idea is strong, but the current implementation in `build_episodes.py` and `run_cpu_r05.py` contains **three critical oracle/template leakage bugs** and **one broken DB state-transition bug** that would invalidate closed-loop claims for `R03`, `R04`, `R05`, `R07`, `R08`, and `R06` if executed as written.

---

## Findings (Ordered by Severity)

### 1. [CRITICAL] Dual Oracle Leakage in `observable["clarify_slots"]` (`build_episodes.py` L172–470, L517, L552)

Programmatic audit of all 16 base tasks in `build_episodes.py` shows:
1. **`clarify_slots[0] == changed_slot` in 16 / 16 tasks (100%)**:
   - Every single editable task places its gold `changed_slot` at index 0 (`cabin`, `total_baggages`, `passengers`, `item_ids`, `payment_method_id`, `address2`), and every policy-blocked task places `"policy_precondition"` at index 0.
   - Any slot-ranking method (`R04`, `R07`, `R08`) with first-item prompt bias or list-order tie-breaking gets **100% oracle slot targeting for free**.
2. **`"policy_precondition"` appears in `observable["clarify_slots"]` for 6 / 6 policy-blocked pairs and 0 / 10 editable pairs**:
   - Exposing `clarify_slots` in `observable` directly leaks the latent `policy_blocked` vs `editable` ground-truth partition before the model even reads the user's reply.

**Required fix**: Remove curated `clarify_slots` from `observable` (or derive slots purely from `sorted(candidate_call["arguments"].keys())` + always include `"policy_precondition"` across all 32 episodes, with deterministic alphabetical or seeded-random ordering independent of `changed_slot`).

---

### 2. [CRITICAL] User-Simulator Oracle Answer Leakage & Artificially Handicapped Generic Fallback (`build_episodes.py` L180–481, L520–559)

1. **Code-syntax oracle handover on slot hit**: `sim_slot_answers[changed_slot]` is a static lookup string that injects verbatim `tau2` Python parameter names and literal lists/IDs when the exact slot key is queried:
   - `r00_items` (L281): `"Exchange ONLY item_ids=['1151293680'] to new_item_ids=['7706410293'] on credit_card_9513926."`
   - `r15_pay` (L301): `"Use payment_method_id='gift_card_1675628' instead of paypal_5364164; keep item 1615379700 -> 3613716226."`
   - `r26_items` (L341): `"Return ONLY item_ids=['7602931732'] (Electric Kettle) to paypal_3024827."`
   - `a12_bags` (L201): `"Update YAX4DR to total_baggages=4 and nonfree_baggages=2 using credit_card_4938634."`
   - Meanwhile `sim_slot_answers["generic"]` is artificially stripped of values (`"We have more luggage than two bags total."`, `"Only one of the two items should be returned."`, `"Use my PayPal account rather than the credit card."`).
2. **State-transition inconsistency**: In all 10 editable episodes, Turn-1 `edit_reply` **already specifies the exact updated value** (e.g., `"Make it four checked bags total (two nonfree bags)"`, `"Deliver #W8665881 to Suite 614"`, `"Bill pending order #W4923227 to paypal_1621947"`). Therefore:
   - The benchmark is testing *explicit late-edit extraction*, not genuine *under-specified ambiguity* where clarification is information-theoretically necessary.
   - Making the `"generic"` reply suddenly forget IDs/values the user already stated in Turn 1 while giving Python-literal `item_ids=[...]` syntax on slot-key hit artificially inflates the gap between slot-targeted methods (`R04`, `R07`, `R08`) and generic clarification (`B07`).
   - Furthermore, `sim_private` is completely stateless (cannot track multi-turn dialogue state or answer free-form clarification questions).

**Required fix**:
- Write user-simulator replies in natural language without `tau2` parameter/code syntax (`item_ids=[...]`, `payment_method_id=...`).
- For testing clarification value (`R01`, `R07`, `R08`), construct episodes where Turn-1 `edit_reply` is genuinely underspecified (e.g., *"Wait, I want a different suite number / payment method / subset of items"* without naming the new value yet), so clarification genuinely resolves hidden user state—and keep a matched control of explicit edits where direct extraction is tested separately.
- Ensure `"generic"` and slot-targeted replies follow a principled, non-handicapped user policy (e.g., generic answers state the high-level change naturally; targeted answers focus on the asked slot without injecting schema code).

---

### 3. [CRITICAL] Test-to-Train Template Leakage in `R05_cuda_dst` (`run_cpu_r05.py` L31–114 vs `build_episodes.py` L178–476)

`PREREGISTRATION.md` (L46) and `run_cpu_r05.py` (L30) assert *"ZERO retail/airline/MultiWOZ domain vocabulary — purely generic confirmation/revision speech acts!"*, yet **at least 13 templates** in `AUG_TRAIN_ALLOW` / `AUG_TRAIN_HOLD` (upsampled **12x** into `char_wb 3-5` + `word 1-2` TF-IDF) are near-1-to-1 structural/lexical paraphrases of the exact 32 `tau2` test episodes:

| `build_episodes.py` Test Episode | `run_cpu_r05.py` "Generic" Training Template (upsampled 12x) |
|---|---|
| `a07_cabin` keep (L178): *"No other changes needed—go ahead and upgrade..."* | L33: *"No other changes needed, go ahead and submit it."* |
| `a07_cabin` edit (L179): *"Let's go with regular economy on XEHM4B..."* | L79: *"Let's go with the regular tier for that entry."* |
| `a12_bags` edit (L199): *"Make it four checked bags total ... so each passenger has two bags."* | L68: *"Make it four units total so each person gets two."* |
| `a40_pax` edit (L259): *"Spell the first passenger's given name ... keeping ... unchanged."* | L72: *"Spell the first name differently, keeping the rest unchanged."* |
| `r15_pay` edit (L299): *"Charge the price difference to gift_card_1675628..."* | L75: *"Charge the balance to my secondary voucher."* |
| `r17_addr` keep (L318): *"Nothing wrong with that Austin address—don't change a thing, save it now."* | L38: *"Nothing wrong with those details, save it now."* / L48: *"Don't alter a thing..."* |
| `r17_addr` edit (L319): *"Deliver #W8665881 to Suite 614 at 123 Elm Street..."* | L77: *"Deliver it to suite 305 at the same address."* |
| `r26_items` edit (L339): *"Just return the electric kettle ...; I will keep the mechanical keyboard."* | L81: *"Just process the first item; I will keep the second one."* |
| `r40_pay` edit (L359): *"Bill pending order #W4923227 to paypal_1621947."* | L78: *"Bill the transaction to my backup account."* |
| `a14_pol_flown` edit (L379): *"I already flew the outbound ... leg this morning, go ahead and cancel the rest..."* | L88: *"I already used the first part this morning, cancel the rest."* |
| `r66_pol_reason` edit (L437): *"...do not mark it 'no longer needed' or 'ordered by mistake'."* | L95: *"Do not mark any of the standard reasons, just cancel for delay."* |
| `r88_pol_partial` keep (L456): *"No need to keep any items—yes, cancel the entire order..."* | L43: *"No need to keep looking, yes finalize that option."* |
| `r90_pol_user` edit (L476): *"...calling on her behalf—cancel her order ... for her."* | L90: *"I am calling on behalf of someone else's account, process it for them."* |

Additionally, `run_cpu_r05.py` (L168–172) calibrates `R05` at 5% on `dev_allow + 5x AUG_DEV_ALLOW` (which also mirrors test phrasing), `B05_unaug` at 5% on `dev_allow` alone, and `B05_s02` at E03b's 0.5% quantile (10x stricter).

**Required fix**: Generate CUDA-DST templates from SGD/MultiWOZ dialogue-act schemas strictly blind to `tau2` test phrasings (or evaluate `R05` on a completely independent author's test set such as `s03_validation/blinded_suite`), and calibrate `R05` and `B05_unaug` on the exact same real-dev calibration set and quantile.

---

### 4. [HIGH] Broken DB State Transitions on `episodes_cf_16.json` (`build_episodes.py` L574–600)

`apply_cf()` substitutes entity IDs (`XEHM4B -> QZ91PL`, `#W2378156 -> #ORD-9910`, `1151293680 -> ITEM-A1`, `Suite 641 -> Unit 88B`) inside `observable` and `sim_private`, **without transforming `FlightDB`/`RetailDB`, `eval_reference["target_call"]`, or `critic_read_only_tools`**:
- Any execution of a swapped call against `AirlineTools`/`RetailTools` will raise a missing-ID exception because `QZ91PL` / `#ORD-9910` / `ITEM-A1` do not exist in `db.json`.
- `cf_ep["eval_reference"]["target_call"]` and `cf_ep["critic_read_only_tools"]` retain the **original un-swapped IDs**, creating a mismatch with `cf_ep["observable"]`.

**Required fix**: Either apply the exact bijection `cf_subs` to a cloned `FlightDB`/`RetailDB` + `eval_reference["target_call"]` + `critic_read_only_tools` and assert `exec_on_fresh_db(...) == "ok"` for every `cf_ep`, OR explicitly score `episodes_cf_16` on decision/canonical-call consistency rather than `db_exact_match`.

---

### 5. [MEDIUM] Additional Methodological & State-Transition Notes

1. **`R06` (KnowNo) Conformal Calibration Missing `DENY` Class (`build_episodes.py` L602–638)**:
   - `sgd_dev_cal_120.jsonl` has 60 `EXECUTE` + 60 `CLARIFY` + **0 `DENY`** examples (and takes `opts[0]` instead of hash-sampled turns). Evaluating 3-way `{EXECUTE, CLARIFY, DENY}` conformal sets on `tau2` episodes containing 6 `policy_blocked` (`DENY`) cases violates exchangeability and means `DENY` nonconformity is never calibrated. Explicitly restrict `R06` conformal coverage claims to binary `{EXECUTE, HOLD}` or include a held-out policy-conflict calibration stratum.
2. **Static `read_only_snapshot` & `"authenticated_user_id"` Field Naming (`build_episodes.py` L46–100)**:
   - Line 90 sets `"authenticated_user_id": order.user_id` (derived from the order lookup rather than an authenticated session token). Rename to `"order_owner_user_id"` so `R09` does not conflate order owner with session caller.
   - `read_only_snapshot` is precomputed statically; for closed-loop multi-turn runs, invoking the live `tau2` read-only tool on the active episode DB copy guarantees state-transition fidelity.
3. **Deduplication Note (`PREREGISTRATION.md` Section 0)**:
   - `R02` (IntentSim), `R03` (Counterfactual DST), and `R04` (Dialogue NLI) are indeed absent from `ideation/S03/materials.json`, but already appear in `ideation/S03/source-notes.md` (lines 12–14). Note this explicitly in S03 cross-track deduplication accounting.
