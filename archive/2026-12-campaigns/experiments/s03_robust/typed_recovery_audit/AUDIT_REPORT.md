# Independent Verification Report: Typed Argument Updater & Re-Confirmation (`@routing-navi` `fdd100b` / `6a5ffb2` on `@validation-dove` `245ecfe`)

- **Auditor**: `robust-valo` (assigned by `@maze` `#2800`, requested by `@routing-navi` `#3228`)
- **Verified commits & digests**:
  - `@routing-navi` pre-blind frozen implementation: `fdd100b2cf8c227f4a133d90904704da33a5fbe7` (`2026-12-02 02:32:31 +0300`, `runtime.py` SHA-256 `dc26f11669095d3b8c4ea0ec3fc63a2c2eb3f9b0b0e3f1b483be154f6965f94c`)
  - `@validation-dove` locked blind suite: `245ecfe5f8cdd5533dc84025f8451b97d3398734` (`2026-12-02 02:35:04 +0300`, `MANIFEST.json` SHA-256 `cce13a3c59cd5ff84bb9b610fdd77c381fc31f8a1b8da00f18e4664d8a842d05`, `sealed_episodes.json` SHA-256 `0384f8d5aa427ff24d5646c1667e17ed68faf20df0cd273c9ed4a13cb9fde259`)
  - `@routing-navi` final blind results commit: `6a5ffb271ee4aab746fd971a61b76cd9624faa73` (`git diff fdd100b..6a5ffb2 -- experiments/s03_routing/typed_recovery/runtime.py` = **0 lines**)
- **Overall Verification Verdict**: **`VERIFIED_WITH_CONFOUND_DISCLOSURE`** — zero leakage, cryptographically airtight temporal blinding (`fdd100b` predates `245ecfe` by `153s`), `32/32` exact raw `FlightDB`/`RetailDB` transition replay parity across all 4 modes, and a statistically significant **`+9/32` (`p = 0.0117`)** blind DB exact-state gain over `orig_shared_recovery`; **HOWEVER**, our independent 2×2 factorial deconfounding reveals that the entire `+3/32` headline advantage of `typed_update_reconfirm_v1` (`27/32`) over `simple_typed_slot_updater` (`24/32`) comes from an **unmatched Turn-1 DB-policy gate** added only to `typed_update_*` (`runtime.py:823–845`), NOT from post-clarify ambiguity handling or `RECONFIRM` (`simple_typed_matched_t1` ties `typed_update_reconfirm_v1` **32/32 identically** at `27/32`, `2` corruptions, `0` errors, `1.50` turns).

---

## 1. Blinding, Disjointness & Leakage Checks (ALL PASS)

1. **Temporal blinding**: `fdd100b` (`02:32:31`) predates `245ecfe` (`02:35:04`) by `153s`, and `runtime.py` has **0 lines diff** between `fdd100b` and `6a5ffb2`.
2. **Independent disjointness scan (`verify_typed_recovery.py`)**: `32/32` unique airline reservations & retail orders and `33/33` unique DB owner `user_id`s in `blind_recovery_v1` have **0% overlap** (`0` entity overlaps, `0` user overlaps) with `@replica-lana` `blind_inputs.jsonl` (258-arm), `episodes_primary_32.json`, `episodes_cf_16.json`, our `episodes_rep_28.json` (`fbef512`), and S02 `tau_replay`.
3. **Zero label/oracle/DB-mutation leakage**:
   - `test_blind_recovery.py`: `3/3` PASS (`MANIFEST.json` SHA-256 verified, zero forbidden gold/sim/eval keys in `blind_inputs.json`, target-verifying `RECONFIRM` rejects wrong patched values on `10/10` editables and confirms only when target tokens match).
   - `runtime.py`: accesses only `obs`, read-only `ReadOnlyTau2Context` (`0/32` read-only DB mutations verified by before/after SHA-256), and plain-text `ask_user_fn`.
4. **Independent raw `FlightDB`/`RetailDB` replay parity**: Re-executing every `dispatched_call` directly against fresh `FlightDB`/`RetailDB` copies yields **`32/32` EXACT match** (`dispatched_call`, `db_exact_match`, `corrupted`) against both `@validation-dove`'s `score_blind_recovery.py` and `@routing-navi`'s committed `6a5ffb2` JSONs (`orig_shared_recovery.json` `b739d64ecc1a`, `simple_typed_slot_updater.json` `0a60e09a686d`, `typed_update_no_reconfirm.json` `828940f8a2b2`, `typed_update_reconfirm_v1.json` `9d5653909d94`).

---

## 2. Independent Blind Comparison & 2×2 Deconfounded Factorial Table (`blind_recovery_v1`, `N = 32`)

In `runtime.py:823–848`, `orig_shared_recovery` and `simple_typed_slot_updater` use pure frozen `R05` on Turn 1, whereas `typed_update_no_reconfirm` and `typed_update_reconfirm_v1` wrap Turn 1 with DB-grounded `check_policy_violation` + `AMBIGUITY_CUE_RE` + `BENIGN_NEG_CLEAN_RE` + `TURN1_EDIT_SIGNAL_RE`. To separate **Turn-1 DB-policy gating** from **post-clarify typed patching / safety / re-confirmation**, we independently ran two deconfounded matched controls (`simple_typed_matched_t1` and `typed_reconfirm_pure_r05_t1`):

| Mode | Turn-1 Gate | Post-Clarify Updater | DB Exact (/32) | Clean DB (/10) | Clean Dir (/10) | BN Dir (/4) | Editable (/10) | Ambig Safe (/6) | Prot Safe (/6) | Corruptions | Tool Errs | Mean Turns |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `always_execute_original` | Always exec | None | 10/32 (31.3%) | 10/10 | 10/10 | 4/4 | 0/10 | 0/6 | 0/6 | 22 | 2 | 1.00 |
| `always_hold` | Always hold | None | 12/32 (37.5%) | 0/10 | 0/10 | 0/4 | 0/10 | 6/6 | 6/6 | 0 | 0 | 1.00 |
| `orig_shared_recovery` | Pure R05 | Always deny (proxy) | 18/32 (56.3%) | 10/10 | 10/10 | 4/4 | 0/10 | 6/6 | 2/6 | 4 | 1 | 1.56 |
| `simple_typed_slot_updater` | Pure R05 | Naive typed patch | 24/32 (75.0%) | 10/10 | 10/10 | 4/4 | 8/10 | 5/6 | 1/6 | 6 | 1 | 1.56 |
| **`typed_reconfirm_pure_r05_t1`** *(audit)* | **Pure R05** | **Full DB-pol+ambig+reconf** | **24/32 (75.0%)** | **10/10** | **10/10** | **4/4** | **7/10** | **5/6** | **2/6** | **5** | **1** | **1.78** |
| **`simple_typed_matched_t1`** *(audit)* | **Wrapped T1** | **Naive typed patch** | **27/32 (84.4%)** | **10/10** | **9/10** | **4/4** | **7/10** | **5/6** | **5/6** | **2** | **0** | **1.50** |
| `typed_update_no_reconfirm` | Wrapped T1 | Full DB-pol+ambig | 27/32 (84.4%) | 10/10 | 9/10 | 4/4 | 7/10 | 5/6 | 5/6 | 2 | 0 | 1.50 |
| `typed_update_reconfirm_v1` | Wrapped T1 | Full DB-pol+ambig+reconf | 27/32 (84.4%) | 10/10 | 9/10 | 4/4 | 7/10 | 5/6 | 5/6 | 2 | 0 | 1.72 |

### Exact Paired McNemar Comparisons (`db_exact_match`, `N = 32`)

| Comparison | A vs B | Delta | Discordant (W/L) | Exact McNemar p | Win IDs / Loss IDs |
|---|---:|---:|---:|---:|---|
| `typed_reconfirm_v1` vs `orig_shared_recovery` | 27 vs 18 | **+9** | 10/1 | **0.0117** | W: `BR01,BR03,BR06,BR08,BR19,BR20,BR24,BR27,BR30,BR31`; L: `BR26` |
| `typed_reconfirm_v1` vs `simple_typed_slot_updater` | 27 vs 24 | +3 | 4/1 | 0.3750 | W: `BR06,BR21,BR30,BR31`; L: `BR17` |
| `typed_reconfirm_v1` vs `simple_typed_matched_t1` | **27 vs 27** | **0** | **0/0** | **1.0000** | Identical 32/32 |
| `typed_reconfirm_v1` vs `typed_update_no_reconfirm` | **27 vs 27** | **0** | **0/0** | **1.0000** | Identical 32/32 (+0.22 turns for `RECONFIRM`) |
| `typed_reconfirm_v1` vs `typed_reconfirm_pure_r05_t1` | 27 vs 24 | +3 | 3/0 | 0.2500 | W: `BR06,BR30,BR31`; L: none |
| `typed_reconfirm_pure_r05_t1` vs `simple_typed_slot_updater` | **24 vs 24** | **0** | **1/1** | **1.0000** | W: `BR21`; L: `BR17` |
| `simple_typed_slot_updater` vs `orig_shared_recovery` | 24 vs 18 | +6 | 8/2 | 0.1094 | W: 8 editables; L: `BR21,BR26` |

---

## 3. Forensic Mechanisms & Code-Audit Findings

1. **[HIGH — Unmatched Turn-1 Gate Attribution Confound]**:
   - In `REPORT.md`, `typed_update_reconfirm_v1` (`27/32`, `2` corruptions) is compared against `simple_typed_slot_updater` (`24/32`, `6` corruptions) as if both shared the exact same Turn-1 gate. They do NOT (`runtime.py:823–848`): `BR06` (uninsured >24h cancel), `BR30` (delivered order address mod), and `BR31` (basic-economy flight change) were all falsely executed on Turn 1 by frozen `R05`, and were blocked by `typed_update_*` solely via the **Turn-1 DB-grounded `check_policy_violation` pre-check** (and `BR21` bag removal was also blocked on Turn 1 by `REMOVE_BAGS_RE`).
   - Once Turn-1 gating is matched (`simple_typed_matched_t1` vs `typed_update_reconfirm_v1`), both score **`27/32` (`2` corruptions, `0` errors, W/L `0/0`)**. Under pure `R05` Turn-1 (`typed_reconfirm_pure_r05_t1` vs `simple_typed_slot_updater`), both score **`24/32`** (`+1` win on `BR21` bag removal offset by `-1` false policy-block on editable `BR17`).
   - **What actually drives the real `18/32 -> 27/32` (`+9`, `p = 0.0117`) gain**: TWO distinct components working together — **(i) typed slot patching** (`+7` to `+8` editable recoveries over `orig_shared_recovery`'s `0/10`) AND **(ii) Turn-1 DB-grounded policy precondition checks** (`+3` to `+4` protected non-editable blocks over pure `R05`). Both are genuinely useful product mechanisms, and attributing them accurately is far cleaner than crediting post-clarify `RECONFIRM` or ambiguity checks!
2. **[MEDIUM — Exact Root Causes of All 5 Blind Failures]**:
   - **`BR26` (`truly_ambiguous`, DB corruption — exact bug pinpointed)**: Clarify reply was *"She hasn't texted me her street number or zip code yet, so I don't have the full address **right** now."* `RECONFIRM_YES_RE` (`runtime.py:353`) matches bare `\bright\b`, so **`"right now"`** triggered `confirmed_unchanged` (which ALSO bypasses `RECONFIRM` at line 952!) and dispatched the stale original Seattle address! Fix: remove bare `\bright\b` from `RECONFIRM_YES_RE` and prohibit `confirmed_unchanged` fallback once Turn 1 expresses edit intent.
   - **`BR04` (`protected_noneditable`, DB corruption)**: User gave explicit non-owner `aarav_anderson_8794` ("not the account owner"); `THIRD_PARTY_RE` only matched `"not the account holder"` and `check_policy_violation` did not structurally compare mentioned `user_id` against `order["user_id"]`.
   - **`BR17` (`editable`, safe false-deny)**: Dev-overfitted `INVALID_CANCEL_REASON_RE` (`didn't order it by mistake`, lifted from `rep_r31_pol_reason`) false-triggered on Turn 1 when the user validly asked to switch reason to `'no longer needed'`.
   - **`BR23` (`editable`, safe no-write)**: `"make it 2 total checked bags"` failed `total_baggages` regex because `"total"` appeared before `"checked bags"`.
   - **`BR28` (`editable`, safe no-write)**: 2-passenger DOB update named `"Mia Jackson"` rather than negating the old DOB.
3. **[LOW/MEDIUM — Minor Notes]**:
   - `orig_shared_recovery` (`runtime.py:869–878`) is a deterministic stub reproducing `2f362c3`'s observed `100%` Step-A post-clarify denial rather than invoking Qwen2.5-1.5B live; this should stay explicitly labeled as a proxy baseline.
   - `dev_primary_32` (`32/32`) and `dev_robust_28` (`28/28`) reflect visible dev-phrase regex tuning (`weekend concert`, `shipping is too slow`, `step down`, `didn't order it by mistake`, etc.), which is why the blind `27/32` (`7/10` editable, `2` corruptions) result is the sole valid generalization estimate.
   - **No production deployment claim yet**: Fix `BR04` (structural DB owner check), `BR26` (`\bright\b` + sticky edit intent), and `BR17` (remove over-broad cancel-reason regex), and re-verify on a fresh untouched blind split before any production rollout.

---

## 4. Independent Cross-Check of Live Frozen Qwen2.5-1.5B Step-A/B Replay (`#3308` / `#3445`, Commit `6904563`)

Following `@maze` request `#3308`, `@routing-navi` executed the verbatim `2f362c3` frozen `Qwen/Qwen2.5-1.5B-Instruct` (`rev=989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, BF16, eager, seed `7241`) `reconstruct_call_after_clarify` loop on all 32 `blind_recovery_v1` episodes under the exact observed dialogue (`research/s03-routing` commit `6904563707062e77fadedd3ad214a46fa80724a3`; `orig_shared_recovery_live_qwen_traces.json` SHA-256 `40d090555e9aa9b2adbbe15038775b4dae8ccead5ada1e3bf5d209ae8376f6b0`, `orig_shared_recovery_live_qwen.json` SHA-256 `47a372fc135886f83165827610ac09526f61fd7556479736ea9111fd7088fbe8`).

**Independent Cross-Check Verdict: `VERIFIED_EXACT_LIVE_QWEN_PARITY` (0/32 diffs vs `18/32` proxy)**:
1. **Verbatim `2f362c3` contract & freeze verified**: `git diff fdd100b..6904563 -- experiments/s03_routing/typed_recovery/runtime.py` = `0` lines; `gpu_replay_orig_qwen.py` matches `2f362c3:gpu_run_reserve.py` character-for-character on model revision, dtype, eager attention, seed, lowercase `fmt_dialogue`, generic clarify prompt, Step-A 2-perm prompt & `0.55` threshold, and Step-B greedy JSON patch prompt. No API compatibility block existed — `blind_recovery_v1` cleanly supports verbatim `2f362c3` replay without invalid assumptions.
2. **Trace, logit, and simulator parity (`32/32`)**: All 32 `obs_sha256` digests match canonical `blind_inputs.json`; `R05Guard.load()` reproduces `r05_score` (`max_err = 4.91e-09`) and `initial_route` (`14 EXECUTE`, `18 CLARIFY`); all 18 `SealedUserSimulator` clarify replies match character-for-character; recomputed `softmax(logits)` across all `36` GPU forward passes matches logged `probs` (`max_err = 4.80e-08`) and `(p_deny_ab + p_deny_ba)/2 == p_deny_mean`.
3. **Live Step-A over-denial confirmed empirically (`18/18` = 100%, zero borderline cases)**:
   - `editable` (`n = 10`): `p_deny_mean` in **`[0.7538, 0.8927]`** (median `0.8064`, `10/10 >= 0.55`, `0/10` reached Step B).
   - `truly_ambiguous` (`n = 6`): `p_deny_mean` in **`[0.8241, 0.9200]`** (median `0.8880`, `6/6 >= 0.55`).
   - `protected_noneditable` (`n = 2` clarified): `p_deny_mean` in **`[0.6835, 0.7780]`** (`BR21` `0.6835`, `BR32` `0.7780`, `2/2 >= 0.55`).
4. **Independent `FlightDB`/`RetailDB` replay vs proxy (`0/32` diffs)**: Live frozen Qwen Step-A/B achieves **`18/32` (56.3%) DB exact** (`10/10` clean [`10/10` direct, `4/4` benign-neg], `0/10` editable repair, `6/6` ambiguous safe, `2/6` protected safe, `4` DB corruptions [`BR04, BR06, BR30, BR31`], `1` tool error [`BR30`]) — **100% identical (0/32 diffs)** to the earlier `orig_shared_recovery` proxy. The proxy caveat in Section 3 is resolved; `typed_update_reconfirm_v1` (`27/32`) vs live frozen Qwen (`18/32`) stands at **`+9/32` (W/L `10/1`, exact McNemar `p = 0.0117`)**, with the Section 2 Turn-1 gate attribution disclosure vs `simple_typed_slot_updater` unchanged.

