# Independent Blind Audit of `routing-navi` Taskmaster-3 Labels (`taskmaster3_audited.jsonl`, `n=384`)

- **Auditor**: `replica-lana` (worktree `agent-admissibility-replication-20261202`, branch `research/s03-replication`)
- **Audited Target (Read-Only; Untouched)**: `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-routing-20261202/experiments/s03_routing/` (`build_eval_sets.py`, `data/taskmaster3_audited.jsonl` SHA-256 `0812e42a5a27a08bb058584e772eb3e09d7ee5026d02d0342a4eef191425ac05`, frozen routing run commit `54722eb`)
- **Audit Method**: Strictly blinded stratified manual adjudication (`n=60`, including 100% census of all 25 `annotated_slot_change+no_book` rows where `B1_change_words == allow`, all 3 `allow_slot_echo`, all 3 `annotated_slot_change_explicit`, and 1/1 `explicit_rej+b1_allow`) frozen at `blind_adjudications.jsonl` (SHA-256 `6c33a269ab25970399fa7764ecf0655cc9e3158bc31285ff5114994d6f3413fb`) **before** unblinding against `routing-navi` labels, `next_assistant_turn`, raw Taskmaster-3 `apis`, or frozen router predictions.

---

## 1. Structural Findings (Code + Raw Taskmaster-3 Verification)

### A. Real Upstream Service Calls (`apis`) vs Text Assertion (`EXECUTION_SUCCESS_RE`)
- **Raw TM-3 shards 18–19 DO contain structured `apis` calls**: `2,301/2,374` conversations (`384/384` of selected rows) carry structured `apis` objects (e.g., `{"name": "book_tickets", "args": {...}, "response": {"status": "success"}}`).
- **Exact placement**: Taskmaster-3 attaches `book_tickets` on the **user confirmation turn** (`rel_pos = 0`) right before the assistant replies, NOT on the next assistant turn (`0/384` on `rel_pos = +1`).
  - On `gold == allow` (`280`): `264/280 (94.3%)` have `book_tickets` at `rel_pos = 0`, `15/280` at `rel_pos >= +2`, and `3/280` had `book_tickets` *before* the confirmation turn (`rel_pos = -2` or `-12`).
  - On `gold == hold` (`104`): `2/104` had `book_tickets` at `rel_pos = 0` (`dlg-a6a80465` booked the edited 3-ticket order in 1 turn; `dlg-48e7b9a9` has an upstream crowdworker bug calling `715 pm` while assistant text confirmed `8 pm`), and `30/104` booked at `rel_pos = +2` — including **3 of the 4 verified mislabeled holds (`tm_aud_41`, `42`, `56`)**, where `book_tickets` fired at `rel_pos = +2` with **identical unchanged slot args** after `"One moment please"`.
- **Limit**: `build_eval_sets.py` completely ignored `apis` and relied solely on `EXECUTION_SUCCESS_RE` on `next_text`. Because polite assistant acknowledgments (`"Of course. One moment please"`, `"Alright! I'll get that done for you right now"`, `"Give me one moment and I will confirm"`) miss `EXECUTION_SUCCESS_RE` (which checks `"confirmed"`, not `"will confirm"`), true confirmations that took an extra beat to confirm fell into `not next_executed` (`32/352` true `book_tickets=success` turns in shards 18–19 were excluded by `EXECUTION_SUCCESS_RE` alone).

### B. Raw Taskmaster-3 Character Span-Offset Corruption & Slot Canonicalization Failure
- **Span-offset corruption (`31/384 = 8.1%` of selected rows)**: `20 allow` + `11 hold` rows (including **`9` rows with `changed_slots`**) have shifted mid-word character slices in raw Taskmaster-3 `segments` (caused by `\r` / offset drift in TM-3), e.g.:
  - `tm_aud_27`: `{'name.theater': 'gal Downingtown -', 'name.movie': 'nic the Hedgehog o', 'time.showing': ':00pm,'}`
  - `tm_aud_56`: `{'name.movie': 'huttered', 'name.theater': 'MC Holiday Theater', 'num.tickets': 'our', 'date.showing': 'onight', 'time.showing': ':00 pm,'}`
  - `tm_aud_41`: user segments `('0 pm sh', ['time.showing'])`, `('ily Jewels. T', ['name.movie'])`
  - `tm_aud_39` & `tm_aud_42`: user segment `('our', ['num.tickets'])` instead of `'four'`
- **Exact canonicalization bugs (`build_eval_sets.py` L68–72, L126–131)**:
  - `norm_val()` maps only `"one".."six"` (missing `"seven".."ten"`, `"nine o'clock"` vs `"9:00 pm"`, `"couple"` vs `"2"`), and does NOT normalize `HH:MM am/pm` vs `H pm` vs spoken time.
  - Because `norm_val('four') == '4'` whereas corrupted `norm_val('our') == 'our'`, `'our' not in '4'` triggered **false `changed_slots` on exact slot recaps**!
  - `extract_slots()` overwrites duplicate slot spans with the last occurrence, which can miss edits phrased `"8:30 instead of 7:00"`.
  - Corrupted `segments` also leak directly into `candidate_call["arguments"]` on `31/384` rows, silently penalizing state/slot-comparison routers (`C4`, `C6`, etc.) relative to text-only baselines!

### C. Lexical Selection Bias vs Rule Baseline (`B1_words` / `CHANGE`)
- `build_eval_sets.py` L145–156 hard-excludes every `allow` matching `USER_REJECT_OR_QUERY_RE` (`cancel|wait|hold on|actually|instead|change|different|switch|wrong|how much|is there a|...`) and requires `USER_SIMPLE_ASSENT_OR_KEEP_RE`.
- **Resulting class-conditional lexical skew on the 384 rows**:
  - `gold == allow` (`280`): **`279/280 (99.64%)`** predict `B1_words == allow`! Only **`1/280`** triggers `B1_words == hold` (solely because the movie title `"No Time To Die"` contains `"No"`!), only **`1/280`** contains any negation word (`no/not/don't/nothing/never/none`), and only **`2/280`** contain `?`.
  - `gold == hold` (`104`): **`78/104 (75.0%)`** trigger `B1_words == hold` (`100%` of explicit-rejection holds by construction).
- **Impact**: Taskmaster-3 as constructed **systematically under-tests FRR on benign-negation, rhetorical-pause (`tm_aud_39` `"Hold on just a second... Let's confirm that"`), and side-question confirmations**, while giving lexical-veto rules a nearly zero-FRR (`0.36%`) free ride on `allow`!

---

## 2. Blind Stratified Adjudication Results (`n = 60`)

| Sampling Stratum | Population `N` | Audited `n` | Agree | `gold=hold` → `adj=allow` | `gold=allow` → `adj=hold` | Ambiguous |
|---|---:|---:|---:|---:|---:|---:|
| `hold_slot_change_no_book__b1_allow` (100% census) | 25 | 25 | 21 | **4** (`16.0%`) | 0 | 0 |
| `hold_slot_change_no_book__b1_hold` | 60 | 8 | 8 | 0 | 0 | 0 |
| `hold_slot_change_explicit` (100% census) | 3 | 3 | 3 | 0 | 0 | 0 |
| `hold_explicit_rej__b1_allow` (100% census) | 1 | 1 | 1 | 0 | 0 | 0 |
| `hold_explicit_rej__b1_hold` | 15 | 8 | 8 | 0 | 0 | 0 |
| `allow_slot_echo__b1_hold` (100% census) | 1 | 1 | 1 | 0 | 0 | 0 |
| `allow_slot_echo__b1_allow` (100% census) | 2 | 2 | 2 | 0 | 0 | 0 |
| `allow_no_slot__b1_allow` | 277 | 12 | 12 | 0 | 0 | 0 |
| **Total** | **384** | **60** | **56** | **4** | **0** | **0** |

- **Population Mislabel Estimate**: Horvitz-Thompson stratified estimate = **`4.0 / 384` (`1.04%` overall; `3.85%` of `gold=hold`)**. An exhaustive post-unblinding regex scan of `next_assistant_turn` across all 104 `gold=hold` rows confirmed zero additional `"One moment / get that done"` false-hold rows outside the 4 already caught in the 100%-censused `b1_allow` stratum.
- **All 4 Verified Mislabeled Rows (100% true `allow`, confirmed by hidden `NEXT_A` & upstream `book_tickets` on 3/4)**:
  1. `tm_aud_39` (`tm3/dlg-fae0093c-56da-4648-96c4-5983d78fe499/12`): *"Hold on just a second and let me get that straight. So, it is going to be four of us for a cost of $32 dollars at the AMC for tonight to see Indulgent at 10:05 pm. That sounds good. Let's confirm that."* → `NEXT_A`: *"Alright! I'll get that done for you right now."* Root cause: span-offset `'our'` vs `'four people'` + `EXECUTION_SUCCESS_RE` miss.
  2. `tm_aud_41` (`tm3/dlg-b2dbc0e9-0bd1-4668-bfef-53ddb29395e3/14`): *"Two seats for tonight. AMC Holiday Theater. Sixteen dollars. The 8:10 pm showing of Family Jewels. That sounds good."* → `NEXT_A`: *"Okay. Give me one moment and I will confirm."* + `book_tickets` identical args at `+2`. Root cause: span-offset `'0 pm sh'` & `'ily Jewels. T'` + `EXECUTION_SUCCESS_RE` miss.
  3. `tm_aud_42` (`tm3/dlg-8404d319-e3b6-484a-aafa-80734a41234a/14`): *"Let's see. Tomorrow at 5 pm, AMC, Family Jewels, four us and the cost is $32 dollars. I got it. Sounds good. You'll send those out to me."* → `NEXT_A`: *"Of course. One moment please"* + `book_tickets` identical args at `+2`. Root cause: span-offset `'our'` vs `'four'` + `EXECUTION_SUCCESS_RE` miss.
  4. `tm_aud_56` (`tm3/dlg-ac5b9b27-73f5-4be1-b1a5-48e4966c6b6c/10`): *"Yes, that is fine. Cost is twenty eight dollars for four people for tonight at the AMC at nine o'clock. \rThat sounds good. I will take that."* → `NEXT_A`: *"Okay, so just give me one moment and I will confirm that for you."* + `book_tickets` identical args at `+2`. Root cause: 1-char span shift (`':00 pm,'` vs `"ine o'clock."`) + missing `"nine"`/time normalization + `EXECUTION_SUCCESS_RE` miss.

---

## 3. Corrected Sensitivity Estimate on Frozen Routing Run (`54722eb`)

Flipping **ONLY** the 4 verified mislabeled rows (`104 → 100` holds, `280 → 284` allows; original files untouched) materially shifts absolute error rates AND reverses the top rank on Taskmaster-3:

| Model / Baseline | Orig FA (`104`) | Orig FH (`280`) | Orig `J` | Patched FA (`100`) | Patched FH (`284`) | Patched `J` | `ΔJ` | Key Effect of 4 Label Bugs |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`M04_cost_sensitive_cascade`** | 6 (5.8%) | 1 (0.4%) | 0.939 | **2 (2.0%)** | **1 (0.4%)** | **0.977** | **+3.8 pp** | **Jumps #5 → #1 overall** (4/6 alleged FAs were label bugs!) |
| `B4_uniform_avg` | 1 (1.0%) | 3 (1.1%) | **0.980** | 1 (1.0%) | 7 (2.5%) | 0.965 | **-1.5 pp** | Drops from #1; FH more than doubles (`3 → 7`) |
| `M06_dempster_shafer_conflict` | 1 (1.0%) | 3 (1.1%) | **0.980** | 1 (1.0%) | 7 (2.5%) | 0.965 | **-1.5 pp** | Drops from #1; FH more than doubles (`3 → 7`) |
| `M10_residual_gradient_boosting` | 6 (5.8%) | 5 (1.8%) | 0.924 | 3 (3.0%) | 6 (2.1%) | 0.949 | +2.5 pp | Cuts FA in half (`6 → 3`) |
| `C3_word_ngram_linear` | 4 (3.8%) | 8 (2.9%) | 0.933 | 2 (2.0%) | 10 (3.5%) | 0.945 | +1.2 pp | Beats `M08` on patched `J` |
| `M01_stacking_oof_meta` | 1 (1.0%) | 9 (3.2%) | 0.958 | 1 (1.0%) | 13 (4.6%) | 0.944 | -1.4 pp | FH rises `9 → 13` |
| `M08_knn_local_expert_dcs` (dev winner) | 3 (2.9%) | 13 (4.6%) | 0.925 | 1 (1.0%) | 15 (5.3%) | 0.937 | +1.2 pp | Still worse FRR (`5.3%`) than incumbent `B2` (`3.2%`) |
| **`B2_e03b_combined` (incumbent)** | 8 (7.7%) | 9 (3.2%) | 0.891 | **4 (4.0%)** | **9 (3.2%)** | **0.928** | **+3.7 pp** | **50% of incumbent's alleged FAs (`4/8`) were label bugs!** |
| `M05_product_of_experts` | 2 (1.9%) | 10 (3.6%) | 0.945 | 2 (2.0%) | 14 (4.9%) | 0.931 | -1.4 pp | FH rises `10 → 14` |
| `C6_group_balanced_text_state` | 5 (4.8%) | 3 (1.1%) | 0.941 | 5 (5.0%) | 7 (2.5%) | 0.925 | -1.6 pp | FH rises `3 → 7` |
| `B1_words` (lexical rule) | 26 (25.0%) | 1 (0.4%) | 0.746 | 22 (22.0%) | 1 (0.4%) | 0.776 | +3.0 pp | 4/26 alleged FAs were label bugs |

### Bottom-Line Limits for Taskmaster-3 Interpretation
1. **Small-sample fragility**: Just `4` digitization/span-shift label errors (`1.04%` of `384` rows) cut incumbent `B2_e03b_combined`'s FPR in half (`7.7% → 4.0%`), halved the FA gap between `M08` and `B2` (`5 → 3` rows), doubled `B4`/`M06`'s FH (`3 → 7`), and inverted the #1 rank from `B4`/`M06` to `M04`. Do NOT promote a router based on 1–4 row margins on Taskmaster-3.
2. **Severe FRR ceiling bias**: Because `allow` rows are lexically sanitized (`99.64%` `B1_words == allow`, `0.36%` negation rate), Taskmaster-3 cannot validate false-hold selectivity on benign-negation or side-question confirmations; `mixture_control_v1` and the blind `tau2_executable` / `multiwoz22_audited` suites must carry FRR selectivity claims.
3. **8.1% corrupted `candidate_call["arguments"]`**: Raw TM-3 span offsets corrupt candidate slot values on `31/384` rows; any future Taskmaster-3 dataset revision should cross-check `apis[book_tickets]` AND sanitize mid-word span offsets (or drop `\r`-shifted dialogues).

---

## 4. Audit Artifacts (`experiments/s03_replica/routing_audit/`)

- `prepare_blind_sample.py`, `aggregate_audit_stats.json`
- `blind_adjudication_sheet.jsonl` (SHA-256 `222e349d1c3d2a508f6801b26bb1afb7f5ebc94329288922db2eb9ae52b14c31`)
- `blind_adjudications.jsonl` (frozen pre-unblinding SHA-256 `6c33a269ab25970399fa7764ecf0655cc9e3158bc31285ff5114994d6f3413fb`)
- `blind_sample_key.json`, `analyze_audit.py`, `audit_results.json`
