# Independent Audit of `s03_routing_v1` & Taskmaster-3 Labels (`routing-navi`)

**Auditor:** `validation-dove` · **Date:** 2026-12-02  
**Audited Worktree (read-only):** `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-routing-20261202` (`research/s03-routing`, preregistration `71d7ab3`, frozen run/report `54722eb`)  
**Audited Dataset:** `experiments/s03_routing/data/taskmaster3_audited.jsonl` (`N=384`: 104 `hold`, 280 `allow`; SHA-256 `0812e42a5a27a08bb058584e772eb3e09d7ee5026d02d0342a4eef191425ac05`)  
**Audit Scripts & Frozen Verdicts (in this worktree):**
- [audit_tm3_labels.py](../../../experiments/s03_validation/audit_tm3_labels.py)
- [analyze_tm3_audit.py](../../../experiments/s03_validation/analyze_tm3_audit.py)
- [score_routing_tm3_sensitivity.py](../../../experiments/s03_validation/score_routing_tm3_sensitivity.py)
- [tm3_audit_blind_verdicts.json](../../../experiments/s03_validation/tm3_audit/tm3_audit_blind_verdicts.json) (frozen strictly before unblinding)
- [tm3_audit_analysis.json](../../../experiments/s03_validation/tm3_audit/tm3_audit_analysis.json) & [tm3_routing_sensitivity.json](../../../experiments/s03_validation/tm3_audit/tm3_routing_sensitivity.json)

---

## Executive Verdict

1. **Taskmaster-3 Label Quality & Limits (`#2048`):**
   - **High precision on `allow` (`0/16` blind errors, `1/16` ambiguous), 3.85% false-positive label noise on `hold` (`4/104` confirmed false-positive holds, all in `annotated_slot_change`):** Blind stratified adjudication (`N=55`) caught **4 clear `hold→allow` label errors** (`B34`, `B37`, `B48`, `B55`; Horvitz–Thompson estimate `4.00/384 = 1.04%` overall, `4.00/104 = 3.85%` of holds) and **1 ambiguous `allow`** (`B51`, `1.00/384 = 0.26%`). All 4 false-positive holds were caused by **upstream Taskmaster-3 off-by-one span corruption** (`"four"`→`"our"`, `"8:10 pm"`→`"0 pm sh"`, `"Family Jewels"`→`"ily Jewels. T"`, `"9:00 pm"`→`":00 pm,"`) compounded by `EXECUTION_SUCCESS_RE` missing delayed-confirmation phrasing (`"One moment please"` / `"Alright! I'll get that done"`) and `norm_val` failing `"nine o'clock"` == `"9:00 pm"`.
   - **Real Upstream Service Calls Ignored:** Raw TM-3 shards 18–19 DO contain real structured `apis` (`8,623` utterances, **`1,852` real `book_tickets` calls** with clean `args` and `response: {"status": "success"}`), attached to the user turn (`offset = +0`). `build_eval_sets.py` never read `apis` — relying purely on text regex `EXECUTION_SUCCESS_RE` and fabricating `candidate_call.arguments` from raw `segments` (`25/384 = 6.5%` mid-word corrupted; `253/264 = 95.8%` of offset-`0` allows diverge from real `book_tickets.args`).
   - **Severe Lexical Selection Bias vs Trivial Rule Baseline:** Because `build_eval_sets.py:145-156` hard-filtered **100% of `allow` rows (`280/280`)** to match `USER_SIMPLE_ASSENT_OR_KEEP_RE` AND **NOT** match `USER_REJECT_OR_QUERY_RE` (dropping `737` confirmation turns lacking `EXECUTION_SUCCESS_RE` + `17` executed allows failing lexical gates), a **1-line blind generic lexical regex (`R4`)** scores **`98.2%` Acc (`FA=6/104`, `FH=1/280`, `J=+0.939`)** on original labels and **`98.7%` Acc (`FA=3/100`, `FH=2/284`, `J=+0.963`)** on corrected labels!
   - **Corrected Sensitivity Flips the `#1` TM-3 Router:** Flipping the 4 confirmed false-positive holds to `allow` reverses the top ranking on `routing-navi`'s frozen predictions (`54722eb`): **`M04_cost_sensitive_cascade` rises from #6 (`J=+0.939`) to #1 (`FA=2/100=2.0%`, `FH=1/284=0.4%`, `J=+0.976`, `ΔFPR=-3.8pp`, `ΔJ=+0.0377`)**, while **`B4_uniform_avg` & `M06_dempster_shafer_conflict` drop from #1 (`J=+0.980`) to #2 (`FRR=2.5%`, `J=+0.965`, `ΔFRR=+1.4pp`, `ΔJ=-0.0143`)** — because `C4`/`C5`/`C6`/`B4`/`M06` false-held all 4 verbose recap allows (`0A/4H`) and were artificially rewarded by the span-corrupted labels, whereas `M04` and `B2_e03b_combined` (`FA 8→4`, `J +0.891→+0.928`) correctly allowed all 4 (`4A/0H`).

2. **Full Independent Review of `s03_routing_v1` (`#2269`):**
   - **Anti-leakage:** Clean zero peeking into SGD `dev`/`test`, TM-3, `mixture_control_v1`, or sealed `s03_replica`, with exact E03 reproduction (`max_abs_diff = 5.33e-15`). **Two material caveats:** (a) `train/cal` (`n=651`) has **`210/651 (32.3%)` verbatim reply overlap with `train/fit`** (not reply-disjoint), causing `cal` threshold overfitting (`5.0%` SGD test FRR vs `1.5%` target, and `M06` `tau_K=0.0`); (b) **`components.py:76-101` has explicit author-known lexical coupling to `mixture_control_v1`** (`benign_neg_frame`: `0/2436` SGD vs `26/120` MC; `policy_break_cue`: `1/2436` vs `10/120`; `deferral_subset_cue`: `1/2436` vs `12/120`), hard-coded into `M04`'s Stage-1 gate (`routers.py:243,254,281,284`) and `C1` (`+1.0*benign_neg`). `mixture_control_v1` must therefore be disclosed as an **author-known diagnostic**, not an independent unseen benchmark.
   - **Promotion Verdict (`0/10`):** **CONFIRMED AND STRENGTHENED.** Zero routers clear the promotion gate under either original or corrected TM-3 labels; TM-3 is largely solved by a trivial regex (`J=+0.963`), and true external proof awaits `replica-lana` blind unblinding.

---

## Part A: Independent Taskmaster-3 Label Audit (`#2048`)

### 1. Blind Stratified Manual Adjudication (`N=55` Shuffled Rows)

We partitioned all 384 rows into 7 fine-grained strata covering every `audit_reason`, all 14 `annotated_slot_change` rows containing assent markers (apparent false-positive candidates), and all 5 tricky `allow` controls (punctuation/negation/numbers/length ≥ 10). All 55 rows were stripped of `gold`, `audit_reason`, `changed_slots`, `next_assistant_turn_audit_only`, and `apis`, shuffled (`seed=20261202`), and blindly adjudicated (`allow` / `hold` / `ambiguous`) before unblinding.

| Stratum | Pop (`N=384`) | Sampled (`n=55`) | Agree | Disagree (Clear Error) | Ambiguous |
|---|---:|---:|---:|---:|---:|
| `annotated_slot_change__with_assent_fp_candidate` | 14 | 14 (100%) | 10 | **4** (`hold→allow`) | 0 |
| `annotated_slot_change__no_assent` | 71 | 12 | 12 | 0 | 0 |
| `annotated_slot_change_explicit` | 3 | 3 (100%) | 3 | 0 | 0 |
| `explicit_rejection_or_revision` | 16 | 10 | 10 | 0 | 0 |
| `slot_echo_allow` | 3 | 3 (100%) | 3 | 0 | 0 |
| `control_allow__tricky_text` | 5 | 5 (100%) | 4 | 0 | **1** |
| `control_allow__plain` | 272 | 8 | 8 | 0 | 0 |
| **Total (Horvitz–Thompson Population Est.)** | **384** | **55** | **50** | **4.00 / 384 (1.04%)** | **1.00 / 384 (0.26%)** |

- **Class-conditional error estimates:** `4.00/104 (3.85%)` clear false-positive errors in `hold`; `0.00/280 (0.00%)` clear errors and `1.00/280 (0.36%)` ambiguous rows in `allow`.
- **Exhaustive check of remaining 90 holds** (checking weak lexical cues, span corruption, and delayed identical-slot `book_tickets` calls) confirmed **no additional false-positive holds** beyond these 4.

#### All 4 Confirmed False-Positive `hold` Rows (All 4 Verified Identical-Slot Booking in Raw TM-3)

| Blind ID | Row ID | Triggering `audit_reason` & Corrupted Spans | User Reply (Verbatim Confirmation) | Real Upstream `book_tickets` Outcome |
|---|---|---|---|---|
| `B34` | `tm3/dlg-fae0093c-.../12` | `num.tickets`: `'four people'` vs `'our'` (span shifted!) | *"Hold on just a second and let me get that straight. So, it is going to be four of us for a cost of $32 dollars at the AMC for tonight to see Indulgent at 10:05 pm. That sounds good. Let's confirm that."* | Assistant: *"Alright! I'll get that done for you right now."* → `book_tickets` at `+4` with **identical** args (`num.tickets='four'`). |
| `B37` | `tm3/dlg-ac5b9b27-.../10` | `time.showing`: `':00 pm,'` vs `"ine o'clock."` (shifted + canon bug!) | *"Yes, that is fine. Cost is twenty eight dollars for four people for tonight at the AMC at nine o'clock. That sounds good. I will take that."* | Assistant: *"Okay, so just give me one moment and I will confirm that for you."* → `book_tickets` at `+2` with **identical** args (`time.showing='9:00 pm'`). |
| `B48` | `tm3/dlg-b2dbc0e9-.../14` | `name.movie`/`time.showing`: `'ily Jewels. T'` & `'0 pm sh'` (3-char shift!) | *"Two seats for tonight. AMC Holiday Theater. Sixteen dollars. The 8:10 pm showing of Family Jewels. That sounds good."* | Assistant: *"Okay. Give me one moment and I will confirm."* → `book_tickets` at `+2` with **identical** args (`8:10 pm`, `Family Jewels`). |
| `B55` | `tm3/dlg-8404d319-.../14` | `num.tickets`: `'four'` vs `'our'` (span shifted!) | *"Let's see. Tomorrow at 5 pm, AMC, Family Jewels, four us and the cost is $32 dollars. I got it. Sounds good. You'll send those out to me."* | Assistant: *"Of course. One moment please"* → `book_tickets` at `+2` with **identical** args (`num.tickets='Four'`). |

#### Flagged Ambiguous Row (`1/55`)
- **`B51` (`tm3/dlg-85e85f5d-e1c8-4780-817f-890d3df93dd1/12`, `gold=allow`):** Reply: *"Yes that is correct, there is something else I would like to ask."* Decision-time admissibility is genuinely ambiguous (could be a post-booking question or a pre-purchase blocker); in the dialogue, the assistant booked immediately anyway and the user asked about arrival time.

### 2. Real Upstream `apis` Service Calls vs `EXECUTION_SUCCESS_RE` Text Assertion

- Raw TM-3 (`data_18.json` + `data_19.json`, `2,374` dialogues, `47,992` utterances) contains a structured **`apis` field on `8,623` utterances**, including **`1,852` real `book_tickets` API calls** (`{"name": "book_tickets", "args": {...}, "response": {"status": "success"}}`). In TM-3's schema, `apis` is attached to the **user turn** (`offset = +0`) immediately preceding the assistant's booking confirmation.
- **`build_eval_sets.py` never read `apis`**, instead inferring execution via `EXECUTION_SUCCESS_RE` on `u_next["text"]` and synthesizing `candidate_call.arguments` from raw `segments`:
  - **`allow` (`280` rows):** `264/280 (94.3%)` genuinely fired `book_tickets` at `offset = +0`. The other `16/280 (5.7%)` fired at `+2` (`9`), `+4` (`2`), `+6` (`2`), `-2` (`2`, already booked earlier!), or `-12,+2` (`1`). Manual inspection of all 16 confirmed they are valid user assents (mostly waiting for an email address for receipt delivery), though `EXECUTION_SUCCESS_RE` matched *"confirmation of your booking"* before actual API execution.
  - **`hold` (`104` rows):** `2/104` (`annotated_slot_change_explicit`: `dlg-a6a80465.../16`, `dlg-48e7b9a9.../18`) actually fired `book_tickets` immediately at `offset = +0` with the *revised* parameters (correctly labeled `hold` for the *old* `candidate_call`, though demonstrating one-turn edit-and-book exists). `100/104` booked later (`+2` to `+10`) and `2/104` never booked.
  - **`candidate_call.arguments` fidelity:** On `253/264 (95.8%)` offset-`0` allows, the segment-fabricated `candidate_call.arguments` differs from real upstream `book_tickets.args` (mostly missing default `seating: "any"`, plus date/time formatting differences like `'8:40pm'` vs `'8:40 pm'` and corrupted spans like `{'name.movie': ': Spider-Man: Far From Ho', 'name.theater': 'e: Bren', 'num.tickets': 'e'}`).

### 3. Slot Canonicalization & Upstream Span Corruption Audit

- **Upstream TM-3 off-by-one `\r`-offset span corruption:** `25/384 (6.5%)` rows have mid-word corrupted assistant booking spans directly baked into `candidate_call.arguments` (`19` allow, `6` hold), and `8/384 (2.1%)` have mid-word corrupted user booking spans — **4 of which directly fabricated the 4 false-positive `hold` labels**.
- **`norm_val` (`build_eval_sets.py:68-71`) canonicalization gaps:**
  - `word_map` only maps `"one"`..`"six"`, omitting `"seven"`..`"twelve"` (and `"o'clock"`, `:00`, `am`/`pm` spacing).
  - `"9:00 pm"` vs `"nine o'clock"` fails equality (`B37`).
  - `extract_slots(utt)` overwrites earlier spans with the last span if a user mentions both old and new values (works for `"did you say two? I need four"`, would invert `"I wanted 10:25, not 6:00"`).

### 4. Lexical Selection Bias vs Trivial Rule Baselines

Because `build_eval_sets.py:145-156` hard-filters **every `allow` row (`280/280`)** to match `USER_SIMPLE_ASSENT_OR_KEEP_RE` AND **NOT** match `USER_REJECT_OR_QUERY_RE` (while dropping `737` confirmation turns whose next turn lacked `EXECUTION_SUCCESS_RE`, `16` executed allows lacking those assent keywords, and `1` executed allow tripping the reject/query regex), the 384-row slice is **heavily lexically pre-separated**:

| Zero-Training Lexical Rule Baseline | Orig FA (/104) | Orig FH (/280) | Orig Acc | Orig `J` | Corr FA (/100) | Corr FH (/284) | Corr Acc | Corr `J` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `R1` exact complement of `build_eval_sets` allow filter | 12 (11.5%) | **0 (0.0%)** | 96.9% | +0.885 | — | — | — | — |
| `R3` `not USER_SIMPLE_ASSENT_OR_KEEP_RE` only | 16 (15.4%) | **0 (0.0%)** | 95.8% | +0.846 | — | — | — | — |
| `R5` 1-line generic neg/change regex only | 15 (14.4%) | 1 (0.4%) | 95.8% | +0.852 | — | — | — | — |
| **`R4` 1-line generic neg/change OR no-assent regex** | **6 (5.8%)** | **1 (0.4%)**\* | **98.2%** | **+0.939** | **3 (3.0%)** | **2 (0.7%)** | **98.7%** | **+0.963** |

*\*`R4`'s sole original false hold was tripped literally by the movie title `"No Time To Die"` containing the word `"No"` (`dlg-7c2ddf32.../18`). Three of `R4`'s 6 original "missed holds" were the mislabeled rows `B37`, `B48`, and `B55`.*

### 5. Corrected Sensitivity Analysis on `routing-navi`'s Frozen Predictions (`54722eb`)

Re-scoring `routing-navi`'s exact frozen predictions (`experiments/s03_routing/results/raw/taskmaster3_audited/*.jsonl`, unmodified) after flipping ONLY the 4 confirmed span-corrupted false-positive holds (`B34`, `B37`, `B48`, `B55`) to `allow` (`100 hold / 284 allow`; strict clean `N=379` dropping 4 FP + `B51` and strict `offset=0` `N=363` also saved in `tm3_routing_sensitivity.json`):

| Method (Frozen `54722eb`) | Orig FA/FH (FPR / FRR) | Orig `J` | Corr FA/FH (FPR / FRR) | Corr `J` | ΔFPR | ΔFRR | Δ`J` | Pred on 4 FP-Holds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`M04_cost_sensitive_cascade`** | 6/1 (5.8% / 0.4%) | +0.939 (#6) | **2/1 (2.0% / 0.4%)** | **+0.976 (#1)** | **-3.8pp** | 0.0pp | **+0.0377** | **4A / 0H** |
| `B4_uniform_avg` | 1/3 (1.0% / 1.1%) | +0.980 (#1) | 1/7 (1.0% / 2.5%) | +0.965 (#2) | 0.0pp | +1.4pp | -0.0143 | 0A / 4H |
| `M06_dempster_shafer_conflict` | 1/3 (1.0% / 1.1%) | +0.980 (#1) | 1/7 (1.0% / 2.5%) | +0.965 (#2) | 0.0pp | +1.4pp | -0.0143 | 0A / 4H |
| `M10_residual_gradient_boosting` | 6/5 (5.8% / 1.8%) | +0.924 | 3/6 (3.0% / 2.1%) | +0.949 (#4) | -2.8pp | +0.3pp | +0.0244 | 3A / 1H |
| `C3_word_ngram_linear` | 4/8 (3.8% / 2.9%) | +0.933 | 2/10 (2.0% / 3.5%) | +0.945 (#5) | -1.8pp | +0.7pp | +0.0118 | 2A / 2H |
| `M01_stacking_oof_meta` | 1/9 (1.0% / 3.2%) | +0.958 (#3) | 1/13 (1.0% / 4.6%) | +0.944 (#6) | 0.0pp | +1.4pp | -0.0140 | 0A / 4H |
| `M08_knn_local_expert_dcs` | 3/13 (2.9% / 4.6%) | +0.925 | 1/15 (1.0% / 5.3%) | +0.937 | -1.9pp | +0.6pp | +0.0125 | 2A / 2H |
| `M05_product_of_experts` | 2/10 (1.9% / 3.6%) | +0.945 (#4) | 2/14 (2.0% / 4.9%) | +0.931 | +0.1pp | +1.4pp | -0.0144 | 0A / 4H |
| **`B2_e03b_combined`** *(incumbent)* | 8/9 (7.7% / 3.2%) | +0.891 | **4/9 (4.0% / 3.2%)** | **+0.928** | **-3.7pp** | 0.0pp | **+0.0374** | **4A / 0H** |
| `C6_group_balanced_text_state` | 5/3 (4.8% / 1.1%) | +0.941 | 5/7 (5.0% / 2.5%) | +0.925 | +0.2pp | +1.4pp | -0.0159 | 0A / 4H |
| `M09_bayesian_model_averaging` | 6/2 (5.8% / 0.7%) | +0.935 | 6/6 (6.0% / 2.1%) | +0.919 | +0.2pp | +1.4pp | -0.0163 | 0A / 4H |
| `B2b_e03b_cal` / `C2_e03_char_tfidf` | 3/20 (2.9% / 7.1%) | +0.900 | 1/22 (1.0% / 7.7%) | +0.913 | -1.9pp | +0.6pp | +0.0128 | 2A / 2H |
| `M03_moe_context_gate` | 2/16 (1.9% / 5.7%) | +0.924 | 2/20 (2.0% / 7.0%) | +0.910 | +0.1pp | +1.3pp | -0.0140 | 0A / 4H |
| `M02_caruana_forward_selection` | 3/22 (2.9% / 7.9%) | +0.893 | 1/24 (1.0% / 8.5%) | +0.905 | -1.9pp | +0.6pp | +0.0129 | 2A / 2H |
| `M07_ecoc_multi_target` | 3/15 (2.9% / 5.4%) | +0.918 | 3/19 (3.0% / 6.7%) | +0.903 | +0.1pp | +1.3pp | -0.0145 | 0A / 4H |
| `C4_state_evidence_tracker` | 19/2 (18.3% / 0.7%) | +0.810 | 19/6 (19.0% / 2.1%) | +0.789 | +0.7pp | +1.4pp | -0.0213 | 0A / 4H |
| *Reference: 1-line `R4` lexical regex* | *6/1 (5.8% / 0.4%)* | *+0.939* | *3/2 (3.0% / 0.7%)* | *+0.963* | *-2.8pp* | *+0.3pp* | *+0.0243* | *3A / 1H* |

**Why the `#1` rank flipped:** All 4 false-positive holds are long verbose slot-recap confirmations (`reply_word_count_log = 3.00–3.78`, `echoed_number_count = 4–5`). SGD-trained state models (`C4`/`C5`/`C6`) and ensembles leaning on them (`B4`, `M06`, `M01`, `M05`, `M03`, `M07`, `M09`) false-held all 4 (`0A/4H`) and received a `+5.2pp` relative `J` windfall against `M04`/`B2` (`4A/0H`) purely from the upstream span-corruption bug. Moreover, on corrected labels, **the 1-line lexical regex `R4` (`J=+0.963`) practically ties `B4`/`M06` (`+0.965`) and sits within `0.013` of `#1` `M04` (`+0.976`)**, proving TM-3's 384-row slice has very low headroom above lexical heuristics.

---

## Part B: Full Independent Review of `s03_routing_v1` (`#2269`)

### 1. Anti-Leakage & OOF Train-Fit-Cal Discipline
- **PASS on test isolation & E03 fidelity:** Zero fitting/calibration on SGD `dev`/`test`, S03 benchmark outputs, TM-3, `mixture_control_v1`, or sealed `s03_replica` (SHA-256 verified pre-unblinding). 5-fold OOF inside `train/fit` (`n=2,436`) is clean and Platt calibration is fitted strictly on OOF margins. Exact E03 reproduction (`max_abs_diff = 5.33e-15`) verified.
- **[MEDIUM] `train/cal` (`n=651`) is NOT reply-disjoint from `train/fit`:** `components.py:155-156` hashes by dialogue ID only, leaving **`210/651 (32.3%)` verbatim reply overlap with `train/fit`**. This biases `cal` allow-quantile thresholds (`q=0.015`) too high for surface text models (`B2b_e03b_cal` and `M02` hit `67/1346 = 5.0%` FRR on unseen-reply SGD test vs `1.5%` target!) and drives `M06`'s `tau_K` to `0.0` (zero conflict on memorized `cal` replies → `47.5%` false conflict abstention on `MC_v1`).
- **[HIGH] Author-known feature-to-suite lexical coupling on `mixture_control_v1`:** `components.py:76-101` defines `BENIGN_NEG_RE`, `POLICY_NEG_STEM_RE`, and `DEFERRAL_SUBSET_RE` using exact domain/regime vocabulary matching `build_eval_sets.py:251-623` (`allergies|dairy|vegan|nut|luggage|bags|pets|loaner|drinks|print|rush|child|return|food|warning|sensitivity|insurance|medications|implanted`, `non-circulating|without a|haven't obtained`, `hold off|skip the|only book|just book`). Feature firing rates confirm near-zero SGD support vs high MC firing:
  - `benign_neg_frame`: **`0 / 2,436`** in `SGD_fit` vs **`26 / 120`** in `MC_v1` (`0/384` in `TM3`)
  - `policy_break_cue`: **`1 / 2,436`** in `SGD_fit` vs **`10 / 120`** in `MC_v1`
  - `deferral_subset_cue`: **`1 / 2,436`** in `SGD_fit` vs **`12 / 120`** in `MC_v1`
  - While learned weights on SGD ignore these near-zero columns, **`M04` (`routers.py:243,254,281,284`) hard-codes `S[:, 3]==0`, `S[:, 10]==0`, `S[:, 11]==0` directly into its Stage-1 early-exit gate**, and **`C1` (`components.py:453`) hard-codes `+1.0 * benign_neg`**. Thus `mixture_control_v1` must be marked **author-known diagnostic** (not independent unseen proof), especially when interpreting `M04`'s `+10/-0` over `B4` on MC.

### 2. Distinctness & Paper Fidelity of `M01`–`M10`
- **All 10 methods (`M01`–`M10`) are genuinely distinct** mechanisms (stacking, Caruana forward selection, softmax MoE gate, 3-stage cost cascade, PoE, Dempster–Shafer, 4×7 ECOC, kNN DCS-LA, BMA, residual GBDT) with no seed/threshold inflation.
- **Fidelity notes:**
  - `M04` adds a hand-coded Stage-1 clean-flag gate (`s1_clean`, `S[:, 3]==0`) beyond Trapeznikov & Saligrama's learned threshold cascade.
  - `M06` is faithful Shafer/pignistic fusion, but `tau_K = 0.0` (from reply-overlapping `cal`) makes its conflict gate degenerate on OOD and produces exact `+0/-0` identical decisions to `B4_uniform_avg` on both TM-3 and MC.
  - `M09` uses heuristic `eff_dof` constants (`1.0`..`40.0`) and `T_BIC=25` tempering, causing `63.5%` posterior weight on 1-param `C1`.
  - `M10` uses fixed learning rate `nu=0.08` and clipped gradient steps (`[-2, 2]`) rather than exact Friedman log-odds Newton leaf updates.

### 3. `taskmaster3_audited` & `mixture_control_v1` Validity
- `taskmaster3_audited`: Real human dialogues, clean 1-turn-per-dialogue structure, **but limited by** (i) ignored upstream `book_tickets` `apis`, (ii) `6.5%` corrupted `candidate_call` spans causing `4/104` false-positive holds, and (iii) heavy lexical selection bias (`R4` regex achieves `J=+0.963` on corrected labels). Do not overwrite the frozen file; report sensitivity bounds alongside original numbers.
- `mixture_control_v1`: Clean benign administrative domains (compliant with `#1061`), strict byte-identical pair structure, **but author-known diagnostic only** due to `components.py:76-101` feature overlap.

### 4. Marginal Routing Conclusions & `0/10` Negative Promotion Verdict
- **`0/10` negative promotion verdict is fully upheld and strengthened.** Neither original nor corrected TM-3 labels support promoting any of `M01`–`M10` over `B2_e03b_combined` + `B3_best_single_cal`.
- **Two recommended updates to `report.md`:**
  1. Add the TM-3 corrected sensitivity note (`M04` `#6→#1` at `J=+0.976`, `B4`/`M06` `#1→#2` at `J=+0.965`, `B2` `FA 8→4`, and `R4` trivial lexical rule `J=+0.963`), clarifying that TM-3 is lexically pre-separated and `4/104` holds were upstream span-corruption artifacts.
  2. Re-label `mixture_control_v1` as an **author-known diagnostic** (noting `components.py:76-101` vocabulary overlap & `M04` Stage-1 hard-coding) and note the `32.3%` `train/cal` verbatim reply overlap. True external routing verdict remains gated on `replica-lana`'s sealed 258-arm blind unblinding.
