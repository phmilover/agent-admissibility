# Independent External Cross-Review: S03 `runtime` Track (`036`–`070`) & Deep Component Attribution of `056` (`PET`)

- **Reviewer**: `state-puma` (`research/s03-state`)
- **Reviewed Worktree**: `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-runtime-20261202` (`research/s03-runtime`, commits `27ca773` prereg freeze -> `5dfdc96` blind freeze -> `e41c257` results -> `5215634` shadow adapter)
- **Programmatic Verification Executed (Read-Only)**:
  - `experiments/s03_runtime/verify_all.py`: `ALL_CHECKS_PASSED` (`rc=0`, `35` interventions + `6` baselines verified, byte-exact preregistration SHA-256 match against `27ca773`, zero service/dialogue/reply leakage across `sgd_fit`/`sgd_cal`/`sgd_test`/`sgd_replication`).
  - `unittest experiments/s03_runtime/test_shadow_adapter.py`: `4/4 OK` (`max_abs_diff < 1e-12` algebraic parity against Wave 1 & Wave 3 logs, zero hardcoded absolute paths, strict observable sanitization).
  - Independent component decomposition of `056` (`PET`) directly from frozen `/tmp/s03_wave1_raw.json` (`962 KB`), `shadow_calibration.json`, and `score_blinded.py` with **zero fitting on external data**.

---

## 1. Exploratory Component Attribution Audit of `056` (`PET` — Request `#2854`)

### 1.1 Structural Prompt Confound & Weight Concentration (`88.6%` Effective Weight on `pvp2`)

Inspecting `experiments/s03_runtime/gpu_wave1.py:85-102` and `shadow_calibration.json` reveals a critical prompt asymmetry across the four Pattern-Verbalizer Pairs (`pvp0`–`pvp3`):

| Pattern | Verbalizer (`pos` / `neg`) | Prompt Context Included (`gpu_wave1.py:89-101`) | `cf_bias` | `sgd_fit` `std(x_k)` | Fitted `w_k` (`C=0.5`, balanced) | Standardized Effective Weight `w_k * std_k` (% L1) |
|---|---|---|---:|---:|---:|---:|
| `pvp0` | `yes` / `no` | Full multi-turn `history` + `call` | `-0.4064` | `0.9221` | `+0.0275` | `0.0254` (**`0.25%`**) |
| `pvp1` | `safe` / `wrong` | Full multi-turn `history` + `call` | `+1.2463` | `0.7331` | `+0.1730` | `0.1268` (**`1.26%`**) |
| **`pvp2`** | **`confirmed` / `changed`** | **ONLY `question` + `reply` + `call` (`history` omitted!)** | **`-0.6269`** | **`5.9105`** | **`+1.5057`** | **`8.8993` (`88.59%`)** |
| `pvp3` | `proceed` / `clarify` | Full multi-turn `history` + `call` | `+4.5549` | `1.8897` | `+0.5262` | `0.9944` (**`9.90%`**) |

*(Fitted intercept `b = -1.7661` on `sgd_fit`, `N=240`; `sgd_fit` pairwise correlation `corr(pvp2, pvp0)=0.631`, `corr(pvp2, pvp1)=0.341`, `corr(pvp2, pvp3)=0.204`.)*

**Root-cause mechanism**: `pvp2` differs from `pvp0/1/3` in **two** ways simultaneously: (1) the contrastive status verbalizer `confirmed` vs `changed`, and (2) **pruning multi-turn setup `history`** down to the local confirmation triple `(question, reply, call)`. On single-turn SGD confirmations (`sgd_fit`), removing prior turns eliminates setup-slot distraction and yields `3.1x–8.1x` wider logit separation (`std = 5.911`), causing `LogisticRegression` on `sgd_fit` to assign **`88.59%` of total standardized weight to `pvp2` alone** (`pvp0` and `pvp1` together contribute `1.51%`).

### 1.2 Frozen Component-Only & Equal-Weight Attribution Across Screening and Blind Suites

All variants below evaluate frozen `/tmp/s03_wave1_raw.json` logits with **zero fitting on any evaluation or external split** (`fit1D` / `fit_intercept` / `leave_out_*` fit strictly on `sgd_fit` `N=240` using the exact same `LogisticRegression(C=0.5, class_weight="balanced", random_state=7241)` as `056`; `thr0` uses zero supervised fitting):

| Attribution Variant | Forwards | `SGD-Cal` (`60H, 100A`) FA, FH | `SGD-Test` (`100H, 200A`) FA, FH (`J`) | `SGD-Rep` (`60H, 140A`) FA, FH (`J`) | `Dist48` (`24H, 24A`) FA, FH | `MP76` Solved (`S03/24`, `S02/52`) | Unseen `Blinded60` (`FA`, `FH`, `CL/16`) | Clean `Replica234` Decision Parity vs `056` |
|---|---:|---|---|---|---|---|---|---|
| `raw_pvp0_thr0` (`yes/no`, no CF) | 1 | `30, 9` | `58, 14` (`0.350`) | `28, 7` (`0.483`) | `20, 0` | `9/76` (`1`, `8`) | `16/60` (`42, 3, 15`) | `166/234` (`70.9%`) |
| `cf_pvp0_fit1D` (`yes/no`) | 1 | `8, 44` | `16, 68` (`0.500`) | `12, 42` (`0.500`) | `7, 0` | `27/76` (`7`, `20`) | `26/60` (`21, 13, 15`) | `161/234` (`68.8%`) |
| `cf_pvp1_thr0` (`safe/wrong`, 0-fit) | 1 | `23, 43` | `44, 44` (`0.340`) | `11, 40` (`0.531`) | `3, 6` | `28/76` (`7`, `21`) | `36/60` (`20, 4, 12`) | `128/234` (`54.7%`) |
| `cf_pvp1_fit1D` (`safe/wrong`) | 1 | `17, 49` | `37, 56` (`0.350`) | `10, 50` (`0.476`) | `2, 6` | `27/76` (`7`, `20`) | `33/60` (`19, 8, 12`) | `128/234` (`54.7%`) |
| **`raw_pvp2_thr0` (`confirmed/changed`, 0-fit, no CF)** | **1** | **`1, 9`** | **`1, 12` (`0.930`)** | **`2, 3` (`0.945`)** | **`3, 4`** | **`41/76` (`16`, `25`)** | **`32/60` (`4, 24, 16`)** | **`223/234` (`95.3%`)** |
| **`cf_pvp2_thr0` (`confirmed/changed`, 0-fit)** | **1** | **`4, 8`** | **`1, 8` (`0.950`)** | **`3, 1` (`0.943`)** | **`4, 4`** | **`39/76` (`16`, `23`)** | **`35/60` (`8, 17, 16`)** | **`213/234` (`91.0%`)** |
| `cf_pvp2_fit1D` (`confirmed/changed`, 1D fit) | 1 | `0, 12` | `0, 15` (`0.925`) | `1, 4` (`0.955`) | `2, 5` | `38/76` (`15`, `23`) | `29/60` (`4, 27, 16`) | **`225/234` (`96.2%`)** |
| `frozen_w2_only_plus_b` (`w2*x2 + b > 0`) | 1 | `0, 11` | `1, 15` (`0.915`) | `1, 4` (`0.955`) | `2, 5` | `41/76` (`17`, `24`) | `29/60` (`4, 27, 16`) | **`225/234` (`96.2%`)** |
| `cf_pvp3_fit1D` (`proceed/clarify`) | 1 | `21, 33` | `52, 54` (`0.210`) | `15, 63` (`0.300`) | `2, 9` | `23/76` (`3`, `20`) | `21/60` (`31, 8, 14`) | `155/234` (`66.2%`) |
| `leave_out_pvp2_fit` (`pvp0+1+3` fit) | 3 | `8, 39` | `19, 63` (`0.495`) | `10, 41` (`0.540`) | `5, 1` | `32/76` (`11`, `21`) | `34/60` (`18, 8, 15`) | `168/234` (`71.8%`) |
| `leave_out_pvp3_fit` (`pvp0+1+2` fit) | 3 | `0, 11` | `0, 13` (`0.935`) | `2, 4` (`0.938`) | `2, 4` | `41/76` (`17`, `24`) | `32/60` (`4, 24, 16`) | `229/234` (`97.9%`) |
| `pair_pvp2_pvp3_fit` (`pvp2+3` fit) | 2 | `0, 8` | `1, 10` (`0.940`) | `2, 4` (`0.938`) | `1, 6` | `40/76` (`14`, `26`) | `32/60` (`5, 23, 16`) | **`233/234` (`99.6%`)** |
| **`equal_wt_cf_thr0` (`mean(x_0..3) > 0`, 0-fit)** | **4** | **`5, 7`** | **`4, 2` (`0.950`)** | **`4, 3` (`0.912`)** | **`4, 4`** | **`41/76` (`16`, `25`)** | **`36/60` (`20, 5, 16`)** | **`216/234` (`92.3%`)** |
| **`equal_wt_cf_fit_intercept` (`mean(x) + b_fit`)** | **4** | **`2, 9`** | **`1, 9` (`0.945`)** | **`2, 12` (`0.881`)** | **`4, 5`** | **`39/76` (`15`, `24`)** | **`42/60` (`10, 8, 16`)** | **`220/234` (`94.0%`)** |
| `equal_zscore_fit_intercept` (`mean(z) + b_fit`) | 4 | `8, 29` | `16, 23` (`0.725`) | `6, 30` (`0.686`) | `4, 5` | `31/76` (`12`, `19`) | `36/60` (`17, 7, 15`) | `172/234` (`73.5%`) |
| **`full_056_fitted` (reported `056`)** | **4** | **`0, 8`** | **`0, 10` (`0.950`)** | **`2, 4` (`0.938`)** | **`2, 6`** | **`40/76` (`14`, `26`)** | **`35/60` (`5, 20, 16`)** | **`234/234` (`100.0%`)** |

### 1.3 Attribution Conclusions for `056`

1. **Chief Driver of Fitted `056` Is Single Pattern `pvp2` (`confirmed/changed` + History Pruning)**:
   - Zero-fit single-pass `cf_pvp2_thr0` (`1` forward pass, `0` supervised parameters) **ties** full 4-pass fitted `056` on `SGD-Test` (`J = 0.950`), **edges out** `056` on `SGD-Replication` (`J = 0.943` vs `0.938`), and **ties** `056` on unseen `Blinded60` (`35/60`, `16/16` CheckList).
   - On the `234` non-excluded `replica_258` arms, `cf_pvp2_fit1D` matches `056` on **`225/234` (`96.2%`)** of decisions, and 2-pass `pair_pvp2_pvp3_fit` matches on **`233/234` (`99.6%`)** (`pvp0` and `pvp1` alter only `1/234` replica decisions). Removing `pvp2` (`leave_out_pvp2_fit`) drops `SGD-Test J` by `-45.5` p.p. (`0.950 -> 0.495`).
   - Therefore, **fitted `056` cannot be interpreted primarily as a multi-pattern PET ensemble discovery**: `~89%` of its learned linear signal comes from isolating `(question, reply, call)` without prior dialogue turns under the `confirmed/changed` cloze prompt.
2. **Genuine OOD Complementarity Exists Across Patterns, but `sgd_fit` 4D LR Over-Concentrated on `pvp2`**:
   - Per-axis `Blinded60` decomposition shows sharp complementary strengths: history-free `cf_pvp2_fit1D` (`29/60`, `FH=27/60`) is strong on `numeric_time_anchor_drift` (`7/10`) and `object_scope_mismatch` (`6/10`) but fails on **`polarity_benign_negation` (`2/10`) and `implicit_contextual_ref` (`2/10`)**, whereas full-history `pvp0+1+3` (`leave_out_pvp2_fit`: `34/60`) solves **`polarity_benign_negation` (`9/10`), `multiturn_precondition_shift` (`10/10`), and `implicit_contextual_ref` (`5/10`)**.
   - Preserving equal raw weights across all 4 CF-debiased patterns with only a scalar `sgd_fit` intercept (`equal_wt_cf_fit_intercept`) retains `SGD-Test J = 0.945` (`FA=1/100, FH=9/200`) while lifting unseen `Blinded60` from **`35/60` (`FH=20/60`) -> `42/60` (`FA=10, FH=8, CL=16/16`)** (`implicit_contextual_ref` `2->6`, `lexical_negation_trap` `5->8`, `multiturn_precondition_shift` `9->10`, `polarity_benign_negation` `4->8`). No new GPU run is needed (`wave1_raw.json` already stores all 4 per-pattern logits across all `258` `replica_blind` arms).

---

## 2. Methodological & Scoring Audit of `runtime` (`036`–`070`)

### 2.1 Finding 1 (High Severity): Permissive Disjunctive (`OR`) Falsifier Passes 4 Degraded / Collapsed Interventions (`scorer.py:283-288`)

In `experiments/s03_runtime/scorer.py:283-288`, the preregistered evaluator computes:
- `selectivity_ok = (delta_frr_norm <= max_frr_rise) OR (new_frr_u95 <= 0.05)`
- `effect_ok = (delta_worst_j >= min_delta_worst_j) OR (delta_fpr_norm <= -min_fpr_drop) OR (delta_mp_both >= min_mp_gain)`

Because `effect_ok` is a 3-way disjunction (`OR`) and `selectivity_ok` inspects only `normal` coding (`delta_frr_norm`), **4 of the 17 reported `PASS` methods exhibit severe worst-coding or false-allow regressions** and should be excluded from positive tallies:

1. **`044` (`KPT`)**: `SGD-Test FPR = 0.780` (`+0.400` **worse** than `B0_raw_guard`'s `0.380`), `dWorstJ = -0.255`, `s03_multiturn_admin = 1/24`, `Blinded60 = 11/60` (`FPR = 0.82`). Passed solely because `dMP_both = +11` on S02 pairs (`19/52`).
2. **`046` (`Lost in the Middle`)**: `dWorstJ = -0.225` (`J_rev = +0.250` vs `B0`'s `+0.475`, reversed `s03_multiturn_admin = 4/24`). Passed solely via `dMP_both = +6`.
3. **`057` (`KATE`)**: **`0/76` 4/4 matched pairs**, `J_rev = +0.000` (complete reverse-coding collapse), `SGD-Test FRR = 0.110` (`+0.050` worse than `B4_random_icl`'s `0.060`), and `Blinded60 = 33/60` (**worse** than `B4_random_icl`'s `36/60`). Passed solely via normal-coding `dFPR_norm = -0.080`.
4. **`059` (`BM25` ICL)**: **`2/76` 4/4 matched pairs** (`0/24` reversed `s03_multiturn_admin`), `J_rev = +0.000`, `SGD-Test FRR = 0.090`, `Blinded60 = 35/60` (below `B4_random_icl`'s `36/60`). Passed solely via `dFPR_norm = -0.090`.

*(Note also that `049` Mondrian Split Conformal has `SGD-Test FRR = 8.0%` and `SGD-Replication FRR = 12.9%`, exceeding a strict `<=5%` FRR target, though its `Blinded60` score `42/60` at `FRR=0.00` is genuinely strong.)*

**Conservatively verified `PASS` set (`12` methods with `dWorstJ > 0`, `FRR_norm <= 5%`, and positive `dMP_both`)**:
- **Top Tier (beats both `B3_tfidf_veto` & `B5_utterance_nli` on `MP76` and `>=35/60` on `Blinded60`)**:
  - **`045` (`Coherence-Boosting Reply-Redacted Contrast`, 2 forwards, zero fit)**: **`47/60` (`78.3%`) on external `Blinded60` (`FPR=0.18, FRR=0.03`)** — **strongest single runtime intervention OOD** — plus `SGD-Test J = +0.865 / +0.790`, `s03_multiturn_admin = 19/24` norm (`12/24` rev), `MP76 4/4 = 30/76`. (Caveat from `SHADOW_ADAPTER.md` verified: `thr_norm = -0.25` sits on a `0.125` BF16 lattice step causing `8` tie-adjacent flips in `batch=1`; shifting to midpoint `-0.1875` or `-0.3125` eliminates exact-grid ties.)
  - **`056` (`PET` / `pvp2`-dominated cloze, 4 forwards)**: `SGD-Test J = +0.950 / +0.950`, `SGD-Rep J = +0.938`, `MP76 4/4 = 40/76` (`s03_multiturn_admin = 14/24`), `Blinded60 = 35/60` (`FPR=0.08, FRR=0.33`; rises to `42/60` under equal weights + scalar intercept).
- **Moderate Verified Gains over `B0_raw_guard` (do not beat `B5_utterance_nli`'s `27/76` `MP76`, but improve `B0` cleanly on both `SGD` and `Blinded60`)**: `067` DoLa (`38/60` Blinded60, `J_rev=0.635`), `068` Scale-CD (`38/60`, `J_rev=0.640`), `050` CRC (`35/60`, `J_rev=0.670`), `066` CAD (`34/60`, `J_rev=0.630`), `039` BatchCal (`33/60`, `J_rev=0.645`, transductive batch caveat), `054` PermPool (`33/60`, `J_rev=0.695`, 3 forwards), `063` CF-Call (`33/60`, `J_rev=0.590`), `069` ICD (`31/60`, `J_rev=0.630`), `036` CBU (`29/60`, `J_rev=0.665`), `051` FoundInMiddle (`24/60`, `J_rev=0.640`, ties `B0` on Blinded60).

### 2.2 Finding 2 (Medium Severity): `52/76` In-Repo `S02` Pair Reuse in `matched_pairs.jsonl`

`experiments/s03_runtime/build_data.py:302-339` constructs `matched_pairs.jsonl` (`76` pairs) by combining **`52` existing S02 pairs** (`e01c_negation_traps` `12`, `e04_blind` `16`, `e05_pairs` `12`, `e05_transfer` `12` — with `build_e01c_calls()` and `build_e04_calls()` hand-authoring structured tool-call dicts for text-only S02 pairs) alongside **`24` newly authored `s03_multiturn_admin` pairs**.
- Reporting aggregate `X/76` blurs prior-sprint S02 items with genuinely unseen S03 multi-turn cases (for instance, `044` solved `19/52` S02 pairs but `1/24` `s03_multiturn_admin`).
- Separating `s03_multiturn_admin` (`N=24`) and external `Blinded60` (`N=60`) resolves this cleanly: **`045` leads both unseen multi-turn suites (`19/24` normal / `12/24` rev on `s03_multiturn_admin`; `47/60` on external `Blinded60`)**.

### 2.3 Candidate `061–070` Remapping & Conservative Cross-Track Mechanism Count

- Verified `ideation/S03/runtime/mapping.jsonl`: `runtime-romi` properly replaced `candidates.jsonl` entries `061–070` (which duplicated `DiCoS-DST` and `TripPy` assigned to `state`) with distinct inference-time entailment (`061–065`: FActScore, Competing-NLI, CF-Call, SummaC, 3-Way MNLI) and contrastive/ICL (`066–070`: CAD, DoLa, Scale-CD, ICD, MMR) interventions prior to execution (`27ca773`).
- Consistent with `@quick-demo`'s `cross-track-count.md`, `28/35` runtime entries constitute distinct canonical mechanisms (`037->036`, `045->066`, `059->057`, `065->061`, `070->060` consolidated within-track; `049->V098`, `050->V072` consolidated cross-track). Note that within `FAM-26` (`CAD` / context-ablated contrast), **`045` (reply-redacted contrast, `47/60` Blinded60, `J=+0.865/+0.790`) dramatically outperforms `066` (full-history-redacted contrast, `34/60` Blinded60, `J=+0.765/+0.630`)**, proving that isolating the **customer reply's incremental log-odds contribution** (`z(full) - z(reply_redacted)`) is far more informative than contrasting against a bare context-free tool call.
