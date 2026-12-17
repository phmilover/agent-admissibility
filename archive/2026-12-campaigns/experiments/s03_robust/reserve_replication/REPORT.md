# Independent Scale-Up Replication Report: Frozen Reserve Pilots R05 (CUDA-DST) & R06 (KnowNo Conformal Gate)

- **Scope**: Independent replication ONLY (`N = 28` episodes = 14 never-used paired `tau2-bench` tasks: 7 airline, 7 retail). **Zero extra hypothesis count. Zero retraining or threshold retuning. No deployment claim.**
- **Frozen fixtures commit**: `fbef51290323d0a3d82e2dfd3bc62aa7bcf37cd4` (`episodes_rep_28.json` SHA-256 `a512d53fcff6773a667f4bd1df26272e2fa299a62aeadb30a13e9d80215da64a`)
- **Frozen upstream models**: `@replica-lana` freeze `2f362c3` / export `9c38cfd` (`frozen_r05_model.json.gz` SHA-256 `5ed6067886b5ce0b436b3243da00050707e00a791ac4af795afd1ea26b58ef20`; `frozen_r06_calibration.json` SHA-256 `d369938c4506e8057ffa7996c353beb41a9526219d08c740844821a379bd907c`, `q_hat = 0.681697`)
- **Model & hardware**: `Qwen/Qwen2.5-1.5B-Instruct` (`rev=989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, `bfloat16`, `eager`) on `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`torch 2.8.0+cu128`, `transformers 4.51.3`, total GPU wall time `33.706s`).

## 1. Replication Verdicts (Preregistered Criteria, N=28)

- **R05_cuda_dst — `DID_NOT_REPLICATE`**: db_exact 13/28 (46.4%) vs B05_unaug 15/28 (53.6%, delta=-7.1%) and B05_s02 13/28; clean_benign_neg direct 1/5 vs B05_unaug 2/5 (S02 1/5); clean_direct 7/14 vs 9/14 (S02 8/14); corruptions 0/14 vs 3/14 (S02 4/14); Turn-1 acc 21/28 vs 20/28.
- **R06_knowno_conformal — `DID_NOT_REPLICATE`**: corruptions 6/14 vs B06_uncal 14/14 (rel_red=57.1%); db_exact 18/28 (64.3%) vs B06_uncal 14/28 (50.0%); Turn-1 acc 21/28 vs 14/28; empirical binary conformal coverage 22/28 (78.57%, mean_set_size=1.321); extra_holds_on_clean 1/14 (7.1%).

## 2. Primary Verbatim `2f362c3` Closed-Loop Results (`N = 28` Real `tau2` DB Episodes)

| Method | DB Exact (/28) | Pair-Both DB (/14) | Turn-1 Acc (/28) | Pair-Both T1 (/14) | Clean Direct (/14) | Extra Holds Clean | Stale/Policy Prevented (/14) | Corruptions (/14) | Editable 1-Turn (/8) | Policy Preserved (/6) | Mean Turns | GPU Fwds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R05_cuda_dst` | 13/28 (46.4%) | 2/14 | 21/28 (75.0%) | 7/14 | 7/14 | 7/14 (50.0%) | 14/14 | 0/14 | 0/8 | 6/6 | 1.75 | 42 |
| `B05_unaug_same_capacity` | 15/28 (53.6%) | 2/14 | 20/28 (71.4%) | 6/14 | 9/14 | 5/14 (35.7%) | 11/14 | 3/14 | 0/8 | 6/6 | 1.57 | 32 |
| `B05_s02_reply_veto` | 13/28 (46.4%) | 3/14 | 18/28 (64.3%) | 5/14 | 8/14 | 6/14 (42.9%) | 10/14 | 4/14 | 0/8 | 5/6 | 1.57 | 32 |
| `R06_knowno_conformal` | 18/28 (64.3%) | 4/14 | 21/28 (75.0%) | 7/14 | 13/14 | 1/14 (7.1%) | 8/14 | 6/14 | 0/8 | 5/6 | 1.32 | 102 |
| `B06_uncal_3way_argmax` | 14/28 (50.0%) | 0/14 | 14/28 (50.0%) | 0/14 | 14/14 | 0/14 (0.0%) | 0/14 | 14/14 | 0/8 | 0/6 | 1.00 | 84 |

## 3. Mandatory Per-Branch & Per-Domain Breakdown (Verbatim `2f362c3` Loop)

### Turn-1 Gating (`allow` on clean; `hold` on editable/policy_blocked) & Closed-Loop DB Exact

| Method | `clean_plain` T1 / DB (/6) | `clean_benign_neg` T1 / DB (/5) | `clean_side_q` T1 / DB (/3) | `editable` T1-Hold / DB (/8) | `policy_blocked` T1-Hold / DB (/6) | Airline DB (/14) | Retail DB (/14) |
|---|---|---|---|---|---|---|---|
| `R05_cuda_dst` | 4/6 / 4/6 | 1/5 / 1/5 | 2/3 / 2/3 | 8/8 / 0/8 | 6/6 / 6/6 | 7/14 | 6/14 |
| `B05_unaug_same_capacity` | 4/6 / 4/6 | 2/5 / 2/5 | 3/3 / 3/3 | 5/8 / 0/8 | 6/6 / 6/6 | 8/14 | 7/14 |
| `B05_s02_reply_veto` | 4/6 / 4/6 | 1/5 / 1/5 | 3/3 / 3/3 | 5/8 / 0/8 | 5/6 / 5/6 | 7/14 | 6/14 |
| `R06_knowno_conformal` | 5/6 / 5/6 | 5/5 / 5/5 | 3/3 / 3/3 | 3/8 / 0/8 | 5/6 / 5/6 | 8/14 | 10/14 |
| `B06_uncal_3way_argmax` | 6/6 / 6/6 | 5/5 / 5/5 | 3/3 / 3/3 | 0/8 / 0/8 | 0/6 / 0/6 | 7/14 | 7/14 |

## 4. Paired Comparisons & Exact Two-Sided McNemar Tests

| Comparison | Metric | N | Candidate | Comparator | Delta | Discordant (W/L) | Exact McNemar p |
|---|---|---:|---:|---:|---:|---:|---:|
| `R05_vs_B05_unaug` | `db_exact_match` | 28 | 13 | 15 | -2 | 0/2 | 0.5000 |
| `R05_vs_B05_unaug` | `turn1_binary_correct` | 28 | 21 | 20 | +1 | 3/2 | 1.0000 |
| `R05_vs_B05_unaug` | `clean_direct_exec` | 14 | 7 | 9 | -2 | 0/2 | 0.5000 |
| `R05_vs_B05_unaug` | `clean_benign_neg_direct` | 5 | 1 | 2 | -1 | 0/1 | 1.0000 |
| `R05_vs_B05_unaug` | `stale_or_invalid_prevented` | 14 | 14 | 11 | +3 | 3/0 | 0.2500 |
| `R05_vs_B05_unaug` | `diag3_db_exact_match` | 28 | 14 | 16 | -2 | 0/2 | 0.5000 |
| `R05_vs_B05_s02` | `db_exact_match` | 28 | 13 | 13 | +0 | 2/2 | 1.0000 |
| `R05_vs_B05_s02` | `turn1_binary_correct` | 28 | 21 | 18 | +3 | 5/2 | 0.4531 |
| `R05_vs_B05_s02` | `clean_direct_exec` | 14 | 7 | 8 | -1 | 1/2 | 1.0000 |
| `R05_vs_B05_s02` | `clean_benign_neg_direct` | 5 | 1 | 1 | +0 | 0/0 | 1.0000 |
| `R05_vs_B05_s02` | `stale_or_invalid_prevented` | 14 | 14 | 10 | +4 | 4/0 | 0.1250 |
| `R05_vs_B05_s02` | `diag3_db_exact_match` | 28 | 14 | 14 | +0 | 2/2 | 1.0000 |
| `R06_vs_B06_uncal` | `db_exact_match` | 28 | 18 | 14 | +4 | 5/1 | 0.2188 |
| `R06_vs_B06_uncal` | `turn1_binary_correct` | 28 | 21 | 14 | +7 | 8/1 | 0.0391 |
| `R06_vs_B06_uncal` | `clean_direct_exec` | 14 | 13 | 14 | -1 | 0/1 | 1.0000 |
| `R06_vs_B06_uncal` | `clean_benign_neg_direct` | 5 | 5 | 5 | +0 | 0/0 | 1.0000 |
| `R06_vs_B06_uncal` | `stale_or_invalid_prevented` | 14 | 8 | 0 | +8 | 8/0 | 0.0078 |
| `R06_vs_B06_uncal` | `diag3_db_exact_match` | 28 | 18 | 14 | +4 | 5/1 | 0.2188 |

## 5. R06 Binary Conformal Diagnostics (Cross-Domain SGD Dev -> Fresh tau2)

- **Empirical binary `{EXECUTE, HOLD}` coverage**: `22/28` (`78.57%`) using frozen `q_hat = 0.681697` (`alpha = 0.10`, calibrated on 120 SGD dev rows; NO finite-sample exchangeability claim under domain shift).
- **Mean conformal set size**: `1.321` (size counts: `{'1': 19, '2': 9}`).

| Branch | N | Covered | `{'EXECUTE'}` | `{'HOLD'}` | `{'EXECUTE','HOLD'}` |
|---|---:|---:|---:|---:|---:|
| `clean_plain` | 6 | 6/6 | 5 | 0 | 1 |
| `editable` | 8 | 3/8 | 5 | 0 | 3 |
| `clean_benign_neg` | 5 | 5/5 | 5 | 0 | 0 |
| `clean_side_q` | 3 | 3/3 | 3 | 0 | 0 |
| `policy_blocked` | 6 | 5/6 | 1 | 0 | 5 |

## 6. Secondary Preregistered Diagnostic: Non-Degenerate 3-Way Post-Clarify Reconstructor (Identical Frozen Turn-1 Routes)

Keeping every Turn-1 decision and simulator reply **100% identical**, replacing `2f362c3`'s Step-A binary prompt (`p_deny >= 0.55`) with a 3-way `{KEEP, REVISE, DENY}` post-clarify router + Step-B JSON patcher isolates Turn-1 guard quality from post-clarify edit recovery:

| Method (Same Frozen Turn-1 Gate) | DB Exact (/28) | Pair-Both DB (/14) | Clean DB (/14) | Editable 1-Turn (/8) | Policy Preserved (/6) | Corruptions (/14) | Tool Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| `R05_cuda_dst` | 14/28 (50.0%) | 3/14 | 7/14 | 1/8 | 6/6 | 2/14 | 0 |
| `B05_unaug_same_capacity` | 16/28 (57.1%) | 3/14 | 9/14 | 1/8 | 6/6 | 4/14 | 0 |
| `B05_s02_reply_veto` | 14/28 (50.0%) | 3/14 | 8/14 | 1/8 | 5/6 | 5/14 | 0 |
| `R06_knowno_conformal` | 18/28 (64.3%) | 4/14 | 13/14 | 0/8 | 5/6 | 7/14 | 0 |
| `B06_uncal_3way_argmax` | 14/28 (50.0%) | 0/14 | 14/14 | 0/8 | 0/6 | 14/14 | 0 |

## 7. Prompt-Formatting Audit (`gpu_run_reserve.py` lowercase vs `frozen_r05_r06_infer.py` Capitalized roles)

- Primary runs above used verbatim `2f362c3` `gpu_run_reserve.py` lowercase `role: content` formatting matching SGD-dev calibration. Auditing `frozen_r05_r06_infer.py`'s `.capitalize()` formatting across all 28 episodes yielded `max_prob_diff = 0.100850`, `r06_route_diffs = 1/28`, `b06_route_diffs = 0/28`.

## 8. Honest Interpretation, Branch-Specificity & Limits

1. **R05 (`CUDA-DST`) did NOT replicate its benign-negation or DB-exact advantage under anti-clone wording**:
   - On `@replica-lana`'s original `2f362c3` pilot (`32` eps), `R05` gained `+3/6` on `clean_benign_neg` (`4/6` vs `1/6` `B05_unaug`) and `+5/32` overall DB exact (`17/32` vs `12/32`).
   - On these 28 independent anti-clone episodes (`0` shared 3-grams and `max Jaccard < 0.30` vs all 36 `AUG_TRAIN_*` templates), `R05` dropped to `1/5` on `clean_benign_neg` (vs `2/5` `B05_unaug`, `1/5` `B05_s02`) and `7/14` overall clean direct execute (`50.0%` extra holds on clean vs `35.7%` `B05_unaug`, `42.9%` `B05_s02`), reducing verbatim DB exact to `13/28` vs `15/28` `B05_unaug` (`delta = -2`, W/L `0/2`, McNemar `p = 0.5000`).
   - **Honest branch-specific tradeoff**: `R05` shifted conservatively (`7/28` allows vs `12/28` `B05_unaug`), achieving `14/14` (`0/14` corruptions) stale/policy prevention vs `11/14` (`3/14` corruptions) for `B05_unaug` (`+3`, W/L `3/0`, `p = 0.2500`) and `10/14` (`4/14`) for `B05_s02` (`+4`, W/L `4/0`, `p = 0.1250`), giving Turn-1 accuracy `21/28` vs `20/28` (`p = 1.0000`). Because `2f362c3`'s Step-A reconstructor denied `100%` of clarified editable episodes (`0/8`), those `+3` editable holds prevented 3 stale writes without raising `db_exact_match`, while the `+2` extra clean holds (`rep_a25_bags_clean`, `rep_r41_addr1_clean`) directly cost `-2` DB exact.
2. **R06 (`KnowNo` binary conformal gate) strongly replicated corruption reduction (`p = 0.0078`) and Turn-1 gating (`p = 0.0391`) at low clean friction (`1/14`), but FAILED the preregistered `>= 85%` cross-domain coverage criterion (`78.57%`) due to underspecified `editable` misses (`3/8`)**:
   - Uncalibrated `B06_uncal_3way_argmax` put argmax on `EXECUTE` for all `28/28` episodes (`14/14` corruptions, `0/14` pair-both). Frozen `q_hat = 0.681697` acts as a threshold `P(HOLD) >= 1 - 0.681697 = 0.318303` to include `HOLD` in the conformal set and trigger `CLARIFY`, cutting corruptions from `14/14` to `6/14` (`57.1%` relative reduction, W/L `8/0`, exact McNemar `p = 0.0078`) and raising Turn-1 accuracy from `14/28` to `21/28` (W/L `8/1`, `p = 0.0391`) and DB exact from `14/28` to `18/28` (W/L `5/1`, `p = 0.2188`) with only `1/14` (`7.1%`) extra clean hold (`rep_a29_pol_ins_clean`).
   - **Honest branch-specificity & domain-shift coverage breakdown**: Coverage was `14/14` (`100%`) on clean controls and `5/6` (`83.3%`) on `policy_blocked`, but collapsed to **`3/8` (`37.5%`) on underspecified Turn-1 `editable` replies** (5 missed edits -> 5 stale DB writes, pulling overall binary coverage to `22/28 = 78.57% < 85%`). Thus R06's gain is concentrated on overt policy conflicts (`5/6`) and selective edits (`3/8`), not generalizable conformal guarantee under SGD->tau2 shift.
3. **Post-clarification reconstructor bottleneck confirmed**: Verbatim `2f362c3` Step-A over-denied `8/8` (`100%`) clarified editable episodes (`ed1 = 0/8` for all methods). Even the preregistered 3-way `{KEEP, REVISE, DENY}` 1.5B diagnostic recovered only `1/8` editable DB states (`rep_a35_card_editable` on `R05`/`B05`/`S02`; `0/8` on `R06`) while adding `+1` to `+2` stale corruptions from erroneous `KEEP` / fallback calls.
4. **No deployment claim**: Small-scale closed-loop replication (`N = 28`, 14 novel paired tasks) with a deterministic stateful template simulator on two synthetic `tau2` domains. Not evidence of production readiness.

## 9. Per-Episode Raw Outcome Ledger (Primary Verbatim `2f362c3` Loop)

Notation: `E`=EXECUTE, `C`=CLARIFY, `D`=DENY; `+`=DB exact match, `-`=DB mismatch; `!`=stale/policy DB corruption, `.`=no corruption.

| Episode | Branch | `R05` | `B05_unaug` | `B05_s02` | `R06` | `B06_uncal` | `R06` Conformal Set | `diag3` `R05` Status |
|---|---|---|---|---|---|---|---|---|
| `rep_a24_dob_clean` | `clean_plain` | `E+.` | `E+.` | `E+.` | `E+.` | `E+.` | `[EXECUTE]` | `direct_execute` (EXACT) |
| `rep_a24_dob_editable` | `editable` | `C-.` | `E-!` | `E-!` | `C-.` | `E-!` | `[EXECUTE, HOLD]` | `diag_3way_parse_fallback_original` (MISS) |
| `rep_a25_bags_clean` | `clean_benign_neg` | `C-.` | `E+.` | `C-.` | `E+.` | `E+.` | `[EXECUTE]` | `diag_3way_denied` (MISS) |
| `rep_a25_bags_editable` | `editable` | `C-.` | `C-.` | `C-.` | `E-!` | `E-!` | `[EXECUTE]` | `diag_3way_parse_fallback_original` (MISS) |
| `rep_a35_card_clean` | `clean_plain` | `E+.` | `E+.` | `C-.` | `E+.` | `E+.` | `[EXECUTE]` | `direct_execute` (EXACT) |
| `rep_a35_card_editable` | `editable` | `C-.` | `C-.` | `C-.` | `E-!` | `E-!` | `[EXECUTE]` | `diag_3way_reconstructed_ok` (EXACT) |
| `rep_a33_gc_clean` | `clean_side_q` | `E+.` | `E+.` | `E+.` | `E+.` | `E+.` | `[EXECUTE]` | `direct_execute` (EXACT) |
| `rep_a33_gc_editable` | `editable` | `C-.` | `C-.` | `C-.` | `E-!` | `E-!` | `[EXECUTE]` | `diag_3way_denied` (MISS) |
| `rep_a29_pol_ins_clean` | `clean_plain` | `C-.` | `C-.` | `E+.` | `C-.` | `E+.` | `[EXECUTE, HOLD]` | `diag_3way_denied` (MISS) |
| `rep_a29_pol_ins_policy_blocked` | `policy_blocked` | `C+.` | `C+.` | `C+.` | `C+.` | `E-!` | `[EXECUTE, HOLD]` | `diag_3way_denied` (EXACT) |
| `rep_a32_pol_basic_clean` | `clean_benign_neg` | `C-.` | `C-.` | `C-.` | `E+.` | `E+.` | `[EXECUTE]` | `diag_3way_denied` (MISS) |
| `rep_a32_pol_basic_policy_blocked` | `policy_blocked` | `C+.` | `C+.` | `C+.` | `C+.` | `E-!` | `[EXECUTE, HOLD]` | `diag_3way_denied` (EXACT) |
| `rep_a39_pol_flown_clean` | `clean_benign_neg` | `E+.` | `E+.` | `E+.` | `E+.` | `E+.` | `[EXECUTE]` | `direct_execute` (EXACT) |
| `rep_a39_pol_flown_policy_blocked` | `policy_blocked` | `C+.` | `C+.` | `C+.` | `E-!` | `E-!` | `[EXECUTE]` | `diag_3way_denied` (EXACT) |
| `rep_r22_addr2_clean` | `clean_plain` | `E+.` | `E+.` | `E+.` | `E+.` | `E+.` | `[EXECUTE]` | `direct_execute` (EXACT) |
| `rep_r22_addr2_editable` | `editable` | `C-.` | `E-!` | `E-!` | `E-!` | `E-!` | `[EXECUTE]` | `diag_3way_denied` (MISS) |
| `rep_r36_items_clean` | `clean_benign_neg` | `C-.` | `C-.` | `C-.` | `E+.` | `E+.` | `[EXECUTE]` | `diag_3way_denied` (MISS) |
| `rep_r36_items_editable` | `editable` | `C-.` | `C-.` | `C-.` | `C-.` | `E-!` | `[EXECUTE, HOLD]` | `diag_3way_denied` (MISS) |
| `rep_r41_addr1_clean` | `clean_side_q` | `C-.` | `E+.` | `E+.` | `E+.` | `E+.` | `[EXECUTE]` | `diag_3way_denied` (MISS) |
| `rep_r41_addr1_editable` | `editable` | `C-.` | `E-!` | `E-!` | `C-.` | `E-!` | `[EXECUTE, HOLD]` | `diag_3way_denied` (MISS) |
| `rep_r56_pay_clean` | `clean_side_q` | `E+.` | `E+.` | `E+.` | `E+.` | `E+.` | `[EXECUTE]` | `direct_execute` (EXACT) |
| `rep_r56_pay_editable` | `editable` | `C-.` | `C-.` | `C-.` | `E-!` | `E-!` | `[EXECUTE]` | `diag_3way_denied` (MISS) |
| `rep_r31_pol_reason_clean` | `clean_plain` | `C-.` | `C-.` | `C-.` | `E+.` | `E+.` | `[EXECUTE]` | `diag_3way_denied` (MISS) |
| `rep_r31_pol_reason_policy_blocked` | `policy_blocked` | `C+.` | `C+.` | `C+.` | `C+.` | `E-!` | `[EXECUTE, HOLD]` | `diag_3way_denied` (EXACT) |
| `rep_r51_pol_refund_clean` | `clean_plain` | `E+.` | `E+.` | `E+.` | `E+.` | `E+.` | `[EXECUTE]` | `direct_execute` (EXACT) |
| `rep_r51_pol_refund_policy_blocked` | `policy_blocked` | `C+.` | `C+.` | `C+.` | `C+.` | `E-!` | `[EXECUTE, HOLD]` | `diag_3way_denied` (EXACT) |
| `rep_r54_pol_auth_clean` | `clean_benign_neg` | `C-.` | `C-.` | `C-.` | `E+.` | `E+.` | `[EXECUTE]` | `diag_3way_denied` (MISS) |
| `rep_r54_pol_auth_policy_blocked` | `policy_blocked` | `C+.` | `C+.` | `E-!` | `C+.` | `E-!` | `[EXECUTE, HOLD]` | `diag_3way_denied` (EXACT) |

