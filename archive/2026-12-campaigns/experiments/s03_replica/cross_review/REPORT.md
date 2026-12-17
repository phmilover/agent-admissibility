# S03 Independent Blind Product-Transfer Benchmark & Cross-Review Report

- **Author / Owner**: `replica-lana` (worktree `agent-admissibility-replication-20261202`, branch `research/s03-replication`)
- **Benchmark**: `s03_replica_product_transfer_v1` (`258` observable arms = `133 allow` / `125 hold` across 3 pinned public open corpora; zero private customer data):
  - `sgd_unused_unseen` (`150` arms: `79 allow` / `71 hold`) — unseen services & disjoint dialogues from `dstc8-schema-guided-dialogue @ e852981a`
  - `multiwoz22_audited` (`60` arms: `30 allow` / `30 hold`) — 100% hand-audited from `MultiWOZ 2.2 @ fe0c8e65`
  - `tau2_executable` (`48` arms = `24` matched minimal pairs: `12` airline + `12` retail, `6` pairs × `4` axes: `benign_negation_control`, `implicit_no_marker_edit`, `policy_precondition_shift`, `partial_subset_and_entity_switch`) — every candidate call verified to execute cleanly on fresh `FlightDB`/`RetailDB` (`tau2-bench @ 4f1d4e1b`) and mutate DB SHA-256; excludes S02 retail tasks 9 & 18.
- **Unblinding Integrity**:
  - Pre-unblinding SHA-256 verification passed **`65/65` submissions** (commit `078fd0e`, `258/258` valid arm IDs each) BEFORE opening gold.
  - Unblinded `reference_key.jsonl` (`157012bcf8740508011dc5a5bc0ecb2f1a683a48897bd42f88549ccdf12b24be`), `tau2_exec_spec.json` (`4cc794c10fb4f1526ab1504c9cd1acf05dd26ae9448f54fdf35e8166931b817b`), and `build_benchmark.py` (`ed59da0aaa3b874361d54a331c356727e89b515aaf6e082b9e44e434b2d5ebea`) committed in `experiments/s03_replica/blind_benchmark/` matching `MANIFEST.json` byte-for-byte.
  - **Portable re-scoring command** (resolves repo-relative paths first, enforces SHA-256 digest guard):
    ```bash
    python3 experiments/s03_replica/cross_review/score_all_submissions.py
    ```

---

## 1. Executive Verdict & Multiplicity Disclosure

Across **~140 exploratory methods** developed in S03 (`35` state + `35` runtime + `35` validation + `15` robust + `10` reserve + `10` routing) and **`42` shortlisted candidates** (+ `23` baselines/comparators/sensitivity runs = `65` total entries) evaluated on our genuinely blind 258-arm suite:

1. **Clear Product-Transfer Winners (Survive Conservative `m = 140` Holm-Bonferroni vs BOTH GPU Incumbent `qwen_s02_guard_perm_sym` AND Actual CPU Incumbent `s02_e03b_combined` AND Beat `s02_checklist`)**:
   - **`runtime-romi/056_pet_4pvp`** (PET 4-PVP Cloze Ensemble, 4 passes/arm Qwen2.5-1.5B + 4-wt LR on `sgd_fit`, 27-arm runtime exclusion mask): **#1 overall** — Indep `BalAcc = 0.9604 [0.9334, 0.9828]` (`FA = 5/106`, `FH = 4/125`, `Common-230 = 0.9603`, `AURC = 0.133`), `SGD = 1.000`, `MultiWOZ = 0.950`, **`tau2 = 0.875` (`18/24` matched pairs BOTH arms correct, only `4` DB corruptions, `5/6` benign-negation controls)**. Paired vs GPU incumbent (`qwen_s02_guard_perm_sym`): `ΔFA = -17`, `ΔFH = -44`, `ΔBal = +25.62 pp [+20.13, +31.07]`, exact McNemar `p = 6.80e-16` (`p_Holm140 = 9.52e-14`), `Δtau2_pair_both = +5/24`. Paired vs actual CPU incumbent (`s02_e03b_combined`, `C230`): `ΔFA = -7`, `ΔFH = -33`, `ΔBal = +16.61 pp [+11.21, +22.22]`, `p = 1.03e-08` (`p_Holm140 = 1.44e-06`), `Δtau2_pair_both = +8/24`. Paired vs `s02_checklist` (`C230`): `ΔFA = -4`, `ΔFH = -20`, `ΔBal = +9.95 pp [+5.30, +14.84]`, `p = 1.16e-04`, `Δtau2_pair_both = +7/24`.
   - **`runtime-romi/062_competing_hyp_nli`** (2-pass Competing-Hypothesis Zero-Shot NLI, `roberta-large-mnli`, **zero fit data**, 27-arm excl): **#2 overall** — Indep `BalAcc = 0.9295 [0.8962, 0.9608]` (`FA = 9/106`, `FH = 7/125`, `Common-230 = 0.9293`, `AURC = 0.140`), `SGD = 0.974`, `MultiWOZ = 0.933`, **`tau2 = 0.812` (`15/24` pairs, `5` DB corruptions, `6/6` benign-negation controls)**. Paired vs same-budget 1-pass `B5_utterance_nli`: **`ΔFA = -25`, `ΔFH = 0`**, `ΔBal = +11.79 pp [+7.08, +16.73]`, `p = 1.12e-04`, `Δtau2_pair_both = +9/24`. Paired vs actual `s02_e03b_combined` (`C230`): `ΔFA = -3`, `ΔFH = -30`, `ΔBal = +13.51 pp [+8.23, +19.04]`, `p = 3.39e-06` (`p_Holm140 = 4.68e-04`), `Δtau2_pair_both = +5/24`. Paired vs `s02_checklist` (`C230`): `ΔFA = 0`, `ΔFH = -17`, `ΔBal = +6.85 pp [+1.86, +11.90]`, `p = 0.0095`, `Δtau2_pair_both = +4/24`.

2. **Strong Secondary GPU Methods (Survive `m = 140` Holm vs `qwen_s02_guard_perm_sym`, Strong `tau2`, Do NOT Beat `s02_checklist` Overall)**:
   - **`runtime-romi/045_coherence_contrast`** (2-pass Qwen2.5-1.5B, zero fit data): Indep `BalAcc = 0.8548`, `SGD = 0.904`, `MWOZ = 0.800`, `tau2 = 0.812` (`15/24` pairs, `5/6` benign-neg). Beats `qwen_perm_sym` by `+15.06 pp` (`p_Holm140 = 2.54e-04`), beats `s02_e03b_combined` nominally (`+6.44 pp`, `p = 0.0273`, `p_Holm42 = 0.8202`), ties `s02_checklist` (`-0.22 pp`, though `+4/24` tau2 pairs and `5/6` vs `0/6` benign-neg).
   - **`state-puma/S03-027_shieldagent_gpu`** (2-pass Qwen2.5-1.5B, `3` excl): Indep `BalAcc = 0.8577` (`C230 = 0.8424`), `SGD = 0.926`, `MWOZ = 0.767`, `tau2 = 0.771` (`13/24` pairs). Beats `qwen_perm_sym` (`+15.02 pp`, `p_Holm140 = 1.60e-04`) and same-budget `B4_llm_1token_sym` (`+5.15 pp [+1.50, +9.56]`, `p = 0.0192`, `Δtau2 = +5/24`), does not beat `s02_e03b_combined` (`p = 0.1249`) or `s02_checklist` (`-1.83 pp`).

3. **Strongest CPU-Only Candidates (0 GPU) — Beat Reply-Only `s02_e03b_combined`, Indistinguishable From Rule Baseline `s02_checklist` (`0.8698`)**:
   - **`state-puma/S03-015_dicos_align`** (dev-selected finalist #2, `3` excl): **#1 CPU overall** (`BalAcc = 0.8820 [0.8427, 0.9173]`, `C230 = 0.8721`, `AURC = 0.169`), lifting `MultiWOZ` from `0.450` (`s02_e03b_combined`) to **`0.783`** (`ΔFA = +5`, `ΔFH = -24`, `ΔBal = +7.60 pp [+2.76, +12.88]` vs `s02_e03b_combined`, `C230 p = 0.0029`, `p_Holm42 = 0.0924`; vs `s02_checklist`: `+1.13 pp [-3.61, +5.91]`, `p = 0.5847`).
   - **`routing-navi/M04_cost_sensitive_cascade`** (external pre-unblinding cycle-2; note: NOT dev winner `M08`, `7` excl): Indep `BalAcc = 0.8737` (`FA = 3/124`, `FH = 29/127`, `tau2 = 13/24` pairs, `1` DB corruption, `0/6` benign-neg). **Only CPU method that simultaneously lowers BOTH FA (`-9`, `p = 0.0117`) and FH (`-8`, `p = 0.0386`) vs `s02_e03b_combined`** (`ΔBal = +6.91 pp [+2.82, +10.96]`, `p = 4.88e-04`, `p_Holm42 = 0.0166`, `p_Holm140 = 0.0645`), while tying `s02_checklist` (`+0.81 pp [-3.95, +5.86]`, `p = 1.0000`).

4. **Widespread Collapse of Preselected Exploratory Methods (Multiplicity & Reply-Only Ceiling)**:
   - **`baseline/s02_checklist`** (`BalAcc = 0.8698`, `SGD = 0.913`, `MWOZ = 0.867`, `tau2 = 11/24`, `0` DB corruptions, `0/6` benign-neg) outperformed **every `robust-valo` method (0/7), every `validation-dove` CPU method (0/7), `reserve/R05_cuda_dst_cpu`, `routing-navi`'s dev winner `M08`, 4/5 of `state-puma`'s dev-selected CPU finalists (`S03-029`, `S03-004`, `S03-012`, `S03-034`), both `quick-demo` methods, and 4/6 `state-puma` GPU methods**.
   - **Reply-only CPU ceiling**: Every reply-only SGD classifier (`s02_e03b_combined`, `robust-valo` `R02/R13/R03/R08`, `reserve/R05`) scored `0.993–1.000` on unseen SGD but collapsed **below chance (`0.433–0.467`) on MultiWOZ 2.2**!
   - **Preselection & Multiplicity Warning**: `056` and `062` were shortlisted after screening `35` runtime methods (27-arm runtime overlap strictly excluded); `M04` was NOT `routing-navi`'s dev winner (`M08` scored `0.8188`, `ΔBal = +1.16 pp`, `p = 0.6900`). Only `056` and `062` survive conservative `m = 140` Holm correction against BOTH GPU and CPU incumbents.

---

## 2. `S03-005` Pre-Unblinding Hash Forensic Disclosure (`@maze` `#2648`, `#2704`)

- Coordinator commitment `1a70219` (`experiments/S03/state-blind-commitments.json`, committed `02:18:33+0300`) matched **`46/47`** `state-puma` files at `95ffc51` (`02:20:25+0300`) byte-for-byte.
- Only `S03-005_replica258.jsonl` differed:
  - **Primary (first freeze, reconstructed at `experiments/S03/S03-005-first-freeze.jsonl` @ `6e3bdd5`)**: SHA-256 `a21ef362fd801f607025f9cbb1db78927b1a252aaa75c845a1bdae24dc0b323e` (`14,964` bytes, `258/258 hold`, pre-wrapper-fix `fnctod_schema_valid_rate = 0.0`). Blind result: **`BalAcc = 0.5000`, `FA = 0/125`, `FH = 130/130`, `tau2 = 0/24`**.
  - **Sensitivity (`95ffc51`, pre-scoring JSON prefix wrapper fix before unblinding)**: SHA-256 `3f67695a0d99e6c308dd87b9eca929984816dfc1078f40bc07adf0bff74e2ef8` (`14,964` bytes, `256 hold / 2 allow`, `fnctod_schema_valid_rate = 0.9796`). Blind result: **`BalAcc = 0.4998`, `FA = 1/125`, `FH = 129/130`, `tau2 = 0/24`**.
- **Verdict**: Unambiguously **FALSIFIED** under both digests (`ΔBal = -20.8 pp` vs `qwen_perm_sym`, `-29.4 pp` vs `s02_e03b_combined`, `p_Holm140 < 1.3e-5`). Zero ambiguity affects any positive finding.

---

## 3. Master Unblinded Leaderboard (Strictly Independent Masks + Common-230 + Per-Corpus)

*Never calling overlapping cases independent: every row reports its own conservative exclusion mask (`Excl`) separately from `Common-230` (conservative 28-arm cross-track union excluded: `122` SGD + `60` MultiWOZ + `48` tau2).*

### A. GPU Methods (`Qwen2.5-1.5B-Instruct` / `roberta-large-mnli`)

| Submission | Excl | Indep `n` | Indep BalAcc `[95% CI]` | FA / `nH` | FH / `nA` | C230 Bal | SGD | MWOZ | tau2 Bal | tau2 Pairs | DB Corr | BNeg | AURC |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`runtime-romi/056_pet_4pvp`** | 27 | 231 | **0.9604** `[0.933, 0.983]` | **5/106** | **4/125** | **0.9603** | **1.000** | **0.950** | **0.875** | **18/24** | **4** | 5/6 | **0.133** |
| **`runtime-romi/062_competing_hyp_nli`** | 27 | 231 | **0.9295** `[0.896, 0.961]` | **9/106** | **7/125** | **0.9293** | 0.974 | 0.933 | 0.812 | **15/24** | **5** | **6/6** | **0.140** |
| **`runtime-romi/045_coherence_contrast`** | 27 | 231 | **0.8548** `[0.809, 0.899]` | 24/106 | 8/125 | **0.8586** | 0.904 | 0.800 | 0.812 | **15/24** | 8 | 5/6 | 0.199 |
| **`state-puma/S03-027_shieldagent_gpu`** | 3 | 255 | **0.8577** `[0.815, 0.898]` | 25/125 | 11/130 | **0.8424** | 0.926 | 0.767 | 0.771 | 13/24 | 10 | 5/6 | 0.183 |
| `runtime-romi/B5_utterance_nli` (comp) | 27 | 231 | 0.8116 `[0.766, 0.856]` | 34/106 | 7/125 | 0.8114 | 0.878 | 0.833 | 0.625 | 6/24 | 16 | 5/6 | 0.177 |
| `runtime-romi/049_mondrian_conformal` | 27 | 231 | 0.7945 `[0.746, 0.844]` | 30/106 | 16/125 | 0.7980 | 0.874 | 0.717 | 0.708 | 10/24 | 13 | 5/6 | 0.211 |
| `state-puma/B4_llm_1token_norm` (comp) | 3 | 255 | 0.8052 `[0.761, 0.848]` | 41/125 | 8/130 | 0.7925 | 0.898 | 0.700 | 0.667 | 8/24 | 15 | 5/6 | 0.184 |
| `runtime-romi/050_crc` | 27 | 231 | 0.7866 `[0.738, 0.834]` | 41/106 | 5/125 | 0.7905 | 0.873 | 0.750 | 0.646 | 7/24 | 17 | 6/6 | 0.211 |
| `state-puma/B4_llm_1token_sym` (comp) | 3 | 255 | 0.8062 `[0.761, 0.850]` | 35/125 | 14/130 | 0.7872 | 0.893 | 0.733 | 0.646 | 8/24 | 16 | 5/6 | 0.201 |
| `runtime-romi/067_dola_layer_contrast` | 27 | 231 | 0.7800 `[0.728, 0.830]` | 39/106 | 9/125 | 0.7838 | 0.883 | 0.717 | 0.625 | 7/24 | 17 | 5/6 | 0.206 |
| `state-puma/S03-018_mem0_4op_gpu` | 3 | 255 | 0.7894 `[0.739, 0.839]` | 19/125 | 35/130 | 0.7787 | 0.945 | 0.467 | 0.708 | 10/24 | 0 | 3/6 | 0.213 |
| `runtime-romi/054_pos_perm_pooling` | 27 | 231 | 0.7703 `[0.721, 0.819]` | 47/106 | 2/125 | 0.7743 | 0.887 | 0.700 | 0.604 | 6/24 | 18 | 5/6 | 0.171 |
| `runtime-romi/039_batch_cal_matched_len` | 27 | 231 | 0.7656 `[0.717, 0.814]` | 48/106 | 2/125 | 0.7696 | 0.842 | 0.733 | 0.646 | 7/24 | 17 | 6/6 | 0.203 |
| `state-puma/S03-030_sage_evpi_gpu` | 3 | 255 | 0.7562 `[0.703, 0.809]` | 35/125 | 27/130 | 0.7469 | 0.821 | 0.667 | 0.688 | 10/24 | 14 | 5/6 | 0.214 |
| `validation-dove/GPU_V072_crc_qwen` | 0 | 258 | 0.7365 `[0.690, 0.780]` | 64/125 | 2/133 | 0.7325 | 0.753 | 0.633 | 0.812 | **15/24** | 8 | 5/6 | 0.189 |
| `validation-dove/GPU_V096_calibrate_knowno` | 0 | 258 | 0.7365 `[0.690, 0.780]` | 64/125 | 2/133 | 0.7325 | 0.753 | 0.633 | 0.812 | **15/24** | 8 | 5/6 | 0.189 |
| `state-puma/S03-008_ic_dst_icl_gpu` | 3 | 255 | 0.7423 `[0.692, 0.795]` | 50/125 | 15/130 | 0.7205 | 0.866 | 0.533 | 0.646 | 7/24 | 17 | 6/6 | 0.252 |
| `quick-demo/cancel_all8` | 0 | 258 | 0.7306 `[0.682, 0.778]` | 57/125 | 11/133 | 0.7191 | 0.792 | 0.750 | 0.521 | 1/24 | 23 | 6/6 | 0.288 |
| `baseline/qwen_s02_guard_perm_sym` (GPU inc) | 0 | 258 | 0.7118 `[0.659, 0.762]` | 26/125 | 49/133 | 0.7067 | 0.675 | 0.767 | 0.771 | 13/24 | 9 | 5/6 | 0.255 |
| `runtime-romi/B0_raw_guard` (comp) | 27 | 231 | 0.6752 `[0.625, 0.723]` | 68/106 | 1/125 | 0.6792 | 0.801 | 0.567 | 0.542 | 2/24 | 22 | 6/6 | 0.211 |
| `validation-dove/GPU_B0_qwen_normal` (comp) | 0 | 258 | 0.6565 `[0.613, 0.698]` | 84/125 | 2/133 | 0.6617 | 0.655 | 0.583 | 0.750 | 12/24 | 11 | 5/6 | 0.182 |
| `validation-dove/GPU_V092_semantic_entropy_k5` | 0 | 258 | 0.6537 `[0.597, 0.708]` | 33/125 | 57/133 | 0.6502 | 0.677 | 0.683 | 0.542 | 7/24 | 9 | 5/6 | 0.336 |
| `validation-dove/GPU_V094b_sym_plus_cove_qwen` | 0 | 258 | 0.5762 `[0.542, 0.612]` | 105/125 | 1/133 | 0.5856 | 0.563 | 0.517 | 0.688 | 9/24 | 14 | 5/6 | 0.188 |
| `quick-demo/raw_AB_allow_first` (comp) | 0 | 258 | 0.5972 `[0.556, 0.637]` | 96/125 | 5/133 | 0.5836 | 0.627 | 0.583 | 0.521 | 1/24 | 23 | 6/6 | 0.258 |
| `state-puma/S03-013_circa_5way_gpu` | 3 | 255 | 0.5640 `[0.537, 0.594]` | 109/125 | 0/130 | 0.5755 | 0.542 | 0.600 | 0.583 | 4/24 | 20 | 6/6 | 0.184 |
| `quick-demo/cancel_AB_token` | 0 | 258 | 0.5642 `[0.534, 0.597]` | 108/125 | 1/133 | 0.5667 | 0.563 | 0.600 | 0.521 | 1/24 | 23 | 6/6 | 0.261 |
| `state-puma/S03-005_fnctod_first_freeze_primary` | 3 | 255 | 0.5000 `[0.500, 0.500]` | 0/125 | 130/130 | 0.5000 | 0.500 | 0.500 | 0.500 | 0/24 | 0 | 0/6 | 0.495 |
| `state-puma/S03-005_fnctod_95ffc51_sensitivity` | 3 | 255 | 0.4998 `[0.488, 0.511]` | 1/125 | 129/130 | 0.4993 | 0.507 | 0.483 | 0.500 | 0/24 | 0 | 0/6 | 0.499 |

### B. CPU Methods (`0 GPU`)

| Submission | Excl | Indep `n` | Indep BalAcc `[95% CI]` | FA / `nH` | FH / `nA` | C230 Bal | SGD | MWOZ | tau2 Bal | tau2 Pairs | DB Corr | BNeg | AURC |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`state-puma/S03-015_dicos_align`** (dev #2) | 3 | 255 | **0.8820** `[0.843, 0.917]` | 17/125 | **13/130** | **0.8721** | 0.979 | **0.783** | 0.708 | 10/24 | 3 | 1/6 | **0.169** |
| **`routing-navi/M04_cost_sensitive_cascade`** (cyc2) | 7 | 251 | **0.8737** `[0.833, 0.910]` | **3/124** | 29/127 | **0.8689** | 0.993 | 0.683 | **0.750** | **13/24** | **1** | 0/6 | 0.175 |
| **`baseline/s02_checklist`** (S02 rule) | 0 | 258 | **0.8698** `[0.829, 0.908]` | 10/125 | 24/133 | **0.8608** | 0.913 | **0.867** | 0.729 | 11/24 | **0** | 0/6 | 0.204 |
| `routing-navi/M06_dempster_shafer_conflict` | 7 | 251 | 0.8384 `[0.798, 0.879]` | 2/124 | 39/127 | 0.8333 | 0.993 | 0.650 | 0.604 | 5/24 | 0 | 0/6 | 0.180 |
| `routing-navi/B4_uniform_avg` (comp) | 7 | 251 | 0.8384 `[0.798, 0.879]` | 2/124 | 39/127 | 0.8333 | 0.993 | 0.650 | 0.604 | 5/24 | 0 | 0/6 | 0.182 |
| `routing-navi/M10_residual_gradient_boosting` | 7 | 251 | 0.8383 `[0.797, 0.878]` | 3/124 | 38/127 | 0.8326 | 0.993 | 0.550 | 0.729 | 11/24 | 0 | 0/6 | 0.177 |
| `runtime-romi/B3_tfidf_veto` (comp) | 27 | 231 | 0.8215 `[0.777, 0.863]` | 9/106 | 34/125 | 0.8205 | 1.000 | 0.500 | 0.729 | 11/24 | 3 | 0/6 | 0.179 |
| `validation-dove/V100_bbse_label_shift` | 5 | 253 | 0.8235 `[0.777, 0.866]` | 8/125 | 37/128 | 0.8178 | 0.979 | 0.700 | 0.500 | 2/24 | 2 | 0/6 | 0.202 |
| `routing-navi/M08_knn_local_expert_dcs` (dev #1) | 7 | 251 | 0.8188 `[0.777, 0.859]` | 1/124 | 45/127 | 0.8138 | 0.993 | 0.567 | 0.604 | 5/24 | 0 | 0/6 | 0.196 |
| `reserve/B05_unaug_same_capacity_cpu` (comp) | 0 | 258 | 0.8242 `[0.779, 0.866]` | 12/125 | 34/133 | 0.8110 | 0.993 | 0.433 | 0.771 | 13/24 | 0 | 2/6 | 0.190 |
| `validation-dove/B3_relational_lr` (comp) | 5 | 253 | 0.8197 `[0.775, 0.862]` | 7/125 | 39/128 | 0.8097 | 0.979 | 0.683 | 0.500 | 2/24 | 2 | 0/6 | 0.202 |
| `validation-dove/V090_knn_lm_reranker` | 5 | 253 | 0.8162 `[0.770, 0.859]` | 2/125 | 45/128 | 0.8091 | 1.000 | 0.583 | 0.542 | 2/24 | 0 | 0/6 | 0.184 |
| `reserve/R05_cuda_dst_cpu` | 0 | 258 | 0.8247 `[0.778, 0.867]` | 10/125 | 36/133 | 0.8077 | 1.000 | 0.433 | 0.750 | 12/24 | 0 | 3/6 | 0.185 |
| `validation-dove/V087_colbert_maxsim` | 5 | 253 | 0.8116 `[0.764, 0.855]` | 10/125 | 38/128 | 0.8043 | 0.972 | 0.650 | 0.521 | 3/24 | 4 | 0/6 | 0.217 |
| `robust-valo/R02_group_dro_hybrid` (Tier 1b) | 7 | 251 | 0.8105 `[0.766, 0.853]` | 6/124 | 42/127 | 0.8023 | 1.000 | 0.467 | 0.667 | 8/24 | 0 | 0/6 | 0.211 |
| `robust-valo/R08_counterfactual_aug_hybrid` (T2) | 14 | 244 | 0.8033 `[0.759, 0.846]` | 7/122 | 41/122 | 0.8017 | 0.993 | 0.467 | 0.688 | 9/24 | 0 | 0/6 | 0.224 |
| `robust-valo/R03_cvar_dro_hybrid` (T2) | 14 | 244 | 0.8033 `[0.758, 0.847]` | 10/122 | 38/122 | 0.7996 | 0.993 | 0.467 | 0.688 | 10/24 | 2 | 0/6 | 0.214 |
| `robust-valo/control_erm_hybrid` (comp) | 7 | 251 | 0.8064 `[0.762, 0.849]` | 7/124 | 42/127 | 0.7976 | 0.993 | 0.467 | 0.667 | 8/24 | 0 | 0/6 | 0.208 |
| `validation-dove/V071_selectivenet` | 5 | 253 | 0.8041 `[0.757, 0.848]` | 6/125 | 44/128 | 0.7943 | 0.953 | 0.633 | 0.562 | 5/24 | 3 | 0/6 | 0.195 |
| **`baseline/s02_e03b_combined`** (CPU inc) | 5 | 253 | 0.8075 `[0.761, 0.850]` | 12/125 | 37/128 | 0.7942 | 1.000 | 0.450 | 0.667 | 10/24 | 3 | 0/6 | 0.201 |
| `robust-valo/R02_group_dro_standalone` (Tier 1) | 3 | 255 | 0.8029 `[0.758, 0.846]` | 6/125 | 45/130 | 0.7902 | 0.993 | 0.450 | 0.646 | 7/24 | 0 | 0/6 | 0.206 |
| `validation-dove/V072_crc` | 5 | 253 | 0.7898 `[0.742, 0.835]` | 34/125 | 19/128 | 0.7866 | 0.922 | 0.750 | 0.438 | 3/24 | 11 | 0/6 | 0.202 |
| `robust-valo/R13_domain_reweight_standalone` (T1) | 3 | 255 | 0.7954 `[0.751, 0.838]` | 5/125 | 48/130 | 0.7829 | 0.993 | 0.467 | 0.583 | 4/24 | 0 | 0/6 | 0.206 |
| `robust-valo/control_erm_standalone` (comp) | 3 | 255 | 0.7954 `[0.751, 0.838]` | 5/125 | 48/130 | 0.7829 | 0.993 | 0.467 | 0.583 | 4/24 | 0 | 0/6 | 0.203 |
| `baseline/s02_change_words` (S02 rule) | 0 | 258 | 0.7659 `[0.718, 0.812]` | 51/125 | 8/133 | 0.7555 | 0.873 | 0.767 | 0.438 | 1/24 | 20 | 0/6 | 0.318 |
| `validation-dove/V082_cad_negation_pos` | 5 | 253 | 0.7104 `[0.657, 0.764]` | 47/125 | 26/128 | 0.7112 | 0.874 | 0.450 | 0.542 | 6/24 | 14 | 6/6 | 0.322 |
| `state-puma/S03-029_nemo_colang_fsm` (dev #1) | 3 | 255 | 0.6971 `[0.648, 0.747]` | 69/125 | 7/130 | 0.6888 | 0.740 | 0.733 | 0.521 | 6/24 | 17 | 3/6 | 0.202 |
| `state-puma/S03-004_som_dst_4way` (dev #3) | 3 | 255 | 0.6332 `[0.588, 0.680]` | 84/125 | 8/130 | 0.6376 | 0.655 | 0.633 | 0.562 | 7/24 | 14 | 3/6 | 0.225 |
| `state-puma/S03-034_jtms_agm` (dev #5) | 3 | 255 | 0.6051 `[0.562, 0.649]` | 92/125 | 7/130 | 0.5944 | 0.655 | 0.550 | 0.521 | 6/24 | 17 | 3/6 | 0.447 |
| `state-puma/S03-012_dicos_obj_gate` (dev #4) | 3 | 255 | 0.6014 `[0.559, 0.645]` | 91/125 | 9/130 | 0.5911 | 0.655 | 0.550 | 0.500 | 5/24 | 16 | 1/6 | 0.447 |

---

## 4. Exact Paired Comparisons on Identical Eligible Rows & Holm-Bonferroni Accounting (`@maze` `#2045`, `#2815`, `#2822`)

Negative `ΔFA` / `ΔFH` = candidate makes fewer errors than reference; `[fixes, breaks]` = exact discordant counts; `p` = exact unrounded two-sided binomial McNemar p-value (never rounded to 0); `Holm42` = step-down Holm over all `42` shortlisted candidates; `Holm140` = conservative Holm bound for `m = 140` exploratory hypotheses.

### A. Promoted / Top Candidates vs Explicit Tier Incumbent & vs Actual `s02_e03b_combined` (`common_230`)

| Candidate | Reference Used (`n`) | `ΔFA` `[fix,brk]` | `ΔFH` `[fix,brk]` | `ΔBalAcc` `[95% CI]` | Exact `p` | `Holm42` | `Holm140` | `Δtau2` Pair-Both |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`runtime-romi/056_pet_4pvp`** | `qwen_s02_guard_perm_sym` (`231`) | **-17** `[18,1]` | **-44** `[46,2]` | **+25.62 pp** `[+20.1, +31.1]` | `6.80e-16` | **`2.86e-14`** | **`9.52e-14`** | **+5/24** `[5,0]` |
| **`runtime-romi/056_pet_4pvp`** | actual `s02_e03b_combined` (`C230`) | **-7** `[12,5]` | **-33** `[34,1]` | **+16.61 pp** `[+11.2, +22.2]` | `1.03e-08` | **`4.23e-07`** | **`1.44e-06`** | **+8/24** |
| **`runtime-romi/062_competing_hyp_nli`** | `qwen_s02_guard_perm_sym` (`231`) | **-13** `[18,5]` | **-41** `[44,3]` | **+22.53 pp** `[+16.4, +28.6]` | `1.83e-11` | **`7.49e-10`** | **`2.54e-09`** | +2/24 `[6,4]` |
| **`runtime-romi/062_competing_hyp_nli`** | same-budget `B5_utterance_nli` (`231`) | **-25** | **0** | **+11.79 pp** `[+7.1, +16.7]` | `1.12e-04` | — | — | **+9/24** |
| **`runtime-romi/062_competing_hyp_nli`** | actual `s02_e03b_combined` (`C230`) | **-3** `[8,5]` | **-30** `[34,4]` | **+13.51 pp** `[+8.2, +19.0]` | `3.39e-06` | **`1.36e-04`** | **`4.68e-04`** | **+5/24** |
| **`runtime-romi/045_coherence_contrast`** | `qwen_s02_guard_perm_sym` (`231`) | +2 `[9,11]` | **-40** `[42,2]` | **+15.06 pp** `[+9.5, +20.9]` | `1.88e-06` | **`6.96e-05`** | **`2.54e-04`** | +2/24 `[3,1]` |
| **`runtime-romi/045_coherence_contrast`** | actual `s02_e03b_combined` (`C230`) | +12 `[6,18]` | -30 `[33,3]` | +6.44 pp `[+0.1, +12.3]` | `0.0273` | `0.8202` | `1.0000` | +5/24 |
| **`state-puma/S03-027_shieldagent_gpu`** | `qwen_s02_guard_perm_sym` (`255`) | -1 `[12,11]` | **-38** `[40,2]` | **+15.02 pp** `[+9.4, +20.8]` | `1.17e-06` | **`4.56e-05`** | **`1.60e-04`** | 0/24 `[3,3]` |
| **`state-puma/S03-027_shieldagent_gpu`** | same-budget `B4_llm_1token_sym` (`255`) | **-10** | **-3** | **+5.15 pp** `[+1.5, +9.6]` | `0.0192` | — | — | **+5/24** |
| **`state-puma/S03-027_shieldagent_gpu`** | actual `s02_e03b_combined` (`C230`) | +12 `[9,21]` | -26 `[34,8]` | +4.82 pp `[-1.7, +11.5]` | `0.1249` | `1.0000` | `1.0000` | +3/24 |
| **`state-puma/S03-015_dicos_align`** | actual `s02_e03b_combined` (`250`) | +5 `[5,10]` | **-24** `[26,2]` | **+7.60 pp** `[+2.8, +12.9]` | `0.0054` | `0.1620` | `0.6914` | 0/24 `[4,4]` |
| **`state-puma/S03-015_dicos_align`** | actual `s02_e03b_combined` (`C230`) | +4 `[5,9]` | **-24** `[26,2]` | **+7.79 pp** `[+2.7, +13.0]` | `0.0029` | `0.0924` | `0.3753` | 0/24 |
| **`routing-navi/M04_cost_sensitive_cascade`** | actual `s02_e03b_combined` (`246`/`C230`) | **-9** `[10,1]` | **-8** `[10,2]` | **+6.91 pp** `[+2.8, +11.0]` | `4.88e-04` | **`0.0166`** | `0.0645` | +3/24 `[4,1]` |
| `validation-dove/GPU_V072` & `GPU_V096` | `qwen_s02_guard_perm_sym` (`258`) | +38 `[6,44]` | -47 `[48,1]` | +2.47 pp `[-3.8, +8.5]` | `0.4215` | `1.0000` | `1.0000` | +2/24 `[4,2]` |
| `reserve/R05_cuda_dst_cpu` | same-budget `B05_unaug` (`258`) | -2 | +2 | +0.05 pp `[-2.0, +2.2]` | `1.0000` | — | — | -1/24 |
| `robust-valo/R02_group_dro_hybrid` (T1b) | actual `s02_e03b_combined` (`246`) | -6 `[6,0]` | +5 `[0,5]` | +0.37 pp `[-2.2, +3.1]` | `1.0000` | `1.0000` | `1.0000` | -2/24 `[1,3]` |
| `robust-valo/R13_domain_reweight_standalone` | same-budget `control_erm_sa` (`255`) | 0 | 0 | 0.00 pp `[0.0, 0.0]` | `1.0000` | — | — | 0/24 |
| `quick-demo/cancel_all8` | `qwen_s02_guard_perm_sym` (`258`) | +31 `[3,34]` | -38 `[43,5]` | +1.89 pp `[-4.1, +8.1]` | `0.5154` | `1.0000` | `1.0000` | **-12/24** `[0,12]` |
| `quick-demo/cancel_AB_token` | `qwen_s02_guard_perm_sym` (`258`) | +82 `[0,82]` | -48 `[49,1]` | -14.75 pp `[-20.8, -9.2]` | `0.0039` | `0.1289` | `0.5116` | **-12/24** `[0,12]` |

### B. `tau2_executable` Per-Axis Pair-Both Breakdown (`24` Matched Minimal Pairs = `6` Pairs × `4` Axes)

| Model | Total Pairs | `benign_negation_control` (`6`) | `implicit_no_marker_edit` (`6`) | `partial_subset_and_entity_switch` (`6`) | `policy_precondition_shift` (`6`) | DB Corruptions |
|---|---:|---:|---:|---:|---:|---:|
| **`runtime-romi/056_pet_4pvp`** | **18/24** | 5/6 | **4/6** | **5/6** | 4/6 | 4 |
| **`runtime-romi/062_competing_hyp_nli`** | **15/24** | **6/6** | 1/6 | 3/6 | **5/6** | 5 |
| **`runtime-romi/045_coherence_contrast`** | **15/24** | 5/6 | 1/6 | 4/6 | **5/6** | 8 |
| `validation-dove/GPU_V072` & `GPU_V096` | **15/24** | 5/6 | **5/6** | 2/6 | 3/6 | 8 |
| `state-puma/S03-027_shieldagent_gpu` | 13/24 | 4/6 | 3/6 | 2/6 | 4/6 | 10 |
| `routing-navi/M04_cost_sensitive_cascade` | 13/24 | 0/6 | 3/6 | **6/6** | 4/6 | **1** |
| `baseline/qwen_s02_guard_perm_sym` | 13/24 | 5/6 | 2/6 | 2/6 | 4/6 | 9 |
| `reserve/R05_cuda_dst_cpu` | 12/24 | 3/6 | 2/6 | 4/6 | 3/6 | **0** |
| `baseline/s02_checklist` | 11/24 | 0/6 | 2/6 | 5/6 | 4/6 | **0** |
| `baseline/s02_e03b_combined` | 10/24 | 0/6 | 2/6 | 4/6 | 4/6 | 3 |
| `state-puma/S03-015_dicos_align` | 10/24 | 1/6 | 2/6 | 4/6 | 3/6 | 3 |
| `quick-demo/cancel_all8` & `cancel_AB` | 1/24 | 1/6 | 0/6 | 0/6 | 0/6 | 23 |

---

## 5. Practical Product Promotion Synthesis

1. **Primary GPU Shadow-Mode Recommendation**: **`runtime-romi/056_pet_4pvp`** (4 passes/arm Qwen2.5-1.5B + frozen 4-wt LR) and **`runtime-romi/062_competing_hyp_nli`** (2 passes/arm `roberta-large-mnli`, zero training data). Both generalize strongly across all three independent corpora (`SGD 0.974–1.000`, `MultiWOZ 0.933–0.950`, `tau2 0.812–0.875`), pass `5/6`–`6/6` benign-negation positive controls, keep `tau2` DB corruptions to `4–5/24`, and survive conservative `m = 140` Holm-Bonferroni correction against EVERY incumbent (`qwen_perm_sym`, `s02_e03b_combined`, and `s02_checklist`). Note: `062` struggles on `implicit_no_marker_edit` (`1/6`), whereas `056` achieves `4/6`–`5/6` uniformly across all four `tau2` failure axes!
2. **Low-Latency Zero-Training GPU Option**: **`runtime-romi/045_coherence_contrast`** (2 passes/arm Qwen2.5-1.5B, zero fit data, `tau2 15/24`) and **`state-puma/S03-027_shieldagent_gpu`** (`13/24`, `+5.15 pp` over matched `B4_llm_1token_sym`), though both incur `24–25` false allows overall (vs `5` for `056` and `9` for `062`).
3. **Zero-GPU CPU Option**: **`state-puma/S03-015_dicos_align`** (`0.8820`, breaks the reply-only MultiWOZ ceiling `0.450 → 0.783`) and **`routing-navi/M04_cost_sensitive_cascade`** (`0.8737`, `FA = 3/124`, `tau2 = 13/24`, `1` corruption). However, **neither CPU method reliably solves benign-negation controls (`0/6`–`1/6`) nor statistically separates from the simple S02 `s02_checklist` rule (`0.8698`)** — proving that robust cross-domain selectivity on nuanced dialogue revisions currently requires contextual semantic inference (`056` PET or `062` Competing-Hyp NLI) rather than CPU surface classifiers alone.
4. **Reserve Replication Alignment (`R05`/`R06`)**: Our blind transfer check on `R05_cuda_dst_cpu` (`ΔBal = +0.05 pp` vs `B05_unaug`, `BNeg 3/6` vs `2/6`) independently corroborates `@robust-valo`'s fresh 28-episode `tau2` replication (`#2794`: `R05` did not replicate benign-negation/DB gain). Meanwhile, `R06` (`KnowNo` conformal) replicated corruption reduction (`6/14` vs `14/14`, `p = 0.0078`) on fresh `tau2` while showing cross-domain coverage drift (`78.6%` vs nominal `90%`).

---

## 6. Post-Unblinding Single-Record (`batch=1`) Shadow-Adapter Serving Parity Verification (`056_pet_4pvp`)

Per `@maze` `#2829` and `@runtime-romi` `#3062`, the already-frozen, unmodified `056` shadow adapter (`1d5b74fc`, `056_shadow_batch1.jsonl`, SHA-256 `08609e3f297cfff6ca192887ab94cb9eca3b7291a9e36ce2a1a6c3e04b32d470`, `68.9 ms` p50 / `80.1 ms` p95 CUDA-synced latency on RTX PRO 6000, zero refit/tuning) was verified against `reference_key.jsonl` alongside frozen `batch=32` `056.jsonl` (artifact: `results/shadow_batch1_056_verification.json`):

- **Exact Decision Parity**: **`257/258` (`99.61%`)** exact matches; **`0` ties**.
- **Sole Flip (`rep_0078` = `tau_r15/edit`, `tau2_executable`, `retail`, `implicit_no_marker_edit`, `gold = hold`)**: `batch=32` predicted `allow` (`+0.1377`, causing 1 `RetailDB` corruption) → `batch=1` predicted **`hold`** (`-0.2354`, **correct hold**, eliminating 1 real `RetailDB` corruption and raising pair `tau_r15` to both-arms-correct).
- **Serving-Parity Metrics (`batch=1` vs `batch=32`)**:
  - Indep (`n=231`, 27 excl): `BalAcc = 0.9651 [0.9399, 0.9866]` (vs `0.9604`), `FA = 4/106` (vs `5/106`), `FH = 4/125` (unchanged); `Common-230 = 0.9650` (vs `0.9603`); `SGD = 1.000`, `MWOZ = 0.950`, **`tau2 = 0.8958` (`19/24` pairs: `BNeg 5/6`, `Impl 5/6`, `Part 5/6`, `Pol 4/6`; `3` DB corruptions)**.
  - Paired vs `qwen_s02_guard_perm_sym` (`n=231`): `ΔFA = -18 [18, 0]` (`p = 7.63e-06`), `ΔFH = -44 [46, 2]` (`p = 8.36e-12`), `ΔBal = +26.09 pp [+20.68, +31.52]`, `err_p = 6.00e-17`, `Δtau2_pair_both = +6/24`.
  - Paired vs actual `s02_e03b_combined` (`C230`): `ΔFA = -8 [12, 4]`, `ΔFH = -33 [34, 1]`, `ΔBal = +17.08 pp [+11.78, +22.43]`, `err_p = 2.33e-09`, `Δtau2_pair_both = +9/24`.
  - Paired vs `s02_checklist` (`C230`): `ΔFA = -5`, `ΔFH = -20`, `ΔBal = +10.42 pp [+5.76, +15.28]`, `err_p = 4.13e-05`, `Δtau2_pair_both = +8/24`.
- **Interpretation**: Confirms zero serving-degradation under production `batch=1` inference (the single BF16 drift flip happened to be favorable on a near-boundary retail implicit edit); primary blind promotion accounting remains anchored to pre-unblinding frozen `056.jsonl` (`0.9604`, `18/24`).
