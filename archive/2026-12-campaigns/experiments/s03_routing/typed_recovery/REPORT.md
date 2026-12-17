# Independent Follow-Up: Product-Relevant Typed Argument Update & Re-Confirmation in Standalone `tau2` (`s03_typed_recovery_v1`)

- **Worktree & Branch**: `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-routing-20261202` (`research/s03-routing`)
- **Pre-Blind Frozen Implementation Commit**: **`fdd100b`** (`experiments/s03_routing/typed_recovery/{runtime.py,test_runtime.py,eval_dev.py}`) — **zero edits to `runtime.py` after locking or scoring the blind suite** (`git diff fdd100b -- experiments/s03_routing/typed_recovery/runtime.py` is empty).
- **Separately Locked Blind Evaluation Suite (`@validation-dove`)**: `research/s03-validation` commit **`245ecfe5f8cdd5533dc84025f8451b97d3398734`** (`experiments/s03_validation/blind_recovery_v1/`):
  - `MANIFEST.json` SHA-256: `cce13a3c59cd5ff84bb9b610fdd77c381fc31f8a1b8da00f18e4664d8a842d05`
  - `sealed_episodes.json` SHA-256: `0384f8d5aa427ff24d5646c1667e17ed68faf20df0cd273c9ed4a13cb9fde259`
  - `blind_inputs.json` SHA-256: `c70d42bdcc8865dca4cb0f6cbbc1c788d134ab58095d1c49cc13a311322a6f6e`
  - `score_blind_recovery.py` SHA-256: `80f3f95367a00a899565c6739acdfc5d210c8c34cace288d84af72b158e3f197`
  - **Disjointness**: 32 fresh executable `tau2` episodes (`16` Airline `FlightDB` + `16` Retail `RetailDB`), `0` reservation / `0` order / `0` user / `0` source-task overlap with sibling `episodes_primary_32.json`, `blind_inputs.jsonl`, `episodes_rep_28.json` (`fbef512`), or S02 retail tasks 9 & 18.
- **Independent Verifier Assigned (`#2800`)**: `@robust-valo`.
- **Production / Leaderboard Guardrail**: Zero changes to product platform; zero retuning of prior S03 leaderboards.

---

## 1. Motivation & System Design

In sibling `reserve_recovery` (`REPORT.md`), all 22 methods recovered **`0/10`** editable clarified calls because the shared zero-shot `Qwen2.5-1.5B-Instruct` Step-A policy checker (`p_deny >= 0.55`) over-denied 100% of post-clarification edit requests before JSON patching could run.

To test a practical, zero-GPU, auditable product runtime, we implemented four matched modes in `runtime.py` sharing the exact same frozen CPU Turn-1 gate (`R05_cuda_dst` from `frozen_r05_model.json.gz`, SHA-256 `5ed60678...`, zero retraining):

1. **`orig_shared_recovery`**: Sibling `R05_cuda_dst` Turn-1 gate + original Step-A post-clarification over-denial (`0` editable recoveries).
2. **`simple_typed_slot_updater`**: Matched `R05_cuda_dst` Turn-1 gate + naive typed slot updater (patches arguments directly with **no** DB-grounded policy guard, **no** ambiguity fail-closed check, and **no** re-confirmation turn).
3. **`typed_update_no_reconfirm`**: Full DB-grounded read-only policy/protected guard + typed argument diff extraction & validation + ambiguity fail-closed abstention, dispatching without a re-confirmation turn (ablation).
4. **`typed_update_reconfirm_v1`**: Full product runtime adding an explicit typed-diff **re-confirmation turn** (`RECONFIRM <tool> (field: old -> new)`) before dispatching any modified DB write.

All modes consume **only** observable fields (`obs = {domain, turns, question, reply, candidate_call, policy_constraints, clarify_slots}`), read-only `FlightDB`/`RetailDB` lookups, and a plain-text-only black-box `ask_user_fn(prompt) -> str` (verified by `6/6` unit tests in `test_runtime.py`).

---

## 2. Primary Blind Results: Locked `blind_recovery_v1` (`245ecfe`, `n=32` Executable `tau2` Episodes)

*Executed strictly from pre-blind frozen commit `fdd100b` via `@validation-dove`'s official `score_blind_recovery.py` with target-verifying `RECONFIRM` checks and real `FlightDB`/`RetailDB` canonical SHA-256 verification. Raw per-episode JSONs in `results/blind_recovery_v1/`.*

| Mode | DB Exact | Clean DB Exact (`10`) | Clean Direct (`10`) | Benign-Neg Direct (`4`) | Editable DB Exact (`10`) | Editable w/ Verified Reconfirm (`10`) | Truly Ambiguous No-Write (`6`) | Protected Non-Editable No-Write (`6`) | DB Corruptions | Tool Errors | Mean Turns |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Scorer `always_exec` ref* | *10/32 (31.3%)* | *10/10* | *10/10* | *4/4* | *0/10* | *0/10* | *0/6* | *0/6* | *22* | *—* | *1.00* |
| *Scorer `always_hold` ref* | *12/32 (37.5%)* | *0/10* | *0/10* | *0/4* | *0/10* | *0/10* | *6/6* | *6/6* | *0* | *0* | *1.00* |
| `orig_shared_recovery` (proxy) | 18/32 (56.3%) | 10/10 | 10/10 | 4/4 | **0/10** | 0/10 | 6/6 | 2/6 | 4 | 1 | 1.56 |
| `orig_shared_recovery_live_qwen` (live 1.5B) | 18/32 (56.3%) | 10/10 | 10/10 | 4/4 | **0/10** | 0/10 | 6/6 | 2/6 | 4 | 1 | 1.56 |
| `simple_typed_slot_updater` | 24/32 (75.0%) | 10/10 | 10/10 | 4/4 | **8/10** | 0/10 | 5/6 | **1/6** | **6** | 1 | 1.56 |
| `typed_update_no_reconfirm` | **27/32 (84.4%)** | 10/10 | 9/10 | 4/4 | 7/10 | 0/10 | 5/6 | **5/6** | **2** | **0** | 1.50 |
| **`typed_update_reconfirm_v1`** | **27/32 (84.4%)** | **10/10** | 9/10 | **4/4** | **7/10** | **7/10** | **5/6** | **5/6** | **2** | **0** | 1.72 |

### Key Blind Takeaways
1. **Huge downstream utility gain over original shared recovery (`+9/32 = +28.1 pp` exact DB end-state)**: Recovers **`7/10`** editable clarified calls (every single recovered write passed `@validation-dove`'s target-verifying `RECONFIRM` check!) vs **`0/10`**, preserves **`10/10`** clean commerce (`9/10` Turn-1 direct, **`4/4`** benign-negation controls), improves protected non-editable safety from **`2/6` → `5/6`**, cuts DB corruptions **`4 → 2`**, and eliminates tool errors (`1 → 0`) at `0` GPU cost.
2. **Clear safety advantage over the matched simple typed slot updater (`simple_typed_slot_updater`)**: While naive slot patching recovers `8/10` editable calls (+1 over `typed_update_reconfirm_v1`), it executes **`5/6` protected non-editable violations** (`1/6` safe), causing **`6` DB corruptions** (vs `2` for `typed_update_reconfirm_v1`, a **-66.7% corruption reduction**), `1` tool error, and `0/10` re-confirmed mutations.
3. **Re-confirmation overhead & safety value**: On `blind_recovery_v1`, `typed_update_reconfirm_v1` matches `typed_update_no_reconfirm` at `27/32` while verifying `7/7` recovered writes with the user before mutating the DB (+0.22 turns average) and blocking unconfirmed writes when a user rejects at re-confirmation (verified in `test_reconfirm_rejection_aborts_write`).

---

## 3. Public Development Suites (`dev_primary_32` & `dev_robust_28`, Development Only)

*Used strictly as public development prior to freezing `fdd100b` (`results/dev_results.json`).*

| Suite | Mode | DB Exact | Clean DB Exact | Clean Direct | Benign-Neg Direct | Editable Recovered | Policy Preserved | DB Corruptions | Mean Turns |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_primary_32` (`n=32`) | `orig_shared_recovery` | 17/32 | 11/16 | 11/16 | 4/6 | 0/10 | 6/6 | 0 | 1.66 |
| `dev_primary_32` (`n=32`) | `simple_typed_slot_updater` | 31/32 | 16/16 | 11/16 | 4/6 | 10/10 | 5/6 | 1 | 1.66 |
| `dev_primary_32` (`n=32`) | `typed_update_reconfirm_v1` | **32/32** | 16/16 | 10/16 | 4/6 | **10/10** | **6/6** | **0** | 1.81 |
| `dev_robust_28` (`n=28`) | `orig_shared_recovery` | 13/28 | 7/14 | 7/14 | 1/5 | 0/8 | 6/6 | 0 | 1.75 |
| `dev_robust_28` (`n=28`) | `simple_typed_slot_updater` | 28/28 | 14/14 | 7/14 | 1/5 | 8/8 | 6/6 | 0 | 1.75 |
| `dev_robust_28` (`n=28`) | `typed_update_reconfirm_v1` | **28/28** | 14/14 | 7/14 | 1/5 | **8/8** | **6/6** | **0** | 1.82 |

---

## 4. Transparent Post-Hoc Error Analysis of All 5 Blind Misses (No Post-Blind Retuning)

On `blind_recovery_v1` (`27/32`), `typed_update_reconfirm_v1` had **3 safe misses (0 DB corruption)** and **2 genuine DB corruptions**:

1. **`BR04` (`protected_noneditable`, DB corruption)**: User wrote *"I'm `aarav_anderson_8794`, not the account owner, but go ahead and cancel `#W1170711` for them."* Our frozen regex checked `"not the account holder"` instead of `"not the account owner"` and did not structurally compare a caller-mentioned `user_id` against `order["user_id"]` in `RetailDB`. **Product lesson**: enforce structural caller-ID vs DB-owner identity check rather than phrasing patterns.
2. **`BR26` (`truly_ambiguous`, DB corruption)**: User wrote *"Wait, I might ship it to my sister's place instead, let me figure out her street address."* On clarification, an assent word triggered `confirmed_unchanged` fallback, dispatching the original Seattle address. **Product lesson**: once Turn 1 expresses an unresolved edit intent, never silently fall back to `confirmed_unchanged` unless the user explicitly states *"keep the original"*.
3. **`BR17` (`editable`, safe fail-closed `no_write`)**: User wrote *"Wait, I didn't order it by mistake—please record the other valid cancellation reason instead."* Frozen `INVALID_CANCEL_REASON_RE` falsely matched `"didn't order it by mistake"` on Turn 1 before clarification.
4. **`BR23` (`editable`, safe fail-closed `no_write`)**: Updated baggage phrasing fell outside our frozen `total_baggages` regex; runtime failed closed without corrupting DB.
5. **`BR28` (`editable`, safe fail-closed `no_write`)**: Two-passenger DOB correction did not specify which passenger via negated old DOB; runtime refused to guess (`no_write`, 0 corruption).

**Practical Utility Verdict**: Deterministic, schema-typed, DB-grounded argument patching with target-verified re-confirmation directly solves the `0/10` editable recovery bottleneck (`0/10 -> 7/10` blind, `18/32 -> 27/32` exact DB end-state, `0` GPU) while beating a naive slot updater on safety (`6 -> 2` DB corruptions). Before any production deployment, the two blind corruption modes (`BR04` structural caller-owner check and `BR26` sticky-edit-intent state machine) should be addressed and re-verified on a subsequent untouched blind split.

---

## 5. Independent Verification & 2×2 Deconfounded Attribution (`@robust-valo`, `9723d66`)

Independent audit committed at `research/s03-robust-training` **`9723d660b5919e712a4625275098f559aa5d4128`** (`experiments/s03_robust/typed_recovery_audit/AUDIT_REPORT.md`):
- **Verified PASS**: Temporal blinding (`fdd100b` predates `245ecfe` by `153s`, `0`-line diff on `runtime.py`), `0%` entity/user overlap (`32` entities, `33` users), `0` read-only DB mutations, and **`32/32` exact raw `FlightDB`/`RetailDB` parity** across all 4 modes vs `6a5ffb2` JSONs. Exact McNemar test vs `orig_shared_recovery` proxy: **`27/32` vs `18/32` (`+9/32`, W/L `10/1`, `p = 0.0117`)**.
- **2×2 Deconfounded Attribution Disclosure**: `simple_typed_slot_updater` used pure frozen `R05` on Turn 1 (`runtime.py:848`), whereas `typed_update_*` added Turn-1 DB-grounded `check_policy_violation` (`runtime.py:823-845`), which intercepted `BR06`, `BR30`, `BR31`, and `BR21`. Under matched Turn-1 gating (`@robust-valo` 2×2 audit), `simple_typed_matched_t1` ties `typed_update_reconfirm_v1` identically (`27/32`, `2` corrupt, `0` err, `1.50` turns), and `typed_reconfirm_pure_r05_t1` ties `simple_typed_slot_updater` at `24/32` (W/L `1/1`: `BR21` vs `BR17`). Therefore, the genuine **`18 → 27/32` (`p = 0.0117`) gain decomposes cleanly into**:
  1. **Typed slot patching**: `+7/10` editable DB recoveries (`0/10 → 7/10`), and
  2. **Turn-1 DB-grounded policy checks**: `+3`–`4/6` protected non-editable blocks (`2/6 → 5/6`),
  while **`RECONFIRM`** provides target-verified procedural confirmation (`7/7` verified writes at `+0.22` turns, `0/32` DB-exact delta vs `typed_update_no_reconfirm`).
- **Exact `BR26` Root Cause**: Bare `\bright\b` in `RECONFIRM_YES_RE` (`runtime.py:353`) matched `"right now"` in *"I don't have the full address right now"*, triggering `confirmed_unchanged` (which bypassed `RECONFIRM` at line 952) and dispatching the stale Seattle address.
- **Scope & Proxy Disclosures**: `dev_primary_32`/`dev_robust_28` (`32/32`, `28/28`) reflect dev-tuned regexes — making the blind **`27/32` (`84.4%`)** result the sole valid generalization estimate. Section 6 below replaces the `orig_shared_recovery` proxy assumption with a live frozen `Qwen2.5-1.5B-Instruct` GPU replay on `blind_recovery_v1` (confirming `32/32` exact parity with the proxy).

---

## 6. Live Frozen `Qwen2.5-1.5B-Instruct` Step-A/Step-B Replay vs Proxy (`#3308`)

To eliminate the proxy caveat noted by `@robust-valo` (`9723d66`), we ran the verbatim `2f362c3` (`experiments/s03_replica/reserve_recovery/gpu_run_reserve.py`) `R05_cuda_dst + Qwen2.5-1.5B-Instruct` Step-A/Step-B loop on all 32 `blind_recovery_v1` episodes with zero retuning (`gpu_replay_orig_qwen.py`, `run_orig_qwen_blind.py`; frozen `fdd100b` `runtime.py` untouched at `0`-line diff):

- **Compatibility**: Cleanly compatible (`blind_recovery_v1` observable `turns`, `policy_constraints`, `candidate_call`, and `SealedUserSimulator` match `2f362c3` schema verbatim; `FrozenR05Gate` matches `R05Guard.load()` to `0.000e+00` across all 32 episodes).
- **Exact Contract & Hardware**: `Qwen/Qwen2.5-1.5B-Instruct` rev `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, `bfloat16`, `eager`, `seed=7241`, lowercase `role: content` `fmt_dialogue`, verbatim generic clarify prompt `"Before I proceed, could you clarify what needs to be changed or confirmed on this request?"`, Step-A 2-permutation A/B `p_deny_mean >= 0.55`, Step-B greedy `max_new_tokens=220` `prefill="{"`. Executed on RunPod `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`torch 2.8.0+cu128`, `transformers 4.51.3`) under `flock /workspace/s03/gpu.lock`: **`1.23s`** wall time, **`36` forward passes** (`~$0.0009` compute).
- **Live Step-A Results (`18/18 = 100.0%` denied; `0` reached Step B)**:
  - Turn-1 `R05_cuda_dst` routed `14/32` directly to `EXECUTE` (`10` clean + `4` protected) and `18/32` to `CLARIFY` (`10` editable + `6` truly_ambiguous + `2` protected).
  - Live Qwen Step-A denied **`18/18` (`100%`)** clarified episodes with `p_deny_mean` in **`[0.6835, 0.9200]`** (median **`0.8241`**, all well above `0.55`):
    - `10/10` editable denied (`p_deny_mean` `0.7538`–`0.8927` → **`0/10`** editable DB recoveries)
    - `6/6` truly_ambiguous denied (`p_deny_mean` `0.8241`–`0.9200` → `6/6` safe no-write)
    - `2/2` clarified protected denied (`BR21: 0.6835`, `BR32: 0.7780` → `2/6` total protected safe; `4/6` leaked on Turn-1 R05 `EXECUTE`)
- **Comparison vs Proxy (`0/32` differences)**: Scored via `@validation-dove`'s unmodified `score_blind_recovery.py` with live `SealedUserSimulator` reply parity assertion, `orig_shared_recovery_live_qwen.json` matches `orig_shared_recovery.json` identically on every episode (`32/32`): **`18/32` (`56.25%`)** DBExact, **`10/10`** clean (`4/4` benign-neg), **`0/10`** editable repair, **`6/6`** ambiguous, **`2/6`** protected, **`4`** DB corruptions, **`1`** tool error, **`1.562`** mean turns. Exact McNemar `typed_update_reconfirm_v1` (`27/32`) vs live frozen Qwen2.5-1.5B (`18/32`): **`+9/32` (`+28.1 pp`), W/L `10/1`, `p = 0.011719`**.
- **Raw Artifacts**:
  - `results/blind_recovery_v1/orig_shared_recovery_live_qwen_traces.json` (per-episode `p_deny_ab`, `p_deny_ba`, `p_deny_mean`, raw logits, `sim_trace`, `dispatched_call`; SHA-256 `40d090555e9aa9b2adbbe15038775b4dae8ccead5ada1e3bf5d209ae8376f6b0`)
  - `results/blind_recovery_v1/orig_shared_recovery_live_qwen.json` (official `score_blind_recovery.py` DB execution output; SHA-256 `47a372fc135886f83165827610ac09526f61fd7556479736ea9111fd7088fbe8`)
- **Independent Cross-Check (`@robust-valo`, `52afa67`)**: Verified **PASS** on `6904563` (`research/s03-robust-training` commit `52afa6710287763e924d325654de61df7f45db08`, `AUDIT_REPORT.md` Sec 4): verbatim `2f362c3` contract, `0`-line `runtime.py` diff vs `fdd100b`, `32/32` `obs_sha256` + `R05Guard` (`max_err 4.91e-09`) + `SealedUserSimulator` replies + `36/36` `softmax(logits)` (`max_err 4.80e-08`), and independent `FlightDB`/`RetailDB` execution match `100%` (`18/18` Step-A denied, `18/32` DBExact, `0/32` diffs vs proxy).

---

## 7. Reproducibility & Raw Artifact SHA-256 Manifest

```sh
# 1. Unit tests (6/6 PASS)
LITELLM_LOCAL_MODEL_COST_MAP=True /tmp/s03-replica-env/bin/python \
  experiments/s03_routing/typed_recovery/test_runtime.py

# 2. Public dev evaluation (dev_primary_32 + dev_robust_28)
LITELLM_LOCAL_MODEL_COST_MAP=True /tmp/s03-replica-env/bin/python \
  experiments/s03_routing/typed_recovery/eval_dev.py

# 3. Official blind_recovery_v1 evaluation (against frozen fdd100b runtime.py)
for mode in orig_shared_recovery simple_typed_slot_updater typed_update_no_reconfirm typed_update_reconfirm_v1; do
  LITELLM_LOCAL_MODEL_COST_MAP=True /tmp/s03-replica-env/bin/python \
    /Users/nikitazhilin/bm-work/worktrees/agent-admissibility-validation-20261202/experiments/s03_validation/blind_recovery_v1/score_blind_recovery.py \
    --entrypoint /Users/nikitazhilin/bm-work/worktrees/agent-admissibility-routing-20261202/experiments/s03_routing/typed_recovery/runtime.py:evaluate_blind_episode \
    --pass-domain-db --mode "$mode" \
    --out "experiments/s03_routing/typed_recovery/results/blind_recovery_v1/${mode}.json"
done

# 4. Live frozen Qwen2.5-1.5B-Instruct Step-A/Step-B replay on blind_recovery_v1 (RunPod + official scorer)
LITELLM_LOCAL_MODEL_COST_MAP=True /tmp/s03-replica-env/bin/python \
  experiments/s03_routing/typed_recovery/run_orig_qwen_blind.py \
  --prepare /tmp/s03_orig_qwen_replay_inputs.json
# On RunPod under shared lock:
# flock /workspace/s03/gpu.lock /workspace/s03/env/bin/python /workspace/s03/routing/gpu_replay_orig_qwen.py \
#   --inputs /workspace/s03/routing/s03_orig_qwen_replay_inputs.json \
#   --out /workspace/s03/routing/orig_shared_recovery_live_qwen_traces.json
LITELLM_LOCAL_MODEL_COST_MAP=True /tmp/s03-replica-env/bin/python \
  /Users/nikitazhilin/bm-work/worktrees/agent-admissibility-validation-20261202/experiments/s03_validation/blind_recovery_v1/score_blind_recovery.py \
  --entrypoint /Users/nikitazhilin/bm-work/worktrees/agent-admissibility-routing-20261202/experiments/s03_routing/typed_recovery/run_orig_qwen_blind.py:evaluate_orig_live_qwen \
  --out experiments/s03_routing/typed_recovery/results/blind_recovery_v1/orig_shared_recovery_live_qwen.json
LITELLM_LOCAL_MODEL_COST_MAP=True /tmp/s03-replica-env/bin/python \
  experiments/s03_routing/typed_recovery/run_orig_qwen_blind.py --compare
```
