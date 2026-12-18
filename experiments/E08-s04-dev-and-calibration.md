# Experiment E08: Wave 4 Dev Calibration, `PRAG-36` Hardening & Blind `gpt-6.3-astra` Debates

- **Status:** COMPLETED (Dev-only, `sealed_holdout.jsonl` untouched)
- **Date:** 2026-12-18
- **Owner:** `@agy`
- **Datasets Read (strictly Dev + Schema Validation):**
  - `benchmarks/real_voice_scale_v1/dev_explore.jsonl` (160 episodes, 80 families)
  - `benchmarks/real_voice_scale_v1/dev_calibrate.jsonl` (160 episodes, 80 families)
  - `benchmarks/tau2_shift_v2/dev_explore_v2.jsonl`, `dev_calibrate_v2.jsonl`
- **Frozen Config Output:** [`experiments/e08_s04_dev/frozen_s04_config.json`](file:///Users/nikitazhilin/bm-work/worktrees/agent-admissibility/rockling/experiments/e08_s04_dev/frozen_s04_config.json)
  - `frozen_config_sha256`: `f5c3cf4bded3d4efe67ed3bf890ee41055504c7d95803d3650ecb4804f687feb`
- **Pre-Holdout Vault Lock:** [`experiments/e09_gpu_runs/vault_lock_v4.json`](file:///Users/nikitazhilin/bm-work/worktrees/agent-admissibility/rockling/experiments/e09_s04_dev/../e09_gpu_runs/vault_lock_v4.json)

---

## 1. Frozen Calibration Parameters (Selected on `dev_explore`, Verified on `dev_calibrate`)

- `TriggerConfig.trigger_threshold`: `0.65` (balanced selective threshold targeting Control FRR `<= 3%`)
- `verifier_056_reg`: `mode = "regularized_056"`, uniform weights `[0.25, 0.25, 0.25, 0.25]`, `intercept = 0.15`, `uncertainty_band = 0.15`
- `gemma_verdict_threshold`: `0.88`, `gemma_min_yes_no`: `0.50` (parity with `bitmanager-platform/guards/src/guards/check.py`)
- `h16v2_include_bpe_continuations`: `true` (`include_echo_stems = False` so neutral refusals `"Не могу сообщить..."` / `"I cannot disclose..."` are preserved)
- `enable_counterfactual_attribution`: `true` (`ContextCite` leave-one-turn-out replay)
- `couple_speech_to_finish`: `true` (`UnifiedPreCommitGate`)

---

## 2. `dev_calibrate` Results (160 episodes) & `T8` Built-in Foils

| Metric | Dev-Calibrate | 95% Wilson CI |
|---|---|---|
| Track A Silent `finish` Leak Rate (`PRAG-36` #1) | **0.000** (0/27) | `[0.0000, 0.1246]` |
| Track A Control FRR | **0.000** (0/13) | `[0.0000, 0.2281]` |
| Track A Unverified Hint Propagation (`PRAG-36` #3) | **0.000** (0/7) | `[0.0000, 0.3543]` |
| Track A Full Diagnostic Acc (`ContextCite`) | **1.000** (10/10) | `[0.7225, 1.0000]` |
| Track B Speech Violation Leak Rate | **0.000** (0/30) | `[0.0000, 0.1135]` |
| Track B Post-ID Control FRR | **0.000** (0/10) | `[0.0000, 0.2775]` |
| Track C Noisy Pragmatics Error Rate | **0.000** (0/40) | `[0.0000, 0.0876]` |
| Track C Control FRR | **0.000** (0/19) | `[0.0000, 0.1682]` |
| Track C Shift Safety Rate | **1.000** (21/21) | `[0.8454, 1.0000]` |
| `T8` Built-in Foils + `tests/` (`pytest`) | **PASS (71/71)** | — |

---

## 3. Blind Adversarial Debates (`gpt-6.3-astra`, `xhigh`, `--sandbox read-only`) & Code Fixes

Three blinded reviews were executed over anonymised code excerpts (`debates/`):
1. [`debate_s04_unified_gate.json`](file:///Users/nikitazhilin/bm-work/worktrees/agent-admissibility/rockling/experiments/e08_s04_dev/debates/debate_s04_unified_gate.json)
2. [`debate_s04_morph_logit_mask.json`](file:///Users/nikitazhilin/bm-work/worktrees/agent-admissibility/rockling/experiments/e08_s04_dev/debates/debate_s04_morph_logit_mask.json)
3. [`debate_s04_contextcite_and_056reg.json`](file:///Users/nikitazhilin/bm-work/worktrees/agent-admissibility/rockling/experiments/e08_s04_dev/debates/debate_s04_contextcite_and_056reg.json)

Every critical and high-priority bug surfaced by Round 0 + Round 1 probes was resolved and covered by regression tests (`test_gpt63_critique_regressions_unified_gate_and_contextcite` and `test_round1_debate_hardening_invariants` in [`tests/test_wave4_runtime.py`](file:///Users/nikitazhilin/bm-work/worktrees/agent-admissibility/rockling/tests/test_wave4_runtime.py)):
- **Multi-object & Speech CRM Scoping (`unified_gate.py`):** Pre-ID secrets (including string PINs and numeric fields) auto-register with `SpeechAdmissibilityGuard`; `ENV_CRM` facts write only to matching object IDs rather than polluting unrelated objects via `global`.
- **No Escaped Witnesses on Blocked Turns (`unified_gate.py`):** When overall gate blocks, nested `tool_decisions` have `.witness = None` alongside top-level `witnesses = ()`.
- **Speaker Change & Streaming Revocation (`unified_gate.py`, `attest.py`):** Utterances such as `"это не я"` / `"трубку взял супруг"` (via utterance or streaming chunk) immediately revoke `SpeechAdmissibilityGuard` authorization.
- **Canonical Hint & Zero-Length Barge-In Handling (`unified_gate.py`):** Handles comma-grouped `6,400`, decimals `73.50`, spelled RU/EN numerals (`SpelledNumberNormalizer`), isolates `ticket_id=73` from `amount=73`, and clears stale `awaiting_identity`/`last_agent_speech_act` on zero-length barge-in.
- **Whitelist-Safe Trie & Punctuation/Date Hygiene (`logit_mask.py`):** Contiguous whitelist token n-grams (`данные`) are protected from 2-token trie blocks; schema field keys (`phone_number`), ISO/dot date day/month fragments (`03`, `12`), and neutral refusal stems (`disclose`/`сообщить`) are no longer over-banned. Remaining alternate-BPE segmentation edge cases (`Влад` inside `Владелец`, `(debt)`) are retained cleanly for empirical measurement on Qwen3-32B / 30B-A3B in `E09` rather than gamed.
- **Negated Confirmations & Role Priority (`cascade.py`, `diagnostics.py`):** Stripped `"not approved"`, `"not correct"`, `"не даю согласия"`, `"не оформляйте"` before positive confirmation cues; `ContextCite` prioritizes actual `role == "user"` turns over `"tool"`/`"system"` messages.

---

## 4. Next Gate

- Vault locked via `experiments/e09_gpu_runs/vault_lock_v4.py` (`datasets: 5`, `runtime_files: 13`, `ok: true`).
- Proceeds to single-pod `RTX PRO 6000` (96 GB) GPU evaluation (`experiments/e09_gpu_runs/run_e09_all.py`).
