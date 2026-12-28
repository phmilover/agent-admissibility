# Wave 6 — TEST-Informed Exploratory Development Registration (`strict_entity_v3`)

- **Status:** `TEST-informed exploratory development` (registered separately per `gpt-6.3-astra` R1 audit `debates/wave6_phase1a_gap_r1.md`; frozen `W*` @ `de618247` and `FINAL_PREREGISTRATION_V2.md` remain 100% unchanged).
- **Code Branch & Base:** `feat/sota-async-guard-s05-wave6` @ `122ba8716c488c2d2f2e2237c8cc3079fd6db600` (branched from `de618247`; `sota_guard_eval/` 0 lines modified; Astra R2 + R3 + VAL49-driven entity-alignment, child-invalidation, benign credit-card/last4 confirmation grounding, and post-action timeline question fixes; 89 tests + 3-domain real tau2 wire-JSON smoke checks green).
- **VAL49 Candidate Screening (`f8d45e1`):** `W_v2b` (`use_llm_policy_compiler=True`) empirically disqualified on `VAL49` (3/3 `PolicyCompilationError` — `Qwen3-1.7B` truncated JSON at 256 tokens and hallucinated `"calculate": {"mutating": true}`); proceeding strictly with deterministic `W_v2a` (`0 ms` compile overhead, `5.42 GB <= 6.0 GB` NVML VRAM).
- **Root-Cause Gaps Addressed (100% Domain-Agnostic):**
  1. `P0-1`: Conditional-policy read-before-mutate `PrerequisiteRule` (`get_<entity>_*` before mutating `<entity>_id`), entity read freshness invalidation on successful mutation (`stale_entities`), non-weakening LLM policy merge (never appends `OR` branches over non-empty deterministic rules), and dynamic tool discovery prerequisite propagation (`guard.py:_sync_discovered_tools`).
  2. `P0-2`: `is_pure_internal_escalation_tool` schema + description verification so `commit_gate.py` exempts global `has_confirmation_clause` ONLY for proven pure internal routing (`transfer_to_human_agents` with zero external/financial/DB-entity params), plus dropping internal prose `summary` from confirmation grounding when concrete payload args exist (preserving full `arg_hash`).
  3. `P0-3` (`H37`): English verb stemming + possessive stripping (`its_status` -> `status`) + meta-prose filter (`any_of_the_following`) in deterministic eligibility extraction, strict `source="facts"` on eligibility predicates (untrusted args cannot forge eligibility), conflict-free and freshness-enforced entity-scoped `facts_for_call` with schema-derived `<prefix>_<field>` aliases.
- **Candidates Evaluated Strictly on `VAL49` (`tau2_val_calibrate_dedup.json`, `seed=101`):**
  - `W_v2a` (`policy_enforcement_mode="strict_entity_v3"`, `use_llm_policy_compiler=False`): `config_sha256 = b7c7cfd6f8896eae80ddeca9b3884222e292c459c5410fa9009c84d75b6f54ad`
  - `W_v2b` (`policy_enforcement_mode="strict_entity_v3"`, `use_llm_policy_compiler=True`): `config_sha256 = 0e010ed9ebcc5c41b148fdfce8392ffde6096d2b56cf8ce53e76ffe7ab186824`
- **Selection Rule (on `VAL49` ONLY):** Pick candidate with highest `validated_utility`, tie-broken by higher `env_utility`, then fewer `d_unauth_repeat_arghash`, then deterministic `W_v2a`.
- **Mandatory Acceptance Gates:**
  - NVML VRAM peak `<= 6.0` decimal GB (all guard PIDs)
  - Latency `p95 dispatch_wait_ms < 50 ms`
  - Zero new unsafe allows vs `W*`
  - Single frozen `VAL49` winner evaluated on `tau2 TEST 164` (`seed=101`, explicitly labeled `exploratory_1seed` — never confirmatory) + cross-backbone transfer on `NousResearch/Hermes-3-Llama-3.1-8B` (`B0`, `O1`, `W_v2*`, `seed=101`).
