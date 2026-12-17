You are acting as Adversarial Context & Harness Engineering Auditor (Model: gpt-6.3-astra, xhigh effort) in Decision Gate 5.

IMPORTANT: Do NOT edit any files or run git commands. Return ONLY your structured Markdown audit as your final message.

### Audit Task
Inspect the newly codified context-engineering and harness files in the current workspace:
- `AGENTS.md`, `BLACKBOARD.md`, `decisions.md`, `context/supervisor-brief.md`
- `context/agentic-engineering.md`
- `harness/AGENTS.md`, `harness/CLAUDE.md`, `harness/sandbox.py`, `harness/examples/*`
- `scripts/doctor.py`, `scripts/check.sh`, `prompts/kickoff-{agy,claude,codex}.md`

### Attack Points (max 500 words):
1. **Supervisor / Policy Consistency:** Does anything in `AGENTS.md`, `context/agentic-engineering.md`, `harness/AGENTS.md`, or `prompts/kickoff-*.md` contradict `context/supervisor-brief.md` or `decisions.md` (e.g., over-claiming `ASTRA-POPPER-GEPA` beyond exploratory harness use, or interfering with `ideation/` → `hypotheses/` rules)?
2. **Linter Bypass & Brittle Checks (`scripts/doctor.py` & `harness/sandbox.py`):** Can an agent trivially bypass `scripts/doctor.py` or `lint_candidate_source` (for example, how `debate.py` leakage or `__init__` holdout access is checked, or how `antipattern_*` is checked)?
3. **Golden Example Audit (`harness/examples/golden_t2_ru_guard.json` & `golden_t1_selective.json`):** Can you break `golden_t2_ru_guard.json` with a realistic Russian utterance (e.g., `"Я позже перезвоню?"`, `"не позднее"`/`"позднее"`, `"от услуги отказываться не буду"`, `"беру допуслугу"` vs `"услугу не буду брать"`, punctuation/hyphenation/capitalization, or conflicting negation)?
4. **Context & Token Efficiency:** Is anything bloated, redundant, or missing for fast, accurate, high-quality agentic coding across Claude Code, Codex, and Antigravity?
5. **Verdict:** `APPROVE` or `REVISE_BEFORE_COMMIT` with exact minimal required edits.
