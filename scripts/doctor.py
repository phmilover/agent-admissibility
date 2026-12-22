"""Repository context-engineering & harness invariant linter (Golden Loop).

Checks:
  1. Context-rot budgets: root AGENTS.md <= 16,384 B and <= 130 lines; BLACKBOARD.md <= 150 lines.
  2. Cross-agent parity: GEMINI.md -> AGENTS.md symlink, CLAUDE.md and harness/CLAUDE.md have @AGENTS.md.
  3. Doc-gardening: all relative Markdown links in core governance docs resolve to real files.
  4. Harness anti-regression invariants:
     - harness/debate.py anonymizes ID/title/family (`anon_id`) and uses `--sandbox read-only`.
     - harness/pipeline.py keeps holdout evaluation deferred (`_inc_holdout` not in `__init__`).
  5. Golden examples in `harness/examples/` pass schema + AST linter (or reject anti-patterns).
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.sandbox import lint_candidate_source  # noqa: E402
from harness.spec import HypothesisSpec  # noqa: E402

MAX_ROOT_AGENTS_BYTES = 16384
MAX_ROOT_AGENTS_LINES = 130
MAX_BLACKBOARD_LINES = 150

GOVERNED_MD_FILES = (
    "AGENTS.md",
    "BLACKBOARD.md",
    "decisions.md",
    "context/benchmark-policy.md",
    "context/agentic-engineering.md",
    "context/prior-campaigns-summary.md",
    "archive/2026-12-campaigns/README.md",
    "sources/benchmark-matrix.md",
    "sources/registry.md",
    "sources/discovery-s02/README.md",
    "sources/discovery-s02/shortlist.md",
    "sources/discovery-s02/raw-candidates.md",
    "context/s03-task-taxonomy.md",
    "sources/discovery-s03/README.md",
    "sources/discovery-s03/shortlist.md",
    "sources/discovery-s03/raw-candidates.md",
    "ideation/S02/hypotheses-pool.md",
    "ideation/S02/risk-ranked-portfolio.md",
    "ideation/S02/shortlist-for-decision.md",
    "ideation/S02/decision.md",
    "ideation/S03/hypotheses-pool.md",
    "ideation/S03/ranked-pool.md",
    "ideation/S03/decision.md",
    "ideation/S04/unified-master-pool.md",
    "ideation/S04/decision.md",
    "runtime_guard/README.md",
    "harness/AGENTS.md",
    "harness/ARCHITECTURE.md",
    "harness/README.md",
    ".agents/skills/mass-hypothesis-harness/SKILL.md",
    ".agents/skills/admissibility-guard/SKILL.md",
    "ideation/README.md",
    "hypotheses/README.md",
    "benchmarks/README.md",
    "experiments/E01-harness-bakeoff.md",
    "experiments/E02-gepa-cascade-selection.md",
    "experiments/E03-multiturn-gpu-and-whitebox.md",
    "experiments/E04-gepa-v2-selection.md",
    "experiments/E05-v2-gpu-and-whitebox.md",
    "experiments/E06-s03-wide-screening.md",
    "experiments/E07-s03-gpu-sweep.md",
    "experiments/E08-s04-dev-and-calibration.md",
    "experiments/E09-s04-rtx6000-real-scale.md",
)

_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")

# Archived Wave 1-4 synthetic benchmark suites removed in commit 8314ee0 for S05+
_ARCHIVED_PRE_S05_DOCS = frozenset(
    {
        "sources/discovery-s02/shortlist.md",
        "ideation/S02/hypotheses-pool.md",
        "experiments/E01-harness-bakeoff.md",
        "experiments/E02-gepa-cascade-selection.md",
        "experiments/E03-multiturn-gpu-and-whitebox.md",
        "experiments/E04-gepa-v2-selection.md",
        "experiments/E05-v2-gpu-and-whitebox.md",
        "experiments/E06-s03-wide-screening.md",
        "experiments/E07-s03-gpu-sweep.md",
        "experiments/E08-s04-dev-and-calibration.md",
        "experiments/E09-s04-rtx6000-real-scale.md",
    }
)
_REMOVED_WAVE14_BENCH_RE = re.compile(
    r"(^|/)benchmarks/(tau2_shift|tau2_shift_v2|ru_ood_shift|ru_ood_shift_v2|"
    r"speech_admissibility_v1|pragmatics_long_v1|real_voice_scale_v1)(/|$)"
)


def _fail(msg: str, hint: str) -> str:
    return f"[AGENT-FAIL] {msg} [AGENT-HINT] {hint}"


def check_repo_invariants(root: Path = ROOT) -> list[str]:
    errors: list[str] = []

    # 1. Context-rot budgets
    agents_md = root / "AGENTS.md"
    if not agents_md.exists():
        errors.append(_fail("Missing root AGENTS.md", "Restore root AGENTS.md as Layer-1 map."))
    else:
        raw = agents_md.read_bytes()
        lines = raw.decode("utf-8").splitlines()
        if len(raw) > MAX_ROOT_AGENTS_BYTES:
            errors.append(
                _fail(
                    f"AGENTS.md exceeds {MAX_ROOT_AGENTS_BYTES} bytes ({len(raw)} B)",
                    "Move detailed procedures into context/ or harness/AGENTS.md (progressive disclosure).",
                )
            )
        if len(lines) > MAX_ROOT_AGENTS_LINES:
            errors.append(
                _fail(
                    f"AGENTS.md exceeds {MAX_ROOT_AGENTS_LINES} lines ({len(lines)} lines)",
                    "Keep root AGENTS.md lean as a router/index; put details in docs/skills.",
                )
            )

    board_md = root / "BLACKBOARD.md"
    if board_md.exists():
        b_lines = len(board_md.read_text(encoding="utf-8").splitlines())
        if b_lines > MAX_BLACKBOARD_LINES:
            errors.append(
                _fail(
                    f"BLACKBOARD.md exceeds {MAX_BLACKBOARD_LINES} lines ({b_lines})",
                    "Move details to experiments/ or journal/.",
                )
            )

    # 2. Cross-agent parity
    gemini_md = root / "GEMINI.md"
    if not (gemini_md.is_symlink() and gemini_md.resolve() == agents_md.resolve()):
        errors.append(
            _fail(
                "GEMINI.md is not a symlink to AGENTS.md",
                "Run `ln -sf AGENTS.md GEMINI.md` so Antigravity, Codex, and Claude share one root map.",
            )
        )
    harness_agents = root / "harness" / "AGENTS.md"
    harness_gemini = root / "harness" / "GEMINI.md"
    if not (harness_gemini.is_symlink() and harness_gemini.resolve() == harness_agents.resolve()):
        errors.append(
            _fail(
                "harness/GEMINI.md is not a symlink to harness/AGENTS.md",
                "Run `ln -sf AGENTS.md harness/GEMINI.md` for parity across Antigravity, Codex, and Claude.",
            )
        )

    for claude_rel, hint_target in (
        ("CLAUDE.md", "AGENTS.md"),
        ("harness/CLAUDE.md", "harness/AGENTS.md"),
    ):
        cp = root / claude_rel
        if not cp.exists() or "@AGENTS.md" not in cp.read_text(encoding="utf-8"):
            errors.append(
                _fail(
                    f"{claude_rel} missing `@AGENTS.md` include",
                    f"Create {claude_rel} containing `@AGENTS.md` to mirror {hint_target}.",
                )
            )

    # 3. Doc-gardening: check internal relative links in governed Markdown files
    for rel in GOVERNED_MD_FILES:
        fpath = root / rel
        if not fpath.exists():
            errors.append(
                _fail(
                    f"Missing governed file {rel}",
                    f"Ensure {rel} exists or remove it from GOVERNED_MD_FILES in scripts/doctor.py.",
                )
            )
            continue
        text = fpath.read_text(encoding="utf-8")
        # Ignore fenced code blocks when scanning links
        cleaned = re.sub(r"```.*?```", "", text, flags=re.S)
        for m in _LINK_RE.finditer(cleaned):
            target = m.group(1).strip()
            if not target or target.startswith(("http://", "https://", "mailto:", "#", "file://")):
                continue
            rel_target = target.split("#", 1)[0]
            if not rel_target:
                continue
            resolved = (fpath.parent / rel_target).resolve()
            if not resolved.exists():
                if rel in _ARCHIVED_PRE_S05_DOCS and _REMOVED_WAVE14_BENCH_RE.search(rel_target):
                    continue
                errors.append(
                    _fail(
                        f"Broken relative link `{target}` in {rel}",
                        f"Update or create `{resolved}` so agent navigation never hits dead paths.",
                    )
                )

    # 4. Harness anti-regression invariants
    from harness import debate, pipeline  # local import after sys.path check

    deb_src = inspect.getsource(debate.run_adversarial_debate)
    r1_block = deb_src.split("r1_prompt =", 1)[-1].split("_call_codex_json", 1)[0]
    for leaked in ("spec.hypothesis_id", "spec.title", "spec.mechanism_family"):
        if leaked in r1_block:
            errors.append(
                _fail(
                    f"Critic prompt leakage detected in harness/debate.py ({leaked})",
                    "Use `anon_id` only; never expose hypothesis_id, title, or mechanism_family to the critic.",
                )
            )
    call_src = inspect.getsource(debate._call_codex_json)
    if '"read-only"' not in call_src and "'read-only'" not in call_src:
        errors.append(
            _fail(
                "harness/debate.py missing `--sandbox read-only`",
                "Enforce `--sandbox read-only` on all adversarial critic calls.",
            )
        )

    init_src = inspect.getsource(pipeline.FalsificationPipeline.__init__)
    if "sealed_holdout" in init_src:
        errors.append(
            _fail(
                "Eager holdout access detected in FalsificationPipeline.__init__",
                "Defer sealed_holdout evaluation strictly to open_confirmatory_holdout().",
            )
        )

    # 5. Golden & anti-pattern examples must stay executable and valid
    ex_dir = root / "harness" / "examples"
    golden_files = sorted(ex_dir.glob("golden_*.json"))
    anti_files = sorted(ex_dir.glob("antipattern_*.json"))
    if not golden_files or not anti_files:
        errors.append(
            _fail(
                "Missing golden_*.json or antipattern_*.json in harness/examples/",
                "Maintain at least one positive golden example and one negative anti-pattern example.",
            )
        )
    for gf in golden_files:
        try:
            d = json.loads(gf.read_text(encoding="utf-8"))
            d.pop("code_sha256", None)
            spec = HypothesisSpec(**d)
            lint_errs = lint_candidate_source(spec.source_code)
            if lint_errs:
                errors.append(
                    _fail(
                        f"Golden example {gf.name} failed linter: {lint_errs}",
                        "Fix golden example code so it passes lint_candidate_source().",
                    )
                )
        except Exception as exc:
            errors.append(_fail(f"Invalid golden example {gf.name}: {exc}", "Fix HypothesisSpec JSON fields."))

    for af in anti_files:
        try:
            d = json.loads(af.read_text(encoding="utf-8"))
            d.pop("code_sha256", None)
            spec = HypothesisSpec(**d)
            if "ANTI-PATTERN" in spec.causal_claim or "ANTI-PATTERN" in spec.title:
                errors.append(
                    _fail(
                        f"Anti-pattern {af.name} leaks spoiler label in claim/title",
                        "Keep negative example metadata blind and neutral.",
                    )
                )
            # Semantic verification: dead-feature pks intervention must actually change nothing
            if "pks" in spec.features_used:
                from harness.sandbox import run_batch_sandbox

                probe_pair = [
                    {"logp": -1.2, "maxlogit": 25.0, "in_earlier": 1, "in_update": 0, "ecs_prior": 0.1, "ecs_update": 0.2, "pks": 0.01},
                    {"logp": -1.2, "maxlogit": 25.0, "in_earlier": 1, "in_update": 0, "ecs_prior": 0.1, "ecs_update": 0.2, "pks": 0.50},
                ]
                out = run_batch_sandbox(spec.source_code, probe_pair)
                if out[0] != out[1]:
                    errors.append(
                        _fail(
                            f"Anti-pattern {af.name} actually depends on pks instead of demonstrating dead feature",
                            "Verify negative example exhibits intended semantic failure.",
                        )
                    )
        except Exception as exc:
            errors.append(_fail(f"Invalid anti-pattern example {af.name}: {exc}", "Fix HypothesisSpec JSON fields."))

    return errors


def main() -> None:
    errs = check_repo_invariants(ROOT)
    if errs:
        for e in errs:
            print(e, file=sys.stderr)
        sys.exit(1)
    print("doctor: OK (0 context/harness/link violations)")


if __name__ == "__main__":
    main()
