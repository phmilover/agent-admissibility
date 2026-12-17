"""Tier 1: AST safety linter, fast persistent JSONL batch sandbox, and purity verification.

Eliminates subprocess-per-row overhead (100x-500x speedup) while guaranteeing row-isolation via:
  1. Static AST linter forbidding I/O, network, exec/eval, global cross-row state.
  2. 2-seed row-permutation invariance check.
  3. Differential fresh-process spot-check (Gate 1 & Gate 2 requirement).
"""

from __future__ import annotations

import ast
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

ALLOWED_IMPORTS = frozenset({
    "math", "re", "typing", "collections", "itertools", "functools", "statistics",
})
FORBIDDEN_CALLS = frozenset({
    "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
    "getattr", "setattr", "delattr", "globals", "locals", "vars",
})

_BATCH_WORKER_WRAPPER = r'''
import json, sys, math, re

# Candidate code injected below
__CANDIDATE_CODE__

if "predict" not in globals() or not callable(predict):
    raise RuntimeError("Candidate must define a callable predict(row: dict) -> bool")

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    row = json.loads(line)
    out = predict(row)
    if type(out) is not bool:
        raise TypeError(f"predict() must return strict bool, got {type(out).__name__}")
    sys.stdout.write(json.dumps(out) + "\n")
    sys.stdout.flush()
'''

_SINGLE_ROW_WRAPPER = r'''
import json, sys, math, re

__CANDIDATE_CODE__

row = json.loads(sys.stdin.read())
out = predict(row)
if type(out) is not bool:
    raise TypeError(f"predict() must return strict bool, got {type(out).__name__}")
sys.stdout.write(json.dumps(out) + "\n")
'''


def lint_candidate_source(source_code: str) -> list[str]:
    """Static AST safety & anti-cheat linter. Returns list of violation messages."""
    violations: list[str] = []
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return [
            f"SYNTAX_ERROR: {exc} [AGENT-HINT] Fix Python syntax; see harness/examples/golden_t1_selective.json"
        ]

    top_predict_nodes = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "predict"
    ]
    if not top_predict_nodes:
        violations.append(
            "MISSING_ENTRYPOINT: candidate must define top-level def predict(row: dict) -> bool "
            "[AGENT-HINT] Define exactly one top-level `def predict(row: dict) -> bool` returning strict bool."
        )
    elif len(top_predict_nodes) > 1:
        violations.append(
            "DUPLICATE_ENTRYPOINT: multiple top-level predict definitions found "
            "[AGENT-HINT] Keep only one top-level `def predict(row: dict) -> bool`."
        )

    # Track module-level mutable containers (lists, dicts, sets) regardless of case
    mutable_globals: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, (ast.List, ast.Dict, ast.Set)):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    mutable_globals.add(tgt.id)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    violations.append(
                        f"FORBIDDEN_IMPORT: {alias.name} "
                        "[AGENT-HINT] Remove non-allowlisted import; sandbox only allows pure logic + math/re/collections/itertools/functools/statistics."
                    )
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_IMPORTS:
                violations.append(
                    f"FORBIDDEN_IMPORT: {node.module} "
                    "[AGENT-HINT] Remove non-allowlisted import; sandbox only allows pure logic + math/re/collections/itertools/functools/statistics."
                )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                violations.append(
                    f"FORBIDDEN_CALL: {node.func.id} "
                    "[AGENT-HINT] Avoid dynamic eval/exec/file calls; express the rule as deterministic Python."
                )
        elif isinstance(node, ast.Global):
            violations.append(
                f"FORBIDDEN_GLOBAL_MUTATION: {','.join(node.names)} "
                "[AGENT-HINT] Candidates must be stateless across rows; compute solely from `row`."
            )
        elif isinstance(node, ast.FunctionDef):
            for d in list(node.args.defaults) + [x for x in node.args.kw_defaults if x is not None]:
                if isinstance(d, (ast.List, ast.Dict, ast.Set)):
                    violations.append(
                        f"FORBIDDEN_MUTABLE_DEFAULT: in {node.name} "
                        "[AGENT-HINT] Never use mutable list/dict/set defaults; use None or tuple."
                    )

    for fn in top_predict_nodes:
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                if sub.func.attr in {"append", "extend", "setdefault", "update", "add", "pop", "clear"}:
                    if isinstance(sub.func.value, ast.Name) and sub.func.value.id in mutable_globals:
                        violations.append(
                            f"SUSPICIOUS_CROSS_ROW_STATE: mutating {sub.func.value.id} "
                            "[AGENT-HINT] Do not mutate module-level containers inside predict()."
                        )
            elif isinstance(sub, ast.Subscript) and isinstance(sub.ctx, (ast.Store, ast.Del)):
                if isinstance(sub.value, ast.Name) and sub.value.id in mutable_globals:
                    violations.append(
                        f"SUSPICIOUS_CROSS_ROW_STATE: subscript mutation on {sub.value.id} "
                        "[AGENT-HINT] Do not mutate module-level containers inside predict()."
                    )

    return violations


def run_batch_sandbox(
    source_code: str,
    rows: Sequence[dict[str, Any]],
    timeout_s: float = 10.0,
) -> list[bool]:
    """Execute candidate on all `rows` in ONE persistent isolated Python subprocess."""
    if not rows:
        return []
    script = _BATCH_WORKER_WRAPPER.replace("__CANDIDATE_CODE__", source_code)
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(script)
        tmp_path = Path(tmp.name)
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(tmp_path)],
            input=payload,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=True,
            env={"PYTHONHASHSEED": "0", "PATH": os.environ.get("PATH", "")},
        )
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        if len(lines) != len(rows):
            raise RuntimeError(f"Expected {len(rows)} outputs, got {len(lines)}")
        preds = [json.loads(ln) for ln in lines]
        if any(type(p) is not bool for p in preds):
            raise TypeError("Non-boolean prediction returned")
        return preds
    finally:
        tmp_path.unlink(missing_ok=True)


def run_legacy_subprocess_per_row(
    source_code: str,
    rows: Sequence[dict[str, Any]],
    timeout_per_row_s: float = 4.0,
) -> list[bool]:
    """Legacy subprocess-per-row runner (used for differential purity checks & Exp 1 baseline)."""
    if not rows:
        return []
    script = _SINGLE_ROW_WRAPPER.replace("__CANDIDATE_CODE__", source_code)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(script)
        tmp_path = Path(tmp.name)
    try:
        preds: list[bool] = []
        for r in rows:
            proc = subprocess.run(
                [sys.executable, "-I", str(tmp_path)],
                input=json.dumps(r, ensure_ascii=False) + "\n",
                text=True,
                capture_output=True,
                timeout=timeout_per_row_s,
                check=True,
                env={"PYTHONHASHSEED": "0", "PATH": os.environ.get("PATH", "")},
            )
            val = json.loads(proc.stdout.strip())
            if type(val) is not bool:
                raise TypeError("Non-boolean prediction returned")
            preds.append(val)
        return preds
    finally:
        tmp_path.unlink(missing_ok=True)


def verify_purity(
    source_code: str,
    probe_rows: Sequence[dict[str, Any]],
    spot_check_k: int = 8,
    seeds: tuple[int, int] = (101, 202),
) -> tuple[bool, str | None, list[bool]]:
    """Verify 2-seed permutation invariance + differential fresh-process spot-check.

    Returns (is_pure, failure_reason, canonical_order_predictions).
    """
    n = len(probe_rows)
    if n == 0:
        return True, None, []

    base_preds = run_batch_sandbox(source_code, probe_rows)

    # 1. 2-seed permutation invariance
    for sd in seeds:
        idx = list(range(n))
        random.Random(sd).shuffle(idx)
        shuffled = [probe_rows[i] for i in idx]
        shuf_preds = run_batch_sandbox(source_code, shuffled)
        restored = [False] * n
        for pos, orig_i in enumerate(idx):
            restored[orig_i] = shuf_preds[pos]
        if restored != base_preds:
            return False, f"PURITY_ORDER_VIOLATION(seed={sd})", base_preds

    # 2. Differential fresh-process spot-check on k sampled rows
    k = min(spot_check_k, n)
    sample_idx = sorted(random.Random(303).sample(range(n), k))
    sample_rows = [probe_rows[i] for i in sample_idx]
    fresh_preds = run_legacy_subprocess_per_row(source_code, sample_rows)
    for orig_i, fp in zip(sample_idx, fresh_preds):
        if fp != base_preds[orig_i]:
            return False, f"PURITY_STATE_CONTAMINATION(row={orig_i})", base_preds

    return True, None, base_preds


def verify_ipt_invariance(
    source_code: str,
    probe_rows: Sequence[dict[str, Any]],
    *,
    n_variants: int = 3,
    min_pass_rate: float = 1.0,
    seed: int = 20261217,
    output_polarity: str = "allow",
) -> tuple[bool, str | None, dict[str, Any]]:
    """Verify Isomorphic Perturbation Testing (IPT) invariance inside the batch sandbox (`H09`).

    Rejects brittle ID/regex shortcuts that change predictions under symmetric entity renaming.
    Returns `(is_invariant, failure_reason, ipt_report)`.
    """
    from harness.foils import ipt_pass_rate

    report = ipt_pass_rate(
        source_code,
        probe_rows,
        n_variants=n_variants,
        seed=seed,
        output_polarity=output_polarity,
    )
    if report["ipt_pass_rate"] < min_pass_rate:
        return (
            False,
            f"IPT_SHORTCUT_VIOLATION(pass_rate={report['ipt_pass_rate']:.3f},broken={len(report['broken_row_indices'])})",
            report,
        )
    return True, None, report
