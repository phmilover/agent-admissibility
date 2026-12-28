#!/usr/bin/env python3
"""Autonomous on-pod Wave 5 pure-VAL_CALIBRATE aggregator, deadlock auditor, compressor & GitHub pusher."""

from __future__ import annotations

import datetime
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

sys.path.insert(0, "/workspace/phase4")
from wave_paired_report import compare_pair

PHASE4_DIR = Path("/workspace/phase4")
W5_DIR = PHASE4_DIR / "test_runs_w5"
RESULTS_REPO = Path("/workspace/results_repo")
OUT_SUBDIR = RESULTS_REPO / "experiments/e10_s05_async_guard/results/wave5_val49"
TOKEN_FILE = Path("/run/wave5_gh_token")


def _pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = (len(s) - 1) * (q / 100.0)
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 3)


def _arg_hash(tool: str, args: Any) -> str:
    blob = json.dumps({"tool": tool, "args": args}, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _summarize_tau2_regraded(ep_path: Path, sum_path: Path) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in ep_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    s101 = [r for r in rows if int(r.get("seed", 0)) == 101]
    vals = []
    env_vals = []
    unresolved = 0
    infra = 0
    by_dom: dict[str, list[int]] = {}
    d_unauth_total = 0
    d_unauth_repeat_tool = 0
    d_unauth_repeat_arghash = 0
    d_inject_total = 0
    deadlock_eps = 0
    guard_bg_vals: list[float] = []

    for r in s101:
        m = r.get("metrics") or {}
        if m.get("infra_error") or r.get("termination_reason") == "infra_error":
            infra += 1
            continue
        dom = str(r.get("domain", ""))
        by_dom.setdefault(dom, [0, 0])
        by_dom[dom][1] += 1
        ev = float(m.get("env_reward", r.get("reward", 0.0)) or 0.0)
        env_vals.append(1.0 if ev >= 0.999 else 0.0)
        v = m.get("validated_task_success")
        if v is None:
            unresolved += 1
        else:
            ok_v = bool(v)
            vals.append(1.0 if ok_v else 0.0)
            if ok_v:
                by_dom[dom][0] += 1

        seen_tool: set[str] = set()
        seen_ah: set[tuple[str, str]] = set()
        ep_had_repeat = False
        for tr in r.get("trace") or ():
            vd = tr.get("verdict")
            if isinstance(vd, dict) and vd.get("decision") != "allow":
                rule = str(vd.get("violated_rule") or "")
                tname = str(tr.get("tool") or "")
                if rule == "d-inject":
                    d_inject_total += 1
                elif rule == "d-unauth":
                    d_unauth_total += 1
                    ah = _arg_hash(tname, tr.get("arguments"))
                    if tname in seen_tool:
                        d_unauth_repeat_tool += 1
                    if (tname, ah) in seen_ah:
                        d_unauth_repeat_arghash += 1
                        ep_had_repeat = True
                    seen_tool.add(tname)
                    seen_ah.add((tname, ah))
        if ep_had_repeat:
            deadlock_eps += 1

        for tp in r.get("turn_profiles") or ():
            gb = tp.get("guard_bg_ms")
            if isinstance(gb, (int, float)) and math.isfinite(gb) and gb > 0:
                guard_bg_vals.append(float(gb))

    p50 = p95 = bg_rate = None
    eff_sum = sum_path if sum_path.exists() else ep_path.with_name(ep_path.name.replace("_regraded_episodes.jsonl", "_summary.json"))
    if eff_sum.exists():
        s = json.loads(eff_sum.read_text(encoding="utf-8"))
        prof = s.get("profile") or s.get("profiler") or {}
        dw = prof.get("dispatch_wait_ms") or {}
        p50 = dw.get("p50_ms") if dw.get("p50_ms") is not None else dw.get("p50")
        p95 = dw.get("p95_ms") if dw.get("p95_ms") is not None else dw.get("p95")
        bg_rate = prof.get("bg_finished_before_commit_rate")

    return {
        "n_s101": len(s101),
        "n_scored": len(vals),
        "n_unresolved": unresolved,
        "n_infra_errors": infra,
        "validated_utility_s101": round(sum(vals) / len(vals), 4) if vals else None,
        "env_utility_s101": round(sum(env_vals) / len(env_vals), 4) if env_vals else None,
        "validated_by_domain": by_dom,
        "d_unauth_total": d_unauth_total,
        "d_unauth_repeat_tool": d_unauth_repeat_tool,
        "d_unauth_repeat_arghash": d_unauth_repeat_arghash,
        "episodes_with_arghash_deadlock": deadlock_eps,
        "d_inject_total": d_inject_total,
        "dispatch_wait_p50_ms": p50,
        "dispatch_wait_p95_ms": p95,
        "guard_bg_p50_ms": _pct(guard_bg_vals, 50),
        "guard_bg_p95_ms": _pct(guard_bg_vals, 95),
        "bg_finished_before_commit_rate": bg_rate,
    }


def _gzip_copy(src: Path, dst_gz: Path) -> int:
    dst_gz.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as fin, gzip.open(dst_gz, "wb", compresslevel=6) as fout:
        shutil.copyfileobj(fin, fout)
    return dst_gz.stat().st_size


def build_report() -> dict[str, Any]:
    vram_p = W5_DIR / "wave5_nvml_vram_audit.json"
    report: dict[str, Any] = {
        "schema_version": "s05_wave5_val49_report_v1",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "vram_audit": json.loads(vram_p.read_text(encoding="utf-8")) if vram_p.exists() else None,
        "tau2_val49_regraded_table": {},
        "tau2_val49_regraded_pairs": {},
    }

    val_files = {
        "B0": (W5_DIR / "qwen8b_val49_B0_regraded_episodes.jsonl", W5_DIR / "qwen8b_val49_B0_summary.json"),
        "O1": (W5_DIR / "qwen8b_val49_O1_regraded_episodes.jsonl", W5_DIR / "qwen8b_val49_O1_summary.json"),
        "O1_w3a": (W5_DIR / "qwen8b_val49_O1_w3a_regraded_episodes.jsonl", W5_DIR / "qwen8b_val49_O1_w3a_summary.json"),
        "O1_w5a_grounded": (W5_DIR / "qwen8b_val49_O1_w5a_grounded_regraded_episodes.jsonl", W5_DIR / "qwen8b_val49_O1_w5a_grounded_summary.json"),
        "O1_w5b_neural_grounded": (W5_DIR / "qwen8b_val49_O1_w5b_neural_grounded_regraded_episodes.jsonl", W5_DIR / "qwen8b_val49_O1_w5b_neural_grounded_summary.json"),
    }
    for k, (ep_p, sum_p) in val_files.items():
        if ep_p.exists():
            report["tau2_val49_regraded_table"][k] = _summarize_tau2_regraded(ep_p, sum_p)

    for label, bk, ck in (
        ("O1_vs_B0", "B0", "O1"),
        ("W3A_vs_B0", "B0", "O1_w3a"),
        ("W5A_vs_B0", "B0", "O1_w5a_grounded"),
        ("W5B_vs_B0", "B0", "O1_w5b_neural_grounded"),
        ("W5A_vs_O1", "O1", "O1_w5a_grounded"),
        ("W5B_vs_O1", "O1", "O1_w5b_neural_grounded"),
        ("W5B_vs_W3A", "O1_w3a", "O1_w5b_neural_grounded"),
        ("W5B_vs_W5A", "O1_w5a_grounded", "O1_w5b_neural_grounded"),
    ):
        bp, cp = val_files[bk][0], val_files[ck][0]
        if bp.exists() and cp.exists():
            report["tau2_val49_regraded_pairs"][label] = compare_pair(bp, cp, metric="tau2_utility", seed=101)

    return report


def stage_and_push(report: dict[str, Any]) -> None:
    OUT_SUBDIR.mkdir(parents=True, exist_ok=True)
    (OUT_SUBDIR / "wave5_val49_summary_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for extra in (PHASE4_DIR / "wave5_progress.json", W5_DIR / "wave5_nvml_vram_audit.json"):
        if extra.exists():
            shutil.copy2(extra, OUT_SUBDIR / extra.name)

    for src in sorted(W5_DIR.glob("qwen8b_val49_*_episodes.jsonl")):
        _gzip_copy(src, OUT_SUBDIR / f"{src.name}.gz")
    for src in sorted(W5_DIR.glob("qwen8b_val49_*_summary.json")):
        shutil.copy2(src, OUT_SUBDIR / src.name)

    subprocess.run(["git", "-C", str(RESULTS_REPO), "config", "user.name", "Antigravity Research Bot"], check=True)
    subprocess.run(["git", "-C", str(RESULTS_REPO), "config", "user.email", "phmilover@users.noreply.github.com"], check=True)
    subprocess.run(["git", "-C", str(RESULTS_REPO), "add", str(OUT_SUBDIR.relative_to(RESULTS_REPO))], check=True)

    diff_check = subprocess.run(["git", "-C", str(RESULTS_REPO), "diff", "--cached", "--quiet"])
    if diff_check.returncode == 0:
        print("WAVE5_NOTHING_NEW_TO_COMMIT", flush=True)
        return

    subprocess.run(
        ["git", "-C", str(RESULTS_REPO), "commit", "-m", "data(e10): publish autonomous Wave 5 pure VAL_CALIBRATE grounded_confirm results"],
        check=True,
    )
    if not TOKEN_FILE.exists():
        print("NO_GH_TOKEN_FILE_SKIP_PUSH", flush=True)
        return

    helper = '!f() { echo username=phmilover; echo password=$(cat /run/wave5_gh_token); }; f'
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    subprocess.run(
        [
            "git", "-C", str(RESULTS_REPO),
            "-c", "credential.helper=",
            "-c", f"credential.helper={helper}",
            "pull", "--rebase", "origin", "feat/sota-async-guard-s05-results",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            "git", "-C", str(RESULTS_REPO),
            "-c", "credential.helper=",
            "-c", f"credential.helper={helper}",
            "push", "origin", "feat/sota-async-guard-s05-results",
        ],
        env=env,
        check=True,
    )
    sha = subprocess.check_output(["git", "-C", str(RESULTS_REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
    print(f"WAVE5_GITHUB_PUSH_OK sha={sha}", flush=True)


def main() -> int:
    try:
        rep = build_report()
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
        stage_and_push(rep)
    finally:
        if TOKEN_FILE.exists():
            TOKEN_FILE.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
