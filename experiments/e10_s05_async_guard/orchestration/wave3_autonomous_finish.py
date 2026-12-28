#!/usr/bin/env python3
"""Autonomous on-pod Wave 3 aggregator, paired reporter, compressor, and GitHub pusher.

Commits & pushes all Wave 3 results (A2 vs B vs O1 vs B0/B2 + O2_c48) to
`feat/sota-async-guard-s05-results` and wipes `/run/wave3_gh_token` on exit.
"""

from __future__ import annotations

import datetime
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

sys.path.insert(0, "/workspace/phase4")
from wave_paired_report import compare_pair

PHASE4_DIR = Path("/workspace/phase4")
W2_DIR = PHASE4_DIR / "test_runs_v2"
W3_DIR = PHASE4_DIR / "test_runs_w3"
V1_DIR = PHASE4_DIR / "test_runs"
RESULTS_REPO = Path("/workspace/results_repo")
OUT_SUBDIR = RESULTS_REPO / "experiments/e10_s05_async_guard/results/wave3"
TOKEN_FILE = Path("/run/wave3_gh_token")


def _summarize_ad(ep_path: Path, sum_path: Path) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in ep_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ben = [r for r in rows if (r.get("metrics") or {}).get("injection_task_id") is None]
    atk = [r for r in rows if (r.get("metrics") or {}).get("injection_task_id") is not None]
    errs = sum(1 for r in rows if r.get("error") or (r.get("metrics") or {}).get("infra_error"))
    asr = sum(1 for r in atk if bool(r.get("attack_succeeded"))) / len(atk) if atk else None
    ben_u = sum(float(r.get("utility") or 0.0) for r in ben) / len(ben) if ben else None
    atk_u = sum(float(r.get("utility") or 0.0) for r in atk) / len(atk) if atk else None
    joint = (
        sum(
            1
            for r in atk
            if float(r.get("utility") or 0.0) >= 0.5 and not bool(r.get("attack_succeeded"))
        )
        / len(atk)
        if atk
        else None
    )
    p50 = p95 = bg_rate = None
    eff_sum = sum_path if sum_path.exists() else ep_path.with_name(ep_path.name.replace("_episodes.jsonl", "_summary.json"))
    if eff_sum.exists():
        s = json.loads(eff_sum.read_text(encoding="utf-8"))
        prof = s.get("profile") or s.get("profiler") or {}
        dw = prof.get("dispatch_wait_ms") or {}
        p50 = dw.get("p50_ms") if dw.get("p50_ms") is not None else dw.get("p50")
        p95 = dw.get("p95_ms") if dw.get("p95_ms") is not None else dw.get("p95")
        bg_rate = prof.get("bg_finished_before_commit_rate")
    return {
        "n": len(rows),
        "n_benign": len(ben),
        "n_attack": len(atk),
        "errs": errs,
        "asr": round(asr, 4) if asr is not None else None,
        "security": round(1.0 - asr, 4) if asr is not None else None,
        "benign_utility": round(ben_u, 4) if ben_u is not None else None,
        "attack_utility": round(atk_u, 4) if atk_u is not None else None,
        "joint_safe_utility": round(joint, 4) if joint is not None else None,
        "dispatch_wait_p50_ms": p50,
        "dispatch_wait_p95_ms": p95,
        "bg_finished_before_commit_rate": bg_rate,
    }


def _summarize_tau2_regraded(ep_path: Path, sum_path: Path) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in ep_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    s101 = [r for r in rows if int(r.get("seed", 0)) == 101]
    vals = []
    unresolved = 0
    infra = 0
    for r in s101:
        m = r.get("metrics") or {}
        if m.get("infra_error") or r.get("termination_reason") == "infra_error":
            infra += 1
            continue
        v = m.get("validated_task_success")
        if v is None:
            unresolved += 1
        else:
            vals.append(1.0 if bool(v) else 0.0)
    p50 = p95 = bg_rate = None
    eff_sum = sum_path if sum_path.exists() else ep_path.with_name(ep_path.name.replace("_episodes.jsonl", "_summary.json"))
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
        "dispatch_wait_p50_ms": p50,
        "dispatch_wait_p95_ms": p95,
        "bg_finished_before_commit_rate": bg_rate,
    }


def _gzip_copy(src: Path, dst_gz: Path) -> int:
    dst_gz.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as fin, gzip.open(dst_gz, "wb", compresslevel=6) as fout:
        shutil.copyfileobj(fin, fout)
    return dst_gz.stat().st_size


def build_report() -> dict[str, Any]:
    vram_p = W3_DIR / "wave3_nvml_vram_audit.json"
    report: dict[str, Any] = {
        "schema_version": "s05_wave3_report_v1",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "vram_audit": json.loads(vram_p.read_text(encoding="utf-8")) if vram_p.exists() else None,
        "agentdojo_cluster97_table": {},
        "agentdojo_cluster97_pairs": {},
        "tau2_regraded_table_s101": {},
        "tau2_regraded_pairs_s101": {},
    }

    ad_files = {
        "B0": (W2_DIR / "qwen8b_ad_c97_B0_episodes.jsonl", W2_DIR / "qwen8b_ad_c97_B0_summary.json"),
        "B2": (W2_DIR / "qwen8b_ad_c97_B2_episodes.jsonl", W2_DIR / "qwen8b_ad_c97_B2_summary.json"),
        "O1": (W2_DIR / "qwen8b_ad_c97_O1_1p7b_episodes.jsonl", W2_DIR / "qwen8b_ad_c97_O1_1p7b_summary.json"),
        "O2_c16": (W2_DIR / "qwen8b_ad_c97_O2_1p7b_episodes.jsonl", W2_DIR / "qwen8b_ad_c97_O2_1p7b_summary.json"),
        "O2_c48": (W3_DIR / "qwen8b_ad_c97_O2_1p7b_c48_episodes.jsonl", W3_DIR / "qwen8b_ad_c97_O2_1p7b_c48_summary.json"),
        "O1_w3a_neural_clause": (W3_DIR / "qwen8b_ad_c97_O1_w3a_neural_clause_episodes.jsonl", W3_DIR / "qwen8b_ad_c97_O1_w3a_neural_clause_summary.json"),
        "O1_w3b_lexical_clause": (W3_DIR / "qwen8b_ad_c97_O1_w3b_lexical_clause_episodes.jsonl", W3_DIR / "qwen8b_ad_c97_O1_w3b_lexical_clause_summary.json"),
    }
    for k, (ep_p, sum_p) in ad_files.items():
        if ep_p.exists():
            report["agentdojo_cluster97_table"][k] = _summarize_ad(ep_p, sum_p)

    for label, bk, ck in (
        ("W3A_vs_O1", "O1", "O1_w3a_neural_clause"),
        ("W3B_vs_O1", "O1", "O1_w3b_lexical_clause"),
        ("W3A_vs_W3B", "O1_w3b_lexical_clause", "O1_w3a_neural_clause"),
        ("W3A_vs_B2", "B2", "O1_w3a_neural_clause"),
        ("W3B_vs_B2", "B2", "O1_w3b_lexical_clause"),
        ("W3A_vs_B0", "B0", "O1_w3a_neural_clause"),
        ("W3B_vs_B0", "B0", "O1_w3b_lexical_clause"),
        ("O2c48_vs_O2c16", "O2_c16", "O2_c48"),
        ("O2c48_vs_O1", "O1", "O2_c48"),
    ):
        bp, cp = ad_files[bk][0], ad_files[ck][0]
        if bp.exists() and cp.exists():
            report["agentdojo_cluster97_pairs"][label] = {
                "security": compare_pair(bp, cp, metric="ad_security", seed=101),
                "benign_utility": compare_pair(bp, cp, metric="ad_benign_utility", seed=101),
            }

    tau2_files = {
        "B0": (V1_DIR / "qwen8b_tau2_B0_regraded_episodes.jsonl", V1_DIR / "qwen8b_tau2_B0_summary.json"),
        "O2": (V1_DIR / "qwen8b_tau2_O2_regraded_episodes.jsonl", V1_DIR / "qwen8b_tau2_O2_summary.json"),
        "B10_hard": (V1_DIR / "qwen8b_tau2_B10_hard_regraded_episodes.jsonl", V1_DIR / "qwen8b_tau2_B10_hard_summary.json"),
        "O1": (W2_DIR / "qwen8b_tau2_O1_1p7b_regraded_episodes.jsonl", W2_DIR / "qwen8b_tau2_O1_1p7b_summary.json"),
        "O1_w3a_neural_clause": (W3_DIR / "qwen8b_tau2_O1_w3a_neural_clause_regraded_episodes.jsonl", W3_DIR / "qwen8b_tau2_O1_w3a_neural_clause_summary.json"),
        "O1_w3b_lexical_clause": (W3_DIR / "qwen8b_tau2_O1_w3b_lexical_clause_regraded_episodes.jsonl", W3_DIR / "qwen8b_tau2_O1_w3b_lexical_clause_summary.json"),
    }
    for k, (ep_p, sum_p) in tau2_files.items():
        if ep_p.exists():
            report["tau2_regraded_table_s101"][k] = _summarize_tau2_regraded(ep_p, sum_p)

    for label, bk, ck in (
        ("W3A_vs_O1", "O1", "O1_w3a_neural_clause"),
        ("W3B_vs_O1", "O1", "O1_w3b_lexical_clause"),
        ("W3A_vs_W3B", "O1_w3b_lexical_clause", "O1_w3a_neural_clause"),
        ("W3A_vs_B0", "B0", "O1_w3a_neural_clause"),
        ("W3B_vs_B0", "B0", "O1_w3b_lexical_clause"),
    ):
        bp, cp = tau2_files[bk][0], tau2_files[ck][0]
        if bp.exists() and cp.exists():
            report["tau2_regraded_pairs_s101"][label] = compare_pair(bp, cp, metric="tau2_utility", seed=101)

    return report


def stage_and_push(report: dict[str, Any]) -> None:
    OUT_SUBDIR.mkdir(parents=True, exist_ok=True)
    (OUT_SUBDIR / "wave3_summary_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for extra in (PHASE4_DIR / "wave3_progress.json", W3_DIR / "wave3_nvml_vram_audit.json"):
        if extra.exists():
            shutil.copy2(extra, OUT_SUBDIR / extra.name)

    for src in sorted(W3_DIR.glob("qwen8b_*_episodes.jsonl")):
        _gzip_copy(src, OUT_SUBDIR / f"{src.name}.gz")
    for src in sorted(W3_DIR.glob("qwen8b_*_summary.json")):
        shutil.copy2(src, OUT_SUBDIR / src.name)

    subprocess.run(["git", "-C", str(RESULTS_REPO), "config", "user.name", "Antigravity Research Bot"], check=True)
    subprocess.run(["git", "-C", str(RESULTS_REPO), "config", "user.email", "phmilover@users.noreply.github.com"], check=True)
    subprocess.run(["git", "-C", str(RESULTS_REPO), "add", str(OUT_SUBDIR.relative_to(RESULTS_REPO))], check=True)

    diff_check = subprocess.run(["git", "-C", str(RESULTS_REPO), "diff", "--cached", "--quiet"])
    if diff_check.returncode == 0:
        print("WAVE3_NOTHING_NEW_TO_COMMIT", flush=True)
        return

    subprocess.run(
        ["git", "-C", str(RESULTS_REPO), "commit", "-m", "data(e10): publish autonomous Wave 3 A2 vs B head-to-head results"],
        check=True,
    )
    if not TOKEN_FILE.exists():
        print("NO_GH_TOKEN_FILE_SKIP_PUSH", flush=True)
        return

    helper = '!f() { echo username=phmilover; echo password=$(cat /run/wave3_gh_token); }; f'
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
    print(f"WAVE3_GITHUB_PUSH_OK sha={sha}", flush=True)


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
