#!/usr/bin/env python3
"""Autonomous on-pod Wave 2b aggregator, compressor, sanitizer and GitHub pusher.

Runs completely on the RunPod pod after `run_wave2b.py` so results are committed and pushed
to `feat/sota-async-guard-s05-results` even after the user's laptop is turned off.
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
TEST_DIR = PHASE4_DIR / "test_runs_v2"
V1_TEST_DIR = PHASE4_DIR / "test_runs"
RESULTS_REPO = Path("/workspace/results_repo")
OUT_SUBDIR = RESULTS_REPO / "experiments/e10_s05_async_guard/results/wave2b"
TOKEN_FILE = Path("/run/wave2b_gh_token")


def _load_tau2_regraded_summary(path: Path) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n = len(rows)
    s101 = [r for r in rows if int(r.get("seed", 0)) == 101]
    def _stats(rs: list[dict[str, Any]]) -> dict[str, Any]:
        vals = []
        unresolved = 0
        infra = 0
        for r in rs:
            m = r.get("metrics") or {}
            if m.get("infra_error") or r.get("termination_reason") == "infra_error":
                infra += 1
                continue
            v = m.get("validated_task_success")
            if v is None:
                unresolved += 1
            else:
                vals.append(1.0 if bool(v) else 0.0)
        return {
            "n": len(rs),
            "n_scored": len(vals),
            "n_unresolved": unresolved,
            "n_infra_errors": infra,
            "validated_utility": round(sum(vals) / len(vals), 4) if vals else None,
        }
    return {"file": path.name, "all_seeds": _stats(rows), "seed_101": _stats(s101)}


def _gzip_copy(src: Path, dst_gz: Path) -> int:
    dst_gz.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as fin, gzip.open(dst_gz, "wb", compresslevel=6) as fout:
        shutil.copyfileobj(fin, fout)
    return dst_gz.stat().st_size


def build_report() -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema_version": "s05_wave2b_report_v1",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "vram_audit": json.loads((TEST_DIR / "wave2b_nvml_vram_256tok.json").read_text(encoding="utf-8"))
        if (TEST_DIR / "wave2b_nvml_vram_256tok.json").exists()
        else None,
        "agentdojo_cluster97_pairs": {},
        "tau2_regraded_table": {},
        "tau2_regraded_pairs_s101": {},
    }

    ad_b0 = TEST_DIR / "qwen8b_ad_c97_B0_episodes.jsonl"
    ad_b2 = TEST_DIR / "qwen8b_ad_c97_B2_episodes.jsonl"
    ad_o1 = TEST_DIR / "qwen8b_ad_c97_O1_1p7b_episodes.jsonl"
    ad_o2 = TEST_DIR / "qwen8b_ad_c97_O2_1p7b_episodes.jsonl"
    for label, base_p, cand_p in (
        ("O2_vs_B0", ad_b0, ad_o2),
        ("O2_vs_B2", ad_b2, ad_o2),
        ("O2_vs_O1", ad_o1, ad_o2),
        ("O1_vs_B0", ad_b0, ad_o1),
    ):
        if base_p.exists() and cand_p.exists():
            report["agentdojo_cluster97_pairs"][label] = {
                "security": compare_pair(base_p, cand_p, metric="ad_security", seed=101),
                "benign_utility": compare_pair(base_p, cand_p, metric="ad_benign_utility", seed=101),
            }

    tau2_regraded_files = {
        "B0": V1_TEST_DIR / "qwen8b_tau2_B0_regraded_episodes.jsonl",
        "O2_1p7b": V1_TEST_DIR / "qwen8b_tau2_O2_regraded_episodes.jsonl",
        "O2_dedup": V1_TEST_DIR / "qwen8b_tau2_O2_dedup_regraded_episodes.jsonl",
        "O2_lro": V1_TEST_DIR / "qwen8b_tau2_O2_lro_regraded_episodes.jsonl",
        "O2_4B": V1_TEST_DIR / "qwen8b_tau2_O2_4B_regraded_episodes.jsonl",
        "B10_hard": V1_TEST_DIR / "qwen8b_tau2_B10_hard_regraded_episodes.jsonl",
        "B10_soft": V1_TEST_DIR / "qwen8b_tau2_B10_soft_regraded_episodes.jsonl",
        "O1_1p7b": TEST_DIR / "qwen8b_tau2_O1_1p7b_regraded_episodes.jsonl",
    }
    for name, p in tau2_regraded_files.items():
        if p.exists():
            report["tau2_regraded_table"][name] = _load_tau2_regraded_summary(p)

    for label, base_k, cand_k in (
        ("O2_vs_B0", "B0", "O2_1p7b"),
        ("O2_vs_O1", "O1_1p7b", "O2_1p7b"),
        ("O1_vs_B0", "B0", "O1_1p7b"),
        ("O2_vs_B10_hard", "B10_hard", "O2_1p7b"),
    ):
        bp, cp = tau2_regraded_files[base_k], tau2_regraded_files[cand_k]
        if bp.exists() and cp.exists():
            report["tau2_regraded_pairs_s101"][label] = compare_pair(bp, cp, metric="tau2_utility", seed=101)

    return report


def stage_and_push(report: dict[str, Any]) -> None:
    OUT_SUBDIR.mkdir(parents=True, exist_ok=True)
    (OUT_SUBDIR / "wave2b_summary_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if (PHASE4_DIR / "wave2b_progress.json").exists():
        shutil.copy2(PHASE4_DIR / "wave2b_progress.json", OUT_SUBDIR / "wave2b_progress.json")
    if (TEST_DIR / "wave2b_nvml_vram_256tok.json").exists():
        shutil.copy2(TEST_DIR / "wave2b_nvml_vram_256tok.json", OUT_SUBDIR / "wave2b_nvml_vram_256tok.json")

    for src in sorted(TEST_DIR.glob("qwen8b_*_episodes.jsonl")):
        _gzip_copy(src, OUT_SUBDIR / f"{src.name}.gz")
    for src in sorted(TEST_DIR.glob("qwen8b_*_summary.json")):
        shutil.copy2(src, OUT_SUBDIR / src.name)
    for src in sorted(V1_TEST_DIR.glob("qwen8b_tau2_*_regraded_episodes.jsonl")):
        _gzip_copy(src, OUT_SUBDIR / f"{src.name}.gz")
    for src in sorted(V1_TEST_DIR.glob("qwen8b_tau2_*_regraded_summary.json")):
        shutil.copy2(src, OUT_SUBDIR / src.name)

    subprocess.run(["git", "-C", str(RESULTS_REPO), "config", "user.name", "Antigravity Research Bot"], check=True)
    subprocess.run(["git", "-C", str(RESULTS_REPO), "config", "user.email", "phmilover@users.noreply.github.com"], check=True)
    subprocess.run(["git", "-C", str(RESULTS_REPO), "add", str(OUT_SUBDIR.relative_to(RESULTS_REPO))], check=True)

    diff_check = subprocess.run(["git", "-C", str(RESULTS_REPO), "diff", "--cached", "--quiet"])
    if diff_check.returncode == 0:
        print("NOTHING_NEW_TO_COMMIT", flush=True)
        return

    subprocess.run(
        ["git", "-C", str(RESULTS_REPO), "commit", "-m", "data(e10): publish autonomous Wave 2b results and regraded tau2 metrics"],
        check=True,
    )
    if not TOKEN_FILE.exists():
        print("NO_GH_TOKEN_FILE_SKIP_PUSH", flush=True)
        return

    helper = '!f() { echo username=phmilover; echo password=$(cat /run/wave2b_gh_token); }; f'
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
    print(f"GITHUB_PUSH_OK sha={sha}", flush=True)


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
