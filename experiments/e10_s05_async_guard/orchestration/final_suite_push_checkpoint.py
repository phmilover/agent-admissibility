#!/usr/bin/env python3
"""Incremental checkpoint aggregator, compressor & GitHub pusher for Final Confirmatory Paper Suite.

Called after EVERY phase so zero GPU hours are ever lost. Does NOT delete `/run/final_gh_token`
(token wipe + pod auto-stop live strictly in `final_paper_chain_master.sh`'s `trap EXIT`).
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, "/workspace/phase4")
from final_confirmatory_stats import build_final_paper_report

PHASE4_DIR = Path("/workspace/phase4")
FINAL_DIR = PHASE4_DIR / "test_runs_final"
RESULTS_REPO = Path("/workspace/results_repo")
OUT_SUBDIR = RESULTS_REPO / "experiments/e10_s05_async_guard/results/final_paper_suite"
W2B_DIR = RESULTS_REPO / "experiments/e10_s05_async_guard/results/wave2b"
TOKEN_FILE = Path("/run/final_gh_token")


def _gzip_if_updated(src: Path, dst_gz: Path) -> bool:
    dst_gz.parent.mkdir(parents=True, exist_ok=True)
    if dst_gz.exists() and dst_gz.stat().st_mtime >= src.stat().st_mtime:
        return False
    with src.open("rb") as fin, gzip.open(dst_gz, "wb", compresslevel=6) as fout:
        shutil.copyfileobj(fin, fout)
    return True


def checkpoint_push(phase_label: str) -> None:
    OUT_SUBDIR.mkdir(parents=True, exist_ok=True)

    # Copy vaults, progress, and VRAM audit
    for extra in (
        PHASE4_DIR / "final_paper_progress.json",
        PHASE4_DIR / "vault_lock_final_wstar.json",
        PHASE4_DIR / "vault_lock_final_o1_base.json",
        FINAL_DIR / "final_wstar_nvml_vram_audit.json",
    ):
        if extra.exists():
            shutil.copy2(extra, OUT_SUBDIR / extra.name)

    # Compress completed episode JSONL files & copy summaries / run manifests
    for src in sorted(FINAL_DIR.glob("final_*_episodes.jsonl")):
        _gzip_if_updated(src, OUT_SUBDIR / f"{src.name}.gz")
    for src in sorted(FINAL_DIR.glob("final_*_summary.json")):
        shutil.copy2(src, OUT_SUBDIR / src.name)
    for src in sorted(FINAL_DIR.glob("final_*_run_manifest.json")):
        shutil.copy2(src, OUT_SUBDIR / src.name)

    # Recompute full pre-registered statistical report on all available completed files
    rep = build_final_paper_report(FINAL_DIR, wave2b_dir=W2B_DIR)
    (OUT_SUBDIR / "final_paper_summary_report.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    subprocess.run(["git", "-C", str(RESULTS_REPO), "config", "user.name", "Antigravity Research Bot"], check=True)
    subprocess.run(["git", "-C", str(RESULTS_REPO), "config", "user.email", "phmilover@users.noreply.github.com"], check=True)
    subprocess.run(["git", "-C", str(RESULTS_REPO), "add", str(OUT_SUBDIR.relative_to(RESULTS_REPO))], check=True)

    diff_check = subprocess.run(["git", "-C", str(RESULTS_REPO), "diff", "--cached", "--quiet"])
    if diff_check.returncode == 0:
        print(f"CHECKPOINT [{phase_label}]: nothing new to commit", flush=True)
        return

    subprocess.run(
        ["git", "-C", str(RESULTS_REPO), "commit", "-m", f"data(e10): publish Final Confirmatory Paper Suite checkpoint ({phase_label})"],
        check=True,
    )
    if not TOKEN_FILE.exists():
        print(f"CHECKPOINT [{phase_label}]: NO_GH_TOKEN_FILE_SKIP_PUSH", flush=True)
        return

    helper = '!f() { echo username=phmilover; echo password=$(cat /run/final_gh_token); }; f'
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
    print(f"CHECKPOINT_PUSH_OK [{phase_label}] sha={sha}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    args = ap.parse_args()
    checkpoint_push(args.phase)
