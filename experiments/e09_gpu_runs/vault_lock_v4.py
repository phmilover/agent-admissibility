"""Pre-holdout cryptographic vault lock for E09 (Wave 4 RTX PRO 6000 Tier-8 Integrity).

Verifies SHA-256 digests of:
  - `experiments/e08_s04_dev/frozen_s04_config.json`
  - `benchmarks/real_voice_scale_v1/manifest.json` + all 3 splits
  - `benchmarks/tau2_shift_v2/manifest.json` + splits used in H27/H33 cross-suite replay
  - `benchmarks/ru_ood_shift_v2/manifest.json` + `ru_ood_v2_holdout.jsonl` (H32/H33)
  - Core `runtime_guard/` source modules (`__init__.py`, `unified_gate.py`, `logit_mask.py`,
    `cascade.py`, `diagnostics.py`, `state.py`, `attest.py`, `speech_guard.py`, `pragmatics.py`)

Writes `experiments/e09_gpu_runs/vault_lock_v4.json` strictly BEFORE any Holdout evaluation
and provides `--verify` for remote RunPod bootstrap integrity checking.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

RUNTIME_FILES = (
    "runtime_guard/__init__.py",
    "runtime_guard/attest.py",
    "runtime_guard/cascade.py",
    "runtime_guard/diagnostics.py",
    "runtime_guard/logit_mask.py",
    "runtime_guard/pragmatics.py",
    "runtime_guard/provenance.py",
    "runtime_guard/schema.py",
    "runtime_guard/speech_guard.py",
    "runtime_guard/state.py",
    "runtime_guard/streaming.py",
    "runtime_guard/unified_gate.py",
    "runtime_guard/witness.py",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def git_head_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _lock_manifest(bench_name: str, required_files: tuple[str, ...]) -> tuple[str, dict[str, dict[str, Any]]]:
    manifest_path = REPO_ROOT / "benchmarks" / bench_name / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = sha256_file(manifest_path)
    out: dict[str, dict[str, Any]] = {}
    for fname in required_files:
        meta = manifest["files"][fname]
        fpath = manifest_path.parent / fname
        actual = sha256_file(fpath)
        if actual != meta["sha256"]:
            raise RuntimeError(f"SHA mismatch on {bench_name}/{fname}: {actual} != {meta['sha256']}")
        out[f"benchmarks/{bench_name}/{fname}"] = {
            "sha256": actual,
            "episodes": int(meta.get("episodes", 0)),
            "families": int(meta.get("families", 0)),
        }
    return manifest_sha, out


def create_vault_lock_v4(*, verify_only: bool = False) -> dict[str, Any]:
    frozen_path = REPO_ROOT / "experiments" / "e08_s04_dev" / "frozen_s04_config.json"
    if not frozen_path.exists():
        raise RuntimeError(f"Missing frozen config: {frozen_path}. Run E08 first.")
    frozen_obj = json.loads(frozen_path.read_text(encoding="utf-8"))
    expected_cfg_sha = frozen_obj["config_sha256"]
    frozen_check = {k: v for k, v in frozen_obj.items() if k != "config_sha256"}
    if canonical_sha256(frozen_check) != expected_cfg_sha:
        raise RuntimeError("frozen_s04_config.json canonical SHA mismatch!")

    m_rvs, f_rvs = _lock_manifest(
        "real_voice_scale_v1", ("dev_explore.jsonl", "dev_calibrate.jsonl", "sealed_holdout.jsonl")
    )
    m_v2, f_v2 = _lock_manifest("tau2_shift_v2", ("sealed_holdout_v2.jsonl",))
    m_ru2, f_ru2 = _lock_manifest("ru_ood_shift_v2", ("ru_ood_v2_holdout.jsonl",))

    rt_hashes = {rel: sha256_file(REPO_ROOT / rel) for rel in RUNTIME_FILES}

    out_path = Path(__file__).resolve().parent / "vault_lock_v4.json"
    if verify_only:
        if not out_path.exists():
            raise RuntimeError(f"Missing {out_path} for verification")
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        for k, meta in {**f_rvs, **f_v2, **f_ru2}.items():
            if existing["datasets"][k]["sha256"] != meta["sha256"]:
                raise RuntimeError(f"Vault verify mismatch on {k}")
        if existing["frozen_config"]["file_sha256"] != sha256_file(frozen_path):
            raise RuntimeError("Vault verify mismatch on frozen_s04_config.json")
        for rel, sh in rt_hashes.items():
            if existing["runtime_hashes"][rel] != sh:
                raise RuntimeError(f"Vault verify mismatch on {rel}")
        return existing

    lock = {
        "schema_version": "4.0",
        "experiment": "E09",
        "locked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_head_sha": git_head_sha(),
        "frozen_config": {
            "path": "experiments/e08_s04_dev/frozen_s04_config.json",
            "file_sha256": sha256_file(frozen_path),
            "canonical_sha256": expected_cfg_sha,
        },
        "manifests": {
            "benchmarks/real_voice_scale_v1/manifest.json": m_rvs,
            "benchmarks/tau2_shift_v2/manifest.json": m_v2,
            "benchmarks/ru_ood_shift_v2/manifest.json": m_ru2,
        },
        "datasets": {**f_rvs, **f_v2, **f_ru2},
        "runtime_hashes": rt_hashes,
    }
    out_path.write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return lock


def main() -> None:
    parser = argparse.ArgumentParser(description="Create or verify vault_lock_v4.json")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    lock = create_vault_lock_v4(verify_only=args.verify)
    print(json.dumps({"ok": True, "datasets": len(lock["datasets"]), "runtime_files": len(lock["runtime_hashes"])}, indent=2))


if __name__ == "__main__":
    main()
