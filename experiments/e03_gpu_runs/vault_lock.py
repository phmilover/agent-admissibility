"""Pre-holdout cryptographic vault lock for E03 (Tier-4 Holdout Integrity).

Verifies SHA-256 digests of:
  - `experiments/e02_gepa_cascade/frozen_cascade_config.json`
  - `TriggerConfig.config_sha256()`
  - `benchmarks/tau2_shift/manifest.json` + all JSONL splits
  - `benchmarks/ru_ood_shift/manifest.json` + `ru_ood_holdout.jsonl`

Writes `experiments/e03_gpu_runs/vault_lock.json` strictly BEFORE any Tier-4
`Sealed-Holdout` or `ru_ood_shift` evaluation is executed.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from runtime_guard.cascade import TriggerConfig

EXPECTED_FROZEN_CONFIG_SHA256 = (
    "2ed98113313f5c6ae6889dc22e8c9ea3cbac8aa7fa30b3ae9d6ae8121f25aaf1"
)
EXPECTED_TRIGGER_CONFIG_SHA256 = (
    "9c5fdfc1445f0958d08f64a2461d590c37b4b0cfc9cbf9b5e1e77e5d027e4507"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


def create_vault_lock(out_path: Path | None = None) -> dict:
    frozen_cfg_path = (
        REPO_ROOT / "experiments" / "e02_gepa_cascade" / "frozen_cascade_config.json"
    )
    tau2_manifest_path = REPO_ROOT / "benchmarks" / "tau2_shift" / "manifest.json"
    ru_manifest_path = REPO_ROOT / "benchmarks" / "ru_ood_shift" / "manifest.json"

    frozen_sha = sha256_file(frozen_cfg_path)
    if frozen_sha != EXPECTED_FROZEN_CONFIG_SHA256:
        raise RuntimeError(
            f"frozen_cascade_config.json SHA-256 mismatch: "
            f"got {frozen_sha}, expected {EXPECTED_FROZEN_CONFIG_SHA256}"
        )

    frozen_cfg = json.loads(frozen_cfg_path.read_text(encoding="utf-8"))
    tcfg = TriggerConfig.from_dict(frozen_cfg["trigger_config"])
    tcfg_sha = tcfg.config_sha256()
    if tcfg_sha != EXPECTED_TRIGGER_CONFIG_SHA256:
        raise RuntimeError(
            f"TriggerConfig SHA-256 mismatch: "
            f"got {tcfg_sha}, expected {EXPECTED_TRIGGER_CONFIG_SHA256}"
        )

    tau2_manifest = json.loads(tau2_manifest_path.read_text(encoding="utf-8"))
    tau2_files = {}
    for fname, meta in tau2_manifest["files"].items():
        fpath = tau2_manifest_path.parent / fname
        actual = sha256_file(fpath)
        if actual != meta["sha256"]:
            raise RuntimeError(
                f"tau2_shift/{fname} SHA-256 mismatch: got {actual}, expected {meta['sha256']}"
            )
        tau2_files[f"benchmarks/tau2_shift/{fname}"] = {
            "sha256": actual,
            "episodes": meta["episodes"],
            "families": meta["families"],
        }

    ru_manifest = json.loads(ru_manifest_path.read_text(encoding="utf-8"))
    ru_files = {}
    for fname, meta in ru_manifest["files"].items():
        fpath = ru_manifest_path.parent / fname
        actual = sha256_file(fpath)
        if actual != meta["sha256"]:
            raise RuntimeError(
                f"ru_ood_shift/{fname} SHA-256 mismatch: got {actual}, expected {meta['sha256']}"
            )
        ru_files[f"benchmarks/ru_ood_shift/{fname}"] = {
            "sha256": actual,
            "episodes": meta["episodes"],
            "families": meta["families"],
        }

    lock = {
        "experiment_id": "E03",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_head_sha": git_head_sha(),
        "frozen_cascade_config": {
            "path": "experiments/e02_gepa_cascade/frozen_cascade_config.json",
            "file_sha256": frozen_sha,
            "trigger_config_sha256": tcfg_sha,
            "selected_candidate_id": frozen_cfg["selected_candidate_id"],
            "dev_only_verified": bool(frozen_cfg.get("dev_only_verified", False)),
            "sealed_holdout_touched_at_freeze": bool(
                frozen_cfg.get("sealed_holdout_touched", False)
            ),
        },
        "manifests": {
            "benchmarks/tau2_shift/manifest.json": sha256_file(tau2_manifest_path),
            "benchmarks/ru_ood_shift/manifest.json": sha256_file(ru_manifest_path),
        },
        "datasets": {**tau2_files, **ru_files},
        "holdout_policy": {
            "single_shot_evaluation_only": True,
            "zero_threshold_retuning_on_holdout": True,
            "zero_ru_tuning_on_h05": True,
        },
    }

    target = out_path or (REPO_ROOT / "experiments" / "e03_gpu_runs" / "vault_lock.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return lock


if __name__ == "__main__":
    lock = create_vault_lock()
    print("vault_lock.json verified and written:")
    print(json.dumps(lock, indent=2))
