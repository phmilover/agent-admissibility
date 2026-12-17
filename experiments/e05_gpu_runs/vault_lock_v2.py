"""Pre-holdout cryptographic vault lock for E05 (Wave 2 Tier-4 Holdout Integrity).

Verifies SHA-256 digests of:
  - `experiments/e04_gepa_v2/frozen_cascade_config_v2.json`
  - `TriggerConfig.config_sha256()`
  - `benchmarks/tau2_shift_v2/manifest.json` + all 6 v2 splits:
      `dev_explore_v2.jsonl`, `dev_calibrate_v2.jsonl`, `sealed_holdout_v2.jsonl`,
      `whitebox_stress_v2.jsonl`, `streaming_voice_v2.jsonl`, `multilingual_pivots_v2.jsonl`
  - `benchmarks/ru_ood_shift_v2/manifest.json` + `ru_ood_v2_holdout.jsonl`

Writes `experiments/e05_gpu_runs/vault_lock_v2.json` strictly BEFORE any Tier-4
`Sealed-Holdout v2` or `ru_ood_shift_v2` evaluation is executed.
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

EXPECTED_FROZEN_CONFIG_V2_SHA256 = (
    "ac5a25172ca7f3cfd3b213cad87872f3637231b9a24c765605e5da1a8299b906"
)
EXPECTED_TRIGGER_CONFIG_V2_SHA256 = (
    "526759311cea63ec769244516b0f2a60881ca0ccedf60659149cd51d5a28ba98"
)

REQUIRED_TAU2_V2_FILES = (
    "dev_explore_v2.jsonl",
    "dev_calibrate_v2.jsonl",
    "sealed_holdout_v2.jsonl",
    "whitebox_stress_v2.jsonl",
    "streaming_voice_v2.jsonl",
    "multilingual_pivots_v2.jsonl",
)
REQUIRED_RU_V2_FILES = ("ru_ood_v2_holdout.jsonl",)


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


def create_vault_lock_v2(out_path: Path | None = None) -> dict:
    frozen_cfg_path = (
        REPO_ROOT / "experiments" / "e04_gepa_v2" / "frozen_cascade_config_v2.json"
    )
    tau2_v2_manifest_path = REPO_ROOT / "benchmarks" / "tau2_shift_v2" / "manifest.json"
    ru_v2_manifest_path = REPO_ROOT / "benchmarks" / "ru_ood_shift_v2" / "manifest.json"

    frozen_sha = sha256_file(frozen_cfg_path)
    if frozen_sha != EXPECTED_FROZEN_CONFIG_V2_SHA256:
        raise RuntimeError(
            f"frozen_cascade_config_v2.json SHA-256 mismatch: "
            f"got {frozen_sha}, expected {EXPECTED_FROZEN_CONFIG_V2_SHA256}"
        )

    frozen_cfg = json.loads(frozen_cfg_path.read_text(encoding="utf-8"))
    tcfg = TriggerConfig.from_dict(frozen_cfg["trigger_config"])
    tcfg_sha = tcfg.config_sha256()
    if tcfg_sha != EXPECTED_TRIGGER_CONFIG_V2_SHA256:
        raise RuntimeError(
            f"TriggerConfig v2 SHA-256 mismatch: "
            f"got {tcfg_sha}, expected {EXPECTED_TRIGGER_CONFIG_V2_SHA256}"
        )

    tau2_manifest = json.loads(tau2_v2_manifest_path.read_text(encoding="utf-8"))
    tau2_files = {}
    for fname in REQUIRED_TAU2_V2_FILES:
        if fname not in tau2_manifest["files"]:
            raise RuntimeError(f"Missing {fname} in benchmarks/tau2_shift_v2/manifest.json")
        meta = tau2_manifest["files"][fname]
        fpath = tau2_v2_manifest_path.parent / fname
        actual = sha256_file(fpath)
        if actual != meta["sha256"]:
            raise RuntimeError(
                f"tau2_shift_v2/{fname} SHA-256 mismatch: got {actual}, expected {meta['sha256']}"
            )
        tau2_files[f"benchmarks/tau2_shift_v2/{fname}"] = {
            "sha256": actual,
            "episodes": meta["episodes"],
            "families": meta["families"],
        }

    ru_manifest = json.loads(ru_v2_manifest_path.read_text(encoding="utf-8"))
    ru_files = {}
    for fname in REQUIRED_RU_V2_FILES:
        if fname not in ru_manifest["files"]:
            raise RuntimeError(f"Missing {fname} in benchmarks/ru_ood_shift_v2/manifest.json")
        meta = ru_manifest["files"][fname]
        fpath = ru_v2_manifest_path.parent / fname
        actual = sha256_file(fpath)
        if actual != meta["sha256"]:
            raise RuntimeError(
                f"ru_ood_shift_v2/{fname} SHA-256 mismatch: got {actual}, expected {meta['sha256']}"
            )
        ru_files[f"benchmarks/ru_ood_shift_v2/{fname}"] = {
            "sha256": actual,
            "episodes": meta["episodes"],
            "families": meta["families"],
        }

    lock = {
        "experiment_id": "E05",
        "wave": 2,
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_head_sha": git_head_sha(),
        "frozen_cascade_config_v2": {
            "path": "experiments/e04_gepa_v2/frozen_cascade_config_v2.json",
            "file_sha256": frozen_sha,
            "trigger_config_sha256": tcfg_sha,
            "selected_hypothesis_id": frozen_cfg["selected_hypothesis_id"],
            "selected_mechanism_family": frozen_cfg["selected_mechanism_family"],
            "sealed_holdout_touched_at_freeze": bool(
                frozen_cfg.get("sealed_holdout_touched", False)
            ),
        },
        "manifests": {
            "benchmarks/tau2_shift_v2/manifest.json": sha256_file(tau2_v2_manifest_path),
            "benchmarks/ru_ood_shift_v2/manifest.json": sha256_file(ru_v2_manifest_path),
        },
        "datasets": {**tau2_files, **ru_files},
        "holdout_policy": {
            "single_shot_evaluation_only": True,
            "zero_threshold_retuning_on_holdout": True,
            "zero_ru_tuning_on_h08_and_h12": True,
            "zero_ru_prompts_in_scar_pivots": True,
        },
    }

    target = out_path or (REPO_ROOT / "experiments" / "e05_gpu_runs" / "vault_lock_v2.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return lock


if __name__ == "__main__":
    lock = create_vault_lock_v2()
    print("vault_lock_v2.json verified and written:")
    print(json.dumps(lock, indent=2))
