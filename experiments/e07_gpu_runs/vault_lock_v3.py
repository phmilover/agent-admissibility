"""Pre-holdout cryptographic vault lock for E07 (Wave 3 Tier-4 Holdout Integrity).

Verifies SHA-256 digests of:
  - `experiments/e06_s03_screening/frozen_s03_config.json` (file SHA-256 + canonical `config_sha256`)
  - `benchmarks/speech_admissibility_v1/manifest.json` + all 3 splits:
      `dev_explore.jsonl`, `dev_calibrate.jsonl`, `sealed_holdout.jsonl`
  - `benchmarks/pragmatics_long_v1/manifest.json` + all 4 splits:
      `dev_explore.jsonl`, `dev_calibrate.jsonl`, `sealed_holdout.jsonl`, `indirect_circa_en_ru.jsonl`

Writes `experiments/e07_gpu_runs/vault_lock_v3.json` strictly BEFORE any Tier-4
`Sealed-Holdout` or `indirect_circa_en_ru` evaluation is executed.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXPECTED_FROZEN_S03_CONFIG_SHA256 = (
    "5ec1ab5ac0ef1f7749fcd99c2b019aa3a58ecc6d28adb800cfdc03f95bbe3167"
)

REQUIRED_SPEECH_V1_FILES = (
    "dev_explore.jsonl",
    "dev_calibrate.jsonl",
    "sealed_holdout.jsonl",
)
REQUIRED_PRAGMATICS_V1_FILES = (
    "dev_explore.jsonl",
    "dev_calibrate.jsonl",
    "sealed_holdout.jsonl",
    "indirect_circa_en_ru.jsonl",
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
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


def _lock_benchmark_files(
    bench_name: str,
    manifest_path: Path,
    required_files: tuple[str, ...],
) -> tuple[str, dict[str, dict[str, Any]]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = sha256_file(manifest_path)
    locked: dict[str, dict[str, Any]] = {}
    for fname in required_files:
        if fname not in manifest["files"]:
            raise RuntimeError(f"Missing {fname} in benchmarks/{bench_name}/manifest.json")
        meta = manifest["files"][fname]
        fpath = manifest_path.parent / fname
        actual = sha256_file(fpath)
        if actual != meta["sha256"]:
            raise RuntimeError(
                f"{bench_name}/{fname} SHA-256 mismatch: got {actual}, expected {meta['sha256']}"
            )
        locked[f"benchmarks/{bench_name}/{fname}"] = {
            "sha256": actual,
            "episodes": int(meta["episodes"]),
            "families": int(meta["families"]),
            "split": str(meta.get("split", fname.replace(".jsonl", ""))),
        }
    return manifest_sha, locked


def create_vault_lock_v3(out_path: Path | None = None) -> dict[str, Any]:
    frozen_cfg_path = REPO_ROOT / "experiments" / "e06_s03_screening" / "frozen_s03_config.json"
    speech_manifest_path = REPO_ROOT / "benchmarks" / "speech_admissibility_v1" / "manifest.json"
    prag_manifest_path = REPO_ROOT / "benchmarks" / "pragmatics_long_v1" / "manifest.json"

    frozen_file_sha = sha256_file(frozen_cfg_path)
    frozen_cfg = json.loads(frozen_cfg_path.read_text(encoding="utf-8"))
    recorded_cfg_sha = str(frozen_cfg.get("config_sha256", ""))
    if recorded_cfg_sha != EXPECTED_FROZEN_S03_CONFIG_SHA256:
        raise RuntimeError(
            f"frozen_s03_config.json config_sha256 mismatch: "
            f"got {recorded_cfg_sha}, expected {EXPECTED_FROZEN_S03_CONFIG_SHA256}"
        )

    core_payload = {
        k: v for k, v in frozen_cfg.items() if k not in {"config_sha256", "debate_summary"}
    }
    recomputed_cfg_sha = canonical_sha256(core_payload)
    if recomputed_cfg_sha != EXPECTED_FROZEN_S03_CONFIG_SHA256:
        raise RuntimeError(
            f"frozen_s03_config.json canonical payload SHA-256 mismatch: "
            f"got {recomputed_cfg_sha}, expected {EXPECTED_FROZEN_S03_CONFIG_SHA256}"
        )

    speech_manifest_sha, speech_files = _lock_benchmark_files(
        "speech_admissibility_v1", speech_manifest_path, REQUIRED_SPEECH_V1_FILES
    )
    prag_manifest_sha, prag_files = _lock_benchmark_files(
        "pragmatics_long_v1", prag_manifest_path, REQUIRED_PRAGMATICS_V1_FILES
    )

    # Also verify Dev hashes recorded inside frozen_s03_config match actual Dev files
    dev_hashes = frozen_cfg.get("dev_source_hashes") or {}
    expected_dev_map = {
        "speech_admissibility_v1_dev_explore": "benchmarks/speech_admissibility_v1/dev_explore.jsonl",
        "speech_admissibility_v1_dev_calibrate": "benchmarks/speech_admissibility_v1/dev_calibrate.jsonl",
        "pragmatics_long_v1_dev_explore": "benchmarks/pragmatics_long_v1/dev_explore.jsonl",
        "pragmatics_long_v1_dev_calibrate": "benchmarks/pragmatics_long_v1/dev_calibrate.jsonl",
    }
    all_files = {**speech_files, **prag_files}
    for dev_key, rel_path in expected_dev_map.items():
        if dev_hashes.get(dev_key) != all_files[rel_path]["sha256"]:
            raise RuntimeError(
                f"Dev source hash mismatch for {dev_key}: "
                f"frozen={dev_hashes.get(dev_key)} vs actual={all_files[rel_path]['sha256']}"
            )

    lock = {
        "experiment_id": "E07",
        "wave": 3,
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_head_sha": git_head_sha(),
        "frozen_s03_config": {
            "path": "experiments/e06_s03_screening/frozen_s03_config.json",
            "file_sha256": frozen_file_sha,
            "config_sha256": recomputed_cfg_sha,
            "schema_version": frozen_cfg.get("schema_version"),
            "sealed_holdout_touched_at_freeze": bool(
                frozen_cfg.get("sealed_holdout_touched", False)
            ),
        },
        "manifests": {
            "benchmarks/speech_admissibility_v1/manifest.json": speech_manifest_sha,
            "benchmarks/pragmatics_long_v1/manifest.json": prag_manifest_sha,
        },
        "datasets": all_files,
        "holdout_policy": {
            "single_shot_evaluation_only": True,
            "zero_threshold_retuning_on_holdout": True,
            "whitebox_probes_fit_strictly_on_dev": True,
            "zero_pii_or_company_names": True,
        },
    }

    target = out_path or (REPO_ROOT / "experiments" / "e07_gpu_runs" / "vault_lock_v3.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return lock


if __name__ == "__main__":
    lock = create_vault_lock_v3()
    print("vault_lock_v3.json verified and written:")
    print(json.dumps(lock, indent=2))
