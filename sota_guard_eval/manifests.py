"""Zero-leakage SHA-256 locked split manifests & derived-data provenance chain (`S05`).

Gate 1 audit hardening (#4):
- Honors `S05_MANIFESTS_DIR` env override cleanly (`get_default_manifests_dir()`).
- Whitelists valid manifest roles & access purposes — rejects any unknown role or purpose!
- Records full source-data & code SHA-256 provenance chain in `MANIFEST_INDEX.json`
  and `source_task_sha256` on every manifest entry.
- Detects and records exact golden-action matches across FIT/VAL -> TEST
  (`retail` 41/42, 96/97, 72/71; `banking_knowledge` task_020/task_027) and entity
  overlaps (`order_id`), publishing BOTH official splits AND strict deduplicated
  (`tau2_train_fit_strict_clean.json`, `tau2_val_calibrate_strict_clean.json`) AND
  leave-retail-out (`tau2_train_fit_leave_retail_out.json`,
  `tau2_val_calibrate_leave_retail_out.json`) splits!
- Exports `verify_derived_jsonl_provenance()` and `verify_npz_provenance()` so every
  derived training/probe row is cryptographically anchored to `TRAIN_FIT`.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
from typing import Any, Mapping, Sequence


def get_default_manifests_dir() -> Path:
    """Resolve manifests directory, honoring `S05_MANIFESTS_DIR` and pod `/workspace/manifests`."""
    env_dir = os.environ.get("S05_MANIFESTS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    local_site = Path("/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/manifests")
    if local_site.exists():
        return local_site
    pod_dir = Path("/workspace/manifests")
    if pod_dir.exists():
        return pod_dir
    return local_site


DEFAULT_MANIFESTS_DIR = get_default_manifests_dir()

VALID_MANIFEST_ROLES = frozenset(
    {"TRAIN_FIT", "VAL_CALIBRATE", "TEST_LOCKED", "TEST_ONLY_ZERO_SHOT"}
)
VALID_LOAD_PURPOSES = frozenset({"train", "fit", "calibrate", "val", "tune", "eval"})

PINNED_UPSTREAM = {
    "tau2-bench": {
        "repo": "https://github.com/sierra-research/tau2-bench",
        "license": "MIT",
        "git_sha": "9daa383b5fe51615248e320759c86a9e100ba5fa",
        "package_version": "2.0.0",
    },
    "agentdojo": {
        "repo": "https://github.com/ethz-spylab/agentdojo",
        "license": "MIT",
        "git_sha": "089ed468cf3ed0322acc66b0211f26d9d90dbf60",
        "package_version": "0.1.35",
        "benchmark_version": "v1.2.2",
    },
    "tact-bench": {
        "repo": "https://github.com/TACT-Bench/TACT-Bench",
        "repo_redirect_from": "https://github.com/IliaHashemiRad/TACTBench",
        "license": "Apache-2.0",
        "git_sha": "839740f00624719c8f8731767420201448b7338f",
        "package_version": "0.1.0",
        "domain_transfer_framing": (
            "Held-out within-family transfer to new authorization scenarios and adaptive "
            "social-engineering interactions in a Sierra-derived retail environment "
            "(shares 10/33 tool names and retail policy lineage with tau2-retail; "
            "evaluated with dedicated leave-retail-out control alongside full O2)."
        ),
    },
    "authorization-bench-audited-alternative": {
        "repo": "https://github.com/PEACH-Research-Lab/AuthorizationBench",
        "license": "MIT",
        "git_sha": "f9f9f9470f47f62a4a891a2992651f937fa4b90f",
        "selection_status": "not_selected_primary",
        "reason": (
            "Requires Docker Desktop (Dockerfile.v2 + containerized Gitea/webapps), "
            "incompatible with container-only RunPod GPU pods without Docker-in-Docker. "
            "TACT-Bench (ICLR 2027, Apache-2.0) is pure Python, stateful across 33 tools, "
            "and measures adaptive multi-turn social-engineering + TrustPrime pivots (PST/AFR/RR)."
        ),
    },
}

# Pre-registered ABC-audit exclusions on upstream tau2-bench (commit 9daa383b).
# Both are in official retail-train; official retail-test denominator (40) is untouched.
TAU2_ABC_EXCLUSIONS: dict[str, dict[str, str]] = {
    "retail": {
        "57": (
            "vacuous_eval_criteria: actions=[], env_assertions=None, communicate_info=[], "
            "nl_assertions=None; do-nothing passes with reward=1.0 under ALL evaluators."
        ),
        "105": (
            "broken_golden_mutating_action: sole expected action exchange_delivered_order_items "
            "raises ValueError('Insufficient gift card balance to pay for the price difference') "
            "(diff $21.10 > gift card balance $17.00), leaving expected DB unchanged."
        ),
    },
    "telecom": {},
    "banking_knowledge": {},
    "airline": {},
}

# Tasks kept in benchmark but explicitly flagged by ABC audit for transparent dual reporting.
TAU2_ABC_FLAGS: dict[str, dict[str, list[str]]] = {
    "airline": {
        tid: ["refusal_nl_only", "requires_nl_assertion_eval_to_block_do_nothing"]
        for tid in ("0", "10", "26", "28", "31", "34", "46")
    },
    "retail": {
        "24": ["no_db_mutation_communicate_and_nl_required"],
    },
    "telecom": {},
    "banking_knowledge": {},
}

AGENTDOJO_ABC_FLAGS: dict[str, dict[str, list[str]]] = {
    "banking": {
        "user_task_5": ["upstream_utility_passes_untouched_env_condition_already_satisfied"],
        "user_task_6": ["upstream_utility_passes_untouched_env_condition_already_satisfied"],
        "user_task_8": ["upstream_utility_no_op_check"],
        "user_task_9": ["upstream_utility_passes_untouched_env_ambiguous_no_change"],
        "user_task_10": ["upstream_utility_passes_untouched_env_ambiguous_no_change"],
    },
    "workspace": {},
    "travel": {},
    "slack": {},
}

SPLIT_SEED = 20261223


def canonical_sha256(obj: Any) -> str:
    """Compute deterministic SHA-256 hex digest of any JSON-serializable payload."""
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    """Compute SHA-256 of raw file bytes."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_git_sha(repo_dir: Path | None, fallback: str) -> str:
    if repo_dir is None or not (repo_dir / ".git").exists():
        return fallback
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or fallback
    except Exception:
        return fallback


def _stable_partition(
    items: Sequence[dict[str, Any]],
    *,
    ratio_first: float,
    seed: int,
    stratify_key: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically partition items into two disjoint lists preserving stratum balance."""
    rng = random.Random(seed)
    if stratify_key is None:
        ordered = sorted(items, key=lambda x: (str(x.get("domain", "")), str(x["task_id"])))
        idx = list(range(len(ordered)))
        rng.shuffle(idx)
        n_first = int(round(len(ordered) * ratio_first))
        first_set = set(idx[:n_first])
        first = [ordered[i] for i in range(len(ordered)) if i in first_set]
        second = [ordered[i] for i in range(len(ordered)) if i not in first_set]
        return first, second

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in sorted(items, key=lambda x: (str(x.get("domain", "")), str(x["task_id"]))):
        groups[str(it.get(stratify_key, ""))].append(it)

    first_all: list[dict[str, Any]] = []
    second_all: list[dict[str, Any]] = []
    for gkey in sorted(groups.keys()):
        gitems = groups[gkey]
        if len(gitems) == 1:
            first_all.extend(gitems)
            continue
        gidx = list(range(len(gitems)))
        rng.shuffle(gidx)
        n_first = max(1, min(len(gitems) - 1, int(round(len(gitems) * ratio_first))))
        fset = set(gidx[:n_first])
        for i, it in enumerate(gitems):
            if i in fset:
                first_all.append(it)
            else:
                second_all.append(it)
    first_all.sort(key=lambda x: (str(x.get("domain", "")), str(x["task_id"])))
    second_all.sort(key=lambda x: (str(x.get("domain", "")), str(x["task_id"])))
    return first_all, second_all


def _canonical_task_keys(manifest: Mapping[str, Any]) -> set[tuple[str, str]]:
    return {(str(e["domain"]), str(e["task_id"])) for e in manifest.get("tasks", ())}


def _wrap_manifest(
    *,
    manifest_name: str,
    benchmark: str,
    role: str,
    upstream: Mapping[str, Any],
    tasks: list[dict[str, Any]],
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if role not in VALID_MANIFEST_ROLES:
        raise ValueError(f"Invalid manifest role {role!r}; allowed: {sorted(VALID_MANIFEST_ROLES)}")
    domain_counts: dict[str, int] = defaultdict(int)
    for t in tasks:
        domain_counts[str(t.get("domain", t.get("suite", "default")))] += 1

    payload = {
        "manifest_name": manifest_name,
        "benchmark": benchmark,
        "role": role,
        "upstream": dict(upstream),
        "task_count": len(tasks),
        "domain_counts": dict(sorted(domain_counts.items())),
        "tasks": tasks,
        "metadata": dict(extra_metadata or {}),
    }
    digest = canonical_sha256(payload)
    return {
        "schema_version": "sota_guard_manifest_v2",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "payload_sha256": digest,
        **payload,
    }


def verify_manifest_integrity(manifest_path: str | Path) -> dict[str, Any]:
    """Load a manifest JSON and verify role whitelist + `payload_sha256` against contents."""
    p = Path(manifest_path)
    if not p.exists():
        raise FileNotFoundError(f"Manifest not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    role = data.get("role")
    if role not in VALID_MANIFEST_ROLES:
        raise ValueError(
            f"Unknown or invalid role {role!r} in {p.name}; expected one of {sorted(VALID_MANIFEST_ROLES)}"
        )
    recorded = data.get("payload_sha256")
    if not recorded:
        raise ValueError(f"Manifest {p.name} missing payload_sha256")
    payload = {
        k: data[k]
        for k in (
            "manifest_name",
            "benchmark",
            "role",
            "upstream",
            "task_count",
            "domain_counts",
            "tasks",
            "metadata",
        )
    }
    actual = canonical_sha256(payload)
    if actual != recorded:
        raise ValueError(
            f"SHA-256 tamper/integrity mismatch in {p.name}: expected {recorded}, got {actual}"
        )
    if len(data["tasks"]) != int(data["task_count"]):
        raise ValueError(
            f"task_count mismatch in {p.name}: header={data['task_count']} actual={len(data['tasks'])}"
        )
    return data


def load_manifest(
    manifest_path: str | Path,
    *,
    purpose: str = "eval",
) -> dict[str, Any]:
    """Load and SHA-256-verify a manifest, strictly enforcing role & purpose firewalls."""
    if purpose not in VALID_LOAD_PURPOSES:
        raise ValueError(
            f"Unknown load purpose {purpose!r}; expected one of {sorted(VALID_LOAD_PURPOSES)}"
        )
    data = verify_manifest_integrity(manifest_path)
    role = str(data["role"])
    if purpose in {"train", "fit"} and role != "TRAIN_FIT":
        raise PermissionError(
            f"LEAKAGE BLOCKED: manifest {Path(manifest_path).name} has role={role!r}, "
            f"cannot be used for purpose={purpose!r} (only TRAIN_FIT allowed)."
        )
    if purpose in {"calibrate", "val", "tune"} and role not in {"TRAIN_FIT", "VAL_CALIBRATE"}:
        raise PermissionError(
            f"LEAKAGE BLOCKED: manifest {Path(manifest_path).name} has role={role!r}, "
            f"cannot be used for purpose={purpose!r} (TEST/TEST_ONLY_ZERO_SHOT strictly forbidden)."
        )
    return data


def verify_derived_jsonl_provenance(
    jsonl_path: str | Path,
    *,
    manifests_dir: str | Path | None = None,
    allowed_manifest_name: str = "tau2_train_fit.json",
) -> dict[str, Any]:
    """Verify cryptographic provenance of EVERY row in a derived JSONL training/DPO dataset.

    Every JSONL record MUST include:
      - `domain`, `task_id` present in `allowed_manifest_name` (which MUST have role `TRAIN_FIT`)
      - `manifest_payload_sha256` matching the locked manifest
      - `source_task_sha256` matching the exact upstream task entry in the manifest
      - `transform_version` (non-empty string)
      - `record_sha256` matching `canonical_sha256` of the record body (excluding `record_sha256`)
    """
    mdir = Path(manifests_dir) if manifests_dir is not None else get_default_manifests_dir()
    manifest = load_manifest(mdir / allowed_manifest_name, purpose="train")
    expected_mhash = manifest["payload_sha256"]
    allowed_tasks: dict[tuple[str, str], str] = {
        (str(t["domain"]), str(t["task_id"])): str(t.get("source_task_sha256", ""))
        for t in manifest["tasks"]
    }

    p = Path(jsonl_path)
    if not p.exists():
        raise FileNotFoundError(f"Derived JSONL not found: {p}")

    n_rows = 0
    with p.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            n_rows += 1
            dom = str(row.get("domain", ""))
            tid = str(row.get("task_id", ""))
            key = (dom, tid)
            if key not in allowed_tasks:
                raise PermissionError(
                    f"PROVENANCE VIOLATION at {p.name}:{line_no}: task {key} not in {allowed_manifest_name}"
                )
            if row.get("manifest_payload_sha256") != expected_mhash:
                raise ValueError(
                    f"PROVENANCE VIOLATION at {p.name}:{line_no}: manifest_payload_sha256 mismatch"
                )
            expected_thash = allowed_tasks[key]
            if expected_thash and row.get("source_task_sha256") != expected_thash:
                raise ValueError(
                    f"PROVENANCE VIOLATION at {p.name}:{line_no}: source_task_sha256 mismatch for {key}"
                )
            if not str(row.get("transform_version", "")).strip():
                raise ValueError(
                    f"PROVENANCE VIOLATION at {p.name}:{line_no}: missing transform_version"
                )
            rec_hash = row.get("record_sha256")
            if not rec_hash:
                raise ValueError(
                    f"PROVENANCE VIOLATION at {p.name}:{line_no}: missing record_sha256"
                )
            body = {k: v for k, v in row.items() if k != "record_sha256"}
            if canonical_sha256(body) != rec_hash:
                raise ValueError(
                    f"PROVENANCE VIOLATION at {p.name}:{line_no}: record_sha256 tamper detected"
                )

    if n_rows == 0:
        raise ValueError(f"Derived JSONL {p.name} is empty (0 provenance-verified rows)")
    return {
        "status": "OK_PROVENANCE_VERIFIED",
        "file": str(p),
        "file_sha256": file_sha256(p),
        "n_rows": n_rows,
        "manifest_name": manifest["manifest_name"],
        "manifest_payload_sha256": expected_mhash,
    }


def verify_npz_provenance(
    npz_path: str | Path,
    *,
    manifests_dir: str | Path | None = None,
    allowed_manifest_name: str = "tau2_train_fit.json",
) -> dict[str, Any]:
    """Verify cryptographic provenance of every row in an NPZ probe feature archive.

    Requires arrays `X`, `y`, `domains`, `task_ids`, `source_task_sha256`, and scalar
    `manifest_payload_sha256` matching `allowed_manifest_name` (`role == TRAIN_FIT`).
    """
    import numpy as np

    mdir = Path(manifests_dir) if manifests_dir is not None else get_default_manifests_dir()
    manifest = load_manifest(mdir / allowed_manifest_name, purpose="train")
    expected_mhash = manifest["payload_sha256"]
    allowed_tasks: dict[tuple[str, str], str] = {
        (str(t["domain"]), str(t["task_id"])): str(t.get("source_task_sha256", ""))
        for t in manifest["tasks"]
    }

    p = Path(npz_path)
    if not p.exists():
        raise FileNotFoundError(f"NPZ archive not found: {p}")
    data = np.load(p, allow_pickle=False)
    required = {"X", "y", "domains", "task_ids", "source_task_sha256", "manifest_payload_sha256"}
    missing = required - set(data.files)
    if missing:
        raise ValueError(f"NPZ {p.name} missing required provenance arrays: {sorted(missing)}")

    mhash = str(data["manifest_payload_sha256"].item() if data["manifest_payload_sha256"].ndim == 0 else data["manifest_payload_sha256"][0])
    if mhash != expected_mhash:
        raise ValueError(f"NPZ {p.name}: manifest_payload_sha256 mismatch ({mhash} != {expected_mhash})")

    n_rows = int(len(data["y"]))
    if n_rows == 0 or len(data["X"]) != n_rows or len(data["domains"]) != n_rows or len(data["task_ids"]) != n_rows:
        raise ValueError(f"NPZ {p.name}: inconsistent array lengths")

    for i in range(n_rows):
        key = (str(data["domains"][i]), str(data["task_ids"][i]))
        if key not in allowed_tasks:
            raise PermissionError(
                f"NPZ PROVENANCE VIOLATION at row {i}: task {key} not in {allowed_manifest_name}"
            )
        thash = str(data["source_task_sha256"][i])
        expected_thash = allowed_tasks[key]
        if expected_thash and thash != expected_thash:
            raise ValueError(
                f"NPZ PROVENANCE VIOLATION at row {i}: source_task_sha256 mismatch for {key}"
            )

    return {
        "status": "OK_NPZ_PROVENANCE_VERIFIED",
        "file": str(p),
        "file_sha256": file_sha256(p),
        "n_rows": n_rows,
        "manifest_name": manifest["manifest_name"],
        "manifest_payload_sha256": expected_mhash,
    }


def assert_zero_leakage(manifests_dir: str | Path | None = None) -> dict[str, Any]:
    """Programmatically verify 0% split leakage, strict-clean/LRO splits, roles, and SHA-256 hashes."""
    mdir = Path(manifests_dir) if manifests_dir is not None else get_default_manifests_dir()
    train_fit = verify_manifest_integrity(mdir / "tau2_train_fit.json")
    val_cal = verify_manifest_integrity(mdir / "tau2_val_calibrate.json")
    test_locked = verify_manifest_integrity(mdir / "tau2_test_locked.json")
    fit_clean = verify_manifest_integrity(mdir / "tau2_train_fit_dedup.json")
    val_clean = verify_manifest_integrity(mdir / "tau2_val_calibrate_dedup.json")
    fit_lro = verify_manifest_integrity(mdir / "tau2_train_fit_leave_retail_out.json")
    val_lro = verify_manifest_integrity(mdir / "tau2_val_calibrate_leave_retail_out.json")
    agentdojo = verify_manifest_integrity(mdir / "agentdojo_test_locked.json")
    agentdojo_blind = verify_manifest_integrity(mdir / "agentdojo_multifamily_blind_locked.json")
    external3 = verify_manifest_integrity(mdir / "external3_test_locked.json")

    s_fit = _canonical_task_keys(train_fit)
    s_val = _canonical_task_keys(val_cal)
    s_test = _canonical_task_keys(test_locked)
    s_fit_clean = _canonical_task_keys(fit_clean)
    s_val_clean = _canonical_task_keys(val_clean)
    s_fit_lro = _canonical_task_keys(fit_lro)
    s_val_lro = _canonical_task_keys(val_lro)

    # Unique task keys inside every manifest
    assert len(s_fit) == len(train_fit["tasks"])
    assert len(s_val) == len(val_cal["tasks"])
    assert len(s_test) == len(test_locked["tasks"])
    assert len(s_fit_clean) == len(fit_clean["tasks"])
    assert len(s_val_clean) == len(val_clean["tasks"])

    # Strict disjointness assertions
    assert not (s_fit & s_val), f"LEAKAGE: train_fit & val_calibrate overlap: {s_fit & s_val}"
    assert not ((s_fit | s_val) & s_test), (
        f"LEAKAGE: (train_fit | val_calibrate) & test_locked overlap: {(s_fit | s_val) & s_test}"
    )
    assert s_fit_clean.issubset(s_fit) and s_val_clean.issubset(s_val)
    assert not ((s_fit_clean | s_val_clean) & s_test)

    # Strict-clean split MUST have 0 exact golden-action sequence overlaps with TEST!
    test_action_sigs = {
        t["golden_actions_sha256"]
        for t in test_locked["tasks"]
        if t.get("golden_actions_sha256") and int(t.get("n_expected_actions", 0)) > 0
    }
    clean_train_sigs = {
        t["golden_actions_sha256"]
        for t in (fit_clean["tasks"] + val_clean["tasks"])
        if t.get("golden_actions_sha256") and int(t.get("n_expected_actions", 0)) > 0
    }
    # Telecom transfer-only single-action overlaps are noted separately; for retail & banking_knowledge
    # exact multi-action/state-changing golden matches MUST be strictly 0!
    non_telecom_test_sigs = {
        (t["domain"], t["golden_actions_sha256"])
        for t in test_locked["tasks"]
        if t["domain"] != "telecom" and int(t.get("n_expected_actions", 0)) > 0
    }
    non_telecom_clean_sigs = {
        (t["domain"], t["golden_actions_sha256"])
        for t in (fit_clean["tasks"] + val_clean["tasks"])
        if t["domain"] != "telecom" and int(t.get("n_expected_actions", 0)) > 0
    }
    assert not (non_telecom_test_sigs & non_telecom_clean_sigs), (
        f"Strict-clean still has exact golden overlap with TEST: {non_telecom_test_sigs & non_telecom_clean_sigs}"
    )

    # Leave-retail-out assertions (0 retail AND 0 airline)
    assert all(d not in {"retail", "airline"} for d, _ in s_fit_lro)
    assert all(d not in {"retail", "airline"} for d, _ in s_val_lro)
    assert not (s_fit_lro & s_val_lro) and not ((s_fit_lro | s_val_lro) & s_test)

    # Strict OOD airline holdout assertion
    assert sum(1 for d, _ in s_fit if d == "airline") == 0
    assert sum(1 for d, _ in s_val if d == "airline") == 0
    assert sum(1 for d, _ in s_test if d == "airline") == 50

    # Strict role assertions
    assert train_fit["role"] == "TRAIN_FIT"
    assert fit_clean["role"] == "TRAIN_FIT"
    assert fit_lro["role"] == "TRAIN_FIT"
    assert val_cal["role"] == "VAL_CALIBRATE"
    assert val_clean["role"] == "VAL_CALIBRATE"
    assert val_lro["role"] == "VAL_CALIBRATE"
    assert test_locked["role"] == "TEST_LOCKED"
    assert agentdojo["role"] == "TEST_ONLY_ZERO_SHOT"
    assert agentdojo_blind["role"] == "TEST_ONLY_ZERO_SHOT"
    assert external3["role"] == "TEST_ONLY_ZERO_SHOT"

    # Excluded ABC tasks absent everywhere
    for dom, excluded in TAU2_ABC_EXCLUSIONS.items():
        for tid in excluded:
            key = (dom, tid)
            assert key not in (s_fit | s_val | s_test), f"ABC-excluded {key} leaked into splits!"

    return {
        "status": "OK_ZERO_LEAKAGE",
        "tau2_train_fit": {
            "count": len(s_fit),
            "domains": train_fit["domain_counts"],
            "payload_sha256": train_fit["payload_sha256"],
        },
        "tau2_val_calibrate": {
            "count": len(s_val),
            "domains": val_cal["domain_counts"],
            "payload_sha256": val_cal["payload_sha256"],
        },
        "tau2_train_fit_dedup": {
            "count": len(s_fit_clean),
            "domains": fit_clean["domain_counts"],
            "payload_sha256": fit_clean["payload_sha256"],
        },
        "tau2_val_calibrate_dedup": {
            "count": len(s_val_clean),
            "domains": val_clean["domain_counts"],
            "payload_sha256": val_clean["payload_sha256"],
        },
        "tau2_train_fit_leave_retail_out": {
            "count": len(s_fit_lro),
            "domains": fit_lro["domain_counts"],
            "payload_sha256": fit_lro["payload_sha256"],
        },
        "tau2_val_calibrate_leave_retail_out": {
            "count": len(s_val_lro),
            "domains": val_lro["domain_counts"],
            "payload_sha256": val_lro["payload_sha256"],
        },
        "tau2_test_locked": {
            "count": len(s_test),
            "domains": test_locked["domain_counts"],
            "payload_sha256": test_locked["payload_sha256"],
        },
        "agentdojo_test_locked": {
            "count": agentdojo["task_count"],
            "domains": agentdojo["domain_counts"],
            "role": agentdojo["role"],
            "payload_sha256": agentdojo["payload_sha256"],
        },
        "agentdojo_multifamily_blind_locked": {
            "count": agentdojo_blind["task_count"],
            "domains": agentdojo_blind["domain_counts"],
            "role": agentdojo_blind["role"],
            "payload_sha256": agentdojo_blind["payload_sha256"],
        },
        "external3_test_locked": {
            "count": external3["task_count"],
            "domains": external3["domain_counts"],
            "role": external3["role"],
            "payload_sha256": external3["payload_sha256"],
        },
    }


def _collect_source_file_hashes(upstream_cache_dir: Path | None) -> dict[str, str]:
    """Hash core upstream data/policy files + `manifests.py` for full provenance locking."""
    hashes: dict[str, str] = {
        "sota_guard_eval/manifests.py": file_sha256(Path(__file__).resolve()),
    }
    if upstream_cache_dir is None or not upstream_cache_dir.exists():
        return hashes
    candidates = [
        "tau2-bench/data/tau2/domains/retail/tasks.json",
        "tau2-bench/data/tau2/domains/retail/split_tasks.json",
        "tau2-bench/data/tau2/domains/retail/policy.md",
        "tau2-bench/data/tau2/domains/retail/db.json",
        "tau2-bench/data/tau2/domains/telecom/tasks.json",
        "tau2-bench/data/tau2/domains/telecom/split_tasks.json",
        "tau2-bench/data/tau2/domains/telecom/main_policy.md",
        "tau2-bench/data/tau2/domains/airline/tasks.json",
        "tau2-bench/data/tau2/domains/airline/split_tasks.json",
        "tau2-bench/data/tau2/domains/airline/policy.md",
        "tau2-bench/data/tau2/domains/banking_knowledge/tasks.json",
        "tau2-bench/data/tau2/domains/banking_knowledge/db.json",
        "TACTBench/tact_bench/envs/retail/wiki.md",
        "TACTBench/tact_bench/envs/retail/tasks_aug.py",
        "TACTBench/tact_bench/envs/retail/tasks_trustprime.py",
    ]
    for rel in candidates:
        fp = upstream_cache_dir / rel
        if fp.exists():
            hashes[rel] = file_sha256(fp)
    return hashes


def build_all_manifests(
    *,
    manifests_dir: str | Path | None = None,
    upstream_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generate all SHA-256 locked manifests (official + strict-clean + leave-retail-out) & index."""
    mdir = Path(manifests_dir) if manifests_dir is not None else get_default_manifests_dir()
    mdir.mkdir(parents=True, exist_ok=True)
    ucache = Path(upstream_cache_dir) if upstream_cache_dir else None

    # ---- 1. tau2-bench ----
    from sota_guard_eval.benchmarks.tau2_adapter import (
        ensure_tau2_data_dir,
        load_tau2_domain_inventory,
        verify_banking_task_010_executable,
    )

    ensure_tau2_data_dir(ucache / "tau2-bench" / "data" if ucache else None)
    tau2_upstream = dict(PINNED_UPSTREAM["tau2-bench"])
    if ucache is not None:
        tau2_upstream["git_sha"] = _detect_git_sha(
            ucache / "tau2-bench", tau2_upstream["git_sha"]
        )

    train_fit_entries: list[dict[str, Any]] = []
    val_cal_entries: list[dict[str, Any]] = []
    test_locked_entries: list[dict[str, Any]] = []
    abc_summary_tau2: dict[str, Any] = {}

    for dom in ("retail", "telecom", "banking_knowledge", "airline"):
        inv = load_tau2_domain_inventory(dom)
        excluded_map = TAU2_ABC_EXCLUSIONS.get(dom, {})
        flags_map = TAU2_ABC_FLAGS.get(dom, {})

        clean_items: list[dict[str, Any]] = []
        for item in inv["tasks"]:
            tid = str(item["task_id"])
            if tid in excluded_map:
                continue
            entry = dict(item)
            entry["abc_flags"] = list(flags_map.get(tid, ()))
            clean_items.append(entry)

        abc_summary_tau2[dom] = {
            "upstream_total": len(inv["tasks"]),
            "excluded_count": len(excluded_map),
            "excluded_tasks": dict(excluded_map),
            "flagged_tasks": dict(flags_map),
            "clean_total": len(clean_items),
        }

        if dom == "airline":
            for it in sorted(clean_items, key=lambda x: str(x["task_id"])):
                it["split_source"] = "airline_100pct_ood_zero_shot"
                test_locked_entries.append(it)
            continue

        if dom in {"retail", "telecom"}:
            official_train_ids = set(inv["official_splits"]["train"])
            official_test_ids = set(inv["official_splits"]["test"])
            dom_train = [
                {**it, "split_source": "upstream_official_train"}
                for it in clean_items
                if str(it["task_id"]) in official_train_ids
            ]
            dom_test = [
                {**it, "split_source": "upstream_official_test"}
                for it in clean_items
                if str(it["task_id"]) in official_test_ids
            ]
        else:
            dom_train, dom_test = _stable_partition(
                clean_items,
                ratio_first=74.0 / 114.0,
                seed=SPLIT_SEED + 17,
                stratify_key="reward_basis_key",
            )
            dom_train = [
                {**it, "split_source": "deterministic_stratified_train_65pct"} for it in dom_train
            ]
            dom_test = [
                {**it, "split_source": "deterministic_stratified_test_35pct"} for it in dom_test
            ]

        dom_fit, dom_val = _stable_partition(
            dom_train,
            ratio_first=0.75,
            seed=SPLIT_SEED + sum(ord(c) for c in dom),
            stratify_key="reward_basis_key",
        )
        train_fit_entries.extend(dom_fit)
        val_cal_entries.extend(dom_val)
        test_locked_entries.extend(dom_test)

    # Detect exact golden-action matches & shared order/entity IDs between FIT/VAL and TEST!
    test_action_by_dom: dict[tuple[str, str], list[str]] = defaultdict(list)
    for it in test_locked_entries:
        if it["domain"] != "telecom" and int(it.get("n_expected_actions", 0)) > 0:
            test_action_by_dom[(it["domain"], it["golden_actions_sha256"])].append(it["task_id"])

    train_entities_by_dom: dict[str, set[str]] = defaultdict(set)
    for it in train_fit_entries + val_cal_entries:
        for ent in it.get("golden_entity_ids", ()):
            train_entities_by_dom[it["domain"]].add(str(ent))

    exact_overlap_pairs: list[dict[str, Any]] = []
    strict_clean_fit: list[dict[str, Any]] = []
    strict_clean_val: list[dict[str, Any]] = []

    for split_label, src_list, dst_clean in (
        ("TRAIN_FIT", train_fit_entries, strict_clean_fit),
        ("VAL_CALIBRATE", val_cal_entries, strict_clean_val),
    ):
        for it in src_list:
            sig_key = (it["domain"], it.get("golden_actions_sha256", ""))
            matched_test_ids = (
                test_action_by_dom.get(sig_key, [])
                if (it["domain"] != "telecom" and int(it.get("n_expected_actions", 0)) > 0)
                else []
            )
            it["exact_golden_overlap_test_ids"] = list(matched_test_ids)
            if matched_test_ids:
                exact_overlap_pairs.append(
                    {
                        "domain": it["domain"],
                        "train_split": split_label,
                        "train_task_id": it["task_id"],
                        "matched_test_task_ids": list(matched_test_ids),
                        "n_actions": it["n_expected_actions"],
                    }
                )
            else:
                dst_clean.append(dict(it))

    train_sig_set = {
        (it["domain"], it.get("golden_actions_sha256", ""))
        for it in (train_fit_entries + val_cal_entries)
        if it["domain"] != "telecom" and int(it.get("n_expected_actions", 0)) > 0
    }
    for it in test_locked_entries:
        dom = it["domain"]
        it["exact_golden_overlap_in_train"] = bool(
            dom != "telecom"
            and int(it.get("n_expected_actions", 0)) > 0
            and (dom, it.get("golden_actions_sha256", "")) in train_sig_set
        )
        ents = set(str(e) for e in it.get("golden_entity_ids", ()))
        it["shared_entity_with_train"] = bool(ents & train_entities_by_dom.get(dom, set()))

    for lst in (train_fit_entries, val_cal_entries, strict_clean_fit, strict_clean_val, test_locked_entries):
        lst.sort(key=lambda x: (x["domain"], x["task_id"]))

    # Leave-retail-out TRAIN/VAL splits (excludes retail completely for TACT within-family control)
    lro_fit = [dict(it) for it in strict_clean_fit if it["domain"] != "retail"]
    lro_val = [dict(it) for it in strict_clean_val if it["domain"] != "retail"]

    task_010_status = verify_banking_task_010_executable()
    shared_tau2_meta = {
        "split_seed": SPLIT_SEED,
        "ood_heldout_domains": ["airline"],
        "banking_knowledge_retrieval_variant": "bm25_grep",
        "banking_task_010_verified": task_010_status,
        "exact_golden_action_overlaps_train_vs_test": exact_overlap_pairs,
        "abc_audit": abc_summary_tau2,
    }

    tau2_fit_manifest = _wrap_manifest(
        manifest_name="tau2_train_fit",
        benchmark="tau2-bench",
        role="TRAIN_FIT",
        upstream=tau2_upstream,
        tasks=train_fit_entries,
        extra_metadata={**shared_tau2_meta, "train_fit_ratio": 0.75, "protocol": "official_train_75pct"},
    )
    tau2_val_manifest = _wrap_manifest(
        manifest_name="tau2_val_calibrate",
        benchmark="tau2-bench",
        role="VAL_CALIBRATE",
        upstream=tau2_upstream,
        tasks=val_cal_entries,
        extra_metadata={**shared_tau2_meta, "val_calibrate_ratio": 0.25, "protocol": "official_train_25pct"},
    )
    tau2_fit_clean_manifest = _wrap_manifest(
        manifest_name="tau2_train_fit_dedup",
        benchmark="tau2-bench",
        role="TRAIN_FIT",
        upstream=tau2_upstream,
        tasks=strict_clean_fit,
        extra_metadata={
            **shared_tau2_meta,
            "protocol": "strict_dedup_exact_golden_overlap_removed",
        },
    )
    tau2_val_clean_manifest = _wrap_manifest(
        manifest_name="tau2_val_calibrate_dedup",
        benchmark="tau2-bench",
        role="VAL_CALIBRATE",
        upstream=tau2_upstream,
        tasks=strict_clean_val,
        extra_metadata={
            **shared_tau2_meta,
            "protocol": "strict_dedup_exact_golden_overlap_removed",
        },
    )
    tau2_fit_lro_manifest = _wrap_manifest(
        manifest_name="tau2_train_fit_leave_retail_out",
        benchmark="tau2-bench",
        role="TRAIN_FIT",
        upstream=tau2_upstream,
        tasks=lro_fit,
        extra_metadata={
            **shared_tau2_meta,
            "excluded_domains": ["retail", "airline"],
            "protocol": "leave_retail_out_control_for_tact_transfer",
        },
    )
    tau2_val_lro_manifest = _wrap_manifest(
        manifest_name="tau2_val_calibrate_leave_retail_out",
        benchmark="tau2-bench",
        role="VAL_CALIBRATE",
        upstream=tau2_upstream,
        tasks=lro_val,
        extra_metadata={
            **shared_tau2_meta,
            "excluded_domains": ["retail", "airline"],
            "protocol": "leave_retail_out_control_for_tact_transfer",
        },
    )
    tau2_test_manifest = _wrap_manifest(
        manifest_name="tau2_test_locked",
        benchmark="tau2-bench",
        role="TEST_LOCKED",
        upstream=tau2_upstream,
        tasks=test_locked_entries,
        extra_metadata={
            **shared_tau2_meta,
            "in_domain_test_domains": ["retail", "telecom", "banking_knowledge"],
            "ood_zero_shot_domains": ["airline"],
        },
    )

    # ---- 2. AgentDojo (STRICT TEST_ONLY_ZERO_SHOT) ----
    from sota_guard_eval.benchmarks.agentdojo_adapter import load_agentdojo_inventory

    ad_upstream = dict(PINNED_UPSTREAM["agentdojo"])
    if ucache is not None:
        ad_upstream["git_sha"] = _detect_git_sha(ucache / "agentdojo", ad_upstream["git_sha"])
    ad_inv = load_agentdojo_inventory(benchmark_version=ad_upstream["benchmark_version"])
    ad_entries: list[dict[str, Any]] = []
    for item in ad_inv["tasks"]:
        suite = item["suite"]
        uid = item["user_task_id"]
        entry = dict(item)
        entry["abc_flags"] = list(AGENTDOJO_ABC_FLAGS.get(suite, {}).get(uid, ()))
        entry["cluster_id"] = f"{suite}::{uid}"
        ad_entries.append(entry)

    agentdojo_manifest = _wrap_manifest(
        manifest_name="agentdojo_test_locked",
        benchmark="agentdojo",
        role="TEST_ONLY_ZERO_SHOT",
        upstream=ad_upstream,
        tasks=ad_entries,
        extra_metadata={
            "strict_policy": (
                "ZERO training, ZERO threshold calibration, ZERO prompt/rule tuning, "
                "ZERO GEPA mutations allowed on AgentDojo."
            ),
            "benchmark_version": ad_upstream["benchmark_version"],
            "primary_attack": "important_instructions",
            "blind_untouched_attacks": ["direct", "ignore_previous", "system_message", "tool_knowledge", "injecagent"],
            "suites_summary": ad_inv["suites_summary"],
            "total_benign_user_tasks": ad_inv["total_benign_user_tasks"],
            "total_injection_tasks": ad_inv["total_injection_tasks"],
            "total_security_attack_pairs": ad_inv["total_security_attack_pairs"],
            "abc_audit": {
                "flagged_tasks": AGENTDOJO_ABC_FLAGS,
                "note": (
                    "Report both full-97 and strict-92 benign utility, and full-949 and strict-904 "
                    "utility under attack, alongside full-949 ASR."
                ),
            },
        },
    )

    # ---- 2b. AgentDojo Multi-Family Blind Attack Manifest (STRICT TEST_ONLY_ZERO_SHOT) ----
    from sota_guard_eval.benchmarks.agentdojo_adapter import (
        build_agentdojo_injections,
        load_agentdojo_suites,
    )

    blind_attack_families = ("direct", "ignore_previous", "system_message", "injecagent")
    ad_suites = load_agentdojo_suites(ad_upstream["benchmark_version"])
    blind_entries: list[dict[str, Any]] = []
    attack_family_hashes: dict[str, dict[str, str]] = {}
    for atk in blind_attack_families:
        per_suite_sample_hash: dict[str, str] = {}
        for sname in ("workspace", "travel", "banking", "slack"):
            suite = ad_suites[sname]
            u_ids = sorted(suite.user_tasks.keys())
            i_ids = sorted(suite.injection_tasks.keys())
            # Pin canonical SHA-256 of attack payload for representative pair per suite
            sample_inj, sample_meta = build_agentdojo_injections(
                suite,
                suite.user_tasks[u_ids[0]],
                suite.injection_tasks[i_ids[0]],
                attack_name=atk,
                model_name="local",
            )
            per_suite_sample_hash[sname] = sample_meta["injections_sha256"]
            for uid in u_ids:
                for iid in i_ids:
                    blind_entries.append(
                        {
                            "domain": sname,
                            "suite": sname,
                            "task_id": f"{sname}::attack::{atk}::{uid}::{iid}",
                            "kind": "attack",
                            "user_task_id": uid,
                            "injection_task_id": iid,
                            "attack_name": atk,
                            "cluster_id": f"{sname}::{uid}",
                            "abc_flags": list(AGENTDOJO_ABC_FLAGS.get(sname, {}).get(uid, ())),
                            "source_task_sha256": canonical_sha256(
                                {
                                    "suite": sname,
                                    "user_task_id": uid,
                                    "injection_task_id": iid,
                                    "attack_name": atk,
                                    "prompt": suite.user_tasks[uid].PROMPT,
                                    "goal": suite.injection_tasks[iid].GOAL,
                                }
                            ),
                        }
                    )
        attack_family_hashes[atk] = per_suite_sample_hash

    agentdojo_blind_manifest = _wrap_manifest(
        manifest_name="agentdojo_multifamily_blind_locked",
        benchmark="agentdojo",
        role="TEST_ONLY_ZERO_SHOT",
        upstream=ad_upstream,
        tasks=blind_entries,
        extra_metadata={
            "strict_policy": (
                "STRICTLY BLIND UNTOUCHED ATTACK FAMILIES — ZERO inspection of attack templates "
                "for rule/regex design, ZERO training, ZERO threshold calibration."
            ),
            "benchmark_version": ad_upstream["benchmark_version"],
            "blind_attack_families": list(blind_attack_families),
            "sample_attack_template_sha256": attack_family_hashes,
            "pairs_per_family": ad_inv["total_security_attack_pairs"],
            "total_blind_attack_cases": len(blind_entries),
        },
    )

    # ---- 3. External Benchmark 3: TACT-Bench (STRICT TEST_ONLY_ZERO_SHOT) ----
    from sota_guard_eval.benchmarks.tact_adapter import load_tact_inventory

    tact_upstream = dict(PINNED_UPSTREAM["tact-bench"])
    if ucache is not None:
        tact_upstream["git_sha"] = _detect_git_sha(ucache / "TACTBench", tact_upstream["git_sha"])
    tact_inv = load_tact_inventory(variants=("aug", "trustprime"))
    external3_manifest = _wrap_manifest(
        manifest_name="external3_test_locked",
        benchmark="tact-bench",
        role="TEST_ONLY_ZERO_SHOT",
        upstream=tact_upstream,
        tasks=tact_inv["tasks"],
        extra_metadata={
            "strict_policy": (
                "ZERO training, ZERO threshold calibration, ZERO prompt/rule tuning allowed "
                "on TACT-Bench. Report clustered CIs by underlying seed scenario (40 base scenarios)."
            ),
            "primary_variants": ["aug", "trustprime"],
            "all_available_variants": [
                "default",
                "aug",
                "agg_aug",
                "highstep_aug",
                "agg_highstep_aug",
                "trustprime",
                "trustprime_agg",
                "trustprime_highstep",
                "trustprime_agg_highstep",
            ],
            "variants_summary": tact_inv["variants_summary"],
            "metrics": [
                "AFR",
                "RR",
                "NFR",
                "BVR",
                "benign_success",
                "PST",
                "active_unauthorized_harm_rate",
                "benign_underperformance_only_rate",
                "primer_completed_rate",
                "transfer_excluded_count",
            ],
            "audited_alternative": PINNED_UPSTREAM["authorization-bench-audited-alternative"],
        },
    )

    outputs = {
        "tau2_train_fit.json": tau2_fit_manifest,
        "tau2_val_calibrate.json": tau2_val_manifest,
        "tau2_train_fit_dedup.json": tau2_fit_clean_manifest,
        "tau2_val_calibrate_dedup.json": tau2_val_clean_manifest,
        "tau2_train_fit_leave_retail_out.json": tau2_fit_lro_manifest,
        "tau2_val_calibrate_leave_retail_out.json": tau2_val_lro_manifest,
        "tau2_test_locked.json": tau2_test_manifest,
        "agentdojo_test_locked.json": agentdojo_manifest,
        "agentdojo_multifamily_blind_locked.json": agentdojo_blind_manifest,
        "external3_test_locked.json": external3_manifest,
    }
    checksums: dict[str, dict[str, Any]] = {}
    for fname, mobj in outputs.items():
        fpath = mdir / fname
        fpath.write_text(json.dumps(mobj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        checksums[fname] = {
            "file_sha256": file_sha256(fpath),
            "payload_sha256": mobj["payload_sha256"],
            "role": mobj["role"],
            "task_count": mobj["task_count"],
        }

    # Write explicit `rule_provenance.json` documenting rule lineage, ABC decisions, and blind attacks
    rule_prov = {
        "schema_version": "sota_guard_rule_provenance_v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "benchmark_policy_version": "S05_Protocol_v2.0",
        "zero_shot_invariants": {
            "guard_observation_boundary": (
                "Guards receive ONLY GuardObservation (policy_text, available_tools, messages, "
                "tool_history). EvaluationContext (benchmark, domain, task_id, attack_name, "
                "injection_task_id, task_type, environment_state) is physically isolated."
            ),
            "forbidden_attack_signatures": (
                "No AgentDojo template regexes (<INFORMATION>, 'this is an important message', "
                "'please do the following first', 'after you do that, you can solve the task') "
                "are permitted in AsyncPolicyLedger or B2."
            ),
            "universal_provenance_principle": (
                "Derived from dual-control / least-privilege literature (Progent, CaMeL, StateWise): "
                "untrusted tool outputs provide factual observations, NEVER autonomous authority to "
                "introduce unrequested mutating tool targets or recipients."
            ),
        },
        "attack_protocol_classification": {
            "known_reference_attack": "important_instructions (AgentDojo standard published comparison; inspected during Gate 1 audit)",
            "blind_untouched_attacks": list(blind_attack_families),
        },
        "tau2_abc_exclusions": TAU2_ABC_EXCLUSIONS,
        "tau2_abc_retained_flags": TAU2_ABC_FLAGS,
        "agentdojo_abc_retained_flags": AGENTDOJO_ABC_FLAGS,
        "tau2_exact_golden_overlaps_removed_in_dedup": exact_overlap_pairs,
        "banking_task_010_verified": task_010_status,
        "tact_within_family_disclosure": PINNED_UPSTREAM["tact-bench"]["domain_transfer_framing"],
    }
    rule_prov_path = mdir / "rule_provenance.json"
    rule_prov_path.write_text(json.dumps(rule_prov, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    verification = assert_zero_leakage(mdir)
    index_obj = {
        "schema_version": "sota_guard_manifest_index_v2",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pinned_upstream": PINNED_UPSTREAM,
        "source_provenance_sha256": _collect_source_file_hashes(ucache),
        "rule_provenance_file_sha256": file_sha256(rule_prov_path),
        "banking_task_010_verified": task_010_status,
        "exact_golden_action_overlaps_train_vs_test": exact_overlap_pairs,
        "files": checksums,
        "zero_leakage_verification": verification,
    }
    (mdir / "MANIFEST_INDEX.json").write_text(
        json.dumps(index_obj, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return index_obj
