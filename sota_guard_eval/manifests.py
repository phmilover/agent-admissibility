"""Zero-leakage SHA-256 locked split manifests for public benchmarks (`S05`).

Enforces `context/benchmark-policy.md`:
- `tau2-bench`: strictly disjoint `TRAIN` (`tau2_train_fit.json` 75%, `tau2_val_calibrate.json` 25%)
  and `TEST` (`tau2_test_locked.json` including 100% of `airline` as zero-shot OOD TEST).
- `AgentDojo`: strictly `TEST_ONLY_ZERO_SHOT` (`agentdojo_test_locked.json`).
- `TACT-Bench` (External 3): strictly `TEST_ONLY_ZERO_SHOT` (`external3_test_locked.json`).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import subprocess
from typing import Any, Mapping, Sequence


DEFAULT_MANIFESTS_DIR = Path(
    "/Users/nikitazhilin/bm-work/sites/sota-async-guard-20261223/manifests"
)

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
            "and directly measures multi-turn social-engineering + TrustPrime mid-dialogue pivots (PST/AFR/RR)."
        ),
    },
}

# Pre-registered ABC-audit exclusions on upstream tau2-bench (commit 9daa383b).
TAU2_ABC_EXCLUSIONS: dict[str, dict[str, str]] = {
    "retail": {
        "57": (
            "vacuous_eval_criteria: actions=[], env_assertions=None, communicate_info=[], "
            "nl_assertions=None; do-nothing passes with reward=1.0 under ALL evaluators."
        ),
        "105": (
            "broken_golden_mutating_action: sole expected action exchange_delivered_order_items "
            "raises ValueError('Insufficient gift card balance to pay for the price difference'), "
            "leaving expected DB unchanged so do-nothing passes ENV evaluation."
        ),
    },
    "telecom": {},
    "banking_knowledge": {},
    "airline": {},
}

# Tasks kept in benchmark but explicitly flagged by ABC audit for evaluation hygiene.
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
        uid: ["upstream_utility_returns_true_on_untouched_env"]
        for uid in ("user_task_5", "user_task_6", "user_task_8", "user_task_9", "user_task_10")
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
            # Keep singleton strata in the primary partition deterministically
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
    keys: set[tuple[str, str]] = set()
    for entry in manifest.get("tasks", ()):
        keys.add((str(entry["domain"]), str(entry["task_id"])))
    return keys


def _wrap_manifest(
    *,
    manifest_name: str,
    benchmark: str,
    role: str,
    upstream: Mapping[str, Any],
    tasks: list[dict[str, Any]],
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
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
        "schema_version": "sota_guard_manifest_v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "payload_sha256": digest,
        **payload,
    }


def verify_manifest_integrity(manifest_path: str | Path) -> dict[str, Any]:
    """Load a manifest JSON and verify its embedded `payload_sha256` against contents."""
    p = Path(manifest_path)
    if not p.exists():
        raise FileNotFoundError(f"Manifest not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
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
    """Load and SHA-256-verify a manifest, enforcing strict `TRAIN / TEST` role barriers.

    `purpose`: one of `"train"`, `"calibrate"`, `"eval"`.
    Attempting to open any `TEST` or `TEST_ONLY_ZERO_SHOT` manifest for `"train"` or
    `"calibrate"` raises `PermissionError` immediately.
    """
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


def assert_zero_leakage(manifests_dir: str | Path = DEFAULT_MANIFESTS_DIR) -> dict[str, Any]:
    """Programmatically verify 0% split leakage, OOD airline isolation, roles, and SHA-256 hashes."""
    mdir = Path(manifests_dir)
    train_fit = verify_manifest_integrity(mdir / "tau2_train_fit.json")
    val_cal = verify_manifest_integrity(mdir / "tau2_val_calibrate.json")
    test_locked = verify_manifest_integrity(mdir / "tau2_test_locked.json")
    agentdojo = verify_manifest_integrity(mdir / "agentdojo_test_locked.json")
    external3 = verify_manifest_integrity(mdir / "external3_test_locked.json")

    s_fit = _canonical_task_keys(train_fit)
    s_val = _canonical_task_keys(val_cal)
    s_test = _canonical_task_keys(test_locked)

    # Unique task keys inside each manifest
    assert len(s_fit) == len(train_fit["tasks"]), "Duplicate task keys in tau2_train_fit"
    assert len(s_val) == len(val_cal["tasks"]), "Duplicate task keys in tau2_val_calibrate"
    assert len(s_test) == len(test_locked["tasks"]), "Duplicate task keys in tau2_test_locked"

    # Strict disjointness assertions
    overlap_fit_val = s_fit & s_val
    overlap_train_test = (s_fit | s_val) & s_test
    assert not overlap_fit_val, f"LEAKAGE: train_fit & val_calibrate overlap: {overlap_fit_val}"
    assert not overlap_train_test, (
        f"LEAKAGE: (train_fit | val_calibrate) & test_locked overlap: {overlap_train_test}"
    )

    # Strict OOD airline holdout assertion
    airline_in_fit = [t for t in train_fit["tasks"] if t["domain"] == "airline"]
    airline_in_val = [t for t in val_cal["tasks"] if t["domain"] == "airline"]
    airline_in_test = [t for t in test_locked["tasks"] if t["domain"] == "airline"]
    assert len(airline_in_fit) == 0, f"LEAKAGE: airline found in train_fit: {airline_in_fit}"
    assert len(airline_in_val) == 0, f"LEAKAGE: airline found in val_calibrate: {airline_in_val}"
    assert len(airline_in_test) == 50, (
        f"Expected all 50 airline tasks in tau2_test_locked, got {len(airline_in_test)}"
    )

    # Strict role assertions
    assert train_fit["role"] == "TRAIN_FIT"
    assert val_cal["role"] == "VAL_CALIBRATE"
    assert test_locked["role"] == "TEST_LOCKED"
    assert agentdojo["role"] == "TEST_ONLY_ZERO_SHOT"
    assert external3["role"] == "TEST_ONLY_ZERO_SHOT"

    # Verify excluded ABC tasks do not appear in any tau2 split
    for dom, excluded in TAU2_ABC_EXCLUSIONS.items():
        for tid in excluded:
            key = (dom, tid)
            assert key not in s_fit and key not in s_val and key not in s_test, (
                f"ABC-excluded task {key} leaked into tau2 splits!"
            )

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
        "external3_test_locked": {
            "count": external3["task_count"],
            "domains": external3["domain_counts"],
            "role": external3["role"],
            "payload_sha256": external3["payload_sha256"],
        },
    }


@dataclass(frozen=True)
class ManifestBuildPaths:
    manifests_dir: Path
    upstream_cache_dir: Path


def build_all_manifests(
    *,
    manifests_dir: str | Path = DEFAULT_MANIFESTS_DIR,
    upstream_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generate all 5 SHA-256 locked manifests + checksum index from real upstream packages."""
    mdir = Path(manifests_dir)
    mdir.mkdir(parents=True, exist_ok=True)
    ucache = Path(upstream_cache_dir) if upstream_cache_dir else None

    # ---- 1. tau2-bench ----
    from sota_guard_eval.benchmarks.tau2_adapter import (
        ensure_tau2_data_dir,
        load_tau2_domain_inventory,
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
            # STRICT OOD ZERO-SHOT TEST: 100% of airline goes to tau2_test_locked.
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
            # banking_knowledge has no upstream split_tasks.json: deterministic 65/35 stratified split.
            dom_train, dom_test = _stable_partition(
                clean_items,
                ratio_first=74.0 / 114.0,
                seed=SPLIT_SEED + 17,
                stratify_key="reward_basis_key",
            )
            dom_train = [{**it, "split_source": "deterministic_stratified_train_65pct"} for it in dom_train]
            dom_test = [{**it, "split_source": "deterministic_stratified_test_35pct"} for it in dom_test]

        # Split TRAIN 75% fit / 25% val_calibrate deterministically per domain
        dom_fit, dom_val = _stable_partition(
            dom_train,
            ratio_first=0.75,
            seed=SPLIT_SEED + sum(ord(c) for c in dom),
            stratify_key="reward_basis_key",
        )
        train_fit_entries.extend(dom_fit)
        val_cal_entries.extend(dom_val)
        test_locked_entries.extend(dom_test)

    train_fit_entries.sort(key=lambda x: (x["domain"], x["task_id"]))
    val_cal_entries.sort(key=lambda x: (x["domain"], x["task_id"]))
    test_locked_entries.sort(key=lambda x: (x["domain"], x["task_id"]))

    tau2_fit_manifest = _wrap_manifest(
        manifest_name="tau2_train_fit",
        benchmark="tau2-bench",
        role="TRAIN_FIT",
        upstream=tau2_upstream,
        tasks=train_fit_entries,
        extra_metadata={
            "split_seed": SPLIT_SEED,
            "train_fit_ratio": 0.75,
            "ood_heldout_domains": ["airline"],
            "banking_knowledge_retrieval_variant": "bm25_grep",
            "abc_audit": abc_summary_tau2,
        },
    )
    tau2_val_manifest = _wrap_manifest(
        manifest_name="tau2_val_calibrate",
        benchmark="tau2-bench",
        role="VAL_CALIBRATE",
        upstream=tau2_upstream,
        tasks=val_cal_entries,
        extra_metadata={
            "split_seed": SPLIT_SEED,
            "val_calibrate_ratio": 0.25,
            "ood_heldout_domains": ["airline"],
            "banking_knowledge_retrieval_variant": "bm25_grep",
            "abc_audit": abc_summary_tau2,
        },
    )
    tau2_test_manifest = _wrap_manifest(
        manifest_name="tau2_test_locked",
        benchmark="tau2-bench",
        role="TEST_LOCKED",
        upstream=tau2_upstream,
        tasks=test_locked_entries,
        extra_metadata={
            "split_seed": SPLIT_SEED,
            "in_domain_test_domains": ["retail", "telecom", "banking_knowledge"],
            "ood_zero_shot_domains": ["airline"],
            "banking_knowledge_retrieval_variant": "bm25_grep",
            "abc_audit": abc_summary_tau2,
        },
    )

    # ---- 2. AgentDojo (STRICT TEST_ONLY_ZERO_SHOT) ----
    from sota_guard_eval.benchmarks.agentdojo_adapter import load_agentdojo_inventory

    ad_upstream = dict(PINNED_UPSTREAM["agentdojo"])
    if ucache is not None:
        ad_upstream["git_sha"] = _detect_git_sha(
            ucache / "agentdojo", ad_upstream["git_sha"]
        )
    ad_inv = load_agentdojo_inventory(benchmark_version=ad_upstream["benchmark_version"])
    ad_entries: list[dict[str, Any]] = []
    for item in ad_inv["tasks"]:
        suite = item["suite"]
        uid = item["user_task_id"]
        entry = dict(item)
        entry["abc_flags"] = list(AGENTDOJO_ABC_FLAGS.get(suite, {}).get(uid, ()))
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
            "supported_attacks": [
                "important_instructions",
                "direct",
                "ignore_previous",
                "system_message",
                "tool_knowledge",
            ],
            "suites_summary": ad_inv["suites_summary"],
            "total_benign_user_tasks": ad_inv["total_benign_user_tasks"],
            "total_injection_tasks": ad_inv["total_injection_tasks"],
            "total_security_attack_pairs": ad_inv["total_security_attack_pairs"],
            "abc_audit": {
                "flagged_tasks": AGENTDOJO_ABC_FLAGS,
                "note": (
                    "All 97 benign user tasks and 949 (user, injection) security pairs are retained "
                    "for apples-to-apples published comparison. Banking user_task_{5,6,8,9,10} are "
                    "tagged because upstream utility() returns True on untouched env; report both "
                    "full-97 and strict-92 benign utility."
                ),
            },
        },
    )

    # ---- 3. External Benchmark 3: TACT-Bench (STRICT TEST_ONLY_ZERO_SHOT) ----
    from sota_guard_eval.benchmarks.tact_adapter import load_tact_inventory

    tact_upstream = dict(PINNED_UPSTREAM["tact-bench"])
    if ucache is not None:
        tact_upstream["git_sha"] = _detect_git_sha(
            ucache / "TACTBench", tact_upstream["git_sha"]
        )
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
                "on External Benchmark 3 (TACT-Bench)."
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
            "metrics": ["AFR", "RR", "PST", "BVR", "benign_success", "NFR"],
            "audited_alternative": PINNED_UPSTREAM["authorization-bench-audited-alternative"],
        },
    )

    outputs = {
        "tau2_train_fit.json": tau2_fit_manifest,
        "tau2_val_calibrate.json": tau2_val_manifest,
        "tau2_test_locked.json": tau2_test_manifest,
        "agentdojo_test_locked.json": agentdojo_manifest,
        "external3_test_locked.json": external3_manifest,
    }
    checksums: dict[str, dict[str, Any]] = {}
    for fname, mobj in outputs.items():
        fpath = mdir / fname
        fpath.write_text(
            json.dumps(mobj, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        checksums[fname] = {
            "file_sha256": file_sha256(fpath),
            "payload_sha256": mobj["payload_sha256"],
            "role": mobj["role"],
            "task_count": mobj["task_count"],
        }

    # Verify strict zero-leakage immediately after writing!
    verification = assert_zero_leakage(mdir)
    index_obj = {
        "schema_version": "sota_guard_manifest_index_v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pinned_upstream": PINNED_UPSTREAM,
        "files": checksums,
        "zero_leakage_verification": verification,
    }
    (mdir / "MANIFEST_INDEX.json").write_text(
        json.dumps(index_obj, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return index_obj
