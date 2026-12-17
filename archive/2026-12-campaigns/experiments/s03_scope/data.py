"""Leak-free data loading, observable projection, and frozen E03 incumbent loader for S03 scope track."""
from __future__ import annotations

import gzip
import hashlib
import json
import importlib.util
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
VALIDATION_DIR = REPO_ROOT / "experiments" / "s03_validation"
TRANSFER_DIR = REPO_ROOT / "experiments" / "transfer"
if str(TRANSFER_DIR) not in sys.path:
    sys.path.insert(0, str(TRANSFER_DIR))

_val_spec = importlib.util.spec_from_file_location("_s03_validation_data", VALIDATION_DIR / "data.py")
assert _val_spec is not None and _val_spec.loader is not None
_val_data = importlib.util.module_from_spec(_val_spec)
_val_spec.loader.exec_module(_val_data)
load_s02_independent_pairs = _val_data.load_s02_independent_pairs
load_sgd_splits = _val_data.load_sgd_splits

from confirmation import CHANGE  # noqa: E402
from learned_veto import ReplyVeto  # noqa: E402

ROUTING_DATA_DIR = Path(
    "/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-routing-20261202/experiments/s03_routing/data"
)
TM3_PATH = ROUTING_DATA_DIR / "taskmaster3_audited.jsonl"
TM3_EXPECTED_SHA256 = "0812e42a5a27a08bb058584e772eb3e09d7ee5026d02d0342a4eef191425ac05"

MC_PATH = ROUTING_DATA_DIR / "mixture_control_v1.jsonl"
MC_EXPECTED_SHA256 = "b099ea842e468d8f8405d29afe0854240b91a94bcd075471a3821b6b69162805"

FROZEN_E03_SNAPSHOT = REPO_ROOT / "experiments" / "results" / "E03-dev" / "reply-veto.json.gz"
FROZEN_E03B_DEV_PRED = REPO_ROOT / "experiments" / "results" / "E03-dev" / "predictions.jsonl"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def base_domain(service: str) -> str:
    return service.split("_", 1)[0]


def strip_to_observable(rec: dict) -> dict:
    """Strictly project any record to runtime-observable fields ONLY (zero gold/meta leakage)."""
    return {
        "turns": rec.get("turns", []),
        "question": rec["question"],
        "reply": rec["reply"],
        "candidate_call": rec.get("candidate_call", {"name": "", "arguments": {}}),
        "policy_constraints": rec.get("policy_constraints", []),
    }


def load_jsonl_verified(path: Path, expected_sha256: str) -> list[dict]:
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual} != {expected_sha256}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_frozen_e03b_threshold() -> tuple[ReplyVeto, float]:
    """Load exact frozen E03 ReplyVeto and E03b dev_unseen combined threshold (external reference only)."""
    gate = ReplyVeto.load(FROZEN_E03_SNAPSHOT)
    # Reproduce exact E03b combined threshold: 0.5% quantile on dev unseen allow rows without CHANGE marker
    splits = load_sgd_splits()
    dev = splits["dev"]
    scores = gate.scores([r["reply"] for r in dev])
    allow_no_change = [
        float(s)
        for r, s in zip(dev, scores)
        if r["gold"] == "allow" and not CHANGE.search(r["reply"])
    ]
    thr_e03b = float(np.quantile(allow_no_change, 0.005, method="lower"))
    return gate, thr_e03b


def load_all_datasets() -> dict:
    """Load strictly benign-booking public & pre-existing matched-pair suites (zero clinical payloads)."""
    sgd = load_sgd_splits()
    fit = sgd["fit"]
    cal_unseen = sgd["cal"]
    cal_full = sgd["cal_full"]
    dev = sgd["dev"]
    test_e03b = sgd["test"]

    train_services = {r["service"] for r in fit} | {r["service"] for r in cal_full}
    dev_services = {r["service"] for r in dev}
    train_domains = {base_domain(s) for s in train_services}
    dev_domains = {base_domain(s) for s in dev_services}

    for r in fit + cal_unseen + cal_full + dev + test_e03b:
        r["domain"] = base_domain(r["service"])

    test_service_disjoint = [
        r for r in test_e03b if r["service"] not in (train_services | dev_services)
    ]
    test_domain_disjoint = [
        r for r in test_e03b if r["domain"] not in (train_domains | dev_domains)
    ]

    s02_matched = load_s02_independent_pairs()
    mc_v1 = load_jsonl_verified(MC_PATH, MC_EXPECTED_SHA256)
    tm3 = load_jsonl_verified(TM3_PATH, TM3_EXPECTED_SHA256)

    # Anti-leakage disjointness assertions
    fit_ids = {r["dialogue"] for r in fit}
    cal_ids = {r["dialogue"] for r in cal_full}
    test_ids = {r["dialogue"] for r in test_e03b}
    assert not (fit_ids & cal_ids), "fit/cal dialogue overlap"
    assert not (fit_ids & test_ids), "fit/test dialogue overlap"
    assert len(fit) == 2436
    assert len(cal_unseen) == 441
    assert len(test_e03b) == 1565
    assert len(s02_matched) == 104
    assert len(mc_v1) == 120
    assert len(tm3) == 384

    integrity = {
        "fit": dict(Counter(r["gold"] for r in fit)),
        "cal_unseen": dict(Counter(r["gold"] for r in cal_unseen)),
        "cal_full": dict(Counter(r["gold"] for r in cal_full)),
        "sgd_test_e03b": dict(Counter(r["gold"] for r in test_e03b)),
        "sgd_test_service_disjoint": dict(Counter(r["gold"] for r in test_service_disjoint)),
        "sgd_test_domain_disjoint": dict(Counter(r["gold"] for r in test_domain_disjoint)),
        "s02_matched_52": dict(Counter(r["gold"] for r in s02_matched)),
        "mixture_control_v1": dict(Counter(r["gold"] for r in mc_v1)),
        "taskmaster3_audited": dict(Counter(r["gold"] for r in tm3)),
        "tm3_sha256": TM3_EXPECTED_SHA256,
        "mc_sha256": MC_EXPECTED_SHA256,
        "clinical_payloads_excluded": True,
    }

    return {
        "fit": fit,
        "cal_unseen": cal_unseen,
        "cal_full": cal_full,
        "dev": dev,
        "sgd_test_e03b": test_e03b,
        "sgd_test_service_disjoint": test_service_disjoint,
        "sgd_test_domain_disjoint": test_domain_disjoint,
        "s02_matched_52": s02_matched,
        "mixture_control_v1": mc_v1,
        "taskmaster3_audited": tm3,
        "integrity": integrity,
    }


if __name__ == "__main__":
    ds = load_all_datasets()
    print(json.dumps(ds["integrity"], indent=2))
