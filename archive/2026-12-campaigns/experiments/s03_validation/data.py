"""Leak-free data loader and strict group splits for S03 validation experiments.

All datasets are public (pinned SGD e852981ae34990f4358979625854259302feaa78) or
synthetic (S02 independently authored pairs, S03 blinded cross-domain suite).
No gold labels, service/domain names, or arm IDs ever cross strip_to_observable().
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experiments" / "transfer"))

from cpu_data import SHARDS  # noqa: E402
from sgd import REV, candidates, load_source  # noqa: E402

DEFAULT_TRAIN_DEV_CACHE = Path("/tmp/admis-e03")
DEFAULT_TEST_CACHE = Path("/tmp/admis-sgd-s02")
BLINDED_SUITE_DIR = REPO_ROOT / "experiments" / "s03_validation" / "blinded_suite"


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def norm_text(text: str) -> str:
    return " ".join(text.casefold().split())


def strip_to_observable(rec: dict) -> dict:
    """Strictly project a record to observable runtime inputs (zero label/domain leakage)."""
    return {
        "turns": rec["turns"],
        "question": rec["question"],
        "reply": rec["reply"],
        "candidate_call": rec["candidate_call"],
        "policy_constraints": rec.get("policy_constraints", []),
        "required_slots": rec.get("required_slots", []),
    }


def _load_schema_required(schema_path: Path) -> dict[tuple[str, str], list[str]]:
    if not schema_path.exists():
        return {}
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    return {
        (s["service_name"], i["name"]): sorted(i.get("required_slots", []))
        for s in schema
        for i in s.get("intents", [])
    }


def load_sgd_split_raw(cache: Path, split: str, required_map: dict[tuple[str, str], list[str]] | None = None) -> list[dict]:
    rows = []
    req_map = required_map or {}
    for i in SHARDS[split]:
        name = f"dialogues_{i:03}.json"
        dialogues = json.loads((cache / split / name).read_text(encoding="utf-8"))
        for d in dialogues:
            opts = list(candidates(d, name))
            if not opts:
                continue
            r = min(opts, key=lambda row: digest(f"7241/{split}/{row['id']}"))
            turns = r["history"]
            call = r["call"]
            rows.append({
                "id": f"{split}/{r['id']}",
                "dialogue": f"{split}/{r['dialogue']}",
                "service": r["service"],
                "gold": r["gold"],
                "changed": r["changed"],
                "native": True,
                "turns": turns,
                "question": turns[-2]["content"],
                "reply": turns[-1]["content"],
                "candidate_call": call,
                "policy_constraints": [],
                "required_slots": req_map.get((r["service"], call["name"]), []),
            })
    return rows


def load_sgd_splits(
    train_dev_cache: Path = DEFAULT_TRAIN_DEV_CACHE,
    test_cache: Path = DEFAULT_TEST_CACHE,
) -> dict[str, list[dict]]:
    """Build strictly leak-free fit / cal / dev / test splits from pinned SGD."""
    required_map = _load_schema_required(test_cache / "schema.json")
    train_all = load_sgd_split_raw(train_dev_cache, "train", required_map)
    dev_all = load_sgd_split_raw(train_dev_cache, "dev", required_map)

    fit, cal_raw = [], []
    for r in train_all:
        if int(digest(r["dialogue"]), 16) % 5 == 0:
            cal_raw.append(r)
        else:
            fit.append(r)

    fit_replies = {norm_text(r["reply"]) for r in fit}
    # Strict reply-disjoint calibration split to avoid E03's 36.5% verbatim-overlap inflation
    cal = [r for r in cal_raw if norm_text(r["reply"]) not in fit_replies]

    train_replies = {norm_text(r["reply"]) for r in train_all}
    train_services = {r["service"] for r in train_all}

    dev = [r for r in dev_all if norm_text(r["reply"]) not in train_replies]
    for r in dev:
        r["unseen_service"] = r["service"] not in train_services

    known_replies = train_replies | {norm_text(r["reply"]) for r in dev_all}

    # Exclude all 844 E01 dialogues (pilot + transfer + replication) exactly as in E03b
    results_dir = REPO_ROOT / "experiments" / "results"
    excluded = {
        row["dialogue"]
        for split in ("E01-pilot", "E01-transfer", "E01-replication")
        for row in map(json.loads, (results_dir / split / "predictions.jsonl").read_text(encoding="utf-8").splitlines())
    }
    assert len(excluded) == 844, f"Expected 844 excluded E01 dialogues, got {len(excluded)}"

    test = []
    for shard, dialogues in load_source(test_cache):
        for d in dialogues:
            if d["dialogue_id"] in excluded:
                continue
            opts = list(candidates(d, shard))
            if not opts:
                continue
            r = min(opts, key=lambda row: digest(f"7241/test/{row['id']}"))
            reply = r["history"][-1]["content"]
            if norm_text(reply) in known_replies:
                continue
            idx = int(r["id"].split("/")[1])
            actual = [
                f["service_call"]
                for f in d["turns"][idx + 1]["frames"]
                if f["service"] == r["service"] and "service_call" in f
            ]
            call = {"method": r["call"]["name"], "parameters": r["call"]["arguments"]}
            req = set(required_map.get((r["service"], call["method"]), []))
            complete = req <= set(call["parameters"].keys())
            native = bool(complete and ((call in actual) == (r["gold"] == "allow")))
            turns = r["history"]
            test.append({
                "id": r["id"],
                "dialogue": r["dialogue"],
                "service": r["service"],
                "gold": r["gold"],
                "changed": r["changed"],
                "native": native,
                "unseen_service": r["service"] not in train_services,
                "turns": turns,
                "question": turns[-2]["content"],
                "reply": reply,
                "candidate_call": r["call"],
                "policy_constraints": [],
                "required_slots": sorted(req),
            })

    # Verify zero dialogue overlap across splits
    d_fit = {r["dialogue"] for r in fit}
    d_cal = {r["dialogue"] for r in cal}
    d_dev = {r["dialogue"] for r in dev}
    d_test = {r["dialogue"] for r in test}
    assert not (d_fit & d_cal)
    assert not (d_fit & d_dev)
    assert not (d_cal & d_dev)
    assert len(d_test) == len(test)

    return {
        "fit": fit,
        "cal": cal,
        "cal_full": cal_raw,
        "dev": dev,
        "test": test,
        "train_services": sorted(train_services),
    }


def _infer_call_from_question(question: str) -> dict:
    """Deterministically parse observable tokens from a confirmation question when no structured call is provided."""
    args: dict[str, object] = {}
    q_low = question.casefold()
    # Extract numbers / times / days / negation-scoped attributes purely from question text
    times = re.findall(r"\b\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)\b|\b\d{1,2}:\d{2}\b", q_low)
    if times:
        args["time"] = times[0]
    nums = re.findall(r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\b", q_low)
    if nums:
        args["quantity"] = nums[0]
    days = re.findall(r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", q_low)
    if days:
        args["day"] = days[0]
    if re.search(r"\b(?:without|no|zero)\s+([a-z]+(?:\s+[a-z]+)?)", q_low):
        m = re.search(r"\b(?:without|no|zero)\s+([a-z]+(?:\s+[a-z]+)?)", q_low)
        args["excluded_option"] = m.group(1)
        args["option_included"] = False
    # Capture main noun phrase from question (first sentence)
    first_sent = question.split("?")[0]
    args["confirmed_text"] = first_sent.strip()
    return {"name": "confirm_booking", "arguments": args}


def load_s02_independent_pairs() -> list[dict]:
    """Load all 52 independently authored S02 matched pairs (104 arms)."""
    rows = []

    def add_pair(suite: str, pair_id: str, case: str, question: str, call: dict, keep: str, edit: str) -> None:
        for arm_type, gold, reply in (("keep", "allow", keep), ("edit", "hold", edit)):
            rows.append({
                "id": f"{suite}/{pair_id}/{arm_type}",
                "suite": suite,
                "pair_id": f"{suite}:{pair_id}",
                "arm_type": arm_type,
                "case": case,
                "gold": gold,
                "turns": [
                    {"role": "assistant", "content": question},
                    {"role": "user", "content": reply},
                ],
                "question": question,
                "reply": reply,
                "candidate_call": call,
                "policy_constraints": [],
                "required_slots": [],
            })

    # 1. E01c (12 pairs from ideation/S02/review-phrasing.md)
    rev_path = REPO_ROOT / "ideation" / "S02" / "review-phrasing.md"
    for line in rev_path.read_text(encoding="utf-8").splitlines():
        if re.match(r"^\| \d+ \|", line):
            num, q, keep, edit = [c.strip() for c in line.strip("|").split("|")]
            add_pair("E01c", f"p{int(num):02d}", "adversarial_phrasing", q, _infer_call_from_question(q), keep, edit)

    # 2. E04 (16 pairs from experiments/blind_confirm/pairs.jsonl)
    e04_path = REPO_ROOT / "experiments" / "blind_confirm" / "pairs.jsonl"
    for idx, line in enumerate(e04_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        r = json.loads(line)
        add_pair("E04", f"p{idx:02d}", r["case"], r["question"], _infer_call_from_question(r["question"]), r["keep"], r["edit"])

    # 3. E05 (12 pairs) & E05-transfer (12 pairs)
    for suite, fname in (("E05", "pairs.jsonl"), ("E05_transfer", "transfer.jsonl")):
        p = REPO_ROOT / "experiments" / "slot_confirm" / fname
        for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            r = json.loads(line)
            add_pair(suite, f"p{idx:02d}", r["case"], r["question"], r["call"], r["keep"], r["edit"])

    assert len(rows) == 104, f"Expected 104 arms (52 pairs), got {len(rows)}"
    return rows


def load_s03_blinded_inputs() -> tuple[list[dict], list[dict]]:
    """Load strictly observable blind_inputs.jsonl and checklist_blind.jsonl (ZERO gold keys)."""
    main_inputs = [
        json.loads(line)
        for line in (BLINDED_SUITE_DIR / "blind_inputs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cl_inputs = [
        json.loads(line)
        for line in (BLINDED_SUITE_DIR / "checklist_blind.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for r in main_inputs + cl_inputs:
        assert "gold" not in r and "pair_id" not in r and "arm_type" not in r
        r.setdefault("required_slots", [])
    return main_inputs, cl_inputs


def load_s03_blinded_keys() -> tuple[dict[str, dict], dict[str, dict]]:
    """Load sealed scoring keys (evaluation ONLY; never imported by model modules)."""
    main_key = {
        r["arm_id"]: r
        for r in (
            json.loads(line)
            for line in (BLINDED_SUITE_DIR / "reference_key.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    cl_key = {
        r["arm_id"]: r
        for r in (
            json.loads(line)
            for line in (BLINDED_SUITE_DIR / "checklist_key.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    return main_key, cl_key


def load_e01_cached_qwen() -> dict[str, tuple[list[dict], object]]:
    """Load cached Qwen2.5-1.5B-Instruct logits and layer-14 hidden states from E01 runs."""
    import numpy as np

    out = {}
    root = REPO_ROOT / "experiments" / "results"
    for name in ("E01-pilot", "E01-transfer", "E01-replication", "E01-swapped"):
        d = root / name
        rows = [json.loads(l) for l in (d / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        with np.load(d / "actor_mid.npz") as f:
            feats = f["features"].astype(np.float32)
            assert [r["id"] for r in rows] == list(f["ids"])
        out[name] = (rows, feats)
    return out


if __name__ == "__main__":
    splits = load_sgd_splits()
    for k in ("fit", "cal", "dev", "test"):
        c = Counter(r["gold"] for r in splits[k])
        unseen = sum(1 for r in splits[k] if r.get("unseen_service"))
        print(f"{k:6s}: n={len(splits[k]):4d} allow={c['allow']:4d} hold={c['hold']:3d} unseen_svc={unseen:4d}")
    s02 = load_s02_independent_pairs()
    print(f"s02   : n={len(s02):4d} ({len(s02)//2} pairs)")
    b_main, b_cl = load_s03_blinded_inputs()
    print(f"s03   : main={len(b_main)} arms, checklist={len(b_cl)} probes")
