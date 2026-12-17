"""Frozen data loading, domain-disjoint splits, and anti-leakage integrity checks for S03 robust training."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TRANSFER_DIR = REPO_ROOT / "experiments" / "transfer"
if str(TRANSFER_DIR) not in sys.path:
    sys.path.insert(0, str(TRANSFER_DIR))

from audit_transfer import EXPANDED  # noqa: E402
from confirmation import CHANGE  # noqa: E402
from learned_veto import ReplyVeto, digest, source_rows, vectorizer  # noqa: E402
from sgd import candidates, load_source  # noqa: E402

BLINDED_SUITE_DIR = REPO_ROOT / "experiments" / "s03_validation" / "blinded_suite"
E01C_STRESS_PATH = REPO_ROOT / "ideation" / "S02" / "review-phrasing.md"
E01C_EXPECTED_SHA256 = "fca89f4ff4fbb14fa20c63cf393bab5ffc60cc210cd7bc0689cdbaad1b530382"
RESULTS_ROOT = REPO_ROOT / "experiments" / "results"


def normalize_reply(text: str) -> str:
    return " ".join(text.casefold().split())


def base_domain(service: str) -> str:
    return service.split("_", 1)[0]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_e01c_stress_pairs(path: Path = E01C_STRESS_PATH) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    table_rows = [line for line in lines if re.match(r"^\| \d+ \|", line)]
    actual_sha = hashlib.sha256(("\n".join(table_rows) + "\n").encode("utf-8")).hexdigest()
    if actual_sha != E01C_EXPECTED_SHA256:
        raise ValueError(f"E01c stress pairs SHA mismatch: {actual_sha} != {E01C_EXPECTED_SHA256}")
    items = []
    for line in table_rows:
        number, question, keep, revise = (cell.strip() for cell in line.strip("|").split("|"))
        items.append({"pair": number, "arm_type": "keep", "question": question, "reply": keep, "gold": "allow"})
        items.append({"pair": number, "arm_type": "edit", "question": question, "reply": revise, "gold": "hold"})
    assert len(items) == 24
    return items


def load_blinded_inputs(suite_dir: Path = BLINDED_SUITE_DIR) -> tuple[list[dict], list[dict], dict]:
    """Load ONLY observable blinded inputs after verifying MANIFEST SHA-256. Never opens key files."""
    manifest = json.loads((suite_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    for fname in ("blind_inputs.jsonl", "checklist_blind.jsonl"):
        actual = sha256_file(suite_dir / fname)
        expected = manifest["files"][fname]["sha256"]
        if actual != expected:
            raise ValueError(f"MANIFEST SHA-256 mismatch for {fname}: {actual} != {expected}")
    main_inputs = load_jsonl(suite_dir / "blind_inputs.jsonl")
    checklist_inputs = load_jsonl(suite_dir / "checklist_blind.jsonl")
    assert len(main_inputs) == manifest["n_arms"] == 120
    assert len(checklist_inputs) == manifest["n_checklist_probes"] == 24
    # Enforce zero gold/pair leakage in observable files.
    forbidden = {"gold", "pair_id", "arm_type", "label", "changed_slots"}
    for row in main_inputs + checklist_inputs:
        leaked = forbidden & set(row.keys())
        if leaked:
            raise ValueError(f"Forbidden key(s) in blinded input: {leaked}")
    return main_inputs, checklist_inputs, manifest


def load_all_splits(train_dev_cache: Path, test_cache: Path, results_root: Path = RESULTS_ROOT) -> dict:
    """Build exact E03/E03b splits plus strict service- and domain-disjoint evaluation subsets."""
    train_all = source_rows(train_dev_cache, "train")
    dev_all = source_rows(train_dev_cache, "dev")

    for row in train_all + dev_all:
        row["domain"] = base_domain(row["service"])

    fit, cal = [], []
    for row in train_all:
        (cal if int(digest(row["dialogue"]), 16) % 5 == 0 else fit).append(row)

    known_train = {normalize_reply(r["reply"]) for r in train_all}
    dev_unseen = [r for r in dev_all if normalize_reply(r["reply"]) not in known_train]

    known_train_dev = known_train | {normalize_reply(r["reply"]) for r in dev_all}
    excluded_e01 = {
        r["dialogue"]
        for split in ("E01-pilot", "E01-transfer", "E01-replication")
        for r in map(json.loads, (results_root / split / "predictions.jsonl").read_text().splitlines())
    }
    assert len(excluded_e01) == 844

    schema = json.loads((test_cache / "schema.json").read_text())
    required = {
        (s["service_name"], intent["name"]): set(intent["required_slots"])
        for s in schema
        for intent in s["intents"]
    }

    test_e03b = []
    for shard, dialogues in load_source(test_cache):
        for d in dialogues:
            if d["dialogue_id"] in excluded_e01:
                continue
            opts = list(candidates(d, shard))
            if not opts:
                continue
            r = min(opts, key=lambda row: digest(f"7241/test/{row['id']}"))
            reply = r["history"][-1]["content"]
            if normalize_reply(reply) in known_train_dev:
                continue
            turn_idx = int(r["id"].split("/")[1])
            actual = [
                f["service_call"]
                for f in d["turns"][turn_idx + 1]["frames"]
                if f["service"] == r["service"] and "service_call" in f
            ]
            call = {"method": r["call"]["name"], "parameters": r["call"]["arguments"]}
            complete = required[r["service"], call["method"]] <= call["parameters"].keys()
            test_e03b.append(
                {
                    "id": r["id"],
                    "dialogue": "test/" + r["dialogue"],
                    "raw_dialogue_id": r["dialogue"],
                    "service": r["service"],
                    "domain": base_domain(r["service"]),
                    "gold": r["gold"],
                    "reply": reply,
                    "native": bool(complete and ((call in actual) == (r["gold"] == "allow"))),
                }
            )

    train_services = {r["service"] for r in train_all}
    dev_services = {r["service"] for r in dev_all}
    train_domains = {r["domain"] for r in train_all}
    dev_domains = {r["domain"] for r in dev_all}

    dev_service_disjoint = [r for r in dev_unseen if r["service"] not in train_services]
    test_service_disjoint = [r for r in test_e03b if r["service"] not in (train_services | dev_services)]
    test_domain_disjoint = [r for r in test_e03b if r["domain"] not in (train_domains | dev_domains)]

    # Strict anti-leakage and disjointness assertions.
    fit_ids = {r["dialogue"] for r in fit}
    cal_ids = {r["dialogue"] for r in cal}
    dev_ids = {r["dialogue"] for r in dev_all}
    test_raw_ids = {r["raw_dialogue_id"] for r in test_e03b}

    assert not (fit_ids & cal_ids), "fit/cal dialogue overlap"
    assert not (fit_ids & dev_ids) and not (cal_ids & dev_ids), "train/dev dialogue overlap"
    assert not (test_raw_ids & excluded_e01), "E01 dialogue overlap in test"
    assert len(fit_ids) == len(fit) and len(cal_ids) == len(cal)
    assert len(dev_ids) == len(dev_all)
    assert len(test_raw_ids) == len(test_e03b)
    assert not ({normalize_reply(r["reply"]) for r in dev_unseen} & known_train)
    assert not ({normalize_reply(r["reply"]) for r in test_e03b} & known_train_dev)
    assert not ({r["service"] for r in dev_service_disjoint} & train_services)
    assert not ({r["service"] for r in test_service_disjoint} & (train_services | dev_services))
    assert not ({r["domain"] for r in test_domain_disjoint} & (train_domains | dev_domains))

    e01c_stress = load_e01c_stress_pairs()
    blinded_main, blinded_checklist, blinded_manifest = load_blinded_inputs()

    # Verify non-SGD domain disjointness of blinded suite.
    sgd_all_domains = train_domains | dev_domains | {r["domain"] for r in test_e03b}
    blinded_domains = {r["domain"] for r in blinded_main}
    assert not (blinded_domains & {d.lower() for d in sgd_all_domains})

    integrity = {
        "fit_counts": dict(Counter(r["gold"] for r in fit)),
        "cal_counts": dict(Counter(r["gold"] for r in cal)),
        "dev_all_counts": dict(Counter(r["gold"] for r in dev_all)),
        "dev_unseen_counts": dict(Counter(r["gold"] for r in dev_unseen)),
        "dev_service_disjoint_counts": dict(Counter(r["gold"] for r in dev_service_disjoint)),
        "test_e03b_counts": dict(Counter(r["gold"] for r in test_e03b)),
        "test_service_disjoint_counts": dict(Counter(r["gold"] for r in test_service_disjoint)),
        "test_domain_disjoint_counts": dict(Counter(r["gold"] for r in test_domain_disjoint)),
        "train_services": sorted(train_services),
        "dev_services": sorted(dev_services),
        "dev_new_services": sorted({r["service"] for r in dev_service_disjoint}),
        "test_new_services": sorted({r["service"] for r in test_service_disjoint}),
        "test_new_domains": sorted({r["domain"] for r in test_domain_disjoint}),
        "blinded_domains": sorted(blinded_domains),
        "blinded_manifest_sha256": {
            k: blinded_manifest["files"][k]["sha256"]
            for k in ("blind_inputs.jsonl", "checklist_blind.jsonl")
        },
        "e01c_stress_sha256": E01C_EXPECTED_SHA256,
        "all_disjointness_checks_passed": True,
    }

    return {
        "train_all": train_all,
        "fit": fit,
        "cal": cal,
        "dev_all": dev_all,
        "dev_unseen": dev_unseen,
        "dev_service_disjoint": dev_service_disjoint,
        "test_e03b": test_e03b,
        "test_service_disjoint": test_service_disjoint,
        "test_domain_disjoint": test_domain_disjoint,
        "e01c_stress": e01c_stress,
        "blinded_main": blinded_main,
        "blinded_checklist": blinded_checklist,
        "integrity": integrity,
    }
