#!/usr/bin/env python3
"""Pre-unblinding independence overlap audit (v2, incorporating aca9829 audit findings).

Checks:
1. Exact normalized (question, reply) overlap
2. Exact normalized reply-only overlap
3. Punctuation-stripped normalized reply overlap (relevant to char_wb 3-5 TF-IDF)
4. E01 excluded 844 dialogues overlap (relevant to CHANGE regex / E01c-derived hybrid rules)

Separates strictly dev-selected finalists (R02__standalone, R13__standalone, R02__hybrid)
from post-test/post-blinded screened diagnostics (R03__hybrid, R08__hybrid, incumbent_e03b_combined).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from data import REPO_ROOT, RESULTS_ROOT, candidates, digest, load_all_splits, load_jsonl, load_source, normalize_reply, sha256_file
from run_all import REPLICA_BENCH_PATH, REPLICA_EXPECTED_SHA256


def norm_pair(q: str, r: str) -> tuple[str, str]:
    return (normalize_reply(q), normalize_reply(r))


def norm_nopunct(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", s.casefold()).split())


def main() -> None:
    if not REPLICA_BENCH_PATH.exists():
        raise SystemExit(f"Replica benchmark not found: {REPLICA_BENCH_PATH}")
    actual_sha = sha256_file(REPLICA_BENCH_PATH)
    assert actual_sha == REPLICA_EXPECTED_SHA256, f"SHA mismatch: {actual_sha}"

    replica = load_jsonl(REPLICA_BENCH_PATH)
    splits = load_all_splits(Path("/tmp/admis-e03"), Path("/tmp/admis-sgd-s02"))

    from cpu_data import SHARDS  # type: ignore

    def sgd_qr_from_train_dev(cache: Path, split: str) -> dict[str, tuple[str, str]]:
        out = {}
        for i in SHARDS[split]:
            name = f"dialogues_{i:03}.json"
            for dialogue in json.loads((cache / split / name).read_text()):
                opts = list(candidates(dialogue, name))
                if not opts:
                    continue
                r = min(opts, key=lambda row: digest(f"7241/{split}/{row['id']}"))
                out[f"{split}/{r['dialogue']}"] = norm_pair(r["history"][-2]["content"], r["history"][-1]["content"])
        return out

    train_qr_map = sgd_qr_from_train_dev(Path("/tmp/admis-e03"), "train")
    dev_qr_map = sgd_qr_from_train_dev(Path("/tmp/admis-e03"), "dev")

    fit_ids = {r["dialogue"] for r in splits["fit"]}
    cal_ids = {r["dialogue"] for r in splits["cal"]}

    fit_qr = {train_qr_map[d] for d in fit_ids}
    cal_qr = {train_qr_map[d] for d in cal_ids}
    dev_qr = set(dev_qr_map.values())

    fit_rep = {normalize_reply(r["reply"]) for r in splits["fit"]}
    cal_rep = {normalize_reply(r["reply"]) for r in splits["cal"]}
    dev_rep = {normalize_reply(r["reply"]) for r in splits["dev_all"]}
    test_e03b_rep = {normalize_reply(r["reply"]) for r in splits["test_e03b"]}

    fit_np = {norm_nopunct(r["reply"]) for r in splits["fit"]}
    cal_np = {norm_nopunct(r["reply"]) for r in splits["cal"]}
    dev_np = {norm_nopunct(r["reply"]) for r in splits["dev_all"]}
    test_e03b_np = {norm_nopunct(r["reply"]) for r in splits["test_e03b"]}

    # Test_e03b exact (q, r) and ALL candidate turns of E01's 844 excluded dialogues
    test_e03b_ids = {r["id"] for r in splits["test_e03b"]}
    e01_dids = {
        r["dialogue"]
        for split in ("E01-pilot", "E01-transfer", "E01-replication")
        for r in map(json.loads, (RESULTS_ROOT / split / "predictions.jsonl").read_text().splitlines())
    }
    test_e03b_qr = set()
    e01_qr = set()
    e01_rep = set()
    e01_np = set()
    for shard, dialogues in load_source(Path("/tmp/admis-sgd-s02")):
        for d in dialogues:
            in_e01 = d["dialogue_id"] in e01_dids
            for r in candidates(d, shard):
                q, rep = r["history"][-2]["content"], r["history"][-1]["content"]
                if r["id"] in test_e03b_ids:
                    test_e03b_qr.add(norm_pair(q, rep))
                if in_e01:
                    e01_qr.add(norm_pair(q, rep))
                    e01_rep.add(normalize_reply(rep))
                    e01_np.add(norm_nopunct(rep))

    e01c_qr = {norm_pair(r["question"], r["reply"]) for r in splits["e01c_stress"]}
    e01c_rep = {normalize_reply(r["reply"]) for r in splits["e01c_stress"]}
    e01c_np = {norm_nopunct(r["reply"]) for r in splits["e01c_stress"]}

    blind_rows = splits["blinded_main"] + splits["blinded_checklist"]
    blind_qr = {norm_pair(r["question"], r["reply"]) for r in blind_rows}
    blind_rep = {normalize_reply(r["reply"]) for r in blind_rows}
    blind_np = {norm_nopunct(r["reply"]) for r in blind_rows}

    extra_qr, extra_rep, extra_np = set(), set(), set()
    for rel in (
        "experiments/blind_confirm/pairs.jsonl",
        "experiments/slot_confirm/pairs.jsonl",
        "experiments/slot_confirm/transfer.jsonl",
    ):
        p = REPO_ROOT / rel
        if p.exists():
            for row in load_jsonl(p):
                q = row.get("question", "")
                for field in ("keep", "edit", "reply", "allow", "hold"):
                    if isinstance(row.get(field), str):
                        extra_rep.add(normalize_reply(row[field]))
                        extra_np.add(norm_nopunct(row[field]))
                        if q:
                            extra_qr.add(norm_pair(q, row[field]))

    sources_qr = {
        "sgd_fit": fit_qr,
        "sgd_cal": cal_qr,
        "sgd_dev": dev_qr,
        "sgd_test_e03b": test_e03b_qr,
        "s02_e01_844": e01_qr,
        "e01c_stress": e01c_qr,
        "s03_blinded_suite": blind_qr,
        "s02_e04_e05": extra_qr,
    }
    sources_rep = {
        "sgd_fit": fit_rep,
        "sgd_cal": cal_rep,
        "sgd_dev": dev_rep,
        "sgd_test_e03b": test_e03b_rep,
        "s02_e01_844": e01_rep,
        "e01c_stress": e01c_rep,
        "s03_blinded_suite": blind_rep,
        "s02_e04_e05": extra_rep,
    }
    sources_np = {
        "sgd_fit": fit_np,
        "sgd_cal": cal_np,
        "sgd_dev": dev_np,
        "sgd_test_e03b": test_e03b_np,
        "s02_e01_844": e01_np,
        "e01c_stress": e01c_np,
        "s03_blinded_suite": blind_np,
        "s02_e04_e05": extra_np,
    }

    overlap_qr = {k: [] for k in sources_qr}
    overlap_rep = {k: [] for k in sources_rep}
    overlap_np = {k: [] for k in sources_np}

    for arm in replica:
        aid = arm["arm_id"]
        qr = norm_pair(arm["question"], arm["reply"])
        rep = normalize_reply(arm["reply"])
        np_rep = norm_nopunct(arm["reply"])
        for k in sources_qr:
            if qr in sources_qr[k]:
                overlap_qr[k].append(aid)
            if rep in sources_rep[k]:
                overlap_rep[k].append(aid)
            if np_rep in sources_np[k]:
                overlap_np[k].append(aid)

    # Tier 1: Strictly dev-selected standalone finalists (fit + cal + dev ONLY; no CHANGE regex, no test_e03b)
    dev_only_exact_rep = sorted(set(overlap_rep["sgd_fit"]) | set(overlap_rep["sgd_cal"]) | set(overlap_rep["sgd_dev"]))
    dev_only_nopunct_rep = sorted(set(overlap_np["sgd_fit"]) | set(overlap_np["sgd_cal"]) | set(overlap_np["sgd_dev"]))

    # Tier 1b: Strictly dev-selected hybrid finalist using CHANGE regex derived during E01c (+ s02_e01_844)
    dev_hybrid_exact_rep = sorted(set(dev_only_exact_rep) | set(overlap_rep["s02_e01_844"]))
    dev_hybrid_nopunct_rep = sorted(set(dev_only_nopunct_rep) | set(overlap_np["s02_e01_844"]))

    # Tier 2: Post-test / post-blinded screened diagnostics (R03__hybrid, R08__hybrid, incumbent_e03b_combined)
    post_screen_exact_rep = sorted(
        set(dev_only_exact_rep)
        | set(overlap_rep["sgd_test_e03b"])
        | set(overlap_rep["e01c_stress"])
        | set(overlap_rep["s03_blinded_suite"])
        | set(overlap_rep["s02_e04_e05"])
    )
    post_screen_with_e01_exact_rep = sorted(set(post_screen_exact_rep) | set(overlap_rep["s02_e01_844"]))
    post_screen_with_e01_nopunct_rep = sorted(
        set(dev_hybrid_nopunct_rep)
        | set(overlap_np["sgd_test_e03b"])
        | set(overlap_np["e01c_stress"])
        | set(overlap_np["s03_blinded_suite"])
        | set(overlap_np["s02_e04_e05"])
    )

    report = {
        "schema_version": "v2_post_audit_aca9829",
        "replica_blind_inputs_sha256": actual_sha,
        "n_replica_arms": len(replica),
        "exact_question_reply_overlap": {k: {"count": len(v), "arm_ids": sorted(v)} for k, v in overlap_qr.items()},
        "exact_reply_only_overlap": {k: {"count": len(v), "arm_ids": sorted(v)} for k, v in overlap_rep.items()},
        "punct_stripped_reply_overlap": {k: {"count": len(v), "arm_ids": sorted(v)} for k, v in overlap_np.items()},
        "per_method_exclusion_masks": {
            "tier1_dev_selected_standalone": {
                "applies_to": [
                    "R13_domain_reweight__standalone_cal1pct",
                    "R02_group_dro__standalone_cal1pct",
                    "control_erm_lbfgs__standalone_cal1pct",
                ],
                "selection_basis": "Strictly dev-selected on sgd_dev_unseen + sgd_dev_service_disjoint (zero test_e03b, blinded_suite, or E01 exposure).",
                "exclude_exact_reply_arm_ids": dev_only_exact_rep,
                "n_excluded_exact": len(dev_only_exact_rep),
                "n_independent_exact": len(replica) - len(dev_only_exact_rep),
                "exclude_punct_stripped_arm_ids": dev_only_nopunct_rep,
                "n_excluded_punct_stripped": len(dev_only_nopunct_rep),
                "n_independent_punct_stripped": len(replica) - len(dev_only_nopunct_rep),
            },
            "tier1b_dev_selected_hybrid_with_e01c_regex": {
                "applies_to": [
                    "R02_group_dro__hybrid_cal05pct",
                    "control_erm_lbfgs__hybrid_cal05pct",
                    "baseline_words",
                ],
                "selection_basis": "Strictly dev-selected; also includes E01c-derived CHANGE regex so E01 844-dialogue overlaps are tracked.",
                "exclude_exact_reply_arm_ids": dev_hybrid_exact_rep,
                "n_excluded_exact": len(dev_hybrid_exact_rep),
                "n_independent_exact": len(replica) - len(dev_hybrid_exact_rep),
                "exclude_punct_stripped_arm_ids": dev_hybrid_nopunct_rep,
                "n_excluded_punct_stripped": len(dev_hybrid_nopunct_rep),
                "n_independent_punct_stripped": len(replica) - len(dev_hybrid_nopunct_rep),
            },
            "tier2_post_screen_diagnostics": {
                "applies_to": [
                    "R03_cvar_dro__hybrid_cal05pct",
                    "R08_counterfactual_aug__hybrid_cal05pct",
                    "incumbent_e03b_combined",
                ],
                "selection_basis": "DIAGNOSTIC / POST-SCREENED ONLY (R03__hybrid and R08__hybrid were worse than ERM on sgd_dev_unseen and stood out only on sgd_test_e03b / s03_blinded_suite).",
                "exclude_exact_reply_arm_ids": post_screen_exact_rep,
                "n_excluded_exact": len(post_screen_exact_rep),
                "n_independent_exact": len(replica) - len(post_screen_exact_rep),
                "exclude_exact_reply_plus_e01_arm_ids": post_screen_with_e01_exact_rep,
                "n_excluded_exact_plus_e01": len(post_screen_with_e01_exact_rep),
                "n_independent_exact_plus_e01": len(replica) - len(post_screen_with_e01_exact_rep),
                "exclude_punct_stripped_plus_e01_arm_ids": post_screen_with_e01_nopunct_rep,
                "n_excluded_punct_stripped_plus_e01": len(post_screen_with_e01_nopunct_rep),
                "n_independent_punct_stripped_plus_e01": len(replica) - len(post_screen_with_e01_nopunct_rep),
            },
        },
    }

    out_path = THIS_DIR / "results" / "replica_overlap_mask.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "qr": {k: len(v) for k, v in overlap_qr.items()},
                "exact_reply": {k: len(v) for k, v in overlap_rep.items()},
                "punct_stripped": {k: len(v) for k, v in overlap_np.items()},
                "tier1_exact": dev_only_exact_rep,
                "tier1_punct": dev_only_nopunct_rep,
                "tier1b_exact": dev_hybrid_exact_rep,
                "tier2_exact": post_screen_exact_rep,
                "tier2_exact_plus_e01": post_screen_with_e01_exact_rep,
                "tier2_punct_plus_e01": post_screen_with_e01_nopunct_rep,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
