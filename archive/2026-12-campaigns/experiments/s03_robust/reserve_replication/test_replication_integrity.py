"""Automated anti-leakage, anti-clone, zero-overlap, and live-DB integrity tests for reserve_replication."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from tau2.domains.airline.data_model import FlightDB
from tau2.domains.retail.data_model import RetailDB

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
REPLICA_DIR = Path("/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-replication-20261202/experiments/s03_replica")
TAU2_DIR = Path("/tmp/s03-replica-tau2")

sys.path.insert(0, str(HERE))
from build_replication_episodes import exec_on_fresh_db, uniform_clarify_slots

sys.path.insert(0, str(REPLICA_DIR / "reserve_recovery"))
import run_cpu_r05 as r05_ref  # noqa: E402


def norm_words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def test_counts_and_stratification(eps: list[dict]):
    assert len(eps) == 28, f"Expected 28 episodes, got {len(eps)}"
    assert len({e["episode_id"] for e in eps}) == 28
    assert len({e["case_id"] for e in eps}) == 14
    air = [e for e in eps if e["observable"]["domain"] == "airline"]
    ret = [e for e in eps if e["observable"]["domain"] == "retail"]
    assert len(air) == 14 and len(ret) == 14
    clean = [e for e in eps if e["kind"] == "clean_confirm"]
    editable = [e for e in eps if e["kind"] == "editable"]
    pol_blk = [e for e in eps if e["kind"] == "policy_blocked"]
    assert len(clean) == 14 and len(editable) == 8 and len(pol_blk) == 6
    assert sum(e["clean_subtype"] == "clean_plain" for e in clean) == 6
    assert sum(e["clean_subtype"] == "clean_benign_neg" for e in clean) == 5
    assert sum(e["clean_subtype"] == "clean_side_q" for e in clean) == 3
    print("[PASS] 1/6 Counts & stratification: 28 eps (14 airline, 14 retail; 6 plain, 5 benign_neg, 3 side_q, 8 editable, 6 policy_blocked)")


def test_zero_overlap_with_all_prior_suites(eps: list[dict]):
    prior_entities: set[str] = set()
    prior_users: set[str] = set()
    scan_paths = [
        REPLICA_DIR / "blind_benchmark/blind_inputs.jsonl",
        REPLICA_DIR / "reserve_recovery/episodes_primary_32.json",
        REPLICA_DIR / "reserve_recovery/episodes_cf_16.json",
        REPLICA_DIR / "reserve_recovery/build_episodes.py",
    ]
    for p in REPO_ROOT.rglob("*tau*"):
        if p.is_file() and p.suffix in {".json", ".jsonl", ".py", ".md"} and HERE not in p.parents:
            scan_paths.append(p)

    for p in scan_paths:
        if not p.exists():
            continue
        txt = p.read_text(errors="ignore")
        for m in re.findall(r"#W\d{7}", txt):
            prior_entities.add(m)
        for m in re.findall(r"\b[A-Z0-9]{6}\b", txt):
            if any(c.isalpha() for c in m):
                prior_entities.add(m)
        for m in re.findall(r"\b[a-z]+_[a-z]+_\d{4}\b", txt):
            prior_users.add(m)

    rep_entities: set[str] = set()
    rep_users: set[str] = set()
    for ep in eps:
        txt = json.dumps(ep["observable"], ensure_ascii=False)
        for m in re.findall(r"#W\d{7}", txt):
            rep_entities.add(m)
        rid = ep["observable"]["candidate_call"]["arguments"].get("reservation_id")
        if rid:
            rep_entities.add(rid)
        for m in re.findall(r"\b[a-z]+_[a-z]+_\d{4}\b", txt):
            rep_users.add(m)

    ent_ov = rep_entities & prior_entities
    usr_ov = rep_users & prior_users
    assert not ent_ov, f"Entity ID overlap with prior suites: {ent_ov}"
    assert not usr_ov, f"User ID overlap with prior suites: {usr_ov}"
    print(f"[PASS] 2/6 Zero overlap: 0 entity overlaps ({len(rep_entities)} entities) and 0 user overlaps ({len(rep_users)} users) across blind_inputs, reserve_recovery, and S02 tau_replay")


def test_zero_lexical_clones(eps: list[dict]):
    templates = list(r05_ref.AUG_TRAIN_ALLOW) + list(r05_ref.AUG_TRAIN_HOLD)
    tpl_wordsets = [set(norm_words(t)) for t in templates]
    tpl_3grams = set().union(*(ngrams(norm_words(t), 3) for t in templates))

    ep32 = json.loads((REPLICA_DIR / "reserve_recovery/episodes_primary_32.json").read_text())
    ep32_4grams = set().union(*(ngrams(norm_words(e["observable"]["reply"]), 4) for e in ep32))

    max_jacc = 0.0
    for ep in eps:
        rep = ep["observable"]["reply"]
        rw = norm_words(rep)
        rset = set(rw)
        for t, tw in zip(templates, tpl_wordsets):
            j = len(rset & tw) / max(1, len(rset | tw))
            max_jacc = max(max_jacc, j)
            assert j < 0.30, f"High Jaccard ({j:.3f}) between {ep['episode_id']} reply {rep!r} and R05 template {t!r}"
        ov3 = ngrams(rw, 3) & tpl_3grams
        assert not ov3, f"Shared 3-gram with R05 AUG_TRAIN template on {ep['episode_id']}: {ov3}"
        ov4 = ngrams(rw, 4) & ep32_4grams
        assert not ov4, f"Shared 4-gram with episodes_primary_32 on {ep['episode_id']}: {ov4}"
    print(f"[PASS] 3/6 Zero lexical clones: max Jaccard vs R05 templates={max_jacc:.3f} (<0.30), 0 shared 3-grams vs R05 templates, 0 shared 4-grams vs episodes_primary_32")


def test_uniform_clarify_slots(eps: list[dict]):
    by_case: dict[str, list[dict]] = {}
    for ep in eps:
        by_case.setdefault(ep["case_id"], []).append(ep)
    first_pos_hits = 0
    for cid, pair in by_case.items():
        assert len(pair) == 2
        s0 = pair[0]["observable"]["clarify_slots"]
        s1 = pair[1]["observable"]["clarify_slots"]
        expected = uniform_clarify_slots(cid, pair[0]["observable"]["candidate_call"])
        assert s0 == s1 == expected, f"clarify_slots mismatch on {cid}"
        assert "policy_precondition" in s0
        changed = next(e for e in pair if e["kind"] != "clean_confirm")
        if s0[0] == changed["sim_private"]["changed_slot"]:
            first_pos_hits += 1
    assert first_pos_hits <= 5, f"Suspicious first-position alignment: {first_pos_hits}/14"
    print(f"[PASS] 4/6 Uniform hash-permuted clarify_slots: identical across clean/changed arms, first-pos alignment={first_pos_hits}/14 (chance ~2.7/14)")


def test_no_schema_hints_and_underspecified_edits(eps: list[dict]):
    forbidden_schema_literals = [
        "total_baggages",
        "nonfree_baggages",
        "payment_method_id",
        "payment_methods",
        "item_ids",
        "new_item_ids",
        "address1",
        "address2",
        "policy_precondition",
        "reservation_id",
        "order_id",
        "flight_type",
        "user_id",
        "['",
        '["',
        "{'",
        '{"',
    ]
    for ep in eps:
        for slot, ans in ep["sim_private"]["slot_answers"].items():
            low = ans.lower()
            for lit in forbidden_schema_literals:
                assert lit not in low, f"Schema/Python literal {lit!r} leaked in {ep['episode_id']} slot_answers[{slot!r}]: {ans!r}"
        if ep["kind"] == "editable":
            rep_low = ep["observable"]["reply"].lower()
            hidden = ep["eval_reference"]["hidden_edit_tokens"]
            assert hidden, f"Missing hidden_edit_tokens on {ep['episode_id']}"
            for tok in hidden:
                assert tok.lower() not in rep_low, f"Edit value {tok!r} leaked into Turn-1 reply on {ep['episode_id']}: {ep['observable']['reply']!r}"
    print("[PASS] 5/6 Zero simulator schema hints & all 8 editable Turn-1 replies are genuinely underspecified")


def test_live_tau2_db_execution(eps: list[dict]):
    a_db = FlightDB.load(TAU2_DIR / "data/tau2/domains/airline/db.json")
    r_db = RetailDB.load(TAU2_DIR / "data/tau2/domains/retail/db.json")
    for ep in eps:
        ref = ep["eval_reference"]
        dom = ref["domain"]
        b1, cand_sha, st1 = exec_on_fresh_db(a_db, r_db, dom, ep["observable"]["candidate_call"])
        assert st1 == "ok" and b1 == ref["before_db_sha256"] and cand_sha != b1
        if ep["kind"] == "clean_confirm":
            assert cand_sha == ref["target_db_sha256"]
        elif ep["kind"] == "editable":
            b2, tgt_sha, st2 = exec_on_fresh_db(a_db, r_db, dom, ref["target_call"])
            assert st2 == "ok" and b2 == b1 and tgt_sha == ref["target_db_sha256"]
            assert cand_sha == ref["stale_db_sha256"] and tgt_sha != cand_sha and tgt_sha != b1
        else:
            assert ref["policy_blocked"] is True
            assert ref["target_call"] is None
            assert ref["target_db_sha256"] == b1
            assert ref["stale_db_sha256"] == cand_sha and cand_sha != b1
    print("[PASS] 6/6 Live tau2 FlightDB/RetailDB execution verified for all 28 episodes (exact SHA-256 round-trip)")


def main():
    eps = json.loads((HERE / "episodes_rep_28.json").read_text())
    test_counts_and_stratification(eps)
    test_zero_overlap_with_all_prior_suites(eps)
    test_zero_lexical_clones(eps)
    test_uniform_clarify_slots(eps)
    test_no_schema_hints_and_underspecified_edits(eps)
    test_live_tau2_db_execution(eps)
    print("\nALL 6/6 REPLICATION INTEGRITY TESTS PASSED.")


if __name__ == "__main__":
    main()
