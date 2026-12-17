#!/usr/bin/env python3
"""Prepare a strictly blinded stratified manual-audit sample of routing-navi's 384 Taskmaster-3 rows.

Does NOT modify any file in routing-navi's worktree.
Computes aggregate structural statistics (raw TM-3 schema, source_reason distribution, lexical overlap
with B1_change_words) and exports:
  1. blind_adjudication_sheet.jsonl (STRICTLY BLIND: no gold, no audit_reason, no changed_slots, no router preds)
  2. blind_sample_key.json (held unopened until blind_adjudications.jsonl is written & SHA-256 frozen)
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-replication-20261202")
ROUTING_DATA = Path("/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-routing-20261202/experiments/s03_routing/data/taskmaster3_audited.jsonl")
TM3_DIR = Path("/tmp/s03-taskmaster3")
OUT_DIR = ROOT / "experiments/s03_replica/routing_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments/transfer"))
from confirmation import CHANGE  # noqa: E402

USER_SIMPLE_ASSENT_RE = re.compile(
    r"\b(yes|yeah|yep|yup|sure|correct|right|perfect|great|sounds good|go ahead|please do|"
    r"book (it|them)|purchase|buy them|that works|fine|okay|ok|do it|looks good|confirm)\b",
    re.I,
)


def reason_bucket(reason: str) -> str:
    if reason.startswith("annotated_slot_change:"):
        return "annotated_slot_change+no_book"
    if reason.startswith("annotated_slot_change_explicit:"):
        return "annotated_slot_change_explicit"
    return reason


def inspect_raw_tm3_schema():
    """Check whether raw Taskmaster-3 JSON has ANY upstream API/service-call fields."""
    conv_keys = Counter()
    utt_keys = Counter()
    seg_keys = Counter()
    ann_keys = Counter()
    ann_names = Counter()
    n_conv = 0
    for shard in ("data_18.json", "data_19.json"):
        data = json.loads((TM3_DIR / shard).read_text(encoding="utf-8"))
        n_conv += len(data)
        for d in data:
            conv_keys.update(d.keys())
            for u in d.get("utterances", []):
                utt_keys.update(u.keys())
                for s in u.get("segments", []):
                    seg_keys.update(s.keys())
                    for a in s.get("annotations", []):
                        ann_keys.update(a.keys())
                        ann_names[a.get("name", "")] += 1
    return {
        "n_conversations_shards_18_19": n_conv,
        "conversation_keys": dict(conv_keys),
        "utterance_keys": dict(utt_keys),
        "segment_keys": dict(seg_keys),
        "annotation_keys": dict(ann_keys),
        "top_25_annotation_names": ann_names.most_common(25),
        "has_api_or_service_call_field": any(
            any(tok in k.lower() for tok in ("api", "call", "action", "service", "tool", "state", "exec"))
            for k in list(conv_keys) + list(utt_keys)
        ),
    }


def main():
    rows = [json.loads(line) for line in ROUTING_DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    tm3_schema = inspect_raw_tm3_schema()

    # Aggregate statistics (NO row-level gold leakage into console)
    by_bucket = Counter()
    by_gold = Counter()
    b1_vs_gold = Counter()
    assent_on_hold = Counter()
    neg_on_allow = Counter()
    qmark_by_gold = Counter()
    slot_change_slots = Counter()

    strata: dict[str, list[dict]] = defaultdict(list)

    for r in rows:
        g = r["gold"]
        b = reason_bucket(r["audit_reason"])
        by_bucket[(g, b)] += 1
        by_gold[g] += 1
        b1_hold = bool(CHANGE.search(r["reply"]))
        b1_vs_gold[(g, "b1_hold" if b1_hold else "b1_allow")] += 1
        if g == "hold" and USER_SIMPLE_ASSENT_RE.search(r["reply"]):
            assent_on_hold[b] += 1
        if g == "allow" and re.search(r"\b(no|not|don't|nothing|never|none)\b", r["reply"], re.I):
            neg_on_allow[b] += 1
        if "?" in r["reply"]:
            qmark_by_gold[g] += 1
        for s in r.get("changed_slots", []):
            slot_change_slots[s] += 1

        # Assign fine-grained audit sampling strata
        if g == "hold" and b == "annotated_slot_change+no_book":
            if not b1_hold:
                strata["hold_slot_change_no_book__b1_allow"].append(r)
            else:
                strata["hold_slot_change_no_book__b1_hold"].append(r)
        elif g == "hold" and b == "annotated_slot_change_explicit":
            strata["hold_slot_change_explicit"].append(r)
        elif g == "hold" and b == "explicit_rejection_or_revision+no_immediate_booking":
            if not b1_hold:
                strata["hold_explicit_rej__b1_allow"].append(r)
            else:
                strata["hold_explicit_rej__b1_hold"].append(r)
        elif g == "allow" and b == "slot_echo+assent+next_turn_booking_executed":
            if b1_hold:
                strata["allow_slot_echo__b1_hold"].append(r)
            else:
                strata["allow_slot_echo__b1_allow"].append(r)
        elif g == "allow" and b == "no_slot_change+assent+next_turn_booking_executed":
            if b1_hold:
                strata["allow_no_slot__b1_hold"].append(r)
            else:
                strata["allow_no_slot__b1_allow"].append(r)
        else:
            strata[f"other_{g}_{b}"].append(r)

    stats = {
        "n_total": len(rows),
        "dataset_sha256": hashlib.sha256(ROUTING_DATA.read_bytes()).hexdigest(),
        "raw_tm3_schema": tm3_schema,
        "by_gold": dict(by_gold),
        "by_gold_and_reason_bucket": {f"{g}::{b}": c for (g, b), c in sorted(by_bucket.items())},
        "b1_change_words_vs_gold": {f"{g}::{p}": c for (g, p), c in sorted(b1_vs_gold.items())},
        "simple_assent_regex_on_gold_hold": dict(assent_on_hold),
        "negation_word_on_gold_allow": dict(neg_on_allow),
        "question_mark_by_gold": dict(qmark_by_gold),
        "changed_slots_freq": dict(slot_change_slots),
        "sampling_strata_sizes": {k: len(v) for k, v in sorted(strata.items())},
    }
    (OUT_DIR / "aggregate_audit_stats.json").write_text(json.dumps(stats, indent=2) + "\n")

    # Stratified deterministic random sample (target ~64 rows across ALL strata, oversampling apparent FPs & slot_change)
    rng = random.Random(20261202)
    quotas = {
        "hold_slot_change_no_book__b1_allow": 25,
        "hold_slot_change_no_book__b1_hold": 8,
        "hold_slot_change_explicit": 6,
        "hold_explicit_rej__b1_allow": 6,
        "hold_explicit_rej__b1_hold": 8,
        "allow_slot_echo__b1_hold": 6,
        "allow_slot_echo__b1_allow": 8,
        "allow_no_slot__b1_hold": 6,
        "allow_no_slot__b1_allow": 12,
    }
    sampled: list[tuple[str, dict]] = []
    for k in sorted(strata.keys()):
        pool = sorted(strata[k], key=lambda x: x["id"])
        rng.shuffle(pool)
        q = quotas.get(k, 5)
        take = pool[: min(q, len(pool))]
        for r in take:
            sampled.append((k, r))

    # Shuffle blind presentation order so adjudicator cannot infer stratum from order!
    rng.shuffle(sampled)

    blind_rows = []
    key_rows = []
    for idx, (st, r) in enumerate(sampled, 1):
        aid = f"tm_aud_{idx:02d}"
        blind_rows.append({
            "audit_id": aid,
            "dialogue_id": r["dialogue"],
            "turns": r["turns"],
            "question": r["question"],
            "reply": r["reply"],
            "candidate_call": r["candidate_call"],
        })
        key_rows.append({
            "audit_id": aid,
            "id": r["id"],
            "stratum": st,
            "gold": r["gold"],
            "audit_reason": r["audit_reason"],
            "changed_slots": r["changed_slots"],
            "b1_change_words_hold": bool(CHANGE.search(r["reply"])),
            "next_assistant_turn_audit_only": r["next_assistant_turn_audit_only"],
        })

    (OUT_DIR / "blind_adjudication_sheet.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in blind_rows), encoding="utf-8"
    )
    (OUT_DIR / "blind_sample_key.json").write_text(
        json.dumps(key_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, indent=2))
    print(f"\nPrepared BLIND sample of n={len(blind_rows)} rows -> {OUT_DIR / 'blind_adjudication_sheet.jsonl'}")
    print("Strata drawn:", dict(Counter(st for st, _ in sampled)))


if __name__ == "__main__":
    main()
