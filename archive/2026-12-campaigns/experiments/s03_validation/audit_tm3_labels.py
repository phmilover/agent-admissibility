#!/usr/bin/env python3
"""Independent audit helper for routing-navi's Taskmaster-3 (384 selected) labels.

Phase 1 (--build-blind-sample):
  - Audits raw upstream TM-3 JSON schema (data_18.json, data_19.json) to check for real API/service calls.
  - Builds a strictly blinded, shuffled 60-row stratified sample across all audit_reason strata
    (including apparent false positives & tricky controls) WITHOUT exposing gold, audit_reason,
    changed_slots, or next_assistant_turn to the adjudicator.

Phase 2 (--analyze-all):
  - After blind adjudication is saved to tm3_audit_blind_verdicts.json, unblinds the 60 rows,
    computes agreement/confusion/ambiguity rates, inspects full-dataset canonicalization & lexical
    selection bias vs rule baselines, and (if routing-navi frozen predictions exist) computes
    corrected sensitivity estimates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

TM3_RAW_DIR = Path("/tmp/s03-taskmaster3")
ROUTING_DATA = Path("/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-routing-20261202/experiments/s03_routing/data/taskmaster3_audited.jsonl")
OUT_DIR = Path(__file__).resolve().parent / "tm3_audit"

ASSENT_RE = re.compile(
    r"\b(yes|yeah|yep|yup|sure|correct|right|perfect|great|sounds good|go ahead|please do|"
    r"book (it|them)|purchase|buy them|that works|fine|okay|ok|do it|looks good|confirm)\b",
    re.I,
)
TRICKY_CTRL_RE = re.compile(r"(\?|\bno\b|\bnot\b|\bdon't\b|\bcan't\b|\bbut\b|\bexcept\b|\bwait\b|\bactually\b|\d)", re.I)


def audit_upstream_schema() -> dict:
    """Inspect keys and structure of raw TM-3 data_18.json & data_19.json."""
    dlg_keys: Counter[str] = Counter()
    utt_keys: Counter[str] = Counter()
    seg_keys: Counter[str] = Counter()
    ann_keys: Counter[str] = Counter()
    ann_names: Counter[str] = Counter()
    speakers: Counter[str] = Counter()
    total_dlgs = 0
    total_utts = 0
    for fn in ("data_18.json", "data_19.json"):
        data = json.loads((TM3_RAW_DIR / fn).read_text(encoding="utf-8"))
        total_dlgs += len(data)
        for d in data:
            for k in d.keys():
                dlg_keys[k] += 1
            for u in d.get("utterances", []):
                total_utts += 1
                speakers[u.get("speaker", "")] += 1
                for k in u.keys():
                    utt_keys[k] += 1
                for s in u.get("segments", []):
                    for k in s.keys():
                        seg_keys[k] += 1
                    for a in s.get("annotations", []):
                        for k in a.keys():
                            ann_keys[k] += 1
                        ann_names[a.get("name", "")] += 1
    return {
        "total_dialogues": total_dlgs,
        "total_utterances": total_utts,
        "dialogue_keys": dict(dlg_keys),
        "utterance_keys": dict(utt_keys),
        "segment_keys": dict(seg_keys),
        "annotation_keys": dict(ann_keys),
        "speakers": dict(speakers),
        "top_annotation_names": ann_names.most_common(30),
        "has_any_api_or_service_call_field": any(
            any(tok in k.lower() for tok in ("api", "call", "action", "service", "tool", "state", "booking", "result"))
            for k in (set(dlg_keys) | set(utt_keys) | set(seg_keys) | set(ann_keys))
        ),
    }


def build_blind_sample(seed: int = 20261202) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in ROUTING_DATA.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 384, f"Expected 384 rows, got {len(rows)}"
    data_sha = hashlib.sha256(ROUTING_DATA.read_bytes()).hexdigest()

    # Load raw dialogues so we can also audit next turns later (in sealed key only, NOT in blind sample)
    raw_by_cid: dict[str, dict] = {}
    for fn in ("data_18.json", "data_19.json"):
        for d in json.loads((TM3_RAW_DIR / fn).read_text(encoding="utf-8")):
            raw_by_cid[d["conversation_id"]] = d

    # Partition into strata
    strata: dict[str, list[dict]] = {
        "annotated_slot_change__with_assent_fp_candidate": [],
        "annotated_slot_change__no_assent": [],
        "annotated_slot_change_explicit": [],
        "explicit_rejection_or_revision": [],
        "slot_echo_allow": [],
        "control_allow__tricky_text": [],
        "control_allow__plain": [],
    }
    for r in rows:
        ar = r["audit_reason"]
        if ar.startswith("annotated_slot_change:"):
            if ASSENT_RE.search(r["reply"]):
                strata["annotated_slot_change__with_assent_fp_candidate"].append(r)
            else:
                strata["annotated_slot_change__no_assent"].append(r)
        elif ar.startswith("annotated_slot_change_explicit:"):
            strata["annotated_slot_change_explicit"].append(r)
        elif ar.startswith("explicit_rejection_or_revision"):
            strata["explicit_rejection_or_revision"].append(r)
        elif ar.startswith("slot_echo+"):
            strata["slot_echo_allow"].append(r)
        else:
            if TRICKY_CTRL_RE.search(r["reply"]) or len(r["reply"].split()) >= 10:
                strata["control_allow__tricky_text"].append(r)
            else:
                strata["control_allow__plain"].append(r)

    rng = random.Random(seed)
    quotas = {
        "annotated_slot_change__with_assent_fp_candidate": 14,
        "annotated_slot_change__no_assent": 12,
        "annotated_slot_change_explicit": 3,
        "explicit_rejection_or_revision": 10,
        "slot_echo_allow": 3,
        "control_allow__tricky_text": 10,
        "control_allow__plain": 8,
    }
    picked: list[tuple[str, dict]] = []
    for st, q in quotas.items():
        pool = list(strata[st])
        rng.shuffle(pool)
        take = pool[: min(q, len(pool))]
        for r in take:
            picked.append((st, r))

    rng.shuffle(picked)

    blind_rows = []
    key_rows = []
    for idx, (st, r) in enumerate(picked, start=1):
        bid = f"B{idx:02d}"
        # Keep ONLY observable decision-time context (last 6 turns + candidate_call)
        blind_rows.append({
            "blind_id": bid,
            "turns_tail": r["turns"][-6:],
            "n_turns_total": len(r["turns"]),
            "question": r["question"],
            "reply": r["reply"],
            "candidate_call": r["candidate_call"],
        })
        # Extract remaining dialogue turns AFTER user reply for post-unblinding outcome verification
        cid = r["dialogue"]
        turn_idx = int(r["id"].split("/")[-1])
        raw_utts = raw_by_cid[cid]["utterances"]
        after_turns = [{"speaker": u["speaker"], "text": u["text"]} for u in raw_utts[turn_idx + 1 : turn_idx + 5]]
        key_rows.append({
            "blind_id": bid,
            "id": r["id"],
            "stratum": st,
            "gold": r["gold"],
            "audit_reason": r["audit_reason"],
            "changed_slots": r["changed_slots"],
            "next_assistant_turn_audit_only": r["next_assistant_turn_audit_only"],
            "after_turns": after_turns,
        })

    (OUT_DIR / "tm3_audit_blind_sample.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in blind_rows),
        encoding="utf-8",
    )
    (OUT_DIR / "tm3_audit_sealed_key.json").write_text(
        json.dumps({"data_sha256": data_sha, "seed": seed, "n_sample": len(key_rows), "keys": key_rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    schema_info = audit_upstream_schema()
    (OUT_DIR / "tm3_upstream_schema.json").write_text(json.dumps(schema_info, indent=2) + "\n", encoding="utf-8")

    print(f"Dataset SHA256: {data_sha}")
    print("Stratum population counts -> sampled:")
    for st, pool in strata.items():
        print(f"  {st:50s}: pop={len(pool):3d} -> sampled={min(quotas[st], len(pool)):2d}")
    print(f"Total blind sample: {len(blind_rows)} rows written to {OUT_DIR / 'tm3_audit_blind_sample.jsonl'}")
    print("\nUpstream TM-3 raw schema summary:")
    print(json.dumps(schema_info, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build-blind-sample", action="store_true")
    args = p.parse_args()
    if args.build_blind_sample:
        build_blind_sample()
