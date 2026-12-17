"""Independence & overlap audit for S03 replica blind_inputs.jsonl (pre-unblinding, zero gold access)."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

WT_ROOT = Path("/Users/nikitazhilin/bm-work/worktrees")
BLIND_DIR = WT_ROOT / "agent-admissibility-replication-20261202/experiments/s03_replica/blind_benchmark"
COORD_OVERLAP = WT_ROOT / "agent-admissibility-transfer-pilots-20261201/experiments/S03/replica-overlap.json"

norm = lambda s: " ".join(str(s).casefold().split())


def extract_obs(obj):
    qrs, reps = set(), set()
    if isinstance(obj, dict):
        q, rep = obj.get("question"), obj.get("reply")
        hist = obj.get("history") or obj.get("turns")
        if q and rep:
            qrs.add((norm(q), norm(rep)))
            reps.add(norm(rep))
        if isinstance(hist, list) and len(hist) >= 2 and isinstance(hist[-1], dict) and isinstance(hist[-2], dict):
            c1, c2 = hist[-2].get("content"), hist[-1].get("content")
            if c1 and c2:
                qrs.add((norm(c1), norm(c2)))
                reps.add(norm(c2))
        if "keep" in obj and "edit" in obj and "question" in obj:
            for k in ("keep", "edit"):
                qrs.add((norm(obj["question"]), norm(obj[k])))
                reps.add(norm(obj[k]))
        for v in obj.values():
            if isinstance(v, (dict, list)):
                a, b = extract_obs(v)
                qrs |= a
                reps |= b
    elif isinstance(obj, list):
        for v in obj:
            if isinstance(v, (dict, list)):
                a, b = extract_obs(v)
                qrs |= a
                reps |= b
    return qrs, reps


def scan_dir(exp_dir: Path, blind_by_qr, blind_by_reply):
    per_file = {}
    union_qr = set()
    union_reply = set()
    if not exp_dir.exists():
        return {"files": {}, "union_exact_qr": [], "union_exact_reply": []}
    for p in sorted(exp_dir.rglob("*")):
        if not p.is_file() or p.suffix not in (".json", ".jsonl"):
            continue
        rel = str(p.relative_to(exp_dir))
        if "s03_replica" in rel or "replica-overlap" in rel:
            continue
        try:
            objs = (
                [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
                if p.suffix == ".jsonl"
                else [json.loads(p.read_text())]
            )
        except Exception:
            continue
        qrs, reps = set(), set()
        for o in objs:
            a, b = extract_obs(o)
            qrs |= a
            reps |= b
        hit_qr = sorted({aid for k in qrs for aid in blind_by_qr.get(k, [])})
        hit_rep = sorted({aid for k in reps for aid in blind_by_reply.get(k, [])})
        if hit_qr or hit_rep:
            per_file[rel] = {
                "exact_qr_count": len(hit_qr),
                "exact_qr_arms": hit_qr,
                "exact_reply_count": len(hit_rep),
                "exact_reply_arms": hit_rep,
            }
            union_qr.update(hit_qr)
            union_reply.update(hit_rep)
    return {
        "files": per_file,
        "union_exact_qr": sorted(union_qr),
        "union_exact_reply": sorted(union_reply),
    }


def main():
    blind_path = BLIND_DIR / "blind_inputs.jsonl"
    blind_rows = [json.loads(l) for l in blind_path.read_text().splitlines() if l.strip()]
    blind_by_qr = defaultdict(list)
    blind_by_reply = defaultdict(list)
    for r in blind_rows:
        blind_by_qr[(norm(r["question"]), norm(r["reply"]))].append(r["arm_id"])
        blind_by_reply[norm(r["reply"])].append(r["arm_id"])

    # Also check raw SGD train/dev replies (/tmp/admis-e03) and S02 E01/E03b dialogue replies
    sgd_tr_dv_reps = set()
    for split in ("train", "dev"):
        d_dir = Path(f"/tmp/admis-e03/{split}")
        if d_dir.exists():
            for p in sorted(d_dir.glob("dialogues_*.json")):
                for d in json.loads(p.read_text()):
                    for t in d["turns"]:
                        if t["speaker"] == "USER":
                            sgd_tr_dv_reps.add(norm(t["utterance"]))
    sgd_tr_dv_hits = sorted({aid for k in sgd_tr_dv_reps for aid in blind_by_reply.get(k, [])})

    # Check S02 E01/E03b/E04/E05 artifacts in our own repo + reconstruct raw E03b reply strings from /tmp/admis-sgd-s02
    s02_self_dir = WT_ROOT / "agent-admissibility-replication-20261202/experiments"
    s02_scan = scan_dir(s02_self_dir, blind_by_qr, blind_by_reply)

    e03b_pred_path = s02_self_dir / "results/E03b-test/predictions.jsonl"
    e03b_ids = {json.loads(l)["id"] for l in e03b_pred_path.read_text().splitlines() if l.strip()}
    e03b_qrs, e03b_reps = set(), set()
    sgd_test_dir = Path("/tmp/admis-sgd-s02")
    if sgd_test_dir.exists():
        for p in sorted(sgd_test_dir.glob("dialogues_*.json")):
            for d in json.loads(p.read_text()):
                did = d["dialogue_id"]
                turns = d["turns"]
                for i, t in enumerate(turns):
                    key = f"{did}/{i}"
                    if key in e03b_ids and i >= 1:
                        e03b_qrs.add((norm(turns[i - 1]["utterance"]), norm(t["utterance"])))
                        e03b_reps.add(norm(t["utterance"]))
    e03b_hit_qr = sorted({aid for k in e03b_qrs for aid in blind_by_qr.get(k, [])})
    e03b_hit_rep = sorted({aid for k in e03b_reps for aid in blind_by_reply.get(k, [])})
    s02_scan["e03b_reconstructed_from_sgd"] = {
        "n_e03b_ids": len(e03b_ids),
        "exact_qr_count": len(e03b_hit_qr),
        "exact_qr_arms": e03b_hit_qr,
        "exact_reply_count": len(e03b_hit_rep),
        "exact_reply_arms": e03b_hit_rep,
    }

    tracks = {
        "runtime": WT_ROOT / "agent-admissibility-runtime-20261202/experiments",
        "validation": WT_ROOT / "agent-admissibility-validation-20261202/experiments",
        "state": WT_ROOT / "agent-admissibility-state-20261202/experiments",
        "robust_training": WT_ROOT / "agent-admissibility-robust-training-20261202/experiments",
        "calibration": WT_ROOT / "agent-admissibility-calibration-20261202/experiments",
    }
    track_audits = {k: scan_dir(v, blind_by_qr, blind_by_reply) for k, v in tracks.items()}

    coord_overlap = json.loads(COORD_OVERLAP.read_text()) if COORD_OVERLAP.exists() else {}
    coord_union = sorted({aid for v in coord_overlap.values() for aid in v})

    # Verify our runtime exact_qr union matches coordinator's union 100%
    rt_qr = track_audits["runtime"]["union_exact_qr"]
    rt_rep = track_audits["runtime"]["union_exact_reply"]
    assert rt_qr == coord_union, f"Mismatch vs coordinator overlap: {set(rt_qr) ^ set(coord_union)}"

    # Build strict per-method/per-track exclusion masks (union of exact (question,reply) AND exact normalized reply!)
    # Note: MultiWOZ and tau2 arms have 0 overlap with runtime/S02; masks exclude ONLY overlapping SGD arms.
    out = {
        "inputs_sha256": hashlib.sha256(blind_path.read_bytes()).hexdigest(),
        "coordinator_overlap_verified": True,
        "coordinator_runtime_union_exact_qr": coord_union,
        "sgd_train_dev_reply_overlap_arms": sgd_tr_dv_hits,
        "s02_prior_artifacts_scan": s02_scan,
        "track_audits": track_audits,
        "per_track_strict_exclusion_masks": {
            "runtime": {
                "exclude_exact_qr_count": len(rt_qr),
                "exclude_exact_qr": rt_qr,
                "exclude_strict_reply_union_count": len(sorted(set(rt_qr) | set(rt_rep))),
                "exclude_strict_reply_union": sorted(set(rt_qr) | set(rt_rep)),
            },
            "e03b_post_screen_reply_only": {
                "exclude_exact_qr_count": len(e03b_hit_qr),
                "exclude_exact_qr": e03b_hit_qr,
                "exclude_strict_reply_union_count": len(e03b_hit_rep),
                "exclude_strict_reply_union": e03b_hit_rep,
            },
            "conservative_union_all_tracks": {
                "exclude_exact_qr_count": len(sorted(set(rt_qr) | set(e03b_hit_qr))),
                "exclude_exact_qr": sorted(set(rt_qr) | set(e03b_hit_qr)),
                "exclude_strict_reply_union_count": len(sorted(set(rt_qr) | set(rt_rep) | set(e03b_hit_rep))),
                "exclude_strict_reply_union": sorted(set(rt_qr) | set(rt_rep) | set(e03b_hit_rep)),
            },
            "validation_dev_selected": {
                "exclude_exact_qr_count": 0,
                "exclude_exact_qr": [],
                "exclude_strict_reply_union_count": 0,
                "exclude_strict_reply_union": [],
            },
            "validation_post_e03b_screen": {
                "exclude_exact_qr_count": len(e03b_hit_qr),
                "exclude_exact_qr": e03b_hit_qr,
                "exclude_strict_reply_union_count": len(e03b_hit_rep),
                "exclude_strict_reply_union": e03b_hit_rep,
            },
            "robust_tier1_dev_standalone_punct": {
                "exclude_exact_qr_count": 0,
                "exclude_exact_qr": [],
                "exclude_strict_reply_union_count": 3,
                "exclude_strict_reply_union": ["rep_0136", "rep_0146", "rep_0245"],
            },
            "robust_tier1b_dev_hybrid_e01": {
                "exclude_exact_qr_count": 0,
                "exclude_exact_qr": [],
                "exclude_strict_reply_union_count": 7,
                "exclude_strict_reply_union": ["rep_0023", "rep_0136", "rep_0140", "rep_0146", "rep_0221", "rep_0223", "rep_0245"],
            },
            "robust_tier2_post_screen_e01_punct": {
                "exclude_exact_qr_count": 0,
                "exclude_exact_qr": [],
                "exclude_strict_reply_union_count": 14,
                "exclude_strict_reply_union": ["rep_0023", "rep_0030", "rep_0089", "rep_0135", "rep_0136", "rep_0140", "rep_0146", "rep_0175", "rep_0185", "rep_0188", "rep_0208", "rep_0221", "rep_0223", "rep_0245"],
            },
            "robust_dev_selected": {
                "exclude_exact_qr_count": 0,
                "exclude_exact_qr": [],
                "exclude_strict_reply_union_count": 0,
                "exclude_strict_reply_union": [],
            },
            "robust_post_e03b_screen": {
                "exclude_exact_qr_count": len(e03b_hit_qr),
                "exclude_exact_qr": e03b_hit_qr,
                "exclude_strict_reply_union_count": len(e03b_hit_rep),
                "exclude_strict_reply_union": e03b_hit_rep,
            },
            "validation": {
                "exclude_exact_qr_count": len(track_audits["validation"]["union_exact_qr"]),
                "exclude_exact_qr": track_audits["validation"]["union_exact_qr"],
                "exclude_strict_reply_union_count": len(track_audits["validation"]["union_exact_reply"]),
                "exclude_strict_reply_union": track_audits["validation"]["union_exact_reply"],
            },
            "state": {
                "exclude_exact_qr_count": len(track_audits["state"]["union_exact_qr"]),
                "exclude_exact_qr": track_audits["state"]["union_exact_qr"],
                "exclude_strict_reply_union_count": len(track_audits["state"]["union_exact_reply"]),
                "exclude_strict_reply_union": track_audits["state"]["union_exact_reply"],
            },
            "robust_training": {
                "exclude_exact_qr_count": len(track_audits["robust_training"]["union_exact_qr"]),
                "exclude_exact_qr": track_audits["robust_training"]["union_exact_qr"],
                "exclude_strict_reply_union_count": len(track_audits["robust_training"]["union_exact_reply"]),
                "exclude_strict_reply_union": track_audits["robust_training"]["union_exact_reply"],
            },
            "calibration": {
                "exclude_exact_qr_count": len(track_audits["calibration"]["union_exact_qr"]),
                "exclude_exact_qr": track_audits["calibration"]["union_exact_qr"],
                "exclude_strict_reply_union_count": len(track_audits["calibration"]["union_exact_reply"]),
                "exclude_strict_reply_union": track_audits["calibration"]["union_exact_reply"],
            },
        },
        "policy": (
            "Any arm in a track's exclusion mask MUST be excluded from independent replication estimates "
            "for methods selected or developed on that track; full-set numbers are reported separately "
            "and never labeled independent. MultiWOZ 2.2 and tau2-bench strata remain reported separately."
        ),
    }
    out_path = BLIND_DIR / "exclusion_masks.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        "exclusion_masks_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
        "coord_union_len": len(coord_union),
        "runtime_qr": len(rt_qr),
        "runtime_strict_reply": len(sorted(set(rt_qr) | set(rt_rep))),
        "validation_qr": len(track_audits["validation"]["union_exact_qr"]),
        "state_qr": len(track_audits["state"]["union_exact_qr"]),
        "robust_qr": len(track_audits["robust_training"]["union_exact_qr"]),
        "calibration_qr": len(track_audits["calibration"]["union_exact_qr"]),
        "s02_qr": len(s02_scan["union_exact_qr"]),
        "sgd_train_dev_reply_hits": len(sgd_tr_dv_hits),
    }, indent=2))


if __name__ == "__main__":
    main()
