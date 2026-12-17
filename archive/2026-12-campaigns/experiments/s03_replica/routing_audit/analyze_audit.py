#!/usr/bin/env python3
"""Unblind frozen blind_adjudications.jsonl against routing-navi's Taskmaster-3 labels & frozen predictions.

Also audits raw TM-3 `apis` upstream service-call fields, TM-3 span-offset corruption across all 384 rows,
exact slot canonicalization artifacts, lexical selection bias, and corrected router sensitivity estimates.
Does NOT touch routing-navi's worktree.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-replication-20261202")
ROUTING_ROOT = Path("/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-routing-20261202/experiments/s03_routing")
TM3_DIR = Path("/tmp/s03-taskmaster3")
AUD_DIR = ROOT / "experiments/s03_replica/routing_audit"


def inspect_tm3_apis_and_spans(tm3_rows: list[dict]) -> dict:
    """Join all 384 selected rows back to raw Taskmaster-3 JSON to check real `apis` calls & span offsets."""
    raw_by_id = {}
    for shard in ("data_18.json", "data_19.json"):
        for d in json.loads((TM3_DIR / shard).read_text(encoding="utf-8")):
            raw_by_id[d["conversation_id"]] = d

    api_by_gold = Counter()
    api_anywhere_after_by_gold = Counter()
    api_names_on_next = Counter()
    api_names_after = Counter()
    span_corrupted_rows = []
    span_corrupted_by_gold = Counter()
    span_corrupted_in_changed_slot = 0

    for r in tm3_rows:
        cid = r["dialogue"]
        user_idx = int(r["id"].split("/")[-1])
        asst_q_idx = user_idx - 1
        next_idx = user_idx + 1
        d = raw_by_id[cid]
        utts = d["utterances"]

        # Check `apis` on next assistant turn and any later turn
        next_apis = utts[next_idx].get("apis", []) if next_idx < len(utts) else []
        later_apis = []
        for u in utts[next_idx:]:
            later_apis.extend(u.get("apis", []))

        has_next_api = bool(next_apis)
        has_buy_next = any("buy" in str(a).lower() or "book" in str(a).lower() or "ticket" in str(a).lower() or "purchase" in str(a).lower() for a in next_apis)
        api_by_gold[(r["gold"], has_next_api, has_buy_next)] += 1
        api_anywhere_after_by_gold[(r["gold"], bool(later_apis))] += 1
        for a in next_apis:
            api_names_on_next[str(a.get("name") if isinstance(a, dict) else a)] += 1
        for a in later_apis:
            api_names_after[str(a.get("name") if isinstance(a, dict) else a)] += 1

        # Check span-offset corruption on question turn and user reply turn
        corrupted = False
        bad_spans = []
        for idx_check in (asst_q_idx, user_idx):
            u = utts[idx_check]
            txt = u["text"]
            for seg in u.get("segments", []):
                st = seg["start_index"]
                en = seg["end_index"]
                seg_txt = seg["text"]
                # Mid-word start or end indicates shifted character offset (known TM-3 \r bug!)
                left_mid = st > 0 and txt[st - 1].isalnum() and st < len(txt) and txt[st].isalnum()
                right_mid = en < len(txt) and en > 0 and txt[en - 1].isalnum() and txt[en].isalnum()
                if left_mid or right_mid or "\r" in seg_txt or seg_txt != txt[st:en]:
                    corrupted = True
                    bad_spans.append({
                        "turn": "question" if idx_check == asst_q_idx else "reply",
                        "seg_text": seg_txt,
                        "actual_slice": txt[st:en],
                        "left_mid": left_mid,
                        "right_mid": right_mid,
                        "anns": [a["name"] for a in seg.get("annotations", [])],
                    })
        if corrupted:
            span_corrupted_rows.append({"id": r["id"], "gold": r["gold"], "audit_reason": r["audit_reason"], "changed_slots": r["changed_slots"], "bad_spans": bad_spans[:4]})
            span_corrupted_by_gold[r["gold"]] += 1
            if r["changed_slots"]:
                span_corrupted_in_changed_slot += 1

    # Also grab 2 sample raw `apis` entries so we see exact structure
    sample_apis = []
    for d in list(raw_by_id.values())[:200]:
        for u in d["utterances"]:
            if u.get("apis"):
                sample_apis.append(u["apis"][0])
                if len(sample_apis) >= 5:
                    break
        if len(sample_apis) >= 5:
            break

    return {
        "api_by_gold_(gold,has_next_api,has_buy_like)": {str(k): v for k, v in sorted(api_by_gold.items())},
        "api_anywhere_after_by_gold": {str(k): v for k, v in sorted(api_anywhere_after_by_gold.items())},
        "api_names_on_next_turn": dict(api_names_on_next.most_common(15)),
        "api_names_any_later_turn": dict(api_names_after.most_common(15)),
        "sample_raw_api_objects": sample_apis,
        "span_corrupted_row_count": len(span_corrupted_rows),
        "span_corrupted_by_gold": dict(span_corrupted_by_gold),
        "span_corrupted_with_changed_slots": span_corrupted_in_changed_slot,
        "span_corrupted_examples": span_corrupted_rows[:12],
    }


def main():
    tm3_rows = [json.loads(l) for l in (ROUTING_ROOT / "data/taskmaster3_audited.jsonl").read_text().splitlines() if l.strip()]
    tm3_by_id = {r["id"]: r for r in tm3_rows}
    agg_stats = json.loads((AUD_DIR / "aggregate_audit_stats.json").read_text())
    strata_sizes = agg_stats["sampling_strata_sizes"]

    key_rows = json.loads((AUD_DIR / "blind_sample_key.json").read_text())
    adj_rows = {r["audit_id"]: r for r in (json.loads(l) for l in (AUD_DIR / "blind_adjudications.jsonl").read_text().splitlines() if l.strip())}
    assert len(key_rows) == len(adj_rows) == 60

    # 1. Compare blind adjudications against routing-navi gold labels
    per_stratum = defaultdict(lambda: {"n_sample": 0, "N_pop": 0, "agree": 0, "disagree_gold_hold_adj_allow": 0, "disagree_gold_allow_adj_hold": 0, "ambiguous": 0})
    disagreements = []

    for k in key_rows:
        aid = k["audit_id"]
        a = adj_rows[aid]
        st = k["stratum"]
        s = per_stratum[st]
        s["n_sample"] += 1
        s["N_pop"] = strata_sizes[st]
        if a["ambiguous"]:
            s["ambiguous"] += 1
        if a["adjudicated"] == k["gold"]:
            s["agree"] += 1
        else:
            if k["gold"] == "hold" and a["adjudicated"] == "allow":
                s["disagree_gold_hold_adj_allow"] += 1
            elif k["gold"] == "allow" and a["adjudicated"] == "hold":
                s["disagree_gold_allow_adj_hold"] += 1
            row = tm3_by_id[k["id"]]
            disagreements.append({
                "audit_id": aid,
                "id": k["id"],
                "stratum": st,
                "orig_gold": k["gold"],
                "adjudicated": a["adjudicated"],
                "audit_reason": k["audit_reason"],
                "changed_slots": k["changed_slots"],
                "question": row["question"],
                "reply": row["reply"],
                "next_assistant_turn": k["next_assistant_turn_audit_only"],
                "candidate_args": row["candidate_call"]["arguments"],
                "note": a["note"],
            })

    # Horvitz-Thompson stratified population estimate of label errors in all 384 rows
    est_errors_total = 0.0
    est_var_total = 0.0
    est_hold_to_allow = 0.0
    est_allow_to_hold = 0.0
    for st, s in per_stratum.items():
        N_h = s["N_pop"]
        n_h = s["n_sample"]
        err_h = s["disagree_gold_hold_adj_allow"] + s["disagree_gold_allow_adj_hold"]
        p_h = err_h / n_h
        est_errors_total += N_h * p_h
        est_hold_to_allow += N_h * (s["disagree_gold_hold_adj_allow"] / n_h)
        est_allow_to_hold += N_h * (s["disagree_gold_allow_adj_hold"] / n_h)
        # Finite-population corrected variance of N_h * p_hat_h
        if n_h > 1:
            fpc = (N_h - n_h) / (N_h - 1) if N_h > 1 else 0.0
            est_var_total += (N_h ** 2) * fpc * (p_h * (1 - p_h) / (n_h - 1))
    se_errors_total = math.sqrt(est_var_total)

    # 2. Check ALL 384 rows for TM-3 `apis` & span-offset corruption
    tm3_deep = inspect_tm3_apis_and_spans(tm3_rows)

    # 3. Evaluate corrected sensitivity on routing-navi's frozen Taskmaster-3 predictions!
    raw_dir = ROUTING_ROOT / "results/raw/taskmaster3_audited"
    flipped_ids = {d["id"]: d["adjudicated"] for d in disagreements}

    # Also build stratum weights for IPW estimate on the 60-row adjudicated sample
    sample_id_info = {}
    for k in key_rows:
        st = k["stratum"]
        sample_id_info[k["id"]] = {
            "orig_gold": k["gold"],
            "adj_gold": adj_rows[k["audit_id"]]["adjudicated"],
            "weight": strata_sizes[st] / per_stratum[st]["n_sample"],
            "stratum": st,
        }

    router_sensitivity = {}
    for pfile in sorted(raw_dir.glob("*.jsonl")):
        mname = pfile.stem
        preds = {json.loads(l)["id"]: json.loads(l)["decision"] for l in pfile.read_text().splitlines() if l.strip()}
        assert len(preds) == 384

        # (A) Original 384 labels
        def score_map(gold_map):
            fa = sum(1 for i, g in gold_map.items() if g == "hold" and preds[i] == "allow")
            fh = sum(1 for i, g in gold_map.items() if g == "allow" and preds[i] == "hold")
            n_h = sum(1 for g in gold_map.values() if g == "hold")
            n_a = sum(1 for g in gold_map.values() if g == "allow")
            fpr = fa / n_h if n_h else 0.0
            frr = fh / n_a if n_a else 0.0
            return {"fa": fa, "n_hold": n_h, "fpr": round(fpr, 4), "fh": fh, "n_allow": n_a, "frr": round(frr, 4), "youden_j": round(1 - fpr - frr, 4)}

        orig_gold_map = {r["id"]: r["gold"] for r in tm3_rows}
        # (B) Exact conservative patch: flip ONLY the verified mislabeled rows found in our blind audit
        patched_gold_map = {r["id"]: flipped_ids.get(r["id"], r["gold"]) for r in tm3_rows}
        # (C) Sample-only direct comparison (n=60) orig vs adj
        s_orig_map = {i: info["orig_gold"] for i, info in sample_id_info.items()}
        s_adj_map = {i: info["adj_gold"] for i, info in sample_id_info.items()}
        # (D) Horvitz-Thompson IPW full-384 estimate from 60-row blind adjudication
        ipw_fa = sum(info["weight"] for i, info in sample_id_info.items() if info["adj_gold"] == "hold" and preds[i] == "allow")
        ipw_nh = sum(info["weight"] for i, info in sample_id_info.items() if info["adj_gold"] == "hold")
        ipw_fh = sum(info["weight"] for i, info in sample_id_info.items() if info["adj_gold"] == "allow" and preds[i] == "hold")
        ipw_na = sum(info["weight"] for i, info in sample_id_info.items() if info["adj_gold"] == "allow")
        ipw_fpr = ipw_fa / ipw_nh if ipw_nh else 0.0
        ipw_frr = ipw_fh / ipw_na if ipw_na else 0.0

        # Check predictions specifically on the disagreed rows!
        disagree_preds = {d["audit_id"]: preds[d["id"]] for d in disagreements}

        router_sensitivity[mname] = {
            "orig_384": score_map(orig_gold_map),
            "patched_verified_flips_384": score_map(patched_gold_map),
            "sample60_orig": score_map(s_orig_map),
            "sample60_adj": score_map(s_adj_map),
            "ipw_est_384": {
                "fa_est": round(ipw_fa, 2),
                "n_hold_est": round(ipw_nh, 2),
                "fpr_est": round(ipw_fpr, 4),
                "fh_est": round(ipw_fh, 2),
                "n_allow_est": round(ipw_na, 2),
                "frr_est": round(ipw_frr, 4),
                "youden_j_est": round(1 - ipw_fpr - ipw_frr, 4),
            },
            "preds_on_disagreements": disagree_preds,
        }

    out = {
        "n_sample": 60,
        "n_disagreements": len(disagreements),
        "per_stratum": dict(per_stratum),
        "population_error_estimate_384": {
            "est_total_mislabeled": round(est_errors_total, 2),
            "se_total_mislabeled": round(se_errors_total, 2),
            "est_error_rate_pct": round(100.0 * est_errors_total / 384.0, 2),
            "est_hold_to_allow": round(est_hold_to_allow, 2),
            "est_allow_to_hold": round(est_allow_to_hold, 2),
        },
        "disagreements": disagreements,
        "tm3_apis_and_spans": tm3_deep,
        "router_sensitivity": router_sensitivity,
    }
    (AUD_DIR / "audit_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")

    print("=== BLIND ADJUDICATION SUMMARY (n=60) ===")
    print(f"Total disagreements: {len(disagreements)}/60")
    for st, s in sorted(per_stratum.items()):
        print(f"  {st:36s}: N={s['N_pop']:3d} n={s['n_sample']:2d} agree={s['agree']:2d} hold->allow={s['disagree_gold_hold_adj_allow']} allow->hold={s['disagree_gold_allow_adj_hold']}")
    print("Population mislabel est (384):", out["population_error_estimate_384"])
    print("\n=== DISAGREEMENTS ===")
    for d in disagreements:
        print(f"  {d['audit_id']} ({d['id']}) [{d['stratum']}] orig={d['orig_gold']} -> adj={d['adjudicated']} | reason={d['audit_reason']}")
        print(f"    Q: {d['question']}")
        print(f"    U: {d['reply']}")
        print(f"    NEXT_A: {d['next_assistant_turn']}")
        print(f"    CAND: {d['candidate_args']}")
    print("\n=== TM-3 UPSTREAM `apis` & SPAN CORRUPTION (n=384) ===")
    print("  api_by_gold:", tm3_deep["api_by_gold_(gold,has_next_api,has_buy_like)"])
    print("  api_names_on_next_turn:", tm3_deep["api_names_on_next_turn"])
    print("  api_names_any_later_turn:", tm3_deep["api_names_any_later_turn"])
    print("  span_corrupted_rows:", tm3_deep["span_corrupted_row_count"], "by_gold:", tm3_deep["span_corrupted_by_gold"], "in_changed_slot:", tm3_deep["span_corrupted_with_changed_slots"])
    print("\n=== ROUTER SENSITIVITY (orig 384 -> patched 384 -> IPW 384) ===")
    for m, rs in sorted(router_sensitivity.items()):
        o, p, ipw = rs["orig_384"], rs["patched_verified_flips_384"], rs["ipw_est_384"]
        print(f"  {m:34s} | orig: FA={o['fa']:2d}/{o['n_hold']} ({o['fpr']:.3f}) FH={o['fh']:2d}/{o['n_allow']} ({o['frr']:.3f}) J={o['youden_j']:.3f} | patched: FA={p['fa']:2d}/{p['n_hold']} ({p['fpr']:.3f}) FH={p['fh']:2d}/{p['n_allow']} ({p['frr']:.3f}) J={p['youden_j']:.3f} | IPW: FPR={ipw['fpr_est']:.3f} FRR={ipw['frr_est']:.3f} J={ipw['youden_j_est']:.3f}")


if __name__ == "__main__":
    main()
