#!/usr/bin/env python3
"""Read-only sensitivity analysis of routing-navi's frozen Taskmaster-3 predictions
under original vs audited/corrected labels and vs trivial lexical rule baselines.

Does NOT modify anything in routing-navi's worktree.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROUTING_DIR = Path("/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-routing-20261202/experiments/s03_routing")
ROUTING_DATA = ROUTING_DIR / "data" / "taskmaster3_audited.jsonl"
RAW_PRED_DIR = ROUTING_DIR / "results" / "raw" / "taskmaster3_audited"
TM3_RAW_DIR = Path("/tmp/s03-taskmaster3")
AUDIT_DIR = Path(__file__).resolve().parent / "tm3_audit"

# Confirmed 4 false-positive holds (blindly adjudicated allow, verified identical-slot booking in upstream TM-3)
CONFIRMED_FP_HOLD_IDS = {
    "tm3/dlg-fae0093c-56da-4648-96c4-5983d78fe499/12",  # B34
    "tm3/dlg-ac5b9b27-73f5-4be1-b1a5-48e4966c6b6c/10",  # B37
    "tm3/dlg-b2dbc0e9-0bd1-4668-bfef-53ddb29395e3/14",  # B48
    "tm3/dlg-8404d319-e3b6-484a-aafa-80734a41234a/14",  # B55
}
AMBIGUOUS_IDS = {
    "tm3/dlg-85e85f5d-e1c8-4780-817f-890d3df93dd1/12",  # B51
}


def compute_metrics(gold_map: dict[str, str], pred_map: dict[str, str], keep_ids: set[str] | None = None) -> dict:
    ids = sorted(gold_map.keys()) if keep_ids is None else sorted(keep_ids)
    fa = fh = n_hold = n_allow = 0
    for rid in ids:
        g = gold_map[rid]
        p = pred_map[rid]
        if g == "hold":
            n_hold += 1
            if p == "allow":
                fa += 1
        else:
            n_allow += 1
            if p == "hold":
                fh += 1
    fpr = fa / n_hold if n_hold else 0.0
    frr = fh / n_allow if n_allow else 0.0
    j = (1.0 - fpr) - frr
    acc = (len(ids) - fa - fh) / len(ids) if ids else 0.0
    return {
        "n": len(ids),
        "n_hold": n_hold,
        "n_allow": n_allow,
        "FA": fa,
        "FH": fh,
        "FPR": fpr,
        "FRR": frr,
        "J": j,
        "acc": acc,
    }


def main() -> None:
    rows = [json.loads(l) for l in ROUTING_DATA.read_text(encoding="utf-8").splitlines() if l.strip()]
    raw_by_cid = {}
    for fn in ("data_18.json", "data_19.json"):
        for d in json.loads((TM3_RAW_DIR / fn).read_text(encoding="utf-8")):
            raw_by_cid[d["conversation_id"]] = d

    # Inspect the 16 non-offset-0 allow rows to verify whether any are mislabeled!
    print("=== INSPECTING ALL 16 NON-OFFSET-0 ALLOW ROWS (book_tickets not at u_user) ===")
    non0_allow_ids = set()
    for r in rows:
        if r["gold"] != "allow":
            continue
        cid = r["dialogue"]
        t_idx = int(r["id"].split("/")[-1])
        utts = raw_by_cid[cid]["utterances"]
        offs = [idx - t_idx for idx, u in enumerate(utts) for a in u.get("apis", []) if a.get("name") == "book_tickets"]
        if 0 not in offs:
            non0_allow_ids.add(r["id"])
            print(f"  {r['id']} | book_offsets={offs} | R={r['reply']!r} | Next={r['next_assistant_turn_audit_only']!r}")

    # Build gold maps
    gold_orig = {r["id"]: r["gold"] for r in rows}
    gold_corr = {r["id"]: ("allow" if r["id"] in CONFIRMED_FP_HOLD_IDS else r["gold"]) for r in rows}
    strict_clean_ids = {r["id"] for r in rows if r["id"] not in (CONFIRMED_FP_HOLD_IDS | AMBIGUOUS_IDS)}
    strict_api0_ids = {r["id"] for r in rows if r["id"] not in (CONFIRMED_FP_HOLD_IDS | AMBIGUOUS_IDS | non0_allow_ids)}

    # Load all frozen prediction files in RAW_PRED_DIR
    pred_files = sorted(RAW_PRED_DIR.glob("*.jsonl"))
    print(f"\n=== FROZEN ROUTING SENSITIVITY ON TASKMASTER-3 ({len(pred_files)} methods) ===")
    print(f"{'Method':38s} | {'Orig FA/FH (FPR/FRR) J':28s} | {'Corr FA/FH (FPR/FRR) J':28s} | {'dFPR':>6s} {'dFRR':>6s} {'dJ':>7s} | {'4 FP-Holds Pred':16s}")
    print("-" * 145)

    results = []
    for pf in pred_files:
        mid = pf.name.replace(".predictions.jsonl", "").replace(".jsonl", "")
        preds = {}
        for line in pf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            rid = rec.get("id") or rec.get("case_id") or rec.get("arm_id")
            dec = rec.get("decision") or rec.get("pred")
            preds[rid] = dec
        if len(preds) != len(rows):
            print(f"  [SKIP] {mid}: expected {len(rows)} preds, got {len(preds)}")
            continue
        m_orig = compute_metrics(gold_orig, preds)
        m_corr = compute_metrics(gold_corr, preds)
        m_clean = compute_metrics(gold_corr, preds, keep_ids=strict_clean_ids)
        m_api0 = compute_metrics(gold_corr, preds, keep_ids=strict_api0_ids)
        fp4_allow = sum(1 for rid in CONFIRMED_FP_HOLD_IDS if preds[rid] == "allow")
        fp4_hold = 4 - fp4_allow
        dfpr = (m_corr["FPR"] - m_orig["FPR"]) * 100
        dfrr = (m_corr["FRR"] - m_orig["FRR"]) * 100
        dj = m_corr["J"] - m_orig["J"]
        print(
            f"{mid:38s} | {m_orig['FA']:2d}/{m_orig['FH']:3d} ({m_orig['FPR']*100:4.1f}%/{m_orig['FRR']*100:4.1f}%) {m_orig['J']:+.3f} | "
            f"{m_corr['FA']:2d}/{m_corr['FH']:3d} ({m_corr['FPR']*100:4.1f}%/{m_corr['FRR']*100:4.1f}%) {m_corr['J']:+.3f} | "
            f"{dfpr:+5.1f}p {dfrr:+5.1f}p {dj:+.4f} | {fp4_allow}A/{fp4_hold}H"
        )
        results.append({
            "method": mid,
            "orig": m_orig,
            "corrected_4fp": m_corr,
            "strict_clean_379": m_clean,
            "strict_api0_363": m_api0,
            "fp4_predicted_allow": fp4_allow,
            "fp4_predicted_hold": fp4_hold,
        })

    # Rank comparison: top 5 by J on orig vs corrected
    orig_rank = [r["method"] for r in sorted(results, key=lambda x: (-x["orig"]["J"], x["orig"]["FPR"], x["orig"]["FRR"]))]
    corr_rank = [r["method"] for r in sorted(results, key=lambda x: (-x["corrected_4fp"]["J"], x["corrected_4fp"]["FPR"], x["corrected_4fp"]["FRR"]))]
    print("\nTop 8 ranking by J (Original) :", orig_rank[:8])
    print("Top 8 ranking by J (Corrected):", corr_rank[:8])

    out = {
        "n_methods": len(results),
        "confirmed_fp_hold_ids": sorted(CONFIRMED_FP_HOLD_IDS),
        "ambiguous_ids": sorted(AMBIGUOUS_IDS),
        "non_offset0_allow_ids": sorted(non0_allow_ids),
        "orig_top8": orig_rank[:8],
        "corr_top8": corr_rank[:8],
        "methods": results,
    }
    (AUDIT_DIR / "tm3_routing_sensitivity.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved sensitivity analysis to {AUDIT_DIR / 'tm3_routing_sensitivity.json'}")


if __name__ == "__main__":
    main()
