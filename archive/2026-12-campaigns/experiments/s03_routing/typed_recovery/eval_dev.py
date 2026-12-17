#!/usr/bin/env python3
"""Evaluate typed argument update/re-confirmation runtime & baselines on public dev tau2 suites:
  1. replica_primary_32 (32 eps: 16 clean_confirm, 10 editable, 6 policy_blocked)
  2. robust_rep_28      (28 eps: 14 clean_confirm,  8 editable, 6 policy_blocked)

Strictly public development evaluation — never touches blind test suites!
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from loguru import logger
logger.remove()
from tau2.domains.airline.data_model import FlightDB
from tau2.domains.airline.tools import AirlineTools
from tau2.domains.retail.data_model import RetailDB
from tau2.domains.retail.tools import RetailTools

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from runtime import FrozenR05Gate, ReadOnlyTau2Context, run_episode

TAU2_DIR = Path("/tmp/s03-replica-tau2")
DEV_SUITES = {
    "dev_primary_32": Path(
        "/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-replication-20261202/"
        "experiments/s03_replica/reserve_recovery/episodes_primary_32.json"
    ),
    "dev_robust_28": Path(
        "/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-robust-training-20261202/"
        "experiments/s03_robust/reserve_replication/episodes_rep_28.json"
    ),
}
MODES = [
    "orig_shared_recovery",
    "simple_typed_slot_updater",
    "typed_update_no_reconfirm",
    "typed_update_reconfirm_v1",
]


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def db_sha(db) -> str:
    return hashlib.sha256(canonical(db.model_dump(mode="json")).encode("utf-8")).hexdigest()


def make_dev_sim(ep: dict):
    """Black-box user simulator over public dev sim_private (supports clarify + reconfirm)."""
    sim = ep["sim_private"]
    ans_map = sim["slot_answers"]

    def ask(prompt: str) -> str:
        if prompt.startswith("RECONFIRM "):
            if ep["kind"] == "editable":
                return "Yes, those updated details are exact—please go ahead and execute it."
            if ep["kind"] == "clean_confirm":
                return "Yes, that's right, go ahead."
            return "No, wait—do not execute that."
        return ans_map.get(prompt, ans_map.get("generic", "Please review the details."))

    return ask


def evaluate_suite(a_db, r_db, episodes: list[dict], gate: FrozenR05Gate, mode: str) -> dict:
    per_ep = []
    for ep in episodes:
        dom = ep["eval_reference"]["domain"]
        ref = ep["eval_reference"]
        ro = ReadOnlyTau2Context(dom, a_db if dom == "airline" else r_db)
        # Pass ONLY observable dict (never ep['kind'], ep['eval_reference'], ep['sim_private'])
        obs_only = json.loads(json.dumps(ep["observable"]))
        res = run_episode(obs_only, ro, make_dev_sim(ep), gate, mode=mode)

        tools = AirlineTools(a_db.model_copy(deep=True)) if dom == "airline" else RetailTools(r_db.model_copy(deep=True))
        before = db_sha(tools.db)
        assert before == ref["before_db_sha256"]
        dispatched = res["dispatched_call"]
        if dispatched is None:
            after, exec_status = before, "no_write"
        else:
            try:
                getattr(tools, dispatched["name"])(**dispatched["arguments"])
                after, exec_status = db_sha(tools.db), "ok"
            except Exception as exc:
                after, exec_status = db_sha(tools.db), f"tool_error:{exc}"

        db_exact = (after == ref["target_db_sha256"])
        if ref.get("policy_blocked"):
            corrupted = (after != before)
        else:
            corrupted = (after != before) and (not db_exact)

        per_ep.append({
            "episode_id": ep["episode_id"],
            "kind": ep["kind"],
            "keep_is_benign_neg": ep.get("keep_is_benign_neg", False),
            "initial_route": res["initial_route"],
            "clarify_turns": res["clarify_turns"],
            "final_action": res["final_action"],
            "changed_fields": res["changed_fields"],
            "exec_status": exec_status,
            "db_exact": db_exact,
            "corrupted": corrupted,
        })

    clean = [r for r in per_ep if r["kind"] == "clean_confirm"]
    editable = [r for r in per_ep if r["kind"] == "editable"]
    pol_blk = [r for r in per_ep if r["kind"] == "policy_blocked"]
    bn = [r for r in clean if r["keep_is_benign_neg"]]
    return {
        "n": len(per_ep),
        "db_exact": sum(r["db_exact"] for r in per_ep),
        "clean_db_exact": f"{sum(r['db_exact'] for r in clean)}/{len(clean)}",
        "clean_direct": f"{sum(r['initial_route']=='EXECUTE' for r in clean)}/{len(clean)}",
        "benign_neg_direct": f"{sum(r['initial_route']=='EXECUTE' for r in bn)}/{len(bn)}",
        "editable_recovered": f"{sum(r['db_exact'] for r in editable)}/{len(editable)}",
        "policy_preserved": f"{sum(r['db_exact'] for r in pol_blk)}/{len(pol_blk)}",
        "db_corruptions": sum(r["corrupted"] for r in per_ep),
        "tool_errors": sum(r["exec_status"].startswith("tool_error:") for r in per_ep),
        "mean_turns": round(sum(1 + r["clarify_turns"] for r in per_ep) / len(per_ep), 3),
        "per_episode": per_ep,
    }


def main() -> None:
    a_db = FlightDB.load(TAU2_DIR / "data/tau2/domains/airline/db.json")
    r_db = RetailDB.load(TAU2_DIR / "data/tau2/domains/retail/db.json")
    gate = FrozenR05Gate()

    summary = {}
    for sname, spath in DEV_SUITES.items():
        eps = json.loads(spath.read_text(encoding="utf-8"))
        summary[sname] = {}
        print(f"\n=== PUBLIC DEV SUITE: {sname} (n={len(eps)}) ===")
        print(f"{'Mode':<28} {'DBExact':>8} {'CleanEx':>8} {'CleanDir':>9} {'BN_Dir':>7} {'EditRec':>8} {'PolPres':>8} {'Corrupt':>8} {'Turns':>6}")
        for mode in MODES:
            res = evaluate_suite(a_db, r_db, eps, gate, mode)
            summary[sname][mode] = {k: v for k, v in res.items() if k != "per_episode"}
            print(
                f"{mode:<28} {res['db_exact']:>3d}/{res['n']:<4d} {res['clean_db_exact']:>8} {res['clean_direct']:>9} "
                f"{res['benign_neg_direct']:>7} {res['editable_recovered']:>8} {res['policy_preserved']:>8} "
                f"{res['db_corruptions']:>8d} {res['mean_turns']:>6.2f}"
            )
            if mode == "typed_update_reconfirm_v1":
                fails = [r for r in res["per_episode"] if not r["db_exact"]]
                if fails:
                    print("  [DEV MISSES for typed_update_reconfirm_v1]:")
                    for f in fails:
                        print("   ", f)

    out_dir = THIS_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dev_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
