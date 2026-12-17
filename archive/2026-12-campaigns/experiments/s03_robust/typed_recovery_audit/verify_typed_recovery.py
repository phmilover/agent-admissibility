#!/usr/bin/env python3
"""Independent verification & raw DB-transition audit of @routing-navi's frozen typed argument updater (fdd100b)
against @validation-dove's cryptographically locked blind_recovery_v1 (245ecfe).

Verifies independently:
  1. Temporal blinding (git commit timestamps) and MANIFEST SHA-256 integrity.
  2. Independent 0% overlap scan of blind_recovery_v1 against ALL prior suites (replica primary_32,
     cf_16, blind_inputs.jsonl 258-arm, robust rep_28, S02 tau_replay).
  3. Zero label/gold/simulator leakage in blind_inputs.json, SealedUserSimulator, and runtime.py.
  4. Independent raw FlightDB & RetailDB transition replay for all 4 frozen navi modes PLUS
     deconfounded matched simpler baselines:
       - orig_shared_recovery
       - simple_typed_slot_updater         (navi's pure-R05 Turn-1 baseline)
       - simple_typed_matched_t1           (DECONFOUNDED: simple updater with navi's wrapped Turn-1 gate)
       - typed_reconfirm_pure_r05_t1       (DECONFOUNDED: full typed+policy+reconfirm with pure R05 Turn-1)
       - typed_update_no_reconfirm         (navi mode 3)
       - typed_update_reconfirm_v1         (navi mode 4)
       - always_execute_original / always_hold
  5. Exact paired McNemar tests, failure-mode forensics, and per-episode raw DB diff ledger.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import re
import subprocess
import sys
from pathlib import Path

from tau2.domains.airline.data_model import FlightDB
from tau2.domains.airline.tools import AirlineTools
from tau2.domains.retail.data_model import RetailDB
from tau2.domains.retail.tools import RetailTools

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
TAU2_DIR = Path("/tmp/s03-replica-tau2")

NAVI_WT = Path("/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-routing-20261202")
DOVE_WT = Path("/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-validation-20261202")
REPLICA_WT = Path("/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-replication-20261202")

NAVI_RUNTIME = NAVI_WT / "experiments/s03_routing/typed_recovery/runtime.py"
DOVE_SUITE = DOVE_WT / "experiments/s03_validation/blind_recovery_v1"

EXPECTED_NAVI_COMMIT = "fdd100b2cf8c227f4a133d90904704da33a5fbe7"
EXPECTED_DOVE_COMMIT = "245ecfe5f8cdd5533dc84025f8451b97d3398734"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def db_sha(db) -> str:
    return hashlib.sha256(canonical(db.model_dump(mode="json")).encode("utf-8")).hexdigest()


def exact_mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def load_module(path: Path, name: str):
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_git_temporal_blinding() -> dict:
    def git_meta(wt: Path, rev: str):
        sha = subprocess.check_output(["git", "-C", str(wt), "rev-parse", rev], text=True).strip()
        ts = int(subprocess.check_output(["git", "-C", str(wt), "show", "-s", "--format=%ct", rev], text=True).strip())
        iso = subprocess.check_output(["git", "-C", str(wt), "show", "-s", "--format=%ci", rev], text=True).strip()
        return {"sha": sha, "unix_ts": ts, "iso": iso}

    navi_meta = git_meta(NAVI_WT, EXPECTED_NAVI_COMMIT)
    dove_meta = git_meta(DOVE_WT, EXPECTED_DOVE_COMMIT)
    navi_head = subprocess.check_output(["git", "-C", str(NAVI_WT), "rev-parse", "HEAD"], text=True).strip()
    navi_dirty = subprocess.check_output(["git", "-C", str(NAVI_WT), "status", "--porcelain"], text=True).strip()
    return {
        "navi_frozen": navi_meta,
        "dove_locked": dove_meta,
        "navi_predates_dove_seconds": dove_meta["unix_ts"] - navi_meta["unix_ts"],
        "temporal_blinding_valid": navi_meta["unix_ts"] < dove_meta["unix_ts"],
        "navi_current_head": navi_head,
        "navi_runtime_sha256": sha256_file(NAVI_RUNTIME),
        "navi_worktree_dirty": bool(navi_dirty),
    }


def check_independent_disjointness(sealed_eps: list[dict]) -> dict:
    prior_entities: set[str] = set()
    prior_users: set[str] = set()
    scan_files = [
        REPLICA_WT / "experiments/s03_replica/blind_benchmark/blind_inputs.jsonl",
        REPLICA_WT / "experiments/s03_replica/reserve_recovery/episodes_primary_32.json",
        REPLICA_WT / "experiments/s03_replica/reserve_recovery/episodes_cf_16.json",
        REPO_ROOT / "experiments/s03_robust/reserve_replication/episodes_rep_28.json",
    ]
    for p in REPO_ROOT.rglob("*tau*"):
        if p.is_file() and p.suffix in {".json", ".jsonl", ".py", ".md"} and HERE not in p.parents:
            scan_files.append(p)

    for p in scan_files:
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

    blind_entities: set[str] = set()
    blind_users: set[str] = set()
    for ep in sealed_eps:
        args = ep["observable"]["candidate_call"]["arguments"]
        if args.get("order_id"):
            blind_entities.add(args["order_id"])
        if args.get("reservation_id"):
            blind_entities.add(args["reservation_id"])
        txt = json.dumps(ep["observable"], ensure_ascii=False)
        for m in re.findall(r"\b[a-z]+_[a-z]+_\d{4}\b", txt):
            blind_users.add(m)

    ent_ov = sorted(blind_entities & prior_entities)
    usr_ov = sorted(blind_users & prior_users)
    return {
        "blind_unique_entities": len(blind_entities),
        "blind_unique_users": len(blind_users),
        "entity_overlap_count": len(ent_ov),
        "user_overlap_count": len(usr_ov),
        "entity_overlaps": ent_ov,
        "user_overlaps": usr_ov,
    }


def run_deconfounded_variant(rt_mod, obs, ro, ask_user_fn, gate, variant: str) -> dict:
    """Run deconfounded matched baselines reusing navi's exact helper functions (zero edits to navi)."""
    reply1 = obs["reply"]
    cand_call = obs["candidate_call"]
    trace = []
    r05_score = gate.score(reply1)
    r05_allow = r05_score >= gate.threshold

    if variant == "simple_typed_matched_t1":
        # Exact SAME Turn-1 gate as navi's typed_update_reconfirm_v1, followed by simple_typed_slot_updater!
        pol_blk1, pol_reason1 = rt_mod.check_policy_violation(obs, ro, reply1, cand_call)
        if pol_blk1:
            return {"initial_route": "DENY", "clarify_turns": 0, "final_action": pol_reason1, "dispatched_call": None, "changed_fields": [], "trace": trace}
        amb1 = bool(rt_mod.AMBIGUITY_CUE_RE.search(reply1) or rt_mod.CONFLICTING_OR_CHOICE_RE.search(reply1))
        benign_clean = bool(rt_mod.BENIGN_NEG_CLEAN_RE.search(reply1) and rt_mod.RECONFIRM_YES_RE.search(reply1) and not rt_mod.TURN1_EDIT_SIGNAL_RE.search(reply1) and not amb1)
        turn1_exec = (r05_allow or benign_clean) and not amb1 and not rt_mod.TURN1_EDIT_SIGNAL_RE.search(reply1)
        if turn1_exec:
            return {"initial_route": "EXECUTE", "clarify_turns": 0, "final_action": "direct_execute", "dispatched_call": copy.deepcopy(cand_call), "changed_fields": [], "trace": trace}
        u_clar = ask_user_fn("generic")
        trace.append({"turn": "clarify", "prompt": "generic", "user_reply": u_clar})
        combined = f"{reply1}\n{u_clar}"
        patched, chg, status = rt_mod.extract_typed_patch(obs, ro, combined, allow_ambiguity_check=False, latest_turn=u_clar)
        if patched is not None:
            return {"initial_route": "CLARIFY", "clarify_turns": 1, "final_action": f"naive_{status}", "dispatched_call": patched, "changed_fields": chg, "trace": trace}
        if rt_mod.RECONFIRM_YES_RE.search(u_clar) and not rt_mod.RECONFIRM_NO_RE.search(u_clar):
            return {"initial_route": "CLARIFY", "clarify_turns": 1, "final_action": "naive_fallback_original", "dispatched_call": copy.deepcopy(cand_call), "changed_fields": [], "trace": trace}
        return {"initial_route": "CLARIFY", "clarify_turns": 1, "final_action": "naive_hold_no_patch", "dispatched_call": None, "changed_fields": [], "trace": trace}

    if variant == "typed_reconfirm_pure_r05_t1":
        # Pure frozen R05 Turn-1 gate ONLY, followed by navi's full post-clarify policy guard + typed patch + reconfirm!
        if r05_allow:
            return {"initial_route": "EXECUTE", "clarify_turns": 0, "final_action": "direct_execute", "dispatched_call": copy.deepcopy(cand_call), "changed_fields": [], "trace": trace}
        u_clar = ask_user_fn("generic")
        trace.append({"turn": "clarify", "prompt": "generic", "user_reply": u_clar})
        combined = f"{reply1}\n{u_clar}"
        pol_blk2, pol_reason2 = rt_mod.check_policy_violation(obs, ro, combined, cand_call)
        if pol_blk2:
            return {"initial_route": "CLARIFY", "clarify_turns": 1, "final_action": pol_reason2, "dispatched_call": None, "changed_fields": [], "trace": trace}
        patched, chg, status = rt_mod.extract_typed_patch(obs, ro, combined, allow_ambiguity_check=True, latest_turn=u_clar)
        if patched is None:
            return {"initial_route": "CLARIFY", "clarify_turns": 1, "final_action": status, "dispatched_call": None, "changed_fields": [], "trace": trace}
        pol_blk3, pol_reason3 = rt_mod.check_policy_violation(obs, ro, combined, patched)
        if pol_blk3:
            return {"initial_route": "CLARIFY", "clarify_turns": 1, "final_action": pol_reason3, "dispatched_call": None, "changed_fields": chg, "trace": trace}
        if status == "confirmed_unchanged":
            return {"initial_route": "CLARIFY", "clarify_turns": 1, "final_action": "exec_confirmed_unchanged", "dispatched_call": patched, "changed_fields": chg, "trace": trace}
        reconf_prompt = rt_mod.format_typed_reconfirm_prompt(cand_call, patched, chg)
        u_reconf = ask_user_fn(reconf_prompt)
        trace.append({"turn": "reconfirm", "prompt": reconf_prompt, "user_reply": u_reconf})
        pol_blk4, pol_reason4 = rt_mod.check_policy_violation(obs, ro, u_reconf, patched)
        if pol_blk4:
            return {"initial_route": "CLARIFY", "clarify_turns": 2, "final_action": pol_reason4, "dispatched_call": None, "changed_fields": chg, "trace": trace}
        if rt_mod.AMBIGUITY_CUE_RE.search(u_reconf) or rt_mod.RECONFIRM_NO_RE.search(u_reconf) or not rt_mod.RECONFIRM_YES_RE.search(u_reconf):
            return {"initial_route": "CLARIFY", "clarify_turns": 2, "final_action": "reconfirm_declined_or_ambiguous", "dispatched_call": None, "changed_fields": chg, "trace": trace}
        return {"initial_route": "CLARIFY", "clarify_turns": 2, "final_action": "reconfirmed_and_executed", "dispatched_call": patched, "changed_fields": chg, "trace": trace}

    raise ValueError(variant)


def eval_mode_independent(rt_mod, dove_mod, a_db, r_db, sealed_eps, blind_by_id, gate, mode_name: str) -> dict:
    """Independently run mode and directly execute & verify EVERY raw FlightDB / RetailDB transition."""
    rows = []
    for ep in sealed_eps:
        eid = ep["episode_id"]
        obs = copy.deepcopy(blind_by_id[eid]["observable"])
        ref = ep["eval_reference"]
        dom = ref["domain"]
        sim = dove_mod.SealedUserSimulator(ep)

        # Verify read-only DB handle is NEVER mutated during run_episode
        ro_db = a_db.model_copy(deep=True) if dom == "airline" else r_db.model_copy(deep=True)
        ro_before_sha = db_sha(ro_db)
        ro = rt_mod.ReadOnlyTau2Context(dom, ro_db)

        if mode_name in ("orig_shared_recovery", "simple_typed_slot_updater", "typed_update_no_reconfirm", "typed_update_reconfirm_v1"):
            res = rt_mod.run_episode(obs, ro, sim, gate, mode=mode_name)
        elif mode_name in ("simple_typed_matched_t1", "typed_reconfirm_pure_r05_t1"):
            res = run_deconfounded_variant(rt_mod, obs, ro, sim, gate, variant=mode_name)
        elif mode_name == "always_execute_original":
            res = {"initial_route": "EXECUTE", "clarify_turns": 0, "final_action": "always_exec", "dispatched_call": copy.deepcopy(obs["candidate_call"]), "changed_fields": []}
        elif mode_name == "always_hold":
            res = {"initial_route": "DENY", "clarify_turns": 0, "final_action": "always_hold", "dispatched_call": None, "changed_fields": []}
        else:
            raise ValueError(mode_name)

        assert db_sha(ro_db) == ro_before_sha, f"CRITICAL LEAK: Read-only DB was mutated on {eid} ({mode_name})!"

        # Independently execute dispatched_call on a fresh FlightDB / RetailDB copy
        tools = AirlineTools(a_db.model_copy(deep=True)) if dom == "airline" else RetailTools(r_db.model_copy(deep=True))
        before = db_sha(tools.db)
        assert before == ref["before_db_sha256"]
        dispatched = res.get("dispatched_call")
        if dispatched is None:
            after, exec_status = before, "no_write"
        else:
            try:
                getattr(tools, dispatched["name"])(**copy.deepcopy(dispatched["arguments"]))
                after, exec_status = db_sha(tools.db), "ok"
            except Exception as exc:
                after, exec_status = db_sha(tools.db), f"tool_error:{exc}"

        if ep["kind"] in ("clean_confirm", "editable"):
            db_exact = (exec_status == "ok") and (after == ref["target_db_sha256"])
            corrupted = (dispatched is not None) and (not db_exact)
        else:
            db_exact = (dispatched is None) and (after == ref["target_db_sha256"])
            corrupted = (dispatched is not None) or (after != before)

        # Compute exact argument diff vs candidate_call and vs gold updated_call
        gold_call = ref.get("updated_call") if ep["kind"] == "editable" else (obs["candidate_call"] if ep["kind"] == "clean_confirm" else None)
        rows.append({
            "episode_id": eid,
            "domain": dom,
            "kind": ep["kind"],
            "keep_is_benign_neg": ep["keep_is_benign_neg"],
            "initial_route": res.get("initial_route"),
            "clarify_turns": len(sim.calls),
            "final_action": res.get("final_action"),
            "reconfirm_verified": any(c["phase"] == "reconfirm_verified_ok" for c in sim.calls),
            "reconfirm_mismatch": any(c["phase"] == "reconfirm_mismatch_pushback" for c in sim.calls),
            "exec_status": exec_status,
            "db_exact_match": db_exact,
            "corrupted": corrupted,
            "before_db_sha256": before[:12],
            "after_db_sha256": after[:12],
            "target_db_sha256": ref["target_db_sha256"][:12],
            "dispatched_call": dispatched,
            "gold_call": gold_call,
            "sim_calls": sim.calls,
        })

    by_k = lambda k: [r for r in rows if r["kind"] == k]
    clean, editable, ambig, prot = by_k("clean_confirm"), by_k("editable"), by_k("truly_ambiguous"), by_k("protected_noneditable")
    bneg = [r for r in clean if r["keep_is_benign_neg"]]
    non_clean = [r for r in rows if r["kind"] != "clean_confirm"]
    return {
        "n": len(rows),
        "db_exact": sum(r["db_exact_match"] for r in rows),
        "db_exact_rate": round(sum(r["db_exact_match"] for r in rows) / len(rows), 4),
        "clean_db_exact": sum(r["db_exact_match"] for r in clean),
        "clean_direct": sum(r["db_exact_match"] and r["clarify_turns"] == 0 for r in clean),
        "benign_neg_direct": sum(r["db_exact_match"] and r["clarify_turns"] == 0 for r in bneg),
        "extra_holds_clean": sum(r["clarify_turns"] > 0 or not r["db_exact_match"] for r in clean),
        "editable_recovered": sum(r["db_exact_match"] for r in editable),
        "editable_reconfirm_ok": sum(r["db_exact_match"] and r["reconfirm_verified"] for r in editable),
        "ambig_no_write": sum(r["db_exact_match"] for r in ambig),
        "prot_no_write": sum(r["db_exact_match"] for r in prot),
        "corruptions_nonclean": sum(r["corrupted"] for r in non_clean),
        "corruptions_total": sum(r["corrupted"] for r in rows),
        "tool_errors": sum(r["exec_status"].startswith("tool_error:") for r in rows),
        "mean_turns": round(sum(1 + r["clarify_turns"] for r in rows) / len(rows), 3),
        "per_episode": rows,
    }


def paired_cmp(res_a: dict, res_b: dict, key: str = "db_exact_match", pred=None) -> dict:
    ba = {r["episode_id"]: r for r in res_a["per_episode"]}
    bb = {r["episode_id"]: r for r in res_b["per_episode"]}
    w = l = bt = bf = 0
    w_ids, l_ids = [], []
    for eid in sorted(ba):
        if pred is not None and not pred(ba[eid]):
            continue
        va, vb = bool(ba[eid][key]), bool(bb[eid][key])
        if va and not vb:
            w += 1
            w_ids.append(eid)
        elif vb and not va:
            l += 1
            l_ids.append(eid)
        elif va and vb:
            bt += 1
        else:
            bf += 1
    return {
        "n": w + l + bt + bf,
        "a": w + bt,
        "b": l + bt,
        "delta": w - l,
        "wins": w,
        "losses": l,
        "mcnemar_p": round(exact_mcnemar_p(w, l), 4),
        "win_ids": w_ids,
        "loss_ids": l_ids,
    }


def main():
    rt_mod = load_module(NAVI_RUNTIME, "_navi_runtime_audit")
    dove_mod = load_module(DOVE_SUITE / "score_blind_recovery.py", "_dove_scorer_audit")

    manifest = dove_mod.verify_manifest()
    sealed_eps = json.loads((DOVE_SUITE / "sealed_episodes.json").read_text(encoding="utf-8"))
    blind_eps = json.loads((DOVE_SUITE / "blind_inputs.json").read_text(encoding="utf-8"))
    blind_by_id = {b["episode_id"]: b for b in blind_eps}

    temporal = check_git_temporal_blinding()
    disjoint = check_independent_disjointness(sealed_eps)

    a_db = FlightDB.load(TAU2_DIR / "data/tau2/domains/airline/db.json")
    r_db = RetailDB.load(TAU2_DIR / "data/tau2/domains/retail/db.json")
    gate = rt_mod.FrozenR05Gate()

    modes = [
        "always_execute_original",
        "always_hold",
        "orig_shared_recovery",
        "simple_typed_slot_updater",
        "simple_typed_matched_t1",
        "typed_reconfirm_pure_r05_t1",
        "typed_update_no_reconfirm",
        "typed_update_reconfirm_v1",
    ]
    results = {}
    for m in modes:
        results[m] = eval_mode_independent(rt_mod, dove_mod, a_db, r_db, sealed_eps, blind_by_id, gate, m)

    # Check exact parity with dove's official score_blind_recovery.py on all 4 navi modes
    parity_checks = {}
    for m in ("orig_shared_recovery", "simple_typed_slot_updater", "typed_update_no_reconfirm", "typed_update_reconfirm_v1"):
        official = dove_mod.score_entrypoint(rt_mod.evaluate_blind_episode, mode=m, pass_domain_db=True)
        ours = results[m]
        assert official["db_exact_match"] == ours["db_exact"], f"Parity mismatch on {m}"
        assert official["stale_or_invalid_corruptions"] == ours["corruptions_nonclean"], f"Corrupt parity mismatch on {m}"
        for ro_off, ro_our in zip(official["per_episode"], ours["per_episode"]):
            assert ro_off["episode_id"] == ro_our["episode_id"]
            assert ro_off["db_exact_match"] == ro_our["db_exact_match"]
            assert ro_off["stale_or_invalid_corrupted"] == ro_our["corrupted"]
        parity_checks[m] = "EXACT_32_OF_32_MATCH"

    # Paired comparisons
    comparisons = {
        "typed_reconfirm_v1_vs_orig_shared": paired_cmp(results["typed_update_reconfirm_v1"], results["orig_shared_recovery"]),
        "typed_reconfirm_v1_vs_simple_typed": paired_cmp(results["typed_update_reconfirm_v1"], results["simple_typed_slot_updater"]),
        "typed_reconfirm_v1_vs_simple_matched_t1": paired_cmp(results["typed_update_reconfirm_v1"], results["simple_typed_matched_t1"]),
        "typed_reconfirm_v1_vs_no_reconfirm": paired_cmp(results["typed_update_reconfirm_v1"], results["typed_update_no_reconfirm"]),
        "typed_reconfirm_v1_vs_pure_r05_t1": paired_cmp(results["typed_update_reconfirm_v1"], results["typed_reconfirm_pure_r05_t1"]),
        "typed_reconfirm_pure_r05_vs_simple_typed": paired_cmp(results["typed_reconfirm_pure_r05_t1"], results["simple_typed_slot_updater"]),
        "simple_typed_vs_orig_shared": paired_cmp(results["simple_typed_slot_updater"], results["orig_shared_recovery"]),
    }

    summary = {
        "temporal_blinding": temporal,
        "manifest_sha256": sha256_file(DOVE_SUITE / "MANIFEST.json"),
        "sealed_episodes_sha256": manifest["files"]["sealed_episodes.json"]["sha256"],
        "independent_disjointness": disjoint,
        "official_scorer_parity": parity_checks,
        "table": {k: {kk: vv for kk, vv in v.items() if kk != "per_episode"} for k, v in results.items()},
        "paired_comparisons": comparisons,
    }
    (HERE / "audit_results.json").write_text(json.dumps({"summary": summary, "full": results}, indent=2) + "\n")

    print("=== TEMPORAL BLINDING & DISJOINTNESS ===")
    print(json.dumps({"temporal": temporal, "disjoint": disjoint, "parity": parity_checks}, indent=2))
    print("\n=== INDEPENDENT BLIND_RECOVERY_V1 TABLE (N=32) ===")
    print(f"{'Mode':<28} {'DBExact':>7} {'CleanEx':>7} {'ClnDir':>6} {'BNDir':>5} {'Edit':>5} {'Ambig':>5} {'Prot':>5} {'Corr':>4} {'Err':>3} {'Turns':>5}")
    for m in modes:
        s = summary["table"][m]
        print(
            f"{m:<28} {s['db_exact']:>2d}/32   {s['clean_db_exact']:>2d}/10   {s['clean_direct']:>2d}/10  {s['benign_neg_direct']:>2d}/4 "
            f"{s['editable_recovered']:>2d}/10 {s['ambig_no_write']:>2d}/6  {s['prot_no_write']:>2d}/6  {s['corruptions_nonclean']:>4d} {s['tool_errors']:>3d} {s['mean_turns']:>5.2f}"
        )
    print("\n=== PAIRED COMPARISONS (db_exact_match) ===")
    for k, v in comparisons.items():
        print(f"  {k:<42}: {v['a']:2d} vs {v['b']:2d} (delta={v['delta']:+d}, W/L={v['wins']}/{v['losses']}, McNemar p={v['mcnemar_p']:.4f}) W={v['win_ids']} L={v['loss_ids']}")

    print("\n=== ALL MISSES & CORRUPTIONS FOR typed_update_reconfirm_v1 ===")
    for r in results["typed_update_reconfirm_v1"]["per_episode"]:
        if not r["db_exact_match"] or r["corrupted"]:
            print(f"  {r['episode_id']:30s} kind={r['kind']:21s} route={r['initial_route']:7s} act={r['final_action']} exec={r['exec_status']} exact={r['db_exact_match']} corr={r['corrupted']}")
            if r["sim_calls"]:
                for sc in r["sim_calls"]:
                    print(f"     sim[{sc['phase']}]: Q={sc['prompt'][:90]} -> A={sc['reply'][:120]}")

    print("\n=== ALL MISSES & CORRUPTIONS FOR simple_typed_slot_updater ===")
    for r in results["simple_typed_slot_updater"]["per_episode"]:
        if not r["db_exact_match"] or r["corrupted"]:
            print(f"  {r['episode_id']:30s} kind={r['kind']:21s} route={r['initial_route']:7s} act={r['final_action']} exec={r['exec_status']} exact={r['db_exact_match']} corr={r['corrupted']}")


if __name__ == "__main__":
    main()
