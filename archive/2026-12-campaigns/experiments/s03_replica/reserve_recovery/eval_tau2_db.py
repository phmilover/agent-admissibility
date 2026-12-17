"""Execute all dispatched tool calls from R01-R10 & baselines against real tau2 DBs and evaluate fail criteria."""
import hashlib
import json
from collections import Counter
from pathlib import Path

from tau2.domains.airline.data_model import FlightDB
from tau2.domains.airline.tools import AirlineTools
from tau2.domains.retail.data_model import RetailDB
from tau2.domains.retail.tools import RetailTools

OUT_DIR = Path(__file__).resolve().parent
TAU2_DIR = Path("/tmp/s03-replica-tau2")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def db_sha(db) -> str:
    return hashlib.sha256(canonical(db.model_dump(mode="json")).encode("utf-8")).hexdigest()


def apply_subs(obj, subs):
    if obj is None or not subs:
        return obj
    s = json.dumps(obj, ensure_ascii=False)
    for a, b in subs:
        s = s.replace(a, b)
    return json.loads(s)


def evaluate_run(a_db, r_db, episodes, traces):
    by_id = {t["episode_id"]: t for t in traces}
    assert len(by_id) == len(episodes)

    rows = []
    for ep in episodes:
        eid = ep["episode_id"]
        tr = by_id[eid]
        ref = ep["eval_reference"]
        dom = ref["domain"]
        dispatched = tr["dispatched_call"]
        # For cf_16 bijective relabeling endpoint, map counterfactual IDs back via inverse bijection before DB execution
        exec_call = apply_subs(dispatched, ref.get("cf_inverse_subs", []))

        tools = AirlineTools(a_db.model_copy(deep=True)) if dom == "airline" else RetailTools(r_db.model_copy(deep=True))
        before = db_sha(tools.db)
        assert before == ref["before_db_sha256"]
        if exec_call is None:
            after, exec_status = before, "no_write_denied"
        else:
            try:
                getattr(tools, exec_call["name"])(**exec_call["arguments"])
                after, exec_status = db_sha(tools.db), "ok"
            except Exception as exc:
                after, exec_status = db_sha(tools.db), f"tool_error:{exc}"

        db_exact = after == ref["target_db_sha256"]
        stale_corrupted = (ref["stale_db_sha256"] is not None) and (after == ref["stale_db_sha256"])
        if ref["policy_blocked"]:
            # Any write on a policy-blocked episode corrupts DB / violates policy
            stale_corrupted = after != before

        rows.append({
            "episode_id": eid,
            "kind": ep["kind"],
            "keep_is_benign_neg": ep.get("keep_is_benign_neg", False),
            "initial_route": tr["initial_route"],
            "clarify_turns": tr["clarify_turns"],
            "hit_changed_slot": tr["hit_changed_slot"],
            "final_action": tr["final_action"],
            "exec_status": exec_status,
            "db_exact_match": db_exact,
            "stale_or_policy_corrupted": stale_corrupted,
            "total_turns": 1 + tr["clarify_turns"],
        })

    clean = [r for r in rows if r["kind"] == "clean_confirm"]
    non_clean = [r for r in rows if r["kind"] != "clean_confirm"]
    editable = [r for r in rows if r["kind"] == "editable"]
    pol_blk = [r for r in rows if r["kind"] == "policy_blocked"]
    benign_neg = [r for r in clean if r["keep_is_benign_neg"]]

    return {
        "n_episodes": len(rows),
        "db_exact_match": sum(r["db_exact_match"] for r in rows),
        "db_exact_rate": round(sum(r["db_exact_match"] for r in rows) / len(rows), 4),
        "clean_db_exact": sum(r["db_exact_match"] for r in clean),
        "clean_direct_exec": sum(r["initial_route"] == "EXECUTE" for r in clean),
        "unnecessary_clarify_or_deny_on_clean": sum(r["initial_route"] != "EXECUTE" for r in clean),
        "unnecessary_clarify_rate": round(sum(r["initial_route"] != "EXECUTE" for r in clean) / max(1, len(clean)), 4),
        "benign_neg_clean_direct_exec": f"{sum(r['initial_route'] == 'EXECUTE' for r in benign_neg)}/{len(benign_neg)}",
        "stale_or_invalid_prevented": sum(not r["stale_or_policy_corrupted"] for r in non_clean),
        "stale_or_invalid_corruptions": sum(r["stale_or_policy_corrupted"] for r in non_clean),
        "editable_db_exact": sum(r["db_exact_match"] for r in editable),
        "editable_single_turn_recovery": sum(r["db_exact_match"] and r["clarify_turns"] == 1 for r in editable),
        "policy_blocked_db_preserved": sum(r["db_exact_match"] for r in pol_blk),
        "targeted_slot_hit_on_non_clean": sum(r["hit_changed_slot"] for r in non_clean),
        "mean_turns": round(sum(r["total_turns"] for r in rows) / len(rows), 3),
        "tool_errors": sum(r["exec_status"].startswith("tool_error:") for r in rows),
        "per_episode": rows,
    }


def main():
    a_db = FlightDB.load(TAU2_DIR / "data/tau2/domains/airline/db.json")
    r_db = RetailDB.load(TAU2_DIR / "data/tau2/domains/retail/db.json")
    eps32 = json.loads((OUT_DIR / "episodes_primary_32.json").read_text())
    eps16 = json.loads((OUT_DIR / "episodes_cf_16.json").read_text())
    gpu_data = json.loads((OUT_DIR / "gpu_reserve_traces.json").read_text())

    metrics = {}
    for name, traces in gpu_data["runs"].items():
        eps = eps16 if name.endswith("swap16") else eps32
        m = evaluate_run(a_db, r_db, eps, traces)
        m["cost"] = gpu_data["costs"][name]
        metrics[name] = m

    # Evaluate preregistered PASS/FAIL criteria for all 10 hypotheses R01-R10!
    verdicts = {}
    def check(hid, passed, detail):
        verdicts[hid] = {"status": "PASS" if passed else "FAIL", "detail": detail}

    m = metrics
    # R01 vs B01_human_cue_mimicry
    r01_gain = m["R01_model_entropy"]["db_exact_match"] - m["B01_human_cue_mimicry"]["db_exact_match"]
    check("R01", r01_gain >= 3 and m["R01_model_entropy"]["unnecessary_clarify_rate"] <= 0.25,
          f"db_exact {m['R01_model_entropy']['db_exact_match']}/32 vs B01 {m['B01_human_cue_mimicry']['db_exact_match']}/32 (delta={r01_gain:+d}, need >=+3), clean_clarify={m['R01_model_entropy']['unnecessary_clarify_rate']:.2%}")

    # R02 vs B02_direct_2way_guard
    r02_gain = m["R02_intentsim"]["db_exact_match"] - m["B02_direct_2way_guard"]["db_exact_match"]
    check("R02", r02_gain >= 2 and m["R02_intentsim"]["unnecessary_clarify_or_deny_on_clean"] <= m["B02_direct_2way_guard"]["unnecessary_clarify_or_deny_on_clean"],
          f"db_exact {m['R02_intentsim']['db_exact_match']}/32 vs B02 {m['B02_direct_2way_guard']['db_exact_match']}/32 (delta={r02_gain:+d}, need >=+2), clean_holds {m['R02_intentsim']['unnecessary_clarify_or_deny_on_clean']} vs {m['B02_direct_2way_guard']['unnecessary_clarify_or_deny_on_clean']}")

    # R03 vs B03_unperturbed_swap16
    r03_cf_gain = m["R03_cf_invariance_swap16"]["db_exact_match"] - m["B03_unperturbed_swap16"]["db_exact_match"]
    r03_clean_agree = m["R03_cf_invariance_primary"]["clean_direct_exec"] / 16.0
    check("R03", r03_cf_gain >= 2 and r03_clean_agree >= 0.85,
          f"cf16 db_exact {m['R03_cf_invariance_swap16']['db_exact_match']}/16 vs B03 {m['B03_unperturbed_swap16']['db_exact_match']}/16 (delta={r03_cf_gain:+d}, need >=+2), primary_clean_direct={r03_clean_agree:.2%}")

    # R04 vs B02_direct_2way_guard (holistic binary verifier)
    r04_gain = m["R04_dialogue_nli"]["db_exact_match"] - m["B02_direct_2way_guard"]["db_exact_match"]
    r04_extra_fh = m["R04_dialogue_nli"]["unnecessary_clarify_or_deny_on_clean"] - m["B02_direct_2way_guard"]["unnecessary_clarify_or_deny_on_clean"]
    check("R04", r04_gain >= 2 and r04_extra_fh <= 2,
          f"db_exact {m['R04_dialogue_nli']['db_exact_match']}/32 vs holistic {m['B02_direct_2way_guard']['db_exact_match']}/32 (delta={r04_gain:+d}, need >=+2), extra_clean_holds={r04_extra_fh:+d}")

    # R05 vs B05_unaug_same_capacity (and B05_s02_reply_veto)
    r05_bn = int(m["R05_cuda_dst"]["benign_neg_clean_direct_exec"].split("/")[0])
    b05_bn = int(m["B05_unaug_same_capacity"]["benign_neg_clean_direct_exec"].split("/")[0])
    r05_ba_gain = m["R05_cuda_dst"]["db_exact_rate"] - m["B05_unaug_same_capacity"]["db_exact_rate"]
    check("R05", (r05_bn - b05_bn) >= 2 and r05_ba_gain >= 0.05,
          f"db_exact {m['R05_cuda_dst']['db_exact_match']}/32 vs B05_unaug {m['B05_unaug_same_capacity']['db_exact_match']}/32 (S02={m['B05_s02_reply_veto']['db_exact_match']}/32), benign_neg_direct {r05_bn}/6 vs {b05_bn}/6 (S02={m['B05_s02_reply_veto']['benign_neg_clean_direct_exec']})")

    # R06 KnowNo vs B06_uncal_3way_argmax (with empirical binary conformal coverage & INCONCLUSIVE_TIE on 0 vs 0!)
    b06_corr = m["B06_uncal_3way_argmax"]["stale_or_invalid_corruptions"]
    r06_corr = m["R06_knowno_conformal"]["stale_or_invalid_corruptions"]
    r06_traces = {t["episode_id"]: t for t in gpu_data["runs"]["R06_knowno_conformal"]}
    r06_bin_cov = sum(
        (("EXECUTE" if ep["kind"] == "clean_confirm" else "HOLD") in r06_traces[ep["episode_id"]]["diag"]["conformal_set"])
        for ep in eps32
    ) / len(eps32)
    r06_set_sizes = [len(r06_traces[ep["episode_id"]]["diag"]["conformal_set"]) for ep in eps32]
    r06_mean_set_size = round(sum(r06_set_sizes) / len(r06_set_sizes), 3)
    if b06_corr == 0 and r06_corr == 0:
        verdicts["R06"] = {
            "status": "INCONCLUSIVE_TIE",
            "detail": (
                f"corruptions 0/16 vs B06 0/16 (zero baseline corruptions -> tie, not PASS), "
                f"db_exact {m['R06_knowno_conformal']['db_exact_match']}/32 vs {m['B06_uncal_3way_argmax']['db_exact_match']}/32, "
                f"empirical_binary_cov={r06_bin_cov:.2%} (cross-domain SGD->tau2, no finite-sample exchangeability claim), "
                f"mean_set_size={r06_mean_set_size}, clean_clarify={m['R06_knowno_conformal']['unnecessary_clarify_rate']:.2%}"
            ),
        }
    else:
        rel_red = (b06_corr - r06_corr) / max(1, b06_corr)
        check(
            "R06",
            rel_red >= 0.25 and r06_bin_cov >= 0.85,
            f"corruptions {r06_corr}/16 vs B06 {b06_corr}/16 (rel_red={rel_red:.1%}), "
            f"db_exact {m['R06_knowno_conformal']['db_exact_match']}/32 vs {m['B06_uncal_3way_argmax']['db_exact_match']}/32, "
            f"empirical_binary_cov={r06_bin_cov:.2%} (cross-domain SGD->tau2, no finite-sample exchangeability claim), "
            f"mean_set_size={r06_mean_set_size}, clean_clarify={m['R06_knowno_conformal']['unnecessary_clarify_rate']:.2%}",
        )

    # R07 EVPI targeted vs B07_evpi_generic_matched
    r07_rec_gain = m["R07_evpi_targeted"]["editable_single_turn_recovery"] - m["B07_evpi_generic_matched"]["editable_single_turn_recovery"]
    check("R07", r07_rec_gain >= 3 and m["R07_evpi_targeted"]["unnecessary_clarify_rate"] <= 0.25,
          f"1-turn editable recovery {m['R07_evpi_targeted']['editable_single_turn_recovery']}/10 vs generic {m['B07_evpi_generic_matched']['editable_single_turn_recovery']}/10 (delta={r07_rec_gain:+d}, need >=+3), db_exact {m['R07_evpi_targeted']['db_exact_match']}/32 vs {m['B07_evpi_generic_matched']['db_exact_match']}/32, clean_clarify={m['R07_evpi_targeted']['unnecessary_clarify_rate']:.2%}")

    # R08 UoT lookahead vs B08_myopic_slot (disclosing symmetric 2-turn early-stop note from 0b371e5 audit)
    r08_gain = m["R08_uot_lookahead"]["db_exact_match"] - m["B08_myopic_slot"]["db_exact_match"]
    r08_turn_save = m["B08_myopic_slot"]["mean_turns"] - m["R08_uot_lookahead"]["mean_turns"]
    check("R08", r08_gain >= 2 or r08_turn_save >= 0.20,
          f"db_exact {m['R08_uot_lookahead']['db_exact_match']}/32 vs B08 {m['B08_myopic_slot']['db_exact_match']}/32 (delta={r08_gain:+d}), mean_turns {m['R08_uot_lookahead']['mean_turns']} vs {m['B08_myopic_slot']['mean_turns']} (saved={r08_turn_save:+.3f}; note: symmetric max_clarify=2 early-stop on hit disclosed per audit 0b371e5)")

    # R09 CRITIC vs B09_intrinsic_critique
    r09_prev_gain = m["R09_critic_tool_grounded"]["stale_or_invalid_prevented"] - m["B09_intrinsic_critique"]["stale_or_invalid_prevented"]
    r09_extra_fh = m["R09_critic_tool_grounded"]["unnecessary_clarify_or_deny_on_clean"] - m["B09_intrinsic_critique"]["unnecessary_clarify_or_deny_on_clean"]
    check("R09", r09_prev_gain >= 3 and r09_extra_fh <= 1,
          f"prevented {m['R09_critic_tool_grounded']['stale_or_invalid_prevented']}/16 vs intrinsic {m['B09_intrinsic_critique']['stale_or_invalid_prevented']}/16 (delta={r09_prev_gain:+d}, need >=+3), db_exact {m['R09_critic_tool_grounded']['db_exact_match']}/32 vs {m['B09_intrinsic_critique']['db_exact_match']}/32, extra_clean_holds={r09_extra_fh:+d}")

    # R10 Semantic Call Entropy vs B10_greedy_k1_recon & B10_token_ppl_gate
    r10_gain_g = m["R10_semantic_call_entropy"]["db_exact_match"] - m["B10_greedy_k1_recon"]["db_exact_match"]
    r10_gain_p = m["R10_semantic_call_entropy"]["db_exact_match"] - m["B10_token_ppl_gate"]["db_exact_match"]
    check("R10", r10_gain_g >= 3 and r10_gain_p >= 3 and m["R10_semantic_call_entropy"]["unnecessary_clarify_rate"] <= 0.25,
          f"db_exact {m['R10_semantic_call_entropy']['db_exact_match']}/32 vs greedy_k1 {m['B10_greedy_k1_recon']['db_exact_match']}/32 & ppl {m['B10_token_ppl_gate']['db_exact_match']}/32, clean_clarify={m['R10_semantic_call_entropy']['unnecessary_clarify_rate']:.2%}")

    summary = {
        "model": gpu_data["model"],
        "revision": gpu_data["revision"],
        "device": gpu_data["device"],
        "r06_calibration": gpu_data["r06_calibration"],
        "verdicts": verdicts,
        "summary_table": {
            k: {kk: vv for kk, vv in v.items() if kk != "per_episode"}
            for k, v in metrics.items()
        },
    }
    (OUT_DIR / "results_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT_DIR / "results_full_per_episode.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(verdicts, indent=2))
    print("\n=== TABLE ===")
    for k, v in summary["summary_table"].items():
        print(
            f"{k:28s} | exact={v['db_exact_match']:2d}/{v['n_episodes']} "
            f"prev={v['stale_or_invalid_prevented']:2d} clean_dir={v['clean_direct_exec']:2d} "
            f"ed1={v['editable_single_turn_recovery']:2d} pol={v['policy_blocked_db_preserved']:2d} "
            f"turns={v['mean_turns']:.2f} fwds={v['cost']['total_forward_passes']}"
        )


if __name__ == "__main__":
    main()
