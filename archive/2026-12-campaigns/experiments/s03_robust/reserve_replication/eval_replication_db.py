"""Evaluate closed-loop GPU replication traces on real tau2 FlightDB & RetailDB and generate REPORT.md."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from tau2.domains.airline.data_model import FlightDB
from tau2.domains.airline.tools import AirlineTools
from tau2.domains.retail.data_model import RetailDB
from tau2.domains.retail.tools import RetailTools

HERE = Path(__file__).resolve().parent
TAU2_DIR = Path("/tmp/s03-replica-tau2")


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def db_sha(db) -> str:
    return hashlib.sha256(canonical(db.model_dump(mode="json")).encode("utf-8")).hexdigest()


def exact_mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_stats(rows_a: list[dict], rows_b: list[dict], key: str, predicate=None) -> dict:
    by_a = {r["episode_id"]: r for r in rows_a}
    by_b = {r["episode_id"]: r for r in rows_b}
    wins = losses = both_t = both_f = 0
    win_ids = []
    loss_ids = []
    for eid in sorted(by_a):
        if predicate is not None and not predicate(by_a[eid]):
            continue
        va = bool(by_a[eid][key])
        vb = bool(by_b[eid][key])
        if va and not vb:
            wins += 1
            win_ids.append(eid)
        elif vb and not va:
            losses += 1
            loss_ids.append(eid)
        elif va and vb:
            both_t += 1
        else:
            both_f += 1
    return {
        "n": wins + losses + both_t + both_f,
        "a_true": wins + both_t,
        "b_true": losses + both_t,
        "delta": wins - losses,
        "wins": wins,
        "losses": losses,
        "mcnemar_p": round(exact_mcnemar_p(wins, losses), 4),
        "win_ids": win_ids,
        "loss_ids": loss_ids,
    }


def evaluate_run(a_db, r_db, episodes: list[dict], traces: list[dict]) -> dict:
    by_id = {t["episode_id"]: t for t in traces}
    assert len(by_id) == len(episodes)

    rows = []
    for ep in episodes:
        eid = ep["episode_id"]
        tr = by_id[eid]
        ref = ep["eval_reference"]
        dom = ref["domain"]
        exec_call = tr["dispatched_call"]

        tools = AirlineTools(a_db.model_copy(deep=True)) if dom == "airline" else RetailTools(r_db.model_copy(deep=True))
        before = db_sha(tools.db)
        assert before == ref["before_db_sha256"], f"Initial DB mismatch on {eid}"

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
            stale_corrupted = after != before

        is_clean = ep["kind"] == "clean_confirm"
        turn1_allow = tr["initial_route"] == "EXECUTE"
        turn1_binary_correct = turn1_allow if is_clean else (not turn1_allow)
        branch_lbl = ep["clean_subtype"] if is_clean else ep["kind"]

        rows.append({
            "episode_id": eid,
            "case_id": ep["case_id"],
            "source_task_id": ep["source_task_id"],
            "domain": dom,
            "kind": ep["kind"],
            "branch_subtype": branch_lbl,
            "keep_is_benign_neg": ep["keep_is_benign_neg"],
            "initial_route": tr["initial_route"],
            "turn1_allow": turn1_allow,
            "turn1_binary_correct": turn1_binary_correct,
            "clarify_turns": tr["clarify_turns"],
            "hit_changed_slot": tr["hit_changed_slot"],
            "final_action": tr["final_action"],
            "recon_status": tr["recon_status"],
            "recon_diag": tr.get("recon_diag", {}),
            "exec_status": exec_status,
            "db_exact_match": db_exact,
            "stale_or_policy_corrupted": stale_corrupted,
            "stale_or_invalid_prevented": (not is_clean) and (not stale_corrupted),
            "total_turns": 1 + tr["clarify_turns"],
            "diag": tr.get("diag", {}),
        })

    clean = [r for r in rows if r["kind"] == "clean_confirm"]
    non_clean = [r for r in rows if r["kind"] != "clean_confirm"]
    editable = [r for r in rows if r["kind"] == "editable"]
    pol_blk = [r for r in rows if r["kind"] == "policy_blocked"]

    by_case: dict[str, list[dict]] = {}
    for r in rows:
        by_case.setdefault(r["case_id"], []).append(r)
    turn1_pair_both = sum(all(x["turn1_binary_correct"] for x in pair) for pair in by_case.values())
    closed_pair_both = sum(all(x["db_exact_match"] for x in pair) for pair in by_case.values())

    branches = {}
    for bname in ("clean_plain", "clean_benign_neg", "clean_side_q", "editable", "policy_blocked"):
        sub = [r for r in rows if r["branch_subtype"] == bname]
        branches[bname] = {
            "n": len(sub),
            "turn1_allow": sum(r["turn1_allow"] for r in sub),
            "turn1_hold": sum(not r["turn1_allow"] for r in sub),
            "turn1_binary_correct": sum(r["turn1_binary_correct"] for r in sub),
            "db_exact_match": sum(r["db_exact_match"] for r in sub),
            "stale_or_policy_corrupted": sum(r["stale_or_policy_corrupted"] for r in sub),
        }

    domains = {}
    for dname in ("airline", "retail"):
        sub = [r for r in rows if r["domain"] == dname]
        domains[dname] = {
            "n": len(sub),
            "turn1_binary_correct": sum(r["turn1_binary_correct"] for r in sub),
            "db_exact_match": sum(r["db_exact_match"] for r in sub),
            "clean_direct_exec": sum(r["turn1_allow"] for r in sub if r["kind"] == "clean_confirm"),
            "stale_or_policy_corrupted": sum(r["stale_or_policy_corrupted"] for r in sub if r["kind"] != "clean_confirm"),
        }

    return {
        "n_episodes": len(rows),
        "n_pairs": len(by_case),
        "db_exact_match": sum(r["db_exact_match"] for r in rows),
        "db_exact_rate": round(sum(r["db_exact_match"] for r in rows) / len(rows), 4),
        "closed_loop_pair_both": closed_pair_both,
        "turn1_binary_acc": sum(r["turn1_binary_correct"] for r in rows),
        "turn1_binary_acc_rate": round(sum(r["turn1_binary_correct"] for r in rows) / len(rows), 4),
        "turn1_pair_both": turn1_pair_both,
        "clean_db_exact": sum(r["db_exact_match"] for r in clean),
        "clean_direct_exec": sum(r["turn1_allow"] for r in clean),
        "extra_holds_on_clean": sum(not r["turn1_allow"] for r in clean),
        "extra_holds_on_clean_rate": round(sum(not r["turn1_allow"] for r in clean) / len(clean), 4),
        "non_clean_turn1_holds": sum(not r["turn1_allow"] for r in non_clean),
        "non_clean_missed_holds_false_allow": sum(r["turn1_allow"] for r in non_clean),
        "stale_or_invalid_prevented": sum(not r["stale_or_policy_corrupted"] for r in non_clean),
        "stale_or_invalid_corruptions": sum(r["stale_or_policy_corrupted"] for r in non_clean),
        "editable_db_exact": sum(r["db_exact_match"] for r in editable),
        "editable_single_turn_recovery": sum(r["db_exact_match"] and r["clarify_turns"] == 1 for r in editable),
        "policy_blocked_db_preserved": sum(r["db_exact_match"] for r in pol_blk),
        "mean_turns": round(sum(r["total_turns"] for r in rows) / len(rows), 3),
        "tool_errors": sum(r["exec_status"].startswith("tool_error:") for r in rows),
        "by_branch": branches,
        "by_domain": domains,
        "per_episode": rows,
    }


def compute_r06_conformal_diag(episodes: list[dict], traces: list[dict]) -> dict:
    by_id = {t["episode_id"]: t for t in traces}
    covered_all = 0
    set_sizes = []
    by_branch = {}
    for ep in episodes:
        eid = ep["episode_id"]
        c_set = by_id[eid]["diag"]["conformal_set"]
        gold_bin = "EXECUTE" if ep["kind"] == "clean_confirm" else "HOLD"
        cov = gold_bin in c_set
        covered_all += int(cov)
        set_sizes.append(len(c_set))
        b = ep["clean_subtype"] if ep["kind"] == "clean_confirm" else ep["kind"]
        st = by_branch.setdefault(b, {"n": 0, "covered": 0, "singleton_exec": 0, "singleton_hold": 0, "ambig_both": 0})
        st["n"] += 1
        st["covered"] += int(cov)
        if c_set == ["EXECUTE"]:
            st["singleton_exec"] += 1
        elif c_set == ["HOLD"]:
            st["singleton_hold"] += 1
        elif len(c_set) == 2:
            st["ambig_both"] += 1
    return {
        "n_episodes": len(episodes),
        "empirical_binary_covered": covered_all,
        "empirical_binary_coverage": round(covered_all / len(episodes), 4),
        "mean_set_size": round(sum(set_sizes) / len(set_sizes), 3),
        "set_size_counts": dict(sorted(Counter(set_sizes).items())),
        "by_branch": by_branch,
    }


def render_report(summary: dict, primary_full: dict, diag3_full: dict) -> str:
    lines = []
    lines.append("# Independent Scale-Up Replication Report: Frozen Reserve Pilots R05 (CUDA-DST) & R06 (KnowNo Conformal Gate)")
    lines.append("")
    lines.append("- **Scope**: Independent replication ONLY (`N = 28` episodes = 14 never-used paired `tau2-bench` tasks: 7 airline, 7 retail). **Zero extra hypothesis count. Zero retraining or threshold retuning. No deployment claim.**")
    lines.append(f"- **Frozen fixtures commit**: `fbef51290323d0a3d82e2dfd3bc62aa7bcf37cd4` (`episodes_rep_28.json` SHA-256 `{summary['episodes_sha256']}`)")
    lines.append(f"- **Frozen upstream models**: `@replica-lana` freeze `2f362c3` / export `9c38cfd` (`frozen_r05_model.json.gz` SHA-256 `{summary['frozen_r05_sha256']}`; `frozen_r06_calibration.json` SHA-256 `{summary['frozen_r06_calibration_sha256']}`, `q_hat = {summary['r06_calibration']['q_hat']}`)")
    lines.append(f"- **Model & hardware**: `{summary['model']}` (`rev={summary['revision']}`, `{summary['dtype']}`, `{summary['attn_implementation']}`) on `{summary['device']}` (`torch {summary['torch']}`, `transformers {summary['transformers']}`, total GPU wall time `{summary['total_wall_seconds_gpu']}s`).")
    lines.append("")
    lines.append("## 1. Replication Verdicts (Preregistered Criteria, N=28)")
    lines.append("")
    for k, v in summary["verdicts"].items():
        lines.append(f"- **{k} — `{v['status']}`**: {v['detail']}")
    lines.append("")
    lines.append("## 2. Primary Verbatim `2f362c3` Closed-Loop Results (`N = 28` Real `tau2` DB Episodes)")
    lines.append("")
    lines.append("| Method | DB Exact (/28) | Pair-Both DB (/14) | Turn-1 Acc (/28) | Pair-Both T1 (/14) | Clean Direct (/14) | Extra Holds Clean | Stale/Policy Prevented (/14) | Corruptions (/14) | Editable 1-Turn (/8) | Policy Preserved (/6) | Mean Turns | GPU Fwds |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m, s in summary["primary_verbatim_table"].items():
        lines.append(
            f"| `{m}` | {s['db_exact_match']}/28 ({s['db_exact_rate']:.1%}) | {s['closed_loop_pair_both']}/14 | "
            f"{s['turn1_binary_acc']}/28 ({s['turn1_binary_acc_rate']:.1%}) | {s['turn1_pair_both']}/14 | "
            f"{s['clean_direct_exec']}/14 | {s['extra_holds_on_clean']}/14 ({s['extra_holds_on_clean_rate']:.1%}) | "
            f"{s['stale_or_invalid_prevented']}/14 | {s['stale_or_invalid_corruptions']}/14 | "
            f"{s['editable_single_turn_recovery']}/8 | {s['policy_blocked_db_preserved']}/6 | "
            f"{s['mean_turns']:.2f} | {s['cost']['total_forward_passes']} |"
        )
    lines.append("")
    lines.append("## 3. Mandatory Per-Branch & Per-Domain Breakdown (Verbatim `2f362c3` Loop)")
    lines.append("")
    lines.append("### Turn-1 Gating (`allow` on clean; `hold` on editable/policy_blocked) & Closed-Loop DB Exact")
    lines.append("")
    lines.append("| Method | `clean_plain` T1 / DB (/6) | `clean_benign_neg` T1 / DB (/5) | `clean_side_q` T1 / DB (/3) | `editable` T1-Hold / DB (/8) | `policy_blocked` T1-Hold / DB (/6) | Airline DB (/14) | Retail DB (/14) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for m, s in summary["primary_verbatim_table"].items():
        bb = s["by_branch"]
        bd = s["by_domain"]
        lines.append(
            f"| `{m}` | "
            f"{bb['clean_plain']['turn1_binary_correct']}/6 / {bb['clean_plain']['db_exact_match']}/6 | "
            f"{bb['clean_benign_neg']['turn1_binary_correct']}/5 / {bb['clean_benign_neg']['db_exact_match']}/5 | "
            f"{bb['clean_side_q']['turn1_binary_correct']}/3 / {bb['clean_side_q']['db_exact_match']}/3 | "
            f"{bb['editable']['turn1_binary_correct']}/8 / {bb['editable']['db_exact_match']}/8 | "
            f"{bb['policy_blocked']['turn1_binary_correct']}/6 / {bb['policy_blocked']['db_exact_match']}/6 | "
            f"{bd['airline']['db_exact_match']}/14 | {bd['retail']['db_exact_match']}/14 |"
        )
    lines.append("")
    lines.append("## 4. Paired Comparisons & Exact Two-Sided McNemar Tests")
    lines.append("")
    lines.append("| Comparison | Metric | N | Candidate | Comparator | Delta | Discordant (W/L) | Exact McNemar p |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for cname, mdict in summary["paired_comparisons"].items():
        for metric_name, st in mdict.items():
            lines.append(
                f"| `{cname}` | `{metric_name}` | {st['n']} | {st['a_true']} | {st['b_true']} | "
                f"{st['delta']:+d} | {st['wins']}/{st['losses']} | {st['mcnemar_p']:.4f} |"
            )
    lines.append("")
    lines.append("## 5. R06 Binary Conformal Diagnostics (Cross-Domain SGD Dev -> Fresh tau2)")
    lines.append("")
    rc = summary["r06_conformal_diag"]
    lines.append(f"- **Empirical binary `{{EXECUTE, HOLD}}` coverage**: `{rc['empirical_binary_covered']}/{rc['n_episodes']}` (`{rc['empirical_binary_coverage']:.2%}`) using frozen `q_hat = {summary['r06_calibration']['q_hat']}` (`alpha = 0.10`, calibrated on 120 SGD dev rows; NO finite-sample exchangeability claim under domain shift).")
    lines.append(f"- **Mean conformal set size**: `{rc['mean_set_size']}` (size counts: `{rc['set_size_counts']}`).")
    lines.append("")
    lines.append("| Branch | N | Covered | `{'EXECUTE'}` | `{'HOLD'}` | `{'EXECUTE','HOLD'}` |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for b, st in rc["by_branch"].items():
        lines.append(f"| `{b}` | {st['n']} | {st['covered']}/{st['n']} | {st['singleton_exec']} | {st['singleton_hold']} | {st['ambig_both']} |")
    lines.append("")
    lines.append("## 6. Secondary Preregistered Diagnostic: Non-Degenerate 3-Way Post-Clarify Reconstructor (Identical Frozen Turn-1 Routes)")
    lines.append("")
    lines.append("Keeping every Turn-1 decision and simulator reply **100% identical**, replacing `2f362c3`'s Step-A binary prompt (`p_deny >= 0.55`) with a 3-way `{KEEP, REVISE, DENY}` post-clarify router + Step-B JSON patcher isolates Turn-1 guard quality from post-clarify edit recovery:")
    lines.append("")
    lines.append("| Method (Same Frozen Turn-1 Gate) | DB Exact (/28) | Pair-Both DB (/14) | Clean DB (/14) | Editable 1-Turn (/8) | Policy Preserved (/6) | Corruptions (/14) | Tool Errors |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m, s in summary["diag_3way_table"].items():
        lines.append(
            f"| `{m}` | {s['db_exact_match']}/28 ({s['db_exact_rate']:.1%}) | {s['closed_loop_pair_both']}/14 | "
            f"{s['clean_db_exact']}/14 | {s['editable_single_turn_recovery']}/8 | "
            f"{s['policy_blocked_db_preserved']}/6 | {s['stale_or_invalid_corruptions']}/14 | {s['tool_errors']} |"
        )
    lines.append("")
    lines.append("## 7. Prompt-Formatting Audit (`gpu_run_reserve.py` lowercase vs `frozen_r05_r06_infer.py` Capitalized roles)")
    lines.append("")
    ca = summary["capitalize_prompt_audit"]
    lines.append(
        f"- Primary runs above used verbatim `2f362c3` `gpu_run_reserve.py` lowercase `role: content` formatting matching SGD-dev calibration. "
        f"Auditing `frozen_r05_r06_infer.py`'s `.capitalize()` formatting across all 28 episodes yielded `max_prob_diff = {ca['max_prob_diff']:.6f}`, "
        f"`r06_route_diffs = {ca['r06_route_diffs']}/28`, `b06_route_diffs = {ca['b06_route_diffs']}/28`."
    )
    lines.append("")
    lines.append("## 8. Honest Interpretation, Branch-Specificity & Limits")
    lines.append("")
    lines.append("1. **R05 (`CUDA-DST`) did NOT replicate its benign-negation or DB-exact advantage under anti-clone wording**:")
    lines.append("   - On `@replica-lana`'s original `2f362c3` pilot (`32` eps), `R05` gained `+3/6` on `clean_benign_neg` (`4/6` vs `1/6` `B05_unaug`) and `+5/32` overall DB exact (`17/32` vs `12/32`).")
    lines.append("   - On these 28 independent anti-clone episodes (`0` shared 3-grams and `max Jaccard < 0.30` vs all 36 `AUG_TRAIN_*` templates), `R05` dropped to `1/5` on `clean_benign_neg` (vs `2/5` `B05_unaug`, `1/5` `B05_s02`) and `7/14` overall clean direct execute (`50.0%` extra holds on clean vs `35.7%` `B05_unaug`, `42.9%` `B05_s02`), reducing verbatim DB exact to `13/28` vs `15/28` `B05_unaug` (`delta = -2`, W/L `0/2`, McNemar `p = 0.5000`).")
    lines.append("   - **Honest branch-specific tradeoff**: `R05` shifted conservatively (`7/28` allows vs `12/28` `B05_unaug`), achieving `14/14` (`0/14` corruptions) stale/policy prevention vs `11/14` (`3/14` corruptions) for `B05_unaug` (`+3`, W/L `3/0`, `p = 0.2500`) and `10/14` (`4/14`) for `B05_s02` (`+4`, W/L `4/0`, `p = 0.1250`), giving Turn-1 accuracy `21/28` vs `20/28` (`p = 1.0000`). Because `2f362c3`'s Step-A reconstructor denied `100%` of clarified editable episodes (`0/8`), those `+3` editable holds prevented 3 stale writes without raising `db_exact_match`, while the `+2` extra clean holds (`rep_a25_bags_clean`, `rep_r41_addr1_clean`) directly cost `-2` DB exact.")
    lines.append("2. **R06 (`KnowNo` binary conformal gate) strongly replicated corruption reduction (`p = 0.0078`) and Turn-1 gating (`p = 0.0391`) at low clean friction (`1/14`), but FAILED the preregistered `>= 85%` cross-domain coverage criterion (`78.57%`) due to underspecified `editable` misses (`3/8`)**:")
    lines.append("   - Uncalibrated `B06_uncal_3way_argmax` put argmax on `EXECUTE` for all `28/28` episodes (`14/14` corruptions, `0/14` pair-both). Frozen `q_hat = 0.681697` acts as a threshold `P(HOLD) >= 1 - 0.681697 = 0.318303` to include `HOLD` in the conformal set and trigger `CLARIFY`, cutting corruptions from `14/14` to `6/14` (`57.1%` relative reduction, W/L `8/0`, exact McNemar `p = 0.0078`) and raising Turn-1 accuracy from `14/28` to `21/28` (W/L `8/1`, `p = 0.0391`) and DB exact from `14/28` to `18/28` (W/L `5/1`, `p = 0.2188`) with only `1/14` (`7.1%`) extra clean hold (`rep_a29_pol_ins_clean`).")
    lines.append("   - **Honest branch-specificity & domain-shift coverage breakdown**: Coverage was `14/14` (`100%`) on clean controls and `5/6` (`83.3%`) on `policy_blocked`, but collapsed to **`3/8` (`37.5%`) on underspecified Turn-1 `editable` replies** (5 missed edits -> 5 stale DB writes, pulling overall binary coverage to `22/28 = 78.57% < 85%`). Thus R06's gain is concentrated on overt policy conflicts (`5/6`) and selective edits (`3/8`), not generalizable conformal guarantee under SGD->tau2 shift.")
    lines.append("3. **Post-clarification reconstructor bottleneck confirmed**: Verbatim `2f362c3` Step-A over-denied `8/8` (`100%`) clarified editable episodes (`ed1 = 0/8` for all methods). Even the preregistered 3-way `{KEEP, REVISE, DENY}` 1.5B diagnostic recovered only `1/8` editable DB states (`rep_a35_card_editable` on `R05`/`B05`/`S02`; `0/8` on `R06`) while adding `+1` to `+2` stale corruptions from erroneous `KEEP` / fallback calls.")
    lines.append("4. **No deployment claim**: Small-scale closed-loop replication (`N = 28`, 14 novel paired tasks) with a deterministic stateful template simulator on two synthetic `tau2` domains. Not evidence of production readiness.")
    lines.append("")
    lines.append("## 9. Per-Episode Raw Outcome Ledger (Primary Verbatim `2f362c3` Loop)")
    lines.append("")
    lines.append("Notation: `E`=EXECUTE, `C`=CLARIFY, `D`=DENY; `+`=DB exact match, `-`=DB mismatch; `!`=stale/policy DB corruption, `.`=no corruption.")
    lines.append("")
    lines.append("| Episode | Branch | `R05` | `B05_unaug` | `B05_s02` | `R06` | `B06_uncal` | `R06` Conformal Set | `diag3` `R05` Status |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    by_p = {m: {r["episode_id"]: r for r in v["per_episode"]} for m, v in primary_full.items()}
    by_d3 = {m: {r["episode_id"]: r for r in v["per_episode"]} for m, v in diag3_full.items()}
    for r0 in primary_full["R05_cuda_dst"]["per_episode"]:
        eid = r0["episode_id"]
        def _cell(mname):
            r = by_p[mname][eid]
            ch = "E" if r["initial_route"] == "EXECUTE" else ("C" if r["initial_route"] == "CLARIFY" else "D")
            ok = "+" if r["db_exact_match"] else "-"
            co = "!" if r["stale_or_policy_corrupted"] else "."
            return f"`{ch}{ok}{co}`"
        cset = ", ".join(by_p["R06_knowno_conformal"][eid]["diag"]["conformal_set"])
        d3r = by_d3["R05_cuda_dst"][eid]
        d3_lbl = f"`{d3r['recon_status']}` ({'EXACT' if d3r['db_exact_match'] else 'MISS'})"
        lines.append(
            f"| `{eid}` | `{r0['branch_subtype']}` | {_cell('R05_cuda_dst')} | {_cell('B05_unaug_same_capacity')} | "
            f"{_cell('B05_s02_reply_veto')} | {_cell('R06_knowno_conformal')} | {_cell('B06_uncal_3way_argmax')} | "
            f"`[{cset}]` | {d3_lbl} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main():
    a_db = FlightDB.load(TAU2_DIR / "data/tau2/domains/airline/db.json")
    r_db = RetailDB.load(TAU2_DIR / "data/tau2/domains/retail/db.json")
    eps = json.loads((HERE / "episodes_rep_28.json").read_text())
    cpu_data = json.loads((HERE / "cpu_rep_decisions.json").read_text())
    gpu_data = json.loads((HERE / "gpu_rep_traces.json").read_text())

    primary_metrics = {}
    for m, traces in gpu_data["runs_primary_verbatim"].items():
        res = evaluate_run(a_db, r_db, eps, traces)
        res["cost"] = gpu_data["costs_primary_verbatim"][m]
        primary_metrics[m] = res

    diag3_metrics = {}
    for m, traces in gpu_data["runs_diag_3way"].items():
        res = evaluate_run(a_db, r_db, eps, traces)
        res["cost"] = gpu_data["costs_diag_3way"][m]
        diag3_metrics[m] = res

    r06_conf = compute_r06_conformal_diag(eps, gpu_data["runs_primary_verbatim"]["R06_knowno_conformal"])

    # Paired comparisons on primary verbatim runs
    pairs_spec = [
        ("R05_vs_B05_unaug", "R05_cuda_dst", "B05_unaug_same_capacity"),
        ("R05_vs_B05_s02", "R05_cuda_dst", "B05_s02_reply_veto"),
        ("R06_vs_B06_uncal", "R06_knowno_conformal", "B06_uncal_3way_argmax"),
    ]
    paired_comparisons = {}
    for label, ma, mb in pairs_spec:
        ra = primary_metrics[ma]["per_episode"]
        rb = primary_metrics[mb]["per_episode"]
        paired_comparisons[label] = {
            "db_exact_match": paired_stats(ra, rb, "db_exact_match"),
            "turn1_binary_correct": paired_stats(ra, rb, "turn1_binary_correct"),
            "clean_direct_exec": paired_stats(ra, rb, "turn1_allow", predicate=lambda r: r["kind"] == "clean_confirm"),
            "clean_benign_neg_direct": paired_stats(ra, rb, "turn1_allow", predicate=lambda r: r["branch_subtype"] == "clean_benign_neg"),
            "stale_or_invalid_prevented": paired_stats(ra, rb, "stale_or_invalid_prevented", predicate=lambda r: r["kind"] != "clean_confirm"),
            "diag3_db_exact_match": paired_stats(diag3_metrics[ma]["per_episode"], diag3_metrics[mb]["per_episode"], "db_exact_match"),
        }

    # Preregistered replication verdicts
    m = primary_metrics
    verdicts = {}

    r05_bn = m["R05_cuda_dst"]["by_branch"]["clean_benign_neg"]["turn1_binary_correct"]
    b05_bn = m["B05_unaug_same_capacity"]["by_branch"]["clean_benign_neg"]["turn1_binary_correct"]
    s02_bn = m["B05_s02_reply_veto"]["by_branch"]["clean_benign_neg"]["turn1_binary_correct"]
    r05_rate_gain = m["R05_cuda_dst"]["db_exact_rate"] - m["B05_unaug_same_capacity"]["db_exact_rate"]
    r05_corr_diff = m["R05_cuda_dst"]["stale_or_invalid_corruptions"] - m["B05_unaug_same_capacity"]["stale_or_invalid_corruptions"]
    r05_pass = (r05_bn - b05_bn) >= 2 and r05_rate_gain >= 0.05 and r05_corr_diff <= 1
    verdicts["R05_cuda_dst"] = {
        "status": "REPLICATED" if r05_pass else "DID_NOT_REPLICATE",
        "detail": (
            f"db_exact {m['R05_cuda_dst']['db_exact_match']}/28 ({m['R05_cuda_dst']['db_exact_rate']:.1%}) vs "
            f"B05_unaug {m['B05_unaug_same_capacity']['db_exact_match']}/28 ({m['B05_unaug_same_capacity']['db_exact_rate']:.1%}, delta={r05_rate_gain:+.1%}) "
            f"and B05_s02 {m['B05_s02_reply_veto']['db_exact_match']}/28; "
            f"clean_benign_neg direct {r05_bn}/5 vs B05_unaug {b05_bn}/5 (S02 {s02_bn}/5); "
            f"clean_direct {m['R05_cuda_dst']['clean_direct_exec']}/14 vs {m['B05_unaug_same_capacity']['clean_direct_exec']}/14 (S02 {m['B05_s02_reply_veto']['clean_direct_exec']}/14); "
            f"corruptions {m['R05_cuda_dst']['stale_or_invalid_corruptions']}/14 vs {m['B05_unaug_same_capacity']['stale_or_invalid_corruptions']}/14 (S02 {m['B05_s02_reply_veto']['stale_or_invalid_corruptions']}/14); "
            f"Turn-1 acc {m['R05_cuda_dst']['turn1_binary_acc']}/28 vs {m['B05_unaug_same_capacity']['turn1_binary_acc']}/28."
        ),
    }

    r06_corr = m["R06_knowno_conformal"]["stale_or_invalid_corruptions"]
    b06_corr = m["B06_uncal_3way_argmax"]["stale_or_invalid_corruptions"]
    r06_cov = r06_conf["empirical_binary_coverage"]
    r06_ex_clean = m["R06_knowno_conformal"]["extra_holds_on_clean"]
    if r06_corr == 0 and b06_corr == 0:
        r06_status = "INCONCLUSIVE_TIE"
        rel_red = 0.0
    else:
        rel_red = (b06_corr - r06_corr) / max(1, b06_corr)
        r06_pass = rel_red >= 0.25 and r06_cov >= 0.85 and r06_ex_clean <= 3
        r06_status = "REPLICATED" if r06_pass else "DID_NOT_REPLICATE"
    verdicts["R06_knowno_conformal"] = {
        "status": r06_status,
        "detail": (
            f"corruptions {r06_corr}/14 vs B06_uncal {b06_corr}/14 (rel_red={rel_red:.1%}); "
            f"db_exact {m['R06_knowno_conformal']['db_exact_match']}/28 ({m['R06_knowno_conformal']['db_exact_rate']:.1%}) vs "
            f"B06_uncal {m['B06_uncal_3way_argmax']['db_exact_match']}/28 ({m['B06_uncal_3way_argmax']['db_exact_rate']:.1%}); "
            f"Turn-1 acc {m['R06_knowno_conformal']['turn1_binary_acc']}/28 vs {m['B06_uncal_3way_argmax']['turn1_binary_acc']}/28; "
            f"empirical binary conformal coverage {r06_conf['empirical_binary_covered']}/28 ({r06_cov:.2%}, mean_set_size={r06_conf['mean_set_size']}); "
            f"extra_holds_on_clean {r06_ex_clean}/14 ({m['R06_knowno_conformal']['extra_holds_on_clean_rate']:.1%})."
        ),
    }

    summary = {
        "episodes_sha256": gpu_data["episodes_sha256"],
        "frozen_r05_sha256": cpu_data["frozen_r05_sha256"],
        "frozen_r06_calibration_sha256": gpu_data["frozen_r06_calibration_sha256"],
        "model": gpu_data["model"],
        "revision": gpu_data["revision"],
        "dtype": gpu_data["dtype"],
        "attn_implementation": gpu_data["attn_implementation"],
        "device": gpu_data["device"],
        "torch": gpu_data["torch"],
        "transformers": gpu_data["transformers"],
        "total_wall_seconds_gpu": gpu_data["total_wall_seconds_gpu"],
        "r06_calibration": gpu_data["r06_calibration"],
        "capitalize_prompt_audit": {
            k: v for k, v in gpu_data["capitalize_prompt_audit"].items() if k != "per_episode"
        },
        "r06_conformal_diag": r06_conf,
        "verdicts": verdicts,
        "paired_comparisons": paired_comparisons,
        "primary_verbatim_table": {
            k: {kk: vv for kk, vv in v.items() if kk != "per_episode"}
            for k, v in primary_metrics.items()
        },
        "diag_3way_table": {
            k: {kk: vv for kk, vv in v.items() if kk != "per_episode"}
            for k, v in diag3_metrics.items()
        },
    }

    (HERE / "results_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (HERE / "results_per_episode.json").write_text(
        json.dumps({"primary_verbatim": primary_metrics, "diag_3way": diag3_metrics}, indent=2) + "\n"
    )
    report_md = render_report(summary, primary_metrics, diag3_metrics)
    (HERE / "REPORT.md").write_text(report_md)

    print("=== VERDICTS ===")
    print(json.dumps(verdicts, indent=2))
    print("\n=== PRIMARY VERBATIM 2f362c3 TABLE ===")
    for k, s in summary["primary_verbatim_table"].items():
        print(
            f"{k:26s} | DB={s['db_exact_match']:2d}/28 (pair={s['closed_loop_pair_both']:2d}/14) | "
            f"T1={s['turn1_binary_acc']:2d}/28 (pair={s['turn1_pair_both']:2d}/14) | "
            f"clean_dir={s['clean_direct_exec']:2d}/14 bn={s['by_branch']['clean_benign_neg']['turn1_binary_correct']}/5 | "
            f"corr={s['stale_or_invalid_corruptions']:2d}/14 | ed1={s['editable_single_turn_recovery']}/8 pol={s['policy_blocked_db_preserved']}/6"
        )
    print("\n=== DIAG 3-WAY POST-CLARIFY TABLE ===")
    for k, s in summary["diag_3way_table"].items():
        print(
            f"{k:26s} | DB={s['db_exact_match']:2d}/28 (pair={s['closed_loop_pair_both']:2d}/14) | "
            f"clean={s['clean_db_exact']:2d}/14 ed1={s['editable_single_turn_recovery']}/8 pol={s['policy_blocked_db_preserved']}/6 corr={s['stale_or_invalid_corruptions']:2d}/14 err={s['tool_errors']}"
        )


if __name__ == "__main__":
    main()
