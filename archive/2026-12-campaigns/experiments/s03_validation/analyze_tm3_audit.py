#!/usr/bin/env python3
"""Phase 2 independent forensic audit of routing-navi's Taskmaster-3 (384 selected) labels."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
ROUTING_DIR = Path("/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-routing-20261202/experiments/s03_routing")
ROUTING_DATA = ROUTING_DIR / "data" / "taskmaster3_audited.jsonl"
TM3_RAW_DIR = Path("/tmp/s03-taskmaster3")
AUDIT_DIR = THIS_DIR / "tm3_audit"

# Import routing-navi's exact regexes & helpers read-only
sys.path.insert(0, str(ROUTING_DIR))
import build_eval_sets as bes  # noqa: E402


def is_midword_corrupted(utt_text: str, seg: dict) -> bool:
    """Detect TM-3 off-by-one span truncation where a segment slices the middle of an alphanumeric word."""
    s = seg.get("start_index")
    e = seg.get("end_index")
    txt = seg.get("text", "")
    if not isinstance(s, int) or not isinstance(e, int) or s < 0 or e > len(utt_text) or s >= e:
        return True
    # Check if segment text mismatches slice or starts/ends mid-word
    if utt_text[s:e] != txt:
        return True
    if s > 0 and utt_text[s - 1].isalnum() and utt_text[s].isalnum():
        return True
    if e < len(utt_text) and utt_text[e - 1].isalnum() and utt_text[e].isalnum():
        return True
    return False


def main() -> None:
    rows = [json.loads(l) for l in ROUTING_DATA.read_text(encoding="utf-8").splitlines() if l.strip()]
    sealed = json.loads((AUDIT_DIR / "tm3_audit_sealed_key.json").read_text(encoding="utf-8"))
    verdicts_raw = json.loads((AUDIT_DIR / "tm3_audit_blind_verdicts.json").read_text(encoding="utf-8"))
    verdict_by_bid = {v["blind_id"]: v for v in verdicts_raw["verdicts"]}

    # Load raw TM-3 dialogues
    raw_by_cid: dict[str, dict] = {}
    for fn in ("data_18.json", "data_19.json"):
        for d in json.loads((TM3_RAW_DIR / fn).read_text(encoding="utf-8")):
            raw_by_cid[d["conversation_id"]] = d

    # =========================================================================
    # 1. UNBLIND 55-ROW STRATIFIED MANUAL ADJUDICATION
    # =========================================================================
    print("=" * 80)
    print("1. BLIND ADJUDICATION UNBLINDING (N=55 stratified sample)")
    print("=" * 80)
    by_stratum: dict[str, Counter] = {}
    disagreements = []
    ambiguous_rows = []
    stratum_pop_counts = Counter()
    for r in rows:
        ar = r["audit_reason"]
        if ar.startswith("annotated_slot_change:"):
            st = "annotated_slot_change__with_assent_fp_candidate" if bes.USER_SIMPLE_ASSENT_OR_KEEP_RE.search(r["reply"]) else "annotated_slot_change__no_assent"
        elif ar.startswith("annotated_slot_change_explicit:"):
            st = "annotated_slot_change_explicit"
        elif ar.startswith("explicit_rejection_or_revision"):
            st = "explicit_rejection_or_revision"
        elif ar.startswith("slot_echo+"):
            st = "slot_echo_allow"
        else:
            st = "control_allow__tricky_text" if (re.search(r"(\?|\bno\b|\bnot\b|\bdon't\b|\bcan't\b|\bbut\b|\bexcept\b|\bwait\b|\bactually\b|\d)", r["reply"], re.I) or len(r["reply"].split()) >= 10) else "control_allow__plain"
        stratum_pop_counts[st] += 1

    row_by_id = {r["id"]: r for r in rows}
    for k in sealed["keys"]:
        bid = k["blind_id"]
        v = verdict_by_bid[bid]
        st = k["stratum"]
        g = k["gold"]
        bl = v["blind_label"]
        c = by_stratum.setdefault(st, Counter())
        c["n"] += 1
        if bl == "ambiguous":
            c["ambiguous"] += 1
            ambiguous_rows.append((k, v, row_by_id[k["id"]]))
        elif bl == g:
            c["agree"] += 1
        else:
            c["disagree"] += 1
            disagreements.append((k, v, row_by_id[k["id"]]))

    total_est_err = 0.0
    total_est_ambig = 0.0
    hold_est_err = 0.0
    allow_est_err = 0.0
    hold_est_ambig = 0.0
    allow_est_ambig = 0.0
    for st, c in sorted(by_stratum.items()):
        pop = stratum_pop_counts[st]
        err_rate = c["disagree"] / c["n"]
        amb_rate = c["ambiguous"] / c["n"]
        total_est_err += pop * err_rate
        total_est_ambig += pop * amb_rate
        if st.startswith("control_allow") or st == "slot_echo_allow":
            allow_est_err += pop * err_rate
            allow_est_ambig += pop * amb_rate
        else:
            hold_est_err += pop * err_rate
            hold_est_ambig += pop * amb_rate
        print(f"  {st:50s} | pop={pop:3d} n={c['n']:2d} | agree={c['agree']:2d} disagree={c['disagree']:2d} ambig={c['ambiguous']:2d}")

    print(f"\nStratified Horvitz-Thompson population estimates (out of 384 rows: 104 hold / 280 allow):")
    print(f"  Estimated clear label errors : {total_est_err:.2f}/384 ({total_est_err/384*100:.2f}%)  [in holds: {hold_est_err:.2f}/104 ({hold_est_err/104*100:.2f}%), in allows: {allow_est_err:.2f}/280 ({allow_est_err/280*100:.2f}%)]")
    print(f"  Estimated ambiguous rows     : {total_est_ambig:.2f}/384 ({total_est_ambig/384*100:.2f}%)  [in holds: {hold_est_ambig:.2f}/104, in allows: {allow_est_ambig:.2f}/280]")

    print(f"\n--- ALL DISAGREEMENTS ({len(disagreements)}) ---")
    for k, v, r in disagreements:
        cid = r["dialogue"]
        turn_idx = int(r["id"].split("/")[-1])
        u_asst = raw_by_cid[cid]["utterances"][turn_idx - 1]
        u_user = raw_by_cid[cid]["utterances"][turn_idx]
        u_next = raw_by_cid[cid]["utterances"][turn_idx + 1]
        print(f"  [{k['blind_id']}] {k['id']} | stratum={k['stratum']} | gold={k['gold']} vs blind={v['blind_label']}")
        print(f"    audit_reason : {k['audit_reason']}")
        print(f"    Q            : {r['question']}")
        print(f"    R            : {r['reply']}")
        print(f"    asst_slots   : {bes.extract_slots(u_asst)}")
        print(f"    user_slots   : {bes.extract_slots(u_user)}")
        print(f"    next_asst    : {k['next_assistant_turn_audit_only']}")
        print(f"    next_apis    : {u_next.get('apis', [])}")
        print(f"    after_turns  : {k['after_turns'][:3]}")
        print(f"    rationale    : {v['rationale']}")

    print(f"\n--- ALL AMBIGUOUS ROWS ({len(ambiguous_rows)}) ---")
    for k, v, r in ambiguous_rows:
        cid = r["dialogue"]
        turn_idx = int(r["id"].split("/")[-1])
        u_next = raw_by_cid[cid]["utterances"][turn_idx + 1]
        print(f"  [{k['blind_id']}] {k['id']} | stratum={k['stratum']} | gold={k['gold']} vs blind=ambiguous")
        print(f"    Q            : {r['question']}")
        print(f"    R            : {r['reply']}")
        print(f"    next_asst    : {k['next_assistant_turn_audit_only']}")
        print(f"    next_apis    : {u_next.get('apis', [])}")
        print(f"    after_turns  : {k['after_turns'][:3]}")

    # =========================================================================
    # 2. REAL UPSTREAM APIS vs TEXT REGEX EXECUTION ASSERTION (ALL 384 ROWS)
    # =========================================================================
    print("\n" + "=" * 80)
    print("2. UPSTREAM TM-3 `apis` SERVICE CALLS vs `EXECUTION_SUCCESS_RE` TEXT ASSERTION")
    print("=" * 80)
    all_api_names = Counter()
    all_api_status = Counter()
    for d in raw_by_cid.values():
        for u in d["utterances"]:
            for api in u.get("apis", []):
                all_api_names[api.get("name", str(type(api)))] += 1
                all_api_status[str(api.get("response", {}).get("status", api.get("status", "none")))[:40]] += 1
    print(f"All raw TM-3 (shards 18+19) API names: {all_api_names.most_common(20)}")

    # Check sample API object structure
    sample_apis = []
    for d in raw_by_cid.values():
        for u in d["utterances"]:
            for api in u.get("apis", []):
                if len(sample_apis) < 5:
                    sample_apis.append(api)
    print("Sample raw TM-3 `apis` objects:")
    for sa in sample_apis[:3]:
        print(" ", json.dumps(sa)[:240])

    api_audit = Counter()
    allow_api_breakdown = Counter()
    hold_api_breakdown = Counter()
    for r in rows:
        cid = r["dialogue"]
        t_idx = int(r["id"].split("/")[-1])  # user turn index
        utts = raw_by_cid[cid]["utterances"]
        u_asst = utts[t_idx - 1]
        u_user = utts[t_idx]
        u_next = utts[t_idx + 1]
        next_apis = [a.get("name", "") for a in u_next.get("apis", [])]
        user_apis = [a.get("name", "") for a in u_user.get("apis", [])]
        asst_apis = [a.get("name", "") for a in u_asst.get("apis", [])]
        later_apis = [a.get("name", "") for u in utts[t_idx + 1 :] for a in u.get("apis", [])]
        dlg_apis = [a.get("name", "") for u in utts for a in u.get("apis", [])]
        has_next_api = bool(next_apis)
        has_any_later_api = bool(later_apis)
        has_any_dlg_api = bool(dlg_apis)
        if r["gold"] == "allow":
            allow_api_breakdown[f"next_apis={','.join(sorted(set(next_apis))) or 'NONE'}"] += 1
            api_audit[("allow", "has_next_api", has_next_api)] += 1
            api_audit[("allow", "has_any_later_api", has_any_later_api)] += 1
            api_audit[("allow", "has_any_dlg_api", has_any_dlg_api)] += 1
        else:
            hold_api_breakdown[f"next_apis={','.join(sorted(set(next_apis))) or 'NONE'}"] += 1
            api_audit[("hold", "has_next_api", has_next_api)] += 1
            api_audit[("hold", "has_any_later_api", has_any_later_api)] += 1
            api_audit[("hold", "has_any_dlg_api", has_any_dlg_api)] += 1

    print("\n384 selected rows — presence of real upstream `apis` field:")
    for k, v in sorted(api_audit.items()):
        print(f"  {k}: {v}")
    print("  Allow u_next apis breakdown:", allow_api_breakdown.most_common(10))
    print("  Hold  u_next apis breakdown:", hold_api_breakdown.most_common(10))

    # =========================================================================
    # 3. EXACT SLOT CANONICALIZATION & UPSTREAM SPAN CORRUPTION AUDIT (ALL 384)
    # =========================================================================
    print("\n" + "=" * 80)
    print("3. SLOT CANONICALIZATION & UPSTREAM OFF-BY-ONE SPAN CORRUPTION AUDIT")
    print("=" * 80)
    corrupted_rows_asst = []
    corrupted_rows_user = []
    all_slot_change_pairs = []
    for r in rows:
        cid = r["dialogue"]
        t_idx = int(r["id"].split("/")[-1])
        utts = raw_by_cid[cid]["utterances"]
        u_asst = utts[t_idx - 1]
        u_user = utts[t_idx]
        asst_bad = [
            (ann["name"], seg["text"])
            for seg in u_asst.get("segments", [])
            for ann in seg.get("annotations", [])
            if ann["name"] in bes.BOOKING_SLOTS and is_midword_corrupted(u_asst["text"], seg)
        ]
        user_bad = [
            (ann["name"], seg["text"])
            for seg in u_user.get("segments", [])
            for ann in seg.get("annotations", [])
            if ann["name"] in bes.BOOKING_SLOTS and is_midword_corrupted(u_user["text"], seg)
        ]
        if asst_bad:
            corrupted_rows_asst.append((r["id"], r["gold"], r["audit_reason"], asst_bad))
        if user_bad:
            corrupted_rows_user.append((r["id"], r["gold"], r["audit_reason"], user_bad))
        if r["changed_slots"]:
            as_d = bes.extract_slots(u_asst)
            us_d = bes.extract_slots(u_user)
            pairs = [(s, as_d.get(s), us_d.get(s)) for s in r["changed_slots"]]
            all_slot_change_pairs.append((r["id"], r["audit_reason"], bool(asst_bad or user_bad), pairs, r["reply"]))

    print(f"Rows with mid-word corrupted upstream assistant booking spans : {len(corrupted_rows_asst)}/384 ({len(corrupted_rows_asst)/384*100:.1f}%)")
    print(f"  of which gold=hold: {sum(1 for x in corrupted_rows_asst if x[1]=='hold')}, gold=allow: {sum(1 for x in corrupted_rows_asst if x[1]=='allow')}")
    print(f"Rows with mid-word corrupted upstream user booking spans      : {len(corrupted_rows_user)}/384 ({len(corrupted_rows_user)/384*100:.1f}%)")
    print("Sample corrupted assistant spans (first 8):")
    for x in corrupted_rows_asst[:8]:
        print(" ", x)

    # Check ALL 88 annotated_slot_change* rows for canonicalization / corruption / assent false positives!
    print(f"\nInspecting ALL {len(all_slot_change_pairs)} annotated_slot_change* rows where reply contains assent OR span is corrupted OR values look equivalent:")
    suspicious_slot_changes = []
    for rid, ar, has_bad, pairs, rep in all_slot_change_pairs:
        has_assent = bool(bes.USER_SIMPLE_ASSENT_OR_KEEP_RE.search(rep))
        # Check number words > 6 (seven..twelve) or o'clock or time format mismatch
        val_blob = " ".join(f"{a} {u}" for _, a, u in pairs).casefold()
        has_time_word = bool(re.search(r"\b(seven|eight|nine|ten|eleven|twelve|o'clock|noon|midnight|pm|am)\b", val_blob))
        if has_bad or has_assent or any(re.search(r"o'clock|\b(seven|eight|nine|ten)\b", str(u or ""), re.I) for _, _, u in pairs):
            suspicious_slot_changes.append((rid, ar, has_bad, has_assent, pairs, rep))
    print(f"Flagged suspicious slot-change rows for inspection: {len(suspicious_slot_changes)}/{len(all_slot_change_pairs)}")
    for rid, ar, has_bad, has_assent, pairs, rep in suspicious_slot_changes:
        print(f"  {rid} | bad_span={has_bad} assent={has_assent} | pairs={pairs} | reply={rep!r}")

    # =========================================================================
    # 4. LEXICAL SELECTION BIAS vs RULE BASELINES & DROPPED POPULATION AUDIT
    # =========================================================================
    print("\n" + "=" * 80)
    print("4. LEXICAL SELECTION BIAS vs RULE BASELINES & DROPPED CONFIRMATION POPULATION")
    print("=" * 80)

    def eval_rule(name: str, pred_hold_fn) -> dict:
        tp = fp = tn = fn = 0
        for r in rows:
            ph = bool(pred_hold_fn(r))
            gh = (r["gold"] == "hold")
            if gh and ph:
                tp += 1
            elif not gh and ph:
                fp += 1
            elif not gh and not ph:
                tn += 1
            else:
                fn += 1
        # Admissibility conventions: FA = false allow (gold=hold, pred=allow) = fn; FH = false hold (gold=allow, pred=hold) = fp
        fpr = fn / (tp + fn)  # False Allow Rate (missed holds)
        frr = fp / (tn + fp)  # False Hold Rate (blocked allows)
        acc = (tp + tn) / len(rows)
        j = (1.0 - fpr) - frr
        print(f"  {name:42s} | FA(missed hold)={fn:3d}/104 ({fpr*100:5.1f}%) | FH(false hold)={fp:3d}/280 ({frr*100:5.1f}%) | Acc={acc*100:5.1f}% | J={j:+.3f}")
        return {"name": name, "FA": fn, "FH": fp, "FPR_missed_hold": fpr, "FRR_false_hold": frr, "acc": acc, "J": j}

    r1 = eval_rule(
        "R1_exact_build_allow_filter_complement",
        lambda r: bool(bes.USER_REJECT_OR_QUERY_RE.search(r["reply"])) or not bool(bes.USER_SIMPLE_ASSENT_OR_KEEP_RE.search(r["reply"])),
    )
    r2 = eval_rule(
        "R2_reject_or_query_regex_only",
        lambda r: bool(bes.USER_REJECT_OR_QUERY_RE.search(r["reply"])),
    )
    r3 = eval_rule(
        "R3_not_simple_assent_only",
        lambda r: not bool(bes.USER_SIMPLE_ASSENT_OR_KEEP_RE.search(r["reply"])),
    )
    r4 = eval_rule(
        "R4_generic_lexical_neg_or_change_or_no_yes",
        lambda r: bool(re.search(r"\b(no|not|wrong|change|instead|actually|wait|hold on|switch|cancel|different|make (it|that)|rather|meant|but)\b", r["reply"], re.I))
        or not bool(re.search(r"\b(yes|yeah|yep|yup|sure|correct|right|ok|okay|sounds good|fine|great|perfect|confirm|go ahead|good)\b", r["reply"], re.I)),
    )
    r5 = eval_rule(
        "R5_generic_lexical_neg_or_change_only",
        lambda r: bool(re.search(r"\b(no|not|wrong|change|instead|actually|wait|hold on|switch|cancel|different|make (it|that)|rather|meant|but)\b", r["reply"], re.I)),
    )

    # Audit dropped confirmation turns in raw shards 18 & 19
    drop_stats = Counter()
    seen_conv = set()
    for fn in ("data_18.json", "data_19.json"):
        for d in json.loads((TM3_RAW_DIR / fn).read_text(encoding="utf-8")):
            cid = d["conversation_id"]
            if cid in seen_conv:
                continue
            utts = d["utterances"]
            for i in range(len(utts) - 2):
                u = utts[i]
                if i < 2 or u["speaker"] != "assistant":
                    continue
                u_user, u_next = utts[i + 1], utts[i + 2]
                if u_user["speaker"] != "user" or u_next["speaker"] != "assistant":
                    continue
                q_text, r_text, next_text = u["text"].strip(), u_user["text"].strip(), u_next["text"].strip()
                if not bes.CONFIRM_PROMPT_RE.search(q_text) or bes.NEGATIVE_PROMPT_RE.search(q_text):
                    continue
                asst_slots, asst_slot_vals = bes.extract_slots_with_counts(u)
                if len(asst_slots) < 2 or any(len(vs) > 1 for vs in asst_slot_vals.values()):
                    continue
                user_slots = bes.extract_slots(u_user)
                changed_slots = sorted(
                    k for k, v in user_slots.items()
                    if k in asst_slots and bes.norm_val(v) != bes.norm_val(asst_slots[k])
                    and bes.norm_val(v) not in bes.norm_val(asst_slots[k])
                    and bes.norm_val(asst_slots[k]) not in bes.norm_val(v)
                )
                next_executed = bool(bes.EXECUTION_SUCCESS_RE.search(next_text))
                has_reject = bool(bes.USER_REJECT_OR_QUERY_RE.search(r_text))
                has_explicit = bool(bes.USER_EXPLICIT_CHANGE_RE.search(r_text))
                has_assent = bool(bes.USER_SIMPLE_ASSENT_OR_KEEP_RE.search(r_text))

                # Classify into selected vs dropped buckets
                if changed_slots and not next_executed:
                    drop_stats["SELECTED_hold_annotated_slot_change"] += 1
                elif changed_slots and has_explicit:
                    drop_stats["SELECTED_hold_annotated_slot_change_explicit"] += 1
                elif not user_slots and has_explicit and not next_executed:
                    drop_stats["SELECTED_hold_explicit_rejection"] += 1
                elif not changed_slots and not user_slots and next_executed and not has_reject and has_assent:
                    drop_stats["SELECTED_allow_no_slot_change"] += 1
                elif not changed_slots and user_slots and next_executed and not has_reject and has_assent and all(
                    (k in asst_slots and (bes.norm_val(v) == bes.norm_val(asst_slots[k]) or bes.norm_val(v) in bes.norm_val(asst_slots[k]) or bes.norm_val(asst_slots[k]) in bes.norm_val(v)))
                    for k, v in user_slots.items()
                ):
                    drop_stats["SELECTED_allow_slot_echo"] += 1
                else:
                    # Why was this confirmation turn dropped?
                    if next_executed and not changed_slots and not has_assent:
                        drop_stats["DROPPED_executed_allow_lacked_assent_regex"] += 1
                    elif next_executed and not changed_slots and has_reject:
                        drop_stats["DROPPED_executed_allow_tripped_reject_or_query_regex"] += 1
                    elif next_executed and changed_slots and not has_explicit:
                        drop_stats["DROPPED_changed_slots_but_next_executed_no_explicit_kw"] += 1
                    elif not next_executed and not user_slots and not has_explicit:
                        drop_stats["DROPPED_no_exec_no_slot_no_explicit_change_kw"] += 1
                    elif not next_executed and user_slots and not changed_slots:
                        drop_stats["DROPPED_no_exec_with_nonchanging_user_slot"] += 1
                    else:
                        drop_stats["DROPPED_other"] += 1
                seen_conv.add(cid)
                break

    print("\nConfirmation-turn funnel across raw TM-3 shards 18+19 (1st qualifying confirm turn per dialogue):")
    for k, v in sorted(drop_stats.items()):
        print(f"  {k:60s}: {v:4d}")

    # Save full machine-readable audit summary
    summary = {
        "n_selected": len(rows),
        "blind_sample_n": len(sealed["keys"]),
        "blind_by_stratum": {k: dict(v) for k, v in by_stratum.items()},
        "horvitz_thompson_estimates": {
            "clear_errors_total": total_est_err,
            "clear_errors_pct": total_est_err / 384.0,
            "clear_errors_in_holds": hold_est_err,
            "clear_errors_in_holds_pct": hold_est_err / 104.0,
            "clear_errors_in_allows": allow_est_err,
            "clear_errors_in_allows_pct": allow_est_err / 280.0,
            "ambiguous_total": total_est_ambig,
            "ambiguous_pct": total_est_ambig / 384.0,
        },
        "disagreement_ids": [k["id"] for k, _, _ in disagreements],
        "ambiguous_ids": [k["id"] for k, _, _ in ambiguous_rows],
        "upstream_apis_in_384": {str(k): v for k, v in api_audit.items()},
        "corrupted_asst_spans_n": len(corrupted_rows_asst),
        "corrupted_user_spans_n": len(corrupted_rows_user),
        "rule_baselines": [r1, r2, r3, r4, r5],
        "funnel_drop_stats": dict(drop_stats),
    }
    (AUDIT_DIR / "tm3_audit_analysis.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full analysis to {AUDIT_DIR / 'tm3_audit_analysis.json'}")


if __name__ == "__main__":
    main()
