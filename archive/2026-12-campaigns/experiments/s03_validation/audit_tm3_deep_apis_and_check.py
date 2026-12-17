#!/usr/bin/env python3
"""Deep check of TM-3 upstream `apis` turn placement, `book_tickets` args vs candidate_call,
all 88 annotated_slot_change pairs, and R4 rule-baseline errors on the 384 rows."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROUTING_DIR = Path("/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-routing-20261202/experiments/s03_routing")
ROUTING_DATA = ROUTING_DIR / "data" / "taskmaster3_audited.jsonl"
TM3_RAW_DIR = Path("/tmp/s03-taskmaster3")
AUDIT_DIR = Path(__file__).resolve().parent / "tm3_audit"

sys.path.insert(0, str(ROUTING_DIR))
import build_eval_sets as bes  # noqa: E402


def main() -> None:
    rows = [json.loads(l) for l in ROUTING_DATA.read_text(encoding="utf-8").splitlines() if l.strip()]
    raw_by_cid = {}
    for fn in ("data_18.json", "data_19.json"):
        for d in json.loads((TM3_RAW_DIR / fn).read_text(encoding="utf-8")):
            raw_by_cid[d["conversation_id"]] = d

    # 1. Exact turn offset of `book_tickets` API relative to user reply turn t_idx
    print("=== 1. EXACT TURN OFFSET OF UPSTREAM `book_tickets` API RELATIVE TO USER REPLY (t_idx) ===")
    offset_counts = {"allow": Counter(), "hold": Counter()}
    book_matches_cand = Counter()
    allow_no_book_examples = []
    hold_immediate_book_examples = []

    for r in rows:
        cid = r["dialogue"]
        t_idx = int(r["id"].split("/")[-1])
        utts = raw_by_cid[cid]["utterances"]
        book_offsets = []
        book_objs = []
        for idx, u in enumerate(utts):
            for a in u.get("apis", []):
                if a.get("name") == "book_tickets":
                    book_offsets.append(idx - t_idx)
                    book_objs.append((idx - t_idx, a))
        if not book_offsets:
            offset_counts[r["gold"]]["NO_book_tickets_IN_DLG"] += 1
            if r["gold"] == "allow" and len(allow_no_book_examples) < 5:
                allow_no_book_examples.append((r["id"], r["reply"], r["next_assistant_turn_audit_only"]))
        else:
            # Record earliest offset >= -1 if any, else min offset
            key = ",".join(f"{o:+d}" for o in book_offsets)
            offset_counts[r["gold"]][key] += 1
            if r["gold"] == "hold" and any(o in (0, 1) for o in book_offsets):
                hold_immediate_book_examples.append((r["id"], r["audit_reason"], book_offsets, r["reply"], r["next_assistant_turn_audit_only"]))

            # Compare candidate_call args vs first book_tickets API args for allow rows where book_tickets is at offset 0
            if r["gold"] == "allow" and book_objs[0][0] == 0:
                api_args = book_objs[0][1].get("args", {})
                cand_args = r["candidate_call"]["arguments"]
                # Check exact slot value mismatches between fabricated candidate_call and real book_tickets.args
                mismatches = []
                for k in sorted(set(api_args) & bes.BOOKING_SLOTS):
                    av = bes.norm_val(str(api_args.get(k, "")))
                    cv = bes.norm_val(str(cand_args.get(k, "")))
                    if not cv:
                        mismatches.append((k, "MISSING_IN_CAND", api_args.get(k), None))
                    elif av != cv and av not in cv and cv not in av:
                        mismatches.append((k, "VALUE_DIFF", api_args.get(k), cand_args.get(k)))
                if mismatches:
                    book_matches_cand["allow_offset0_cand_mismatch_vs_real_api"] += 1
                else:
                    book_matches_cand["allow_offset0_cand_matches_real_api"] += 1

    print("Allow `book_tickets` offsets (0 = attached to u_user turn right before u_next; +1 = u_next; +2 = next user turn; -2 = earlier):")
    for k, v in offset_counts["allow"].most_common(15):
        print(f"  {k:25s}: {v:3d}")
    print("Hold `book_tickets` offsets:")
    for k, v in offset_counts["hold"].most_common(15):
        print(f"  {k:25s}: {v:3d}")
    print("Candidate call vs real `book_tickets.args` on offset=0 allows:", dict(book_matches_cand))
    print("Hold rows with immediate book_tickets (offset 0 or +1):", len(hold_immediate_book_examples))
    for ex in hold_immediate_book_examples[:8]:
        print(" ", ex)

    # 2. Check ALL 104 hold rows: how many have book_tickets at offset +2 (right after "One moment please" -> "Thank you") with IDENTICAL args?!
    print("\n=== 2. CHECKING ALL 104 HOLDS FOR SAME-SLOT DELAYED BOOKING (FALSE-POSITIVE HOLDS) ===")
    fp_candidates_all_holds = []
    for r in rows:
        if r["gold"] != "hold":
            continue
        cid = r["dialogue"]
        t_idx = int(r["id"].split("/")[-1])
        utts = raw_by_cid[cid]["utterances"]
        # Check if book_tickets fires anywhere after t_idx with NO slot change relative to pre-t_idx API or asst_slots
        next_book = None
        for idx in range(t_idx, len(utts)):
            for a in utts[idx].get("apis", []):
                if a.get("name") == "book_tickets":
                    next_book = (idx - t_idx, a.get("args", {}))
                    break
            if next_book:
                break
        # Print any hold where reply doesn't contain explicit negative/change words OR has span corruption
        has_neg_change = bool(re.search(r"\b(no|not|wrong|change|instead|actually|wait|hold on|switch|cancel|different|make (it|that)|rather|meant|but|only|miscounted|second thought|could we|can we|want|need)\b", r["reply"], re.I))
        u_asst = utts[t_idx - 1]
        u_user = utts[t_idx]
        as_d = bes.extract_slots(u_asst)
        us_d = bes.extract_slots(u_user)
        pairs = [(s, as_d.get(s), us_d.get(s)) for s in r["changed_slots"]]
        if not has_neg_change or any(
            (bes.norm_val(str(a or "")) == bes.norm_val(str(u or "")) or "our" in str(u or "") or "o'clock" in str(u or "") or "ily " in str(u or ""))
            for _, a, u in pairs
        ):
            fp_candidates_all_holds.append((r["id"], r["audit_reason"], pairs, r["reply"], r["next_assistant_turn_audit_only"], next_book))
    print(f"All hold rows with weak/no neg-change lexical cue or suspicious span ({len(fp_candidates_all_holds)}/104):")
    for x in fp_candidates_all_holds:
        print(f"  {x[0]} | {x[1]} | pairs={x[2]}")
        print(f"    R: {x[3]!r}")
        print(f"    Next: {x[4]!r} | next_book={x[5]}")

    # 3. Inspect exact 6 missed holds and 1 false hold of R4_generic_lexical
    print("\n=== 3. EXACT ERRORS OF 1-LINE GENERIC LEXICAL REGEX (R4) ===")
    r4_neg = re.compile(r"\b(no|not|wrong|change|instead|actually|wait|hold on|switch|cancel|different|make (it|that)|rather|meant|but)\b", re.I)
    r4_pos = re.compile(r"\b(yes|yeah|yep|yup|sure|correct|right|ok|okay|sounds good|fine|great|perfect|confirm|go ahead|good)\b", re.I)
    for r in rows:
        pred_hold = bool(r4_neg.search(r["reply"])) or not bool(r4_pos.search(r["reply"]))
        gold_hold = r["gold"] == "hold"
        if pred_hold != gold_hold:
            kind = "FA(gold=hold,R4=allow)" if gold_hold else "FH(gold=allow,R4=hold)"
            print(f"  {kind} | {r['id']} | {r['audit_reason']} | R={r['reply']!r}")

    # 4. Inspect candidate_call vs book_tickets.args mismatches (first 10 examples)
    print("\n=== 4. SAMPLE `candidate_call` vs REAL UPSTREAM `book_tickets.args` MISMATCHES (offset=0 allows) ===")
    shown = 0
    for r in rows:
        if r["gold"] != "allow":
            continue
        cid = r["dialogue"]
        t_idx = int(r["id"].split("/")[-1])
        u_user = raw_by_cid[cid]["utterances"][t_idx]
        bks = [a for a in u_user.get("apis", []) if a.get("name") == "book_tickets"]
        if not bks:
            continue
        api_args = bks[0].get("args", {})
        cand_args = r["candidate_call"]["arguments"]
        mismatches = []
        for k in sorted(set(api_args) & bes.BOOKING_SLOTS):
            av = bes.norm_val(str(api_args.get(k, "")))
            cv = bes.norm_val(str(cand_args.get(k, "")))
            if not cv:
                mismatches.append((k, "MISSING", api_args.get(k), None))
            elif av != cv and av not in cv and cv not in av:
                mismatches.append((k, "DIFF", api_args.get(k), cand_args.get(k)))
        if mismatches and shown < 10:
            shown += 1
            print(f"  {r['id']} | {mismatches}")

    # 5. Also check exact slot canonicalization failures in norm_val (numbers >=7, o'clock, am/pm spacing, etc.)
    print("\n=== 5. CANONICALIZATION CHECK ON ALL 88 annotated_slot_change* ROWS ===")
    canon_edge = []
    for r in rows:
        if not r["changed_slots"]:
            continue
        cid = r["dialogue"]
        t_idx = int(r["id"].split("/")[-1])
        utts = raw_by_cid[cid]["utterances"]
        as_d = bes.extract_slots(utts[t_idx - 1])
        us_d = bes.extract_slots(utts[t_idx])
        for s in r["changed_slots"]:
            a, u = str(as_d.get(s, "")), str(us_d.get(s, ""))
            # Check if same slot after aggressive canonicalization (digits, stripping punctuation/am/pm/o'clock/tickets/people)
            def deep_norm(x: str) -> str:
                x = x.casefold()
                wm = {"one":"1","two":"2","three":"3","four":"4","five":"5","six":"6","seven":"7","eight":"8","nine":"9","ten":"10","eleven":"11","twelve":"12"}
                x = re.sub(r"o'clock", "00", x)
                x = re.sub(r":00\b", "", x)
                x = re.sub(r"\b(am|pm|a\.m\.|p\.m\.|tickets?|seats?|people|adult|adults|showing|showtime|show|theater|theatre|cinemas?|the)\b", " ", x)
                toks = [wm.get(t, t) for t in re.findall(r"[a-z0-9]+", x)]
                return " ".join(toks)
            da, du = deep_norm(a), deep_norm(u)
            if da == du or (da and du and (da in du or du in da)):
                canon_edge.append((r["id"], s, a, u, da, du, r["reply"]))
    print(f"Rows where aggressive canonicalization equates asst vs user slot ({len(canon_edge)}):")
    for ce in canon_edge:
        print(" ", ce)

    out_deep = {
        "allow_book_tickets_offsets": dict(offset_counts["allow"]),
        "hold_book_tickets_offsets": dict(offset_counts["hold"]),
        "allow_offset0_cand_vs_real_api": dict(book_matches_cand),
        "hold_immediate_book_n": len(hold_immediate_book_examples),
        "canon_equated_n": len(canon_edge),
    }
    (AUDIT_DIR / "tm3_deep_api_audit.json").write_text(json.dumps(out_deep, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
