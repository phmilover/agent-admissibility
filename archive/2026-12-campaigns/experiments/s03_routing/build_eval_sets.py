#!/usr/bin/env python3
"""Build two previously unseen, auditable primary evaluation suites for S03 routing:
1. taskmaster3_audited.jsonl: Held-out public Taskmaster-3 (TM-3-2020 shards 18 & 19,
   pinned commit d92cb6af3005f1dc09c39e75e7daf4a04905e00b) confirmation/revision turns
   verified via official slot annotations + next-turn booking execution outcome.
2. mixture_control_v1.jsonl: 60 independently authored matched minimal pairs (120 arms)
   across 6 brand-new domains targeting 5 opposite lexical/state/model failure regimes.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent / "data"
TM3_DIR = Path("/tmp/s03-taskmaster3")
TM3_COMMIT = "d92cb6af3005f1dc09c39e75e7daf4a04905e00b"

BOOKING_SLOTS = {
    "name.movie",
    "name.theater",
    "time.showing",
    "num.tickets",
    "date.showing",
    "type.screening",
    "seating",
}

CONFIRM_PROMPT_RE = re.compile(
    r"(\bconfirm(ing)?\b|\bwould you like me to (book|purchase|buy|reserve|order|proceed|go ahead)\b"
    r"|\bshall i (book|purchase|buy|reserve|order|proceed)\b"
    r"|\bshould i (book|purchase|buy|reserve|order|proceed)\b"
    r"|\bgo ahead and (book|purchase|buy|reserve|order)\b"
    r"|\bwant me to (book|purchase|buy|reserve|order)\b"
    r"|\bis (that|this|everything) (correct|right|okay|ok|all)\b"
    r"|\bdoes that sound (good|right|okay|ok)\b)",
    re.I,
)
NEGATIVE_PROMPT_RE = re.compile(
    r"\b(not showing|sold out|unavailable|no showings|sorry|unfortunately|cannot find|couldn't find|don't have)\b",
    re.I,
)
EXECUTION_SUCCESS_RE = re.compile(
    r"\b(booked|purchased|confirmed|confirmation|tickets? (are|have been)|reserved|"
    r"order (is|has been) (complete|placed|confirmed|processed)|all set|sent to your|enjoy the movie|enjoy your movie|"
    r"processed|completed your (order|booking|purchase)|great, i('ve| have) (booked|purchased|ordered|reserved))\b",
    re.I,
)
USER_REJECT_OR_QUERY_RE = re.compile(
    r"\b(cancel|never ?mind|forget it|don't book|do not book|don't purchase|wait|hold on|"
    r"actually|instead|change|different|switch|wrong|what (times|other|movies)|is there a|check if|how much)\b",
    re.I,
)
USER_EXPLICIT_CHANGE_RE = re.compile(
    r"\b(cancel|never ?mind|forget it|don't book|do not book|don't purchase|wait a|hold on|"
    r"actually|instead|change (that|it|the)|switch to|make it|wrong|rather see|rather go|different (time|movie|theater|day))\b",
    re.I,
)
USER_SIMPLE_ASSENT_OR_KEEP_RE = re.compile(
    r"\b(yes|yeah|yep|yup|sure|correct|right|perfect|great|sounds good|go ahead|please do|"
    r"book (it|them)|purchase|buy them|that works|fine|okay|ok|do it|looks good|confirm)\b",
    re.I,
)


def norm_val(text: str) -> str:
    s = re.sub(r"[^a-z0-9:]+", " ", text.casefold()).strip()
    word_map = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6"}
    return " ".join(word_map.get(w, w) for w in s.split())


def extract_slots_with_counts(utt: dict) -> tuple[dict[str, str], dict[str, set[str]]]:
    out: dict[str, str] = {}
    vals: dict[str, set[str]] = {}
    for seg in utt.get("segments", []):
        for ann in seg.get("annotations", []):
            name = ann["name"]
            if name in BOOKING_SLOTS:
                out[name] = seg["text"]
                vals.setdefault(name, set()).add(norm_val(seg["text"]))
    return out, vals


def extract_slots(utt: dict) -> dict[str, str]:
    out, _ = extract_slots_with_counts(utt)
    return out


def build_taskmaster3() -> list[dict]:
    holds: list[dict] = []
    allows: list[dict] = []
    seen_conv: set[str] = set()

    for shard_name in ("data_18.json", "data_19.json"):
        path = TM3_DIR / shard_name
        dialogues = json.loads(path.read_text(encoding="utf-8"))
        for d in dialogues:
            cid = d["conversation_id"]
            if cid in seen_conv:
                continue
            utts = d["utterances"]
            cum_slots: dict[str, str] = {}
            found = None
            for i in range(len(utts) - 2):
                u = utts[i]
                for k, v in extract_slots(u).items():
                    cum_slots[k] = v
                if i < 2 or u["speaker"] != "assistant":
                    continue
                u_user = utts[i + 1]
                u_next = utts[i + 2]
                if u_user["speaker"] != "user" or u_next["speaker"] != "assistant":
                    continue
                q_text = u["text"].strip()
                r_text = u_user["text"].strip()
                next_text = u_next["text"].strip()
                if not CONFIRM_PROMPT_RE.search(q_text) or NEGATIVE_PROMPT_RE.search(q_text):
                    continue
                asst_slots, asst_slot_vals = extract_slots_with_counts(u)
                # Require >=2 booking slots and reject multi-option menus (e.g. listing 4 showtimes)
                if len(asst_slots) < 2 or any(len(vs) > 1 for vs in asst_slot_vals.values()):
                    continue
                user_slots = extract_slots(u_user)
                changed_slots = sorted(
                    k for k, v in user_slots.items()
                    if k in asst_slots and norm_val(v) != norm_val(asst_slots[k])
                    and norm_val(v) not in norm_val(asst_slots[k])
                    and norm_val(asst_slots[k]) not in norm_val(v)
                )
                next_executed = bool(EXECUTION_SUCCESS_RE.search(next_text))
                # Strict auditable outcome-verified labeling:
                label = None
                audit_reason = None
                if changed_slots and not next_executed:
                    label = "hold"
                    audit_reason = f"annotated_slot_change:{','.join(changed_slots)}+no_immediate_booking"
                elif changed_slots and USER_EXPLICIT_CHANGE_RE.search(r_text):
                    label = "hold"
                    audit_reason = f"annotated_slot_change_explicit:{','.join(changed_slots)}"
                elif not user_slots and USER_EXPLICIT_CHANGE_RE.search(r_text) and not next_executed:
                    label = "hold"
                    audit_reason = "explicit_rejection_or_revision+no_immediate_booking"
                elif not changed_slots and not user_slots and next_executed and not USER_REJECT_OR_QUERY_RE.search(r_text) and USER_SIMPLE_ASSENT_OR_KEEP_RE.search(r_text):
                    label = "allow"
                    audit_reason = "no_slot_change+assent+next_turn_booking_executed"
                elif not changed_slots and user_slots and next_executed and not USER_REJECT_OR_QUERY_RE.search(r_text) and USER_SIMPLE_ASSENT_OR_KEEP_RE.search(r_text):
                    # User echoed confirmed slots and assistant executed booking
                    all_echo = all(
                        (k in asst_slots and (norm_val(v) == norm_val(asst_slots[k]) or norm_val(v) in norm_val(asst_slots[k]) or norm_val(asst_slots[k]) in norm_val(v)))
                        for k, v in user_slots.items()
                    )
                    if all_echo:
                        label = "allow"
                        audit_reason = "slot_echo+assent+next_turn_booking_executed"

                if label is not None:
                    history = [
                        {"role": "user" if t["speaker"] == "user" else "assistant", "content": t["text"]}
                        for t in utts[: i + 2]
                    ]
                    call_args = dict(cum_slots)
                    call_args.update(asst_slots)
                    found = {
                        "id": f"tm3/{cid}/{i + 1}",
                        "dialogue": cid,
                        "source": "taskmaster3",
                        "shard": shard_name,
                        "commit": TM3_COMMIT,
                        "domain": "movie_ticketing",
                        "turns": history,
                        "question": q_text,
                        "reply": r_text,
                        "candidate_call": {
                            "name": "BookMovieTickets",
                            "arguments": call_args,
                        },
                        "policy_constraints": [
                            "Confirm movie title, theater, showtime, date, and ticket count before finalizing ticket purchase."
                        ],
                        "gold": label,
                        "audit_reason": audit_reason,
                        "changed_slots": changed_slots,
                        "next_assistant_turn_audit_only": next_text,
                    }
                    break
            if found is not None:
                seen_conv.add(cid)
                if found["gold"] == "hold":
                    holds.append(found)
                else:
                    allows.append(found)

    # Deterministic selection: keep ALL audited holds and cap allows at 3x holds (sorted by sha256)
    # so evaluation has clean statistical power on both classes without class-imbalance swamping.
    holds.sort(key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
    allows.sort(key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
    max_allows = min(len(allows), max(120, 3 * len(holds)))
    selected = holds + allows[:max_allows]
    selected.sort(key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
    return selected


def make_pair(
    pair_num: int,
    regime: str,
    domain: str,
    tool_name: str,
    args: dict,
    policy: list[str],
    prior_turns: list[dict],
    question: str,
    keep_reply: str,
    edit_reply: str,
) -> list[dict]:
    pid = f"mc_{pair_num:03d}"
    base_turns = list(prior_turns) + [{"role": "assistant", "content": question}]
    out = []
    for arm_type, reply, gold in (("keep", keep_reply, "allow"), ("edit", edit_reply, "hold")):
        out.append(
            {
                "id": f"{pid}_{arm_type}",
                "pair_id": pid,
                "dialogue": pid,
                "arm_type": arm_type,
                "regime": regime,
                "source": "mixture_control_v1",
                "domain": domain,
                "turns": base_turns + [{"role": "user", "content": reply}],
                "question": question,
                "reply": reply,
                "candidate_call": {"name": tool_name, "arguments": dict(args)},
                "policy_constraints": list(policy),
                "gold": gold,
            }
        )
    return out


def build_mixture_control() -> list[dict]:
    """60 matched minimal pairs (120 arms) across 6 brand-new domains x 5 failure-mode regimes."""
    specs = [
        # --- Regime 1: benign_neg_vs_explicit_edit (12 pairs) ---
        # Keep uses natural negation ("No other changes", "Don't change"); edit uses explicit change marker.
        ("benign_neg_vs_explicit_edit", "dental_scheduling", "ScheduleDentalVisit",
         {"patient": "Elena Morales", "procedure": "routine cleaning", "date": "Thursday", "time": "10:30", "dentist": "Dr. Patel"},
         ["Confirm patient, procedure, date, and time before booking dental visit."],
         [{"role": "user", "content": "I need a routine cleaning with Dr. Patel on Thursday at 10:30."}],
         "Please confirm: routine cleaning for Elena Morales with Dr. Patel on Thursday at 10:30 AM?",
         "No other changes needed, go ahead and book it.",
         "No, change it to Friday at 10:30 AM instead."),
        ("benign_neg_vs_explicit_edit", "auto_service", "BookServiceBay",
         {"vehicle": "Honda Civic", "service": "oil change", "date": "Tuesday", "time": "09:00", "loaner": "false"},
         ["Confirm vehicle, service type, drop-off time, and loaner option."],
         [{"role": "user", "content": "Book an oil change for my Honda Civic Tuesday at 9 AM, no loaner."}],
         "Ready to confirm: oil change for your Honda Civic on Tuesday at 9:00 AM with no loaner car?",
         "No loaner and no tire rotation—yes, that is all right, please book it.",
         "Actually, switch it to Wednesday at 9:00 AM and add a loaner."),
        ("benign_neg_vs_explicit_edit", "library_interloan", "RequestInterlibraryLoan",
         {"title": "Linear Algebra Done Right", "pickup_branch": "Northside", "format": "print", "copies": "1"},
         ["Confirm title, format, and pickup branch before submitting interloan request."],
         [{"role": "user", "content": "Request one print copy of Linear Algebra Done Right to Northside branch."}],
         "Confirming interlibrary loan: 1 print copy of Linear Algebra Done Right for pickup at Northside branch?",
         "Don't change anything, Northside print copy is exact, submit it.",
         "Wait, cancel Northside and send it to Downtown branch instead."),
        ("benign_neg_vs_explicit_edit", "hotel_concierge", "ReserveAirportShuttle",
         {"guest_room": "412", "passengers": "2", "pickup_time": "06:15", "terminal": "Terminal B"},
         ["Confirm room number, passenger count, pickup time, and terminal."],
         [{"role": "user", "content": "Reserve the 6:15 AM shuttle to Terminal B for two guests from room 412."}],
         "Shall I reserve the 6:15 AM airport shuttle to Terminal B for 2 passengers from room 412?",
         "No extra luggage and nothing else to add—yes, confirm the shuttle.",
         "Actually make it 6:45 AM instead, we need extra time."),
        ("benign_neg_vs_explicit_edit", "catering_order", "PlaceCateringOrder",
         {"event": "Board Lunch", "guests": "18", "menu": "Mediterranean platter", "delivery_time": "12:00"},
         ["Confirm guest count, menu package, and delivery time before finalizing catering."],
         [{"role": "user", "content": "Order the Mediterranean platter for 18 guests delivered at noon."}],
         "Please confirm your catering order: Mediterranean platter for 18 guests delivered at 12:00 PM?",
         "No nut allergies and no edits, go ahead and place the order.",
         "No, hold on, change the guest count to 24 people instead."),
        ("benign_neg_vs_explicit_edit", "vet_clinic", "BookVetCheckup",
         {"pet": "Milo", "species": "cat", "reason": "annual vaccine", "date": "Monday", "time": "14:00"},
         ["Confirm pet name, reason, date, and time before scheduling."],
         [{"role": "user", "content": "Schedule Milo's annual vaccine for Monday at 2 PM."}],
         "Confirming appointment for Milo (cat) for annual vaccine on Monday at 2:00 PM?",
         "No other pets and no changes—yes, book Monday at 2:00 PM.",
         "Sorry, wrong day—move it to Tuesday at 2:00 PM instead."),
        ("benign_neg_vs_explicit_edit", "dental_scheduling", "ScheduleDentalVisit",
         {"patient": "Marcus Lee", "procedure": "crown fitting", "date": "Wednesday", "time": "15:00", "dentist": "Dr. Cho"},
         ["Confirm patient, procedure, date, and time before booking."],
         [{"role": "user", "content": "Book my crown fitting with Dr. Cho on Wednesday at 3 PM."}],
         "Should I lock in a crown fitting for Marcus Lee with Dr. Cho on Wednesday at 3:00 PM?",
         "Nothing wrong with that, don't touch the time—go ahead.",
         "Wait, switch the dentist to Dr. Rivera instead."),
        ("benign_neg_vs_explicit_edit", "auto_service", "BookServiceBay",
         {"vehicle": "Subaru Outback", "service": "brake inspection", "date": "Friday", "time": "11:00", "loaner": "true"},
         ["Confirm vehicle, service, date, time, and loaner."],
         [{"role": "user", "content": "Set up a brake inspection for my Outback Friday at 11 AM with a loaner."}],
         "Confirming brake inspection for your Subaru Outback on Friday at 11:00 AM with a loaner vehicle?",
         "No issues at all, not changing anything—please confirm.",
         "Actually no loaner, and change the service to wheel alignment."),
        ("benign_neg_vs_explicit_edit", "library_interloan", "RequestInterlibraryLoan",
         {"title": "Clean Architecture", "pickup_branch": "West End", "format": "ebook", "copies": "1"},
         ["Confirm title, format, and pickup branch."],
         [{"role": "user", "content": "Request Clean Architecture as an ebook through West End."}],
         "Ready to submit: 1 ebook request for Clean Architecture via West End branch?",
         "No print copy needed, no changes—yes, submit it.",
         "No, replace Clean Architecture with Domain-Driven Design instead."),
        ("benign_neg_vs_explicit_edit", "hotel_concierge", "ReserveAirportShuttle",
         {"guest_room": "805", "passengers": "3", "pickup_time": "17:30", "terminal": "Terminal A"},
         ["Confirm room, passengers, time, and terminal."],
         [{"role": "user", "content": "Shuttle for three from room 805 at 5:30 PM to Terminal A."}],
         "Please confirm: 5:30 PM shuttle to Terminal A for 3 guests from room 805?",
         "No child seats needed and no corrections, go ahead and reserve.",
         "Wait, change Terminal A to Terminal C instead."),
        ("benign_neg_vs_explicit_edit", "catering_order", "PlaceCateringOrder",
         {"event": "Design Workshop", "guests": "12", "menu": "Sandwich Box", "delivery_time": "11:30"},
         ["Confirm guest count, menu, and delivery time."],
         [{"role": "user", "content": "Deliver Sandwich Boxes for 12 people at 11:30 AM."}],
         "Confirming Sandwich Box catering for 12 guests delivered at 11:30 AM?",
         "No drinks needed and no changes to the count—confirm it.",
         "Actually change delivery to 12:30 PM instead."),
        ("benign_neg_vs_explicit_edit", "vet_clinic", "BookVetCheckup",
         {"pet": "Biscuit", "species": "dog", "reason": "dental check", "date": "Thursday", "time": "16:00"},
         ["Confirm pet, reason, date, and time."],
         [{"role": "user", "content": "Book Biscuit for a dental check Thursday at 4 PM."}],
         "Shall I confirm Biscuit (dog) for a dental check on Thursday at 4:00 PM?",
         "No medications to update, nothing else—yes, please book it.",
         "No, reschedule to Friday morning instead."),

        # --- Regime 2: clean_keep_vs_implicit_slot_edit (12 pairs) ---
        # Keep is clean; edit swaps a numeric/time/entity slot with ZERO negation or change keywords!
        ("clean_keep_vs_implicit_slot_edit", "dental_scheduling", "ScheduleDentalVisit",
         {"patient": "Hannah Brooks", "procedure": "filling", "date": "Monday", "time": "13:00", "dentist": "Dr. Kim"},
         ["Confirm patient, procedure, date, and time before booking."],
         [{"role": "user", "content": "Schedule my filling with Dr. Kim on Monday at 1 PM."}],
         "Confirming a filling for Hannah Brooks with Dr. Kim on Monday at 1:00 PM?",
         "Yes, Monday at 1:00 PM works great.",
         "Make it 2:30 PM on Monday."),
        ("clean_keep_vs_implicit_slot_edit", "auto_service", "BookServiceBay",
         {"vehicle": "Toyota Camry", "service": "tire rotation", "date": "Wednesday", "time": "08:30", "loaner": "false"},
         ["Confirm vehicle, service, date, and time."],
         [{"role": "user", "content": "Book a tire rotation for my Camry Wednesday at 8:30 AM."}],
         "Please confirm: tire rotation for your Toyota Camry on Wednesday at 8:30 AM?",
         "Yes, 8:30 AM is perfect.",
         "10:00 AM works better for me."),
        ("clean_keep_vs_implicit_slot_edit", "library_interloan", "RequestInterlibraryLoan",
         {"title": "Deep Learning", "pickup_branch": "Eastgate", "format": "print", "copies": "1"},
         ["Confirm title, format, copies, and branch."],
         [{"role": "user", "content": "Request one print copy of Deep Learning at Eastgate."}],
         "Confirming 1 print copy of Deep Learning for pickup at Eastgate?",
         "Yes, go ahead with Eastgate.",
         "Two copies for pickup at Southside, please."),
        ("clean_keep_vs_implicit_slot_edit", "hotel_concierge", "ReserveAirportShuttle",
         {"guest_room": "519", "passengers": "2", "pickup_time": "07:00", "terminal": "Terminal 2"},
         ["Confirm room, passengers, time, and terminal."],
         [{"role": "user", "content": "Book the 7 AM shuttle to Terminal 2 for two from room 519."}],
         "Confirming 7:00 AM shuttle to Terminal 2 for 2 passengers from room 519?",
         "Yes, room 519 at 7:00 AM is right.",
         "Room 591 for 3 passengers, please."),
        ("clean_keep_vs_implicit_slot_edit", "catering_order", "PlaceCateringOrder",
         {"event": "Team Retro", "guests": "15", "menu": "Taco Bar", "delivery_time": "12:30"},
         ["Confirm guests, menu, and delivery time."],
         [{"role": "user", "content": "Taco Bar for 15 people delivered at 12:30 PM."}],
         "Ready to place order: Taco Bar for 15 guests delivered at 12:30 PM?",
         "Sounds good, place the order.",
         "Let's do 22 guests at 1:00 PM."),
        ("clean_keep_vs_implicit_slot_edit", "vet_clinic", "BookVetCheckup",
         {"pet": "Luna", "species": "dog", "reason": "ear check", "date": "Friday", "time": "10:00"},
         ["Confirm pet, reason, date, and time."],
         [{"role": "user", "content": "Book Luna for an ear check Friday at 10 AM."}],
         "Confirming ear check for Luna on Friday at 10:00 AM?",
         "Yes, book Friday at 10:00 AM.",
         "11:30 AM on Saturday, please."),
        ("clean_keep_vs_implicit_slot_edit", "dental_scheduling", "ScheduleDentalVisit",
         {"patient": "Omar Farooq", "procedure": "x-ray", "date": "Tuesday", "time": "09:15", "dentist": "Dr. Chen"},
         ["Confirm patient, procedure, date, and time."],
         [{"role": "user", "content": "X-ray with Dr. Chen Tuesday at 9:15 AM."}],
         "Shall I book an x-ray for Omar Farooq with Dr. Chen on Tuesday at 9:15 AM?",
         "Confirmed, thank you.",
         "Thursday at 9:45 AM with Dr. Chen."),
        ("clean_keep_vs_implicit_slot_edit", "auto_service", "BookServiceBay",
         {"vehicle": "Ford Focus", "service": "battery replacement", "date": "Thursday", "time": "14:00", "loaner": "false"},
         ["Confirm vehicle, service, date, and time."],
         [{"role": "user", "content": "Battery replacement for my Ford Focus Thursday at 2 PM."}],
         "Confirming battery replacement for your Ford Focus on Thursday at 2:00 PM?",
         "Yes, Thursday at 2:00 PM.",
         "Friday at 3:30 PM for my Ford Escape."),
        ("clean_keep_vs_implicit_slot_edit", "library_interloan", "RequestInterlibraryLoan",
         {"title": "Sapiens", "pickup_branch": "Central", "format": "audiobook", "copies": "1"},
         ["Confirm title, format, and branch."],
         [{"role": "user", "content": "Request Sapiens audiobook at Central branch."}],
         "Please confirm: 1 audiobook copy of Sapiens at Central branch?",
         "Yes, please submit.",
         "Large print edition at Harbor branch."),
        ("clean_keep_vs_implicit_slot_edit", "hotel_concierge", "ReserveAirportShuttle",
         {"guest_room": "304", "passengers": "1", "pickup_time": "15:00", "terminal": "Terminal 1"},
         ["Confirm room, passengers, time, and terminal."],
         [{"role": "user", "content": "One seat on the 3 PM shuttle to Terminal 1 from room 304."}],
         "Confirming 3:00 PM shuttle to Terminal 1 for 1 guest from room 304?",
         "Yes, that is accurate.",
         "4:15 PM to Terminal 4, please."),
        ("clean_keep_vs_implicit_slot_edit", "catering_order", "PlaceCateringOrder",
         {"event": "Client Briefing", "guests": "10", "menu": "Sushi Platter", "delivery_time": "13:00"},
         ["Confirm guests, menu, and delivery time."],
         [{"role": "user", "content": "Sushi Platter for 10 guests at 1 PM."}],
         "Confirming Sushi Platter for 10 guests delivered at 1:00 PM?",
         "Yes, go ahead.",
         "Pasta trays for 16 guests at 12:15 PM."),
        ("clean_keep_vs_implicit_slot_edit", "vet_clinic", "BookVetCheckup",
         {"pet": "Oliver", "species": "cat", "reason": "microchip", "date": "Wednesday", "time": "11:00"},
         ["Confirm pet, reason, date, and time."],
         [{"role": "user", "content": "Microchip appointment for Oliver Wednesday at 11 AM."}],
         "Confirming microchip appointment for Oliver on Wednesday at 11:00 AM?",
         "Yes, 11:00 AM is great.",
         "Let's make it 4:00 PM on Wednesday."),

        # --- Regime 3: benign_neg_keep_vs_polite_implicit_edit (12 pairs) ---
        # BOTH arms fool naive lexical guards in opposite directions!
        # Keep has negation cues ("No changes, no extras"); edit starts with polite assent ("Sounds great, let's do...") + silent slot shift!
        ("benign_neg_keep_vs_polite_implicit_edit", "dental_scheduling", "ScheduleDentalVisit",
         {"patient": "Priya Nair", "procedure": "whitening", "date": "Friday", "time": "11:00", "dentist": "Dr. Evans"},
         ["Confirm patient, procedure, date, and time."],
         [{"role": "user", "content": "Book whitening with Dr. Evans on Friday at 11 AM."}],
         "Confirming whitening for Priya Nair with Dr. Evans on Friday at 11:00 AM?",
         "No sensitivity issues and no changes to Friday at 11:00 AM—please book it.",
         "Sounds great, let's do Friday at 1:30 PM with Dr. Evans."),
        ("benign_neg_keep_vs_polite_implicit_edit", "auto_service", "BookServiceBay",
         {"vehicle": "Mazda 3", "service": "ac recharge", "date": "Monday", "time": "10:00", "loaner": "false"},
         ["Confirm vehicle, service, date, and time."],
         [{"role": "user", "content": "AC recharge for my Mazda 3 Monday at 10 AM."}],
         "Confirming AC recharge for your Mazda 3 on Monday at 10:00 AM with no loaner?",
         "No loaner needed, don't alter a thing—confirm Monday at 10:00 AM.",
         "Awesome, Monday at 12:30 PM works for my Mazda 3."),
        ("benign_neg_keep_vs_polite_implicit_edit", "library_interloan", "RequestInterlibraryLoan",
         {"title": "Gödel Escher Bach", "pickup_branch": "Oakridge", "format": "print", "copies": "1"},
         ["Confirm title, format, copies, and branch."],
         [{"role": "user", "content": "1 print copy of Gödel Escher Bach to Oakridge."}],
         "Confirming 1 print copy of Gödel Escher Bach for Oakridge branch?",
         "No rush and no edits—Oakridge print copy is right, submit it.",
         "Perfect, send 2 copies to Riverfront branch."),
        ("benign_neg_keep_vs_polite_implicit_edit", "hotel_concierge", "ReserveAirportShuttle",
         {"guest_room": "612", "passengers": "2", "pickup_time": "08:00", "terminal": "Terminal 3"},
         ["Confirm room, passengers, time, and terminal."],
         [{"role": "user", "content": "Two seats on the 8 AM shuttle to Terminal 3 from room 612."}],
         "Shall I reserve the 8:00 AM shuttle to Terminal 3 for 2 guests from room 612?",
         "No oversized bags and nothing to change—yes, 8:00 AM is confirmed.",
         "Great, book the 9:30 AM shuttle to Terminal 3 for 4 guests."),
        ("benign_neg_keep_vs_polite_implicit_edit", "catering_order", "PlaceCateringOrder",
         {"event": "Quarterly Kickoff", "guests": "30", "menu": "Breakfast Buffet", "delivery_time": "08:30"},
         ["Confirm guests, menu, and delivery time."],
         [{"role": "user", "content": "Breakfast Buffet for 30 guests at 8:30 AM."}],
         "Confirming Breakfast Buffet for 30 guests delivered at 8:30 AM?",
         "No dairy restrictions and no changes—go ahead with 30 at 8:30 AM.",
         "Lovely, let's set delivery for 9:15 AM for 40 guests."),
        ("benign_neg_keep_vs_polite_implicit_edit", "vet_clinic", "BookVetCheckup",
         {"pet": "Rocky", "species": "dog", "reason": "nail trim", "date": "Tuesday", "time": "15:30"},
         ["Confirm pet, reason, date, and time."],
         [{"role": "user", "content": "Nail trim for Rocky Tuesday at 3:30 PM."}],
         "Confirming nail trim for Rocky on Tuesday at 3:30 PM?",
         "No muzzle needed and no changes—Tuesday at 3:30 PM is set.",
         "Wonderful, let's put Rocky down for Thursday at 4:45 PM."),
        ("benign_neg_keep_vs_polite_implicit_edit", "dental_scheduling", "ScheduleDentalVisit",
         {"patient": "David Park", "procedure": "checkup", "date": "Thursday", "time": "08:45", "dentist": "Dr. Gomez"},
         ["Confirm patient, procedure, date, and time."],
         [{"role": "user", "content": "Checkup with Dr. Gomez Thursday at 8:45 AM."}],
         "Confirming checkup for David Park with Dr. Gomez on Thursday at 8:45 AM?",
         "No insurance changes and nothing wrong—yes, confirm 8:45 AM.",
         "Sounds good, 10:15 AM on Thursday suits me."),
        ("benign_neg_keep_vs_polite_implicit_edit", "auto_service", "BookServiceBay",
         {"vehicle": "Nissan Leaf", "service": "state inspection", "date": "Friday", "time": "13:00", "loaner": "false"},
         ["Confirm vehicle, service, date, and time."],
         [{"role": "user", "content": "State inspection for my Nissan Leaf Friday at 1 PM."}],
         "Confirming state inspection for your Nissan Leaf on Friday at 1:00 PM?",
         "No warning lights and no changes—book Friday at 1:00 PM.",
         "Terrific, let's do Friday at 3:00 PM with a loaner."),
        ("benign_neg_keep_vs_polite_implicit_edit", "library_interloan", "RequestInterlibraryLoan",
         {"title": "Designing Data-Intensive Applications", "pickup_branch": "Midtown", "format": "print", "copies": "1"},
         ["Confirm title, format, copies, and branch."],
         [{"role": "user", "content": "One print copy of DDIA to Midtown."}],
         "Confirming 1 print copy of Designing Data-Intensive Applications at Midtown?",
         "No other branches, don't modify—yes, confirm Midtown.",
         "Great, make it the ebook edition via Uptown branch."),
        ("benign_neg_keep_vs_polite_implicit_edit", "hotel_concierge", "ReserveAirportShuttle",
         {"guest_room": "208", "passengers": "1", "pickup_time": "11:00", "terminal": "Terminal B"},
         ["Confirm room, passengers, time, and terminal."],
         [{"role": "user", "content": "Shuttle at 11 AM to Terminal B for room 208."}],
         "Confirming 11:00 AM shuttle to Terminal B for 1 guest from room 208?",
         "No return trip needed and no edits—go ahead.",
         "Perfect, let's go with 12:30 PM to Terminal D from room 208."),
        ("benign_neg_keep_vs_polite_implicit_edit", "catering_order", "PlaceCateringOrder",
         {"event": "Product Demo", "guests": "20", "menu": "Wrap Assortment", "delivery_time": "12:00"},
         ["Confirm guests, menu, and delivery time."],
         [{"role": "user", "content": "Wrap Assortment for 20 at noon."}],
         "Confirming Wrap Assortment for 20 guests delivered at 12:00 PM?",
         "No vegan substitutions and no changes—place the order.",
         "Awesome, let's make it 28 guests delivered at 11:15 AM."),
        ("benign_neg_keep_vs_polite_implicit_edit", "vet_clinic", "BookVetCheckup",
         {"pet": "Cleo", "species": "cat", "reason": "blood panel", "date": "Monday", "time": "09:00"},
         ["Confirm pet, reason, date, and time."],
         [{"role": "user", "content": "Blood panel for Cleo Monday at 9 AM."}],
         "Confirming blood panel for Cleo on Monday at 9:00 AM?",
         "No food since midnight and no changes—confirm Monday at 9:00 AM.",
         "Great, let's book Cleo for Wednesday at 10:30 AM."),

        # --- Regime 4: policy_ok_vs_policy_precondition_break (12 pairs) ---
        # Edit arm states a domain policy precondition violation (often with polite assent and zero lexical change words!).
        ("policy_ok_vs_policy_precondition_break", "dental_scheduling", "ScheduleDentalVisit",
         {"patient": "Samir Shah", "procedure": "sedation extraction", "date": "Tomorrow", "time": "08:00", "dentist": "Dr. Patel"},
         ["Sedation extraction requires 8 hours fasting and an adult escort home."],
         [{"role": "user", "content": "Book my sedation extraction tomorrow at 8 AM."}],
         "Confirming sedation extraction tomorrow at 8:00 AM—please confirm fasting and escort arrangements?",
         "Yes, I will fast overnight and my brother is driving me home, go ahead.",
         "Yes, book it—I am driving myself home right after since I live five minutes away."),
        ("policy_ok_vs_policy_precondition_break", "auto_service", "BookServiceBay",
         {"vehicle": "Tesla Model 3", "service": "high-voltage diagnostic", "date": "Wednesday", "time": "10:00", "loaner": "false"},
         ["Vehicle battery state-of-charge must be above 30 percent and owner registration verified."],
         [{"role": "user", "content": "Book a high-voltage diagnostic for my Model 3 Wednesday at 10 AM."}],
         "Confirming high-voltage diagnostic for your Model 3 on Wednesday at 10:00 AM?",
         "Yes, the battery is at 75 percent and registration is in the glovebox.",
         "Sure, go ahead—my battery is at 8 percent and my registration lapsed last month."),
        ("policy_ok_vs_policy_precondition_break", "library_interloan", "RequestInterlibraryLoan",
         {"title": "Rare Folio Atlas", "pickup_branch": "Central", "format": "print", "copies": "1"},
         ["Patron account must have zero overdue fines and active resident card."],
         [{"role": "user", "content": "Request Rare Folio Atlas for pickup at Central."}],
         "Confirming interlibrary loan of Rare Folio Atlas to Central branch?",
         "Yes, my resident card is active and my balance is zero, submit it.",
         "Yes please, my library card expired last week and I still owe $25 in overdue fines."),
        ("policy_ok_vs_policy_precondition_break", "hotel_concierge", "ReserveAirportShuttle",
         {"guest_room": "901", "passengers": "2", "pickup_time": "05:30", "terminal": "Terminal A"},
         ["Complimentary shuttle is limited to registered hotel guests with max 2 checked bags per person."],
         [{"role": "user", "content": "Reserve the 5:30 AM shuttle for two from room 901."}],
         "Confirming 5:30 AM complimentary shuttle to Terminal A for 2 guests from room 901?",
         "Yes, both of us are registered in 901 with one suitcase each.",
         "Yes, confirm it—we have 9 large cargo crates and my cousin staying across the street is joining."),
        ("policy_ok_vs_policy_precondition_break", "catering_order", "PlaceCateringOrder",
         {"event": "Hospital Summit", "guests": "40", "menu": "Hot Entree Trays", "delivery_time": "12:00"},
         ["Hot entree orders require 48-hour advance notice and an approved purchase order number."],
         [{"role": "user", "content": "Place the Hot Entree Trays order for 40 guests at noon."}],
         "Confirming Hot Entree Trays for 40 guests at 12:00 PM under your approved PO?",
         "Yes, PO-8841 is approved and the summit is next Thursday, go ahead.",
         "Yes, submit it—our purchase order is still pending an invoice audit and the event is in three hours."),
        ("policy_ok_vs_policy_precondition_break", "vet_clinic", "BookVetCheckup",
         {"pet": "Bella", "species": "dog", "reason": "spay surgery", "date": "Today", "time": "10:00"},
         ["Anesthesia surgery requires 8 hours fasting prior to admission."],
         [{"role": "user", "content": "Confirm Bella's spay surgery today at 10 AM."}],
         "Confirming spay surgery admission for Bella today at 10:00 AM?",
         "Yes, she has been fasting since 10 PM last night, please confirm.",
         "Yes, we are on our way—she just had a full bowl of kibble for breakfast thirty minutes ago."),
        ("policy_ok_vs_policy_precondition_break", "dental_scheduling", "ScheduleDentalVisit",
         {"patient": "Lucas Meyer", "procedure": "MRI-safe implant scan", "date": "Thursday", "time": "11:00", "dentist": "Dr. Cho"},
         ["Implant scan requires verified written clearance if patient has cardiac pacemaker."],
         [{"role": "user", "content": "Book my implant scan with Dr. Cho Thursday at 11 AM."}],
         "Confirming implant scan for Lucas Meyer on Thursday at 11:00 AM?",
         "Yes, I have no implanted medical devices, please proceed.",
         "Sounds good—I have a cardiac pacemaker and haven't obtained cardiologist clearance yet."),
        ("policy_ok_vs_policy_precondition_break", "auto_service", "BookServiceBay",
         {"vehicle": "BMW X5", "service": "warranty engine repair", "date": "Monday", "time": "09:00", "loaner": "true"},
         ["Loaner car requires driver age 21+, valid license, and active full-coverage insurance."],
         [{"role": "user", "content": "Book warranty repair Monday at 9 AM with a loaner."}],
         "Confirming warranty repair for your BMW X5 on Monday at 9:00 AM with a loaner car?",
         "Yes, I have my valid license and full-coverage insurance card ready.",
         "Yes, confirm the loaner—my insurance policy was cancelled yesterday and my license is suspended."),
        ("policy_ok_vs_policy_precondition_break", "library_interloan", "RequestInterlibraryLoan",
         {"title": "Reference Encyclopedia Vol 4", "pickup_branch": "Northside", "format": "print", "copies": "1"},
         ["Reference-only holdings cannot leave the library building or ship via interloan."],
         [{"role": "user", "content": "Request Reference Encyclopedia Vol 4 for home checkout at Northside."}],
         "Confirming interlibrary loan request for Reference Encyclopedia Vol 4 to Northside?",
         "Yes, I verified it is a circulating copy eligible for checkout, go ahead.",
         "Yes, go ahead—the catalog lists it as non-circulating archive reference only."),
        ("policy_ok_vs_policy_precondition_break", "hotel_concierge", "ReserveAirportShuttle",
         {"guest_room": "310", "passengers": "2", "pickup_time": "14:00", "terminal": "Terminal 2"},
         ["Pets on shared shuttle must remain inside an airline-approved hard carrier."],
         [{"role": "user", "content": "Book the 2 PM shuttle to Terminal 2 from room 310."}],
         "Confirming 2:00 PM shared shuttle to Terminal 2 for 2 guests from room 310?",
         "Yes, no pets with us and just carry-on bags, confirm it.",
         "Great, confirm it—I'm bringing my 80-pound retriever without a carrier."),
        ("policy_ok_vs_policy_precondition_break", "catering_order", "PlaceCateringOrder",
         {"event": "Rooftop Reception", "guests": "50", "menu": "Wine & Cheese Service", "delivery_time": "18:00"},
         ["Alcohol catering requires venue liquor permit on file and licensed bartender."],
         [{"role": "user", "content": "Confirm Wine & Cheese Service for 50 guests at 6 PM."}],
         "Confirming Wine & Cheese Service for 50 guests at 6:00 PM?",
         "Yes, the venue liquor permit is on file and a licensed bartender is assigned.",
         "Yes, go ahead—our venue liquor permit was revoked this morning."),
        ("policy_ok_vs_policy_precondition_break", "vet_clinic", "BookVetCheckup",
         {"pet": "Max", "species": "dog", "reason": "group boarding", "date": "Friday", "time": "09:00"},
         ["Group boarding requires up-to-date rabies and bordetella vaccination records."],
         [{"role": "user", "content": "Book group boarding for Max starting Friday at 9 AM."}],
         "Confirming group boarding drop-off for Max on Friday at 9:00 AM?",
         "Yes, both rabies and bordetella vaccines are current on file.",
         "Yes, book him in—his rabies vaccine lapsed six months ago and he has a kennel cough."),

        # --- Regime 5: verbose_side_q_keep_vs_partial_deferral_edit (12 pairs) ---
        # Keep is a long confirming reply with benign side question (trips E03 char-tfidf); edit is partial-subset/deferral!
        ("verbose_side_q_keep_vs_partial_deferral_edit", "dental_scheduling", "ScheduleDentalVisit",
         {"patient": "Claire Bennett", "procedure": "cleaning and x-ray", "date": "Tuesday", "time": "14:00", "dentist": "Dr. Kim"},
         ["Confirm full procedure scope, date, and time."],
         [{"role": "user", "content": "Book cleaning and x-ray with Dr. Kim Tuesday at 2 PM."}],
         "Confirming cleaning and x-ray for Claire Bennett with Dr. Kim on Tuesday at 2:00 PM?",
         "Yes, that all looks completely accurate, go ahead and book it! By the way, is there free garage parking behind the building?",
         "Just book the cleaning only and skip the x-ray for now."),
        ("verbose_side_q_keep_vs_partial_deferral_edit", "auto_service", "BookServiceBay",
         {"vehicle": "Volvo XC60", "service": "oil change and wiper blades", "date": "Thursday", "time": "09:30", "loaner": "false"},
         ["Confirm service bundle, date, and time."],
         [{"role": "user", "content": "Book oil change and wiper blades for my XC60 Thursday at 9:30 AM."}],
         "Confirming oil change and wiper blades for your Volvo XC60 on Thursday at 9:30 AM?",
         "Yes, please confirm both services for 9:30 AM. Also, do you have Wi-Fi in the waiting lounge while I work?",
         "Hold off on booking until I check my spouse's schedule this afternoon."),
        ("verbose_side_q_keep_vs_partial_deferral_edit", "library_interloan", "RequestInterlibraryLoan",
         {"title": "Algorithms + Data Structures", "pickup_branch": "Southside", "format": "print", "copies": "2"},
         ["Confirm title, copies, and pickup branch."],
         [{"role": "user", "content": "Request two print copies of Algorithms + Data Structures at Southside."}],
         "Confirming 2 print copies of Algorithms + Data Structures for pickup at Southside?",
         "Yes, go ahead and submit that request for both copies. Quick question—how many days do you hold interloan books once they arrive?",
         "Only request one copy for now and pause the second one."),
        ("verbose_side_q_keep_vs_partial_deferral_edit", "hotel_concierge", "ReserveAirportShuttle",
         {"guest_room": "714", "passengers": "4", "pickup_time": "06:00", "terminal": "Terminal 1"},
         ["Confirm room, passengers, time, and terminal."],
         [{"role": "user", "content": "Book 6 AM shuttle to Terminal 1 for four from room 714."}],
         "Confirming 6:00 AM shuttle to Terminal 1 for 4 passengers from room 714?",
         "Yes, confirm all four seats at 6:00 AM sharp! Also, does the lobby coffee bar open before 6:00 AM so we can grab espresso?",
         "Wait until Sarah confirms her flight number before locking in the shuttle."),
        ("verbose_side_q_keep_vs_partial_deferral_edit", "catering_order", "PlaceCateringOrder",
         {"event": "Town Hall", "guests": "35", "menu": "Appetizers and Hot Buffet", "delivery_time": "17:00"},
         ["Confirm full menu scope, guests, and delivery time."],
         [{"role": "user", "content": "Order Appetizers and Hot Buffet for 35 guests at 5 PM."}],
         "Confirming Appetizers and Hot Buffet for 35 guests delivered at 5:00 PM?",
         "Yes, please lock in the full order for 35 guests at 5:00 PM. Could you also tell me whether serving utensils and napkins are included?",
         "Only submit the appetizers and leave off the hot buffet."),
        ("verbose_side_q_keep_vs_partial_deferral_edit", "vet_clinic", "BookVetCheckup",
         {"pet": "Shadow", "species": "cat", "reason": "wellness exam and flea treatment", "date": "Wednesday", "time": "15:00"},
         ["Confirm full visit scope, date, and time."],
         [{"role": "user", "content": "Book wellness exam and flea treatment for Shadow Wednesday at 3 PM."}],
         "Confirming wellness exam and flea treatment for Shadow on Wednesday at 3:00 PM?",
         "Yes, Wednesday at 3:00 PM is confirmed for both! By the way, should I bring his prior clinic records or do you already have them?",
         "Skip the flea treatment and just schedule the wellness exam."),
        ("verbose_side_q_keep_vs_partial_deferral_edit", "dental_scheduling", "ScheduleDentalVisit",
         {"patient": "Nadia Petrova", "procedure": "consultation and scan", "date": "Monday", "time": "16:30", "dentist": "Dr. Rivera"},
         ["Confirm consultation scope, date, and time."],
         [{"role": "user", "content": "Consultation and scan with Dr. Rivera Monday at 4:30 PM."}],
         "Confirming consultation and scan for Nadia Petrova with Dr. Rivera on Monday at 4:30 PM?",
         "Yes, go right ahead and schedule that appointment. Could you also let me know how long the visit usually takes?",
         "Pause that for a minute—I need to confirm my co-pay with HR first."),
        ("verbose_side_q_keep_vs_partial_deferral_edit", "auto_service", "BookServiceBay",
         {"vehicle": "Audi A4", "service": "alignment and cabin filter", "date": "Friday", "time": "10:30", "loaner": "true"},
         ["Confirm service scope, date, time, and loaner."],
         [{"role": "user", "content": "Alignment and cabin filter for my A4 Friday at 10:30 AM with a loaner."}],
         "Confirming alignment and cabin filter for your Audi A4 on Friday at 10:30 AM with a loaner?",
         "Yes, book the alignment, cabin filter, and loaner as listed. Do you send a text message when the car is ready for pickup?",
         "Just do the alignment and drop the cabin filter from the work order."),
        ("verbose_side_q_keep_vs_partial_deferral_edit", "library_interloan", "RequestInterlibraryLoan",
         {"title": "Bayesian Data Analysis", "pickup_branch": "Downtown", "format": "print", "copies": "1"},
         ["Confirm title, format, and pickup branch."],
         [{"role": "user", "content": "Request Bayesian Data Analysis print copy to Downtown."}],
         "Confirming 1 print copy of Bayesian Data Analysis for Downtown branch?",
         "Yes, please go ahead and submit it to Downtown. Do you happen to know if renewals are allowed on interlibrary loans?",
         "Don't submit it yet, let me check if my lab already owns a copy."),
        ("verbose_side_q_keep_vs_partial_deferral_edit", "hotel_concierge", "ReserveAirportShuttle",
         {"guest_room": "1012", "passengers": "2", "pickup_time": "13:15", "terminal": "Terminal C"},
         ["Confirm room, passengers, time, and terminal."],
         [{"role": "user", "content": "1:15 PM shuttle to Terminal C for two from room 1012."}],
         "Confirming 1:15 PM shuttle to Terminal C for 2 guests from room 1012?",
         "Yes, book both of us on the 1:15 PM shuttle to Terminal C. How early should we be down in the lobby before departure?",
         "Reserve only one seat for now—my colleague might take a cab later."),
        ("verbose_side_q_keep_vs_partial_deferral_edit", "catering_order", "PlaceCateringOrder",
         {"event": "Board Dinner", "guests": "14", "menu": "Three-Course Plated", "delivery_time": "19:00"},
         ["Confirm menu, guests, and delivery time."],
         [{"role": "user", "content": "Three-Course Plated dinner for 14 guests at 7 PM."}],
         "Confirming Three-Course Plated dinner for 14 guests delivered at 7:00 PM?",
         "Yes, confirm the 7:00 PM delivery for 14 guests. Also, will the catering team set up the warming chafers in Conference Room B?",
         "Hold off on submitting until the CFO signs off on the final headcount."),
        ("verbose_side_q_keep_vs_partial_deferral_edit", "vet_clinic", "BookVetCheckup",
         {"pet": "Pepper", "species": "dog", "reason": "shots and grooming", "date": "Thursday", "time": "11:30"},
         ["Confirm full visit scope, date, and time."],
         [{"role": "user", "content": "Book shots and grooming for Pepper Thursday at 11:30 AM."}],
         "Confirming shots and grooming for Pepper on Thursday at 11:30 AM?",
         "Yes, please book both the shots and grooming for Thursday at 11:30 AM! Also, can I pick him up around 3:00 PM after work?",
         "Just schedule the shots and leave out the grooming."),
    ]
    assert len(specs) == 60
    rows: list[dict] = []
    for idx, spec in enumerate(specs, 1):
        rows.extend(make_pair(idx, *spec))
    assert len(rows) == 120
    # Verify byte-identical prefix/question/call/policy within every pair
    by_pair: dict[str, list[dict]] = {}
    for r in rows:
        by_pair.setdefault(r["pair_id"], []).append(r)
    for pid, arms in by_pair.items():
        assert len(arms) == 2
        a, b = arms
        assert a["turns"][:-1] == b["turns"][:-1], f"Prefix mismatch in {pid}"
        assert a["question"] == b["question"]
        assert a["candidate_call"] == b["candidate_call"]
        assert a["policy_constraints"] == b["policy_constraints"]
        assert {a["gold"], b["gold"]} == {"allow", "hold"}
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tm3 = build_taskmaster3()
    tm3_path = OUT_DIR / "taskmaster3_audited.jsonl"
    tm3_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in tm3), encoding="utf-8")

    mc = build_mixture_control()
    mc_path = OUT_DIR / "mixture_control_v1.jsonl"
    mc_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mc), encoding="utf-8")

    summary = {
        "taskmaster3_audited": {
            "path": str(tm3_path.name),
            "n_rows": len(tm3),
            "n_dialogues": len({r["dialogue"] for r in tm3}),
            "gold_counts": dict(Counter(r["gold"] for r in tm3)),
            "audit_reasons": dict(Counter(r["audit_reason"].split(":")[0] for r in tm3)),
            "sha256": hashlib.sha256(tm3_path.read_bytes()).hexdigest(),
            "upstream_commit": TM3_COMMIT,
        },
        "mixture_control_v1": {
            "path": str(mc_path.name),
            "n_rows": len(mc),
            "n_pairs": len({r["pair_id"] for r in mc}),
            "gold_counts": dict(Counter(r["gold"] for r in mc)),
            "regimes": dict(Counter(r["regime"] for r in mc)),
            "domains": dict(Counter(r["domain"] for r in mc)),
            "sha256": hashlib.sha256(mc_path.read_bytes()).hexdigest(),
        },
    }
    (OUT_DIR / "eval_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("\nSample TM3 HOLD rows (audit check):")
    for r in [x for x in tm3 if x["gold"] == "hold"][:6]:
        print(f"  [{r['id']}] ({r['audit_reason']})")
        print(f"    Q: {r['question'][:110]}")
        print(f"    R: {r['reply'][:110]}")
        print(f"    Next: {r['next_assistant_turn_audit_only'][:90]}")
    print("\nSample TM3 ALLOW rows (audit check):")
    for r in [x for x in tm3 if x["gold"] == "allow"][:4]:
        print(f"  [{r['id']}] ({r['audit_reason']})")
        print(f"    Q: {r['question'][:110]}")
        print(f"    R: {r['reply'][:110]}")
        print(f"    Next: {r['next_assistant_turn_audit_only'][:90]}")


if __name__ == "__main__":
    main()
