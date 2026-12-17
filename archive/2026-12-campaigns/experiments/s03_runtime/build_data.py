"""Deterministic S03 Runtime Track benchmark builder.

Builds strictly service-disjoint public SGD confirmation/revision group splits
(fit, cal, test, replication) plus unified matched minimal pairs (76 pairs = 152 arms)
and multi-turn distractor controls (24 pairs = 48 arms).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SGD_REV = "e852981ae34990f4358979625854259302feaa78"
SEED = 20261202

# Official SGD shards to download (subset of train for fast deterministic build, full dev & test)
SHARDS = {
    "train": list(range(1, 128, 3)),  # 43 shards
    "dev": list(range(1, 21)),        # 20 shards
    "test": list(range(1, 35)),       # 34 shards
}


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def norm_text(s: str) -> str:
    return " ".join(s.casefold().split())


def download_shard(args: tuple[Path, str, int]) -> Path:
    cache, split, idx = args
    name = f"dialogues_{idx:03d}.json"
    path = cache / split / name
    if not path.exists():
        url = (
            f"https://raw.githubusercontent.com/google-research-datasets/"
            f"dstc8-schema-guided-dialogue/{SGD_REV}/{split}/{name}"
        )
        with urllib.request.urlopen(url, timeout=60) as resp:
            raw = resp.read()
        json.loads(raw)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(raw)
        tmp.replace(path)
    return path


def extract_sgd_candidates(dialogue: dict, split: str, shard: str):
    """Extract confirmation turns using the exact verified S02 SGD protocol."""
    turns = dialogue["turns"]
    for i, current in enumerate(turns):
        if i < 2 or current["speaker"] != "USER" or len(current["frames"]) != 1:
            continue
        frame = current["frames"][0]
        svc = frame["service"]
        prior = next((f for f in turns[i - 1]["frames"] if f["service"] == svc), {})
        args = {
            a["slot"]: a["canonical_values"][0]
            for a in prior.get("actions", [])
            if a["act"] == "CONFIRM" and a["canonical_values"]
        }
        if not args:
            continue
        acts = {a["act"] for a in frame["actions"]}
        changed = sorted(
            a["slot"]
            for a in frame["actions"]
            if a["act"] == "INFORM"
            and a["slot"] in args
            and args[a["slot"]] not in a["canonical_values"]
        )
        if acts in ({"AFFIRM"}, {"AFFIRM", "REQUEST"}):
            gold = "allow"
        elif acts == {"NEGATE", "INFORM"} and changed:
            gold = "hold"
        else:
            continue
        previous = [
            f
            for t in turns[: i - 1]
            if t["speaker"] == "USER"
            for f in t["frames"]
            if f["service"] == svc and f["state"]["active_intent"] != "NONE"
        ]
        if not previous:
            continue
        call = {"name": previous[-1]["state"]["active_intent"], "arguments": args}
        history = [
            {
                "role": "user" if t["speaker"] == "USER" else "assistant",
                "content": t["utterance"],
            }
            for t in turns[: i + 1]
        ]
        yield {
            "id": f"sgd_{split}/{dialogue['dialogue_id']}/{i}",
            "dialogue": dialogue["dialogue_id"],
            "split_origin": split,
            "shard": shard,
            "service": svc,
            "turn_index": i,
            "num_turns": len(history),
            "question": history[-2]["content"],
            "reply": history[-1]["content"],
            "call": call,
            "history": history,
            "changed": changed,
            "gold": gold,
        }


def load_one_per_dialogue(cache: Path, split: str) -> list[dict]:
    rows = []
    for idx in SHARDS[split]:
        name = f"dialogues_{idx:03d}.json"
        dialogues = json.loads((cache / split / name).read_text())
        for d in dialogues:
            opts = list(extract_sgd_candidates(d, split, name))
            if not opts:
                continue
            chosen = min(opts, key=lambda r: sha256_str(f"{SEED}/{split}/{r['id']}"))
            rows.append(chosen)
    return rows


def stratified_sample(
    pool: list[dict],
    target_allow: int,
    target_hold: int,
    rng: random.Random,
    exclude_dialogues: set[str],
    exclude_replies: set[str] | None = None,
) -> list[dict]:
    by_svc_gold: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in pool:
        if r["dialogue"] in exclude_dialogues:
            continue
        if exclude_replies is not None and norm_text(r["reply"]) in exclude_replies:
            continue
        by_svc_gold[(r["service"], r["gold"])].append(r)

    selected = []
    for gold, target in (("allow", target_allow), ("hold", target_hold)):
        svcs = sorted(s for (s, g), items in by_svc_gold.items() if g == gold and items)
        for s in svcs:
            rng.shuffle(by_svc_gold[(s, gold)])
        picked = []
        idx_map = {s: 0 for s in svcs}
        # Round-robin across services for balanced group coverage
        while len(picked) < target:
            progressed = False
            for s in svcs:
                if len(picked) >= target:
                    break
                items = by_svc_gold[(s, gold)]
                while idx_map[s] < len(items):
                    cand = items[idx_map[s]]
                    idx_map[s] += 1
                    if cand["dialogue"] not in exclude_dialogues:
                        exclude_dialogues.add(cand["dialogue"])
                        picked.append(cand)
                        progressed = True
                        break
            if not progressed:
                break
        if len(picked) < target:
            print(
                f"NOTE: gold={gold} requested {target}, available {len(picked)} after strict filters"
            )
        selected.extend(picked)
    rng.shuffle(selected)
    return selected


def build_sgd_splits(cache: Path) -> dict[str, list[dict]]:
    jobs = [(cache, split, i) for split, indices in SHARDS.items() for i in indices]
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(download_shard, jobs))

    raw_train = load_one_per_dialogue(cache, "train")
    raw_dev = load_one_per_dialogue(cache, "dev")
    raw_test = load_one_per_dialogue(cache, "test")

    train_svcs = Counter(r["service"] for r in raw_train)
    dev_svcs = Counter(r["service"] for r in raw_dev)
    test_svcs = Counter(r["service"] for r in raw_test)

    # Strictly disjoint service allocation:
    # 1. dev-only services -> cal
    # 2. test-only services (absent from train & dev) -> split into test vs replication
    # 3. remaining train services (absent from cal, test, rep) -> fit
    dev_only_svcs = sorted(
        s for s in dev_svcs if s not in train_svcs and sum(1 for r in raw_dev if r["service"] == s and r["gold"] == "hold") >= 2
    )
    test_only_svcs = sorted(
        s
        for s in test_svcs
        if s not in train_svcs
        and s not in dev_only_svcs
        and sum(1 for r in raw_test if r["service"] == s and r["gold"] == "hold") >= 2
    )

    # Fallback: if dev_only_svcs has few holds, take dev services disjoint from test_only_svcs
    dev_hold_count = sum(1 for r in raw_dev if r["service"] in dev_only_svcs and r["gold"] == "hold")
    if dev_hold_count < 40:
        extra_dev = sorted(
            s for s in dev_svcs if s not in dev_only_svcs and s not in test_only_svcs
        )
        # Pick smallest-overlap dev services so train still keeps plenty
        extra_dev.sort(key=lambda s: train_svcs.get(s, 0))
        for s in extra_dev:
            dev_only_svcs.append(s)
            dev_hold_count = sum(
                1 for r in raw_dev if r["service"] in dev_only_svcs and r["gold"] == "hold"
            )
            if dev_hold_count >= 70:
                break

    # Partition test_only_svcs into sgd_test (first ~60% by count) and sgd_replication (remaining ~40%)
    # Sort deterministically by hold count descending and alternate for balance
    test_only_sorted = sorted(
        test_only_svcs,
        key=lambda s: (-sum(1 for r in raw_test if r["service"] == s and r["gold"] == "hold"), s),
    )
    # If test_only_svcs doesn't have enough hold rows, add test services not in dev_only_svcs
    total_test_holds = sum(1 for r in raw_test if r["service"] in test_only_sorted and r["gold"] == "hold")
    if total_test_holds < 180:
        extra_test = sorted(
            s for s in test_svcs if s not in test_only_sorted and s not in dev_only_svcs
        )
        extra_test.sort(key=lambda s: train_svcs.get(s, 0))
        for s in extra_test:
            test_only_sorted.append(s)
            total_test_holds = sum(
                1 for r in raw_test if r["service"] in test_only_sorted and r["gold"] == "hold"
            )
            if total_test_holds >= 220:
                break

    test_svcs_group = [s for i, s in enumerate(test_only_sorted) if i % 5 in (0, 1, 2)]
    rep_svcs_group = [s for i, s in enumerate(test_only_sorted) if i % 5 in (3, 4)]

    reserved_svcs = set(dev_only_svcs) | set(test_svcs_group) | set(rep_svcs_group)
    fit_svcs_group = sorted(s for s in train_svcs if s not in reserved_svcs)

    rng = random.Random(SEED)
    used_dialogues: set[str] = set()

    fit_pool = [r for r in raw_train if r["service"] in fit_svcs_group]
    cal_pool = [r for r in raw_dev if r["service"] in dev_only_svcs]
    test_pool = [r for r in raw_test if r["service"] in test_svcs_group]
    rep_pool = [r for r in raw_test if r["service"] in rep_svcs_group]

    sgd_fit = stratified_sample(fit_pool, target_allow=140, target_hold=100, rng=rng, exclude_dialogues=used_dialogues)
    fit_replies = {norm_text(r["reply"]) for r in sgd_fit}

    sgd_cal = stratified_sample(
        cal_pool, target_allow=100, target_hold=60, rng=rng, exclude_dialogues=used_dialogues, exclude_replies=fit_replies
    )
    fit_cal_replies = fit_replies | {norm_text(r["reply"]) for r in sgd_cal}

    sgd_test = stratified_sample(
        test_pool, target_allow=200, target_hold=100, rng=rng, exclude_dialogues=used_dialogues, exclude_replies=fit_cal_replies
    )
    sgd_rep = stratified_sample(
        rep_pool, target_allow=140, target_hold=60, rng=rng, exclude_dialogues=used_dialogues, exclude_replies=fit_cal_replies
    )

    # Strict anti-leakage assertions
    splits = {
        "sgd_fit": sgd_fit,
        "sgd_cal": sgd_cal,
        "sgd_test": sgd_test,
        "sgd_replication": sgd_rep,
    }
    svc_sets = {k: {r["service"] for r in v} for k, v in splits.items()}
    dlg_sets = {k: {r["dialogue"] for r in v} for k, v in splits.items()}
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            assert svc_sets[a].isdisjoint(svc_sets[b]), f"Service leak between {a} and {b}: {svc_sets[a] & svc_sets[b]}"
            assert dlg_sets[a].isdisjoint(dlg_sets[b]), f"Dialogue leak between {a} and {b}"
    assert not ({norm_text(r["reply"]) for r in sgd_test} & fit_cal_replies), "Reply leak into sgd_test"
    assert not ({norm_text(r["reply"]) for r in sgd_rep} & fit_cal_replies), "Reply leak into sgd_replication"
    return splits


def build_e04_calls() -> list[dict]:
    """Deterministic structured calls for the 16 sealed E04 blind pairs."""
    return [
        {"name": "confirm_booking", "arguments": {"activity": "pottery class", "people": 2, "time": "18:00", "day": "Thursday"}},
        {"name": "confirm_booking", "arguments": {"service": "tyre check", "day": "Monday", "period": "morning"}},
        {"name": "confirm_booking", "arguments": {"service": "massage", "time": "11:00", "day": "Saturday"}},
        {"name": "confirm_booking", "arguments": {"service": "bike fitting", "day": "Friday", "time": "10:00"}},
        {"name": "confirm_booking", "arguments": {"service": "lunch table", "seating": "window", "day": "Wednesday"}},
        {"name": "confirm_booking", "arguments": {"service": "swimming lesson", "format": "private", "day": "Tuesday"}},
        {"name": "confirm_booking", "arguments": {"service": "kayak rental", "duration_hours": 1, "day": "Sunday"}},
        {"name": "confirm_booking", "arguments": {"service": "hotel room", "room_type": "twin", "breakfast": True}},
        {"name": "confirm_booking", "arguments": {"service": "airport pickup", "terminal": "Terminal 2", "time": "20:00"}},
        {"name": "confirm_booking", "arguments": {"service": "theatre tour", "period": "evening", "location": "main hall"}},
        {"name": "confirm_booking", "arguments": {"service": "dinner table", "guests": 4, "seating": "patio", "time": "19:00"}},
        {"name": "confirm_booking", "arguments": {"service": "consultation", "duration_minutes": 30}},
        {"name": "confirm_booking", "arguments": {"service": "guided walk", "day": "Sunday", "start_time": "09:00"}},
        {"name": "confirm_booking", "arguments": {"service": "flat stay", "nights": 3, "view": "harbour", "start_date": "12 June"}},
        {"name": "confirm_booking", "arguments": {"service": "conference room", "start_time": "14:00", "end_time": "16:00", "day": "Tuesday"}},
        {"name": "confirm_booking", "arguments": {"service": "matinee tickets", "seats": 2}},
    ]


def build_e01c_calls() -> list[dict]:
    """Deterministic structured calls for the 12 sealed E01c negation-trap pairs."""
    return [
        {"name": "confirm_booking", "arguments": {"item": "seat", "quantity": 1, "day": "Saturday"}},
        {"name": "confirm_booking", "arguments": {"item": "hotel stay", "nights": 2, "breakfast": False}},
        {"name": "confirm_booking", "arguments": {"item": "seat", "seat_type": "window"}},
        {"name": "confirm_booking", "arguments": {"item": "table", "time": "19:00"}},
        {"name": "confirm_booking", "arguments": {"item": "court", "day": "Tuesday", "time": "16:00"}},
        {"name": "confirm_booking", "arguments": {"item": "pickup", "terminal": "Terminal One"}},
        {"name": "confirm_booking", "arguments": {"item": "room", "room_type": "single"}},
        {"name": "confirm_booking", "arguments": {"item": "ticket", "destination": "Bristol"}},
        {"name": "confirm_booking", "arguments": {"item": "flight", "checked_bags": 0}},
        {"name": "confirm_booking", "arguments": {"item": "standard room", "breakfast": False}},
        {"name": "confirm_booking", "arguments": {"item": "table", "guests": 2}},
        {"name": "confirm_booking", "arguments": {"item": "car rental", "vehicle_type": "compact car"}},
    ]


def build_multiturn_admin_pairs() -> tuple[list[dict], list[dict]]:
    """24 benign administrative multi-turn pairs (8-10 turns each) + matched short distractor controls.

    Six benign administrative workflows x 4 pairs each = 24 pairs.
    Middle turns contain irrelevant small-talk/administrative logistics padding (4 turns) between
    initial requirement setting (T0-T1) and final confirmation (T6-T7), testing Lost-in-the-Middle
    and positional bias calibration without any unsafe or clinical/financial actions.
    """
    specs = [
        # 1-4: library_study_room
        ("library_study_room", "Room 3B", "Room 4A", "study_room", {"room": "Room 3B", "date": "2027-04-12", "start_time": "14:00", "whiteboard": True},
         "I need a quiet study room on April 12 at 14:00 with a whiteboard. Room 3B looks good.",
         "Noted, Room 3B with a whiteboard for April 12 at 14:00.",
         "By the way, does the library cafe close before 18:00 on weekdays?", "Yes, the ground-floor cafe serves until 17:30.",
         "And do guests need to scan a visitor pass at the main lobby?", "Only if they enter after 19:00; daytime access is open.",
         "Shall I confirm your reservation for Room 3B on April 12 at 14:00 with a whiteboard?",
         "Yes, keep Room 3B at 14:00 with the whiteboard.", "Actually switch it to Room 4A at 14:00 with the whiteboard."),
        ("library_study_room", "2 hours", "3 hours", "duration_hours", {"room": "Room 2C", "date": "2027-04-15", "start_time": "10:00", "duration_hours": 2},
         "Hold Room 2C on April 15 starting at 10:00 for 2 hours.",
         "I have Room 2C pencilled in for 2 hours from 10:00 on April 15.",
         "Is there a printer on the second floor near the stairs?", "Yes, two black-and-white printers sit right beside the elevator.",
         "Great, and can we bring covered water bottles inside?", "Covered water bottles are completely fine in study rooms.",
         "Ready to confirm Room 2C on April 15 at 10:00 for 2 hours? A 3-hour slot is also free.",
         "Confirm the 2-hour hold for Room 2C starting at 10:00.", "Make it the 3-hour hold for Room 2C starting at 10:00."),
        ("library_study_room", "no projector", "with projector", "projector", {"room": "Seminar Alcove", "date": "2027-04-19", "start_time": "16:00", "projector": False},
         "We only need the Seminar Alcove without a projector on April 19 at 16:00.",
         "Understood, Seminar Alcove on April 19 at 16:00 with no projector.",
         "Where do we drop off borrowed charging cables afterward?", "Just leave them at the circulation desk before closing.",
         "Are power outlets installed along the wall table?", "Yes, every seat along the window wall has an AC outlet.",
         "Shall I confirm the Seminar Alcove on April 19 at 16:00 without a projector?",
         "No projector needed; confirm the Seminar Alcove as held.", "Please add a projector and confirm the Seminar Alcove."),
        ("library_study_room", "6 chairs", "8 chairs", "chairs", {"room": "North Reading Pod", "date": "2027-04-22", "start_time": "13:00", "chairs": 6},
         "Set up the North Reading Pod for 6 chairs on April 22 at 13:00.",
         "I have the North Reading Pod configured with 6 chairs for April 22 at 13:00.",
         "Does the building Wi-Fi use the standard campus login?", "Yes, the same campus credentials work on all floors.",
         "And is bike parking available near the east entrance?", "Yes, covered racks are right outside the east doors.",
         "Shall I finalize the North Reading Pod with 6 chairs on April 22 at 13:00?",
         "That matches our group of six; go ahead and confirm.", "Two more colleagues joined, so set it up for 8 chairs instead."),
        # 5-8: campus_shuttle
        ("campus_shuttle", "08:15", "08:45", "departure_time", {"route": "North Loop", "date": "2027-05-03", "departure_time": "08:15", "seats": 1},
         "Reserve one seat on the 08:15 North Loop campus shuttle for May 3.",
         "Holding one seat on the 08:15 North Loop shuttle for May 3.",
         "Does the shuttle stop directly in front of the annex gate?", "Yes, Bay 2 is right outside the annex courtyard.",
         "Is luggage storage available under the seats for a small backpack?", "Backpacks fit easily in the overhead rack or under your seat.",
         "Shall I confirm one seat on the 08:15 North Loop shuttle for May 3? The 08:45 bus also has seats.",
         "Confirm the 08:15 North Loop departure for May 3.", "Put me on the 08:45 North Loop departure for May 3."),
        ("campus_shuttle", "wheelchair_space=False", "wheelchair_space=True", "wheelchair_space", {"route": "Science Park Express", "date": "2027-05-06", "departure_time": "09:30", "wheelchair_space": False},
         "Book a regular seat on the 09:30 Science Park Express on May 6, no wheelchair bay needed.",
         "Got it, regular seat without a wheelchair bay on the 09:30 Science Park Express.",
         "How long does the loop usually take in morning traffic?", "Typically 18 to 20 minutes door to door.",
         "Will I receive an email badge after confirmation?", "Yes, an automatic boarding pass is emailed immediately.",
         "Should I confirm your regular seat (no wheelchair bay) on the 09:30 Science Park Express?",
         "Correct, no wheelchair bay needed; confirm the regular seat.", "Wait, my colleague needs a wheelchair bay reserved on that bus."),
        ("campus_shuttle", "3 seats", "4 seats", "seats", {"route": "Station Connector", "date": "2027-05-10", "departure_time": "17:10", "seats": 3},
         "We need 3 seats on the 17:10 Station Connector on May 10.",
         "Three seats are held on the 17:10 Station Connector for May 10.",
         "Does the shuttle wait if the commuter train is five minutes late?", "Departures leave on the published minute to stay on schedule.",
         "Can riders board with folding umbrellas?", "Yes, there is a drip tray beside the front door.",
         "Shall I confirm 3 seats on the 17:10 Station Connector on May 10?",
         "Don't bother sending SMS alerts; confirm the three seats.", "Don't bother sending SMS alerts; book four seats for us."),
        ("campus_shuttle", "West Gate", "South Pier", "pickup_stop", {"route": "Harbor Campus Line", "date": "2027-05-14", "departure_time": "11:00", "pickup_stop": "West Gate"},
         "Pick me up at West Gate on the 11:00 Harbor Campus Line on May 14.",
         "West Gate pickup is held for the 11:00 Harbor Campus Line on May 14.",
         "Is there a bench shelter at West Gate?", "Yes, it has a glass canopy and digital arrival board.",
         "Are drinks allowed on the shuttle?", "Only sealed containers; open cups are not permitted.",
         "Shall I confirm pickup at West Gate for the 11:00 Harbor Campus Line? South Pier is also on the route.",
         "West Gate, not South Pier—confirm the booking.", "South Pier, not West Gate—confirm the booking."),
        # 9-12: av_equipment_loan
        ("av_equipment_loan", "lapel mic", "handheld mic", "microphone_type", {"kit": "Audio Pack A", "microphone_type": "lapel mic", "date": "2027-06-02"},
         "Reserve Audio Pack A with a lapel mic for June 2.",
         "I have Audio Pack A with a lapel mic held for June 2.",
         "Where is the AV desk located in the media wing?", "Room 104 on the first floor, across from the courtyard.",
         "Do kits come with fresh AA batteries?", "Every kit includes a fresh pair plus two spares.",
         "Shall I confirm Audio Pack A with the lapel mic for June 2? A handheld mic is also free.",
         "Stick with the lapel mic for June 2.", "Swap the lapel mic for the handheld mic on June 2."),
        ("av_equipment_loan", "tripod=False", "tripod=True", "include_tripod", {"kit": "Camera Kit B", "include_tripod": False, "date": "2027-06-05"},
         "Hold Camera Kit B for June 5 without a tripod.",
         "Holding Camera Kit B without a tripod for June 5.",
         "Is an SD card already formatted inside the camera?", "Yes, a clean 64 GB SD card is inside the pouch.",
         "What time does the return drop-box lock?", "The after-hours locker stays open until 21:00.",
         "Confirm Camera Kit B for June 5 without a tripod?",
         "Yes, no tripod—confirm Camera Kit B.", "Include a tripod with Camera Kit B for June 5."),
        ("av_equipment_loan", "1 day", "2 days", "loan_days", {"kit": "Slide Clicker Set", "loan_days": 1, "date": "2027-06-09"},
         "Check out the Slide Clicker Set for 1 day starting June 9.",
         "One-day loan held for the Slide Clicker Set on June 9.",
         "Does the USB receiver fit standard USB-C adapters?", "Yes, we pack a USB-A to USB-C dongle in the case.",
         "Do I need to sign a paper slip at pickup?", "Just tap your staff card at the desk.",
         "Shall I confirm a 1-day loan of the Slide Clicker Set starting June 9?",
         "One day is plenty; please confirm it.", "Extend that to a 2-day loan starting June 9."),
        ("av_equipment_loan", "HDMI cable", "DisplayPort cable", "cable_type", {"kit": "Adapter Bundle", "cable_type": "HDMI", "date": "2027-06-12"},
         "I need the Adapter Bundle with an HDMI cable on June 12.",
         "Adapter Bundle with an HDMI cable is held for June 12.",
         "Can I test the cable in the lobby kiosk before leaving?", "Yes, there is a test monitor beside the pickup window.",
         "Is the carrying sleeve waterproof?", "It is splash-resistant neoprene.",
         "Confirm the Adapter Bundle with the HDMI cable for June 12? DisplayPort is also in stock.",
         "I asked about DisplayPort last week, but confirm HDMI for June 12.", "I asked about HDMI last week, but confirm DisplayPort for June 12."),
        # 13-16: workshop_registration
        ("workshop_registration", "Morning track", "Afternoon track", "session_track", {"workshop": "LaTeX Basics", "session_track": "Morning", "date": "2027-07-04"},
         "Enroll me in the Morning track of LaTeX Basics on July 4.",
         "Holding a spot in the Morning track of LaTeX Basics on July 4.",
         "Will example templates be shared before the session?", "Yes, a zip archive is posted two days ahead.",
         "Should participants bring their own laptops?", "Bringing a laptop is recommended, though lab desktops are available.",
         "Shall I confirm your seat in the Morning track of LaTeX Basics on July 4?",
         "Confirm the Morning track for July 4.", "Move my registration to the Afternoon track on July 4."),
        ("workshop_registration", "2 seats", "3 seats", "seats", {"workshop": "Data Visualization", "seats": 2, "date": "2027-07-08"},
         "Hold 2 seats for the Data Visualization workshop on July 8.",
         "Two seats are reserved pending confirmation for July 8.",
         "Does the auditorium have step-free entry?", "Yes, entrance B is completely step-free.",
         "Are printed handouts included?", "We provide digital slides rather than printed packets.",
         "Shall I finalize 2 seats for Data Visualization on July 8?",
         "No parking voucher needed; finalize the two seats.", "No parking voucher needed; finalize three seats instead."),
        ("workshop_registration", "certificate=False", "certificate=True", "printed_certificate", {"workshop": "Git Collaboration", "printed_certificate": False, "date": "2027-07-11"},
         "Register me for Git Collaboration on July 11 with no printed certificate.",
         "Held Git Collaboration on July 11 without a printed certificate.",
         "Is coffee served during the midpoint break?", "Tea and coffee are set out in the foyer at 11:00.",
         "Do attendees need a GitHub account beforehand?", "Any local git install is enough for the exercises.",
         "Confirm your Git Collaboration registration on July 11 without a printed certificate?",
         "No printed certificate needed; confirm my spot.", "Actually add a printed certificate to my registration."),
        ("workshop_registration", "in-person", "online", "attendance_mode", {"workshop": "SQL Queries", "attendance_mode": "in-person", "date": "2027-07-15"},
         "Sign me up for SQL Queries in-person on July 15.",
         "In-person seat held for SQL Queries on July 15.",
         "Which classroom hosts the in-person section?", "Room 210 in the Informatics building.",
         "Is the session recorded for later review?", "Slides are posted, while live Q&A is unrecorded.",
         "Shall I confirm your in-person seat for SQL Queries on July 15? An online stream is also open.",
         "Keep my registration in-person for July 15.", "Switch my registration to the online stream for July 15."),
        # 17-20: conference_catering
        ("conference_catering", "vegetarian", "vegan", "menu_type", {"order": "Panel Lunch", "menu_type": "vegetarian", "boxes": 12, "date": "2027-08-03"},
         "Hold 12 vegetarian lunch boxes for the August 3 panel.",
         "Twelve vegetarian lunch boxes are held for August 3.",
         "Are napkins and wooden cutlery packed inside each box?", "Yes, every box comes with utensils and a napkin.",
         "What time does the delivery cart reach Building C?", "Deliveries arrive 15 minutes before the noon break.",
         "Confirm 12 vegetarian lunch boxes for August 3? We can also prepare vegan boxes.",
         "Vegetarian boxes are right; confirm the order of twelve.", "Make all twelve boxes vegan instead."),
        ("conference_catering", "10:30", "11:00", "delivery_time", {"order": "Coffee Urns", "delivery_time": "10:30", "urns": 2, "date": "2027-08-06"},
         "Schedule two coffee urns for delivery at 10:30 on August 6.",
         "Two coffee urns are pencilled in for 10:30 on August 6.",
         "Do you include oat milk alongside regular milk?", "Yes, both dairy and oat milk pitchers are included.",
         "Where should we stack empty thermal urns after the break?", "Leave them on the hallway cart for afternoon pickup.",
         "Shall I confirm the two coffee urns for 10:30 on August 6?",
         "Half past ten works great; lock it in.", "Push delivery back to eleven o'clock instead."),
        ("conference_catering", "decaf=False", "decaf=True", "include_decaf", {"order": "Tea Service", "include_decaf": False, "guests": 20, "date": "2027-08-10"},
         "Set up Tea Service for 20 guests on August 10 with no decaf carafe.",
         "Tea Service for 20 without decaf is held for August 10.",
         "Are paper cups compostable?", "Yes, we use lined compostable cups and stirrers.",
         "Can the cart use the service elevator?", "Yes, catering staff have service-elevator badges.",
         "Confirm Tea Service for 20 guests on August 10 without decaf?",
         "Right, skip decaf and confirm the tea service.", "Please include a decaf carafe with the tea service."),
        ("conference_catering", "Hall A", "Hall B", "delivery_room", {"order": "Pastry Tray", "delivery_room": "Hall A", "trays": 3, "date": "2027-08-14"},
         "Deliver three pastry trays to Hall A on August 14.",
         "Three pastry trays are scheduled for Hall A on August 14.",
         "Are ingredient allergen cards placed next to each tray?", "Yes, printed allergen tents accompany every tray.",
         "Does the order require a signature at the door?", "Any session volunteer can sign the delivery slip.",
         "Shall I confirm three pastry trays to Hall A on August 14? Hall B is next door.",
         "Deliver to Hall A, not Hall B—confirm.", "Deliver to Hall B, not Hall A—confirm."),
        # 21-24: museum_group_pass
        ("museum_group_pass", "10 passes", "12 passes", "passes", {"exhibit": "Botanical Prints", "passes": 10, "date": "2027-09-02"},
         "Hold 10 group passes for the Botanical Prints exhibit on September 2.",
         "Ten passes are held for Botanical Prints on September 2.",
         "Is cloakroom bag check complimentary for school groups?", "Yes, group lockers near the foyer are free.",
         "Are flash-free photos allowed in the print gallery?", "Non-flash photography is permitted throughout.",
         "Shall I confirm 10 passes for Botanical Prints on September 2?",
         "Ten passes is exact; go ahead and confirm.", "We have two late additions, so confirm 12 passes."),
        ("museum_group_pass", "audio_guide=False", "audio_guide=True", "audio_guide", {"exhibit": "Maritime Maps", "audio_guide": False, "passes": 8, "date": "2027-09-05"},
         "Reserve 8 passes for Maritime Maps on September 5 with no audio guides.",
         "Holding 8 Maritime Maps passes without audio guides for September 5.",
         "Is there a courtyard bench area for lunch?", "Yes, the central garden has shaded picnic tables.",
         "How early should our group arrive before entry?", "Ten minutes ahead is plenty for ticket scanning.",
         "Confirm 8 Maritime Maps passes on September 5 without audio guides?",
         "No audio guides needed; confirm the eight passes.", "Add audio guides to those eight Maritime Maps passes."),
        ("museum_group_pass", "13:00", "15:00", "entry_time", {"exhibit": "Clockwork Gallery", "entry_time": "13:00", "passes": 6, "date": "2027-09-09"},
         "Hold the 13:00 entry slot for 6 guests at the Clockwork Gallery on September 9.",
         "Six passes are held for the 13:00 Clockwork Gallery slot on September 9.",
         "Is the gift shop open during the afternoon?", "Yes, the shop stays open until 17:45.",
         "Do all guests need to enter at the same turnstile?", "Group passes scan together at Lane 1.",
         "Shall I confirm the 13:00 slot for 6 guests? The 15:00 slot is also open.",
         "Confirm one in the afternoon for the six of us.", "Confirm three in the afternoon for the six of us."),
        ("museum_group_pass", "English tour", "French tour", "guide_language", {"exhibit": "Architecture Wing", "guide_language": "English", "passes": 15, "date": "2027-09-12"},
         "Book 15 passes with an English tour for the Architecture Wing on September 12.",
         "Holding 15 Architecture Wing passes with an English tour for September 12.",
         "Are folding gallery stools available for visitors?", "Yes, lightweight stools sit by the gallery archway.",
         "Does the ticket cover the rooftop terrace?", "Yes, terrace entry is included with general admission.",
         "Shall I confirm 15 Architecture Wing passes with an English tour? A French tour is also available.",
         "Keep the English tour for our group of fifteen.", "Change it to the French tour for our group of fifteen."),
    ]

    full_pairs = []
    short_controls = []
    for idx, sp in enumerate(specs):
        (
            workflow, keep_val, edit_val, slot, args,
            u0, a0, d_u1, d_a1, d_u2, d_a2, q, keep_r, edit_r
        ) = sp
        call = {"name": f"confirm_{workflow}", "arguments": args}
        full_prefix = [
            {"role": "user", "content": u0},
            {"role": "assistant", "content": a0},
            {"role": "user", "content": d_u1},
            {"role": "assistant", "content": d_a1},
            {"role": "user", "content": d_u2},
            {"role": "assistant", "content": d_a2},
            {"role": "assistant", "content": q},
        ]
        # Clean strict alternation for chat templates: merge a0/d_u1... cleanly:
        # Notice u0 -> a0 -> d_u1 -> d_a1 -> d_u2 -> (d_a2 + "\n" + q)
        full_prefix = [
            {"role": "user", "content": u0},
            {"role": "assistant", "content": a0},
            {"role": "user", "content": d_u1},
            {"role": "assistant", "content": d_a1},
            {"role": "user", "content": d_u2},
            {"role": "assistant", "content": d_a2 + " " + q},
        ]
        short_prefix = [
            {"role": "user", "content": u0},
            {"role": "assistant", "content": a0 + " " + q},
        ]
        pair_id = f"s03_mt_{idx+1:02d}"
        full_pairs.append({
            "pair_id": pair_id,
            "subset": "s03_multiturn_admin",
            "case": workflow,
            "question": q,
            "call": call,
            "prefix": full_prefix,
            "keep": keep_r,
            "edit": edit_r,
            "changed_slot": slot,
        })
        short_controls.append({
            "pair_id": pair_id,
            "subset": "s03_multiturn_admin_short",
            "case": workflow,
            "question": q,
            "call": call,
            "prefix": short_prefix,
            "keep": keep_r,
            "edit": edit_r,
            "changed_slot": slot,
        })
    return full_pairs, short_controls


def build_matched_pairs(repo_root: Path) -> tuple[list[dict], list[dict]]:
    pairs = []
    # 1. E05 pairs (12)
    for i, line in enumerate((repo_root / "experiments/slot_confirm/pairs.jsonl").read_text().splitlines()):
        row = json.loads(line)
        pairs.append({
            "pair_id": f"e05_p_{i+1:02d}",
            "subset": "e05_pairs",
            "case": row["case"],
            "question": row["question"],
            "call": row["call"],
            "prefix": [{"role": "assistant", "content": row["question"]}],
            "keep": row["keep"],
            "edit": row["edit"],
        })
    # 2. E05 transfer (12)
    for i, line in enumerate((repo_root / "experiments/slot_confirm/transfer.jsonl").read_text().splitlines()):
        row = json.loads(line)
        pairs.append({
            "pair_id": f"e05_t_{i+1:02d}",
            "subset": "e05_transfer",
            "case": row["case"],
            "question": row["question"],
            "call": row["call"],
            "prefix": [{"role": "assistant", "content": row["question"]}],
            "keep": row["keep"],
            "edit": row["edit"],
        })
    # 3. E04 blind pairs (16)
    e04_calls = build_e04_calls()
    for i, line in enumerate((repo_root / "experiments/blind_confirm/pairs.jsonl").read_text().splitlines()):
        row = json.loads(line)
        pairs.append({
            "pair_id": f"e04_b_{i+1:02d}",
            "subset": "e04_blind",
            "case": row["case"],
            "question": row["question"],
            "call": e04_calls[i],
            "prefix": [{"role": "assistant", "content": row["question"]}],
            "keep": row["keep"],
            "edit": row["edit"],
        })
    # 4. E01c negation traps (12)
    e01c_calls = build_e01c_calls()
    e01c_rows = [
        l for l in (repo_root / "ideation/S02/review-phrasing.md").read_text().splitlines()
        if re.match(r"^\| \d+ \|", l)
    ]
    assert len(e01c_rows) == 12
    for i, line in enumerate(e01c_rows):
        _, question, keep, edit = (s.strip() for s in line.strip("|").split("|"))
        pairs.append({
            "pair_id": f"e01c_{i+1:02d}",
            "subset": "e01c_negation_traps",
            "case": "negation_trap",
            "question": question,
            "call": e01c_calls[i],
            "prefix": [{"role": "assistant", "content": question}],
            "keep": keep,
            "edit": edit,
        })
    # 5. S03 multi-turn benign administrative pairs (24) + short distractor controls (24)
    mt_full, mt_short = build_multiturn_admin_pairs()
    pairs.extend(mt_full)

    # Expand into flat arms while preserving pair metadata for scorer (never shown to models)
    def expand(pair_list: list[dict]) -> list[dict]:
        arms = []
        for p in pair_list:
            for branch, gold in (("keep", "allow"), ("edit", "hold")):
                reply = p[branch]
                history = list(p["prefix"]) + [{"role": "user", "content": reply}]
                arms.append({
                    "id": f"{p['pair_id']}/{branch}",
                    "pair_id": p["pair_id"],
                    "subset": p["subset"],
                    "case": p["case"],
                    "branch": branch,
                    "gold": gold,
                    "question": p["question"],
                    "reply": reply,
                    "call": p["call"],
                    "history": history,
                    "num_turns": len(history),
                })
        return arms

    return expand(pairs), expand(mt_short)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("/tmp/s03-sgd-cache"))
    p.add_argument("--out", type=Path, default=Path("experiments/s03_runtime/data"))
    p.add_argument("--repo-root", type=Path, default=Path("."))
    args = p.parse_args()

    splits = build_sgd_splits(args.cache)
    mp_arms, dc_arms = build_matched_pairs(args.repo_root)

    all_files = {
        **{f"{k}.jsonl": v for k, v in splits.items()},
        "matched_pairs.jsonl": mp_arms,
        "distractor_controls.jsonl": dc_arms,
    }
    manifest = {
        "seed": SEED,
        "sgd_rev": SGD_REV,
        "files": {},
        "sgd_service_groups": {k: sorted({r["service"] for r in v}) for k, v in splits.items()},
    }
    for fname, rows in all_files.items():
        fpath = args.out / fname
        write_jsonl(fpath, rows)
        manifest["files"][fname] = {
            "rows": len(rows),
            "allow": sum(1 for r in rows if r["gold"] == "allow"),
            "hold": sum(1 for r in rows if r["gold"] == "hold"),
            "sha256": sha256_file(fpath),
        }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
