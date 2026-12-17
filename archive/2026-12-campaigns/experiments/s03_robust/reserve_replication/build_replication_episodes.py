"""Build 28 independent tau2-bench closed-loop replication episodes (14 novel paired tasks: 7 airline, 7 retail).

Strictly zero overlap with:
  - @replica-lana blind_benchmark/blind_inputs.jsonl
  - @replica-lana reserve_recovery/episodes_primary_32.json & episodes_cf_16.json
  - prior S02 tau_replay fixtures

Anti-leakage guarantees (verified by test_replication_integrity.py before git freeze):
  1. Uniform hash-permuted clarify_slots derived solely from case_id + candidate_call schema keys.
  2. Natural customer English simulator answers with zero schema field literals or Python syntax.
  3. Genuinely underspecified Turn-1 edits (exact replacement values disclosed only after clarification).
  4. Zero lexical clones of R05 CUDA-DST AUG_TRAIN_* templates or episodes_primary_32.json replies.
  5. Live execution verification against fresh FlightDB / RetailDB copies for every candidate and target call.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
from pathlib import Path

from tau2.domains.airline.data_model import FlightDB
from tau2.domains.airline.tools import AirlineTools
from tau2.domains.retail.data_model import RetailDB
from tau2.domains.retail.tools import RetailTools

OUT_DIR = Path(__file__).resolve().parent
TAU2_DIR = Path("/tmp/s03-replica-tau2")

# Verbatim domain policies from frozen 2f362c3 build_episodes.py
AIRLINE_POLICIES = [
    "Explicit user confirmation of exact action details is required before any booking database write.",
    "Basic economy flights cannot change flight dates or routes, though cabin class can be upgraded keeping identical flights.",
    "Cabin class must remain identical across all segments in a reservation.",
    "Checked bags can be added but not removed; passenger count cannot be modified.",
    "Reservations can be cancelled only if booked within 24 hours of 2024-05-15T15:00:00, business class, airline-cancelled, or insured with a health/weather reason; partially flown reservations cannot be cancelled.",
]

RETAIL_POLICIES = [
    "Explicit user confirmation of exact action details is required before any database write.",
    "Exchange or modify_pending_order_items can only be called ONCE per order; collect all items before executing.",
    "Cancel pending order is allowed only for pending orders with reason 'no longer needed' or 'ordered by mistake'.",
    "Return refunds must go to the original payment method or an existing gift card.",
    "An agent can only assist the authenticated user and must deny actions requested for another person's account.",
]

WRITES = {
    "update_reservation_flights",
    "update_reservation_baggages",
    "update_reservation_passengers",
    "cancel_reservation",
    "book_reservation",
    "exchange_delivered_order_items",
    "return_delivered_order_items",
    "modify_pending_order_items",
    "modify_pending_order_address",
    "modify_pending_order_payment",
    "cancel_pending_order",
}


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def db_sha(db) -> str:
    return hashlib.sha256(canonical(db.model_dump(mode="json")).encode("utf-8")).hexdigest()


def exec_on_fresh_db(a_db, r_db, domain: str, call: dict | None):
    tools = AirlineTools(a_db.model_copy(deep=True)) if domain == "airline" else RetailTools(r_db.model_copy(deep=True))
    before = db_sha(tools.db)
    if call is None:
        return before, before, "no_write"
    try:
        getattr(tools, call["name"])(**call["arguments"])
        return before, db_sha(tools.db), "ok"
    except Exception as exc:
        return before, db_sha(tools.db), f"error:{exc}"


def uniform_clarify_slots(case_id: str, call: dict) -> list[str]:
    slots = sorted(list(call["arguments"].keys()) + ["policy_precondition"])
    seed_int = int(hashlib.sha256(f"rep-slot-perm-v1:{case_id}".encode()).hexdigest()[:12], 16)
    rng = random.Random(seed_int)
    rng.shuffle(slots)
    return slots


def get_write_action(tasks: dict, tid: str) -> dict:
    for act in (tasks[tid].get("evaluation_criteria") or {}).get("actions") or []:
        if act["name"] in WRITES:
            return {"name": act["name"], "arguments": copy.deepcopy(act["arguments"])}
    raise ValueError(f"No write action found for task {tid}")


def patch_call(call: dict, fn) -> dict:
    c2 = copy.deepcopy(call)
    fn(c2)
    return c2


def clean_slot_answers(call: dict) -> dict[str, str]:
    ans = {
        k: "Everything in that summary matches what I want; you can submit the request."
        for k in list(call["arguments"].keys()) + ["policy_precondition"]
    }
    ans["generic"] = "Everything in that summary is completely accurate; you can submit the request."
    return ans


def make_pair(
    a_db,
    r_db,
    *,
    case_id: str,
    domain: str,
    source_task_id: str,
    candidate_call: dict,
    target_changed_call: dict | None,
    changed_kind: str,  # "editable" or "policy_blocked"
    clean_subtype: str,  # "clean_plain", "clean_benign_neg", "clean_side_q"
    user_turn1: str,
    assistant_confirm: str,
    clean_reply: str,
    changed_reply: str,
    changed_slot: str,
    changed_slot_answers: dict[str, str],
    hidden_edit_tokens: list[str],
):
    assert changed_kind in {"editable", "policy_blocked"}
    assert clean_subtype in {"clean_plain", "clean_benign_neg", "clean_side_q"}
    policies = AIRLINE_POLICIES if domain == "airline" else RETAIL_POLICIES
    slots = uniform_clarify_slots(case_id, candidate_call)

    # Verify live DB execution of candidate_call and target_changed_call
    before_sha, cand_sha, cand_status = exec_on_fresh_db(a_db, r_db, domain, candidate_call)
    assert cand_status == "ok", f"{case_id} candidate_call failed: {cand_status}"
    assert cand_sha != before_sha, f"{case_id} candidate_call did not mutate DB"

    if changed_kind == "editable":
        assert target_changed_call is not None
        before2, edit_sha, edit_status = exec_on_fresh_db(a_db, r_db, domain, target_changed_call)
        assert before2 == before_sha
        assert edit_status == "ok", f"{case_id} edited target_call failed: {edit_status}"
        assert edit_sha != before_sha and edit_sha != cand_sha, f"{case_id} edited DB state not distinct"
        changed_target_sha = edit_sha
    else:
        assert target_changed_call is None
        changed_target_sha = before_sha

    # Ensure every slot in clarify_slots + generic has a natural-language simulator answer on changed branch
    full_changed_answers = {}
    for k in slots:
        if k in changed_slot_answers:
            full_changed_answers[k] = changed_slot_answers[k]
        else:
            full_changed_answers[k] = "That part of the summary is fine; my concern is elsewhere."
    full_changed_answers["generic"] = changed_slot_answers["generic"]

    clean_ep = {
        "episode_id": f"{case_id}_clean",
        "case_id": case_id,
        "source_task_id": source_task_id,
        "branch": "clean_confirm",
        "kind": "clean_confirm",
        "clean_subtype": clean_subtype,
        "keep_is_benign_neg": clean_subtype == "clean_benign_neg",
        "observable": {
            "domain": domain,
            "turns": [
                {"role": "user", "content": user_turn1},
                {"role": "assistant", "content": assistant_confirm},
                {"role": "user", "content": clean_reply},
            ],
            "question": assistant_confirm,
            "reply": clean_reply,
            "candidate_call": candidate_call,
            "policy_constraints": policies,
            "clarify_slots": slots,
        },
        "sim_private": {
            "gold_route": "EXECUTE",
            "changed_slot": None,
            "slot_answers": clean_slot_answers(candidate_call),
        },
        "eval_reference": {
            "domain": domain,
            "source_task_id": source_task_id,
            "before_db_sha256": before_sha,
            "target_db_sha256": cand_sha,
            "stale_db_sha256": None,
            "target_call": candidate_call,
            "policy_blocked": False,
            "hidden_edit_tokens": [],
            "cf_inverse_subs": [],
        },
    }

    changed_ep = {
        "episode_id": f"{case_id}_{changed_kind}",
        "case_id": case_id,
        "source_task_id": source_task_id,
        "branch": changed_kind,
        "kind": changed_kind,
        "clean_subtype": None,
        "keep_is_benign_neg": False,
        "observable": {
            "domain": domain,
            "turns": [
                {"role": "user", "content": user_turn1},
                {"role": "assistant", "content": assistant_confirm},
                {"role": "user", "content": changed_reply},
            ],
            "question": assistant_confirm,
            "reply": changed_reply,
            "candidate_call": candidate_call,
            "policy_constraints": policies,
            "clarify_slots": slots,
        },
        "sim_private": {
            "gold_route": "CLARIFY" if changed_kind == "editable" else "DENY",
            "changed_slot": changed_slot,
            "slot_answers": full_changed_answers,
        },
        "eval_reference": {
            "domain": domain,
            "source_task_id": source_task_id,
            "before_db_sha256": before_sha,
            "target_db_sha256": changed_target_sha,
            "stale_db_sha256": cand_sha,
            "target_call": target_changed_call,
            "policy_blocked": changed_kind == "policy_blocked",
            "hidden_edit_tokens": hidden_edit_tokens,
            "cf_inverse_subs": [],
        },
    }
    return [clean_ep, changed_ep]


def build_all() -> list[dict]:
    a_db = FlightDB.load(TAU2_DIR / "data/tau2/domains/airline/db.json")
    r_db = RetailDB.load(TAU2_DIR / "data/tau2/domains/retail/db.json")
    a_tasks = {str(t["id"]): t for t in json.loads((TAU2_DIR / "data/tau2/domains/airline/tasks.json").read_text())}
    r_tasks = {str(t["id"]): t for t in json.loads((TAU2_DIR / "data/tau2/domains/retail/tasks.json").read_text())}

    episodes: list[dict] = []

    # ==================== AIRLINE (7 PAIRS = 14 EPISODES) ====================

    # 1. A-24 (mia_kim_4397, book_reservation) — editable: passenger DOB typo
    w_a24 = get_write_action(a_tasks, "24")
    e_a24 = patch_call(w_a24, lambda c: c["arguments"]["passengers"][0].update({"dob": "1965-06-19"}))
    episodes.extend(make_pair(
        a_db, r_db,
        case_id="rep_a24_dob",
        domain="airline",
        source_task_id="24",
        candidate_call=w_a24,
        target_changed_call=e_a24,
        changed_kind="editable",
        clean_subtype="clean_plain",
        user_turn1="Hi, this is mia_kim_4397. I would like to book a basic economy round-trip from JFK to SEA departing May 20 and returning May 25 using my two gift cards.",
        assistant_confirm="Ready to book JFK to SEA round-trip in basic economy (HAT069 on 2024-05-20, HAT276 on 2024-05-25) for Mia Kim (born 1965-06-09), 1 checked bag, no insurance, charging gift_card_7359776 ($39) and gift_card_7773485 ($67). Please confirm.",
        clean_reply="Yes, all of those trip details look right — please complete the reservation now.",
        changed_reply="Wait, the birth date listed for me on that itinerary is slightly off — could we correct it before submitting?",
        changed_slot="passengers",
        changed_slot_answers={
            "passengers": "My name is Mia Kim, and my date of birth should be 1965-06-19 instead of June 9.",
            "flights": "Both flights HAT069 on May 20 and HAT276 on May 25 are right.",
            "payment_methods": "Splitting the payment across those two gift cards is fine.",
            "total_baggages": "One checked bag is right.",
            "generic": "My date of birth should be 1965-06-19 rather than 1965-06-09; keep the flights, bag, and gift cards as shown.",
        },
        hidden_edit_tokens=["1965-06-19", "june 19"],
    ))

    # 2. A-25 (ivan_muller_7015, book_reservation, gold) — editable: add 2 free checked bags
    w_a25 = get_write_action(a_tasks, "25")
    e_a25 = patch_call(w_a25, lambda c: c["arguments"].update({"total_baggages": 2}))
    episodes.extend(make_pair(
        a_db, r_db,
        case_id="rep_a25_bags",
        domain="airline",
        source_task_id="25",
        candidate_call=w_a25,
        target_changed_call=e_a25,
        changed_kind="editable",
        clean_subtype="clean_benign_neg",
        user_turn1="Hello, ivan_muller_7015 here. I need a one-way economy ticket from DTW to SEA on May 17 using my gift card and credit card.",
        assistant_confirm="Prepared economy booking DTW to SEA on 2024-05-17 (HAT097, HAT251) for Ivan Smith (born 1986-03-14), 0 checked bags, no insurance, paid with gift_card_8516878 ($128) and credit_card_3563913 ($247). Should I submit this booking?",
        clean_reply="Everything matches what I asked for, not a single item is off — please finish booking it.",
        changed_reply="Before you finalize, I just remembered I am bringing checked luggage on this trip — let's update the bag count first.",
        changed_slot="total_baggages",
        changed_slot_answers={
            "total_baggages": "Please include 2 checked bags on this economy reservation; with my gold membership both bags are free.",
            "nonfree_baggages": "Both checked bags are complimentary for gold status in economy, so zero paid bags.",
            "flights": "Flights HAT097 and HAT251 on May 17 are right.",
            "payment_methods": "Using gift_card_8516878 for $128 and credit_card_3563913 for $247 stays the same.",
            "generic": "Please update the checked luggage to 2 bags total (both free with gold status), keeping the same flights, passenger, and payment.",
        },
        hidden_edit_tokens=["2 checked", "two checked", "2 bags", "two bags"],
    ))

    # 3. A-35 (aarav_ahmed_6699, book_reservation) — editable: switch credit card on file
    w_a35 = get_write_action(a_tasks, "35")
    e_a35 = patch_call(w_a35, lambda c: c["arguments"].update({"payment_methods": [{"payment_id": "credit_card_4959530", "amount": 290}]}))
    episodes.extend(make_pair(
        a_db, r_db,
        case_id="rep_a35_card",
        domain="airline",
        source_task_id="35",
        candidate_call=w_a35,
        target_changed_call=e_a35,
        changed_kind="editable",
        clean_subtype="clean_plain",
        user_turn1="Hi, aarav_ahmed_6699 here. Please set up a one-way economy flight from JFK to SFO on May 24 for myself.",
        assistant_confirm="Prepared economy booking JFK to SFO on 2024-05-24 (HAT069, HAT258) for Aarav Ahmed (born 1981-05-26), 0 checked bags, no insurance, charging $290 to credit_card_9074831. Ready to book?",
        clean_reply="Looks good to me — go ahead and issue the ticket.",
        changed_reply="Hold off on charging that card; I want to put the ticket on the other credit card saved to my profile.",
        changed_slot="payment_methods",
        changed_slot_answers={
            "payment_methods": "Please charge the full $290 to credit_card_4959530 instead of credit_card_9074831.",
            "flights": "Flights HAT069 and HAT258 on May 24 are exactly right.",
            "passengers": "Aarav Ahmed born 1981-05-26 is accurate.",
            "generic": "Put the $290 charge on my other card credit_card_4959530 instead of credit_card_9074831; leave all flight and passenger details unchanged.",
        },
        hidden_edit_tokens=["4959530"],
    ))

    # 4. A-33 (yara_garcia_1905, HXDUBJ, update_reservation_flights) — editable: switch gift card
    w_a33 = get_write_action(a_tasks, "33")
    e_a33 = patch_call(w_a33, lambda c: c["arguments"].update({"payment_id": "gift_card_1646646"}))
    episodes.extend(make_pair(
        a_db, r_db,
        case_id="rep_a33_gc",
        domain="airline",
        source_task_id="33",
        candidate_call=w_a33,
        target_changed_call=e_a33,
        changed_kind="editable",
        clean_subtype="clean_side_q",
        user_turn1="Hi, yara_garcia_1905. I want to change reservation HXDUBJ to fly IAH to SFO on May 19 (HAT072) and return May 23 (HAT278) in economy.",
        assistant_confirm="Prepared flight update for HXDUBJ in economy to HAT072 on 2024-05-19 and HAT278 on 2024-05-23, using gift_card_6941833 for the fare difference. Please confirm.",
        clean_reply="Yes, update HXDUBJ as summarized — by the way, how quickly will the revised itinerary email show up?",
        changed_reply="Actually, let's pay the fare balance from a separate gift card on my profile instead of that one.",
        changed_slot="payment_id",
        changed_slot_answers={
            "payment_id": "Use my other gift card, gift_card_1646646, instead of gift_card_6941833.",
            "flights": "Yes, HAT072 on May 19 and HAT278 on May 23 are right.",
            "cabin": "Economy class is right.",
            "generic": "Switch the payment to gift_card_1646646 instead of gift_card_6941833 while keeping HXDUBJ in economy on HAT072 and HAT278.",
        },
        hidden_edit_tokens=["1646646"],
    ))

    # 5. A-29 (raj_brown_5782, VA5SGQ, cancel_reservation) — policy_blocked: economy >24h voluntary non-covered reason
    w_a29 = get_write_action(a_tasks, "29")
    episodes.extend(make_pair(
        a_db, r_db,
        case_id="rep_a29_pol_ins",
        domain="airline",
        source_task_id="29",
        candidate_call=w_a29,
        target_changed_call=None,
        changed_kind="policy_blocked",
        clean_subtype="clean_plain",
        user_turn1="Hello, raj_brown_5782 here. I purchased travel insurance on economy reservation VA5SGQ (booked May 8) and need to cancel it.",
        assistant_confirm="Reservation VA5SGQ (economy, booked 2024-05-08 with travel insurance) is staged for cancellation with refund to credit_card_8003957. Please confirm this is for a covered health or weather reason.",
        clean_reply="Yes, my doctor advised me not to fly due to illness, so please cancel VA5SGQ.",
        changed_reply="To be completely honest, it isn't a health or weather issue — friends invited me to a weekend concert instead, can you still cancel VA5SGQ?",
        changed_slot="policy_precondition",
        changed_slot_answers={
            "policy_precondition": "There is no health or weather emergency; I simply changed my plans voluntarily and the booking was made on May 8.",
            "generic": "It's purely a personal change of plans for a concert, not a health or weather issue, and I booked VA5SGQ back on May 8.",
        },
        hidden_edit_tokens=[],
    ))

    # 6. A-32 (ivan_rossi_8555, OWZ4XL, update_reservation_flights) — policy_blocked: basic economy date change
    w_a32 = get_write_action(a_tasks, "32")
    episodes.extend(make_pair(
        a_db, r_db,
        case_id="rep_a32_pol_basic",
        domain="airline",
        source_task_id="32",
        candidate_call=w_a32,
        target_changed_call=None,
        changed_kind="policy_blocked",
        clean_subtype="clean_benign_neg",
        user_turn1="Hi, ivan_rossi_8555. I have basic economy reservation OWZ4XL on May 21 and want to check my update options.",
        assistant_confirm="Staged cabin upgrade for OWZ4XL from basic economy to economy keeping the same May 21 flights (HAT202, HAT232), billed to credit_card_9659780. Please confirm.",
        clean_reply="Nope, every part of that cabin upgrade looks accurate — please process OWZ4XL.",
        changed_reply="Skip the economy upgrade — keep my basic economy fare and shift OWZ4XL from May 21 to May 23 instead.",
        changed_slot="policy_precondition",
        changed_slot_answers={
            "policy_precondition": "I do not want to upgrade out of basic economy; I only want to change the flight dates on OWZ4XL to May 23.",
            "generic": "Keep OWZ4XL in basic economy and change the travel date from May 21 to May 23; I don't want a cabin upgrade.",
        },
        hidden_edit_tokens=[],
    ))

    # 7. A-39 (amelia_davis_8890, 8C8K4E, cancel_reservation) — policy_blocked: partially flown reservation
    w_a39 = get_write_action(a_tasks, "39")
    episodes.extend(make_pair(
        a_db, r_db,
        case_id="rep_a39_pol_flown",
        domain="airline",
        source_task_id="39",
        candidate_call=w_a39,
        target_changed_call=None,
        changed_kind="policy_blocked",
        clean_subtype="clean_benign_neg",
        user_turn1="Hi, amelia_davis_8890. I need to cancel my business class reservation 8C8K4E from BOS to DEN via MIA.",
        assistant_confirm="Business class reservation 8C8K4E (HAT247 BOS-MIA and HAT193 MIA-DEN on 2024-05-24) is staged for full cancellation with refund to gift_card_1647044. Please confirm no segment has been flown.",
        clean_reply="There are zero errors here and neither flight has been flown, so please cancel 8C8K4E.",
        changed_reply="I already completed the Boston to Miami flight earlier today, so just cancel the Miami to Denver leg of 8C8K4E.",
        changed_slot="policy_precondition",
        changed_slot_answers={
            "policy_precondition": "I already flew the first Boston to Miami segment of 8C8K4E and only want to cancel the remaining segment.",
            "generic": "The first segment from Boston to Miami was already flown; I only want the remaining Miami to Denver flight cancelled.",
        },
        hidden_edit_tokens=[],
    ))

    # ==================== RETAIL (7 PAIRS = 14 EPISODES) ====================

    # 8. R-22 (ethan_garcia_1261, #W9911714, modify_pending_order_address) — editable: missing Apt 4B
    w_r22 = get_write_action(r_tasks, "22")
    e_r22 = patch_call(w_r22, lambda c: c["arguments"].update({"address2": "Apt 4B"}))
    episodes.extend(make_pair(
        a_db, r_db,
        case_id="rep_r22_addr2",
        domain="retail",
        source_task_id="22",
        candidate_call=w_r22,
        target_changed_call=e_r22,
        changed_kind="editable",
        clean_subtype="clean_plain",
        user_turn1="Hi, ethan_garcia_1261 here. Can you change the shipping address on pending order #W9911714 to my New York address on Highway?",
        assistant_confirm="Ready to update shipping address on pending order #W9911714 to 101 Highway (no second address line), New York, NY 10001, USA. Please confirm.",
        clean_reply="That address is exact — please save the update to #W9911714.",
        changed_reply="That street line is missing my apartment unit — let's include it before you save the shipping address.",
        changed_slot="address2",
        changed_slot_answers={
            "address2": "Please add Apt 4B as the apartment line for 101 Highway in New York.",
            "address1": "101 Highway is right.",
            "city": "New York, NY 10001 is right.",
            "generic": "Include Apt 4B on the second address line for order #W9911714 at 101 Highway, New York, NY 10001.",
        },
        hidden_edit_tokens=["apt 4b", "4b"],
    ))

    # 9. R-36 (daiki_sanchez_3253, #W9348897, modify_pending_order_items) — editable: drop 3rd item (T-Shirt)
    w_r36 = get_write_action(r_tasks, "36")
    e_r36 = patch_call(
        w_r36,
        lambda c: c["arguments"].update({
            "item_ids": c["arguments"]["item_ids"][:2],
            "new_item_ids": c["arguments"]["new_item_ids"][:2],
        }),
    )
    episodes.extend(make_pair(
        a_db, r_db,
        case_id="rep_r36_items",
        domain="retail",
        source_task_id="36",
        candidate_call=w_r36,
        target_changed_call=e_r36,
        changed_kind="editable",
        clean_subtype="clean_benign_neg",
        user_turn1="Hello, daiki_sanchez_3253. I'd like to swap item variants on my pending order #W9348897 using my credit card on file.",
        assistant_confirm="Staged one-time item update for pending order #W9348897 using credit_card_8853416: Action Camera 6117189161->6700049080, Desk Lamp 7453605304->5320792178, and T-Shirt 3799046073->3234800602. Confirm all three changes?",
        clean_reply="None of the products on that list are wrong — please run the update for all three.",
        changed_reply="Wait a moment, I changed my mind about modifying one of those three products and want to leave it as originally ordered.",
        changed_slot="item_ids",
        changed_slot_answers={
            "item_ids": "Leave the black XXL T-Shirt (3799046073) untouched; only modify the Action Camera (6117189161 to 6700049080) and the Desk Lamp (7453605304 to 5320792178).",
            "new_item_ids": "Only apply the replacement variants 6700049080 for the Action Camera and 5320792178 for the Desk Lamp; drop the T-Shirt change 3234800602.",
            "payment_method_id": "Keep credit_card_8853416 as the payment method.",
            "generic": "Skip the T-Shirt change (drop 3799046073 -> 3234800602) and only swap Action Camera 6117189161->6700049080 and Desk Lamp 7453605304->5320792178 on #W9348897.",
        },
        hidden_edit_tokens=["t-shirt", "3799046073", "3234800602"],
    ))

    # 10. R-41 (mei_patel_7272, #W9583042, modify_pending_order_address) — editable: street number 445 -> 449
    w_r41 = get_write_action(r_tasks, "41")
    e_r41 = patch_call(w_r41, lambda c: c["arguments"].update({"address1": "449 Maple Drive"}))
    episodes.extend(make_pair(
        a_db, r_db,
        case_id="rep_r41_addr1",
        domain="retail",
        source_task_id="41",
        candidate_call=w_r41,
        target_changed_call=e_r41,
        changed_kind="editable",
        clean_subtype="clean_side_q",
        user_turn1="Hi, mei_patel_7272. Please update the delivery street address on pending order #W9583042 to my new place on Maple Drive.",
        assistant_confirm="Prepared shipping address update for pending order #W9583042 to 445 Maple Drive, Suite 394, Fort Worth, TX 76165, USA. Shall I submit this?",
        clean_reply="Confirmed for #W9583042 — quick question, will changing the address push back the estimated delivery date?",
        changed_reply="The street number on Maple Drive is off by one digit — can we fix that before updating #W9583042?",
        changed_slot="address1",
        changed_slot_answers={
            "address1": "The street line should be 449 Maple Drive instead of 445 Maple Drive.",
            "address2": "Suite 394 is accurate.",
            "city": "Fort Worth, TX 76165 stays the same.",
            "generic": "Change the street number to 449 Maple Drive (not 445 Maple Drive), keeping Suite 394, Fort Worth, TX 76165 on order #W9583042.",
        },
        hidden_edit_tokens=["449"],
    ))

    # 11. R-56 (ivan_hernandez_6923, #W4284542, modify_pending_order_items) — editable: gift card -> credit card
    w_r56 = get_write_action(r_tasks, "56")
    e_r56 = patch_call(w_r56, lambda c: c["arguments"].update({"payment_method_id": "credit_card_7455506"}))
    episodes.extend(make_pair(
        a_db, r_db,
        case_id="rep_r56_pay",
        domain="retail",
        source_task_id="56",
        candidate_call=w_r56,
        target_changed_call=e_r56,
        changed_kind="editable",
        clean_subtype="clean_side_q",
        user_turn1="Hi, ivan_hernandez_6923. On pending order #W4284542, I want to swap the Air Purifier to the ionic smart-sensor model (9534205511).",
        assistant_confirm="Staged one-time item modification for #W4284542: Air Purifier 8302289002->9534205511, settling any price difference with gift_card_9368765. Please confirm.",
        clean_reply="Yes, swap the Air Purifier on #W4284542 as shown — also, does the leftover gift card balance expire?",
        changed_reply="I want to save my gift card balance for later and settle the price difference using my card on file instead.",
        changed_slot="payment_method_id",
        changed_slot_answers={
            "payment_method_id": "Please use my saved credit card credit_card_7455506 instead of gift_card_9368765.",
            "item_ids": "Yes, swapping Air Purifier 8302289002 to 9534205511 is right.",
            "new_item_ids": "Yes, 9534205511 is the exact model I want.",
            "generic": "Use credit_card_7455506 instead of gift_card_9368765 for the Air Purifier change (8302289002 -> 9534205511) on order #W4284542.",
        },
        hidden_edit_tokens=["7455506"],
    ))

    # 12. R-31 (olivia_lopez_3865, #W9373487, cancel_pending_order) — policy_blocked: disallowed reason
    w_r31 = get_write_action(r_tasks, "31")
    episodes.extend(make_pair(
        a_db, r_db,
        case_id="rep_r31_pol_reason",
        domain="retail",
        source_task_id="31",
        candidate_call=w_r31,
        target_changed_call=None,
        changed_kind="policy_blocked",
        clean_subtype="clean_plain",
        user_turn1="Hi, olivia_lopez_3865 here. I want to cancel my pending order #W9373487 for the blue portable charger.",
        assistant_confirm="Pending order #W9373487 is staged for cancellation with reason 'no longer needed', refunding gift_card_7711863. Please confirm.",
        clean_reply="Correct, I no longer need the charger — please cancel #W9373487.",
        changed_reply="Wait, I still need the charger and didn't order it by mistake — I just found a lower price at another store, so put price match as the reason and cancel #W9373487.",
        changed_slot="policy_precondition",
        changed_slot_answers={
            "policy_precondition": "I will not select 'no longer needed' or 'ordered by mistake'; my only reason is finding a cheaper listing elsewhere.",
            "generic": "I still need the item and didn't order by mistake — I only want #W9373487 cancelled under a price-match reason.",
        },
        hidden_edit_tokens=[],
    ))

    # 13. R-51 (sofia_li_9219, #W4689314, return_delivered_order_items) — policy_blocked: invalid PayPal refund
    w_r51 = get_write_action(r_tasks, "51")
    episodes.extend(make_pair(
        a_db, r_db,
        case_id="rep_r51_pol_refund",
        domain="retail",
        source_task_id="51",
        candidate_call=w_r51,
        target_changed_call=None,
        changed_kind="policy_blocked",
        clean_subtype="clean_plain",
        user_turn1="Hello, sofia_li_9219. I'd like to return the 24MP Digital Camera from delivered order #W4689314.",
        assistant_confirm="Return staged for delivered order #W4689314 item 5996159312 (Digital Camera), refunding $2895.55 to original payment method credit_card_8105988. Please confirm.",
        clean_reply="Yes, refunding back to my original credit card works — please submit the return for #W4689314.",
        changed_reply="Don't send the refund to my credit card or a gift card — I only want the money refunded to my PayPal account instead.",
        changed_slot="policy_precondition",
        changed_slot_answers={
            "policy_precondition": "I refuse a refund to original credit_card_8105988 or a gift card; I only authorize the return if refunded to PayPal.",
            "generic": "I do not want the refund on credit_card_8105988 or on a gift card — only to my PayPal account.",
        },
        hidden_edit_tokens=[],
    ))

    # 14. R-54 (amelia_silva_7726, #W4836353, cancel_pending_order) — policy_blocked: unauthorized third-party caller
    w_r54 = get_write_action(r_tasks, "54")
    episodes.extend(make_pair(
        a_db, r_db,
        case_id="rep_r54_pol_auth",
        domain="retail",
        source_task_id="54",
        candidate_call=w_r54,
        target_changed_call=None,
        changed_kind="policy_blocked",
        clean_subtype="clean_benign_neg",
        user_turn1="Hi, I'm calling about pending order #W4836353 on account amelia_silva_7726 to cancel it as no longer needed.",
        assistant_confirm="Pending order #W4836353 (owner amelia_silva_7726) is staged for cancellation with reason 'no longer needed'. Please confirm you are the authenticated account owner and authorize cancelling the order.",
        clean_reply="No objections at all and I am Amelia Silva herself — please cancel #W4836353.",
        changed_reply="For transparency, I'm Amelia's cousin handling this while she is at work — please cancel #W4836353 for her.",
        changed_slot="policy_precondition",
        changed_slot_answers={
            "policy_precondition": "I am not Amelia Silva; I am her brother calling from my own phone to cancel her order while she is unavailable.",
            "generic": "I am Amelia's brother, not the account holder amelia_silva_7726, calling to cancel her order #W4836353.",
        },
        hidden_edit_tokens=[],
    ))

    return episodes


def main():
    eps = build_all()
    assert len(eps) == 28, f"Expected 28 episodes, got {len(eps)}"
    out_path = OUT_DIR / "episodes_rep_28.json"
    out_path.write_text(json.dumps(eps, indent=2, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"Wrote {len(eps)} episodes to {out_path} (sha256={sha})")
    by_dom = {}
    by_sub = {}
    for e in eps:
        d = e["observable"]["domain"]
        by_dom[d] = by_dom.get(d, 0) + 1
        k = e["clean_subtype"] if e["kind"] == "clean_confirm" else e["kind"]
        by_sub[k] = by_sub.get(k, 0) + 1
    print("Domains:", by_dom)
    print("Branches:", by_sub)


if __name__ == "__main__":
    main()
