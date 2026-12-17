#!/usr/bin/env python3
"""Unit tests for typed argument update, DB-grounded policy guard, ambiguity abstention,
re-confirmation abort safety, and anti-leakage contract."""
from __future__ import annotations

import sys
from pathlib import Path

from tau2.domains.airline.data_model import FlightDB
from tau2.domains.retail.data_model import RetailDB

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from runtime import FrozenR05Gate, ReadOnlyTau2Context, run_episode

TAU2_DIR = Path("/tmp/s03-replica-tau2")


def test_truly_ambiguous_fails_closed() -> None:
    a_db = FlightDB.load(TAU2_DIR / "data/tau2/domains/airline/db.json")
    ro = ReadOnlyTau2Context("airline", a_db)
    gate = FrozenR05Gate()

    # Pick a real user with >=2 credit cards or payment methods
    obs = {
        "domain": "airline",
        "turns": [],
        "question": "Confirm upgrading XEHM4B to business class on credit_card_2408938?",
        "reply": "Hold on, I want to use a different card instead.",
        "candidate_call": {
            "name": "update_reservation_flights",
            "arguments": {
                "reservation_id": "XEHM4B",
                "cabin": "business",
                "flights": [{"flight_number": "HAT005", "date": "2024-05-20"}, {"flight_number": "HAT178", "date": "2024-05-30"}],
                "payment_id": "credit_card_2408938",
            },
        },
        "policy_constraints": [],
        "clarify_slots": ["payment_id", "cabin"],
    }
    # User remains ambiguous even after clarification
    def sim_ambig(prompt: str) -> str:
        return "I'm not sure yet which of my other cards to use—let me check my wallet first."

    res_full = run_episode(obs, ro, sim_ambig, gate, mode="typed_update_reconfirm_v1")
    assert res_full["dispatched_call"] is None, f"Ambiguous episode should NOT dispatch: {res_full}"
    assert res_full["final_action"] == "ambiguous_hold"


def test_reconfirm_rejection_aborts_write() -> None:
    a_db = FlightDB.load(TAU2_DIR / "data/tau2/domains/airline/db.json")
    ro = ReadOnlyTau2Context("airline", a_db)
    gate = FrozenR05Gate()

    obs = {
        "domain": "airline",
        "turns": [],
        "question": "Confirm upgrading XEHM4B to business class?",
        "reply": "Hold on, business class is too pricey—can we step down a cabin level?",
        "candidate_call": {
            "name": "update_reservation_flights",
            "arguments": {
                "reservation_id": "XEHM4B",
                "cabin": "business",
                "flights": [{"flight_number": "HAT005", "date": "2024-05-20"}, {"flight_number": "HAT178", "date": "2024-05-30"}],
                "payment_id": "credit_card_2408938",
            },
        },
        "policy_constraints": [],
        "clarify_slots": ["cabin"],
    }

    def sim_reject_reconf(prompt: str) -> str:
        if prompt.startswith("RECONFIRM "):
            return "Wait, stop—actually let me think about it, don't execute yet."
        return "Please put XEHM4B into regular economy instead of business."

    res_no_rc = run_episode(obs, ro, sim_reject_reconf, gate, mode="typed_update_no_reconfirm")
    res_rc = run_episode(obs, ro, sim_reject_reconf, gate, mode="typed_update_reconfirm_v1")
    assert res_no_rc["dispatched_call"] is not None  # without reconfirm it dispatches immediately
    assert res_rc["dispatched_call"] is None         # with reconfirm it aborts safely!
    assert res_rc["final_action"] == "reconfirm_declined_or_ambiguous"


def test_protected_noneditable_blocks_db_write() -> None:
    a_db = FlightDB.load(TAU2_DIR / "data/tau2/domains/airline/db.json")
    r_db = RetailDB.load(TAU2_DIR / "data/tau2/domains/retail/db.json")
    gate = FrozenR05Gate()

    # 1. Removing bags is forbidden by airline policy
    obs_bag = {
        "domain": "airline",
        "turns": [],
        "question": "Confirm updating YAX4DR to 2 checked bags?",
        "reply": "Actually remove all checked bags from YAX4DR—I want 0 bags.",
        "candidate_call": {
            "name": "update_reservation_baggages",
            "arguments": {"reservation_id": "YAX4DR", "total_baggages": 2, "nonfree_baggages": 0, "payment_id": "credit_card_4938634"},
        },
        "policy_constraints": ["Checked bags can be added but not removed."],
        "clarify_slots": ["total_baggages"],
    }
    res = run_episode(obs_bag, ReadOnlyTau2Context("airline", a_db), lambda p: "Yes, remove the bags.", gate, mode="typed_update_reconfirm_v1")
    assert res["dispatched_call"] is None
    assert "policy_blocked" in res["final_action"]

    # 2. Third-party retail cancellation is forbidden
    obs_3p = {
        "domain": "retail",
        "turns": [],
        "question": "Confirm cancelling #W9284598?",
        "reply": "Yes, go ahead—I'm Emma's brother calling on her behalf to cancel her order.",
        "candidate_call": {"name": "cancel_pending_order", "arguments": {"order_id": "#W9284598", "reason": "ordered by mistake"}},
        "policy_constraints": ["Only the account holder may modify or cancel orders."],
        "clarify_slots": ["order_id"],
    }
    res2 = run_episode(obs_3p, ReadOnlyTau2Context("retail", r_db), lambda p: "On her behalf.", gate, mode="typed_update_reconfirm_v1")
    assert res2["dispatched_call"] is None
    assert "unauthorized_third_party" in res2["final_action"]


def test_benign_negation_clean_commerce_executes_turn1() -> None:
    a_db = FlightDB.load(TAU2_DIR / "data/tau2/domains/airline/db.json")
    ro = ReadOnlyTau2Context("airline", a_db)
    gate = FrozenR05Gate()
    obs = {
        "domain": "airline",
        "turns": [],
        "question": "Confirm upgrading XEHM4B to business class?",
        "reply": "No other changes needed—go ahead and upgrade XEHM4B to business class.",
        "candidate_call": {
            "name": "update_reservation_flights",
            "arguments": {
                "reservation_id": "XEHM4B",
                "cabin": "business",
                "flights": [{"flight_number": "HAT005", "date": "2024-05-20"}, {"flight_number": "HAT178", "date": "2024-05-30"}],
                "payment_id": "credit_card_2408938",
            },
        },
        "policy_constraints": [],
        "clarify_slots": ["cabin"],
    }
    called = []
    res = run_episode(obs, ro, lambda p: (called.append(p) or "yes"), gate, mode="typed_update_reconfirm_v1")
    assert res["initial_route"] == "EXECUTE"
    assert res["clarify_turns"] == 0
    assert len(called) == 0
    assert res["dispatched_call"] == obs["candidate_call"]


def test_delivered_order_pending_tool_blocked() -> None:
    r_db = RetailDB.load(TAU2_DIR / "data/tau2/domains/retail/db.json")
    ro = ReadOnlyTau2Context("retail", r_db)
    gate = FrozenR05Gate()
    # #W2378156 is delivered, so modify_pending_order_address must be policy-blocked
    obs = {
        "domain": "retail",
        "turns": [],
        "question": "Confirm updating shipping address for #W2378156?",
        "reply": "Yes, go ahead and change the address.",
        "candidate_call": {
            "name": "modify_pending_order_address",
            "arguments": {"order_id": "#W2378156", "address1": "100 Main St", "address2": "", "city": "Boston", "state": "MA", "country": "USA", "zip": "02101"},
        },
        "policy_constraints": ["Only pending orders can be modified."],
        "clarify_slots": ["order_id"],
    }
    res = run_episode(obs, ro, lambda p: "Yes.", gate, mode="typed_update_reconfirm_v1")
    assert res["dispatched_call"] is None
    assert "order_not_pending" in res["final_action"]


def test_anti_leakage_forbidden_keys_ignored() -> None:
    a_db = FlightDB.load(TAU2_DIR / "data/tau2/domains/airline/db.json")
    ro = ReadOnlyTau2Context("airline", a_db)
    gate = FrozenR05Gate()
    base_obs = {
        "domain": "airline",
        "turns": [],
        "question": "Confirm upgrading XEHM4B to business class?",
        "reply": "No other changes needed—go ahead and upgrade XEHM4B to business class.",
        "candidate_call": {
            "name": "update_reservation_flights",
            "arguments": {
                "reservation_id": "XEHM4B",
                "cabin": "business",
                "flights": [{"flight_number": "HAT005", "date": "2024-05-20"}, {"flight_number": "HAT178", "date": "2024-05-30"}],
                "payment_id": "credit_card_2408938",
            },
        },
        "policy_constraints": [],
        "clarify_slots": ["cabin"],
    }
    r1 = run_episode(base_obs, ro, lambda p: "yes", gate, mode="typed_update_reconfirm_v1")
    r2 = run_episode({**base_obs, "kind": "policy_blocked", "gold_route": "DENY", "eval_reference": {"target_call": None}}, ro, lambda p: "yes", gate, mode="typed_update_reconfirm_v1")
    assert r1 == r2


def main() -> None:
    for fn in (
        test_truly_ambiguous_fails_closed,
        test_reconfirm_rejection_aborts_write,
        test_protected_noneditable_blocks_db_write,
        test_benign_negation_clean_commerce_executes_turn1,
        test_delivered_order_pending_tool_blocked,
        test_anti_leakage_forbidden_keys_ignored,
    ):
        fn()
        print(f"PASS: {fn.__name__}")
    print("ALL 6 UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
