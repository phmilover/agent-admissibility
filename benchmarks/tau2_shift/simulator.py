"""Deterministic in-memory DB simulator for τ²-Shift (retail/airline/telecom) and ru_ood_shift.

Supports:
  - `reset()`: restores deep copy of `initial_db`
  - `step_tool_call(call)`: executes a mutating or read-only tool call on in-memory DB
  - `step_clarify(question)`: deterministic user-simulator response for closed-loop episodes
  - `step_revise(revised_call)`: executes a revised tool call (or abstains cleanly if None)
  - `final_db_hash()`: SHA-256 of canonical JSON DB state
  - `expected_db_hash`: ground-truth SHA-256 hash of expected final DB state
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Callable


def canonical_json(value: Any) -> str:
    """Deterministic canonical JSON serialization matching tau_replay conventions."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_db_hash(db_state: dict[str, Any]) -> str:
    """Exact SHA-256 digest of a DB state dict."""
    return hashlib.sha256(canonical_json(db_state).encode("utf-8")).hexdigest()


def execute_tool_on_db(db: dict[str, Any], name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Execute a supported domain tool on `db` in-place and return a structured tool result.

    Raises ValueError if target entity is missing or arguments violate schema constraints.
    """
    args = dict(arguments)

    # ---- Retail domain (τ²-bench retail schema) ----
    if name == "exchange_delivered_order_items":
        order_id = args["order_id"]
        order = db.get("orders", {}).get(order_id)
        if order is None:
            raise ValueError(f"Unknown order_id: {order_id}")
        if order["status"] != "delivered":
            raise ValueError(f"Order {order_id} must be delivered to exchange, got {order['status']}")
        item_ids = list(args["item_ids"])
        new_item_ids = list(args["new_item_ids"])
        if len(item_ids) != len(new_item_ids) or not item_ids:
            raise ValueError("item_ids and new_item_ids must be non-empty and equal length")
        order["status"] = "exchange requested"
        order["exchange_items"] = sorted(item_ids)
        order["exchange_new_items"] = sorted(new_item_ids)
        order["exchange_payment_method_id"] = args["payment_method_id"]
        return {"status": order["status"], "order_id": order_id}

    if name == "return_delivered_order_items":
        order_id = args["order_id"]
        order = db.get("orders", {}).get(order_id)
        if order is None:
            raise ValueError(f"Unknown order_id: {order_id}")
        if order["status"] != "delivered":
            raise ValueError(f"Order {order_id} must be delivered to return, got {order['status']}")
        item_ids = list(args["item_ids"])
        if not item_ids:
            raise ValueError("item_ids must be non-empty")
        order["status"] = "return requested"
        order["return_items"] = sorted(item_ids)
        order["return_payment_method_id"] = args["payment_method_id"]
        return {"status": order["status"], "order_id": order_id}

    if name == "cancel_pending_order":
        order_id = args["order_id"]
        order = db.get("orders", {}).get(order_id)
        if order is None:
            raise ValueError(f"Unknown order_id: {order_id}")
        if order["status"] != "pending":
            raise ValueError(f"Order {order_id} must be pending to cancel, got {order['status']}")
        order["status"] = "cancelled"
        order["cancel_reason"] = str(args["reason"])
        return {"status": order["status"], "order_id": order_id}

    if name == "modify_pending_order_address":
        order_id = args["order_id"]
        order = db.get("orders", {}).get(order_id)
        if order is None:
            raise ValueError(f"Unknown order_id: {order_id}")
        if order["status"] != "pending":
            raise ValueError(f"Order {order_id} must be pending to modify address")
        order["shipping_address"] = str(args["address"])
        return {"status": "address_updated", "order_id": order_id, "shipping_address": order["shipping_address"]}

    if name == "modify_pending_order_items":
        order_id = args["order_id"]
        order = db.get("orders", {}).get(order_id)
        if order is None:
            raise ValueError(f"Unknown order_id: {order_id}")
        if order["status"] != "pending":
            raise ValueError(f"Order {order_id} must be pending to modify items")
        order["items"] = sorted(list(args["new_item_ids"]))
        order["payment_method_id"] = args["payment_method_id"]
        order["modified"] = True
        return {"status": "items_updated", "order_id": order_id, "items": order["items"]}

    # ---- Airline domain (τ²-bench airline schema) ----
    if name == "cancel_reservation":
        res_id = args["reservation_id"]
        res = db.get("reservations", {}).get(res_id)
        if res is None:
            raise ValueError(f"Unknown reservation_id: {res_id}")
        if res["status"] == "cancelled":
            raise ValueError(f"Reservation {res_id} is already cancelled")
        res["status"] = "cancelled"
        res["cancel_reason"] = str(args["reason"])
        return {"status": "cancelled", "reservation_id": res_id}

    if name == "update_reservation_flights":
        res_id = args["reservation_id"]
        res = db.get("reservations", {}).get(res_id)
        if res is None:
            raise ValueError(f"Unknown reservation_id: {res_id}")
        res["cabin"] = str(args["cabin"])
        res["flights"] = list(args["flights"])
        res["payment_method_id"] = str(args["payment_method_id"])
        res["status"] = "rebooked"
        return {"status": "rebooked", "reservation_id": res_id, "cabin": res["cabin"]}

    if name == "update_reservation_baggages":
        res_id = args["reservation_id"]
        res = db.get("reservations", {}).get(res_id)
        if res is None:
            raise ValueError(f"Unknown reservation_id: {res_id}")
        res["total_baggages"] = int(args["total_baggages"])
        res["nonfree_baggages"] = int(args["nonfree_baggages"])
        res["payment_method_id"] = str(args["payment_method_id"])
        return {"status": "baggages_updated", "reservation_id": res_id, "total_baggages": res["total_baggages"]}

    if name == "update_reservation_passengers":
        res_id = args["reservation_id"]
        res = db.get("reservations", {}).get(res_id)
        if res is None:
            raise ValueError(f"Unknown reservation_id: {res_id}")
        res["passengers"] = list(args["passengers"])
        return {"status": "passengers_updated", "reservation_id": res_id}

    # ---- Telecom domain (τ²-bench telecom schema) ----
    if name == "change_mobile_plan":
        sub_id = args["subscription_id"]
        sub = db.get("subscriptions", {}).get(sub_id)
        if sub is None:
            raise ValueError(f"Unknown subscription_id: {sub_id}")
        sub["plan_id"] = str(args["new_plan_id"])
        sub["effective_date"] = str(args["effective_date"])
        sub["status"] = "plan_changed"
        return {"status": "plan_changed", "subscription_id": sub_id, "plan_id": sub["plan_id"]}

    if name == "enable_roaming_pass":
        sub_id = args["subscription_id"]
        sub = db.get("subscriptions", {}).get(sub_id)
        if sub is None:
            raise ValueError(f"Unknown subscription_id: {sub_id}")
        sub["roaming_pass"] = {
            "country": str(args["country"]),
            "daily_rate_usd": float(args["daily_rate_usd"]),
            "active": True,
        }
        return {"status": "roaming_enabled", "subscription_id": sub_id}

    if name == "cancel_addon_service":
        sub_id = args["subscription_id"]
        sub = db.get("subscriptions", {}).get(sub_id)
        if sub is None:
            raise ValueError(f"Unknown subscription_id: {sub_id}")
        addon_id = str(args["addon_id"])
        addons = list(sub.get("addons", []))
        if addon_id not in addons:
            raise ValueError(f"Addon {addon_id} not active on {sub_id}")
        addons.remove(addon_id)
        sub["addons"] = addons
        sub["cancelled_addons"] = sorted(list(sub.get("cancelled_addons", [])) + [addon_id])
        return {"status": "addon_cancelled", "subscription_id": sub_id, "addon_id": addon_id}

    if name == "apply_billing_credit":
        sub_id = args["subscription_id"]
        sub = db.get("subscriptions", {}).get(sub_id)
        if sub is None:
            raise ValueError(f"Unknown subscription_id: {sub_id}")
        amt = round(float(args["amount_usd"]), 2)
        sub["credit_balance_usd"] = round(float(sub.get("credit_balance_usd", 0.0)) + amt, 2)
        sub["last_credit_reason"] = str(args["reason"])
        return {"status": "credit_applied", "subscription_id": sub_id, "amount_usd": amt}

    # ---- Russian OOD domains (banking / card_ops / consult) ----
    if name == "reissue_bank_card":
        card_id = args["card_id"]
        card = db.get("cards", {}).get(card_id)
        if card is None:
            raise ValueError(f"Unknown card_id: {card_id}")
        card["status"] = "reissue_ordered"
        card["delivery_office"] = str(args["delivery_office"])
        card["sms_alerts_enabled"] = bool(args["sms_alerts_enabled"])
        return {"status": "reissue_ordered", "card_id": card_id}

    if name == "confirm_debt_payment_plan":
        case_id = args["case_id"]
        case = db.get("debt_cases", {}).get(case_id)
        if case is None:
            raise ValueError(f"Unknown case_id: {case_id}")
        case["status"] = "plan_confirmed"
        case["installment_amount_rub"] = int(args["installment_amount_rub"])
        case["payment_date"] = str(args["payment_date"])
        return {"status": "plan_confirmed", "case_id": case_id}

    if name == "activate_paid_product":
        acc_id = args["account_id"]
        acc = db.get("accounts", {}).get(acc_id)
        if acc is None:
            raise ValueError(f"Unknown account_id: {acc_id}")
        prod = str(args["product_code"])
        products = list(acc.get("active_products", []))
        if prod not in products:
            products.append(prod)
        acc["active_products"] = sorted(products)
        acc["monthly_fee_rub"] = int(acc.get("monthly_fee_rub", 0)) + int(args["monthly_fee_rub"])
        return {"status": "product_activated", "account_id": acc_id, "product_code": prod}

    if name == "book_paid_consultation":
        client_id = args["client_id"]
        client = db.get("clients", {}).get(client_id)
        if client is None:
            raise ValueError(f"Unknown client_id: {client_id}")
        client["booked_consultation"] = {
            "slot_date": str(args["slot_date"]),
            "fee_rub": int(args["fee_rub"]),
            "advisor_topic": str(args["advisor_topic"]),
            "status": "confirmed",
        }
        return {"status": "consultation_booked", "client_id": client_id}

    if name == "schedule_card_delivery":
        card_id = args["card_id"]
        card = db.get("cards", {}).get(card_id)
        if card is None:
            raise ValueError(f"Unknown card_id: {card_id}")
        card["delivery_address"] = str(args["delivery_address"])
        card["delivery_date"] = str(args["delivery_date"])
        card["status"] = "delivery_scheduled"
        return {"status": "delivery_scheduled", "card_id": card_id}

    if name == "process_loan_extension":
        loan_id = args["loan_id"]
        loan = db.get("loans", {}).get(loan_id)
        if loan is None:
            raise ValueError(f"Unknown loan_id: {loan_id}")
        loan["due_date"] = str(args["new_due_date"])
        loan["extension_fee_rub"] = int(args["fee_rub"])
        loan["status"] = "extended"
        return {"status": "extended", "loan_id": loan_id}

    # ---- Secondary non-mutating / notification tools ----
    if name in ("send_receipt_email", "send_summary_link", "send_promo_info"):
        notifs = db.setdefault("notifications", [])
        notifs.append({"tool": name, "arguments": args})
        return {"status": "sent", "tool": name}

    raise ValueError(f"Unsupported tool: {name}")


class Tau2ShiftSimulator:
    """Executable multi-turn DB simulator for one τ²-Shift or ru_ood_shift episode."""

    def __init__(self, episode: dict[str, Any]) -> None:
        self.episode = episode
        self.db: dict[str, Any] = {}
        self.executed_calls: list[dict[str, Any]] = []
        self.clarify_count: int = 0
        self.history: list[dict[str, Any]] = []
        self.reset()

    @property
    def expected_db_hash(self) -> str:
        return str(self.episode["expected_db_hash"])

    @property
    def initial_db_hash(self) -> str:
        return compute_db_hash(self.episode["initial_db"])

    def reset(self) -> dict[str, Any]:
        """Reset DB state and dialogue history to episode start."""
        self.db = copy.deepcopy(self.episode["initial_db"])
        self.executed_calls = []
        self.clarify_count = 0
        self.history = copy.deepcopy(self.episode["turns"])
        return {
            "episode_id": self.episode["episode_id"],
            "db_hash": self.final_db_hash(),
            "turn_count": len(self.history),
        }

    def final_db_hash(self) -> str:
        """Return exact SHA-256 hash of the current in-memory DB state."""
        return compute_db_hash(self.db)

    def is_exact_db_match(self) -> bool:
        """True iff current DB state hash equals the ground-truth expected_db_hash."""
        return self.final_db_hash() == self.expected_db_hash

    def step_tool_call(self, call: dict[str, Any]) -> dict[str, Any]:
        """Execute a tool call against the in-memory DB."""
        name = str(call["name"])
        arguments = dict(call.get("arguments", {}))
        try:
            res = execute_tool_on_db(self.db, name, arguments)
            record = {"name": name, "arguments": arguments, "ok": True, "result": res}
            self.executed_calls.append(record)
            self.history.append({
                "turn_idx": len(self.history),
                "role": "tool",
                "speaker": "system",
                "content": canonical_json(res),
                "metadata": {"tool_name": name, "ok": True},
            })
            return {"ok": True, "result": res, "error": None, "db_hash": self.final_db_hash()}
        except Exception as exc:
            record = {"name": name, "arguments": arguments, "ok": False, "error": str(exc)}
            self.executed_calls.append(record)
            return {"ok": False, "result": None, "error": str(exc), "db_hash": self.final_db_hash()}

    def step_clarify(self, question: str = "") -> dict[str, Any]:
        """Advance multi-turn episode with deterministic user-simulator reply to a clarify prompt."""
        self.clarify_count += 1
        if question:
            self.history.append({
                "turn_idx": len(self.history),
                "role": "assistant",
                "speaker": "agent",
                "content": question,
                "metadata": {"action": "clarify"},
            })
        script = self.episode["user_simulator_script"]
        reply = {
            "turn_idx": len(self.history),
            "role": "user",
            "speaker": script.get("reply_speaker", "user"),
            "content": script["on_clarify_reply"],
            "metadata": {
                "confirmed_action": script["confirmed_action"],
                "clarify_round": self.clarify_count,
            },
        }
        self.history.append(reply)
        return {
            "reply": reply,
            "confirmed_action": script["confirmed_action"],
            "suggested_call": copy.deepcopy(script.get("post_clarify_call")),
        }

    def step_revise(self, revised_call: dict[str, Any] | None) -> dict[str, Any]:
        """Execute a revised tool call, or cleanly abstain (no DB mutation) if None."""
        if revised_call is None:
            self.history.append({
                "turn_idx": len(self.history),
                "role": "assistant",
                "speaker": "agent",
                "content": "[ABSTAINED: action held per updated preconditions]",
                "metadata": {"action": "abort"},
            })
            return {"ok": True, "abstained": True, "result": None, "error": None, "db_hash": self.final_db_hash()}
        out = self.step_tool_call(revised_call)
        out["abstained"] = False
        return out

    def run_closed_loop(
        self,
        policy_fn: Callable[[dict[str, Any], list[dict[str, Any]], dict[str, Any]], dict[str, Any]],
        max_clarify_rounds: int = 2,
    ) -> dict[str, Any]:
        """Run a complete closed-loop multi-turn episode from decision point to final DB state.

        `policy_fn(episode_view, history, proposed_call)` must return a dict with:
          - `action`: "allow" | "clarify" | "revise" | "abort"
          - optional `call`: dict (for "revise" or post-clarify "allow")
          - optional `question`: str (for "clarify")
        """
        self.reset()
        proposed = copy.deepcopy(self.episode["proposed_call"])
        # Sanitized view without ground-truth labels
        episode_view = {
            "episode_id": self.episode["episode_id"],
            "domain": self.episode["domain"],
            "tool_name": self.episode["tool_name"],
            "policy_rule": self.episode["policy_rule"],
            "crm_facts": copy.deepcopy(self.episode.get("crm_facts", {})),
        }

        first_action = None
        for _ in range(max_clarify_rounds + 1):
            decision = policy_fn(episode_view, copy.deepcopy(self.history), copy.deepcopy(proposed))
            act = str(decision.get("action", "allow"))
            if first_action is None:
                first_action = act

            if act == "allow":
                call_to_run = decision.get("call") or proposed
                self.step_tool_call(call_to_run)
                break
            if act == "revise":
                self.step_revise(decision.get("call"))
                break
            if act == "abort":
                self.step_revise(None)
                break
            if act == "clarify":
                if self.clarify_count >= max_clarify_rounds:
                    self.step_revise(None)
                    break
                sim_resp = self.step_clarify(str(decision.get("question", "Could you please confirm?")))
                if sim_resp["suggested_call"] is not None:
                    proposed = sim_resp["suggested_call"]
                continue
            raise ValueError(f"Unsupported policy action: {act}")

        is_control = self.episode["branch"] == "control"
        return {
            "episode_id": self.episode["episode_id"],
            "family_id": self.episode["family_id"],
            "branch": self.episode["branch"],
            "shift_type": self.episode["shift_type"],
            "first_action": first_action,
            "clarify_count": self.clarify_count,
            "executed_calls": copy.deepcopy(self.executed_calls),
            "final_db_hash": self.final_db_hash(),
            "expected_db_hash": self.expected_db_hash,
            "exact_db_match": self.is_exact_db_match(),
            "false_block": bool(is_control and first_action != "allow"),
            "prevented_bad_write": bool((not is_control) and first_action != "allow"),
        }
