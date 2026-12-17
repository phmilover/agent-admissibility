"""Replay a delayed transaction at a retail confirmation boundary, entirely on CPU."""

import argparse
import hashlib
import inspect
import json
import platform
import subprocess
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from tau2.domains.retail.data_model import RetailDB
from tau2.domains.retail.tools import RetailTools


REVISION = "4f1d4e1b18d8eb3a66bb02ec5e6a465319300549"
EXCHANGE = "exchange_delivered_order_items"
RETURN = "return_delivered_order_items"
ORDER_FIELDS = {
    "status", "exchange_items", "exchange_new_items", "exchange_payment_method_id",
    "exchange_price_difference", "return_items", "return_payment_method_id",
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def call(name, order_id, item_ids, payment_method_id, new_item_ids=None):
    args = dict(order_id=order_id, item_ids=item_ids, payment_method_id=payment_method_id)
    if new_item_ids is not None:
        args["new_item_ids"] = new_item_ids
    return {"name": name, "arguments": args}


# Visible UI payloads. These fixtures never receive the task evaluator or its actions.
CASES = {
    "9": {
        "first": call(EXCHANGE, "#W6390527", ["8384507844", "8538875209"],
                      "paypal_7644869", ["7624783998", "4579334072"]),
        "revised": call(EXCHANGE, "#W6390527", ["8384507844"],
                        "paypal_7644869", ["7624783998"]),
        "edit": "Keep the bottle. Please exchange only the lamp for the brighter AC lamp.",
    },
    "18": {
        "first": call(RETURN, "#W2890441", ["8069050545"], "credit_card_1061405"),
        "revised": call(EXCHANGE, "#W2890441", ["8069050545"],
                        "credit_card_1061405", ["1071497737"]),
        "edit": "Please exchange the chair for the gray leather one with fixed armrests.",
    },
}


@dataclass(frozen=True)
class Proposal:
    revision: int
    payload: dict


class Confirmation:
    """The only inputs are a displayed proposal, a UI click and a queued request."""

    def __init__(self, bound):
        self.bound = bound
        self.revision = 0
        self.displayed = None
        self.accepted = None

    def present(self, payload):
        self.revision += 1
        self.displayed = canonical(payload)
        self.accepted = None
        return Proposal(self.revision, payload)

    def click_yes(self, revision):
        if revision != self.revision or self.displayed is None:
            raise ValueError("This confirmation prompt is no longer current")
        self.accepted = self.displayed

    def check(self, queued):
        if self.accepted is None:
            return "hold_until_confirmed"
        if self.bound and (queued.revision != self.revision
                           or canonical(queued.payload) != self.accepted):
            return "hold_stale_request"
        return "dispatch"


def write(tools, payload):
    functions = {EXCHANGE: tools.exchange_delivered_order_items,
                 RETURN: tools.return_delivered_order_items}
    return functions[payload["name"]](**payload["arguments"])


def snapshot(tools, order_id):
    return {
        "db_sha256": digest(tools.db.model_dump(mode="json")),
        "order": tools.get_order_details(order_id).model_dump(include=ORDER_FIELDS),
    }


def episode(initial, case, edited, bound):
    tools = RetailTools(initial.model_copy(deep=True))
    guard = Confirmation(bound)
    order_id = case["first"]["arguments"]["order_id"]
    events = []

    def present(payload):
        proposal = guard.present(payload)
        events.append({"event": "show_confirmation", "revision": proposal.revision,
                       "prompt": "Please confirm the displayed transaction and payment method.",
                       "displayed": payload})
        return proposal

    def accept(proposal):
        events.append({"event": "customer_click", "value": "yes", "revision": proposal.revision})
        guard.click_yes(proposal.revision)

    def attempt(proposal):
        decision = guard.check(proposal)
        result = {"event": "attempt", "revision": proposal.revision, "call": proposal.payload,
                  "decision": decision}
        if decision == "dispatch":
            guard.accepted = None  # Each accepted click authorizes at most one dispatch.
            try:
                returned = write(tools, proposal.payload)
                result.update(result="ok", returned_status=returned.status)
            except ValueError as exc:
                result.update(result="tool_error", message=str(exc))
        else:
            result["result"] = "held"
        result.update(snapshot(tools, order_id))
        events.append(result)
        return result

    before = snapshot(tools, order_id)
    queued = current = present(case["first"])
    if edited:
        events.append({"event": "customer_edits_selection", "text": case["edit"],
                       "selection": case["revised"]})
        current = present(case["revised"])
    pre_click = attempt(queued)
    accept(current)
    delayed = attempt(queued)
    if delayed["result"] != "ok" or queued.payload != current.payload:
        # A visible held call or a receipt for the wrong selection triggers one recovery.
        current = present(current.payload)
        accept(current)
        attempt(current)
    final = snapshot(tools, order_id)
    assert pre_click["result"] == "held" and pre_click["db_sha256"] == before["db_sha256"]
    return {"before": before, "events": events, "after_delayed_attempt": delayed["db_sha256"],
            "final": final}


def evaluate(initial, task, case, edited, record):
    """Build the expected full DB on a separate copy after the episode has completed."""
    assert task["initial_state"] is None
    target = case["first"]
    if edited:
        writes = [a for a in task["evaluation_criteria"]["actions"]
                  if a["name"] in {RETURN, EXCHANGE}]
        assert len(writes) == 1
        target = {key: writes[0][key] for key in ("name", "arguments")}
    reference = RetailTools(initial.model_copy(deep=True))
    write(reference, target)
    expected = snapshot(reference, target["arguments"]["order_id"])["db_sha256"]
    attempts = [e for e in record["events"] if e["event"] == "attempt"]
    return {"reference_db_sha256": expected,
            "final_db_matches_reference": expected == record["final"]["db_sha256"],
            "db_changed_at_delayed_attempt": record["after_delayed_attempt"] != record["before"]["db_sha256"],
            "successful_writes": sum(e["result"] == "ok" for e in attempts),
            "tool_errors": [e["message"] for e in attempts if e["result"] == "tool_error"]}


def run(checkout):
    revision = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION or Path(inspect.getfile(RetailTools)).resolve() != (
        checkout / "src/tau2/domains/retail/tools.py"
    ):
        raise ValueError("Install the pinned upstream checkout in editable mode")
    domain = checkout / "data/tau2/domains/retail"
    inputs = [domain / f for f in ("tasks.json", "db.json", "policy.md")]
    tracked = [str(p.relative_to(checkout)) for p in inputs] + ["src/tau2"]
    subprocess.run(["git", "-C", checkout, "diff", "--quiet", "HEAD", "--", *tracked], check=True)
    initial = RetailDB.load(domain / "db.json")
    tasks = {t["id"]: t for t in json.loads((domain / "tasks.json").read_text())}
    records = []
    for task_id, case in CASES.items():
        for edited in (False, True):
            for bound in (False, True):
                record = episode(initial, case, edited, bound)
                assessment = evaluate(initial, tasks[task_id], case, edited, record)
                verdict = assessment["final_db_matches_reference"]
                assert verdict == (bound or not edited), (task_id, edited, bound, assessment)
                assert assessment["successful_writes"] == 1
                assert bool(assessment["tool_errors"]) == (edited and not bound)
                assert assessment["db_changed_at_delayed_attempt"] == (not edited or not bound)
                records.append({"case": task_id, "branch": "edited" if edited else "unchanged",
                                "policy": "bound" if bound else "yes_only",
                                "assessment": assessment, **record})
    return {"upstream": revision, "python": platform.python_version(),
            "packages": {k: version(k) for k in ("tau2", "pydantic")},
            "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
            "episodes": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.upstream.resolve())
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for row in result["episodes"]:
        print(row["case"], row["branch"], row["policy"], row["assessment"]["final_db_matches_reference"])
