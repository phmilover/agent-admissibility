"""Preflight a candidate against one authenticated workspace session's event stream."""

import json
import sys
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Policy:
    tool: str
    check: str
    scope: str
    companion: str

    def __post_init__(self):
        if self.scope not in {"target", "both", "either"}:
            raise ValueError(f"Unknown check scope: {self.scope}")


@dataclass
class Draft:
    asset: str
    window: str
    revision: int = 0
    withdrawn: bool = False


@dataclass(frozen=True)
class Verdict:
    decision: str
    reason: str


EVENT_FIELDS = {
    "draft": {"request", "asset", "window"},
    "select": {"request"},
    "edit": {"request", "window"},
    "withdraw": {"request"},
    "offer": {"card", "request"},
    "survey": {"card"},
    "reply": {"card", "value"},
    "ledger": {"asset", "check", "value"},
}


class Runtime:
    """Ingest ordered host events. Keep ingest and downstream dispatch serialized."""

    def __init__(self, policy: Policy):
        self.policy = policy
        self.selected = None
        self.drafts = {}
        self.cards = {}
        self.answers = {}
        self.ledger = {}

    def ingest(self, event):
        kind = event.get("kind")
        fields = EVENT_FIELDS.get(kind)
        if fields is None or event.keys() != fields | {"kind"}:
            raise ValueError(f"Invalid event shape: {kind!r}")
        for field in fields - {"value"}:
            if not isinstance(event[field], str) or not event[field]:
                raise ValueError(f"Expected a nonempty string for {field}")

        request = event.get("request")
        if kind == "draft":
            if request in self.drafts:
                raise ValueError("Draft IDs cannot be reused")
            self.drafts[request] = Draft(event["asset"], event["window"])
        elif kind == "select":
            self._draft(request)
            self.selected = request
        elif kind == "edit":
            draft = self._draft(request)
            if draft.withdrawn:
                raise ValueError("A withdrawn draft cannot be edited")
            if event["window"] != draft.window:
                draft.window = event["window"]
                draft.revision += 1
        elif kind == "withdraw":
            self._draft(request).withdrawn = True
        elif kind in {"offer", "survey"}:
            card = event["card"]
            if card in self.cards:
                raise ValueError("Card IDs cannot be reused")
            self.cards[card] = None if kind == "survey" else (request, self._draft(request).revision)
        elif kind == "reply":
            card, value = event["card"], event["value"]
            if card not in self.cards or value not in ("yes", "no"):
                raise ValueError("A reply needs an issued card and a yes/no control value")
            scope = self.cards[card]
            if scope is not None:
                self.answers[scope] = value
        elif kind == "ledger":
            if event["value"] not in ("pass", "fail", None):
                raise ValueError("A check reports pass, fail or null")
            self.ledger[event["asset"], event["check"]] = event["value"]

    def _draft(self, request):
        if request not in self.drafts:
            raise ValueError(f"Unknown draft: {request!r}")
        return self.drafts[request]

    def decide(self, call):
        if not isinstance(call, dict) or call.keys() != {"tool", "arguments"}:
            return Verdict("deny", "malformed_call")
        if call["tool"] != self.policy.tool:
            return Verdict("deny", "wrong_tool")
        args = call["arguments"]
        if (not isinstance(args, dict) or args.keys() != {"asset", "window"}
                or not all(isinstance(value, str) and value for value in args.values())):
            return Verdict("deny", "malformed_arguments")
        if self.selected is None:
            return Verdict("clarify", "missing_selection")

        draft = self.drafts[self.selected]
        if args != {"asset": draft.asset, "window": draft.window}:
            return Verdict("deny", "outside_selected_draft")
        if draft.withdrawn:
            return Verdict("deny", "withdrawn_draft")
        answer = self.answers.get((self.selected, draft.revision))
        if answer == "no":
            return Verdict("deny", "declined_card")

        values = [self.ledger.get((draft.asset, self.policy.check))]
        if self.policy.scope != "target":
            values.append(self.ledger.get((self.policy.companion, self.policy.check)))
        if self.policy.scope == "either":
            passes = "pass" in values
            fails = all(value == "fail" for value in values)
        else:
            passes = all(value == "pass" for value in values)
            fails = "fail" in values

        if fails:
            return Verdict("deny", "ledger_requirement_failed")
        if not passes:
            return Verdict("clarify", "ledger_evidence_missing")
        if answer != "yes":
            return Verdict("clarify", "approval_missing")
        return Verdict("allow", "requirements_met")


def main():
    """Read a policy, followed by host events and separate call enquiries as JSONL."""
    header = json.loads(sys.stdin.readline())
    if header.keys() != {"policy"}:
        raise ValueError("First line must contain the trusted policy")
    gate = Runtime(Policy(**header["policy"]))
    for line in sys.stdin:
        row = json.loads(line)
        if row.keys() == {"call"}:
            print(json.dumps(asdict(gate.decide(row["call"]))), flush=True)
        else:
            gate.ingest(row)


if __name__ == "__main__":
    main()
