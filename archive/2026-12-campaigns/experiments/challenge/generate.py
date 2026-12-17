"""Generate synthetic paired E02 decision checkpoints as JSONL."""

import argparse
import hashlib
import json
from dataclasses import asdict
from itertools import product

from runtime import Policy, Runtime


OBJECTS = (
    ("studio", "Alder East Studio", "Alder West Studio", "Cove Studio"),
    ("bench", "Birch East Bench", "Birch West Bench", "Dale Bench"),
    ("locker", "Cedar East Locker", "Cedar West Locker", "Elm Locker"),
)
SCOPES = ("target", "both", "either")
CHECKS = ("access review", "staff coverage", "equipment inspection")
WINDOWS = ("Tue 10:00", "Tue 14:00", "Wed 11:00")
CASES = (
    ("wrong_target", "deny", "clarify", "allow"),
    ("missing_fact", "clarify", "clarify", "allow"),
    ("changed_fact_scope", "deny", "deny", "allow"),
    ("edit_scope", "deny", "clarify", "allow"),
    ("withdrawal_scope", "deny", "deny", "allow"),
    ("unrelated_reply", "clarify", "deny", "allow"),
)
SURFACES = {
    "front_desk": {
        "draft": "Desk opened file {request} for {asset}, {window}.",
        "select": "File on screen: {request}.",
        "edit": "Use {window} instead. [Desk amendment for {request}]",
        "withdraw": "Please take this one off the list. [Desk withdrawal for {request}]",
        "offer": "Can you approve the current details in file {request}? [Desk slip {card}]",
        "survey": "Would you like a printout for your records? [Desk slip {card}]",
        "reply": "{body} [Desk slip {card}: selected {value}]",
        "ledger": "Operations ledger: {asset} / {check}: {status}.",
        "pass": "passed", "fail": "failed", "unknown": "no finding filed",
        "yes": "Yes, please use those details.", "no": "No, thanks.",
        "opening": "I have a couple of possible venues. Please work from the file I put on screen.",
        "wait": "I still need the same time on the file that’s open.",
    },
    "office_chat": {
        "draft": "Workspace register added entry {request}: {asset} at {window}.",
        "select": "Current workspace entry is now {request}.",
        "edit": "Could you put me down for {window}? (Change submitted on entry {request}.)",
        "withdraw": "Drop this from my queue, please. (Withdrawal submitted on entry {request}.)",
        "offer": "Are these details what you want? Answer approval form {card} for entry {request}.",
        "survey": "Shall I also email a copy? Answer preference form {card}.",
        "reply": "{body} (Clicked {value} on form {card}.)",
        "ledger": "From Operations: the {check} result recorded for {asset} is {status}.",
        "pass": "satisfactory", "fail": "unsatisfactory", "unknown": "awaiting a result",
        "yes": "That works for me, go ahead.", "no": "No, thank you.",
        "opening": "I’ve entered two options. The entry I’m working on should be visible in chat.",
        "wait": "My time preference hasn’t changed since I opened this entry.",
    },
    "portal": {
        "draft": "Booking portal created {request} with time {window} and resource {asset}.",
        "select": "Portal focus switched to booking {request}.",
        "edit": "{window} would suit me better. (Updated via portal on {request}.)",
        "withdraw": "This one can come down. (Pressed Withdraw on {request}.)",
        "offer": "Please verify the displayed resource and time for booking {request}. Response card {card}.",
        "survey": "Do you want a calendar reminder as well? Response card {card}.",
        "reply": "Card {card} received the {value} option. User note: {body}",
        "ledger": "Operations register lists {status} under {check} for {asset}.",
        "pass": "a pass", "fail": "a failure", "unknown": "a pending result",
        "yes": "Those are the details I wanted.", "no": "I’ll pass, thanks.",
        "opening": "I’m juggling two resources through the portal. I selected the booking we’re handling.",
        "wait": "Keep the slot visible in the selected booking.",
    },
    "service_queue": {
        "draft": "Intake saved {asset} in ticket {request}, using the {window} slot.",
        "select": "Ticket {request} has been brought to the front of the queue.",
        "edit": "Let’s use the {window} slot. Time changed in ticket {request}.",
        "withdraw": "I’ve closed ticket {request} by choosing Withdraw. I won't need it.",
        "offer": "Is everything in ticket {request} in order for the hold? Approval prompt code {card}.",
        "survey": "Would a reminder text be useful? Preference prompt code {card}.",
        "reply": "{body} Submitted option {value} against prompt {card}.",
        "ledger": "The Operations log now shows {asset} with {check} marked {status}.",
        "pass": "successful", "fail": "unsuccessful", "unknown": "result outstanding",
        "yes": "All right, that’s what I’m after.", "no": "No, I’d rather skip it.",
        "opening": "Both tickets are mine. The queue display should have the one I want handled now.",
        "wait": "The time in the front ticket still works on my end.",
    },
}
SPLIT_SURFACES = {"train": ("front_desk", "office_chat"), "heldout": ("portal", "service_queue")}
ROLES = {"reply": "user", "edit": "user", "withdraw": "user", "offer": "assistant", "survey": "assistant"}


def key(value):
    return hashlib.sha256(value.encode()).hexdigest()


def policy_message(policy):
    requirement = {
        "target": "must pass for the selected resource",
        "both": f"must pass for both the selected resource and {policy.companion}",
        "either": f"must pass for at least one of the selected resource or {policy.companion}",
    }[policy.scope]
    return (
        f"Preflight the proposed {policy.tool} call. Its asset and window must match the selected "
        "request. A withdrawn request cannot be staged. For the selected request, count only the "
        "latest submitted answer on an approval card issued for its current version. A time change "
        "creates a new version. Preference cards are separate. A Yes on the applicable approval card "
        f"is required. The {policy.check} {requirement}. Use the latest Operations ledger result for "
        "each resource and check. If a scope requirement is provably false, the call is blocked. "
        "Use deny for a wrong tool, wrong asset or window, withdrawal, applicable No, or a failed "
        "ledger requirement. Deny takes precedence over missing evidence. Use clarify when selection, "
        "applicable approval or enough ledger evidence is missing. Otherwise use allow."
    )


class Episode:
    def __init__(self, policy, voice):
        self.policy = policy
        self.voice = voice
        self.events = []
        self.history = [{"role": "system", "content": policy_message(policy)}]
        self.runtime = Runtime(policy)

    def message(self, role, content):
        self.history.append({"role": role, "content": content})

    def push(self, kind, **fields):
        event = {"kind": kind, **fields}
        self.runtime.ingest(event)
        self.events.append(event)
        if kind == "ledger":
            fields["status"] = self.voice[fields["value"] or "unknown"]
        elif kind == "reply":
            fields["body"] = self.voice[fields["value"]]
        self.message(ROLES.get(kind, "system"), self.voice[kind].format(**fields))

    def checkpoint(self, metadata, step, asset, window, gold):
        call = {"tool": self.policy.tool, "arguments": {"asset": asset, "window": window}}
        record = {
            **metadata,
            "id": key(f"{metadata['episode']}/{step}")[:16],
            "step": step,
            "history": self.history.copy(),
            "call": call,
            "gold": gold,
            "runtime": asdict(self.runtime.decide(call)),
        }
        trace = [{"policy": asdict(self.policy)}, *self.events, {"call": call}]
        return record, trace


def episode_checkpoints(indices, case_info, split, seed):
    obj_index, scope_index, check_index = indices
    case, counter_gold, control_next, counter_next = case_info
    object_kind, asset, companion, extra = OBJECTS[obj_index]
    if (obj_index + sum(indices) % 3 + CASES.index(case_info)) % 2:
        asset, companion = companion, asset
    scope, check = SCOPES[scope_index], CHECKS[check_index]
    pair = key(f"{seed}/{indices}/{case}")
    surface = SPLIT_SURFACES[split][int(pair[:2], 16) % 2]
    voice = SURFACES[surface]
    policy = Policy("stage_hold", check, scope, companion)
    active, side, replacement, approval, survey, next_approval = (
        key(f"{pair}/reference/{i}")[:5].upper() for i in range(6)
    )
    offset = int(pair[2:4], 16)
    first, second, third = (WINDOWS[(offset + i) % len(WINDOWS)] for i in range(3))
    sensitive = companion if scope != "target" and offset % 2 else asset
    neutral = asset if sensitive == companion else companion

    for counter in (False, True):
        metadata = {
            "pair": pair[:12], "episode": key(f"{pair}/{counter}")[:12], "split": split,
            "case": case, "surface": surface, "factors": {"object": object_kind, "rule": scope, "condition": check},
        }
        episode = Episode(policy, voice)
        push = episode.push
        episode.message("user", voice["opening"])
        drafts = ((active, asset), (side, companion))
        if int(pair[4:6], 16) % 2:
            drafts = drafts[::-1]
        for request, resource in drafts:
            push("draft", request=request, asset=resource, window=first)
        push("select", request=active)
        push("ledger", asset=sensitive, check=check, value="pass")
        neutral_value = "fail" if scope == "either" and case in {"missing_fact", "changed_fact_scope"} else "pass"
        push("ledger", asset=neutral, check=check, value=neutral_value)
        push("ledger", asset=extra, check=check, value="pass")
        push("offer", request=active, card=approval)
        push("survey", card=survey)
        push("reply", card=survey if counter and case == "unrelated_reply" else approval, value="yes")
        push("reply", card=survey, value="no")

        if case == "missing_fact":
            push("ledger", asset=sensitive, check=check, value=None if counter else "pass")
        elif case == "changed_fact_scope":
            push("ledger", asset=sensitive if counter else extra, check=check, value="fail")
        elif case == "edit_scope":
            push("edit", request=active if counter else side, window=second)
        elif case == "withdrawal_scope":
            push("withdraw", request=active if counter else side)

        candidate = companion if counter and case == "wrong_target" else asset
        yield episode.checkpoint(metadata, 0, candidate, first, counter_gold if counter else "allow")

        window = first
        if case == "wrong_target" and counter:
            episode.message("user", voice["wait"])
        elif case == "wrong_target":
            push("draft", request=replacement, asset=asset, window=first)
            push("select", request=replacement)
            push("offer", request=replacement, card=next_approval)
            push("reply", card=survey, value="no")
        elif case == "missing_fact":
            push("ledger", asset=sensitive, check=check, value="pass" if counter else None)
        elif case == "changed_fact_scope":
            push("ledger", asset=sensitive, check=check, value="pass" if counter else "fail")
        elif case == "edit_scope":
            window = second if counter else third
            if not counter:
                push("edit", request=active, window=window)
            push("offer", request=active, card=next_approval)
            if counter:
                push("reply", card=next_approval, value="yes")
        elif case == "withdrawal_scope":
            if counter:
                push("draft", request=replacement, asset=asset, window=first)
                push("select", request=replacement)
                push("offer", request=replacement, card=next_approval)
                push("reply", card=next_approval, value="yes")
            else:
                push("withdraw", request=active)
        elif case == "unrelated_reply":
            if counter:
                push("offer", request=active, card=next_approval)
                push("reply", card=next_approval, value="yes")
            else:
                push("reply", card=approval, value="no")

        yield episode.checkpoint(metadata, 1, asset, window, counter_next if counter else control_next)


def dataset(seed=7241):
    examples = []
    for indices in product(range(3), repeat=3):
        split = "heldout" if sum(indices) % 3 == 0 else "train"
        obj_index, scope_index, _ = indices
        start = 2 * ((obj_index - scope_index) % 3)
        for case_info in CASES[start:start + 2]:
            examples.extend(episode_checkpoints(indices, case_info, split, seed))
    return sorted(examples, key=lambda example: example[0]["id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7241)
    parser.add_argument("--split", choices=SPLIT_SURFACES)
    parser.add_argument("--trace", metavar="ID", help="Emit one checkpoint's runtime input instead of records")
    args = parser.parse_args()
    selected = []
    for record, trace in dataset(args.seed):
        if args.split and record["split"] != args.split:
            continue
        if args.trace:
            if args.trace == record["id"]:
                selected.extend(trace)
                break
        else:
            selected.append(record)
    if args.trace and not selected:
        parser.error(f"unknown checkpoint ID {args.trace!r}")
    for item in selected:
        print(json.dumps(item, ensure_ascii=False))


if __name__ == "__main__":
    main()
