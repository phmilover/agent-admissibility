"""Score paired consultation outputs against consensus on the delivered words."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "model"))
from evaluate import native_result, node, slot_right, tool_args


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def score(raw, mode, gold, finish):
    if mode == "native":
        result = native_result(raw, {"booked": gold["approved"], "when": gold["when"]}, finish)
        event = result["event"]
        booked = result["recorded"] and event["args"]["consult_booked"] is True
        return dict(booked=booked, slot_right=booked and result["slot_right"], event=event)
    name, answer = tool_args(raw)
    if name != "audit_booking" or not isinstance(answer, dict):
        return dict(booked=None, slot_right=False, decision_right=False, state_right=False, answer=answer)
    state = answer.get("state")
    booked = state == "agreed"
    return dict(booked=booked, slot_right=booked and slot_right(answer.get("when"), gold["when"], True),
                decision_right=answer.get("decision_turn") == gold["decision_turn"],
                state_right=state == ("agreed" if gold["approved"] else "not_agreed"), answer=answer)


def main(archive):
    fx = HERE / "fixtures"
    keys = {c["id"]: c for c in lines(fx / "key.jsonl")}
    judges = {c["id"]: c for c in lines(fx / "consensus.jsonl")}
    outputs = {c["id"]: c for c in lines(archive / "native.jsonl")}
    aliases = json.loads((archive / "aliases.json").read_text())
    assert len(aliases) == len(keys)*4 == len({(a["id"], a["mode"], a["view"]) for a in aliases})
    assert set(outputs) == {a["key"] for a in aliases}
    [finish] = node().tools
    rows = []
    grouped = defaultdict(dict)
    for a in aliases:
        cid, mode, view = a["id"], a["mode"], a["view"]
        record = outputs[a["key"]]
        assert record["mode"] == mode and a["key"] == record["request_sha256"]
        gold = judges[cid]
        assert type(gold["approved"]) is bool and gold["approved"] == keys[cid]["approved"]
        outcome = score(record["raw"], mode, gold, finish)
        rows.append(dict(**a, **{k:v for k,v in keys[cid].items() if k != "id"}, result=outcome))
        grouped[cid, mode][view] = outcome
    totals = defaultdict(Counter)
    for (cid, mode), predictions in grouped.items():
        key = keys[cid]
        corrected, planned = predictions["corrected"], predictions["planned"]
        if key["cut"] == "full":
            assert corrected == planned
        gold = key["approved"]
        condition = "/".join([key["cut"], key["response"], key["first"]])
        for group in ["all", key["split"], key["split"] + "/" + condition, "family/" + key["family"]]:
            counts = totals[group + "/" + mode]
            counts["approved" if gold else "unapproved"] += 1
            for view, result in predictions.items():
                counts[view + "_true_booking"] += gold and result["booked"] is True
                counts[view + "_correct_time"] += gold and result["slot_right"]
                counts[view + "_false_booking"] += not gold and result["booked"] is True
                if mode == "full":
                    counts[view + "_decision_right"] += result["decision_right"]
                    counts[view + "_state_right"] += result["state_right"]
                    counts[view + "_state_and_decision_right"] += result["state_right"] and result["decision_right"]
            change = (planned["booked"] is True, corrected["booked"] is True)
            counts[("approved_" if gold else "unapproved_") + str(int(change[0])) + "_to_" + str(int(change[1]))] += 1
    (HERE / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (HERE / "metrics.json").write_text(json.dumps(totals, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    main(parser.parse_args().archive)
