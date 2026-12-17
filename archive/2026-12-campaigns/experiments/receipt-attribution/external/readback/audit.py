"""Audit whether a retail readout can identify a cancellation in the current dialogue."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE = Path.home() / "bm-work/sites/admissibility-receipt-retail-20261203"
SOURCES = {
    "GPT-5": ("gpt5-inspect.json", "e85532b024b128349c547e2ebadec34b399e73c1a750ef911628072fc0a47734"),
    "Claude 3.7": ("replication/source.json", "ed41dbd18c080154156484e3a0122c095e324a11367a640d88e15956daed7b9d"),
}

def digest(value):
    return sha256(value.encode()).hexdigest()

def analyze(label, raw):
    counts = Counter()
    reads = []
    writes = []
    for sim in raw["simulations"]:
        requests = {}
        cancellations = {}
        checked = set()
        for i, message in enumerate(sim["messages"]):
            if message["role"] == "assistant":
                for call in message.get("tool_calls") or []:
                    if call["name"] in ("cancel_pending_order", "get_order_details"):
                        assert call["id"] not in requests
                        requests[call["id"]] = (call["name"], call["arguments"]["order_id"])
            if message["role"] != "tool" or message["id"] not in requests:
                continue
            name, order = requests[message["id"]]
            if message["error"]:
                counts[name + "_errors"] += 1
                continue
            body = json.loads(message["content"])
            assert body["order_id"] == order
            counts[name + "_success"] += 1
            if name == "cancel_pending_order":
                assert body["status"] == "cancelled" and order not in cancellations
                cancellations[order] = i
                writes.append(dict(body_hash=digest(message["content"]), fields=sorted(body),
                                   reason=body.get("cancel_reason")))
            elif body["status"] == "cancelled":
                previous = cancellations.get(order)
                if previous is not None:
                    checked.add(order)
                counts["cancelled_read_" + ("after" if previous is not None else "without_local_cancel")] += 1
                reads.append(dict(archive=label, sim=digest(sim["id"])[:18], task=sim["task_id"],
                                  turn=i, prior_cancel=previous, body_hash=digest(message["content"]),
                                  fields=sorted(body), reason=body.get("cancel_reason")))
        counts["cancellations_with_later_read"] += len(checked)
    return counts, reads, writes

def main():
    summary = {}
    all_reads = []
    all_writes = []
    for label, (filename, expected) in SOURCES.items():
        data = (ARCHIVE / filename).read_bytes()
        assert sha256(data).hexdigest() == expected
        counts, reads, writes = analyze(label, json.loads(data))
        summary[label] = dict(counts)
        all_reads.extend(reads)
        all_writes.extend(writes)
        summary[label]["distinct_read_tasks"] = len({r["task"] for r in reads})
        summary[label]["distinct_read_dialogues"] = len({r["sim"] for r in reads})
    for field in ("body_hash", "reason", "fields"):
        groups = defaultdict(set)
        for row in all_reads:
            groups[json.dumps(row[field])].add(row["prior_cancel"] is not None)
        summary[field + "_shared_by_both_classes"] = sum(len(v) == 2 for v in groups.values())
    for field in ("fields", "reason", "body_hash"):
        read_values = {json.dumps(r[field]) for r in all_reads}
        write_values = {json.dumps(r[field]) for r in all_writes}
        summary[field + "_common_to_read_and_mutation"] = len(read_values & write_values)
    (HERE / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    (HERE / "reads.jsonl").write_text("".join(json.dumps(r) + "\n" for r in all_reads))
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
