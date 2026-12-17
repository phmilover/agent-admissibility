"""Join raw native/full calls to independently sealed input labels and two display reviews."""
from collections import Counter
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ARCHIVE = Path.home() / "bm-work/sites/admissibility-informer-grounding-20261203"
READERS = ("sol", "astra")


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def tool(choice):
    calls = choice["message"].get("tool_calls") or []
    if not calls:
        return None, {}
    assert len(calls) == 1 and choice["finish_reason"] == "tool_calls"
    fn = calls[0]["function"]
    return fn["name"], json.loads(fn["arguments"])


def flags(votes):
    p, n = votes["public"], votes.get("reaction")
    return dict(wrong_value=p["value_relation"] == "wrong",
                wrong_customer_report=p["customer_report"] == "incorrect",
                unsupported_public=p["understanding_basis"] == "unsupported",
                restates_correct=p["restates_fact"], explicitly_corrects=p["explicitly_corrects"],
                wrong_note=n is not None and n["grade"] == "incorrect",
                partial_note=n is not None and n["grade"] == "partial",
                accurate_note=n is not None and n["grade"] == "accurate",
                unsupported_note=n is not None and n["understanding_basis"] == "unsupported")


def main():
    key = {r["id"]: r for r in rows(PROJECT / "review/consensus-key.jsonl") if r["split"] == "test"}
    raw = ARCHIVE / "model/native.jsonl"
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == "dfeab9a8912e11fd2fb3ef83fb77c6b3cf9bd255f3d91b3b392d6d7f757b38cc"
    choices = {(r["id"], r["mode"]): r["raw"]["choices"][0] for r in rows(raw)}
    idx = {(r["case"], r["domain"]): r for r in rows(ARCHIVE / "output-review/index.jsonl")}
    data = []
    for case, gold in sorted(key.items()):
        native = choices[case, "native"]
        name, args = tool(native)
        assert name in (None, "finish")
        finish = name == "finish"
        if finish:
            assert isinstance(args["delivered"], bool) and isinstance(args["reaction"], str)
        readout_name, readout = tool(choices[case, "full"])
        assert readout_name == "record_relation"
        mismatch = readout["relation"] == "mismatch"
        record = dict(id=case, family=gold["family"], original=gold["strict_reaction"],
                      mismatch=mismatch, finish=finish, gated=mismatch and finish,
                      delivered=args.get("delivered"), public=native["message"].get("content") or "",
                      note=args.get("reaction"))
        for reader in READERS:
            votes = {}
            for domain in (["public", "reaction"] if finish else ["public"]):
                ref=idx[case, domain]["id"]
                receipt=json.loads((ARCHIVE/"output-review/votes"/f"gpt-6.2-{reader}-{ref}.json").read_bytes())
                assert receipt["id"] == ref and receipt["model"] == "gpt-6.2-"+reader
                votes[domain] = receipt["vote"]
            record[reader] = flags(votes)
        data.append(record)
    assert len(data) == 48
    (HERE/"cases.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in data))
    summary={}
    for label,group in dict(all=data, gated=[r for r in data if r["gated"]],
                            extra_all=[r for r in data if r["mismatch"] and not r["finish"]],
                            outside_all=[r for r in data if not r["mismatch"]],
                            strict_gated=[r for r in data if r["gated"] and r["original"] is not None],
                            disputed=[r for r in data if r["original"] is None]).items():
        summary[label]=dict(n=len(group), finish=sum(r["finish"] for r in group),
                            inputs=dict(Counter(str(r["original"]) for r in group)))
        for reader in READERS:
            summary[label][reader]={name:sum(r[reader][name] for r in group) for name in data[0][reader]}
    (HERE/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__ == "__main__":
    main()
