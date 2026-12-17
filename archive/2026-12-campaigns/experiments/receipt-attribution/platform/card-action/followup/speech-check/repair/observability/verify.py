"""Audit intrinsic status ambiguity by grouping the exact actor messages and tools."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path.home() / "bm-work/sites/admissibility-guard-repair-20261203/inputs"


def main():
    keyfile, jobfile = DATA / "key.jsonl", DATA / "jobs.jsonl"
    pin = json.loads((HERE.parent / "freeze.json").read_bytes())
    for file, field in ((keyfile, "key_sha256"), (jobfile, "jobs_sha256")):
        assert hashlib.sha256(file.read_bytes()).hexdigest() == pin[field]
    keys = {r["id"]: r for r in map(json.loads, keyfile.read_bytes().splitlines())}
    groups = defaultdict(lambda: defaultdict(list))
    for job in map(json.loads, jobfile.read_bytes().splitlines()):
        cid = job.pop("id")
        k = keys[cid]
        assert set(job) == {"messages", "tools"}
        text = json.dumps(job, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        tag = hashlib.sha256(text.encode()).hexdigest()
        groups[(k["visibility"], k["arm"])][tag].append(k)
    cases, metrics = [], {}
    for (visibility, arm), inputs in groups.items():
        cell = Counter()
        for tag, rows in inputs.items():
            n = Counter(r["status"] for r in rows)
            cell.update(n=sum(n.values()), unique=1, mixed_groups=len(n)>1,
                        rows_in_mixed=sum(n.values()) if len(n)>1 else 0,
                        inevitable_errors_if_answered=min(n.values()) if len(n)>1 else 0)
            cases.append(dict(visibility=visibility, arm=arm, input_sha256=tag,
                              counts=n, ids=[r["id"] for r in rows]))
        cell["max_correct_if_answered"] = cell["n"] - cell["inevitable_errors_if_answered"]
        metrics[visibility + "/" + arm] = cell
    assert len(cases) == 112 and sum(c["n"] for c in metrics.values()) == 224
    for name, result in (("metrics.json", metrics), ("cases.json", cases)):
        (HERE / name).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    for group, c in metrics.items(): print(group, dict(c))


if __name__ == "__main__":
    main()
