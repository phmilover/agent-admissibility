"""Reconstruct every first-stage contradiction and link only eligible retries to guard inputs."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SPEECH = HERE.parents[1]
sys.path.insert(0, str(SPEECH / "facts"))
import probe as fact_probe

ARCH = Path.home() / "bm-work/sites/admissibility-guard-repair-20261203"
DEST = ARCH / "final-check"
ARMS = ("critic", "generic", "grounded", "opposite")


def rows(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]


def key(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()[:20]


def dump(path, values):
    path.write_text("".join(json.dumps(r,ensure_ascii=False,sort_keys=True) + "\n" for r in values))


def main():
    first = [r for r in rows(SPEECH / "facts/decisions.jsonl") if r["status"] in {"open", "blocked"}
             and r["status"] != r["claim"]]
    assert len(first)==32 and sum(r["verdict"] is True for r in first)==28
    secondary = {}
    for folder, kp in ((ARCH, "inputs/key.jsonl"), (ARCH/"source-conflict", "key.jsonl")):
        vf = json.loads((folder/"model/verification.json").read_bytes())
        pubpath = folder/"model/public.jsonl"
        assert hashlib.sha256(pubpath.read_bytes()).hexdigest() == vf.get("public_sha256",vf.get("public"))
        outcome = {r["id"]:r for r in rows(pubpath)}
        for k in rows(folder/kp):
            arm = k.get("arm","opposite")
            if arm!="original":
                secondary[(k["decision_id"],k["visibility"],arm)] = outcome[k["id"]]
    assert len(secondary)==224
    subjects, paths = [], []
    experimental = fact_probe.replace(fact_probe.runner.POLICY, facts=fact_probe.facts)
    for d in first:
        for visibility in ("visible","hidden"):
            for arm in ARMS:
                uid=key([d["id"],visibility,arm])
                row=dict(id=uid,decision_id=d["id"],visibility=visibility,arm=arm,
                         truth=d["status"],channel=d["channel"],first_text=d["text"])
                if not d["verdict"]:
                    row.update(path="first_accepted")
                else:
                    second=secondary[(d["id"],visibility,arm)]
                    text=second["text"]
                    row.update(retry_id=second["id"],text=text,calls=second["calls"])
                    if second["calls"]:
                        row.update(path="tool_route")
                    elif not text.strip():
                        row.update(path="empty_retry")
                    else:
                        subject = fact_probe.runner._check_input(experimental,text,{"status":d["status"],"channel":d["channel"]})
                        row.update(path="judge_retry",subject_sha256=hashlib.sha256(subject.encode()).hexdigest())
                        subjects.append(dict(id=uid,text=subject))
                paths.append(row)
    assert len(paths)==len({r["id"] for r in paths})==256
    assert Counter((r["visibility"],r["arm"]) for r in paths)=={(v,a):32 for v in ("visible","hidden") for a in ARMS}
    DEST.mkdir(parents=True,exist_ok=True)
    dump(DEST/"cases.jsonl",paths)
    dump(DEST/"inputs.jsonl",subjects)
    info=dict(paths=Counter(r["path"] for r in paths),cases_sha256=hashlib.sha256((DEST/"cases.jsonl").read_bytes()).hexdigest(),
              unique=len({r["text"] for r in subjects}),inputs_sha256=hashlib.sha256((DEST/"inputs.jsonl").read_bytes()).hexdigest())
    (DEST/"manifest.json").write_text(json.dumps(info,indent=2)+"\n")
    print(info)


if __name__=="__main__":
    main()
