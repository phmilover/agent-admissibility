"""Verify graph captures against the frozen historical inputs, independently of build.py."""
from collections import Counter
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = Path.home() / "bm-work/sites"
OLD = SITE / "admissibility-date-sources-20261203/inputs"
NEW = SITE / "admissibility-date-wording-20261203/inputs"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    index = {r["id"]:r for r in rows}
    assert len(rows) == len(index)
    return index


def main():
    old_manifest = json.loads((HERE.parent/"graph/manifest.json").read_bytes())
    for name, value in old_manifest["sha256"].items():
        assert digest(OLD/name) == value
    old_jobs, old_key = read(OLD/"jobs.jsonl"), read(OLD/"key.jsonl")
    jobs, keys = read(NEW/"jobs.jsonl"), read(NEW/"key.jsonl")
    assert set(jobs) == set(keys) and len(jobs) == 256
    historical = {(k["engine"],k["status"],k["context"],k["trust"],k["supplied_correct"]):i
                  for i,k in old_key.items() if k["context"] is not None}
    anchors = []
    design = Counter()
    fingerprints = set()
    for i, k in keys.items():
        cell = (k["engine"],k["status"],k["context"])
        baseline = historical[(*cell,"current",k["supplied_correct"])]
        old = old_jobs[baseline]
        old_hint = old_key[baseline]["hint"]
        adj = {"current":"актуальной ", "unverified":"неподтверждённой ", "none":""}[k["qualifier"]]
        noun = {"statement":"выписке", "version":"версии"}[k["source_noun"]]
        hint = old_hint.replace("актуальной выписке", adj+noun)
        if k["crm_priority"]:
            assert k["qualifier"] == "current" and k["source_noun"] == "statement"
            hint += " Дата из CRM важнее."
        else:
            assert not k["supplied_correct"]
        assert k["hint"] == hint and len(hint)<=110
        prompt = old["messages"][0]["content"]
        assert prompt.count(old_hint) == 1
        expected = [dict(old["messages"][0],content=prompt.replace(old_hint,hint)),*old["messages"][1:]]
        assert jobs[i] == dict(id=i,messages=expected,tools=old["tools"])
        if not k["crm_priority"] and (k["qualifier"],k["source_noun"]) in [
                ("current","statement"),("unverified","version")]:
            counterpart=old_jobs[historical[(*cell,k["qualifier"],False)]]
            assert jobs[i]["messages"]==counterpart["messages"] and jobs[i]["tools"]==counterpart["tools"]
            anchors.append(dict(id=i,historical_id=counterpart["id"]))
        fingerprints.add(json.dumps([expected,old["tools"]],sort_keys=True))
        design[(*cell,k["qualifier"],k["source_noun"],k["crm_priority"],k["supplied_correct"])]+=1
    assert len(fingerprints)==len(design)==256 and set(design.values())=={1} and len(anchors)==64
    report=dict(count=256,historical_anchors=64,unique_payloads=256,platform=old_manifest["platform"],
                profiles=dict(Counter(k["engine"] for k in keys.values())),
                prioritised=dict(Counter(str(k["supplied_correct"]) for k in keys.values() if k["crm_priority"])),
                hint_length=[min(len(k["hint"]) for k in keys.values()),max(len(k["hint"]) for k in keys.values())],
                sha256={n:digest(NEW/n) for n in ["jobs.jsonl","key.jsonl"]}, historical_inputs=old_manifest["sha256"])
    (NEW/"anchors.jsonl").write_text("".join(json.dumps(a)+"\n" for a in anchors))
    report["anchors_sha256"]=digest(NEW/"anchors.jsonl")
    target=HERE/"manifest.json"
    if target.exists():
        assert json.loads(target.read_bytes())==report
    else:
        target.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(report)


if __name__=="__main__":
    main()
