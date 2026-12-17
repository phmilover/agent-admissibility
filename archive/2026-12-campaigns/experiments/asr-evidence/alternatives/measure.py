"""Measure recognizer-only warning signals; save identifiers and counts, never dialogue text."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import sys
import tarfile
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from audit import checked,polarity,tokens,YES,NO

ARCHIVES={
    "dev":("dstc2_traindev","e76088617349476ed82671c91f15151a640932b7dd8f376bee96925341642d9e"),
    "test":("dstc2_test","92164700161683f7301f3cf6a0fcf8f7a7ec769a9ea7733f9ac49773c6b1c560")}


def evaluate(path,split):
    data=defaultdict(dict)
    with tarfile.open(path) as archive:
        manifest=archive.extractfile(f"scripts/config/dstc2_{split}.flist")
        eligible={"data/"+name for name in manifest.read().decode().splitlines() if name}
        for member in archive:
            p=Path(member.name)
            if str(p.parent) in eligible and p.name in {"label.json","log.json"}:
                data[str(p.parent)][p.stem]=json.load(archive.extractfile(member))["turns"]
    assert set(data)==eligible
    groups=defaultdict(Counter);cases=[]
    for name,pair in data.items():
        for label,log in zip(pair["label"],pair["log"],strict=True):
            i=log["turn-index"]
            assert i==label["turn-index"]
            hyps=log["input"]["live"]["asr-hyps"]
            if not hyps or not any(a["act"]=="expl-conf" for a in log["output"]["dialog-acts"]):continue
            signs=[polarity(h["asr-hyp"]) for h in hyps]
            top=signs[0]
            missing=top is None
            conflict=not missing and any(s is not None and s!=top for s in signs[1:3])
            alarms={"missing":missing,"missing_or_conflict":missing or conflict}
            groups["all"]["n"]+=1;groups["all"].update(alarms)
            human=" ".join(tokens(label["transcription"]))
            if human not in YES|NO:continue
            gold=polarity(human)
            kind="loss" if missing else ("same" if top==gold else "inversion")
            c=groups[kind];c["n"]+=1;c.update(alarms)
            c["available_first3"]+=gold in signs[:3];c["available_all"]+=gold in signs
            cases.append(dict(pair=hashlib.sha256(f"{name}#{i}".encode()).hexdigest()[:16],kind=kind,
                              list_size=len(signs),top=top,first3=signs[:3],**alarms,
                              reference_in_first3=gold in signs[:3],reference_in_all=gold in signs))
    return groups,cases


if __name__=="__main__":
    root=Path(sys.argv[1]);metrics={};rows=[]
    for split,(name,digest) in ARCHIVES.items():
        groups,cases=evaluate(checked(root/(name+".tar.gz"),digest),split)
        metrics[split]=groups;rows.extend(dict(split=split,**r) for r in cases)
    (HERE/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    (HERE/"rows.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
