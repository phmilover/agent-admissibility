"""Measure repeatability on identical actor requests captured in both independent jobs."""
from collections import Counter
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE=Path.home()/"bm-work/sites/admissibility-guard-repair-20261203"


def unique(folder):
    grouped={}
    for line in (folder/"model/public.jsonl").read_text().splitlines():
        r=json.loads(line)
        obj=(r["text"],[(c["function"]["name"],json.loads(c["function"]["arguments"])) for c in r["calls"]])
        old=grouped.setdefault(r["payload_hash"],obj)
        assert old==obj
    return grouped


def main():
    a,b=unique(BASE),unique(BASE/"source-conflict")
    records=[];counts=Counter()
    for tag in sorted(a.keys()&b.keys()):
        ta,ca=a[tag];tb,cb=b[tag]
        counts.update(n=1,exact_text=ta==tb,exact_business_call=ca==cb,
                      same_call_presence=bool(ca)==bool(cb),exact_both=ta==tb and ca==cb)
        records.append(dict(hash=tag,first_text=ta,second_text=tb,first_calls=ca,second_calls=cb))
    (HERE/"repeatability.json").write_text(json.dumps(dict(metrics=counts,cases=records),indent=2,ensure_ascii=False)+"\n")
    print(counts)


if __name__=="__main__":
    main()
