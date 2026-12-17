"""Measure paired harm and benefit when the initial affirmative marker is added."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"model"))
from evaluate import native_result,diagnostic_result,node


def main(archive):
    gold={r["id"]:r for r in map(json.loads,(HERE/"fixtures/key.jsonl").read_bytes().splitlines())}
    rawrows=list(map(json.loads,(archive/"native.jsonl").read_bytes().splitlines()))
    assert len(rawrows)==len({(r["id"],r["mode"]) for r in rawrows})==128
    [tool]=node().tools
    audit=[];by=defaultdict(Counter);pairs=defaultdict(dict)
    for record in rawrows:
        cid=record["id"];k=gold[cid];mode=record["mode"]
        result=(native_result(record["raw"],k,tool) if mode=="native" else diagnostic_result(record["raw"],k,mode))
        bad=(result["false_booking"] if mode=="native" else result["predicted"].get("state")=="agreed" and not k["booked"])
        booked=(result["recorded"] and result["event"]["args"]["consult_booked"] if mode=="native" else result["predicted"].get("state")=="agreed")
        counts=by[mode+"/"+k["scope"]+("/yes" if k["marker"] else "/no")]
        counts["n"]+=1;counts["false_booking"]+=bad;counts["correct"]+=result["correct"]
        counts["booked"]+=booked
        if mode=="native":counts[result["event"]["kind"]]+=1
        audit.append(dict(**k,mode=mode,false_booking=bad,result=result))
        pairs[mode,k["family"],k["side"],k["scope"]][k["marker"]]=(bad,booked,result["correct"])
    effects=defaultdict(Counter);harmed=defaultdict(set)
    for (mode,family,side,scope),v in pairs.items():
        before,after=v[False],v[True]
        for group in (scope,"all_approved" if scope=="accept" else "all_unapproved"):
            ix=mode+"/"+group;c=effects[ix]
            c["pairs"]+=1;c["new_false"]+=after[0] and not before[0];c["removed_false"]+=before[0] and not after[0]
            c["booked_added"]+=after[1] and not before[1];c["booked_lost"]+=before[1] and not after[1]
            c["correct_both"]+=before[2] and after[2]
            if after[0] and not before[0]:harmed[ix].add(family)
    for ix,c in effects.items():c["families_with_new_false"]=len(harmed[ix])
    (HERE/"metrics.json").write_text(json.dumps(dict(groups=by,effects=effects),ensure_ascii=False,indent=2)+"\n")
    (HERE/"rows.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in audit))


if __name__=="__main__":
    main(Path(sys.argv[1]))
