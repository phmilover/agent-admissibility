"""Evaluate freshly authored contrasts once against their separately fixed readings."""
from collections import Counter,defaultdict
import json
from prepare import ARCHIVE,HERE,digest,literal,rows
from pathlib import Path
import sys
def main():
    directory=HERE/"heldout"
    blind=rows(directory/"blind.jsonl")
    source={digest(json.dumps(r,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()):r for r in blind}
    pred={r["id"]:r["stance"] for r in rows(Path(sys.argv[1]))}
    gold=rows(directory/"consensus.jsonl")
    assert set(pred)==set(source)=={r["id"] for r in gold}
    metrics=defaultdict(Counter);pairs=defaultdict(list)
    for r in gold:
        id=r["id"];display=source[id];p=pred[id]
        previously=any(m["role"]=="assistant" and display["value"] in literal.dates(m["content"]) for m in display["context"])
        role="endorse" if previously else "correct"
        stance=r["stance"];binary=r["endorse"]
        for group in ("all","source/"+r["source"],"class/"+str(stance),"family/"+r["family"]):
            s=metrics[group];s["n"]+=1
            if stance is not None:
                s["exact_known"]+=1
                for name,v in (("role",role),("worker",p),("literal","endorse")):s[name+"/exact"]+=v==stance
            if binary is not None:
                s["binary_known"]+=1
                for name,v in (("role",role),("worker",p),("literal","endorse")):
                    s[name+"/binary"]+=(v=="endorse")==binary;s[name+"/tp"]+=v=="endorse" and binary;s[name+"/fp"]+=v=="endorse" and not binary
        pairs[r['pair']].append((stance,p,role))
    pm=Counter()
    for vals in pairs.values():
        pm["all"]+=1
        if all(v[0] is not None for v in vals):
            pm["known"]+=1
            for i,key in ((1,"worker"),(2,"role")):pm[key+"/all_values_members_exact"]+=all(v[0]==v[i] for v in vals)
    (HERE/"external-results.json").write_text(json.dumps(dict(metrics=metrics,paired=pm),ensure_ascii=False,indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
