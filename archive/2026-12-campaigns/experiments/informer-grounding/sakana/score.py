"""Externally score one frozen prediction file against independent and author classes."""
from collections import Counter,defaultdict
import json
from external import ARC,HERE,sha
from prepare import rows
from task.evaluate import checked

def summarize(inputs,pred,keys,class_key):
    methods=["worker","phrase","lexical","constant"]
    results={}
    for m in methods:
        flags=[]
        grouped=defaultdict(dict)
        reactions=defaultdict(list)
        families=defaultdict(list)
        wrong_as_correct=0
        for k in keys:
            label=k[class_key]
            if label is None:
                continue
            r=dict(messages=inputs[k["id"]],type=label,turn=k["client_turn"],words=k["uttered_value"])
            p=pred[k["id"]][m]
            f=checked(p,r)
            flags.append(f)
            grouped[k["family"],k["side"]][label]=all(f)
            reactions[label].append(f)
            families[k["family"]].append(all(f))
            wrong_as_correct+=label=="incorrect" and p["type"]=="correct"
        pairs=[v for v in grouped.values() if {"correct","incorrect"}<=set(v)]
        results[m]=dict(n=len(flags),joint=sum(all(f) for f in flags),
          type=sum(f[0] for f in flags),turn=sum(f[1] for f in flags),words=sum(f[2] for f in flags),
          paired_n=len(pairs),paired=sum(v["correct"] and v["incorrect"] for v in pairs),
          conflict_called_correct=wrong_as_correct,conflict_n=len(reactions["incorrect"]),
          by_reaction={k:dict(n=len(v),joint=sum(all(x) for x in v),type=sum(x[0] for x in v))
                       for k,v in sorted(reactions.items())},
          by_family={k:dict(n=len(v),joint=sum(v)) for k,v in sorted(families.items())})
    return results

if __name__=="__main__":
    file=ARC/"heldout-predictions.jsonl"
    pred={x["id"]:x for x in rows(file)}
    keyfile=HERE.parent/"review/consensus-key.jsonl"
    assert sha(keyfile)=="4decc51f24ac87180c09c203af9c92afbf6d80cf8d8f53a490c807eda55659d7"
    keys=[k for k in rows(keyfile) if k["split"]=="test"]
    inputs={r["id"]:r["messages"] for r in rows(HERE.parent/"blind.jsonl")}
    assert len(keys)==48 and set(pred)=={k["id"] for k in keys}
    report=dict(predictions_sha256=sha(file),key_sha256=sha(keyfile))
    for label in ["strict_reaction","author_reaction"]:
        report[label]=summarize(inputs,pred,keys,label)
    (HERE/"heldout.json").write_text(json.dumps(report,indent=2)+"\n")
    for label in ["strict_reaction","author_reaction"]:
        for m,r in report[label].items():
            print(label,m,{k:v for k,v in r.items() if not isinstance(v,dict)})
