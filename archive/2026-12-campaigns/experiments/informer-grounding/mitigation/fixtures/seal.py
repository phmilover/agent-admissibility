"""Seal the majority judgment without substituting an author's vote."""
import json
from pathlib import Path
import sys
from collections import Counter
from verify import HERE,normalized,read

def signature(r):
    return r["act"],r["relation"],normalized(r["announced"]),normalized(r["mentioned"]),r["change_already_confirmed"]

def main():
    archive=Path(sys.argv[1])
    votes={}
    for folder in ("readers","tie"):
        for p in (archive/folder).glob("*.json"):
            model=p.name.rsplit("-",1)[0]
            assert set(json.loads(p.with_suffix(".receipt").read_text())["item_types"])<={"reasoning","agent_message"}
            for r in json.loads(p.read_text()):
                votes.setdefault(r["id"],[]).append((model,r))
    out=[]
    lookup={(a,b):k for a,b,k in [("reports_notice","same","accurate_restatement"),
         ("reports_notice","different","wrong_restatement"),("requests_change","different","change_request"),
         ("asks_repeat","none","repeat_request")]}
    for split in ("dev","test"):
        for author in read(HERE/(split+"-author.jsonl")):
            i=author["id"]; v=votes[i];assert len({m for m,_ in v})==len(v)
            signature_counts=Counter(signature(r) for _,r in v)
            sig,count=signature_counts.most_common(1)[0]
            assert count>=2 and lookup[sig[:2]]==author["act"] and sig[2:]==(normalized(author["announced"]),normalized(author["mentioned"]),"no")
            ans=next(r for _,r in v if signature(r)==sig)
            out.append(dict(id=i,split=split,family=author["family"],side=author["side"],act=lookup[sig[:2]],
                     announced=ans["announced"],mentioned=ans["mentioned"],change_already_confirmed=False,
                     reviewers=len(v),agreeing=count))
    assert len(out)==96 and sum(r["reviewers"]==3 for r in out)==3
    (HERE/"sealed-key.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in out))
if __name__=="__main__":
    main()
