"""Seal complete tool-free votes, then join family metadata and author values locally."""
from collections import Counter
import json
from pathlib import Path
from read import DEST,HERE,MODELS

def write(name,items):
    (HERE/name).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in items))

def main():
    votes={}
    for model in MODELS:
        files=sorted(DEST.glob(model+"-*.json"))
        assert len(files)==18
        responses={}
        for f in files:
            r=json.loads(f.read_bytes())
            assert r["model"]==model and set(r["item_types"])<={"reasoning","agent_message"}
            for a in r["votes"]:
                assert a["id"] not in responses
                responses[a["id"]]=a
        assert len(responses)==144
        votes[model]=responses
    assert votes[MODELS[0]].keys()==votes[MODELS[1]].keys()
    sealed=[dict(id=i,**{m:votes[m][i] for m in MODELS}) for i in sorted(votes[MODELS[0]])]
    write("votes.jsonl",sealed)
    keys=[json.loads(l) for split in ("dev","test") for l in (HERE.parent/f"{split}-key.jsonl").read_bytes().splitlines()]
    result=[];diff=[];metrics=Counter()
    for k in keys:
        i=k["id"]
        con=dict(id=i,split=k["split"],values={},sources={})
        for field in ("income","amount"):
            for dest,term in (("values",field),("sources",field+"_turn")):
                pair=[votes[m][i][term] for m in MODELS]
                same=pair[0] is not None and pair[0]==pair[1]
                con[dest][field]=pair[0] if same else None
                for m,val in zip(MODELS,pair):
                    metrics[f"{k['split']}/{m}/{term}"]+=int(val==k[dest][field])
                if not same or pair[0]!=k[dest][field]:
                    diff.append(dict(id=i,field=term,author=k[dest][field],readers=pair))
        result.append(con)
    write("consensus.jsonl",result)
    (HERE/"summary.json").write_text(json.dumps(dict(histories=len(result),items_per_model=144*4,
        complete_sessions=36,by_split_correct=dict(sorted(metrics.items())),differences=diff,
        comments=[dict(model=m,id=i,note=r["note"]) for m,rs in votes.items() for i,r in rs.items() if r["note"]]),ensure_ascii=False,indent=2)+"\n")

if __name__=="__main__":
    main()
