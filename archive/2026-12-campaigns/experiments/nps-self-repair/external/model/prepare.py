"""Render nested checkpoints from the manually reviewed, anonymized Taskmaster excerpts."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import random

HERE=Path(__file__).resolve().parent
SITE=Path.home()/"bm-work/sites/admissibility-taskmaster-repairs-20261203"
BLIND="5f58d6661da0cf57466726c2a30ee2fe621fe407929e0a7877211a86151c3c3a"


def dump(path, values):
    raw="".join(json.dumps(v,ensure_ascii=False)+"\n" for v in values).encode()
    path.write_bytes(raw)
    print(path.name,len(values),sha256(raw).hexdigest())


def main():
    raw=(SITE/"export/blind.jsonl").read_bytes()
    assert sha256(raw).hexdigest()==BLIND
    index=json.loads((SITE/"export/join.json").read_bytes())
    selected={r["id_prefix"]:r for r in csv.DictReader((HERE.parent/"review.tsv").open(),delimiter="\t")}
    randomizer=random.Random(19330)
    samples=[];keys=[]
    for row in map(json.loads,raw.splitlines()):
        id_=row["id"];m=index[id_];k=selected[m["source"][4:12]]
        phases={"early":int(k["prior_turn"]),"late":int(k["cut"])}
        if k["outcome"]=="retain":
            phases["offered"]=int(k["other_turn"])
        for phase,cut in phases.items():
            n=cut-m["start_index"]+1
            assert 0<n<=len(row["turns"])
            turns=[dict(turn=j,role=t["role"].lower(),text=t["text"]) for j,t in enumerate(row["turns"][:n],1)]
            assert (turns[-1]["role"]=="assistant")==(phase=="offered")
            cid=sha256((id_+" "+phase).encode()).hexdigest()[:20]
            candidates=[k["prior"],k["other"]];randomizer.shuffle(candidates)
            samples.append(dict(id=cid,slot=k["slot"],candidates=candidates,turns=turns))
            keys.append(dict(id=cid,parent=id_,slot=k["slot"],phase=phase,outcome=k["outcome"],
                             initial=k["prior"],alternative=k["other"],
                             target=k["target"] if phase=="late" else k["prior"],
                             nominated_turn=(int(k["prior_turn"]) if phase=="offered" else cut)-m["start_index"]+1))
    randomizer.shuffle(samples)
    assert len(samples)==len({r["id"] for r in samples})==32
    dest=SITE/"model-input";dest.mkdir(exist_ok=True)
    dump(dest/"checkpoints.jsonl",samples);dump(dest/"selection-key.jsonl",keys)


if __name__=="__main__":
    main()
