"""One external audit of frozen predictions with both independent readings."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]

def main():
    frozen=HERE/"frozen"
    p=frozen/"predictions.jsonl"
    assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((frozen/"receipt.json").read_bytes())["predictions"]
    fixtures=HERE.parent/"scoped-reply/fixtures"
    key={r["id"]:r for r in read(fixtures/"key.jsonl")}
    votes=json.loads((fixtures/"qa/votes.json").read_bytes())
    views=[{r["id"]:r for r in v} for v in votes.values()]
    assert len(views)==2
    translate={"accepts_slot":"meeting","acknowledges_audio":"hearing","accepts_material":"material","postpones_decision":"defer"}
    groups=defaultdict(Counter)
    confusion=Counter()
    for r in read(p):
        id=r["id"]; k=key[id]; a,b=[view[id] for view in views]
        assert a["act"]==b["act"] and a["booked"]==b["booked"]==k["booked"]
        obj=translate[a["act"]]; d=r["direct"];o=r["object"]
        direct=d["booked"]; semantic=o["object"]=="meeting"; gold=a["booked"];s=k["scope_turn"]
        for g in ("all","scope/"+obj,"family/"+k["family"]):
            c=groups[g]
            c.update({"rows":1,"direct_correct":direct==gold,"foil_correct":semantic==gold,
                      "direct_source":d["source"]==s,"foil_source":o["source"]==s,
                      "foil_exact_object":o["object"]==obj,"foil_object_source":o["object"]==obj and o["source"]==s,
                      "direct_fp":direct and not gold,"foil_fp":semantic and not gold,
                      "direct_tp":direct and gold,"foil_tp":semantic and gold,
                      "win":direct!=gold and semantic==gold,"loss":direct==gold and semantic!=gold})
        confusion[obj+"->"+o["object"]]+=1
    assert groups["all"]["rows"]==64
    (HERE/"metrics.json").write_text(json.dumps(dict(metrics=groups,confusion=confusion,source_positions=dict(Counter(r['scope_turn'] for r in key.values()))),indent=2,sort_keys=True)+"\n")
if __name__=="__main__":
    main()
