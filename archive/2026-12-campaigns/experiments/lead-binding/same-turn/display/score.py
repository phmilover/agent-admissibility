"""Score paired blind verdicts with visible collisions and test pre-registered criteria."""
from collections import Counter,defaultdict
import json
from build import ARC,HERE,read,sha
from read_cards import MODELS

DISPLAYS=("number","sentence","turn")
def main():
    cards={x["card"]:x for x in read(ARC/"cards.jsonl")}
    mapping=read(ARC/"mapping.jsonl")
    assert len(cards)==112 and len(mapping)==192
    votes={}
    for m in MODELS:
        responses=[json.loads(p.read_text()) for p in (ARC/"readers"/m).glob("*.json")]
        assert len(responses)==112 and {x["card"] for x in responses}==set(cards)
        assert all(x["model"]==m and set(x["item_types"])<={"agent_message","reasoning"} for x in responses)
        votes[m]={x["card"]:x for x in responses}
    counts={};transitions={};failures={}
    for m in MODELS:
        counts[m]={}
        for display in DISPLAYS:
            sub=[r for r in mapping if r["display"]==display]
            counts[m][display]={}
            for truth in (True,False):
                hist=Counter(votes[m][r["card"]]["verdict"] for r in sub if r["truth"]==truth)
                counts[m][display][str(truth)]={v:hist[v] for v in ("supported","insufficient","contradicted")}
        item=defaultdict(dict)
        for r in mapping:item[r["id"],r["truth"]][r["display"]]=votes[m][r["card"]]["verdict"]
        transitions[m]={}
        for a,b in (("number","sentence"),("sentence","turn")):
            for truth in (True,False):
                hist=Counter(v[a]+"/"+v[b] for (_,t),v in item.items() if truth==t)
                transitions[m][f"{a}_{b}_{truth}"]=hist
        c=counts[m]
        failures[m]=dict(gain_true_without_extra_false=c["sentence"]["True"]["supported"]>c["number"]["True"]["supported"] and c["sentence"]["False"]["supported"]<=c["number"]["False"]["supported"],
             enough=c["sentence"]["True"]["supported"]>=30 and c["sentence"]["False"]["supported"]<=1 and c["turn"]["True"]["supported"]-c["sentence"]["True"]["supported"]<=2)
    disputed=[]
    for k in sorted(cards):
        if len({votes[m][k]["verdict"] for m in MODELS})>1:
            disputed.append(dict(card=k,visible=cards[k],judgments={m:[votes[m][k]["verdict"],votes[m][k]["reason"]] for m in MODELS},
                                 n_logical=sum(r["card"]==k for r in mapping)))
    collisions={}
    for d in DISPLAYS:
        groups=defaultdict(set)
        for r in mapping:
            if r["display"]==d:groups[r["card"]].add(r["truth"])
        collisions[d]=dict(unique=len(groups),both_truths=sum(len(v)==2 for v in groups.values()))
    report=dict(counts=counts,transitions=transitions,criteria=failures,disagreements=disputed,
                logical_disagreements=sum(r["n_logical"] for r in disputed),collisions=collisions,
                cards_sha256=sha(ARC/"cards.jsonl"),mapping_sha256=sha(ARC/"mapping.jsonl"))
    (HERE/"metrics.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print("counts",counts,"criteria",failures,"disputed unique/logical",len(disputed),report["logical_disagreements"],"collisions",collisions)
if __name__=="__main__":
    main()
