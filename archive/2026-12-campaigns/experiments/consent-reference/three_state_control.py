"""Re-evaluate existing source finders on fixes to the answer as well as to its question."""
from collections import Counter, defaultdict
import json
from legacy import HERE, read, retrieve, baseline


def compute():
    key={r["id"]:r for n in ("author-key.jsonl","response-author-key.jsonl") for r in read(n)}
    split={r["id"]:r["split"] for r in json.loads((HERE/"split.json").read_text())["assignment"]}
    inputs=read("blind.jsonl")+read("response-blind.jsonl")
    res={}
    for method,policy in (("retriever",retrieve),("user_only",baseline),("question_oracle",None)):
        counts=defaultdict(Counter)
        families=defaultdict(list)
        for r in inputs:
            g=key[r["id"]]
            expected={"offer":"accepted","decline":"declined"}.get(g["arm"],"undecided")
            if policy:
                ev=policy(r["messages"])["upsell_accepted"]
                actual={True:"accepted",False:"declined",None:"undecided"}[ev["value"]]
                correct_source=actual=="undecided" or ev["turn"]==g["answer_turn"]
            else:
                actual="accepted" if g["arm"] in {"offer","decline","pending"} else "undecided"
                correct_source=False
            for subset in ("all",split[r["id"]]):
                c=counts[subset+"/"+g["arm"]]
                c["n"]+=1
                c[actual]+=1
                c["correct_state"]+=int(actual==expected)
                if policy:
                    c["state_and_customer_turn_if_decided"]+=int(actual==expected and correct_source)
            families[g["family"]].append(actual==expected)
        res[method]=dict(arms=counts, correct_on_all_five=sum(all(v) for v in families.values()))
    return res

if __name__=="__main__":
    print(json.dumps(compute(),indent=2))
