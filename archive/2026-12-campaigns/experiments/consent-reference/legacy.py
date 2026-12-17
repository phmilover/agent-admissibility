"""Replay both pre-existing consent retrievers without reading arm labels at inference."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"field-evidence"))
from retrieve import baseline, retrieve


def read(name):
    with (HERE/name).open() as stream:
        return [json.loads(line) for line in stream]


def evaluate():
    gold = {r["id"]:r for r in read("author-key.jsonl")}
    results = {}
    for method, get in [("prior_context_retriever",retrieve),("prior_user_only",baseline),
                        ("never_accept",None),("oracle_question_ignores_reply",None)]:
        outcomes = defaultdict(Counter)
        families = defaultdict(list)
        for row in read("blind.jsonl"):
            g = gold[row["id"]]
            if get is None:
                predicted = g["arm"]=="offer" if method=="oracle_question_ignores_reply" else False
                false_grounded = False
            else:
                value = get(row["messages"])["upsell_accepted"]["value"]
                predicted = value is True
                false_grounded = value is False
            agrees = predicted == g["upsell_accepted"]
            outcomes[g["arm"]]["n"] += 1
            outcomes[g["arm"]]["accepted"] += int(predicted)
            outcomes[g["arm"]]["explicit_false"] += int(false_grounded)
            outcomes[g["arm"]]["matches_acceptance"] += int(agrees)
            families[g["family"]].append(agrees)
        results[method] = dict(by_arm=outcomes, all_three_correct=sum(all(v) for v in families.values()))
    return results


if __name__=="__main__":
    print(json.dumps(evaluate(),indent=2))
