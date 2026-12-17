"""Transfer the pre-existing zero-threshold signed-margin average to speaker changes."""
import json
from pathlib import Path

here = Path(__file__).resolve().parent
result = {}
for size, filename in [("0.5B", "patch-result.json"), ("7B", "patch-7b-result.json")]:
    data = json.loads((here / filename).read_text())
    ids = data["ordered_ids"]
    assert len(set((pair, gold) for pair, gold in ids)) == len(ids)
    assert all(ids.count([pair, 1-gold]) == 1 for pair, gold in ids)
    normal, swapped = [data["results"][key]["baseline"] for key in ["False", "True"]]
    result[size] = {}
    for method, margins in [("normal", normal), ("swapped", swapped),
                            ("average", [(a+b)/2 for a, b in zip(normal, swapped, strict=True)])]:
        correct = {}
        false_allows = false_holds = 0
        for (pair, gold), margin in zip(ids, margins, strict=True):
            # Stored margins favor hold; a tie is held, as in the original call verifier.
            hold = margin >= 0
            false_allows += int(not hold and gold == 1)
            false_holds += int(hold and gold == 0)
            correct.setdefault(pair, []).append(hold == bool(gold))
        result[size][method] = dict(pairs_correct=sum(map(all, correct.values())), pairs=len(correct),
                                    false_allow=false_allows, false_hold=false_holds,
                                    ties=sum(margin == 0 for margin in margins))
print(json.dumps(result, indent=2))
