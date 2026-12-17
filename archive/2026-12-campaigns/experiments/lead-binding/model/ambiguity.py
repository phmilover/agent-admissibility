"""Empirical exact-match upper bound for a deterministic readout of each display."""
from collections import Counter, defaultdict
import json

from run import HERE, setup


def main():
    _, aliases, _ = setup()
    results = {}
    for split in ("dev","test"):
        gold = {k["id"]:k for k in map(json.loads,(HERE.parent/"fixtures"/f"{split}-key.jsonl").read_bytes().splitlines())}
        for mode in ("full","numbers"):
            groups = defaultdict(list)
            for a in aliases:
                if a["mode"]==mode and a["split"]==split:
                    groups[a["key"]].append(gold[a["id"]])
            def values(k):
                return k["values"]["income"], k["values"]["amount"]
            def with_sources(k):
                return (*values(k),k["sources"]["income"],k["sources"]["amount"])
            result = dict(n=sum(map(len,groups.values())),unique_displays=len(groups))
            for metric,label in (("values",values),("values_and_sources",with_sources)):
                counts = [Counter(map(label, members)) for members in groups.values()]
                result[metric] = dict(best_possible=sum(max(group.values()) for group in counts),
                                      ambiguous_groups=sum(len(group)>1 for group in counts))
            results[split+"/"+mode] = result
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
