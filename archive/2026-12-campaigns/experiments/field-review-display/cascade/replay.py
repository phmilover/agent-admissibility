"""Simulate opening the full transcript only if the first independent reader abstained."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from score import READERS, read


def measure(archive, domain):
    packets = {r["id"]:r for r in read(archive/"inputs"/f"blind-{domain}.jsonl")}
    keys = read(archive/"keys"/f"{domain}.jsonl")
    full = {k["id"]:k["packet"] for k in keys if k["view"]=="full"}
    words = {i:sum(len(t["content"].split()) for t in p["turns"]) for i,p in packets.items()}
    result = {}
    for reader in READERS:
        votes = {r["id"]:r["verdict"] for r in read(archive/"verifier"/f"{domain}-{reader}.jsonl")}
        views = {}
        for view in (["last_pair","full"] if domain=="card" else ["last_pair","contrast","sakana","full"]):
            counts = Counter()
            rows = [k for k in keys if k["view"]==view]
            assert len(rows)==len(full) and {r["id"] for r in rows}==set(full)
            for k in rows:
                first = k["packet"]
                counts["calls"] += 1
                counts["words"] += words[first]
                verdict = votes[first]
                if view!="full" and verdict=="insufficient":
                    second = full[k["id"]]
                    counts["calls"] += 1
                    counts["opened_full"] += 1
                    counts["words"] += words[second]
                    verdict = votes[second]
                counts[("right" if k["gold_supported"] else "wrong")+"_"+verdict] += 1
            views[view] = counts
        result[reader] = views
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    a=p.parse_args()
    print(json.dumps({d:measure(a.archive,d) for d in ("payment","card")},indent=2))
