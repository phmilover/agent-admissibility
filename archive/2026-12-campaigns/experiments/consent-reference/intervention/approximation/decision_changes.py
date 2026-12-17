"""Count actual preference reversals across the complete exact patch grid."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path


def summarize(archive):
    rd=lambda p:[json.loads(l) for l in p.read_text().splitlines()]
    f=archive/"output/exact.jsonl"
    assert sha256(f.read_bytes()).hexdigest()==(archive/"output/exact.sha256").read_text().strip().split()[0]
    meta={r["id"]:r for r in rd(archive/"reference.jsonl")};rows=rd(f)
    assert len(rows)==len(meta)==64
    report={}
    for split in ("dev","test"):
        for field in ("upsell_accepted","reissue_confirmed"):
            metrics=defaultdict(Counter);changed=[]
            for row in rows:
                k=meta[row["id"]]
                if (k["split"],k["field"])!=(split,field):continue
                original=row["base"]
                for site,delta in row["effect"].items():
                    final=[x+y for x,y in zip(original,delta)]
                    flips=[x*y<0 for x,y in zip(original,final)]
                    c=metrics[site];c["comparisons"]+=1
                    for i,yes in enumerate(flips):
                        if yes:
                            c["strict_sign_changes"]+=1
                            changed.append(dict(family=k["family"],other=k["other"],recipient=("product" if i==0 else k["other"]),
                                                site=site,original=original[i],patched=final[i]))
                    if all(flips):c["bidirectional_sign_changes"]+=1
                    c["zero_before_or_after"]+=sum(x==0 or y==0 for x,y in zip(original,final))
            unique={(r["family"],r["other"],r["recipient"]) for r in changed if r["site"]!="18-1"}
            report[split+"/"+field]=dict(sites=metrics,changed=changed,new_sites_affected_comparisons=len(unique))
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path)
    print(json.dumps(summarize(p.parse_args().archive),indent=2))
