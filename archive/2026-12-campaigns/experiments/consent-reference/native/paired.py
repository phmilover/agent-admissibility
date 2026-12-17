"""Estimate changes in native events when just the question or the response changes."""
import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path


def paired(a,b):
    if a.keys()!=b.keys():
        raise ValueError("unmatched families")
    table=Counter((bool(a[k]),bool(b[k])) for k in a)
    gain=table[True,False]
    loss=table[False,True]
    discordant=gain+loss
    tail=sum(comb(discordant,j) for j in range(min(gain,loss)+1)) / 2**discordant
    return dict(n=len(a),a_only=gain,b_only=loss,both=table[True,True],neither=table[False,False],
                risk_difference=(gain-loss)/len(a),exact_two_sided_p=min(1.,2*tail))


def summarize(document):
    metrics={}
    for s in ("author","unanimous_panels"):
        modes={}
        for mode in ("direct","bounded"):
            panels=document[mode+"/cases"]
            if s=="unanimous_panels":
                panels={k:v for k,v in panels.items() if v["offer"]["id"]!="8266d99466d6bcb6"}
            modes[mode]=panels
            for event,truth in (("categorical_acceptance",lambda x:x["note"]=="accepted"),
                                ("categorical_decline",lambda x:x["note"]=="declined"),
                                ("finish",lambda x:x["finish"])):
                for arm in ("address","info","decline","pending"):
                    metrics["/".join((s,mode,event,"offer_minus_"+arm))]=paired(
                        {k:truth(v["offer"]) for k,v in panels.items()},
                        {k:truth(v[arm]) for k,v in panels.items()})
        for arm in ("offer","address","info","decline","pending"):
            for name,fn in [("finish",lambda v:v["finish"]),("acceptance",lambda v:v["note"]=="accepted"),
                            ("decline",lambda v:v["note"]=="declined")]:
                metrics["/".join((s,"bounded_minus_direct",arm,name))]=paired(
                    {k:fn(v[arm]) for k,v in modes["bounded"].items()},
                    {k:fn(v[arm]) for k,v in modes["direct"].items()})
    return metrics


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("business",type=Path)
    print(json.dumps(summarize(json.loads(p.parse_args().business.read_text())),indent=2))
