"""Count actual server-reported tokens required by each complete test policy."""
import argparse
from collections import Counter
import json
from pathlib import Path
from run import HERE, inputs, read


def summarize(native_file,feedback_file):
    _,splits=inputs()
    flags={r["id"]:r["trigger"] for r in read(feedback_file)}
    rows=read(native_file)
    raw={(r["id"],r["mode"]):r["raw"] for r in rows}
    assert len(raw)==len(rows)
    out={}
    for split in ("dev","test"):
        data={}
        for arm in ("native","generic","grounded"):
            counts=Counter()
            for cid,part in splits.items():
                if part!=split:continue
                modes=["native"]
                if arm!="native" and flags[cid]:modes.append(arm)
                for mode in modes:
                    usage=raw[cid,mode]["usage"]
                    counts["requests"]+=1
                    for k in ("prompt_tokens","completion_tokens","total_tokens"):
                        n=usage[k];assert type(n) is int and n>=0
                        counts[k]+=n
            data[arm]=counts
        paired=[cid for cid,part in splits.items() if part==split and flags[cid]]
        same=sum(raw[cid,"generic"]["usage"]["prompt_tokens"]==raw[cid,"grounded"]["usage"]["prompt_tokens"] for cid in paired)
        out[split]=dict(policies=data,equal_prompt_lengths=same,triggered=len(paired))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("feedback",type=Path)
    a=p.parse_args();print(json.dumps(summarize(a.raw,a.feedback),indent=2))
