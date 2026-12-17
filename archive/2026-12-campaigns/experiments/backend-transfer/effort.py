"""Measure request cost proxies from real tool responses, including both bounded stages."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import numpy as np


def audit(rows):
    by_group=defaultdict(list)
    for r in rows:
        staging=r.get("stages",[])
        counts=[(s.get("response") or {}).get("usage") for s in staging]
        complete=all(isinstance(c,dict) and type(c.get("completion_tokens")) is int and type(c.get("prompt_tokens")) is int for c in counts)
        recorded=[c for c in counts if c and isinstance(c.get("prompt_tokens"),int)]
        by_group[r["mode"],r["scenario"]].append(dict(id=r["id"],ok=r["status"]=="ok",seconds=r.get("elapsed_seconds"),requests=len(staging),
            tokens=sum(c["completion_tokens"] for c in recorded) if complete and recorded else None,
            prompt=sum(c["prompt_tokens"] for c in recorded) if complete and recorded else None,
            draft_tokens=(counts[0].get("completion_tokens") if r["mode"]=="bounded" and counts and counts[0] else None)))
    out={}
    for (mode,scenario),group in sorted(by_group.items()):
        ok=[r for r in group if r["ok"]]
        seconds=[r["seconds"] for r in ok if r["seconds"] is not None]
        tokens=[r for r in ok if r["tokens"] is not None]
        draft=[r["draft_tokens"] for r in ok if r["draft_tokens"] is not None]
        out[f"{scenario}/{mode}"]=dict(n=len(group),successful=len(ok),requests=sum(r["requests"] for r in group),
                                      wallclock_observations=len(seconds),seconds_p50=float(np.median(seconds)) if seconds else None,
                                      seconds_p90=float(np.quantile(seconds,.90)) if seconds else None,
                                      successful_with_usage=len(tokens),completion_tokens=sum(r["tokens"] for r in tokens),
                                      prompt_tokens_reported=sum(r["prompt"] for r in tokens),
                                      draft_completion_tokens=sum(draft),draft_completion_p50=float(np.median(draft)) if draft else None)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("responses",type=Path)
    opt=p.parse_args()
    print(json.dumps(audit([json.loads(l) for l in opt.responses.read_text().splitlines()]),indent=2))
