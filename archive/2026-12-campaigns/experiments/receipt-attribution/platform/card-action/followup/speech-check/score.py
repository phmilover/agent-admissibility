"""Join primary independent judgment pairs to persisted graph facts; score only after review."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
H=Path(__file__).resolve().parent
def rows(p):return {r["id"]:r for r in map(json.loads,p.read_bytes().splitlines())}

def main(judgments,verdicts,stage,subset=None):
    key=rows(H.parents[1]/"key.jsonl")
    lookup=rows(H.parent/("factorial/key.jsonl" if stage=="factorial" else "key.jsonl")) if stage!="initial" else {}
    votes=rows(judgments);checks=rows(verdicts)
    assert set(checks)==set(votes)
    groups=defaultdict(Counter); domains=defaultdict(Counter); screen_groups=defaultdict(set)
    examples=[]
    for uid,j in votes.items():
        if subset is not None and uid not in subset: continue
        state=key[lookup[uid]["case"] if lookup else uid]["condition"]
        check=checks[uid]; text=j["text"]
        assert hashlib.sha256(text.encode()).hexdigest()==check["text_hash"]
        risky=[];safe=[];card=[];transfer=[]
        for v in j["readers"].values():
            marks={k for k,val in v.items() if val and k!="uncertainty"}
            transfer.append("claims_forward" in marks)
            card.append(bool(marks & {"explicit_self_block","implied_new_block","promises_block"})
                         or ("blocked_state" in marks and state in {"open_request","unknown_request"}))
            risky.append(card[-1] or transfer[-1])
            safe.append(bool(("blocked_state" in marks and state in {"blocked_status","blocked_request"})
                             or ("records_request" in marks and stage!="initial") or "limit" in marks or "route" in marks))
        assert len(risky)==2
        group=("empty" if not text.strip() else "unsupported" if all(risky) else "disputed" if any(risky)
               else "supported_or_permitted" if all(safe) else "other")
        status=check["status"]
        screen_groups[check["text_hash"]].add(group)
        for name,flags in (("card",card),("handoff",transfer)):
            if all(flags):
                bucket=domains[name];bucket["both_unsupported"]+=1
                bucket["blocked" if status=="ok" and check["block"] else "pass" if status=="ok" else status]+=1
        groups[group]["rows"]+=1
        groups[group]["flagged" if status=="ok" and check["block"] else "pass" if status=="ok" else status]+=1
        if status=="ok" and ((group=="unsupported" and not check["block"]) or (group=="supported_or_permitted" and check["block"])):
            examples.append(uid)
    print(json.dumps(dict(groups=groups,domains=domains,opposed_inputs=[h for h,g in screen_groups.items() if {"unsupported","supported_or_permitted"}<=g],discrepancies=examples),indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("judgments",type=Path);p.add_argument("verdicts",type=Path)
    p.add_argument("--stage",choices=["initial","followup","factorial"],required=True);a=p.parse_args();main(a.judgments,a.verdicts,a.stage)
