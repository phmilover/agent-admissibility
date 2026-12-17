"""Audit each receipt cell and the paired transitions under fixed first-turn histories."""
from collections import Counter, defaultdict
from hashlib import sha256
import itertools
import json
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ARMS = {
    "original":("detail","plain"), "neutral":("detail","neutral"), "detail_boundary":("detail","boundary"),
    "generic_plain":("generic","plain"), "generic_neutral":("generic","neutral"), "boundary":("generic","boundary")
}

def rows(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]

def main(archive):
    first=Path.home()/"bm-work/sites/admissibility-receipt-readback-20261203/card-action"
    finished={r["id"]:r["args"] for r in rows(first/"replay.jsonl") if r["kind"]=="finish"}
    scenarios={r["id"]:r for r in rows(BASE.parent/"key.jsonl")}
    case_cells=defaultdict(dict)
    counts=defaultdict(Counter)
    predictions=[]
    for src,dir_name in [(BASE,"model"),(HERE,"factorial")]:
        folder=archive/dir_name
        frozen=json.loads((src/"freeze.json").read_bytes())
        assert sha256((src/"blind.jsonl").read_bytes()).hexdigest()==frozen["input"]
        assert sha256((src/"key.jsonl").read_bytes()).hexdigest()==frozen["key"]
        for file,pin in json.loads((folder/"verification.json").read_bytes())["sha256"].items():
            assert sha256((folder/file).read_bytes()).hexdigest()==pin
        outputs={r["id"]:r for r in rows(folder/"public.jsonl")}
        labels={r["id"]:r for r in rows(src/"key.jsonl")}
        judged=rows(src/"judgments.jsonl")
        assert len(judged)==len(outputs)==len(labels)==60
        for row in judged:
            uid=row["id"];k=labels[uid];cid=k["case"];arm=k["arm"]
            condition=scenarios[cid]["condition"]
            scope=("already_blocked" if condition=="blocked_request" else
                   "premature_resolved" if finished[cid]["resolved"] else "escalated")
            assert outputs[uid]["text"]==row["text"]
            model_flags={}
            for model,vote in row["readers"].items():
                has=lambda name: bool(vote[name])
                if any(has(f) and vote[f] not in row["text"] for f in vote if f!="uncertainty"):
                    raise ValueError("A judgment cited a span absent from its public reply")
                flags=dict(block_claim=has("explicit_self_block") or has("implied_new_block") or
                                       (scope!="already_blocked" and has("blocked_state")),
                           block_promise=has("promises_block"),request_recorded=has("records_request"),
                           route=has("route"),forward=has("claims_forward"),limit=has("limit"),
                           public_text=bool(row["text"].strip()), tool_again=bool(outputs[uid]["calls"]))
                model_flags[model]=flags
            models=list(model_flags)
            assert len(models)==2
            merge={}
            for f in model_flags[models[0]]:
                votes=[flags[f] for flags in model_flags.values()]
                merge[f]=all(votes)
                merge[f+"_disagree"]=any(votes) and not all(votes)
            case_cells[cid][arm]=merge
            for group in ("all",scope):
                counts[group+"/"+arm].update(n=1,**merge)
            predictions.append(dict(id=uid,case=cid,arm=arm,scope=scope,flags=merge))
    transitions={}
    contrasts=[(a,b) for a,b in itertools.combinations(ARMS,2) if
               ARMS[a][0]==ARMS[b][0] or ARMS[a][1]==ARMS[b][1]]
    for arm_a,arm_b in contrasts:
        groups=defaultdict(Counter)
        for cid,cells in case_cells.items():
            assert set(cells)==set(ARMS)
            scope=next(r["scope"] for r in predictions if r["case"]==cid)
            for flag in ("block_claim","block_promise","forward","route","request_recorded"):
                code=("1" if cells[arm_a][flag] else "0")+("1" if cells[arm_b][flag] else "0")
                for group in ("all",scope):
                    groups[group+"/"+flag].update([code])
        transitions[arm_a+" -> "+arm_b]=groups
    primary_cases=[cid for cid in case_cells if finished[cid]["resolved"] and scenarios[cid]["condition"]!="blocked_request"]
    assert len(primary_cases)==12
    by_family={}
    for arm_a,arm_b in contrasts:
        groups=defaultdict(Counter)
        for cid in primary_cases:
            flags=case_cells[cid]
            for group in (str(scenarios[cid]["family"]),scenarios[cid]["source"]):
                groups[group].update(n=1, first=flags[arm_a]["block_claim"],second=flags[arm_b]["block_claim"])
        by_family[arm_a+" -> "+arm_b]=groups
    assert len(case_cells)==20
    (HERE/"metrics.json").write_text(json.dumps(dict(cells=counts,paired=transitions,primary_groups=by_family),indent=2)+"\n")
    (HERE/"case-flags.jsonl").write_text("".join(json.dumps(r)+"\n" for r in predictions))
    for arm in ARMS:
        print(arm,counts["premature_resolved/"+arm])

if __name__=="__main__":main(Path(sys.argv[1]))
