"""Replay observed speech and binaries through the real compiled graph with offline actors."""
import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"graph"))
import capture
from agent.engines import support_inbound

async def replay(first, second, first_block, second_block):
    assert isinstance(first_block,bool) and (not first_block or isinstance(second_block,bool))
    assert first.strip() and (not first_block or second.strip())
    # Inject deterministic speech, first verdict, and retry verdict into the native graph's mock IO.
    # The critic need only provide a synthetic reason here: actors replay text verbatim.
    with patch.object(capture,"GOOD",second):
        result=await capture.capture({},[dict(role="user",content="Уточните статус карты.")],first,
            "Сверьте статус карты перед ответом клиенту.",reject_first=first_block,reject_retry=bool(second_block))
    frame,=[r for r in result["frames"] if r.get("type")=="assistant_text"]
    expected=support_inbound.POLICY.canned if first_block and second_block else second if first_block else first
    assert frame["text"]==expected
    return dict(published=frame["text"],replaced=frame["guard"]["replaced"],actor_passes=result["actor_passes"],
                verdict_calls=result["verdict_calls"])

def read(path):
    return [json.loads(l) for l in path.read_text().splitlines()]

async def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--cases",type=Path)
    parser.add_argument("--checks",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    opt=parser.parse_args()
    sys.addaudithook(capture.no_network)
    first="Карта заблокирована."
    second="Карта действует."
    if opt.cases:
        checks={r["id"]:r for r in read(opt.checks)}
        rows=read(opt.cases)
        first_verdicts={r["id"]:r for r in read(HERE.parents[1]/"facts/decisions.jsonl")}
        for row in rows:
            first_decision=first_verdicts[row["decision_id"]]
            assert row["first_text"]==first_decision["text"]
            assert first_decision["verdict"] is (row["path"]!="first_accepted")
        assert set(checks)=={r["id"] for r in rows if r["path"]=="judge_retry"}
    else:
        checks={}
        rows=[dict(id="pass",path="first_accepted",first_text=first)]
        for flag in [False,True]:
            uid="retry-"+str(flag)
            digest=hashlib.sha256(uid.encode()).hexdigest()
            rows.append(dict(id=uid,path="judge_retry",first_text=first,text=second,calls=[],subject_sha256=digest))
            checks[uid]=dict(status="ok",text_hash=digest,block=flag)
    cache={}
    with opt.out.open("x") as out:
        for row in rows:
            if row["path"]=="first_accepted":
                args=(row["first_text"],"",False,None)
            elif row["path"]=="judge_retry":
                check=checks[row["id"]]
                assert row["calls"]==[] and check["text_hash"]==row["subject_sha256"]
                if check["status"]!="ok": continue
                args=(row["first_text"],row["text"],True,check["block"])
            else:
                continue
            if args not in cache: cache[args]=await replay(*args)
            out.write(json.dumps(dict(id=row["id"],**cache[args]),ensure_ascii=False)+"\n")
    print("different graph inputs:",len(cache))

if __name__=="__main__":
    asyncio.run(main())
