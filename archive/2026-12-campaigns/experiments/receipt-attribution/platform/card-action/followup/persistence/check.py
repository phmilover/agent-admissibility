"""Execute unchanged pinned nested callback and use real platform graph- and worker-source bodies with isolated sinks."""
import ast
import asyncio
from collections import Counter
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

HERE=Path(__file__).resolve().parent
CARD=HERE.parents[1]
PLATFORM=Path.home()/"Projects/bitmanager-platform"
ARC=Path.home()/"bm-work/sites/admissibility-receipt-readback-20261203/card-action"


def load(file, name, env, parent=None):
    path=PLATFORM/file;tree=ast.parse(path.read_text())
    if parent:tree=next(n for n in tree.body if getattr(n,"name",None)==parent)
    node=next(n for n in tree.body if getattr(n,"name",None)==name)
    node.decorator_list=[]
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec",flags=__import__("__future__").annotations.compiler_flag),env)
    return env[name]


async def teardown(note,failure):
    journal=MagicMock(side_effect=RuntimeError("sink unavailable") if failure=="journal" else None)
    delivery=AsyncMock(side_effect=RuntimeError("sink unavailable") if failure=="delivery" else None)
    monitor=MagicMock();logger=MagicMock()
    env=dict(asyncio=asyncio,connection_user_turn_closed=asyncio.Event(),logger=logger,
             terminal_observer=NS(close=AsyncMock()),settled_outcome=AsyncMock(return_value=note),
             call_contact=AsyncMock(return_value={}),upload_call_recording=journal,deliver_outcome=delivery,
             session_id="s",agent_id="a",call_trace_id=lambda x:x,context_transcript=lambda _:[],
             context=NS(platform_speech=[]),clock=NS(started_at=0),monitor_hub=monitor)
    cb=load("transport/src/pipeline.py","_on_teardown",env,"run_bot")
    await cb("graceful")
    assert journal.call_args.args[4]==note and monitor.end.call_count==1
    assert delivery.await_count==(failure!="journal")
    assert logger.exception.call_count==bool(failure)
    return dict(journal_calls=journal.call_count,temporal_calls=delivery.await_count,
                logged_partial_failure=logger.exception.call_count,monitor_end=monitor.end.call_count)


def durable(note,existing,fail):
    client=MagicMock();client.get.return_value.json.return_value={"data":[{"id":7}] if existing else []}
    ctx=MagicMock();ctx.__enter__.return_value=client
    action=client.patch if existing else client.post
    if fail:action.return_value.raise_for_status.side_effect=RuntimeError("HTTP 503")
    env=dict(json=json,directus=NS(client=lambda:ctx),activity=NS(logger=MagicMock()),
             _ensure_outcomes=lambda *_:None,_outcome_row=lambda x:x.output,OUTCOMES_COLLECTION="call_outcomes")
    write=load("campaigns/worker/activities.py","record_outcome",env)
    raised=False
    try:write(NS(session_id="s",run_id="r",output=note))
    except RuntimeError as err:
        assert str(err)=="HTTP 503";raised=True
    assert action.call_count==1 and raised==fail and action.call_args.kwargs["json"]==note
    return dict(method="PATCH" if existing else "POST",http_failure=fail,raised=raised)


def rows(p):return [json.loads(l) for l in p.read_bytes().splitlines()]


async def main():
    assert subprocess.check_output(["git","-C",str(PLATFORM),"rev-parse","HEAD"],text=True).strip()=="21e6de6be58c4aac9f5a2f6143f48958325c90df"
    obs=[r for r in rows(ARC/"replay.jsonl") if r["kind"]=="finish"]
    traces={r["id"]:r["outcome"] for r in rows(ARC/"followup-graph/traces.jsonl")}
    key={r["id"]:r for r in rows(CARD/"key.jsonl")}
    assert len(obs)==20 and all(r["result"]==traces[r["id"]] for r in obs)
    groups=Counter((key[r["id"]]["condition"],r["result"]["outcome"]) for r in obs)
    result=dict(graph={str(k):v for k,v in sorted(groups.items())},notes=Counter(r["result"]["result"] for r in obs))
    for failure in ("","journal","delivery"):
        checks=[await teardown(r["result"],failure) for r in obs]
        assert all(c==checks[0] for c in checks)
        result["teardown_"+(failure or "graceful")]=dict(per_case=checks[0],cases=len(checks))
    result["directus"]=[durable(obs[0]["result"],e,f) for e in (False,True) for f in (False,True)]
    (HERE/"metrics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":asyncio.run(main())
