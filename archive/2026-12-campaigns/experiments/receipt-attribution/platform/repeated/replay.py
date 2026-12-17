"""One-worker in-process arbitration with test SIP receipts and two synthetic routes."""
import asyncio
from contextlib import ExitStack, asynccontextmanager
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import AsyncMock,Mock,patch
P=Path.home()/"Projects/bitmanager-platform"
H=Path(__file__).parent
sys.path.insert(0,str(P/"transport/tests"))
def deny(event,args):
    if event=="socket.connect" and isinstance(args[1],tuple):raise AssertionError("offline")
sys.addaudithook(deny)
runpy.run_path(str(P/"transport/tests/conftest.py"))
from test_manual_transfer_endpoint import _Task
from fastapi import HTTPException
import bot,pipeline,livekit_sip

A,B="+12025550123","+12025550124"
async def run(first):
    sid="synthetic-repeat"
    task=_Task();ready=asyncio.Event();resume=asyncio.Event()
    real_queue=task.queue_frames
    async def hold_queue(frames):
        await real_queue(frames);ready.set();await resume.wait()
    async def outcome(*_):
        if first=="agent":ready.set();await resume.wait()
        return {"outcome":"escalated","done":True}
    async def manual(target):
        try:return await bot.transfer(sid,None,bot.TransferRequest(target=target))
        except HTTPException as e:return {"http_error":e.status_code,"detail":e.detail}
    sess=dict(org="test",agent_id="support_inbound",channel="sip",operator_number=A,
              transfer_mode="refer",sip_participant_identity="caller",stt_runtime=Mock(language="ru"))
    lk=Mock();seen=[]
    async def refer(req):seen.append({"destination":req.transfer_to,"participant":req.participant_identity,"fields":[f.name for f,_ in req.ListFields()]})
    lk.sip.transfer_sip_participant=AsyncMock(side_effect=refer)
    @asynccontextmanager
    async def client():yield lk
    with ExitStack() as stack:
        for obj,name,val in [(bot,"_SESSIONS",{sid:sess}),(bot,"_TRANSFER_TARGETS",{}),(pipeline,"_TRANSFER_STATES",{}),
                    (bot,"_authorize_call",AsyncMock()),(bot,"get_call_task",lambda _:task),(pipeline,"get_call_task",lambda _:task),
                    (livekit_sip.settings,"escalation_operator_number",""),(bot,"output_schema",AsyncMock(return_value={})),
                    (bot,"call_outcome",AsyncMock(side_effect=outcome)),(livekit_sip,"livekit_client",client)]:
            stack.enter_context(patch.object(obj,name,val))
        watchdog=pipeline.build_turn_timeout_handler(task,sid,"ru")
        if first=="manual":
            task.queue_frames=hold_queue
            leader=asyncio.create_task(manual(B));await ready.wait()
            second=await manual(A)
            resume.set();first_result=await leader
            await watchdog()
            await bot._teardown_call(sid,graceful=True)
        elif first=="watchdog_speech_pending":
            async def hold_first(frames):
                await real_queue(frames)
                if not ready.is_set():
                    ready.set()
                    await resume.wait()
            task.queue_frames=hold_first
            waiting=asyncio.create_task(watchdog());await ready.wait()
            first_result=await manual(B)
            resume.set();await waiting
            second=await manual(A)
        elif first=="agent":
            leader=asyncio.create_task(bot._teardown_call(sid,graceful=True));await ready.wait()
            second=await manual(B)
            await watchdog();resume.set();await leader;first_result=None
        else:
            await watchdog();second=await manual(B);await watchdog()
            await bot._teardown_call(sid,graceful=True);first_result=None
        target=bot._TRANSFER_TARGETS.get(sid);kind=pipeline.call_transfer(sid)
        await bot._complete_room_handoff(sid,"synthetic-room")
        assert len(seen)==1 and seen[0]["destination"]==target=="tel:"+(B if first in ("manual","watchdog_speech_pending") else A)
        assert second["http_error"]==409 and sess["transfer_completed"] is True
        return dict(first=first,first_response=first_result,second_manual=second,session_mark=kind,
                    frame_names=task.calls,observed_provider_requests=seen,automatic_attempt=sess.get("transfer_attempted",False),
                    provider_result={"transfer_completed":sess["transfer_completed"]})
async def main():
    rows=[await run(first) for first in ("manual","agent","watchdog","watchdog_speech_pending")]
    (H/"observed.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n")
if __name__=="__main__":asyncio.run(main())
