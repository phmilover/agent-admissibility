"""Feed actual local tool outputs into the real transport; fake only service and QA boundaries."""
import asyncio
from contextlib import asynccontextmanager, ExitStack
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import AsyncMock, Mock, patch
HERE=Path(__file__).resolve().parent
PLATFORM=Path.home()/"Projects/bitmanager-platform"
def deny_network(event,args):
    if event=="socket.connect" and isinstance(args[1],tuple):
        raise AssertionError("This offline replay permits no network connections")
sys.addaudithook(deny_network)
runpy.run_path(str(PLATFORM/"transport/tests/conftest.py"))
from livekit import api
from livekit.api import SipCallError,TwirpErrorCode
import bot
import pipeline
import livekit_sip

async def trial(row,kind):
    sid="synthetic-receipt"
    sess=dict(org="synthetic",agent_id=row["agent"],room_name="synthetic-room",channel="browser" if kind=="browser" else "sip",
              operator_number="" if kind=="no_target" else "+12025550123",trunk_id="synthetic-trunk",sip_participant_identity="caller",
              transfer_mode="refer" if kind.startswith("refer") else "bridge")
    events=[]
    outcomes=[]
    keypoints=[]
    def snapshot(stage):
        keypoints.append(dict(stage=stage,scheduled=sid in bot._TRANSFER_TARGETS,
                              **{k:sess[k] for k in ("transfer_attempted","transfer_completed","operator_participant_identity","transfer_failed") if k in sess}))
    async def dial(req,**kwargs):
        assert req.wait_until_answered and kwargs["timeout"]==45
        events.append("bridge RPC entered; wait_until_answered")
        snapshot("pending RPC")
        if kind=="bridge_rejected":
            outcomes.append(dict(method="create_sip_participant",exception="SipCallError",sip_code="603"))
            raise SipCallError(TwirpErrorCode.FAILED_PRECONDITION,"synthetic refused",status=409,metadata={"sip_status_code":"603"})
        if kind=="bridge_timeout":
            outcomes.append(dict(method="create_sip_participant",exception="TimeoutError"))
            raise TimeoutError("synthetic unanswered")
        return api.SIPParticipantInfo(participant_identity=req.participant_identity)
    async def refer(req):
        events.append("REFER RPC entered");snapshot("pending RPC")
        if kind=="refer_rejected":
            outcomes.append(dict(method="transfer_sip_participant",exception="SipCallError",sip_code="603"))
            raise SipCallError(TwirpErrorCode.FAILED_PRECONDITION,"synthetic refused",status=409,metadata={"sip_status_code":"603"})
        outcomes.append(dict(method="transfer_sip_participant",result="ok"))
    lk=Mock()
    lk.sip.list_sip_outbound_trunk=AsyncMock(return_value=api.ListSIPOutboundTrunkResponse(items=[
        api.SIPOutboundTrunkInfo(sip_trunk_id=sess["trunk_id"],metadata=json.dumps(dict(org="synthetic",caller_id="+12025550124")))]))
    lk.sip.create_sip_participant=AsyncMock(side_effect=dial)
    lk.sip.transfer_sip_participant=AsyncMock(side_effect=refer)
    lk.room.update_room_metadata=AsyncMock()
    @asynccontextmanager
    async def client():yield lk
    agent=AsyncMock(return_value=row["result"])
    with ExitStack() as s:
        for obj,name,value in ((bot,"_SESSIONS",{sid:sess}),(bot,"_TRANSFER_TARGETS",{}),(bot,"call_outcome",agent),
                (pipeline,"call_outcome",agent),(bot,"output_schema",AsyncMock(return_value=row["schema"])),
                (livekit_sip,"livekit_client",client),(livekit_sip.settings,"escalation_operator_number","")):
            s.enter_context(patch.object(obj,name,value))
        for name in ("with_call_summary","with_call_checks","with_call_status"):
            s.enter_context(patch.object(pipeline,name,AsyncMock(side_effect=lambda outcome,*_:outcome)))
        await bot._maybe_run_escalation(sid);snapshot("after schedule")
        await bot._complete_room_handoff(sid,sess["room_name"],lambda:kind!="caller_left")
        snapshot("after handoff")
        final=await pipeline.settled_call_outcome(sid,sess["agent_id"],[],"inbound",client_spoke=lambda:True,
                    transfer_succeeded=bool(sess.get("operator_participant_identity") or sess.get("transfer_completed")),
                    transfer_attempted=bool(sess.get("transfer_attempted")))
        return dict(agent=row["agent"],args=row["args"],condition=kind,checkpoints=keypoints,provider_events=events,provider_outcomes=outcomes,
                    settled=final,model_tool_message=row["model_tool_message"])
async def main():
    exports=json.loads((HERE/"agent.json").read_bytes());out=[]
    for row in exports:
        out.append(await trial(row,"bridge_answer"))
    target=next(r for r in exports if r["agent"]=="support_inbound" and r["args"]["escalate"] and not r["args"]["resolved"])
    for kind in ("browser","no_target","caller_left","refer_ok","refer_rejected","bridge_rejected","bridge_timeout"):
        out.append(await trial(target,kind))
    assert [len(r["provider_events"]) for r in out[:6]]==[1,1,0,0,0,0]
    by={r["condition"]:r for r in out[6:]}
    assert by["refer_ok"]["checkpoints"][-1]["transfer_completed"]
    assert out[0]["checkpoints"][-1]["operator_participant_identity"]=="operator-synthetic-receipt"
    for kind in ("no_target","caller_left","refer_rejected","bridge_rejected","bridge_timeout"):
        assert by[kind]["settled"]["transfer_failed"]
    (Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"transport.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
if __name__=="__main__":asyncio.run(main())
