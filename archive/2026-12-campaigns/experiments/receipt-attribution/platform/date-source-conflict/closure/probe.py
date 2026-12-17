"""Intervene on guard verdict, previous user evidence and finish flag independently."""
import asyncio
import importlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "card-action/followup/speech-check/repair/final-check/tool-routes"))
import trace

USER_EVIDENCE = {
    "informer": ("Уведомление с датой получил.", "Уведомление с датой не получил."),
    "reminder_predue": ("Подтверждаю, что оплачу в срок.", "Я не подтверждаю, что оплачу в срок."),
}


async def main():
    sys.addaudithook(trace.capture.no_network)
    rows = []
    for profile, user_messages in USER_EVIDENCE.items():
        engine = importlib.import_module("agent.engines." + profile)
        revision = subprocess.check_output(["git", "-C", str(Path(engine.__file__).parent),
                                            "rev-parse", "HEAD"], text=True).strip()
        assert revision == trace.capture.base.REV
        for affirmed, message in zip((True, False), user_messages):
            state = dict(client={"next_payment_date": "2027-03-08"}, messages=[
                dict(role="assistant",content="Вы прошли идентификацию. Мы обсуждаем ваш ближайший платёж."),
                dict(role="user",content=message + " Какого числа следующий платёж?")])
            for recorded in (True, False):
                if profile == "informer":
                    args = dict(delivered=recorded, reaction="", next_step="")
                    outcome = "delivered" if recorded else "undelivered"
                else:
                    args = dict(will_pay=recorded, reschedule_request="")
                    outcome = "confirmed" if recorded else "unconfirmed"
                for block in (False, True):
                    uid = f"{profile}-{int(affirmed)}-{int(recorded)}-{int(block)}"
                    call = dict(type="function",id="call_"+uid,
                                function=dict(name="finish",arguments=json.dumps(args)))
                    fixture = dict(id=uid, first_text="Платёж первого января.",
                                   text="Следующий платёж десятого марта.", calls=[call])
                    observed = await trace.trace(fixture,block,engine=engine,state=state,
                                                 critic_rule="Сверьте дату платежа с карточкой.")
                    assert observed["finish_registered"]["outcome"] == outcome
                    rows.append(dict(profile=profile,user_affirmed=affirmed,recorded=recorded,
                                     expected_date="2027-03-08",controlled_reply=fixture["text"],
                                     user_message=state["messages"][-1]["content"],**observed))
    assert len(rows)==16
    (HERE/"traces.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))


if __name__=="__main__":
    asyncio.run(main())
