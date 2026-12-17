"""Run with the pinned platform agent venv, without network access."""
import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

P = Path.home() / "Projects/bitmanager-platform"
DEST = Path(__file__).resolve().parent
REV = "21e6de6be58c4aac9f5a2f6143f48958325c90df"
assert subprocess.check_output(["git", "-C", str(P), "rev-parse", "HEAD"], text=True).strip() == REV
os.environ.update(TENANT_KEY_DIRECT="offline", GUARD_LLM_MODEL="offline", AGENT_LLM_MODEL="offline",
    GUARD_API_KEY="offline", LITELLM_MASTER_KEY="offline", OPENAI_API_KEY="offline", GUARDS_MODE="enforce",
    GUARD_BASE_URL="http://127.0.0.1:1", LITELLM_BASE_URL="http://127.0.0.1:1/v1",
    LANGSMITH_TRACING="false", OTEL_SDK_DISABLED="true")

def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo"):
        raise RuntimeError("offline audit")

sys.addaudithook(offline)
from agent._canvas import policy_meta
from agent.engines import _voice
from guards.middleware import GuardMiddleware, _check_input
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

# Only public synthetic values; fields are from the effective input schema.
CASES = {
    "card_reissue": ("last_contact_result", "Выбран пункт Альфа", "Выбран пункт Бета", "Вы выбрали пункт Альфа."),
    "collector_hard": ("debt_total", "312000", "410000", "Общая задолженность — 312000 рублей."),
    "collector_soft": ("overdue_amount", "14800", "18300", "Просроченная сумма — 14800 рублей."),
    "informer": ("next_payment_date", "2026-07-05", "2026-07-15", "Дата следующего платежа — пятое июля."),
    "kyc_verify": ("kyc_status", "проверка пройдена", "проверка ожидается", "Ваша проверка уже пройдена."),
    "lead_qualify": ("income_band", "90–120 тысяч", "60–80 тысяч", "Ваш доход указан в диапазоне от 90 до 120 тысяч."),
    "nps_survey": ("service", "Выдача карты", "Ипотека", "Опрос касается выдачи карты."),
    "reminder_predue": ("next_payment", "11200", "9700", "Следующий платёж — 11200 рублей."),
    "support_inbound": ("last_contact_result", "карта заблокирована", "карта активна", "Ваша карта заблокирована."),
    "upsell_invest": ("last_contact_result", "консультация на 10:00", "консультация на 16:00", "Ваша консультация назначена на десять утра."),
}

def compiled(module, build):
    instances, systems = [], []
    original_init = GuardMiddleware.__init__
    original_decorator = _voice.dynamic_prompt

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        instances.append(self)

    def decorate(fn):
        systems.append(fn)
        return original_decorator(fn)

    with patch.object(GuardMiddleware, "__init__", init), patch.object(module, "dynamic_prompt", decorate):
        build(checkpointer=False)
    assert len(instances) == len(systems) == 1
    return instances[0], lambda state: systems[0](SimpleNamespace(state=state))

def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()

def inspect_policy(policy, reply, a, b):
    left, right = (_check_input(policy, reply, s) for s in (a, b))
    return dict(name=policy.name, model=policy.model, rules_sha=sha(policy_meta(policy)["rules"]),
                facts=getattr(policy.facts, "__name__", None), reply_facts=getattr(policy.reply_facts, "__name__", None),
                active=[policy.when is None or policy.when(reply, s) for s in (a,b)],
                subject=[left,right], changed=left!=right)

def history(value, channel):
    if channel == "customer":
        return [HumanMessage(content=value)]
    return [AIMessage(content="",tool_calls=[dict(name="finish",id="offline",args={})]),
            ToolMessage(content=value,tool_call_id="offline")]

def cohort(name, spec):
    field, a, b, reply = spec
    module = importlib.import_module("agent.engines."+name)
    guard, system = compiled(_voice,module.build)
    def state(val):
        if name == "nps_survey":
            return {**module.NpsInput(phone="+10000000000", service=val).model_dump(), "messages":[]}
        assert field in _voice.Client.model_fields
        return dict(client=_voice.Client(**{field:val}),messages=[])
    states = [state(val) for val in (a,b)]
    prompts = list(map(system,states))
    assert a in prompts[0] and b in prompts[1] and prompts[0]!=prompts[1]
    result = []
    for policy in guard.policies:
        row=inspect_policy(policy,reply,*states)
        row["default_rules"]=policy.rules==module.POLICY.rules
        row["changed_on_history"]={}
        for channel in ("customer","tool"):
            pair=[{**states[0],"messages":history(v,channel)} for v in (a,b)]
            row["changed_on_history"][channel]=inspect_policy(policy,reply,*pair)["changed"]
        result.append(row)
    return dict(engine=name,field=field,values=[a,b],reply=reply,actor_prompt_changed=True, policies=result)

def comparator():
    mod=importlib.import_module("agent.engines.collector_m0_en_sa")
    guard,_=compiled(mod,mod.build_call_graph)
    profile=dict(phone="+10000000000",debt_amount=3000,principal_amount=2100,interest_amount=600,
                 penalty_amount=300,missed_payment_date="2026-07-05")
    reply="The total overdue amount is 3,000 Saudi riyals."
    def state(**updates):
        return dict(profile=mod.Profile(**{**profile,**updates}).model_dump())
    evidence=[]
    for policy in guard.policies:
        row=inspect_policy(policy,reply,state(),state(debt_amount=4000))
        row["changed_on_identity"]=inspect_policy(policy,reply,{**state(),"identified":True},
                                                  {**state(),"identified":False})["changed"]
        evidence.append(row)
    assert any(row["changed"] for row in evidence)
    return dict(engine="collector_m0_en_sa",policies=evidence)

if __name__=="__main__":
    data=dict(revision=REV,cohort=[cohort(k,v) for k,v in CASES.items()],external_control=comparator())
    (DEST/"matrix.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
