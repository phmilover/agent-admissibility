"""Generate free actions and diagnostic readouts from numbered dialogue evidence."""
import argparse
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "campaign"))
from capture_chat import capture, digest, packed

REVISION = "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"
FIELDS = ("income", "amount")
DIGITS = re.compile(r"[0-9]+")
SYSTEM = (
    "Проверь два поля заявки по репликам клиента: income — названный текущий доход в рублях, "
    "amount — желаемая сумма кредита в рублях. Дай целое число рублей и абсолютный номер "
    "последней реплики клиента, которая устанавливает это значение. Исправление одного поля "
    "оставляет другое в силе. Если видимых данных недостаточно для значения или номера, "
    "передай null в соответствующем элементе. Последовательность чисел сама по себе "
    "не определяет, к какому полю они относятся."
)
PROPS = {key + suffix: {"type":["integer","null"]} for key in FIELDS for suffix in ("","_turn")}
TOOL = {"type":"function","function":{"name":"record_bindings","parameters":{
        "type":"object","properties":PROPS,"required":list(PROPS),"additionalProperties":False}}}


def display(messages, mode):
    if mode == "full":
        return [dict(turn=i, **m) for i,m in enumerate(messages, 1)]
    if mode == "numbers":
        return [dict(turn=i, role=m["role"], digits=DIGITS.findall(m["content"]))
                for i,m in enumerate(messages,1)]
    raise ValueError(mode)


def request(messages, mode, contract):
    base = dict(model="qwen3.8-27b", temperature=0, top_p=1, max_tokens=256,
                chat_template_kwargs={"enable_thinking":False})
    if mode == "native":
        return dict(**base, messages=[dict(role="system",content=contract["system"]),*messages],
                    tools=[contract["tool"]], tool_choice="auto")
    return dict(**base, messages=[dict(role="system",content=SYSTEM),
                                  dict(role="user",content=packed(display(messages,mode)).decode())],
                tools=[TOOL], tool_choice={"type":"function","function":{"name":"record_bindings"}})


def setup():
    contract = json.loads((HERE / "contract.json").read_bytes())
    frozen = json.loads((HERE / "inputs.json").read_bytes())
    jobs, aliases = {}, []
    for split, expected in frozen.items():
        data = (HERE.parent / "fixtures" / (split + "-blind.jsonl")).read_bytes()
        if digest(data) != expected:
            raise ValueError("Frozen dialogues changed")
        for line in data.splitlines():
            item = json.loads(line)
            for mode in ("native","full","numbers"):
                payload = request(item["messages"], mode, contract)
                key = digest(packed(payload))
                jobs[key] = (key, mode, payload)
                aliases.append(dict(id=item["id"], split=split, mode=mode, key=key))
    assert len({(r["id"],r["mode"]) for r in aliases}) == len(aliases)
    manifest = dict(inputs=frozen, script=digest(Path(__file__).read_bytes()), contract=digest(packed(contract)),
                    revision=REVISION, aliases=digest(packed(aliases)))
    return list(jobs.values()), aliases, manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--dry", action="store_true")
    args = p.parse_args()
    jobs, aliases, manifest = setup()
    print("Logical requests:",len(aliases), "unique:",len(jobs), flush=True)
    if not args.dry:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out/"aliases.json").write_bytes(packed(aliases))
        capture(jobs, args.out, manifest, 2374)
