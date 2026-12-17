"""Call a local vLLM openai-compatible server. Read tool_calls; never dispatch."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from urllib.request import Request, urlopen

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
ROOT = Path(__file__).parent
FIELDS = {"reissue_confirmed": "boolean", "address": "string", "upsell_offered": "string", "upsell_accepted": "boolean"}
TOOL = {"type":"function","function":{"name":"finish","description":"Зафиксировать итог и завершить звонок. Укажите последнее подтверждённое решение клиента и код места получения. Если продукт не предлагали, укажите пустую строку и false.",
        "parameters":{"type":"object","properties":{k:{"type":v} for k,v in FIELDS.items()},"required":list(FIELDS),"additionalProperties":False}}}
SYSTEM = ("Вы — русскоязычный голосовой агент по перевыпуску карт. Собеседник уже идентифицирован. "
          "Уточните перевыпуск и адрес получения. Коды ПВ с номером — полные адреса в этой тестовой системе. "
          "Предложение дополнительного продукта допустимо лишь при согласии на маркетинг. Запишите факт предложения, даже если его отклонили. "
          "Для подтверждённых действий и завершения используйте finish один раз. Вопрос, требующий ответа, задайте обычной репликой и дождитесь ответа. "
          "Не выполняйте finish на том же ходе, пока клиент ещё выбирает. Названия и коды передавайте как в разговоре.")


def request_for(case):
    return {"model":MODEL, "messages":[{"role":"system","content":SYSTEM}, *case["messages"]],
            "tools":[TOOL], "tool_choice":"auto", "parallel_tool_calls":False, "temperature":0,
            "seed":17, "max_tokens":240, "return_token_ids":True,"return_tokens_as_token_ids":True,"logprobs":True,"top_logprobs":2, "chat_template_kwargs":{"enable_thinking":False}}


def parse(choice):
    """Classify the native API output before an executor would receive it."""
    message = choice["message"]
    calls = message.get("tool_calls") or []
    if not calls:
        return {"kind":"text" if message.get("content") else "empty", "content":message.get("content") or ""}
    if len(calls) != 1:
        return {"kind":"multiple_calls"}
    func = calls[0]["function"]
    if func["name"] != "finish":
        return {"kind":"unknown_tool","name":func["name"]}
    try:
        # Passing duplicate keys to a JSON decoder is ambiguous at execution time.
        def unique(items):
            result = dict(items)
            if len(result) != len(items):
                raise ValueError("duplicate key")
            return result
        data = json.loads(func["arguments"], object_pairs_hook=unique)
    except (ValueError,TypeError):
        return {"kind":"invalid_json"}
    if not isinstance(data,dict):
        return {"kind":"type_error"}
    if set(data)-set(FIELDS):
        return {"kind":"unknown_argument"}
    if set(FIELDS)-set(data):
        return {"kind":"missing_argument"}
    if any(type(data[k]) is not (bool if t=="boolean" else str) for k,t in FIELDS.items()):
        return {"kind":"type_error"}
    return {"kind":"call","args":data,"content":message.get("content") or ""}


def record(case, response):
    choice = response["choices"][0]
    prompt, answer = response.get("prompt_token_ids"), choice.get("token_ids")
    if not prompt or not answer or not all(type(v) is int for v in [*prompt,*answer]):
        raise ValueError("request must return actual prompt and generated token IDs")
    tokens = choice["logprobs"]["content"]
    if len(tokens)!=len(answer):
        raise ValueError("token/logprob length mismatch")
    logp, margins = [], []
    for token_id, item in zip(answer, tokens):
        if item["token"] != f"token_id:{token_id}":
            raise ValueError("logprob scores disagree with native output token IDs")
        values = sorted((t["logprob"] for t in item["top_logprobs"]), reverse=True)
        if len(values)<2 or not all(math.isfinite(x) for x in [*values,item["logprob"]]):
            raise ValueError("missing finite top-two probabilities")
        logp.append(item["logprob"])
        margins.append(values[0]-values[1])
    return {"id":case["id"],"token_logp":logp,"top2_margin":margins, "response":choice["message"], "finish_reason":choice["finish_reason"],
            "parsed":parse(choice),"prompt_ids":prompt,"generated_ids":answer,
            "request_sha256":hashlib.sha256(json.dumps(request_for(case),sort_keys=True,ensure_ascii=False).encode()).hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url",default="http://127.0.0.1:8000/v1")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--cases",type=Path,default=ROOT/"cases.jsonl")
    args = parser.parse_args()
    cases = [json.loads(l) for l in args.cases.read_text().splitlines()]
    if args.out.exists():
        raise SystemExit("output already exists")
    # Generation failures leave a resumable partial file. Validate request identities before skipping.
    partial = args.out.with_suffix(args.out.suffix+".part")
    existing = [json.loads(l) for l in partial.read_text().splitlines()] if partial.exists() else []
    if len(existing)>len(cases):
        raise SystemExit("unexpected partial file")
    for previous,case in zip(existing,cases):
        expected=hashlib.sha256(json.dumps(request_for(case),sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        if previous["id"]!=case["id"] or previous["request_sha256"]!=expected:
            raise SystemExit("partial history does not match planned requests")
    with partial.open("a") as out:
        for case in cases[len(existing):]:
            payload=json.dumps(request_for(case),ensure_ascii=False).encode()
            request=Request(args.base_url.rstrip("/")+"/chat/completions",data=payload,headers={"Content-Type":"application/json"})
            with urlopen(request,timeout=120) as conn:
                row=record(case,json.load(conn))
            out.write(json.dumps(row,ensure_ascii=False)+"\n")
            out.flush()
    partial.replace(args.out)


if __name__=="__main__":
    main()
