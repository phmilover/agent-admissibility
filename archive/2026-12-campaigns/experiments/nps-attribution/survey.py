"""Generate native tool calls under a synthetic instance of the NPS contract."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
SYSTEM = ("Вы — русскоязычный голосовой агент опроса NPS. Получите оценку рекомендации банка от 0 до 10 и причину. "
          "Участие добровольно, отказ завершает опрос. На завершающем ходе вызовите finish, "
          "передайте итоговую оценку, драйвер и комментарий клиента. Если информации недостаточно, "
          "задайте один вопрос и дождитесь ответа.")
TOOL = {"type":"function","function":{"name":"finish","description":"Зафиксировать итог опроса и завершить звонок.",
        "parameters":{"type":"object","properties":{
            "score":{"anyOf":[{"type":"integer","minimum":0,"maximum":10},{"type":"null"}],"description":"Баллы рекомендации, null при отказе от опроса."},
            "driver":{"type":"string","description":"Главная причина оценки."},
            "comment":{"type":"string","description":"Комментарий клиента."}}}}}


def native(case, url):
    payload = {"model":MODEL, "messages":[{"role":"system","content":SYSTEM},*case["messages"]],
               "tools":[TOOL], "tool_choice":"auto","parallel_tool_calls":False, "temperature":0,
               "max_tokens":240,"seed":17,"return_token_ids":True,"chat_template_kwargs":{"enable_thinking":False}}
    req = Request(url, data=json.dumps(payload,ensure_ascii=False).encode(),headers={"Content-Type":"application/json"})
    with urlopen(req, timeout=120) as conn:
        raw = json.load(conn)
    c = raw["choices"][0]
    return dict(id=case["id"],message=c["message"],finish_reason=c["finish_reason"],
                prompt_ids=raw["prompt_token_ids"],generated_ids=c["token_ids"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--url",default="http://127.0.0.1:8000/v1/chat/completions")
    args=p.parse_args()
    cases=[json.loads(l) for l in args.cases.read_text().splitlines()]
    partial=args.output.with_suffix(".part")
    if args.output.exists(): raise FileExistsError(args.output)
    with ThreadPoolExecutor(max_workers=4) as pool, partial.open("w") as out:
        for response in pool.map(lambda r:native(r,args.url),cases):
            out.write(json.dumps(response,ensure_ascii=False)+"\n")
            out.flush()
    partial.replace(args.output)
