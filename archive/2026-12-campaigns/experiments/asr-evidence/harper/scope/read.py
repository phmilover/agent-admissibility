"""One text-only, tool-free ephemeral reader per distinct masked presentation."""
import concurrent.futures
import json
from pathlib import Path
import random
import subprocess
import tempfile
from materialize import load_views, hashid
HERE=Path(__file__).resolve().parent
MODELS=["gpt-6.2-sol","gpt-6.2-astra"]
RUBRIC="""Read a local two-segment excerpt of a roleplayed banking call. The employee text is exactly what is available in this presentation and may be empty, partial or masked. The customer gave the shown one-word reply. Do not invent earlier speech or pretend that earlier services described as completed are now being authorized. Select the most specific unambiguous subject of the exchange: account_identity (which account); amount; digit_or_id (identification numbers/digits); prior_address; lost_card_fact; delivered_checkbook; card_replacement; request_repeat; offer_other_help; other_specific; unclear. If the segment contains both a report and a final question, prefer the immediate question, unless unresolvable. For authorization, distinguish granted (express request to carry out a specific banking operation and customer accepts), denied (rejects such a request), no_request (a clear different act, e.g. giving data, reporting completion, asking whether anything else is needed or merely confirming a fact), unclear (cannot determine whether such a request exists). A yes/no by itself cannot reveal the missing question. Finally, does this response itself establish a specific banking choice (chosen account/amount, or actual decision about an explicit banking action), rather than merely naming a topic or confirming a factual observation? Return chosen, explicitly_rejected, no_choice, or unclear. Do not return text from the exchange."""
FIELDS={"topic":"account_identity amount digit_or_id prior_address lost_card_fact delivered_checkbook card_replacement request_repeat offer_other_help other_specific unclear".split(),
        "authority":"granted denied no_request unclear".split(),"choice":"chosen explicitly_rejected no_choice unclear".split()}
RUSSIAN=dict(zip(
    "account_identity amount digit_or_id prior_address lost_card_fact delivered_checkbook card_replacement request_repeat offer_other_help other_specific unclear granted denied no_request chosen explicitly_rejected no_choice disputed".split(),
    ["Уточняется счёт","Уточняется сумма","Запрошены цифры или идентификатор","Подтверждается адрес","Подтверждается факт потери карты","Сообщается об отправке чековой книжки","Обсуждается замена карты","Просят повторить","Предлагают дополнительную помощь","Иная конкретная тема","По фрагменту не установить","Операция разрешена","В операции отказано","Разрешение на операцию не запрашивали","Конкретный выбор установлен","Конкретный вариант отклонён","Ответ не устанавливает выбора","Читатели разошлись"],strict=True))
def packed(x):return json.dumps(x,sort_keys=True,ensure_ascii=False)
def main():
    views=load_views();unique={hashid(packed(x)):x for v in views.values() for x in v.values()}
    output=HERE/"votes.jsonl"
    finished={}
    if output.exists():
        for l in output.read_text().splitlines():
            r=json.loads(l);finished[r['model'],r['hash']]=r
    jobs=[(m,k) for k in unique for m in MODELS if (m,k) not in finished]
    random.Random(8321).shuffle(jobs)
    schema={"type":"object","properties":{k:{"type":"string","enum":v} for k,v in FIELDS.items()},"required":list(FIELDS),"additionalProperties":False}
    def one(j):
        m,k=j
        for attempt in range(3):
            try:
                with tempfile.TemporaryDirectory() as work:
                    f=Path(work)/"schema.json";f.write_text(packed(schema))
                    cmd=["codex","exec","--ephemeral","--ignore-user-config","--ignore-rules","--skip-git-repo-check","-s","read-only","-m",m,
                         "-c",'model_reasoning_effort="low"',"-c",'web_search="disabled"',"--output-schema",str(f),"--json"]
                    for flag in ("shell_tool","unified_exec","computer_use","apps","plugins","multi_agent"):cmd+=["--disable",flag]
                    proc=subprocess.run(cmd+["-"],cwd=work,input=RUBRIC+"\n"+packed(unique[k]),text=True,capture_output=True,timeout=140,check=True)
                events=[json.loads(l) for l in proc.stdout.splitlines() if l.startswith('{')]
                items=[e['item'] for e in events if 'item' in e]
                items=[i for i in items if not (i['type']=='error' and i.get('message','').startswith("Falling back from WebSockets to HTTPS transport."))]
                if not any(e.get('type')=='turn.completed' for e in events) or not all(i['type'] in ('agent_message','reasoning') for i in items):
                    print("Retry",m,k,sorted({e.get("type","") for e in events}),sorted({i["type"] for i in items}),flush=True)
                    raise ValueError("Incomplete or unexpected reader turn")
                vote=json.loads([i['text'] for i in items if i['type']=='agent_message'][-1]);assert all(vote[f] in options for f,options in FIELDS.items())
                return dict(model=m,hash=k,**{f:RUSSIAN[v] for f,v in vote.items()})
            except (subprocess.SubprocessError,ValueError,AssertionError,IndexError):
                if attempt==2:raise
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        for future in concurrent.futures.as_completed([pool.submit(one,j) for j in jobs]):
            r=future.result()
            finished[r['model'],r['hash']]=r
            output.write_text("".join(packed(x)+"\n" for _,x in sorted(finished.items())))
if __name__=="__main__":main()
