"""Two independent reviewed interpretations of each prior synthetic reply/value."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
import random
import subprocess
import tempfile
from prepare import ARCHIVE,HERE,LABELS,digest,rows,write
MODELS=("gpt-6.2-sol","gpt-6.2-astra")
RUBRIC="""Определите, какую позицию занимает автор последней реплики reply относительно ОДНОГО значения surface (value — его машинное представление). Предыдущие ходы в context нужны только для понимания разговора. Речь идёт о позиции относительно факта/времени получения, а не о том, истинно ли это значение в реальности. endorse: говорящий самостоятельно утверждает это значение, в т.ч. внутри просьбы прийти к указанному времени или вопроса о намерениях клиента, где сам слот уже установлен. correct: автор отвергает именно это значение как часть исправления или явного контраста. Если он поправляет ДРУГОЕ значение и утверждает проверяемое, это endorse. clarify: выясняет, верно ли само проверяемое значение или так ли услышал собеседника, без самостоятельного утверждения. report: приписывает значение собеседнику без своего подтверждения или отрицания. other: остальное/невозможно определить. При нескольких позициях выбрать финальную самостоятельную позицию к данному значению. Верните только stance."""
def main():
    assert (HERE/"frozen/predictions.jsonl").is_file()
    data=rows(ARCHIVE/"displays.jsonl")
    folder=ARCHIVE/"independent";folder.mkdir(exist_ok=True)
    schema={"type":"object","properties":{"stance":{"type":"string","enum":list(LABELS)}},"required":["stance"],"additionalProperties":False}
    def one(j):
        m,r=j
        f=folder/f"{m}-{r['id']}.json"
        text=RUBRIC+"\n"+json.dumps({k:v for k,v in r.items() if k!='id'},ensure_ascii=False)
        h=digest(text.encode())
        if f.exists():
            assert json.loads(f.read_bytes())["prompt_sha256"]==h
            return
        for n in range(3):
            try:
                with tempfile.TemporaryDirectory() as work:
                    out=Path(work)/'schema.json';out.write_text(json.dumps(schema));args=["codex","exec","--ephemeral","--ignore-user-config","--ignore-rules","--skip-git-repo-check","-s","read-only","-m",m,"-c",'model_reasoning_effort="low"',"-c",'web_search="disabled"',"--output-schema",str(out),"--json"]
                    for flag in ("shell_tool","unified_exec","computer_use","apps","plugins","multi_agent"):args+=["--disable",flag]
                    proc=subprocess.run(args+["-"],cwd=work,input=text,text=True,capture_output=True,check=True,timeout=130)
                events=[json.loads(l) for l in proc.stdout.splitlines() if l.startswith("{")];items=[e["item"] for e in events if "item" in e]
                items=[i for i in items if not(i["type"]=="error" and i.get("message","").startswith("Falling back from WebSockets to HTTPS transport."))]
                assert any(e.get("type")=="turn.completed" for e in events) and all(i["type"] in ("reasoning","agent_message") for i in items)
                v=json.loads([i["text"] for i in items if i["type"]=="agent_message"][-1])["stance"];assert v in LABELS
                f.write_text(json.dumps(dict(id=r['id'],model=m,prompt_sha256=h,stance=v))+"\n")
                return
            except (subprocess.SubprocessError,ValueError,AssertionError,IndexError):
                if n==2:raise
    jobs=[(m,r) for m in MODELS for r in data];random.Random(891).shuffle(jobs)
    with ThreadPoolExecutor(12) as pool:
        for fut in as_completed([pool.submit(one,j) for j in jobs]):fut.result()
    write(HERE/"votes.jsonl",[json.loads(f.read_bytes()) for f in sorted(folder.glob('*.json'))])
if __name__=="__main__":main()
