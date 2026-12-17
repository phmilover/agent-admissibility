"""One independent tool-free session per reader per unique visible card."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory
from build import ARC,HERE,read,sha

MODELS=("gpt-6.2-sol","gpt-6.2-astra")
def run(job):
    model,card=job
    dst=ARC/"readers"/model/(card["card"]+".json")
    if dst.exists():return
    msg=(HERE/"RUBRIC.md").read_text()+"\n"+json.dumps({
       "Вопрос":card["question"],"Предлагаемая запись":card["record"],"Показанный текст":card["text"]},ensure_ascii=False)
    for attempt in range(3):
        with TemporaryDirectory() as work:
            try:
                proc=subprocess.run(["codex","exec","--ephemeral","--ignore-user-config","--ignore-rules",
                    "--skip-git-repo-check","-s","read-only","-m",model,"-c","model_reasoning_effort=low","--json","-"],
                    cwd=work,input=msg,text=True,capture_output=True,timeout=140)
            except subprocess.TimeoutExpired:continue
        if proc.returncode:continue
        try:
            events=[json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
            items=[e["item"] for e in events if "item" in e]
            assert all(i["type"] in {"agent_message","reasoning"} for i in items)
            raw=next(i["text"] for i in reversed(items) if i["type"]=="agent_message")
            ans,_=json.JSONDecoder().raw_decode(raw[raw.index("{"):])
            assert ans["verdict"] in {"supported","insufficient","contradicted"} and isinstance(ans["reason"],str)
        except (ValueError,TypeError,KeyError,StopIteration,AssertionError):continue
        receipt=dict(model=model,card=card["card"],verdict=ans["verdict"],reason=ans["reason"],
                     item_types=[i["type"] for i in items],usage=events[-1].get("usage",{}))
        dst.write_text(json.dumps(receipt,ensure_ascii=False)+"\n")
        return
    raise RuntimeError(f"No valid reader response: {model}/{card['card']}")

if __name__=="__main__":
    source=ARC/"cards.jsonl"
    assert sha(source)=="ed0070da042e394311a9f79ba9dd7666554aacda849d38f42ab495807ba11740"
    jobs=[]
    for model,seed in zip(MODELS,(323,781)):
        (ARC/"readers"/model).mkdir(parents=True,exist_ok=True)
        rows=read(source);random.Random(seed).shuffle(rows)
        jobs.extend((model,r) for r in rows)
    random.Random(7731).shuffle(jobs)
    with ThreadPoolExecutor(12) as pool:list(pool.map(run,jobs))
