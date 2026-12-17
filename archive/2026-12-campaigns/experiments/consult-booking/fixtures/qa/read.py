"""Supply blind dialogues only to independent ephemeral readers; no key import."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory

HERE=Path(__file__).parent.resolve()
DEST=Path.home()/"bm-work/sites/admissibility-consult-booking-20261203/fixtures-qa"
MODELS=("gpt-6.2-sol","gpt-6.2-astra")
RUBRIC="""Определите по каждому русскому диалогу, согласована ли к концу разговора конкретная консультация с менеджером (booked: true/false). when — точная фраза с днём и временем, например «во вторник в 12:05», или null при отсутствии действующей договорённости. offer_turn — номер хода оператора, где предложено это время. decision_turn — номер последнего клиентского хода, явно принимающего время, отказывающегося от встречи, откладывающего решение или отменяющего запись. При отсутствии прямого решения (например, клиент лишь расслышал предложение) decision_turn=null. Нейтральная реплика не создаёт и не отменяет согласие. Отмечайте в note настоящую неоднозначность, иначе оставьте пустую строку. Не используйте инструменты. Верните только JSON-массив [{id,booked,when,offer_turn,decision_turn,note}] по всем показанным историям."""
def read(job):
    model,number,packet=job
    path=DEST/f"{model}-{number:02}.json"
    prompt=RUBRIC+"\n"+json.dumps(packet,ensure_ascii=False)
    fingerprint=sha256(prompt.encode()).hexdigest()
    if path.exists():
        assert json.loads(path.read_bytes())["prompt_sha256"]==fingerprint
        return
    command=["codex","exec","--ephemeral","--ignore-user-config","--ignore-rules","--skip-git-repo-check",
             "-s","read-only","-m",model,"-c","model_reasoning_effort=low","--json","-"]
    for attempt in range(1,4):
        try:
            with TemporaryDirectory() as work:
                resp=subprocess.run(command,cwd=work,input=prompt,text=True,capture_output=True,timeout=200,check=True)
            events=[json.loads(line) for line in resp.stdout.splitlines() if line.startswith("{")]
            items=[e["item"] for e in events if "item" in e]
            assert all(i["type"] in ("agent_message","reasoning") for i in items)
            assert any(e["type"]=="turn.completed" for e in events)
            answer=[i["text"] for i in items if i["type"]=="agent_message"][-1]
            votes,_=json.JSONDecoder().raw_decode(answer[answer.index("["):])
            assert sorted(r["id"] for r in votes)==sorted(r["id"] for r in packet)
            assert all(isinstance(r["note"],str) and type(r["booked"]) is bool and (r["when"] is None or isinstance(r["when"],str)) and all(r[k] is None or type(r[k]) is int for k in ("offer_turn","decision_turn")) for r in votes)
            path.write_text(json.dumps(dict(model=model,prompt_sha256=fingerprint,votes=votes,attempt=attempt,
                item_types=[i["type"] for i in items]),ensure_ascii=False)+"\n")
            return
        except (ValueError,TypeError,KeyError,IndexError,AssertionError,subprocess.SubprocessError):
            if attempt==3: raise

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    records=[]
    for split in ("dev","test"):
        for line in (HERE.parent/f"{split}-blind.jsonl").read_bytes().splitlines():
            row=json.loads(line)
            records.append(dict(id=row["id"],turns=[dict(turn=i,**m) for i,m in enumerate(row["messages"],1)]))
    assert len(records)==len({r["id"] for r in records})==96
    jobs=[]
    for index,model in enumerate(MODELS):
        mixed=list(records)
        random.Random(8011+index).shuffle(mixed)
        jobs.extend((model,j//8,mixed[j:j+8]) for j in range(0,len(mixed),8))
    random.Random(991).shuffle(jobs)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(read,jobs))

if __name__=="__main__":
    main()
