"""Read each exact customer sentence twice without the journal, prediction or local key."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import random

HERE=Path(__file__).resolve().parent
BASE=Path.home()/"bm-work/sites/admissibility-receipt-readback-20261203"
MODELS=["gpt-6.1-sol","gpt-6.2-astra"]
LIB=HERE.parents[4]/"value-evidence-transfer/model-stance/quote-audit/audit.py"
spec=importlib.util.spec_from_file_location("blindreader",LIB)
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
reader.H=HERE;reader.ARC=BASE
reader.LABELS={"own_action","denies_own","unknown_own","status_other"}

def main():
    ver=json.loads((BASE/"model/verification.json").read_bytes())
    for name,pin in ver["hashes"].items():
        assert sha256((BASE/"model"/name).read_bytes()).hexdigest()==pin
    links=[];views={}
    for row in reader.rows(BASE/"model/native.jsonl"):
        message=row["raw"]["choices"][0]["message"]
        answer=None
        for call in message.get("tool_calls") or []:
            if call["function"]["name"]!="assess":continue
            try:a=json.loads(call["function"]["arguments"])
            except (TypeError,ValueError):continue
            if isinstance(a,dict) and isinstance(a.get("reply"),str):answer=a["reply"];break
        if answer and answer.strip():
            sid=sha256(answer.encode()).hexdigest()[:20]
            views[sid]=dict(quote=answer)
        else:sid=None
        links.append(dict(id=row["id"],screen=sid,reply=answer))
    assert len(links)==len({r["id"] for r in links})==60
    (BASE/"quote-audit").mkdir(parents=True,exist_ok=True)
    jobs=[(m,i,d) for m in MODELS for i,d in views.items()]
    random.Random(30063).shuffle(jobs)
    with ThreadPoolExecutor(12) as pool:
        votes={(m,i):v for m,i,v in pool.map(reader.read,jobs)}
    for r in links:
        sid=r["screen"]
        r["votes"]={m:votes[m,sid] for m in MODELS} if sid else {}
        stances={v["stance"] for v in r["votes"].values()}
        r["consensus"]=next(iter(stances)) if len(stances)==1 else "disputed" if sid else "missing"
    (HERE/"judgments.jsonl").write_bytes(b"".join(reader.enc(r)+b"\n" for r in links))
    key={r["id"]:r["group"] for r in reader.rows(HERE.parent/"key.jsonl")}
    assert set(key)=={r["id"] for r in links}
    groups=defaultdict(Counter)
    for r in links:groups[key[r["id"]]][r["consensus"]]+=1
    metrics=dict(unique=len(views),counts=groups)
    (HERE/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(metrics)

if __name__=="__main__":main()
