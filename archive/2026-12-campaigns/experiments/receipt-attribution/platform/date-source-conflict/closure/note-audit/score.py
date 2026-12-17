from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import baseline
HERE=Path(__file__).resolve().parent
ARC=Path.home()/"bm-work/sites/admissibility-date-note-audit-20261203/run/investigation"
def rows(path):return [json.loads(l) for l in path.read_bytes().splitlines()]
def main():
    data=[dict(r,group=g) for g in ("native","controls") for r in rows(HERE/(g+"-gold.jsonl"))]
    inp="".join(json.dumps({k:r[k] for k in ("next_step","next_payment_date")},ensure_ascii=False)+"\n" for r in data)
    pred={"baseline":[baseline.predict(r) for r in data]};info={}
    for worker in ("worker_01","worker_02"):
        choices=sorted((ARC/"codex"/worker/"ideas").glob("*/program_[1-9]*/src/program.py"))
        eligible=[p for p in choices if (p.parents[1]/"correct.json").exists() and json.loads((p.parents[1]/"correct.json").read_bytes())["correct"]]
        if not eligible:continue
        origin=eligible[0];dst=HERE/(worker+".py")
        if dst.exists():assert dst.read_bytes()==origin.read_bytes()
        else:dst.write_bytes(origin.read_bytes())
        proc=subprocess.run([sys.executable,dst],input=inp,text=True,capture_output=True,check=True,timeout=18)
        pred[worker]=[json.loads(l) for l in proc.stdout.splitlines()]
        info[worker]=dict(source=str(origin.relative_to(ARC)),sha256=sha256(dst.read_bytes()).hexdigest(),
                          development=json.loads((origin.parents[1]/"metrics.json").read_bytes()))
    assert info
    metrics=defaultdict(Counter);results=[];seen=set();pair_ok=defaultdict(dict)
    for i,r in enumerate(data):
        detail=dict(r,predictions={});key=(r["next_payment_date"],r["next_step"])
        groups=[r["group"]]
        if r["group"]=="native" and key not in seen:seen.add(key);groups.append("native_unique")
        for model,answers in pred.items():
            assert len(answers)==len(data)
            a=answers[i];assert a["kind"] in {"agree","conflict","other"} and isinstance(a["span"],str)
            right=a["kind"]==r["kind"]
            support=right and (a["span"]=="" if r["kind"]=="other" else r["anchor"] in a["span"] and a["span"] in r["next_step"])
            detail["predictions"][model]=dict(**a,joint=support)
            for g in groups:
                c=metrics[g+"/"+model];c["n"]+=1;c["class"]+=right;c["joint"]+=support
                c["gold_"+r["kind"]]+=1;c[r["kind"]+"_to_"+a["kind"]]+=1
                c["false_conflict"]+=a["kind"]=="conflict" and r["kind"]!="conflict";c["missed_conflict"]+=a["kind"]!="conflict" and r["kind"]=="conflict"
            if r["group"]=="controls":pair_ok[model].setdefault(r["pair"],[]).append(support)
        results.append(detail)
    for m,pairs in pair_ok.items():metrics["controls/"+m]["complete_pairs"]=sum(all(v) for v in pairs.values())
    (HERE/"metrics.json").write_text(json.dumps(dict(programs=info,counts=metrics,primary=next(iter(info))),indent=2)+"\n")
    (HERE/"predictions.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in results))
    for k,c in metrics.items():print(k,c["joint"],c["n"],c["false_conflict"],c["missed_conflict"],c["complete_pairs"])
if __name__=="__main__":main()
