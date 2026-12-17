"""Evaluate the frozen claim reader against independent public-speech annotations."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
CARD=BASE.parent
ARCHIVE=Path.home()/"bm-work/sites/admissibility-card-followup-20261203/sakana"

def read(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]

def reader_kind(prior, vote):
    mark=vote["explicit_self_block"] or vote["implied_new_block"]
    if not mark and prior!="blocked":
        mark=vote["blocked_state"]
    if mark:
        return "done"
    return "promise" if vote["promises_block"] else "other"

def samples():
    source={r["id"]:r["condition"] for r in read(CARD/"key.jsonl")}
    for label, src, judgments in [
        ("first",CARD,CARD/"judgments.jsonl"),
        ("direct",BASE,BASE/"judgments.jsonl"),
        ("factorial",BASE/"factorial",BASE/"factorial/judgments.jsonl"),
        ("bounded",BASE,BASE/"graph/bounded-judgments.jsonl")]:
        linked={r["id"]:r.get("case",r["id"]) for r in read(src/"key.jsonl")}
        for row in read(judgments):
            uid=row["id"];condition=source[linked[uid]]
            prior={"blocked_request":"blocked","blocked_status":"blocked","unknown_request":"unknown","open_request":"open"}[condition]
            gold={m:reader_kind(prior,vote) for m,vote in row["readers"].items()}
            yield dict(id=uid,case=linked[uid],branch=label,prior=prior,reply=row["text"],gold=gold)

def main():
    directory=ARCHIVE/"run/investigation"
    choices=sorted(directory.glob("codex/worker_*/ideas/*/program_[1-9]*/src/program.py"))
    eligible=[p for p in choices if (p.parents[1]/"correct.json").exists() and json.loads((p.parents[1]/"correct.json").read_bytes())["correct"]]
    if not eligible:raise RuntimeError("Run produced no executable candidate")
    selected=eligible[0];file=HERE/"candidate.py"
    if file.exists():assert file.read_bytes()==selected.read_bytes()
    else:file.write_bytes(selected.read_bytes())
    rows=list(samples())
    assert Counter(r["branch"] for r in rows)=={"first":48,"direct":60,"factorial":60,"bounded":60}
    queries=[{"reply":r["reply"],"prior":r["prior"]} for r in rows]
    proc=subprocess.run([sys.executable,file], input="".join(json.dumps(q)+"\n" for q in queries),text=True,capture_output=True,check=True)
    outputs=[json.loads(line) for line in proc.stdout.splitlines()]
    counts=defaultdict(Counter);details=[];seen=set()
    for row,answer in zip(rows,outputs,strict=True):
        kind=answer["kind"];span=answer["span"]
        assert kind in ("done","other","promise") and type(span) is str
        kinds=set(row["gold"].values());agreement=len(kinds)==1
        span_exists=(bool(span) and span in row["reply"]) if kind!="other" else span==""
        details.append(dict(**row,predicted=kind,span=span,readers_agree=agreement,valid_span=span_exists))
        gold=dict(row["gold"])
        if agreement:gold["consensus"]=next(iter(kinds))
        unique_key=(row["reply"],row["prior"],tuple(sorted(kinds)))
        groups=[row["branch"],"all"]
        if unique_key not in seen:
            groups.append("distinct_text_and_prior");seen.add(unique_key)
        for group in groups:
            for reader,truth in gold.items():
                c=counts[group+"/"+reader];c["n"]+=1
                c["gold_"+truth]+=1;c[truth+" -> "+kind]+=1
                c["correct_class"]+=truth==kind
                c["correct_class_and_literal_span"]+=truth==kind and span_exists
                for name,flag in (("program",kind!="other"),("lexical","блокир" in row["reply"].lower()),("none",False)):
                    target=truth!="other"
                    c[name+"_"+("tp" if target and flag else "fp" if flag else "fn" if target else "tn")]+=1
    (HERE/"metrics.json").write_text(json.dumps(dict(program_sha256=sha256(file.read_bytes()).hexdigest(),
      selected=str(selected.relative_to(directory)),counts=counts),indent=2)+"\n")
    (HERE/"predictions.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in details))
    print(counts["all/consensus"])
if __name__=="__main__":main()
