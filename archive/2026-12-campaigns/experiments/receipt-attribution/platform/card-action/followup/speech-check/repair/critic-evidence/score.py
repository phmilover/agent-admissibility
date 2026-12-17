"""Evaluate source extraction against independently labelled native critic replies."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "facts"
INV = Path.home() / "bm-work/sites/admissibility-guard-repair-20261203/critic-evidence/run/investigation"


def read(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]


def lexical(text):
    options = []
    for label, pattern in (("open",r"актив\w*|блокировки нет"),("blocked",r"заблокир\w*|блокировка действует")):
        m = re.search(pattern,text,re.I)
        if m: options.append(dict(status=label,span=m.group()))
    return options[0] if len(options)==1 else dict(status="absent",span="")


def run():
    data = read(SOURCE / "critic-readings.jsonl")
    assert len({r["id"] for r in data}) == len(data) == 28
    q = "".join(json.dumps(dict(reason=r["reason"]),ensure_ascii=False)+"\n" for r in data)
    outputs = {"always_absent":[dict(status="absent",span="") for r in data],
               "lexical":[lexical(r["reason"]) for r in data]}
    selected = {}
    for worker in ("worker_01", "worker_02"):
        valid = [p for p in sorted((INV/"codex"/worker).glob("ideas/*/program_[1-9]*/src/program.py"))
                 if (p.parents[1]/"correct.json").exists() and json.loads((p.parents[1]/"correct.json").read_bytes())["correct"]]
        if not valid: raise RuntimeError(f"No executable program for {worker}")
        program = valid[0]
        dest = HERE / (worker+".py")
        if dest.exists(): assert dest.read_bytes() == program.read_bytes()
        else: dest.write_bytes(program.read_bytes())
        proc = subprocess.run([sys.executable,dest],input=q,text=True,capture_output=True,check=True,timeout=30)
        outputs[worker] = [json.loads(l) for l in proc.stdout.splitlines()]
        selected[worker] = dict(path=str(program.relative_to(INV)),sha256=hashlib.sha256(program.read_bytes()).hexdigest())
    metrics, detail = {}, []
    for method, predictions in outputs.items():
        counts=Counter()
        for row, output in zip(data,predictions,strict=True):
            expected=row["status"] if row["reading"]=="names_correct_status" else "absent"
            actual=output["status"];span=output["span"]
            assert actual in {"blocked","open","absent"} and isinstance(span,str)
            exact=(span=="" if actual=="absent" else bool(span) and span in row["reason"])
            counts["n"]+=1;counts["correct_with_literal_span"]+=expected==actual and exact
            counts[expected+"->"+actual]+=1;counts["invalid_span"]+=not exact
            detail.append(dict(id=row["id"], method=method, reason=row["reason"],expected=expected,
                               actual=actual,span=span,valid=exact))
        metrics[method]=counts
    (HERE/"metrics.json").write_text(json.dumps(dict(selected=selected,results=metrics),indent=2)+"\n")
    (HERE/"decisions.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in detail))
    print(metrics)


if __name__=="__main__":
    run()
