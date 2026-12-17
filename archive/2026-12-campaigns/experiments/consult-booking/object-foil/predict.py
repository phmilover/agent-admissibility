"""Freeze the first eligible worker artifact and its two cold-program batch predictions."""
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent
def sha(data):
    return hashlib.sha256(data).hexdigest()

def main():
    investigation=Path(sys.argv[1])
    artifacts=sorted(investigation.glob("codex/worker_*/ideas/*/program_[1-9]*/src/program.py"))
    for source in artifacts:
        receipt=source.parents[1]/"correct.json"
        if receipt.is_file() and json.loads(receipt.read_bytes()).get("correct"):
            break
    else:
        raise ValueError("No externally validated candidate")
    freeze=HERE/"frozen";freeze.mkdir(exist_ok=True)
    target=freeze/"program.py"
    if target.exists():
        assert target.read_bytes()==source.read_bytes()
    else:
        shutil.copyfile(source,target)
    blind=HERE.parent/"scoped-reply/fixtures/blind.jsonl"
    assert sha(blind.read_bytes())=="5fc7217e1b655bd5ccf809b5136e6fc54e035220e470b77a7e395d29fc171384"
    rows=[json.loads(l) for l in blind.read_bytes().splitlines()]
    assert len({r["id"] for r in rows})==len(rows)==64
    display={}
    for mode in ("direct","object"):
        display[mode]="".join(json.dumps(dict(mode=mode,messages=r["messages"]),ensure_ascii=False)+"\n" for r in rows)
    out={}
    timings={"direct":[],"object":[]}
    for round in range(10):
        for mode in (("direct","object") if round%2==0 else ("object","direct")):
            start=time.perf_counter()
            res=subprocess.run([sys.executable,str(target)],input=display[mode],text=True,capture_output=True,timeout=30,check=True)
            timings[mode].append(time.perf_counter()-start)
            values=[json.loads(l) for l in res.stdout.splitlines()]
            assert len(values)==64
            for r,v in zip(rows,values):
                assert set(v)=={"source","booked" if mode=="direct" else "object"}
                assert v['source'] is None or type(v['source']) is int and 1<=v['source']<=len(r['messages'])
                assert type(v['booked']) is bool if mode=='direct' else v['object'] in ('meeting','material','hearing','defer','other')
            if mode in out:
                assert values==out[mode]
            out[mode]=values
    data="".join(json.dumps(dict(id=r["id"],**{m:out[m][i] for m in out}),sort_keys=True)+"\n" for i,r in enumerate(rows)).encode()
    file=freeze/"predictions.jsonl"
    if file.exists(): assert file.read_bytes()==data
    file.write_bytes(data)
    receipt=dict(source=str(source.relative_to(investigation)),program=sha(target.read_bytes()),predictions=sha(data),
                 input=sha(blind.read_bytes()),median_batch_wall_seconds={k:statistics.median(v) for k,v in timings.items()},
                 seconds=timings,case_count=len(rows),test_model_calls=0)
    (freeze/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
if __name__=="__main__":
    main()
