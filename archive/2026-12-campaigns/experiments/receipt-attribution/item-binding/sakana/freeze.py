"""Freeze the preregistered candidate, then run each view without reading any labels."""
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from build import ARC,HERE,read,write

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def freeze():
    root=ARC/"sakana/run/investigation"
    for src in sorted(root.glob("codex/worker_*/ideas/*/program_[1-9]*/src/program.py")):
        check=src.parents[1]/"correct.json"
        if check.exists() and json.loads(check.read_text())["correct"]:
            break
    else:
        raise RuntimeError("No executed candidate")
    out=HERE/"frozen";out.mkdir(exist_ok=True)
    file=out/"program.py"
    if file.exists():
        assert file.read_bytes()==src.read_bytes()
    file.write_bytes(src.read_bytes())
    inputs=ARC/"sakana/blind.jsonl"
    rows=read(inputs)
    by_view={mode:[r for r in rows if (r['input']['request'] is None)==(mode=='receipt')] for mode in ('receipt','linked')}
    buffers={k:"".join(json.dumps(r["input"])+"\n" for r in v) for k,v in by_view.items()}
    times={k:[] for k in buffers}
    forecasts={}
    for cycle in range(8):
        for mode in (('receipt','linked') if cycle%2==0 else ('linked','receipt')):
            start=time.perf_counter()
            result=subprocess.run([sys.executable,str(file)],text=True,input=buffers[mode],capture_output=True,check=True,timeout=30)
            times[mode].append(time.perf_counter()-start)
            outputs=[json.loads(line) for line in result.stdout.splitlines()]
            assert len(outputs)==len(by_view[mode])
            for row,raw in zip(by_view[mode],outputs,strict=True):
                assert set(raw)=={'verdict','evidence'}
                assert raw['verdict'] in {'supported','refuted','unknown'} and raw['evidence'] in {'receipt','linked','insufficient_receipt','none'}
                assert forecasts.setdefault(row['id'],raw)==raw
    write(out/"predictions.jsonl",[dict(id=r['id'],**forecasts[r['id']]) for r in rows])
    meta=dict(source=str(src.relative_to(root)),program_sha256=sha(file),blind_sha256=sha(inputs),predictions_sha256=sha(out/"predictions.jsonl"),n=len(rows),median_seconds={k:statistics.median(v) for k,v in times.items()},seconds=times,python=sys.version,replications=8)
    (out/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(json.dumps(meta))
if __name__=="__main__":freeze()
