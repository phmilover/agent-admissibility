"""Mechanically repair worker 2 streaming name binding, without changing its risk formula."""
import argparse
from pathlib import Path
import shutil
import sys
import json

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path);p.add_argument('upstream',type=Path);p.add_argument('destination',type=Path)
    opt=p.parse_args()
    sys.path.insert(0,str(opt.upstream))
    from src.variants_pipeline.host_eval import evaluate_variant_program
    src=next((opt.run/'investigation/codex/worker_02/ideas').glob('*/program_1'))
    dest=opt.destination/'program_1';dest.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(src/'program_spec.toml',dest/'program_spec.toml');shutil.copytree(src/'src',dest/'src')
    f=dest/'src/program.py';s=f.read_text()
    old='        if not math.isfinite(risk_value): risk = 0.0\n        else: risk = risk_value\n        print(float(risk), flush=True)'
    new='        print(float(risk_value) if math.isfinite(risk_value) else 0.0, flush=True)'
    assert s.count(old)==1
    f.write_text(s.replace(old,new))
    task=opt.run/'task'
    result=evaluate_variant_program(task_bundle_dir=opt.destination,evaluator_source_dir=task,task_source_dir=task,program_index=1,
        python_bin=task/'.venv/bin/python',sandbox_image=next(x for x in json.loads((src/'evaluation_manifest.json').read_text())['command'] if x.startswith('sha256:')),timeout_seconds=120)
    print(result)
