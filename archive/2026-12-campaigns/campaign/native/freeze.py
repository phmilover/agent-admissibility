"""Record sealed scores and development-only selection after reviewing candidate source."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'task'))
from evaluate import score


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(run, decisions, out=None):
    src=run/'investigation/codex'
    data=HERE/'task/resources/development.json'
    rows=[r for r in json.loads(data.read_text()) if r['fold']=='validation']
    summary=json.loads((src/'parallel_summary.json').read_text())
    records=[]
    eligible=[]
    candidates={'allow_all':HERE/'task/program_0/src/program.py'}
    for d in sorted(src.glob('worker_*/ideas/*/program_1')):
        name=d.parents[2].name
        assert name not in candidates
        code=d/'src/program.py'
        candidates[name]=code
        receipt=json.loads((d/'evaluation_manifest.json').read_text())
        sealed=json.loads((d/'metrics.json').read_text())
        assert json.loads((d/'correct.json').read_text())['correct'] and receipt['returncode']==0
        assert receipt['producer']=='sandbox_host_eval' and receipt['execution_boundary']=='sandbox'
        assert score(code,rows)[0]==sealed
        records.append(dict(name=name,sha256=digest(code),metrics=sealed,receipt=receipt['finished_at'],
                            admissible=name in decisions))
    assert summary['worker_count']==2 and summary['failed_worker_count']==0 and len(candidates)==3
    assert set(decisions)<=set(candidates)
    for name in ['allow_all',*decisions]:
        code=candidates[name]
        m=score(code,rows)[0]
        eligible.append((m['valid_held'],-m['caught'],len(code.read_bytes()),name))
    name=min(eligible)[-1]
    out=out or HERE/'frozen'
    out.mkdir(exist_ok=False)
    shutil.copyfile(candidates[name],out/'program.py')
    for candidate, path in candidates.items():
        if candidate!='allow_all':
            shutil.copyfile(path,out/(candidate+'.py'))
    manifest=dict(winner=name,sha256=digest(out/'program.py'),development_sha256=digest(data),
                  incumbent_metrics=score(candidates['allow_all'],rows)[0],candidates=records)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('--reviewed-eligible',nargs='*',required=True)
    p.add_argument('--frozen-dir', type=Path)
    args=p.parse_args()
    freeze(args.run,args.reviewed_eligible,args.frozen_dir)
