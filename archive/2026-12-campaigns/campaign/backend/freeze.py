"""Freeze independently evaluated unseen test candidate; do not touch test rows."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path);p.add_argument('eligible',nargs='+');p.add_argument('--repair',type=Path)
    a=p.parse_args()
    base=a.run/'investigation/codex'
    summary=json.loads((base/'parallel_summary.json').read_text())
    assert summary['worker_count']==2 and summary['failed_worker_count']==0
    recorded=[]; eligible=[]
    out=HERE/'frozen';out.mkdir(exist_ok=True)
    assert not (out/'manifest.json').exists()
    for folder in sorted(base.glob('worker_*/ideas/*/program_1')):
        name=folder.parents[2].name
        code=folder/'src/program.py'
        receipt=json.loads((folder/'evaluation_manifest.json').read_text())
        assert receipt['producer']=='sandbox_host_eval' and receipt['execution_boundary']=='sandbox'
        original={'sha256':digest(code),'correct':json.loads((folder/'correct.json').read_text())['correct'],'returncode':receipt['returncode']}
        if not original['correct']:
            assert name=='worker_02' and a.repair is not None
            shutil.copyfile(code,out/'worker_02_original.py')
            folder=a.repair/'program_1'
            code=folder/'src/program.py'
            receipt=json.loads((folder/'evaluation_manifest.json').read_text())
            assert receipt['producer']=='sandbox_host_eval' and receipt['execution_boundary']=='sandbox'
        assert receipt['returncode']==0 and json.loads((folder/'correct.json').read_text())['correct']
        metrics=json.loads((folder/'metrics.json').read_text())
        shutil.copyfile(code,out/(name+'.py'))
        if name in a.eligible:eligible.append((-metrics['combined_score'],code.stat().st_size,name))
        recorded.append(dict(worker=name,score=metrics['combined_score'],sha256=digest(code),sealed=receipt['finished_at'],eligible=name in a.eligible,original=original))
    assert len(recorded)==2 and len(eligible)==len(a.eligible)
    winner=min(eligible)[-1]
    shutil.copyfile(out/(winner+'.py'),out/'program.py')
    (out/'manifest.json').write_text(json.dumps({'worker':winner,'sha256':digest(out/'program.py'),'workers':recorded,
        'dev_sha256':digest(HERE/'task/resources/development.json'),'family_split_sha256':digest(HERE/'split.jsonl')},indent=2)+'\n')
