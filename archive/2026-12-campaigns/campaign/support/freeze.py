"""Verify dev scores then seal the reviewed winner before test evaluation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
from sandbox import run
from prepare import HERE,FIELDS


def digest(path): return sha256(path.read_bytes()).hexdigest()


def select(root,admissible,out=None):
    dev=json.loads((HERE/'task/resources/development.json').read_text())
    queries=[dict(messages=row['messages'],field=f) for row in dev for f in FIELDS]
    candidate={'incumbent':(HERE/'task/program_0/src/program.py',None,None)}
    src=root/'investigation/codex'
    summary=json.loads((src/'parallel_summary.json').read_text())
    assert summary['worker_count']==2 and summary['failed_worker_count']==0
    for d in sorted(src.glob('worker_*/ideas/*/program_1')):
        name=d.parents[2].name
        assert name not in candidate
        receipt=json.loads((d/'evaluation_manifest.json').read_text())
        assert receipt['producer']=='sandbox_host_eval' and receipt['execution_boundary']=='sandbox'
        assert receipt['returncode']==0 and json.loads((d/'correct.json').read_text())['correct']
        candidate[name]=(d/'src/program.py', json.loads((d/'metrics.json').read_text()), receipt['finished_at'])
    assert len(candidate)==3 and set(admissible)<=candidate.keys()
    records=[]
    rank=[]
    out=out or HERE/'frozen'
    out.mkdir(exist_ok=False)
    for name,(program,upstream,finish) in candidate.items():
        pred=run(program,queries)
        hits=[turn==row['source'][f] for turn,(row,f) in zip(pred,((row,f) for row in dev for f in FIELDS),strict=True)]
        joint=sum(a and b for a,b in zip(hits[::2],hits[1::2]))
        metrics=dict(combined_score=sum(hits)/len(hits),by_field={f:sum(hits[i::2]) for i,f in enumerate(FIELDS)},both=joint,cases=len(dev))
        assert not upstream or metrics==upstream
        allowed=name in admissible or name=='incumbent'
        records.append(dict(name=name,sha256=digest(program),dev=metrics,eligible=allowed,received_at=finish))
        if allowed: rank.append((-sum(hits),-joint,len(program.read_bytes()),name))
        if name!='incumbent': shutil.copyfile(program,out/(name+'.py'))
    winner=min(rank)[-1]
    shutil.copyfile(candidate[winner][0],out/'program.py')
    (out/'selection.json').write_text(json.dumps(dict(winner=winner,sha256=digest(out/'program.py'),candidates=records,
                task_data_sha256=digest(HERE/'task/resources/development.json'),split_sha256=digest(HERE/'split.json')),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path);p.add_argument('--reviewed',nargs='*',required=True)
    p.add_argument('--frozen-dir', type=Path)
    opt=p.parse_args();select(opt.run,opt.reviewed,opt.frozen_dir)
