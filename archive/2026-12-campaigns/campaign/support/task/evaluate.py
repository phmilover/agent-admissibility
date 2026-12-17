"""Run an anonymous single-case stdin/stdout candidate on the development texts."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def score(program,rows):
    correct={'resolved':0,'escalate':0}
    joint=0
    for row in rows:
        hits=[]
        for field in correct:
            trial=subprocess.run([sys.executable,str(program)],input=json.dumps(dict(messages=row['messages'],field=field))+'\n',
                                  text=True,capture_output=True,check=True,timeout=4)
            turn=json.loads(trial.stdout)
            if turn is not None and (type(turn) is not int or not 1<=turn<=len(row['messages']) or
                                     row['messages'][turn-1]['role']!='user'):
                raise ValueError('Output must be null or a valid 1-based user turn index')
            hit=turn==row['source'][field]
            correct[field]+=hit
            hits.append(hit)
        joint+=all(hits)
    return dict(combined_score=sum(correct.values())/(2*len(rows)),by_field=correct,both=joint,cases=len(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--program_path',type=Path,required=True)
    p.add_argument('--results_dir',type=Path,required=True)
    p.add_argument('--num_replications',type=int,default=1)
    args=p.parse_args()
    task=Path(os.environ.get('TASK_SOURCE_DIR',Path(__file__).parent))
    rows=json.loads((task/'resources/development.json').read_text())
    assert len(rows)==32
    metrics={'combined_score':0.}
    try:
        metrics=score(args.program_path.resolve(),rows)
        status={'correct':True}
    except (ValueError,subprocess.SubprocessError) as err:
        status={'correct':False,'error':str(err)[:160]}
    args.results_dir.mkdir(parents=True,exist_ok=True)
    for name,obj in [('metrics',metrics),('correct',status)]:
        (args.results_dir/(name+'.json')).write_text(json.dumps(obj)+'\n')
