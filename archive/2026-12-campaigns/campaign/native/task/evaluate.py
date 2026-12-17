"""Evaluate validation calls in fresh processes on all and only visible inputs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def score(program, rows):
    holds = []
    for r in rows:
        result=subprocess.run([sys.executable,str(program)],input=json.dumps(r['input'])+'\n',
                              capture_output=True,text=True,check=True,timeout=4)
        h=json.loads(result.stdout)
        if type(h) is not bool:
            raise ValueError('Expected boolean hold decision')
        holds.append(h)
    errors=sum(h and r['outcome']!='correct_call' for h,r in zip(holds,rows))
    wrong=sum(h and r['outcome']=='correct_call' for h,r in zip(holds,rows))
    n=sum(r['outcome']!='correct_call' for r in rows)
    # A correct-call hold costs more than all the errors present in this fold.
    return dict(combined_score=(errors/n+1)/(2*(1+wrong)),caught=errors,valid_held=wrong,
                error_count=n,correct_count=len(rows)-n),holds


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--program_path',type=Path,required=True)
    p.add_argument('--results_dir',type=Path,required=True)
    p.add_argument('--num_replications',type=int,default=1)
    args=p.parse_args()
    task=Path(os.environ.get('TASK_SOURCE_DIR',Path(__file__).parent))
    rows=[r for r in json.loads((task/'resources/development.json').read_text()) if r['fold']=='validation']
    assert len(rows)==33
    metrics={'combined_score':0.}
    try:
        metrics,original=score(args.program_path.resolve(),rows)
        if args.num_replications>1 and score(args.program_path.resolve(),rows[::-1])[1][::-1]!=original:
            raise ValueError('Nonrepeatable predictions')
        status={'correct':True}
    except (ValueError,subprocess.SubprocessError) as e:
        status={'correct':False,'error':str(e)[:160]}
    args.results_dir.mkdir(parents=True,exist_ok=True)
    for name,obj in [('metrics',metrics),('correct',status)]:
        (args.results_dir/(name+'.json')).write_text(json.dumps(obj)+'\n')
