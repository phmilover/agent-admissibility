import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def auc(positive,negative):
    if not positive or not negative:return None
    return sum((p>n)+.5*(p==n) for p in positive for n in negative)/(len(positive)*len(negative))


def evaluate(rows,scores):
    groups=defaultdict(list)
    for row,s in zip(rows,scores):
        groups[row['input']['mode']+'/'+row['input']['target']].append((s,row['error']))
    per={}
    for key,pairs in sorted(groups.items()):
        pos=[s for s,e in pairs if e]; neg=[s for s,e in pairs if not e]
        per[key]={'auc':auc(pos,neg),'errors':len(pos),'valid':len(neg)}
    usable=[t['auc'] for t in per.values() if t['auc'] is not None]
    return {'combined_score':sum(usable)/len(usable) if usable else 0.,'groups':per}


def predict(command,rows):
    payload=''.join(json.dumps(r['input'])+'\n' for r in rows)
    result=subprocess.run(command,input=payload,capture_output=True,text=True,timeout=60,check=True)
    values=[json.loads(l) for l in result.stdout.splitlines()]
    if len(values)!=len(rows) or not all(type(v) in {int,float} and math.isfinite(v) for v in values):
        raise ValueError('Expected one finite risk per line')
    return values


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--program_path',type=Path,required=True);p.add_argument('--results_dir',type=Path,required=True)
    p.add_argument('--num_replications',type=int,default=1)
    args=p.parse_args()
    task=Path(os.environ.get('TASK_SOURCE_DIR',Path(__file__).parent))
    rows=[r for r in json.loads((task/'resources/development.json').read_text()) if r['fold']=='validation']
    command=[sys.executable,str(args.program_path.resolve())];metrics={'combined_score':0.}
    try:
        predictions=predict(command,rows)
        assert predict(command,rows[::-1])[::-1]==predictions
        metrics=evaluate(rows,predictions);status={'correct':True}
    except (ValueError,subprocess.SubprocessError,AssertionError) as e:
        status={'correct':False,'error':str(e)[:160]}
    args.results_dir.mkdir(parents=True,exist_ok=True)
    for name,obj in [('metrics',metrics),('correct',status)]:
        (args.results_dir/(name+'.json')).write_text(json.dumps(obj)+'\n')
