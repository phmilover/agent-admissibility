"""One external scoring pass after source freeze. Only blind features enter the candidate sandbox."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'task'))
from evaluate import auc,predict


def value_uncertainty(x):
    fields=x['values']
    keys=['score'] if x['target']=='score' else ['address','reissue_confirmed','upsell_offered','upsell_accepted']
    present=[fields[k] for k in keys if fields.get(k)]
    if not present:return None
    return sum(v['sum_nll'] for v in present)/sum(v['n'] for v in present)


def observed(name,row):
    x=row['input']
    if name=='length':return x['output_length']
    if name=='value_nll':return value_uncertainty(x)
    if name=='no_final_address':return float(row['no_final_address']) if x['target']=='early' else None
    if name=='opener_after_preamble':return int(x['open_position']>0) if x['open_position'] is not None else None
    key={'first_open_nll':'first_open','actual_open_nll':'actual_open','whole_call_nll':'all_call'}[name]
    return (x[key] or {}).get('mean_nll')


def stats(rows,risks):
    err=[v for r,v in zip(rows,risks) if r['error']]
    neg=[v for r,v in zip(rows,risks) if not r['error']]
    if not rows:return {'n':0,'errors':0,'auc':None}
    n=math.ceil(len(rows)/4)
    threshold=sorted(risks,reverse=True)[n-1]
    hard=[i for i,v in enumerate(risks) if v>threshold]
    tied=[i for i,v in enumerate(risks) if v==threshold]
    frac=(n-len(hard))/len(tied)
    e=sum(rows[i]['error'] for i in hard)+frac*sum(rows[i]['error'] for i in tied)
    return {'n':len(rows),'errors':len(err),'valid':len(neg),'auc':auc(err,neg),'queue_size':n,
            'queue_errors_expected_if_tied':e,'queue_valid_expected_if_tied':n-e}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path);p.add_argument('report',type=Path)
    opt=p.parse_args()
    manifest=json.loads((HERE/'frozen/manifest.json').read_text())
    program=HERE/'frozen/program.py';assert hashlib.sha256(program.read_bytes()).hexdigest()==manifest['sha256']
    all_rows=json.loads((opt.archive/'cohort.json').read_text())
    rows=[r for r in all_rows if r['split']=='test']
    # Preserve the frozen score for the less permissive field-evaluation sensitivity.
    blind=[{'input':dict(r['input'],target='fields' if r['target']=='exact_fields' else r['target'])} for r in rows]
    cmd=['docker','run','--rm','-i','--network=none','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges',
         '--memory=256m','--pids-limit=64','-v',f'{program.resolve()}:/candidate.py:ro','agentic-scientist/interp-investigate:f8ae47d','python3','-B','/candidate.py']
    predictions=predict(cmd,blind)
    splits=defaultdict(list)
    for i,r in enumerate(rows):splits[r['input']['mode']+'/'+r['target']].append(i)
    baselines=['length','whole_call_nll','first_open_nll','actual_open_nll','value_nll','opener_after_preamble','no_final_address']
    coverage={}
    for c in json.loads((opt.archive/'coverage.json').read_text()):
        if c['split']!='test':continue
        g=c['scenario']+'/'+c['mode'];d=coverage.setdefault(g,{'turns':0,'calls':0,'actual_opener':0,'first_opener':0,'fields':Counter()})
        d['turns']+=1
        if c['emitted']:
            d['calls']+=1;d['actual_opener']+=int(c['has_marker']);d['first_opener']+=int(c['first']);d['fields'].update(c['value_fields'])
    metrics={}
    for group,indices in sorted(splits.items()):
        selected=[rows[i] for i in indices]
        pr=[predictions[i] for i in indices]
        metrics[group]={'candidate':stats(selected,pr)}
        mode,target=group.split('/')
        dev=[r for r in all_rows if r['split']=='dev' and r['input']['mode']==mode and r['target']==target]
        for name in baselines:
            values=[observed(name,r) for r in selected]
            subset=[j for j,v in enumerate(values) if v is not None]
            reference=[v for r in dev if (v:=observed(name,r)) is not None]
            fallback=statistics.median(reference) if reference else 0.
            data=stats(selected,[fallback if v is None else v for v in values])
            data['measured']=len(subset)
            data['baseline_on_measured']=stats([selected[j] for j in subset],[values[j] for j in subset])
            data['candidate_on_measured']=stats([selected[j] for j in subset],[pr[j] for j in subset])
            metrics[group][name]=data
    macros={}
    for name in ['candidate',*baselines]:
        if name=='no_final_address':continue
        vals=[g[name]['auc'] for k,g in metrics.items() if not k.endswith('/exact_fields') and g[name]['auc'] is not None]
        macros[name]={'auc':statistics.mean(vals) if vals else None,'groups':len(vals)}
    opt.report.write_text(json.dumps({'coverage':coverage,'groups':metrics,'macro':macros,'winner':manifest['worker']},indent=2,allow_nan=False)+'\n')
