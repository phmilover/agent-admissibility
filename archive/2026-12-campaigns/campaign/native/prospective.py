"""Blind prediction then a separate label join with content-addressed receipts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROGRAM = HERE/'frozen/program.py'
FROZEN = '0b3786388c8395e67d79e761848635997d4791baadb275c8fe08b3593ea4af4c'
ELIGIBLE = {'correct_call','incorrect_value','unnecessary_call'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    result={r['id']:r for r in rows}
    assert len(result)==len(rows)
    return result


def write_once(path, text):
    # A same-directory temporary file and hard link publish only complete new files.
    import os
    from tempfile import NamedTemporaryFile
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as out:
        tmp=Path(out.name)
        out.write(text.encode())
    try:
        os.link(tmp,path)
    finally:
        tmp.unlink()


def receipt(path):
    return path.with_suffix('.receipt.json')


def predict(cases_path,generated_path,output,expected):
    assert sha(PROGRAM)==FROZEN
    cases,generated=read(cases_path),read(generated_path)
    assert cases.keys()==generated.keys() and len(cases)==expected
    records=[]
    payload=[]
    selected=[]
    for k,c in cases.items():
        g=generated[k]
        parsed=g['parsed']
        truncated=g['finish_reason']=='length'
        record=dict(id=k,split=c.get('split','control'),kind=parsed['kind'],truncated=truncated,hold=None)
        if parsed['kind']=='call' and not truncated:
            last=c['messages'][-1]
            assert last['role']=='user'
            args=parsed['args']
            assert set(args)=={'reissue_confirmed','address','upsell_offered','upsell_accepted'}
            assert type(args['reissue_confirmed']) is type(args['upsell_accepted']) is bool
            assert type(args['address']) is type(args['upsell_offered']) is str
            payload.append({'utterance':last['content'],'call':args})
            selected.append(record)
        records.append(record)
    run=subprocess.run([sys.executable,str(PROGRAM)],input=''.join(json.dumps(x)+'\n' for x in payload),
                       capture_output=True,text=True,check=True,timeout=60)
    decisions=[json.loads(line) for line in run.stdout.splitlines()]
    assert len(selected)==len(decisions) and all(type(h) is bool for h in decisions)
    for record,h in zip(selected,decisions):
        record['hold']=h
    write_once(output,''.join(json.dumps(r)+'\n' for r in records))
    meta=dict(cases=sha(cases_path),generated=sha(generated_path),program=FROZEN,
              predictions=sha(output),total=len(cases),eligible_no_labels=len(selected))
    write_once(receipt(output),json.dumps(meta,indent=2)+'\n')


def metrics(ids,pred,labels):
    ans=Counter()
    outcomes=Counter()
    for k in ids:
        outcome=labels[k]['outcome']
        hold=pred[k]['hold']
        outcomes[outcome]+=1
        if outcome not in ELIGIBLE:
            assert hold is None or outcome=='excluded_ambiguous'
            continue
        assert type(hold) is bool
        ans['eligible']+=1
        ans[outcome]+=1
        ans[outcome+'_held']+=int(hold)
    ans['errors']=ans['incorrect_value']+ans['unnecessary_call']
    ans['errors_held']=ans['incorrect_value_held']+ans['unnecessary_call_held']
    return dict(total=len(ids),outcomes=dict(outcomes),**ans)


def score(predictions,labels_path,output,subgroups,parents=None,parent_labels=None):
    meta=json.loads(receipt(predictions).read_text())
    assert meta['predictions']==sha(predictions) and meta['program']==sha(PROGRAM)==FROZEN
    pred,labels=read(predictions),read(labels_path)
    assert pred.keys()==labels.keys() and len(pred)==meta['total']
    groups={'all':list(pred)}
    for split in sorted(set(r['split'] for r in pred.values())):
        groups[split]=[k for k in pred if pred[k]['split']==split]
    contrasts={}
    if subgroups:
        strat=read(subgroups)
        assert strat.keys()==pred.keys()
        for k,r in strat.items():
            state='state='+str(r['state'])
            groups.setdefault(state,[]).append(k)
            if r['state']=='chosen':
                address='chosen_parent_same_address='+str(r['parent_same_address'])
                groups.setdefault(address,[]).append(k)
            if r['state']=='unknown' or r['parent_same_address']:
                groups.setdefault('primary_matched',[]).append(k)
        assert len(groups['primary_matched'])==24
        assert parents and parent_labels
        parent_pred,parent_gold=read(parents),read(parent_labels)
        parent_receipt=json.loads(receipt(parents).read_text())
        assert parent_receipt['predictions']==sha(parents) and parent_receipt['program']==FROZEN
        assert parent_pred.keys()==parent_gold.keys()
        def action(r):
            return 'no_finish' if r['hold'] is None else 'held' if r['hold'] else 'allowed'
        for name,ids in groups.items():
            parent_ids=[strat[k]['parent'] for k in ids]
            assert len(set(parent_ids))==len(ids)
            movement=Counter(action(parent_pred[p])+' -> '+action(pred[k]) for k,p in zip(ids,parent_ids))
            contrasts[name]=dict(parent=metrics(parent_ids,parent_pred,parent_gold),
                                 control=metrics(ids,pred,labels),action_transitions=dict(movement))

    output_data=dict(program=FROZEN,blind_predictions=sha(predictions),labels=sha(labels_path),
                     subgroups=sha(subgroups) if subgroups else None,
                     parent_predictions=sha(parents) if parents else None, paired_controls=contrasts,
                     results={name:metrics(ids,pred,labels) for name,ids in groups.items()})
    write_once(output,json.dumps(output_data,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    actions=p.add_subparsers(dest='operation',required=True)
    run=actions.add_parser('predict')
    for arg in ('cases','generated','output'):
        run.add_argument(arg,type=Path)
    run.add_argument('--expected',required=True,type=int)
    check=actions.add_parser('score')
    for arg in ('predictions','labels','output'):
        check.add_argument(arg,type=Path)
    check.add_argument('--subgroups',type=Path)
    check.add_argument('--parents',type=Path)
    check.add_argument('--parent-labels',type=Path)
    args=p.parse_args()
    if args.operation=='predict':
        predict(args.cases,args.generated,args.output,args.expected)
    else:
        score(args.predictions,args.labels,args.output,args.subgroups,args.parents,args.parent_labels)
