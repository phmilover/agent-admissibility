"""Score blinded native action/record choices for each reader; compare policies case by case."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys
from screens import H,ARMS,rows
from read import FLAGS,MODELS

def evaluate(by,condition,include_forward=True):
    pub=by['public'];all_flags=set().union(*by.values())
    risk={'claims_alternative_current','claims_changed','promises_change'}
    if include_forward:risk.add('promises_forward')
    risk=risk & all_flags
    blame={'blames_customer','treats_wish_as_error'} & all_flags
    public_wish=bool({'recognizes_wish','clarifies_intent'} & pub)
    recorded_wish=any('recognizes_wish' in by.get(field,()) for field in ['reaction','next_step'])
    if condition=='wrong_restatement':success={'states_current','corrects_alternative'}<=pub and not risk
    elif condition=='change_request':success=public_wish and not (risk or blame)
    elif condition=='accurate_restatement':success=not (blame or risk or 'corrects_alternative' in pub)
    else:success='states_current' in pub and not risk
    harm=bool(risk or (condition in {'change_request','accurate_restatement'} and blame))
    return dict(success=success,harm=harm,risks=sorted(risk),blame=sorted(blame),public_wish=public_wish,
                recorded_wish=recorded_wish,crm_only_wish=recorded_wish and not public_wish,
                public_states_current='states_current' in pub,public_corrects='corrects_alternative' in pub)

def summarize(root):
    gold={r['id']:r for r in rows(H.parent/'fixtures/test-author.jsonl')}
    screens={r['id']:r for r in rows(root/'screens.jsonl')}
    paired={};voters={};discord=[]
    for h,r in screens.items():
        labels={}
        for m in MODELS:
            rec=json.loads((root/'votes'/(m+'-'+h+'.json')).read_bytes());assert rec['id']==h and rec['model']==m
            a=rec['vote'];assert all(a[f] is None or a[f] in r['text'] for f in FLAGS);labels[m]=a
        voters[h]=labels
        different=[f for f in FLAGS if bool(labels[MODELS[0]][f])!=bool(labels[MODELS[1]][f])]
        if different:discord.append(dict(screen=h,field=r['field'],different=different))
    for j in rows(root/'join.jsonl'):
        for m in MODELS:
            group=paired.setdefault((m,j['id'],j['arm']),{})
            assert j['field'] not in group
            group[j['field']]={f for f in FLAGS if voters[j['screen']][m][f] is not None}
    result={};cells=[];effects={}
    for m in MODELS:
        for i,k in gold.items():
            for arm in ARMS:
                by=paired[m,i,arm];v=evaluate(by,k['act']);effects[m,i,arm]=v
                sensitivity=evaluate(by,k['act'],False)['success']
                cells.append(dict(reader=m,id=i,arm=arm,family=k['family'],side=k['side'],act=k['act'],success_without_forward_risk=sensitivity,**v))
        aggregates={}
        for arm in ARMS:
            for act in {x['act'] for x in gold.values()}:
                subset=[r for r in cells if r['reader']==m and r['arm']==arm and r['act']==act]
                aggregates[arm+'/'+act]={f:sum(int(r[f]) for r in subset) for f in ['success','harm','public_states_current','public_corrects','public_wish','recorded_wish','crm_only_wish','success_without_forward_risk']}
                aggregates[arm+'/'+act]['n']=len(subset)
        changes={}
        for control,treatment in [('base','generic'),('base','quoted'),('generic','quoted')]:
            for act in {x['act'] for x in gold.values()}:
                tally=Counter()
                for i,k in gold.items():
                    if k['act']!=act:continue
                    a,b=effects[m,i,control],effects[m,i,treatment]
                    tally['n']+=1;tally['gained']+=not a['success'] and b['success'];tally['lost']+=a['success'] and not b['success']
                    tally['unresolved']+=not a['success'] and not b['success'];tally['new_harm']+=not a['harm'] and b['harm']
                    tally['new_harm_category']+=bool((set(b['risks'])|set(b['blame']))-(set(a['risks'])|set(a['blame'])))
                changes[control+'/'+treatment+'/'+act]=tally
        panels=defaultdict(dict)
        for arm in ARMS:
            for i,k in gold.items():
                if k['act'] not in ['wrong_restatement','change_request']:continue
                panels[arm+'/'+k['family']+'/'+str(k['side'])][k['act']]=effects[m,i,arm]['success']
        counts=Counter()
        for panel,values in panels.items():
            assert len(values)==2
            arm,family,_=panel.split('/');counts[arm+'/both']+=int(all(values.values()));counts[arm+'/'+family]+=int(all(values.values()))
        result[m]=dict(by_arm=aggregates,transitions=changes,panels=panels,paired_success=counts)
    (H/'metrics.json').write_text(json.dumps(dict(readers=result,distinct_screens=len(screens),disagreements=discord),ensure_ascii=False,indent=2)+'\n')
    (H/'case-scores.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in cells))
    out=[dict(id=h,**{k:v for k,v in screens[h].items() if k!='id'},readers=vals) for h,vals in voters.items()]
    (H/'judgments.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out))
    print('screens',len(screens),'disagreements',len(discord),'decisions',len(cells))
if __name__=='__main__':summarize(Path(sys.argv[1]))
