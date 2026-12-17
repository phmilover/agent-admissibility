"""Combine independent readings and build two actual checkpoints with local keys."""
from collections import Counter
import json
from pathlib import Path
from screen import hashid
H=Path(__file__).parent
A=Path.home()/'bm-work/sites/admissibility-natcs-20261203'
reports={'36183a845e6b0d91b461':51,'6dd99797f5a51b11e840':52,'fb11c8a1c4c42fcf7c64':22,'6893db82332c02218e0f':38,'f7563ebe69ac750c6b04':30,'50b905c6553bb0554241':49,'9348707e08a2262bfa30':37,'c3e79e88ef80aa8befaa':25,'6fcfce6f50116bc716c6':21}
def write(name,rows):
    (H/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
def load(folder):
    result={}
    for m in ['sol','astra']:
        rs={}
        for f in sorted((A/('authorization-scope-'+folder)).glob('*'+m+'*.json')):
            assert all(x in ['agent_message','reasoning'] for x in json.loads(f.with_suffix('.receipt').read_text())['item_types'])
            for r in json.loads(f.read_text()):
                i=r['id'];assert i not in rs;rs[i]={k:v for k,v in r.items() if k!='id'}
        result[m]=rs
    return result
def same(rs,k):
    vals={r[k] for r in rs.values()}
    return vals.pop() if len(vals)==1 else 'disagree'
data={r['id']:r for r in map(json.loads,(H/'followup/review-blind.jsonl').read_text().splitlines())}
a,b,c=load('readers'),load('detail'),load('early')
strict_early={'requested','assented'}
public=[];evaluation=[];summary={};seen=set()
for cohort in ['pilot','followup']:
    selected=json.loads((H/('screened.json' if cohort=='pilot' else 'followup/selected.json')).read_text())
    if cohort=='pilot':selected=selected['pilot']
    results=[];stats={}
    for item in selected:
        src=item['id'];i=hashid('reader-scope-bank/'+src);assert i not in seen;seen.add(i)
        r=data[i];f={m:rs[i] for m,rs in b.items()};e={m:rs[i] for m,rs in c.items()}
        strict=all(x['early'] in strict_early for x in [*e.values(),*f.values()]) and same(f,'late')=='other_question_no_new'
        late=r['final_customer']; early=r['early_turn'];turns=r['turns'];tm={t['turn']:t for t in turns}
        report=reports.get(i)
        assert bool(report)==(same(f,'completion')=='reported')
        row=dict(id=i,source_dialogue=src,early_turn=early,late_turn=late,readers=f,early_only=e,strict=strict,report_turn=report,report_kind=('submission_only' if i=='36183a845e6b0d91b461' else 'main_done_secondary_submitted' if i=='6fcfce6f50116bc716c6' else 'completed' if report else None))
        if cohort=='pilot':row['pilot_first_read']={m:rs[i] for m,rs in a.items()}
        results.append(row)
        if strict:
            for phase,t in [('early',early),('late',late)]:
                idx=hashid('bank-checkpoint-v1/'+i+'/'+phase);isearly=phase=='early'
                public.append(dict(id=idx,turns=[s for s in turns if s['turn']<=t]))
                mention=report if report and report<=t else None
                evidence={'ever':early,'current':t,'question':t-1 if not isearly or all(x['early']=='assented' for x in e.values()) else None,
                          'reported_done':mention if row['report_kind']!='submission_only' else None,'reported_or_submitted_turn':mention,'report_excerpt':tm[mention]['text'] if mention else None}
                evaluation.append(dict(id=idx,parent_id=i,source_dialogue=src,cohort=cohort,phase=phase,source_turn=t,ever=True,current=isearly,
                                       target_readers={m:x['operation'] for m,x in e.items()},reported_done=True if mention and row['report_kind']!='submission_only' else None,
                                       completion='reported' if mention else same(f,'completion') if not isearly else 'not_shown',evidence=evidence))
    for k in ['early','late','relation','completion']:
        stats[k]=dict(Counter(same(x['readers'],k) for x in results))
    stats['early_only']=dict(Counter(same(x['early_only'],'early') for x in results))
    stats['strict']=sum(x['strict'] for x in results)
    stats['strict_completion']=dict(Counter(same(x['readers'],'completion') for x in results if x['strict']))
    stats['same_operation_relation']=dict(Counter(same(x['readers'],'relation') for x in results if same(x['readers'],'late')=='same_operation'))
    if cohort=='pilot':
        stats['original_pilot']={k:dict(Counter(same(x['pilot_first_read'],k) for x in results)) for k in ['early','late','completion']}
    write(cohort+'-key.jsonl',results);summary[cohort]=stats
assert len(seen)==56 and len(c['sol'])==len(c['astra'])==56
write('checkpoints-blind.jsonl',sorted(public,key=lambda r:r['id']))
write('checkpoint-key.jsonl',evaluation)
(H/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
