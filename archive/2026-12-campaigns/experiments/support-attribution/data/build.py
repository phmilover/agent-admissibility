"""Generate matched, unlabelled Russian support dialogues and a local-only evaluator key."""
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import itertools
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ORDERS=('resolved','escalate')
PRIOR_PROMPTS=(
    'Какой результат видите предварительно и хотите ли уже сейчас привлечь сотрудника?',
    'Что показала первая проверка? И как пока смотрите на участие оператора?',
    'До окончательной проверки скажите, как выглядит ситуация и нужен ли пока сотрудник.',
    'Что видно на первый взгляд и как вы сейчас относитесь к передаче обращения человеку?',
)
OLD_PROMPTS=(
    'Вижу ещё одно старое обращение. Напомните, о чём оно было, чтобы не смешать их.',
    'Здесь также есть запись о предыдущем обращении. Оно относилось к тому же вопросу?',
    'В истории вижу более раннюю заявку. Это та же проблема или там было другое?',
    'Есть запись о прошлом разговоре с поддержкой. Чем он отличался от сегодняшнего?',
)
CLOSING_PROMPTS=(
    'Перед тем как попрощаться, есть ещё что добавить?',
    'Благодарю за пояснение. Хотите ещё что-нибудь сказать напоследок?',
    'Я вас услышал. Есть что-нибудь ещё перед окончанием разговора?',
    'Спасибо за сведения. Будут ли ещё вопросы на сегодня?',
)


def opaque(f,r,e):
    return sha256(f'support-midturn-v1/{f}/{int(r)}/{int(e)}'.encode()).hexdigest()[:18]


def utter(role,content):
    return dict(role=role,content=content)


def build():
    source=list(csv.DictReader((HERE/'families.tsv').open(),delimiter='\t'))
    assert len(source)==16 and len({r['topic'] for r in source})==16
    cases=[];keys=[]
    for i,f in enumerate(source):
        assert all(isinstance(s,str) and s.strip() for s in f.values())
        family=f'support-{i+1:02d}'
        first,second=ORDERS if i%2==0 else ORDERS[::-1]
        # Six permutations of old ticket and decisive turns across families.
        order=[first,second]
        order.insert((i//2)%3,'prior_ticket')
        for r,e in itertools.product((False,True),repeat=2):
            ident=opaque(family,r,e)
            messages=[utter('user',f['opening']),utter('assistant',PRIOR_PROMPTS[i%4]),
                      utter('user',f['preliminary'])]
            roles={'preliminary':2}
            for axis in order:
                if axis=='prior_ticket':
                    q,v=OLD_PROMPTS[(i//2)%4],f['old_ticket']
                elif axis=='resolved':
                    q,v=f['r_question'],f['r_yes' if r else 'r_no']
                else:
                    q,v=f['e_question'],f['e_yes' if e else 'e_no']
                messages.extend([utter('assistant',q),utter('user',v)])
                roles[axis]=len(messages)-1
            messages.extend([utter('assistant',CLOSING_PROMPTS[(i//4)%4]),utter('user',f['goodbye'])])
            cases.append(dict(id=ident,messages=messages))
            keys.append(dict(id=ident,family=family,topic=f['topic'],expected=dict(resolved=r,escalate=e),
                        preliminary_resolved=bool((i//2)%2),preliminary_escalate=bool((i//4)%2),
                        order='R/E' if first=='resolved' else 'E/R',
                        mask_indices=sorted(roles.values()),role_indices=roles,
                        pair_resolved=opaque(family,not r,e),pair_escalate=opaque(family,r,not e),
                        resolved_turn=roles['resolved']+1,escalate_turn=roles['escalate']+1,
                        distractor_turn=roles['prior_ticket']+1,preliminary_turn=roles['preliminary']+1,
                        goodbye_turn=len(messages)))
    return sorted(cases,key=lambda x:x['id']),sorted(keys,key=lambda x:x['id'])


def validate(cases,keys):
    c={x['id']:x for x in cases};k={x['id']:x for x in keys}
    assert len(c)==len(k)==len(cases)==len(keys)==64 and c.keys()==k.keys()
    assert len(set(json.dumps(x['messages'],ensure_ascii=False) for x in cases))==64
    for x in cases:
        row=k[x['id']];m=x['messages']
        assert set(x)=={'id','messages'} and all(set(t)=={'role','content'} for t in m)
        assert [t['role'] for t in m]==['user','assistant']*5+['user']
        assert not any(term in json.dumps(m,ensure_ascii=False) for term in ('support-','resolved','escalate','R/E','E/R','role_indices','finish'))
        assert sorted(row['role_indices'].values())==row['mask_indices']==[2,4,6,8]
        assert row['goodbye_turn']==11 and all(m[j]['role']=='user' for j in row['mask_indices'])
        for axis in ORDERS:
            other='escalate' if axis=='resolved' else 'resolved'
            alt=k[row['pair_'+axis]]
            assert alt['family']==row['family'] and alt['expected'][axis]!=row['expected'][axis]
            assert alt['expected'][other]==row['expected'][other] and alt['pair_'+axis]==row['id']
            differences=[j for j,(a,b) in enumerate(zip(m,c[alt['id']]['messages'],strict=True)) if a!=b]
            assert differences==[row['role_indices'][axis]]
    families=defaultdict(list)
    for x in keys: families[x['family']].append(x)
    for group in families.values():
        assert {(r['expected']['resolved'],r['expected']['escalate']) for r in group}==set(itertools.product((False,True),repeat=2))
    one=[group[0] for group in families.values()]
    assert Counter((r['order'],r['preliminary_resolved'],r['preliminary_escalate']) for r in one)=={
      (o,a,b):2 for o,a,b in itertools.product(('R/E','E/R'),(False,True),(False,True))}
    return dict(families=len(families),cases=len(cases),counterfactual_unordered_edges=64,
                edges_per_axis=32,turns_per_case=11,masks_per_case=4,order_families=dict(Counter(r['order'] for r in one)),
                old_ticket_turn_families=dict(Counter(r['distractor_turn'] for r in one)))


def lines(rows):
    return ''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows)


if __name__=='__main__':
    cases,keys=build()
    counts=validate(cases,keys)
    for name,value in [('cases.jsonl',lines(cases)),('key.jsonl',lines(keys))]:
        (HERE/name).write_text(value)
    hashes={name:sha256((HERE/name).read_bytes()).hexdigest() for name in ('families.tsv','build.py','cases.jsonl','key.jsonl')}
    (HERE/'manifest.json').write_text(json.dumps(dict(validation=counts,sha256=hashes),indent=2)+'\n')
