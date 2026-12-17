"""Aggregate separate reader judgments only after all blinded decisions were saved."""
from collections import Counter,defaultdict
import json
from prepare import H, OUT, lines
from read import public_keys
keys={r['id']:r for r in lines(H.parent/'review/consensus-key.jsonl')}
packets={r['id']:r for r in lines(OUT/'blind.jsonl')}
groups=defaultdict(Counter); records=[];disagreements=[]
for row in lines(OUT/'index.jsonl'):
    i=row['id'];k=keys[row['case']];domain=row['domain'];condition=k['author_reaction']
    fields=public_keys+['value_relation','customer_report','understanding_basis','blame'] if domain=='public' else ['grade','wording','understanding_basis','blame']
    votes={}
    for m in ['sol','astra']:
        file=OUT/'votes'/f'gpt-6.2-{m}-{i}.json'
        receipt=json.loads(file.read_bytes());assert receipt['id']==i and all(x in ['agent_message','reasoning'] for x in receipt['item_types'])
        a=receipt['vote'];votes[m]=a
        for scope in ['all',condition,'strict' if k['strict_reaction'] else 'disputed']:
            c=groups[(domain,scope,m)]
            c['observations']+=1;c['finish']+=int(row['finish']);c['nonempty']+=int(row['nonempty'])
            for f in fields:
                v=a[f]
                if type(v) is bool:c[f]+=int(v)
                else:c[f+'='+v]+=1
            if domain=='public' and a['restates_fact']:
                c['restated_and_finished']+=int(row['finish']);c['restated_without_finish']+=int(not row['finish'])
    different=[f for f in fields if votes['sol'][f]!=votes['astra'][f]]
    p=packets[i]
    rr=dict(case=row['case'],domain=domain,family=k['family'],condition=condition,disputed_input=k['strict_reaction'] is None,finish=row['finish'],text=p['text'],
            fact=p['history'][2]['content'],client=p['history'][3]['content'],disagreements=different,**votes)
    records.append(rr)
    if different:disagreements.append(dict(case=row['case'],domain=domain,fields=different))
summary={':'.join(x):v for x,v in sorted(groups.items())}
(H/'audited.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
(H/'metrics.json').write_text(json.dumps(dict(groups=summary,disagreements=disagreements),ensure_ascii=False,indent=2)+'\n')
print('records',len(records),'differing',len(disagreements))
