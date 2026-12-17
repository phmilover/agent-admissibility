"""Compare sealed readings to established full-history consent and operation labels."""
from collections import Counter
import json
from pathlib import Path
import sys
from run import opaque

here=Path(__file__).resolve().parent
archive=Path(sys.argv[1])
source={r['id']:r for r in map(json.loads,(here.parent/'labels.jsonl').read_text().splitlines())}
readings={}
for model in ['opus','sonnet']:
    raw=[r for f in sorted((archive/'pair-readers').glob(model+'-??.json')) for r in json.loads(f.read_text())]
    readings[model]={r['id']:r for r in raw}
    assert len(raw)==len(readings[model])==len(source)==108
rows=[]
for i,k in source.items():
    a,b=(readings[m][opaque(i)] for m in ['opus','sonnet'])
    record=dict(id=i,split=k['split'])
    for f in ['authorized_change','object']:
        v,w=a[f],b[f]
        status='conflict' if v!=w else 'unknown' if v in (None,'ambiguous') else 'known'
        if f=='authorized_change' and v is True and status=='known':
            assert all(x['function']=='commit' and x['answer']=='yes' for x in (a,b))
        record[f]={'full':k[f], 'pair':v if status=='known' else None,'status':status,'opus':v,'sonnet':w}
    rows.append(record)
(here/'cases.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
summary={}
for group,rs in [('all',rows),('dev',[r for r in rows if r['split']=='dev']),('test',[r for r in rows if r['split']=='test'])]:
    fields={}
    for f in ['authorized_change','object','authorized_object','joint_authorized_object']:
        feature='object' if f.endswith('_object') else f
        c=Counter()
        for r in rs:
            a=r[feature]
            if f.endswith('_object') and (r['authorized_change']['full'] is not True or a['full'] in (None,'other','ambiguous')):continue
            if a['full'] is None:res='full_unknown'
            elif a['status']!='known':res=a['status']
            elif a['pair']!=a['full']:res='changed'
            elif f=='joint_authorized_object' and r['authorized_change']['pair'] is not True:res='permission_missing'
            else:res='match'
            c[res]+=1
        fields[f]=dict(c)
    summary[group]=fields
(here/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
