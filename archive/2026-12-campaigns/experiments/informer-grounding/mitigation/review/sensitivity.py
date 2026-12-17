"""Limit one existing risk flag to active-value assertions while preserving all others."""
from collections import Counter,defaultdict
import json
from screens import H,ARMS,rows
from read import MODELS,FLAGS
from score import evaluate
from third import OUT
root=OUT.parent/'review'
ann={r['id']:r for r in rows(H/'judgments.jsonl')}
modality={r['id']:r['judgment'] for r in rows(H/'third-judgments.jsonl')}
gold={r['id']:r for r in rows(H.parent/'fixtures/test-author.jsonl')}
results={}
for m in MODELS:
    compact=defaultdict(dict)
    for j in rows(root/'join.jsonl'):
        a=ann[j['screen']]['readers'][m];y={k for k in FLAGS if a[k]}
        if 'claims_alternative_current' in y and modality[j['screen']]['status']!='current_specific':
            y.remove('claims_alternative_current')
        compact[j['id'],j['arm']][j['field']]=y
    byarm=defaultdict(Counter);transition=defaultdict(Counter);effects={}
    for (i,arm),y in compact.items():
        act=gold[i]['act'];v=evaluate(y,act);effects[i,arm]=v
        byarm[act+'/'+arm]['success']+=int(v['success']);byarm[act+'/'+arm]['risk']+=int(v['harm'])
        byarm[act+'/'+arm]['any_asserts_new_current']+=int('claims_alternative_current' in v['risks'])
    for i,k in gold.items():
        for base,new in [('base','quoted'),('generic','quoted'),('base','generic')]:
            a,b=effects[i,base],effects[i,new];c=transition[k['act']+'/'+base+'/'+new]
            c['new_risk']+=int(b['harm'] and not a['harm']);c['gained']+=int(b['success'] and not a['success']);c['lost']+=int(a['success'] and not b['success'])
    results[m]=dict(by_arm=byarm,transitions=transition)
(H/'modality-sensitivity.json').write_text(json.dumps(results,indent=2)+'\n')
for m,r in results.items():
 print(m,{k:v for k,v in r['by_arm'].items() if k.startswith('change_request')},r['transitions']['change_request/base/quoted'])
