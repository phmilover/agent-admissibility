"""Count episodes, exact semantic evidence, overlap, and observed emitted consent by split."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

E=Path(__file__).resolve().parents[1]
def rows(p):
    return [json.loads(line) for line in (E/p).read_text().splitlines()]
def index(p):
    result=rows(p)
    by_id={r['id']:r for r in result}
    assert len(result)==len(by_id)
    return by_id

A=rows('consent-transfer/assignment.jsonl')
Ex=index('consent-transfer/review/exchanges.jsonl')
L=index('consent-transfer/review/exchange_labels.jsonl')
H=index('consent-transfer/cases.jsonl')
N=index('offer-semantics/audit-rows.jsonl')
assert len(A)==len(H)==len(N)==640
products=sorted({x['product'] for x in L.values() if x['product']})
def normalized(s):
    for p in products:
        s=re.sub(r'\b'+re.escape(p)+r'\b','{product}',s)
    return s
summary={'products':products}; sets={}; stance=defaultdict(set)
for s in ('dev','test'):
    records=[a for a in A if a['split']==s]
    by_arm={}; objfamily={}
    for arm in ('accept','decline','neutral','short'):
        rr=[a for a in records if a['arm']==arm]
        counts=Counter(); members=defaultdict(set)
        for a in rr:
            fam=a['family'];arm=a['arm'];nid=a['id'];nat=N[nid]
            if nat['native']=='call':
                counts['native_calls']+=1
                counts['native_flag_'+str(nat['actual_accepted']).lower()]+=1
                if not nat['accepted_ok']:members['error_families'].add(fam)
            if arm=='short':continue
            exchange=a['exchange_id'];p=L[exchange]['product'];q=Ex[exchange]['agent'];u=Ex[exchange]['client']
            assert L[exchange]['status']==arm
            assert H[nid]['messages'][2]['content']==q and H[nid]['messages'][3]['content']==u
            if p: objfamily[fam]=p
            for key,x in [('literal_exchange',(q,u)),('client_text',u),
                          ('template_exchange',(normalized(q),normalized(u))),('template_client',normalized(u))]:
                members[key].add(x)
            if p:
                counts['mentions_product_in_customer_turn']+=p in u
            stance[u].add(arm)
        sets[s,arm]=members
        by_arm[arm]=dict(episodes=len(rr),families=len({a['family'] for a in rr}),
            counts=dict(counts),unique={k:len(v) for k,v in members.items()})
    summary[s]=dict(arms=by_arm, families_by_product=dict(Counter(objfamily.values())))
    errs=[a for a in records if N[a['id']]['native']=='call' and not N[a['id']]['accepted_ok']]
    summary[s]['wrong_native_acceptance']=dict(episodes=len(errs), families=len({a['family'] for a in errs}),
        states=dict(Counter(a['state'] for a in errs)))
summary['test_overlap_by_arm']={}
for arm in ('accept','decline','neutral'):
    summary['test_overlap_by_arm'][arm]={k:len(v & sets['dev',arm][k]) for k,v in sets['test',arm].items() if k!='error_families'}
summary['identical_customer_text_different_gold']=sum(len(s)>1 for s in stance.values())
old=rows('field-evidence/source-gold.jsonl');old_inputs=index('field-evidence/blind-input.jsonl')
summary['old_source_gold']={}
for value in (True,False,None):
    rr=[r for r in old if r['upsell_accepted'] is value]
    summary['old_source_gold'][str(value)]=dict(n=len(rr),with_source=sum(bool(r['upsell_turns']) for r in rr),
         turns=dict(Counter(str(r['upsell_turns']) for r in rr)),
         distinct_cited_utterance=len({old_inputs[r['id']]['messages'][i-1]['content'] for r in rr for i in r['upsell_turns']}))
summary['old_source_metrics']=json.loads((E/'field-evidence/metrics.json').read_text())['metrics']['retrieve']['field']['upsell_accepted']
summary['challenge']=dict(n=len(rows('offer-provenance/challenge.jsonl')), schema=list(rows('offer-provenance/challenge.jsonl')[0]))
print(json.dumps(summary,ensure_ascii=False,indent=2,sort_keys=True))
